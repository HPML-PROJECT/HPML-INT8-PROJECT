#!/usr/bin/env python3
"""Tables, the check against the real model, and the corrected end-to-end estimate. See README.md.

  python summarize_default_path.py results/l4 [--part4 ../part4_results_20261122_004608/results]
"""
import argparse
import csv
import json
import os
from collections import defaultdict

PHASES = {"prefill_8x512": 4096, "decode_b1": 1, "decode_b8": 8, "decode_b64": 64}  # tokens per norm call


def load(d):
    t = defaultdict(dict)
    for r in csv.DictReader(open(os.path.join(d, "bench_results.csv"))):
        k = (int(r["hidden_size"]), int(r["num_tokens"]), r["cache_mode"])
        us = float(r["median_us"])
        t[k][r["variant"]] = us
        if r["variant"].startswith("V3_") and us < t[k].get("V3best", (None, 1e30))[1]:
            t[k]["V3best"] = (r["variant"][3:], us)
    env = json.load(open(os.path.join(d, "env.json")))
    checks = list(csv.DictReader(open(os.path.join(d, "correctness.csv"))))
    return t, env, checks


def f2(x):
    return "–" if x is None else f"{x:.2f}"


def amdahl(f, s):
    return 1.0 / (1.0 - f + f / s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("--part4", default=os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                                    "part4_results_20261122_004608", "results"))
    ap.add_argument("--v3-fixed", default="r1w8",
                    help="one V3 config reported next to the per-size best (the plugin runs one config)")
    a = ap.parse_args()
    t, env, checks = load(a.results)
    e = env["env"]
    npass = sum(1 for c in checks if c.get("passed") in ("True", "1"))
    md = [f"# vLLM's default norm + quant path vs V0 and V3 ({e['gpu']})\n",
          f"Stack: {env['stack']}. Correctness: {npass}/{len(checks)} checks passed (FP32 reference, BF16 tolerances).",
          "IND is the path the compiled model runs: vLLM's native fused_add_rms_norm compiled by Inductor, then "
          "vLLM's CUDA dynamic_scaled_int8_quant. Times are median latency in us. A ratio below 1 means faster.\n"]
    for H in sorted({k[0] for k in t}):
        for cache in ("warm", "cold"):
            keys = sorted(k for k in t if k[0] == H and k[2] == cache)
            if not keys:
                continue
            fx = f"V3_{a.v3_fixed}"
            md += [f"\n**H={H}, {cache} cache**\n",
                   f"| T | V0 | IND (vLLM default) | IND static | V1 | V3 best (config) | V3 {a.v3_fixed} | IND / V0 | "
                   f"V3 best / IND | V3 {a.v3_fixed} / IND | V3 best / V0 |",
                   "|---|---|---|---|---|---|---|---|---|---|---|"]
            for k in keys:
                r = t[k]
                v3 = r.get("V3best")
                v3us = v3[1] if v3 else None
                g = lambda n: r.get(n)
                ratio = lambda p, q: (p / q) if (p and q) else None
                md.append(f"| {k[1]} | {f2(g('V0'))} | {f2(g('IND'))} | {f2(g('IND_s'))} | {f2(g('V1'))} | "
                          f"{f2(v3us)} ({v3[0] if v3 else '–'}) | {f2(g(fx))} | {f2(ratio(g('IND'), g('V0')))} | "
                          f"{f2(ratio(v3us, g('IND')))} | {f2(ratio(g(fx), g('IND')))} | {f2(ratio(v3us, g('V0')))} |")
            md.append(f"\nV3 best is the fastest of the 7 configs at each size. It is an upper bound, because the plugin "
                      f"runs one config in the model. V3 {a.v3_fixed} is one fixed config, the fastest overall on all "
                      "three GPUs in the cross-GPU Part 3 runs.")

    prof_p = os.path.join(a.part4, "profile_w8a8.json")
    amd_p = os.path.join(a.part4, "amdahl.json")
    out = {}
    if os.path.exists(prof_p) and os.path.exists(amd_p):
        prof, amd = json.load(open(prof_p)), json.load(open(amd_p))
        md += ["\n## Check against the real model (Part 4 profile, H=2048)\n",
               "Per-call times inside Qwen3-1.7B W8A8, next to IND at the same token count. The model falls between "
               "warm and cold, because other layers' data passes through L2 between two norm calls.\n",
               "| phase | T | model: norm + quant per call (us) | IND warm | IND cold |", "|---|---|---|---|---|"]
        for ph, T in PHASES.items():
            if ph not in prof["phases"]:
                continue
            fu = prof["phases"][ph]["metrics"]["fusable"]
            inmodel = fu["norm_us"] / max(fu["norm_n"], 1) + fu["quant_us"] / max(fu["quant_n"], 1)
            w_, c_ = t.get((2048, T, "warm"), {}).get("IND"), t.get((2048, T, "cold"), {}).get("IND")
            md.append(f"| {ph} | {T} | {inmodel:.1f} (norm {fu['norm_us'] / max(fu['norm_n'], 1):.1f} + quant "
                      f"{fu['quant_us'] / max(fu['quant_n'], 1):.1f}) | {f2(w_)} | {f2(c_)} |")

        md += ["\n### The model's norm kernels one by one (Part 4 profile, H=2048)\n",
               "These are all the compiled `fused_add_rms_norm` kernels in the model, and V3 replaces each of them. "
               "IND norm is IND minus the model's quant time per call, because IND times norm and quant together. "
               "Ratio is model kernel / IND norm; a value near 1 means the rebuild matches that kernel.\n",
               "| phase | kernel | calls | us per call | ratio to IND norm (warm) | ratio to IND norm (cold) |",
               "|---|---|---|---|---|---|"]
        concl = []
        for ph, T in PHASES.items():
            kcsv = os.path.join(a.part4, f"profile_w8a8_{ph}_kernels.csv")
            if ph not in prof["phases"] or not os.path.exists(kcsv):
                continue
            fu = prof["phases"][ph]["metrics"]["fusable"]
            q_call = fu["quant_us"] / max(fu["quant_n"], 1)
            ind_norm = {c: (t.get((2048, T, c), {}).get("IND") or 0) - q_call for c in ("warm", "cold")}
            ks = [r for r in csv.DictReader(open(kcsv)) if "fused_add_rms_norm" in r["kernel"]]
            tot = sum(float(r["total_us"]) for r in ks)
            if not ks or abs(tot / fu["norm_us"] - 1) > 0.10:
                md.append(f"| {ph} | (skipped: its kernel list holds {tot:.0f} us of norm time but the phase measured "
                          f"{fu['norm_us']:.0f} us, so it includes calls from outside the phase) | | | | |")
                continue
            pers = []
            for r in sorted(ks, key=lambda r: -float(r["total_us"])):
                per = float(r["total_us"]) / max(int(r["calls"]), 1)
                rt = {c: (per / v if v > 0 else None) for c, v in ind_norm.items()}
                md.append(f"| {ph} | `{r['kernel']}` | {r['calls']} | {per:.1f} | {f2(rt['warm'])} | {f2(rt['cold'])} |")
                if int(r["calls"]) > 1:  # one call = the final norm, which V3 does not replace
                    pers.append(per)
            inmodel = fu["norm_us"] / max(fu["norm_n"], 1) + q_call
            gaps = {c: (t.get((2048, T, c), {}).get("IND") or 0) / inmodel - 1 for c in ("warm", "cold")}
            best_c = min(gaps, key=lambda c: abs(gaps[c]))
            other = "cold" if best_c == "warm" else "warm"
            line = (f"- **{ph}**: with a {best_c} cache, the rebuild is within {100 * abs(gaps[best_c]):.0f}% of the "
                    f"model's average norm + quant per call ({(1 + gaps[best_c]) * inmodel:.1f} vs {inmodel:.1f} us). "
                    f"With a {other} cache it is {100 * gaps[other]:+.0f}%.")
            if len(pers) >= 2 and max(pers) / min(pers) > 1.3:
                n_ = ind_norm[best_c]
                where = ("between" if min(pers) < n_ < max(pers) else ("below" if n_ <= min(pers) else "above"))
                line += (f" Its norm part ({n_:.1f} us) falls {where} the model's norm kernels "
                         f"({min(pers):.1f} to {max(pers):.1f} us per call). So it reproduces the model's average, "
                         "not any single kernel.")
            concl.append(line)
        if concl:
            md += ["\n**Conclusion of the model check:**\n"] + concl

        eag_p = os.path.join(a.part4, "profile_w8a8_eager.json")
        if os.path.exists(eag_p):
            eag = json.load(open(eag_p))
            md += ["\n## Inside the model: compiled vs eager (eager runs V0's CUDA kernels), from the Part 4 profiles\n",
                   "No new run needed: both profiles already exist. Per-call times in us, for the fusable norm and its "
                   "quant only.\n",
                   "| phase | compiled norm (Inductor) | eager norm (V0 CUDA) | Inductor / V0 norm | compiled norm+quant | eager norm+quant |",
                   "|---|---|---|---|---|---|"]
            for ph in PHASES:
                if ph in prof["phases"] and ph in eag["phases"]:
                    c, e2 = prof["phases"][ph]["metrics"]["fusable"], eag["phases"][ph]["metrics"]["fusable"]
                    cn, en = c["norm_us"] / max(c["norm_n"], 1), e2["norm_us"] / max(e2["norm_n"], 1)
                    cq, eq = c["quant_us"] / max(c["quant_n"], 1), e2["quant_us"] / max(e2["quant_n"], 1)
                    md.append(f"| {ph} | {cn:.1f} | {en:.1f} | {cn / en:.2f} | {cn + cq:.1f} | {en + eq:.1f} |")
            md.append("\nWhere Inductor / V0 is above 1, vLLM's default norm is slower than V0's, so V3's real speed-up "
                      "in the model is larger than V3 / V0 suggests. Below 1, it is smaller.")

        fx = f"V3_{a.v3_fixed}"
        md += ["\n## Corrected end-to-end estimate for the vLLM integration\n",
               "f is the fusable share of GPU time in the model (Part 4). s is IND / V3 at the phase's token count "
               "(H=2048), for one fixed V3 config and for the fastest config per size. Gain = 1 / (1 - f + f / s). "
               "The old estimate used s = V0 / V3. Ranges span warm and cold cache.\n",
               f"| phase | f | s warm (V3 {a.v3_fixed}) | s cold (V3 {a.v3_fixed}) | **expected gain, V3 {a.v3_fixed}** | "
               "expected gain, best V3 per size | old estimate (vs V0) | bound (s = inf) |",
               "|---|---|---|---|---|---|---|---|"]
        rng = lambda xs: f"{100 * (min(xs) - 1):+.1f}% to {100 * (max(xs) - 1):+.1f}%" if xs else "–"
        span = lambda xs: [min(xs), max(xs)] if xs else None
        for ph, T in PHASES.items():
            if ph not in amd:
                continue
            f = amd[ph]["fractions"]["f_fusable_gpu"]
            row = {}
            for cache in ("warm", "cold"):
                r = t.get((2048, T, cache), {})
                if r.get("IND") and (r.get(fx) or r.get("V3best")):
                    row[cache] = dict(
                        s_fixed=(r["IND"] / r[fx]) if r.get(fx) else None,
                        s_best=(r["IND"] / r["V3best"][1]) if r.get("V3best") else None,
                        s_old=(r["V0"] / r["V3best"][1]) if (r.get("V0") and r.get("V3best")) else None)
            if not row:
                continue
            fixed = [amdahl(f, v["s_fixed"]) for v in row.values() if v["s_fixed"]]
            best = [amdahl(f, v["s_best"]) for v in row.values() if v["s_best"]]
            olds = [amdahl(f, v["s_old"]) for v in row.values() if v["s_old"]]
            md.append(f"| {ph} | {100 * f:.1f}% | {f2(row.get('warm', {}).get('s_fixed'))} | "
                      f"{f2(row.get('cold', {}).get('s_fixed'))} | **{rng(fixed)}** | {rng(best)} | {rng(olds)} | "
                      f"{100 * (amdahl(f, float('inf')) - 1):+.1f}% |")
            out[ph] = dict(tokens=T, f_fusable_gpu=f, v3_fixed_config=a.v3_fixed, s=row,
                           expected_gain_range_fixed=span(fixed), expected_gain_range_best=span(best),
                           old_estimate_range=span(olds), bound_s_inf=amdahl(f, float("inf")))
        md.append(f"\nThe vLLM integration should compare its measured speed-up with the **expected gain** for the config its plugin "
                  f"runs, not with the old estimate. If that config is not {a.v3_fixed}, re-run this script with "
                  "`--v3-fixed <config>`. The best-per-size column is an upper bound. Where IND is faster than V0, the "
                  "old estimate was too optimistic; where it is slower, too pessimistic.")
    else:
        md.append(f"\n(Part 4 results not found at {a.part4}: no model check or corrected estimate.)")

    kj = os.path.join(a.results, "inductor_code", "kernels.json")
    if os.path.exists(kj):
        names = sorted(json.load(open(kj)))
        md += ["\n## Inductor kernels generated here\n", ", ".join(f"`{n}`" for n in names),
               "\nThe model's kernels (Part 4 profile) are named `triton_red_fused_dynamic_scaled_int8_quant_fused_add_rms_norm_*`. "
               "The names differ because inside vLLM the norm is the registered op `fused_add_rms_norm`, and that name ends up "
               "in the kernel name. Here the implementation is compiled directly, so Inductor names the kernel after its basic "
               "operations (add, pow, mean, rsqrt, mul). Both are the same kind of kernel: one Inductor reduction "
               "(`triton_red_`/`triton_per_`) that does residual add + RMSNorm. The model check above shows how close they are in time."]
    open(os.path.join(a.results, "summary.md"), "w").write("\n".join(md) + "\n")
    json.dump(out, open(os.path.join(a.results, "amdahl.json"), "w"), indent=2)
    print("\n".join(md))
    print(f"\nwrote {a.results}/summary.md and amdahl.json")


if __name__ == "__main__":
    main()
