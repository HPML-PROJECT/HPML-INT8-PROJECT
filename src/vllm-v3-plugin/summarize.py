#!/usr/bin/env python3
import argparse
import csv
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PART4 = os.path.join(REPO, "part4_results_20261122_004608", "results")
ESTIMATE = [os.path.join(REPO, "vllm-default-norm", "results", "l4", "amdahl.json")]
PHASE_OF = {"8x512": "prefill_8x512", "b1": "decode_b1", "b8": "decode_b8", "b64": "decode_b64"}


def jload(p):
    return json.load(open(p)) if os.path.exists(p) else None


def kernel_calls(csv_path):
    g = {"vllm_int8_quant": 0, "v3_fused": 0, "norm_only": 0}
    if not os.path.exists(csv_path):
        return None
    for r in csv.DictReader(open(csv_path)):
        n, c = r["kernel"], int(float(r["calls"]))
        if "hpml_v3" in n:
            g["v3_fused"] += c
        elif "dynamic_scaled_int8_quant_kernel" in n:
            g["vllm_int8_quant"] += c
        elif r["category"] == "norm" and "fused_add_rms_norm" in n:
            g["norm_only"] += c
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(HERE, "results", "l4"))
    ap.add_argument("--estimate", help="amdahl.json from vllm-default-norm (default: found in the repository)")
    a = ap.parse_args()
    off_d, on_d = os.path.join(a.root, "off"), os.path.join(a.root, "on")
    md = ["# V3 inside vLLM (Qwen3-1.7B W8A8, L4, vLLM 0.34) - plugin on vs off\n"]

    b0, b1 = jload(os.path.join(off_d, "bench_w8a8.json")), jload(os.path.join(on_d, "bench_w8a8.json"))
    est = a.estimate or next((p for p in ESTIMATE if os.path.exists(p)), None)
    t6 = (jload(est) if est else None) or {}
    if not t6:
        print("warning: default-path estimate not found; the expected-gain column will be empty")
    amd = jload(os.path.join(PART4, "amdahl.json")) or {}
    rows = []
    if b0 and b1:
        md += ["## Speed (median of repeats; same tools and settings as Part 4)\n",
               f"| workload | off | on | measured gain | expected (default-path estimate, V3 "
               f"{os.environ.get('HPML_V3_CONFIG', 'r1w8')}) | bound (s = inf) |", "|---|---|---|---|---|---|"]
        for k, v in b0["prefill"].items():
            if k in b1["prefill"]:
                x, y = v["throughput_tok_s"]["median"], b1["prefill"][k]["throughput_tok_s"]["median"]
                rows.append(("prefill " + k, f"{x:,.0f} tok/s", f"{y:,.0f} tok/s", y / x - 1, PHASE_OF.get(k)))
        for k, v in b0["decode"].items():
            if k in b1["decode"]:
                x, y = v["tpot_ms"]["median"], b1["decode"][k]["tpot_ms"]["median"]
                rows.append(("decode " + k, f"{x:.2f} ms/tok", f"{y:.2f} ms/tok", x / y - 1, PHASE_OF.get(k)))
        cfg = os.environ.get("HPML_V3_CONFIG", "r1w8")
        t6cfg = next((v.get("v3_fixed_config") for v in t6.values() if isinstance(v, dict)), None)
        cfg_warn = (f"\n**The estimated gain is for V3 {t6cfg}, but this run used {cfg}: re-run "
                    f"`summarize_default_path.py --v3-fixed {cfg}` before comparing.**") if (t6cfg and t6cfg != cfg) else ""
        for name, s0, s1, g, ph in rows:
            p6 = t6.get(ph, {}) if ph else {}
            exp = p6.get("expected_gain_range_fixed") or p6.get("expected_gain_range")
            bound = amd.get(ph, {}).get("speedup", {}).get("f_fusable_gpu", {}).get("inf") if ph else None
            e = (f"{100 * (exp[0] - 1):+.1f}% to {100 * (exp[1] - 1):+.1f}%" if exp else
                 ("– (no matching phase in the estimate)" if (not ph and t6) else "– (estimate not found)"))
            bd = f"{100 * (bound - 1):+.1f}%" if bound else "–"
            md.append(f"| {name} | {s0} | {s1} | **{100 * g:+.1f}%** | {e} | {bd} |")
        rel = lambda x: x["stdev"] / x["median"]
        n_pre = max(rel(b["prefill"][k]["throughput_tok_s"]) for b in (b0, b1) for k in b["prefill"])
        n_dec = {k: max(rel(b["decode"][k]["tpot_ms"]) for b in (b0, b1) if k in b["decode"]) for k in b0["decode"]}
        if cfg_warn:
            md.append(cfg_warn)
        md.append(f"\nRepeat-to-repeat noise (stdev/median over the repeats, worst of off and on): prefill up to "
                  f"{100 * n_pre:.2f}%; decode " + ", ".join(f"{k} {100 * v:.2f}%" for k, v in n_dec.items()) +
                  ". Gains smaller than about twice the noise are within noise.")
        noise_of = lambda name: n_pre if name.startswith("prefill") else n_dec.get(name.split()[-1], n_pre)
        small = [name for name, _, _, g, _ in rows if abs(g) < 2 * noise_of(name)]
        md.append("Within noise: " + ", ".join(small) + "." if small else "No gain above is within noise.")

    pf0, pf1 = jload(os.path.join(off_d, "profile_w8a8.json")), jload(os.path.join(on_d, "profile_w8a8.json"))
    if pf0 and pf1:
        md += ["\n## In-model check: what V3 replaced, from the off and on profiles\n",
               "off = vLLM's default norm + the quant it feeds (the fusable part, as Part 4 measured it); on = the V3 "
               "kernel. Per call, us. GPU time = total kernel time of the phase.\n",
               "| phase | off: norm + quant per call | on: V3 per call | in-model speed-up | saving, % of GPU time | "
               "GPU time off -> on | measured gain | estimated s cold / warm |", "|---|---|---|---|---|---|---|---|"]
        gain_of = {PHASE_OF[k]: g for (_, _, _, g, ph), k in zip(rows, list(b0["prefill"]) + list(b0["decode"]))
                   if k in PHASE_OF} if rows else {}
        for ph in pf0["phases"]:
            if ph not in pf1["phases"]:
                continue
            m0, m1 = pf0["phases"][ph]["metrics"], pf1["phases"][ph]["metrics"]
            fu, n = m0["fusable"], max(m0["fusable"]["norm_n"], 1)
            off_us, on_us = fu["norm_us"] + fu["quant_us"], m1["by_cat_us"].get("norm_quant_fused", 0.0)
            n_v3 = max(m1["by_cat_n"].get("norm_quant_fused", 0), 1)
            if not on_us:
                continue
            sv = t6.get(ph, {}).get("s", {})
            sc = lambda c: sv.get(c, {}).get("s_fixed")
            s6 = f"{sc('cold'):.2f} / {sc('warm'):.2f}" if sc("cold") and sc("warm") else "–"
            g = gain_of.get(ph)
            md.append(f"| {ph} | {off_us / n:.1f} | {on_us / n_v3:.1f} | {(off_us / n) / (on_us / n_v3):.2f}x | "
                      f"{100 * (off_us - on_us) / m0['total_us']:.2f}% | {100 * (m1['total_us'] / m0['total_us'] - 1):+.2f}% | "
                      f"{f'{100 * g:+.1f}%' if g is not None else '–'} | {s6} |")
        verdicts = []
        for ph in pf0["phases"]:
            if ph not in pf1["phases"]:
                continue
            m0, m1 = pf0["phases"][ph]["metrics"], pf1["phases"][ph]["metrics"]
            v3_us = m1["by_cat_us"].get("norm_quant_fused")
            sv = t6.get(ph, {}).get("s", {})
            cold, warm = sv.get("cold", {}).get("s_fixed"), sv.get("warm", {}).get("s_fixed")
            exp = (t6.get(ph, {}).get("expected_gain_range_fixed") or t6.get(ph, {}).get("expected_gain_range"))
            g = gain_of.get(ph)
            if not (v3_us and cold and warm):
                continue
            fu = m0["fusable"]
            s_in = ((fu["norm_us"] + fu["quant_us"]) / max(fu["norm_n"], 1)) / (v3_us / max(m1["by_cat_n"]["norm_quant_fused"], 1))
            where = ("at or below the cold-cache value" if s_in <= cold * 1.05 else
                     "at or above the warm-cache value" if s_in >= warm * 0.95 else "between the cold- and warm-cache values")
            pos = ""
            if exp and g is not None:
                lo, hi = exp[0] - 1, exp[1] - 1
                pos = ("below" if g < lo else "above" if g > hi else "inside") + \
                      f" the expected range ({100 * lo:+.1f}% to {100 * hi:+.1f}%)"
            verdicts.append(f"- {ph}: in-model speed-up {s_in:.2f}x, {where} ({cold:.2f} / {warm:.2f})"
                            + (f"; measured gain {100 * g:+.1f}%, {pos}" if pos else "") + ".")
        if verdicts:
            md += ["\nIn-model speed-up against the estimate's cold- and warm-cache values, and measured gain against "
                   "the expected range:\n"] + verdicts
    else:
        md.append("(no speed results yet: run the bench steps)")

    md += ["\n## Kernel counts in one prefill forward (8 x 512 tokens), from the profiler\n",
           "| | vLLM INT8 quant launches | V3 fused launches | separate fused_add_rms_norm kernels |", "|---|---|---|---|"]
    for tag, d in (("off", off_d), ("on", on_d)):
        g = kernel_calls(os.path.join(d, "profile_w8a8_prefill_8x512_kernels.csv"))
        md.append(f"| {tag} | {g['vllm_int8_quant'] if g else '–'} | {g['v3_fused'] if g else '–'} | "
                  f"{g['norm_only'] if g else '–'} |")
    md.append("\nExpected with the plugin: quant launches 112 -> 56 (only o_proj and down_proj keep their own), "
              "56 V3 launches (2 per layer x 28), no separate add+RMSNorm kernels in the decoder layers. "
              "(The CSV lists the top kernels; very short ones may be missing.)")

    p_on = jload(os.path.join(on_d, "ppl_w8a8.json"))
    p_off = jload(os.path.join(off_d, "ppl_w8a8.json")) or jload(os.path.join(PART4, "ppl_w8a8.json"))
    md += ["\n## Accuracy (WikiText-2 perplexity, same windows as Part 4)\n"]
    if p_on and p_off:
        src = "this run" if os.path.exists(os.path.join(off_d, "ppl_w8a8.json")) else "Part 4"
        md.append(f"off ({src}): {p_off['ppl']:.3f} over {p_off['n_windows']} windows; on: {p_on['ppl']:.3f} over "
                  f"{p_on['n_windows']} windows; change {100 * (p_on['ppl'] / p_off['ppl'] - 1):+.2f}%.")
        if p_on["n_windows"] != p_off["n_windows"]:
            md.append("**Window counts differ: not comparable** (quick run on vs full Part 4 run).")
    else:
        md.append("(no perplexity yet)")

    sm = sorted(glob.glob(os.path.join(a.root, "smoke", "smoke_*_v31.json")))
    if sm:
        md.append("\n## Plugin status (smoke test)\n")
        for p in sm:
            s = json.load(open(p))
            md.append(f"- {os.path.basename(p)}: {s.get('plugin')}, layers {s.get('layers')}")
        sj = lambda m, v: jload(os.path.join(a.root, "smoke", f"smoke_{m}_v3{v}.json"))
        def same(x, y):
            return [next((j for j, (u, v) in enumerate(zip(t0, t1)) if u != v), len(t0))
                    for t0, t1 in zip(x["tokens"], y["tokens"])]
        cmp = [(f"{m}: plugin off vs on", sj(m, 0), sj(m, 1)) for m in ("eager", "graphs")]
        cmp.append(("stock vLLM (plugin off): eager vs compiled", sj("eager", 0), sj("graphs", 0)))
        lines = [f"- {name}: first identical greedy tokens per prompt {same(x, y)} (of {len(x['tokens'][0])})"
                 for name, x, y in cmp if x and y]
        if lines:
            md += ["\nGreedy outputs (4 prompts, 32 tokens):\n"] + lines
            md.append("\nGreedy outputs are listed for reference only; perplexity is the accuracy measure.")

    out = os.path.join(a.root, "summary.md")
    open(out, "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
