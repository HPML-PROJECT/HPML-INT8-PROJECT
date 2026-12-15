#!/usr/bin/env python3
"""
Tables and charts for Tasks 5 and 9 from one or more result folders of bench_v1fix_fp8.py (one per GPU).

  python summarize_tasks.py results/l4_task5_9 results/l40s_task5_9 --out results/summary_task5_9

Task 5 answer: in V1's slow zone (V1c / V0 > 1.1), is the fixed copy (V1c_b256_v8) still slower than V0?
Task 9 answer: is fused FP8 (F8_V1c / F8_V0) slow in the same places as fused INT8 (V1c / V0)?
All numbers are time / unfused baseline of the same format (median latency; < 1 = faster than the unfused pair).
"""
import argparse
import csv
import json
import os
from collections import defaultdict

TASK5 = ["V1", "V1c", "V1c_b256", "V1c_v8", "V1c_b256_v8"]
TASK9 = ["F8_V1c", "F8_V1c_b256_v8"]
SLOW = 1.10   # "slower than V0" threshold, as in the Part 1 crossover table


def load(folder):
    env = json.load(open(os.path.join(folder, "env.json")))["env"]
    t = defaultdict(dict)    # (H, T, cache) -> variant -> median_us
    for r in csv.DictReader(open(os.path.join(folder, "bench_results.csv"))):
        v = "V3" if r["variant"].startswith("V3_") else r["variant"]
        t[(int(r["hidden_size"]), int(r["num_tokens"]), r["cache_mode"])][v] = float(r["median_us"])
    checks = list(csv.DictReader(open(os.path.join(folder, "correctness.csv"))))
    return env, t, checks


def ratio(row, v, base):
    return row[v] / row[base] if v in row and base in row else None


def fmt(x):
    return "–" if x is None else (f"**{x:.2f}**" if x > SLOW else f"{x:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default="results/summary_task5_9")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    md = ["# Tasks 5 and 9: fixed V1 and fused FP8 (time / unfused baseline, median; **bold** = >1.10, slower)\n"]
    findings, plot_data = [], []
    for folder in a.folders:
        env, t, checks = load(folder)
        gpu, l2 = env["gpu"], env.get("l2_cache_MB", 0)
        counted = [c for c in checks if c.get("compared_to") != "V1"]   # vs installed V1 = informational
        npass = sum(1 for c in counted if c.get("passed") in ("True", "1"))
        md.append(f"\n## {gpu} (L2 {l2:.0f} MB) - {folder}\n")
        md.append(f"Stack: torch {env['torch_version']}, CUDA {env['cuda_version']}, vLLM {env['vllm_version']}, "
                  f"Triton {env['triton_version']}. Correctness: {npass}/{len(counted)} checks passed "
                  f"(comparisons with the installed V1 are reported separately).\n")
        ident = [c for c in checks if c["variant"] == "V1c" and c["compared_to"] == "V1"]
        if ident:
            n = sum(1 for c in ident if c.get("bit_identical") == "1")
            md.append(f"V1c (vLLM 0.34 copy) is bit-identical to the installed V1 at {n}/{len(ident)} shapes.\n")
        for H in sorted({k[0] for k in t}):
            for cache in ("warm", "cold"):
                keys = sorted(k for k in t if k[0] == H and k[2] == cache)
                if not keys:
                    continue
                cols5 = [c for c in TASK5 + ["V3"] if any(c in t[k] for k in keys)]
                cols9 = [c for c in TASK9 if any(c in t[k] for k in keys)]
                hdr = ["T", "MB"] + [f"{c}/V0" for c in cols5] + [f"{c}/F8_V0" for c in cols9]
                md.append(f"\n**H={H}, {cache} cache**\n\n| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
                slow, fixed_ok, fp8_slow = 0, 0, 0
                for k in keys:
                    row = t[k]
                    T = k[1]
                    mb = T * H * 5 / 2**20
                    r5 = [ratio(row, c, "V0") for c in cols5]
                    r9 = [ratio(row, c, "F8_V0") for c in cols9]
                    md.append("| " + " | ".join([str(T), f"{mb:.1f}"] + [fmt(x) for x in r5 + r9]) + " |")
                    v1c, fix = ratio(row, "V1c", "V0"), ratio(row, "V1c_b256_v8", "V0")
                    f8 = ratio(row, "F8_V1c", "F8_V0")
                    if v1c and v1c > SLOW:
                        slow += 1
                        fixed_ok += int(fix is not None and fix <= 1.0)
                        fp8_slow += int(f8 is not None and f8 > SLOW)
                    plot_data.append(dict(gpu=gpu, l2=l2, H=H, cache=cache, T=T, mb=mb,
                                          **{c: x for c, x in zip(cols5, r5)}, **{c: x for c, x in zip(cols9, r9)}))
                if slow:
                    findings.append(f"{gpu}, H={H}, {cache}: V1c slower than V0 at {slow} sizes; the fixed copy "
                                    f"(256 threads + 16 B loads) is no slower than V0 at {fixed_ok} of them"
                                    + (f"; fused FP8 is also slow at {fp8_slow} of them" if cols9 else ""))
                else:
                    findings.append(f"{gpu}, H={H}, {cache}: V1c is not slower than V0 at any size")
    md.append("\n## Findings\n")
    md += [f"- {f}" for f in findings]
    with open(os.path.join(a.out, "task5_9_summary.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.join(a.out, "task5_9_ratios.csv"), "w", newline="") as f:
        cols = sorted({k for r in plot_data for k in r}, key=lambda c: (c not in ("gpu", "l2", "H", "cache", "T", "mb"), c))
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(plot_data)
    print("\n".join(findings))
    print(f"wrote {a.out}/task5_9_summary.md and task5_9_ratios.csv")
    plots(plot_data, a.out)


def plots(data, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as e:
        print("matplotlib unavailable, no plots:", e)
        return
    groups = defaultdict(list)
    for r in data:
        groups[(r["gpu"], r["H"])].append(r)
    for (gpu, H), rows in groups.items():
        for task, cols, base in (("task5", ["V1c", "V1c_b256", "V1c_v8", "V1c_b256_v8", "V3"], "V0"),
                                 ("task9", ["V1c", "F8_V1c", "F8_V1c_b256_v8", "V3"], "")):
            if task == "task9" and not any(r.get("F8_V1c") for r in rows):
                continue
            fig, ax = plt.subplots(figsize=(7, 4.2))
            for c in cols:
                for cache, ls in (("warm", "-"), ("cold", "--")):
                    pts = sorted((r["mb"], r[c]) for r in rows if r["cache"] == cache and r.get(c))
                    if pts:
                        lbl = f"{c}/{'F8_V0' if c.startswith('F8') else 'V0'}" + f" ({cache})"
                        ax.plot([p[0] for p in pts], [p[1] for p in pts], ls, marker="o", ms=3, label=lbl)
            ax.axhline(1.0, color="grey", lw=0.8)
            ax.axvline(rows[0]["l2"], color="red", lw=0.8, ls=":", label=f"L2 = {rows[0]['l2']:.0f} MB")
            ax.set_xscale("log")
            ax.set_xlabel("memory footprint 5*T*H (MB)")
            ax.set_ylabel("time / unfused baseline (median)")
            title = {"task5": "Task 5: original vs fixed V1 copy", "task9": "Task 9: fused FP8 vs fused INT8"}[task]
            ax.set_title(f"{title} - {gpu}, H={H}")
            ax.legend(fontsize=7, ncol=2)
            fig.tight_layout()
            name = f"{task}_{gpu.replace(' ', '_')}_H{H}.png"
            fig.savefig(os.path.join(out, name), dpi=150)
            plt.close(fig)
            print("plot", name)


if __name__ == "__main__":
    main()
