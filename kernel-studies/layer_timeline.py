#!/usr/bin/env python3
import argparse
import os
from collections import Counter, defaultdict

import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get("HPML_REPO", os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "vllm-evaluation"))
from vllm_eval import analysis as A  # noqa: E402

COLORS = {"gemm": "#4C78A8", "norm": "#F58518", "quant": "#E45756", "norm_quant_fused": "#54A24B",
          "attention": "#B279A2", "activation": "#EECA3B", "rope": "#9D755D", "memory": "#BAB0AC",
          "other": "#79706E"}


def load(trace):
    ev = [e for e in A.load_gpu_events(trace) if e["cat"] == "kernel"]
    ev.sort(key=lambda e: e["ts"])
    for e in ev:
        e["kind"] = A.classify(e["name"], e["cat"])
    return ev


def int8_gemms(ev):
    return [i for i, e in enumerate(ev) if e["kind"] == "gemm"
            and ("signed char" in e["name"] or "int8" in e["name"].lower() or "i8" in e["name"].lower())]


def layer_window(ev, k):
    gemm = int8_gemms(ev)
    if len(gemm) < 4 * (k + 1):
        raise SystemExit(f"only {len(gemm)} INT8 GEMMs in the trace: cannot find layer {k}")
    end = gemm[4 * k + 3]
    if k > 0:
        start = gemm[4 * k - 1] + 1
    else:
        start = gemm[0]
        while start > 0 and ev[start - 1]["kind"] in ("norm", "quant", "norm_quant_fused"):
            start -= 1
    return ev[start:end + 1], len(gemm)


def short(n, k=48):
    n = n.replace("void ", "")
    return n if len(n) <= k else n[:k - 3] + "..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(REPO, "vllm-v3-plugin", "results", "l4"))
    ap.add_argument("--layer", type=int, default=None, help="decoder layer (default: middle layer)")
    ap.add_argument("--out-dir", default="results/layer_timeline")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    runs = {}
    for tag in ("off", "on"):
        p = os.path.join(a.root, tag, "traces", "w8a8_prefill.json")
        if not os.path.exists(p):
            raise SystemExit(f"missing {p}: run the plugin's profile steps (vllm-v3-plugin/run_l4.sh keeps the traces)")
        runs[tag] = load(p)
    ngemm = len(int8_gemms(runs["off"]))
    k = a.layer if a.layer is not None else max(0, (ngemm // 4) // 2)

    md = [f"# One decoder layer before and after V3 (prefill 8 x 512 tokens, layer {k})\n"]
    win = {}
    for tag, ev in runs.items():
        w, n = layer_window(ev, k)
        t0 = w[0]["ts"]
        win[tag] = (w, t0)
        span = w[-1]["ts"] + w[-1]["dur"] - t0
        busy = sum(e["dur"] for e in w)
        md += [f"\n## Plugin {tag}: {len(w)} kernels, span {span:.1f} us, kernel time {busy:.1f} us\n",
               "| # | kernel | category | start (us) | duration (us) |", "|---|---|---|---|---|"]
        for i, e in enumerate(w):
            md.append(f"| {i} | `{short(e['name'], 70)}` | {e['kind']} | {e['ts'] - t0:.1f} | {e['dur']:.1f} |")

    md += ["\n## Whole prefill forward pass\n", "| category | kernels off | kernels on | time off (us) | time on (us) |",
           "|---|---|---|---|---|"]
    agg = {}
    for tag, ev in runs.items():
        agg[tag] = (Counter(e["kind"] for e in ev), defaultdict(float))
        for e in ev:
            agg[tag][1][e["kind"]] += e["dur"]
    for c in COLORS:
        if agg["off"][0][c] or agg["on"][0][c]:
            md.append(f"| {c} | {agg['off'][0][c]} | {agg['on'][0][c]} | {agg['off'][1][c]:.0f} | {agg['on'][1][c]:.0f} |")
    tot = {t: sum(agg[t][1].values()) for t in agg}
    md.append(f"| **total** | {sum(agg['off'][0].values())} | {sum(agg['on'][0].values())} | {tot['off']:.0f} | "
              f"{tot['on']:.0f} ({100 * (tot['on'] / tot['off'] - 1):+.1f}%) |")
    md.append("\nExpected: with the plugin each layer loses its two add+RMSNorm kernels and two of its four INT8 quant "
              "kernels, and gains two V3 kernels (norm_quant_fused); GEMMs and attention are unchanged.")
    open(os.path.join(a.out_dir, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md[:3]))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
    except Exception as e:
        print("matplotlib unavailable, no figure:", e)
        return
    fig, ax = plt.subplots(figsize=(13, 3.2))
    for row, tag in enumerate(("on", "off")):
        w, t0 = win[tag]
        for e in w:
            x = e["ts"] - t0
            ax.broken_barh([(x, max(e["dur"], 0.3))], (row - 0.35, 0.7), facecolors=COLORS.get(e["kind"], "#999"),
                           edgecolor="white", linewidth=0.5)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["with V3", "stock vLLM"])
    ax.set_xlabel("time within the layer (us)")
    ax.set_title(f"Qwen3-1.7B W8A8, one decoder layer (layer {k}), prefill 8 x 512 tokens, L4")
    used = sorted({e["kind"] for t in win for e in win[t][0]})
    ax.legend(handles=[Patch(color=COLORS[c], label=c) for c in used], ncol=len(used), fontsize=8,
              loc="upper center", bbox_to_anchor=(0.5, -0.32))
    fig.tight_layout()
    out = os.path.join(a.out_dir, f"timeline_layer{k}.png")
    fig.savefig(out, dpi=150)
    print("wrote", out, "and", os.path.join(a.out_dir, "summary.md"))


if __name__ == "__main__":
    main()
