#!/usr/bin/env python3
"""Chart: end-to-end gain measured with the plugin, next to the estimate from vllm-default-norm.

  python plot_gain.py [results/l4]      # writes <results>/measured_vs_estimate.png
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
ESTIMATE = os.path.join(REPO, "vllm-default-norm", "results", "l4", "amdahl.json")
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
MEASURED, RANGE = "#257de0", "#b6d5f8"
ROWS = [("prefill", "8x512", "prefill_8x512", "Prefill, 8 x 512 tokens"),
        ("prefill", "1x2048", None, "Prefill, 1 x 2,048 tokens"),
        ("decode", "b1", "decode_b1", "Decode, batch 1"),
        ("decode", "b8", "decode_b8", "Decode, batch 8"),
        ("decode", "b64", "decode_b64", "Decode, batch 64")]


def gain(off, on, kind, key):
    if kind == "prefill":
        return on["prefill"][key]["throughput_tok_s"]["median"] / off["prefill"][key]["throughput_tok_s"]["median"] - 1
    return off["decode"][key]["tpot_ms"]["median"] / on["decode"][key]["tpot_ms"]["median"] - 1


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "l4")
    off = json.load(open(os.path.join(d, "off", "bench_w8a8.json")))
    on = json.load(open(os.path.join(d, "on", "bench_w8a8.json")))
    est = json.load(open(ESTIMATE))
    rows = [(label, 100 * gain(off, on, kind, key), est.get(phase)) for kind, key, phase, label in ROWS
            if key in off[kind] and key in on[kind]]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False})
    fig, ax = plt.subplots(figsize=(10, 4.6))
    for y, (label, g, e) in enumerate(rows):
        if e:
            lo, hi = (100 * (v - 1) for v in e["expected_gain_range_fixed"])
            ax.barh(y, hi - lo, left=lo, height=0.34, color=RANGE, zorder=2)
            bound = 100 * (e["bound_s_inf"] - 1)
            ax.plot([bound, bound], [y - 0.22, y + 0.22], color=MUTED, lw=1.5, zorder=2)
        ax.plot(g, y, "o", color=MEASURED, ms=9, mec="white", mew=2, zorder=4)
        ax.text(g, y - 0.3, f"{g:+.1f}%", ha="center", va="bottom", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(left=0)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"+{v:g}%" if v else "0"))
    ax.grid(True, axis="x", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.set_xlabel("end-to-end speed-up with V3 (prefill: throughput; decode: time per output token)")
    handles = [Line2D([], [], ls="", marker="o", color=MEASURED, ms=8, mec="white", label="measured"),
               Patch(color=RANGE, label="estimate (cold to warm cache)"),
               Line2D([], [], color=MUTED, lw=1.5, label="upper limit (norm + quant take no time)")]
    ax.legend(handles=handles, frameon=False, fontsize=8.5, loc="lower right")

    rng = {label: [100 * (v - 1) for v in e["expected_gain_range_fixed"]] for label, _, e in rows if e}
    inside = [label for label, g, e in rows if e and rng[label][0] <= g <= rng[label][1]]
    short = {label: label.split(",")[0].lower() for label, *_ in rows}
    below = [short[label] for label, g, e in rows if e and g < rng[label][0]]
    title = f"V3 in vLLM: measured gain inside the estimate in {len(inside)} of {len(rng)} phases"
    if below:
        title += f"; {', '.join(below)} lands just below"
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.01, "Qwen3-1.7B W8A8 on the L4 at 1200 MHz, vLLM 0.34, plugin config r1w8, median of 5 repeats.\n"
             "Estimate: vllm-default-norm/results/l4/amdahl.json; there is none for 1 x 2,048 tokens.", fontsize=8,
             color=MUTED)
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    out = os.path.join(d, "measured_vs_estimate.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
