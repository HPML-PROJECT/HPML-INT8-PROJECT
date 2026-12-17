#!/usr/bin/env python3
"""Chart of the V0-V3 Nsight Compute measures, one figure per GPU.

  python plot_ncu.py            # every results/<gpu>_ncu/ncu_summary.csv -> results/<gpu>_ncu/ncu_comparison.png
"""
import csv
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RAMP = ["#84b9f3", "#257de0", "#0f4a96"]
VARIANTS = ["V0", "V1", "V2", "V3"]
PANELS = [("time_ratio", "Kernel time, relative to V0", "x", True),
          ("inst_vs_V0", "Instructions executed, relative to V0", "x", True),
          ("B_per_ld_inst", "Bytes per global load instruction", "", False),
          ("occ_ach_%", "Achieved occupancy (%)", "", False)]


def span(xs, fmt):
    lo, hi = format(min(xs), fmt), format(max(xs), fmt)
    return lo if lo == hi else f"{lo}-{hi}"


def style():
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlesize": 10.5, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False})


def load(path, cache="warm"):
    rows = [r for r in csv.DictReader(open(path)) if r["cache"] == cache]
    v0 = {r["T"]: float(r["time_us"]) for r in rows if r["variant"] == "V0"}
    for r in rows:
        r["time_ratio"] = float(r["time_us"]) / v0[r["T"]]
    return rows, sorted({r["T"] for r in rows}, key=int)


def plot(path):
    rows, tokens = load(path)
    gpu = rows[0]["gpu"].replace("NVIDIA_", "NVIDIA ").replace("_", "-")
    val = {(r["variant"], r["T"], k): float(r[k]) for r in rows for k, *_ in PANELS}
    inst = [val[("V1", t, "inst_vs_V0")] for t in tokens]
    fast = [val[(v, t, "inst_vs_V0")] for v in ("V2", "V3") for t in tokens]

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    w = 0.16
    for ax, (key, title, unit, ratio) in zip(axes.flat, PANELS):
        for i, t in enumerate(tokens):
            xs = [j + (i - 1) * (w + 0.02) for j in range(len(VARIANTS))]
            ys = [val[(v, t, key)] for v in VARIANTS]
            ax.bar(xs, ys, width=w, color=RAMP[i], zorder=2)
            labels = {f"{val[('V1', u, key)]:.1f}" for u in tokens}
            if ratio and (len(labels) > 1 or i == len(tokens) // 2):
                ax.text(xs[1], ys[1], f"{ys[1]:.1f}x", ha="center", va="bottom", fontsize=8, color=INK)
        if ratio:
            ax.axhline(1, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=3)
            ax.text(len(VARIANTS) - 0.55, 1, "V0 = 1", va="bottom", ha="right", fontsize=8, color=MUTED)
        ax.set_xticks(range(len(VARIANTS)))
        ax.set_xticklabels(VARIANTS, color=INK)
        ax.tick_params(axis="x", length=0)
        ax.grid(True, axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", color=INK)
        ax.margins(y=0.12)
        if unit:
            ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}{unit}"))
    handles = [Patch(color=RAMP[i], label=f"{int(t):,} tokens") for i, t in enumerate(tokens)]
    axes[0, 1].legend(handles=handles, frameon=False, fontsize=8, loc="upper right")
    fig.suptitle(f"V1 runs {span(inst, '.1f')}x V0's instructions; V2 and V3 run {span(fast, '.2f')}x  ({gpu})",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.005, "Nsight Compute, warm L2, H = 2048, BF16 with residual, clock locked to base by ncu. "
             "V1 = vLLM's fused kernel, V0 = the unfused pair, V2/V3 = Triton.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    out = os.path.join(os.path.dirname(path), "ncu_comparison.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote", out)


def main():
    style()
    paths = sorted(glob.glob(os.path.join(HERE, "results", "*_ncu", "ncu_summary.csv")))
    if not paths:
        raise SystemExit("no results/<gpu>_ncu/ncu_summary.csv found")
    for p in paths:
        plot(p)


if __name__ == "__main__":
    main()
