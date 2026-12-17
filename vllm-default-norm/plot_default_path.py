#!/usr/bin/env python3
"""Chart: V3 and vLLM's default norm + quant path, each relative to V0, across token counts.

  python plot_default_path.py [results/l4]      # writes <results>/default_path_vs_v0_v3.png
"""
import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = [("IND", "vLLM default path", "#f47230"), ("V3_r1w8", "V3 (r1w8)", "#257de0")]


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "results", "l4")
    t = {}
    for r in csv.DictReader(open(os.path.join(d, "bench_results.csv"))):
        t[(int(r["hidden_size"]), r["cache_mode"], int(r["num_tokens"]), r["variant"])] = float(r["median_us"])
    hidden = sorted({k[0] for k in t})
    tokens = sorted({k[2] for k in t})

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlesize": 10.5, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(len(hidden), 2, figsize=(11, 3.6 * len(hidden)), sharey=True, squeeze=False)
    for row, H in enumerate(hidden):
        for col, cache in enumerate(("warm", "cold")):
            ax = axes[row, col]
            ax.axhline(1, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
            for name, label, color in SERIES:
                pts = [(T, t[(H, cache, T, name)] / t[(H, cache, T, "V0")]) for T in tokens
                       if (H, cache, T, name) in t and (H, cache, T, "V0") in t]
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=color, lw=2, marker="o", ms=5, mec="white", mew=1.2, zorder=3,
                        solid_joinstyle="round", solid_capstyle="round")
            ax.set_xscale("log", base=2)
            ax.set_yscale("log")
            ax.xaxis.set_major_locator(FixedLocator(tokens))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1024:g}K" if v >= 1024 else f"{v:g}"))
            ax.yaxis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2]))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
            ax.set_ylim(0.2, 3)
            ax.tick_params(axis="x", labelsize=8)
            ax.grid(True, which="major", color=GRID, lw=1)
            ax.set_axisbelow(True)
            ax.set_title(f"H = {H}, {cache} cache", loc="left", color=INK)
            if col == 0:
                ax.set_ylabel("time relative to V0 (log scale)")
            if row == len(hidden) - 1:
                ax.set_xlabel("tokens per call")
    handles = [Line2D([], [], color=c, lw=2, marker="o", ms=5, mec="white", label=l) for _, l, c in SERIES]
    handles.append(Line2D([], [], color=MUTED, lw=1.5, ls=(0, (6, 4)), label="V0 (vLLM's CUDA norm, then quant)"))
    fig.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.01, 0.945),
               ncol=3)

    rel = lambda v, c, T: t[(2048, c, T, v)] / t[(2048, c, T, "V0")]
    ind = [rel("IND", "warm", T) for T in tokens if T <= 4096]
    v3_wins = {c: all(rel("V3_r1w8", c, T) < min(1, rel("IND", c, T)) for T in tokens) for c in ("warm", "cold")}
    tail = ("V3 beats both everywhere" if all(v3_wins.values()) else
            "with a warm cache V3 beats both" if v3_wins["warm"] else
            "V3 does not win everywhere")
    fig.suptitle(f"H = 2048: the default path is {min(ind):.1f}-{max(ind):.1f}x slower than V0 up to 4K tokens; "
                 f"{tail}", x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.005, "NVIDIA L4 at 1200 MHz, vLLM 0.34, BF16 with residual. Default path = Inductor-compiled "
             "norm, then vLLM's CUDA INT8 quant (what the compiled model runs). Median latency.", fontsize=8,
             color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    out = os.path.join(d, "default_path_vs_v0_v3.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
