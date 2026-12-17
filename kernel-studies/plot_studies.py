#!/usr/bin/env python3
"""Charts for the kernel studies: speed-up with the issue author's kernel, and energy per call.

  python plot_studies.py      # writes results/author_kernel/speedup_vs_v0.png and results/energy/energy_per_call.png
"""
import csv
import os
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
INK, MUTED, GRID, AXIS, CONTEXT = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#a6a6a6"
SERIES = [("V3_r1w8", "V3 (ours, r1w8)", "#257de0"), ("AUTH", "issue author's kernel", "#f47230"),
          ("V2", "V2 (simple Triton)", "#00b894"), ("V1", "V1 (vLLM fused)", CONTEXT)]
ktok = FuncFormatter(lambda v, _: f"{v / 1024:g}K" if v >= 1024 else f"{v:g}")


def style():
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.titlesize": 10.5, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False})


def busy_clock():
    p = os.path.join(RES, "gpu_log.csv")
    if not os.path.exists(p):
        return None
    rows = [r for r in list(csv.reader(open(p)))[1:] if len(r) >= 5 and r[4].strip() != "0x0000000000000001"]
    return statistics.median(float(r[1].split()[0]) for r in rows) if rows else None


def speedup():
    t = {}
    for r in csv.DictReader(open(os.path.join(RES, "author_kernel", "bench_results.csv"))):
        t[(int(r["hidden_size"]), r["cache_mode"], int(r["num_tokens"]), r["variant"])] = float(r["median_us"])
    hidden, tokens = sorted({k[0] for k in t}), sorted({k[2] for k in t})
    fig, axes = plt.subplots(len(hidden), 2, figsize=(11, 3.6 * len(hidden)), sharey=True, squeeze=False)
    for row, H in enumerate(hidden):
        for col, cache in enumerate(("warm", "cold")):
            ax = axes[row, col]
            ax.axhline(1, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=1)
            for name, _, color in reversed(SERIES):
                pts = [(T, t[(H, cache, T, "V0")] / t[(H, cache, T, name)]) for T in tokens
                       if (H, cache, T, name) in t and (H, cache, T, "V0") in t]
                xs, ys = zip(*pts)
                ax.plot(xs, ys, color=color, lw=2, marker="o", ms=5, mec="white", mew=1.2, zorder=3)
            ax.set_xscale("log", base=2)
            ax.xaxis.set_major_locator(FixedLocator(tokens))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(ktok)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
            ax.grid(True, color=GRID, lw=1)
            ax.set_axisbelow(True)
            ax.set_title(f"H = {H}, {cache} cache", loc="left", color=INK)
            if col == 0:
                ax.set_ylabel("speed-up over V0")
            if row == len(hidden) - 1:
                ax.set_xlabel("tokens per call")
    handles = [Line2D([], [], color=c, lw=2, marker="o", ms=5, mec="white", label=l) for _, l, c in SERIES]
    handles.append(Line2D([], [], color=MUTED, lw=1.5, ls=(0, (6, 4)), label="V0 (unfused pair) = 1"))
    fig.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.01, 0.945), ncol=5)
    r = {c: [t[k[:3] + ("V3_r1w8",)] / t[k] for k in t if k[3] == "AUTH" and k[1] == c and k[:3] + ("V3_r1w8",) in t]
         for c in ("warm", "cold")}
    beat = all(t[k[:3] + ("V0",)] / t[k] > 1 for k in t if k[3] in ("AUTH", "V3_r1w8") and k[:3] + ("V0",) in t)
    fig.suptitle(f"V3 takes {min(r['warm']):.2f}-{max(r['warm']):.2f}x the issue author's kernel time warm, "
                 f"{min(r['cold']):.2f}-{max(r['cold']):.2f}x cold" + ("; both beat V0 at every size" if beat else ""),
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    clk = busy_clock()
    fig.text(0.01, 0.005, f"NVIDIA L4{f' at {clk:.0f} MHz' if clk else ''}, vLLM 0.34, BF16 with residual. Median "
             "latency, Part 3 timing. Above 1 = faster than V0.", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    out = os.path.join(RES, "author_kernel", "speedup_vs_v0.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote", out)


def energy():
    rows = list(csv.DictReader(open(os.path.join(RES, "energy", "energy.csv"))))
    e = {(r["variant"], int(r["num_tokens"])): float(r["energy_above_idle_uJ_per_call"]) for r in rows}
    watts = {(r["variant"], int(r["num_tokens"])): float(r["power_W"]) for r in rows}
    tokens = sorted({k[1] for k in e})
    order = [s for s in SERIES if any((s[0], T) in e for T in tokens)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.15, 1]})
    w = 0.15
    for i, (name, _, color) in enumerate(order):
        xs = [j + (i - (len(order) - 1) / 2) * (w + 0.02) for j in range(len(tokens))]
        a1.bar(xs, [e[(name, T)] / e[("V0", T)] for T in tokens], width=w, color=color, zorder=2)
    a1.axhline(1, color=MUTED, lw=1.5, ls=(0, (6, 4)), zorder=3)
    a1.set_xticks(range(len(tokens)))
    a1.set_xticklabels([ktok(T, None) for T in tokens], color=INK)
    a1.tick_params(axis="x", length=0)
    a1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
    a1.set_title("Energy per call, relative to V0", loc="left", color=INK)
    a1.set_xlabel("tokens per call")

    for name, _, color in [("V0", "V0 (unfused pair)", INK)] + order:
        xs = [T for T in tokens if (name, T) in e]
        a2.plot(xs, [e[(name, T)] for T in xs], color=color, lw=2, marker="o", ms=5, mec="white", mew=1.2, zorder=3)
    a2.set_xscale("log", base=2)
    a2.set_yscale("log")
    a2.xaxis.set_major_locator(FixedLocator(tokens))
    a2.xaxis.set_minor_locator(NullLocator())
    a2.xaxis.set_major_formatter(ktok)
    a2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}" if v >= 1 else f"{v:g}"))
    a2.set_title("Energy per call above idle (uJ, log scale)", loc="left", color=INK)
    a2.set_xlabel("tokens per call")
    for ax in (a1, a2):
        ax.grid(True, axis="y", color=GRID, lw=1)
        ax.set_axisbelow(True)
    handles = [Patch(color=c, label=l) for _, l, c in order]
    handles += [Line2D([], [], color=INK, lw=2, label="V0 (right panel)"),
                Line2D([], [], color=MUTED, lw=1.5, ls=(0, (6, 4)), label="V0 = 1 (left panel)")]
    fig.legend(handles=handles, frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.01, 0.9), ncol=6)

    r = [e[("V3_r1w8", T)] / e[("V0", T)] for T in tokens]
    capped = [T for T in tokens if max(watts[(v, T)] for v, *_ in order + [("V0",)] if (v, T) in watts) >= 70]
    clk = busy_clock()
    fig.suptitle(f"V3 uses {100 * (1 - max(r)):.0f}-{100 * (1 - min(r)):.0f}% less energy per call than V0",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    note = (f"NVIDIA L4, SM clock {f'locked at {clk:.0f} MHz' if clk else 'locked'}, H = 2048, BF16 with residual. "
            "NVML energy counter, idle power subtracted, median of 3 windows.")
    if capped:
        note += f" At {', '.join(f'{T:,}' for T in capped)} tokens the GPU reaches its 72 W power cap."
    fig.text(0.01, 0.01, note, fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 0.86))
    out = os.path.join(RES, "energy", "energy_per_call.png")
    fig.savefig(out, dpi=160)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    style()
    speedup()
    energy()
