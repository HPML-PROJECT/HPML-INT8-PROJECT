#!/usr/bin/env python3
"""
Tasks 2, 7 and 8 of the remaining work plan (no GPU needed): the cross-GPU analysis of the Part 3 runs.

  Task 2  V1/V0 (vLLM's fused kernel vs the unfused pair) against the kernel's working set on the A6000, L4 and L40S,
          where the slow zone ends on each GPU, and the best V3 config per GPU.
  Task 7  the crossover formula  tokens* = L2 / (5 x H)  against the measured crossovers.
  Task 8  where vLLM's default per-step token counts fall: in or out of the slow zone, per GPU.

Data: triton-v3/results/{a6000,l4,l40s}_cu129/ (Nrushad's runs). All three use ONE software stack (vLLM 0.23,
torch 2.11+cu129, Triton 3.6, CUDA 12.9), so they compare with each other. The GPUs differ and the clock was not
controlled, so only ratios are compared across GPUs, never raw times. The midpoint L4 run (vLLM 0.34, CUDA 13.0,
1200 MHz) is NOT used here.

  python cross-gpu-analysis/analyze_crossgpu.py          # writes cross-gpu-analysis/results/
"""
import csv
import json
import math
import os
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
OUT = os.path.join(HERE, "results")
GPUS = ["a6000", "l4", "l40s"]                       # ordered by L2 size: 6, 48, 96 MiB
LABEL = {"a6000": "RTX A6000", "l4": "L4", "l40s": "L40S"}
COLOR = {"a6000": "#257de0", "l4": "#f47230", "l40s": "#00b894"}   # categorical slots 1-3 (all-pairs validated)
BYTES_PER_ELEM = 5     # working set per element: x (2 B) + residual (2 B, updated in place) + INT8 output (1 B)
MiB = 2 ** 20

# vLLM 0.34 defaults for a GPU below 70 GiB (all three here). Source: vllm/engine/arg_utils.py at v0.34.0, the
# get_batch_defaults tables (read as a summary, not verbatim: re-check before quoting in the report).
VLLM_DEFAULTS = {
    "max_num_seqs": 256,                       # decode: one token per running request, so a decode step is 1..256
    "max_num_batched_tokens_server": 2048,     # `vllm serve` (OpenAI API server): step budget
    "max_num_batched_tokens_offline": 8192,    # `LLM(...)` class: step budget
    "max_cudagraph_capture_size": 512,         # compilation.py docstring (verbatim): capped at 512 by default
}
PART4 = {"prefill_tokens": 4096, "decode_batches": [1, 8, 64], "max_num_batched_tokens": 8192, "max_num_seqs": 64}


def load():
    data, env = {}, {}
    for g in GPUS:
        d = os.path.join(REPO, "triton-v3", "results", f"{g}_cu129")
        env[g] = json.load(open(os.path.join(d, "env.json")))["env"]
        t = defaultdict(dict)
        for r in csv.DictReader(open(os.path.join(d, "bench_results.csv"))):
            if r["dtype"] != "bf16" or r["residual"] != "1":
                continue
            t[(int(r["hidden_size"]), r["cache_mode"], int(r["num_tokens"]))][r["variant"]] = float(r["median_us"])
        data[g] = t
    return data, env


def ws_mib(T, H):
    return BYTES_PER_ELEM * T * H / MiB


def curve(t, H, cache="warm"):
    """[(T, V1/V0)] sorted by T."""
    pts = [(T, v["V1"] / v["V0"]) for (h, c, T), v in t.items() if h == H and c == cache and "V1" in v and "V0" in v]
    return sorted(pts)


def crossing(pts):
    """Upper end of the slow zone: the last T with V1/V0 > 1 and the next T, plus a log-log interpolation of
    where V1/V0 = 1 between them. Returns (T_lo, T_hi, T_interp) or None if V1 is never slower."""
    slow = [i for i, (_, r) in enumerate(pts) if r > 1.0]
    if not slow:
        return None
    i = slow[-1]
    if i + 1 >= len(pts):
        return (pts[i][0], None, None)
    (t0, r0), (t1, r1) = pts[i], pts[i + 1]
    f = math.log(r0) / (math.log(r0) - math.log(r1))
    return (t0, t1, math.exp(math.log(t0) + f * (math.log(t1) - math.log(t0))))


def lower_crossing(pts):
    """Lower end of the slow zone (below it, one fused launch beats two small ones)."""
    slow = [i for i, (_, r) in enumerate(pts) if r > 1.0]
    if not slow or slow[0] == 0:
        return None
    i = slow[0]
    (t0, r0), (t1, r1) = pts[i - 1], pts[i]
    f = math.log(r0) / (math.log(r0) - math.log(r1))
    return (t0, t1, math.exp(math.log(t0) + f * (math.log(t1) - math.log(t0))))


def ratio_at(pts, T):
    """V1/V0 at T, log-log interpolated between measured sizes (None outside the grid)."""
    for (t0, r0), (t1, r1) in zip(pts, pts[1:]):
        if t0 <= T <= t1:
            if T == t0:
                return r0
            f = (math.log(T) - math.log(t0)) / (math.log(t1) - math.log(t0))
            return math.exp(math.log(r0) + f * (math.log(r1) - math.log(r0)))
    return None


def best_v3(t):
    """Geometric-mean time of each V3 config over every shape, warm and cold together; and wins per shape."""
    by = defaultdict(list)
    wins = defaultdict(int)
    for k, v in t.items():
        v3 = {n: u for n, u in v.items() if n.startswith("V3_")}
        for n, u in v3.items():
            by[n].append(u)
        if v3:
            wins[min(v3, key=v3.get)] += 1
    gm = {n: math.exp(sum(map(math.log, us)) / len(us)) for n, us in by.items()}
    return sorted(gm.items(), key=lambda kv: kv[1]), dict(wins), len(t)


def fmt_t(x):
    return "–" if x is None else f"{x:,.0f}"


def main():
    os.makedirs(OUT, exist_ok=True)
    data, env = load()
    l2 = {g: env[g]["l2_cache_MB"] for g in GPUS}          # MiB, from torch device properties
    md = ["# Cross-GPU analysis: Tasks 2, 7 and 8\n",
          "Data: Nrushad's Part 3 runs on the RTX A6000, L4 and L40S (`triton-v3/results/<gpu>_cu129/`), all on one "
          "software stack (vLLM 0.23, torch 2.11+cu129, Triton 3.6, CUDA 12.9). BF16, residual add on, warm L2 unless "
          "stated; V1/V0 = time of vLLM's fused kernel / time of the unfused pair (> 1: the fused kernel is slower). "
          "The GPUs differ and the clock was not controlled, so only ratios are compared across GPUs. The midpoint L4 "
          "run (vLLM 0.34, CUDA 13.0, 1200 MHz) is a different stack and is not mixed in.\n",
          "Working set = 5 bytes x tokens x hidden size (x and residual in BF16, residual updated in place, INT8 out).\n"]

    # ---------------- Task 2 ----------------
    summary = {}
    md += ["## Task 2: the slow zone ends near each GPU's L2 size\n",
           "| GPU | L2 (MiB) | H | worst V1/V0 (at T) | slow zone (V1/V0 > 1), tokens | slow zone ends, working set (MiB) | "
           "end / L2 | cold cache: worst V1/V0 |",
           "|---|---|---|---|---|---|---|---|"]
    for g in GPUS:
        for H in (2048, 4096):
            pts = curve(data[g], H)
            cold = curve(data[g], H, "cold")
            hi, lo = crossing(pts), lower_crossing(pts)
            worst = max(pts, key=lambda p: p[1])
            end_mib = ws_mib(hi[2], H) if hi and hi[2] else None
            summary[(g, H)] = dict(pts=pts, hi=hi, lo=lo, worst=worst, end_mib=end_mib)
            zone = (f"{fmt_t(lo[2]) if lo else '≤' + fmt_t(pts[0][0])} to {fmt_t(hi[2])} "
                    f"(measured between {fmt_t(hi[0])} and {fmt_t(hi[1])})") if hi else "never slower"
            md.append(f"| {LABEL[g]} | {l2[g]:.0f} | {H} | {worst[1]:.2f}x (T={worst[0]:,}) | {zone} | "
                      f"{end_mib:.0f} ({ws_mib(hi[0], H):.0f}–{ws_mib(hi[1], H):.0f}) | {end_mib / l2[g]:.1f}x | "
                      f"{max(r for _, r in cold):.2f}x |" if hi else f"| {LABEL[g]} | {l2[g]:.0f} | {H} | – | – | – | – | – |")
    ends = {k: s["end_mib"] / l2[k[0]] for k, s in summary.items()}
    grow = [summary[("l40s", H)]["hi"][2] / summary[("a6000", H)]["hi"][2] for H in (2048, 4096)]
    cold_worst = max(max(r for _, r in curve(data[g], H, "cold")) for g in GPUS for H in (2048, 4096))
    md += ["\nZone ends are log-log interpolations between the two measured sizes around V1/V0 = 1 (the brackets give "
           f"the measured sizes). Read: the slow zone exists on all three GPUs and ends at a working set of "
           f"{min(ends.values()):.1f}-{max(ends.values()):.1f}x the L2 size. From the 6 MiB A6000 to the 96 MiB L40S "
           f"(16x the L2) the end moves {min(grow):.0f}-{max(grow):.0f}x in tokens: the right direction and order, not "
           f"proportional. The worst slowdown also grows with L2 (1.4-1.75x on the A6000, up to 2.15x on the L4 and "
           f"L40S). With a cold L2 the fused kernel is at most {cold_worst:.2f}x slower, as on the midpoint L4. This "
           "supports H2 (L2 decides when V1 is slow) and H3 (where it happens differs by GPU).\n"]

    md += ["### V1/V0 at every measured size (warm L2)\n", "| GPU | H | " + " | ".join(f"T={T:,}" for T, _ in
                                                                                    summary[("l4", 2048)]["pts"]) + " |",
           "|---|---|" + "---|" * len(summary[("l4", 2048)]["pts"])]
    for g in GPUS:
        for H in (2048, 4096):
            md.append(f"| {LABEL[g]} | {H} | " + " | ".join(f"{r:.2f}" for _, r in summary[(g, H)]["pts"]) + " |")

    md += ["\n### Best V3 config per GPU\n",
           "| GPU | best config (geo-mean time, us) | runner-up | fastest config per shape (wins out of shapes) |",
           "|---|---|---|---|"]
    bestcfg = {}
    for g in GPUS:
        gm, wins, n = best_v3(data[g])
        bestcfg[g] = gm[0][0][3:]
        md.append(f"| {LABEL[g]} | **{gm[0][0][3:]}** ({gm[0][1]:.1f}) | {gm[1][0][3:]} ({gm[1][1]:.1f}) | "
                  + ", ".join(f"{k[3:]} {v}" for k, v in sorted(wins.items(), key=lambda kv: -kv[1])) + f" (of {n}) |")
    md.append("\nGeo-mean over all 32 shapes (2 hidden sizes x 8 token counts x warm/cold). The same config wins on "
              "every GPU, so \"tuned per GPU\" here means one config serves all three; per-shape winners vary.\n"
              if len(set(bestcfg.values())) == 1 else "\nThe best config differs between GPUs.\n")

    # ---------------- Task 7 ----------------
    md += ["## Task 7: the formula tokens* = L2 / (5 x H)\n",
           "Predicts where the working set reaches the L2 size. \"Inside\" = the prediction falls between the two "
           "measured sizes around the crossover; the grid is coarse, so that is all \"matches\" can mean.\n",
           "| GPU | H | predicted tokens* | measured crossover (interpolated) | measured between | inside? | "
           "measured / predicted |", "|---|---|---|---|---|---|---|"]
    t7 = []
    for g in GPUS:
        for H in (2048, 4096):
            pred = l2[g] * MiB / (BYTES_PER_ELEM * H)
            hi = summary[(g, H)]["hi"]
            inside = hi[0] <= pred <= hi[1]
            t7.append(dict(gpu=g, H=H, predicted=pred, measured=hi[2], lo=hi[0], hi=hi[1], inside=inside))
            md.append(f"| {LABEL[g]} | {H} | {pred:,.0f} | {hi[2]:,.0f} | {hi[0]:,}–{hi[1]:,} | "
                      f"{'yes' if inside else '**no**'} | {hi[2] / pred:.2f} |")
    n_in = sum(r["inside"] for r in t7)
    ratios = [r["measured"] / r["predicted"] for r in t7]
    md.append(f"\n{n_in} of 6 predictions fall inside the measured bracket. Measured / predicted ranges from "
              f"{min(ratios):.2f} to {max(ratios):.2f}, so the formula is right to within about 2x on every GPU, but "
              "not exact. The two misses go opposite ways. On the A6000 (H=2048) V1 is still slightly slower (1.04x) "
              "at a working set of 1.7x its 6 MiB L2, so the crossover comes later than predicted: V1/V0 = 1 needs "
              "V1's smaller DRAM traffic to outweigh its execution overhead, which can take a working set above L2. "
              "On the L40S (H=4096) it comes earlier, at about 0.6x its 96 MiB L2: the usable L2 for streaming data "
              "is probably less than the nominal size. Untested; the formula should be reported as a first-order "
              "predictor. Adding sizes inside the two missed brackets (1,536 tokens on the A6000 at H=2048, 3,072 on "
              "the L40S at H=4096) would sharpen the test.\n")

    # ---------------- Task 8 ----------------
    sizes = [("decode, 1 request", 1, "decode"), ("decode, 64 requests (Part 4 max)", 64, "decode"),
             ("decode, 256 requests (default max_num_seqs)", 256, "decode"),
             ("step budget, `vllm serve` default", VLLM_DEFAULTS["max_num_batched_tokens_server"], "prefill"),
             ("prefill 8 x 512 (Part 4)", PART4["prefill_tokens"], "prefill"),
             ("step budget, `LLM(...)` default", VLLM_DEFAULTS["max_num_batched_tokens_offline"], "prefill")]
    md += ["## Task 8: do vLLM's real per-step token counts fall in the slow zone?\n",
           "Every norm + quant call in a step processes all the step's tokens at once. A decode step has one token per "
           "running request (up to `max_num_seqs`); a prefill or mixed step has up to `max_num_batched_tokens` "
           "(chunked prefill fills the budget). vLLM 0.34's defaults for a GPU under 70 GiB (all three here): "
           f"max_num_seqs {VLLM_DEFAULTS['max_num_seqs']}, max_num_batched_tokens "
           f"{VLLM_DEFAULTS['max_num_batched_tokens_server']:,} for `vllm serve` and "
           f"{VLLM_DEFAULTS['max_num_batched_tokens_offline']:,} for the `LLM` class "
           "(from vLLM's `get_batch_defaults` at v0.34.0, read in summary: re-check before quoting). Part 4 set 64 and "
           "8,192 explicitly.\n",
           "V1/V0 at each size (log-log interpolated between measured sizes; T=1 is outside the grid, so the T=8 "
           "value is shown). **Bold** = in the slow zone (V1 slower than the unfused pair).\n"]
    for H, model in ((2048, "H=2048 (Qwen3-1.7B, our model)"), (4096, "H=4096 (7-8B models, e.g. Llama-3-8B)")):
        md += [f"\n**{model}**\n", "| step | tokens | working set (MiB) | " + " | ".join(LABEL[g] for g in GPUS) + " |",
               "|---|---|---|" + "---|" * len(GPUS)]
        for name, T, _ in sizes:
            cells = []
            for g in GPUS:
                pts = summary[(g, H)]["pts"]
                r = ratio_at(pts, max(T, pts[0][0]))
                cells.append("–" if r is None else (f"**{r:.2f}**" if r > 1 else f"{r:.2f}"))
            md.append(f"| {name} | {T:,} | {ws_mib(T, H):.2f} | " + " | ".join(cells) + " |")
    md.append("\nRead, for our model (H=2048):\n"
              "- **Small decode batches are safe.** At 1 request V1 is faster on every GPU (one launch beats two); at "
              "64 requests it is at parity on the L4 and faster elsewhere.\n"
              "- **Large decode batches are in the slow zone on all three GPUs.** At vLLM's default limit of 256 "
              "running requests a decode step is 256 tokens: V1/V0 1.75x (A6000), 1.95x (L4), 1.11x (L40S).\n"
              "- **Prefill and mixed steps are in the slow zone on the L4 and L40S, not on the A6000.** At the "
              "`vllm serve` default budget of 2,048 tokens V1 is about 2x slower on the L4 and L40S; at the `LLM` "
              "default of 8,192 only the L40S is still slow (1.28x). The A6000's small L2 pushes every prefill-sized "
              "step past its slow zone.\n"
              "- **At H=4096 the zone shifts to fewer tokens:** the 2,048-token budget is slow on the L4 and L40S "
              "(1.12x, 1.33x), larger steps are not, and 256-request decode is slow on all three.\n\n"
              "So the slowdown is not an edge case: the default serving configuration (`vllm serve`, 2,048-token "
              "steps, up to 256 requests) runs inside the slow zone on every GPU we tested, for prefill on the larger-L2 "
              "GPUs and for busy decode on all of them. A fused kernel without V1's overhead (V3) helps exactly there.\n")

    open(os.path.join(OUT, "crossgpu_summary.md"), "w", encoding="utf-8").write("\n".join(md) + "\n")
    json.dump(dict(l2_mib=l2, bytes_per_elem=BYTES_PER_ELEM, best_v3=bestcfg, task7=t7, vllm_defaults=VLLM_DEFAULTS,
                   part4=PART4,
                   slow_zone={f"{g}_H{H}": dict(end_tokens=s["hi"][2], end_bracket=s["hi"][:2],
                                                start_tokens=s["lo"][2] if s["lo"] else None,
                                                worst_ratio=s["worst"][1], worst_T=s["worst"][0])
                              for (g, H), s in summary.items()}),
              open(os.path.join(OUT, "crossgpu_summary.json"), "w"), indent=2)
    plots(summary, l2, t7, sizes)
    print("\n".join(md))


def plots(summary, l2, t7, sizes):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#b3b3b3", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666", "axes.titlesize": 11,
                         "axes.titleweight": "bold", "axes.spines.top": False, "axes.spines.right": False})
    INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    mib_fmt = FuncFormatter(lambda v, _: f"{v:g}")

    def base_axes(ax, H, title):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axhline(1.0, color=MUTED, lw=1, zorder=1)
        ax.grid(True, which="major", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(LogLocator(base=10))
        ax.xaxis.set_major_formatter(mib_fmt)
        ax.set_yticks([0.6, 0.8, 1, 1.5, 2, 3])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}x"))
        ax.yaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
        ax.set_ylim(0.55, 3.2)
        ax.set_xlabel("working set of one call (MiB, log scale)")
        ax.set_title(title, loc="left", color=INK)

    from matplotlib.lines import Line2D

    def legend(ax, loc):
        hs = [Line2D([], [], color=COLOR[g], lw=2, marker="o", ms=5, mec="white", label=f"{LABEL[g]} (L2 {l2[g]:.0f} MiB)")
              for g in GPUS]
        hs.append(Line2D([], [], color=MUTED, lw=1.2, ls=(0, (4, 3)), label="L2 size (line colour = GPU)"))
        ax.legend(handles=hs, loc=loc, frameon=False, fontsize=8)

    def draw_gpus(ax, H, l2_lines=True):
        ends = []
        for g in GPUS:
            pts = summary[(g, H)]["pts"]
            xs = [ws_mib(T, H) for T, _ in pts]
            ys = [r for _, r in pts]
            ax.plot(xs, ys, color=COLOR[g], lw=2, marker="o", ms=5, mec="white", mew=1.2, zorder=3)
            if l2_lines:
                ax.axvline(l2[g], color=COLOR[g], lw=1.2, ls=(0, (4, 3)), zorder=2)
            ends.append([ys[-1], g, xs[-1]])
        # direct labels at the line ends, spread apart so they never overlap (min 7% apart on the log axis)
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] * 1.07)
        for y, g, x in ends:
            ax.annotate(LABEL[g], (x, y), xytext=(7, 0), textcoords="offset points", color=INK, fontsize=9,
                        va="center")

    # Figure 1 (Task 2): one panel per hidden size
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
    for ax, H in zip(axes, (2048, 4096)):
        base_axes(ax, H, f"H = {H}")
        draw_gpus(ax, H)
    axes[0].set_ylabel("V1 time / V0 time (log scale)\n> 1: vLLM's fused kernel is slower")
    for ax in axes:
        ax.set_xlim(right=ax.get_xlim()[1] * 2.5)      # room for the end labels
    legend(axes[0], "upper left")
    fig.suptitle("vLLM's fused RMSNorm + INT8 kernel is slower at medium sizes; the slow zone ends near each GPU's L2",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=INK)
    fig.text(0.01, 0.005, "BF16, residual add, warm L2. Dashed lines: each GPU's L2 size. Same software stack on all "
             "three GPUs (vLLM 0.23, CUDA 12.9); clocks not controlled, so only ratios are compared.",
             fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 0.95))
    fig.savefig(os.path.join(OUT, "task2_v1_over_v0_vs_working_set.png"), dpi=160)
    plt.close(fig)

    # Figure 2 (Task 7): predicted vs measured crossover, one point per GPU x H, whiskers = measured bracket
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    lim = (150, 40000)
    ax.plot(lim, lim, color=MUTED, lw=1, zorder=1)
    ax.fill_between(lim, [v / 2 for v in lim], [v * 2 for v in lim], color="#f2f2f2", zorder=0)
    for r in t7:
        m = "o" if r["H"] == 2048 else "s"
        ax.errorbar(r["predicted"], r["measured"], yerr=[[r["measured"] - r["lo"]], [r["hi"] - r["measured"]]],
                    fmt=m, color=COLOR[r["gpu"]], ms=8, mec="white", mew=1.2, elinewidth=1.5, capsize=0, zorder=3)
        ax.annotate(f"{LABEL[r['gpu']]}, H={r['H']}", (r["predicted"], r["measured"]), xytext=(8, -3),
                    textcoords="offset points", fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.grid(True, which="major", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel("predicted crossover, tokens = L2 / (5 x H)")
    ax.set_ylabel("measured crossover, tokens (V1/V0 = 1)")
    ax.set_title("Task 7: the L2 formula predicts the crossover within ~2x", loc="left", color=INK)
    ax.text(0.02, 0.98, "diagonal: exact; shaded: within 2x\nbars: the two measured sizes around the crossover\n"
            "circle H=2048, square H=4096", transform=ax.transAxes, va="top", fontsize=8, color=MUTED)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "task7_predicted_vs_measured_crossover.png"), dpi=160)
    plt.close(fig)

    # Figure 3 (Task 8): Task 2's H=2048 panel with vLLM's real step sizes marked
    fig, ax = plt.subplots(figsize=(10, 4.8))
    base_axes(ax, 2048, "Task 8: where vLLM's real steps land (H = 2048, Qwen3-1.7B)")
    ax.axvspan(ws_mib(1, 2048), ws_mib(256, 2048), color="#f2f2f2", zorder=0)
    ax.text(ws_mib(16, 2048), 0.6, "decode steps\n(1-256 requests)", ha="center", fontsize=8, color=MUTED)
    draw_gpus(ax, 2048, l2_lines=False)
    short = {VLLM_DEFAULTS["max_num_batched_tokens_server"]: "vllm serve\ndefault",
             PART4["prefill_tokens"]: "Part 4\nprefill", VLLM_DEFAULTS["max_num_batched_tokens_offline"]: "LLM class\ndefault"}
    for name, T, kind in sizes:
        if kind != "prefill":
            continue
        x = ws_mib(T, 2048)
        ax.axvline(x, color=INK, lw=1, ls=":", zorder=2)
        ax.text(x, 3.15, f"{short[T]}\n{T:,} tok", ha="center", va="top", fontsize=7.5, color=INK,
                bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    ax.set_ylabel("V1 time / V0 time (log scale)")
    ax.set_xlim(0.01, 600)
    hs = [Line2D([], [], color=COLOR[g], lw=2, marker="o", ms=5, mec="white", label=f"{LABEL[g]} (L2 {l2[g]:.0f} MiB)")
          for g in GPUS] + [Line2D([], [], color=INK, lw=1, ls=":", label="vLLM step size (prefill / mixed)")]
    ax.legend(handles=hs, loc="center left", bbox_to_anchor=(0.0, 0.62), frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "task8_vllm_step_sizes.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    main()
