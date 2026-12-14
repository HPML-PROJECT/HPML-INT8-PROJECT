#!/usr/bin/env python3
"""
Charts + SUMMARY.md for one or more result folders written by bench_v1_fix.py. No GPU needed.

    python plot_ws7.py results/l4_cu129 [results/l40s_cu129 ...]

Per folder it writes  plots/taskA_original_vs_fixed_vs_V0.png  (issue #30)
                      plots/taskB_fp8_vs_v1_vs_v3.png          (issue #31, only if fp8/ exists)
                      SUMMARY.md   (tables, protocol, and the one-sentence findings computed from the numbers)

Ratio = median time of the variant / median time of ITS OWN unfused vLLM pair (V0 for INT8, V0_fp8 for FP8).
>1 means slower than the unfused pair. The installed-vLLM V1 (fidelity check) never appears in a chart.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Decision rules for the one-sentence findings (also listed in the README)
REMOVED_THRESHOLD = 1.10   # project's tie zone: within +-10% of the unfused pair counts as "not slower"
SLOW_THRESHOLD = 1.20      # a fused kernel counts as "slow" from 1.20x its unfused pair
FIDELITY_BAND = 0.10       # the unchanged copy must be within +-10% of the installed vLLM kernel's time

# validated default categorical palette, fixed order (dataviz skill, slots 1-4) + neutral ink
C = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, MUTED, GRID = "#191919", "#666666", "#e3e3e3"
MARK = ["o", "s", "^", "D"]


def read_csv(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def table(rows):
    """{(variant, cache, H, T): median_us}"""
    d = {}
    for r in rows:
        d[(r["variant"], r["cache_mode"], int(r["hidden_size"]), int(r["num_tokens"]))] = float(r["median_us"])
    return d


def ratio(d, var, base, cache, H, T):
    """Median time of var / median time of base at one shape; None if either was not measured."""
    a, b = d.get((var, cache, H, T)), d.get((base, cache, H, T))
    return None if a is None or b is None else a / b


def style(ax, title, xlabel=None, ylabel=None):
    """Shared look of every panel: left-aligned title, light grid, no top/right frame."""
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=8)
    if xlabel:
        ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=9, color=MUTED)


def clock_note(e):
    lock = e.get("clock_lock_mhz", "")
    return f"SM clock locked at {lock} MHz" if lock else "SM clock not locked (driver default)"


def stamp(env, mode_env, extra=""):
    """One-line footer under each chart: hardware, clock, software and protocol of the run."""
    e = env["env"]
    p = env["protocol"]
    return (f"{e['gpu']} (sm_{e['sm'].replace('.', '')}, L2 {e['l2_cache_MB']:g} MiB), {clock_note(e)} | torch {e['torch_version']}, "
            f"CUDA {e['cuda_version']}, vLLM {e['vllm_version']}, Triton {e['triton_version']} | {p['dtype']}, residual on, "
            f"eps {p['eps']:g} | warm: {p['reps']} timed graph replays after warm-up; cold: {p['cold_iters']} calls, "
            f"L2 flushed | tokens = rows per call{extra}")


def lines(ax, d, series, base, cache, H, tokens, metric="ratio"):
    """One line per series over the token counts: time / base ("ratio") or the median time in us ("abs")."""
    for (lab, var, col, mk, ls, lw) in series:
        xs, ys = [], []
        for T in tokens:
            if metric == "ratio":
                v = ratio(d, var, base, cache, H, T)
            else:
                v = d.get((var, cache, H, T))
            if v is not None:
                xs.append(T)
                ys.append(v)
        if xs:
            ax.plot(xs, ys, color=col, marker=mk, ms=4.5, lw=lw, ls=ls, label=lab, markeredgecolor="white",
                    markeredgewidth=0.6)


def chart_A(d, env, tokens, hidden, out):
    """Issue #30: per hidden size, warm latency (top) and time / V0, warm and cold (middle, bottom),
    for the unchanged copy and the three fixed ones. The grey band is the +-10% tie zone above 1.0."""
    series_ratio = [
        ("V1 copy, unchanged (1024 thr, 8 B)", "V1c_orig", C[0], MARK[0], "-", 2.4),
        ("fix 1: 256-thread blocks", "V1c_t256", C[1], MARK[1], "-", 1.8),
        ("fix 2: 16-byte loads", "V1c_v16", C[2], MARK[2], "-", 1.8),
        ("both fixes", "V1c_t256v16", C[3], MARK[3], "-", 1.8),
    ]
    fig, axes = plt.subplots(3, len(hidden), figsize=(6.2 * len(hidden), 10.2), squeeze=False)
    for j, H in enumerate(hidden):
        # row 0: absolute latency, warm
        ax = axes[0][j]
        s_abs = [("V0 (vLLM unfused pair)", "V0", "#666666", "x", "--", 1.6)] + series_ratio
        lines(ax, d, s_abs, "V0", "warm", H, tokens, metric="abs")
        style(ax, f"hidden {H}: latency, warm L2", None, "median µs per call")
        ax.set_xscale("log", base=2); ax.set_yscale("log")
        # row 1/2: ratio to V0
        for i, cache in ((1, "warm"), (2, "cold")):
            ax = axes[i][j]
            ax.axhline(1.0, color="#666666", lw=1.4, ls="--", label="V0 = 1.0 (unfused pair)")
            lines(ax, d, series_ratio, "V0", cache, H, tokens)
            style(ax, f"hidden {H}: time / V0, {cache} L2", "tokens per call" if i == 2 else None,
                  "variant time ÷ V0 time (>1 = slower)")
            ax.set_xscale("log", base=2)
            ax.axhspan(1.0, REMOVED_THRESHOLD, color="#eeeeee", zorder=0)
    h, l = axes[1][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("Original V1 vs fixed V1 vs V0 (same standalone code, only block size / load width changed)",
                 fontsize=12, color=INK, y=0.995)
    fig.text(0.01, 0.003, stamp(env, None), fontsize=6.3, color=MUTED, wrap=True)
    fig.tight_layout(rect=(0, 0.02, 1, 0.945))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def chart_B(d8, di, env, tokens, hidden, out):
    """Issue #31: each fused kernel divided by ITS OWN unfused pair (FP8 by V0_fp8, INT8 by V0), warm and cold."""
    series = [
        ("fused FP8 copy (unchanged) ÷ unfused FP8 pair", d8, "V1c_fp8_orig", "V0_fp8", C[0], MARK[0], "-", 2.4),
        ("V1 copy, INT8 (unchanged) ÷ unfused INT8 pair", di, "V1c_orig", "V0", C[1], MARK[1], "-", 2.4),
        ("V3 Triton, INT8 ÷ unfused INT8 pair", di, "V3_r1w8", "V0", C[2], MARK[2], "-", 2.0),
        ("fused FP8 with both fixes ÷ unfused FP8 pair", d8, "V1c_fp8_t256v16", "V0_fp8", C[3], MARK[3], "--", 1.8),
    ]
    fig, axes = plt.subplots(2, len(hidden), figsize=(6.2 * len(hidden), 7.4), squeeze=False)
    for i, cache in enumerate(("warm", "cold")):
        for j, H in enumerate(hidden):
            ax = axes[i][j]
            ax.axhline(1.0, color="#666666", lw=1.4, ls="--", label="unfused pair = 1.0")
            ax.axhspan(1.0, REMOVED_THRESHOLD, color="#eeeeee", zorder=0)
            for (lab, d, var, base, col, mk, ls, lw) in series:
                xs = [T for T in tokens if ratio(d, var, base, cache, H, T) is not None]
                ys = [ratio(d, var, base, cache, H, T) for T in xs]
                if xs:
                    ax.plot(xs, ys, color=col, marker=mk, ms=4.5, lw=lw, ls=ls, label=lab,
                            markeredgecolor="white", markeredgewidth=0.6)
            style(ax, f"hidden {H}, {cache} L2", "tokens per call" if i == 1 else None,
                  "fused time ÷ its unfused pair (>1 = slower)")
            ax.set_xscale("log", base=2)
    h, l = axes[0][0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, fontsize=9, frameon=False, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Fused FP8 vs V1 vs V3: does FP8 have the same slowdown as INT8?", fontsize=12, color=INK, y=0.995)
    fig.text(0.01, 0.003, stamp(env, None), fontsize=6.3, color=MUTED, wrap=True)
    fig.tight_layout(rect=(0, 0.025, 1, 0.92))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def worst(d, var, base, cache, tokens, hidden):
    """Largest time ratio var / base over the shape grid, as (ratio, H, T); None if nothing was measured."""
    best = None
    for H in hidden:
        for T in tokens:
            r = ratio(d, var, base, cache, H, T)
            if r is not None and (best is None or r > best[0]):
                best = (r, H, T)
    return best


def fmt_worst(w):
    return "n/a" if w is None else f"{w[0]:.2f}x (H={w[1]}, T={w[2]})"


def verdict_A(d, tokens, hidden):
    """Finding for issue #30 from the worst warm ratios: (sentence, detail line)."""
    o = worst(d, "V1c_orig", "V0", "warm", tokens, hidden)
    parts = {k: worst(d, f"V1c_{k}", "V0", "warm", tokens, hidden) for k in ("t256", "v16", "t256v16")}
    both = parts["t256v16"]
    if o is None or both is None:
        return "insufficient data", ""
    if o[0] < SLOW_THRESHOLD:
        v = (f"the unchanged copy is not meaningfully slower than the unfused pair here (worst {o[0]:.2f}x), "
             f"so there is no slowdown for the fix to remove on this GPU")
    elif both[0] <= REMOVED_THRESHOLD:
        v = (f"the fix removes the slowdown: the unchanged copy is up to {o[0]:.2f}x V0's time (H={o[1]}, T={o[2]}), "
             f"while with both fixes the worst case is {both[0]:.2f}x (H={both[1]}, T={both[2]}), within the +-10% tie zone")
    elif both[0] < o[0] - 0.05:
        v = (f"the fix reduces but does not remove the slowdown: worst case {o[0]:.2f}x (unchanged) -> "
             f"{both[0]:.2f}x (both fixes, H={both[1]}, T={both[2]}), still above the {REMOVED_THRESHOLD:.2f}x tie zone")
    else:
        v = (f"the fix does not remove the slowdown: worst case {o[0]:.2f}x (unchanged) vs {both[0]:.2f}x (both fixes)")
    detail = (f"single fixes, worst warm ratio vs V0: 256-thread blocks {fmt_worst(parts['t256'])}, "
              f"16-byte loads {fmt_worst(parts['v16'])}, both {fmt_worst(parts['t256v16'])}; unchanged {fmt_worst(o)}")
    return v, detail


def verdict_B(d8, di, tokens, hidden):
    """Finding for issue #31: does the fused FP8 kernel have the slowdown the fused INT8 kernel has?"""
    f8 = worst(d8, "V1c_fp8_orig", "V0_fp8", "warm", tokens, hidden)
    i8 = worst(di, "V1c_orig", "V0", "warm", tokens, hidden)
    fx = worst(d8, "V1c_fp8_t256v16", "V0_fp8", "warm", tokens, hidden)
    if f8 is None or i8 is None:
        return "insufficient data"
    same = f8[0] >= SLOW_THRESHOLD and abs(f8[0] - i8[0]) / i8[0] <= 0.25
    if f8[0] < SLOW_THRESHOLD:
        s = (f"FP8 does not show the slowdown here: the fused FP8 copy is at most {f8[0]:.2f}x its unfused pair "
             f"(H={f8[1]}, T={f8[2]}) while the INT8 V1 copy reaches {i8[0]:.2f}x (H={i8[1]}, T={i8[2]})")
    elif same:
        s = (f"FP8 has the same slowdown as INT8: the fused FP8 copy is up to {f8[0]:.2f}x its unfused pair "
             f"(H={f8[1]}, T={f8[2]}) vs {i8[0]:.2f}x for the INT8 V1 copy (H={i8[1]}, T={i8[2]})")
    else:
        s = (f"FP8 has a slowdown of a different size than INT8: {f8[0]:.2f}x (H={f8[1]}, T={f8[2]}) vs "
             f"{i8[0]:.2f}x for INT8 (H={i8[1]}, T={i8[2]})")
    if fx:
        s += f"; with both WS7 fixes applied to FP8 the worst case is {fx[0]:.2f}x (H={fx[1]}, T={fx[2]})"
    return s


def md_table(d, vars_labels, base, cache, tokens, hidden):
    """Markdown tables (one per hidden size): time / base per token count, plus the base time in us."""
    out = []
    for H in hidden:
        out.append(f"\n**hidden {H}, {cache} L2: time ÷ {base}**\n")
        out.append("| tokens | " + " | ".join(l for l, _ in vars_labels) + f" | {base} µs |")
        out.append("|---|" + "---|" * (len(vars_labels) + 1))
        for T in tokens:
            cells = []
            for _, v in vars_labels:
                r = ratio(d, v, base, cache, H, T)
                cells.append("" if r is None else f"{r:.2f}")
            b = d.get((base, cache, H, T))
            out.append(f"| {T} | " + " | ".join(cells) + f" | {'' if b is None else f'{b:.1f}'} |")
    return "\n".join(out)


def fidelity(d, installed, orig, tokens, hidden, checks=None):
    """Is the unchanged copy a valid stand-in for vLLM's kernel? Timing: copy / installed kernel, warm,
    must stay within FIDELITY_BAND of 1.0. Output: at how many shapes the two give identical codes and scales."""
    rows = []
    for H in hidden:
        for T in tokens:
            a, b = d.get((orig, "warm", H, T)), d.get((installed, "warm", H, T))
            if a and b:
                rows.append((H, T, a / b))
    if not rows:
        return ("not run (the installed fused kernel was skipped or is not in this vLLM build), so nothing here "
                "shows that the unchanged copy behaves like vLLM's kernel")
    lo, hi = min(r[2] for r in rows), max(r[2] for r in rows)
    off = [r for r in rows if abs(r[2] - 1.0) > FIDELITY_BAND]
    s = f"copy ÷ installed-vLLM V1 (warm): {lo:.2f}-{hi:.2f}x over {len(rows)} shapes. "
    if off:
        w = max(off, key=lambda r: abs(r[2] - 1.0))
        s += (f"**NOT within +-{FIDELITY_BAND:.0%} at {len(off)} of {len(rows)} shapes** (worst {w[2]:.2f}x at H={w[0]}, T={w[1]}): "
              f"the unchanged copy does not behave like the installed kernel there, so the finding above is about "
              f"this copy, not about vLLM's V1")
    else:
        s += (f"Within +-{FIDELITY_BAND:.0%} everywhere: the copy takes as long as the installed kernel "
              f"(sanity check only, never a baseline)")
    same = [r for r in (checks or []) if r["variant"] == orig and r["compared_to"] == installed]
    if same:
        ident = sum(1 for r in same if float(r["q_mismatch_frac"] or 1) == 0 and float(r["scale_max_rel_diff"] or 1) == 0)
        s += f". Output identical to the installed kernel (codes and scales) at {ident}/{len(same)} shapes"
    return s


def process(folder):
    """Charts + SUMMARY.md for one result folder (results/<tag>_cu129)."""
    folder = folder.rstrip("/")
    ienv_p = os.path.join(folder, "int8", "env.json")
    if not os.path.exists(ienv_p):
        print(f"skip {folder}: no int8/env.json")
        return
    ienv = json.load(open(ienv_p))
    di = table(read_csv(os.path.join(folder, "int8", "bench_results.csv")))
    p8 = os.path.join(folder, "fp8", "bench_results.csv")
    d8 = table(read_csv(p8)) if os.path.exists(p8) else None
    checks = {m: (read_csv(os.path.join(folder, m, "correctness.csv"))
                  if os.path.exists(os.path.join(folder, m, "correctness.csv")) else []) for m in ("int8", "fp8")}
    os.makedirs(os.path.join(folder, "plots"), exist_ok=True)
    pr = ienv["protocol"]
    tokens, hidden = pr["tokens"], pr["hidden"]
    e = ienv["env"]
    chart_A(di, ienv, tokens, hidden, os.path.join(folder, "plots", "taskA_original_vs_fixed_vs_V0.png"))
    vA, detailA = verdict_A(di, tokens, hidden)
    md = [f"# WS7 / FP8 results: {e['gpu']} ({e.get('gpu_tag', '')})\n",
          "## Setup (every number below)\n",
          f"- Hardware: {e['gpu']}, sm_{e['sm'].replace('.', '')}, {e['sm_count']} SMs, L2 {e['l2_cache_MB']:g} MiB, host `{e['host']}`, driver {e.get('driver', '')}",
          f"- Software: torch {e['torch_version']} (CUDA {e['cuda_version']}), vLLM {e['vllm_version']}, Triton {e['triton_version']}, Python {e['python']}; standalone module: {json.dumps(e.get('standalone_build', ''))}",
          f"- dtype {pr['dtype']}, residual on, eps {pr['eps']:g}, seed {pr['seed']}; tokens {tokens}; hidden {hidden}",
          f"- Warm-up / repetitions: {pr['warm']}",
          f"- Cold: {pr['cold']}",
          f"- Clock: {clock_note(e)}; {e.get('clock_sm_mhz_at_start') or '?'} at start; gpu_log.csv in this folder has the SM clock and power every 0.5 s. The fused/unfused ratio depends on the clock: compare only runs with the same clock setting",
          f"- Run date: {e['timestamp']}\n",
          "## Task A (issue #30): does fixing the profiled causes remove the V1 slowdown?\n",
          f"**Finding:** On {e['gpu']}, {vA}.\n", f"{detailA}\n",
          f"Fidelity check of the standalone copy: {fidelity(di, 'V1_installed', 'V1c_orig', tokens, hidden, checks['int8'])}\n",
          "Chart: `plots/taskA_original_vs_fixed_vs_V0.png`\n",
          md_table(di, [("V1 copy unchanged", "V1c_orig"), ("256 threads", "V1c_t256"), ("16 B loads", "V1c_v16"),
                        ("both", "V1c_t256v16"), ("V3 Triton r1w8", "V3_r1w8")], "V0", "warm", tokens, hidden),
          md_table(di, [("V1 copy unchanged", "V1c_orig"), ("256 threads", "V1c_t256"), ("16 B loads", "V1c_v16"),
                        ("both", "V1c_t256v16"), ("V3 Triton r1w8", "V3_r1w8")], "V0", "cold", tokens, hidden)]
    if d8:
        chart_B(d8, di, ienv, tokens, hidden, os.path.join(folder, "plots", "taskB_fp8_vs_v1_vs_v3.png"))
        md += ["\n## Task B (issue #31): is the slowdown specific to INT8 output?\n",
               f"**Finding:** On {e['gpu']}, {verdict_B(d8, di, tokens, hidden)}.\n",
               f"Fidelity check (FP8): {fidelity(d8, 'V1_installed_fp8', 'V1c_fp8_orig', tokens, hidden, checks['fp8'])}\n",
               "Chart: `plots/taskB_fp8_vs_v1_vs_v3.png` (each fused kernel is divided by ITS OWN unfused vLLM pair: "
               "FP8 by V0_fp8, INT8 by V0)\n",
               md_table(d8, [("fused FP8 copy unchanged", "V1c_fp8_orig"), ("256 threads", "V1c_fp8_t256"),
                             ("16 B loads", "V1c_fp8_v16"), ("both", "V1c_fp8_t256v16")], "V0_fp8", "warm", tokens, hidden),
               md_table(d8, [("fused FP8 copy unchanged", "V1c_fp8_orig"), ("256 threads", "V1c_fp8_t256"),
                             ("16 B loads", "V1c_fp8_v16"), ("both", "V1c_fp8_t256v16")], "V0_fp8", "cold", tokens, hidden)]
    else:
        md += ["\n## Task B (issue #31)\n", "FP8 not run on this GPU (sm_86 has no FP8) or fp8/ folder missing.\n"]
    md.append("\n## Correctness\n")
    for mode in ("int8", "fp8"):
        rows = checks[mode]
        if rows:
            ok = sum(1 for r in rows if r["passed"] == "True")
            md.append(f"- {mode}: {ok}/{len(rows)} comparisons passed (vs FP32 reference, vs unfused V0, fixed vs unchanged copy, "
                      f"unchanged copy vs installed kernel; shared tolerances, FP8 'LSB' = e4m3 spacing)")
    with open(os.path.join(folder, "SUMMARY.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print(f"wrote {folder}/SUMMARY.md and plots/")
    print("  A:", vA)
    if d8:
        print("  B:", verdict_B(d8, di, tokens, hidden))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for fo in sys.argv[1:]:
        process(fo)
