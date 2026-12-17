#!/usr/bin/env python3
import argparse
import importlib
import json
import os
import sys

from common import AUTHOR_COMMIT, AUTHOR_DIR, bench, run_grid, write_csvs

import torch  # noqa: E402


def make_author(precise_div: bool):
    name = "AUTH" if precise_div else "AUTH_fast"
    v = bench.Variant(name, f"author's Triton kernel (AshrithaG/int8-linear @ {AUTHOR_COMMIT[:8]}), "
                            f"PRECISE_DIV={precise_div}")
    try:
        if AUTHOR_DIR not in sys.path:
            sys.path.insert(0, AUTHOR_DIR)
        fq = importlib.import_module("int8_linear.fused_quant")
        import triton
    except Exception as e:
        v.reason = f"cannot import the author's kernel from {AUTHOR_DIR}: {type(e).__name__}: {e}"
        return v

    def run(x, w, eps, q_out, s_out, residual, scratch):
        M, K = x.shape
        block = triton.next_power_of_2(K)
        has_res = residual is not None
        fq._add_rmsnorm_quant_kernel[(M,)](
            x, residual if has_res else x, w, q_out, s_out, residual if has_res else x, K, eps,
            HAS_RES=has_res, PRECISE_DIV=precise_div, BLOCK=block, num_warps=fq._warps(block))

    return bench._pick(v, [("triton " + getattr(triton, "__version__", "?"), run)])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, nargs="+", default=[8, 64, 256, 1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--hidden", type=int, nargs="+", default=[2048, 4096])
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--cold-iters", type=int, default=100)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    if a.quick:
        a.tokens, a.hidden, a.reps, a.cold_iters = [256, 4096], [2048], 20, 30
    a.out_dir = a.out_dir or ("results/author_kernel_quick" if a.quick else "results/author_kernel")
    os.makedirs(a.out_dir, exist_ok=True)

    variants = []
    for v in [bench.make_v0(), bench.make_v1(), bench.make_v2(None), make_author(True), make_author(False),
              *bench.make_v3(bench.DEFAULT_V3_CONFIGS)]:
        print(f"[{v.name}] {'OK  ' if v.available else 'SKIP'} {v.impl}" + ("" if v.available else f"  ({v.reason})"))
        if v.available:
            variants.append(v)
    if not any(v.name == "AUTH" for v in variants):
        sys.exit("The author's kernel is not available - nothing to measure.")

    rows, checks, env = run_grid(variants, a.tokens, a.hidden, reps=a.reps, cold_iters=a.cold_iters,
                                 pairs=("V0", "V2"))
    write_csvs(a.out_dir, rows, checks)
    json.dump(dict(env=env, args=vars(a), author_repo_commit=AUTHOR_COMMIT,
                   variants={v.name: v.impl for v in variants}), open(os.path.join(a.out_dir, "env.json"), "w"),
              indent=2)
    summarize(a.out_dir, rows, checks)


def summarize(out_dir, rows, checks):
    t = {}
    for r in rows:
        t.setdefault((r["hidden_size"], r["cache_mode"], r["num_tokens"]), {})[r["variant"]] = r["median_us"]
    npass = sum(1 for c in checks if c.get("passed"))
    md = ["# The issue author's Triton kernel vs ours (L4)\n",
          f"Correctness: {npass}/{len(checks)} checks passed (FP32 reference, and pairwise vs V0 and V2).",
          "Median latency in us; ratios < 1 = faster. V3 best = fastest of 7 configs per size (upper bound); "
          "V3 r1w8 = the config the vLLM plugin runs.\n"]
    for H in sorted({k[0] for k in t}):
        for cm in ("warm", "cold"):
            ks = sorted(k for k in t if k[0] == H and k[1] == cm)
            if not ks:
                continue
            md += [f"\n**H={H}, {cm} cache**\n",
                   "| T | V0 | V1 | V2 (ours, simple) | AUTH | AUTH fast-div | V3 r1w8 | V3 best | AUTH / V0 | V2 / AUTH | V3 r1w8 / AUTH |",
                   "|---|---|---|---|---|---|---|---|---|---|---|"]
            for k in ks:
                r = t[k]
                v3 = {n: u for n, u in r.items() if n.startswith("V3_")}
                best = min(v3.values()) if v3 else None
                g = lambda n: f"{r[n]:.2f}" if n in r else "–"
                rt = lambda p, q: f"{r[p] / r[q]:.2f}" if p in r and q in r else "–"
                md.append(f"| {k[2]} | {g('V0')} | {g('V1')} | {g('V2')} | {g('AUTH')} | {g('AUTH_fast')} | "
                          f"{g('V3_r1w8')} | {f'{best:.2f}' if best else '–'} | {rt('AUTH', 'V0')} | "
                          f"{rt('V2', 'AUTH')} | {rt('V3_r1w8', 'AUTH')} |")
    md.append("\nIf V2 / AUTH is about 1, our simple V2 was a fair stand-in for the author's kernel in Parts 1-3; "
              "the V3 r1w8 / AUTH column is the answer to \"does our kernel beat the existing Triton kernel\".")
    open(os.path.join(out_dir, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
