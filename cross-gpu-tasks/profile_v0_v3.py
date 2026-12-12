#!/usr/bin/env python3
"""
Task 3 harness: run ONE variant (V0, V1, V2 or V3) on one shape, with each profiled call inside the NVTX range
"target", so Nsight Compute captures exactly that variant's kernels and nothing else.

Variants come from the Part 3 benchmark (../triton-v3/bench_rmsnorm_int8.py): the same V0/V1 (installed vLLM),
V2 (built-in Triton kernel) and V3 (our Triton kernel) that Task 2's cross-GPU runs timed, with the same inputs.
V0 and V1 are re-profiled here in the same run as V2/V3 (the midpoint V1 profile was on vLLM 0.34; never mix them).

  python profile_v0_v3.py --variant v3 --tokens 4096 --hidden 2048          # profile mode (used by ncu)
  python profile_v0_v3.py --mode verify --tokens 4096 --hidden 2048         # all four vs the FP32 reference
"""
import argparse
import sys

import torch

from common import DEFAULT_V3_CONFIG, bench

NVTX_RANGE = "target"


def build(variant, v3_config):
    if variant == "v0":
        v = bench.make_v0()
    elif variant == "v1":
        v = bench.make_v1()
    elif variant == "v2":
        v = bench.make_v2(None)
    else:
        v = bench.make_v3([v3_config])[0]
    if not v.available:
        sys.exit(f"{variant} unavailable: {v.reason}")
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["v0", "v1", "v2", "v3"], default="v3")
    ap.add_argument("--v3-config", default=DEFAULT_V3_CONFIG)
    ap.add_argument("--tokens", type=int, default=4096)
    ap.add_argument("--hidden", type=int, default=2048)
    ap.add_argument("--dtype", choices=["bf16", "fp16"], default="bf16")
    ap.add_argument("--no-residual", dest="residual", action="store_false")
    ap.add_argument("--mode", choices=["profile", "verify"], default="profile")
    ap.add_argument("--iters", type=int, default=3, help="profiled calls (ncu replays each one)")
    ap.add_argument("--warmup", type=int, default=5, help="unprofiled calls first (also compiles Triton kernels)")
    ap.add_argument("--seed", type=int, default=bench.DEFAULT_SEED)
    a = ap.parse_args()
    eps = bench.DEFAULT_EPS

    x0, w, r0 = bench.make_inputs(a.tokens, a.hidden, a.dtype, a.residual, a.seed)

    if a.mode == "verify":
        ref_y, ref_res = bench.reference(x0, w, eps, r0)
        meta = dict(dtype=a.dtype, num_tokens=a.tokens, hidden_size=a.hidden, residual=int(a.residual))
        ok_all = True
        for name in ("v0", "v1", "v2", "v3"):
            v = build(name, a.v3_config)
            r = bench.compare(v.name, "ref_fp32", bench.run_once(v, x0, w, r0, eps), None, ref_y, ref_res, meta,
                              bench.Tol())
            print(f"  {v.name:8s} dequant max err {r['dequant_max_err_lsb']:.3f} INT8 steps  "
                  f"{'PASS' if r['passed'] else 'FAIL'} {r['note']}")
            ok_all &= r["passed"]
        print("[verify]", "PASS" if ok_all else "FAIL")
        sys.exit(0 if ok_all else 1)

    v = build(a.variant, a.v3_config)
    b = bench.Buffers.create(x0, w, r0, v.needs_scratch)
    for _ in range(a.warmup):
        b.reset()
        b.call(v, eps)
    torch.cuda.synchronize()
    for _ in range(a.iters):
        b.reset()                      # restore in-place inputs OUTSIDE the profiled range
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push(NVTX_RANGE)
        b.call(v, eps)
        torch.cuda.nvtx.range_pop()
        torch.cuda.synchronize()
    print(f"[profile] {v.name} ({v.impl}) T={a.tokens} H={a.hidden} {a.dtype} residual={a.residual} "
          f"iters={a.iters} gpu={torch.cuda.get_device_name()}")


if __name__ == "__main__":
    main()
