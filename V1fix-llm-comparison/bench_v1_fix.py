#!/usr/bin/env python3
"""
WS7 (issue #30, fix V1) and FP8 comparison (issue #31) on the shared benchmark conventions (issue #1).

This script does NOT re-implement the benchmark: it imports ../triton-v3/bench_rmsnorm_int8.py and
re-uses its inputs (make_inputs, seed 1234, eps 1e-6), FP32 reference, tolerances, CUDA-event +
CUDA-graph timing (warm: graph of N calls replayed `reps` times; cold: L2 flushed with an 8 x L2
buffer before each individually timed call), CSV columns and V0/V3 builders. Only the variants differ.

Modes
  int8  (Task A, issue #30)  V0 (vLLM unfused) | V1c_orig (unchanged copy) | V1c_t256 | V1c_v16 | V1c_t256v16
                             | V3_r1w8 (our Triton kernel; reference line for the issue #31 chart)
  fp8   (Task B, issue #31)  V0_fp8 (vLLM unfused: fused_add_rms_norm + dynamic_per_token_scaled_fp8_quant)
                             | V1c_fp8_orig (same unchanged copy, FP8 output) | the 3 fixes with FP8 output
                             (needs sm_89: skipped on the A6000)
The installed vLLM V1 (INT8 and FP8) is timed ONLY as a fidelity check of the standalone copy
(variant names *_installed, kept in separate rows, never used as a baseline). The unchanged copy's
output is also compared with the installed kernel's (rows "V1c_orig vs V1_installed" in
correctness.csv; q_mismatch_frac = 0 means identical codes).

Correctness, per shape and before any timing: every variant vs the FP32 reference and vs the unfused
pair, every fixed copy vs the unchanged copy. A variant that fails is not timed (--bench-failed
overrides).

Outputs, one folder per mode under --out-dir:  bench_results.csv  correctness.csv  env.json
(+ protocol.json with warm-up / repetitions).  Exit code 2 if any correctness check fails.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import time
import traceback
from typing import List

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "triton-v3"))   # the shared benchmark
sys.path.insert(0, HERE)

import torch  # noqa: E402

import bench_rmsnorm_int8 as B  # noqa: E402  (shared benchmark, unmodified)
import v1_standalone as S  # noqa: E402

# ------------------------------------------------------------------ shared conventions (issue #1)
TOKENS = [8, 64, 256, 1024, 2048, 4096, 8192, 16384]   # same grid as Nrushad's cu129 runs
HIDDEN = [2048, 4096]
DTYPE = "bf16"
RESIDUAL = True
FP8 = torch.float8_e4m3fn


# ------------------------------------------------------------------ variants
# Every variant is a B.Variant whose run(x, w, eps, q, s, res, scratch) writes the quantized row into
# q and the per-token scales into s, and updates res in place (res is None without residual).
def _variant(name, impl, run, needs_scratch=False):
    return B.Variant(name, impl, run=run, available=True, needs_scratch=needs_scratch)


def copy_variant(mode: str, cfg: str):
    """Standalone copy in configuration cfg; the output type follows the dtype of q (int8 or FP8)."""
    name = f"V1c_{cfg}" if mode == "int8" else f"V1c_fp8_{cfg}"

    def run(x, w, eps, q, s, res, scratch, cfg=cfg):
        S.rms_quant(q, x, w, s, eps, res, cfg)
    return _variant(name, S.describe(cfg) + (" -> int8" if mode == "int8" else " -> fp8 e4m3"), run)


def v0_fp8_variant():
    """FP8 baseline: vLLM's two separate kernels (norm, then dynamic per-token FP8 quant)."""
    v = B.Variant("V0_fp8", "vllm fused_add_rms_norm/rms_norm + dynamic_per_token_scaled_fp8_quant (unfused)",
                  needs_scratch=True)
    ver, err = B._load_vllm()
    if ver is None:
        v.reason = "vLLM import failed: " + err
        return v
    C = torch.ops._C
    from vllm import _custom_ops as ops
    cands = []
    if hasattr(C, "dynamic_per_token_scaled_fp8_quant"):
        def run_c(x, w, eps, q, s, res, scratch):
            if res is None:
                C.rms_norm(scratch, x, w, eps)
                src = scratch
            else:
                C.fused_add_rms_norm(x, res, w, eps)
                src = x
            C.dynamic_per_token_scaled_fp8_quant(q, src, s, None)
        cands.append(("torch.ops._C", run_c))

    # Fallback if this vLLM build does not expose the raw op. The wrapper allocates its outputs,
    # so this path also times an allocation and two copies; the chosen path is named in `impl`.
    def run_py(x, w, eps, q, s, res, scratch):
        if res is None:
            ops.rms_norm(scratch, x, w, eps)
            src = scratch
        else:
            ops.fused_add_rms_norm(x, res, w, eps)
            src = x
        qq, ss = ops.scaled_fp8_quant(src, None, None, None, True)
        q.copy_(qq)
        s.copy_(ss.view_as(s))
    cands.append(("vllm._custom_ops python wrappers (allocates + copies)", run_py))
    return _pick_fp8(v, cands)


def v1_installed_variant(mode: str):
    """The fused kernel of the installed vLLM, for the fidelity check only (output type follows q)."""
    name = "V1_installed" if mode == "int8" else "V1_installed_fp8"
    v = B.Variant(name, f"FIDELITY CHECK ONLY: installed vllm rms_norm_dynamic_per_token_quant ({mode})")
    ver, err = B._load_vllm()
    if ver is None or not hasattr(torch.ops._C, "rms_norm_dynamic_per_token_quant"):
        v.reason = "installed vLLM V1 op unavailable " + err
        return v
    C = torch.ops._C

    def run(x, w, eps, q, s, res, scratch):
        C.rms_norm_dynamic_per_token_quant(q, x, w, s, eps, None, res)
    v.run, v.available = run, True
    return v


def _probe_fp8(run, needs_scratch, residual):
    """Run a candidate once on a tiny input: scales must be positive and the row maximum must land
    near the top of the FP8 range (448), i.e. the op really did a per-token FP8 quantization."""
    T, H = 4, 256
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(T, H, generator=g).bfloat16().cuda()
    w = torch.ones(H).bfloat16().cuda()
    r = torch.randn(T, H, generator=g).bfloat16().cuda() if residual else None
    q = torch.zeros(T, H, dtype=FP8, device="cuda")
    s = torch.zeros(T, 1, dtype=torch.float32, device="cuda")
    scratch = torch.empty_like(x) if needs_scratch else None
    run(x, w, 1e-6, q, s, r, scratch)
    torch.cuda.synchronize()
    return bool((s > 0).all().item()) and float(q.float().abs().max().item()) >= 200


def _pick_fp8(v, cands):
    """First candidate that passes the probe with and without residual; else v stays unavailable."""
    errs = []
    for label, run in cands:
        try:
            if _probe_fp8(run, v.needs_scratch, False) and _probe_fp8(run, v.needs_scratch, True):
                v.run, v.available = run, True
                v.impl += f" [{label}]"
                return v
            errs.append(f"{label}: probe gave bad output")
        except Exception as e:
            errs.append(f"{label}: {type(e).__name__}: {str(e).splitlines()[0][:150]}")
    v.reason = " | ".join(errs)
    return v


# ------------------------------------------------------------------ buffers / checks
class Bufs(B.Buffers):
    """The shared benchmark's buffers, with the output buffer in the mode's dtype (int8 or FP8)."""
    @classmethod
    def create_q(cls, x0, w, r0, needs_scratch, q_dtype):
        b = cls.create(x0, w, r0, needs_scratch)
        b.q = torch.empty(x0.shape, dtype=q_dtype, device=x0.device)
        return b


def run_once(v, x0, w, r0, eps, q_dtype):
    """One call on fresh buffers; returns copies of (quantized row, scales, updated residual)."""
    b = Bufs.create_q(x0, w, r0, v.needs_scratch, q_dtype)
    b.call(v, eps)
    torch.cuda.synchronize()
    return b.q.clone(), b.s.clone(), (None if b.r is None else b.r.clone())


def fp8_ulp(v: torch.Tensor) -> torch.Tensor:
    """Spacing of e4m3 around |v| (3 mantissa bits; subnormal spacing 2^-9)."""
    e = torch.floor(torch.log2(v.abs().clamp_min(2.0 ** -6)))
    return torch.pow(2.0, e - 3)


def compare_fp8(name, other, oa, ob, ref_y, ref_res, meta, tol):
    """FP8 analogue of B.compare. 'LSB' = e4m3 spacing at the value (tolerances unchanged: 3 LSB / 15% / 2.5 LSB)."""
    qa, sa, ra = oa
    row = dict(variant=name, compared_to=other, **meta)
    note = []
    if ob is not None:
        qb, sb, rb = ob
        fa, fb = qa.float(), qb.float()
        d = (fa - fb).abs() / fp8_ulp(torch.maximum(fa.abs(), fb.abs()))
        row["q_max_abs_diff"] = float(d.max().item())
        row["q_mismatch_frac"] = float((fa != fb).float().mean().item())
        rel = (sa - sb).abs() / sb.abs().clamp_min(1e-12)
        row["scale_max_rel_diff"] = float(rel.max().item())
        ok = (row["q_max_abs_diff"] <= tol.q_max_abs and row["q_mismatch_frac"] <= tol.q_mismatch_frac
              and torch.allclose(sa, sb, rtol=tol.scale_rtol, atol=tol.scale_atol))
        if ra is not None and rb is not None:
            row["residual_max_abs_diff"] = float((ra.float() - rb.float()).abs().max().item())
            ok = ok and torch.allclose(ra.float(), rb.float(), atol=tol.res_atol, rtol=tol.res_rtol)
        row["dequant_max_err_lsb"] = ""
    else:                                                # vs the FP32 reference
        v = ref_y / sa                                   # reference in this kernel's own scale units
        err = ((qa.float() - v).abs() / fp8_ulp(v)).max().item()
        row["dequant_max_err_lsb"] = float(err)
        row["q_max_abs_diff"] = row["q_mismatch_frac"] = row["scale_max_rel_diff"] = ""
        ref_scale = ref_y.abs().amax(dim=-1, keepdim=True) / 448.0
        scale_ok = torch.allclose(sa, ref_scale, rtol=tol.scale_rtol, atol=tol.scale_atol)
        if not scale_ok:
            note.append("scale!=ref")
        ok = err <= tol.dequant_lsb and scale_ok
        if ra is not None:
            row["residual_max_abs_diff"] = float((ra.float() - ref_res.float()).abs().max().item())
            ok = ok and torch.allclose(ra.float(), ref_res.float(), atol=tol.res_atol, rtol=tol.res_rtol)
        if not torch.isfinite(qa.float()).all():
            ok = False
            note.append("non-finite")
    row.setdefault("residual_max_abs_diff", "")
    row["passed"] = bool(ok)
    row["note"] = ";".join(note)
    return row


# ------------------------------------------------------------------ environment / protocol
def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return ""


def env_block(args, gpu_tag):
    env = B.env_info()
    env["gpu_tag"] = gpu_tag
    env["driver"] = sh("nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1")
    env["nvcc"] = sh("nvcc --version | tail -1")
    try:
        env["standalone_build"] = S.build_info()
    except Exception as e:
        env["standalone_build"] = f"unavailable: {e}"
    env["clock_sm_mhz_at_start"] = sh("nvidia-smi --query-gpu=clocks.sm --format=csv,noheader | head -1")
    env["clock_lock_mhz"] = os.environ.get("WS7_CLOCK_LOCK_MHZ", "")   # set by run_ws7.sh; "" = not locked by it
    return env


def protocol_block(args, flush_bytes):
    return dict(
        dtype=DTYPE, residual="on (in-place residual update, vLLM semantics)", eps=args.eps, seed=args.seed,
        tokens=args.tokens, hidden=args.hidden,
        timing="CUDA events; kernels replayed through CUDA graphs",
        warm=(f"per variant+shape: an estimate run (5 un-timed + 20 timed eager calls) sizes the graph (target "
              f"{args.target_ms} ms of GPU time, <= {args.max_inner} calls), 3 eager warm-up calls before capture, "
              f"1 un-timed graph replay (warm-up), then {args.reps} timed replays; latency = replay time / calls per "
              f"graph; inputs restored (untimed) before each replay"),
        cold=(f"{args.cold_iters} individually timed replays of a 1-call graph (after 3 eager warm-up calls and 1 un-timed "
              f"replay); before each replay the inputs are restored and an L2-flush buffer of {flush_bytes / 2**20:.0f} MiB "
              f"(>= 8 x L2) is written, both untimed"),
        reps=args.reps, cold_iters=args.cold_iters,
        tolerances=dict(q_max_abs_lsb=args.tol_q_max_abs, q_mismatch_frac=args.tol_q_mismatch_frac,
                        scale_rtol=args.tol_scale_rtol, scale_atol=B.TOL_SCALE_ATOL, dequant_lsb=args.tol_dequant_lsb,
                        res_atol=B.TOL_RES_ATOL, res_rtol=B.TOL_RES_RTOL,
                        fp8_note="for FP8 an LSB is the e4m3 spacing at that value; same numeric tolerances"),
    )


# ------------------------------------------------------------------ one mode
def run_mode(mode, args, env, gpu_tag, out_root):
    """Correctness, then warm + cold timing, of every variant of one mode over the shape grid.
    Writes <out_root>/<mode>/ and returns the number of failed (variant, shape) correctness checks."""
    q_dtype = torch.int8 if mode == "int8" else FP8
    cc = torch.cuda.get_device_capability(0)
    if mode == "fp8" and cc < (8, 9):
        print(f"[{mode}] SKIP: sm_{cc[0]}{cc[1]} has no FP8 (needs sm_89).")
        return 0
    out_dir = os.path.join(out_root, mode)
    os.makedirs(out_dir, exist_ok=True)

    variants: List[B.Variant] = []

    def add(v, required=True):
        ok = v.available
        print(f"[{v.name}] {'OK  ' if ok else 'SKIP'} {v.impl}" + ("" if ok else f"  ({v.reason})"))
        if ok:
            variants.append(v)
        elif required:
            raise SystemExit(f"required variant {v.name} unavailable: {v.reason}")

    # variants[0] is the baseline every ratio is taken against: the unfused pair of the same output type
    add(B.make_v0() if mode == "int8" else v0_fp8_variant())
    for cfg in S.CONFIGS:
        add(copy_variant(mode, cfg))
    if mode == "int8" and not args.no_v3:
        for v in B.make_v3([args.v3_config]):
            add(v, required=False)
    if not args.no_installed:
        add(v1_installed_variant(mode), required=False)

    tol = B.Tol(args.tol_q_max_abs, args.tol_q_mismatch_frac, args.tol_scale_rtol, B.TOL_SCALE_ATOL,
                args.tol_dequant_lsb)
    # cold timing: a buffer of at least 8 x L2 is rewritten before each call to push the inputs out of L2
    l2 = int(env["l2_cache_MB"] * 2**20) or 48 * 2**20
    flush_bytes = (args.flush_mb * 2**20) if args.flush_mb else max(8 * l2, 256 * 2**20)
    flush_buf = torch.empty(flush_bytes // 4, dtype=torch.int32, device="cuda")
    elem = torch.empty((), dtype=B.DTYPES[DTYPE]).element_size()
    timing_method = "cuda_events+cuda_graph"
    v0name = variants[0].name
    compare_fn = B.compare if mode == "int8" else compare_fp8

    with open(os.path.join(out_dir, "env.json"), "w") as f:
        json.dump(dict(env=env, mode=mode, args=vars(args), protocol=protocol_block(args, flush_bytes)), f, indent=2)
    with open(os.path.join(out_dir, "protocol.json"), "w") as f:
        json.dump(protocol_block(args, flush_bytes), f, indent=2)

    rows, check_rows, n_fail = [], [], 0
    total = len(args.hidden) * len(args.tokens)
    k = 0
    for H in args.hidden:
        for T in args.tokens:
            k += 1
            meta = dict(dtype=DTYPE, num_tokens=T, hidden_size=H, residual=int(RESIDUAL))
            x0, w, r0 = B.make_inputs(T, H, DTYPE, RESIDUAL, args.seed)
            passed = {v.name: True for v in variants}
            # ---------- correctness ----------
            ref_y, ref_res = B.reference(x0, w, args.eps, r0)
            outs = {}
            for v in variants:
                try:
                    outs[v.name] = run_once(v, x0, w, r0, args.eps, q_dtype)
                except Exception as e:
                    passed[v.name] = False
                    check_rows.append(dict(variant=v.name, compared_to="run", **meta, passed=False, note=f"error: {e}"))
            for name, o in outs.items():
                r = compare_fn(name, "ref_fp32", o, None, ref_y, ref_res, meta, tol)
                check_rows.append(r)
                passed[name] &= r["passed"]
                if name != v0name and v0name in outs:
                    r = compare_fn(name, v0name, o, outs[v0name], None, None, meta, tol)
                    check_rows.append(r)
                    passed[name] &= r["passed"]
                if name.endswith(tuple(f"_{c}" for c in S.FIXES)) and any(n.endswith("_orig") for n in outs):
                    # a fix must not change the result: compare with the unchanged copy
                    orig = [n for n in outs if n.endswith("_orig")][0]
                    r = compare_fn(name, orig, o, outs[orig], None, None, meta, tol)
                    check_rows.append(r)
                    passed[name] &= r["passed"]
                if name.endswith("_orig"):
                    # fidelity of the copy's numerics: same output as the installed fused kernel?
                    for inst in (n for n in outs if n.startswith("V1_installed")):
                        r = compare_fn(name, inst, o, outs[inst], None, None, meta, tol)
                        check_rows.append(r)
                        passed[name] &= r["passed"]
            n_fail += sum(1 for p in passed.values() if not p)
            del outs, ref_y, ref_res
            # ---------- timing ----------
            line = [f"[{mode} {k}/{total}] H={H:5d} T={T:6d}"]
            for v in variants:
                if not passed[v.name] and not args.bench_failed:
                    line.append(f"{v.name}=FAIL(check)")
                    continue
                b = Bufs.create_q(x0, w, r0, v.needs_scratch, q_dtype)
                fn = lambda v=v, b=b: b.call(v, args.eps)
                # b.reset restores input and residual (the kernels update the residual in place); it is
                # called outside the timed region by the shared timing functions
                for cm in ("warm", "cold"):
                    try:
                        if cm == "warm":
                            samples, inner = B.time_warm(fn, b.reset, RESIDUAL, True, args.reps, args.target_ms,
                                                         args.max_inner)
                        else:
                            samples, inner = B.time_cold(fn, b.reset, RESIDUAL, True, args.cold_iters, flush_buf)
                    except Exception:
                        traceback.print_exc()
                        line.append(f"{v.name}/{cm}=ERR")
                        continue
                    st = B._stats(samples)
                    rows.append(dict(
                        variant=v.name, impl=v.impl, gpu=env["gpu"], **meta, cache_mode=cm,
                        timing_method=timing_method, inner_iters=inner, **st,
                        eff_bandwidth_GBps=B.ideal_bytes(T, H, elem, RESIDUAL) / (st["median_us"] * 1e3),
                        speedup_vs_v0="", check_passed=int(passed[v.name]),
                        torch_version=env["torch_version"], vllm_version=env["vllm_version"],
                        triton_version=env["triton_version"], timestamp=env["timestamp"]))
                    line.append(f"{v.name}/{cm}={st['median_us']:8.2f}us")
                del b
            print("  ".join(line), flush=True)
            del x0, w, r0
            torch.cuda.empty_cache()

    # speedup_vs_v0 = baseline time / variant time, same shape and cache mode (the shared CSV column)
    base = {(r["num_tokens"], r["hidden_size"], r["cache_mode"]): r["median_us"] for r in rows if r["variant"] == v0name}
    for r in rows:
        key = (r["num_tokens"], r["hidden_size"], r["cache_mode"])
        if key in base:
            r["speedup_vs_v0"] = base[key] / r["median_us"]

    fmt = lambda v: f"{v:.6g}" if isinstance(v, float) else v
    with open(os.path.join(out_dir, "bench_results.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=B.CSV_FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow({k_: fmt(r.get(k_, "")) for k_ in B.CSV_FIELDS})
    with open(os.path.join(out_dir, "correctness.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=B.CHECK_FIELDS)
        wr.writeheader()
        for r in check_rows:
            wr.writerow({k_: fmt(r.get(k_, "")) for k_ in B.CHECK_FIELDS})
    bad = [r for r in check_rows if not r.get("passed")]
    print(f"\n[{mode}] wrote {out_dir}/bench_results.csv ({len(rows)} rows), correctness.csv "
          f"({len(check_rows) - len(bad)}/{len(check_rows)} comparisons passed)")
    for r in bad[:20]:
        print("  FAIL", {k_: r.get(k_) for k_ in B.CHECK_FIELDS})
    print(f"[{mode}] geo-mean time ratio vs {v0name} (>1 = slower than the unfused pair):")
    for cm in ("warm", "cold"):
        for v in variants[1:]:
            sp = [1.0 / r["speedup_vs_v0"] for r in rows
                  if r["variant"] == v.name and r["cache_mode"] == cm and r["speedup_vs_v0"] != ""]
            if sp:
                print(f"  {cm:4s} {v.name:22s} {math.exp(sum(map(math.log, sp)) / len(sp)):.3f}x "
                      f"(min {min(sp):.2f}x, max {max(sp):.2f}x, n={len(sp)})")
    return n_fail


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--modes", nargs="+", choices=["int8", "fp8"], default=None,
                    help="default: int8, plus fp8 on sm_89+ GPUs")
    ap.add_argument("--gpu-tag", default=None, help="folder tag, e.g. l4, l40s, a6000")
    ap.add_argument("--tokens", type=int, nargs="+", default=TOKENS)
    ap.add_argument("--hidden", type=int, nargs="+", default=HIDDEN)
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--target-ms", type=float, default=2.0)
    ap.add_argument("--max-inner", type=int, default=500)
    ap.add_argument("--cold-iters", type=int, default=100)
    ap.add_argument("--flush-mb", type=int, default=0)
    ap.add_argument("--eps", type=float, default=B.DEFAULT_EPS)
    ap.add_argument("--seed", type=int, default=B.DEFAULT_SEED)
    ap.add_argument("--v3-config", default="r1w8", help="Triton V3 config for the reference line (best on all 3 GPUs)")
    ap.add_argument("--no-v3", action="store_true")
    ap.add_argument("--no-installed", action="store_true", help="skip the installed-vLLM-V1 fidelity check")
    ap.add_argument("--bench-failed", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny run (2 shapes) to check build + correctness")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--verbose-build", action="store_true")
    ap.add_argument("--tol-q-max-abs", type=int, default=B.TOL_Q_MAX_ABS)
    ap.add_argument("--tol-q-mismatch-frac", type=float, default=B.TOL_Q_MISMATCH_FRAC)
    ap.add_argument("--tol-scale-rtol", type=float, default=B.TOL_SCALE_RTOL)
    ap.add_argument("--tol-dequant-lsb", type=float, default=B.TOL_DEQUANT_LSB)
    return ap.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA GPU required.")
    if args.smoke:      # 2 shapes, few repetitions: checks the build and correctness, not the timings
        args.tokens, args.hidden, args.reps, args.cold_iters = [64, 2048], [2048], 10, 10
    cc = torch.cuda.get_device_capability(0)
    if args.modes is None:
        args.modes = ["int8"] + (["fp8"] if cc >= (8, 9) else [])
    gpu_tag = args.gpu_tag or torch.cuda.get_device_name(0).lower().replace("nvidia", "").strip().replace(" ", "")
    out_root = args.out_dir or os.path.join(HERE, "results", f"{gpu_tag}_cu129" + ("_smoke" if args.smoke else ""))
    os.makedirs(out_root, exist_ok=True)
    print("building standalone module (first call compiles; ~2-5 min) ...", flush=True)
    t0 = time.time()
    S.load(verbose=args.verbose_build)
    print(f"build/import ok in {time.time() - t0:.0f}s: {S.build_info()['compiled_with']}", flush=True)
    env = env_block(args, gpu_tag)
    print(json.dumps(env, indent=2), flush=True)
    n_fail = 0
    for mode in args.modes:
        n_fail += run_mode(mode, args, env, gpu_tag, out_root)
    print(f"\nResults in {out_root}")
    if n_fail:
        print(f"{n_fail} variant/shape correctness failure(s)")
        sys.exit(2)


if __name__ == "__main__":
    main()
