#!/usr/bin/env python3
"""
Fix V1 the way the profiler diagnosis suggests, and compare with vLLM's fused FP8 path.

Both studies time a standalone copy of vLLM 0.34's fused kernel (v1_standalone/), built the same way on every GPU,
so the L4 and the L40S time the same code even though the installed vLLM is 0.23 (CUDA 12.9 stack).
Inputs, the FP32 reference, tolerances, CUDA-graph timing and the cold-cache flush are the Part 3 benchmark's
(../triton-v3/bench_rmsnorm_int8.py), i.e. the same as V0-V3 in the cross-GPU Part 3 runs.

V1 fix (INT8), one change at a time, all compared with V0:
  V0            installed vLLM, unfused: fused_add_rms_norm -> dynamic_scaled_int8_quant   (baseline)
  V1            installed vLLM fused kernel (reference only; a different vLLM version on this stack)
  V1c           standalone copy of vLLM 0.34's V1, unchanged: 1024-thread blocks, 8-byte BF16 loads
  V1c_b256      fix 1: 256-thread blocks
  V1c_v8        fix 2: 16-byte BF16 loads (8 elements per access)
  V1c_b256_v8   fixes 1 + 2
  V3_<cfg>      our Triton kernel (best config on every GPU: r1w8)
  If the diagnosis is right, V1c is slower than V0 in the slow zone and the fixed copies are not.

FP8 (e4m3, needs sm_89+: L4, L40S; skipped on the A6000), compared with F8_V0:
  F8_V0         installed vLLM, unfused: fused_add_rms_norm -> dynamic_per_token_scaled_fp8_quant (baseline)
  F8_V1c        the same standalone copy with FP8 output = vLLM's fused FP8 path (same kernel source as V1)
  F8_V1c_b256_v8  the V1 fix applied to FP8
  Question: does fused FP8 show the same slowdown as fused INT8 (V1c/V0 vs F8_V1c/F8_V0)?

Usage (from this folder, in the CUDA 12.9 env):
  python bench_v1fix_fp8.py --quick                       # ~3 min smoke test (also builds the kernel)
  python bench_v1fix_fp8.py --out-dir results/<gpu>_v1fix_fp8
  python bench_v1fix_fp8.py --studies v1fix --out-dir ...   # INT8 only
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import traceback
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch

from common import DEFAULT_V3_CONFIG, bench, gpu_tag, working_set_mb

Variant = bench.Variant
FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0

INT8_VARIANTS = ["V0", "V1", "V1c", "V1c_b256", "V1c_v8", "V1c_b256_v8", "V3"]
FP8_VARIANTS = ["F8_V0", "F8_V1c", "F8_V1c_b256_v8"]
COPY_CFG = {"V1c": (1024, 4), "V1c_b256": (256, 4), "V1c_v8": (1024, 8), "V1c_b256_v8": (256, 8),
            "F8_V1c": (1024, 4), "F8_V1c_b256_v8": (256, 8)}

CSV_FIELDS = bench.CSV_FIELDS + ["quant", "baseline", "block", "vec", "working_set_MB", "stack"]
CHECK_FIELDS = bench.CHECK_FIELDS + ["quant", "bit_identical"]


# --------------------------------------------------------------------------------------------------
# Variants
# --------------------------------------------------------------------------------------------------
def _ext():
    from v1_standalone import ext  # compiles on first import
    return ext


def make_copy(name: str) -> Variant:
    block, vec = COPY_CFG[name]
    quant = "fp8" if name.startswith("F8_") else "int8"
    v = Variant(name, f"standalone vLLM 0.34 fused kernel ({quant}), block<={block}, {vec * 2} B loads")
    v.quant, v.block, v.vec = quant, block, vec
    try:
        ext = _ext()
    except Exception as e:
        v.reason = f"standalone kernel build failed: {type(e).__name__}: {str(e).splitlines()[0][:200]}"
        return v

    def run(x, w, eps, q_out, s_out, residual, scratch, block=block, vec=vec):
        ext.rms_norm_dynamic_per_token_quant(q_out, x, w, s_out, eps, residual, block, vec)

    if quant == "int8":
        return bench._pick(v, [("torch extension", run)])
    return _pick_fp8(v, [("torch extension", run)])


def make_f8_v0() -> Variant:
    v = Variant("F8_V0", "vllm fused_add_rms_norm + dynamic_per_token_scaled_fp8_quant (unfused)", needs_scratch=True)
    v.quant, v.block, v.vec = "fp8", "", ""
    ver, err = bench._load_vllm()
    if ver is None:
        v.reason = "vLLM import failed: " + err
        return v
    C = torch.ops._C
    if not all(hasattr(C, n) for n in ("rms_norm", "fused_add_rms_norm", "dynamic_per_token_scaled_fp8_quant")):
        v.reason = "torch.ops._C lacks rms_norm / fused_add_rms_norm / dynamic_per_token_scaled_fp8_quant"
        return v

    def run(x, w, eps, q_out, s_out, residual, scratch):
        if residual is None:
            C.rms_norm(scratch, x, w, eps)
            C.dynamic_per_token_scaled_fp8_quant(q_out, scratch, s_out, None)
        else:
            C.fused_add_rms_norm(x, residual, w, eps)
            C.dynamic_per_token_scaled_fp8_quant(q_out, x, s_out, None)

    return _pick_fp8(v, [("torch.ops._C", run)])


def _probe_fp8(run, needs_scratch, residual):
    T, H = 4, 256
    g = torch.Generator(device="cpu").manual_seed(0)
    x = torch.randn(T, H, generator=g).half().cuda()
    w = torch.ones(H).half().cuda()
    r = torch.randn(T, H, generator=g).half().cuda() if residual else None
    q = torch.zeros(T, H, dtype=FP8, device="cuda")
    s = torch.zeros(T, 1, dtype=torch.float32, device="cuda")
    scratch = torch.empty_like(x) if needs_scratch else None
    run(x, w, 1e-6, q, s, r, scratch)
    torch.cuda.synchronize()
    return bool((s > 0).all().item()) and float(q.float().abs().max().item()) >= 400.0


def _pick_fp8(v: Variant, candidates):
    errs = []
    for label, run in candidates:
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


def build_variants(names, v3_config):
    out = []
    for n in names:
        if n == "V0":
            v = bench.make_v0()
        elif n == "V1":
            v = bench.make_v1()
        elif n == "V3":
            v = bench.make_v3([v3_config])[0]
        elif n == "F8_V0":
            v = make_f8_v0()
        else:
            v = make_copy(n)
        if not hasattr(v, "quant"):
            v.quant, v.block, v.vec = "int8", "", ""
        print(f"[{v.name}] {'OK  ' if v.available else 'SKIP'} {v.impl}" + ("" if v.available else f"  ({v.reason})"))
        if v.available:
            out.append(v)
    return out


# --------------------------------------------------------------------------------------------------
# Buffers / correctness
# --------------------------------------------------------------------------------------------------
@dataclass
class Buffers(bench.Buffers):
    @classmethod
    def create_q(cls, x0, w, r0, needs_scratch, qdtype):
        b = cls.create(x0, w, r0, needs_scratch)
        if qdtype != torch.int8:
            b.q = torch.empty(x0.shape, dtype=qdtype, device=x0.device)
        return b


def run_once(v, x0, w, r0, eps):
    b = Buffers.create_q(x0, w, r0, v.needs_scratch, FP8 if v.quant == "fp8" else torch.int8)
    b.call(v, eps)
    torch.cuda.synchronize()
    return b.q.clone(), b.s.clone(), (None if b.r is None else b.r.clone())


def _fp8_ordinal(q):
    """Signed position on the e4m3 grid, so |a - b| counts FP8 steps between two codes."""
    u = q.view(torch.uint8).int()
    mag = u & 0x7F
    return torch.where(u >= 128, -mag, mag)


def compare_fp8(name, other, outs_a, outs_b, ref_y, ref_res, meta, tol) -> dict:
    qa, sa, ra = outs_a
    row = dict(variant=name, compared_to=other, **meta)
    note = []
    if outs_b is not None:
        qb, sb, rb = outs_b
        d = (_fp8_ordinal(qa) - _fp8_ordinal(qb)).abs()
        row["q_max_abs_diff"] = int(d.max().item())          # in FP8 steps
        row["q_mismatch_frac"] = float((d > 0).float().mean().item())
        row["scale_max_rel_diff"] = float(((sa - sb).abs() / sb.abs().clamp_min(1e-12)).max().item())
        ok = (row["q_max_abs_diff"] <= tol.q_max_abs and row["q_mismatch_frac"] <= tol.q_mismatch_frac
              and torch.allclose(sa, sb, rtol=tol.scale_rtol, atol=tol.scale_atol))
        if ra is not None and rb is not None:
            row["residual_max_abs_diff"] = float((ra.float() - rb.float()).abs().max().item())
            ok = ok and torch.allclose(ra.float(), rb.float(), atol=tol.res_atol, rtol=tol.res_rtol)
        row["dequant_max_err_lsb"] = ""
        row["bit_identical"] = int(torch.equal(qa.view(torch.uint8), qb.view(torch.uint8)) and torch.equal(sa, sb))
    else:
        deq = qa.float() * sa
        # e4m3: 3 mantissa bits -> round-to-nearest error <= 1/16 of |value|; BF16 rounding upstream can move a
        # value across a rounding boundary, so allow one full FP8 step (1/8) plus a subnormal floor.
        bound = 0.13 * ref_y.abs() + sa * 2.0 ** -7
        excess = (deq - ref_y).abs() / bound
        row["dequant_max_err_lsb"] = float(excess.max().item())  # <= 1.0 passes (fraction of the FP8 bound)
        row["q_max_abs_diff"] = row["q_mismatch_frac"] = row["scale_max_rel_diff"] = ""
        ref_scale = ref_y.abs().amax(dim=-1, keepdim=True) / FP8_MAX
        scale_ok = torch.allclose(sa, ref_scale, rtol=tol.scale_rtol, atol=tol.scale_atol)
        if not scale_ok:
            note.append("scale!=ref")
        ok = row["dequant_max_err_lsb"] <= 1.0 and scale_ok
        if ra is not None:
            row["residual_max_abs_diff"] = float((ra.float() - ref_res.float()).abs().max().item())
            ok = ok and torch.allclose(ra.float(), ref_res.float(), atol=tol.res_atol, rtol=tol.res_rtol)
        if not torch.isfinite(deq).all():
            ok = False
            note.append("non-finite")
        row["bit_identical"] = ""
    row.setdefault("residual_max_abs_diff", "")
    row["passed"] = bool(ok)
    row["note"] = ";".join(note)
    row["quant"] = "fp8"
    return row


def compare_int8(name, other, outs_a, outs_b, ref_y, ref_res, meta, tol) -> dict:
    row = bench.compare(name, other, outs_a, outs_b, ref_y, ref_res, meta, tol)
    row["quant"] = "int8"
    if outs_b is not None:
        row["bit_identical"] = int(torch.equal(outs_a[0], outs_b[0]) and torch.equal(outs_a[1], outs_b[1]))
    else:
        row["bit_identical"] = ""
    return row


def pairs_for(name, present):
    """Which earlier variants each variant is checked against."""
    key = "V3" if name.startswith("V3_") else name
    want = {"V1": ["V0"], "V1c": ["V0", "V1"], "V1c_b256": ["V0", "V1c"], "V1c_v8": ["V0", "V1c"],
            "V1c_b256_v8": ["V0", "V1c"], "V3": ["V0"],
            "F8_V1c": ["F8_V0"], "F8_V1c_b256_v8": ["F8_V0", "F8_V1c"]}.get(key, [])
    return [p for p in want if p in present]


# --------------------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--studies", nargs="+", default=["v1fix", "fp8"], choices=["v1fix", "fp8"])
    ap.add_argument("--int8-variants", nargs="+", default=INT8_VARIANTS, choices=INT8_VARIANTS)
    ap.add_argument("--fp8-variants", nargs="+", default=FP8_VARIANTS, choices=FP8_VARIANTS)
    ap.add_argument("--v3-config", default=DEFAULT_V3_CONFIG)
    # same grid and timing settings as the cu129 Part 3 runs
    ap.add_argument("--tokens", type=int, nargs="+", default=[8, 64, 256, 1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--hidden", type=int, nargs="+", default=[2048, 4096])
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--residual", choices=["on", "off"], default="on")
    ap.add_argument("--cache-modes", nargs="+", default=["warm", "cold"], choices=["warm", "cold"])
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--target-ms", type=float, default=2.0)
    ap.add_argument("--max-inner", type=int, default=500)
    ap.add_argument("--cold-iters", type=int, default=100)
    ap.add_argument("--eps", type=float, default=bench.DEFAULT_EPS)
    ap.add_argument("--seed", type=int, default=bench.DEFAULT_SEED)
    ap.add_argument("--bench-failed", action="store_true")
    ap.add_argument("--quick", action="store_true", help="smoke test: H=2048, T=256 and 4096, few reps")
    ap.add_argument("--out-dir", default=None)
    return ap.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA GPU required.")
    if args.quick:
        args.tokens, args.hidden, args.reps, args.cold_iters = [256, 4096], [2048], 20, 30
    tag = gpu_tag()
    args.out_dir = args.out_dir or os.path.join("results", f"{tag}_v1fix_fp8" + ("_quick" if args.quick else ""))
    os.makedirs(args.out_dir, exist_ok=True)

    env = bench.env_info()
    cap = torch.cuda.get_device_capability(0)
    names = []
    if "v1fix" in args.studies:
        names += args.int8_variants
    if "fp8" in args.studies:
        if cap < (8, 9):
            print(f"FP8 skipped: it needs sm_89+ and this GPU is sm_{cap[0]}{cap[1]} ({env['gpu']}).")
        else:
            names += [n for n in args.fp8_variants]
            if "V0" not in names:   # V1c/V0 is the INT8 side of the FP8 comparison
                names = ["V0", "V1c"] + names
    names = list(dict.fromkeys(names))

    tol = bench.Tol()
    stack = f"torch {env['torch_version']} / CUDA {env['cuda_version']} / vLLM {env['vllm_version']} / Triton {env['triton_version']}"
    with open(os.path.join(args.out_dir, "env.json"), "w") as f:
        json.dump(dict(env=env, args=vars(args), tolerances=vars(tol), stack=stack,
                       standalone_kernel="vLLM v0.34.0 rms_norm_dynamic_per_token_quant (vectorized path), "
                                         "see v1_standalone/v1_standalone.cu"), f, indent=2)
    print(json.dumps(env, indent=2))

    variants = build_variants(names, args.v3_config)
    if not variants:
        sys.exit("No variants available.")
    present = [v.name for v in variants]
    for need in ("V0", "V1c"):
        if need in names and need not in present:
            print(f"WARNING: {need} unavailable, the V1-fix ratios will be incomplete.")

    l2 = int(env["l2_cache_MB"] * 2**20) or 48 * 2**20
    flush_buf = torch.empty(max(8 * l2, 256 * 2**20) // 4, dtype=torch.int32, device="cuda") \
        if "cold" in args.cache_modes else None
    res = args.residual == "on"
    elem = torch.empty((), dtype=bench.DTYPES[args.dtype]).element_size()

    rows, checks, n_fail = [], [], 0
    total, k = len(args.hidden) * len(args.tokens), 0
    for H in args.hidden:
        for T in args.tokens:
            k += 1
            meta = dict(dtype=args.dtype, num_tokens=T, hidden_size=H, residual=int(res))
            x0, w, r0 = bench.make_inputs(T, H, args.dtype, res, args.seed)
            ref_y, ref_res = bench.reference(x0, w, args.eps, r0)

            outs, passed = {}, {v.name: True for v in variants}
            for v in variants:
                try:
                    outs[v.name] = run_once(v, x0, w, r0, args.eps)
                except Exception as e:
                    passed[v.name] = False
                    checks.append(dict(variant=v.name, compared_to="run", **meta, passed=False, note=f"error: {e}",
                                       quant=v.quant))
            for v in variants:
                if v.name not in outs:
                    continue
                cmp = compare_fp8 if v.quant == "fp8" else compare_int8
                r = cmp(v.name, "ref_fp32", outs[v.name], None, ref_y, ref_res, meta, tol)
                checks.append(r)
                passed[v.name] &= r["passed"]
                for other in pairs_for(v.name, outs):
                    r = cmp(v.name, other, outs[v.name], outs[other], None, None, meta, tol)
                    checks.append(r)
                    # the installed vLLM V1 is a different version: a mismatch with it is reported, not fatal
                    if other != "V1":
                        passed[v.name] &= r["passed"]
            n_fail += sum(1 for p in passed.values() if not p)
            del outs

            line = [f"[{k}/{total}] H={H:5d} T={T:6d}"]
            for v in variants:
                if not passed[v.name] and not args.bench_failed:
                    line.append(f"{v.name}=FAIL(check)")
                    continue
                b = Buffers.create_q(x0, w, r0, v.needs_scratch, FP8 if v.quant == "fp8" else torch.int8)
                fn = lambda v=v, b=b: b.call(v, args.eps)
                for cm in args.cache_modes:
                    try:
                        if cm == "warm":
                            samples, inner = bench.time_warm(fn, b.reset, res, True, args.reps, args.target_ms,
                                                             args.max_inner)
                        else:
                            samples, inner = bench.time_cold(fn, b.reset, res, True, args.cold_iters, flush_buf)
                    except Exception:
                        traceback.print_exc()
                        line.append(f"{v.name}/{cm}=ERR")
                        continue
                    st = bench._stats(samples)
                    rows.append(dict(
                        variant=v.name, impl=v.impl, gpu=env["gpu"], **meta, cache_mode=cm,
                        timing_method="cuda_events+cuda_graph", inner_iters=inner, **st,
                        eff_bandwidth_GBps=bench.ideal_bytes(T, H, elem, res) / (st["median_us"] * 1e3),
                        speedup_vs_v0="", check_passed=int(passed[v.name]),
                        torch_version=env["torch_version"], vllm_version=env["vllm_version"],
                        triton_version=env["triton_version"], timestamp=env["timestamp"],
                        quant=v.quant, baseline="F8_V0" if v.quant == "fp8" else "V0",
                        block=v.block, vec=v.vec, working_set_MB=round(working_set_mb(T, H, elem, res), 3),
                        stack=stack))
                    line.append(f"{v.name}/{cm}={st['median_us']:.2f}us")
                del b
            print("  ".join(line), flush=True)
            del x0, w, r0, ref_y, ref_res
            torch.cuda.empty_cache()

    # speed-up vs the unfused baseline of the same output format (V0 for INT8, F8_V0 for FP8)
    base = {(r["variant"], r["num_tokens"], r["hidden_size"], r["cache_mode"]): r["median_us"]
            for r in rows if r["variant"] in ("V0", "F8_V0")}
    for r in rows:
        b = base.get((r["baseline"], r["num_tokens"], r["hidden_size"], r["cache_mode"]))
        if b:
            r["speedup_vs_v0"] = b / r["median_us"]

    fmt = lambda v: f"{v:.6g}" if isinstance(v, float) else v
    with open(os.path.join(args.out_dir, "bench_results.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow({c: fmt(r.get(c, "")) for c in CSV_FIELDS})
    with open(os.path.join(args.out_dir, "correctness.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=CHECK_FIELDS)
        wr.writeheader()
        for r in checks:
            wr.writerow({c: fmt(r.get(c, "")) for c in CHECK_FIELDS})

    bad = [r for r in checks if not r.get("passed") and r.get("compared_to") != "V1"]
    print(f"\nWrote {args.out_dir}/bench_results.csv ({len(rows)} rows), correctness.csv ({len(checks)} rows)")
    print(f"Cross-check: {len(checks) - len(bad)}/{len(checks)} passed (mismatches vs the installed V1 are informational)")
    for r in bad[:20]:
        print("  FAIL", {c: r.get(c) for c in ("variant", "compared_to", "num_tokens", "hidden_size", "note")})
    ident = [r for r in checks if r.get("variant") == "V1c" and r.get("compared_to") == "V1"]
    if ident:
        n = sum(1 for r in ident if r.get("bit_identical") == 1)
        print(f"V1c (vLLM 0.34 copy) bit-identical to the installed vLLM {env['vllm_version']} V1 in {n}/{len(ident)} shapes")

    print("\nTime / baseline (median, <1 = faster than the unfused pair):")
    for cm in args.cache_modes:
        for v in variants:
            sp = [r["speedup_vs_v0"] for r in rows if r["variant"] == v.name and r["cache_mode"] == cm and r["speedup_vs_v0"]]
            if sp:
                ratios = [1 / s for s in sp]
                gm = math.exp(sum(math.log(x) for x in ratios) / len(ratios))
                print(f"  {cm:4s} {v.name:15s} geo-mean {gm:.2f}  (min {min(ratios):.2f}, max {max(ratios):.2f})")
    sys.exit(2 if n_fail else 0)


if __name__ == "__main__":
    main()
