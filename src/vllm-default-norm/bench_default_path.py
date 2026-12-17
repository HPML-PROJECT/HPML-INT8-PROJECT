#!/usr/bin/env python3
"""Time the norm + quant path vLLM runs by default (IND) next to V0, V1 and V3. See README.md.

  python bench_default_path.py --quick
  python bench_default_path.py --out-dir results/l4
"""
import os
import sys

# Set before importing torch so Inductor keeps its generated code.
_OUT_HINT = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--out-dir" and i + 1 < len(sys.argv)),
                 "results/l4_quick" if "--quick" in sys.argv else "results/l4")
os.environ.setdefault("TORCH_COMPILE_DEBUG", "1")
os.environ.setdefault("TORCH_COMPILE_DEBUG_DIR", os.path.abspath(os.path.join(_OUT_HINT, "torch_compile_debug")))

import argparse  # noqa: E402
import csv  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import traceback  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "triton-v3"))
import torch  # noqa: E402
import bench_rmsnorm_int8 as bench  # noqa: E402

Variant = bench.Variant
CSV_FIELDS = bench.CSV_FIELDS + ["v3_config", "stack"]


def _vllm_native_fused_add_rms_norm():
    try:
        from vllm import ir
        fn = ir.ops.fused_add_rms_norm.impls["native"].impl_fn
        return fn, "vllm.ir.ops.fused_add_rms_norm.impls['native']"
    except Exception:
        pass

    # Fallback: copy of vllm/ir/ops/layernorm.py at v0.34.0.
    def fn(x, x_residual, weight, epsilon, variance_size=None):
        orig_dtype = x.dtype
        x = x.to(torch.float32)
        x = x + x_residual.to(torch.float32)
        x_residual = x.to(orig_dtype)
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + epsilon)
        if weight is not None:
            x = x.to(weight.dtype) * weight
        return x.to(orig_dtype), x_residual

    return fn, "copy of vllm/ir/ops/layernorm.py fused_add_rms_norm (v0.34.0)"


def make_ind(dynamic: bool) -> Variant:
    name = "IND" if dynamic else "IND_s"
    v = Variant(name, "torch.compile(vLLM native fused_add_rms_norm) -> vllm dynamic_scaled_int8_quant"
                + (" [dynamic tokens, as vLLM]" if dynamic else " [static shapes]"))
    ver, err = bench._load_vllm()
    if ver is None:
        v.reason = "vLLM import failed: " + err
        return v
    C = torch.ops._C
    if not hasattr(C, "dynamic_scaled_int8_quant"):
        v.reason = "torch.ops._C.dynamic_scaled_int8_quant missing"
        return v
    native, src = _vllm_native_fused_add_rms_norm()
    v.impl += f" [{src}]"

    def region(x, residual, w, q_out, s_out, eps: float):
        y, new_res = native(x, residual, w, eps)
        residual.copy_(new_res)
        C.dynamic_scaled_int8_quant(q_out, y, s_out, None)

    compiled = torch.compile(region, fullgraph=True, dynamic=False if not dynamic else None)

    def run(x, w, eps, q_out, s_out, residual, scratch):
        if residual is None:
            raise RuntimeError("IND rebuilds the residual path only (as in every decoder layer)")
        if dynamic:
            for t in (x, residual, q_out, s_out):
                torch._dynamo.maybe_mark_dynamic(t, 0)
        compiled(x, residual, w, q_out, s_out, eps)

    try:
        T, H = 4, 256
        g = torch.Generator(device="cpu").manual_seed(0)
        x = torch.randn(T, H, generator=g).half().cuda()
        r = torch.randn(T, H, generator=g).half().cuda()
        w = torch.ones(H).half().cuda()
        q = torch.zeros(T, H, dtype=torch.int8, device="cuda")
        s = torch.zeros(T, 1, dtype=torch.float32, device="cuda")
        run(x, w, 1e-6, q, s, r, None)
        torch.cuda.synchronize()
        if not ((s > 0).all() and q.abs().max() >= 120):
            raise RuntimeError("probe gave bad output")
        v.run, v.available = run, True
    except Exception as e:
        v.reason = f"{type(e).__name__}: {str(e).splitlines()[0][:200]}"
    return v


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", nargs="+", default=["V0", "IND", "IND_s", "V1", "V3"],
                    choices=["V0", "IND", "IND_s", "V1", "V3"])
    ap.add_argument("--v3-configs", nargs="+", default=bench.DEFAULT_V3_CONFIGS)
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 8, 64, 256, 1024, 2048, 4096, 8192, 16384])
    ap.add_argument("--hidden", type=int, nargs="+", default=[2048, 4096], help="Qwen3-1.7B: 2048")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp16"])
    ap.add_argument("--cache-modes", nargs="+", default=["warm", "cold"], choices=["warm", "cold"])
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--target-ms", type=float, default=2.0)
    ap.add_argument("--max-inner", type=int, default=500)
    ap.add_argument("--cold-iters", type=int, default=100)
    ap.add_argument("--eps", type=float, default=bench.DEFAULT_EPS)
    ap.add_argument("--seed", type=int, default=bench.DEFAULT_SEED)
    ap.add_argument("--autotune-tokens", type=int, default=8192,
                    help="first IND call per hidden size uses this many tokens, so Inductor tunes its kernel at a "
                         "prefill-sized batch as in vLLM's start-up profile run (vLLM's default max batched tokens)")
    ap.add_argument("--quick", action="store_true", help="H=2048, T=1 64 4096, few reps")
    ap.add_argument("--out-dir", default=None)
    return ap.parse_args()


def main():
    a = parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA GPU required.")
    if a.quick:
        a.tokens, a.hidden, a.reps, a.cold_iters = [1, 64, 4096], [2048], 20, 30
    a.out_dir = a.out_dir or _OUT_HINT
    os.makedirs(a.out_dir, exist_ok=True)
    torch._dynamo.config.cache_size_limit = 64
    if hasattr(torch._dynamo.config, "accumulated_cache_size_limit"):
        torch._dynamo.config.accumulated_cache_size_limit = 512

    env = bench.env_info()
    stack = f"torch {env['torch_version']} / vLLM {env['vllm_version']} / Triton {env['triton_version']}"
    print(json.dumps(env, indent=2))
    if not str(env.get("vllm_version", "")).startswith("0.34"):
        print(f"WARNING: this benchmark belongs on the midpoint stack (vLLM 0.34); this is {stack}")

    variants = []
    for n in a.variants:
        vs = {"V0": lambda: [bench.make_v0()], "V1": lambda: [bench.make_v1()],
              "IND": lambda: [make_ind(True)], "IND_s": lambda: [make_ind(False)],
              "V3": lambda: bench.make_v3(a.v3_configs)}[n]()
        for v in vs:
            print(f"[{v.name}] {'OK  ' if v.available else 'SKIP'} {v.impl}" + ("" if v.available else f"  ({v.reason})"))
            if v.available:
                variants.append(v)
    if not any(v.name == "IND" for v in variants):
        sys.exit("The vLLM default path (IND) could not be built - nothing to measure.")

    # vLLM's first call (its start-up profile run) is prefill-sized, and Inductor tunes on it. Do the same.
    for v in variants:
        if v.name == "IND":
            for H in a.hidden:
                x0, w, r0 = bench.make_inputs(a.autotune_tokens, H, a.dtype, True, a.seed)
                bench.run_once(v, x0, w, r0, a.eps)
                del x0, w, r0
            torch.cuda.empty_cache()
            print(f"[IND] first call per hidden size at T={a.autotune_tokens} (Inductor tunes here, as in vLLM)")

    tol = bench.Tol()
    with open(os.path.join(a.out_dir, "env.json"), "w") as f:
        json.dump(dict(env=env, args=vars(a), tolerances=vars(tol), stack=stack,
                       variants={v.name: v.impl for v in variants}), f, indent=2)

    l2 = int(env["l2_cache_MB"] * 2**20) or 48 * 2**20
    flush = torch.empty(max(8 * l2, 256 * 2**20) // 4, dtype=torch.int32, device="cuda") \
        if "cold" in a.cache_modes else None
    elem = torch.empty((), dtype=bench.DTYPES[a.dtype]).element_size()
    rows, checks, nfail = [], [], 0
    for H in a.hidden:
        for T in a.tokens:
            meta = dict(dtype=a.dtype, num_tokens=T, hidden_size=H, residual=1)
            x0, w, r0 = bench.make_inputs(T, H, a.dtype, True, a.seed)
            ref_y, ref_res = bench.reference(x0, w, a.eps, r0)
            ok = {}
            for v in variants:
                try:
                    r = bench.compare(v.name, "ref_fp32", bench.run_once(v, x0, w, r0, a.eps), None, ref_y, ref_res,
                                      meta, tol)
                except Exception as e:
                    r = dict(variant=v.name, compared_to="ref_fp32", **meta, passed=False, note=f"error: {e}")
                checks.append(r)
                ok[v.name] = bool(r["passed"])
                nfail += not ok[v.name]
            line = [f"H={H:5d} T={T:6d}"]
            for v in variants:
                if not ok[v.name]:
                    line.append(f"{v.name}=FAIL")
                    continue
                b = bench.Buffers.create(x0, w, r0, v.needs_scratch)
                fn = lambda v=v, b=b: b.call(v, a.eps)
                for cm in a.cache_modes:
                    try:
                        if cm == "warm":
                            s, inner = bench.time_warm(fn, b.reset, True, True, a.reps, a.target_ms, a.max_inner)
                        else:
                            s, inner = bench.time_cold(fn, b.reset, True, True, a.cold_iters, flush)
                    except Exception:
                        traceback.print_exc()
                        line.append(f"{v.name}/{cm}=ERR")
                        continue
                    st = bench._stats(s)
                    rows.append(dict(variant=v.name, impl=v.impl, gpu=env["gpu"], **meta, cache_mode=cm,
                                     timing_method="cuda_events+cuda_graph", inner_iters=inner, **st,
                                     eff_bandwidth_GBps=bench.ideal_bytes(T, H, elem, True) / (st["median_us"] * 1e3),
                                     speedup_vs_v0="", check_passed=1, torch_version=env["torch_version"],
                                     vllm_version=env["vllm_version"], triton_version=env["triton_version"],
                                     timestamp=env["timestamp"],
                                     v3_config=v.name[3:] if v.name.startswith("V3_") else "", stack=stack))
                    if not v.name.startswith("V3_"):
                        line.append(f"{v.name}/{cm}={st['median_us']:.2f}")
                del b
            bw = {}
            for r in rows:
                if r["variant"].startswith("V3_") and r["num_tokens"] == T and r["hidden_size"] == H:
                    k = r["cache_mode"]
                    if k not in bw or r["median_us"] < bw[k][1]:
                        bw[k] = (r["variant"], r["median_us"])
            line += [f"V3best/{k}={n[3:]}:{t:.2f}" for k, (n, t) in bw.items()]
            print("  ".join(line), flush=True)
            del x0, w, r0, ref_y, ref_res
            torch.cuda.empty_cache()

    base = {(r["num_tokens"], r["hidden_size"], r["cache_mode"]): r["median_us"] for r in rows if r["variant"] == "V0"}
    for r in rows:
        b = base.get((r["num_tokens"], r["hidden_size"], r["cache_mode"]))
        r["speedup_vs_v0"] = b / r["median_us"] if b else ""
    fmt = lambda x: f"{x:.6g}" if isinstance(x, float) else x
    with open(os.path.join(a.out_dir, "bench_results.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, CSV_FIELDS)
        wr.writeheader()
        for r in rows:
            wr.writerow({c: fmt(r.get(c, "")) for c in CSV_FIELDS})
    with open(os.path.join(a.out_dir, "correctness.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, bench.CHECK_FIELDS)
        wr.writeheader()
        for r in checks:
            wr.writerow({c: fmt(r.get(c, "")) for c in bench.CHECK_FIELDS})
    save_inductor_code(a.out_dir)
    print(f"\nCorrectness: {len(checks) - nfail}/{len(checks)} passed. Wrote {a.out_dir}/bench_results.csv, correctness.csv")
    sys.exit(2 if nfail else 0)


def save_inductor_code(out_dir):
    dbg = os.environ.get("TORCH_COMPILE_DEBUG_DIR", "")
    files = sorted(glob.glob(os.path.join(dbg, "**", "output_code.py"), recursive=True))
    dst = os.path.join(out_dir, "inductor_code")
    os.makedirs(dst, exist_ok=True)
    kernels = {}
    for i, p in enumerate(files):
        q = os.path.join(dst, f"output_code_{i:02d}.py")
        shutil.copy(p, q)
        src = open(p, errors="ignore").read()
        for k in re.findall(r"^def (triton_\w+)\(", src, re.M):
            kernels.setdefault(k, []).append(os.path.basename(q))
    with open(os.path.join(dst, "kernels.json"), "w") as f:
        json.dump(kernels, f, indent=1)
    print(f"Inductor code: {len(files)} graphs, kernels {sorted(kernels)} -> {dst}/")
    shutil.rmtree(dbg, ignore_errors=True)


if __name__ == "__main__":
    main()
