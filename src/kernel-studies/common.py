import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
TRITON_V3 = os.path.join(REPO, "triton-v3")
EVAL = os.path.join(REPO, "vllm-evaluation")
for p in (HERE, TRITON_V3, EVAL):
    if p not in sys.path:
        sys.path.insert(0, p)

import bench_rmsnorm_int8 as bench  # noqa: E402

AUTHOR_REPO = "https://github.com/AshrithaG/int8-linear.git"
AUTHOR_COMMIT = "811ecf9eb75f03d84aef469d546a315a05ea255a"
AUTHOR_DIR = os.path.join(HERE, "int8-linear")
V3_FIXED = "r1w8"


def run_grid(variants, tokens, hidden, dtype="bf16", residual=True, cache_modes=("warm", "cold"), reps=100,
             target_ms=2.0, max_inner=500, cold_iters=100, eps=None, seed=None, pairs=("V0",)):
    import torch
    eps = bench.DEFAULT_EPS if eps is None else eps
    seed = bench.DEFAULT_SEED if seed is None else seed
    env = bench.env_info()
    tol = bench.Tol()
    l2 = int(env["l2_cache_MB"] * 2**20) or 48 * 2**20
    flush = torch.empty(max(8 * l2, 256 * 2**20) // 4, dtype=torch.int32, device="cuda") if "cold" in cache_modes else None
    elem = torch.empty((), dtype=bench.DTYPES[dtype]).element_size()
    rows, checks = [], []
    for H in hidden:
        for T in tokens:
            meta = dict(dtype=dtype, num_tokens=T, hidden_size=H, residual=int(residual))
            x0, w, r0 = bench.make_inputs(T, H, dtype, residual, seed)
            ref_y, ref_res = bench.reference(x0, w, eps, r0)
            outs, ok = {}, {}
            for v in variants:
                try:
                    outs[v.name] = bench.run_once(v, x0, w, r0, eps)
                    c = bench.compare(v.name, "ref_fp32", outs[v.name], None, ref_y, ref_res, meta, tol)
                except Exception as e:
                    c = dict(variant=v.name, compared_to="ref_fp32", **meta, passed=False, note=f"error: {e}")
                checks.append(c)
                ok[v.name] = bool(c["passed"])
            for v in variants:
                for p in pairs:
                    if p != v.name and p in outs and v.name in outs:
                        c = bench.compare(v.name, p, outs[v.name], outs[p], None, None, meta, tol)
                        checks.append(c)
                        ok[v.name] &= bool(c["passed"])
            line = [f"H={H:5d} T={T:6d}"]
            for v in variants:
                if not ok[v.name]:
                    line.append(f"{v.name}=FAIL")
                    continue
                b = bench.Buffers.create(x0, w, r0, v.needs_scratch)
                fn = lambda v=v, b=b: b.call(v, eps)
                for cm in cache_modes:
                    if cm == "warm":
                        s, inner = bench.time_warm(fn, b.reset, residual, True, reps, target_ms, max_inner)
                    else:
                        s, inner = bench.time_cold(fn, b.reset, residual, True, cold_iters, flush)
                    st = bench._stats(s)
                    rows.append(dict(variant=v.name, impl=v.impl, gpu=env["gpu"], **meta, cache_mode=cm,
                                     timing_method="cuda_events+cuda_graph", inner_iters=inner, **st,
                                     eff_bandwidth_GBps=bench.ideal_bytes(T, H, elem, residual) / (st["median_us"] * 1e3),
                                     speedup_vs_v0="", check_passed=1, torch_version=env["torch_version"],
                                     vllm_version=env["vllm_version"], triton_version=env["triton_version"],
                                     timestamp=env["timestamp"]))
                    line.append(f"{v.name}/{cm}={st['median_us']:.2f}")
                del b
            print("  ".join(line), flush=True)
            del outs, x0, w, r0, ref_y, ref_res
            torch.cuda.empty_cache()
    base = {(r["num_tokens"], r["hidden_size"], r["cache_mode"]): r["median_us"] for r in rows if r["variant"] == "V0"}
    for r in rows:
        b0 = base.get((r["num_tokens"], r["hidden_size"], r["cache_mode"]))
        r["speedup_vs_v0"] = b0 / r["median_us"] if b0 else ""
    return rows, checks, env


def write_csvs(out_dir, rows, checks):
    import csv
    fmt = lambda x: f"{x:.6g}" if isinstance(x, float) else x
    with open(os.path.join(out_dir, "bench_results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, bench.CSV_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({c: fmt(r.get(c, "")) for c in bench.CSV_FIELDS})
    with open(os.path.join(out_dir, "correctness.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, bench.CHECK_FIELDS)
        w.writeheader()
        for r in checks:
            w.writerow({c: fmt(r.get(c, "")) for c in bench.CHECK_FIELDS})
