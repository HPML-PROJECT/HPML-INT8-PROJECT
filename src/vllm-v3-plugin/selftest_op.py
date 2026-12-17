#!/usr/bin/env python3
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "triton-v3"))

import torch  # noqa: E402

import bench_rmsnorm_int8 as bench  # noqa: E402
from hpml_v3_plugin import ops  # noqa: E402

EPS = bench.DEFAULT_EPS
ok_all = True


def report(name, ok, extra=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name} {extra}")


def run_v3(x, r, w):
    q, s, ro = ops.v3_norm_quant(x, r, w, EPS)
    torch.cuda.synchronize()
    return q, s, ro


def main():
    ops.register_ops(rows=1, num_warps=8, persistent=False)
    ver, err = bench._load_vllm()
    print(f"GPU {torch.cuda.get_device_name()}, torch {torch.__version__}, vLLM {ver or err}")
    v0 = bench.make_v0()
    tol = bench.Tol()

    print("A. correctness (vs FP32 reference and vs vLLM's unfused path V0)")
    for H in (2048, 4096):
        for T in (1, 8, 64, 512, 4096, 8192):
            for res in (True, False):
                meta = dict(dtype="bf16", num_tokens=T, hidden_size=H, residual=int(res))
                x0, w, r0 = bench.make_inputs(T, H, "bf16", res, bench.DEFAULT_SEED)
                ref_y, ref_res = bench.reference(x0, w, EPS, r0)
                q, s, ro = run_v3(x0.clone(), None if r0 is None else r0.clone(), w)
                mine = (q, s, ro)
                c1 = bench.compare("V3op", "ref_fp32", mine, None, ref_y, ref_res, meta, tol)
                theirs = bench.run_once(v0, x0, w, r0, EPS) if v0.available else None
                c2 = bench.compare("V3op", "V0", mine, theirs, None, None, meta, tol) if theirs else {"passed": True}
                report(f"H={H} T={T:5d} residual={int(res)}", c1["passed"] and c2["passed"],
                       f"(max err {c1['dequant_max_err_lsb']:.2f} LSB; vs V0 mismatch "
                       f"{c2.get('q_mismatch_frac', 0):.3%}, max {c2.get('q_max_abs_diff', 0)} steps)")

    print("B. torch.compile(fullgraph=True), token dimension dynamic")
    H = 2048

    def f(x, r, w):
        q, s, ro = ops.v3_norm_quant(x, r, w, EPS)
        return q, s, ro

    cf = torch.compile(f, fullgraph=True, dynamic=None)
    for T in (8, 64, 512):
        x0, w, r0 = bench.make_inputs(T, H, "bf16", True, bench.DEFAULT_SEED)
        for t in (x0, r0):
            torch._dynamo.maybe_mark_dynamic(t, 0)
        qc, sc, rc = cf(x0.clone(), r0.clone(), w)
        qe, se, re_ = run_v3(x0.clone(), r0.clone(), w)
        report(f"compiled == eager at T={T}", torch.equal(qc, qe) and torch.equal(sc, se) and torch.equal(rc, re_))

    print("C. CUDA-graph capture + replay of the compiled op")
    T = 64
    x0, w, r0 = bench.make_inputs(T, H, "bf16", True, bench.DEFAULT_SEED)
    xs, rs = x0.clone(), r0.clone()
    cf(xs, rs, w)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = cf(xs, rs, w)
    xs.copy_(x0)
    rs.copy_(r0)
    g.replay()
    torch.cuda.synchronize()
    qe, se, re_ = run_v3(x0.clone(), r0.clone(), w)
    report("graph replay == eager", torch.equal(out[0], qe) and torch.equal(out[1], se) and torch.equal(out[2], re_))

    print("\nRESULT:", "ALL PASSED" if ok_all else "SOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
