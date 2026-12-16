#!/usr/bin/env python3
import argparse
import csv
import json
import os
import statistics
import sys
import time

from common import V3_FIXED, bench
from bench_author_kernel import make_author

import torch  # noqa: E402


def nvml_handle():
    try:
        import pynvml
    except ImportError:
        sys.exit("pip install nvidia-ml-py (pynvml) - it ships with vLLM, so the midpoint env normally has it")
    pynvml.nvmlInit()
    h = pynvml.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
    try:
        pynvml.nvmlDeviceGetTotalEnergyConsumption(h)
    except pynvml.NVMLError as e:
        sys.exit(f"this GPU/driver does not expose the NVML energy counter: {e}")
    return pynvml, h


def energy_window(pynvml, h, run, seconds):
    torch.cuda.synchronize()
    e0, t0, n = pynvml.nvmlDeviceGetTotalEnergyConsumption(h), time.perf_counter(), 0
    while True:
        run()
        n += 1
        if n % 8 == 0:
            torch.cuda.synchronize()
            if time.perf_counter() - t0 >= seconds:
                break
    torch.cuda.synchronize()
    return (pynvml.nvmlDeviceGetTotalEnergyConsumption(h) - e0) / 1e3, time.perf_counter() - t0, n


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens", type=int, nargs="+", default=[1, 64, 256, 4096, 16384],
                    help="decode-size, slow zone, model prefill, past L2")
    ap.add_argument("--hidden", type=int, nargs="+", default=[2048])
    ap.add_argument("--seconds", type=float, default=5.0, help="measuring window per repeat")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--calls-per-graph", type=int, default=200)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    if a.quick:
        a.tokens, a.seconds, a.repeats = [256, 4096], 2.0, 2
    a.out_dir = a.out_dir or ("results/energy_quick" if a.quick else "results/energy")
    os.makedirs(a.out_dir, exist_ok=True)
    pynvml, h = nvml_handle()
    env = bench.env_info()
    eps = bench.DEFAULT_EPS

    variants = [v for v in [bench.make_v0(), bench.make_v1(), bench.make_v2(None), make_author(True),
                            *bench.make_v3([V3_FIXED])] if v.available]
    print("variants:", [v.name for v in variants])

    torch.cuda.synchronize()
    idle = []
    for _ in range(a.repeats):
        e0, t0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h), time.perf_counter()
        time.sleep(a.seconds)
        idle.append((pynvml.nvmlDeviceGetTotalEnergyConsumption(h) - e0) / 1e3 / (time.perf_counter() - t0))
    p_idle = statistics.median(idle)
    print(f"idle power {p_idle:.1f} W")

    rows = []
    for H in a.hidden:
        for T in a.tokens:
            x0, w, r0 = bench.make_inputs(T, H, "bf16", True, bench.DEFAULT_SEED)
            for v in variants:
                b = bench.Buffers.create(x0, w, r0, v.needs_scratch)
                b.reset()
                for _ in range(3):
                    b.call(v, eps)
                torch.cuda.synchronize()
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    for _ in range(a.calls_per_graph):
                        b.call(v, eps)
                g.replay()
                torch.cuda.synchronize()
                per = []
                for _ in range(a.repeats):
                    J, s, n = energy_window(pynvml, h, g.replay, a.seconds)
                    calls = n * a.calls_per_graph
                    per.append(dict(J=J, s=s, calls=calls))
                med = sorted(per, key=lambda d: d["J"] / d["calls"])[len(per) // 2]
                us = med["s"] / med["calls"] * 1e6
                gross_uJ = med["J"] / med["calls"] * 1e6
                net_uJ = (med["J"] - p_idle * med["s"]) / med["calls"] * 1e6
                rows.append(dict(variant=v.name, hidden_size=H, num_tokens=T, us_per_call=us,
                                 power_W=med["J"] / med["s"], energy_uJ_per_call=gross_uJ,
                                 energy_above_idle_uJ_per_call=net_uJ, idle_W=p_idle, calls=med["calls"],
                                 window_s=med["s"], gpu=env["gpu"]))
                print(f"H={H} T={T:6d} {v.name:8s} {us:9.2f} us/call  {med['J'] / med['s']:5.1f} W  "
                      f"{gross_uJ:9.2f} uJ/call ({net_uJ:9.2f} above idle)", flush=True)
                del g, b
                torch.cuda.empty_cache()

    cols = list(rows[0].keys())
    with open(os.path.join(a.out_dir, "energy.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, cols)
        wr.writeheader()
        wr.writerows(rows)
    json.dump(dict(env=env, args=vars(a), idle_W=p_idle), open(os.path.join(a.out_dir, "env.json"), "w"), indent=2)

    md = ["# Energy per call (L4, NVML energy counter)\n",
          f"Idle power {p_idle:.1f} W. Median of {a.repeats} windows of >= {a.seconds:.0f} s; BF16, residual on, warm "
          "(back-to-back calls). 'Above idle' subtracts idle power x time. Ratios use energy above idle.\n",
          "| H | T | variant | us/call | W | uJ/call | uJ above idle | vs V0 |", "|---|---|---|---|---|---|---|---|"]
    for H in a.hidden:
        for T in a.tokens:
            sel = [r for r in rows if r["hidden_size"] == H and r["num_tokens"] == T]
            v0 = next((r for r in sel if r["variant"] == "V0"), None)
            for r in sel:
                ratio = r["energy_above_idle_uJ_per_call"] / v0["energy_above_idle_uJ_per_call"] if v0 else None
                md.append(f"| {H} | {T} | {r['variant']} | {r['us_per_call']:.2f} | {r['power_W']:.1f} | "
                          f"{r['energy_uJ_per_call']:.2f} | {r['energy_above_idle_uJ_per_call']:.2f} | "
                          f"{f'{ratio:.2f}' if ratio else '–'} |")
    md.append("\nNVML energy is for the whole board and updates every few ms, so very short kernels are measured as "
              "many calls in a long window. At T=1 the per-call energy is tiny and close to the counter's noise.")
    open(os.path.join(a.out_dir, "summary.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
