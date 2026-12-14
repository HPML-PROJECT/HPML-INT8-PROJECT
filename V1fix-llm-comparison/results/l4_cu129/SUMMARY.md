# WS7 / FP8 results: NVIDIA L4 (l4)

## Setup (every number below)

- Hardware: NVIDIA L4, sm_89, 58 SMs, L2 48 MiB, host `instance-l4-hpml`, driver 620.70.10
- Software: torch 2.11.0+cu129 (CUDA 12.9), vLLM 0.23.0, Triton 3.6.0, Python 3.13.5; standalone module: {"nvcc_flags": ["-O3", "-std=c++17", "-gencode=arch=compute_86,code=sm_86", "-gencode=arch=compute_89,code=sm_89", "--expt-relaxed-constexpr"], "cxx_flags": ["-O3", "-std=c++17"], "source_sha256": "ccd31d56ec465579d60874b926f7a10ebe1a2f7c50fb2d44e067aed71bdd2282", "compiled_with": "nvcc 12.9.86, CUDART_VERSION 12090"}
- dtype bf16, residual on, eps 1e-06, seed 1234; tokens [8, 64, 256, 1024, 2048, 4096, 8192, 16384]; hidden [2048, 4096]
- Warm-up / repetitions: per variant+shape: an estimate run (5 un-timed + 20 timed eager calls) sizes the graph (target 2.0 ms of GPU time, <= 500 calls), 3 eager warm-up calls before capture, 1 un-timed graph replay (warm-up), then 100 timed replays; latency = replay time / calls per graph; inputs restored (untimed) before each replay
- Cold: 100 individually timed replays of a 1-call graph (after 3 eager warm-up calls and 1 un-timed replay); before each replay the inputs are restored and an L2-flush buffer of 384 MiB (>= 8 x L2) is written, both untimed
- Clock: SM clock locked at 1200 MHz; 1200 MHz at start; gpu_log.csv in this folder has the SM clock and power every 0.5 s. The fused/unfused ratio depends on the clock: compare only runs with the same clock setting
- Run date: 2026-12-14T06:53:01

## Task A (issue #30): does fixing the profiled causes remove the V1 slowdown?

**Finding:** On NVIDIA L4, the fix removes the slowdown: the unchanged copy is up to 3.02x V0's time (H=2048, T=2048), while with both fixes the worst case is 1.03x (H=4096, T=1024), within the +-10% tie zone.

single fixes, worst warm ratio vs V0: 256-thread blocks 1.05x (H=2048, T=2048), 16-byte loads 3.00x (H=2048, T=2048), both 1.03x (H=4096, T=1024); unchanged 3.02x (H=2048, T=2048)

Fidelity check of the standalone copy: copy ÷ installed-vLLM V1 (warm): 0.98-1.07x over 16 shapes. Within +-10% everywhere: the copy takes as long as the installed kernel (sanity check only, never a baseline). Output identical to the installed kernel (codes and scales) at 16/16 shapes

Chart: `plots/taskA_original_vs_fixed_vs_V0.png`


**hidden 2048, warm L2: time ÷ V0**

| tokens | V1 copy unchanged | 256 threads | 16 B loads | both | V3 Triton r1w8 | V0 µs |
|---|---|---|---|---|---|---|
| 8 | 0.81 | 0.81 | 0.81 | 0.70 | 0.57 | 5.4 |
| 64 | 1.04 | 0.69 | 1.03 | 0.63 | 0.54 | 7.4 |
| 256 | 2.08 | 0.95 | 2.06 | 0.90 | 0.69 | 8.5 |
| 1024 | 2.73 | 1.02 | 2.71 | 0.94 | 0.63 | 22.2 |
| 2048 | 3.02 | 1.05 | 3.00 | 0.96 | 0.61 | 39.3 |
| 4096 | 2.15 | 0.88 | 2.14 | 0.85 | 0.58 | 109.3 |
| 8192 | 0.76 | 0.68 | 0.75 | 0.68 | 0.69 | 724.7 |
| 16384 | 0.70 | 0.62 | 0.69 | 0.62 | 0.63 | 1546.2 |

**hidden 4096, warm L2: time ÷ V0**

| tokens | V1 copy unchanged | 256 threads | 16 B loads | both | V3 Triton r1w8 | V0 µs |
|---|---|---|---|---|---|---|
| 8 | 0.89 | 0.80 | 0.86 | 0.83 | 0.73 | 6.1 |
| 64 | 1.12 | 0.74 | 1.07 | 0.72 | 0.68 | 8.7 |
| 256 | 1.79 | 0.92 | 1.70 | 0.94 | 0.82 | 13.0 |
| 1024 | 2.12 | 1.03 | 1.99 | 1.03 | 0.71 | 37.8 |
| 2048 | 1.43 | 0.90 | 1.35 | 0.90 | 0.57 | 110.9 |
| 4096 | 0.68 | 0.69 | 0.68 | 0.68 | 0.69 | 716.8 |
| 8192 | 0.65 | 0.64 | 0.65 | 0.63 | 0.64 | 1531.4 |
| 16384 | 0.65 | 0.63 | 0.65 | 0.63 | 0.64 | 3076.1 |

**hidden 2048, cold L2: time ÷ V0**

| tokens | V1 copy unchanged | 256 threads | 16 B loads | both | V3 Triton r1w8 | V0 µs |
|---|---|---|---|---|---|---|
| 8 | 0.90 | 0.90 | 0.90 | 0.80 | 0.70 | 10.2 |
| 64 | 0.93 | 0.73 | 0.93 | 0.73 | 0.67 | 15.4 |
| 256 | 1.22 | 0.91 | 1.22 | 0.87 | 0.83 | 23.6 |
| 1024 | 1.07 | 0.98 | 1.05 | 0.88 | 0.80 | 86.0 |
| 2048 | 1.01 | 0.81 | 1.00 | 0.83 | 0.83 | 166.9 |
| 4096 | 0.92 | 0.80 | 0.91 | 0.80 | 0.81 | 327.7 |
| 8192 | 0.76 | 0.68 | 0.75 | 0.68 | 0.68 | 755.7 |
| 16384 | 0.69 | 0.63 | 0.68 | 0.63 | 0.64 | 1597.4 |

**hidden 4096, cold L2: time ÷ V0**

| tokens | V1 copy unchanged | 256 threads | 16 B loads | both | V3 Triton r1w8 | V0 µs |
|---|---|---|---|---|---|---|
| 8 | 0.91 | 0.91 | 0.91 | 0.91 | 0.91 | 11.3 |
| 64 | 1.00 | 0.79 | 1.00 | 0.79 | 0.79 | 19.5 |
| 256 | 0.98 | 0.88 | 0.99 | 0.83 | 0.83 | 43.0 |
| 1024 | 0.79 | 0.83 | 0.78 | 0.82 | 0.78 | 169.0 |
| 2048 | 0.81 | 0.80 | 0.79 | 0.79 | 0.80 | 329.7 |
| 4096 | 0.69 | 0.68 | 0.69 | 0.68 | 0.69 | 747.5 |
| 8192 | 0.64 | 0.64 | 0.64 | 0.64 | 0.65 | 1576.5 |
| 16384 | 0.64 | 0.64 | 0.64 | 0.64 | 0.65 | 3140.6 |

## Task B (issue #31): is the slowdown specific to INT8 output?

**Finding:** On NVIDIA L4, FP8 has the same slowdown as INT8: the fused FP8 copy is up to 2.80x its unfused pair (H=2048, T=2048) vs 3.02x for the INT8 V1 copy (H=2048, T=2048); with both WS7 fixes applied to FP8 the worst case is 1.14x (H=2048, T=2048).

Fidelity check (FP8): copy ÷ installed-vLLM V1 (warm): 0.99-1.03x over 16 shapes. Within +-10% everywhere: the copy takes as long as the installed kernel (sanity check only, never a baseline). Output identical to the installed kernel (codes and scales) at 16/16 shapes

Chart: `plots/taskB_fp8_vs_v1_vs_v3.png` (each fused kernel is divided by ITS OWN unfused vLLM pair: FP8 by V0_fp8, INT8 by V0)


**hidden 2048, warm L2: time ÷ V0_fp8**

| tokens | fused FP8 copy unchanged | 256 threads | 16 B loads | both | V0_fp8 µs |
|---|---|---|---|---|---|
| 8 | 0.70 | 0.76 | 0.74 | 0.67 | 6.7 |
| 64 | 0.92 | 0.67 | 0.98 | 0.63 | 8.9 |
| 256 | 1.90 | 1.03 | 2.03 | 0.97 | 10.1 |
| 1024 | 2.50 | 1.14 | 2.69 | 1.07 | 26.3 |
| 2048 | 2.80 | 1.22 | 3.03 | 1.14 | 46.1 |
| 4096 | 2.13 | 0.96 | 2.31 | 0.92 | 120.7 |
| 8192 | 0.80 | 0.68 | 0.85 | 0.68 | 724.7 |
| 16384 | 0.75 | 0.61 | 0.79 | 0.61 | 1561.1 |

**hidden 4096, warm L2: time ÷ V0_fp8**

| tokens | fused FP8 copy unchanged | 256 threads | 16 B loads | both | V0_fp8 µs |
|---|---|---|---|---|---|
| 8 | 0.83 | 0.88 | 0.82 | 0.89 | 7.3 |
| 64 | 1.12 | 0.87 | 1.09 | 0.82 | 9.9 |
| 256 | 1.75 | 1.13 | 1.69 | 1.09 | 15.1 |
| 1024 | 2.09 | 1.17 | 2.01 | 1.13 | 44.1 |
| 2048 | 1.54 | 1.00 | 1.48 | 0.98 | 119.3 |
| 4096 | 0.64 | 0.69 | 0.65 | 0.69 | 714.1 |
| 8192 | 0.60 | 0.63 | 0.61 | 0.62 | 1547.3 |
| 16384 | 0.60 | 0.63 | 0.61 | 0.62 | 3091.5 |

**hidden 2048, cold L2: time ÷ V0_fp8**

| tokens | fused FP8 copy unchanged | 256 threads | 16 B loads | both | V0_fp8 µs |
|---|---|---|---|---|---|
| 8 | 0.82 | 0.91 | 0.91 | 0.82 | 11.3 |
| 64 | 0.94 | 0.75 | 0.94 | 0.75 | 16.4 |
| 256 | 1.20 | 0.92 | 1.26 | 0.88 | 25.6 |
| 1024 | 1.13 | 0.84 | 1.15 | 0.84 | 87.0 |
| 2048 | 1.01 | 0.81 | 1.04 | 0.81 | 171.0 |
| 4096 | 0.96 | 0.80 | 1.00 | 0.79 | 333.8 |
| 8192 | 0.80 | 0.68 | 0.84 | 0.68 | 761.9 |
| 16384 | 0.75 | 0.64 | 0.79 | 0.64 | 1587.2 |

**hidden 4096, cold L2: time ÷ V0_fp8**

| tokens | fused FP8 copy unchanged | 256 threads | 16 B loads | both | V0_fp8 µs |
|---|---|---|---|---|---|
| 8 | 0.92 | 0.96 | 0.92 | 1.00 | 12.3 |
| 64 | 1.00 | 0.85 | 1.00 | 0.85 | 20.5 |
| 256 | 1.00 | 1.00 | 1.09 | 1.00 | 44.0 |
| 1024 | 0.84 | 0.84 | 0.84 | 0.85 | 169.0 |
| 2048 | 0.80 | 0.81 | 0.80 | 0.80 | 329.7 |
| 4096 | 0.66 | 0.69 | 0.67 | 0.69 | 744.4 |
| 8192 | 0.61 | 0.64 | 0.62 | 0.64 | 1581.1 |
| 16384 | 0.61 | 0.64 | 0.62 | 0.64 | 3143.7 |

## Correctness

- int8: 272/272 comparisons passed (vs FP32 reference, vs unfused V0, fixed vs unchanged copy, unchanged copy vs installed kernel; shared tolerances, FP8 'LSB' = e4m3 spacing)
- fp8: 240/240 comparisons passed (vs FP32 reference, vs unfused V0, fixed vs unchanged copy, unchanged copy vs installed kernel; shared tolerances, FP8 'LSB' = e4m3 spacing)
