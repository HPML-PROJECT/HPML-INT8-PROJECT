# WS7 / FP8 results: NVIDIA L40S (l40s)

## Setup (every number below)

- Hardware: NVIDIA L40S, sm_89, 142 SMs, L2 96 MiB, host `ins057`, driver 550.54.14
- Software: torch 2.11.0+cu129 (CUDA 12.9), vLLM 0.23.0, Triton 3.6.0, Python 3.11.5; standalone module: {"nvcc_flags": ["-O3", "-std=c++17", "-gencode=arch=compute_86,code=sm_86", "-gencode=arch=compute_89,code=sm_89", "--expt-relaxed-constexpr"], "cxx_flags": ["-O3", "-std=c++17"], "source_sha256": "ccd31d56ec465579d60874b926f7a10ebe1a2f7c50fb2d44e067aed71bdd2282", "compiled_with": "nvcc 12.3.107, CUDART_VERSION 12090"}
- dtype bf16, residual on, eps 1e-06, seed 1234; tokens [8, 64, 256, 1024, 2048, 4096, 8192, 16384]; hidden [2048, 4096]
- Warm-up / repetitions: per variant+shape: an estimate run (5 un-timed + 20 timed eager calls) sizes the graph (target 2.0 ms of GPU time, <= 500 calls), 3 eager warm-up calls before capture, 1 un-timed graph replay (warm-up), then 100 timed replays; latency = replay time / calls per graph; inputs restored (untimed) before each replay
- Cold: 100 individually timed replays of a 1-call graph (after 3 eager warm-up calls and 1 un-timed replay); before each replay the inputs are restored and an L2-flush buffer of 768 MiB (>= 8 x L2) is written, both untimed
- Clock: SM clock not locked (driver default); 330 MHz at start; gpu_log.csv in this folder has the SM clock and power every 0.5 s. The fused/unfused ratio depends on the clock: compare only runs with the same clock setting
- Run date: 2026-12-14T12:54:07

## Task A (issue #30): does fixing the profiled causes remove the V1 slowdown?

**Finding:** On NVIDIA L40S, the fix removes the slowdown: the unchanged copy is up to 2.18x V0's time (H=2048, T=4096), while with both fixes the worst case is 0.95x (H=4096, T=2048), within the +-10% tie zone.

single fixes, worst warm ratio vs V0: 256-thread blocks 0.94x (H=2048, T=4096), 16-byte loads 2.15x (H=2048, T=4096), both 0.95x (H=4096, T=2048); unchanged 2.18x (H=2048, T=4096)

Fidelity check of the standalone copy: copy ÷ installed-vLLM V1 (warm): 0.99-1.09x over 16 shapes. Within +-10% everywhere: the copy takes as long as the installed kernel (sanity check only, never a baseline). Output identical to the installed kernel (codes and scales) at 16/16 shapes

Chart: `plots/taskA_original_vs_fixed_vs_V0.png`


**hidden 2048, warm L2: time ÷ V0**

| tokens | V1 copy unchanged | 256 threads | 16 B loads | both | V3 Triton r1w8 | V0 µs |
|---|---|---|---|---|---|---|
| 8 | 0.77 | 0.78 | 0.76 | 0.68 | 0.56 | 3.0 |
| 64 | 0.76 | 0.76 | 0.75 | 0.69 | 0.58 | 3.3 |
| 256 | 1.10 | 0.77 | 1.09 | 0.71 | 0.70 | 4.1 |
| 1024 | 1.73 | 0.84 | 1.70 | 0.79 | 0.65 | 7.9 |
| 2048 | 2.00 | 0.87 | 1.98 | 0.81 | 0.64 | 12.5 |
| 4096 | 2.18 | 0.94 | 2.15 | 0.88 | 0.63 | 21.9 |
| 8192 | 1.27 | 0.70 | 1.26 | 0.66 | 0.38 | 75.0 |
| 16384 | 0.67 | 0.68 | 0.67 | 0.68 | 0.69 | 515.3 |

**hidden 4096, warm L2: time ÷ V0**

| tokens | V1 copy unchanged | 256 threads | 16 B loads | both | V3 Triton r1w8 | V0 µs |
|---|---|---|---|---|---|---|
| 8 | 0.85 | 0.77 | 0.81 | 0.80 | 0.70 | 3.3 |
| 64 | 0.83 | 0.76 | 0.80 | 0.80 | 0.71 | 3.6 |
| 256 | 1.10 | 0.85 | 1.03 | 0.84 | 0.75 | 5.0 |
| 1024 | 1.39 | 0.85 | 1.29 | 0.82 | 0.75 | 13.0 |
| 2048 | 1.53 | 0.94 | 1.41 | 0.95 | 0.74 | 21.8 |
| 4096 | 0.88 | 0.65 | 0.80 | 0.66 | 0.43 | 76.9 |
| 8192 | 0.69 | 0.69 | 0.69 | 0.68 | 0.69 | 509.4 |
| 16384 | 0.64 | 0.64 | 0.63 | 0.64 | 0.64 | 1101.8 |

**hidden 2048, cold L2: time ÷ V0**

| tokens | V1 copy unchanged | 256 threads | 16 B loads | both | V3 Triton r1w8 | V0 µs |
|---|---|---|---|---|---|---|
| 8 | 0.83 | 0.83 | 0.83 | 0.83 | 0.83 | 6.1 |
| 64 | 0.86 | 0.86 | 0.86 | 0.86 | 0.86 | 7.2 |
| 256 | 1.01 | 0.91 | 1.01 | 0.83 | 0.82 | 11.3 |
| 1024 | 1.00 | 0.93 | 0.93 | 0.93 | 0.93 | 29.7 |
| 2048 | 0.93 | 0.86 | 0.89 | 0.82 | 0.89 | 58.4 |
| 4096 | 0.84 | 0.82 | 0.84 | 0.82 | 0.83 | 117.8 |
| 8192 | 0.80 | 0.81 | 0.79 | 0.81 | 0.82 | 231.4 |
| 16384 | 0.67 | 0.68 | 0.67 | 0.68 | 0.70 | 534.5 |

**hidden 4096, cold L2: time ÷ V0**

| tokens | V1 copy unchanged | 256 threads | 16 B loads | both | V3 Triton r1w8 | V0 µs |
|---|---|---|---|---|---|---|
| 8 | 1.00 | 1.00 | 1.00 | 1.00 | 0.83 | 6.1 |
| 64 | 0.89 | 0.89 | 0.89 | 0.89 | 0.89 | 9.2 |
| 256 | 1.00 | 0.88 | 1.00 | 0.88 | 0.82 | 17.4 |
| 1024 | 0.95 | 0.88 | 0.84 | 0.91 | 0.84 | 58.4 |
| 2048 | 0.86 | 0.82 | 0.86 | 0.82 | 0.81 | 117.8 |
| 4096 | 0.80 | 0.79 | 0.80 | 0.78 | 0.79 | 234.5 |
| 8192 | 0.70 | 0.69 | 0.70 | 0.69 | 0.70 | 523.3 |
| 16384 | 0.64 | 0.63 | 0.64 | 0.62 | 0.64 | 1136.6 |

## Task B (issue #31): is the slowdown specific to INT8 output?

**Finding:** On NVIDIA L40S, FP8 has the same slowdown as INT8: the fused FP8 copy is up to 2.05x its unfused pair (H=2048, T=4096) vs 2.18x for the INT8 V1 copy (H=2048, T=4096); with both WS7 fixes applied to FP8 the worst case is 1.00x (H=2048, T=4096).

Fidelity check (FP8): copy ÷ installed-vLLM V1 (warm): 0.98-1.05x over 16 shapes. Within +-10% everywhere: the copy takes as long as the installed kernel (sanity check only, never a baseline). Output identical to the installed kernel (codes and scales) at 16/16 shapes

Chart: `plots/taskB_fp8_vs_v1_vs_v3.png` (each fused kernel is divided by ITS OWN unfused vLLM pair: FP8 by V0_fp8, INT8 by V0)


**hidden 2048, warm L2: time ÷ V0_fp8**

| tokens | fused FP8 copy unchanged | 256 threads | 16 B loads | both | V0_fp8 µs |
|---|---|---|---|---|---|
| 8 | 0.68 | 0.74 | 0.71 | 0.66 | 3.6 |
| 64 | 0.67 | 0.73 | 0.70 | 0.67 | 3.9 |
| 256 | 1.03 | 0.79 | 1.08 | 0.73 | 4.5 |
| 1024 | 1.63 | 0.86 | 1.75 | 0.81 | 9.0 |
| 2048 | 1.92 | 0.98 | 2.07 | 0.94 | 14.0 |
| 4096 | 2.05 | 1.05 | 2.20 | 1.00 | 25.3 |
| 8192 | 1.36 | 0.84 | 1.46 | 0.80 | 75.9 |
| 16384 | 0.66 | 0.69 | 0.65 | 0.69 | 510.2 |

**hidden 4096, warm L2: time ÷ V0_fp8**

| tokens | fused FP8 copy unchanged | 256 threads | 16 B loads | both | V0_fp8 µs |
|---|---|---|---|---|---|
| 8 | 0.79 | 0.85 | 0.77 | 0.87 | 3.9 |
| 64 | 0.79 | 0.85 | 0.78 | 0.87 | 4.2 |
| 256 | 1.07 | 0.85 | 1.04 | 0.84 | 5.6 |
| 1024 | 1.40 | 0.95 | 1.35 | 0.89 | 14.6 |
| 2048 | 1.42 | 0.96 | 1.36 | 0.93 | 26.6 |
| 4096 | 1.00 | 0.83 | 0.95 | 0.79 | 77.5 |
| 8192 | 0.69 | 0.68 | 0.69 | 0.68 | 511.5 |
| 16384 | 0.64 | 0.64 | 0.64 | 0.64 | 1098.2 |

**hidden 2048, cold L2: time ÷ V0_fp8**

| tokens | fused FP8 copy unchanged | 256 threads | 16 B loads | both | V0_fp8 µs |
|---|---|---|---|---|---|
| 8 | 0.71 | 0.86 | 0.80 | 0.73 | 7.2 |
| 64 | 0.77 | 0.88 | 0.88 | 0.88 | 8.2 |
| 256 | 1.11 | 0.91 | 1.09 | 0.91 | 11.3 |
| 1024 | 0.93 | 1.00 | 0.97 | 0.93 | 30.7 |
| 2048 | 0.89 | 0.96 | 0.89 | 0.96 | 60.9 |
| 4096 | 0.85 | 0.82 | 0.86 | 0.82 | 117.8 |
| 8192 | 0.79 | 0.79 | 0.80 | 0.80 | 232.4 |
| 16384 | 0.66 | 0.69 | 0.66 | 0.69 | 531.5 |

**hidden 4096, cold L2: time ÷ V0_fp8**

| tokens | fused FP8 copy unchanged | 256 threads | 16 B loads | both | V0_fp8 µs |
|---|---|---|---|---|---|
| 8 | 0.86 | 0.86 | 0.86 | 1.00 | 7.2 |
| 64 | 0.89 | 0.91 | 0.89 | 1.00 | 9.2 |
| 256 | 1.00 | 0.88 | 1.00 | 0.88 | 17.4 |
| 1024 | 0.82 | 0.85 | 0.80 | 0.85 | 61.4 |
| 2048 | 0.79 | 0.84 | 0.80 | 0.83 | 117.8 |
| 4096 | 0.81 | 0.81 | 0.81 | 0.79 | 232.4 |
| 8192 | 0.70 | 0.69 | 0.70 | 0.68 | 528.4 |
| 16384 | 0.64 | 0.63 | 0.64 | 0.63 | 1137.7 |

## Correctness

- int8: 272/272 comparisons passed (vs FP32 reference, vs unfused V0, fixed vs unchanged copy, unchanged copy vs installed kernel; shared tolerances, FP8 'LSB' = e4m3 spacing)
- fp8: 240/240 comparisons passed (vs FP32 reference, vs unfused V0, fixed vs unchanged copy, unchanged copy vs installed kernel; shared tolerances, FP8 'LSB' = e4m3 spacing)
