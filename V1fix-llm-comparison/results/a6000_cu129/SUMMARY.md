# WS7 / FP8 results: NVIDIA RTX A6000 (a6000)

## Setup (every number below)

- Hardware: NVIDIA RTX A6000, sm_86, 84 SMs, L2 6 MiB, host `ins091`, driver 575.57.08
- Software: torch 2.11.0+cu129 (CUDA 12.9), vLLM 0.23.0, Triton 3.6.0, Python 3.11.5; standalone module: {"nvcc_flags": ["-O3", "-std=c++17", "-gencode=arch=compute_86,code=sm_86", "-gencode=arch=compute_89,code=sm_89", "--expt-relaxed-constexpr"], "cxx_flags": ["-O3", "-std=c++17"], "source_sha256": "ccd31d56ec465579d60874b926f7a10ebe1a2f7c50fb2d44e067aed71bdd2282", "compiled_with": "nvcc 12.9.86, CUDART_VERSION 12090"}
- dtype bf16, residual on, eps 1e-06, seed 1234; tokens [8, 64, 256, 1024, 2048, 4096, 8192, 16384]; hidden [2048, 4096]
- Warm-up / repetitions: per variant+shape: an estimate run (5 un-timed + 20 timed eager calls) sizes the graph (target 2.0 ms of GPU time, <= 500 calls), 3 eager warm-up calls before capture, 1 un-timed graph replay (warm-up), then 100 timed replays; latency = replay time / calls per graph; inputs restored (untimed) before each replay
- Cold: 100 individually timed replays of a 1-call graph (after 3 eager warm-up calls and 1 un-timed replay); before each replay the inputs are restored and an L2-flush buffer of 256 MiB (>= 8 x L2) is written, both untimed
- Clock: SM clock not locked (driver default); 210 MHz at start; gpu_log.csv in this folder has the SM clock and power every 0.5 s. The fused/unfused ratio depends on the clock: compare only runs with the same clock setting
- Run date: 2026-12-14T01:42:36

## Task A (issue #30): does fixing the profiled causes remove the V1 slowdown?

**Finding:** On NVIDIA RTX A6000, the fix reduces but does not remove the slowdown: worst case 1.64x (unchanged) -> 1.23x (both fixes, H=4096, T=16384), still above the 1.10x tie zone.

single fixes, worst warm ratio vs V0: 256-thread blocks 1.00x (H=4096, T=8192), 16-byte loads 1.63x (H=2048, T=256), both 1.23x (H=4096, T=16384); unchanged 1.64x (H=2048, T=256)

Fidelity check of the standalone copy: copy ÷ installed-vLLM V1 (warm): 1.00-1.08x over 16 shapes. Within +-10% everywhere: the copy takes as long as the installed kernel (sanity check only, never a baseline). Output identical to the installed kernel (codes and scales) at 16/16 shapes

Chart: `plots/taskA_original_vs_fixed_vs_V0.png`


**hidden 2048, warm L2: time ÷ V0**

| tokens | V1 copy unchanged | 256 threads | 16 B loads | both | V3 Triton r1w8 | V0 µs |
|---|---|---|---|---|---|---|
| 8 | 0.75 | 0.74 | 0.75 | 0.66 | 0.54 | 3.7 |
| 64 | 0.81 | 0.79 | 0.81 | 0.74 | 0.64 | 4.0 |
| 256 | 1.64 | 0.84 | 1.63 | 0.78 | 0.73 | 5.4 |
| 1024 | 1.05 | 0.79 | 1.07 | 0.74 | 0.75 | 30.4 |
| 2048 | 0.91 | 0.75 | 0.89 | 0.74 | 0.65 | 68.6 |
| 4096 | 0.87 | 0.83 | 0.85 | 0.79 | 0.63 | 138.4 |
| 8192 | 0.86 | 0.85 | 0.85 | 0.84 | 0.64 | 274.6 |
| 16384 | 0.88 | 0.87 | 0.86 | 0.85 | 0.63 | 546.4 |

**hidden 4096, warm L2: time ÷ V0**

| tokens | V1 copy unchanged | 256 threads | 16 B loads | both | V3 Triton r1w8 | V0 µs |
|---|---|---|---|---|---|---|
| 8 | 0.88 | 0.80 | 0.86 | 0.83 | 0.74 | 3.9 |
| 64 | 0.87 | 0.79 | 0.85 | 0.81 | 0.74 | 4.6 |
| 256 | 1.51 | 0.88 | 1.43 | 0.87 | 0.81 | 7.6 |
| 1024 | 0.68 | 0.93 | 0.66 | 1.06 | 0.66 | 69.2 |
| 2048 | 0.64 | 0.95 | 0.63 | 1.14 | 0.63 | 141.1 |
| 4096 | 0.63 | 0.96 | 0.62 | 1.19 | 0.62 | 281.5 |
| 8192 | 0.62 | 1.00 | 0.61 | 1.23 | 0.62 | 561.7 |
| 16384 | 0.62 | 0.96 | 0.61 | 1.23 | 0.62 | 1126.4 |

**hidden 2048, cold L2: time ÷ V0**

| tokens | V1 copy unchanged | 256 threads | 16 B loads | both | V3 Triton r1w8 | V0 µs |
|---|---|---|---|---|---|---|
| 8 | 0.80 | 0.86 | 0.86 | 0.86 | 0.57 | 7.2 |
| 64 | 0.76 | 0.75 | 0.88 | 0.75 | 0.75 | 8.2 |
| 256 | 1.08 | 0.83 | 1.08 | 0.83 | 0.83 | 12.3 |
| 1024 | 1.03 | 0.82 | 1.03 | 0.79 | 0.76 | 33.8 |
| 2048 | 0.91 | 0.76 | 0.89 | 0.74 | 0.66 | 71.7 |
| 4096 | 0.86 | 0.83 | 0.85 | 0.80 | 0.64 | 141.3 |
| 8192 | 0.86 | 0.85 | 0.85 | 0.84 | 0.64 | 277.5 |
| 16384 | 0.87 | 0.87 | 0.86 | 0.85 | 0.64 | 547.8 |

**hidden 4096, cold L2: time ÷ V0**

| tokens | V1 copy unchanged | 256 threads | 16 B loads | both | V3 Triton r1w8 | V0 µs |
|---|---|---|---|---|---|---|
| 8 | 0.86 | 0.86 | 0.86 | 0.86 | 0.86 | 7.2 |
| 64 | 0.89 | 0.89 | 0.89 | 0.89 | 0.78 | 9.2 |
| 256 | 0.94 | 0.83 | 0.94 | 0.83 | 0.83 | 18.4 |
| 1024 | 0.69 | 0.94 | 0.67 | 1.07 | 0.67 | 71.7 |
| 2048 | 0.64 | 0.95 | 0.64 | 1.14 | 0.64 | 143.4 |
| 4096 | 0.62 | 0.96 | 0.62 | 1.19 | 0.63 | 283.6 |
| 8192 | 0.61 | 0.99 | 0.61 | 1.23 | 0.62 | 563.2 |
| 16384 | 0.61 | 0.96 | 0.61 | 1.22 | 0.62 | 1128.5 |

## Task B (issue #31)

FP8 not run on this GPU (sm_86 has no FP8) or fp8/ folder missing.


## Correctness

- int8: 272/272 comparisons passed (vs FP32 reference, vs unfused V0, fixed vs unchanged copy, unchanged copy vs installed kernel; shared tolerances, FP8 'LSB' = e4m3 spacing)
