# Cross-GPU studies: profiling V0-V3, fixing V1, and fused FP8

Three studies that need more than one GPU, all on the CUDA 12.9 stack (vLLM 0.23.0, torch 2.11.0+cu129, Triton 3.6.0),
the same stack as `triton-v3/results_{l4,a6000,l40s}`.

| Study | Issue | GPUs run | Question |
|---|---|---|---|
| **Profiling V0-V3** | [#28](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/issues/28) | L4, A100 | Why do V2 and V3 avoid V1's slowness? Nsight Compute on all four at H=2048, T = 256, 4,096 and 16,384, warm and cold |
| **V1 fix** | [#30](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/issues/30) | L4, L40S, A6000, A100 | Does fixing exactly the diagnosed causes remove the slowdown? |
| **FP8** | [#31](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/issues/31) | L4, L40S | Is vLLM's fused FP8 kernel slow in the same places as fused INT8? |

## Findings

**Profiling.** On the L4 and the A100, V1 runs 2.5-2.6x as many instructions as V0 and moves 254 bytes per load
instruction. V2 and V3 run 0.82-0.91x V0's instructions and move 512 bytes per load. V1 uses 1024-thread blocks
and its top stall is waiting at barriers. V2 and V3 use 256-thread blocks and mostly wait on memory, as a
memory-bound kernel should. At 4,096 tokens on the L4 (warm L2) this is 356 us for V1 against 93 us for V3.
Tables: [results/l4_ncu/ncu_summary.md](results/l4_ncu/ncu_summary.md),
[results/a100_ncu/ncu_summary.md](results/a100_ncu/ncu_summary.md). Charts:
[L4](results/l4_ncu/ncu_comparison.png), [A100](results/a100_ncu/ncu_comparison.png).

**V1 fix.** We copied vLLM 0.34's fused kernel and changed only the two diagnosed causes: 256 threads per block
instead of 1,024, and 16-byte loads instead of 8-byte. Wherever the unchanged copy is more than 1.10x slower than
V0, the fixed copy is no slower than V0. That holds at every such size on all four GPUs, so the diagnosis explains
the slowdown.

**FP8.** In vLLM the fused FP8 kernel is the same source as V1 with a different output type. On the L4 it is slow
at all 8 sizes where fused INT8 is slow, and on the L40S at 6 of 8. So the slowdown does not depend on the output
format. The A6000 and A100 have no FP8 (sm_86, sm_80), so the FP8 study is skipped there.

All correctness checks passed on every GPU (FP32 reference, BF16 tolerances). Per-GPU tables and charts are in
`results/<gpu>_v1fix_fp8/summary/`.

## How to run

Put this folder at the repo root, next to `triton-v3/` and `gpu profling - bottleneck/`. The scripts import both.
`STEPS` picks what runs: any of `profile`, `v1fix`, `fp8` (default: all three).

**Insomnia** (from this folder). Each `.sbatch` pins the node its GPU came from in the earlier cross-GPU runs
(`ins094` = A6000, `ins059` = L40S). Replace that line if the node is busy. Run a smoke test first: it shows within
minutes whether Nsight Compute can read GPU counters on that node.
```bash
QUICK=1 sbatch slurm/a6000.sbatch     # smoke test (~10 min)
sbatch slurm/a6000.sbatch             # profiling on the A6000 (+ V3 edge cases)
sbatch slurm/l40s.sbatch              # V1 fix and FP8 on the L40S (+ V3 edge cases)
```

**Google Cloud L4.** Locks the clock at 1200 MHz, runs Nsight Compute with sudo, and installs a CUDA 12.9 compiler
if needed. Pass the environment of the earlier cu129 L4 run. Without `VENV=`, the script builds one from
`vllm-evaluation/requirements-l40s-cu129.txt`, and it stops before any GPU work if the versions are wrong.
```bash
VENV=<env used for triton-v3/results_l4> QUICK=1 bash run_l4.sh
VENV=<same> bash run_l4.sh
```

Timing runs first and profiling last, because Nsight Compute resets the clocks when it exits. The script re-locks
the clock before each step and prints the median SM clock per step at the end (`clock_report.py`). On the L4 the
timing rows must read 1200 MHz.

Each run ends with `results_<gpu>_<date>.tar.gz`. The tarballs in this folder are the only copies of the Nsight
Compute reports (`.ncu-rep` files are not committed) and of the quick test runs. They are kept as the original run
bundles, so the folders inside them still carry the names used at the time, which numbered the studies. Their
profiling folders correspond to `results/<gpu>_ncu/`, and their timing folders to `results/<gpu>_v1fix_fp8/`.

To combine GPUs into one table:
```bash
python summarize_tasks.py results/l4_v1fix_fp8 results/l40s_v1fix_fp8 --out results/summary_v1fix_fp8
```

## Output (`results/`)
| Path | What it holds |
|---|---|
| `<gpu>_ncu/` | `ncu_summary.md/.csv` (one row per variant, size and cache mode), `ncu_per_kernel.csv` and the chart `ncu_comparison.png` |
| `<gpu>_v1fix_fp8/` | `bench_results.csv`, `correctness.csv`, `env.json`, and `summary/` with tables and charts |
| `<gpu>_edge_cases.csv` | V3 edge-case checks on that GPU |
| `<gpu>_gpu_log.csv`, `<gpu>_phases.txt` | SM clock, power and throttle reasons every 0.5 s, and when each step started |

## Files
| File | Purpose |
|---|---|
| `v1_standalone/v1_standalone.cu` | vLLM 0.34.0's fused RMSNorm + per-token quant kernel (vectorized path) with two knobs: max threads per block (1024 = vLLM, 256) and elements per access (4 = vLLM's 8 B loads, 8 = 16 B). INT8 or FP8 output |
| `v1_standalone/__init__.py` | Builds it with `torch.utils.cpp_extension` on first import (needs nvcc 12.x and ninja) |
| `bench_v1fix_fp8.py` | V1-fix and FP8 studies: correctness and timing |
| `summarize_tasks.py` | Their tables (time / unfused baseline) and charts against memory footprint, with the L2 size marked |
| `profile_v0_v3.py` | Profiling harness: one variant per process, calls inside the NVTX range `target` |
| `run_ncu_v0_v3.sh`, `parse_ncu_v0_v3.py` | Nsight Compute sweep (same metrics and file names as Part 2) and its tables |
| `plot_ncu.py` | Chart of V0-V3 on the profiler measures, per GPU, from `ncu_summary.csv` (no GPU needed) |
| `run_gpu.sh` | Driver for all of the above; `run_l4.sh` and `slurm/*.sbatch` call it |
| `clock_report.py` | SM clock and power-cap share per step, from the clock log and `<gpu>_phases.txt` |
| `check_env.py` | Stops the run if the stack is not the cross-GPU one, or nvcc, ncu or ninja is missing |
| `common.py` | Shared paths, GPU tag and memory footprint (5 x T x H bytes) |

## Notes
- The V1 copy is timed on every GPU, never the installed V1, because the installed vLLM (0.23) differs from the
  midpoint one (0.34). Inputs, reference, tolerances, timing and the token grid are those of
  `triton-v3/bench_rmsnorm_int8.py`.
- Clocks: the L4 is locked at 1200 MHz. Insomnia GPUs run at their default clock, which the log records. Compare
  ratios across GPUs, not raw times. Nsight Compute locks each GPU to its base clock while profiling.
- These numbers use the cu129 stack. Do not put them next to the midpoint L4 results (vLLM 0.34, CUDA 13.0).
