# cross-gpu-tasks: run scripts for Tasks 3, 5 and 9 (remaining work plan)

Everything Nrushad runs for the tasks that need more than one GPU, on the **CUDA 12.9 stack on every GPU**
(vLLM 0.23.0, torch 2.11.0+cu129, Triton 3.6.0), the same stack as `triton-v3/results_{l4,a6000,l40s}` (Task 2).

| Task | GPUs | What runs | Answer it gives |
|---|---|---|---|
| **3** Profile V2 and V3 | L4, A6000 | Nsight Compute on **V0, V1, V2, V3** (r1w8, the best config on every GPU), H=2048, T = 256 / 4096 / 16384, warm + cold | Why V2/V3 avoid V1's problems: instructions vs V0, bytes per load, block size, occupancy, L2 hit rate, DRAM bytes, top stalls |
| **5** Fix V1 | L4, L40S | A standalone copy of **vLLM 0.34's** V1 kernel, built the same way on each GPU, in 4 versions: unchanged, 256-thread blocks, 16-byte loads, both. Also V0, the installed V1, V3 | Whether fixing exactly the diagnosed causes removes the slowdown (proof, not theory) |
| **9** FP8 | L4, L40S | The same copy with FP8 output (vLLM's fused FP8 path), vs vLLM's unfused FP8 pair; plus the Task 5 fix in FP8 | Whether fused FP8 has the same slowdown as fused INT8 |

V0 and V1 are re-profiled in Task 3's own run; the midpoint V1 profile (vLLM 0.34) is not reused. Tasks 5 and 9 time
the **copy** on every GPU (never the installed V1 of a different vLLM version). Inputs, the FP32 reference, the BF16
tolerances, CUDA-graph timing, the cold-cache flush and the token grid are those of `triton-v3/bench_rmsnorm_int8.py`.

## How to run

Put this folder at the repo root (next to `triton-v3/` and `gpu profling - bottleneck/`); the scripts import both.

**Insomnia** (from this folder). Each `.sbatch` pins the node its GPU came from in Task 2 (`ins094` = A6000,
`ins059` = L40S, from the `env.json` files), because `part3.sbatch` had no GPU line. Replace that with the line that
got the GPU if needed. **Run the A6000 smoke test first:** it shows within minutes whether Insomnia lets Nsight Compute
read GPU counters (if not, Task 3 loses its small-cache GPU and needs another plan).
```bash
QUICK=1 sbatch slurm/a6000.sbatch     # smoke test (~10 min), then:
sbatch slurm/a6000.sbatch             # Task 3 on the A6000 (+ V3 edge cases)
QUICK=1 sbatch slurm/l40s.sbatch
sbatch slurm/l40s.sbatch              # Tasks 5 and 9 on the L40S (+ V3 edge cases)
```
**Google Cloud L4** (Tasks 3, 5, 9; locks the clock at 1200 MHz, runs Nsight Compute with sudo, installs a CUDA 12.9
compiler if needed). Use the environment of the existing cu129 L4 run if it still exists; otherwise `run_l4.sh` builds
one from Nrushad's exact package list (`vllm-evaluation/requirements-l40s-cu129.txt`: torch 2.11.0+cu129 and the
vLLM 0.23.0+cu129 wheel), and it stops before any GPU work if the versions are not the cross-GPU stack:
```bash
VENV=<path to the env used for triton-v3/results_l4> QUICK=1 bash run_l4.sh    # or without VENV= to build ~/venv_cu129
VENV=<same> bash run_l4.sh
```
**Order and clocks:** the timing tasks (5, 9) run first and Task 3 (profiling) last, because Nsight Compute resets the
GPU clocks when it exits; the 1200 MHz lock is re-applied before each task anyway. At the end the script prints the
median SM clock per task from the log (`clock_report.py`): on the L4 the Task 5/9 rows must read 1200 MHz.
Each run ends with `results_<gpu>_<date>.tar.gz`: hand that back. It holds:
`results/<gpu>_task3/` (ncu reports, `task3_summary.md/.csv`), `results/<gpu>_task5_9/` (`bench_results.csv`,
`correctness.csv`, `env.json`, `summary/` with tables and charts), `results/<gpu>_edge_cases.csv`, and
`results/<gpu>_gpu_log.csv` (clock, power, throttle reasons every 0.5 s: the log Task 2's runs lacked).

Cross-GPU tables once the L4 and L40S folders are back:
```bash
python summarize_tasks.py results/l4_task5_9 results/l40s_task5_9 --out results/summary_task5_9
```

## Files
| File | Purpose |
|---|---|
| `v1_standalone/v1_standalone.cu` | vLLM v0.34.0's fused RMSNorm + per-token quant kernel (vectorized path), copied with two knobs: max threads per block (1024 = vLLM, 256) and elements per access (4 = vLLM's 8 B loads, 8 = 16 B). INT8 or FP8 output |
| `v1_standalone/__init__.py` | Builds it with `torch.utils.cpp_extension` on first import (needs nvcc 12.x + ninja) |
| `bench_v1fix_fp8.py` | Tasks 5 and 9: correctness (vs FP32 reference and pairwise) and timing |
| `summarize_tasks.py` | Task 5/9 tables (time / unfused baseline) and charts vs memory footprint with the L2 size marked |
| `profile_v0_v3.py` | Task 3 harness: one variant per process, calls inside NVTX range `target` |
| `run_ncu_v0_v3.sh`, `parse_ncu_v0_v3.py` | Task 3 sweep (same metrics and file names as Part 2) and its tables |
| `run_gpu.sh` | Driver used by all of the above; `run_l4.sh` and `slurm/*.sbatch` call it |
| `clock_report.py` | SM clock and power-cap share per task phase, from the clock log and `results/<gpu>_phases.txt` |
| `check_env.py` | Stops the run if the stack is not the cross-GPU one, or nvcc/ncu/ninja are missing |
| `common.py` | Shared paths, GPU tag, memory footprint (5 x T x H bytes, as in Tasks 2 and 7) |

## Things to know
- **Not yet run on a GPU.** The scripts are syntax-checked and the summary step was tested on sample data, but the
  kernel has not been compiled or timed. Run `QUICK=1` first on each GPU. In it, `V1c` should match the installed
  V1 closely (bit-identical if vLLM 0.23's kernel equals 0.34's) and pass every correctness check.
- **Task 9 answers a different question from the plan's wording.** In vLLM the fused FP8 kernel is the *same source*
  as V1 (one template, INT8 or FP8 output). What FP8 has and INT8 lacks is only the torch.compile step that inserts the
  fused kernel into the model. So Task 9 shows whether the slowdown depends on the output format (expected: no, same
  code path); it does not show "what good looks like". The plan's Task 9 text should say this. The A6000 has no FP8
  (sm_86), so Task 9 is skipped there.
- **Nsight Compute on Insomnia** needs counter access. `run_gpu.sh` checks it first and skips Task 3 with a message
  if it is blocked. Task 3 then needs another way onto an A6000.
- **Clocks.** The L4 is locked at 1200 MHz (as the midpoint runs). Insomnia GPUs run at their default clock, but every
  run now logs it. Compare ratios across GPUs, not raw times (Task 2's rule). Nsight Compute locks each GPU to its base
  clock during profiling (`--clock-control base`), the same rule on every GPU.
