# V1fix-llm-comparison: fix V1 the way the diagnosis suggests (issue #30) + FP8 comparison (issue #31)

Plan tasks 5 and 9. One standalone CUDA module, built identically on every GPU, timed with the shared benchmark
(issue #1: same shapes, dtype, eps, seed, timing method, tolerances, CSV columns). **CUDA 12.9 stack (vLLM 0.23,
torch 2.11+cu129, Triton 3.6) on every GPU, the L4 included.** Never mix these numbers with the vLLM 0.34 / CUDA 13.0
midpoint L4 results.

## What is here
| File | What it is |
|---|---|
| `csrc/v1_standalone.cu` | the V1 kernel as a standalone module. Two template knobs: `THREADS` (1024 -> 256) and `VEC` (4 elems = 8 B -> 8 elems = 16 B loads). Output type INT8 or FP8 e4m3. Per-element arithmetic, quantization and reductions follow vLLM v0.34.0 (listed in the file header). |
| `v1_standalone.py` | builds it with `torch.utils.cpp_extension` (same source, same nvcc flags, sm_86+sm_89 fat binary on every GPU; build folder is per host). Picks a CUDA 12.x `nvcc` (`CUDA_HOME`, then `PATH`, then the pip nvcc wheel) and stops with a clear message if there is none or `ninja` is missing. |
| `bench_v1_fix.py` | imports `../triton-v3/bench_rmsnorm_int8.py` unmodified (inputs, FP32 reference, tolerances, CUDA-graph timing, cold flush, CSV columns) and times the variants below |
| `plot_ws7.py` | charts + `SUMMARY.md` (tables, protocol, the fidelity check, and the one-sentence findings, computed from the CSVs) |
| `run_ws7.sh` | one command per GPU: checks the GPU matches the tag and the Python env is the cu129 stack, finds a CUDA 12.x compiler, locks/logs the clock, smoke test, full run, charts, tarball |
| `ws7_insomnia.sbatch` | Slurm wrapper around `run_ws7.sh` for Insomnia |

Variants (per GPU, bf16, residual on, H in {2048, 4096}, T in {8, 64, 256, 1024, 2048, 4096, 8192, 16384}, warm + cold):

| Folder | Variant | Meaning |
|---|---|---|
| `int8/` | `V0` | vLLM unfused pair (installed vLLM 0.23) |
| | `V1c_orig` | **unchanged copy** of V1 (1024-thread blocks, 8 B loads) |
| | `V1c_t256` / `V1c_v16` / `V1c_t256v16` | fix 1 (256 threads) / fix 2 (16 B loads) / both: **one change at a time**, same code otherwise |
| | `V3_r1w8` | our Triton kernel (best config on all three GPUs), the "V3" line of the issue #31 chart |
| | `V1_installed` | installed vLLM 0.23 V1, **fidelity check only** (never a baseline for the fix) |
| `fp8/` | `V0_fp8` | vLLM unfused FP8 pair: `fused_add_rms_norm` + `dynamic_per_token_scaled_fp8_quant` |
| | `V1c_fp8_orig`, `_t256`, `_v16`, `_t256v16` | the same standalone code with FP8 output, unchanged and with the WS7 fixes |
| | `V1_installed_fp8` | fidelity check only |

FP8 runs only on sm_89 (L4, L40S); the A6000 runs INT8 only (the script skips FP8 by itself).
Fixed versions are compared with the **unchanged copy of the same code** and with V0, never with another install's V1.

## Run it (Nrushad)
```bash
# L4 (Google Cloud VM), from the repo checkout. Locks the SM clock at 1200 MHz (needs sudo; issue #36):
cd V1fix-llm-comparison && VENV=<path to the cu129 venv> bash run_ws7.sh l4
# L40S / A6000 on Insomnia (name the GPU type; needs a CUDA 12.x toolkit for nvcc, see the comments in the sbatch):
cd V1fix-llm-comparison && sbatch --gres=gpu:l40s:1  --export=ALL,GPU_TAG=l40s  ws7_insomnia.sbatch
cd V1fix-llm-comparison && sbatch --gres=gpu:A6000:1 --export=ALL,GPU_TAG=a6000 ws7_insomnia.sbatch
# smoke test only (~5 min incl. the first build): QUICK=1 bash run_ws7.sh l4
#   on Insomnia: sbatch --gres=gpu:l40s:1 --export=ALL,GPU_TAG=l40s,QUICK=1 ws7_insomnia.sbatch
```
Run the smoke test first on each GPU: it is the first time this code is compiled (see Limitations).

Before anything is timed the script stops if the GPU does not match the tag, or if the Python env is not
torch 2.11.0+cu129 / vLLM 0.23 / Triton 3.6 (`ALLOW_OTHER_STACK=1` overrides). It installs `ninja` into the venv if it is
missing and uses a CUDA 12.x `nvcc` from `CUDA_HOME`, `PATH` or `/usr/local/cuda-12.*` (torch +cu129 cannot build with
nvcc 13). Exit code: 0 = all correctness checks passed, 2 = some failed, 1 = stopped early.

The script runs a smoke test first (build + correctness on 2 shapes) and stops if it fails, clears that tag's earlier
results (issue #36), then runs the full grid (about 15-25 min), then charts. It writes `results/<tag>_cu129/{int8,fp8}/{bench_results.csv, correctness.csv, env.json,
protocol.json}`, `gpu_log.csv` (SM clock and power, 0.5 s), `SUMMARY.md`, `plots/`, and a tarball
`~/ws7_<tag>_cu129.tar.gz` to send back.

**Clock (issue #36).** `run_ws7.sh l4` locks the SM clock at **1200 MHz**, below the L4's 72 W power cap, and stops if
the lock fails. The other tags run at the driver's default clock (Insomnia has no sudo). `LOCK_CLOCK=<MHz>` overrides,
`LOCK_CLOCK=0` runs unlocked. The setting is saved in `env.json` (`clock_lock_mhz`) and printed in `SUMMARY.md` and
under each chart; the script also prints the median clock of the run and warns if the lock did not hold.

Re-make charts without a GPU: `python plot_ws7.py results/l4_cu129 results/l40s_cu129`.

## Reported with every number
`SUMMARY.md` and `env.json`/`protocol.json` state hardware (GPU, sm, SMs, L2, host, driver), software (torch, CUDA, vLLM,
Triton, nvcc + flags + source hash of the module), dtype, token counts, warm-up (3 eager calls, 1 un-timed graph replay,
graph sized to ~2 ms), repetitions (100 timed replays warm; 100 individually timed calls cold, L2 flushed with an 8 x L2
buffer), eps, seed, tolerances, clock setting.

## Correctness checks (before any timing, per shape)
Every variant against the FP32 reference and against the unfused pair; every fixed copy against the unchanged copy; the
unchanged copy against the installed vLLM fused kernel. A variant that fails at a shape is not timed there, and the run
exits with code 2. Results are in `correctness.csv`.

## Decision rules used for the one-sentence findings (in `plot_ws7.py`, change there if the team prefers others)
- "removes the slowdown": worst warm ratio vs V0 with both fixes <= 1.10 (the project's +-10% tie zone) while the unchanged copy reaches >= 1.20.
- "same slowdown as INT8" (Task B): fused-FP8 copy reaches >= 1.20 of its unfused FP8 pair and within 25% of the INT8 V1 copy's worst ratio.
- Fidelity of the unchanged copy: its warm time must be within +-10% of the installed vLLM fused kernel's at every shape.
  `SUMMARY.md` says so in bold if it is not, and also reports at how many shapes the two give identical output.

## Limitations to state in the write-up
1. **Provenance of the "unchanged copy".** `V1c_orig` is a rewrite of vLLM's kernel
   (`csrc/quantization/fused_kernels/fused_layernorm_dynamic_per_token_quant.cu`), not a line-for-line copy. It has the structure WS2
   measured and vLLM PRs #61753/#62514 describe (block = min(H,1024), three passes, cub block reductions, 8 B loads), and its
   per-element arithmetic, quantization and reduction calls were matched to vLLM v0.34.0's; the differences that remain are listed
   in the header of `csrc/v1_standalone.cu`. Whether it is a valid stand-in is decided by the run, not by this description: check
   the fidelity line in `SUMMARY.md` on every GPU (time within +-10% of the installed kernel, identical output). If it fails, the
   findings are about this copy and not about vLLM's V1; use the line-for-line copy in `cross-gpu-tasks/v1_standalone/` (branch
   `cross-gpu-tasks-NJ`) instead.
2. **The code has not been compiled or run on a GPU yet** (no GPU or nvcc where it was written). What was checked without one:
   the kernel text was compiled for the CPU and run with one OS thread per CUDA thread (INT8 and FP8, residual on/off, all four
   configurations, H 2048/4096): scales, codes and residual equal an independent reference, and all four configurations give
   identical output (the one PTX instruction for the INT8 conversion was replaced by its definition for this test);
   `bench_v1_fix.py` was run end to end with CPU stand-ins for the GPU kernels and synthetic timings; `run_ws7.sh` and the
   toolkit selection in `v1_standalone.py` were run against stub commands; `plot_ws7.py` was run on that output. None of this
   says anything about speed. The first real compile happens in the smoke test; expect to fix build-environment issues
   (nvcc / include paths on Insomnia) there.
3. Output stores are 4 B wide in every variant, so the 16 B fix changes the load width only.
4. The L4 runs at a locked 1200 MHz, the Insomnia GPUs at their default clock. The fused/unfused ratio itself depends
   on the clock (V1 is instruction-bound, V0 memory-bound: `triton-v3/results/l4_part3/README.md`, finding 3). On this
   stack the L4's worst warm V1/V0 is 2.15x in the unlocked run `triton-v3/results/l4_cu129` and 3.00x at 1200 MHz
   (`cross-gpu-tasks/results/l4_task5_9` on branch `cross-gpu-tasks-NJ`), so do not mix these L4 numbers with `l4_cu129`, and read cross-GPU differences in the size of the slowdown with care.
5. FP8 correctness uses the shared tolerances with "LSB" defined as the e4m3 spacing at the value; the unfused FP8 pair and the standalone
   copy can differ by 1 FP8 step on a few percent of elements.
6. The stack is vLLM 0.23, the copied kernel is described from 0.34; the cross-GPU data (WS Task 2) shows the same slow zone on 0.23.
