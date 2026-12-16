# Why V2 and V3 avoid V1's slowness ([#28](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/issues/28))

Part 2 showed why vLLM's fused kernel (V1) is slow: more instructions, narrow loads, low occupancy and barrier stalls.
This profiles V0, V1, V2 and V3 in the same run and collects the same measures for all four. The goal is to show in
numbers why our Triton kernels avoid those problems.

What runs:
- V0-V3 from the Part 3 benchmark (`../triton-v3/bench_rmsnorm_int8.py`), so the inputs match the cross-GPU Part 3 runs. V3 uses `r1w8`,
  the fastest config on all three GPUs.
- H = 2048 at three sizes, each with a warm and a cold L2:
  - T = 256 is inside V1's slow zone on every GPU.
  - T = 4,096 (42 MB) is slow on the L4 and L40S, but too big for the A6000's 6 MB L2.
  - T = 16,384 (168 MB) is too big for every L2.
- Nsight Compute locks the clock to the GPU's base clock, so every GPU follows the same rule.
- V0 and V1 are profiled again here, not taken from the midpoint profile, because that one used vLLM 0.34.

## Run (cu129 stack: vLLM 0.23, CUDA 12.9)
```bash
cd profiling-v0-v3
QUICK=1 bash run_ncu_v0_v3.sh    # T=4096, cold only, about 3 min: checks that profiling counters are allowed
bash run_ncu_v0_v3.sh            # full sweep
```
The script checks all four variants against the FP32 reference first, then profiles each one. Set `PY=` if `python`
is not the right environment. Run it on the L4 and the A6000 at least.

## Output (`results/<gpu>/`)
| File | What it holds |
|---|---|
| `ncu/*.ncu-rep` | One report per variant, size and cache mode. Too large for git, so archive them separately |
| `ncu_summary.csv`, `.md` | One row per variant, size and cache mode: time, instructions (also as a ratio to V0), bytes per load, sectors per request, block size, registers, occupancy, L2 hit rate, DRAM traffic (also as a ratio to the minimum) and the top stall reasons. V0's two kernels are summed |
| `ncu_per_kernel.csv` | Every kernel in every report |

The reports are read with the Part 2 parser (`../gpu profling - bottleneck/analysis/parse_ncu.py`).

**Status:** the code is ready but has not run on a GPU yet. No results so far.
