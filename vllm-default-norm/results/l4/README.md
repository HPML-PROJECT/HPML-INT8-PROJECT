# vLLM default norm + quant path: L4 results ([#29](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/issues/29))

NVIDIA L4 at 1200 MHz, vLLM 0.34, torch 2.14+cu130, Triton 3.8, BF16 with residual. Produced by
`../../run_l4.sh`. See `../../README.md` for what each variant is.

## Findings (198/198 correctness checks passed)

Full tables: [summary.md](summary.md). Chart: [default_path_vs_v0_v3.png](default_path_vs_v0_v3.png).

1. **vLLM's default path is slower than V0 up to 4,096 tokens.** At H = 2048 with a warm cache, IND takes 1.2-2.4x
   as long as V0 between 1 and 4,096 tokens. From 8,192 tokens on, both are about equal.
2. **V3 beats the default path by more than it beats V0.** With a warm cache, V3 `r1w8` takes 0.25-0.44x the time of
   IND up to 4,096 tokens, and about 0.6-0.7x at 8,192 and 16,384 tokens.
3. **With a cold cache, V3 loses at medium sizes.** At H = 2048, V3 `r1w8` is 1.06x slower than IND at 256 tokens and
   1.50x slower at 1,024 tokens. At H = 4096 it is 1.18x slower at 256 tokens. Everywhere else it is faster.
4. **Part of the default path's cost comes from dynamic shapes.** The same kernel compiled for each exact shape
   (`IND static`) is faster at almost every size up to 2,048 tokens, by up to 2x (6.1 vs 12.1 us at H = 4096, 8 tokens). From 4,096
   tokens on, the two are within a few percent.
5. **The rebuild reproduces the model's average, not one kernel.** At prefill (4,096 tokens) the model has two norm
   kernels, at 140 and 303 us per call. Our rebuilt norm takes 201 us, between the two. Norm and quant together are
   within 7% of the model's average with a warm cache (239 vs 256 us). At decode batch 1 they are within 15%. Decode
   batches 8 and 64 could not be checked, because their profiles also hold calls from outside the phase.
6. **The corrected end-to-end gain is larger at prefill.**

| Phase | Expected gain, V3 `r1w8` | Same formula, V0 as the start | Upper limit (norm + quant take no time) |
|---|---|---|---|
| Prefill 8 x 512 | +2.1% to +6.0% | +0.2% to +3.5% | +8.2% |
| Decode batch 1 | +1.0% to +1.7% | +1.0% to +1.4% | +3.0% |
| Decode batch 8 | +1.1% to +1.9% | +0.4% to +1.4% | +3.0% |
| Decode batch 64 | +0.2% to +1.2% | +0.0% to +1.1% | +2.2% |

Each range runs from cold to warm cache. The vLLM integration should compare its measured gain with the first column. The numbers
are also in [results/l4/amdahl.json](amdahl.json).

## Files
| File | What it holds |
|---|---|
| `summary.md` | All tables, the model check and the corrected estimate |
| `amdahl.json` | The corrected gain per phase |
| `default_path_vs_v0_v3.png` | Chart: V3 and the default path, each relative to V0, at every size |
| `bench_results.csv`, `correctness.csv` | Raw timings and correctness checks |
| `env.json`, `gpu_log.csv` | Software stack, settings, and the clock and power log |
| `inductor_code/` | The code Inductor generated, and `kernels.json` with its kernel names |

## Limits
- The rebuilt default path is checked against the model in finding 5. The per-kernel ratios in `summary.md` are approximate, because the rebuild times norm and quant together.
- These numbers use the midpoint stack (vLLM 0.34, CUDA 13.0). Do not put them next to the cross-GPU results
  (vLLM 0.23, CUDA 12.9).
