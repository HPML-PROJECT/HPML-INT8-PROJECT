# Cross-GPU analysis (Tasks 2, 7, 8)

The slow zone of vLLM's fused RMSNorm + INT8 kernel (V1) exists on all three GPUs and ends near each GPU's L2 size.
A simple L2 formula predicts where it ends to within about 2x. vLLM's default serving steps land inside it.

```bash
python cross-gpu-analysis/analyze_crossgpu.py      # no GPU; about 5 s
```

Reads Nrushad's Part 3 runs in `triton-v3/results/{a6000,l4,l40s}_cu129/`. All three use one software stack (vLLM 0.23,
torch 2.11+cu129, Triton 3.6, CUDA 12.9), so they compare with each other. The clock was not controlled, so only
ratios are compared across GPUs. The midpoint L4 results (vLLM 0.34, CUDA 13.0, 1200 MHz) are a different stack and are
never mixed in.

| Output | What it shows |
|---|---|
| [results/crossgpu_summary.md](results/crossgpu_summary.md) | All tables and findings for Tasks 2, 7, 8 |
| [results/task2_v1_over_v0_vs_working_set.png](results/task2_v1_over_v0_vs_working_set.png) | Task 2: V1/V0 vs working set, one line per GPU, L2 sizes marked |
| [results/task7_predicted_vs_measured_crossover.png](results/task7_predicted_vs_measured_crossover.png) | Task 7: predicted vs measured crossover |
| [results/task8_vllm_step_sizes.png](results/task8_vllm_step_sizes.png) | Task 8: vLLM's real step sizes on the Task 2 chart |
| [results/crossgpu_summary.json](results/crossgpu_summary.json) | The numbers, for the report |

## Findings

| Task | Result |
|---|---|
| **2** | The slow zone ends at a working set of 0.6-2.0x the L2 size on all three GPUs. From the 6 MiB A6000 to the 96 MiB L40S, its end moves 6-9x in tokens (1,208 to 10,622 at H=2048). Worst slowdown: 1.75x (A6000), 2.15x (L4), 2.15x (L40S). With a cold L2, V1 is at most 1.10x slower. Supports H2 and H3. The best V3 config is `r1w8` on every GPU. |
| **7** | `tokens* = L2 / (5 x H)` falls inside the measured bracket in 4 of 6 cases. Measured / predicted is 0.62-1.97. It misses late on the A6000 (H=2048) and early on the L40S (H=4096). It is a first-order predictor, not an exact one. |
| **8** | At vLLM's default `vllm serve` step budget (2,048 tokens), V1 is about 2x slower on the L4 and L40S. Large decode batches (256 requests, the default limit) are slow on all three GPUs. Single-request decode is not. |

## Caveats
- The token grid is coarse (8, 64, 256, 1,024, ... 16,384), so each crossover is known only between two sizes. The
  interpolated values are estimates.
- The vLLM 0.34 defaults used in Task 8 (`max_num_seqs` 256; `max_num_batched_tokens` 2,048 for `vllm serve`, 8,192
  for the `LLM` class, on GPUs under 70 GiB) were read from a summary of `vllm/engine/arg_utils.py` at v0.34.0, not
  verbatim. Re-check them in that file before quoting them in the report.
- Nrushad's L4 run has no clock log. Its commit message says the clocks were unlocked.
