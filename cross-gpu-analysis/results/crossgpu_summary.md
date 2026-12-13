# Cross-GPU analysis: Tasks 2, 7 and 8

Data: Nrushad's Part 3 runs on the RTX A6000, L4 and L40S (`triton-v3/results/<gpu>_cu129/`), all on one software stack (vLLM 0.23, torch 2.11+cu129, Triton 3.6, CUDA 12.9). BF16, residual add on, warm L2 unless stated; V1/V0 = time of vLLM's fused kernel / time of the unfused pair (> 1: the fused kernel is slower). The GPUs differ and the clock was not controlled, so only ratios are compared across GPUs. The midpoint L4 run (vLLM 0.34, CUDA 13.0, 1200 MHz) is a different stack and is not mixed in.

Working set = 5 bytes x tokens x hidden size (x and residual in BF16, residual updated in place, INT8 out).

## Task 2: the slow zone ends near each GPU's L2 size

| GPU | L2 (MiB) | H | worst V1/V0 (at T) | slow zone (V1/V0 > 1), tokens | slow zone ends, working set (MiB) | end / L2 | cold cache: worst V1/V0 |
|---|---|---|---|---|---|---|---|
| RTX A6000 | 6 | 2048 | 1.75x (T=256) | 93 to 1,208 (measured between 1,024 and 2,048) | 12 (10–20) | 2.0x | 1.09x |
| RTX A6000 | 6 | 4096 | 1.41x (T=256) | 108 to 487 (measured between 256 and 1,024) | 10 (5–20) | 1.6x | 0.94x |
| L4 | 48 | 2048 | 2.15x (T=1,024) | 59 to 5,971 (measured between 4,096 and 8,192) | 58 (40–80) | 1.2x | 1.10x |
| L4 | 48 | 4096 | 1.59x (T=1,024) | 42 to 2,412 (measured between 2,048 and 4,096) | 47 (40–80) | 1.0x | 1.00x |
| L40S | 96 | 2048 | 2.15x (T=4,096) | 174 to 10,622 (measured between 8,192 and 16,384) | 104 (80–160) | 1.1x | 1.00x |
| L40S | 96 | 4096 | 1.33x (T=2,048) | 208 to 3,057 (measured between 2,048 and 4,096) | 60 (40–80) | 0.6x | 1.00x |

Zone ends are log-log interpolations between the two measured sizes around V1/V0 = 1 (the brackets give the measured sizes). Read: the slow zone exists on all three GPUs and ends at a working set of 0.6-2.0x the L2 size. From the 6 MiB A6000 to the 96 MiB L40S (16x the L2) the end moves 6-9x in tokens: the right direction and order, not proportional. The worst slowdown also grows with L2 (1.4-1.75x on the A6000, up to 2.15x on the L4 and L40S). With a cold L2 the fused kernel is at most 1.10x slower, as on the midpoint L4. This supports H2 (L2 decides when V1 is slow) and H3 (where it happens differs by GPU).

### V1/V0 at every measured size (warm L2)

| GPU | H | T=8 | T=64 | T=256 | T=1,024 | T=2,048 | T=4,096 | T=8,192 | T=16,384 |
|---|---|---|---|---|---|---|---|---|---|
| RTX A6000 | 2048 | 0.80 | 0.81 | 1.75 | 1.04 | 0.88 | 0.85 | 0.85 | 0.84 |
| RTX A6000 | 4096 | 0.85 | 0.81 | 1.41 | 0.67 | 0.63 | 0.62 | 0.61 | 0.60 |
| L4 | 2048 | 0.79 | 1.01 | 1.95 | 2.15 | 2.00 | 1.58 | 0.68 | 0.64 |
| L4 | 4096 | 0.84 | 1.04 | 1.59 | 1.59 | 1.12 | 0.69 | 0.65 | 0.65 |
| L40S | 2048 | 0.76 | 0.76 | 1.11 | 1.72 | 1.99 | 2.15 | 1.28 | 0.66 |
| L40S | 4096 | 0.81 | 0.79 | 1.04 | 1.31 | 1.33 | 0.81 | 0.68 | 0.64 |

### Best V3 config per GPU

| GPU | best config (geo-mean time, us) | runner-up | fastest config per shape (wins out of shapes) |
|---|---|---|---|
| RTX A6000 | **r1w8** (37.0) | r1w4 (37.9) | r1w8 22, r1w4 9, r4w4 1 (of 32) |
| L4 | **r1w8** (62.7) | r1w4 (63.4) | r1w8 11, r2w2 5, r1w2 5, r4w4 4, r1w4 4, r1w1 2, r1w4p 1 (of 32) |
| L40S | **r1w8** (24.9) | r1w4p (25.3) | r1w8 14, r4w4 9, r1w4p 7, r1w2 1, r1w4 1 (of 32) |

Geo-mean over all 32 shapes (2 hidden sizes x 8 token counts x warm/cold). The same config wins on every GPU, so "tuned per GPU" here means one config serves all three; per-shape winners vary.

## Task 7: the formula tokens* = L2 / (5 x H)

Predicts where the working set reaches the L2 size. "Inside" = the prediction falls between the two measured sizes around the crossover; the grid is coarse, so that is all "matches" can mean.

| GPU | H | predicted tokens* | measured crossover (interpolated) | measured between | inside? | measured / predicted |
|---|---|---|---|---|---|---|
| RTX A6000 | 2048 | 614 | 1,208 | 1,024–2,048 | **no** | 1.97 |
| RTX A6000 | 4096 | 307 | 487 | 256–1,024 | yes | 1.58 |
| L4 | 2048 | 4,915 | 5,971 | 4,096–8,192 | yes | 1.21 |
| L4 | 4096 | 2,458 | 2,412 | 2,048–4,096 | yes | 0.98 |
| L40S | 2048 | 9,830 | 10,622 | 8,192–16,384 | yes | 1.08 |
| L40S | 4096 | 4,915 | 3,057 | 2,048–4,096 | **no** | 0.62 |

4 of 6 predictions fall inside the measured bracket. Measured / predicted ranges from 0.62 to 1.97, so the formula is right to within about 2x on every GPU, but not exact. The two misses go opposite ways. On the A6000 (H=2048) V1 is still slightly slower (1.04x) at a working set of 1.7x its 6 MiB L2, so the crossover comes later than predicted: V1/V0 = 1 needs V1's smaller DRAM traffic to outweigh its execution overhead, which can take a working set above L2. On the L40S (H=4096) it comes earlier, at about 0.6x its 96 MiB L2: the usable L2 for streaming data is probably less than the nominal size. Untested; the formula should be reported as a first-order predictor. Adding sizes inside the two missed brackets (1,536 tokens on the A6000 at H=2048, 3,072 on the L40S at H=4096) would sharpen the test.

## Task 8: do vLLM's real per-step token counts fall in the slow zone?

Every norm + quant call in a step processes all the step's tokens at once. A decode step has one token per running request (up to `max_num_seqs`); a prefill or mixed step has up to `max_num_batched_tokens` (chunked prefill fills the budget). vLLM 0.34's defaults for a GPU under 70 GiB (all three here): max_num_seqs 256, max_num_batched_tokens 2,048 for `vllm serve` and 8,192 for the `LLM` class (from vLLM's `get_batch_defaults` at v0.34.0, read in summary: re-check before quoting). Part 4 set 64 and 8,192 explicitly.

V1/V0 at each size (log-log interpolated between measured sizes; T=1 is outside the grid, so the T=8 value is shown). **Bold** = in the slow zone (V1 slower than the unfused pair).


**H=2048 (Qwen3-1.7B, our model)**

| step | tokens | working set (MiB) | RTX A6000 | L4 | L40S |
|---|---|---|---|---|---|
| decode, 1 request | 1 | 0.01 | 0.80 | 0.79 | 0.76 |
| decode, 64 requests (Part 4 max) | 64 | 0.62 | 0.81 | **1.01** | 0.76 |
| decode, 256 requests (default max_num_seqs) | 256 | 2.50 | **1.75** | **1.95** | **1.11** |
| step budget, `vllm serve` default | 2,048 | 20.00 | 0.88 | **2.00** | **1.99** |
| prefill 8 x 512 (Part 4) | 4,096 | 40.00 | 0.85 | **1.58** | **2.15** |
| step budget, `LLM(...)` default | 8,192 | 80.00 | 0.85 | 0.68 | **1.28** |

**H=4096 (7-8B models, e.g. Llama-3-8B)**

| step | tokens | working set (MiB) | RTX A6000 | L4 | L40S |
|---|---|---|---|---|---|
| decode, 1 request | 1 | 0.02 | 0.85 | 0.84 | 0.81 |
| decode, 64 requests (Part 4 max) | 64 | 1.25 | 0.81 | **1.04** | 0.79 |
| decode, 256 requests (default max_num_seqs) | 256 | 5.00 | **1.41** | **1.59** | **1.04** |
| step budget, `vllm serve` default | 2,048 | 40.00 | 0.63 | **1.12** | **1.33** |
| prefill 8 x 512 (Part 4) | 4,096 | 80.00 | 0.62 | 0.69 | 0.81 |
| step budget, `LLM(...)` default | 8,192 | 160.00 | 0.61 | 0.65 | 0.68 |

Read, for our model (H=2048):
- **Small decode batches are safe.** At 1 request V1 is faster on every GPU (one launch beats two); at 64 requests it is at parity on the L4 and faster elsewhere.
- **Large decode batches are in the slow zone on all three GPUs.** At vLLM's default limit of 256 running requests a decode step is 256 tokens: V1/V0 1.75x (A6000), 1.95x (L4), 1.11x (L40S).
- **Prefill and mixed steps are in the slow zone on the L4 and L40S, not on the A6000.** At the `vllm serve` default budget of 2,048 tokens V1 is about 2x slower on the L4 and L40S; at the `LLM` default of 8,192 only the L40S is still slow (1.28x). The A6000's small L2 pushes every prefill-sized step past its slow zone.
- **At H=4096 the zone shifts to fewer tokens:** the 2,048-token budget is slow on the L4 and L40S (1.12x, 1.33x), larger steps are not, and 256-request decode is slow on all three.

So the slowdown is not an edge case: the default serving configuration (`vllm serve`, 2,048-token steps, up to 256 requests) runs inside the slow zone on every GPU we tested, for prefill on the larger-L2 GPUs and for busy decode on all of them. A fused kernel without V1's overhead (V3) helps exactly there.

