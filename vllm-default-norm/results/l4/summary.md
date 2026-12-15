# vLLM's default norm + quant path vs V0 and V3 (NVIDIA L4)

Stack: torch 2.14.0+cu130 / vLLM 0.34.0 / Triton 3.8.0. Correctness: 198/198 checks passed (FP32 reference, BF16 tolerances).
IND is the path the compiled model runs: vLLM's native fused_add_rms_norm compiled by Inductor, then vLLM's CUDA dynamic_scaled_int8_quant. Times are median latency in us. A ratio below 1 means faster.


**H=2048, warm cache**

| T | V0 | IND (vLLM default) | IND static | V1 | V3 best (config) | V3 r1w8 | IND / V0 | V3 best / IND | V3 r1w8 / IND | V3 best / V0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 5.44 | 6.49 | 5.26 | 4.32 | 2.84 (r1w8) | 2.84 | 1.19 | 0.44 | 0.44 | 0.52 |
| 8 | 5.53 | 8.43 | 6.08 | 4.39 | 2.97 (r1w8) | 2.97 | 1.52 | 0.35 | 0.35 | 0.54 |
| 64 | 7.52 | 9.00 | 6.83 | 7.65 | 3.76 (r1w8) | 3.76 | 1.20 | 0.42 | 0.42 | 0.50 |
| 256 | 8.69 | 15.43 | 10.65 | 17.74 | 5.64 (r1w8) | 5.64 | 1.78 | 0.37 | 0.37 | 0.65 |
| 1024 | 22.29 | 39.64 | 26.15 | 61.41 | 13.38 (r1w8) | 13.38 | 1.78 | 0.34 | 0.34 | 0.60 |
| 2048 | 39.85 | 73.44 | 43.55 | 120.70 | 23.18 (r1w8) | 23.18 | 1.84 | 0.32 | 0.32 | 0.58 |
| 4096 | 99.37 | 239.49 | 226.69 | 239.49 | 54.57 (r2w2) | 60.04 | 2.41 | 0.23 | 0.25 | 0.55 |
| 8192 | 725.67 | 714.75 | 713.73 | 546.56 | 490.75 (r2w2) | 498.18 | 0.98 | 0.69 | 0.70 | 0.68 |
| 16384 | 1569.28 | 1576.96 | 1565.70 | 1092.61 | 969.73 (r1w2) | 977.41 | 1.00 | 0.61 | 0.62 | 0.62 |

V3 best is the fastest of the 7 configs at each size. It is an upper bound, because the plugin runs one config in the model. V3 r1w8 is one fixed config, the fastest overall on all three GPUs in the cross-GPU Part 3 runs.

**H=2048, cold cache**

| T | V0 | IND (vLLM default) | IND static | V1 | V3 best (config) | V3 r1w8 | IND / V0 | V3 best / IND | V3 r1w8 / IND | V3 best / V0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.22 | 9.22 | 8.19 | 8.19 | 6.14 (r1w8) | 6.14 | 1.00 | 0.67 | 0.67 | 0.67 |
| 8 | 8.19 | 11.26 | 9.22 | 9.22 | 7.17 (r1w8) | 7.17 | 1.38 | 0.64 | 0.64 | 0.88 |
| 64 | 10.24 | 11.26 | 9.22 | 13.31 | 10.24 (r1w8) | 10.24 | 1.10 | 0.91 | 0.91 | 1.00 |
| 256 | 12.29 | 18.43 | 15.36 | 28.67 | 19.46 (r1w8) | 19.46 | 1.50 | 1.06 | 1.06 | 1.58 |
| 1024 | 33.79 | 47.10 | 47.10 | 91.14 | 65.54 (r2w2) | 70.66 | 1.39 | 1.39 | 1.50 | 1.94 |
| 2048 | 98.30 | 195.58 | 186.37 | 167.94 | 129.02 (r2w2) | 136.19 | 1.99 | 0.66 | 0.70 | 1.31 |
| 4096 | 265.22 | 358.40 | 353.28 | 297.98 | 259.07 (r4w4) | 260.10 | 1.35 | 0.72 | 0.73 | 0.98 |
| 8192 | 753.66 | 779.78 | 768.00 | 573.44 | 510.98 (r2w2) | 524.29 | 1.03 | 0.66 | 0.67 | 0.68 |
| 16384 | 1593.34 | 1619.97 | 1604.61 | 1112.06 | 1012.74 (r4w4) | 1030.14 | 1.02 | 0.63 | 0.64 | 0.64 |

V3 best is the fastest of the 7 configs at each size. It is an upper bound, because the plugin runs one config in the model. V3 r1w8 is one fixed config, the fastest overall on all three GPUs in the cross-GPU Part 3 runs.

**H=4096, warm cache**

| T | V0 | IND (vLLM default) | IND static | V1 | V3 best (config) | V3 r1w8 | IND / V0 | V3 best / IND | V3 r1w8 / IND | V3 best / V0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 6.05 | 8.34 | 6.01 | 5.20 | 4.08 (r1w4p) | 4.13 | 1.38 | 0.49 | 0.50 | 0.67 |
| 8 | 6.16 | 12.05 | 6.08 | 5.27 | 4.20 (r1w8) | 4.20 | 1.95 | 0.35 | 0.35 | 0.68 |
| 64 | 8.97 | 13.02 | 8.06 | 9.47 | 5.80 (r1w8) | 5.80 | 1.45 | 0.45 | 0.45 | 0.65 |
| 256 | 13.09 | 25.75 | 15.09 | 22.46 | 10.11 (r1w4) | 10.69 | 1.97 | 0.39 | 0.42 | 0.77 |
| 1024 | 37.97 | 67.51 | 37.27 | 77.46 | 24.66 (r1w4p) | 26.46 | 1.78 | 0.37 | 0.39 | 0.65 |
| 2048 | 100.12 | 245.12 | 226.87 | 153.34 | 57.82 (r1w4p) | 64.87 | 2.45 | 0.24 | 0.26 | 0.58 |
| 4096 | 717.14 | 717.82 | 716.80 | 487.94 | 491.78 (r4w4) | 495.36 | 1.00 | 0.69 | 0.69 | 0.69 |
| 8192 | 1551.87 | 1582.08 | 1538.05 | 993.02 | 977.92 (r1w1) | 983.04 | 1.02 | 0.62 | 0.62 | 0.63 |
| 16384 | 3084.29 | 3167.23 | 3082.75 | 1993.73 | 1947.65 (r4w4) | 1956.86 | 1.03 | 0.61 | 0.62 | 0.63 |

V3 best is the fastest of the 7 configs at each size. It is an upper bound, because the plugin runs one config in the model. V3 r1w8 is one fixed config, the fastest overall on all three GPUs in the cross-GPU Part 3 runs.

**H=4096, cold cache**

| T | V0 | IND (vLLM default) | IND static | V1 | V3 best (config) | V3 r1w8 | IND / V0 | V3 best / IND | V3 r1w8 / IND | V3 best / V0 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 9.22 | 11.26 | 9.22 | 9.22 | 8.19 (r1w8) | 8.19 | 1.22 | 0.73 | 0.73 | 0.89 |
| 8 | 9.22 | 14.34 | 9.22 | 10.24 | 9.22 (r1w8) | 9.22 | 1.56 | 0.64 | 0.64 | 1.00 |
| 64 | 12.29 | 15.36 | 11.26 | 17.41 | 14.34 (r1w8) | 14.34 | 1.25 | 0.93 | 0.93 | 1.17 |
| 256 | 20.48 | 30.72 | 22.53 | 45.06 | 33.79 (r1w4) | 36.35 | 1.50 | 1.10 | 1.18 | 1.65 |
| 1024 | 95.23 | 211.46 | 177.15 | 136.70 | 130.05 (r1w8) | 130.05 | 2.22 | 0.62 | 0.62 | 1.37 |
| 2048 | 258.05 | 362.50 | 350.21 | 264.19 | 258.05 (r2w2) | 261.12 | 1.40 | 0.71 | 0.72 | 1.00 |
| 4096 | 744.96 | 774.14 | 784.38 | 516.10 | 513.02 (r2w2) | 517.12 | 1.04 | 0.66 | 0.67 | 0.69 |
| 8192 | 1579.01 | 1625.09 | 1608.19 | 1004.54 | 1016.83 (r1w4) | 1025.02 | 1.03 | 0.63 | 0.63 | 0.64 |
| 16384 | 3155.46 | 3213.31 | 3181.57 | 2019.33 | 2015.74 (r2w2) | 2022.91 | 1.02 | 0.63 | 0.63 | 0.64 |

V3 best is the fastest of the 7 configs at each size. It is an upper bound, because the plugin runs one config in the model. V3 r1w8 is one fixed config, the fastest overall on all three GPUs in the cross-GPU Part 3 runs.

## Check against the real model (Part 4 profile, H=2048)

Per-call times inside Qwen3-1.7B W8A8, next to IND at the same token count. The model falls between warm and cold, because other layers' data passes through L2 between two norm calls.

| phase | T | model: norm + quant per call (us) | IND warm | IND cold |
|---|---|---|---|---|
| prefill_8x512 | 4096 | 256.3 (norm 217.5 + quant 38.8) | 239.49 | 358.40 |
| decode_b1 | 1 | 5.6 (norm 3.0 + quant 2.7) | 6.49 | 9.22 |
| decode_b8 | 8 | 6.0 (norm 3.4 + quant 2.7) | 8.43 | 11.26 |
| decode_b64 | 64 | 6.7 (norm 3.7 + quant 3.0) | 9.00 | 11.26 |

### The model's norm kernels one by one (Part 4 profile, H=2048)

These are all the compiled `fused_add_rms_norm` kernels in the model, and V3 replaces each of them. IND norm is IND minus the model's quant time per call, because IND times norm and quant together. Ratio is model kernel / IND norm; a value near 1 means the rebuild matches that kernel.

| phase | kernel | calls | us per call | ratio to IND norm (warm) | ratio to IND norm (cold) |
|---|---|---|---|---|---|
| prefill_8x512 | `triton_red_fused_dynamic_scaled_int8_quant_fused_add_rms_norm_2` | 27 | 302.7 | 1.51 | 0.95 |
| prefill_8x512 | `triton_red_fused_dynamic_scaled_int8_quant_fused_add_rms_norm_0` | 28 | 140.1 | 0.70 | 0.44 |
| prefill_8x512 | `triton_red_fused_fused_add_rms_norm_2` | 1 | 270.8 | 1.35 | 0.85 |
| decode_b1 | `triton_red_fused_dynamic_scaled_int8_quant_fused_add_rms_norm_2` | 891 | 3.1 | 0.82 | 0.48 |
| decode_b1 | `triton_red_fused_dynamic_scaled_int8_quant_fused_add_rms_norm_0` | 924 | 2.9 | 0.75 | 0.44 |
| decode_b8 | (skipped: its kernel list holds 7234 us of norm time but the phase measured 6031 us, so it includes calls from outside the phase) | | | | |
| decode_b64 | (skipped: its kernel list holds 36048 us of norm time but the phase measured 6635 us, so it includes calls from outside the phase) | | | | |

**Conclusion of the model check:**

- **prefill_8x512**: with a warm cache, the rebuild is within 7% of the model's average norm + quant per call (239.5 vs 256.3 us). With a cold cache it is +40%. Its norm part (200.7 us) falls between the model's norm kernels (140.1 to 302.7 us per call). So it reproduces the model's average, not any single kernel.
- **decode_b1**: with a warm cache, the rebuild is within 15% of the model's average norm + quant per call (6.5 vs 5.6 us). With a cold cache it is +64%.

## Inside the model: compiled vs eager (eager runs V0's CUDA kernels), from the Part 4 profiles

No new run needed: both profiles already exist. Per-call times in us, for the fusable norm and its quant only.

| phase | compiled norm (Inductor) | eager norm (V0 CUDA) | Inductor / V0 norm | compiled norm+quant | eager norm+quant |
|---|---|---|---|---|---|
| prefill_8x512 | 217.5 | 159.0 | 1.37 | 256.3 | 195.1 |
| decode_b1 | 3.0 | 3.7 | 0.79 | 5.6 | 6.6 |
| decode_b8 | 3.4 | 3.6 | 0.92 | 6.0 | 6.5 |
| decode_b64 | 3.7 | 5.9 | 0.62 | 6.7 | 9.2 |

Where Inductor / V0 is above 1, vLLM's default norm is slower than V0's, so V3's real speed-up in the model is larger than V3 / V0 suggests. Below 1, it is smaller.

## Corrected end-to-end estimate for the vLLM integration

f is the fusable share of GPU time in the model (Part 4). s is IND / V3 at the phase's token count (H=2048), for one fixed V3 config and for the fastest config per size. Gain = 1 / (1 - f + f / s). The old estimate used s = V0 / V3. Ranges span warm and cold cache.

| phase | f | s warm (V3 r1w8) | s cold (V3 r1w8) | **expected gain, V3 r1w8** | expected gain, best V3 per size | old estimate (vs V0) | bound (s = inf) |
|---|---|---|---|---|---|---|---|
| prefill_8x512 | 7.6% | 3.99 | 1.38 | **+2.1% to +6.0%** | +2.1% to +6.2% | +0.2% to +3.5% | +8.2% |
| decode_b1 | 2.9% | 2.28 | 1.50 | **+1.0% to +1.7%** | +1.0% to +1.7% | +1.0% to +1.4% | +3.0% |
| decode_b8 | 2.9% | 2.84 | 1.57 | **+1.1% to +1.9%** | +1.1% to +1.9% | +0.4% to +1.4% | +3.0% |
| decode_b64 | 2.1% | 2.39 | 1.10 | **+0.2% to +1.2%** | +0.2% to +1.2% | +0.0% to +1.1% | +2.2% |

The vLLM integration should compare its measured speed-up with the **expected gain** for the config its plugin runs, not with the old estimate. If that config is not r1w8, re-run this script with `--v3-fixed <config>`. The best-per-size column is an upper bound. Where IND is faster than V0, the old estimate was too optimistic; where it is slower, too pessimistic.

## Inductor kernels generated here

`triton_red_fused__to_copy_add_copy__dynamic_scaled_int8_quant_mean_mul_pow_rsqrt_0`

The model's kernels (Part 4 profile) are named `triton_red_fused_dynamic_scaled_int8_quant_fused_add_rms_norm_*`. The names differ because inside vLLM the norm is the registered op `fused_add_rms_norm`, and that name ends up in the kernel name. Here the implementation is compiled directly, so Inductor names the kernel after its basic operations (add, pow, mean, rsqrt, mul). Both are the same kind of kernel: one Inductor reduction (`triton_red_`/`triton_per_`) that does residual add + RMSNorm. The model check above shows how close they are in time.
