# One decoder layer before and after V3 (prefill 8 x 512 tokens, layer 14)


## Plugin off: 15 kernels, span 6695.2 us, kernel time 6679.9 us

| # | kernel | category | start (us) | duration (us) |
|---|---|---|---|---|
| 0 | `triton_red_fused_dynamic_scaled_int8_quant_fused_add_rms_norm_2` | norm | 0.0 | 303.2 |
| 1 | `vllm::dynamic_scaled_int8_quant_kernel<c10::BFloat16, float>(c10::B...` | quant | 304.2 | 46.5 |
| 2 | `cutlass::Kernel2<enable_sm89_to_sm90<cutlass::gemm::kernel::Default...` | gemm | 351.8 | 844.4 |
| 3 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with...` | norm | 1197.3 | 90.7 |
| 4 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with...` | norm | 1289.2 | 63.2 |
| 5 | `vllm::reshape_and_cache_flash_kernel<__nv_bfloat16, __nv_bfloat16, ...` | attention | 1353.4 | 104.6 |
| 6 | `flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 12...` | gemm | 1459.1 | 328.4 |
| 7 | `vllm::dynamic_scaled_int8_quant_kernel<c10::BFloat16, float>(c10::B...` | quant | 1788.6 | 40.0 |
| 8 | `cutlass::Kernel2<enable_sm89_to_sm90<cutlass::gemm::kernel::Default...` | gemm | 1829.8 | 423.1 |
| 9 | `triton_red_fused_dynamic_scaled_int8_quant_fused_add_rms_norm_0` | norm | 2253.8 | 137.6 |
| 10 | `vllm::dynamic_scaled_int8_quant_kernel<c10::BFloat16, float>(c10::B...` | quant | 2392.3 | 32.8 |
| 11 | `cutlass::Kernel2<enable_sm89_to_sm90<cutlass::gemm::kernel::Default...` | gemm | 2426.1 | 2405.0 |
| 12 | `triton_poi_fused_dynamic_scaled_int8_quant_mul_silu_slice_1` | activation | 4832.3 | 613.0 |
| 13 | `vllm::dynamic_scaled_int8_quant_kernel<c10::BFloat16, float>(c10::B...` | quant | 5446.4 | 311.9 |
| 14 | `cutlass::Kernel2<enable_sm89_to_sm90<cutlass::gemm::kernel::Default...` | gemm | 5759.7 | 935.5 |

## Plugin on: 13 kernels, span 6570.6 us, kernel time 6557.6 us

| # | kernel | category | start (us) | duration (us) |
|---|---|---|---|---|
| 0 | `hpml_v3_rms_norm_dynamic_int8_quant_kernel` | norm_quant_fused | 0.0 | 202.1 |
| 1 | `cutlass::Kernel2<enable_sm89_to_sm90<cutlass::gemm::kernel::Default...` | gemm | 203.2 | 836.0 |
| 2 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with...` | norm | 1040.1 | 99.0 |
| 3 | `triton_per_fused_add_cat_index_select_mul_rms_norm_split_split_with...` | norm | 1140.2 | 69.7 |
| 4 | `vllm::reshape_and_cache_flash_kernel<__nv_bfloat16, __nv_bfloat16, ...` | attention | 1211.0 | 107.9 |
| 5 | `flash::flash_fwd_splitkv_kernel<Flash_fwd_kernel_traits<128, 64, 12...` | gemm | 1320.0 | 327.4 |
| 6 | `vllm::dynamic_scaled_int8_quant_kernel<c10::BFloat16, float>(c10::B...` | quant | 1648.7 | 40.0 |
| 7 | `cutlass::Kernel2<enable_sm89_to_sm90<cutlass::gemm::kernel::Default...` | gemm | 1689.8 | 425.3 |
| 8 | `hpml_v3_rms_norm_dynamic_int8_quant_kernel` | norm_quant_fused | 2116.1 | 184.5 |
| 9 | `cutlass::Kernel2<enable_sm89_to_sm90<cutlass::gemm::kernel::Default...` | gemm | 2301.7 | 2418.0 |
| 10 | `triton_poi_fused_dynamic_scaled_int8_quant_mul_silu_slice_0` | activation | 4720.8 | 604.4 |
| 11 | `vllm::dynamic_scaled_int8_quant_kernel<c10::BFloat16, float>(c10::B...` | quant | 5326.2 | 307.5 |
| 12 | `cutlass::Kernel2<enable_sm89_to_sm90<cutlass::gemm::kernel::Default...` | gemm | 5634.7 | 935.9 |

## Whole prefill forward pass

| category | kernels off | kernels on | time off (us) | time on (us) |
|---|---|---|---|---|
| gemm | 141 | 141 | 140841 | 140961 |
| norm | 113 | 57 | 16749 | 4816 |
| quant | 112 | 56 | 12086 | 9622 |
| norm_quant_fused | 0 | 56 | 0 | 10653 |
| attention | 28 | 28 | 2870 | 3029 |
| activation | 28 | 28 | 17214 | 17138 |
| other | 20 | 21 | 99 | 167 |
| **total** | 442 | 387 | 189860 | 186386 (-1.8%) |

Expected: with the plugin each layer loses its two add+RMSNorm kernels and two of its four INT8 quant kernels, and gains two V3 kernels (norm_quant_fused); GEMMs and attention are unchanged.
