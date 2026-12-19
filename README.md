# HPML Final Project: Why Is Fused RMSNorm + INT8 Quantization Slow?

**Diagnosing a kernel-fusion gap in vLLM across GPU generations**

> **Course:** COMS 6998 High Performance Machine Learning, Columbia University
> **Semester:** Fall 2026
> **Instructor:** Dr. Kaoutar El Maghraoui

---

## Team Information

- **Team ID:** 18
- **Members:**
  - Toshini Agrawal (ta2828, GitHub: [@ta2828-afk](https://github.com/ta2828-afk)): V3 Triton kernel; V3 vLLM plugin and end-to-end evaluation; issue author's kernel, energy per call and layer timeline; W&B dashboard
  - Anisha Gupta (ag5213, GitHub: [@anisha1607](https://github.com/anisha1607)): baseline benchmark and main L4 run; profiling analysis and roofline; V0–V3 profiling; vLLM default-path benchmark and corrected estimate; cross-GPU analysis
  - Akriti Agarwal (aa5807, GitHub: [@AkritiAgarwal09](https://github.com/AkritiAgarwal09)): GPU profiling toolkit; vLLM evaluation toolkit and integration proposal; V1 fix and fused FP8 comparison
  - Nrushad Joshi (naj2139, GitHub: [@naj2139](https://github.com/naj2139)): Contributed the WS4 end-to-end results on the L4 and developed alternative execution and summary scripts for V3. Ran the CUDA 12.9 Part 3 benchmarks on the RTX A6000, L40S, and L4, along with all cross-GPU experiments across the L4, L40S, RTX A6000, and A100. Conducted Nsight Compute profiling on the L4 and A100 and identified restrictions on GPU performance counters in Insomnia. Led performance measurement and cross-GPU re-evaluation.

### Task Distribution

| Member | Work | Issues / PRs | Folders |
| --- | --- | --- | --- |
| Toshini Agrawal | WS3 V3 Triton kernel, edge-case tests and L4 results; WS1 near-L2 rerun; W&B upload script and dashboard; WS9 V3 inside vLLM (plugin); WS10 issue author's kernel; WS11 energy per call; WS12 layer timeline | Issues [#32](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/issues/32), [#33](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/issues/33), [#34](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/issues/34), [#35](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/issues/35); PRs [#18](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/18), [#20](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/20), [#22](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/22), [#23](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/23), [#24](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/24), [#42](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/42), [#43](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/43) | `src/triton-v3/`, `src/vllm-v3-plugin/`, `src/kernel-studies/`, `scripts/wandb_upload.py` |
| Anisha Gupta | WS1 baseline benchmark and main L4 run, L2-crossover analysis; WS2 profiling results and roofline analysis; WS5 V0–V3 profiling code; WS6 default-path benchmark and corrected end-to-end estimate; cross-GPU analysis; result charts for #28, #29, #32, #33, #34 | Issues [#28](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/issues/28), [#29](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/issues/29); PRs [#14](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/14), [#16](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/16), [#17](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/17), [#19](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/19), [#38](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/38), [#39](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/39), [#41](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/41), [#47](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/47) | `src/baseline-benchmark/`, `src/gpu profling - bottleneck/results/`, `src/cross-gpu-tasks/` (profiling scripts), `src/vllm-default-norm/`, `src/cross-gpu-analysis/` |
| Akriti Agarwal | WS2 GPU profiling toolkit; WS4 vLLM evaluation toolkit and integration proposal; WS7 V1 fix (standalone V1 kernel with block-size and load-width knobs); WS8 fused FP8 comparison | Issues [#30](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/issues/30), [#31](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/issues/31); PRs [#8](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/8), [#12](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/12), [#13](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/13), [#21](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/21), [#37](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/37) (merged via [#44](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/44)) | `src/gpu profling - bottleneck/`, `src/vllm-evaluation/`, `src/cross-gpu-tasks/` (V1-fix and FP8 code) |
| Nrushad Joshi | WS4 end-to-end L4 results; alternative V3 run and summary scripts (merged in #22); cu129 Part 3 runs on the RTX A6000, L40S and L4; all cross-GPU runs: profiling on the L4 and A100, V1 fix and FP8 on the L4, L40S, A6000 and A100, A6000 fine token sweep, A100 Part 3 run; found the Insomnia counter block | Issue [#36](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/issues/36); PRs [#22](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/22) (co-author), [#26](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/26), [#45](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/pull/45) | `src/part4_results_20261122_004608/`, `src/triton-v3/results_*`, `src/cross-gpu-tasks/results/` |

Results in `src/cross-gpu-tasks/` come from the L4 (GCP), L40S and RTX A6000 (Insomnia) and A100 (Lambda), all run by Nrushad. The other results come from the L4.

### Contribution Statements

- **Toshini Agrawal:** Developed the V3 fused Triton kernel, tested edge cases, and benchmarked it on the L4. Repeated the WS1 experiments near the L2 cache threshold and integrated V3 into vLLM 0.34 through a custom plugin. Evaluated the impact of the plugin on throughput, latency, kernel counts, and perplexity. Also compared V3 with the issue author’s kernel, analyzed energy consumption per call and layer execution timelines, and set up the W&B dashboard. Led kernel optimization, end-to-end re-evaluation on the L4, and validation.
- **Anisha Gupta:** Established the WS1 performance baseline on the L4 and analyzed how performance changed around the L2 cache threshold. Conducted the WS2 profiling and roofline analysis to identify performance bottlenecks. Developed the Nsight Compute profiling scripts for V0–V3, benchmarked vLLM’s default normalization and quantization path, and revised the end-to-end performance estimate. Also analyzed results across GPUs and created the visualizations. Led baseline benchmarking, bottleneck identification, and interpretation of the results.
- **Akriti Agarwal:**  
Developed the GPU profiling toolkit used in WS2 and the vLLM evaluation toolkit, along with the integration proposal. 
Implemented a standalone version of vLLM’s fused V1 kernel incorporating two proposed improvements, 256 threads per block and 16-byte loads. 
Added FP8 output support and developed the corresponding benchmarking and reporting scripts. 
Led the development of measurement tools and formulated the hypothesis behind the V1 optimizations.


- **Nrushad Joshi:**
Contributed the WS4 end-to-end results on the L4 and developed alternative execution and summary scripts for V3. Ran the CUDA 12.9 Part 3 benchmarks on the RTX A6000, L40S, and L4, along with all cross-GPU experiments across the L4, L40S, RTX A6000, and A100. Conducted Nsight Compute profiling on the L4 and A100 and identified restrictions on GPU performance counters in Insomnia. Led performance measurement and cross-GPU re-evaluation.

---

## Submission Links

| Item | Link |
| --- | --- |
| GitHub repository | https://github.com/HPML-PROJECT/HPML-INT8-PROJECT |
| Experiment-tracking dashboard (public) | https://forge.coreweave.com/wandb/ta2828-columbia-university/hpml-int8/reports/Team-18-Fused-RMSNorm-INT8-in-vLLM--VmlldzoxODQ1MTc5NA |
| Final report | [`deliverables/Team18_HPML_Final_Report.pdf`](deliverables/) |
| Final presentation | [`deliverables/Team18_HPML_Final_Presentation.pptx`](deliverables/) |
| Blog post (bonus) | [Why a faster fused kernel was actually slower](https://medium.com/@akritiagarwal.official/why-a-faster-fused-kernel-was-actually-slower-2f06d0ef38c2) (Medium) |
| Reusable public artifact (bonus) | [Release v1.0](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/releases/tag/v1.0): vLLM V3 plugin and benchmarks, MIT License |

The report and presentation in `deliverables/` are the same files uploaded to CourseWorks.

---

## 1. Problem Statement

We study W8A8 inference in vLLM: INT8 weights, plus INT8 activations quantized per token at runtime. In this setup, every transformer layer runs **RMSNorm** and then **INT8 quantization** before the attention (QKV) projection and before the MLP gate/up projections. Both steps are small and limited by memory bandwidth. Fusing them into one kernel should remove the intermediate normalized tensor and cut global-memory traffic, while still producing the residual update, the INT8 output and the per-token scales.

vLLM currently has two problems here:

1. **No INT8 fusion.** vLLM's `torch.compile` fusion pass has RMSNorm + quant patterns for FP8 and NVFP4, but none for INT8. W8A8 INT8 models never get this fusion.
2. **The existing fused kernel is slower at prefill.** vLLM's fused CUDA kernel `rms_norm_dynamic_per_token_quant` beats the unfused pair at decode sizes. At prefill sizes it is up to **2× slower**: 48.6 µs vs. 24.6 µs at 4,096 tokens with hidden size 2048 on an RTX 4090 ([vLLM #60499](https://github.com/vllm-project/vllm/issues/60499)). The issue does not explain why; our findings below do.

This project takes a profile-first approach: reproduce the slowdown on an NVIDIA L4 GPU (Google Cloud), diagnose it with Nsight Compute, write our own fused Triton kernel, and bound the end-to-end gain in vLLM with Amdahl's Law. Kernel-level and end-to-end results are always reported separately.

### Implementations compared

| ID | Implementation |
|---|---|
| V0 | Unfused pair: `fused_add_rms_norm`, then `scaled_int8_quant` |
| V1 | vLLM's fused CUDA kernel (`rms_norm_dynamic_per_token_quant`) |
| V2 | The team's baseline Triton kernel (one row per program), built into `src/baseline-benchmark/bench_rmsnorm_int8.py`. The issue author's kernel ([AshrithaG/int8-linear](https://github.com/AshrithaG/int8-linear)) can be benchmarked in its place with `--v2-impl` |
| V3 | Our fused Triton kernel (WS3), in seven configurations: rows per program, warps per row, persistent grid |

---

## 2. Model and Setup

- **Hardware:** NVIDIA L4 on Google Cloud Platform (Ada, sm_89; 24 GB GDDR6, ~300 GB/s, 48 MB L2, 58 SMs, 72 W power limit). It has the same architecture as the RTX 4090 in vLLM #60499, so the kernel code paths match, but its memory bandwidth is about 3× lower. We therefore compare fused/unfused ratios and break-even token counts with the issue, not absolute µs. Roofline and %-of-peak figures use the L4's own peak bandwidth. The L4 is power-limited (72 W): at its 2040 MHz boost clock it hits the power cap under load, so clock locks at 2040 MHz do not hold. Runs log the SM clock and power; the steadiest timings come from a clock below the power limit (1200 MHz, used for WS3 and WS4). All variants are compared on the same GPU. Cross-GPU runs used the L40S and RTX A6000 (Columbia Insomnia) and an A100 40 GB (Lambda Cloud) on a separate stack: vLLM 0.23.0, PyTorch 2.11.0 (CUDA 12.9), Triton 3.6.0.
- **Software:** vLLM 0.34.0, PyTorch 2.14.0 (CUDA 13.0 build), Triton 3.8.0, Python 3.13; PyTorch Profiler, Nsight Systems 2025.6, Nsight Compute 2026.1. Results dashboard: [Weights & Biases](https://forge.coreweave.com/wandb/ta2828-columbia-university/hpml-int8/reports/Team-18-Fused-RMSNorm-INT8-in-vLLM--VmlldzoxODQ1MTc5NA), uploaded with `python scripts/wandb_upload.py`.
- **Models:** the Qwen3-1.7B W8A8 INT8 checkpoint used in vLLM #60499 ([`nytopop/Qwen3-1.7B.w8a8`](https://huggingface.co/nytopop/Qwen3-1.7B.w8a8)), so our results are directly comparable, and the BF16 model ([`Qwen/Qwen3-1.7B`](https://huggingface.co/Qwen/Qwen3-1.7B)) for the precision comparison.
- **Workloads:** offline, non-concurrent runs.
  - Prefill: 8 prompts of 512 tokens, and 1 prompt of 2,048 tokens.
  - Decode: batch sizes 1, 8 and 64, with 128-token prompts and 128 output tokens.
  - We make no claims about concurrent serving.
- **Accuracy:** WikiText-2 perplexity.
- **Changes from the upstream implementation:** no vLLM source files are modified. `src/vllm-v3-plugin/` is a vLLM plugin that, when `HPML_V3=1`, replaces the add + RMSNorm kernel and the INT8 quantization kernel before `qkv_proj` and `gate_up_proj` in each decoder layer with one Triton kernel (V3).
- **Dataset:** WikiText-2 (perplexity), loaded through Hugging Face `datasets`; not committed.

---

## 3. Baseline, Bottleneck and Optimizations

- **Baseline:** stock vLLM 0.34 with `torch.compile` and CUDA graphs, W8A8 Qwen3-1.7B on the L4: prefill 8×512 at 20,570 tok/s; decode 10.72 / 11.66 / 19.31 ms per token at batch 1 / 8 / 64.
- **Bottleneck:** RMSNorm and INT8 quantization are both small and limited by memory bandwidth. vLLM's fused kernel (V1) is slow for a different reason: execution overhead, not memory traffic (Finding 2 below). Where V1 is slow, it executes 2.3× V0's instructions, uses half-width loads, runs 1024-thread blocks and stalls at block-wide barriers.

| Hypothesis | Optimization | Predicted effect | Measured effect |
| --- | --- | --- | --- |
| Fusing RMSNorm and INT8 quantization into one kernel removes the intermediate normalized tensor and cuts global-memory traffic; a plain Triton kernel avoids V1's execution overhead | V3 fused add + RMSNorm + INT8 quantization inside vLLM (`src/vllm-v3-plugin/`) | prefill 8×512: +2.1% to +6.0% (from `src/vllm-default-norm/`) | prefill 8×512: +1.7%; 1×2048: +2.0%; decode b1/b8/b64: +1.2% / +1.5% / +0.2% |

### Findings (NVIDIA L4, midpoint)

Kernel numbers are BF16 with residual add and a warm L2 unless stated.

**1. The fused kernel is slow only while its data sits in L2.** V1 takes 2.1–2.3× as long as V0 at H = 2048, T = 1024–2048. Once the working set (about 5 bytes × T × H) passes the L4's 48 MB L2, V1 is faster (0.62–0.69× V0's time), and with a cold L2 it is never meaningfully slower. This reproduces the issue's 2× slowdown, but as a cache effect at medium token counts, not a large-token problem. A 200-sample rerun kept 31 of 32 ratios on the same side of 1. ([WS1](src/baseline-benchmark/results/l4_20261121/README.md), [rerun](src/baseline-benchmark/results/l4_nearL2/README.md))

![V1/V0 time vs. working set](src/baseline-benchmark/results/l4_20261121/plots/l2_crossover.png)

**2. The cause is execution overhead, not memory traffic.** Where V1 is slow, it moves about 35% fewer bytes than V0, but it executes 2.3× the instructions, uses half-width loads (~8 B vs. 16 B per thread), runs 1024-thread blocks that cap occupancy at 66.7%, and stalls mostly at block-wide barriers. On the roofline, V1 reaches 20–31% of the L2 bandwidth where V0 reaches 73–93%. ([WS2](<src/gpu profling - bottleneck/results/l4_20261121/README.md>))

**3. A plain Triton kernel avoids the problem; our tuning did not improve on it.** V3 is 1.3–2.0× faster than V0 and up to 5.3× faster than V1, and passed 880/880 correctness and 364/364 edge-case checks. It matches the baseline Triton kernel V2 but does not beat it. The fixes the WS2 profile suggested (fewer warps per row, several rows per program, a persistent grid) make Triton 5–25% slower. ([WS3](src/triton-v3/results/l4_part3/README.md))

**4. End to end, fusion can gain only a few percent.** In vLLM 0.34.0 with Qwen3-1.7B W8A8, INT8 GEMMs take 74–91% of GPU time. The RMSNorm → quant pairs a fused kernel can replace are 7.6% of prefill time and 2.1–2.9% of decode time. With V3's measured kernel speedups, that gives about **1.7–3.9% (prefill)** and **0.7–1.4% (decode)**; even a fused region that took zero time would give at most 8.2% and 3.0%. vLLM also still launches 112 separate INT8 quant kernels per prefill, because its fusion pass has no INT8 pattern. ([WS4](src/part4_results_20261122_004608/README.md))

![Time breakdown and Amdahl bound](src/part4_results_20261122_004608/plots/time_breakdown_amdahl.png)

**5. W8A8 itself pays off.** W8A8 is 1.30–1.34× faster than BF16 at prefill and 1.20–1.42× at decode. WikiText-2 perplexity is 16.40 (W8A8) vs. 16.70 (BF16); see the caveats.

### Hypotheses from the proposal

| Hypothesis | Verdict |
|---|---|
| **H1:** at large token counts, the fused kernel is limited by how it moves data | **Contradicted as stated.** It is slow at medium token counts with a warm L2, and faster at large ones. The cause is instructions, narrow loads, occupancy and barriers. |
| **H2:** whether the intermediate tensor stays in L2 shifts the break-even point | **Supported on three GPUs.** On the A6000 (6 MiB L2), L4 (48 MiB) and L40S (96 MiB), the slowdown ends at a working set of 0.6-2.0x the L2 size; `L2 / (5 x H)` predicts the crossover to within about 2x (measured / predicted 0.62-1.97; 4 of 6 predictions fall inside the measured bracket). The A100 is not in this analysis, which covers the A6000, L4 and L40S only. ([cross-GPU analysis](src/cross-gpu-analysis/README.md)) |
| **H3:** break-even points depend on the GPU architecture | **Supported.** The crossover moves 6-9x in tokens from the A6000 to the L40S (1,208 to 10,622 tokens at H=2048), and the worst slowdown grows from 1.75x to 2.15x. ([cross-GPU analysis](src/cross-gpu-analysis/README.md)) |
| **H4:** end-to-end gains are much smaller than kernel gains | **Supported.** Kernel gains of 1.5–2× shrink to a few percent end to end. |

**Cross-GPU scope.** The crossover analysis (H2 and H3, and the cross-GPU analysis README) covers three GPUs only: the RTX A6000, L4 and L40S, all on the cu129 stack. The A100 is not part of it. Its results are in three places, one per experiment: the V0-V3 kernel benchmark in `src/triton-v3/results_a100/`; the V1 fix and fused FP8 in `src/cross-gpu-tasks/results/a100_v1fix_fp8/`; and the V0-V3 Nsight Compute profile in `src/cross-gpu-tasks/results/a100_ncu/`. Raw archives are in `src/cross-gpu-tasks/`. The A100 runs were made by Nrushad on Lambda Cloud.

**Caveats:** V2 is our built-in Triton kernel; the issue author's kernel was benchmarked later ([kernel studies](src/kernel-studies/README.md)). The WS1 timings ran at 2040 MHz, where the L4 hits its power cap; WS3 and WS4 used a 1200 MHz lock. W8A8 perplexity (16.40) is lower than BF16 (16.70); both checkpoints come from the same model (the W8A8 one is quantized from Qwen/Qwen3-1.7B), so the 1.8% difference is not a model mismatch; it may come from the quantization calibration data. We report both values and make no accuracy-gain claim. The end-to-end gains above are the midpoint's Amdahl estimates; the gains measured with V3 inside vLLM are under [Since the midpoint](#since-the-midpoint).

---

## 4. Results Summary

| Metric | Baseline | Optimized | Change | Source (run or file) |
| --- | --- | --- | --- | --- |
| Perplexity (WikiText-2) | 16.40 | 16.41 | +0.08% | `src/vllm-v3-plugin/results/l4/summary.md` |
| Prefill throughput, 8×512 | 20,570 tok/s | 20,919 tok/s | +1.7% | `src/vllm-v3-plugin/results/l4/summary.md` |
| Prefill throughput, 1×2048 | 18,906 tok/s | 19,292 tok/s | +2.0% | `src/vllm-v3-plugin/results/l4/summary.md` |
| Decode latency, batch 1 | 10.72 ms/tok | 10.59 ms/tok | +1.2% | `src/vllm-v3-plugin/results/l4/summary.md` |
| Decode latency, batch 8 | 11.66 ms/tok | 11.49 ms/tok | +1.5% | `src/vllm-v3-plugin/results/l4/summary.md` |
| Decode latency, batch 64 | 19.31 ms/tok | 19.28 ms/tok | +0.2% | `src/vllm-v3-plugin/results/l4/summary.md` |
| INT8 quantization launches per prefill pass | 112 | 56 | −50% | `src/vllm-v3-plugin/results/l4/summary.md` |

**Measurement method:** end-to-end numbers come from the `src/vllm-evaluation` benchmark on the L4 at a locked 1200 MHz SM clock, 5 repeats per setting (median reported; repeat-to-repeat noise at most 0.10% for prefill and 0.04% for decode).

We follow a **benchmark → profile → change → re-benchmark** loop and change one thing at a time.

**Kernel-level and end-to-end numbers are always reported and labeled separately.** A kernel speedup is never presented as an end-to-end speedup.

### Timing protocols (reported separately)

- **Warm cache:** median time over CUDA-graph replays after warm-up.
- **Cold cache:** before every call, write a buffer of at least 8 × L2 (384 MB on the L4) to evict L2, then time that single call. The eviction is outside the timed region. In Nsight Compute, cold means `--cache-control all` (caches flushed before each replay pass).

We confirm cache state with measured L2 hit rates and DRAM traffic rather than inferring it from buffer sizes.


**Headline result (one sentence):** As a plugin, V3 speeds up Qwen3-1.7B W8A8 on the L4 by 1.7% at prefill (8 x 512 tokens) and 0.2-1.5% at decode, with perplexity unchanged (16.40 to 16.41).

![Measured end-to-end gain next to the estimate](src/vllm-v3-plugin/results/l4/measured_vs_estimate.png)

---

## 5. Repository Structure

```
.
├── README.md                 project overview and guide (this file)
├── LICENSE                   MIT license
├── requirements.txt          pinned L4 stack (vLLM 0.34, torch 2.14+cu130)
├── configs/                  one config per reported experiment (study folder, run script, clock, shapes)
├── scripts/                  run.sh <config>, run_baseline.sh, run_optimized.sh, quickstart.sh,
│                             regenerate_no_gpu.sh, wandb_upload.py, insomnia/part3.sbatch
├── src/                      code and archived results, one folder per study:
│   ├── baseline-benchmark/              WS1: baseline benchmark of V0/V1/V2
│   ├── gpu profling - bottleneck/       WS2: Nsight Compute / Systems profiling
│   ├── triton-v3/                       WS3: our fused Triton kernel V3
│   ├── vllm-evaluation/                 WS4: end-to-end vLLM evaluation code and integration proposal
│   ├── part4_results_20261122_004608/   WS4: end-to-end results on the L4
│   ├── vllm-default-norm/               vLLM's default norm + quant path and the corrected end-to-end estimate
│   ├── vllm-v3-plugin/                  V3 inside vLLM as a plugin, with measured end-to-end gains
│   ├── kernel-studies/                  the issue author's kernel vs ours, energy per call, one-layer timeline
│   ├── cross-gpu-analysis/              where V1's slow zone ends on three GPUs
│   └── cross-gpu-tasks/                 profiling V0-V3, the V1 fix and fused FP8 on several GPUs
└── deliverables/             final report PDF and presentation
```

Every reported experiment has a config in `configs/` and runs with `bash scripts/run.sh configs/<name>.env` (`QUICK=1` for a smoke test). Each study folder under `src/` holds its own code, run script and README; finished runs are archived in its `results/` folder (WS4's in `src/part4_results_20261122_004608/`), and outputs of new runs are gitignored.

| Config | Experiment |
|---|---|
| `kernel_baseline_l4.env`, `kernel_baseline_nearL2_l4.env` | V0/V1/V2 kernel benchmark, and the 200-sample rerun near the L2 crossover |
| `profiling_l4.env` | Nsight profiling of V0/V1/V2 |
| `v3_kernel_l4.env` | V3 configs against V0/V1/V2 |
| `vllm_end_to_end_l4.env` | W8A8 vs BF16 in vLLM: throughput, perplexity, time breakdown |
| `default_path_l4.env` | vLLM's default norm + quant path and the corrected estimate |
| `v3_plugin_l4.env` | V3 inside vLLM, off vs on (headline result) |
| `kernel_studies_l4.env`, `energy_900mhz_l4.env` | issue author's kernel, energy per call (1200 and 900 MHz), layer timeline |
| `cross_gpu_l4.env`, `cross_gpu_a6000.env`, `cross_gpu_l40s.env`, `cross_gpu_any.env` | profiling V0-V3, V1 fix and FP8 on the L4, A6000, L40S and other GPUs (A100) |

### Where to start

| If you want to… | Read or run |
|---|---|
| Understand the problem and what we found | [Problem statement](#1-problem-statement), [Findings](#findings-nvidia-l4-midpoint), [Since the midpoint](#since-the-midpoint), [Next steps](#next-steps) below |
| See the kernel-level numbers | [WS1 main-run write-up](src/baseline-benchmark/results/l4_20261121/README.md) |
| See why V1 is slow | [WS2 bottleneck analysis](<src/gpu profling - bottleneck/results/l4_20261121/README.md>) |
| See our fused kernel (V3) results | [WS3 findings](src/triton-v3/results/l4_part3/README.md) |
| See the end-to-end results | [WS4 findings](src/part4_results_20261122_004608/README.md) |
| See V3 inside vLLM | [plugin README](src/vllm-v3-plugin/README.md); the estimate it is compared with is in [vllm-default-norm](src/vllm-default-norm/results/l4/README.md) |
| Compare with the issue author's kernel, energy and the layer timeline | [kernel studies](src/kernel-studies/README.md) |
| See results across GPUs | [cross-GPU analysis](src/cross-gpu-analysis/README.md), [profiling, V1 fix and FP8](src/cross-gpu-tasks/README.md) |
| Rerun the V3 benchmark | `cd src/triton-v3 && bash run_part3_l4.sh` (`QUICK=1` for a smoke test; see its [README](src/triton-v3/README.md)) |
| Rerun the kernel benchmark | `cd src/baseline-benchmark && VLLM_VERSION=0.34.0 bash run_l4.sh` (`--quick` for a smoke test; see its [README](src/baseline-benchmark/README.md)) |
| Rerun the profiling | `cd "src/gpu profling - bottleneck" && bash run_l4_vm.sh` (see its [README](<src/gpu profling - bottleneck/README.md>)) |
| Run the end-to-end evaluation | `cd src/vllm-evaluation && bash run_l4_vm.sh` (`QUICK=1` for a smoke test; reuses the Part 1 venv. See its [README](src/vllm-evaluation/README.md)) |
| Regenerate plots from committed data (no GPU) | `python src/baseline-benchmark/plot_l2_crossover.py src/baseline-benchmark/results/l4_20261121`, `python "src/gpu profling - bottleneck/analysis/make_plots.py"`, `python "src/gpu profling - bottleneck/analysis/make_roofline.py"`, `python src/triton-v3/plot_results.py src/triton-v3/results/l4_part3/bench_results.csv`, `cd src/vllm-evaluation && python -m vllm_eval.reporting.make_plots ../part4_results_20261122_004608/results` |

---

## 6. How to Reproduce

### 6.1 Environment

```bash
git clone https://github.com/HPML-PROJECT/HPML-INT8-PROJECT.git
cd HPML-INT8-PROJECT
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # L4 stack
# cross-GPU stack instead: pip install -r src/vllm-evaluation/requirements-l40s-cu129.txt --extra-index-url https://download.pytorch.org/whl/cu129
```

**Requirements:** Python 3.13, CUDA 13.0 (L4 stack) or 12.9 (cross-GPU stack), NVIDIA GPU with at least 24 GB memory; root access to lock the SM clock.

### 6.2 Data

The model checkpoints and WikiText-2 are downloaded from Hugging Face on first use; nothing is committed.

### 6.3 Baseline and Optimized Runs

```bash
export VENV=$PWD/.venv              # the environment from 6.1
bash scripts/run_baseline.sh        # vLLM with its own kernels (V3 off): profile, throughput, perplexity
bash scripts/run_optimized.sh       # V3 on: correctness checks, profile, throughput, perplexity, off/on summary
```

The plugin is switched with `HPML_V3=0/1`; both runs use the same installation. Any other experiment: `bash scripts/run.sh configs/<name>.env` (Section 5).

### 6.4 Evaluation

Perplexity is measured inside both runs above (`ppl_off`, `ppl_on`). Kernel correctness (880 checks, 364 edge cases): `bash scripts/run.sh configs/v3_kernel_l4.env`.

### 6.5 Profiling

```bash
ONLY="profile_off profile_on" bash scripts/run.sh configs/v3_plugin_l4.env   # PyTorch profiler traces in src/vllm-v3-plugin/results/l4/{off,on}/traces/
bash scripts/run.sh configs/cross_gpu_l4.env                                 # Nsight Compute profiles of V0-V3
```

Open the traces in https://ui.perfetto.dev.

### 6.6 Quickstart: Headline Result

```bash
bash scripts/quickstart.sh                       # no GPU: rebuilds the off/on table from the committed results
VENV=$PWD/.venv bash scripts/quickstart.sh --gpu  # L4: reruns it (about 20 minutes; QUICK=1 for a smoke test)
bash scripts/regenerate_no_gpu.sh                # no GPU: rebuilds every summary and plot from the committed results
```

**Checkpoints:** not needed (public Hugging Face checkpoints).

### Running on the L4 VM

1. Create a Google Cloud `g2-standard-*` VM (one L4) from a Deep Learning VM image with CUDA, and at least 100 GB of disk.
2. `git clone` this repository on the VM, so the shell scripts keep their Linux line endings.
3. Each study folder's README under `src/` has the exact setup. The kernel benchmark and the profiling share one vLLM environment; profiling also needs Nsight Compute and Nsight Systems and permission to read GPU counters (run with `sudo`, or set `NVreg_RestrictProfilingToAdminUsers=0`).
4. Stop the VM when done; a stopped VM only costs its disk.

---

## 7. Experiment Tracking

- **Dashboard:** https://forge.coreweave.com/wandb/ta2828-columbia-university/hpml-int8/reports/Team-18-Fused-RMSNorm-INT8-in-vLLM--VmlldzoxODQ1MTc5NA
- **Platform:** Weights & Biases
- **Run tags:** every run is tagged `baseline`, `optimized` or `analysis`. `baseline` marks the reference runs, `optimized` marks runs of our V3 kernel (`ws3-v3-L4` and the headline `ws9-v3-plugin-on-L4`), and `analysis` marks comparison and profiling runs that set several variants side by side (energy, layer timeline, cross-GPU and the `part3-cu129-*` runs). Each run also carries its study (`kernel`, `end-to-end`, `profiling`, `energy`, `cross-gpu`) and its GPU (`L4`, `L40S`, `RTX A6000`, `A100-SXM4-40GB`). The headline baseline is `ws9-v3-plugin-off-L4`. Its perplexity (16.40) is logged from the WS4 run (`src/part4_results_20261122_004608/results/ppl_w8a8.json`, same model and evaluation windows), since the off setting did not measure its own.
- **Report or saved view:** [Team 18: Fused RMSNorm + INT8 in vLLM](https://forge.coreweave.com/wandb/ta2828-columbia-university/hpml-int8/reports/Team-18-Fused-RMSNorm-INT8-in-vLLM--VmlldzoxODQ1MTc5NA)

**Experiment-tracking notes.** This is an inference-only project, so there are no training or validation curves. Runs were uploaded to W&B from saved benchmark results rather than logged live, so W&B did not record live GPU-utilization or memory traces. The system metrics we do log are: throughput (tokens/s), effective memory bandwidth (GB/s), SM clock, power and power-cap share, energy per call (NVML), and, from Nsight Compute, achieved occupancy and DRAM traffic. Runs are tagged baseline, optimized and analysis for comparison.

### Metrics

Saved as CSV and JSON in each workstream's `results/` folder, and on the [Weights & Biases dashboard](https://forge.coreweave.com/wandb/ta2828-columbia-university/hpml-int8/reports/Team-18-Fused-RMSNorm-INT8-in-vLLM--VmlldzoxODQ1MTc5NA):


- Time per call (µs)
- Three bandwidth figures, kept separate:
  - minimum required bytes ÷ time (input, residual in and out, norm weights, INT8 output, scales)
  - actual DRAM bytes ÷ time
  - L2 traffic and hit rate
- Occupancy and warp-stall reasons (Nsight Compute)
- Prefill tokens/s and time per output token
- INT8 mismatch rate and WikiText-2 perplexity
- BF16 vs. W8A8 INT8 inference speed and perplexity, and fusion speedups measured against the unfused INT8 baseline

---

## 8. Correctness, Trade-offs and Observations

**Correctness or quality check:** Every kernel is compared with an FP32 reference on the same inputs. INT8 rounding and clamping differ slightly between implementations, so we check scales and dequantized error, not only the INT8 codes. Results: V3 passed 880/880 correctness and 364/364 edge-case checks; every benchmark in `src/vllm-default-norm/` (198/198), `src/kernel-studies/` (544/544) and `src/cross-gpu-tasks/` passed; the plugin self-test (`src/vllm-v3-plugin/selftest_op.py`) also checks `torch.compile` and CUDA-graph replay. End to end, WikiText-2 perplexity is 16.40 with the plugin off and 16.41 with it on.

- **Pass criterion:** the dequantized error must be at most 2.5 INT8 steps. V3's worst case was 1.38 steps (V0: 1.42).
- **Trade-offs:** V3 works only for Qwen3 W8A8 at TP=1. With a cold L2 it is slower than vLLM's default path at 256-1,024 tokens. Generated text can differ after a few tokens, although perplexity is unchanged.
- **What did not work:** tuning V3 beyond V2 made Triton 5-25% slower. Wider loads alone did not change the result, and occupancy alone did not explain the V1 slowdown (the A100 is still slow).

### Since the midpoint

- **V3 inside vLLM.** As a plugin, V3 speeds up Qwen3-1.7B W8A8 on the L4 by 1.7% at prefill (8 x 512 tokens) and 0.2-1.5% at decode, with perplexity unchanged (16.40 to 16.41). Quantization launches per prefill pass drop from 112 to 56. ([plugin](src/vllm-v3-plugin/README.md))
- **The right baseline for that gain.** The compiled model does not run V0: it runs an Inductor norm kernel, then vLLM's quant. With a warm cache that path is 1.2-2.4x slower than V0 up to 4,096 tokens, so the corrected estimate is +2.1% to +6.0% at prefill. The measured +1.7% lands just under it, because inside the model the norm's input has already left the L2 cache. ([default path](src/vllm-default-norm/results/l4/README.md))
- **Why V2 and V3 avoid V1's slowness.** Profiled on the L4 with Nsight Compute (warm L2, H = 2048): V1 runs 2.6x V0's instructions, moves 254 bytes per load instruction, and stalls at barriers in its 1024-thread blocks. V2 and V3 run 0.83-0.88x V0's instructions and move 512 bytes per load. The A100 profile shows the same pattern. ([profiling](src/cross-gpu-tasks/README.md))
- **Fixing V1.** A copy of vLLM's fused kernel with 256-thread blocks and 16-byte loads is no slower than V0 wherever the original is slow, on all four GPUs. Fused FP8 shares V1's code and is slow in the same places. ([V1 fix and FP8](src/cross-gpu-tasks/README.md))
- **The issue author's kernel, energy and timeline.** V3 matches the issue author's Triton kernel (0.94-1.07x its time with a warm cache, 1.00-1.14x with a cold cache) and uses 29-59% less energy per call than V0. One decoder layer goes from 15 kernels to 13. ([kernel studies](src/kernel-studies/README.md))

![Layer timeline before and after V3](src/kernel-studies/results/layer_timeline/timeline_layer14.png)

### Challenges

- **Numerical correctness:** INT8 rounding and clamping differ slightly between implementations (the issue saw 0.2–1.1% of values differ by ≤2 steps). One INT8 step also means a different real error for each token, depending on its scale. So we check scales and dequantized error, not only the INT8 codes.
- **Fair baselines:** Every implementation must do identical work: same inputs, residual update, INT8 output, scales and in-place behavior. In-place kernels need fresh inputs on every call, which can bias timings, so we re-validate the issue's timing method instead of reusing it.
- **Cache-aware timing:** Repeated calls on the same input keep data in L2 (the L4's 48 MB L2 can hold a whole 16 MB activation), which inflates bandwidth. Flushing L2 inside CUDA-graph replay would distort the workload, so we use the two separate timing protocols above.
- **Integration:** vLLM has no INT8 fusion pattern, so end-to-end runs require patching the model's norm-to-linear path. We integrated V3 as a vLLM plugin (`src/vllm-v3-plugin/`) that patches the Qwen3 decoder layers; no vLLM source files are modified.

### Limits of this study

Results cover one operation, one serving system, one main model and four NVIDIA GPUs (L4, L40S, RTX A6000, A100), with end-to-end results on the L4 only. Related vLLM work ([#60224](https://github.com/vllm-project/vllm/pull/60224), [#45364](https://github.com/vllm-project/vllm/pull/45364)) and a similar planned kernel ([TileOPs #2392](https://github.com/tile-ai/TileOPs/issues/2392)) may change the baseline. End-to-end gains are small (at most ~8% on this model and GPU). The diagnosis stands even if our kernel does not win.

### Next steps

- **Add V3 to vLLM's fusion pass** as an INT8 pattern, instead of a plugin that patches the model ([integration proposal](src/vllm-evaluation/INTEGRATION_PROPOSAL.md)).
- **Profile on a small-L2 GPU.** The V0-V3 profiles cover the L4 and the A100. The A6000 (6 MB L2) is missing because Insomnia does not let users read GPU performance counters, so Nsight Compute fails there (`ERR_NVGPUCTRPERM`); it needs a node with counter access or root, such as a rented A6000.
- **Explain the bimodal Triton timings** at 16 MB activations.

---

## 9. AI Use Disclosure

**Did your team use any AI tool in this project?**

- [ ] No, we did not use any AI tool.
- [x] Yes, as described below.

| Tool | What we used it for | Files or sections affected | How we checked the result |
| --- | --- | --- | --- |
| Claude (Anthropic) |Assisted with debugging the vLLM plugin, profiling and benchmark scripts, debugging frontend code and resolving layout and chart-rendering issues, and cross-GPU job scripts. Helped polish team-drafted README sections and presentation slides and assisted with pull request setup. No AI-generated profiling interpretations, performance reasoning, or written analysis were used.| `src/gpu profling - bottleneck/`, `scripts/build_dashboard.py`,`src/cross-gpu-tasks/results/`, `scripts/wandb_upload.py`, README sections 7 and 8, final presentation | Ran scripts on the GPUs ; self-test, correctness checks and perplexity evaluations and verified summaries, wording and numbers against the raw result files and the README |

By submitting, the team confirms that the analysis, interpretations, and conclusions are our own and that all AI assistance is disclosed above.

---

## 10. License and Citation

Released under the MIT License. See [`LICENSE`](LICENSE).

```bibtex
@misc{team18_2026hpml,
  title  = {Why Is Fused RMSNorm + INT8 Quantization Slow?},
  author = {Agrawal, Toshini and Gupta, Anisha and Agarwal, Akriti and Joshi, Nrushad},
  year   = {2026},
  note   = {HPML Fall 2026 Final Project, Columbia University},
  url    = {https://github.com/HPML-PROJECT/HPML-INT8-PROJECT}
}
```

### Reusable public artifact

[Release v1.0](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/releases/tag/v1.0) publishes the project under the MIT License:

- **Library:** `hpml-v3-plugin`, a pip-installable vLLM 0.34 plugin that runs the fused V3 kernel in Qwen3 W8A8 INT8 models ([usage](src/vllm-v3-plugin/README.md#install-and-use)).
- **Benchmarks:** the warm/cold-L2 kernel benchmarks, cross-GPU runs, Nsight Compute profiling scripts and end-to-end vLLM evaluation in `src/`.

```bash
pip install "git+https://github.com/HPML-PROJECT/HPML-INT8-PROJECT@v1.0#subdirectory=src/vllm-v3-plugin"
HPML_V3=1 vllm serve nytopop/Qwen3-1.7B.w8a8
```

The pip install works anywhere; serving needs Linux with an NVIDIA GPU, as vLLM itself does. The commands are for bash; in PowerShell set the variable with `$env:HPML_V3 = "1"`.

### Key references

- vLLM Issue [#60499](https://github.com/vllm-project/vllm/issues/60499): RMSNorm and INT8 quant are never fused for W8A8 models; the fused kernel is up to 2× slower at prefill (sm_89)
- vLLM [fusion `torch.compile` passes](https://docs.vllm.ai/en/latest/design/fusions/)
- vLLM PRs [#26234](https://github.com/vllm-project/vllm/pull/26234) (vectorized RMSNorm variance read), [#38026](https://github.com/vllm-project/vllm/pull/38026) (Inductor quant fusion), [#45364](https://github.com/vllm-project/vllm/pull/45364) (manual RMSNorm-quant fusion), [#60224](https://github.com/vllm-project/vllm/pull/60224) (vectorized RMSNorm-quant kernel)
- [AshrithaG/int8-linear](https://github.com/AshrithaG/int8-linear): Triton W8A8 INT8 kernels benchmarked against vLLM
- Zhang & Sennrich, *Root Mean Square Layer Normalization*, NeurIPS 2019
- Xiao et al., *SmoothQuant*, ICML 2023
- Dettmers et al., *LLM.int8()*, NeurIPS 2022
- Yao et al., *ZeroQuant*, NeurIPS 2022
- Ivanov et al., *Data Movement Is All You Need*, MLSys 2021
- Lin et al., *QServe*, MLSys 2025
- Kwon et al., *PagedAttention (vLLM)*, SOSP 2023
- Tillet et al., *Triton*, MAPL 2019
- Williams et al., *Roofline*, CACM 2009

**Contact:** open a GitHub Issue or email ta2828@columbia.edu
