# vllm-v3-plugin

A vLLM plugin that runs the V3 Triton kernel (residual add + RMSNorm + dynamic per-token INT8 quantization in one
kernel) inside vLLM 0.34 for the W8A8 INT8 Qwen3 model, and the scripts that measure its end-to-end effect with the
`vllm-evaluation` tools.

## What the plugin changes

Enabled with `HPML_V3=1`; without it vLLM runs unmodified, so both settings use the same installation.

| Per decoder layer | Stock vLLM 0.34 (compiled) | With the plugin |
|---|---|---|
| Before `qkv_proj` | Inductor add + RMSNorm kernel, then `dynamic_scaled_int8_quant` | V3 |
| Before `gate_up_proj` | same | V3 |
| `qkv_proj`, `gate_up_proj` GEMM | `cutlass_scaled_mm` | `cutlass_scaled_mm` on V3's INT8 output and scales |
| `o_proj`, `down_proj` | own quantization + GEMM | unchanged |

V3 is registered as two functional PyTorch custom ops (`torch.ops.hpml.*`). The plugin wraps the forwards of
`Qwen3DecoderLayer`, `Qwen3Attention` and `Qwen2MLP`: a layer takes the V3 path only if both linear layers use
compressed-tensors W8A8 INT8 with dynamic symmetric per-token input quantization and the CUTLASS INT8 GEMM. Every
other layer and model calls vLLM's original forward, and the plugin does nothing on vLLM versions other than 0.34.
The kernel is the Part 3 V3 kernel (config `r1w8`), except that the updated residual is written to a separate buffer.

## Install and use

The plugin is self-contained and released under the MIT License (see [`LICENSE`](../../LICENSE)). It needs vLLM
0.34 and the Qwen3 W8A8 INT8 model; no checkout of this repository is required.

```bash
pip install "git+https://github.com/HPML-PROJECT/HPML-INT8-PROJECT#subdirectory=src/vllm-v3-plugin"
HPML_V3=1 vllm serve nytopop/Qwen3-1.7B.w8a8
```

The pip install works anywhere; serving needs Linux with an NVIDIA GPU, as vLLM itself does. The commands are for bash; in PowerShell set the variable with `$env:HPML_V3 = "1"`.

From Python, set the variable before vLLM starts:

```python
import os
os.environ["HPML_V3"] = "1"
from vllm import LLM
llm = LLM("nytopop/Qwen3-1.7B.w8a8")
```

vLLM loads the plugin automatically through its `vllm.general_plugins` entry point. The log line
`[hpml_v3] V3 fused add+RMSNorm+INT8 quant ENABLED` confirms it is active. `HPML_V3_CONFIG` selects another V3
configuration (default `r1w8`). Without `HPML_V3=1`, vLLM runs unmodified.

## Running (L4, vLLM 0.34, torch 2.14+cu130, SM clock 1200 MHz)

This folder sits in `src/`, next to `triton-v3/`, `vllm-evaluation/` and `vllm-default-norm/`, which it uses.

```bash
ONLY="selftest smoke" bash run_l4.sh   # checks (~10 min)
bash run_l4.sh                         # full measurement
```

Options: `VENV=<env>`, `QUICK=1` (short runs), `FORCE=1` (redo finished steps), `PPL_OFF=1` (also measure
perplexity with the plugin off). Results and logs are written to `results/l4/`.

| Step | Description |
|---|---|
| `selftest` | V3 op vs the FP32 reference and vLLM's unfused path; `torch.compile`; CUDA-graph replay |
| `smoke` | model loads with the plugin off and on (eager and CUDA graphs); passes if V3 is active on every decoder layer |
| `profile_off`, `profile_on` | profiler: prefill 8×512, decode batch 1/8/64 (traces kept for the layer timeline) |
| `bench_off`, `bench_on` | throughput and latency benchmark (5 repeats) |
| `ppl_on` | WikiText-2 perplexity |
| `summary` | `results/l4/summary.md`: measured gain vs the estimate from `vllm-default-norm` and the Amdahl bound |

All runs set `VLLM_DISABLE_COMPILE_CACHE=1`.

## Results (L4, `results/l4/summary.md`)

| | Measured gain | Estimated range |
|---|---|---|
| Prefill 8×512 | +1.7% | +2.1% to +6.0% |
| Prefill 1×2048 | +2.0% | — |
| Decode batch 1 / 8 / 64 | +1.2% / +1.5% / +0.2% | inside the estimated range for each |

Chart: [results/l4/measured_vs_estimate.png](results/l4/measured_vs_estimate.png), drawn by `python plot_gain.py`
without a GPU.

INT8 quantization launches per prefill pass drop from 112 to 56, and perplexity is unchanged (16.40 → 16.41).
Repeat-to-repeat noise is at most 0.10% (prefill) and 0.04% (decode), so every gain is above noise.

At prefill the measured gain lands just under the estimated range. The profile explains it: inside the model V3 is
1.35× faster per call than vLLM's default path, which is the estimate's cold-cache value (1.38×), not its warm-cache
value. The norm's input has already left the L2 cache by the time it runs, so the low end of the range is the
realistic one. At decode the in-model speed-up lies between the cold- and warm-cache values.

The profiler traces (about 200 MB) are not stored in the repository.

## Limitations

- Qwen3 with compressed-tensors W8A8 INT8 (CUTLASS) only; tested with tensor parallel size 1.
- V3 rounds slightly differently from vLLM's kernels, so greedy outputs can diverge after a few tokens (stock
  vLLM's eager and compiled modes diverge in the same way); perplexity is the accuracy measure.
