# The norm + quant path vLLM runs by default ([#29](https://github.com/HPML-PROJECT/HPML-INT8-PROJECT/issues/29))

Our midpoint estimate of the end-to-end gain compared V3 with V0 (vLLM's CUDA norm, then its CUDA quant). The compiled
model does not run V0. Inductor compiles vLLM's PyTorch norm into a Triton kernel, and vLLM's CUDA INT8 quant runs
after it. That is the path V3 replaces once it is inside vLLM. This benchmark times it at every size and redoes the estimate.

## What runs

`bench_default_path.py` uses the Part 3 harness: same inputs, FP32 reference, BF16 tolerances, CUDA-graph timing and cold
flush.

| Name | What it is |
|---|---|
| `IND` | vLLM's default path, rebuilt. `torch.compile` of vLLM 0.34's own `fused_add_rms_norm` (from `vllm.ir`), then `torch.ops._C.dynamic_scaled_int8_quant` in the same compiled region. The token dimension is dynamic, as in vLLM, and the first call uses 8,192 tokens because vLLM's start-up run tunes the kernel at that size |
| `IND_s` | The same, compiled for each exact shape. Shows what the dynamic shape costs |
| `V0`, `V1` | vLLM's CUDA kernels: the unfused pair and the fused kernel |
| `V3_*` | Our Triton kernel, all 7 configs |

Sizes: T = 1, 8 and 64 (the model's decode batches), then 256 to 16,384 (4,096 is the profiled prefill). H = 2048
(Qwen3-1.7B) and 4096. Warm and cold cache.

`summarize_default_path.py` reads the results and the Part 4 profiles and writes `summary.md` and `amdahl.json`.
It reports V3 two ways: the best config at each size, which is an upper bound, and one fixed config (`r1w8`), because
the plugin runs only one. If the plugin uses a different config, re-run it with `--v3-fixed <config>`.

`plot_default_path.py` draws `default_path_vs_v0_v3.png` from the same results, without a GPU.

## Run (L4 VM, the Part 4 stack: vLLM 0.34, torch 2.14+cu130, 1200 MHz)
```bash
cd ~/HPML-INT8-PROJECT/src/vllm-default-norm
QUICK=1 bash run_l4.sh     # about 5 min
bash run_l4.sh             # 20-30 min, writes results/l4/ and a tarball
```
Set `VENV=` if the Parts 1/3/4 environment is not at `~/rmsnorm_int8_bench/.venv`. The script stops if the
environment is not vLLM 0.34 with torch 2.14.

## Output (`results/l4/`)
| File | What it holds |
|---|---|
| `summary.md` | All tables, the model check and the corrected estimate |
| `amdahl.json` | The corrected gain per phase |
| `default_path_vs_v0_v3.png` | Chart: V3 and the default path, each relative to V0, at every size |
| `bench_results.csv`, `correctness.csv` | Raw timings and correctness checks |
| `env.json`, `gpu_log.csv` | Software stack, settings, and the clock and power log |
| `inductor_code/` | The code Inductor generated, and `kernels.json` with its kernel names |

## Limits
- IND is rebuilt outside the model with plain `torch.compile`. vLLM adds its own compile settings and passes, so
  `summary.md` checks the rebuild against the Part 4 profile.
- That check estimates IND's norm time as IND minus the model's quant time, because IND times both together. Treat
  the per-kernel ratios as approximate.
- Run it on the midpoint stack only. Its numbers do not compare with the cross-GPU results (vLLM 0.23, CUDA 12.9).
