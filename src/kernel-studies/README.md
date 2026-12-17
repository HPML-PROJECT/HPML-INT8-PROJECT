# kernel-studies

Kernel comparison, energy measurement and kernel timeline on the L4 (vLLM 0.34, torch 2.14+cu130, SM clock 1200 MHz).

| Study | Script | Description |
|---|---|---|
| Author's kernel | `bench_author_kernel.py` | Benchmarks the Triton kernel from the author of vLLM issue #60499 ([AshrithaG/int8-linear](https://github.com/AshrithaG/int8-linear), MIT) against V0–V3 with the Part 3 harness |
| Energy | `measure_energy.py` | Energy per call for V0, V1, V2, the author's kernel and V3, from the NVML energy counter |
| Layer timeline | `layer_timeline.py` | Kernel timeline of one decoder layer with the vLLM plugin off and on |

## Running

This folder sits in `src/`, next to `triton-v3/`, `vllm-evaluation/` and `vllm-v3-plugin/`, which it imports.

```bash
bash run_l4.sh                                                  # all three
ONLY="timeline" bash run_l4.sh                                  # one only: author, energy or timeline
CLOCK=900 ENERGY_TOKENS="4096 16384" ONLY="energy" bash run_l4.sh   # energy at another clock -> results/energy_900mhz
```

Options: `VENV=<env>`, `QUICK=1` (short runs). The script clones the author's repository at a pinned commit into
`int8-linear/`. The layer timeline reads the profiler traces from `../vllm-v3-plugin/results/l4/{off,on}/traces/`.
`python plot_studies.py` redraws the speed-up and energy charts from the results, without a GPU.

## Method

- **Author's kernel.** The kernel is called directly with the same output buffers and an in-place residual, so no
  extra copies are timed. Both of its division modes are measured. Same sizes, tolerances and timing as Part 3.
- **Energy.** A CUDA graph of 200 calls is replayed for at least 5 s; energy is read from the NVML counter before
  and after, and idle power over the same window is subtracted. Median of 3 repeats.
- **Layer timeline.** Layer boundaries are found from the four INT8 GEMMs per layer; kernels are classified with the
  `vllm-evaluation` classifier.

## Results (L4, `results/`)

- **Author's kernel** (`results/author_kernel/`). All 544 correctness checks pass. V3 takes 0.94–1.07× the
  author's kernel time with a warm cache and 1.00–1.14× with a cold cache; the slowest case is 8 tokens at
  H = 2048, cold. In this run all three Triton kernels (V2, V3, author's) are faster than V0: by about
  20–50% with a warm cache and 10–35% with a cold cache. A separate run (`vllm-default-norm`) measured V3 slower than
  V0 with a cold cache at small sizes, so the cold-cache advantage at small sizes is not consistent.
  Chart: [speedup_vs_v0.png](results/author_kernel/speedup_vs_v0.png).
- **Energy** (`results/energy/`). V3 uses 29–59% less energy per call than V0. At 4,096 tokens V0, V2, V3 and
  the author's kernel average about 72 W, the L4's power cap (V1 stays at 50 W). At 16,384 tokens every kernel
  averages 58–65 W, below the cap. A repeat at 900 MHz (`results/energy_900mhz/`) shows the same pattern and changes
  V3's ratio to V0 by at most 0.07. Chart: [energy_per_call.png](results/energy/energy_per_call.png).
- **Layer timeline** (`results/layer_timeline/`). One decoder layer goes from 15 kernels to 13; over a full prefill
  pass, from 442 to 387 kernels, with 1.8% less GPU time.

## Related work

The author's repository also includes a vLLM 0.28 integration (`int8_linear/vllm_fuse_patch.py`) that fuses
add + RMSNorm + quantization before `qkv_proj` and `gate_up_proj`, and SiLU + quantization before `down_proj`.
