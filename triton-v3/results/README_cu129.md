# Cross-GPU Part 3 runs (CUDA 12.9 stack)

Nrushad's Part 3 runs of V0-V3 on three GPUs, merged from branch `vLLM-Part-4-NJ`. They are analysed in
[`../../cross-gpu-analysis/`](../../cross-gpu-analysis/README.md).

| Folder | GPU | L2 | Host | Run |
|---|---|---|---|---|
| `a6000_cu129/` | RTX A6000 (sm_86) | 6 MiB | Insomnia `ins094` | 2026-12-02 |
| `l4_cu129/` | L4 (sm_89) | 48 MiB | Google Cloud `instance-20261203-015954` | 2026-12-03 |
| `l40s_cu129/` | L40S (sm_89) | 96 MiB | Insomnia `ins059` | 2026-12-02 |

- All three use one stack: vLLM 0.23.0, torch 2.11.0+cu129, Triton 3.6.0, CUDA 12.9. That stack is in
  `vllm-evaluation/requirements-l40s-cu129.txt`, and the Insomnia job is `../part3_insomnia.sbatch`.
- None of the three has a clock log. The L4 commit message says "unlocked clocks", and Insomnia GPUs run at their
  default clocks.
- `l4_part3/` is the **midpoint** L4 run (vLLM 0.34, CUDA 13.0, clock locked at 1200 MHz). It is a different stack:
  never put its numbers in the same chart or table as these.
- `edge_cases_cu129_gpu_unrecorded.csv` is a V3 edge-case run from one of these machines. The file does not record
  which one (ask Nrushad).
