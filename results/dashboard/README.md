# Results dashboard

`index.html` is a one-page interactive view of the W&B project [hpml-int8](https://forge.coreweave.com/wandb/ta2828-columbia-university/hpml-int8). Open it in any browser; it needs no server or network.

| View | What it shows |
| --- | --- |
| End to end | Qwen3-1.7B W8A8 in vLLM on the L4 with the V3 plugin off vs on: throughput, time per token, perplexity |
| The slowdown, fixed | vLLM's fused kernel at its worst shape on each GPU, as shipped, with the launch-shape fix, and V3 |
| Slow zone by tokens | Time vs V0 across token counts, per GPU, hidden size and cache state |
| Why V3 avoids it | Nsight Compute instructions, bytes per load and occupancy for V0 to V3 |
| Energy per call | Energy per call on the L4 for V0, V1, V2, the issue author's kernel and V3 |
| All runs | Every W&B run with its tags and a link to it |

`data.json` holds the numbers the page was built from: run summaries and the logged tables of the V1-fix, profiling and energy runs.

Rebuild from the live project (public, no login), or from the saved data without a network:

```bash
python scripts/build_dashboard.py
python scripts/build_dashboard.py --from-json results/dashboard/data.json
```
