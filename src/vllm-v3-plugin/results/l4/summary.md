# V3 inside vLLM (Qwen3-1.7B W8A8, L4, vLLM 0.34) - plugin on vs off

## Speed (median of repeats; same tools and settings as Part 4)

| workload | off | on | measured gain | expected (default-path estimate, V3 r1w8) | bound (s = inf) |
|---|---|---|---|---|---|
| prefill 8x512 | 20,570 tok/s | 20,919 tok/s | **+1.7%** | +2.1% to +6.0% | +8.2% |
| prefill 1x2048 | 18,906 tok/s | 19,292 tok/s | **+2.0%** | – (no matching phase in the estimate) | – |
| decode b1 | 10.72 ms/tok | 10.59 ms/tok | **+1.2%** | +1.0% to +1.7% | +3.0% |
| decode b8 | 11.66 ms/tok | 11.49 ms/tok | **+1.5%** | +1.1% to +1.9% | +3.0% |
| decode b64 | 19.31 ms/tok | 19.28 ms/tok | **+0.2%** | +0.2% to +1.2% | +2.2% |

Repeat-to-repeat noise (stdev/median over the repeats, worst of off and on): prefill up to 0.10%; decode b1 0.01%, b8 0.01%, b64 0.04%. Gains smaller than about twice the noise are within noise.
No gain above is within noise.

## In-model check: what V3 replaced, from the off and on profiles

off = vLLM's default norm + the quant it feeds (the fusable part, as Part 4 measured it); on = the V3 kernel. Per call, us. GPU time = total kernel time of the phase.

| phase | off: norm + quant per call | on: V3 per call | in-model speed-up | saving, % of GPU time | GPU time off -> on | measured gain | estimated s cold / warm |
|---|---|---|---|---|---|---|---|
| prefill_8x512 | 256.0 | 190.2 | 1.35x | 1.94% | -1.83% | +1.7% | 1.38 / 3.99 |
| decode_b1 | 5.6 | 3.1 | 1.82x | 1.30% | -1.39% | +1.2% | 1.50 / 2.28 |
| decode_b8 | 6.0 | 3.2 | 1.88x | 1.35% | -1.47% | +1.5% | 1.57 / 2.84 |
| decode_b64 | 6.7 | 4.3 | 1.55x | 0.75% | -0.58% | +0.2% | 1.10 / 2.39 |

In-model speed-up against the estimate's cold- and warm-cache values, and measured gain against the expected range:

- prefill_8x512: in-model speed-up 1.35x, at or below the cold-cache value (1.38 / 3.99); measured gain +1.7%, below the expected range (+2.1% to +6.0%).
- decode_b1: in-model speed-up 1.82x, between the cold- and warm-cache values (1.50 / 2.28); measured gain +1.2%, inside the expected range (+1.0% to +1.7%).
- decode_b8: in-model speed-up 1.88x, between the cold- and warm-cache values (1.57 / 2.84); measured gain +1.5%, inside the expected range (+1.1% to +1.9%).
- decode_b64: in-model speed-up 1.55x, between the cold- and warm-cache values (1.10 / 2.39); measured gain +0.2%, inside the expected range (+0.2% to +1.2%).

## Kernel counts in one prefill forward (8 x 512 tokens), from the profiler

| | vLLM INT8 quant launches | V3 fused launches | separate fused_add_rms_norm kernels |
|---|---|---|---|
| off | 112 | 0 | 56 |
| on | 56 | 56 | 1 |

Expected with the plugin: quant launches 112 -> 56 (only o_proj and down_proj keep their own), 56 V3 launches (2 per layer x 28), no separate add+RMSNorm kernels in the decoder layers. (The CSV lists the top kernels; very short ones may be missing.)

## Accuracy (WikiText-2 perplexity, same windows as Part 4)

off (Part 4): 16.402 over 146 windows; on: 16.414 over 146 windows; change +0.08%.

## Plugin status (smoke test)

- smoke_eager_v31.json: {'enabled': True, 'reason': 'applied', 'config': 'r1w8'}, layers [{'decoder_layers': 28, 'v3_layers': 28}]
- smoke_graphs_v31.json: {'enabled': True, 'reason': 'applied', 'config': 'r1w8'}, layers [{'decoder_layers': 28, 'v3_layers': 28}]

Greedy outputs (4 prompts, 32 tokens):

- eager: plugin off vs on: first identical greedy tokens per prompt [32, 2, 2, 7] (of 32)
- graphs: plugin off vs on: first identical greedy tokens per prompt [19, 23, 32, 9] (of 32)
- stock vLLM (plugin off): eager vs compiled: first identical greedy tokens per prompt [32, 30, 2, 7] (of 32)

Greedy outputs are listed for reference only; perplexity is the accuracy measure.
