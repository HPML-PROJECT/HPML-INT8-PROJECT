# Energy per call (L4, NVML energy counter)

Idle power 21.6 W. Median of 3 windows of >= 5 s; BF16, residual on, warm (back-to-back calls). 'Above idle' subtracts idle power x time. Ratios use energy above idle.

| H | T | variant | us/call | W | uJ/call | uJ above idle | vs V0 |
|---|---|---|---|---|---|---|---|
| 2048 | 4096 | V0 | 114.24 | 71.4 | 8154.64 | 5691.60 | 1.00 |
| 2048 | 4096 | V1 | 316.38 | 41.8 | 13220.81 | 6399.34 | 1.12 |
| 2048 | 4096 | V2 | 61.86 | 72.6 | 4491.48 | 3157.72 | 0.55 |
| 2048 | 4096 | AUTH | 69.12 | 72.0 | 4976.48 | 3486.22 | 0.61 |
| 2048 | 4096 | V3_r1w8 | 67.10 | 71.2 | 4776.06 | 3329.35 | 0.58 |
| 2048 | 16384 | V0 | 1579.31 | 57.6 | 90896.88 | 56845.10 | 1.00 |
| 2048 | 16384 | V1 | 1349.49 | 57.6 | 77723.33 | 48626.68 | 0.86 |
| 2048 | 16384 | V2 | 1008.54 | 58.5 | 59000.78 | 37255.52 | 0.66 |
| 2048 | 16384 | AUTH | 1010.68 | 59.5 | 60110.62 | 38319.05 | 0.67 |
| 2048 | 16384 | V3_r1w8 | 1009.37 | 59.6 | 60110.47 | 38347.14 | 0.67 |

NVML energy is for the whole board and updates every few ms, so very short kernels are measured as many calls in a long window. At T=1 the per-call energy is tiny and close to the counter's noise.
