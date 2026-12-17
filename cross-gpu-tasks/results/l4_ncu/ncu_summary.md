| gpu | cache | H | T | working_set_MB | variant | kernels | time_us | inst | inst_vs_V0 | B_per_ld_inst | ld_sectors_per_req | block | regs | occ_theo_% | occ_ach_% | L2_hit_% | dram_MB | dram/min | top_stalls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| NVIDIA_L4 | cold | 2048 | 256 | 2.5 | V0 | 2 | 25.44 | 638720 | 1.0 | 658.3 | 20.57 | 256 | 23 | 100.0 | 68.3 | 45.0 | 3.55 | 0.97 | long_scoreboard=30.40, barrier=5.99, imc_miss=3.67 |
| NVIDIA_L4 | cold | 2048 | 256 | 2.5 | V1 | 1 | 31.14 | 1640704 | 2.57 | 254.0 | 8.0 | 1024 | 32 | 66.7 | 62.9 | 48.0 | 2.35 | 0.64 | barrier=7.25, wait=2.04, long_scoreboard=2.00 |
| NVIDIA_L4 | cold | 2048 | 256 | 2.5 | V2 | 1 | 16.67 | 530944 | 0.83 | 512.0 | 16.0 | 256 | 30 | 100.0 | 68.8 | 47.1 | 2.39 | 0.65 | long_scoreboard=18.56, barrier=6.06, short_scoreboard=2.52 |
| NVIDIA_L4 | cold | 2048 | 256 | 2.5 | V3 | 1 | 15.68 | 559104 | 0.88 | 512.0 | 16.0 | 256 | 38 | 100.0 | 57.4 | 47.1 | 2.37 | 0.65 | long_scoreboard=14.07, barrier=3.12, imc_miss=2.09 |
| NVIDIA_L4 | cold | 2048 | 4096 | 40.0 | V0 | 2 | 224.03 | 10219520 | 1.0 | 658.3 | 20.57 | 256 | 23 | 100.0 | 89.5 | 43.0 | 62.17 | 1.06 | long_scoreboard=33.82, barrier=6.79, short_scoreboard=5.89 |
| NVIDIA_L4 | cold | 2048 | 4096 | 40.0 | V1 | 1 | 363.17 | 26251264 | 2.57 | 254.0 | 8.0 | 1024 | 32 | 66.7 | 61.9 | 43.4 | 41.31 | 0.7 | barrier=6.46, wait=2.07, short_scoreboard=1.94 |
| NVIDIA_L4 | cold | 2048 | 4096 | 40.0 | V2 | 1 | 147.23 | 8495104 | 0.83 | 512.0 | 16.0 | 256 | 30 | 100.0 | 90.4 | 43.3 | 40.97 | 0.7 | long_scoreboard=18.87, short_scoreboard=4.41, barrier=3.99 |
| NVIDIA_L4 | cold | 2048 | 4096 | 40.0 | V3 | 1 | 144.9 | 8945664 | 0.88 | 512.0 | 16.0 | 256 | 38 | 100.0 | 90.9 | 43.4 | 40.81 | 0.69 | long_scoreboard=17.23, short_scoreboard=4.47, barrier=3.29 |
| NVIDIA_L4 | cold | 2048 | 16384 | 160.0 | V0 | 2 | 1318.91 | 40878080 | 1.0 | 658.3 | 20.57 | 256 | 23 | 100.0 | 92.6 | 42.9 | 363.78 | 1.55 | long_scoreboard=42.27, barrier=17.03, short_scoreboard=13.49 |
| NVIDIA_L4 | cold | 2048 | 16384 | 160.0 | V1 | 1 | 1450.82 | 105005056 | 2.57 | 254.0 | 8.0 | 1024 | 32 | 66.7 | 61.9 | 43.1 | 237.28 | 1.01 | barrier=6.55, wait=2.07, short_scoreboard=1.94 |
| NVIDIA_L4 | cold | 2048 | 16384 | 160.0 | V2 | 1 | 863.55 | 33980416 | 0.83 | 512.0 | 16.0 | 256 | 30 | 100.0 | 96.2 | 43.1 | 234.12 | 1.0 | long_scoreboard=25.80, barrier=9.96, short_scoreboard=8.79 |
| NVIDIA_L4 | cold | 2048 | 16384 | 160.0 | V3 | 1 | 865.73 | 35782656 | 0.88 | 512.0 | 16.0 | 256 | 38 | 100.0 | 95.2 | 43.1 | 235.39 | 1.0 | long_scoreboard=23.23, short_scoreboard=9.34, barrier=9.23 |
| NVIDIA_L4 | warm | 2048 | 256 | 2.5 | V0 | 2 | 16.35 | 638720 | 1.0 | 658.3 | 20.57 | 256 | 23 | 100.0 | 61.0 | 97.7 | 0.07 | 0.02 | long_scoreboard=8.25, barrier=3.12, imc_miss=2.50 |
| NVIDIA_L4 | warm | 2048 | 256 | 2.5 | V1 | 1 | 28.45 | 1640704 | 2.57 | 254.0 | 8.0 | 1024 | 32 | 66.7 | 60.6 | 96.1 | 0.03 | 0.01 | barrier=6.15, wait=2.04, short_scoreboard=1.90 |
| NVIDIA_L4 | warm | 2048 | 256 | 2.5 | V2 | 1 | 10.91 | 530944 | 0.83 | 512.0 | 16.0 | 256 | 30 | 100.0 | 63.1 | 99.2 | 0.02 | 0.0 | long_scoreboard=4.86, short_scoreboard=2.63, barrier=2.59 |
| NVIDIA_L4 | warm | 2048 | 256 | 2.5 | V3 | 1 | 10.88 | 559104 | 0.88 | 512.0 | 16.0 | 256 | 38 | 100.0 | 60.2 | 99.1 | 0.02 | 0.01 | long_scoreboard=4.46, short_scoreboard=2.48, barrier=1.76 |
| NVIDIA_L4 | warm | 2048 | 4096 | 40.0 | V0 | 2 | 129.57 | 10219520 | 1.0 | 658.3 | 20.57 | 256 | 23 | 100.0 | 88.3 | 96.2 | 24.01 | 0.41 | long_scoreboard=10.96, barrier=6.00, short_scoreboard=3.70 |
| NVIDIA_L4 | warm | 2048 | 4096 | 40.0 | V1 | 1 | 355.94 | 26251264 | 2.57 | 254.0 | 8.0 | 1024 | 32 | 66.7 | 61.4 | 71.5 | 32.35 | 0.55 | barrier=6.21, wait=2.06, short_scoreboard=1.94 |
| NVIDIA_L4 | warm | 2048 | 4096 | 40.0 | V2 | 1 | 92.38 | 8495104 | 0.83 | 512.0 | 16.0 | 256 | 30 | 100.0 | 93.7 | 71.6 | 25.88 | 0.44 | long_scoreboard=11.69, short_scoreboard=2.55, barrier=2.16 |
| NVIDIA_L4 | warm | 2048 | 4096 | 40.0 | V3 | 1 | 92.64 | 8945664 | 0.88 | 512.0 | 16.0 | 256 | 38 | 100.0 | 94.0 | 71.6 | 25.98 | 0.44 | long_scoreboard=10.18, barrier=2.57, short_scoreboard=2.48 |
| NVIDIA_L4 | warm | 2048 | 16384 | 160.0 | V0 | 2 | 1523.9 | 40878080 | 1.0 | 658.3 | 20.57 | 256 | 23 | 100.0 | 95.4 | 43.1 | 411.51 | 1.75 | long_scoreboard=42.93, barrier=22.76, short_scoreboard=15.42 |
| NVIDIA_L4 | warm | 2048 | 16384 | 160.0 | V1 | 1 | 1459.2 | 105005056 | 2.57 | 254.0 | 8.0 | 1024 | 32 | 66.7 | 62.1 | 43.0 | 262.41 | 1.12 | barrier=6.66, wait=2.07, short_scoreboard=1.94 |
| NVIDIA_L4 | warm | 2048 | 16384 | 160.0 | V2 | 1 | 984.16 | 33980416 | 0.83 | 512.0 | 16.0 | 256 | 30 | 100.0 | 99.3 | 43.1 | 261.72 | 1.11 | long_scoreboard=26.40, barrier=16.47, short_scoreboard=9.88 |
| NVIDIA_L4 | warm | 2048 | 16384 | 160.0 | V3 | 1 | 989.28 | 35782656 | 0.88 | 512.0 | 16.0 | 256 | 38 | 100.0 | 99.6 | 43.1 | 261.82 | 1.11 | long_scoreboard=23.63, barrier=14.50, short_scoreboard=11.19 |
