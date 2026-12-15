"""
Shared helpers for the cross-GPU tasks (3, 5, 9).

Everything here reuses the Part 3 benchmark (../triton-v3/bench_rmsnorm_int8.py) so that inputs, the FP32
reference, tolerances, CUDA-graph timing and the cold-cache flush are exactly the ones used for V0-V3 in Task 2.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
TRITON_V3 = os.path.join(REPO, "triton-v3")
WS2 = os.path.join(REPO, "gpu profling - bottleneck")

for p in (HERE, TRITON_V3):
    if p not in sys.path:
        sys.path.insert(0, p)

import bench_rmsnorm_int8 as bench  # noqa: E402  (the Part 3 benchmark)

# Best V3 config on every GPU in the cu129 runs (geo-mean over all shapes, warm and cold): r1w8.
DEFAULT_V3_CONFIG = "r1w8"


def gpu_tag():
    import torch
    name = torch.cuda.get_device_name(0)
    for key, tag in (("A6000", "a6000"), ("L40S", "l40s"), ("L40", "l40"), ("L4", "l4"), ("H100", "h100"),
                     ("A100", "a100"), ("4090", "rtx4090")):
        if key in name:
            return tag
    return "".join(c for c in name.lower() if c.isalnum())


def working_set_mb(T, H, elem=2, residual=True):
    """Memory footprint of one call, as in Tasks 2 and 7 (~5*T*H bytes for BF16 + residual):
    x (2 B) + residual (2 B, updated in place) + 8-bit output (1 B) per element."""
    return T * H * (elem + (elem if residual else 0) + 1) / 2**20
