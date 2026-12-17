"""Shared helpers. Reuses the Part 3 benchmark so inputs, reference, tolerances and timing match the cross-GPU
Part 3 runs."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
TRITON_V3 = os.path.join(REPO, "triton-v3")
WS2 = os.path.join(REPO, "gpu profling - bottleneck")

for p in (HERE, TRITON_V3):
    if p not in sys.path:
        sys.path.insert(0, p)

import bench_rmsnorm_int8 as bench  # noqa: E402

# Fastest V3 config on all three GPUs in the cross-GPU Part 3 runs.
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
    """x + residual + INT8 output, about 5*T*H bytes for BF16."""
    return T * H * (elem + (elem if residual else 0) + 1) / 2**20
