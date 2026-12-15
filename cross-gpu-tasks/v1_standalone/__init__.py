"""
Build and load the standalone vLLM-0.34 V1 kernel (v1_standalone.cu) as a PyTorch extension.

The first import compiles it with nvcc (1-3 min) into ./build_<gpu-arch>/ next to this file; later imports reuse
the build. Needs a CUDA toolkit whose major version matches torch.version.cuda (12.x for the cu129 stack)
and `pip install ninja`.

    from v1_standalone import ext
    ext.rms_norm_dynamic_per_token_quant(q, x, w, s, eps, residual, block=1024, vec=4)
"""
import os

import torch
from torch.utils.cpp_extension import load

_HERE = os.path.dirname(os.path.abspath(__file__))


def _build():
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to build the standalone V1 kernel")
    major, minor = torch.cuda.get_device_capability(0)
    arch = f"{major}.{minor}"
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", arch)  # build only for this GPU (faster)
    build_dir = os.path.join(_HERE, f"build_sm{major}{minor}")
    os.makedirs(build_dir, exist_ok=True)
    return load(
        name=f"v1_standalone_sm{major}{minor}",
        sources=[os.path.join(_HERE, "v1_standalone.cu")],
        extra_cflags=["-O3", "-std=c++17"],
        # vLLM's own flags for these kernels: -O3, no --use_fast_math
        extra_cuda_cflags=["-O3", "-std=c++17", "--expt-relaxed-constexpr"],
        build_directory=build_dir,
        verbose=os.environ.get("V1S_VERBOSE", "0") == "1",
    )


ext = _build()
