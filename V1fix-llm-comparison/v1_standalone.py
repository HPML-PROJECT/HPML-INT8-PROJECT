"""Build + call the standalone V1 module (csrc/v1_standalone.cu). No vLLM rebuild.

The build is identical on every GPU: same source, same nvcc flags, same fat-binary architectures
(sm_86 + sm_89, so the very same binary runs on the A6000, L4 and L40S). Only the build directory
differs per host, so a cached build from one machine is never reused on another.

    import v1_standalone as S
    S.rms_quant(q, x, w, scales, eps, residual_or_None, "orig" | "t256" | "v16" | "t256v16")

Needs: a CUDA toolkit with the same major version as torch's CUDA (12.x for the cu129 stack) and
`pip install ninja`. The first call compiles (a few minutes); later calls reuse build/<host>_<hash>/.
"""
from __future__ import annotations

import hashlib
import os
import platform
import re
import shutil
import subprocess
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
CU_PATH = os.path.join(HERE, "csrc", "v1_standalone.cu")

# name -> (threads, vec).  threads=None means "unchanged V1 rule: min(hidden, 1024)".
# vec = 16-bit elements per load: 4 = 8 bytes (unchanged V1), 8 = 16 bytes.
CONFIGS = {
    "orig":    (None, 4),   # unchanged copy: 1024-thread blocks, 8-byte loads
    "t256":    (256, 4),    # fix 1: 256-thread blocks
    "v16":     (None, 8),   # fix 2: 16-byte loads
    "t256v16": (256, 8),    # both
}
FIXES = ["t256", "v16", "t256v16"]

# One flag list for every GPU (recorded in env.json). -O3 and no --use_fast_math, as vLLM builds its
# kernels. The explicit -gencode flags replace the ones torch would otherwise derive from the GPU it
# runs on, so every machine builds the same two-architecture binary.
NVCC_FLAGS = [
    "-O3", "-std=c++17",
    "-gencode=arch=compute_86,code=sm_86",
    "-gencode=arch=compute_89,code=sm_89",
    "--expt-relaxed-constexpr",
]
CXX_FLAGS = ["-O3", "-std=c++17"]

_mod = None      # the compiled extension, loaded once per process
_empty = {}      # device -> empty tensor that stands for "no residual"


def source_sha256() -> str:
    with open(CU_PATH, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def _site_nvidia_dirs():
    """site-packages/nvidia folders: where the pip CUDA wheels (nvcc, runtime headers, cub) live."""
    out = []
    for sp in sys.path:
        d = os.path.join(sp, "nvidia")
        if os.path.isdir(d):
            out.append(d)
    return out


def _nvcc_major(nvcc: str):
    """Major version of this nvcc, or None if it cannot be read."""
    try:
        txt = subprocess.run([nvcc, "--version"], capture_output=True, text=True, timeout=30).stdout
    except Exception:
        return None
    m = re.search(r"release (\d+)\.", txt)
    return int(m.group(1)) if m else None


def _prepare_cuda_env():
    """Find nvcc and the CUDA headers. Returns (nvcc path, CUDA home, extra include dirs).

    Candidates, in order: $CUDA_HOME/bin/nvcc, nvcc on PATH, the pip wheel nvidia-cuda-nvcc-cu12
    (fallback, with the headers taken from the nvidia-cuda-runtime-cu12 / nvidia-cuda-cccl-cu12
    wheels). The first one whose major version matches torch's CUDA is used: torch's headers and
    CUDA runtime are for one CUDA major version, and a compiler from another one (e.g. nvcc 13 with
    torch +cu129) does not give a usable module.
    """
    cands = []
    env_home = os.environ.get("CUDA_HOME")
    if env_home:
        cands.append(os.path.join(env_home, "bin", "nvcc"))
    if shutil.which("nvcc"):
        cands.append(shutil.which("nvcc"))
    cands += [os.path.join(d, "cuda_nvcc", "bin", "nvcc") for d in _site_nvidia_dirs()]
    want = (torch.version.cuda or "").split(".")[0]
    nvcc, seen = None, []
    for cand in cands:
        if not os.path.exists(cand):
            continue
        cand = os.path.realpath(cand)
        if any(s.startswith(cand + " ") for s in seen):
            continue                      # same compiler reached twice (CUDA_HOME and PATH)
        have = _nvcc_major(cand)
        seen.append(f"{cand} (CUDA {have if have is not None else '?'}.x)")
        if not want or have is None or str(have) == want:
            nvcc = cand
            break
    if nvcc is None:
        found = ("Found only: " + ", ".join(seen) + ". ") if seen else "No nvcc found. "
        raise RuntimeError(
            f"{found}torch {torch.__version__} needs a CUDA {want or '12'}.x compiler. Set CUDA_HOME to such a toolkit "
            "(e.g. /usr/local/cuda-12.9; on a cluster see `module avail cuda`), or "
            "`pip install nvidia-cuda-nvcc-cu12==12.9.86` into the venv.")
    home = os.path.dirname(os.path.dirname(nvcc))
    os.environ["CUDA_HOME"] = home
    os.environ["PATH"] = os.path.dirname(nvcc) + os.pathsep + os.environ.get("PATH", "")
    # headers that may live in pip wheels instead of a toolkit (cuda_runtime.h, cuda_bf16.h, cub)
    inc = []
    for d in _site_nvidia_dirs():
        for parts in (("cuda_runtime", "include"), ("cuda_nvcc", "include"), ("cuda_cccl", "include"),
                      ("cuda_cccl", "include", "cccl")):
            p = os.path.join(d, *parts)
            if os.path.isdir(p) and p not in inc:
                inc.append(p)
    return nvcc, home, inc


def load(verbose: bool = False):
    """Compile (first call) and import the extension. Build dir is per host and per source hash."""
    global _mod
    if _mod is not None:
        return _mod
    nvcc, home, inc = _prepare_cuda_env()
    # torch.utils.cpp_extension picks its CUDA_HOME once, when it is first imported, so set the
    # toolkit found above explicitly: it is where nvcc and the CUDA headers are taken from.
    import torch.utils.cpp_extension as cpp_ext
    cpp_ext.CUDA_HOME = home
    if not cpp_ext.is_ninja_available():
        raise RuntimeError("ninja is needed to build the module: `pip install ninja` in this Python environment.")
    sha = source_sha256()[:12]
    bdir = os.path.join(HERE, "build", f"{platform.node()}_{sha}")
    os.makedirs(bdir, exist_ok=True)
    _mod = cpp_ext.load(
        name=f"v1_standalone_{sha}",
        sources=[CU_PATH],
        extra_cflags=CXX_FLAGS,
        extra_cuda_cflags=NVCC_FLAGS,
        extra_include_paths=inc,
        build_directory=bdir,
        verbose=verbose,
    )
    return _mod


def threads_for(cfg: str, hidden: int) -> int:
    """Threads per block for this configuration (also the launch block size)."""
    t, _ = CONFIGS[cfg]
    if t is not None:
        return t
    if hidden < 1024:
        raise ValueError("the unchanged V1 rule min(hidden,1024) is only instantiated for hidden >= 1024")
    return 1024


def rms_quant(out, x, w, scales, eps, residual, cfg: str):
    """out: int8 or float8_e4m3fn [T,H]; scales: float32 [T,1]; residual updated in place (or None)."""
    mod = load()
    H = x.shape[1]
    threads = threads_for(cfg, H)
    vec = CONFIGS[cfg][1]
    if residual is None:
        # the C++ side takes an empty tensor for "no residual"; keep one per device so that the timed
        # call does not allocate
        dev = x.device
        if dev not in _empty:
            _empty[dev] = torch.empty(0, dtype=x.dtype, device=dev)
        residual = _empty[dev]
    mod.rms_quant(out, x, w, scales, float(eps), residual, threads, vec)


def describe(cfg: str) -> str:
    t, v = CONFIGS[cfg]
    return f"standalone V1 copy [{cfg}]: {'min(H,1024)=1024' if t is None else t}-thread blocks, {2 * v}-byte loads"


def build_info() -> dict:
    """What built the module (saved in env.json): flags, source hash, compiler version."""
    mod = load()
    return dict(nvcc_flags=NVCC_FLAGS, cxx_flags=CXX_FLAGS, source_sha256=source_sha256(),
                compiled_with=mod.build_info())
