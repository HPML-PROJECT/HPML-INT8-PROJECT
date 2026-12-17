#!/usr/bin/env python3
"""
Check that this machine is on the shared cross-GPU stack before profiling and the V1-fix and FP8 studies, and that the tools exist.
Exit code 1 if the stack differs (results would not be comparable across GPUs) or a required tool is missing.
  python check_env.py --steps profile v1fix fp8
"""
import argparse
import shutil
import subprocess
import sys

EXPECTED = {"torch": "2.11.0", "cuda": "12.9", "vllm": "0.23.0"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["profile", "v1fix", "fp8"], choices=["profile", "v1fix", "fp8"])
    a = ap.parse_args()
    ok = True
    import torch
    import triton
    try:
        import vllm
        vv = vllm.__version__
    except Exception as e:
        vv = f"import failed: {e}"
    got = {"torch": torch.__version__.split("+")[0], "cuda": torch.version.cuda, "vllm": vv.split("+")[0]}
    print(f"GPU    : {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE'}")
    print(f"stack  : torch {torch.__version__}, CUDA {torch.version.cuda}, vLLM {vv}, Triton {triton.__version__}")
    for k, want in EXPECTED.items():
        if got[k] != want:
            print(f"  MISMATCH {k}: {got[k]} (cross-GPU stack is {want}) -> results not comparable with the cross-GPU Part 3 runs")
            ok = False
    if not torch.cuda.is_available():
        print("  no CUDA GPU visible")
        ok = False

    if "profile" in a.steps:
        ncu = shutil.which("ncu")
        print(f"ncu    : {ncu or 'MISSING (module load cuda, or add /usr/local/cuda/bin to PATH)'}")
        ok &= bool(ncu)
    if {"v1fix", "fp8"} & set(a.steps):
        nvcc = shutil.which("nvcc")
        ver = ""
        if nvcc:
            out = subprocess.run([nvcc, "--version"], capture_output=True, text=True).stdout
            ver = out.strip().splitlines()[-1] if out else ""
        print(f"nvcc   : {nvcc or 'MISSING'} {ver}")
        if not nvcc:
            print("  The V1-fix and FP8 studies compile the standalone V1 kernel: load a CUDA 12.x toolkit "
                  "(Insomnia: module load cuda/12.x; GCP VM: sudo apt-get install -y cuda-toolkit-12-9)")
            ok = False
        elif "release 12." not in out:
            print(f"  nvcc is not CUDA 12.x but torch is cu{torch.version.cuda}: the build will refuse. "
                  "Point CUDA_HOME/PATH at a 12.x toolkit.")
            ok = False
        if not shutil.which("ninja"):
            try:
                import ninja  # noqa: F401
            except ImportError:
                print("ninja  : MISSING (pip install ninja)")
                ok = False
        if "fp8" in a.steps and torch.cuda.is_available() and torch.cuda.get_device_capability(0) < (8, 9):
            print("  note: this GPU has no FP8 (sm < 8.9), the FP8 study will be skipped here")
    print("RESULT:", "OK" if ok else "FIX THE ITEMS ABOVE")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
