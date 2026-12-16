import logging
import os
import re

logger = logging.getLogger("hpml_v3")
STATE = {"enabled": False, "reason": "not loaded", "config": None}


def _parse_cfg(c):
    m = re.fullmatch(r"r(\d+)w(\d+)(p?)", c)
    if not m:
        raise ValueError(f"HPML_V3_CONFIG={c!r}: use r<rows>w<warps>[p], e.g. r1w8")
    return int(m.group(1)), int(m.group(2)), bool(m.group(3))


def register():
    if STATE["enabled"]:
        return
    if os.environ.get("HPML_V3", "0") != "1":
        STATE["reason"] = "HPML_V3 not set to 1 (stock vLLM)"
        return
    import vllm
    if not vllm.__version__.startswith("0.34"):
        STATE["reason"] = f"written for vLLM 0.34, found {vllm.__version__}: plugin NOT applied"
        logger.warning("[hpml_v3] %s", STATE["reason"])
        print(f"[hpml_v3] {STATE['reason']}", flush=True)
        return
    cfg = os.environ.get("HPML_V3_CONFIG", "r1w8")
    rows, warps, persistent = _parse_cfg(cfg)
    from . import ops, patch
    ops.register_ops(rows=rows, num_warps=warps, persistent=persistent)
    patch.apply()
    STATE.update(enabled=True, reason="applied", config=cfg)
    print(f"[hpml_v3] V3 fused add+RMSNorm+INT8 quant ENABLED (config {cfg}) for W8A8 INT8 Qwen3 layers", flush=True)
