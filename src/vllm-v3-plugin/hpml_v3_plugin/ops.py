import torch
from torch.library import Library

_LIB = Library("hpml", "FRAGMENT")
_CFG = {"rows": 1, "num_warps": 8, "persistent": False}
_REGISTERED = False


def _alloc(x):
    T, H = x.shape
    return (torch.empty((T, H), dtype=torch.int8, device=x.device),
            torch.empty((T, 1), dtype=torch.float32, device=x.device))


def _add_impl(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor,
              eps: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from .kernel import launch
    x, residual = x.contiguous(), residual.contiguous()
    q, s = _alloc(x)
    ro = torch.empty_like(x)
    launch(x, residual, weight, eps, q, s, ro, **_CFG)
    return q, s, ro


def _norm_impl(x: torch.Tensor, weight: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    from .kernel import launch
    x = x.contiguous()
    q, s = _alloc(x)
    launch(x, None, weight, eps, q, s, None, **_CFG)
    return q, s


def _add_fake(x, residual, weight, eps):
    T, H = x.shape
    return (x.new_empty((T, H), dtype=torch.int8), x.new_empty((T, 1), dtype=torch.float32), torch.empty_like(x))


def _norm_fake(x, weight, eps):
    T, H = x.shape
    return x.new_empty((T, H), dtype=torch.int8), x.new_empty((T, 1), dtype=torch.float32)


def register_ops(rows=1, num_warps=8, persistent=False):
    global _REGISTERED
    _CFG.update(rows=rows, num_warps=num_warps, persistent=persistent)
    if _REGISTERED:
        return
    from vllm.utils.torch_utils import direct_register_custom_op
    direct_register_custom_op("v3_add_rms_norm_int8", _add_impl, mutates_args=[],
                              fake_impl=_add_fake, target_lib=_LIB, dispatch_key="CUDA")
    direct_register_custom_op("v3_rms_norm_int8", _norm_impl, mutates_args=[],
                              fake_impl=_norm_fake, target_lib=_LIB, dispatch_key="CUDA")
    _REGISTERED = True


def v3_norm_quant(x: torch.Tensor, residual, weight: torch.Tensor, eps: float):
    H = x.shape[-1]
    x2 = x.reshape(-1, H)
    if residual is None:
        q, s = torch.ops.hpml.v3_rms_norm_int8(x2, weight, eps)
        return q, s, None
    q, s, ro = torch.ops.hpml.v3_add_rms_norm_int8(x2, residual.reshape(-1, H), weight, eps)
    return q, s, ro.view(residual.shape)
