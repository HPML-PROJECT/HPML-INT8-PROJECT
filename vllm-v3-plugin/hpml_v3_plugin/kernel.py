import importlib

import torch
import triton
import triton.language as tl

_rint = None
for _mod in ("triton.language.extra.cuda.libdevice", "triton.language.extra.libdevice", "triton.language.math"):
    try:
        _m = importlib.import_module(_mod)
        if hasattr(_m, "rint"):
            _rint = _m.rint
            break
    except Exception:
        pass
if _rint is None:
    raise ImportError("no libdevice.rint in this Triton version")


@triton.jit
def hpml_v3_rms_norm_dynamic_int8_quant_kernel(
    x_ptr, r_ptr, ro_ptr, w_ptr, q_ptr, s_ptr,
    T, stride_x, stride_r, stride_ro, stride_q,
    H, eps,
    HAS_RES: tl.constexpr, BLOCK: tl.constexpr, ROWS: tl.constexpr,
):
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    cols = tl.arange(0, BLOCK)
    cmask = cols < H
    w = tl.load(w_ptr + cols, mask=cmask, other=0.0)
    nblk = tl.cdiv(T, ROWS)
    for blk in range(pid, nblk, nprog):
        rows = blk * ROWS + tl.arange(0, ROWS)
        rmask = rows < T
        r64 = rows.to(tl.int64)
        m = rmask[:, None] & cmask[None, :]
        x = tl.load(x_ptr + r64[:, None] * stride_x + cols[None, :], mask=m, other=0.0)
        if HAS_RES:
            r = tl.load(r_ptr + r64[:, None] * stride_r + cols[None, :], mask=m, other=0.0)
            z = (x.to(tl.float32) + r.to(tl.float32)).to(x.dtype)
            tl.store(ro_ptr + r64[:, None] * stride_ro + cols[None, :], z, mask=m)
            xf = z.to(tl.float32)
        else:
            xf = x.to(tl.float32)
        var = tl.sum(xf * xf, axis=1) / H
        rstd = 1.0 / tl.sqrt(var + eps)
        y = ((xf * rstd[:, None]).to(w.dtype) * w[None, :]).to(tl.float32)
        absmax = tl.max(tl.abs(y), axis=1)
        scale = tl.maximum(absmax / 127.0, 1e-10)
        q = _rint(y / scale[:, None])
        q = tl.minimum(tl.maximum(q, -128.0), 127.0)
        tl.store(q_ptr + r64[:, None] * stride_q + cols[None, :], q.to(tl.int8), mask=m)
        tl.store(s_ptr + r64, scale, mask=rmask)


_SM = {}
_WARM = set()


def _prewarm(x, weight, eps, has_res, num_warps, rows, persistent):
    key = (x.dtype, x.shape[-1], has_res, num_warps, rows, persistent, x.device)
    if key in _WARM or torch.cuda.is_current_stream_capturing():
        return
    _WARM.add(key)
    H = x.shape[-1]
    for T in (1, 2, 16):
        xx = torch.zeros((T, H), dtype=x.dtype, device=x.device)
        q = torch.empty((T, H), dtype=torch.int8, device=x.device)
        s = torch.empty((T, 1), dtype=torch.float32, device=x.device)
        rr = torch.zeros_like(xx) if has_res else None
        ro = torch.empty_like(xx) if has_res else None
        _launch(xx, rr, weight, eps, q, s, ro, num_warps, rows, persistent)


def launch(x, residual, weight, eps, q_out, s_out, res_out, num_warps=8, rows=1, persistent=False):
    _prewarm(x, weight, eps, residual is not None, num_warps, rows, persistent)
    _launch(x, residual, weight, eps, q_out, s_out, res_out, num_warps, rows, persistent)


def _launch(x, residual, weight, eps, q_out, s_out, res_out, num_warps, rows, persistent):
    T, H = x.shape
    BLOCK = triton.next_power_of_2(H)
    nblk = triton.cdiv(T, rows)
    if persistent:
        dev = x.device.index or 0
        if dev not in _SM:
            _SM[dev] = torch.cuda.get_device_properties(dev).multi_processor_count
        grid = (max(1, min(nblk, 4 * _SM[dev])),)
    else:
        grid = (max(nblk, 1),)
    has_res = residual is not None
    hpml_v3_rms_norm_dynamic_int8_quant_kernel[grid](
        x, residual if has_res else x, res_out if has_res else x, weight, q_out, s_out,
        T, x.stride(0), residual.stride(0) if has_res else 0, res_out.stride(0) if has_res else 0, q_out.stride(0),
        H, eps, HAS_RES=has_res, BLOCK=BLOCK, ROWS=rows, num_warps=num_warps,
    )
