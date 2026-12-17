import torch

from .ops import v3_norm_quant

_ORIG = {}
_OPS = {}


def _vllm_ops():
    if "ops" not in _OPS:
        from vllm import _custom_ops
        _OPS["ops"] = _custom_ops
    return _OPS["ops"]


def _int8_dynamic_cutlass(linear) -> bool:
    sch = getattr(linear, "scheme", None)
    if sch is None or type(sch).__name__ != "CompressedTensorsW8A8Int8":
        return False
    if sch.is_static_input_scheme or not sch.input_symmetric:
        return False
    return type(getattr(sch, "kernel", None)).__name__ == "CutlassInt8ScaledMMLinearKernel"


def _norm_ok(norm) -> bool:
    return (type(norm).__name__ == "RMSNorm" and getattr(norm, "has_weight", True)
            and getattr(norm, "variance_size_override", None) is None)


def layer_uses_v3(layer) -> bool:
    return (_norm_ok(layer.input_layernorm) and _norm_ok(layer.post_attention_layernorm)
            and _int8_dynamic_cutlass(layer.self_attn.qkv_proj) and _int8_dynamic_cutlass(layer.mlp.gate_up_proj))


def linear_from_quant(linear, x_q, x_s, out_dtype):
    ops = _OPS["ops"]
    w_q, w_s, i_s, i_zp, azp_adj = linear.scheme.kernel._get_layer_params(linear)
    bias = linear.bias if not linear.skip_bias_add else None
    out = ops.cutlass_scaled_mm(x_q, w_q, scale_a=x_s, scale_b=w_s, out_dtype=out_dtype, bias=bias)
    return out


def decoder_layer_forward(self, positions, hidden_states, residual):
    if not layer_uses_v3(self):
        return _ORIG["decoder"](self, positions, hidden_states, residual)
    out_dtype = hidden_states.dtype
    if residual is None:
        residual = hidden_states
        x_q, x_s, _ = v3_norm_quant(hidden_states, None, self.input_layernorm.weight,
                                    self.input_layernorm.variance_epsilon)
    else:
        x_q, x_s, residual = v3_norm_quant(hidden_states, residual, self.input_layernorm.weight,
                                           self.input_layernorm.variance_epsilon)
    hidden_states = self.self_attn(positions=positions, hidden_states=(x_q, x_s, out_dtype))

    x_q, x_s, residual = v3_norm_quant(hidden_states, residual, self.post_attention_layernorm.weight,
                                       self.post_attention_layernorm.variance_epsilon)
    hidden_states = self.mlp((x_q, x_s, out_dtype))
    return hidden_states, residual


def attention_forward(self, positions, hidden_states):
    if not isinstance(hidden_states, tuple):
        return _ORIG["attn"](self, positions, hidden_states)
    qkv = linear_from_quant(self.qkv_proj, *hidden_states)
    q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
    q_by_head = q.view(*q.shape[:-1], q.shape[-1] // self.head_dim, self.head_dim)
    q_by_head = self.q_norm(q_by_head)
    q = q_by_head.view(q.shape)
    k_by_head = k.view(*k.shape[:-1], k.shape[-1] // self.head_dim, self.head_dim)
    k_by_head = self.k_norm(k_by_head)
    k = k_by_head.view(k.shape)
    q, k = self.rotary_emb(positions, q, k)
    attn_output = self.attn(q, k, v)
    output, _ = self.o_proj(attn_output)
    return output


def mlp_forward(self, x):
    if not isinstance(x, tuple):
        return _ORIG["mlp"](self, x)
    gate_up = linear_from_quant(self.gate_up_proj, *x)
    x = self.act_fn(gate_up)
    x, _ = self.down_proj(x)
    return x


def apply():
    if _ORIG:
        return
    _vllm_ops()
    from vllm.model_executor.models import qwen2, qwen3
    _ORIG["decoder"] = qwen3.Qwen3DecoderLayer.forward
    _ORIG["attn"] = qwen3.Qwen3Attention.forward
    _ORIG["mlp"] = qwen2.Qwen2MLP.forward
    qwen3.Qwen3DecoderLayer.forward = decoder_layer_forward
    qwen3.Qwen3Attention.forward = attention_forward
    qwen2.Qwen2MLP.forward = mlp_forward


def count_v3_layers(model) -> dict:
    n = tot = 0
    for m in model.modules():
        if type(m).__name__ == "Qwen3DecoderLayer":
            tot += 1
            n += int(layer_uses_v3(m))
    return {"decoder_layers": tot, "v3_layers": n}
