"""Single-graph shared-parameter compiled MoT layer for VideoDiT + ActionDiT.

Because all 30 VideoDiT blocks share identical parameter shapes and all 30 ActionDiT
blocks share identical parameter shapes, passing per-layer parameter tensors into one
pure-functional torch.compile(fullgraph=True) callable compiles ONCE for all 30 layers
and eliminates thousands of eager Python launches per step.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as F


def precompute_rope_cos_sin(freqs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert complex128/complex64 RoPE frequencies to contiguous FP32 (cos, sin) once."""
    f = freqs.to(torch.complex64) if freqs.dtype == torch.complex128 else freqs
    fr = torch.view_as_real(f)
    return fr[..., 0].contiguous(), fr[..., 1].contiguous()


def _apply_rope_cos_sin(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, num_heads: int) -> torch.Tensor:
    b, s, dim = x.shape
    hd = dim // num_heads
    xp = x.float().view(b, s, num_heads, hd // 2, 2)
    xr = xp[..., 0]
    xi = xp[..., 1]
    out_r = xr * cos - xi * sin
    out_i = xr * sin + xi * cos
    return torch.stack((out_r, out_i), dim=-1).reshape(b, s, dim).to(x.dtype)


def _split_mod(mod_param: torch.Tensor, t_mod: torch.Tensor):
    has_seq = t_mod.ndim == 4
    chunk_dim = 2 if has_seq else 1
    parts = (mod_param.to(dtype=t_mod.dtype) + t_mod).chunk(6, dim=chunk_dim)
    if not has_seq:
        return parts
    return tuple(p.squeeze(2) for p in parts)


def _sdpa_heads(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, num_heads: int, mask: Optional[torch.Tensor]) -> torch.Tensor:
    b, sq, dim = q.shape
    sk = k.shape[1]
    hd = dim // num_heads
    qh = q.view(b, sq, num_heads, hd).transpose(1, 2)
    kh = k.view(b, sk, num_heads, hd).transpose(1, 2)
    vh = v.view(b, sk, num_heads, hd).transpose(1, 2)
    out = F.scaled_dot_product_attention(qh, kh, vh, attn_mask=mask)
    return out.transpose(1, 2).reshape(b, sq, dim)


def extract_block_params(block) -> tuple[torch.Tensor, ...]:
    """Extract the 27 parameter tensors of a DiTBlock in fixed positional order."""
    sa = block.self_attn
    ca = block.cross_attn
    return (
        block.modulation,
        sa.q.weight, sa.q.bias,
        sa.k.weight, sa.k.bias,
        sa.v.weight, sa.v.bias,
        sa.o.weight, sa.o.bias,
        sa.norm_q.weight, sa.norm_k.weight,
        ca.q.weight, ca.q.bias,
        ca.k.weight, ca.k.bias,
        ca.v.weight, ca.v.bias,
        ca.o.weight, ca.o.bias,
        ca.norm_q.weight, ca.norm_k.weight,
        block.norm3.weight, block.norm3.bias,
        block.ffn[0].weight, block.ffn[0].bias,
        block.ffn[2].weight, block.ffn[2].bias,
    )


def _expert_prepare(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    t_mod: torch.Tensor,
    num_heads: int,
    eps: float,
    mod_p: torch.Tensor,
    sq_w: torch.Tensor, sq_b: torch.Tensor,
    sk_w: torch.Tensor, sk_b: torch.Tensor,
    sv_w: torch.Tensor, sv_b: torch.Tensor,
    snq_w: torch.Tensor, snk_w: torch.Tensor,
):
    shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = _split_mod(mod_p, t_mod)
    d = x.shape[-1]
    h = F.layer_norm(x, (d,), None, None, eps)
    attn_in = h * (1 + scale_msa) + shift_msa
    q_dim = snq_w.shape[0]
    q = F.rms_norm(F.linear(attn_in, sq_w, sq_b), (q_dim,), snq_w, eps)
    k = F.rms_norm(F.linear(attn_in, sk_w, sk_b), (q_dim,), snk_w, eps)
    v = F.linear(attn_in, sv_w, sv_b)
    q = _apply_rope_cos_sin(q, cos, sin, num_heads)
    k = _apply_rope_cos_sin(k, cos, sin, num_heads)
    return q, k, v, gate_msa, shift_mlp, scale_mlp, gate_mlp


def _expert_post(
    residual_x: torch.Tensor,
    mixed_slice: torch.Tensor,
    gate_msa: torch.Tensor,
    shift_mlp: torch.Tensor,
    scale_mlp: torch.Tensor,
    gate_mlp: torch.Tensor,
    ctx: Optional[torch.Tensor],
    ctx_mask: Optional[torch.Tensor],
    row_enabled: Optional[torch.Tensor],
    qmask: Optional[torch.Tensor],
    num_heads: int,
    eps: float,
    so_w: torch.Tensor, so_b: torch.Tensor,
    cq_w: torch.Tensor, cq_b: torch.Tensor,
    ck_w: torch.Tensor, ck_b: torch.Tensor,
    cv_w: torch.Tensor, cv_b: torch.Tensor,
    co_w: torch.Tensor, co_b: torch.Tensor,
    cnq_w: torch.Tensor, cnk_w: torch.Tensor,
    n3_w: torch.Tensor, n3_b: torch.Tensor,
    f0_w: torch.Tensor, f0_b: torch.Tensor,
    f2_w: torch.Tensor, f2_b: torch.Tensor,
) -> torch.Tensor:
    d = residual_x.shape[-1]
    x = residual_x + gate_msa * F.linear(mixed_slice, so_w, so_b)
    if ctx is not None:
        h3 = F.layer_norm(x, (d,), n3_w, n3_b, eps)
        q_dim = cnq_w.shape[0]
        cq = F.rms_norm(F.linear(h3, cq_w, cq_b), (q_dim,), cnq_w, eps)
        ck = F.rms_norm(F.linear(ctx, ck_w, ck_b), (q_dim,), cnk_w, eps)
        cv = F.linear(ctx, cv_w, cv_b)
        cross_out = F.linear(_sdpa_heads(cq, ck, cv, num_heads, ctx_mask), co_w, co_b)
        if row_enabled is not None:
            cross_out = cross_out * row_enabled.to(dtype=cross_out.dtype)
        x = x + cross_out
    h2 = F.layer_norm(x, (d,), None, None, eps)
    mlp_in = h2 * (1 + scale_mlp) + shift_mlp
    mlp_out = F.linear(F.gelu(F.linear(mlp_in, f0_w, f0_b), approximate="tanh"), f2_w, f2_b)
    x = x + gate_mlp * mlp_out
    if qmask is not None:
        x = torch.where(qmask.unsqueeze(-1), x, torch.zeros((), dtype=x.dtype, device=x.device))
    return x


def mot_fused_layer_functional(
    vx: torch.Tensor,
    ax: torch.Tensor,
    attn_mask: torch.Tensor,
    v_cos: torch.Tensor,
    v_sin: torch.Tensor,
    a_cos: torch.Tensor,
    a_sin: torch.Tensor,
    v_tmod: torch.Tensor,
    a_tmod: torch.Tensor,
    v_ctx: Optional[torch.Tensor],
    v_cmask: Optional[torch.Tensor],
    v_row_en: Optional[torch.Tensor],
    a_ctx: Optional[torch.Tensor],
    a_cmask: Optional[torch.Tensor],
    a_row_en: Optional[torch.Tensor],
    v_qmask: Optional[torch.Tensor],
    a_qmask: Optional[torch.Tensor],
    num_heads: int,
    v_eps: float,
    a_eps: float,
    # 27 video block params
    v_mod, vsq_w, vsq_b, vsk_w, vsk_b, vsv_w, vsv_b, vso_w, vso_b, vsnq_w, vsnk_w,
    vcq_w, vcq_b, vck_w, vck_b, vcv_w, vcv_b, vco_w, vco_b, vcnq_w, vcnk_w,
    vn3_w, vn3_b, vf0_w, vf0_b, vf2_w, vf2_b,
    # 27 action block params
    a_mod, asq_w, asq_b, ask_w, ask_b, asv_w, asv_b, aso_w, aso_b, asnq_w, asnk_w,
    acq_w, acq_b, ack_w, ack_b, acv_w, acv_b, aco_w, aco_b, acnq_w, acnk_w,
    an3_w, an3_b, af0_w, af0_b, af2_w, af2_b,
) -> tuple[torch.Tensor, torch.Tensor]:
    vq, vk, vv, v_gmsa, v_smlp, v_scmlp, v_gmlp = _expert_prepare(
        vx, v_cos, v_sin, v_tmod, num_heads, v_eps,
        v_mod, vsq_w, vsq_b, vsk_w, vsk_b, vsv_w, vsv_b, vsnq_w, vsnk_w,
    )
    aq, ak, av, a_gmsa, a_smlp, a_scmlp, a_gmlp = _expert_prepare(
        ax, a_cos, a_sin, a_tmod, num_heads, a_eps,
        a_mod, asq_w, asq_b, ask_w, ask_b, asv_w, asv_b, asnq_w, asnk_w,
    )
    v_len = vx.shape[1]
    q_cat = torch.cat((vq, aq), dim=1)
    k_cat = torch.cat((vk, ak), dim=1)
    v_cat = torch.cat((vv, av), dim=1)
    mixed = _sdpa_heads(q_cat, k_cat, v_cat, num_heads, attn_mask)
    v_out = _expert_post(
        vx, mixed[:, :v_len, :], v_gmsa, v_smlp, v_scmlp, v_gmlp,
        v_ctx, v_cmask, v_row_en, v_qmask, num_heads, v_eps,
        vso_w, vso_b, vcq_w, vcq_b, vck_w, vck_b, vcv_w, vcv_b, vco_w, vco_b,
        vcnq_w, vcnk_w, vn3_w, vn3_b, vf0_w, vf0_b, vf2_w, vf2_b,
    )
    a_out = _expert_post(
        ax, mixed[:, v_len:, :], a_gmsa, a_smlp, a_scmlp, a_gmlp,
        a_ctx, a_cmask, a_row_en, a_qmask, num_heads, a_eps,
        aso_w, aso_b, acq_w, acq_b, ack_w, ack_b, acv_w, acv_b, aco_w, aco_b,
        acnq_w, acnk_w, an3_w, an3_b, af0_w, af0_b, af2_w, af2_b,
    )
    return v_out, a_out


_COMPILED_CACHE: dict[str, object] = {}


def get_compiled_mot_layer(mode: str):
    if mode == "layer_cudagraph":
        raise ValueError(
            "PHOENIX_OPT_COMPILE_MOT=layer_cudagraph is unsupported: CUDAGraphs overwrites saved outputs "
            "across the 30 shared MoT layer calls before backward. Use 'layer' instead."
        )
    if mode not in _COMPILED_CACHE:
        if mode == "layer_autotune":
            fn = torch.compile(mot_fused_layer_functional, backend="inductor", mode="max-autotune-no-cudagraphs", dynamic=False, fullgraph=True)
        else:
            fn = torch.compile(mot_fused_layer_functional, backend="inductor", mode="default", dynamic=False, fullgraph=True)
        _COMPILED_CACHE[mode] = fn
    return _COMPILED_CACHE[mode]
