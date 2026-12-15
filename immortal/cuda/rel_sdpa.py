"""High-speed Relation-Biased Multi-Head SDPA (CUDA shared-memory bias + CUTLASS SDPA).

Uses NVRTC CUDA kernels (rel_bias_ops.cu) to materialize the 7-segment Mahjong
relation bias directly from shared memory (~0.25 ms at B=1024, S=104, H=8) and
reduces dBias -> dRelTbl in shared memory (675x fewer global atomics), paired
with PyTorch's CUTLASS F.scaled_dot_product_attention (Tensor Cores).
"""
from __future__ import annotations

import pathlib

import torch
import torch.nn.functional as F

from immortal.cuda.runtime import load_cu_file

CSRC_DIR = pathlib.Path(__file__).resolve().parent / "csrc"

_REL_MOD = None
_K_BUILD_BF16 = None
_K_BUILD_F32 = None
_K_RED_BF16 = None
_K_RED_F32 = None


def _ensure_kernels():
    global _REL_MOD, _K_BUILD_BF16, _K_BUILD_F32, _K_RED_BF16, _K_RED_F32
    if _REL_MOD is None:
        _REL_MOD = load_cu_file(CSRC_DIR / "rel_bias_ops.cu")
        _K_BUILD_BF16 = _REL_MOD.kernel("build_rel_bias_bf16_kernel", "pppppiii")
        _K_BUILD_F32 = _REL_MOD.kernel("build_rel_bias_f32_kernel", "pppppiii")
        _K_RED_BF16 = _REL_MOD.kernel("reduce_drel_bf16_kernel", "pppppiii")
        _K_RED_F32 = _REL_MOD.kernel("reduce_drel_f32_kernel", "pppppiii")


class _RelBiasFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        rel_tbl: torch.Tensor,    # [112, H]
        rel_attr: torch.Tensor,   # [B, S, 9] uint8
        mask: torch.Tensor,       # [B, S] uint8
        tile_rel: torch.Tensor,   # [34*34] uint8
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        _ensure_kernels()
        rel_attr = rel_attr.contiguous()
        mask = mask.contiguous()
        tile_rel = tile_rel.contiguous()
        rel_tbl_f32 = rel_tbl.to(torch.float32).contiguous()

        B, S, _ = rel_attr.shape
        H = rel_tbl.shape[1]
        assert S <= 192, f"Sequence length S={S} exceeds REL_MAX_S=192"

        bias = torch.empty((B, H, S, S), dtype=out_dtype, device=rel_tbl.device)
        if out_dtype == torch.bfloat16:
            _K_BUILD_BF16((B, H, 1), (256, 1, 1), rel_attr, mask, rel_tbl_f32, tile_rel, bias, B, S, H)
        elif out_dtype == torch.float32:
            _K_BUILD_F32((B, H, 1), (256, 1, 1), rel_attr, mask, rel_tbl_f32, tile_rel, bias, B, S, H)
        else:
            raise ValueError(f"Unsupported out_dtype={out_dtype}; use bfloat16 or float32")

        ctx.save_for_backward(rel_attr, mask, tile_rel)
        ctx.rel_tbl_dtype = rel_tbl.dtype
        ctx.H = H
        ctx.out_dtype = out_dtype
        return bias

    @staticmethod
    def backward(ctx, grad_bias: torch.Tensor):
        _ensure_kernels()
        rel_attr, mask, tile_rel = ctx.saved_tensors
        grad_bias = grad_bias.contiguous()
        B, S, _ = rel_attr.shape
        H = ctx.H

        grad_rel = torch.zeros((112, H), dtype=torch.float32, device=grad_bias.device)
        if grad_bias.dtype == torch.bfloat16:
            _K_RED_BF16((B, H, 1), (256, 1, 1), grad_bias, rel_attr, mask, tile_rel, grad_rel, B, S, H)
        elif grad_bias.dtype == torch.float32:
            _K_RED_F32((B, H, 1), (256, 1, 1), grad_bias, rel_attr, mask, tile_rel, grad_rel, B, S, H)
        else:
            grad_bias_f32 = grad_bias.float().contiguous()
            _K_RED_F32((B, H, 1), (256, 1, 1), grad_bias_f32, rel_attr, mask, tile_rel, grad_rel, B, S, H)

        return grad_rel.to(ctx.rel_tbl_dtype), None, None, None, None


def build_rel_bias(
    rel_tbl: torch.Tensor,
    rel_attr: torch.Tensor,
    mask: torch.Tensor,
    tile_rel: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Build [B, H, S, S] relation+mask additive bias with fast shared-mem backward."""
    return _RelBiasFn.apply(rel_tbl, rel_attr, mask, tile_rel, out_dtype)


try:
    from torch.nn.attention import SDPBackend, sdpa_kernel as _sdpa_kernel
    _USE_NEW_SDPA_CTX = True
except ImportError:
    _USE_NEW_SDPA_CTX = False


def rel_sdpa(
    q: torch.Tensor,          # [B, H, S, D]
    k: torch.Tensor,          # [B, H, S, D]
    v: torch.Tensor,          # [B, H, S, D]
    mask: torch.Tensor,       # [B, S] uint8
    rel_attr: torch.Tensor,   # [B, S, 9] uint8
    rel_tbl: torch.Tensor,    # [112, H]
    tile_rel: torch.Tensor,   # [34*34] uint8
) -> torch.Tensor:
    """Relation-biased multi-head SDPA returning [B, H, S, D]."""
    bias = build_rel_bias(rel_tbl, rel_attr, mask, tile_rel, q.dtype)
    if _USE_NEW_SDPA_CTX:
        with _sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
