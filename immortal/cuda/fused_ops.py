"""Fused BF16/FP32 CUDA RMSNorm and SwiGLU Gate (Forward + Backward)."""
from __future__ import annotations

import pathlib

import torch

from immortal.cuda.runtime import load_cu_file

CSRC_DIR = pathlib.Path(__file__).resolve().parent / "csrc"

_FUSED_MOD = None
_K_RMS_FWD_BF16 = None
_K_RMS_FWD_F32 = None
_K_RMS_BWD_BF16 = None
_K_RMS_BWD_F32 = None
_K_SWI_FWD_BF16 = None
_K_SWI_FWD_F32 = None
_K_SWI_BWD_BF16 = None
_K_SWI_BWD_F32 = None


def _ensure_fused():
    global _FUSED_MOD
    global _K_RMS_FWD_BF16, _K_RMS_FWD_F32, _K_RMS_BWD_BF16, _K_RMS_BWD_F32
    global _K_SWI_FWD_BF16, _K_SWI_FWD_F32, _K_SWI_BWD_BF16, _K_SWI_BWD_F32
    if _FUSED_MOD is None:
        _FUSED_MOD = load_cu_file(CSRC_DIR / "fused_ops.cu")
        _K_RMS_FWD_BF16 = _FUSED_MOD.kernel("rms_norm_fwd_bf16_kernel", "ppppiif")
        _K_RMS_FWD_F32  = _FUSED_MOD.kernel("rms_norm_fwd_f32_kernel",  "ppppiif")
        _K_RMS_BWD_BF16 = _FUSED_MOD.kernel("rms_norm_bwd_bf16_kernel", "ppppppii")
        _K_RMS_BWD_F32  = _FUSED_MOD.kernel("rms_norm_bwd_f32_kernel",  "ppppppii")
        _K_SWI_FWD_BF16 = _FUSED_MOD.kernel("swiglu_fwd_bf16_kernel",   "ppii")
        _K_SWI_FWD_F32  = _FUSED_MOD.kernel("swiglu_fwd_f32_kernel",    "ppii")
        _K_SWI_BWD_BF16 = _FUSED_MOD.kernel("swiglu_bwd_bf16_kernel",   "pppii")
        _K_SWI_BWD_F32  = _FUSED_MOD.kernel("swiglu_bwd_f32_kernel",    "pppii")


class _FusedRMSNormFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
        _ensure_fused()
        orig_shape = x.shape
        D = orig_shape[-1]
        x2 = x.contiguous().view(-1, D)
        N = x2.shape[0]
        w = weight.to(dtype=x2.dtype).contiguous()
        y = torch.empty_like(x2)
        rinv = torch.empty((N,), dtype=torch.float32, device=x.device)

        grid = min(N, 2048)
        if x2.dtype == torch.bfloat16:
            _K_RMS_FWD_BF16(grid, 256, x2, w, y, rinv, N, D, float(eps))
        elif x2.dtype == torch.float32:
            _K_RMS_FWD_F32(grid, 256, x2, w, y, rinv, N, D, float(eps))
        else:
            raise ValueError(f"Unsupported dtype={x2.dtype}")

        ctx.save_for_backward(x2, w, rinv)
        ctx.weight_dtype = weight.dtype
        return y.view(orig_shape)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        _ensure_fused()
        x2, w, rinv = ctx.saved_tensors
        orig_shape = grad_y.shape
        D = orig_shape[-1]
        dy2 = grad_y.contiguous().view(-1, D)
        N = dy2.shape[0]

        dx = torch.empty_like(x2)
        dw = torch.zeros((D,), dtype=torch.float32, device=x2.device)
        grid = min(N, 256)
        if x2.dtype == torch.bfloat16:
            _K_RMS_BWD_BF16(grid, 256, dy2, x2, w, rinv, dx, dw, N, D)
        else:
            _K_RMS_BWD_F32(grid, 256, dy2, x2, w, rinv, dx, dw, N, D)

        return dx.view(orig_shape), dw.to(ctx.weight_dtype), None


class _FusedSwiGLUGateFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, ab: torch.Tensor) -> torch.Tensor:
        _ensure_fused()
        orig_shape = ab.shape
        F2 = orig_shape[-1]
        assert F2 % 2 == 0
        Fdim = F2 // 2
        ab2 = ab.contiguous().view(-1, F2)
        N = ab2.shape[0]
        y = torch.empty((N, Fdim), dtype=ab2.dtype, device=ab2.device)

        total = N * Fdim
        grid = (total + 255) // 256
        if ab2.dtype == torch.bfloat16:
            _K_SWI_FWD_BF16(grid, 256, ab2, y, N, Fdim)
        elif ab2.dtype == torch.float32:
            _K_SWI_FWD_F32(grid, 256, ab2, y, N, Fdim)
        else:
            raise ValueError(f"Unsupported dtype={ab2.dtype}")

        ctx.save_for_backward(ab2)
        return y.view(*orig_shape[:-1], Fdim)

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor):
        _ensure_fused()
        (ab2,) = ctx.saved_tensors
        N, F2 = ab2.shape
        Fdim = F2 // 2
        dy2 = grad_y.contiguous().view(N, Fdim)
        dab = torch.empty_like(ab2)

        total = N * Fdim
        grid = (total + 255) // 256
        if ab2.dtype == torch.bfloat16:
            _K_SWI_BWD_BF16(grid, 256, dy2, ab2, dab, N, Fdim)
        else:
            _K_SWI_BWD_F32(grid, 256, dy2, ab2, dab, N, Fdim)

        return dab.view(*grad_y.shape[:-1], F2)


def fused_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return _FusedRMSNormFn.apply(x, weight, eps)


def fused_swiglu_gate(ab: torch.Tensor) -> torch.Tensor:
    return _FusedSwiGLUGateFn.apply(ab)
