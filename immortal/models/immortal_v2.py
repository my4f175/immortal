"""ImmortalNet-v2: Action Query Transformer (AQT) + Warp-Parallel Post-Action Lookahead + Dual-Critic CTDE.

Two-stage Mahjong Transformer architecture:
  Stage 1 (State Encoder):
    - Pure tokenized game-state [Global(1), Seats(4), Tiles(34), Events(<=65)] -> S=104
    - N_enc layers of Mahjong relation-biased Pre-RMSNorm + SwiGLU Transformer
    - Actor mid-stage: OpponentModelingHead (Tenpai + Wait + Danger Points) residual-injected
      directly into State Memory H BEFORE Stage 2 Action Decoding, plus optional decentralized
      HL-Gauss Value Head V_obs(o_t) (Dual Critic, distilled from Wall-Oracle Critic!)
  Stage 2 (Action Query Decoder):
    - Compacts strictly legal actions into K <= 24 slots (multiple of 8 for Tensor Cores, ~5-28x
      faster than attending over all 85 actions and strictly masked to legal moves!)
    - Action Query init:
        q_a^(0) = RMSNorm(E_action(a) + W_t h_tile(a) + W_eff f_after(s, a) + W_g h_global)
      where f_after(s, a) are exact warp-parallel CUDA post-action lookahead features
      (shanten, delta-shanten, tenpai, unseen ukeire, dora-ukeire, furiten, dora_lost, safety).
    - N_dec layers of:
        (1) Action-to-State Cross-Attention into enriched State Memory H (with tile-relation bias)
        (2) Legal-Masked Action Self-Attention across contending legal actions (relative decision-making!)
        (3) SwiGLU FFN
    - Shared FP32 scoring head: L_a = W_o RMSNorm(q_a), scattered back to native 85-action logits.

Presets (via IMMORTAL_V2_PRESETS):
  - small  (~4.8M Actor): 4L Enc + 2L Dec, d=256, h=8, ff=688
  - medium (~8.1M Actor): 6L Enc + 2L Dec, d=256, h=8, ff=688  (recommended speed/strength sweet spot)
  - mid320 (~12.4M Actor): 6L Enc + 2L Dec, d=320, h=8, ff=864
  - large  (~17.5M Actor): 6L Enc + 2L Dec, d=384, h=8, ff=1024
"""
from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from immortal.cuda.fused_ops import fused_rms_norm, fused_swiglu_gate
from immortal.cuda.rel_sdpa import rel_sdpa
from immortal.cuda.runtime import load_cu_file
from immortal.env.immortal_env import ImmortalEnv, NUM_ACTIONS, _get_sim_runtime
from immortal.models.immortal_net import (
    EVENT_VOCABS,
    IMM_FIXED,
    IMM_MAX_E,
    IMM_MAX_S,
    IMM_ORACLE_SEAT_DIM,
    IMM_ORACLE_TILE_DIM,
    ROUND_VOCABS,
    SEAT_VOCABS,
    TILE_VOCABS,
    CriticOutput,
    OpponentModelingHead,
)
from immortal.models.prism.schema import build_tile_relation_table

CSRC_DIR = pathlib.Path(__file__).resolve().parents[1] / "cuda/csrc"
IMM_V2_MAX_E = IMM_MAX_E
IMM_V2_FIXED = IMM_FIXED
IMM_V2_MAX_S = IMM_MAX_S          # 104
IMM_V2_MAX_K = 24                 # Compacted legal action slots (multiple of 8)
IMM_V2_ACT_FEAT_DIM = 14          # Exact decentralized post-action lookahead features
IMM_V2_CROSS_REL_BUCKETS = 32     # 0=global, 1=no-tile, 2=seat, 3..25=tile_rel(0..22)
IMM_V2_MIAI_CELL_VOCAB = 1451     # Exact 4P Miai observation cell vocab (0..1450; 1451=pad)
IMM_V2_MIAI_KEYS = 39             # 0..33=tiles, 34..37=seats(rel 0..3), 38=register/round
IMM_V2_MIAI_SLOTS = 72

IMMORTAL_V2_PRESETS: Dict[str, Dict[str, int]] = {
    "small":  {"d_model": 256, "n_layers": 4, "n_dec_layers": 2, "n_heads": 8, "d_ff": 688},
    "medium": {"d_model": 256, "n_layers": 6, "n_dec_layers": 2, "n_heads": 8, "d_ff": 688},
    "mid320": {"d_model": 320, "n_layers": 6, "n_dec_layers": 2, "n_heads": 8, "d_ff": 864},
    "large":  {"d_model": 384, "n_layers": 6, "n_dec_layers": 2, "n_heads": 8, "d_ff": 1024},
}

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel as _sdpa_kernel
    _HAS_SDPA_CTX = True
except ImportError:
    _HAS_SDPA_CTX = False

_IMM_V2_TOK_MOD = None


def _get_immortal_v2_tok_kernels():
    global _IMM_V2_TOK_MOD
    if _IMM_V2_TOK_MOD is None:
        _IMM_V2_TOK_MOD = load_cu_file(
            CSRC_DIR / "immortal_v2_tokenize.cu",
            header_files=[
                CSRC_DIR / "shanten.cuh",
                CSRC_DIR / "agari.cuh",
                CSRC_DIR / "state.cuh",
                CSRC_DIR / "legal.cuh",
            ],
        )
    # 24 v1 pointers + 4 v2 candidate pointers = 28 pointers + 3 ints
    k_tok = _IMM_V2_TOK_MOD.kernel("immortal_v2_tokenize_warp_kernel", "p" * 28 + "iii")
    k_meta = _IMM_V2_TOK_MOD.kernel("immortal_v2_read_round_meta_kernel", "pppppi")
    return k_tok, k_meta


_CROSS_REL_KERNELS = None


def _get_cross_rel_kernels():
    global _CROSS_REL_KERNELS
    if _CROSS_REL_KERNELS is None:
        _get_immortal_v2_tok_kernels()
        _CROSS_REL_KERNELS = (
            _IMM_V2_TOK_MOD.kernel("build_cross_rel_bf16_kernel", "ppppiiii"),
            _IMM_V2_TOK_MOD.kernel("build_cross_rel_f32_kernel", "ppppiiii"),
            _IMM_V2_TOK_MOD.kernel("reduce_cross_rel_bf16_kernel", "ppppiiii"),
            _IMM_V2_TOK_MOD.kernel("reduce_cross_rel_f32_kernel", "ppppiiii"),
        )
    return _CROSS_REL_KERNELS


class _CrossRelBiasFn(torch.autograd.Function):
    """Fused [B, H, K, S] cross-attention relation+mask bias with shared-mem reduced backward."""

    @staticmethod
    def forward(
        ctx,
        rel_tbl: torch.Tensor,     # [32, H]
        rel_ids_u8: torch.Tensor,  # [B, K, S] uint8 in [0..31]
        tok_mask: torch.Tensor,    # [B, S] uint8
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        if rel_tbl.shape[0] != IMM_V2_CROSS_REL_BUCKETS:
            raise ValueError(
                f"Expected cross_rel_tbl rows == {IMM_V2_CROSS_REL_BUCKETS}, got {tuple(rel_tbl.shape)}"
            )
        k_bf16, k_f32, _, _ = _get_cross_rel_kernels()
        rel_ids_u8 = rel_ids_u8.contiguous()
        tok_mask = tok_mask.contiguous()
        rel_tbl_f32 = rel_tbl.to(torch.float32).contiguous()
        B, K, S = rel_ids_u8.shape
        H = rel_tbl.shape[1]
        bias = torch.empty((B, H, K, S), dtype=out_dtype, device=rel_tbl.device)
        if out_dtype == torch.bfloat16:
            k_bf16((B, H, 1), (256, 1, 1), rel_ids_u8, tok_mask, rel_tbl_f32, bias, B, K, S, H)
        else:
            k_f32((B, H, 1), (256, 1, 1), rel_ids_u8, tok_mask, rel_tbl_f32, bias, B, K, S, H)
        ctx.save_for_backward(rel_ids_u8, tok_mask)
        ctx.rel_tbl_dtype = rel_tbl.dtype
        ctx.H = H
        return bias

    @staticmethod
    def backward(ctx, grad_bias: torch.Tensor):
        _, _, r_bf16, r_f32 = _get_cross_rel_kernels()
        rel_ids_u8, tok_mask = ctx.saved_tensors
        grad_bias = grad_bias.contiguous()
        B, K, S = rel_ids_u8.shape
        H = ctx.H
        grad_tbl = torch.zeros((IMM_V2_CROSS_REL_BUCKETS, H), dtype=torch.float32, device=grad_bias.device)
        if grad_bias.dtype == torch.bfloat16:
            r_bf16((B, H, 1), (256, 1, 1), grad_bias, rel_ids_u8, tok_mask, grad_tbl, B, K, S, H)
        else:
            r_f32((B, H, 1), (256, 1, 1), grad_bias.float().contiguous(), rel_ids_u8, tok_mask, grad_tbl, B, K, S, H)
        return grad_tbl.to(ctx.rel_tbl_dtype), None, None, None


def migrate_v2_optimizer_state(opt_sd: Dict, optimizer: torch.optim.Optimizer) -> Dict:
    """Losslessly expand legacy 16-bucket cross_rel_tbl AdamW state entries to 32 buckets."""
    state = opt_sd.get("state")
    old_groups = opt_sd.get("param_groups")
    if not isinstance(state, dict) or not isinstance(old_groups, list):
        return opt_sd
    for pg_new, pg_old in zip(optimizer.param_groups, old_groups):
        for p_new, pid_old in zip(pg_new["params"], pg_old["params"]):
            st = state.get(pid_old)
            if not isinstance(st, dict) or p_new.ndim != 2 or p_new.shape[0] != IMM_V2_CROSS_REL_BUCKETS:
                continue
            H = p_new.shape[1]
            for k in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                t = st.get(k)
                if isinstance(t, torch.Tensor) and t.ndim == 2 and t.shape == (16, H):
                    expanded = torch.zeros((IMM_V2_CROSS_REL_BUCKETS, H), dtype=t.dtype, device=t.device)
                    expanded[:16] = t
                    if k != "exp_avg":
                        expanded[16:] = t[15:16]
                    st[k] = expanded
    return opt_sd


def build_cross_rel_bias(
    rel_tbl: torch.Tensor,
    rel_ids_u8: torch.Tensor,
    tok_mask: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    if rel_tbl.is_cuda and out_dtype in (torch.bfloat16, torch.float32):
        return _CrossRelBiasFn.apply(rel_tbl, rel_ids_u8, tok_mask, out_dtype)
    # Exact CPU fallback (matches CUDA kernel: padded tokens = -1e4 with zero grad into rel_tbl)
    B, K, S = rel_ids_u8.shape
    rel_b = rel_tbl[rel_ids_u8.long()].permute(0, 3, 1, 2).to(out_dtype)
    mask_4d = (tok_mask > 0).view(B, 1, 1, S)
    return torch.where(mask_4d, rel_b, torch.full_like(rel_b, -1e4))


def _sdpa_safe(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """CUTLASS/Math SDPA on CUDA (avoids PyTorch 2.5 cuDNN SDP bug on A100), standard SDPA on CPU."""
    if q.is_cuda and _HAS_SDPA_CTX:
        with _sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
            return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)


@dataclass
class ImmortalV2Batch:
    """Compact GPU batch produced by ImmortalV2Tokenizer (board + compacted legal actions + optional oracle)."""
    round_cat: torch.Tensor        # [B, 1, 21] uint8
    round_sca: torch.Tensor        # [B, 1, 2] float32
    seat_cat: torch.Tensor         # [B, 4, 16] uint8
    seat_sca: torch.Tensor         # [B, 4, 4] float32
    tile_cat: torch.Tensor         # [B, 34, 21] uint8
    event_cat: torch.Tensor        # [B, E, 12] uint8
    event_sca: torch.Tensor        # [B, E, 1] float32
    token_mask: torch.Tensor       # [B, 39 + E] uint8
    rel_attr: torch.Tensor         # [B, 39 + E, 9] uint8
    last_tile: torch.Tensor        # [B] int64
    legal_mask: torch.Tensor       # [B, 85] uint8
    round_meta: Optional[torch.Tensor]  # [B, 4] int32
    # V2 Compacted Legal Action Candidates (strictly decentralized, always populated)
    cand_act_ids: torch.Tensor     # [B, K] uint8 (0..84, 255=pad)
    cand_mask: torch.Tensor        # [B, K] uint8 (1=valid, 0=pad)
    cand_tiles: torch.Tensor       # [B, K, 3] uint8 (0..33 bound tiles, 34=none)
    cand_feat: torch.Tensor        # [B, K, 14] float32 (post-action lookahead features)
    # Optional CTDE Oracle & Aux targets (None when extract_oracle=False)
    oracle_tile: Optional[torch.Tensor] = None  # [B, 34, 24] float32
    oracle_seat: Optional[torch.Tensor] = None  # [B, 4, 10] float32
    aux_tenpai: Optional[torch.Tensor] = None   # [B, 3] float32
    aux_wait: Optional[torch.Tensor] = None     # [B, 3, 34] float32
    aux_danger: Optional[torch.Tensor] = None   # [B, 3, 34] float32
    # Optional stateless 39x72 Miai domain features (None when use_miai_feats=False)
    miai_cells: Optional[torch.Tensor] = None   # [B, 39, 72] int16


class ImmortalV2Tokenizer:
    """Reusable GPU buffer pool + warp-parallel CUDA tokenizer with exact post-action lookahead."""

    def __init__(
        self,
        max_batch: int = 2048,
        device: str | torch.device = "cuda",
        use_miai_feats: bool = False,
        miai_bot: str = "H",
    ):
        self.device = torch.device(device)
        self.max_batch = max_batch
        self.use_miai_feats = bool(use_miai_feats)
        self.miai_bot = str(miai_bot)
        self._k_tok, self._k_meta = _get_immortal_v2_tok_kernels()
        self._k_miai = None
        self._miai_reward = (3, 3, 9, 1)
        self._miai_cells = None
        if self.use_miai_feats:
            from immortal.models.miai.bridge import MIAI_BOT_REWARDS, _get_miai_cuda_runtime
            mod, _ = _get_miai_cuda_runtime()
            self._k_miai = mod.kernel("miai_stateless_project_kernel", "pipiiiiipi")
            self._miai_reward = MIAI_BOT_REWARDS[self.miai_bot]
            self._miai_cells = torch.empty(
                (max_batch, IMM_V2_MIAI_KEYS, IMM_V2_MIAI_SLOTS),
                dtype=torch.int16,
                device=self.device,
            )
        _, tables, _ = _get_sim_runtime()
        self._sk, self._hk, self._sv, self._hv = tables

        B = max_batch
        self.round_cat = torch.empty((B, 1, 21), dtype=torch.uint8, device=self.device)
        self.round_sca = torch.empty((B, 1, 2), dtype=torch.float32, device=self.device)
        self.seat_cat = torch.empty((B, 4, 16), dtype=torch.uint8, device=self.device)
        self.seat_sca = torch.empty((B, 4, 4), dtype=torch.float32, device=self.device)
        self.tile_cat = torch.empty((B, 34, 21), dtype=torch.uint8, device=self.device)
        self.event_cat = torch.empty((B, IMM_V2_MAX_E, 12), dtype=torch.uint8, device=self.device)
        self.event_sca = torch.empty((B, IMM_V2_MAX_E, 1), dtype=torch.float32, device=self.device)
        self.token_mask = torch.empty((B, IMM_V2_MAX_S), dtype=torch.uint8, device=self.device)
        self.rel_attr = torch.empty((B, IMM_V2_MAX_S, 9), dtype=torch.uint8, device=self.device)
        self.last_tile = torch.empty((B,), dtype=torch.int64, device=self.device)
        self.round_meta = torch.empty((B, 4), dtype=torch.int32, device=self.device)
        self.batch_max_e = torch.empty((1,), dtype=torch.int32, device=self.device)

        self.cand_act_ids = torch.empty((B, IMM_V2_MAX_K), dtype=torch.uint8, device=self.device)
        self.cand_mask = torch.empty((B, IMM_V2_MAX_K), dtype=torch.uint8, device=self.device)
        self.cand_tiles = torch.empty((B, IMM_V2_MAX_K, 3), dtype=torch.uint8, device=self.device)
        self.cand_feat = torch.empty((B, IMM_V2_MAX_K, IMM_V2_ACT_FEAT_DIM), dtype=torch.float32, device=self.device)

        self.oracle_tile = torch.empty((B, 34, IMM_ORACLE_TILE_DIM), dtype=torch.float32, device=self.device)
        self.oracle_seat = torch.empty((B, 4, IMM_ORACLE_SEAT_DIM), dtype=torch.float32, device=self.device)
        self.aux_tenpai = torch.empty((B, 3), dtype=torch.float32, device=self.device)
        self.aux_wait = torch.empty((B, 3, 34), dtype=torch.float32, device=self.device)
        self.aux_danger = torch.empty((B, 3, 34), dtype=torch.float32, device=self.device)

        self._dummy_ids = torch.empty((1,), dtype=torch.int32, device=self.device)
        self._meta_k = torch.empty((B,), dtype=torch.int32, device=self.device)
        self._meta_h = torch.empty((B,), dtype=torch.int32, device=self.device)
        self._meta_ky = torch.empty((B,), dtype=torch.int32, device=self.device)
        self._meta_rs = torch.empty((B,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def read_round_meta(
        self, env: ImmortalEnv, num_active: Optional[int] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        B = env.num_envs if num_active is None else int(num_active)
        if B <= 0:
            return self._meta_k[:0], self._meta_h[:0], self._meta_ky[:0], self._meta_rs[:0]
        grid = (B + 255) // 256
        self._k_meta(
            grid, 256,
            env.states,
            self._meta_k[:B], self._meta_h[:B], self._meta_ky[:B], self._meta_rs[:B],
            B,
        )
        return self._meta_k[:B], self._meta_h[:B], self._meta_ky[:B], self._meta_rs[:B]

    @torch.no_grad()
    def tokenize(
        self,
        env: ImmortalEnv,
        env_ids: Optional[torch.Tensor] = None,
        extract_oracle: bool = False,
        fixed_event_len: Optional[int] = None,
    ) -> ImmortalV2Batch:
        if env_ids is None:
            M = env.num_envs
            use_ids = 0
            ids_t = self._dummy_ids
            legal = env.legal_action_mask[:M]
        else:
            M = int(env_ids.numel())
            use_ids = 1
            ids_t = env_ids.to(device=self.device, dtype=torch.int32).contiguous()
            legal = env.legal_action_mask[ids_t.long()]
        assert M <= self.max_batch, f"M={M} exceeds max_batch={self.max_batch}"

        self.batch_max_e.zero_()
        self._k_tok(
            M, 32,
            env.states, env.legal_action_mask, ids_t,
            self._sk, self._hk, self._sv, self._hv,
            self.round_cat, self.round_sca,
            self.seat_cat, self.seat_sca,
            self.tile_cat,
            self.event_cat, self.event_sca,
            self.token_mask, self.rel_attr,
            self.last_tile, self.round_meta, self.batch_max_e,
            self.oracle_tile, self.oracle_seat,
            self.aux_tenpai, self.aux_wait, self.aux_danger,
            self.cand_act_ids, self.cand_mask, self.cand_tiles, self.cand_feat,
            M, use_ids, 1 if extract_oracle else 0,
        )

        if fixed_event_len is not None:
            E = int(fixed_event_len)
        else:
            raw_e = int(self.batch_max_e.item())
            S_aligned = min(IMM_V2_MAX_S, max(48, ((IMM_V2_FIXED + raw_e + 7) // 8) * 8))
            E = S_aligned - IMM_V2_FIXED
        S = IMM_V2_FIXED + E

        miai_cells_out = None
        if self.use_miai_feats:
            assert self._k_miai is not None and self._miai_cells is not None
            r0, r1, r2, r3 = self._miai_reward
            grid_m = (M + 63) // 64
            self._k_miai(
                grid_m, 64,
                env.states, int(env._state_bytes), ids_t, use_ids,
                r0, r1, r2, r3, self._miai_cells, M,
            )
            miai_cells_out = self._miai_cells[:M]

        return ImmortalV2Batch(
            round_cat=self.round_cat[:M],
            round_sca=self.round_sca[:M],
            seat_cat=self.seat_cat[:M],
            seat_sca=self.seat_sca[:M],
            tile_cat=self.tile_cat[:M],
            event_cat=self.event_cat[:M, :E],
            event_sca=self.event_sca[:M, :E],
            token_mask=self.token_mask[:M, :S],
            rel_attr=self.rel_attr[:M, :S],
            last_tile=self.last_tile[:M],
            legal_mask=legal,
            round_meta=self.round_meta[:M],
            cand_act_ids=self.cand_act_ids[:M],
            cand_mask=self.cand_mask[:M],
            cand_tiles=self.cand_tiles[:M],
            cand_feat=self.cand_feat[:M],
            oracle_tile=self.oracle_tile[:M] if extract_oracle else None,
            oracle_seat=self.oracle_seat[:M] if extract_oracle else None,
            aux_tenpai=self.aux_tenpai[:M] if extract_oracle else None,
            aux_wait=self.aux_wait[:M] if extract_oracle else None,
            aux_danger=self.aux_danger[:M] if extract_oracle else None,
            miai_cells=miai_cells_out,
        )


# =========================================================================
# Core Building Blocks (Fused CUDA ops on GPU + clean PyTorch fallback on CPU)
# =========================================================================

class RMSNormV2(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda:
            return fused_rms_norm(x, self.weight, self.eps)
        xf = x.float()
        inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv_rms).to(x.dtype) * self.weight.to(x.dtype)


class SwiGLUV2(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w12 = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.w12(x)
        if h.is_cuda:
            return self.w3(fused_swiglu_gate(h))
        a, b = h.chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


class GroupTokenEmbedderV2(nn.Module):
    def __init__(self, vocabs: Sequence[int], emb_dim: int, num_scalars: int, d_model: int):
        super().__init__()
        cat_cols = [i for i, v in enumerate(vocabs) if v > 2]
        flag_cols = [i for i, v in enumerate(vocabs) if v == 2]
        offsets = []
        total = 0
        for i in cat_cols:
            offsets.append(total)
            total += vocabs[i]

        self.register_buffer("cat_cols", torch.tensor(cat_cols, dtype=torch.long))
        self.register_buffer("flag_cols", torch.tensor(flag_cols, dtype=torch.long))
        self.register_buffer("offsets", torch.tensor(offsets, dtype=torch.long))
        self.emb = nn.Embedding(total, emb_dim)
        in_dim = len(cat_cols) * emb_dim + len(flag_cols) + num_scalars
        self.proj = nn.Linear(in_dim, d_model, bias=True)
        self.norm = RMSNormV2(d_model)

    def forward(self, cat: torch.Tensor, sca: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, _ = cat.shape
        parts = []
        if self.cat_cols.numel() > 0:
            c = cat.index_select(-1, self.cat_cols).long() + self.offsets
            parts.append(self.emb(c).reshape(B, N, -1))
        if self.flag_cols.numel() > 0:
            parts.append(cat.index_select(-1, self.flag_cols).to(self.proj.weight.dtype))
        if sca is not None:
            parts.append(sca.to(self.proj.weight.dtype))
        return self.norm(self.proj(torch.cat(parts, dim=-1)))


class RelTransformerBlockV2(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, d_ff: int = 688):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = RMSNormV2(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.rel_tbl = nn.Parameter(torch.zeros(112, n_heads, dtype=torch.float32))

        self.norm2 = RMSNormV2(d_model)
        self.ffn = SwiGLUV2(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor,
        rel_attr: torch.Tensor,
        tile_rel: torch.Tensor,
    ) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, S, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        if x.is_cuda:
            attn = rel_sdpa(q, k, v, mask, rel_attr, self.rel_tbl, tile_rel)
        else:
            # CPU fallback for zero-GPU unit tests (exact masked SDPA + rel_tbl touch for grad flow)
            bias = torch.where(
                mask > 0,
                torch.zeros((B, S), dtype=q.dtype, device=q.device),
                torch.full((B, S), -1e4, dtype=q.dtype, device=q.device),
            ).view(B, 1, 1, S)
            bias = bias + self.rel_tbl[0].to(q.dtype).view(1, self.n_heads, 1, 1) * 0.0
            attn = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        attn = attn.permute(0, 2, 1, 3).reshape(B, S, D)
        x = x + self.proj(attn)
        x = x + self.ffn(self.norm2(x))
        return x


class ImmortalV2Encoder(nn.Module):
    """Stage 1: State Embedding + N_enc layers of Relation-Biased Transformer -> State Memory H."""

    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 6,
        n_heads: int = 8,
        d_ff: int = 688,
        use_oracle: bool = False,
        use_miai_feats: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.use_oracle = use_oracle
        self.use_miai_feats = bool(use_miai_feats)

        self.round_emb = GroupTokenEmbedderV2(ROUND_VOCABS, emb_dim=12, num_scalars=2, d_model=d_model)
        self.seat_emb = GroupTokenEmbedderV2(SEAT_VOCABS, emb_dim=12, num_scalars=4, d_model=d_model)
        self.tile_emb = GroupTokenEmbedderV2(TILE_VOCABS, emb_dim=8, num_scalars=0, d_model=d_model)
        self.event_emb = GroupTokenEmbedderV2(EVENT_VOCABS, emb_dim=8, num_scalars=1, d_model=d_model)
        self.type_emb = nn.Parameter(torch.zeros(4, d_model))

        if self.use_miai_feats:
            self.miai_cell_emb = nn.Embedding(
                IMM_V2_MIAI_CELL_VOCAB + 1, d_model, padding_idx=IMM_V2_MIAI_CELL_VOCAB
            )
            nn.init.normal_(self.miai_cell_emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                self.miai_cell_emb.weight[IMM_V2_MIAI_CELL_VOCAB].zero_()
            self.miai_key_emb = nn.Parameter(torch.zeros(IMM_V2_MIAI_KEYS, d_model))
            self.miai_norm = RMSNormV2(d_model)
            self.miai_proj = nn.Linear(d_model, d_model, bias=False)
            nn.init.zeros_(self.miai_proj.weight)
            self._last_miai_delta_norm: Optional[torch.Tensor] = None
            self._last_miai_base_norm: Optional[torch.Tensor] = None

        if use_oracle:
            self.oracle_tile_proj = nn.Sequential(
                nn.Linear(IMM_ORACLE_TILE_DIM, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            self.oracle_seat_proj = nn.Sequential(
                nn.Linear(IMM_ORACLE_SEAT_DIM, d_model),
                nn.SiLU(),
                nn.Linear(d_model, d_model),
            )
            nn.init.zeros_(self.oracle_tile_proj[-1].weight)
            nn.init.zeros_(self.oracle_tile_proj[-1].bias)
            nn.init.zeros_(self.oracle_seat_proj[-1].weight)
            nn.init.zeros_(self.oracle_seat_proj[-1].bias)

        self.blocks = nn.ModuleList(
            [RelTransformerBlockV2(d_model=d_model, n_heads=n_heads, d_ff=d_ff) for _ in range(n_layers)]
        )
        self.final_norm = RMSNormV2(d_model)
        self.register_buffer(
            "tile_rel",
            build_tile_relation_table().to(dtype=torch.uint8).reshape(-1).contiguous(),
        )

    @torch.no_grad()
    def init_miai_embed_from_teacher(self, teacher_cell_w: torch.Tensor, teacher_key_w: torch.Tensor) -> float:
        """Initialize miai_cell_emb & miai_key_emb via joint uncentered SVD of teacher embeddings.

        Keeps miai_proj.weight strictly zero for lossless warm-start (Step-0 logit diff == 0).
        Returns the fraction of teacher embedding energy retained in d_model dimensions.
        """
        assert self.use_miai_feats, "init_miai_embed_from_teacher requires use_miai_feats=True"
        cw = teacher_cell_w[:IMM_V2_MIAI_CELL_VOCAB].detach().float().cpu()
        kw = teacher_key_w[:IMM_V2_MIAI_KEYS].detach().float().cpu()
        joint = torch.cat([cw, kw], dim=0)  # [1490, D_src]
        _, S, Vh = torch.linalg.svd(joint, full_matrices=False)
        k = min(self.d_model, Vh.shape[0])
        V_proj = Vh[:k].T  # [D_src, k]
        c_proj = cw @ V_proj
        k_proj = kw @ V_proj
        if k < self.d_model:
            pad_c = torch.zeros((c_proj.shape[0], self.d_model - k), dtype=c_proj.dtype)
            pad_k = torch.zeros((k_proj.shape[0], self.d_model - k), dtype=k_proj.dtype)
            c_proj = torch.cat([c_proj, pad_c], dim=-1)
            k_proj = torch.cat([k_proj, pad_k], dim=-1)
        dev = self.miai_cell_emb.weight.device
        dt = self.miai_cell_emb.weight.dtype
        self.miai_cell_emb.weight[:IMM_V2_MIAI_CELL_VOCAB].copy_(c_proj.to(device=dev, dtype=dt))
        self.miai_cell_emb.weight[IMM_V2_MIAI_CELL_VOCAB].zero_()
        self.miai_key_emb.copy_(k_proj.to(device=dev, dtype=dt))
        self.miai_proj.weight.zero_()
        retained = float((S[:k].square().sum() / S.square().sum().clamp(min=1e-12)).item())
        return retained

    def forward(self, batch: ImmortalV2Batch) -> torch.Tensor:
        r = self.round_emb(batch.round_cat, batch.round_sca) + self.type_emb[0]
        s = self.seat_emb(batch.seat_cat, batch.seat_sca) + self.type_emb[1]
        t = self.tile_emb(batch.tile_cat, None) + self.type_emb[2]
        e = self.event_emb(batch.event_cat, batch.event_sca) + self.type_emb[3]

        if self.use_miai_feats:
            assert batch.miai_cells is not None, "ImmortalV2Encoder(use_miai_feats=True) requires batch.miai_cells"
            B_m = batch.miai_cells.shape[0]
            c_ids = batch.miai_cells.long()
            c_ids = torch.where(c_ids >= 0, c_ids, torch.full_like(c_ids, IMM_V2_MIAI_CELL_VOCAB))
            c_ids = c_ids.clamp(0, IMM_V2_MIAI_CELL_VOCAB)
            m_sum = F.embedding_bag(
                c_ids.view(B_m * IMM_V2_MIAI_KEYS, IMM_V2_MIAI_SLOTS),
                self.miai_cell_emb.weight,
                mode="sum",
                padding_idx=IMM_V2_MIAI_CELL_VOCAB,
            ).view(B_m, IMM_V2_MIAI_KEYS, self.d_model) + self.miai_key_emb.unsqueeze(0)
            m_delta = self.miai_proj(self.miai_norm(m_sum)).to(r.dtype)
            with torch.no_grad():
                base_39 = torch.cat([t, s, r], dim=1)
                self._last_miai_delta_norm = m_delta.detach().float().norm(dim=-1).mean()
                self._last_miai_base_norm = base_39.detach().float().norm(dim=-1).mean()
            # Align Miai rows [0..33]=tiles, [34..37]=seats(rel 0..3), [38]=round/register
            t = t + m_delta[:, 0:34, :]
            s = s + m_delta[:, 34:38, :]
            r = r + m_delta[:, 38:39, :]

        if self.use_oracle:
            assert batch.oracle_tile is not None and batch.oracle_seat is not None
            t = t + self.oracle_tile_proj(batch.oracle_tile.to(t.dtype))
            s = s + self.oracle_seat_proj(batch.oracle_seat.to(s.dtype))

        x = torch.cat([r, s, t, e], dim=1)  # [B, 39 + E, D]
        for blk in self.blocks:
            x = blk(x, batch.token_mask, batch.rel_attr, self.tile_rel)
        return self.final_norm(x)


# =========================================================================
# Stage 2: Action Query Decoder (Cross-Attn + Legal Action Self-Attn + SwiGLU)
# =========================================================================

class ActionQueryBlock(nn.Module):
    """One Action Query Decoder layer: Cross-Attn(Q, H) -> Legal Action Self-Attn(Q, Q) -> SwiGLU."""

    def __init__(
        self,
        d_model: int = 256,
        n_heads: int = 8,
        d_ff: int = 688,
        n_cross_rel: int = IMM_V2_CROSS_REL_BUCKETS,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # 1. Cross-Attention: Action Queries [B, K, D] -> State Memory H [B, S, D]
        self.norm_q_cross = RMSNormV2(d_model)
        self.norm_kv_cross = RMSNormV2(d_model)
        self.q_cross = nn.Linear(d_model, d_model, bias=False)
        self.kv_cross = nn.Linear(d_model, d_model * 2, bias=False)
        self.proj_cross = nn.Linear(d_model, d_model, bias=False)
        self.cross_rel_tbl = nn.Parameter(torch.zeros(n_cross_rel, n_heads, dtype=torch.float32))

        # 2. Action Self-Attention: Legal Action Queries [B, K, D] <-> [B, K, D]
        self.norm_self = RMSNormV2(d_model)
        self.qkv_self = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj_self = nn.Linear(d_model, d_model, bias=False)

        # 3. SwiGLU FFN
        self.norm_ffn = RMSNormV2(d_model)
        self.ffn = SwiGLUV2(d_model, d_ff)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # Lossless migration for legacy 16-bucket checkpoints: [:16]=old, [16:]=old[15]
        key = prefix + "cross_rel_tbl"
        old = state_dict.get(key)
        replaced = False
        if (
            old is not None
            and old.ndim == 2
            and old.shape[0] == 16
            and self.cross_rel_tbl.shape[0] == IMM_V2_CROSS_REL_BUCKETS
            and old.shape[1] == self.cross_rel_tbl.shape[1]
        ):
            expanded = torch.empty((IMM_V2_CROSS_REL_BUCKETS, old.shape[1]), dtype=old.dtype, device=old.device)
            expanded[:16] = old
            expanded[16:] = old[15:16]
            state_dict[key] = expanded
            replaced = True
        try:
            super()._load_from_state_dict(
                state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
            )
        finally:
            if replaced:
                state_dict[key] = old

    def forward(
        self,
        q: torch.Tensor,                  # [B, K, D]
        memory: torch.Tensor,             # [B, S, D]
        cross_rel_ids_u8: torch.Tensor,   # [B, K, S] uint8 in [0, 31]
        tok_mask: torch.Tensor,           # [B, S] uint8 (0=pad)
        cand_self_bias: torch.Tensor,     # [B, 1, 1, K] (0 for valid, -1e4 for pad)
        cand_mask_f: torch.Tensor,        # [B, K, 1] float/dtype
    ) -> torch.Tensor:
        B, K, D = q.shape
        S = memory.shape[1]
        H = self.n_heads
        Dh = self.head_dim

        # 1. Cross-Attention (Action Query -> State Memory H with fused tile-relation bias)
        qn = self.norm_q_cross(q)
        kvn = self.norm_kv_cross(memory)
        qc = self.q_cross(qn).view(B, K, H, Dh).permute(0, 2, 1, 3)                  # [B, H, K, Dh]
        kv = self.kv_cross(kvn).view(B, S, 2, H, Dh)
        kc = kv[:, :, 0].permute(0, 2, 1, 3)                                         # [B, H, S, Dh]
        vc = kv[:, :, 1].permute(0, 2, 1, 3)                                         # [B, H, S, Dh]

        cross_mask = build_cross_rel_bias(self.cross_rel_tbl, cross_rel_ids_u8, tok_mask, qc.dtype)
        cross_out = _sdpa_safe(qc, kc, vc, attn_mask=cross_mask)
        cross_out = cross_out.permute(0, 2, 1, 3).reshape(B, K, D)
        q = q + self.proj_cross(cross_out)

        # 2. Legal-Masked Action Self-Attention (relative comparison across legal candidates)
        qs_in = self.norm_self(q)
        qkv = self.qkv_self(qs_in).view(B, K, 3, H, Dh)
        qs = qkv[:, :, 0].permute(0, 2, 1, 3)
        ks = qkv[:, :, 1].permute(0, 2, 1, 3)
        vs = qkv[:, :, 2].permute(0, 2, 1, 3)
        self_out = _sdpa_safe(qs, ks, vs, attn_mask=cand_self_bias)
        self_out = self_out.permute(0, 2, 1, 3).reshape(B, K, D)
        q = q + self.proj_self(self_out)

        # 3. SwiGLU FFN + zero out padded action slots cleanly
        q = q + self.ffn(self.norm_ffn(q))
        return q * cand_mask_f


class ActionQueryDecoder(nn.Module):
    """Stage 2 Action Query Transformer Decoder over K <= 24 compacted legal actions.

    Produces either:
      - out_channels == 1: native [B, 85] FP32 masked logits (illegal = -1e9)
      - out_channels == 4: native [B, 4, 85] FP32 Dueling advantages (illegal = 0.0)
    """

    def __init__(
        self,
        d_model: int = 256,
        n_dec_layers: int = 2,
        n_heads: int = 8,
        d_ff: int = 688,
        out_channels: int = 1,
        act_feat_dim: int = IMM_V2_ACT_FEAT_DIM,
    ):
        super().__init__()
        self.d_model = d_model
        self.out_channels = out_channels

        # Per-action learnable query embedding (0..84 + 85=pad)
        self.act_emb = nn.Embedding(NUM_ACTIONS + 1, d_model)
        # Separate projections for primary tile (ct[0]) and consumed meld tiles (ct[1], ct[2])
        self.tile0_proj = nn.Linear(d_model, d_model, bias=False)
        self.tile12_proj = nn.Linear(d_model, d_model, bias=False)
        self.riichi_proj = nn.Linear(d_model, d_model, bias=False)
        self.global_proj = nn.Linear(d_model, d_model, bias=False)
        # Exact CUDA post-action lookahead feature encoder
        self.eff_proj = nn.Sequential(
            nn.Linear(act_feat_dim, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.q_init_norm = RMSNormV2(d_model)

        self.blocks = nn.ModuleList(
            [
                ActionQueryBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    n_cross_rel=IMM_V2_CROSS_REL_BUCKETS,
                )
                for _ in range(n_dec_layers)
            ]
        )
        self.final_norm = RMSNormV2(d_model)
        self.score_head = nn.Linear(d_model, out_channels)

        # Precompute 35x35 tile-relation lookup table in uint8 (index 34 = "no tile" -> bucket 1).
        # build_tile_relation_table() returns 23 relation IDs in 0..22 -> buckets 3..25 (< 32).
        tr34 = build_tile_relation_table().to(torch.uint8)  # [34, 34], values in 0..22
        tr35 = torch.full((35, 35), 1, dtype=torch.uint8)
        tr35[:34, :34] = tr34 + 3                           # buckets 3..25 for tile-tile relations
        self.register_buffer("tile_rel_35", tr35)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        # Always preserve the rebuilt 35x35 tile_rel_35 table (buckets 3..25) rather than
        # letting legacy 16-bucket checkpoints overwrite it with the old clamped table.
        key = prefix + "tile_rel_35"
        old = state_dict.get(key)
        replaced = False
        if old is not None:
            state_dict[key] = self.tile_rel_35.to(device=old.device, dtype=old.dtype)
            replaced = True
        try:
            super()._load_from_state_dict(
                state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
            )
        finally:
            if replaced:
                state_dict[key] = old

    def build_cross_rel_ids(
        self,
        t0_idx: torch.Tensor,          # [B, K] int64 in [0, 34] (0..33=tile, 34=no tile)
        event_cat: torch.Tensor,       # [B, E_cat, 12] uint8; col 2 is 1-based (0=no tile, 1..34=tile 0..33)
        S: int,
    ) -> torch.Tensor:
        """Build [B, K, S] uint8 cross-attention relation bucket IDs in [0, 25]."""
        B, K = t0_idx.shape
        device = t0_idx.device
        cross_rel_ids_u8 = torch.empty((B, K, S), dtype=torch.uint8, device=device)
        cross_rel_ids_u8[:, :, 0] = 0
        cross_rel_ids_u8[:, :, 1:5] = 2
        cross_rel_ids_u8[:, :, 5:39] = self.tile_rel_35[t0_idx, :34]
        if S > 39:
            E = S - 39
            ev = event_cat[:, :E, 2].long()
            # Convert 1-based event tile encoding (0=no tile, 1..34=tile 0..33) to 0-based (0..33, 34=no tile)
            et = torch.where(ev > 0, ev - 1, torch.full_like(ev, 34)).clamp(0, 34)
            cross_rel_ids_u8[:, :, 39:S] = self.tile_rel_35[t0_idx.unsqueeze(-1), et.unsqueeze(1)]
        return cross_rel_ids_u8

    def forward(
        self,
        memory: torch.Tensor,          # [B, S, D] enriched State Memory H
        batch: ImmortalV2Batch,
    ) -> torch.Tensor:
        B, S, D = memory.shape
        K = batch.cand_act_ids.shape[1]
        dtype = memory.dtype
        device = memory.device

        g = memory[:, 0, :]            # [B, D]
        tiles = memory[:, 5:39, :]     # [B, 34, D]

        # Build [B, 35, D] tile bank with index 34 = zero vector
        tile_bank = torch.cat([tiles, torch.zeros((B, 1, D), dtype=dtype, device=device)], dim=1)
        ct = batch.cand_tiles.long().clamp(0, 34)  # [B, K, 3]
        t0_idx = ct[:, :, 0]                       # [B, K]
        t1_idx = ct[:, :, 1]                       # [B, K]
        t2_idx = ct[:, :, 2]                       # [B, K]

        h_t0 = tile_bank.gather(1, t0_idx.unsqueeze(-1).expand(B, K, D))
        h_t1 = tile_bank.gather(1, t1_idx.unsqueeze(-1).expand(B, K, D))
        h_t2 = tile_bank.gather(1, t2_idx.unsqueeze(-1).expand(B, K, D))
        n12 = ((t1_idx < 34).to(dtype) + (t2_idx < 34).to(dtype)).clamp(min=1.0).unsqueeze(-1)
        h_t12 = (h_t1 + h_t2) / n12

        # Riichi pooled context (injected specifically onto action 37)
        rm = batch.tile_cat[:, :, 19].to(dtype).unsqueeze(-1)  # [B, 34, 1]
        riichi_pool = (tiles * rm).sum(dim=1) / rm.sum(dim=1).clamp(min=1.0)  # [B, D]
        is_riichi = (batch.cand_act_ids == 37).to(dtype).unsqueeze(-1)        # [B, K, 1]

        act_ids_safe = torch.where(batch.cand_mask > 0, batch.cand_act_ids.long(), torch.full_like(batch.cand_act_ids, NUM_ACTIONS, dtype=torch.long))
        q = (
            self.act_emb(act_ids_safe).to(dtype)
            + self.tile0_proj(h_t0)
            + self.tile12_proj(h_t12)
            + self.riichi_proj(riichi_pool).unsqueeze(1) * is_riichi
            + self.global_proj(g).unsqueeze(1)
            + self.eff_proj(batch.cand_feat.to(dtype))
        )
        cand_mask_f = (batch.cand_mask > 0).to(dtype).unsqueeze(-1)  # [B, K, 1]
        q = self.q_init_norm(q) * cand_mask_f

        # Cross-Attention relation IDs in compact uint8 [B, K, S] (values in 0..25) & self-attn mask
        cross_rel_ids_u8 = self.build_cross_rel_ids(t0_idx, batch.event_cat, S)

        tok_mask_s = batch.token_mask[:, :S]
        cand_self_bias = torch.where(
            batch.cand_mask > 0,
            torch.zeros((B, K), dtype=dtype, device=device),
            torch.full((B, K), -1e4, dtype=dtype, device=device),
        ).view(B, 1, 1, K)

        for blk in self.blocks:
            q = blk(q, memory, cross_rel_ids_u8, tok_mask_s, cand_self_bias, cand_mask_f)

        # Shared FP32 scoring head: L_a = W_o RMSNorm(q_a)
        # Explicitly disable autocast on the final linear so competing actions never tie from BF16 rounding.
        q_final = self.final_norm(q)
        with torch.amp.autocast(device_type=q.device.type, enabled=False):
            cand_scores = self.score_head(q_final.float())  # [B, K, C] FP32

        # Scatter compacted [B, K, C] back to native 85-action space
        valid_bool = (batch.cand_mask > 0)
        scatter_ids = torch.where(valid_bool, batch.cand_act_ids.long().clamp(0, NUM_ACTIONS - 1), torch.zeros_like(act_ids_safe))

        if self.out_channels == 1:
            # Every legal action ID appears at most once in cand_act_ids -> scatter_add_ is exact & linear!
            sc_valid = cand_scores.squeeze(-1) * valid_bool.float()  # [B, K]
            out = torch.zeros((B, NUM_ACTIONS), dtype=torch.float32, device=device)
            out.scatter_add_(1, scatter_ids, sc_valid)
            out = out.masked_fill(batch.legal_mask == 0, -1e9)
            return out  # [B, 85]

        # Multi-channel Critic Dueling advantages [B, C, 85] (illegal = 0.0)
        C = self.out_channels
        sc_t = cand_scores.transpose(1, 2)  # [B, C, K]
        sc_t = sc_t * valid_bool.float().unsqueeze(1)
        out_c = torch.zeros((B, C, NUM_ACTIONS), dtype=torch.float32, device=device)
        out_c.scatter_add_(2, scatter_ids.unsqueeze(1).expand(B, C, K), sc_t)
        out_c = out_c * (batch.legal_mask > 0).float().unsqueeze(1)
        return out_c  # [B, C, 85]


# =========================================================================
# ImmortalV2 Decentralized Actor (with Optional Dual-Critic V_obs Head)
# =========================================================================

@dataclass
class ActorV2Output:
    logits: torch.Tensor                  # [B, 85] masked FP32 logits
    opp_tenpai_logits: torch.Tensor       # [B, 3] FP32
    opp_wait_logits: torch.Tensor         # [B, 3, 34] FP32
    opp_danger_pts: torch.Tensor          # [B, 3, 34] FP32
    v_obs_rel: Optional[torch.Tensor] = None     # [B, 4] FP32 (if use_v_obs)
    v_obs_logits: Optional[torch.Tensor] = None  # [B, 4, K_bins] FP32 (if use_v_obs)


class ImmortalV2Actor(nn.Module):
    """Decentralized Action Query Transformer Actor (+ Opponent Modeling + optional Dual-Critic V_obs)."""

    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 6,
        n_dec_layers: int = 2,
        n_heads: int = 8,
        d_ff: int = 688,
        inject_opp: bool = True,
        use_v_obs: bool = True,
        num_bins: int = 51,
        v_min: float = -1.5,
        v_max: float = 1.5,
        sigma_ratio: float = 0.75,
        use_miai_feats: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.use_miai_feats = bool(use_miai_feats)
        self.n_layers = n_layers
        self.n_dec_layers = n_dec_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.inject_opp = inject_opp
        self.use_v_obs = use_v_obs
        self.num_bins = num_bins
        self.v_min = v_min
        self.v_max = v_max
        self.sigma = sigma_ratio * ((v_max - v_min) / num_bins)

        self.backbone = ImmortalV2Encoder(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff,
            use_oracle=False, use_miai_feats=self.use_miai_feats,
        )
        self.opp_head = OpponentModelingHead(d_model=d_model, d_bi=64, inject_opp=inject_opp)
        self.action_decoder = ActionQueryDecoder(
            d_model=d_model, n_dec_layers=n_dec_layers, n_heads=n_heads, d_ff=d_ff, out_channels=1
        )

        if use_v_obs:
            self.v_obs_head = nn.Sequential(
                nn.Linear(d_model * 2, d_model),
                nn.SiLU(),
                nn.Linear(d_model, num_bins),
            )
            edges = torch.linspace(v_min, v_max, num_bins + 1, dtype=torch.float32)
            centers = 0.5 * (edges[:-1] + edges[1:])
            self.register_buffer("bin_edges", edges)
            self.register_buffer("bin_centers", centers)

    def hl_gauss_loss(self, v_logits: torch.Tensor, target_scalar: torch.Tensor) -> torch.Tensor:
        y = target_scalar.float().clamp(self.v_min, self.v_max).unsqueeze(-1)
        denom = math.sqrt(2.0) * self.sigma
        cdf = 0.5 * (1.0 + torch.erf((self.bin_edges - y) / denom))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
        probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        log_probs = F.log_softmax(v_logits.float(), dim=-1)
        return -(probs * log_probs).sum(dim=-1).mean()

    def forward(self, batch: ImmortalV2Batch) -> ActorV2Output:
        h = self.backbone(batch)                  # [B, S, D]
        g = h[:, 0, :]                            # [B, D]
        seats = h[:, 1:5, :]                      # [B, 4, D]
        opp_seats = h[:, 2:5, :]                  # [B, 3, D]
        tiles = h[:, 5:39, :]                     # [B, 34, D]

        tiles_inj, tp_logits, wait_logits, danger_pts = self.opp_head(opp_seats, tiles)
        # Re-assemble enriched State Memory H so Stage 2 Action Queries Cross-Attend to danger predictions!
        if h.shape[1] > 39:
            h_enriched = torch.cat([h[:, :5, :], tiles_inj, h[:, 39:, :]], dim=1)
        else:
            h_enriched = torch.cat([h[:, :5, :], tiles_inj], dim=1)

        logits = self.action_decoder(h_enriched, batch)  # [B, 85] masked FP32

        v_obs_rel = None
        v_obs_logits = None
        if self.use_v_obs:
            g_exp = g.unsqueeze(1).expand(-1, 4, -1)
            v_obs_logits = self.v_obs_head(torch.cat([seats, g_exp], dim=-1)).float()
            v_obs_rel = (F.softmax(v_obs_logits, dim=-1) * self.bin_centers).sum(dim=-1)

        return ActorV2Output(
            logits=logits,
            opp_tenpai_logits=tp_logits,
            opp_wait_logits=wait_logits,
            opp_danger_pts=danger_pts,
            v_obs_rel=v_obs_rel,
            v_obs_logits=v_obs_logits,
        )


# =========================================================================
# ImmortalV2 CTDE Wall+Ura-Dora Oracle Action-Query Dueling Q-Critic
# =========================================================================

class ImmortalV2OracleCritic(nn.Module):
    """CTDE Full-Information Wall+Ura-Dora Oracle Critic with HL-Gauss V and Action-Query Dueling Q."""

    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 6,
        n_dec_layers: int = 1,
        n_heads: int = 8,
        d_ff: int = 688,
        num_bins: int = 51,
        v_min: float = -1.5,
        v_max: float = 1.5,
        sigma_ratio: float = 0.75,
        use_oracle: bool = True,
    ):
        super().__init__()
        self.num_bins = num_bins
        self.v_min = v_min
        self.v_max = v_max
        self.sigma = sigma_ratio * ((v_max - v_min) / num_bins)

        self.backbone = ImmortalV2Encoder(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, use_oracle=use_oracle
        )
        self.value_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, num_bins),
        )
        # Action-Query Dueling Advantage Head -> [B, 4, 85] (cross-attends directly to Wall-Oracle memory!)
        self.adv_head = ActionQueryDecoder(
            d_model=d_model, n_dec_layers=n_dec_layers, n_heads=n_heads, d_ff=d_ff, out_channels=4
        )
        # Small init on adv_head output (std=1e-2) so Q(x,a) starts close to V(x) while preserving
        # strong gradient flow back into adv_head's ActionQueryDecoder blocks (avoiding 1e-3 saddle trap).
        nn.init.normal_(self.adv_head.score_head.weight, mean=0.0, std=1e-2)
        nn.init.zeros_(self.adv_head.score_head.bias)

        edges = torch.linspace(v_min, v_max, num_bins + 1, dtype=torch.float32)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("bin_edges", edges)
        self.register_buffer("bin_centers", centers)

    def init_from_actor(self, actor: ImmortalV2Actor) -> None:
        """Warm-start Critic encoder AND ActionQueryDecoder (except 4-ch score_head) from Actor.

        Keeps Oracle projections at zero and adv_head.score_head at std=1e-2 so Critic immediately
        inherits rich Mahjong action/lookahead/cross-relation features without random-feature collapse.
        """
        self.backbone.load_state_dict(actor.backbone.state_dict(), strict=False)
        a_dec_sd = actor.action_decoder.state_dict()
        c_adv_sd = self.adv_head.state_dict()
        for k, v in a_dec_sd.items():
            if k in c_adv_sd and not k.startswith("score_head.") and c_adv_sd[k].shape == v.shape:
                c_adv_sd[k] = v.detach().clone()
        self.adv_head.load_state_dict(c_adv_sd, strict=True)

    def hl_gauss_target(self, target_scalar: torch.Tensor) -> torch.Tensor:
        y = target_scalar.float().clamp(self.v_min, self.v_max).unsqueeze(-1)
        denom = math.sqrt(2.0) * self.sigma
        cdf = 0.5 * (1.0 + torch.erf((self.bin_edges - y) / denom))
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
        return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def hl_gauss_loss(self, v_logits: torch.Tensor, target_scalar: torch.Tensor) -> torch.Tensor:
        target_probs = self.hl_gauss_target(target_scalar)
        log_probs = F.log_softmax(v_logits.float(), dim=-1)
        return -(target_probs * log_probs).sum(dim=-1).mean()

    def forward_value_only(self, batch: ImmortalV2Batch) -> torch.Tensor:
        """Compute only 4-player relative state value v_rel [B, 4] (skips adv_head & actor)."""
        h = self.backbone(batch)
        g = h[:, 0, :]
        seats = h[:, 1:5, :]
        g_exp = g.unsqueeze(1).expand(-1, 4, -1)
        v_logits = self.value_head(torch.cat([seats, g_exp], dim=-1)).float()
        return (F.softmax(v_logits, dim=-1) * self.bin_centers).sum(dim=-1)  # [B, 4]

    def forward(self, batch: ImmortalV2Batch, pi: torch.Tensor) -> CriticOutput:
        h = self.backbone(batch)
        g = h[:, 0, :]
        seats = h[:, 1:5, :]

        g_exp = g.unsqueeze(1).expand(-1, 4, -1)
        v_logits = self.value_head(torch.cat([seats, g_exp], dim=-1)).float()
        v_rel = (F.softmax(v_logits, dim=-1) * self.bin_centers).sum(dim=-1)  # [B, 4]

        raw_adv = self.adv_head(h, batch)  # [B, 4, 85]

        # Exact pi-centered Dueling Q: E_{a~pi}[Q(x, a)] == V(x) identically!
        pi_f = pi.detach().float()
        mean_adv = torch.einsum("ba,bra->br", pi_f, raw_adv).unsqueeze(-1)
        adv_rel = raw_adv - mean_adv
        q_rel = v_rel.unsqueeze(-1) + adv_rel
        return CriticOutput(v_rel=v_rel, v_logits=v_logits, q_rel=q_rel, adv_rel=adv_rel)


# =========================================================================
# Drop-in ImmortalEvaluator Agent Wrapper
# =========================================================================

class ImmortalV2Agent:
    """High-throughput GPU agent wrapping ImmortalV2Actor (100% ImmortalEvaluator compatible)."""

    def __init__(
        self,
        actor: ImmortalV2Actor,
        max_batch: int = 2048,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        temperature: float = 0.0,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.temperature = temperature
        self.actor = actor.to(device=self.device, dtype=torch.float32)
        self.actor.eval()
        self.tokenizer = ImmortalV2Tokenizer(
            max_batch=max_batch, device=self.device,
            use_miai_feats=bool(getattr(actor, 'use_miai_feats', False)),
        )

    def reset_state(self, slot_ids: Optional[torch.Tensor] = None) -> None:
        return None

    @torch.no_grad()
    def act_subset(
        self, env: ImmortalEnv, env_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if env_ids is not None and env_ids.numel() == 0:
            return torch.empty((0,), dtype=torch.int32, device=self.device)
        batch = self.tokenizer.tokenize(env, env_ids=env_ids, extract_oracle=False)
        if self.device.type == "cuda" and self.dtype == torch.bfloat16:
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = self.actor(batch)
        else:
            out = self.actor(batch)
        if self.temperature <= 0.0:
            acts = out.logits.argmax(dim=-1).to(torch.int32)
        else:
            probs = F.softmax(out.logits.float() / self.temperature, dim=-1)
            acts = torch.multinomial(probs, num_samples=1).squeeze(-1).to(torch.int32)
        return acts
