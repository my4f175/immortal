"""ImmortalNet: Zero-Handcrafted-Feature Unified Tile-Action Transformer + CTDE Oracle Dueling Q-Critic.

Architecture highlights:
- Pure tokenized game-state representation: [Global(1), Seats(4), Tiles(34), Events(<=96)]
- Per-layer trainable 7-segment Mahjong relation-biased SDPA (CUDA shared-mem + CUTLASS)
- Pre-RMSNorm + SwiGLU Transformer backbone (~3.5M params for 4L d=256 h=8)
- Structured 85-action native Tile-Action head (no Kx CandidateReread blowup)
- Multi-task Opponent Modeling head (Tenpai + Wait + Danger Points) with zero-init residual injection
- CTDE Full-Information Oracle Critic with zero-init hidden-hand + live-wall + ura-dora projections
  (strictly unbiased baseline under Tower Property; zero Actor leakage),
  HL-Gauss distributional state value V(x), and pi-centered 4-player Dueling Q(x, a) for VRPO
"""
from __future__ import annotations

import math
import pathlib
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from immortal.cuda.fused_ops import fused_rms_norm, fused_swiglu_gate
from immortal.cuda.rel_sdpa import rel_sdpa
from immortal.cuda.runtime import load_cu_file
from immortal.env.immortal_env import ImmortalEnv, NUM_ACTIONS, _get_sim_runtime
from immortal.models.prism.schema import build_tile_relation_table

CSRC_DIR = pathlib.Path(__file__).resolve().parents[1] / "cuda/csrc"
IMM_MAX_E = 65
IMM_FIXED = 39
IMM_MAX_S = IMM_FIXED + IMM_MAX_E  # 104
IMM_ORACLE_TILE_DIM = 24
IMM_ORACLE_SEAT_DIM = 10

# Exact vocabularies matching immortal_tokenize.cu (vocab==2 columns treated as 0/1 float flags)
ROUND_VOCABS: Tuple[int, ...] = (
    6, 5, 13, 17, 17, 19, 5,
    2, 2, 2, 2, 2, 2, 2,
    4, 5, 35, 2, 2, 3, 2,
)
SEAT_VOCABS: Tuple[int, ...] = (
    5, 5, 5, 4, 2, 2, 2, 5, 5, 25, 6, 5, 2, 2, 24, 2,
)
TILE_VOCABS: Tuple[int, ...] = (
    35, 5, 2, 2, 5, 5, 5, 2, 2,
    4, 4, 4,
    3, 3, 3, 3,
    2, 2, 2, 2, 2,
)
EVENT_VOCABS: Tuple[int, ...] = (
    8, 5, 35, 2, 2, 2, 5, 35, 5, 5, 87, 2,
)

_IMM_TOK_MOD = None


def _get_immortal_tok_kernels():
    global _IMM_TOK_MOD
    if _IMM_TOK_MOD is None:
        _IMM_TOK_MOD = load_cu_file(
            CSRC_DIR / "immortal_tokenize.cu",
            header_files=[
                CSRC_DIR / "shanten.cuh",
                CSRC_DIR / "agari.cuh",
                CSRC_DIR / "state.cuh",
                CSRC_DIR / "legal.cuh",
            ],
        )
    k_tok = _IMM_TOK_MOD.kernel("immortal_tokenize_warp_kernel", "p" * 24 + "iii")
    k_meta = _IMM_TOK_MOD.kernel("immortal_read_round_meta_kernel", "pppppi")
    return k_tok, k_meta


@dataclass
class ImmortalBatch:
    """Compact GPU batch produced by ImmortalTokenizer."""
    round_cat: torch.Tensor       # [B, 1, 21] uint8
    round_sca: torch.Tensor       # [B, 1, 2] float32
    seat_cat: torch.Tensor        # [B, 4, 16] uint8
    seat_sca: torch.Tensor        # [B, 4, 4] float32
    tile_cat: torch.Tensor        # [B, 34, 21] uint8
    event_cat: torch.Tensor       # [B, E, 12] uint8
    event_sca: torch.Tensor       # [B, E, 1] float32
    token_mask: torch.Tensor      # [B, 39 + E] uint8
    rel_attr: torch.Tensor        # [B, 39 + E, 9] uint8
    last_tile: torch.Tensor       # [B] int64
    legal_mask: torch.Tensor      # [B, 85] uint8
    round_meta: torch.Tensor      # [B, 4] int32 (kyoku, honba, kyotaku, round_seq)
    # Optional CTDE Oracle & Aux targets (None when extract_oracle=False)
    oracle_tile: Optional[torch.Tensor] = None  # [B, 34, 24] float32
    oracle_seat: Optional[torch.Tensor] = None  # [B, 4, 10] float32
    aux_tenpai: Optional[torch.Tensor] = None   # [B, 3] float32
    aux_wait: Optional[torch.Tensor] = None     # [B, 3, 34] float32
    aux_danger: Optional[torch.Tensor] = None   # [B, 3, 34] float32


class ImmortalTokenizer:
    """Reusable GPU buffer pool + warp-parallel CUDA tokenizer for ImmortalEnv."""

    def __init__(self, max_batch: int = 2048, device: str | torch.device = "cuda"):
        self.device = torch.device(device)
        self.max_batch = max_batch
        self._k_tok, self._k_meta = _get_immortal_tok_kernels()
        _, tables, _ = _get_sim_runtime()
        self._sk, self._hk, self._sv, self._hv = tables

        B = max_batch
        self.round_cat = torch.empty((B, 1, 21), dtype=torch.uint8, device=self.device)
        self.round_sca = torch.empty((B, 1, 2), dtype=torch.float32, device=self.device)
        self.seat_cat = torch.empty((B, 4, 16), dtype=torch.uint8, device=self.device)
        self.seat_sca = torch.empty((B, 4, 4), dtype=torch.float32, device=self.device)
        self.tile_cat = torch.empty((B, 34, 21), dtype=torch.uint8, device=self.device)
        self.event_cat = torch.empty((B, IMM_MAX_E, 12), dtype=torch.uint8, device=self.device)
        self.event_sca = torch.empty((B, IMM_MAX_E, 1), dtype=torch.float32, device=self.device)
        self.token_mask = torch.empty((B, IMM_MAX_S), dtype=torch.uint8, device=self.device)
        self.rel_attr = torch.empty((B, IMM_MAX_S, 9), dtype=torch.uint8, device=self.device)
        self.last_tile = torch.empty((B,), dtype=torch.int64, device=self.device)
        self.round_meta = torch.empty((B, 4), dtype=torch.int32, device=self.device)
        self.batch_max_e = torch.empty((1,), dtype=torch.int32, device=self.device)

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
        self, env: ImmortalEnv
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Read (kyoku, honba, kyotaku, round_seq) for all B envs on GPU (<0.01 ms)."""
        B = env.num_envs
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
    ) -> ImmortalBatch:
        """Tokenize `env_ids` (or all B envs) on GPU in one warp-parallel launch."""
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
            M, use_ids, 1 if extract_oracle else 0,
        )

        if fixed_event_len is not None:
            E = int(fixed_event_len)
        else:
            # Align total sequence length S = 39 + E to a multiple of 8 for CUTLASS SDPA
            raw_e = int(self.batch_max_e.item())
            S_aligned = min(IMM_MAX_S, max(48, ((IMM_FIXED + raw_e + 7) // 8) * 8))
            E = S_aligned - IMM_FIXED
        S = IMM_FIXED + E

        return ImmortalBatch(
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
            oracle_tile=self.oracle_tile[:M] if extract_oracle else None,
            oracle_seat=self.oracle_seat[:M] if extract_oracle else None,
            aux_tenpai=self.aux_tenpai[:M] if extract_oracle else None,
            aux_wait=self.aux_wait[:M] if extract_oracle else None,
            aux_danger=self.aux_danger[:M] if extract_oracle else None,
        )


# =========================================================================
# Core Transformer Building Blocks
# =========================================================================

class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return fused_rms_norm(x, self.weight, self.eps)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w12 = nn.Linear(d_model, d_ff * 2, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w3(fused_swiglu_gate(self.w12(x)))


class RelTransformerBlock(nn.Module):
    def __init__(self, d_model: int = 256, n_heads: int = 8, d_ff: int = 688):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.rel_tbl = nn.Parameter(torch.zeros(112, n_heads, dtype=torch.float32))

        self.norm2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

    def forward(
        self,
        x: torch.Tensor,          # [B, S, D]
        mask: torch.Tensor,       # [B, S] uint8
        rel_attr: torch.Tensor,   # [B, S, 9] uint8
        tile_rel: torch.Tensor,   # [34*34] uint8
    ) -> torch.Tensor:
        B, S, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, S, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].permute(0, 2, 1, 3)  # [B, H, S, Dh]
        k = qkv[:, :, 1].permute(0, 2, 1, 3)
        v = qkv[:, :, 2].permute(0, 2, 1, 3)
        attn = rel_sdpa(q, k, v, mask, rel_attr, self.rel_tbl, tile_rel)
        attn = attn.permute(0, 2, 1, 3).reshape(B, S, D)
        x = x + self.proj(attn)
        x = x + self.ffn(self.norm2(x))
        return x


class GroupTokenEmbedder(nn.Module):
    """Fused categorical + binary-flag + continuous-scalar token embedder."""

    def __init__(
        self,
        vocabs: Sequence[int],
        emb_dim: int,
        num_scalars: int,
        d_model: int,
    ):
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
        self.norm = RMSNorm(d_model)

    def forward(
        self, cat: torch.Tensor, sca: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        # cat: [B, N, C] uint8; sca: [B, N, Fs] float32 or None
        B, N, _ = cat.shape
        parts = []
        if self.cat_cols.numel() > 0:
            c = cat.index_select(-1, self.cat_cols).long() + self.offsets
            parts.append(self.emb(c).reshape(B, N, -1))
        if self.flag_cols.numel() > 0:
            f = cat.index_select(-1, self.flag_cols).to(self.proj.weight.dtype)
            parts.append(f)
        if sca is not None:
            parts.append(sca.to(self.proj.weight.dtype))
        feat = torch.cat(parts, dim=-1)
        return self.norm(self.proj(feat))


class ImmortalBackbone(nn.Module):
    """Token embedding + N-layer Relation-Biased Transformer encoder."""

    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        d_ff: int = 688,
        use_oracle: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.n_layers = n_layers
        self.use_oracle = use_oracle

        self.round_emb = GroupTokenEmbedder(ROUND_VOCABS, emb_dim=12, num_scalars=2, d_model=d_model)
        self.seat_emb = GroupTokenEmbedder(SEAT_VOCABS, emb_dim=12, num_scalars=4, d_model=d_model)
        self.tile_emb = GroupTokenEmbedder(TILE_VOCABS, emb_dim=8, num_scalars=0, d_model=d_model)
        self.event_emb = GroupTokenEmbedder(EVENT_VOCABS, emb_dim=8, num_scalars=1, d_model=d_model)
        self.type_emb = nn.Parameter(torch.zeros(4, d_model))

        if use_oracle:
            # Zero-initialized residual projections so Oracle Critic can warm-init from Actor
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
            [RelTransformerBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(d_model)
        self.register_buffer(
            "tile_rel",
            build_tile_relation_table().to(dtype=torch.uint8).reshape(-1).contiguous(),
        )

    def forward(self, batch: ImmortalBatch) -> torch.Tensor:
        r = self.round_emb(batch.round_cat, batch.round_sca) + self.type_emb[0]
        s = self.seat_emb(batch.seat_cat, batch.seat_sca) + self.type_emb[1]
        t = self.tile_emb(batch.tile_cat, None) + self.type_emb[2]
        e = self.event_emb(batch.event_cat, batch.event_sca) + self.type_emb[3]

        if self.use_oracle:
            assert batch.oracle_tile is not None and batch.oracle_seat is not None
            ot = batch.oracle_tile.to(t.dtype)
            os_feat = batch.oracle_seat.to(s.dtype)
            t = t + self.oracle_tile_proj(ot)
            # Add full-information oracle seat embeddings to ALL 4 relative seats (0=self, 1..3=opps)
            s = s + self.oracle_seat_proj(os_feat)

        x = torch.cat([r, s, t, e], dim=1)  # [B, 39 + E, D]
        for blk in self.blocks:
            x = blk(x, batch.token_mask, batch.rel_attr, self.tile_rel)
        return self.final_norm(x)


# =========================================================================
# Structured 85-Action Tile-Action Decoder (Shared by Actor & Q-Critic)
# =========================================================================

class TileActionDecoder(nn.Module):
    """Decodes 85 native ImmortalEnv actions directly from (Global, Tiles[34], TargetTile).

    Preserves Prism's residual structural inductive bias without Kx CandidateReread:
      0..33 : Discard tile t       <- Tile[t] + Global
      34..36: Discard red 5m/5p/5s <- Discard[4/13/22] + RedOffset(Tile[4/13/22], Global)
      37    : Declare Riichi       <- Global + attention-pooled legal riichi tiles
      38..46: Chi(6)/Pon(2)/Daimin <- TargetTile + Global
      47..80: Ankan/Kakan tile t   <- Tile[t] + Global
      81..84: Tsumo/Ron/Kyuushu/Pass <- Global + TargetTile
    """

    def __init__(self, d_model: int = 256, out_channels: int = 1):
        super().__init__()
        self.out_channels = out_channels
        self.g_to_tile = nn.Linear(d_model, d_model, bias=False)
        self.discard_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, out_channels),
        )
        self.red_offset_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, out_channels),
        )
        self.kan_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, out_channels),
        )
        self.riichi_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, out_channels),
        )
        self.call_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, 9 * out_channels),
        )
        self.special_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 4 * out_channels),
        )
        self.register_buffer("red_idx", torch.tensor([4, 13, 22], dtype=torch.long))

    def forward(
        self,
        g: torch.Tensor,            # [B, D]
        tiles: torch.Tensor,        # [B, 34, D]
        last_tile: torch.Tensor,    # [B] int64
        riichi_tile_mask: torch.Tensor,  # [B, 34] float (1 if tile is legal riichi discard)
    ) -> torch.Tensor:
        """Returns [B, 85] if out_channels==1 else [B, out_channels, 85] in FP32."""
        B, _, D = tiles.shape
        C = self.out_channels

        tile_ctx = tiles + self.g_to_tile(g).unsqueeze(1)  # [B, 34, D]
        disc = self.discard_head(tile_ctx)                 # [B, 34, C]
        red_base = disc.index_select(1, self.red_idx)      # [B, 3, C]
        red_ctx = tile_ctx.index_select(1, self.red_idx)   # [B, 3, D]
        red_disc = red_base + self.red_offset_head(red_ctx)  # [B, 3, C]

        # Riichi pooled context over valid riichi discard tiles (falls back to mean of tiles)
        rm = riichi_tile_mask.to(tiles.dtype).unsqueeze(-1)  # [B, 34, 1]
        rm_sum = rm.sum(dim=1).clamp(min=1.0)
        riichi_pool = (tiles * rm).sum(dim=1) / rm_sum      # [B, D]
        riichi_out = self.riichi_head(torch.cat([g, riichi_pool], dim=-1)).unsqueeze(1)  # [B, 1, C]

        # Target tile for calls (38..46) & special actions (81..84)
        idx = last_tile.clamp(0, 33).view(B, 1, 1).expand(B, 1, D)
        tgt_tile = tiles.gather(1, idx).squeeze(1)          # [B, D]
        gt = torch.cat([g, tgt_tile], dim=-1)               # [B, 2D]
        calls = self.call_head(gt).view(B, 9, C)            # [B, 9, C]
        kans = self.kan_head(tile_ctx)                      # [B, 34, C]
        specials = self.special_head(gt).view(B, 4, C)      # [B, 4, C]

        out = torch.cat([disc, red_disc, riichi_out, calls, kans, specials], dim=1)  # [B, 85, C]
        out = out.float()
        if C == 1:
            return out.squeeze(-1)          # [B, 85]
        return out.transpose(1, 2).contiguous()  # [B, C, 85]


# =========================================================================
# Opponent Modeling Auxiliary Head (with Optional Zero-Init Residual Injection)
# =========================================================================

class OpponentModelingHead(nn.Module):
    """Predicts 3 opponents' Tenpai, Wait[3, 34], and Expected Deal-in Points[3, 34]."""

    def __init__(self, d_model: int = 256, d_bi: int = 64, inject_opp: bool = True):
        super().__init__()
        self.inject_opp = inject_opp
        self.tenpai_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 1),
        )
        self.seat_q = nn.Linear(d_model, d_bi * 2, bias=False)
        self.tile_k = nn.Linear(d_model, d_bi * 2, bias=False)
        self.d_bi = d_bi

        if inject_opp:
            # 3 opponents x 3 signals (tenpai_prob, wait_prob, log1p(danger_pts)) = 9 dims/tile
            self.inject_proj = nn.Linear(9, d_model)
            nn.init.zeros_(self.inject_proj.weight)
            nn.init.zeros_(self.inject_proj.bias)

    def forward(
        self, opp_seats: torch.Tensor, tiles: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # opp_seats: [B, 3, D], tiles: [B, 34, D]
        tp_logits = self.tenpai_head(opp_seats).squeeze(-1).float()  # [B, 3]

        sq = self.seat_q(opp_seats)  # [B, 3, 2*d_bi]
        tk = self.tile_k(tiles)      # [B, 34, 2*d_bi]
        sq_w, sq_d = sq.chunk(2, dim=-1)
        tk_w, tk_d = tk.chunk(2, dim=-1)
        scale = 1.0 / math.sqrt(self.d_bi)
        wait_logits = torch.einsum("bod,btd->bot", sq_w.float(), tk_w.float()) * scale
        danger_raw = torch.einsum("bod,btd->bot", sq_d.float(), tk_d.float()) * scale
        danger_pts = F.softplus(danger_raw)  # [B, 3, 34] non-negative expected ron pay (10k units)

        if self.inject_opp:
            tp_p = torch.sigmoid(tp_logits).unsqueeze(-1).expand(-1, -1, 34)  # [B, 3, 34]
            w_p = torch.sigmoid(wait_logits)                                  # [B, 3, 34]
            d_log = torch.log1p(danger_pts)                                   # [B, 3, 34]
            # [B, 34, 9]
            inj = torch.cat([tp_p, w_p, d_log], dim=1).transpose(1, 2).to(tiles.dtype)
            tiles = tiles + self.inject_proj(inj)

        return tiles, tp_logits, wait_logits, danger_pts


# =========================================================================
# Decentralized Actor & CTDE Oracle Dueling Q-Critic
# =========================================================================

@dataclass
class ActorOutput:
    logits: torch.Tensor             # [B, 85] masked FP32 logits
    raw_logits: torch.Tensor         # [B, 85] unmasked FP32 logits
    opp_tenpai_logits: torch.Tensor  # [B, 3] FP32
    opp_wait_logits: torch.Tensor    # [B, 3, 34] FP32
    opp_danger_pts: torch.Tensor     # [B, 3, 34] FP32


class ImmortalActor(nn.Module):
    """Decentralized policy network (~3.5M params for 4L d=256 h=8)."""

    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 4,
        n_heads: int = 8,
        d_ff: int = 688,
        inject_opp: bool = True,
    ):
        super().__init__()
        self.backbone = ImmortalBackbone(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, use_oracle=False
        )
        self.opp_head = OpponentModelingHead(d_model=d_model, d_bi=64, inject_opp=inject_opp)
        self.policy_head = TileActionDecoder(d_model=d_model, out_channels=1)

    def forward(self, batch: ImmortalBatch) -> ActorOutput:
        h = self.backbone(batch)
        g = h[:, 0, :]
        opp_seats = h[:, 2:5, :]
        tiles = h[:, 5:39, :]

        tiles_aug, tp_logits, w_logits, d_pts = self.opp_head(opp_seats, tiles)
        riichi_mask = batch.tile_cat[:, :, 19]  # legal_riichi_discard flag
        raw_logits = self.policy_head(g, tiles_aug, batch.last_tile, riichi_mask)
        masked_logits = raw_logits.masked_fill(batch.legal_mask == 0, -1e9)
        return ActorOutput(
            logits=masked_logits,
            raw_logits=raw_logits,
            opp_tenpai_logits=tp_logits,
            opp_wait_logits=w_logits,
            opp_danger_pts=d_pts,
        )


@dataclass
class CriticOutput:
    v_rel: torch.Tensor       # [B, 4] expected state value (relative seat order 0..3)
    v_logits: torch.Tensor    # [B, 4, K] HL-Gauss bin logits
    q_rel: torch.Tensor       # [B, 4, 85] pi-centered Dueling Q(x, a) (relative seat order)
    adv_rel: torch.Tensor     # [B, 4, 85] pi-centered advantage A(x, a)


class ImmortalOracleCritic(nn.Module):
    """CTDE Centralized Oracle Dueling Q-Critic with HL-Gauss Distributional Value Head.

    Outputs values in RELATIVE SEAT ORDER (0=active actor, 1=shimo, 2=toimen, 3=kami)
    for 4x seat-symmetry efficiency. Rotate by `current_player` to obtain absolute seats.
    """

    def __init__(
        self,
        d_model: int = 256,
        n_layers: int = 4,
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
        bin_w = (v_max - v_min) / num_bins
        self.sigma = sigma_ratio * bin_w

        self.backbone = ImmortalBackbone(
            d_model=d_model, n_layers=n_layers, n_heads=n_heads, d_ff=d_ff, use_oracle=use_oracle
        )
        # 4-player HL-Gauss value head: each relative seat token + Global -> K bins
        self.value_head = nn.Sequential(
            nn.Linear(d_model * 2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, num_bins),
        )
        # 4-player structured Tile-Action advantage head -> [B, 4, 85]
        self.adv_head = TileActionDecoder(d_model=d_model, out_channels=4)

        edges = torch.linspace(v_min, v_max, num_bins + 1, dtype=torch.float32)
        centers = 0.5 * (edges[:-1] + edges[1:])
        self.register_buffer("bin_edges", edges)
        self.register_buffer("bin_centers", centers)

    def init_from_actor(self, actor: ImmortalActor) -> None:
        """Warm-start Critic backbone from Actor weights (keeps Oracle projections at zero)."""
        actor_sd = actor.backbone.state_dict()
        self.backbone.load_state_dict(actor_sd, strict=False)

    def hl_gauss_target(self, target_scalar: torch.Tensor) -> torch.Tensor:
        """Convert scalar targets [...] into HL-Gauss categorical distributions [..., K]."""
        y = target_scalar.float().clamp(self.v_min, self.v_max).unsqueeze(-1)  # [..., 1]
        denom = math.sqrt(2.0) * self.sigma
        cdf = 0.5 * (1.0 + torch.erf((self.bin_edges - y) / denom))            # [..., K+1]
        probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
        z = probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return probs / z

    def hl_gauss_loss(self, v_logits: torch.Tensor, target_scalar: torch.Tensor) -> torch.Tensor:
        """Cross-entropy between HL-Gauss target distribution and predicted bin logits."""
        target_probs = self.hl_gauss_target(target_scalar)
        log_probs = F.log_softmax(v_logits.float(), dim=-1)
        return -(target_probs * log_probs).sum(dim=-1).mean()

    def forward(
        self,
        batch: ImmortalBatch,
        pi: torch.Tensor,  # [B, 85] legal-masked Actor action probabilities (detached)
    ) -> CriticOutput:
        h = self.backbone(batch)
        g = h[:, 0, :]                                       # [B, D]
        seats = h[:, 1:5, :]                                 # [B, 4, D]
        tiles = h[:, 5:39, :]                                # [B, 34, D]

        g_exp = g.unsqueeze(1).expand(-1, 4, -1)             # [B, 4, D]
        v_logits = self.value_head(torch.cat([seats, g_exp], dim=-1)).float()  # [B, 4, K]
        v_probs = F.softmax(v_logits, dim=-1)
        v_rel = (v_probs * self.bin_centers).sum(dim=-1)     # [B, 4]

        riichi_mask = batch.tile_cat[:, :, 19]
        raw_adv = self.adv_head(g, tiles, batch.last_tile, riichi_mask)  # [B, 4, 85]

        # Exact pi-centered Dueling Q: E_{a~pi}[Q(x, a)] == V(x) identically!
        pi_f = pi.detach().float()                           # [B, 85]
        mean_adv = torch.einsum("ba,bra->br", pi_f, raw_adv).unsqueeze(-1)  # [B, 4, 1]
        adv_rel = raw_adv - mean_adv
        q_rel = v_rel.unsqueeze(-1) + adv_rel                # [B, 4, 85]
        return CriticOutput(
            v_rel=v_rel,
            v_logits=v_logits,
            q_rel=q_rel,
            adv_rel=adv_rel,
        )


# =========================================================================
# Drop-in ImmortalEvaluator Agent Wrapper
# =========================================================================

class ImmortalAgent:
    """High-throughput GPU agent wrapping ImmortalActor (100% ImmortalEvaluator compatible)."""

    def __init__(
        self,
        actor: ImmortalActor,
        max_batch: int = 2048,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        temperature: float = 0.0,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.temperature = temperature
        self.actor = actor.to(device=self.device, dtype=dtype)
        self.actor.eval()
        self.tokenizer = ImmortalTokenizer(max_batch=max_batch, device=self.device)

    def reset_state(self, slot_ids: Optional[torch.Tensor] = None) -> None:
        # Stateless across native 85-action steps!
        return None

    @torch.no_grad()
    def act_subset(
        self, env: ImmortalEnv, env_ids: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if env_ids is not None and env_ids.numel() == 0:
            return torch.empty((0,), dtype=torch.int32, device=self.device)
        batch = self.tokenizer.tokenize(env, env_ids=env_ids, extract_oracle=False)
        out = self.actor(batch)
        if self.temperature <= 0.0:
            acts = out.logits.argmax(dim=-1).to(torch.int32)
        else:
            probs = F.softmax(out.logits / self.temperature, dim=-1)
            acts = torch.multinomial(probs, num_samples=1).squeeze(-1).to(torch.int32)
        return acts
