"""Exact PyTorch implementation of Epsilon-Prism v2 (1.77M inference params, zero Java/DJL)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from immortal.cuda.runtime import load_cu_file
from immortal.models.prism.loader import load_prism_checkpoint

_REL_SDPA_MOD = None
_REL_SDPA_KERNEL = None
_REL_SDPA_BF16_KERNEL = None
_RMS_NORM_BF16_KERNEL = None

def _ensure_rel_sdpa_mod():
    global _REL_SDPA_MOD, _REL_SDPA_KERNEL, _REL_SDPA_BF16_KERNEL, _RMS_NORM_BF16_KERNEL
    if _REL_SDPA_MOD is None:
        csrc = Path(__file__).resolve().parents[2] / "cuda/csrc/prism_rel_sdpa.cu"
        _REL_SDPA_MOD = load_cu_file(csrc)
        _REL_SDPA_KERNEL = _REL_SDPA_MOD.kernel("prism_rel_sdpa_kernel", "ppppppppiii")
        _REL_SDPA_BF16_KERNEL = _REL_SDPA_MOD.kernel("prism_rel_sdpa_bf16_kernel", "pppppppiiii")
        _RMS_NORM_BF16_KERNEL = _REL_SDPA_MOD.kernel("rms_norm_bf16_d256_kernel", "pppfi")

def _get_rel_sdpa_kernel():
    _ensure_rel_sdpa_mod()
    return _REL_SDPA_KERNEL

def _get_rel_sdpa_bf16_kernel():
    _ensure_rel_sdpa_mod()
    return _REL_SDPA_BF16_KERNEL

def _get_rms_norm_bf16_kernel():
    _ensure_rel_sdpa_mod()
    return _RMS_NORM_BF16_KERNEL
from immortal.models.prism.schema import (
    EVENT_LAYOUT,
    FIXED_TOKENS,
    KEY_CODES,
    REL_COL_EVENT,
    REL_COL_LAST_DISCARD,
    REL_COL_LINK,
    REL_COL_OWNER,
    REL_COL_RIICHI,
    REL_COL_SAFETY,
    REL_COL_TILE,
    ROLE_CALL,
    ROLE_DISCARD,
    ROLE_KAN,
    ROLE_KYUSHU,
    ROLE_PASS,
    ROLE_RIICHI,
    ROLE_RON,
    ROLE_TSUMO,
    ROUND_LAYOUT,
    SEAT_LAYOUT,
    TILE_LAYOUT,
    TRANSITION_LAYOUT,
    FieldLayout,
    build_tile_relation_table,
)


def rms_norm(x: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv * gain.float()).to(x.dtype)


class FieldPacker(nn.Module):
    def __init__(self, layout: FieldLayout):
        super().__init__()
        self.register_buffer("emb_cols", torch.tensor(layout.embedded_cols, dtype=torch.long), persistent=False)
        self.register_buffer("emb_offs", torch.tensor(layout.embedded_offsets, dtype=torch.long), persistent=False)
        self.register_buffer("flg_cols", torch.tensor(layout.flag_cols, dtype=torch.long), persistent=False)

    def forward(self, cat: torch.Tensor, table: torch.Tensor, *scalars: torch.Tensor) -> torch.Tensor:
        # cat: [..., W] uint8/int64
        ids = cat[..., self.emb_cols].long() + self.emb_offs
        emb = F.embedding(ids, table).flatten(-2)  # [..., K * d]
        flgs = cat[..., self.flg_cols].to(table.dtype)
        if scalars:
            return torch.cat([emb, flgs, *[s.to(table.dtype) for s in scalars]], dim=-1)
        return torch.cat([emb, flgs], dim=-1)


class PrismTokenEmbedding(nn.Module):
    def __init__(self, hidden: int = 256):
        super().__init__()
        self.packG = FieldPacker(ROUND_LAYOUT)
        self.packP = FieldPacker(SEAT_LAYOUT)
        self.packT = FieldPacker(TILE_LAYOUT)
        self.packE = FieldPacker(EVENT_LAYOUT)

        self.tableG = nn.Parameter(torch.empty(ROUND_LAYOUT.table_rows, 16))
        self.projectG = nn.Parameter(torch.empty(hidden, ROUND_LAYOUT.input_width(16, 1)))
        self.projectGBias = nn.Parameter(torch.empty(hidden))

        self.tableP = nn.Parameter(torch.empty(SEAT_LAYOUT.table_rows, 16))
        self.projectP = nn.Parameter(torch.empty(hidden, SEAT_LAYOUT.input_width(16, 2)))
        self.projectPBias = nn.Parameter(torch.empty(hidden))

        self.tableT = nn.Parameter(torch.empty(TILE_LAYOUT.table_rows, 8))
        self.projectT = nn.Parameter(torch.empty(hidden, TILE_LAYOUT.input_width(8, 0)))
        self.projectTBias = nn.Parameter(torch.empty(hidden))

        self.tableE = nn.Parameter(torch.empty(EVENT_LAYOUT.table_rows, 8))
        self.projectE = nn.Parameter(torch.empty(hidden, EVENT_LAYOUT.input_width(8, 1)))
        self.projectEBias = nn.Parameter(torch.empty(hidden))

    def forward(
        self,
        round_cat: torch.Tensor,   # [B, 1, 21]
        round_sca: torch.Tensor,   # [B, 1, 1]
        seat_cat: torch.Tensor,    # [B, 4, 21]
        seat_sca: torch.Tensor,    # [B, 4, 2]
        tile_cat: torch.Tensor,    # [B, 34, 18]
        event_cat: torch.Tensor,   # [B, E, 12]
        event_sca: torch.Tensor,   # [B, E, 1]
    ) -> torch.Tensor:
        g = F.linear(self.packG(round_cat, self.tableG, round_sca), self.projectG, self.projectGBias)
        p = F.linear(self.packP(seat_cat, self.tableP, seat_sca), self.projectP, self.projectPBias)
        t = F.linear(self.packT(tile_cat, self.tableT), self.projectT, self.projectTBias)
        if event_cat.shape[1] > 0:
            e = F.linear(self.packE(event_cat, self.tableE, event_sca), self.projectE, self.projectEBias)
            return torch.cat([g, p, t, e], dim=1)
        return torch.cat([g, p, t], dim=1)


class PrismEncoderLayer(nn.Module):
    def __init__(self, hidden: int = 256, ffn: int = 512, eps: float = 1e-5):
        super().__init__()
        self.hidden = hidden
        self.attention = hidden // 2
        self.heads = hidden // 32
        self.head_dim = 16
        self.scale = 1.0 / math.sqrt(16.0)
        self.eps = eps

        self.attentionNorm = nn.Parameter(torch.empty(hidden))
        self.qkv = nn.Parameter(torch.empty(3 * self.attention, hidden))
        self.qkvBias = nn.Parameter(torch.empty(3 * self.attention))
        self.relation = nn.Parameter(torch.empty(112, self.heads))
        self.output = nn.Parameter(torch.empty(hidden, self.attention))
        self.outputBias = nn.Parameter(torch.empty(hidden))

        self.ffnNorm = nn.Parameter(torch.empty(hidden))
        self.up = nn.Parameter(torch.empty(ffn, hidden))
        self.upBias = nn.Parameter(torch.empty(ffn))
        self.down = nn.Parameter(torch.empty(hidden, ffn))
        self.downBias = nn.Parameter(torch.empty(hidden))

    def forward_fused(
        self,
        x: torch.Tensor,           # [B, S, H]
        mask_u8: torch.Tensor,     # [B, S] uint8
        rel_attr: torch.Tensor,    # [B, S, 9] uint8
        tile_rel_u8: torch.Tensor, # [34, 34] uint8
        queries: int,
    ) -> torch.Tensor:
        B, S, _ = x.shape
        xn = rms_norm(x, self.attentionNorm, self.eps)
        A = self.attention
        if x.dtype == torch.bfloat16 and self.heads == 8 and self.head_dim == 16:
            out = torch.empty((B, queries, A), dtype=torch.bfloat16, device=x.device)
            if queries == S:
                qkv = F.linear(xn, self.qkv, self.qkvBias).contiguous()  # [B, S, 768] bf16
                _get_rel_sdpa_bf16_kernel()(
                    (B, 8, 1), (160, 1, 1),
                    qkv, qkv, mask_u8.contiguous(), rel_attr.contiguous(),
                    self.relation.contiguous(), tile_rel_u8, out,
                    B, queries, S, 1,
                )
            else:
                q = F.linear(xn[:, :queries], self.qkv[:A], self.qkvBias[:A]).contiguous()
                kv = F.linear(xn, self.qkv[A:], self.qkvBias[A:]).contiguous()
                _get_rel_sdpa_bf16_kernel()(
                    (B, 8, 1), (160, 1, 1),
                    q, kv, mask_u8.contiguous(), rel_attr.contiguous(),
                    self.relation.contiguous(), tile_rel_u8, out,
                    B, queries, S, 0,
                )
        else:
            q = F.linear(xn[:, :queries], self.qkv[:A], self.qkvBias[:A]).view(B, queries, self.heads, self.head_dim).float().contiguous()
            kv = F.linear(xn, self.qkv[A:], self.qkvBias[A:])
            k, v = kv.split(A, dim=-1)
            k = k.view(B, S, self.heads, self.head_dim).float().contiguous()
            v = v.view(B, S, self.heads, self.head_dim).float().contiguous()
            out_f = torch.empty((B, queries, self.heads, self.head_dim), dtype=torch.float32, device=x.device)
            _get_rel_sdpa_kernel()(
                (B, self.heads, 1), (160, 1, 1),
                q, k, v, mask_u8.contiguous(), rel_attr.contiguous(),
                self.relation.contiguous(), tile_rel_u8, out_f,
                B, queries, S,
            )
            out = out_f.view(B, queries, A).to(x.dtype)
        res = x[:, :queries] + F.linear(out, self.output, self.outputBias)
        h = F.silu(F.linear(rms_norm(res, self.ffnNorm, self.eps), self.up, self.upBias))
        return res + F.linear(h, self.down, self.downBias)

    def forward(
        self,
        x: torch.Tensor,           # [B, S, H]
        mask: torch.Tensor,        # [B, S] bool (True = valid token)
        rel_bias: torch.Tensor,    # [B, H_heads, Q, S] fp32
        queries: int,
    ) -> torch.Tensor:
        B, S, _ = x.shape
        xn = rms_norm(x, self.attentionNorm, self.eps)
        A = self.attention
        # Q for first `queries` tokens, K/V for all S tokens
        q = F.linear(xn[:, :queries], self.qkv[:A], self.qkvBias[:A])
        kv = F.linear(xn, self.qkv[A:], self.qkvBias[A:])
        k, v = kv.split(A, dim=-1)

        q = q.view(B, queries, self.heads, self.head_dim).transpose(1, 2).float()
        k = k.view(B, S, self.heads, self.head_dim).transpose(1, 2).float()
        v = v.view(B, S, self.heads, self.head_dim).transpose(1, 2).float()

        logits = torch.matmul(q, k.transpose(-2, -1)) * self.scale + rel_bias
        logits = logits.masked_fill(~mask[:, None, None, :], -1e9)
        attn = torch.softmax(logits, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, queries, A).to(x.dtype)

        res = x[:, :queries] + F.linear(out, self.output, self.outputBias)
        h = F.silu(F.linear(rms_norm(res, self.ffnNorm, self.eps), self.up, self.upBias))
        return res + F.linear(h, self.down, self.downBias)


class PrismCandidateLayer(nn.Module):
    def __init__(self, hidden: int = 256, ffn: int = 512, eps: float = 1e-5):
        super().__init__()
        self.hidden = hidden
        self.attention = hidden // 2
        self.heads = hidden // 32
        self.head_dim = 16
        self.scale = 1.0 / math.sqrt(16.0)
        self.eps = eps

        self.packT = FieldPacker(TRANSITION_LAYOUT)
        self.table = nn.Parameter(torch.empty(TRANSITION_LAYOUT.table_rows, 8))
        self.project = nn.Parameter(torch.empty(hidden, TRANSITION_LAYOUT.input_width(8, 6 + 8)))
        self.projectBias = nn.Parameter(torch.empty(hidden))
        self.tileEntry = nn.Parameter(torch.empty(hidden, hidden))

        self.queryNorm = nn.Parameter(torch.empty(hidden))
        self.query = nn.Parameter(torch.empty(self.attention, hidden))
        self.queryBias = nn.Parameter(torch.empty(self.attention))
        self.keyValue = nn.Parameter(torch.empty(2 * self.attention, hidden))
        self.keyValueBias = nn.Parameter(torch.empty(2 * self.attention))
        self.codeKey = nn.Parameter(torch.empty(KEY_CODES, self.attention))
        self.codeValue = nn.Parameter(torch.empty(KEY_CODES, self.attention))
        self.output = nn.Parameter(torch.empty(hidden, self.attention))
        self.outputBias = nn.Parameter(torch.empty(hidden))

        self.ffnNorm = nn.Parameter(torch.empty(hidden))
        self.up = nn.Parameter(torch.empty(ffn, hidden))
        self.upBias = nn.Parameter(torch.empty(ffn))
        self.down = nn.Parameter(torch.empty(hidden, ffn))
        self.downBias = nn.Parameter(torch.empty(hidden))

    def forward(
        self,
        states: torch.Tensor,          # [B, 39, H]
        trans_cat: torch.Tensor,       # [B, T, 18] uint8
        trans_sca: torch.Tensor,       # [B, T, 6]
        discard_exact: torch.Tensor,   # [B, T, 8] fp32
        trans_codes: torch.Tensor,     # [B, T, 39] int64 (0..108)
    ) -> torch.Tensor:
        B, T, _ = trans_cat.shape
        A = self.attention
        packed = self.packT(trans_cat, self.table, trans_sca, discard_exact)
        t0 = F.linear(packed, self.project, self.projectBias)

        # 蟿(t): call_discard (col 3) if > 0 else main_tile (col 1) -> 1..34 (0 = none)
        call_d = trans_cat[..., 3].long()
        main_t = trans_cat[..., 1].long()
        tau = torch.where(call_d > 0, call_d, main_t)  # [B, T] in 0..34
        present = (tau > 0).to(t0.dtype).unsqueeze(-1)
        tile_pos = (5 - 1) + tau.clamp(min=1)  # fixed token index 5..38
        # Gather states[b, tile_pos[b, t], :]
        gather_idx = tile_pos.unsqueeze(-1).expand(B, T, self.hidden)
        y_tau = torch.gather(states, 1, gather_idx) * present
        t0 = t0 + F.linear(y_tau, self.tileEntry)

        # Cross-Attention: Q [B, T, heads, 16], K/V [B, 39, heads, 16] + E_k/E_v[code]
        q = F.linear(rms_norm(t0, self.queryNorm, self.eps), self.query, self.queryBias)
        q = q.view(B, T, self.heads, self.head_dim).float()

        kv = F.linear(states, self.keyValue, self.keyValueBias)  # [B, 39, 2A]
        k_base, v_base = kv.split(A, dim=-1)
        k_base = k_base.view(B, FIXED_TOKENS, self.heads, self.head_dim).float()
        v_base = v_base.view(B, FIXED_TOKENS, self.heads, self.head_dim).float()

        # Key/Value code offsets: [B, T, 39, heads, 16]
        # To avoid huge [B, T, 39, A] intermediate, decompose:
        #   q路(K_j + E_k[c]) = (q路K_j) + (q路E_k[c])
        #   sum_j attn_j * (V_j + E_v[c]) = (attn @ V_base) + sum_j attn_j * E_v[c]
        # Notice q路E_k is [B, T, heads, 109] (tiny!) and we just gather by trans_codes [B, T, 39]!
        ek = self.codeKey.float().view(KEY_CODES, self.heads, self.head_dim)   # [109, h, 16]
        ev = self.codeValue.float().view(KEY_CODES, self.heads, self.head_dim) # [109, h, 16]

        # Base dot: [B, h, T, 39]
        logits_base = torch.einsum("bthd,bjhd->bhtj", q, k_base)
        # Code dot: [B, T, h, 109] -> gather trans_codes [B, T, 39] -> [B, h, T, 39]
        q_ek = torch.einsum("bthd,chd->bhtc", q, ek)  # [B, h, T, 109]
        tc_exp = trans_codes.unsqueeze(1).expand(B, self.heads, T, FIXED_TOKENS)
        logits_code = torch.gather(q_ek, 3, tc_exp)
        logits = (logits_base + logits_code) * self.scale
        attn = torch.softmax(logits, dim=-1)  # [B, h, T, 39]

        # Base value: [B, T, h, 16]
        out_base = torch.einsum("bhtj,bjhd->bthd", attn, v_base)
        # Code value: scatter-add attn weights into 109 code bins per (b, h, t) -> matmul with ev!
        # attn_code_w: [B, h, T, 109] 鈥?ZERO [B, T, 39, 128] memory blowup!!
        code_w = torch.zeros((B, self.heads, T, KEY_CODES), dtype=torch.float32, device=states.device)
        code_w.scatter_add_(3, tc_exp, attn)
        out_code = torch.einsum("bhtc,chd->bthd", code_w, ev)
        out = (out_base + out_code).reshape(B, T, A).to(t0.dtype)

        t1 = t0 + F.linear(out, self.output, self.outputBias)
        h = F.silu(F.linear(rms_norm(t1, self.ffnNorm, self.eps), self.up, self.upBias))
        return t1 + F.linear(h, self.down, self.downBias)


class PrismDiscardValue(nn.Module):
    def __init__(self, hidden: int = 256, gate: int = 256, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.norm = nn.Parameter(torch.empty(hidden))
        self.hidden = nn.Parameter(torch.empty(gate, hidden))
        self.hiddenBias = nn.Parameter(torch.empty(gate))
        self.output = nn.Parameter(torch.empty(gate))
        self.exact = nn.Parameter(torch.empty(8))

    def forward(self, z: torch.Tensor, discard_exact: torch.Tensor) -> torch.Tensor:
        u = F.linear(rms_norm(z, self.norm, self.eps), self.hidden, self.hiddenBias).float()
        return (F.silu(u) * self.output.float()).sum(dim=-1) + (discard_exact.float() * self.exact.float()).sum(dim=-1)


class PrismValueGraphHead(nn.Module):
    TAU = 0.01

    def __init__(self, hidden: int = 256, gate: int = 256, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.norm = nn.Parameter(torch.empty(hidden))
        self.hidden = nn.Parameter(torch.empty(gate, 3 * hidden))
        self.hiddenBias = nn.Parameter(torch.empty(gate))
        self.kindOffset = nn.Parameter(torch.empty(6, gate))
        self.exactProjection = nn.Parameter(torch.empty(6, gate, 10))
        self.output = nn.Parameter(torch.empty(6, gate))
        self.outputBias = nn.Parameter(torch.empty(6))
        self.exactOutput = nn.Parameter(torch.empty(6, 10))

    def gate_delta(
        self,
        e_chosen: torch.Tensor,  # [N, H] fp32
        e_base: torch.Tensor,    # [N, H] fp32
        h_state: torch.Tensor,   # [N, H] compute
        kinds: torch.Tensor,     # [N] int64 in 0..5
        exact: torch.Tensor,     # [N, 10] fp32
    ) -> torch.Tensor:
        dt = self.hidden.dtype
        inp = torch.cat([
            rms_norm(e_chosen.to(dt), self.norm, self.eps),
            rms_norm(e_base.to(dt), self.norm, self.eps),
            h_state.to(dt),
        ], dim=-1)
        u = F.linear(inp, self.hidden, self.hiddenBias).float()
        u = u + self.kindOffset.float()[kinds]
        # exactProjection[kinds]: [N, G, 10], exact: [N, 10] -> [N, G]
        u = u + torch.einsum("ngk,nk->ng", self.exactProjection.float()[kinds], exact.float())
        delta = (F.silu(u) * self.output.float()[kinds]).sum(dim=-1)
        delta = delta + self.outputBias.float()[kinds]
        delta = delta + (exact.float() * self.exactOutput.float()[kinds]).sum(dim=-1)
        return delta


class PrismV2Network(nn.Module):
    """Exact Epsilon-Prism v2 inference network (hidden=256, ffn=512, gate=256, depth=2)."""

    def __init__(self, hidden: int = 256, ffn: int = 512, gate: int = 256, depth: int = 2):
        super().__init__()
        self.hidden = hidden
        self.depth = depth
        self.eps = 1e-5 * (256.0 / hidden)

        self.stateEmbedding = PrismTokenEmbedding(hidden)
        self.encoders = nn.ModuleList([PrismEncoderLayer(hidden, ffn, self.eps) for _ in range(depth)])
        self.finalNorm_gain = nn.Parameter(torch.empty(hidden))
        self.candidate = PrismCandidateLayer(hidden, ffn, self.eps)
        self.discardValue = PrismDiscardValue(hidden, gate, self.eps)
        self.gates = PrismValueGraphHead(hidden, gate, self.eps)

        tr = build_tile_relation_table()
        self.register_buffer("tile_rel_table", tr, persistent=False)
        self.register_buffer("tile_rel_u8", tr.to(torch.uint8).contiguous(), persistent=False)

    @classmethod
    def from_checkpoint(cls, ckpt_dir: str | Path, device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> "PrismV2Network":
        meta, sd = load_prism_checkpoint(ckpt_dir)
        assert meta["architecture"] == "epsilon-prism-v2", f"Unsupported arch: {meta['architecture']}"
        sh = meta["shape"]
        net = cls(hidden=sh["hidden"], ffn=sh["ffn"], gate=sh["gate"], depth=sh["depth"])
        # Remap keys to PyTorch module names
        mapped = {}
        for k, v in sd.items():
            if k.startswith(("reading.", "outcome.")):
                continue
            if k == "finalNorm.gain":
                mapped["finalNorm_gain"] = v
            elif k.startswith("encoder"):
                idx = k[7]
                rest = k[9:]
                mapped[f"encoders.{idx}.{rest}"] = v
            else:
                mapped[k] = v
        missing, unexpected = net.load_state_dict(mapped, strict=True)
        assert not missing and not unexpected
        net.to(device=device, dtype=dtype)
        # Keep fp32-sensitive lookup/head weights in fp32 (matching PrismNetwork.java javadoc)
        for enc in net.encoders:
            enc.relation.data = enc.relation.data.float()
        net.candidate.codeKey.data = net.candidate.codeKey.data.float()
        net.candidate.codeValue.data = net.candidate.codeValue.data.float()
        net.discardValue.output.data = net.discardValue.output.data.float()
        net.discardValue.exact.data = net.discardValue.exact.data.float()
        net.gates.kindOffset.data = net.gates.kindOffset.data.float()
        net.gates.exactProjection.data = net.gates.exactProjection.data.float()
        net.gates.output.data = net.gates.output.data.float()
        net.gates.outputBias.data = net.gates.outputBias.data.float()
        net.gates.exactOutput.data = net.gates.exactOutput.data.float()
        net.eval()
        return net

    def compute_relation_codes(self, rel_attr: torch.Tensor) -> torch.Tensor:
        """Compute 7 relation segment codes [B, S, S, 7] (int64, 0..15) matching RelationClass.java."""
        B, S, _ = rel_attr.shape
        device = rel_attr.device
        a = rel_attr.long()

        # Token types: 0=ROUND, 1=SEAT(1..4), 2=TILE(5..38), 3=EVENT(39..S-1)
        tt = torch.full((S,), 3, dtype=torch.long, device=device)
        tt[0] = 0
        tt[1:5] = 1
        tt[5:39] = 2
        tq = tt.view(1, S, 1)
        tk = tt.view(1, 1, S)

        # Seg 0: type pair = 4 * tq + tk (0..15)
        seg0 = (4 * tq + tk).expand(B, S, S)

        # Seg 1 & 2: tile relations (0..22 -> seg1 = c+1 if c<15 else 0; seg2 = c-14 if c>=15 else 0)
        tile_q = a[:, :, REL_COL_TILE].unsqueeze(2)  # [B, S, 1]
        tile_k = a[:, :, REL_COL_TILE].unsqueeze(1)  # [B, 1, S]
        both_tile = (tile_q > 0) & (tile_k > 0)
        tr = self.tile_rel_table[(tile_q - 1).clamp(min=0), (tile_k - 1).clamp(min=0)]
        seg1 = torch.where(both_tile & (tr < 15), tr + 1, torch.zeros_like(tr))
        seg2 = torch.where(both_tile & (tr >= 15), tr - 14, torch.zeros_like(tr))

        # Seg 3: owner (seat)
        oq = a[:, :, REL_COL_OWNER].unsqueeze(2)
        ok = a[:, :, REL_COL_OWNER].unsqueeze(1)
        seg3 = torch.where(
            (oq > 0) & (ok > 0),
            1 + ((ok - oq + 4) & 3),
            torch.where(ok > 0, 4 + ok, torch.where(oq > 0, 8 + oq, torch.zeros_like(oq))),
        )

        # Seg 4: riichi relation
        ev_q = a[:, :, REL_COL_EVENT].unsqueeze(2)
        ev_k = a[:, :, REL_COL_EVENT].unsqueeze(1)
        rk = a[:, :, REL_COL_RIICHI].unsqueeze(1)
        dq = a[:, :, REL_COL_LAST_DISCARD].unsqueeze(2)
        q_is_ev = (tq == 3)
        k_is_ev = (tk == 3)
        k_is_seat = (tk == 1)

        def before_after(pos, rpos):
            return torch.where(
                rpos == 0,
                torch.zeros_like(pos),
                torch.where(pos < rpos, torch.ones_like(pos), torch.where(pos == rpos, torch.full_like(pos, 2), torch.full_like(pos, 3))),
            )

        ba_k = before_after(ev_k, rk)
        after_last_d = ((dq > 0) & (ev_k > dq)).long() * 4
        ba_q = before_after(ev_q, rk)
        seg4 = torch.where(
            k_is_ev,
            1 + ba_k + after_last_d,
            torch.where(q_is_ev & k_is_seat, 9 + ba_q, torch.zeros_like(ev_k)),
        )

        # Seg 5: time
        both_ev = q_is_ev & k_is_ev
        delta = ev_k - ev_q
        ad = delta.abs()
        bucket = (ad >= 1).long() + (ad >= 2).long() + (ad >= 4).long() + (ad >= 8).long()
        sgn = torch.sign(delta)
        t_both = 5 + sgn * bucket
        now = a[:, 0, REL_COL_EVENT].view(B, 1, 1)
        dist = (now - ev_k).clamp(min=0)
        t_non_ev = 10 + (dist >= 5).long() + (dist >= 9).long() + (dist >= 17).long()
        seg5 = torch.where(both_ev, t_both, torch.where((~q_is_ev) & k_is_ev, t_non_ev, torch.zeros_like(delta)))

        # Seg 6: link & safety
        lq = a[:, :, REL_COL_LINK].unsqueeze(2)
        lk = a[:, :, REL_COL_LINK].unsqueeze(1)
        ev_link = torch.where((lq > 0) & (lq == ev_k), torch.ones_like(lq), torch.where((lk > 0) & (lk == ev_q), torch.full_like(lk, 2), torch.zeros_like(lq)))

        # Safety for SEAT->TILE (oq in 2..4, tk==2) and TILE->SEAT (tq==2, ok in 2..4)
        # Safety columns are REL_COL_SAFETY + 0,1,2 for opponent seats 1,2,3 (owner ID 2,3,4)
        saf_k = a[:, :, REL_COL_SAFETY : REL_COL_SAFETY + 3]  # [B, S, 3]
        saf_q = saf_k
        opp_q_idx = (oq - 2).clamp(0, 2)  # [B, S, 1]
        opp_k_idx = (ok - 2).clamp(0, 2)  # [B, 1, S]
        # Gather safety[opp] for each (b, q, k)
        s_seat_tile = torch.gather(saf_k.unsqueeze(1).expand(B, S, S, 3), 3, opp_q_idx.unsqueeze(-1).expand(B, S, S, 1)).squeeze(-1)
        s_tile_seat = torch.gather(saf_q.unsqueeze(2).expand(B, S, S, 3), 3, opp_k_idx.unsqueeze(-1).expand(B, S, S, 1)).squeeze(-1)

        seg6 = torch.where(
            both_ev,
            ev_link,
            torch.where(
                (tq == 1) & (tk == 2) & (oq > 1),
                3 + s_seat_tile,
                torch.where((tq == 2) & (tk == 1) & (ok > 1), 7 + s_tile_seat, torch.zeros_like(ev_link)),
            ),
        )

        # Add segment row offsets: 0, 16, 32, 48, 64, 80, 96
        return torch.stack([seg0, seg1 + 16, seg2 + 32, seg3 + 48, seg4 + 64, seg5 + 80, seg6 + 96], dim=-1)

    @torch.no_grad()
    def forward_scores(
        self,
        round_cat: torch.Tensor,      # [B, 1, 21]
        round_sca: torch.Tensor,      # [B, 1, 1]
        seat_cat: torch.Tensor,       # [B, 4, 21]
        seat_sca: torch.Tensor,       # [B, 4, 2]
        tile_cat: torch.Tensor,       # [B, 34, 18]
        event_cat: torch.Tensor,      # [B, E, 12]
        event_sca: torch.Tensor,      # [B, E, 1]
        token_mask: torch.Tensor,     # [B, 39+E] bool
        rel_attr: torch.Tensor,       # [B, 39+E, 9]
        trans_cat: torch.Tensor,      # [B, T, 18]
        trans_sca: torch.Tensor,      # [B, T, 6]
        discard_exact: torch.Tensor,  # [B, T, 8] fp32
        trans_codes: torch.Tensor,    # [B, T, 39] int64
        # Per-action metadata (padded to max A actions per row):
        action_valid: torch.Tensor,   # [B, A] bool
        action_role: torch.Tensor,    # [B, A] int64 (ROLE_*)
        action_t_start: torch.Tensor, # [B, A] int64 (start index in 0..T-1)
        action_t_cnt: torch.Tensor,   # [B, A] int64 (number of transitions, 1..11)
        action_base: torch.Tensor,    # [B, A] int64 (base action idx in 0..A-1, or -1)
        action_exact: torch.Tensor,   # [B, A, 10] fp32
        use_fused_cuda: bool = True,
    ) -> torch.Tensor:
        """Compute exact ValueGraphHead scores [B, A] (FP32) matching Epsilon-Prism v2."""
        B, S = token_mask.shape
        x = self.stateEmbedding(round_cat, round_sca, seat_cat, seat_sca, tile_cat, event_cat, event_sca)

        if use_fused_cuda and S <= 160:
            mask_u8 = token_mask.to(torch.uint8)
            x = self.encoders[0].forward_fused(x, mask_u8, rel_attr, self.tile_rel_u8, queries=S)
            states = self.encoders[1].forward_fused(x, mask_u8, rel_attr, self.tile_rel_u8, queries=FIXED_TOKENS)
        else:
            rc = self.compute_relation_codes(rel_attr)
            rel0 = self.encoders[0].relation[rc].sum(dim=-2).permute(0, 3, 1, 2).contiguous()
            x = self.encoders[0](x, token_mask, rel0, queries=S)
            rel1 = self.encoders[1].relation[rc[:, :FIXED_TOKENS]].sum(dim=-2).permute(0, 3, 1, 2).contiguous()
            states = self.encoders[1](x, token_mask, rel1, queries=FIXED_TOKENS)
        states = rms_norm(states, self.finalNorm_gain, self.eps)  # [B, 39, H]
        h_round = states[:, 0, :]  # [B, H]

        # Candidate transitions
        z = self.candidate(states, trans_cat, trans_sca, discard_exact, trans_codes)  # [B, T, H]
        B_vals = self.discardValue(z, discard_exact)  # [B, T] fp32
        z_fp32 = z.float()

        # Aggregate transition representations e_a [B, A, H] for each action a
        # Fast path: >98% of actions have action_t_cnt == 1 -> direct gather [B, A, H], ZERO [B, A, 11, H] blowup!
        A = action_valid.shape[1]
        device = states.device
        T_max = z.shape[1]
        b_idx2 = torch.arange(B, device=device).unsqueeze(1)
        t_first = action_t_start.clamp(0, max(T_max - 1, 0))
        e_act = z_fp32[b_idx2, t_first]  # [B, A, H]
        e_act = torch.where((action_t_cnt > 0).unsqueeze(-1), e_act, torch.zeros_like(e_act))

        multi_mask = action_valid & (action_t_cnt > 1)
        mb, ma = torch.where(multi_mask)
        if mb.numel() > 0:
            m_cnt = action_t_cnt[mb, ma]  # [M_multi]
            max_k = int(m_cnt.max().item())
            k_offs = torch.arange(max_k, device=device).unsqueeze(0)  # [1, K]
            k_mask = k_offs < m_cnt.unsqueeze(-1)  # [M_multi, K]
            t_idx = (action_t_start[mb, ma].unsqueeze(-1) + k_offs).clamp(0, max(T_max - 1, 0))
            b_logits = B_vals[mb.unsqueeze(-1), t_idx] / PrismValueGraphHead.TAU
            b_logits = b_logits.masked_fill(~k_mask, -1e9)
            w = torch.softmax(b_logits, dim=-1) * k_mask.float()
            e_multi = (z_fp32[mb.unsqueeze(-1), t_idx] * w.unsqueeze(-1)).sum(dim=1)
            e_act[mb, ma] = e_multi

        # Compute turn-level discard representation e_bar for KAN/TSUMO/KYUSHU gates:
        #   e_bar = sum_{discard actions} softmax(B / tau) * e_a
        is_discard = action_valid & (action_role == ROLE_DISCARD)
        scores = torch.zeros((B, A), dtype=torch.float32, device=device)

        # 1. DISCARD scores = B(t_first)
        disc_b = B_vals[torch.arange(B, device=device).unsqueeze(1), action_t_start.clamp(0, max(T_max - 1, 0))]
        scores = torch.where(is_discard, disc_b, scores)

        # Compute e_bar [B, H] over discard actions
        disc_logits = disc_b / PrismValueGraphHead.TAU
        disc_logits = disc_logits.masked_fill(~is_discard, -1e9)
        has_disc = is_discard.any(dim=1)
        disc_w = torch.softmax(disc_logits, dim=-1) * is_discard.float()
        e_bar = (e_act * disc_w.unsqueeze(-1)).sum(dim=1)  # [B, H]

        # 2. Evaluate all gate actions in one flat batched call!
        # Gate roles: RIICHI(1->0), CALL(2->1), KAN(3->2), TSUMO(4->3), RON(5->4), KYUSHU(6->5)
        is_gate = action_valid & (action_role >= ROLE_RIICHI) & (action_role <= ROLE_KYUSHU)
        gb, ga = torch.where(is_gate)
        if gb.numel() > 0:
            roles_g = action_role[gb, ga]
            kinds_g = roles_g - 1  # 0..5
            e_chosen_g = e_act[gb, ga]
            base_a = action_base[gb, ga]
            # Turn gates (KAN, TSUMO, KYUSHU) have base_a < 0 -> use e_bar[gb]!
            # RIICHI & RESPONSE gates have base_a >= 0 -> use e_act[gb, base_a]!
            e_base_g = torch.where(
                (base_a >= 0).unsqueeze(-1),
                e_act[gb, base_a.clamp(min=0)],
                e_bar[gb],
            )
            delta_g = self.gates.gate_delta(
                e_chosen_g, e_base_g, h_round[gb], kinds_g, action_exact[gb, ga]
            )

            # Compose scores:
            # - RIICHI: s[dama] + delta
            # - CALL / RON (RESPONSE): delta (since s[PASS] = 0)
            # - KAN / TSUMO / KYUSHU (TURN): max_{DISCARD U RIICHI}(s) + delta
            delta_grid = torch.zeros((B, A), dtype=torch.float32, device=device)
            delta_grid[gb, ga] = delta_g

            # Apply RIICHI first (depends on DISCARD)
            is_riichi = action_valid & (action_role == ROLE_RIICHI)
            dama_s = scores[torch.arange(B, device=device).unsqueeze(1), action_base.clamp(min=0)]
            scores = torch.where(is_riichi, dama_s + delta_grid, scores)

            # Apply RESPONSE gates (CALL, RON)
            is_resp = action_valid & ((action_role == ROLE_CALL) | (action_role == ROLE_RON))
            scores = torch.where(is_resp, delta_grid, scores)

            # Apply TURN gates (KAN, TSUMO, KYUSHU): pivot M = max over DISCARD U RIICHI
            is_pivot = is_discard | is_riichi
            piv_vals = scores.masked_fill(~is_pivot, -1e30)
            peak = piv_vals.max(dim=1, keepdim=True).values
            peak = torch.where(is_pivot.any(dim=1, keepdim=True), peak, torch.zeros_like(peak))
            is_turn_gate = action_valid & ((action_role == ROLE_KAN) | (action_role == ROLE_TSUMO) | (action_role == ROLE_KYUSHU))
            scores = torch.where(is_turn_gate, peak + delta_grid, scores)

        return scores.masked_fill(~action_valid, -1e30)
