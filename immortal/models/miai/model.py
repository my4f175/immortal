"""Pure-PyTorch batched implementation of Mikiri Format v1 (`mikiri_v1`, Miai-4p-2613).

Implements the exact forward semantics specified in `/root/mikiri/spec/format_v1.md`:
  - Zero external dependencies beyond PyTorch & stdlib (reads `.safetensors` directly).
  - Supports both CPU (FP32 reference parity) and CUDA (batched GPU inference).
  - Vectorized `TorchRingHistory` supporting O(1) `reset_slots` and sparse `advance_subset`.
  - Optional `MiaiOutcomeDecoder` for value distribution, tile danger, temperature, and
    action-outcome probabilities (disabled by default during fast policy evaluation).
"""
from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

MIKIRI_ALPHA: float = 0.003
MIKIRI_MASKED_LOGIT: float = -1.0e30


@dataclass
class MiaiActorSpec:
    layers: int
    width: int
    temporal_heads: int
    temporal_kv_heads: int
    temporal_head_dim: int
    spatial_heads: int
    spatial_head_dim: int
    ffn_width: int
    window: int
    keys: int
    tile_keys: int
    slots: int
    cell_vocab: int
    tile_families: int
    global_actions: int
    actions: int
    rms_eps: float
    rope_base: float


@dataclass
class MiaiOutcomeSpec:
    width: int
    ffn_width: int
    ffn_kind: str
    qk_norm: bool
    ending_classes: int
    opponents: int
    tile_danger_classes: int
    value_bins: int
    value_support: Tuple[float, float]
    temperature_outputs: int
    temperature_unit: float


@dataclass
class MiaiForwardOutput:
    logits: torch.Tensor                                  # [M, T, A] float32 (illegal = -1e30)
    probs: torch.Tensor                                   # [M, T, A] float32
    value_probs: Optional[torch.Tensor] = None            # [M, T, value_bins] float32
    temperature: Optional[torch.Tensor] = None            # [M, T] float32
    tile_danger: Optional[torch.Tensor] = None            # [M, T, phys, opp, danger_cls] float32
    action_outcome_probs: Optional[torch.Tensor] = None   # [M, T, A, ending_classes] float32


def load_mikiri_safetensors(path: str | Path) -> Tuple[dict, Dict[str, torch.Tensor]]:
    """Read a `mikiri_v1` safetensors package using only Python stdlib + PyTorch."""
    path = Path(path)
    raw = bytearray(path.read_bytes())
    hdr_len = struct.unpack_from("<Q", raw, 0)[0]
    hdr_bytes = raw[8 : 8 + hdr_len]
    header = json.loads(hdr_bytes.decode("utf-8"))
    meta = header.pop("__metadata__", {})
    if "mikiri" not in meta:
        raise ValueError(f"{path}: missing __metadata__.mikiri manifest")
    manifest = json.loads(meta["mikiri"])
    if manifest.get("schema") != "mikiri_v1":
        raise ValueError(f"{path}: unsupported schema {manifest.get('schema')!r}")

    data_base = 8 + hdr_len
    mv = memoryview(raw)
    tensors: Dict[str, torch.Tensor] = {}
    dtype_map = {
        "BF16": torch.bfloat16,
        "F32": torch.float32,
        "F16": torch.float16,
    }
    for name, info in header.items():
        dt = dtype_map[info["dtype"]]
        shape = tuple(int(d) for d in info["shape"])
        b0, b1 = info["data_offsets"]
        buf = mv[data_base + b0 : data_base + b1]
        tensors[name] = torch.frombuffer(buf, dtype=dt).clone().reshape(shape)
    return manifest, tensors


def _rms_norm_weightless(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)


def _rms_norm_gain(x: torch.Tensor, gain: torch.Tensor, eps: float) -> torch.Tensor:
    return _rms_norm_weightless(x, eps) * gain.float()


def _rotate_half_split(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


class TorchRingHistory:
    """Batched per-viewer sliding KV ring cache on CPU or GPU.

    Logical layout: [B, L, K, H_kv, W - 1, d] stored in `ring_dtype` (BF16 or FP32).
    """

    def __init__(
        self,
        batch_size: int,
        spec: MiaiActorSpec,
        ring_dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        self.batch_size = int(batch_size)
        self.spec = spec
        self.ring_dtype = ring_dtype
        self.device = device
        self.cap = spec.window - 1
        shape = (
            self.batch_size,
            spec.layers,
            spec.keys,
            spec.temporal_kv_heads,
            self.cap,
            spec.temporal_head_dim,
        )
        self.k_buf = torch.zeros(shape, dtype=ring_dtype, device=device)
        self.v_buf = torch.zeros(shape, dtype=ring_dtype, device=device)
        self.pos = torch.zeros((self.batch_size,), dtype=torch.int64, device=device)
        self._slot_range = torch.arange(self.cap, dtype=torch.int64, device=device)

    def reset_all(self) -> None:
        self.pos.zero_()

    def reset_slots(self, slot_ids: torch.Tensor) -> None:
        if slot_ids.numel() > 0:
            self.pos[slot_ids.long()] = 0

    def valid_length(self, slot_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        p = self.pos if slot_ids is None else self.pos[slot_ids.long()]
        return p.clamp(max=self.cap)


class MiaiTorchActor(nn.Module):
    """Exact PyTorch implementation of Mikiri v1 Actor (+ optional Outcome Decoder)."""

    def __init__(
        self,
        manifest: dict,
        tensors: Dict[str, torch.Tensor],
        load_outcome: bool = False,
        compute_dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        self.manifest = manifest
        a = manifest["actor"]
        self.spec = MiaiActorSpec(
            layers=int(a["layers"]),
            width=int(a["width"]),
            temporal_heads=int(a["temporal_heads"]),
            temporal_kv_heads=int(a["temporal_kv_heads"]),
            temporal_head_dim=int(a["temporal_head_dim"]),
            spatial_heads=int(a["spatial_heads"]),
            spatial_head_dim=int(a["spatial_head_dim"]),
            ffn_width=int(a["ffn_width"]),
            window=int(a["window"]),
            keys=int(a["keys"]),
            tile_keys=int(a["tile_keys"]),
            slots=int(a["slots"]),
            cell_vocab=int(a["cell_vocab"]),
            tile_families=int(a["tile_families"]),
            global_actions=int(a["global_actions"]),
            actions=int(a["actions"]),
            rms_eps=float(a["rms_eps"]),
            rope_base=float(a["rope_base"]),
        )
        r = manifest["riichi"]
        self.players = int(r["players"])
        self.physical_tiles = int(r["physical_tiles"])
        self.red_tile_rows = tuple(int(x) for x in r["red_tile_rows"])
        self.ring_dtype = torch.bfloat16 if manifest.get("matrix_dtype", "bf16") == "bf16" else torch.float32
        self.compute_dtype = compute_dtype

        # Pad cell embedding with one extra zero row at index `cell_vocab` for ABSENT (-1) ids
        D = self.spec.width
        cell_w = tensors["actor.embed.cell"].float()
        cell_padded = torch.cat([cell_w, torch.zeros((1, D), dtype=torch.float32)], dim=0)
        self.register_buffer("actor_embed_cell", cell_padded)
        self.register_buffer("actor_embed_key", tensors["actor.embed.key"].float())

        # Precompute alpha half-split rotation cos/sin (FP32) and temporal RoPE inv_freq (FP32)
        half_d = D // 2
        entry_inv = 1.0 / (self.spec.rope_base ** (torch.arange(half_d, dtype=torch.float64) / float(half_d)))
        log_alpha = math.log(MIKIRI_ALPHA)
        entry_angles = (log_alpha * entry_inv).float()
        self.register_buffer("actor_alpha_cos", torch.cos(entry_angles))
        self.register_buffer("actor_alpha_sin", torch.sin(entry_angles))

        t_half = self.spec.temporal_head_dim // 2
        t_inv = (1.0 / (self.spec.rope_base ** (torch.arange(t_half, dtype=torch.float64) / float(t_half)))).float()
        self.register_buffer("temporal_inv_freq", t_inv)

        def _mat(name: str) -> torch.Tensor:
            return tensors[name].to(dtype=compute_dtype)

        # Register 6 symmetric blocks
        for i in range(self.spec.layers):
            p = f"actor.blocks.{i}"
            self.register_buffer(f"b{i}_pre_s_qkv", _mat(f"{p}.pre_spatial.qkv.weight"))
            self.register_buffer(f"b{i}_pre_s_out", _mat(f"{p}.pre_spatial.output.weight"))
            self.register_buffer(f"b{i}_pre_s_qn", tensors[f"{p}.pre_spatial.q_norm"].float())
            self.register_buffer(f"b{i}_pre_s_kn", tensors[f"{p}.pre_spatial.k_norm"].float())
            self.register_buffer(f"b{i}_pre_f_up", _mat(f"{p}.pre_ffn.up.weight"))
            self.register_buffer(f"b{i}_pre_f_dn", _mat(f"{p}.pre_ffn.down.weight"))

            self.register_buffer(f"b{i}_tmp_qkv", _mat(f"{p}.temporal.qkv.weight"))
            self.register_buffer(f"b{i}_tmp_out", _mat(f"{p}.temporal.output.weight"))
            self.register_buffer(f"b{i}_tmp_qn", tensors[f"{p}.temporal.q_norm"].float())
            self.register_buffer(f"b{i}_tmp_kn", tensors[f"{p}.temporal.k_norm"].float())
            self.register_buffer(f"b{i}_mid_f_up", _mat(f"{p}.mid_ffn.up.weight"))
            self.register_buffer(f"b{i}_mid_f_dn", _mat(f"{p}.mid_ffn.down.weight"))

            self.register_buffer(f"b{i}_pst_s_qkv", _mat(f"{p}.post_spatial.qkv.weight"))
            self.register_buffer(f"b{i}_pst_s_out", _mat(f"{p}.post_spatial.output.weight"))
            self.register_buffer(f"b{i}_pst_s_qn", tensors[f"{p}.post_spatial.q_norm"].float())
            self.register_buffer(f"b{i}_pst_s_kn", tensors[f"{p}.post_spatial.k_norm"].float())
            self.register_buffer(f"b{i}_pst_f_up", _mat(f"{p}.post_ffn.up.weight"))
            self.register_buffer(f"b{i}_pst_f_dn", _mat(f"{p}.post_ffn.down.weight"))

        self.register_buffer("actor_output_norm", tensors["actor.output_norm"].float())
        self.register_buffer("actor_readout_tile_w", _mat("actor.readout.tile.weight"))
        self.register_buffer("actor_readout_tile_b", tensors["actor.readout.tile.bias"].float())
        self.register_buffer("actor_readout_global_w", _mat("actor.readout.global.weight"))
        self.register_buffer("actor_readout_global_b", tensors["actor.readout.global.bias"].float())

        # Optional Outcome Decoder
        self.outcome_spec: Optional[MiaiOutcomeSpec] = None
        if load_outcome and manifest.get("outcome") is not None:
            o = manifest["outcome"]
            self.outcome_spec = MiaiOutcomeSpec(
                width=int(o["width"]),
                ffn_width=int(o["ffn_width"]),
                ffn_kind=str(o["ffn_kind"]),
                qk_norm=bool(o["qk_norm"]),
                ending_classes=int(o["ending_classes"]),
                opponents=int(o["opponents"]),
                tile_danger_classes=int(o["tile_danger_classes"]),
                value_bins=int(o["value_bins"]),
                value_support=(float(o["value_support"][0]), float(o["value_support"][1])),
                temperature_outputs=int(o["temperature_outputs"]),
                temperature_unit=float(o["temperature_unit"]),
            )
            Do = self.outcome_spec.width
            ocw = tensors["outcome.embed.cell"].float()
            self.register_buffer("out_embed_cell", torch.cat([ocw, torch.zeros((1, Do), dtype=torch.float32)], dim=0))
            self.register_buffer("out_embed_key", tensors["outcome.embed.key"].float())
            half_do = Do // 2
            o_inv = 1.0 / (self.spec.rope_base ** (torch.arange(half_do, dtype=torch.float64) / float(half_do)))
            o_ang = (log_alpha * o_inv).float()
            self.register_buffer("out_alpha_cos", torch.cos(o_ang))
            self.register_buffer("out_alpha_sin", torch.sin(o_ang))

            for i in range(self.spec.layers):
                p = f"outcome.blocks.{i}"
                self.register_buffer(f"o{i}_tmp_q", _mat(f"{p}.temporal.query.weight"))
                self.register_buffer(f"o{i}_tmp_out", _mat(f"{p}.temporal.output.weight"))
                self.register_buffer(f"o{i}_spa_q", _mat(f"{p}.spatial.query.weight"))
                self.register_buffer(f"o{i}_spa_out", _mat(f"{p}.spatial.output.weight"))
                if self.outcome_spec.qk_norm:
                    self.register_buffer(f"o{i}_tmp_qn", tensors[f"{p}.temporal.q_norm"].float())
                    self.register_buffer(f"o{i}_spa_qn", tensors[f"{p}.spatial.q_norm"].float())
                if self.outcome_spec.ffn_kind == "swiglu":
                    self.register_buffer(f"o{i}_ffn_gv_w", _mat(f"{p}.ffn.gate_value.weight"))
                    self.register_buffer(f"o{i}_ffn_out_w", _mat(f"{p}.ffn.output.weight"))
                    if f"{p}.ffn.gate_value.bias" in tensors:
                        self.register_buffer(f"o{i}_ffn_gv_b", tensors[f"{p}.ffn.gate_value.bias"].float())
                    if f"{p}.ffn.output.bias" in tensors:
                        self.register_buffer(f"o{i}_ffn_out_b", tensors[f"{p}.ffn.output.bias"].float())
                else:
                    self.register_buffer(f"o{i}_ffn_up", _mat(f"{p}.ffn.up.weight"))
                    self.register_buffer(f"o{i}_ffn_dn", _mat(f"{p}.ffn.down.weight"))

            self.register_buffer("out_output_norm", tensors["outcome.output_norm"].float())
            self.register_buffer("out_readout_tile_w", _mat("outcome.readout.tile.weight"))
            self.register_buffer("out_readout_tile_b", tensors["outcome.readout.tile.bias"].float())
            self.register_buffer("out_readout_global_w", _mat("outcome.readout.global.weight"))
            self.register_buffer("out_readout_global_b", tensors["outcome.readout.global.bias"].float())
            self.register_buffer("out_tile_danger_w", _mat("outcome.tile_danger.weight"))
            self.register_buffer("out_tile_danger_b", tensors["outcome.tile_danger.bias"].float())
            self.register_buffer("out_value_w", _mat("outcome.value.weight"))
            self.register_buffer("out_value_b", tensors["outcome.value.bias"].float())
            self.register_buffer("out_temp_w", _mat("outcome.temperature.weight"))
            self.register_buffer("out_temp_b", tensors["outcome.temperature.bias"].float())

    @classmethod
    def from_safetensors(
        cls,
        path: str | Path,
        device: str | torch.device = "cpu",
        load_outcome: bool = False,
        compute_dtype: torch.dtype = torch.float32,
    ) -> "MiaiTorchActor":
        manifest, tensors = load_mikiri_safetensors(path)
        model = cls(manifest, tensors, load_outcome=load_outcome, compute_dtype=compute_dtype)
        return model.to(device).eval()

    def new_ring_history(self, batch_size: int) -> TorchRingHistory:
        return TorchRingHistory(
            batch_size=batch_size,
            spec=self.spec,
            ring_dtype=self.ring_dtype,
            device=self.actor_embed_key.device,
        )

    def _lin(self, x: torch.Tensor, w: torch.Tensor, b: Optional[torch.Tensor] = None) -> torch.Tensor:
        out = F.linear(x.to(self.compute_dtype), w).float()
        if b is not None:
            out = out + b
        return out

    def _embed(
        self,
        cells: torch.Tensor,
        cell_tbl: torch.Tensor,
        key_tbl: torch.Tensor,
        alpha_cos: torch.Tensor,
        alpha_sin: torch.Tensor,
    ) -> torch.Tensor:
        ids = cells.long()
        pad_id = self.spec.cell_vocab
        safe_ids = torch.where(ids >= 0, ids, torch.full_like(ids, pad_id))
        x = F.embedding(safe_ids, cell_tbl).sum(dim=-2) + key_tbl.unsqueeze(0)
        return _rotate_half_split(x, alpha_cos, alpha_sin)

    def _spatial_mha(
        self,
        x: torch.Tensor,
        qkv_w: torch.Tensor,
        out_w: torch.Tensor,
        qn: torch.Tensor,
        kn: torch.Tensor,
        return_kv: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        M, K, _ = x.shape
        H = self.spec.spatial_heads
        hd = self.spec.spatial_head_dim
        sd = H * hd
        eps = self.spec.rms_eps

        xn = _rms_norm_weightless(x, eps)
        qkv = self._lin(xn, qkv_w)
        q, k, v = qkv.split(sd, dim=-1)
        q = _rms_norm_gain(q.view(M, K, H, hd), qn, eps).transpose(1, 2)
        k = _rms_norm_gain(k.view(M, K, H, hd), kn, eps).transpose(1, 2)
        v = v.view(M, K, H, hd).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) * (1.0 / math.sqrt(float(hd)))
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).contiguous().view(M, K, sd)
        x_new = x + self._lin(out, out_w)
        if return_kv:
            return x_new, k, v
        return x_new, None, None

    def _relu2_ffn(self, x: torch.Tensor, up_w: torch.Tensor, dn_w: torch.Tensor) -> torch.Tensor:
        xn = _rms_norm_weightless(x, self.spec.rms_eps)
        h = F.relu(self._lin(xn, up_w))
        h = h * h
        return x + self._lin(h, dn_w)

    def _temporal_gqa_step(
        self,
        q: torch.Tensor,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        ring: TorchRingHistory,
        layer: int,
        slot_ids: Optional[torch.Tensor],
        valid_len: torch.Tensor,
        max_vlen: Optional[int] = None,
    ) -> torch.Tensor:
        M, K, H_q, d = q.shape
        H_kv = self.spec.temporal_kv_heads
        g = H_q // H_kv
        L = int(valid_len.max().item()) if max_vlen is None else int(max_vlen)
        if L == 0:
            return v_new.unsqueeze(-2).expand(M, K, H_kv, g, d).reshape(M, K, H_q * d)

        if slot_ids is None:
            k_past = ring.k_buf[:, layer, :, :, :L, :].float()
            v_past = ring.v_buf[:, layer, :, :, :L, :].float()
        else:
            s_l = slot_ids.long()
            k_past = ring.k_buf[s_l, layer, :, :, :L, :].float()
            v_past = ring.v_buf[s_l, layer, :, :, :L, :].float()

        k_all = torch.cat([k_past, k_new.unsqueeze(-2)], dim=-2)
        v_all = torch.cat([v_past, v_new.unsqueeze(-2)], dim=-2)

        qg = q.view(M, K, H_kv, g, d)
        scores = torch.matmul(qg, k_all.transpose(-1, -2)) * (1.0 / math.sqrt(float(d)))

        past_valid = ring._slot_range[:L].unsqueeze(0) < valid_len.unsqueeze(1)
        full_valid = torch.cat([past_valid, torch.ones((M, 1), dtype=torch.bool, device=q.device)], dim=1)
        scores = scores.masked_fill(~full_valid.view(M, 1, 1, 1, L + 1), -1.0e30)

        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_all)
        return out.view(M, K, H_q * d)

    @torch.inference_mode()
    def advance_frame(
        self,
        ring: TorchRingHistory,
        cells: torch.Tensor,
        legal_masks: torch.Tensor,
        slot_ids: Optional[torch.Tensor] = None,
        write_ring: bool = True,
        with_outcome: bool = False,
    ) -> MiaiForwardOutput:
        """Advance M active streams by 1 frame (T=1 fast batched path)."""
        M, K, _ = cells.shape
        eps = self.spec.rms_eps
        H_q = self.spec.temporal_heads
        H_kv = self.spec.temporal_kv_heads
        d_t = self.spec.temporal_head_dim
        tq_dim = H_q * d_t
        tkv_dim = H_kv * d_t

        pos = ring.pos if slot_ids is None else ring.pos[slot_ids.long()]
        valid_len = pos.clamp(max=ring.cap)
        max_vlen = int(valid_len.max().item()) if M > 0 else 0

        angles = pos.float().unsqueeze(-1) * self.temporal_inv_freq.unsqueeze(0)
        rope_cos = torch.cos(angles).view(M, 1, 1, -1)
        rope_sin = torch.sin(angles).view(M, 1, 1, -1)

        x = self._embed(cells, self.actor_embed_cell, self.actor_embed_key, self.actor_alpha_cos, self.actor_alpha_sin)

        want_out = bool(with_outcome and (self.outcome_spec is not None))
        tap_t_k = [] if want_out else None
        tap_t_v = [] if want_out else None
        tap_s_k = [] if want_out else None
        tap_s_v = [] if want_out else None
        new_k_layers = [] if write_ring else None
        new_v_layers = [] if write_ring else None

        for i in range(self.spec.layers):
            x, _, _ = self._spatial_mha(
                x,
                getattr(self, f"b{i}_pre_s_qkv"),
                getattr(self, f"b{i}_pre_s_out"),
                getattr(self, f"b{i}_pre_s_qn"),
                getattr(self, f"b{i}_pre_s_kn"),
            )
            x = self._relu2_ffn(x, getattr(self, f"b{i}_pre_f_up"), getattr(self, f"b{i}_pre_f_dn"))

            xn = _rms_norm_weightless(x, eps)
            qkv = self._lin(xn, getattr(self, f"b{i}_tmp_qkv"))
            q_raw, k_raw, v_raw = qkv.split((tq_dim, tkv_dim, tkv_dim), dim=-1)
            q = _rms_norm_gain(q_raw.view(M, K, H_q, d_t), getattr(self, f"b{i}_tmp_qn"), eps)
            k = _rms_norm_gain(k_raw.view(M, K, H_kv, d_t), getattr(self, f"b{i}_tmp_kn"), eps)
            v = v_raw.view(M, K, H_kv, d_t)

            q = _rotate_half_split(q, rope_cos, rope_sin)
            k = _rotate_half_split(k, rope_cos, rope_sin)

            if ring.ring_dtype == torch.bfloat16:
                k_ring = k.to(torch.bfloat16)
                v_ring = v.to(torch.bfloat16)
                k_f = k_ring.float()
                v_f = v_ring.float()
            else:
                k_ring = k
                v_ring = v
                k_f = k
                v_f = v

            t_out = self._temporal_gqa_step(q, k_f, v_f, ring, i, slot_ids, valid_len, max_vlen=max_vlen)
            x = x + self._lin(t_out, getattr(self, f"b{i}_tmp_out"))
            x = self._relu2_ffn(x, getattr(self, f"b{i}_mid_f_up"), getattr(self, f"b{i}_mid_f_dn"))

            if write_ring:
                new_k_layers.append(k_ring)
                new_v_layers.append(v_ring)
            if want_out:
                tap_t_k.append(k_f)
                tap_t_v.append(v_f)

            x, sk, sv = self._spatial_mha(
                x,
                getattr(self, f"b{i}_pst_s_qkv"),
                getattr(self, f"b{i}_pst_s_out"),
                getattr(self, f"b{i}_pst_s_qn"),
                getattr(self, f"b{i}_pst_s_kn"),
                return_kv=want_out,
            )
            if want_out:
                tap_s_k.append(sk)
                tap_s_v.append(sv)
            x = self._relu2_ffn(x, getattr(self, f"b{i}_pst_f_up"), getattr(self, f"b{i}_pst_f_dn"))

        y = _rms_norm_gain(x, self.actor_output_norm, eps)
        tk = self.spec.tile_keys
        tile_logits = self._lin(y[:, :tk, :], self.actor_readout_tile_w, self.actor_readout_tile_b).reshape(M, -1)
        glob_logits = self._lin(y[:, K - 1, :], self.actor_readout_global_w, self.actor_readout_global_b)
        logits = torch.cat([tile_logits, glob_logits], dim=-1)
        leg_b = legal_masks.bool()
        masked_logits = torch.where(leg_b, logits, torch.full_like(logits, MIKIRI_MASKED_LOGIT))
        probs = F.softmax(masked_logits, dim=-1)

        val_probs = temp_out = td_probs = act_out_probs = None
        if want_out:
            val_probs, temp_out, td_probs, act_out_probs = self._run_outcome_frame(
                cells, leg_b, ring, slot_ids, valid_len, rope_cos, rope_sin,
                tap_t_k, tap_t_v, tap_s_k, tap_s_v,
            )

        if write_ring:
            write_idx = pos % ring.cap
            if slot_ids is None:
                b_idx = torch.arange(M, dtype=torch.int64, device=x.device)
            else:
                b_idx = slot_ids.long()
            for i in range(self.spec.layers):
                ring.k_buf[b_idx, i, :, :, write_idx, :] = new_k_layers[i]
                ring.v_buf[b_idx, i, :, :, write_idx, :] = new_v_layers[i]
            ring.pos[b_idx] = pos + 1

        return MiaiForwardOutput(
            logits=masked_logits.unsqueeze(1),
            probs=probs.unsqueeze(1),
            value_probs=None if val_probs is None else val_probs.unsqueeze(1),
            temperature=None if temp_out is None else temp_out.unsqueeze(1),
            tile_danger=None if td_probs is None else td_probs.unsqueeze(1),
            action_outcome_probs=None if act_out_probs is None else act_out_probs.unsqueeze(1),
        )

    def _run_outcome_frame(
        self,
        cells: torch.Tensor,
        leg_b: torch.Tensor,
        ring: TorchRingHistory,
        slot_ids: Optional[torch.Tensor],
        valid_len: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        tap_t_k: list,
        tap_t_v: list,
        tap_s_k: list,
        tap_s_v: list,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        os = self.outcome_spec
        assert os is not None
        M, K, _ = cells.shape
        eps = self.spec.rms_eps
        H_q = self.spec.temporal_heads
        d_t = self.spec.temporal_head_dim
        H_s = self.spec.spatial_heads
        d_s = self.spec.spatial_head_dim
        s_scale = 1.0 / math.sqrt(float(d_s))

        ox = self._embed(cells, self.out_embed_cell, self.out_embed_key, self.out_alpha_cos, self.out_alpha_sin)
        for i in range(self.spec.layers):
            oxn = _rms_norm_weightless(ox, eps)
            oq = self._lin(oxn, getattr(self, f"o{i}_tmp_q")).view(M, K, H_q, d_t)
            if os.qk_norm:
                oq = _rms_norm_gain(oq, getattr(self, f"o{i}_tmp_qn"), eps)
            oq = _rotate_half_split(oq, rope_cos, rope_sin)
            t_out = self._temporal_gqa_step(oq, tap_t_k[i], tap_t_v[i], ring, i, slot_ids, valid_len)
            ox = ox + self._lin(t_out, getattr(self, f"o{i}_tmp_out"))

            oxn = _rms_norm_weightless(ox, eps)
            sq = self._lin(oxn, getattr(self, f"o{i}_spa_q")).view(M, K, H_s, d_s)
            if os.qk_norm:
                sq = _rms_norm_gain(sq, getattr(self, f"o{i}_spa_qn"), eps)
            sq = sq.transpose(1, 2)
            scores = torch.matmul(sq, tap_s_k[i].transpose(-1, -2)) * s_scale
            attn = F.softmax(scores, dim=-1)
            sout = torch.matmul(attn, tap_s_v[i]).transpose(1, 2).contiguous().view(M, K, H_s * d_s)
            ox = ox + self._lin(sout, getattr(self, f"o{i}_spa_out"))

            oxn = _rms_norm_weightless(ox, eps)
            if os.ffn_kind == "swiglu":
                gvb = getattr(self, f"o{i}_ffn_gv_b", None)
                ob = getattr(self, f"o{i}_ffn_out_b", None)
                gv = self._lin(oxn, getattr(self, f"o{i}_ffn_gv_w"), gvb)
                g_part, v_part = gv.chunk(2, dim=-1)
                ox = ox + self._lin(F.silu(g_part) * v_part, getattr(self, f"o{i}_ffn_out_w"), ob)
            else:
                h = F.relu(self._lin(oxn, getattr(self, f"o{i}_ffn_up")))
                ox = ox + self._lin(h * h, getattr(self, f"o{i}_ffn_dn"))

        oy = _rms_norm_gain(ox, self.out_output_norm, eps)
        state = oy[:, K - 1, :]
        val_probs = F.softmax(self._lin(state, self.out_value_w, self.out_value_b), dim=-1)
        temp_raw = self._lin(state, self.out_temp_w, self.out_temp_b).squeeze(-1)
        temp_out = os.temperature_unit * torch.exp(temp_raw)

        tk = self.spec.tile_keys
        ce = os.ending_classes
        tile_e = self._lin(oy[:, :tk, :], self.out_readout_tile_w, self.out_readout_tile_b).view(M, tk * self.spec.tile_families, ce)
        glob_e = self._lin(state, self.out_readout_global_w, self.out_readout_global_b).view(M, self.spec.global_actions, ce)
        all_e = torch.cat([tile_e, glob_e], dim=1)
        act_out_probs = torch.where(leg_b.unsqueeze(-1), F.softmax(all_e, dim=-1), torch.zeros_like(all_e))

        opp = os.opponents
        dc = os.tile_danger_classes
        td_raw = self._lin(oy[:, :tk, :], self.out_tile_danger_w, self.out_tile_danger_b).view(M, tk, 2, opp, dc)
        td_ord = F.softmax(td_raw[:, :, 0, :, :], dim=-1)
        red_idx = torch.tensor(self.red_tile_rows, dtype=torch.int64, device=oy.device)
        td_red = F.softmax(td_raw[:, red_idx, 1, :, :], dim=-1)
        td_probs = torch.cat([td_ord, td_red], dim=1)
        return val_probs, temp_out, td_probs, act_out_probs

    @torch.inference_mode()
    def advance(
        self,
        ring: TorchRingHistory,
        cells: torch.Tensor,
        legal_masks: torch.Tensor,
        slot_ids: Optional[torch.Tensor] = None,
        write_ring: bool = True,
        with_outcome: bool = False,
    ) -> MiaiForwardOutput:
        """Advance M active streams by T consecutive frames."""
        if cells.ndim == 3:
            return self.advance_frame(ring, cells, legal_masks, slot_ids=slot_ids, write_ring=write_ring, with_outcome=with_outcome)
        T = int(cells.shape[1])
        if T == 1:
            return self.advance_frame(ring, cells[:, 0], legal_masks[:, 0], slot_ids=slot_ids, write_ring=write_ring, with_outcome=with_outcome)
        outs = [
            self.advance_frame(ring, cells[:, t], legal_masks[:, t], slot_ids=slot_ids, write_ring=write_ring, with_outcome=with_outcome)
            for t in range(T)
        ]
        return MiaiForwardOutput(
            logits=torch.cat([o.logits for o in outs], dim=1),
            probs=torch.cat([o.probs for o in outs], dim=1),
            value_probs=None if outs[0].value_probs is None else torch.cat([o.value_probs for o in outs], dim=1),
            temperature=None if outs[0].temperature is None else torch.cat([o.temperature for o in outs], dim=1),
            tile_danger=None if outs[0].tile_danger is None else torch.cat([o.tile_danger for o in outs], dim=1),
            action_outcome_probs=None if outs[0].action_outcome_probs is None else torch.cat([o.action_outcome_probs for o in outs], dim=1),
        )

