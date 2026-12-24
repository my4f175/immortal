"""Streaming GPU Game Result Predictor (GRP) for per-round Delta-GRP RL rewards.

Loads Mortal-compatible 2-layer GRU GRP checkpoints (e.g. grp_tenhou_2312k.pth,
trained on 2.31M Tenhou Phoenix games, 58.6k params, MartMax=0.00135) and executes
single-step incremental GRU updates across B parallel GPU ImmortalEnv tables with
exact telescoping round rewards:

    sum_{rounds in game} delta_grp[seat] == final_pt[seat] - init_grp[seat]
"""
from __future__ import annotations

from itertools import permutations
from pathlib import Path
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

GRP_INPUT_SIZE = 7  # [grand_kyoku, honba, kyotaku, s0/1e4, s1/1e4, s2/1e4, s3/1e4]
TENHOU_7DAN_PT = (90.0, 45.0, 0.0, -135.0)


class GRPNet(nn.Module):
    """Exact Mortal-compatible 2-layer GRU predicting all 24 joint rank permutations."""

    def __init__(
        self,
        hidden_size: int = 64,
        num_layers: int = 2,
        rank_pts: Sequence[float] = TENHOU_7DAN_PT,
        pt_scale: float = 1.0,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn = nn.GRU(
            input_size=GRP_INPUT_SIZE,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
        )
        fc_in = hidden_size * num_layers
        self.fc = nn.Sequential(
            nn.Linear(fc_in, fc_in),
            nn.ReLU(inplace=True),
            nn.Linear(fc_in, 24),
        )
        self.to(dtype=dtype)

        perms = torch.tensor(list(permutations(range(4))), dtype=torch.int64)  # (24, 4)
        self.register_buffer("perms", perms)
        self.register_buffer("perms_t", perms.transpose(0, 1).contiguous())

        rpts = torch.tensor(list(rank_pts), dtype=dtype) / float(pt_scale)  # (4,)
        perm_pt = rpts[perms]  # (24, 4): perm_pt[k, p] = payoff of player p in perm k
        self.register_buffer("rank_pts", rpts)
        self.register_buffer("perm_pt", perm_pt)

    @classmethod
    def from_checkpoint(
        cls,
        ckpt_path: str | Path,
        device: str | torch.device = "cuda",
        dtype: torch.dtype = torch.float32,
        rank_pts: Sequence[float] = TENHOU_7DAN_PT,
        pt_scale: float = 1.0,
    ) -> "GRPNet":
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        sd = raw["model"] if isinstance(raw, dict) and "model" in raw else raw
        hidden_size = sd["rnn.weight_hh_l0"].shape[1]
        num_layers = sum(1 for k in sd if k.startswith("rnn.weight_hh_l"))
        net = cls(
            hidden_size=hidden_size,
            num_layers=num_layers,
            rank_pts=rank_pts,
            pt_scale=pt_scale,
            dtype=dtype,
        )
        # Cast model weights to target dtype while preserving integer permutation buffers.
        # Never overwrite payoff buffers (rank_pts, perm_pt) derived from caller's rank_pts/pt_scale.
        cast_sd = {}
        for k, v in sd.items():
            if k in ("rank_pts", "perm_pt"):
                continue
            if v.is_floating_point():
                cast_sd[k] = v.to(dtype=dtype)
            else:
                cast_sd[k] = v
        net.load_state_dict(cast_sd, strict=False)
        net.to(device=device)
        net.eval()
        return net

    def forward_sequence(
        self, x: torch.Tensor, h0: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Run GRU on [B, T, 7] and return logits [B, 24] from the final state + h_n."""
        x = x.to(dtype=self.rank_pts.dtype)
        _, h_n = self.rnn(x, h0)  # h_n: [L, B, H]
        feat = h_n.transpose(0, 1).reshape(x.shape[0], -1)
        logits = self.fc(feat)
        return logits, h_n

    def step(
        self, x_step: torch.Tensor, h_prev: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single incremental round step for M envs.

        Args:
            x_step: [M, 7] float tensor of current round start features.
            h_prev: [L, M, H] GRU hidden state.

        Returns:
            exp_pt: [M, 4] expected Pt per player.
            h_next: [L, M, H] updated GRU hidden state.
            logits: [M, 24] raw permutation logits.
        """
        x_step = x_step.to(dtype=self.rank_pts.dtype).unsqueeze(1)  # [M, 1, 7]
        _, h_next = self.rnn(x_step, h_prev)
        feat = h_next.transpose(0, 1).reshape(x_step.shape[0], -1)
        logits = self.fc(feat)
        probs = F.softmax(logits, dim=-1)
        exp_pt = probs @ self.perm_pt  # [M, 4]
        return exp_pt, h_next, logits

    def logits_to_exp_pt(self, logits: torch.Tensor) -> torch.Tensor:
        return F.softmax(logits, dim=-1) @ self.perm_pt

    def logits_to_rank_probs(self, logits: torch.Tensor) -> torch.Tensor:
        """Convert [B, 24] permutation logits to [B, 4, 4] marginal rank probabilities."""
        probs = F.softmax(logits, dim=-1)
        B = probs.shape[0]
        mat = torch.zeros((B, 4, 4), dtype=probs.dtype, device=probs.device)
        for p in range(4):
            for r in range(4):
                mat[:, p, r] = probs[:, self.perms_t[p] == r].sum(dim=-1)
        return mat


def pack_grp_features(
    kyoku: torch.Tensor,
    honba: torch.Tensor,
    kyotaku: torch.Tensor,
    scores: torch.Tensor,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Pack GPU round metadata tensors into [M, 7] GRP feature tensor."""
    M = kyoku.shape[0]
    out = torch.empty((M, GRP_INPUT_SIZE), dtype=dtype, device=kyoku.device)
    out[:, 0] = kyoku.to(dtype)
    out[:, 1] = honba.to(dtype)
    out[:, 2] = kyotaku.to(dtype)
    out[:, 3:7] = scores.to(dtype) * 1e-4
    return out


class StreamingGRP:
    """Maintains incremental GRU states for B parallel GPU ImmortalEnv tables.

    Produces exact zero-bias per-round delta-GRP rewards that telescope to true
    terminal game Pt on every hanchan.
    """

    def __init__(
        self,
        net: GRPNet,
        num_envs: int,
    ):
        self.net = net
        self.num_envs = num_envs
        self.device = net.rank_pts.device
        self.dtype = net.rank_pts.dtype

        self.h = torch.zeros(
            (net.num_layers, num_envs, net.hidden_size),
            dtype=self.dtype,
            device=self.device,
        )
        self.prev_pt = torch.zeros((num_envs, 4), dtype=self.dtype, device=self.device)
        self.prev_round_seq = torch.zeros((num_envs,), dtype=torch.int32, device=self.device)

    @torch.no_grad()
    def reset_all(
        self,
        kyoku: torch.Tensor,
        honba: torch.Tensor,
        kyotaku: torch.Tensor,
        scores: torch.Tensor,
        round_seq: torch.Tensor,
    ) -> torch.Tensor:
        """Initialize GRU state at the beginning of all B hanchans."""
        self.h.zero_()
        x0 = pack_grp_features(kyoku, honba, kyotaku, scores, dtype=self.dtype)
        exp_pt, h_next, _ = self.net.step(x0, self.h)
        self.h.copy_(h_next)
        self.prev_pt.copy_(exp_pt)
        self.prev_round_seq.copy_(round_seq.to(torch.int32))
        return exp_pt

    @torch.no_grad()
    def reset_slots(
        self,
        slot_ids: torch.Tensor,
        kyoku: torch.Tensor,
        honba: torch.Tensor,
        kyotaku: torch.Tensor,
        scores: torch.Tensor,
        round_seq: torch.Tensor,
    ) -> None:
        """Reset GRU state for a subset of slots that just started a new hanchan."""
        if slot_ids.numel() == 0:
            return
        idx = slot_ids.long()
        h0 = torch.zeros(
            (self.net.num_layers, idx.numel(), self.net.hidden_size),
            dtype=self.dtype,
            device=self.device,
        )
        x0 = pack_grp_features(
            kyoku[idx], honba[idx], kyotaku[idx], scores[idx], dtype=self.dtype
        )
        exp_pt, h_next, _ = self.net.step(x0, h0)
        self.h[:, idx, :] = h_next
        self.prev_pt[idx] = exp_pt
        self.prev_round_seq[idx] = round_seq[idx].to(torch.int32)

    @torch.no_grad()
    def on_step(
        self,
        kyoku: torch.Tensor,
        honba: torch.Tensor,
        kyotaku: torch.Tensor,
        scores: torch.Tensor,
        round_seq: torch.Tensor,
        done: torch.Tensor,
        ranks: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Compute per-round Delta-GRP reward after one ImmortalEnv.step().

        Returns:
            delta_pt: [B, 4] float32 reward (non-zero only when a round/game ended).
            round_ended: [B] bool mask indicating which tables ended a round or game.
        """
        rseq = round_seq.to(torch.int32)
        done_b = done.bool()
        round_adv = (rseq != self.prev_round_seq) & (~done_b)
        round_ended = round_adv | done_b

        delta_pt = torch.zeros((self.num_envs, 4), dtype=self.dtype, device=self.device)

        if round_adv.any():
            idx = round_adv.nonzero(as_tuple=False).squeeze(-1)
            x = pack_grp_features(
                kyoku[idx], honba[idx], kyotaku[idx], scores[idx], dtype=self.dtype
            )
            h_sub = self.h[:, idx, :].contiguous()
            new_pt, h_next, _ = self.net.step(x, h_sub)
            self.h[:, idx, :] = h_next
            delta_pt[idx] = new_pt - self.prev_pt[idx]
            self.prev_pt[idx] = new_pt
            self.prev_round_seq[idx] = rseq[idx]

        if done_b.any():
            idx = done_b.nonzero(as_tuple=False).squeeze(-1)
            final_pt = self.net.rank_pts[ranks[idx].long()]  # [K, 4]
            delta_pt[idx] = final_pt - self.prev_pt[idx]
            self.prev_pt[idx] = final_pt
            self.prev_round_seq[idx] = rseq[idx]

        return delta_pt.float(), round_ended
