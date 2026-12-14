"""Ultra-fast GPU-native Epsilon-Prism v2 Agent for ImmortalEnv (warp-parallel tokenizer + fused CUDA Rel-SDPA)."""
from __future__ import annotations

import pathlib
from typing import Optional

import torch

from immortal.cuda.runtime import load_cu_file
from immortal.env.immortal_env import ImmortalEnv, _get_sim_runtime
from immortal.models.prism.network import PrismV2Network
from immortal.models.prism.schema import FIXED_TOKENS, REL_WIDTH

CSRC_DIR = pathlib.Path(__file__).resolve().parents[2] / "cuda/csrc"
PRISM_MAX_E = 110
PRISM_MAX_A = 48
PRISM_MAX_T = 96

_TOK_MOD = None


def _get_tok_kernel():
    global _TOK_MOD
    if _TOK_MOD is None:
        _TOK_MOD = load_cu_file(
            CSRC_DIR / "prism_tokenize.cu",
            header_files=[
                CSRC_DIR / "shanten.cuh",
                CSRC_DIR / "agari.cuh",
                CSRC_DIR / "state.cuh",
                CSRC_DIR / "legal.cuh",
            ],
        )
    return _TOK_MOD.kernel("prism_tokenize_warp_kernel", "p" * 28 + "ii")


class PrismV2Agent:
    """High-throughput GPU Epsilon-Prism v2 inference agent supporting full-batch & subset-seat execution."""

    def __init__(
        self,
        ckpt_dir: str | pathlib.Path,
        max_batch: int = 2048,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        use_fused_cuda: bool = True,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_batch = max_batch
        self.use_fused_cuda = use_fused_cuda
        self.net = PrismV2Network.from_checkpoint(ckpt_dir, device=device, dtype=dtype)
        self._k_tok = _get_tok_kernel()
        _, tables, _ = _get_sim_runtime()
        self._sk, self._hk, self._sv, self._hv = tables

        B = max_batch
        S = FIXED_TOKENS + PRISM_MAX_E
        self.round_cat = torch.empty((B, 1, 21), dtype=torch.uint8, device=self.device)
        self.round_sca = torch.empty((B, 1, 1), dtype=torch.float32, device=self.device)
        self.seat_cat = torch.empty((B, 4, 21), dtype=torch.uint8, device=self.device)
        self.seat_sca = torch.empty((B, 4, 2), dtype=torch.float32, device=self.device)
        self.tile_cat = torch.empty((B, 34, 18), dtype=torch.uint8, device=self.device)
        self.event_cat = torch.empty((B, PRISM_MAX_E, 12), dtype=torch.uint8, device=self.device)
        self.event_sca = torch.empty((B, PRISM_MAX_E, 1), dtype=torch.float32, device=self.device)
        self.token_mask = torch.empty((B, S), dtype=torch.uint8, device=self.device)
        self.rel_attr = torch.empty((B, S, REL_WIDTH), dtype=torch.uint8, device=self.device)
        self.trans_cat = torch.empty((B, PRISM_MAX_T, 18), dtype=torch.uint8, device=self.device)
        self.trans_sca = torch.empty((B, PRISM_MAX_T, 6), dtype=torch.float32, device=self.device)
        self.discard_exact = torch.empty((B, PRISM_MAX_T, 8), dtype=torch.float32, device=self.device)
        self.trans_codes = torch.empty((B, PRISM_MAX_T, FIXED_TOKENS), dtype=torch.int64, device=self.device)
        self.action_valid = torch.empty((B, PRISM_MAX_A), dtype=torch.uint8, device=self.device)
        self.action_role = torch.empty((B, PRISM_MAX_A), dtype=torch.int64, device=self.device)
        self.action_t_start = torch.empty((B, PRISM_MAX_A), dtype=torch.int64, device=self.device)
        self.action_t_cnt = torch.empty((B, PRISM_MAX_A), dtype=torch.int64, device=self.device)
        self.action_base = torch.empty((B, PRISM_MAX_A), dtype=torch.int64, device=self.device)
        self.action_exact = torch.empty((B, PRISM_MAX_A, 10), dtype=torch.float32, device=self.device)
        self.action_env_id = torch.empty((B, PRISM_MAX_A), dtype=torch.int32, device=self.device)
        self.batch_maxes = torch.empty((3,), dtype=torch.int32, device=self.device)
        self._dummy_ids = torch.empty((1,), dtype=torch.int32, device=self.device)

        # Indexed by env slot [0..env.num_envs-1]
        self.pending_riichi_discard = torch.full((B,), -1, dtype=torch.int32, device=self.device)

    def reset_state(self, slot_ids: Optional[torch.Tensor] = None) -> None:
        if slot_ids is None:
            self.pending_riichi_discard.fill_(-1)
        elif slot_ids.numel() > 0:
            self.pending_riichi_discard[slot_ids.long()] = -1

    @torch.no_grad()
    def act_subset(self, env: ImmortalEnv, env_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Select optimal ImmortalEnv actions for `env_ids` (or all B envs if env_ids is None)."""
        if env_ids is None:
            M = env.num_envs
            use_ids = 0
            ids_t = self._dummy_ids
            pend_view = self.pending_riichi_discard[:M]
            done_view = env.done
        else:
            M = int(env_ids.numel())
            if M == 0:
                return torch.empty((0,), dtype=torch.int32, device=self.device)
            use_ids = 1
            ids_t = env_ids.to(device=self.device, dtype=torch.int32).contiguous()
            ids_l = ids_t.long()
            pend_view = self.pending_riichi_discard[ids_l]
            done_view = env.done[ids_l]

        assert M <= self.max_batch

        # Zero workspace slices for M rows (< 0.1 ms)
        self.batch_maxes.zero_()
        self.round_cat[:M].zero_()
        self.seat_cat[:M].zero_()
        self.tile_cat[:M].zero_()
        self.event_cat[:M].zero_()
        self.event_sca[:M].zero_()
        self.token_mask[:M].zero_()
        self.rel_attr[:M].zero_()
        self.trans_cat[:M].zero_()
        self.trans_sca[:M].zero_()
        self.discard_exact[:M].zero_()
        self.trans_codes[:M].zero_()
        self.action_valid[:M].zero_()
        self.action_role[:M].fill_(7)
        self.action_t_start[:M].zero_()
        self.action_t_cnt[:M].zero_()
        self.action_base[:M].fill_(-1)
        self.action_exact[:M].zero_()

        # 1. Warp-parallel GPU tokenizer: 1 warp (32 threads) per active table across all 128 SMs!
        self._k_tok(
            M, 32,
            env.states, env.legal_action_mask, ids_t,
            self._sk, self._hk, self._sv, self._hv,
            self.round_cat, self.round_sca,
            self.seat_cat, self.seat_sca,
            self.tile_cat,
            self.event_cat, self.event_sca,
            self.token_mask, self.rel_attr,
            self.trans_cat, self.trans_sca,
            self.discard_exact, self.trans_codes,
            self.action_valid, self.action_role,
            self.action_t_start, self.action_t_cnt,
            self.action_base, self.action_exact,
            self.action_env_id, self.batch_maxes,
            use_ids, M,
        )

        mx = self.batch_maxes.cpu().tolist()
        E = max(mx[0], 0)
        T = max(mx[1], 1)
        A = max(mx[2], 1)
        S = FIXED_TOKENS + E

        # 2. Forward PrismV2Network (with fused CUDA Relation-SDPA!)
        scores = self.net.forward_scores(
            self.round_cat[:M],
            self.round_sca[:M].to(self.dtype),
            self.seat_cat[:M],
            self.seat_sca[:M].to(self.dtype),
            self.tile_cat[:M],
            self.event_cat[:M, :E],
            self.event_sca[:M, :E].to(self.dtype),
            self.token_mask[:M, :S].bool(),
            self.rel_attr[:M, :S],
            self.trans_cat[:M, :T],
            self.trans_sca[:M, :T].to(self.dtype),
            self.discard_exact[:M, :T],
            self.trans_codes[:M, :T],
            self.action_valid[:M, :A].bool(),
            self.action_role[:M, :A],
            self.action_t_start[:M, :A],
            self.action_t_cnt[:M, :A],
            self.action_base[:M, :A],
            self.action_exact[:M, :A],
            use_fused_cuda=self.use_fused_cuda,
        )

        best_ai = scores.argmax(dim=1)
        chosen_raw = self.action_env_id[:M].gather(1, best_ai.unsqueeze(1)).squeeze(1)

        has_valid = self.action_valid[:M, 0].bool()
        is_riichi_pick = has_valid & (chosen_raw >= 100)
        out_act = torch.where(is_riichi_pick, torch.full_like(chosen_raw, 37), chosen_raw)

        use_pend = (~has_valid) & (pend_view >= 0)
        out_act = torch.where(use_pend, pend_view, out_act)

        new_pend = torch.where(is_riichi_pick, chosen_raw - 100, torch.where(use_pend, torch.full_like(pend_view, -1), pend_view))
        if env_ids is None:
            self.pending_riichi_discard[:M].copy_(new_pend)
        else:
            self.pending_riichi_discard[ids_t.long()] = new_pend

        out_act = torch.where(done_view.bool(), torch.full_like(out_act, 84), out_act)
        return out_act

    @torch.no_grad()
    def act(self, env: ImmortalEnv) -> torch.Tensor:
        return self.act_subset(env, None)
