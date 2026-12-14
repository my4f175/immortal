"""GPU-native Epsilon-Prism v2 Agent operating directly on ImmortalEnv GPU tensors (zero CPU copy!)."""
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
    return _TOK_MOD.kernel("prism_tokenize_kernel", "p" * 27 + "i")


class PrismV2Agent:
    """High-throughput GPU Epsilon-Prism v2 inference agent for ImmortalEnv."""

    def __init__(
        self,
        ckpt_dir: str | pathlib.Path,
        max_batch: int = 2048,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.max_batch = max_batch
        self.net = PrismV2Network.from_checkpoint(ckpt_dir, device=device, dtype=dtype)
        self._k_tok = _get_tok_kernel()
        _, tables, _ = _get_sim_runtime()
        self._sk, self._hk, self._sv, self._hv = tables

        # Pre-allocate reusable GPU workspace buffers (zero malloc per step!)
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

        # Cached pending Riichi discard per env (since Prism picks RIICHI_DAHAI(tile) in 1 step,
        # while ImmortalEnv does 37(RIICHI) -> tile in 2 steps!)
        self.pending_riichi_discard = torch.full((B,), -1, dtype=torch.int32, device=self.device)

    def reset_state(self, B: Optional[int] = None) -> None:
        if B is None:
            self.pending_riichi_discard.fill_(-1)
        else:
            self.pending_riichi_discard[:B].fill_(-1)

    @torch.no_grad()
    def act(self, env: ImmortalEnv) -> torch.Tensor:
        """Select greedy optimal ImmortalEnv action [B] int32 for every active table on GPU."""
        B = env.num_envs
        assert B <= self.max_batch

        # 1. Run GPU tokenizer kernel directly over env.states
        self.batch_maxes.zero_()
        self.round_cat[:B].zero_()
        self.seat_cat[:B].zero_()
        self.tile_cat[:B].zero_()
        self.event_cat[:B].zero_()
        self.event_sca[:B].zero_()
        self.token_mask[:B].zero_()
        self.rel_attr[:B].zero_()
        self.trans_cat[:B].zero_()
        self.trans_sca[:B].zero_()
        self.discard_exact[:B].zero_()
        self.trans_codes[:B].zero_()
        self.action_valid[:B].zero_()
        self.action_role[:B].fill_(7)
        self.action_t_start[:B].zero_()
        self.action_t_cnt[:B].zero_()
        self.action_base[:B].fill_(-1)
        self.action_exact[:B].zero_()
        grid = (B + 255) // 256
        self._k_tok(
            grid, 256,
            env.states, env.legal_action_mask,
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
            B,
        )

        # Read dynamic max (E, T, A) for tight slicing (1 tiny 12-byte sync)
        mx = self.batch_maxes.cpu().tolist()
        E = max(mx[0], 0)
        T = max(mx[1], 1)
        A = max(mx[2], 1)
        S = FIXED_TOKENS + E

        # 2. Forward PrismV2Network on tightly sliced GPU batch!
        scores = self.net.forward_scores(
            self.round_cat[:B],
            self.round_sca[:B].to(self.dtype),
            self.seat_cat[:B],
            self.seat_sca[:B].to(self.dtype),
            self.tile_cat[:B],
            self.event_cat[:B, :E],
            self.event_sca[:B, :E].to(self.dtype),
            self.token_mask[:B, :S].bool(),
            self.rel_attr[:B, :S],
            self.trans_cat[:B, :T],
            self.trans_sca[:B, :T].to(self.dtype),
            self.discard_exact[:B, :T],
            self.trans_codes[:B, :T],
            self.action_valid[:B, :A].bool(),
            self.action_role[:B, :A],
            self.action_t_start[:B, :A],
            self.action_t_cnt[:B, :A],
            self.action_base[:B, :A],
            self.action_exact[:B, :A],
        )  # [B, A]

        best_ai = scores.argmax(dim=1)  # [B]
        chosen_raw = self.action_env_id[:B].gather(1, best_ai.unsqueeze(1)).squeeze(1)  # [B] int32

        # Handle RIICHI_DAHAI (100 + tile_action) -> emit 37 now & cache tile_action for next step!
        has_valid = self.action_valid[:B, 0].bool()
        is_riichi_pick = has_valid & (chosen_raw >= 100)
        out_act = torch.where(is_riichi_pick, torch.full_like(chosen_raw, 37), chosen_raw)

        # For rows in PHASE_RIICHI_DISCARD (has_valid == False and pending_riichi_discard >= 0), emit cached tile!
        pend = self.pending_riichi_discard[:B]
        use_pend = (~has_valid) & (pend >= 0)
        out_act = torch.where(use_pend, pend, out_act)

        # Update pending cache
        new_pend = torch.where(is_riichi_pick, chosen_raw - 100, torch.where(use_pend, torch.full_like(pend, -1), pend))
        self.pending_riichi_discard[:B].copy_(new_pend)

        # Fallback for done rows -> 84
        out_act = torch.where(env.done.bool(), torch.full_like(out_act, 84), out_act)
        return out_act
