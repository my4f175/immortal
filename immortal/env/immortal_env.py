"""ImmortalEnv: Pure Python + PyTorch + CUDA C++ GPU-vectorized Tenhou 4P Riichi Mahjong simulator."""
from __future__ import annotations

import pathlib
from typing import Optional

import torch

from immortal.cuda.runtime import load_cu_file
from immortal.tables.generate_tables import TABLE_PATH, generate_and_verify

NUM_ACTIONS = 85
CSRC_DIR = pathlib.Path(__file__).resolve().parents[1] / "cuda/csrc"

_SIM_MOD = None
_TABLES_GPU = None
_STATE_BYTES = None


def _get_sim_runtime():
    global _SIM_MOD, _TABLES_GPU, _STATE_BYTES
    if _SIM_MOD is None:
        if not TABLE_PATH.exists():
            generate_and_verify(False)
        d = torch.load(TABLE_PATH, map_location="cpu")
        _TABLES_GPU = (
            d["suit_key"].to(torch.uint8).cuda().contiguous(),
            d["honor_key"].to(torch.uint8).cuda().contiguous(),
            d["suit_vec"].to(torch.uint8).cuda().contiguous(),
            d["honor_vec"].to(torch.uint8).cuda().contiguous(),
        )
        _SIM_MOD = load_cu_file(
            CSRC_DIR / "sim.cu",
            header_files=[
                CSRC_DIR / "shanten.cuh",
                CSRC_DIR / "agari.cuh",
                CSRC_DIR / "state.cuh",
                CSRC_DIR / "legal.cuh",
            ],
        )
        sz_t = torch.empty(1, dtype=torch.int32, device="cuda")
        _SIM_MOD.kernel("query_state_size_kernel", "p")(1, 1, sz_t)
        torch.cuda.synchronize()
        _STATE_BYTES = int(sz_t.item())
    return _SIM_MOD, _TABLES_GPU, _STATE_BYTES


class ImmortalEnv:
    """Batch-vectorized GPU Tenhou 4P Red Riichi Mahjong environment (100% PyTorch CUDA tensors)."""

    ROUND_MODES = {"single": 0, "east": 1, "half": 2}

    def __init__(self, num_envs: int, round_mode: str = "half", device: str = "cuda"):
        if round_mode not in self.ROUND_MODES:
            raise ValueError(f"Unknown round_mode={round_mode!r}, expected one of {list(self.ROUND_MODES)}")
        self.num_envs = int(num_envs)
        self.round_mode_id = self.ROUND_MODES[round_mode]
        self.round_mode = round_mode
        self.device = torch.device(device)

        mod, tables, state_bytes = _get_sim_runtime()
        self._sk, self._hk, self._sv, self._hv = tables
        self._state_bytes = state_bytes

        self._k_init = mod.kernel("init_games_kernel", "ppppppppppii")
        self._k_step = mod.kernel("step_games_kernel", "pppppppppppi")
        self._k_rand = mod.kernel("sample_random_legal_kernel", "ppppi")
        self._k_snap = mod.kernel("snapshot_table_kernel", "pippppp")
        self._k_inject = mod.kernel("inject_round_wall_kernel", "pipppppppppp" + "iiii")
        self._k_reset_sel = mod.kernel("collect_and_reset_kernel", "p" * 14 + "ii")

        # Contiguous GPU state & output tensors
        self.states = torch.empty((self.num_envs, state_bytes), dtype=torch.uint8, device=self.device)
        self.legal_action_mask = torch.empty((self.num_envs, NUM_ACTIONS), dtype=torch.uint8, device=self.device)
        self.current_player = torch.empty((self.num_envs,), dtype=torch.int8, device=self.device)
        self.done = torch.empty((self.num_envs,), dtype=torch.uint8, device=self.device)
        self.scores = torch.empty((self.num_envs, 4), dtype=torch.int32, device=self.device)
        self.ranks = torch.empty((self.num_envs, 4), dtype=torch.uint8, device=self.device)
        self._rng = torch.empty((self.num_envs,), dtype=torch.int64, device=self.device)

    def reset(self, seeds: Optional[torch.Tensor] = None, base_seed: int = 1) -> None:
        if seeds is None:
            seeds = torch.arange(base_seed, base_seed + self.num_envs, dtype=torch.int64, device=self.device)
        else:
            seeds = seeds.to(device=self.device, dtype=torch.int64).contiguous()
        self._rng.copy_(seeds ^ 0x517cc1b727220a95)
        grid = (self.num_envs + 255) // 256
        self._k_init(
            grid, 256,
            self.states, seeds,
            self._sk, self._hk, self._sv, self._hv,
            self.legal_action_mask, self.current_player, self.done, self.scores,
            self.round_mode_id, self.num_envs,
        )

    def step(self, actions: torch.Tensor, num_active: Optional[int] = None) -> None:
        n = self.num_envs if num_active is None else int(num_active)
        if n <= 0:
            return
        actions = actions.to(device=self.device, dtype=torch.int32).contiguous()
        grid = (n + 255) // 256
        self._k_step(
            grid, 256,
            self.states, actions,
            self._sk, self._hk, self._sv, self._hv,
            self.legal_action_mask, self.current_player, self.done, self.scores, self.ranks,
            n,
        )

    def sample_random_legal(self, out: Optional[torch.Tensor] = None) -> torch.Tensor:
        if out is None:
            out = torch.empty((self.num_envs,), dtype=torch.int32, device=self.device)
        grid = (self.num_envs + 255) // 256
        self._k_rand(grid, 256, self.legal_action_mask, self.done, self._rng, out, self.num_envs)
        return out

    def snapshot(self, b: int = 0) -> dict:
        w = torch.empty(136, dtype=torch.uint8, device=self.device)
        h = torch.empty((4, 34), dtype=torch.uint8, device=self.device)
        sc = torch.empty(32, dtype=torch.int32, device=self.device)
        scores = torch.empty(4, dtype=torch.int32, device=self.device)
        waits = torch.empty(4, dtype=torch.int64, device=self.device)
        self._k_snap(1, 1, self.states, int(b), w, h, sc, scores, waits)
        torch.cuda.synchronize()
        s = sc.cpu().tolist()
        return {
            "wall": w.cpu().numpy(),
            "hands": h.cpu().numpy(),
            "scores": scores.cpu().tolist(),
            "waits": waits.cpu().tolist(),
            "kyoku": s[0], "honba": s[1], "kyotaku": s[2], "dealer": s[3],
            "phase": s[4], "current_player": s[5], "turn_actor": s[6],
            "last_draw_tile": s[7], "last_draw_aka": s[8],
            "last_discard_tile": s[9], "last_discard_aka": s[10],
            "dora_cnt": s[11], "kan_cnt": s[12], "live_idx": s[13],
            "round_seq": s[14], "done": s[15], "is_rinshan": s[16], "is_chankan": s[17],
            "hand_aka": s[18:22], "riichi": s[22:26], "event_cnt": s[26],
            "pending_resp_mask": s[27], "last_discard_riichi": s[28],
            "deferred_dora": s[29], "live_left": s[30], "step_cnt": s[31],
        }

    def inject_round(self, wall136, scores, kyoku: int, honba: int, kyotaku: int, b: int = 0) -> None:
        w = torch.as_tensor(wall136, dtype=torch.uint8, device=self.device).contiguous()
        sc = torch.as_tensor(scores, dtype=torch.int32, device=self.device).contiguous()
        self._k_inject(
            1, 1,
            self.states, int(b), w, sc,
            self._sk, self._hk, self._sv, self._hv,
            self.legal_action_mask, self.current_player, self.done, self.scores,
            int(kyoku), int(honba), int(kyotaku), self.round_mode_id,
        )

    def collect_and_reset(
        self,
        slot_ids: torch.Tensor,
        new_seeds: torch.Tensor,
        do_reset: torch.Tensor,
    ) -> torch.Tensor:
        """Collect exact 29-int stats for finished slots and selectively reset them on GPU."""
        K = int(slot_ids.numel())
        out_stats = torch.empty((K, 29), dtype=torch.int32, device=self.device)
        if K == 0:
            return out_stats
        grid = (K + 127) // 128
        self._k_reset_sel(
            grid, 128,
            self.states,
            slot_ids.to(device=self.device, dtype=torch.int32).contiguous(),
            new_seeds.to(device=self.device, dtype=torch.int64).contiguous(),
            do_reset.to(device=self.device, dtype=torch.uint8).contiguous(),
            self._sk, self._hk, self._sv, self._hv,
            self.legal_action_mask, self.current_player, self.done, self.scores, self.ranks,
            out_stats,
            self.round_mode_id, K,
        )
        return out_stats
