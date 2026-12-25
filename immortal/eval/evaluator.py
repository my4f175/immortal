"""High-throughput GPU Continuous Auto-Reset Evaluator with CRN 4-Seat Duplicate Matching."""
from __future__ import annotations

import json
import math
import pathlib
import time
from dataclasses import asdict, dataclass
from typing import Any, Optional, Protocol, Sequence

import numpy as np
import torch

from immortal.env.immortal_env import ImmortalEnv

DEFAULT_TENHOU_7D_PT = (90.0, 45.0, 0.0, -135.0)


class EvalAgent(Protocol):
    """Minimal agent protocol supported by ImmortalEvaluator."""

    def act_subset(self, env: ImmortalEnv, env_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        ...

    def reset_state(self, slot_ids: Optional[torch.Tensor] = None) -> None:
        ...


class RandomLegalAgent:
    """Fast GPU uniform random legal-action agent (useful for smoke tests)."""

    def act_subset(self, env: ImmortalEnv, env_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        all_act = env.sample_random_legal()
        if env_ids is None:
            return all_act
        return all_act[env_ids.long()]

    def reset_state(self, slot_ids: Optional[torch.Tensor] = None) -> None:
        return None


@dataclass
class SeatStats:
    games: int
    rounds: int
    pt_mean: float
    pt_se: float
    pt_ci95: float
    t_stat: float
    vrf: float
    avg_rank: float
    rank_se: float
    rank_dist: list[float]  # [1st, 2nd, 3rd, 4th] fractions
    avg_score: float
    agari_rate: float
    houjuu_rate: float
    riichi_rate: float
    fuuro_rate: float
    avg_agari_pts: float
    rounds_per_game: float


@dataclass
class EvalReport:
    mode: str  # "mirror" or "1v3_crn" or "1v3_unpaired"
    round_mode: str
    num_games: int
    num_seeds: int
    batch_size: int
    pt_table: list[float]
    elapsed_sec: float
    total_steps: int
    games_per_sec: float
    games_per_hour: float
    candidate: SeatStats
    baseline: Optional[SeatStats] = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save_json(self, path: str | pathlib.Path) -> None:
        p = pathlib.Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    def summary(self) -> str:
        c = self.candidate
        lines = [
            f"=== ImmortalEvaluator ({self.mode}, round={self.round_mode}) ===",
            f"Games: {self.num_games:,} ({self.num_seeds:,} seeds) | Batch: {self.batch_size} | "
            f"Time: {self.elapsed_sec:.2f}s | Speed: {self.games_per_sec:.2f} g/s ({self.games_per_hour:,.0f} g/hr)",
            f"Candidate: pt={c.pt_mean:+.2f} +/- {c.pt_se:.2f} (95% CI: [{c.pt_mean - c.pt_ci95:+.2f}, {c.pt_mean + c.pt_ci95:+.2f}], "
            f"t={c.t_stat:+.2f}, VRF={c.vrf:.2f}x)",
            f"  Rank: {c.avg_rank:.4f} +/- {c.rank_se:.4f} | "
            f"1st-4th: [{c.rank_dist[0]*100:.2f}%, {c.rank_dist[1]*100:.2f}%, {c.rank_dist[2]*100:.2f}%, {c.rank_dist[3]*100:.2f}%] | "
            f"AvgScore: {c.avg_score:,.0f}",
            f"  Stats: Agari={c.agari_rate*100:.2f}% | Houjuu={c.houjuu_rate*100:.2f}% | "
            f"Riichi={c.riichi_rate*100:.2f}% | Fuuro={c.fuuro_rate*100:.2f}% | "
            f"AvgAgariPts={c.avg_agari_pts:,.0f} | Rounds/G={c.rounds_per_game:.2f}",
        ]
        if self.baseline is not None:
            b = self.baseline
            lines.append(
                f"Baseline (3 seats): pt={b.pt_mean:+.2f} | Rank={b.avg_rank:.4f} | "
                f"Agari={b.agari_rate*100:.2f}% | Houjuu={b.houjuu_rate*100:.2f}% | "
                f"Riichi={b.riichi_rate*100:.2f}% | Fuuro={b.fuuro_rate*100:.2f}% | "
                f"AvgAgariPts={b.avg_agari_pts:,.0f}"
            )
        return "\n".join(lines)


def _compute_seat_stats(
    pts: np.ndarray,           # [N] or [S, 4]
    ranks: np.ndarray,         # [N] int 0..3
    scores: np.ndarray,        # [N]
    rounds: np.ndarray,        # [N]
    agari: np.ndarray,         # [N]
    houjuu: np.ndarray,        # [N]
    riichi: np.ndarray,        # [N]
    fuuro: np.ndarray,         # [N]
    agari_pts: np.ndarray,     # [N]
    paired_seed_pts: Optional[np.ndarray] = None,   # [S] mean pt per seed
    paired_seed_ranks: Optional[np.ndarray] = None, # [S] mean rank (1..4) per seed
) -> SeatStats:
    n = int(pts.size)
    tot_rounds = int(rounds.sum())
    tot_agari = int(agari.sum())
    pt_mean = float(pts.mean())
    avg_rank = float((ranks + 1).mean())

    unpaired_pt_var = float(pts.var(ddof=1)) / n if n > 1 else 0.0
    unpaired_rank_var = float((ranks + 1).var(ddof=1)) / n if n > 1 else 0.0

    if paired_seed_pts is not None and paired_seed_pts.size > 1:
        s = int(paired_seed_pts.size)
        paired_pt_var = float(paired_seed_pts.var(ddof=1)) / s
        paired_rank_var = float(paired_seed_ranks.var(ddof=1)) / s if paired_seed_ranks is not None else unpaired_rank_var
        pt_se = math.sqrt(max(paired_pt_var, 0.0))
        rank_se = math.sqrt(max(paired_rank_var, 0.0))
        vrf = (unpaired_pt_var / paired_pt_var) if paired_pt_var > 1e-12 else 1.0
    else:
        pt_se = math.sqrt(max(unpaired_pt_var, 0.0))
        rank_se = math.sqrt(max(unpaired_rank_var, 0.0))
        vrf = 1.0

    pt_ci95 = 1.96 * pt_se
    t_stat = (pt_mean / pt_se) if pt_se > 1e-12 else 0.0
    rank_dist = [float((ranks == r).mean()) for r in range(4)]

    return SeatStats(
        games=n,
        rounds=tot_rounds,
        pt_mean=pt_mean,
        pt_se=pt_se,
        pt_ci95=pt_ci95,
        t_stat=t_stat,
        vrf=vrf,
        avg_rank=avg_rank,
        rank_se=rank_se,
        rank_dist=rank_dist,
        avg_score=float(scores.mean()),
        agari_rate=(tot_agari / tot_rounds) if tot_rounds > 0 else 0.0,
        houjuu_rate=(int(houjuu.sum()) / tot_rounds) if tot_rounds > 0 else 0.0,
        riichi_rate=(int(riichi.sum()) / tot_rounds) if tot_rounds > 0 else 0.0,
        fuuro_rate=(int(fuuro.sum()) / tot_rounds) if tot_rounds > 0 else 0.0,
        avg_agari_pts=(float(agari_pts.sum()) / tot_agari) if tot_agari > 0 else 0.0,
        rounds_per_game=(tot_rounds / n) if n > 0 else 0.0,
    )


class ImmortalEvaluator:
    """Continuous GPU auto-reset evaluator supporting 4x mirror and CRN 4-seat 1v3 matches."""

    def __init__(
        self,
        batch_size: int = 1024,
        round_mode: str = "half",
        pt_table: Sequence[float] = DEFAULT_TENHOU_7D_PT,
        device: str = "cuda",
    ):
        self.batch_size = int(batch_size)
        self.round_mode = round_mode
        self.pt_table = np.asarray(pt_table, dtype=np.float64)
        assert self.pt_table.shape == (4,)
        self.device = torch.device(device)
        self.env = ImmortalEnv(self.batch_size, round_mode=round_mode, device=device)

    @staticmethod
    def _reset_agent(agent: Any, slot_ids: Optional[torch.Tensor] = None) -> None:
        fn = getattr(agent, "reset_state", None)
        if fn is not None:
            fn(slot_ids)

    @torch.inference_mode()
    def evaluate_mirror(
        self,
        agent: EvalAgent,
        num_games: int = 2000,
        seed_base: int = 100001,
        progress_every: int = 0,
    ) -> EvalReport:
        """Run `num_games` full 4x-mirror games with continuous GPU auto-reset."""
        B = min(self.batch_size, num_games)
        env = self.env if B == self.batch_size else ImmortalEnv(B, round_mode=self.round_mode, device=str(self.device))

        all_seeds = [seed_base + i for i in range(num_games)]
        init_seeds = torch.tensor(all_seeds[:B], dtype=torch.int64, device=self.device)
        env.reset(seeds=init_seeds)
        self._reset_agent(agent, None)

        slot_active = torch.ones((B,), dtype=torch.bool, device=self.device)
        next_idx = B
        completed = 0
        collected: list[np.ndarray] = []

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        steps = 0

        while completed < num_games:
            # Fast path when all B slots are active: zero mask overhead!
            if next_idx < num_games or bool(slot_active.all().item()):
                acts = agent.act_subset(env, None)
            else:
                act_ids = slot_active.nonzero(as_tuple=False).flatten().to(torch.int32)
                acts = torch.full((B,), 84, dtype=torch.int32, device=self.device)
                if act_ids.numel() > 0:
                    acts[act_ids.long()] = agent.act_subset(env, act_ids)

            env.step(acts)
            steps += 1

            fin_mask = env.done.bool() & slot_active
            if bool(fin_mask.any().item()):
                fin_ids = fin_mask.nonzero(as_tuple=False).flatten().to(torch.int32)
                K = int(fin_ids.numel())
                new_seeds_list = []
                do_reset_list = []
                for _ in range(K):
                    if next_idx < num_games:
                        new_seeds_list.append(all_seeds[next_idx])
                        do_reset_list.append(1)
                        next_idx += 1
                    else:
                        new_seeds_list.append(0)
                        do_reset_list.append(0)

                new_seeds_t = torch.tensor(new_seeds_list, dtype=torch.int64, device=self.device)
                do_reset_t = torch.tensor(do_reset_list, dtype=torch.uint8, device=self.device)
                stats_k = env.collect_and_reset(fin_ids, new_seeds_t, do_reset_t)
                self._reset_agent(agent, fin_ids)

                # Deactivate slots that have no more queued games
                if 0 in do_reset_list:
                    stop_ids = fin_ids[do_reset_t == 0].long()
                    slot_active[stop_ids] = False

                collected.append(stats_k.cpu().numpy())
                completed += K
                if progress_every > 0 and (completed // progress_every) > ((completed - K) // progress_every):
                    dt = time.perf_counter() - t0
                    print(
                        f"  [Mirror] {completed:,}/{num_games:,} games | {dt:.1f}s | "
                        f"{completed / dt * 3600:,.0f} g/hr",
                        flush=True,
                    )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        arr = np.concatenate(collected, axis=0)[:num_games]  # [G, 29]
        # Aggregate all 4 seats across all G games (4*G seat observations)
        scores = arr[:, 0:4].reshape(-1)
        ranks = arr[:, 4:8].reshape(-1)
        pts = self.pt_table[ranks]
        rounds = np.repeat(arr[:, 8], 4)
        agari = arr[:, 9:13].reshape(-1)
        houjuu = arr[:, 13:17].reshape(-1)
        riichi = arr[:, 17:21].reshape(-1)
        fuuro = arr[:, 21:25].reshape(-1)
        agari_pts = arr[:, 25:29].reshape(-1)

        cand_stats = _compute_seat_stats(
            pts=pts, ranks=ranks, scores=scores, rounds=rounds,
            agari=agari, houjuu=houjuu, riichi=riichi, fuuro=fuuro, agari_pts=agari_pts,
        )
        return EvalReport(
            mode="mirror",
            round_mode=self.round_mode,
            num_games=num_games,
            num_seeds=num_games,
            batch_size=B,
            pt_table=self.pt_table.tolist(),
            elapsed_sec=elapsed,
            total_steps=steps,
            games_per_sec=num_games / elapsed,
            games_per_hour=num_games / elapsed * 3600.0,
            candidate=cand_stats,
            baseline=None,
        )

    @torch.inference_mode()
    def evaluate_1v3(
        self,
        candidate: EvalAgent,
        baseline: EvalAgent,
        num_seeds: int = 500,
        seed_base: int = 200001,
        duplicate_4seat: bool = True,
        progress_every: int = 0,
    ) -> EvalReport:
        """Run 1x Candidate vs 3x Baseline with CRN 4-seat duplicate matching & seat compaction."""
        if duplicate_4seat:
            tasks = [(seed_base + s, s, seat) for s in range(num_seeds) for seat in range(4)]
        else:
            tasks = [(seed_base + s, s, s & 3) for s in range(num_seeds)]
        num_games = len(tasks)
        B = min(self.batch_size, num_games)
        env = self.env if B == self.batch_size else ImmortalEnv(B, round_mode=self.round_mode, device=str(self.device))

        init_seeds = torch.tensor([tasks[i][0] for i in range(B)], dtype=torch.int64, device=self.device)
        env.reset(seeds=init_seeds)
        self._reset_agent(candidate, None)
        self._reset_agent(baseline, None)

        slot_task = list(range(B))
        slot_cand_seat = torch.tensor([tasks[i][2] for i in range(B)], dtype=torch.int8, device=self.device)
        slot_active = torch.ones((B,), dtype=torch.bool, device=self.device)
        next_idx = B
        completed = 0

        results_arr = np.zeros((num_games, 29), dtype=np.int32)
        actions = torch.empty((B,), dtype=torch.int32, device=self.device)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        steps = 0

        while completed < num_games:
            is_cand = slot_active & (env.current_player == slot_cand_seat)
            is_base = slot_active & (~is_cand)

            actions.fill_(84)
            cand_ids = is_cand.nonzero(as_tuple=False).flatten().to(torch.int32)
            base_ids = is_base.nonzero(as_tuple=False).flatten().to(torch.int32)

            if cand_ids.numel() > 0:
                actions[cand_ids.long()] = candidate.act_subset(env, cand_ids)
            if base_ids.numel() > 0:
                actions[base_ids.long()] = baseline.act_subset(env, base_ids)

            env.step(actions)
            steps += 1

            fin_mask = env.done.bool() & slot_active
            if bool(fin_mask.any().item()):
                fin_ids = fin_mask.nonzero(as_tuple=False).flatten().to(torch.int32)
                fin_cpu = fin_ids.cpu().tolist()
                K = len(fin_cpu)

                new_seeds_list = []
                do_reset_list = []
                new_seats_list = []
                finished_task_ids = []

                for slot in fin_cpu:
                    finished_task_ids.append(slot_task[slot])
                    if next_idx < num_games:
                        seed_val, _, c_seat = tasks[next_idx]
                        slot_task[slot] = next_idx
                        new_seeds_list.append(seed_val)
                        new_seats_list.append(c_seat)
                        do_reset_list.append(1)
                        next_idx += 1
                    else:
                        new_seeds_list.append(0)
                        new_seats_list.append(-1)
                        do_reset_list.append(0)

                new_seeds_t = torch.tensor(new_seeds_list, dtype=torch.int64, device=self.device)
                do_reset_t = torch.tensor(do_reset_list, dtype=torch.uint8, device=self.device)
                stats_k = env.collect_and_reset(fin_ids, new_seeds_t, do_reset_t)
                self._reset_agent(candidate, fin_ids)
                self._reset_agent(baseline, fin_ids)

                # Update seat assignments & active mask on GPU
                fin_l = fin_ids.long()
                slot_cand_seat[fin_l] = torch.tensor(new_seats_list, dtype=torch.int8, device=self.device)
                if 0 in do_reset_list:
                    slot_active[fin_l[do_reset_t == 0]] = False

                stats_np = stats_k.cpu().numpy()
                for k_i, t_id in enumerate(finished_task_ids):
                    results_arr[t_id] = stats_np[k_i]

                completed += K
                if progress_every > 0 and (completed // progress_every) > ((completed - K) // progress_every):
                    dt = time.perf_counter() - t0
                    print(
                        f"  [1v3] {completed:,}/{num_games:,} games | {dt:.1f}s | "
                        f"{completed / dt * 3600:,.0f} g/hr",
                        flush=True,
                    )

        torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        # Extract candidate vs baseline stats
        cand_seats = np.array([t[2] for t in tasks], dtype=np.int64)
        g_idx = np.arange(num_games)

        c_scores = results_arr[g_idx, cand_seats]
        c_ranks = results_arr[g_idx, 4 + cand_seats]
        c_pts = self.pt_table[c_ranks]
        c_rounds = results_arr[:, 8]
        c_agari = results_arr[g_idx, 9 + cand_seats]
        c_houjuu = results_arr[g_idx, 13 + cand_seats]
        c_riichi = results_arr[g_idx, 17 + cand_seats]
        c_fuuro = results_arr[g_idx, 21 + cand_seats]
        c_apts = results_arr[g_idx, 25 + cand_seats]

        paired_seed_pts = None
        paired_seed_ranks = None
        if duplicate_4seat:
            paired_seed_pts = c_pts.reshape(num_seeds, 4).mean(axis=1)
            paired_seed_ranks = (c_ranks + 1).reshape(num_seeds, 4).mean(axis=1)
        self.last_paired_seed_pts = paired_seed_pts
        self.last_paired_seed_ranks = paired_seed_ranks

        cand_stats = _compute_seat_stats(
            pts=c_pts, ranks=c_ranks, scores=c_scores, rounds=c_rounds,
            agari=c_agari, houjuu=c_houjuu, riichi=c_riichi, fuuro=c_fuuro, agari_pts=c_apts,
            paired_seed_pts=paired_seed_pts, paired_seed_ranks=paired_seed_ranks,
        )

        # Baseline occupies the other 3 seats in every game
        seat_mask = np.ones((num_games, 4), dtype=bool)
        seat_mask[g_idx, cand_seats] = False
        b_scores = results_arr[:, 0:4][seat_mask]
        b_ranks = results_arr[:, 4:8][seat_mask]
        b_pts = self.pt_table[b_ranks]
        b_rounds = np.repeat(c_rounds, 3)
        b_agari = results_arr[:, 9:13][seat_mask]
        b_houjuu = results_arr[:, 13:17][seat_mask]
        b_riichi = results_arr[:, 17:21][seat_mask]
        b_fuuro = results_arr[:, 21:25][seat_mask]
        b_apts = results_arr[:, 25:29][seat_mask]

        base_stats = _compute_seat_stats(
            pts=b_pts, ranks=b_ranks, scores=b_scores, rounds=b_rounds,
            agari=b_agari, houjuu=b_houjuu, riichi=b_riichi, fuuro=b_fuuro, agari_pts=b_apts,
        )

        return EvalReport(
            mode="1v3_crn" if duplicate_4seat else "1v3_unpaired",
            round_mode=self.round_mode,
            num_games=num_games,
            num_seeds=num_seeds,
            batch_size=B,
            pt_table=self.pt_table.tolist(),
            elapsed_sec=elapsed,
            total_steps=steps,
            games_per_sec=num_games / elapsed,
            games_per_hour=num_games / elapsed * 3600.0,
            candidate=cand_stats,
            baseline=base_stats,
        )
