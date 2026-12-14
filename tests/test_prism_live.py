"""End-to-end live verification & RTX 4090 benchmark of Epsilon-Prism v760 inside ImmortalEnv!"""
from __future__ import annotations

import time
import torch

from immortal.env.immortal_env import ImmortalEnv
from immortal.models.prism.agent import PrismV2Agent

TENHOU_PT = torch.tensor([90.0, 45.0, 0.0, -135.0], device="cuda")


def test_prism_vs_random():
    """1x Epsilon-Prism v760 (seat 0) vs 3x Random Legal Bot across 256 full Tenhou 4P Red Hanchans."""
    B = 256
    env = ImmortalEnv(B, round_mode="half")
    agent = PrismV2Agent("/root/immortal/weights/epsilon-prism-v760", max_batch=B)

    env.reset(base_seed=777000)
    agent.reset_state(B)
    rand_act = torch.empty(B, dtype=torch.int32, device="cuda")

    t0 = time.perf_counter()
    steps = 0
    riichi_cnt = 0
    ron_cnt = 0
    tsumo_cnt = 0
    call_cnt = 0
    turn_cnt = 0

    while True:
        prism_act = agent.act(env)
        env.sample_random_legal(rand_act)
        is_seat0 = (env.current_player == 0) & (env.done == 0)
        act = torch.where(is_seat0, prism_act, rand_act)

        # Track seat 0 action stats
        s0_acts = prism_act[is_seat0]
        if s0_acts.numel() > 0:
            riichi_cnt += int((s0_acts == 37).sum().item())
            ron_cnt += int((s0_acts == 82).sum().item())
            tsumo_cnt += int((s0_acts == 81).sum().item())
            call_cnt += int(((s0_acts >= 38) & (s0_acts <= 46)).sum().item())
            turn_cnt += int((s0_acts <= 37).sum().item())

        # Assert every chosen action for non-done games is 100% LEGAL!
        alive = (env.done == 0)
        if alive.any():
            chosen_ok = env.legal_action_mask[alive, act[alive].long()]
            if not bool(chosen_ok.all().item()):
                bad = torch.where(alive)[0][chosen_ok == 0][0].item()
                snap = env.snapshot(bad)
                raise AssertionError(
                    f"Illegal action {act[bad].item()} by seat {env.current_player[bad].item()} "
                    f"at step {steps}! phase={snap['phase']} legal={torch.where(env.legal_action_mask[bad]>0)[0].tolist()}"
                )

        env.step(act)
        steps += 1
        if steps % 16 == 0 and bool(env.done.all().item()):
            break
        assert steps < 10000

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    ranks0 = env.ranks[:, 0].long()
    rk_dist = [(ranks0 == r).float().mean().item() * 100.0 for r in range(4)]
    avg_rk = ranks0.float().mean().item() + 1.0
    avg_pt = TENHOU_PT[ranks0].mean().item()
    avg_sc = env.scores[:, 0].float().mean().item()

    print(
        f"LIVE 1x Prism-v760 vs 3x Random ({B} full Tenhou 4P hanchans in {dt:.2f}s = {B/dt*3600:,.0f} g/hr):\n"
        f"  Seat 0 (Prism v760): AvgRank={avg_rk:.4f} | 7d-pt={avg_pt:+.2f} | AvgScore={avg_sc:,.0f} | "
        f"Rk%=[{rk_dist[0]:.1f}%, {rk_dist[1]:.1f}%, {rk_dist[2]:.1f}%, {rk_dist[3]:.1f}%]\n"
        f"  Seat 0 Events: tsumo={tsumo_cnt} ron={ron_cnt} riichi={riichi_cnt} calls={call_cnt} (over {B} hanchans)"
    )
    assert avg_rk < 1.35, f"Prism v760 should dominate random bot (got AvgRank={avg_rk})!"


def bench_4x_prism():
    """Full 4x Epsilon-Prism v760 mirror match throughput & gameplay realism check on RTX 4090!"""
    B = 512
    env = ImmortalEnv(B, round_mode="half")
    agent = PrismV2Agent("/root/immortal/weights/epsilon-prism-v760", max_batch=B)

    env.reset(base_seed=888000)
    agent.reset_state(B)
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    steps = 0
    tot_ron = 0
    tot_tsumo = 0
    tot_riichi = 0
    tot_calls = 0

    while True:
        act = agent.act(env)
        alive = (env.done == 0)
        if alive.any():
            a_al = act[alive]
            tot_ron += int((a_al == 82).sum().item())
            tot_tsumo += int((a_al == 81).sum().item())
            tot_riichi += int((a_al == 37).sum().item())
            tot_calls += int(((a_al >= 38) & (a_al <= 46)).sum().item())
        env.step(act)
        steps += 1
        if steps % 16 == 0 and bool(env.done.all().item()):
            break
        assert steps < 10000

    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    gph = (B / dt) * 3600.0
    # Average rounds per hanchan ~ 10.5
    est_rounds = B * 10.5
    agari_per_seat = (tot_ron + tot_tsumo) / (est_rounds * 4.0) * 100.0
    houjuu_per_seat = tot_ron / (est_rounds * 4.0) * 100.0
    riichi_per_seat = tot_riichi / (est_rounds * 4.0) * 100.0

    print(
        f"BENCH 4x Epsilon-Prism v760 Mirror ({B} full Tenhou 4P hanchans on 1x RTX 4090):\n"
        f"  Wall={dt:.2f}s | {B/dt:.1f} hanchans/s | {gph:,.0f} hanchans/hr! (max steps={steps})\n"
        f"  Mirror Stats: ron={tot_ron} tsumo={tot_tsumo} riichi={tot_riichi} calls={tot_calls} | "
        f"est Agari~{agari_per_seat:.1f}% Houjuu~{houjuu_per_seat:.1f}% Riichi~{riichi_per_seat:.1f}% | "
        f"MeanScores={env.scores.float().mean(dim=0).round().tolist()}"
    )


if __name__ == "__main__":
    test_prism_vs_random()
    bench_4x_prism()
