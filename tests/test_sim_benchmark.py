"""Stress test, score/rank/CRN invariant check, and RTX 4090 throughput benchmark for ImmortalEnv."""
from __future__ import annotations

import time
import torch

from immortal.env.immortal_env import ImmortalEnv, NUM_ACTIONS


def test_invariants_and_crn():
    # 1. Verify CRN determinism (identical seeds -> 100% identical games)
    B = 256
    e1 = ImmortalEnv(B, round_mode="half")
    e2 = ImmortalEnv(B, round_mode="half")
    e1.reset(base_seed=12345)
    e2.reset(base_seed=12345)
    act1 = torch.empty(B, dtype=torch.int32, device="cuda")
    act2 = torch.empty(B, dtype=torch.int32, device="cuda")

    steps = 0
    while not bool(e1.done.all().item()):
        # Assert every non-done game has >= 1 legal action!
        alive = (e1.done == 0)
        legal_cnt = e1.legal_action_mask.sum(dim=1)
        assert bool((legal_cnt[alive] >= 1).all().item()), f"Deadlock (0 legal actions) at step {steps}!"

        e1.sample_random_legal(act1)
        e2.sample_random_legal(act2)
        assert torch.equal(act1, act2)
        e1.step(act1)
        e2.step(act2)
        steps += 1
        assert steps < 25000, f"Infinite loop detected! Remaining alive={int(alive.sum())}"

    assert torch.equal(e1.scores, e2.scores), "CRN score mismatch!"
    assert torch.equal(e1.ranks, e2.ranks), "CRN rank mismatch!"

    # 2. Exact zero-sum score conservation: sum(scores) == 100,000 for ALL 256 completed hanchans!
    score_sums = e1.scores.sum(dim=1)
    assert bool((score_sums == 100000).all().item()), f"Score conservation violated! min={score_sums.min()}, max={score_sums.max()}"

    # 3. Valid permutation of ranks {0,1,2,3} for every completed hanchan!
    sorted_ranks, _ = e1.ranks.sort(dim=1)
    expected = torch.tensor([0, 1, 2, 3], dtype=torch.uint8, device="cuda").expand(B, 4)
    assert torch.equal(sorted_ranks, expected), "Invalid rank permutation!"

    print(
        f"INVARIANT PASS! {B} full Tenhou 4P red hanchans completed in max {steps} steps | "
        f"CRN=100% deterministic | Zero-sum 100,000=100% exact | "
        f"Mean scores={e1.scores.float().mean(dim=0).tolist()} | "
        f"state_bytes={e1._state_bytes} B/table"
    )


def benchmark_4090():
    for round_mode in ("single", "half"):
        for B in (2048, 8192, 16384):
            env = ImmortalEnv(B, round_mode=round_mode)
            act = torch.empty(B, dtype=torch.int32, device="cuda")

            # Warmup
            env.reset(base_seed=1)
            for _ in range(50):
                env.sample_random_legal(act)
                env.step(act)
            torch.cuda.synchronize()

            # Measure full completion of B games!
            env.reset(base_seed=100000)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            total_active_steps = 0
            iters = 0
            while True:
                # Check completion every 32 steps to avoid GPU sync overhead
                for _ in range(32):
                    env.sample_random_legal(act)
                    env.step(act)
                    iters += 1
                alive = int((env.done == 0).sum().item())
                total_active_steps += alive * 32
                if alive == 0:
                    break
                if iters > 30000:
                    break
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            assert int((env.done == 1).sum().item()) == B
            assert bool((env.scores.sum(dim=1) == 100000).all().item())
            steps_per_sec = (B * iters) / dt
            active_sps = total_active_steps / dt
            games_per_sec = B / dt
            games_per_hr = games_per_sec * 3600.0
            print(
                f"BENCH mode={round_mode:6s} B={B:5d} | "
                f"wall={dt:.3f}s | {games_per_sec:,.0f} games/s ({games_per_hr/1e6:.2f}M games/hr) | "
                f"active={active_sps/1e6:.2f}M steps/s (raw={steps_per_sec/1e6:.2f}M)"
            )


if __name__ == "__main__":
    test_invariants_and_crn()
    benchmark_4090()
