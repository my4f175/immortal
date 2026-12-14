"""End-to-end parity check & RTX 4090 throughput benchmark for fused Epsilon-Prism v760 + ImmortalEvaluator."""
from __future__ import annotations

import argparse
import time
import torch

from immortal.env.immortal_env import ImmortalEnv
from immortal.eval.evaluator import ImmortalEvaluator, RandomLegalAgent
from immortal.models.prism.agent import PrismV2Agent
from immortal.models.prism.schema import FIXED_TOKENS

DEFAULT_CKPT = "/root/immortal/weights/epsilon-prism-v760/m0"


def verify_parity(ckpt: str) -> None:
    print("=== 1. Fused CUDA Kernel Strict Parity Verification ===", flush=True)
    B = 512
    env = ImmortalEnv(B, round_mode="half", device="cuda")
    env.reset(base_seed=12345)
    for _ in range(45):
        env.step(env.sample_random_legal())

    agent32 = PrismV2Agent(ckpt, max_batch=B, device="cuda", dtype=torch.float32, use_fused_cuda=True)
    # Run tokenizer once via internal call for direct forward_scores comparison
    agent32.batch_maxes.zero_()
    agent32.round_cat[:B].zero_()
    agent32.seat_cat[:B].zero_()
    agent32.tile_cat[:B].zero_()
    agent32.event_cat[:B].zero_()
    agent32.event_sca[:B].zero_()
    agent32.token_mask[:B].zero_()
    agent32.rel_attr[:B].zero_()
    agent32.trans_cat[:B].zero_()
    agent32.trans_sca[:B].zero_()
    agent32.discard_exact[:B].zero_()
    agent32.trans_codes[:B].zero_()
    agent32.action_valid[:B].zero_()
    agent32.action_role[:B].fill_(7)
    agent32.action_t_start[:B].zero_()
    agent32.action_t_cnt[:B].zero_()
    agent32.action_base[:B].fill_(-1)
    agent32.action_exact[:B].zero_()
    agent32._k_tok(
        B, 32,
        env.states, env.legal_action_mask, agent32._dummy_ids,
        agent32._sk, agent32._hk, agent32._sv, agent32._hv,
        agent32.round_cat, agent32.round_sca,
        agent32.seat_cat, agent32.seat_sca,
        agent32.tile_cat,
        agent32.event_cat, agent32.event_sca,
        agent32.token_mask, agent32.rel_attr,
        agent32.trans_cat, agent32.trans_sca,
        agent32.discard_exact, agent32.trans_codes,
        agent32.action_valid, agent32.action_role,
        agent32.action_t_start, agent32.action_t_cnt,
        agent32.action_base, agent32.action_exact,
        agent32.action_env_id, agent32.batch_maxes,
        0, B,
    )
    mx = agent32.batch_maxes.cpu().tolist()
    E, T, A = max(mx[0], 0), max(mx[1], 1), max(mx[2], 1)
    S = FIXED_TOKENS + E

    args = (
        agent32.round_cat[:B], agent32.round_sca[:B],
        agent32.seat_cat[:B], agent32.seat_sca[:B],
        agent32.tile_cat[:B],
        agent32.event_cat[:B, :E], agent32.event_sca[:B, :E],
        agent32.token_mask[:B, :S].bool(), agent32.rel_attr[:B, :S],
        agent32.trans_cat[:B, :T], agent32.trans_sca[:B, :T],
        agent32.discard_exact[:B, :T], agent32.trans_codes[:B, :T],
        agent32.action_valid[:B, :A].bool(), agent32.action_role[:B, :A],
        agent32.action_t_start[:B, :A], agent32.action_t_cnt[:B, :A],
        agent32.action_base[:B, :A], agent32.action_exact[:B, :A],
    )
    with torch.inference_mode():
        s_fused = agent32.net.forward_scores(*args, use_fused_cuda=True)
        s_ref = agent32.net.forward_scores(*args, use_fused_cuda=False)
        valid = agent32.action_valid[:B, :A].bool()
        diff = (s_fused[valid] - s_ref[valid]).abs()
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()
        agree = (s_fused.argmax(dim=1) == s_ref.argmax(dim=1)).float().mean().item()

        sub_ids = torch.arange(1, B, 4, device="cuda", dtype=torch.int32)
        agent32.reset_state()
        act_full = agent32.act(env)
        agent32.reset_state()
        act_sub = agent32.act_subset(env, sub_ids)
        sub_agree = (act_full[sub_ids.long()] == act_sub).float().mean().item()

    print(
        f"  FP32 Fused vs Ref: max_abs_diff={max_diff:.3e}, mean_abs_diff={mean_diff:.3e}, "
        f"argmax_agree={agree*100:.2f}%, subset_agree={sub_agree*100:.2f}%",
        flush=True,
    )
    assert max_diff < 1e-4, f"max_abs_diff too large: {max_diff}"
    assert agree == 1.0 and sub_agree == 1.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default=DEFAULT_CKPT)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--mirror-games", type=int, default=2048)
    parser.add_argument("--crn-seeds", type=int, default=512)
    args = parser.parse_args()

    verify_parity(args.ckpt)

    ev = ImmortalEvaluator(batch_size=args.batch, round_mode="half", device="cuda")
    prism_a = PrismV2Agent(args.ckpt, max_batch=args.batch, device="cuda", dtype=torch.bfloat16, use_fused_cuda=True)
    prism_b = PrismV2Agent(args.ckpt, max_batch=args.batch, device="cuda", dtype=torch.bfloat16, use_fused_cuda=True)
    rand_agent = RandomLegalAgent()

    print(f"\n=== 2. 4x Epsilon-Prism v760 Mirror Benchmark ({args.mirror_games:,} hanchans, B={args.batch}) ===", flush=True)
    rep_mirror = ev.evaluate_mirror(prism_a, num_games=args.mirror_games, seed_base=500001, progress_every=512)
    print(rep_mirror.summary(), flush=True)

    print(f"\n=== 3. 1x Prism vs 3x Prism CRN 4-Seat Duplicate Match ({args.crn_seeds} seeds = {args.crn_seeds*4:,} hanchans) ===", flush=True)
    rep_1v3 = ev.evaluate_1v3(prism_a, prism_b, num_seeds=args.crn_seeds, seed_base=600001, duplicate_4seat=True, progress_every=512)
    print(rep_1v3.summary(), flush=True)
    assert abs(rep_1v3.candidate.pt_mean) < 10.0, f"Equal-agent mirror 1v3 pt unexpectedly biased: {rep_1v3.candidate.pt_mean}"

    print("\n=== 4. 1x Random vs 3x Prism CRN Sanity Check (100 seeds = 400 hanchans) ===", flush=True)
    rep_rand = ev.evaluate_1v3(rand_agent, prism_b, num_seeds=100, seed_base=700001, duplicate_4seat=True)
    print(rep_rand.summary(), flush=True)
    assert rep_rand.candidate.avg_rank > 3.95, f"Random should lose almost every game vs 3x Prism: {rep_rand.candidate.avg_rank}"

    print("\nALL PARITY & EVALUATOR CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
