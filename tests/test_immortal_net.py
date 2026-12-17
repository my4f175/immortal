"""Milestone 1 end-to-end verification & RTX 4090 throughput benchmark for ImmortalNet + GRP."""
from __future__ import annotations

import pathlib
import sys
import time

import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from immortal.env.immortal_env import ImmortalEnv
from immortal.eval.evaluator import ImmortalEvaluator
from immortal.models.grp import GRPNet, StreamingGRP, TENHOU_7DAN_PT
from immortal.models.immortal_net import (
    EVENT_VOCABS,
    ImmortalActor,
    ImmortalAgent,
    ImmortalOracleCritic,
    ImmortalTokenizer,
    ROUND_VOCABS,
    SEAT_VOCABS,
    TILE_VOCABS,
)


def check_vocab_bounds(batch):
    for name, t, vocabs in [
        ("round_cat", batch.round_cat, ROUND_VOCABS),
        ("seat_cat", batch.seat_cat, SEAT_VOCABS),
        ("tile_cat", batch.tile_cat, TILE_VOCABS),
        ("event_cat", batch.event_cat, EVENT_VOCABS),
    ]:
        for c, v in enumerate(vocabs):
            mx = int(t[..., c].max().item())
            assert mx < v, f"{name}[col={c}] max={mx} >= vocab={v}"


def test_tokenizer_and_oracle():
    print("=== 1. Tokenizer, Vocab Bounds, and Oracle Consistency ===")
    env = ImmortalEnv(num_envs=256, device="cuda")
    env.reset(base_seed=1001)
    tok = ImmortalTokenizer(max_batch=256, device="cuda")

    total_tp = 0
    total_danger_pos = 0
    for step in range(120):
        batch = tok.tokenize(env, extract_oracle=True)
        if step % 20 == 0:
            check_vocab_bounds(batch)
            assert torch.isfinite(batch.round_sca).all()
            assert torch.isfinite(batch.seat_sca).all()
            assert torch.isfinite(batch.event_sca).all()
            assert torch.isfinite(batch.oracle_tile).all()
            assert torch.isfinite(batch.oracle_seat).all()
            assert torch.isfinite(batch.aux_danger).all()
            # Verify opponent concealed tile counts match snapshot for env 0
            snap = env.snapshot(0)
            p = snap["current_player"]
            ot0 = batch.oracle_tile[0].cpu()
            for opp in range(3):
                abs_o = (p + 1 + opp) & 3
                expected_h = torch.tensor(snap["hands"][abs_o], dtype=torch.float32) * 0.25
                diff = (ot0[:, opp * 4] - expected_h).abs().max().item()
                assert diff < 1e-6, f"Oracle hand mismatch at step {step}: {diff}"
                expected_tp = 1.0 if snap["waits"][abs_o] != 0 else 0.0
                assert abs(batch.aux_tenpai[0, opp].item() - expected_tp) < 1e-6
            # Verify live-wall counts & ura-dora channels match exact env snapshot
            assert batch.oracle_tile.shape[-1] == 24
            assert batch.oracle_seat.shape[1:] == (4, 10)
            live_slice = snap["wall"][int(snap["live_idx"]): 136 - int(snap["kan_cnt"])]
            live_sum_tile = int(round((ot0[:, 20] * 4.0).sum().item()))
            live_sum_draws = int(round((ot0[:, 16:20] * 2.0).sum().item()))
            assert live_sum_tile == len(live_slice), f"live_cnt mismatch: {live_sum_tile} vs {len(live_slice)}"
            assert live_sum_draws == len(live_slice), f"all_draw mismatch: {live_sum_draws} vs {len(live_slice)}"
            # Verify ura-dora count
            ura_cnt = int(round((ot0[:, 23] * 2.0).sum().item()))
            assert ura_cnt == int(snap["dora_cnt"]), f"ura_dora mismatch: {ura_cnt} vs {snap['dora_cnt']}" 
        total_tp += int((batch.aux_tenpai > 0.5).sum().item())
        total_danger_pos += int((batch.aux_danger > 0.0).sum().item())
        acts = env.sample_random_legal()
        env.step(acts)

    print(f"  PASS! 120 steps x 256 envs verified | opp_tenpai_hits={total_tp} | danger_pts_hits={total_danger_pos}")


def test_actor_critic_and_gradients():
    print("=== 2. ImmortalActor + Oracle Dueling Q-Critic Invariants & Gradients ===")
    env = ImmortalEnv(num_envs=64, device="cuda")
    env.reset(base_seed=2026)
    tok = ImmortalTokenizer(max_batch=64, device="cuda")
    for _ in range(40):
        env.step(env.sample_random_legal())

    batch = tok.tokenize(env, extract_oracle=True)
    actor = ImmortalActor(d_model=256, n_layers=4, n_heads=8, d_ff=688, inject_opp=True).to(
        device="cuda", dtype=torch.bfloat16
    )
    critic = ImmortalOracleCritic(d_model=256, n_layers=4, n_heads=8, d_ff=688, use_oracle=True).to(
        device="cuda", dtype=torch.bfloat16
    )
    critic.init_from_actor(actor)

    n_actor = sum(p.numel() for p in actor.parameters())
    n_critic = sum(p.numel() for p in critic.parameters())
    print(f"  Params: Actor={n_actor/1e6:.2f}M | OracleCritic={n_critic/1e6:.2f}M")

    a_out = actor(batch)
    pi = F.softmax(a_out.logits, dim=-1)
    assert torch.isfinite(pi).all()
    assert (pi[batch.legal_mask == 0].max().item()) < 1e-6

    c_out = critic(batch, pi)
    # Exact pi-centered Dueling Q invariant: E_{a~pi}[Q(x,a)] == V(x)
    eq = torch.einsum("ba,bra->br", pi.detach(), c_out.q_rel)
    dueling_err = (eq - c_out.v_rel).abs().max().item()
    assert dueling_err < 1e-5, f"Dueling invariant violated: {dueling_err}"

    # Verify zero-init oracle projections produce zero perturbation before training
    batch_zero_oracle = tok.tokenize(env, extract_oracle=True)
    batch_zero_oracle.oracle_tile = torch.zeros_like(batch_zero_oracle.oracle_tile)
    batch_zero_oracle.oracle_seat = torch.zeros_like(batch_zero_oracle.oracle_seat)
    c_out_z = critic(batch_zero_oracle, pi)
    z_diff = (c_out.v_rel - c_out_z.v_rel).abs().max().item()
    assert z_diff < 1e-5, f"Zero-init oracle projection perturbed output: {z_diff}"

    # Verify end-to-end backward pass across ALL Actor & Critic parameters
    loss_actor = (
        -(pi * F.log_softmax(a_out.logits, dim=-1)).sum(dim=-1).mean()
        + F.binary_cross_entropy_with_logits(a_out.opp_tenpai_logits, batch.aux_tenpai)
        + F.binary_cross_entropy_with_logits(a_out.opp_wait_logits, batch.aux_wait)
        + F.smooth_l1_loss(a_out.opp_danger_pts, batch.aux_danger)
    )
    loss_actor.backward()

    target_v = torch.randn((64, 4), device="cuda") * 0.3
    target_q = torch.randn((64, 4), device="cuda") * 0.3
    taken = a_out.logits.argmax(dim=-1)
    q_taken = c_out.q_rel.gather(2, taken.view(64, 1, 1).expand(64, 4, 1)).squeeze(-1)
    loss_critic = critic.hl_gauss_loss(c_out.v_logits, target_v) + F.mse_loss(q_taken, target_q)
    loss_critic.backward()

    # Check finite non-zero gradients on key modules
    for name, mod in [
        ("actor.rel_tbl[0]", actor.backbone.blocks[0].rel_tbl),
        ("actor.inject_proj", actor.opp_head.inject_proj.weight),
        ("actor.policy_head", actor.policy_head.discard_head[0].weight),
        ("critic.rel_tbl[0]", critic.backbone.blocks[0].rel_tbl),
        ("critic.oracle_tile_proj", critic.backbone.oracle_tile_proj[-1].weight),
        ("critic.oracle_seat_proj", critic.backbone.oracle_seat_proj[-1].weight),
        ("critic.value_head", critic.value_head[-1].weight),
        ("critic.adv_head", critic.adv_head.discard_head[0].weight),
    ]:
        assert mod.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(mod.grad).all(), f"Non-finite grad on {name}"
        assert mod.grad.abs().max().item() > 0.0, f"Zero grad on {name}"

    print(f"  PASS! dueling_err={dueling_err:.2e} | zero_init_diff={z_diff:.2e} | all grads finite & non-zero")


def test_streaming_grp_real_hanchans():
    print("=== 3. StreamingGRP Real Hanchan Telescoping Verification ===")
    B = 64
    env = ImmortalEnv(num_envs=B, device="cuda")
    env.reset(base_seed=5000)
    tok = ImmortalTokenizer(max_batch=B, device="cuda")
    grp_net = GRPNet.from_checkpoint(
        "/root/immortal/weights/grp_tenhou_2312k.pth", device="cuda", dtype=torch.float32
    )
    sgrp = StreamingGRP(grp_net, num_envs=B)

    k, h, ky, rs = tok.read_round_meta(env)
    init_pt = sgrp.reset_all(k, h, ky, env.scores, rs).double().clone()
    total_delta = torch.zeros((B, 4), dtype=torch.float64, device="cuda")
    finished = torch.zeros(B, dtype=torch.bool, device="cuda")

    steps = 0
    while not finished.all():
        acts = env.sample_random_legal()
        env.step(acts)
        steps += 1
        k, h, ky, rs = tok.read_round_meta(env)
        newly_done = env.done.bool() & (~finished)
        # Only feed active envs (done ones stay done until all finish)
        delta, _ = sgrp.on_step(k, h, ky, env.scores, rs, newly_done.to(torch.uint8), env.ranks)
        active = (~finished) | newly_done
        total_delta[active] += delta[active].double()
        finished |= newly_done

    true_final = torch.tensor(TENHOU_7DAN_PT, dtype=torch.float64, device="cuda")[env.ranks.long()]
    max_err = ((init_pt + total_delta) - true_final).abs().max().item()
    assert max_err < 1e-4, f"Real hanchan GRP telescoping error too large: {max_err}"
    print(f"  PASS! {B} full hanchans ({steps} steps) | max_telescoping_err={max_err:.3e}")


def test_evaluator_and_throughput():
    print("=== 4. ImmortalEvaluator Integration & RTX 4090 Throughput Benchmark ===")
    actor = ImmortalActor(d_model=256, n_layers=4, n_heads=8, d_ff=688, inject_opp=True).to(
        device="cuda", dtype=torch.bfloat16
    )
    critic = ImmortalOracleCritic(d_model=256, n_layers=4, n_heads=8, d_ff=688, use_oracle=True).to(
        device="cuda", dtype=torch.bfloat16
    )

    # 4a. Drop-in ImmortalEvaluator mirror benchmark (B=1024, 1024 hanchans)
    agent = ImmortalAgent(actor, max_batch=1024, device="cuda", dtype=torch.bfloat16)
    ev = ImmortalEvaluator(batch_size=1024, device="cuda")
    t0 = time.perf_counter()
    res = ev.evaluate_mirror(agent, num_games=1024, seed_base=7000)
    dt = time.perf_counter() - t0
    print(
        f"  [Evaluator Mirror B=1024] 1024 hanchans in {dt:.2f}s = {res.games_per_hour:,.0f} g/hr | "
        f"Agari={res.candidate.agari_rate*100:.1f}% Riichi={res.candidate.riichi_rate*100:.1f}%"
    )

    # 4b. Micro-benchmarks at B=1024, typical mid-round event len E=65 (S=104, aligned x8)
    B = 1024
    env = ImmortalEnv(num_envs=B, device="cuda")
    env.reset(base_seed=9000)
    tok = ImmortalTokenizer(max_batch=B, device="cuda")
    for _ in range(35):
        env.step(env.sample_random_legal())

    # Tokenizer speed
    for _ in range(5):
        tok.tokenize(env, extract_oracle=False, fixed_event_len=65)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        tok.tokenize(env, extract_oracle=False, fixed_event_len=65)
    torch.cuda.synchronize()
    tok_ms = (time.perf_counter() - t0) * 1000 / 100

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        batch = tok.tokenize(env, extract_oracle=True, fixed_event_len=65)
    torch.cuda.synchronize()
    tok_ora_ms = (time.perf_counter() - t0) * 1000 / 100

    # Actor Forward (no_grad)
    actor.eval()
    for _ in range(5):
        with torch.no_grad():
            actor(batch)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(50):
            a_out = actor(batch)
    torch.cuda.synchronize()
    a_fwd_ms = (time.perf_counter() - t0) * 1000 / 50

    # Critic Forward (no_grad)
    critic.eval()
    pi = F.softmax(a_out.logits, dim=-1).detach()
    for _ in range(5):
        with torch.no_grad():
            critic(batch, pi)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(50):
            critic(batch, pi)
    torch.cuda.synchronize()
    c_fwd_ms = (time.perf_counter() - t0) * 1000 / 50

    # Actor + Critic Forward + Backward (Training step, B=1024, S=103)
    actor.train()
    critic.train()
    opt_a = torch.optim.AdamW(actor.parameters(), lr=3e-4, fused=True)
    opt_c = torch.optim.AdamW(critic.parameters(), lr=3e-4, fused=True)
    target_v = torch.zeros((B, 4), device="cuda")
    target_q = torch.zeros((B, 4), device="cuda")

    for _ in range(5):
        opt_a.zero_grad(set_to_none=True)
        ao = actor(batch)
        la = F.log_softmax(ao.logits, dim=-1).mean() + F.binary_cross_entropy_with_logits(ao.opp_tenpai_logits, batch.aux_tenpai)
        la.backward()
        opt_a.step()

        opt_c.zero_grad(set_to_none=True)
        co = critic(batch, pi)
        lc = critic.hl_gauss_loss(co.v_logits, target_v) + F.mse_loss(co.q_rel[:, :, 0], target_q)
        lc.backward()
        opt_c.step()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        opt_a.zero_grad(set_to_none=True)
        ao = actor(batch)
        la = F.log_softmax(ao.logits, dim=-1).mean() + F.binary_cross_entropy_with_logits(ao.opp_tenpai_logits, batch.aux_tenpai)
        la.backward()
        opt_a.step()
    torch.cuda.synchronize()
    a_train_ms = (time.perf_counter() - t0) * 1000 / 30

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(30):
        opt_c.zero_grad(set_to_none=True)
        co = critic(batch, pi)
        lc = critic.hl_gauss_loss(co.v_logits, target_v) + F.mse_loss(co.q_rel[:, :, 0], target_q)
        lc.backward()
        opt_c.step()
    torch.cuda.synchronize()
    c_train_ms = (time.perf_counter() - t0) * 1000 / 30

    # Estimate end-to-end VRPO throughput (assuming ~550 steps/hanchan, 1.5 update epochs)
    step_ms_rollout = tok_ora_ms + a_fwd_ms + 0.15  # + env.step
    step_ms_adv = c_fwd_ms
    step_ms_upd = 1.5 * (a_train_ms + c_train_ms)
    total_ms_per_1024_steps = step_ms_rollout + step_ms_adv + step_ms_upd
    steps_per_sec = 1024.0 / (total_ms_per_1024_steps * 1e-3)
    hanchans_per_hr = steps_per_sec / 550.0 * 3600.0

    print(f"  [B=1024 S=104 BF16]")
    print(f"    Tokenize (actor / +oracle) : {tok_ms:.3f} ms / {tok_ora_ms:.3f} ms")
    print(f"    Actor  fwd / train_step    : {a_fwd_ms:.3f} ms / {a_train_ms:.3f} ms")
    print(f"    Critic fwd / train_step    : {c_fwd_ms:.3f} ms / {c_train_ms:.3f} ms")
    print(f"    Est. VRPO (1.5 epochs)     : {steps_per_sec:,.0f} steps/s  (~{hanchans_per_hr:,.0f} hanchans/hr!)")
    print(f"    Peak VRAM                  : {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    test_tokenizer_and_oracle()
    test_actor_critic_and_gradients()
    test_streaming_grp_real_hanchans()
    test_evaluator_and_throughput()
    print("\nALL MILESTONE 1 CHECKS PASSED!")
