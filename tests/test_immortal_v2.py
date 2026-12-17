"""Unit tests & benchmarks for ImmortalNet-v2 (Action Query Transformer + Post-Action Lookahead).

Run with `--cpu-only` for zero-GPU verification while training jobs occupy the GPUs,
or without flags once a GPU is free for full CUDA kernel + A100 throughput benchmarking.
"""
from __future__ import annotations

import argparse
import sys
import time
import pathlib

import torch
import torch.nn.functional as F

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from immortal.models.immortal_net import (
    EVENT_VOCABS,
    IMM_ORACLE_SEAT_DIM,
    IMM_ORACLE_TILE_DIM,
    ROUND_VOCABS,
    SEAT_VOCABS,
    TILE_VOCABS,
)
from immortal.models.immortal_v2 import (
    IMMORTAL_V2_PRESETS,
    IMM_V2_ACT_FEAT_DIM,
    IMM_V2_MAX_E,
    IMM_V2_MAX_K,
    IMM_V2_MAX_S,
    ImmortalV2Actor,
    ImmortalV2Batch,
    ImmortalV2OracleCritic,
)


def make_synthetic_v2_batch(B: int = 8, E: int = 25, device: str = "cpu") -> ImmortalV2Batch:
    g = torch.Generator(device="cpu").manual_seed(2026)

    def rand_cat(shape, vocabs):
        cols = [torch.randint(0, v, (*shape, 1), generator=g, dtype=torch.uint8) for v in vocabs]
        return torch.cat(cols, dim=-1).to(device)

    S = 39 + E
    round_cat = rand_cat((B, 1), ROUND_VOCABS)
    round_sca = torch.randn((B, 1, 2), generator=g).to(device)
    seat_cat = rand_cat((B, 4), SEAT_VOCABS)
    seat_sca = torch.randn((B, 4, 4), generator=g).to(device)
    tile_cat = rand_cat((B, 34), TILE_VOCABS)
    event_cat = rand_cat((B, E), EVENT_VOCABS)
    event_sca = torch.randn((B, E, 1), generator=g).to(device)
    token_mask = torch.ones((B, S), dtype=torch.uint8, device=device)
    token_mask[:, -5:] = 0
    rel_attr = torch.zeros((B, S, 9), dtype=torch.uint8, device=device)
    last_tile = torch.randint(0, 34, (B,), generator=g, dtype=torch.int64).to(device)

    # Synthetic compacted legal actions (varying counts 2..14 per row, including Riichi=37 and Chi=38)
    legal_mask = torch.zeros((B, 85), dtype=torch.uint8, device=device)
    cand_act_ids = torch.full((B, IMM_V2_MAX_K), 255, dtype=torch.uint8, device=device)
    cand_mask = torch.zeros((B, IMM_V2_MAX_K), dtype=torch.uint8, device=device)
    cand_tiles = torch.full((B, IMM_V2_MAX_K, 3), 34, dtype=torch.uint8, device=device)
    cand_feat = torch.zeros((B, IMM_V2_MAX_K, IMM_V2_ACT_FEAT_DIM), dtype=torch.float32, device=device)

    for b in range(B):
        if b % 2 == 0:
            acts = list(range(0, 10)) + [34, 37]
        else:
            acts = [38, 44, 84]
        for k, a in enumerate(acts):
            legal_mask[b, a] = 1
            cand_act_ids[b, k] = a
            cand_mask[b, k] = 1
            if a < 34:
                cand_tiles[b, k, 0] = a
            elif a == 34:
                cand_tiles[b, k, 0] = 4
            elif a == 38:
                cand_tiles[b, k, 0] = 1
                cand_tiles[b, k, 1] = 2
                cand_tiles[b, k, 2] = 3
            elif a == 44:
                cand_tiles[b, k, 0] = 5
                cand_tiles[b, k, 1] = 5
            cand_feat[b, k] = torch.rand((IMM_V2_ACT_FEAT_DIM,), generator=g)

    return ImmortalV2Batch(
        round_cat=round_cat, round_sca=round_sca, seat_cat=seat_cat, seat_sca=seat_sca,
        tile_cat=tile_cat, event_cat=event_cat, event_sca=event_sca,
        token_mask=token_mask, rel_attr=rel_attr, last_tile=last_tile, legal_mask=legal_mask,
        round_meta=torch.zeros((B, 4), dtype=torch.int32, device=device),
        cand_act_ids=cand_act_ids, cand_mask=cand_mask, cand_tiles=cand_tiles, cand_feat=cand_feat,
        oracle_tile=torch.rand((B, 34, IMM_ORACLE_TILE_DIM), generator=g).to(device),
        oracle_seat=torch.rand((B, 4, IMM_ORACLE_SEAT_DIM), generator=g).to(device),
        aux_tenpai=(torch.rand((B, 3), generator=g) > 0.5).float().to(device),
        aux_wait=(torch.rand((B, 3, 34), generator=g) > 0.8).float().to(device),
        aux_danger=torch.rand((B, 3, 34), generator=g).to(device),
    )


def test_presets_and_invariants(device: str = "cpu"):
    print(f"=== 1. ImmortalNet-v2 Presets, AQT Invariants & Gradients (device={device}) ===")
    for name, pr in IMMORTAL_V2_PRESETS.items():
        a = ImmortalV2Actor(**pr, inject_opp=True, use_v_obs=True)
        c = ImmortalV2OracleCritic(
            d_model=pr["d_model"], n_layers=pr["n_layers"], n_dec_layers=1,
            n_heads=pr["n_heads"], d_ff=pr["d_ff"], use_oracle=True,
        )
        na = sum(p.numel() for p in a.parameters())
        nc = sum(p.numel() for p in c.parameters())
        print(f"  Preset {name:6s}: Actor={na/1e6:5.2f}M | OracleCritic={nc/1e6:5.2f}M  ({pr})")

    pr = IMMORTAL_V2_PRESETS["medium"]
    actor = ImmortalV2Actor(**pr, inject_opp=True, use_v_obs=True).to(device)
    critic = ImmortalV2OracleCritic(
        d_model=pr["d_model"], n_layers=pr["n_layers"], n_dec_layers=1,
        n_heads=pr["n_heads"], d_ff=pr["d_ff"], use_oracle=True,
    ).to(device)
    critic.init_from_actor(actor)

    batch = make_synthetic_v2_batch(B=8, E=25, device=device)
    a_out = actor(batch)
    assert a_out.logits.shape == (8, 85)
    assert torch.isfinite(a_out.logits).all()
    pi = F.softmax(a_out.logits, dim=-1)
    assert pi[batch.legal_mask == 0].max().item() < 1e-6, "Illegal action got non-zero prob!"

    # Verify padded candidate slots have ZERO effect on outputs
    batch_pad_noise = make_synthetic_v2_batch(B=8, E=25, device=device)
    pad_m = (batch_pad_noise.cand_mask == 0)
    batch_pad_noise.cand_feat[pad_m] = 999.0
    batch_pad_noise.cand_tiles[pad_m] = 17
    with torch.no_grad():
        pad_diff = (actor(batch).logits - actor(batch_pad_noise).logits).abs().max().item()
    assert pad_diff < 1e-5, f"Padded candidate slot leaked into output: {pad_diff}"

    # Verify exact pi-centered Dueling Q invariant & zero-init Oracle zero-perturbation
    c_out = critic(batch, pi)
    eq = torch.einsum("ba,bra->br", pi.detach(), c_out.q_rel)
    dueling_err = (eq - c_out.v_rel).abs().max().item()
    assert dueling_err < 1e-5, f"Dueling invariant violated: {dueling_err}"

    batch_z = make_synthetic_v2_batch(B=8, E=25, device=device)
    batch_z.oracle_tile = torch.zeros_like(batch_z.oracle_tile)
    batch_z.oracle_seat = torch.zeros_like(batch_z.oracle_seat)
    with torch.no_grad():
        z_diff = (c_out.v_rel - critic(batch_z, pi).v_rel).abs().max().item()
    assert z_diff < 1e-5, f"Zero-init oracle projection perturbed output: {z_diff}"

    # Verify end-to-end gradients across ALL Actor (incl. Dual-Critic V_obs) & Critic modules
    target_v = torch.randn((8, 4), device=device) * 0.3
    loss_a = (
        -(pi * F.log_softmax(a_out.logits, dim=-1)).sum(dim=-1).mean()
        + F.binary_cross_entropy_with_logits(a_out.opp_tenpai_logits, batch.aux_tenpai)
        + F.binary_cross_entropy_with_logits(a_out.opp_wait_logits, batch.aux_wait)
        + F.smooth_l1_loss(a_out.opp_danger_pts, batch.aux_danger)
        + actor.hl_gauss_loss(a_out.v_obs_logits, target_v)
    )
    loss_a.backward()

    taken = a_out.logits.argmax(dim=-1)
    adv_taken = c_out.adv_rel.gather(2, taken.view(8, 1, 1).expand(8, 4, 1)).squeeze(-1)
    loss_c = critic.hl_gauss_loss(c_out.v_logits, target_v) + F.mse_loss(adv_taken, target_v - c_out.v_rel.detach())
    loss_c.backward()

    for name, p in [
        ("actor.backbone.blocks[0].qkv", actor.backbone.blocks[0].qkv.weight),
        ("actor.opp_head.inject_proj", actor.opp_head.inject_proj.weight),
        ("actor.v_obs_head", actor.v_obs_head[-1].weight),
        ("actor.action_decoder.act_emb", actor.action_decoder.act_emb.weight),
        ("actor.action_decoder.eff_proj", actor.action_decoder.eff_proj[0].weight),
        ("actor.action_decoder.cross_rel_tbl", actor.action_decoder.blocks[0].cross_rel_tbl),
        ("actor.action_decoder.qkv_self", actor.action_decoder.blocks[0].qkv_self.weight),
        ("actor.action_decoder.score_head", actor.action_decoder.score_head.weight),
        ("critic.oracle_tile_proj", critic.backbone.oracle_tile_proj[-1].weight),
        ("critic.oracle_seat_proj", critic.backbone.oracle_seat_proj[-1].weight),
        ("critic.value_head", critic.value_head[-1].weight),
        ("critic.adv_head.qkv_self", critic.adv_head.blocks[0].qkv_self.weight),
        ("critic.adv_head.score_head", critic.adv_head.score_head.weight),
    ]:
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        assert p.grad.abs().max().item() > 0.0, f"Zero grad on {name}"

    print(f"  PASS! pad_diff={pad_diff:.2e} | dueling_err={dueling_err:.2e} | zero_init_diff={z_diff:.2e} | all 13 module grads finite & non-zero!")


def test_cuda_tokenizer_and_benchmarks():
    from immortal.env.immortal_env import ImmortalEnv
    from immortal.models.immortal_v2 import ImmortalV2Tokenizer

    print("\n=== 2. CUDA V2 Tokenizer Consistency (Post-Action Lookahead + Wall Oracle) ===")
    env = ImmortalEnv(num_envs=256, device="cuda")
    env.reset(base_seed=2026)
    tok = ImmortalV2Tokenizer(max_batch=256, device="cuda")

    tenpai_cand_hits = 0
    furiten_hits = 0
    chi_hits = 0
    for step in range(120):
        batch = tok.tokenize(env, extract_oracle=True)
        if step % 20 == 0:
            assert torch.isfinite(batch.cand_feat).all()
            assert torch.isfinite(batch.oracle_tile).all()
            assert torch.isfinite(batch.oracle_seat).all()
            # Verify compacted cand_act_ids matches legal_mask 1-to-1
            for b in range(16):
                leg_set = set(batch.legal_mask[b].nonzero(as_tuple=False).squeeze(-1).tolist())
                vm = (batch.cand_mask[b] > 0)
                cand_set = set(batch.cand_act_ids[b, vm].tolist())
                assert leg_set == cand_set, f"Step {step} row {b}: legal {leg_set} != cand {cand_set}"
        vm_all = (batch.cand_mask > 0)
        tenpai_cand_hits += int((batch.cand_feat[:, :, 2][vm_all] > 0.5).sum().item())
        furiten_hits += int((batch.cand_feat[:, :, 6][vm_all] > 0.5).sum().item())
        chi_hits += int(((batch.cand_act_ids >= 38) & (batch.cand_act_ids <= 43) & vm_all).sum().item())
        env.step(env.sample_random_legal())
    print(f"  PASS! 120x256 exact legal compaction verified | tenpai_cands={tenpai_cand_hits} | furiten_cands={furiten_hits} | chi_cands={chi_hits}")

    print("\n=== 3. A100 B=2048 Throughput & Peak VRAM Across Presets ===")
    B = 2048
    env_b = ImmortalEnv(num_envs=B, device="cuda")
    env_b.reset(base_seed=999)
    tok_b = ImmortalV2Tokenizer(max_batch=B, device="cuda")
    for _ in range(30):
        env_b.step(env_b.sample_random_legal())
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(20):
        batch_b = tok_b.tokenize(env_b, extract_oracle=True, fixed_event_len=IMM_V2_MAX_E)
    torch.cuda.synchronize()
    print(f"  V2 Tokenize (+lookahead +wall_oracle) @ B={B}: {(time.perf_counter() - t0)/20*1000:.3f} ms")

    for name in ("small", "medium", "mid320", "large"):
        pr = IMMORTAL_V2_PRESETS[name]
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        actor = ImmortalV2Actor(**pr, inject_opp=True, use_v_obs=True).cuda()
        opt = torch.optim.AdamW(actor.parameters(), lr=1e-4, fused=True)
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = actor(batch_b)
                loss = out.logits.masked_fill(batch_b.legal_mask == 0, 0.0).mean()
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = actor(batch_b)
                loss = out.logits.masked_fill(batch_b.legal_mask == 0, 0.0).mean()
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / 10 * 1000
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        na = sum(p.numel() for p in actor.parameters())
        print(f"  Preset {name:6s} ({na/1e6:5.2f}M) @ B={B}: actor_fb={ms:6.1f} ms ({B/(ms/1000):7,.0f} samp/s) | peak_vram={peak_gb:.2f} GB")
        del actor, opt


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cpu-only", action="store_true")
    args = p.parse_args()
    test_presets_and_invariants(device="cpu" if args.cpu_only else "cuda")
    if not args.cpu_only:
        test_cuda_tokenizer_and_benchmarks()
    print("\nALL IMMORTAL-V2 CHECKS PASSED!")

