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
    IMM_V2_CROSS_REL_BUCKETS,
    IMM_V2_MAX_E,
    IMM_V2_MAX_K,
    IMM_V2_MAX_S,
    ImmortalV2Actor,
    ImmortalV2Batch,
    ImmortalV2OracleCritic,
    build_cross_rel_bias,
    migrate_v2_optimizer_state,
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
    assert torch.allclose(critic.adv_head.act_emb.weight, actor.action_decoder.act_emb.weight)
    assert torch.allclose(critic.adv_head.blocks[0].cross_rel_tbl, actor.action_decoder.blocks[0].cross_rel_tbl)
    assert critic.adv_head.score_head.weight.shape == (4, pr["d_model"])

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


def test_cross_rel_fixes_and_migration(device: str = "cpu"):
    print(f"\n=== 1b. Cross-Rel P0 Regression Tests & 16->32 Migration (device={device}) ===")
    pr = IMMORTAL_V2_PRESETS["small"]
    actor = ImmortalV2Actor(**pr, inject_opp=True, use_v_obs=True).to(device)
    dec = actor.action_decoder

    # 1. Verify all 23 tile relations (0..22) map without clamping to buckets 3..25
    tr = dec.tile_rel_35.cpu()
    assert tr.shape == (35, 35)
    assert int(tr[:34, :34].min().item()) == 3
    assert int(tr[:34, :34].max().item()) == 25, f"Expected max bucket 25, got {int(tr[:34, :34].max().item())}"
    assert len(torch.unique(tr[:34, :34])) == 23, "All 23 tile-tile relations must remain distinct!"
    assert (tr[34, :] == 1).all() and (tr[:, 34] == 1).all()
    # Exact spot checks from code review:
    # 5m=4, 1m=0, 9m=8, 5p=13, East=27, South=28, Haku=31, Hatsu=32, Chun=33
    assert int(tr[4, 0].item()) == 8    # 5m -> 1m (d=-4 -> rel=5 -> +3=8)
    assert int(tr[4, 8].item()) == 15   # 5m -> 9m (d=+4 -> rel=12 -> +3=15)
    assert int(tr[4, 13].item()) == 20  # 5m -> 5p (CROSS_SUIT_SAME_RANK=17 -> +3=20)
    assert int(tr[4, 27].item()) == 25  # 5m -> East (NUMBER_HONOR=22 -> +3=25)
    assert int(tr[27, 28].item()) == 22 # East -> South (WIND_PAIR=19 -> +3=22)
    assert int(tr[31, 32].item()) == 23 # Haku -> Hatsu (DRAGON_PAIR=20 -> +3=23)
    assert int(tr[27, 31].item()) == 24 # East -> Haku (WIND_DRAGON=21 -> +3=24)

    # 2. Verify 1-based event_cat[:, :, 2] decoding matches 0-based tile tokens exactly (P0 #1)
    # Query actions: discard 1m (0), discard 5m (4), discard Chun (33), Riichi/no-tile (34)
    t0_idx = torch.tensor([[0, 4, 33, 34]], dtype=torch.long, device=device)
    event_cat = torch.zeros((1, 5, 12), dtype=torch.uint8, device=device)
    event_cat[0, 0, 2] = 0    # no-tile event (e.g. Riichi/pad) -> bucket 1
    event_cat[0, 1, 2] = 1    # 1m event (1-based) -> tile 0
    event_cat[0, 2, 2] = 5    # 5m event (1-based) -> tile 4
    event_cat[0, 3, 2] = 34   # Chun event (1-based) -> tile 33
    event_cat[0, 4, 2] = 28   # East event (1-based) -> tile 27
    rel_ids = dec.build_cross_rel_ids(t0_idx, event_cat, S=39 + 5).cpu()

    assert (rel_ids[0, :, 0] == 0).all()      # Global token
    assert (rel_ids[0, :, 1:5] == 2).all()    # Seat tokens
    # No-tile event (ec[2]=0) MUST map to bucket 1 for all actions, NEVER 1m!
    assert (rel_ids[0, :, 39] == 1).all(), f"No-tile event got {rel_ids[0, :, 39].tolist()}"
    # Discard 1m -> 1m Tile Token (idx 5) AND 1m River Event (idx 40) MUST both be SELF (bucket 3)!
    assert int(rel_ids[0, 0, 5].item()) == 3 and int(rel_ids[0, 0, 40].item()) == 3
    # Discard 5m -> 5m Tile Token (idx 9) AND 5m River Event (idx 41) MUST both be SELF (bucket 3)!
    assert int(rel_ids[0, 1, 9].item()) == 3 and int(rel_ids[0, 1, 41].item()) == 3
    # Discard Chun -> Chun Tile Token (idx 38) AND Chun River Event (idx 42) MUST both be SELF (bucket 3)!
    assert int(rel_ids[0, 2, 38].item()) == 3 and int(rel_ids[0, 2, 42].item()) == 3
    # Discard 5m -> East River Event (idx 43) MUST equal 5m -> East Tile Token (idx 32) == 25!
    assert int(rel_ids[0, 1, 32].item()) == 25 and int(rel_ids[0, 1, 43].item()) == 25
    # No-tile action (Riichi, t0=34) -> all tile & event tokens map to bucket 1
    assert (rel_ids[0, 3, 5:] == 1).all()

    # 3. Verify 32-bucket CUDA forward & backward match exact CPU reference (both BF16 & FP32)
    if device == "cuda":
        g = torch.Generator(device="cpu").manual_seed(777)
        B_t, K_t, S_t, H_t = 4, 16, 64, 8
        ids_cpu = torch.randint(0, IMM_V2_CROSS_REL_BUCKETS, (B_t, K_t, S_t), generator=g, dtype=torch.uint8)
        mask_cpu = (torch.rand((B_t, S_t), generator=g) > 0.2).to(torch.uint8)
        tbl_init = torch.randn((IMM_V2_CROSS_REL_BUCKETS, H_t), generator=g, dtype=torch.float32)
        grad_out_cpu = torch.randn((B_t, H_t, K_t, S_t), generator=g, dtype=torch.float32)

        for dt, tol in ((torch.float32, 1e-4), (torch.bfloat16, 2e-2)):
            t_cpu = tbl_init.clone().requires_grad_(True)
            out_cpu = build_cross_rel_bias(t_cpu, ids_cpu, mask_cpu, dt)
            (out_cpu.float() * grad_out_cpu).sum().backward()

            t_gpu = tbl_init.cuda().clone().detach().requires_grad_(True)
            out_gpu = build_cross_rel_bias(t_gpu, ids_cpu.cuda(), mask_cpu.cuda(), dt)
            (out_gpu.float() * grad_out_cpu.cuda()).sum().backward()

            fwd_err = (out_cpu.float() - out_gpu.cpu().float()).abs().max().item()
            bwd_err = (t_cpu.grad - t_gpu.grad.cpu()).abs().max().item()
            assert fwd_err < tol, f"CUDA cross_rel {dt} fwd mismatch: {fwd_err}"
            assert bwd_err < tol, f"CUDA cross_rel {dt} bwd mismatch: {bwd_err}"

    # 4. Verify lossless 16->32 checkpoint & optimizer state migration
    src = ImmortalV2Actor(**pr, inject_opp=True, use_v_obs=True).to(device).eval()
    opt_dst = torch.optim.AdamW(src.parameters(), lr=1e-4)
    # Build a synthetic legacy 16-bucket state_dict (clamped tile_rel_35 + [16, H] cross_rel_tbl)
    legacy_sd = {k: v.clone() for k, v in src.state_dict().items()}
    old_tbls = []
    for i, blk in enumerate(src.action_decoder.blocks):
        k_tbl = f"action_decoder.blocks.{i}.cross_rel_tbl"
        old_t = torch.randn((16, blk.n_heads), device=device, dtype=torch.float32) * 0.5
        legacy_sd[k_tbl] = old_t
        old_tbls.append(old_t.clone())
    legacy_sd["action_decoder.tile_rel_35"] = src.action_decoder.tile_rel_35.clamp(0, 15).clone()

    dst = ImmortalV2Actor(**pr, inject_opp=True, use_v_obs=True).to(device).eval()
    dst.load_state_dict(legacy_sd, strict=True)
    # Confirm legacy_sd was NOT mutated in place
    assert legacy_sd["action_decoder.blocks.0.cross_rel_tbl"].shape == (16, pr["n_heads"])
    # Confirm tile_rel_35 was NOT overwritten by legacy clamped table
    assert int(dst.action_decoder.tile_rel_35[:34, :34].max().item()) == 25
    # Confirm cross_rel_tbl lossless expansion [:16]=old, [16:]=old[15]
    for i, old_t in enumerate(old_tbls):
        new_t = dst.action_decoder.blocks[i].cross_rel_tbl.detach()
        assert new_t.shape == (IMM_V2_CROSS_REL_BUCKETS, pr["n_heads"])
        assert torch.allclose(new_t[:16], old_t)
        assert torch.allclose(new_t[16:], old_t[15:16].expand(16, -1))
    # Confirm exact logit equivalence on full batch (unclamped tile_rel_35 + expanded 32-bucket tbl
    # vs legacy clamped tile_rel_35 + same 16-bucket values in slots 0..15)
    b0 = make_synthetic_v2_batch(B=4, E=16, device=device)
    with torch.no_grad():
        # Reference with clamped tile_rel_35 + old 16-bucket values in slots 0..15
        ref = ImmortalV2Actor(**pr, inject_opp=True, use_v_obs=True).to(device).eval()
        ref.load_state_dict(dst.state_dict(), strict=True)
        ref.action_decoder.tile_rel_35.copy_(legacy_sd["action_decoder.tile_rel_35"])
        mig_diff = (dst(b0).logits - ref(b0).logits).abs().max().item()
    assert mig_diff < 1e-5, f"16->32 migration changed zero-event logits by {mig_diff}"

    # Verify FP32 score_head resolves sub-BF16 differences under CUDA autocast(bfloat16)
    if device == "cuda":
        dec_f = dst.action_decoder
        with torch.no_grad():
            # Construct two distinct FP32 weights/features whose dot product differs by ~1e-3 near 12.0
            # (BF16 ULP around 12.0 is 0.0625, so BF16 matmul would round both to 12.0 identically!)
            x_test = torch.ones((1, 2, dec_f.d_model), device="cuda", dtype=torch.bfloat16)
            x_test[0, 1, 0] = 1.0 + 0.0625  # distinct in BF16 input
            orig_w = dec_f.score_head.weight.data.clone()
            orig_b = dec_f.score_head.bias.data.clone()
            dec_f.score_head.weight.data.fill_(12.0 / dec_f.d_model)
            dec_f.score_head.bias.data.zero_()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                q_fn = dec_f.final_norm(x_test)
                with torch.amp.autocast(device_type="cuda", enabled=False):
                    s_fp32 = dec_f.score_head(q_fn.float())
                s_bf16 = dec_f.score_head(q_fn).float()
            dec_f.score_head.weight.data.copy_(orig_w)
            dec_f.score_head.bias.data.copy_(orig_b)
            assert s_fp32[0, 0, 0].item() != s_fp32[0, 1, 0].item(), "FP32 score_head failed to preserve precision!"
            assert s_bf16[0, 0, 0].item() == s_bf16[0, 1, 0].item(), "Test setup expected BF16 tie"

    # Confirm AdamW optimizer state migration 16->32 loads cleanly
    opt_ref = torch.optim.AdamW(dst.parameters(), lr=1e-4)
    dummy_loss = dst(b0).logits.masked_fill(b0.legal_mask == 0, 0.0).mean()
    dummy_loss.backward()
    opt_ref.step()
    opt_sd = opt_ref.state_dict()
    for pid, st in opt_sd["state"].items():
        if isinstance(st.get("exp_avg"), torch.Tensor) and st["exp_avg"].shape == (IMM_V2_CROSS_REL_BUCKETS, pr["n_heads"]):
            st["exp_avg"] = st["exp_avg"][:16].clone()
            st["exp_avg_sq"] = st["exp_avg_sq"][:16].clone()
    opt_dst.load_state_dict(migrate_v2_optimizer_state(opt_sd, opt_dst))
    print(f"  PASS! 23 relations (buckets 3..25), 1-based event decoding, CUDA 32-bucket F/B parity & 16->32 migration (diff={mig_diff:.2e}) verified!")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--cpu-only", action="store_true")
    args = p.parse_args()
    dev = "cpu" if args.cpu_only else "cuda"
    test_presets_and_invariants(device=dev)
    test_cross_rel_fixes_and_migration(device=dev)
    if not args.cpu_only:
        test_cuda_tokenizer_and_benchmarks()
    print("\nALL IMMORTAL-V2 CHECKS PASSED!")
