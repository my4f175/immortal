"""Verify exact loading of Epsilon-Prism v760 into PyTorch PrismV2Network & benchmark 4090 throughput."""
from __future__ import annotations

import time
import torch

from immortal.models.prism.network import PrismV2Network
from immortal.models.prism.schema import FIXED_TOKENS, REL_WIDTH, ROLE_DISCARD, ROLE_RIICHI


def main():
    ckpt = "/root/immortal/weights/epsilon-prism-v760"
    net = PrismV2Network.from_checkpoint(ckpt, device="cuda", dtype=torch.bfloat16)
    print(f"Loaded PrismV2Network (strict=True) from {ckpt}!")

    # Create realistic synthetic batch (B=512, E=48 events, T=16 transitions, A=16 actions)
    for B in (256, 512, 1024):
        E, T, A = 48, 16, 16
        S = FIXED_TOKENS + E
        dev = "cuda"
        round_cat = torch.zeros((B, 1, 21), dtype=torch.uint8, device=dev)
        round_sca = torch.full((B, 1, 1), 0.5, dtype=torch.bfloat16, device=dev)
        seat_cat = torch.zeros((B, 4, 21), dtype=torch.uint8, device=dev)
        seat_sca = torch.zeros((B, 4, 2), dtype=torch.bfloat16, device=dev)
        tile_cat = torch.zeros((B, 34, 18), dtype=torch.uint8, device=dev)
        tile_cat[:, :, 0] = torch.arange(1, 35, dtype=torch.uint8, device=dev)
        event_cat = torch.zeros((B, E, 12), dtype=torch.uint8, device=dev)
        event_sca = torch.zeros((B, E, 1), dtype=torch.bfloat16, device=dev)
        token_mask = torch.ones((B, S), dtype=torch.bool, device=dev)
        rel_attr = torch.zeros((B, S, REL_WIDTH), dtype=torch.uint8, device=dev)
        rel_attr[:, 5:39, 0] = torch.arange(1, 35, dtype=torch.uint8, device=dev)
        rel_attr[:, 1:5, 1] = torch.arange(1, 5, dtype=torch.uint8, device=dev)
        trans_cat = torch.zeros((B, T, 18), dtype=torch.uint8, device=dev)
        trans_cat[:, :, 1] = torch.arange(1, T + 1, dtype=torch.uint8, device=dev)
        trans_sca = torch.zeros((B, T, 6), dtype=torch.bfloat16, device=dev)
        discard_exact = torch.zeros((B, T, 8), dtype=torch.float32, device=dev)
        trans_codes = torch.zeros((B, T, FIXED_TOKENS), dtype=torch.long, device=dev)
        action_valid = torch.ones((B, A), dtype=torch.bool, device=dev)
        action_role = torch.full((B, A), ROLE_DISCARD, dtype=torch.long, device=dev)
        action_role[:, -1] = ROLE_RIICHI
        action_t_start = torch.arange(A, dtype=torch.long, device=dev).unsqueeze(0).expand(B, A)
        action_t_cnt = torch.ones((B, A), dtype=torch.long, device=dev)
        action_base = torch.full((B, A), -1, dtype=torch.long, device=dev)
        action_base[:, -1] = 0
        action_exact = torch.zeros((B, A, 10), dtype=torch.float32, device=dev)

        args = (
            round_cat, round_sca, seat_cat, seat_sca, tile_cat,
            event_cat, event_sca, token_mask, rel_attr,
            trans_cat, trans_sca, discard_exact, trans_codes,
            action_valid, action_role, action_t_start, action_t_cnt, action_base, action_exact,
        )

        # Warmup
        for _ in range(10):
            out = net.forward_scores(*args)
        torch.cuda.synchronize()
        assert torch.isfinite(out).all(), "NaN/Inf in PrismV2Network output!"

        iters = 50
        t0 = time.perf_counter()
        for _ in range(iters):
            out = net.forward_scores(*args)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        sps = (B * iters) / dt
        # ~360 decision steps per hanchan (4 seats combined)
        gph = (sps / 360.0) * 3600.0
        print(
            f"BENCH PrismV2Network (eager BF16) B={B:4d} E={E} T={T} | "
            f"{dt*1e3/iters:.2f} ms/batch | {sps:,.0f} states/s | "
            f"~{gph/1e3:,.0f}k hanchans/hr (4x Prism)"
        )

    print("PRISM V2 NETWORK TEST PASSED!")


if __name__ == "__main__":
    main()
