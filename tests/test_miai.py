"""Standalone CPU-only unit tests for Immortal's native zero-dependency Miai integration.

Default run (`python3 tests/test_miai.py`) uses ZERO GPU and ZERO external `/root/mikiri` files!
Pass `--verify-ref /root/mikiri/build/libmikiri_c.so` to additionally verify 0-bit parity
against a reference Mikiri shared library.
"""
from __future__ import annotations

import argparse
import ctypes
import pathlib
import random
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from immortal.models.miai import (
    DEFAULT_MIAI_MODEL,
    MIAI_BOT_REWARDS,
    TABLE_STATE_DTYPE,
    TABLE_STATE_SIZE,
    MiaiAgent,
    MiaiTorchActor,
    NativeCPUSyncer,
    get_native_cpu_lib,
    immortal_85_mask_to_miai_684_mask,
    miai_684_to_immortal_85,
    phys_to_mjai,
    tile34_to_mjai,
    view_table_states,
)


def _pack_discard(seat: int, tile: int, aka: int = 0, tsumogiri: int = 0, riichi: int = 0) -> int:
    return (
        0
        | ((seat & 3) << 2)
        | ((tile & 63) << 4)
        | ((aka & 1) << 10)
        | ((tsumogiri & 1) << 11)
        | ((riichi & 1) << 12)
        | (255 << 24)
    )


def _pack_meld(
    seat: int, mtype: int, base_tile: int, called_tile: int, from_rel: int, aka: int = 0, called_aka: int = 0
) -> int:
    return (
        1
        | ((seat & 3) << 2)
        | ((base_tile & 63) << 4)
        | ((aka & 1) << 10)
        | ((called_aka & 1) << 11)
        | ((mtype & 7) << 13)
        | ((called_tile & 63) << 16)
        | ((from_rel & 3) << 22)
        | (255 << 24)
    )


def _pack_dora(tile: int) -> int:
    return 2 | ((tile & 63) << 4) | (255 << 24)


def _make_phys(tile34: int, copy_idx: int = 1) -> int:
    return (tile34 << 2) | (copy_idx & 3)


def test_1_layout_and_action_mapping() -> None:
    print("\n=== 1. TableState Layout, Bot Catalog & Bidirectional 684 <-> 85 Mapping ===")
    assert TABLE_STATE_DTYPE.itemsize == TABLE_STATE_SIZE == 1408
    assert MIAI_BOT_REWARDS["H"] == (3, 3, 9, 1)
    assert tile34_to_mjai(4, True) == "5mr" and phys_to_mjai(52) == "5pr" and phys_to_mjai(88) == "5sr"

    assert miai_684_to_immortal_85(0 * 20 + 0) == (0, -1)
    assert miai_684_to_immortal_85(4 * 20 + 1) == (34, -1)
    assert miai_684_to_immortal_85(22 * 20 + 5) == (37, 36)
    assert miai_684_to_immortal_85(7 * 20 + 6) == (37, 7)
    assert miai_684_to_immortal_85(27 * 20 + 8) == (47 + 27, -1)
    assert miai_684_to_immortal_85(9) == (81, -1)
    assert miai_684_to_immortal_85(10) == (82, -1)
    assert miai_684_to_immortal_85(4 * 20 + 11) == (44, -1)
    assert miai_684_to_immortal_85(4 * 20 + 12) == (45, -1)
    assert miai_684_to_immortal_85(680) == (84, -1)
    assert miai_684_to_immortal_85(681) == (83, -1)

    imm_m = np.zeros((85,), dtype=np.uint8)
    imm_m[44] = 1
    imm_m[84] = 1
    miai_m = np.zeros((684,), dtype=np.uint8)
    miai_m[4 * 20 + 12] = 1
    miai_m[680] = 1
    joint = immortal_85_mask_to_miai_684_mask(imm_m, miai_m)
    assert joint[4 * 20 + 12] == 1 and joint[680] == 1 and joint.sum() == 2
    print("  PASS! Zero external dependency layout & mapping verified.")


def test_2_native_standalone_multi_round_agent() -> None:
    print("\n=== 2. Standalone Native MiaiAgent Multi-Round Replay (0 GPU, 0 mikiri) ===")
    torch.set_num_threads(4)
    assert DEFAULT_MIAI_MODEL.exists(), f"Missing {DEFAULT_MIAI_MODEL}"

    agent = MiaiAgent(
        model_path=DEFAULT_MIAI_MODEL,
        bot="H",
        device="cpu",
        compute_dtype=torch.float32,
        max_streams=4,
        temperature=0.0,
        load_outcome=True,
        use_gpu_tokenizer=False,
    )

    raw = np.zeros((2, TABLE_STATE_SIZE), dtype=np.uint8)
    st = view_table_states(raw)

    # Slot 0: seat 0 tenpai hand (1m2m3m 4p5pr6p 2s3s4s 6s7s E E + draw 9m -> atomic Riichi + 9m)
    s0_hand_phys = [
        _make_phys(0, 1), _make_phys(1, 1), _make_phys(2, 1),
        _make_phys(12, 1), _make_phys(13, 0), _make_phys(14, 1),
        _make_phys(19, 1), _make_phys(20, 1), _make_phys(21, 1),
        _make_phys(23, 1), _make_phys(24, 1),
        _make_phys(27, 1), _make_phys(27, 2),
    ]
    st[0]["seed"] = 1001
    st[0]["round_seq"] = 0
    st[0]["scores"][:] = [25000, 25000, 25000, 25000]
    st[0]["kyoku"] = 0
    st[0]["dealer"] = 0
    st[0]["dora_cnt"] = 1
    st[0]["round_mode"] = 2
    st[0]["wall"][4] = _make_phys(2, 2)
    st[0]["wall"][6] = _make_phys(10, 1)
    for k, ph in enumerate(s0_hand_phys):
        st[0]["wall"][14 + k] = ph
    st[0]["wall"][66] = _make_phys(8, 1)  # 9m
    st[0]["phase"] = 0
    st[0]["current_player"] = 0
    st[0]["turn_actor"] = 0
    st[0]["last_draw_tile"] = 8

    # Slot 1: seat 2 after seats 0 & 1 discarded (uneven multi-frame batching)
    st[1]["seed"] = 2002
    st[1]["round_seq"] = 0
    st[1]["scores"][:] = [25000, 25000, 25000, 25000]
    st[1]["kyoku"] = 0
    st[1]["dealer"] = 0
    st[1]["dora_cnt"] = 1
    st[1]["round_mode"] = 2
    st[1]["wall"][4] = _make_phys(0, 1)
    s2_hand_phys = [
        _make_phys(0, 2), _make_phys(1, 2), _make_phys(2, 2),
        _make_phys(9, 1), _make_phys(10, 1), _make_phys(11, 1),
        _make_phys(18, 1), _make_phys(19, 2), _make_phys(20, 2),
        _make_phys(29, 1), _make_phys(30, 1), _make_phys(31, 1), _make_phys(32, 1),
    ]
    for k, ph in enumerate(s2_hand_phys):
        st[1]["wall"][14 + 2 * 13 + k] = ph
    st[1]["wall"][66] = _make_phys(33, 1)
    st[1]["events"][0] = _pack_discard(0, 33, 0, 1, 0)
    st[1]["events"][1] = _pack_discard(1, 30, 0, 0, 0)
    st[1]["event_cnt"] = 2
    st[1]["phase"] = 0
    st[1]["current_player"] = 2
    st[1]["turn_actor"] = 2
    st[1]["last_draw_tile"] = 33

    leg0 = np.zeros((2, 85), dtype=np.uint8)
    for ph in s0_hand_phys + [_make_phys(8, 1)]:
        leg0[0, 35 if ph == 52 else (ph >> 2)] = 1
    leg0[0, 37] = 1
    for ph in s2_hand_phys + [_make_phys(33, 1)]:
        leg0[1, ph >> 2] = 1

    acts0 = agent.act_from_raw(raw, leg0, [0, 1], return_outcome=True)
    assert int(acts0[0]) == 37, f"Expected Riichi (37), got {acts0[0]}"
    assert agent.fallback_decisions == 0
    assert agent.last_outcome is not None
    assert agent.last_outcome["value_probs"].shape == (2, 64)
    assert torch.allclose(agent.last_outcome["value_probs"].sum(dim=-1), torch.ones(2), atol=1e-5)

    # PHASE_RIICHI_DISCARD cached shortcut -> must return 8 (9m) with 0 extra forward frames!
    f_before = agent.total_frames
    st[0]["phase"] = 1
    leg_rd = np.zeros((1, 85), dtype=np.uint8)
    leg_rd[0, 8] = 1
    acts_rd = agent.act_from_raw(raw[:1], leg_rd, [0])
    assert int(acts_rd[0]) == 8 and agent.total_frames == f_before

    # Multi-meld replay -> TSUMO (81)
    st[0]["scores"][0] = 24000
    st[0]["kyotaku"] = 1
    st[0]["riichi"][0] = 2
    st[0]["events"][0] = _pack_discard(0, 8, 0, 1, 1)
    st[0]["events"][1] = _pack_discard(1, 31, 0, 0, 0)
    st[0]["events"][2] = _pack_meld(2, 5, 10, 10, 0, 0, 0)
    st[0]["events"][3] = _pack_dora(10)
    st[0]["events"][4] = _pack_discard(2, 0, 0, 0, 0)
    st[0]["events"][5] = _pack_meld(3, 1, 0, 0, 3, 0, 0)
    st[0]["events"][6] = _pack_discard(3, 32, 0, 0, 0)
    st[0]["event_cnt"] = 7
    st[0]["dora_cnt"] = 2
    st[0]["phase"] = 0
    st[0]["current_player"] = 0
    st[0]["turn_actor"] = 0
    st[0]["last_draw_tile"] = 22
    leg_win = np.zeros((1, 85), dtype=np.uint8)
    leg_win[0, 22] = 1
    leg_win[0, 81] = 1
    acts_win = agent.act_from_raw(raw[:1], leg_win, [0])
    assert int(acts_win[0]) == 81 and agent.fallback_decisions == 0

    # Round transition automatic KV-cache reset
    st[0]["round_seq"] = 1
    st[0]["kyoku"] = 1
    st[0]["dealer"] = 1
    st[0]["scores"][:] = [32000, 22000, 23000, 23000]
    st[0]["riichi"][:] = 0
    st[0]["kyotaku"] = 0
    st[0]["event_cnt"] = 1
    st[0]["dora_cnt"] = 1
    st[0]["events"][0] = _pack_discard(1, 27, 0, 1, 0)
    for k, ph in enumerate(s0_hand_phys):
        st[0]["wall"][14 + 3 * 13 + k] = ph
    st[0]["phase"] = 3
    st[0]["current_player"] = 0
    st[0]["turn_actor"] = 1
    leg_pon = np.zeros((1, 85), dtype=np.uint8)
    leg_pon[0, 44] = 1
    leg_pon[0, 84] = 1
    acts_r1 = agent.act_from_raw(raw[:1], leg_pon, [0])
    assert int(acts_r1[0]) in (44, 84) and agent.fallback_decisions == 0
    tr0 = agent._get_cpu_syncer().streams[(0, 0)]
    assert int(agent.ring.pos[tr0.ring_idx].item()) == 2
    print(f"  PASS! Riichi->shortcut->multi-meld->Tsumo->round-reset all verified (fallbacks=0, frames={agent.total_frames}).")


def test_3_optional_reference_parity(ref_so_path: str) -> None:
    print(f"\n=== 3. Optional 0-Diff Parity Audit vs Reference ({ref_so_path}) ===")
    native = get_native_cpu_lib()
    ref_so = ctypes.CDLL(ref_so_path)
    ref_so.mikiri_riichi_private_distances.argtypes = [
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint16),
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint64),
    ]
    rng = random.Random(202612)
    for trial in range(100):
        n_melds = rng.choice([0, 0, 1, 2])
        hand_sz = 13 - 3 * n_melds + rng.choice([0, 1])
        rem = [4] * 34
        melds = [65535] * 4
        for m in range(n_melds):
            t = rng.randint(0, 33)
            if rem[t] >= 3:
                rem[t] -= 3
                melds[m] = (75 & 127) | ((t & 63) << 7) | (1 << 13)
            else:
                n_melds = m
                hand_sz = 13 - 3 * n_melds + 1
                break
        pool = [t for t in range(34) for _ in range(rem[t])]
        h34 = np.zeros((34,), dtype=np.int32)
        for t in rng.sample(pool, hand_sz):
            h34[t] += 1
        m4 = np.array(melds, dtype=np.uint16)
        sw, rw = rng.randint(0, 3), rng.randint(0, 3)
        ts1, sy1, wm1 = np.zeros((34, 16), dtype=np.int8), np.zeros((16,), dtype=np.int8), np.zeros((35,), dtype=np.uint64)
        ts2, sy2, wm2 = np.zeros((34, 16), dtype=np.int8), np.zeros((16,), dtype=np.int8), np.zeros((35,), dtype=np.uint64)
        native.miai_native_compute_dp(
            h34.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), m4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            n_melds, sw, rw,
            ts1.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), sy1.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), wm1.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        rc = ref_so.mikiri_riichi_private_distances(
            h34.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)), m4.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            n_melds, sw, rw, 0,
            ts2.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), sy2.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)), wm2.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        )
        assert rc == 0 and np.array_equal(ts1, ts2) and np.array_equal(sy1, sy2) and np.array_equal(wm1, wm2)
    print("  PASS! 100/100 randomized DP hands exact 0-diff vs reference library.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--verify-ref", type=str, default="", help="Optional path to reference libmikiri_c.so")
    args = p.parse_args()
    test_1_layout_and_action_mapping()
    test_2_native_standalone_multi_round_agent()
    if args.verify_ref:
        test_3_optional_reference_parity(args.verify_ref)
    print("\nALL NATIVE MIAI TESTS PASSED (0 GPU, 0 EXTERNAL DEPENDENCIES)!")

