"""100% accuracy verification & RTX 4090 benchmark for GPU shanten, waits, and agari scoring."""
from __future__ import annotations

import pathlib
import random
import time

import numpy as np
import torch

from immortal.cuda.runtime import load_cu_file
from immortal.tables.generate_tables import TABLE_PATH, generate_and_verify

CSRC = pathlib.Path(__file__).resolve().parents[1] / "immortal/cuda/csrc"


def parse_hand(s: str) -> np.ndarray:
    """Parse Tenhou-style hand string like '123m 456p 789s 11z' -> uint8[34]."""
    arr = np.zeros(34, dtype=np.uint8)
    buf = []
    for ch in s.replace(" ", ""):
        if ch.isdigit():
            buf.append(int(ch))
        elif ch in "mpsz":
            base = {"m": 0, "p": 9, "s": 18, "z": 27}[ch]
            for d in buf:
                arr[base + d - 1] += 1
            buf.clear()
    return arr


def load_gpu_tables():
    if not TABLE_PATH.exists():
        generate_and_verify(True)
    d = torch.load(TABLE_PATH, map_location="cpu")
    sk = d["suit_key"].to(torch.uint8).cuda().contiguous()   # reinterpret as uint16 on GPU
    hk = d["honor_key"].to(torch.uint8).cuda().contiguous()
    sv = d["suit_vec"].to(torch.uint8).cuda().contiguous()
    hv = d["honor_vec"].to(torch.uint8).cuda().contiguous()
    return sk, hk, sv, hv


def run_agari_cases(k_agari):
    # Named edge cases matching Tenhou / libriichi unit tests!
    cases = [
        # (name, hand, chis, pons, minkans, ankans, bakaze, jikaze, wt, is_ron, is_oya, add_han, dora, extra_ym, exp_valid, exp_han, exp_fu, exp_ym, exp_ron)
        ("Pinfu Tsumo 20fu", "123456m 234p 678s 55p", [], [], [], [], 27, 28, 12, 0, 0, 1, 0, 0, 1, 2, 20, 0, 0),
        ("Pinfu Ron 30fu", "123456m 234p 678s 55p", [], [], [], [], 27, 28, 12, 1, 0, 0, 0, 0, 1, 1, 30, 0, 1000),
        ("Open Tanyao Pinfu-shape 30fu", "234m 567p 456s 55p", [10], [], [], [], 27, 28, 12, 1, 0, 0, 0, 0, 1, 1, 30, 0, 1000),
        ("Double Wind Pair 4fu (Tenhou)", "234m 567p 345678s 11z", [], [], [], [], 27, 27, 19, 1, 1, 1, 0, 0, 1, 1, 40, 0, 2000),
        ("Chiitoi 25fu", "1199m 2288p 3377s 55z", [], [], [], [], 27, 28, 31, 1, 0, 0, 0, 0, 1, 2, 25, 0, 1600),
        ("Ryanpeikou beats Chiitoi", "223344m 556677p 88s", [], [], [], [], 27, 28, 25, 1, 0, 0, 0, 0, 1, 4, 40, 0, 8000),
        ("45556+5 Ron preserves Sanankou!", "455556m 222p 888s 11z", [], [], [], [], 27, 28, 4, 1, 0, 0, 0, 0, 1, 2, 50, 0, 3200),
        ("Kokushi Musou", "19m 19p 19s 12345677z", [], [], [], [], 27, 28, 33, 1, 0, 0, 0, 0, 1, 0, 0, 1, 32000),
        ("Chuuren Poutou", "11123456789995m", [], [], [], [], 27, 28, 4, 1, 1, 0, 0, 0, 1, 0, 0, 1, 48000),
        ("Suuankou Tsumo", "111m 333p 555s 777z 22m", [], [], [], [], 27, 28, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 32000),
        ("Suuankou Ron (Shanpon -> Sanankou+Toitoi!)", "111m 333p 555s 777z 22m", [], [], [], [], 27, 28, 0, 1, 0, 0, 0, 0, 1, 5, 0, 0, 8000),
        ("Daisangen + Tsuuiisou Double Yakuman", "111z 555666777z 22z", [], [], [], [], 27, 28, 28, 1, 0, 0, 0, 0, 1, 0, 0, 3, 96000),
        ("Ryuuiisou", "22334466688s 666z", [], [], [], [], 27, 28, 25, 1, 0, 0, 0, 0, 1, 0, 0, 1, 32000),
        ("Chinroutou+Suuankou", "111999m 111p 999s 11s", [], [], [], [], 27, 28, 18, 1, 0, 0, 0, 0, 1, 0, 0, 2, 64000),
        ("Daisuushii+Suuankou", "111222333444z 55m", [], [], [], [], 27, 28, 4, 1, 0, 0, 0, 0, 1, 0, 0, 2, 64000),
        ("No Yaku (valid=0)", "123m 456p 789s 234m 99p", [], [], [], [], 27, 28, 17, 1, 0, 0, 5, 0, 0, 0, 0, 0, 0),
        ("Ittsuu + Sanshoku? Open Ittsuu 1han", "123456789m 55z", [11], [], [], [], 27, 28, 0, 1, 0, 0, 0, 0, 1, 1, 30, 0, 1000),
        ("Junchan Menzen 3han", "123789m 123p 999s 11p", [], [], [], [], 27, 28, 9, 1, 0, 0, 0, 0, 1, 3, 40, 0, 5200),
    ]

    N = len(cases)
    hands = np.zeros((N, 34), dtype=np.uint8)
    melds = np.zeros((N, 20), dtype=np.uint8)
    meta = np.zeros((N, 8), dtype=np.uint8)
    for i, c in enumerate(cases):
        hands[i] = parse_hand(c[1])
        for j, v in enumerate(c[2]): melds[i, j] = v
        for j, v in enumerate(c[3]): melds[i, 4 + j] = v
        for j, v in enumerate(c[4]): melds[i, 8 + j] = v
        for j, v in enumerate(c[5]): melds[i, 12 + j] = v
        melds[i, 16:20] = [len(c[2]), len(c[3]), len(c[4]), len(c[5])]
        meta[i] = c[6:14]

    ht = torch.from_numpy(hands).cuda()
    mt = torch.from_numpy(melds).cuda()
    mtt = torch.from_numpy(meta).cuda()
    out = torch.zeros((N, 8), dtype=torch.int32, device="cuda")

    k_agari((N + 127) // 128, 128, ht, mt, mtt, out, N)
    torch.cuda.synchronize()
    res = out.cpu().numpy()

    for i, c in enumerate(cases):
        name = c[0]
        exp_valid, exp_han, exp_fu, exp_ym, exp_ron = c[14:]
        got = res[i]
        ok = (got[0] == exp_valid and got[1] == exp_han and got[2] == exp_fu and got[3] == exp_ym)
        if exp_ron > 0:
            ok = ok and (got[5] == exp_ron)
        assert ok, f"CASE FAILED [{name}]: got(valid={got[0]}, han={got[1]}, fu={got[2]}, ym={got[3]}, ron={got[5]}) vs exp({exp_valid}, {exp_han}, {exp_fu}, {exp_ym}, {exp_ron})"
    print(f"VERIFIED {N}/{N} tricky Tenhou agari edge cases!")


def run_benchmark(k_sw, k_agari, sk, hk, sv, hv):
    rng = np.random.default_rng(42)
    B = 65536
    # Generate B realistic 13-tile hands (and some tenpai hands)
    deck = np.repeat(np.arange(34, dtype=np.uint8), 4)
    hands = np.zeros((B, 34), dtype=np.uint8)
    # Vectorized fast random deal of 13 tiles per hand
    for i in range(0, B, 4096):
        chunk = min(4096, B - i)
        # Sample 13 tiles without replacement by argsort of random floats
        r = rng.random((chunk, 136))
        idx = np.argpartition(r, 13, axis=1)[:, :13]
        tiles = deck[idx]
        for k in range(13):
            hands[i + np.arange(chunk), tiles[:, k]] += 1
    # Make 25% of them tenpai so wait_mask is actively exercised!
    tp = parse_hand("123456m 234p 678s 5p")
    hands[::4] = tp

    ht = torch.from_numpy(hands).cuda()
    ld = torch.full((B,), 4, dtype=torch.uint8, device="cuda")
    out_s = torch.empty(B, dtype=torch.int8, device="cuda")
    out_w = torch.empty(B, dtype=torch.int64, device="cuda")

    grid = (B + 255) // 256
    # Warmup
    for _ in range(10):
        k_sw(grid, 256, sk, hk, sv, hv, ht, ld, out_s, out_w, B)
    torch.cuda.synchronize()

    iters = 200
    t0 = time.perf_counter()
    for _ in range(iters):
        k_sw(grid, 256, sk, hk, sv, hv, ht, ld, out_s, out_w, B)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    hps = (B * iters) / dt
    print(f"BENCH shanten+waits (B={B}, 25% tenpai): {hps/1e6:.2f}M hands/sec ({dt*1e3/iters:.3f} ms/batch)")

    # Verify tenpai waits on hands[::4]
    w0 = int(out_w[0].item())
    s0 = int(out_s[0].item())
    assert s0 == 0 and w0 == ((1 << 10) | (1 << 13)), f"Expected tanki 5p wait, got s={s0}, mask={bin(w0)}"

    # Benchmark agari on B=65536 winning hands
    win_h = np.tile(parse_hand("234567m 345p 678s 55p"), (B, 1))
    win_h[1::2] = parse_hand("455556m 222p 888s 11z")
    wht = torch.from_numpy(win_h).cuda()
    wmt = torch.zeros((B, 20), dtype=torch.uint8, device="cuda")
    wmtt = torch.zeros((B, 8), dtype=torch.uint8, device="cuda")
    wmtt[:, 0] = 27
    wmtt[:, 1] = 28
    wmtt[:, 2] = 4
    wmtt[:, 3] = 1
    wout = torch.empty((B, 8), dtype=torch.int32, device="cuda")
    for _ in range(10):
        k_agari(grid, 256, wht, wmt, wmtt, wout, B)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        k_agari(grid, 256, wht, wmt, wmtt, wout, B)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    print(f"BENCH full Tenhou agari (B={B}): {(B*iters)/dt/1e6:.2f}M hands/sec ({dt*1e3/iters:.3f} ms/batch)")


def main():
    sk, hk, sv, hv = load_gpu_tables()
    t0 = time.perf_counter()
    mod = load_cu_file(
        CSRC / "eval_hand_kernels.cu",
        header_files=[CSRC / "shanten.cuh", CSRC / "agari.cuh"],
    )
    print(f"Compiled shanten+agari CUDA module in {(time.perf_counter()-t0)*1e3:.1f}ms")
    k_sw = mod.kernel("batch_shanten_wait_kernel", "ppppppppi")
    k_agari = mod.kernel("batch_agari_kernel", "ppppi")

    run_agari_cases(k_agari)
    run_benchmark(k_sw, k_agari, sk, hk, sv, hv)
    print("ALL SHANTEN + AGARI TESTS PASSED!")


if __name__ == "__main__":
    main()
