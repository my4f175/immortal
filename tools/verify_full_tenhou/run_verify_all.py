"""GPU-Batched Full Tenhou Phoenix Verifier (16-core C++ OpenMP parser + RTX 4090 CUDA replay kernel)."""
from __future__ import annotations

import ctypes
import glob
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np
import torch

from immortal.cuda.runtime import load_cu_file
from immortal.env.immortal_env import _get_sim_runtime

ROOT = pathlib.Path("/root/immortal")
CSRC = ROOT / "immortal/cuda/csrc"
VDIR = ROOT / "tools/verify_full_tenhou"
SO_PATH = VDIR / "_mjai_parser.so"
CPP_PATH = VDIR / "mjai_parser.cpp"

MAX_CMDS = 160
GPU_BATCH = 8192

ERR_NAMES = {
    1: "ACTOR_MISMATCH",
    2: "ILLEGAL_TURN_ACT",
    3: "ILLEGAL_RESP_ACT",
    4: "MISSED_RESPONSE",
    5: "PREMATURE_GAME_OVER",
    6: "END_STATE_MISMATCH",
    7: "EXPECTED_GAME_OVER",
    8: "FINAL_SCORE_MISMATCH",
}


def load_parser_lib():
    if not SO_PATH.exists() or CPP_PATH.stat().st_mtime > SO_PATH.stat().st_mtime:
        cmd = [
            "g++", "-O3", "-shared", "-fPIC", "-fopenmp", "-std=c++17",
            "-I/root/anaconda3/include",
            str(CPP_PATH),
            "-L/root/anaconda3/lib", "-Wl,-rpath,/root/anaconda3/lib", "-lzstd",
            "-o", str(SO_PATH),
        ]
        print("Compiling _mjai_parser.so:", " ".join(cmd), flush=True)
        subprocess.check_call(cmd)
    lib = ctypes.CDLL(str(SO_PATH))
    lib.tar_open.argtypes = [ctypes.c_char_p]
    lib.tar_open.restype = ctypes.c_void_p
    lib.tar_close.argtypes = [ctypes.c_void_p]
    lib.tar_next_chunk.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
    lib.tar_next_chunk.restype = ctypes.c_int
    lib.tar_copy_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.tar_get_game_name.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.tar_get_game_name.restype = ctypes.c_char_p
    lib.tar_get_game_text.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.tar_get_game_text.restype = ctypes.c_int
    return lib


def verify_tars(tar_paths: list[str], err_out_path: str, max_saved_errs: int = 200) -> int:
    lib = load_parser_lib()
    _, tables, state_bytes = _get_sim_runtime()
    sk, hk, sv, hv = tables

    rv_mod = load_cu_file(
        CSRC / "replay_verify.cu",
        header_files=[CSRC / "shanten.cuh", CSRC / "agari.cuh", CSRC / "state.cuh", CSRC / "legal.cuh", CSRC / "sim.cu"],
    )
    k_verify = rv_mod.kernel("replay_verify_batch_kernel", "p" * 13 + "i")

    # Reusable GPU buffers for up to GPU_BATCH rounds per launch
    states_gpu = torch.empty((GPU_BATCH, state_bytes), dtype=torch.uint8, device="cuda")
    err_code_gpu = torch.empty((GPU_BATCH,), dtype=torch.int32, device="cuda")
    err_info_gpu = torch.empty((GPU_BATCH,), dtype=torch.int32, device="cuda")
    actual_gpu = torch.empty((GPU_BATCH, 8), dtype=torch.int32, device="cuda")
    steps_gpu = torch.empty((GPU_BATCH,), dtype=torch.int32, device="cuda")

    err_file = open(err_out_path, "w", encoding="utf-8")
    raw_buf = ctypes.create_string_buffer(2 * 1024 * 1024)

    grand_games = 0
    grand_rounds = 0
    grand_steps = 0
    grand_errs = 0
    saved_errs = 0
    t_grand = time.perf_counter()

    for tp in tar_paths:
        t0 = time.perf_counter()
        handle = lib.tar_open(tp.encode("utf-8"))
        if not handle:
            print(f"[SKIP] Cannot open {tp}", flush=True)
            continue

        y_games = 0
        y_rounds = 0
        y_steps = 0
        y_errs = 0
        err_hist: dict[str, int] = {}

        while True:
            ng_c = ctypes.c_int(0)
            R = lib.tar_next_chunk(handle, 2048, ctypes.byref(ng_c))
            if ng_c.value == 0:
                break
            y_games += ng_c.value
            if R == 0:
                continue

            walls_np = np.empty((R, 136), dtype=np.uint8)
            init_np = np.empty((R, 8), dtype=np.int32)
            exp_np = np.empty((R, 8), dtype=np.int32)
            cmds_np = np.empty((R, MAX_CMDS), dtype=np.uint64)
            gidx_np = np.empty((R,), dtype=np.int32)
            ridx_np = np.empty((R,), dtype=np.int32)

            lib.tar_copy_chunk(
                handle,
                walls_np.ctypes.data,
                init_np.ctypes.data,
                exp_np.ctypes.data,
                cmds_np.ctypes.data,
                gidx_np.ctypes.data,
                ridx_np.ctypes.data,
            )

            # Dispatch to RTX 4090 in slices of GPU_BATCH
            for off in range(0, R, GPU_BATCH):
                B = min(GPU_BATCH, R - off)
                w_g = torch.from_numpy(walls_np[off : off + B]).cuda(non_blocking=True)
                im_g = torch.from_numpy(init_np[off : off + B]).cuda(non_blocking=True)
                ee_g = torch.from_numpy(exp_np[off : off + B]).cuda(non_blocking=True)
                # View uint64 as int64 for PyTorch
                cm_g = torch.from_numpy(cmds_np[off : off + B].view(np.int64)).cuda(non_blocking=True)

                grid = (B + 127) // 128
                k_verify(
                    grid, 128,
                    states_gpu, w_g, im_g, ee_g, cm_g,
                    sk, hk, sv, hv,
                    err_code_gpu, err_info_gpu, actual_gpu, steps_gpu,
                    B,
                )

                ec_slice = err_code_gpu[:B]
                y_steps += int(steps_gpu[:B].sum().item())
                if bool((ec_slice != 0).any().item()):
                    bad_idx = (ec_slice != 0).nonzero(as_tuple=False).flatten().cpu().tolist()
                    ec_cpu = ec_slice.cpu().tolist()
                    ei_cpu = err_info_gpu[:B].cpu().tolist()
                    act_cpu = actual_gpu[:B].cpu().tolist()
                    for bi in bad_idx:
                        ri_global = off + bi
                        code = ec_cpu[bi]
                        cname = ERR_NAMES.get(code, f"ERR_{code}")
                        err_hist[cname] = err_hist.get(cname, 0) + 1
                        y_errs += 1
                        if saved_errs < max_saved_errs:
                            gi = int(gidx_np[ri_global])
                            r_i = int(ridx_np[ri_global])
                            gname = lib.tar_get_game_name(handle, gi).decode("utf-8", errors="replace")
                            nlen = lib.tar_get_game_text(handle, gi, raw_buf, len(raw_buf))
                            raw_txt = raw_buf.raw[:nlen].decode("utf-8", errors="replace")
                            rec = {
                                "tar": os.path.basename(tp),
                                "game": gname,
                                "round_idx": r_i,
                                "err_code": code,
                                "err_name": cname,
                                "err_info": ei_cpu[bi],
                                "init_meta": init_np[ri_global].tolist(),
                                "exp_end": exp_np[ri_global].tolist(),
                                "actual_end": act_cpu[bi],
                                "raw_mjai": raw_txt,
                            }
                            err_file.write(json.dumps(rec, separators=(",", ":")) + "\n")
                            err_file.flush()
                            saved_errs += 1
                            if saved_errs <= 20:
                                print(
                                    f"    [BUG #{saved_errs}] {os.path.basename(tp)} {gname} R{r_i}: "
                                    f"{cname} (info=0x{ei_cpu[bi]:x}) exp={exp_np[ri_global].tolist()} got={act_cpu[bi]}",
                                    flush=True,
                                )
            y_rounds += R

        lib.tar_close(handle)
        dt = time.perf_counter() - t0
        grand_games += y_games
        grand_rounds += y_rounds
        grand_steps += y_steps
        grand_errs += y_errs
        status = "PASS 100.0000%" if y_errs == 0 else f"ERRS={y_errs} {err_hist}"
        print(
            f"[YEAR] {os.path.basename(tp):24s} | games={y_games:7,d} | rounds={y_rounds:9,d} | "
            f"steps={y_steps:11,d} | {dt:5.1f}s ({y_rounds/max(dt,0.01):7,.0f} r/s) | {status}",
            flush=True,
        )

    err_file.close()
    dt_all = time.perf_counter() - t_grand
    print(
        f"\n================ GRAND TOTAL ({dt_all:.1f}s) ================\n"
        f"Games : {grand_games:,}\n"
        f"Rounds: {grand_rounds:,} ({grand_rounds/max(dt_all,0.01):,.0f} rounds/sec)\n"
        f"Steps : {grand_steps:,} ({grand_steps/max(dt_all,0.01)/1e6:.2f}M steps/sec)\n"
        f"Errors: {grand_errs:,} (saved first {saved_errs} full games to {err_out_path})",
        flush=True,
    )
    return grand_errs


if __name__ == "__main__":
    args = sys.argv[1:]
    err_log = "/root/immortal/runs/verify/full_errors.jsonl"
    paths = []
    for a in args:
        if a.startswith("--err-log="):
            err_log = a.split("=", 1)[1]
        else:
            paths.append(a)
    if not paths:
        paths = sorted(glob.glob("/root/immortal/runs/verify/tenhou_full/tenhou-houou-*.tar"))
    rc = verify_tars(paths, err_log)
    sys.exit(0 if rc == 0 else 1)
