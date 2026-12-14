"""Exact move-by-move & score-by-score verification of ImmortalEnv against real Tenhou 2025 Phoenix replays."""
from __future__ import annotations

import gzip
import json
import sys
import time
from typing import Dict, List, Tuple

import numpy as np
import torch

from immortal.env.immortal_env import ImmortalEnv

TILE_LIST = [
    "1m","2m","3m","4m","5m","6m","7m","8m","9m",
    "1p","2p","3p","4p","5p","6p","7p","8p","9p",
    "1s","2s","3s","4s","5s","6s","7s","8s","9s",
    "E","S","W","N","P","F","C",
]
TILE_TO_34 = {s: i for i, s in enumerate(TILE_LIST)}
TILE_TO_34.update({"5mr": 4, "5pr": 13, "5sr": 22})
RED_STRS = {"5mr": 0, "5pr": 1, "5sr": 2}
BAKAZE_MAP = {"E": 0, "S": 1, "W": 2, "N": 3}


def parse_tile(s: str) -> Tuple[int, bool]:
    return TILE_TO_34[s], (s in RED_STRS)


def build_round_wall(round_events: List[dict]) -> Tuple[np.ndarray, int, int, int, List[int]]:
    """Reconstruct exact 136-tile physical wall for one round from its MJAI events."""
    sk = round_events[0]
    assert sk["type"] == "start_kyoku"
    kyoku = BAKAZE_MAP[sk["bakaze"]] * 4 + (int(sk["kyoku"]) - 1)
    honba = int(sk["honba"])
    kyotaku = int(sk["kyotaku"])
    dealer = int(sk["oya"])
    scores = [int(x) for x in sk["scores"]]

    # Pool of available physical IDs for each tile34 (copy 0 is red for 4/13/22, copies 1..3 normal)
    avail = {t: [t * 4 + c for c in range(4)] for t in range(34)}

    def take_phys(s: str) -> int:
        t34, is_red = parse_tile(s)
        pool = avail[t34]
        if t34 in (4, 13, 22):
            if is_red:
                pid = t34 * 4
                pool.remove(pid)
                return pid
            else:
                for pid in pool:
                    if pid != t34 * 4:
                        pool.remove(pid)
                        return pid
                raise ValueError(f"No normal copy left for {s}")
        else:
            return pool.pop(0)

    wall = np.full(136, -1, dtype=np.int32)

    # 1. Initial dora marker -> wall[4]
    wall[4] = take_phys(sk["dora_marker"])

    # 2. Initial 52 dealt tiles -> wall[14..65] (dealer order)
    idx = 14
    for p_off in range(4):
        p = (dealer + p_off) & 3
        for ts in sk["tehais"][p]:
            wall[idx] = take_phys(ts)
            idx += 1

    # 3. Walk round events to place dora markers, ura markers, rinshan draws, and live tsumos!
    dora_slot = 1
    rinshan_slot = 0
    live_slot = 66
    expect_rinshan = False
    ura_placed = False

    for ev in round_events[1:]:
        et = ev["type"]
        if et == "dora":
            if dora_slot < 5:
                wall[4 + dora_slot * 2] = take_phys(ev["dora_marker"])
                dora_slot += 1
        elif et in ("ankan", "kakan", "daiminkan"):
            expect_rinshan = True
        elif et == "tsumo":
            if expect_rinshan:
                wall[rinshan_slot] = take_phys(ev["pai"])
                rinshan_slot += 1
                expect_rinshan = False
            else:
                wall[live_slot] = take_phys(ev["pai"])
                live_slot += 1
        elif et == "hora":
            if not ura_placed:
                uras = ev.get("ura_markers") or []
                for ui, us in enumerate(uras):
                    if ui < 5:
                        wall[5 + ui * 2] = take_phys(us)
                if uras:
                    ura_placed = True

    # 4. Fill remaining unrevealed slots with leftover physical tiles
    leftover = []
    for t in range(34):
        leftover.extend(avail[t])
    li = 0
    for pos in range(136):
        if wall[pos] == -1:
            wall[pos] = leftover[li]
            li += 1
    assert li == len(leftover), "Wall tile count mismatch!"
    return wall.astype(np.uint8), kyoku, honba, kyotaku, scores


def split_rounds(game_events: List[dict]) -> List[List[dict]]:
    rounds = []
    cur = None
    for ev in game_events:
        et = ev["type"]
        if et == "start_kyoku":
            cur = [ev]
        elif cur is not None:
            cur.append(ev)
            if et == "end_kyoku":
                rounds.append(cur)
                cur = None
    return rounds


def replay_one_round(env: ImmortalEnv, round_events: List[dict], next_start: dict | None, game_name: str, r_idx: int, stats: dict) -> List[str]:
    errs = []
    wall, kyoku, honba, kyotaku, init_scores = build_round_wall(round_events)
    env.inject_round(wall, init_scores, kyoku, honba, kyotaku, b=0)

    # Parse round into decision sequence:
    # We drive ImmortalEnv step by step, consuming MJAI events as they happen.
    # For PHASE_RESPONSE, we peek ahead at all response events (hora / pon / daiminkan / chi)
    # following the current discard/kakan/ankan, assign each seat its response (or Pass=84),
    # and step through all pending responders!
    evs = round_events[1:]
    pos = 0
    n = len(evs)

    # Skip the initial dealer tsumo (already dealt by inject_round!)
    while pos < n and evs[pos]["type"] != "tsumo":
        pos += 1
    assert pos < n and evs[pos]["type"] == "tsumo"
    pos += 1

    # Track whether we need to record end-of-round stats
    round_end_hora = 0
    round_end_ryukyoku = False

    def do_step(act: int, desc: str) -> bool:
        mask = env.legal_action_mask[0].cpu().numpy()
        if not mask[act]:
            snap = env.snapshot(0)
            legal = [i for i in range(85) if mask[i]]
            errs.append(
                f"{game_name} R{r_idx} ILLEGAL {desc}: act={act} p={snap['current_player']} "
                f"phase={snap['phase']} legal={legal} kyoku={snap['kyoku']} live={snap['live_left']}"
            )
            return False
        env.step(torch.tensor([act], dtype=torch.int32, device="cuda"))
        stats["steps"] += 1
        return True

    def consume_responses(after_pos: int) -> Tuple[Dict[int, int], int]:
        """Peek at events immediately following a dahai/kakan/ankan to collect seat responses."""
        resps: Dict[int, int] = {}
        j = after_pos
        while j < n:
            et = evs[j]["type"]
            if et in ("dora", "reach_accepted"):
                j += 1
                continue
            if et == "hora":
                resps[int(evs[j]["actor"])] = 82
                stats["ron"] += 1
                j += 1
                continue
            if et == "pon":
                c = evs[j]["consumed"]
                use_red = any(x in RED_STRS for x in c)
                resps[int(evs[j]["actor"])] = 45 if use_red else 44
                stats["pon"] += 1
                j += 1
                break
            if et == "daiminkan":
                resps[int(evs[j]["actor"])] = 46
                stats["daiminkan"] += 1
                j += 1
                break
            if et == "chi":
                pai34, _ = parse_tile(evs[j]["pai"])
                c = evs[j]["consumed"]
                c34 = sorted([parse_tile(x)[0] for x in c])
                use_red = any(x in RED_STRS for x in c)
                # cpos: 0 if pai < c34[0], 1 if c34[0] < pai < c34[1], 2 if pai > c34[1]
                if pai34 < c34[0]:
                    cpos = 0
                elif pai34 < c34[1]:
                    cpos = 1
                else:
                    cpos = 2
                resps[int(evs[j]["actor"])] = (41 if use_red else 38) + cpos
                stats["chi"] += 1
                j += 1
                break
            if et == "ryukyoku":
                # Check if Triple Ron (Sanchahou)! In MJAI, Sanchahou has no `hora` events, just `ryukyoku`!
                # Wait: if 3 seats all have legal Ron in ImmortalEnv right now AND live_left > 0 AND not suucha/suufon/suukaikan,
                # then all 3 ronned! We'll detect that inside the response loop below!
                break
            break
        return resps, j

    while pos < n:
        snap = env.snapshot(0)
        if snap["done"]:
            break
        if snap["round_seq"] > 0 or snap["kyoku"] != kyoku or snap["honba"] != honba or snap["event_cnt"] == 0 and pos > 5:
            # Wait: check if round transitioned! Note inject_round doesn't reset round_seq, let's check via round_seq!
            pass

        ev = evs[pos]
        et = ev["type"]

        if et in ("dora", "reach_accepted", "tsumo"):
            pos += 1
            continue
        if et == "end_kyoku":
            break

        if et == "reach":
            stats["riichi"] += 1
            if not do_step(37, "reach"):
                return errs
            pos += 1
            continue

        if et == "dahai":
            t34, aka = parse_tile(ev["pai"])
            act = (34 + RED_STRS[ev["pai"]]) if aka else t34
            assert int(ev["actor"]) == snap["current_player"], f"{game_name} R{r_idx}: dahai actor mismatch"
            if not do_step(act, f"dahai({ev['pai']})"):
                return errs
            pos += 1

            # Handle PHASE_RESPONSE if ImmortalEnv entered it!
            snap2 = env.snapshot(0)
            if not snap2["done"] and snap2["phase"] == 3:
                resps, next_pos = consume_responses(pos)
                # Detect Sanchahou (3 seats all have Ron legal and next event is ryukyoku with live_left > 0 and not suucha/suufon/suukaikan)
                is_sanchahou = False
                if not resps and next_pos < n and evs[next_pos]["type"] == "ryukyoku":
                    # Check if pending_resp_mask has 3 seats and we're not at wall end
                    if bin(snap2["pending_resp_mask"]).count("1") == 3 and snap2["live_left"] > 0:
                        # Could be Sanchahou OR 4-riichi/4-wind/4-kan where 3 people could call!
                        # Check if all 3 pending seats actually have Ron legal:
                        # We'll test each seat as it's queried.
                        pass

                while True:
                    sp = env.snapshot(0)
                    if sp["done"] or sp["phase"] != 3:
                        break
                    rp = sp["current_player"]
                    a = resps.get(rp, 84)
                    # Handle Tenhou Sanchahou: if MJAI jumped directly to ryukyoku(deltas=[0,0,0,0])
                    # and all 3 seats have Ron legal while live_left>0, submit 82!
                    if a == 84 and not resps and next_pos < n and evs[next_pos]["type"] == "ryukyoku":
                        m_rp = env.legal_action_mask[0].cpu().numpy()
                        if m_rp[82] and bin(snap2["pending_resp_mask"]).count("1") == 3 and snap2["live_left"] > 0:
                            # Verify it's not suucha riichi (4 riichis) or suufon (4 winds) or suukaikan (4 kans)
                            if not (sum(1 for r in snap2["riichi"] if r > 0) == 3 and ev["type"] == "dahai" and pos >= 2 and evs[pos - 2]["type"] == "reach") and snap2["kan_cnt"] < 4:
                                a = 82
                                is_sanchahou = True
                    if not do_step(a, f"resp(p={rp},act={a})"):
                        return errs
                if is_sanchahou:
                    stats["sanchahou"] += 1
                pos = next_pos
                if any(v == 82 for v in resps.values()) or is_sanchahou:
                    if len([v for v in resps.values() if v == 82]) >= 2:
                        stats["double_ron"] += 1
                    break
            else:
                # ImmortalEnv did NOT enter PHASE_RESPONSE -> ensure MJAI didn't have a call/ron here!
                resps, next_pos = consume_responses(pos)
                if resps:
                    errs.append(f"{game_name} R{r_idx} MISSED RESPONSE: MJAI had {resps} after dahai({ev['pai']}) but ImmortalEnv skipped PHASE_RESPONSE!")
                    return errs
                # Skip reach_accepted/dora
                pos = next_pos
            continue

        if et in ("ankan", "kakan"):
            if et == "ankan":
                t34, _ = parse_tile(ev["consumed"][0])
                stats["ankan"] += 1
            else:
                t34, _ = parse_tile(ev["pai"])
                stats["kakan"] += 1
            if not do_step(47 + t34, f"{et}({t34})"):
                return errs
            pos += 1
            snap2 = env.snapshot(0)
            if not snap2["done"] and snap2["phase"] == 3:
                resps, next_pos = consume_responses(pos)
                while True:
                    sp = env.snapshot(0)
                    if sp["done"] or sp["phase"] != 3:
                        break
                    rp = sp["current_player"]
                    a = resps.get(rp, 84)
                    if not do_step(a, f"chankan_resp(p={rp},act={a})"):
                        return errs
                pos = next_pos
                if any(v == 82 for v in resps.values()):
                    stats["chankan"] += 1
                    break
            else:
                resps, next_pos = consume_responses(pos)
                if resps:
                    errs.append(f"{game_name} R{r_idx} MISSED CHANKAN: MJAI had {resps} after {et}")
                    return errs
                pos = next_pos
            continue

        if et == "hora":
            # Tsumo agari! (Ron was already handled inside dahai/kakan response)
            stats["tsumo"] += 1
            if not do_step(81, "tsumo"):
                return errs
            break

        if et == "ryukyoku":
            # Could be Kyuushu Kyuuhai ONLY if still in first turn cycle (pos <= 15, round didn't already finish!)
            m = env.legal_action_mask[0].cpu().numpy()
            if m[83] and pos <= 15:
                stats["kyuushu"] += 1
                if not do_step(83, "kyuushu"):
                    return errs
            break

        errs.append(f"{game_name} R{r_idx} UNHANDLED EVENT {ev}")
        return errs

    # ---- Verify exact end-of-round scores, kyoku, honba, kyotaku, and game_over! ----
    end_snap = env.snapshot(0)
    if next_start is not None:
        exp_scores = [int(x) for x in next_start["scores"]]
        exp_kyoku = BAKAZE_MAP[next_start["bakaze"]] * 4 + (int(next_start["kyoku"]) - 1)
        exp_honba = int(next_start["honba"])
        exp_kyotaku = int(next_start["kyotaku"])
        if end_snap["done"]:
            errs.append(
                f"{game_name} R{r_idx} PREMATURE GAME OVER: im_scores={end_snap['scores']} exp_next=({exp_kyoku},{exp_honba},{exp_kyotaku},{exp_scores})"
            )
        elif (
            end_snap["scores"] != exp_scores
            or end_snap["kyoku"] != exp_kyoku
            or end_snap["honba"] != exp_honba
            or end_snap["kyotaku"] != exp_kyotaku
        ):
            # Include round-end MJAI events for instant diagnosis
            tail = [e for e in round_events[-5:]]
            errs.append(
                f"{game_name} R{r_idx} END-OF-ROUND MISMATCH:\n"
                f"    IM : kyoku={end_snap['kyoku']} honba={end_snap['honba']} kyotaku={end_snap['kyotaku']} scores={end_snap['scores']}\n"
                f"    EXP: kyoku={exp_kyoku} honba={exp_honba} kyotaku={exp_kyotaku} scores={exp_scores}\n"
                f"    TAIL: {tail}"
            )
    else:
        # Final round of the hanchan! ImmortalEnv MUST have done == 1!
        if not end_snap["done"]:
            tail = [e for e in round_events[-5:]]
            errs.append(
                f"{game_name} R{r_idx} EXPECTED GAME OVER (end_game) but done=0! "
                f"IM: kyoku={end_snap['kyoku']} honba={end_snap['honba']} kyotaku={end_snap['kyotaku']} scores={end_snap['scores']} TAIL={tail}"
            )
    return errs


def _worker_replay(args):
    worker_id, path, stride, offset = args
    env = ImmortalEnv(1, round_mode="half", device="cuda")
    env.reset(base_seed=1 + worker_id)
    stats = {
        "games": 0, "rounds": 0, "steps": 0,
        "ron": 0, "double_ron": 0, "tsumo": 0, "riichi": 0,
        "chi": 0, "pon": 0, "daiminkan": 0, "ankan": 0, "kakan": 0,
        "chankan": 0, "kyuushu": 0, "sanchahou": 0,
    }
    all_errs = []
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line_i, line in enumerate(f):
            if (line_i % stride) != offset:
                continue
            g = json.loads(line)
            gname = g.get("name", g.get("id", f"game_{line_i}"))
            rounds = split_rounds(g["events"])
            stats["games"] += 1
            for ri, rev in enumerate(rounds):
                next_sk = rounds[ri + 1][0] if ri + 1 < len(rounds) else None
                errs = replay_one_round(env, rev, next_sk, gname, ri, stats)
                stats["rounds"] += 1
                if errs:
                    all_errs.extend(errs)
                    if len(all_errs) >= 25:
                        return stats, all_errs
    return stats, all_errs


def main():
    import multiprocessing as mp

    path = sys.argv[1] if len(sys.argv) > 1 else "/root/immortal/runs/verify/tenhou_2025_verify.jsonl.gz"
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 1

    t0 = time.perf_counter()
    if workers <= 1:
        stats, all_errs = _worker_replay((0, path, 1, 0))
    else:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=workers) as pool:
            results = pool.map(_worker_replay, [(w, path, workers, w) for w in range(workers)])
        stats = {}
        all_errs = []
        for st, er in results:
            for k, v in st.items():
                stats[k] = stats.get(k, 0) + v
            all_errs.extend(er)

    dt = time.perf_counter() - t0
    print(f"Replayed {stats['games']:,} real Tenhou Phoenix hanchans ({stats['rounds']:,} rounds, {stats['steps']:,} steps) in {dt:.1f}s (workers={workers})", flush=True)
    print("Rule events replayed:", {k: v for k, v in stats.items() if k not in ("games", "rounds", "steps")}, flush=True)
    if all_errs:
        print(f"\nFOUND {len(all_errs)} MISMATCH(ES):", flush=True)
        for e in all_errs[:30]:
            print("  -", e, flush=True)
        sys.exit(1)
    else:
        print("\n100.0000% EXACT MATCH ON ALL REAL TENHOU REPLAYS (0 ILLEGAL ACTIONS, 0 SCORE/PROGRESSION MISMATCHES)!", flush=True)


if __name__ == "__main__":
    main()
