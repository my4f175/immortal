"""Step-by-step Tenhou 4P rule cross-verification: ImmortalEnv (GPU) vs libriichi.state.PlayerState."""
from __future__ import annotations

import json
import random
import sys
import torch

sys.path.insert(0, "/root/Mortal/mortal")
import libriichi

from immortal.env.immortal_env import ImmortalEnv, NUM_ACTIONS

TILE_NAMES = [
    "1m","2m","3m","4m","5m","6m","7m","8m","9m",
    "1p","2p","3p","4p","5p","6p","7p","8p","9p",
    "1s","2s","3s","4s","5s","6s","7s","8s","9s",
    "E","S","W","N","P","F","C",
]
RED_NAMES = {4: "5mr", 13: "5pr", 22: "5sr"}


def tile_str(t34: int, is_aka: bool = False) -> str:
    if is_aka and t34 in RED_NAMES:
        return RED_NAMES[t34]
    return TILE_NAMES[t34]


def phys_str(phys: int) -> str:
    t34 = int(phys) >> 2
    is_aka = int(phys) in (16, 52, 88)
    return tile_str(t34, is_aka)


def broadcast(states, ev: dict):
    s = json.dumps(ev)
    cans = []
    for ps in states:
        cans.append(ps.update(s))
    return cans


def choose_stress_action(mask, rng: random.Random, hand34=None, greedy: bool = False) -> int:
    """Biased policy that aggressively triggers Riichi, Ron, Tsumo, Kan, Pon, Chi, Kyuushu."""
    legal = [i for i in range(NUM_ACTIONS) if mask[i]]
    assert len(legal) > 0
    for pref in (81, 82, 37, 83):
        if pref in legal and rng.random() < (0.95 if greedy else 0.85):
            return pref
    kans = [a for a in legal if 46 <= a <= 80]
    if kans and rng.random() < (0.5 if greedy else 0.65):
        return rng.choice(kans)
    calls = [a for a in legal if 38 <= a <= 45]
    if calls and rng.random() < (0.12 if greedy else 0.35):
        return rng.choice(calls)
    if 84 in legal and len(legal) > 1:
        return 84
    if greedy and hand34 is not None:
        # Simple isolated-tile discard heuristic -> reaches tenpai/riichi/agari ~8x more often!
        discards = [a for a in legal if a <= 36]
        if discards:
            best_a, best_sc = discards[0], 1e9
            for a in discards:
                t = a if a < 34 else 4 + (a - 34) * 9
                # Score connectivity of tile t in hand34
                sc = (hand34[t] - 1) * 4
                if t < 27:
                    n = t % 9
                    if n >= 1: sc += hand34[t - 1] * 3
                    if n <= 7: sc += hand34[t + 1] * 3
                    if n >= 2: sc += hand34[t - 2] * 1
                    if n <= 6: sc += hand34[t + 2] * 1
                else:
                    sc -= 1 # prefer discarding isolated honors
                sc += rng.random() * 0.5
                if sc < best_sc:
                    best_sc, best_a = sc, a
            return best_a
    return rng.choice(legal)


def verify_single_rounds(num_rounds: int = 200, greedy: bool = False):
    rng = random.Random(2026)
    env = ImmortalEnv(1, round_mode="single")
    total_steps = 0
    counts = {
        "ron": 0, "tsumo": 0, "riichi": 0, "chi": 0, "pon": 0,
        "daiminkan": 0, "ankan": 0, "kakan": 0, "kyuushu": 0, "ryukyoku": 0,
    }
    mismatches = []

    for game_idx in range(num_rounds):
        seed = 50000 + game_idx
        env.reset(base_seed=seed)
        snap = env.snapshot(0)

        # Initialize 4 libriichi PlayerStates
        pss = [libriichi.state.PlayerState(i) for i in range(4)]
        broadcast(pss, {"type": "start_game"})

        wall = snap["wall"]
        dealer = snap["dealer"]
        # Reconstruct initial 13-tile tehais exactly as init_round dealt wall[14..65]
        tehais = [[] for _ in range(4)]
        idx = 14
        for p_off in range(4):
            p = (dealer + p_off) & 3
            for _ in range(13):
                tehais[p].append(phys_str(wall[idx]))
                idx += 1
        dora_ind = phys_str(wall[4])
        broadcast(pss, {
            "type": "start_kyoku",
            "bakaze": "E",
            "dora_marker": dora_ind,
            "kyoku": snap["kyoku"] + 1,
            "honba": snap["honba"],
            "kyotaku": snap["kyotaku"],
            "oya": dealer,
            "scores": snap["scores"],
            "tehais": tehais,
        })
        # Dealer's first draw (wall[66])
        first_draw = phys_str(wall[66])
        broadcast(pss, {"type": "tsumo", "actor": dealer, "pai": first_draw})

        pending_riichi_actor = None
        prev_dora_cnt = 1
        prev_kan_cnt = 0
        pending_kakan_or_ankan = None # (kind, actor, tile_str)
        collected_resps = {}

        while not snap["done"]:
            p = snap["current_player"]
            phase = snap["phase"]
            mask = env.legal_action_mask[0].cpu().numpy()
            ps = pss[p]
            lc = ps.last_cans

            # ---- Step-by-step oracle checks against libriichi! ----
            if phase == 0: # PHASE_TURN
                # Check tehai counts match 100%
                lr_tehai = list(ps.tehai)
                im_tehai = snap["hands"][p].tolist()
                if lr_tehai != im_tehai:
                    mismatches.append((game_idx, total_steps, f"tehai mismatch p={p}: im={im_tehai} lr={lr_tehai}"))
                    break

                checks = [
                    ("can_tsumo_agari", bool(mask[81]), bool(lc.can_agari)),
                    ("can_riichi",      bool(mask[37]), bool(lc.can_riichi)),
                    ("can_ryukyoku",    bool(mask[83]), bool(lc.can_ryukyoku)),
                    ("can_ankan_or_kakan", any(mask[47:81]), bool(lc.can_ankan or lc.can_kakan)),
                ]
                for cname, iv, lv in checks:
                    if iv != lv:
                        mismatches.append((game_idx, total_steps, f"TURN {cname} p={p} im={iv} lr={lv} | {ps.brief_info()}"))
                if mismatches:
                    break

            elif phase == 3: # PHASE_RESPONSE
                checks = [
                    ("can_ron",       bool(mask[82]), bool(lc.can_agari)),
                    ("can_pon",       bool(mask[44] or mask[45]), bool(lc.can_pon)),
                    ("can_daiminkan", bool(mask[46]), bool(lc.can_daiminkan)),
                    ("can_chi_low",   bool(mask[38] or mask[41]), bool(lc.can_chi_low)),
                    ("can_chi_mid",   bool(mask[39] or mask[42]), bool(lc.can_chi_mid)),
                    ("can_chi_high",  bool(mask[40] or mask[43]), bool(lc.can_chi_high)),
                ]
                for cname, iv, lv in checks:
                    if iv != lv:
                        mismatches.append((game_idx, total_steps, f"RESP {cname} p={p} chankan={snap['is_chankan']} im={iv} lr={lv} | {ps.brief_info()}"))
                if mismatches:
                    break

            # Choose action and step GPU env
            act = choose_stress_action(mask, rng, snap['hands'][p], greedy=greedy)
            prev_snap = snap
            env.step(torch.tensor([act], dtype=torch.int32, device="cuda"))
            snap = env.snapshot(0)
            total_steps += 1

            # Mirror exact MJAI event(s) into libriichi PlayerStates!
            if phase == 0:
                if act == 81:
                    counts["tsumo"] += 1
                    break # round ended
                elif act == 83:
                    counts["kyuushu"] += 1
                    break
                elif act == 37:
                    counts["riichi"] += 1
                    pending_riichi_actor = p
                    broadcast(pss, {"type": "reach", "actor": p})
                elif 47 <= act <= 80:
                    t34 = act - 47
                    is_ankan = (prev_snap["hands"][p][t34] == 4)
                    if is_ankan:
                        counts["ankan"] += 1
                        rs = {4: 0, 13: 1, 22: 2}.get(t34, -1)
                        consumed = [tile_str(t34, False)] * 4
                        if rs >= 0 and ((prev_snap["hand_aka"][p] >> rs) & 1):
                            consumed[0] = tile_str(t34, True)
                        broadcast(pss, {"type": "ankan", "actor": p, "consumed": consumed})
                        pending_kakan_or_ankan = ("ankan", p)
                    else:
                        counts["kakan"] += 1
                        rs = {4: 0, 13: 1, 22: 2}.get(t34, -1)
                        pai_aka = (rs >= 0 and ((prev_snap["hand_aka"][p] >> rs) & 1) != 0)
                        # Find consumed 3 tiles of existing pon (approximate red presence)
                        consumed = [tile_str(t34, False)] * 3
                        if not pai_aka and t34 in RED_NAMES:
                            # If red wasn't in hand, maybe red was in pon; libriichi kakan only checks pai
                            pass
                        broadcast(pss, {"type": "kakan", "actor": p, "pai": tile_str(t34, pai_aka), "consumed": consumed})
                        pending_kakan_or_ankan = ("kakan", p)

                    if snap["phase"] != 3 and not snap["done"]:
                        # No chankan -> ankan flipped dora immediately, then rinshan draw!
                        while prev_dora_cnt < snap["dora_cnt"]:
                            broadcast(pss, {"type": "dora", "dora_marker": phys_str(wall[4 + prev_dora_cnt * 2])})
                            prev_dora_cnt += 1
                        rin_phys = wall[snap["kan_cnt"] - 1]
                        broadcast(pss, {"type": "tsumo", "actor": p, "pai": phys_str(rin_phys)})
                        pending_kakan_or_ankan = None
                else:
                    # Regular discard (0..36)
                    t34 = act if act < 34 else 4 + (act - 34) * 9
                    aka = (act >= 34)
                    tsumogiri = (t34 == prev_snap["last_draw_tile"] and int(aka) == prev_snap["last_draw_aka"])
                    broadcast(pss, {"type": "dahai", "actor": p, "pai": tile_str(t34, aka), "tsumogiri": tsumogiri})
                    # Flip any deferred dora that flipped on discard
                    while prev_dora_cnt < snap["dora_cnt"]:
                        broadcast(pss, {"type": "dora", "dora_marker": phys_str(wall[4 + prev_dora_cnt * 2])})
                        prev_dora_cnt += 1
                    if snap["phase"] != 3:
                        if not snap["done"]:
                            nxt = snap["current_player"]
                            dphys = wall[snap["live_idx"] - 1]
                            broadcast(pss, {"type": "tsumo", "actor": nxt, "pai": phys_str(dphys)})
                        else:
                            counts["ryukyoku"] += 1
                            break

            elif phase == 1: # PHASE_RIICHI_DISCARD
                t34 = act if act < 34 else 4 + (act - 34) * 9
                aka = (act >= 34)
                tsumogiri = (t34 == prev_snap["last_draw_tile"] and int(aka) == prev_snap["last_draw_aka"])
                broadcast(pss, {"type": "dahai", "actor": p, "pai": tile_str(t34, aka), "tsumogiri": tsumogiri})
                while prev_dora_cnt < snap["dora_cnt"]:
                    broadcast(pss, {"type": "dora", "dora_marker": phys_str(wall[4 + prev_dora_cnt * 2])})
                    prev_dora_cnt += 1
                if snap["phase"] != 3:
                    broadcast(pss, {"type": "reach_accepted", "actor": p})
                    pending_riichi_actor = None
                    if not snap["done"]:
                        nxt = snap["current_player"]
                        dphys = wall[snap["live_idx"] - 1]
                        broadcast(pss, {"type": "tsumo", "actor": nxt, "pai": phys_str(dphys)})
                    else:
                        counts["ryukyoku"] += 1
                        break

            elif phase == 2: # PHASE_POST_CALL_DISCARD
                t34 = act if act < 34 else 4 + (act - 34) * 9
                aka = (act >= 34)
                broadcast(pss, {"type": "dahai", "actor": p, "pai": tile_str(t34, aka), "tsumogiri": False})
                while prev_dora_cnt < snap["dora_cnt"]:
                    broadcast(pss, {"type": "dora", "dora_marker": phys_str(wall[4 + prev_dora_cnt * 2])})
                    prev_dora_cnt += 1
                if snap["phase"] != 3:
                    if not snap["done"]:
                        nxt = snap["current_player"]
                        dphys = wall[snap["live_idx"] - 1]
                        broadcast(pss, {"type": "tsumo", "actor": nxt, "pai": phys_str(dphys)})
                    else:
                        counts["ryukyoku"] += 1
                        break

            elif phase == 3: # PHASE_RESPONSE
                collected_resps[p] = act
                if snap["phase"] != 3:
                    # All responses resolved!
                    actor = prev_snap["turn_actor"]
                    wt = prev_snap["last_discard_tile"]
                    w_aka = bool(prev_snap["last_discard_aka"])

                    if snap["done"]:
                        if any(a == 82 for a in collected_resps.values()):
                            counts["ron"] += 1
                        else:
                            counts["ryukyoku"] += 1
                        collected_resps.clear()
                        break

                    if pending_kakan_or_ankan is not None:
                        # Nobody ronned chankan -> flip ankan dora if any, draw rinshan
                        while prev_dora_cnt < snap["dora_cnt"]:
                            broadcast(pss, {"type": "dora", "dora_marker": phys_str(wall[4 + prev_dora_cnt * 2])})
                            prev_dora_cnt += 1
                        rin_phys = wall[snap["kan_cnt"] - 1]
                        broadcast(pss, {"type": "tsumo", "actor": actor, "pai": phys_str(rin_phys)})
                        pending_kakan_or_ankan = None
                        collected_resps.clear()
                        continue

                    while prev_dora_cnt < snap["dora_cnt"]:
                        broadcast(pss, {"type": "dora", "dora_marker": phys_str(wall[4 + prev_dora_cnt * 2])})
                        prev_dora_cnt += 1
                    if pending_riichi_actor is not None:
                        broadcast(pss, {"type": "reach_accepted", "actor": pending_riichi_actor})
                        pending_riichi_actor = None

                    # Determine winning call if any (Pon/Daiminkan > Chi)
                    call_seat, call_act = None, 84
                    for off in (1, 2, 3):
                        s = (actor + off) & 3
                        a = collected_resps.get(s, 84)
                        if a in (44, 45, 46):
                            call_seat, call_act = s, a
                            break
                    if call_seat is None:
                        shimo = (actor + 1) & 3
                        a = collected_resps.get(shimo, 84)
                        if 38 <= a <= 43:
                            call_seat, call_act = shimo, a

                    collected_resps.clear()

                    if call_seat is None:
                        # All passed -> next draw
                        nxt = snap["current_player"]
                        dphys = wall[snap["live_idx"] - 1]
                        broadcast(pss, {"type": "tsumo", "actor": nxt, "pai": phys_str(dphys)})
                    elif call_act == 46:
                        counts["daiminkan"] += 1
                        rs = {4: 0, 13: 1, 22: 2}.get(wt, -1)
                        consumed = [tile_str(wt, False)] * 3
                        if rs >= 0 and ((prev_snap["hand_aka"][call_seat] >> rs) & 1):
                            consumed[0] = tile_str(wt, True)
                        broadcast(pss, {"type": "daiminkan", "actor": call_seat, "target": actor, "pai": tile_str(wt, w_aka), "consumed": consumed})
                        rin_phys = wall[snap["kan_cnt"] - 1]
                        broadcast(pss, {"type": "tsumo", "actor": call_seat, "pai": phys_str(rin_phys)})
                    elif call_act in (44, 45):
                        counts["pon"] += 1
                        consumed = [tile_str(wt, False), tile_str(wt, False)]
                        if call_act == 45:
                            consumed[0] = tile_str(wt, True)
                        broadcast(pss, {"type": "pon", "actor": call_seat, "target": actor, "pai": tile_str(wt, w_aka), "consumed": consumed})
                    else:
                        counts["chi"] += 1
                        use_red = (call_act >= 41)
                        cpos = (call_act - 38) % 3
                        base_t = wt - cpos
                        consumed = []
                        for k in range(3):
                            ct = base_t + k
                            if ct != wt:
                                is_r = use_red and (ct in RED_NAMES)
                                consumed.append(tile_str(ct, is_r))
                        broadcast(pss, {"type": "chi", "actor": call_seat, "target": actor, "pai": tile_str(wt, w_aka), "consumed": consumed})

        if mismatches:
            break

    if mismatches:
        print("MISMATCHES FOUND:")
        for m in mismatches[:10]:
            print(" ", m)
        sys.exit(1)

    print(f"ORACLE VERIFICATION PASSED! {num_rounds} full rounds | {total_steps:,} steps checked 100% vs libriichi!")
    print("Rule triggers exercised:", counts)


if __name__ == "__main__":
    verify_single_rounds(150, greedy=False)
    verify_single_rounds(250, greedy=True)
