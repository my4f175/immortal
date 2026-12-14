#include "legal.cuh"

__device__ __forceinline__ void flip_dora_with_event(TableState& st) {
    if (st.dora_cnt < 5) {
        uint8_t ind = st.wall[4 + st.dora_cnt * 2] >> 2;
        st.dora_cnt++;
        if (st.event_cnt < MAX_EVENTS) {
            st.events[st.event_cnt++] = pack_dora_event(ind);
        }
    }
}

// Advance to next round or finish hanchan/east/single game.
// dealer_continues: true if dealer won or was tenpai on exhaustive draw or abortive draw.
// abortive: true if abortive draw (honba++, dealer stays, no agaryame).
// reset_honba: true if non-dealer won (honba = 0).
__device__ __noinline__ void finish_round(
    TableState& st, const ShantenTables& tbl,
    bool dealer_continues, bool abortive, bool reset_honba) {

    // 1. Check bust (Tobi: any score < 0 ends game immediately)
    bool busted = false;
    for (int i = 0; i < 4; ++i) if (st.scores[i] < 0) busted = true;

    bool game_over = false;
    if (st.round_mode == 0) {
        game_over = true; // Single round
    } else if (busted) {
        game_over = true;
    } else {
        uint8_t last_regular_kyoku = (st.round_mode == 1) ? 3 : 7; // E4=3 for east, S4=7 for half
        uint8_t max_kyoku          = (st.round_mode == 1) ? 7 : 11; // S4=7 for east, W4=11 for half

        if (st.kyoku >= last_regular_kyoku) {
            uint8_t rk[4];
            compute_ranks(st.scores, rk);
            int32_t max_sc = st.scores[0];
            for (int i = 1; i < 4; ++i) if (st.scores[i] > max_sc) max_sc = st.scores[i];

            if (dealer_continues) {
                // Tenhou Agaryame: in all-last (or west), if dealer wins or is tenpai (non-abortive),
                // and dealer is 1st place (after tiebreak) with >= 30000, game ends!
                if (!abortive && rk[st.dealer] == 0 && st.scores[st.dealer] >= 30000) {
                    game_over = true;
                }
            } else {
                // Dealer passed
                if (max_sc >= 30000 || st.kyoku >= max_kyoku) {
                    game_over = true;
                }
            }
        }
    }

    if (game_over) {
        // Remaining kyotaku goes to 1st place
        uint8_t rk[4];
        compute_ranks(st.scores, rk);
        if (st.kyotaku > 0) {
            for (int i = 0; i < 4; ++i) {
                if (rk[i] == 0) {
                    st.scores[i] += (int32_t)st.kyotaku * 1000;
                    break;
                }
            }
            st.kyotaku = 0;
            compute_ranks(st.scores, rk);
        }
        for (int i = 0; i < 4; ++i) st.ranks[i] = rk[i];
        st.done = 1;
        st.phase = PHASE_DONE;
        return;
    }

    // Advance kyoku / honba
    if (dealer_continues) {
        st.honba++;
    } else {
        st.kyoku++;
        st.honba = reset_honba ? 0 : (uint8_t)(st.honba + 1);
    }
    st.round_seq++;
    init_round(st, tbl);
}

// Draw next live tile for seat p and enter PHASE_TURN (or handle exhaustive draw / nagashi mangan).
__device__ __noinline__ void draw_next_tile(TableState& st, const ShantenTables& tbl, int p) {
    // Flip any deferred kan doras? Deferred kan doras flip on discard (done before draw).
    if (live_tiles_left(st) == 0) {
        // Check Nagashi Mangan first!
        bool any_nagashi = false;
        for (int i = 0; i < 4; ++i) {
            if (st.nagashi_ok[i] && st.discard_cnt[i] > 0) any_nagashi = true;
        }
        if (any_nagashi) {
            for (int i = 0; i < 4; ++i) {
                if (!st.nagashi_ok[i] || st.discard_cnt[i] == 0) continue;
                if (i == st.dealer) {
                    st.scores[i] += 12000;
                    for (int j = 0; j < 4; ++j) if (j != i) st.scores[j] -= 4000;
                } else {
                    st.scores[i] += 8000;
                    for (int j = 0; j < 4; ++j) {
                        if (j == i) continue;
                        st.scores[j] -= (j == st.dealer) ? 4000 : 2000;
                    }
                }
            }
            bool dealer_tenpai = (st.wait_mask[st.dealer] != 0ULL);
            finish_round(st, tbl, dealer_tenpai, false, false);
            return;
        }

        // Standard Exhaustive Draw: Tenpai payments (3000 total split)
        int tp_cnt = 0;
        bool is_tp[4];
        for (int i = 0; i < 4; ++i) {
            is_tp[i] = (st.wait_mask[i] != 0ULL);
            if (is_tp[i]) tp_cnt++;
        }
        if (tp_cnt > 0 && tp_cnt < 4) {
            int32_t gain = 3000 / tp_cnt;
            int32_t loss = 3000 / (4 - tp_cnt);
            for (int i = 0; i < 4; ++i) {
                st.scores[i] += is_tp[i] ? gain : -loss;
            }
        }
        finish_round(st, tbl, is_tp[st.dealer], false, false);
        return;
    }

    uint8_t phys = st.wall[st.live_idx++];
    uint8_t t34 = phys >> 2;
    st.hands[p][t34]++;
    if (is_red_phys(phys)) st.hand_aka[p] |= (1u << red_suit_of_tile(t34));

    st.furiten_temp[p] = 0; // Own draw clears temporary same-turn furiten
    st.turn_actor = (uint8_t)p;
    st.current_player = (uint8_t)p;
    st.last_draw_tile = t34;
    st.last_draw_aka = is_red_phys(phys) ? 1 : 0;
    st.is_rinshan = 0;
    st.is_chankan = 0;
    st.phase = PHASE_TURN;
}

// Draw rinshan tile for seat p after Ankan/Kakan/Daiminkan.
__device__ __forceinline__ void draw_rinshan_tile(TableState& st, int p) {
    uint8_t phys = st.wall[st.kan_cnt - 1]; // wall[0..3]
    uint8_t t34 = phys >> 2;
    st.hands[p][t34]++;
    if (is_red_phys(phys)) st.hand_aka[p] |= (1u << red_suit_of_tile(t34));

    st.furiten_temp[p] = 0;
    st.turn_actor = (uint8_t)p;
    st.current_player = (uint8_t)p;
    st.last_draw_tile = t34;
    st.last_draw_aka = is_red_phys(phys) ? 1 : 0;
    st.is_rinshan = 1;
    st.is_chankan = 0;
    st.phase = PHASE_TURN;
}

// Execute discard of action a (0..36) by seat p, check responses, or fast-forward to next draw.
__device__ __noinline__ void execute_discard(
    TableState& st, const ShantenTables& tbl, int p, uint8_t action, bool is_riichi_decl) {

    uint8_t t34 = (action < 34) ? action : (uint8_t)(4 + (action - 34) * 9);
    uint8_t aka = (action >= 34) ? 1 : 0;

    st.hands[p][t34]--;
    if (aka) st.hand_aka[p] &= ~(1u << (action - 34));

    uint8_t tsumogiri = (st.phase != PHASE_POST_CALL_DISCARD && t34 == st.last_draw_tile && aka == st.last_draw_aka) ? 1 : 0;

    // Update discards, river_mask, nagashi, first_turn_open, ippatsu
    if (st.discard_cnt[p] < MAX_DISCARDS) {
        st.discards[p][st.discard_cnt[p]++] =
            (uint16_t)((t34 & 63u) | (aka << 6) | (tsumogiri << 7) | ((is_riichi_decl ? 1 : 0) << 8));
    }
    st.river_mask[p] |= (1ULL << t34);
    if (!is_yaokyuu_tile(t34)) st.nagashi_ok[p] = 0;

    // Record public event
    uint8_t ev_idx = (st.event_cnt < MAX_EVENTS) ? (uint8_t)st.event_cnt : 255;
    if (st.event_cnt < MAX_EVENTS) {
        st.events[st.event_cnt++] = pack_discard_event((uint8_t)p, t34, aka, tsumogiri, is_riichi_decl ? 1 : 0);
    }

    // Tenhou exact rule: deferred kan dora (from Daiminkan/Kakan) flips upon discard BEFORE Ron check!
    // (It does NOT flip on Rinshan Tsumo or Chankan; consecutive Kan also flushes it before the next kan.)
    while (st.deferred_dora > 0 && st.dora_cnt < 5) {
        flip_dora_with_event(st);
        st.deferred_dora--;
    }

    // Update suufon renda tracking (first cycle, no calls)
    if (!st.any_call_made && st.first_turn_open[p]) {
        if (t34 >= 27 && t34 <= 30) {
            if (st.first_wind_cnt == 0) {
                st.first_wind_tile = t34;
                st.first_wind_cnt = 1;
            } else if (st.first_wind_tile == t34) {
                st.first_wind_cnt++;
            } else {
                st.first_wind_tile = 254; // broken
            }
        } else {
            st.first_wind_tile = 254;
        }
    }

    st.first_turn_open[p] = 0;
    st.ippatsu[p] = 0; // Own discard clears own ippatsu (if declaring riichi, ippatsu set after no-ron!)
    st.furiten_temp[p] = 0;
    st.kuikae_forbid1 = 255;
    st.kuikae_forbid2 = 255;
    st.is_rinshan = 0;

    // Recompute player p's wait mask on the resulting 13-tile hand
    st.wait_mask[p] = calc_wait_mask(tbl, st.hands[p], 4 - (int)st.meld_cnt[p]);

    st.turn_actor = (uint8_t)p;
    st.last_discard_tile = t34;
    st.last_discard_aka = aka;
    st.last_discard_riichi = is_riichi_decl ? 1 : 0;
    st.last_discard_event = ev_idx;
    st.is_chankan = 0;

    // Check if any other seat has a legal response
    uint8_t pending = compute_pending_responses(st, tbl);
    if (pending != 0) {
        st.pending_resp_mask = pending;
        for (int i = 0; i < 4; ++i) st.resp_actions[i] = 84;
        // Pick first seat in turn order after p
        for (int off = 1; off <= 3; ++off) {
            int s = (p + off) & 3;
            if (pending & (1u << s)) {
                st.current_player = (uint8_t)s;
                break;
            }
        }
        st.phase = PHASE_RESPONSE;
        return;
    }

    // No responses -> finalize riichi declaration, check abortive draws, draw next tile!
    if (is_riichi_decl) {
        st.scores[p] -= 1000;
        st.kyotaku++;
        st.riichi[p] = (!st.any_call_made && st.discard_cnt[p] == 1) ? 2 : 1;
        st.stat_riichi[p]++;
        st.ippatsu[p] = 1;
    }

    // Abortive draw checks:
    // 1. Suufon Renda (4 identical winds on 1st cycle)
    if (!st.any_call_made && st.first_wind_cnt == 4) {
        finish_round(st, tbl, true, true, false);
        return;
    }
    // 2. Suucha Riichi (all 4 players declared riichi)
    if (st.riichi[0] && st.riichi[1] && st.riichi[2] && st.riichi[3]) {
        finish_round(st, tbl, true, true, false);
        return;
    }
    // 3. Suukaikan (4 kans made by >= 2 distinct players, checked after discard when no ron!)
    if (st.kan_cnt == 4 && (st.kan_owner_mask & (st.kan_owner_mask - 1)) != 0) {
        finish_round(st, tbl, true, true, false);
        return;
    }

    draw_next_tile(st, tbl, (p + 1) & 3);
}

// Resolve all responses once pending_resp_mask == 0.
__device__ __noinline__ void resolve_responses(TableState& st, const ShantenTables& tbl) {
    int actor = st.turn_actor;
    uint8_t wt = st.last_discard_tile;

    // 1. Check Rons
    int ron_cnt = 0;
    int ron_seats[3];
    for (int off = 1; off <= 3; ++off) {
        int s = (actor + off) & 3;
        if (st.resp_actions[s] == 82) {
            ron_seats[ron_cnt++] = s;
        } else {
            // Missed Ron -> apply temporary (or permanent riichi) furiten!
            if (can_player_ron(st, s, wt, st.is_chankan)) {
                st.furiten_temp[s] = 1;
                if (st.riichi[s] > 0) st.furiten_riichi[s] = 1;
            }
        }
    }

    if (ron_cnt == 3) {
        // Sanchahou (Triple Ron) -> abortive draw (Tenhou exact rule: riichi declaration
        // is interrupted by Ron, so 1000-pt riichi stick is NOT paid!)
        finish_round(st, tbl, true, true, false);
        return;
    }

    if (ron_cnt > 0) {
        bool dealer_won = false;
        for (int idx = 0; idx < ron_cnt; ++idx) {
            int w = ron_seats[idx];
            if (w == st.dealer) dealer_won = true;
            AgariResult r = evaluate_player_agari(
                st, w, wt, true, st.is_chankan == 1, true, st.last_discard_aka);

            int32_t pay = r.ron_pay;
            // Honba & kyotaku go ONLY to first winner in turn order (idx == 0)
            int32_t honba_bonus = (idx == 0) ? (int32_t)st.honba * 300 : 0;
            int32_t stick_bonus = (idx == 0) ? (int32_t)st.kyotaku * 1000 : 0;

            // Check Pao (Daisangen / Daisuushii)
            uint8_t pao_seat = 255;
            if (r.yakuman > 0) {
                if (st.pao_daisangen[w] != 255) pao_seat = st.pao_daisangen[w];
                else if (st.pao_daisuushii[w] != 255) pao_seat = st.pao_daisuushii[w];
            }

            st.scores[w] += pay + honba_bonus + stick_bonus;
            st.stat_agari[w]++;
            st.stat_agari_pts[w] += pay;
            if (idx == 0) st.stat_houjuu[actor]++;
            if (pao_seat != 255 && pao_seat != actor) {
                // Tenhou exact rule (verified against 26M real rounds):
                // Split full yakuman pay 50/50 between discarder and pao feeder; pao feeder pays honba!
                int32_t half = pay / 2;
                st.scores[actor] -= half;
                st.scores[pao_seat] -= (half + honba_bonus);
            } else {
                st.scores[actor] -= (pay + honba_bonus);
            }
        }
        st.kyotaku = 0;
        finish_round(st, tbl, dealer_won, false, !dealer_won);
        return;
    }

    // If this was a Chankan check and nobody Ronned -> complete Kakan/Ankan & draw rinshan!
    if (st.is_chankan > 0) {
        // Chankan passed without Ron -> Kan completes, now clear all ippatsu!
        for (int i = 0; i < 4; ++i) st.ippatsu[i] = 0;
        // Tenhou rule: consecutive kan flushes any previous deferred kan dora immediately!
        while (st.deferred_dora > 0 && st.dora_cnt < 5) {
            flip_dora_with_event(st);
            st.deferred_dora--;
        }
        if (st.is_chankan == 1) {
            // Kakan completed: Tenhou flips its kan dora AFTER next discard (or next kan)
            st.deferred_dora++;
        } else {
            // Ankan completed: Tenhou flips its kan dora IMMEDIATELY
            flip_dora_with_event(st);
        }
        draw_rinshan_tile(st, actor);
        return;
    }

    // No Ron -> finalize Riichi declaration stick BEFORE calls!
    if (st.last_discard_riichi) {
        st.scores[actor] -= 1000;
        st.kyotaku++;
        st.riichi[actor] = (!st.any_call_made && st.discard_cnt[actor] == 1) ? 2 : 1;
        st.stat_riichi[actor]++;
        st.ippatsu[actor] = 1;
    }

    // 2. Check Pon / Daiminkan (higher priority than Chi)
    int call_seat = -1;
    uint8_t call_act = 84;
    for (int off = 1; off <= 3; ++off) {
        int s = (actor + off) & 3;
        uint8_t a = st.resp_actions[s];
        if (a == 44 || a == 45 || a == 46) {
            call_seat = s;
            call_act = a;
            break;
        }
    }
    // 3. Otherwise check Chi (shimocha only)
    if (call_seat < 0) {
        int shimo = (actor + 1) & 3;
        uint8_t a = st.resp_actions[shimo];
        if (a >= 38 && a <= 43) {
            call_seat = shimo;
            call_act = a;
        }
    }

    if (call_seat >= 0) {
        // Call succeeded! Clear all ippatsu, mark any_call_made, break discarder's nagashi
        for (int i = 0; i < 4; ++i) st.ippatsu[i] = 0;
        st.any_call_made = 1;
        st.nagashi_ok[actor] = 0;
        if (st.discard_cnt[actor] > 0) {
            st.discards[actor][st.discard_cnt[actor] - 1] |= (1u << 9); // mark called
        }
        if (st.last_discard_event < MAX_EVENTS) {
            st.events[st.last_discard_event] |= (((uint32_t)(call_seat + 1) & 7u) << 13);
        }

        uint8_t from_rel = (uint8_t)((actor - call_seat + 4) & 3);
        uint8_t aka_used = 0;
        int rs_wt = red_suit_of_tile(wt);
        if (st.last_discard_aka && rs_wt >= 0) aka_used |= (uint8_t)(1u << rs_wt);

        if (call_act == 46) {
            // Daiminkan
            st.hands[call_seat][wt] -= 3;
            if (rs_wt >= 0 && ((st.hand_aka[call_seat] >> rs_wt) & 1)) {
                aka_used |= (uint8_t)(1u << rs_wt);
                st.hand_aka[call_seat] &= ~(1u << rs_wt);
            }
            st.melds[call_seat][st.meld_cnt[call_seat]++] =
                pack_meld(MELD_DAIMINKAN, wt, wt, from_rel, aka_used, 0, st.last_discard_aka);
            if (st.stat_round_fuuro[call_seat] == 0) { st.stat_round_fuuro[call_seat] = 1; st.stat_fuuro[call_seat]++; }
            st.open_meld_cnt[call_seat]++;
            if (st.event_cnt < MAX_EVENTS) {
                st.events[st.event_cnt++] = pack_meld_event(
                    (uint8_t)call_seat, MELD_DAIMINKAN, wt, wt, from_rel,
                    aka_used ? 1 : 0, st.last_discard_aka, st.last_discard_event);
            }
            // Pao tracking for dragons / winds
            if (wt >= 31) {
                st.dragon_melds[call_seat]++;
                if (st.dragon_melds[call_seat] == 3) st.pao_daisangen[call_seat] = (uint8_t)actor;
            } else if (wt >= 27) {
                st.wind_melds[call_seat]++;
                if (st.wind_melds[call_seat] == 4) st.pao_daisuushii[call_seat] = (uint8_t)actor;
            }
            st.kan_cnt++;
            st.kan_owner_mask |= (uint8_t)(1u << call_seat);
            st.deferred_dora++;
            draw_rinshan_tile(st, call_seat);
            return;
        } else if (call_act == 44 || call_act == 45) {
            // Pon
            st.hands[call_seat][wt] -= 2;
            if (call_act == 45 && rs_wt >= 0) {
                aka_used |= (uint8_t)(1u << rs_wt);
                st.hand_aka[call_seat] &= ~(1u << rs_wt);
            }
            st.melds[call_seat][st.meld_cnt[call_seat]++] =
                pack_meld(MELD_PON, wt, wt, from_rel, aka_used, 0, st.last_discard_aka);
            if (st.stat_round_fuuro[call_seat] == 0) { st.stat_round_fuuro[call_seat] = 1; st.stat_fuuro[call_seat]++; }
            st.open_meld_cnt[call_seat]++;
            if (st.event_cnt < MAX_EVENTS) {
                st.events[st.event_cnt++] = pack_meld_event(
                    (uint8_t)call_seat, MELD_PON, wt, wt, from_rel,
                    aka_used ? 1 : 0, st.last_discard_aka, st.last_discard_event);
            }
            if (wt >= 31) {
                st.dragon_melds[call_seat]++;
                if (st.dragon_melds[call_seat] == 3) st.pao_daisangen[call_seat] = (uint8_t)actor;
            } else if (wt >= 27) {
                st.wind_melds[call_seat]++;
                if (st.wind_melds[call_seat] == 4) st.pao_daisuushii[call_seat] = (uint8_t)actor;
            }
            st.kuikae_forbid1 = wt;
            st.kuikae_forbid2 = 255;
            st.turn_actor = (uint8_t)call_seat;
            st.current_player = (uint8_t)call_seat;
            st.last_draw_tile = 255;
            st.last_draw_aka = 0;
            st.phase = PHASE_POST_CALL_DISCARD;
            return;
        } else {
            // Chi (38..43)
            bool use_red = (call_act >= 41);
            int cpos = (call_act - 38) % 3; // 0=low, 1=mid, 2=high
            uint8_t base_tile = (uint8_t)(wt - cpos);
            uint8_t suit = wt / 9;
            for (int k = 0; k < 3; ++k) {
                uint8_t ct = (uint8_t)(base_tile + k);
                if (ct != wt) st.hands[call_seat][ct]--;
            }
            if (use_red) {
                aka_used |= (uint8_t)(1u << suit);
                st.hand_aka[call_seat] &= ~(1u << suit);
            }
            st.melds[call_seat][st.meld_cnt[call_seat]++] =
                pack_meld(MELD_CHI, base_tile, wt, from_rel, aka_used, (uint8_t)cpos, st.last_discard_aka);
            if (st.stat_round_fuuro[call_seat] == 0) { st.stat_round_fuuro[call_seat] = 1; st.stat_fuuro[call_seat]++; }
            st.open_meld_cnt[call_seat]++;
            if (st.event_cnt < MAX_EVENTS) {
                st.events[st.event_cnt++] = pack_meld_event(
                    (uint8_t)call_seat, MELD_CHI, base_tile, wt, from_rel,
                    aka_used ? 1 : 0, st.last_discard_aka, st.last_discard_event);
            }
            st.kuikae_forbid1 = wt;
            uint8_t num = wt % 9;
            if (cpos == 0 && num <= 5) st.kuikae_forbid2 = (uint8_t)(wt + 3);
            else if (cpos == 2 && num >= 3) st.kuikae_forbid2 = (uint8_t)(wt - 3);
            else st.kuikae_forbid2 = 255;

            st.turn_actor = (uint8_t)call_seat;
            st.current_player = (uint8_t)call_seat;
            st.last_draw_tile = 255;
            st.last_draw_aka = 0;
            st.phase = PHASE_POST_CALL_DISCARD;
            return;
        }
    }

    // All passed -> check abortive draws & draw next tile
    if (!st.any_call_made && st.first_wind_cnt == 4) {
        finish_round(st, tbl, true, true, false);
        return;
    }
    if (st.riichi[0] && st.riichi[1] && st.riichi[2] && st.riichi[3]) {
        finish_round(st, tbl, true, true, false);
        return;
    }
    if (st.kan_cnt == 4 && (st.kan_owner_mask & (st.kan_owner_mask - 1)) != 0) {
        finish_round(st, tbl, true, true, false);
        return;
    }
    draw_next_tile(st, tbl, (actor + 1) & 3);
}

// =========================================================================
// Kernel 1: Initialize B parallel games
// =========================================================================
extern "C" __global__ void init_games_kernel(
    TableState*     __restrict__ states,
    const uint64_t* __restrict__ seeds,
    const uint8_t*  __restrict__ suit_key,
    const uint8_t*  __restrict__ honor_key,
    const uint8_t*  __restrict__ suit_vec,
    const uint8_t*  __restrict__ honor_vec,
    uint8_t*        __restrict__ out_legal,   // [B, NUM_ACTIONS]
    int8_t*         __restrict__ out_player,  // [B]
    uint8_t*        __restrict__ out_done,    // [B]
    int32_t*        __restrict__ out_scores,  // [B, 4]
    int round_mode,
    int B) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    ShantenTables tbl{suit_key, honor_key, suit_vec, honor_vec};
    TableState& st = states[b];
    init_game(st, seeds[b], (uint8_t)round_mode, tbl);

    compute_legal_mask(st, tbl, out_legal + (size_t)b * NUM_ACTIONS);
    out_player[b] = (int8_t)st.current_player;
    out_done[b] = st.done;
    for (int i = 0; i < 4; ++i) out_scores[b * 4 + i] = st.scores[i];
}

// =========================================================================
// Core single-step transition shared by step_games_kernel and replay_verify_batch_kernel.
__device__ __noinline__ void step_one_table(
    TableState& st, const ShantenTables& tbl, uint8_t act) {
    if (st.done) return;
    int p = st.current_player;
    st.step_cnt++;

    if (st.phase == PHASE_TURN) {
        if (act == 81) {
            // Tsumo Agari!
            AgariResult r = evaluate_player_agari(st, p, st.last_draw_tile, false, false, true, 0);
            int32_t honba_each = (int32_t)st.honba * 100;
            int32_t sticks = (int32_t)st.kyotaku * 1000;

            uint8_t pao_seat = 255;
            if (r.yakuman > 0) {
                if (st.pao_daisangen[p] != 255) pao_seat = st.pao_daisangen[p];
                else if (st.pao_daisuushii[p] != 255) pao_seat = st.pao_daisuushii[p];
            }

            if (pao_seat != 255) {
                // Tenhou exact rule (proven by real Tenhou 2019 replay f90e0fe9 R6):
                // Pao feeder pays FULL r.ron_pay (including stacked yakuman) + 300*honba!
                int32_t full_pay = r.ron_pay + (int32_t)st.honba * 300;
                st.scores[p] += full_pay + sticks;
                st.scores[pao_seat] -= full_pay;
            } else if (p == st.dealer) {
                int32_t each = r.tsumo_ko_pay + honba_each;
                st.scores[p] += each * 3 + sticks;
                for (int j = 0; j < 4; ++j) if (j != p) st.scores[j] -= each;
            } else {
                int32_t oya_pay = r.tsumo_oya_pay + honba_each;
                int32_t ko_pay  = r.tsumo_ko_pay + honba_each;
                st.scores[p] += oya_pay + ko_pay * 2 + sticks;
                for (int j = 0; j < 4; ++j) {
                    if (j == p) continue;
                    st.scores[j] -= (j == st.dealer) ? oya_pay : ko_pay;
                }
            }
            st.kyotaku = 0;
            st.stat_agari[p]++;
            st.stat_agari_pts[p] += (p == st.dealer ? r.tsumo_ko_pay * 3 : (r.tsumo_oya_pay + r.tsumo_ko_pay * 2));
            bool dealer_won = (p == st.dealer);
            finish_round(st, tbl, dealer_won, false, !dealer_won);
        } else if (act == 83) {
            // Kyuushu Kyuuhai abortive draw
            finish_round(st, tbl, true, true, false);
        } else if (act == 37) {
            // Declare Riichi -> choose valid discard next
            st.phase = PHASE_RIICHI_DISCARD;
        } else if (act >= 47 && act <= 80) {
            // Ankan or Kakan of tile t = act - 47
            // Note: Tenhou keeps st.ippatsu alive during Chankan check! Cleared once Kan completes.
            uint8_t t = (uint8_t)(act - 47);
            int rs = red_suit_of_tile(t);
            st.any_call_made = 1;
            st.kan_cnt++;
            st.kan_owner_mask |= (uint8_t)(1u << p);

            bool is_ankan = (st.hands[p][t] == 4);
            uint8_t aka_used = 0;
            if (is_ankan) {
                st.hands[p][t] -= 4;
                if (rs >= 0 && ((st.hand_aka[p] >> rs) & 1)) {
                    aka_used = (uint8_t)(1u << rs);
                    st.hand_aka[p] &= ~(1u << rs);
                }
                st.melds[p][st.meld_cnt[p]++] = pack_meld(MELD_ANKAN, t, t, 0, aka_used, 0, 0);
                if (st.event_cnt < MAX_EVENTS) {
                    st.events[st.event_cnt++] = pack_meld_event(
                        (uint8_t)p, MELD_ANKAN, t, t, 0, aka_used ? 1 : 0, 0, 255);
                }
                if (t >= 31) st.dragon_melds[p]++;
                else if (t >= 27) st.wind_melds[p]++;
                st.is_chankan = 2; // Only Kokushi can rob Ankan
            } else {
                // Kakan: upgrade existing PON of t
                st.hands[p][t] -= 1;
                if (rs >= 0 && ((st.hand_aka[p] >> rs) & 1)) {
                    aka_used = (uint8_t)(1u << rs);
                    st.hand_aka[p] &= ~(1u << rs);
                }
                for (int i = 0; i < st.meld_cnt[p]; ++i) {
                    uint32_t m = st.melds[p][i];
                    if (meld_type(m) == MELD_PON && meld_base(m) == t) {
                        uint8_t new_aka = meld_aka_mask(m) | aka_used;
                        st.melds[p][i] = pack_meld(MELD_KAKAN, t, t, meld_from_rel(m), new_aka, 0, 0);
                        break;
                    }
                }
                if (st.event_cnt < MAX_EVENTS) {
                    st.events[st.event_cnt++] = pack_meld_event(
                        (uint8_t)p, MELD_KAKAN, t, t, 0, aka_used ? 1 : 0, 0, 255);
                }
                st.is_chankan = 1; // Standard Chankan
            }

            st.turn_actor = (uint8_t)p;
            st.last_discard_tile = t;
            st.last_discard_aka = aka_used ? 1 : 0;
            st.last_discard_riichi = 0;

            uint8_t pending = compute_pending_responses(st, tbl);
            if (pending != 0) {
                st.pending_resp_mask = pending;
                for (int i = 0; i < 4; ++i) st.resp_actions[i] = 84;
                for (int off = 1; off <= 3; ++off) {
                    int s = (p + off) & 3;
                    if (pending & (1u << s)) { st.current_player = (uint8_t)s; break; }
                }
                st.phase = PHASE_RESPONSE;
            } else {
                // No Chankan possible -> Kan completes immediately, clear all ippatsu!
                for (int i = 0; i < 4; ++i) st.ippatsu[i] = 0;
                // Tenhou rule: consecutive kan flushes any previous deferred kan dora immediately!
                while (st.deferred_dora > 0 && st.dora_cnt < 5) {
                    flip_dora_with_event(st);
                    st.deferred_dora--;
                }
                if (is_ankan) {
                    flip_dora_with_event(st);
                } else {
                    st.deferred_dora++;
                }
                draw_rinshan_tile(st, p);
            }
        } else {
            // Regular discard (0..36)
            execute_discard(st, tbl, p, act, false);
        }
    } else if (st.phase == PHASE_RIICHI_DISCARD) {
        execute_discard(st, tbl, p, act, true);
    } else if (st.phase == PHASE_POST_CALL_DISCARD) {
        execute_discard(st, tbl, p, act, false);
    } else if (st.phase == PHASE_RESPONSE) {
        st.resp_actions[p] = act;
        st.pending_resp_mask &= ~(uint8_t)(1u << p);
        if (st.pending_resp_mask != 0) {
            // Advance to next pending responder
            for (int off = 1; off <= 3; ++off) {
                int s = (p + off) & 3;
                if (st.pending_resp_mask & (1u << s)) {
                    st.current_player = (uint8_t)s;
                    break;
                }
            }
        } else {
            resolve_responses(st, tbl);
        }
    }

}

// Kernel 2: Step B parallel games by 1 action each
// =========================================================================
extern "C" __global__ void step_games_kernel(
    TableState*     __restrict__ states,
    const int32_t*  __restrict__ actions,     // [B]
    const uint8_t*  __restrict__ suit_key,
    const uint8_t*  __restrict__ honor_key,
    const uint8_t*  __restrict__ suit_vec,
    const uint8_t*  __restrict__ honor_vec,
    uint8_t*        __restrict__ out_legal,   // [B, NUM_ACTIONS]
    int8_t*         __restrict__ out_player,  // [B]
    uint8_t*        __restrict__ out_done,    // [B]
    int32_t*        __restrict__ out_scores,  // [B, 4]
    uint8_t*        __restrict__ out_ranks,   // [B, 4]
    int B) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    TableState& st = states[b];
    if (st.done) return;

    ShantenTables tbl{suit_key, honor_key, suit_vec, honor_vec};
    step_one_table(st, tbl, (uint8_t)actions[b]);

    compute_legal_mask(st, tbl, out_legal + (size_t)b * NUM_ACTIONS);
    out_player[b] = (int8_t)st.current_player;
    out_done[b] = st.done;
    for (int i = 0; i < 4; ++i) {
        out_scores[b * 4 + i] = st.scores[i];
        out_ranks[b * 4 + i] = st.ranks[i];
    }
}

// =========================================================================
// Kernel 3: Fast GPU random legal action sampler (for raw simulator benchmarking)
// =========================================================================
extern "C" __global__ void sample_random_legal_kernel(
    const uint8_t* __restrict__ legal,   // [B, NUM_ACTIONS]
    const uint8_t* __restrict__ done,    // [B]
    uint64_t*      __restrict__ rng_st,  // [B]
    int32_t*       __restrict__ out_act, // [B]
    int B) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    if (done[b]) { out_act[b] = 84; return; }

    const uint8_t* m = legal + (size_t)b * NUM_ACTIONS;
    int cnt = 0;
    uint8_t list[NUM_ACTIONS];
    for (int i = 0; i < NUM_ACTIONS; ++i) {
        if (m[i]) list[cnt++] = (uint8_t)i;
    }
    if (cnt == 0) { out_act[b] = 84; return; }
    uint64_t r = splitmix64(rng_st[b]);
    out_act[b] = (int32_t)list[r % (uint64_t)cnt];
}

// Helper: query sizeof(TableState) so Python allocates exact byte buffer!
extern "C" __global__ void query_state_size_kernel(int32_t* out_size) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *out_size = (int32_t)sizeof(TableState);
    }
}

// Snapshot single table b into flat int32/uint8 tensors for Python inspection & oracle verification.
// out_wall: [136] uint8
// out_hands: [4, 34] uint8
// out_scalars: [32] int32
// out_scores: [4] int32
// out_waits: [4] int64
extern "C" __global__ void snapshot_table_kernel(
    const TableState* __restrict__ states,
    int b,
    uint8_t*          __restrict__ out_wall,
    uint8_t*          __restrict__ out_hands,
    int32_t*          __restrict__ out_scalars,
    int32_t*          __restrict__ out_scores,
    uint64_t*         __restrict__ out_waits) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const TableState& st = states[b];
    for (int i = 0; i < 136; ++i) out_wall[i] = st.wall[i];
    for (int p = 0; p < 4; ++p) {
        for (int t = 0; t < 34; ++t) out_hands[p * 34 + t] = st.hands[p][t];
        out_scores[p] = st.scores[p];
        out_waits[p] = st.wait_mask[p];
    }
    out_scalars[0]  = st.kyoku;
    out_scalars[1]  = st.honba;
    out_scalars[2]  = st.kyotaku;
    out_scalars[3]  = st.dealer;
    out_scalars[4]  = st.phase;
    out_scalars[5]  = st.current_player;
    out_scalars[6]  = st.turn_actor;
    out_scalars[7]  = st.last_draw_tile;
    out_scalars[8]  = st.last_draw_aka;
    out_scalars[9]  = st.last_discard_tile;
    out_scalars[10] = st.last_discard_aka;
    out_scalars[11] = st.dora_cnt;
    out_scalars[12] = st.kan_cnt;
    out_scalars[13] = st.live_idx;
    out_scalars[14] = st.round_seq;
    out_scalars[15] = st.done;
    out_scalars[16] = st.is_rinshan;
    out_scalars[17] = st.is_chankan;
    out_scalars[18] = st.hand_aka[0];
    out_scalars[19] = st.hand_aka[1];
    out_scalars[20] = st.hand_aka[2];
    out_scalars[21] = st.hand_aka[3];
    out_scalars[22] = st.riichi[0];
    out_scalars[23] = st.riichi[1];
    out_scalars[24] = st.riichi[2];
    out_scalars[25] = st.riichi[3];
    out_scalars[26] = st.event_cnt;
    out_scalars[27] = st.pending_resp_mask;
    out_scalars[28] = st.last_discard_riichi;
    out_scalars[29] = st.deferred_dora;
    out_scalars[30] = live_tiles_left(st);
    out_scalars[31] = st.step_cnt;
}

// Exact wall-injection kernel for real Tenhou replay verification (deals directly from provided wall[136]).
// Shared round-wall injector used by inject_round_wall_kernel and replay_verify_batch_kernel.
__device__ __noinline__ void init_round_from_wall(
    TableState& st, const ShantenTables& tbl,
    const uint8_t* wall136, const int32_t* in_scores,
    int kyoku, int honba, int kyotaku, int round_mode) {
    st.seed = 0x9E3779B97F4A7C15ULL ^ (uint64_t)(kyoku + 1);
    st.round_seq = 0;
    st.round_mode = (uint8_t)round_mode;
    st.kyoku = (uint8_t)kyoku;
    st.honba = (uint8_t)honba;
    st.kyotaku = (uint8_t)kyotaku;
    st.done = 0;
    st.step_cnt = 0;
    for (int i = 0; i < 4; ++i) {
        st.scores[i] = in_scores[i];
        st.ranks[i] = (uint8_t)i;
    }

    for (int i = 0; i < 136; ++i) st.wall[i] = wall136[i];
    for (int p = 0; p < 4; ++p) {
        for (int t = 0; t < 34; ++t) st.hands[p][t] = 0;
        st.hand_aka[p] = 0;
        st.meld_cnt[p] = 0;
        st.open_meld_cnt[p] = 0;
        st.discard_cnt[p] = 0;
        st.riichi[p] = 0;
        st.ippatsu[p] = 0;
        st.furiten_temp[p] = 0;
        st.furiten_riichi[p] = 0;
        st.first_turn_open[p] = 1;
        st.nagashi_ok[p] = 1;
        st.pao_daisangen[p] = 255;
        st.pao_daisuushii[p] = 255;
        st.dragon_melds[p] = 0;
        st.wind_melds[p] = 0;
        st.wait_mask[p] = 0ULL;
        st.river_mask[p] = 0ULL;
        st.resp_actions[p] = 84;
    }

    st.dealer = (uint8_t)(kyoku & 3);
    st.event_cnt = 0;
    st.kan_cnt = 0;
    st.kan_owner_mask = 0;
    st.dora_cnt = 1;
    st.deferred_dora = 0;
    st.any_call_made = 0;
    st.first_wind_tile = 255;
    st.first_wind_cnt = 0;
    st.kuikae_forbid1 = 255;
    st.kuikae_forbid2 = 255;
    st.pending_resp_mask = 0;
    st.last_discard_tile = 255;
    st.last_discard_aka = 0;
    st.last_discard_riichi = 0;
    st.last_discard_event = 255;
    st.is_rinshan = 0;
    st.is_chankan = 0;

    int idx = 14;
    for (int p_off = 0; p_off < 4; ++p_off) {
        int p = (st.dealer + p_off) & 3;
        for (int k = 0; k < 13; ++k) {
            uint8_t phys = st.wall[idx++];
            uint8_t t34 = phys >> 2;
            st.hands[p][t34]++;
            if (is_red_phys(phys)) st.hand_aka[p] |= (1u << red_suit_of_tile(t34));
        }
        st.wait_mask[p] = calc_wait_mask(tbl, st.hands[p], 4);
    }

    uint8_t dphys = st.wall[idx++];
    uint8_t dt34 = dphys >> 2;
    st.hands[st.dealer][dt34]++;
    if (is_red_phys(dphys)) st.hand_aka[st.dealer] |= (1u << red_suit_of_tile(dt34));

    st.live_idx = (uint8_t)idx;
    st.turn_actor = st.dealer;
    st.current_player = st.dealer;
    st.last_draw_tile = dt34;
    st.last_draw_aka = is_red_phys(dphys) ? 1 : 0;
    st.phase = PHASE_TURN;

}

extern "C" __global__ void inject_round_wall_kernel(
    TableState*     __restrict__ states,
    int b,
    const uint8_t*  __restrict__ wall136,     // [136] physical tiles
    const int32_t*  __restrict__ in_scores,   // [4]
    const uint8_t*  __restrict__ suit_key,
    const uint8_t*  __restrict__ honor_key,
    const uint8_t*  __restrict__ suit_vec,
    const uint8_t*  __restrict__ honor_vec,
    uint8_t*        __restrict__ out_legal,   // [B, NUM_ACTIONS]
    int8_t*         __restrict__ out_player,  // [B]
    uint8_t*        __restrict__ out_done,    // [B]
    int32_t*        __restrict__ out_scores,  // [B, 4]
    int kyoku,
    int honba,
    int kyotaku,
    int round_mode) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    ShantenTables tbl{suit_key, honor_key, suit_vec, honor_vec};
    TableState& st = states[b];
    init_round_from_wall(st, tbl, wall136, in_scores, kyoku, honba, kyotaku, round_mode);

    compute_legal_mask(st, tbl, out_legal + (size_t)b * NUM_ACTIONS);
    out_player[b] = (int8_t)st.current_player;
    out_done[b] = st.done;
    for (int i = 0; i < 4; ++i) out_scores[b * 4 + i] = st.scores[i];
}

// Selectively read finished game stats and immediately reset those slots on GPU (continuous auto-reset!).
// out_stats: [K, 29] int32 ->
//   [0..3]: scores[4], [4..7]: ranks[4], [8]: stat_rounds,
//   [9..12]: stat_agari[4], [13..16]: stat_houjuu[4], [17..20]: stat_riichi[4],
//   [21..24]: stat_fuuro[4], [25..28]: stat_agari_pts[4]
extern "C" __global__ void collect_and_reset_kernel(
    TableState*     __restrict__ states,
    const int32_t*  __restrict__ slot_ids,    // [K]
    const uint64_t* __restrict__ new_seeds,   // [K] (if do_reset[k]==1)
    const uint8_t*  __restrict__ do_reset,    // [K] (1=reset with new_seed, 0=keep done)
    const uint8_t*  __restrict__ suit_key,
    const uint8_t*  __restrict__ honor_key,
    const uint8_t*  __restrict__ suit_vec,
    const uint8_t*  __restrict__ honor_vec,
    uint8_t*        __restrict__ out_legal,   // [B, NUM_ACTIONS]
    int8_t*         __restrict__ out_player,  // [B]
    uint8_t*        __restrict__ out_done,    // [B]
    int32_t*        __restrict__ out_scores,  // [B, 4]
    uint8_t*        __restrict__ out_ranks,   // [B, 4]
    int32_t*        __restrict__ out_stats,   // [K, 29]
    int round_mode,
    int K) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= K) return;

    int b = slot_ids[k];
    TableState& st = states[b];
    int32_t* dst = out_stats + (size_t)k * 29;
    for (int i = 0; i < 4; ++i) {
        dst[i]      = st.scores[i];
        dst[4 + i]  = (int32_t)st.ranks[i];
        dst[9 + i]  = (int32_t)st.stat_agari[i];
        dst[13 + i] = (int32_t)st.stat_houjuu[i];
        dst[17 + i] = (int32_t)st.stat_riichi[i];
        dst[21 + i] = (int32_t)st.stat_fuuro[i];
        dst[25 + i] = st.stat_agari_pts[i];
    }
    dst[8] = (int32_t)st.stat_rounds;

    if (do_reset[k]) {
        ShantenTables tbl{suit_key, honor_key, suit_vec, honor_vec};
        init_game(st, new_seeds[k], (uint8_t)round_mode, tbl);
        compute_legal_mask(st, tbl, out_legal + (size_t)b * NUM_ACTIONS);
        out_player[b] = (int8_t)st.current_player;
        out_done[b] = st.done;
        for (int i = 0; i < 4; ++i) {
            out_scores[b * 4 + i] = st.scores[i];
            out_ranks[b * 4 + i] = st.ranks[i];
        }
    }
}
