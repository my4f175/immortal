#pragma once
#include "state.cuh"

// Count doras (dora + akadora + optional uradora) for seat p, given concealed hands[p] ALREADY includes winning tile.
__device__ __forceinline__ uint8_t count_player_doras(
    const TableState& st, int p, bool include_ura, uint8_t extra_aka_flag) {
    uint8_t total = 0;
    // Akadora from concealed hand + melds + ron winning tile (if ron)
    uint8_t aka_bits = st.hand_aka[p];
    total += (uint8_t)(((aka_bits >> 0) & 1) + ((aka_bits >> 1) & 1) + ((aka_bits >> 2) & 1));
    total += extra_aka_flag;
    for (int i = 0; i < st.meld_cnt[p]; ++i) {
        uint8_t ma = meld_aka_mask(st.melds[p][i]);
        total += (uint8_t)(((ma >> 0) & 1) + ((ma >> 1) & 1) + ((ma >> 2) & 1));
    }

    // Build full tile counts (concealed + all melds)
    uint8_t full[34];
    #pragma unroll
    for (int t = 0; t < 34; ++t) full[t] = st.hands[p][t];
    for (int i = 0; i < st.meld_cnt[p]; ++i) {
        uint32_t m = st.melds[p][i];
        uint8_t mt = meld_type(m);
        uint8_t bt = meld_base(m);
        if (mt == MELD_CHI) {
            full[bt]++; full[bt + 1]++; full[bt + 2]++;
        } else if (mt == MELD_PON) {
            full[bt] += 3;
        } else {
            full[bt] += 4;
        }
    }

    // Revealed dora indicators at wall[4, 6, 8, 10, 12]
    for (int d = 0; d < st.dora_cnt; ++d) {
        uint8_t dt = dora_next(st.wall[4 + d * 2] >> 2);
        total += full[dt];
    }
    if (include_ura && st.riichi[p] > 0) {
        for (int d = 0; d < st.dora_cnt; ++d) {
            uint8_t ut = dora_next(st.wall[5 + d * 2] >> 2);
            total += full[ut];
        }
    }
    return total;
}

// Build AgariInput for seat p winning on tile wt (is_ron=0 -> wt already in hands[p]; is_ron=1 -> temporarily add wt).
__device__ __noinline__ AgariResult evaluate_player_agari(
    const TableState& st, int p, uint8_t wt, bool is_ron, bool is_chankan,
    bool include_dora_ura, uint8_t ron_aka_flag) {
    AgariInput in;
    #pragma unroll
    for (int t = 0; t < 34; ++t) in.tiles[t] = st.hands[p][t];
    if (is_ron) in.tiles[wt]++;

    in.n_chi = 0; in.n_pon = 0; in.n_minkan = 0; in.n_ankan = 0;
    for (int i = 0; i < st.meld_cnt[p]; ++i) {
        uint32_t m = st.melds[p][i];
        uint8_t mt = meld_type(m);
        uint8_t bt = meld_base(m);
        if (mt == MELD_CHI) in.chis[in.n_chi++] = bt;
        else if (mt == MELD_PON) in.pons[in.n_pon++] = bt;
        else if (mt == MELD_ANKAN) in.ankans[in.n_ankan++] = bt;
        else in.minkans[in.n_minkan++] = bt;
    }

    bool is_menzen = (st.open_meld_cnt[p] == 0);
    in.bakaze = bakaze_of(st);
    in.jikaze = jikaze_of(st, p);
    in.winning_tile = wt;
    in.is_ron = is_ron ? 1 : 0;
    in.is_oya = (p == st.dealer) ? 1 : 0;

    uint8_t add_han = 0;
    uint8_t extra_ym = 0;
    if (st.riichi[p] == 1) add_han += 1;
    else if (st.riichi[p] == 2) add_han += 2;
    if (st.ippatsu[p]) add_han += 1;
    if (!is_ron && is_menzen) add_han += 1; // Menzen Tsumo
    if (!is_ron && st.is_rinshan) add_han += 1; // Rinshan Kaihou
    if (is_ron && is_chankan) add_han += 1; // Chankan
    if (live_tiles_left(st) == 0 && !st.is_rinshan && !is_chankan) add_han += 1; // Haitei / Houtei
    if (!is_ron && !st.any_call_made && st.first_turn_open[p]) extra_ym = 1; // Tenhou / Chiihou

    in.additional_han = add_han;
    in.extra_yakuman = extra_ym;
    if (include_dora_ura) {
        // Note: if is_ron, wt wasn't in st.hands[p] yet, so add dora check for wt if needed
        uint8_t dc = count_player_doras(st, p, true, is_ron ? ron_aka_flag : 0);
        if (is_ron) {
            for (int d = 0; d < st.dora_cnt; ++d) {
                if (dora_next(st.wall[4 + d * 2] >> 2) == wt) dc++;
                if (st.riichi[p] > 0 && dora_next(st.wall[5 + d * 2] >> 2) == wt) dc++;
            }
        }
        in.dora_count = dc;
    } else {
        in.dora_count = 0;
    }
    return calc_agari(in);
}

// Check if seat p can legally Ron tile wt (from turn_actor) in current state.
__device__ __noinline__ bool can_player_ron(
    const TableState& st, int p, uint8_t wt, uint8_t chankan_kind) {
    if (st.furiten_temp[p] || st.furiten_riichi[p]) return false;
    if ((st.wait_mask[p] & (1ULL << wt)) == 0ULL) return false;
    if ((st.wait_mask[p] & st.river_mask[p]) != 0ULL) return false; // Discard furiten!

    // Ankan chankan is ONLY legal for Kokushi Musou!
    if (chankan_kind == 2) {
        if (st.open_meld_cnt[p] > 0 || st.meld_cnt[p] > 0) return false;
        uint8_t h[34];
        for (int i = 0; i < 34; ++i) h[i] = st.hands[p][i];
        h[wt]++;
        return calc_shanten_kokushi(h) == -1;
    }

    AgariResult r = evaluate_player_agari(st, p, wt, true, chankan_kind == 1, false, 0);
    return r.valid != 0;
}

// Check if ankan of tile t while in Riichi is legal (does not change waits or meld structure).
__device__ __noinline__ bool can_riichi_ankan(
    const TableState& st, const ShantenTables& tbl, int p, uint8_t t) {
    // Must be the tile just drawn
    if (t != st.last_draw_tile) return false;
    // Wait mask before ankan (13-tile hand without drawn tile t) is st.wait_mask[p].
    // After ankan, remove 4 copies of t -> hand has 3*(len_div3-1)+1 tiles.
    uint8_t h_after[34];
    for (int i = 0; i < 34; ++i) h_after[i] = st.hands[p][i];
    h_after[t] -= 4;
    int len_after = 4 - ((int)st.meld_cnt[p] + 1);
    uint64_t w_after = calc_wait_mask(tbl, h_after, len_after);
    if (w_after == 0ULL || w_after != st.wait_mask[p]) return false;

    // Also verify every decomposition of the winning hand for every wait tile didn't use t in a run/pair:
    // Tenhou exact rule: the wait set stays identical AND tile t cannot be part of a shuntsu or pair
    // in ANY valid winning decomposition of the pre-ankan 13-tile hand + wait w.
    // Checking wait equality + verifying t was purely a triplet in pre-ankan decompositions:
    uint8_t h_before[34];
    for (int i = 0; i < 34; ++i) h_before[i] = st.hands[p][i];
    h_before[t] -= 1; // 13-tile hand
    for (int w = 0; w < 34; ++w) {
        if ((w_after & (1ULL << w)) == 0ULL) continue;
        h_before[w]++;
        // If tile t is in suit s (numbered), check if removing 3 copies of t still allows ALL decompositions?
        // Actually Tenhou forbids riichi ankan if ANY decomposition of (h_before + w) uses t as non-triplet!
        // Equivalently, in suit s of t, check if suit(h_before+w) has any decomposition where t is NOT in kotsu!
        if (t < 27) {
            int base = (t / 9) * 9;
            int local = t % 9;
            SuitDecomp sd[8];
            int nd = decompose_numbered_suit(h_before + base, sd);
            for (int d = 0; d < nd; ++d) {
                bool has_k = false;
                for (int k = 0; k < sd[d].n_k; ++k) if (sd[d].kotsu[k] == local) has_k = true;
                if (!has_k) { h_before[w]--; return false; }
            }
        }
        h_before[w]--;
    }
    return true;
}

// Helper: can seat p discard tile t34 (red or non-red) right now?
__device__ __forceinline__ void mark_discard_actions(
    const TableState& st, int p, uint8_t mask[NUM_ACTIONS],
    uint8_t forbid1, uint8_t forbid2) {
    for (int t = 0; t < 34; ++t) {
        uint8_t c = st.hands[p][t];
        if (c == 0) continue;
        if (t == forbid1 || t == forbid2) continue;
        int rs = red_suit_of_tile((uint8_t)t);
        if (rs >= 0 && ((st.hand_aka[p] >> rs) & 1)) {
            mask[34 + rs] = 1; // Can discard red 5
            if (c >= 2) mask[t] = 1; // Also holds normal 5
        } else {
            mask[t] = 1;
        }
    }
}

// Compute complete 85-action legal mask for current_player in current phase.
__device__ __noinline__ void compute_legal_mask_for(
    const TableState& st, const ShantenTables& tbl, int p, uint8_t phase, uint8_t mask[NUM_ACTIONS]) {
    #pragma unroll
    for (int i = 0; i < NUM_ACTIONS; ++i) mask[i] = 0;
    if (st.done || phase == PHASE_DONE) return;
    int len_div3 = 4 - (int)st.meld_cnt[p];

    if (phase == PHASE_TURN) {
        // 1. Tsumo Agari (action 81)
        if (calc_shanten_all(tbl, st.hands[p], len_div3) == -1) {
            AgariResult r = evaluate_player_agari(st, p, st.last_draw_tile, false, false, false, 0);
            if (r.valid) mask[81] = 1;
        }

        // 2. Kyuushu Kyuuhai (action 83): first turn, no calls made, >= 9 distinct terminals/honors
        if (!st.any_call_made && st.first_turn_open[p]) {
            const int YAO[13] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
            int ycnt = 0;
            for (int i = 0; i < 13; ++i) ycnt += (st.hands[p][YAO[i]] > 0);
            if (ycnt >= 9) mask[83] = 1;
        }

        // 3. Discards (if already in Riichi, MUST tsumogiri last_draw_tile!)
        if (st.riichi[p] > 0) {
            uint8_t dt = st.last_draw_tile;
            int rs = red_suit_of_tile(dt);
            if (st.last_draw_aka && rs >= 0) mask[34 + rs] = 1;
            else mask[dt] = 1;
        } else {
            mark_discard_actions(st, p, mask, 255, 255);
        }

        // 4. Riichi declaration (action 37): menzen, not already riichi, score>=1000, live>=4, >=1 tenpai discard
        if (st.riichi[p] == 0 && st.open_meld_cnt[p] == 0 && st.scores[p] >= 1000 && live_tiles_left(st) >= 4) {
            uint8_t tmp[34];
            for (int i = 0; i < 34; ++i) tmp[i] = st.hands[p][i];
            for (int t = 0; t < 34; ++t) {
                if (tmp[t] == 0) continue;
                tmp[t]--;
                if (calc_shanten_all(tbl, tmp, len_div3) == 0) {
                    mask[37] = 1;
                    tmp[t]++;
                    break;
                }
                tmp[t]++;
            }
        }

        // 5. Ankan / Kakan (actions 47..80): kan_cnt < 4 and live_tiles_left > 0
        if (st.kan_cnt < 4 && live_tiles_left(st) > 0) {
            // Ankan: 4 copies in concealed hand
            for (int t = 0; t < 34; ++t) {
                if (st.hands[p][t] == 4) {
                    if (st.riichi[p] == 0 || can_riichi_ankan(st, tbl, p, (uint8_t)t)) {
                        mask[47 + t] = 1;
                    }
                }
            }
            // Kakan: not in riichi, holds 4th copy of an existing PON
            if (st.riichi[p] == 0) {
                for (int i = 0; i < st.meld_cnt[p]; ++i) {
                    uint32_t m = st.melds[p][i];
                    if (meld_type(m) == MELD_PON) {
                        uint8_t bt = meld_base(m);
                        if (st.hands[p][bt] >= 1) mask[47 + bt] = 1;
                    }
                }
            }
        }
    } else if (phase == PHASE_RIICHI_DISCARD) {
        // Only discards that leave shanten == 0
        uint8_t tmp[34];
        for (int i = 0; i < 34; ++i) tmp[i] = st.hands[p][i];
        for (int t = 0; t < 34; ++t) {
            uint8_t c = tmp[t];
            if (c == 0) continue;
            tmp[t]--;
            bool ok = (calc_shanten_all(tbl, tmp, len_div3) == 0);
            tmp[t]++;
            if (!ok) continue;
            int rs = red_suit_of_tile((uint8_t)t);
            if (rs >= 0 && ((st.hand_aka[p] >> rs) & 1)) {
                mask[34 + rs] = 1;
                if (c >= 2) mask[t] = 1;
            } else {
                mask[t] = 1;
            }
        }
    } else if (phase == PHASE_POST_CALL_DISCARD) {
        mark_discard_actions(st, p, mask, st.kuikae_forbid1, st.kuikae_forbid2);
    } else if (phase == PHASE_RESPONSE) {
        mask[84] = 1; // Always legal to Pass
        uint8_t wt = st.last_discard_tile;

        // 1. Ron (action 82)
        if (can_player_ron(st, p, wt, st.is_chankan)) {
            mask[82] = 1;
        }

        // Calls only on normal discard (not chankan), not in riichi, and live_tiles_left > 0
        if (st.is_chankan == 0 && st.riichi[p] == 0 && live_tiles_left(st) > 0) {
            uint8_t cnt = st.hands[p][wt];
            int rs_wt = red_suit_of_tile(wt);
            bool has_red_wt = (rs_wt >= 0) && (((st.hand_aka[p] >> rs_wt) & 1) != 0);

            // 2. Pon (44 normal, 45 red) 鈥?check that after pon there is at least 1 legal non-kuikae discard!
            if (cnt >= 2) {
                // Check if hand has any tile other than wt (always true unless 14-tile edge case with 4 copies? With 2+ tiles left, check!)
                bool has_other = false;
                for (int t = 0; t < 34; ++t) if (t != wt && st.hands[p][t] > 0) { has_other = true; break; }
                if (has_other) {
                    if (has_red_wt) {
                        mask[45] = 1; // Use red 5 in pon
                        if (cnt >= 3) mask[44] = 1; // Can also pon using 2 normal 5s keeping red 5 in hand
                    } else {
                        mask[44] = 1;
                    }
                }
            }

            // 3. Daiminkan (46)
            if (cnt == 3 && st.kan_cnt < 4) {
                mask[46] = 1;
            }

            // 4. Chi (38..43): only shimocha ((turn_actor + 1) & 3 == p) and numbered tile wt < 27
            if (((st.turn_actor + 1) & 3) == p && wt < 27) {
                uint8_t suit = wt / 9;
                uint8_t num = wt % 9;
                uint8_t base_s = suit * 9;
                uint8_t f5 = base_s + 4;
                bool has_red_s = ((st.hand_aka[p] >> suit) & 1) != 0;

                // Helper lambda to check if chi (a, b) from hand leaves at least 1 non-kuikae discard
                auto chi_has_discard = [&](uint8_t a, uint8_t b, uint8_t forb1, uint8_t forb2) -> bool {
                    for (int t = 0; t < 34; ++t) {
                        if (t == forb1 || t == forb2) continue;
                        int rem = (int)st.hands[p][t] - (t == a ? 1 : 0) - (t == b ? 1 : 0);
                        if (rem > 0) return true;
                    }
                    return false;
                };

                // Chi-Low: [wt, wt+1, wt+2] (needs num <= 6)
                if (num <= 6 && st.hands[p][wt + 1] > 0 && st.hands[p][wt + 2] > 0) {
                    uint8_t f2 = (num <= 5) ? (uint8_t)(wt + 3) : 255;
                    if (chi_has_discard(wt + 1, wt + 2, wt, f2)) {
                        bool uses_5 = (wt + 1 == f5 || wt + 2 == f5);
                        if (uses_5 && has_red_s) {
                            mask[41] = 1;
                            if (st.hands[p][f5] >= 2) mask[38] = 1;
                        } else {
                            mask[38] = 1;
                        }
                    }
                }
                // Chi-Mid: [wt-1, wt, wt+1] (needs 1 <= num <= 7)
                if (num >= 1 && num <= 7 && st.hands[p][wt - 1] > 0 && st.hands[p][wt + 1] > 0) {
                    if (chi_has_discard(wt - 1, wt + 1, wt, 255)) {
                        bool uses_5 = (wt - 1 == f5 || wt + 1 == f5);
                        if (uses_5 && has_red_s) {
                            mask[42] = 1;
                            if (st.hands[p][f5] >= 2) mask[39] = 1;
                        } else {
                            mask[39] = 1;
                        }
                    }
                }
                // Chi-High: [wt-2, wt-1, wt] (needs num >= 2)
                if (num >= 2 && st.hands[p][wt - 2] > 0 && st.hands[p][wt - 1] > 0) {
                    uint8_t f2 = (num >= 3) ? (uint8_t)(wt - 3) : 255;
                    if (chi_has_discard(wt - 2, wt - 1, wt, f2)) {
                        bool uses_5 = (wt - 2 == f5 || wt - 1 == f5);
                        if (uses_5 && has_red_s) {
                            mask[43] = 1;
                            if (st.hands[p][f5] >= 2) mask[40] = 1;
                        } else {
                            mask[40] = 1;
                        }
                    }
                }
            }
        }
    }
}

// Compute 4-bit mask of seats that have at least one non-Pass response to current discard/chankan.
__device__ __forceinline__ void compute_legal_mask(
    const TableState& st, const ShantenTables& tbl, uint8_t mask[NUM_ACTIONS]) {
    compute_legal_mask_for(st, tbl, (int)st.current_player, st.phase, mask);
}

__device__ __noinline__ uint8_t compute_pending_responses(
    const TableState& st, const ShantenTables& tbl) {
    uint8_t pending = 0;
    uint8_t m[NUM_ACTIONS];
    for (int off = 1; off <= 3; ++off) {
        int p = (st.turn_actor + off) & 3;
        compute_legal_mask_for(st, tbl, p, PHASE_RESPONSE, m);
        bool any = (m[82] != 0);
        if (!any && st.is_chankan == 0) {
            for (int a = 38; a <= 46; ++a) if (m[a]) { any = true; break; }
        }
        if (any) pending |= (uint8_t)(1u << p);
    }
    return pending;
}
