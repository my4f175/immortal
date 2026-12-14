#include "legal.cuh"

// GPU-Native Epsilon-Prism v2 Tokenizer reading directly from ImmortalEnv TableState!
// Outputs dense padded tensors directly into GPU memory for PrismV2Network (ZERO CPU copy!).
//
// Dimensions per batch row b in [0, B):
//   MAX_E = 110 (max public events; we dynamically track max_e across batch via atomicMax!)
//   MAX_A = 48  (max Prism actions per decision: e.g., up to 14 discards + 14 riichi + 4 kans + tsumo + kyuushu <= 36)
//   MAX_T = 96  (max transitions per decision: turn <= 36; response chi/pon <= 7*11 + 3 <= 80)

static constexpr int PRISM_MAX_E = 110;
static constexpr int PRISM_MAX_A = 48;
static constexpr int PRISM_MAX_T = 96;

// PassGrade base points (12 scored grades: HAN1_FU30..YAKUMAN -> enum ordinals 1..12, ids 2..13)
__device__ __constant__ int32_t PASS_BASE_PTS[12] = {
    240, 320, 480, 640, 960, 1280, 1920, 2000, 3000, 4000, 6000, 8000
};

__device__ __constant__ float TENHOU_UTIL[4] = {
    0.66666667f, 0.33333333f, 0.0f, -1.0f
};

// ActionRole enum (TENHOU_4P):
static constexpr uint8_t P_ROLE_DISCARD = 0;
static constexpr uint8_t P_ROLE_RIICHI  = 1;
static constexpr uint8_t P_ROLE_CALL    = 2;
static constexpr uint8_t P_ROLE_KAN     = 3;
static constexpr uint8_t P_ROLE_TSUMO   = 4;
static constexpr uint8_t P_ROLE_RON     = 5;
static constexpr uint8_t P_ROLE_KYUSHU  = 6;
static constexpr uint8_t P_ROLE_PASS    = 7;

// Action.Type enum (TENHOU_4P, +1 for ENUM coding):
//   1=DAHAI, 2=CHI, 3=PON, 4=DAIMINKAN, 5=ANKAN, 6=KAKAN,
//   7=RIICHI_DAHAI, 8=TSUMO_AGARI, 9=RON_AGARI, 10=PASS, 11=KYUSHU_KYUHAI
static constexpr uint8_t ACT_T_DAHAI        = 1;
static constexpr uint8_t ACT_T_CHI          = 2;
static constexpr uint8_t ACT_T_PON          = 3;
static constexpr uint8_t ACT_T_DAIMINKAN    = 4;
static constexpr uint8_t ACT_T_ANKAN        = 5;
static constexpr uint8_t ACT_T_KAKAN        = 6;
static constexpr uint8_t ACT_T_RIICHI_DAHAI = 7;
static constexpr uint8_t ACT_T_TSUMO        = 8;
static constexpr uint8_t ACT_T_RON          = 9;
static constexpr uint8_t ACT_T_PASS         = 10;
static constexpr uint8_t ACT_T_KYUSHU       = 11;

// Action.TileSelection enum (+1):
//   1=NOT_APPLICABLE, 2=NON_AKA, 3=AKA, 4=TSUMOGIRI, 5=TSUMOGIRI_AKA
__device__ __forceinline__ uint8_t tile_sel_code(bool red, bool tsumogiri) {
    if (tsumogiri) return red ? 5 : 4;
    return red ? 3 : 2;
}

// Compute ScoreLadder PassGrade ENUM value (1=NOT_NEEDED, 2..13=grades, 14=UNREACHABLE)
__device__ __noinline__ uint8_t compute_pass_grade(
    const int32_t scores[4], int abs_dealer, int honba, int kyotaku,
    int abs_w, int abs_l, bool is_tsumo, bool opponent_pays) {
    auto above = [](int32_t sa, int ia, int32_t sb, int ib) {
        return (sa > sb) || (sa == sb && ia < ib);
    };
    if (above(scores[abs_w], abs_w, scores[abs_l], abs_l)) return 1; // NOT_NEEDED
    bool w_oya = (abs_w == abs_dealer);
    bool l_oya = (abs_l == abs_dealer);
    for (int g = 0; g < 12; ++g) {
        int32_t bp = PASS_BASE_PTS[g];
        int32_t gain = 0, loss = 0;
        if (!is_tsumo) {
            int32_t pay = ceil100(bp * (w_oya ? 6 : 4));
            gain = pay + honba * 300 + kyotaku * 1000;
            loss = opponent_pays ? (pay + honba * 300) : 0;
        } else {
            if (w_oya) {
                int32_t each = ceil100(bp * 2);
                gain = each * 3 + honba * 300 + kyotaku * 1000;
                loss = each + honba * 100;
            } else {
                int32_t op = ceil100(bp * 2);
                int32_t kp = ceil100(bp);
                gain = op + kp * 2 + honba * 300 + kyotaku * 1000;
                loss = (l_oya ? op : kp) + honba * 100;
            }
        }
        if (above(scores[abs_w] + gain, abs_w, scores[abs_l] - loss, abs_l)) {
            return (uint8_t)(2 + g);
        }
    }
    return 14; // UNREACHABLE
}

// Compute exact ukeire bitmask (34-bit) for a 3n+1 hand `h` with `len_div3 = 4 - melds` and current shanten `cur_s`.
__device__ __noinline__ uint64_t calc_ukeire_mask(
    const ShantenTables& tbl, const uint8_t h[34], int len_div3, int cur_s, const uint8_t owned_total[34]) {
    if (cur_s == 0) {
        uint64_t wm = calc_wait_mask(tbl, h, len_div3);
        // Remove 5th copies including melds
        for (int t = 0; t < 34; ++t) if (owned_total[t] >= 4) wm &= ~(1ULL << t);
        return wm;
    }
    uint64_t mask = 0ULL;
    uint8_t tmp[34];
    #pragma unroll
    for (int i = 0; i < 34; ++i) tmp[i] = h[i];
    // Pre-mark candidate neighborhood tiles (within +-2 in suit, or present, or terminals for kokushi)
    int c0 = base5_9(h), c1 = base5_9(h + 9), c2 = base5_9(h + 18), ch = base5_7(h + 27);
    const int POW5_9[9] = {390625, 78125, 15625, 3125, 625, 125, 25, 5, 1};
    const int POW5_7[7] = {15625, 3125, 625, 125, 25, 5, 1};

    int sn = calc_shanten_normal_codes(tbl, c0, c1, c2, ch, len_div3);
    int sc = (len_div3 == 4) ? calc_shanten_chiitoi(h) : 99;
    int sk = (len_div3 == 4) ? calc_shanten_kokushi(h) : 99;

    for (int t = 0; t < 34; ++t) {
        if (owned_total[t] >= 4 || h[t] >= 4) continue;
        bool improves = false;
        // Normal check: only tiles within +-2 of existing tile in same suit (or count>0 for honors) can improve normal shanten
        if (sn == cur_s) {
            bool near = (h[t] > 0);
            if (!near && t < 27) {
                int n = t % 9;
                if (n >= 1 && h[t - 1] > 0) near = true;
                else if (n <= 7 && h[t + 1] > 0) near = true;
                else if (n >= 2 && h[t - 2] > 0) near = true;
                else if (n <= 6 && h[t + 2] > 0) near = true;
            }
            if (near) {
                int ns;
                if (t < 9)       ns = calc_shanten_normal_codes(tbl, c0 + POW5_9[t], c1, c2, ch, len_div3);
                else if (t < 18) ns = calc_shanten_normal_codes(tbl, c0, c1 + POW5_9[t - 9], c2, ch, len_div3);
                else if (t < 27) ns = calc_shanten_normal_codes(tbl, c0, c1, c2 + POW5_9[t - 18], ch, len_div3);
                else             ns = calc_shanten_normal_codes(tbl, c0, c1, c2, ch + POW5_7[t - 27], len_div3);
                if (ns < cur_s) improves = true;
            }
        }
        if (!improves && sc == cur_s) {
            // Chiitoi improves if h[t] == 1 (creates pair) or h[t]==0 when kinds<7
            tmp[t]++;
            if (calc_shanten_chiitoi(tmp) < cur_s) improves = true;
            tmp[t]--;
        }
        if (!improves && sk == cur_s && is_yaokyuu_tile((uint8_t)t)) {
            tmp[t]++;
            if (calc_shanten_kokushi(tmp) < cur_s) improves = true;
            tmp[t]--;
        }
        if (improves) mask |= (1ULL << t);
    }
    return mask;
}

// Compute hitWithin(1..3) hypergeometric probability
__device__ __forceinline__ float hit_within(int total_unseen, int live, int draws) {
    if (live <= 0 || total_unseen <= 0) return 0.0f;
    float miss = 1.0f;
    for (int d = 0; d < draws; ++d) {
        if (total_unseen - live <= d) return 1.0f;
        miss *= (float)(total_unseen - live - d) / (float)(total_unseen - d);
    }
    return 1.0f - miss;
}

// Encode Fu exactly as ObservationSchema.encodeFu
__device__ __forceinline__ uint8_t encode_fu_prism(uint8_t han, uint8_t fu, uint8_t yakuman) {
    if (yakuman > 0 || fu == 0) return 0;
    if (han >= 3 && fu > 110) return 11;
    if (fu == 20) return 1;
    if (fu == 25) return 2;
    int c = fu / 10;
    if (c < 3) c = 3;
    if (c > 11) c = 11;
    return (uint8_t)c;
}

// Check if winning with resulting scores finishes the hanchan (exact Progression.finishes for TENHOU_4P)
__device__ __forceinline__ bool check_finishes_hanchan(
    int kyoku, const int32_t after_scores[4], bool dealer_continues, int round_mode) {
    if (round_mode == 0) return true;
    for (int i = 0; i < 4; ++i) if (after_scores[i] < 0) return true;
    int last_reg = (round_mode == 1) ? 3 : 7;
    int max_k    = (round_mode == 1) ? 7 : 11;
    if (kyoku < last_reg) return false;
    uint8_t rk[4];
    compute_ranks(after_scores, rk);
    int dealer = kyoku & 3;
    if (dealer_continues) {
        return (rk[dealer] == 0 && after_scores[dealer] >= 30000);
    } else {
        int32_t mx = after_scores[0];
        for (int i = 1; i < 4; ++i) if (after_scores[i] > mx) mx = after_scores[i];
        return (mx >= 30000 || kyoku >= max_k);
    }
}

// Project tenpai wait values (exact WaitProjection.java -> 8 DiscardExact values + per-wait WaitClass)
__device__ __noinline__ void project_tenpai_waits(
    const TableState& st, int me,
    const uint8_t after_h[34], uint8_t after_aka,
    const uint32_t after_melds[4], uint8_t after_mcnt, uint8_t after_omcnt,
    uint64_t wait_mask,
    const uint8_t unseen[34], uint8_t unseen_aka_mask,
    uint8_t riichi_state, bool declares_riichi, bool ron_blocked,
    float out_exact[8],       // normalized DiscardExact[0..7]
    uint8_t out_wclass[34],   // 0=none, 1=TSUMO_ONLY, 2=HAN_1_2, 3=HAN_3_5, 4=HAN_6_PLUS
    int& out_live_ron_yaku,
    int& out_live_tsumo_yaku) {

    for (int i = 0; i < 8; ++i) out_exact[i] = 0.0f;
    for (int i = 0; i < 34; ++i) out_wclass[i] = 0;
    out_live_ron_yaku = 0;
    out_live_tsumo_yaku = 0;
    if (wait_mask == 0ULL) return;

    int live_waits = 0;
    for (int t = 0; t < 34; ++t) if ((wait_mask >> t) & 1ULL) live_waits += unseen[t];

    out_exact[0] = 1.0f;                  // TENPAI
    out_exact[1] = (float)live_waits / 16.0f; // LIVE_WAITS / 16

    // Precompute base dora count of after_h + after_melds (no winning tile yet)
    uint8_t base_dora = (uint8_t)(((after_aka >> 0) & 1) + ((after_aka >> 1) & 1) + ((after_aka >> 2) & 1));
    uint8_t full[34];
    for (int i = 0; i < 34; ++i) full[i] = after_h[i];
    for (int i = 0; i < after_mcnt; ++i) {
        uint32_t m = after_melds[i];
        uint8_t mt = meld_type(m), bt = meld_base(m), ma = meld_aka_mask(m);
        base_dora += (uint8_t)(((ma >> 0) & 1) + ((ma >> 1) & 1) + ((ma >> 2) & 1));
        if (mt == MELD_CHI) { full[bt]++; full[bt + 1]++; full[bt + 2]++; }
        else if (mt == MELD_PON) full[bt] += 3;
        else full[bt] += 4;
    }
    uint8_t dora_tiles[5];
    for (int d = 0; d < st.dora_cnt; ++d) {
        dora_tiles[d] = dora_next(st.wall[4 + d * 2] >> 2);
        base_dora += full[dora_tiles[d]];
    }

    AgariInput ain;
    for (int i = 0; i < 34; ++i) ain.tiles[i] = after_h[i];
    ain.n_chi = 0; ain.n_pon = 0; ain.n_minkan = 0; ain.n_ankan = 0;
    for (int i = 0; i < after_mcnt; ++i) {
        uint32_t m = after_melds[i];
        uint8_t mt = meld_type(m), bt = meld_base(m);
        if (mt == MELD_CHI) ain.chis[ain.n_chi++] = bt;
        else if (mt == MELD_PON) ain.pons[ain.n_pon++] = bt;
        else if (mt == MELD_ANKAN) ain.ankans[ain.n_ankan++] = bt;
        else ain.minkans[ain.n_minkan++] = bt;
    }
    ain.bakaze = bakaze_of(st);
    ain.jikaze = jikaze_of(st, me);
    ain.is_oya = (me == st.dealer) ? 1 : 0;
    ain.extra_yakuman = 0;
    bool is_menzen = (after_omcnt == 0);
    bool me_dealer = (me == st.dealer);

    int64_t ron_w = 0, ron_pts = 0, ron_ends = 0;
    double  ron_util = 0.0;
    int64_t tsu_w = 0, tsu_pts = 0, tsu_ends = 0;
    double  tsu_util = 0.0;

    for (int w = 0; w < 34; ++w) {
        if (((wait_mask >> w) & 1ULL) == 0ULL) continue;
        ain.tiles[w]++;
        ain.winning_tile = (uint8_t)w;
        uint8_t wt_dora = 0;
        for (int d = 0; d < st.dora_cnt; ++d) if (dora_tiles[d] == w) wt_dora++;

        int rs = red_suit_of_tile((uint8_t)w);
        int red_copies = (rs >= 0 && ((unseen_aka_mask >> rs) & 1)) ? 1 : 0;
        int norm_copies = (int)unseen[w] - red_copies;
        if (norm_copies < 0) norm_copies = 0;

        // First evaluate DAMA ron/tsumo for LIVE_RON_YAKU_WAITS & LIVE_TSUMO_YAKU_WAITS
        ain.is_ron = 1; ain.additional_han = 0; ain.dora_count = base_dora + wt_dora;
        AgariResult dama_ron = calc_agari(ain);
        if (dama_ron.valid) out_live_ron_yaku += unseen[w];
        ain.is_ron = 0; ain.additional_han = is_menzen ? 1 : 0; ain.dora_count = base_dora + wt_dora;
        AgariResult dama_tsu = calc_agari(ain);
        if (dama_tsu.valid) out_live_tsumo_yaku += unseen[w];

        // Evaluate in transition's stance (riichi_state: 0=dama, 1=riichi, 2=double_riichi)
        uint8_t r_han = riichi_state;
        AgariResult st_ron, st_tsu;
        if (r_han == 0) {
            st_ron = dama_ron;
            st_tsu = dama_tsu;
        } else {
            ain.is_ron = 1; ain.additional_han = r_han; ain.dora_count = base_dora + wt_dora;
            st_ron = calc_agari(ain);
            ain.is_ron = 0; ain.additional_han = r_han + (is_menzen ? 1 : 0); ain.dora_count = base_dora + wt_dora;
            st_tsu = calc_agari(ain);
        }

        // WaitClass (based on stance ron han without red/ura; if no ron yaku, check tsumo!)
        if (st_ron.valid) {
            if (st_ron.yakuman > 0 || st_ron.han >= 6) out_wclass[w] = 4;      // HAN_6_PLUS
            else if (st_ron.han >= 3)                  out_wclass[w] = 3;      // HAN_3_5
            else                                       out_wclass[w] = 2;      // HAN_1_2
        } else if (st_tsu.valid) {
            out_wclass[w] = 1; // TSUMO_ONLY
        }

        // Project Ron & Tsumo outcomes for normal & red copies
        for (int is_r = 0; is_r < 2; ++is_r) {
            int copies = is_r ? red_copies : norm_copies;
            if (copies <= 0) continue;

            // Ron
            if (!ron_blocked) {
                AgariResult rr = st_ron;
                if (is_r && rr.valid && rr.yakuman == 0) {
                    ain.is_ron = 1; ain.additional_han = r_han; ain.dora_count = base_dora + wt_dora + 1;
                    rr = calc_agari(ain);
                }
                if (rr.valid) {
                    int32_t pay = rr.ron_pay + (int32_t)st.honba * 300;
                    int32_t sticks = (int32_t)st.kyotaku * 1000;
                    for (int from = 1; from < 4; ++from) {
                        int loser = (me + from) & 3;
                        int32_t af[4];
                        for (int k = 0; k < 4; ++k) af[k] = st.scores[k];
                        af[me] += pay + sticks;
                        af[loser] -= pay;
                        ron_w += copies;
                        ron_pts += (int64_t)copies * (pay + sticks);
                        if (check_finishes_hanchan(st.kyoku, af, me_dealer, st.round_mode)) {
                            uint8_t rk[4]; compute_ranks(af, rk);
                            ron_ends += copies;
                            ron_util += (double)copies * (double)TENHOU_UTIL[rk[me]];
                        }
                    }
                }
            }

            // Tsumo
            {
                AgariResult rt = st_tsu;
                if (is_r && rt.valid && rt.yakuman == 0) {
                    ain.is_ron = 0; ain.additional_han = r_han + (is_menzen ? 1 : 0); ain.dora_count = base_dora + wt_dora + 1;
                    rt = calc_agari(ain);
                }
                if (rt.valid) {
                    int32_t af[4];
                    for (int k = 0; k < 4; ++k) af[k] = st.scores[k];
                    int32_t sticks = (int32_t)st.kyotaku * 1000;
                    int32_t gain = 0;
                    if (me_dealer) {
                        int32_t each = rt.tsumo_ko_pay + (int32_t)st.honba * 100;
                        gain = each * 3 + sticks;
                        af[me] += gain;
                        for (int k = 0; k < 4; ++k) if (k != me) af[k] -= each;
                    } else {
                        int32_t op = rt.tsumo_oya_pay + (int32_t)st.honba * 100;
                        int32_t kp = rt.tsumo_ko_pay + (int32_t)st.honba * 100;
                        gain = op + kp * 2 + sticks;
                        af[me] += gain;
                        for (int k = 0; k < 4; ++k) if (k != me) af[k] -= (k == st.dealer) ? op : kp;
                    }
                    tsu_w += copies;
                    tsu_pts += (int64_t)copies * gain;
                    if (check_finishes_hanchan(st.kyoku, af, me_dealer, st.round_mode)) {
                        uint8_t rk[4]; compute_ranks(af, rk);
                        tsu_ends += copies;
                        tsu_util += (double)copies * (double)TENHOU_UTIL[rk[me]];
                    }
                }
            }
        }
        ain.tiles[w]--;
    }

    if (ron_w > 0) {
        out_exact[2] = (float)((double)ron_ends / (double)ron_w);
        out_exact[3] = (float)(ron_util / (double)ron_w);
        out_exact[4] = (float)((double)ron_pts / (double)ron_w) / 10000.0f;
    }
    if (tsu_w > 0) {
        out_exact[5] = (float)((double)tsu_ends / (double)tsu_w);
        out_exact[6] = (float)(tsu_util / (double)tsu_w);
        out_exact[7] = (float)((double)tsu_pts / (double)tsu_w) / 10000.0f;
    }
}

// =========================================================================
// Main GPU Kernel: Tokenize B active ImmortalEnv tables into Epsilon-Prism v2 tensors!
// =========================================================================
extern "C" __global__ void prism_tokenize_kernel(
    const TableState* __restrict__ states,
    const uint8_t*    __restrict__ legal_masks,    // [B, 85]
    const uint8_t*    __restrict__ suit_key,
    const uint8_t*    __restrict__ honor_key,
    const uint8_t*    __restrict__ suit_vec,
    const uint8_t*    __restrict__ honor_vec,
    // Outputs (zeroed by caller or written per-row):
    uint8_t*          __restrict__ round_cat,      // [B, 1, 21]
    float*            __restrict__ round_sca,      // [B, 1, 1]
    uint8_t*          __restrict__ seat_cat,       // [B, 4, 21]
    float*            __restrict__ seat_sca,       // [B, 4, 2]
    uint8_t*          __restrict__ tile_cat,       // [B, 34, 18]
    uint8_t*          __restrict__ event_cat,      // [B, PRISM_MAX_E, 12]
    float*            __restrict__ event_sca,      // [B, PRISM_MAX_E, 1]
    uint8_t*          __restrict__ token_mask,     // [B, 39 + PRISM_MAX_E]
    uint8_t*          __restrict__ rel_attr,       // [B, 39 + PRISM_MAX_E, 9]
    uint8_t*          __restrict__ trans_cat,      // [B, PRISM_MAX_T, 18]
    float*            __restrict__ trans_sca,      // [B, PRISM_MAX_T, 6]
    float*            __restrict__ discard_exact,  // [B, PRISM_MAX_T, 8]
    int64_t*          __restrict__ trans_codes,    // [B, PRISM_MAX_T, 39]
    uint8_t*          __restrict__ action_valid,   // [B, PRISM_MAX_A]
    int64_t*          __restrict__ action_role,    // [B, PRISM_MAX_A]
    int64_t*          __restrict__ action_t_start, // [B, PRISM_MAX_A]
    int64_t*          __restrict__ action_t_cnt,   // [B, PRISM_MAX_A]
    int64_t*          __restrict__ action_base,    // [B, PRISM_MAX_A]
    float*            __restrict__ action_exact,   // [B, PRISM_MAX_A, 10]
    int32_t*          __restrict__ action_env_id,  // [B, PRISM_MAX_A] -> ImmortalEnv action (or 100+a for RIICHI_DAHAI(a))
    int32_t*          __restrict__ batch_maxes,    // [3]: max_e, max_t, max_a across batch
    int B) {

    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    const TableState& st = states[b];
    if (st.done || st.phase == PHASE_DONE || st.phase == PHASE_RIICHI_DISCARD) {
        for (int i = 0; i < 39; ++i) token_mask[(size_t)b * (39 + PRISM_MAX_E) + i] = 1;
        return;
    }

    ShantenTables tbl{suit_key, honor_key, suit_vec, honor_vec};
    int me = st.current_player;
    const uint8_t* lmask = legal_masks + (size_t)b * NUM_ACTIONS;

    // ---------------------------------------------------------------------
    // 1. Visible & Unseen tile counts + Dora counts + Unseen Aka
    // ---------------------------------------------------------------------
    uint8_t visible[34];
    uint8_t dora_cnt_t[34];
    uint8_t owned_total[34];
    for (int t = 0; t < 34; ++t) {
        visible[t] = 0;
        dora_cnt_t[t] = 0;
        owned_total[t] = st.hands[me][t];
    }
    uint8_t seen_aka = st.hand_aka[me];

    // Revealed dora indicators
    for (int d = 0; d < st.dora_cnt; ++d) {
        uint8_t phys = st.wall[4 + d * 2];
        uint8_t ind = phys >> 2;
        visible[ind]++;
        dora_cnt_t[dora_next(ind)]++;
        if (is_red_phys(phys)) seen_aka |= (uint8_t)(1u << red_suit_of_tile(ind));
    }
    // Discards & Melds of all 4 seats
    for (int p = 0; p < 4; ++p) {
        for (int i = 0; i < st.discard_cnt[p]; ++i) {
            uint16_t d = st.discards[p][i];
            if ((d >> 9) & 1) continue; // called discards are counted in melds!
            uint8_t t = (uint8_t)(d & 63u);
            visible[t]++;
            if ((d >> 6) & 1) seen_aka |= (uint8_t)(1u << red_suit_of_tile(t));
        }
        for (int i = 0; i < st.meld_cnt[p]; ++i) {
            uint32_t m = st.melds[p][i];
            uint8_t mt = meld_type(m), bt = meld_base(m), ma = meld_aka_mask(m);
            seen_aka |= ma;
            if (mt == MELD_CHI) {
                visible[bt]++; visible[bt + 1]++; visible[bt + 2]++;
                if (p == me) { owned_total[bt]++; owned_total[bt + 1]++; owned_total[bt + 2]++; }
            } else if (mt == MELD_PON) {
                visible[bt] += 3;
                if (p == me) owned_total[bt] += 3;
            } else {
                visible[bt] += 4;
                if (p == me) owned_total[bt] += 4;
            }
        }
    }
    uint8_t unseen[34];
    int total_unseen = 0;
    for (int t = 0; t < 34; ++t) {
        int u = 4 - (int)visible[t] - (int)st.hands[me][t];
        unseen[t] = (uint8_t)(u > 0 ? u : 0);
        total_unseen += unseen[t];
    }
    uint8_t unseen_aka = (uint8_t)((~seen_aka) & 7u);

    // ---------------------------------------------------------------------
    // 2. SuitCanonicalizer (exact HAND -> MELDS -> INDICATORS -> EVENTS -> PHYSICAL)
    // ---------------------------------------------------------------------
    uint64_t hand_key[3];
    int first_meld[3] = {9999, 9999, 9999};
    int first_ev[3] = {9999, 9999, 9999};
    uint64_t ind_key[3] = {0, 0, 0};
    for (int s = 0; s < 3; ++s) {
        uint64_t tot = 0, cnts = 0;
        for (int n = 0; n < 9; ++n) {
            uint64_t c = st.hands[me][s * 9 + n];
            tot += c;
            cnts = (cnts << 3) | c;
        }
        uint64_t aka = (st.hand_aka[me] >> s) & 1u;
        hand_key[s] = (tot << 28) | (cnts << 1) | aka;
    }
    int n_ev = (st.event_cnt < PRISM_MAX_E) ? (int)st.event_cnt : PRISM_MAX_E;
    for (int e = 0; e < n_ev; ++e) {
        uint32_t ev = st.events[e];
        uint8_t kind = (uint8_t)(ev & 3u);
        uint8_t tile = (uint8_t)((ev >> 4) & 63u);
        if (tile < 27) {
            int s = tile / 9;
            if (e < first_ev[s]) first_ev[s] = e;
            if (kind == 1 && e < first_meld[s]) first_meld[s] = e;
        }
    }
    for (int d = 0; d < st.dora_cnt; ++d) {
        uint8_t phys = st.wall[4 + d * 2];
        uint8_t ind = phys >> 2;
        if (ind < 27) {
            int s = ind / 9;
            uint64_t code = (1ULL << 4) | (uint64_t)(ind % 9);
            ind_key[s] |= code << (5 * (4 - d) + 1);
            if (is_red_phys(phys)) ind_key[s] |= 1ULL;
        }
    }
    int ord[3] = {0, 1, 2};
    auto suit_less = [&](int a, int b) -> bool {
        if (hand_key[a] != hand_key[b]) return hand_key[a] > hand_key[b];
        if (first_meld[a] != first_meld[b]) return first_meld[a] < first_meld[b];
        if (ind_key[a] != ind_key[b]) return ind_key[a] > ind_key[b];
        if (first_ev[a] != first_ev[b]) return first_ev[a] < first_ev[b];
        return a < b;
    };
    if (suit_less(ord[1], ord[0])) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
    if (suit_less(ord[2], ord[1])) { int tmp = ord[1]; ord[1] = ord[2]; ord[2] = tmp; }
    if (suit_less(ord[1], ord[0])) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
    uint8_t canon_suit[3];
    for (int pos = 0; pos < 3; ++pos) canon_suit[ord[pos]] = (uint8_t)pos;

    uint8_t p2c[34], c2p[34];
    for (int t = 0; t < 27; ++t) {
        uint8_t ct = (uint8_t)(canon_suit[t / 9] * 9 + (t % 9));
        p2c[t] = ct;
        c2p[ct] = (uint8_t)t;
    }
    for (int t = 27; t < 34; ++t) { p2c[t] = (uint8_t)t; c2p[t] = (uint8_t)t; }

    // ---------------------------------------------------------------------
    // 3. TileSafety + Event positions (rel seats)
    // ---------------------------------------------------------------------
    uint64_t river_rel[4], riichi_safe[4], this_cycle[4];
    int riichi_ev_pos[4] = {-1, -1, -1, -1};
    int last_disc_pos[4] = {-1, -1, -1, -1};
    for (int s = 0; s < 4; ++s) {
        int ap = (me + s) & 3;
        river_rel[s] = st.river_mask[ap];
        riichi_safe[s] = 0ULL;
        this_cycle[s] = 0ULL;
    }
    // Scan events forward for riichi_safe & riichi_ev_pos & last_disc_pos
    for (int e = 0; e < n_ev; ++e) {
        uint32_t ev = st.events[e];
        uint8_t kind = (uint8_t)(ev & 3u);
        if (kind == 0) {
            int ap = (ev >> 2) & 3;
            int rs = (ap - me + 4) & 3;
            uint8_t t = (uint8_t)((ev >> 4) & 63u);
            bool is_r = ((ev >> 12) & 1u) != 0;
            last_disc_pos[rs] = e;
            for (int s = 0; s < 4; ++s) {
                if (riichi_ev_pos[s] >= 0) riichi_safe[s] |= (1ULL << t);
            }
            if (is_r && riichi_ev_pos[rs] < 0) riichi_ev_pos[rs] = e;
        }
    }
    // Scan backward for this_cycle
    uint64_t later_mask = 0ULL;
    int rem_seats = 0xF;
    for (int e = n_ev - 1; e >= 0 && rem_seats != 0; --e) {
        uint32_t ev = st.events[e];
        if ((ev & 3u) != 0) continue;
        int rs = (((int)((ev >> 2) & 3)) - me + 4) & 3;
        uint8_t t = (uint8_t)((ev >> 4) & 63u);
        if (rem_seats & (1 << rs)) {
            this_cycle[rs] = later_mask;
            rem_seats ^= (1 << rs);
        }
        later_mask |= (1ULL << t);
    }
    for (int s = 0; s < 4; ++s) if (rem_seats & (1 << s)) this_cycle[s] = later_mask;

    // ---------------------------------------------------------------------
    // 4. Current hand shape (only when 13-tile hand: PHASE_RESPONSE)
    // ---------------------------------------------------------------------
    bool thirteen = (st.phase == PHASE_RESPONSE);
    uint64_t cur_waits = 0ULL, cur_ukeire = 0ULL;
    if (thirteen) {
        int ld3 = 4 - (int)st.meld_cnt[me];
        int cs = calc_shanten_all(tbl, st.hands[me], ld3);
        cur_ukeire = calc_ukeire_mask(tbl, st.hands[me], ld3, cs, owned_total);
        cur_waits = (cs == 0) ? cur_ukeire : 0ULL;
    }

    // ---------------------------------------------------------------------
    // 5. Write ROUND token (token 0)
    // ---------------------------------------------------------------------
    size_t row_tok_base = (size_t)b * (39 + PRISM_MAX_E);
    for (int i = 0; i < 39 + PRISM_MAX_E; ++i) token_mask[row_tok_base + i] = (i < 39 + n_ev) ? 1 : 0;

    uint8_t* rc = round_cat + (size_t)b * 21;
    uint8_t dk = 1; // TURN
    if (st.phase == PHASE_RESPONSE) dk = (st.is_chankan == 1) ? 3 : 2;
    else if (st.phase == PHASE_POST_CALL_DISCARD) dk = 4;

    int live_left = live_tiles_left(st);
    int draws_left = (live_left + 3) / 4;
    if (draws_left > 18) draws_left = 18;
    int32_t max_sc = st.scores[0];
    for (int i = 1; i < 4; ++i) if (st.scores[i] > max_sc) max_sc = st.scores[i];

    rc[0]  = dk;
    rc[1]  = (uint8_t)((st.kyoku >> 2) + 1);
    rc[2]  = (uint8_t)(st.kyoku + 1);
    rc[3]  = (st.honba > 16) ? 16 : st.honba;
    rc[4]  = (st.kyotaku > 16) ? 16 : st.kyotaku;
    rc[5]  = (uint8_t)draws_left;
    rc[6]  = st.kan_cnt;
    rc[7]  = (live_left == 0) ? 1 : 0;
    rc[8]  = (!st.any_call_made && st.first_turn_open[0] && st.first_turn_open[1] && st.first_turn_open[2] && st.first_turn_open[3]) ? 1 : 0;
    rc[9]  = st.any_call_made;
    rc[10] = (st.kyoku >= 7 && max_sc < 30000) ? 1 : 0;
    rc[11] = (thirteen && (cur_waits & st.river_mask[me]) != 0ULL) ? 1 : 0;
    rc[12] = (st.furiten_temp[me] && st.riichi[me] == 0) ? 1 : 0;
    rc[13] = ((st.furiten_temp[me] || st.furiten_riichi[me]) && st.riichi[me] > 0) ? 1 : 0;

    // LAST_EVENT
    if (st.phase == PHASE_TURN) {
        rc[14] = 1; // DRAW
        rc[15] = 1; // rel seat 0 (+1)
        rc[16] = (uint8_t)(p2c[st.last_draw_tile] + 1);
        rc[17] = st.last_draw_aka;
        rc[18] = st.is_rinshan;
        rc[19] = 0;
    } else if (st.phase == PHASE_RESPONSE) {
        int rel_actor = ((int)st.turn_actor - me + 4) & 3;
        rc[14] = (st.is_chankan > 0) ? 3 : 2; // KAN_ATTEMPT or DISCARD
        rc[15] = (uint8_t)(rel_actor + 1);
        rc[16] = (uint8_t)(p2c[st.last_discard_tile] + 1);
        rc[17] = st.last_discard_aka;
        rc[18] = 0;
        rc[19] = (st.is_chankan == 1) ? 2 : ((st.is_chankan == 2) ? 1 : 0);
    } else {
        rc[14] = 0; rc[15] = 0; rc[16] = 0; rc[17] = 0; rc[18] = 0; rc[19] = 0;
    }
    rc[20] = (st.deferred_dora > 0) ? 1 : 0;
    round_sca[b] = (float)live_left / 70.0f;

    // Relation attributes for ROUND token (pos 0)
    uint8_t* ra_base = rel_attr + row_tok_base * 9;
    for (int k = 0; k < 9; ++k) ra_base[k] = 0;
    ra_base[2] = (uint8_t)(n_ev + 1); // EVENT = publicEvents (id+1)

    // ---------------------------------------------------------------------
    // 6. Write 4 SEAT tokens (tokens 1..4)
    // ---------------------------------------------------------------------
    uint8_t cur_ranks[4];
    compute_ranks(st.scores, cur_ranks);
    uint8_t rwind = bakaze_of(st);

    for (int s = 0; s < 4; ++s) {
        int ap = (me + s) & 3;
        uint8_t* sc = seat_cat + ((size_t)b * 4 + s) * 21;
        float*   ss = seat_sca + ((size_t)b * 4 + s) * 2;
        uint8_t swind = jikaze_of(st, ap);

        int n_kans = 0, oy_han = 0, o_dora = 0, suits_m = 0;
        bool has_h = false, o_tan = (st.meld_cnt[ap] > 0), o_trip = (st.meld_cnt[ap] > 0);
        for (int i = 0; i < st.meld_cnt[ap]; ++i) {
            uint32_t m = st.melds[ap][i];
            uint8_t mt = meld_type(m), bt = meld_base(m), ma = meld_aka_mask(m);
            if (mt >= MELD_DAIMINKAN) n_kans++;
            o_dora += ((ma >> 0) & 1) + ((ma >> 1) & 1) + ((ma >> 2) & 1);
            if (mt == MELD_CHI) {
                o_trip = false;
                if (bt % 9 == 0 || bt % 9 == 6) o_tan = false;
                suits_m |= (1 << (bt / 9));
                o_dora += dora_cnt_t[bt] + dora_cnt_t[bt + 1] + dora_cnt_t[bt + 2];
            } else {
                if (is_yaokyuu_tile(bt)) o_tan = false;
                int sz = (mt == MELD_PON) ? 3 : 4;
                o_dora += dora_cnt_t[bt] * sz;
                if (bt >= 27) {
                    has_h = true;
                    if (bt >= 31) oy_han += 1;
                    else {
                        if (bt == rwind) oy_han += 1;
                        if (bt == swind) oy_han += 1;
                    }
                } else {
                    suits_m |= (1 << (bt / 9));
                }
            }
        }
        uint8_t open_suit = 0;
        if (st.meld_cnt[ap] > 0 && (suits_m & (suits_m - 1)) == 0) {
            if (suits_m == 0 && has_h) open_suit = 4; // HONORS
            else if (suits_m != 0) {
                int ps = (suits_m == 1) ? 0 : ((suits_m == 2) ? 1 : 2);
                open_suit = (uint8_t)(canon_suit[ps] + 1); // FIRST/SECOND/THIRD
            }
        }

        sc[0]  = (uint8_t)(s + 1);
        sc[1]  = (uint8_t)((swind - 27) + 1);
        sc[2]  = (uint8_t)(cur_ranks[ap] + 1);
        sc[3]  = (uint8_t)(st.riichi[ap] + 1);
        sc[4]  = st.ippatsu[ap];
        sc[5]  = (st.open_meld_cnt[ap] == 0) ? 1 : 0;
        sc[6]  = (st.discard_cnt[ap] == 0) ? 1 : 0;
        sc[7]  = st.meld_cnt[ap];
        sc[8]  = (uint8_t)n_kans;
        sc[9]  = st.discard_cnt[ap];
        sc[10] = (uint8_t)(oy_han > 5 ? 5 : oy_han);
        sc[11] = open_suit;
        sc[12] = o_tan ? 1 : 0;
        sc[13] = o_trip ? 1 : 0;
        sc[14] = (uint8_t)(o_dora > 23 ? 23 : o_dora);
        sc[15] = st.nagashi_ok[ap];
        if (s == 0) {
            sc[16] = sc[17] = sc[18] = sc[19] = sc[20] = 0;
        } else {
            sc[16] = compute_pass_grade(st.scores, st.dealer, st.honba, st.kyotaku, me, ap, false, true);
            sc[17] = compute_pass_grade(st.scores, st.dealer, st.honba, st.kyotaku, me, ap, false, false);
            sc[18] = compute_pass_grade(st.scores, st.dealer, st.honba, st.kyotaku, me, ap, true,  true);
            sc[19] = compute_pass_grade(st.scores, st.dealer, st.honba, st.kyotaku, ap, me, false, true);
            sc[20] = compute_pass_grade(st.scores, st.dealer, st.honba, st.kyotaku, ap, me, true,  true);
        }
        ss[0] = (float)st.scores[ap] / 100000.0f;
        ss[1] = (float)(st.scores[ap] - st.scores[me]) / 10000.0f;

        // Relation attributes for SEAT token (pos 1+s)
        uint8_t* ra = ra_base + (1 + s) * 9;
        for (int k = 0; k < 9; ++k) ra[k] = 0;
        ra[1] = (uint8_t)(s + 1); // OWNER
        if (riichi_ev_pos[s] >= 0) ra[3] = (uint8_t)(riichi_ev_pos[s] + 1);
        if (last_disc_pos[s] >= 0) ra[4] = (uint8_t)(last_disc_pos[s] + 1);
    }

    // ---------------------------------------------------------------------
    // 7. Write 34 TILE tokens (tokens 5..38, in canonical tile order)
    // ---------------------------------------------------------------------
    for (int ct = 0; ct < 34; ++ct) {
        uint8_t pt = c2p[ct];
        uint8_t* tc = tile_cat + ((size_t)b * 34 + ct) * 18;
        int rs = red_suit_of_tile(pt);
        tc[0] = (uint8_t)(ct + 1);
        tc[1] = st.hands[me][pt];
        tc[2] = (rs >= 0 && ((st.hand_aka[me] >> rs) & 1)) ? 1 : 0;
        tc[3] = (st.phase == PHASE_TURN && pt == st.last_draw_tile) ? 1 : 0;
        tc[4] = visible[pt];
        tc[5] = unseen[pt];
        tc[6] = dora_cnt_t[pt];
        tc[7] = (rs >= 0 && ((unseen_aka >> rs) & 1)) ? 1 : 0;
        tc[8] = (uint8_t)((st.river_mask[me] >> pt) & 1ULL);

        uint8_t saf[3];
        for (int opp = 1; opp <= 3; ++opp) {
            uint8_t sv = 0;
            if ((river_rel[opp] >> pt) & 1ULL) sv = 1;       // GENBUTSU
            else if ((riichi_safe[opp] >> pt) & 1ULL) sv = 2; // PASSED_AFTER_RIICHI
            else if ((this_cycle[opp] >> pt) & 1ULL) sv = 3;  // PASSED_THIS_CYCLE
            saf[opp - 1] = sv;
            tc[9 + opp - 1] = sv;
        }
        for (int s = 0; s < 4; ++s) {
            uint8_t sw = jikaze_of(st, (me + s) & 3);
            uint8_t yh = 0;
            if (pt >= 31) yh = 1;
            else if (pt >= 27) yh = (uint8_t)((pt == rwind ? 1 : 0) + (pt == sw ? 1 : 0));
            tc[12 + s] = yh;
        }
        tc[16] = (thirteen && ((cur_waits >> pt) & 1ULL)) ? 1 : 0;
        tc[17] = (thirteen && ((cur_ukeire >> pt) & 1ULL)) ? 1 : 0;

        uint8_t* ra = ra_base + (5 + ct) * 9;
        for (int k = 0; k < 9; ++k) ra[k] = 0;
        ra[0] = (uint8_t)(ct + 1); // TILE
        ra[6] = saf[0];
        ra[7] = saf[1];
        ra[8] = saf[2];
    }

    // ---------------------------------------------------------------------
    // 8. Write E EVENT tokens (tokens 39..39+n_ev-1)
    // ---------------------------------------------------------------------
    int disc_idx_cnt[4] = {0, 0, 0, 0};
    for (int e = 0; e < n_ev; ++e) {
        uint32_t ev = st.events[e];
        uint8_t* ec = event_cat + ((size_t)b * PRISM_MAX_E + e) * 12;
        float*   es = event_sca + ((size_t)b * PRISM_MAX_E + e);
        for (int k = 0; k < 12; ++k) ec[k] = 0;

        uint8_t kind = (uint8_t)(ev & 3u);
        int abs_author = (int)((ev >> 2) & 3u);
        int rel_author = (abs_author - me + 4) & 3;
        uint8_t pt = (uint8_t)((ev >> 4) & 63u);
        uint8_t ct = p2c[pt];

        if (kind == 0) {
            // DISCARD
            int di = disc_idx_cnt[rel_author]++;
            uint8_t cb_abs_p1 = (uint8_t)((ev >> 13) & 7u);
            ec[0]  = 1; // PublicEvent.DISCARD (+1)
            ec[1]  = (uint8_t)(rel_author + 1);
            ec[2]  = (uint8_t)(ct + 1);
            ec[3]  = (uint8_t)((ev >> 10) & 1u); // AKA
            ec[4]  = (uint8_t)((ev >> 11) & 1u); // TSUMOGIRI
            ec[5]  = (uint8_t)((ev >> 12) & 1u); // RIICHI_DECLARATION
            ec[6]  = (cb_abs_p1 > 0) ? (uint8_t)((((int)(cb_abs_p1 - 1) - me + 4) & 3) + 1) : 0;
            ec[10] = (uint8_t)(di + 1);
            ec[11] = (riichi_ev_pos[rel_author] >= 0 && riichi_ev_pos[rel_author] < e) ? 1 : 0;
        } else {
            // MELD
            uint8_t mt = (uint8_t)((ev >> 13) & 7u); // 1=CHI, 2=PON, 3=DAIMINKAN, 4=KAKAN, 5=ANKAN
            uint8_t pk = 2; // PublicEvent: 2=CHI, 3=PON, 4=DAIMINKAN, 5=ANKAN, 6=KAKAN
            if (mt == MELD_CHI) pk = 2;
            else if (mt == MELD_PON) pk = 3;
            else if (mt == MELD_DAIMINKAN) pk = 4;
            else if (mt == MELD_ANKAN) pk = 5;
            else if (mt == MELD_KAKAN) pk = 6;
            uint8_t ctile = (uint8_t)((ev >> 16) & 63u);
            uint8_t frel  = (uint8_t)((ev >> 22) & 3u);
            uint8_t has_aka = (uint8_t)((ev >> 10) & 1u);
            uint8_t c_aka = (uint8_t)((ev >> 11) & 1u);
            uint8_t aka_src = 1; // NONE (+1)
            if (has_aka) {
                if (mt == MELD_KAKAN) aka_src = 4; // ADDED_KAN_TILE
                else if (c_aka) aka_src = 2;       // CALLED_TILE
                else aka_src = 3;                  // CONSUMED_HAND_TILE
            }
            ec[0] = pk;
            ec[1] = (uint8_t)(rel_author + 1);
            ec[2] = (uint8_t)(ct + 1);
            ec[7] = (uint8_t)(p2c[ctile] + 1);
            ec[8] = (frel > 0) ? (uint8_t)(((rel_author + (int)frel) & 3) + 1) : 0;
            ec[9] = aka_src;
            ec[11] = (riichi_ev_pos[rel_author] >= 0 && riichi_ev_pos[rel_author] < e) ? 1 : 0;
        }
        *es = (float)(n_ev - 1 - e) / (float)PRISM_MAX_E;

        uint8_t* ra = ra_base + (39 + e) * 9;
        for (int k = 0; k < 9; ++k) ra[k] = 0;
        ra[0] = (uint8_t)(ct + 1);
        ra[1] = (uint8_t)(rel_author + 1);
        ra[2] = (uint8_t)(e + 1);
        if (riichi_ev_pos[rel_author] >= 0) ra[3] = (uint8_t)(riichi_ev_pos[rel_author] + 1);
        if (last_disc_pos[rel_author] >= 0) ra[4] = (uint8_t)(last_disc_pos[rel_author] + 1);
        uint8_t link = (uint8_t)((ev >> 24) & 255u);
        if (link < n_ev) ra[5] = (uint8_t)(link + 1);
    }

    // ---------------------------------------------------------------------
    // 9. Expand Legal Actions & Transitions (exact Tokenizer.java + WaitProjection!)
    // ---------------------------------------------------------------------
    int num_a = 0;
    int num_t = 0;

    // Helper to write a single transition at slot `ti`
    auto write_nonterminal_trans = [&](
        int ti, uint8_t act_type, int main_pt, uint8_t tile_sel,
        int call_disc_pt, bool call_disc_aka, int source_rel,
        const uint8_t ah[34], uint8_t a_aka,
        const uint32_t amelds[4], uint8_t amcnt, uint8_t aomcnt,
        uint8_t tr_riichi_state, bool declares_riichi,
        float out_dex[8]) {

        uint8_t* tc = trans_cat + ((size_t)b * PRISM_MAX_T + ti) * 18;
        float*   ts = trans_sca + ((size_t)b * PRISM_MAX_T + ti) * 6;
        float*   de = discard_exact + ((size_t)b * PRISM_MAX_T + ti) * 8;
        int64_t* cd = trans_codes + ((size_t)b * PRISM_MAX_T + ti) * 39;

        for (int k = 0; k < 18; ++k) tc[k] = 0;
        for (int k = 0; k < 6; ++k)  ts[k] = 0.0f;
        for (int k = 0; k < 8; ++k)  { de[k] = 0.0f; out_dex[k] = 0.0f; }

        tc[0] = act_type;
        tc[1] = (main_pt >= 0) ? (uint8_t)(p2c[main_pt] + 1) : 0;
        tc[2] = tile_sel;
        tc[3] = (call_disc_pt >= 0) ? (uint8_t)(p2c[call_disc_pt] + 1) : 0;
        tc[4] = call_disc_aka ? 1 : 0;
        tc[5] = (aomcnt == 0) ? 1 : 0;

        // Compute after-hand owned_total & dora
        uint8_t a_owned[34];
        for (int i = 0; i < 34; ++i) a_owned[i] = ah[i];
        int a_dora = ((a_aka >> 0) & 1) + ((a_aka >> 1) & 1) + ((a_aka >> 2) & 1);
        for (int i = 0; i < amcnt; ++i) {
            uint32_t m = amelds[i];
            uint8_t mt = meld_type(m), bt = meld_base(m), ma = meld_aka_mask(m);
            a_dora += ((ma >> 0) & 1) + ((ma >> 1) & 1) + ((ma >> 2) & 1);
            if (mt == MELD_CHI) { a_owned[bt]++; a_owned[bt + 1]++; a_owned[bt + 2]++; }
            else if (mt == MELD_PON) a_owned[bt] += 3;
            else a_owned[bt] += 4;
        }
        for (int i = 0; i < 34; ++i) a_dora += a_owned[i] * dora_cnt_t[i];
        tc[13] = (uint8_t)(a_dora > 23 ? 23 : a_dora);

        // Shanten & ukeire & waits
        int ld3 = 4 - (int)amcnt;
        int sn = calc_shanten_normal(tbl, ah, ld3);
        int sc = (amcnt == 0) ? calc_shanten_chiitoi(ah) : 99;
        int sk = (amcnt == 0) ? calc_shanten_kokushi(ah) : 99;
        int smin = sn;
        if (sc < smin) smin = sc;
        if (sk < smin) smin = sk;
        if (smin < 0) smin = 0;
        if (smin > 6) smin = 6;

        uint64_t uke = calc_ukeire_mask(tbl, ah, ld3, smin, a_owned);
        uint64_t wm  = (smin == 0) ? uke : 0ULL;
        int live_u = 0, u_kinds = 0, w_kinds = 0;
        for (int i = 0; i < 34; ++i) {
            if ((uke >> i) & 1ULL) { u_kinds++; live_u += unseen[i]; }
            if ((wm  >> i) & 1ULL) w_kinds++;
        }

        // Furiten
        uint64_t riv = st.river_mask[me];
        int disc_pt = (call_disc_pt >= 0) ? call_disc_pt : ((act_type == ACT_T_DAHAI || act_type == ACT_T_RIICHI_DAHAI) ? main_pt : -1);
        if (disc_pt >= 0) riv |= (1ULL << disc_pt);
        uint8_t fur = 0; // 0=none, 1=DISCARD, 2=TEMPORARY, 3=RIICHI_PERSISTENT
        if (wm != 0ULL) {
            bool wait_off = (st.phase == PHASE_RESPONSE && st.last_discard_tile < 34 && (((wm >> st.last_discard_tile) & 1ULL) != 0ULL));
            if ((wm & riv) != 0ULL) fur = 1;
            else if (disc_pt >= 0) {
                if ((st.furiten_temp[me] || st.furiten_riichi[me]) && st.riichi[me] > 0) fur = 3;
            } else {
                if (st.furiten_temp[me] || st.furiten_riichi[me] || wait_off) {
                    fur = (st.riichi[me] > 0) ? 3 : 2;
                }
            }
        }

        tc[6]  = (uint8_t)(smin + 1);
        tc[7]  = (uint8_t)((sn < 0 ? 0 : (sn > 8 ? 8 : sn)) + 1);
        tc[8]  = (amcnt == 0) ? (uint8_t)((sc < 0 ? 0 : (sc > 6 ? 6 : sc)) + 1) : 0;
        tc[9]  = (amcnt == 0) ? (uint8_t)((sk < 0 ? 0 : (sk > 13 ? 13 : sk)) + 1) : 0;
        tc[10] = (uint8_t)(u_kinds > 34 ? 34 : u_kinds);
        tc[11] = (uint8_t)(w_kinds > 13 ? 13 : w_kinds);
        tc[12] = fur;

        ts[0] = (float)live_u / 34.0f;
        ts[1] = hit_within(total_unseen, live_u, 1);
        ts[2] = hit_within(total_unseen, live_u, 2);
        ts[3] = hit_within(total_unseen, live_u, 3);

        uint8_t wclass[34];
        for (int i = 0; i < 34; ++i) wclass[i] = 0;
        if (wm != 0ULL) {
            int l_ry = 0, l_ty = 0;
            bool ron_blk = (fur == 1 || fur == 3);
            project_tenpai_waits(
                st, me, ah, a_aka, amelds, amcnt, aomcnt,
                wm, unseen, unseen_aka,
                tr_riichi_state, declares_riichi, ron_blk,
                de, wclass, l_ry, l_ty);
            ts[4] = (float)l_ry / 16.0f;
            ts[5] = (float)l_ty / 16.0f;
            for (int k = 0; k < 8; ++k) out_dex[k] = de[k];
        }

        // Write 39 key codes for CandidateLayer Cross-Attention!
        cd[0] = 0;
        for (int s = 0; s < 4; ++s) cd[1 + s] = 1 + s * 2 + (s == source_rel ? 1 : 0);
        for (int ct = 0; ct < 34; ++ct) {
            uint8_t pt = c2p[ct];
            int ac = (int)ah[pt];
            int uk = (int)((uke >> pt) & 1ULL);
            int wc = (int)wclass[pt];
            int ds = (pt == disc_pt) ? 1 : 0;
            cd[5 + ct] = 9 + ((ac * 2 + uk) * 5 + wc) * 2 + ds;
        }
    };

    auto write_terminal_trans = [&](
        int ti, uint8_t act_type, int main_pt, int source_rel,
        uint8_t han, uint8_t fu_code, uint8_t ym, uint8_t ura_cnt) {
        uint8_t* tc = trans_cat + ((size_t)b * PRISM_MAX_T + ti) * 18;
        float*   ts = trans_sca + ((size_t)b * PRISM_MAX_T + ti) * 6;
        float*   de = discard_exact + ((size_t)b * PRISM_MAX_T + ti) * 8;
        int64_t* cd = trans_codes + ((size_t)b * PRISM_MAX_T + ti) * 39;
        for (int k = 0; k < 18; ++k) tc[k] = 0;
        for (int k = 0; k < 6; ++k)  ts[k] = 0.0f;
        for (int k = 0; k < 8; ++k)  de[k] = 0.0f;
        tc[0] = act_type;
        tc[1] = (main_pt >= 0) ? (uint8_t)(p2c[main_pt] + 1) : 0;
        tc[2] = 1; // NOT_APPLICABLE
        tc[5] = (st.open_meld_cnt[me] == 0) ? 1 : 0;
        tc[14] = (ym > 0) ? 0 : (han > 13 ? 13 : han);
        tc[15] = fu_code;
        tc[16] = (ym > 12) ? 12 : ym;
        tc[17] = ura_cnt;
        cd[0] = 0;
        for (int s = 0; s < 4; ++s) cd[1 + s] = 1 + s * 2 + (s == source_rel ? 1 : 0);
        for (int ct = 0; ct < 34; ++ct) {
            uint8_t pt = c2p[ct];
            cd[5 + ct] = 9 + ((int)st.hands[me][pt] * 2) * 10;
        }
    };

    auto add_action = [&](uint8_t role, int t_start, int t_cnt, int base_a, int env_id, const float aex[10]) -> int {
        if (num_a >= PRISM_MAX_A) return -1;
        int ai = num_a++;
        size_t idx = (size_t)b * PRISM_MAX_A + ai;
        action_valid[idx] = 1;
        action_role[idx] = role;
        action_t_start[idx] = t_start;
        action_t_cnt[idx] = t_cnt;
        action_base[idx] = base_a;
        action_env_id[idx] = env_id;
        float* dst = action_exact + idx * 10;
        for (int k = 0; k < 10; ++k) dst[k] = aex ? aex[k] : 0.0f;
        return ai;
    };

    // Helper: fill WinExact[10] for Ron / Tsumo action
    auto fill_win_exact = [&](bool is_ron, uint8_t wt, uint8_t ron_aka, AgariResult& out_r, float wex[10]) {
        for (int k = 0; k < 10; ++k) wex[k] = 0.0f;
        out_r = evaluate_player_agari(st, me, wt, is_ron, is_ron && st.is_chankan == 1, true, ron_aka);
        // Re-evaluate WITHOUT ura dora (WinExact uses visible dora only!)
        // Note: count_player_doras with include_ura=false
        AgariResult r_vis = evaluate_player_agari(st, me, wt, is_ron, is_ron && st.is_chankan == 1, false, ron_aka);
        // Compute visible dora directly:
        int vd = ((st.hand_aka[me] >> 0) & 1) + ((st.hand_aka[me] >> 1) & 1) + ((st.hand_aka[me] >> 2) & 1) + (is_ron ? ron_aka : 0);
        for (int i = 0; i < st.meld_cnt[me]; ++i) {
            uint8_t ma = meld_aka_mask(st.melds[me][i]);
            vd += ((ma >> 0) & 1) + ((ma >> 1) & 1) + ((ma >> 2) & 1);
        }
        for (int t = 0; t < 34; ++t) vd += owned_total[t] * dora_cnt_t[t];
        if (is_ron) vd += dora_cnt_t[wt];
        // Recompute payment with visible dora (exact match to WinSettlementProjection without ura)
        if (r_vis.valid && r_vis.yakuman == 0) {
            r_vis.han = (uint8_t)(r_vis.han + vd);
            if (r_vis.han >= 5) r_vis.fu = 0;
            fill_payments(r_vis, (me == st.dealer) ? 1 : 0);
        }
        out_r = r_vis;
        int32_t af[4];
        for (int k = 0; k < 4; ++k) af[k] = st.scores[k];
        int32_t sticks = (int32_t)st.kyotaku * 1000;
        int32_t gain = 0;
        bool pao = (out_r.yakuman > 0) && (st.pao_daisangen[me] != 255 || st.pao_daisuushii[me] != 255);
        if (is_ron) {
            int32_t pay = out_r.ron_pay + (int32_t)st.honba * 300;
            gain = pay + sticks;
            af[me] += gain;
            af[st.turn_actor] -= pay;
        } else {
            if (me == st.dealer) {
                int32_t each = out_r.tsumo_ko_pay + (int32_t)st.honba * 100;
                gain = each * 3 + sticks;
                af[me] += gain;
                for (int k = 0; k < 4; ++k) if (k != me) af[k] -= each;
            } else {
                int32_t op = out_r.tsumo_oya_pay + (int32_t)st.honba * 100;
                int32_t kp = out_r.tsumo_ko_pay + (int32_t)st.honba * 100;
                gain = op + kp * 2 + sticks;
                af[me] += gain;
                for (int k = 0; k < 4; ++k) if (k != me) af[k] -= (k == st.dealer) ? op : kp;
            }
        }
        uint8_t rk[4]; compute_ranks(af, rk);
        bool ends = check_finishes_hanchan(st.kyoku, af, me == st.dealer, st.round_mode);
        wex[0] = ends ? 1.0f : 0.0f;
        wex[1] = ends ? TENHOU_UTIL[rk[me]] : 0.0f;
        wex[2 + rk[me]] = 1.0f;
        wex[6] = (float)gain / 10000.0f;
        wex[7] = (me == st.dealer && !ends) ? 1.0f : 0.0f;
        wex[8] = pao ? 1.0f : 0.0f;
        wex[9] = (st.riichi[me] > 0) ? 1.0f : 0.0f;
    };

    if (st.phase == PHASE_TURN || st.phase == PHASE_POST_CALL_DISCARD) {
        // 1. All legal discards 0..36 (and paired RIICHI_DAHAI if lmask[37])
        bool can_riichi = (st.phase == PHASE_TURN && lmask[37] != 0);
        uint8_t decl_rstate = (!st.any_call_made && st.first_turn_open[me]) ? 2 : 1;

        for (int a = 0; a <= 36; ++a) {
            if (!lmask[a]) continue;
            uint8_t pt = (a < 34) ? (uint8_t)a : (uint8_t)(4 + (a - 34) * 9);
            bool aka = (a >= 34);
            bool tsumogiri = (st.phase == PHASE_TURN && pt == st.last_draw_tile && (aka ? 1 : 0) == st.last_draw_aka);

            uint8_t ah[34];
            for (int i = 0; i < 34; ++i) ah[i] = st.hands[me][i];
            ah[pt]--;
            uint8_t a_aka = st.hand_aka[me];
            if (aka) a_aka &= ~(1u << (a - 34));

            float dama_dex[8];
            int t_dama = num_t++;
            write_nonterminal_trans(
                t_dama, ACT_T_DAHAI, pt, tile_sel_code(aka, tsumogiri),
                -1, false, -1,
                ah, a_aka, st.melds[me], st.meld_cnt[me], st.open_meld_cnt[me],
                st.riichi[me], false, dama_dex);
            int a_dama = add_action(P_ROLE_DISCARD, t_dama, 1, -1, a, nullptr);

            // If Riichi is legal and this discard leaves shanten == 0, add RIICHI_DAHAI(a)!
            if (can_riichi && calc_shanten_all(tbl, ah, 4 - (int)st.meld_cnt[me]) == 0 && num_t < PRISM_MAX_T) {
                float r_dex[8];
                int t_ri = num_t++;
                write_nonterminal_trans(
                    t_ri, ACT_T_RIICHI_DAHAI, pt, tile_sel_code(aka, tsumogiri),
                    -1, false, -1,
                    ah, a_aka, st.melds[me], st.meld_cnt[me], st.open_meld_cnt[me],
                    decl_rstate, true, r_dex);
                float rex[10] = {0};
                // RiichiExact[0..5] = r_dex[2..7] - dama_dex[2..7]
                for (int k = 0; k < 6; ++k) rex[k] = r_dex[2 + k] - dama_dex[2 + k];
                add_action(P_ROLE_RIICHI, t_ri, 1, a_dama, 100 + a, rex);
            }
        }

        // 2. Ankan / Kakan (47..80)
        if (st.phase == PHASE_TURN) {
            for (int a = 47; a <= 80; ++a) {
                if (!lmask[a] || num_t >= PRISM_MAX_T) continue;
                uint8_t pt = (uint8_t)(a - 47);
                bool is_ankan = (st.hands[me][pt] == 4);
                uint8_t ah[34];
                for (int i = 0; i < 34; ++i) ah[i] = st.hands[me][i];
                uint8_t a_aka = st.hand_aka[me];
                uint32_t amelds[4];
                for (int i = 0; i < st.meld_cnt[me]; ++i) amelds[i] = st.melds[me][i];
                uint8_t amcnt = st.meld_cnt[me];
                int rs = red_suit_of_tile(pt);
                uint8_t aka_u = 0;
                if (rs >= 0 && ((a_aka >> rs) & 1)) { aka_u = (uint8_t)(1u << rs); a_aka &= ~aka_u; }
                if (is_ankan) {
                    ah[pt] -= 4;
                    amelds[amcnt++] = pack_meld(MELD_ANKAN, pt, pt, 0, aka_u, 0, 0);
                } else {
                    ah[pt] -= 1;
                    for (int i = 0; i < amcnt; ++i) {
                        if (meld_type(amelds[i]) == MELD_PON && meld_base(amelds[i]) == pt) {
                            amelds[i] = pack_meld(MELD_KAKAN, pt, pt, meld_from_rel(amelds[i]), meld_aka_mask(amelds[i]) | aka_u, 0, 0);
                            break;
                        }
                    }
                }
                float dummy[8];
                int tk = num_t++;
                write_nonterminal_trans(
                    tk, is_ankan ? ACT_T_ANKAN : ACT_T_KAKAN, pt, 1,
                    -1, false, -1,
                    ah, a_aka, amelds, amcnt, st.open_meld_cnt[me],
                    st.riichi[me], false, dummy);
                add_action(P_ROLE_KAN, tk, 1, -1, a, nullptr);
            }
            // 3. Tsumo Agari (81)
            if (lmask[81] && num_t < PRISM_MAX_T) {
                float wex[10];
                AgariResult r;
                fill_win_exact(false, st.last_draw_tile, 0, r, wex);
                int tt = num_t++;
                write_terminal_trans(tt, ACT_T_TSUMO, st.last_draw_tile, -1, r.han, encode_fu_prism(r.han, r.fu, r.yakuman), r.yakuman, (st.riichi[me] > 0 ? st.dora_cnt : (uint8_t)0));
                add_action(P_ROLE_TSUMO, tt, 1, -1, 81, wex);
            }
            // 4. Kyuushu Kyuuhai (83)
            if (lmask[83] && num_t < PRISM_MAX_T) {
                int tk = num_t++;
                write_terminal_trans(tk, ACT_T_KYUSHU, -1, -1, 0, 0, 0, 0);
                add_action(P_ROLE_KYUSHU, tk, 1, -1, 83, nullptr);
            }
        }
    } else if (st.phase == PHASE_RESPONSE) {
        int rel_src = ((int)st.turn_actor - me + 4) & 3;
        uint8_t wt = st.last_discard_tile;

        // 1. PASS (always action 0 in response so base_a = 0!)
        float dummy[8];
        int t_pass = num_t++;
        write_nonterminal_trans(
            t_pass, ACT_T_PASS, -1, 1, -1, false, -1,
            st.hands[me], st.hand_aka[me], st.melds[me], st.meld_cnt[me], st.open_meld_cnt[me],
            st.riichi[me], false, dummy);
        int a_pass = add_action(P_ROLE_PASS, t_pass, 1, -1, 84, nullptr);

        // 2. RON (82)
        if (lmask[82] && num_t < PRISM_MAX_T) {
            float wex[10];
            AgariResult r;
            fill_win_exact(true, wt, st.last_discard_aka, r, wex);
            int tr = num_t++;
            write_terminal_trans(tr, ACT_T_RON, wt, rel_src, r.han, encode_fu_prism(r.han, r.fu, r.yakuman), r.yakuman, (st.riichi[me] > 0 ? st.dora_cnt : (uint8_t)0));
            add_action(P_ROLE_RON, tr, 1, a_pass, 82, wex);
        }

        // 3. DAIMINKAN (46)
        if (lmask[46] && num_t < PRISM_MAX_T) {
            uint8_t ah[34]; for (int i = 0; i < 34; ++i) ah[i] = st.hands[me][i];
            ah[wt] -= 3;
            uint8_t a_aka = st.hand_aka[me];
            uint8_t ma = 0;
            int rs = red_suit_of_tile(wt);
            if (rs >= 0) {
                if (st.last_discard_aka) ma |= (uint8_t)(1u << rs);
                if ((a_aka >> rs) & 1) { ma |= (uint8_t)(1u << rs); a_aka &= ~(1u << rs); }
            }
            uint32_t amelds[4]; for (int i = 0; i < st.meld_cnt[me]; ++i) amelds[i] = st.melds[me][i];
            amelds[st.meld_cnt[me]] = pack_meld(MELD_DAIMINKAN, wt, wt, (uint8_t)rel_src, ma, 0, st.last_discard_aka);
            int td = num_t++;
            write_nonterminal_trans(
                td, ACT_T_DAIMINKAN, wt, 1, -1, false, rel_src,
                ah, a_aka, amelds, (uint8_t)(st.meld_cnt[me] + 1), (uint8_t)(st.open_meld_cnt[me] + 1),
                0, false, dummy);
            add_action(P_ROLE_CALL, td, 1, a_pass, 46, nullptr);
        }

        // 4. PON (44, 45) & CHI (38..43) 鈥?expand post-call discards!
        for (int a = 38; a <= 45; ++a) {
            if (!lmask[a]) continue;
            bool is_pon = (a >= 44);
            bool use_red = is_pon ? (a == 45) : (a >= 41);
            uint8_t ah_base[34]; for (int i = 0; i < 34; ++i) ah_base[i] = st.hands[me][i];
            uint8_t a_aka_base = st.hand_aka[me];
            uint8_t ma = 0;
            uint8_t f1 = wt, f2 = 255;
            uint8_t base_tile = wt;
            uint8_t cpos = 0;

            if (is_pon) {
                ah_base[wt] -= 2;
                int rs = red_suit_of_tile(wt);
                if (rs >= 0) {
                    if (st.last_discard_aka) ma |= (uint8_t)(1u << rs);
                    if (use_red) { ma |= (uint8_t)(1u << rs); a_aka_base &= ~(1u << rs); }
                }
            } else {
                cpos = (uint8_t)((a - 38) % 3);
                base_tile = (uint8_t)(wt - cpos);
                uint8_t suit = wt / 9;
                for (int k = 0; k < 3; ++k) {
                    uint8_t ct = (uint8_t)(base_tile + k);
                    if (ct != wt) ah_base[ct]--;
                }
                if (st.last_discard_aka) ma |= (uint8_t)(1u << suit);
                if (use_red) { ma |= (uint8_t)(1u << suit); a_aka_base &= ~(1u << suit); }
                uint8_t num = wt % 9;
                if (cpos == 0 && num <= 5) f2 = (uint8_t)(wt + 3);
                else if (cpos == 2 && num >= 3) f2 = (uint8_t)(wt - 3);
            }

            uint32_t amelds[4]; for (int i = 0; i < st.meld_cnt[me]; ++i) amelds[i] = st.melds[me][i];
            amelds[st.meld_cnt[me]] = pack_meld(
                is_pon ? MELD_PON : MELD_CHI, base_tile, wt, (uint8_t)rel_src, ma, cpos, st.last_discard_aka);

            int t_start = num_t;
            for (int dt = 0; dt < 34; ++dt) {
                if (ah_base[dt] == 0 || dt == f1 || dt == f2) continue;
                if (num_t >= PRISM_MAX_T) break;
                int rs_d = red_suit_of_tile((uint8_t)dt);
                bool has_red_d = (rs_d >= 0 && ((a_aka_base >> rs_d) & 1));
                // Emit non-red discard if holding non-red, or red discard if holding only red
                ah_base[dt]--;
                bool d_aka = has_red_d && (ah_base[dt] == 0);
                uint8_t a_aka_d = d_aka ? (uint8_t)(a_aka_base & ~(1u << rs_d)) : a_aka_base;
                int ti = num_t++;
                write_nonterminal_trans(
                    ti, is_pon ? ACT_T_PON : ACT_T_CHI, is_pon ? wt : base_tile,
                    use_red ? 3 : 2, dt, d_aka, rel_src,
                    ah_base, a_aka_d, amelds, (uint8_t)(st.meld_cnt[me] + 1), (uint8_t)(st.open_meld_cnt[me] + 1),
                    0, false, dummy);
                ah_base[dt]++;
            }
            if (num_t > t_start) {
                add_action(P_ROLE_CALL, t_start, num_t - t_start, a_pass, a, nullptr);
            }
        }
    }

    // Zero unused action slots
    for (int ai = num_a; ai < PRISM_MAX_A; ++ai) {
        action_valid[(size_t)b * PRISM_MAX_A + ai] = 0;
        action_role[(size_t)b * PRISM_MAX_A + ai] = P_ROLE_PASS;
        action_t_start[(size_t)b * PRISM_MAX_A + ai] = 0;
        action_t_cnt[(size_t)b * PRISM_MAX_A + ai] = 0;
        action_base[(size_t)b * PRISM_MAX_A + ai] = -1;
    }

    atomicMax(&batch_maxes[0], n_ev);
    atomicMax(&batch_maxes[1], num_t);
    atomicMax(&batch_maxes[2], num_a);
}
