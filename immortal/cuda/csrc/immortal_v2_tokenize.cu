#include "state.cuh"
#include "legal.cuh"

// =========================================================================
// Ultra-fast Warp-Parallel GPU Tokenizer for ImmortalNet (Actor + Oracle CTDE)
//
// Launches 1 warp (32 threads) per table row b in [0..M-1].
// Unlike prism_tokenize.cu, skips all Kx CandidateLayer / Transition ukeire loops,
// targeting ~0.15 ms for B=1024 on RTX 4090!
//
// Outputs:
//   Actor tokens (strictly decentralized, zero hidden opponent info):
//     round_cat   [M, 1, 21]       uint8
//     round_sca   [M, 1, 2]        float32   (draws_left/70, kyotaku/5)
//     seat_cat    [M, 4, 16]       uint8
//     seat_sca    [M, 4, 4]        float32   (score/1e4-2.5, diff/1e4, is_dealer, rank/3)
//     tile_cat    [M, 34, 21]      uint8     (tile, hand, aka, drawn, vis, unseen, dora,
//                                             unseen_aka, own_river, safety[3], yakuhai[4],
//                                             cur_wait, leg_disc, leg_aka, leg_riichi, leg_kan)
//     event_cat   [M, MAX_E, 12]   uint8     (sliding window of last MAX_E events)
//     event_sca   [M, MAX_E, 1]    float32
//     token_mask  [M, 39 + MAX_E]  uint8
//     rel_attr    [M, 39 + MAX_E, 9] uint8
//     last_tile   [M]              int64     (0..33 target tile for response/agari)
//     round_meta  [M, 4]           int32     (kyoku, honba, kyotaku, round_seq)
//     batch_max_e [1]              int32
//
//   Oracle CTDE features & Aux supervision targets (when extract_oracle != 0):
//     Full-information CTDE Critic features (hidden hands + live wall + ura-dora; strictly
//     unbiased baseline under Tower Property since Actor only sees decentralized o_t).
//     oracle_tile [M, 34, 24]      float32   (0..11: 3 opps x [hand/4, aka, wait, meld/4];
//                                             12..15: near-4-turn weighted draws per rel seat 0..3;
//                                             16..19: all-remaining-wall draws per rel seat 0..3 / 2;
//                                             20: live_wall_cnt/4, 21: earliest_k_score,
//                                             22: is_live_aka, 23: ura_dora/2)
//     oracle_seat [M, 4, 10]       float32   (4 rel seats 0..3 x [is_tenpai, wait_cnt/9, hid_dora/6,
//                                             is_furiten, is_menzen, shanten/6, ura_held/4,
//                                             my_wait_in_my_draws/4, my_wait_earliest_score,
//                                             my_wait_in_opp_draws/4])
//     aux_tenpai  [M, 3]           float32   (binary opponent tenpai)
//     aux_wait    [M, 3, 34]       float32   (binary opponent wait mask)
//     aux_danger  [M, 3, 34]       float32   (exact ron_pay / 10000.0 if deal-in, else 0)
// =========================================================================

static constexpr int IMM_MAX_E = 65;
static constexpr int IMM_FIXED = 39;
static constexpr int IMM_MAX_S = IMM_FIXED + IMM_MAX_E;  // 104 (multiple of 8)
static constexpr int IMM_V2_MAX_K = 24;                  // Compacted legal action candidates (multiple of 8)
static constexpr int IMM_V2_ACT_FEAT_DIM = 14;           // Exact decentralized post-action lookahead features

extern "C" __global__ void immortal_v2_read_round_meta_kernel(
    const TableState* __restrict__ states,
    int32_t*          __restrict__ kyoku_out,
    int32_t*          __restrict__ honba_out,
    int32_t*          __restrict__ kyotaku_out,
    int32_t*          __restrict__ round_seq_out,
    int B) {
    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;
    const TableState& st = states[b];
    kyoku_out[b]     = (int32_t)st.kyoku;
    honba_out[b]     = (int32_t)st.honba;
    kyotaku_out[b]   = (int32_t)st.kyotaku;
    round_seq_out[b] = (int32_t)st.round_seq;
}

extern "C" __global__ void immortal_v2_tokenize_warp_kernel(
    const TableState* __restrict__ states,
    const uint8_t*    __restrict__ legal_masks,     // [B_total, 85]
    const int32_t*    __restrict__ env_ids,         // [M] if use_env_ids else dummy
    const uint8_t*    __restrict__ sk,
    const uint8_t*    __restrict__ hk,
    const uint8_t*    __restrict__ sv,
    const uint8_t*    __restrict__ hv,
    // Actor outputs
    uint8_t*  __restrict__ round_cat,               // [M, 1, 21]
    float*    __restrict__ round_sca,               // [M, 1, 2]
    uint8_t*  __restrict__ seat_cat,                // [M, 4, 16]
    float*    __restrict__ seat_sca,                // [M, 4, 4]
    uint8_t*  __restrict__ tile_cat,                // [M, 34, 21]
    uint8_t*  __restrict__ event_cat,               // [M, IMM_MAX_E, 12]
    float*    __restrict__ event_sca,               // [M, IMM_MAX_E, 1]
    uint8_t*  __restrict__ token_mask,              // [M, IMM_MAX_S]
    uint8_t*  __restrict__ rel_attr,                // [M, IMM_MAX_S, 9]
    int64_t*  __restrict__ last_tile,               // [M]
    int32_t*  __restrict__ round_meta,              // [M, 4]
    int32_t*  __restrict__ batch_max_e,             // [1]
    // Oracle + Aux outputs (ignored if extract_oracle == 0)
    float*    __restrict__ oracle_tile,             // [M, 34, 24]
    float*    __restrict__ oracle_seat,             // [M, 4, 10]
    float*    __restrict__ aux_tenpai,              // [M, 3]
    float*    __restrict__ aux_wait,                // [M, 3, 34]
    float*    __restrict__ aux_danger,              // [M, 3, 34]
    // V2 Action Query outputs (strictly decentralized, always populated!)
    uint8_t*  __restrict__ cand_act_ids,            // [M, 24] uint8 (0..84, 255=pad)
    uint8_t*  __restrict__ cand_mask,               // [M, 24] uint8 (1=valid, 0=pad)
    uint8_t*  __restrict__ cand_tiles,              // [M, 24, 3] uint8 (0..33 bound tiles, 34=none)
    float*    __restrict__ cand_feat,               // [M, 24, 14] float32 (post-action lookahead)
    int M,
    int use_env_ids,
    int extract_oracle) {

    int b = blockIdx.x;
    if (b >= M) return;
    int lane = threadIdx.x;  // 0..31

    int env_b = use_env_ids ? env_ids[b] : b;
    const TableState& st = states[env_b];
    const uint8_t* leg = legal_masks + (size_t)env_b * NUM_ACTIONS;
    ShantenTables tbl{sk, hk, sv, hv};

    int p = (int)st.current_player;
    if (p < 0 || p > 3) p = 0;

    // Shared scratch per warp
    __shared__ uint8_t  s_vis[34];
    __shared__ uint8_t  s_dora[34];
    __shared__ uint8_t  s_aka_vis[3];
    __shared__ uint8_t  s_safety[3][34];
    __shared__ uint8_t  s_riichi_ev[4];     // 1-based event index within window (0=none)
    __shared__ uint8_t  s_last_disc_ev[4];  // 1-based event index within window (0=none)
    __shared__ uint8_t  s_disc_cnt[4];
    __shared__ uint8_t  s_riichi_leg[34];
    __shared__ uint8_t  s_ranks[4];
    __shared__ int      s_ev_start;
    __shared__ int      s_ev_len;

    // Zero shared buffers in parallel
    for (int i = lane; i < 34; i += 32) {
        s_vis[i] = 0;
        s_dora[i] = 0;
        s_riichi_leg[i] = 0;
        s_safety[0][i] = 0;
        s_safety[1][i] = 0;
        s_safety[2][i] = 0;
    }
    if (lane < 4) {
        s_riichi_ev[lane] = 0;
        s_last_disc_ev[lane] = 0;
        s_disc_cnt[lane] = 0;
    }
    if (lane < 3) s_aka_vis[lane] = 0;
    __syncwarp();

    // Lane 0 computes visibility, dora, event window, safety, ranks, and riichi discard flags
    if (lane == 0) {
        // Round meta for StreamingGRP
        int32_t* rm = round_meta + b * 4;
        rm[0] = (int32_t)st.kyoku;
        rm[1] = (int32_t)st.honba;
        rm[2] = (int32_t)st.kyotaku;
        rm[3] = (int32_t)st.round_seq;

        // Visible tiles from own hand
        for (int t = 0; t < 34; ++t) s_vis[t] = st.hands[p][t];
        for (int s = 0; s < 3; ++s) if ((st.hand_aka[p] >> s) & 1) s_aka_vis[s] = 1;

        // Revealed dora indicators
        int dcnt = (int)st.dora_cnt;
        for (int d = 0; d < dcnt; ++d) {
            uint8_t phys = st.wall[4 + d * 2];
            uint8_t ind = phys >> 2;
            s_vis[ind]++;
            if (is_red_phys(phys)) {
                int rs = red_suit_of_tile(ind);
                if (rs >= 0) s_aka_vis[rs] = 1;
            }
            s_dora[dora_next(ind)]++;
        }

        // Open melds & discards visibility across all 4 seats
        for (int seat = 0; seat < 4; ++seat) {
            int mc = (int)st.meld_cnt[seat];
            for (int m = 0; m < mc; ++m) {
                uint32_t mm = st.melds[seat][m];
                uint8_t mt = meld_type(mm);
                uint8_t bt = meld_base(mm);
                uint8_t ct = meld_called(mm);
                uint8_t ak = meld_aka_mask(mm);
                for (int s = 0; s < 3; ++s) if ((ak >> s) & 1) s_aka_vis[s] = 1;
                if (mt == MELD_CHI) {
                    s_vis[bt]++; s_vis[bt + 1]++; s_vis[bt + 2]++;
                    if (s_vis[ct] > 0) s_vis[ct]--;  // already counted in discarder's river below
                } else if (mt == MELD_PON) {
                    s_vis[bt] += 2;
                } else if (mt == MELD_DAIMINKAN) {
                    s_vis[bt] += 3;
                } else if (mt == MELD_KAKAN) {
                    s_vis[bt] += 3;
                } else if (mt == MELD_ANKAN) {
                    s_vis[bt] += 4;
                }
            }
            int dc = (int)st.discard_cnt[seat];
            for (int d = 0; d < dc; ++d) {
                uint16_t dd = st.discards[seat][d];
                uint8_t dt = (uint8_t)(dd & 63u);
                s_vis[dt]++;
                if ((dd >> 6) & 1u) {
                    int rs = red_suit_of_tile(dt);
                    if (rs >= 0) s_aka_vis[rs] = 1;
                }
            }
        }
        for (int t = 0; t < 34; ++t) if (s_vis[t] > 4) s_vis[t] = 4;

        // Current rankings (0=1st..3=4th, tie-break by lower absolute seat)
        for (int i = 0; i < 4; ++i) {
            int r = 0;
            for (int j = 0; j < 4; ++j) {
                if (st.scores[j] > st.scores[i] || (st.scores[j] == st.scores[i] && j < i)) r++;
            }
            s_ranks[i] = (uint8_t)r;
        }

        // Event sliding window
        int total_ev = (int)st.event_cnt;
        int ev_start = (total_ev > IMM_MAX_E) ? (total_ev - IMM_MAX_E) : 0;
        int ev_len = total_ev - ev_start;
        s_ev_start = ev_start;
        s_ev_len = ev_len;
        atomicMax(batch_max_e, ev_len);

        // Scan full event stream for opponent safety & riichi/last-discard positions
        int opp_riichi_abs[3] = {-1, -1, -1};
        int opp_last_disc_abs[3] = {-1, -1, -1};
        for (int e = 0; e < total_ev; ++e) {
            uint32_t ev = st.events[e];
            uint8_t kind = (uint8_t)(ev & 3u);
            uint8_t seat = (uint8_t)((ev >> 2) & 3u);
            uint8_t tile = (uint8_t)((ev >> 4) & 63u);
            if (kind == 0) {
                int rel = (seat - p + 4) & 3;
                s_disc_cnt[rel]++;
                int wpos = (e >= ev_start) ? (e - ev_start + 1) : 1;
                s_last_disc_ev[rel] = (uint8_t)wpos;
                if ((ev >> 12) & 1u) {
                    s_riichi_ev[rel] = (uint8_t)wpos;
                    if (rel > 0) opp_riichi_abs[rel - 1] = e;
                }
                if (rel > 0) {
                    int opp = rel - 1;
                    opp_last_disc_abs[opp] = e;
                    s_safety[opp][tile] = 1;  // GENBUTSU
                }
            }
        }
        // Passed-after-riichi (2) and passed-this-cycle (3)
        for (int opp = 0; opp < 3; ++opp) {
            int r_e = opp_riichi_abs[opp];
            int l_e = opp_last_disc_abs[opp];
            if (r_e >= 0) {
                for (int e = r_e; e < total_ev; ++e) {
                    uint32_t ev = st.events[e];
                    if ((ev & 3u) == 0) {
                        uint8_t tile = (uint8_t)((ev >> 4) & 63u);
                        if (s_safety[opp][tile] == 0) s_safety[opp][tile] = 2;
                    }
                }
            }
            if (l_e >= 0) {
                for (int e = l_e + 1; e < total_ev; ++e) {
                    uint32_t ev = st.events[e];
                    if ((ev & 3u) == 0) {
                        uint8_t tile = (uint8_t)((ev >> 4) & 63u);
                        if (s_safety[opp][tile] == 0) s_safety[opp][tile] = 3;
                    }
                }
            }
        }

        // Legal riichi discard tiles (only when action 37 is legal)
        if (leg[37]) {
            uint8_t tmp[34];
            for (int t = 0; t < 34; ++t) tmp[t] = st.hands[p][t];
            int len_div3 = 4 - (int)st.meld_cnt[p];
            for (int t = 0; t < 34; ++t) {
                if (tmp[t] == 0) continue;
                tmp[t]--;
                if (calc_shanten_all(tbl, tmp, len_div3) == 0) s_riichi_leg[t] = 1;
                tmp[t]++;
            }
        }

        // Last active tile for anchoring response/agari heads
        int lt = 0;
        if (st.phase == PHASE_RESPONSE) {
            lt = (st.last_discard_tile < 34) ? (int)st.last_discard_tile : 0;
        } else {
            lt = (st.last_draw_tile < 34) ? (int)st.last_draw_tile : 0;
        }
        last_tile[b] = (int64_t)lt;
    }
    __syncwarp();

    int ev_start = s_ev_start;
    int ev_len   = s_ev_len;
    int total_ev = ev_start + ev_len;
    int live_left = 136 - (int)st.kan_cnt - (int)st.live_idx;
    if (live_left < 0) live_left = 0;

    // ---------------------------------------------------------------------
    // 1. Round token (index 0) - lane 0
    // ---------------------------------------------------------------------
    if (lane == 0) {
        uint8_t* rc = round_cat + (size_t)b * 21;
        uint8_t dkind = 1;  // 1=TURN, 2=RIICHI_DISCARD, 3=POST_CALL, 4=RESPONSE, 5=CHANKAN
        if (st.phase == PHASE_RIICHI_DISCARD) dkind = 2;
        else if (st.phase == PHASE_POST_CALL_DISCARD) dkind = 3;
        else if (st.phase == PHASE_RESPONSE) dkind = (st.is_chankan ? 5 : 4);

        uint8_t rwind = (uint8_t)((st.kyoku >> 2) + 1);  // 1=E, 2=S, 3=W
        int draws_bkt = (live_left + 3) / 4;
        if (draws_bkt > 18) draws_bkt = 18;
        int honba_c = st.honba < 16 ? (int)st.honba : 16;
        int kyo_c   = st.kyotaku < 16 ? (int)st.kyotaku : 16;

        uint8_t furiten_disc = ((st.wait_mask[p] & st.river_mask[p]) != 0ULL) ? 1 : 0;
        uint8_t last_ev_t = 1;  // 1=DRAW, 2=DISCARD, 3=KAN
        int last_ev_seat = 0;
        int last_ev_tile = 0;
        uint8_t last_ev_aka = 0;
        if (st.phase == PHASE_RESPONSE) {
            last_ev_t = st.is_chankan ? 3 : 2;
            last_ev_seat = ((st.turn_actor - p + 4) & 3) + 1;
            last_ev_tile = (st.last_discard_tile < 34) ? ((int)st.last_discard_tile + 1) : 0;
            last_ev_aka = st.last_discard_aka;
        } else {
            last_ev_t = 1;
            last_ev_seat = 1;
            last_ev_tile = (st.last_draw_tile < 34) ? ((int)st.last_draw_tile + 1) : 0;
            last_ev_aka = st.last_draw_aka;
        }

        rc[0]  = dkind;
        rc[1]  = rwind;
        rc[2]  = (uint8_t)(st.kyoku + 1);
        rc[3]  = (uint8_t)honba_c;
        rc[4]  = (uint8_t)kyo_c;
        rc[5]  = (uint8_t)draws_bkt;
        rc[6]  = st.kan_cnt;
        rc[7]  = (live_left == 0) ? 1 : 0;
        rc[8]  = st.first_turn_open[p];
        rc[9]  = st.any_call_made;
        rc[10] = (st.kyoku >= 4) ? 1 : 0;
        rc[11] = furiten_disc;
        rc[12] = st.furiten_temp[p];
        rc[13] = st.furiten_riichi[p];
        rc[14] = last_ev_t;
        rc[15] = (uint8_t)last_ev_seat;
        rc[16] = (uint8_t)last_ev_tile;
        rc[17] = last_ev_aka;
        rc[18] = st.is_rinshan;
        rc[19] = st.is_chankan;
        rc[20] = (st.deferred_dora > 0) ? 1 : 0;

        float* rs = round_sca + (size_t)b * 2;
        rs[0] = (float)live_left / 70.0f;
        rs[1] = (float)st.kyotaku / 5.0f;

        // Mask & rel_attr for token 0
        token_mask[(size_t)b * IMM_MAX_S + 0] = 1;
        uint8_t* ra = rel_attr + ((size_t)b * IMM_MAX_S + 0) * 9;
        #pragma unroll
        for (int j = 0; j < 9; ++j) ra[j] = 0;
        ra[2] = (uint8_t)(ev_len > 255 ? 255 : ev_len);  // `now`
    }

    // ---------------------------------------------------------------------
    // 2. Seat tokens (indices 1..4) - lanes 0..3
    // ---------------------------------------------------------------------
    if (lane < 4) {
        int rel = lane;
        int abs_s = (p + rel) & 3;
        int seat_wind = ((abs_s - (int)st.dealer + 4) & 3);  // 0=E..3=N

        // Analyze open melds for this seat
        int kans = 0, open_dora = 0, open_yaku_han = 0;
        int suit_mask = 0, has_term_honor = 0, has_seq = 0, has_trip = 0;
        int rwind_tile = 27 + (st.kyoku >> 2);
        int swind_tile = 27 + seat_wind;
        int mc = (int)st.meld_cnt[abs_s];
        for (int m = 0; m < mc; ++m) {
            uint32_t mm = st.melds[abs_s][m];
            uint8_t mt = meld_type(mm);
            uint8_t bt = meld_base(mm);
            uint8_t ak = meld_aka_mask(mm);
            int ak_cnt = ((ak & 1) + ((ak >> 1) & 1) + ((ak >> 2) & 1));
            open_dora += ak_cnt;
            if (mt == MELD_DAIMINKAN || mt == MELD_KAKAN || mt == MELD_ANKAN) kans++;
            if (mt == MELD_CHI) {
                has_seq = 1;
                suit_mask |= (1 << (bt / 9));
                int bn = bt % 9;
                if (bn == 0 || bn == 6) has_term_honor = 1;
                open_dora += s_dora[bt] + s_dora[bt + 1] + s_dora[bt + 2];
            } else {
                has_trip = 1;
                int mult = (mt == MELD_PON) ? 3 : 4;
                open_dora += s_dora[bt] * mult;
                if (bt < 27) {
                    suit_mask |= (1 << (bt / 9));
                    int bn = bt % 9;
                    if (bn == 0 || bn == 8) has_term_honor = 1;
                } else {
                    suit_mask |= (1 << 3);
                    has_term_honor = 1;
                    if (bt >= 31) open_yaku_han++;
                    if (bt == rwind_tile) open_yaku_han++;
                    if (bt == swind_tile) open_yaku_han++;
                }
            }
        }
        uint8_t open_suit = 0;
        if (mc > 0) {
            int num_suits = (suit_mask & 1) + ((suit_mask >> 1) & 1) + ((suit_mask >> 2) & 1);
            if (num_suits == 0) open_suit = 4;       // HONORS ONLY
            else if (num_suits == 1) open_suit = 1;  // HONITSU / CHINITSU
            else if (num_suits == 2) open_suit = 2;
            else open_suit = 3;
        }
        uint8_t open_tanyao = (mc > 0 && !has_term_honor) ? 1 : 0;
        uint8_t open_trip   = (mc > 0 && has_trip && !has_seq) ? 1 : 0;

        uint8_t* sc = seat_cat + ((size_t)b * 4 + rel) * 16;
        sc[0]  = (uint8_t)(rel + 1);
        sc[1]  = (uint8_t)(seat_wind + 1);
        sc[2]  = (uint8_t)(s_ranks[abs_s] + 1);
        sc[3]  = (uint8_t)(st.riichi[abs_s] + 1);  // 1=none, 2=riichi, 3=daburi
        sc[4]  = st.ippatsu[abs_s];
        sc[5]  = (st.open_meld_cnt[abs_s] == 0) ? 1 : 0;
        sc[6]  = st.first_turn_open[abs_s];
        sc[7]  = st.meld_cnt[abs_s];
        sc[8]  = (uint8_t)kans;
        sc[9]  = (uint8_t)(st.discard_cnt[abs_s] < 24 ? st.discard_cnt[abs_s] : 24);
        sc[10] = (uint8_t)(open_yaku_han < 5 ? open_yaku_han : 5);
        sc[11] = open_suit;
        sc[12] = open_tanyao;
        sc[13] = open_trip;
        sc[14] = (uint8_t)(open_dora < 23 ? open_dora : 23);
        sc[15] = st.nagashi_ok[abs_s];

        float* ss = seat_sca + ((size_t)b * 4 + rel) * 4;
        ss[0] = ((float)st.scores[abs_s] - 25000.0f) * 1e-4f;
        ss[1] = ((float)(st.scores[abs_s] - st.scores[p])) * 1e-4f;
        ss[2] = (abs_s == (int)st.dealer) ? 1.0f : 0.0f;
        ss[3] = (float)s_ranks[abs_s] / 3.0f;

        int tok_idx = 1 + rel;
        token_mask[(size_t)b * IMM_MAX_S + tok_idx] = 1;
        uint8_t* ra = rel_attr + ((size_t)b * IMM_MAX_S + tok_idx) * 9;
        #pragma unroll
        for (int j = 0; j < 9; ++j) ra[j] = 0;
        ra[1] = (uint8_t)(rel + 1);
        ra[3] = s_riichi_ev[rel];
        ra[4] = s_last_disc_ev[rel];
    }

    // ---------------------------------------------------------------------
    // 3. Tile tokens (indices 5..38) - warp-parallel across 34 tiles
    // ---------------------------------------------------------------------
    int rwind_t = 27 + (st.kyoku >> 2);
    for (int t = lane; t < 34; t += 32) {
        uint8_t* tc = tile_cat + ((size_t)b * 34 + t) * 21;
        int rs = red_suit_of_tile((uint8_t)t);
        uint8_t h_aka = (rs >= 0 && ((st.hand_aka[p] >> rs) & 1)) ? 1 : 0;
        uint8_t u_aka = (rs >= 0 && s_aka_vis[rs] == 0) ? 1 : 0;
        uint8_t is_dr = (st.phase != PHASE_RESPONSE && st.last_draw_tile == t) ? 1 : 0;
        uint8_t vis   = s_vis[t];
        uint8_t unvis = (uint8_t)(4 - vis);
        uint8_t own_r = ((st.river_mask[p] >> t) & 1ULL) ? 1 : 0;

        tc[0]  = (uint8_t)(t + 1);
        tc[1]  = st.hands[p][t];
        tc[2]  = h_aka;
        tc[3]  = is_dr;
        tc[4]  = vis;
        tc[5]  = unvis;
        tc[6]  = (uint8_t)(s_dora[t] < 4 ? s_dora[t] : 4);
        tc[7]  = u_aka;
        tc[8]  = own_r;
        tc[9]  = s_safety[0][t];
        tc[10] = s_safety[1][t];
        tc[11] = s_safety[2][t];
        #pragma unroll
        for (int rel = 0; rel < 4; ++rel) {
            int abs_s = (p + rel) & 3;
            int sw_t = 27 + ((abs_s - (int)st.dealer + 4) & 3);
            uint8_t yh = 0;
            if (t >= 31) yh = 1;
            else if (t >= 27) yh = (uint8_t)((t == rwind_t) + (t == sw_t));
            tc[12 + rel] = yh;
        }
        tc[16] = ((st.wait_mask[p] >> t) & 1ULL) ? 1 : 0;
        tc[17] = leg[t];
        tc[18] = (rs >= 0) ? leg[34 + rs] : 0;
        tc[19] = s_riichi_leg[t];
        tc[20] = leg[47 + t];

        int tok_idx = 5 + t;
        token_mask[(size_t)b * IMM_MAX_S + tok_idx] = 1;
        uint8_t* ra = rel_attr + ((size_t)b * IMM_MAX_S + tok_idx) * 9;
        ra[0] = (uint8_t)(t + 1);
        ra[1] = 0;
        ra[2] = 0;
        ra[3] = 0;
        ra[4] = 0;
        ra[5] = 0;
        ra[6] = s_safety[0][t];
        ra[7] = s_safety[1][t];
        ra[8] = s_safety[2][t];
    }

    // ---------------------------------------------------------------------
    // 4. Event tokens (indices 39..39+IMM_MAX_E-1) - warp-parallel
    // ---------------------------------------------------------------------
    for (int i = lane; i < IMM_MAX_E; i += 32) {
        int tok_idx = IMM_FIXED + i;
        uint8_t* ec = event_cat + ((size_t)b * IMM_MAX_E + i) * 12;
        float*   es = event_sca + ((size_t)b * IMM_MAX_E + i);
        uint8_t* ra = rel_attr + ((size_t)b * IMM_MAX_S + tok_idx) * 9;

        if (i >= ev_len) {
            token_mask[(size_t)b * IMM_MAX_S + tok_idx] = 0;
            #pragma unroll
            for (int j = 0; j < 12; ++j) ec[j] = 0;
            es[0] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 9; ++j) ra[j] = 0;
            continue;
        }

        int e_abs = ev_start + i;
        uint32_t ev = st.events[e_abs];
        uint8_t kind = (uint8_t)(ev & 3u);
        uint8_t seat = (uint8_t)((ev >> 2) & 3u);
        uint8_t tile = (uint8_t)((ev >> 4) & 63u);
        uint8_t aka  = (uint8_t)((ev >> 10) & 1u);
        uint8_t b11  = (uint8_t)((ev >> 11) & 1u);
        uint8_t b12  = (uint8_t)((ev >> 12) & 1u);
        uint8_t f13  = (uint8_t)((ev >> 13) & 7u);
        uint8_t ctile = (uint8_t)((ev >> 16) & 63u);
        uint8_t frel  = (uint8_t)((ev >> 22) & 3u);
        uint8_t link  = (uint8_t)((ev >> 24) & 255u);

        int rel_author = (kind == 2) ? 0 : (((seat - p + 4) & 3) + 1);
        uint8_t ekind = 1;  // 1=DISCARD, 2..6=CHI/PON/DAIMINKAN/KAKAN/ANKAN, 7=DORA_IND
        uint8_t called_by = 0;
        uint8_t called_tile_id = 0;
        uint8_t src_seat = 0;
        uint8_t tsumogiri = 0;
        uint8_t riichi_decl = 0;
        uint8_t aka_src = 0;

        if (kind == 0) {
            ekind = 1;
            tsumogiri = b11;
            riichi_decl = b12;
            if (f13 > 0) called_by = (uint8_t)((((f13 - 1) - p + 4) & 3) + 1);
        } else if (kind == 1) {
            ekind = (uint8_t)(1 + f13);  // 2..6
            called_tile_id = (ctile < 34) ? (uint8_t)(ctile + 1) : 0;
            int src_abs = (seat + frel) & 3;
            src_seat = (uint8_t)(((src_abs - p + 4) & 3) + 1);
            aka_src = aka ? (b11 ? 2 : 3) : 1;
        } else {
            ekind = 7;
        }

        int wpos = i + 1;
        int link_wpos = 0;
        if (link != 255 && (int)link >= ev_start && (int)link < total_ev) {
            link_wpos = (int)link - ev_start + 1;
        }
        uint8_t auth_rpos = (rel_author > 0) ? s_riichi_ev[rel_author - 1] : 0;
        uint8_t auth_in_riichi = (auth_rpos > 0 && wpos >= (int)auth_rpos) ? 1 : 0;

        ec[0]  = ekind;
        ec[1]  = (uint8_t)rel_author;
        ec[2]  = (tile < 34) ? (uint8_t)(tile + 1) : 0;
        ec[3]  = aka;
        ec[4]  = tsumogiri;
        ec[5]  = riichi_decl;
        ec[6]  = called_by;
        ec[7]  = called_tile_id;
        ec[8]  = src_seat;
        ec[9]  = aka_src;
        ec[10] = (uint8_t)(wpos < 86 ? wpos : 86);
        ec[11] = auth_in_riichi;

        es[0] = (float)(ev_len - 1 - i) / (float)IMM_MAX_E;

        token_mask[(size_t)b * IMM_MAX_S + tok_idx] = 1;
        ra[0] = (tile < 34) ? (uint8_t)(tile + 1) : 0;
        ra[1] = (uint8_t)rel_author;
        ra[2] = (uint8_t)wpos;
        ra[3] = auth_rpos;
        ra[4] = (rel_author > 0) ? s_last_disc_ev[rel_author - 1] : 0;
        ra[5] = (uint8_t)link_wpos;
        ra[6] = 0; ra[7] = 0; ra[8] = 0;
    }

    // ---------------------------------------------------------------------
    // 4.5. V2 Compacted Legal Action Candidates & Exact Post-Action Lookahead
    //      Strictly decentralized (only visible tiles + own concealed hand).
    // ---------------------------------------------------------------------
    __shared__ uint8_t s_cand_ids[IMM_V2_MAX_K];
    __shared__ int     s_cand_cnt;
    __shared__ int     s_cur_shanten;

    if (lane == 0) {
        int cnt = 0;
        for (int a = 0; a < NUM_ACTIONS && cnt < IMM_V2_MAX_K; ++a) {
            if (leg[a]) {
                s_cand_ids[cnt++] = (uint8_t)a;
            }
        }
        if (cnt == 0) {
            // Defensive fallback (should never happen on live env)
            s_cand_ids[0] = 84;
            cnt = 1;
        }
        for (int k = cnt; k < IMM_V2_MAX_K; ++k) {
            s_cand_ids[k] = 255;
        }
        s_cand_cnt = cnt;
        int cur_sh = calc_shanten_all(tbl, st.hands[p], 4 - (int)st.meld_cnt[p]);
        if (cur_sh < 0) cur_sh = 0;
        if (cur_sh > 6) cur_sh = 6;
        s_cur_shanten = cur_sh;
    }
    __syncwarp();

    if (lane < IMM_V2_MAX_K) {
        int k = lane;
        int valid = (k < s_cand_cnt) ? 1 : 0;
        uint8_t a = s_cand_ids[k];
        cand_act_ids[(size_t)b * IMM_V2_MAX_K + k] = a;
        cand_mask[(size_t)b * IMM_V2_MAX_K + k] = (uint8_t)valid;

        uint8_t* ct = cand_tiles + ((size_t)b * IMM_V2_MAX_K + k) * 3;
        float*   cf = cand_feat  + ((size_t)b * IMM_V2_MAX_K + k) * IMM_V2_ACT_FEAT_DIM;

        ct[0] = 34; ct[1] = 34; ct[2] = 34;
        #pragma unroll
        for (int j = 0; j < IMM_V2_ACT_FEAT_DIM; ++j) cf[j] = 0.0f;

        if (valid) {
            int cur_sh = s_cur_shanten;
            int base_rem = 4 - (int)st.meld_cnt[p];
            int tgt_tile = (st.last_discard_tile < 34) ? (int)st.last_discard_tile : 34;

            uint8_t h_after[34];
            #pragma unroll
            for (int t = 0; t < 34; ++t) h_after[t] = st.hands[p][t];

            int rem_after = base_rem;
            bool do_ukeire = false;
            int primary_t = 34;
            int dora_lost = 0;
            int is_tsumo_giri = 0;
            int is_red_act = 0;
            int is_riichi_leg = 0;

            if (a < 34) {
                // Normal discard tile a
                primary_t = (int)a;
                ct[0] = (uint8_t)a;
                if (h_after[a] > 0) h_after[a]--;
                do_ukeire = true;
                dora_lost = (int)s_dora[a];
                if ((int)st.last_draw_tile == (int)a && st.last_draw_aka == 0) is_tsumo_giri = 1;
                is_riichi_leg = (int)s_riichi_leg[a];
            } else if (a < 37) {
                // Red-5 discard (34=5m, 35=5p, 36=5s)
                int t5 = (a == 34) ? 4 : ((a == 35) ? 13 : 22);
                primary_t = t5;
                ct[0] = (uint8_t)t5;
                if (h_after[t5] > 0) h_after[t5]--;
                do_ukeire = true;
                dora_lost = (int)s_dora[t5] + 1;  // +1 akadora lost
                if ((int)st.last_draw_tile == t5 && st.last_draw_aka == 1) is_tsumo_giri = 1;
                is_red_act = 1;
                is_riichi_leg = (int)s_riichi_leg[t5];
            } else if (a == 37) {
                // Declare Riichi (pooled legal riichi tiles in decoder; hand unchanged yet)
                primary_t = 34;
                do_ukeire = false;
            } else if (a >= 38 && a <= 43) {
                // Chi Low/Mid/High (38..40 normal, 41..43 red)
                int mode = (a >= 41) ? (a - 41) : (a - 38); // 0=low, 1=mid, 2=high
                is_red_act = (a >= 41) ? 1 : 0;
                if (tgt_tile < 27) {
                    int c1 = (mode == 0) ? (tgt_tile + 1) : ((mode == 1) ? (tgt_tile - 1) : (tgt_tile - 2));
                    int c2 = (mode == 0) ? (tgt_tile + 2) : ((mode == 1) ? (tgt_tile + 1) : (tgt_tile - 1));
                    primary_t = tgt_tile;
                    ct[0] = (uint8_t)tgt_tile;
                    if (c1 >= 0 && c1 < 27) {
                        ct[1] = (uint8_t)c1;
                        if (h_after[c1] > 0) h_after[c1]--;
                    }
                    if (c2 >= 0 && c2 < 27) {
                        ct[2] = (uint8_t)c2;
                        if (h_after[c2] > 0) h_after[c2]--;
                    }
                    rem_after = (base_rem > 0) ? (base_rem - 1) : 0;
                }
            } else if (a == 44 || a == 45) {
                // Pon (44 normal, 45 red)
                is_red_act = (a == 45) ? 1 : 0;
                if (tgt_tile < 34) {
                    primary_t = tgt_tile;
                    ct[0] = (uint8_t)tgt_tile;
                    ct[1] = (uint8_t)tgt_tile;
                    int sub = (h_after[tgt_tile] >= 2) ? 2 : (int)h_after[tgt_tile];
                    h_after[tgt_tile] -= (uint8_t)sub;
                    rem_after = (base_rem > 0) ? (base_rem - 1) : 0;
                }
            } else if (a == 46) {
                // Daiminkan
                if (tgt_tile < 34) {
                    primary_t = tgt_tile;
                    ct[0] = (uint8_t)tgt_tile;
                    ct[1] = (uint8_t)tgt_tile;
                    int sub = (h_after[tgt_tile] >= 3) ? 3 : (int)h_after[tgt_tile];
                    h_after[tgt_tile] -= (uint8_t)sub;
                    rem_after = (base_rem > 0) ? (base_rem - 1) : 0;
                }
            } else if (a >= 47 && a <= 80) {
                // Ankan (4 in hand) or Kakan (1 in hand)
                int kt = (int)(a - 47);
                primary_t = kt;
                ct[0] = (uint8_t)kt;
                if (h_after[kt] >= 4) {
                    h_after[kt] -= 4;
                    rem_after = (base_rem > 0) ? (base_rem - 1) : 0;
                } else if (h_after[kt] >= 1) {
                    h_after[kt] -= 1;
                }
                do_ukeire = false;
            } else {
                // 81=Tsumo, 82=Ron, 83=Kyuushu, 84=Pass
                if (tgt_tile < 34 && (a == 82 || a == 84)) {
                    primary_t = tgt_tile;
                    ct[0] = (uint8_t)tgt_tile;
                }
                do_ukeire = (a == 84 && st.phase == PHASE_RESPONSE);
            }

            int sh_after = calc_shanten_all(tbl, h_after, rem_after);
            if (sh_after < 0) sh_after = 0;
            if (sh_after > 6) sh_after = 6;

            int uke_types = 0;
            int uke_copies = 0;
            int uke_dora = 0;
            int fur_after = 0;

            if (do_ukeire) {
                if (sh_after == 0) {
                    uint64_t wm = calc_wait_mask(tbl, h_after, rem_after);
                    uint64_t riv_after = st.river_mask[p] | ((a < 37 && primary_t < 34) ? (1ULL << primary_t) : 0ULL);
                    if ((wm & riv_after) != 0ULL) fur_after = 1;
                    for (int u = 0; u < 34; ++u) {
                        if ((wm >> u) & 1ULL) {
                            int rem_u = 4 - (int)s_vis[u];
                            if (rem_u < 0) rem_u = 0;
                            uke_types++;
                            uke_copies += rem_u;
                            uke_dora += rem_u * (int)s_dora[u];
                        }
                    }
                } else if (sh_after <= 4) {
                    for (int u = 0; u < 34; ++u) {
                        int rem_u = 4 - (int)s_vis[u];
                        if (rem_u <= 0 || h_after[u] >= 4) continue;
                        h_after[u]++;
                        int s_next = calc_shanten_all(tbl, h_after, rem_after);
                        h_after[u]--;
                        if (s_next < sh_after) {
                            uke_types++;
                            uke_copies += rem_u;
                            uke_dora += rem_u * (int)s_dora[u];
                        }
                    }
                }
            }

            cf[0]  = (float)sh_after / 6.0f;
            cf[1]  = (float)(cur_sh - sh_after) * 0.5f;
            cf[2]  = (sh_after == 0) ? 1.0f : 0.0f;
            cf[3]  = (float)(uke_types < 16 ? uke_types : 16) / 16.0f;
            cf[4]  = (float)(uke_copies < 48 ? uke_copies : 48) / 48.0f;
            cf[5]  = (float)(uke_dora < 16 ? uke_dora : 16) / 16.0f;
            cf[6]  = (float)fur_after;
            cf[7]  = (float)(dora_lost < 4 ? dora_lost : 4) * 0.25f;
            cf[8]  = (float)is_tsumo_giri;
            cf[9]  = (float)is_red_act;
            if (primary_t < 34) {
                cf[10] = (float)s_safety[0][primary_t] / 3.0f;
                cf[11] = (float)s_safety[1][primary_t] / 3.0f;
                cf[12] = (float)s_safety[2][primary_t] / 3.0f;
            }
            cf[13] = (float)is_riichi_leg;
        }
    }
    __syncwarp();

    // ---------------------------------------------------------------------
    // 5. Full-Information CTDE Oracle Features (Hands + Live Wall + Ura-Dora)
    //    & Strictly Decentralized Aux Supervision Targets (no wall/ura leakage!)
    // ---------------------------------------------------------------------
    if (!extract_oracle) return;

    __shared__ uint8_t s_ura[34];
    __shared__ float   s_near_draw[4][34];
    __shared__ uint8_t s_all_draw[4][34];
    __shared__ uint8_t s_live_cnt[34];
    __shared__ uint8_t s_first_k[34];
    __shared__ uint8_t s_live_aka[34];

    for (int i = lane; i < 34; i += 32) {
        s_ura[i] = 0;
        s_live_cnt[i] = 0;
        s_first_k[i] = 255;
        s_live_aka[i] = 0;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            s_near_draw[r][i] = 0.0f;
            s_all_draw[r][i] = 0;
        }
    }
    __syncwarp();

    int l_idx = (int)st.live_idx;
    int l_end = 136 - (int)st.kan_cnt;
    if (l_idx < 0) l_idx = 0;
    if (l_end > 136) l_end = 136;
    int next_base = ((int)st.turn_actor + 1 - p + 4) & 3;

    if (lane == 0) {
        // Active hidden ura-dora indicators (wall[5 + 2*d], d = 0..dora_cnt-1)
        int dcnt = (int)st.dora_cnt;
        if (dcnt > 5) dcnt = 5;
        for (int d = 0; d < dcnt; ++d) {
            uint8_t ind = st.wall[5 + d * 2] >> 2;
            if (ind < 34) s_ura[dora_next(ind)]++;
        }
        // Exact remaining live wall scan
        const float cycle_w[4] = {1.0f, 0.75f, 0.50f, 0.30f};
        for (int k = 0; l_idx + k < l_end; ++k) {
            uint8_t phys = st.wall[l_idx + k];
            uint8_t t34 = phys >> 2;
            if (t34 >= 34) continue;
            int rel_d = (next_base + k) & 3;
            s_all_draw[rel_d][t34]++;
            s_live_cnt[t34]++;
            if (k < 16) {
                s_near_draw[rel_d][t34] += cycle_w[k >> 2];
            }
            if (s_first_k[t34] == 255) {
                s_first_k[t34] = (uint8_t)(k < 254 ? k : 254);
            }
            if (is_red_phys(phys)) {
                s_live_aka[t34] = 1;
            }
        }
    }
    __syncwarp();

    // 5a. Oracle seat features [M, 4, 10] (ALL 4 rel seats) + aux_tenpai [M, 3] (lanes 0..3)
    if (lane < 4) {
        int rel = lane;
        int abs_s = (p + rel) & 3;
        uint64_t wm = st.wait_mask[abs_s];
        int is_tp = (wm != 0ULL) ? 1 : 0;
        int wcnt = __popcll(wm);

        // Hidden dora (concealed hand) & hidden ura-dora (concealed + melds)
        int hid_dora = ((st.hand_aka[abs_s] & 1) + ((st.hand_aka[abs_s] >> 1) & 1) + ((st.hand_aka[abs_s] >> 2) & 1));
        int ura_held = 0;
        for (int t = 0; t < 34; ++t) {
            int hc = (int)st.hands[abs_s][t];
            hid_dora += hc * (int)s_dora[t];
            ura_held += hc * (int)s_ura[t];
        }
        int mc_s = (int)st.meld_cnt[abs_s];
        for (int m = 0; m < mc_s; ++m) {
            uint32_t mm = st.melds[abs_s][m];
            uint8_t mt = meld_type(mm);
            uint8_t bt = meld_base(mm);
            if (mt == MELD_CHI) {
                ura_held += (int)s_ura[bt] + (int)s_ura[bt + 1] + (int)s_ura[bt + 2];
            } else {
                int mult = (mt == MELD_PON) ? 3 : 4;
                ura_held += (int)s_ura[bt] * mult;
            }
        }

        // Winning-tile counts & earliest tsumo timing in remaining live wall
        int wait_my = 0;
        int wait_opp = 0;
        float wait_earliest = 0.0f;
        if (wm != 0ULL) {
            for (int t = 0; t < 34; ++t) {
                if ((wm >> t) & 1ULL) {
                    int my_c = (int)s_all_draw[rel][t];
                    wait_my += my_c;
                    wait_opp += (int)s_live_cnt[t] - my_c;
                }
            }
            if (wait_my > 0) {
                int k0 = (rel - next_base + 4) & 3;
                for (int k = k0; l_idx + k < l_end; k += 4) {
                    uint8_t t34 = st.wall[l_idx + k] >> 2;
                    if (t34 < 34 && ((wm >> t34) & 1ULL)) {
                        float sc = 1.0f - (float)k / 70.0f;
                        wait_earliest = (sc > 0.0f) ? sc : 0.0f;
                        break;
                    }
                }
            }
        }

        int fur = (st.furiten_temp[abs_s] || st.furiten_riichi[abs_s] || ((wm & st.river_mask[abs_s]) != 0ULL)) ? 1 : 0;
        int menzen = (st.open_meld_cnt[abs_s] == 0) ? 1 : 0;
        int sh = calc_shanten_all(tbl, st.hands[abs_s], 4 - (int)st.meld_cnt[abs_s]);
        if (sh < 0) sh = 0;
        if (sh > 6) sh = 6;

        float* os = oracle_seat + ((size_t)b * 4 + rel) * 10;
        os[0] = (float)is_tp;
        os[1] = (float)wcnt / 9.0f;
        os[2] = (float)(hid_dora < 12 ? hid_dora : 12) / 6.0f;
        os[3] = (float)fur;
        os[4] = (float)menzen;
        os[5] = (float)sh / 6.0f;
        os[6] = (float)(ura_held < 8 ? ura_held : 8) / 4.0f;
        os[7] = (float)(wait_my < 4 ? wait_my : 4) * 0.25f;
        os[8] = wait_earliest;
        os[9] = (float)(wait_opp < 4 ? wait_opp : 4) * 0.25f;

        if (rel >= 1) {
            aux_tenpai[(size_t)b * 3 + (rel - 1)] = (float)is_tp;
        }
    }

    // 5b. Oracle tile features [M, 34, 24] + aux_wait [M, 3, 34] + aux_danger [M, 3, 34]
    for (int t = lane; t < 34; t += 32) {
        float* ot = oracle_tile + ((size_t)b * 34 + t) * 24;
        int rs = red_suit_of_tile((uint8_t)t);

        // Live-wall & ura-dora channels (12..23)
        ot[12] = s_near_draw[0][t];
        ot[13] = s_near_draw[1][t];
        ot[14] = s_near_draw[2][t];
        ot[15] = s_near_draw[3][t];
        ot[16] = (float)s_all_draw[0][t] * 0.5f;
        ot[17] = (float)s_all_draw[1][t] * 0.5f;
        ot[18] = (float)s_all_draw[2][t] * 0.5f;
        ot[19] = (float)s_all_draw[3][t] * 0.5f;
        ot[20] = (float)s_live_cnt[t] * 0.25f;
        ot[21] = (s_first_k[t] < 255) ? fmaxf(0.0f, 1.0f - (float)s_first_k[t] / 70.0f) : 0.0f;
        ot[22] = (float)s_live_aka[t];
        ot[23] = (float)(s_ura[t] < 4 ? s_ura[t] : 4) * 0.5f;

        for (int opp = 0; opp < 3; ++opp) {
            int abs_o = (p + 1 + opp) & 3;
            uint8_t hcnt = st.hands[abs_o][t];
            uint8_t haka = (rs >= 0 && ((st.hand_aka[abs_o] >> rs) & 1)) ? 1 : 0;
            uint64_t wm = st.wait_mask[abs_o];
            int is_w = ((wm >> t) & 1ULL) ? 1 : 0;

            // Count of tile t in opponent's melds
            int mcnt_t = 0;
            int mc = (int)st.meld_cnt[abs_o];
            for (int m = 0; m < mc; ++m) {
                uint32_t mm = st.melds[abs_o][m];
                uint8_t mt = meld_type(mm);
                uint8_t bt = meld_base(mm);
                if (mt == MELD_CHI) {
                    if (t >= bt && t <= bt + 2) mcnt_t++;
                } else if (bt == t) {
                    mcnt_t += (mt == MELD_PON) ? 3 : 4;
                }
            }

            ot[opp * 4 + 0] = (float)hcnt * 0.25f;
            ot[opp * 4 + 1] = (float)haka;
            ot[opp * 4 + 2] = (float)is_w;
            ot[opp * 4 + 3] = (float)mcnt_t * 0.25f;

            aux_wait[(size_t)b * 3 * 34 + opp * 34 + t] = (float)is_w;

            // Exact deal-in danger points (visible dora + aka, no ura-dora leakage)
            float danger_pts = 0.0f;
            if (is_w) {
                bool fur = st.furiten_temp[abs_o] || st.furiten_riichi[abs_o] || ((wm & st.river_mask[abs_o]) != 0ULL);
                if (!fur) {
                    AgariInput ain;
                    #pragma unroll
                    for (int k = 0; k < 34; ++k) ain.tiles[k] = st.hands[abs_o][k];
                    ain.tiles[t]++;
                    ain.n_chi = 0; ain.n_pon = 0; ain.n_minkan = 0; ain.n_ankan = 0;
                    for (int m = 0; m < mc; ++m) {
                        uint32_t mm = st.melds[abs_o][m];
                        uint8_t mt = meld_type(mm);
                        uint8_t bt = meld_base(mm);
                        if (mt == MELD_CHI) ain.chis[ain.n_chi++] = bt;
                        else if (mt == MELD_PON) ain.pons[ain.n_pon++] = bt;
                        else if (mt == MELD_ANKAN) ain.ankans[ain.n_ankan++] = bt;
                        else ain.minkans[ain.n_minkan++] = bt;
                    }
                    ain.bakaze = bakaze_of(st);
                    ain.jikaze = jikaze_of(st, abs_o);
                    ain.winning_tile = (uint8_t)t;
                    ain.is_ron = 1;
                    ain.is_oya = (abs_o == (int)st.dealer) ? 1 : 0;
                    uint8_t add_han = 0;
                    if (st.riichi[abs_o] == 1) add_han += 1;
                    else if (st.riichi[abs_o] == 2) add_han += 2;
                    if (st.ippatsu[abs_o]) add_han += 1;
                    if (live_left == 0) add_han += 1;
                    ain.additional_han = add_han;
                    ain.extra_yakuman = 0;
                    ain.dora_count = (uint8_t)(count_player_doras(st, abs_o, false, 0) + s_dora[t]);
                    AgariResult ar = calc_agari(ain);
                    if (ar.valid) {
                        danger_pts = (float)(ar.ron_pay + (int32_t)st.honba * 300) * 1e-4f;
                    }
                }
            }
            aux_danger[(size_t)b * 3 * 34 + opp * 34 + t] = danger_pts;
        }
    }
}


// =========================================================================
// Fused Cross-Attention Relation Bias Forward & Shared-Mem Reduced Backward
// Eliminates global atomicAdd contention on cross_rel_tbl [16, H] (~12x faster!)
// =========================================================================
__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    return (uint16_t)((u + 0x7FFFu + lsb) >> 16);
}
__device__ __forceinline__ float bf16_u16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

extern "C" __global__ void build_cross_rel_bf16_kernel(
    const uint8_t*   __restrict__ rel_ids,    // [B, K, S] uint8 in [0..15]
    const uint8_t*   __restrict__ tok_mask,   // [B, S] uint8 (0=pad)
    const float*     __restrict__ rel_tbl,    // [16, H] float32
    uint16_t*   __restrict__ out_bias,   // [B, H, K, S] bf16
    int B, int K, int S, int H) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    if (b >= B || h >= H) return;

    __shared__ float s_tbl[16];
    if (threadIdx.x < 16) s_tbl[threadIdx.x] = rel_tbl[threadIdx.x * H + h];
    __syncthreads();

    int KS = K * S;
    const uint8_t* r_row = rel_ids + (size_t)b * KS;
    const uint8_t* m_row = tok_mask + (size_t)b * S;
    uint16_t* dst = out_bias + ((size_t)b * H + h) * KS;

    for (int idx = threadIdx.x; idx < KS; idx += blockDim.x) {
        int s = idx % S;
        float v = m_row[s] ? s_tbl[r_row[idx] & 15u] : -1e4f;
        dst[idx] = f32_to_bf16_u16(v);
    }
}

extern "C" __global__ void build_cross_rel_f32_kernel(
    const uint8_t* __restrict__ rel_ids,
    const uint8_t* __restrict__ tok_mask,
    const float*   __restrict__ rel_tbl,
    float*         __restrict__ out_bias,
    int B, int K, int S, int H) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    if (b >= B || h >= H) return;

    __shared__ float s_tbl[16];
    if (threadIdx.x < 16) s_tbl[threadIdx.x] = rel_tbl[threadIdx.x * H + h];
    __syncthreads();

    int KS = K * S;
    const uint8_t* r_row = rel_ids + (size_t)b * KS;
    const uint8_t* m_row = tok_mask + (size_t)b * S;
    float* dst = out_bias + ((size_t)b * H + h) * KS;

    for (int idx = threadIdx.x; idx < KS; idx += blockDim.x) {
        int s = idx % S;
        dst[idx] = m_row[s] ? s_tbl[r_row[idx] & 15u] : -1e4f;
    }
}

extern "C" __global__ void reduce_cross_rel_bf16_kernel(
    const uint16_t* __restrict__ grad_bias, // [B, H, K, S] bf16
    const uint8_t*       __restrict__ rel_ids,   // [B, K, S] uint8
    const uint8_t*       __restrict__ tok_mask,  // [B, S] uint8
    float*               __restrict__ grad_tbl,  // [16, H] float32 (zero-init)
    int B, int K, int S, int H) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    if (b >= B || h >= H) return;

    float local[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) local[i] = 0.0f;

    int KS = K * S;
    const uint8_t* r_row = rel_ids + (size_t)b * KS;
    const uint8_t* m_row = tok_mask + (size_t)b * S;
    const uint16_t* g_row = grad_bias + ((size_t)b * H + h) * KS;

    for (int idx = threadIdx.x; idx < KS; idx += blockDim.x) {
        int s = idx % S;
        if (m_row[s]) {
            local[r_row[idx] & 15u] += bf16_u16_to_f32(g_row[idx]);
        }
    }

    __shared__ float s_acc[16];
    if (threadIdx.x < 16) s_acc[threadIdx.x] = 0.0f;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (local[i] != 0.0f) atomicAdd(&s_acc[i], local[i]);
    }
    __syncthreads();
    if (threadIdx.x < 16 && s_acc[threadIdx.x] != 0.0f) {
        atomicAdd(&grad_tbl[threadIdx.x * H + h], s_acc[threadIdx.x]);
    }
}

extern "C" __global__ void reduce_cross_rel_f32_kernel(
    const float*   __restrict__ grad_bias,
    const uint8_t* __restrict__ rel_ids,
    const uint8_t* __restrict__ tok_mask,
    float*         __restrict__ grad_tbl,
    int B, int K, int S, int H) {
    int b = blockIdx.x;
    int h = blockIdx.y;
    if (b >= B || h >= H) return;

    float local[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) local[i] = 0.0f;

    int KS = K * S;
    const uint8_t* r_row = rel_ids + (size_t)b * KS;
    const uint8_t* m_row = tok_mask + (size_t)b * S;
    const float* g_row = grad_bias + ((size_t)b * H + h) * KS;

    for (int idx = threadIdx.x; idx < KS; idx += blockDim.x) {
        int s = idx % S;
        if (m_row[s]) {
            local[r_row[idx] & 15u] += g_row[idx];
        }
    }

    __shared__ float s_acc[16];
    if (threadIdx.x < 16) s_acc[threadIdx.x] = 0.0f;
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (local[i] != 0.0f) atomicAdd(&s_acc[i], local[i]);
    }
    __syncthreads();
    if (threadIdx.x < 16 && s_acc[threadIdx.x] != 0.0f) {
        atomicAdd(&grad_tbl[threadIdx.x * H + h], s_acc[threadIdx.x]);
    }
}
