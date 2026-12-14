#include "sim.cu"

// =========================================================================
// GPU-Batched Exact Real-Replay Verifier Kernel!
// Replays B independent Tenhou rounds in parallel on GPU using the EXACT
// init_round_from_wall / compute_legal_mask / step_one_table path!
//
// cmd (uint64_t) bit layout:
//   [0..7]   act        (0..83, or 255 = end)
//   [8..15]  resp[0]    (0..84)
//   [16..23] resp[1]    (0..84)
//   [24..31] resp[2]    (0..84)
//   [32..39] resp[3]    (0..84)
//   [40..47] flags:
//              bit 0 (0x01): has_any_resp (MJAI had >=1 hora/pon/daiminkan/chi after act)
//              bit 1 (0x02): ryukyoku_next (next MJAI event is ryukyoku)
//              bit 2 (0x04): is_riichi_discard (dahai immediately after reach)
//              bit 3 (0x08): is_kan_cmd (ankan/kakan)
//              bit 4 (0x10): is_kyuushu_cmd (act == 83)
//   [48..55] exp_actor  (0..3, or 255 = don't check)
//
// init_meta[b, 8] (int32): [kyoku, honba, kyotaku, round_mode, s0, s1, s2, s3]
// exp_end[b, 8]   (int32): [has_next, exp_kyoku, exp_honba, exp_kyotaku, es0, es1, es2, es3]
//
// err_code[b] (int32):
//   0 = PASS
//   1 = ACTOR_MISMATCH
//   2 = ILLEGAL_TURN_ACT
//   3 = ILLEGAL_RESP_ACT
//   4 = MISSED_RESPONSE
//   5 = PREMATURE_GAME_OVER
//   6 = END_STATE_MISMATCH (next round kyoku/honba/kyotaku/scores)
//   7 = EXPECTED_GAME_OVER (final round but done==0)
//   8 = FINAL_SCORE_MISMATCH (final round done==1 but scores differ)
// =========================================================================

static constexpr int MAX_REPLAY_CMDS = 160;

extern "C" __global__ void replay_verify_batch_kernel(
    TableState*     __restrict__ states,      // [B]
    const uint8_t*  __restrict__ walls,       // [B, 136]
    const int32_t*  __restrict__ init_meta,   // [B, 8]
    const int32_t*  __restrict__ exp_end,     // [B, 8]
    const uint64_t* __restrict__ cmds,        // [B, MAX_REPLAY_CMDS]
    const uint8_t*  __restrict__ suit_key,
    const uint8_t*  __restrict__ honor_key,
    const uint8_t*  __restrict__ suit_vec,
    const uint8_t*  __restrict__ honor_vec,
    int32_t*        __restrict__ err_code,    // [B]
    int32_t*        __restrict__ err_info,    // [B]
    int32_t*        __restrict__ out_actual,  // [B, 8]: done, kyoku, honba, kyotaku, s0..s3
    int32_t*        __restrict__ out_steps,   // [B]
    int B) {

    int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= B) return;

    ShantenTables tbl{suit_key, honor_key, suit_vec, honor_vec};
    TableState& st = states[b];
    const int32_t* im = init_meta + (size_t)b * 8;
    const int32_t* ee = exp_end + (size_t)b * 8;
    const uint64_t* bc = cmds + (size_t)b * MAX_REPLAY_CMDS;

    init_round_from_wall(st, tbl, walls + (size_t)b * 136, im + 4, im[0], im[1], im[2], im[3]);

    uint8_t mask[NUM_ACTIONS];
    int steps = 0;
    int32_t ecode = 0;
    int32_t einfo = 0;

    for (int ci = 0; ci < MAX_REPLAY_CMDS; ++ci) {
        uint64_t c = bc[ci];
        uint8_t act = (uint8_t)(c & 0xFFu);
        if (act == 255) break;
        if (st.done) break;

        uint8_t flags = (uint8_t)((c >> 40) & 0xFFu);
        uint8_t exp_actor = (uint8_t)((c >> 48) & 0xFFu);
        bool has_any_resp = (flags & 0x01u) != 0;
        bool ryukyoku_next = (flags & 0x02u) != 0;
        bool is_riichi_disc = (flags & 0x04u) != 0;
        bool is_kan_cmd = (flags & 0x08u) != 0;
        bool is_kyuushu_cmd = (flags & 0x10u) != 0;

        compute_legal_mask(st, tbl, mask);

        if (is_kyuushu_cmd) {
            // Only submit Kyuushu if round hasn't already transitioned and mask[83] is legal
            if (st.round_seq == 0 && mask[83]) {
                step_one_table(st, tbl, 83);
                steps++;
            }
            break;
        }

        if (exp_actor != 255 && st.current_player != exp_actor) {
            ecode = 1;
            einfo = (ci << 16) | ((int32_t)st.current_player << 8) | (int32_t)exp_actor;
            break;
        }
        if (act >= NUM_ACTIONS || !mask[act]) {
            ecode = 2;
            einfo = (ci << 16) | ((int32_t)st.phase << 8) | (int32_t)act;
            break;
        }

        step_one_table(st, tbl, act);
        steps++;

        if (act == 81) {
            // Tsumo ended round
            break;
        }

        if (act <= 36 || is_kan_cmd) {
            if (!st.done && st.phase == PHASE_RESPONSE) {
                uint8_t r[4];
                r[0] = (uint8_t)((c >> 8) & 0xFFu);
                r[1] = (uint8_t)((c >> 16) & 0xFFu);
                r[2] = (uint8_t)((c >> 24) & 0xFFu);
                r[3] = (uint8_t)((c >> 32) & 0xFFu);

                int r_cnt = (st.riichi[0] > 0) + (st.riichi[1] > 0) + (st.riichi[2] > 0) + (st.riichi[3] > 0);
                bool try_sancha = (!has_any_resp) && ryukyoku_next
                    && (__popc((unsigned int)st.pending_resp_mask) == 3)
                    && !(r_cnt == 3 && is_riichi_disc)
                    && (st.kan_cnt < 4);

                bool any_ron = (r[0] == 82 || r[1] == 82 || r[2] == 82 || r[3] == 82);
                bool did_sancha = false;

                while (!st.done && st.phase == PHASE_RESPONSE) {
                    int rp = st.current_player;
                    compute_legal_mask(st, tbl, mask);
                    uint8_t ra = r[rp];
                    if (ra == 84 && try_sancha && mask[82]) {
                        ra = 82;
                        did_sancha = true;
                    }
                    if (ra >= NUM_ACTIONS || !mask[ra]) {
                        ecode = 3;
                        einfo = (ci << 16) | (rp << 8) | (int32_t)ra;
                        break;
                    }
                    step_one_table(st, tbl, ra);
                    steps++;
                }
                if (ecode != 0) break;
                if (any_ron || did_sancha) break;
            } else {
                if (has_any_resp) {
                    ecode = 4;
                    einfo = (ci << 16) | (int32_t)act;
                    break;
                }
            }
        }
    }

    if (ecode == 0) {
        int has_next = ee[0];
        if (has_next) {
            if (st.done) {
                ecode = 5;
            } else if (
                (int32_t)st.kyoku != ee[1] ||
                (int32_t)st.honba != ee[2] ||
                (int32_t)st.kyotaku != ee[3] ||
                st.scores[0] != ee[4] || st.scores[1] != ee[5] ||
                st.scores[2] != ee[6] || st.scores[3] != ee[7]) {
                ecode = 6;
            }
        } else {
            if (!st.done) {
                ecode = 7;
            } else if (
                ee[1] == 1 && ( // ee[1]==1 flags that expected final scores are populated in ee[4..7]
                    st.scores[0] != ee[4] || st.scores[1] != ee[5] ||
                    st.scores[2] != ee[6] || st.scores[3] != ee[7])) {
                ecode = 8;
            }
        }
    }

    err_code[b] = ecode;
    err_info[b] = einfo;
    out_steps[b] = steps;
    if (ecode != 0) {
        int32_t* dst = out_actual + (size_t)b * 8;
        dst[0] = (int32_t)st.done;
        dst[1] = (int32_t)st.kyoku;
        dst[2] = (int32_t)st.honba;
        dst[3] = (int32_t)st.kyotaku;
        dst[4] = st.scores[0];
        dst[5] = st.scores[1];
        dst[6] = st.scores[2];
        dst[7] = st.scores[3];
    }
}
