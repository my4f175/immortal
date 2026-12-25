// Native dual CPU/CUDA 4P Riichi observation projector, legal mask, and zero-JSON
// ImmortalEnv TableState -> Miai stream synchronization engine.
//
// Attribution: 4P observation schema, reversal table, and legal mask logic adapted from
// Mikiri (Copyright (c) 2026 nanomena, MIT License). Ported to STL-free dual
// __host__ __device__ C++17/CUDA for zero-dependency execution inside Immortal.
#pragma once

#include "miai_dp.cuh"

#if defined(__CUDACC__)
#define MIAI_CONST __device__
#else
#define MIAI_CONST static
#endif

namespace miai_native {

constexpr int32_t PHASE_TURN = 0;
constexpr int32_t PHASE_CLAIM_DISCARD = 1;
constexpr int32_t PHASE_CLAIM_AFTER_KAN = 2;
constexpr int32_t PHASE_HAND_END = 3;
constexpr int32_t PHASE_CLAIM_AFTER_KITA = 4;

constexpr int32_t TURN_NONE = 0;
constexpr int32_t TURN_DRAW = 1;
constexpr int32_t TURN_RINSHAN = 2;
constexpr int32_t TURN_CALL = 3;
constexpr int32_t TURN_RIICHI = 4;

constexpr int32_t END_NONE = 0;
constexpr int32_t END_RON = 1;
constexpr int32_t END_TSUMO = 2;
constexpr int32_t END_EXHAUSTIVE = 3;
constexpr int32_t END_NAGASHI = 4;
constexpr int32_t END_FOUR_RIICHIS = 5;
constexpr int32_t END_THREE_RONS = 6;
constexpr int32_t END_FOUR_KANS = 7;
constexpr int32_t END_FOUR_WINDS = 8;
constexpr int32_t END_KYUUSHU = 9;

MIAI_HD inline int32_t tile37_to_type(int32_t t37) {
    if (t37 < 0) return -1;
    if (t37 < 34) return t37;
    if (t37 == 34) return 4;
    if (t37 == 35) return 13;
    if (t37 == 36) return 22;
    return -1;
}

MIAI_HD inline bool tile37_is_red(int32_t t37) {
    return t37 >= 34 && t37 <= 36;
}

MIAI_HD inline int32_t tile_type_red_id(int32_t type) {
    if (type == 4) return 34;
    if (type == 13) return 35;
    if (type == 22) return 36;
    return -1;
}

MIAI_HD inline int32_t make_tile37(int32_t tile34, bool aka) {
    if (tile34 < 0 || tile34 >= 34) return -1;
    if (aka) {
        int32_t rid = tile_type_red_id(tile34);
        if (rid >= 0) return rid;
    }
    return tile34;
}

MIAI_HD inline int32_t phys136_to_tile37(uint8_t phys) {
    int32_t t34 = static_cast<int32_t>(phys >> 2);
    bool aka = (phys == 16u || phys == 52u || phys == 88u);
    return make_tile37(t34, aka);
}

struct MeldRecord {
    uint16_t packed = 65535;
    bool active = false;
    bool is_chi = false;
    bool is_pon = false;
    bool is_kan = false;
    bool is_closed_kan = false;
    bool is_added_kan = false;
    bool contains_red = false;
    bool target_is_red = false;
    bool hand_red = false;
    int32_t target_type = -1;
    int32_t chi_low_type = -1;
    int32_t from_relative = 0;
};

struct RiverEntry {
    int32_t tile37 = -1;
    bool tsumogiri = false;
    bool riichi_decl = false;
    bool called_away = false;
};

struct SeatState {
    int32_t init_wind = 0;
    int32_t seat_wind = 0;
    int32_t score = 250;
    bool riichi = false;
    bool riichi_declared = false;
    bool double_riichi = false;
    bool double_riichi_pending = false;
    bool ippatsu = false;
    bool concealed = true;
    bool furiten_by_discard = false;
    bool furiten_by_pass = false;
    bool nagashi_possible = true;
    bool shown = false;
    int32_t kita_count = 0;

    MiaiArr<int32_t, 37> hand37{};
    int32_t meld_count = 0;
    MiaiArr<MeldRecord, 4> melds{};
    int32_t river_count = 0;
    MiaiArr<RiverEntry, 32> river{};

    MiaiArr<bool, 34> passed{};
    MiaiArr<bool, 34> after_riichi{};
    MiaiArr<bool, 34> since_discard{};
    MiaiArr<int32_t, 4> reward{};

    MIAI_HD inline void fill_hand34(int32_t out[34]) const {
        for (int t = 0; t < 34; ++t) out[t] = hand37[t];
        out[4] += hand37[34];
        out[13] += hand37[35];
        out[22] += hand37[36];
    }

    MIAI_HD inline int32_t hand_size() const {
        int32_t s = 0;
        for (int t = 0; t < 37; ++t) s += hand37[t];
        return s;
    }

    MIAI_HD inline int32_t kan_count() const {
        int32_t k = 0;
        for (int m = 0; m < meld_count; ++m) {
            if (melds[m].active && melds[m].is_kan) ++k;
        }
        return k;
    }
};

struct RiichiTableState {
    int32_t players = 4;
    bool east_only = false;
    bool use_red_fives = true;
    int32_t round_wind = 0;
    int32_t round_num = 0;
    int32_t dealer = 0;
    int32_t honba = 0;
    int32_t kyotaku = 0;
    int32_t live_wall = 70;
    int32_t phase = PHASE_TURN;
    int32_t focus = 0;
    int32_t turn_kind = TURN_NONE;
    bool is_haitei = false;
    bool first_turn_uninterrupted = true;
    bool next_tsumo_is_rinshan = false;
    bool hide_pending_kan_dora = false;
    bool viewer_hand_incomplete = false;
    int32_t ended = END_NONE;
    int32_t last_draw = -1;
    int32_t claim_tile = -1;
    int32_t claim_from = -1;
    int32_t won_tile = -1;
    bool claim_viewer_was_furiten = false;
    int32_t dora_count = 0;
    MiaiArr<int32_t, 5> dora_indicators{};
    MiaiArr<SeatState, 4> seats{};

    MIAI_HD inline bool is_3p() const { return players == 3; }
    MIAI_HD inline int32_t tile_keys() const { return is_3p() ? 27 : 34; }
    MIAI_HD inline int32_t keys() const { return tile_keys() + players + 1; }
    MIAI_HD inline int32_t slots() const { return is_3p() ? 60 : 72; }
    MIAI_HD inline int32_t tile_families() const { return is_3p() ? 15 : 20; }
    MIAI_HD inline int32_t actions() const { return tile_keys() * tile_families() + 4; }
    MIAI_HD inline int32_t total_round_index() const { return round_wind * players + round_num; }
    MIAI_HD inline int32_t round_limit() const { return (east_only ? 1 : 2) * players - 1; }
    MIAI_HD inline int32_t target_score() const { return is_3p() ? 400 : 300; }
};




constexpr int32_t ABSENT = -1;
MIAI_CONST constexpr int32_t BASE_POINTS[15] = {
    240, 320, 400, 480, 640, 800, 960, 1280, 1600, 1920, 2000, 3000, 4000, 6000, 8000,
};

// 4P compact actor tile/seat/register slot sizes.
MIAI_CONST constexpr int32_t TILE_SIZES_4P[72] = {
    9, 2,
    19,19,19,19,19,19,19,19,19,19,19,19,19,19,19,19,
    4,
    3, 9,
    11,11,11,11, 11,11,11,11, 11,11,11,11, 11,11,11,11,
    9,9,9,9, 9,9,9,9, 2,2,2,2, 2,2,2,2, 9,9,9,9,
    3, 3, 9, 9, 5, 3, 2,
    3,3,3,3, 9,9,9,9,
};
MIAI_CONST constexpr int32_t SEAT_SIZES_4P[52] = {
    4,4,2, 16,10,10, 4,3,2,2,2,5,5,9,2,
    9,2,2,6,24,2,
    16,16,16,16,16,16,16,16,16,
    3,
    19,19,19,19,19,19,19,19,19,19,19,19,19,19,19,19,
    4, 12,12,12,12,
};
MIAI_CONST constexpr int32_t REG_SIZES_4P[15] = {4,4,16,16,18,4,4,4,5,2,5,2,2,10,14};

// 3P compact actor tile/seat/register slot sizes.
MIAI_CONST constexpr int32_t TILE_SIZES_3P[60] = {
    9, 2,
    19,19,19,19,19,19,19,19,19,19,19,19,19,19,19,
    4,
    3, 9,
    11,11,11,11, 11,11,11,11, 11,11,11,11,
    9,9,9, 9,9,9, 2,2,2, 2,2,2, 9,9,9,
    3, 3, 9, 9, 5, 3, 2,
    3,3,3, 9,9,9,
};
MIAI_CONST constexpr int32_t SEAT_SIZES_3P[47] = {
    3,3,2, 16,10,10, 3,3,2,2,2,5,5,9,2,
    9,2,6,24,2,
    16,16,16,16,16,16,
    3, 5,
    19,19,19,19,19,19,19,19,19,19,19,19,19,19,19,
    4, 12,12,12,
};
MIAI_CONST constexpr int32_t REG_SIZES_3P[15] = {4,3,16,16,19,3,5,3,5,2,5,2,2,10,14};

MIAI_HD inline bool is_five_type(int32_t type) {
    return type == 4 || type == 13 || type == 22;
}

MIAI_HD inline int32_t hand_class_for_type(const SeatState& seat, int32_t type) {
    const int32_t ord = seat.hand37[type];
    const int32_t rid = tile_type_red_id(type);
    const int32_t red = (rid >= 0) ? seat.hand37[rid] : 0;
    return ord + 5 * red;
}

MIAI_HD inline int32_t tile_flag_class(int32_t t37, int32_t type, int32_t red_val) {
    if (t37 < 0 || tile37_to_type(t37) != type) return 0;
    return tile37_is_red(t37) ? red_val : 1;
}

MIAI_HD inline bool is_terminal_or_honor(int32_t t) {
    return t >= 27 || (t >= 0 && (t % 9 == 0 || t % 9 == 8));
}

MIAI_HD inline bool is_yakuhai_tile(int32_t t, int32_t seat_wind, int32_t round_wind) {
    return t >= 31 || t == 27 + seat_wind || t == 27 + round_wind;
}

MIAI_HD inline bool is_green_tile(int32_t t) {
    return t == 19 || t == 20 || t == 21 || t == 23 || t == 25 || t == 32;
}

struct CompleteSet {
    bool is_seq = false;
    bool is_closed = true;
    int32_t low = 0;  // lowest tile for sequence, or tile type for triplet/kan
};

MIAI_HD inline bool evaluate_decomp_yaku(
    const CompleteSet sets[4],
    int32_t pair_t,
    int32_t win_type,
    bool is_tsumo,
    bool concealed,
    int32_t seat_wind,
    int32_t round_wind
) {
    // 1. Yakuhai triplet/kan.
    for (int i = 0; i < 4; ++i) {
        if (!sets[i].is_seq && is_yakuhai_tile(sets[i].low, seat_wind, round_wind)) return true;
    }
    // 2. Toitoi (all triplets/kans).
    bool all_triplets = true;
    for (int i = 0; i < 4; ++i) all_triplets &= !sets[i].is_seq;
    if (all_triplets) return true;
    // 3. Chanta / Junchan (every set and pair has a terminal or honor).
    if (is_terminal_or_honor(pair_t)) {
        bool chanta = true;
        for (int i = 0; i < 4; ++i) {
            const bool has_th = sets[i].is_seq
                ? (sets[i].low % 9 == 0 || sets[i].low % 9 == 6)
                : is_terminal_or_honor(sets[i].low);
            chanta &= has_th;
        }
        if (chanta) return true;
    }
    // 4. Ittsu (123 + 456 + 789 of one suit).
    for (int s = 0; s < 3; ++s) {
        bool has0 = false, has3 = false, has6 = false;
        for (int i = 0; i < 4; ++i) {
            if (!sets[i].is_seq) continue;
            if (sets[i].low == 9 * s + 0) has0 = true;
            if (sets[i].low == 9 * s + 3) has3 = true;
            if (sets[i].low == 9 * s + 6) has6 = true;
        }
        if (has0 && has3 && has6) return true;
    }
    // 5. Sanshoku doujun & sanshoku doukou.
    for (int r = 0; r < 7; ++r) {
        bool s0 = false, s1 = false, s2 = false;
        for (int i = 0; i < 4; ++i) {
            if (!sets[i].is_seq) continue;
            if (sets[i].low == r) s0 = true;
            if (sets[i].low == 9 + r) s1 = true;
            if (sets[i].low == 18 + r) s2 = true;
        }
        if (s0 && s1 && s2) return true;
    }
    for (int r = 0; r < 9; ++r) {
        bool t0 = false, t1 = false, t2 = false;
        for (int i = 0; i < 4; ++i) {
            if (sets[i].is_seq) continue;
            if (sets[i].low == r) t0 = true;
            if (sets[i].low == 9 + r) t1 = true;
            if (sets[i].low == 18 + r) t2 = true;
        }
        if (t0 && t1 && t2) return true;
    }
    // 6. Shousangen / Daisangen / Shousuushii / Daisuushii.
    int dragon_trips = 0, wind_trips = 0;
    for (int i = 0; i < 4; ++i) {
        if (!sets[i].is_seq) {
            if (sets[i].low >= 31) ++dragon_trips;
            else if (sets[i].low >= 27) ++wind_trips;
        }
    }
    if (dragon_trips == 3 || (dragon_trips == 2 && pair_t >= 31)) return true;
    if (wind_trips == 4 || (wind_trips == 3 && pair_t >= 27 && pair_t <= 30)) return true;

    // 7. Concealed-only yaku: Iipeikou, Pinfu, and Sanankou (with Ron triplet attribution).
    if (concealed) {
        for (int i = 0; i < 4; ++i) {
            if (!sets[i].is_seq) continue;
            for (int j = i + 1; j < 4; ++j) {
                if (sets[j].is_seq && sets[i].low == sets[j].low) return true;  // Iipeikou
            }
        }
        bool all_seq = true;
        for (int i = 0; i < 4; ++i) all_seq &= sets[i].is_seq;
        if (all_seq && !is_yakuhai_tile(pair_t, seat_wind, round_wind)) {
            for (int i = 0; i < 4; ++i) {
                const int32_t low = sets[i].low;
                const int32_t rank = low % 9;
                if ((win_type == low && rank < 6) || (win_type == low + 2 && rank > 0)) {
                    return true;  // Pinfu (ryanmen wait)
                }
            }
        }
    }
    // 8. Sanankou: >= 3 concealed triplets (on Ron, if win_type can be attributed to pair or a sequence,
    //    no closed triplet loses concealment; otherwise one matching closed triplet becomes open).
    int closed_trips = 0;
    bool win_in_pair_or_seq = (pair_t == win_type);
    bool win_in_closed_trip = false;
    for (int i = 0; i < 4; ++i) {
        if (!sets[i].is_closed) continue;
        if (sets[i].is_seq) {
            if (win_type >= sets[i].low && win_type <= sets[i].low + 2) win_in_pair_or_seq = true;
        } else {
            ++closed_trips;
            if (sets[i].low == win_type) win_in_closed_trip = true;
        }
    }
    if (!is_tsumo && !win_in_pair_or_seq && win_in_closed_trip) --closed_trips;
    if (closed_trips >= 3) return true;
    return false;
}

MIAI_HD inline bool search_closed_sets_yaku(
    int32_t h[34],
    int32_t start_t,
    CompleteSet sets[4],
    int32_t set_idx,
    int32_t pair_t,
    int32_t win_type,
    bool is_tsumo,
    bool concealed,
    int32_t seat_wind,
    int32_t round_wind
) {
    while (start_t < 34 && h[start_t] == 0) ++start_t;
    if (start_t == 34) {
        if (set_idx != 4) return false;
        return evaluate_decomp_yaku(sets, pair_t, win_type, is_tsumo, concealed, seat_wind, round_wind);
    }
    if (set_idx >= 4) return false;
    // Try triplet at start_t.
    if (h[start_t] >= 3) {
        h[start_t] -= 3;
        sets[set_idx] = CompleteSet{false, true, start_t};
        const bool ok = search_closed_sets_yaku(
            h, start_t, sets, set_idx + 1, pair_t, win_type, is_tsumo, concealed, seat_wind, round_wind);
        h[start_t] += 3;
        if (ok) return true;
    }
    // Try sequence starting at start_t.
    if (start_t < 27 && (start_t % 9) <= 6 && h[start_t + 1] > 0 && h[start_t + 2] > 0) {
        --h[start_t];
        --h[start_t + 1];
        --h[start_t + 2];
        sets[set_idx] = CompleteSet{true, true, start_t};
        const bool ok = search_closed_sets_yaku(
            h, start_t, sets, set_idx + 1, pair_t, win_type, is_tsumo, concealed, seat_wind, round_wind);
        ++h[start_t];
        ++h[start_t + 1];
        ++h[start_t + 2];
        if (ok) return true;
    }
    return false;
}

MIAI_HD inline void compute_kuikae_forbidden(const MeldRecord& last, int32_t& forbid0, int32_t& forbid1) {
    forbid0 = -1;
    forbid1 = -1;
    if (!last.active) return;
    if (last.is_pon) {
        forbid0 = last.target_type;
    } else if (last.is_chi) {
        forbid0 = last.target_type;
        const int32_t rank = last.target_type % 9;
        if (last.target_type == last.chi_low_type && rank < 6) {
            forbid1 = last.target_type + 3;
        } else if (last.target_type == last.chi_low_type + 2 && rank > 2) {
            forbid1 = last.target_type - 3;
        }
    }
}


MIAI_HD inline bool has_valid_yaku(
    const RiichiTableState& st,
    int32_t viewer,
    int32_t win_type,
    bool is_tsumo
) {
    const SeatState& vs = st.seats[viewer];
    int32_t h14[34] = {};
    vs.fill_hand34(h14);
    if (!is_tsumo) {
        if (win_type < 0 || win_type >= 34) return false;
        ++h14[win_type];
    }

    // Closed-kan chankan is legal ONLY for Kokushi Musou.
    bool closed_kan_claim = false;
    if (!is_tsumo && st.phase == PHASE_CLAIM_AFTER_KAN && st.claim_from >= 0 && st.claim_from < st.players) {
        const SeatState& kanner = st.seats[st.claim_from];
        for (int32_t m = 0; m < kanner.meld_count; ++m) {
            if (kanner.melds[m].active && kanner.melds[m].is_closed_kan && kanner.melds[m].target_type == win_type) {
                closed_kan_claim = true;
                break;
            }
        }
    }

    // Kokushi Musou (13 orphans): valid on any win including closed-kan chankan.
    if (vs.meld_count == 0) {
        const int32_t ORPHANS[13] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
        int32_t orphan_sum = 0;
        bool all_present = true;
        for (int32_t ot : ORPHANS) {
            if (h14[ot] == 0) { all_present = false; break; }
            orphan_sum += h14[ot];
        }
        if (all_present && orphan_sum == 14) return true;
    }
    if (closed_kan_claim) return false;

    // Situational yaku.
    if (vs.riichi || vs.riichi_declared) return true;
    if (is_tsumo && vs.concealed) return true;  // Menzen Tsumo
    if (is_tsumo && st.turn_kind == TURN_RINSHAN) return true;  // Rinshan Kaihou
    if (is_tsumo && st.is_haitei && st.turn_kind != TURN_RINSHAN) return true;  // Haitei
    if (!is_tsumo && st.live_wall == 0 && st.phase == PHASE_CLAIM_DISCARD) return true;  // Houtei
    if (!is_tsumo && st.phase == PHASE_CLAIM_AFTER_KAN) return true;  // Chankan (not Sanma Kita)

    // Chiitoitsu (7 distinct pairs, closed hand).
    if (vs.meld_count == 0) {
        int32_t pairs = 0;
        for (int32_t t = 0; t < 34; ++t) {
            if (h14[t] == 2) ++pairs;
        }
        if (pairs == 7) return true;
    }

    // Whole-hand yaku across closed tiles + declared melds: Tanyao, Honitsu/Chinitsu,
    // Honroutou/Chinroutou/Tsuuiisou, Ryuuiisou, Sankantsu/Suukantsu, Yakuhai melds.
    if (vs.kan_count() >= 3) return true;
    bool all_simples = true;
    bool all_th = true;
    bool all_green = true;
    bool has_suit[3] = {false, false, false};
    auto visit_tile = [&](int32_t t) {
        if (t < 27) {
            has_suit[t / 9] = true;
            const int32_t r = t % 9;
            if (r == 0 || r == 8) all_simples = false;
            else all_th = false;
        } else {
            all_simples = false;
        }
        if (!is_green_tile(t)) all_green = false;
    };
    for (int32_t t = 0; t < 34; ++t) {
        if (h14[t] > 0) visit_tile(t);
    }
    CompleteSet base_sets[4];
    int32_t open_idx = 0;
    for (int32_t m = 0; m < vs.meld_count; ++m) {
        const MeldRecord& mr = vs.melds[m];
        if (!mr.active) continue;
        if (mr.is_chi) {
            for (int32_t off = 0; off < 3; ++off) visit_tile(mr.chi_low_type + off);
            base_sets[open_idx++] = CompleteSet{true, false, mr.chi_low_type};
        } else {
            visit_tile(mr.target_type);
            if (is_yakuhai_tile(mr.target_type, vs.seat_wind, st.round_wind)) return true;
            base_sets[open_idx++] = CompleteSet{false, mr.is_closed_kan, mr.target_type};
        }
    }
    const int32_t suit_cnt = (has_suit[0] ? 1 : 0) + (has_suit[1] ? 1 : 0) + (has_suit[2] ? 1 : 0);
    if (all_simples || all_th || all_green || suit_cnt <= 1) return true;

    // Exact standard 4-set + 1-pair decomposition yaku search.
    for (int32_t pair_t = 0; pair_t < 34; ++pair_t) {
        if (h14[pair_t] < 2) continue;
        h14[pair_t] -= 2;
        CompleteSet sets[4];
        for (int32_t i = 0; i < open_idx; ++i) sets[i] = base_sets[i];
        const bool ok = search_closed_sets_yaku(
            h14, 0, sets, open_idx, pair_t, win_type, is_tsumo, vs.concealed, vs.seat_wind, st.round_wind);
        h14[pair_t] += 2;
        if (ok) return true;
    }
    return false;
}

MIAI_HD inline int32_t row_to_tile_type(int32_t row, bool is_3p) {
    if (!is_3p) return row;
    return row == 0 ? 0 : (row + 7);
}

MIAI_HD inline int32_t tile_type_to_row(int32_t type, bool is_3p) {
    if (type < 0 || type >= 34) return -1;
    if (!is_3p) return type;
    if (type == 0) return 0;
    if (type >= 8) return type - 7;
    return -1;
}

MIAI_HD inline int32_t indicator_to_dora_type(int32_t ind_type, bool is_3p) {
    if (ind_type < 0 || ind_type >= 34) return -1;
    if (ind_type < 27) {
        if (is_3p && ind_type == 0) return 8;   // 1m -> 9m in 3P Sanma
        if (is_3p && ind_type == 8) return 0;   // 9m -> 1m in 3P Sanma
        const int32_t suit = ind_type / 9;
        const int32_t rank = ind_type % 9;
        return suit * 9 + ((rank + 1) % 9);
    }
    if (ind_type < 31) return 27 + ((ind_type - 27 + 1) % 4);
    return 31 + ((ind_type - 31 + 1) % 3);
}



MIAI_HD inline void compute_reversal_classes(const RiichiTableState& st, int32_t out[4][3][3]) {
    const int32_t P = st.players;
    for (int32_t w = 0; w < P; ++w) {
        const bool w_dealer = (w == st.dealer);
        for (int32_t rel = 1; rel < P; ++rel) {
            const int32_t tgt = (w + rel) % P;
            const bool t_dealer = (tgt == st.dealer);
            const bool tie_win = st.seats[w].init_wind < st.seats[tgt].init_wind;
            const int32_t gap = st.seats[w].score - st.seats[tgt].score;
            const bool ahead = (gap > 0) || (gap == 0 && tie_win);
            if (ahead) {
                out[w][rel - 1][0] = 0;
                out[w][rel - 1][1] = 0;
                out[w][rel - 1][2] = 0;
                continue;
            }
            int32_t best[3] = {ABSENT, ABSENT, ABSENT};
            for (int32_t idx = 0; idx < 15; ++idx) {
                const int32_t base = BASE_POINTS[idx];
                const int32_t single = (base + 99) / 100;
                const int32_t dbl = (2 * base + 99) / 100;
                const int32_t ron = (base * (w_dealer ? 6 : 4) + 99) / 100 + (P - 1) * st.honba;
                const int32_t w_tsumo = (w_dealer ? (P - 1) * dbl : (dbl + (P - 2) * single)) + (P - 1) * st.honba;
                const int32_t t_tsumo = ((w_dealer || t_dealer) ? dbl : single) + st.honba;
                const int32_t gains[3] = {
                    2 * ron + 10 * st.kyotaku,
                    ron + 10 * st.kyotaku,
                    w_tsumo + t_tsumo + 10 * st.kyotaku,
                };
                for (int32_t r = 0; r < 3; ++r) {
                    if (best[r] != ABSENT) continue;
                    const int32_t fg = gap + gains[r];
                    if (fg > 0 || (fg == 0 && tie_win)) best[r] = 1 + idx;
                }
            }
            for (int32_t r = 0; r < 3; ++r) out[w][rel - 1][r] = best[r];
        }
    }
}

MIAI_HD MIAI_NOINLINE void project_actor_observation(
    const RiichiTableState& st,
    int32_t viewer,
    const PrivateDistanceResult& dist,
    int16_t* out_cells
) {
    const bool is_3p = st.is_3p();
    const int32_t P = st.players;
    const int32_t K = st.keys();
    const int32_t T_keys = st.tile_keys();
    const int32_t S = st.slots();
    const int32_t num_yaku = is_3p ? 15 : 16;

    // Initialize every cell to ABSENT_ID (-1).
    for (int32_t i = 0; i < K * S; ++i) out_cells[i] = static_cast<int16_t>(ABSENT);

    // Precompute slot offsets for tile, seat, and register rows.
    const int32_t* tile_sizes = is_3p ? TILE_SIZES_3P : TILE_SIZES_4P;
    const int32_t* seat_sizes = is_3p ? SEAT_SIZES_3P : SEAT_SIZES_4P;
    const int32_t* reg_sizes = is_3p ? REG_SIZES_3P : REG_SIZES_4P;
    const int32_t seat_slots = is_3p ? 47 : 52;
    const int32_t reg_slots = 15;

    MiaiArr<int32_t, 72> tile_off{};
    MiaiArr<int32_t, 52> seat_off{};
    MiaiArr<int32_t, 15> reg_off{};
    int32_t acc = 0;
    for (int32_t i = 0; i < S; ++i) { tile_off[i] = acc; acc += tile_sizes[i]; }
    for (int32_t i = 0; i < seat_slots; ++i) { seat_off[i] = acc; acc += seat_sizes[i]; }
    for (int32_t i = 0; i < reg_slots; ++i) { reg_off[i] = acc; acc += reg_sizes[i]; }

    // Precompute public river & meld tables per absolute seat and tile type 0..33.
    int32_t tedashi[4][34] = {};
    int32_t tsumogiri[4][34] = {};
    int32_t called_away[4][34] = {};
    int32_t riichi_discard[4][34] = {};
    bool discard_types[4][34] = {};
    int32_t meld_cls[4][4][34] = {};
    int32_t meld_hand[4][4][34] = {};

    for (int32_t s = 0; s < P; ++s) {
        const SeatState& seat = st.seats[s];
        for (int32_t i = 0; i < seat.river_count; ++i) {
            const RiverEntry& re = seat.river[i];
            const int32_t tt = tile37_to_type(re.tile37);
            if (tt < 0) continue;
            const bool red = tile37_is_red(re.tile37);
            const int32_t cls_add = 1 + (red ? 4 : 0);
            discard_types[s][tt] = true;
            if (re.tsumogiri) tsumogiri[s][tt] += cls_add;
            else tedashi[s][tt] += cls_add;
            if (re.called_away) called_away[s][tt] += cls_add;
            if (re.riichi_decl) riichi_discard[s][tt] |= (red ? 2 : 1);
        }
        for (int32_t m = 0; m < seat.meld_count; ++m) {
            const MeldRecord& mr = seat.melds[m];
            if (!mr.active) continue;
            const bool use_red = st.use_red_fives;
            if (mr.is_chi) {
                for (int32_t off = 0; off < 3; ++off) {
                    const int32_t t = mr.chi_low_type + off;
                    const bool is_red = mr.contains_red && is_five_type(t);
                    meld_cls[s][m][t] = 1 + (is_red ? 5 : 0);
                    const bool claimed = (t == mr.target_type);
                    const int32_t c_val = claimed ? (1 + ((mr.target_is_red && is_five_type(t)) ? 4 : 0)) : 0;
                    meld_hand[s][m][t] = 1 + (is_red ? 4 : 0) - c_val;
                }
            } else if (mr.is_pon) {
                const int32_t t = mr.target_type;
                const bool is_red = mr.contains_red && is_five_type(t) && use_red;
                meld_cls[s][m][t] = 3 + (is_red ? 5 : 0);
                const int32_t c_val = 1 + ((mr.target_is_red && is_five_type(t)) ? 4 : 0);
                meld_hand[s][m][t] = 3 + (is_red ? 4 : 0) - c_val;
            } else if (mr.is_kan) {
                const int32_t t = mr.target_type;
                const bool is_red = is_five_type(t) && use_red && (!is_3p || t != 4);
                meld_cls[s][m][t] = (mr.is_closed_kan ? 5 : 4) + (is_red ? 5 : 0);
                if (mr.is_closed_kan) {
                    meld_hand[s][m][t] = 4 + (is_red ? 4 : 0);
                } else if (mr.is_added_kan) {
                    const bool hr = mr.hand_red && is_five_type(t) && use_red;
                    meld_hand[s][m][t] = 3 + (hr ? 4 : 0);
                } else {
                    const int32_t c_val = 1 + ((mr.target_is_red && is_five_type(t)) ? 4 : 0);
                    meld_hand[s][m][t] = 4 + (is_red ? 4 : 0) - c_val;
                }
            }
        }
    }

    // Dora indicator counts and multipliers.
    int32_t ind_counts[34] = {};
    int32_t dora_mult[34] = {};
    for (int32_t d = 0; d < st.dora_count; ++d) {
        if (st.hide_pending_kan_dora && d == st.dora_count - 1) continue;
        const int32_t ind37 = st.dora_indicators[d];
        const int32_t tt = tile37_to_type(ind37);
        if (tt < 0) continue;
        ind_counts[tt] += 1 + (tile37_is_red(ind37) ? 4 : 0);
        const int32_t dt = indicator_to_dora_type(tt, is_3p);
        if (dt >= 0) ++dora_mult[dt];
    }

    // Public not_public counts and revealed hands.
    int32_t not_public[34] = {};
    int32_t shown_cls[4][34] = {};
    int32_t total_kita = 0;
    for (int32_t s = 0; s < P; ++s) total_kita += st.seats[s].kita_count;

    for (int32_t t = 0; t < 34; ++t) {
        const bool has_red = st.use_red_fives && is_five_type(t) && !(is_3p && t == 4);
        int32_t played = 0;
        for (int32_t s = 0; s < P; ++s) {
            played += tedashi[s][t] + tsumogiri[s][t];
            for (int32_t m = 0; m < 4; ++m) played += meld_hand[s][m][t];
            if (st.seats[s].shown) shown_cls[s][t] = hand_class_for_type(st.seats[s], t);
        }
        int32_t np_val = (4 + (has_red ? 4 : 0)) - played - ind_counts[t];
        if (is_3p && t == 30) np_val -= total_kita;  // extracted Norths subtracted once
        not_public[t] = miai_max(0, np_val);
    }

    // Viewer private hand classes, furiten per tile, and unseen counts.
    int32_t viewer_hand_cls[34] = {};
    int32_t viewer_hand34[34] = {};
    st.seats[viewer].fill_hand34(viewer_hand34);
    const int32_t v_kind = (st.seats[viewer].hand_size() % 3 == 2) ? 1 : 0;
    uint64_t viewer_seen_bits = 0;
    for (int32_t t = 0; t < 34; ++t) {
        viewer_hand_cls[t] = hand_class_for_type(st.seats[viewer], t);
        if (discard_types[viewer][t]) viewer_seen_bits |= (uint64_t(1) << t);
    }
    const bool pre_draw_furiten = ((dist.waits_current & viewer_seen_bits) != 0);
    int32_t viewer_furiten[34] = {};
    for (int32_t t = 0; t < 34; ++t) {
        if (dist.tile_struct[t][0] < 0) {
            viewer_furiten[t] = ABSENT;
        } else {
            const bool df = ((dist.waits_after_discard[t] & (viewer_seen_bits | (uint64_t(1) << t))) != 0);
            const bool fur = (v_kind == 0 ? pre_draw_furiten : df) || st.seats[viewer].furiten_by_pass;
            viewer_furiten[t] = v_kind * 2 + (fur ? 1 : 0);
        }
    }

    // Relative seat order: rel=0 is viewer, rel=1..P-1 are next seats.
    auto rel_seat = [&](int32_t rel) { return (viewer + rel) % P; };
    auto write_slot = [&](int32_t key_row, int32_t slot, int32_t cat, const int32_t* offs) {
        if (cat >= 0) out_cells[key_row * S + slot] = static_cast<int16_t>(cat + offs[slot]);
    };

    int32_t viewer_unseen_cls[34] = {};
    int32_t viewer_unseen_copies[34] = {};
    int32_t viewer_orphan_types = 0;
    for (int32_t t = 0; t < 34; ++t) {
        int32_t others_shown = 0;
        for (int32_t s = 0; s < P; ++s) {
            if (s != viewer) others_shown += shown_cls[s][t];
        }
        const int32_t ucls = not_public[t] - viewer_hand_cls[t] - others_shown;
        viewer_unseen_cls[t] = miai_max(0, ucls);
        viewer_unseen_copies[t] = miai_max(0, (ucls % 5) + (ucls / 5));
        if (is_terminal_or_honor(t) && viewer_hand34[t] > 0) ++viewer_orphan_types;
    }
    const bool viewer_nag_alive = st.seats[viewer].nagashi_possible;
    const int32_t claim_tt = tile37_to_type(st.claim_tile);
    const bool claim_nag_active = (st.phase == PHASE_CLAIM_DISCARD && st.claim_tile >= 0 &&
                                   st.focus >= 0 && st.focus < P && st.seats[st.focus].nagashi_possible);

    // 1. Tile rows [0 .. T_keys - 1] (compact layout: only viewer's own private slots).
    const bool turn_phase = (st.phase == PHASE_TURN);
    const bool viewer_is_focus = (st.focus == viewer);
    for (int32_t row = 0; row < T_keys; ++row) {
        const int32_t t = row_to_tile_type(row, is_3p);
        int32_t col = 0;
        // copies in viewer hand (1)
        write_slot(row, col++, viewer_hand_cls[t], tile_off.data());
        // viewer passed on this tile (1)
        write_slot(row, col++, st.seats[viewer].passed[t] ? 1 : 0, tile_off.data());
        // viewer structure families (16 in 4P; 15 in 3P skipping idx 10 = sanshoku_doujun)
        for (int32_t f = 0; f < NUM_DISTANCE_FAMILIES; ++f) {
            if (is_3p && f == 10) continue;
            write_slot(row, col++, dist.tile_struct[t][f], tile_off.data());
        }
        // viewer resulting furiten (1)
        write_slot(row, col++, viewer_furiten[t], tile_off.data());
        // viewer action-bound nagashi_after (1) and wait_copies (1)
        const bool disc_ok = (v_kind == 1 && viewer_hand34[t] > 0);
        const int32_t nag_after = disc_ok ? (viewer_nag_alive ? (is_terminal_or_honor(t) ? 2 : 1) : 0) : ABSENT;
        write_slot(row, col++, nag_after, tile_off.data());
        int32_t wc = ABSENT;
        if (disc_ok) {
            int32_t live_sum = 0;
            const uint64_t wm = dist.waits_after_discard[t];
            for (int32_t w = 0; w < 34; ++w) {
                if ((wm >> w) & 1ull) live_sum += viewer_unseen_copies[w];
            }
            wc = miai_min(live_sum, 8);
        }
        write_slot(row, col++, wc, tile_off.data());
        // melds (P * 4 slots)
        for (int32_t rel = 0; rel < P; ++rel) {
            const int32_t s = rel_seat(rel);
            for (int32_t m = 0; m < 4; ++m) write_slot(row, col++, meld_cls[s][m][t], tile_off.data());
        }
        // tedashi (P)
        for (int32_t rel = 0; rel < P; ++rel) write_slot(row, col++, tedashi[rel_seat(rel)][t], tile_off.data());
        // tsumogiri (P)
        for (int32_t rel = 0; rel < P; ++rel) write_slot(row, col++, tsumogiri[rel_seat(rel)][t], tile_off.data());
        // after_riichi (P)
        for (int32_t rel = 0; rel < P; ++rel) write_slot(row, col++, st.seats[rel_seat(rel)].after_riichi[t] ? 1 : 0, tile_off.data());
        // since_discard (P)
        for (int32_t rel = 0; rel < P; ++rel) write_slot(row, col++, st.seats[rel_seat(rel)].since_discard[t] ? 1 : 0, tile_off.data());
        // revealed at hand end (P)
        for (int32_t rel = 0; rel < P; ++rel) {
            const int32_t s = rel_seat(rel);
            int32_t rev = shown_cls[s][t];
            if (st.ended == END_RON && st.seats[s].shown) rev += tile_flag_class(st.won_tile, t, 5);
            write_slot(row, col++, rev, tile_off.data());
        }
        // just drawn (1: visible only when viewer == focus and phase == TURN)
        write_slot(row, col++, (turn_phase && viewer_is_focus) ? tile_flag_class(st.last_draw, t, 2) : 0, tile_off.data());
        // claimable now (1)
        write_slot(row, col++, tile_flag_class(st.claim_tile, t, 2), tile_off.data());
        // unseen by viewer (1)
        write_slot(row, col++, viewer_unseen_cls[t], tile_off.data());
        // not_public (1)
        write_slot(row, col++, not_public[t], tile_off.data());
        // dora multiplier (1)
        write_slot(row, col++, miai_min(dora_mult[t], 4), tile_off.data());
        // tile won on at hand end (1)
        write_slot(row, col++, tile_flag_class(st.won_tile, t, 2), tile_off.data());
        // claim breaks discarder's live nagashi mangan (1)
        write_slot(row, col++, (claim_nag_active && t == claim_tt) ? 1 : 0, tile_off.data());
        // riichi declaration discard (P)
        for (int32_t rel = 0; rel < P; ++rel) write_slot(row, col++, riichi_discard[rel_seat(rel)][t], tile_off.data());
        // called-away copies (P)
        for (int32_t rel = 0; rel < P; ++rel) write_slot(row, col++, called_away[rel_seat(rel)][t], tile_off.data());
    }

    // Precompute places and reversal classes.
    int32_t places[4] = {};
    for (int32_t s = 0; s < P; ++s) {
        int32_t p = 0;
        for (int32_t o = 0; o < P; ++o) {
            if (st.seats[o].score > st.seats[s].score ||
                (st.seats[o].score == st.seats[s].score && st.seats[o].init_wind < st.seats[s].init_wind)) {
                ++p;
            }
        }
        places[s] = p;
    }
    int32_t rev_cls[4][3][3] = {};
    compute_reversal_classes(st, rev_cls);

    const SeatState& vs = st.seats[viewer];
    const bool perm_fur = vs.furiten_by_pass && (vs.riichi || vs.riichi_declared);
    const int32_t fur_kind = perm_fur ? 3 : vs.furiten_by_pass ? 2 : vs.furiten_by_discard ? 1 : 0;

    // 2. Seat tokens [T_keys .. T_keys + P - 1].
    const bool win_end = (st.ended == END_RON || st.ended == END_TSUMO);
    for (int32_t rel = 0; rel < P; ++rel) {
        const int32_t s = rel_seat(rel);
        const SeatState& seat = st.seats[s];
        const int32_t key_row = T_keys + rel;
        int32_t col = 0;

        write_slot(key_row, col++, seat.init_wind, seat_off.data());
        write_slot(key_row, col++, seat.seat_wind, seat_off.data());
        write_slot(key_row, col++, (s == st.dealer) ? 1 : 0, seat_off.data());
        // Unsigned 3-digit decimal score: (16, 10, 10).
        const int32_t clamped_score = miai_max(seat.score, 0);
        write_slot(key_row, col++, miai_min(clamped_score / 100, 15), seat_off.data());
        write_slot(key_row, col++, (clamped_score / 10) % 10, seat_off.data());
        write_slot(key_row, col++, clamped_score % 10, seat_off.data());
        write_slot(key_row, col++, places[s], seat_off.data());
        const int32_t r_state = (seat.riichi || seat.riichi_declared) ? (1 + (seat.double_riichi ? 1 : 0)) : 0;
        write_slot(key_row, col++, r_state, seat_off.data());
        const bool r_eligible = (seat.score >= 10) && seat.concealed && !seat.riichi &&
                                !seat.riichi_declared && (st.live_wall >= P);
        write_slot(key_row, col++, r_eligible ? 1 : 0, seat_off.data());
        write_slot(key_row, col++, seat.ippatsu ? 1 : 0, seat_off.data());
        write_slot(key_row, col++, seat.concealed ? 1 : 0, seat_off.data());
        write_slot(key_row, col++, seat.meld_count, seat_off.data());
        write_slot(key_row, col++, seat.kan_count(), seat_off.data());
        write_slot(key_row, col++, miai_min(seat.river_count / 3, 8), seat_off.data());
        const bool skind = (turn_phase && s == st.focus) ||
                           ((st.ended == END_TSUMO || st.ended == END_KYUUSHU) && seat.shown);
        write_slot(key_row, col++, skind ? 1 : 0, seat_off.data());

        // Meld cues: suit, simples, [pungs in 4P], yakuhai, dora, nagashi.
        int32_t m_counts[34] = {};
        int32_t m_red = 0;
        for (int32_t m = 0; m < seat.meld_count; ++m) {
            for (int32_t t = 0; t < 34; ++t) {
                const int32_t mc = meld_cls[s][m][t];
                if (mc <= 0) continue;
                const int32_t red = mc >= 6 ? 1 : 0;
                const int32_t base = mc - 5 * red;
                m_counts[t] += (base == 5 ? 4 : base);
                m_red += red;
            }
        }
        bool has_suit[3] = {false, false, false};
        bool has_honors = false;
        bool all_simples = true;
        int32_t m_dora = m_red;
        for (int32_t t = 0; t < 34; ++t) {
            if (m_counts[t] == 0) continue;
            if (t < 27) {
                has_suit[t / 9] = true;
                if (t % 9 == 0 || t % 9 == 8) all_simples = false;
            } else {
                has_honors = true;
                all_simples = false;
            }
            m_dora += m_counts[t] * dora_mult[t];
        }
        const int32_t suit_sum = (has_suit[0] ? 1 : 0) + (has_suit[1] ? 1 : 0) + (has_suit[2] ? 1 : 0);
        int32_t suit_kind = 1;
        if (seat.meld_count == 0) suit_kind = 0;
        else if (suit_sum == 0) suit_kind = 8;
        else if (suit_sum == 1) {
            const int32_t which = has_suit[0] ? 0 : has_suit[1] ? 1 : 2;
            suit_kind = 2 + 2 * which + (has_honors ? 1 : 0);
        }
        bool all_pungs = true;
        int32_t m_yakuhai = 0;
        for (int32_t m = 0; m < seat.meld_count; ++m) {
            const MeldRecord& mr = seat.melds[m];
            if (!mr.active) continue;
            if (mr.is_chi) {
                all_pungs = false;
            } else {
                const int32_t tt = mr.target_type;
                if (tt >= 31) ++m_yakuhai;
                if (tt == 27 + seat.seat_wind) ++m_yakuhai;
                if (tt == 27 + st.round_wind) ++m_yakuhai;
            }
        }
        write_slot(key_row, col++, suit_kind, seat_off.data());
        write_slot(key_row, col++, all_simples ? 1 : 0, seat_off.data());
        if (!is_3p) write_slot(key_row, col++, all_pungs ? 1 : 0, seat_off.data());
        write_slot(key_row, col++, miai_min(m_yakuhai, 5), seat_off.data());
        write_slot(key_row, col++, miai_min(m_dora, 23), seat_off.data());
        write_slot(key_row, col++, seat.nagashi_possible ? 1 : 0, seat_off.data());

        // Reversal classes: (P - 1) * 3.
        for (int32_t o = 0; o < P - 1; ++o) {
            for (int32_t r = 0; r < 3; ++r) write_slot(key_row, col++, rev_cls[s][o][r], seat_off.data());
        }
        // Reveal kind (public) & Kita count (3P only, public).
        write_slot(key_row, col++, seat.shown ? (win_end ? 1 : 2) : 0, seat_off.data());
        if (is_3p) write_slot(key_row, col++, miai_min(seat.kita_count, 4), seat_off.data());
        // Private yaku table (16 in 4P; 15 in 3P skipping idx 10 = sanshoku_doujun), furiten_kind, reward[P].
        if (rel == 0) {
            for (int32_t f = 0; f < NUM_DISTANCE_FAMILIES; ++f) {
                if (is_3p && f == 10) continue;
                write_slot(key_row, col++, dist.seat_yaku[f], seat_off.data());
            }
            write_slot(key_row, col++, fur_kind, seat_off.data());
            for (int32_t r = 0; r < P; ++r) {
                const int32_t w = seat.reward[r];
                write_slot(key_row, col++, w > 0 ? (w - 1) : ABSENT, seat_off.data());
            }
        } else {
            col += num_yaku + 1 + P;
        }
    }

    // 3. Register token [K - 1].
    const int32_t reg_row = K - 1;
    int32_t total_kans = 0;
    int32_t max_score = st.seats[0].score;
    for (int32_t s = 0; s < P; ++s) {
        total_kans += st.seats[s].kan_count();
        if (st.seats[s].score > max_score) max_score = st.seats[s].score;
    }
    const int32_t max_wall_bucket = is_3p ? 18 : 17;
    const int32_t rel_focus = (st.focus - viewer + P) % P;
    const bool west_possible = (st.total_round_index() >= st.round_limit()) && (max_score < st.target_score());
    const int32_t reg_vals[15] = {
        miai_min(st.round_wind, 3),
        st.round_num % P,
        miai_min(st.honba, 15),
        miai_min(st.kyotaku, 15),
        miai_clamp(st.live_wall / P, 0, max_wall_bucket),
        miai_max(0, st.live_wall) % P,
        st.phase,
        rel_focus,
        st.turn_kind,
        st.is_haitei ? 1 : 0,
        miai_min(total_kans, 4),
        west_possible ? 1 : 0,
        st.east_only ? 1 : 0,
        st.ended,
        viewer_orphan_types,
    };
    for (int32_t i = 0; i < 15; ++i) write_slot(reg_row, i, reg_vals[i], reg_off.data());
}

MIAI_HD MIAI_NOINLINE void compute_legal_mask(
    const RiichiTableState& st,
    int32_t viewer,
    const PrivateDistanceResult& dist,
    uint8_t* out_mask
) {
    const bool is_3p = st.is_3p();
    const int32_t P = st.players;
    const int32_t F = st.tile_families();
    const int32_t A = st.actions();
    const int32_t PASS_ID = st.tile_keys() * F + 0;
    const int32_t KYUUSHU_ID = st.tile_keys() * F + 1;
    const int32_t NOOP_ID = st.tile_keys() * F + 3;

    miai_memset(out_mask, 0, static_cast<size_t>(A));
    if (st.phase == PHASE_HAND_END || st.viewer_hand_incomplete) {
        out_mask[NOOP_ID] = 1;
        return;
    }

    const SeatState& vs = st.seats[viewer];
    int32_t h34[34] = {};
    vs.fill_hand34(h34);

    if (st.phase == PHASE_TURN) {
        if (st.focus != viewer) {
            out_mask[NOOP_ID] = 1;
            return;
        }
        const int32_t drawn37 = st.last_draw;
        const int32_t drawn_type = tile37_to_type(drawn37);
        const int32_t drawn_row = tile_type_to_row(drawn_type, is_3p);
        const bool drawn_red = tile37_is_red(drawn37);
        const bool after_call = (st.turn_kind == TURN_CALL);

        // Tsumo check: current 3k+2 hand is complete AND has a valid yaku.
        if (!after_call && drawn_type >= 0 && drawn_row >= 0 &&
            ((dist.waits_after_discard[drawn_type] >> drawn_type) & 1ull) &&
            has_valid_yaku(st, viewer, drawn_type, true)) {
            out_mask[drawn_row * F + 9] = 1;  // TSUMO
        }

        // Riichi eligibility for atomic riichi discards.
        const bool riichi_ok = !after_call && !vs.riichi && !vs.riichi_declared &&
                               vs.concealed && vs.score >= 10 && st.live_wall >= P;

        // Kuikae prohibition after chi or pon.
        int32_t forbid0 = -1, forbid1 = -1;
        if (after_call && vs.meld_count > 0) {
            compute_kuikae_forbidden(vs.melds[vs.meld_count - 1], forbid0, forbid1);
        }

        // A recorded call owes a hand discard even if the call itself was
        // outside the legal set. Riichi locks the discard on draw turns.
        if (vs.riichi && !after_call) {
            if (drawn_row >= 0) {
                out_mask[drawn_row * F + (drawn_red ? 3 : 2)] = 1;  // TSUMOGIRI / TSUMOGIRI_RED
            }
        } else {
            for (int32_t row = 0; row < st.tile_keys(); ++row) {
                const int32_t t = row_to_tile_type(row, is_3p);
                if (after_call && (t == forbid0 || t == forbid1)) continue;
                const int32_t ord = vs.hand37[t];
                const int32_t rid = tile_type_red_id(t);
                const int32_t red = (rid >= 0) ? vs.hand37[rid] : 0;
                const bool is_drawn_ord = (!after_call && drawn_type == t && !drawn_red);
                const bool is_drawn_red = (!after_call && drawn_type == t && drawn_red);
                const bool tenpai = (dist.waits_after_discard[t] != 0);

                // Tedashi ordinary: held ordinary copies > (1 if drawn ordinary else 0), OR after_call.
                if (ord > (is_drawn_ord ? 1 : 0)) {
                    out_mask[row * F + 0] = 1;
                    if (riichi_ok && tenpai) out_mask[row * F + 4] = 1;
                }
                if (red > (is_drawn_red ? 1 : 0)) {
                    out_mask[row * F + 1] = 1;
                    if (riichi_ok && tenpai) out_mask[row * F + 5] = 1;
                }
                if (is_drawn_ord && ord > 0) {
                    out_mask[row * F + 2] = 1;
                    if (riichi_ok && tenpai) out_mask[row * F + 6] = 1;
                }
                if (is_drawn_red && red > 0) {
                    out_mask[row * F + 3] = 1;
                    if (riichi_ok && tenpai) out_mask[row * F + 7] = 1;
                }
            }
        }

        // Closed / added kan (live_wall > 0 and total kans < 4).
        int32_t total_kans = 0;
        for (int32_t s = 0; s < P; ++s) total_kans += st.seats[s].kan_count();
        if (!after_call && st.live_wall > 0 && total_kans < 4) {
            for (int32_t row = 0; row < st.tile_keys(); ++row) {
                const int32_t t = row_to_tile_type(row, is_3p);
                if (h34[t] == 4) {
                    if (!vs.riichi) {
                        out_mask[row * F + 8] = 1;
                    } else if (t == drawn_type) {
                        // Riichi closed kan is legal only if removing all 4 copies preserves the exact pre-draw wait mask.
                        int32_t h_before[34], h_after[34];
                        miai_memcpy(h_before, h34, sizeof(h_before));
                        --h_before[t];
                        miai_memcpy(h_after, h34, sizeof(h_after));
                        h_after[t] = 0;
                        const uint64_t waits_before = compute_wait_mask(h_before, is_3p);
                        const uint64_t waits_after = compute_wait_mask(h_after, is_3p);
                        if (waits_before != 0 && waits_before == waits_after) {
                            out_mask[row * F + 8] = 1;
                        }
                    }
                }
                if (!vs.riichi && h34[t] >= 1) {
                    for (int32_t m = 0; m < vs.meld_count; ++m) {
                        if (vs.melds[m].active && vs.melds[m].is_pon && vs.melds[m].target_type == t) {
                            out_mask[row * F + 8] = 1;
                        }
                    }
                }
            }
        }

        // 3P Sanma Kita (North extraction).
        if (is_3p && !after_call && st.live_wall > 0 && h34[30] > 0) {
            if (!vs.riichi || drawn_type == 30) {
                const int32_t north_row = tile_type_to_row(30, true);
                out_mask[north_row * F + 14] = 1;  // KITA
            }
        }

        // Kyuushu kyuuhai (first uninterrupted turn, >= 9 distinct terminals/honors).
        if (st.first_turn_uninterrupted && !after_call) {
            int32_t orphans = 0;
            for (int32_t t = 0; t < 34; ++t) {
                if ((t >= 27 || t % 9 == 0 || t % 9 == 8) && h34[t] > 0) ++orphans;
            }
            if (orphans >= 9) out_mask[KYUUSHU_ID] = 1;
        }
        return;
    }

    // Claim phases (PHASE_CLAIM_DISCARD / PHASE_CLAIM_AFTER_KAN / PHASE_CLAIM_AFTER_KITA).
    if (st.claim_from == viewer || st.claim_tile < 0) {
        out_mask[NOOP_ID] = 1;
        return;
    }
    const int32_t ct = tile37_to_type(st.claim_tile);
    const int32_t crow = tile_type_to_row(ct, is_3p);
    if (crow < 0) {
        out_mask[NOOP_ID] = 1;
        return;
    }

    bool any_claim = false;
    // Ron check (waiting on claim_tile, not furiten BEFORE this discard, and hand has a valid yaku).
    const bool furiten = st.claim_viewer_was_furiten;
    if (!furiten && ((dist.waits_current >> ct) & 1ull) && has_valid_yaku(st, viewer, ct, false)) {
        out_mask[crow * F + 10] = 1;  // RON
        any_claim = true;
    }

    int32_t total_kans = 0;
    int32_t max_player_kans = 0;
    for (int32_t s = 0; s < P; ++s) {
        const int32_t kc = st.seats[s].kan_count();
        total_kans += kc;
        if (kc > max_player_kans) max_player_kans = kc;
    }
    const bool four_kan_abort_discard = (total_kans >= 4 && max_player_kans < 4);

    if (st.phase == PHASE_CLAIM_DISCARD && !vs.riichi && !vs.riichi_declared && st.live_wall > 0 && !four_kan_abort_discard) {
        const int32_t ord = vs.hand37[ct];
        const int32_t rid = tile_type_red_id(ct);
        const int32_t red = (rid >= 0) ? vs.hand37[rid] : 0;
        // Pon / Pon with own red five (must leave at least one non-kuikae tile to discard).
        bool has_non_ct_tile = false;
        for (int32_t t = 0; t < 34; ++t) {
            if (t != ct && h34[t] > 0) { has_non_ct_tile = true; break; }
        }
        if (has_non_ct_tile && ord >= 2) {
            out_mask[crow * F + 11] = 1;
            any_claim = true;
        }
        if (has_non_ct_tile && red >= 1 && ord >= 1) {
            out_mask[crow * F + 12] = 1;
            any_claim = true;
        }
        // Open kan.
        if (h34[ct] >= 3 && total_kans < 4) {
            out_mask[crow * F + 13] = 1;
            any_claim = true;
        }
        // Chi (4P only, from previous seat only, suited tiles only; must leave at least one non-kuikae discard).
        if (!is_3p && ((st.claim_from + 1) % P == viewer) && ct < 27) {
            const int32_t rank = ct % 9;
            const int32_t suit_base = (ct / 9) * 9;
            auto check_chi = [&](int32_t r1, int32_t r2, int32_t fam_plain, int32_t fam_red, int32_t swap_forbid) {
                if (r1 < 0 || r2 > 8) return;
                const int32_t t1 = suit_base + r1;
                const int32_t t2 = suit_base + r2;
                const int32_t o1 = vs.hand37[t1], o2 = vs.hand37[t2];
                const int32_t rid1 = tile_type_red_id(t1), rid2 = tile_type_red_id(t2);
                const int32_t red1 = (rid1 >= 0) ? vs.hand37[rid1] : 0;
                const int32_t red2 = (rid2 >= 0) ? vs.hand37[rid2] : 0;
                // Check at least one tile remains after consuming t1, t2 that is neither ct nor swap_forbid.
                bool has_legal_discard = false;
                for (int32_t t = 0; t < 34; ++t) {
                    if (t == ct || t == swap_forbid) continue;
                    const int32_t rem = h34[t] - (t == t1 ? 1 : 0) - (t == t2 ? 1 : 0);
                    if (rem > 0) { has_legal_discard = true; break; }
                }
                if (!has_legal_discard) return;
                if (o1 >= 1 && o2 >= 1) {
                    out_mask[crow * F + fam_plain] = 1;
                    any_claim = true;
                }
                if ((red1 >= 1 && o2 >= 1) || (o1 >= 1 && red2 >= 1)) {
                    out_mask[crow * F + fam_red] = 1;
                    any_claim = true;
                }
            };
            check_chi(rank + 1, rank + 2, 14, 17, rank < 6 ? (ct + 3) : -1);  // CHI_LOW
            check_chi(rank - 1, rank + 1, 15, 18, -1);                         // CHI_MIDDLE
            check_chi(rank - 2, rank - 1, 16, 19, rank > 2 ? (ct - 3) : -1);  // CHI_HIGH
        }
    }

    if (any_claim) {
        out_mask[PASS_ID] = 1;
    } else {
        out_mask[NOOP_ID] = 1;
    }
}

// =========================================================================
// Pure-integer Zero-JSON Stream Engine: ImmortalEnv TableState -> Miai Frames
// =========================================================================

MIAI_HD inline uint16_t pack_miai_meld(int32_t action, int32_t target, int32_t src_rel) {
    return static_cast<uint16_t>((action & 127) | ((target & 63) << 7) | ((src_rel & 3) << 13));
}

MIAI_HD inline void remove_tile_from_hand(SeatState& seat, int32_t t37) {
    if (t37 < 0 || t37 >= 37) return;
    if (seat.hand37[t37] > 0) --seat.hand37[t37];
}

MIAI_HD inline uint64_t filter_wait_mask_for_seat(
    uint64_t raw_waits, const int32_t hand34[34], const SeatState& seat
) {
    if (raw_waits == 0) return 0;
    if (seat.meld_count == 0) return raw_waits;
    int32_t owned[34];
    for (int t = 0; t < 34; ++t) owned[t] = 0;
    for (int32_t m = 0; m < seat.meld_count; ++m) {
        const MeldRecord& mr = seat.melds[m];
        if (!mr.active) continue;
        if (mr.is_chi) {
            for (int32_t off = 0; off < 3; ++off) ++owned[mr.chi_low_type + off];
        } else if (mr.target_type >= 0 && mr.target_type < 34) {
            owned[mr.target_type] += mr.is_kan ? 4 : 3;
        }
    }
    uint64_t filtered = 0;
    for (int32_t t = 0; t < 34; ++t) {
        if (((raw_waits >> t) & 1ull) && (hand34[t] + owned[t] < 4)) {
            filtered |= (uint64_t(1) << t);
        }
    }
    return filtered;
}

MIAI_HD inline uint64_t compute_seat_waits_current(const SeatState& seat) {
    int32_t h34[34];
    seat.fill_hand34(h34);
    return filter_wait_mask_for_seat(compute_wait_mask(h34, false), h34, seat);
}

MIAI_HD inline void update_discard_furiten(SeatState& seat, uint64_t waits_current) {
    if (waits_current == 0) {
        seat.furiten_by_discard = false;
        return;
    }
    uint64_t seen = 0;
    for (int32_t i = 0; i < seat.river_count; ++i) {
        const int32_t tt = tile37_to_type(seat.river[i].tile37);
        if (tt >= 0) seen |= (uint64_t(1) << tt);
    }
    seat.furiten_by_discard = ((waits_current & seen) != 0);
}

MIAI_HD inline int32_t viewer_best_claim_priority(
    const RiichiTableState& st, int32_t viewer, uint64_t waits_current
) {
    if (st.phase != PHASE_CLAIM_DISCARD && st.phase != PHASE_CLAIM_AFTER_KAN) return 0;
    if (st.claim_from == viewer || st.claim_tile < 0) return 0;
    const int32_t ct = tile37_to_type(st.claim_tile);
    if (ct < 0) return 0;
    const SeatState& vs = st.seats[viewer];
    if (!st.claim_viewer_was_furiten && ((waits_current >> ct) & 1ull) && has_valid_yaku(st, viewer, ct, false)) {
        return 3;
    }
    if (st.phase == PHASE_CLAIM_DISCARD && !vs.riichi && !vs.riichi_declared && st.live_wall > 0) {
        int32_t h34[34];
        vs.fill_hand34(h34);
        if (h34[ct] >= 2) return 2;
        if (((st.claim_from + 1) & 3) == viewer && ct < 27) {
            const int32_t rank = ct % 9;
            const int32_t base = (ct / 9) * 9;
            if ((rank + 2 <= 8 && h34[base + rank + 1] > 0 && h34[base + rank + 2] > 0) ||
                (rank - 1 >= 0 && rank + 1 <= 8 && h34[base + rank - 1] > 0 && h34[base + rank + 1] > 0) ||
                (rank - 2 >= 0 && h34[base + rank - 2] > 0 && h34[base + rank - 1] > 0)) {
                return 1;
            }
        }
    }
    return 0;
}

constexpr int32_t EV_CLOSE_TSUMO = 0;
constexpr int32_t EV_CLOSE_CHI = 1;
constexpr int32_t EV_CLOSE_PON = 2;
constexpr int32_t EV_CLOSE_DAIMINKAN = 3;

MIAI_HD inline void close_claim_window(
    RiichiTableState& st, int32_t viewer, int32_t close_kind, int32_t event_actor
) {
    if (st.phase != PHASE_CLAIM_DISCARD && st.phase != PHASE_CLAIM_AFTER_KAN) return;
    if (st.claim_tile < 0 || st.claim_from == viewer) return;
    int32_t carried_prio = 0;
    if (close_kind == EV_CLOSE_PON || close_kind == EV_CLOSE_DAIMINKAN) carried_prio = 2;
    else if (close_kind == EV_CLOSE_CHI) carried_prio = 1;

    const bool viewer_acted = (event_actor == viewer) && (close_kind != EV_CLOSE_TSUMO);
    if (!viewer_acted) {
        const SeatState& vs = st.seats[viewer];
        const uint64_t waits_current = st.claim_viewer_was_furiten ? 0ull : compute_seat_waits_current(vs);
        const int32_t best_prio = viewer_best_claim_priority(st, viewer, waits_current);
        const int32_t ct = tile37_to_type(st.claim_tile);
        if (best_prio == 3) {
            st.seats[viewer].furiten_by_pass = true;
        }
        if (best_prio > 0 && best_prio >= carried_prio && ct >= 0) {
            st.seats[viewer].passed[ct] = true;
        }
    }
}

struct MiaiStreamEngine {
    RiichiTableState st;
    PrivateDistanceResult dist_cache;
    bool dist_valid;
    int32_t viewer;
    bool east_only;
    int32_t reward[4];

    uint64_t last_seed;
    int32_t last_round_seq;
    int32_t synced_event_cnt;
    int32_t dora_flipped_cnt;
    int32_t turn_ready_seat;
    int32_t pending_riichi_accept;
    int32_t pending_riichi_discard;
};

MIAI_HD inline void miai_engine_init(
    MiaiStreamEngine& eng, int32_t viewer, bool east_only, const int32_t reward4[4]
) {
    miai_memset(&eng, 0, sizeof(MiaiStreamEngine));
    eng.viewer = viewer;
    eng.east_only = east_only;
    for (int i = 0; i < 4; ++i) eng.reward[i] = reward4[i];
    eng.last_round_seq = -1;
    eng.turn_ready_seat = -1;
    eng.pending_riichi_accept = -1;
    eng.pending_riichi_discard = -1;
    eng.dist_valid = false;
}

MIAI_HD inline void miai_engine_reset(MiaiStreamEngine& eng) {
    eng.last_round_seq = -1;
    eng.synced_event_cnt = 0;
    eng.dora_flipped_cnt = 1;
    eng.turn_ready_seat = -1;
    eng.pending_riichi_accept = -1;
    eng.pending_riichi_discard = -1;
    eng.dist_valid = false;
}

MIAI_HD inline void miai_engine_emit_frame(
    MiaiStreamEngine& eng,
    int16_t* out_cells,
    uint8_t* out_masks,
    int32_t max_frames,
    int32_t& n_frames
) {
    if (n_frames >= max_frames) return;
    if (!eng.dist_valid) {
        const SeatState& vs = eng.st.seats[eng.viewer];
        int32_t h34[34];
        vs.fill_hand34(h34);
        uint16_t melds[4] = {65535, 65535, 65535, 65535};
        for (int32_t m = 0; m < vs.meld_count && m < 4; ++m) {
            melds[m] = vs.melds[m].active ? vs.melds[m].packed : uint16_t(65535);
        }
        eng.dist_cache = compute_private_distances(
            h34, melds, vs.meld_count, vs.seat_wind, eng.st.round_wind, false, 0
        );
        eng.dist_valid = true;
    }
    int16_t* c_dst = out_cells + static_cast<size_t>(n_frames) * (39 * 72);
    uint8_t* m_dst = out_masks + static_cast<size_t>(n_frames) * 684;
    project_actor_observation(eng.st, eng.viewer, eng.dist_cache, c_dst);
    compute_legal_mask(eng.st, eng.viewer, eng.dist_cache, m_dst);
    ++n_frames;
}

MIAI_HD inline uint16_t rd_u16(const uint8_t* b, int off) {
    return static_cast<uint16_t>(b[off]) | (static_cast<uint16_t>(b[off + 1]) << 8);
}
MIAI_HD inline uint32_t rd_u32(const uint8_t* b, int off) {
    return static_cast<uint32_t>(b[off])
         | (static_cast<uint32_t>(b[off + 1]) << 8)
         | (static_cast<uint32_t>(b[off + 2]) << 16)
         | (static_cast<uint32_t>(b[off + 3]) << 24);
}
MIAI_HD inline int32_t rd_i32(const uint8_t* b, int off) {
    return static_cast<int32_t>(rd_u32(b, off));
}
MIAI_HD inline uint64_t rd_u64(const uint8_t* b, int off) {
    return static_cast<uint64_t>(rd_u32(b, off))
         | (static_cast<uint64_t>(rd_u32(b, off + 4)) << 32);
}

MIAI_HD inline void miai_apply_tsumo(
    MiaiStreamEngine& eng, int32_t actor, int32_t t37,
    int16_t* out_cells, uint8_t* out_masks, int32_t max_frames, int32_t& n_frames,
    bool do_emit = true
) {
    RiichiTableState& st = eng.st;
    close_claim_window(st, eng.viewer, EV_CLOSE_TSUMO, actor);
    const bool was_rinshan = st.next_tsumo_is_rinshan;
    if (st.phase == PHASE_CLAIM_AFTER_KAN) {
        for (int s = 0; s < 4; ++s) st.seats[s].ippatsu = false;
        st.first_turn_uninterrupted = false;
    }
    if (st.live_wall > 0) --st.live_wall;
    st.is_haitei = !was_rinshan && (st.live_wall == 0);
    st.phase = PHASE_TURN;
    st.focus = actor;
    st.claim_tile = -1;
    st.claim_from = -1;
    st.hide_pending_kan_dora = false;
    st.last_draw = t37;
    if (actor == eng.viewer && t37 >= 0 && t37 < 37) {
        ++st.seats[actor].hand37[t37];
        eng.dist_valid = false;
    }
    st.seats[actor].passed.fill(false);
    if (!st.seats[actor].riichi && !st.seats[actor].riichi_declared) {
        st.seats[actor].furiten_by_pass = false;
    }
    st.turn_kind = was_rinshan ? TURN_RINSHAN : TURN_DRAW;
    st.next_tsumo_is_rinshan = false;
    if (do_emit) miai_engine_emit_frame(eng, out_cells, out_masks, max_frames, n_frames);
}

MIAI_HD inline void miai_apply_reach_accepted(MiaiStreamEngine& eng, int32_t actor) {
    RiichiTableState& st = eng.st;
    st.seats[actor].riichi = true;
    st.seats[actor].riichi_declared = false;
    st.seats[actor].double_riichi = st.seats[actor].double_riichi_pending;
    st.seats[actor].double_riichi_pending = false;
    st.seats[actor].ippatsu = true;
    st.seats[actor].score -= 10;
    ++st.kyotaku;
}

MIAI_HD inline void miai_apply_dahai(
    MiaiStreamEngine& eng, int32_t actor, int32_t t37, bool tsumogiri, bool riichi_decl,
    int16_t* out_cells, uint8_t* out_masks, int32_t max_frames, int32_t& n_frames,
    bool do_emit = true
) {
    RiichiTableState& st = eng.st;
    if (riichi_decl) {
        st.seats[actor].riichi_declared = true;
        st.seats[actor].double_riichi_pending = (st.first_turn_uninterrupted && st.seats[actor].river_count == 0);
    }
    SeatState& seat = st.seats[actor];
    const int32_t tt = tile37_to_type(t37);
    if (actor == eng.viewer) {
        remove_tile_from_hand(seat, t37);
        eng.dist_valid = false;
    }
    const bool is_rd = seat.riichi_declared && !seat.riichi;
    if (seat.river_count < 32) {
        RiverEntry re;
        re.tile37 = t37;
        re.tsumogiri = tsumogiri;
        re.riichi_decl = is_rd;
        re.called_away = false;
        seat.river[seat.river_count++] = re;
    }
    if (tt >= 0 && !(tt >= 27 || tt % 9 == 0 || tt % 9 == 8)) {
        seat.nagashi_possible = false;
    }
    seat.ippatsu = false;
    seat.since_discard.fill(false);
    if (tt >= 0) {
        for (int32_t s = 0; s < 4; ++s) {
            if (st.seats[s].riichi || st.seats[s].riichi_declared) {
                st.seats[s].after_riichi[tt] = true;
            }
            if (s != actor) {
                st.seats[s].since_discard[tt] = true;
            }
        }
    }
    if (seat.river_count >= 1 && actor == ((st.dealer + 3) & 3)) {
        st.first_turn_uninterrupted = false;
    }
    st.phase = PHASE_CLAIM_DISCARD;
    st.focus = actor;
    st.claim_tile = t37;
    st.claim_from = actor;
    st.last_draw = -1;
    st.turn_kind = TURN_NONE;
    st.next_tsumo_is_rinshan = false;
    st.claim_viewer_was_furiten =
        st.seats[eng.viewer].furiten_by_discard || st.seats[eng.viewer].furiten_by_pass;

    if (actor == eng.viewer) {
        update_discard_furiten(seat, compute_seat_waits_current(seat));
    } else if (tt >= 0) {
        const SeatState& vs = st.seats[eng.viewer];
        int32_t h34[34];
        vs.fill_hand34(h34);
        const uint64_t waits = compute_wait_mask(h34, false);
        if ((waits >> tt) & 1ull) {
            const uint64_t waits_current = filter_wait_mask_for_seat(waits, h34, vs);
            if (viewer_best_claim_priority(st, eng.viewer, waits_current) != 3) {
                st.seats[eng.viewer].furiten_by_pass = true;
            }
        }
    }
    if (do_emit) miai_engine_emit_frame(eng, out_cells, out_masks, max_frames, n_frames);
}

MIAI_HD inline void miai_apply_meld_event(
    MiaiStreamEngine& eng, uint32_t ev_u32,
    int16_t* out_cells, uint8_t* out_masks, int32_t max_frames, int32_t& n_frames,
    bool do_emit = true
) {
    RiichiTableState& st = eng.st;
    const int32_t actor = static_cast<int32_t>((ev_u32 >> 2) & 3u);
    const int32_t base_tile = static_cast<int32_t>((ev_u32 >> 4) & 63u);
    const bool aka_flag = ((ev_u32 >> 10) & 1u) != 0u;
    const bool called_aka = ((ev_u32 >> 11) & 1u) != 0u;
    const int32_t mtype = static_cast<int32_t>((ev_u32 >> 13) & 7u);
    const int32_t called_tile = static_cast<int32_t>((ev_u32 >> 16) & 63u);
    const int32_t from_rel = static_cast<int32_t>((ev_u32 >> 22) & 3u);
    const int32_t target = (actor + from_rel) & 3;

    if (mtype == 1 || mtype == 2 || mtype == 3) {
        close_claim_window(st, eng.viewer, mtype, actor);
        const int32_t t37 = make_tile37(called_tile, called_aka);
        int32_t cons[3] = {-1, -1, -1};
        int32_t n_cons = 0;
        bool has_red = called_aka;

        if (mtype == 1) {
            const bool use_hr = aka_flag && !called_aka;
            for (int32_t t = base_tile; t <= base_tile + 2; ++t) {
                if (t == called_tile) continue;
                const bool is_r = use_hr && is_five_type(t);
                cons[n_cons++] = make_tile37(t, is_r);
                has_red = has_red || is_r;
            }
        } else if (mtype == 2) {
            const bool use_hr = aka_flag && !called_aka && is_five_type(called_tile);
            cons[0] = make_tile37(called_tile, use_hr);
            cons[1] = make_tile37(called_tile, false);
            n_cons = 2;
            has_red = has_red || use_hr;
        } else {
            const bool use_hr = !called_aka && is_five_type(called_tile);
            cons[0] = make_tile37(called_tile, use_hr);
            cons[1] = make_tile37(called_tile, false);
            cons[2] = make_tile37(called_tile, false);
            n_cons = 3;
            has_red = has_red || use_hr;
        }

        st.first_turn_uninterrupted = false;
        for (int s = 0; s < 4; ++s) st.seats[s].ippatsu = false;

        SeatState& tseat = st.seats[target];
        if (tseat.river_count > 0) {
            tseat.river[tseat.river_count - 1].called_away = true;
            tseat.nagashi_possible = false;
        }

        SeatState& seat = st.seats[actor];
        seat.concealed = false;
        if (!seat.riichi && !seat.riichi_declared) seat.furiten_by_pass = false;
        if (actor == eng.viewer) {
            for (int ci = 0; ci < n_cons; ++ci) remove_tile_from_hand(seat, cons[ci]);
            eng.dist_valid = false;
        }
        if (seat.meld_count < 4) {
            MeldRecord mr{};
            mr.active = true;
            mr.target_type = called_tile;
            mr.target_is_red = tile37_is_red(t37);
            mr.contains_red = has_red;
            mr.from_relative = (target - actor + 4) & 3;
            if (mtype == 1) {
                mr.is_chi = true;
                mr.chi_low_type = base_tile;
                const int32_t offset = called_tile - base_tile;
                const int32_t m_act = 78 + offset * 2 + (has_red ? 1 : 0);
                mr.packed = pack_miai_meld(m_act, called_tile, mr.from_relative);
            } else if (mtype == 2) {
                mr.is_pon = true;
                mr.packed = pack_miai_meld(has_red ? 76 : 75, called_tile, mr.from_relative);
            } else {
                mr.is_kan = true;
                mr.packed = pack_miai_meld(77, called_tile, mr.from_relative);
            }
            seat.melds[seat.meld_count++] = mr;
        }
        st.claim_tile = -1;
        st.claim_from = -1;
        st.last_draw = -1;
        st.focus = actor;
        st.phase = PHASE_TURN;
        if (mtype == 3) {
            st.turn_kind = TURN_NONE;
            st.next_tsumo_is_rinshan = true;
        } else {
            st.turn_kind = TURN_CALL;
            st.next_tsumo_is_rinshan = false;
            if (do_emit) miai_engine_emit_frame(eng, out_cells, out_masks, max_frames, n_frames);
        }
        return;
    }

    // KAKAN (4) or ANKAN (5)
    SeatState& seat = st.seats[actor];
    const int32_t tt = (mtype == 5) ? base_tile : called_tile;
    const bool has_red = aka_flag && is_five_type(tt);
    int32_t k_t37 = make_tile37(tt, has_red);
    if (mtype == 5) {
        if (actor == eng.viewer) {
            remove_tile_from_hand(seat, make_tile37(tt, has_red));
            for (int c = 0; c < 3; ++c) remove_tile_from_hand(seat, make_tile37(tt, false));
            eng.dist_valid = false;
        }
        if (seat.meld_count < 4) {
            MeldRecord mr{};
            mr.active = true;
            mr.is_kan = true;
            mr.is_closed_kan = true;
            mr.contains_red = has_red;
            mr.target_type = tt;
            mr.from_relative = 0;
            mr.packed = pack_miai_meld(37 + tt, tt, 0);
            seat.melds[seat.meld_count++] = mr;
        }
        k_t37 = make_tile37(tt, false);
    } else {
        if (actor == eng.viewer) {
            remove_tile_from_hand(seat, k_t37);
            eng.dist_valid = false;
        }
        for (int32_t m = 0; m < seat.meld_count; ++m) {
            MeldRecord& mr = seat.melds[m];
            if (mr.active && mr.is_pon && mr.target_type == tt) {
                const bool pon_had_hr = mr.contains_red && !mr.target_is_red;
                mr.is_pon = false;
                mr.is_kan = true;
                mr.is_added_kan = true;
                mr.hand_red = pon_had_hr || tile37_is_red(k_t37);
                mr.contains_red = mr.contains_red || tile37_is_red(k_t37);
                mr.packed = pack_miai_meld(37 + tt, tt, mr.from_relative);
                break;
            }
        }
    }
    st.phase = PHASE_CLAIM_AFTER_KAN;
    st.focus = actor;
    st.claim_tile = k_t37;
    st.claim_from = actor;
    st.last_draw = -1;
    st.turn_kind = TURN_NONE;
    st.next_tsumo_is_rinshan = true;
    st.claim_viewer_was_furiten =
        st.seats[eng.viewer].furiten_by_discard || st.seats[eng.viewer].furiten_by_pass;
    if (do_emit) miai_engine_emit_frame(eng, out_cells, out_masks, max_frames, n_frames);
}

MIAI_HD inline void miai_engine_sync_immortal(
    MiaiStreamEngine& eng,
    const uint8_t* raw_st,
    int16_t* out_cells,
    uint8_t* out_masks,
    int32_t max_frames,
    int32_t& out_n_frames,
    int32_t& out_ring_reset
) {
    out_n_frames = 0;
    out_ring_reset = 0;

    const uint64_t seed = rd_u64(raw_st, 0);
    const int32_t round_seq = static_cast<int32_t>(rd_u16(raw_st, 1314));
    const int32_t event_cnt = static_cast<int32_t>(rd_u16(raw_st, 1312));
    const int32_t kyoku_raw = static_cast<int32_t>(raw_st[1318]);
    const int32_t honba = static_cast<int32_t>(raw_st[1319]);
    const int32_t kyotaku_now = static_cast<int32_t>(raw_st[1320]);
    const int32_t dealer = static_cast<int32_t>(raw_st[1321]);
    const int32_t phase = static_cast<int32_t>(raw_st[1327]);
    const int32_t turn_actor = static_cast<int32_t>(raw_st[1329]);
    const int32_t last_draw_tile = static_cast<int32_t>(raw_st[1330]);
    const bool last_draw_aka = (raw_st[1331] != 0u);
    const uint8_t* wall = raw_st + 984;

    if (seed != eng.last_seed || round_seq != eng.last_round_seq) {
        out_ring_reset = 1;
        eng.last_seed = seed;
        eng.last_round_seq = round_seq;
        eng.synced_event_cnt = 0;
        eng.dora_flipped_cnt = 1;
        eng.turn_ready_seat = -1;
        eng.pending_riichi_accept = -1;
        eng.pending_riichi_discard = -1;
        eng.dist_valid = false;

        RiichiTableState& st = eng.st;
        miai_memset(&st, 0, sizeof(RiichiTableState));
        st.players = 4;
        st.east_only = eng.east_only;
        st.use_red_fives = true;
        st.round_wind = miai_min(kyoku_raw >> 2, 2);
        st.round_num = kyoku_raw & 3;
        st.dealer = dealer;
        st.honba = honba;

        int32_t n_paid = 0;
        int32_t scores_start[4];
        for (int s = 0; s < 4; ++s) {
            int32_t sc = rd_i32(raw_st, 72 + s * 4);
            if (raw_st[1272 + s] > 0u) {
                sc += 1000;
                ++n_paid;
            }
            scores_start[s] = sc;
        }
        st.kyotaku = miai_max(0, kyotaku_now - n_paid);
        st.live_wall = 70;
        st.phase = PHASE_TURN;
        st.focus = dealer;
        st.turn_kind = TURN_NONE;
        st.first_turn_uninterrupted = true;
        st.last_draw = -1;
        st.claim_tile = -1;
        st.claim_from = -1;
        st.won_tile = -1;
        st.dora_count = 1;
        for (int i = 0; i < 5; ++i) st.dora_indicators[i] = -1;
        st.dora_indicators[0] = phys136_to_tile37(wall[4]);

        for (int s = 0; s < 4; ++s) {
            SeatState& seat = st.seats[s];
            seat.init_wind = s;
            seat.seat_wind = (s - dealer + 4) & 3;
            seat.score = scores_start[s] / 100;
            seat.concealed = true;
            seat.nagashi_possible = true;
            for (int r = 0; r < 4; ++r) seat.reward[r] = eng.reward[r];
        }
        const int32_t p_off = (eng.viewer - dealer + 4) & 3;
        const int32_t h_start = 14 + p_off * 13;
        for (int k = 0; k < 13; ++k) {
            const int32_t t37 = phys136_to_tile37(wall[h_start + k]);
            if (t37 >= 0 && t37 < 37) ++st.seats[eng.viewer].hand37[t37];
        }

        const int32_t open_t37 = (eng.viewer == dealer) ? phys136_to_tile37(wall[66]) : -1;
        miai_apply_tsumo(eng, dealer, open_t37, out_cells, out_masks, max_frames, out_n_frames);
        eng.turn_ready_seat = dealer;
    }

    while (eng.synced_event_cnt < event_cnt) {
        const uint32_t ev_u32 = rd_u32(raw_st, 152 + eng.synced_event_cnt * 4);
        ++eng.synced_event_cnt;
        const uint32_t kind = ev_u32 & 3u;

        if (kind == 2u) {
            const int32_t d_idx = miai_min(eng.dora_flipped_cnt, 4);
            ++eng.dora_flipped_cnt;
            if (eng.st.dora_count < 5) {
                eng.st.dora_indicators[eng.st.dora_count++] = phys136_to_tile37(wall[4 + d_idx * 2]);
            }
            eng.st.hide_pending_kan_dora = false;
            continue;
        }

        const int32_t ev_seat = static_cast<int32_t>((ev_u32 >> 2) & 3u);
        if (kind == 0u) {
            if (eng.pending_riichi_accept >= 0) {
                miai_apply_reach_accepted(eng, eng.pending_riichi_accept);
                eng.pending_riichi_accept = -1;
            }
            if (eng.turn_ready_seat != ev_seat) {
                miai_apply_tsumo(eng, ev_seat, -1, out_cells, out_masks, max_frames, out_n_frames);
                eng.turn_ready_seat = ev_seat;
            }
            const int32_t tile = static_cast<int32_t>((ev_u32 >> 4) & 63u);
            const bool aka = ((ev_u32 >> 10) & 1u) != 0u;
            const bool tsumogiri = ((ev_u32 >> 11) & 1u) != 0u;
            const bool riichi_decl = ((ev_u32 >> 12) & 1u) != 0u;
            miai_apply_dahai(
                eng, ev_seat, make_tile37(tile, aka), tsumogiri, riichi_decl,
                out_cells, out_masks, max_frames, out_n_frames
            );
            eng.turn_ready_seat = -1;
            if (riichi_decl) eng.pending_riichi_accept = ev_seat;
            continue;
        }

        if (kind == 1u) {
            const int32_t mtype = static_cast<int32_t>((ev_u32 >> 13) & 7u);
            if (eng.pending_riichi_accept >= 0) {
                miai_apply_reach_accepted(eng, eng.pending_riichi_accept);
                eng.pending_riichi_accept = -1;
            }
            if ((mtype == 4 || mtype == 5) && eng.turn_ready_seat != ev_seat) {
                miai_apply_tsumo(eng, ev_seat, -1, out_cells, out_masks, max_frames, out_n_frames);
                eng.turn_ready_seat = ev_seat;
            }
            miai_apply_meld_event(eng, ev_u32, out_cells, out_masks, max_frames, out_n_frames);
            eng.turn_ready_seat = (mtype == 1 || mtype == 2) ? ev_seat : -1;
            continue;
        }
    }

    if (phase == 0 && last_draw_tile < 34 && eng.turn_ready_seat != turn_actor) {
        if (eng.pending_riichi_accept >= 0) {
            miai_apply_reach_accepted(eng, eng.pending_riichi_accept);
            eng.pending_riichi_accept = -1;
        }
        const int32_t draw_t37 = (eng.viewer == turn_actor) ? make_tile37(last_draw_tile, last_draw_aka) : -1;
        miai_apply_tsumo(eng, turn_actor, draw_t37, out_cells, out_masks, max_frames, out_n_frames);
        eng.turn_ready_seat = turn_actor;
    }
}


// 100% Stateless single-frame Miai 39x72 observation projection directly from ImmortalEnv TableState.
// Zero persistent engine memory, zero KV-cache, strictly decentralized (viewer = current_player).
MIAI_HD inline void miai_stateless_project_immortal(
    const uint8_t* raw_st,
    int32_t r0, int32_t r1, int32_t r2, int32_t r3,
    int16_t* out_cells_39x72
) {
    const int32_t viewer = static_cast<int32_t>(raw_st[1328]);  // current_player (0..3)
    const bool east_only = (raw_st[1344] == 1u);                // round_mode == 1 (east)
    const int32_t event_cnt = static_cast<int32_t>(rd_u16(raw_st, 1312));
    const int32_t kyoku_raw = static_cast<int32_t>(raw_st[1318]);
    const int32_t honba = static_cast<int32_t>(raw_st[1319]);
    const int32_t kyotaku_now = static_cast<int32_t>(raw_st[1320]);
    const int32_t dealer = static_cast<int32_t>(raw_st[1321]);
    const int32_t phase = static_cast<int32_t>(raw_st[1327]);
    const int32_t turn_actor = static_cast<int32_t>(raw_st[1329]);
    const int32_t last_draw_tile = static_cast<int32_t>(raw_st[1330]);
    const bool last_draw_aka = raw_st[1331] != 0u;
    const uint8_t* wall = raw_st + 984;

    MiaiStreamEngine eng;
    int32_t reward[4] = {r0, r1, r2, r3};
    miai_engine_init(eng, viewer, east_only, reward);

    RiichiTableState& st = eng.st;
    st.players = 4;
    st.east_only = east_only;
    st.use_red_fives = true;
    st.round_wind = miai_min(kyoku_raw >> 2, 2);
    st.round_num = kyoku_raw & 3;
    st.dealer = dealer;
    st.honba = honba;

    int32_t n_paid = 0;
    int32_t scores_start[4];
    for (int s = 0; s < 4; ++s) {
        int32_t sc = rd_i32(raw_st, 72 + s * 4);
        if (raw_st[1272 + s] > 0u) {
            sc += 1000;
            ++n_paid;
        }
        scores_start[s] = sc;
    }
    st.kyotaku = miai_max(0, kyotaku_now - n_paid);
    st.live_wall = 70;
    st.phase = PHASE_TURN;
    st.focus = dealer;
    st.turn_kind = TURN_NONE;
    st.first_turn_uninterrupted = true;
    st.last_draw = -1;
    st.claim_tile = -1;
    st.claim_from = -1;
    st.won_tile = -1;
    st.dora_count = 1;
    for (int i = 0; i < 5; ++i) st.dora_indicators[i] = -1;
    st.dora_indicators[0] = phys136_to_tile37(wall[4]);

    for (int s = 0; s < 4; ++s) {
        SeatState& seat = st.seats[s];
        seat.init_wind = s;
        seat.seat_wind = (s - dealer + 4) & 3;
        seat.score = scores_start[s] / 100;
        seat.concealed = true;
        seat.nagashi_possible = true;
        for (int r = 0; r < 4; ++r) seat.reward[r] = reward[r];
    }
    const int32_t p_off = (viewer - dealer + 4) & 3;
    const int32_t h_start = 14 + p_off * 13;
    for (int k = 0; k < 13; ++k) {
        const int32_t t37 = phys136_to_tile37(wall[h_start + k]);
        if (t37 >= 0 && t37 < 37) ++st.seats[viewer].hand37[t37];
    }

    int32_t dummy_nf = 0;
    const int32_t open_t37 = (viewer == dealer) ? phys136_to_tile37(wall[66]) : -1;
    miai_apply_tsumo(eng, dealer, open_t37, nullptr, nullptr, 0, dummy_nf, false);
    eng.turn_ready_seat = dealer;
    eng.dora_flipped_cnt = 1;

    for (int32_t ei = 0; ei < event_cnt; ++ei) {
        const uint32_t ev_u32 = rd_u32(raw_st, 152 + ei * 4);
        const uint32_t kind = ev_u32 & 3u;

        if (kind == 2u) {
            const int32_t d_idx = miai_min(eng.dora_flipped_cnt, 4);
            ++eng.dora_flipped_cnt;
            if (eng.st.dora_count < 5) {
                eng.st.dora_indicators[eng.st.dora_count++] = phys136_to_tile37(wall[4 + d_idx * 2]);
            }
            eng.st.hide_pending_kan_dora = false;
            continue;
        }

        const int32_t ev_seat = static_cast<int32_t>((ev_u32 >> 2) & 3u);
        if (kind == 0u) {
            if (eng.pending_riichi_accept >= 0) {
                miai_apply_reach_accepted(eng, eng.pending_riichi_accept);
                eng.pending_riichi_accept = -1;
            }
            if (eng.turn_ready_seat != ev_seat) {
                miai_apply_tsumo(eng, ev_seat, -1, nullptr, nullptr, 0, dummy_nf, false);
                eng.turn_ready_seat = ev_seat;
            }
            const int32_t tile = static_cast<int32_t>((ev_u32 >> 4) & 63u);
            const bool aka = ((ev_u32 >> 10) & 1u) != 0u;
            const bool tsumogiri = ((ev_u32 >> 11) & 1u) != 0u;
            const bool riichi_decl = ((ev_u32 >> 12) & 1u) != 0u;
            miai_apply_dahai(
                eng, ev_seat, make_tile37(tile, aka), tsumogiri, riichi_decl,
                nullptr, nullptr, 0, dummy_nf, false
            );
            eng.turn_ready_seat = -1;
            if (riichi_decl) eng.pending_riichi_accept = ev_seat;
            continue;
        }

        if (kind == 1u) {
            const int32_t mtype = static_cast<int32_t>((ev_u32 >> 13) & 7u);
            if (eng.pending_riichi_accept >= 0) {
                miai_apply_reach_accepted(eng, eng.pending_riichi_accept);
                eng.pending_riichi_accept = -1;
            }
            if ((mtype == 4 || mtype == 5) && eng.turn_ready_seat != ev_seat) {
                miai_apply_tsumo(eng, ev_seat, -1, nullptr, nullptr, 0, dummy_nf, false);
                eng.turn_ready_seat = ev_seat;
            }
            miai_apply_meld_event(eng, ev_u32, nullptr, nullptr, 0, dummy_nf, false);
            eng.turn_ready_seat = (mtype == 1 || mtype == 2) ? ev_seat : -1;
            continue;
        }
    }

    // Apply current viewer draw for both PHASE_TURN (0) and PHASE_RIICHI_DISCARD (1)
    if ((phase == 0 || phase == 1) && last_draw_tile < 34 && eng.turn_ready_seat != turn_actor) {
        if (eng.pending_riichi_accept >= 0) {
            miai_apply_reach_accepted(eng, eng.pending_riichi_accept);
            eng.pending_riichi_accept = -1;
        }
        const int32_t draw_t37 = (viewer == turn_actor) ? make_tile37(last_draw_tile, last_draw_aka) : -1;
        miai_apply_tsumo(eng, turn_actor, draw_t37, nullptr, nullptr, 0, dummy_nf, false);
        eng.turn_ready_seat = turn_actor;
    }

    // Overwrite viewer's exact concealed hand37 directly from TableState.hands[viewer] + hand_aka[viewer]
    // (100% stateless: never requires tracking past private draws!).
    SeatState& vs_mut = eng.st.seats[viewer];
    vs_mut.hand37.fill(0);
    const uint8_t* h_ptr = raw_st + 1120 + viewer * 34;
    const uint8_t h_aka = raw_st[1256 + viewer];
    for (int32_t t = 0; t < 34; ++t) {
        int32_t cnt = static_cast<int32_t>(h_ptr[t]);
        if (cnt <= 0) continue;
        if (t == 4 && (h_aka & 1u)) {
            vs_mut.hand37[34] = 1;
            vs_mut.hand37[4] = cnt - 1;
        } else if (t == 13 && (h_aka & 2u)) {
            vs_mut.hand37[35] = 1;
            vs_mut.hand37[13] = cnt - 1;
        } else if (t == 22 && (h_aka & 4u)) {
            vs_mut.hand37[36] = 1;
            vs_mut.hand37[22] = cnt - 1;
        } else {
            vs_mut.hand37[t] = cnt;
        }
    }
    // Sync exact furiten flags directly from TableState (furiten_temp at 1280, furiten_riichi at 1284)
    vs_mut.furiten_by_pass = (raw_st[1280 + viewer] != 0u) || (raw_st[1284 + viewer] != 0u);
    update_discard_furiten(vs_mut, compute_seat_waits_current(vs_mut));
    if (eng.st.phase == PHASE_CLAIM_DISCARD) {
        eng.st.claim_viewer_was_furiten = vs_mut.furiten_by_discard || vs_mut.furiten_by_pass;
    }

    // Compute exact 16-family DP and project 39x72 cells ONCE for the current state
    const SeatState& vs = eng.st.seats[viewer];
    int32_t h34[34];
    vs.fill_hand34(h34);
    uint16_t melds[4] = {65535, 65535, 65535, 65535};
    for (int32_t m = 0; m < vs.meld_count && m < 4; ++m) {
        melds[m] = vs.melds[m].active ? vs.melds[m].packed : uint16_t(65535);
    }
    PrivateDistanceResult dist = compute_private_distances(
        h34, melds, vs.meld_count, vs.seat_wind, eng.st.round_wind, false, 0
    );
    project_actor_observation(eng.st, viewer, dist, out_cells_39x72);
}

}  // namespace miai_native
