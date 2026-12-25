// Native dual CPU/CUDA zero-table structural-distance, yaku-distance, and wait-mask DP
// for 4P Riichi (Miai `mikiri_v1` encoding).
//
// Attribution: Algorithm and 16-family distance encoding adapted from Mikiri
// (Copyright (c) 2026 nanomena, MIT License). Ported to STL-free dual __host__ __device__
// C++17/CUDA for zero-dependency execution inside Immortal (both CPU and GPU NVRTC).
#pragma once

#if !defined(__CUDACC_RTC__)
#include <cstdint>
#include <cstddef>
#elif !defined(IMMORTAL_TYPES_DEFINED)
#define IMMORTAL_TYPES_DEFINED
typedef signed char        int8_t;
typedef unsigned char      uint8_t;
typedef short              int16_t;
typedef unsigned short     uint16_t;
typedef int                int32_t;
typedef unsigned int       uint32_t;
typedef long long          int64_t;
typedef unsigned long long uint64_t;
#endif

#if defined(__CUDACC__)
#define MIAI_HD __host__ __device__
#define MIAI_NOINLINE __noinline__
#else
#define MIAI_HD
#define MIAI_NOINLINE
#endif

namespace miai_native {

constexpr int32_t DIST_INF = 32;
constexpr int32_t NUM_DISTANCE_FAMILIES = 16;
constexpr int8_t DISTANCE_UNREACHABLE = 18;

template <typename T, int N>
struct MiaiArr {
    T d[N];
    MIAI_HD T& operator[](int i) { return d[i]; }
    MIAI_HD const T& operator[](int i) const { return d[i]; }
    MIAI_HD T* data() { return d; }
    MIAI_HD const T* data() const { return d; }
    MIAI_HD T* begin() { return d; }
    MIAI_HD T* end() { return d + N; }
    MIAI_HD const T* begin() const { return d; }
    MIAI_HD const T* end() const { return d + N; }
    MIAI_HD constexpr int size() const { return N; }
    MIAI_HD void fill(T v) { for (int i = 0; i < N; ++i) d[i] = v; }
};

template <typename T>
MIAI_HD inline T miai_min(T a, T b) { return a < b ? a : b; }

template <typename T>
MIAI_HD inline T miai_min3(T a, T b, T c) { return miai_min(miai_min(a, b), c); }

template <typename T>
MIAI_HD inline T miai_max(T a, T b) { return a > b ? a : b; }

template <typename T>
MIAI_HD inline T miai_clamp(T v, T lo, T hi) { return v < lo ? lo : (v > hi ? hi : v); }

MIAI_HD inline void miai_memcpy(void* dst, const void* src, size_t n) {
    uint8_t* d = static_cast<uint8_t*>(dst);
    const uint8_t* s = static_cast<const uint8_t*>(src);
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
}

MIAI_HD inline void miai_memset(void* dst, int v, size_t n) {
    uint8_t* d = static_cast<uint8_t*>(dst);
    for (size_t i = 0; i < n; ++i) d[i] = static_cast<uint8_t>(v);
}

template <typename T, int N>
MIAI_HD inline bool miai_contains(const MiaiArr<T, N>& a, const T& val) {
    for (int i = 0; i < N; ++i) if (a.d[i] == val) return true;
    return false;
}

struct PrivateDistanceResult {
    MiaiArr<MiaiArr<int8_t, NUM_DISTANCE_FAMILIES>, 34> tile_struct{};
    MiaiArr<int8_t, NUM_DISTANCE_FAMILIES> seat_yaku{};
    MiaiArr<uint64_t, 34> waits_after_discard{};
    uint64_t waits_current = 0;
};

MIAI_HD MIAI_NOINLINE uint64_t compute_wait_mask(const int32_t hand34[34], bool is_3p = false);




static constexpr int INF = DIST_INF;

struct Rows {
    MiaiArr<MiaiArr<int, 2>, 5> cost{};
};

MIAI_HD inline Rows inf_rows() {
    Rows r;
    for (auto& c : r.cost) c = {INF, INF};
    return r;
}

MIAI_HD inline Rows combine(const Rows& a, const Rows& b) {
    Rows res = inf_rows();
    for (int k = 0; k <= 4; ++k) {
        for (int i = 0; i <= k; ++i) {
            res.cost[k][0] = miai_min(res.cost[k][0], a.cost[i][0] + b.cost[k - i][0]);
            res.cost[k][1] = miai_min3(
                res.cost[k][1],
                a.cost[i][0] + b.cost[k - i][1],
                a.cost[i][1] + b.cost[k - i][0]
            );
        }
    }
    return res;
}

MIAI_HD inline int complete(const Rows& a, const Rows& b, int k) {
    int res = INF;
    for (int i = 0; i <= k; ++i) {
        res = miai_min3(res, a.cost[i][0] + b.cost[k - i][1], a.cost[i][1] + b.cost[k - i][0]);
    }
    return miai_min(res, INF);
}

MIAI_HD inline MiaiArr<Rows, 4> complements(const MiaiArr<Rows, 4>& rows) {
    const Rows left = combine(rows[0], rows[1]);
    const Rows right = combine(rows[2], rows[3]);
    return {
        combine(rows[1], right),
        combine(rows[0], right),
        combine(left, rows[3]),
        combine(left, rows[2]),
    };
}

MIAI_HD inline bool is_orphan(int tile) {
    return tile >= 27 || tile % 9 == 0 || tile % 9 == 8;
}

MIAI_HD inline bool is_terminal(int tile) {
    return tile < 27 && (tile % 9 == 0 || tile % 9 == 8);
}

MIAI_HD inline bool is_green(int tile) {
    return tile == 19 || tile == 20 || tile == 21 || tile == 23 || tile == 25 || tile == 32;
}

MIAI_HD inline int group_of(int tile) {
    return tile < 27 ? tile / 9 : 3;
}

// Count ranks with room for a pung and at least k copies in hand (k = 1..3).
// Ranks with capacity 2 can still supply the pair.
struct PungCounts {
    int n3 = 0, c1 = 0, c2 = 0, c3 = 0, best_cap2 = -1;

    MIAI_HD PungCounts(const int* hand, const int* cap, int len, const bool* mask = nullptr) {
        for (int r = 0; r < len; ++r) {
            if (mask && !mask[r]) continue;
            if (cap[r] >= 3) {
                ++n3;
                c1 += (hand[r] >= 1);
                c2 += (hand[r] >= 2);
                c3 += (hand[r] >= 3);
            } else if (cap[r] == 2) {
                best_cap2 = miai_max(best_cap2, miai_min(hand[r], 2));
            }
        }
    }

    MIAI_HD int pungs(int k) const {
        if (n3 < k) return INF;
        return 3 * k - miai_min(c1, k) - miai_min(c2, k) - miai_min(c3, k);
    }

    // Exact missing-tile cost for `k` pungs and one pair over the eligible ranks.
    MIAI_HD int with_pair(int k) const {
        const int pair3 = n3 > k ? int(c1 > k) + int(c2 > k) : -1;
        const int best_pair = miai_max(pair3, best_cap2);
        if (n3 < k || best_pair < 0) return INF;
        return pungs(k) + 2 - best_pair;
    }
};

// Capacity-aware pung/pair DP over `len` ranks (up to 9).
MIAI_HD Rows pung_dp(const int* hand, const int* cap, int len) {
    const PungCounts counts(hand, cap, len);
    Rows res;
    for (int k = 0; k <= 4; ++k) {
        res.cost[k] = {counts.pungs(k), counts.with_pair(k)};
    }
    return res;
}

// A draw can save at most one tile and a discard can cost at most one.
// A more expensive decomposition can at best tie after a single edit.
// Keep draws that save a tile and discards that preserve the cost on any cheapest path.
template <typename Mask>
struct EditCost {
    uint8_t cost = INF;
    Mask favorable = 0;

    MIAI_HD void relax(int candidate, Mask ranks) {
        if (candidate < cost) {
            cost = static_cast<uint8_t>(candidate);
            favorable = ranks;
        } else if (candidate == cost) {
            favorable |= ranks;
        }
    }

    MIAI_HD int edited(int tile, int delta) const {
        if (cost == INF || delta == 0) return cost;
        const bool good = (favorable >> tile) & 1;
        if (delta > 0) return good ? cost - 1 : cost;
        return good ? cost : cost + 1;
    }
};

using SuitCost = EditCost<uint16_t>;

// Once a route and any free meld are fixed, all that remains is a pair.
// Group the eligible pair ranks by their additional cost (0, 1 or 2).
struct PairTail {
    int missing = 0;
    uint64_t favorable = 0;
    uint64_t surplus = 0;
    uint64_t pairs[3]{};

    // Count only the additional missing copies.
    // For a free meld, `hand` and `cap` already exclude the forced groups.
    MIAI_HD void reserve(int t, int hand, int cap, int count, bool discard) {
        const uint64_t bit = uint64_t(1) << t;
        const int spare = hand - count;
        missing += miai_max(-spare, 0);
        if (discard ? spare > 0 : spare < 0) favorable |= bit;
        else favorable &= ~bit;
        if (spare > 2) surplus |= bit;
        else surplus &= ~bit;
        for (auto& mask : pairs) mask &= ~bit;
        if (cap - count >= 2) pairs[miai_clamp(2 - spare, 0, 2)] |= bit;
    }

    MIAI_HD void finish(EditCost<uint64_t>& best, bool discard) const {
        for (int cost = 0; cost <= 2; ++cost) {
            const uint64_t choices = pairs[cost];
            if (!choices) continue;
            uint64_t edits = favorable;
            if (discard) {
                // A unique best pair can spare only copies beyond the first two.
                // If several pairs tie, one avoids the discarded rank.
                if ((choices & (choices - 1)) == 0) edits &= (~choices | surplus);
            } else if (cost > 0) {
                edits |= choices;
            }
            best.relax(missing + cost, edits);
            return;
        }
    }
};

struct alignas(8) SuitRows {
    MiaiArr<MiaiArr<SuitCost, 2>, 5> entries{};

    MIAI_HD Rows rows(int rank = 0, int delta = 0) const {
        Rows result;
        for (int sets = 0; sets <= 4; ++sets) {
            for (int pair = 0; pair <= 1; ++pair) {
                result.cost[sets][pair] = entries[sets][pair].edited(rank, delta);
            }
        }
        return result;
    }
};

// The two carries sum to at most `sets`.
// This gives 1, 3, 6, 10 and 15 carry combinations for 0..4 melds.
constexpr int ST_SIZE = 35;
MIAI_HD inline int st_idx(int c1, int c2, int sets) {
    constexpr int offset[] = {0, 1, 4, 10, 20};
    const int carry = c1 + c2;
    return offset[sets] + carry * (carry + 1) / 2 + c1;
}

enum class SuitMode { Standard, WithPeikou, WithPeikouAndPinfu };

struct alignas(8) SuitResult {
    SuitRows normal, duplicate, pinfu;
};

// Exact physical 9-rank suit DP enforcing target[r] <= cap[r] for all r in 0..8, sets <= max_sets.
template <SuitMode mode>
MIAI_HD MIAI_NOINLINE SuitResult suit_dp(const int hand[9], const int cap[9], int max_sets, bool discard) {
    struct alignas(8) State {
        SuitCost any, dup, seq;
    };
    using PairStates = MiaiArr<State, 2>;
    alignas(8) MiaiArr<PairStates, ST_SIZE> layer[2]{};
    State& start = layer[0][st_idx(0, 0, 0)][0];
    start.any.cost = start.seq.cost = 0;

    for (int r = 0; r < 9; ++r) {
        const auto& cur = layer[r % 2];
        auto& nxt = layer[(r + 1) % 2];
        nxt.fill({});
        const int hr = hand[r];
        const int cr = cap[r];
        const int max_s = r <= 6 ? miai_min(cap[r + 1], cap[r + 2]) : 0;
        auto advance = [&](const State& from, State& to, int need, int runs, int pungs) {
            const int add = miai_max(need - hr, 0);
            const bool favorable = discard ? need < hr : need > hr;
            const uint16_t bit = favorable ? (1u << r) : 0;
            to.any.relax(from.any.cost + add, from.any.favorable | bit);
            if constexpr (mode != SuitMode::Standard) {
                // Peikou requires at least one duplicate sequence (runs >= 2 at some rank r <= 6).
                const SuitCost& prev = runs >= 2 ? from.any : from.dup;
                to.dup.relax(prev.cost + add, prev.favorable | bit);
            }
            if (mode == SuitMode::WithPeikouAndPinfu && pungs == 0) {
                to.seq.relax(from.seq.cost + add, from.seq.favorable | bit);
            }
        };
        for (int sets = 0; sets <= max_sets; ++sets) {
            const int rem_sets = max_sets - sets;
            for (int carry = 0; carry <= miai_min(sets, cr); ++carry) {
                const int max_pung = miai_min(rem_sets, (cr - carry) / 3);
                for (int c1 = 0; c1 <= carry; ++c1) {
                    const int c2 = carry - c1;
                    const auto& base = cur[st_idx(c1, c2, sets)];
                    // A state with a pair can always drop it and stay within capacity.
                    if (base[0].any.cost == INF) continue;
                    for (int pg = 0; pg <= max_pung; ++pg) {
                        const int base_need = carry + 3 * pg;
                        const int s_lim = miai_min3(max_s, rem_sets - pg, cr - base_need);
                        for (int s = 0; s <= s_lim; ++s) {
                            const int need = base_need + s;
                            auto& next = nxt[st_idx(s, c1, sets + pg + s)];
                            advance(base[0], next[0], need, s, pg);
                            advance(base[1], next[1], need, s, pg);
                            if (need + 2 <= cr) advance(base[0], next[1], need + 2, s, pg);
                        }
                    }
                }
            }
        }
    }

    SuitResult result;
    for (int sets = 0; sets <= max_sets; ++sets) {
        for (int pair = 0; pair <= 1; ++pair) {
            const State& end = layer[1][st_idx(0, 0, sets)][pair];
            result.normal.entries[sets][pair] = end.any;
            if constexpr (mode != SuitMode::Standard) result.duplicate.entries[sets][pair] = end.dup;
            if constexpr (mode == SuitMode::WithPeikouAndPinfu) result.pinfu.entries[sets][pair] = end.seq;
        }
    }
    return result;
}

// Capacity-exact outside wing DP (11 legal (runs, pung, pair) choices for {terminal, mid, inner}).
MIAI_HD Rows capped_outside_wing_dp(int h0, int h1, int h2, int c0, int c1, int c2) {
    Rows res = inf_rows();
    for (int a = 0; a <= 4; ++a) {
        if (a > c1 || a > c2) continue;
        const int cost12 = miai_max(a - h1, 0) + miai_max(a - h2, 0);
        for (int t = 0; t <= 1; ++t) {
            if (a + t > 4) continue;
            for (int p = 0; p <= 1; ++p) {
                const int u0 = a + 3 * t + 2 * p;
                if (u0 > 4 || u0 > c0) continue;
                const int total = miai_max(u0 - h0, 0) + cost12;
                res.cost[a + t][p] = miai_min(res.cost[a + t][p], miai_min(total, INF));
            }
        }
    }
    return res;
}

MIAI_HD Rows capped_outside_suit_dp(const int hand[9], const int cap[9]) {
    const Rows left = capped_outside_wing_dp(hand[0], hand[1], hand[2], cap[0], cap[1], cap[2]);
    const Rows right = capped_outside_wing_dp(hand[8], hand[7], hand[6], cap[8], cap[7], cap[6]);
    return combine(left, right);
}

MIAI_HD int gates_cost_suit(const int hand[9]) {
    constexpr int base[9] = {3, 1, 1, 1, 1, 1, 1, 1, 3};
    // The extra copy can use any rank with a surplus over the core.
    int missing = 0;
    bool extra = false;
    for (int r = 0; r < 9; ++r) {
        missing += miai_max(base[r] - hand[r], 0);
        extra |= hand[r] > base[r];
    }
    return missing + !extra;
}

MIAI_HD bool is_complete_sets(int c[9]) {
    for (int r = 0; r < 9; ++r) {
        int rem = c[r] % 3;
        if (rem == 0) continue;
        if (r > 6 || c[r + 1] < rem || c[r + 2] < rem) return false;
        c[r + 1] -= rem;
        c[r + 2] -= rem;
    }
    return true;
}

MIAI_HD bool is_complete_suit(const int hand[9]) {
    int sum = 0;
    for (int r = 0; r < 9; ++r) sum += hand[r];
    const int rem = sum % 3;
    if (rem == 1) return false;
    int tmp[9];
    if (rem == 0) {
        for (int ti = 0; ti < 9; ++ti) tmp[ti] = hand[ti];
        return is_complete_sets(tmp);
    }
    for (int p = 0; p < 9; ++p) {
        if (hand[p] < 2) continue;
        for (int ti = 0; ti < 9; ++ti) tmp[ti] = hand[ti];
        tmp[p] -= 2;
        if (is_complete_sets(tmp)) return true;
    }
    return false;
}

MIAI_HD MIAI_NOINLINE uint64_t compute_wait_mask_capped(const int32_t hand34[34], const int32_t exposed34[34], bool is_3p) {
    uint64_t raw = compute_wait_mask(hand34, is_3p);
    if (!raw || !exposed34) return raw;
    uint64_t filtered = 0;
    for (int t = 0; t < 34; ++t) {
        if (((raw >> t) & 1ull) && (hand34[t] + exposed34[t] < 4)) {
            filtered |= (uint64_t(1) << t);
        }
    }
    return filtered;
}


MIAI_HD MIAI_NOINLINE uint64_t compute_wait_mask(const int32_t hand34[34], bool is_3p) {
    int sizes[3] = {0, 0, 0};
    bool valid[3] = {false, false, false};
    for (int s = 0; s < 3; ++s) {
        for (int r = 0; r < 9; ++r) sizes[s] += hand34[9 * s + r];
        valid[s] = is_complete_suit(hand34 + 9 * s);
    }
    int honor_bad = 0, honor_pairs = 0, suit_heads = 0, pairs = 0, missing = 0, orphan_tiles = 0;
    for (int s = 0; s < 3; ++s) suit_heads += (sizes[s] % 3 == 2);
    for (int t = 0; t < 34; ++t) {
        pairs += (hand34[t] == 2);
        if (t >= 27) {
            honor_bad += (hand34[t] == 1 || hand34[t] == 4);
            honor_pairs += (hand34[t] == 2);
        }
        if (is_orphan(t)) {
            missing += (hand34[t] == 0);
            orphan_tiles += hand34[t];
        }
    }
    // One draw can repair at most one incomplete suit or honor.
    // Chiitoi and kokushi musou can still win with several incomplete suits.
    const int broken = honor_bad + !valid[0] + !valid[1] + !valid[2];
    const bool can_seven = pairs >= 6;
    const bool can_orphan = orphan_tiles == 13 && missing <= 1;
    if (broken > 1 && !can_seven && !can_orphan) return 0;

    uint64_t result = 0;
    for (int t = 0; t < 34; ++t) {
        if (is_3p && t >= 1 && t <= 7) continue;
        if (hand34[t] >= 4) continue;
        bool normal = false;
        if (t < 27) {
            const int s = t / 9;
            if (honor_bad == 0 && valid[(s + 1) % 3] && valid[(s + 2) % 3] && sizes[s] % 3 != 0 &&
                suit_heads - (sizes[s] % 3 == 2) + ((sizes[s] + 1) % 3 == 2) + honor_pairs == 1) {
                int tmp[9];
                for (int ti = 0; ti < 9; ++ti) tmp[ti] = hand34[9 * s + ti];
                ++tmp[t % 9];
                normal = is_complete_suit(tmp);
            }
        } else {
            const int next = hand34[t] + 1;
            normal = valid[0] && valid[1] && valid[2] && next != 1 && next != 4 &&
                     honor_bad - (hand34[t] == 1 || hand34[t] == 4) == 0 &&
                     suit_heads + honor_pairs - (hand34[t] == 2) + (next == 2) == 1;
        }
        const bool seven = (pairs - (hand34[t] == 2) + (hand34[t] == 1) == 7);
        const bool orphan = is_orphan(t) && orphan_tiles + 1 == 14 && (missing - (hand34[t] == 0) == 0);
        if (normal || seven || orphan) result |= (uint64_t(1) << t);
    }
    return result;
}

MIAI_HD MIAI_NOINLINE PrivateDistanceResult compute_private_distances(
    const int32_t hand34[34],
    const uint16_t melds[4],
    int32_t meld_count,
    int32_t seat_wind,
    int32_t round_wind,
    bool is_3p,
    int32_t kita_count
) {
    if (meld_count < 0 || meld_count > 4) {
        return PrivateDistanceResult{};
    }
    if (seat_wind < 0 || seat_wind > 3 || round_wind < 0 || round_wind > 3) {
        return PrivateDistanceResult{};
    }
    int size = 0;
    for (int t = 0; t < 34; ++t) {
        if (hand34[t] < 0 || hand34[t] > 4) {
            return PrivateDistanceResult{};
        }
        size += hand34[t];
    }

    const int num_sets = 4 - meld_count;
    const int kind = (size % 3 == 2) ? 1 : 0;
    const MiaiArr<int, 5> yakuhai_targets = {31, 32, 33, 27 + seat_wind, 27 + round_wind};

    // Parse declared melds.
    MiaiArr<int, 4> low = {-1, -1, -1, -1};
    MiaiArr<int, 4> pung_target = {-1, -1, -1, -1};
    MiaiArr<bool, 4> pon_mask = {false, false, false, false};
    MiaiArr<int, 4> pon_target = {-1, -1, -1, -1};
    MiaiArr<int32_t, 34> exposed{};
    MiaiArr<bool, 34> pung_tiles{};
    bool outside_allowed = true, tanyao_allowed = true, toitoi_allowed = true;
    bool yakuhai_held = false;
    MiaiArr<bool, 3> flush_allowed = {true, true, true};
    MiaiArr<bool, 3> pure_flush_allowed = {true, true, true};
    bool closed = true;
    bool chi_any = false;
    int kan_count = 0;
    int closed_kan_count = 0;

    for (int m = 0; m < meld_count; ++m) {
        if (melds[m] == 65535) continue;
        const int action = melds[m] & 127;
        const int target = (melds[m] >> 7) & 63;
        const int source = (melds[m] >> 13) & 3;
        if (target < 0 || target >= 34) {
            return PrivateDistanceResult{};
        }
        const int chi_pos = (action == 78 || action == 79) ? 0
                          : (action == 80 || action == 81) ? 1
                          : (action == 82 || action == 83) ? 2 : -1;
        const bool is_chi = chi_pos >= 0;
        const bool is_pon = (action == 75 || action == 76);
        const bool is_kan = (action >= 37 && action < 71) || action == 77;
        if (!is_chi && !is_pon && !is_kan) {
            return PrivateDistanceResult{};
        }
        const bool is_closed_kan = (action >= 37 && action < 71 && source == 0);
        const int base = is_chi ? (target - chi_pos) : target;
        if (is_chi) {
            if (base < 0 || base + 2 >= 27 || (base / 9) != ((base + 2) / 9)) {
                return PrivateDistanceResult{};
            }
            low[m] = base;
            chi_any = true;
            for (int r = 0; r < 3; ++r) ++exposed[base + r];
        } else {
            pung_target[m] = target;
            pung_tiles[target] = true;
            exposed[target] += 3 + (is_kan ? 1 : 0);
            if (is_pon) {
                pon_mask[m] = true;
                pon_target[m] = target;
            }
        }
        closed &= is_closed_kan;
        kan_count += is_kan ? 1 : 0;
        closed_kan_count += is_closed_kan ? 1 : 0;

        const bool edge = is_chi ? (base % 9 == 0 || base % 9 == 6) : is_orphan(base);
        outside_allowed &= edge;
        tanyao_allowed &= !edge;
        toitoi_allowed &= !is_chi;
        for (int s = 0; s < 3; ++s) {
            flush_allowed[s] = flush_allowed[s] && (base >= 27 || base / 9 == s);
            pure_flush_allowed[s] = pure_flush_allowed[s] && (base < 27 && base / 9 == s);
        }
        for (int tv : yakuhai_targets) yakuhai_held |= (!is_chi && target == tv);
    }
    MiaiArr<int32_t, 34> owned = exposed;
    if (is_3p) {
        pure_flush_allowed[0] = false;
        owned[30] += miai_max(kita_count, 0);
    }

    MiaiArr<int, 34> capacity{};
    for (int t = 0; t < 34; ++t) {
        capacity[t] = (is_3p && t >= 1 && t <= 7) ? 0 : miai_max(4 - owned[t], 0);
    }

    const bool discard = kind != 0;
    const bool peikou = closed && num_sets >= 2;
    MiaiArr<SuitResult, 3> suits{};
    MiaiArr<SuitRows, 3> tanyao{};

    // Base rows across all 4 groups (3 suits + honors).
    MiaiArr<Rows, 4> base_norm{}, base_out{}, base_pinfu{};
    MiaiArr<Rows, 3> base_tan{}, base_dup{};
    MiaiArr<int, 3> base_gates = {INF, INF, INF};

    auto manzu_pinfu = [](const int sh[9]) {
        Rows r = inf_rows();
        r.cost[0][0] = 0;
        r.cost[0][1] = miai_min(miai_max(2 - sh[0], 0), miai_max(2 - sh[8], 0));
        return r;
    };

    for (int s = 0; s < 3; ++s) {
        const int* sh = hand34 + 9 * s;
        const int* cap = capacity.data() + 9 * s;
        base_out[s] = capped_outside_suit_dp(sh, cap);
        if (is_3p && s == 0) {
            base_norm[s] = pung_dp(sh, cap, 9);
            base_dup[s] = inf_rows();
            base_tan[s] = inf_rows();
            base_tan[s].cost[0][0] = 0;
            base_pinfu[s] = meld_count == 0 ? manzu_pinfu(sh) : inf_rows();
            continue;
        }
        // Only closed kans can reduce suit capacity without opening the hand.
        // Standard and peikou share the same per-rank limits.
        if (meld_count == 0) {
            suits[s] = suit_dp<SuitMode::WithPeikouAndPinfu>(sh, cap, num_sets, discard);
        } else if (peikou) {
            suits[s] = suit_dp<SuitMode::WithPeikou>(sh, cap, num_sets, discard);
        } else {
            suits[s] = suit_dp<SuitMode::Standard>(sh, cap, num_sets, discard);
        }
        if (tanyao_allowed) {
            bool blocked = false; for (int _bi = 0; _bi < 9; ++_bi) if (cap[_bi] < 4) { blocked = true; break; }
            int tcap[9]{};
            // Unrestricted tanyao DP permits all four pungs and the pair at one rank.
            for (int r = 1; r <= 7; ++r) tcap[r] = blocked ? cap[r] : 14;
            tanyao[s] = suit_dp<SuitMode::Standard>(sh, tcap, num_sets, discard).normal;
        }
        if (meld_count == 0) base_gates[s] = gates_cost_suit(sh);
        base_norm[s] = suits[s].normal.rows();
        base_dup[s] = suits[s].duplicate.rows();
        base_tan[s] = tanyao[s].rows();
        base_pinfu[s] = suits[s].pinfu.rows();
    }
    base_norm[3] = pung_dp(hand34 + 27, capacity.data() + 27, 7);
    base_out[3] = base_norm[3];
    const Rows base_winds = pung_dp(hand34 + 27, capacity.data() + 27, 4);
    const Rows base_dragons = pung_dp(hand34 + 31, capacity.data() + 31, 3);

    auto make_pinfu_honors = [&](const int h7[7]) -> Rows {
        Rows r = inf_rows();
        r.cost[0][0] = 0;
        for (int w = 0; w < 4; ++w) {
            if (w != seat_wind && w != round_wind) {
                r.cost[0][1] = miai_min(r.cost[0][1], miai_max(2 - h7[w], 0));
            }
        }
        return r;
    };
    base_pinfu[3] = make_pinfu_honors(hand34 + 27);

    const auto norm_comps = complements(base_norm);
    const auto out_comps = complements(base_out);
    const auto pinfu_comps = complements(base_pinfu);
    const MiaiArr<Rows, 3> suited_comp = {
        combine(base_norm[1], base_norm[2]),
        combine(base_norm[0], base_norm[2]),
        combine(base_norm[0], base_norm[1]),
    };
    const Rows suited_all_base = combine(base_norm[0], suited_comp[0]);
    const MiaiArr<Rows, 3> tan_comp = {
        combine(base_tan[1], base_tan[2]),
        combine(base_tan[0], base_tan[2]),
        combine(base_tan[0], base_tan[1]),
    };
    const Rows pinfu_suited_all = combine(combine(base_pinfu[0], base_pinfu[1]), base_pinfu[2]);
    const MiaiArr<Rows, 3> suited_wind_comp = {
        combine(suited_comp[0], base_winds),
        combine(suited_comp[1], base_winds),
        combine(suited_comp[2], base_winds),
    };

    // Precompute peikou dup_other_comp[g] (g=0..3).
    MiaiArr<Rows, 4> dup_other_comp{};
    for (int g = 0; g < 4; ++g) {
        dup_other_comp[g] = inf_rows();
        if (!peikou) continue;
        for (int s = 0; s < 3; ++s) {
            if (s == g || (is_3p && s == 0)) continue;
            int r0 = -1, r1 = -1;
            for (int q = 0; q < 4; ++q) {
                if (q != g && q != s) {
                    if (r0 < 0) r0 = q;
                    else r1 = q;
                }
            }
            const Rows cand = combine(base_dup[s], combine(base_norm[r0], base_norm[r1]));
            for (int n = 0; n <= 4; ++n) {
                dup_other_comp[g].cost[n][0] = miai_min(dup_other_comp[g].cost[n][0], cand.cost[n][0]);
                dup_other_comp[g].cost[n][1] = miai_min(dup_other_comp[g].cost[n][1], cand.cost[n][1]);
            }
        }
    }

    // Precompute base yakuhai honor rows (for suited edits).
    auto compute_yakuhai_honors = [&](const int h7[7], int& out_missing) -> Rows {
        if (yakuhai_held) {
            out_missing = 0;
            return pung_dp(h7, capacity.data() + 27, 7);
        }
        int best_t = yakuhai_targets[0];
        for (int tv : yakuhai_targets) {
            if (h7[tv - 27] > h7[best_t - 27]) best_t = tv;
        }
        const int idx = best_t - 27;
        out_missing = miai_max(3 - h7[idx], 0);
        int rh[7], rc[7];
        for (int r = 0; r < 7; ++r) {
            rh[r] = h7[r];
            rc[r] = capacity[27 + r];
        }
        rh[idx] = miai_max(rh[idx] - 3, 0);
        rc[idx] = miai_max(rc[idx] - 3, 0);
        return pung_dp(rh, rc, 7);
    };
    int base_yaku_missing = 0;
    const Rows base_yaku_honors = compute_yakuhai_honors(hand34 + 27, base_yaku_missing);
    const MiaiArr<Rows, 3> yaku_comp = {
        combine(suited_comp[0], base_yaku_honors),
        combine(suited_comp[1], base_yaku_honors),
        combine(suited_comp[2], base_yaku_honors),
    };
    const int free_y = yakuhai_held ? num_sets : miai_max(num_sets - 1, 0);

    // Precompute the 19 capacity-exact forced routes (0..6 sanshoku_doujun, 7..15 sanshoku_doukou, 16..18 ittsu).
    MiaiArr<EditCost<uint64_t>, 3> routes{};
    // All routes start with the same pair choices.
    // Each route updates only the tiles in its three disjoint groups.
    PairTail initial;
    for (int t = 0; t < 34; ++t) initial.reserve(t, hand34[t], capacity[t], 0, discard);
    for (int r = 0; r < 19; ++r) {
        const bool triple = r >= 7 && r < 16;
        const auto& declared = triple ? pung_target : low;
        int pending[3], n_pending = 0;
        for (int block = 0; block < 3; ++block) {
            const int start = (r < 7) ? (9 * block + r)
                            : triple ? (9 * block + r - 7)
                                     : (9 * (r - 16) + 3 * block);
            if (!miai_contains(declared, start)) {
                pending[n_pending++] = start;
            }
        }
        const int free_sets = num_sets - n_pending;
        if (free_sets < 0 || free_sets > 1) continue;

        PairTail base = initial;
        int rem_hand[34], rem_cap[34];
        miai_memcpy(rem_hand, hand34, sizeof(rem_hand));
        miai_memcpy(rem_cap, capacity.data(), sizeof(rem_cap));
        bool valid = true;
        const int count = triple ? 3 : 1;
        const int len = triple ? 1 : 3;
        for (int i = 0; i < n_pending && valid; ++i) {
            for (int t = pending[i]; t < pending[i] + len; ++t) {
                if (count > capacity[t]) {
                    valid = false;
                    break;
                }
                base.reserve(t, hand34[t], capacity[t], count, discard);
                rem_hand[t] = miai_max(hand34[t] - count, 0);
                rem_cap[t] -= count;
            }
        }
        if (!valid) continue;
        const int family = (r < 7) ? 10 : (r < 16) ? 11 : 9;
        auto& best = routes[family - 9];
        if (free_sets == 0) {
            base.finish(best, discard);
            continue;
        }
        // Reserving a meld cannot reduce the minimum pair cost.
        // Keep ties since their favorable tiles can differ.
        const int pair_floor = base.pairs[0] ? 0 : base.pairs[1] ? 1 : 2;
        const int lower_bound = base.missing + pair_floor;
        if (lower_bound > best.cost) continue;
        for (int t = 0; t < 34; ++t) {
            if (rem_cap[t] >= 3 && lower_bound + miai_max(3 - rem_hand[t], 0) <= best.cost) {
                PairTail pung = base;
                pung.reserve(t, rem_hand[t], rem_cap[t], 3, discard);
                pung.finish(best, discard);
            }
            if (t < 27 && t % 9 < 7 && rem_cap[t] && rem_cap[t + 1] && rem_cap[t + 2]) {
                const int miss = (rem_hand[t] == 0) + (rem_hand[t + 1] == 0) + (rem_hand[t + 2] == 0);
                if (lower_bound + miss > best.cost) continue;
                PairTail run = base;
                for (int u = t; u < t + 3; ++u) run.reserve(u, rem_hand[u], rem_cap[u], 1, discard);
                run.finish(best, discard);
            }
        }
    }

    // Whole-hand masks and meld eligibility flags for yakuman & shousangen.
    bool mask_term[34], mask_non_drg[34], mask_non_wind[34];
    for (int t = 0; t < 34; ++t) {
        mask_term[t] = is_terminal(t);
        mask_non_drg[t] = (t < 31);
        mask_non_wind[t] = (t < 27 || t >= 31);
    }
    int dragon_pungs = 0, wind_pungs = 0;
    for (int t = 27; t < 34; ++t) {
        if (t < 31) wind_pungs += pung_tiles[t] ? 1 : 0;
        else dragon_pungs += pung_tiles[t] ? 1 : 0;
    }
    bool honors_only_melds = true, term_melds_ok = !chi_any, green_melds_ok = true;
    for (int t = 0; t < 34; ++t) {
        if (exposed[t] > 0) {
            if (t < 27) honors_only_melds = false;
            if (!is_terminal(t)) term_melds_ok = false;
            if (!is_green(t)) green_melds_ok = false;
        }
    }
    auto green_cost = [&](const int h[34]) {
        constexpr int GREEN_TILES[6] = {19, 20, 21, 23, 25, 32};
        int best = INF;
        int gh[6], gc[6];
        for (int i = 0; i < 6; ++i) {
            gh[i] = h[GREEN_TILES[i]];
            gc[i] = capacity[GREEN_TILES[i]];
        }
        for (int r = 0; r <= num_sets; ++r) {
            if (r > gc[0] || r > gc[1] || r > gc[2]) break;
            const int miss = miai_max(r - gh[0], 0) + miai_max(r - gh[1], 0) + miai_max(r - gh[2], 0);
            int rgh[6], rgc[6];
            for (int i = 0; i < 6; ++i) {
                const int use = (i < 3) ? r : 0;
                rgh[i] = miai_max(gh[i] - use, 0);
                rgc[i] = gc[i] - use;
            }
            const int rem = PungCounts(rgh, rgc, 6).with_pair(num_sets - r);
            best = miai_min(best, miss + rem);
        }
        return best;
    };
    const int base_green = green_melds_ok ? green_cost(hand34) : INF;
    const int base_terminal = term_melds_ok
        ? PungCounts(hand34, capacity.data(), 34, mask_term).with_pair(num_sets) : INF;

    auto pair_cost_over = [&](const int h[34], const bool mask[34]) -> int {
        int best = -1;
        for (int t = 0; t < 34; ++t) {
            if (mask[t] && capacity[t] >= 2) {
                best = miai_max(best, miai_min(h[t], 2));
            }
        }
        return best >= 0 ? (2 - best) : INF;
    };

    // An edit changes at most one threshold count per eligible group.
    int distinct = 0, pairs = 0, orphan_types = 0, orphan_pairs = 0;
    bool all_orphans_available = true, orphan_pair_possible = false;
    // Count ranks with room for a kan and at least k copies in hand (k = 0..4).
    MiaiArr<int, 5> quad_counts{};
    for (int t = 0; t < 34; ++t) {
        if (meld_count == 0) {
            distinct += hand34[t] >= 1;
            pairs += hand34[t] >= 2;
            if (is_orphan(t)) {
                all_orphans_available &= capacity[t] >= 1;
                orphan_pair_possible |= capacity[t] >= 2;
                orphan_types += hand34[t] >= 1;
                orphan_pairs += hand34[t] >= 2;
            }
        }
        if (capacity[t] == 4) {
            for (int k = 0; k <= hand34[t]; ++k) ++quad_counts[k];
        }
    }

    // Evaluate all 16 families for one hand (delta == 0 -> seat, or single-tile edit at `tile`).
    auto eval_lane = [&](int tile, int delta) -> MiaiArr<int, NUM_DISTANCE_FAMILIES> {
        MiaiArr<int, NUM_DISTANCE_FAMILIES> out{};
        out.fill(INF);

        int h[34];
        miai_memcpy(h, hand34, sizeof(h));
        if (delta != 0) h[tile] += delta;
        const int g = (delta == 0) ? 3 : group_of(tile);

        const int threshold = miai_max(h[tile], hand34[tile]);
        const int distinct_delta = threshold == 1 ? delta : 0;
        const int pair_delta = threshold == 2 ? delta : 0;
        const int rank = tile % 9;
        const bool manzu = is_3p && g == 0;
        const Rows local_norm = g < 3
            ? (manzu ? pung_dp(h, capacity.data(), 9) : suits[g].normal.rows(rank, delta))
            : (delta == 0 ? base_norm[3] : pung_dp(h + 27, capacity.data() + 27, 7));
        const Rows local_winds = (delta == 0 || g < 3 || tile >= 31)
            ? base_winds
            : pung_dp(h + 27, capacity.data() + 27, 4);
        const Rows local_dragons = (delta == 0 || tile < 31)
            ? base_dragons
            : pung_dp(h + 31, capacity.data() + 31, 3);

        // 0. Standard
        out[0] = complete(local_norm, norm_comps[g], num_sets);

        // 1. Chiitoi
        if (meld_count == 0) {
            out[1] = 7 - (pairs + pair_delta) + miai_max(7 - (distinct + distinct_delta), 0);
        }

        // 2. Tanyao
        if (tanyao_allowed) {
            if (g < 3) {
                const Rows local_tan = manzu ? base_tan[0] : tanyao[g].rows(rank, delta);
                out[2] = complete(local_tan, tan_comp[g], num_sets);
            } else {
                out[2] = complete(base_tan[0], tan_comp[0], num_sets);
            }
        }

        // 3. Yakuhai
        if (yakuhai_held || num_sets > 0) {
            if (g < 3) {
                out[3] = miai_min(base_yaku_missing + complete(local_norm, yaku_comp[g], free_y), INF);
            } else {
                int y_miss = 0;
                const Rows y_hon = (delta == 0) ? base_yaku_honors : compute_yakuhai_honors(h + 27, y_miss);
                if (delta == 0) y_miss = base_yaku_missing;
                out[3] = miai_min(y_miss + complete(suited_all_base, y_hon, free_y), INF);
            }
        }

        // 4. Pinfu
        if (meld_count == 0) {
            if (g < 3) {
                const Rows local_pf = manzu ? manzu_pinfu(h) : suits[g].pinfu.rows(rank, delta);
                out[4] = complete(local_pf, pinfu_comps[g], 4);
            } else {
                const Rows pf_h = (delta == 0) ? base_pinfu[3] : make_pinfu_honors(h + 27);
                out[4] = miai_min(pinfu_suited_all.cost[4][1], pinfu_suited_all.cost[4][0] + pf_h.cost[0][1]);
            }
        }

        // 5. Honitsu & 6. Chinitsu
        {
            const Rows& hon_r = (g == 3) ? local_norm : base_norm[3];
            for (int s = 0; s < 3; ++s) {
                const Rows& sr = (g == s) ? local_norm : base_norm[s];
                if (flush_allowed[s]) out[5] = miai_min(out[5], complete(sr, hon_r, num_sets));
                if (pure_flush_allowed[s]) out[6] = miai_min(out[6], sr.cost[num_sets][1]);
            }
        }

        // Shared capacity-exact all-pung + pair cost (used by toitoi, sanankou, suuankou).
        const PungCounts pungs(h, capacity.data(), 34);
        const int pure_cost = pungs.with_pair(num_sets);

        // 7. Toitoi
        if (toitoi_allowed) out[7] = pure_cost;

        // 8. Outside
        if (outside_allowed) {
            const Rows local_out = (g < 3)
                ? capped_outside_suit_dp(h + 9 * g, capacity.data() + 9 * g)
                : local_norm;
            out[8] = complete(local_out, out_comps[g], num_sets);
        }

        // 9. Ittsu, 10. Sanshoku doujun, 11. Sanshoku doukou
        for (int i = 0; i < 3; ++i) out[9 + i] = routes[i].edited(tile, delta);

        // 12. Peikou
        if (peikou) {
            int best_pk = complete(local_norm, dup_other_comp[g], num_sets);
            if (g < 3) {
                const Rows local_dup = suits[g].duplicate.rows(rank, delta);
                best_pk = miai_min(best_pk, complete(local_dup, norm_comps[g], num_sets));
            }
            out[12] = best_pk;
        }

        // 13. Sanankou
        {
            int best_sa = INF;
            if (num_sets + closed_kan_count >= 3) best_sa = miai_min(best_sa, pure_cost);
            if (closed && num_sets >= 1 && (num_sets - 1 + closed_kan_count) >= 3) {
                const int k_rem = num_sets - 1;
                for (int s = (is_3p ? 1 : 0); s < 3; ++s) {
                    for (int start = 0; start < 7; ++start) {
                        const int t0 = 9 * s + start;
                        if (capacity[t0] < 1 || capacity[t0 + 1] < 1 || capacity[t0 + 2] < 1) continue;
                        const int miss = (h[t0] == 0 ? 1 : 0) + (h[t0 + 1] == 0 ? 1 : 0) + (h[t0 + 2] == 0 ? 1 : 0);
                        // In a closed hand, each available suited rank has capacity 4.
                        // Reserving one copy still leaves room for a pung.
                        PungCounts rem = pungs;
                        for (int off = 0; off < 3; ++off) {
                            const int copies = h[t0 + off];
                            rem.c1 -= (copies == 1);
                            rem.c2 -= (copies == 2);
                            rem.c3 -= (copies == 3);
                        }
                        const int rem_cost = rem.with_pair(k_rem);
                        best_sa = miai_min(best_sa, miai_min(miss + rem_cost, INF));
                    }
                }
            }
            out[13] = best_sa;
        }

        // 14. Shousangen
        {
            const int free_s = num_sets - (2 - dragon_pungs);
            if (dragon_pungs <= 2 && free_s >= 0) {
                int pn[3], prn[3], sum_pn = 0;
                for (int d = 0; d < 3; ++d) {
                    const int dt = 31 + d;
                    pn[d] = pung_tiles[dt] ? 0 : miai_max(3 - h[dt], 0);
                    prn[d] = pung_tiles[dt] ? INF : miai_max(2 - h[dt], 0);
                    sum_pn += pn[d];
                }
                int d_cost = INF;
                for (int d = 0; d < 3; ++d) d_cost = miai_min(d_cost, sum_pn - pn[d] + prn[d]);
                int r_cost = INF;
                for (int take = 0; take <= free_s; ++take) {
                    const int c = (g < 3)
                        ? (local_norm.cost[take][0] + suited_wind_comp[g].cost[free_s - take][0])
                        : (suited_all_base.cost[take][0] + local_winds.cost[free_s - take][0]);
                    r_cost = miai_min(r_cost, c);
                }
                out[14] = miai_min(d_cost + r_cost, INF);
            }
        }

        // 15. Unified Yakuman (minimum over all 9 structural yakuman).
        {
            int yk = INF;

            // 15.1 Kokushi musou (respecting owned-copy capacity such as Sanma kita)
            if (meld_count == 0 && all_orphans_available && orphan_pair_possible) {
                const int types = orphan_types + (is_orphan(tile) ? distinct_delta : 0);
                const int heads = orphan_pairs + (is_orphan(tile) ? pair_delta : 0);
                yk = miai_min(yk, 14 - types - (heads > 0));
            }

            // 15.2 Suuankou
            if (closed) yk = miai_min(yk, pure_cost);

            // 15.3 Daisangen
            {
                const int free_d = num_sets - (3 - dragon_pungs);
                if (free_d == 0 || free_d == 1) {
                    int drg_miss = 0;
                    for (int d = 0; d < 3; ++d) {
                        if (!pung_tiles[31 + d]) drg_miss += miai_max(3 - h[31 + d], 0);
                    }
                    if (free_d == 0) {
                        yk = miai_min(yk, drg_miss + pair_cost_over(h, mask_non_drg));
                    } else {
                        const int rest1 = (g < 3)
                            ? complete(local_norm, suited_wind_comp[g], 1)
                            : complete(suited_all_base, local_winds, 1);
                        yk = miai_min(yk, drg_miss + rest1);
                    }
                }
            }

            // 15.4 Suushiihou (daisuushii & shousuushii)
            {
                int wpn[4], wprn[4], sum_wpn = 0;
                for (int w = 0; w < 4; ++w) {
                    const int wt = 27 + w;
                    wpn[w] = pung_tiles[wt] ? 0 : miai_max(3 - h[wt], 0);
                    wprn[w] = pung_tiles[wt] ? INF : miai_max(2 - h[wt], 0);
                    sum_wpn += wpn[w];
                }
                if (num_sets - (4 - wind_pungs) == 0) {
                    yk = miai_min(yk, sum_wpn + pair_cost_over(h, mask_non_wind));
                }
                const int free_sw = num_sets - (3 - wind_pungs);
                if (wind_pungs <= 3 && (free_sw == 0 || free_sw == 1)) {
                    int small_w = INF;
                    for (int w = 0; w < 4; ++w) small_w = miai_min(small_w, sum_wpn - wpn[w] + wprn[w]);
                    if (free_sw == 0) {
                        yk = miai_min(yk, small_w);
                    } else {
                        int non_w_1 = local_dragons.cost[1][0];
                        for (int s = 0; s < 3; ++s) {
                            non_w_1 = miai_min(non_w_1, (g == s ? local_norm : base_norm[s]).cost[1][0]);
                        }
                        yk = miai_min(yk, small_w + non_w_1);
                    }
                }
            }

            // 15.5 Tsuuiisou (standard + 7 honor pairs)
            if (honors_only_melds) {
                const Rows& honors = g == 3 ? local_norm : base_norm[3];
                yk = miai_min(yk, honors.cost[num_sets][1]);
                if (meld_count == 0) {
                    int h7p = 0;
                    for (int t = 27; t < 34; ++t) h7p += miai_max(2 - h[t], 0);
                    yk = miai_min(yk, h7p);
                }
            }

            // 15.6 Chinroutou
            if (term_melds_ok) {
                const int terminals = delta != 0 && is_terminal(tile)
                    ? PungCounts(h, capacity.data(), 34, mask_term).with_pair(num_sets) : base_terminal;
                yk = miai_min(yk, terminals);
            }

            // 15.7 Ryuuiisou
            if (green_melds_ok) {
                const int green = delta != 0 && is_green(tile) ? green_cost(h) : base_green;
                yk = miai_min(yk, green);
            }

            // 15.8 Chuuren poutou
            if (meld_count == 0) {
                for (int s = (is_3p ? 1 : 0); s < 3; ++s) {
                    const int gc = (delta != 0 && g == s) ? gates_cost_suit(h + 9 * s) : base_gates[s];
                    yk = miai_min(yk, gc);
                }
            }

            // 15.9 Suukantsu (no chi)
            if (!chi_any && quad_counts[0] > num_sets) {
                int kakan_miss = 0;
                for (int m = 0; m < meld_count; ++m) {
                    if (pon_mask[m]) kakan_miss += miai_max(1 - h[pon_target[m]], 0);
                }
                auto counts = quad_counts;
                if (delta != 0 && capacity[tile] == 4) counts[threshold] += delta;
                int saved = (counts[1] > num_sets) + (counts[2] > num_sets);
                for (int k = 1; k <= 4; ++k) saved += miai_min(counts[k], num_sets);
                yk = miai_min(yk, kakan_miss + 4 * num_sets + 2 - saved);
            }

            out[15] = miai_min(yk, INF);
        }

        for (int& v : out) v = miai_min(v, INF);
        return out;
    };

    auto encode_cat = [&](int v) -> int8_t {
        if (v >= INF) return DISTANCE_UNREACHABLE;
        return static_cast<int8_t>(kind * 9 + miai_min(v, 8));
    };

    PrivateDistanceResult out{};
    const auto seat_raw = eval_lane(0, 0);
    for (int f = 0; f < NUM_DISTANCE_FAMILIES; ++f) {
        out.seat_yaku[f] = encode_cat(seat_raw[f]);
    }

    const int delta = kind ? -1 : 1;
    for (int t = 0; t < 34; ++t) {
        if (is_3p && t >= 1 && t <= 7) {
            out.tile_struct[t].fill(-1);
            continue;
        }
        const bool possible = kind ? (hand34[t] > 0) : (hand34[t] + owned[t] < 4);
        if (!possible) {
            out.tile_struct[t].fill(-1);
            continue;
        }
        const auto tile_raw = eval_lane(t, delta);
        for (int f = 0; f < NUM_DISTANCE_FAMILIES; ++f) {
            out.tile_struct[t][f] = encode_cat(tile_raw[f]);
        }
    }

    out.waits_current = compute_wait_mask_capped(hand34, owned.data(), is_3p);
    for (int t = 0; t < 34; ++t) {
        if (hand34[t] > 0 && !(is_3p && t >= 1 && t <= 7)) {
            int cand[34];
            for (int ci = 0; ci < 34; ++ci) cand[ci] = hand34[ci];
            --cand[t];
            out.waits_after_discard[t] = compute_wait_mask_capped(cand, owned.data(), is_3p);
        } else {
            out.waits_after_discard[t] = out.waits_current;
        }
    }
    return out;
}

}  // namespace miai_native
