#pragma once
#ifndef IMMORTAL_TYPES_DEFINED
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


// Complete Tenhou 4P Exact Agari Scoring Engine (zero heap allocation, GPU-native).
// Handles all 37 regular yaku + 13 yakuman, exact Tenhou fu rules (incl. 4-fu double wind pair,
// open pinfu 30 fu, pinfu tsumo 20 fu, chiitoi 25 fu, winning_tile_makes_minkou ambiguity),
// and exact 100-pt rounded Ron / Tsumo payments.

struct AgariInput {
    uint8_t tiles[34];      // Concealed tiles INCLUDING winning_tile (3n+2)
    uint8_t chis[4];        // Lowest tile of each open chi (0..24)
    uint8_t pons[4];        // Tile of each open pon (0..33)
    uint8_t minkans[4];     // Tile of each open kan (daiminkan / kakan) (0..33)
    uint8_t ankans[4];      // Tile of each closed kan (0..33)
    uint8_t n_chi;
    uint8_t n_pon;
    uint8_t n_minkan;
    uint8_t n_ankan;
    uint8_t bakaze;         // 27..30 (E/S/W/N)
    uint8_t jikaze;         // 27..30
    uint8_t winning_tile;   // 0..33 (de-akaized)
    uint8_t is_ron;         // 1 = ron, 0 = tsumo
    uint8_t is_oya;         // 1 = dealer, 0 = non-dealer
    uint8_t additional_han; // Situational yaku: riichi(1/2) + ippatsu + menzen_tsumo + rinshan + chankan + haitei/houtei
    uint8_t dora_count;     // dora + akadora + uradora
    uint8_t extra_yakuman;  // tenhou / chiihou (0 or 1)
};

struct AgariResult {
    uint8_t valid;          // 1 if valid agari with >= 1 yaku (or yakuman), else 0
    uint8_t han;            // Total han (0 if yakuman > 0)
    uint8_t fu;             // Fu (0 if han >= 5 or yakuman > 0)
    uint8_t yakuman;        // Number of stacked yakuman (Tenhou: single per yakuman)
    int32_t base_points;    // Basic points (e.g., 2000 for mangan, 8000 for yakuman)
    int32_t ron_pay;        // Total payment on ron (excl. honba)
    int32_t tsumo_oya_pay;  // Dealer payment on ko tsumo (0 if winner is oya)
    int32_t tsumo_ko_pay;   // Non-dealer payment on tsumo (each ko pays this; if oya, all 3 pay this)
};

__device__ __forceinline__ bool is_yaokyuu_tile(uint8_t t) {
    if (t >= 27) return true;
    uint8_t n = t % 9;
    return (n == 0 || n == 8);
}

__device__ __forceinline__ bool is_green_tile(uint8_t t) {
    // 2s=19, 3s=20, 4s=21, 6s=23, 8s=25, Hatsu=32
    return (t == 19 || t == 20 || t == 21 || t == 23 || t == 25 || t == 32);
}

__device__ __forceinline__ int32_t ceil100(int32_t x) {
    return ((x + 99) / 100) * 100;
}

__device__ __forceinline__ void fill_payments(AgariResult& r, uint8_t is_oya) {
    int32_t bp = 0;
    if (r.yakuman > 0) {
        bp = 8000 * (int32_t)r.yakuman;
    } else if (r.han >= 13) {
        bp = 8000;
    } else if (r.han >= 11) {
        bp = 6000;
    } else if (r.han >= 8) {
        bp = 4000;
    } else if (r.han >= 6) {
        bp = 3000;
    } else if (r.han >= 5 || (r.han == 4 && r.fu >= 40) || (r.han == 3 && r.fu >= 70)) {
        bp = 2000;
    } else {
        bp = (int32_t)r.fu * (1 << (2 + r.han));
        if (bp > 2000) bp = 2000;
    }
    r.base_points = bp;
    if (is_oya) {
        r.ron_pay = ceil100(bp * 6);
        r.tsumo_ko_pay = ceil100(bp * 2);
        r.tsumo_oya_pay = 0;
    } else {
        r.ron_pay = ceil100(bp * 4);
        r.tsumo_ko_pay = ceil100(bp);
        r.tsumo_oya_pay = ceil100(bp * 2);
    }
}

// Single-suit decomposition result (at most 4 distinct decompositions for any <=14-tile suit)
struct SuitDecomp {
    int8_t  pair;        // -1 if none, else 0..8
    uint8_t kotsu[4];    // local tile 0..8
    uint8_t shuntsu[4];  // local lowest tile 0..6
    uint8_t n_k;
    uint8_t n_s;
};

// Enumerate all meld-only decompositions of c[0..8] using explicit small stack (no recursion).
__device__ __noinline__ void peel_suit_melds(
    const uint8_t c_in[9], int8_t pair_tile, SuitDecomp out[8], int& out_n) {
    // At most 4 melds in a suit -> max depth 4, at most 2 choices per step (triplet vs run) -> stack size 16 suffices.
    struct Frame {
        uint8_t c[9];
        uint8_t k[4];
        uint8_t s[4];
        uint8_t nk;
        uint8_t ns;
        uint8_t pos;
    };
    Frame stk[16];
    int top = 0;
    for (int i = 0; i < 9; ++i) stk[0].c[i] = c_in[i];
    stk[0].nk = 0;
    stk[0].ns = 0;
    stk[0].pos = 0;
    top = 1;

    while (top > 0) {
        Frame f = stk[--top];
        while (f.pos < 9 && f.c[f.pos] == 0) ++f.pos;
        if (f.pos == 9) {
            if (out_n < 8) {
                SuitDecomp& d = out[out_n++];
                d.pair = pair_tile;
                d.n_k = f.nk;
                d.n_s = f.ns;
                for (int i = 0; i < f.nk; ++i) d.kotsu[i] = f.k[i];
                for (int i = 0; i < f.ns; ++i) d.shuntsu[i] = f.s[i];
            }
            continue;
        }
        int p = f.pos;
        // Branch 1: Take a triplet at p (if c[p] >= 3)
        if (f.c[p] >= 3 && f.nk + f.ns < 4) {
            Frame f1 = f;
            f1.c[p] -= 3;
            f1.k[f1.nk++] = (uint8_t)p;
            if (top < 16) stk[top++] = f1;
        }
        // Branch 2: Take a run (p, p+1, p+2) 鈥?ONLY if we take at least one run starting at p.
        // To avoid duplicate decompositions (e.g., taking triplet then run vs run then triplet at same p),
        // notice that if we take a run here, we consume ALL remaining runs needed so we NEVER take a triplet at p later!
        // Specifically: if c[p] == 4, we could do 1 triplet + 1 run (covered by Branch 1 -> next pop has c[p]==1 -> takes 1 run)
        // OR 4 runs (impossible for <=14 tiles? Actually 4 runs = 12 tiles! Still valid if c[p]==4,c[p+1]>=4,c[p+2]>=4).
        // So in Branch 2 we force consuming ALL c[p] copies via runs at p! That guarantees uniqueness!
        uint8_t cnt = f.c[p];
        if (p <= 6 && f.c[p + 1] >= cnt && f.c[p + 2] >= cnt && f.nk + f.ns + cnt <= 4) {
            Frame f2 = f;
            f2.c[p] = 0;
            f2.c[p + 1] -= cnt;
            f2.c[p + 2] -= cnt;
            for (int r = 0; r < cnt; ++r) f2.s[f2.ns++] = (uint8_t)p;
            f2.pos = p + 1;
            if (top < 16) stk[top++] = f2;
        }
    }
}

__device__ __forceinline__ int decompose_numbered_suit(
    const uint8_t c[9], SuitDecomp out[8]) {
    int sum = 0;
    for (int i = 0; i < 9; ++i) sum += c[i];
    int mod = sum % 3;
    if (mod == 1) return 0;
    int out_n = 0;
    if (mod == 0) {
        peel_suit_melds(c, -1, out, out_n);
    } else {
        uint8_t tmp[9];
        for (int i = 0; i < 9; ++i) tmp[i] = c[i];
        for (int p = 0; p < 9; ++p) {
            if (tmp[p] >= 2) {
                tmp[p] -= 2;
                peel_suit_melds(tmp, (int8_t)p, out, out_n);
                tmp[p] += 2;
            }
        }
    }
    return out_n;
}

__device__ __forceinline__ bool decompose_honors(
    const uint8_t c[7], SuitDecomp& out) {
    out.pair = -1;
    out.n_k = 0;
    out.n_s = 0;
    for (int i = 0; i < 7; ++i) {
        if (c[i] == 0) continue;
        if (c[i] == 2) {
            if (out.pair >= 0) return false;
            out.pair = (int8_t)(27 + i);
        } else if (c[i] == 3) {
            if (out.n_k >= 4) return false;
            out.kotsu[out.n_k++] = (uint8_t)(27 + i);
        } else {
            return false;
        }
    }
    return true;
}

// Compare two (yakuman, han, fu) tuples; returns true if a > b.
__device__ __forceinline__ bool better_agari(
    uint8_t y1, uint8_t h1, uint8_t f1, uint8_t y2, uint8_t h2, uint8_t f2) {
    if (y1 != y2) return y1 > y2;
    if (y1 > 0) return false;
    if (h1 != h2) return h1 > h2;
    return f1 > f2;
}

__device__ __noinline__ void eval_standard_decomp(
    const AgariInput& in,
    bool is_menzen,
    uint8_t pair_tile,
    const uint8_t menzen_kotsu[4], uint8_t n_mk,
    const uint8_t menzen_shuntsu[4], uint8_t n_ms,
    bool& best_valid, uint8_t& best_y, uint8_t& best_h, uint8_t& best_f) {

    // 1. winning_tile_makes_minkou (exact match to libriichi DivWorker)
    bool wt_makes_minkou = false;
    if (in.is_ron) {
        bool in_mk = false;
        for (int i = 0; i < n_mk; ++i) if (menzen_kotsu[i] == in.winning_tile) in_mk = true;
        if (in_mk) {
            if (in.winning_tile >= 27) {
                wt_makes_minkou = true;
            } else {
                uint8_t kind = in.winning_tile / 9;
                uint8_t num = in.winning_tile % 9;
                uint8_t low = kind * 9 + (num >= 2 ? num - 2 : 0);
                uint8_t high = kind * 9 + (num < 6 ? num : 6);
                bool covered = false;
                for (int i = 0; i < n_ms; ++i) {
                    if (menzen_shuntsu[i] >= low && menzen_shuntsu[i] <= high) {
                        covered = true;
                        break;
                    }
                }
                wt_makes_minkou = !covered;
            }
        }
    }

    // Collect all kotsu+kantsu and all shuntsu
    uint8_t all_k[4];
    uint8_t n_ak = 0;
    for (int i = 0; i < n_mk; ++i) all_k[n_ak++] = menzen_kotsu[i];
    for (int i = 0; i < in.n_pon; ++i) all_k[n_ak++] = in.pons[i];
    for (int i = 0; i < in.n_minkan; ++i) all_k[n_ak++] = in.minkans[i];
    for (int i = 0; i < in.n_ankan; ++i) all_k[n_ak++] = in.ankans[i];

    uint8_t all_s[4];
    uint8_t n_as = 0;
    for (int i = 0; i < n_ms; ++i) all_s[n_as++] = menzen_shuntsu[i];
    for (int i = 0; i < in.n_chi; ++i) all_s[n_as++] = in.chis[i];

    uint8_t han = 0;
    uint8_t yakuman = in.extra_yakuman;

    // Pinfu
    bool has_pinfu = false;
    if (n_ms == 4 && pair_tile < 31 && pair_tile != in.bakaze && pair_tile != in.jikaze) {
        for (int i = 0; i < 4; ++i) {
            uint8_t s = menzen_shuntsu[i];
            uint8_t num = s % 9 + 1;
            if ((num <= 6 && s == in.winning_tile) || (num >= 2 && s + 2 == in.winning_tile)) {
                has_pinfu = true;
                break;
            }
        }
    }
    if (has_pinfu) han += 1;

    // Iipeikou / Ryanpeikou (menzen only)
    if (is_menzen && n_ms >= 2) {
        // Count identical shuntsu pairs in menzen_shuntsu (sorted per suit already, or count directly)
        int pair_runs = 0;
        uint8_t used = 0;
        for (int i = 0; i < n_ms; ++i) {
            if (used & (1 << i)) continue;
            for (int j = i + 1; j < n_ms; ++j) {
                if (!(used & (1 << j)) && menzen_shuntsu[i] == menzen_shuntsu[j]) {
                    used |= (1 << i) | (1 << j);
                    pair_runs++;
                    break;
                }
            }
        }
        if (pair_runs == 2) han += 3;      // Ryanpeikou
        else if (pair_runs == 1) han += 1; // Iipeikou
    }

    // Chuuren Poutou (menzen, 0 ankans, 1 suit, 1112345678999 + any tile in same suit)
    if (is_menzen && in.n_ankan == 0) {
        for (int suit = 0; suit < 3; ++suit) {
            int base = suit * 9;
            int tot = 0;
            bool ok = (in.tiles[base] >= 3 && in.tiles[base + 8] >= 3);
            if (ok) {
                tot = in.tiles[base] + in.tiles[base + 8];
                for (int j = 1; j <= 7; ++j) {
                    if (in.tiles[base + j] == 0) { ok = false; break; }
                    tot += in.tiles[base + j];
                }
                if (ok && tot == 14) {
                    yakuman += 1;
                    break;
                }
            }
        }
    }

    // Tanyao
    bool has_tanyao = !is_yaokyuu_tile(pair_tile);
    if (has_tanyao) {
        for (int i = 0; i < n_ak; ++i) if (is_yaokyuu_tile(all_k[i])) { has_tanyao = false; break; }
    }
    if (has_tanyao) {
        for (int i = 0; i < n_as; ++i) {
            uint8_t n = all_s[i] % 9;
            if (n == 0 || n == 6) { has_tanyao = false; break; }
        }
    }
    if (has_tanyao) han += 1;

    // Toitoi
    bool has_toitoi = (n_as == 0);
    if (has_toitoi) han += 2;

    // Tsuuiisou / Honitsu / Chinitsu
    int suit_mask = 0;
    bool has_honor = false;
    auto mark_tile = [&](uint8_t t) {
        if (t >= 27) has_honor = true;
        else suit_mask |= (1 << (t / 9));
    };
    mark_tile(pair_tile);
    for (int i = 0; i < n_ak; ++i) mark_tile(all_k[i]);
    for (int i = 0; i < n_as; ++i) mark_tile(all_s[i]);
    if (suit_mask == 0) {
        yakuman += 1; // Tsuuiisou
    } else if ((suit_mask & (suit_mask - 1)) == 0) {
        han += (has_honor ? 2 : 5) + (is_menzen ? 1 : 0);
    }

    // Ittsuu (Ikkitsuukan)
    if (n_as >= 3) {
        uint8_t ittsuu[3] = {0, 0, 0};
        for (int i = 0; i < n_as; ++i) {
            uint8_t k = all_s[i] / 9;
            uint8_t n = all_s[i] % 9;
            if (n == 0) ittsuu[k] |= 1;
            else if (n == 3) ittsuu[k] |= 2;
            else if (n == 6) ittsuu[k] |= 4;
        }
        if (ittsuu[0] == 7 || ittsuu[1] == 7 || ittsuu[2] == 7) {
            han += is_menzen ? 2 : 1;
        }
    }

    // Sanshoku Doujun / Sanshoku Doukou
    bool has_sdj = false;
    if (n_as >= 3) {
        uint8_t sc[9] = {0};
        for (int i = 0; i < n_as; ++i) sc[all_s[i] % 9] |= (1 << (all_s[i] / 9));
        for (int i = 0; i < 7; ++i) if (sc[i] == 7) { has_sdj = true; break; }
    }
    if (has_sdj) {
        han += is_menzen ? 2 : 1;
    } else if (n_ak >= 3) {
        uint8_t kc[9] = {0};
        for (int i = 0; i < n_ak; ++i) {
            if (all_k[i] < 27) kc[all_k[i] % 9] |= (1 << (all_k[i] / 9));
        }
        for (int i = 0; i < 9; ++i) if (kc[i] == 7) { han += 2; break; }
    }

    // Sanankou / Suuankou
    int ankou_cnt = (int)in.n_ankan + (int)n_mk - (wt_makes_minkou ? 1 : 0);
    if (ankou_cnt == 4) yakuman += 1;
    else if (ankou_cnt == 3) han += 2;

    // Sankantsu / Suukantsu
    int kan_cnt = (int)in.n_ankan + (int)in.n_minkan;
    if (kan_cnt == 4) yakuman += 1;
    else if (kan_cnt == 3) han += 2;

    // Ryuuiisou
    bool ryuu = is_green_tile(pair_tile);
    if (ryuu) {
        for (int i = 0; i < n_ak; ++i) if (!is_green_tile(all_k[i])) { ryuu = false; break; }
    }
    if (ryuu) {
        for (int i = 0; i < n_as; ++i) if (all_s[i] != 19) { ryuu = false; break; } // only 234s
    }
    if (ryuu) yakuman += 1;

    // Yakuhai, Sangen, Suushii, Chanta, Junchan, Honroutou, Chinroutou
    if (!has_tanyao) {
        uint8_t hmask = 0;
        for (int i = 0; i < n_ak; ++i) {
            if (all_k[i] >= 27) hmask |= (1 << (all_k[i] - 27));
        }
        if (hmask & (1 << (in.bakaze - 27))) han += 1;
        if (hmask & (1 << (in.jikaze - 27))) han += 1;
        int dragons = ((hmask >> 4) & 1) + ((hmask >> 5) & 1) + ((hmask >> 6) & 1);
        if (dragons > 0) {
            han += (uint8_t)dragons;
            if (dragons == 3) yakuman += 1; // Daisangen
            else if (dragons == 2 && pair_tile >= 31) han += 2; // Shousangen
        }
        int winds = ((hmask >> 0) & 1) + ((hmask >> 1) & 1) + ((hmask >> 2) & 1) + ((hmask >> 3) & 1);
        if (winds == 4) yakuman += 1; // Daisuushii
        else if (winds == 3 && pair_tile >= 27 && pair_tile <= 30) yakuman += 1; // Shousuushii

        // Terminal/honor check for Chanta/Junchan/Honroutou/Chinroutou
        bool all_k_yao = is_yaokyuu_tile(pair_tile);
        bool any_j = (pair_tile >= 27);
        if (all_k_yao) {
            for (int i = 0; i < n_ak; ++i) {
                if (!is_yaokyuu_tile(all_k[i])) { all_k_yao = false; break; }
                if (all_k[i] >= 27) any_j = true;
            }
        }
        if (all_k_yao) {
            if (has_toitoi) {
                if (any_j) han += 2;    // Honroutou
                else yakuman += 1;      // Chinroutou
            } else {
                bool all_s_yao = true;
                for (int i = 0; i < n_as; ++i) {
                    uint8_t n = all_s[i] % 9;
                    if (n != 0 && n != 6) { all_s_yao = false; break; }
                }
                if (all_s_yao) {
                    han += (any_j ? 1 : 2) + (is_menzen ? 1 : 0); // Chanta / Junchan
                }
            }
        }
    }

    uint8_t total_han = han + in.additional_han;
    if (yakuman == 0 && total_han == 0) return; // No yaku!

    uint8_t final_han = (yakuman > 0) ? 0 : (total_han + in.dora_count);
    uint8_t fu = 0;
    if (yakuman == 0 && final_han < 5) {
        // Exact Tenhou fu calculation
        int f = 20;
        for (int i = 0; i < n_mk; ++i) {
            bool is_minkou = wt_makes_minkou && (menzen_kotsu[i] == in.winning_tile);
            bool yao = is_yaokyuu_tile(menzen_kotsu[i]);
            if (!is_minkou) f += yao ? 8 : 4;
            else f += yao ? 4 : 2;
        }
        for (int i = 0; i < in.n_pon; ++i) f += is_yaokyuu_tile(in.pons[i]) ? 4 : 2;
        for (int i = 0; i < in.n_ankan; ++i) f += is_yaokyuu_tile(in.ankans[i]) ? 32 : 16;
        for (int i = 0; i < in.n_minkan; ++i) f += is_yaokyuu_tile(in.minkans[i]) ? 16 : 8;

        if (pair_tile >= 31) {
            f += 2;
        } else {
            if (pair_tile == in.bakaze) f += 2;
            if (pair_tile == in.jikaze) f += 2; // Double wind = 4 fu (Tenhou)
        }

        if (f == 20) {
            if (!is_menzen) fu = 30;
            else if (has_pinfu) fu = in.is_ron ? 30 : 20;
            else fu = in.is_ron ? 40 : 30;
        } else {
            if (!in.is_ron) f += 2;
            else if (is_menzen) f += 10;

            if (!wt_makes_minkou) {
                if (pair_tile == in.winning_tile) {
                    f += 2; // tanki
                } else {
                    bool kp = false;
                    for (int i = 0; i < n_ms; ++i) {
                        uint8_t s = menzen_shuntsu[i];
                        if (s + 1 == in.winning_tile ||
                            (s % 9 == 0 && s + 2 == in.winning_tile) ||
                            (s % 9 == 6 && s == in.winning_tile)) {
                            kp = true;
                            break;
                        }
                    }
                    if (kp) f += 2;
                }
            }
            fu = (uint8_t)(((f - 1) / 10 + 1) * 10);
        }
    }

    if (!best_valid || better_agari(yakuman, final_han, fu, best_y, best_h, best_f)) {
        best_valid = true;
        best_y = yakuman;
        best_h = final_han;
        best_f = fu;
    }
}

__device__ __noinline__ AgariResult calc_agari(const AgariInput& in) {
    AgariResult res;
    res.valid = 0; res.han = 0; res.fu = 0; res.yakuman = 0;
    res.base_points = 0; res.ron_pay = 0; res.tsumo_oya_pay = 0; res.tsumo_ko_pay = 0;

    bool is_menzen = (in.n_chi == 0 && in.n_pon == 0 && in.n_minkan == 0);
    bool best_valid = false;
    uint8_t best_y = 0, best_h = 0, best_f = 0;

    // 1. Kokushi Musou
    if (is_menzen && in.n_ankan == 0) {
        const int YAO[13] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
        int kinds = 0, pairs = 0;
        for (int i = 0; i < 13; ++i) {
            uint8_t c = in.tiles[YAO[i]];
            if (c > 0) kinds++;
            if (c == 2) pairs++;
        }
        if (kinds == 13 && pairs == 1) {
            res.valid = 1;
            res.yakuman = 1 + in.extra_yakuman;
            fill_payments(res, in.is_oya);
            return res;
        }
    }

    // 2. Chiitoitsu (check alongside standard because Ryanpeikou beats Chiitoitsu!)
    if (is_menzen && in.n_ankan == 0) {
        int pairs = 0;
        uint8_t p_tiles[7];
        for (int i = 0; i < 34; ++i) {
            if (in.tiles[i] == 2) {
                if (pairs < 7) p_tiles[pairs] = (uint8_t)i;
                pairs++;
            }
        }
        if (pairs == 7) {
            uint8_t han = 2; // Chiitoitsu
            uint8_t yakuman = in.extra_yakuman;
            bool tanyao = true, all_yao = true, has_h = false;
            int smask = 0;
            for (int i = 0; i < 7; ++i) {
                uint8_t t = p_tiles[i];
                if (is_yaokyuu_tile(t)) tanyao = false;
                else all_yao = false;
                if (t >= 27) has_h = true;
                else smask |= (1 << (t / 9));
            }
            if (tanyao) han += 1;
            if (smask == 0) yakuman += 1; // Tsuuiisou
            else if ((smask & (smask - 1)) == 0) han += (has_h ? 3 : 6); // Menzen Honitsu/Chinitsu
            if (all_yao && has_h) han += 2; // Honroutou
            uint8_t final_han = (yakuman > 0) ? 0 : (han + in.additional_han + in.dora_count);
            uint8_t fu = (yakuman > 0 || final_han >= 5) ? 0 : 25;
            best_valid = true;
            best_y = yakuman;
            best_h = final_han;
            best_f = fu;
        }
    }

    // 3. Standard decompositions (per-suit decomposition + cartesian product)
    SuitDecomp d0[8], d1[8], d2[8], dh;
    if (decompose_honors(in.tiles + 27, dh)) {
        int n0 = decompose_numbered_suit(in.tiles, d0);
        int n1 = (n0 > 0) ? decompose_numbered_suit(in.tiles + 9, d1) : 0;
        int n2 = (n1 > 0) ? decompose_numbered_suit(in.tiles + 18, d2) : 0;
        for (int i0 = 0; i0 < n0; ++i0) {
            for (int i1 = 0; i1 < n1; ++i1) {
                for (int i2 = 0; i2 < n2; ++i2) {
                    int pair_cnt = (d0[i0].pair >= 0) + (d1[i1].pair >= 0) + (d2[i2].pair >= 0) + (dh.pair >= 0);
                    if (pair_cnt != 1) continue;
                    uint8_t pair_tile = 0;
                    if (d0[i0].pair >= 0) pair_tile = (uint8_t)d0[i0].pair;
                    else if (d1[i1].pair >= 0) pair_tile = (uint8_t)(9 + d1[i1].pair);
                    else if (d2[i2].pair >= 0) pair_tile = (uint8_t)(18 + d2[i2].pair);
                    else pair_tile = (uint8_t)dh.pair;

                    uint8_t mk[4], ms[4];
                    uint8_t n_mk = 0, n_ms = 0;
                    for (int j = 0; j < d0[i0].n_k; ++j) mk[n_mk++] = d0[i0].kotsu[j];
                    for (int j = 0; j < d1[i1].n_k; ++j) mk[n_mk++] = (uint8_t)(9 + d1[i1].kotsu[j]);
                    for (int j = 0; j < d2[i2].n_k; ++j) mk[n_mk++] = (uint8_t)(18 + d2[i2].kotsu[j]);
                    for (int j = 0; j < dh.n_k; ++j)     mk[n_mk++] = dh.kotsu[j];

                    for (int j = 0; j < d0[i0].n_s; ++j) ms[n_ms++] = d0[i0].shuntsu[j];
                    for (int j = 0; j < d1[i1].n_s; ++j) ms[n_ms++] = (uint8_t)(9 + d1[i1].shuntsu[j]);
                    for (int j = 0; j < d2[i2].n_s; ++j) ms[n_ms++] = (uint8_t)(18 + d2[i2].shuntsu[j]);

                    if (n_mk + n_ms + in.n_chi + in.n_pon + in.n_minkan + in.n_ankan != 4) continue;

                    eval_standard_decomp(
                        in, is_menzen, pair_tile, mk, n_mk, ms, n_ms,
                        best_valid, best_y, best_h, best_f);
                }
            }
        }
    }

    if (best_valid) {
        res.valid = 1;
        res.yakuman = best_y;
        res.han = best_h;
        res.fu = best_f;
        fill_payments(res, in.is_oya);
    }
    return res;
}
