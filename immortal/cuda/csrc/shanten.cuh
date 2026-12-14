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


// L2-resident quotient-compressed shanten engine.
// Supports both uint8 and int16 keys (we pass int16_t* or uint8_t* depending on ks).
// Here we standardize on int16_t keys (or uint16_t) 鈥?wait: let's check ks!
// Actually if ks > 256 (typically ~280-600), uint16_t is 3.9 MB (still 18x smaller than 4090's 72 MB L2!).
// We pass const uint8_t* suit_key and const uint8_t* honor_key (always < 64 unique honor vectors!).

struct ShantenTables {
    const uint8_t* suit_key;   // [1953125]
    const uint8_t*  honor_key;  // [78125]
    const uint8_t*  suit_vec;   // [ks * 10]
    const uint8_t*  honor_vec;  // [kh * 10]
};

__device__ __forceinline__ int base5_9(const uint8_t* c) {
    int idx = c[0];
    idx = idx * 5 + c[1];
    idx = idx * 5 + c[2];
    idx = idx * 5 + c[3];
    idx = idx * 5 + c[4];
    idx = idx * 5 + c[5];
    idx = idx * 5 + c[6];
    idx = idx * 5 + c[7];
    idx = idx * 5 + c[8];
    return idx;
}

__device__ __forceinline__ int base5_7(const uint8_t* c) {
    int idx = c[0];
    idx = idx * 5 + c[1];
    idx = idx * 5 + c[2];
    idx = idx * 5 + c[3];
    idx = idx * 5 + c[4];
    idx = idx * 5 + c[5];
    idx = idx * 5 + c[6];
    return idx;
}

__device__ __forceinline__ void add_suit_vec(uint8_t lhs[10], const uint8_t* tab, int m) {
    #pragma unroll
    for (int j = 5 + m; j >= 5; --j) {
        int sht = (int)lhs[j] + (int)tab[0];
        int alt = (int)lhs[0] + (int)tab[j];
        if (alt < sht) sht = alt;
        for (int k = 5; k < j; ++k) {
            int a = (int)lhs[k] + (int)tab[j - k];
            int b = (int)lhs[j - k] + (int)tab[k];
            if (a < sht) sht = a;
            if (b < sht) sht = b;
        }
        lhs[j] = (uint8_t)sht;
    }
    #pragma unroll
    for (int j = m; j >= 0; --j) {
        int sht = (int)lhs[j] + (int)tab[0];
        for (int k = 0; k < j; ++k) {
            int a = (int)lhs[k] + (int)tab[j - k];
            if (a < sht) sht = a;
        }
        lhs[j] = (uint8_t)sht;
    }
}

__device__ __forceinline__ int add_honor_final(const uint8_t lhs[10], const uint8_t* tab, int m) {
    int j = 5 + m;
    int sht = (int)lhs[j] + (int)tab[0];
    int alt = (int)lhs[0] + (int)tab[j];
    if (alt < sht) sht = alt;
    for (int k = 5; k < j; ++k) {
        int a = (int)lhs[k] + (int)tab[j - k];
        int b = (int)lhs[j - k] + (int)tab[k];
        if (a < sht) sht = a;
        if (b < sht) sht = b;
    }
    return sht - 1;
}

// Standard shanten using pre-extracted suit vectors.
// len_div3 in [0, 4] (= 4 - num_melds).
__device__ __forceinline__ int calc_shanten_normal_codes(
    const ShantenTables& tbl, int c0, int c1, int c2, int ch, int len_div3) {
    const uint8_t* v0 = tbl.suit_vec + (int)tbl.suit_key[c0] * 10;
    const uint8_t* v1 = tbl.suit_vec + (int)tbl.suit_key[c1] * 10;
    const uint8_t* v2 = tbl.suit_vec + (int)tbl.suit_key[c2] * 10;
    const uint8_t* vh = tbl.honor_vec + (int)tbl.honor_key[ch] * 10;
    uint8_t acc[10];
    #pragma unroll
    for (int i = 0; i < 10; ++i) acc[i] = v0[i];
    add_suit_vec(acc, v1, len_div3);
    add_suit_vec(acc, v2, len_div3);
    return add_honor_final(acc, vh, len_div3);
}

__device__ __forceinline__ int calc_shanten_normal(
    const ShantenTables& tbl, const uint8_t tiles[34], int len_div3) {
    int c0 = base5_9(tiles);
    int c1 = base5_9(tiles + 9);
    int c2 = base5_9(tiles + 18);
    int ch = base5_7(tiles + 27);
    return calc_shanten_normal_codes(tbl, c0, c1, c2, ch, len_div3);
}

__device__ __forceinline__ int calc_shanten_chiitoi(const uint8_t tiles[34]) {
    int pairs = 0;
    int kinds = 0;
    #pragma unroll
    for (int i = 0; i < 34; ++i) {
        uint8_t c = tiles[i];
        kinds += (c > 0);
        pairs += (c >= 2);
    }
    int redunct = (kinds < 7) ? (7 - kinds) : 0;
    return 6 - pairs + redunct;
}

__device__ __forceinline__ int calc_shanten_kokushi(const uint8_t tiles[34]) {
    const int YAO[13] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
    int kinds = 0;
    int has_pair = 0;
    #pragma unroll
    for (int i = 0; i < 13; ++i) {
        uint8_t c = tiles[YAO[i]];
        kinds += (c > 0);
        has_pair |= (c >= 2);
    }
    return 13 - kinds - has_pair;
}

__device__ __forceinline__ int calc_shanten_all(
    const ShantenTables& tbl, const uint8_t tiles[34], int len_div3) {
    int s = calc_shanten_normal(tbl, tiles, len_div3);
    if (s <= 0 || len_div3 < 4) return s;
    int c = calc_shanten_chiitoi(tiles);
    if (c < s) s = c;
    if (s > 0) {
        int k = calc_shanten_kokushi(tiles);
        if (k < s) s = k;
    }
    return s;
}

// Exact 34-bit mask of winning tiles for a 3n+1 hand (len_div3 = 4 - num_melds).
// Returns 0 if not tenpai. Never includes a tile t with tiles[t] == 4 (cannot draw 5th copy in concealed hand).
__device__ __forceinline__ uint64_t calc_wait_mask(
    const ShantenTables& tbl, const uint8_t tiles[34], int len_div3) {
    int c0 = base5_9(tiles);
    int c1 = base5_9(tiles + 9);
    int c2 = base5_9(tiles + 18);
    int ch = base5_7(tiles + 27);

    uint64_t mask = 0ULL;
    const int POW5_9[9] = {390625, 78125, 15625, 3125, 625, 125, 25, 5, 1};
    const int POW5_7[7] = {15625, 3125, 625, 125, 25, 5, 1};

    // 1. Standard form waits (only if standard shanten == 0)
    int sn = calc_shanten_normal_codes(tbl, c0, c1, c2, ch, len_div3);
    if (sn == 0) {
        // Compute per-suit tile sums mod 3 to skip impossible suits immediately!
        int sm[4] = {0, 0, 0, 0};
        for (int i = 0; i < 9; ++i) {
            sm[0] += tiles[i];
            sm[1] += tiles[9 + i];
            sm[2] += tiles[18 + i];
        }
        for (int i = 0; i < 7; ++i) sm[3] += tiles[27 + i];
        int mod0 = sm[0] % 3, mod1 = sm[1] % 3, mod2 = sm[2] % 3, mod3 = sm[3] % 3;
        // Standard winning hand has one suit with sum%3==2 and three suits with sum%3==0.
        // Thus in a 3n+1 tenpai hand, adding 1 tile to suit s can only complete a standard hand
        // if (sm[s] + 1) % 3 != 1, i.e., sm[s] % 3 != 0!
        if (mod0 != 0) {
            for (int i = 0; i < 9; ++i) {
                if (tiles[i] < 4) {
                    if (calc_shanten_normal_codes(tbl, c0 + POW5_9[i], c1, c2, ch, len_div3) == -1) {
                        mask |= (1ULL << i);
                    }
                }
            }
        }
        if (mod1 != 0) {
            for (int i = 0; i < 9; ++i) {
                if (tiles[9 + i] < 4) {
                    if (calc_shanten_normal_codes(tbl, c0, c1 + POW5_9[i], c2, ch, len_div3) == -1) {
                        mask |= (1ULL << (9 + i));
                    }
                }
            }
        }
        if (mod2 != 0) {
            for (int i = 0; i < 9; ++i) {
                if (tiles[18 + i] < 4) {
                    if (calc_shanten_normal_codes(tbl, c0, c1, c2 + POW5_9[i], ch, len_div3) == -1) {
                        mask |= (1ULL << (18 + i));
                    }
                }
            }
        }
        if (mod3 != 0) {
            for (int i = 0; i < 7; ++i) {
                if (tiles[27 + i] > 0 && tiles[27 + i] < 4) {
                    if (calc_shanten_normal_codes(tbl, c0, c1, c2, ch + POW5_7[i], len_div3) == -1) {
                        mask |= (1ULL << (27 + i));
                    }
                }
            }
        }
    }

    // 2. Chiitoi and Kokushi waits (only when concealed: len_div3 == 4)
    if (len_div3 == 4) {
        if (calc_shanten_chiitoi(tiles) == 0) {
            for (int i = 0; i < 34; ++i) {
                if (tiles[i] == 1) {
                    mask |= (1ULL << i);
                    break;
                }
            }
        }
        if (calc_shanten_kokushi(tiles) == 0) {
            const int YAO[13] = {0, 8, 9, 17, 18, 26, 27, 28, 29, 30, 31, 32, 33};
            int missing = -1;
            for (int i = 0; i < 13; ++i) {
                if (tiles[YAO[i]] == 0) { missing = YAO[i]; break; }
            }
            if (missing >= 0) {
                mask |= (1ULL << missing);
            } else {
                // 13-way kokushi wait
                for (int i = 0; i < 13; ++i) mask |= (1ULL << YAO[i]);
            }
        }
    }
    return mask;
}
