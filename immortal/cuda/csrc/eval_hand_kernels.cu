#include "shanten.cuh"
#include "agari.cuh"

extern "C" __global__ void batch_shanten_wait_kernel(
    const uint8_t* __restrict__ suit_key,
    const uint8_t*  __restrict__ honor_key,
    const uint8_t*  __restrict__ suit_vec,
    const uint8_t*  __restrict__ honor_vec,
    const uint8_t*  __restrict__ hands,      // [N, 34]
    const uint8_t*  __restrict__ len_div3,   // [N]
    int8_t*         __restrict__ out_shanten,// [N]
    uint64_t*       __restrict__ out_waits,  // [N]
    int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    ShantenTables tbl{suit_key, honor_key, suit_vec, honor_vec};
    uint8_t h[34];
    const uint8_t* src = hands + (size_t)idx * 34;
    #pragma unroll
    for (int i = 0; i < 34; ++i) h[i] = src[i];
    int m = (int)len_div3[idx];
    int s = calc_shanten_all(tbl, h, m);
    out_shanten[idx] = (int8_t)s;
    out_waits[idx] = (s == 0) ? calc_wait_mask(tbl, h, m) : 0ULL;
}

// Compact packed input per hand for batch agari verification/benchmarking:
// hands: [N, 34] uint8
// melds: [N, 20] uint8 -> [chis(4), pons(4), minkans(4), ankans(4), n_chi, n_pon, n_minkan, n_ankan]
// meta:  [N, 8]  uint8 -> [bakaze, jikaze, winning_tile, is_ron, is_oya, add_han, dora, extra_yakuman]
// out:   [N, 8]  int32 -> [valid, han, fu, yakuman, base_pts, ron_pay, tsumo_oya, tsumo_ko]
extern "C" __global__ void batch_agari_kernel(
    const uint8_t* __restrict__ hands,
    const uint8_t* __restrict__ melds,
    const uint8_t* __restrict__ meta,
    int32_t*       __restrict__ out,
    int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;

    AgariInput in;
    const uint8_t* hs = hands + (size_t)idx * 34;
    #pragma unroll
    for (int i = 0; i < 34; ++i) in.tiles[i] = hs[i];

    const uint8_t* ms = melds + (size_t)idx * 20;
    for (int i = 0; i < 4; ++i) {
        in.chis[i] = ms[i];
        in.pons[i] = ms[4 + i];
        in.minkans[i] = ms[8 + i];
        in.ankans[i] = ms[12 + i];
    }
    in.n_chi = ms[16];
    in.n_pon = ms[17];
    in.n_minkan = ms[18];
    in.n_ankan = ms[19];

    const uint8_t* mt = meta + (size_t)idx * 8;
    in.bakaze = mt[0];
    in.jikaze = mt[1];
    in.winning_tile = mt[2];
    in.is_ron = mt[3];
    in.is_oya = mt[4];
    in.additional_han = mt[5];
    in.dora_count = mt[6];
    in.extra_yakuman = mt[7];

    AgariResult r = calc_agari(in);
    int32_t* o = out + (size_t)idx * 8;
    o[0] = r.valid;
    o[1] = r.han;
    o[2] = r.fu;
    o[3] = r.yakuman;
    o[4] = r.base_points;
    o[5] = r.ron_pay;
    o[6] = r.tsumo_oya_pay;
    o[7] = r.tsumo_ko_pay;
}
