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

// Ultra-fast shared-memory kernels for 7-segment Mahjong Relation Bias
// (Forward: build [B, H, S, S] bias; Backward: zero-bin-skipping shared-mem reduce dBias -> dRelTbl [112, H])
// Pairs with PyTorch CUTLASS F.scaled_dot_product_attention for ~0.9 ms fwd / ~4 ms fwd+bwd at B=1024!

static constexpr int REL_MAX_S = 192;

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(((uint32_t)h) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

__device__ __forceinline__ int before_after_dev(int pos, int rpos) {
    if (rpos == 0) return 0;
    if (pos < rpos) return 1;
    if (pos == rpos) return 2;
    return 3;
}

__device__ __forceinline__ int token_type_of(int idx) {
    if (idx == 0) return 0;
    if (idx < 5) return 1;
    if (idx < 39) return 2;
    return 3;
}

__device__ __forceinline__ void compute_rel_segs(
    int q, const uint8_t* aq,
    int k, const uint8_t* ak,
    int now,
    const uint8_t* __restrict__ tile_rel,
    int& seg0, int& seg1, int& seg2, int& seg3, int& seg4, int& seg5, int& seg6) {

    int tq     = token_type_of(q);
    int tk     = token_type_of(k);
    int tile_q = (int)aq[0];
    int oq     = (int)aq[1];
    int ev_q   = (int)aq[2];
    int dq     = (int)aq[4];
    int lq     = (int)aq[5];

    int tile_k = (int)ak[0];
    int ok     = (int)ak[1];
    int ev_k   = (int)ak[2];
    int rk     = (int)ak[3];
    int lk     = (int)ak[5];

    bool q_is_ev = (tq == 3);
    bool k_is_ev = (tk == 3);

    seg0 = 4 * tq + tk;

    seg1 = 0; seg2 = 0;
    if (tile_q > 0 && tile_k > 0) {
        int tr = (int)tile_rel[(tile_q - 1) * 34 + (tile_k - 1)];
        if (tr < 15) seg1 = tr + 1;
        else seg2 = tr - 14;
    }

    seg3 = 0;
    if (oq > 0 && ok > 0) seg3 = 1 + ((ok - oq + 4) & 3);
    else if (ok > 0)      seg3 = 4 + ok;
    else if (oq > 0)      seg3 = 8 + oq;

    seg4 = 0;
    if (k_is_ev) {
        int ba = before_after_dev(ev_k, rk);
        int ald = (dq > 0 && ev_k > dq) ? 4 : 0;
        seg4 = 1 + ba + ald;
    } else if (q_is_ev && tk == 1) {
        seg4 = 9 + before_after_dev(ev_q, rk);
    }

    seg5 = 0;
    if (q_is_ev && k_is_ev) {
        int delta = ev_k - ev_q;
        int ad = delta < 0 ? -delta : delta;
        int bkt = (ad >= 1) + (ad >= 2) + (ad >= 4) + (ad >= 8);
        int sgn = (delta > 0) ? 1 : ((delta < 0) ? -1 : 0);
        seg5 = 5 + sgn * bkt;
    } else if (!q_is_ev && k_is_ev) {
        int dist = now - ev_k;
        if (dist < 0) dist = 0;
        seg5 = 10 + (dist >= 5) + (dist >= 9) + (dist >= 17);
    }

    seg6 = 0;
    if (q_is_ev && k_is_ev) {
        if (lq > 0 && lq == ev_k) seg6 = 1;
        else if (lk > 0 && lk == ev_q) seg6 = 2;
    } else if (tq == 1 && tk == 2 && oq > 1) {
        int opp = oq - 2;
        seg6 = 3 + (int)ak[6 + opp];
    } else if (tq == 2 && tk == 1 && ok > 1) {
        int opp = ok - 2;
        seg6 = 7 + (int)aq[6 + opp];
    }
}

// ---------------------------------------------------------------------------
// 1. Forward: Build [B, H, S, S] relation + padding mask bias (BF16 / FP32)
// Grid: (B, H), Block: 256
// ---------------------------------------------------------------------------
extern "C" __global__ void build_rel_bias_bf16_kernel(
    const uint8_t* __restrict__ rel_attr,
    const uint8_t* __restrict__ mask,
    const float*   __restrict__ rel_tbl,
    const uint8_t* __restrict__ tile_rel,
    uint16_t*      __restrict__ out_bias,
    int B, int S, int H) {

    int b = blockIdx.x;
    int h = blockIdx.y;
    if (b >= B || h >= H) return;
    int tid = threadIdx.x;

    __shared__ float   sRel[112];
    __shared__ uint8_t sAttr[REL_MAX_S * 9];
    __shared__ uint8_t sMask[REL_MAX_S];

    if (tid < 112) sRel[tid] = rel_tbl[tid * H + h];
    for (int i = tid; i < S * 9; i += blockDim.x) sAttr[i] = rel_attr[(b * S) * 9 + i];
    for (int i = tid; i < S; i += blockDim.x)     sMask[i] = mask[b * S + i];
    __syncthreads();

    int now = (int)sAttr[2];
    size_t bh_base = ((size_t)b * H + h) * S * S;
    int total = S * S;
    const uint16_t NEG_MASK_BF16 = f32_to_bf16(-1e4f);

    for (int idx = tid; idx < total; idx += blockDim.x) {
        int q = idx / S;
        int k = idx - q * S;
        if (!sMask[k]) {
            out_bias[bh_base + idx] = NEG_MASK_BF16;
            continue;
        }
        int s0, s1, s2, s3, s4, s5, s6;
        compute_rel_segs(q, sAttr + q * 9, k, sAttr + k * 9, now, tile_rel, s0, s1, s2, s3, s4, s5, s6);
        float val = sRel[s0] + sRel[16 + s1] + sRel[32 + s2] + sRel[48 + s3]
                  + sRel[64 + s4] + sRel[80 + s5] + sRel[96 + s6];
        out_bias[bh_base + idx] = f32_to_bf16(val);
    }
}

extern "C" __global__ void build_rel_bias_f32_kernel(
    const uint8_t* __restrict__ rel_attr,
    const uint8_t* __restrict__ mask,
    const float*   __restrict__ rel_tbl,
    const uint8_t* __restrict__ tile_rel,
    float*         __restrict__ out_bias,
    int B, int S, int H) {

    int b = blockIdx.x;
    int h = blockIdx.y;
    if (b >= B || h >= H) return;
    int tid = threadIdx.x;

    __shared__ float   sRel[112];
    __shared__ uint8_t sAttr[REL_MAX_S * 9];
    __shared__ uint8_t sMask[REL_MAX_S];

    if (tid < 112) sRel[tid] = rel_tbl[tid * H + h];
    for (int i = tid; i < S * 9; i += blockDim.x) sAttr[i] = rel_attr[(b * S) * 9 + i];
    for (int i = tid; i < S; i += blockDim.x)     sMask[i] = mask[b * S + i];
    __syncthreads();

    int now = (int)sAttr[2];
    size_t bh_base = ((size_t)b * H + h) * S * S;
    int total = S * S;

    for (int idx = tid; idx < total; idx += blockDim.x) {
        int q = idx / S;
        int k = idx - q * S;
        if (!sMask[k]) {
            out_bias[bh_base + idx] = -1e9f;
            continue;
        }
        int s0, s1, s2, s3, s4, s5, s6;
        compute_rel_segs(q, sAttr + q * 9, k, sAttr + k * 9, now, tile_rel, s0, s1, s2, s3, s4, s5, s6);
        out_bias[bh_base + idx] = sRel[s0] + sRel[16 + s1] + sRel[32 + s2] + sRel[48 + s3]
                                + sRel[64 + s4] + sRel[80 + s5] + sRel[96 + s6];
    }
}

// ---------------------------------------------------------------------------
// 2. Backward: Fast zero-bin-skipping + 4-way banked shared-mem reduce dBias -> dRelTbl
//    - seg0 accumulated in registers (0 inner-loop atomics)
//    - seg1..seg6 skip bin 0 (eliminating ~75% of all atomics & 100% of bin-0 hotspots!)
//    - 4 banks per bin (indexed by tid & 3) cut remaining shared-mem contention 4x!
// Grid: (B, H), Block: 256
// ---------------------------------------------------------------------------
template <bool IS_BF16, typename T>
__device__ __forceinline__ void reduce_drel_impl(
    const T*       __restrict__ grad_bias,
    const uint8_t* __restrict__ rel_attr,
    const uint8_t* __restrict__ mask,
    const uint8_t* __restrict__ tile_rel,
    float*         __restrict__ grad_rel,
    int B, int S, int H) {

    int b = blockIdx.x;
    int h = blockIdx.y;
    if (b >= B || h >= H) return;
    int tid = threadIdx.x;

    // 4-banked shared accumulator: [4][112] = 1,792 bytes
    __shared__ float   sGrad[4][112];
    __shared__ float   sTotal;
    __shared__ uint8_t sAttr[REL_MAX_S * 9];
    __shared__ uint8_t sMask[REL_MAX_S];

    for (int i = tid; i < 4 * 112; i += blockDim.x) (&sGrad[0][0])[i] = 0.0f;
    if (tid == 0) sTotal = 0.0f;
    for (int i = tid; i < S * 9; i += blockDim.x) sAttr[i] = rel_attr[(b * S) * 9 + i];
    for (int i = tid; i < S; i += blockDim.x)     sMask[i] = mask[b * S + i];
    __syncthreads();

    int now = (int)sAttr[2];
    size_t bh_base = ((size_t)b * H + h) * S * S;
    int total = S * S;
    int bank = tid & 3;

    float r_seg0[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) r_seg0[i] = 0.0f;
    float r_tot = 0.0f;

    for (int idx = tid; idx < total; idx += blockDim.x) {
        int q = idx / S;
        int k = idx - q * S;
        if (!sMask[k]) continue;
        float g;
        if constexpr (IS_BF16) {
            g = bf16_to_f32(grad_bias[bh_base + idx]);
        } else {
            g = (float)grad_bias[bh_base + idx];
        }
        if (g == 0.0f) continue;

        int s0, s1, s2, s3, s4, s5, s6;
        compute_rel_segs(q, sAttr + q * 9, k, sAttr + k * 9, now, tile_rel, s0, s1, s2, s3, s4, s5, s6);
        r_tot += g;
        r_seg0[s0] += g;
        if (s1) atomicAdd(&sGrad[bank][16 + s1], g);
        if (s2) atomicAdd(&sGrad[bank][32 + s2], g);
        if (s3) atomicAdd(&sGrad[bank][48 + s3], g);
        if (s4) atomicAdd(&sGrad[bank][64 + s4], g);
        if (s5) atomicAdd(&sGrad[bank][80 + s5], g);
        if (s6) atomicAdd(&sGrad[bank][96 + s6], g);
    }

    // Flush register seg0 + total
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (r_seg0[i] != 0.0f) atomicAdd(&sGrad[bank][i], r_seg0[i]);
    }
    if (r_tot != 0.0f) atomicAdd(&sTotal, r_tot);
    __syncthreads();

    // Collapse 4 banks into bank 0 for bins 0..111
    if (tid < 112) {
        sGrad[0][tid] += sGrad[1][tid] + sGrad[2][tid] + sGrad[3][tid];
    }
    __syncthreads();

    // Recover skipped bin-0 for segments 1..6 via sTotal - sum(bins 1..15)
    if (tid >= 1 && tid <= 6) {
        int base = tid * 16;
        float nz = 0.0f;
        #pragma unroll
        for (int c = 1; c < 16; ++c) nz += sGrad[0][base + c];
        sGrad[0][base] = sTotal - nz;
    }
    __syncthreads();

    if (tid < 112 && sGrad[0][tid] != 0.0f) {
        atomicAdd(&grad_rel[tid * H + h], sGrad[0][tid]);
    }
}

extern "C" __global__ void reduce_drel_bf16_kernel(
    const uint16_t* __restrict__ grad_bias,
    const uint8_t*  __restrict__ rel_attr,
    const uint8_t*  __restrict__ mask,
    const uint8_t*  __restrict__ tile_rel,
    float*          __restrict__ grad_rel,
    int B, int S, int H) {
    reduce_drel_impl<true>(grad_bias, rel_attr, mask, tile_rel, grad_rel, B, S, H);
}

extern "C" __global__ void reduce_drel_f32_kernel(
    const float*   __restrict__ grad_bias,
    const uint8_t* __restrict__ rel_attr,
    const uint8_t* __restrict__ mask,
    const uint8_t* __restrict__ tile_rel,
    float*         __restrict__ grad_rel,
    int B, int S, int H) {
    reduce_drel_impl<false>(grad_bias, rel_attr, mask, tile_rel, grad_rel, B, S, H);
}
