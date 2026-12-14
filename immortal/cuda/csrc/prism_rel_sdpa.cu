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

// Fused Relation-Biased Multi-Head SDPA + Fused BF16 RMSNorm for Epsilon-Prism v2!
// Eliminates 1.6 GB/step of intermediate [B, S, S, 7, 8] relation tensors AND
// eliminates all FP32 Q/K/V/Out conversion copies on the BF16 fast path!
//
// Heads = 8, HeadDim = 16, Attention = 128, Hidden = 256.
// Grid:  (B, 8)  -> 1 block per (batch row b, head h)
// Block: 160     -> covers any S <= 149 (39 fixed + 110 max events) in 1 thread per query!

static constexpr int MAX_S = 160;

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

// Exact 7-segment RelationClass bias shared by FP32 & BF16 kernels!
__device__ __forceinline__ float compute_rel_bias(
    int tq, int tile_q, int oq, int ev_q, int dq, int lq,
    uint8_t saf_q0, uint8_t saf_q1, uint8_t saf_q2,
    int now, bool q_is_ev,
    int k, const uint8_t ak[9],
    const uint8_t* __restrict__ tile_rel,
    const float sRel[112]) {

    int tk     = token_type_of(k);
    int tile_k = (int)ak[0];
    int ok     = (int)ak[1];
    int ev_k   = (int)ak[2];
    int rk     = (int)ak[3];
    int lk     = (int)ak[5];
    bool k_is_ev = (tk == 3);

    int seg0 = 4 * tq + tk;

    int seg1 = 0, seg2 = 0;
    if (tile_q > 0 && tile_k > 0) {
        int tr = (int)tile_rel[(tile_q - 1) * 34 + (tile_k - 1)];
        if (tr < 15) seg1 = tr + 1;
        else seg2 = tr - 14;
    }

    int seg3 = 0;
    if (oq > 0 && ok > 0) seg3 = 1 + ((ok - oq + 4) & 3);
    else if (ok > 0)      seg3 = 4 + ok;
    else if (oq > 0)      seg3 = 8 + oq;

    int seg4 = 0;
    if (k_is_ev) {
        int ba = before_after_dev(ev_k, rk);
        int ald = (dq > 0 && ev_k > dq) ? 4 : 0;
        seg4 = 1 + ba + ald;
    } else if (q_is_ev && tk == 1) {
        seg4 = 9 + before_after_dev(ev_q, rk);
    }

    int seg5 = 0;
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

    int seg6 = 0;
    if (q_is_ev && k_is_ev) {
        if (lq > 0 && lq == ev_k) seg6 = 1;
        else if (lk > 0 && lk == ev_q) seg6 = 2;
    } else if (tq == 1 && tk == 2 && oq > 1) {
        int opp = oq - 2;
        seg6 = 3 + (int)ak[6 + opp];
    } else if (tq == 2 && tk == 1 && ok > 1) {
        int opp = ok - 2;
        uint8_t sv = (opp == 0) ? saf_q0 : ((opp == 1) ? saf_q1 : saf_q2);
        seg6 = 7 + (int)sv;
    }

    return sRel[seg0]
         + sRel[16 + seg1]
         + sRel[32 + seg2]
         + sRel[48 + seg3]
         + sRel[64 + seg4]
         + sRel[80 + seg5]
         + sRel[96 + seg6];
}

// ---------------------------------------------------------------------------
// 1. FP32 Relation-Biased SDPA (exact machine-precision reference kernel)
// ---------------------------------------------------------------------------
extern "C" __global__ void prism_rel_sdpa_kernel(
    const float*   __restrict__ Q,         // [B, Q_len, 8, 16]
    const float*   __restrict__ K,         // [B, S, 8, 16]
    const float*   __restrict__ V,         // [B, S, 8, 16]
    const uint8_t* __restrict__ mask,      // [B, S]
    const uint8_t* __restrict__ rel_attr,  // [B, S, 9]
    const float*   __restrict__ rel_tbl,   // [112, 8]
    const uint8_t* __restrict__ tile_rel,  // [34 * 34]
    float*         __restrict__ Out,       // [B, Q_len, 8, 16]
    int B,
    int Q_len,
    int S) {

    int b = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    if (b >= B || h >= 8) return;

    __shared__ float   sK[MAX_S][16];
    __shared__ float   sV[MAX_S][16];
    __shared__ uint8_t sAttr[MAX_S][9];
    __shared__ uint8_t sMask[MAX_S];
    __shared__ float   sRel[112];
    __shared__ int     sNow;

    if (tid < 112) sRel[tid] = rel_tbl[tid * 8 + h];
    if (tid < S) {
        sMask[tid] = mask[(size_t)b * S + tid];
        const uint8_t* ra = rel_attr + ((size_t)b * S + tid) * 9;
        #pragma unroll
        for (int c = 0; c < 9; ++c) sAttr[tid][c] = ra[c];
        const float* ksrc = K + (((size_t)b * S + tid) * 8 + h) * 16;
        const float* vsrc = V + (((size_t)b * S + tid) * 8 + h) * 16;
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            sK[tid][d] = ksrc[d];
            sV[tid][d] = vsrc[d];
        }
    }
    if (tid == 0) sNow = (int)rel_attr[(size_t)b * S * 9 + 2];
    __syncthreads();

    if (tid >= Q_len) return;

    int q = tid;
    float qv[16];
    const float* qsrc = Q + (((size_t)b * Q_len + q) * 8 + h) * 16;
    #pragma unroll
    for (int d = 0; d < 16; ++d) qv[d] = qsrc[d];

    int tq     = token_type_of(q);
    int tile_q = (int)sAttr[q][0];
    int oq     = (int)sAttr[q][1];
    int ev_q   = (int)sAttr[q][2];
    int dq     = (int)sAttr[q][4];
    int lq     = (int)sAttr[q][5];
    uint8_t saf_q0 = sAttr[q][6];
    uint8_t saf_q1 = sAttr[q][7];
    uint8_t saf_q2 = sAttr[q][8];
    int now = sNow;
    bool q_is_ev = (tq == 3);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) acc[d] = 0.0f;

    for (int k = 0; k < S; ++k) {
        if (!sMask[k]) continue;
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) dot = fmaf(qv[d], sK[k][d], dot);
        float logit = dot * 0.25f + compute_rel_bias(
            tq, tile_q, oq, ev_q, dq, lq, saf_q0, saf_q1, saf_q2,
            now, q_is_ev, k, sAttr[k], tile_rel, sRel);

        if (logit > m_max) {
            float alpha = __expf(m_max - logit);
            l_sum = l_sum * alpha + 1.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) acc[d] = fmaf(acc[d], alpha, sV[k][d]);
            m_max = logit;
        } else {
            float w = __expf(logit - m_max);
            l_sum += w;
            #pragma unroll
            for (int d = 0; d < 16; ++d) acc[d] = fmaf(w, sV[k][d], acc[d]);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float* odst = Out + (((size_t)b * Q_len + q) * 8 + h) * 16;
    #pragma unroll
    for (int d = 0; d < 16; ++d) odst[d] = acc[d] * inv_l;
}

// ---------------------------------------------------------------------------
// 2. Zero-Copy BF16 Relation-Biased SDPA (heads=8, head_dim=16, A=128)
//    Reads directly from fused QKV [B, S, 384] (qkv_fused==1)
//    or separate Q [B, Q, 128] + KV [B, S, 256] (qkv_fused==0)
//    Writes BF16 Out [B, Q, 128] directly!
// ---------------------------------------------------------------------------
extern "C" __global__ void prism_rel_sdpa_bf16_kernel(
    const uint16_t* __restrict__ q_or_qkv,  // [B, S, 384] if fused else [B, Q, 128]
    const uint16_t* __restrict__ kv_sep,    // unused if fused else [B, S, 256]
    const uint8_t*  __restrict__ mask,      // [B, S]
    const uint8_t*  __restrict__ rel_attr,  // [B, S, 9]
    const float*    __restrict__ rel_tbl,   // [112, 8]
    const uint8_t*  __restrict__ tile_rel,  // [34 * 34]
    uint16_t*       __restrict__ Out,       // [B, Q, 128]
    int B,
    int Q_len,
    int S,
    int qkv_fused) {

    int b = blockIdx.x;
    int h = blockIdx.y;
    int tid = threadIdx.x;
    if (b >= B || h >= 8) return;

    __shared__ float   sK[MAX_S][16];
    __shared__ float   sV[MAX_S][16];
    __shared__ uint8_t sAttr[MAX_S][9];
    __shared__ uint8_t sMask[MAX_S];
    __shared__ float   sRel[112];
    __shared__ int     sNow;

    const int h_off = h * 16;
    if (tid < 112) sRel[tid] = rel_tbl[tid * 8 + h];
    if (tid < S) {
        sMask[tid] = mask[(size_t)b * S + tid];
        const uint8_t* ra = rel_attr + ((size_t)b * S + tid) * 9;
        #pragma unroll
        for (int c = 0; c < 9; ++c) sAttr[tid][c] = ra[c];
        const uint16_t* ksrc;
        const uint16_t* vsrc;
        if (qkv_fused) {
            const uint16_t* base = q_or_qkv + ((size_t)b * S + tid) * 384;
            ksrc = base + 128 + h_off;
            vsrc = base + 256 + h_off;
        } else {
            const uint16_t* base = kv_sep + ((size_t)b * S + tid) * 256;
            ksrc = base + h_off;
            vsrc = base + 128 + h_off;
        }
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            sK[tid][d] = bf16_to_f32(ksrc[d]);
            sV[tid][d] = bf16_to_f32(vsrc[d]);
        }
    }
    if (tid == 0) sNow = (int)rel_attr[(size_t)b * S * 9 + 2];
    __syncthreads();

    if (tid >= Q_len) return;

    int q = tid;
    float qv[16];
    const uint16_t* qsrc = qkv_fused
        ? (q_or_qkv + ((size_t)b * S + q) * 384 + h_off)
        : (q_or_qkv + ((size_t)b * Q_len + q) * 128 + h_off);
    #pragma unroll
    for (int d = 0; d < 16; ++d) qv[d] = bf16_to_f32(qsrc[d]);

    int tq     = token_type_of(q);
    int tile_q = (int)sAttr[q][0];
    int oq     = (int)sAttr[q][1];
    int ev_q   = (int)sAttr[q][2];
    int dq     = (int)sAttr[q][4];
    int lq     = (int)sAttr[q][5];
    uint8_t saf_q0 = sAttr[q][6];
    uint8_t saf_q1 = sAttr[q][7];
    uint8_t saf_q2 = sAttr[q][8];
    int now = sNow;
    bool q_is_ev = (tq == 3);

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float acc[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) acc[d] = 0.0f;

    for (int k = 0; k < S; ++k) {
        if (!sMask[k]) continue;
        float dot = 0.0f;
        #pragma unroll
        for (int d = 0; d < 16; ++d) dot = fmaf(qv[d], sK[k][d], dot);
        float logit = dot * 0.25f + compute_rel_bias(
            tq, tile_q, oq, ev_q, dq, lq, saf_q0, saf_q1, saf_q2,
            now, q_is_ev, k, sAttr[k], tile_rel, sRel);

        if (logit > m_max) {
            float alpha = __expf(m_max - logit);
            l_sum = l_sum * alpha + 1.0f;
            #pragma unroll
            for (int d = 0; d < 16; ++d) acc[d] = fmaf(acc[d], alpha, sV[k][d]);
            m_max = logit;
        } else {
            float w = __expf(logit - m_max);
            l_sum += w;
            #pragma unroll
            for (int d = 0; d < 16; ++d) acc[d] = fmaf(w, sV[k][d], acc[d]);
        }
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    uint16_t* odst = Out + ((size_t)b * Q_len + q) * 128 + h_off;
    #pragma unroll
    for (int d = 0; d < 16; ++d) odst[d] = f32_to_bf16(acc[d] * inv_l);
}

// ---------------------------------------------------------------------------
// 3. Fused BF16 RMSNorm (D == 256): Grid=(N,1,1), Block=(256,1,1)
// ---------------------------------------------------------------------------
extern "C" __global__ void rms_norm_bf16_d256_kernel(
    const uint16_t* __restrict__ x,     // [N, 256] bf16
    const uint16_t* __restrict__ gain,  // [256] bf16
    uint16_t*       __restrict__ y,     // [N, 256] bf16
    float eps,
    int N) {
    int row = blockIdx.x;
    if (row >= N) return;
    int tid = threadIdx.x;

    const uint16_t* xr = x + (size_t)row * 256;
    float v = bf16_to_f32(xr[tid]);
    float sq = v * v;

    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_down_sync(0xFFFFFFFFu, sq, off);
    }
    __shared__ float s_warp[8];
    int lane = tid & 31;
    int warp = tid >> 5;
    if (lane == 0) s_warp[warp] = sq;
    __syncthreads();

    if (warp == 0) {
        float wv = (lane < 8) ? s_warp[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            wv += __shfl_down_sync(0xFFFFFFFFu, wv, off);
        }
        if (lane == 0) s_warp[0] = rsqrtf(wv * (1.0f / 256.0f) + eps);
    }
    __syncthreads();
    float inv_rms = s_warp[0];
    float g = bf16_to_f32(gain[tid]);
    y[(size_t)row * 256 + tid] = f32_to_bf16(v * inv_rms * g);
}
