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

// Ultra-fast fused BF16 / FP32 RMSNorm (fwd + persistent grid-stride bwd)
// and fused SwiGLU gate silu(a)*b (fwd + bwd) for ImmortalNet on RTX 4090.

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

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) {
        out = warp_sum(out);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

// ---------------------------------------------------------------------------
// 1. Fused RMSNorm Forward (Block = 256, works for any D, optimal for D = 256)
// ---------------------------------------------------------------------------
template <bool IS_BF16, typename T>
__device__ __forceinline__ void rms_norm_fwd_impl(
    const T*     __restrict__ X,      // [N, D]
    const T*     __restrict__ W,      // [D]
    T*           __restrict__ Y,      // [N, D]
    float*       __restrict__ RInv,   // [N]
    int N, int D, float eps) {

    __shared__ float smem[8];
    int tid = threadIdx.x;

    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const T* xr = X + (size_t)row * D;
        T* yr = Y + (size_t)row * D;

        float ss = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float v = IS_BF16 ? bf16_to_f32((uint16_t)xr[d]) : (float)xr[d];
            ss += v * v;
        }
        float total_ss = block_sum_256(ss, smem);
        float r = rsqrtf(total_ss / (float)D + eps);
        if (tid == 0) RInv[row] = r;

        for (int d = tid; d < D; d += 256) {
            float v = IS_BF16 ? bf16_to_f32((uint16_t)xr[d]) : (float)xr[d];
            float w = IS_BF16 ? bf16_to_f32((uint16_t)W[d])  : (float)W[d];
            float y = v * r * w;
            yr[d] = IS_BF16 ? (T)f32_to_bf16(y) : (T)y;
        }
    }
}

extern "C" __global__ void rms_norm_fwd_bf16_kernel(
    const uint16_t* X, const uint16_t* W, uint16_t* Y, float* RInv, int N, int D, float eps) {
    rms_norm_fwd_impl<true>(X, W, Y, RInv, N, D, eps);
}

extern "C" __global__ void rms_norm_fwd_f32_kernel(
    const float* X, const float* W, float* Y, float* RInv, int N, int D, float eps) {
    rms_norm_fwd_impl<false>(X, W, Y, RInv, N, D, eps);
}

// ---------------------------------------------------------------------------
// 2. Fused RMSNorm Backward (Persistent grid-stride, zero dW contention!)
//    Grid = min(256, N), Block = 256
// ---------------------------------------------------------------------------
template <bool IS_BF16, typename T>
__device__ __forceinline__ void rms_norm_bwd_impl(
    const T*     __restrict__ dY,     // [N, D]
    const T*     __restrict__ X,      // [N, D]
    const T*     __restrict__ W,      // [D]
    const float* __restrict__ RInv,   // [N]
    T*           __restrict__ dX,     // [N, D]
    float*       __restrict__ dW,     // [D] fp32 zero-initialized
    int N, int D) {

    __shared__ float smem[8];
    int tid = threadIdx.x;

    // Fast path for D == 256 (our exact d_model): keep W[tid] & acc_dw in registers!
    if (D == 256) {
        float w = IS_BF16 ? bf16_to_f32((uint16_t)W[tid]) : (float)W[tid];
        float acc_dw = 0.0f;
        for (int row = blockIdx.x; row < N; row += gridDim.x) {
            size_t off = (size_t)row * 256 + tid;
            float dy = IS_BF16 ? bf16_to_f32((uint16_t)dY[off]) : (float)dY[off];
            float x  = IS_BF16 ? bf16_to_f32((uint16_t)X[off])  : (float)X[off];
            float r  = RInv[row];

            float dyw = dy * w;
            float dot = block_sum_256(dyw * x, smem) * (1.0f / 256.0f);
            float dx  = r * (dyw - x * (r * r * dot));
            dX[off]   = IS_BF16 ? (T)f32_to_bf16(dx) : (T)dx;
            acc_dw   += dy * x * r;
        }
        atomicAdd(&dW[tid], acc_dw);
        return;
    }

    // General D fallback
    for (int row = blockIdx.x; row < N; row += gridDim.x) {
        const T* dyr = dY + (size_t)row * D;
        const T* xr  = X  + (size_t)row * D;
        T* dxr       = dX + (size_t)row * D;
        float r      = RInv[row];

        float dot = 0.0f;
        for (int d = tid; d < D; d += 256) {
            float dy = IS_BF16 ? bf16_to_f32((uint16_t)dyr[d]) : (float)dyr[d];
            float x  = IS_BF16 ? bf16_to_f32((uint16_t)xr[d])  : (float)xr[d];
            float w  = IS_BF16 ? bf16_to_f32((uint16_t)W[d])   : (float)W[d];
            dot += dy * w * x;
        }
        float mean_dot = block_sum_256(dot, smem) / (float)D;
        float coeff = r * r * mean_dot;

        for (int d = tid; d < D; d += 256) {
            float dy = IS_BF16 ? bf16_to_f32((uint16_t)dyr[d]) : (float)dyr[d];
            float x  = IS_BF16 ? bf16_to_f32((uint16_t)xr[d])  : (float)xr[d];
            float w  = IS_BF16 ? bf16_to_f32((uint16_t)W[d])   : (float)W[d];
            float dx = r * (dy * w - x * coeff);
            dxr[d]   = IS_BF16 ? (T)f32_to_bf16(dx) : (T)dx;
            atomicAdd(&dW[d], dy * x * r);
        }
    }
}

extern "C" __global__ void rms_norm_bwd_bf16_kernel(
    const uint16_t* dY, const uint16_t* X, const uint16_t* W, const float* RInv,
    uint16_t* dX, float* dW, int N, int D) {
    rms_norm_bwd_impl<true>(dY, X, W, RInv, dX, dW, N, D);
}

extern "C" __global__ void rms_norm_bwd_f32_kernel(
    const float* dY, const float* X, const float* W, const float* RInv,
    float* dX, float* dW, int N, int D) {
    rms_norm_bwd_impl<false>(dY, X, W, RInv, dX, dW, N, D);
}

// ---------------------------------------------------------------------------
// 3. Fused SwiGLU Gate: AB [N, 2*F] -> Y [N, F] = silu(A) * B (Forward + Backward)
// ---------------------------------------------------------------------------
template <bool IS_BF16, typename T>
__device__ __forceinline__ void swiglu_fwd_impl(
    const T* __restrict__ AB,  // [N, 2*F]
    T*       __restrict__ Y,   // [N, F]
    int N, int Fdim) {

    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * Fdim;
    if (idx >= total) return;
    size_t row = idx / Fdim;
    size_t col = idx - row * Fdim;
    size_t base = row * (size_t)(2 * Fdim);

    float a = IS_BF16 ? bf16_to_f32((uint16_t)AB[base + col])        : (float)AB[base + col];
    float b = IS_BF16 ? bf16_to_f32((uint16_t)AB[base + Fdim + col]) : (float)AB[base + Fdim + col];
    float sig = 1.0f / (1.0f + __expf(-a));
    float y = (a * sig) * b;
    Y[idx] = IS_BF16 ? (T)f32_to_bf16(y) : (T)y;
}

template <bool IS_BF16, typename T>
__device__ __forceinline__ void swiglu_bwd_impl(
    const T* __restrict__ dY,   // [N, F]
    const T* __restrict__ AB,   // [N, 2*F]
    T*       __restrict__ dAB,  // [N, 2*F]
    int N, int Fdim) {

    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)N * Fdim;
    if (idx >= total) return;
    size_t row = idx / Fdim;
    size_t col = idx - row * Fdim;
    size_t base = row * (size_t)(2 * Fdim);

    float dy = IS_BF16 ? bf16_to_f32((uint16_t)dY[idx])               : (float)dY[idx];
    float a  = IS_BF16 ? bf16_to_f32((uint16_t)AB[base + col])        : (float)AB[base + col];
    float b  = IS_BF16 ? bf16_to_f32((uint16_t)AB[base + Fdim + col]) : (float)AB[base + Fdim + col];
    float sig = 1.0f / (1.0f + __expf(-a));
    float silu_a = a * sig;
    float da = dy * b * sig * (1.0f + a * (1.0f - sig));
    float db = dy * silu_a;

    dAB[base + col]        = IS_BF16 ? (T)f32_to_bf16(da) : (T)da;
    dAB[base + Fdim + col] = IS_BF16 ? (T)f32_to_bf16(db) : (T)db;
}

extern "C" __global__ void swiglu_fwd_bf16_kernel(const uint16_t* AB, uint16_t* Y, int N, int Fdim) {
    swiglu_fwd_impl<true>(AB, Y, N, Fdim);
}
extern "C" __global__ void swiglu_fwd_f32_kernel(const float* AB, float* Y, int N, int Fdim) {
    swiglu_fwd_impl<false>(AB, Y, N, Fdim);
}
extern "C" __global__ void swiglu_bwd_bf16_kernel(const uint16_t* dY, const uint16_t* AB, uint16_t* dAB, int N, int Fdim) {
    swiglu_bwd_impl<true>(dY, AB, dAB, N, Fdim);
}
extern "C" __global__ void swiglu_bwd_f32_kernel(const float* dY, const float* AB, float* dAB, int N, int Fdim) {
    swiglu_bwd_impl<false>(dY, AB, dAB, N, Fdim);
}
