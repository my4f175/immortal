// Native GPU CUDA NVRTC kernels for zero-CPU-copy Miai (`mikiri_v1`) observation projection.
#include "miai_proj.cuh"

extern "C" __global__ void miai_query_engine_bytes_kernel(int32_t* out_bytes) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        out_bytes[0] = static_cast<int32_t>(sizeof(miai_native::MiaiStreamEngine));
    }
}

extern "C" __global__ void miai_init_engine_slots_kernel(
    uint8_t* engines_raw,
    const int32_t* ring_ids,
    const int32_t* viewers,
    const uint8_t* east_only_arr,
    int32_t r0, int32_t r1, int32_t r2, int32_t r3,
    int32_t count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    auto* engines = reinterpret_cast<miai_native::MiaiStreamEngine*>(engines_raw);
    int32_t reward[4] = {r0, r1, r2, r3};
    miai_native::miai_engine_init(engines[ring_ids[i]], viewers[i], east_only_arr[i] != 0u, reward);
}

extern "C" __global__ void miai_reset_engine_slots_kernel(
    uint8_t* engines_raw,
    const int32_t* ring_ids,
    int32_t count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    auto* engines = reinterpret_cast<miai_native::MiaiStreamEngine*>(engines_raw);
    miai_native::miai_engine_reset(engines[ring_ids[i]]);
}

extern "C" __global__ void miai_sync_immortal_kernel(
    uint8_t* engines_raw,
    const uint8_t* env_states,
    int32_t state_bytes,
    const int32_t* env_ids,
    const int32_t* ring_ids,
    int16_t* out_cells,
    uint8_t* out_masks,
    int32_t* out_n_frames,
    int32_t* out_ring_reset,
    int32_t max_frames,
    int32_t M
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    auto* engines = reinterpret_cast<miai_native::MiaiStreamEngine*>(engines_raw);
    miai_native::MiaiStreamEngine& eng = engines[ring_ids[i]];
    const uint8_t* st_ptr = env_states + static_cast<size_t>(env_ids[i]) * static_cast<size_t>(state_bytes);
    int16_t* c_ptr = out_cells + static_cast<size_t>(i) * static_cast<size_t>(max_frames) * (39 * 72);
    uint8_t* m_ptr = out_masks + static_cast<size_t>(i) * static_cast<size_t>(max_frames) * 684;
    int32_t nf = 0;
    int32_t rr = 0;
    miai_native::miai_engine_sync_immortal(eng, st_ptr, c_ptr, m_ptr, max_frames, nf, rr);
    out_n_frames[i] = nf;
    out_ring_reset[i] = rr;
}


extern "C" __global__ void miai_stateless_project_kernel(
    const uint8_t* env_states,
    int32_t state_bytes,
    const int32_t* env_ids,
    int32_t use_env_ids,
    int32_t r0, int32_t r1, int32_t r2, int32_t r3,
    int16_t* out_cells,
    int32_t M
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= M) return;
    int32_t b = use_env_ids ? env_ids[i] : i;
    const uint8_t* st_ptr = env_states + static_cast<size_t>(b) * static_cast<size_t>(state_bytes);
    int16_t* c_ptr = out_cells + static_cast<size_t>(i) * (39 * 72);
    miai_native::miai_stateless_project_immortal(st_ptr, r0, r1, r2, r3, c_ptr);
}
