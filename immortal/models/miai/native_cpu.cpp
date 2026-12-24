// Native CPU shared library wrapper around immortal/cuda/csrc/miai_proj.cuh.
// Zero external dependencies (no mikiri, no JSON, no GPU).
#include "../../cuda/csrc/miai_proj.cuh"

extern "C" {

int32_t miai_native_engine_bytes(void) {
    return static_cast<int32_t>(sizeof(miai_native::MiaiStreamEngine));
}

void miai_native_init_engine(
    uint8_t* eng_buf, int32_t viewer, int32_t east_only,
    int32_t r0, int32_t r1, int32_t r2, int32_t r3
) {
    int32_t reward[4] = {r0, r1, r2, r3};
    auto* eng = reinterpret_cast<miai_native::MiaiStreamEngine*>(eng_buf);
    miai_native::miai_engine_init(*eng, viewer, east_only != 0, reward);
}

void miai_native_reset_engine(uint8_t* eng_buf) {
    auto* eng = reinterpret_cast<miai_native::MiaiStreamEngine*>(eng_buf);
    miai_native::miai_engine_reset(*eng);
}

int32_t miai_native_get_pending_riichi(const uint8_t* eng_buf) {
    const auto* eng = reinterpret_cast<const miai_native::MiaiStreamEngine*>(eng_buf);
    return eng->pending_riichi_discard;
}

void miai_native_set_pending_riichi(uint8_t* eng_buf, int32_t disc) {
    auto* eng = reinterpret_cast<miai_native::MiaiStreamEngine*>(eng_buf);
    eng->pending_riichi_discard = disc;
}

void miai_native_sync_immortal(
    uint8_t* eng_buf,
    const uint8_t* raw_table_state,
    int16_t* out_cells,
    uint8_t* out_masks,
    int32_t max_frames,
    int32_t* out_n_frames,
    int32_t* out_ring_reset
) {
    auto* eng = reinterpret_cast<miai_native::MiaiStreamEngine*>(eng_buf);
    int32_t nf = 0, rr = 0;
    miai_native::miai_engine_sync_immortal(*eng, raw_table_state, out_cells, out_masks, max_frames, nf, rr);
    *out_n_frames = nf;
    *out_ring_reset = rr;
}

void miai_native_compute_dp(
    const int32_t* hand34,
    const uint16_t* melds4,
    int32_t meld_count,
    int32_t seat_wind,
    int32_t round_wind,
    int8_t* out_tile_struct,
    int8_t* out_seat_yaku,
    uint64_t* out_waits
) {
    auto res = miai_native::compute_private_distances(
        hand34, melds4, meld_count, seat_wind, round_wind, false, 0
    );
    for (int t = 0; t < 34; ++t) {
        for (int f = 0; f < 16; ++f) {
            out_tile_struct[t * 16 + f] = res.tile_struct[t][f];
        }
        out_waits[t] = res.waits_after_discard[t];
    }
    for (int f = 0; f < 16; ++f) out_seat_yaku[f] = res.seat_yaku[f];
    out_waits[34] = res.waits_current;
}

}  // extern "C"
