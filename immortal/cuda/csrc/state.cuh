#pragma once
#include "shanten.cuh"
#include "agari.cuh"

// =========================================================================
// Immortal GPU Tenhou 4P Red Hanchan State & Constants
// =========================================================================
// Tile encoding:
//   0..8   : 1m..9m  (5m = 4)
//   9..17  : 1p..9p  (5p = 13)
//   18..26 : 1s..9s  (5s = 22)
//   27..30 : E, S, W, N
//   31..33 : P (Haku), F (Hatsu), C (Chun)
// Physical tile ID: 0..135 -> tile34 = id >> 2, copy = id & 3
// Red fives (akadora): physical IDs 16 (5mr), 52 (5pr), 88 (5sr) -> copy==0 on {4,13,22}

static constexpr int NUM_ACTIONS = 85;
// Actions:
//   0..33  : Discard tile 0..33 (non-red if 5)
//   34..36 : Discard red 5 (34=5mr, 35=5pr, 36=5sr)
//   37     : Declare Riichi (transitions to PHASE_RIICHI_DISCARD)
//   38..40 : Chi Low/Mid/High (normal 5)
//   41..43 : Chi Low/Mid/High (using red 5)
//   44     : Pon (normal 5, or red if only red available)
//   45     : Pon (explicitly using red 5 when holding both normal & red)
//   46     : Daiminkan (response)
//   47..80 : Ankan / Kakan of tile 0..33 (during turn)
//   81     : Tsumo Agari
//   82     : Ron Agari
//   83     : Kyuushu Kyuuhai
//   84     : Pass (decline response)

static constexpr uint8_t PHASE_TURN              = 0;
static constexpr uint8_t PHASE_RIICHI_DISCARD    = 1;
static constexpr uint8_t PHASE_POST_CALL_DISCARD = 2;
static constexpr uint8_t PHASE_RESPONSE          = 3;
static constexpr uint8_t PHASE_DONE              = 4;

// Meld types packed into uint32_t:
//   bits  0..2  : type (1=CHI, 2=PON, 3=DAIMINKAN, 4=KAKAN, 5=ANKAN)
//   bits  3..8  : base_tile (lowest tile for CHI, tile for PON/KAN)
//   bits  9..14 : called_tile (0..33)
//   bits 15..16 : from_rel (1=shimo, 2=toimen, 3=kami, 0=self)
//   bits 17..19 : aka_mask (bit0=5m, bit1=5p, bit2=5s)
//   bits 20..21 : called_pos (for CHI: 0/1/2 = low/mid/high; for KAKAN/PON: called aka bit)
//   bit  22     : called_is_aka
static constexpr uint8_t MELD_CHI       = 1;
static constexpr uint8_t MELD_PON       = 2;
static constexpr uint8_t MELD_DAIMINKAN = 3;
static constexpr uint8_t MELD_KAKAN     = 4;
static constexpr uint8_t MELD_ANKAN     = 5;

__device__ __forceinline__ uint32_t pack_meld(
    uint8_t type, uint8_t base_tile, uint8_t called_tile, uint8_t from_rel,
    uint8_t aka_mask, uint8_t called_pos, uint8_t called_is_aka) {
    return ((uint32_t)type & 7u)
         | (((uint32_t)base_tile & 63u) << 3)
         | (((uint32_t)called_tile & 63u) << 9)
         | (((uint32_t)from_rel & 3u) << 15)
         | (((uint32_t)aka_mask & 7u) << 17)
         | (((uint32_t)called_pos & 3u) << 20)
         | (((uint32_t)called_is_aka & 1u) << 22);
}
__device__ __forceinline__ uint8_t meld_type(uint32_t m)      { return (uint8_t)(m & 7u); }
__device__ __forceinline__ uint8_t meld_base(uint32_t m)      { return (uint8_t)((m >> 3) & 63u); }
__device__ __forceinline__ uint8_t meld_called(uint32_t m)    { return (uint8_t)((m >> 9) & 63u); }
__device__ __forceinline__ uint8_t meld_from_rel(uint32_t m)  { return (uint8_t)((m >> 15) & 3u); }
__device__ __forceinline__ uint8_t meld_aka_mask(uint32_t m)  { return (uint8_t)((m >> 17) & 7u); }

// Compact public event log entry (uint32_t) for Transformer / Epsilon-Prism compatibility:
//   bits  0..1  : kind (0=DISCARD, 1=MELD, 2=KAN_DORA)
//   bits  2..3  : seat (0..3 absolute)
//   bits  4..9  : tile (0..33; for MELD: base_tile)
//   bit  10     : aka
//   bit  11     : tsumogiri (DISCARD) / called_is_aka (MELD)
//   bit  12     : riichi_decl (DISCARD)
//   bits 13..15 : called_by_plus1 (DISCARD: 0=none, 1..4=seat+1) / meld_type (MELD: 1..5)
//   bits 16..21 : called_tile (MELD)
//   bits 22..23 : from_rel (MELD)
//   bits 24..31 : link_event_idx (0..159, 255=none)
static constexpr int MAX_EVENTS = 160;
static constexpr int MAX_DISCARDS = 24;

__device__ __forceinline__ uint32_t pack_discard_event(
    uint8_t seat, uint8_t tile, uint8_t aka, uint8_t tsumogiri, uint8_t riichi) {
    return 0u
         | (((uint32_t)seat & 3u) << 2)
         | (((uint32_t)tile & 63u) << 4)
         | (((uint32_t)aka & 1u) << 10)
         | (((uint32_t)tsumogiri & 1u) << 11)
         | (((uint32_t)riichi & 1u) << 12)
         | (255u << 24);
}

__device__ __forceinline__ uint32_t pack_meld_event(
    uint8_t seat, uint8_t mtype, uint8_t base_tile, uint8_t called_tile,
    uint8_t from_rel, uint8_t aka, uint8_t called_aka, uint8_t link_idx) {
    return 1u
         | (((uint32_t)seat & 3u) << 2)
         | (((uint32_t)base_tile & 63u) << 4)
         | (((uint32_t)aka & 1u) << 10)
         | (((uint32_t)called_aka & 1u) << 11)
         | (((uint32_t)mtype & 7u) << 13)
         | (((uint32_t)called_tile & 63u) << 16)
         | (((uint32_t)from_rel & 3u) << 22)
         | (((uint32_t)link_idx & 255u) << 24);
}

__device__ __forceinline__ uint32_t pack_dora_event(uint8_t tile) {
    return 2u | (((uint32_t)tile & 63u) << 4) | (255u << 24);
}

__device__ __forceinline__ bool is_red_phys(uint8_t phys) {
    return (phys == 16 || phys == 52 || phys == 88);
}

__device__ __forceinline__ int red_suit_of_tile(uint8_t tile34) {
    if (tile34 == 4) return 0;
    if (tile34 == 13) return 1;
    if (tile34 == 22) return 2;
    return -1;
}

__device__ __forceinline__ uint8_t dora_next(uint8_t ind34) {
    if (ind34 < 27) {
        uint8_t s = ind34 / 9;
        uint8_t n = ind34 % 9;
        return s * 9 + ((n == 8) ? 0 : (n + 1));
    }
    if (ind34 < 31) return 27 + ((ind34 - 27 + 1) & 3);
    return 31 + ((ind34 - 31 + 1) % 3);
}

__device__ __forceinline__ uint64_t splitmix64(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

// Per-table complete state (~1.6 KB, 8-byte aligned).
struct alignas(8) TableState {
    uint64_t seed;              // Game seed (fixed per game; round wall derived from seed + round_seq)
    uint64_t wait_mask[4];      // Cached 34-bit wait mask for each seat (valid when 13-tile hand)
    uint64_t river_mask[4];     // 34-bit mask of all tiles ever discarded by seat (for discard furiten)

    int32_t  scores[4];         // Current scores (start 25000)
    uint32_t melds[4][4];       // Packed melds per seat
    uint32_t events[MAX_EVENTS];// Compact public event stream for current round

    uint16_t discards[4][MAX_DISCARDS]; // Packed discard: bits0-5 tile, bit6 aka, bit7 tsumogiri, bit8 riichi, bit9 called

    uint8_t  wall[136];         // Physical tile IDs 0..135 (0..13 dead wall, 14..135 live wall)
    uint8_t  hands[4][34];      // Concealed tile counts (de-akaized)
    uint8_t  hand_aka[4];       // 3-bit mask of red 5s held in concealed hand
    uint8_t  meld_cnt[4];       // Total melds (open + ankan)
    uint8_t  open_meld_cnt[4];  // Open melds (chi + pon + daiminkan + kakan) -> is_menzen == (open_meld_cnt==0)
    uint8_t  discard_cnt[4];
    uint8_t  riichi[4];         // 0=none, 1=riichi, 2=double_riichi
    uint8_t  ippatsu[4];        // 0 or 1
    uint8_t  furiten_temp[4];   // Same-turn missed ron furiten
    uint8_t  furiten_riichi[4]; // Permanent post-riichi missed ron furiten
    uint8_t  first_turn_open[4];// 1 until seat's first discard (for tenhou/chiihou/double-riichi/kyuushu)
    uint8_t  nagashi_ok[4];     // 1 while all discards by seat are terminal/honor and none called
    uint8_t  pao_daisangen[4];  // 0..3 seat who fed 3rd dragon meld, 255=none
    uint8_t  pao_daisuushii[4]; // 0..3 seat who fed 4th wind meld, 255=none
    uint8_t  dragon_melds[4];   // Count of dragon open/ankan melds
    uint8_t  wind_melds[4];     // Count of wind open/ankan melds

    // Round & turn state
    uint16_t event_cnt;
    uint16_t round_seq;         // Monotonic round counter (0,1,2,...) used for deterministic wall shuffle
    uint16_t step_cnt;          // Total steps taken in game
    uint8_t  kyoku;             // 0..3 East 1-4, 4..7 South 1-4, 8..11 West 1-4
    uint8_t  honba;
    uint8_t  kyotaku;
    uint8_t  dealer;            // 0..3 (= kyoku & 3)
    uint8_t  live_idx;          // Next live wall index to draw (starts at 66, max 136 - kan_cnt)
    uint8_t  kan_cnt;           // 0..4 total kans made this round
    uint8_t  kan_owner_mask;    // 4-bit mask of which seats declared a kan (for suukaikan)
    uint8_t  dora_cnt;          // 1..5 revealed dora indicators
    uint8_t  deferred_dora;     // Pending kan dora flips (flipped after next discard)
    uint8_t  phase;             // PHASE_TURN / PHASE_RIICHI_DISCARD / PHASE_POST_CALL_DISCARD / PHASE_RESPONSE / PHASE_DONE
    uint8_t  current_player;    // 0..3 who must act next
    uint8_t  turn_actor;        // 0..3 whose turn / discard triggered response
    uint8_t  last_draw_tile;    // 0..33 tile just drawn by turn_actor (255=none)
    uint8_t  last_draw_aka;     // 0/1
    uint8_t  last_discard_tile; // 0..33 tile just discarded (or kakan/ankan tile for chankan)
    uint8_t  last_discard_aka;  // 0/1
    uint8_t  last_discard_riichi;// 0/1 whether current discard is a riichi declaration pending stick payment
    uint8_t  last_discard_event;// event_cnt index of last discard
    uint8_t  is_rinshan;        // 1 if current draw is rinshan
    uint8_t  is_chankan;        // 0=normal discard response, 1=kakan chankan, 2=ankan kokushi chankan
    uint8_t  any_call_made;     // 1 if any chi/pon/kan happened this round (cancels double riichi/tenhou/chiihou/kyuushu/suufon)
    uint8_t  first_wind_tile;   // First discard wind tile (27..30) for suufon renda check, 255=broken
    uint8_t  first_wind_cnt;    // Count of consecutive identical winds in first cycle
    uint8_t  kuikae_forbid1;    // Forbidden discard tile after chi/pon (255=none)
    uint8_t  kuikae_forbid2;    // Second forbidden discard tile after chi (255=none)
    uint8_t  pending_resp_mask; // 4-bit mask of seats still to respond in PHASE_RESPONSE
    uint8_t  resp_actions[4];   // Chosen response action per seat (84=pass)
    uint8_t  round_mode;        // 0=single, 1=east (tonpuu), 2=half (hanchan)
    uint8_t  done;              // 0 or 1
    uint8_t  ranks[4];          // Final rank 0..3 (valid when done==1)
    uint8_t  stat_round_fuuro[4]; // 1 if seat made an open call this round
    uint16_t stat_rounds;
    uint16_t stat_agari[4];
    uint16_t stat_houjuu[4];
    uint16_t stat_riichi[4];
    uint16_t stat_fuuro[4];
    int32_t  stat_agari_pts[4];
};

__device__ __forceinline__ int live_tiles_left(const TableState& st) {
    int end = 136 - (int)st.kan_cnt;
    return (end > (int)st.live_idx) ? (end - (int)st.live_idx) : 0;
}

__device__ __forceinline__ uint8_t bakaze_of(const TableState& st) {
    return (uint8_t)(27 + (st.kyoku >> 2)); // 0..3->E(27), 4..7->S(28), 8..11->W(29)
}

__device__ __forceinline__ uint8_t jikaze_of(const TableState& st, int seat) {
    return (uint8_t)(27 + ((seat - (int)st.dealer + 4) & 3));
}

__device__ __forceinline__ void compute_ranks(const int32_t scores[4], uint8_t ranks[4]) {
    // Tenhou tie-break: lower seat index (closer to starting East seat 0) wins ties.
    for (int i = 0; i < 4; ++i) {
        uint8_t r = 0;
        for (int j = 0; j < 4; ++j) {
            if (j == i) continue;
            if (scores[j] > scores[i] || (scores[j] == scores[i] && j < i)) r++;
        }
        ranks[i] = r;
    }
}

__device__ __noinline__ void init_round(TableState& st, const ShantenTables& tbl) {
    // Deterministic Fisher-Yates shuffle of 136 physical tiles from (seed, round_seq)
    for (int i = 0; i < 136; ++i) st.wall[i] = (uint8_t)i;
    uint64_t rng = st.seed ^ ((uint64_t)(st.round_seq + 1) * 0x9e3779b97f4a7c15ULL);
    for (int i = 135; i > 0; --i) {
        uint64_t r = splitmix64(rng);
        int j = (int)(r % (uint64_t)(i + 1));
        uint8_t tmp = st.wall[i];
        st.wall[i] = st.wall[j];
        st.wall[j] = tmp;
    }

    for (int p = 0; p < 4; ++p) {
        for (int t = 0; t < 34; ++t) st.hands[p][t] = 0;
        st.hand_aka[p] = 0;
        st.meld_cnt[p] = 0;
        st.open_meld_cnt[p] = 0;
        st.discard_cnt[p] = 0;
        st.riichi[p] = 0;
        st.ippatsu[p] = 0;
        st.furiten_temp[p] = 0;
        st.furiten_riichi[p] = 0;
        st.first_turn_open[p] = 1;
        st.nagashi_ok[p] = 1;
        st.pao_daisangen[p] = 255;
        st.pao_daisuushii[p] = 255;
        st.dragon_melds[p] = 0;
        st.wind_melds[p] = 0;
        st.wait_mask[p] = 0ULL;
        st.river_mask[p] = 0ULL;
        st.resp_actions[p] = 84;
    }

    st.stat_rounds++;
    for (int p = 0; p < 4; ++p) st.stat_round_fuuro[p] = 0;
    st.dealer = st.kyoku & 3;
    st.event_cnt = 0;
    st.kan_cnt = 0;
    st.kan_owner_mask = 0;
    st.dora_cnt = 1;
    st.deferred_dora = 0;
    st.any_call_made = 0;
    st.first_wind_tile = 255;
    st.first_wind_cnt = 0;
    st.kuikae_forbid1 = 255;
    st.kuikae_forbid2 = 255;
    st.pending_resp_mask = 0;
    st.last_discard_tile = 255;
    st.last_discard_aka = 0;
    st.last_discard_riichi = 0;
    st.last_discard_event = 255;
    st.is_rinshan = 0;
    st.is_chankan = 0;

    // Deal 13 tiles to each player starting from dealer (wall[14..65])
    int idx = 14;
    for (int p_off = 0; p_off < 4; ++p_off) {
        int p = (st.dealer + p_off) & 3;
        for (int k = 0; k < 13; ++k) {
            uint8_t phys = st.wall[idx++];
            uint8_t t34 = phys >> 2;
            st.hands[p][t34]++;
            if (is_red_phys(phys)) st.hand_aka[p] |= (1u << red_suit_of_tile(t34));
        }
        st.wait_mask[p] = calc_wait_mask(tbl, st.hands[p], 4);
    }

    // Dealer draws 14th tile (wall[66])
    uint8_t dphys = st.wall[idx++];
    uint8_t dt34 = dphys >> 2;
    st.hands[st.dealer][dt34]++;
    if (is_red_phys(dphys)) st.hand_aka[st.dealer] |= (1u << red_suit_of_tile(dt34));

    st.live_idx = (uint8_t)idx; // 67
    st.turn_actor = st.dealer;
    st.current_player = st.dealer;
    st.last_draw_tile = dt34;
    st.last_draw_aka = is_red_phys(dphys) ? 1 : 0;
    st.phase = PHASE_TURN;
}

__device__ __forceinline__ void init_game(TableState& st, uint64_t seed, uint8_t round_mode, const ShantenTables& tbl) {
    st.seed = seed;
    st.round_mode = round_mode;
    st.round_seq = 0;
    st.step_cnt = 0;
    st.kyoku = 0;
    st.honba = 0;
    st.kyotaku = 0;
    st.done = 0;
    st.stat_rounds = 0;
    for (int i = 0; i < 4; ++i) {
        st.scores[i] = 25000;
        st.ranks[i] = (uint8_t)i;
        st.stat_agari[i] = 0;
        st.stat_houjuu[i] = 0;
        st.stat_riichi[i] = 0;
        st.stat_fuuro[i] = 0;
        st.stat_agari_pts[i] = 0;
    }
    init_round(st, tbl);
}
