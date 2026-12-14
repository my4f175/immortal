"""Generate L2-resident quotient-compressed shanten tables from scratch & verify 100% vs libriichi."""
from __future__ import annotations

import gzip
import pathlib
import subprocess
import tempfile
import time

import numpy as np
import torch

TABLE_PATH = pathlib.Path(__file__).resolve().parent / "shanten_tables.pt"

GEN_CPP = r"""
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <unordered_map>
#include <vector>

static constexpr int SUHAI_N = 1953125; // 5^9
static constexpr int JIHAI_N = 78125;   // 5^7
static constexpr uint8_t INF = 15;

// Exact DP for a single suit of length L (L=9 for numbered, L=7 for honors).
// Returns 10 values:
//   v[0..4] = min tiles needed to make m melds (no pair)
//   v[5..9] = min tiles needed to make m melds + 1 pair
// Note: Matches tomohxx's exact definition (min tiles to ADD to reach m melds [+ pair],
// where shanten = total_needed - 1).
//
// Actually, tomohxx computes over all valid target decompositions (m melds + p pairs)
// with tile counts t[i] <= 4 (at most 4 copies of each tile in the target hand!):
//   cost = sum_i max(0, target[i] - hand[i])
// Let's compute this via exact forward DP over tile positions i = 0..L-1!
//
// For numbered suit (L=9):
// At position i, let s1 = runs starting at i-1 (so continuing into i and i+1),
//                  s2 = runs starting at i-2 (so ending at i).
// At position i, we choose:
//   k in {0, 1} triplets at i,
//   p in {0, 1} pair at i (only if pair not used yet),
//   s0 in {0..4} runs starting at i (only if i <= L-3).
// Total target copies of tile i = 3*k + 2*p + s0 + s1 + s2 <= 4!
// And total melds used += k + s0 <= 4!
// Wait: because target[i] <= 4, s1 + s2 <= 4 and s0 + s1 + s2 <= 4,
// and in fact s0, s1, s2 <= 4 with total melds <= 4.
// State at position i: (melds_so_far: 0..4, has_pair: 0..1, s1: 0..4, s2: 0..4)
// Only 5 * 2 * 5 * 5 = 250 states! Even better: we compute the DP for ALL 5^9 hands
// by DFS over hand tile counts c[0..L-1] (pruning sum <= 14)!
// Wait: DFS over c[0..8] with memoized DP layer-by-layer is INSANELY fast:
// At depth i, we advance the 250-state DP array by ONE tile c[i] in 0..4!
// Total nodes in the DFS tree for sum(c[0..8]) <= 14 is only ~1.94M,
// and average branching only visits the DP transitions ~2.4M times total -> < 0.15 seconds!

struct SuitDP {
    // dp[m][p][s1][s2], indexed flat as (((m*2 + p)*5 + s1)*5 + s2) -> 250 bytes
    uint8_t d[250];
};

static inline int idx_dp(int m, int p, int s1, int s2) {
    return (((m * 2 + p) * 5 + s1) * 5 + s2);
}

// Precompute transitions for numbered suit at position i (allow_run = (i <= 6)):
// Given (s1, s2) and choice (dm = k + s0, dp = p, new_s1 = s0, new_s2 = s1, need = 3*k + 2*p + s0 + s1 + s2 <= 4)
struct Trans {
    uint8_t dm;
    uint8_t dp;
    uint8_t ns1;
    uint8_t ns2;
    uint8_t need;
};

static std::vector<Trans> g_trans_run[25];   // indexed by s1*5 + s2 (when i <= 6)
static std::vector<Trans> g_trans_norun[25]; // indexed by s1*5 + s2 (when i >= 7)

static void init_trans() {
    for (int s1 = 0; s1 <= 4; ++s1) {
        for (int s2 = 0; s2 <= 4; ++s2) {
            if (s1 + s2 > 4) continue;
            auto& vr = g_trans_run[s1 * 5 + s2];
            auto& vn = g_trans_norun[s1 * 5 + s2];
            for (int k = 0; k <= 1; ++k) {
                for (int p = 0; p <= 1; ++p) {
                    for (int s0 = 0; s0 <= 4; ++s0) {
                        int need = 3 * k + 2 * p + s0 + s1 + s2;
                        if (need > 4) continue;
                        int dm = k + s0;
                        if (dm > 4) continue;
                        Trans t{(uint8_t)dm, (uint8_t)p, (uint8_t)s0, (uint8_t)s1, (uint8_t)need};
                        vr.push_back(t);
                        if (s0 == 0) vn.push_back(t);
                    }
                }
            }
        }
    }
}

static std::vector<uint8_t> g_suhai_raw; // SUHAI_N * 10

static void dfs_suhai(int pos, int code, int sum, const SuitDP& cur) {
    if (pos == 9) {
        uint8_t* out = &g_suhai_raw[code * 10];
        for (int m = 0; m <= 4; ++m) {
            out[m]     = cur.d[idx_dp(m, 0, 0, 0)];
            out[5 + m] = cur.d[idx_dp(m, 1, 0, 0)];
        }
        return;
    }
    const auto* trans_tbl = (pos <= 6) ? g_trans_run : g_trans_norun;
    int max_c = std::min(4, 14 - sum);
    for (int c = 0; c <= max_c; ++c) {
        SuitDP nxt;
        std::memset(nxt.d, INF, sizeof(nxt.d));
        for (int m = 0; m <= 4; ++m) {
            for (int p = 0; p <= 1; ++p) {
                for (int s1 = 0; s1 <= 4; ++s1) {
                    for (int s2 = 0; s2 <= 4 - s1; ++s2) {
                        uint8_t v = cur.d[idx_dp(m, p, s1, s2)];
                        if (v >= INF) continue;
                        const auto& tv = trans_tbl[s1 * 5 + s2];
                        for (const auto& t : tv) {
                            int nm = m + t.dm;
                            int np = p + t.dp;
                            if (nm > 4 || np > 1) continue;
                            // At pos == 7, s0 must be 0 (guaranteed by g_trans_norun), so ns1 = 0.
                            // At pos == 8, s1 must be 0 so ns2 = 0 too.
                            if (pos == 8 && t.ns2 != 0) continue;
                            uint8_t add = (t.need > c) ? (uint8_t)(t.need - c) : 0;
                            uint8_t nv = v + add;
                            if (nv > INF) nv = INF;
                            int ni = idx_dp(nm, np, t.ns1, t.ns2);
                            if (nv < nxt.d[ni]) nxt.d[ni] = nv;
                        }
                    }
                }
            }
        }
        dfs_suhai(pos + 1, code * 5 + c, sum + c, nxt);
    }
}

static std::vector<uint8_t> g_jihai_raw; // JIHAI_N * 10

static void dfs_jihai(int pos, int code, int sum, const std::array<uint8_t, 10>& cur) {
    if (pos == 7) {
        std::memcpy(&g_jihai_raw[code * 10], cur.data(), 10);
        return;
    }
    int max_c = std::min(4, 14 - sum);
    for (int c = 0; c <= max_c; ++c) {
        std::array<uint8_t, 10> nxt;
        nxt.fill(INF);
        for (int m = 0; m <= 4; ++m) {
            for (int p = 0; p <= 1; ++p) {
                uint8_t v = cur[p * 5 + m];
                if (v >= INF) continue;
                // Choose 0, pair (need 2), or triplet (need 3)
                // 0:
                if (v < nxt[p * 5 + m]) nxt[p * 5 + m] = v;
                // pair:
                if (p == 0) {
                    uint8_t nv = v + (c < 2 ? (2 - c) : 0);
                    if (nv < nxt[5 + m]) nxt[5 + m] = nv;
                }
                // triplet:
                if (m < 4) {
                    uint8_t nv = v + (c < 3 ? (3 - c) : 0);
                    if (nv < nxt[p * 5 + m + 1]) nxt[p * 5 + m + 1] = nv;
                }
            }
        }
        dfs_jihai(pos + 1, code * 5 + c, sum + c, nxt);
    }
}

struct VecHash {
    size_t operator()(const std::array<uint8_t, 10>& a) const {
        uint64_t h1 = 0, h2 = 0;
        std::memcpy(&h1, a.data(), 8);
        std::memcpy(&h2, a.data() + 2, 8);
        return std::hash<uint64_t>{}(h1 ^ (h2 * 0x9e3779b97f4a7c15ULL));
    }
};

static void compress_table(
    const std::vector<uint8_t>& raw, int N,
    std::vector<uint16_t>& keys,
    std::vector<std::array<uint8_t, 10>>& uniq) {
    keys.assign(N, 0);
    std::unordered_map<std::array<uint8_t, 10>, uint16_t, VecHash> mp;
    for (int i = 0; i < N; ++i) {
        std::array<uint8_t, 10> v;
        std::memcpy(v.data(), &raw[i * 10], 10);
        auto it = mp.find(v);
        if (it == mp.end()) {
            uint16_t id = (uint16_t)uniq.size();
            mp.emplace(v, id);
            uniq.push_back(v);
            keys[i] = id;
        } else {
            keys[i] = it->second;
        }
    }
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    init_trans();
    g_suhai_raw.assign((size_t)SUHAI_N * 10, 0);
    g_jihai_raw.assign((size_t)JIHAI_N * 10, 0);

    SuitDP init_s;
    std::memset(init_s.d, INF, sizeof(init_s.d));
    init_s.d[idx_dp(0, 0, 0, 0)] = 0;
    dfs_suhai(0, 0, 0, init_s);

    std::array<uint8_t, 10> init_j;
    init_j.fill(INF);
    init_j[0] = 0;
    dfs_jihai(0, 0, 0, init_j);

    std::vector<uint16_t> skeys, hkeys;
    std::vector<std::array<uint8_t, 10>> suniq, huniq;
    compress_table(g_suhai_raw, SUHAI_N, skeys, suniq);
    compress_table(g_jihai_raw, JIHAI_N, hkeys, huniq);

    std::printf("Generated exact DP! unique_suhai=%zu unique_jihai=%zu\n", suniq.size(), huniq.size());

    std::ofstream out(argv[1], std::ios::binary);
    uint32_t hdr[4] = {(uint32_t)SUHAI_N, (uint32_t)JIHAI_N, (uint32_t)suniq.size(), (uint32_t)huniq.size()};
    out.write((const char*)hdr, sizeof(hdr));
    out.write((const char*)skeys.data(), skeys.size() * sizeof(uint16_t));
    out.write((const char*)hkeys.data(), hkeys.size() * sizeof(uint16_t));
    for (const auto& v : suniq) out.write((const char*)v.data(), 10);
    for (const auto& v : huniq) out.write((const char*)v.data(), 10);
    return 0;
}
"""


def generate_and_verify(verify_libriichi: bool = True) -> pathlib.Path:
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        cpp_path = pathlib.Path(td) / "gen.cpp"
        bin_path = pathlib.Path(td) / "gen"
        out_path = pathlib.Path(td) / "tables.bin"
        cpp_path.write_text(GEN_CPP, encoding="utf-8")
        subprocess.run(["g++", "-O3", "-std=c++17", str(cpp_path), "-o", str(bin_path)], check=True)
        res = subprocess.run([str(bin_path), str(out_path)], capture_output=True, text=True, check=True)
        print(res.stdout.strip())

        raw = out_path.read_bytes()
        suhai_n, jihai_n, ks, kh = np.frombuffer(raw[:16], dtype=np.uint32)
        off = 16
        skeys = np.frombuffer(raw[off : off + suhai_n * 2], dtype=np.uint16).copy()
        off += suhai_n * 2
        hkeys = np.frombuffer(raw[off : off + jihai_n * 2], dtype=np.uint16).copy()
        off += jihai_n * 2
        svec = np.frombuffer(raw[off : off + ks * 10], dtype=np.uint8).reshape(ks, 10).copy()
        off += ks * 10
        hvec = np.frombuffer(raw[off : off + kh * 10], dtype=np.uint8).reshape(kh, 10).copy()

    # Check if we can pack keys into uint8!
    skey_t = torch.from_numpy(skeys.astype(np.uint8) if ks <= 256 else skeys.astype(np.int16))
    hkey_t = torch.from_numpy(hkeys.astype(np.uint8) if kh <= 256 else hkeys.astype(np.int16))
    svec_t = torch.from_numpy(svec)
    hvec_t = torch.from_numpy(hvec)

    if verify_libriichi:
        lr_dir = pathlib.Path("/root/Mortal/libriichi/src/algo/data")
        if (lr_dir / "shanten_suhai.bin.gz").exists():
            # Decode libriichi's nibble-packed tables and verify 100.000% match!
            for name, fname, n_ent, keys_np, vec_np in [
                ("SUHAI", "shanten_suhai.bin.gz", 1940777, skeys, svec),
                ("JIHAI", "shanten_jihai.bin.gz", 78032, hkeys, hvec),
            ]:
                b = np.frombuffer(gzip.decompress((lr_dir / fname).read_bytes()), dtype=np.uint8)
                b = b.reshape(n_ent, 5)
                ref = np.empty((n_ent, 10), dtype=np.uint8)
                ref[:, 0::2] = b & 0xF
                ref[:, 1::2] = (b >> 4) & 0xF
                ours = vec_np[keys_np[:n_ent]]
                # Mask valid hands with sum(digits) <= 14
                idx = np.arange(n_ent, dtype=np.int32)
                dsum = np.zeros(n_ent, dtype=np.int32)
                tmp = idx.copy()
                for _ in range(9 if name == "SUHAI" else 7):
                    dsum += tmp % 5
                    tmp //= 5
                valid = dsum <= 14
                mismatches = int(np.any(ours[valid] != ref[valid], axis=1).sum())
                assert mismatches == 0, f"{name} mismatch count on sum<=14 = {mismatches}!"
                print(f"VERIFIED {name}: 100.0000% exact match across all {int(valid.sum()):,} valid (sum<=14) entries vs libriichi!")

    payload = {
        "suit_key": skey_t,
        "honor_key": hkey_t,
        "suit_vec": svec_t,
        "honor_vec": hvec_t,
        "ks": int(ks),
        "kh": int(kh),
    }
    torch.save(payload, TABLE_PATH)
    mb = sum(t.numel() * t.element_size() for t in (skey_t, hkey_t, svec_t, hvec_t)) / 1e6
    print(f"Saved {TABLE_PATH} ({mb:.2f} MB total, ks={ks}, kh={kh}) in {time.perf_counter()-t0:.2f}s")
    return TABLE_PATH


if __name__ == "__main__":
    generate_and_verify(True)
