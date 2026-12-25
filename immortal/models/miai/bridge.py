"""Native ImmortalEnv <-> Miai (`mikiri_v1`) bridge with ZERO external `/root/mikiri` dependency.

Provides:
  - Built-in 4P bot reward profiles (`H`/`C` = Tenhou Houou `[3,3,9,1]`, `B` = `[6,6,6,1]`, `A` = `[9,3,3,1]`).
  - Exact byte-aligned `TABLE_STATE_DTYPE` (`sizeof == 1408`) matching `immortal/cuda/csrc/state.cuh`.
  - Bidirectional `684 <-> 85` action mapping and strict legal-mask intersection.
  - `NativeCPUSyncer`: zero-JSON native C++ syncer (`_miai_native.so`, auto-compiled from
    `native_cpu.cpp` + `immortal/cuda/csrc/miai_proj.cuh`).
  - `NativeGPUSyncer`: 100% pure-GPU NVRTC CUDA kernel syncer (`immortal/cuda/csrc/miai_tokenize.cu`)
    operating directly on GPU `env.states` VRAM with zero host-device copies of `TableState` / `cells`.
"""
from __future__ import annotations

import ctypes
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

# ---------------------------------------------------------------------------
# Built-in 4P bot reward weights (eliminates external mikiri.json dependency)
# ---------------------------------------------------------------------------
MIAI_BOT_REWARDS: Dict[str, Tuple[int, int, int, int]] = {
    "A": (9, 3, 3, 1),  # Top-heavy
    "B": (6, 6, 6, 1),  # Equal gaps (+45 / +15 / -15 / -45)
    "C": (3, 3, 9, 1),  # Tenhou Houou (+90 / +45 / 0 / -135)
    "H": (3, 3, 9, 1),  # Tenhou Houou (+90 / +45 / 0 / -135, default)
}

# ---------------------------------------------------------------------------
# Tile formatting helpers (useful for diagnostics & tests)
# ---------------------------------------------------------------------------
_SUIT_CHARS = ("m", "p", "s")
_HONOR_STRS = ("E", "S", "W", "N", "P", "F", "C")
_RED_TILE34 = {4: "5mr", 13: "5pr", 22: "5sr"}
_RED_PHYS = {16, 52, 88}


def tile34_to_mjai(t34: int, aka: bool = False) -> str:
    if aka and t34 in _RED_TILE34:
        return _RED_TILE34[t34]
    if t34 < 27:
        return f"{(t34 % 9) + 1}{_SUIT_CHARS[t34 // 9]}"
    return _HONOR_STRS[t34 - 27]


def phys_to_mjai(phys: int) -> str:
    return tile34_to_mjai(phys >> 2, aka=(phys in _RED_PHYS))


# ---------------------------------------------------------------------------
# Exact byte layout of `struct alignas(8) TableState` (immortal/cuda/csrc/state.cuh)
# ---------------------------------------------------------------------------
TABLE_STATE_SIZE = 1408
TABLE_STATE_DTYPE = np.dtype(
    {
        "names": [
            "seed", "scores", "melds", "events", "wall", "hands", "hand_aka",
            "meld_cnt", "riichi", "event_cnt", "round_seq", "step_cnt", "kyoku",
            "honba", "kyotaku", "dealer", "live_idx", "kan_cnt", "dora_cnt",
            "deferred_dora", "phase", "current_player", "turn_actor",
            "last_draw_tile", "last_draw_aka", "last_discard_tile",
            "last_discard_aka", "last_discard_riichi", "is_rinshan",
            "is_chankan", "round_mode", "done",
        ],
        "formats": [
            "<u8", "(4,)<i4", "(4,4)<u4", "(160,)<u4", "(136,)u1", "(4,34)u1", "(4,)u1",
            "(4,)u1", "(4,)u1", "<u2", "<u2", "<u2", "u1",
            "u1", "u1", "u1", "u1", "u1", "u1",
            "u1", "u1", "u1", "u1",
            "u1", "u1", "u1",
            "u1", "u1", "u1",
            "u1", "u1", "u1",
        ],
        "offsets": [
            0, 72, 88, 152, 984, 1120, 1256,
            1260, 1272, 1312, 1314, 1316, 1318,
            1319, 1320, 1321, 1322, 1323, 1325,
            1326, 1327, 1328, 1329,
            1330, 1331, 1332,
            1333, 1334, 1336,
            1337, 1348, 1349,
        ],
        "itemsize": TABLE_STATE_SIZE,
    }
)


def view_table_states(states_u8: np.ndarray) -> np.ndarray:
    """Zero-copy structured view of raw `[M, 1408]` uint8 TableState buffer."""
    arr = np.ascontiguousarray(states_u8, dtype=np.uint8)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.shape[1] != TABLE_STATE_SIZE:
        raise ValueError(f"Expected TableState width {TABLE_STATE_SIZE}, got {arr.shape[1]}")
    return arr.view(TABLE_STATE_DTYPE).reshape(arr.shape[0])


# ---------------------------------------------------------------------------
# Bidirectional action mapping: Miai 684 <-> ImmortalEnv 85
# ---------------------------------------------------------------------------
_RED_TILE_TO_IMM_DISCARD = {4: 34, 13: 35, 22: 36}


def miai_684_to_immortal_85(action_684: int) -> Tuple[int, int]:
    """Translate a Miai 684 action ID into `(immortal_action_85, pending_riichi_discard)`."""
    a = int(action_684)
    if a == 680:
        return 84, -1
    if a == 681:
        return 83, -1
    if a >= 680:
        return 84, -1

    tile = a // 20
    fam = a % 20
    if fam in (0, 2):
        return tile, -1
    if fam in (1, 3):
        return _RED_TILE_TO_IMM_DISCARD.get(tile, tile), -1
    if fam in (4, 6):
        return 37, tile
    if fam in (5, 7):
        return 37, _RED_TILE_TO_IMM_DISCARD.get(tile, tile)
    if fam == 8:
        return 47 + tile, -1
    if fam == 9:
        return 81, -1
    if fam == 10:
        return 82, -1
    if fam == 11:
        return 44, -1
    if fam == 12:
        return 45, -1
    if fam == 13:
        return 46, -1
    if fam == 14:
        return 38, -1
    if fam == 15:
        return 39, -1
    if fam == 16:
        return 40, -1
    if fam == 17:
        return 41, -1
    if fam == 18:
        return 42, -1
    if fam == 19:
        return 43, -1
    return 84, -1


# Precomputed static lookup tables for fast vectorized mask intersection on CPU or GPU
_MAP_684_TO_85_NP = np.array([miai_684_to_immortal_85(a)[0] for a in range(684)], dtype=np.int64)
_MAP_684_TO_RIICHI_DISC_NP = np.array([miai_684_to_immortal_85(a)[1] for a in range(684)], dtype=np.int64)
_IS_PON_RED_684_NP = np.array([(a < 680 and (a % 20) == 12) for a in range(684)], dtype=np.bool_)
_IS_VALID_ACT_684_NP = np.array([a < 682 for a in range(684)], dtype=np.bool_)


def immortal_85_mask_to_miai_684_mask(
    imm_mask_85: np.ndarray,
    miai_mask_684: np.ndarray,
) -> np.ndarray:
    """Vectorized intersection of Miai's 684 legal mask with ImmortalEnv's 85 legal mask."""
    imm_ok = imm_mask_85[_MAP_684_TO_85_NP] > 0
    if imm_mask_85[44] > 0:
        imm_ok = imm_ok | _IS_PON_RED_684_NP
    return ((miai_mask_684 > 0) & _IS_VALID_ACT_684_NP & imm_ok).astype(np.uint8)


def immortal_85_mask_to_miai_684_mask_torch(
    imm_mask_85: torch.Tensor,      # [M, 85] uint8/bool on any device
    miai_mask_684: torch.Tensor,    # [M, 684] uint8/bool on same device
    map_684_to_85: torch.Tensor,    # [684] int64 on same device
    is_pon_red: torch.Tensor,       # [684] bool on same device
    is_valid_684: torch.Tensor,     # [684] bool on same device
) -> torch.Tensor:
    """Batched GPU/CPU vectorized intersection of `[M, 85]` and `[M, 684]` legal masks."""
    imm_b = imm_mask_85 > 0
    mapped_ok = imm_b[:, map_684_to_85]  # [M, 684]
    pon44_ok = imm_b[:, 44:45] & is_pon_red.unsqueeze(0)
    return (miai_mask_684 > 0) & is_valid_684.unsqueeze(0) & (mapped_ok | pon44_ok)


# ---------------------------------------------------------------------------
# Native CPU Syncer (`immortal/models/miai/_miai_native.so`, zero mikiri)
# ---------------------------------------------------------------------------
_THIS_DIR = Path(__file__).resolve().parent
_CSRC_DIR = Path(__file__).resolve().parents[2] / "cuda/csrc"
_NATIVE_SO_PATH = _THIS_DIR / "_miai_native.so"
_NATIVE_CPU_LIB: Optional[ctypes.CDLL] = None


def get_native_cpu_lib() -> ctypes.CDLL:
    """Load (or compile on-demand) Immortal's self-contained native C++ Miai projector."""
    global _NATIVE_CPU_LIB
    if _NATIVE_CPU_LIB is None:
        src_cpp = _THIS_DIR / "native_cpu.cpp"
        hdr_proj = _CSRC_DIR / "miai_proj.cuh"
        hdr_dp = _CSRC_DIR / "miai_dp.cuh"
        need_build = (not _NATIVE_SO_PATH.exists()) or (
            max(src_cpp.stat().st_mtime, hdr_proj.stat().st_mtime, hdr_dp.stat().st_mtime)
            > _NATIVE_SO_PATH.stat().st_mtime
        )
        if need_build:
            subprocess.run(
                [
                    "g++", "-std=c++17", "-O3", "-fPIC", "-shared",
                    str(src_cpp), "-o", str(_NATIVE_SO_PATH),
                ],
                check=True,
            )
        lib = ctypes.CDLL(str(_NATIVE_SO_PATH))
        lib.miai_native_engine_bytes.restype = ctypes.c_int32
        lib.miai_native_init_engine.argtypes = [
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_int32, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ]
        lib.miai_native_reset_engine.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
        lib.miai_native_get_pending_riichi.argtypes = [ctypes.POINTER(ctypes.c_uint8)]
        lib.miai_native_get_pending_riichi.restype = ctypes.c_int32
        lib.miai_native_set_pending_riichi.argtypes = [ctypes.POINTER(ctypes.c_uint8), ctypes.c_int32]
        lib.miai_native_sync_immortal.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.miai_native_compute_dp.argtypes = [
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_int8), ctypes.POINTER(ctypes.c_uint64),
        ]
        _NATIVE_CPU_LIB = lib
    return _NATIVE_CPU_LIB


@dataclass
class _NativeCPUStream:
    buf: np.ndarray  # [engine_bytes] uint8
    ring_idx: int
    seat: int
    east_only: bool


class NativeCPUSyncer:
    """Zero-JSON native C++ stream syncer using Immortal's own `_miai_native.so`."""

    def __init__(self, bot: str = "H", east_only: bool = False, max_frames_per_sync: int = 32) -> None:
        if bot not in MIAI_BOT_REWARDS:
            raise ValueError(f"Unknown bot={bot!r}, expected one of {list(MIAI_BOT_REWARDS)}")
        self.lib = get_native_cpu_lib()
        self.engine_bytes = int(self.lib.miai_native_engine_bytes())
        self.bot = str(bot)
        self.reward = MIAI_BOT_REWARDS[self.bot]
        self.east_only = bool(east_only)
        self.max_frames = int(max_frames_per_sync)
        self.streams: Dict[Tuple[int, int], _NativeCPUStream] = {}
        self._next_ring_idx = 0
        self._scratch_cells = np.empty((self.max_frames, 39, 72), dtype=np.int16)
        self._scratch_masks = np.empty((self.max_frames, 684), dtype=np.uint8)

    def get_or_create(self, slot: int, seat: int, east_only: Optional[bool] = None) -> _NativeCPUStream:
        key = (int(slot), int(seat))
        st = self.streams.get(key)
        if st is None:
            eo = self.east_only if east_only is None else bool(east_only)
            buf = np.zeros((self.engine_bytes,), dtype=np.uint8)
            r0, r1, r2, r3 = self.reward
            self.lib.miai_native_init_engine(
                buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                int(seat), 1 if eo else 0, r0, r1, r2, r3,
            )
            st = _NativeCPUStream(buf=buf, ring_idx=self._next_ring_idx, seat=int(seat), east_only=eo)
            self._next_ring_idx += 1
            self.streams[key] = st
        return st

    def get_pending_riichi(self, st: _NativeCPUStream) -> int:
        return int(self.lib.miai_native_get_pending_riichi(st.buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))))

    def set_pending_riichi(self, st: _NativeCPUStream, disc: int) -> None:
        self.lib.miai_native_set_pending_riichi(st.buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), int(disc))

    def reset_slot(self, slot: int) -> List[int]:
        ring_ids: List[int] = []
        s_i = int(slot)
        for (sl, _), st in self.streams.items():
            if sl == s_i:
                self.lib.miai_native_reset_engine(st.buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))
                ring_ids.append(st.ring_idx)
        return ring_ids

    def reset_all(self) -> None:
        for st in self.streams.values():
            self.lib.miai_native_reset_engine(st.buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)))

    def sync_one(self, st: _NativeCPUStream, raw_state_1408: np.ndarray) -> Tuple[bool, np.ndarray, np.ndarray]:
        """Sync one stream from raw 1408-byte `TableState`. Returns `(ring_reset, cells [nf,39,72], masks [nf,684])`."""
        nf = ctypes.c_int32(0)
        rr = ctypes.c_int32(0)
        row = np.ascontiguousarray(raw_state_1408, dtype=np.uint8)
        self.lib.miai_native_sync_immortal(
            st.buf.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            row.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self._scratch_cells.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
            self._scratch_masks.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            self.max_frames,
            ctypes.byref(nf),
            ctypes.byref(rr),
        )
        n = int(nf.value)
        return bool(rr.value), self._scratch_cells[:n].copy(), self._scratch_masks[:n].copy()


# ---------------------------------------------------------------------------
# Native GPU Syncer (`immortal/cuda/csrc/miai_tokenize.cu`, zero CPU copy!)
# ---------------------------------------------------------------------------
_MIAI_CUDA_MOD = None
_MIAI_ENGINE_BYTES_GPU: Optional[int] = None


def _ensure_cuda_stack_size(min_bytes: int = 32768) -> None:
    try:
        cudart = ctypes.CDLL("libcudart.so")
        cur = ctypes.c_size_t(0)
        if cudart.cudaDeviceGetLimit(ctypes.byref(cur), 0) == 0 and cur.value < min_bytes:
            cudart.cudaDeviceSetLimit(0, ctypes.c_size_t(min_bytes))
    except Exception:
        pass


def _get_miai_cuda_runtime():
    global _MIAI_CUDA_MOD, _MIAI_ENGINE_BYTES_GPU
    _ensure_cuda_stack_size(32768)
    if _MIAI_CUDA_MOD is None:
        from immortal.cuda.runtime import load_cu_file

        _MIAI_CUDA_MOD = load_cu_file(
            _CSRC_DIR / "miai_tokenize.cu",
            header_files=[
                _CSRC_DIR / "miai_dp.cuh",
                _CSRC_DIR / "miai_proj.cuh",
            ],
        )
        sz_t = torch.empty((1,), dtype=torch.int32, device="cuda")
        _MIAI_CUDA_MOD.kernel("miai_query_engine_bytes_kernel", "p")(1, 1, sz_t)
        torch.cuda.synchronize()
        _MIAI_ENGINE_BYTES_GPU = int(sz_t.item())
    return _MIAI_CUDA_MOD, _MIAI_ENGINE_BYTES_GPU


class NativeGPUSyncer:
    """100% GPU-resident Miai stream syncer reading directly from `ImmortalEnv.states` VRAM."""

    def __init__(
        self,
        device: torch.device,
        bot: str = "H",
        east_only: bool = False,
        max_streams: int = 512,
        max_frames_per_sync: int = 24,
    ) -> None:
        if bot not in MIAI_BOT_REWARDS:
            raise ValueError(f"Unknown bot={bot!r}, expected one of {list(MIAI_BOT_REWARDS)}")
        self.device = torch.device(device)
        self.bot = str(bot)
        self.reward = MIAI_BOT_REWARDS[self.bot]
        self.east_only = bool(east_only)
        self.max_frames = int(max_frames_per_sync)

        mod, eng_bytes = _get_miai_cuda_runtime()
        self.engine_bytes = int(eng_bytes)
        self._k_init = mod.kernel("miai_init_engine_slots_kernel", "ppppiiiii")
        self._k_reset = mod.kernel("miai_reset_engine_slots_kernel", "ppi")
        self._k_sync = mod.kernel("miai_sync_immortal_kernel", "ppippppppii")

        self._cap = max(16, int(max_streams))
        self.engines = torch.zeros((self._cap, self.engine_bytes), dtype=torch.uint8, device=self.device)
        self.stream_map: Dict[Tuple[int, int], int] = {}
        self.pending_riichi: Dict[Tuple[int, int], int] = {}
        self._free_rids: List[int] = []
        self._next_ring_idx = 0

    def _ensure_capacity(self, needed: int) -> None:
        if needed <= self._cap:
            return
        new_cap = max(needed, self._cap * 2)
        new_eng = torch.zeros((new_cap, self.engine_bytes), dtype=torch.uint8, device=self.device)
        new_eng[: self._cap].copy_(self.engines)
        self.engines = new_eng
        self._cap = new_cap

    def ensure_streams(self, keys: List[Tuple[int, int]], east_only_flags: List[bool]) -> List[int]:
        """Return ring indices for `keys`, batch-initializing any newly seen `(slot, seat)` on GPU."""
        new_rids: List[int] = []
        new_seats: List[int] = []
        new_eo: List[int] = []
        out_rids: List[int] = []
        for (sl, seat), eo in zip(keys, east_only_flags):
            k = (int(sl), int(seat))
            rid = self.stream_map.get(k)
            if rid is None:
                if self._free_rids:
                    rid = self._free_rids.pop()
                else:
                    rid = self._next_ring_idx
                    self._next_ring_idx += 1
                self.stream_map[k] = rid
                self.pending_riichi[k] = -1
                new_rids.append(rid)
                new_seats.append(int(seat))
                new_eo.append(1 if eo else 0)
            out_rids.append(rid)

        if new_rids:
            self._ensure_capacity(self._next_ring_idx)
            cnt = len(new_rids)
            rids_t = torch.tensor(new_rids, dtype=torch.int32, device=self.device)
            seats_t = torch.tensor(new_seats, dtype=torch.int32, device=self.device)
            eo_t = torch.tensor(new_eo, dtype=torch.uint8, device=self.device)
            r0, r1, r2, r3 = self.reward
            grid = (cnt + 127) // 128
            self._k_init(grid, 128, self.engines, rids_t, seats_t, eo_t, r0, r1, r2, r3, cnt)
        return out_rids

    def reset_slot_ids(self, slot_ids: Optional[torch.Tensor]) -> List[int]:
        if slot_ids is None:
            rids = list(self.stream_map.values())
            self.stream_map.clear()
            self.pending_riichi.clear()
            self._free_rids.clear()
            self._next_ring_idx = 0
            return rids
        s_set = set(int(x) for x in slot_ids.detach().cpu().tolist())
        dead_keys = [k for k in self.stream_map if k[0] in s_set]
        rids: List[int] = []
        for k in dead_keys:
            rid = self.stream_map.pop(k)
            self.pending_riichi.pop(k, None)
            self._free_rids.append(rid)
            rids.append(rid)
        return rids

    def sync_batch_gpu(
        self,
        env_states: torch.Tensor,   # [B_env, state_bytes] uint8 GPU
        state_bytes: int,
        env_ids_i32: torch.Tensor,  # [M] int32 GPU
        ring_ids_i32: torch.Tensor, # [M] int32 GPU
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run `miai_sync_immortal_kernel` directly on GPU VRAM (ZERO TableState/cells CPU copy)."""
        M = int(env_ids_i32.numel())
        F = self.max_frames
        out_cells = torch.empty((M, F, 39, 72), dtype=torch.int16, device=self.device)
        out_masks = torch.empty((M, F, 684), dtype=torch.uint8, device=self.device)
        out_nf = torch.empty((M,), dtype=torch.int32, device=self.device)
        out_rr = torch.empty((M,), dtype=torch.int32, device=self.device)
        if M == 0:
            return out_cells, out_masks, out_nf, out_rr
        grid = (M + 63) // 64
        self._k_sync(
            grid, 64,
            self.engines, env_states, int(state_bytes),
            env_ids_i32, ring_ids_i32,
            out_cells, out_masks, out_nf, out_rr, F, M,
        )
        return out_cells, out_masks, out_nf, out_rr

