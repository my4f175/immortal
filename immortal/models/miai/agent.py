"""MiaiAgent: 100% Native Immortal integration of Miai (`mikiri_v1`, Miai-4p-2613).

ZERO external repository dependencies (`/root/mikiri` is NOT imported or linked):
  - Weights loaded directly from `/root/immortal/weights/miai-4p-2613.safetensors`.
  - GPU mode (`device="cuda"`, `use_gpu_tokenizer=True`): runs `immortal/cuda/csrc/miai_tokenize.cu`
    directly on GPU `env.states` VRAM -> feeds `MiaiTorchActor` + GPU `TorchRingHistory` with
    ZERO TableState/cells host-device transfers and ZERO JSON!
  - CPU mode (`device="cpu"` or `act_from_raw`): runs Immortal's own native C++ shared library
    `immortal/models/miai/_miai_native.so` (compiled from the exact same `miai_proj.cuh` + `miai_dp.cuh`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from immortal.models.miai.bridge import (
    _IS_PON_RED_684_NP,
    _IS_VALID_ACT_684_NP,
    _MAP_684_TO_85_NP,
    _MAP_684_TO_RIICHI_DISC_NP,
    NativeCPUSyncer,
    NativeGPUSyncer,
    immortal_85_mask_to_miai_684_mask,
    immortal_85_mask_to_miai_684_mask_torch,
    miai_684_to_immortal_85,
    view_table_states,
)
from immortal.models.miai.model import (
    MIKIRI_MASKED_LOGIT,
    MiaiForwardOutput,
    MiaiTorchActor,
    TorchRingHistory,
)

DEFAULT_MIAI_MODEL = Path(__file__).resolve().parents[3] / "weights/miai-4p-2613.safetensors"


class MiaiAgent:
    """Self-contained native Miai (`mikiri_v1`) agent compatible with `ImmortalEvaluator` & `ImmortalEnv`."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MIAI_MODEL,
        bot: str = "H",
        east_only: bool = False,
        device: str | torch.device = "cuda",
        compute_dtype: Optional[torch.dtype] = None,
        max_streams: int = 512,
        max_frames_per_sync: int = 24,
        temperature: float = 0.0,
        load_outcome: bool = False,
        use_gpu_tokenizer: Optional[bool] = None,
    ) -> None:
        self.device = torch.device(device)
        if compute_dtype is None:
            compute_dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.compute_dtype = compute_dtype
        self.bot = str(bot)
        self.east_only = bool(east_only)
        self.temperature = float(temperature)
        self.load_outcome = bool(load_outcome)
        self.use_gpu_tokenizer = (self.device.type == "cuda") if use_gpu_tokenizer is None else bool(use_gpu_tokenizer)

        self.model = MiaiTorchActor.from_safetensors(
            model_path,
            device=self.device,
            load_outcome=self.load_outcome,
            compute_dtype=self.compute_dtype,
        )
        self._ring_capacity = max(16, int(max_streams))
        self.ring: TorchRingHistory = self.model.new_ring_history(self._ring_capacity)

        # Device-resident action lookup tables for zero-overhead GPU mask intersection
        self._map_684_to_85 = torch.from_numpy(_MAP_684_TO_85_NP).to(self.device)
        self._map_684_to_rdisc = torch.from_numpy(_MAP_684_TO_RIICHI_DISC_NP).to(self.device)
        self._is_pon_red = torch.from_numpy(_IS_PON_RED_684_NP).to(self.device)
        self._is_valid_684 = torch.from_numpy(_IS_VALID_ACT_684_NP).to(self.device)

        # Lazily initialized native syncers (zero external /root/mikiri dependency!)
        self._max_frames = int(max_frames_per_sync)
        self._cpu_syncer: Optional[NativeCPUSyncer] = None
        self._gpu_syncer: Optional[NativeGPUSyncer] = None
        if self.use_gpu_tokenizer and self.device.type == "cuda":
            self._gpu_syncer = NativeGPUSyncer(
                device=self.device,
                bot=self.bot,
                east_only=self.east_only,
                max_streams=self._ring_capacity,
                max_frames_per_sync=self._max_frames,
            )
        else:
            self._cpu_syncer = NativeCPUSyncer(
                bot=self.bot,
                east_only=self.east_only,
                max_frames_per_sync=self._max_frames,
            )

        self.total_decisions: int = 0
        self.total_frames: int = 0
        self.fallback_decisions: int = 0
        self.last_outcome: Optional[Dict[str, torch.Tensor]] = None

    def _get_cpu_syncer(self) -> NativeCPUSyncer:
        if self._cpu_syncer is None:
            self._cpu_syncer = NativeCPUSyncer(
                bot=self.bot,
                east_only=self.east_only,
                max_frames_per_sync=self._max_frames,
            )
        return self._cpu_syncer

    def _ensure_ring_capacity(self, needed: int) -> None:
        if needed <= self._ring_capacity:
            return
        new_cap = max(needed, self._ring_capacity * 2)
        new_ring = self.model.new_ring_history(new_cap)
        old_cap = self._ring_capacity
        new_ring.k_buf[:old_cap].copy_(self.ring.k_buf)
        new_ring.v_buf[:old_cap].copy_(self.ring.v_buf)
        new_ring.pos[:old_cap].copy_(self.ring.pos)
        self.ring = new_ring
        self._ring_capacity = new_cap

    def reset_state(self, slot_ids: Optional[torch.Tensor] = None) -> None:
        """Reset per-game stream engines and KV-cache slots (`EvalAgent` protocol)."""
        if slot_ids is None:
            if self._cpu_syncer is not None:
                self._cpu_syncer.reset_all()
            if self._gpu_syncer is not None:
                self._gpu_syncer.reset_slot_ids(None)
            self.ring.reset_all()
            return
        if slot_ids.numel() == 0:
            return
        reset_rids: List[int] = []
        if self._cpu_syncer is not None:
            for s in slot_ids.detach().cpu().tolist():
                reset_rids.extend(self._cpu_syncer.reset_slot(int(s)))
        if self._gpu_syncer is not None:
            reset_rids.extend(self._gpu_syncer.reset_slot_ids(slot_ids))
        if reset_rids:
            self.ring.reset_slots(torch.tensor(reset_rids, dtype=torch.int64, device=self.device))

    def close(self) -> None:
        return None

    @torch.inference_mode()
    def act_from_raw(
        self,
        states_u8: np.ndarray,
        legal_mask_85: np.ndarray,
        slot_ids_list: List[int],
        return_outcome: bool = False,
    ) -> np.ndarray:
        """Native CPU-syncer decision path (works on pure CPU or CPU-sync + GPU-model)."""
        M = len(slot_ids_list)
        out_actions = np.full((M,), 84, dtype=np.int32)
        if M == 0:
            return out_actions

        syncer = self._get_cpu_syncer()
        raw_c = np.ascontiguousarray(states_u8, dtype=np.uint8)
        st_rows = view_table_states(raw_c)

        pending_forward: List[Tuple[int, object, np.ndarray, np.ndarray]] = []
        rings_to_reset: List[int] = []

        for i in range(M):
            st_row = st_rows[i]
            slot = int(slot_ids_list[i])
            seat = int(st_row["current_player"])
            phase = int(st_row["phase"])
            eo_row = (int(st_row["round_mode"]) == 1)
            tr = syncer.get_or_create(slot, seat, east_only=eo_row)

            if phase == 1:
                cached = syncer.get_pending_riichi(tr)
                if cached >= 0:
                    syncer.set_pending_riichi(tr, -1)
                    if legal_mask_85[i, cached]:
                        out_actions[i] = cached
                    else:
                        leg = np.flatnonzero(legal_mask_85[i])
                        out_actions[i] = int(leg[0]) if leg.size > 0 else 84
                        self.fallback_decisions += 1
                    self.total_decisions += 1
                    continue

            ring_reset, c_frames, m_frames = syncer.sync_one(tr, raw_c[i])
            if ring_reset:
                rings_to_reset.append(tr.ring_idx)
            if c_frames.shape[0] > 0:
                pending_forward.append((i, tr, c_frames, m_frames))
            else:
                leg = np.flatnonzero(legal_mask_85[i])
                out_actions[i] = int(leg[0]) if leg.size > 0 else 84
                self.fallback_decisions += 1
                self.total_decisions += 1

        self._ensure_ring_capacity(len(syncer.streams))
        if rings_to_reset:
            self.ring.reset_slots(torch.tensor(rings_to_reset, dtype=torch.int64, device=self.device))
        if not pending_forward:
            return out_actions

        max_T = max(int(cf.shape[0]) for _, _, cf, _ in pending_forward)
        final_logits: Dict[int, np.ndarray] = {}
        final_miai_masks: Dict[int, np.ndarray] = {}
        want_out = bool(return_outcome and self.load_outcome and (self.model.outcome_spec is not None))
        final_outcomes: Dict[int, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        for t in range(max_T):
            step_items = [
                (i, tr, cf[t], mf[t], t == cf.shape[0] - 1)
                for (i, tr, cf, mf) in pending_forward
                if t < cf.shape[0]
            ]
            if not step_items:
                continue
            B_t = len(step_items)
            cells_t = torch.from_numpy(np.stack([it[2] for it in step_items], axis=0)).to(self.device)
            masks_t = torch.from_numpy(np.stack([it[3] for it in step_items], axis=0)).to(self.device)
            r_ids = torch.tensor([it[1].ring_idx for it in step_items], dtype=torch.int64, device=self.device)

            step_need_out = want_out and any(it[4] for it in step_items)
            fwd: MiaiForwardOutput = self.model.advance_frame(
                self.ring, cells_t, masks_t, slot_ids=r_ids, write_ring=True, with_outcome=step_need_out
            )
            self.total_frames += B_t

            logits_cpu = fwd.logits[:, 0, :].cpu().numpy()
            for b_k, (orig_i, _, _, m_684, is_last) in enumerate(step_items):
                if is_last:
                    final_logits[orig_i] = logits_cpu[b_k]
                    final_miai_masks[orig_i] = m_684
                    if step_need_out and fwd.value_probs is not None:
                        final_outcomes[orig_i] = (
                            fwd.value_probs[b_k, 0].cpu(),
                            fwd.temperature[b_k, 0].cpu(),
                            fwd.tile_danger[b_k, 0].cpu(),
                        )

        for orig_i, tr, _, _ in pending_forward:
            lg = final_logits[orig_i]
            m684 = final_miai_masks[orig_i]
            imm_mask = legal_mask_85[orig_i]
            joint_mask = immortal_85_mask_to_miai_684_mask(imm_mask, m684)
            if joint_mask.any():
                masked_lg = np.where(joint_mask > 0, lg, MIKIRI_MASKED_LOGIT)
                if self.temperature <= 0.0:
                    chosen_684 = int(np.argmax(masked_lg))
                else:
                    scaled = (masked_lg - masked_lg.max()) / self.temperature
                    p = np.exp(np.clip(scaled, -60.0, 0.0)) * (joint_mask > 0)
                    p_sum = p.sum()
                    chosen_684 = int(np.random.choice(684, p=p / p_sum)) if p_sum > 0.0 else int(np.argmax(masked_lg))
                imm_act, pending_disc = miai_684_to_immortal_85(chosen_684)
                if not imm_mask[imm_act]:
                    if imm_act == 45 and imm_mask[44]:
                        imm_act = 44
                    else:
                        leg = np.flatnonzero(imm_mask)
                        imm_act = int(leg[0]) if leg.size > 0 else 84
                        pending_disc = -1
                        self.fallback_decisions += 1
                if imm_act == 37 and pending_disc >= 0:
                    syncer.set_pending_riichi(tr, pending_disc)
                out_actions[orig_i] = imm_act
            else:
                leg = np.flatnonzero(imm_mask)
                out_actions[orig_i] = int(leg[0]) if leg.size > 0 else 84
                self.fallback_decisions += 1
            self.total_decisions += 1

        if want_out and final_outcomes:
            self.last_outcome = {
                "value_probs": torch.stack([final_outcomes[i][0] for i in sorted(final_outcomes)], dim=0),
                "temperature": torch.stack([final_outcomes[i][1] for i in sorted(final_outcomes)], dim=0),
                "tile_danger": torch.stack([final_outcomes[i][2] for i in sorted(final_outcomes)], dim=0),
            }
        return out_actions

    @torch.inference_mode()
    def _act_subset_gpu_native(self, env, env_ids: Optional[torch.Tensor]) -> torch.Tensor:
        """100% GPU-resident path using `miai_tokenize.cu` (ZERO TableState/cells host copies)."""
        assert self._gpu_syncer is not None
        if env_ids is None:
            M = int(env.num_envs)
            ids_i32 = torch.arange(M, dtype=torch.int32, device=self.device)
            ids_l = ids_i32.long()
            legal_85 = env.legal_action_mask
            cp_arr = env.current_player.detach().cpu().tolist()
            phase_arr = env.states[:, 1327].detach().cpu().tolist()
            slot_list = list(range(M))
        else:
            M = int(env_ids.numel())
            if M == 0:
                return torch.empty((0,), dtype=torch.int32, device=self.device)
            ids_i32 = env_ids.to(device=self.device, dtype=torch.int32).contiguous()
            ids_l = ids_i32.long()
            legal_85 = env.legal_action_mask.index_select(0, ids_l)
            cp_arr = env.current_player.index_select(0, ids_l).detach().cpu().tolist()
            phase_arr = env.states.index_select(0, ids_l)[:, 1327].detach().cpu().tolist()
            slot_list = ids_l.detach().cpu().tolist()

        out_actions = torch.full((M,), 84, dtype=torch.int32, device=self.device)
        eo_flag = (env.round_mode == "east")

        # Separate PHASE_RIICHI_DISCARD cached shortcuts from GPU sync items
        sync_orig_idx: List[int] = []
        sync_env_ids: List[int] = []
        sync_keys: List[Tuple[int, int]] = []
        shortcut_pairs: List[Tuple[int, int]] = []

        for i in range(M):
            key = (int(slot_list[i]), int(cp_arr[i]))
            if int(phase_arr[i]) == 1:
                cached = self._gpu_syncer.pending_riichi.get(key, -1)
                if cached >= 0:
                    self._gpu_syncer.pending_riichi[key] = -1
                    shortcut_pairs.append((i, cached))
                    continue
            sync_orig_idx.append(i)
            sync_env_ids.append(int(slot_list[i]))
            sync_keys.append(key)

        if shortcut_pairs:
            leg_cpu = legal_85.detach().cpu().numpy()
            for idx_i, cached in shortcut_pairs:
                if leg_cpu[idx_i, cached] > 0:
                    out_actions[idx_i] = cached
                else:
                    leg = np.flatnonzero(leg_cpu[idx_i])
                    out_actions[idx_i] = int(leg[0]) if leg.size > 0 else 84
                    self.fallback_decisions += 1
                self.total_decisions += 1

        if not sync_keys:
            return out_actions

        ring_ids_list = self._gpu_syncer.ensure_streams(sync_keys, [eo_flag] * len(sync_keys))
        self._ensure_ring_capacity(self._gpu_syncer._next_ring_idx)

        K_sync = len(sync_keys)
        s_env_t = torch.tensor(sync_env_ids, dtype=torch.int32, device=self.device)
        s_rid_t = torch.tensor(ring_ids_list, dtype=torch.int32, device=self.device)

        cells_gpu, masks_gpu, nf_gpu, rr_gpu = self._gpu_syncer.sync_batch_gpu(
            env.states, env._state_bytes, s_env_t, s_rid_t
        )

        # Reset KV-cache rings for any streams that entered a new round
        rr_mask = rr_gpu > 0
        if bool(rr_mask.any().item()):
            self.ring.reset_slots(s_rid_t[rr_mask].long())

        max_T = int(nf_gpu.max().item()) if K_sync > 0 else 0
        final_logits = torch.full((K_sync, 684), MIKIRI_MASKED_LOGIT, dtype=torch.float32, device=self.device)
        final_masks = torch.zeros((K_sync, 684), dtype=torch.uint8, device=self.device)
        want_out = bool(self.load_outcome and (self.model.outcome_spec is not None))

        for t in range(max_T):
            active = nf_gpu > t
            if not bool(active.any().item()):
                break
            act_idx = active.nonzero(as_tuple=False).flatten()
            c_t = cells_gpu[act_idx, t]   # [B_t, 39, 72] GPU
            m_t = masks_gpu[act_idx, t]   # [B_t, 684] GPU
            r_t = s_rid_t[act_idx].long()
            is_last = (nf_gpu[act_idx] == (t + 1))

            fwd = self.model.advance_frame(
                self.ring, c_t, m_t, slot_ids=r_t, write_ring=True,
                with_outcome=(want_out and bool(is_last.any().item())),
            )
            self.total_frames += int(act_idx.numel())
            if bool(is_last.any().item()):
                last_sub = is_last.nonzero(as_tuple=False).flatten()
                dst_k = act_idx[last_sub]
                final_logits[dst_k] = fwd.logits[last_sub, 0, :]
                final_masks[dst_k] = m_t[last_sub]

        # Batched GPU mask intersection + argmax/sampling
        orig_idx_t = torch.tensor(sync_orig_idx, dtype=torch.int64, device=self.device)
        leg_sync = legal_85.index_select(0, orig_idx_t)  # [K_sync, 85] GPU
        joint = immortal_85_mask_to_miai_684_mask_torch(
            leg_sync, final_masks, self._map_684_to_85, self._is_pon_red, self._is_valid_684
        )
        has_valid = (nf_gpu > 0) & joint.any(dim=-1)
        masked_lg = torch.where(joint, final_logits, torch.full_like(final_logits, MIKIRI_MASKED_LOGIT))

        if self.temperature <= 0.0:
            chosen_684 = masked_lg.argmax(dim=-1)
        else:
            probs = torch.softmax(masked_lg / self.temperature, dim=-1)
            probs = torch.where(joint, probs, torch.zeros_like(probs))
            p_sum = probs.sum(dim=-1, keepdim=True)
            safe_p = torch.where(p_sum > 0, probs / p_sum.clamp(min=1e-12), joint.float().clamp(min=1e-12))
            chosen_684 = torch.multinomial(safe_p, 1).squeeze(-1)

        imm_acts = self._map_684_to_85[chosen_684]
        riichi_discs = self._map_684_to_rdisc[chosen_684]

        # Map Miai PON_RED (45) -> ImmortalEnv PON (44) when only 44 is legal
        is_45_illegal = (imm_acts == 45) & (leg_sync[:, 45] == 0) & (leg_sync[:, 44] > 0)
        imm_acts = torch.where(is_45_illegal, torch.full_like(imm_acts, 44), imm_acts)

        # Fallback for any rare discrepancy
        act_is_legal = has_valid & (leg_sync.gather(1, imm_acts.unsqueeze(1)).squeeze(1) > 0)
        if not bool(act_is_legal.all().item()):
            fb_acts = leg_sync.float().argmax(dim=-1)
            n_fb = int((~act_is_legal).sum().item())
            self.fallback_decisions += n_fb
            imm_acts = torch.where(act_is_legal, imm_acts, fb_acts)
            riichi_discs = torch.where(act_is_legal, riichi_discs, torch.full_like(riichi_discs, -1))

        # Cache any atomic Riichi discards for the immediate next PHASE_RIICHI_DISCARD step
        riichi_mask = (imm_acts == 37) & (riichi_discs >= 0)
        if bool(riichi_mask.any().item()):
            r_locs = riichi_mask.nonzero(as_tuple=False).flatten().cpu().tolist()
            r_vals = riichi_discs[riichi_mask].cpu().tolist()
            for loc, disc in zip(r_locs, r_vals):
                self._gpu_syncer.pending_riichi[sync_keys[loc]] = int(disc)

        out_actions[orig_idx_t] = imm_acts.to(torch.int32)
        self.total_decisions += K_sync
        return out_actions

    @torch.inference_mode()
    def act_subset(self, env, env_ids: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Select strictly legal 85-action indices for `env_ids` (`EvalAgent` protocol)."""
        if self._gpu_syncer is not None and env.device.type == "cuda":
            return self._act_subset_gpu_native(env, env_ids)

        if env_ids is None:
            M = int(env.num_envs)
            slot_ids_list = list(range(M))
            states_u8 = env.states.detach().cpu().numpy()
            legal_85 = env.legal_action_mask.detach().cpu().numpy()
        else:
            if env_ids.numel() == 0:
                return torch.empty((0,), dtype=torch.int32, device=env.device)
            ids_l = env_ids.long()
            slot_ids_list = ids_l.detach().cpu().tolist()
            states_u8 = env.states.index_select(0, ids_l).detach().cpu().numpy()
            legal_85 = env.legal_action_mask.index_select(0, ids_l).detach().cpu().numpy()

        acts_np = self.act_from_raw(states_u8, legal_85, slot_ids_list, return_outcome=self.load_outcome)
        return torch.from_numpy(acts_np).to(device=env.device, dtype=torch.int32)

    @torch.inference_mode()
    def act(self, env) -> torch.Tensor:
        return self.act_subset(env, None)

