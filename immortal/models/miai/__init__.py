"""Native zero-dependency Miai (`mikiri_v1`, Miai-4p-2613) inference for Immortal."""
from immortal.models.miai.agent import DEFAULT_MIAI_MODEL, MiaiAgent
from immortal.models.miai.bridge import (
    MIAI_BOT_REWARDS,
    TABLE_STATE_DTYPE,
    TABLE_STATE_SIZE,
    NativeCPUSyncer,
    NativeGPUSyncer,
    get_native_cpu_lib,
    immortal_85_mask_to_miai_684_mask,
    immortal_85_mask_to_miai_684_mask_torch,
    miai_684_to_immortal_85,
    phys_to_mjai,
    tile34_to_mjai,
    view_table_states,
)
from immortal.models.miai.model import (
    MIKIRI_ALPHA,
    MIKIRI_MASKED_LOGIT,
    MiaiActorSpec,
    MiaiForwardOutput,
    MiaiOutcomeSpec,
    MiaiTorchActor,
    TorchRingHistory,
    load_mikiri_safetensors,
)

__all__ = [
    "DEFAULT_MIAI_MODEL",
    "MIAI_BOT_REWARDS",
    "MIKIRI_ALPHA",
    "MIKIRI_MASKED_LOGIT",
    "MiaiActorSpec",
    "MiaiAgent",
    "MiaiForwardOutput",
    "MiaiOutcomeSpec",
    "MiaiTorchActor",
    "NativeCPUSyncer",
    "NativeGPUSyncer",
    "TABLE_STATE_DTYPE",
    "TABLE_STATE_SIZE",
    "TorchRingHistory",
    "get_native_cpu_lib",
    "immortal_85_mask_to_miai_684_mask",
    "immortal_85_mask_to_miai_684_mask_torch",
    "load_mikiri_safetensors",
    "miai_684_to_immortal_85",
    "phys_to_mjai",
    "tile34_to_mjai",
    "view_table_states",
]

