"""Decoupled v13 airborne gravity gradiometry (FTG / AGG) package using analytical Pohanka physics."""

from v13.blocks import JointGravityFTGAmplitudeProjector, OddPyramidPohankaFTG
from v13.data import (
    BatchAspectFTGOperator,
    attach_v13_ftg_to_buckets,
    build_v13_input,
    prepare_v13_batch,
)
from v13.losses import compute_v13_ftg_data_loss
from v13.model import (
    PotentialFieldTransformer3DV13,
    V13_GROUND_SIZE_PRESETS,
    V13_SIZE_PRESETS,
    create_v13_ground_model,
    create_v13_model,
    load_v12_to_v13_warmstart,
)
from v13.pohanka import (
    FTG_COMPONENT_NAMES,
    G_EOTVOS,
    G_SI,
    TerrainPohankaFTGOperator,
    apply_d4_ftg_tensor,
    pohanka_facet_grad,
    pohanka_prism_grad,
    pohanka_prism_grad_independent,
    simulate_airborne_ftg_noise,
)

__all__ = [
    "BatchAspectFTGOperator",
    "FTG_COMPONENT_NAMES",
    "G_EOTVOS",
    "G_SI",
    "JointGravityFTGAmplitudeProjector",
    "OddPyramidPohankaFTG",
    "PotentialFieldTransformer3DV13",
    "TerrainPohankaFTGOperator",
    "V13_GROUND_SIZE_PRESETS",
    "V13_SIZE_PRESETS",
    "apply_d4_ftg_tensor",
    "attach_v13_ftg_to_buckets",
    "build_v13_input",
    "compute_v13_ftg_data_loss",
    "create_v13_ground_model",
    "create_v13_model",
    "load_v12_to_v13_warmstart",
    "pohanka_facet_grad",
    "pohanka_prism_grad",
    "pohanka_prism_grad_independent",
    "prepare_v13_batch",
    "simulate_airborne_ftg_noise",
]
