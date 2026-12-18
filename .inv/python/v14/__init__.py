"""V14 Geological-Prior-Conditioned Surface g_z 3D Potential-Field Transformer."""

from v14.priors import (
    PRIOR_DIM,
    PRIOR_RHO_SCALE,
    PRIOR_STYLES,
    V14_PRIOR_PRESETS,
    build_val_prior_vecs,
    compute_prior_bounds_loss,
    infer_scene_prior_meta,
    make_prior_vec,
    sample_training_prior_vec,
)
from v14.model import (
    V14_SIZE_PRESETS,
    PotentialFieldTransformer3DV14,
    create_v14_model,
    load_v13_to_v14_warmstart,
)

__all__ = [
    "PRIOR_DIM",
    "PRIOR_RHO_SCALE",
    "PRIOR_STYLES",
    "V14_PRIOR_PRESETS",
    "V14_SIZE_PRESETS",
    "PotentialFieldTransformer3DV14",
    "build_val_prior_vecs",
    "compute_prior_bounds_loss",
    "create_v14_model",
    "infer_scene_prior_meta",
    "load_v13_to_v14_warmstart",
    "make_prior_vec",
    "sample_training_prior_vec",
]
