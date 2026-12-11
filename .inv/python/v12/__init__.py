"""Decoupled v12 IoU-maximizing 3D gravity inversion package."""

from v12.blocks import (
    MetricAxialV2Block3D,
    MetricVerticalBiasMLP,
    MetricVerticalCLABlock3D,
    PolarityAmplitudeProjector,
    PotentialFieldDerivativeStem2D,
)
from v12.losses import (
    augment_unit_zones_with_far_bg,
    combine_extent_normalized_unit_iou,
    combine_v12_supervision_loss,
)
from v12.model import (
    PotentialFieldTransformer3DV12,
    V12_SIZE_PRESETS,
    create_v12_model,
    load_v11_to_v12_warmstart,
    load_v12_pruned_warmstart,
)
from v12.physics import (
    cap_stacked_nuisance_rms,
    compute_clean_pair_count,
    enforce_physical_resolvability_v12,
    max_resolvable_gap_cells,
)

__all__ = [
    "MetricAxialV2Block3D",
    "MetricVerticalBiasMLP",
    "MetricVerticalCLABlock3D",
    "PolarityAmplitudeProjector",
    "PotentialFieldDerivativeStem2D",
    "PotentialFieldTransformer3DV12",
    "V12_SIZE_PRESETS",
    "augment_unit_zones_with_far_bg",
    "cap_stacked_nuisance_rms",
    "combine_extent_normalized_unit_iou",
    "combine_v12_supervision_loss",
    "compute_clean_pair_count",
    "create_v12_model",
    "enforce_physical_resolvability_v12",
    "load_v11_to_v12_warmstart",
    "load_v12_pruned_warmstart",
    "max_resolvable_gap_cells",
]
