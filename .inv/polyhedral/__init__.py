"""Polyhedral neural potential-field inversion (pN paradigm) for Mod3D.

Phase 0 foundation:
  * ``pohanka_torch``: exact autograd-differentiable analytical Pohanka (1988)
    triangle-mesh gravity (gz & 3D vector g), matching Mod3D's C++ ``pfld::Facet``.
  * ``amoeba``: Mod3D-native watertight stacked-section polyhedral amoeba bodies
    that evolve smoothly from compact seeds into geological structures.

Phase 1 (`p1`) closed-loop neural amoeba:
  * ``dataset_p1``: on-the-fly multi-body polyhedral scene generator + batched
    analytical Pohanka forward synthesis.
  * ``losses_p1``: Hungarian set-matching + multi-step deep-supervised Pohanka loss.
  * ``model_p1``: ``PolyhedralAmoebaNet`` (compact ``t=0`` seed dropper + ``t=1..T``
    residual-probed grow/shrink evolution) and ``polish_amoeba_state``.
"""

from .pohanka_torch import (
    G_MGAL,
    mesh_volume_and_centroid,
    pohanka_mesh_g,
    pohanka_mesh_gz,
)
from .amoeba import (
    AmoebaConfig,
    AmoebaState,
    MultiBodyAmoeba,
    StackedPolygonAmoeba,
    amoeba_batch_forward_gz,
    amoeba_batch_smoothness,
    build_stacked_prism_faces,
    decode_amoeba_batch,
    rasterize_amoeba_grid,
    rasterize_decoded_amoeba,
    sample_map_at_xy,
)
from .dataset_p1 import PolyhedralSceneDataset, synthesize_p1_batch
from .losses_p1 import PolyhedralAmoebaLoss, hungarian_match_amoebas
from .model_p1 import PolyhedralAmoebaNet, polish_amoeba_state
from .dashboard_p1 import PolyhedralDashboardMonitor, build_p1_dashboard_html, sync_checkpoint_dir

__all__ = [
    "G_MGAL",
    "mesh_volume_and_centroid",
    "pohanka_mesh_g",
    "pohanka_mesh_gz",
    "StackedPolygonAmoeba",
    "MultiBodyAmoeba",
    "build_stacked_prism_faces",
    "rasterize_amoeba_grid",
    "AmoebaConfig",
    "AmoebaState",
    "sample_map_at_xy",
    "decode_amoeba_batch",
    "amoeba_batch_forward_gz",
    "amoeba_batch_smoothness",
    "rasterize_decoded_amoeba",
    "PolyhedralSceneDataset",
    "synthesize_p1_batch",
    "PolyhedralAmoebaLoss",
    "hungarian_match_amoebas",
    "PolyhedralAmoebaNet",
    "polish_amoeba_state",
    "PolyhedralDashboardMonitor",
    "build_p1_dashboard_html",
    "sync_checkpoint_dir",
]
