"""Polyhedral neural potential-field inversion (pN paradigm) for Mod3D.

Phase 0 foundation:
  * ``pohanka_torch``: exact autograd-differentiable analytical Pohanka (1988)
    triangle-mesh gravity (gz & 3D vector g), matching Mod3D's C++ ``pfld::Facet``.
  * ``amoeba``: Mod3D-native watertight stacked-section polyhedral amoeba bodies
    that evolve smoothly from compact seeds into geological structures.
"""

from .pohanka_torch import (
    G_MGAL,
    mesh_volume_and_centroid,
    pohanka_mesh_g,
    pohanka_mesh_gz,
)
from .amoeba import (
    MultiBodyAmoeba,
    StackedPolygonAmoeba,
    rasterize_amoeba_grid,
)

__all__ = [
    "G_MGAL",
    "mesh_volume_and_centroid",
    "pohanka_mesh_g",
    "pohanka_mesh_gz",
    "StackedPolygonAmoeba",
    "MultiBodyAmoeba",
    "rasterize_amoeba_grid",
]
