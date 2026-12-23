"""Mod3D-native constrained stacked-section polyhedral amoeba bodies (pN paradigm).

Each body is a guaranteed-watertight, outward-normal closed 3D polyhedron built from
``S`` horizontal cross-section polygons (``M`` angular vertices per slice, smooth Fourier
radial basis) with strictly monotonic depths ``z_0 < z_1 < ... < z_{S-1}`` clamped below
terrain relief and a drifting slice centerline ``(cx_s, cy_s)`` allowing dipping dikes,
tilted intrusions, mushrooming salt domes, ore lenses, and compact cavities.

This matches Mod3D's native section-stack polyhedral representation directly while remaining
100% differentiable with respect to every geometric and density parameter through
``pohanka_mesh_gz``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from .pohanka_torch import G_MGAL, mesh_volume_and_centroid, pohanka_mesh_gz


def build_stacked_prism_faces(n_slices: int, n_angles: int) -> torch.Tensor:
    """Build fixed outward-normal triangle connectivity ``(2 * S * M, 3)`` for a stacked prism.

    Vertex layout (total ``V = S * M + 2``):
      * ``s * M + m``: slice ``s in [0, S-1]`` (top to bottom, z increasing), angle ``m in [0, M-1]``
      * ``S * M``: top cap center (at slice 0 center)
      * ``S * M + 1``: bottom cap center (at slice S-1 center)
    """
    if n_slices < 2:
        raise ValueError(f"n_slices must be >= 2, got {n_slices}")
    if n_angles < 3:
        raise ValueError(f"n_angles must be >= 3, got {n_angles}")

    s_n, m_n = int(n_slices), int(n_angles)
    top_c = s_n * m_n
    bot_c = s_n * m_n + 1
    tris: list[tuple[int, int, int]] = []

    # Top cap (z = z_0, outward normal = (0, 0, -1))
    for m in range(m_n):
        m_next = (m + 1) % m_n
        tris.append((top_c, m_next, m))

    # Side bands connecting slice s to slice s+1 (radially outward normal)
    for s in range(s_n - 1):
        b0 = s * m_n
        b1 = (s + 1) * m_n
        for m in range(m_n):
            m_next = (m + 1) % m_n
            a, b = b0 + m, b0 + m_next
            c, d = b1 + m_next, b1 + m
            tris.append((a, b, c))
            tris.append((a, c, d))

    # Bottom cap (z = z_{S-1}, outward normal = (0, 0, +1))
    last = (s_n - 1) * m_n
    for m in range(m_n):
        m_next = (m + 1) % m_n
        tris.append((bot_c, last + m, last + m_next))

    return torch.tensor(tris, dtype=torch.long)


def _fourier_basis(n_angles: int, n_harmonics: int, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(angles (M,), basis (M, 1 + 2*H))`` for smooth periodic polar contours."""
    angles = torch.linspace(0.0, 2.0 * math.pi, n_angles + 1, dtype=dtype)[:-1]
    cols = [torch.ones_like(angles)]
    for k in range(1, n_harmonics + 1):
        cols.append(torch.cos(k * angles))
        cols.append(torch.sin(k * angles))
    return angles, torch.stack(cols, dim=-1)


def _inv_softplus(y: float, beta: float = 1.0) -> float:
    y_c = max(float(y), 1e-6)
    if y_c * beta > 20.0:
        return y_c
    return math.log(math.expm1(y_c * beta)) / beta


class StackedPolygonAmoeba(nn.Module):
    """Single evolving Mod3D-native stacked-section polyhedron.

    Starts as a compact ellipsoidal/cylindrical seed at ``(cx, cy, z_center)`` and deforms
    smoothly under analytical Pohanka gradients or neural refinement updates while staying:
      * strictly closed and watertight with outward normals,
      * non-self-intersecting (monotonic slice depths + strictly positive radii),
      * strictly below terrain depth ``z_min_fn(cx, cy)`` (never poking into air).
    """

    def __init__(
        self,
        n_slices: int = 6,
        n_angles: int = 12,
        n_harmonics: int = 4,
        init_center: tuple[float, float, float] = (1600.0, 1600.0, 400.0),
        init_radii: tuple[float, float, float] = (180.0, 180.0, 140.0),
        init_rho: float = 0.50,
        fixed_rho: bool = False,
        rho_bounds: tuple[float, float] = (-2.67, 1.85),
        min_radius_m: float = 15.0,
        min_slice_dz_m: float = 15.0,
        z_floor_m: float = 1600.0,
        domain_xy_m: tuple[float, float] = (3200.0, 3200.0),
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.n_slices = int(n_slices)
        self.n_angles = int(n_angles)
        self.n_harmonics = int(min(n_harmonics, max(0, (n_angles - 1) // 2)))
        self.min_radius_m = float(min_radius_m)
        self.min_slice_dz_m = float(min_slice_dz_m)
        self.z_floor_m = float(z_floor_m)
        self.domain_xy_m = (float(domain_xy_m[0]), float(domain_xy_m[1]))
        self.rho_bounds = (float(rho_bounds[0]), float(rho_bounds[1]))
        self.fixed_rho = bool(fixed_rho)

        self.register_buffer("faces", build_stacked_prism_faces(self.n_slices, self.n_angles))
        angles, basis = _fourier_basis(self.n_angles, self.n_harmonics, dtype=dtype)
        self.register_buffer("angles", angles)
        self.register_buffer("fourier_basis", basis)  # (M, 1 + 2H)
        self.register_buffer("cos_a", torch.cos(angles))
        self.register_buffer("sin_a", torch.sin(angles))

        # Smooth taper profile for an ellipsoidal initial seed (narrower at top/bot caps)
        s_u = torch.linspace(-1.0, 1.0, self.n_slices, dtype=dtype)
        ellip_scale = torch.sqrt((1.0 - 0.55 * s_u * s_u).clamp_min(0.25))

        cx0, cy0, cz0 = float(init_center[0]), float(init_center[1]), float(init_center[2])
        rx0, ry0, rz0 = float(init_radii[0]), float(init_radii[1]), float(init_radii[2])
        z_top0 = max(10.0, cz0 - rz0)
        dz_each = max(self.min_slice_dz_m + 5.0, (2.0 * rz0) / max(1, self.n_slices - 1))

        # Learnable geometry parameters (scaled in ~100 m units for well-conditioned optimization)
        self.scale_m = 100.0
        self.center_xy = nn.Parameter(torch.tensor([cx0 / self.scale_m, cy0 / self.scale_m], dtype=dtype))
        self.slice_drift_xy = nn.Parameter(torch.zeros((self.n_slices, 2), dtype=dtype))
        self.z_top_raw = nn.Parameter(torch.tensor(_inv_softplus(z_top0 / self.scale_m), dtype=dtype))
        self.dz_raw = nn.Parameter(
            torch.full((self.n_slices - 1,), _inv_softplus((dz_each - self.min_slice_dz_m) / self.scale_m), dtype=dtype)
        )

        # Fourier coefficients (S, 1 + 2H): initialize a0 to ellipsoidal radius, a2 for rx/ry asymmetry
        r_mean0 = 0.5 * (rx0 + ry0)
        r_diff0 = 0.5 * (rx0 - ry0)
        coeff0 = torch.zeros((self.n_slices, 1 + 2 * self.n_harmonics), dtype=dtype)
        for s in range(self.n_slices):
            rs = max(self.min_radius_m + 10.0, r_mean0 * float(ellip_scale[s]))
            coeff0[s, 0] = _inv_softplus((rs - self.min_radius_m) / self.scale_m)
            if self.n_harmonics >= 2 and abs(r_diff0) > 1e-3:
                coeff0[s, 3] = (r_diff0 * float(ellip_scale[s])) / self.scale_m
        self.radial_coeffs = nn.Parameter(coeff0)

        # Constant density contrast parameter (mapped via tanh into rho_bounds when trainable)
        lo, hi = self.rho_bounds
        mid = 0.5 * (lo + hi)
        half = max(1e-4, 0.5 * (hi - lo))
        u_rho = max(-0.995, min(0.995, (float(init_rho) - mid) / half))
        rho_raw0 = torch.tensor(math.atanh(u_rho), dtype=dtype)
        if self.fixed_rho:
            self.register_buffer("rho_raw", rho_raw0)
        else:
            self.rho_raw = nn.Parameter(rho_raw0)

    def density(self) -> torch.Tensor:
        lo, hi = self.rho_bounds
        mid = 0.5 * (lo + hi)
        half = 0.5 * (hi - lo)
        return mid + half * torch.tanh(self.rho_raw)

    def slice_geometry(
        self,
        terrain_depth_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        min_clearance_m: float = 5.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(slice_z (S,), slice_xy (S, 2), radii (S, M))`` in metres."""
        # Zero-mean drift keeps center_xy as the true mean horizontal location
        drift = self.slice_drift_xy - self.slice_drift_xy.mean(dim=0, keepdim=True)
        xy = (self.center_xy.unsqueeze(0) + drift) * self.scale_m  # (S, 2)
        xy = torch.stack([
            xy[:, 0].clamp(0.0, self.domain_xy_m[0]),
            xy[:, 1].clamp(0.0, self.domain_xy_m[1]),
        ], dim=-1)

        if terrain_depth_fn is not None:
            z_terr_top = terrain_depth_fn(xy[0, 0], xy[0, 1]) + min_clearance_m
        else:
            z_terr_top = xy.new_tensor(min_clearance_m)

        z0 = z_terr_top + F.softplus(self.z_top_raw) * self.scale_m
        dz = self.min_slice_dz_m + F.softplus(self.dz_raw) * self.scale_m
        z_all = torch.cat([z0.unsqueeze(0), z0 + torch.cumsum(dz, dim=0)], dim=0)
        # Soft clamp bottom inside domain floor while keeping strict monotonicity
        max_z = z_all[-1].clamp_min(1.0)
        if float(max_z.detach()) > self.z_floor_m:
            # Smoothly rescale thickness if exceeding floor
            span = (z_all[-1] - z_all[0]).clamp_min(1.0)
            avail = (self.z_floor_m - z_all[0]).clamp_min(self.min_slice_dz_m * (self.n_slices - 1))
            scale_z = torch.minimum(torch.ones_like(span), avail / span)
            z_all = z_all[0] + (z_all - z_all[0]) * scale_z

        raw_r = self.radial_coeffs @ self.fourier_basis.T  # (S, M)
        radii = self.min_radius_m + F.softplus(raw_r) * self.scale_m  # (S, M)
        return z_all, xy, radii

    def build_mesh(
        self,
        terrain_depth_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        min_clearance_m: float = 5.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return watertight ``(verts (V, 3), faces (F, 3))`` in metres."""
        z_all, xy, radii = self.slice_geometry(terrain_depth_fn=terrain_depth_fn, min_clearance_m=min_clearance_m)
        x_ring = xy[:, 0:1] + radii * self.cos_a.unsqueeze(0)  # (S, M)
        y_ring = xy[:, 1:2] + radii * self.sin_a.unsqueeze(0)  # (S, M)
        z_ring = z_all.unsqueeze(1).expand_as(x_ring)          # (S, M)

        ring_verts = torch.stack([x_ring, y_ring, z_ring], dim=-1).reshape(-1, 3)  # (S*M, 3)
        top_c = torch.stack([xy[0, 0], xy[0, 1], z_all[0]]).unsqueeze(0)
        bot_c = torch.stack([xy[-1, 0], xy[-1, 1], z_all[-1]]).unsqueeze(0)
        verts = torch.cat([ring_verts, top_c, bot_c], dim=0)
        return verts, self.faces

    def forward_gz(
        self,
        stations: torch.Tensor,
        terrain_depth_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        station_chunk: int = 512,
        g_const: float = G_MGAL,
    ) -> torch.Tensor:
        """Compute exact analytical Pohanka surface ``gz`` [mGal] at arbitrary 3D stations."""
        verts, faces = self.build_mesh(terrain_depth_fn=terrain_depth_fn)
        return pohanka_mesh_gz(verts, faces, self.density(), stations, station_chunk=station_chunk, g_const=g_const)

    def smoothness_loss(self) -> torch.Tensor:
        """Gentle geological shape prior preventing jagged spikes and extreme slice shear."""
        # 1. Harmonic roughness penalty weighted by k^2 (keeps polygon contours smooth)
        h_pen = self.radial_coeffs.new_tensor(0.0)
        for k in range(1, self.n_harmonics + 1):
            ck = self.radial_coeffs[:, 2 * k - 1 : 2 * k + 1]
            h_pen = h_pen + (k * k) * (ck * ck).mean()
        # 2. Slice-to-slice second-order radius curvature (allows smooth taper & dome bulge)
        if self.n_slices >= 3:
            r_d2 = self.radial_coeffs[2:] - 2.0 * self.radial_coeffs[1:-1] + self.radial_coeffs[:-2]
            r_curv = (r_d2 * r_d2).mean()
            c_d2 = self.slice_drift_xy[2:] - 2.0 * self.slice_drift_xy[1:-1] + self.slice_drift_xy[:-2]
            c_curv = (c_d2 * c_d2).mean()
        else:
            r_curv = self.radial_coeffs.new_tensor(0.0)
            c_curv = self.radial_coeffs.new_tensor(0.0)
        # 3. Mild slice-to-slice centerline shear regularization
        c_d1 = self.slice_drift_xy[1:] - self.slice_drift_xy[:-1]
        c_shear = (c_d1 * c_d1).mean()
        return 0.05 * h_pen + 0.25 * r_curv + 0.50 * c_curv + 0.05 * c_shear

    @torch.no_grad()
    def to_mod3d_dict(
        self,
        terrain_depth_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    ) -> dict:
        """Export Mod3D-ready body payload (stacked sections, watertight mesh, volume, centroid, density)."""
        z_all, xy, radii = self.slice_geometry(terrain_depth_fn=terrain_depth_fn)
        verts, faces = self.build_mesh(terrain_depth_fn=terrain_depth_fn)
        vol, ctr = mesh_volume_and_centroid(verts, faces)
        sections = []
        for s in range(self.n_slices):
            xs = (xy[s, 0] + radii[s] * self.cos_a).cpu().tolist()
            ys = (xy[s, 1] + radii[s] * self.sin_a).cpu().tolist()
            sections.append({
                "z_m": float(z_all[s].cpu()),
                "center_xy_m": [float(xy[s, 0].cpu()), float(xy[s, 1].cpu())],
                "polygon_xy_m": [[float(x), float(y)] for x, y in zip(xs, ys)],
            })
        return {
            "density_g_cm3": float(self.density().cpu()),
            "volume_m3": float(vol.cpu()),
            "centroid_m": [float(v) for v in ctr.cpu().tolist()],
            "sections": sections,
            "vertices_m": verts.cpu().tolist(),
            "faces": faces.cpu().tolist(),
        }


class MultiBodyAmoeba(nn.Module):
    """Collection of ``K`` constrained Mod3D polyhedral amoeba bodies summed linearly via Pohanka."""

    def __init__(self, bodies: list[StackedPolygonAmoeba]):
        super().__init__()
        self.bodies = nn.ModuleList(bodies)

    def forward_gz(
        self,
        stations: torch.Tensor,
        terrain_depth_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
        station_chunk: int = 512,
        g_const: float = G_MGAL,
    ) -> torch.Tensor:
        total = None
        for body in self.bodies:
            gz_b = body.forward_gz(
                stations,
                terrain_depth_fn=terrain_depth_fn,
                station_chunk=station_chunk,
                g_const=g_const,
            )
            total = gz_b if total is None else (total + gz_b)
        return total

    def smoothness_loss(self) -> torch.Tensor:
        return sum((b.smoothness_loss() for b in self.bodies)) / max(1, len(self.bodies))


@torch.no_grad()
def rasterize_amoeba_grid(
    bodies: StackedPolygonAmoeba | MultiBodyAmoeba | list[StackedPolygonAmoeba],
    nx: int = 64,
    ny: int = 64,
    nz: int = 32,
    cell: float = 50.0,
    terrain_depth_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
) -> torch.Tensor:
    """Rasterize one or more ``StackedPolygonAmoeba`` bodies onto a ``(nz, nx, ny)`` voxel grid.

    Used purely for apples-to-apples 3D IoU / BL1 / centroid benchmarking against ``v14`` voxel models.
    Evaluates exact slice-interpolated polar containment at every voxel centre.
    """
    if isinstance(bodies, StackedPolygonAmoeba):
        body_list = [bodies]
    elif isinstance(bodies, MultiBodyAmoeba):
        body_list = list(bodies.bodies)
    else:
        body_list = list(bodies)

    dev = body_list[0].faces.device
    dt = body_list[0].center_xy.dtype
    xs = (torch.arange(nx, device=dev, dtype=dt) + 0.5) * cell  # (nx,)
    ys = (torch.arange(ny, device=dev, dtype=dt) + 0.5) * cell  # (ny,)
    zs = (torch.arange(nz, device=dev, dtype=dt) + 0.5) * cell  # (nz,)
    xx, yy = torch.meshgrid(xs, ys, indexing="ij")              # (nx, ny)
    out = torch.zeros((nz, nx, ny), device=dev, dtype=dt)

    for body in body_list:
        z_all, xy, radii = body.slice_geometry(terrain_depth_fn=terrain_depth_fn)
        rho_val = body.density()
        s_n, m_n = radii.shape
        dtheta = 2.0 * math.pi / m_n

        for iz in range(nz):
            zv = zs[iz]
            if zv < z_all[0] or zv > z_all[-1]:
                continue
            # Find bracketing slices s, s+1 with z_all[s] <= zv <= z_all[s+1]
            s_idx = int(torch.searchsorted(z_all, zv, right=True).item()) - 1
            s_idx = max(0, min(s_n - 2, s_idx))
            w_z = (zv - z_all[s_idx]) / (z_all[s_idx + 1] - z_all[s_idx]).clamp_min(1e-6)
            cx = (1.0 - w_z) * xy[s_idx, 0] + w_z * xy[s_idx + 1, 0]
            cy = (1.0 - w_z) * xy[s_idx, 1] + w_z * xy[s_idx + 1, 1]
            r_ring = (1.0 - w_z) * radii[s_idx] + w_z * radii[s_idx + 1]  # (M,)

            dx = xx - cx
            dy = yy - cy
            dist = torch.sqrt(dx * dx + dy * dy + 1e-12)
            ang = torch.atan2(dy, dx) % (2.0 * math.pi)
            pos = ang / dtheta
            m0 = torch.floor(pos).long() % m_n
            m1 = (m0 + 1) % m_n
            frac = pos - torch.floor(pos)
            # Exact radial boundary along straight polygon edge between vertex m0 and m1
            r0 = r_ring[m0]
            r1 = r_ring[m1]
            a_local = frac * dtheta
            # Distance from origin to segment connecting (r0, 0) and (r1, dtheta) at angle a_local
            denom = r1 * torch.sin(dtheta - a_local) + r0 * torch.sin(a_local)
            r_edge = (r0 * r1 * math.sin(dtheta)) / denom.clamp_min(1e-6)
            inside = dist <= r_edge
            out[iz] = torch.where(inside, out[iz] + rho_val, out[iz])

    return out


# ---------------------------------------------------------------------------
# Vectorized Batched Functional Amoeba API (used by Phase-1 p1 Neural Amoeba)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AmoebaConfig:
    """Geometry & physical bounds for batched Mod3D stacked-section amoeba bodies."""
    n_slices: int = 6
    n_angles: int = 12
    n_harmonics: int = 3
    domain_x_m: float = 3200.0
    domain_y_m: float = 3200.0
    z_floor_m: float = 1600.0
    scale_m: float = 100.0
    min_radius_m: float = 20.0
    max_radius_m: float = 950.0
    min_slice_dz_m: float = 20.0
    max_slice_dz_m: float = 320.0
    min_clearance_m: float = 8.0
    rho_min: float = -2.67
    rho_max: float = 1.85

    @property
    def n_radial_coeffs(self) -> int:
        return 1 + 2 * self.n_harmonics

    @property
    def n_verts(self) -> int:
        return self.n_slices * self.n_angles + 2

    @property
    def n_faces(self) -> int:
        return 2 * self.n_slices * self.n_angles


@dataclass
class AmoebaState:
    """Unconstrained batched state of ``K`` evolving amoeba bodies per scene.

    All tensors are batched over ``(B, K, ...)``:
      * ``center_xy_raw``: ``(B, K, 2)`` -> sigmoid mapped into ``[margin, domain - margin]``
      * ``slice_drift_xy``: ``(B, K, S, 2)`` in ``scale_m`` units (zero-meaned across S)
      * ``z_top_raw``: ``(B, K)`` -> softplus offset below terrain in ``scale_m`` units
      * ``dz_raw``: ``(B, K, S-1)`` -> bounded per-slice thickness
      * ``radial_coeffs``: ``(B, K, S, 1 + 2H)`` -> smooth Fourier radial basis in ``scale_m`` units
      * ``rho_raw``: ``(B, K)`` -> tanh mapped into ``[rho_min, rho_max]``
      * ``exist_logit``: ``(B, K)`` -> sigmoid existence gate ``p_k in (0, 1)``
    """
    center_xy_raw: torch.Tensor
    slice_drift_xy: torch.Tensor
    z_top_raw: torch.Tensor
    dz_raw: torch.Tensor
    radial_coeffs: torch.Tensor
    rho_raw: torch.Tensor
    exist_logit: torch.Tensor

    def detach_clone(self) -> "AmoebaState":
        return AmoebaState(
            center_xy_raw=self.center_xy_raw.detach().clone(),
            slice_drift_xy=self.slice_drift_xy.detach().clone(),
            z_top_raw=self.z_top_raw.detach().clone(),
            dz_raw=self.dz_raw.detach().clone(),
            radial_coeffs=self.radial_coeffs.detach().clone(),
            rho_raw=self.rho_raw.detach().clone(),
            exist_logit=self.exist_logit.detach().clone(),
        )


def sample_map_at_xy(
    field_bchw: torch.Tensor,
    xy_m: torch.Tensor,
    domain_x_m: float,
    domain_y_m: float,
    padding_mode: str = "border",
) -> torch.Tensor:
    """Differentiably sample a ``(B, C, H=nx, W=ny)`` map at arbitrary ``(B, ..., 2)`` ``(x_m, y_m)`` coords.

    Respects Mod3D's ``(H=x, W=y)`` tensor convention: ``grid[..., 0]`` indexes ``W=y`` and
    ``grid[..., 1]`` indexes ``H=x``.

    Returns:
        Sampled features of shape ``(B, ..., C)``.
    """
    b, c = field_bchw.shape[:2]
    spatial_shape = xy_m.shape[1:-1]
    pts = xy_m.reshape(b, -1, 2)
    # Map [0, domain] -> [-1, +1] for align_corners=True
    gx = (2.0 * (pts[..., 1] / max(1e-6, domain_y_m)) - 1.0).clamp(-1.05, 1.05)  # W = y
    gy = (2.0 * (pts[..., 0] / max(1e-6, domain_x_m)) - 1.0).clamp(-1.05, 1.05)  # H = x
    grid = torch.stack([gx, gy], dim=-1).unsqueeze(2)  # (B, N, 1, 2)
    sampled = F.grid_sample(
        field_bchw, grid, mode="bilinear", padding_mode=padding_mode, align_corners=True,
    )  # (B, C, N, 1)
    sampled = sampled.squeeze(-1).transpose(1, 2)  # (B, N, C)
    return sampled.reshape(b, *spatial_shape, c)


def decode_amoeba_batch(
    state: AmoebaState,
    cfg: AmoebaConfig,
    fourier_basis: torch.Tensor,
    cos_a: torch.Tensor,
    sin_a: torch.Tensor,
    faces: torch.Tensor,
    terrain_depth_b1hw: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Decode batched unconstrained ``AmoebaState`` into watertight 3D polyhedra & physical stats.

    All operations are strictly vectorized across ``(B, K)`` with zero Python loops and
    guaranteed watertight outward-normal meshes. When ``terrain_depth_b1hw`` is given, every
    ring vertex is kept at least ``cfg.min_clearance_m`` below the (bilinearly interpolated)
    terrain: the top depth is first anchored at the top-slice centre, then the whole body is
    shifted down by the worst per-vertex terrain violation (exact, differentiable ``relu(max)``).
    """
    b, k = state.z_top_raw.shape
    s_n, m_n = cfg.n_slices, cfg.n_angles
    margin_x = 0.04 * cfg.domain_x_m
    margin_y = 0.04 * cfg.domain_y_m

    # 1. Center XY & zero-mean slice drift (clamped smoothly to domain)
    c_sig = torch.sigmoid(state.center_xy_raw)  # (B, K, 2)
    cx_base = margin_x + (cfg.domain_x_m - 2.0 * margin_x) * c_sig[..., 0]
    cy_base = margin_y + (cfg.domain_y_m - 2.0 * margin_y) * c_sig[..., 1]
    base_xy = torch.stack([cx_base, cy_base], dim=-1)  # (B, K, 2)

    # Bound drift magnitude smoothly (~ +/- 450 m) so slices stay coherent
    drift_raw = 4.5 * torch.tanh(state.slice_drift_xy / 4.5)
    drift = (drift_raw - drift_raw.mean(dim=2, keepdim=True)) * cfg.scale_m  # (B, K, S, 2)
    xy = base_xy.unsqueeze(2) + drift  # (B, K, S, 2)
    xy = torch.stack([
        xy[..., 0].clamp(0.0, cfg.domain_x_m),
        xy[..., 1].clamp(0.0, cfg.domain_y_m),
    ], dim=-1)

    # 2. Terrain-clamped strictly monotonic slice depths z_0 < z_1 < ... < z_{S-1}
    if terrain_depth_b1hw is not None:
        z_terr = sample_map_at_xy(
            terrain_depth_b1hw, xy[:, :, 0, :], cfg.domain_x_m, cfg.domain_y_m,
        ).squeeze(-1) + cfg.min_clearance_m  # (B, K)
    else:
        z_terr = xy.new_full((b, k), cfg.min_clearance_m)

    max_z_top = (cfg.z_floor_m - cfg.min_slice_dz_m * (s_n - 1) - 10.0)
    z0_span = (max_z_top - z_terr).clamp_min(10.0)
    z0 = z_terr + z0_span * torch.sigmoid(state.z_top_raw)  # (B, K)

    dz_span = cfg.max_slice_dz_m - cfg.min_slice_dz_m
    dz = cfg.min_slice_dz_m + dz_span * torch.sigmoid(state.dz_raw)  # (B, K, S-1)
    z_cum = torch.cumsum(dz, dim=-1)  # (B, K, S-1)
    total_h = z_cum[..., -1].clamp_min(1.0)
    avail_h = (cfg.z_floor_m - z0).clamp_min(cfg.min_slice_dz_m * (s_n - 1))
    scale_h = torch.minimum(torch.ones_like(total_h), avail_h / total_h)
    z_all = torch.cat([z0.unsqueeze(-1), z0.unsqueeze(-1) + z_cum * scale_h.unsqueeze(-1)], dim=-1)  # (B, K, S)

    # 3. Smooth positive Fourier radial contours (B, K, S, M)
    # fourier_basis: (M, 1 + 2H)
    raw_r = torch.einsum("bksc,mc->bksm", state.radial_coeffs, fourier_basis)
    radii = cfg.min_radius_m + (cfg.max_radius_m - cfg.min_radius_m) * torch.sigmoid(raw_r)

    # 4. Assemble watertight triangle vertices (B, K, S*M + 2, 3)
    x_ring = xy[..., 0:1] + radii * cos_a.view(1, 1, 1, m_n)
    y_ring = xy[..., 1:2] + radii * sin_a.view(1, 1, 1, m_n)

    # 4b. Full-footprint per-vertex + interior terrain & floor clearance: sample terrain across
    # center + concentric interior rings (0.0, 0.35, 0.70, 1.00) on every slice so NO top cap or
    # side facet can cut across an interior mountain valley/canyon, AND clamp cleanly <= z_floor_m.
    if terrain_depth_b1hw is not None:
        r_fracs = xy.new_tensor([0.35, 0.70, 1.00]).view(1, 1, 1, 3, 1)
        x_int = xy[..., 0:1].unsqueeze(3) + (radii.unsqueeze(3) * r_fracs) * cos_a.view(1, 1, 1, 1, m_n)
        y_int = xy[..., 1:2].unsqueeze(3) + (radii.unsqueeze(3) * r_fracs) * sin_a.view(1, 1, 1, 1, m_n)
        ring_int_xy = torch.stack([x_int, y_int], dim=-1).reshape(b, k, s_n, 3 * m_n, 2)
        ctr_xy_exp = xy.unsqueeze(3)  # (B, K, S, 1, 2)
        sample_xy = torch.cat([ctr_xy_exp, ring_int_xy], dim=3)  # (B, K, S, 3*M + 1, 2)
        z_terr_v = sample_map_at_xy(
            terrain_depth_b1hw, sample_xy, cfg.domain_x_m, cfg.domain_y_m,
        ).squeeze(-1)  # (B, K, S, 3*M + 1)
        z_req_s = z_terr_v.amax(dim=-1) + cfg.min_clearance_m  # (B, K, S)
        violation = (z_req_s - z_all).amax(dim=-1)             # (B, K)
        terrain_shift = F.relu(violation)
        z_shifted = z_all + terrain_shift.unsqueeze(-1)
        max_top_allow = cfg.z_floor_m - cfg.min_slice_dz_m * (s_n - 1)
        z_piv = torch.maximum(z_shifted[..., 0], z_req_s.amax(dim=-1)).clamp_max(max_top_allow)  # (B, K)
        above_piv = F.relu(z_shifted - z_piv.unsqueeze(-1))
        below_piv = torch.minimum(z_shifted, z_piv.unsqueeze(-1))
        avail_s = (cfg.z_floor_m - z_piv).clamp_min(1.0)
        span_s = (z_shifted[..., -1] - z_piv).clamp_min(1.0)
        alpha_s = torch.minimum(torch.ones_like(span_s), avail_s / span_s)
        z_all = below_piv + above_piv * alpha_s.unsqueeze(-1)
    else:
        terrain_shift = z_all.new_zeros((b, k))

    z_ring = z_all.unsqueeze(-1).expand_as(x_ring)
    ring_verts = torch.stack([x_ring, y_ring, z_ring], dim=-1).reshape(b, k, s_n * m_n, 3)

    top_c = torch.stack([xy[:, :, 0, 0], xy[:, :, 0, 1], z_all[:, :, 0]], dim=-1).unsqueeze(2)
    bot_c = torch.stack([xy[:, :, -1, 0], xy[:, :, -1, 1], z_all[:, :, -1]], dim=-1).unsqueeze(2)
    verts = torch.cat([ring_verts, top_c, bot_c], dim=2)  # (B, K, V, 3)

    # 5. Physical density contrast & smooth existence probability
    rho_mid = 0.5 * (cfg.rho_min + cfg.rho_max)
    rho_half = 0.5 * (cfg.rho_max - cfg.rho_min)
    rho = rho_mid + rho_half * torch.tanh(state.rho_raw)  # (B, K)
    exist_prob = torch.sigmoid(state.exist_logit)         # (B, K)

    vol_flat, ctr_flat = mesh_volume_and_centroid(verts.reshape(b * k, -1, 3), faces)
    volume = vol_flat.reshape(b, k)
    centroid = ctr_flat.reshape(b, k, 3)

    return {
        "verts": verts,           # (B, K, V, 3)
        "z_all": z_all,           # (B, K, S)
        "xy": xy,                 # (B, K, S, 2)
        "radii": radii,           # (B, K, S, M)
        "rho": rho,               # (B, K)
        "exist_prob": exist_prob, # (B, K)
        "exist_logit": state.exist_logit,
        "volume": volume,         # (B, K)
        "centroid": centroid,     # (B, K, 3)
        "terrain_shift": terrain_shift,  # (B, K) metres pushed down for per-vertex clearance
    }


def amoeba_batch_forward_gz(
    decoded: dict[str, torch.Tensor],
    faces: torch.Tensor,
    stations_bn3: torch.Tensor,
    station_chunk: int = 192,
    use_exist_gate: bool = True,
    g_const: float = G_MGAL,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate exact analytical Pohanka ``gz`` for ``(B, K)`` decoded amoebas in one batched pass.

    Args:
        decoded: output dict from ``decode_amoeba_batch``.
        faces: ``(F, 3)`` triangle indices.
        stations_bn3: ``(B, N, 3)`` station coordinates in metres.
        station_chunk: chunk size along ``N`` to keep peak MPS memory low.
        use_exist_gate: if True, multiply each body's ``rho`` by its smooth ``exist_prob``.

    Returns:
        ``(gz_total (B, N), gz_per_body (B, K, N))`` in mGal.
    """
    verts = decoded["verts"]  # (B, K, V, 3)
    b, k, v_n, _ = verts.shape
    n_obs = stations_bn3.shape[1]
    eff_rho = decoded["rho"] * decoded["exist_prob"] if use_exist_gate else decoded["rho"]

    st_rep = stations_bn3.unsqueeze(1).expand(b, k, n_obs, 3).reshape(b * k, n_obs, 3)
    gz_bk = pohanka_mesh_gz(
        verts.reshape(b * k, v_n, 3),
        faces,
        eff_rho.reshape(b * k),
        st_rep,
        station_chunk=station_chunk,
        g_const=g_const,
    ).reshape(b, k, n_obs)
    return gz_bk.sum(dim=1), gz_bk


def amoeba_batch_smoothness(state: AmoebaState, cfg: AmoebaConfig, weights_bk: torch.Tensor | None = None) -> torch.Tensor:
    """Geological smoothness regularizer for batched ``AmoebaState``."""
    b, k = state.z_top_raw.shape
    w = torch.ones((b, k), device=state.z_top_raw.device, dtype=state.z_top_raw.dtype) if weights_bk is None else weights_bk
    w_sum = w.sum().clamp_min(1.0)

    # 1. Angular harmonic roughness weighted by h^1.5 (prevents star-spikes while allowing blocky H=4 & rugged lobes)
    h_pen = state.radial_coeffs.new_zeros((b, k))
    for h in range(1, cfg.n_harmonics + 1):
        ch = state.radial_coeffs[:, :, :, 2 * h - 1 : 2 * h + 1]
        h_pen = h_pen + (float(h) ** 1.5) * (ch * ch).mean(dim=(-1, -2))

    # 2. Slice-to-slice second-order curvature & drift smoothness (gentle enough for listric bends & stepped shoulders)
    if cfg.n_slices >= 3:
        r_d2 = state.radial_coeffs[:, :, 2:, :] - 2.0 * state.radial_coeffs[:, :, 1:-1, :] + state.radial_coeffs[:, :, :-2, :]
        r_curv = (r_d2 * r_d2).mean(dim=(-1, -2))
        c_d2 = state.slice_drift_xy[:, :, 2:, :] - 2.0 * state.slice_drift_xy[:, :, 1:-1, :] + state.slice_drift_xy[:, :, :-2, :]
        c_curv = (c_d2 * c_d2).mean(dim=(-1, -2))
    else:
        r_curv = h_pen.new_zeros((b, k))
        c_curv = h_pen.new_zeros((b, k))
    c_d1 = state.slice_drift_xy[:, :, 1:, :] - state.slice_drift_xy[:, :, :-1, :]
    c_shear = (c_d1 * c_d1).mean(dim=(-1, -2))
    dz_d1 = state.dz_raw[:, :, 1:] - state.dz_raw[:, :, :-1]
    dz_var = (dz_d1 * dz_d1).mean(dim=-1)

    per_body = 0.03 * h_pen + 0.14 * r_curv + 0.28 * c_curv + 0.03 * c_shear + 0.03 * dz_var
    return (per_body * w).sum() / w_sum


def amoeba_pairwise_overlap_loss(
    decoded: dict[str, torch.Tensor],
    cos_a: torch.Tensor,
    sin_a: torch.Tensor,
    margin_m: float = 15.0,
) -> torch.Tensor:
    """Exact differentiable 3D interpenetration penalty across all active pairs ``(i != j)``.

    For every slice ``s`` of body ``i`` at depth ``z_q = z_i[s]``, linearly interpolates body ``j``'s
    exact horizontal center ``xy_j(z_q)`` and polar contour ``radii_j(z_q)`` at that exact depth
    ``z_q`` and tests all ``M`` perimeter vertices + center of slice ``s`` against ``r_j(z_q, theta)``.
    Strictly zero whenever bodies are disjoint by ``>= margin_m`` (even for steeply dipping dikes,
    mushrooming salt overhangs, and tight contacts/stacks), and strongly penalizes any 3D overlap.
    """
    xy = decoded["xy"]                # (B, K, S, 2)
    z_all = decoded["z_all"]          # (B, K, S)
    radii = decoded["radii"]          # (B, K, S, M)
    prob = decoded["exist_prob"]      # (B, K)
    b, k, s_n, m_n = radii.shape
    if k < 2:
        return xy.new_zeros(())

    # Query depths z_q from body i: (B, K_i, 1, S) vs body j's monotonic z_all: (B, 1, K_j, S)
    z_q = z_all[:, :, None, :].expand(b, k, k, s_n).contiguous()  # (B, K_i, K_j, S)
    z_j = z_all[:, None, :, :].expand(b, k, k, s_n).contiguous()  # (B, K_i, K_j, S)

    # Smooth vertical containment gate of z_q inside [z_j_top - margin, z_j_bot + margin]
    z_in_dist = torch.minimum(z_q - z_j[..., :1], z_j[..., -1:] - z_q) + margin_m
    ov_z = (F.relu(z_in_dist) / max(15.0, margin_m + 15.0)).clamp(0.0, 1.0)  # (B, K_i, K_j, S)

    # Exact bracketing slice index s_idx in [0, S-2] for body j at depth z_q
    s_idx = (torch.searchsorted(z_j.detach(), z_q.detach(), right=True) - 1).clamp(0, s_n - 2)
    s_idx1 = s_idx + 1

    z_lo = torch.gather(z_j, -1, s_idx)
    z_hi = torch.gather(z_j, -1, s_idx1)
    w_z = ((z_q - z_lo) / (z_hi - z_lo).clamp_min(1e-4)).clamp(0.0, 1.0)  # (B, K_i, K_j, S)

    # Interpolate body j's center xy_j(z_q) -> (B, K_i, K_j, S, 2)
    xy_j = xy[:, None, :, :, :].expand(b, k, k, s_n, 2)
    idx_xy0 = s_idx.unsqueeze(-1).expand(b, k, k, s_n, 2)
    idx_xy1 = s_idx1.unsqueeze(-1).expand(b, k, k, s_n, 2)
    ctr_j = (1.0 - w_z.unsqueeze(-1)) * torch.gather(xy_j, 3, idx_xy0) + w_z.unsqueeze(-1) * torch.gather(xy_j, 3, idx_xy1)

    # Interpolate body j's radial contour radii_j(z_q) -> (B, K_i, K_j, S, M)
    rad_j = radii[:, None, :, :, :].expand(b, k, k, s_n, m_n)
    idx_r0 = s_idx.unsqueeze(-1).expand(b, k, k, s_n, m_n)
    idx_r1 = s_idx1.unsqueeze(-1).expand(b, k, k, s_n, m_n)
    r_ring_j = (1.0 - w_z.unsqueeze(-1)) * torch.gather(rad_j, 3, idx_r0) + w_z.unsqueeze(-1) * torch.gather(rad_j, 3, idx_r1)

    # 1. Exact center-to-center directional boundary overlap along u_ij = (ctr_i - ctr_j) / d_ctr:
    #    ALWAYS produces a strictly outward separating gradient (even when bodies are deeply superimposed)
    #    and shrinks the exact facing lobes r_i(-u_ij) and r_j(+u_ij).
    dtheta = 2.0 * math.pi / m_n
    dcx = xy[:, :, None, :, 0] - ctr_j[..., 0]                  # (B, K_i, K_j, S)
    dcy = xy[:, :, None, :, 1] - ctr_j[..., 1]                  # (B, K_i, K_j, S)
    d_ctr = torch.sqrt(dcx * dcx + dcy * dcy + 1e-4)

    def _lookup_r(r_ring: torch.Tensor, ang: torch.Tensor) -> torch.Tensor:
        pos = (ang % (2.0 * math.pi)) / dtheta
        m0 = torch.floor(pos).long() % m_n
        m1 = (m0 + 1) % m_n
        frac = pos - torch.floor(pos)
        return (1.0 - frac) * torch.gather(r_ring, -1, m0) + frac * torch.gather(r_ring, -1, m1)

    ang_ji = torch.atan2(dcy, dcx + 1e-6)                       # direction from j -> i
    ang_ij = ang_ji + math.pi                                   # direction from i -> j
    r_j_toward_i = _lookup_r(r_ring_j, ang_ji.unsqueeze(-1)).squeeze(-1)
    r_i_exp = radii[:, :, None, :, :].expand(b, k, k, s_n, m_n)
    r_i_toward_j = _lookup_r(r_i_exp, ang_ij.unsqueeze(-1)).squeeze(-1)

    pen_sep = (F.relu(r_i_toward_j + r_j_toward_i + margin_m - d_ctr) / 200.0) * ov_z  # (B, K, K, S)

    # 2. Oblique perimeter lobe penetration (for elongated dikes/lobes poking past the center-to-center line),
    #    gated to the non-crossed half-space so gradients never pull a deeply overlapped body across ctr_j.
    ca = cos_a.to(device=xy.device, dtype=xy.dtype).view(1, 1, 1, m_n)
    sa = sin_a.to(device=xy.device, dtype=xy.dtype).view(1, 1, 1, m_n)
    pts_x = xy[..., 0:1] + radii * ca                           # (B, K_i, S, M)
    pts_y = xy[..., 1:2] + radii * sa
    dx = pts_x[:, :, None, :, :] - ctr_j[..., 0:1]              # (B, K_i, K_j, S, M)
    dy = pts_y[:, :, None, :, :] - ctr_j[..., 1:2]
    dist = torch.sqrt(dx * dx + dy * dy + 1e-4)
    ang_p = torch.atan2(dy, dx + 1e-6)
    r_j_dir = _lookup_r(r_ring_j, ang_p)
    # Only apply vertex repulsion when vertex has NOT crossed past ctr_j
    same_side = ((dx * dcx.unsqueeze(-1) + dy * dcy.unsqueeze(-1)) >= 0.0).to(xy.dtype)
    pen_lobe = (F.relu(r_j_dir + margin_m - dist) / 200.0) * ov_z.unsqueeze(-1) * same_side

    sep_sq = pen_sep * pen_sep + 0.30 * pen_sep
    lobe_sq = pen_lobe * pen_lobe + 0.25 * pen_lobe

    # Combine center-to-center separation + oblique lobe penetration per ordered pair (i, j)
    pair_pen = (
        sep_sq.mean(dim=-1) + 0.50 * sep_sq.amax(dim=-1)
        + 0.50 * lobe_sq.mean(dim=(-1, -2)) + 0.25 * lobe_sq.amax(dim=(-1, -2))
    )  # (B, K, K)

    eye = torch.eye(k, device=xy.device, dtype=torch.bool).unsqueeze(0)
    pair_w = (prob.unsqueeze(2) * prob.unsqueeze(1)).masked_fill(eye, 0.0)
    return (pair_pen * pair_w).sum() / float(max(1, b))


@torch.no_grad()
def rasterize_decoded_amoeba(
    decoded: dict[str, torch.Tensor],
    batch_idx: int = 0,
    exist_thresh: float = 0.5,
    nx: int = 64,
    ny: int = 64,
    nz: int = 32,
    cell: float = 50.0,
    terrain_hw: torch.Tensor | None = None,
) -> torch.Tensor:
    """Rasterize active bodies of sample ``batch_idx`` from ``decode_amoeba_batch`` to ``(nz, nx, ny)``.

    Runs on CPU (one host transfer per call instead of hundreds of tiny MPS kernels + syncs) and is
    vectorized over all depth layers of each body. When ``terrain_hw`` is provided (shape ``(H, W)``,
    ``(1, H, W)``, or ``(B, 1, H, W)``), strictly masks out any voxel whose top face ``iz * cell``
    lies above the bilinearly interpolated terrain surface so voxels NEVER intersect terrain.
    """
    z_all_k = decoded["z_all"][batch_idx].detach().float().cpu()      # (K, S)
    xy_k = decoded["xy"][batch_idx].detach().float().cpu()            # (K, S, 2)
    rad_k = decoded["radii"][batch_idx].detach().float().cpu()        # (K, S, M)
    rho_k = decoded["rho"][batch_idx].detach().float().cpu()          # (K,)
    prob_k = decoded["exist_prob"][batch_idx].detach().float().cpu()  # (K,)

    k_n, s_n, m_n = rad_k.shape
    xs = (torch.arange(nx, dtype=torch.float32) + 0.5) * cell
    ys = (torch.arange(ny, dtype=torch.float32) + 0.5) * cell
    zs = (torch.arange(nz, dtype=torch.float32) + 0.5) * cell
    xx, yy = torch.meshgrid(xs, ys, indexing="ij")  # (nx, ny)
    out = torch.zeros((nz, nx, ny), dtype=torch.float32)
    dtheta = 2.0 * math.pi / m_n

    for ik in range(k_n):
        if float(prob_k[ik]) < exist_thresh:
            continue
        z_all = z_all_k[ik].contiguous()
        in_z = (zs >= z_all[0]) & (zs <= z_all[-1])
        if not bool(in_z.any()):
            continue
        zi = zs[in_z]  # (Z,)
        s_idx = (torch.searchsorted(z_all, zi, right=True) - 1).clamp(0, s_n - 2)  # (Z,)
        z_lo = z_all[s_idx]
        z_hi = z_all[s_idx + 1]
        w_z = ((zi - z_lo) / (z_hi - z_lo).clamp_min(1e-6)).unsqueeze(-1)  # (Z, 1)
        ctr = (1.0 - w_z) * xy_k[ik, s_idx] + w_z * xy_k[ik, s_idx + 1]            # (Z, 2)
        r_ring = (1.0 - w_z) * rad_k[ik, s_idx] + w_z * rad_k[ik, s_idx + 1]       # (Z, M)

        dx = xx.unsqueeze(0) - ctr[:, 0].view(-1, 1, 1)  # (Z, nx, ny)
        dy = yy.unsqueeze(0) - ctr[:, 1].view(-1, 1, 1)
        dist = torch.sqrt(dx * dx + dy * dy + 1e-12)
        ang = torch.atan2(dy, dx) % (2.0 * math.pi)
        pos = ang / dtheta
        m0 = torch.floor(pos).long() % m_n
        m1 = (m0 + 1) % m_n
        a_local = (pos - torch.floor(pos)) * dtheta
        n_z = zi.shape[0]
        r0 = torch.gather(r_ring, 1, m0.reshape(n_z, -1)).view_as(dist)
        r1 = torch.gather(r_ring, 1, m1.reshape(n_z, -1)).view_as(dist)
        denom = r1 * torch.sin(dtheta - a_local) + r0 * torch.sin(a_local)
        r_edge = (r0 * r1 * math.sin(dtheta)) / denom.clamp_min(1e-6)
        out[in_z] = out[in_z] + torch.where(dist <= r_edge, rho_k[ik], torch.zeros_like(dist))

    if terrain_hw is not None:
        t_arr = torch.as_tensor(terrain_hw, dtype=torch.float32).detach().cpu()
        if t_arr.ndim == 4:
            t_arr = t_arr[batch_idx, 0]
        elif t_arr.ndim == 3:
            t_arr = t_arr[0] if t_arr.shape[0] == 1 else t_arr[batch_idx]
        if t_arr.shape != (nx, ny):
            t_arr = F.interpolate(
                t_arr.unsqueeze(0).unsqueeze(0), size=(nx, ny), mode="bilinear", align_corners=True,
            )[0, 0]
        z_vox_top = (torch.arange(nz, dtype=torch.float32) * cell).view(nz, 1, 1)
        out = torch.where(z_vox_top >= t_arr.unsqueeze(0), out, torch.zeros_like(out))

    return out
