"""On-the-fly Mod3D polyhedral scene generator for Phase-1 (`p1`) Neural Amoeba training.

Generates watertight stacked-section geological polyhedra (cavities, voids, coal lenses,
sediment basins, rooted salt domes + caprocks/rim-synclines, dipping dikes/sills, mafic
intrusions, high-grade ore bodies) below multi-scale undulating terrain and synthesizes
exact analytical Pohanka surface ``gz`` on MPS/CPU.

Matches the physical difficulty of Mod3D's ``v14`` voxel generator (``hard_prob`` structural
regimes: abutting zero-gap contacts, fault-split pairs, vertical stacks, nested core-in-host
envelopes, salt dome complexes, tight multi-body clusters, broad asymmetric basins/plutons,
strong terrain relief with regional slopes, and correlated 2D geological background clutter)
while staying 100% analytical Pohanka polyhedra.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter
import torch
from torch.utils.data import Dataset

from .amoeba import (
    AmoebaConfig,
    AmoebaState,
    _fourier_basis,
    amoeba_batch_forward_gz,
    build_stacked_prism_faces,
    decode_amoeba_batch,
)
from .body_gen import sample_rugged_body_geometry
from .terrain_gen import (
    TERRAIN_TYPE_LABELS,
    TERRAIN_TYPES,
    generate_realistic_terrain,
)

# Import v14 prior constants when available (keeps exact 7-float Mod3D prior contract)
_INV_PY_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "python"))
if _INV_PY_DIR not in sys.path:
    sys.path.insert(0, _INV_PY_DIR)
try:
    from v14.priors import PRIOR_DIM, PRIOR_RHO_SCALE, V14_PRIOR_PRESETS, _STYLE_TO_IDX
except ImportError:
    PRIOR_DIM = 7
    PRIOR_RHO_SCALE = 2.67
    _STYLE_TO_IDX = {"compact": 3, "surficial": 4, "rooted": 5, "layered": 6}
    V14_PRIOR_PRESETS = {}


ARCHETYPES = (
    "air_cavity",
    "water_cavity",
    "coal_light",
    "sediment_basin",
    "salt_dome",
    "mafic_intrusion",
    "dike_sill",
    "ore_body",
)

ARCHETYPE_WEIGHTS = np.array([0.12, 0.10, 0.09, 0.14, 0.12, 0.17, 0.12, 0.14], dtype=np.float64)
ARCHETYPE_WEIGHTS /= ARCHETYPE_WEIGHTS.sum()

_ARCH_STYLE = {
    "air_cavity": "compact",
    "water_cavity": "compact",
    "coal_light": "layered",
    "sediment_basin": "surficial",
    "salt_dome": "rooted",
    "mafic_intrusion": "compact",
    "dike_sill": "layered",
    "ore_body": "compact",
    "caprock": "layered",
}

SCENE_TYPES = (
    "isolated_multi",
    "abutting_contact",
    "fault_split",
    "vertical_stack",
    "zoned_pair",
    "salt_dome_complex",
    "tight_cluster",
    "broad_basin_pluton",
)
SCENE_TYPE_LABELS = {
    0: "Multi",
    1: "Contact",
    2: "FaultSplit",
    3: "VertStack",
    4: "ZonedPair",
    5: "SaltComplex",
    6: "TightCluster",
    7: "BroadBasin",
}
_HARD_REGIME_IDS = (1, 2, 3, 4, 5, 6, 7)
_HARD_REGIME_WEIGHTS = np.array([0.16, 0.15, 0.16, 0.14, 0.14, 0.13, 0.12], dtype=np.float64)
_HARD_REGIME_WEIGHTS /= _HARD_REGIME_WEIGHTS.sum()


def _logit(p: float) -> float:
    p_c = max(1e-4, min(1.0 - 1e-4, float(p)))
    return math.log(p_c / (1.0 - p_c))


def _generate_terrain_np(
    rng: np.random.Generator,
    grid_n: int,
    domain_m: float,
    z_floor_m: float = 1600.0,
) -> np.ndarray:
    """Backward-compatible wrapper returning realistic geomorphological terrain depth [m]."""
    return generate_realistic_terrain(
        rng, grid_n=grid_n, domain_x_m=domain_m, domain_y_m=domain_m, z_floor_m=z_floor_m,
    )["terrain"]


def _generate_clutter_unit_np(rng: np.random.Generator, grid_n: int) -> np.ndarray:
    """Zero-mean, unit-RMS smooth 2D correlated geological background clutter."""
    raw = rng.standard_normal((grid_n, grid_n)).astype(np.float32)
    scale = max(1.0, grid_n / 24.0)
    sig = float(rng.uniform(1.2, 3.2)) * scale
    clut = gaussian_filter(raw, sigma=sig, mode="reflect")
    clut = clut - float(clut.mean())
    rms = float(np.sqrt(np.mean(clut * clut)))
    if rms > 1e-6:
        clut = clut / rms
    return clut.astype(np.float32)


def _sample_terrain_bilinear_np(terrain_hw: np.ndarray, cfg: AmoebaConfig, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Corner-aligned bilinear lookup on ``terrain_hw`` matching ``sample_map_at_xy``."""
    h, w = terrain_hw.shape
    fx = np.clip((xs / max(1e-6, cfg.domain_x_m)) * (h - 1), 0.0, h - 1.0001)
    fy = np.clip((ys / max(1e-6, cfg.domain_y_m)) * (w - 1), 0.0, w - 1.0001)
    ix0 = np.floor(fx).astype(np.int32)
    iy0 = np.floor(fy).astype(np.int32)
    ix1 = np.minimum(h - 1, ix0 + 1)
    iy1 = np.minimum(w - 1, iy0 + 1)
    wx = fx - ix0
    wy = fy - iy0
    v00 = terrain_hw[ix0, iy0]
    v10 = terrain_hw[ix1, iy0]
    v01 = terrain_hw[ix0, iy1]
    v11 = terrain_hw[ix1, iy1]
    return (1.0 - wx) * ((1.0 - wy) * v00 + wy * v01) + wx * ((1.0 - wy) * v10 + wy * v11)


def _local_z_terr(
    terrain_hw: np.ndarray,
    cfg: AmoebaConfig,
    cx: float,
    cy: float,
    footprint_r_m: float = 0.0,
) -> float:
    """Worst-case terrain depth [m] + clearance across ``(cx, cy)`` or a horizontal disk of radius ``footprint_r_m``."""
    if footprint_r_m <= 1.0:
        z_max = float(_sample_terrain_bilinear_np(terrain_hw, cfg, np.array([cx]), np.array([cy]))[0])
    else:
        angs = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False, dtype=np.float32)
        ca, sa = np.cos(angs), np.sin(angs)
        rs = np.array([0.35, 0.70, 1.00], dtype=np.float32) * float(footprint_r_m)
        xs = np.concatenate([[cx], (cx + np.outer(rs, ca)).ravel()])
        ys = np.concatenate([[cy], (cy + np.outer(rs, sa)).ravel()])
        z_max = float(_sample_terrain_bilinear_np(terrain_hw, cfg, xs, ys).max())
    return z_max + max(cfg.min_clearance_m, 18.0)


def _sigmoid_np(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


_NP_FOURIER_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def _get_fourier_np(n_angles: int, n_harmonics: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    key = (int(n_angles), int(n_harmonics))
    if key not in _NP_FOURIER_CACHE:
        angles = np.linspace(0.0, 2.0 * math.pi, n_angles, endpoint=False, dtype=np.float32)
        cols = [np.ones_like(angles)]
        for h in range(1, n_harmonics + 1):
            cols.append(np.cos(h * angles))
            cols.append(np.sin(h * angles))
        _NP_FOURIER_CACHE[key] = (np.stack(cols, axis=-1), np.cos(angles), np.sin(angles))
    return _NP_FOURIER_CACHE[key]


def _decode_body_slices_np(
    bp: dict,
    cfg: AmoebaConfig,
    terrain_hw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact NumPy mirror of ``decode_amoeba_batch`` for one body: returns ``(z_all (S,), xy (S,2), radii (S,M))``."""
    s_n, m_n = cfg.n_slices, cfg.n_angles
    basis, cos_a, sin_a = _get_fourier_np(m_n, cfg.n_harmonics)
    margin_x, margin_y = 0.04 * cfg.domain_x_m, 0.04 * cfg.domain_y_m

    c_sig = _sigmoid_np(bp["center_xy_raw"])
    base_xy = np.array([
        margin_x + (cfg.domain_x_m - 2.0 * margin_x) * float(c_sig[0]),
        margin_y + (cfg.domain_y_m - 2.0 * margin_y) * float(c_sig[1]),
    ], dtype=np.float32)

    drift_raw = 4.5 * np.tanh(bp["slice_drift_xy"] / 4.5)
    drift = (drift_raw - drift_raw.mean(axis=0, keepdims=True)) * cfg.scale_m
    xy = base_xy[None, :] + drift
    xy[:, 0] = np.clip(xy[:, 0], 0.0, cfg.domain_x_m)
    xy[:, 1] = np.clip(xy[:, 1], 0.0, cfg.domain_y_m)

    z_terr = float(_sample_terrain_bilinear_np(terrain_hw, cfg, xy[0:1, 0], xy[0:1, 1])[0]) + cfg.min_clearance_m
    max_z_top = cfg.z_floor_m - cfg.min_slice_dz_m * (s_n - 1) - 10.0
    z0_span = max(10.0, max_z_top - z_terr)
    z0 = z_terr + z0_span * float(_sigmoid_np(float(bp["z_top_raw"])))

    dz = cfg.min_slice_dz_m + (cfg.max_slice_dz_m - cfg.min_slice_dz_m) * _sigmoid_np(bp["dz_raw"])
    z_cum = np.cumsum(dz)
    total_h = max(1.0, float(z_cum[-1]))
    avail_h = max(cfg.min_slice_dz_m * (s_n - 1), cfg.z_floor_m - z0)
    scale_h = min(1.0, avail_h / total_h)
    z_all = np.concatenate([[z0], z0 + z_cum * scale_h]).astype(np.float32)

    raw_r = bp["radial_coeffs"] @ basis.T  # (S, M)
    radii = (cfg.min_radius_m + (cfg.max_radius_m - cfg.min_radius_m) * _sigmoid_np(raw_r)).astype(np.float32)

    # Full-footprint terrain shift (exact mirror of decode_amoeba_batch step 4b)
    r_fracs = np.array([0.35, 0.70, 1.00], dtype=np.float32)[:, None]
    z_req_s = np.empty((s_n,), dtype=np.float32)
    for s in range(s_n):
        xs = np.concatenate([[xy[s, 0]], (xy[s, 0] + (r_fracs * radii[s][None, :]) * cos_a[None, :]).ravel()])
        ys = np.concatenate([[xy[s, 1]], (xy[s, 1] + (r_fracs * radii[s][None, :]) * sin_a[None, :]).ravel()])
        z_req_s[s] = float(_sample_terrain_bilinear_np(terrain_hw, cfg, xs, ys).max()) + cfg.min_clearance_m

    terr_shift = max(0.0, float((z_req_s - z_all).max()))
    z_shifted = z_all + terr_shift
    max_top_allow = cfg.z_floor_m - cfg.min_slice_dz_m * (s_n - 1)
    z_piv = min(max_top_allow, max(float(z_shifted[0]), float(z_req_s.max())))
    above = np.maximum(0.0, z_shifted - z_piv)
    below = np.minimum(z_shifted, z_piv)
    avail_s = max(1.0, cfg.z_floor_m - z_piv)
    span_s = max(1.0, float(z_shifted[-1]) - z_piv)
    alpha_s = min(1.0, avail_s / span_s)
    z_all = (below + above * alpha_s).astype(np.float32)
    return z_all, xy, radii


def _interp_slice_at_z(
    z_all: np.ndarray,
    xy: np.ndarray,
    radii: np.ndarray,
    z_q: float,
) -> tuple[float, float, np.ndarray]:
    if z_q <= float(z_all[0]):
        return float(xy[0, 0]), float(xy[0, 1]), radii[0]
    if z_q >= float(z_all[-1]):
        return float(xy[-1, 0]), float(xy[-1, 1]), radii[-1]
    idx = int(np.searchsorted(z_all, z_q, side="right")) - 1
    idx = max(0, min(len(z_all) - 2, idx))
    w = (z_q - float(z_all[idx])) / max(1e-6, float(z_all[idx + 1] - z_all[idx]))
    cx = (1.0 - w) * float(xy[idx, 0]) + w * float(xy[idx + 1, 0])
    cy = (1.0 - w) * float(xy[idx, 1]) + w * float(xy[idx + 1, 1])
    rad = (1.0 - w) * radii[idx] + w * radii[idx + 1]
    return cx, cy, rad


def _slice_polygons_overlap_2d(
    cxa: float, cya: float, ra: np.ndarray,
    cxb: float, cyb: float, rb: np.ndarray,
    cos_a: np.ndarray, sin_a: np.ndarray,
    margin_m: float,
) -> bool:
    d_ctr = math.hypot(cxa - cxb, cya - cyb)
    if d_ctr >= float(ra.max()) + float(rb.max()) + margin_m:
        return False
    m_n = len(ra)
    dtheta = 2.0 * math.pi / m_n

    def _pts_in_poly(px: np.ndarray, py: np.ndarray, cx: float, cy: float, r_ring: np.ndarray) -> bool:
        dx = px - cx
        dy = py - cy
        dist = np.hypot(dx, dy)
        ang = np.arctan2(dy, dx) % (2.0 * math.pi)
        pos = ang / dtheta
        m0 = np.floor(pos).astype(np.int32) % m_n
        m1 = (m0 + 1) % m_n
        frac = pos - np.floor(pos)
        r_dir = (1.0 - frac) * r_ring[m0] + frac * r_ring[m1]
        return bool(np.any(dist < r_dir + margin_m))

    ax = np.concatenate([[cxa], cxa + ra * cos_a])
    ay = np.concatenate([[cya], cya + ra * sin_a])
    if _pts_in_poly(ax, ay, cxb, cyb, rb):
        return True
    bx = np.concatenate([[cxb], cxb + rb * cos_a])
    by = np.concatenate([[cyb], cyb + rb * sin_a])
    return _pts_in_poly(bx, by, cxa, cya, ra)


def _bodies_overlap_3d(bp_a: dict, bp_b: dict, margin_m: float = 24.0) -> bool:
    """Exact 3D stacked-section polyhedron overlap check with safety margin ``margin_m``."""
    za, xya, rada = bp_a["_geom"]
    zb, xyb, radb = bp_b["_geom"]
    if float(za[-1]) + margin_m <= float(zb[0]) or float(zb[-1]) + margin_m <= float(za[0]):
        return False

    z_ov_lo = max(float(za[0]), float(zb[0]))
    z_ov_hi = min(float(za[-1]), float(zb[-1]))
    if z_ov_hi < z_ov_lo:
        # Within vertical margin_m gap: test closest end caps against each other
        z_checks = [0.5 * (z_ov_lo + z_ov_hi)]
    else:
        z_checks = list(np.linspace(z_ov_lo, z_ov_hi, 5))
        for z in za:
            if z_ov_lo <= float(z) <= z_ov_hi:
                z_checks.append(float(z))
        for z in zb:
            if z_ov_lo <= float(z) <= z_ov_hi:
                z_checks.append(float(z))

    _, cos_a, sin_a = _get_fourier_np(rada.shape[1], 1)
    for zq in z_checks:
        cxa, cya, ra = _interp_slice_at_z(za, xya, rada, zq)
        cxb, cyb, rb = _interp_slice_at_z(zb, xyb, radb, zq)
        if _slice_polygons_overlap_2d(cxa, cya, ra, cxb, cyb, rb, cos_a, sin_a, margin_m):
            return True
    return False


def _overlaps_any(bp: dict, bodies: list[dict], margin_m: float = 24.0) -> bool:
    return any(_bodies_overlap_3d(bp, other, margin_m=margin_m) for other in bodies)


def _pack_body_params(
    cfg: AmoebaConfig,
    terrain_hw: np.ndarray,
    cx: float,
    cy: float,
    z_top: float,
    height: float,
    r_base: float,
    taper: np.ndarray,
    rho: float,
    dip_scale: float,
    dip_ang: float,
    ellip_amp: float,
    ellip_ang: float,
    lobe3_amp: float = 0.0,
    lobe3_ang: float = 0.0,
    twist_rad: float = 0.0,
    rng: np.random.Generator | None = None,
    rugged_prob: float = 0.0,
    arch: str = "mafic_intrusion",
    rugged_geom: dict | None = None,
) -> dict:
    """Encode physical polyhedron geometry into unconstrained ``AmoebaState`` coordinates.

    When ``rugged_geom`` is supplied (or sampled with probability ``rugged_prob`` via ``rng``),
    uses realistic rugged geological section geometry (blocky horsts, half-grabens, listric/folded
    dikes, laccoliths, crinkled diapirs, irregular karst caverns) projected onto ``cfg``'s exact
    mesh resolution.
    """
    s_n = cfg.n_slices
    n_coeff = cfg.n_radial_coeffs
    s_u = np.linspace(0.0, 1.0, s_n, dtype=np.float32)

    m_x = 0.04 * cfg.domain_x_m
    m_y = 0.04 * cfg.domain_y_m
    cx_c = float(np.clip(cx, m_x + 30.0, cfg.domain_x_m - m_x - 30.0))
    cy_c = float(np.clip(cy, m_y + 30.0, cfg.domain_y_m - m_y - 30.0))

    if len(taper) != s_n:
        taper = np.interp(s_u, np.linspace(0.0, 1.0, len(taper)), taper).astype(np.float32)

    rg = rugged_geom
    if rg is None and rng is not None and rugged_prob > 0.0 and float(rng.random()) < rugged_prob:
        rg = sample_rugged_body_geometry(
            rng, cfg, arch=arch, r_base=r_base, height=height, taper_base=taper,
            dip_scale=dip_scale, dip_ang=dip_ang, ellip_amp=ellip_amp, ellip_ang=ellip_ang,
            lobe3_amp=lobe3_amp, lobe3_ang=lobe3_ang, twist_rad=twist_rad,
        )

    if rg is not None:
        drift_xy = rg["slice_drift_xy"].astype(np.float32, copy=True)
        r_top_est = float(rg["r_top_est"])
        dz_weights = rg["dz_weights"]
        radial_coeffs = rg["radial_coeffs"].astype(np.float32, copy=True)
    else:
        drift_xy = np.zeros((s_n, 2), dtype=np.float32)
        drift_1d = (s_u - 0.5) * float(dip_scale) * 2.0
        drift_xy[:, 0] = drift_1d * math.cos(dip_ang)
        drift_xy[:, 1] = drift_1d * math.sin(dip_ang)
        r_top_est = float(r_base) * float(taper[0]) * (1.0 + 0.35 * abs(float(ellip_amp)))
        dz_weights = None
        radial_coeffs = np.zeros((s_n, n_coeff), dtype=np.float32)
        for s in range(s_n):
            rs = float(np.clip(r_base * float(taper[s]), cfg.min_radius_m + 14.0, cfg.max_radius_m - 40.0))
            r_frac = (rs - cfg.min_radius_m) / (cfg.max_radius_m - cfg.min_radius_m)
            radial_coeffs[s, 0] = _logit(float(np.clip(r_frac, 0.025, 0.92)))
            ang_e = ellip_ang + (float(s_u[s]) - 0.5) * twist_rad
            if cfg.n_harmonics >= 2:
                radial_coeffs[s, 3] = ellip_amp * math.cos(2.0 * ang_e)
                radial_coeffs[s, 4] = ellip_amp * math.sin(2.0 * ang_e)
            if cfg.n_harmonics >= 3:
                ang_l = lobe3_ang + (float(s_u[s]) - 0.5) * 0.5 * twist_rad
                radial_coeffs[s, 5] = lobe3_amp * math.cos(3.0 * ang_l)
                radial_coeffs[s, 6] = lobe3_amp * math.sin(3.0 * ang_l)

    # Compute worst-case terrain depth across the top-slice footprint (including drift & ruggedness)
    top_cx = cx_c + float(drift_xy[0, 0]) * cfg.scale_m
    top_cy = cy_c + float(drift_xy[0, 1]) * cfg.scale_m
    z_terr_ctr = float(_sample_terrain_bilinear_np(terrain_hw, cfg, np.array([top_cx]), np.array([top_cy]))[0]) + cfg.min_clearance_m
    z_terr_fp = _local_z_terr(terrain_hw, cfg, top_cx, top_cy, footprint_r_m=r_top_est)
    min_h = cfg.min_slice_dz_m * (s_n - 1) + 15.0
    max_z_top = cfg.z_floor_m - cfg.min_slice_dz_m * (s_n - 1) - 10.0
    z_top_c = float(np.clip(z_top, z_terr_fp + 6.0, max(z_terr_fp + 10.0, max_z_top - 40.0)))
    max_h = max(min_h, cfg.z_floor_m - z_top_c - 18.0)
    height_c = float(np.clip(height, min_h, max_h))

    c_raw_x = _logit((cx_c - m_x) / (cfg.domain_x_m - 2.0 * m_x))
    c_raw_y = _logit((cy_c - m_y) / (cfg.domain_y_m - 2.0 * m_y))

    z0_frac = (z_top_c - z_terr_ctr) / max(10.0, max_z_top - z_terr_ctr)
    z_top_raw = _logit(float(np.clip(z0_frac, 0.01, 0.94)))

    if dz_weights is not None:
        dz_each_arr = np.clip(height_c * dz_weights, cfg.min_slice_dz_m + 3.0, cfg.max_slice_dz_m - 5.0)
        dz_frac_arr = (dz_each_arr - cfg.min_slice_dz_m) / max(1.0, cfg.max_slice_dz_m - cfg.min_slice_dz_m)
        dz_raw = np.array([_logit(float(np.clip(f, 0.02, 0.96))) for f in dz_frac_arr], dtype=np.float32)
    else:
        dz_each = height_c / max(1, s_n - 1)
        dz_frac = (dz_each - cfg.min_slice_dz_m) / max(1.0, cfg.max_slice_dz_m - cfg.min_slice_dz_m)
        dz_raw = np.full((s_n - 1,), _logit(float(np.clip(dz_frac, 0.02, 0.96))), dtype=np.float32)

    rho_c = float(np.clip(rho, cfg.rho_min + 0.01, cfg.rho_max - 0.01))
    rho_mid = 0.5 * (cfg.rho_min + cfg.rho_max)
    rho_half = 0.5 * (cfg.rho_max - cfg.rho_min)
    rho_raw = math.atanh(max(-0.995, min(0.995, (rho_c - rho_mid) / rho_half)))

    bp = {
        "center_xy_raw": np.array([c_raw_x, c_raw_y], dtype=np.float32),
        "slice_drift_xy": drift_xy,
        "z_top_raw": np.float32(z_top_raw),
        "dz_raw": dz_raw,
        "radial_coeffs": radial_coeffs,
        "rho_raw": np.float32(rho_raw),
        "rho": np.float32(rho_c),
        # Physical summary used by multi-body hard-scene constructors
        "cx": cx_c,
        "cy": cy_c,
        "z_top": z_top_c,
        "height": height_c,
        "r_base": float(r_base),
        "dip_scale": float(dip_scale),
        "dip_ang": float(dip_ang),
        "ellip_amp": float(ellip_amp),
        "ellip_ang": float(ellip_ang),
        "lobe3_amp": float(lobe3_amp),
        "lobe3_ang": float(lobe3_ang),
        "taper": taper.astype(np.float32),
        "rugged_geom": rg,
    }
    bp["_geom"] = _decode_body_slices_np(bp, cfg, terrain_hw)
    return bp


def _sample_single_body_params(
    rng: np.random.Generator,
    cfg: AmoebaConfig,
    terrain_hw: np.ndarray,
    existing_xy: list[tuple[float, float, float]],
    archetype: str | None = None,
    min_sep_m: float = 460.0,
    sep_rad_mult: float = 1.40,
    margin_frac: float = 0.095,
    forced_xy: tuple[float, float] | None = None,
    forced_z_top: float | None = None,
    forced_rho: float | None = None,
    forced_r_scale: float = 1.0,
    terrain_info: dict | None = None,
    existing_bodies: list[dict] | None = None,
    overlap_margin_m: float = 26.0,
    rugged_prob: float = 0.75,
) -> tuple[dict | None, str]:
    """Sample unconstrained ``AmoebaState`` parameters for one strictly non-overlapping geological polyhedron."""
    arch = archetype if archetype is not None else str(rng.choice(ARCHETYPES, p=ARCHETYPE_WEIGHTS))
    s_n = cfg.n_slices
    margin_x = margin_frac * cfg.domain_x_m
    margin_y = margin_frac * cfg.domain_y_m
    s_u = np.linspace(0.0, 1.0, s_n, dtype=np.float32)

    ellip_amp = float(rng.uniform(0.0, 0.65))
    ellip_ang = float(rng.uniform(0.0, math.pi))
    lobe3_amp = float(rng.uniform(0.0, 0.28)) if cfg.n_harmonics >= 3 else 0.0
    lobe3_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    twist_rad = float(rng.uniform(-0.35, 0.35)) if rng.random() < 0.35 else 0.0
    deep_shift = float(rng.uniform(160.0, 380.0)) if rng.random() < 0.22 else 0.0

    if arch == "air_cavity":
        rho = float(rng.uniform(-2.67, -2.25))
        r_base = float(rng.uniform(100.0, 260.0))
        z_off = float(rng.uniform(45.0, 260.0)) + 0.5 * deep_shift
        height = float(rng.uniform(130.0, 360.0))
        taper = np.sqrt(np.clip(1.0 - 0.55 * (2.0 * s_u - 1.0) ** 2, 0.35, 1.0))
        dip_scale = float(rng.uniform(0.0, 0.9))
    elif arch == "water_cavity":
        rho = float(rng.uniform(-1.82, -1.52))
        r_base = float(rng.uniform(120.0, 300.0))
        z_off = float(rng.uniform(55.0, 310.0)) + 0.6 * deep_shift
        height = float(rng.uniform(150.0, 410.0))
        taper = np.sqrt(np.clip(1.0 - 0.50 * (2.0 * s_u - 1.0) ** 2, 0.40, 1.0))
        dip_scale = float(rng.uniform(0.0, 1.1))
    elif arch == "coal_light":
        rho = float(rng.uniform(-1.45, -0.90))
        r_base = float(rng.uniform(170.0, 410.0))
        z_off = float(rng.uniform(60.0, 360.0)) + 0.7 * deep_shift
        height = float(rng.uniform(130.0, 380.0))
        taper = 0.75 + 0.25 * np.sin(math.pi * s_u)
        dip_scale = float(rng.uniform(0.2, 1.7))
        ellip_amp = float(rng.uniform(0.20, 0.80))
    elif arch == "sediment_basin":
        rho = float(rng.uniform(-0.78, -0.20))
        r_base = float(rng.uniform(280.0, 620.0))
        z_off = float(rng.uniform(12.0, 75.0))
        height = float(rng.uniform(220.0, 560.0))
        taper = np.linspace(1.18, 0.42, s_n, dtype=np.float32)
        dip_scale = float(rng.uniform(0.0, 0.9))
        lobe3_amp = float(rng.uniform(0.05, 0.34)) if cfg.n_harmonics >= 3 else 0.0
    elif arch == "salt_dome":
        rho = float(rng.uniform(-0.56, -0.34))
        r_base = float(rng.uniform(210.0, 430.0))
        z_off = float(rng.uniform(75.0, 320.0))
        height = float(rng.uniform(620.0, 1100.0))
        taper = np.array([0.70, 1.16, 1.08, 0.76, 0.86, 1.14][:s_n], dtype=np.float32)
        dip_scale = float(rng.uniform(0.1, 1.2))
    elif arch == "dike_sill":
        is_dike = bool(rng.random() < 0.60)
        rho = float(rng.uniform(0.32, 1.15)) if rng.random() < 0.78 else float(rng.uniform(-1.35, -0.45))
        r_base = float(rng.uniform(200.0, 420.0))
        z_off = float(rng.uniform(45.0, 320.0)) + 0.5 * deep_shift
        height = float(rng.uniform(360.0, 820.0)) if is_dike else float(rng.uniform(130.0, 260.0))
        taper = np.linspace(0.92, 1.06, s_n, dtype=np.float32)
        dip_scale = float(rng.uniform(1.1, 2.7)) if is_dike else float(rng.uniform(0.1, 0.8))
        ellip_amp = float(rng.uniform(0.55, 1.05))
        lobe3_amp = float(rng.uniform(0.0, 0.14)) if cfg.n_harmonics >= 3 else 0.0
    elif arch == "mafic_intrusion":
        rho = float(rng.uniform(0.28, 0.80))
        r_base = float(rng.uniform(190.0, 470.0))
        z_off = float(rng.uniform(70.0, 380.0)) + deep_shift
        height = float(rng.uniform(260.0, 740.0))
        taper = np.linspace(0.80, 1.14, s_n, dtype=np.float32) * (0.85 + 0.2 * np.sin(math.pi * s_u))
        dip_scale = float(rng.uniform(0.3, 2.1))
    else:  # ore_body
        rho = float(rng.uniform(0.85, 1.72))
        r_base = float(rng.uniform(110.0, 290.0))
        z_off = float(rng.uniform(55.0, 340.0)) + 0.7 * deep_shift
        height = float(rng.uniform(160.0, 440.0))
        taper = np.sqrt(np.clip(1.0 - 0.55 * (2.0 * s_u - 1.0) ** 2, 0.35, 1.0))
        dip_scale = float(rng.uniform(0.2, 1.7))

    r_base = r_base * float(forced_r_scale)
    if forced_rho is not None:
        rho = float(forced_rho)
    dip_ang = float(rng.uniform(0.0, 2.0 * math.pi))

    # Geologically coupled XY hint (sediment_basin -> topographic basin; mafic/ore -> mountain massif)
    hint_xy = None
    if forced_xy is None and terrain_info is not None:
        if arch == "sediment_basin" and terrain_info.get("basin_xy") is not None and rng.random() < 0.70:
            hint_xy = terrain_info["basin_xy"]
        elif arch in ("mafic_intrusion", "ore_body") and terrain_info.get("mountain_xy") is not None and rng.random() < 0.45:
            hint_xy = terrain_info["mountain_xy"]

    max_tries = 1 if forced_xy is not None else 36
    for attempt in range(max_tries):
        if forced_xy is not None:
            cx, cy = float(forced_xy[0]), float(forced_xy[1])
        elif attempt == 0 and hint_xy is not None:
            jitter = 0.08 * min(cfg.domain_x_m, cfg.domain_y_m)
            cx = float(np.clip(hint_xy[0] + rng.uniform(-jitter, jitter), margin_x, cfg.domain_x_m - margin_x))
            cy = float(np.clip(hint_xy[1] + rng.uniform(-jitter, jitter), margin_y, cfg.domain_y_m - margin_y))
        else:
            cx = float(rng.uniform(margin_x, cfg.domain_x_m - margin_x))
            cy = float(rng.uniform(margin_y, cfg.domain_y_m - margin_y))

        # Gently shrink radius on late retries in crowded 3-4 body scenes so valid non-overlapping slots fit
        r_try = r_base * (0.82 if attempt >= 24 else (0.90 if attempt >= 16 else 1.0))
        if forced_xy is None and existing_xy and attempt < 28:
            if any(math.hypot(cx - ox, cy - oy) < max(min_sep_m, sep_rad_mult * (o_r + r_try) * 0.65) for ox, oy, o_r in existing_xy):
                continue

        z_terr = _local_z_terr(terrain_hw, cfg, cx, cy, footprint_r_m=r_try)
        z_top = float(forced_z_top) if forced_z_top is not None else (z_terr + z_off)
        bp = _pack_body_params(
            cfg, terrain_hw, cx, cy, z_top, height, r_try, taper, rho,
            dip_scale, dip_ang, ellip_amp, ellip_ang, lobe3_amp, lobe3_ang, twist_rad,
            rng=rng, rugged_prob=rugged_prob, arch=arch,
        )
        if existing_bodies and _overlaps_any(bp, existing_bodies, margin_m=overlap_margin_m):
            continue
        existing_xy.append((bp["cx"], bp["cy"], bp["r_base"]))
        return bp, arch

    return None, arch


def _sample_hard_scene(
    rng: np.random.Generator,
    cfg: AmoebaConfig,
    terrain_hw: np.ndarray,
    regime_id: int,
    min_bodies: int,
    max_bodies: int,
    terrain_info: dict | None = None,
    rugged_prob: float = 0.75,
) -> tuple[list[dict], list[str], int]:
    """Generate one ``v14``-difficulty multi-body structural geology scene."""
    bodies: list[dict] = []
    archs: list[str] = []
    existing_xy: list[tuple[float, float, float]] = []
    s_n = cfg.n_slices
    s_u = np.linspace(0.0, 1.0, s_n, dtype=np.float32)

    if max_bodies < 2 and regime_id in (1, 2, 3, 4, 5, 6):
        regime_id = 7  # broad_basin_pluton supports 1 body cleanly

    # 1. Abutting close-contact: two contrasting non-overlapping bodies placed tightly side-by-side
    if regime_id == 1:
        pos_arch = str(rng.choice(["mafic_intrusion", "ore_body", "dike_sill"]))
        neg_arch = str(rng.choice(["sediment_basin", "coal_light", "water_cavity", "salt_dome"]))
        a1, a2 = (pos_arch, neg_arch) if rng.random() < 0.5 else (neg_arch, pos_arch)
        cx1 = float(rng.uniform(0.28, 0.72) * cfg.domain_x_m)
        cy1 = float(rng.uniform(0.28, 0.72) * cfg.domain_y_m)
        bp1, arch1 = _sample_single_body_params(
            rng, cfg, terrain_hw, existing_xy, archetype=a1, forced_xy=(cx1, cy1), forced_r_scale=0.88,
            rugged_prob=rugged_prob,
        )
        bodies.append(bp1)
        archs.append(arch1)

        rho2 = None
        if arch1 == "dike_sill" and float(bp1["rho"]) < 0.0:
            rho2 = float(rng.uniform(0.40, 1.25))
        elif arch1 == "dike_sill" and float(bp1["rho"]) > 0.0:
            rho2 = float(rng.uniform(-1.35, -0.35))
        z_top2 = bp1["z_top"] + float(rng.uniform(-70.0, 90.0))

        # Step outward along contact_ang until the two bodies are tightly adjacent with zero 3D overlap
        bp2_ok = None
        for _ in range(12):
            contact_ang = float(rng.uniform(0.0, 2.0 * math.pi))
            r1_max = float(bp1["_geom"][2].max())
            for mult in (1.05, 1.18, 1.32, 1.50, 1.70, 1.95):
                sep = mult * (r1_max + 220.0)
                cx2 = bp1["cx"] + sep * math.cos(contact_ang)
                cy2 = bp1["cy"] + sep * math.sin(contact_ang)
                if not (0.10 * cfg.domain_x_m <= cx2 <= 0.90 * cfg.domain_x_m and 0.10 * cfg.domain_y_m <= cy2 <= 0.90 * cfg.domain_y_m):
                    break
                cand, arch2 = _sample_single_body_params(
                    rng, cfg, terrain_hw, existing_xy, archetype=a2,
                    forced_xy=(cx2, cy2), forced_z_top=z_top2, forced_rho=rho2, forced_r_scale=0.84,
                    existing_bodies=bodies, overlap_margin_m=26.0, rugged_prob=rugged_prob,
                )
                if cand is not None:
                    bp2_ok = (cand, arch2)
                    break
            if bp2_ok is not None:
                break
        if bp2_ok is not None:
            bodies.append(bp2_ok[0])
            archs.append(bp2_ok[1])
        if max_bodies >= 3 and rng.random() < 0.40:
            bp3, arch3 = _sample_single_body_params(
                rng, cfg, terrain_hw, existing_xy, min_sep_m=420.0, existing_bodies=bodies,
                rugged_prob=rugged_prob,
            )
            if bp3 is not None:
                bodies.append(bp3)
                archs.append(arch3)
        return bodies, archs, regime_id

    # 2. Planar fault split: one parent body offset cleanly across a fault into non-overlapping blocks
    if regime_id == 2:
        arch = str(rng.choice(["mafic_intrusion", "coal_light", "ore_body", "dike_sill", "sediment_basin"]))
        cx0 = float(rng.uniform(0.30, 0.70) * cfg.domain_x_m)
        cy0 = float(rng.uniform(0.30, 0.70) * cfg.domain_y_m)
        bp_base, arch = _sample_single_body_params(
            rng, cfg, terrain_hw, existing_xy, archetype=arch, forced_xy=(cx0, cy0), forced_r_scale=0.72,
            rugged_prob=rugged_prob,
        )
        existing_xy.pop()
        r_max_base = float(bp_base["_geom"][2].max())
        rho_shared = float(bp_base["rho"])
        h2_mult = float(rng.uniform(0.88, 1.12))
        r2_mult = float(rng.uniform(0.88, 1.12))
        rho2_mult = float(rng.uniform(0.95, 1.05))

        pair_ok = None
        for _ in range(12):
            fault_ang = float(rng.uniform(0.0, 2.0 * math.pi))
            throw_z = float(rng.uniform(110.0, 290.0)) * (1.0 if rng.random() < 0.5 else -1.0)
            for h_mult in (1.95, 2.20, 2.50, 2.85, 3.20):
                heave = h_mult * max(bp_base["r_base"], r_max_base)
                hx = 0.5 * heave * math.cos(fault_ang)
                hy = 0.5 * heave * math.sin(fault_ang)
                x1, y1 = cx0 - hx, cy0 - hy
                x2, y2 = cx0 + hx, cy0 + hy
                if not (
                    0.09 * cfg.domain_x_m <= x1 <= 0.91 * cfg.domain_x_m
                    and 0.09 * cfg.domain_y_m <= y1 <= 0.91 * cfg.domain_y_m
                    and 0.09 * cfg.domain_x_m <= x2 <= 0.91 * cfg.domain_x_m
                    and 0.09 * cfg.domain_y_m <= y2 <= 0.91 * cfg.domain_y_m
                ):
                    break
                z1 = bp_base["z_top"]
                z2 = bp_base["z_top"] + throw_z
                zt2 = _local_z_terr(terrain_hw, cfg, x2, y2, footprint_r_m=r_max_base)
                if z2 < zt2 + 25.0:
                    shift_down = (zt2 + 35.0) - z2
                    z1 += shift_down
                    z2 += shift_down
                rg_shared = bp_base.get("rugged_geom")
                bp1 = _pack_body_params(
                    cfg, terrain_hw, x1, y1, z1, bp_base["height"],
                    bp_base["r_base"], bp_base["taper"], rho_shared,
                    bp_base["dip_scale"], bp_base["dip_ang"],
                    bp_base["ellip_amp"], bp_base["ellip_ang"],
                    bp_base["lobe3_amp"], bp_base["lobe3_ang"],
                    rugged_geom=rg_shared,
                )
                bp2 = _pack_body_params(
                    cfg, terrain_hw, x2, y2, z2,
                    bp_base["height"] * h2_mult,
                    bp_base["r_base"] * r2_mult,
                    bp_base["taper"], rho_shared * rho2_mult,
                    bp_base["dip_scale"], bp_base["dip_ang"],
                    bp_base["ellip_amp"], bp_base["ellip_ang"],
                    bp_base["lobe3_amp"], bp_base["lobe3_ang"],
                    rugged_geom=rg_shared,
                )
                if not _bodies_overlap_3d(bp1, bp2, margin_m=26.0):
                    pair_ok = (bp1, bp2)
                    break
            if pair_ok is not None:
                break
        if pair_ok is not None:
            bp1, bp2 = pair_ok
            existing_xy.extend([(bp1["cx"], bp1["cy"], bp1["r_base"]), (bp2["cx"], bp2["cy"], bp2["r_base"])])
            bodies.extend([bp1, bp2])
            archs.extend([arch, arch])
        else:
            existing_xy.append((bp_base["cx"], bp_base["cy"], bp_base["r_base"]))
            bodies.append(bp_base)
            archs.append(arch)
        if max_bodies >= 3 and rng.random() < 0.35:
            bp3, arch3 = _sample_single_body_params(
                rng, cfg, terrain_hw, existing_xy, min_sep_m=420.0, existing_bodies=bodies,
                rugged_prob=rugged_prob,
            )
            if bp3 is not None:
                bodies.append(bp3)
                archs.append(arch3)
        return bodies, archs, regime_id

    # 3. Vertical stack: shallow body strictly above a deeper non-overlapping body
    if regime_id == 3:
        cx1 = float(rng.uniform(0.22, 0.78) * cfg.domain_x_m)
        cy1 = float(rng.uniform(0.22, 0.78) * cfg.domain_y_m)
        z_t1 = _local_z_terr(terrain_hw, cfg, cx1, cy1, footprint_r_m=280.0)
        a_sh = str(rng.choice(["sediment_basin", "coal_light", "water_cavity", "mafic_intrusion", "ore_body"]))
        z_sh = z_t1 + float(rng.uniform(20.0, 120.0))
        h_sh = float(rng.uniform(140.0, 260.0))
        r_sh = float(rng.uniform(150.0, 310.0))
        rho_sh = (
            float(rng.uniform(-1.65, -0.35))
            if a_sh in ("sediment_basin", "coal_light", "water_cavity")
            else float(rng.uniform(0.45, 1.45))
        )
        taper_sh = np.sqrt(np.clip(1.0 - 0.45 * (2.0 * s_u - 1.0) ** 2, 0.45, 1.0))
        bp_sh = _pack_body_params(
            cfg, terrain_hw, cx1, cy1, z_sh, h_sh, r_sh, taper_sh, rho_sh,
            float(rng.uniform(0.0, 0.8)), float(rng.uniform(0.0, 2.0 * math.pi)),
            float(rng.uniform(0.0, 0.55)), float(rng.uniform(0.0, math.pi)),
            float(rng.uniform(0.0, 0.20)), float(rng.uniform(0.0, 2.0 * math.pi)),
            rng=rng, rugged_prob=rugged_prob, arch=a_sh,
        )
        bodies.append(bp_sh)
        archs.append(a_sh)
        existing_xy.append((bp_sh["cx"], bp_sh["cy"], bp_sh["r_base"]))

        # Deeper body strictly below bp_sh's actual decoded bottom depth + vertical clearance
        z_sh_bot = float(bp_sh["_geom"][0][-1])
        off_r = float(rng.uniform(0.0, 260.0))
        off_a = float(rng.uniform(0.0, 2.0 * math.pi))
        cx2 = float(np.clip(cx1 + off_r * math.cos(off_a), 0.14 * cfg.domain_x_m, 0.86 * cfg.domain_x_m))
        cy2 = float(np.clip(cy1 + off_r * math.sin(off_a), 0.14 * cfg.domain_y_m, 0.86 * cfg.domain_y_m))
        z_dp = z_sh_bot + float(rng.uniform(55.0, 180.0))
        h_dp = float(rng.uniform(260.0, 520.0))
        r_dp = float(rng.uniform(230.0, 460.0))
        if rng.random() < 0.65:
            if rho_sh < 0.0:
                a_dp = "mafic_intrusion" if rng.random() < 0.6 else "ore_body"
                rho_dp = float(rng.uniform(0.45, 1.35))
            else:
                a_dp = "salt_dome" if rng.random() < 0.5 else "coal_light"
                rho_dp = float(rng.uniform(-1.35, -0.42))
        else:
            a_dp = "mafic_intrusion" if rho_sh > 0.0 else "coal_light"
            rho_dp = float(rng.uniform(0.40, 1.15)) if rho_sh > 0.0 else float(rng.uniform(-1.25, -0.40))
        taper_dp = np.linspace(0.85, 1.12, s_n, dtype=np.float32)
        if z_dp < cfg.z_floor_m - cfg.min_slice_dz_m * (s_n - 1) - 60.0:
            bp_dp = _pack_body_params(
                cfg, terrain_hw, cx2, cy2, z_dp, h_dp, r_dp, taper_dp, rho_dp,
                float(rng.uniform(0.1, 1.3)), float(rng.uniform(0.0, 2.0 * math.pi)),
                float(rng.uniform(0.0, 0.55)), float(rng.uniform(0.0, math.pi)),
                float(rng.uniform(0.0, 0.22)), float(rng.uniform(0.0, 2.0 * math.pi)),
                rng=rng, rugged_prob=rugged_prob, arch=a_dp,
            )
            if not _overlaps_any(bp_dp, bodies, margin_m=26.0):
                existing_xy.append((bp_dp["cx"], bp_dp["cy"], bp_dp["r_base"]))
                bodies.append(bp_dp)
                archs.append(a_dp)
        if max_bodies >= 3 and rng.random() < 0.35:
            bp3, arch3 = _sample_single_body_params(
                rng, cfg, terrain_hw, existing_xy, min_sep_m=460.0, existing_bodies=bodies,
                rugged_prob=rugged_prob,
            )
            if bp3 is not None:
                bodies.append(bp3)
                archs.append(arch3)
        return bodies, archs, regime_id

    # 4. Zoned same-sign complex: compact high-contrast core cleanly adjacent to or directly
    #    underlying a broader lower-contrast alteration/basin lobe (STRICTLY non-overlapping!)
    if regime_id == 4:
        cx = float(rng.uniform(0.26, 0.74) * cfg.domain_x_m)
        cy = float(rng.uniform(0.26, 0.74) * cfg.domain_y_m)
        z_t = _local_z_terr(terrain_hw, cfg, cx, cy, footprint_r_m=380.0)
        if rng.random() < 0.55:
            arch_h, arch_c = "mafic_intrusion", "ore_body"
            rho_host = float(rng.uniform(0.28, 0.58))
            rho_core = float(rng.uniform(0.95, 1.65))
        else:
            arch_h = "sediment_basin"
            arch_c = "air_cavity" if rng.random() < 0.5 else "water_cavity"
            rho_host = float(rng.uniform(-0.55, -0.22))
            rho_core = float(rng.uniform(-2.55, -1.60))

        vertical_zone = bool(rng.random() < 0.50)
        if vertical_zone:
            # Compact high-contrast ore/cavity zone cleanly below or above broader host lobe
            r_host = float(rng.uniform(280.0, 480.0))
            h_host = float(rng.uniform(220.0, 360.0))
            z_host = z_t + float(rng.uniform(25.0, 120.0))
            taper_h = np.sqrt(np.clip(1.0 - 0.35 * (2.0 * s_u - 1.0) ** 2, 0.55, 1.0))
            bp_host = _pack_body_params(
                cfg, terrain_hw, cx, cy, z_host, h_host, r_host, taper_h, rho_host,
                float(rng.uniform(0.0, 0.8)), float(rng.uniform(0.0, 2.0 * math.pi)),
                float(rng.uniform(0.0, 0.40)), float(rng.uniform(0.0, math.pi)),
                float(rng.uniform(0.0, 0.20)), float(rng.uniform(0.0, 2.0 * math.pi)),
                rng=rng, rugged_prob=rugged_prob, arch=arch_h,
            )
            bodies.append(bp_host)
            archs.append(arch_h)
            existing_xy.append((bp_host["cx"], bp_host["cy"], bp_host["r_base"]))

            z_core = float(bp_host["_geom"][0][-1]) + float(rng.uniform(45.0, 120.0))
            r_core = float(rng.uniform(130.0, 230.0))
            h_core = float(rng.uniform(180.0, 340.0))
            off_r = float(rng.uniform(0.0, 140.0))
            off_a = float(rng.uniform(0.0, 2.0 * math.pi))
            taper_c = np.sqrt(np.clip(1.0 - 0.55 * (2.0 * s_u - 1.0) ** 2, 0.38, 1.0))
            if z_core < cfg.z_floor_m - cfg.min_slice_dz_m * (s_n - 1) - 60.0:
                bp_core = _pack_body_params(
                    cfg, terrain_hw,
                    float(np.clip(cx + off_r * math.cos(off_a), 0.14 * cfg.domain_x_m, 0.86 * cfg.domain_x_m)),
                    float(np.clip(cy + off_r * math.sin(off_a), 0.14 * cfg.domain_y_m, 0.86 * cfg.domain_y_m)),
                    z_core, h_core, r_core, taper_c, rho_core,
                    float(rng.uniform(0.0, 0.5)), float(rng.uniform(0.0, 2.0 * math.pi)),
                    float(rng.uniform(0.0, 0.35)), float(rng.uniform(0.0, math.pi)),
                    rng=rng, rugged_prob=rugged_prob, arch=arch_c,
                )
                if not _overlaps_any(bp_core, bodies, margin_m=26.0):
                    bodies.append(bp_core)
                    archs.append(arch_c)
                    existing_xy.append((bp_core["cx"], bp_core["cy"], bp_core["r_base"]))
        else:
            # Lateral zoned pair: compact high-contrast core abutting broader same-sign host lobe
            r_host = float(rng.uniform(280.0, 460.0))
            h_host = float(rng.uniform(320.0, 580.0))
            z_host = z_t + float(rng.uniform(40.0, 200.0))
            taper_h = np.sqrt(np.clip(1.0 - 0.35 * (2.0 * s_u - 1.0) ** 2, 0.55, 1.0))
            bp_host = _pack_body_params(
                cfg, terrain_hw, cx, cy, z_host, h_host, r_host, taper_h, rho_host,
                float(rng.uniform(0.0, 0.8)), float(rng.uniform(0.0, 2.0 * math.pi)),
                float(rng.uniform(0.0, 0.40)), float(rng.uniform(0.0, math.pi)),
                float(rng.uniform(0.0, 0.22)), float(rng.uniform(0.0, 2.0 * math.pi)),
                rng=rng, rugged_prob=rugged_prob, arch=arch_h,
            )
            bodies.append(bp_host)
            archs.append(arch_h)
            existing_xy.append((bp_host["cx"], bp_host["cy"], bp_host["r_base"]))

            r_h_max = float(bp_host["_geom"][2].max())
            r_core = float(rng.uniform(130.0, 230.0))
            h_core = float(rng.uniform(180.0, 340.0))
            taper_c = np.sqrt(np.clip(1.0 - 0.55 * (2.0 * s_u - 1.0) ** 2, 0.38, 1.0))
            for _ in range(10):
                ang_c = float(rng.uniform(0.0, 2.0 * math.pi))
                found_c = False
                for mult in (1.05, 1.18, 1.35, 1.55):
                    sep_c = mult * (r_h_max + r_core)
                    ccx = bp_host["cx"] + sep_c * math.cos(ang_c)
                    ccy = bp_host["cy"] + sep_c * math.sin(ang_c)
                    if not (0.10 * cfg.domain_x_m <= ccx <= 0.90 * cfg.domain_x_m and 0.10 * cfg.domain_y_m <= ccy <= 0.90 * cfg.domain_y_m):
                        break
                    bp_core = _pack_body_params(
                        cfg, terrain_hw, ccx, ccy,
                        bp_host["z_top"] + float(rng.uniform(-40.0, 80.0)),
                        h_core, r_core, taper_c, rho_core,
                        float(rng.uniform(0.0, 0.5)), float(rng.uniform(0.0, 2.0 * math.pi)),
                        float(rng.uniform(0.0, 0.35)), float(rng.uniform(0.0, math.pi)),
                        rng=rng, rugged_prob=rugged_prob, arch=arch_c,
                    )
                    if not _overlaps_any(bp_core, bodies, margin_m=26.0):
                        bodies.append(bp_core)
                        archs.append(arch_c)
                        existing_xy.append((bp_core["cx"], bp_core["cy"], bp_core["r_base"]))
                        found_c = True
                        break
                if found_c:
                    break

        if max_bodies >= 3 and rng.random() < 0.35:
            bp3, arch3 = _sample_single_body_params(
                rng, cfg, terrain_hw, existing_xy, min_sep_m=480.0, existing_bodies=bodies,
                rugged_prob=rugged_prob,
            )
            if bp3 is not None:
                bodies.append(bp3)
                archs.append(arch3)
        return bodies, archs, regime_id

    # 5. Salt dome complex: rooted mushrooming diapir + non-overlapping caprock + flanking rim-syncline
    if regime_id == 5:
        cx = float(rng.uniform(0.24, 0.76) * cfg.domain_x_m)
        cy = float(rng.uniform(0.24, 0.76) * cfg.domain_y_m)
        z_t = _local_z_terr(terrain_hw, cfg, cx, cy, footprint_r_m=380.0)
        z_salt = z_t + float(rng.uniform(180.0, 340.0))
        h_salt = float(rng.uniform(640.0, 1060.0))
        r_salt = float(rng.uniform(220.0, 400.0))
        rho_salt = float(rng.uniform(-0.56, -0.35))
        taper_salt = np.array([0.68, 1.18, 1.10, 0.74, 0.86, 1.18][:s_n], dtype=np.float32)
        bp_salt = _pack_body_params(
            cfg, terrain_hw, cx, cy, z_salt, h_salt, r_salt, taper_salt, rho_salt,
            float(rng.uniform(0.0, 0.9)), float(rng.uniform(0.0, 2.0 * math.pi)),
            float(rng.uniform(0.0, 0.35)), float(rng.uniform(0.0, math.pi)),
            float(rng.uniform(0.0, 0.22)), float(rng.uniform(0.0, 2.0 * math.pi)),
            rng=rng, rugged_prob=rugged_prob, arch="salt_dome",
        )
        existing_xy.append((bp_salt["cx"], bp_salt["cy"], bp_salt["r_base"]))
        bodies.append(bp_salt)
        archs.append("salt_dome")

        # Dense anhydrite caprock strictly ABOVE the salt crest (zero vertical overlap!)
        z_salt_top = float(bp_salt["_geom"][0][0])
        z_cap_min = _local_z_terr(terrain_hw, cfg, cx, cy, footprint_r_m=0.9 * r_salt) + 10.0
        avail_cap = z_salt_top - z_cap_min - 32.0
        if rng.random() < 0.60 and avail_cap >= 115.0:
            h_cap = float(rng.uniform(105.0, min(175.0, avail_cap)))
            z_cap = z_salt_top - h_cap - float(rng.uniform(28.0, min(55.0, max(30.0, z_salt_top - z_cap_min - h_cap))))
            r_cap = float(rng.uniform(0.65, 0.90)) * r_salt
            rho_cap = float(rng.uniform(0.24, 0.55))
            taper_cap = np.array([0.85, 1.05, 1.08, 1.02, 0.95, 0.82][:s_n], dtype=np.float32)
            bp_cap = _pack_body_params(
                cfg, terrain_hw, cx, cy, z_cap, h_cap, r_cap, taper_cap, rho_cap,
                0.0, 0.0, float(rng.uniform(0.0, 0.25)), float(rng.uniform(0.0, math.pi)),
                rng=rng, rugged_prob=0.5 * rugged_prob, arch="caprock",
            )
            if not _overlaps_any(bp_cap, bodies, margin_m=24.0):
                bodies.append(bp_cap)
                archs.append("caprock")

        # Flanking rim-syncline basin (strictly non-overlapping against salt overhang & caprock)
        if len(bodies) < max_bodies and (len(bodies) == 1 or rng.random() < 0.55):
            r_salt_max = float(bp_salt["_geom"][2].max())
            for _ in range(10):
                rim_ang = float(rng.uniform(0.0, 2.0 * math.pi))
                found_rim = False
                for mult in (1.15, 1.32, 1.50, 1.72):
                    sep_rim = mult * (r_salt_max + 280.0)
                    cx_r = cx + sep_rim * math.cos(rim_ang)
                    cy_r = cy + sep_rim * math.sin(rim_ang)
                    if not (0.10 * cfg.domain_x_m <= cx_r <= 0.90 * cfg.domain_x_m and 0.10 * cfg.domain_y_m <= cy_r <= 0.90 * cfg.domain_y_m):
                        break
                    bp_rim, arch_rim = _sample_single_body_params(
                        rng, cfg, terrain_hw, existing_xy, archetype="sediment_basin",
                        forced_xy=(cx_r, cy_r), forced_r_scale=0.76,
                        existing_bodies=bodies, overlap_margin_m=26.0, rugged_prob=rugged_prob,
                    )
                    if bp_rim is not None:
                        bodies.append(bp_rim)
                        archs.append(arch_rim)
                        found_rim = True
                        break
                if found_rim:
                    break
        return bodies, archs, regime_id

    # 6. Tight multi-body cluster: 2..max_bodies closely spaced, strictly non-overlapping targets
    if regime_id == 6:
        n_cl = int(rng.integers(min(max_bodies, max(2, min_bodies)), max_bodies + 1))
        if max_bodies >= 3:
            n_cl = int(rng.integers(3, max_bodies + 1))
        cl_cx = float(rng.uniform(0.30, 0.70) * cfg.domain_x_m)
        cl_cy = float(rng.uniform(0.30, 0.70) * cfg.domain_y_m)
        for m in range(n_cl):
            ang = (2.0 * math.pi * m / max(1, n_cl)) + float(rng.uniform(-0.35, 0.35))
            for rad in (360.0, 480.0, 620.0, 760.0, 900.0):
                bx = cl_cx + rad * math.cos(ang)
                by = cl_cy + rad * math.sin(ang)
                if not (0.10 * cfg.domain_x_m <= bx <= 0.90 * cfg.domain_x_m and 0.10 * cfg.domain_y_m <= by <= 0.90 * cfg.domain_y_m):
                    continue
                bp, arch = _sample_single_body_params(
                    rng, cfg, terrain_hw, existing_xy, forced_xy=(bx, by), forced_r_scale=0.72,
                    existing_bodies=bodies, overlap_margin_m=26.0, rugged_prob=rugged_prob,
                )
                if bp is not None:
                    bodies.append(bp)
                    archs.append(arch)
                    break
        if not bodies:
            bp0, arch0 = _sample_single_body_params(rng, cfg, terrain_hw, existing_xy, rugged_prob=rugged_prob)
            if bp0 is not None:
                bodies.append(bp0)
                archs.append(arch0)
        return bodies, archs, regime_id

    # 7. Broad asymmetric multi-lobed basin or deep batholith/pluton (+ optional non-overlapping satellite)
    has_topo_basin = terrain_info is not None and terrain_info.get("basin_xy") is not None
    is_basin = bool(rng.random() < (0.78 if has_topo_basin else 0.55))
    if is_basin and has_topo_basin and rng.random() < 0.80:
        bx_h, by_h = terrain_info["basin_xy"]
        jitter = 0.06 * min(cfg.domain_x_m, cfg.domain_y_m)
        cx = float(np.clip(bx_h + rng.uniform(-jitter, jitter), 0.18 * cfg.domain_x_m, 0.82 * cfg.domain_x_m))
        cy = float(np.clip(by_h + rng.uniform(-jitter, jitter), 0.18 * cfg.domain_y_m, 0.82 * cfg.domain_y_m))
    elif (not is_basin) and terrain_info is not None and terrain_info.get("mountain_xy") is not None and rng.random() < 0.55:
        mx_h, my_h = terrain_info["mountain_xy"]
        jitter = 0.08 * min(cfg.domain_x_m, cfg.domain_y_m)
        cx = float(np.clip(mx_h + rng.uniform(-jitter, jitter), 0.20 * cfg.domain_x_m, 0.80 * cfg.domain_x_m))
        cy = float(np.clip(my_h + rng.uniform(-jitter, jitter), 0.20 * cfg.domain_y_m, 0.80 * cfg.domain_y_m))
    else:
        cx = float(rng.uniform(0.25, 0.75) * cfg.domain_x_m)
        cy = float(rng.uniform(0.25, 0.75) * cfg.domain_y_m)
    z_t = _local_z_terr(terrain_hw, cfg, cx, cy, footprint_r_m=420.0)
    if is_basin:
        arch_b = "sediment_basin"
        rho_b = float(rng.uniform(-0.68, -0.20))
        b_rad_hint = float(terrain_info.get("basin_radius_m", 0.0)) if has_topo_basin else 0.0
        if b_rad_hint > 180.0:
            r_b = float(np.clip(b_rad_hint * rng.uniform(0.60, 0.92), 340.0, 720.0))
        else:
            r_b = float(rng.uniform(460.0, 740.0))
        z_b = z_t + float(rng.uniform(12.0, 70.0))
        h_b = float(rng.uniform(260.0, 600.0))
        taper_b = np.linspace(1.18, 0.40, s_n, dtype=np.float32)
    else:
        arch_b = "mafic_intrusion"
        rho_b = float(rng.uniform(0.26, 0.72))
        r_b = float(rng.uniform(440.0, 700.0))
        z_b = z_t + float(rng.uniform(120.0, 420.0))
        h_b = float(rng.uniform(480.0, 920.0))
        taper_b = np.linspace(0.76, 1.18, s_n, dtype=np.float32)

    bp_big = _pack_body_params(
        cfg, terrain_hw, cx, cy, z_b, h_b, r_b, taper_b, rho_b,
        float(rng.uniform(0.2, 1.4)), float(rng.uniform(0.0, 2.0 * math.pi)),
        float(rng.uniform(0.25, 0.75)), float(rng.uniform(0.0, math.pi)),
        float(rng.uniform(0.12, 0.38)) if cfg.n_harmonics >= 3 else 0.0,
        float(rng.uniform(0.0, 2.0 * math.pi)),
        float(rng.uniform(-0.4, 0.4)),
        rng=rng, rugged_prob=rugged_prob, arch=arch_b,
    )
    existing_xy.append((bp_big["cx"], bp_big["cy"], bp_big["r_base"]))
    bodies.append(bp_big)
    archs.append(arch_b)
    if max_bodies >= 2 and rng.random() < 0.65:
        sat_arch = str(rng.choice(["ore_body", "dike_sill", "air_cavity", "water_cavity", "coal_light"]))
        bp_sat, arch_sat = _sample_single_body_params(
            rng, cfg, terrain_hw, existing_xy, archetype=sat_arch, min_sep_m=480.0, forced_r_scale=0.82,
            existing_bodies=bodies, overlap_margin_m=26.0, rugged_prob=rugged_prob,
        )
        if bp_sat is not None:
            bodies.append(bp_sat)
            archs.append(arch_sat)
    return bodies, archs, 7


def _sample_scene_prior(
    rng: np.random.Generator,
    rhos: list[float],
    archetypes: list[str],
    prior_dropout: float = 0.35,
) -> np.ndarray:
    """Build v14-compatible 7-float geological prior vector for a polyhedral scene."""
    out = np.zeros((PRIOR_DIM,), dtype=np.float32)
    if not rhos or prior_dropout >= 1.0 or float(rng.random()) < prior_dropout:
        return out
    r_min, r_max = min(rhos), max(rhos)
    styles = {_ARCH_STYLE.get(a, "compact") for a in archetypes}
    single_style = next(iter(styles)) if len(styles) == 1 else None

    u = float(rng.random())
    if u < 0.25 and single_style is not None:
        out[_STYLE_TO_IDX[single_style]] = 1.0
        return out
    if u < 0.80:
        pad_lo = float(rng.uniform(0.05, 0.28))
        pad_hi = float(rng.uniform(0.05, 0.28))
        lo = max(-2.67, r_min - pad_lo)
        hi = min(1.85, r_max + pad_hi)
        if r_max < 0.0:
            hi = min(hi, -0.05)
        elif r_min > 0.0:
            lo = max(lo, 0.05)
        out[0] = 1.0
        out[1] = max(-1.0, min(1.0, lo / PRIOR_RHO_SCALE))
        out[2] = max(-1.0, min(1.0, hi / PRIOR_RHO_SCALE))
        if single_style is not None and float(rng.random()) < 0.65:
            out[_STYLE_TO_IDX[single_style]] = 1.0
        return out
    if r_max < 0.0:
        out[0], out[1], out[2] = 1.0, -1.0, -0.05 / PRIOR_RHO_SCALE
    elif r_min > 0.0:
        out[0], out[1], out[2] = 1.0, 0.05 / PRIOR_RHO_SCALE, 1.85 / PRIOR_RHO_SCALE
    elif single_style is not None:
        out[_STYLE_TO_IDX[single_style]] = 1.0
    return out


class PolyhedralSceneDataset(Dataset):
    """Infinite on-the-fly CPU geometry sampler for ``p1`` polyhedral scenes.

    Forward Pohanka gravity synthesis is deferred to ``synthesize_p1_batch`` on the training
    device (MPS/CUDA/CPU) so DataLoader workers stay fast and memory-light.
    """

    def __init__(
        self,
        n_samples: int = 2000,
        cfg: AmoebaConfig | None = None,
        grid_n: int = 24,
        min_bodies: int = 1,
        max_bodies: int = 4,
        max_slots: int = 5,
        hard_prob: float = 0.55,
        rugged_prob: float = 0.0,
        clutter_prob: float = 0.75,
        clutter_rel_range: tuple[float, float] = (0.015, 0.060),
        noise_rel_range: tuple[float, float] = (0.005, 0.045),
        clean_prob: float = 0.15,
        prior_dropout: float = 0.35,
        seed: int | None = None,
    ):
        self.n_samples = int(n_samples)
        self.cfg = cfg if cfg is not None else AmoebaConfig()
        self.grid_n = int(grid_n)
        self.min_bodies = max(1, int(min_bodies))
        self.max_bodies = min(int(max_slots), max(self.min_bodies, int(max_bodies)))
        self.max_slots = int(max_slots)
        self.hard_prob = float(np.clip(hard_prob, 0.0, 1.0))
        self.rugged_prob = float(np.clip(rugged_prob, 0.0, 1.0))
        self.clutter_prob = float(np.clip(clutter_prob, 0.0, 1.0))
        self.clutter_rel_range = (float(clutter_rel_range[0]), float(clutter_rel_range[1]))
        self.noise_rel_range = (float(noise_rel_range[0]), float(noise_rel_range[1]))
        self.clean_prob = float(np.clip(clean_prob, 0.0, 1.0))
        self.prior_dropout = float(prior_dropout)
        self.base_seed = seed

    def __len__(self) -> int:
        return self.n_samples

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.base_seed is not None:
            rng = np.random.default_rng(self.base_seed + idx * 9973)
        else:
            rng = np.random.default_rng()

        cfg = self.cfg
        k_max = self.max_slots
        s_n = cfg.n_slices
        n_c = cfg.n_radial_coeffs

        terrain_info = generate_realistic_terrain(
            rng, self.grid_n, cfg.domain_x_m, cfg.domain_y_m, cfg.z_floor_m,
        )
        terrain = terrain_info["terrain"]
        terrain_type_id = int(terrain_info["terrain_type_id"])

        center_xy_raw = np.zeros((k_max, 2), dtype=np.float32)
        slice_drift_xy = np.zeros((k_max, s_n, 2), dtype=np.float32)
        z_top_raw = np.zeros((k_max,), dtype=np.float32)
        dz_raw = np.zeros((k_max, s_n - 1), dtype=np.float32)
        radial_coeffs = np.zeros((k_max, s_n, n_c), dtype=np.float32)
        rho_raw = np.zeros((k_max,), dtype=np.float32)
        gt_mask = np.zeros((k_max,), dtype=np.float32)

        if float(rng.random()) < self.hard_prob:
            regime_id = int(rng.choice(_HARD_REGIME_IDS, p=_HARD_REGIME_WEIGHTS))
            bodies_list, archs, scene_type_id = _sample_hard_scene(
                rng, cfg, terrain, regime_id, self.min_bodies, self.max_bodies,
                terrain_info=terrain_info, rugged_prob=self.rugged_prob,
            )
        else:
            scene_type_id = 0
            n_bodies = int(rng.integers(self.min_bodies, self.max_bodies + 1))
            existing_xy: list[tuple[float, float, float]] = []
            bodies_list = []
            archs = []
            for _ in range(n_bodies):
                bp, arch = _sample_single_body_params(
                    rng, cfg, terrain, existing_xy, terrain_info=terrain_info,
                    existing_bodies=bodies_list, overlap_margin_m=26.0,
                    rugged_prob=self.rugged_prob,
                )
                if bp is not None:
                    bodies_list.append(bp)
                    archs.append(arch)

        # Final belt-and-suspenders non-overlapping invariant across all regimes
        clean_bodies: list[dict] = []
        clean_archs: list[str] = []
        for bp, arch in zip(bodies_list[:k_max], archs[:k_max]):
            if bp is not None and not _overlaps_any(bp, clean_bodies, margin_m=22.0):
                clean_bodies.append(bp)
                clean_archs.append(arch)
        bodies_list = clean_bodies
        archs = clean_archs
        rhos: list[float] = []
        for m, bp in enumerate(bodies_list):
            center_xy_raw[m] = bp["center_xy_raw"]
            slice_drift_xy[m] = bp["slice_drift_xy"]
            z_top_raw[m] = bp["z_top_raw"]
            dz_raw[m] = bp["dz_raw"]
            radial_coeffs[m] = bp["radial_coeffs"]
            rho_raw[m] = bp["rho_raw"]
            gt_mask[m] = 1.0
            rhos.append(float(bp["rho"]))

        prior_vec = _sample_scene_prior(rng, rhos, archs, prior_dropout=self.prior_dropout)
        is_clean = float(rng.random()) < self.clean_prob
        noise_rel = 0.0 if is_clean else float(rng.uniform(*self.noise_rel_range))
        clutter_rel = (
            0.0
            if (is_clean or float(rng.random()) >= self.clutter_prob)
            else float(rng.uniform(*self.clutter_rel_range))
        )
        clearance_m = float(rng.uniform(0.35, 1.50))
        noise_unit = rng.standard_normal((1, self.grid_n, self.grid_n)).astype(np.float32)
        if clutter_rel > 0.0:
            clutter_unit = _generate_clutter_unit_np(rng, self.grid_n)[None, :, :]
        else:
            clutter_unit = np.zeros((1, self.grid_n, self.grid_n), dtype=np.float32)

        return {
            "terrain": torch.from_numpy(terrain).unsqueeze(0),  # (1, H, W)
            "center_xy_raw": torch.from_numpy(center_xy_raw),
            "slice_drift_xy": torch.from_numpy(slice_drift_xy),
            "z_top_raw": torch.from_numpy(z_top_raw),
            "dz_raw": torch.from_numpy(dz_raw),
            "radial_coeffs": torch.from_numpy(radial_coeffs),
            "rho_raw": torch.from_numpy(rho_raw),
            "gt_mask": torch.from_numpy(gt_mask),
            "prior_vec": torch.from_numpy(prior_vec),
            "noise_rel": torch.tensor(noise_rel, dtype=torch.float32),
            "clutter_rel": torch.tensor(clutter_rel, dtype=torch.float32),
            "clearance_m": torch.tensor(clearance_m, dtype=torch.float32),
            "noise_unit": torch.from_numpy(noise_unit),
            "clutter_unit": torch.from_numpy(clutter_unit),
            "scene_type_id": torch.tensor(scene_type_id, dtype=torch.long),
            "terrain_type_id": torch.tensor(terrain_type_id, dtype=torch.long),
        }


@torch.no_grad()
def synthesize_p1_batch(
    batch: dict[str, torch.Tensor],
    cfg: AmoebaConfig,
    device: torch.device,
    station_chunk: int = 192,
) -> dict[str, torch.Tensor]:
    """Decode ground-truth polyhedra and synthesize exact analytical Pohanka ``gz`` on ``device``."""
    terrain = batch["terrain"].to(device)  # (B, 1, H, W)
    b, _, h_n, w_n = terrain.shape
    dt = terrain.dtype

    xs = torch.linspace(0.0, cfg.domain_x_m, h_n, device=device, dtype=dt)
    ys = torch.linspace(0.0, cfg.domain_y_m, w_n, device=device, dtype=dt)
    xx, yy = torch.meshgrid(xs, ys, indexing="ij")  # (H, W)
    clr = batch["clearance_m"].to(device=device, dtype=dt).view(b, 1, 1)
    zz = terrain[:, 0] - clr  # stations draped slightly above ground
    stations = torch.stack([
        xx.unsqueeze(0).expand(b, -1, -1),
        yy.unsqueeze(0).expand(b, -1, -1),
        zz,
    ], dim=-1).reshape(b, h_n * w_n, 3)  # (B, N, 3)

    gt_mask = batch["gt_mask"].to(device)
    gt_state = AmoebaState(
        center_xy_raw=batch["center_xy_raw"].to(device),
        slice_drift_xy=batch["slice_drift_xy"].to(device),
        z_top_raw=batch["z_top_raw"].to(device),
        dz_raw=batch["dz_raw"].to(device),
        radial_coeffs=batch["radial_coeffs"].to(device),
        rho_raw=batch["rho_raw"].to(device),
        # Exact 1 / 0 existence gate for GT forward synthesis
        exist_logit=torch.where(gt_mask > 0.5, torch.full_like(gt_mask, 20.0), torch.full_like(gt_mask, -20.0)),
    )

    faces = build_stacked_prism_faces(cfg.n_slices, cfg.n_angles).to(device)
    angles, basis = _fourier_basis(cfg.n_angles, cfg.n_harmonics, dtype=dt)
    basis = basis.to(device)
    cos_a = torch.cos(angles).to(device)
    sin_a = torch.sin(angles).to(device)

    gt_dec = decode_amoeba_batch(gt_state, cfg, basis, cos_a, sin_a, faces, terrain_depth_b1hw=terrain)
    # Override exist_prob cleanly with exact binary gt_mask
    gt_dec["exist_prob"] = gt_mask
    clean_flat, _ = amoeba_batch_forward_gz(gt_dec, faces, stations, station_chunk=station_chunk, use_exist_gate=True)
    clean_gz = clean_flat.reshape(b, 1, h_n, w_n)

    # Add realistic white station noise + smooth correlated 2D geological background clutter
    rms = torch.sqrt(clean_gz.pow(2).mean(dim=(1, 2, 3), keepdim=True) + 1e-12).clamp_min(0.05)
    noise_rel = batch["noise_rel"].to(device=device, dtype=dt).view(b, 1, 1, 1)
    noise_unit = batch["noise_unit"].to(device=device, dtype=dt)
    obs_gz = clean_gz + noise_unit * (noise_rel * rms)
    if "clutter_rel" in batch and "clutter_unit" in batch:
        clutter_rel = batch["clutter_rel"].to(device=device, dtype=dt).view(b, 1, 1, 1)
        clutter_unit = batch["clutter_unit"].to(device=device, dtype=dt)
        obs_gz = obs_gz + clutter_unit * (clutter_rel * rms)

    out = {
        "obs_gz": obs_gz,             # (B, 1, H, W)
        "clean_gz": clean_gz,         # (B, 1, H, W)
        "terrain": terrain,           # (B, 1, H, W)
        "stations": stations,         # (B, N, 3)
        "prior_vec": batch["prior_vec"].to(device),  # (B, 7)
        "gt_mask": gt_mask,           # (B, K_max)
        "gt_state": gt_state,
        "gt_dec": gt_dec,
    }
    if "scene_type_id" in batch:
        out["scene_type_id"] = batch["scene_type_id"].to(device)
    if "terrain_type_id" in batch:
        out["terrain_type_id"] = batch["terrain_type_id"].to(device)
    return out
