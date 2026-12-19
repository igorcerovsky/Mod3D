"""On-the-fly Mod3D polyhedral scene generator for Phase-1 (`p1`) Neural Amoeba training.

Generates watertight stacked-section geological polyhedra (cavities, voids, coal lenses,
sediment basins, rooted salt domes, dipping mafic intrusions, high-grade ore bodies)
below undulating terrain and synthesizes exact analytical Pohanka surface ``gz`` on MPS/CPU.
"""

from __future__ import annotations

import math
import os
import sys

import numpy as np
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
    "ore_body",
)

ARCHETYPE_WEIGHTS = np.array([0.14, 0.12, 0.10, 0.14, 0.14, 0.20, 0.16], dtype=np.float64)
ARCHETYPE_WEIGHTS /= ARCHETYPE_WEIGHTS.sum()

_ARCH_STYLE = {
    "air_cavity": "compact",
    "water_cavity": "compact",
    "coal_light": "compact",
    "sediment_basin": "surficial",
    "salt_dome": "rooted",
    "mafic_intrusion": "compact",
    "ore_body": "compact",
}


def _logit(p: float) -> float:
    p_c = max(1e-4, min(1.0 - 1e-4, float(p)))
    return math.log(p_c / (1.0 - p_c))


def _generate_terrain_np(rng: np.random.Generator, grid_n: int, domain_m: float) -> np.ndarray:
    """Smooth random terrain depth [m] below z=0 (0..180 m, matching v14 relief scale)."""
    if rng.random() < 0.20:
        return np.zeros((grid_n, grid_n), dtype=np.float32)
    xs = np.linspace(0.0, 1.0, grid_n, dtype=np.float32)
    yy, xx = np.meshgrid(xs, xs, indexing="xy")  # H=x, W=y
    h = np.zeros_like(xx)
    for freq in (1.0, 2.0, 3.0):
        amp = float(rng.uniform(0.3, 1.0)) / (freq ** 1.3)
        kx = float(rng.uniform(-freq, freq)) * 2.0 * math.pi
        ky = float(rng.uniform(-freq, freq)) * 2.0 * math.pi
        ph = float(rng.uniform(0.0, 2.0 * math.pi))
        h += amp * np.sin(kx * xx + ky * yy + ph)
    h -= h.min()
    span = float(h.max())
    if span > 1e-6:
        max_relief = float(rng.uniform(35.0, 175.0))
        h = (h / span) * max_relief
    return h.astype(np.float32)


def _sample_single_body_params(
    rng: np.random.Generator,
    cfg: AmoebaConfig,
    terrain_hw: np.ndarray,
    existing_xy: list[tuple[float, float, float]],
    archetype: str | None = None,
) -> tuple[dict, str]:
    """Sample unconstrained ``AmoebaState`` parameters for one realistic geological polyhedron."""
    arch = archetype if archetype is not None else str(rng.choice(ARCHETYPES, p=ARCHETYPE_WEIGHTS))
    s_n = cfg.n_slices
    n_coeff = cfg.n_radial_coeffs
    margin_x = 0.14 * cfg.domain_x_m
    margin_y = 0.14 * cfg.domain_y_m

    # Sample horizontal center avoiding heavy overlap with existing bodies
    cx, cy = cfg.domain_x_m * 0.5, cfg.domain_y_m * 0.5
    for _ in range(25):
        cand_x = float(rng.uniform(margin_x, cfg.domain_x_m - margin_x))
        cand_y = float(rng.uniform(margin_y, cfg.domain_y_m - margin_y))
        ok = True
        for ox, oy, o_r in existing_xy:
            if math.hypot(cand_x - ox, cand_y - oy) < max(520.0, 1.55 * o_r):
                ok = False
                break
        cx, cy = cand_x, cand_y
        if ok:
            break

    # Local terrain depth at body center
    gn = terrain_hw.shape[0]
    ix = int(np.clip(round((cx / cfg.domain_x_m) * (gn - 1)), 0, gn - 1))
    iy = int(np.clip(round((cy / cfg.domain_y_m) * (gn - 1)), 0, gn - 1))
    z_terr = float(terrain_hw[ix, iy]) + cfg.min_clearance_m

    # Archetype-specific depth, thickness, radius, taper, drift, and density
    s_u = np.linspace(0.0, 1.0, s_n, dtype=np.float32)
    drift_xy = np.zeros((s_n, 2), dtype=np.float32)

    if arch == "air_cavity":
        rho = float(rng.uniform(-2.67, -2.25))
        r_base = float(rng.uniform(110.0, 260.0))
        z_top = z_terr + float(rng.uniform(55.0, 260.0))
        height = float(rng.uniform(140.0, 360.0))
        taper = np.sqrt(np.clip(1.0 - 0.55 * (2.0 * s_u - 1.0) ** 2, 0.35, 1.0))
        dip_scale = float(rng.uniform(0.0, 0.8))
    elif arch == "water_cavity":
        rho = float(rng.uniform(-1.82, -1.52))
        r_base = float(rng.uniform(130.0, 300.0))
        z_top = z_terr + float(rng.uniform(60.0, 300.0))
        height = float(rng.uniform(160.0, 400.0))
        taper = np.sqrt(np.clip(1.0 - 0.50 * (2.0 * s_u - 1.0) ** 2, 0.40, 1.0))
        dip_scale = float(rng.uniform(0.0, 1.0))
    elif arch == "coal_light":
        rho = float(rng.uniform(-1.45, -0.90))
        r_base = float(rng.uniform(170.0, 380.0))
        z_top = z_terr + float(rng.uniform(80.0, 360.0))
        height = float(rng.uniform(160.0, 420.0))
        taper = 0.75 + 0.25 * np.sin(math.pi * s_u)
        dip_scale = float(rng.uniform(0.2, 1.4))
    elif arch == "sediment_basin":
        rho = float(rng.uniform(-0.75, -0.20))
        r_base = float(rng.uniform(260.0, 560.0))
        z_top = z_terr + float(rng.uniform(10.0, 75.0))
        height = float(rng.uniform(220.0, 520.0))
        # Wide at surface, tapering downward into a bowl
        taper = np.linspace(1.15, 0.45, s_n, dtype=np.float32)
        dip_scale = float(rng.uniform(0.0, 0.8))
    elif arch == "salt_dome":
        rho = float(rng.uniform(-0.55, -0.35))
        r_base = float(rng.uniform(210.0, 420.0))
        z_top = z_terr + float(rng.uniform(90.0, 300.0))
        height = float(rng.uniform(600.0, 1050.0))
        # Mushrooming diapir: rounded cap, broad upper bulb, tapered waist, flared deep root
        taper = np.array([0.72, 1.15, 1.08, 0.78, 0.85, 1.10][:s_n], dtype=np.float32)
        if len(taper) < s_n:
            taper = np.interp(s_u, np.linspace(0, 1, len(taper)), taper).astype(np.float32)
        dip_scale = float(rng.uniform(0.1, 1.0))
    elif arch == "mafic_intrusion":
        rho = float(rng.uniform(0.28, 0.78))
        r_base = float(rng.uniform(190.0, 440.0))
        z_top = z_terr + float(rng.uniform(80.0, 380.0))
        height = float(rng.uniform(260.0, 680.0))
        taper = np.linspace(0.80, 1.12, s_n, dtype=np.float32) * (0.85 + 0.2 * np.sin(math.pi * s_u))
        dip_scale = float(rng.uniform(0.3, 1.8))
    else:  # ore_body
        rho = float(rng.uniform(0.85, 1.70))
        r_base = float(rng.uniform(115.0, 280.0))
        z_top = z_terr + float(rng.uniform(60.0, 320.0))
        height = float(rng.uniform(160.0, 420.0))
        taper = np.sqrt(np.clip(1.0 - 0.55 * (2.0 * s_u - 1.0) ** 2, 0.35, 1.0))
        dip_scale = float(rng.uniform(0.2, 1.5))

    # Clamp height to fit inside floor
    max_h = max(cfg.min_slice_dz_m * (s_n - 1) + 20.0, cfg.z_floor_m - z_top - 20.0)
    height = min(height, max_h)

    # Smooth dipping centerline drift (in scale_m = 100 m units)
    dip_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    drift_1d = (s_u - 0.5) * dip_scale * 2.0
    drift_xy[:, 0] = drift_1d * math.cos(dip_ang)
    drift_xy[:, 1] = drift_1d * math.sin(dip_ang)

    # Convert physical parameters into exact unconstrained AmoebaState coordinates
    m_x = 0.04 * cfg.domain_x_m
    m_y = 0.04 * cfg.domain_y_m
    c_raw_x = _logit((cx - m_x) / (cfg.domain_x_m - 2.0 * m_x))
    c_raw_y = _logit((cy - m_y) / (cfg.domain_y_m - 2.0 * m_y))

    max_z_top = cfg.z_floor_m - cfg.min_slice_dz_m * (s_n - 1) - 10.0
    z0_frac = (z_top - z_terr) / max(10.0, max_z_top - z_terr)
    z_top_raw = _logit(np.clip(z0_frac, 0.01, 0.92))

    dz_each = height / max(1, s_n - 1)
    dz_frac = (dz_each - cfg.min_slice_dz_m) / max(1.0, cfg.max_slice_dz_m - cfg.min_slice_dz_m)
    dz_raw = np.full((s_n - 1,), _logit(np.clip(dz_frac, 0.02, 0.95)), dtype=np.float32)

    # Smooth Fourier radial coefficients: base radius + elliptical elongation + mild lobing
    radial_coeffs = np.zeros((s_n, n_coeff), dtype=np.float32)
    ellip_amp = float(rng.uniform(0.0, 0.55))
    ellip_ang = float(rng.uniform(0.0, math.pi))
    lobe3_amp = float(rng.uniform(0.0, 0.22)) if cfg.n_harmonics >= 3 else 0.0
    lobe3_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    for s in range(s_n):
        rs = float(np.clip(r_base * taper[s], cfg.min_radius_m + 15.0, cfg.max_radius_m - 50.0))
        r_frac = (rs - cfg.min_radius_m) / (cfg.max_radius_m - cfg.min_radius_m)
        radial_coeffs[s, 0] = _logit(np.clip(r_frac, 0.03, 0.90))
        if cfg.n_harmonics >= 2:
            radial_coeffs[s, 3] = ellip_amp * math.cos(2.0 * ellip_ang)
            radial_coeffs[s, 4] = ellip_amp * math.sin(2.0 * ellip_ang)
        if cfg.n_harmonics >= 3:
            radial_coeffs[s, 5] = lobe3_amp * math.cos(3.0 * lobe3_ang)
            radial_coeffs[s, 6] = lobe3_amp * math.sin(3.0 * lobe3_ang)

    rho_mid = 0.5 * (cfg.rho_min + cfg.rho_max)
    rho_half = 0.5 * (cfg.rho_max - cfg.rho_min)
    rho_raw = math.atanh(max(-0.995, min(0.995, (rho - rho_mid) / rho_half)))

    existing_xy.append((cx, cy, r_base))
    return {
        "center_xy_raw": np.array([c_raw_x, c_raw_y], dtype=np.float32),
        "slice_drift_xy": drift_xy,
        "z_top_raw": np.float32(z_top_raw),
        "dz_raw": dz_raw,
        "radial_coeffs": radial_coeffs,
        "rho_raw": np.float32(rho_raw),
        "rho": np.float32(rho),
    }, arch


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
        max_bodies: int = 3,
        max_slots: int = 4,
        noise_rel_range: tuple[float, float] = (0.008, 0.045),
        clean_prob: float = 0.25,
        prior_dropout: float = 0.35,
        seed: int | None = None,
    ):
        self.n_samples = int(n_samples)
        self.cfg = cfg if cfg is not None else AmoebaConfig()
        self.grid_n = int(grid_n)
        self.min_bodies = max(1, int(min_bodies))
        self.max_bodies = min(int(max_slots), max(self.min_bodies, int(max_bodies)))
        self.max_slots = int(max_slots)
        self.noise_rel_range = (float(noise_rel_range[0]), float(noise_rel_range[1]))
        self.clean_prob = float(clean_prob)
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

        terrain = _generate_terrain_np(rng, self.grid_n, cfg.domain_x_m)
        n_bodies = int(rng.integers(self.min_bodies, self.max_bodies + 1))

        center_xy_raw = np.zeros((k_max, 2), dtype=np.float32)
        slice_drift_xy = np.zeros((k_max, s_n, 2), dtype=np.float32)
        z_top_raw = np.zeros((k_max,), dtype=np.float32)
        dz_raw = np.zeros((k_max, s_n - 1), dtype=np.float32)
        radial_coeffs = np.zeros((k_max, s_n, n_c), dtype=np.float32)
        rho_raw = np.zeros((k_max,), dtype=np.float32)
        gt_mask = np.zeros((k_max,), dtype=np.float32)

        existing_xy: list[tuple[float, float, float]] = []
        rhos: list[float] = []
        archs: list[str] = []
        for m in range(n_bodies):
            bp, arch = _sample_single_body_params(rng, cfg, terrain, existing_xy)
            center_xy_raw[m] = bp["center_xy_raw"]
            slice_drift_xy[m] = bp["slice_drift_xy"]
            z_top_raw[m] = bp["z_top_raw"]
            dz_raw[m] = bp["dz_raw"]
            radial_coeffs[m] = bp["radial_coeffs"]
            rho_raw[m] = bp["rho_raw"]
            gt_mask[m] = 1.0
            rhos.append(float(bp["rho"]))
            archs.append(arch)

        prior_vec = _sample_scene_prior(rng, rhos, archs, prior_dropout=self.prior_dropout)
        noise_rel = 0.0 if float(rng.random()) < self.clean_prob else float(rng.uniform(*self.noise_rel_range))
        clearance_m = float(rng.uniform(0.35, 1.50))
        noise_unit = rng.standard_normal((1, self.grid_n, self.grid_n)).astype(np.float32)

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
            "clearance_m": torch.tensor(clearance_m, dtype=torch.float32),
            "noise_unit": torch.from_numpy(noise_unit),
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

    # Add realistic ground survey noise scaled by scene RMS
    rms = clean_gz.pow(2).mean(dim=(1, 2, 3), keepdim=True).sqrt().clamp_min(0.05)
    noise_rel = batch["noise_rel"].to(device=device, dtype=dt).view(b, 1, 1, 1)
    noise_unit = batch["noise_unit"].to(device=device, dtype=dt)
    obs_gz = clean_gz + noise_unit * (noise_rel * rms)

    return {
        "obs_gz": obs_gz,             # (B, 1, H, W)
        "clean_gz": clean_gz,         # (B, 1, H, W)
        "terrain": terrain,           # (B, 1, H, W)
        "stations": stations,         # (B, N, 3)
        "prior_vec": batch["prior_vec"].to(device),  # (B, 7)
        "gt_mask": gt_mask,           # (B, K_max)
        "gt_state": gt_state,
        "gt_dec": gt_dec,
    }
