"""Factorized geological prior conditioning for v14 surface g_z 3D inversion.

Compact 7-float conditioning vector ``prior_vec`` (all zeros = ``auto`` / blind inference):
  * ``[0]``: ``has_bounds`` in {0, 1}
  * ``[1]``: ``clamp(rho_min / 2.67, -1, 1) * has_bounds``
  * ``[2]``: ``clamp(rho_max / 2.67, -1, 1) * has_bounds``
  * ``[3]``: ``is_compact``   (closed-bottom voids, ore lenses, isolated/clustered blocks)
  * ``[4]``: ``is_surficial`` (terrain-conforming landfills, plumes, shallow basins)
  * ``[5]``: ``is_rooted``    (floor-rooted salt domes, batholiths, plutons, intrusive roots)
  * ``[6]``: ``is_layered``   (folded horizons, listric grabens, basement cover, tabular sheets)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

PRIOR_DIM = 7
PRIOR_RHO_SCALE = 2.67  # |RHO_AIR| canonical contrast normalization [g/cm^3]
PRIOR_STYLES = ("compact", "surficial", "rooted", "layered")
_STYLE_TO_IDX = {name: 3 + i for i, name in enumerate(PRIOR_STYLES)}

# Named Mod3D UI presets: preset_name -> (rho_bounds_g_cm3 | None, style | None)
V14_PRIOR_PRESETS: dict[str, tuple[tuple[float, float] | None, str | None]] = {
    "auto": (None, None),
    "air_cavity": ((-2.67, -2.20), "compact"),
    "water_cavity": ((-1.85, -1.50), "compact"),
    "cavity": ((-2.67, -1.50), "compact"),
    "coal_light": ((-1.55, -0.85), "compact"),
    "landfill_basin": ((-0.85, -0.05), "surficial"),
    "salt_dome": ((-0.55, 0.35), "rooted"),
    "mafic_compact": ((0.15, 0.75), "compact"),
    "mafic_pluton": ((0.15, 0.90), "rooted"),
    "ore_body": ((0.80, 1.85), "compact"),
    "positive_only": ((0.05, 1.85), None),
    "negative_only": ((-2.67, -0.05), None),
    "structural_layered": (None, "layered"),
}


def make_prior_vec(
    preset: str | None = None,
    rho_bounds: tuple[float, float] | None = None,
    style: str | None = None,
    batch_size: int = 1,
    device=None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Build a ``(batch_size, 7)`` geological prior tensor from a named preset and/or custom overrides."""
    bounds_eff = None
    style_eff = None
    if preset is not None:
        key = str(preset).strip().lower()
        if key not in V14_PRIOR_PRESETS:
            raise ValueError(f"Unknown v14 prior preset {preset!r}; valid: {sorted(V14_PRIOR_PRESETS)}")
        bounds_eff, style_eff = V14_PRIOR_PRESETS[key]
    if rho_bounds is not None:
        bounds_eff = (float(rho_bounds[0]), float(rho_bounds[1]))
    if style is not None:
        style_eff = None if str(style).strip().lower() in ("", "none", "auto") else str(style).strip().lower()

    vec = torch.zeros((max(1, int(batch_size)), PRIOR_DIM), device=device, dtype=dtype)
    if bounds_eff is not None:
        lo, hi = float(bounds_eff[0]), float(bounds_eff[1])
        if lo > hi:
            lo, hi = hi, lo
        vec[:, 0] = 1.0
        vec[:, 1] = max(-1.0, min(1.0, lo / PRIOR_RHO_SCALE))
        vec[:, 2] = max(-1.0, min(1.0, hi / PRIOR_RHO_SCALE))
    if style_eff is not None:
        if style_eff not in _STYLE_TO_IDX:
            raise ValueError(f"Unknown v14 prior style {style_eff!r}; valid: {PRIOR_STYLES}")
        vec[:, _STYLE_TO_IDX[style_eff]] = 1.0
    return vec


def infer_scene_prior_meta(rho: np.ndarray, scene_type: str | None = None) -> dict:
    """Derive ground-truth structural style, active density range, and tightest Mod3D preset."""
    arr = np.asarray(rho, dtype=np.float32)
    if arr.ndim == 4:
        arr = arr[0]
    nz = int(arr.shape[0])
    fg = arr != 0.0
    if not bool(fg.any()):
        return {
            "has_fg": False,
            "r_min": 0.0,
            "r_max": 0.0,
            "touches_floor": False,
            "style": None,
            "best_preset": "auto",
        }

    vals = arr[fg]
    r_min = float(vals.min())
    r_max = float(vals.max())
    r_mean = float(vals.mean())
    touches_floor = bool(fg[max(0, nz - 2):].any())
    st = "" if scene_type is None else str(scene_type).strip().lower()

    if st == "salt_dome" or st == "intrusive_plumbing":
        style = "rooted"
    elif st == "landfill_plume":
        style = "surficial"
    elif st == "broad_basin_pluton":
        style = "surficial" if (r_mean < 0.0 and not touches_floor) else "rooted"
    elif st in ("folded_horizons", "listric_graben", "basement_cover"):
        style = "layered"
    elif touches_floor:
        style = "rooted"
    else:
        style = "compact"

    if st == "salt_dome":
        best_preset = "salt_dome"
    elif r_max <= -2.20:
        best_preset = "air_cavity"
    elif r_min >= -1.85 and r_max <= -1.50:
        best_preset = "water_cavity"
    elif r_max <= -1.50:
        best_preset = "cavity"
    elif r_min >= -1.55 and r_max <= -0.85:
        best_preset = "coal_light"
    elif style == "surficial" and r_max <= -0.04 and r_min >= -0.85:
        best_preset = "landfill_basin"
    elif r_min >= 0.80:
        best_preset = "ore_body"
    elif r_min >= 0.05 and r_max <= 0.80:
        best_preset = "mafic_pluton" if style == "rooted" else "mafic_compact"
    elif style == "layered":
        best_preset = "structural_layered"
    elif r_max < 0.0:
        best_preset = "negative_only"
    elif r_min > 0.0:
        best_preset = "positive_only"
    else:
        best_preset = "auto"

    return {
        "has_fg": True,
        "r_min": r_min,
        "r_max": r_max,
        "touches_floor": touches_floor,
        "style": style,
        "best_preset": best_preset,
    }


def sample_training_prior_vec(
    rng: np.random.Generator,
    rho: np.ndarray,
    scene_type: str | None = None,
    prior_dropout: float = 0.35,
) -> np.ndarray:
    """Sample a realistic training prior vector with classifier-free dropout for blind robustness.

    Distribution (at default ``prior_dropout=0.35``):
      * 35% ``auto`` (all zeros — preserves blind inference parity)
      * ~15% geometry style only
      * ~25% coarse Mod3D preset (e.g. ``air_cavity``, ``water_cavity``, ``ore_body``, ``salt_dome``)
      * ~20% custom borehole density range ``[r_min - pad, r_max + pad]`` (+50% style)
      * ~5% polarity-only (``positive_only`` / ``negative_only`` when single-sign)
    """
    out = np.zeros((PRIOR_DIM,), dtype=np.float32)
    p_drop = max(0.0, min(1.0, float(prior_dropout)))
    if p_drop >= 1.0 or float(rng.random()) < p_drop:
        return out

    meta = infer_scene_prior_meta(rho, scene_type=scene_type)
    if not meta["has_fg"]:
        return out

    style = meta["style"]
    best_preset = meta["best_preset"]
    r_min, r_max = meta["r_min"], meta["r_max"]
    u = float(rng.random())

    if u < 0.23:
        # Geometry style only
        if style is not None:
            out[_STYLE_TO_IDX[style]] = 1.0
        return out

    if u < 0.62:
        # Coarse Mod3D preset
        preset_use = best_preset
        if preset_use in ("air_cavity", "water_cavity") and float(rng.random()) < 0.25:
            preset_use = "cavity"
        bounds, p_style = V14_PRIOR_PRESETS[preset_use]
        use_style = p_style if p_style is not None else style
        if bounds is not None:
            out[0] = 1.0
            out[1] = max(-1.0, min(1.0, float(bounds[0]) / PRIOR_RHO_SCALE))
            out[2] = max(-1.0, min(1.0, float(bounds[1]) / PRIOR_RHO_SCALE))
        if use_style is not None and (bounds is None or float(rng.random()) < 0.65):
            out[_STYLE_TO_IDX[use_style]] = 1.0
        return out

    if u < 0.92:
        # Custom borehole density range with realistic +/- 0.06..0.32 g/cm^3 uncertainty
        pad_lo = float(rng.uniform(0.06, 0.32))
        pad_hi = float(rng.uniform(0.06, 0.32))
        lo = max(-2.67, r_min - pad_lo)
        hi = min(1.90, r_max + pad_hi)
        # Preserve polarity boundary on single-sign targets most of the time
        if r_max < 0.0 and float(rng.random()) < 0.80:
            hi = min(hi, -0.04)
        elif r_min > 0.0 and float(rng.random()) < 0.80:
            lo = max(lo, 0.04)
        if lo > hi:
            lo, hi = min(r_min, r_max), max(r_min, r_max)
        out[0] = 1.0
        out[1] = max(-1.0, min(1.0, lo / PRIOR_RHO_SCALE))
        out[2] = max(-1.0, min(1.0, hi / PRIOR_RHO_SCALE))
        if style is not None and float(rng.random()) < 0.55:
            out[_STYLE_TO_IDX[style]] = 1.0
        return out

    # Polarity-only prior (or style fallback on mixed-sign scenes)
    if r_max < 0.0:
        bounds, _ = V14_PRIOR_PRESETS["negative_only"]
        out[0] = 1.0
        out[1] = bounds[0] / PRIOR_RHO_SCALE
        out[2] = bounds[1] / PRIOR_RHO_SCALE
    elif r_min > 0.0:
        bounds, _ = V14_PRIOR_PRESETS["positive_only"]
        out[0] = 1.0
        out[1] = bounds[0] / PRIOR_RHO_SCALE
        out[2] = bounds[1] / PRIOR_RHO_SCALE
    elif style is not None:
        out[_STYLE_TO_IDX[style]] = 1.0
    return out


def build_val_prior_vecs(
    truth: torch.Tensor,
    scene_types: list[str] | None = None,
    mode: str = "preset",
) -> torch.Tensor:
    """Deterministically build ``(B, 7)`` validation prior vectors for blind vs. prior-conditioned eval."""
    b = int(truth.shape[0])
    dev, dt = truth.device, truth.dtype
    if mode == "auto":
        return torch.zeros((b, PRIOR_DIM), device=dev, dtype=dt)

    truth_np = truth.detach().cpu().numpy()
    rows = []
    for i in range(b):
        st = None if (scene_types is None or i >= len(scene_types)) else scene_types[i]
        meta = infer_scene_prior_meta(truth_np[i], scene_type=st)
        if not meta["has_fg"]:
            rows.append(torch.zeros((1, PRIOR_DIM), device=dev, dtype=dt))
            continue
        if mode == "borehole":
            lo = max(-2.67, meta["r_min"] - 0.15)
            hi = min(1.90, meta["r_max"] + 0.15)
            if meta["r_max"] < 0.0:
                hi = min(hi, -0.04)
            elif meta["r_min"] > 0.0:
                lo = max(lo, 0.04)
            rows.append(make_prior_vec(rho_bounds=(lo, hi), style=meta["style"], batch_size=1, device=dev, dtype=dt))
        else:
            # Coarse realistic preset + structural style; keep mixed-sign "auto" truly blind
            preset = meta["best_preset"]
            if preset == "auto":
                rows.append(torch.zeros((1, PRIOR_DIM), device=dev, dtype=dt))
                continue
            bounds, p_style = V14_PRIOR_PRESETS[preset]
            rows.append(make_prior_vec(
                rho_bounds=bounds,
                style=(p_style if p_style is not None else meta["style"]),
                batch_size=1,
                device=dev,
                dtype=dt,
            ))
    return torch.cat(rows, dim=0)


def compute_prior_bounds_loss(
    pred: torch.Tensor,
    prior_vec: torch.Tensor | None,
    sub_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Smooth zero-at-truth penalty for subsurface predictions outside user-specified ``[rho_min, rho_max]``.

    The allowed interval ``[min(0, rho_min), max(0, rho_max)]`` always contains host rock ``0.0``,
    so host background is never penalized while wrong-sign halos and out-of-range contrast overshoots
    are directly suppressed whenever ``prior_vec[:, 0] > 0.5``.
    """
    if prior_vec is None:
        return torch.zeros((), device=pred.device, dtype=pred.dtype)
    p = pred.float()
    pv = prior_vec.to(device=p.device, dtype=p.dtype)
    has_b = (pv[:, 0] > 0.5).to(p.dtype)
    if float(has_b.sum().item()) <= 0.0:
        return torch.zeros((), device=pred.device, dtype=p.dtype)

    b = p.shape[0]
    lo = (pv[:, 1] * PRIOR_RHO_SCALE).view(b, 1, 1, 1, 1)
    hi = (pv[:, 2] * PRIOR_RHO_SCALE).view(b, 1, 1, 1, 1)
    lo_allow = lo.clamp_max(0.0)
    hi_allow = hi.clamp_min(0.0)
    span = (hi - lo).abs().clamp_min(0.35).view(b)

    mask = torch.ones_like(p) if sub_mask is None else sub_mask.detach().to(device=p.device, dtype=p.dtype)
    viol = (F.relu(lo_allow - p) + F.relu(p - hi_allow)) * mask
    # Normalize by active foreground+violating voxel count so sparse violations keep strong gradients
    act = ((p.detach().abs() > 0.03) | (viol.detach() > 1e-4)).to(p.dtype) * mask
    per_sample = (viol.flatten(1).sum(1) / act.flatten(1).sum(1).clamp_min(32.0)) / span
    return (per_sample * has_b).sum() / has_b.sum().clamp_min(1.0)
