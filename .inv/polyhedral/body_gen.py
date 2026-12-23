"""Realistic rugged 3D geological body morphology generator for Mod3D ``p``-class models.

Synthesizes geologically authentic 3D stacked-section structures — fault-bounded blocks &
horsts, folded/listric dikes & laccoliths, asymmetric half-grabens & paleochannels,
crinkled overhanging salt diapirs, multi-chambered karst caverns, and cupola/apophysis
intrusions — and projects them cleanly onto the exact Fourier/section resolution of
``AmoebaConfig`` (``n_slices x n_angles x n_harmonics``) so every generated body is:

  1. 100% representable by ``AmoebaState`` (zero GT-vs-model parameterization gap),
  2. strictly watertight with outward normals and positive finite radii,
  3. physically non-spiky (mesh-resolution spectral damping prevents star-aliasing).
"""

from __future__ import annotations

import math

import numpy as np

from .amoeba import AmoebaConfig


_FOURIER_PINV_CACHE: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}


def _get_angles_and_pinv(n_angles: int, n_harmonics: int) -> tuple[np.ndarray, np.ndarray]:
    key = (int(n_angles), int(n_harmonics))
    if key not in _FOURIER_PINV_CACHE:
        angles = np.linspace(0.0, 2.0 * math.pi, n_angles, endpoint=False, dtype=np.float32)
        cols = [np.ones_like(angles)]
        for h in range(1, n_harmonics + 1):
            cols.append(np.cos(h * angles))
            cols.append(np.sin(h * angles))
        basis = np.stack(cols, axis=-1).astype(np.float32)  # (M, 1 + 2H)
        pinv = np.linalg.pinv(basis).astype(np.float32)    # (1 + 2H, M)
        _FOURIER_PINV_CACHE[key] = (angles, pinv)
    return _FOURIER_PINV_CACHE[key]


def _smooth_1d_periodic(arr: np.ndarray, alpha: float = 0.28, n_passes: int = 2) -> np.ndarray:
    x = arr.astype(np.float32, copy=True)
    for _ in range(n_passes):
        x = (1.0 - 2.0 * alpha) * x + alpha * np.roll(x, 1) + alpha * np.roll(x, -1)
    return x


def _smooth_along_slices(mat: np.ndarray, alpha: float = 0.25) -> np.ndarray:
    """Gentle vertical correlation across slices ``s = 0..S-1`` so rugged walls stay coherent."""
    s_n = mat.shape[0]
    if s_n < 3:
        return mat
    out = mat.astype(np.float32, copy=True)
    prev = np.vstack([out[0:1], out[:-1]])
    nxt = np.vstack([out[1:], out[-1:]])
    return ((1.0 - 2.0 * alpha) * out + alpha * prev + alpha * nxt).astype(np.float32)


def _superellipse_r(
    angles: np.ndarray,
    a: float,
    b: float,
    rot: float,
    p_exp: float,
) -> np.ndarray:
    """Polar radius of a rotated superellipse (p=2: ellipse, p=3..5: blocky fault-bounded prism)."""
    th = angles - float(rot)
    ca = np.abs(np.cos(th))
    sa = np.abs(np.sin(th))
    denom = np.power(np.power(ca / max(1e-3, a), p_exp) + np.power(sa / max(1e-3, b), p_exp), 1.0 / p_exp)
    return (1.0 / np.maximum(denom, 1e-4)).astype(np.float32)


def _clipped_plane_r(
    r_base: np.ndarray,
    angles: np.ndarray,
    normal_ang: float,
    plane_dist: float,
) -> np.ndarray:
    """Clip a polar contour against a planar fault wall at ``r * cos(theta - normal_ang) <= plane_dist``."""
    proj = np.cos(angles - float(normal_ang))
    r_wall = np.where(proj > 0.18, float(plane_dist) / np.maximum(proj, 0.18), 1e6)
    return np.minimum(r_base, r_wall).astype(np.float32)


def _project_radii_to_fourier_coeffs(
    radii_sm: np.ndarray,
    cfg: AmoebaConfig,
) -> np.ndarray:
    """Project target physical radii ``(S, M)`` [m] onto unconstrained ``radial_coeffs (S, 1+2H)``."""
    s_n, m_n = radii_sm.shape
    _, pinv = _get_angles_and_pinv(m_n, cfg.n_harmonics)
    r_clip = np.clip(radii_sm, cfg.min_radius_m + 14.0, cfg.max_radius_m - 42.0)
    r_frac = np.clip((r_clip - cfg.min_radius_m) / (cfg.max_radius_m - cfg.min_radius_m), 0.025, 0.92)
    r_logits = np.log(r_frac / (1.0 - r_frac)).astype(np.float32)  # (S, M)
    coeffs = (r_logits @ pinv.T).astype(np.float32)  # (S, 1 + 2H)

    # Mild high-harmonic spectral damping respects M-vertex Nyquist resolution without star spikes
    for h in range(1, cfg.n_harmonics + 1):
        damp = 1.0 if h <= 2 else (0.88 if h == 3 else 0.78)
        coeffs[:, 2 * h - 1 : 2 * h + 1] *= damp
    return np.clip(coeffs, -4.8, 4.8).astype(np.float32)


def sample_rugged_body_geometry(
    rng: np.random.Generator,
    cfg: AmoebaConfig,
    arch: str,
    r_base: float,
    height: float,
    taper_base: np.ndarray,
    dip_scale: float,
    dip_ang: float,
    ellip_amp: float,
    ellip_ang: float,
    lobe3_amp: float = 0.0,
    lobe3_ang: float = 0.0,
    twist_rad: float = 0.0,
) -> dict[str, np.ndarray]:
    """Synthesize realistic rugged 3D geological section geometry for archetype ``arch``.

    Returns:
        dict with keys:
          * ``radial_coeffs``: ``(S, 1 + 2H)`` unconstrained Fourier radial coefficients
          * ``slice_drift_xy``: ``(S, 2)`` zero-mean centerline drift in ``scale_m`` units
          * ``dz_weights``: ``(S-1,)`` positive slice-thickness fractions summing to 1.0
          * ``r_top_est``: float conservative top-slice horizontal footprint radius [m]
    """
    s_n, m_n = cfg.n_slices, cfg.n_angles
    angles, _ = _get_angles_and_pinv(m_n, cfg.n_harmonics)
    s_u = np.linspace(0.0, 1.0, s_n, dtype=np.float32)
    s_c = s_u - 0.5  # [-0.5, +0.5]

    if len(taper_base) != s_n:
        taper = np.interp(s_u, np.linspace(0.0, 1.0, len(taper_base)), taper_base).astype(np.float32)
    else:
        taper = taper_base.astype(np.float32, copy=True)

    # Default non-uniform slice thickness weights (customized per geological structure below)
    dz_w = np.ones((s_n - 1,), dtype=np.float32)

    # 1. Centerline trajectory in scale_m (100 m) units: straight dip, listric bend, S-fold, or elbow kink
    drift_xy = np.zeros((s_n, 2), dtype=np.float32)
    ca_d, sa_d = math.cos(dip_ang), math.sin(dip_ang)
    # Orthogonal direction for curved / meandering / folded structures
    ca_o, sa_o = -sa_d, ca_d

    style_roll = float(rng.random())
    if arch in ("dike_sill", "coal_light"):
        # Folded monocline, listric arc, or kinked tabular sheet/dike
        if style_roll < 0.40:
            # Listric curved dip (steep at top, flattening with depth or vice versa)
            curve = (s_u ** float(rng.uniform(1.5, 2.4))) - 0.5
            along = curve * dip_scale * 2.2
            across = float(rng.uniform(-0.45, 0.45)) * np.sin(math.pi * s_u)
        elif style_roll < 0.75:
            # S-shaped fold / monocline offset
            along = s_c * dip_scale * 1.9 + float(rng.uniform(0.35, 0.95)) * np.sin(2.0 * math.pi * s_c)
            across = float(rng.uniform(-0.55, 0.55)) * np.cos(math.pi * s_c)
        else:
            # Stepped/kinked dike (abrupt jog across a bedding/fault plane)
            kink_s = int(rng.integers(1, max(2, s_n - 1)))
            step_v = np.where(np.arange(s_n) >= kink_s, 0.5, -0.5).astype(np.float32)
            along = s_c * dip_scale * 1.6 + step_v * float(rng.uniform(0.5, 1.3))
            across = step_v * float(rng.uniform(-0.6, 0.6))
    elif arch == "sediment_basin":
        # Half-graben: progressive asymmetric keel migration toward the bounding fault
        along = (s_u ** 1.4 - 0.5) * float(rng.uniform(0.4, 1.6))
        across = float(rng.uniform(-0.4, 0.4)) * np.sin(math.pi * s_u)
    elif arch == "salt_dome":
        # Asymmetric leaning diapir with overhanging crest shifted sideways relative to pinched stem
        overhang_amp = float(rng.uniform(0.45, 1.35))
        along = np.exp(-3.5 * s_u) * overhang_amp + s_c * dip_scale * 1.1
        across = float(rng.uniform(-0.45, 0.45)) * np.sin(1.5 * math.pi * s_u)
    elif arch in ("air_cavity", "water_cavity"):
        # Tortuous karst conduit / irregular stacked cavern chambers
        along = s_c * dip_scale * 1.4 + float(rng.uniform(-0.55, 0.55)) * np.sin(1.8 * math.pi * s_u + float(rng.uniform(0, 3.14)))
        across = float(rng.uniform(-0.55, 0.55)) * np.cos(1.6 * math.pi * s_u + float(rng.uniform(0, 3.14)))
    elif arch == "caprock":
        # Thin anhydrite cap blanket draped over salt crest: mild drift only
        along = s_c * dip_scale * 0.5 + float(rng.uniform(-0.18, 0.18)) * np.sin(math.pi * s_u)
        across = float(rng.uniform(-0.18, 0.18)) * s_c
    else:
        # Mafic intrusion / ore body: stock with off-center cupola, curved pipe, or tilted faulted block
        if style_roll < 0.45:
            along = (s_u ** 1.7 - 0.5) * dip_scale * 2.0
            across = float(rng.uniform(-0.5, 0.5)) * np.sin(math.pi * s_u)
        elif style_roll < 0.80:
            along = s_c * dip_scale * 1.8
            across = float(rng.uniform(-0.6, 0.6)) * (s_c * s_c - 0.08) * 4.0
        else:
            # Stepped faulted intrusion / offset ore shoot
            kink_s = int(rng.integers(2, max(3, s_n - 1)))
            step_v = np.where(np.arange(s_n) >= kink_s, 0.5, -0.5).astype(np.float32)
            along = s_c * dip_scale * 1.4 + step_v * float(rng.uniform(0.4, 1.1))
            across = step_v * float(rng.uniform(-0.4, 0.4))

    drift_xy[:, 0] = along * ca_d + across * ca_o
    drift_xy[:, 1] = along * sa_d + across * sa_o
    drift_xy = drift_xy - drift_xy.mean(axis=0, keepdims=True)
    # Keep comfortably within decode_amoeba_batch's +/- 4.5*scale_m drift bound
    drift_xy = np.clip(drift_xy, -3.6, 3.6).astype(np.float32)

    # 2. Structural cross-section morphology + vertical rugosity tailored per archetype
    radii_sm = np.zeros((s_n, m_n), dtype=np.float32)

    # Correlated angular rugosity field across (S, M) — single-pass filter damps Nyquist spikes
    # while preserving crisp h=3,4 faceted geological edges
    raw_rug = rng.standard_normal((s_n, m_n)).astype(np.float32)
    for s in range(s_n):
        raw_rug[s] = _smooth_1d_periodic(raw_rug[s], alpha=0.22, n_passes=1)
    raw_rug = _smooth_along_slices(raw_rug, alpha=0.26)
    raw_rug = raw_rug / max(1e-4, float(np.std(raw_rug)))

    # Eccentric h=1 bulge direction (off-center apophysis / asymmetric half-graben / overhang tongue)
    asym_ang = float(rng.uniform(0.0, 2.0 * math.pi))
    asym_twist = float(rng.uniform(-0.6, 0.6))

    # Choose concrete structural subtype
    if arch == "sediment_basin":
        # Half-graben (fault-clipped steep edge + gentle ramp) OR irregular multi-lobed paleochannel
        is_half_graben = bool(rng.random() < 0.60)
        dz_w = np.linspace(0.75, 1.30, s_n - 1, dtype=np.float32)  # finer near shallow rim, thicker at deep keel
        fault_ang = asym_ang
        aspect = float(rng.uniform(1.25, 2.15))
        p_exp = float(rng.uniform(2.3, 4.0)) if is_half_graben else 2.0
        clip_frac0 = float(rng.uniform(0.56, 0.80))
        clip_dip = float(rng.uniform(-0.16, 0.16))  # dipping planar normal fault wall
        meander_amp = float(rng.uniform(0.10, 0.24))
        # Pinch/stepped basin floor taper
        taper = taper * rng.uniform(0.90, 1.12, size=s_n).astype(np.float32)
        rug_amp = float(rng.uniform(0.08, 0.18))
        for s in range(s_n):
            rot_s = ellip_ang + s_c[s] * twist_rad
            rs = r_base * float(taper[s])
            r_s = _superellipse_r(angles, rs * math.sqrt(aspect), rs / math.sqrt(aspect), rot_s, p_exp)
            if is_half_graben:
                # Coherent dipping bounding normal fault wall clips one side cleanly across all slices
                clip_d = rs * float(np.clip(clip_frac0 + clip_dip * s_c[s], 0.46, 0.90))
                r_s = _clipped_plane_r(r_s, angles, fault_ang, clip_d)
            else:
                # Lobed paleochannel meanders (h=1 + h=3)
                r_s = r_s * (1.0 + meander_amp * np.cos(angles - asym_ang - s_c[s] * asym_twist))
                r_s = r_s * (1.0 + max(0.12, lobe3_amp * 0.6) * np.cos(3.0 * (angles - lobe3_ang)))
            radii_sm[s] = r_s * (1.0 + rug_amp * raw_rug[s])

    elif arch == "salt_dome":
        # Fluted/crinkled asymmetric diapir with overhanging bulb, pinched neck, flared mother-salt root
        dz_w = np.array([0.70, 0.85, 1.15, 1.25, 1.05][: s_n - 1], dtype=np.float32)
        if len(dz_w) < s_n - 1:
            dz_w = np.interp(np.linspace(0, 1, s_n - 1), np.linspace(0, 1, len(dz_w)), dz_w).astype(np.float32)
        flute_amp = float(rng.uniform(0.08, 0.20))
        flute_ang = float(rng.uniform(0.0, 2.0 * math.pi))
        overhang_lobe = float(rng.uniform(0.14, 0.32))
        aspect_base = float(rng.uniform(1.06, 1.44))
        taper = taper * rng.uniform(0.88, 1.14, size=s_n).astype(np.float32)
        for s in range(s_n):
            rs = r_base * float(taper[s])
            aspect_s = float(np.clip(aspect_base * (1.0 + 0.14 * s_c[s]), 1.02, 1.65))
            r_s = _superellipse_r(angles, rs * math.sqrt(aspect_s), rs / math.sqrt(aspect_s), ellip_ang + s_c[s] * twist_rad, 2.2)
            # Strong asymmetric salt tongue at upper-mid overhang slices (s=1,2)
            tongue_w = math.exp(-((s_u[s] - 0.25) / 0.25) ** 2)
            r_s = r_s * (1.0 + overhang_lobe * tongue_w * np.cos(angles - asym_ang))
            # Vertical salt-wall fluting (h=3 + irregular rugosity)
            r_s = r_s * (1.0 + flute_amp * np.cos(3.0 * (angles - flute_ang)) + 0.12 * raw_rug[s])
            radii_sm[s] = r_s

    elif arch == "caprock":
        # Undulating crinkled anhydrite blanket capping a salt dome
        dz_w = np.ones((s_n - 1,), dtype=np.float32)
        aspect = float(rng.uniform(1.05, 1.45))
        p_exp = float(rng.uniform(2.0, 3.0))
        rug_amp = float(rng.uniform(0.06, 0.14))
        for s in range(s_n):
            rs = r_base * float(taper[s])
            r_s = _superellipse_r(angles, rs * math.sqrt(aspect), rs / math.sqrt(aspect), ellip_ang + s_c[s] * twist_rad, p_exp)
            radii_sm[s] = r_s * (1.0 + rug_amp * raw_rug[s])

    elif arch in ("air_cavity", "water_cavity"):
        # Multi-chambered / irregular karstic cavern or stepped mine gallery
        is_gallery = bool(rng.random() < 0.35)
        dz_w = rng.uniform(0.65, 1.45, size=s_n - 1).astype(np.float32)
        # Pinch-and-swell chamber profile (can have two bulbs separated by a narrower throat)
        if rng.random() < 0.55 and s_n >= 5:
            pinch_s = int(rng.integers(1, s_n - 1))
            taper[pinch_s] *= float(rng.uniform(0.55, 0.78))
        taper = taper * rng.uniform(0.85, 1.18, size=s_n).astype(np.float32)
        aspect = float(rng.uniform(1.8, 3.0)) if is_gallery else float(rng.uniform(1.1, 1.8))
        p_exp = float(rng.uniform(2.8, 4.6)) if is_gallery else float(rng.uniform(2.0, 3.2))
        alcove_amp = float(rng.uniform(0.10, 0.24))
        rug_amp = float(rng.uniform(0.14, 0.26))
        for s in range(s_n):
            rs = r_base * float(taper[s])
            r_s = _superellipse_r(angles, rs * math.sqrt(aspect), rs / math.sqrt(aspect), ellip_ang + s_c[s] * twist_rad, p_exp)
            # Side alcove (h=1) spiraling smoothly between chambers
            r_s = r_s * (1.0 + alcove_amp * np.cos(angles - asym_ang - s_u[s] * 1.2))
            radii_sm[s] = r_s * (1.0 + rug_amp * raw_rug[s])

    elif arch == "dike_sill":
        # Tabular boxy dike/sill with pinch-and-swell boudinage OR laccolith (wide flat roof + narrow stem)
        is_laccolith = bool(rng.random() < 0.28)
        if is_laccolith:
            taper = np.array([1.25, 1.30, 0.72, 0.52, 0.55, 0.65][:s_n], dtype=np.float32)
            if len(taper) < s_n:
                taper = np.interp(s_u, np.linspace(0, 1, len(taper)), taper).astype(np.float32)
            dz_w = np.linspace(0.68, 1.38, s_n - 1, dtype=np.float32)
            aspect = float(rng.uniform(1.3, 2.2))
            p_exp = float(rng.uniform(2.4, 4.0))
        else:
            # Pinch-and-swell tabular sheet with crisp blocky ends (high superellipse p_exp!)
            swell = 1.0 + float(rng.uniform(0.14, 0.28)) * np.sin(2.0 * math.pi * s_u + float(rng.uniform(0, 6.28)))
            taper = taper * swell.astype(np.float32)
            dz_w = rng.uniform(0.75, 1.30, size=s_n - 1).astype(np.float32)
            aspect = float(rng.uniform(2.0, 3.6))
            p_exp = float(rng.uniform(2.8, 4.8))
        rug_amp = float(rng.uniform(0.08, 0.18))
        for s in range(s_n):
            rs = r_base * float(taper[s])
            r_s = _superellipse_r(angles, rs * math.sqrt(aspect), rs / math.sqrt(aspect), ellip_ang + s_c[s] * twist_rad, p_exp)
            r_s = r_s * (1.0 + 0.10 * np.cos(angles - asym_ang) + rug_amp * raw_rug[s])
            radii_sm[s] = r_s

    else:
        # mafic_intrusion / ore_body / coal_light:
        # Fault-bounded block/horst (40%), cupola/apophysis stock (35%), or irregular lobed lens (25%)
        sub = float(rng.random())
        dz_w = rng.uniform(0.72, 1.32, size=s_n - 1).astype(np.float32)
        if sub < 0.40:
            # Blocky fault-bounded horst / rhomboid intrusion clipped by 1–2 coherent dipping conjugate fault planes
            aspect = float(rng.uniform(1.15, 2.15))
            p_exp = float(rng.uniform(3.0, 5.0))
            n_clips = 2 if rng.random() < 0.45 else 1
            clip_ang1 = asym_ang
            clip_ang2 = asym_ang + float(rng.uniform(1.1, 2.2))
            clip_f1 = float(rng.uniform(0.66, 0.88))
            clip_d1 = float(rng.uniform(-0.14, 0.14))
            clip_f2 = float(rng.uniform(0.70, 0.92))
            clip_d2 = float(rng.uniform(-0.14, 0.14))
            taper = taper * rng.uniform(0.90, 1.12, size=s_n).astype(np.float32)
            rug_amp = float(rng.uniform(0.06, 0.14))
            for s in range(s_n):
                rs = r_base * float(taper[s])
                r_s = _superellipse_r(angles, rs * math.sqrt(aspect), rs / math.sqrt(aspect), ellip_ang + s_c[s] * twist_rad, p_exp)
                r_s = _clipped_plane_r(r_s, angles, clip_ang1, rs * float(np.clip(clip_f1 + clip_d1 * s_c[s], 0.54, 0.96)))
                if n_clips == 2:
                    r_s = _clipped_plane_r(r_s, angles, clip_ang2, rs * float(np.clip(clip_f2 + clip_d2 * s_c[s], 0.58, 0.98)))
                radii_sm[s] = r_s * (1.0 + rug_amp * raw_rug[s])
        elif sub < 0.75:
            # Stock / batholith with stepped shoulder + eccentric upper cupola / apophysis
            taper = np.array([0.58, 0.78, 1.05, 1.15, 1.18, 1.12][:s_n], dtype=np.float32)
            if len(taper) < s_n:
                taper = np.interp(s_u, np.linspace(0, 1, len(taper)), taper).astype(np.float32)
            taper = taper * rng.uniform(0.90, 1.12, size=s_n).astype(np.float32)
            dz_w = np.linspace(0.70, 1.35, s_n - 1, dtype=np.float32)
            aspect = float(rng.uniform(1.1, 1.75))
            shoulder_amp = float(rng.uniform(0.14, 0.28))
            apoph_amp = float(rng.uniform(0.08, 0.20))
            rug_amp = float(rng.uniform(0.10, 0.22))
            for s in range(s_n):
                rs = r_base * float(taper[s])
                r_s = _superellipse_r(angles, rs * math.sqrt(aspect), rs / math.sqrt(aspect), ellip_ang + s_c[s] * twist_rad, 2.3)
                # Coherent eccentric shoulder/apophysis lobe (h=1 + h=3)
                r_s = r_s * (1.0 + shoulder_amp * (1.0 - 0.5 * s_u[s]) * np.cos(angles - asym_ang))
                r_s = r_s * (1.0 + apoph_amp * np.cos(3.0 * (angles - lobe3_ang)))
                radii_sm[s] = r_s * (1.0 + rug_amp * raw_rug[s])
        else:
            # Irregular multi-lobed rugged ore lens / coal seam with angular spurs
            aspect = float(rng.uniform(1.2, 2.2))
            taper = taper * rng.uniform(0.84, 1.16, size=s_n).astype(np.float32)
            rug_amp = float(rng.uniform(0.14, 0.26))
            for s in range(s_n):
                rs = r_base * float(taper[s])
                r_s = _superellipse_r(angles, rs * math.sqrt(aspect), rs / math.sqrt(aspect), ellip_ang + s_c[s] * twist_rad, 2.5)
                r_s = r_s * (1.0 + 0.16 * np.cos(angles - asym_ang - s_c[s] * asym_twist) + 0.14 * np.cos(3.0 * (angles - lobe3_ang)))
                radii_sm[s] = r_s * (1.0 + rug_amp * raw_rug[s])

    # Normalize dz_weights cleanly so sum(dz_weights) == 1.0 and max/min ratio <= 2.5
    dz_w = np.clip(dz_w, 0.55, 1.45)
    dz_w = (dz_w / float(dz_w.sum())).astype(np.float32)

    radial_coeffs = _project_radii_to_fourier_coeffs(radii_sm, cfg)
    r_top_est = float(np.clip(radii_sm[0].max(), cfg.min_radius_m + 20.0, cfg.max_radius_m))
    return {
        "radial_coeffs": radial_coeffs,
        "slice_drift_xy": drift_xy,
        "dz_weights": dz_w,
        "r_top_est": r_top_est,
    }
