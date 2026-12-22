"""Occam's-razor post-inference body merging + analytical Pohanka polish for ``p1``/``p2``.

Detects over-split same-sign overlapping polyhedral pairs (while strictly protecting
opposite-sign ``Contact``/caprock pairs and high-contrast/multi-scale ``NestedHalo`` pairs),
constructs a single stacked-section envelope polyhedron spanning their union, polishes both
the original and merged hypotheses via differentiable Pohanka autograd, and accepts the
simpler (fewer-body) model whenever the observed gravity misfit remains within tolerance.
"""

from __future__ import annotations

import math

import torch

from .amoeba import (
    AmoebaConfig,
    AmoebaState,
    _fourier_basis,
    amoeba_batch_forward_gz,
    build_stacked_prism_faces,
    decode_amoeba_batch,
)
from .model_p1 import polish_amoeba_state


def _logit_clamped(x: float, eps: float = 1e-3) -> float:
    xc = max(eps, min(1.0 - eps, float(x)))
    return math.log(xc / (1.0 - xc))


def _build_merged_slot_params(
    dec: dict[str, torch.Tensor],
    bi: int,
    i: int,
    j: int,
    cfg: AmoebaConfig,
    terrain_11hw: torch.Tensor,
    fourier_pinv: torch.Tensor,
    angles: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """Fit one unconstrained ``AmoebaState`` slot around the 3D union of bodies ``i`` and ``j``."""
    dev = dec["rho"].device
    dt = dec["rho"].dtype
    s_n, m_n = cfg.n_slices, cfg.n_angles
    n_c = cfg.n_radial_coeffs

    vi = float(dec["volume"][bi, i].detach().cpu().item())
    vj = float(dec["volume"][bi, j].detach().cpu().item())
    v_sum = max(1.0, vi + vj)
    wi, wj = vi / v_sum, vj / v_sum

    # Volume-weighted density & horizontal center
    rho_i = float(dec["rho"][bi, i].detach().cpu().item())
    rho_j = float(dec["rho"][bi, j].detach().cpu().item())
    rho_m = max(cfg.rho_min + 0.01, min(cfg.rho_max - 0.01, wi * rho_i + wj * rho_j))

    ci = dec["centroid"][bi, i].detach().cpu()
    cj = dec["centroid"][bi, j].detach().cpu()
    cx_m = float(wi * ci[0].item() + wj * cj[0].item())
    cy_m = float(wi * ci[1].item() + wj * cj[1].item())

    # Vertical span covering both bodies
    zi = dec["z_all"][bi, i].detach().cpu()
    zj = dec["z_all"][bi, j].detach().cpu()
    z_top = min(float(zi[0].item()), float(zj[0].item()))
    z_bot = max(float(zi[-1].item()), float(zj[-1].item()))
    min_h = cfg.min_slice_dz_m * (s_n - 1) + 10.0
    z_bot = min(cfg.z_floor_m - 10.0, max(z_top + min_h, z_bot))
    z_new = torch.linspace(z_top, z_bot, s_n)

    # Outer polar envelope across ring vertices of both bodies
    verts_i = dec["verts"][bi, i, : s_n * m_n, :].detach().cpu()  # (S*M, 3)
    verts_j = dec["verts"][bi, j, : s_n * m_n, :].detach().cpu()
    verts_all = torch.cat([verts_i, verts_j], dim=0)  # (2*S*M, 3)

    # Estimate per-slice centerline from nearby vertices
    slice_xy = torch.zeros((s_n, 2))
    rad_raw = torch.zeros((s_n, n_c))
    ang_cpu = angles.detach().cpu()
    pinv_cpu = fourier_pinv.detach().cpu()
    dz_win = max(140.0, 0.85 * (z_bot - z_top) / max(1, s_n - 1))

    for s in range(s_n):
        near = (verts_all[:, 2] - z_new[s]).abs() <= dz_win
        pts = verts_all[near] if int(near.sum().item()) >= 6 else verts_all
        sx = float(pts[:, 0].mean().item())
        sy = float(pts[:, 1].mean().item())
        slice_xy[s, 0], slice_xy[s, 1] = sx, sy

        dx = pts[:, 0] - sx
        dy = pts[:, 1] - sy
        r_pts = torch.hypot(dx, dy)
        a_pts = torch.atan2(dy, dx) % (2.0 * math.pi)
        # Angular bin envelope (75th-100th percentile approximation via max inside sector)
        r_env = torch.zeros((m_n,))
        sector = 2.0 * math.pi / m_n
        for m_idx in range(m_n):
            da = ((a_pts - ang_cpu[m_idx] + math.pi) % (2.0 * math.pi)) - math.pi
            in_sec = da.abs() <= 0.85 * sector
            if bool(in_sec.any()):
                r_env[m_idx] = r_pts[in_sec].amax() * 0.90  # slight shrink to avoid overlap inflation
            else:
                r_env[m_idx] = float(r_pts.mean().item()) * 0.80
        r_env = r_env.clamp(cfg.min_radius_m + 10.0, cfg.max_radius_m - 25.0)
        r_frac = (r_env - cfg.min_radius_m) / (cfg.max_radius_m - cfg.min_radius_m)
        r_logits = torch.log(r_frac.clamp(1e-3, 1.0 - 1e-3) / (1.0 - r_frac.clamp(1e-3, 1.0 - 1e-3)))
        rad_raw[s] = pinv_cpu @ r_logits

    # Convert back to unconstrained AmoebaState coords
    mx, my = 0.04 * cfg.domain_x_m, 0.04 * cfg.domain_y_m
    cx_b = float(slice_xy[:, 0].mean().item()) if torch.isfinite(slice_xy).all() else cx_m
    cy_b = float(slice_xy[:, 1].mean().item()) if torch.isfinite(slice_xy).all() else cy_m
    cxy_raw = torch.tensor([
        _logit_clamped((cx_b - mx) / (cfg.domain_x_m - 2.0 * mx)),
        _logit_clamped((cy_b - my) / (cfg.domain_y_m - 2.0 * my)),
    ], device=dev, dtype=dt)

    drift_m = slice_xy - torch.tensor([cx_b, cy_b])
    drift_raw = (drift_m / cfg.scale_m).clamp(-4.2, 4.2).to(device=dev, dtype=dt)

    # Local terrain at top slice center
    t_cpu = terrain_11hw[0, 0].detach().cpu()
    gn_h, gn_w = t_cpu.shape
    ix = int(max(0, min(gn_h - 1, round((cx_b / cfg.domain_x_m) * (gn_h - 1)))))
    iy = int(max(0, min(gn_w - 1, round((cy_b / cfg.domain_y_m) * (gn_w - 1)))))
    z_terr = float(t_cpu[ix, iy].item()) + cfg.min_clearance_m
    max_z_top = cfg.z_floor_m - cfg.min_slice_dz_m * (s_n - 1) - 10.0
    z0_frac = (z_top - z_terr) / max(10.0, max_z_top - z_terr)
    z_top_raw = torch.tensor(_logit_clamped(z0_frac), device=dev, dtype=dt)

    dz_each = (z_bot - z_top) / max(1, s_n - 1)
    dz_frac = (dz_each - cfg.min_slice_dz_m) / max(1.0, cfg.max_slice_dz_m - cfg.min_slice_dz_m)
    dz_raw = torch.full((s_n - 1,), _logit_clamped(dz_frac), device=dev, dtype=dt)

    rho_mid = 0.5 * (cfg.rho_min + cfg.rho_max)
    rho_half = 0.5 * (cfg.rho_max - cfg.rho_min)
    rho_raw = torch.tensor(
        math.atanh(max(-0.99, min(0.99, (rho_m - rho_mid) / rho_half))),
        device=dev,
        dtype=dt,
    )
    return {
        "center_xy_raw": cxy_raw,
        "slice_drift_xy": drift_raw,
        "z_top_raw": z_top_raw,
        "dz_raw": dz_raw,
        "radial_coeffs": rad_raw.to(device=dev, dtype=dt),
        "rho_raw": rho_raw,
        "exist_logit": torch.tensor(6.0, device=dev, dtype=dt),
    }


def _find_merge_candidates(
    dec: dict[str, torch.Tensor],
    bi: int,
    exist_thresh: float = 0.5,
    max_rho_rel_diff: float = 0.45,
    max_vol_ratio: float = 3.5,
    max_sep_mult: float = 1.05,
) -> list[tuple[float, int, int]]:
    """Return candidate over-split pairs ``(score, i, j)`` sorted closest-first."""
    probs = dec["exist_prob"][bi].detach().cpu()
    rhos = dec["rho"][bi].detach().cpu()
    vols = dec["volume"][bi].detach().cpu()
    ctrs = dec["centroid"][bi].detach().cpu()
    rads = dec["radii"][bi].detach().cpu().mean(dim=(-1, -2))
    z_all = dec["z_all"][bi].detach().cpu()

    active = [k for k in range(probs.shape[0]) if float(probs[k].item()) >= exist_thresh]
    cands: list[tuple[float, int, int]] = []
    for a in range(len(active)):
        for b in range(a + 1, len(active)):
            i, j = active[a], active[b]
            ri, rj = float(rhos[i].item()), float(rhos[j].item())
            if ri * rj <= 0.0:
                continue  # never merge opposite-sign Contact / caprock pairs
            rel_rho = abs(ri - rj) / max(abs(ri), abs(rj), 0.25)
            if rel_rho > max_rho_rel_diff:
                continue  # never merge NestedHalo core into host envelope
            vi, vj = max(1.0, float(vols[i].item())), max(1.0, float(vols[j].item()))
            if max(vi, vj) / min(vi, vj) > max_vol_ratio:
                continue  # protect multi-scale core-in-host pairs
            # Require vertical overlap (or near-contact within 100 m)
            z_ov = min(float(z_all[i, -1].item()), float(z_all[j, -1].item())) - max(float(z_all[i, 0].item()), float(z_all[j, 0].item()))
            if z_ov < -100.0:
                continue
            d_xy = float(torch.hypot(ctrs[i, 0] - ctrs[j, 0], ctrs[i, 1] - ctrs[j, 1]).item())
            r_sum = max(80.0, float(rads[i].item() + rads[j].item()))
            if d_xy > max_sep_mult * r_sum:
                continue
            cands.append((d_xy / r_sum + 0.5 * rel_rho, i, j))
    cands.sort(key=lambda t: t[0])
    return cands


def _slice_state_one(state: AmoebaState, bi: int) -> AmoebaState:
    return AmoebaState(
        center_xy_raw=state.center_xy_raw[bi : bi + 1].detach().clone(),
        slice_drift_xy=state.slice_drift_xy[bi : bi + 1].detach().clone(),
        z_top_raw=state.z_top_raw[bi : bi + 1].detach().clone(),
        dz_raw=state.dz_raw[bi : bi + 1].detach().clone(),
        radial_coeffs=state.radial_coeffs[bi : bi + 1].detach().clone(),
        rho_raw=state.rho_raw[bi : bi + 1].detach().clone(),
        exist_logit=state.exist_logit[bi : bi + 1].detach().clone(),
    )


def occams_merge_and_polish_scene(
    state_1: AmoebaState,
    obs_gz_1: torch.Tensor,
    terrain_1: torch.Tensor,
    stations_1: torch.Tensor,
    cfg: AmoebaConfig,
    prior_vec_1: torch.Tensor | None = None,
    polish_steps: int = 15,
    misfit_tol_rel: float = 0.08,
    misfit_tol_abs: float = 0.010,
    station_chunk: int = 576,
    max_merges: int = 2,
) -> tuple[dict, bool, int]:
    """Run Occam's-razor merge check + Pohanka polish on one single-scene ``AmoebaState``.

    Returns ``(best_polish_dict, did_merge, n_merges_accepted)``.
    """
    dev = obs_gz_1.device
    dt = obs_gz_1.dtype
    faces = build_stacked_prism_faces(cfg.n_slices, cfg.n_angles).to(dev)
    angles, basis = _fourier_basis(cfg.n_angles, cfg.n_harmonics, dtype=dt)
    basis = basis.to(dev)
    pinv = torch.linalg.pinv(basis)
    cos_a, sin_a = torch.cos(angles).to(dev), torch.sin(angles).to(dev)

    obs_f = obs_gz_1.reshape(1, -1)
    obs_rms = torch.sqrt(obs_f.pow(2).mean(dim=1) + 1e-12).clamp_min(0.05)

    def _obs_mis(gz_pred: torch.Tensor) -> float:
        return float((torch.sqrt((gz_pred - obs_f).pow(2).mean(dim=1) + 1e-12) / obs_rms).item())

    # Baseline polished unmerged hypothesis
    with torch.enable_grad():
        cur_pol = polish_amoeba_state(
            state_1, obs_gz_1, terrain_1, stations_1, cfg,
            prior_vec=prior_vec_1, steps=polish_steps, station_chunk=station_chunk, hard_gate=True,
        )
    cur_mis = _obs_mis(cur_pol["gz_pred"])
    n_merges = 0

    for _ in range(max_merges):
        cands = _find_merge_candidates(cur_pol["decoded"], bi=0)
        if not cands:
            break
        _, i, j = cands[0]
        merged_slot = _build_merged_slot_params(cur_pol["decoded"], 0, i, j, cfg, terrain_1, pinv, angles)
        cand_state = cur_pol["state"].detach_clone()
        cand_state.center_xy_raw[0, i] = merged_slot["center_xy_raw"]
        cand_state.slice_drift_xy[0, i] = merged_slot["slice_drift_xy"]
        cand_state.z_top_raw[0, i] = merged_slot["z_top_raw"]
        cand_state.dz_raw[0, i] = merged_slot["dz_raw"]
        cand_state.radial_coeffs[0, i] = merged_slot["radial_coeffs"]
        cand_state.rho_raw[0, i] = merged_slot["rho_raw"]
        cand_state.exist_logit[0, i] = merged_slot["exist_logit"]
        cand_state.exist_logit[0, j] = -20.0  # remove merged sibling slot

        with torch.enable_grad():
            cand_pol = polish_amoeba_state(
                cand_state, obs_gz_1, terrain_1, stations_1, cfg,
                prior_vec=prior_vec_1, steps=polish_steps, station_chunk=station_chunk, hard_gate=True,
            )
        cand_mis = _obs_mis(cand_pol["gz_pred"])

        # Pure physics Occam's-razor acceptance (zero ground truth used!)
        if cand_mis <= max(cur_mis * (1.0 + misfit_tol_rel), cur_mis + misfit_tol_abs):
            cur_pol = cand_pol
            cur_mis = cand_mis
            n_merges += 1
        else:
            break

    return cur_pol, (n_merges > 0), n_merges
