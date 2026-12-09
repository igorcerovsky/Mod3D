"""Decoupled v12 physical resolvability filters for synthetic training scenes."""

from __future__ import annotations

import math
import numpy as np


def max_resolvable_gap_cells(rx: float, ry: float, rz: float, dx: float, dz: float,
                             max_depth_over_r: float = 2.6) -> float:
    """Upper bound on burial gap [layers] so a primitive of semi-axes (rx, ry, rz) stays resolvable."""
    r_eq_m = ((float(rx) * float(dx)) * (float(ry) * float(dx)) * (float(rz) * float(dz))) ** (1.0 / 3.0)
    return max(0.8, (float(max_depth_over_r) * r_eq_m - float(rz) * float(dz)) / max(float(dz), 1.0))


def enforce_physical_resolvability_v12(
    rho: np.ndarray,
    unit_id: np.ndarray,
    t: np.ndarray,
    clr_map: np.ndarray,
    dz: float,
    dx: float,
    finalize_fn,
    min_r_over_d: float = 0.30,
    min_rel_g: float = 0.08,
    min_voxels: int = 27,
):
    """Prune physically unresolvable units (too small/deep or buried below dominant signal).

    Uses potential-field resolution geometry: equivalent sphere radius
    ``R_eq = (3 * V / (4*pi))^(1/3)`` must satisfy ``R_eq / d_obs >= min_r_over_d``
    relative to true draped observation height ``z_obs = t - clr_map``, and multi-body
    secondary units must carry at least ``min_rel_g`` of the scene's peak Bouguer proxy.
    """
    pos_uids = np.unique(unit_id[unit_id > 0])
    if pos_uids.size == 0:
        return rho, unit_id, False

    vox_vol = float(dx) * float(dx) * float(dz)
    z_obs = t - clr_map
    info = []
    max_g = 0.0
    for u in pos_uids:
        kz, kx, ky = np.nonzero(unit_id == u)
        nv = int(kz.size)
        if nv == 0:
            continue
        vol = nv * vox_vol
        r_eq = (3.0 * vol / (4.0 * math.pi)) ** (1.0 / 3.0)
        z_ctr_rel = (kz.astype(np.float32) + 0.5) * float(dz) - z_obs[kx, ky]
        d_obs = max(float(dx), float(np.mean(z_ctr_rel)))
        r_over_d = r_eq / d_obs
        mean_abs_rho = float(np.mean(np.abs(rho[kz, kx, ky])))
        g_est = mean_abs_rho * vol / (d_obs * d_obs)
        max_g = max(max_g, g_est)
        info.append((int(u), nv, r_over_d, g_est))

    keep = {
        u for u, nv, r_over_d, g_est in info
        if nv >= int(min_voxels)
        and r_over_d >= float(min_r_over_d)
        and (max_g <= 0.0 or g_est >= float(min_rel_g) * max_g)
    }
    if not keep:
        return rho, unit_id, False
    if len(keep) < len(info):
        keep_mask = np.isin(unit_id, list(keep))
        rho = np.where(keep_mask, rho, 0.0).astype(np.float32)
        unit_id = np.where(keep_mask, unit_id, 0).astype(np.int32)
        rho, unit_id = finalize_fn(rho, unit_id, t, dz)
    return rho, unit_id, True


def cap_stacked_nuisance_rms(
    noisy: "torch.Tensor",
    clean_aligned: "torch.Tensor",
    valid_mask: "torch.Tensor",
    max_rel_rms: float = 0.22,
) -> "torch.Tensor":
    """Soft-cap per-sample stacked nuisance RMS on valid stations relative to aligned clean signal RMS.

    Leaves normal scenes (``err_rms <= max_rel_rms * sig_rms``) bit-identical while taming extreme
    stacked-nuisance outliers (e.g. simultaneous correlated blobs + bowl + drift + clutter) so
    deep-body difference fields are never drowned by 40-60% RMS corruption.
    """
    if float(max_rel_rms) <= 0.0:
        return noisy
    err = noisy - clean_aligned
    vm = valid_mask
    vm_sum = vm.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1.0)
    sig_rms = ((clean_aligned * clean_aligned * vm).sum(dim=(1, 2, 3), keepdim=True) / vm_sum).sqrt().clamp_min(1e-5)
    err_rms = ((err * err * vm).sum(dim=(1, 2, 3), keepdim=True) / vm_sum).sqrt().clamp_min(1e-8)
    cap = float(max_rel_rms) * sig_rms
    scale = (cap / err_rms).clamp(max=1.0)
    return clean_aligned + scale * err


def compute_clean_pair_count(
    batch_size: int,
    step_idx: int,
    clean_pair_frac: float,
) -> tuple[int, bool]:
    """Deterministic Option-B schedule for paired ``(noisy_i, clean_i)`` slots in a micro-batch.

    Returns ``(n_pairs, replace_single)`` so the exact target ``clean_pair_frac`` (default ``0.25``)
    is achieved across optimizer steps for any ``batch_size``:
      * ``B=2, frac=0.25`` -> alternates 0 and 1 pair/micro-batch (2 clean + 6 noisy = 6 unique / 8 slots).
      * ``B=4, frac=0.25`` -> 1 pair every micro-batch (1 clean + 3 noisy = 3 unique / 4 slots).
      * ``B=1, frac=0.25`` -> unpaired clean fallback every 4th micro-batch.
    """
    frac = max(0.0, min(0.5, float(clean_pair_frac)))
    if frac <= 0.0 or batch_size <= 0:
        return 0, False
    idx = max(1, int(step_idx))
    if batch_size == 1:
        hit = math.floor(idx * frac + 1e-9) - math.floor((idx - 1) * frac + 1e-9)
        return 0, (hit > 0)
    rate = min(float(batch_size // 2), float(batch_size) * frac)
    n_pairs = int(math.floor(idx * rate + 1e-9) - math.floor((idx - 1) * rate + 1e-9))
    n_pairs = max(0, min(batch_size // 2, n_pairs))
    return n_pairs, False
