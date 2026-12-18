"""Decoupled v13 Pohanka FTG forward data-misfit loss."""

from __future__ import annotations

import torch


def compute_v13_ftg_data_loss(
    m_pred: torch.Tensor,
    m_true: torch.Tensor,
    ftg_clean: torch.Tensor,
    z_obs_ftg: torch.Tensor,
    valid_ftg: torch.Tensor | None,
    ftg_forward_op,
    level_stride: int = 2,
) -> torch.Tensor:
    """Modality-masked robust relative RMSE loss across all 5 Pohanka FTG tensor components.

    Evaluates ``G_ftg(m_pred - m_true)`` via the exact draped Pohanka FFT operator and weights:
      * 0.45 ``g_zz`` (regional-rejection vertical gradient anchor)
      * 0.35 ``(g_xz, g_yz)`` (horizontal contact / edge gradients)
      * 0.20 ``(g_uv, g_xy)`` (Falcon differential & cross curvatures)
    Masked per-sample by FTG presence so ``gz``-only scenes contribute exact 0.0.
    """
    zero = torch.zeros((), device=m_pred.device, dtype=m_pred.dtype)
    if ftg_forward_op is None or ftg_clean is None or z_obs_ftg is None:
        return zero

    b = m_pred.shape[0]
    if valid_ftg is not None:
        has_ftg = (valid_ftg.float().mean(dim=(1, 2, 3)) > 0.05).float()
        if float(has_ftg.sum().item()) <= 0.0:
            return zero
    else:
        has_ftg = torch.ones((b,), device=m_pred.device, dtype=torch.float32)

    try:
        d_err = ftg_forward_op(m_pred - m_true, z_obs_ftg, level_stride=level_stride)
    except TypeError:
        d_err = ftg_forward_op(m_pred, z_obs_ftg) - ftg_clean

    d_err = d_err.float()
    d_ref = ftg_clean.float()

    def _rel_rmse(e_sub: torch.Tensor, r_sub: torch.Tensor) -> torch.Tensor:
        num = (e_sub * e_sub).flatten(1).sum(1)
        den = (r_sub * r_sub).flatten(1).sum(1).clamp_min(1e-6)
        return (torch.sqrt(num / den + 1e-6) - 1e-3).clamp_min(0.0)

    r_zz = _rel_rmse(d_err[:, 0:1], d_ref[:, 0:1])
    r_xz_yz = _rel_rmse(d_err[:, 1:3], d_ref[:, 1:3])
    r_uv_xy = _rel_rmse(d_err[:, 3:5], d_ref[:, 3:5])
    r_comb = 0.45 * r_zz + 0.35 * r_xz_yz + 0.20 * r_uv_xy
    per_sample = 2.0 * torch.log1p(0.5 * r_comb)
    return (per_sample * has_ftg).sum() / has_ftg.sum().clamp_min(1.0)
