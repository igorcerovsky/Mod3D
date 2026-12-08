"""Decoupled v12 extent-normalized per-unit IoU loss & IoU-first supervision weights."""

from __future__ import annotations

import torch


def augment_unit_zones_with_far_bg(
    grp_zone: torch.Tensor,
    d3: torch.Tensor,
    sub_mask: torch.Tensor,
    present_u: torch.Tensor,
) -> torch.Tensor:
    """Attribute far background FP proportionally (1 / U_present) to every active unit.

    Ensures far-field hallucinations penalize each unit relative to its own voxel extent.
    """
    u_cnt = present_u.sum(dim=1).clamp_min(1.0).view(-1, 1, 1, 1, 1)
    far_bg = (1.0 - d3).clamp_min(0.0) * sub_mask
    return grp_zone + (far_bg / u_cnt) * present_u.view(present_u.shape[0], present_u.shape[1], 1, 1, 1)


def combine_extent_normalized_unit_iou(
    u_tver: torch.Tensor,
    u_iso: torch.Tensor,
    present_u: torch.Tensor,
) -> torch.Tensor:
    """Aggregate per-unit extent-normalized IoU equally across all present geological units.

    Each unit ``u`` is normalized strictly by its own voxel extent ``|T_u|``, so a 10-voxel
    error on a 100-voxel body incurs ~9x higher loss than a 10-voxel error on a 1000-voxel
    body, and large bodies produce cleanly normalized ``[0, 1]`` IoU regardless of volume.
    """
    u_comb = (0.35 * u_tver + 0.65 * u_iso) * present_u
    return (u_comb.sum(1) / present_u.sum(1).clamp_min(1.0)).mean()


def combine_v12_supervision_loss(
    l_fg: torch.Tensor,
    l_rel_l1: torch.Tensor,
    l_iou_comb: torch.Tensor,
    l_grad: torch.Tensor,
    l_band: torch.Tensor,
    l_amp_cons: torch.Tensor,
    l_halo: torch.Tensor,
    l_mgs: torch.Tensor,
    eff_lambda_amp: float,
    pw_s: float,
    mt_s: float,
) -> torch.Tensor:
    """IoU-first v12 supervision blend elevating per-unit normalized IoU & amplitude recovery."""
    return (
        mt_s * (
            0.18 * (pw_s * (l_fg + l_rel_l1))
            + 0.36 * l_iou_comb
            + 0.21 * l_grad
            + 0.12 * l_band
            + eff_lambda_amp * l_amp_cons
        )
        + l_halo
        + l_mgs
    )
