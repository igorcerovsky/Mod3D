"""Spawning-aware multi-step loss for Phase-2 (`p2`) Polyhedral Neural Amoeba.

Extends ``losses_p1.py`` cleanly with two ``p2``-specific mechanisms:
  1. **Alive-masked deep supervision**: final-step Hungarian matching assigns slots ``0..K-1``
     to ground-truth bodies, and earlier steps ``t`` only supervise slots ``pk < k_alive``
     (unborn reserve slots are never penalized before they spawn).
  2. **Missing-body residual salience BCE (``lambda_res_sal``)**: at each spawn checkpoint,
     identifies GT bodies not yet covered by currently active slots and supervises the
     ``24x24`` residual salience map with a CenterNet Gaussian heatmap over *only* those
     missing GT bodies (all zeros when all bodies are covered), teaching ``ResidualSpawnHead``
     to spawn on real missing bodies while ignoring 2D geological background clutter.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .amoeba import AmoebaConfig, AmoebaState, amoeba_batch_smoothness
from .losses_p1 import (
    _pairwise_repulsion_loss,
    _prior_bounds_loss,
    _salience_heatmap_loss,
    hungarian_match_amoebas,
)
from .model_p2 import gaussian_blur_2d


def _missing_body_residual_salience_loss(
    spawn_events: list[dict] | None,
    tok_coords_01: torch.Tensor | None,
    gt_dec: dict[str, torch.Tensor],
    gt_mask: torch.Tensor,
    cfg: AmoebaConfig,
    sigma_m: float = 200.0,
    cover_dist_m: float = 280.0,
) -> torch.Tensor:
    """CenterNet Gaussian BCE supervising ``ResidualSpawnHead`` on currently uncovered GT bodies."""
    if not spawn_events or tok_coords_01 is None:
        return gt_mask.new_zeros(())

    dev = gt_mask.device
    dt = gt_mask.dtype
    b, k_gt = gt_mask.shape
    tok_x = tok_coords_01[..., 0] * cfg.domain_x_m  # (B, N_tok)
    tok_y = tok_coords_01[..., 1] * cfg.domain_y_m
    gt_ctr = gt_dec["centroid"]  # (B, K_gt, 3)
    gt_rho = gt_dec["rho"]       # (B, K_gt)

    loss_acc = gt_mask.new_zeros(())
    for ev in spawn_events:
        res_sal = ev["res_sal_tok"]    # (B, N_tok)
        pre_dec = ev["pre_decoded"]    # decoded dict with k_alive slots

        with torch.no_grad():
            missing_mask = torch.zeros((b, k_gt), device=dev, dtype=dt)
            p_ctr = pre_dec["centroid"]
            p_prob = pre_dec["exist_prob"]
            p_rho = pre_dec["rho"]
            for bi in range(b):
                active_gt = torch.nonzero(gt_mask[bi] > 0.5, as_tuple=False).flatten().tolist()
                if not active_gt:
                    continue
                active_p = torch.nonzero(p_prob[bi] >= 0.35, as_tuple=False).flatten().tolist()
                if not active_p:
                    for gm in active_gt:
                        missing_mask[bi, gm] = 1.0
                    continue
                # A GT body is covered if any active slot is within cover_dist_m with matching density sign
                for gm in active_gt:
                    d3 = torch.linalg.norm(p_ctr[bi, active_p] - gt_ctr[bi, gm].unsqueeze(0), dim=-1)
                    same_sign = (p_rho[bi, active_p] * gt_rho[bi, gm]) > 0.0
                    covered = bool(((d3 < cover_dist_m) & same_sign).any().item())
                    if not covered:
                        missing_mask[bi, gm] = 1.0

        dx = tok_x.unsqueeze(2) - gt_ctr[..., 0].unsqueeze(1)
        dy = tok_y.unsqueeze(2) - gt_ctr[..., 1].unsqueeze(1)
        g = torch.exp(-(dx * dx + dy * dy) / (2.0 * sigma_m * sigma_m))
        g = g * missing_mask.unsqueeze(1)
        tgt = g.amax(dim=-1).clamp(0.0, 1.0)  # (B, N_tok), all 0s when no missing bodies

        bce = F.binary_cross_entropy_with_logits(res_sal, tgt, reduction="none")
        w = 1.0 + 6.0 * tgt
        loss_acc = loss_acc + (bce * w).sum() / w.sum().clamp_min(1.0)

    return loss_acc / float(len(spawn_events))


class PolyhedralAmoebaLossV2(nn.Module):
    """Alive-masked deep-supervised loss + missing-body residual salience BCE for ``p2``."""

    def __init__(
        self,
        cfg: AmoebaConfig,
        lambda_data: float = 2.0,
        lambda_geom: float = 1.5,
        lambda_rho: float = 1.50,
        lambda_exist: float = 1.0,
        lambda_smooth: float = 0.08,
        lambda_repulse: float = 0.70,
        overlap_margin_m: float = 8.0,
        lambda_prior: float = 0.50,
        lambda_salience: float = 1.20,
        lambda_res_sal: float = 1.00,
        lambda_binary: float = 0.0,
        lambda_mono: float = 0.65,
        unmatched_exist_weight: float = 0.5,
        step_decay: float = 0.82,
        seed_step_min_w: float = 0.08,
        spawn_step_min_w: float = 0.06,
    ):
        super().__init__()
        self.cfg = cfg
        self.lambda_data = float(lambda_data)
        self.lambda_geom = float(lambda_geom)
        self.lambda_rho = float(lambda_rho)
        self.lambda_exist = float(lambda_exist)
        self.lambda_smooth = float(lambda_smooth)
        self.lambda_repulse = float(lambda_repulse)
        self.overlap_margin_m = float(overlap_margin_m)
        self.lambda_prior = float(lambda_prior)
        self.lambda_salience = float(lambda_salience)
        self.lambda_res_sal = float(lambda_res_sal)
        self.lambda_binary = float(lambda_binary)
        self.lambda_mono = float(lambda_mono)
        self.unmatched_exist_weight = float(unmatched_exist_weight)
        self.step_decay = float(step_decay)
        self.seed_step_min_w = float(seed_step_min_w)
        self.spawn_step_min_w = float(spawn_step_min_w)

    def _step_loss(
        self,
        state: AmoebaState,
        pred_dec: dict[str, torch.Tensor],
        gz_pred: torch.Tensor,
        clean_gz: torch.Tensor,
        gt_dec: dict[str, torch.Tensor],
        matches: list[tuple[list[int], list[int]]],
        prior_vec: torch.Tensor | None,
        is_final_step: bool = True,
    ) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
        cfg = self.cfg
        dev = gz_pred.device
        dt = gz_pred.dtype
        b, k_alive = pred_dec["rho"].shape
        _, _, h_g, w_g = clean_gz.shape

        clean_flat = clean_gz.reshape(b, -1)
        rms = torch.sqrt(clean_flat.pow(2).mean(dim=1) + 1e-12).clamp_min(0.05)
        diff_g = gz_pred - clean_flat
        rel_l2 = torch.sqrt(diff_g.pow(2).mean(dim=1) + 1e-12) / rms
        rel_l1 = diff_g.abs().mean(dim=1) / rms
        # Explicit long-wavelength Pohanka residual loss so regional/body-scale error is crushed first
        diff_lw = gaussian_blur_2d(diff_g.reshape(b, 1, h_g, w_g), sigma=1.35).reshape(b, -1)
        clean_lw = gaussian_blur_2d(clean_gz, sigma=1.35).reshape(b, -1)
        rms_lw = torch.sqrt(clean_lw.pow(2).mean(dim=1) + 1e-12).clamp_min(0.05)
        rel_lw_l2 = torch.sqrt(diff_lw.pow(2).mean(dim=1) + 1e-12) / rms_lw
        l_data = (rel_l2 + 0.55 * rel_lw_l2 + 0.35 * rel_l1).mean()

        exist_tgt = torch.zeros((b, k_alive), device=dev, dtype=dt)
        exist_w = torch.full((b, k_alive), self.unmatched_exist_weight, device=dev, dtype=dt)
        matched_mask = torch.zeros((b, k_alive), device=dev, dtype=dt)

        l_rho_sum = gz_pred.new_zeros(())
        l_geom_sum = gz_pred.new_zeros(())
        n_matched = 0

        for bi, (p_idx, g_idx) in enumerate(matches):
            for pk, gm in zip(p_idx, g_idx):
                if pk >= k_alive:
                    # Slot not yet spawned at this step — skip cleanly
                    continue
                exist_tgt[bi, pk] = 1.0
                exist_w[bi, pk] = 1.0
                matched_mask[bi, pk] = 1.0
                n_matched += 1

                l_rho_sum = l_rho_sum + F.smooth_l1_loss(pred_dec["rho"][bi, pk], gt_dec["rho"][bi, gm], beta=0.15)
                c_err = F.smooth_l1_loss(pred_dec["centroid"][bi, pk] / 500.0, gt_dec["centroid"][bi, gm] / 500.0, beta=0.10)
                z_err = F.smooth_l1_loss(pred_dec["z_all"][bi, pk] / 400.0, gt_dec["z_all"][bi, gm] / 400.0, beta=0.10)
                xy_err = F.smooth_l1_loss(pred_dec["xy"][bi, pk] / 500.0, gt_dec["xy"][bi, gm] / 500.0, beta=0.10)
                rad_err = F.smooth_l1_loss(pred_dec["radii"][bi, pk] / 250.0, gt_dec["radii"][bi, gm] / 250.0, beta=0.10)
                vol_err = (
                    torch.log(pred_dec["volume"][bi, pk].clamp_min(1e4))
                    - torch.log(gt_dec["volume"][bi, gm].clamp_min(1e4))
                ).abs()
                l_geom_sum = l_geom_sum + (1.2 * c_err + 0.9 * z_err + 0.8 * xy_err + 1.0 * rad_err + 0.35 * vol_err)

        bce_raw = F.binary_cross_entropy_with_logits(pred_dec["exist_logit"], exist_tgt, reduction="none")
        l_exist = (bce_raw * exist_w).sum() / exist_w.sum().clamp_min(1.0)
        denom_m = max(1, n_matched)
        l_rho = l_rho_sum / denom_m
        l_geom = l_geom_sum / denom_m

        t_shift = pred_dec.get("terrain_shift")
        l_tshift = (t_shift * matched_mask.clamp_min(0.15)).mean() * 0.025 if t_shift is not None else gz_pred.new_zeros(())
        l_smooth = amoeba_batch_smoothness(state, cfg, weights_bk=matched_mask.clamp_min(0.15)) + l_tshift
        l_rep = _pairwise_repulsion_loss(pred_dec, cfg=cfg, margin_m=self.overlap_margin_m)
        l_prior = _prior_bounds_loss(pred_dec, prior_vec)
        p_ex = pred_dec["exist_prob"]
        l_bin = (p_ex * (1.0 - p_ex)).mean() if is_final_step else gz_pred.new_zeros(())

        w_data = self.lambda_data * l_data
        w_geom = self.lambda_geom * l_geom
        w_rho = self.lambda_rho * l_rho
        w_exist = self.lambda_exist * l_exist
        w_smooth = self.lambda_smooth * l_smooth
        w_rep = self.lambda_repulse * l_rep
        w_prior = self.lambda_prior * l_prior
        w_bin = self.lambda_binary * l_bin
        total = w_data + w_geom + w_rho + w_exist + w_smooth + w_rep + w_prior + w_bin
        stats = {
            "total": float(total.detach().item()),
            "data": float(rel_l2.mean().detach().item()),
            "geom": float(l_geom.detach().item()),
            "rho": float(l_rho.detach().item()),
            "exist": float(l_exist.detach().item()),
            "smooth": float(l_smooth.detach().item()),
            "repulse": float(l_rep.detach().item()),
            "prior": float(l_prior.detach().item()),
            "binary": float(l_bin.detach().item()),
            "w_data": float(w_data.detach().item()),
            "w_geom": float(w_geom.detach().item()),
            "w_rho": float(w_rho.detach().item()),
            "w_exist": float(w_exist.detach().item()),
            "w_smooth": float(w_smooth.detach().item()),
            "w_repulse": float(w_rep.detach().item()),
            "w_prior": float(w_prior.detach().item()),
            "w_binary": float(w_bin.detach().item()),
        }
        return total, stats, rel_l2.mean()

    def forward(
        self,
        trajectory: list[dict],
        clean_gz: torch.Tensor,
        gt_dec: dict[str, torch.Tensor],
        gt_mask: torch.Tensor,
        prior_vec: torch.Tensor | None = None,
        salience_tok: torch.Tensor | None = None,
        tok_coords_01: torch.Tensor | None = None,
        spawn_events: list[dict] | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        n_steps = len(trajectory)
        matches = hungarian_match_amoebas(trajectory[-1]["decoded"], gt_dec, gt_mask, self.cfg)

        # Horizon-invariant step weighting: slow geometric decay + explicit supervision floors on
        # t=0 (SeedInitHeadV2) and post-spawn steps (ResidualSpawnHead) so long horizons T=7..11
        # never starve early anchors or spawned slots.
        raw_w = [self.step_decay ** (n_steps - 1 - t) for t in range(n_steps)]
        w_sum = sum(raw_w)
        step_weights = [w / w_sum for w in raw_w]
        if n_steps >= 2:
            step_weights[0] = max(step_weights[0], self.seed_step_min_w)
            if spawn_events:
                for ev in spawn_events:
                    t_sp = int(ev.get("before_step", -1))
                    if 0 < t_sp < n_steps:
                        step_weights[t_sp] = max(step_weights[t_sp], self.spawn_step_min_w)
            sw_norm = sum(step_weights)
            step_weights = [w / sw_norm for w in step_weights]

        total_loss = clean_gz.new_zeros(())
        step_misfits: list[float] = []
        step_rel_tensors: list[torch.Tensor] = []
        final_stats: dict[str, float] = {}
        wcomp_keys = ("w_data", "w_geom", "w_rho", "w_exist", "w_smooth", "w_repulse", "w_prior", "w_binary")
        wcomp_acc = {k: 0.0 for k in wcomp_keys}

        for t, (rec, wt) in enumerate(zip(trajectory, step_weights)):
            lt, st, rel_t = self._step_loss(
                rec["state"], rec["decoded"], rec["gz_pred"],
                clean_gz, gt_dec, matches, prior_vec,
                is_final_step=(t == n_steps - 1),
            )
            total_loss = total_loss + wt * lt
            step_misfits.append(st["data"])
            step_rel_tensors.append(rel_t)
            for wk in wcomp_keys:
                wcomp_acc[wk] += wt * st[wk]
            if t == n_steps - 1:
                final_stats = dict(st)

        l_mono = clean_gz.new_zeros(())
        for t in range(1, n_steps):
            l_mono = l_mono + F.relu(step_rel_tensors[t] - step_rel_tensors[t - 1])

        l_sal = _salience_heatmap_loss(salience_tok, tok_coords_01, gt_dec, gt_mask, self.cfg, sigma_m=200.0)
        l_res_sal = _missing_body_residual_salience_loss(spawn_events, tok_coords_01, gt_dec, gt_mask, self.cfg)
        w_sal = self.lambda_salience * l_sal + self.lambda_res_sal * l_res_sal
        w_mono = self.lambda_mono * l_mono
        total_loss = total_loss + w_sal + w_mono

        final_stats["salience"] = float(l_sal.detach().item())
        final_stats["res_salience"] = float(l_res_sal.detach().item())
        final_stats["mono"] = float(l_mono.detach().item())
        for wk, wv in wcomp_acc.items():
            final_stats[wk] = wv
        final_stats["w_salience"] = float(w_sal.detach().item())
        final_stats["w_mono"] = float(w_mono.detach().item())
        final_stats["loss_total"] = float(total_loss.detach().item())
        for t, m_val in enumerate(step_misfits):
            final_stats[f"misfit_t{t}"] = m_val
        final_stats["misfit_drop"] = step_misfits[0] - step_misfits[-1]
        return total_loss, final_stats
