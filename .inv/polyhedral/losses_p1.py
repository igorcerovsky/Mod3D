"""Hungarian set-matching and multi-step Pohanka amoeba loss for Phase-1 (`p1`)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from .amoeba import AmoebaConfig, AmoebaState, amoeba_batch_smoothness

PRIOR_RHO_SCALE = 2.67


@torch.no_grad()
def hungarian_match_amoebas(
    pred_dec: dict[str, torch.Tensor],
    gt_dec: dict[str, torch.Tensor],
    gt_mask: torch.Tensor,
    cfg: AmoebaConfig,
) -> list[tuple[list[int], list[int]]]:
    """Bipartite matching between ``K`` predicted slots and active ground-truth bodies per scene.

    Uses combined 3D centroid distance + density difference + slice-radius error + existence score.
    Returns a list of length ``B`` of ``(pred_indices, gt_indices)`` pairs.
    """
    b, k_pred = pred_dec["rho"].shape
    matches: list[tuple[list[int], list[int]]] = []
    pos_scale = max(1.0, 0.25 * cfg.domain_x_m)  # ~800 m

    for bi in range(b):
        active_gt = torch.nonzero(gt_mask[bi] > 0.5, as_tuple=False).flatten().tolist()
        if not active_gt:
            matches.append(([], []))
            continue
        p_ctr = pred_dec["centroid"][bi]                     # (K, 3)
        g_ctr = gt_dec["centroid"][bi, active_gt]            # (M, 3)
        c_pos = torch.cdist(p_ctr, g_ctr, p=2) / pos_scale   # (K, M)

        p_rho = pred_dec["rho"][bi].unsqueeze(1)             # (K, 1)
        g_rho = gt_dec["rho"][bi, active_gt].unsqueeze(0)    # (1, M)
        c_rho = (p_rho - g_rho).abs() / 1.5

        p_r = pred_dec["radii"][bi].mean(dim=(-1, -2)).unsqueeze(1)
        g_r = gt_dec["radii"][bi, active_gt].mean(dim=(-1, -2)).unsqueeze(0)
        c_rad = (p_r - g_r).abs() / 250.0

        p_prob = pred_dec["exist_prob"][bi].unsqueeze(1)
        cost = (2.2 * c_pos + 1.1 * c_rho + 0.5 * c_rad - 0.35 * p_prob).detach().cpu().numpy()
        row_ind, col_ind = linear_sum_assignment(cost)
        matches.append((row_ind.tolist(), [active_gt[c] for c in col_ind.tolist()]))
    return matches


def _pairwise_repulsion_loss(pred_dec: dict[str, torch.Tensor], min_sep_m: float = 220.0) -> torch.Tensor:
    """Volume-aware soft repulsion preventing duplicate active slots from collapsing onto one body.

    Weights repulsion by ``exp(-|log(V_i / V_j)|)`` so identical-scale duplicate clones still
    strongly repel, while genuinely nested core-in-host envelopes (``V_host / V_core >= 4x``)
    and abutting zero-gap contacts coexist naturally.
    """
    ctr = pred_dec["centroid"]       # (B, K, 3)
    prob = pred_dec["exist_prob"]    # (B, K)
    vol = pred_dec["volume"].clamp_min(1e4)  # (B, K)
    b, k, _ = ctr.shape
    if k < 2:
        return ctr.new_zeros(())
    diff = ctr.unsqueeze(2) - ctr.unsqueeze(1)  # (B, K, K, 3)
    dist = torch.sqrt((diff * diff).sum(dim=-1) + 1e-4)  # (B, K, K)
    log_v = torch.log(vol)
    vol_sim = torch.exp(-(log_v.unsqueeze(2) - log_v.unsqueeze(1)).abs())  # (B, K, K) in (0, 1]
    eye = torch.eye(k, device=ctr.device, dtype=torch.bool).unsqueeze(0)
    pair_w = (prob.unsqueeze(2) * prob.unsqueeze(1)).masked_fill(eye, 0.0)
    viol = F.relu(1.0 - dist / min_sep_m).pow(2) * vol_sim
    return (viol * pair_w).sum() / pair_w.sum().clamp_min(1.0)


def _prior_bounds_loss(
    pred_dec: dict[str, torch.Tensor],
    prior_vec: torch.Tensor | None,
) -> torch.Tensor:
    """Penalize active predicted bodies whose constant density violates user ``[rho_min, rho_max]``."""
    if prior_vec is None:
        return pred_dec["rho"].new_zeros(())
    has_b = (prior_vec[:, 0] > 0.5).to(pred_dec["rho"].dtype)  # (B,)
    if float(has_b.sum().item()) <= 0.0:
        return pred_dec["rho"].new_zeros(())
    lo = (prior_vec[:, 1] * PRIOR_RHO_SCALE).unsqueeze(1)  # (B, 1)
    hi = (prior_vec[:, 2] * PRIOR_RHO_SCALE).unsqueeze(1)  # (B, 1)
    rho = pred_dec["rho"]          # (B, K)
    prob = pred_dec["exist_prob"]  # (B, K)
    viol = (F.relu(lo - rho) + F.relu(rho - hi)) * prob
    per_b = viol.sum(dim=1) / prob.sum(dim=1).clamp_min(0.5)
    return (per_b * has_b).sum() / has_b.sum().clamp_min(1.0)


def _salience_heatmap_loss(
    salience_tok: torch.Tensor | None,
    tok_coords_01: torch.Tensor | None,
    gt_dec: dict[str, torch.Tensor],
    gt_mask: torch.Tensor,
    cfg: AmoebaConfig,
    sigma_m: float = 260.0,
) -> torch.Tensor:
    """CenterNet-style Gaussian heatmap BCE supervising 2D anomaly anchor salience."""
    if salience_tok is None or tok_coords_01 is None:
        return gt_mask.new_zeros(())
    b, n_tok = salience_tok.shape
    tok_x = tok_coords_01[..., 0] * cfg.domain_x_m  # (B, N_tok)
    tok_y = tok_coords_01[..., 1] * cfg.domain_y_m  # (B, N_tok)
    gt_cx = gt_dec["centroid"][..., 0]              # (B, K_gt)
    gt_cy = gt_dec["centroid"][..., 1]              # (B, K_gt)

    dx = tok_x.unsqueeze(2) - gt_cx.unsqueeze(1)    # (B, N_tok, K_gt)
    dy = tok_y.unsqueeze(2) - gt_cy.unsqueeze(1)
    g = torch.exp(-(dx * dx + dy * dy) / (2.0 * sigma_m * sigma_m))
    g = g * (gt_mask > 0.5).to(g.dtype).unsqueeze(1)
    tgt = g.amax(dim=-1).clamp(0.0, 1.0)            # (B, N_tok)

    bce = F.binary_cross_entropy_with_logits(salience_tok, tgt, reduction="none")
    # Up-weight positive anomaly peaks so sparse bodies are never drowned out by background cells
    w = 1.0 + 6.0 * tgt
    return (bce * w).sum() / w.sum().clamp_min(1.0)


class PolyhedralAmoebaLoss(nn.Module):
    """Multi-step deep-supervised loss for ``p1`` Polyhedral Neural Amoeba training.

    Supervises every amoeba evolution step ``t = 0 .. T`` with increasing weights so the
    amoeba reliably grows/shrinks to kill the exact analytical Pohanka gravity residual while
    recovering matched 3D polyhedral geometry and constant body density.
    """

    def __init__(
        self,
        cfg: AmoebaConfig,
        lambda_data: float = 2.0,
        lambda_geom: float = 1.5,
        lambda_rho: float = 1.0,
        lambda_exist: float = 1.0,
        lambda_smooth: float = 0.08,
        lambda_repulse: float = 0.25,
        lambda_prior: float = 0.50,
        lambda_salience: float = 1.20,
        lambda_binary: float = 0.0,
        lambda_mono: float = 0.35,
        unmatched_exist_weight: float = 0.5,
    ):
        super().__init__()
        self.cfg = cfg
        self.lambda_data = float(lambda_data)
        self.lambda_geom = float(lambda_geom)
        self.lambda_rho = float(lambda_rho)
        self.lambda_exist = float(lambda_exist)
        self.lambda_smooth = float(lambda_smooth)
        self.lambda_repulse = float(lambda_repulse)
        self.lambda_prior = float(lambda_prior)
        self.lambda_salience = float(lambda_salience)
        # Penalty on in-between existence probabilities p(1-p). Physics uses rho * p during training,
        # while exported/rasterized bodies are hard-gated at p >= 0.5; ramping this up late in training
        # removes "phantom" partial slots that absorb residual and closes that train/export gap.
        self.lambda_binary = float(lambda_binary)
        self.lambda_mono = float(lambda_mono)
        self.unmatched_exist_weight = float(unmatched_exist_weight)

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
        b, k_pred = pred_dec["rho"].shape

        # 1. Analytical Pohanka gravity data misfit (smooth sqrt(x + eps) relative L2 + L1)
        clean_flat = clean_gz.reshape(b, -1)
        rms = torch.sqrt(clean_flat.pow(2).mean(dim=1) + 1e-12).clamp_min(0.05)  # (B,)
        diff_g = gz_pred - clean_flat
        rel_l2 = torch.sqrt(diff_g.pow(2).mean(dim=1) + 1e-12) / rms
        rel_l1 = diff_g.abs().mean(dim=1) / rms
        l_data = (rel_l2 + 0.35 * rel_l1).mean()

        # 2. Existence BCE + matched geometry & density losses
        exist_tgt = torch.zeros((b, k_pred), device=dev, dtype=dt)
        exist_w = torch.full((b, k_pred), self.unmatched_exist_weight, device=dev, dtype=dt)
        matched_mask = torch.zeros((b, k_pred), device=dev, dtype=dt)

        l_rho_sum = gz_pred.new_zeros(())
        l_geom_sum = gz_pred.new_zeros(())
        n_matched = 0

        for bi, (p_idx, g_idx) in enumerate(matches):
            for pk, gm in zip(p_idx, g_idx):
                exist_tgt[bi, pk] = 1.0
                exist_w[bi, pk] = 1.0
                matched_mask[bi, pk] = 1.0
                n_matched += 1

                # Density loss (Smooth L1 in g/cm^3)
                l_rho_sum = l_rho_sum + F.smooth_l1_loss(pred_dec["rho"][bi, pk], gt_dec["rho"][bi, gm], beta=0.15)

                # Geometry loss: 3D centroid + slice depths + slice XY centers + contour radii + log volume
                c_err = F.smooth_l1_loss(
                    pred_dec["centroid"][bi, pk] / 500.0,
                    gt_dec["centroid"][bi, gm] / 500.0,
                    beta=0.10,
                )
                z_err = F.smooth_l1_loss(
                    pred_dec["z_all"][bi, pk] / 400.0,
                    gt_dec["z_all"][bi, gm] / 400.0,
                    beta=0.10,
                )
                xy_err = F.smooth_l1_loss(
                    pred_dec["xy"][bi, pk] / 500.0,
                    gt_dec["xy"][bi, gm] / 500.0,
                    beta=0.10,
                )
                rad_err = F.smooth_l1_loss(
                    pred_dec["radii"][bi, pk] / 250.0,
                    gt_dec["radii"][bi, gm] / 250.0,
                    beta=0.10,
                )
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

        # Gentle restoring gradient when terrain_shift > 0 so z_top_raw never freezes against relief
        t_shift = pred_dec.get("terrain_shift")
        l_tshift = (t_shift * matched_mask.clamp_min(0.15)).mean() * 0.025 if t_shift is not None else gz_pred.new_zeros(())
        l_smooth = amoeba_batch_smoothness(state, cfg, weights_bk=matched_mask.clamp_min(0.15)) + l_tshift
        l_rep = _pairwise_repulsion_loss(pred_dec)
        l_prior = _prior_bounds_loss(pred_dec, prior_vec)
        p_ex = pred_dec["exist_prob"]
        # Apply p(1-p) binarization only at the final exported step T (not uncertain t=0 seeds)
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
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Compute deep-supervised loss across all amoeba steps ``t = 0 .. T``."""
        n_steps = len(trajectory)
        # Match on final step T so every amoeba consistently tracks its assigned target through growth
        matches = hungarian_match_amoebas(trajectory[-1]["decoded"], gt_dec, gt_mask, self.cfg)

        # Geometrically increasing step weights (emphasizing final converged shape while guiding early growth)
        raw_w = [0.60 ** (n_steps - 1 - t) for t in range(n_steps)]
        w_sum = sum(raw_w)
        step_weights = [w / w_sum for w in raw_w]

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

        # Penalize any step t where Pohanka misfit worsens relative to step t-1 (prevents late-step overshoot)
        l_mono = clean_gz.new_zeros(())
        for t in range(1, n_steps):
            l_mono = l_mono + F.relu(step_rel_tensors[t] - step_rel_tensors[t - 1])

        l_sal = _salience_heatmap_loss(salience_tok, tok_coords_01, gt_dec, gt_mask, self.cfg)
        w_sal = self.lambda_salience * l_sal
        w_mono = self.lambda_mono * l_mono
        total_loss = total_loss + w_sal + w_mono
        final_stats["salience"] = float(l_sal.detach().item())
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
