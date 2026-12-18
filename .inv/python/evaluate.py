"""Validation metrics for isolated-body gravity inversion (network or C++ solver output).

  * l1_rel           mean |m_pred - m_true| / max|m_true|            (zero model: ~body fraction)
  * body_l1_rel      same, restricted to true body cells             (zero model: ~1.0)
  * data_rel_misfit  ||G m_pred - d|| / ||d||                        (0 perfect, 1 zero model)
  * iou              smooth Jaccard IoU with support transition centered at 0.5 * ref
  * centroid_dz      |depth centroid of |m|: pred - true|            [m]
  * amp_ratio        sum(m_pred * sign(m_true) over body cells) / sum|m_true|  (1 == right mass)
  * halo_opp         opposite-sign compensating halo mass / (||m_pred||_1 + ||m_true||_1) in [0, 1]

CLI: python evaluate.py --checkpoint checkpoints/best_swin3d.pt --samples 64
"""

import argparse

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, label

from dataset import align_pred_field_to_obs_detrend, apply_mod3d_detrend
from losses import _dilate3d, _gap_saddle_mask
from vol3d_io import write_vol3d_sidecars


@torch.no_grad()
def project_amplitude(pred, d_obs, z_obs, forward_op, bounds=(0.25, 4.0)):
    """1-step optimal linear least-squares amplitude projection: alpha* = <G pred, d_obs> / ||G pred||^2."""
    dp = forward_op(pred, z_obs)
    num = (dp * d_obs).flatten(1).sum(1)
    den = (dp * dp).flatten(1).sum(1)
    alpha = torch.where(den > 1e-9, (num / den.clamp_min(1e-9)).clamp(*bounds), torch.ones_like(den))
    return pred * alpha.view(-1, 1, 1, 1, 1)


def _centroid_depth(m, dz, thresh_frac=0.20):
    a = m.abs()
    amax = float(a.max())
    if amax < 1e-6:
        return float("nan")
    mask = (a >= thresh_frac * amax).float()
    w = (a * mask).sum(dim=(-2, -1))
    z = (torch.arange(m.shape[-3], device=m.device, dtype=m.dtype) + 0.5) * dz
    tot = w.sum()
    return float((w * z).sum() / tot) if tot > 0 else float("nan")


def _sample_centroid_and_keel(p, t, dz, uid=None):
    """Mass-weighted per-component (or ``unit_id``) 3D Voronoi depth centroid & keel metrics.

    Returns ``(abs_dz, signed_dz, keel_mass_ratio)`` where:
      - ``abs_dz`` / ``signed_dz`` are mass-weighted across all geological units (negative
        ``signed_dz`` = predicted too shallow, positive = too deep; never drops weak units).
      - ``keel_mass_ratio`` measures predicted same-sign mass inside each unit's *own* deep half
        (``z >= zt_unit``), preventing ``vertical_stack`` scenes from mixing shallow/deep centroids.
    """
    comps = []
    if uid is not None:
        u_max = int(uid.max().item())
        for u in range(1, u_max + 1):
            bm = (uid == u) & (t != 0)
            if int(bm.sum().item()) == 0:
                continue
            v_mean = float(t[bm].mean().item())
            sgn = 1.0 if v_mean >= 0.0 else -1.0
            mass_u = float(t[bm].abs().sum().item())
            comps.append((sgn, bm, mass_u))
        if len(comps) > 1:
            t_np_comps = [bm.detach().cpu().numpy() for _, bm, _ in comps]
        else:
            t_np_comps = None
    else:
        t_np = t.detach().cpu().numpy()
        vals = [float(v) for v in np.unique(t_np) if v != 0.0]
        if not vals:
            return float("nan"), float("nan"), float("nan")
        t_np_comps = []
        for v in vals:
            lbl, n_c = label(t_np == v)
            for cid in range(1, n_c + 1):
                c_np = lbl == cid
                comps.append((v, c_np, float(np.count_nonzero(c_np)) * abs(v)))
                t_np_comps.append(c_np)

    if not comps:
        return float("nan"), float("nan"), float("nan")

    has_pred = float(p.abs().max()) >= 1e-6
    z_idx = (torch.arange(t.shape[0], device=t.device, dtype=t.dtype) + 0.5) * dz

    # Partition same-sign space by 3D Voronoi cells so nested or stacked bodies don't interfere
    voronoi = [None] * len(comps)
    if has_pred:
        for sgn in (1.0, -1.0):
            idxs = [k for k, (v, _, _) in enumerate(comps) if v * sgn > 0.0]
            if len(idxs) > 1:
                dists = np.stack([distance_transform_edt(~t_np_comps[k]) for k in idxs], axis=0)
                owners = np.argmin(dists, axis=0)
                for pos_i, k in enumerate(idxs):
                    voronoi[k] = torch.from_numpy(owners == pos_i).to(t.device)

    abs_errs, signed_errs, weights = [], [], []
    keel_pred_sum, keel_true_sum = 0.0, 0.0
    zp_global = _centroid_depth(p, dz) if has_pred else float("nan")
    for k, (v, comp_obj, mass_w) in enumerate(comps):
        bm = comp_obj if isinstance(comp_obj, torch.Tensor) else torch.from_numpy(comp_obj).to(t.device)
        zt_b = _centroid_depth(t * bm, dz)
        if not np.isnan(zt_b):
            keel_u = bm & (z_idx[:, None, None] >= zt_b)
            if keel_u.any():
                keel_true_sum += float(t[keel_u].abs().sum())
                keel_pred_sum += float((p * torch.sign(t))[keel_u].sum()) if has_pred else 0.0
        if not has_pred:
            continue
        foot = bm.any(dim=0, keepdim=True).unsqueeze(0).float()
        foot_dil = (F.max_pool2d(foot, kernel_size=7, stride=1, padding=3)[0] > 0)
        reg = foot_dil & (p * v > 0)
        if voronoi[k] is not None:
            reg = reg & voronoi[k]
        p_cyl = torch.where(reg, p, torch.zeros_like(p))
        zp_b = _centroid_depth(p_cyl, dz)
        if np.isnan(zp_b):
            zp_b = zp_global
        if not (np.isnan(zp_b) or np.isnan(zt_b)):
            dz_err = zp_b - zt_b
            abs_errs.append(abs(dz_err))
            signed_errs.append(dz_err)
            weights.append(mass_w)

    abs_dz = float(np.average(abs_errs, weights=weights)) if abs_errs else float("nan")
    signed_dz = float(np.average(signed_errs, weights=weights)) if signed_errs else float("nan")
    keel_ratio = (keel_pred_sum / (keel_true_sum + 1e-12)) if keel_true_sum > 0.0 else float("nan")
    return abs_dz, signed_dz, keel_ratio


def _sample_centroid_dz(p, t, dz, uid=None):
    """Mass-weighted per-component (or integer ``unit_id``) 3D Voronoi vertical depth centroid error [m]."""
    return _sample_centroid_and_keel(p, t, dz, uid=uid)[0]


def _smooth_support(u: torch.Tensor) -> torch.Tensor:
    """Smooth [0, 1] support ramp: 0 at u=0, 0.5 at u=0.5, 1 at u>=1, positive slope everywhere."""
    u_c = u.clamp(0.0, 1.0)
    s0 = float(1.0 / (1.0 + np.exp(3.0)))
    s1 = float(1.0 / (1.0 + np.exp(-3.0)))
    sig = (torch.sigmoid(6.0 * (u_c - 0.5)) - s0) / (s1 - s0)
    return (0.85 * sig + 0.15 * u_c).clamp(0.0, 1.0)


@torch.no_grad()
def compute_metrics(pred, truth, d_clean, z_obs, forward_op, dz=50.0, unit_id=None, detrend_modes=None,
                    return_counts: bool = False):
    """pred/truth: (B,1,D,H,W); d_clean: (B,1,H,W); z_obs: (B,H,W). Batch-averaged metrics.

    When integer ``unit_id`` ``(B,1,D,H,W)`` is supplied, per-unit thresholds and Voronoi centroids
    are computed directly from geological units (fast, vectorized, and graded-rock safe).
    When ``detrend_modes`` is supplied, ``data_misfit_detrend`` additionally records the misfit
    after applying each scene's detrending operator to both ``G m_pred`` and ``d_clean``.
    """
    keys = (
        "l1_rel", "body_l1_rel", "data_rel_misfit", "iou", "centroid_dz",
        "signed_centroid_dz", "pos_centroid_dz", "neg_centroid_dz",
        "keel_mass_ratio", "gap_leak", "far_fp_frac",
        "amp_ratio", "mass_d1", "mass_d3", "halo_opp", "sediment_recall", "mafic_recall",
    )
    if detrend_modes is not None:
        keys = keys + ("data_misfit_detrend",)
    out = {k: [] for k in keys}
    dp_all = forward_op(pred, z_obs)
    if detrend_modes is not None:
        dp_dt_all = apply_mod3d_detrend(dp_all, detrend_modes)
        d_dt_all = apply_mod3d_detrend(d_clean, detrend_modes)
    else:
        dp_dt_all = d_dt_all = None
    pos_m, neg_m = (truth > 0).float(), (truth < 0).float()
    fg_m = (truth != 0).float()
    d1_f = _dilate3d(fg_m, 1)
    d3_f = _dilate3d(d1_f, 2)
    d7_f = _dilate3d(d3_f, 4)
    d1_m, d3_m, d7_m = d1_f > 0, d3_f > 0, d7_f > 0
    d3_pos_m = _dilate3d(pos_m, 3) > 0
    d3_neg_m = _dilate3d(neg_m, 3) > 0
    gap_m = _gap_saddle_mask(fg_m, max_gap=3) > 0
    if unit_id is not None:
        uid_3d = unit_id[:, 0].long()
        max_u = min(16, int(uid_3d.amax().item()))
        if max_u >= 2:
            u_m = F.one_hot(uid_3d.clamp(0, max_u), num_classes=max_u + 1)[..., 1:].permute(0, 4, 1, 2, 3).float()
            gap_u = (_dilate3d(u_m, 2).sum(dim=1, keepdim=True) >= 1.5) & (truth == 0)
            gap_m = gap_m | gap_u
    pos_p = _dilate3d(pos_m, 1) + _dilate3d(pos_m, 3) + _dilate3d(pos_m, 7)
    neg_p = _dilate3d(neg_m, 1) + _dilate3d(neg_m, 3) + _dilate3d(neg_m, 7)
    for i in range(pred.shape[0]):
        p, t, d, dp = pred[i, 0], truth[i, 0], d_clean[i], dp_all[i]
        a = max(float(t.abs().max()), 1e-6)
        body = t != 0
        pa, ta = p.abs(), t.abs()
        out["l1_rel"].append(float((p - t).abs().mean()) / a)
        out["body_l1_rel"].append(float(((p - t)[body].abs() / ta[body]).mean()) if body.any() else 0.0)
        out["data_rel_misfit"].append(float(torch.linalg.norm(dp - d) / (torch.linalg.norm(d) + 1e-12)))
        if dp_dt_all is not None:
            d_dt, dp_dt = d_dt_all[i], dp_dt_all[i]
            out["data_misfit_detrend"].append(float(torch.linalg.norm(dp_dt - d_dt) / (torch.linalg.norm(d_dt) + 1e-12)))
        pm = float(pa.max())
        ref_p = min(pm, a) if pm > 0 else 0.0
        body_thresh = torch.full_like(pa, 0.5 * ref_p)
        bg_thresh = torch.full_like(pa, float("inf"))

        if unit_id is not None:
            uid_i = unit_id[i, 0].long()
            k_max = int(uid_i.max().item())
            if k_max > 0:
                # Vectorized over all K <= 16 geological units in one 3D max_pool3d call (no float unique!)
                u_masks = F.one_hot(uid_i.clamp(0, k_max), k_max + 1)[..., 1:].permute(3, 0, 1, 2).float()
                u_active = u_masks * body.unsqueeze(0).float()
                zv_all = F.max_pool3d(u_active.unsqueeze(1), kernel_size=3, stride=1, padding=1)[:, 0] > 0
                counts = u_active.sum(dim=(1, 2, 3))
                pa_masked = torch.where(zv_all, pa.unsqueeze(0), torch.zeros_like(zv_all, dtype=pa.dtype))
                pm_z_all = pa_masked.amax(dim=(1, 2, 3))
                av_u_all = (ta.unsqueeze(0) * u_active).amax(dim=(1, 2, 3))
                keep = counts > 0
                ref_u = torch.where((pm_z_all >= 0.25 * av_u_all) & keep, torch.minimum(pm_z_all, av_u_all), av_u_all)
                tv_u = 0.5 * ref_u
                # Reduces identically to 0.5 * ref_u on piecewise-constant units and scales smoothly on graded halos
                scale_u = (tv_u / av_u_all.clamp_min(1e-6)).view(k_max, 1, 1, 1)
                body_map = (u_active * scale_u).sum(dim=0) * ta
                body_thresh = torch.where(body & (uid_i > 0), body_map, body_thresh)
                zv_bg = zv_all & (~body).unsqueeze(0) & keep.view(k_max, 1, 1, 1)
                tv_bg = torch.where(zv_bg, tv_u.view(k_max, 1, 1, 1), torch.full_like(zv_bg, float("inf"), dtype=pa.dtype))
                bg_thresh = tv_bg.amin(dim=0)
        else:
            for v in torch.unique(t[body]).tolist():
                bm = (t == v)
                zv = _dilate3d(bm.float().unsqueeze(0).unsqueeze(0), 3)[0, 0] > 0
                pm_z = float(pa[zv].max()) if zv.any() else 0.0
                av = abs(float(v))
                ref_z = min(pm_z, av) if pm_z >= 0.25 * av else av
                tv = 0.5 * ref_z
                body_thresh = torch.where(bm, torch.full_like(body_thresh, tv), body_thresh)
                bg_thresh = torch.where(zv & (~body), torch.minimum(bg_thresh, torch.full_like(bg_thresh, tv)), bg_thresh)

        bg_thresh = torch.where(torch.isinf(bg_thresh), torch.full_like(bg_thresh, 0.5 * ref_p), bg_thresh)
        thresh = torch.where(body, body_thresh, bg_thresh)
        if pm > 0:
            u_p = pa / (2.0 * thresh).clamp_min(1e-6)
            w_p = _smooth_support(u_p)
        else:
            w_p = torch.zeros_like(pa)
        w_t = body.to(pa.dtype)
        same_sign = (p * t > 0).to(pa.dtype)
        inter = float((w_p * same_sign * w_t).sum().item())
        union = float((w_p + w_t - w_p * same_sign * w_t).sum().item())
        out["iou"].append(inter / union if union > 1e-12 else 1.0)
        uid_i_dz = unit_id[i, 0] if unit_id is not None else None
        abs_dz_i, signed_dz_i, keel_i = _sample_centroid_and_keel(p, t, dz, uid=uid_i_dz)
        out["centroid_dz"].append(abs_dz_i)
        out["signed_centroid_dz"].append(signed_dz_i)
        # Sign-separated (+rho / -rho) signed centroid bias [m]
        zp_pos = _centroid_depth(F.relu(p) * d3_pos_m[i, 0].to(p.dtype), dz)
        zt_pos = _centroid_depth(F.relu(t), dz)
        out["pos_centroid_dz"].append(zp_pos - zt_pos if not (np.isnan(zp_pos) or np.isnan(zt_pos)) else float("nan"))
        zp_neg = _centroid_depth(F.relu(-p) * d3_neg_m[i, 0].to(p.dtype), dz)
        zt_neg = _centroid_depth(F.relu(-t), dz)
        out["neg_centroid_dz"].append(zp_neg - zt_neg if not (np.isnan(zp_neg) or np.isnan(zt_neg)) else float("nan"))
        # 3D inter-body gap fusion & distant (>7-cell) false-positive fraction
        gap_i = gap_m[i, 0]
        out["gap_leak"].append(float(pa[gap_i].mean()) / a if gap_i.any() else float("nan"))
        pa_sum = float(pa.sum())
        out["far_fp_frac"].append(float(pa[~d7_m[i, 0]].sum()) / pa_sum if pa_sum > 1e-12 else 0.0)
        out["keel_mass_ratio"].append(keel_i)
        t_mass = float(ta.sum()) + 1e-12
        out["amp_ratio"].append(float((p * torch.sign(t))[body].sum()) / t_mass)
        pp, np_ = pos_p[i, 0], neg_p[i, 0]
        only_pos = float((t < 0).sum() == 0)
        only_neg = float((t > 0).sum() == 0)
        pos_z = (((pp > np_).float() + only_pos).clamp_max(1.0)) * (~body).float()
        neg_z = (((np_ > pp).float() + only_neg).clamp_max(1.0)) * (~body).float()
        sgn_zone = torch.where(body, torch.sign(t), pos_z - neg_z)
        out["mass_d1"].append(float((p * sgn_zone)[d1_m[i, 0]].sum()) / t_mass)
        out["mass_d3"].append(float((p * sgn_zone)[d3_m[i, 0]].sum()) / t_mass)
        opp_halo = (F.relu(-p) * pos_z + F.relu(p) * neg_z).sum()
        out["halo_opp"].append(float(opp_halo) / (float(pa.sum()) + t_mass))

        # Lithology recall on weak/moderate targets (sediment/waste [-0.855,-0.02], mafic/weak [0.02,0.80])
        min_hit = torch.maximum(torch.full_like(ta, 0.02), 0.25 * ta)
        hit_same = (p * t > 0) & (pa >= min_hit)
        sed_m = (t <= -0.02) & (t >= -0.855)
        if sed_m.any():
            out["sediment_recall"].append(float(hit_same[sed_m].float().mean()))
        maf_m = (t >= 0.02) & (t <= 0.80)
        if maf_m.any():
            out["mafic_recall"].append(float(hit_same[maf_m].float().mean()))

    means, counts = {}, {}
    for k, v in out.items():
        valid = [x for x in v if not np.isnan(x)]
        means[k] = float(np.mean(valid)) if valid else float("nan")
        counts[k] = len(valid)
    if return_counts:
        return means, counts
    return means


def compute_selection_score(metrics: dict, bucket_metrics: dict | None = None) -> float:
    """Version-invariant, equal-variance checkpoint selection score (higher is better).

    Weights are scaled by the empirical epoch-to-epoch standard deviations observed in
    V7/V8 histories (iou ~0.006, gc_iou ~0.008, amp_ratio ~0.005, centroid_dz ~2.5 m)
    so each term contributes comparable 1-sigma leverage.
    """
    iou = float(metrics.get("iou", 0.0))
    gc_iou = (
        float(bucket_metrics["ground_clean"].get("iou", iou))
        if (bucket_metrics and "ground_clean" in bucket_metrics)
        else iou
    )
    amp = float(metrics.get("amp_ratio", 0.0))
    dz = float(metrics.get("centroid_dz", 100.0))
    if np.isnan(iou) or np.isnan(gc_iou) or np.isnan(amp) or np.isnan(dz):
        return -1e9
    return iou + 0.75 * gc_iou - 1.0 * abs(1.0 - amp) - dz / 400.0


@torch.no_grad()
def compute_calibration_metrics(pred, truth, log_var, terrain=None, dz=50.0, log_var_range=(-8.0, 4.0)):
    """Uncertainty & calibration metrics aligned with C++ ``sigma = exp(0.5 * log_var)``.

    Returns dict with ``unc_spearman`` (Spearman corr ``(|err|, sigma)``), ``aurc`` (Area Under
    Risk-Coverage curve on L1 error), ``bd_sig_err_ratio`` (mean ``sigma / |err|`` on 1-cell body
    boundaries), and ``fg_1sig_cov`` (fraction of true body voxels with ``|err| <= sigma``).
    """
    if log_var is None:
        return {"unc_spearman": float("nan"), "unc_spearman_d3": float("nan"), "aurc": float("nan"),
                "bd_sig_err_ratio": float("nan"), "fg_1sig_cov": float("nan")}
    sigma = torch.exp(0.5 * log_var.clamp(float(log_var_range[0]), float(log_var_range[1])))
    err = (pred - truth).abs()

    if terrain is not None:
        z_top = torch.arange(pred.shape[-3], device=pred.device, dtype=pred.dtype).view(1, 1, -1, 1, 1) * float(dz)
        sub_mask = z_top >= terrain.unsqueeze(1).unsqueeze(2)
    else:
        sub_mask = torch.ones_like(err, dtype=torch.bool)

    e_sub = err[sub_mask]
    s_sub = sigma[sub_mask]
    n_sub = int(e_sub.numel())
    if n_sub < 16:
        return {"unc_spearman": float("nan"), "unc_spearman_d3": float("nan"), "aurc": float("nan"),
                "bd_sig_err_ratio": float("nan"), "fg_1sig_cov": float("nan")}

    # Subsample deterministically if huge (>180k voxels) to keep sorting fast on CPU/MPS
    stride = max(1, n_sub // 150000)
    e_s = e_sub[::stride].detach().cpu().float()
    s_s = s_sub[::stride].detach().cpu().float()

    # Spearman rank correlation via argsort-of-argsort
    def _rank(x: torch.Tensor) -> torch.Tensor:
        order = torch.argsort(x)
        r = torch.empty_like(x)
        r[order] = torch.arange(x.numel(), dtype=torch.float32)
        return r

    def _spearman(ea: torch.Tensor, sa: torch.Tensor) -> float:
        if ea.numel() < 16:
            return float("nan")
        ra = _rank(ea)
        rb = _rank(sa)
        ra_c = ra - ra.mean()
        rb_c = rb - rb.mean()
        d_val = torch.sqrt((ra_c ** 2).sum() * (rb_c ** 2).sum()).clamp_min(1e-12)
        return float((ra_c * rb_c).sum() / d_val)

    unc_spearman = _spearman(e_s, s_s)

    # AURC: cumulative mean L1 risk ordered from most confident (smallest sigma) to least confident
    conf_order = torch.argsort(s_s)
    e_sorted = e_s[conf_order]
    cum_mean = torch.cumsum(e_sorted, dim=0) / torch.arange(1, e_sorted.numel() + 1, dtype=torch.float32)
    aurc = float(cum_mean.mean())

    # Active-zone (d3) Spearman + 1-cell body boundary calibration ratio sigma / |err|
    fg = truth != 0
    unc_spearman_d3 = float("nan")
    if fg.any():
        fg_1sig_cov = float((err[fg] <= sigma[fg]).float().mean())
        fg_f = fg.float()
        d3_sub = (_dilate3d(fg_f, 3) > 0.5) & sub_mask
        if int(d3_sub.sum().item()) >= 16:
            ed3 = err[d3_sub].detach().cpu().float()
            sd3 = sigma[d3_sub].detach().cpu().float()
            st_d3 = max(1, ed3.numel() // 150000)
            unc_spearman_d3 = _spearman(ed3[::st_d3], sd3[::st_d3])
        fg_dil = F.max_pool3d(fg_f, kernel_size=3, stride=1, padding=1) > 0.5
        fg_ero = (-F.max_pool3d(-fg_f, kernel_size=3, stride=1, padding=1)) > 0.5
        bd = (fg_dil ^ fg_ero) & sub_mask
        if bd.any():
            mean_s = float(sigma[bd].mean())
            mean_e = max(float(err[bd].mean()), 1e-6)
            bd_sig_err_ratio = mean_s / mean_e
        else:
            bd_sig_err_ratio = float("nan")
    else:
        fg_1sig_cov = float("nan")
        bd_sig_err_ratio = float("nan")

    return {
        "unc_spearman": unc_spearman,
        "unc_spearman_d3": unc_spearman_d3,
        "aurc": aurc,
        "bd_sig_err_ratio": bd_sig_err_ratio,
        "fg_1sig_cov": fg_1sig_cov,
    }


def make_fixed_set(n, seed, op, device, grid, hard_prob=0.0, in_channels=2,
                   fault_prob=0.0, clearance_range=None, dropout_prob=0.0,
                   clearance_clamp=4.0, v6_mode=False, return_detrend_modes=False,
                   ground_only: bool = False, ground_clearance_range=None,
                   line_drift_prob: float | None = None, flight_line_dropout: bool = True,
                   bouguer_err_prob: float | None = None):
    """Deterministic validation tensors on ``device``: obs (B,C,H,W), truth, clean, z_obs."""
    from dataset import (
        CLEARANCE, CLEARANCE_AIRBORNE_V6, CLEARANCE_GROUND_TRIPOD, GROUND_PROB_V6,
        BodyTerrainDataset, build_v5_input, build_v7_input, simulate_batch, terrain_channel,
    )
    nx, ny, nz, dx, dy, dz = grid
    g_rng = (
        CLEARANCE_GROUND_TRIPOD if ground_clearance_range is None
        else (float(ground_clearance_range[0]), float(ground_clearance_range[1]))
    ) if ground_only else (
        (0.30, 2.0) if ground_clearance_range is None
        else (float(ground_clearance_range[0]), float(ground_clearance_range[1]))
    )
    cr = (g_rng if ground_only else CLEARANCE) if clearance_range is None else clearance_range
    ds = BodyTerrainDataset(
        n, nx, ny, nz, dx, dy, dz, seed=seed, hard_prob=hard_prob,
        fault_prob=fault_prob, clearance_range=cr, v6_mode=v6_mode,
        ground_prob=(1.0 if ground_only else GROUND_PROB_V6),
        max_airborne=(max(g_rng[0], g_rng[1]) if ground_only else CLEARANCE_AIRBORNE_V6[1]),
        ground_clearance_range=g_rng,
    )
    items = [ds[i] for i in range(n)]
    if v6_mode:
        rho, _uid, t, c, nf, ns = (torch.stack([it[k] for it in items]) for k in range(6))
    else:
        rho, t, c, nf, ns = (torch.stack([it[k] for it in items]) for k in range(5))
    rho, t, c, nf = rho.to(device), t.to(device), c.to(device), nf.to(device)
    sim_extra = {}
    if ground_only:
        sim_extra["line_drift_prob"] = 0.0 if line_drift_prob is None else max(0.0, float(line_drift_prob))
        sim_extra["flight_line_dropout"] = bool(flight_line_dropout)
        if bouguer_err_prob is not None:
            sim_extra["bouguer_err_prob"] = max(0.0, float(bouguer_err_prob))
    else:
        if line_drift_prob is not None:
            sim_extra["line_drift_prob"] = max(0.0, float(line_drift_prob))
        if not flight_line_dropout:
            sim_extra["flight_line_dropout"] = False
        if bouguer_err_prob is not None:
            sim_extra["bouguer_err_prob"] = max(0.0, float(bouguer_err_prob))
    if in_channels >= 6:
        obs, clean, z_obs, vm, dmodes = simulate_batch(
            op, rho, t, c, nf, ns, dropout_prob=dropout_prob, return_mask=True,
            v6_physics=v6_mode, return_detrend_modes=True, **sim_extra,
        )
        x = build_v7_input(
            obs, t, nz * dz, valid_mask=vm, aspect=dz / dx, clearance=c,
            clearance_clamp=clearance_clamp, detrend_modes=dmodes,
        )
    elif in_channels >= 5 or dropout_prob > 0.0:
        if v6_mode:
            obs, clean, z_obs, vm, dmodes = simulate_batch(
                op, rho, t, c, nf, ns, dropout_prob=dropout_prob, return_mask=True,
                v6_physics=True, return_detrend_modes=True, **sim_extra,
            )
        else:
            obs, clean, z_obs, vm = simulate_batch(
                op, rho, t, c, nf, ns, dropout_prob=dropout_prob, return_mask=True,
                v6_physics=False, **sim_extra,
            )
            dmodes = ["raw"] * n
        if in_channels >= 5:
            x = build_v5_input(
                obs, t, nz * dz, valid_mask=vm, aspect=dz / dx, clearance=c,
                clearance_clamp=clearance_clamp,
            )
        else:
            x = torch.cat([obs, terrain_channel(t, nz * dz)], dim=1)
    else:
        if v6_mode:
            obs, clean, z_obs, dmodes = simulate_batch(
                op, rho, t, c, nf, ns, v6_physics=True, return_detrend_modes=True, **sim_extra,
            )
        else:
            obs, clean, z_obs = simulate_batch(op, rho, t, c, nf, ns, **sim_extra)
            dmodes = ["raw"] * n
        x = torch.cat([obs, terrain_channel(t, nz * dz)], dim=1)
    if return_detrend_modes:
        return x, rho, clean, z_obs, list(dmodes)
    return x, rho, clean, z_obs


def _build_v6_bucket_chunks(
    n_samples: int,
    seed: int,
    device,
    grid,
    op_map: dict,
    cap_map: dict | None,
    aspect_ratios: tuple[float, ...],
    fixed_aspect_idx: int | None,
    ds_kwargs: dict,
    sim_kwargs: dict,
    chunk_size: int = 8,
    in_channels: int = 5,
):
    from dataset import ASPECT_MULTI, BodyTerrainDataset, build_v6_input, build_v7_input, simulate_batch

    nx, ny, nz, dx, dy, _ = grid
    ds = BodyTerrainDataset(n_samples, nx, ny, nz, dx, dy, dx, seed=seed, v6_mode=True,
                            aspect_ratios=aspect_ratios, **ds_kwargs)
    items = [ds[i] for i in range(n_samples)]
    groups: dict[int, list] = {}
    for idx, it in enumerate(items):
        a_idx = int(it[-1].item()) if fixed_aspect_idx is None else int(fixed_aspect_idx)
        if fixed_aspect_idx is not None:
            # Re-sample with exact target dz when pinned to canonical aspect
            a_idx = int(fixed_aspect_idx)
        groups.setdefault(a_idx, []).append(it)

    chunks = []
    want_v7 = int(in_channels) >= 6
    for a_idx, grp in sorted(groups.items()):
        asp = float(aspect_ratios[a_idx])
        dz_cur = dx * asp
        op_cur = op_map[a_idx]
        cap_cur = None if cap_map is None else cap_map.get(a_idx)
        for s0 in range(0, len(grp), max(1, int(chunk_size))):
            sub = grp[s0:s0 + max(1, int(chunk_size))]
            rho = torch.stack([it[0] for it in sub]).to(device)
            uid = torch.stack([it[1] for it in sub]).to(device)
            t = torch.stack([it[2] for it in sub]).to(device)
            c = torch.stack([it[3] for it in sub]).to(device)
            nf = torch.stack([it[4] for it in sub]).to(device)
            ns = torch.stack([it[5] for it in sub])
            if want_v7:
                obs, clean, z_obs, vm, dmodes = simulate_batch(
                    op_cur, rho, t, c, nf, ns, return_mask=True, return_detrend_modes=True,
                    subvox_cap_op=cap_cur, **sim_kwargs
                )
                x = build_v7_input(
                    obs, t, nz * dz_cur, valid_mask=vm, aspect=asp, clearance=c,
                    detrend_modes=dmodes, dxy_canon=dx,
                )
            else:
                obs, clean, z_obs, vm = simulate_batch(
                    op_cur, rho, t, c, nf, ns, return_mask=True, subvox_cap_op=cap_cur, **sim_kwargs
                )
                x = build_v6_input(obs, t, nz * dz_cur, valid_mask=vm, aspect=asp, clearance=c, dxy_canon=dx)
            chunks.append({
                "x": x, "truth": rho, "unit_id": uid, "terrain": t,
                "clean": clean, "z_obs": z_obs, "op": op_cur,
                "dz": dz_cur, "aspect": asp,
                "detrend_modes": dmodes if want_v7 else ["raw"] * len(sub),
            })
    return chunks


def make_v6_val_buckets(
    n_per_bucket: int,
    seed: int,
    canonical_op,
    op_bank: dict,
    device,
    grid,
    subvox_cap_bank: dict | None = None,
    aspect_ratios=None,
    chunk_size: int = 8,
    in_channels: int = 5,
    v10_physics: bool = False,
    v12_physics: bool = False,
    ground_only: bool = False,
    ground_clearance_range: tuple[float, float] | None = None,
    line_drift_prob: float | None = None,
    flight_line_dropout: bool = True,
    bouguer_err_prob: float | None = None,
):
    """Build 4 stratified v6/v7 validation buckets matching primary ground + large + airborne + multi-aspect.

    When ``ground_only=True``, all 4 buckets evaluate strict ground-survey clearances
    (default tripod ``[0.30..0.45 m]``) with zero flight-line leveling drift and no flight traverse
    masks, replacing ``airborne_relief_drape`` with ``ground_relief_voids``.
    """
    from dataset import ASPECT_MULTI, CLEARANCE_AIRBORNE_V6, CLEARANCE_GROUND_TRIPOD

    ratios = tuple(ASPECT_MULTI if aspect_ratios is None else aspect_ratios)
    canon_idx = ratios.index(1.0) if 1.0 in ratios else 0
    canon_op_map = {0: canonical_op}
    canon_cap_map = None if subvox_cap_bank is None else {0: subvox_cap_bank.get(canon_idx)}

    if ground_only:
        g_rng = CLEARANCE_GROUND_TRIPOD if ground_clearance_range is None else (
            float(ground_clearance_range[0]), float(ground_clearance_range[1]),
        )
        g_hi = max(g_rng[0], g_rng[1])
        ld_p = 0.0 if line_drift_prob is None else max(0.0, float(line_drift_prob))
        bg_p = 0.25 if bouguer_err_prob is None else max(0.0, float(bouguer_err_prob))
        fld = bool(flight_line_dropout)
        specs = (
            ("ground_clean", 0, (1.0,), canon_op_map, canon_cap_map, 0,
             {"hard_prob": 0.15, "fault_prob": 0.10, "large_prob": 0.05, "ground_prob": 1.0,
              "max_airborne": g_hi, "ground_clearance_range": g_rng},
             {"dropout_prob": 0.08, "v6_physics": True, "detrend_probs": (0.0, 0.0, 0.0, 1.0),
              "exterior_mass_prob": 0.0, "pregrid_blur_prob": 0.0, "line_drift_prob": 0.0,
              "flight_line_dropout": fld, "bouguer_err_prob": 0.0, "subvox_cap_prob": 0.0}),
            ("ground_hard_large_detrend", 1000, (1.0,), canon_op_map, canon_cap_map, 0,
             {"hard_prob": 0.78, "fault_prob": 0.55, "large_prob": 0.45, "ground_prob": 1.0,
              "max_airborne": g_hi, "ground_clearance_range": g_rng},
             {"dropout_prob": 0.35, "v6_physics": True, "detrend_probs": (0.45, 0.35, 0.20, 0.0),
              "exterior_mass_prob": 0.50, "pregrid_blur_prob": 0.25, "line_drift_prob": ld_p,
              "flight_line_dropout": fld, "bouguer_err_prob": bg_p, "subvox_cap_prob": 0.0}),
            ("ground_relief_voids", 2000, (1.0,), canon_op_map, canon_cap_map, 0,
             {"hard_prob": 0.55, "fault_prob": 0.45, "large_prob": 0.25, "ground_prob": 1.0,
              "max_airborne": g_hi, "ground_clearance_range": g_rng},
             {"dropout_prob": 0.45, "v6_physics": True, "detrend_probs": (0.35, 0.30, 0.15, 0.20),
              "exterior_mass_prob": 0.40, "pregrid_blur_prob": 0.20, "line_drift_prob": ld_p,
              "flight_line_dropout": fld, "bouguer_err_prob": bg_p, "subvox_cap_prob": 0.0}),
            ("multi_aspect", 3000, ratios, op_bank, subvox_cap_bank, None,
             {"hard_prob": 0.55, "fault_prob": 0.40, "large_prob": 0.25, "ground_prob": 1.0,
              "max_airborne": g_hi, "ground_clearance_range": g_rng},
             {"dropout_prob": 0.30, "v6_physics": True, "detrend_probs": (0.35, 0.25, 0.15, 0.25),
              "exterior_mass_prob": 0.35, "pregrid_blur_prob": 0.20, "line_drift_prob": ld_p,
              "flight_line_dropout": fld, "bouguer_err_prob": bg_p, "subvox_cap_prob": 0.0}),
        )
    else:
        g_rng_opt = {} if ground_clearance_range is None else {"ground_clearance_range": ground_clearance_range}
        bg_p = 0.0 if bouguer_err_prob is None else max(0.0, float(bouguer_err_prob))
        fld = bool(flight_line_dropout)
        specs = (
            ("ground_clean", 0, (1.0,), canon_op_map, canon_cap_map, 0,
             {"hard_prob": 0.15, "fault_prob": 0.10, "large_prob": 0.05, "ground_prob": 1.0, "max_airborne": 2.0, **g_rng_opt},
             {"dropout_prob": 0.08, "v6_physics": True, "detrend_probs": (0.0, 0.0, 0.0, 1.0),
              "exterior_mass_prob": 0.0, "pregrid_blur_prob": 0.0, "line_drift_prob": 0.0,
              "flight_line_dropout": fld, "bouguer_err_prob": 0.0, "subvox_cap_prob": 0.0}),
            ("ground_hard_large_detrend", 1000, (1.0,), canon_op_map, canon_cap_map, 0,
             {"hard_prob": 0.78, "fault_prob": 0.55, "large_prob": 0.45, "ground_prob": 1.0, "max_airborne": 2.0, **g_rng_opt},
             {"dropout_prob": 0.35, "v6_physics": True, "detrend_probs": (0.45, 0.35, 0.20, 0.0),
              "exterior_mass_prob": 0.50, "pregrid_blur_prob": 0.25,
              "line_drift_prob": (0.25 if line_drift_prob is None else float(line_drift_prob)),
              "flight_line_dropout": fld, "bouguer_err_prob": bg_p, "subvox_cap_prob": 0.0}),
            ("airborne_relief_drape", 2000, (1.0,), canon_op_map, canon_cap_map, 0,
             {"hard_prob": 0.45, "fault_prob": 0.35, "large_prob": 0.25, "ground_prob": 0.0,
              "max_airborne": CLEARANCE_AIRBORNE_V6[1], **g_rng_opt},
             {"dropout_prob": 0.35, "v6_physics": True, "detrend_probs": (0.35, 0.30, 0.15, 0.20),
              "exterior_mass_prob": 0.40, "pregrid_blur_prob": 0.20,
              "line_drift_prob": (0.45 if line_drift_prob is None else float(line_drift_prob)),
              "flight_line_dropout": fld, "bouguer_err_prob": bg_p, "subvox_cap_prob": 0.0}),
            ("multi_aspect", 3000, ratios, op_bank, subvox_cap_bank, None,
             {"hard_prob": 0.55, "fault_prob": 0.40, "large_prob": 0.25, "ground_prob": 0.67,
              "max_airborne": CLEARANCE_AIRBORNE_V6[1], **g_rng_opt},
             {"dropout_prob": 0.30, "v6_physics": True, "detrend_probs": (0.35, 0.25, 0.15, 0.25),
              "exterior_mass_prob": 0.35, "pregrid_blur_prob": 0.20,
              "line_drift_prob": (0.30 if line_drift_prob is None else float(line_drift_prob)),
              "flight_line_dropout": fld, "bouguer_err_prob": bg_p, "subvox_cap_prob": 0.0}),
        )

    out = {}
    for name, s_off, r_tuple, o_map, c_map, f_idx, d_kw, s_kw in specs:
        d_kw_eff = dict(d_kw)
        s_kw_eff = dict(s_kw)
        if v10_physics or v12_physics:
            d_kw_eff["v10_physics"] = True
            s_kw_eff["v10_physics"] = True
        if v12_physics:
            d_kw_eff["v12_physics"] = True
        out[name] = _build_v6_bucket_chunks(
            n_per_bucket, seed + s_off, device, grid, o_map, c_map,
            r_tuple, f_idx, d_kw_eff, s_kw_eff, chunk_size=chunk_size,
            in_channels=in_channels,
        )
    return out


def make_category_showcase(op, device, grid, seed=4024, max_tries=120, in_channels=2,
                           clearance_clamp=4.0, samples_per_category=1, random_val=False,
                           v6_physics=False, return_detrend_modes=False,
                           ground_only: bool = False,
                           ground_clearance_range: tuple[float, float] | None = None,
                           line_drift_prob: float | None = None,
                           flight_line_dropout: bool = True):
    """Curate showcase samples spanning all lithology & hard-scene categories.

    Returns ``(obs_x, truth, clean, z_obs, labels)`` with ``8 * samples_per_category`` samples
    whose peak slice ``iy`` exhibits the target category, falling back gracefully on tiny test grids.
    """
    from dataset import (
        CLEARANCE, CLEARANCE_AIRBORNE_V6, GROUND_PROB_V6, NOISE_FRAC, RHO_AIR,
        RHO_LIGHT_MAX, RHO_LIGHT_MIN, RHO_MAFIC_MIN, RHO_SEDIMENT_MAX, RHO_SEDIMENT_MIN,
        RHO_WATER, build_v5_input, build_v7_input, random_bodies, random_bodies_v6,
        random_terrain, simulate_batch, terrain_channel, _sample_clearance,
    )

    nx, ny, nz, dx, dy, dz = grid
    if random_val:
        rng = np.random.default_rng(None if (seed is None or seed == 4024) else seed)
    else:
        rng = np.random.default_rng(seed)
    can_hard = min(nx, ny) >= 24 and nz >= 12

    def _peak_slice(rho):
        _, _, iy = np.unravel_index(np.argmax(np.abs(rho)), rho.shape)
        return rho[:, :, iy]

    def _n_distinct(sl):
        nz_vals = sl[sl != 0]
        return len(np.unique(np.round(nz_vals, 2))) if nz_vals.size else 0

    base_specs = (
        ("Cavities", None,
         lambda sl: ((np.isclose(sl, RHO_AIR, atol=0.05) | np.isclose(sl, RHO_WATER, atol=0.05)).any()
                     and sl.max() <= 0.05)),
        ("Light / Coal", None,
         lambda sl: (((sl <= RHO_LIGHT_MAX + 0.02) & (sl >= RHO_LIGHT_MIN - 0.02)).any()
                     and sl.max() <= 0.05)),
        ("Tight Cluster", "tight_cluster", lambda sl: np.count_nonzero(sl) >= 12),
        ("Mafic / Ore", None, lambda sl: sl.max() >= RHO_MAFIC_MIN and sl.min() >= -0.05),
        ("Large Composite", "large_composite", lambda sl: np.count_nonzero(sl) >= 24),
        ("Nested Halo", "nested_halo", lambda sl: _n_distinct(sl) >= 2),
        ("Abutting Contact", "abutting_contact", lambda sl: _n_distinct(sl) >= 2),
        ("Vertical Stack", "vertical_stack", lambda sl: _n_distinct(sl) >= 2),
    )
    if v6_physics and can_hard:
        specs = base_specs + (
            ("Sediment / Waste", None,
             lambda sl: (((sl <= RHO_SEDIMENT_MAX + 0.02) & (sl >= RHO_SEDIMENT_MIN - 0.02)).any()
                         and sl.max() <= 0.05)),
            ("Landfill / Plume", "landfill_plume", lambda sl: np.count_nonzero(sl) >= 24),
            ("Basin / Pluton", "broad_basin_pluton", lambda sl: np.count_nonzero(sl) >= 24),
            ("Folded Horizons", "folded_horizons", lambda sl: np.count_nonzero(sl) >= 20),
            ("Listric Graben", "listric_graben", lambda sl: np.count_nonzero(sl) >= 20),
            ("Intrusive Plumbing", "intrusive_plumbing", lambda sl: np.count_nonzero(sl) >= 20),
            ("Basement / Cover", "basement_cover", lambda sl: np.count_nonzero(sl) >= 20),
            ("Graded Halo", "graded_halo", lambda sl: np.count_nonzero(sl) >= 20),
        )
    else:
        specs = base_specs

    rhos, terrains, clearances, noise_fracs, noise_seeds = [], [], [], [], []
    for _, scene_type, pred in specs:
        for _ in range(max(1, int(samples_per_category))):
            chosen = None
            for _ in range(max_tries):
                t = random_terrain(rng, nx, ny, nz * dz)
                if v6_physics and can_hard:
                    rho, _ = random_bodies_v6(rng, t, nz, dz, dx, hard_prob=0.0, large_prob=0.0,
                                              scene_type=scene_type or "isolated")
                else:
                    rho = random_bodies(rng, t, nz, dz, dx, hard_prob=0.0,
                                        scene_type=scene_type if can_hard else None)
                if ground_only:
                    g_lo, g_hi = (0.30, 0.45) if ground_clearance_range is None else ground_clearance_range
                    c = np.float32(rng.uniform(g_lo, max(g_lo, g_hi)))
                elif v6_physics:
                    c = np.float32(rng.uniform(0.30, 2.0) if rng.random() < GROUND_PROB_V6
                                   else float(np.exp(rng.uniform(np.log(CLEARANCE_AIRBORNE_V6[0]),
                                                                 np.log(CLEARANCE_AIRBORNE_V6[1])))))
                else:
                    c = np.float32(rng.uniform(*CLEARANCE))
                nf = np.float32(rng.uniform(*NOISE_FRAC))
                ns = int(rng.integers(0, 2**31 - 1))
                chosen = (rho, t, c, nf, ns)
                if pred(_peak_slice(rho)):
                    break
            rho, t, c, nf, ns = chosen
            rhos.append(torch.from_numpy(rho)[None])
            terrains.append(torch.from_numpy(t))
            clearances.append(torch.tensor(c))
            noise_fracs.append(torch.tensor(nf))
            noise_seeds.append(torch.tensor(ns))

    rho_t = torch.stack(rhos).to(device)
    terr_t = torch.stack(terrains).to(device)
    clear_t = torch.stack(clearances).to(device)
    nf_t = torch.stack(noise_fracs).to(device)
    ns_t = torch.stack(noise_seeds)
    show_sim_kw = {}
    if ground_only:
        show_sim_kw["line_drift_prob"] = 0.0 if line_drift_prob is None else max(0.0, float(line_drift_prob))
        show_sim_kw["flight_line_dropout"] = bool(flight_line_dropout)
    elif line_drift_prob is not None:
        show_sim_kw["line_drift_prob"] = max(0.0, float(line_drift_prob))
    if in_channels >= 6:
        obs, clean, z_obs, dmodes = simulate_batch(
            op, rho_t, terr_t, clear_t, nf_t, ns_t, v6_physics=v6_physics,
            return_detrend_modes=True, **show_sim_kw,
        )
        x = build_v7_input(
            obs, terr_t, nz * dz, aspect=dz / dx, clearance=clear_t,
            clearance_clamp=clearance_clamp, detrend_modes=dmodes,
        )
    else:
        if v6_physics:
            obs, clean, z_obs, dmodes = simulate_batch(
                op, rho_t, terr_t, clear_t, nf_t, ns_t, v6_physics=True, return_detrend_modes=True,
                **show_sim_kw,
            )
        else:
            obs, clean, z_obs = simulate_batch(op, rho_t, terr_t, clear_t, nf_t, ns_t, v6_physics=False)
            dmodes = ["raw"] * len(rhos)
        if in_channels >= 5:
            x = build_v5_input(
                obs, terr_t, nz * dz, aspect=dz / dx, clearance=clear_t,
                clearance_clamp=clearance_clamp,
            )
        else:
            x = torch.cat([obs, terrain_channel(terr_t, nz * dz)], dim=1)
    if samples_per_category == 1:
        labels = tuple(name for name, _, _ in specs)
    else:
        labels = tuple(name for name, _, _ in specs for _ in range(int(samples_per_category)))
    if return_detrend_modes:
        return x, rho_t, clean, z_obs, labels, list(dmodes)
    return x, rho_t, clean, z_obs, labels


def _infer_eval_model_cfg(model, clearance_clamp=None):
    """Detect v7/v6/v5/legacy model variant, input channel count, and clearance clamp."""
    from dataset import CLEARANCE_CLAMP_V6

    model_variant = str(getattr(model, "variant", "") or "").lower()
    model_in_ch = getattr(model, "in_channels", None)
    is_v7 = (
        model_variant in ("v7", "v8", "v9", "v9.1", "v9.2", "v11", "v11.1", "v12")
        or "V7" in type(model).__name__
        or "V8" in type(model).__name__
        or "V9" in type(model).__name__
        or "V11" in type(model).__name__
        or "V12" in type(model).__name__
        or (model_in_ch is not None and int(model_in_ch) >= 6)
    )
    is_v6 = (
        is_v7
        or model_variant == "v6"
        or "V6" in type(model).__name__
        or (clearance_clamp is not None and float(clearance_clamp) > 4.0)
    )
    if is_v7:
        in_ch = int(getattr(model, "in_channels", 6))
    elif hasattr(model, "logvar_head") or is_v6:
        in_ch = int(getattr(model, "in_channels", 5))
    else:
        in_ch = int(getattr(model, "in_channels", 2))
    clr_clamp = CLEARANCE_CLAMP_V6 if is_v6 else (4.0 if clearance_clamp is None else float(clearance_clamp))
    return is_v7, is_v6, in_ch, clr_clamp


@torch.no_grad()
def export_examples_figure(model, op, device, grid, out_path, epoch=None, clearance_clamp=None,
                           ground_only: bool = False, ground_clearance_range=None,
                           line_drift_prob: float | None = None, flight_line_dropout: bool = True,
                           bouguer_err_prob: float | None = None):
    """Render the 16 dashboard validation & showcase X-Z cross-sections in ``training_monitor.png`` style.

    Arranges the 16 pairs (4 Std, 4 Hard, 8 curated category showcase) in an 8-row by 2-pair
    layout (4 cross-section columns: Truth | Pred, Truth | Pred) suited for Markdown README width.
    """
    import os
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    nx, ny, nz, dx, _, dz = grid
    x_km = np.arange(nx) * dx / 1000.0
    z_m = np.arange(nz) * dz
    _, _, in_ch, clr_clamp = _infer_eval_model_cfg(model, clearance_clamp=clearance_clamp)

    g_kw = dict(
        ground_only=ground_only, ground_clearance_range=ground_clearance_range,
        line_drift_prob=line_drift_prob, flight_line_dropout=flight_line_dropout,
    )
    sx, st, _, _ = make_fixed_set(4, 2024, op, device, grid, hard_prob=0.0, in_channels=in_ch, clearance_clamp=clr_clamp, bouguer_err_prob=bouguer_err_prob, **g_kw)
    hx, ht, _, _ = make_fixed_set(4, 3024, op, device, grid, hard_prob=1.0, in_channels=in_ch, clearance_clamp=clr_clamp, bouguer_err_prob=bouguer_err_prob, **g_kw)
    cx, ct, _, _, show_labels = make_category_showcase(op, device, grid, seed=4024, in_channels=in_ch, clearance_clamp=clr_clamp, **g_kw)

    all_x = torch.cat([sx, hx, cx], dim=0)
    all_t = torch.cat([st, ht, ct], dim=0)
    labels = ("Std",) * 4 + ("Hard",) * 4 + show_labels
    preds = [model(all_x[i:i + 8]) for i in range(0, len(all_x), 8)]
    all_p = torch.cat(preds, dim=0)

    n_pairs = len(all_x)
    n_cols = 2
    n_rows = (n_pairs + n_cols - 1) // n_cols
    fig = plt.figure(figsize=(15.0, 2.25 * n_rows + 0.9), constrained_layout=True)
    gs = fig.add_gridspec(n_rows, 5, width_ratios=[1.0, 1.0, 0.12, 1.0, 1.0], wspace=0.06, hspace=0.22)
    ep_tag = f"Ep {epoch}" if epoch is not None else "Best"

    for r in range(n_rows):
        sp = fig.add_subplot(gs[r, 2])
        sp.axis("off")

    for idx in range(n_pairs):
        row = idx // n_cols
        col_pair = idx % n_cols
        c0 = 0 if col_pair == 0 else 3

        t_vol = all_t[idx, 0].detach().cpu().numpy()
        p_vol = all_p[idx, 0].detach().cpu().numpy()
        terr_m = all_x[idx, 1].detach().cpu().numpy() * (nz * dz)
        _, _, iy_pk = np.unravel_index(np.argmax(np.abs(t_vol)), t_vol.shape)
        t_sec = t_vol[:, :, iy_pk]
        p_sec = p_vol[:, :, iy_pk]
        vmax_r = max(0.1, float(max(np.abs(t_sec).max(), np.abs(p_sec).max())))

        ax_t = fig.add_subplot(gs[row, c0])
        ax_p = fig.add_subplot(gs[row, c0 + 1])
        pair_titles = (
            f"#{idx} {labels[idx]} — Truth",
            f"#{idx} {labels[idx]} — Pred ({ep_tag})",
        )
        last_im = None
        for panel_i, (a, sec, title) in enumerate(zip((ax_t, ax_p), (t_sec, p_sec), pair_titles)):
            last_im = a.imshow(sec, origin="upper", extent=[x_km[0], x_km[-1], z_m[-1] + dz, 0.0],
                               cmap="coolwarm", vmin=-vmax_r, vmax=vmax_r, aspect="auto")
            a.fill_between(x_km, 0.0, terr_m[:, iy_pk], color="#d1d5db", alpha=0.85,
                           label="Air above relief" if idx == 0 and panel_i == 0 else None)
            a.plot(x_km, terr_m[:, iy_pk], color="#111827", linewidth=1.4,
                   label="Terrain surface" if idx == 0 and panel_i == 0 else None)
            a.set_title(title, fontsize=9.5, pad=3)
            if row == n_rows - 1:
                a.set_xlabel("X [km]", fontsize=8.5)
            else:
                a.tick_params(axis="x", labelbottom=False)
            if col_pair == 0 and panel_i == 0:
                a.set_ylabel("Depth [m]", fontsize=8.5)
            else:
                a.tick_params(axis="y", labelleft=False)
            a.tick_params(labelsize=8)
        cbar = fig.colorbar(last_im, ax=[ax_t, ax_p], fraction=0.025, pad=0.02)
        cbar.ax.tick_params(labelsize=7.5)
        if idx == 0:
            ax_t.legend(loc="lower right", fontsize=7)

    title_str = (f"Mod3D .inv — Dashboard Validation & Category Showcase X-Z Sections "
                 f"(Best Checkpoint: Epoch {epoch}, g/cm³)" if epoch is not None
                 else "Mod3D .inv — Dashboard Validation & Category Showcase X-Z Sections [g/cm³]")
    fig.suptitle(title_str, fontsize=12, fontweight="bold")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return out_path


@torch.no_grad()
def export_vol3d_snapshot(
    model, op, device, grid, out_dir,
    epoch=None,
    is_best=True,
    clearance_clamp=None,
    samples_per_category=1,
    random_val=False,
    include_base=True,
    seed=4024,
    v6_physics=None,
    ground_only: bool = False,
    ground_clearance_range=None,
    line_drift_prob: float | None = None,
    flight_line_dropout: bool = True,
    bouguer_err_prob: float | None = None,
):
    """Evaluate dashboard validation/showcase samples and write 3D volume sidecars."""
    nx, ny, nz, _, _, dz = grid
    y_km = np.arange(ny) * dz / 1000.0
    _, is_v6, in_ch, clr_clamp = _infer_eval_model_cfg(model, clearance_clamp=clearance_clamp)
    if v6_physics is not None:
        is_v6 = bool(v6_physics)

    g_kw = dict(
        ground_only=ground_only, ground_clearance_range=ground_clearance_range,
        line_drift_prob=line_drift_prob, flight_line_dropout=flight_line_dropout,
    )
    cx, ct, _, cz, show_labels, c_dmodes = make_category_showcase(
        op, device, grid, seed=seed, in_channels=in_ch, clearance_clamp=clr_clamp,
        samples_per_category=samples_per_category, random_val=random_val, v6_physics=is_v6,
        return_detrend_modes=True, **g_kw,
    )

    if include_base:
        n_base = max(4, int(samples_per_category)) if int(samples_per_category) > 1 else 4
        s_seed = None if random_val else (seed - 2000 if seed else 2024)
        h_seed = None if random_val else (seed - 1000 if seed else 3024)
        sx, st, _, sz, s_dmodes = make_fixed_set(
            n_base, s_seed, op, device, grid, hard_prob=0.0, in_channels=in_ch, clearance_clamp=clr_clamp,
            v6_mode=is_v6, return_detrend_modes=True, bouguer_err_prob=bouguer_err_prob, **g_kw,
        )
        hx, ht, _, hz, h_dmodes = make_fixed_set(
            n_base, h_seed, op, device, grid, hard_prob=1.0, in_channels=in_ch, clearance_clamp=clr_clamp,
            v6_mode=is_v6, return_detrend_modes=True, bouguer_err_prob=bouguer_err_prob, **g_kw,
        )
        all_x = torch.cat([sx, hx, cx], dim=0)
        all_t = torch.cat([st, ht, ct], dim=0)
        all_z = torch.cat([sz, hz, cz], dim=0)
        all_dmodes = list(s_dmodes) + list(h_dmodes) + list(c_dmodes)
        base_tag_a = "Ground" if is_v6 else "Std"
        base_tag_b = "HardLarge" if is_v6 else "Hard"
        labels = (base_tag_a,) * n_base + (base_tag_b,) * n_base + show_labels
    else:
        all_x = cx
        all_t = ct
        all_z = cz
        all_dmodes = list(c_dmodes)
        labels = show_labels

    preds = []
    chunk_sz = 8
    for i in range(0, len(all_x), chunk_sz):
        preds.append(model(all_x[i:i + chunk_sz]))
    all_p = torch.cat(preds, dim=0)

    pred_f_chunks = []
    for i in range(0, len(all_p), chunk_sz):
        pred_f_chunks.append(op(all_p[i:i + chunk_sz], all_z[i:i + chunk_sz]))
    all_pf = torch.cat(pred_f_chunks, dim=0)
    all_pf = align_pred_field_to_obs_detrend(
        all_pf, all_x[:, 0:1].to(device=all_pf.device, dtype=all_pf.dtype), all_dmodes,
    )

    n_samples = len(all_x)
    vtrue_vols = [all_t[i, 0].detach().cpu().numpy() for i in range(n_samples)]
    vpred_vols = [all_p[i, 0].detach().cpu().numpy() for i in range(n_samples)]
    terr_xy_list = [all_x[i, 1].detach().cpu().numpy() * (nz * dz) for i in range(n_samples)]
    obs_fields = [all_x[i, 0].detach().cpu().numpy() for i in range(n_samples)]
    pred_fields = [all_pf[i, 0].detach().cpu().numpy() for i in range(n_samples)]
    sample_meta = []
    for i in range(n_samples):
        tv = vtrue_vols[i]
        _, _, iy_pk = np.unravel_index(np.argmax(np.abs(tv)), tv.shape)
        sample_meta.append({
            "id": i,
            "iy": int(iy_pk),
            "y_km": round(float(y_km[iy_pk]), 2),
            "vmax": round(float(np.abs(tv).max()), 3),
            "tag": str(labels[i]),
        })

    ep_num = int(epoch) if epoch is not None else 1
    write_vol3d_sidecars(
        out_dir, ep_num, nx, ny, nz, dz,
        vtrue_vols, vpred_vols, terr_xy_list, sample_meta,
        is_best=is_best, stride=0, write_meta=True,
        obs_fields=obs_fields, pred_fields=pred_fields,
    )
    return out_dir


def main():
    from dataset import ASPECT_MULTI, CLEARANCE_CLAMP_V6, NX, NY, NZ, CELL
    from forward import SubvoxelCapOperator, TerrainGravityOperator
    from model_swin3d import create_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--samples", type=int, default=64)
    ap.add_argument("--seed", type=int, default=12345)
    ap.add_argument("--hard-prob", type=float, default=0.0, help="fraction of harder/larger scenes in evaluation [0-1]")
    ap.add_argument("--v6-buckets", action="store_true", help="evaluate all 4 v6 stratified validation buckets")
    ap.add_argument("--v10-physics", action="store_true",
                    help="enable v10/v11 physics (salt_dome, correlated noise, quadratic bowl drift) in 4-bucket eval")
    ap.add_argument("--v12-physics", action="store_true",
                    help="enable v12 physical resolvability filtering (R_eq/d_obs >= 0.30) + v10 physics in 4-bucket eval")
    ap.add_argument("--export-examples", type=str, default="", help="save 16-sample dashboard Truth/Pred X-Z figure to PNG")
    ap.add_argument("--export-vol3d", type=str, default="", help="write 3D volume sidecar files (.json/.js) to directory for dashboard 3D mode")
    ap.add_argument("--samples-per-category", type=int, default=1, help="samples per category in showcase (default 1, e.g. 8 for full web demo)")
    ap.add_argument("--random-val", action="store_true", help="use random validation data for demo examples")
    ap.add_argument("--showcase-only", action="store_true", help="omit standard/base set and export only category showcase")
    ap.add_argument("--fgn-k", type=int, default=1,
                    help="v11 FGN ensemble draws per scene (1 = deterministic z=0; >=2 = ensemble mean + Fair CRPS + spread)")
    ap.add_argument("--ftg-mode", type=str, default=None, choices=["joint", "ftg_only", "gz_only", "mixed"],
                    help="v13 evaluation modality: joint, ftg_only, gz_only, or mixed (default: gz_only when --ground-only, else joint)")
    ap.add_argument("--ftg-height-m", type=float, default=80.0,
                    help="v13 airborne FTG drape height AGL [m] (default: 80.0)")
    ap.add_argument("--ftg-noise-e", type=float, default=3.0,
                    help="v13 airborne FTG noise RMS [Eotvos] (default: 3.0)")
    ap.add_argument("--ground-only", action="store_true",
                    help="evaluate on strict ground-only buckets (no aerial clearance, no flight-profile noise; auto-enabled for v13_ground checkpoints)")
    ap.add_argument("--ground-clearance-min", type=float, default=None,
                    help="minimum ground tripod clearance [m] in ground-only evaluation (default: 0.30)")
    ap.add_argument("--ground-clearance-max", type=float, default=None,
                    help="maximum ground tripod clearance [m] in ground-only evaluation (default: 0.45)")
    ap.add_argument("--line-drift-prob", type=float, default=None,
                    help="override 1D flight-line leveling drift probability in bucket evaluation (default: 0.0 when --ground-only)")
    ap.add_argument("--flight-line-dropout", action=argparse.BooleanOptionalAction, default=None,
                    help="include axis-aligned & oblique flight traverse-line dropout masks (default: disabled when --ground-only, enabled otherwise)")
    ap.add_argument("--bouguer-err-prob", type=float, default=None,
                    help="override relief-correlated Bouguer terrain clutter probability in bucket evaluation")
    default_dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    ap.add_argument("--device", default=default_dev)
    args = ap.parse_args()

    ck = torch.load(args.checkpoint, map_location="cpu")
    g = ck.get("grid", {"nx": NX, "ny": NY, "nz": NZ, "cell": CELL})
    grid = (g["nx"], g["ny"], g["nz"], g["cell"], g["cell"], g["cell"])
    arch = ck.get("arch", {})
    variant = str(arch.get("variant", "v5"))
    model = create_model(g["nx"], g["ny"], g["nz"], **arch)
    model.load_state_dict(ck["model_state_dict"])
    model.to(args.device).eval()
    is_v13_ground = variant == "v13_ground"
    is_v13 = variant == "v13"
    is_v7 = variant in ("v7", "v8", "v9", "v9.1", "v9.2", "v11", "v11.1", "v12", "v13", "v13_ground")
    is_v6_family = variant in ("v6", "v7", "v8", "v9", "v9.1", "v9.2", "v11", "v11.1", "v12", "v13", "v13_ground")
    ck_gcfg_raw = ck.get("ground_config") or {}
    eval_ground_only = bool(args.ground_only or is_v13_ground or ck_gcfg_raw.get("ground_only", False))
    # Only inherit ck_gcfg defaults when checkpoint regime matches eval_ground_only (avoid leaking mixed defaults into --ground-only)
    ck_gcfg = ck_gcfg_raw if (ck_gcfg_raw and bool(ck_gcfg_raw.get("ground_only", False)) == eval_ground_only) else {}
    g_clr_lo = float(
        args.ground_clearance_min
        if args.ground_clearance_min is not None
        else (ck_gcfg.get("ground_clearance_range", (0.30, 0.45))[0] if ck_gcfg else 0.30)
    )
    g_clr_hi = float(
        args.ground_clearance_max
        if args.ground_clearance_max is not None
        else (
            ck_gcfg.get("ground_clearance_range", (0.30, 0.45))[1]
            if ck_gcfg
            else (0.45 if eval_ground_only else 2.0)
        )
    )
    eval_g_range = (g_clr_lo, max(g_clr_lo, g_clr_hi)) if (
        eval_ground_only or args.ground_clearance_min is not None or args.ground_clearance_max is not None
    ) else None
    eval_ld = (
        float(args.line_drift_prob) if args.line_drift_prob is not None
        else (float(ck_gcfg.get("line_drift_prob", 0.0)) if eval_ground_only else (
            float(ck_gcfg["line_drift_prob"]) if "line_drift_prob" in ck_gcfg else None
        ))
    )
    eval_fld = (
        bool(args.flight_line_dropout) if args.flight_line_dropout is not None
        else (bool(ck_gcfg.get("flight_line_dropout", False)) if eval_ground_only else bool(ck_gcfg.get("flight_line_dropout", True)))
    )
    eval_bg = (
        float(args.bouguer_err_prob) if args.bouguer_err_prob is not None
        else (
            float(ck_gcfg["bouguer_err_prob"]) if "bouguer_err_prob" in ck_gcfg
            else (0.25 if (eval_ground_only and (is_v13 or is_v13_ground)) else (0.0 if eval_ground_only else None))
        )
    )
    h_min = (-max(25.0, g_clr_hi + 5.0)) if eval_ground_only else (-220.0 if is_v6_family else -85.0)
    op = TerrainGravityOperator(*grid, h_min=h_min).to(args.device)
    clr_clamp = CLEARANCE_CLAMP_V6 if is_v6_family else 4.0
    in_ch = 13 if is_v13 else (int(getattr(model, "in_channels", 6)) if is_v7 else (5 if variant in ("v5", "v6") else 2))
    if args.export_examples or args.export_vol3d:
        g_exp_kw = dict(
            ground_only=eval_ground_only, ground_clearance_range=eval_g_range,
            line_drift_prob=eval_ld, flight_line_dropout=eval_fld, bouguer_err_prob=eval_bg,
        )
        if args.export_examples:
            out_p = export_examples_figure(model, op, args.device, grid, args.export_examples,
                                           epoch=ck.get("epoch"), clearance_clamp=clr_clamp, **g_exp_kw)
            print(f"Exported examples grid to {out_p}")
        if args.export_vol3d:
            out_d = export_vol3d_snapshot(
                model, op, args.device, grid, args.export_vol3d,
                epoch=ck.get("epoch"), is_best=True, clearance_clamp=clr_clamp,
                samples_per_category=args.samples_per_category,
                random_val=args.random_val,
                include_base=not args.showcase_only,
                **g_exp_kw,
            )
            print(f"Exported 3D volume sidecars to {out_d}")
        return
    if args.v6_buckets or is_v6_family:
        n_pb = max(4, args.samples // 4)
        op_bank = {i: TerrainGravityOperator(g["nx"], g["ny"], g["nz"], g["cell"], g["cell"], g["cell"] * a, h_min=h_min).to(args.device)
                   for i, a in enumerate(ASPECT_MULTI)}
        cap_bank = {
            i: SubvoxelCapOperator(g["nx"], g["ny"], g["cell"], g["cell"], g["cell"] * a).to(args.device)
            for i, a in enumerate(ASPECT_MULTI)
        }
        buckets = make_v6_val_buckets(
            n_pb, args.seed, op, op_bank, args.device, grid,
            subvox_cap_bank=cap_bank, in_channels=in_ch,
            v10_physics=bool(args.v10_physics), v12_physics=bool(args.v12_physics),
            ground_only=eval_ground_only,
            ground_clearance_range=eval_g_range,
            line_drift_prob=eval_ld,
            flight_line_dropout=eval_fld,
            bouguer_err_prob=eval_bg,
        )
        if is_v13:
            eff_ftg_mode = args.ftg_mode if args.ftg_mode is not None else ("gz_only" if eval_ground_only else "joint")
            from v13.data import attach_v13_ftg_to_buckets
            from v13.pohanka import TerrainPohankaFTGOperator
            ftg_bank = {
                i: TerrainPohankaFTGOperator(g["nx"], g["ny"], g["nz"], g["cell"], g["cell"], g["cell"] * a, h_min=-220.0).to(args.device)
                for i, a in enumerate(ASPECT_MULTI)
            }
            ftg_canon = ftg_bank[list(ASPECT_MULTI).index(1.0)] if 1.0 in ASPECT_MULTI else ftg_bank[0]
            attach_v13_ftg_to_buckets(
                buckets, ftg_bank, ftg_canon, mode=eff_ftg_mode,
                air_clearance_m=float(args.ftg_height_m), noise_e=float(args.ftg_noise_e),
                seed=7024 + int(args.seed),
            )
        use_fgn_eval = int(args.fgn_k) >= 2 and hasattr(model, "forward_ensemble")
        fgn_crit = None
        if use_fgn_eval:
            from losses import CompoundInversionLoss
            fgn_crit = CompoundInversionLoss()
        with torch.no_grad():
            chunk_idx = 0
            for bname, chunks in buckets.items():
                agg = {}
                w_agg = {}
                for ch in chunks:
                    chunk_idx += 1
                    n_c = ch["truth"].shape[0]
                    if use_fgn_eval:
                        k_eval = int(args.fgn_k)
                        gen = torch.Generator(device="cpu").manual_seed(9024 + args.seed + chunk_idx)
                        fgn_dim = int(getattr(model, "fgn_dim", 32))
                        z_eval = torch.randn((n_c * k_eval, fgn_dim), generator=gen).to(
                            device=ch["x"].device, dtype=ch["x"].dtype,
                        )
                        v_bs = max(1, 4 // k_eval)
                        if n_c <= v_bs:
                            preds_k, aux_k = model.forward_ensemble(
                                ch["x"], k=k_eval, return_aux=True, z_noise=z_eval,
                            )
                        else:
                            pk_parts, ak_parts = [], []
                            for vi in range(0, n_c, v_bs):
                                vj = min(n_c, vi + v_bs)
                                pk_i, ak_i = model.forward_ensemble(
                                    ch["x"][vi:vj], k=k_eval, return_aux=True,
                                    z_noise=z_eval[vi * k_eval:vj * k_eval],
                                )
                                pk_parts.append(pk_i)
                                if ak_i is not None:
                                    ak_parts.append(ak_i)
                            preds_k = torch.cat(pk_parts, dim=1)
                            if ak_parts:
                                aux_k = {}
                                for ak_key, ak_v0 in ak_parts[0].items():
                                    if isinstance(ak_v0, torch.Tensor):
                                        aux_k[ak_key] = torch.cat([d_i[ak_key] for d_i in ak_parts], dim=0)
                                    else:
                                        aux_k[ak_key] = ak_v0
                            else:
                                aux_k = None
                        pred = preds_k.mean(dim=0)
                        log_var_eval = torch.log(preds_k.var(dim=0, unbiased=True).clamp_min(1e-6))
                        met, met_cnt = compute_metrics(
                            pred, ch["truth"], ch["clean"], ch["z_obs"], ch["op"], ch["dz"],
                            unit_id=ch["unit_id"], detrend_modes=ch.get("detrend_modes"),
                            return_counts=True,
                        )
                        sub_m = aux_k["mask"][::int(args.fgn_k)] if (aux_k is not None and "mask" in aux_k) else None
                        occ_k = (
                            aux_k["occ"].reshape(n_c, int(args.fgn_k), *aux_k["occ"].shape[1:]).permute(1, 0, 2, 3, 4, 5).contiguous()
                            if (aux_k is not None and aux_k.get("occ") is not None) else None
                        )
                        l_crps, sprd = fgn_crit.compute_fair_crps_loss(
                            preds_k, ch["truth"], sub_mask=sub_m, unit_id=ch["unit_id"], occ_k=occ_k,
                        )
                        met["fair_crps"] = float(l_crps.item())
                        met["ens_spread"] = float(sprd.item())
                        mem_halos = []
                        for kk in range(int(args.fgn_k)):
                            m_kk = compute_metrics(
                                preds_k[kk], ch["truth"], ch["clean"], ch["z_obs"], ch["op"], ch["dz"],
                                unit_id=ch["unit_id"], detrend_modes=ch.get("detrend_modes"),
                            )
                            if not np.isnan(m_kk.get("halo_opp", float("nan"))):
                                mem_halos.append(float(m_kk["halo_opp"]))
                        if mem_halos:
                            met["member_halo_opp"] = float(sum(mem_halos) / len(mem_halos))
                        cal = compute_calibration_metrics(
                            pred, ch["truth"], log_var_eval, terrain=ch["terrain"], dz=ch["dz"],
                        )
                    else:
                        out = model(ch["x"], return_aux=True)
                        pred, aux = (out[0], out[1]) if isinstance(out, tuple) else (out, {})
                        met, met_cnt = compute_metrics(
                            pred, ch["truth"], ch["clean"], ch["z_obs"], ch["op"], ch["dz"],
                            unit_id=ch["unit_id"], detrend_modes=ch.get("detrend_modes"),
                            return_counts=True,
                        )
                        cal = compute_calibration_metrics(pred, ch["truth"], aux.get("log_var"), terrain=ch["terrain"], dz=ch["dz"])
                    met.update(cal)
                    if is_v13 and "ftg_op" in ch and "ftg_clean" in ch:
                        ftg_pred = ch["ftg_op"](pred, ch["z_obs_ftg"])
                        ftg_ref = ch["ftg_clean"]
                        ftg_err = (ftg_pred - ftg_ref).flatten(1)
                        ftg_den = ftg_ref.flatten(1)
                        met["ftg_rel_misfit"] = float((torch.linalg.norm(ftg_err, dim=1) / torch.linalg.norm(ftg_den, dim=1).clamp_min(1e-6)).mean().item())
                        gzz_err = (ftg_pred[:, 0:1] - ftg_ref[:, 0:1]).flatten(1)
                        gzz_den = ftg_ref[:, 0:1].flatten(1)
                        met["gzz_rel_misfit"] = float((torch.linalg.norm(gzz_err, dim=1) / torch.linalg.norm(gzz_den, dim=1).clamp_min(1e-6)).mean().item())
                    for k, v in met.items():
                        if not np.isnan(v):
                            w_k = met_cnt.get(k, n_c)
                            if w_k > 0:
                                agg[k] = agg.get(k, 0.0) + v * w_k
                                w_agg[k] = w_agg.get(k, 0) + w_k
                line = " | ".join(
                    f"{k}={agg[k] / w_agg[k]:.4f}" for k in sorted(agg) if w_agg.get(k, 0) > 0
                )
                print(f"[{bname}] {line}")
        return
    x, truth, clean, z_obs = make_fixed_set(
        args.samples, args.seed, op, args.device, grid,
        hard_prob=args.hard_prob, in_channels=in_ch, clearance_clamp=clr_clamp,
    )
    preds = []
    with torch.no_grad():
        for i in range(0, args.samples, 8):
            preds.append(model(x[i:i + 8]))
    pred = torch.cat(preds)
    pred_proj = project_amplitude(pred, x[:, :1], z_obs, op)
    rows = {"network": compute_metrics(pred, truth, clean, z_obs, op, g["cell"]),
            "network (proj)": compute_metrics(pred_proj, truth, clean, z_obs, op, g["cell"]),
            "zero predictor": compute_metrics(torch.zeros_like(truth), truth, clean, z_obs, op, g["cell"])}
    keys = list(rows["network"].keys())
    print(f"{'':16s}" + "".join(f"{k:>16s}" for k in keys))
    for name, r in rows.items():
        print(f"{name:16s}" + "".join(f"{r[k]:16.4f}" for k in keys))


if __name__ == "__main__":
    main()
