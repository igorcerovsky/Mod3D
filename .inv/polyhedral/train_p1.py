"""Training, validation, and evolution preview script for Phase-1 (`p1`) Polyhedral Neural Amoeba.

Run from ``.inv/`` or anywhere using Mod3D's Python venv::

    .inv/python/.venv/bin/python -m polyhedral.train_p1 --epochs 60 --steps 250 --save-dir .inv/polyhedral/checkpoints_p1
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

# Allow direct script execution (`python .inv/polyhedral/train_p1.py`) as well as `-m polyhedral.train_p1`,
# and propagate `_PARENT_DIR` to macOS `spawn` DataLoader workers via PYTHONPATH.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)
_cur_pp = os.environ.get("PYTHONPATH", "")
if _PARENT_DIR not in _cur_pp.split(os.pathsep):
    os.environ["PYTHONPATH"] = f"{_PARENT_DIR}{os.pathsep}{_cur_pp}" if _cur_pp else _PARENT_DIR

from polyhedral.amoeba import AmoebaConfig, amoeba_batch_forward_gz, rasterize_decoded_amoeba
from polyhedral.dashboard_p1 import PolyhedralDashboardMonitor
from polyhedral.dataset_p1 import PolyhedralSceneDataset, synthesize_p1_batch
from polyhedral.losses_p1 import PolyhedralAmoebaLoss, hungarian_match_amoebas
from polyhedral.model_p1 import PolyhedralAmoebaNet, polish_amoeba_state


def resolve_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _update_ema(ema_model: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    with torch.no_grad():
        for p_ema, p in zip(ema_model.parameters(), model.parameters()):
            p_ema.lerp_(p, 1.0 - decay)
        for b_ema, b in zip(ema_model.buffers(), model.buffers()):
            b_ema.copy_(b)


def _atomic_torch_save(payload: dict, path: str) -> None:
    tmp_path = path + ".tmp"
    torch.save(payload, tmp_path)
    os.replace(tmp_path, path)


def _atomic_json_save(obj, path: str) -> None:
    tmp_path = path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    os.replace(tmp_path, path)


def _compute_voxel_iou(pred_vol: torch.Tensor, gt_vol: torch.Tensor, thresh: float = 0.05) -> float:
    """Sign-aware 3D volumetric IoU on Mod3D's (32, 64, 64) voxel grid."""
    p_pos = pred_vol > thresh
    g_pos = gt_vol > thresh
    p_neg = pred_vol < -thresh
    g_neg = gt_vol < -thresh
    inter = int((p_pos & g_pos).sum().item() + (p_neg & g_neg).sum().item())
    union = int((p_pos | g_pos).sum().item() + (p_neg | g_neg).sum().item())
    return float(inter) / float(max(1, union))


@torch.no_grad()
def _save_evolution_preview(
    out_path: str,
    sample_batch: dict[str, torch.Tensor],
    model_out: dict,
    cfg: AmoebaConfig,
    epoch: int,
    val_summary: dict,
) -> None:
    """Render a crisp 2x4 evolution monitor PNG showing gz fit and t=0..T amoeba growth/shrink."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    bi = 0
    obs = sample_batch["obs_gz"][bi, 0].detach().cpu().numpy()
    clean = sample_batch["clean_gz"][bi, 0].detach().cpu().numpy()
    terrain = sample_batch["terrain"][bi, 0].detach().cpu().numpy()
    h_n, w_n = obs.shape
    traj = model_out["trajectory"]
    n_steps = len(traj)

    pred_final = traj[-1]["gz_pred"][bi].reshape(h_n, w_n).detach().cpu().numpy()
    res_final = obs - pred_final

    # Choose Y-slice passing through the primary ground-truth body centroid
    gt_dec = sample_batch["gt_dec"]
    gt_mask = sample_batch["gt_mask"][bi].detach().cpu().numpy()
    active_gt = [i for i, m in enumerate(gt_mask) if m > 0.5]
    if active_gt:
        y_cut_m = float(gt_dec["centroid"][bi, active_gt[0], 1].detach().cpu().item())
    else:
        y_cut_m = 0.5 * cfg.domain_y_m
    iy_cut = int(np.clip(round((y_cut_m / cfg.domain_y_m) * (w_n - 1)), 0, w_n - 1))
    xs_line = np.linspace(0.0, cfg.domain_x_m, h_n)
    terr_line = terrain[:, iy_cut]

    vmax = max(0.2, float(np.max(np.abs(obs))))
    rmax = max(0.05, float(np.max(np.abs(res_final))))

    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8.2), dpi=135)
    fig.patch.set_facecolor("#0f172a")
    for ax in axes.ravel():
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        for sp in ax.spines.values():
            sp.set_color("#334155")

    # Row 0: Obs gz, Pred gz, Residual gz, Step Misfit Curve
    extent_xy = [0.0, cfg.domain_y_m, 0.0, cfg.domain_x_m]
    im0 = axes[0, 0].imshow(obs, origin="lower", extent=extent_xy, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[0, 0].set_title(f"Obs gz [mGal] (Ep {epoch})", color="#f8fafc", fontsize=10)
    axes[0, 0].set_xlabel("Y [m]", color="#94a3b8", fontsize=8)
    axes[0, 0].set_ylabel("X [m]", color="#94a3b8", fontsize=8)
    fig.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)

    im1 = axes[0, 1].imshow(pred_final, origin="lower", extent=extent_xy, cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    axes[0, 1].set_title(f"Pred gz t={n_steps - 1} [mGal]", color="#f8fafc", fontsize=10)
    axes[0, 1].set_xlabel("Y [m]", color="#94a3b8", fontsize=8)
    fig.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)

    im2 = axes[0, 2].imshow(res_final, origin="lower", extent=extent_xy, cmap="PuOr_r", vmin=-rmax, vmax=rmax)
    axes[0, 2].set_title("Residual (Obs - Pred) [mGal]", color="#f8fafc", fontsize=10)
    axes[0, 2].set_xlabel("Y [m]", color="#94a3b8", fontsize=8)
    fig.colorbar(im2, ax=axes[0, 2], fraction=0.046, pad=0.04)

    # Misfit progression across steps (both sample and full validation mean)
    steps_x = list(range(n_steps))
    val_misfits = [val_summary.get(f"misfit_t{t}", float("nan")) for t in steps_x]
    samp_rms = max(0.05, float(np.sqrt(np.mean(clean ** 2))))
    samp_misfits = [
        float(np.sqrt(np.mean((traj[t]["gz_pred"][bi].reshape(h_n, w_n).detach().cpu().numpy() - clean) ** 2)) / samp_rms)
        for t in steps_x
    ]
    axes[0, 3].plot(steps_x, val_misfits, "-o", color="#38bdf8", lw=2.0, label="Val mean misfit")
    axes[0, 3].plot(steps_x, samp_misfits, "--s", color="#f59e0b", lw=1.6, label="Preview scene")
    axes[0, 3].set_xticks(steps_x)
    axes[0, 3].set_xticklabels([f"t={t}" for t in steps_x])
    axes[0, 3].set_ylabel("Rel L2 Misfit", color="#94a3b8", fontsize=8)
    axes[0, 3].set_title(
        f"Grow/Shrink Fit | IoU={val_summary.get('iou_3d', 0.0):.3f} | |dz|={val_summary.get('ctr_dz', 0.0):.0f}m",
        color="#f8fafc", fontsize=9.5,
    )
    axes[0, 3].grid(True, color="#1e293b", lw=0.7)
    axes[0, 3].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=8)

    # Row 1: XZ cross-section projection at 4 key steps (t=0 seed -> intermediate -> final)
    show_steps = sorted(set([0, min(1, n_steps - 1), max(0, n_steps // 2), n_steps - 1]))
    while len(show_steps) < 4:
        show_steps.append(n_steps - 1)
    show_steps = show_steps[:4]

    def _draw_body_xz(ax, dec_dict, idx_k: int, color: str, ls: str, lw: float, fill_alpha: float, label: str = ""):
        z_s = dec_dict["z_all"][bi, idx_k].detach().cpu().numpy()     # (S,)
        xy_s = dec_dict["xy"][bi, idx_k].detach().cpu().numpy()       # (S, 2)
        rad_s = dec_dict["radii"][bi, idx_k].detach().cpu().numpy()   # (S, M)
        # X-extent at angle 0 (+x) and angle M//2 (-x)
        m_n = rad_s.shape[1]
        x_right = xy_s[:, 0] + rad_s[:, 0]
        x_left = xy_s[:, 0] - rad_s[:, m_n // 2]
        poly_x = np.concatenate([x_right, x_left[::-1], x_right[:1]])
        poly_z = np.concatenate([z_s, z_s[::-1], z_s[:1]])
        if fill_alpha > 0.0:
            ax.fill(poly_x, poly_z, color=color, alpha=fill_alpha)
        ax.plot(poly_x, poly_z, color=color, linestyle=ls, linewidth=lw, label=label)

    for col_i, st_i in enumerate(show_steps):
        ax = axes[1, col_i]
        ax.fill_between(xs_line, 0.0, terr_line, color="#1e293b", alpha=0.85)
        ax.plot(xs_line, terr_line, color="#94a3b8", lw=1.2)
        # Ground-truth bodies (dashed emerald / rose)
        for gm in active_gt:
            g_rho = float(gt_dec["rho"][bi, gm].detach().cpu().item())
            g_col = "#fb7185" if g_rho >= 0 else "#38bdf8"
            _draw_body_xz(ax, gt_dec, gm, g_col, "--", 1.8, 0.08, label=f"GT {g_rho:+.2f}")
        # Predicted active amoebas at step st_i (fallback to top slot if none >= 0.5 early in training)
        dec_t = traj[st_i]["decoded"]
        probs = dec_t["exist_prob"][bi].detach().cpu().numpy()
        draw_pks = [pk for pk in range(len(probs)) if probs[pk] >= 0.5]
        if not draw_pks and len(probs) > 0 and float(np.max(probs)) >= 0.25:
            draw_pks = [int(np.argmax(probs))]
        for pk in draw_pks:
            p_rho = float(dec_t["rho"][bi, pk].detach().cpu().item())
            p_col = "#f97316" if p_rho >= 0 else "#22d3ee"
            _draw_body_xz(ax, dec_t, pk, p_col, "-", 2.0, 0.24 * float(probs[pk]), label=f"P{pk} {p_rho:+.2f} (p={probs[pk]:.2f})")

        ax.set_xlim(0.0, cfg.domain_x_m)
        ax.set_ylim(cfg.z_floor_m, 0.0)
        tag = "Seed" if st_i == 0 else ("Final" if st_i == n_steps - 1 else "Grow/Shrink")
        ax.set_title(f"XZ Evolution t={st_i} ({tag}) | mis={samp_misfits[st_i]:.3f}", color="#f8fafc", fontsize=9.5)
        ax.set_xlabel("X [m]", color="#94a3b8", fontsize=8)
        if col_i == 0:
            ax.set_ylabel("Depth Z [m]", color="#94a3b8", fontsize=8)
        ax.grid(True, color="#1e293b", lw=0.6)
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(handles[:5], labels[:5], loc="lower right", facecolor="#0f172a", edgecolor="#334155", labelcolor="#e2e8f0", fontsize=7)

    fig.tight_layout()
    fig.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)


_WLOSS_NAMES = ("data", "geom", "rho", "exist", "salience", "smooth", "repulse", "prior", "mono", "binary")


def _concat_decoded_list(dec_list: list[dict[str, torch.Tensor]], max_n: int) -> dict[str, torch.Tensor]:
    out = {}
    for k in dec_list[0].keys():
        out[k] = torch.cat([d[k].detach().cpu() for d in dec_list], dim=0)[:max_n]
    return out


def _concat_vis_bundles(
    syn_list: list[dict[str, torch.Tensor]],
    out_list: list[dict],
    pol_list: list[dict] | None,
    max_n: int,
) -> tuple[dict[str, torch.Tensor], dict, dict | None]:
    vis_syn = {
        "obs_gz": torch.cat([s["obs_gz"].detach().cpu() for s in syn_list], dim=0)[:max_n],
        "clean_gz": torch.cat([s["clean_gz"].detach().cpu() for s in syn_list], dim=0)[:max_n],
        "terrain": torch.cat([s["terrain"].detach().cpu() for s in syn_list], dim=0)[:max_n],
        "stations": torch.cat([s["stations"].detach().cpu() for s in syn_list], dim=0)[:max_n],
        "prior_vec": torch.cat([s["prior_vec"].detach().cpu() for s in syn_list], dim=0)[:max_n],
        "gt_mask": torch.cat([s["gt_mask"].detach().cpu() for s in syn_list], dim=0)[:max_n],
        "gt_dec": _concat_decoded_list([s["gt_dec"] for s in syn_list], max_n),
    }
    if all("scene_type_id" in s for s in syn_list):
        vis_syn["scene_type_id"] = torch.cat([s["scene_type_id"].detach().cpu() for s in syn_list], dim=0)[:max_n]
    if all("terrain_type_id" in s for s in syn_list):
        vis_syn["terrain_type_id"] = torch.cat([s["terrain_type_id"].detach().cpu() for s in syn_list], dim=0)[:max_n]
    n_steps = len(out_list[0]["trajectory"])
    traj = []
    for t in range(n_steps):
        traj.append({
            "step": t,
            "decoded": _concat_decoded_list([o["trajectory"][t]["decoded"] for o in out_list], max_n),
            "gz_pred": torch.cat([o["trajectory"][t]["gz_pred"].detach().cpu() for o in out_list], dim=0)[:max_n],
        })
    vis_out = {"trajectory": traj, "final": traj[-1]}
    vis_pol = None
    if pol_list and len(pol_list) == len(syn_list):
        vis_pol = {
            "decoded": _concat_decoded_list([p["decoded"] for p in pol_list], max_n),
            "gz_pred": torch.cat([p["gz_pred"].detach().cpu() for p in pol_list], dim=0)[:max_n],
        }
    return vis_syn, vis_out, vis_pol


@torch.no_grad()
def evaluate_p1(
    model: PolyhedralAmoebaNet,
    criterion: PolyhedralAmoebaLoss,
    val_batches: list[dict[str, torch.Tensor]],
    cfg: AmoebaConfig,
    iou_max_samples: int = 16,
    polish_steps: int = 0,
    vis_max_samples: int = 12,
) -> tuple[dict[str, float], dict, tuple[dict[str, torch.Tensor], dict, dict | None] | None]:
    """Run deterministic validation across fixed scenes, returning summary metrics, first output, and vis bundle."""
    model.eval()
    n_evo = model.n_evo_steps
    accum: dict[str, float] = {
        "loss": 0.0,
        "geom": 0.0,
        "rho_loss": 0.0,
        "exist": 0.0,
        "rho_mae": 0.0,
        "ctr_xy": 0.0,
        "ctr_dz": 0.0,
        "cnt_acc": 0.0,
        "iou_3d": 0.0,
        "misfit_hard": 0.0,
        "misfit_drop": 0.0,
    }
    for wn in _WLOSS_NAMES:
        accum[f"wloss_{wn}"] = 0.0
    for t in range(n_evo + 1):
        accum[f"misfit_t{t}"] = 0.0
    if polish_steps > 0:
        accum["polish_misfit"] = 0.0
        accum["polish_iou"] = 0.0

    n_batches = len(val_batches)
    n_scenes = 0
    n_matched_total = 0
    n_iou_done = 0
    n_pol_scenes = 0
    first_out = None
    vis_syns: list[dict[str, torch.Tensor]] = []
    vis_outs: list[dict] = []
    vis_pols: list[dict] = []
    vis_collected = 0

    for bi_idx, syn in enumerate(val_batches):
        b_sz = int(syn["obs_gz"].shape[0])
        out = model(syn["obs_gz"], syn["terrain"], syn["stations"], prior_vec=syn["prior_vec"])
        if first_out is None:
            first_out = out
        loss, stats = criterion(
            out["trajectory"], syn["clean_gz"], syn["gt_dec"], syn["gt_mask"], syn["prior_vec"],
            salience_tok=out.get("salience_tok"), tok_coords_01=out.get("tok_coords_01"),
        )

        accum["loss"] += float(loss.item()) * b_sz
        accum["geom"] += stats["geom"] * b_sz
        accum["rho_loss"] += stats["rho"] * b_sz
        accum["exist"] += stats["exist"] * b_sz
        accum["misfit_drop"] += stats["misfit_drop"] * b_sz
        for wn in _WLOSS_NAMES:
            accum[f"wloss_{wn}"] += stats.get(f"w_{wn}", 0.0) * b_sz
        for t in range(n_evo + 1):
            accum[f"misfit_t{t}"] += stats[f"misfit_t{t}"] * b_sz

        final_dec = out["final"]["decoded"]
        matches = hungarian_match_amoebas(final_dec, syn["gt_dec"], syn["gt_mask"], cfg)
        n_scenes += b_sz
        need_vis = vis_max_samples > 0 and vis_collected < vis_max_samples
        if need_vis:
            vis_syns.append(syn)
            vis_outs.append(out)
            vis_collected += b_sz

        # Hard-gated misfit: field of exactly the bodies that get exported (p >= 0.5, full density)
        hard_dec = dict(final_dec)
        hard_dec["exist_prob"] = (final_dec["exist_prob"] >= 0.5).to(final_dec["exist_prob"].dtype)
        gz_hard, _ = amoeba_batch_forward_gz(
            hard_dec, model.faces, syn["stations"], station_chunk=model.station_chunk, use_exist_gate=True,
        )
        clean_hf = syn["clean_gz"].reshape(b_sz, -1)
        rms_h = torch.sqrt(clean_hf.pow(2).mean(dim=1) + 1e-12).clamp_min(0.05)
        accum["misfit_hard"] += float((torch.sqrt((gz_hard - clean_hf).pow(2).mean(dim=1) + 1e-12) / rms_h).sum().item())

        for bi in range(b_sz):
            n_gt = int((syn["gt_mask"][bi] > 0.5).sum().item())
            n_pr = int((final_dec["exist_prob"][bi] >= 0.5).sum().item())
            if n_gt == n_pr:
                accum["cnt_acc"] += 1.0

            p_idx, g_idx = matches[bi]
            for pk, gm in zip(p_idx, g_idx):
                n_matched_total += 1
                accum["rho_mae"] += float((final_dec["rho"][bi, pk] - syn["gt_dec"]["rho"][bi, gm]).abs().item())
                p_c = final_dec["centroid"][bi, pk]
                g_c = syn["gt_dec"]["centroid"][bi, gm]
                accum["ctr_xy"] += float(torch.hypot(p_c[0] - g_c[0], p_c[1] - g_c[1]).item())
                accum["ctr_dz"] += float((p_c[2] - g_c[2]).abs().item())

            if n_iou_done < iou_max_samples:
                p_vol = rasterize_decoded_amoeba(final_dec, batch_idx=bi, exist_thresh=0.5, terrain_hw=syn["terrain"])
                g_vol = rasterize_decoded_amoeba(syn["gt_dec"], batch_idx=bi, exist_thresh=0.5, terrain_hw=syn["terrain"])
                accum["iou_3d"] += _compute_voxel_iou(p_vol, g_vol)
                n_iou_done += 1

        if polish_steps > 0 and (bi_idx == 0 or need_vis):
            with torch.enable_grad():
                pol = polish_amoeba_state(
                    out["final"]["state"], syn["obs_gz"], syn["terrain"], syn["stations"],
                    cfg, prior_vec=syn["prior_vec"], steps=polish_steps,
                    station_chunk=model.station_chunk,
                )
            if need_vis:
                vis_pols.append(pol)
            clean_f = syn["clean_gz"].reshape(b_sz, -1)
            rms = torch.sqrt(clean_f.pow(2).mean(dim=1) + 1e-12).clamp_min(0.05)
            p_mis = (torch.sqrt((pol["gz_pred"] - clean_f).pow(2).mean(dim=1) + 1e-12) / rms).sum().item()
            accum["polish_misfit"] += float(p_mis)
            pol_ious = [
                _compute_voxel_iou(
                    rasterize_decoded_amoeba(pol["decoded"], batch_idx=bi, exist_thresh=0.5, terrain_hw=syn["terrain"]),
                    rasterize_decoded_amoeba(syn["gt_dec"], batch_idx=bi, exist_thresh=0.5, terrain_hw=syn["terrain"]),
                )
                for bi in range(b_sz)
            ]
            accum["polish_iou"] += float(sum(pol_ious))
            n_pol_scenes += b_sz

    denom_s = max(1, n_scenes)
    res = {
        "loss": accum["loss"] / denom_s,
        "geom": accum["geom"] / denom_s,
        "rho_loss": accum["rho_loss"] / denom_s,
        "exist": accum["exist"] / denom_s,
        "misfit_drop": accum["misfit_drop"] / denom_s,
        "cnt_acc": accum["cnt_acc"] / denom_s,
        "rho_mae": accum["rho_mae"] / max(1, n_matched_total),
        "ctr_xy": accum["ctr_xy"] / max(1, n_matched_total),
        "ctr_dz": accum["ctr_dz"] / max(1, n_matched_total),
        "iou_3d": accum["iou_3d"] / max(1, n_iou_done),
        "misfit_hard": accum["misfit_hard"] / denom_s,
    }
    for wn in _WLOSS_NAMES:
        res[f"wloss_{wn}"] = accum[f"wloss_{wn}"] / denom_s
    for t in range(n_evo + 1):
        res[f"misfit_t{t}"] = accum[f"misfit_t{t}"] / denom_s
    if polish_steps > 0 and n_pol_scenes > 0:
        res["polish_misfit"] = accum["polish_misfit"] / n_pol_scenes
        res["polish_iou"] = accum["polish_iou"] / n_pol_scenes

    # Selection uses the hard-gated misfit (what the exported model actually produces)
    final_mis = res["misfit_hard"]
    res["sel"] = (
        0.50 * res["iou_3d"]
        + 0.30 * max(0.0, 1.0 - final_mis)
        + 0.20 * max(0.0, 1.0 - res["rho_mae"])
    )
    vis_bundle = _concat_vis_bundles(vis_syns, vis_outs, vis_pols if vis_pols else None, vis_max_samples) if vis_syns else None
    return res, first_out, vis_bundle


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Phase-1 (p1) Polyhedral Neural Amoeba")
    p.add_argument("--epochs", type=int, default=60,
                   help="Schedule length. Fresh run / --warm-restart: new schedule of this many epochs. "
                        "Plain --resume: continues the checkpoint's original schedule (this flag is used only "
                        "for checkpoints saved before schedule metadata existed).")
    p.add_argument("--steps", type=int, default=200, help="Optimizer batches per epoch (before grad-accum)")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--min-lr", type=float, default=1.0e-5)
    p.add_argument("--warmup-epochs", type=int, default=3)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--grad-clip", type=float, default=2.0)
    p.add_argument("--ema-decay", type=float, default=0.995)

    p.add_argument("--grid-n", type=int, default=24)
    p.add_argument("--min-bodies", type=int, default=1)
    p.add_argument("--max-bodies", type=int, default=3)
    p.add_argument("--max-slots", type=int, default=4)
    p.add_argument("--evo-steps", type=int, default=4)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--slice-cross-attn", action="store_true",
                   help="Enable cross-body slice-level attention with relative 3D geometric bias (+~66.7K params)")
    p.add_argument("--station-chunk", type=int, default=192)
    p.add_argument("--prior-dropout", type=float, default=0.35)
    p.add_argument("--hard-prob", type=float, default=0.55,
                   help="Fraction of scenes drawn from v14-style hard structural geology regimes")
    p.add_argument("--clutter-prob", type=float, default=0.75,
                   help="Probability of adding smooth correlated 2D geological background clutter to obs_gz")
    p.add_argument("--workers", type=int, default=2)

    p.add_argument("--val-samples", type=int, default=32)
    p.add_argument("--val-iou-samples", type=int, default=32)
    p.add_argument("--polish-eval-steps", type=int, default=0, help="If >0, run test-time Pohanka polish on val batch 0")
    p.add_argument("--lambda-binary", type=float, default=0.5,
                   help="Final weight of the p(1-p) existence-binarization penalty (ramped in, see --binary-ramp)")
    p.add_argument("--binary-ramp", type=float, nargs=2, default=(0.4, 0.8), metavar=("START", "END"),
                   help="Schedule fractions where the binarization penalty ramps 0 -> --lambda-binary")

    p.add_argument("--save-dir", type=str, default="./checkpoints_p1")
    p.add_argument("--vol3d-stride", type=int, default=10, help="Epoch stride for saving 3D dashboard keyframe snapshots")
    p.add_argument("--dashboard-samples", type=int, default=12, help="Number of validation scenes tracked in interactive dashboard")
    p.add_argument("--refresh-sec", type=int, default=30, help="Default dashboard live auto-refresh interval [s]")
    p.add_argument("--no-dashboard", action="store_true", help="Disable interactive HTML5/WebGL2 dashboard sidecar output")
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--warm-restart", action="store_true")
    p.add_argument("--reset-best", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="auto")
    return p


def main(argv: list[str] | None = None) -> None:
    raw_argv = sys.argv[1:] if argv is None else list(argv)
    args = build_argparser().parse_args(argv)
    explicit_evo_steps = any(a == "--evo-steps" or a.startswith("--evo-steps=") for a in raw_argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    device = resolve_device(args.device)
    cfg = AmoebaConfig()

    # Load checkpoint first so architecture-defining settings come from it, not the CLI
    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if "cfg" in ckpt and isinstance(ckpt["cfg"], dict):
            cfg = AmoebaConfig(**ckpt["cfg"])
        mk = ckpt.get("model_kwargs", {})
        for key, attr in (("max_slots", "max_slots"), ("d_model", "d_model")):
            if key in mk and int(mk[key]) != int(getattr(args, attr)):
                print(f"[resume] overriding --{attr.replace('_', '-')} {getattr(args, attr)} -> {mk[key]} (from checkpoint)", flush=True)
                setattr(args, attr, int(mk[key]))
        if "n_evo_steps" in mk and not explicit_evo_steps and int(mk["n_evo_steps"]) != int(args.evo_steps):
            print(f"[resume] restoring --evo-steps {mk['n_evo_steps']} from checkpoint", flush=True)
            args.evo_steps = int(mk["n_evo_steps"])
        if "slice_cross_attn" in mk and bool(mk["slice_cross_attn"]) != bool(args.slice_cross_attn):
            print(f"[resume] restoring --slice-cross-attn={bool(mk['slice_cross_attn'])} from checkpoint", flush=True)
            args.slice_cross_attn = bool(mk["slice_cross_attn"])

    model = PolyhedralAmoebaNet(
        cfg=cfg,
        max_slots=args.max_slots,
        n_evo_steps=args.evo_steps,
        d_model=args.d_model,
        station_chunk=args.station_chunk,
        slice_cross_attn=args.slice_cross_attn,
    ).to(device)
    ema_model = deepcopy(model).to(device)
    ema_model.eval()
    criterion = PolyhedralAmoebaLoss(cfg=cfg).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"p1 PolyhedralAmoebaNet | device={device} | params={n_params / 1e6:.2f}M | "
        f"grid={args.grid_n}x{args.grid_n} | slots={args.max_slots} | bodies={args.min_bodies}..{args.max_bodies} | "
        f"hard={args.hard_prob:.2f} clutter={args.clutter_prob:.2f} | "
        f"evo_steps={args.evo_steps} | slice_attn={int(args.slice_cross_attn)} | batch={args.batch_size}x{args.grad_accum}",
        flush=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    start_epoch = 1
    best_sel = -1.0
    history: list[dict] = []
    sched_start = 1
    sched_total = int(args.epochs)
    sched_lr = float(args.lr)
    sched_min_lr = float(args.min_lr)
    sched_warmup = int(args.warmup_epochs)
    sched_lambda_bin = float(args.lambda_binary)
    sched_bin_ramp = (float(args.binary_ramp[0]), float(args.binary_ramp[1]))

    if ckpt is not None:
        model.load_state_dict(ckpt["model_state"])
        ema_model.load_state_dict(ckpt.get("ema_state", ckpt["model_state"]))
        if not args.warm_restart and "optimizer_state" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state"])
        if not args.reset_best:
            best_sel = float(ckpt.get("best_sel", -1.0))
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        if args.warm_restart:
            sched_start, sched_total = start_epoch, int(args.epochs)
            sched_lr, sched_min_lr, sched_warmup = float(args.lr), float(args.min_lr), int(args.warmup_epochs)
        else:
            # Continue the original schedule (pre-metadata checkpoints: fall back to CLI flags)
            sched_start = int(ckpt.get("sched_start_epoch", 1))
            sched_total = int(ckpt.get("sched_total_epochs", args.epochs))
            sched_lr = float(ckpt.get("sched_lr", args.lr))
            sched_min_lr = float(ckpt.get("sched_min_lr", args.min_lr))
            sched_warmup = int(ckpt.get("sched_warmup_epochs", args.warmup_epochs))
            sched_lambda_bin = float(ckpt.get("sched_lambda_binary", args.lambda_binary))
            saved_ramp = ckpt.get("sched_binary_ramp")
            if isinstance(saved_ramp, (list, tuple)) and len(saved_ramp) == 2:
                sched_bin_ramp = (float(saved_ramp[0]), float(saved_ramp[1]))
        hist_path = os.path.join(args.save_dir, "history_p1.json")
        if os.path.exists(hist_path):
            try:
                with open(hist_path, "r", encoding="utf-8") as f:
                    history = [h for h in json.load(f) if int(h.get("epoch", 0)) < start_epoch]
            except Exception:
                history = []
        print(
            f"Resumed from {args.resume} (starting epoch {start_epoch}, best_sel={best_sel:.4f}, "
            f"schedule epochs {sched_start}..{sched_start + sched_total - 1}"
            f"{', warm restart' if args.warm_restart else ''})",
            flush=True,
        )
        del ckpt

    end_epoch = sched_start + sched_total - 1
    if start_epoch > end_epoch:
        print(
            f"Schedule already complete (ended at epoch {end_epoch}). "
            f"Use --warm-restart --epochs N to train further.",
            flush=True,
        )
        return

    def _lr_for_epoch(epoch: int) -> float:
        ep_offset = epoch - sched_start
        if ep_offset < sched_warmup:
            return sched_lr * float(ep_offset + 1) / float(max(1, sched_warmup))
        prog = float(ep_offset - sched_warmup) / float(max(1, sched_total - sched_warmup))
        prog = min(1.0, max(0.0, prog))
        return sched_min_lr + 0.5 * (sched_lr - sched_min_lr) * (1.0 + math.cos(math.pi * prog))

    def _binary_weight(epoch: int) -> float:
        frac = float(epoch - sched_start) / float(max(1, sched_total - 1))
        r0, r1 = sched_bin_ramp
        if frac <= r0:
            return 0.0
        if frac >= r1 or r1 <= r0:
            return sched_lambda_bin
        return sched_lambda_bin * (frac - r0) / (r1 - r0)

    # Pre-synthesize deterministic validation bank once
    val_ds = PolyhedralSceneDataset(
        n_samples=args.val_samples,
        cfg=cfg,
        grid_n=args.grid_n,
        min_bodies=args.min_bodies,
        max_bodies=args.max_bodies,
        max_slots=args.max_slots,
        hard_prob=args.hard_prob,
        clutter_prob=args.clutter_prob,
        prior_dropout=args.prior_dropout,
        seed=100000 + args.seed,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_batches = [synthesize_p1_batch(b, cfg, device, station_chunk=args.station_chunk) for b in val_loader]

    # On-the-fly infinite-style training dataset
    train_ds = PolyhedralSceneDataset(
        n_samples=args.steps * args.batch_size,
        cfg=cfg,
        grid_n=args.grid_n,
        min_bodies=args.min_bodies,
        max_bodies=args.max_bodies,
        max_slots=args.max_slots,
        hard_prob=args.hard_prob,
        clutter_prob=args.clutter_prob,
        prior_dropout=args.prior_dropout,
        seed=None,
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        persistent_workers=(args.workers > 0),
        drop_last=True,
    )

    dash_mon = None
    if not args.no_dashboard:
        dash_mon = PolyhedralDashboardMonitor(
            save_dir=args.save_dir,
            cfg=cfg,
            vol3d_stride=args.vol3d_stride,
            n_vis_samples=min(args.dashboard_samples, args.val_samples),
            refresh_sec=args.refresh_sec,
        )
        print(f"Dashboard: {os.path.join(args.save_dir, 'dashboard.html')}", flush=True)

    for ep_i, epoch in enumerate(range(start_epoch, end_epoch + 1)):
        t0 = time.perf_counter()
        lr_now = _lr_for_epoch(epoch)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now
        criterion.lambda_binary = _binary_weight(epoch)

        model.train()
        optimizer.zero_grad(set_to_none=True)
        tr_accum = {"loss": 0.0, "misfit_t0": 0.0, f"misfit_t{args.evo_steps}": 0.0, "geom": 0.0, "rho": 0.0, "exist": 0.0}
        for wn in _WLOSS_NAMES:
            tr_accum[f"wloss_{wn}"] = 0.0
        n_tr = 0
        n_skipped = 0
        accum_in_group = 0
        n_total_batches = len(train_loader)

        for step_idx, raw_batch in enumerate(train_loader, start=1):
            syn = synthesize_p1_batch(raw_batch, cfg, device, station_chunk=args.station_chunk)
            out = model(syn["obs_gz"], syn["terrain"], syn["stations"], prior_vec=syn["prior_vec"])
            loss, stats = criterion(
                out["trajectory"], syn["clean_gz"], syn["gt_dec"], syn["gt_mask"], syn["prior_vec"],
                salience_tok=out.get("salience_tok"), tok_coords_01=out.get("tok_coords_01"),
            )
            if not torch.isfinite(loss):
                n_skipped += 1
                if step_idx % args.grad_accum == 0 or step_idx == n_total_batches:
                    optimizer.zero_grad(set_to_none=True)
                    accum_in_group = 0
                continue

            # Divide by actual group size (handles trailing partial group if steps % grad_accum != 0)
            rem_in_epoch = n_total_batches - (step_idx - 1 - accum_in_group)
            group_denom = float(min(args.grad_accum, max(1, rem_in_epoch)))
            (loss / group_denom).backward()
            accum_in_group += 1

            if step_idx % args.grad_accum == 0 or step_idx == n_total_batches:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                if torch.isfinite(grad_norm):
                    optimizer.step()
                    _update_ema(ema_model, model, args.ema_decay)
                else:
                    n_skipped += 1
                optimizer.zero_grad(set_to_none=True)
                accum_in_group = 0

            tr_accum["loss"] += float(loss.detach().item())
            tr_accum["misfit_t0"] += stats["misfit_t0"]
            tr_accum[f"misfit_t{args.evo_steps}"] += stats[f"misfit_t{args.evo_steps}"]
            tr_accum["geom"] += stats["geom"]
            tr_accum["rho"] += stats["rho"]
            tr_accum["exist"] += stats["exist"]
            for wn in _WLOSS_NAMES:
                tr_accum[f"wloss_{wn}"] += stats.get(f"w_{wn}", 0.0)
            n_tr += 1

        val_res, first_out, vis_bundle = evaluate_p1(
            ema_model,
            criterion,
            val_batches,
            cfg,
            iou_max_samples=args.val_iou_samples,
            polish_steps=args.polish_eval_steps,
            vis_max_samples=(min(args.dashboard_samples, args.val_samples) if dash_mon is not None else 0),
        )
        dt_s = time.perf_counter() - t0

        tr_loss = tr_accum["loss"] / max(1, n_tr)
        tr_m0 = tr_accum["misfit_t0"] / max(1, n_tr)
        tr_mT = tr_accum[f"misfit_t{args.evo_steps}"] / max(1, n_tr)

        step_str = " -> ".join(f"{val_res[f'misfit_t{t}']:.3f}" for t in range(args.evo_steps + 1))
        pol_str = (
            f" | pol mis {val_res['polish_misfit']:.3f} IoU {val_res['polish_iou']:.3f}"
            if args.polish_eval_steps > 0 else ""
        )
        print(
            f"Epoch {epoch:03d}/{end_epoch:03d} [{dt_s:5.1f}s] lr {lr_now:.2e} | "
            f"tr loss {tr_loss:.3f} mis {tr_m0:.3f}->{tr_mT:.3f} | "
            f"val loss {val_res['loss']:.3f} sel {val_res['sel']:.4f} "
            f"IoU {val_res['iou_3d']:.3f} cnt {val_res['cnt_acc']:.2f} "
            f"rhoMAE {val_res['rho_mae']:.3f} xy {val_res['ctr_xy']:.0f}m |dz| {val_res['ctr_dz']:.0f}m | "
            f"mis [{step_str}] hard {val_res['misfit_hard']:.3f}{pol_str}"
            f"{f' | bin {criterion.lambda_binary:.2f}' if criterion.lambda_binary > 0 else ''}"
            f"{f' | skip {n_skipped}' if n_skipped > 0 else ''}",
            flush=True,
        )

        rec = {
            "epoch": epoch,
            "lr": lr_now,
            "lambda_binary": criterion.lambda_binary,
            "elapsed_s": round(dt_s, 2),
            "skipped_batches": n_skipped,
            "train_loss": tr_loss,
            "train_misfit_t0": tr_m0,
            "train_misfit_tT": tr_mT,
            **{f"train_wloss_{wn}": tr_accum[f"wloss_{wn}"] / max(1, n_tr) for wn in _WLOSS_NAMES},
            **{f"val_{k}": v for k, v in val_res.items()},
        }
        history.append(rec)
        _atomic_json_save(history, os.path.join(args.save_dir, "history_p1.json"))

        ckpt_payload = {
            "epoch": epoch,
            "best_sel": max(best_sel, val_res["sel"]),
            "sched_start_epoch": sched_start,
            "sched_total_epochs": sched_total,
            "sched_lr": sched_lr,
            "sched_min_lr": sched_min_lr,
            "sched_warmup_epochs": sched_warmup,
            "sched_lambda_binary": sched_lambda_bin,
            "sched_binary_ramp": list(sched_bin_ramp),
            "cfg": asdict(cfg),
            "model_kwargs": {
                "max_slots": args.max_slots,
                "n_evo_steps": args.evo_steps,
                "d_model": args.d_model,
                "station_chunk": args.station_chunk,
                "slice_cross_attn": bool(args.slice_cross_attn),
            },
            "data_kwargs": {
                "grid_n": args.grid_n,
                "min_bodies": args.min_bodies,
                "max_bodies": args.max_bodies,
                "hard_prob": args.hard_prob,
                "clutter_prob": args.clutter_prob,
                "prior_dropout": args.prior_dropout,
                "seed": args.seed,
            },
            "model_state": model.state_dict(),
            "ema_state": ema_model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_metrics": val_res,
        }
        _atomic_torch_save(ckpt_payload, os.path.join(args.save_dir, "last_p1.pt"))

        is_best = val_res["sel"] > best_sel
        if is_best:
            best_sel = val_res["sel"]
            ckpt_payload["best_sel"] = best_sel
            _atomic_torch_save(ckpt_payload, os.path.join(args.save_dir, "best_p1.pt"))

        if dash_mon is not None and vis_bundle is not None:
            vis_syn, vis_out, vis_pol = vis_bundle
            dash_mon.update(
                rec,
                vis_syn,
                vis_out,
                vis_polish=vis_pol,
                is_best=is_best,
                full_history_records=(history if (ep_i == 0 and bool(args.resume)) else None),
            )

        if is_best or ep_i == 0 or epoch == end_epoch:
            _save_evolution_preview(
                os.path.join(args.save_dir, "evolution_preview.png"),
                val_batches[0],
                first_out,
                cfg,
                epoch,
                val_res,
            )


if __name__ == "__main__":
    main()
