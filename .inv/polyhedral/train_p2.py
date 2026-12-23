"""Training, validation, and evolution preview script for Phase-2 (`p2`) Residual-Spawning Amoeba.

Run from ``Mod3D/`` using Mod3D's Python venv::

    caffeinate -i .inv/python/.venv/bin/python -u .inv/polyhedral/train_p2.py \\
      --epochs 280 --steps 200 --batch-size 4 --grad-accum 2 \\
      --lr 3.0e-4 --min-lr 1.0e-5 --warmup-epochs 5 \\
      --k-init 3 --max-slots 5 --max-bodies 4 --evo-steps 5 --spawn-before 2 3 \\
      --hard-prob 0.55 --clutter-prob 0.75 --grid-n 24 --workers 2 \\
      --val-samples 32 --val-iou-samples 32 --polish-eval-steps 15 --vol3d-stride 10 \\
      --save-dir .inv/polyhedral/checkpoints_p2_hard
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
from polyhedral.losses_p1 import hungarian_match_amoebas
from polyhedral.losses_p2 import PolyhedralAmoebaLossV2
from polyhedral.model_p1 import polish_amoeba_state
from polyhedral.model_p2 import PolyhedralAmoebaNetV2
from polyhedral.train_p1 import (
    _WLOSS_NAMES,
    _atomic_json_save,
    _atomic_torch_save,
    _compute_voxel_iou,
    _concat_vis_bundles,
    _save_evolution_preview,
    _update_ema,
    resolve_device,
)


@torch.no_grad()
def evaluate_p2(
    model: PolyhedralAmoebaNetV2,
    criterion: PolyhedralAmoebaLossV2,
    val_batches: list[dict[str, torch.Tensor]],
    cfg: AmoebaConfig,
    iou_max_samples: int = 32,
    polish_steps: int = 0,
    vis_max_samples: int = 12,
    eval_max_steps: int | None = None,
    adaptive_stop: bool = True,
) -> tuple[dict[str, float], dict, tuple[dict[str, torch.Tensor], dict, dict | None] | None]:
    """Run deterministic validation for ``p2`` with per-scene Morozov long-wavelength stopping."""
    model.eval()
    n_evo = int(eval_max_steps) if eval_max_steps is not None else int(model.n_evo_steps)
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
        "res_salience": 0.0,
        "spawn_active_rate": 0.0,
        "mean_stop_step": 0.0,
    }
    for wn in _WLOSS_NAMES:
        accum[f"wloss_{wn}"] = 0.0
    for t in range(n_evo + 1):
        accum[f"misfit_t{t}"] = 0.0
    if polish_steps > 0:
        accum["polish_misfit"] = 0.0
        accum["polish_iou"] = 0.0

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
        out = model(
            syn["obs_gz"], syn["terrain"], syn["stations"], prior_vec=syn["prior_vec"],
            n_evo_steps=n_evo, adaptive_stop=adaptive_stop,
        )
        if first_out is None:
            first_out = out
        if "stop_step" in out:
            accum["mean_stop_step"] += float(out["stop_step"].float().sum().item())
        loss, stats = criterion(
            out["trajectory"], syn["clean_gz"], syn["gt_dec"], syn["gt_mask"], syn["prior_vec"],
            salience_tok=out.get("salience_tok"),
            tok_coords_01=out.get("tok_coords_01"),
            spawn_events=out.get("spawn_events"),
        )

        accum["loss"] += float(loss.item()) * b_sz
        accum["geom"] += stats["geom"] * b_sz
        accum["rho_loss"] += stats["rho"] * b_sz
        accum["exist"] += stats["exist"] * b_sz
        accum["misfit_drop"] += stats["misfit_drop"] * b_sz
        accum["res_salience"] += stats.get("res_salience", 0.0) * b_sz
        for wn in _WLOSS_NAMES:
            accum[f"wloss_{wn}"] += stats.get(f"w_{wn}", 0.0) * b_sz
        for t in range(n_evo + 1):
            accum[f"misfit_t{t}"] += stats[f"misfit_t{t}"] * b_sz

        final_dec = out["final"]["decoded"]
        # Track fraction of scenes where at least one residual-spawned slot (>= k_init) became active
        if final_dec["exist_prob"].shape[1] > model.k_init:
            sp_act = (final_dec["exist_prob"][:, model.k_init:] >= 0.5).any(dim=1).float().sum().item()
            accum["spawn_active_rate"] += float(sp_act)

        matches = hungarian_match_amoebas(final_dec, syn["gt_dec"], syn["gt_mask"], cfg)
        n_scenes += b_sz
        need_vis = vis_max_samples > 0 and vis_collected < vis_max_samples
        if need_vis:
            vis_syns.append(syn)
            vis_outs.append(out)
            vis_collected += b_sz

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
        "res_salience": accum["res_salience"] / denom_s,
        "spawn_active_rate": accum["spawn_active_rate"] / denom_s,
        "mean_stop_step": accum["mean_stop_step"] / denom_s,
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

    res["sel"] = (
        0.50 * res["iou_3d"]
        + 0.30 * max(0.0, 1.0 - res["misfit_hard"])
        + 0.20 * max(0.0, 1.0 - res["rho_mae"])
    )
    vis_bundle = _concat_vis_bundles(vis_syns, vis_outs, vis_pols if vis_pols else None, vis_max_samples) if vis_syns else None
    return res, first_out, vis_bundle


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train Phase-2 (p2) Residual-Spawning Polyhedral Neural Amoeba")
    p.add_argument("--epochs", type=int, default=280)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=3.0e-4)
    p.add_argument("--min-lr", type=float, default=1.0e-5)
    p.add_argument("--warmup-epochs", type=int, default=5)
    p.add_argument("--weight-decay", type=float, default=1.0e-4)
    p.add_argument("--grad-clip", type=float, default=2.0)
    p.add_argument("--ema-decay", type=float, default=0.995)

    p.add_argument("--grid-n", type=int, default=24)
    p.add_argument("--n-slices", type=int, default=6, help="Horizontal stacked polygon sections per body")
    p.add_argument("--n-angles", type=int, default=12, help="Angular vertices per horizontal section")
    p.add_argument("--n-harmonics", type=int, default=3, help="Fourier radial harmonics (3=7 coeffs, 4=9 coeffs boxy/faceted)")
    p.add_argument("--rugged-prob", type=float, default=0.75, help="Probability of rugged geological body morphologies")
    p.add_argument("--min-bodies", type=int, default=1)
    p.add_argument("--max-bodies", type=int, default=4)
    p.add_argument("--k-init", type=int, default=3, help="Primary seeds dropped at t=0 on 24x24 salience map")
    p.add_argument("--max-slots", type=int, default=5, help="Total slots after residual spawning")
    p.add_argument("--evo-steps", type=int, default=6, help="Nominal evolution steps")
    p.add_argument("--train-evo-range", type=int, nargs=2, default=(5, 9), metavar=("MIN_T", "MAX_T"),
                   help="Randomize per-batch training rollout depth in [MIN_T, MAX_T] for equilibrium stability")
    p.add_argument("--eval-max-steps", type=int, default=9,
                   help="Max evolution horizon during validation")
    p.add_argument("--no-adaptive-stop", action="store_true",
                   help="Disable 0.998 monotonic LW-residual early stopping during validation (evaluate full eval-max-steps)")
    p.add_argument("--spawn-before", type=int, nargs="+", default=[2, 3],
                   help="Evolution step indices immediately preceded by a residual-driven seed spawn")
    p.add_argument("--nms-radius", type=float, default=280.0, help="t=0 spatial NMS radius [m] on 24x24 salience")
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--station-chunk", type=int, default=192)
    p.add_argument("--prior-dropout", type=float, default=0.35)
    p.add_argument("--hard-prob", type=float, default=0.55)
    p.add_argument("--clutter-prob", type=float, default=0.75)
    p.add_argument("--workers", type=int, default=2)

    p.add_argument("--val-samples", type=int, default=32)
    p.add_argument("--val-iou-samples", type=int, default=32)
    p.add_argument("--polish-eval-steps", type=int, default=15)
    p.add_argument("--lambda-binary", type=float, default=0.5)
    p.add_argument("--binary-ramp", type=float, nargs=2, default=(0.4, 0.8), metavar=("START", "END"))
    p.add_argument("--lambda-res-sal", type=float, default=1.0)
    p.add_argument("--lambda-rho", type=float, default=1.50)
    p.add_argument("--lambda-repulse", type=float, default=0.70)
    p.add_argument("--overlap-margin", type=float, default=8.0)

    p.add_argument("--save-dir", type=str, default="./checkpoints_p2_hard")
    p.add_argument("--vol3d-stride", type=int, default=10)
    p.add_argument("--dashboard-samples", type=int, default=12)
    p.add_argument("--refresh-sec", type=int, default=30)
    p.add_argument("--no-dashboard", action="store_true")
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
    explicit_train_range = any(a == "--train-evo-range" or a.startswith("--train-evo-range=") for a in raw_argv)
    explicit_eval_max = any(a == "--eval-max-steps" or a.startswith("--eval-max-steps=") for a in raw_argv)
    explicit_stop_flag = any(a == "--no-adaptive-stop" for a in raw_argv)
    explicit_rugged = any(a == "--rugged-prob" or a.startswith("--rugged-prob=") for a in raw_argv)
    eval_adaptive_stop = not bool(args.no_adaptive_stop)
    if explicit_evo_steps and not explicit_train_range:
        args.train_evo_range = (int(args.evo_steps), int(args.evo_steps))
    if explicit_evo_steps and not explicit_eval_max:
        args.eval_max_steps = int(args.evo_steps)
    tr_t_min = max(2, int(min(args.train_evo_range)))
    tr_t_max = max(tr_t_min, int(max(args.train_evo_range)))
    eval_t_max = max(int(args.evo_steps), int(args.eval_max_steps))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    device = resolve_device(args.device)
    cfg = AmoebaConfig(
        n_slices=int(args.n_slices),
        n_angles=int(args.n_angles),
        n_harmonics=int(args.n_harmonics),
    )

    ckpt = None
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        if "cfg" in ckpt and isinstance(ckpt["cfg"], dict):
            cfg = AmoebaConfig(**ckpt["cfg"])
        mk = ckpt.get("model_kwargs", {})
        for key, attr in (("k_init", "k_init"), ("max_slots", "max_slots"), ("d_model", "d_model")):
            if key in mk and int(mk[key]) != int(getattr(args, attr)):
                print(f"[resume] overriding --{attr.replace('_', '-')} {getattr(args, attr)} -> {mk[key]}", flush=True)
                setattr(args, attr, int(mk[key]))
        if "nms_radius_m" in mk:
            args.nms_radius = float(mk["nms_radius_m"])
        if "spawn_before_steps" in mk:
            args.spawn_before = [int(x) for x in mk["spawn_before_steps"]]
        if "n_evo_steps" in mk and not explicit_evo_steps and int(mk["n_evo_steps"]) != int(args.evo_steps):
            print(f"[resume] restoring --evo-steps {mk['n_evo_steps']} from checkpoint", flush=True)
            args.evo_steps = int(mk["n_evo_steps"])
        if "eval_max_steps" in ckpt and not explicit_eval_max:
            eval_t_max = int(ckpt["eval_max_steps"])
        if "eval_adaptive_stop" in ckpt and not explicit_stop_flag:
            eval_adaptive_stop = bool(ckpt["eval_adaptive_stop"])
        if "train_evo_range" in ckpt and not explicit_train_range and isinstance(ckpt["train_evo_range"], (list, tuple)):
            tr_t_min, tr_t_max = int(ckpt["train_evo_range"][0]), int(ckpt["train_evo_range"][1])
        dk = ckpt.get("data_kwargs", {})
        if not explicit_rugged and isinstance(dk, dict) and "rugged_prob" in dk:
            args.rugged_prob = float(dk["rugged_prob"])
        elif not explicit_rugged and not args.warm_restart:
            args.rugged_prob = 0.0

    model = PolyhedralAmoebaNetV2(
        cfg=cfg,
        k_init=args.k_init,
        max_slots=args.max_slots,
        n_evo_steps=args.evo_steps,
        spawn_before_steps=tuple(args.spawn_before),
        d_model=args.d_model,
        nms_radius_m=args.nms_radius,
        station_chunk=args.station_chunk,
    ).to(device)
    ema_model = deepcopy(model).to(device)
    ema_model.eval()
    criterion = PolyhedralAmoebaLossV2(
        cfg=cfg,
        lambda_rho=args.lambda_rho,
        lambda_repulse=args.lambda_repulse,
        overlap_margin_m=args.overlap_margin,
        lambda_res_sal=args.lambda_res_sal,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    stop_lbl = "Morozov LW stop" if eval_adaptive_stop else "fixed full T"
    print(
        f"p2 PolyhedralAmoebaNetV2 | device={device} | params={n_params / 1e6:.2f}M | "
        f"mesh={cfg.n_slices}x{cfg.n_angles} H={cfg.n_harmonics} ({cfg.n_faces} tris) | rugged={args.rugged_prob:.2f} | "
        f"grid={args.grid_n}x{args.grid_n} | nms={args.nms_radius:.0f}m | slots={args.k_init}->{args.max_slots} (spawn@{list(model.spawn_before_steps)}) | "
        f"bodies={args.min_bodies}..{args.max_bodies} | hard={args.hard_prob:.2f} clutter={args.clutter_prob:.2f} | "
        f"train_T={tr_t_min}..{tr_t_max} eval_T<={eval_t_max} ({stop_lbl}) | batch={args.batch_size}x{args.grad_accum}",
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
        print(f"Schedule already complete (ended at epoch {end_epoch}). Use --warm-restart --epochs N to train further.", flush=True)
        return

    def _lr_for_epoch(epoch: int) -> float:
        ep_offset = epoch - sched_start
        if ep_offset < sched_warmup:
            return sched_lr * float(ep_offset + 1) / float(max(1, sched_warmup))
        prog = min(1.0, max(0.0, float(ep_offset - sched_warmup) / float(max(1, sched_total - sched_warmup))))
        return sched_min_lr + 0.5 * (sched_lr - sched_min_lr) * (1.0 + math.cos(math.pi * prog))

    def _binary_weight(epoch: int) -> float:
        frac = float(epoch - sched_start) / float(max(1, sched_total - 1))
        r0, r1 = sched_bin_ramp
        if frac <= r0:
            return 0.0
        if frac >= r1 or r1 <= r0:
            return sched_lambda_bin
        return sched_lambda_bin * (frac - r0) / (r1 - r0)

    val_ds = PolyhedralSceneDataset(
        n_samples=args.val_samples, cfg=cfg, grid_n=args.grid_n,
        min_bodies=args.min_bodies, max_bodies=args.max_bodies, max_slots=args.max_slots,
        hard_prob=args.hard_prob, clutter_prob=args.clutter_prob,
        prior_dropout=args.prior_dropout, rugged_prob=args.rugged_prob, seed=100000 + args.seed,
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)
    val_batches = [synthesize_p1_batch(b, cfg, device, station_chunk=args.station_chunk) for b in val_loader]

    train_ds = PolyhedralSceneDataset(
        n_samples=args.steps * args.batch_size, cfg=cfg, grid_n=args.grid_n,
        min_bodies=args.min_bodies, max_bodies=args.max_bodies, max_slots=args.max_slots,
        hard_prob=args.hard_prob, clutter_prob=args.clutter_prob,
        prior_dropout=args.prior_dropout, rugged_prob=args.rugged_prob, seed=None,
    )
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.workers, persistent_workers=(args.workers > 0), drop_last=True,
    )

    dash_mon = None
    if not args.no_dashboard:
        dash_mon = PolyhedralDashboardMonitor(
            save_dir=args.save_dir, cfg=cfg, vol3d_stride=args.vol3d_stride,
            n_vis_samples=min(args.dashboard_samples, args.val_samples), refresh_sec=args.refresh_sec,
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
        tr_rng = np.random.default_rng(args.seed * 1009 + epoch * 7919)
        tr_accum = {"loss": 0.0, "misfit_t0": 0.0, "misfit_tT": 0.0, "geom": 0.0, "rho": 0.0, "exist": 0.0}
        for wn in _WLOSS_NAMES:
            tr_accum[f"wloss_{wn}"] = 0.0
        n_tr = 0
        n_skipped = 0
        accum_in_group = 0
        n_total_batches = len(train_loader)

        for step_idx, raw_batch in enumerate(train_loader, start=1):
            t_batch = int(tr_rng.integers(tr_t_min, tr_t_max + 1))
            syn = synthesize_p1_batch(raw_batch, cfg, device, station_chunk=args.station_chunk)
            out = model(
                syn["obs_gz"], syn["terrain"], syn["stations"],
                prior_vec=syn["prior_vec"], n_evo_steps=t_batch,
            )
            loss, stats = criterion(
                out["trajectory"], syn["clean_gz"], syn["gt_dec"], syn["gt_mask"], syn["prior_vec"],
                salience_tok=out.get("salience_tok"),
                tok_coords_01=out.get("tok_coords_01"),
                spawn_events=out.get("spawn_events"),
            )
            if not torch.isfinite(loss):
                n_skipped += 1
                if step_idx % args.grad_accum == 0 or step_idx == n_total_batches:
                    optimizer.zero_grad(set_to_none=True)
                    accum_in_group = 0
                continue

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
            tr_accum["misfit_tT"] += stats[f"misfit_t{t_batch}"]
            tr_accum["geom"] += stats["geom"]
            tr_accum["rho"] += stats["rho"]
            tr_accum["exist"] += stats["exist"]
            for wn in _WLOSS_NAMES:
                tr_accum[f"wloss_{wn}"] += stats.get(f"w_{wn}", 0.0)
            n_tr += 1

        val_res, first_out, vis_bundle = evaluate_p2(
            ema_model, criterion, val_batches, cfg,
            iou_max_samples=args.val_iou_samples,
            polish_steps=args.polish_eval_steps,
            vis_max_samples=(min(args.dashboard_samples, args.val_samples) if dash_mon is not None else 0),
            eval_max_steps=eval_t_max,
            adaptive_stop=eval_adaptive_stop,
        )
        dt_s = time.perf_counter() - t0

        tr_loss = tr_accum["loss"] / max(1, n_tr)
        tr_m0 = tr_accum["misfit_t0"] / max(1, n_tr)
        tr_mT = tr_accum["misfit_tT"] / max(1, n_tr)
        # Compact trajectory display when eval_t_max > 6 (e.g. t0 -> t2 -> t4 -> t6 -> t9)
        disp_ts = list(range(eval_t_max + 1)) if eval_t_max <= 6 else sorted(set([0, 1, 2, 3, 5, 7, eval_t_max]))
        step_str = " -> ".join(f"{val_res[f'misfit_t{t}']:.3f}" for t in disp_ts if f"misfit_t{t}" in val_res)
        pol_str = (
            f" | pol mis {val_res['polish_misfit']:.3f} IoU {val_res['polish_iou']:.3f}"
            if args.polish_eval_steps > 0 else ""
        )
        print(
            f"Epoch {epoch:03d}/{end_epoch:03d} [{dt_s:5.1f}s] lr {lr_now:.2e} | "
            f"tr loss {tr_loss:.3f} mis {tr_m0:.3f}->{tr_mT:.3f} | "
            f"val loss {val_res['loss']:.3f} sel {val_res['sel']:.4f} "
            f"IoU {val_res['iou_3d']:.3f} cnt {val_res['cnt_acc']:.2f} "
            f"rhoMAE {val_res['rho_mae']:.3f} xy {val_res['ctr_xy']:.0f}m |dz| {val_res['ctr_dz']:.0f}m "
            f"spAct {val_res['spawn_active_rate']:.2f} tStop {val_res['mean_stop_step']:.1f} | "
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
            "arch": "p2",
            "epoch": epoch,
            "best_sel": max(best_sel, val_res["sel"]),
            "train_evo_range": [tr_t_min, tr_t_max],
            "eval_max_steps": eval_t_max,
            "eval_adaptive_stop": eval_adaptive_stop,
            "sched_start_epoch": sched_start,
            "sched_total_epochs": sched_total,
            "sched_lr": sched_lr,
            "sched_min_lr": sched_min_lr,
            "sched_warmup_epochs": sched_warmup,
            "sched_lambda_binary": sched_lambda_bin,
            "sched_binary_ramp": list(sched_bin_ramp),
            "cfg": asdict(cfg),
            "model_kwargs": {
                "k_init": args.k_init,
                "max_slots": args.max_slots,
                "n_evo_steps": args.evo_steps,
                "spawn_before_steps": list(model.spawn_before_steps),
                "d_model": args.d_model,
                "nms_radius_m": args.nms_radius,
                "station_chunk": args.station_chunk,
            },
            "data_kwargs": {
                "grid_n": args.grid_n,
                "min_bodies": args.min_bodies,
                "max_bodies": args.max_bodies,
                "hard_prob": args.hard_prob,
                "clutter_prob": args.clutter_prob,
                "prior_dropout": args.prior_dropout,
                "rugged_prob": args.rugged_prob,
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
                rec, vis_syn, vis_out, vis_polish=vis_pol, is_best=is_best,
                full_history_records=(history if (ep_i == 0 and bool(args.resume)) else None),
            )

        if is_best or ep_i == 0 or epoch == end_epoch:
            _save_evolution_preview(
                os.path.join(args.save_dir, "evolution_preview.png"),
                val_batches[0], first_out, cfg, epoch, val_res,
            )


if __name__ == "__main__":
    main()
