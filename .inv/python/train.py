"""Train the 3D gravity-inversion transformer on isolated bodies / cavities below random terrain.

Usage:
    python train.py --gui                             # live macOS GUI window + graphs every epoch
    python train.py                                   # saves checkpoints/training_monitor.png + dashboard.html
    python train.py --epochs 2 --steps 20 --n-val 8   # smoke test (~1 min)
    python export_onnx.py --checkpoint checkpoints/best_swin3d.pt

Data is generated ON THE FLY (infinite, never repeats): geometry in DataLoader workers (numpy),
exact draped-station forward model batched on the training device (~2 ms/sample on MPS).
Validation uses a FIXED seeded set; the best checkpoint is chosen by the validation loss.
"""

import argparse
import gc
import inspect
import math
import os
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from dataset import (
    ASPECT_MULTI,
    CELL,
    CLEARANCE,
    CLEARANCE_AIRBORNE_V6,
    CLEARANCE_CLAMP_V6,
    CLEARANCE_MULTI,
    GROUND_PROB_V6,
    LARGE_BODY_PROB_V6,
    NX,
    NY,
    NZ,
    BodyTerrainDataset,
    augment_d4,
    build_v5_input,
    build_v6_input,
    build_v7_input,
    simulate_batch,
    terrain_channel,
)
from evaluate import (
    compute_calibration_metrics,
    compute_metrics,
    compute_selection_score,
    make_category_showcase,
    make_fixed_set,
    make_v6_val_buckets,
)
from forward import SubvoxelCapOperator, TerrainGravityOperator
from losses import CompoundInversionLoss
from model_swin3d import (
    V5_SIZE_PRESETS,
    PotentialFieldTransformer3D,
    PotentialFieldTransformer3DV3,
    PotentialFieldTransformer3DV4,
    PotentialFieldTransformer3DV5,
    create_model,
)
try:
    from model_swin3d import V6_SIZE_PRESETS
except ImportError:
    V6_SIZE_PRESETS = None
try:
    from model_swin3d import V7_SIZE_PRESETS
except ImportError:
    V7_SIZE_PRESETS = None
try:
    from model_swin3d import V8_SIZE_PRESETS
except ImportError:
    V8_SIZE_PRESETS = None
try:
    from model_swin3d import V9_SIZE_PRESETS
except ImportError:
    V9_SIZE_PRESETS = None
try:
    from model_swin3d import V9_1_SIZE_PRESETS
except ImportError:
    V9_1_SIZE_PRESETS = None
try:
    from model_swin3d import V9_2_SIZE_PRESETS
except ImportError:
    V9_2_SIZE_PRESETS = None
try:
    from model_swin3d import V11_SIZE_PRESETS
except ImportError:
    V11_SIZE_PRESETS = None
try:
    from model_swin3d import V11_1_SIZE_PRESETS
except ImportError:
    V11_1_SIZE_PRESETS = None
try:
    from model_swin3d import PotentialFieldTransformer3DV7
except ImportError:
    PotentialFieldTransformer3DV7 = None
try:
    from model_swin3d import PotentialFieldTransformer3DV9
except ImportError:
    PotentialFieldTransformer3DV9 = None
try:
    from model_swin3d import PotentialFieldTransformer3DV11
except ImportError:
    PotentialFieldTransformer3DV11 = None
from dashboard import TrainingMonitor

ARCH_BY_VARIANT = {
    "v5": dict(V5_SIZE_PRESETS["base"]),
    "v4": {"variant": "v4", "embed_dim": 128, "num_heads": 4, "depth": 6, "ch_mid": 40, "ch_vox": 24,
           "n_sub": 3, "num_classes": 7},
    "v3": {"variant": "v3", "embed_dim": 128, "num_heads": 4, "depth": 6, "ch_mid": 40, "ch_vox": 24,
           "n_sub": 3, "num_classes": 7},
    "v2": {"variant": "v2", "embed_dim": 128, "num_heads": 4, "depth": 6},
    "v1": {"variant": "v1", "embed_dim": 96, "num_heads": 4, "depth": 4},
}
if V6_SIZE_PRESETS is not None:
    ARCH_BY_VARIANT["v6"] = dict(V6_SIZE_PRESETS["base"])
if V7_SIZE_PRESETS is not None:
    ARCH_BY_VARIANT["v7"] = dict(V7_SIZE_PRESETS["base"])
if V8_SIZE_PRESETS is not None:
    ARCH_BY_VARIANT["v8"] = dict(V8_SIZE_PRESETS["base"])
if V9_SIZE_PRESETS is not None:
    ARCH_BY_VARIANT["v9"] = dict(V9_SIZE_PRESETS["base"])
if V9_1_SIZE_PRESETS is not None:
    ARCH_BY_VARIANT["v9.1"] = dict(V9_1_SIZE_PRESETS["base"])
if V9_2_SIZE_PRESETS is not None:
    ARCH_BY_VARIANT["v9.2"] = dict(V9_2_SIZE_PRESETS["base"])
if V11_SIZE_PRESETS is not None:
    ARCH_BY_VARIANT["v11"] = dict(V11_SIZE_PRESETS["base"])
if V11_1_SIZE_PRESETS is not None:
    ARCH_BY_VARIANT["v11.1"] = dict(V11_1_SIZE_PRESETS["base"])
ARCH = ARCH_BY_VARIANT["v5"]

V6_BUCKET_WEIGHTS = {
    "ground_clean": 0.35,
    "ground_hard_large_detrend": 0.35,
    "airborne_relief_drape": 0.15,
    "multi_aspect": 0.15,
}
V6_GROUND_BUCKET_WEIGHTS = {
    "ground_clean": 0.30,
    "ground_hard_large_detrend": 0.35,
    "ground_relief_voids": 0.15,
    "multi_aspect": 0.20,
}


class BatchAspectOperator:
    """Dispatches forward modeling across per-sample cell aspect ratios inside a batch (zero GPU->CPU sync)."""

    def __init__(self, op_bank, canonical_op):
        self.op_bank = list(op_bank)
        self.canonical_op = canonical_op
        self.aspect_indices = None
        self.last_max_unit_id = None

    def __call__(self, rho, z_obs, level_stride=1):
        idx = self.aspect_indices
        if idx is None:
            return self.canonical_op(rho, z_obs, level_stride=level_stride)
        idx_list = list(idx) if isinstance(idx, (list, tuple)) else idx.detach().cpu().tolist()
        if not idx_list:
            return self.canonical_op(rho, z_obs, level_stride=level_stride)
        if all(v == idx_list[0] for v in idx_list):
            return self.op_bank[int(idx_list[0])](rho, z_obs, level_stride=level_stride)
        out = torch.empty(
            (rho.shape[0], 1, rho.shape[3], rho.shape[4]),
            device=rho.device,
            dtype=rho.dtype,
        )
        for ai, op_i in enumerate(self.op_bank):
            pos = [j for j, v in enumerate(idx_list) if int(v) == ai]
            if pos:
                sel = torch.tensor(pos, device=rho.device, dtype=torch.long)
                out[sel] = op_i(rho[sel], z_obs[sel], level_stride=level_stride)
        return out


class ModelEMA:
    """Exponential moving average weights with early-step decay warmup."""

    def __init__(self, model: torch.nn.Module, decay: float, create_fn, initial_updates: int = 0):
        self.decay = float(decay)
        self.updates = int(initial_updates)
        self.ema = create_fn().eval() if self.decay > 0.0 else None
        if self.ema is not None:
            self.ema.load_state_dict(model.state_dict())
            for p in self.ema.parameters():
                p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: torch.nn.Module) -> None:
        if self.ema is None:
            return
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        for ev, mv in zip(self.ema.state_dict().values(), model.state_dict().values()):
            if ev.is_floating_point():
                ev.mul_(d).add_(mv.detach(), alpha=1.0 - d)
            else:
                ev.copy_(mv)


def build_v6_scheduler(opt, total_steps: int, warmup_steps: int, min_lr_frac: float = 0.02):
    """Linear warmup from 5%->100% lr followed by cosine annealing decay to ``min_lr_frac``."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(0, min(int(warmup_steps), max(0, total_steps - 1)))

    def _lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return 0.05 + 0.95 * (float(step + 1) / float(warmup_steps))
        rem = max(1, total_steps - warmup_steps)
        prog = min(1.0, max(0.0, float(step - warmup_steps) / float(rem)))
        return min_lr_frac + (1.0 - min_lr_frac) * 0.5 * (1.0 + math.cos(math.pi * prog))

    return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)


def build_resume_v6_scheduler(opt, ck_resumed, start_epoch: int, end_epoch: int,
                              steps_per_epoch: int, warmup_epochs: int,
                              total_epochs: int = 0, warm_restart: bool = False,
                              min_lr_frac: float = 0.02):
    """Build v6 scheduler handling multi-resume cumulative horizons and cosine warm restarts."""
    spe = max(1, int(steps_per_epoch))
    ext_steps = max(1, (int(end_epoch) - int(start_epoch) + 1) * spe)
    target_end = max(int(end_epoch), int(total_epochs)) if int(total_epochs) > 0 else int(end_epoch)
    cum_steps = max(1, target_end * spe)
    warm_steps = max(0, int(warmup_epochs)) * spe

    if ck_resumed is None:
        return build_v6_scheduler(opt, total_steps=cum_steps, warmup_steps=warm_steps, min_lr_frac=min_lr_frac)

    prev_sd = ck_resumed.get("sched_state_dict") if isinstance(ck_resumed, dict) else None
    prev_step = (
        int(prev_sd.get("last_epoch", (int(start_epoch) - 1) * spe))
        if isinstance(prev_sd, dict)
        else (int(start_epoch) - 1) * spe
    )
    if warm_restart or not isinstance(prev_sd, dict) or prev_step >= cum_steps - spe:
        wr_warm = min(max(spe, warm_steps // 2 if warm_steps > 0 else spe), max(1, ext_steps // 5))
        return build_v6_scheduler(opt, total_steps=ext_steps, warmup_steps=wr_warm, min_lr_frac=min_lr_frac)

    sched = build_v6_scheduler(opt, total_steps=cum_steps, warmup_steps=warm_steps, min_lr_frac=min_lr_frac)
    try:
        sched.load_state_dict(dict(prev_sd))
        for pg, base_lr, lam in zip(opt.param_groups, sched.base_lrs, sched.lr_lambdas):
            pg["lr"] = base_lr * lam(sched.last_epoch)
        sched._last_lr = [pg["lr"] for pg in opt.param_groups]
    except Exception:
        pass
    return sched


def compute_v6_curriculum(epoch: int, curriculum_epochs: int, hard_prob: float, fault_prob: float,
                          do_prob: float, large_prob: float, ground_prob: float,
                          max_airborne_cap: float | None = None):
    """Compute epoch-wise v6 dataset and physics curriculum schedule."""
    if curriculum_epochs <= 0:
        tau = 1.0
    else:
        tau = min(1.0, max(0.0, (epoch - 1) / max(1, curriculum_epochs - 1)))
    cur_hard = min(hard_prob, 0.15 + tau * max(0.0, hard_prob - 0.15)) if hard_prob > 0 else 0.0
    cur_fault = min(fault_prob, 0.10 + tau * max(0.0, fault_prob - 0.10)) if fault_prob > 0 else 0.0
    cur_large = min(large_prob, 0.10 + tau * max(0.0, large_prob - 0.10)) if large_prob > 0 else 0.0
    cur_do = min(do_prob, 0.10 + tau * max(0.0, do_prob - 0.10)) if do_prob > 0 else 0.0
    if ground_prob >= 1.0 or (max_airborne_cap is not None and float(max_airborne_cap) <= 2.0):
        cur_ground = 1.0
        cur_air_max = float(max_airborne_cap if max_airborne_cap is not None else 2.0)
    else:
        # Keep ground surveys primary (~0.78 -> ground_prob) while gently widening secondary airborne ceiling
        cur_ground = ground_prob + (1.0 - tau) * max(0.0, 0.78 - ground_prob)
        hi_air = float(CLEARANCE_AIRBORNE_V6[1] if max_airborne_cap is None else max_airborne_cap)
        cur_air_max = min(hi_air, 15.0 + tau * max(0.0, hi_air - 15.0))
    return {
        "hard_prob": cur_hard,
        "fault_prob": cur_fault,
        "large_prob": cur_large,
        "do_prob": cur_do,
        "ground_prob": min(1.0, cur_ground),
        "max_airborne": cur_air_max,
        "subvox_cap_prob": 0.0,
        "exterior_mass_prob": 0.15 + 0.25 * tau,
        "pregrid_blur_prob": 0.05 + 0.15 * tau,
    }


def _call_crit(crit, pred, truth, clean, z_obs, aux=None, unit_id=None,
               max_unit_id: int | None = None, stats_as_tensors: bool = False,
               ftg_clean=None, z_obs_ftg=None):
    """Call ``CompoundInversionLoss`` passing optional zero-sync kwargs when supported."""
    params = getattr(crit, "_cached_fwd_params", None)
    if params is None:
        params = set(inspect.signature(crit.forward).parameters.keys())
        try:
            crit._cached_fwd_params = params
        except Exception:
            pass
    kw = {"aux": aux}
    if unit_id is not None and "unit_id" in params:
        kw["unit_id"] = unit_id
    if max_unit_id is not None and "max_unit_id" in params:
        kw["max_unit_id"] = max_unit_id
    if stats_as_tensors and "stats_as_tensors" in params:
        kw["stats_as_tensors"] = True
    if ftg_clean is not None and "ftg_clean" in params:
        kw["ftg_clean"] = ftg_clean
    if z_obs_ftg is not None and "z_obs_ftg" in params:
        kw["z_obs_ftg"] = z_obs_ftg
    return crit(pred, truth, clean, z_obs, **kw)


@torch.no_grad()
def prepare_v6_batch(batch, op_bank, subvox_cap_bank, asp_list, dev, batch_op,
                     dropout_prob: float, sim_kwargs: dict | None = None,
                     use_v7_input: bool = False, in_channels: int = 5,
                     v10_physics: bool = False, clean_pair_frac: float = 0.0,
                     step_idx: int = 1, max_nuisance_rel_rms: float = 0.0,
                     want_clean_twin: bool = False):
    """Simulate v6/v7/v9.2/v12 physics + optional Option-B clean/noisy pairing + D4 augment + 5/6-ch input."""
    if len(batch) >= 8:
        rho, uid, t, clr, nf, _, asp_idx, prior_vec = batch[:8]
    else:
        rho, uid, t, clr, nf, _, asp_idx = batch
        prior_vec = None
    b_full = int(rho.shape[0])
    n_pairs, replace_single = (0, False)
    if float(clean_pair_frac) > 0.0:
        from v12.physics import compute_clean_pair_count
        n_pairs, replace_single = compute_clean_pair_count(b_full, step_idx, float(clean_pair_frac))
    n_u = b_full - n_pairs
    make_ext_clean = bool(want_clean_twin and n_pairs == 0 and (not replace_single))
    need_clean_obs = (n_pairs > 0) or replace_single or make_ext_clean
    if n_pairs > 0:
        rho, uid, t, clr, nf, asp_idx = (
            rho[:n_u], uid[:n_u], t[:n_u], clr[:n_u], nf[:n_u], asp_idx[:n_u],
        )
        if prior_vec is not None:
            prior_vec = prior_vec[:n_u]
    # Compute integer aspect list and max unit_id on CPU BEFORE .to(dev) -> zero MPS->CPU sync stalls!
    asp_idx_list = [int(i) for i in asp_idx.detach().cpu().tolist()]
    batch_op.last_max_unit_id = min(16, int(uid.detach().cpu().amax().item()))
    rho = rho.to(dev)
    uid = uid.to(dev)
    t = t.to(dev)
    clr = clr.to(dev)
    nf = nf.to(dev)
    if prior_vec is not None:
        prior_vec = prior_vec.to(dev, dtype=rho.dtype)
    b, _, _, nx, ny = rho.shape
    obs = torch.empty((b, 1, nx, ny), device=dev, dtype=rho.dtype)
    clean = torch.empty((b, 1, nx, ny), device=dev, dtype=rho.dtype)
    z_obs = torch.empty((b, nx, ny), device=dev, dtype=rho.dtype)
    vm = torch.ones((b, 1, nx, ny), device=dev, dtype=rho.dtype)
    clean_obs = torch.empty_like(obs) if need_clean_obs else None
    clean_vm = torch.ones_like(vm) if need_clean_obs else None
    want_v7 = bool(use_v7_input or int(in_channels) >= 6)
    dmodes = ["raw"] * b if want_v7 else None
    kw = dict(sim_kwargs or {})
    for ai, op_i in enumerate(op_bank):
        pos = [j for j, v in enumerate(asp_idx_list) if v == ai]
        if pos:
            sel = torch.tensor(pos, device=dev, dtype=torch.long)
            cap_i = None if subvox_cap_bank is None else subvox_cap_bank[ai]
            if want_v7:
                sim_out = simulate_batch(
                    op_i, rho[sel], t[sel], clr[sel], nf[sel],
                    dropout_prob=dropout_prob, return_mask=True, v6_physics=True,
                    subvox_cap_op=cap_i, return_detrend_modes=True, v10_physics=v10_physics,
                    max_nuisance_rel_rms=float(max_nuisance_rel_rms),
                    return_clean_aligned=need_clean_obs, **kw,
                )
                if need_clean_obs:
                    o_a, c_a, z_a, v_a, dm_a, co_a, cvm_a = sim_out
                    clean_obs[sel], clean_vm[sel] = co_a, cvm_a
                else:
                    o_a, c_a, z_a, v_a, dm_a = sim_out
                for src_idx, dst_idx in enumerate(pos):
                    dmodes[dst_idx] = dm_a[src_idx]
            else:
                sim_out = simulate_batch(
                    op_i, rho[sel], t[sel], clr[sel], nf[sel],
                    dropout_prob=dropout_prob, return_mask=True, v6_physics=True,
                    subvox_cap_op=cap_i, max_nuisance_rel_rms=float(max_nuisance_rel_rms),
                    return_clean_aligned=need_clean_obs, **kw,
                )
                if need_clean_obs:
                    o_a, c_a, z_a, v_a, co_a, cvm_a = sim_out
                    clean_obs[sel], clean_vm[sel] = co_a, cvm_a
                else:
                    o_a, c_a, z_a, v_a = sim_out
            obs[sel], clean[sel], z_obs[sel], vm[sel] = o_a, c_a, z_a, v_a
    if n_pairs > 0:
        # Option B: append clean twins of scenes 0..n_pairs-1 with identical geology, terrain,
        # clearance, aspect, detrend_mode, and shared D4 augmentation below.
        rho = torch.cat([rho, rho[:n_pairs]], dim=0)
        uid = torch.cat([uid, uid[:n_pairs]], dim=0)
        t = torch.cat([t, t[:n_pairs]], dim=0)
        clr = torch.cat([clr, clr[:n_pairs]], dim=0)
        obs = torch.cat([obs, clean_obs[:n_pairs]], dim=0)
        clean = torch.cat([clean, clean[:n_pairs]], dim=0)
        z_obs = torch.cat([z_obs, z_obs[:n_pairs]], dim=0)
        vm = torch.cat([vm, clean_vm[:n_pairs]], dim=0)
        asp_idx_list = asp_idx_list + asp_idx_list[:n_pairs]
        if prior_vec is not None:
            prior_vec = torch.cat([prior_vec, prior_vec[:n_pairs]], dim=0)
        if dmodes is not None:
            dmodes = dmodes + dmodes[:n_pairs]
        b = b_full
    elif replace_single:
        obs, vm = clean_obs, clean_vm
    k_rot = int(torch.randint(0, 4 if nx == ny else 2, (1,)).item()) * (1 if nx == ny else 2)
    do_flip = bool(torch.randint(0, 2, (1,)).item())
    rho, t, obs, clean, z_obs, vm, clr, uid = augment_d4(
        rho, t, obs, clean, z_obs, valid_mask=vm, k=k_rot, flip=do_flip, clearance=clr, unit_id=uid,
    )
    if make_ext_clean and clean_obs is not None:
        if k_rot:
            clean_obs = torch.rot90(clean_obs, k_rot, dims=(-2, -1))
            clean_vm = torch.rot90(clean_vm, k_rot, dims=(-2, -1))
        if do_flip:
            clean_obs = torch.flip(clean_obs, dims=(-1,))
            clean_vm = torch.flip(clean_vm, dims=(-1,))
    asp_vals = torch.tensor([asp_list[i] for i in asp_idx_list], device=dev, dtype=rho.dtype)
    depth_totals = (rho.shape[2] * CELL) * asp_vals.view(b, 1, 1)
    if want_v7:
        x = build_v7_input(
            obs, t, depth_totals, valid_mask=vm, aspect=asp_vals, clearance=clr,
            detrend_modes=dmodes,
        )
        if make_ext_clean and clean_obs is not None:
            batch_op.last_clean_twin_x = build_v7_input(
                clean_obs, t, depth_totals, valid_mask=clean_vm, aspect=asp_vals, clearance=clr,
                detrend_modes=dmodes,
            )
        else:
            batch_op.last_clean_twin_x = None
    else:
        x = build_v6_input(obs, t, depth_totals, valid_mask=vm, aspect=asp_vals, clearance=clr)
        if make_ext_clean and clean_obs is not None:
            batch_op.last_clean_twin_x = build_v6_input(
                clean_obs, t, depth_totals, valid_mask=clean_vm, aspect=asp_vals, clearance=clr,
            )
        else:
            batch_op.last_clean_twin_x = None
    batch_op.last_clean_pair_count = int(n_pairs)
    batch_op.last_prior_vec = prior_vec
    batch_op.aspect_indices = asp_idx_list
    return x, rho, uid, clean, z_obs


_LOSS_COMP_NAMES = (
    "sup", "data", "ftg_data", "cls", "coherence", "keel", "denoise", "clean_cons", "prior_bounds", "crps", "edt", "coarse",
    "tier", "rho_init", "nll", "peak_amp", "focus", "iter_data",
)


def _record_loss_components(dst: dict, stats: dict, prefix: str, denom: float = 1.0):
    inv_d = 1.0 / max(float(denom), 1.0)
    for name in _LOSS_COMP_NAMES:
        val = float(stats.get(f"wloss_{name}", 0.0)) * inv_d
        if val > 0.0:
            dst[f"{prefix}wloss_{name}"] = val


def _merge_bucket_metrics(bucket_metrics: dict, weights: dict):
    all_keys = set()
    for m in bucket_metrics.values():
        all_keys.update(m.keys())
    comb = {}
    for k in sorted(all_keys):
        num, den = 0.0, 0.0
        for bname, w in weights.items():
            val = bucket_metrics.get(bname, {}).get(k, float("nan"))
            if not np.isnan(val):
                num += w * val
                den += w
        comb[k] = num / den if den > 0 else float("nan")
    return comb


@torch.no_grad()
def validate_v6_buckets(eval_model, model, forward_with_aux, buckets: dict, crit,
                        batch_op, canonical_op, showcase_tuple=None, weights=None,
                        force_v3_loss: bool = False, fgn_val_k: int = 1,
                        lambda_crps: float = 0.0, crps_sup_scale: float = 0.50,
                        member_target_scale: float = 0.25, prior_mode: str | None = None):
    """Evaluate all 4 stratified v6 buckets cleanly and return composite loss/metrics & monitor tensors."""
    eval_model.eval()
    w_map = dict(V6_BUCKET_WEIGHTS if weights is None else weights)
    orig_canon = batch_op.canonical_op
    orig_idx = batch_op.aspect_indices
    ftg_op_ref = getattr(crit, "ftg_forward_op", None)
    orig_ftg_canon = None if ftg_op_ref is None else ftg_op_ref.canonical_op
    orig_ftg_idx = None if ftg_op_ref is None else ftg_op_ref.aspect_indices
    use_fgn_val = (int(fgn_val_k) >= 2) and hasattr(eval_model, "forward_ensemble")
    bucket_losses, bucket_metrics = {}, {}
    bucket_preds = {}
    try:
        chunk_counter = 0
        for bname, chunks in buckets.items():
            tot_n = 0
            loss_sum = 0.0
            agg_m = {}
            weight_m = {}
            seen_keys = set()
            b_preds = []
            for ch in chunks:
                chunk_counter += 1
                batch_op.aspect_indices = None
                batch_op.canonical_op = ch["op"]
                n_c = ch["truth"].shape[0]
                ch_prior = None
                if prior_mode is not None:
                    from v14.priors import build_val_prior_vecs
                    ch_prior = build_val_prior_vecs(ch["truth"], mode=prior_mode).to(
                        device=ch["x"].device, dtype=ch["x"].dtype,
                    )
                if use_fgn_val:
                    k_val = int(fgn_val_k)
                    gen = torch.Generator(device="cpu").manual_seed(9024 + chunk_counter)
                    fgn_dim = int(getattr(eval_model, "fgn_dim", 32))
                    z_val = torch.randn((n_c * k_val, fgn_dim), generator=gen).to(
                        device=ch["x"].device, dtype=ch["x"].dtype,
                    )
                    # Micro-batch FGN validation so at most <=4 3D draws live on MPS at once
                    v_bs = max(1, 4 // k_val)
                    if n_c <= v_bs:
                        ens_kw = {"k": k_val, "return_aux": True, "z_noise": z_val}
                        if ch_prior is not None:
                            ens_kw["prior"] = ch_prior
                        preds_k, a_k = eval_model.forward_ensemble(ch["x"], **ens_kw)
                    else:
                        pk_parts, ak_parts = [], []
                        for vi in range(0, n_c, v_bs):
                            vj = min(n_c, vi + v_bs)
                            ens_kw = {
                                "k": k_val, "return_aux": True,
                                "z_noise": z_val[vi * k_val:vj * k_val],
                            }
                            if ch_prior is not None:
                                ens_kw["prior"] = ch_prior[vi:vj]
                            pk_i, ak_i = eval_model.forward_ensemble(ch["x"][vi:vj], **ens_kw)
                            pk_parts.append(pk_i)
                            if ak_i is not None:
                                ak_parts.append(ak_i)
                        preds_k = torch.cat(pk_parts, dim=1)
                        if ak_parts:
                            a_k = {}
                            for ak_key, ak_v0 in ak_parts[0].items():
                                if isinstance(ak_v0, torch.Tensor):
                                    a_k[ak_key] = torch.cat([d_i[ak_key] for d_i in ak_parts], dim=0)
                                else:
                                    a_k[ak_key] = ak_v0
                        else:
                            a_k = None
                    if force_v3_loss and a_k is not None:
                        a_k["use_v3_loss"] = True
                    p_c = preds_k.mean(dim=0)
                    b_preds.append(p_c)
                    if getattr(crit, "ftg_forward_op", None) is not None and "ftg_op" in ch:
                        crit.ftg_forward_op.aspect_indices = None
                        crit.ftg_forward_op.canonical_op = ch["ftg_op"]
                    closs, cstats = crit.forward_fgn_ensemble(
                        preds_k, ch["truth"], d_clean=ch["clean"], z_obs=ch["z_obs"],
                        aux_k=a_k, unit_id=ch["unit_id"],
                        lambda_crps=float(lambda_crps), pointwise_scale=float(crps_sup_scale),
                        member_target_scale=float(member_target_scale),
                        ftg_clean=ch.get("ftg_clean"), z_obs_ftg=ch.get("z_obs_ftg"),
                    )
                    log_var_eval = torch.log(preds_k.var(dim=0, unbiased=True).clamp_min(1e-6))
                    # Monitor per-member opposite-sign halo to guarantee sharp, halo-free draws
                    mem_halos = []
                    for kk in range(int(fgn_val_k)):
                        m_kk = compute_metrics(
                            preds_k[kk], ch["truth"], ch["clean"], ch["z_obs"], ch["op"], ch["dz"],
                            unit_id=ch["unit_id"], detrend_modes=ch.get("detrend_modes"),
                        )
                        if not np.isnan(m_kk.get("halo_opp", float("nan"))):
                            mem_halos.append(float(m_kk["halo_opp"]))
                else:
                    if ch_prior is not None:
                        p_c, a_c = eval_model(ch["x"], return_aux=True, prior=ch_prior)
                    else:
                        p_c, a_c = forward_with_aux(eval_model, ch["x"])
                    if a_c is None and force_v3_loss:
                        a_c = {}
                    if force_v3_loss and a_c is not None:
                        a_c["use_v3_loss"] = True
                    b_preds.append(p_c)
                    if getattr(crit, "ftg_forward_op", None) is not None and "ftg_op" in ch:
                        crit.ftg_forward_op.aspect_indices = None
                        crit.ftg_forward_op.canonical_op = ch["ftg_op"]
                    closs, cstats = _call_crit(
                        crit, p_c, ch["truth"], ch["clean"], ch["z_obs"], aux=a_c, unit_id=ch["unit_id"],
                        ftg_clean=ch.get("ftg_clean"), z_obs_ftg=ch.get("z_obs_ftg"),
                    )
                    log_var_eval = None if a_c is None else a_c.get("log_var")
                    mem_halos = None

                loss_sum += float(closs) * n_c
                met, met_cnt = compute_metrics(
                    p_c, ch["truth"], ch["clean"], ch["z_obs"], ch["op"], ch["dz"],
                    unit_id=ch["unit_id"], detrend_modes=ch.get("detrend_modes"),
                    return_counts=True,
                )
                if cstats.get("loss_coherence", 0.0) > 0.0:
                    met["val_coherence"] = float(cstats["loss_coherence"])
                if "loss_crps" in cstats:
                    met["val_crps"] = float(cstats["loss_crps"])
                if "ens_spread" in cstats:
                    met["ens_spread"] = float(cstats["ens_spread"])
                if mem_halos:
                    met["member_halo_opp"] = float(sum(mem_halos) / len(mem_halos))
                _record_loss_components(met, cstats, "val_")
                cal = compute_calibration_metrics(
                    p_c, ch["truth"], log_var_eval,
                    terrain=ch["terrain"], dz=ch["dz"],
                )
                met.update(cal)
                seen_keys.update(met.keys())
                for mk, mv in met.items():
                    if not np.isnan(mv):
                        w_k = met_cnt.get(mk, n_c)
                        if w_k > 0:
                            agg_m[mk] = agg_m.get(mk, 0.0) + mv * w_k
                            weight_m[mk] = weight_m.get(mk, 0) + w_k
                tot_n += n_c
            bucket_losses[bname] = loss_sum / max(1, tot_n)
            bucket_metrics[bname] = {
                mk: (agg_m[mk] / weight_m[mk] if weight_m.get(mk, 0) > 0 else float("nan"))
                for mk in seen_keys
            }
            bucket_preds[bname] = b_preds

        show_part = None
        if showcase_tuple is not None:
            sx, st, sc, sz, _ = showcase_tuple
            # Micro-chunk showcase so validation never spikes MPS buffer pools (e.g. B=8 or B*K=32)
            s_bs = min(4, max(1, 4 // max(1, int(fgn_val_k)))) if use_fgn_val else min(4, int(sx.shape[0]))
            if use_fgn_val:
                gen_s = torch.Generator(device="cpu").manual_seed(9999)
                fgn_dim = int(getattr(eval_model, "fgn_dim", 32))
                z_s = torch.randn((sx.shape[0] * int(fgn_val_k), fgn_dim), generator=gen_s).to(
                    device=sx.device, dtype=sx.dtype,
                )
                sp_parts = []
                for si in range(0, sx.shape[0], s_bs):
                    sj = min(sx.shape[0], si + s_bs)
                    z_sub = z_s[si * int(fgn_val_k):sj * int(fgn_val_k)]
                    sp_parts.append(
                        eval_model.forward_ensemble(sx[si:sj], k=int(fgn_val_k), return_aux=False, z_noise=z_sub).mean(dim=0)
                    )
                sp = torch.cat(sp_parts, dim=0)
            else:
                sp_parts = [forward_with_aux(eval_model, sx[si:si + s_bs])[0] for si in range(0, sx.shape[0], s_bs)]
                sp = torch.cat(sp_parts, dim=0)
            show_part = (sx[:, :2], st, sp, sc, sz)
    finally:
        batch_op.canonical_op = orig_canon
        batch_op.aspect_indices = orig_idx
        if ftg_op_ref is not None:
            ftg_op_ref.canonical_op = orig_ftg_canon
            ftg_op_ref.aspect_indices = orig_ftg_idx
        if eval_model is model:
            model.train()

    comp_loss = sum(w_map[b] * bucket_losses[b] for b in w_map if b in bucket_losses)
    comp_loss /= max(1e-8, sum(w_map[b] for b in w_map if b in bucket_losses))
    comp_m = _merge_bucket_metrics(bucket_metrics, w_map)

    mon_parts = []
    for bname, take_n in (("ground_clean", 4), ("ground_hard_large_detrend", 4)):
        if bname in buckets and buckets[bname]:
            c0 = buckets[bname][0]
            p0 = bucket_preds[bname][0]
            k_n = min(take_n, c0["truth"].shape[0])
            mon_parts.append((c0["x"][:k_n, :2], c0["truth"][:k_n], p0[:k_n], c0["clean"][:k_n], c0["z_obs"][:k_n]))
    if show_part is not None:
        mon_parts.append(show_part)
    mon_tensors = tuple(torch.cat(seq, dim=0) for seq in zip(*mon_parts)) if mon_parts else None
    return comp_loss, comp_m, bucket_losses, bucket_metrics, mon_tensors


def _build_train_loader(train_ds, batch_size: int, num_workers: int):
    if num_workers > 0:
        try:
            return DataLoader(
                train_ds, batch_size=batch_size, num_workers=num_workers,
                persistent_workers=True, drop_last=True,
            )
        except (OSError, PermissionError, RuntimeError) as exc:
            print(f"Warning: num_workers={num_workers} unavailable ({exc}); falling back to num_workers=0", flush=True)
    return DataLoader(train_ds, batch_size=batch_size, num_workers=0, drop_last=True)


def _load_ckpt_weights_compat(
    target_model: torch.nn.Module,
    state_dict: dict,
    strict: bool = True,
    src_variant: str | None = None,
) -> set[str]:
    """Load checkpoint weights, permitting partial/warm-start migration when ``strict=False``.

    Returns the set of verbatim-transferred backbone keys (populated for v11->v12 and
    v12->pruned-v12 warm-starts).
    """
    if strict:
        target_model.load_state_dict(state_dict, strict=True)
        return set()
    if type(target_model).__name__ == "PotentialFieldTransformer3DV14":
        from v14.model import load_v13_to_v14_warmstart
        exact_keys, stats = load_v13_to_v14_warmstart(target_model, state_dict)
        tot = max(1, stats["total_params"])
        print(
            f"v14 warm-start transfer: exact={stats['exact_params']/1e6:.2f}M "
            f"({100.0*stats['exact_params']/tot:.2f}%), "
            f"sliced={stats['sliced_params']/1e3:.1f}K, "
            f"new={stats['new_params']/1e3:.1f}K, "
            f"dropped={stats['dropped_params']/1e3:.1f}K",
            flush=True,
        )
        return exact_keys
    if type(target_model).__name__ == "PotentialFieldTransformer3DV13":
        from v13.model import load_v12_to_v13_warmstart
        exact_keys, stats = load_v12_to_v13_warmstart(target_model, state_dict)
        tot = max(1, stats["total_params"])
        print(
            f"v13 warm-start transfer: exact={stats['exact_params']/1e6:.2f}M "
            f"({100.0*stats['exact_params']/tot:.2f}%), "
            f"widened={stats['widened_params']/1e3:.1f}K, "
            f"new={stats['new_params']/1e3:.1f}K",
            flush=True,
        )
        return exact_keys
    if type(target_model).__name__ == "PotentialFieldTransformer3DV12":
        target_is_pruned = (
            not getattr(target_model, "use_deriv_stem", False)
            and not getattr(target_model, "use_stage2_pd2", False)
        )
        if src_variant == "v12" or (src_variant in ("v13", "v13_ground") and target_is_pruned):
            from v12.model import load_v12_pruned_warmstart
            exact_keys, stats = load_v12_pruned_warmstart(target_model, state_dict)
            tot = max(1, stats["total_params"])
            dst_v = getattr(target_model, "variant", "v12")
            from_tag = "" if (src_variant is None or src_variant == dst_v) else f" from {src_variant}"
            print(
                f"{dst_v} pruned transfer{from_tag}: "
                f"exact={stats['exact_params']/1e6:.2f}M ({100.0*stats['exact_params']/tot:.2f}%), "
                f"sliced={stats['sliced_params']/1e3:.1f}K, "
                f"dropped={stats['dropped_params']/1e3:.1f}K",
                flush=True,
            )
            return exact_keys
        if src_variant in ("v13", "v13_ground"):
            # Warm-starting unpruned v12 (deriv_stem/Stage-2 PD2 enabled) from pruned v13/v13_ground:
            # copy all matching tensors verbatim and pad/slice enc0.0.weight channels 0:20 safely.
            dst_sd = target_model.state_dict()
            new_sd = {k: v.clone() for k, v in dst_sd.items()}
            exact_keys_u: set[str] = set()
            n_ex = n_adapt = n_new = 0
            with torch.no_grad():
                for k, dst_t in dst_sd.items():
                    if k in state_dict and state_dict[k].shape == dst_t.shape:
                        new_sd[k] = state_dict[k].to(device=dst_t.device, dtype=dst_t.dtype).clone()
                        exact_keys_u.add(k)
                        n_ex += dst_t.numel()
                    elif k == "enc0.0.weight" and k in state_dict:
                        src_t = state_dict[k]
                        c_cp = min(20, int(src_t.shape[1]), int(dst_t.shape[1]))
                        out = torch.zeros_like(dst_t)
                        out[:, :c_cp] = src_t[:, :c_cp].to(device=dst_t.device, dtype=dst_t.dtype)
                        new_sd[k] = out
                        n_adapt += dst_t.numel()
                    else:
                        n_new += dst_t.numel()
            target_model.load_state_dict(new_sd, strict=True)
            print(
                f"v12 warm-start transfer from {src_variant}: exact={n_ex/1e6:.2f}M, "
                f"adapted={n_adapt/1e3:.1f}K, new={n_new/1e3:.1f}K",
                flush=True,
            )
            return exact_keys_u
        from v12.model import load_v11_to_v12_warmstart
        exact_keys, stats = load_v11_to_v12_warmstart(target_model, state_dict)
        tot = max(1, stats["total_params"])
        print(
            f"v12 warm-start transfer: exact={stats['exact_params']/1e6:.2f}M "
            f"({100.0*stats['exact_params']/tot:.1f}%), "
            f"remapped={stats['remapped_params']/1e6:.2f}M, "
            f"sliced={stats['sliced_params']/1e6:.2f}M, "
            f"pd2_init={stats['pd2_init_params']/1e3:.1f}K, "
            f"new={stats['new_params']/1e6:.2f}M",
            flush=True,
        )
        return exact_keys
    try:
        missing, unexpected = target_model.load_state_dict(state_dict, strict=False)
    except RuntimeError:
        cur_sd = target_model.state_dict()
        filtered = {
            k: v for k, v in state_dict.items()
            if k in cur_sd and getattr(v, "shape", None) == getattr(cur_sd[k], "shape", None)
        }
        missing, unexpected = target_model.load_state_dict(filtered, strict=False)
    if missing or unexpected:
        print(
            f"Warm-start partial load (strict=False): {len(missing)} missing, "
            f"{len(unexpected)} unexpected keys",
            flush=True,
        )
    return set()


def parse_args():
    p = argparse.ArgumentParser(description="Train the 3D gravity-inversion transformer")
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--steps", type=int, default=200,
                   help="micro-batches per epoch (optimizer steps = ceil(steps / grad-accum))")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=1,
                   help="gradient accumulation micro-steps per optimizer update")
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--n-val", type=int, default=64)
    p.add_argument("--hard-prob", type=float, default=0.50,
                   help="fraction of training samples using harder/larger composite & contact scenes [0.0-1.0]")
    p.add_argument("--num-workers", type=int, default=None,
                   help="DataLoader worker processes (default: 4 for v6/v7, 0 for v1-v5)")
    p.add_argument("--lambda-data", type=float, default=None,
                   help="physics data-misfit loss weight (default: 0.50 for v6/v7, 0.25 for v1-v5)")
    p.add_argument("--lambda-ms", type=float, default=0.05)
    p.add_argument("--lambda-cls", type=float, default=0.25, help="lithology cross-entropy weight")
    p.add_argument("--lambda-coherence", type=float, default=None,
                   help="composite-safe body-lithology coherence weight (default: 0.12 for v9.1/v9.2, 0.0 otherwise)")
    p.add_argument("--lambda-keel", type=float, default=None,
                   help="sign/unit gentle-asymmetric centroid + deep-keel loss weight (default: 0.10 for v12, 0.07 for v11, 0.12 for v9.2, 0.0 otherwise)")
    p.add_argument("--lambda-denoise", type=float, default=None,
                   help="affine-detrend-invariant dual 2D denoiser loss weight (default: 0.18 for v9.2/v11, 0.0 otherwise)")
    p.add_argument("--fgn-k", type=int, default=1,
                   help="v11 Phase-2 FGN ensemble draws per scene (1 = Phase-1 deterministic; e.g. 4 for Phase-2 Fair CRPS)")
    p.add_argument("--fgn-val-k", type=int, default=None,
                   help="v11 validation ensemble draws when --fgn-k >= 2 (default: same as --fgn-k; 1 validates deterministic z=0)")
    p.add_argument("--lambda-crps", type=float, default=None,
                   help="v11 Phase-2 Fair CRPS loss weight (default: 1.0 when --fgn-k >= 2, else 0.0)")
    p.add_argument("--crps-sup-scale", type=float, default=0.50,
                   help="pointwise L1/L2 scale during Phase-2 CRPS fine-tuning so CRPS drives spread (default: 0.50)")
    p.add_argument("--member-target-scale", type=float, default=0.25,
                   help="per-member target-pinned geometry/class scale during Phase-2 CRPS fine-tuning (default: 0.25)")
    p.add_argument("--fgn-lr-mult", type=float, default=1.0,
                   help="LR multiplier for FGN noise heads (fgn_*) relative to backbone --lr during Phase-2 (default: 1.0)")
    p.add_argument("--grad-clip", type=float, default=None,
                   help="global L2 gradient clip norm (default: 1.5 for v11, 2.5 for v9.2, 1.0 otherwise)")
    p.add_argument("--depth-boost", type=float, default=0.5, help="depth sensitivity ramp in loss [0.0 = uniform]")
    p.add_argument("--ema-decay", type=float, default=None,
                   help="EMA decay for eval/best weights (default: 0.997 for v6/v7, 0.995 for v1-v5; 0 disables)")
    p.add_argument("--warmup-epochs", type=int, default=10,
                   help="v6/v7 linear LR warmup epochs before CosineAnnealingLR")
    p.add_argument("--save-dir", type=str, default="./checkpoints")
    p.add_argument("--vol3d-stride", type=int, default=10,
                   help="save full 3D prediction volume snapshot every N epochs in addition to best/latest (0 = best+latest only)")
    p.add_argument("--refresh-sec", type=int, default=60,
                   help="web dashboard auto-refresh interval in seconds (0 disables auto-refresh, default: 60)")
    p.add_argument("--variant", type=str, default="v5", choices=["v14", "v13_ground", "v13", "v12", "v11.1", "v11", "v9.2", "v9.1", "v9", "v8", "v7", "v6", "v5", "v4", "v3", "v2", "v1"],
                   help="model architecture variant (default: v5; v14 = 6-ch surface gz + geological prior conditioning; v13_ground = 6-ch ground-gz drop-in)")
    p.add_argument("--prior-dropout", type=float, default=0.35,
                   help="v14: fraction of training scenes using blind/auto zero prior [0.0-1.0] (default: 0.35)")
    p.add_argument("--lambda-prior-bounds", type=float, default=0.08,
                   help="v14: soft out-of-bounds penalty weight when density prior bounds are active (default: 0.08)")
    p.add_argument("--prior-lr-mult", type=float, default=1.0,
                   help="v14: LR multiplier for geological prior conditioning parameters (prior_mlp, prior_cls_bias; default: 1.0)")
    p.add_argument("--model-size", type=str, default="base", choices=["slim", "base", "heavy"],
                   help="v5/v6/v7/v9/v11/v11.1/v12/v13 capacity tier: slim, base, heavy")
    p.add_argument("--ground-only", action="store_true",
                   help="train strictly on ground gz surveys (no aerial clearance, no flight-profile drift/masks; promotes --variant v13 to 6-ch v13_ground)")
    p.add_argument("--ground-clearance-min", type=float, default=None,
                   help="minimum ground gravimeter tripod clearance [m] (default: 0.30)")
    p.add_argument("--ground-clearance-max", type=float, default=None,
                   help="maximum ground clearance [m] (default: 0.45 in ground-only mode, 2.0 in mixed mode)")
    p.add_argument("--line-drift-prob", type=float, default=None,
                   help="1D flight-line DC+tilt leveling noise probability [0.0-1.0] (default: 0.0 in ground-only mode, 0.30 otherwise)")
    p.add_argument("--flight-line-dropout", action=argparse.BooleanOptionalAction, default=None,
                   help="include axis-aligned & oblique flight traverse-line dropout masks (default: disabled in ground-only mode, enabled otherwise)")
    p.add_argument("--bouguer-err-prob", type=float, default=None,
                   help="relief-correlated Bouguer terrain density error probability [0.0-1.0] (default: 0.25 for v13/v13_ground, 0.0 otherwise)")
    p.add_argument("--no-ftg-physics", action="store_true", help="v13 ablation: disable in-network OddPyramidPohankaFTG feedback")
    p.add_argument("--ftg-mode-probs", type=str, default="0.30,0.30,0.40",
                   help="v13 modality sampling weights 'p_gz_only,p_ftg_only,p_joint' (default: 0.30,0.30,0.40)")
    p.add_argument("--lambda-ftg-data", type=float, default=0.35,
                   help="v13 Pohanka 5-component FTG data-misfit loss weight (default: 0.35)")
    p.add_argument("--no-deriv-stem", action="store_true", help="v12 ablation: disable 1VD/THDR/sin(TDR) derivative stem")
    p.add_argument("--no-stage2-pd2", action="store_true", help="v12 ablation: disable 2nd full-res Stage-2 primal-dual step")
    p.add_argument("--no-amp-proj", action="store_true", help="v12 ablation: disable 2x2 polarity-separated physics amplitude projection")
    p.add_argument("--clean-pair-frac", type=float, default=None,
                   help="v12 Option-B paired clean/noisy sample fraction [0.0-0.5] (default: 0.25 for v12 Phase-1, 0.0 for Phase-2 FGN & v1-v11.1)")
    p.add_argument("--lambda-clean-cons", type=float, default=0.0,
                   help="stop-grad clean-teacher -> noisy-student consistency distillation weight (0.0 disables; reuses paired twins in Phase-1 or EMA teacher for batch_size=1/FGN)")
    p.add_argument("--max-nuisance-rms", type=float, default=None,
                   help="soft-cap per-sample stacked nuisance RMS / aligned clean RMS (default: 0.22 for v12, 0.0 disabled for v1-v11.1)")
    p.add_argument("--v12-physics-prob", type=float, default=None,
                   help="probability of applying v12 physical resolvability pruning per training sample [0.0-1.0] (default: 1.0 for v12)")
    p.add_argument("--no-pre-denoiser", action="store_true", help="v11/v11.1 ablation: disable front-end pre-denoiser before enc0")
    p.add_argument("--no-dct-stem", action="store_true", help="v11/v11.1 ablation: disable static 2D-DCT harmonic continuation branch")
    p.add_argument("--no-perceiver-lift", action="store_true", help="v11/v11.1 ablation: disable Perceiver 2D->3D cross-attention lifter")
    p.add_argument("--no-stage1-cla", action="store_true", help="v11/v11.1 ablation: disable ArchesWeather Stage-1 vertical CLA")
    p.add_argument("--no-stage1-pd2", action="store_true", help="v11/v11.1 ablation: disable Stage-1 2nd coarse primal-dual update")
    p.add_argument("--use-l2-bp", action="store_true", help="v11.1 ablation: enable damped Li & Oldenburg L2-sensitivity backprojection channel")
    p.add_argument("--no-eq-denoiser", action="store_true", help="v11.1 ablation: revert pre_denoiser to legacy CNN instead of Option C EqLayer")
    p.add_argument("--no-s-eff", action="store_true", help="v11.1 ablation: disable ramp-invariant post-detrend s_eff feature in scale_mlp")
    p.add_argument("--no-dct-taper", action="store_true", help="v11.1 ablation: disable 4-cell cosine edge taper on fine DCT band")
    p.add_argument("--no-stage1-xy-attn", action="store_true", help="v11.1/v12/v13 pruning: disable Stage-1 32x32 local XY window attention")
    p.add_argument("--no-proto-v2p", action="store_true", help="v12/v13 pruning: disable Stage-0 voxel<-prototype cross-attention & MLP (-446K params)")
    p.add_argument("--no-dual-64", action="store_true", help="v12/v13 pruning: disable Stage-2 64x64 dual_64 residual denoiser (-12K params)")
    p.add_argument("--no-spatial-fgn", action="store_true", help="v11.1 ablation: disable low-rank spatial FGN noise basis in Phase 2")
    p.add_argument("--freeze-backbone-epochs", type=int, default=0,
                   help="warm-start: freeze transferred backbone for first N epochs (pre_denoiser in v11.1, new/adapted modules in v12)")
    p.add_argument("--curriculum-epochs", type=int, default=25,
                   help="number of initial epochs to ramp difficulty & max clearance (0 disables)")
    p.add_argument("--dropout", type=float, default=None,
                   help="Dropout3d/MLP rate for v5+ (default: 0.05; overrides checkpoint dropout when explicitly passed on --resume)")
    p.add_argument("--fault-prob", type=float, default=0.40, help="v5/v6/v7 dipping fault cut probability")
    p.add_argument("--dropout-prob", type=float, default=0.35, help="v5/v6/v7 missing-station infill prob")
    p.add_argument("--large-prob", type=float, default=LARGE_BODY_PROB_V6,
                   help="v6/v7 large-area landfill/basin/pluton scene probability")
    p.add_argument("--ground-prob", type=float, default=None,
                   help="v6/v7 primary ground survey probability (default: 1.0 in ground-only mode, 0.67 otherwise)")
    p.add_argument("--no-amp", action="store_true", help="(deprecated no-op; training runs strictly in FP32)")
    p.add_argument("--resume", type=str, default="", help="continue from a checkpoint")
    p.add_argument("--warm-restart", action="store_true",
                   help="start a fresh cosine warmup+decay LR schedule over --epochs when resuming")
    p.add_argument("--reset-best", action="store_true",
                   help="re-baseline best validation loss on --resume")
    p.add_argument("--total-epochs", type=int, default=0,
                   help="optional cumulative end epoch for continuous cosine decay across resumes")
    p.add_argument("--v3-data", action="store_true",
                   help="train and validate v6/v7/v8 on clean V3 ground dataset (v6_mode=False)")
    p.add_argument("--v3-loss", action="store_true",
                   help="use V3 symmetric Jaccard/supervision/NLL/data loss instead of V6 Tversky losses")
    p.add_argument("--gui", action="store_true", help="open a live native GUI window with training graphs")
    default_dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--device", type=str, default=default_dev)
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.save_dir, exist_ok=True)
    dev = args.device
    hard_prob = min(1.0, max(0.0, float(args.hard_prob)))
    grid = (NX, NY, NZ, CELL, CELL, CELL)
    depth_total = NZ * CELL

    eff_dropout = 0.05 if args.dropout is None else float(args.dropout)
    req_variant = "v13_ground" if (args.variant == "v13" and args.ground_only) else args.variant
    if req_variant == "v14":
        from v14.model import V14_SIZE_PRESETS
        arch = dict(V14_SIZE_PRESETS[args.model_size])
        arch["dropout"] = eff_dropout
        if args.no_eq_denoiser:
            arch["use_eq_denoiser"] = False
        if args.no_amp_proj:
            arch["use_amp_proj"] = False
        if args.no_spatial_fgn:
            arch["use_spatial_fgn"] = False
    elif req_variant == "v13_ground":
        from v13.model import V13_GROUND_SIZE_PRESETS
        arch = dict(V13_GROUND_SIZE_PRESETS[args.model_size])
        arch["dropout"] = eff_dropout
        if args.no_eq_denoiser:
            arch["use_eq_denoiser"] = False
        if args.no_amp_proj:
            arch["use_amp_proj"] = False
        if args.no_stage1_xy_attn:
            arch["use_stage1_xy_attn"] = False
        if args.no_proto_v2p:
            arch["use_proto_v2p"] = False
        if args.no_dual_64:
            arch["use_dual_64"] = False
        if args.no_spatial_fgn:
            arch["use_spatial_fgn"] = False
    elif req_variant == "v13":
        from v13.model import V13_SIZE_PRESETS
        arch = dict(V13_SIZE_PRESETS[args.model_size])
        arch["dropout"] = eff_dropout
        if args.no_eq_denoiser:
            arch["use_eq_denoiser"] = False
        if args.no_ftg_physics:
            arch["use_ftg_physics"] = False
        if args.no_amp_proj:
            arch["use_amp_proj"] = False
        if args.no_stage1_xy_attn:
            arch["use_stage1_xy_attn"] = False
        if args.no_proto_v2p:
            arch["use_proto_v2p"] = False
        if args.no_dual_64:
            arch["use_dual_64"] = False
        if args.no_spatial_fgn:
            arch["use_spatial_fgn"] = False
    elif req_variant == "v12":
        from v12.model import V12_SIZE_PRESETS
        arch = dict(V12_SIZE_PRESETS[args.model_size])
        arch["dropout"] = eff_dropout
        if args.no_eq_denoiser:
            arch["use_eq_denoiser"] = False
        if args.no_deriv_stem:
            arch["use_deriv_stem"] = False
        if args.no_stage2_pd2:
            arch["use_stage2_pd2"] = False
        if args.no_amp_proj:
            arch["use_amp_proj"] = False
        if args.no_stage1_xy_attn:
            arch["use_stage1_xy_attn"] = False
        if args.no_proto_v2p:
            arch["use_proto_v2p"] = False
        if args.no_dual_64:
            arch["use_dual_64"] = False
        if args.no_spatial_fgn:
            arch["use_spatial_fgn"] = False
    elif args.variant in ("v11", "v11.1"):
        presets_v11 = V11_1_SIZE_PRESETS if args.variant == "v11.1" else V11_SIZE_PRESETS
        if presets_v11 is None:
            raise RuntimeError(f"--variant {args.variant} requires V11/V11.1 presets in model_swin3d.py / model_v11.py")
        arch = dict(presets_v11[args.model_size])
        arch["dropout"] = eff_dropout
        if args.no_pre_denoiser:
            arch["use_pre_denoiser"] = False
        if args.no_dct_stem:
            arch["use_dct_stem"] = False
        if args.no_perceiver_lift:
            arch["use_perceiver_lift"] = False
        if args.no_stage1_cla:
            arch["use_stage1_cla"] = False
        if args.no_stage1_pd2:
            arch["use_stage1_pd2"] = False
        if args.variant == "v11.1":
            if args.use_l2_bp:
                arch["use_l2_bp"] = True
            if args.no_eq_denoiser:
                arch["use_eq_denoiser"] = False
            if args.no_s_eff:
                arch["use_s_eff"] = False
            if args.no_dct_taper:
                arch["use_dct_taper"] = False
            if args.no_stage1_xy_attn:
                arch["use_stage1_xy_attn"] = False
            if args.no_spatial_fgn:
                arch["use_spatial_fgn"] = False
    elif args.variant == "v9.2":
        if V9_2_SIZE_PRESETS is None:
            raise RuntimeError("--variant v9.2 requires V9_2_SIZE_PRESETS in model_swin3d.py")
        arch = dict(V9_2_SIZE_PRESETS[args.model_size])
        arch["dropout"] = eff_dropout
    elif args.variant == "v9.1":
        if V9_1_SIZE_PRESETS is None:
            raise RuntimeError("--variant v9.1 requires V9_1_SIZE_PRESETS in model_swin3d.py")
        arch = dict(V9_1_SIZE_PRESETS[args.model_size])
        arch["dropout"] = eff_dropout
    elif args.variant == "v9":
        if V9_SIZE_PRESETS is None:
            raise RuntimeError("--variant v9 requires V9_SIZE_PRESETS in model_swin3d.py")
        arch = dict(V9_SIZE_PRESETS[args.model_size])
        arch["dropout"] = eff_dropout
    elif args.variant == "v8":
        if V8_SIZE_PRESETS is None:
            raise RuntimeError("--variant v8 requires V8_SIZE_PRESETS in model_swin3d.py")
        arch = dict(V8_SIZE_PRESETS[args.model_size])
        arch["dropout"] = eff_dropout
    elif args.variant == "v7":
        if V7_SIZE_PRESETS is None:
            raise RuntimeError("--variant v7 requires V7_SIZE_PRESETS in model_swin3d.py")
        arch = dict(V7_SIZE_PRESETS[args.model_size])
        arch["dropout"] = eff_dropout
    elif args.variant == "v6":
        if V6_SIZE_PRESETS is None:
            raise RuntimeError("--variant v6 requires V6_SIZE_PRESETS in model_swin3d.py")
        arch = dict(V6_SIZE_PRESETS[args.model_size])
        arch["dropout"] = eff_dropout
    elif args.variant == "v5":
        arch = dict(V5_SIZE_PRESETS[args.model_size])
        arch["dropout"] = eff_dropout
    else:
        arch = dict(ARCH_BY_VARIANT[args.variant])
    start_epoch, best, ck_resumed, migrating, ck_variant = 1, float("inf"), None, False, None
    if args.resume:
        ck_resumed = torch.load(args.resume, map_location="cpu")
        ck_arch = ck_resumed.get("arch", {"variant": "v1", "embed_dim": 96, "num_heads": 4, "depth": 4})
        ck_variant = str(ck_arch.get("variant", "v1"))
        if req_variant in ("v7", "v8", "v9", "v9.1", "v9.2", "v11", "v11.1", "v12", "v13", "v13_ground", "v14") and ck_variant != req_variant:
            migrating = True
            print(
                f"Warm-starting {req_variant} ({args.model_size}) from {ck_variant} checkpoint {args.resume} "
                f"(checkpoint epoch {ck_resumed.get('epoch')}, starting epoch {start_epoch})"
            )
        else:
            l2_bp_changed = (
                args.variant == "v11.1"
                and args.use_l2_bp
                and not bool(ck_arch.get("use_l2_bp", False))
            )
            pruned_flags = []
            if req_variant in ("v12", "v13", "v13_ground") and ck_variant == req_variant:
                flag_specs = [
                    ("use_amp_proj", args.no_amp_proj),
                    ("use_stage1_xy_attn", args.no_stage1_xy_attn),
                    ("use_proto_v2p", args.no_proto_v2p),
                    ("use_dual_64", args.no_dual_64),
                    ("use_spatial_fgn", args.no_spatial_fgn),
                ]
                if req_variant == "v12":
                    flag_specs = [
                        ("use_deriv_stem", args.no_deriv_stem),
                        ("use_stage2_pd2", args.no_stage2_pd2),
                    ] + flag_specs
                elif req_variant == "v13":
                    flag_specs = [("use_ftg_physics", args.no_ftg_physics)] + flag_specs
                for flag_name, no_flag in flag_specs:
                    if no_flag and bool(ck_arch.get(flag_name, True)):
                        pruned_flags.append(flag_name)
            arch = dict(ck_arch)
            if args.dropout is not None and "dropout" in arch:
                arch["dropout"] = float(args.dropout)
            if l2_bp_changed:
                arch["use_l2_bp"] = True
                migrating = True
                print(
                    f"Warm-starting {args.variant} ({args.model_size}) with --use-l2-bp from {args.resume} "
                    f"(checkpoint epoch {ck_resumed.get('epoch')}, starting epoch {start_epoch})"
                )
            elif pruned_flags:
                for flag_name in pruned_flags:
                    arch[flag_name] = False
                migrating = True
                print(
                    f"Pruning {req_variant} ({arch.get('model_size', args.model_size)}) disabling {pruned_flags} "
                    f"from {args.resume} (checkpoint epoch {ck_resumed.get('epoch')}, starting epoch {start_epoch})"
                )
            else:
                if "epoch" in ck_resumed:
                    start_epoch = ck_resumed["epoch"] + 1
                if "val_loss" in ck_resumed:
                    best = ck_resumed["val_loss"]
                print(f"Resumed weights from {args.resume} (checkpoint epoch {ck_resumed.get('epoch')}, starting epoch {start_epoch})")

    variant = arch.get("variant", "v1")
    is_v14 = variant == "v14"
    is_v13_ground = variant == "v13_ground"
    is_v13 = variant == "v13"
    is_v12 = variant in ("v12", "v13", "v13_ground", "v14")
    is_v11 = variant in ("v11", "v11.1", "v12", "v13", "v13_ground", "v14")
    is_v9_2 = variant in ("v9.2", "v11", "v11.1", "v12", "v13", "v13_ground", "v14")
    is_v9 = variant in ("v9", "v9.1", "v9.2", "v11", "v11.1", "v12", "v13", "v13_ground", "v14")
    is_v8 = variant == "v8"
    is_v7 = variant in ("v7", "v8", "v9", "v9.1", "v9.2", "v11", "v11.1", "v12", "v13", "v13_ground", "v14")
    is_v6 = variant in ("v6", "v7", "v8", "v9", "v9.1", "v9.2", "v11", "v11.1", "v12", "v13", "v13_ground", "v14")
    is_v5 = variant == "v5"
    is_v5_or_v6 = variant in ("v14", "v13_ground", "v13", "v12", "v11.1", "v11", "v9.2", "v9.1", "v9", "v8", "v7", "v6", "v5")
    same_variant_resume = ck_resumed is not None and (not migrating or ck_variant == req_variant)
    ck_gcfg_raw = (ck_resumed.get("ground_config") or {}) if same_variant_resume else {}
    prev_ground_only = bool(ck_gcfg_raw.get("ground_only", is_v13_ground or is_v14))
    ground_only = bool(args.ground_only or is_v13_ground or is_v14 or prev_ground_only)
    prior_dropout = max(0.0, min(1.0, float(args.prior_dropout)))
    lambda_prior_bounds = max(0.0, float(args.lambda_prior_bounds)) if is_v14 else 0.0
    switched_to_ground = bool(ck_resumed is not None and not migrating and ground_only and not prev_ground_only)
    # Only inherit ck_gcfg when checkpoint ground_only matches current ground_only (avoid leaking mixed defaults into --ground-only)
    ck_gcfg = ck_gcfg_raw if (ck_gcfg_raw and bool(ck_gcfg_raw.get("ground_only", False)) == ground_only) else {}
    fgn_k = max(1, int(args.fgn_k)) if is_v11 else 1
    fgn_val_k = (fgn_k if args.fgn_val_k is None else max(1, int(args.fgn_val_k))) if is_v11 else 1
    eff_lambda_crps = (1.0 if fgn_k >= 2 else 0.0) if args.lambda_crps is None else float(args.lambda_crps)
    grad_clip = (1.5 if is_v11 else (2.5 if is_v9_2 else 1.0)) if args.grad_clip is None else float(args.grad_clip)
    use_v6_data = is_v6 and (not args.v3_data)
    num_workers = (4 if use_v6_data else 0) if args.num_workers is None else int(args.num_workers)
    ema_decay = (0.997 if is_v6 else 0.995) if args.ema_decay is None else float(args.ema_decay)
    clean_pair_frac = (
        (0.25 if (is_v12 and fgn_k == 1) else 0.0)
        if args.clean_pair_frac is None else max(0.0, min(0.5, float(args.clean_pair_frac)))
    )
    lambda_clean_cons = max(0.0, float(args.lambda_clean_cons))
    max_nuisance_rms = (
        (0.22 if is_v12 else 0.0)
        if args.max_nuisance_rms is None else max(0.0, float(args.max_nuisance_rms))
    )
    v12_physics_prob = (
        (1.0 if is_v12 else 0.0)
        if args.v12_physics_prob is None else max(0.0, min(1.0, float(args.v12_physics_prob)))
    )

    fault_prob = float(args.fault_prob) if (use_v6_data or is_v5) else 0.0
    do_prob = float(args.dropout_prob) if (use_v6_data or is_v5) else 0.0
    large_prob = min(1.0, max(0.0, float(args.large_prob)))
    ground_prob = min(
        1.0,
        max(
            0.0,
            float(
                args.ground_prob
                if args.ground_prob is not None
                else (1.0 if ground_only else GROUND_PROB_V6)
            ),
        ),
    )
    g_clr_lo = max(
        0.0,
        float(
            args.ground_clearance_min
            if args.ground_clearance_min is not None
            else ck_gcfg.get("ground_clearance_range", (0.30, 0.45))[0]
        ),
    )
    g_clr_hi = max(
        g_clr_lo,
        float(
            args.ground_clearance_max
            if args.ground_clearance_max is not None
            else (
                ck_gcfg.get("ground_clearance_range", (0.30, 0.45))[1]
                if ck_gcfg
                else (0.45 if ground_only else 2.0)
            )
        ),
    )
    ground_clearance_range = (g_clr_lo, g_clr_hi)
    max_airborne_cap = g_clr_hi if ground_only else None
    line_drift_prob = max(
        0.0,
        min(
            1.0,
            float(
                args.line_drift_prob
                if args.line_drift_prob is not None
                else (
                    ck_gcfg.get("line_drift_prob", 0.0)
                    if ck_gcfg
                    else (0.0 if ground_only else 0.30)
                )
            ),
        ),
    )
    flight_line_dropout = bool(
        args.flight_line_dropout
        if args.flight_line_dropout is not None
        else (
            ck_gcfg.get("flight_line_dropout", False)
            if ck_gcfg
            else (not ground_only)
        )
    )
    bouguer_err_prob = max(
        0.0,
        min(
            1.0,
            float(
                args.bouguer_err_prob
                if args.bouguer_err_prob is not None
                else (
                    ck_gcfg.get("bouguer_err_prob", 0.25 if (is_v13 or is_v13_ground or is_v14) else 0.0)
                    if ck_gcfg
                    else (0.25 if (is_v13 or is_v13_ground or is_v14) else 0.0)
                )
            ),
        ),
    )
    ground_config = {
        "ground_only": ground_only,
        "ground_clearance_range": list(ground_clearance_range),
        "line_drift_prob": line_drift_prob,
        "flight_line_dropout": flight_line_dropout,
        "bouguer_err_prob": bouguer_err_prob,
    }
    clear_rng = (
        ground_clearance_range if ground_only
        else (CLEARANCE_AIRBORNE_V6 if use_v6_data else (CLEARANCE_MULTI if is_v5 else CLEARANCE))
    )
    asp_list = ASPECT_MULTI if (use_v6_data or is_v5) else None

    if use_v6_data and ground_only:
        clr_desc = (
            f"{variant} ground-only [{g_clr_lo:.2f}-{g_clr_hi:.2f}m] "
            f"(no aerial, line_drift={line_drift_prob:.2f}, flight_mask={'ON' if flight_line_dropout else 'OFF'}, "
            f"bouguer={bouguer_err_prob:.2f}), large {large_prob:.0%}, workers {num_workers}, ema {ema_decay:.3f}"
            + (f", clean_pair {clean_pair_frac:.0%}" if clean_pair_frac > 0.0 else "")
            + (f", prior_drop {prior_dropout:.0%}, p_bnd {lambda_prior_bounds:.2f}" if is_v14 else "")
            + (f", clean_cons {lambda_clean_cons:.2f}" if lambda_clean_cons > 0.0 else "")
            + (f", nuis_cap {max_nuisance_rms:.2f}" if max_nuisance_rms > 0.0 else "")
        )
    else:
        clr_desc = (
            f"{variant} primary ground {ground_prob:.0%} ({g_clr_lo:.2f}-{g_clr_hi:.2f}m) + relief drape, "
            f"line_drift={line_drift_prob:.2f}, large {large_prob:.0%}, workers {num_workers}, ema {ema_decay:.3f}"
            + (f", clean_pair {clean_pair_frac:.0%}" if clean_pair_frac > 0.0 else "")
            + (f", prior_drop {prior_dropout:.0%}, p_bnd {lambda_prior_bounds:.2f}" if is_v14 else "")
            + (f", clean_cons {lambda_clean_cons:.2f}" if lambda_clean_cons > 0.0 else "")
            + (f", nuis_cap {max_nuisance_rms:.2f}" if max_nuisance_rms > 0.0 else "")
            if use_v6_data else (
                "clearance 0.30-80m, multi-aspect"
                if is_v5 else (f"{variant} ground clearance 0.30-0.40 m (v3 data)" if is_v6 else "ground clearance 0.30-0.40 m")
            )
        )
    print(f"Device {dev} (FP32) | {args.epochs} epochs x {args.steps} steps x batch {args.batch_size} | "
          f"grid {NX}x{NY}x{NZ} @ {CELL} m | hard-prob {hard_prob:.2f} | {clr_desc}")
    print(f"Monitor: {os.path.join(args.save_dir, 'training_monitor.png')} "
          f"| HTML: {os.path.join(args.save_dir, 'dashboard.html')} | GUI window: {'ON' if args.gui else 'OFF (pass --gui)'}")

    ftg_op_bank = None
    batch_ftg_op = None
    ftg_mode_probs = tuple(float(x) for x in str(args.ftg_mode_probs).split(","))
    if len(ftg_mode_probs) != 3:
        ftg_mode_probs = (0.30, 0.30, 0.40)
    h_min_grav = (-max(25.0, g_clr_hi + 5.0)) if ground_only else -220.0
    if use_v6_data:
        op_bank = [TerrainGravityOperator(NX, NY, NZ, CELL, CELL, CELL * a, h_min=h_min_grav).to(dev) for a in asp_list]
        subvox_cap_bank = [SubvoxelCapOperator(NX, NY, CELL, CELL, CELL * a).to(dev) for a in asp_list]
        op = op_bank[asp_list.index(1.0)] if 1.0 in asp_list else TerrainGravityOperator(*grid, h_min=h_min_grav).to(dev)
        batch_op = BatchAspectOperator(op_bank, op)
        if is_v13:
            from v13.data import BatchAspectFTGOperator
            from v13.pohanka import TerrainPohankaFTGOperator
            ftg_op_bank = [TerrainPohankaFTGOperator(NX, NY, NZ, CELL, CELL, CELL * a, h_min=-220.0).to(dev) for a in asp_list]
            ftg_canon = ftg_op_bank[asp_list.index(1.0)] if 1.0 in asp_list else ftg_op_bank[0]
            batch_ftg_op = BatchAspectFTGOperator(ftg_op_bank, ftg_canon)
    elif is_v5:
        op_bank = [TerrainGravityOperator(NX, NY, NZ, CELL, CELL, CELL * a, h_min=-85.0).to(dev) for a in asp_list]
        subvox_cap_bank = None
        op = op_bank[asp_list.index(1.0)] if 1.0 in asp_list else TerrainGravityOperator(*grid, h_min=-85.0).to(dev)
        batch_op = BatchAspectOperator(op_bank, op)
    else:
        op_bank = None
        subvox_cap_bank = None
        op = TerrainGravityOperator(*grid, h_min=-220.0 if is_v6 else -85.0).to(dev)
        batch_op = op

    monitor = TrainingMonitor(args.save_dir, gui=args.gui, vol3d_stride=args.vol3d_stride,
                              forward_op=op, refresh_sec=args.refresh_sec)
    train_ds = BodyTerrainDataset(
        args.steps * args.batch_size, *grid, hard_prob=hard_prob,
        fault_prob=fault_prob, clearance_range=clear_rng, aspect_ratios=asp_list,
        v6_mode=use_v6_data, large_prob=large_prob, ground_prob=ground_prob,
        max_airborne=(g_clr_hi if ground_only else CLEARANCE_AIRBORNE_V6[1]),
        v10_physics=is_v9_2, v12_physics=(is_v12 and v12_physics_prob > 0.0),
        v12_physics_prob=v12_physics_prob,
        ground_clearance_range=ground_clearance_range,
        return_prior=is_v14, prior_dropout=prior_dropout,
    )
    loader = _build_train_loader(train_ds, args.batch_size, num_workers)

    val_ch = int(arch.get("in_channels", 6)) if is_v7 else (5 if is_v5_or_v6 else 2)
    clr_clamp_val = CLEARANCE_CLAMP_V6 if is_v6 else 4.0
    show_tuple = make_category_showcase(
        op, dev, grid, seed=4024, in_channels=val_ch, clearance_clamp=clr_clamp_val, v6_physics=False,
        ground_only=ground_only, ground_clearance_range=ground_clearance_range,
        line_drift_prob=line_drift_prob, flight_line_dropout=flight_line_dropout,
    )
    show_x, show_true, show_clean, show_z, show_labels = show_tuple

    v6_buckets = None
    vx = vtrue = vclean = vz = hard_val = None
    mon_detrend_modes = None
    if use_v6_data:
        eff_n_val = 128 if args.n_val == 64 else args.n_val
        n_per_bucket = max(8, eff_n_val // 4)
        op_bank_map = {i: o for i, o in enumerate(op_bank)}
        cap_bank_map = {i: c for i, c in enumerate(subvox_cap_bank)}
        val_chunk_sz = min(8, max(4, int(args.batch_size)))
        v6_buckets = make_v6_val_buckets(
            n_per_bucket, 2024, op, op_bank_map, dev, grid,
            subvox_cap_bank=cap_bank_map, aspect_ratios=asp_list, chunk_size=val_chunk_sz, in_channels=val_ch,
            ground_only=ground_only, ground_clearance_range=ground_clearance_range,
            line_drift_prob=line_drift_prob, flight_line_dropout=flight_line_dropout,
            bouguer_err_prob=bouguer_err_prob,
        )
        if is_v13 and ftg_op_bank is not None:
            from v13.data import attach_v13_ftg_to_buckets
            ftg_bank_map = {i: o for i, o in enumerate(ftg_op_bank)}
            attach_v13_ftg_to_buckets(v6_buckets, ftg_bank_map, batch_ftg_op.canonical_op, mode="mixed")
        n_gc = min(4, v6_buckets["ground_clean"][0]["truth"].shape[0])
        n_hl = min(4, v6_buckets["ground_hard_large_detrend"][0]["truth"].shape[0])
        mon_labels = ("Ground",) * n_gc + ("HardLarge",) * n_hl + show_labels
        gc_dm = list(v6_buckets["ground_clean"][0].get("detrend_modes") or (["raw"] * n_gc))[:n_gc]
        hl_dm = list(v6_buckets["ground_hard_large_detrend"][0].get("detrend_modes") or (["raw"] * n_hl))[:n_hl]
        mon_detrend_modes = gc_dm + hl_dm + ["raw"] * len(show_labels)
    else:
        vx, vtrue, vclean, vz = make_fixed_set(
            args.n_val, 2024, op, dev, grid, hard_prob=0.0, in_channels=val_ch,
            fault_prob=fault_prob * 0.75, clearance_range=clear_rng, dropout_prob=do_prob * 0.75,
            clearance_clamp=clr_clamp_val, v6_mode=False,
        )
        if hard_prob > 0.0:
            n_hard = max(8, args.n_val // 2)
            hard_val = make_fixed_set(
                n_hard, 3024, op, dev, grid, hard_prob=1.0, in_channels=val_ch,
                fault_prob=fault_prob, clearance_range=clear_rng, dropout_prob=do_prob,
                clearance_clamp=clr_clamp_val, v6_mode=False,
            )
            mon_labels = ("Std",) * min(4, len(vx)) + ("Hard",) * min(4, len(hard_val[0])) + show_labels
        else:
            mon_labels = ("Std",) * min(8, len(vx)) + show_labels

    model = create_model(NX, NY, NZ, **arch).to(dev)
    warmstart_exact_keys: set[str] = set()
    if ck_resumed is not None:
        src_sd = (
            ck_resumed["model_state_dict"]
            if migrating
            else ck_resumed.get("raw_model_state_dict", ck_resumed["model_state_dict"])
        )
        warmstart_exact_keys = _load_ckpt_weights_compat(
            model, src_sd, strict=not migrating, src_variant=ck_variant,
        )
    grad_accum = max(1, int(args.grad_accum))
    opt_steps_per_ep = max(1, math.ceil(args.steps / grad_accum))
    init_updates = 0 if (migrating or not args.resume) else (start_epoch - 1) * opt_steps_per_ep
    ema = ModelEMA(model, ema_decay, lambda: create_model(NX, NY, NZ, **arch).to(dev), initial_updates=init_updates)
    if ck_resumed is not None and not migrating and ema.ema is not None and "ema_state_dict" in ck_resumed:
        _load_ckpt_weights_compat(ema.ema, ck_resumed["ema_state_dict"], strict=True)
    eval_model = ema.ema if ema.ema is not None else model
    forward_with_aux = ((lambda m, inp: m(inp, return_aux=True)) if variant in ("v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v9.1", "v9.2", "v11", "v11.1", "v12", "v13", "v13_ground", "v14")
                        else (lambda m, inp: (m(inp), None)))

    size_tag = f" ({arch.get('model_size', 'custom')})" if is_v5_or_v6 else ""
    curr_tag = f" | Curriculum epochs: {args.curriculum_epochs}" if (use_v6_data or is_v5) and args.curriculum_epochs > 0 else ""
    fgn_lr_mult = max(0.1, float(args.fgn_lr_mult))
    prior_lr_mult = max(0.1, float(args.prior_lr_mult)) if is_v14 else 1.0
    prior_tag = (
        f" | PriorLR={prior_lr_mult:.1f}x"
        if is_v14 and abs(prior_lr_mult - 1.0) > 1e-6 else ""
    )
    fgn_tag = (
        f" | FGN Phase-2 (K={fgn_k}, valK={fgn_val_k}, crps={eff_lambda_crps:.2f}, "
        f"supS={args.crps_sup_scale:.2f}, mtS={args.member_target_scale:.2f}"
        + (f", fgnLR={fgn_lr_mult:.1f}x" if abs(fgn_lr_mult - 1.0) > 1e-6 else "")
        + ")"
        if is_v11 and fgn_k >= 2 else (" | FGN Phase-1 (deterministic z=0)" if is_v11 else "")
    )
    print(f"Architecture: {variant}{size_tag} | "
          f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M{curr_tag}{fgn_tag}{prior_tag}")
    lambda_data = ((0.50 if is_v9 else (0.80 if is_v8 else 0.50)) if is_v6 else 0.25) if args.lambda_data is None else float(args.lambda_data)
    crit = CompoundInversionLoss(lambda_data=lambda_data, lambda_ms=args.lambda_ms,
                                 lambda_cls=args.lambda_cls, depth_boost=args.depth_boost,
                                 forward_op=batch_op, use_v6_losses=(is_v6 and (not is_v9) and (not args.v3_loss)),
                                 lambda_coherence=args.lambda_coherence,
                                 lambda_keel=args.lambda_keel,
                                 lambda_denoise=args.lambda_denoise,
                                 lambda_crps=eff_lambda_crps,
                                 ftg_forward_op=batch_ftg_op,
                                 lambda_ftg_data=(float(args.lambda_ftg_data) if is_v13 else 0.0),
                                 lambda_clean_cons=lambda_clean_cons)

    end_epoch = start_epoch + args.epochs - 1
    total_steps = max(1, (end_epoch - start_epoch + 1) * opt_steps_per_ep)
    opt_params = [p for p in model.parameters() if p.requires_grad]
    trainable_names = {n for n, p in model.named_parameters() if p.requires_grad}
    freeze_bb_epochs = max(0, int(args.freeze_backbone_epochs))
    bb_frozen_now = False
    use_fgn_group = bool(is_v11 and abs(fgn_lr_mult - 1.0) > 1e-6)
    use_prior_group = bool(is_v14 and abs(prior_lr_mult - 1.0) > 1e-6)
    if use_fgn_group or use_prior_group:
        bb_params, fgn_params, prior_params = [], [], []
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if use_fgn_group and n.startswith("fgn_"):
                fgn_params.append(p)
            elif use_prior_group and n.startswith("prior_"):
                prior_params.append(p)
            else:
                bb_params.append(p)
        opt_groups = [{"params": bb_params, "lr": args.lr, "lr_mult": 1.0}]
        if fgn_params:
            opt_groups.append({"params": fgn_params, "lr": args.lr * fgn_lr_mult, "lr_mult": fgn_lr_mult})
        if prior_params:
            opt_groups.append({"params": prior_params, "lr": args.lr * prior_lr_mult, "lr_mult": prior_lr_mult})
        opt = torch.optim.AdamW(opt_groups if len(opt_groups) > 1 else opt_params, lr=args.lr, weight_decay=1e-4)
    else:
        opt = torch.optim.AdamW(opt_params, lr=args.lr, weight_decay=1e-4)
    if ck_resumed is not None and not args.warm_restart and not migrating and "optimizer_state_dict" in ck_resumed:
        try:
            opt.load_state_dict(ck_resumed["optimizer_state_dict"])
            for pg in opt.param_groups:
                pg["initial_lr"] = args.lr * float(pg.get("lr_mult", 1.0))
        except Exception:
            pass
    if is_v6:
        sched = build_resume_v6_scheduler(
            opt, None if migrating else ck_resumed, start_epoch, end_epoch, opt_steps_per_ep, args.warmup_epochs,
            total_epochs=args.total_epochs, warm_restart=(args.warm_restart or migrating), min_lr_frac=0.02,
        )
    elif args.resume:
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=args.lr * 0.02)
    else:
        pct_start = min(0.3, max(0.05, 2.0 / total_steps)) if total_steps > 2 else 0.5
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps,
                                                    pct_start=pct_start, div_factor=10.0, final_div_factor=50.0)

    def _eval_split(xs, ys, cs, zs):
        if use_v6_data or is_v5:
            batch_op.aspect_indices = None
        preds, aux_chunks = [], []
        with torch.no_grad():
            for i in range(0, len(xs), 8):
                p_i, a_i = forward_with_aux(eval_model, xs[i:i + 8])
                preds.append(p_i)
                if a_i is not None:
                    aux_chunks.append(a_i)
            pred = torch.cat(preds)
            if aux_chunks:
                vaux = {}
                for k, v0 in aux_chunks[0].items():
                    if isinstance(v0, torch.Tensor):
                        vaux[k] = torch.cat([c[k] for c in aux_chunks], dim=0)
                    elif isinstance(v0, (tuple, list)) and v0 and all(isinstance(t, torch.Tensor) for t in v0):
                        vaux[k] = type(v0)(
                            torch.cat([c[k][j] for c in aux_chunks], dim=0) for j in range(len(v0))
                        )
                    else:
                        vaux[k] = v0
            else:
                vaux = None
            if args.v3_loss:
                if vaux is None:
                    vaux = {}
                vaux["use_v3_loss"] = True
            sloss, sstats = _call_crit(crit, pred, ys, cs, zs, aux=vaux)
            smet = compute_metrics(pred, ys, cs, zs, op, CELL)
            if sstats.get("loss_coherence", 0.0) > 0.0:
                smet["val_coherence"] = float(sstats["loss_coherence"])
            _record_loss_components(smet, sstats, "val_")
            if vaux is not None and "log_var" in vaux:
                smet.update(compute_calibration_metrics(
                    pred, ys, vaux.get("log_var"), terrain=xs[:, 1] * depth_total, dz=CELL,
                ))
        return float(sloss), smet, pred

    def _pack_monitor(parts):
        xs, ts, ps, cs, zs = zip(*parts)
        return tuple(torch.cat(seq, dim=0) for seq in (xs, ts, ps, cs, zs))

    def _mps_empty_cache():
        if str(dev).startswith("mps") and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()

    def validate():
        _mps_empty_cache()
        if use_v6_data:
            res = validate_v6_buckets(
                eval_model, model, forward_with_aux, v6_buckets, crit,
                batch_op, op, showcase_tuple=show_tuple,
                weights=(V6_GROUND_BUCKET_WEIGHTS if ground_only else V6_BUCKET_WEIGHTS),
                force_v3_loss=args.v3_loss,
                fgn_val_k=fgn_val_k, lambda_crps=eff_lambda_crps, crps_sup_scale=float(args.crps_sup_scale),
                member_target_scale=float(args.member_target_scale),
            )
            if is_v14:
                vloss_b, vm_b, bl_b, bm_b, mon_b = res
                _mps_empty_cache()
                vp_loss, vp_m, _, _, _ = validate_v6_buckets(
                    eval_model, model, forward_with_aux, v6_buckets, crit,
                    batch_op, op, showcase_tuple=None,
                    weights=(V6_GROUND_BUCKET_WEIGHTS if ground_only else V6_BUCKET_WEIGHTS),
                    force_v3_loss=args.v3_loss,
                    fgn_val_k=fgn_val_k, lambda_crps=eff_lambda_crps,
                    crps_sup_scale=float(args.crps_sup_scale),
                    member_target_scale=float(args.member_target_scale),
                    prior_mode="preset",
                )
                vm_b["val_blind_loss"] = float(vloss_b)
                vm_b["val_prior_loss"] = float(vp_loss)
                vm_b["val_prior_iou"] = float(vp_m.get("iou", float("nan")))
                vm_b["val_prior_dz"] = float(vp_m.get("centroid_dz", float("nan")))
                vm_b["val_prior_bl1"] = float(vp_m.get("body_l1_rel", float("nan")))
                res = (0.5 * float(vloss_b) + 0.5 * float(vp_loss), vm_b, bl_b, bm_b, mon_b)
            _mps_empty_cache()
            return res
        eval_model.eval()
        std_loss, std_m, std_pred = _eval_split(vx, vtrue, vclean, vz)
        with torch.no_grad():
            show_pred, _ = forward_with_aux(eval_model, show_x)
        show_part = (show_x[:, :2], show_true, show_pred, show_clean, show_z)
        if hard_val is not None:
            vhx, vhtrue, vhclean, vhz = hard_val
            hard_loss, hard_m, hard_pred = _eval_split(vhx, vhtrue, vhclean, vhz)
            if eval_model is model:
                model.train()
            comb_loss = (1.0 - hard_prob) * std_loss + hard_prob * hard_loss
            comb_m = {}
            for k in sorted(set(std_m) | set(hard_m)):
                vs = std_m.get(k, float("nan"))
                vh = hard_m.get(k, float("nan"))
                if np.isnan(vs) and np.isnan(vh):
                    comb_m[k] = float("nan")
                elif np.isnan(vs):
                    comb_m[k] = vh
                elif np.isnan(vh):
                    comb_m[k] = vs
                else:
                    comb_m[k] = (1.0 - hard_prob) * vs + hard_prob * vh
            n_s = min(4, len(vx), len(std_pred))
            n_h = min(4, len(vhx), len(hard_pred))
            mon_tensors = _pack_monitor([
                (vx[:n_s, :2], vtrue[:n_s], std_pred[:n_s], vclean[:n_s], vz[:n_s]),
                (vhx[:n_h, :2], vhtrue[:n_h], hard_pred[:n_h], vhclean[:n_h], vhz[:n_h]),
                show_part,
            ])
            return comb_loss, comb_m, std_loss, std_m, hard_loss, hard_m, mon_tensors
        if eval_model is model:
            model.train()
        n_s = min(8, len(vx), len(std_pred))
        mon_tensors = _pack_monitor([
            (vx[:n_s, :2], vtrue[:n_s], std_pred[:n_s], vclean[:n_s], vz[:n_s]),
            show_part,
        ])
        return std_loss, std_m, std_loss, std_m, None, None, mon_tensors

    if args.resume:
        best_ckpt_exists = os.path.exists(os.path.join(args.save_dir, "best_swin3d.pt"))
        if not best_ckpt_exists:
            best = float("inf")
        else:
            init_vloss, *_ = validate()
            if args.reset_best or switched_to_ground:
                best = init_vloss
            else:
                best = min(best, init_vloss)

    if use_v6_data:
        for bname in ("ground_clean", "ground_hard_large_detrend"):
            c0 = v6_buckets[bname][0]
            z0 = compute_metrics(torch.zeros_like(c0["truth"]), c0["truth"], c0["clean"], c0["z_obs"], c0["op"], c0["dz"], unit_id=c0["unit_id"])
            print(f"Zero predictor ({bname}): " + " ".join(f"{k} {v:.3f}" for k, v in z0.items() if not np.isnan(v)))
    else:
        zero = compute_metrics(torch.zeros_like(vtrue), vtrue, vclean, vz, op, CELL)
        print("Zero predictor (std): " + " ".join(f"{k} {v:.3f}" for k, v in zero.items()))
        if hard_val is not None:
            vhx, vhtrue, vhclean, vhz = hard_val
            zero_h = compute_metrics(torch.zeros_like(vhtrue), vhtrue, vhclean, vhz, op, CELL)
            print("Zero predictor (hard): " + " ".join(f"{k} {v:.3f}" for k, v in zero_h.items()))

    for epoch in range(start_epoch, end_epoch + 1):
        want_bb_freeze = (
            freeze_bb_epochs > 0
            and epoch < start_epoch + freeze_bb_epochs
            and ((migrating and is_v12 and bool(warmstart_exact_keys)) or hasattr(model, "pre_denoiser"))
            and fgn_k == 1
        )
        if want_bb_freeze and not bb_frozen_now:
            if migrating and is_v12 and warmstart_exact_keys:
                has_unfrozen = any(
                    (pname in trainable_names and pname not in warmstart_exact_keys)
                    for pname, _ in model.named_parameters()
                )
                if has_unfrozen:
                    n_frz = n_trn = 0
                    for pname, p in model.named_parameters():
                        if pname in trainable_names:
                            trn = pname not in warmstart_exact_keys
                            p.requires_grad_(trn)
                            if trn:
                                n_trn += p.numel()
                            else:
                                n_frz += p.numel()
                    print(
                        f"Epoch {epoch}: frozen transferred {ck_variant or 'parent'} backbone ({n_frz/1e6:.2f}M) — "
                        f"warming up new/adapted {variant} modules ({n_trn/1e6:.2f}M) for {freeze_bb_epochs} ep",
                        flush=True,
                    )
                    bb_frozen_now = True
                else:
                    print(
                        f"Epoch {epoch}: skipping --freeze-backbone-epochs (100% of {variant} parameters transferred exactly)",
                        flush=True,
                    )
            else:
                for pname, p in model.named_parameters():
                    if pname in trainable_names:
                        p.requires_grad_(pname.startswith("pre_denoiser."))
                print(f"Epoch {epoch}: backbone frozen for pre_denoiser warmup ({freeze_bb_epochs} ep)", flush=True)
                bb_frozen_now = True
        elif not want_bb_freeze and bb_frozen_now:
            for pname, p in model.named_parameters():
                if pname in trainable_names:
                    p.requires_grad_(True)
            bb_frozen_now = False
            print(f"Epoch {epoch}: unfroze full backbone after warmup", flush=True)
        sim_kw = {}
        if use_v6_data:
            c_cfg = compute_v6_curriculum(
                epoch, args.curriculum_epochs, hard_prob, fault_prob, do_prob, large_prob, ground_prob,
                max_airborne_cap=max_airborne_cap,
            )
            train_ds.set_curriculum(
                hard_prob=c_cfg["hard_prob"], fault_prob=c_cfg["fault_prob"],
                large_prob=c_cfg["large_prob"], ground_prob=c_cfg["ground_prob"],
                max_airborne=c_cfg["max_airborne"],
            )
            cur_do = c_cfg["do_prob"]
            sim_kw = {
                "subvox_cap_prob": c_cfg["subvox_cap_prob"],
                "exterior_mass_prob": c_cfg["exterior_mass_prob"],
                "pregrid_blur_prob": c_cfg["pregrid_blur_prob"],
                "line_drift_prob": line_drift_prob,
                "flight_line_dropout": flight_line_dropout,
                "bouguer_err_prob": bouguer_err_prob,
            }
        elif is_v5 and args.curriculum_epochs > 0:
            tau = min(1.0, max(0.0, (epoch - 1) / max(1, args.curriculum_epochs - 1)))
            cur_hard = min(hard_prob, 0.15 + tau * max(0.0, hard_prob - 0.15)) if hard_prob > 0 else 0.0
            cur_fault = min(fault_prob, 0.05 + tau * max(0.0, fault_prob - 0.05)) if fault_prob > 0 else 0.0
            cur_do = min(do_prob, 0.05 + tau * max(0.0, do_prob - 0.05)) if do_prob > 0 else 0.0
            cur_clr_max = 2.0 + tau * (CLEARANCE_MULTI[1] - 2.0)
            train_ds.set_curriculum(hard_prob=cur_hard, fault_prob=cur_fault, clearance_max=cur_clr_max)
        else:
            cur_do = do_prob
        t0, acc, n = time.time(), {}, 0
        opt.zero_grad(set_to_none=True)
        total_batches = len(loader)
        need_ext_clean_twin = bool(
            lambda_clean_cons > 0.0
            and use_v6_data
            and not (clean_pair_frac > 0.0 and int(args.batch_size) >= 2 and fgn_k == 1)
        )
        for step_idx, batch in enumerate(loader, start=1):
            uid = None
            ftg_clean = None
            z_obs_ftg = None
            if use_v6_data and is_v13 and ftg_op_bank is not None:
                from v13.data import prepare_v13_batch
                x, rho, uid, clean, z_obs, ftg_clean, z_obs_ftg = prepare_v13_batch(
                    batch, op_bank, ftg_op_bank, subvox_cap_bank, asp_list, dev, batch_op, batch_ftg_op,
                    cur_do, sim_kwargs=sim_kw, v10_physics=is_v9_2, clean_pair_frac=clean_pair_frac,
                    step_idx=step_idx, max_nuisance_rel_rms=max_nuisance_rms,
                    ftg_mode_probs=ftg_mode_probs,
                    want_clean_twin=need_ext_clean_twin,
                )
            elif use_v6_data:
                x, rho, uid, clean, z_obs = prepare_v6_batch(
                    batch, op_bank, subvox_cap_bank, asp_list, dev, batch_op, cur_do,
                    sim_kwargs=sim_kw, use_v7_input=is_v7, in_channels=val_ch,
                    v10_physics=is_v9_2, clean_pair_frac=clean_pair_frac,
                    step_idx=step_idx, max_nuisance_rel_rms=max_nuisance_rms,
                    want_clean_twin=need_ext_clean_twin,
                )
            elif is_v5:
                rho, t, c, nf, _, asp_idx = batch
                rho, t, c, nf = rho.to(dev), t.to(dev), c.to(dev), nf.to(dev)
                asp_idx = asp_idx.to(dev)
                b = rho.shape[0]
                obs = torch.empty((b, 1, NX, NY), device=dev, dtype=rho.dtype)
                clean = torch.empty((b, 1, NX, NY), device=dev, dtype=rho.dtype)
                z_obs = torch.empty((b, NX, NY), device=dev, dtype=rho.dtype)
                vm = torch.ones((b, 1, NX, NY), device=dev, dtype=rho.dtype)
                for ai, op_i in enumerate(op_bank):
                    m_a = asp_idx == ai
                    if m_a.any():
                        o_a, c_a, z_a, v_a = simulate_batch(
                            op_i, rho[m_a], t[m_a], c[m_a], nf[m_a],
                            dropout_prob=cur_do, return_mask=True,
                        )
                        obs[m_a], clean[m_a], z_obs[m_a], vm[m_a] = o_a, c_a, z_a, v_a
                rho, t, obs, clean, z_obs, vm = augment_d4(rho, t, obs, clean, z_obs, valid_mask=vm)
                asp_vals = torch.tensor([asp_list[int(i)] for i in asp_idx.tolist()], device=dev, dtype=rho.dtype)
                depth_totals = (NZ * CELL) * asp_vals.view(b, 1, 1)
                x = build_v5_input(obs, t, depth_totals, valid_mask=vm, aspect=asp_vals, clearance=c)
                batch_op.aspect_indices = asp_idx
            else:
                rho, t, c, nf, _ = batch
                rho, t, c, nf = rho.to(dev), t.to(dev), c.to(dev), nf.to(dev)
                obs, clean, z_obs = simulate_batch(op, rho, t, c, nf)
                rho, t, obs, clean, z_obs = augment_d4(rho, t, obs, clean, z_obs)
                if val_ch >= 6:
                    x = build_v7_input(
                        obs, t, depth_total, valid_mask=torch.ones_like(obs), aspect=1.0,
                        clearance=c, clearance_clamp=clr_clamp_val, detrend_modes="raw",
                    )
                elif val_ch == 5:
                    x = build_v6_input(
                        obs, t, depth_total, valid_mask=torch.ones_like(obs), aspect=1.0,
                        clearance=c,
                    )
                else:
                    x = torch.cat([obs, terrain_channel(t, depth_total)], dim=1)

            max_uid_step = getattr(batch_op, "last_max_unit_id", None) if use_v6_data else None
            prior_step = getattr(batch_op, "last_prior_vec", None) if is_v14 else None
            if is_v11 and fgn_k >= 2:
                if is_v14:
                    preds_k, aux_k = model.forward_ensemble(x, k=fgn_k, return_aux=True, prior=prior_step)
                else:
                    preds_k, aux_k = model.forward_ensemble(x, k=fgn_k, return_aux=True)
                if args.v3_loss and aux_k is not None:
                    aux_k["use_v3_loss"] = True
                loss, m = crit.forward_fgn_ensemble(
                    preds_k, rho, d_clean=clean, z_obs=z_obs, aux_k=aux_k, unit_id=uid,
                    lambda_crps=eff_lambda_crps, pointwise_scale=float(args.crps_sup_scale),
                    member_target_scale=float(args.member_target_scale),
                    max_unit_id=max_uid_step, stats_as_tensors=True,
                    ftg_clean=ftg_clean, z_obs_ftg=z_obs_ftg,
                )
            else:
                if is_v14:
                    pred, aux = model(x, return_aux=True, prior=prior_step)
                else:
                    pred, aux = forward_with_aux(model, x)
                if args.v3_loss:
                    if aux is None:
                        aux = {}
                    aux["use_v3_loss"] = True
                loss, m = _call_crit(
                    crit, pred, rho, clean, z_obs, aux=aux, unit_id=uid,
                    max_unit_id=max_uid_step, stats_as_tensors=True,
                    ftg_clean=ftg_clean, z_obs_ftg=z_obs_ftg,
                )
            if is_v14 and lambda_prior_bounds > 0.0 and prior_step is not None:
                from v14.priors import compute_prior_bounds_loss
                if is_v11 and fgn_k >= 2:
                    p_bnd_in = preds_k.permute(1, 0, 2, 3, 4, 5).reshape(-1, *preds_k.shape[2:])
                    pv_bnd = prior_step.repeat_interleave(fgn_k, dim=0)
                    sm_bnd = None if aux_k is None else aux_k.get("mask")
                else:
                    p_bnd_in = pred
                    pv_bnd = prior_step
                    sm_bnd = None if aux is None else aux.get("mask")
                l_pb = compute_prior_bounds_loss(p_bnd_in, pv_bnd, sub_mask=sm_bnd)
                w_pb = lambda_prior_bounds * l_pb
                loss = loss + w_pb
                m["loss_prior_bounds"] = l_pb.detach()
                m["wloss_prior_bounds"] = w_pb.detach()
                m["loss_total"] = loss.detach()
            if lambda_clean_cons > 0.0 and use_v6_data:
                n_pairs_step = int(getattr(batch_op, "last_clean_pair_count", 0))
                x_clean_twin = getattr(batch_op, "last_clean_twin_x", None)
                l_cc = torch.zeros((), device=dev, dtype=loss.dtype)
                if not (is_v11 and fgn_k >= 2) and n_pairs_step > 0 and pred.shape[0] >= 2 * n_pairs_step:
                    n_p = n_pairs_step
                    n_u_p = int(pred.shape[0]) - n_p
                    a_mask = None if aux is None or aux.get("mask") is None else aux["mask"]
                    a_log = None if aux is None or aux.get("logits") is None else aux["logits"]
                    a_t2 = None if aux is None or aux.get("enc_t2") is None else aux["enc_t2"]
                    l_cc, _ = crit.compute_clean_twin_consistency(
                        pred[:n_p], pred[n_u_p:], rho[:n_p],
                        sub_mask=(None if a_mask is None else a_mask[:n_p]),
                        logits_student=(None if a_log is None else a_log[:n_p]),
                        logits_teacher=(None if a_log is None else a_log[n_u_p:]),
                        t2_student=(None if a_t2 is None else a_t2[:n_p]),
                        t2_teacher=(None if a_t2 is None else a_t2[n_u_p:]),
                    )
                elif x_clean_twin is not None:
                    was_tr = bool(eval_model.training)
                    if eval_model is model and was_tr:
                        eval_model.eval()
                    with torch.no_grad():
                        if is_v14:
                            pred_c, aux_c = eval_model(x_clean_twin, return_aux=True, prior=prior_step)
                        else:
                            pred_c, aux_c = forward_with_aux(eval_model, x_clean_twin)
                    if eval_model is model and was_tr:
                        eval_model.train()
                    c_t2 = None if aux_c is None else aux_c.get("enc_t2")
                    if is_v11 and fgn_k >= 2:
                        b_ens = int(preds_k.shape[1])
                        pred_s = preds_k.mean(dim=0)
                        s_mask = None if aux_k is None or aux_k.get("mask") is None else aux_k["mask"][::fgn_k]
                        s_t2 = None if aux_k is None or aux_k.get("enc_t2") is None else aux_k["enc_t2"][::fgn_k]
                        s_probs = (
                            None if aux_k is None or aux_k.get("probs") is None
                            else aux_k["probs"].reshape(b_ens, fgn_k, *aux_k["probs"].shape[1:]).mean(dim=1)
                        )
                        c_probs = None if aux_c is None else aux_c.get("probs")
                        l_cc, _ = crit.compute_clean_twin_consistency(
                            pred_s, pred_c, rho, sub_mask=s_mask,
                            probs_student=s_probs, probs_teacher=c_probs,
                            t2_student=s_t2, t2_teacher=c_t2,
                        )
                    else:
                        s_mask = None if aux is None else aux.get("mask")
                        s_log = None if aux is None else aux.get("logits")
                        c_log = None if aux_c is None else aux_c.get("logits")
                        s_t2 = None if aux is None else aux.get("enc_t2")
                        l_cc, _ = crit.compute_clean_twin_consistency(
                            pred, pred_c, rho, sub_mask=s_mask,
                            logits_student=s_log, logits_teacher=c_log,
                            t2_student=s_t2, t2_teacher=c_t2,
                        )
                    pred_c = aux_c = None
                w_cc = lambda_clean_cons * l_cc
                loss = loss + w_cc
                m["loss_clean_cons"] = l_cc.detach()
                m["wloss_clean_cons"] = w_cc.detach()
                m["loss_total"] = loss.detach()
                x_clean_twin = None
                batch_op.last_clean_twin_x = None
            (loss / float(grad_accum)).backward()
            loss = None
            pred = aux = preds_k = aux_k = None
            x = rho = clean = z_obs = uid = prior_step = None
            batch_op.last_prior_vec = None
            if (step_idx % grad_accum == 0) or (step_idx == total_batches):
                torch.nn.utils.clip_grad_norm_(opt_params, grad_clip)
                opt.step()
                opt.zero_grad(set_to_none=True)
                ema.update(model)
                sched.step()
            for k, v in m.items():
                acc[k] = (acc[k] + v) if k in acc else v
            n += 1
            # Periodically flush fragmented MPS Metal cache buckets (e.g. variable u_max per batch)
            if str(dev).startswith("mps") and step_idx % 50 == 0:
                _mps_empty_cache()

        # Single end-of-epoch GPU->CPU stats transfer (replaces ~13,600 per-step .item() MPS sync stalls)
        if acc:
            t_keys = [k for k, v in acc.items() if isinstance(v, torch.Tensor)]
            if t_keys:
                t_vals = torch.stack([acc[k].detach().float() for k in t_keys]).cpu().tolist()
                for k, fv in zip(t_keys, t_vals):
                    acc[k] = float(fv)

        if use_v6_data:
            vloss, vm, b_losses, b_metrics, mon_t = validate()
            vp_loss = float(vm.get("val_prior_loss", float("nan")))
            vp_iou = float(vm.get("val_prior_iou", float("nan")))
            vp_dz = float(vm.get("val_prior_dz", float("nan")))
            sel_score = compute_selection_score(vm, b_metrics)
            tr = " ".join(f"{k[5:]} {v / n:.3f}" for k, v in acc.items() if k.startswith("loss_"))
            gc_m = b_metrics["ground_clean"]
            hl_m = b_metrics["ground_hard_large_detrend"]
            b3_key = "ground_relief_voids" if "ground_relief_voids" in b_metrics else "airborne_relief_drape"
            b3_lbl = "GRV" if b3_key == "ground_relief_voids" else "Air"
            air_m = b_metrics[b3_key]
            ma_m = b_metrics["multi_aspect"]
            msg = (
                f"Epoch {epoch:02d}/{end_epoch} [{time.time() - t0:.0f}s] train {tr} | "
                f"val {vloss:.3f} sel {sel_score:.4f} (GC {b_losses['ground_clean']:.3f} IoU {gc_m['iou']:.2f} | "
                f"HL {b_losses['ground_hard_large_detrend']:.3f} IoU {hl_m['iou']:.2f} dz {hl_m['centroid_dz']:.0f}m | "
                f"{b3_lbl} IoU {air_m['iou']:.2f} | MA IoU {ma_m['iou']:.2f} | "
                f"sedR {vm.get('sediment_recall', float('nan')):.2f} mafR {vm.get('mafic_recall', float('nan')):.2f} | "
                f"sp {vm.get('unc_spearman', float('nan')):.2f} aurc {vm.get('aurc', float('nan')):.3f} "
                f"bd {vm.get('bd_sig_err_ratio', float('nan')):.2f})"
                + (
                    f" | sdz {vm.get('signed_centroid_dz', float('nan')):+.0f}m"
                    f" ({vm.get('pos_centroid_dz', float('nan')):+.0f}/{vm.get('neg_centroid_dz', float('nan')):+.0f})"
                    f" keel {vm.get('keel_mass_ratio', float('nan')):.2f}"
                    f" gap {vm.get('gap_leak', float('nan')):.2f}"
                    f" fp7 {vm.get('far_fp_frac', float('nan')):.3f}"
                    if is_v9_2 else ""
                )
                + (
                    f" | crps {vm.get('val_crps', float('nan')):.3f}"
                    f" sprd {vm.get('ens_spread', float('nan')):.3f}"
                    f" mHalo {vm.get('member_halo_opp', float('nan')):.4f}"
                    if (is_v11 and fgn_val_k >= 2) else ""
                )
                + (
                    f" | prior val {vp_loss:.3f} IoU {vp_iou:.3f} ({vp_iou - vm.get('iou', 0.0):+.3f}) dz {vp_dz:.0f}m"
                    if is_v14 else ""
                )
            )
            print(msg, flush=True)
            ck = {
                "epoch": epoch, "model_state_dict": eval_model.state_dict(),
                "raw_model_state_dict": model.state_dict(), "val_loss": vloss, "selection_score": sel_score,
                "metrics": vm, "bucket_losses": b_losses, "bucket_metrics": b_metrics,
                "hard_prob": hard_prob, "large_prob": large_prob, "ground_prob": ground_prob,
                "ground_config": ground_config,
                "sched_state_dict": sched.state_dict(),
                "optimizer_state_dict": opt.state_dict(),
                "grid": {"nx": NX, "ny": NY, "nz": NZ, "cell": CELL}, "arch": arch,
            }
            if ema.ema is not None:
                ck["ema_state_dict"] = ema.ema.state_dict()
            torch.save(ck, os.path.join(args.save_dir, "last_swin3d.pt"))
            is_best = vloss < best
            if is_best:
                best = vloss
                torch.save(ck, os.path.join(args.save_dir, "best_swin3d.pt"))
            rec_mon = {
                "epoch": epoch, "train_loss": acc["loss_total"] / n, "val_loss": vloss,
                "selection_score": sel_score, **vm,
                "val_std_loss": b_losses["ground_clean"],
                "val_hard_loss": b_losses["ground_hard_large_detrend"],
                "hard_iou": hl_m["iou"],
                "hard_dz": hl_m["centroid_dz"],
                "val_gc_loss": b_losses["ground_clean"], "val_gc_iou": gc_m["iou"],
                "val_hl_loss": b_losses["ground_hard_large_detrend"], "val_hl_iou": hl_m["iou"],
                "val_air_loss": b_losses[b3_key], "val_air_iou": air_m["iou"],
                "val_ma_loss": b_losses["multi_aspect"], "val_ma_iou": ma_m["iou"],
                "b3_label": b3_lbl,
                "ground_only": bool(ground_only),
            }
            if acc.get("loss_coherence", 0.0) > 0.0:
                rec_mon["train_coherence"] = acc["loss_coherence"] / n
            _record_loss_components(rec_mon, acc, "train_", denom=n)
            monitor.update(rec_mon, *mon_t, sample_labels=mon_labels, is_best=is_best, detrend_modes=mon_detrend_modes)
        else:
            vloss, vm, std_loss, std_m, hard_loss, hard_m, mon_t = validate()
            tr = " ".join(f"{k[5:]} {v / n:.3f}" for k, v in acc.items() if k.startswith("loss_"))
            msg = (f"Epoch {epoch:02d}/{end_epoch} [{time.time() - t0:.0f}s] train {tr} | "
                   f"val loss {std_loss:.3f} L1 {std_m['l1_rel']:.3f} bodyL1 {std_m['body_l1_rel']:.3f} "
                   f"data {std_m['data_rel_misfit']:.3f} IoU {std_m['iou']:.2f} dz {std_m['centroid_dz']:.0f} m "
                   f"amp {std_m['amp_ratio']:.2f} halo {std_m['halo_opp']:.3f}")
            if hard_m is not None:
                msg += (f" | hard loss {hard_loss:.3f} data {hard_m['data_rel_misfit']:.3f} "
                        f"IoU {hard_m['iou']:.2f} dz {hard_m['centroid_dz']:.0f} m amp {hard_m['amp_ratio']:.2f}")
            print(msg, flush=True)
            ck = {"epoch": epoch, "model_state_dict": eval_model.state_dict(),
                  "raw_model_state_dict": model.state_dict(), "val_loss": vloss, "metrics": std_m,
                  "hard_prob": hard_prob,
                  "sched_state_dict": sched.state_dict(),
                  "optimizer_state_dict": opt.state_dict(),
                  "grid": {"nx": NX, "ny": NY, "nz": NZ, "cell": CELL}, "arch": arch}
            if hard_m is not None:
                ck["val_std_loss"] = std_loss
                ck["val_hard_loss"] = hard_loss
                ck["hard_metrics"] = hard_m
            if ema.ema is not None:
                ck["ema_state_dict"] = ema.ema.state_dict()
            torch.save(ck, os.path.join(args.save_dir, "last_swin3d.pt"))
            is_best = False
            if vloss < best:
                best = vloss
                is_best = True
                torch.save(ck, os.path.join(args.save_dir, "best_swin3d.pt"))
            rec_mon = {"epoch": epoch, "train_loss": acc["loss_total"] / n, "val_loss": vloss, **vm}
            if acc.get("loss_coherence", 0.0) > 0.0:
                rec_mon["train_coherence"] = acc["loss_coherence"] / n
            _record_loss_components(rec_mon, acc, "train_", denom=n)
            if hard_m is not None:
                rec_mon["val_std_loss"] = std_loss
                rec_mon["val_hard_loss"] = hard_loss
                rec_mon["hard_iou"] = hard_m["iou"]
                rec_mon["hard_dz"] = hard_m["centroid_dz"]
            monitor.update(rec_mon, *mon_t, sample_labels=mon_labels, is_best=is_best, detrend_modes=mon_detrend_modes)
        gc.collect()
        _mps_empty_cache()
    print(f"Done. Best val loss {best:.4f}. Checkpoint: {os.path.join(args.save_dir, 'best_swin3d.pt')}")


if __name__ == "__main__":
    main()
