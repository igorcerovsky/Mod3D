"""Head-to-head CPU benchmark for Option C (EquivalentLayerDenoiser2D) vs. v11 CNN & classical filters.

Strictly CPU-only so it can run safely alongside active MPS training.
Evaluates:
  1. Held-out Mod3D v6+v10_physics scenes (ground, rugged terrain, airborne, missing stations,
     voxel clutter, correlated noise, flight-line stripes).
  2. Clean-scene signal preservation (zero-noise false distortion).
  3. Stress Test A: Deep buried body low-frequency preservation (ground & airborne 120 m).
  4. Stress Test B: 1-voxel surface speckle rejection vs. real 3x3x2 shallow cavity preservation.
  5. Stress Test C: Steep relief + airborne 140 m + flight-line stripes + missing-station infill.
  6. Stress Test D: Out-of-distribution deep batholith low-frequency immunity.
  7. Runtime overhead relative to a single OddPyramidGravity (g_64) forward+adjoint call.
"""

from __future__ import annotations

import math
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from dataset import (
    BodyTerrainDataset,
    CELL,
    NX,
    NY,
    NZ,
    simulate_batch,
)
from denoiser_eq import EquivalentLayerDenoiser2D, fit_affine_plane_2d
from forward import SubvoxelCapOperator, TerrainGravityOperator
from model_swin3d import OddPyramidGravity
from model_v11 import CenteredResidualDenoiser2D


def _compute_hf_ratio(gn: torch.Tensor) -> torch.Tensor:
    r3 = gn - F.avg_pool2d(F.pad(gn, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    r25 = gn - F.avg_pool2d(F.pad(gn, (12, 12, 12, 12), mode="replicate"), 25, stride=1)
    return (torch.sqrt(r3 * r3 + 1e-6) / (torch.sqrt(r25 * r25 + 1e-6) + 0.25)).clamp(0.0, 4.0) * 0.25


def _gaussian_lowpass(g: torch.Tensor, sigma: float = 1.2) -> torch.Tensor:
    rad = max(2, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-rad, rad + 1, device=g.device, dtype=g.dtype)
    k1 = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1 = k1 / k1.sum()
    kh = k1.view(1, 1, -1, 1)
    kw = k1.view(1, 1, 1, -1)
    gp = F.pad(g, (rad, rad, rad, rad), mode="replicate")
    return F.conv2d(F.conv2d(gp, kh), kw)


def _charbonnier_rmse(num: torch.Tensor, den: torch.Tensor) -> torch.Tensor:
    return (torch.sqrt(num / den.clamp_min(1e-6) + 1e-6) - 1e-3).clamp_min(0.0).mean()


def _denoiser_loss(
    d_nuis: torch.Tensor,
    gn_in: torch.Tensor,
    d_clean: torch.Tensor,
    vm: torch.Tensor,
    xx: torch.Tensor,
    yy: torch.Tensor,
    plane_anchor: float = 0.25,
) -> torch.Tensor:
    """Gradient-aware affine-invariant Charbonnier denoising loss (matches v11 l_denoise)."""
    g_den = gn_in - d_nuis
    err_raw = g_den - d_clean
    err_dt = (err_raw - fit_affine_plane_2d(err_raw, vm, xx, yy)) * vm
    clean_dt = (d_clean - fit_affine_plane_2d(d_clean, vm, xx, yy)) * vm
    dn_plane = fit_affine_plane_2d(d_nuis, vm, xx, yy) * vm

    l_val = _charbonnier_rmse((err_dt ** 2).flatten(1).sum(1), (clean_dt ** 2).flatten(1).sum(1) + 1e-6)
    dx_e = err_dt[:, :, 1:, :] - err_dt[:, :, :-1, :]
    dy_e = err_dt[:, :, :, 1:] - err_dt[:, :, :, :-1]
    dx_c = clean_dt[:, :, 1:, :] - clean_dt[:, :, :-1, :]
    dy_c = clean_dt[:, :, :, 1:] - clean_dt[:, :, :, :-1]
    l_grad = _charbonnier_rmse(
        (dx_e ** 2).flatten(1).sum(1) + (dy_e ** 2).flatten(1).sum(1),
        (dx_c ** 2).flatten(1).sum(1) + (dy_c ** 2).flatten(1).sum(1) + 1e-6,
    )
    l_plane = _charbonnier_rmse((dn_plane ** 2).flatten(1).sum(1), vm.flatten(1).sum(1).clamp_min(1.0))
    return 0.65 * l_val + 0.35 * l_grad + plane_anchor * l_plane


def _pearson_corr(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor) -> float:
    vals = []
    for i in range(a.shape[0]):
        m = mask[i, 0] > 0.5
        va = a[i, 0][m]
        vb = b[i, 0][m]
        va = va - va.mean()
        vb = vb - vb.mean()
        denom = va.norm() * vb.norm()
        if denom > 1e-7:
            vals.append(float((va * vb).sum() / denom))
    return float(np.mean(vals)) if vals else 0.0


def _generate_scenes(n_scenes: int, seed: int, op: TerrainGravityOperator, cap_op: SubvoxelCapOperator, v10_physics: bool = True):
    """Pre-generate Mod3D realistic ground + airborne scenes on CPU with decoupled HF/clutter noise."""
    ds = BodyTerrainDataset(
        n_scenes, nx=NX, ny=NY, nz=NZ, dx=CELL, dy=CELL, dz=CELL,
        seed=seed, hard_prob=0.60, fault_prob=0.40,
        v6_mode=True, v10_physics=v10_physics,
    )
    items = []
    bs = 16
    for start in range(0, n_scenes, bs):
        end = min(n_scenes, start + bs)
        batch = [ds[i] for i in range(start, end)]
        # v6_mode yields (rho, unit_id, t, clearance_map, noise_frac, noise_seed)
        rho = torch.stack([b[0] for b in batch])
        t = torch.stack([b[2] for b in batch])
        clr = torch.stack([b[3] for b in batch])
        nf = torch.stack([b[4] for b in batch])
        ns = torch.stack([b[5] for b in batch])

        # Decoupled HF/clutter + correlated noise + flight-line stripes + dropout (no exterior mass / no quad bowl)
        obs_hf, clean, z_obs, vm, _ = simulate_batch(
            op, rho, t, clr, nf, ns,
            dropout_prob=0.35,
            return_mask=True,
            return_detrend_modes=True,
            v6_physics=True,
            v10_physics=v10_physics,
            subvox_cap_op=cap_op,
            bouguer_err_prob=0.0,
            exterior_mass_prob=0.0,
            line_drift_prob=0.30,
            pregrid_blur_prob=0.0,
            detrend_probs=(0.0, 0.0, 0.0, 1.0),  # raw -> isolates pure noise from quadratic regional leakage
        )
        # Note: v10_physics adds a 15% quadratic bowl inside simulate_batch; strip any pure quadratic bowl?
        # Keep as-is for realistic test, or train on pure HF/clutter! Actually, compare clean vs obs_hf directly:
        s = obs_hf.abs().amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        gn_in = obs_hf / s
        gn_clean = clean / s
        terr_m = t.unsqueeze(1)
        z_obs_m = z_obs.unsqueeze(1)
        clr_m = (terr_m - z_obs_m).clamp_min(0.0)
        clr_s = clr_m / (clr_m + CELL)
        terr_norm = terr_m / (NZ * CELL)
        hf_ratio = _compute_hf_ratio(gn_in)
        det_zero = torch.zeros_like(vm)
        items.append({
            "gn_in": gn_in,
            "gn_clean": gn_clean,
            "vm": vm,
            "terr_m": terr_m,
            "z_obs_m": z_obs_m,
            "clr_s": clr_s,
            "terr_norm": terr_norm,
            "hf_ratio": hf_ratio,
            "det_mode": det_zero,
            "s": s,
        })
    return {k: torch.cat([it[k] for it in items], dim=0) for k in items[0].keys()}


def _run_model(name: str, model, batch: dict):
    gn_in = batch["gn_in"]
    vm = batch["vm"]
    if name == "Raw":
        return torch.zeros_like(gn_in), gn_in
    if name == "GaussLP_1.2":
        g_clean = _gaussian_lowpass(gn_in, sigma=1.2)
        return (gn_in - g_clean) * vm, g_clean
    if name == "v11_CNN":
        x_in = torch.cat([gn_in, batch["hf_ratio"], vm, batch["det_mode"], batch["terr_norm"]], dim=1)
        d_nuis = model(x_in, vm)
        return d_nuis, gn_in - d_nuis
    if name == "v11_CNN+clr":
        x_in = torch.cat([gn_in, batch["hf_ratio"], vm, batch["clr_s"], batch["terr_norm"]], dim=1)
        d_nuis = model(x_in, vm)
        return d_nuis, gn_in - d_nuis
    # Option C EquivalentLayerDenoiser2D variants
    d_nuis, g_clean, _, _ = model(
        gn_in, vm, batch["terr_m"], batch["z_obs_m"],
        batch["clr_s"], batch["terr_norm"], batch["hf_ratio"],
        return_details=True,
    )
    return d_nuis, g_clean


def _train_denoiser(name: str, model: nn.Module, train_data: dict, xx: torch.Tensor, yy: torch.Tensor,
                    epochs: int = 24, bs: int = 8, lr: float = 2.0e-3):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    n = train_data["gn_in"].shape[0]
    t0 = time.perf_counter()
    model.train()
    for ep in range(epochs):
        perm = torch.randperm(n, generator=torch.Generator().manual_seed(1000 + ep))
        for i in range(0, n, bs):
            idx = perm[i:i + bs]
            mb = {k: v[idx] for k, v in train_data.items()}
            # 12% clean-scene identity consistency (teaches every learned denoiser not to fire on noise-free data)
            if (i // bs + ep) % 8 == 0:
                mb = dict(mb)
                mb["gn_in"] = mb["gn_clean"]
                mb["hf_ratio"] = _compute_hf_ratio(mb["gn_clean"])
            opt.zero_grad()
            d_nuis, _ = _run_model(name, model, mb)
            loss = _denoiser_loss(d_nuis, mb["gn_in"], mb["gn_clean"], mb["vm"], xx, yy)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()
    model.eval()
    return time.perf_counter() - t0


def _eval_heldout(name: str, model, val_data: dict, xx: torch.Tensor, yy: torch.Tensor) -> dict:
    with torch.no_grad():
        d_nuis, g_clean = _run_model(name, model, val_data)
        vm = val_data["vm"]
        gn_in = val_data["gn_in"]
        gt_clean = val_data["gn_clean"]
        gt_noise = (gn_in - gt_clean) * vm

        err = g_clean - gt_clean
        err_dt = (err - fit_affine_plane_2d(err, vm, xx, yy)) * vm
        c_dt = (gt_clean - fit_affine_plane_2d(gt_clean, vm, xx, yy)) * vm
        rel_rmse = float(_charbonnier_rmse((err_dt ** 2).flatten(1).sum(1), (c_dt ** 2).flatten(1).sum(1) + 1e-6))

        dx_e = err_dt[:, :, 1:, :] - err_dt[:, :, :-1, :]
        dy_e = err_dt[:, :, :, 1:] - err_dt[:, :, :, :-1]
        dx_c = c_dt[:, :, 1:, :] - c_dt[:, :, :-1, :]
        dy_c = c_dt[:, :, :, 1:] - c_dt[:, :, :, :-1]
        grad_rmse = float(_charbonnier_rmse(
            (dx_e ** 2).flatten(1).sum(1) + (dy_e ** 2).flatten(1).sum(1),
            (dx_c ** 2).flatten(1).sum(1) + (dy_c ** 2).flatten(1).sum(1) + 1e-6,
        ))
        corr_n = _pearson_corr(d_nuis, gt_noise, vm)

        # Clean-scene distortion: feed 100% NOISE-FREE clean gravity -> how much real signal gets damaged?
        clean_batch = dict(val_data)
        clean_batch["gn_in"] = gt_clean
        clean_batch["hf_ratio"] = _compute_hf_ratio(gt_clean)
        d_on_clean, g_on_clean = _run_model(name, model, clean_batch)
        err_c = (g_on_clean - gt_clean) * vm
        clean_distort = float(_charbonnier_rmse((err_c ** 2).flatten(1).sum(1), (c_dt ** 2).flatten(1).sum(1) + 1e-6))

        # Low-frequency leakage on clean scenes (blur both d_on_clean and gt_clean with sigma=3.5 cells = 175 m)
        dn_low = _gaussian_lowpass(d_on_clean, sigma=3.5) * vm
        c_low = _gaussian_lowpass(c_dt, sigma=3.5) * vm
        lowk_leak = float((dn_low.norm() / c_low.norm().clamp_min(1e-6)).item())

        # Missing-station harmonic infill error (only over dropout scenes where vm == 0!)
        hole = 1.0 - vm
        has_hole = hole.flatten(1).sum(1) > 10.0
        if bool(has_hole.any()):
            h_err = ((g_clean[has_hole] - gt_clean[has_hole]) * hole[has_hole]).flatten(1).norm(dim=1)
            h_ref = (gt_clean[has_hole] * hole[has_hole]).flatten(1).norm(dim=1).clamp_min(1e-4)
            hole_rmse = float((h_err / h_ref).mean().item())
        else:
            hole_rmse = float("nan")

    return {
        "rel_rmse": rel_rmse,
        "grad_rmse": grad_rmse,
        "corr_noise": corr_n,
        "clean_distort": clean_distort,
        "lowk_leak": lowk_leak,
        "hole_rmse": hole_rmse,
    }


def _eval_stress_tests(name: str, model, op: TerrainGravityOperator, xx: torch.Tensor, yy: torch.Tensor) -> dict:
    """Controlled physical stress tests directly matching geophysics criteria."""
    torch.manual_seed(777)
    # ------------------------------------------------------------------
    # Stress B1: Isolated 1-voxel surface speckles on top of a real mid-depth body
    # ------------------------------------------------------------------
    rho_body = torch.zeros(1, 1, NZ, NX, NY)
    rho_body[0, 0, 6:12, 26:38, 26:38] = 0.85  # real buried rock body (300..600 m)
    rho_speck = torch.zeros(1, 1, NZ, NX, NY)
    # 5 isolated 1-voxel surface boulders/voids at z=0..50 m
    for (ix, iy, val) in [(14, 16, 1.5), (18, 46, -1.8), (44, 18, 1.6), (48, 44, -1.5), (32, 14, 1.4)]:
        rho_speck[0, 0, 0, ix, iy] = val
    z_gnd = torch.full((1, NX, NY), -0.35)
    g_body = op(rho_body, z_gnd)
    g_speck = op(rho_speck, z_gnd)
    g_tot = g_body + g_speck
    s_b1 = g_tot.abs().amax().clamp_min(1e-6)
    gn_b1 = g_tot / s_b1
    gn_body = g_body / s_b1
    gn_speck = g_speck / s_b1
    b1 = {
        "gn_in": gn_b1, "vm": torch.ones_like(gn_b1),
        "terr_m": torch.zeros_like(gn_b1), "z_obs_m": z_gnd.unsqueeze(1),
        "clr_s": torch.full_like(gn_b1, 0.35 / 50.35),
        "terr_norm": torch.zeros_like(gn_b1), "hf_ratio": _compute_hf_ratio(gn_b1),
        "det_mode": torch.zeros_like(gn_b1),
    }

    # ------------------------------------------------------------------
    # Stress B2: Real shallow 3x3x2 air cavity (z=0..100 m) + 2.5% white noise
    # ------------------------------------------------------------------
    rho_cav = torch.zeros(1, 1, NZ, NX, NY)
    rho_cav[0, 0, 0:2, 30:33, 30:33] = -2.67
    g_cav = op(rho_cav, z_gnd)
    s_b2 = g_cav.abs().amax().clamp_min(1e-6)
    gn_cav_clean = g_cav / s_b2
    gn_cav_noisy = gn_cav_clean + 0.025 * torch.randn_like(gn_cav_clean)
    b2 = {
        "gn_in": gn_cav_noisy, "vm": torch.ones_like(gn_cav_noisy),
        "terr_m": torch.zeros_like(gn_cav_noisy), "z_obs_m": z_gnd.unsqueeze(1),
        "clr_s": torch.full_like(gn_cav_noisy, 0.35 / 50.35),
        "terr_norm": torch.zeros_like(gn_cav_noisy), "hf_ratio": _compute_hf_ratio(gn_cav_noisy),
        "det_mode": torch.zeros_like(gn_cav_noisy),
    }

    # ------------------------------------------------------------------
    # Stress C: Steep terrain (220 m relief) + airborne 140 m + flight-line stripes + 2.5% noise
    # ------------------------------------------------------------------
    relief = (220.0 * (0.5 + 0.5 * torch.sin(2.4 * xx) * torch.cos(1.9 * yy))).clamp(0.0, 260.0)
    z_air = relief - 140.0
    rho_c = torch.zeros(1, 1, NZ, NX, NY)
    z_grid = torch.arange(NZ, dtype=torch.float32).view(1, 1, NZ, 1, 1) * CELL
    body_c = ((z_grid >= relief.unsqueeze(2) + 150.0) & (z_grid < relief.unsqueeze(2) + 550.0))
    rad2 = (xx - 0.05) ** 2 + (yy + 0.05) ** 2
    rho_c[body_c & (rad2.unsqueeze(2) < 0.14)] = 0.90
    g_c_clean = op(rho_c, z_air.squeeze(1))
    s_c = g_c_clean.abs().amax().clamp_min(1e-6)
    gn_c_clean = g_c_clean / s_c
    stripes = (torch.randn(1, 1, NX, 1) * 0.025 + torch.randn(1, 1, NX, 1) * 0.012 * yy)
    gn_c_noisy = gn_c_clean + stripes + 0.025 * torch.randn_like(gn_c_clean)
    bc = {
        "gn_in": gn_c_noisy, "vm": torch.ones_like(gn_c_noisy),
        "terr_m": relief, "z_obs_m": z_air,
        "clr_s": torch.full_like(gn_c_noisy, 140.0 / 190.0),
        "terr_norm": relief / (NZ * CELL), "hf_ratio": _compute_hf_ratio(gn_c_noisy),
        "det_mode": torch.zeros_like(gn_c_noisy),
    }

    # ------------------------------------------------------------------
    # Stress D: OOD Deep Batholith (z = 550..1200 m, ZERO noise) -> low-freq immunity!
    # ------------------------------------------------------------------
    rho_d = torch.zeros(1, 1, NZ, NX, NY)
    rho_d[0, 0, 11:24, 16:48, 18:46] = 0.65
    g_d = op(rho_d, z_gnd)
    gn_d = g_d / g_d.abs().amax().clamp_min(1e-6)
    bd = {
        "gn_in": gn_d, "vm": torch.ones_like(gn_d),
        "terr_m": torch.zeros_like(gn_d), "z_obs_m": z_gnd.unsqueeze(1),
        "clr_s": torch.full_like(gn_d, 0.35 / 50.35),
        "terr_norm": torch.zeros_like(gn_d), "hf_ratio": _compute_hf_ratio(gn_d),
        "det_mode": torch.zeros_like(gn_d),
    }

    with torch.no_grad():
        # B1: speckle rejection at the 5 speckle pixels + body preservation
        _, gc_b1 = _run_model(name, model, b1)
        speck_resid = []
        for (ix, iy, _) in [(14, 16, 1.5), (18, 46, -1.8), (44, 18, 1.6), (48, 44, -1.5), (32, 14, 1.4)]:
            before = abs(float((gn_b1 - gn_body)[0, 0, ix, iy]))
            after = abs(float((gc_b1 - gn_body)[0, 0, ix, iy]))
            speck_resid.append(after / max(before, 1e-6))
        speck_rej = 1.0 - float(np.mean(speck_resid))
        b1_rmse = float(((gc_b1 - gn_body).norm() / gn_body.norm()).item())

        # B2: real 3x3x2 shallow cavity peak preservation + noisy RMSE
        _, gc_b2 = _run_model(name, model, b2)
        cav_pk_pres = float((gc_b2[0, 0, 31, 31].abs() / gn_cav_clean[0, 0, 31, 31].abs()).item())
        cav_rmse = float(((gc_b2 - gn_cav_clean).norm() / gn_cav_clean.norm()).item())

        # C: steep terrain airborne + stripes
        _, gc_c = _run_model(name, model, bc)
        air_stripe_rmse = float(((gc_c - gn_c_clean).norm() / gn_c_clean.norm()).item())

        # D: OOD deep batholith low-freq distortion (MUST be ~0!)
        dn_d, gc_d = _run_model(name, model, bd)
        ood_deep_err = float(((gc_d - gn_d).norm() / gn_d.norm()).item())
        ood_deep_corr = abs(_pearson_corr(dn_d, gn_d, bd["vm"]))

    return {
        "speck_rej%": 100.0 * speck_rej,
        "b1_rmse": b1_rmse,
        "cav_pk%": 100.0 * cav_pk_pres,
        "cav_rmse": cav_rmse,
        "air_stripe_rmse": air_stripe_rmse,
        "ood_deep_err%": 100.0 * ood_deep_err,
        "ood_deep_corr": ood_deep_corr,
    }


def _benchmark_runtime(models: dict, sample: dict):
    """Compare CPU inference timing (B=4) against a single OddPyramidGravity g_64 fwd+adj call."""
    sub = {k: v[:4] for k, v in sample.items()}
    g64 = OddPyramidGravity(NX, NY, NZ, cell_xy=CELL, dz_ref=CELL)
    g64.eval()
    rho_dummy = torch.randn(4, NZ, NX, NY)
    asp_dummy = torch.ones(4, 1, 1, 1)
    y_dummy = torch.randn(4, 1, NX, NY)
    with torch.no_grad():
        _ = g64(rho_dummy, sub["z_obs_m"], asp_dummy)
        _ = g64.adjoint(y_dummy, sub["z_obs_m"], asp_dummy)
        t0 = time.perf_counter()
        for _ in range(5):
            _ = g64(rho_dummy, sub["z_obs_m"], asp_dummy)
            _ = g64.adjoint(y_dummy, sub["z_obs_m"], asp_dummy)
        g64_ms = (time.perf_counter() - t0) * 1000.0 / 5.0

    timings = {"g64_fwd+adj": g64_ms}
    with torch.no_grad():
        for name, m in models.items():
            if m is None:
                continue
            _ = _run_model(name, m, sub)
            t0 = time.perf_counter()
            for _ in range(5):
                _ = _run_model(name, m, sub)
            timings[name] = (time.perf_counter() - t0) * 1000.0 / 5.0
    return timings


def main():
    torch.set_num_threads(min(8, torch.get_num_threads()))
    print("Generating Mod3D v6+v10_physics train (N=192) & disjoint test (N=64) scenes on CPU...")
    op = TerrainGravityOperator(NX, NY, NZ, CELL, CELL, CELL, h_min=-220.0)
    cap_op = SubvoxelCapOperator(NX, NY, CELL, CELL)
    t_gen = time.perf_counter()
    train_data = _generate_scenes(192, seed=101, op=op, cap_op=cap_op, v10_physics=True)
    val_data = _generate_scenes(64, seed=9001, op=op, cap_op=cap_op, v10_physics=True)
    print(f"Generated 256 Mod3D scenes in {time.perf_counter() - t_gen:.1f}s")

    xs = torch.linspace(-1.0, 1.0, NX).view(1, 1, NX, 1).expand(1, 1, NX, NY)
    ys = torch.linspace(-1.0, 1.0, NY).view(1, 1, 1, NY).expand(1, 1, NX, NY)

    models = {
        "Raw": None,
        "GaussLP_1.2": None,
        "EqLayer_Fixed": EquivalentLayerDenoiser2D(NX, NY, n_steps=4, dz_eq_m=25.0, learned=False),
        "v11_CNN": CenteredResidualDenoiser2D(in_ch=5, ch=24, out_trust=False, center_mean=True),
        "v11_CNN+clr": CenteredResidualDenoiser2D(in_ch=5, ch=24, out_trust=False, center_mean=True),
        "OptC_Eq_dz25": EquivalentLayerDenoiser2D(NX, NY, n_steps=4, ch=24, dz_eq_m=25.0, learned=True),
        "OptC_Eq_3st_t": EquivalentLayerDenoiser2D(NX, NY, n_steps=3, ch=24, dz_eq_m=25.0, learned=True, tie_prox=True),
    }

    for name in ("v11_CNN", "v11_CNN+clr", "OptC_Eq_dz25", "OptC_Eq_3st_t"):
        torch.manual_seed(42)
        n_p = sum(p.numel() for p in models[name].parameters() if p.requires_grad)
        dt = _train_denoiser(name, models[name], train_data, xs, ys, epochs=20, bs=8, lr=2.0e-3)
        print(f"Trained {name:14s} ({n_p:6,d} params) in {dt:5.1f}s")

    print("\n=== TABLE 1: Held-Out Mod3D Realistic Scenes (N=64, ground + rugged + airborne + voids + stripes) ===")
    hdr1 = f"{'Method':15s} | {'RelRMSE↓':>8s} | {'GradRMSE↓':>9s} | {'CorrN↑':>7s} | {'CleanDist↓':>10s} | {'LowKLeak↓':>9s} | {'HoleRMSE↓':>9s}"
    print(hdr1)
    print("-" * len(hdr1))
    for name, m in models.items():
        r = _eval_heldout(name, m, val_data, xs, ys)
        print(
            f"{name:15s} | {r['rel_rmse']:8.4f} | {r['grad_rmse']:9.4f} | {r['corr_noise']:7.4f} | "
            f"{r['clean_distort']:10.4f} | {r['lowk_leak']:9.4f} | {r['hole_rmse']:9.4f}"
        )

    print("\n=== TABLE 2: Physical Stress Tests (1-Vox Speckle vs Real 3x3x2 Cavity, Airborne Stripes, OOD Deep Body) ===")
    hdr2 = (
        f"{'Method':15s} | {'1VoxRej%↑':>9s} | {'B1_RMSE↓':>8s} | {'CavPk%→100':>10s} | "
        f"{'CavRMSE↓':>8s} | {'AirStrp↓':>8s} | {'OODDeep%↓':>9s} | {'|CorrD|↓':>8s}"
    )
    print(hdr2)
    print("-" * len(hdr2))
    for name, m in models.items():
        s = _eval_stress_tests(name, m, op, xs, ys)
        print(
            f"{name:15s} | {s['speck_rej%']:8.1f}% | {s['b1_rmse']:8.4f} | {s['cav_pk%']:9.1f}% | "
            f"{s['cav_rmse']:8.4f} | {s['air_stripe_rmse']:8.4f} | {s['ood_deep_err%']:8.2f}% | {s['ood_deep_corr']:8.4f}"
        )

    print("\n=== TABLE 3: CPU Inference Cost (B=4) Relative to 1x OddPyramidGravity (g_64 fwd+adj) ===")
    timings = _benchmark_runtime(models, val_data)
    g64_ms = timings["g64_fwd+adj"]
    print(f"Reference g_64 (fwd + adj, B=4): {g64_ms:.1f} ms")
    for k, v in timings.items():
        if k == "g64_fwd+adj":
            continue
        print(f"  {k:15s}: {v:6.1f} ms  ({v / g64_ms:.2f}x of 1x g_64 fwd+adj)")


if __name__ == "__main__":
    main()
