"""V13 modality-masked joint gravity + airborne Pohanka FTG data simulation & batching."""

from __future__ import annotations

import numpy as np
import torch

from dataset import (
    ASPECT_MULTI,
    CELL,
    CLEARANCE_CLAMP_V6,
    augment_d4,
    build_v7_input,
    simulate_batch,
)
from v12.physics import compute_clean_pair_count
from v13.pohanka import (
    TerrainPohankaFTGOperator,
    apply_d4_ftg_tensor,
    simulate_airborne_ftg_noise,
)


class BatchAspectFTGOperator:
    """Dispatches mixed-aspect ``TerrainPohankaFTGOperator`` calls across an aspect bank."""

    def __init__(self, op_bank: list[TerrainPohankaFTGOperator], canonical_op: TerrainPohankaFTGOperator):
        self.op_bank = op_bank
        self.canonical_op = canonical_op
        self.aspect_indices: list[int] | None = None

    def __call__(self, rho: torch.Tensor, z_obs: torch.Tensor, level_stride: int = 1) -> torch.Tensor:
        idx = self.aspect_indices
        if idx is None:
            return self.canonical_op(rho, z_obs, level_stride=level_stride)
        idx_list = list(idx) if isinstance(idx, (list, tuple)) else idx.detach().cpu().tolist()
        if len(idx_list) != rho.shape[0]:
            return self.canonical_op(rho, z_obs, level_stride=level_stride)
        if all(int(v) == int(idx_list[0]) for v in idx_list):
            return self.op_bank[int(idx_list[0])](rho, z_obs, level_stride=level_stride)
        b, _, _, nx, ny = rho.shape
        out = torch.empty((b, 5, nx, ny), device=rho.device, dtype=rho.dtype)
        for ai, op_i in enumerate(self.op_bank):
            pos = [j for j, v in enumerate(idx_list) if int(v) == ai]
            if pos:
                sel = torch.tensor(pos, device=rho.device, dtype=torch.long)
                out[sel] = op_i(rho[sel], z_obs[sel], level_stride=level_stride)
        return out


def build_v13_input(
    x6: torch.Tensor,
    ftg_obs: torch.Tensor,
    valid_ftg: torch.Tensor,
    clearance_ftg: torch.Tensor,
    dxy_canon: float = CELL,
) -> torch.Tensor:
    """Assemble 13-channel v13 input ``(B, 13, nx, ny)`` from 6-ch v12 input + Pohanka FTG channels.

    Channels:
      * 0..5  : ``x6`` (``[gz, terr, valid_gz, log_aspect, clearance_gz, detrend_mode]``)
      * 6..10 : ``[g_zz, g_xz, g_yz, g_uv, g_xy]`` in scale-invariant Eotvos (masked by ``valid_ftg``)
      * 11    : ``valid_mask_ftg`` in [0, 1]
      * 12    : ``clearance_ftg / dxy_canon`` clamped to [0, 8.0] (zeroed when ``valid_ftg == 0``)
    """
    b, _, nx, ny = x6.shape
    vm_f = valid_ftg.to(device=x6.device, dtype=x6.dtype).clamp(0.0, 1.0)
    ftg_m = ftg_obs.to(device=x6.device, dtype=x6.dtype) * vm_f
    if clearance_ftg.ndim == 1:
        clr_f = clearance_ftg.view(b, 1, 1, 1).expand(b, 1, nx, ny)
    elif clearance_ftg.ndim == 3:
        clr_f = clearance_ftg.unsqueeze(1)
    else:
        clr_f = clearance_ftg
    clr_ch = (clr_f.to(device=x6.device, dtype=x6.dtype) / max(float(dxy_canon), 1e-6)).clamp(
        0.0, CLEARANCE_CLAMP_V6,
    )
    has_ftg = (vm_f.mean(dim=(2, 3), keepdim=True) > 1e-4).to(dtype=x6.dtype)
    clr_ch = clr_ch * has_ftg
    return torch.cat([x6, ftg_m, vm_f, clr_ch], dim=1)


def _sample_airborne_ftg_clearance(b: int, nx: int, ny: int, dev, dtype) -> torch.Tensor:
    """Sample realistic airborne FTG clearances [m]: 80% fixed-wing/heli (40-140 m), 20% low-drape (15-40 m)."""
    u_tier = torch.rand((b, 1, 1), device=dev, dtype=dtype)
    low = 15.0 + 25.0 * torch.rand((b, 1, 1), device=dev, dtype=dtype)
    std = 40.0 + 100.0 * torch.rand((b, 1, 1), device=dev, dtype=dtype)
    base = torch.where(u_tier < 0.20, low, std)
    # Constant terrain-drape flight clearance plane per survey
    return base.expand(b, nx, ny).contiguous()


@torch.no_grad()
def prepare_v13_batch(
    batch,
    op_bank,
    ftg_op_bank,
    subvox_cap_bank,
    asp_list,
    dev,
    batch_op,
    batch_ftg_op: BatchAspectFTGOperator,
    dropout_prob: float,
    sim_kwargs: dict | None = None,
    v10_physics: bool = True,
    clean_pair_frac: float = 0.0,
    step_idx: int = 1,
    max_nuisance_rel_rms: float = 0.22,
    ftg_mode_probs: tuple[float, float, float] = (0.30, 0.30, 0.40),
    ftg_noise_e_range: tuple[float, float] = (1.5, 6.0),
    want_clean_twin: bool = False,
):
    """Simulate v13 modality-masked joint gravity + airborne Pohanka FTG batch with exact D4 equivariance.

    ``ftg_mode_probs = (p_gz_only, p_ftg_only, p_joint)`` controls per-scene modality sampling:
      * ``gz_only`` : FTG channels & mask zeroed (exact v12 compatibility)
      * ``ftg_only``: gravity channels & mask zeroed, airborne FTG active
      * ``joint``   : both gravity (ground or airborne) and airborne FTG active at independent heights
    """
    rho, uid, t, clr, nf, _, asp_idx = batch
    b_full = int(rho.shape[0])
    n_pairs, replace_single = (0, False)
    if float(clean_pair_frac) > 0.0:
        n_pairs, replace_single = compute_clean_pair_count(b_full, step_idx, float(clean_pair_frac))
    n_u = b_full - n_pairs
    make_ext_clean = bool(want_clean_twin and n_pairs == 0 and (not replace_single))
    need_clean_obs = (n_pairs > 0) or replace_single or make_ext_clean
    if n_pairs > 0:
        rho, uid, t, clr, nf, asp_idx = (
            rho[:n_u], uid[:n_u], t[:n_u], clr[:n_u], nf[:n_u], asp_idx[:n_u],
        )

    asp_idx_list = [int(i) for i in asp_idx.detach().cpu().tolist()]
    batch_op.last_max_unit_id = min(16, int(uid.detach().cpu().amax().item()))
    rho = rho.to(dev)
    uid = uid.to(dev)
    t = t.to(dev)
    clr = clr.to(dev)
    nf = nf.to(dev)
    b, _, _, nx, ny = rho.shape

    obs = torch.empty((b, 1, nx, ny), device=dev, dtype=rho.dtype)
    clean = torch.empty((b, 1, nx, ny), device=dev, dtype=rho.dtype)
    z_obs = torch.empty((b, nx, ny), device=dev, dtype=rho.dtype)
    vm = torch.ones((b, 1, nx, ny), device=dev, dtype=rho.dtype)
    clean_obs = torch.empty_like(obs) if need_clean_obs else None
    clean_vm = torch.ones_like(vm) if need_clean_obs else None
    dmodes = ["raw"] * b

    # Independent airborne FTG clearance & draped observation height
    clr_ftg = _sample_airborne_ftg_clearance(b, nx, ny, dev, rho.dtype)
    z_obs_ftg = t - clr_ftg
    ftg_clean = torch.empty((b, 5, nx, ny), device=dev, dtype=rho.dtype)

    kw = dict(sim_kwargs or {})
    kw.setdefault("bouguer_err_prob", 0.25)
    for ai, op_i in enumerate(op_bank):
        pos = [j for j, v in enumerate(asp_idx_list) if v == ai]
        if pos:
            sel = torch.tensor(pos, device=dev, dtype=torch.long)
            cap_i = None if subvox_cap_bank is None else subvox_cap_bank[ai]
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
            obs[sel], clean[sel], z_obs[sel], vm[sel] = o_a, c_a, z_a, v_a
            ftg_clean[sel] = ftg_op_bank[ai](rho[sel], z_obs_ftg[sel])

    # Realistic airborne FTG noise (1.5-6.0 E) + optional missing flight-line mask
    ftg_obs = simulate_airborne_ftg_noise(ftg_clean, noise_e_range=ftg_noise_e_range, line_drift_prob=0.35)
    vm_ftg = torch.ones((b, 1, nx, ny), device=dev, dtype=rho.dtype)
    if dropout_prob > 0.0:
        for i in range(b):
            if float(torch.rand(1).item()) < 0.25 * dropout_prob:
                step = int(torch.randint(4, 8, (1,)).item())
                phase = int(torch.randint(0, step, (1,)).item())
                if phase % 2 == 0:
                    vm_ftg[i, 0, phase::step, :] = 0.0
                else:
                    vm_ftg[i, 0, :, phase::step] = 0.0

    # Sample per-scene modality: 0 = gz-only, 1 = FTG-only, 2 = joint gz + FTG
    p0, p1, p2 = (max(0.0, float(x)) for x in ftg_mode_probs)
    psum = max(p0 + p1 + p2, 1e-6)
    c0, c1 = p0 / psum, (p0 + p1) / psum
    u_mod = torch.rand((b,), device="cpu").tolist()
    for i, u in enumerate(u_mod):
        if u < c0:
            # gz-only
            vm_ftg[i].zero_()
            ftg_obs[i].zero_()
        elif u < c1:
            # FTG-only (zero all gz input channels including clearance_gz to match eval & C++ neural_prior)
            vm[i].zero_()
            obs[i].zero_()
            clr[i].zero_()
            if clean_obs is not None:
                clean_obs[i].zero_()
                clean_vm[i].zero_()
            dmodes[i] = "raw"

    # Option-B clean/noisy twins preserve identical modality, clearance, and geology
    if n_pairs > 0:
        rho = torch.cat([rho, rho[:n_pairs]], dim=0)
        uid = torch.cat([uid, uid[:n_pairs]], dim=0)
        t = torch.cat([t, t[:n_pairs]], dim=0)
        clr = torch.cat([clr, clr[:n_pairs]], dim=0)
        obs = torch.cat([obs, clean_obs[:n_pairs]], dim=0)
        clean = torch.cat([clean, clean[:n_pairs]], dim=0)
        z_obs = torch.cat([z_obs, z_obs[:n_pairs]], dim=0)
        vm = torch.cat([vm, clean_vm[:n_pairs]], dim=0)
        ftg_obs = torch.cat([ftg_obs, ftg_clean[:n_pairs] * vm_ftg[:n_pairs]], dim=0)
        ftg_clean = torch.cat([ftg_clean, ftg_clean[:n_pairs]], dim=0)
        z_obs_ftg = torch.cat([z_obs_ftg, z_obs_ftg[:n_pairs]], dim=0)
        vm_ftg = torch.cat([vm_ftg, vm_ftg[:n_pairs]], dim=0)
        clr_ftg = torch.cat([clr_ftg, clr_ftg[:n_pairs]], dim=0)
        asp_idx_list = asp_idx_list + asp_idx_list[:n_pairs]
        dmodes = dmodes + dmodes[:n_pairs]
        b = b_full
    elif replace_single:
        obs, vm = clean_obs, clean_vm
        ftg_obs = ftg_clean * vm_ftg

    # Exact D4 augmentation (shared k, flip across gravity scalars AND rank-2 FTG tensor!)
    k_rot = int(torch.randint(0, 4 if nx == ny else 2, (1,)).item()) * (1 if nx == ny else 2)
    do_flip = bool(torch.randint(0, 2, (1,)).item())
    rho, t, obs, clean, z_obs, vm, clr, uid = augment_d4(
        rho, t, obs, clean, z_obs, valid_mask=vm, k=k_rot, flip=do_flip, clearance=clr, unit_id=uid,
    )
    ftg_obs = apply_d4_ftg_tensor(ftg_obs, k=k_rot, flip=do_flip)
    ftg_clean = apply_d4_ftg_tensor(ftg_clean, k=k_rot, flip=do_flip)
    if k_rot:
        z_obs_ftg = torch.rot90(z_obs_ftg, k_rot, dims=(-2, -1))
        vm_ftg = torch.rot90(vm_ftg, k_rot, dims=(-2, -1))
        clr_ftg = torch.rot90(clr_ftg, k_rot, dims=(-2, -1))
        if make_ext_clean and clean_obs is not None:
            clean_obs = torch.rot90(clean_obs, k_rot, dims=(-2, -1))
            clean_vm = torch.rot90(clean_vm, k_rot, dims=(-2, -1))
    if do_flip:
        z_obs_ftg = torch.flip(z_obs_ftg, dims=(-1,))
        vm_ftg = torch.flip(vm_ftg, dims=(-1,))
        clr_ftg = torch.flip(clr_ftg, dims=(-1,))
        if make_ext_clean and clean_obs is not None:
            clean_obs = torch.flip(clean_obs, dims=(-1,))
            clean_vm = torch.flip(clean_vm, dims=(-1,))

    asp_vals = torch.tensor([asp_list[i] for i in asp_idx_list], device=dev, dtype=rho.dtype)
    depth_totals = (rho.shape[2] * CELL) * asp_vals.view(b, 1, 1)
    x6 = build_v7_input(
        obs, t, depth_totals, valid_mask=vm, aspect=asp_vals, clearance=clr, detrend_modes=dmodes,
    )
    x13 = build_v13_input(x6, ftg_obs, vm_ftg, clr_ftg, dxy_canon=CELL)
    if make_ext_clean and clean_obs is not None:
        x6_c = build_v7_input(
            clean_obs, t, depth_totals, valid_mask=clean_vm, aspect=asp_vals, clearance=clr, detrend_modes=dmodes,
        )
        batch_op.last_clean_twin_x = build_v13_input(x6_c, ftg_clean * vm_ftg, vm_ftg, clr_ftg, dxy_canon=CELL)
    else:
        batch_op.last_clean_twin_x = None
    batch_op.last_clean_pair_count = int(n_pairs)
    batch_op.aspect_indices = asp_idx_list
    batch_ftg_op.aspect_indices = asp_idx_list
    return x13, rho, uid, clean, z_obs, ftg_clean, z_obs_ftg


@torch.no_grad()
def attach_v13_ftg_to_buckets(
    buckets: dict,
    ftg_op_bank: dict[int, TerrainPohankaFTGOperator],
    canonical_ftg_op: TerrainPohankaFTGOperator,
    mode: str = "mixed",
    air_clearance_m: float = 80.0,
    noise_e: float = 3.0,
    seed: int = 7024,
) -> dict:
    """Upgrade 6-channel ``make_v6_val_buckets`` chunks in-place to 13-channel v13 chunks.

    Modes:
      * ``mixed``    : ``ground_clean`` = gz-only (v12 parity anchor), ``airborne_relief_drape`` = FTG-only,
                       ``ground_hard_large_detrend`` & ``multi_aspect`` = joint gz + airborne FTG.
      * ``joint``    : all 4 buckets receive both gz + airborne Pohanka FTG at ``air_clearance_m``.
      * ``ftg_only`` : all 4 buckets receive airborne Pohanka FTG only (gz channels & mask zeroed).
      * ``gz_only``  : all 4 buckets keep gz only (FTG channels & mask zeroed — v12 parity test).
    """
    bucket_mode_map = {
        "ground_clean": "gz_only",
        "ground_hard_large_detrend": "joint",
        "airborne_relief_drape": "ftg_only",
        "ground_relief_voids": "joint",
        "multi_aspect": "joint",
    }
    ratios = list(ASPECT_MULTI)
    chunk_seed = int(seed)

    for bname, chunks in buckets.items():
        eff_mode = bucket_mode_map.get(bname, "joint") if mode == "mixed" else mode
        for ch in chunks:
            chunk_seed += 1
            x6 = ch["x"][:, :6].clone()
            truth = ch["truth"]
            terr_m = ch["terrain"]  # (B, nx, ny) in metres
            dev, dtype = x6.device, x6.dtype
            b, _, nx, ny = x6.shape

            # Resolve exact aspect-matched Pohanka FTG operator from ch["dz"]
            asp_val = float(ch["dz"]) / CELL
            best_ai = min(range(len(ratios)), key=lambda i: abs(ratios[i] - asp_val))
            ftg_op = ftg_op_bank.get(best_ai, canonical_ftg_op)
            ch["ftg_op"] = ftg_op

            clr_ftg = torch.full((b, nx, ny), float(air_clearance_m), device=dev, dtype=dtype)
            z_obs_ftg = terr_m - clr_ftg
            ftg_clean = ftg_op(truth, z_obs_ftg)
            ftg_noisy = (
                simulate_airborne_ftg_noise(
                    ftg_clean, noise_e_range=(float(noise_e), float(noise_e)),
                    line_drift_prob=0.25, seed=chunk_seed,
                )
                if float(noise_e) > 0.0
                else ftg_clean.clone()
            )
            vm_ftg = torch.ones((b, 1, nx, ny), device=dev, dtype=dtype)

            if eff_mode == "gz_only":
                vm_ftg.zero_()
                ftg_noisy.zero_()
            elif eff_mode == "ftg_only":
                x6[:, 0:1].zero_()
                x6[:, 2:3].zero_()
                x6[:, 4:5].zero_()
                x6[:, 5:6].zero_()
            elif eff_mode != "joint":
                raise ValueError(f"Unknown v13 FTG eval mode '{eff_mode}'")

            ch["x"] = build_v13_input(x6, ftg_noisy, vm_ftg, clr_ftg, dxy_canon=CELL)
            ch["ftg_clean"] = ftg_clean
            ch["z_obs_ftg"] = z_obs_ftg
            ch["ftg_mode"] = eff_mode
    return buckets
