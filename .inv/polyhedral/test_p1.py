"""Phase-1 (`p1`) verification suite for the Closed-Loop Polyhedral Neural Amoeba.

Verifies:
  1. Exact ``(H=x, W=y)`` coordinate alignment of ``sample_map_at_xy``.
  2. Batched dataset synthesis, terrain clamping, exact Pohanka signal, and blind zero-prior parity.
  3. Full forward/backward gradient flow across encoder, seed dropper, and amoeba evolver on MPS/CPU.
  4. Mini-overfit grow/shrink proof: compact ``t=0`` seed actively grows/shrinks over ``t=1..T``
     to crush the analytical Pohanka gravity residual, plus optional ``polish_amoeba_state``.
  5. End-to-end 2-epoch ``train_p1.py`` CLI smoke test (checkpoint + history + evolution PNG).
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time

import torch
from torch.utils.data import DataLoader

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from polyhedral.amoeba import (
    AmoebaConfig,
    AmoebaState,
    _fourier_basis,
    build_stacked_prism_faces,
    decode_amoeba_batch,
    rasterize_decoded_amoeba,
    sample_map_at_xy,
)
from polyhedral.dataset_p1 import PolyhedralSceneDataset, SCENE_TYPE_LABELS, synthesize_p1_batch
from polyhedral.losses_p1 import PolyhedralAmoebaLoss, _pairwise_repulsion_loss
from polyhedral.model_p1 import PolyhedralAmoebaNet, polish_amoeba_state
from polyhedral.train_p1 import _compute_voxel_iou, main as train_p1_main, resolve_device


def test_sample_map_orientation() -> None:
    """Assert sample_map_at_xy respects Mod3D's exact (H=x, W=y) axis convention."""
    cfg = AmoebaConfig()
    h, w = 24, 32
    xs = torch.linspace(0.0, cfg.domain_x_m, h)
    ys = torch.linspace(0.0, cfg.domain_y_m, w)
    xx, yy = torch.meshgrid(xs, ys, indexing="ij")  # (H=x, W=y)
    # Asymmetric linear test function so any X/Y transpose fails immediately
    f0 = 3.0 * (xx / cfg.domain_x_m) + 7.0 * (yy / cfg.domain_y_m) - 1.5
    f1 = -5.0 * (xx / cfg.domain_x_m) + 2.0 * (yy / cfg.domain_y_m) + 0.4
    field = torch.stack([f0, f1], dim=0).unsqueeze(0).repeat(2, 1, 1, 1)  # (2, 2, H, W)

    torch.manual_seed(0)
    pts_x = torch.rand(2, 3, 4) * cfg.domain_x_m
    pts_y = torch.rand(2, 3, 4) * cfg.domain_y_m
    xy = torch.stack([pts_x, pts_y], dim=-1)  # (2, 3, 4, 2)

    got = sample_map_at_xy(field, xy, cfg.domain_x_m, cfg.domain_y_m)
    exp0 = 3.0 * (pts_x / cfg.domain_x_m) + 7.0 * (pts_y / cfg.domain_y_m) - 1.5
    exp1 = -5.0 * (pts_x / cfg.domain_x_m) + 2.0 * (pts_y / cfg.domain_y_m) + 0.4
    exp = torch.stack([exp0, exp1], dim=-1)

    max_err = float((got - exp).abs().max().item())
    print(f"[Test 1] sample_map_at_xy (H=x, W=y) max_err = {max_err:.3e}")
    assert max_err < 1e-5, f"Axis orientation mismatch in sample_map_at_xy: max_err={max_err}"


def test_dataset_and_blind_parity(device: torch.device) -> dict[str, torch.Tensor]:
    """Assert batched Pohanka synthesis, terrain clamping, monotonicity, and blind zero-prior parity."""
    cfg = AmoebaConfig()
    ds = PolyhedralSceneDataset(n_samples=4, cfg=cfg, grid_n=24, min_bodies=1, max_bodies=3, max_slots=4, seed=123)
    raw = next(iter(DataLoader(ds, batch_size=4, shuffle=False)))
    syn = synthesize_p1_batch(raw, cfg, device, station_chunk=192)

    assert syn["obs_gz"].shape == (4, 1, 24, 24)
    assert syn["stations"].shape == (4, 576, 3)
    assert torch.isfinite(syn["obs_gz"]).all()
    assert torch.isfinite(syn["clean_gz"]).all()

    gt_dec = syn["gt_dec"]
    gt_mask = syn["gt_mask"]
    # Strictly monotonic slice depths and strictly positive volumes for active bodies
    dz = gt_dec["z_all"][:, :, 1:] - gt_dec["z_all"][:, :, :-1]
    assert float(dz.min().item()) > 10.0, f"Non-monotonic slices: min dz={dz.min().item()}"
    active_vols = gt_dec["volume"][gt_mask > 0.5]
    assert float(active_vols.min().item()) > 1e6, f"Degenerate body volume: {active_vols.min().item()}"

    # Every ring vertex strictly below terrain AND strictly within domain floor
    ring = gt_dec["verts"][:, :, : cfg.n_slices * cfg.n_angles, :]  # (B, K, S*M, 3)
    z_terr_v = sample_map_at_xy(syn["terrain"], ring[..., :2], cfg.domain_x_m, cfg.domain_y_m).squeeze(-1)
    clearance = (ring[..., 2] - z_terr_v).amin(dim=-1)[gt_mask > 0.5]
    max_z = ring[..., 2].amax(dim=-1)[gt_mask > 0.5]
    assert float(clearance.min().item()) >= cfg.min_clearance_m - 1e-2, f"Body poked terrain: min clearance={clearance.min().item()}"
    assert float(max_z.max().item()) <= cfg.z_floor_m + 1e-2, f"Body crossed z_floor: max_z={max_z.max().item()}"

    # Adversarial flared-bell stress test: tiny shallow s=0 on 0 m hill, wide 940 m s=1..5 reaching
    # under a 175 m valley AND extending past 1600 m floor -> both constraints must hold simultaneously
    adv_terr = torch.zeros(1, 1, 24, 24, device=device)
    adv_terr[:, :, 12:, :] = 175.0
    adv_rad = torch.full((1, 1, cfg.n_slices, cfg.n_radial_coeffs), -3.0, device=device)
    adv_rad[:, :, 1:, 0] = 4.5
    adv_state = AmoebaState(
        center_xy_raw=torch.tensor([[[-0.2, 0.0]]], device=device),
        slice_drift_xy=torch.zeros(1, 1, cfg.n_slices, 2, device=device),
        z_top_raw=torch.tensor([[-4.0]], device=device),
        dz_raw=torch.tensor([[[-3.0, 4.0, 4.0, 4.0, 4.0]]], device=device),
        radial_coeffs=adv_rad,
        rho_raw=torch.zeros(1, 1, device=device),
        exist_logit=torch.ones(1, 1, device=device),
    )
    adv_faces = build_stacked_prism_faces(cfg.n_slices, cfg.n_angles).to(device)
    adv_ang, adv_basis = _fourier_basis(cfg.n_angles, cfg.n_harmonics)
    adv_dec = decode_amoeba_batch(
        adv_state, cfg, adv_basis.to(device), torch.cos(adv_ang).to(device), torch.sin(adv_ang).to(device),
        adv_faces, terrain_depth_b1hw=adv_terr,
    )
    adv_ring = adv_dec["verts"][:, :, : cfg.n_slices * cfg.n_angles, :]
    adv_zt = sample_map_at_xy(adv_terr, adv_ring[..., :2], cfg.domain_x_m, cfg.domain_y_m).squeeze(-1)
    assert float((adv_ring[..., 2] - adv_zt).min().item()) >= cfg.min_clearance_m - 1e-2
    assert float(adv_ring[..., 2].max().item()) <= cfg.z_floor_m + 1e-2
    assert float((adv_dec["z_all"][:, :, 1:] - adv_dec["z_all"][:, :, :-1]).min().item()) > 0.0

    # Exact blind zero-prior parity (both at init AND after a parameter update!)
    torch.manual_seed(7)
    model = PolyhedralAmoebaNet(cfg=cfg, max_slots=4, n_evo_steps=4, d_model=128).to(device)
    with torch.no_grad():
        for p in model.prior_mlp.parameters():
            p.add_(torch.randn_like(p) * 0.1)
    model.eval()
    with torch.no_grad():
        out_none = model(syn["obs_gz"][:2], syn["terrain"][:2], syn["stations"][:2], prior_vec=None)
        out_zero = model(
            syn["obs_gz"][:2], syn["terrain"][:2], syn["stations"][:2],
            prior_vec=torch.zeros((2, 7), device=device),
        )
        diff_gz = float((out_none["final"]["gz_pred"] - out_zero["final"]["gz_pred"]).abs().max().item())
        diff_v = float((out_none["final"]["decoded"]["verts"] - out_zero["final"]["decoded"]["verts"]).abs().max().item())

    print(
        f"[Test 2] Dataset synthesis OK | gz_max={float(syn['clean_gz'].abs().max().item()):.2f} mGal | "
        f"min_clear={float(clearance.min().item()):.1f} m | blind_parity={max(diff_gz, diff_v):.2e}"
    )
    assert diff_gz < 1e-5 and diff_v < 1e-5, f"Blind zero-prior parity failed: {diff_gz}, {diff_v}"
    return syn


def test_grad_flow_and_speed(syn: dict[str, torch.Tensor], device: torch.device) -> None:
    """Verify full forward/backward gradient flow across encoder, seed dropper, and amoeba evolver."""
    cfg = AmoebaConfig()
    torch.manual_seed(11)
    model = PolyhedralAmoebaNet(cfg=cfg, max_slots=4, n_evo_steps=4, d_model=128).to(device)
    criterion = PolyhedralAmoebaLoss(cfg=cfg).to(device)

    obs = syn["obs_gz"][:2]
    terr = syn["terrain"][:2]
    st = syn["stations"][:2]
    pr = syn["prior_vec"][:2]
    clean = syn["clean_gz"][:2]
    gt_mask = syn["gt_mask"][:2]
    gt_dec = {k: v[:2] for k, v in syn["gt_dec"].items()}

    # Warm-up + timed forward/backward
    t0 = time.perf_counter()
    out = model(obs, terr, st, prior_vec=pr)
    loss, stats = criterion(
        out["trajectory"], clean, gt_dec, gt_mask, pr,
        salience_tok=out.get("salience_tok"), tok_coords_01=out.get("tok_coords_01"),
    )
    loss.backward()
    if device.type == "mps":
        torch.mps.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1e3

    assert torch.isfinite(loss), f"Non-finite loss: {loss}"

    def _module_grad_norm(mod: torch.nn.Module) -> float:
        sq = 0.0
        for p in mod.parameters():
            if p.grad is not None:
                assert torch.isfinite(p.grad).all(), "Non-finite gradient detected"
                sq += float(p.grad.detach().pow(2).sum().item())
        return sq ** 0.5

    g_enc = _module_grad_norm(model.encoder)
    g_seed = _module_grad_norm(model.seed_head)
    g_evo = _module_grad_norm(model.evolver)
    g_force = float(model.evolver.force_rad_gain.grad.abs().sum().item())

    print(
        f"[Test 3] Grad flow OK on {device} ({dt_ms:.1f} ms for B=2, K=4, T=4) | "
        f"loss={float(loss.item()):.3f} | g_enc={g_enc:.3f} g_seed={g_seed:.3f} g_evo={g_evo:.3f} g_force={g_force:.4f}"
    )
    assert g_enc > 1e-4, f"Zero/tiny encoder gradient: {g_enc}"
    assert g_seed > 1e-4, f"Zero/tiny seed_head gradient: {g_seed}"
    assert g_evo > 1e-4, f"Zero/tiny evolver gradient: {g_evo}"
    assert g_force > 1e-6, f"Zero force_rad_gain gradient: {g_force}"


def test_overfit_grow_shrink_and_polish(device: torch.device) -> None:
    """Prove the amoeba starts as a compact t=0 seed and visibly grows/shrinks over t=1..T to fit the field."""
    cfg = AmoebaConfig()
    ds = PolyhedralSceneDataset(
        n_samples=2, cfg=cfg, grid_n=24, min_bodies=1, max_bodies=2, max_slots=4,
        clean_prob=1.0, prior_dropout=0.0, seed=2,
    )
    raw = next(iter(DataLoader(ds, batch_size=2, shuffle=False)))
    syn = synthesize_p1_batch(raw, cfg, device, station_chunk=192)

    torch.manual_seed(21)
    model = PolyhedralAmoebaNet(cfg=cfg, max_slots=4, n_evo_steps=4, d_model=128).to(device)
    criterion = PolyhedralAmoebaLoss(cfg=cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=50, eta_min=2.0e-4)

    init_loss = None
    last_stats = None
    last_out = None
    t0 = time.perf_counter()
    for _ in range(50):
        opt.zero_grad(set_to_none=True)
        out = model(syn["obs_gz"], syn["terrain"], syn["stations"], prior_vec=syn["prior_vec"])
        loss, stats = criterion(
            out["trajectory"], syn["clean_gz"], syn["gt_dec"], syn["gt_mask"], syn["prior_vec"],
            salience_tok=out.get("salience_tok"), tok_coords_01=out.get("tok_coords_01"),
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()
        if init_loss is None:
            init_loss = float(loss.item())
        last_stats = stats
        last_out = out
    if device.type == "mps":
        torch.mps.synchronize()
    dt_s = time.perf_counter() - t0

    traj = last_out["trajectory"]
    active_p = traj[-1]["decoded"]["exist_prob"] > 0.5
    r0_vals = traj[0]["decoded"]["radii"][active_p].mean(dim=(-1, -2)) if active_p.any() else torch.zeros(1)
    rT_vals = traj[-1]["decoded"]["radii"][active_p].mean(dim=(-1, -2)) if active_p.any() else torch.zeros(1)
    max_dr = float((rT_vals - r0_vals).abs().max().item())
    r0_mean = float(r0_vals.mean().item())
    rT_mean = float(rT_vals.mean().item())
    step_str = " -> ".join(f"{last_stats[f'misfit_t{t}']:.3f}" for t in range(5))

    # Optional test-time Pohanka polish check
    pol = polish_amoeba_state(
        traj[-1]["state"], syn["obs_gz"], syn["terrain"], syn["stations"],
        cfg, prior_vec=syn["prior_vec"], steps=20, lr=0.04,
    )
    clean_f = syn["clean_gz"].reshape(2, -1)
    rms = clean_f.pow(2).mean(dim=1).sqrt().clamp_min(0.05)
    pol_mis = float(((pol["gz_pred"] - clean_f).pow(2).mean(dim=1).sqrt() / rms).mean().item())

    # Sign-aware 3D voxel IoU check (unified with train_p1.py)
    ious = [
        _compute_voxel_iou(
            rasterize_decoded_amoeba(traj[-1]["decoded"], batch_idx=bi, exist_thresh=0.5, terrain_hw=syn["terrain"]),
            rasterize_decoded_amoeba(syn["gt_dec"], batch_idx=bi, exist_thresh=0.5, terrain_hw=syn["terrain"]),
        )
        for bi in range(2)
    ]
    mean_iou = sum(ious) / len(ious)

    print(
        f"[Test 4] Overfit grow/shrink ({dt_s:.1f}s) | loss {init_loss:.3f} -> {last_stats['loss_total']:.3f} | "
        f"misfit [{step_str}] | polish={pol_mis:.4f} | active_r {r0_mean:.0f}m -> {rT_mean:.0f}m (max|dr|={max_dr:.0f}m) | "
        f"3D IoU={mean_iou:.3f}"
    )
    assert last_stats["loss_total"] < 0.35 * init_loss, f"Loss did not drop enough: {init_loss} -> {last_stats['loss_total']}"
    assert last_stats["misfit_t4"] < 0.12, f"Final misfit too high: {last_stats['misfit_t4']}"
    assert last_stats["misfit_t4"] < last_stats["misfit_t0"] * 0.50, (
        f"Amoeba did not clearly improve from t=0 seed to t=4: {last_stats['misfit_t0']} -> {last_stats['misfit_t4']}"
    )
    assert max_dr > 80.0, f"Amoeba did not visibly grow/shrink from t=0 seed: max|dr|={max_dr:.1f}m"
    assert pol_mis <= last_stats["misfit_t4"] + 0.02, f"Polish degraded misfit: {last_stats['misfit_t4']} -> {pol_mis}"


def test_train_cli_smoke(device: torch.device) -> None:
    """2-epoch train_p1.py CLI smoke test + resume schedule semantics."""
    import json

    tmp_dir = tempfile.mkdtemp(prefix="mod3d_p1_smoke_")
    common = [
        "--steps", "4",
        "--batch-size", "2",
        "--grad-accum", "2",
        "--val-samples", "4",
        "--val-iou-samples", "4",
        "--workers", "2",
        "--warmup-epochs", "1",
        "--save-dir", tmp_dir,
        "--device", str(device),
    ]
    try:
        train_p1_main(["--epochs", "2", "--polish-eval-steps", "5", *common])
        for fname in (
            "best_p1.pt", "last_p1.pt", "history_p1.json", "evolution_preview.png",
            "dashboard.html", "training_history.js", "vol3d_meta.js",
            "vol3d_latest.js", "vol3d_best.js", "vol3d_index.js", "training_monitor.png",
        ):
            fpath = os.path.join(tmp_dir, fname)
            assert os.path.exists(fpath) and os.path.getsize(fpath) > 0, f"Missing/empty output: {fname}"
        with open(os.path.join(tmp_dir, "vol3d_meta.json"), "r", encoding="utf-8") as f:
            vmeta = json.load(f)
        assert "p1_faces" in vmeta and len(vmeta["p1_faces"]) == 2 * 6 * 12 * 3, "Missing p1_faces topology in vol3d_meta.json"
        assert "gt_meshes" in vmeta["samples"][0] and len(vmeta["samples"][0]["gt_meshes"]) >= 1, "Missing gt_meshes in vol3d_meta.json"
        with open(os.path.join(tmp_dir, "vol3d_latest.json"), "r", encoding="utf-8") as f:
            vlat = json.load(f)
        assert "p1_steps" in vlat and "t0" in vlat["p1_steps"] and "polish" in vlat["p1_steps"], "Missing p1_steps in vol3d_latest.json"
        assert "p1_bodies" in vlat and len(vlat["p1_bodies"]) > 0, "Missing p1_bodies metadata"
        assert "pred_meshes" in vlat and len(vlat["pred_meshes"]) > 0, "Missing pred_meshes in vol3d_latest.json"
        assert "pred_meshes" in vlat["p1_steps"]["t0"], "Missing pred_meshes in p1_steps.t0"
        last = os.path.join(tmp_dir, "last_p1.pt")
        hist_path = os.path.join(tmp_dir, "history_p1.json")
        ck = torch.load(last, map_location="cpu", weights_only=False)
        assert ck["sched_start_epoch"] == 1 and ck["sched_total_epochs"] == 2
        assert "misfit_hard" in ck["val_metrics"]

        # (a) Plain resume of a finished schedule must not train again (no silent LR restart)
        train_p1_main(["--epochs", "2", "--resume", last, *common])
        with open(hist_path, "r", encoding="utf-8") as f:
            assert len(json.load(f)) == 2, "Resume of a completed schedule should not add epochs"

        # (b) Interrupted schedule with custom --lr / --evo-steps omitted on resume CLI:
        #     pretend the run was planned for 3 epochs at lr=5e-4, evo_steps=5 -> resume restores both
        ck["sched_total_epochs"] = 3
        ck["sched_lr"] = 5.0e-4
        ck["model_kwargs"]["n_evo_steps"] = 5
        torch.save(ck, last)
        train_p1_main(["--resume", last, *common])
        with open(hist_path, "r", encoding="utf-8") as f:
            hist = json.load(f)
        assert [h["epoch"] for h in hist] == [1, 2, 3], f"Unexpected epochs after resume: {[h['epoch'] for h in hist]}"
        # Cosine continues with saved sched_lr=5e-4: offset 2, warmup 1, total 3 -> prog 0.5 -> lr = 1e-5 + 0.5*(5e-4 - 1e-5) = 2.55e-4
        lr3 = hist[-1]["lr"]
        assert abs(lr3 - 2.55e-4) < 1e-9, f"Resume lost saved sched_lr: lr(epoch 3)={lr3} (expected 2.55e-4)"
        assert "val_misfit_t5" in hist[-1], "Resume did not restore saved n_evo_steps=5"

        # (c) Warm restart starts a fresh schedule (warmup) from the next epoch
        train_p1_main(["--epochs", "1", "--resume", last, "--warm-restart", *common])
        with open(hist_path, "r", encoding="utf-8") as f:
            hist = json.load(f)
        assert hist[-1]["epoch"] == 4 and abs(hist[-1]["lr"] - 3.0e-4) < 1e-9, "Warm restart schedule wrong"
        print("[Test 5] train_p1.py CLI smoke + resume/warm-restart schedule semantics OK")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def test_hard_scenes_and_nested_repulsion(device: torch.device) -> None:
    """Verify all 7 hard geological regimes, H=4 rugged bodies, terrain/floor safety, clutter, and 3D non-overlap."""
    cfg = AmoebaConfig(n_slices=6, n_angles=12, n_harmonics=4)
    ds = PolyhedralSceneDataset(
        n_samples=64, cfg=cfg, grid_n=24, min_bodies=1, max_bodies=4, max_slots=5,
        hard_prob=0.85, rugged_prob=0.75, clutter_prob=0.90, clean_prob=0.0, seed=777,
    )
    raw = next(iter(DataLoader(ds, batch_size=64, shuffle=False)))
    syn = synthesize_p1_batch(raw, cfg, device, station_chunk=192)

    assert torch.isfinite(syn["obs_gz"]).all() and torch.isfinite(syn["clean_gz"]).all()
    st_ids = set(int(x) for x in syn["scene_type_id"].detach().cpu().tolist())
    assert {1, 2, 3, 4, 5, 6, 7}.issubset(st_ids), f"Not all 7 hard regimes generated: got {sorted(st_ids)}"

    gt_dec = syn["gt_dec"]
    gt_mask = syn["gt_mask"]
    ring = gt_dec["verts"][:, :, : cfg.n_slices * cfg.n_angles, :]
    z_terr_v = sample_map_at_xy(syn["terrain"], ring[..., :2], cfg.domain_x_m, cfg.domain_y_m).squeeze(-1)
    clearance = (ring[..., 2] - z_terr_v).amin(dim=-1)[gt_mask > 0.5]
    max_z = ring[..., 2].amax(dim=-1)[gt_mask > 0.5]
    assert float(clearance.min().item()) >= cfg.min_clearance_m - 1e-2, f"Hard scene poked terrain: {clearance.min().item()}"
    assert float(max_z.max().item()) <= cfg.z_floor_m + 1e-2, f"Hard scene crossed z_floor: {max_z.max().item()}"
    dz = gt_dec["z_all"][:, :, 1:] - gt_dec["z_all"][:, :, :-1]
    assert float(dz.min().item()) > 10.0, f"Hard scene non-monotonic slices: {dz.min().item()}"

    # Correlated clutter + noise must genuinely perturb obs_gz away from clean_gz
    pert_rms = float((syn["obs_gz"] - syn["clean_gz"]).pow(2).mean().sqrt().item())
    assert pert_rms > 1e-3, f"Expected non-trivial clutter/noise perturbation, got {pert_rms}"

    # Exact 3D non-overlapping invariant across all 64 generated hard rugged scenes
    gt_ov = float(_pairwise_repulsion_loss(gt_dec, cfg, margin_m=0.0).item())
    assert gt_ov < 1e-6, f"Generated hard scenes contain 3D body overlap: {gt_ov:.6f}"

    # Exact 3D repulsion unit check: intersecting pair repels strongly; disjoint lateral/vertical pairs are 0
    s_n, m_n = cfg.n_slices, cfg.n_angles
    z_a = torch.linspace(200.0, 600.0, s_n, device=device)
    z_b_ov = torch.linspace(250.0, 650.0, s_n, device=device)
    z_b_disj = torch.linspace(680.0, 1080.0, s_n, device=device)
    rad = torch.full((1, 2, s_n, m_n), 200.0, device=device)
    prob = torch.ones((1, 2), device=device)
    xy_ov = torch.stack([
        torch.tensor([1600.0, 1600.0], device=device).expand(s_n, 2),
        torch.tensor([1720.0, 1600.0], device=device).expand(s_n, 2),
    ], dim=0).unsqueeze(0)
    xy_sep = torch.stack([
        torch.tensor([1600.0, 1600.0], device=device).expand(s_n, 2),
        torch.tensor([2100.0, 1600.0], device=device).expand(s_n, 2),
    ], dim=0).unsqueeze(0)
    rep_ov = float(_pairwise_repulsion_loss({"xy": xy_ov, "z_all": torch.stack([z_a, z_b_ov])[None], "radii": rad, "exist_prob": prob}, cfg, margin_m=15.0).item())
    rep_sep = float(_pairwise_repulsion_loss({"xy": xy_sep, "z_all": torch.stack([z_a, z_b_ov])[None], "radii": rad, "exist_prob": prob}, cfg, margin_m=15.0).item())
    rep_stack = float(_pairwise_repulsion_loss({"xy": xy_ov, "z_all": torch.stack([z_a, z_b_disj])[None], "radii": rad, "exist_prob": prob}, cfg, margin_m=15.0).item())
    assert rep_ov > 0.50 and rep_sep < 1e-6 and rep_stack < 1e-6, (
        f"3D repulsion check failed: ov={rep_ov:.3f}, sep={rep_sep:.3f}, stack={rep_stack:.3f}"
    )
    n_active = int((gt_mask > 0.5).sum().item())
    print(
        f"[Test 2b] 64 v-type hard scenes ({n_active} polyhedra, regimes={len(st_ids)}/{len(SCENE_TYPE_LABELS)}) | "
        f"min_clr={float(clearance.min().item()):.1f}m | max_z={float(max_z.max().item()):.1f}m | "
        f"gt_ov={gt_ov:.4f} | rep_ov={rep_ov:.3f} rep_sep={rep_sep:.3f} rep_stack={rep_stack:.3f} OK"
    )


def main() -> None:
    req_dev = os.environ.get("P1_TEST_DEVICE", "auto")
    device = resolve_device(req_dev)
    print(f"=== Running Phase-1 (p1) Verification Suite on {device} ===")
    test_sample_map_orientation()
    syn = test_dataset_and_blind_parity(device)
    test_hard_scenes_and_nested_repulsion(device)
    test_grad_flow_and_speed(syn, device)
    test_overfit_grow_shrink_and_polish(device)
    test_train_cli_smoke(device)
    print("=== ALL PHASE-1 (p1) TESTS PASSED ===")


if __name__ == "__main__":
    main()
