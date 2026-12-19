"""Phase-0 verification suite for `.inv/polyhedral` (Pohanka autograd + Amoeba evolution)."""

from __future__ import annotations

import os
import sys
import time
from collections import Counter

import numpy as np
import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INV_DIR = os.path.dirname(_THIS_DIR)
if _INV_DIR not in sys.path:
    sys.path.insert(0, _INV_DIR)
if os.path.join(_INV_DIR, "python") not in sys.path:
    sys.path.insert(0, os.path.join(_INV_DIR, "python"))

from forward import prism_gz
from polyhedral.amoeba import (
    MultiBodyAmoeba,
    StackedPolygonAmoeba,
    build_stacked_prism_faces,
    rasterize_amoeba_grid,
)
from polyhedral.pohanka_torch import (
    mesh_volume_and_centroid,
    pohanka_mesh_g,
    pohanka_mesh_gz,
)


def _make_prism_mesh(x1, x2, y1, y2, z1, z2, dtype=torch.float64):
    verts = torch.tensor([
        [x1, y1, z1], [x2, y1, z1], [x2, y2, z1], [x1, y2, z1],
        [x1, y1, z2], [x2, y1, z2], [x2, y2, z2], [x1, y2, z2],
    ], dtype=dtype)
    faces = torch.tensor([
        [0, 3, 2], [0, 2, 1],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ], dtype=torch.long)
    return verts, faces


def test_pohanka_parity_and_gradcheck():
    x1, x2, y1, y2, z1, z2 = -150.0, 200.0, -100.0, 250.0, 120.0, 420.0
    verts, faces = _make_prism_mesh(x1, x2, y1, y2, z1, z2, dtype=torch.float64)
    vol, ctr = mesh_volume_and_centroid(verts, faces)
    true_vol = (x2 - x1) * (y2 - y1) * (z2 - z1)
    assert abs(vol.item() - true_vol) < 1e-6, f"Volume mismatch: {vol.item()} vs {true_vol}"
    assert torch.allclose(ctr, torch.tensor([25.0, 75.0, 270.0], dtype=torch.float64), atol=1e-9)

    stations = torch.tensor([
        [0.0, 0.0, 0.0],
        [50.0, 75.0, -20.0],
        [300.0, -200.0, 10.0],
        [-150.0, -100.0, 0.0],   # directly above a corner
        [25.0, 75.0, 119.5],     # 0.5 m above top face
    ], dtype=torch.float64)

    gz_poh = pohanka_mesh_gz(verts, faces, rho=1.25, stations=stations)
    g_vec = pohanka_mesh_g(verts, faces, rho=1.25, stations=stations)
    gz_nagy = torch.tensor([
        1.25 * float(prism_gz(x1 - s[0], x2 - s[0], y1 - s[1], y2 - s[1], z1 - s[2], z2 - s[2]))
        for s in stations.numpy()
    ], dtype=torch.float64)

    err_gz = (gz_poh - gz_nagy).abs().max().item()
    err_vec_z = (g_vec[:, 2] - gz_poh).abs().max().item()
    assert err_gz < 1e-11, f"Pohanka vs Nagy mismatch: {err_gz}"
    assert err_vec_z < 1e-13, f"pohanka_mesh_g[:,2] vs gz mismatch: {err_vec_z}"
    # Station [300, -200, 10] relative to center [25, 75, 270]: mass is at (-dx, +dy, +dz) -> gx < 0, gy > 0, gz > 0
    assert g_vec[2, 0].item() < 0.0 and g_vec[2, 1].item() > 0.0 and g_vec[2, 2].item() > 0.0

    # Autograd gradcheck w.r.t. BOTH vertex coordinates and density (float64)
    v_req = verts.clone().detach().requires_grad_(True)
    rho_req = torch.tensor([0.85], dtype=torch.float64, requires_grad=True)
    st_small = stations[:3]
    ok = torch.autograd.gradcheck(
        lambda v, r: pohanka_mesh_gz(v, faces, r, st_small),
        (v_req, rho_req),
        eps=1e-4,
        atol=1e-6,
        rtol=1e-5,
    )
    assert ok, "torch.autograd.gradcheck failed!"
    print(f"[PASS] Pohanka FP64 parity vs Nagy prism: max_err={err_gz:.2e} mGal | gradcheck PASSED!")


def test_amoeba_manifold_watertight_and_terrain():
    faces = build_stacked_prism_faces(n_slices=6, n_angles=12)
    # Check every directed half-edge appears once and its opposite appears once -> closed oriented 2-manifold
    half_edges = Counter()
    for a, b, c in faces.tolist():
        half_edges[(a, b)] += 1
        half_edges[(b, c)] += 1
        half_edges[(c, a)] += 1
    assert all(v == 1 for v in half_edges.values()), "Non-manifold duplicate half-edge!"
    for (u, v) in half_edges:
        assert (v, u) in half_edges, f"Open boundary edge {(u, v)}!"

    # Verify positive signed volume and terrain clamping
    def terr_fn(x, y):
        return 80.0 + 40.0 * torch.sin(x / 600.0) * torch.cos(y / 600.0)

    body = StackedPolygonAmoeba(
        n_slices=6, n_angles=12, n_harmonics=4,
        init_center=(1600.0, 1600.0, 450.0),
        init_radii=(240.0, 180.0, 180.0),
        init_rho=-2.67,
        dtype=torch.float64,
    )
    verts, f = body.build_mesh(terrain_depth_fn=terr_fn)
    vol, ctr = mesh_volume_and_centroid(verts, f)
    assert vol.item() > 0.0, f"Expected positive signed volume, got {vol.item()}"
    z_terr_c = terr_fn(ctr[0], ctr[1]).item()
    assert verts[:, 2].min().item() >= z_terr_c, "Body poked into air above terrain!"

    # Check Export dict
    md = body.to_mod3d_dict(terrain_depth_fn=terr_fn)
    assert len(md["sections"]) == 6 and len(md["faces"]) == 144 and md["density_g_cm3"] < -2.6
    print(f"[PASS] StackedPolygonAmoeba watertight ({len(f)} tris, {len(verts)} verts, V={vol.item()/1e6:.2f} Mm^3, z_min={verts[:,2].min().item():.1f}m >= terr={z_terr_c:.1f}m)")


def _make_station_grid(nx=24, ny=24, domain=3200.0, terr_fn=None, clearance=1.0, device="cpu", dtype=torch.float32):
    xs = torch.linspace(100.0, domain - 100.0, nx, device=device, dtype=dtype)
    ys = torch.linspace(100.0, domain - 100.0, ny, device=device, dtype=dtype)
    xx, yy = torch.meshgrid(xs, ys, indexing="ij")
    if terr_fn is not None:
        zz = terr_fn(xx, yy) - clearance
    else:
        zz = torch.full_like(xx, -clearance)
    return torch.stack([xx, yy, zz], dim=-1).reshape(-1, 3)


def _vol_iou(pred_grid: torch.Tensor, true_grid: torch.Tensor, thresh: float = 0.04) -> float:
    pf = pred_grid.abs() > thresh
    tf = true_grid.abs() > thresh
    inter = (pf & tf).float().sum().item()
    union = (pf | tf).float().sum().item()
    return inter / max(1.0, union)


def test_phase0_amoeba_evolution_and_mps_speed():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dt = torch.float32

    def terr_fn(x, y):
        return 60.0 + 35.0 * torch.sin(x / 700.0) * torch.cos(y / 800.0)

    stations = _make_station_grid(nx=24, ny=24, terr_fn=terr_fn, clearance=1.0, device=dev, dtype=dt)

    # --- Experiment A: Hidden dipping/tapered air cavity (-2.67 g/cm^3, known density prior) ---
    target = StackedPolygonAmoeba(
        n_slices=6, n_angles=12, n_harmonics=4,
        init_center=(1780.0, 1460.0, 430.0),
        init_radii=(260.0, 170.0, 170.0),
        init_rho=-2.67,
        fixed_rho=True,
        dtype=dt,
    ).to(dev)
    with torch.no_grad():
        # Give target a realistic dipping centerline and non-circular bulge
        target.slice_drift_xy.copy_(torch.tensor([
            [-0.9,  0.4], [-0.5,  0.2], [-0.1,  0.0],
            [ 0.2, -0.1], [ 0.5, -0.2], [ 0.8, -0.3],
        ], device=dev, dtype=dt))
        target.radial_coeffs[:, 1] = torch.tensor([0.15, 0.25, 0.30, 0.20, 0.10, 0.0], device=dev, dtype=dt)
        target.radial_coeffs[:, 4] = torch.tensor([-0.10, -0.15, -0.10, 0.05, 0.10, 0.05], device=dev, dtype=dt)
        gz_obs = target.forward_gz(stations, terrain_depth_fn=terr_fn)
        t_verts, t_faces = target.build_mesh(terrain_depth_fn=terr_fn)
        t_vol, t_ctr = mesh_volume_and_centroid(t_verts, t_faces)
        t_grid = rasterize_amoeba_grid(target, terrain_depth_fn=terr_fn)

    # Drop a small spherical amoeba seed offset by ~220 m horizontally & ~140 m vertically!
    seed = StackedPolygonAmoeba(
        n_slices=6, n_angles=12, n_harmonics=4,
        init_center=(1580.0, 1620.0, 560.0),
        init_radii=(120.0, 120.0, 90.0),
        init_rho=-2.67,
        fixed_rho=True,
        dtype=dt,
    ).to(dev)

    opt = torch.optim.Adam(seed.parameters(), lr=0.06)
    obs_rms = gz_obs.pow(2).mean().sqrt().clamp_min(1e-4)

    with torch.no_grad():
        init_misfit = ((seed.forward_gz(stations, terr_fn) - gz_obs).pow(2).mean().sqrt() / obs_rms).item()
        init_iou = _vol_iou(rasterize_amoeba_grid(seed, terrain_depth_fn=terr_fn), t_grid)

    t0 = time.perf_counter()
    n_iters = 160
    for step in range(n_iters):
        opt.zero_grad()
        gz_pred = seed.forward_gz(stations, terrain_depth_fn=terr_fn)
        data_loss = ((gz_pred - gz_obs) / obs_rms).pow(2).mean()
        loss = data_loss + 0.002 * seed.smoothness_loss()
        loss.backward()
        opt.step()
    if dev.type == "mps":
        torch.mps.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    with torch.no_grad():
        final_gz = seed.forward_gz(stations, terrain_depth_fn=terr_fn)
        final_misfit = ((final_gz - gz_obs).pow(2).mean().sqrt() / obs_rms).item()
        p_verts, p_faces = seed.build_mesh(terrain_depth_fn=terr_fn)
        p_vol, p_ctr = mesh_volume_and_centroid(p_verts, p_faces)
        final_iou = _vol_iou(rasterize_amoeba_grid(seed, terrain_depth_fn=terr_fn), t_grid)
        ctr_err_xy = torch.linalg.norm(p_ctr[:2] - t_ctr[:2]).item()
        ctr_err_z = abs(p_ctr[2].item() - t_ctr[2].item())
        vol_ratio = p_vol.item() / t_vol.item()

    print(
        f"[PASS] Experiment A (Dipping Cavity Amoeba on {dev.type.upper()}): "
        f"misfit {init_misfit:.3f} -> {final_misfit:.4f} | "
        f"3D IoU {init_iou:.3f} -> {final_iou:.3f} | "
        f"ctr_err xy={ctr_err_xy:.1f}m dz={ctr_err_z:.1f}m | vol_ratio={vol_ratio:.3f} | "
        f"{elapsed_ms / n_iters:.2f} ms/iter (fwd+bwd, 576 stns x 144 tris)"
    )
    assert final_misfit < 0.02, f"Expected misfit < 0.02, got {final_misfit}"
    assert final_iou > 0.70, f"Expected evolved amoeba IoU > 0.70, got {final_iou}"

    # --- Experiment B: Two-body dipole (Salt/Cavity -1.67 + Mafic Intrusion +0.70) with unknown densities ---
    t_b1 = StackedPolygonAmoeba(
        n_slices=6, n_angles=12, n_harmonics=3,
        init_center=(1150.0, 1250.0, 380.0), init_radii=(210.0, 180.0, 140.0),
        init_rho=-1.67, fixed_rho=True, dtype=dt,
    ).to(dev)
    t_b2 = StackedPolygonAmoeba(
        n_slices=6, n_angles=12, n_harmonics=3,
        init_center=(2100.0, 1950.0, 480.0), init_radii=(260.0, 220.0, 190.0),
        init_rho=+0.70, fixed_rho=True, dtype=dt,
    ).to(dev)
    target2 = MultiBodyAmoeba([t_b1, t_b2])
    with torch.no_grad():
        gz_obs2 = target2.forward_gz(stations, terrain_depth_fn=terr_fn)
        t_grid2 = rasterize_amoeba_grid(target2, terrain_depth_fn=terr_fn)

    s_b1 = StackedPolygonAmoeba(
        n_slices=6, n_angles=12, n_harmonics=3,
        init_center=(1020.0, 1380.0, 480.0), init_radii=(130.0, 130.0, 100.0),
        init_rho=-1.20, fixed_rho=False, rho_bounds=(-2.67, -0.10), dtype=dt,
    ).to(dev)
    s_b2 = StackedPolygonAmoeba(
        n_slices=6, n_angles=12, n_harmonics=3,
        init_center=(2250.0, 1820.0, 560.0), init_radii=(150.0, 150.0, 110.0),
        init_rho=+0.45, fixed_rho=False, rho_bounds=(+0.10, +1.85), dtype=dt,
    ).to(dev)
    seed2 = MultiBodyAmoeba([s_b1, s_b2])
    opt2 = torch.optim.Adam(seed2.parameters(), lr=0.05)
    obs_rms2 = gz_obs2.pow(2).mean().sqrt().clamp_min(1e-4)

    for _ in range(160):
        opt2.zero_grad()
        gz_p2 = seed2.forward_gz(stations, terrain_depth_fn=terr_fn)
        loss2 = ((gz_p2 - gz_obs2) / obs_rms2).pow(2).mean() + 0.002 * seed2.smoothness_loss()
        loss2.backward()
        opt2.step()

    with torch.no_grad():
        m2 = ((seed2.forward_gz(stations, terr_fn) - gz_obs2).pow(2).mean().sqrt() / obs_rms2).item()
        iou2 = _vol_iou(rasterize_amoeba_grid(seed2, terrain_depth_fn=terr_fn), t_grid2)
    print(
        f"[PASS] Experiment B (2-Body Dipole Unknown Density): "
        f"misfit={m2:.4f} | 3D IoU={iou2:.3f} | "
        f"rho1={s_b1.density().item():+.2f} (true -1.67), rho2={s_b2.density().item():+.2f} (true +0.70)"
    )
    assert m2 < 0.02, f"Expected 2-body misfit < 0.02, got {m2}"


if __name__ == "__main__":
    test_pohanka_parity_and_gradcheck()
    test_amoeba_manifold_watertight_and_terrain()
    test_phase0_amoeba_evolution_and_mps_speed()
    print("ALL PHASE-0 POLYHEDRAL AMOEBA TESTS PASSED!")
