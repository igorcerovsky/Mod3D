"""CPU-only verification suite for v13 analytical Pohanka FTG physics & C++ pfld parity."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import torch

_PYTHON_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_ROOT = os.path.dirname(os.path.dirname(_PYTHON_DIR))
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from forward import prism_gz
from v13.pohanka import (
    FTG_COMPONENT_NAMES,
    TerrainPohankaFTGOperator,
    _pohanka_plane_quadrant_symmetry,
    apply_d4_ftg_tensor,
    pohanka_facet_grad,
    pohanka_prism_grad,
    pohanka_prism_grad_independent,
    simulate_airborne_ftg_noise,
)


def test_pohanka_laplace_and_fd_prism_gz():
    """Verify exact Laplace tracelessness, singularity-free edges/corners, and prism_gz derivatives."""
    # Include general points plus face-aligned (x=-25), edge-aligned (x=-25, y=25), and center (0, 0)
    r_obs = np.array([
        [15.0, -35.0, -80.0],
        [120.0, 65.0, -50.0],
        [0.0, 0.0, -25.0],
        [-25.0, 0.0, -40.0],
        [-25.0, 25.0, -10.0],
        [-25.0, 25.0, -0.05],
    ], dtype=np.float64)
    gxx, gyy, gzz, gxy, gxz, gyz = pohanka_prism_grad(r_obs, -25.0, 25.0, -25.0, 25.0, 100.0, 150.0)
    for arr in (gxx, gyy, gzz, gxy, gxz, gyz):
        assert np.isfinite(arr).all(), "Non-finite Pohanka value near prism edge/corner"
    trace_err = float(np.max(np.abs(gxx + gyy + gzz)))
    assert trace_err < 1e-11, f"Laplace trace violation: {trace_err:.2e} E"

    h = 1e-4
    def _eval_gz_eotvos_m(pts):
        return prism_gz(-25.0 - pts[:, 0], 25.0 - pts[:, 0],
                        -25.0 - pts[:, 1], 25.0 - pts[:, 1],
                        100.0 - pts[:, 2], 150.0 - pts[:, 2]) * 1e4

    fd_gzz = (_eval_gz_eotvos_m(r_obs + [0, 0, h]) - _eval_gz_eotvos_m(r_obs - [0, 0, h])) / (2.0 * h)
    fd_gxz = (_eval_gz_eotvos_m(r_obs + [h, 0, 0]) - _eval_gz_eotvos_m(r_obs - [h, 0, 0])) / (2.0 * h)
    fd_gyz = (_eval_gz_eotvos_m(r_obs + [0, h, 0]) - _eval_gz_eotvos_m(r_obs - [0, h, 0])) / (2.0 * h)
    err_zz = float(np.max(np.abs(gzz - fd_gzz)))
    err_xz = float(np.max(np.abs(gxz - fd_gxz)))
    err_yz = float(np.max(np.abs(gyz - fd_gyz)))
    assert max(err_zz, err_xz, err_yz) < 1e-6, f"FD mismatch: zz={err_zz:.2e}, xz={err_xz:.2e}, yz={err_yz:.2e}"
    print(f"[PASS] Pohanka Laplace trace={trace_err:.2e} E | FD prism_gz max err={max(err_zz, err_xz, err_yz):.2e} E")


def test_pohanka_scale_invariance():
    """Verify gravity gradients in Eotvos are strictly length-scale invariant (G * rho ~ L^0)."""
    r0 = np.array([[37.0, -61.0, -80.0], [110.0, 45.0, -40.0]], dtype=np.float64)
    base = pohanka_prism_grad_independent(r0, -25.0, 25.0, -25.0, 25.0, 50.0, 100.0)
    for scale in (0.2, 10.0):
        scaled = pohanka_prism_grad_independent(
            r0 * scale, -25.0 * scale, 25.0 * scale, -25.0 * scale, 25.0 * scale, 50.0 * scale, 100.0 * scale,
        )
        diff = float(np.max(np.abs(scaled - base)))
        assert diff < 1e-11, f"Scale invariance broken at {scale}x: max diff={diff:.2e} E"
    print("[PASS] Pohanka FTG dimensional length-scale invariance (0.2x / 1x / 10x) verified (<1e-11 E)")


def test_pohanka_quadrant_symmetry_exact():
    """Verify 4-quadrant symmetry kernel builder matches full brute-force Pohanka on all 5 components."""
    nx, ny = 10, 8
    dx, dy, dz, w1 = 50.0, 40.0, 60.0, 75.0
    fast = _pohanka_plane_quadrant_symmetry(nx, ny, dx, dy, dz, w1)

    di = np.arange(-(nx - 1), nx, dtype=np.float64) * dx
    dj = np.arange(-(ny - 1), ny, dtype=np.float64) * dy
    xg, yg = np.meshgrid(di, dj, indexing="ij")
    r_full = np.stack([xg, yg, np.full_like(xg, -w1)], axis=-1)
    ref = pohanka_prism_grad_independent(r_full, -0.5 * dx, 0.5 * dx, -0.5 * dy, 0.5 * dy, 0.0, dz)
    max_err = float(np.max(np.abs(fast - ref)))
    assert max_err < 1e-12, f"Quadrant symmetry error: {max_err:.2e} E"
    print(f"[PASS] 4-quadrant Pohanka kernel builder exact match (max err={max_err:.2e} E)")


def test_terrain_pohanka_ftg_matches_brute_force():
    """Verify TerrainPohankaFTGOperator matches brute-force 6-face Pohanka summation on draped terrain."""
    nx, ny, nz = 14, 14, 10
    dx, dy, dz = 50.0, 50.0, 50.0
    op = TerrainPohankaFTGOperator(nx, ny, nz, dx, dy, dz, h_min=-150.0, h_max=150.0, step=dz / 4.0)

    rng = np.random.default_rng(42)
    rho = np.zeros((nz, nx, ny), dtype=np.float32)
    rho[3:6, 4:8, 5:9] = 0.85
    rho[2:5, 8:11, 3:6] = -1.20
    # Smooth terrain in [0, 100] m and airborne drape 60..90 m above terrain
    ix = np.arange(nx)[:, None]
    iy = np.arange(ny)[None, :]
    terr = 50.0 * (1.0 + 0.5 * np.sin(ix / 2.5) * np.cos(iy / 3.0))
    z_obs = (terr - (75.0 + 15.0 * np.cos(ix / 3.0))).astype(np.float32)

    # 1. Exact on-level check (all stations on integer level -> zero vertical interpolation error)
    z_flat = np.full((nx, ny), op.h0 + 4 * op.step, dtype=np.float32)
    fft_flat = op.forward_numpy(rho, z_flat)

    # 2. Draped terrain check
    fft_drape = op.forward_numpy(rho, z_obs)

    # Brute-force Pohanka sum over every non-zero voxel
    obs_x = (np.arange(nx) + 0.5) * dx
    obs_y = (np.arange(ny) + 0.5) * dy
    ox, oy = np.meshgrid(obs_x, obs_y, indexing="ij")
    r_flat = np.stack([ox, oy, z_flat.astype(np.float64)], axis=-1)
    r_drape = np.stack([ox, oy, z_obs.astype(np.float64)], axis=-1)

    bf_flat = np.zeros((5, nx, ny), dtype=np.float64)
    bf_drape = np.zeros((5, nx, ny), dtype=np.float64)
    nz_idx, nx_idx, ny_idx = np.nonzero(rho)
    for k, i, j in zip(nz_idx, nx_idx, ny_idx):
        val = float(rho[k, i, j])
        bf_flat += val * pohanka_prism_grad_independent(
            r_flat, i * dx, (i + 1) * dx, j * dy, (j + 1) * dy, k * dz, (k + 1) * dz,
        )
        bf_drape += val * pohanka_prism_grad_independent(
            r_drape, i * dx, (i + 1) * dx, j * dy, (j + 1) * dy, k * dz, (k + 1) * dz,
        )

    rel_flat = [float(np.linalg.norm(fft_flat[c] - bf_flat[c]) / np.linalg.norm(bf_flat[c])) for c in range(5)]
    rel_drape = [float(np.linalg.norm(fft_drape[c] - bf_drape[c]) / np.linalg.norm(bf_drape[c])) for c in range(5)]
    assert max(rel_flat) < 1e-5, f"On-level FFT vs brute force mismatch: {rel_flat}"
    assert max(rel_drape) < 5e-3, f"Draped FFT (step=dz/4) vs brute force mismatch: {rel_drape}"

    # Finer step=dz/8 matches TerrainGravityOperator vertical resolution (<0.1% on draped 1/r^3 field)
    op_fine = TerrainPohankaFTGOperator(nx, ny, nz, dx, dy, dz, h_min=-150.0, h_max=150.0, step=dz / 8.0)
    fft_fine = op_fine.forward_numpy(rho, z_obs)
    rel_fine = [float(np.linalg.norm(fft_fine[c] - bf_drape[c]) / np.linalg.norm(bf_drape[c])) for c in range(5)]
    assert max(rel_fine) < 1e-3, f"Draped FFT (step=dz/8) vs brute force mismatch: {rel_fine}"
    print(
        f"[PASS] TerrainPohankaFTGOperator parity: on-level={max(rel_flat):.2e}, "
        f"draped(dz/4)={max(rel_drape):.4f}, draped(dz/8)={max(rel_fine):.5f}"
    )


def test_terrain_pohanka_autograd_adjoint():
    """Verify exact PyTorch autograd through TerrainPohankaFTGOperator."""
    nx, ny, nz = 10, 10, 8
    op = TerrainPohankaFTGOperator(nx, ny, nz, 50.0, 50.0, 50.0, h_min=-120.0, h_max=100.0, step=12.5)
    torch.manual_seed(7)
    rho = torch.randn(2, 1, nz, nx, ny, requires_grad=True)
    z_obs = -60.0 + 30.0 * torch.rand(2, nx, ny)
    w = torch.randn(2, 5, nx, ny)

    ftg = op(rho, z_obs)
    assert ftg.shape == (2, 5, nx, ny)
    loss = (ftg * w).sum()
    loss.backward()
    grad = rho.grad.detach().clone()

    drho = torch.randn_like(rho)
    eps = 1e-3
    with torch.no_grad():
        lp = (op(rho + eps * drho, z_obs) * w).sum().item()
        lm = (op(rho - eps * drho, z_obs) * w).sum().item()
    fd_dir = (lp - lm) / (2.0 * eps)
    ag_dir = float((grad * drho).sum().item())
    rel_err = abs(fd_dir - ag_dir) / (abs(fd_dir) + 1e-6)
    assert rel_err < 5e-4, f"Autograd directional mismatch: fd={fd_dir:.4f} vs ag={ag_dir:.4f} (rel={rel_err:.2e})"
    print(f"[PASS] TerrainPohankaFTGOperator autograd adjoint check (rel err={rel_err:.2e})")


def test_d4_ftg_tensor_equivariance():
    """Verify apply_d4_ftg_tensor matches forward evaluation of rotated/flipped 3D volumes across all 8 D4 ops."""
    nx, ny, nz = 12, 12, 8
    op = TerrainPohankaFTGOperator(nx, ny, nz, 50.0, 50.0, 50.0, h_min=-120.0, h_max=100.0, step=12.5)
    torch.manual_seed(13)
    # Strongly asymmetric 3D density & draped observation surface
    rho = torch.zeros(1, 1, nz, nx, ny)
    rho[0, 0, 2:5, 2:5, 3:7] = 1.15
    rho[0, 0, 3:7, 7:10, 2:4] = -0.90
    rho[0, 0, 4:6, 5:8, 8:10] = 0.65
    z_obs = -55.0 + 25.0 * torch.rand(1, nx, ny)

    ftg_orig = op(rho, z_obs)
    worst = 0.0
    for k in range(4):
        for flip in (False, True):
            r_aug = rho
            z_aug = z_obs
            if k:
                r_aug = torch.rot90(r_aug, k, dims=(-2, -1))
                z_aug = torch.rot90(z_aug, k, dims=(-2, -1))
            if flip:
                r_aug = torch.flip(r_aug, dims=(-1,))
                z_aug = torch.flip(z_aug, dims=(-1,))
            ftg_fwd = op(r_aug, z_aug)
            ftg_trf = apply_d4_ftg_tensor(ftg_orig, k=k, flip=flip)
            err = float((ftg_fwd - ftg_trf).abs().max().item())
            worst = max(worst, err)
            assert err < 2e-4, f"D4 equivariance failed for k={k}, flip={flip}: max err={err:.2e} E"

    # Also verify realistic airborne noise generator
    noisy = simulate_airborne_ftg_noise(ftg_orig, noise_e_range=(2.0, 5.0), line_drift_prob=1.0, seed=99)
    assert noisy.shape == ftg_orig.shape and torch.isfinite(noisy).all()
    rms_n = float((noisy - ftg_orig).pow(2).mean().sqrt().item())
    assert 1.0 < rms_n < 10.0, f"Unexpected FTG noise RMS: {rms_n:.2f} E"
    print(f"[PASS] D4 rank-2 FTG equivariance across all 8 symmetries (max err={worst:.2e} E) & noise sim (RMS={rms_n:.2f} E)")


def test_cpp_pfld_fld_vlado_grd_parity():
    """Compile a minimal C++20 harness against pfld/include/pfld/facet.hpp and assert bit-level parity."""
    xcrun = shutil.which("xcrun")
    cxx = shutil.which("clang++") or shutil.which("g++")
    pfld_inc = os.path.join(_REPO_ROOT, "pfld", "include")
    units_inc = os.path.join(_REPO_ROOT, "units", "include")
    if not (xcrun or cxx) or not os.path.exists(os.path.join(pfld_inc, "pfld", "facet.hpp")):
        print("[SKIP] C++ compiler or pfld/include/pfld/facet.hpp not available")
        return
    cxx_cmd = [xcrun, "clang++"] if xcrun else [cxx]
    xcode_sdk = "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk"
    if os.path.isdir(xcode_sdk):
        cxx_cmd = cxx_cmd + ["-isysroot", xcode_sdk]

    cpp_src = r"""
#include <iomanip>
#include <iostream>
#include <vector>
#include "pfld/facet.hpp"

int main() {
    using point = pfld::Point3D<double>;
    // 1. Arbitrary tilted triangular facet
    std::vector<point> tri = {
        point(10.0, -20.0, 85.0),
        point(65.0,  15.0, 110.0),
        point(25.0,  55.0, 130.0)
    };
    pfld::Facet<double> f_tri(tri, true);

    // 2. Full 6-face rectangular prism [-25, 25] x [-25, 25] x [100, 150]
    double x1 = -25.0, x2 = 25.0, y1 = -25.0, y2 = 25.0, z1 = 100.0, z2 = 150.0;
    point ctr(0.5*(x1+x2), 0.5*(y1+y2), 0.5*(z1+z2));
    std::vector<std::vector<point>> raw_faces = {
        {point(x1,y1,z1), point(x2,y1,z1), point(x2,y2,z1), point(x1,y2,z1)},
        {point(x1,y1,z2), point(x1,y2,z2), point(x2,y2,z2), point(x2,y1,z2)},
        {point(x1,y1,z1), point(x1,y2,z1), point(x1,y2,z2), point(x1,y1,z2)},
        {point(x2,y1,z1), point(x2,y1,z2), point(x2,y2,z2), point(x2,y2,z1)},
        {point(x1,y1,z1), point(x1,y1,z2), point(x2,y1,z2), point(x2,y1,z1)},
        {point(x1,y2,z1), point(x2,y2,z1), point(x2,y2,z2), point(x1,y2,z2)},
    };
    std::vector<pfld::Facet<double>> box;
    for (auto pts : raw_faces) {
        point n = (pts[0] - pts[1]).cross(pts[1] - pts[2]);
        point fc = (pts[0] + pts[1] + pts[2] + pts[3]) * 0.25 - ctr;
        if (n * fc < 0.0) std::reverse(pts.begin(), pts.end());
        box.emplace_back(pts, true);
    }

    std::vector<point> obs_pts = {
        point(15.0, -35.0, -80.0),
        point(0.0,   0.0,  -25.0),
        point(-25.0, 25.0, -10.0),
        point(95.0,  42.0, -60.0),
    };

    std::cout << std::setprecision(17);
    std::cout << "{\"tri\":[";
    for (size_t i = 0; i < obs_pts.size(); ++i) {
        double gxx=0, gyy=0, gzz=0, gxy=0, gxz=0, gyz=0;
        // refDensity=0, densityOpos=0, density=1000 kg/m^3 (= 1 g/cm^3); output SI s^-2 * 1e9 = Eotvos
        f_tri.FldVladoGrd(obs_pts[i], 0.0, gxx, gyy, gzz, gxy, gxz, gyz, 0.0, 1000.0);
        if (i) std::cout << ",";
        std::cout << "[" << gxx*1e9 << "," << gyy*1e9 << "," << gzz*1e9 << ","
                  << gxy*1e9 << "," << gxz*1e9 << "," << gyz*1e9 << "]";
    }
    std::cout << "],\"box\":[";
    for (size_t i = 0; i < obs_pts.size(); ++i) {
        double sxx=0, syy=0, szz=0, sxy=0, sxz=0, syz=0;
        for (const auto& f : box) {
            double gxx=0, gyy=0, gzz=0, gxy=0, gxz=0, gyz=0;
            f.FldVladoGrd(obs_pts[i], 0.0, gxx, gyy, gzz, gxy, gxz, gyz, 0.0, 1000.0);
            sxx += gxx; syy += gyy; szz += gzz; sxy += gxy; sxz += gxz; syz += gyz;
        }
        if (i) std::cout << ",";
        std::cout << "[" << sxx*1e9 << "," << syy*1e9 << "," << szz*1e9 << ","
                  << sxy*1e9 << "," << sxz*1e9 << "," << syz*1e9 << "]";
    }
    std::cout << "]}\n";
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="v13_pfld_parity_") as tmp:
        src_p = os.path.join(tmp, "check.cpp")
        bin_p = os.path.join(tmp, "check")
        with open(src_p, "w") as f:
            f.write(cpp_src)
        comp = subprocess.run(
            cxx_cmd + ["-std=c++20", "-O2", f"-I{pfld_inc}", f"-I{units_inc}", src_p, "-o", bin_p],
            capture_output=True, text=True,
        )
        assert comp.returncode == 0, f"C++ compile failed:\n{comp.stderr}"
        res = subprocess.run([bin_p], check=True, capture_output=True, text=True)
        cpp_out = json.loads(res.stdout)

    obs = np.array([
        [15.0, -35.0, -80.0],
        [0.0, 0.0, -25.0],
        [-25.0, 25.0, -10.0],
        [95.0, 42.0, -60.0],
    ], dtype=np.float64)
    tri = np.array([[10.0, -20.0, 85.0], [65.0, 15.0, 110.0], [25.0, 55.0, 130.0]], dtype=np.float64)
    py_tri = np.stack(pohanka_facet_grad(obs, tri), axis=-1)
    py_box = np.stack(pohanka_prism_grad(obs, -25.0, 25.0, -25.0, 25.0, 100.0, 150.0), axis=-1)

    # pfld::constants::G = 6.6738480e-11 (CODATA 2010) vs .inv/python CODATA 2018 6.67430e-11 (0.0068% ratio)
    g_ratio = 6.67430e-11 / 6.6738480e-11
    cpp_tri = np.asarray(cpp_out["tri"], dtype=np.float64) * g_ratio
    cpp_box = np.asarray(cpp_out["box"], dtype=np.float64) * g_ratio
    err_tri = float(np.max(np.abs(py_tri - cpp_tri)))
    err_box = float(np.max(np.abs(py_box - cpp_box)))
    assert err_tri < 1e-11, f"C++ pfld tilted-facet parity mismatch: {err_tri:.2e} E"
    assert err_box < 1e-11, f"C++ pfld 6-face prism parity mismatch: {err_box:.2e} E"
    print(f"[PASS] C++ pfld::Facet::FldVladoGrd parity: tilted facet={err_tri:.2e} E, 6-face prism={err_box:.2e} E")


if __name__ == "__main__":
    test_pohanka_laplace_and_fd_prism_gz()
    test_pohanka_scale_invariance()
    test_pohanka_quadrant_symmetry_exact()
    test_terrain_pohanka_ftg_matches_brute_force()
    test_terrain_pohanka_autograd_adjoint()
    test_d4_ftg_tensor_equivariance()
    test_cpp_pfld_fld_vlado_grd_parity()
    print("ALL v13 POHANKA FTG TESTS PASSED!")
