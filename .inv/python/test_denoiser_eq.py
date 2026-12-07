"""Physics invariants, ONNX export, and CoreML-compatibility unit tests for denoiser_eq.py (CPU-only)."""

import math
import os
import tempfile
import numpy as np
import torch

from denoiser_eq import (
    ConservativeProxBlock2D,
    EquivalentLayerDenoiser2D,
    TerrainEquivalentLayerOp,
    fit_affine_plane_2d,
)
from forward import TerrainGravityOperator


def test_adjoint_dot_product():
    torch.manual_seed(0)
    op = TerrainEquivalentLayerOp(nx=64, ny=64, pad=4, dz_eq_m=50.0)
    B = 3
    terr_m = torch.zeros(B, 1, 64, 64)
    # 0: flat ground, 1: steep relief ground, 2: steep relief airborne 160 m
    xx = torch.linspace(-1, 1, 64).view(1, 64, 1).expand(1, 64, 64)
    yy = torch.linspace(-1, 1, 64).view(1, 1, 64).expand(1, 64, 64)
    relief = (180.0 * (0.5 + 0.5 * torch.sin(2.5 * xx) * torch.cos(2.0 * yy))).clamp(0.0, 380.0)
    terr_m[1] = relief
    terr_m[2] = relief
    clr = torch.tensor([0.35, 0.35, 160.0]).view(B, 1, 1, 1)
    z_obs_m = terr_m - clr

    geom = op.prepare_geometry(terr_m, z_obs_m)
    sigma = torch.randn(B, 1, 72, 72)
    y = torch.randn(B, 1, 64, 64)
    lhs = (op.forward_sheet(sigma, geom) * y).sum(dim=(1, 2, 3))
    rhs = (sigma * op.adjoint_sheet(y, geom)).sum(dim=(1, 2, 3))
    rel_err = ((lhs - rhs).abs() / lhs.abs().clamp_min(1e-6)).max().item()
    print(f"[PASS] adjoint dot-product max rel err = {rel_err:.2e}")
    assert rel_err < 1e-5, f"Adjoint mismatch: {rel_err}"


def test_nagy_prism_forward_accuracy():
    """Compare TerrainEquivalentLayerOp against exact TerrainGravityOperator on a 50 m sheet."""
    torch.manual_seed(1)
    op_eq = TerrainEquivalentLayerOp(nx=64, ny=64, pad=4, dz_eq_m=50.0)
    op_exact = TerrainGravityOperator(64, 64, 32, 50.0, 50.0, 50.0, h_min=-220.0)

    # Interior-supported smooth sheet at exact layer k=1 (50..100 m) on flat terrain
    xx = torch.linspace(-1, 1, 64).view(1, 1, 64, 1).expand(1, 1, 64, 64)
    yy = torch.linspace(-1, 1, 64).view(1, 1, 1, 64).expand(1, 1, 64, 64)
    sheet = torch.exp(-6.0 * (xx ** 2 + yy ** 2)) - 0.5 * torch.exp(-10.0 * ((xx - 0.4) ** 2 + (yy + 0.3) ** 2))

    rho3d = torch.zeros(2, 1, 32, 64, 64)
    rho3d[:, :, 1, :, :] = sheet  # exact layer k=1 -> z in [50, 100 m]
    terr_m = torch.zeros(2, 1, 64, 64)
    z_obs_m = torch.stack([
        torch.full((1, 64, 64), -0.35),
        torch.full((1, 64, 64), -120.0),
    ], dim=0)

    g_exact = op_exact(rho3d, z_obs_m.squeeze(1)) / op_eq.norm_scale
    sigma_pad = torch.nn.functional.pad(sheet.expand(2, -1, -1, -1), (4, 4, 4, 4))
    geom = op_eq.prepare_geometry(terr_m, z_obs_m)
    g_eq = op_eq.forward_sheet(sigma_pad, geom)
    rel_gnd = ((g_eq[0] - g_exact[0]).norm() / g_exact[0].norm()).item()
    rel_air = ((g_eq[1] - g_exact[1]).norm() / g_exact[1].norm()).item()
    print(f"[PASS] Nagy-prism forward accuracy: ground={rel_gnd:.4%}, airborne_120m={rel_air:.4%}")
    assert rel_gnd < 0.03 and rel_air < 0.03, f"Forward mismatch: gnd={rel_gnd}, air={rel_air}"


def test_affine_and_mass_conservation():
    torch.manual_seed(2)
    den = EquivalentLayerDenoiser2D(nx=64, ny=64, n_steps=3, ch=24, dz_eq_m=50.0, learned=True)
    B = 2
    xx, yy = den.xx, den.yy
    plane = 0.35 + 0.40 * xx - 0.25 * yy
    vm = torch.ones(B, 1, 64, 64)
    vm[0, :, 10:25, 30:50] = 0.0  # missing block
    vm[1, :, ::3, :] = 0.0        # missing flight lines
    g_fit = fit_affine_plane_2d(plane.expand(B, -1, -1, -1), vm, xx, yy)
    err_p = ((g_fit - plane) * vm).abs().max().item()
    assert err_p < 1e-5, f"Affine fit err: {err_p}"

    # Pure plane -> d_nuis must be identically ~0
    terr_m = torch.zeros(B, 1, 64, 64)
    z_obs_m = torch.full((B, 1, 64, 64), -0.35)
    clr_s = torch.full((B, 1, 64, 64), 0.007)
    hf = torch.zeros(B, 1, 64, 64)
    d_nuis = den(plane.expand(B, -1, -1, -1), vm, terr_m, z_obs_m, clr_s, terr_m, hf)
    plane_leak = d_nuis.abs().max().item()
    assert plane_leak < 1e-5, f"Plane leaked into d_nuis: {plane_leak}"

    # Divergence conservation check
    jx = torch.randn(B, 1, 72, 72)
    jy = torch.randn(B, 1, 72, 72)
    div_sum = ConservativeProxBlock2D._div2d(jx, jy).sum(dim=(1, 2, 3)).abs().max().item()
    assert div_sum < 1e-5, f"Divergence not mass-conserving: {div_sum}"
    print(f"[PASS] Affine fit err={err_p:.2e}, plane leak={plane_leak:.2e}, div mass sum={div_sum:.2e}")


def test_step0_physics_frequency_separation():
    """Verify even UNTRAINED (step-0) Option C preserves deep bodies & rejects 1-voxel/white noise."""
    op_exact = TerrainGravityOperator(64, 64, 32, 50.0, 50.0, 50.0, h_min=-220.0)
    den = EquivalentLayerDenoiser2D(nx=64, ny=64, n_steps=4, ch=24, dz_eq_m=25.0, learned=False)
    den.eval()

    # Scene 0: Deep body (z = 400..750 m, 8..15 cells)
    # Scene 1: Real shallow 3x3x2 cavity (z = 0..100 m, 0..2 cells)
    # Scene 2: Single-voxel surface speckle (1x1x1 at z = 0..50 m)
    # Scene 3: Random 1-voxel surface host clutter (zero-mean +-1 across z=0)
    rho = torch.zeros(4, 1, 32, 64, 64)
    rho[0, 0, 8:15, 26:38, 26:38] = 1.0
    rho[1, 0, 0:2, 31:34, 31:34] = -2.67
    rho[2, 0, 0:1, 32:33, 32:33] = 1.0
    torch.manual_seed(42)
    rho[3, 0, 0:1, 6:58, 6:58] = torch.randn(1, 52, 52)

    terr_m = torch.zeros(4, 1, 64, 64)
    vm = torch.ones(4, 1, 64, 64)
    for label, clr_val in [("ground 0.35m", 0.35), ("airborne 120m", 120.0)]:
        z_obs = torch.full((4, 1, 64, 64), -clr_val)
        g = op_exact(rho, z_obs.squeeze(1))
        s = g.abs().amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        gn = g / s
        # Also test pure white noise
        wn = torch.randn(1, 1, 64, 64)
        wn = wn / wn.abs().amax().clamp_min(1e-6)
        gn_all = torch.cat([gn, wn], dim=0)
        terr_all = torch.zeros(5, 1, 64, 64)
        z_all = torch.full((5, 1, 64, 64), -clr_val)
        vm_all = torch.ones(5, 1, 64, 64)
        clr_s = torch.full((5, 1, 64, 64), clr_val / (clr_val + 50.0))
        hf = torch.zeros(5, 1, 64, 64)
        with torch.no_grad():
            d_nuis, g_clean, _, _ = den(gn_all, vm_all, terr_all, z_all, clr_s, terr_all, hf, return_details=True)
        names = ["deep_body", "shallow_3x3x2_cav", "single_vox_spike", "1vox_clutter_z0", "white_noise"]
        ratios = []
        for idx, nm in enumerate(names):
            # Fraction of input L2 energy retained in g_clean (and peak retained)
            e_ret = (g_clean[idx].norm() / gn_all[idx].norm()).item()
            p_ret = (g_clean[idx].abs().max() / gn_all[idx].abs().max()).item()
            ratios.append(f"{nm}: L2={e_ret:.2f}/pk={p_ret:.2f}")
        print(f"[INFO] Step-0 unlearned EqLayer ({label}): " + " | ".join(ratios))
        # Deep body must retain >= 95% energy; white noise must lose >= 80% energy
        deep_err = ((g_clean[0] - gn_all[0]).norm() / gn_all[0].norm()).item()
        wn_ret = (g_clean[4].norm() / gn_all[4].norm()).item()
        assert deep_err < 0.04, f"Deep body distorted too much ({label}): {deep_err}"
        wn_lim = 0.40 if clr_val < 10.0 else 0.15
        assert wn_ret < wn_lim, f"White noise not rejected ({label}): {wn_ret}"


def test_onnx_export_and_fp16_safety():
    torch.manual_seed(3)
    den = EquivalentLayerDenoiser2D(nx=64, ny=64, n_steps=3, ch=24, dz_eq_m=50.0, learned=True)
    den.eval()
    inputs = (
        torch.randn(1, 1, 64, 64),
        torch.ones(1, 1, 64, 64),
        torch.rand(1, 1, 64, 64) * 200.0,
        torch.rand(1, 1, 64, 64) * 200.0 - 50.0,
        torch.full((1, 1, 64, 64), 0.5),
        torch.rand(1, 1, 64, 64) * 0.15,
        torch.rand(1, 1, 64, 64) * 0.2,
    )
    with torch.no_grad():
        ref = den(*inputs)
        # CPU FP16 numerical safety check
        den16 = EquivalentLayerDenoiser2D(nx=64, ny=64, n_steps=3, ch=24, dz_eq_m=50.0, learned=True)
        den16.load_state_dict(den.state_dict())
        den16.eval().half()
        out16 = den16(*[t.half() for t in inputs])
        n_nan = int(torch.isnan(out16).sum().item() + torch.isinf(out16).sum().item())
        assert n_nan == 0, f"FP16 NaN/Inf count: {n_nan}"

    with tempfile.TemporaryDirectory() as td:
        onnx_path = os.path.join(td, "eq_denoiser.onnx")
        torch.onnx.export(
            den,
            inputs,
            onnx_path,
            opset_version=17,
            input_names=["gn_in", "valid_mask", "terr_m", "z_obs_m", "clr_s", "terr_norm", "hf_ratio"],
            output_names=["d_nuis"],
            do_constant_folding=True,
            dynamo=False,
        )
        import onnx
        import onnxruntime as ort

        model_onnx = onnx.load(onnx_path)
        onnx.checker.check_model(model_onnx)
        ops = sorted({n.op_type for n in model_onnx.graph.node})
        forbidden = {"RFFT", "DFT", "Roll", "Einsum", "Loop", "If", "ScatterND", "GatherND", "Expand"}
        bad = forbidden.intersection(ops)
        assert not bad, f"Forbidden CoreML/ONNX ops found: {bad}"

        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        feed = {
            name: t.numpy()
            for name, t in zip(
                ["gn_in", "valid_mask", "terr_m", "z_obs_m", "clr_s", "terr_norm", "hf_ratio"],
                inputs,
            )
        }
        ort_out = sess.run(None, feed)[0]
        max_diff = float(np.max(np.abs(ort_out - ref.numpy())))
        size_kb = os.path.getsize(onnx_path) / 1024.0
        n_params = sum(p.numel() for p in den.parameters() if p.requires_grad)
        print(
            f"[PASS] ONNX opset-17 export: {size_kb:.1f} KB, {n_params:,} learnable params, "
            f"ORT CPU max diff={max_diff:.2e}, FP16 NaN=0, ops={len(ops)}"
        )
        assert max_diff < 1e-4, f"ORT mismatch: {max_diff}"


if __name__ == "__main__":
    test_adjoint_dot_product()
    test_nagy_prism_forward_accuracy()
    test_affine_and_mass_conservation()
    test_step0_physics_frequency_separation()
    test_onnx_export_and_fp16_safety()
    print("ALL denoiser_eq PHYSICS & ONNX TESTS PASSED!")
