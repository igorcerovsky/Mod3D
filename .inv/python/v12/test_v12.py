"""Automated verification suite for v12 IoU-maximizing architecture, dataset & losses."""

import math
import os
import subprocess
import sys
import tempfile
import time
import numpy as np
import torch

_PYTHON_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from dataset import (
    ASPECT_MULTI,
    BodyTerrainDataset,
    CELL,
    CLEARANCE_AIRBORNE_V6,
    NX,
    NY,
    NZ,
    build_v7_input,
)
from export_onnx import export_checkpoint_to_onnx
from forward import TerrainGravityOperator
from losses import CompoundInversionLoss
from model_swin3d import create_model
from v12 import V12_SIZE_PRESETS


def _make_dummy_v7_input(b: int = 2, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    xx, yy = torch.meshgrid(
        torch.linspace(-1.0, 1.0, NX), torch.linspace(-1.0, 1.0, NY), indexing="ij"
    )
    obs = (1.2 * torch.exp(-6.0 * (xx ** 2 + yy ** 2))).view(1, 1, NX, NY).expand(b, 1, NX, NY).clone()
    obs = obs + 0.04 * torch.randn(obs.shape, generator=g)
    terr = (120.0 * (0.5 + 0.5 * torch.sin(2.0 * xx) * torch.cos(1.5 * yy))).unsqueeze(0).expand(b, NX, NY).clone()
    vm = torch.ones_like(obs)
    vm[:, :, 10:18, 20:28] = 0.0
    clr = torch.tensor([0.35 if i % 2 == 0 else 80.0 for i in range(b)], dtype=torch.float32)
    asp = torch.tensor([1.0 if i % 2 == 0 else 0.75 for i in range(b)], dtype=torch.float32)
    det = ["border_planar" if i % 2 == 0 else "raw" for i in range(b)]
    return build_v7_input(obs, terr, NZ * CELL, valid_mask=vm, aspect=asp, clearance=clr, detrend_modes=det)


def test_v12_presets_and_ablations():
    counts = {}
    for sz in ("slim", "base", "heavy"):
        m = create_model(NX, NY, NZ, variant="v12", model_size=sz)
        counts[sz] = sum(p.numel() for p in m.parameters())
    print(
        f"[PASS] v12 presets params: slim={counts['slim']/1e6:.2f}M, "
        f"base={counts['base']/1e6:.2f}M, heavy={counts['heavy']/1e6:.2f}M"
    )
    x = _make_dummy_v7_input(b=1, seed=3)
    for kw in (
        {"use_deriv_stem": False},
        {"use_stage2_pd2": False},
        {"use_amp_proj": False},
    ):
        m = create_model(NX, NY, NZ, variant="v12", model_size="slim", **kw).eval()
        with torch.no_grad():
            p, aux = m(x, return_aux=True)
            assert p.shape == (1, 1, NZ, NX, NY) and torch.isfinite(p).all()
            assert aux["is_v12"] is True
    print("[PASS] v12 ablation toggles (--no-deriv-stem, --no-stage2-pd2, --no-amp-proj) verified")


def test_v12_dataset_physical_resolvability():
    ds = BodyTerrainDataset(
        60, NX, NY, NZ, CELL, CELL, CELL, seed=1200, hard_prob=0.60, fault_prob=0.35,
        clearance_range=CLEARANCE_AIRBORNE_V6, aspect_ratios=ASPECT_MULTI,
        v6_mode=True, large_prob=0.22, ground_prob=0.67, v12_physics=True,
    )
    n_tot = 0
    min_rd = 99.0
    for idx in range(60):
        rho, uid, terr, clr, _, _, asp_idx = ds[idx]
        dz = CELL * ASPECT_MULTI[int(asp_idx)]
        z_obs = terr - clr
        max_u = int(uid.max().item())
        assert max_u >= 1
        for u in range(1, max_u + 1):
            kz, kx, ky = torch.nonzero(uid[0] == u, as_tuple=True)
            nv = int(kz.numel())
            if nv == 0:
                continue
            n_tot += 1
            vol = nv * CELL * CELL * dz
            r_eq = (3.0 * vol / (4.0 * math.pi)) ** (1.0 / 3.0)
            d_obs = max(CELL, float(((kz.float() + 0.5) * dz - z_obs[kx, ky]).mean().item()))
            rd = r_eq / d_obs
            min_rd = min(min_rd, rd)
            assert rd >= 0.30 and nv >= 27, f"Unresolvable unit: nv={nv}, rd={rd:.3f}"
    print(f"[PASS] v12_physics resolvability (60 scenes, {n_tot} units): min R_eq/d_obs={min_rd:.3f} >= 0.30")


def test_v12_extent_normalized_iou_and_gradients():
    crit = CompoundInversionLoss(lambda_data=0.0, lambda_ms=0.0, lambda_cls=0.0, depth_boost=0.0, use_v6_losses=False)

    def _iou_err(box_shape, drop_n):
        D, H, W = 16, 32, 32
        t = torch.zeros(1, 1, D, H, W)
        uid = torch.zeros(1, 1, D, H, W, dtype=torch.long)
        dz, dh, dw = box_shape
        t[:, :, 2:2 + dz, 4:4 + dh, 4:4 + dw] = 1.0
        uid[:, :, 2:2 + dz, 4:4 + dh, 4:4 + dw] = 1
        p = t.clone()
        for z, x, y in torch.nonzero(t[0, 0] > 0, as_tuple=False)[:drop_n]:
            p[0, 0, z, x, y] = 0.0
        p[0, 0, 2, 4 + dh, 4:4 + drop_n] = 1.0
        aux = {"is_v9": True, "is_v9_1": True, "is_v9_2": True, "is_v11": True, "is_v12": True, "mask": torch.ones_like(t)}
        _, st = crit(p, t, aux=aux, unit_id=uid)
        return st["loss_unit_iou"]

    l_1000 = _iou_err((10, 10, 10), 10)
    l_100 = _iou_err((4, 5, 5), 10)
    assert l_100 > 6.0 * l_1000, f"Expected 100-vox off 10 >> 1000-vox off 10, got {l_100:.4f} vs {l_1000:.4f}"

    # Phase-1 & Phase-2 gradient wakeup on v12 slim
    m = create_model(NX, NY, NZ, variant="v12", model_size="slim").train()
    op = TerrainGravityOperator(NX, NY, NZ, CELL, CELL, CELL, h_min=-220.0)
    crit_full = CompoundInversionLoss(lambda_data=0.50, forward_op=op, use_v6_losses=False, lambda_crps=2.0)
    x = _make_dummy_v7_input(b=1, seed=7)
    y = torch.zeros(1, 1, NZ, NX, NY)
    y[:, :, 4:10, 24:36, 24:36] = 0.8
    uid = (y != 0).long()
    z_obs = x[:, 1] * (NZ * CELL) - x[:, 4] * CELL
    d_clean = op(y, z_obs)

    pred, aux = m(x, return_aux=True)
    loss, _ = crit_full(pred, y, d_clean=d_clean, z_obs=z_obs, aux=aux, unit_id=uid)
    loss.backward()
    g_amp = float(m.amp_proj.gate_logit.grad.abs().item())
    g_pd2 = float(m.res_vox_gate2.grad.abs().item())
    g_mz = float(m.stage1_cla.metric_z_bias.mlp[0].weight.grad.norm().item())
    g_eq = float(sum(p.grad.abs().sum().item() for p in m.pre_denoiser.parameters() if p.grad is not None))
    assert g_amp > 0 and g_pd2 > 0 and g_mz > 0 and g_eq > 0

    m.zero_grad(set_to_none=True)
    preds_k, aux_k = m.forward_ensemble(x, k=2, return_aux=True)
    loss_fgn, _ = crit_full.forward_fgn_ensemble(preds_k, y, d_clean=d_clean, z_obs=z_obs, aux_k=aux_k, unit_id=uid)
    loss_fgn.backward()
    g_sp = float(m.fgn_spatial_adagn.weight.grad.norm().item())
    assert g_sp > 0
    print(
        f"[PASS] v12 IoU ratio={l_100/l_1000:.2f}x | grads: amp_proj={g_amp:.2e}, pd2={g_pd2:.2e}, "
        f"metric_z={g_mz:.2e}, eq={g_eq:.2e}, spatial_adagn={g_sp:.2e}"
    )


def test_v12_amp_proj_detrend_invariance():
    """Verify PolarityAmplitudeProjector is invariant across raw/constant/planar/border_planar."""
    from dataset import DETREND_MODE_CODE, apply_mod3d_detrend

    m = create_model(NX, NY, NZ, variant="v12", model_size="slim").eval()
    # Large off-center positive body + negative body (~18k voxels) so constant/planar DC is huge
    y = torch.zeros(1, 1, NZ, NX, NY)
    y[:, :, 3:18, 6:48, 8:44] = 0.85
    y[:, :, 4:10, 48:58, 44:56] = -1.20
    mask = torch.ones_like(y)
    z_obs_m = torch.zeros(1, NX, NY)
    aspect = torch.ones(1, 1, 1, 1)
    vm = torch.ones(1, 1, NX, NY)
    g_true = m.g_64(y.squeeze(1), z_obs_m, aspect)

    for mode in ("raw", "constant", "planar", "border_planar"):
        gz_obs = apply_mod3d_detrend(g_true.clone(), mode)
        s = gz_obs.abs().amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        gn = gz_obs / s
        code = DETREND_MODE_CODE[mode]
        w_bp_raw = torch.full((1, 1, 1, 1), code)
        w_proj = (w_bp_raw * 5.0).clamp(0.0, 1.0)
        gn_eff = ((1.0 - w_proj) * gn + w_proj * m.bp_64(gn)) * vm
        d_nuis = torch.zeros_like(gn)
        with torch.no_grad():
            # 1. Exact truth must NOT be shrunk (ratio within 2% of 1.000)
            p_exact = m.amp_proj(y, m.g_64, m.bp_64, gn_eff, d_nuis, s, w_bp_raw, vm, z_obs_m, aspect, mask)
            r_exact = float(p_exact[y > 0].mean() / y[y > 0].mean())
            assert 0.98 <= r_exact <= 1.02, f"{mode}: exact truth scaled to {r_exact:.4f} (expected ~1.0)"
            # 2. Under-amplified 0.75*y must be scaled UP (> 1.05x)
            p_under = m.amp_proj(0.75 * y, m.g_64, m.bp_64, gn_eff, d_nuis, s, w_bp_raw, vm, z_obs_m, aspect, mask)
            r_under = float(p_under[y > 0].mean() / (0.75 * y[y > 0]).mean())
            assert r_under > 1.05, f"{mode}: under-amplified 0.75*y not boosted ({r_under:.4f})"
    print("[PASS] PolarityAmplitudeProjector exact invariance across raw/constant/planar/border_planar")


def test_v12_onnx_coreml_and_mps_fp16():
    m = create_model(NX, NY, NZ, variant="v12", model_size="slim").eval()
    arch = dict(V12_SIZE_PRESETS["slim"])
    with tempfile.TemporaryDirectory(prefix="v12_onnx_") as tmp:
        ck_path = os.path.join(tmp, "v12_slim.pt")
        torch.save({
            "model_state_dict": m.state_dict(),
            "grid": {"nx": NX, "ny": NY, "nz": NZ, "cell": CELL},
            "arch": arch,
        }, ck_path)
        export_checkpoint_to_onnx(ck_path, os.path.join(tmp, "v12_slim.onnx"), opset=17, verify=True, verify_mps=True, fgn_input=False)
        export_checkpoint_to_onnx(ck_path, os.path.join(tmp, "v12_slim_fgn.onnx"), opset=17, verify=True, verify_mps=True, fgn_input=True)
    print("[PASS] v12 1-input & 2-input ONNX opset-17 + CoreML MLProgram + MPS FP16 NaN=0 passed")


def test_v12_cli_smoke_and_heavy_mps_mem():
    with tempfile.TemporaryDirectory(prefix="v12_cli_") as tmp:
        cmd = [
            sys.executable, "train.py", "--variant", "v12", "--model-size", "slim",
            "--epochs", "1", "--steps", "2", "--batch-size", "1", "--n-val", "8",
            "--vol3d-stride", "0", "--save-dir", tmp, "--device", "cpu",
        ]
        res = subprocess.run(cmd, cwd=_PYTHON_DIR, capture_output=True, text=True, check=True)
        ck_p = os.path.join(tmp, "best_swin3d.pt")
        assert os.path.exists(ck_p), res.stdout + res.stderr
        cmd_eval = [
            sys.executable, "evaluate.py", "--checkpoint", ck_p,
            "--v6-buckets", "--v12-physics", "--samples", "16", "--device", "cpu",
        ]
        res_ev = subprocess.run(cmd_eval, cwd=_PYTHON_DIR, capture_output=True, text=True, check=True)
        assert "[ground_clean]" in res_ev.stdout and "[multi_aspect]" in res_ev.stdout, res_ev.stdout + res_ev.stderr
    print("[PASS] v12 train.py + evaluate.py (--v12-physics) CLI smoke tests passed")

    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        op = TerrainGravityOperator(NX, NY, NZ, CELL, CELL, CELL, h_min=-220.0).to(dev)
        crit = CompoundInversionLoss(lambda_data=0.50, forward_op=op, use_v6_losses=False)
        for sz, bs in (("base", 4), ("heavy", 2)):
            torch.mps.empty_cache()
            m = create_model(NX, NY, NZ, variant="v12", model_size=sz).to(dev).train()
            opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
            x = _make_dummy_v7_input(b=bs, seed=1).to(dev)
            y = torch.zeros(bs, 1, NZ, NX, NY, device=dev)
            y[:, :, 4:12, 20:36, 20:36] = 0.8
            uid = (y != 0).long()
            z_obs = x[:, 1] * (NZ * CELL) - x[:, 4] * CELL
            d_clean = op(y, z_obs)
            # Warmup + timed step
            for step in range(2):
                t0 = time.time()
                opt.zero_grad(set_to_none=True)
                p, aux = m(x, return_aux=True)
                loss, _ = crit(p, y, d_clean=d_clean, z_obs=z_obs, aux=aux, unit_id=uid)
                loss.backward()
                opt.step()
                torch.mps.synchronize()
                dt = time.time() - t0
            drv_gb = torch.mps.driver_allocated_memory() / (1024 ** 3)
            print(f"[PASS] MPS benchmark v12 {sz:5s} (B={bs}): {dt:.2f}s/step | driver RAM={drv_gb:.2f} GB")
            del m, opt, x, y, uid, z_obs, d_clean, p, aux, loss
            torch.mps.empty_cache()


if __name__ == "__main__":
    test_v12_presets_and_ablations()
    test_v12_dataset_physical_resolvability()
    test_v12_extent_normalized_iou_and_gradients()
    test_v12_amp_proj_detrend_invariance()
    test_v12_onnx_coreml_and_mps_fp16()
    test_v12_cli_smoke_and_heavy_mps_mem()
    print("ALL v12 TESTS PASSED!")
