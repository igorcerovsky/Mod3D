"""Unit, depth-gradient, coarse-occupancy, and CPU CLI smoke tests for V9."""

import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from evaluate import _infer_eval_model_cfg
from export_onnx import export_checkpoint_to_onnx
from forward import TerrainGravityOperator
from losses import CompoundInversionLoss
from model_swin3d import (
    PotentialFieldTransformer3DV9,
    V9_SIZE_PRESETS,
    V9_1_SIZE_PRESETS,
    V9_2_SIZE_PRESETS,
    create_model,
)
from test_inv_v7_model import _make_probe_input


def test_v9_presets_shapes_and_pruned_aux():
    assert set(V9_SIZE_PRESETS.keys()) == {"slim", "base", "heavy"}
    x6 = _make_probe_input(batch=2, channels=6, nx=64, ny=64)
    for sz in ("slim", "base", "heavy"):
        cfg = V9_SIZE_PRESETS[sz]
        assert cfg["variant"] == "v9" and cfg["in_channels"] == 6
        m = create_model(64, 64, 32, **cfg).eval()
        assert isinstance(m, PotentialFieldTransformer3DV9)
        with torch.no_grad():
            pred, aux = m(x6, return_aux=True)
            pred_u, lv_u = m.forward_uncertainty(x6)
        assert pred.shape == (2, 1, 32, 64, 64)
        assert lv_u.shape == (2, 1, 32, 64, 64)
        assert torch.isfinite(pred).all() and torch.isfinite(lv_u).all()
        assert torch.allclose(pred, pred_u, atol=1e-6)
        assert float(pred[:, :, :3].abs().max()) == 0.0
        assert aux["is_v9"] is True
        assert "tier_preds" not in aux and "rho_iter_preds" not in aux
        assert aux["coarse_pred"].shape == (2, 1, 16, 32, 32)
        assert float(aux["coarse_pred"].abs().mean()) < 0.35
        assert aux["rho_init"].shape == (2, 1, 32, 64, 64)
        is_v7, is_v6, in_ch, _ = _infer_eval_model_cfg(m)
        assert is_v7 is True and is_v6 is True and in_ch == 6


def test_v9_gradients_depth_and_physics_feedback():
    torch.manual_seed(95)
    B, D, H, W = 2, 32, 64, 64
    x6 = _make_probe_input(batch=B, channels=6, nx=H, ny=W)
    x6[:, 5] = 0.0  # raw mode exercises un-detrended residual path too
    m_true = torch.zeros(B, 1, D, H, W)
    m_true[0, 0, 8:14, 24:36, 24:36] = 0.9
    m_true[1, 0, 10:16, 20:30, 20:30] = -1.1
    op = TerrainGravityOperator(H, W, D, 50.0, 50.0, 50.0, h_min=-220.0)
    z_obs = torch.full((B, H, W), -0.35)
    d_clean = op(m_true, z_obs)

    m = create_model(H, W, D, **V9_SIZE_PRESETS["slim"]).train()
    crit = CompoundInversionLoss(
        lambda_data=0.50, lambda_ms=0.05, lambda_cls=0.25,
        depth_boost=0.5, forward_op=op, use_v6_losses=False,
    )
    pred, aux = m(x6, return_aux=True)
    loss, stats = crit(pred, m_true, d_clean=d_clean, z_obs=z_obs, aux=aux)
    assert stats["loss_rho_init"] > 0.0
    loss.backward()

    named = dict(m.named_parameters())
    for p_name in (
        "skip_mid.z_gate", "skip_mid.d_bias.weight",
        "skip_vox.z_gate", "skip_vox.d_bias.weight",
        "cls_depth_prior.0.weight", "cls_depth_prior.2.weight",
        "coarse_occ_head.weight", "res_mid_gate", "res_vox_gate", "bp_z_beta",
    ):
        p = named[p_name]
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Invalid grad on {p_name}"
        assert float(p.grad.abs().sum()) > 0.0, f"Zero grad on {p_name}"


def test_v9_onnx_export_coreml_single_partition():
    torch.manual_seed(97)
    model = create_model(64, 64, 32, **V9_SIZE_PRESETS["slim"]).eval()
    with tempfile.TemporaryDirectory(prefix="v9_onnx_") as td:
        ckpt_path = Path(td) / "v9_slim.pt"
        onnx_path = Path(td) / "v9_slim.onnx"
        torch.save({
            "model_state_dict": model.state_dict(),
            "arch": dict(V9_SIZE_PRESETS["slim"]),
            "grid": {"nx": 64, "ny": 64, "nz": 32, "cell": 50.0},
        }, ckpt_path)
        export_checkpoint_to_onnx(str(ckpt_path), str(onnx_path), opset=17, verify=True, verify_mps=False)
        assert onnx_path.is_file() and onnx_path.stat().st_size > 1_000_000


def test_v9_train_cli_v3data_cpu_smoke():
    inv_py_dir = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="v9_cpu_smoke_") as td:
        cmd = [
            sys.executable, "-u", str(inv_py_dir / "train.py"),
            "--variant", "v9",
            "--model-size", "slim",
            "--v3-data",
            "--epochs", "1",
            "--steps", "2",
            "--batch-size", "2",
            "--n-val", "4",
            "--num-workers", "0",
            "--device", "cpu",
            "--save-dir", td,
        ]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(inv_py_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        out = proc.stdout + proc.stderr
        assert "Architecture: v9 (slim)" in out
        assert "Best val loss" in out
        assert (Path(td) / "best_swin3d.pt").is_file()
        assert (Path(td) / "last_swin3d.pt").is_file()
        ck = torch.load(Path(td) / "best_swin3d.pt", map_location="cpu")
        assert ck["arch"]["variant"] == "v9"
        with open(Path(td) / "training_history.json", encoding="utf-8") as f:
            hist = json.load(f)
        assert len(hist["epochs"]) == 1 and np.isfinite(hist["epochs"][0]["val_loss"])


def test_v9_1_presets_and_coherence_loss_properties():
    assert set(V9_1_SIZE_PRESETS.keys()) == {"slim", "base", "heavy"}
    x6 = _make_probe_input(batch=2, channels=6, nx=64, ny=64)
    m = create_model(64, 64, 32, **V9_1_SIZE_PRESETS["slim"]).eval()
    assert isinstance(m, PotentialFieldTransformer3DV9)
    assert m.variant == "v9.1"
    with torch.no_grad():
        pred, aux = m(x6, return_aux=True)
    assert pred.shape == (2, 1, 32, 64, 64)
    assert aux["is_v9"] is True and aux["is_v9_1"] is True

    # Construct a composite scene with abutting coal (unit 1, class 3) + ore (unit 2, class 6)
    B, D, H, W = 1, 16, 24, 24
    m_true = torch.zeros(B, 1, D, H, W)
    unit_id = torch.zeros(B, 1, D, H, W, dtype=torch.int32)
    m_true[0, 0, 4:10, 6:12, 8:14] = -1.20   # light/coal (class 3)
    unit_id[0, 0, 4:10, 6:12, 8:14] = 1
    m_true[0, 0, 4:10, 12:18, 8:14] = 1.40   # ore (class 6), abutting unit 1 along x=11/12
    unit_id[0, 0, 4:10, 12:18, 8:14] = 2

    cls_tgt = CompoundInversionLoss._lithology_class_targets(m_true, num_classes=7, is_v6=False)
    p_exact = torch.nn.functional.one_hot(cls_tgt, num_classes=7).permute(0, 4, 1, 2, 3).float()
    logits_exact = torch.log(p_exact.clamp_min(1e-7))

    crit = CompoundInversionLoss(lambda_data=0.0, lambda_ms=0.0, lambda_cls=0.0, lambda_nll=0.0, use_v6_losses=False)

    # 1. Zero-at-exact even on abutting composite coal+ore body
    _, st_exact = crit(
        m_true.clone(), m_true,
        aux={"is_v9": True, "is_v9_1": True, "probs": p_exact, "logits": logits_exact, "mask": torch.ones_like(m_true)},
        unit_id=unit_id,
    )
    assert st_exact["loss_coherence"] < 1e-6, f"Expected ~0 coherence loss at exact composite match, got {st_exact['loss_coherence']}"

    # 2. V9 (not v9.1) keeps coherence disabled by default
    p_bad = p_exact.clone()
    p_bad[0, :, 6:8, 14:16, 10:12] = 0.0
    p_bad[0, 3, 6:8, 14:16, 10:12] = 1.0  # coal speckle inside ore body
    _, st_v9_off = crit(
        m_true.clone(), m_true,
        aux={"is_v9": True, "is_v9_1": False, "probs": p_bad, "logits": logits_exact, "mask": torch.ones_like(m_true)},
        unit_id=unit_id,
    )
    assert st_v9_off["loss_coherence"] == 0.0

    # 3. Incompatible speckle (coal inside ore) penalized MUCH harder than adjacent same-sign speckle (mafic inside ore)
    p_adj = p_exact.clone()
    p_adj[0, :, 6:8, 14:16, 10:12] = 0.0
    p_adj[0, 5, 6:8, 14:16, 10:12] = 1.0  # mafic speckle inside ore body (same sign, adjacent band)

    p_bad_req = p_bad.detach().clone().requires_grad_(True)
    loss_incompat, st_incompat = crit(
        m_true.clone(), m_true,
        aux={"is_v9": True, "is_v9_1": True, "probs": p_bad_req, "logits": logits_exact, "mask": torch.ones_like(m_true)},
        unit_id=unit_id,
    )
    _, st_adj = crit(
        m_true.clone(), m_true,
        aux={"is_v9": True, "is_v9_1": True, "probs": p_adj, "logits": logits_exact, "mask": torch.ones_like(m_true)},
        unit_id=unit_id,
    )
    assert st_incompat["loss_coherence"] > st_adj["loss_coherence"] * 1.5, (
        f"Expected incompatible coal-in-ore ({st_incompat['loss_coherence']:.4f}) >> "
        f"adjacent mafic-in-ore ({st_adj['loss_coherence']:.4f})"
    )
    loss_incompat.backward()
    assert p_bad_req.grad is not None and torch.isfinite(p_bad_req.grad).all()
    assert float(p_bad_req.grad.abs().sum()) > 0.0
    w_sum = sum(v for k, v in st_incompat.items() if k.startswith("wloss_"))
    assert abs(w_sum - st_incompat["loss_total"]) < 1e-5, f"wloss sum {w_sum} != total {st_incompat['loss_total']}"

    # 4. Empty core prediction inside a true body incurs coherence penalty & non-vanishing gradient pushing p_empty down
    p_empty = p_exact.clone()
    p_empty[0, :, 4:10, 12:18, 8:14] = 0.0
    p_empty[0, 0, 4:10, 12:18, 8:14] = 1.0  # entire ore unit predicted empty (host rock)
    p_empty_req = p_empty.detach().clone().requires_grad_(True)
    loss_emp, st_emp = crit(
        m_true.clone(), m_true,
        aux={"is_v9": True, "is_v9_1": True, "probs": p_empty_req, "logits": logits_exact, "mask": torch.ones_like(m_true)},
        unit_id=unit_id,
    )
    assert st_emp["loss_coherence"] > 0.08, f"Expected non-trivial coherence penalty on empty body core, got {st_emp['loss_coherence']}"
    loss_emp.backward()
    core_p0_grad = float(p_empty_req.grad[0, 0, 6:8, 14:16, 10:12].mean())
    assert core_p0_grad > 0.0, f"Expected positive grad pushing p_empty down in core, got {core_p0_grad}"


def test_v9_1_train_cli_v3data_cpu_smoke():
    inv_py_dir = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="v9_1_cpu_smoke_") as td:
        cmd = [
            sys.executable, "-u", str(inv_py_dir / "train.py"),
            "--variant", "v9.1",
            "--model-size", "slim",
            "--v3-data",
            "--epochs", "1",
            "--steps", "2",
            "--batch-size", "2",
            "--n-val", "4",
            "--num-workers", "0",
            "--device", "cpu",
            "--save-dir", td,
        ]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(inv_py_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        out = proc.stdout + proc.stderr
        assert "Architecture: v9.1 (slim)" in out
        assert "coherence" in out
        assert (Path(td) / "best_swin3d.pt").is_file()
        ck = torch.load(Path(td) / "best_swin3d.pt", map_location="cpu")
        assert ck["arch"]["variant"] == "v9.1"
        assert "optimizer_state_dict" in ck and "sched_state_dict" in ck
        with open(Path(td) / "training_history.json", encoding="utf-8") as f:
            hist = json.load(f)
        ep0 = hist["epochs"][0]
        assert ep0.get("train_coherence", 0.0) > 0.0 and ep0.get("val_coherence", 0.0) > 0.0
        for cal_k in ("bd_sig_err_ratio", "aurc", "unc_spearman", "fg_1sig_cov"):
            assert cal_k in ep0 and math.isfinite(ep0[cal_k]), f"Expected finite {cal_k} in history, got {ep0.get(cal_k)}"
        tr_wsum = sum(v for k, v in ep0.items() if k.startswith("train_wloss_"))
        va_wsum = sum(v for k, v in ep0.items() if k.startswith("val_wloss_"))
        assert ep0.get("train_wloss_coherence", 0.0) > 0.0 and ep0.get("val_wloss_coherence", 0.0) > 0.0
        assert abs(tr_wsum - ep0["train_loss"]) < 1e-4, f"train wloss sum {tr_wsum} != {ep0['train_loss']}"
        assert abs(va_wsum - ep0["val_loss"]) < 1e-4, f"val wloss sum {va_wsum} != {ep0['val_loss']}"
        dash_html = (Path(td) / "dashboard.html").read_text(encoding="utf-8")
        assert "val_coherence" in dash_html and "train_coherence" in dash_html
        assert "svgLossComp" in dash_html and "cardLossComp" in dash_html


def test_v9_2_presets_denoiser_losses_and_warmstart_from_v9_1():
    assert set(V9_2_SIZE_PRESETS.keys()) == {"slim", "base", "heavy"}
    torch.manual_seed(92)
    B, D, H, W = 2, 32, 64, 64
    x6 = _make_probe_input(batch=B, channels=6, nx=H, ny=W)
    x6[0, 5] = 0.0  # raw mode
    x6[1, 5] = 1.0  # detrended mode

    # 1. Exact warm-start compatibility: every v9.1 key loads cleanly; only dual_mid.* & dual_64.* are new
    m91 = create_model(H, W, D, **V9_1_SIZE_PRESETS["slim"]).eval()
    m92 = create_model(H, W, D, **V9_2_SIZE_PRESETS["slim"]).eval()
    assert isinstance(m92, PotentialFieldTransformer3DV9) and m92.variant == "v9.2" and m92.use_dual_denoiser
    missing, unexpected = m92.load_state_dict(m91.state_dict(), strict=False)
    assert not unexpected, f"Unexpected keys when warm-starting v9.2 from v9.1: {unexpected}"
    assert missing and all(k.startswith(("dual_mid.", "dual_64.")) for k in missing), (
        f"Expected only dual_mid/dual_64 missing keys, got: {missing}"
    )

    with torch.no_grad():
        pred91, _ = m91(x6, return_aux=True)
        pred92, aux92 = m92(x6, return_aux=True)
        pred92_u, lv92_u = m92.forward_uncertainty(x6)
    assert pred92.shape == (B, 1, D, H, W) and lv92_u.shape == (B, 1, D, H, W)
    assert torch.isfinite(pred92).all() and torch.isfinite(lv92_u).all()
    assert torch.allclose(pred92, pred92_u, atol=1e-6)
    assert aux92["is_v9"] is True and aux92["is_v9_1"] is True and aux92["is_v9_2"] is True
    for k in ("s_scale", "w_bp", "gn_eff", "d_nuis_64", "valid_mid", "gn_mid_eff", "d_nuis_mid"):
        assert k in aux92 and torch.isfinite(aux92[k]).all()
    # Zero-init denoiser head produces strictly zero nuisance at step 0 and preserves v9.1 predictions closely
    assert float(aux92["d_nuis_64"].abs().max()) == 0.0
    assert float(aux92["d_nuis_mid"].abs().max()) == 0.0
    rel_step0 = float((pred92 - pred91).abs().max() / (pred91.abs().max() + 1e-6))
    assert rel_step0 < 0.08, f"Step-0 warm-start drift too large vs v9.1: {rel_step0:.4f}"

    # 2. Keel centroid + denoiser loss zero-at-exact, affine-plane invariance, and shallow-bias asymmetry
    m_true = torch.zeros(B, 1, D, H, W)
    unit_id = torch.zeros(B, 1, D, H, W, dtype=torch.int32)
    m_true[0, 0, 10:18, 22:34, 22:34] = 1.10
    unit_id[0, 0, 10:18, 22:34, 22:34] = 1
    m_true[0, 0, 20:26, 22:34, 22:34] = -0.75
    unit_id[0, 0, 20:26, 22:34, 22:34] = 2
    m_true[1, 0, 12:20, 24:36, 24:36] = -1.25
    unit_id[1, 0, 12:20, 24:36, 24:36] = 1

    op = TerrainGravityOperator(H, W, D, 50.0, 50.0, 50.0, h_min=-220.0)
    z_obs = torch.full((B, H, W), -0.35)
    d_clean = op(m_true, z_obs)
    crit = CompoundInversionLoss(
        lambda_data=0.50, lambda_ms=0.05, lambda_cls=0.25,
        depth_boost=0.5, forward_op=op, use_v6_losses=False,
    )

    # Exact match + affine plane offset on gn_eff -> l_keel == 0 and l_denoise ~ 0
    s_ex = d_clean.abs().amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    d_n = d_clean / s_ex
    yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, H), torch.linspace(-1.0, 1.0, W), indexing="ij")
    plane = (0.35 + 0.25 * xx - 0.18 * yy).view(1, 1, H, W)
    aux_exact = {
        "is_v9": True, "is_v9_1": True, "is_v9_2": True,
        "mask": torch.ones_like(m_true),
        "valid_mask": torch.ones(B, 1, H, W),
        "s_scale": s_ex,
        "w_bp": torch.zeros(B, 1, 1, 1),
        "gn_eff": d_n + plane,
        "d_nuis_64": torch.zeros_like(d_n),
        "valid_mid": torch.ones(B, 1, H // 2, W // 2),
        "gn_mid_eff": torch.nn.functional.avg_pool2d(d_n + plane, 2),
        "d_nuis_mid": torch.zeros(B, 1, H // 2, W // 2),
    }
    _, st_ex = crit(m_true.clone(), m_true, d_clean=d_clean, z_obs=z_obs, aux=aux_exact, unit_id=unit_id)
    assert st_ex["loss_keel"] < 1e-6, f"Expected ~0 keel loss at exact match, got {st_ex['loss_keel']}"
    assert st_ex["loss_denoise"] < 1e-3, f"Expected ~0 affine-invariant denoise loss, got {st_ex['loss_denoise']}"
    assert st_ex["loss_data"] < 1e-6, f"Expected ~0 locally normalized data loss at exact match, got {st_ex['loss_data']}"

    # Affine-nullspace anchor on d_nuis: injecting a bogus constant DC offset in d_nuis_64 must be penalized
    aux_dc = dict(aux_exact)
    aux_dc["d_nuis_64"] = torch.full_like(d_n, -0.15)
    _, st_dc = crit(m_true.clone(), m_true, d_clean=d_clean, z_obs=z_obs, aux=aux_dc, unit_id=unit_id)
    assert st_dc["loss_denoise"] > 0.03, f"Expected d_nuis affine-nullspace penalty > 0.03, got {st_dc['loss_denoise']}"

    # Wide-dynamic-range field loss: scale-invariant across 100x amplitude & sensitive to small secondary bodies
    m_pair = torch.zeros(1, 1, D, H, W)
    m_pair[0, 0, 6:16, 10:26, 10:26] = 1.60   # large strong body
    m_pair[0, 0, 8:11, 46:52, 46:52] = -0.35  # small weak body far away
    m_pair_drop = m_pair.clone()
    m_pair_drop[0, 0, 8:11, 46:52, 46:52] = 0.0
    z1 = z_obs[:1]
    d_pair = op(m_pair, z1)
    _, st_d_v91 = crit(m_pair_drop, m_pair, d_clean=d_pair, z_obs=z1, aux={"is_v9": True, "is_v9_1": True, "mask": torch.ones_like(m_pair)})
    _, st_d_v92 = crit(m_pair_drop, m_pair, d_clean=d_pair, z_obs=z1, aux={"is_v9": True, "is_v9_1": True, "is_v9_2": True, "mask": torch.ones_like(m_pair)})
    _, st_d_v92_100x = crit(m_pair_drop * 100.0, m_pair * 100.0, d_clean=d_pair * 100.0, z_obs=z1, aux={"is_v9": True, "is_v9_1": True, "is_v9_2": True, "mask": torch.ones_like(m_pair)})
    assert abs(st_d_v92["loss_data"] - st_d_v92_100x["loss_data"]) < 1e-5, (
        f"Expected scale-invariant l_data, got {st_d_v92['loss_data']:.6f} vs {st_d_v92_100x['loss_data']:.6f}"
    )
    assert st_d_v92["loss_data"] > st_d_v91["loss_data"] * 1.15, (
        f"Expected v9.2 local-RMS l_data ({st_d_v92['loss_data']:.4f}) > v9.1 global l_data ({st_d_v91['loss_data']:.4f}) on weak secondary body"
    )

    # Per-unit volume-normalized voxel misfit: 10% missed on small body (100 vox) must outweigh 1% missed on large body (4000 vox)
    m_vol = torch.zeros(1, 1, D, H, W)
    uid_vol = torch.zeros(1, 1, D, H, W, dtype=torch.int32)
    m_vol[0, 0, 4:14, 6:26, 6:26] = 1.00       # Body A: 10x20x20 = 4000 vox
    uid_vol[0, 0, 4:14, 6:26, 6:26] = 1
    m_vol[0, 0, 6:10, 48:53, 48:53] = 1.00     # Body B: 4x5x5 = 100 vox
    uid_vol[0, 0, 6:10, 48:53, 48:53] = 2
    m_miss_big = m_vol.clone()
    m_miss_big[0, 0, 4, 6:8, 6:26] = 0.0       # 40 vox missed on Body A (1.0%)
    m_miss_sml = m_vol.clone()
    m_miss_sml[0, 0, 6, 48:50, 48:53] = 0.0    # 10 vox missed on Body B (10.0%)
    crit_vox = CompoundInversionLoss(lambda_data=0.0, lambda_ms=0.0, lambda_cls=0.0, lambda_nll=0.0, use_v6_losses=False)
    aux_v92_m = {"is_v9": True, "is_v9_1": True, "is_v9_2": True, "mask": torch.ones_like(m_vol)}
    _, st_ex_vol = crit_vox(m_vol.clone(), m_vol, aux=aux_v92_m, unit_id=uid_vol)
    assert st_ex_vol["loss_sup"] < 1e-6, f"Expected ~0 per-unit voxel loss at exact match, got {st_ex_vol['loss_sup']}"
    _, st_big = crit_vox(m_miss_big, m_vol, aux=aux_v92_m, unit_id=uid_vol)
    _, st_sml = crit_vox(m_miss_sml, m_vol, aux=aux_v92_m, unit_id=uid_vol)
    assert st_sml["loss_sup"] > st_big["loss_sup"] * 2.0, (
        f"Expected 10% small-body miss ({st_sml['loss_sup']:.4f}) > 2x 1% large-body miss ({st_big['loss_sup']:.4f})"
    )

    # Shallow-shifted prediction penalized harder than equal deep-shifted prediction
    m_shallow = torch.zeros_like(m_true)
    m_shallow[:, :, :-2] = m_true[:, :, 2:]
    m_deep = torch.zeros_like(m_true)
    m_deep[:, :, 2:] = m_true[:, :, :-2]
    _, st_sh = crit(m_shallow, m_true, d_clean=d_clean, z_obs=z_obs, aux=aux_exact, unit_id=unit_id)
    _, st_dp = crit(m_deep, m_true, d_clean=d_clean, z_obs=z_obs, aux=aux_exact, unit_id=unit_id)
    assert st_sh["loss_keel"] > st_dp["loss_keel"] * 1.15, (
        f"Expected shallow keel error ({st_sh['loss_keel']:.4f}) > deep ({st_dp['loss_keel']:.4f})"
    )

    # 3. Full training step: gradients flow cleanly into dual_mid & dual_64 on step 1, and wloss sum == loss_total
    m92.train()
    pred_tr, aux_tr = m92(x6, return_aux=True)
    loss_tr, st_tr = crit(pred_tr, m_true, d_clean=d_clean, z_obs=z_obs, aux=aux_tr, unit_id=unit_id)
    assert st_tr["wloss_keel"] > 0.0 and st_tr["wloss_denoise"] > 0.0
    w_sum = sum(v for k, v in st_tr.items() if k.startswith("wloss_"))
    assert abs(w_sum - st_tr["loss_total"]) < 1e-4, f"wloss sum {w_sum} != total {st_tr['loss_total']}"
    loss_tr.backward()
    named = dict(m92.named_parameters())
    for p_name in ("dual_mid.head.weight", "dual_mid.head.bias", "dual_64.head.weight", "dual_64.head.bias"):
        p = named[p_name]
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Invalid grad on {p_name}"
        assert float(p.grad.abs().sum()) > 0.0, f"Zero grad on {p_name}"


def test_v9_2_onnx_export_coreml_and_mps_fp16():
    torch.manual_seed(920)
    model = create_model(64, 64, 32, **V9_2_SIZE_PRESETS["slim"]).eval()
    with tempfile.TemporaryDirectory(prefix="v9_2_onnx_") as td:
        ckpt_path = Path(td) / "v9_2_slim.pt"
        onnx_path = Path(td) / "v9_2_slim.onnx"
        torch.save({
            "model_state_dict": model.state_dict(),
            "arch": dict(V9_2_SIZE_PRESETS["slim"]),
            "grid": {"nx": 64, "ny": 64, "nz": 32, "cell": 50.0},
        }, ckpt_path)
        export_checkpoint_to_onnx(str(ckpt_path), str(onnx_path), opset=17, verify=True, verify_mps=True)
        assert onnx_path.is_file() and onnx_path.stat().st_size > 1_000_000


def test_v9_2_train_cli_warmstart_cpu_smoke():
    inv_py_dir = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix="v9_2_warm_smoke_") as td:
        v91_ckpt = Path(td) / "v9_1_slim.pt"
        m91 = create_model(64, 64, 32, **V9_1_SIZE_PRESETS["slim"]).eval()
        torch.save({
            "epoch": 5,
            "model_state_dict": m91.state_dict(),
            "raw_model_state_dict": m91.state_dict(),
            "ema_state_dict": m91.state_dict(),
            "val_loss": 0.50,
            "grid": {"nx": 64, "ny": 64, "nz": 32, "cell": 50.0},
            "arch": dict(V9_1_SIZE_PRESETS["slim"]),
        }, v91_ckpt)
        save_dir = Path(td) / "ckpt_v9_2"
        cmd = [
            sys.executable, "-u", str(inv_py_dir / "train.py"),
            "--variant", "v9.2",
            "--model-size", "slim",
            "--v3-data",
            "--resume", str(v91_ckpt),
            "--warm-restart",
            "--reset-best",
            "--epochs", "1",
            "--steps", "2",
            "--batch-size", "2",
            "--n-val", "4",
            "--num-workers", "0",
            "--device", "cpu",
            "--save-dir", str(save_dir),
        ]
        env = dict(os.environ)
        env["PYTHONPATH"] = str(inv_py_dir) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
        out = proc.stdout + proc.stderr
        assert "Warm-starting v9.2 (slim) from v9.1 checkpoint" in out
        assert "Architecture: v9.2 (slim)" in out
        assert (save_dir / "best_swin3d.pt").is_file()
        assert (save_dir / "last_swin3d.pt").is_file()
        ck = torch.load(save_dir / "best_swin3d.pt", map_location="cpu")
        assert ck["arch"]["variant"] == "v9.2"
        with open(save_dir / "training_history.json", encoding="utf-8") as f:
            hist = json.load(f)
        ep0 = hist["epochs"][0]
        assert ep0.get("train_wloss_keel", 0.0) > 0.0 and ep0.get("val_wloss_keel", 0.0) > 0.0
        assert ep0.get("train_wloss_denoise", 0.0) > 0.0 and ep0.get("val_wloss_denoise", 0.0) > 0.0
        tr_wsum = sum(v for k, v in ep0.items() if k.startswith("train_wloss_"))
        va_wsum = sum(v for k, v in ep0.items() if k.startswith("val_wloss_"))
        assert abs(tr_wsum - ep0["train_loss"]) < 1e-4, f"train wloss sum {tr_wsum} != {ep0['train_loss']}"
        assert abs(va_wsum - ep0["val_loss"]) < 1e-4, f"val wloss sum {va_wsum} != {ep0['val_loss']}"
        assert (save_dir / "dashboard.html").is_file()


if __name__ == "__main__":
    tests = [(k, v) for k, v in sorted(globals().items()) if k.startswith("test_")]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} tests passed")
