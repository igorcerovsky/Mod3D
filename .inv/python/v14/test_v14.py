"""CPU-only verification suite for v14 geological-prior-conditioned surface g_z transformer."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch

_PYTHON_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from dataset import ASPECT_MULTI, BodyTerrainDataset, CELL, NX, NY, NZ
from export_onnx import export_checkpoint_to_onnx
from forward import SubvoxelCapOperator, TerrainGravityOperator
from model_swin3d import create_model
from train import BatchAspectOperator, prepare_v6_batch
from v14 import (
    PRIOR_DIM,
    V14_PRIOR_PRESETS,
    V14_SIZE_PRESETS,
    build_val_prior_vecs,
    compute_prior_bounds_loss,
    infer_scene_prior_meta,
    load_v13_to_v14_warmstart,
    make_prior_vec,
    sample_training_prior_vec,
)


def _make_v14_input(b: int = 1, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(b, 6, NX, NY)
    xx, yy = np.meshgrid(np.arange(NX) - 0.5 * NX, np.arange(NY) - 0.5 * NY, indexing="ij")
    for i in range(b):
        x[i, 0] = torch.from_numpy(-1.8 * np.exp(-(xx ** 2 + yy ** 2) / 55.0)).float() + 0.03 * torch.randn(NX, NY, generator=g)
        x[i, 1] = torch.from_numpy(0.05 * (1.0 + np.sin(xx / 9.0))).float()
        x[i, 2] = 1.0
        x[i, 3] = 0.0
        x[i, 4] = 0.35 / CELL
        x[i, 5] = 0.0
    return x


def test_v14_presets_sampling_and_bounds_loss():
    """Verify all named Mod3D presets, scene prior inference, dropout distribution, and bounds loss."""
    # 1. All presets encode cleanly to shape (B, 7) and auto is strictly zero
    p_auto = make_prior_vec("auto", batch_size=2)
    assert p_auto.shape == (2, PRIOR_DIM) and float(p_auto.abs().max()) == 0.0
    for name in V14_PRIOR_PRESETS:
        pv = make_prior_vec(name, batch_size=1)
        assert pv.shape == (1, PRIOR_DIM) and torch.isfinite(pv).all()

    # 2. Scene inference maps exact physical regimes cleanly
    rho = np.zeros((NZ, NX, NY), dtype=np.float32)
    rho[3:6, 28:34, 28:34] = -2.67
    assert infer_scene_prior_meta(rho, "isolated")["best_preset"] == "air_cavity"
    rho[3:6, 28:34, 28:34] = -1.67
    assert infer_scene_prior_meta(rho, "isolated")["best_preset"] == "water_cavity"
    rho[3:6, 28:34, 28:34] = 1.25
    assert infer_scene_prior_meta(rho, "isolated")["best_preset"] == "ore_body"
    rho_salt = np.zeros((NZ, NX, NY), dtype=np.float32)
    rho_salt[4:, 28:36, 28:36] = -0.48
    m_salt = infer_scene_prior_meta(rho_salt, "salt_dome")
    assert m_salt["best_preset"] == "salt_dome" and m_salt["style"] == "rooted"

    # 3. Prior dropout rate & determinism
    rng = np.random.default_rng(7)
    n_zero = sum(float(np.abs(sample_training_prior_vec(rng, rho, "isolated", prior_dropout=0.35)).max()) == 0.0 for _ in range(200))
    assert 45 <= n_zero <= 95, f"Unexpected auto dropout count {n_zero}/200"
    assert float(np.abs(sample_training_prior_vec(rng, rho, "isolated", prior_dropout=1.0)).max()) == 0.0

    # 4. Prior bounds loss: exact 0.0 inside allowed interval [min(0, lo), max(0, hi)], positive + grads outside
    p_air = make_prior_vec("air_cavity", batch_size=1)
    pred_ok = torch.zeros(1, 1, NZ, NX, NY)
    pred_ok[0, 0, 3:6, 28:34, 28:34] = -2.50
    assert float(compute_prior_bounds_loss(pred_ok, p_air)) == 0.0
    assert float(compute_prior_bounds_loss(pred_ok + 1.5, make_prior_vec("auto", batch_size=1))) == 0.0

    pred_bad = pred_ok.clone().requires_grad_(True)
    pred_bad_v = pred_bad + 0.0
    # Inject forbidden positive halo under air_cavity prior
    mask_pos = torch.zeros_like(pred_ok)
    mask_pos[0, 0, 6:9, 28:34, 28:34] = 0.60
    l_pb = compute_prior_bounds_loss(pred_bad_v + mask_pos, p_air)
    assert float(l_pb.detach().item()) > 0.01 and torch.isfinite(l_pb)
    l_pb.backward()
    assert pred_bad.grad is not None and float(pred_bad.grad.abs().sum()) > 0.0
    print(f"[PASS] v14 priors ({len(V14_PRIOR_PRESETS)} presets, dropout={n_zero}/200, bounds loss={float(l_pb):.4f}) verified!")


def test_v14_model_warmstart_parity_and_grads():
    """Verify v14 param counts, exact 0.00e+00 warm-start parity from v13_ground/v12, and prior grads."""
    counts = {}
    for sz in ("slim", "base", "heavy"):
        m = create_model(NX, NY, NZ, variant="v14", model_size=sz)
        counts[sz] = sum(p.numel() for p in m.parameters())
    assert 1.8e6 < counts["slim"] < 2.2e6
    assert 3.8e6 < counts["base"] < 4.3e6
    assert 9.8e6 < counts["heavy"] < 10.3e6

    # 1. Exact 0.00e+00 parity warm-starting from Option-B pruned v13_ground
    m_src = create_model(
        NX, NY, NZ, variant="v13_ground", model_size="slim",
        use_stage1_xy_attn=False, use_proto_v2p=False, use_dual_64=False,
    ).eval()
    m14 = create_model(NX, NY, NZ, variant="v14", model_size="slim").eval()
    exact_keys, st = load_v13_to_v14_warmstart(m14, m_src.state_dict())
    assert st["exact_params"] > 1.8e6 and st["new_params"] > 9000 and st["dropped_params"] == 0

    x = _make_v14_input(2, seed=11)
    with torch.no_grad():
        p_src, lv_src = m_src.forward_uncertainty(x)
        p_none, lv_none = m14.forward_uncertainty(x, prior=None)
        p_auto, lv_auto = m14.forward_uncertainty(x, prior=make_prior_vec("auto", batch_size=2))
    dp = float((p_src - p_none).abs().max())
    dlv = float((lv_src - lv_none).abs().max())
    assert dp == 0.0 and dlv == 0.0, f"Warm-start blind parity broken: dp={dp}, dlv={dlv}"
    assert float((p_none - p_auto).abs().max()) == 0.0

    # 2. Warm-start from unpruned 23-ch v12 slices enc0.0 cleanly and drops pruned keys
    m12 = create_model(NX, NY, NZ, variant="v12", model_size="slim", use_deriv_stem=True, use_stage2_pd2=True).eval()
    m14_b = create_model(NX, NY, NZ, variant="v14", model_size="slim").eval()
    _, st12 = load_v13_to_v14_warmstart(m14_b, m12.state_dict())
    assert st12["sliced_params"] > 0 and st12["dropped_params"] > 0

    # 3. Immediate Step-1 gradients into prior_mlp AND prior_cls_bias when prior != 0, plus FGN ensemble
    m14.train()
    pv = torch.cat([make_prior_vec("air_cavity", batch_size=1), make_prior_vec("ore_body", batch_size=1)], dim=0)
    pred, aux = m14(x, return_aux=True, prior=pv)
    loss = pred.pow(2).mean() + 0.1 * aux["logits"].pow(2).mean()
    loss.backward()
    g_mlp = float(m14.prior_mlp[-1].weight.grad.abs().sum())
    g_cls = float(m14.prior_cls_bias.weight.grad.abs().sum())
    assert g_mlp > 0.0 and g_cls > 0.0, f"Zero prior grads: mlp={g_mlp}, cls={g_cls}"

    # Verify FGN ensemble with prior works and produces distinct draws
    m14.eval()
    with torch.no_grad():
        pk, ak = m14.forward_ensemble(x[:1], k=2, return_aux=True, prior=pv[:1])
    assert pk.shape == (2, 1, 1, NZ, NX, NY) and torch.isfinite(pk).all()
    print(
        f"[PASS] v14 models (slim={counts['slim']/1e6:.2f}M, base={counts['base']/1e6:.2f}M, "
        f"heavy={counts['heavy']/1e6:.2f}M) | exact warmstart dp={dp:.2e} | prior grads mlp={g_mlp:.2e}, cls={g_cls:.2e}"
    )


def test_v14_dataset_batching_and_cli_smoke():
    """Verify BodyTerrainDataset(return_prior=True), prepare_v6_batch paired twins, and train.py CLI smoke."""
    ds = BodyTerrainDataset(
        4, NX, NY, NZ, CELL, CELL, CELL, seed=1234, v6_mode=True,
        aspect_ratios=ASPECT_MULTI, v10_physics=True, v12_physics=True,
        ground_prob=1.0, max_airborne=0.45, ground_clearance_range=(0.30, 0.45),
        return_prior=True, prior_dropout=0.0,
    )
    s0 = ds[0]
    s1 = ds[1]
    assert len(s0) == 8 and s0[7].shape == (PRIOR_DIM,)
    batch = tuple(torch.stack([a, b], dim=0) for a, b in zip(s0, s1))
    op_g = TerrainGravityOperator(NX, NY, NZ, CELL, CELL, CELL, h_min=-25.0)
    op_bank = [op_g for _ in ASPECT_MULTI]
    cap_bank = [SubvoxelCapOperator(NX, NY, CELL, CELL, CELL) for _ in ASPECT_MULTI]
    bop = BatchAspectOperator(op_bank, op_g)
    x, rho, uid, clean, z_obs = prepare_v6_batch(
        batch, op_bank, cap_bank, ASPECT_MULTI, torch.device("cpu"), bop,
        dropout_prob=0.0, use_v7_input=True, in_channels=6, v10_physics=True,
        clean_pair_frac=0.5, step_idx=1, max_nuisance_rel_rms=0.22,
    )
    assert x.shape == (2, 6, NX, NY) and bop.last_prior_vec is not None and bop.last_prior_vec.shape == (2, PRIOR_DIM)
    # Paired clean twin must inherit identical prior vector
    assert float((bop.last_prior_vec[0] - bop.last_prior_vec[1]).abs().max()) == 0.0

    # End-to-end 1-epoch CPU train.py smoke test for v14
    with tempfile.TemporaryDirectory(prefix="v14_train_smoke_") as tmp:
        cmd = [
            sys.executable, os.path.join(_PYTHON_DIR, "train.py"),
            "--variant", "v14", "--model-size", "slim", "--device", "cpu",
            "--epochs", "1", "--steps", "2", "--batch-size", "2", "--n-val", "8",
            "--num-workers", "0", "--vol3d-stride", "0", "--refresh-sec", "0",
            "--save-dir", tmp,
        ]
        p = subprocess.run(cmd, capture_output=True, text=True)
        assert p.returncode == 0, f"v14 train.py smoke failed:\n{p.stdout}\n{p.stderr}"
        assert "prior val" in p.stdout and os.path.exists(os.path.join(tmp, "best_swin3d.pt"))
        ck = torch.load(os.path.join(tmp, "best_swin3d.pt"), map_location="cpu", weights_only=False)
        assert ck["arch"]["variant"] == "v14" and "val_prior_iou" in ck["metrics"]
    print("[PASS] v14 dataset prior sampling, paired-twin batching, and train.py CLI dual-eval smoke verified!")


def test_v14_onnx_and_coreml_export():
    """Verify v14 ONNX export (2-in prior, 3-in FGN+prior, 1-in blind drop-in) + CoreML MLProgram."""
    m14 = create_model(NX, NY, NZ, variant="v14", model_size="slim").eval()
    # Give prior heads non-zero weights so we verify ONNX genuinely responds to prior_vec
    with torch.no_grad():
        m14.prior_mlp[-1].weight.fill_(0.05)
        m14.prior_cls_bias.weight.fill_(0.25)

    x = _make_v14_input(1, seed=42)
    pv_air = make_prior_vec("air_cavity", batch_size=1)
    pv_ore = make_prior_vec("ore_body", batch_size=1)
    z = torch.randn(1, 32, generator=torch.Generator().manual_seed(42))

    with tempfile.TemporaryDirectory(prefix="v14_onnx_") as tmp:
        ck_p = os.path.join(tmp, "v14_slim.pt")
        torch.save({
            "model_state_dict": m14.state_dict(),
            "grid": {"nx": NX, "ny": NY, "nz": NZ, "cell": CELL},
            "arch": dict(V14_SIZE_PRESETS["slim"]),
        }, ck_p)

        # 1. Default 2-input (observation_field + prior_vec), verified on CPU + CoreML
        p2 = os.path.join(tmp, "v14_2in.onnx")
        export_checkpoint_to_onnx(ck_p, p2, opset=17, verify=True, verify_mps=False, fgn_input=False, prior_input=True)
        onnx.checker.check_model(p2)
        sess = ort.InferenceSession(p2, providers=["CPUExecutionProvider"])
        y_air = sess.run(None, {"observation_field": x.numpy(), "prior_vec": pv_air.numpy()})[0]
        y_ore = sess.run(None, {"observation_field": x.numpy(), "prior_vec": pv_ore.numpy()})[0]
        assert float(np.abs(y_air - y_ore).max()) > 1e-3, "Exported ONNX ignored prior_vec!"

        # 2. 3-input FGN + prior (observation_field + z_noise + prior_vec)
        p3 = os.path.join(tmp, "v14_3in_fgn.onnx")
        export_checkpoint_to_onnx(ck_p, p3, opset=17, verify=True, verify_mps=False, fgn_input=True, prior_input=True)
        onnx.checker.check_model(p3)

        # 3. 1-input blind drop-in (--no-prior-input)
        p1 = os.path.join(tmp, "v14_1in_blind.onnx")
        export_checkpoint_to_onnx(ck_p, p1, opset=17, verify=True, verify_mps=False, fgn_input=False, prior_input=False)
        onnx.checker.check_model(p1)
    print("[PASS] v14 ONNX (2-in prior, 3-in FGN+prior, 1-in blind) + ORT CPU + CoreML MLProgram verified!")


if __name__ == "__main__":
    test_v14_presets_sampling_and_bounds_loss()
    test_v14_model_warmstart_parity_and_grads()
    test_v14_dataset_batching_and_cli_smoke()
    test_v14_onnx_and_coreml_export()
    print("ALL v14 GEOLOGICAL-PRIOR SURFACE-GZ TESTS PASSED!")
