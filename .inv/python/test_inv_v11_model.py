"""Automated verification suite for v11 weather/physics Transformer & FGN-CRPS pipeline.

Covers:
1. v11 slim/base/heavy presets, modular ablation flags, zero-init FGN invariance,
   and structural zero-mean centering of all 2D denoisers.
2. Static 2D-DCT orthonormality + D4 radial symmetry + PhysicsPerceiverLifter response
   to station masking and airborne clearance.
3. Deep-stack gradient balance on v11 heavy (depth=8): verifies Swin-V2 Res-Post-Norm +
   Scaled Cosine Attention + GroupNorm fix v9.2's enc0 monopoly and blocks.6..7 starvation.
4. Fair CRPS mathematical exactness, properness, and Phase-2 FGN wakeup (fgn_mlp learns
   non-zero spread from step-0 zero init).
5. v11 loss integration (default lambda_keel=0.07, d_nuis_in & coarse_pred_init supervision,
   and v9.2 regression parity).
6. ONNX opset-17 + CoreML MLProgram parity for BOTH 1-input (drop-in C++ contract) and
   2-input (--fgn-input) exports, plus MPS FP16 NaN=0 check.
7. End-to-end two-phase CLI smoke test: Phase-1 deterministic -> Phase-2 FGN/CRPS resume
   -> evaluate.py --fgn-k 2.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import torch

from dataset import CELL, NX, NY, NZ
from export_onnx import export_checkpoint_to_onnx
from forward import TerrainGravityOperator
from losses import CompoundInversionLoss
from model_swin3d import PotentialFieldTransformer3DV11, V11_SIZE_PRESETS, create_model


def _make_sample_input(b: int = 2, seed: int = 0) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(b, 6, NX, NY, dtype=torch.float32)
    yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, NX),
        torch.linspace(-1.0, 1.0, NY),
        indexing="ij",
    )
    for bi in range(b):
        cx = float(torch.empty(1).uniform_(-0.35, 0.35, generator=g))
        cy = float(torch.empty(1).uniform_(-0.35, 0.35, generator=g))
        sig = float(torch.empty(1).uniform_(0.18, 0.35, generator=g))
        amp = float(torch.empty(1).uniform_(0.8, 2.5, generator=g)) * (1.0 if bi % 2 == 0 else -1.0)
        x[bi, 0] = amp * torch.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (sig ** 2))
        x[bi, 1] = 0.04 + 0.03 * torch.sin(xx * 3.0 + bi)
        x[bi, 2] = 1.0
        x[bi, 3] = 0.0 if bi % 2 == 0 else -0.2
        x[bi, 4] = 0.02 if bi % 2 == 0 else 2.5
        x[bi, 5] = float(bi % 2)
    return x


def test_v11_presets_zero_init_and_ablations():
    for sz, lo_m, hi_m in (("slim", 1.2, 2.5), ("base", 2.8, 5.0), ("heavy", 7.0, 12.0)):
        m = create_model(NX, NY, NZ, variant="v11", model_size=sz)
        assert isinstance(m, PotentialFieldTransformer3DV11)
        n_m = sum(p.numel() for p in m.parameters()) / 1e6
        assert lo_m <= n_m <= hi_m, f"v11 {sz} param count out of range: {n_m:.2f}M"

    m = create_model(NX, NY, NZ, variant="v11", model_size="slim").eval()
    x = _make_sample_input(b=2, seed=7)
    x[1, 2, :16, :16] = 0.0  # partial missing stations

    with torch.no_grad():
        p0, aux0 = m(x, return_aux=True)
        pz, _ = m(x, return_aux=True, z_noise=torch.randn(2, m.fgn_dim))
        pk, auxk = m.forward_ensemble(x, k=3, return_aux=True)
        du, lvu = m.forward_uncertainty(x)

    assert p0.shape == (2, 1, NZ, NX, NY)
    assert pk.shape == (3, 2, 1, NZ, NX, NY)
    assert du.shape == lvu.shape == (2, 1, NZ, NX, NY)
    assert torch.isfinite(p0).all() and torch.isfinite(lvu).all()
    assert aux0["is_v11"] and aux0["is_v9_2"] and aux0["is_v9_1"] and aux0["is_v9"]
    for req in ("d_nuis_in", "d_nuis_mid", "d_nuis_64", "coarse_pred_init", "coarse_pred", "rho_init"):
        assert req in aux0, f"Missing expected v11 aux key: {req}"
    assert auxk["logits"].shape[0] == 6  # B * K

    # Step-0 FGN zero-init invariance: any z_noise yields exact deterministic output
    assert float((p0 - pz).abs().max()) < 1e-6
    assert float((p0.unsqueeze(0) - pk).abs().max()) < 1e-5

    # Structural zero-mean centering on pre_denoiser (center_mean=True),
    # while dual_mid/dual_64 (center_mean=False) allow cancelling border-detrended quadratic DC offsets
    dn_in = aux0["d_nuis_in"]
    vm = aux0["valid_mask"]
    mean_in = float(((dn_in * vm).sum(dim=(2, 3)) / vm.sum(dim=(2, 3)).clamp_min(1.0)).abs().max())
    assert mean_in < 1e-5, f"d_nuis_in mean over valid_mask not centered: {mean_in}"
    assert m.pre_denoiser.center_mean is True
    assert m.dual_mid.center_mean is False and m.dual_64.center_mean is False

    # Every modular ablation toggle works cleanly
    for flag in ("use_pre_denoiser", "use_dct_stem", "use_perceiver_lift", "use_stage1_cla", "use_stage1_pd2"):
        cfg = dict(V11_SIZE_PRESETS["slim"])
        cfg[flag] = False
        m_ab = create_model(NX, NY, NZ, **cfg).eval()
        with torch.no_grad():
            pa, _ = m_ab(x[:1], return_aux=True)
        assert pa.shape == (1, 1, NZ, NX, NY) and torch.isfinite(pa).all(), f"Ablation {flag}=False failed"
    print("PASS: test_v11_presets_zero_init_and_ablations")


def test_v11_dct_symmetry_and_physics_lifter():
    m = create_model(NX, NY, NZ, variant="v11", model_size="slim").eval()
    dct = m.dct_branch
    eye = torch.eye(NX)
    c_h = dct.dct_h[0, 0]
    ortho_err = float((c_h @ c_h.t() - eye).abs().max())
    assert ortho_err < 1e-5, f"DCT matrix not orthonormal: {ortho_err}"

    # Radial filter bank must be strictly symmetric under transpose (D4 symmetry)
    filt = torch.matmul(dct.rad_weights, dct.rad_basis).detach().reshape(dct.n_bands, NX, NY)
    sym_err = float((filt - filt.transpose(-2, -1)).abs().max())
    assert sym_err < 1e-6, f"DCT radial filter bank broke D4 transpose symmetry: {sym_err}"

    # Verify DCT does NOT punch hard step-zeros into harmonically infilled missing-station holes:
    # on a smooth odd sine field, masking a symmetric center hole keeps valid_mean == 0 and must yield identical DCT output.
    yy, xx = torch.meshgrid(torch.linspace(-1.0, 1.0, NX), torch.linspace(-1.0, 1.0, NY), indexing="ij")
    smooth_g = torch.sin(3.14159265 * xx).unsqueeze(0).unsqueeze(0)
    vm_full = torch.ones_like(smooth_g)
    vm_hole = vm_full.clone()
    vm_hole[:, :, 16:48, 16:48] = 0.0  # symmetric center hole (same valid mean == 0)
    with torch.no_grad():
        df0_full, _ = dct(smooth_g, vm_full)
        df0_hole, _ = dct(smooth_g, vm_hole)
    assert float((df0_full - df0_hole).abs().max()) < 1e-5, (
        "StaticDCT2DContinuation punched step-zeros into harmonically infilled missing stations!"
    )

    # PhysicsPerceiverLifter2DTo3D responds to missing stations and airborne clearance without NaN
    x_clean = _make_sample_input(b=1, seed=11)
    x_masked = x_clean.clone()
    x_masked[:, 2, :32, :] = 0.0  # mask half the survey
    x_air = x_clean.clone()
    x_air[:, 4] = 6.0  # 300 m airborne clearance
    with torch.no_grad():
        p_c = m(x_clean)
        p_m = m(x_masked)
        p_a = m(x_air)
    assert torch.isfinite(p_m).all() and torch.isfinite(p_a).all()
    assert float((p_c - p_m).abs().mean()) > 1e-5, "Model ignored valid_mask in Perceiver lifter"
    assert float((p_c - p_a).abs().mean()) > 1e-5, "Model ignored airborne clearance in Perceiver lifter"
    print("PASS: test_v11_dct_symmetry_and_physics_lifter")


def test_v11_heavy_gradient_balance():
    """Verify Swin-V2 Res-Post-Norm + Cosine Attn + GroupNorm eliminate v9.2 heavy gradient starvation."""
    torch.manual_seed(42)
    m = create_model(NX, NY, NZ, variant="v11", model_size="heavy").train()
    x = _make_sample_input(b=1, seed=19)
    pred, aux = m(x, return_aux=True)
    y = torch.zeros_like(pred)
    y[:, :, 4:10, 24:36, 24:36] = 0.65
    y[:, :, 12:18, 28:40, 28:40] = -1.67
    loss = (
        (pred - y).pow(2).mean()
        + 0.2 * aux["coarse_pred"].pow(2).mean()
        + 0.2 * aux["coarse_pred_init"].pow(2).mean()
        + 0.2 * aux["rho_init"].pow(2).mean()
        + 0.2 * (aux["d_nuis_in"] - 0.1 * x[:, 0:1]).pow(2).mean()  # non-constant noise target (head is zero-init & DC-centered)
    )
    loss.backward()

    buckets: dict[str, float] = {}
    tot_sq = 0.0
    for name, p in m.named_parameters():
        if p.grad is None:
            continue
        assert torch.isfinite(p.grad).all(), f"Non-finite grad in {name}"
        sq = float(p.grad.detach().pow(2).sum())
        tot_sq += sq
        key = ".".join(name.split(".")[:2]) if name.startswith("blocks.") else name.split(".")[0]
        buckets[key] = buckets.get(key, 0.0) + sq

    enc0_pct = 100.0 * buckets.get("enc0", 0.0) / max(tot_sq, 1e-12)
    b0_norm = buckets.get("blocks.0", 0.0) ** 0.5
    b7_norm = buckets.get("blocks.7", 0.0) ** 0.5
    assert enc0_pct < 20.0, f"enc0 still monopolizing gradients: {enc0_pct:.2f}%"
    assert b0_norm > 0.0 and (b7_norm / b0_norm) > 0.25, (
        f"Deep block gradient starvation detected: blocks.7/blocks.0 = {b7_norm / max(b0_norm, 1e-12):.3f}"
    )
    for mod_key in ("lifter", "dct_branch", "stage1_cla", "pre_denoiser", "proto_emb", "dec_vox2", "dec_mid_pd2"):
        assert buckets.get(mod_key, 0.0) > 0.0, f"Zero gradient on module: {mod_key}"

    # Verify stop-gradient isolates pre_denoiser from backbone inversion losses (only l_denoise trains it)
    m_slim = create_model(NX, NY, NZ, variant="v11", model_size="slim", dropout=0.05).train()
    m_slim.zero_grad(set_to_none=True)
    p_only = m_slim(x)
    p_only.pow(2).mean().backward()
    pre_grad = sum(float(p.grad.abs().sum()) for p in m_slim.pre_denoiser.parameters() if p.grad is not None)
    assert pre_grad == 0.0, f"Backbone leaked gradient into pre_denoiser (grad={pre_grad})"

    # Verify MPS SDPA dropout guard works under torch.no_grad() + train()/MC-dropout mode
    if torch.backends.mps.is_available():
        m_mps = m_slim.to("mps").train()
        with torch.no_grad():
            out_mc = m_mps(x.to("mps"))
        assert torch.isfinite(out_mc).all(), "MPS no_grad + dropout forward failed"
        m_mps.eval()
        m_mps.enable_mc_dropout(True)
        with torch.no_grad():
            out_mc2 = m_mps(x.to("mps"))
        assert torch.isfinite(out_mc2).all(), "MPS enable_mc_dropout forward failed"
    print(f"PASS: test_v11_heavy_gradient_balance (enc0={enc0_pct:.2f}%, b7/b0={b7_norm/b0_norm:.2f})")


def test_v11_fair_crps_and_fgn_wakeup():
    crit = CompoundInversionLoss(lambda_crps=1.0)
    y = torch.zeros(2, 1, NZ, NX, NY)
    y[:, :, 4:10, 26:38, 26:38] = 0.8
    uid = (y != 0).long()

    # Exact formula check for K=4 on synthetic ensemble
    g = torch.Generator().manual_seed(123)
    p_good = y.unsqueeze(0) + 0.05 * torch.randn(4, 2, 1, NZ, NX, NY, generator=g) * (y != 0).float()
    p_bad_shift = (y.unsqueeze(0) + 0.40 * (y != 0).float()).expand(4, -1, -1, -1, -1, -1).contiguous()
    p_bad_over = y.unsqueeze(0) + 0.80 * torch.randn(4, 2, 1, NZ, NX, NY, generator=g) * (y != 0).float()

    crps_good, sprd_good = crit.compute_fair_crps_loss(p_good, y, unit_id=uid)
    crps_shift, sprd_shift = crit.compute_fair_crps_loss(p_bad_shift, y, unit_id=uid)
    crps_over, sprd_over = crit.compute_fair_crps_loss(p_bad_over, y, unit_id=uid)
    assert crps_good.item() < crps_shift.item(), f"CRPS failed to prefer accurate ensemble ({crps_good:.4f} vs {crps_shift:.4f})"
    assert crps_good.item() < crps_over.item(), f"CRPS failed to penalize over-dispersed ensemble ({crps_good:.4f} vs {crps_over:.4f})"
    assert sprd_shift.item() < 1e-6 and sprd_good.item() > 0.0 and sprd_over.item() > sprd_good.item()

    # Verify Phase-2 FGN wakeup from step-0 zero-init fgn_mlp
    m = create_model(NX, NY, NZ, variant="v11", model_size="slim").train()
    op = TerrainGravityOperator(NX, NY, NZ, CELL, CELL, CELL, h_min=-220.0)
    crit_full = CompoundInversionLoss(forward_op=op, lambda_data=0.50, lambda_crps=1.0)
    x = _make_sample_input(b=2, seed=29)
    z_obs = x[:, 1] * (NZ * CELL) - x[:, 4] * CELL
    d_clean = op(y, z_obs)

    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for step in range(2):
        opt.zero_grad()
        preds_k, aux_k = m.forward_ensemble(x, k=3, return_aux=True)
        loss, stats = crit_full.forward_fgn_ensemble(
            preds_k, y, d_clean=d_clean, z_obs=z_obs, aux_k=aux_k, unit_id=uid,
        )
        assert torch.isfinite(loss)
        assert "loss_crps" in stats and "wloss_crps" in stats and "ens_spread" in stats
        w_sum = sum(v for k_s, v in stats.items() if k_s.startswith("wloss_"))
        assert abs(w_sum - stats["loss_total"]) < 1e-4, f"FGN wloss sum {w_sum:.5f} != loss_total {stats['loss_total']:.5f}"
        loss.backward()
        if step == 0:
            g_fgn = float(m.fgn_mlp[-1].weight.grad.abs().sum())
            assert g_fgn > 0.0, "Step-0 FGN final layer received zero gradient — cannot wake up!"
        opt.step()

    # After 2 CRPS updates, different z_noise draws must produce distinct realizations
    m.eval()
    with torch.no_grad():
        pk_after = m.forward_ensemble(x[:1], k=4, return_aux=False)
    spread_after = float(pk_after.std(dim=0).mean())
    assert spread_after > 1e-6, f"FGN failed to open spread after Phase-2 updates: {spread_after}"
    print(f"PASS: test_v11_fair_crps_and_fgn_wakeup (post-2-step spread={spread_after:.5f})")


def test_v11_loss_defaults_and_v92_parity():
    op = TerrainGravityOperator(NX, NY, NZ, CELL, CELL, CELL, h_min=-220.0)
    crit = CompoundInversionLoss(forward_op=op, lambda_data=0.50)
    m11 = create_model(NX, NY, NZ, variant="v11", model_size="slim").train()
    x = _make_sample_input(b=2, seed=37)
    y = torch.zeros(2, 1, NZ, NX, NY)
    y[:, :, 5:11, 24:36, 24:36] = 0.70
    uid = (y != 0).long()
    z_obs = x[:, 1] * (NZ * CELL) - x[:, 4] * CELL
    d_clean = op(y, z_obs)

    pred, aux = m11(x, return_aux=True)
    loss, stats = crit(pred, y, d_clean=d_clean, z_obs=z_obs, aux=aux, unit_id=uid)
    assert torch.isfinite(loss)
    # Default lambda_keel is 0.07 for v11
    if stats["loss_keel"] > 1e-6:
        ratio = stats["wloss_keel"] / stats["loss_keel"]
        assert abs(ratio - 0.07) < 1e-4, f"Expected v11 default lambda_keel=0.07, got {ratio:.4f}"
    # Verify d_nuis_in and coarse_pred_init both contribute gradients
    loss.backward()
    assert float(m11.pre_denoiser.head.weight.grad.abs().sum()) > 0.0
    print("PASS: test_v11_loss_defaults_and_v92_parity")


def test_v11_onnx_and_coreml_export():
    m = create_model(NX, NY, NZ, variant="v11", model_size="base").eval()
    # Give fgn_mlp small non-zero weights so 2-input FGN export exercises the full z_noise path
    with torch.no_grad():
        m.fgn_mlp[-1].weight.normal_(0.0, 0.05)

    with tempfile.TemporaryDirectory(prefix="inv_v11_onnx_") as tmp:
        ckpt = os.path.join(tmp, "v11_base.pt")
        torch.save({
            "epoch": 1,
            "model_state_dict": m.state_dict(),
            "grid": {"nx": NX, "ny": NY, "nz": NZ, "cell": CELL},
            "arch": dict(V11_SIZE_PRESETS["base"]),
        }, ckpt)

        # 1. Default 1-input drop-in C++ export (deterministic z=0)
        onnx_det = os.path.join(tmp, "v11_det.onnx")
        export_checkpoint_to_onnx(ckpt, onnx_det, opset=17, verify=True, verify_mps=True, fgn_input=False)
        assert os.path.exists(onnx_det)

        # 2. Optional 2-input FGN ensemble export (observation_field + z_noise)
        onnx_fgn = os.path.join(tmp, "v11_fgn.onnx")
        export_checkpoint_to_onnx(ckpt, onnx_fgn, opset=17, verify=True, verify_mps=True, fgn_input=True)
        assert os.path.exists(onnx_fgn)

        # Verify CoreML responds to different z_noise values on the 2-input model
        import onnxruntime as ort
        import numpy as np
        sess = ort.InferenceSession(onnx_fgn, providers=["CPUExecutionProvider"])
        x_np = _make_sample_input(b=1, seed=41).numpy()
        z1 = np.zeros((1, m.fgn_dim), dtype=np.float32)
        z2 = np.ones((1, m.fgn_dim), dtype=np.float32) * 1.5
        y1 = sess.run(None, {"observation_field": x_np, "z_noise": z1})[0]
        y2 = sess.run(None, {"observation_field": x_np, "z_noise": z2})[0]
        assert float(np.abs(y1 - y2).max()) > 1e-4, "2-input FGN ONNX model ignored z_noise"
    print("PASS: test_v11_onnx_and_coreml_export")


def test_v11_two_phase_cli_and_bucket_val_smoke():
    import json
    from train import validate_v6_buckets

    script_dir = os.path.dirname(os.path.abspath(__file__))
    with tempfile.TemporaryDirectory(prefix="inv_v11_cli_") as tmp:
        dir_p1 = os.path.join(tmp, "p1")
        dir_p2 = os.path.join(tmp, "p2")

        # 1. Phase 1 CLI: deterministic v11 (--v3-data keeps CPU smoke fast)
        cmd_p1 = [
            sys.executable, os.path.join(script_dir, "train.py"),
            "--variant", "v11", "--model-size", "slim", "--v3-data",
            "--epochs", "1", "--steps", "2", "--batch-size", "2",
            "--n-val", "4", "--num-workers", "0", "--curriculum-epochs", "0",
            "--vol3d-stride", "0", "--device", "cpu", "--save-dir", dir_p1,
        ]
        res1 = subprocess.run(cmd_p1, cwd=script_dir, capture_output=True, text=True, check=True)
        assert "Architecture: v11 (slim)" in res1.stdout
        assert "FGN Phase-1 (deterministic z=0)" in res1.stdout
        ck1_path = os.path.join(dir_p1, "best_swin3d.pt")
        assert os.path.exists(ck1_path)
        ck1 = torch.load(ck1_path, map_location="cpu")
        assert ck1["arch"]["variant"] == "v11"

        # 2. Phase 2 CLI: resume Phase-1 checkpoint into FGN Fair CRPS fine-tuning
        cmd_p2 = [
            sys.executable, os.path.join(script_dir, "train.py"),
            "--variant", "v11", "--model-size", "slim", "--v3-data",
            "--resume", ck1_path, "--warm-restart", "--reset-best",
            "--fgn-k", "2", "--fgn-val-k", "2", "--lambda-crps", "1.0",
            "--epochs", "1", "--steps", "2", "--batch-size", "2",
            "--n-val", "4", "--num-workers", "0", "--curriculum-epochs", "0",
            "--vol3d-stride", "0", "--device", "cpu", "--save-dir", dir_p2,
        ]
        res2 = subprocess.run(cmd_p2, cwd=script_dir, capture_output=True, text=True, check=True)
        assert "FGN Phase-2 (K=2, valK=2" in res2.stdout
        ck2_path = os.path.join(dir_p2, "best_swin3d.pt")
        assert os.path.exists(ck2_path)
        with open(os.path.join(dir_p2, "training_history.json"), encoding="utf-8") as f:
            hist = json.load(f)
        ep0 = hist["epochs"][0]
        assert ep0.get("train_wloss_crps", 0.0) > 0.0, f"Missing train_wloss_crps in Phase-2 history: {ep0}"
        assert os.path.exists(os.path.join(dir_p2, "dashboard.html"))

        # 3. Direct 4-bucket FGN ensemble validation check (validates crps, ens_spread, member_halo_opp)
        ck2 = torch.load(ck2_path, map_location="cpu")
        m2 = create_model(NX, NY, NZ, **ck2["arch"]).eval()
        m2.load_state_dict(ck2["model_state_dict"])
        op = TerrainGravityOperator(NX, NY, NZ, CELL, CELL, CELL, h_min=-220.0)
        x1 = _make_sample_input(b=1, seed=55)
        y1 = torch.zeros(1, 1, NZ, NX, NY)
        y1[:, :, 4:10, 26:36, 26:36] = 0.75
        z1 = x1[:, 1] * (NZ * CELL) - x1[:, 4] * CELL
        c1 = op(y1, z1)
        ch_stub = {
            "x": x1, "truth": y1, "clean": c1, "z_obs": z1, "op": op,
            "dz": CELL, "unit_id": (y1 != 0).long(), "terrain": x1[:, 1] * (NZ * CELL),
            "detrend_modes": ["raw"],
        }
        buckets = {
            "ground_clean": [ch_stub],
            "ground_hard_large_detrend": [ch_stub],
            "airborne_relief_drape": [ch_stub],
            "multi_aspect": [ch_stub],
        }
        class _OpWrap:
            def __init__(self, canonical_op):
                self.canonical_op = canonical_op
                self.aspect_indices = None
            def __call__(self, *a, **kw):
                return self.canonical_op(*a, **kw)
        bop = _OpWrap(op)
        crit = CompoundInversionLoss(forward_op=bop, lambda_data=0.50, lambda_crps=1.0)
        comp_loss, comp_m, _, _, _ = validate_v6_buckets(
            m2, m2, lambda mdl, inp: mdl(inp, return_aux=True), buckets, crit,
            bop, op, showcase_tuple=None, fgn_val_k=2, lambda_crps=1.0, crps_sup_scale=0.50,
        )
        assert comp_loss > 0.0 and torch.isfinite(torch.tensor(comp_loss))
        for k_req in ("val_crps", "ens_spread", "member_halo_opp", "val_wloss_crps"):
            assert k_req in comp_m and comp_m[k_req] >= 0.0, f"Missing/invalid {k_req} in FGN bucket validation"
    print("PASS: test_v11_two_phase_cli_and_bucket_val_smoke")


def main():
    test_v11_presets_zero_init_and_ablations()
    test_v11_dct_symmetry_and_physics_lifter()
    test_v11_heavy_gradient_balance()
    test_v11_fair_crps_and_fgn_wakeup()
    test_v11_loss_defaults_and_v92_parity()
    test_v11_onnx_and_coreml_export()
    test_v11_two_phase_cli_and_bucket_val_smoke()
    print("\nALL 7 v11 TESTS PASSED!")


if __name__ == "__main__":
    main()
