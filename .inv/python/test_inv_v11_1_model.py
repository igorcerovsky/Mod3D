"""Automated CPU verification suite for v11.1 Tier-A upgrades & v11 -> v11.1 warm-start.

Strictly CPU-only so it runs safely alongside active MPS training.
"""

import os
import subprocess
import sys
import tempfile
import numpy as np
import torch

from dataset import CELL, NX, NY, NZ, build_v7_input
from export_onnx import export_checkpoint_to_onnx
from forward import TerrainGravityOperator
from losses import CompoundInversionLoss
from model_swin3d import V11_1_SIZE_PRESETS, create_model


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


def test_v11_1_presets_and_warmstart_exact_parity():
    counts = {}
    for sz in ("slim", "base", "heavy"):
        m = create_model(NX, NY, NZ, variant="v11.1", model_size=sz)
        counts[sz] = sum(p.numel() for p in m.parameters())
    print(
        f"[PASS] v11.1 presets params: slim={counts['slim']/1e6:.2f}M, "
        f"base={counts['base']/1e6:.2f}M, heavy={counts['heavy']/1e6:.2f}M"
    )

    # Exact step-0 bit-identical parity when migrating v11 -> v11.1 (with s_eff + xy_attn + spatial_fgn + l2_bp)
    torch.manual_seed(11)
    m11 = create_model(NX, NY, NZ, variant="v11", model_size="slim").eval()
    m11_1_exact = create_model(
        NX, NY, NZ, variant="v11.1", model_size="slim",
        use_eq_denoiser=False, use_dct_taper=False,
        use_s_eff=True, use_stage1_xy_attn=True, use_spatial_fgn=True, use_l2_bp=True,
    ).eval()
    m11_1_exact.load_state_dict(m11.state_dict(), strict=True)

    x = _make_dummy_v7_input(b=2, seed=5)
    with torch.no_grad():
        p0, lv0 = m11.forward_uncertainty(x)
        p1, lv1 = m11_1_exact.forward_uncertainty(x)
        diff_p = float((p0 - p1).abs().max().item())
        diff_lv = float((lv0 - lv1).abs().max().item())
    assert diff_p < 1e-5 and diff_lv < 1e-5, f"Step-0 warm-start mismatch: p={diff_p}, lv={diff_lv}"
    print(f"[PASS] Exact step-0 v11 -> v11.1 (+s_eff+xy_attn+spatial_fgn+l2_bp) diff: pred={diff_p:.2e}, logvar={diff_lv:.2e}")

    # Full v11.1 default (including Option C EqLayer + DCT taper) auto-migrates from v11 on strict=True!
    m11_1_full = create_model(NX, NY, NZ, variant="v11.1", model_size="slim").eval()
    m11_1_full.load_state_dict(m11.state_dict(), strict=True)
    with torch.no_grad():
        pf, lvf, auxf = m11_1_full.decode_3d(m11_1_full.encode_2d(x), return_aux=True, return_logvar=True)
    assert auxf["is_v11_1"] is True
    assert torch.isfinite(pf).all() and torch.isfinite(lvf).all()
    print("[PASS] Full v11 -> v11.1 (with Option C EqLayer + DCT taper) strict=True migration clean")


def test_real_v11_heavy_checkpoint_migration():
    ckpt_path = os.path.join(os.path.dirname(__file__), "checkpoints_v11_heavy", "best_swin3d.pt")
    if not os.path.exists(ckpt_path):
        print("[SKIP] checkpoints_v11_heavy/best_swin3d.pt not found")
        return
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck.get("ema_state_dict") or ck["model_state_dict"]
    x = _make_dummy_v7_input(b=1, seed=7)
    for use_l2 in (False, True):
        m = create_model(NX, NY, NZ, variant="v11.1", model_size="heavy", use_l2_bp=use_l2).eval()
        m.load_state_dict(sd, strict=True)
        with torch.no_grad():
            p, lv = m.forward_uncertainty(x)
        assert torch.isfinite(p).all() and torch.isfinite(lv).all()
        assert float(p.abs().max()) > 0.01
    print("[PASS] Real checkpoints_v11_heavy/best_swin3d.pt migrated cleanly into v11.1 heavy (l2_bp=False & True)")


def test_gradients_isolation_wakeup_and_decoupled_loss():
    torch.manual_seed(21)
    op = TerrainGravityOperator(NX, NY, NZ, CELL, CELL, CELL, h_min=-220.0)
    crit = CompoundInversionLoss(
        forward_op=op, lambda_coherence=0.12, lambda_keel=0.07, lambda_denoise=0.18, lambda_crps=1.0,
    )
    m = create_model(NX, NY, NZ, variant="v11.1", model_size="slim", use_l2_bp=True).train()
    x = _make_dummy_v7_input(b=2, seed=9)
    rho = torch.zeros(2, 1, NZ, NX, NY)
    rho[0, 0, 5:10, 26:36, 26:36] = 0.85
    rho[1, 0, 3:7, 28:34, 28:34] = -1.67
    uid = (rho != 0).long()
    terr_m = x[:, 1] * (NZ * CELL)
    z_obs = terr_m - x[:, 4] * CELL
    clean = op(rho, z_obs)

    # 1. Stop-grad check: pred-only loss must produce ZERO gradient in pre_denoiser
    m.zero_grad()
    pred, aux = m(x, return_aux=True)
    pred.pow(2).mean().backward()
    pre_grad_from_pred = max(
        (p.grad.abs().max().item() if p.grad is not None else 0.0)
        for p in m.pre_denoiser.parameters()
    )
    assert pre_grad_from_pred == 0.0, f"pre_denoiser leaked grad from pred: {pre_grad_from_pred}"

    # 2. Full Phase-1 loss: pre_denoiser, stage1_xy_attn.ls, res_bp_mid[:,2], res_vox_3d[:,2] must all wake up
    m.zero_grad()
    pred, aux = m(x, return_aux=True)
    loss, stats = crit(pred, rho, d_clean=clean, z_obs=z_obs, aux=aux, unit_id=uid)
    wsum = sum(v for k, v in stats.items() if k.startswith("wloss_"))
    assert abs(wsum - stats["loss_total"]) < 1e-4, f"wloss sum mismatch: {wsum} vs {stats['loss_total']}"
    loss.backward()

    pre_grad = max(p.grad.abs().max().item() for p in m.pre_denoiser.parameters() if p.requires_grad and p.grad is not None)
    xy_ls_grad = m.stage1_xy_attn.post_xy.ls.grad.abs().max().item()
    bp_mid_l2_grad = m.res_bp_mid.weight.grad[:, 2].abs().max().item()
    bp_vox_l2_grad = m.res_vox_3d.weight.grad[:, 2].abs().max().item()
    assert pre_grad > 1e-6, f"pre_denoiser dead: {pre_grad}"
    assert xy_ls_grad > 1e-6, f"stage1_xy_attn.ls dead: {xy_ls_grad}"
    assert bp_mid_l2_grad > 1e-6 and bp_vox_l2_grad > 1e-6, "L2 BP 3rd channel dead"
    print(
        f"[PASS] Phase-1 grads: stop-grad=0.0, pre_eq={pre_grad:.2e}, xy_ls={xy_ls_grad:.2e}, "
        f"l2_mid={bp_mid_l2_grad:.2e}, l2_vox={bp_vox_l2_grad:.2e}, wloss_sum_err={abs(wsum-stats['loss_total']):.1e}"
    )

    # 3. Phase-2 FGN Fair-CRPS: spatial FGN projection must wake up and wloss_* must sum cleanly
    m.zero_grad()
    preds_k, aux_k = m.forward_ensemble(x, k=2, return_aux=True)
    loss2, stats2 = crit.forward_fgn_ensemble(preds_k, rho, d_clean=clean, z_obs=z_obs, aux_k=aux_k, unit_id=uid)
    wsum2 = sum(v for k, v in stats2.items() if k.startswith("wloss_"))
    assert abs(wsum2 - stats2["loss_total"]) < 1e-4, f"Phase-2 wloss sum mismatch: {wsum2} vs {stats2['loss_total']}"
    loss2.backward()
    sp_grad = m.fgn_spatial_proj.weight.grad.abs().max().item()
    assert sp_grad > 1e-7, f"fgn_spatial_proj dead in Phase 2: {sp_grad}"
    print(f"[PASS] Phase-2 Fair-CRPS: spatial_fgn grad={sp_grad:.2e}, wloss_sum_err={abs(wsum2-stats2['loss_total']):.1e}")


def test_v11_1_onnx_export_and_fp16():
    torch.manual_seed(33)
    m = create_model(NX, NY, NZ, variant="v11.1", model_size="slim", use_l2_bp=True).eval()
    x = _make_dummy_v7_input(b=1, seed=12)

    # CPU FP16 NaN=0 check
    m16 = create_model(NX, NY, NZ, variant="v11.1", model_size="slim", use_l2_bp=True).eval()
    m16.load_state_dict(m.state_dict())
    m16.half()
    with torch.no_grad():
        p16, lv16 = m16.forward_uncertainty(x.half(), z_noise=torch.randn(1, 32).half())
    assert int(torch.isnan(p16).sum() + torch.isnan(lv16).sum() + torch.isinf(p16).sum() + torch.isinf(lv16).sum()) == 0

    with tempfile.TemporaryDirectory() as td:
        ckpt = os.path.join(td, "v11_1_slim.pt")
        arch = dict(V11_1_SIZE_PRESETS["slim"])
        arch["use_l2_bp"] = True
        torch.save({
            "model_state_dict": m.state_dict(),
            "arch": arch,
            "grid": {"nx": NX, "ny": NY, "nz": NZ, "cell": CELL},
        }, ckpt)

        # 1-input C++ drop-in export + 2-input FGN export (strictly CPU ORT verification -> zero GPU/MPS touch!)
        import onnx
        import onnxruntime as ort

        out1 = os.path.join(td, "v11_1_det.onnx")
        out2 = os.path.join(td, "v11_1_fgn.onnx")
        export_checkpoint_to_onnx(ckpt, out1, opset=17, verify=False, verify_mps=False, fgn_input=False)
        export_checkpoint_to_onnx(ckpt, out2, opset=17, verify=False, verify_mps=False, fgn_input=True)
        z_test = torch.randn(1, 32, generator=torch.Generator().manual_seed(42))
        with torch.no_grad():
            p_det, lv_det = m.forward_uncertainty(x)
            p_fgn, lv_fgn = m.forward_uncertainty(x, z_noise=z_test)

        forbidden = {"RFFT", "DFT", "Roll", "Einsum", "Loop", "If", "ScatterND", "GatherND"}
        for tag, path, feed, ref_p, ref_lv in [
            ("1-input det", out1, {"observation_field": x.numpy()}, p_det, lv_det),
            ("2-input fgn", out2, {"observation_field": x.numpy(), "z_noise": z_test.numpy()}, p_fgn, lv_fgn),
        ]:
            om = onnx.load(path)
            onnx.checker.check_model(om)
            bad = forbidden.intersection({n.op_type for n in om.graph.node})
            assert not bad, f"Forbidden ops in {tag}: {bad}"
            sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            yo_p, yo_lv = sess.run(None, feed)
            err_p = float(np.abs(yo_p - ref_p.numpy()).max() / (np.abs(ref_p.numpy()).max() + 1e-12))
            err_lv = float(np.abs(yo_lv - ref_lv.numpy()).max() / (np.abs(ref_lv.numpy()).max() + 1e-12))
            assert err_p < 1e-3 and err_lv < 1e-3, f"ORT CPU mismatch ({tag}): p={err_p}, lv={err_lv}"
        print(
            f"[PASS] v11.1 1-input ({os.path.getsize(out1)/1e6:.1f} MB) & "
            f"2-input ({os.path.getsize(out2)/1e6:.1f} MB) ONNX opset-17 + ORT CPU + FP16 NaN=0"
        )


def test_v11_to_v11_1_cli_warmstart_smoke():
    """End-to-end CLI smoke test: v11 -> v11.1 warm-start with --freeze-backbone-epochs 1 and --use-l2-bp."""
    py = sys.executable
    script = os.path.join(os.path.dirname(__file__), "train.py")
    with tempfile.TemporaryDirectory() as td:
        d11 = os.path.join(td, "ck_v11")
        d11_1 = os.path.join(td, "ck_v11_1")
        d11_1_fgn = os.path.join(td, "ck_v11_1_fgn")

        # 1. Create a 1-epoch v11 checkpoint
        r1 = subprocess.run([
            py, script, "--variant", "v11", "--model-size", "slim", "--v3-data",
            "--epochs", "1", "--steps", "2", "--batch-size", "2", "--n-val", "4",
            "--num-workers", "0", "--device", "cpu", "--save-dir", d11,
        ], capture_output=True, text=True, check=True)
        assert os.path.exists(os.path.join(d11, "best_swin3d.pt"))

        # 2. Warm-start v11.1 from v11 with --freeze-backbone-epochs 1 + --use-l2-bp (2 epochs -> freeze ep1, unfreeze ep2)
        r2 = subprocess.run([
            py, script, "--variant", "v11.1", "--model-size", "slim", "--v3-data",
            "--resume", os.path.join(d11, "best_swin3d.pt"), "--warm-restart", "--reset-best",
            "--freeze-backbone-epochs", "1", "--use-l2-bp",
            "--epochs", "2", "--steps", "2", "--batch-size", "2", "--n-val", "4",
            "--num-workers", "0", "--device", "cpu", "--save-dir", d11_1,
        ], capture_output=True, text=True, check=True)
        assert "backbone frozen for pre_denoiser warmup" in r2.stdout
        assert "unfroze full backbone after pre_denoiser warmup" in r2.stdout
        ck2 = torch.load(os.path.join(d11_1, "best_swin3d.pt"), map_location="cpu", weights_only=False)
        assert ck2["arch"]["variant"] == "v11.1" and ck2["arch"]["use_l2_bp"] is True

        # 3. Phase-2 FGN Fair-CRPS smoke from v11.1 checkpoint
        r3 = subprocess.run([
            py, script, "--variant", "v11.1", "--model-size", "slim", "--v3-data",
            "--resume", os.path.join(d11_1, "best_swin3d.pt"), "--warm-restart", "--reset-best",
            "--fgn-k", "2", "--fgn-val-k", "2", "--lambda-crps", "1.0",
            "--epochs", "1", "--steps", "2", "--batch-size", "1", "--grad-accum", "2", "--n-val", "4",
            "--num-workers", "0", "--device", "cpu", "--save-dir", d11_1_fgn,
        ], capture_output=True, text=True, check=True)
        assert os.path.exists(os.path.join(d11_1_fgn, "best_swin3d.pt"))
        print("[PASS] End-to-end CLI smoke: v11 -> v11.1 (freeze ep1 -> unfreeze ep2 + l2_bp) -> Phase-2 FGN")


if __name__ == "__main__":
    test_v11_1_presets_and_warmstart_exact_parity()
    test_real_v11_heavy_checkpoint_migration()
    test_gradients_isolation_wakeup_and_decoupled_loss()
    test_v11_1_onnx_export_and_fp16()
    test_v11_to_v11_1_cli_warmstart_smoke()
    print("ALL v11.1 CPU VERIFICATION TESTS PASSED!")
