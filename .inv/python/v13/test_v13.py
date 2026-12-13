"""CPU-only verification suite for v13 architecture, OddPyramidPohankaFTG, warm-start, and ONNX export."""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch

_PYTHON_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)

from dataset import CELL, NX, NY, NZ
from export_onnx import export_checkpoint_to_onnx
from forward import TerrainGravityOperator
from losses import CompoundInversionLoss
from model_swin3d import create_model
from v13 import (
    JointGravityFTGAmplitudeProjector,
    OddPyramidPohankaFTG,
    TerrainPohankaFTGOperator,
    V13_SIZE_PRESETS,
    load_v12_to_v13_warmstart,
)


def _make_v13_input(b: int = 1, seed: int = 0, with_gz: bool = True, with_ftg: bool = True,
                    with_voids: bool = False) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(b, 13, NX, NY)
    xx, yy = np.meshgrid(np.linspace(-1.0, 1.0, NX), np.linspace(-1.0, 1.0, NY), indexing="ij")
    for i in range(b):
        terr = 0.06 * (1.0 + 0.5 * np.sin(3.0 * xx + i) * np.cos(2.0 * yy))
        x[i, 1] = torch.from_numpy(terr).float()
        x[i, 3] = 0.0
        x[i, 5] = 1.0
        if with_gz:
            gz = 1.8 * np.exp(-((xx - 0.1) ** 2 + (yy + 0.15) ** 2) / 0.08)
            x[i, 0] = torch.from_numpy(gz).float() + 0.02 * torch.randn((NX, NY), generator=g)
            vm = torch.ones(NX, NY)
            if with_voids:
                vm[:10, :12] = 0.0
            x[i, 2] = vm
            x[i, 4] = 0.35 / CELL
        if with_ftg:
            gzz = 42.0 * np.exp(-((xx - 0.1) ** 2 + (yy + 0.15) ** 2) / 0.05)
            gxz = -24.0 * (xx - 0.1) * np.exp(-((xx - 0.1) ** 2 + (yy + 0.15) ** 2) / 0.05)
            gyz = -24.0 * (yy + 0.15) * np.exp(-((xx - 0.1) ** 2 + (yy + 0.15) ** 2) / 0.05)
            guv = 10.0 * ((xx - 0.1) ** 2 - (yy + 0.15) ** 2) * np.exp(-((xx - 0.1) ** 2 + (yy + 0.15) ** 2) / 0.06)
            gxy = 12.0 * (xx - 0.1) * (yy + 0.15) * np.exp(-((xx - 0.1) ** 2 + (yy + 0.15) ** 2) / 0.06)
            x[i, 6] = torch.from_numpy(gzz).float()
            x[i, 7] = torch.from_numpy(gxz).float()
            x[i, 8] = torch.from_numpy(gyz).float()
            x[i, 9] = torch.from_numpy(guv).float()
            x[i, 10] = torch.from_numpy(gxy).float()
            x[i, 11] = 1.0
            x[i, 12] = 80.0 / CELL
    return x


def test_odd_pyramid_pohanka_ftg_accuracy_and_adjoint():
    """Verify OddPyramidPohankaFTG accuracy vs exact Pohanka FFT, exact adjoint, and positive sensitivity."""
    pyr = OddPyramidPohankaFTG(NX, NY, NZ, cell_xy=CELL, dz_ref=CELL, components=("g_zz", "g_xz", "g_yz")).eval()
    exact_op = TerrainPohankaFTGOperator(NX, NY, NZ, CELL, CELL, CELL, h_min=-220.0, step=CELL / 4.0)

    # 1. Forward accuracy on multi-body draped 80 m AGL scene
    rho = torch.zeros(1, 1, NZ, NX, NY)
    rho[0, 0, 3:9, 22:34, 24:36] = 0.85
    rho[0, 0, 2:6, 36:44, 18:26] = -1.20
    ix, iy = np.meshgrid(np.linspace(-1, 1, NX), np.linspace(-1, 1, NY), indexing="ij")
    terr_m = torch.from_numpy((40.0 * (1.0 + 0.5 * np.sin(2.5 * ix) * np.cos(2.0 * iy))).astype(np.float32)).unsqueeze(0)
    z_obs_m = (terr_m - 80.0).unsqueeze(1)  # (1, 1, 64, 64)
    aspect = torch.ones(1, 1, 1, 1)

    with torch.no_grad():
        y_pyr = pyr(rho.squeeze(1), z_obs_m, aspect)         # (1, 3, 64, 64)
        y_ex = exact_op(rho, z_obs_m.squeeze(1))[:, :3]      # (1, 3, 64, 64)
    rel_errs = [
        float(torch.linalg.norm(y_pyr[0, c] - y_ex[0, c]) / torch.linalg.norm(y_ex[0, c]))
        for c in range(3)
    ]
    assert max(rel_errs) < 0.03, f"OddPyramidPohankaFTG accuracy too loose: {rel_errs}"

    # 2. Exact transpose adjoint dot-product identity across aspect ratios (0.55, 1.00, 1.40)
    torch.manual_seed(42)
    for asp_val in (0.55, 1.00, 1.40):
        r_rand = torch.randn(1, NZ, NX, NY)
        y_rand = torch.randn(1, 3, NX, NY)
        asp_t = torch.full((1, 1, 1, 1), asp_val)
        with torch.no_grad():
            lhs = float((y_rand * pyr(r_rand, z_obs_m, asp_t)).sum().item())
            rhs = float((r_rand * pyr.adjoint(y_rand, z_obs_m, asp_t)).sum().item())
        adj_err = abs(lhs - rhs) / (abs(lhs) + 1e-6)
        assert adj_err < 1e-5, f"Adjoint mismatch at aspect={asp_val}: rel={adj_err:.2e}"

    # 3. Strictly positive L1 sensitivity norm (never cancels for odd g_xz/g_yz kernels)
    vm = torch.ones(1, 1, NX, NY)
    with torch.no_grad():
        s_norm = pyr.sensitivity_norm(vm, z_obs_m, aspect)
    assert float(s_norm.min().item()) > 0.0 and torch.isfinite(s_norm).all()

    # 4. FP16 kernel range safety check (all conv kernels << 500 E; all coordinate buffers << 65504)
    max_kern = max(float(getattr(pyr, k).abs().max().item()) for k in ("k_self", "k_near", "k_mid", "k_far"))
    max_buf = max(float(b.abs().max().item()) for b in pyr.buffers())
    assert max_kern < 500.0 and max_buf < 5000.0, f"Unexpectedly large buffer: kern={max_kern}, buf={max_buf}"
    print(
        f"[PASS] OddPyramidPohankaFTG vs exact FFT: gzz={rel_errs[0]:.4f}, gxz={rel_errs[1]:.4f}, "
        f"gyz={rel_errs[2]:.4f} | adjoint <1e-5 | max_kern={max_kern:.1f} E"
    )


def test_joint_amp_proj_all_three_modalities():
    """Verify JointGravityFTGAmplitudeProjector across gz-only, FTG-only, and joint gz+FTG modes."""
    m = create_model(NX, NY, NZ, variant="v13", model_size="slim").eval()
    y = torch.zeros(1, 1, NZ, NX, NY)
    y[:, :, 3:12, 18:36, 20:38] = 0.85
    y[:, :, 4:9, 40:50, 36:46] = -1.20
    mask = torch.ones_like(y)
    z_gz = torch.full((1, 1, NX, NY), -0.35)
    z_ftg = torch.full((1, 1, NX, NY), -80.0)
    aspect = torch.ones(1, 1, 1, 1)
    w_bp = torch.zeros(1, 1, 1, 1)

    with torch.no_grad():
        gz_true = m.g_64(y.squeeze(1), z_gz, aspect)
        s_gz = gz_true.abs().amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        gn = gz_true / s_gz
        gzz_true = m.ftg_64(y.squeeze(1), z_ftg, aspect)[:, 0:1]
        s_ftg = gzz_true.abs().amax(dim=(2, 3), keepdim=True).clamp_min(1e-3)
        gzz_n = gzz_true / s_ftg
        d_nuis = torch.zeros_like(gn)

        for name, vm_gz_v, vm_ftg_v in (("gz_only", 1.0, 0.0), ("ftg_only", 0.0, 1.0), ("joint", 1.0, 1.0)):
            vm_gz = torch.full((1, 1, NX, NY), vm_gz_v)
            vm_ftg = torch.full((1, 1, NX, NY), vm_ftg_v)
            p_ex = m.amp_proj(
                y, m.g_64, m.bp_64, gn * vm_gz, d_nuis, s_gz, w_bp, vm_gz, z_gz,
                m.ftg_64, gzz_n * vm_ftg, s_ftg, vm_ftg, z_ftg, aspect, mask,
            )
            r_ex = float(p_ex[y > 0].mean() / y[y > 0].mean())
            assert 0.98 <= r_ex <= 1.02, f"{name}: exact truth scaled to {r_ex:.4f}"

            p_under = m.amp_proj(
                0.75 * y, m.g_64, m.bp_64, gn * vm_gz, d_nuis, s_gz, w_bp, vm_gz, z_gz,
                m.ftg_64, gzz_n * vm_ftg, s_ftg, vm_ftg, z_ftg, aspect, mask,
            )
            r_under = float(p_under[y > 0].mean() / (0.75 * y[y > 0].mean()))
            assert r_under > 1.05, f"{name}: under-amplified 0.75*y not boosted ({r_under:.4f})"
    print("[PASS] JointGravityFTGAmplitudeProjector exact invariance & boost across gz-only, FTG-only, and joint")


def test_v13_presets_and_three_modality_inputs():
    """Verify slim/base/heavy presets and forward stability across gz-only, 6-ch legacy, FTG-only, and joint."""
    counts = {}
    for sz in ("slim", "base", "heavy"):
        m = create_model(NX, NY, NZ, variant="v13", model_size=sz)
        counts[sz] = sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert counts["slim"] < counts["base"] < counts["heavy"]

    m = create_model(NX, NY, NZ, variant="v13", model_size="slim").eval()
    x_gz = _make_v13_input(1, seed=1, with_gz=True, with_ftg=False, with_voids=True)
    x_ftg = _make_v13_input(1, seed=2, with_gz=False, with_ftg=True)
    x_jnt = _make_v13_input(1, seed=3, with_gz=True, with_ftg=True)

    with torch.no_grad():
        p_gz13, lv_gz13 = m.forward_uncertainty(x_gz)
        p_gz6, lv_gz6 = m.forward_uncertainty(x_gz[:, :6])
        assert float((p_gz13 - p_gz6).abs().max().item()) == 0.0, "6-ch legacy vs 13-ch gz-only mismatch"
        assert float((lv_gz13 - lv_gz6).abs().max().item()) == 0.0

        p_ftg, lv_ftg = m.forward_uncertainty(x_ftg)
        p_jnt, lv_jnt = m.forward_uncertainty(x_jnt)
        ens = m.forward_ensemble(x_jnt, k=2)
        for t in (p_gz13, lv_gz13, p_ftg, lv_ftg, p_jnt, lv_jnt, ens):
            assert torch.isfinite(t).all(), "Non-finite output in v13 forward"
        assert float(p_ftg.abs().max().item()) > 1e-4, "FTG-only produced identically zero prediction"
    print(
        f"[PASS] v13 presets: slim={counts['slim']/1e6:.2f}M, base={counts['base']/1e6:.2f}M, "
        f"heavy={counts['heavy']/1e6:.2f}M | all 4 input modes (6-ch/gz/FTG/joint) & FGN ensemble finite"
    )


def test_v12_to_v13_warmstart_exact_gz_parity_and_ftg_grads():
    """Verify pruned-v12->v13 warm-start preserves exact Epoch-0 gz-only parity (<1e-5) with active FTG grads."""
    torch.manual_seed(17)
    m12 = create_model(
        NX, NY, NZ, variant="v12", model_size="slim",
        use_deriv_stem=False, use_stage2_pd2=False,
    ).eval()
    with torch.no_grad():
        m12.logit_log_scale.fill_(2.0813)
        m12.amp_proj.gate_logit.fill_(0.31)

    m13 = create_model(NX, NY, NZ, variant="v13", model_size="slim").eval()
    exact_keys, stats = load_v12_to_v13_warmstart(m13, m12.state_dict())
    assert stats["exact_params"] > 2_000_000 and stats["widened_params"] > 0 and stats["new_params"] > 0
    assert abs(float(m13.logit_log_scale.item()) - 2.0813) < 1e-6
    assert abs(float(m13.amp_proj.gate_logit.item()) - 0.31) < 1e-6

    # Exact Epoch-0 parity on gz-only WITH missing-station voids!
    x_gz = _make_v13_input(1, seed=5, with_gz=True, with_ftg=False, with_voids=True)
    with torch.no_grad():
        p12, lv12 = m12.forward_uncertainty(x_gz[:, :6])
        p13, lv13 = m13.forward_uncertainty(x_gz)
    dp = float((p12 - p13).abs().max().item())
    dlv = float((lv12 - lv13).abs().max().item())
    assert dp < 1e-5 and dlv < 1e-5, f"Epoch-0 gz-only parity broken: dp={dp:.2e}, dlv={dlv:.2e}"

    # Verify Step-1/Step-2 non-zero gradients across all new FTG modules while exact backbone is frozen
    m13.train()
    for pname, p in m13.named_parameters():
        p.requires_grad_(pname not in exact_keys)
    opt = torch.optim.AdamW([p for p in m13.parameters() if p.requires_grad], lr=5e-4)
    op = TerrainGravityOperator(NX, NY, NZ, CELL, CELL, CELL, h_min=-220.0)
    crit = CompoundInversionLoss(lambda_data=0.50, forward_op=op, use_v6_losses=False)
    x_jnt = _make_v13_input(2, seed=9, with_gz=True, with_ftg=True)
    y = torch.zeros(2, 1, NZ, NX, NY)
    y[:, :, 4:10, 20:36, 20:36] = 0.9
    uid = (y != 0).long()
    z_obs = x_jnt[:, 1] * (NZ * CELL) - x_jnt[:, 4] * CELL
    d_clean = op(y, z_obs)

    for step in range(2):
        opt.zero_grad(set_to_none=True)
        pred, aux = m13(x_jnt, return_aux=True)
        loss, _ = crit(pred, y, d_clean=d_clean, z_obs=z_obs, aux=aux, unit_id=uid)
        assert torch.isfinite(loss)
        loss.backward()
        if step == 1:
            assert float(m13.enc0[0].weight.grad[:, 20:27].abs().max().item()) > 0.0, "Dead enc0 FTG channels"
            assert float(m13.ftg_scale_mlp[0].weight.grad.abs().max().item()) > 0.0, "Dead ftg_scale_mlp"
            assert float(m13.res_ftg_mid_gate.grad.abs().item()) > 0.0, "Dead res_ftg_mid_gate"
            assert float(m13.res_ftg_vox_gate.grad.abs().item()) > 0.0, "Dead res_ftg_vox_gate"
            assert float(m13.res_ftg_vox_3d.weight.grad.abs().max().item()) > 0.0, "Dead res_ftg_vox_3d"
            assert float(m13.amp_proj.ftg_weight_logit.grad.abs().item()) > 0.0, "Dead amp_proj.ftg_weight_logit"
        opt.step()
    print(f"[PASS] v12->v13 warm-start exact gz-only parity (dp={dp:.2e}, dlv={dlv:.2e}) & zero-dead-channel FTG grads")


def test_v13_onnx_export_dedup_and_ort_cpu():
    """Export v13 slim (1-input & 2-input FGN) + heavy (size check) via export_onnx.py on CPU only."""
    m_slim = create_model(NX, NY, NZ, variant="v13", model_size="slim").eval()
    x13 = _make_v13_input(1, seed=21, with_gz=True, with_ftg=True)
    z_n = torch.randn(1, 32, generator=torch.Generator().manual_seed(42))

    with tempfile.TemporaryDirectory(prefix="v13_onnx_cpu_") as tmp:
        ck_s = os.path.join(tmp, "v13_slim.pt")
        torch.save({
            "model_state_dict": m_slim.state_dict(),
            "grid": {"nx": NX, "ny": NY, "nz": NZ, "cell": CELL},
            "arch": dict(V13_SIZE_PRESETS["slim"]),
        }, ck_s)

        p1 = os.path.join(tmp, "v13_slim.onnx")
        p2 = os.path.join(tmp, "v13_slim_fgn.onnx")
        # verify=False skips CoreML/MPS so overnight M4 GPU run is never touched; verify CPU ORT + onnx.checker directly
        export_checkpoint_to_onnx(ck_s, p1, opset=17, verify=False, verify_mps=False, fgn_input=False)
        export_checkpoint_to_onnx(ck_s, p2, opset=17, verify=False, verify_mps=False, fgn_input=True)
        onnx.checker.check_model(p1)
        onnx.checker.check_model(p2)

        with torch.no_grad():
            yt1 = [t.numpy() for t in m_slim.forward_uncertainty(x13)]
            yt2 = [t.numpy() for t in m_slim.forward_uncertainty(x13, z_noise=z_n)]
        s1 = ort.InferenceSession(p1, providers=["CPUExecutionProvider"])
        yo1 = s1.run(None, {"observation_field": x13.numpy()})
        s2 = ort.InferenceSession(p2, providers=["CPUExecutionProvider"])
        yo2 = s2.run(None, {"observation_field": x13.numpy(), "z_noise": z_n.numpy()})
        e1 = max(float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12)) for a, b in zip(yo1, yt1))
        e2 = max(float(np.abs(a - b).max() / (np.abs(b).max() + 1e-12)) for a, b in zip(yo2, yt2))
        assert e1 < 1e-4 and e2 < 1e-4, f"ORT CPU parity mismatch: 1-in={e1:.2e}, 2-in={e2:.2e}"

        # Also check v13_heavy deduped ONNX file size (1-input)
        m_heavy = create_model(NX, NY, NZ, variant="v13", model_size="heavy").eval()
        ck_h = os.path.join(tmp, "v13_heavy.pt")
        torch.save({
            "model_state_dict": m_heavy.state_dict(),
            "grid": {"nx": NX, "ny": NY, "nz": NZ, "cell": CELL},
            "arch": dict(V13_SIZE_PRESETS["heavy"]),
        }, ck_h)
        ph = os.path.join(tmp, "v13_heavy.onnx")
        export_checkpoint_to_onnx(ck_h, ph, opset=17, verify=False, verify_mps=False, fgn_input=False)
        onnx.checker.check_model(ph)
        sz_h = os.path.getsize(ph) / (2 ** 20)
        print(
            f"[PASS] v13 ONNX opset-17 + dedup + onnx.checker + ORT CPU: "
            f"slim 1-in={os.path.getsize(p1)/2**20:.1f} MiB (diff={e1:.2e}), "
            f"2-in={os.path.getsize(p2)/2**20:.1f} MiB (diff={e2:.2e}), "
            f"heavy 1-in={sz_h:.1f} MiB"
        )


def test_v13_phase_c_batching_losses_and_fgn():
    """Verify prepare_v13_batch, modality dropout, Option-B pairing, compute_v13_ftg_data_loss, and FGN."""
    from dataset import ASPECT_MULTI, BodyTerrainDataset
    from evaluate import make_v6_val_buckets
    from forward import SubvoxelCapOperator
    from train import BatchAspectOperator
    from v13.data import BatchAspectFTGOperator, attach_v13_ftg_to_buckets, prepare_v13_batch
    from v13.losses import compute_v13_ftg_data_loss

    dev = torch.device("cpu")
    asp_list = [1.0]
    op_canon = TerrainGravityOperator(NX, NY, NZ, CELL, CELL, CELL, h_min=-220.0)
    ftg_canon = TerrainPohankaFTGOperator(NX, NY, NZ, CELL, CELL, CELL, h_min=-220.0)
    cap_canon = SubvoxelCapOperator(NX, NY, CELL, CELL, CELL)
    batch_op = BatchAspectOperator([op_canon], op_canon)
    batch_ftg_op = BatchAspectFTGOperator([ftg_canon], ftg_canon)

    ds = BodyTerrainDataset(
        4, NX, NY, NZ, CELL, CELL, CELL, hard_prob=0.5, fault_prob=0.2,
        aspect_ratios=asp_list, v6_mode=True, v10_physics=True, v12_physics=True,
    )
    items = [ds[i] for i in range(4)]
    batch = tuple(torch.stack([it[k] for it in items], dim=0) for k in range(len(items[0])))

    # Test Option-B clean/noisy pairing + all 3 modalities deterministic via probs
    for mode_name, probs in (("gz_only", (1.0, 0.0, 0.0)), ("ftg_only", (0.0, 1.0, 0.0)), ("joint", (0.0, 0.0, 1.0))):
        x13, rho, uid, clean, z_obs, ftg_clean, z_obs_ftg = prepare_v13_batch(
            batch, [op_canon], [ftg_canon], [cap_canon], asp_list, dev,
            batch_op, batch_ftg_op, dropout_prob=0.2, clean_pair_frac=0.25,
            step_idx=1, ftg_mode_probs=probs,
        )
        assert x13.shape == (4, 13, NX, NY) and ftg_clean.shape == (4, 5, NX, NY)
        assert torch.isfinite(x13).all() and torch.isfinite(ftg_clean).all()
        if mode_name == "gz_only":
            assert float(x13[:, 6:13].abs().max().item()) == 0.0, "gz_only leaked non-zero FTG channels"
            assert float(x13[:, 2].mean().item()) > 0.5
        elif mode_name == "ftg_only":
            assert float(x13[:, 0].abs().max().item()) == 0.0 and float(x13[:, 2].abs().max().item()) == 0.0
            assert float(x13[:, 4].abs().max().item()) == 0.0, "ftg_only leaked non-zero channel-4 clearance_gz"
            assert float(x13[:, 11].mean().item()) > 0.5
            # Option-B clean twin (index 3) matches scene 0 geology
            assert torch.allclose(rho[3], rho[0])
            assert torch.allclose(ftg_clean[3], ftg_clean[0])
        else:
            assert float(x13[:, 2].mean().item()) > 0.5 and float(x13[:, 11].mean().item()) > 0.5

    # Test CompoundInversionLoss (l_ftg_data + l_denoise masking) & forward_fgn_ensemble across modalities
    m = create_model(NX, NY, NZ, variant="v13", model_size="slim").train()
    crit = CompoundInversionLoss(
        lambda_data=0.50, forward_op=batch_op, use_v6_losses=True,
        ftg_forward_op=batch_ftg_op, lambda_ftg_data=0.35, lambda_crps=1.0,
    )
    x_mix = torch.cat([
        _make_v13_input(1, seed=11, with_gz=True, with_ftg=False),
        _make_v13_input(1, seed=12, with_gz=False, with_ftg=True),
        _make_v13_input(1, seed=13, with_gz=True, with_ftg=True),
    ], dim=0)
    y = torch.zeros(3, 1, NZ, NX, NY)
    y[:, :, 4:10, 22:36, 22:36] = 0.85
    uid_m = (y != 0).long()
    z_gz = x_mix[:, 1] * (NZ * CELL) - x_mix[:, 4] * CELL
    z_ftg = x_mix[:, 1] * (NZ * CELL) - torch.where(x_mix[:, 12] > 0, x_mix[:, 12] * CELL, torch.full_like(x_mix[:, 12], 80.0))
    d_cln = op_canon(y, z_gz)
    f_cln = ftg_canon(y, z_ftg)

    # Zero loss on gz-only, strictly positive finite loss on ftg_only / joint
    p_zero_test = y.clone().detach().requires_grad_(True)
    l_gz_only = compute_v13_ftg_data_loss(
        p_zero_test[0:1] * 0.5, y[0:1], f_cln[0:1], z_ftg[0:1], x_mix[0:1, 11:12], ftg_canon,
    )
    assert float(l_gz_only.item()) == 0.0, f"Expected exact 0.0 FTG loss on gz-only, got {l_gz_only.item()}"

    # Full forward + backward on mixed batch
    pred, aux = m(x_mix, return_aux=True)
    loss, stats = crit(pred, y, d_clean=d_cln, z_obs=z_gz, aux=aux, unit_id=uid_m, ftg_clean=f_cln, z_obs_ftg=z_ftg)
    assert torch.isfinite(loss) and stats["loss_ftg_data"] > 0.0 and stats["loss_denoise"] >= 0.0
    loss.backward()

    # Pure FTG-only batch: l_denoise must be exact 0.0 with zero NaN grads
    m.zero_grad(set_to_none=True)
    p_ftg, a_ftg = m(x_mix[1:2], return_aux=True)
    l_f, s_f = crit(p_ftg, y[1:2], d_clean=d_cln[1:2], z_obs=z_gz[1:2], aux=a_ftg, unit_id=uid_m[1:2],
                    ftg_clean=f_cln[1:2], z_obs_ftg=z_ftg[1:2])
    assert torch.isfinite(l_f) and s_f["loss_denoise"] == 0.0 and s_f["loss_ftg_data"] > 0.0
    l_f.backward()
    for p in m.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), "Non-finite grad on FTG-only backward"

    # FGN ensemble loss (K=2) with ftg_clean & z_obs_ftg
    m.zero_grad(set_to_none=True)
    preds_k, aux_k = m.forward_ensemble(x_mix[1:3], k=2, return_aux=True)
    l_fgn, s_fgn = crit.forward_fgn_ensemble(
        preds_k, y[1:3], d_clean=d_cln[1:3], z_obs=z_gz[1:3], aux_k=aux_k, unit_id=uid_m[1:3],
        lambda_crps=1.0, ftg_clean=f_cln[1:3], z_obs_ftg=z_ftg[1:3],
    )
    assert torch.isfinite(l_fgn) and s_fgn["loss_ftg_data"] > 0.0
    l_fgn.backward()

    # attach_v13_ftg_to_buckets mixed-mode check
    grid = (NX, NY, NZ, CELL, CELL, CELL)
    op_map = {i: op_canon for i in range(len(ASPECT_MULTI))}
    cap_map = {i: cap_canon for i in range(len(ASPECT_MULTI))}
    ftg_map = {i: ftg_canon for i in range(len(ASPECT_MULTI))}
    bks = make_v6_val_buckets(2, 2024, op_canon, op_map, dev, grid, subvox_cap_bank=cap_map, chunk_size=2, in_channels=13)
    attach_v13_ftg_to_buckets(bks, ftg_map, ftg_canon, mode="mixed")
    assert bks["ground_clean"][0]["x"].shape[1] == 13 and bks["ground_clean"][0]["ftg_mode"] == "gz_only"
    assert bks["airborne_relief_drape"][0]["ftg_mode"] == "ftg_only"
    assert bks["ground_hard_large_detrend"][0]["ftg_mode"] == "joint"
    assert bks["multi_aspect"][0]["ftg_mode"] == "joint"
    print(
        f"[PASS] Phase-C batching, modality masking (FTG-only denoise=0.0, gz-only ftg=0.0), "
        f"FGN ensemble (ftg_data={s_fgn['loss_ftg_data']:.3f}), and mixed val buckets"
    )


def test_v13_ground_variant_and_physics_controls():
    """Verify v13_ground 6-ch presets, strict [0.30, 0.45 m] tripod clearance, zero flight-line noise, and warm-start."""
    from dataset import ASPECT_MULTI, CLEARANCE_GROUND_TRIPOD, BodyTerrainDataset, simulate_batch
    from evaluate import make_v6_val_buckets
    from forward import SubvoxelCapOperator
    from train import compute_v6_curriculum
    from v12.model import load_v12_pruned_warmstart
    from v13 import V13_GROUND_SIZE_PRESETS, create_v13_ground_model

    # 1. Presets & exact 6-ch parity with pruned v12
    counts = {}
    for sz in ("slim", "base", "heavy"):
        mg = create_model(NX, NY, NZ, variant="v13_ground", model_size=sz)
        assert mg.in_channels == 6 and not mg.use_deriv_stem and not mg.use_stage2_pd2
        counts[sz] = sum(p.numel() for p in mg.parameters() if p.requires_grad)
    assert counts["slim"] < counts["base"] < counts["heavy"]

    torch.manual_seed(31)
    m12p = create_model(NX, NY, NZ, variant="v12", model_size="slim", use_deriv_stem=False, use_stage2_pd2=False).eval()
    mg_s = create_v13_ground_model(NX, NY, NZ, model_size="slim").eval()
    _, st = load_v12_pruned_warmstart(mg_s, m12p.state_dict())
    assert st["exact_params"] == st["total_params"] and st["sliced_params"] == 0 and st["dropped_params"] == 0
    x6 = _make_v13_input(1, seed=4, with_gz=True, with_ftg=False)[:, :6]
    with torch.no_grad():
        p12, lv12 = m12p.forward_uncertainty(x6)
        pg, lvg = mg_s.forward_uncertainty(x6)
    assert float((p12 - pg).abs().max().item()) == 0.0 and float((lv12 - lvg).abs().max().item()) == 0.0

    # 2. Strict tripod ground clearance [0.30, 0.45 m] across 120 random dataset samples & curriculum
    ds = BodyTerrainDataset(
        120, NX, NY, NZ, CELL, CELL, CELL, seed=99, hard_prob=0.6, fault_prob=0.4,
        aspect_ratios=ASPECT_MULTI, v6_mode=True, ground_prob=1.0, max_airborne=0.45,
        v10_physics=True, v12_physics=True, ground_clearance_range=CLEARANCE_GROUND_TRIPOD,
    )
    for ep in (1, 10, 25):
        c_cfg = compute_v6_curriculum(ep, 25, 0.6, 0.4, 0.35, 0.22, 1.0, max_airborne_cap=0.45)
        assert c_cfg["ground_prob"] == 1.0 and c_cfg["max_airborne"] <= 0.45 + 1e-6
    ds.set_curriculum(ground_prob=1.0, max_airborne=0.45)
    c_min, c_max = 1e9, -1e9
    for idx in range(60):
        _, _, _, clr_map, _, _, _ = ds[idx]
        c_min = min(c_min, float(clr_map.min().item()))
        c_max = max(c_max, float(clr_map.max().item()))
    assert c_min >= 0.30 - 1e-5 and c_max <= 0.45 + 1e-5, f"Clearance leaked outside [0.30, 0.45]: [{c_min}, {c_max}]"

    # 3. Flight-line leveling drift OFF vs ON, and flight_line_dropout=False excludes stripe masks while keeping ground voids
    op_g = TerrainGravityOperator(NX, NY, NZ, CELL, CELL, CELL, h_min=-25.0)
    rho_z = torch.zeros(4, 1, NZ, NX, NY)
    rho_z[:, :, 4:10, 24:36, 24:36] = 0.85
    t_z = torch.zeros(4, NX, NY)
    clr_z = torch.full((4, NX, NY), 0.35)
    nf_z = torch.full((4,), 0.01)
    ns_z = torch.tensor([101, 102, 103, 104])
    o_no_ld, _, _, vm_g, _ = simulate_batch(
        op_g, rho_z, t_z, clr_z, nf_z, ns_z, body_vox_noise=0.0, bg_vox_scale=0.0,
        dropout_prob=1.0, return_mask=True, v6_physics=True, detrend_probs=(0.0, 0.0, 0.0, 1.0),
        exterior_mass_prob=0.0, pregrid_blur_prob=0.0, line_drift_prob=0.0,
        flight_line_dropout=False, return_detrend_modes=True,
    )
    o_with_ld, _, _, _ = simulate_batch(
        op_g, rho_z, t_z, clr_z, nf_z, ns_z, body_vox_noise=0.0, bg_vox_scale=0.0,
        dropout_prob=0.0, return_mask=True, v6_physics=True, detrend_probs=(0.0, 0.0, 0.0, 1.0),
        exterior_mass_prob=0.0, pregrid_blur_prob=0.0, line_drift_prob=1.0,
        flight_line_dropout=False,
    )
    o_clean_ld, _, _, _ = simulate_batch(
        op_g, rho_z, t_z, clr_z, nf_z, ns_z, body_vox_noise=0.0, bg_vox_scale=0.0,
        dropout_prob=0.0, return_mask=True, v6_physics=True, detrend_probs=(0.0, 0.0, 0.0, 1.0),
        exterior_mass_prob=0.0, pregrid_blur_prob=0.0, line_drift_prob=0.0,
        flight_line_dropout=False,
    )
    # Verify line_drift_prob=1.0 actually perturbed signal while line_drift_prob=0.0 did not
    assert float((o_with_ld - o_clean_ld).abs().max().item()) > 1e-3
    # Verify ground voids are still active when dropout_prob=1.0 & flight_line_dropout=False
    assert float(vm_g.mean().item()) < 0.99 and float(vm_g.mean().item()) >= 0.45

    # 4. Ground-only 4-bucket validation: zero airborne clearance & ground_relief_voids bucket present
    grid = (NX, NY, NZ, CELL, CELL, CELL)
    op_map = {i: op_g for i in range(len(ASPECT_MULTI))}
    cap_map = {i: SubvoxelCapOperator(NX, NY, CELL, CELL, CELL) for i in range(len(ASPECT_MULTI))}
    bks = make_v6_val_buckets(
        4, 2024, op_g, op_map, torch.device("cpu"), grid, subvox_cap_bank=cap_map, chunk_size=4,
        in_channels=6, v12_physics=True, ground_only=True,
        ground_clearance_range=CLEARANCE_GROUND_TRIPOD, line_drift_prob=0.0, flight_line_dropout=False,
    )
    assert set(bks.keys()) == {"ground_clean", "ground_hard_large_detrend", "ground_relief_voids", "multi_aspect"}
    for bname, chunks in bks.items():
        for ch in chunks:
            assert ch["x"].shape[1] == 6
            clr_m = ch["x"][:, 4] * CELL
            assert float(clr_m.min().item()) >= 0.30 - 1e-4 and float(clr_m.max().item()) <= 0.45 + 1e-4, (
                f"Bucket {bname} clearance out of [0.30, 0.45]: [{clr_m.min().item()}, {clr_m.max().item()}]"
            )

    # 5. ONNX export for v13_ground (6-ch C++ drop-in)
    with tempfile.TemporaryDirectory(prefix="v13g_onnx_") as tmp:
        ck_g = os.path.join(tmp, "v13_ground_slim.pt")
        torch.save({
            "model_state_dict": mg_s.state_dict(),
            "grid": {"nx": NX, "ny": NY, "nz": NZ, "cell": CELL},
            "arch": dict(V13_GROUND_SIZE_PRESETS["slim"]),
        }, ck_g)
        pg_onnx = os.path.join(tmp, "v13_ground_slim.onnx")
        export_checkpoint_to_onnx(ck_g, pg_onnx, opset=17, verify=False, verify_mps=False, fgn_input=False)
        onnx.checker.check_model(pg_onnx)
        sess = ort.InferenceSession(pg_onnx, providers=["CPUExecutionProvider"])
        yo = sess.run(None, {"observation_field": x6.numpy()})
        err = float(np.abs(yo[0] - pg.numpy()).max() / (np.abs(pg.numpy()).max() + 1e-12))
        assert err < 1e-4
    print(
        f"[PASS] v13_ground (6-ch): slim={counts['slim']/1e6:.2f}M, base={counts['base']/1e6:.2f}M, "
        f"heavy={counts['heavy']/1e6:.2f}M | clr=[{c_min:.3f},{c_max:.3f}]m | zero flight-line noise | "
        f"100% pruned-v12 parity & 6-ch ONNX diff={err:.2e}"
    )


def test_review_bugfix_regressions():
    """CPU-only regressions for all 6 deep-review fixes."""
    from dataset import _sample_clearance_map_v6, simulate_batch
    from evaluate import make_fixed_set, make_v6_val_buckets
    from forward import SubvoxelCapOperator
    from train import _load_ckpt_weights_compat

    # 1. make_fixed_set(..., v6_mode=True, ground_only=True) stays strictly in [0.30, 0.45 m] (no h_min=-25 clamping)
    op_g = TerrainGravityOperator(NX, NY, NZ, CELL, CELL, CELL, h_min=-25.0)
    grid = (NX, NY, NZ, CELL, CELL, CELL)
    fx, _, _, _ = make_fixed_set(
        6, 2024, op_g, torch.device("cpu"), grid, hard_prob=1.0, in_channels=6,
        v6_mode=True, ground_only=True, ground_clearance_range=(0.30, 0.45),
        line_drift_prob=0.0, flight_line_dropout=False,
    )
    f_clr_m = fx[:, 4] * CELL
    assert float(f_clr_m.min().item()) >= 0.30 - 1e-4 and float(f_clr_m.max().item()) <= 0.45 + 1e-4

    # 2. _sample_clearance_map_v6 respects custom g_lo > 0.46 AND g_hi > 2.0
    rng = np.random.default_rng(77)
    rho_d = np.zeros((NZ, NX, NY), dtype=np.float32)
    t_d = np.zeros((NX, NY), dtype=np.float32)
    hi_seen = 0.0
    for _ in range(40):
        c1 = _sample_clearance_map_v6(rng, rho_d, t_d, CELL, CELL, ground_prob=1.0, max_airborne=1.50, ground_clearance_range=(0.60, 1.50))
        assert float(c1.min()) >= 0.60 - 1e-5 and float(c1.max()) <= 1.50 + 1e-5, f"Inverted range: [{c1.min()}, {c1.max()}]"
        c2 = _sample_clearance_map_v6(rng, rho_d, t_d, CELL, CELL, ground_prob=1.0, max_airborne=3.00, ground_clearance_range=(0.30, 3.00))
        assert float(c2.min()) >= 0.30 - 1e-5 and float(c2.max()) <= 3.00 + 1e-5
        hi_seen = max(hi_seen, float(c2.max()))
    assert hi_seen > 2.0, f"Expected custom range (0.30, 3.00) to exceed 2.0 m, got max={hi_seen}"

    # 3. v13 encode_2d masks channel-4 clearance_gz by has_gz on ftg_only inputs
    m13 = create_model(NX, NY, NZ, variant="v13", model_size="slim").eval()
    x_ftg_0 = _make_v13_input(1, seed=8, with_gz=False, with_ftg=True)
    x_ftg_c = x_ftg_0.clone()
    x_ftg_c[:, 4] = 3.2  # bogus unused gz clearance
    with torch.no_grad():
        p0, lv0 = m13.forward_uncertainty(x_ftg_0)
        pc, lvc = m13.forward_uncertainty(x_ftg_c)
    assert float((p0 - pc).abs().max().item()) == 0.0 and float((lv0 - lvc).abs().max().item()) == 0.0

    # 4. Bouguer clutter triggers even with body_vox_noise=0, bg_vox_scale=0, and make_v6_val_buckets forwards bouguer_err_prob
    rho_b = torch.zeros(1, 1, NZ, NX, NY)
    rho_b[0, 0, 5:10, 22:36, 22:36] = 0.85
    ix, iy = np.meshgrid(np.linspace(-1, 1, NX), np.linspace(-1, 1, NY), indexing="ij")
    t_b = torch.from_numpy((80.0 * (1.0 + 0.5 * np.sin(4.0 * ix) * np.cos(3.0 * iy))).astype(np.float32)).unsqueeze(0)
    clr_b = torch.full((1, NX, NY), 0.35)
    nf_b = torch.tensor([0.0])
    ns_b = torch.tensor([555])
    o_nb, _, _ = simulate_batch(op_g, rho_b, t_b, clr_b, nf_b, ns_b, body_vox_noise=0.0, bg_vox_scale=0.0,
                                v6_physics=True, detrend_probs=(0, 0, 0, 1), exterior_mass_prob=0.0,
                                pregrid_blur_prob=0.0, line_drift_prob=0.0, bouguer_err_prob=0.0)
    o_wb, _, _ = simulate_batch(op_g, rho_b, t_b, clr_b, nf_b, ns_b, body_vox_noise=0.0, bg_vox_scale=0.0,
                                v6_physics=True, detrend_probs=(0, 0, 0, 1), exterior_mass_prob=0.0,
                                pregrid_blur_prob=0.0, line_drift_prob=0.0, bouguer_err_prob=1.0)
    assert float((o_wb - o_nb).abs().max().item()) > 1e-4, "Bouguer clutter skipped when voxel noise=0"

    op_map = {i: op_g for i in range(5)}
    cap_map = {i: SubvoxelCapOperator(NX, NY, CELL, CELL, CELL) for i in range(5)}
    bks0 = make_v6_val_buckets(2, 2024, op_g, op_map, torch.device("cpu"), grid, subvox_cap_bank=cap_map,
                               chunk_size=2, in_channels=6, ground_only=True, bouguer_err_prob=0.0, flight_line_dropout=False)
    bks1 = make_v6_val_buckets(2, 2024, op_g, op_map, torch.device("cpu"), grid, subvox_cap_bank=cap_map,
                               chunk_size=2, in_channels=6, ground_only=True, bouguer_err_prob=1.0, flight_line_dropout=False)
    assert float((bks1["ground_hard_large_detrend"][0]["x"][:, 0] - bks0["ground_hard_large_detrend"][0]["x"][:, 0]).abs().max().item()) > 1e-4

    # 5. Warm-starting unpruned v12 from v13_ground and 13-ch v13 succeeds cleanly
    m12_full = create_model(NX, NY, NZ, variant="v12", model_size="slim", use_deriv_stem=True, use_stage2_pd2=True)
    mg_src = create_model(NX, NY, NZ, variant="v13_ground", model_size="slim")
    ex_g = _load_ckpt_weights_compat(m12_full, mg_src.state_dict(), strict=False, src_variant="v13_ground")
    ex_13 = _load_ckpt_weights_compat(m12_full, m13.state_dict(), strict=False, src_variant="v13")
    assert len(ex_g) > 100 and len(ex_13) > 100
    print("[PASS] All 6 deep-review bugfix regressions verified on CPU!")


if __name__ == "__main__":
    test_odd_pyramid_pohanka_ftg_accuracy_and_adjoint()
    test_joint_amp_proj_all_three_modalities()
    test_v13_presets_and_three_modality_inputs()
    test_v12_to_v13_warmstart_exact_gz_parity_and_ftg_grads()
    test_v13_onnx_export_dedup_and_ort_cpu()
    test_v13_phase_c_batching_losses_and_fgn()
    test_v13_ground_variant_and_physics_controls()
    test_review_bugfix_regressions()
    print("ALL v13 ARCHITECTURE, PHASE-C, v13_ground, REGRESSIONS & ONNX TESTS PASSED!")
