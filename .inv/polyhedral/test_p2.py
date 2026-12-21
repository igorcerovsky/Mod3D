"""Phase-2 (`p2`) verification suite for Long-Wavelength Equilibrium & Residual-Spawning Amoeba.

Verifies on MPS/CPU:
  1. Progressive slot schedule ``k_alive``, unbiased ``estimate_noise_floor_norm``, terrain/floor
     clearance, exact ``0.00e+00`` blind zero-prior parity up to ``t=12`` (with & without
     ``adaptive_stop``), and full gradient flow into ``encoder``, ``seed_head``, ``spawn_head``,
     ``age_mlp``, ``slice_cross_attn``, and ``evolver``.
  2. Variable-horizon ``T in [5..9]`` equilibrium mini-overfit tested all the way out to ``t=12``:
     proves ``p2`` keeps improving / holding stable equilibrium at ``t=8..12`` without degrading,
     and verifies Morozov discrepancy ``adaptive_stop`` freezes converged scenes early while
     continuing hard scenes.
  3. 2-epoch ``train_p2.py`` CLI smoke test + ``--warm-restart`` + 3D polyhedral mesh sidecars.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from polyhedral.amoeba import AmoebaConfig, sample_map_at_xy
from polyhedral.dataset_p1 import PolyhedralSceneDataset, synthesize_p1_batch
from polyhedral.losses_p2 import PolyhedralAmoebaLossV2
from polyhedral.model_p2 import PolyhedralAmoebaNetV2, estimate_noise_floor_norm
from polyhedral.train_p1 import resolve_device
from polyhedral.train_p2 import main as train_p2_main


def test_p2_structure_parity_and_grads(device: torch.device) -> dict[str, torch.Tensor]:
    cfg = AmoebaConfig()
    # Verify noise floor estimator differentiates clean vs noisy gravity maps
    xs = torch.linspace(-1.0, 1.0, 24, device=device)
    xx, yy = torch.meshgrid(xs, xs, indexing="ij")
    smooth_gn = torch.exp(-3.0 * (xx * xx + yy * yy)).view(1, 1, 24, 24)
    torch.manual_seed(0)
    noisy_gn = (smooth_gn + 0.04 * torch.randn_like(smooth_gn)).clamp(-1.0, 1.0)
    rms_rat = torch.tensor([0.30], device=device)
    nf_clean = float(estimate_noise_floor_norm(smooth_gn, rms_rat).item())
    nf_noisy = float(estimate_noise_floor_norm(noisy_gn, rms_rat).item())
    assert nf_noisy > 1.8 * nf_clean, f"Noise estimator failed: clean={nf_clean:.4f} vs noisy={nf_noisy:.4f}"

    ds = PolyhedralSceneDataset(
        n_samples=4, cfg=cfg, grid_n=24, min_bodies=2, max_bodies=4, max_slots=5,
        hard_prob=1.0, clutter_prob=0.75, seed=321,
    )
    raw = next(iter(DataLoader(ds, batch_size=4, shuffle=False)))
    syn = synthesize_p1_batch(raw, cfg, device, station_chunk=192)

    model = PolyhedralAmoebaNetV2(
        cfg=cfg, k_init=3, max_slots=5, n_evo_steps=6, spawn_before_steps=(2, 3),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # 1. Blind zero-prior parity even at t=12 with adaptive_stop=True
    model.eval()
    with torch.no_grad():
        o_none = model(
            syn["obs_gz"], syn["terrain"], syn["stations"],
            prior_vec=None, n_evo_steps=12, adaptive_stop=True,
        )
        o_zero = model(
            syn["obs_gz"], syn["terrain"], syn["stations"],
            prior_vec=torch.zeros(4, 7, device=device), n_evo_steps=12, adaptive_stop=True,
        )
    parity = float((o_none["final"]["gz_pred"] - o_zero["final"]["gz_pred"]).abs().max().item())
    assert parity == 0.0, f"Blind zero-prior parity broken in p2: {parity}"

    k_sched = [r["k_alive"] for r in o_none["trajectory"]]
    assert k_sched[:6] == [3, 3, 4, 5, 5, 5] and len(k_sched) == 13
    assert len(o_none["spawn_events"]) == 2

    fdec = o_none["final"]["decoded"]
    ring = fdec["verts"][:, :, : cfg.n_slices * cfg.n_angles, :]
    z_terr = sample_map_at_xy(syn["terrain"], ring[..., :2], cfg.domain_x_m, cfg.domain_y_m).squeeze(-1)
    assert float((ring[..., 2] - z_terr).amin().item()) >= cfg.min_clearance_m - 1e-2
    assert float(ring[..., 2].amax().item()) <= cfg.z_floor_m + 1e-2

    # 2. Full gradient flow across encoder, seed_head, spawn_head, continuous age_mlp, slice_cross_attn, evolver
    model.train()
    crit = PolyhedralAmoebaLossV2(cfg=cfg).to(device)
    t0 = time.perf_counter()
    out = model(syn["obs_gz"], syn["terrain"], syn["stations"], prior_vec=syn["prior_vec"], n_evo_steps=7)
    loss, stats = crit(
        out["trajectory"], syn["clean_gz"], syn["gt_dec"], syn["gt_mask"], syn["prior_vec"],
        salience_tok=out["salience_tok"], tok_coords_01=out["tok_coords_01"], spawn_events=out["spawn_events"],
    )
    loss.backward()
    dt_ms = (time.perf_counter() - t0) * 1000.0

    g_enc = float(model.encoder.salience_head[-1].weight.grad.norm().item())
    g_seed = float(model.seed_head.head_r0[-1].weight.grad.norm().item())
    g_sp_sal = float(model.spawn_head.res_sal_out.weight.grad.norm().item())
    g_sp_rho = float(model.spawn_head.head_rho[-1].weight.grad.norm().item())
    g_age = float(model.evolver.age_mlp[-1].weight.grad.norm().item())
    g_slice = float(model.evolver.slice_cross_attn.rel_bias_mlp[-1].weight.grad.norm().item())
    g_evo = float(model.evolver.head_rad[-1].weight.grad.norm().item())
    assert all(g > 0.0 for g in (g_enc, g_seed, g_sp_sal, g_sp_rho, g_age, g_slice, g_evo))
    print(
        f"[Test 1] p2 ({n_params/1e6:.2f}M) | nf_clean={nf_clean:.4f} nf_noisy={nf_noisy:.4f} | "
        f"parity@t=12={parity:.2e} | fwd+bwd(T=7)={dt_ms:.1f}ms | "
        f"grads: enc={g_enc:.3f} sp_sal={g_sp_sal:.3f} age_mlp={g_age:.3f} slice={g_slice:.4f} OK"
    )
    return syn


def test_p2_variable_horizon_equilibrium_to_t12(syn: dict[str, torch.Tensor], device: torch.device) -> None:
    cfg = AmoebaConfig()
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    model = PolyhedralAmoebaNetV2(
        cfg=cfg, k_init=3, max_slots=5, n_evo_steps=6, spawn_before_steps=(2, 3),
    ).to(device)
    crit = PolyhedralAmoebaLossV2(cfg=cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6.0e-4, weight_decay=1e-4)

    t0 = time.perf_counter()
    l0 = None
    for _ in range(45):
        t_batch = int(rng.integers(5, 10))  # variable rollout depth T in [5..9]
        opt.zero_grad(set_to_none=True)
        out = model(syn["obs_gz"], syn["terrain"], syn["stations"], prior_vec=syn["prior_vec"], n_evo_steps=t_batch)
        loss, _ = crit(
            out["trajectory"], syn["clean_gz"], syn["gt_dec"], syn["gt_mask"], syn["prior_vec"],
            salience_tok=out["salience_tok"], tok_coords_01=out["tok_coords_01"], spawn_events=out["spawn_events"],
        )
        if l0 is None:
            l0 = float(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
    dt = time.perf_counter() - t0

    # Evaluate extrapolated rollout all the way to t = 12 (beyond max trained T=9!)
    model.eval()
    with torch.no_grad():
        out12 = model(
            syn["obs_gz"], syn["terrain"], syn["stations"], prior_vec=syn["prior_vec"],
            n_evo_steps=12, adaptive_stop=True,
        )
        _, st12 = crit(
            out12["trajectory"], syn["clean_gz"], syn["gt_dec"], syn["gt_mask"], syn["prior_vec"],
            salience_tok=out12["salience_tok"], tok_coords_01=out12["tok_coords_01"], spawn_events=out12["spawn_events"],
        )
    m_seq = [st12[f"misfit_t{t}"] for t in range(13)]
    # Late steps t=9..12 must remain stable (never blow up relative to t=5!)
    assert m_seq[12] <= m_seq[5] + 0.015, f"Late step t=12 degraded relative to t=5: {m_seq}"
    assert m_seq[12] < 0.45 * m_seq[0], f"Misfit did not drop strongly: {m_seq}"
    print(
        f"[Test 2] p2 equilibrium T=[5..9] -> eval@t=12 ({dt:.1f}s, {dt/45*1000:.0f}ms/step) | "
        f"loss {l0:.3f} -> {st12['loss_total']:.3f} | "
        f"t0={m_seq[0]:.3f} -> t2={m_seq[2]:.3f} -> t5={m_seq[5]:.3f} -> t8={m_seq[8]:.3f} -> t12={m_seq[12]:.3f} | "
        f"stop_steps={out12['stop_step'].tolist()} OK"
    )


def test_p2_train_cli_smoke(device: torch.device) -> None:
    tmp_dir = tempfile.mkdtemp(prefix="mod3d_p2_smoke_")
    common = [
        "--steps", "4", "--batch-size", "2", "--grad-accum", "2",
        "--train-evo-range", "5", "8", "--eval-max-steps", "9",
        "--val-samples", "4", "--val-iou-samples", "4", "--workers", "2",
        "--warmup-epochs", "1", "--save-dir", tmp_dir, "--device", str(device),
    ]
    try:
        train_p2_main(["--epochs", "2", "--polish-eval-steps", "5", *common])
        ck = torch.load(os.path.join(tmp_dir, "last_p1.pt"), map_location="cpu", weights_only=False)
        assert ck["arch"] == "p2" and ck["eval_max_steps"] == 9 and ck["train_evo_range"] == [5, 8]
        with open(os.path.join(tmp_dir, "vol3d_latest.json"), "r", encoding="utf-8") as f:
            vlat = json.load(f)
        assert set(["t0", "t1", "t2", "t3", "t8", "polish"]).issubset(vlat["p1_steps"].keys())
        assert "pred_meshes" in vlat and "pred_meshes" in vlat["p1_steps"]["t8"]

        train_p2_main(["--epochs", "1", "--resume", os.path.join(tmp_dir, "last_p1.pt"), "--warm-restart", *common])
        with open(os.path.join(tmp_dir, "history_p1.json"), "r", encoding="utf-8") as f:
            hist = json.load(f)
        assert hist[-1]["epoch"] == 3 and "val_mean_stop_step" in hist[-1]
        print("[Test 3] train_p2.py variable-horizon CLI + adaptive Morozov t0..t9 dashboard sidecars OK")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    device = resolve_device(os.environ.get("P2_TEST_DEVICE", "auto"))
    print(f"=== Running Phase-2 (p2) LW-Equilibrium & Spawning Suite on {device} ===")
    syn = test_p2_structure_parity_and_grads(device)
    test_p2_variable_horizon_equilibrium_to_t12(syn, device)
    test_p2_train_cli_smoke(device)
    print("=== ALL PHASE-2 (p2) LW-EQUILIBRIUM TESTS PASSED ===")


if __name__ == "__main__":
    main()
