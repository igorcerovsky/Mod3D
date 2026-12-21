"""Phase-2 (`p2`) verification suite for the Residual-Driven Spawning Polyhedral Amoeba.

Verifies on MPS/CPU:
  1. Progressive slot schedule ``k_alive = [3, 3, 4, 5, 5, 5]``, terrain/floor clearance,
     exact ``0.00e+00`` blind zero-prior parity across both spawn checkpoints, and full
     gradient flow into ``encoder``, ``seed_head``, ``spawn_head``, ``slice_cross_attn``,
     and ``evolver``.
  2. Hard-scene spawning mini-overfit proof on ``NestedHalo`` / ``VertStack`` / ``FaultSplit`` /
     ``TightCluster`` scenes: verifies loss & misfit plunge across ``t=0..5`` and residual
     spawning activates cleanly.
  3. 2-epoch ``train_p2.py`` CLI smoke test + ``--resume`` / ``--warm-restart`` + native 3D
     polyhedral dashboard sidecars (``t0..t4``, ``polish``, ``pred_meshes``).
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time

import torch
from torch.utils.data import DataLoader

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_THIS_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

from polyhedral.amoeba import AmoebaConfig, sample_map_at_xy
from polyhedral.dataset_p1 import PolyhedralSceneDataset, synthesize_p1_batch
from polyhedral.losses_p2 import PolyhedralAmoebaLossV2
from polyhedral.model_p2 import PolyhedralAmoebaNetV2
from polyhedral.train_p1 import resolve_device
from polyhedral.train_p2 import main as train_p2_main


def test_p2_structure_parity_and_grads(device: torch.device) -> dict[str, torch.Tensor]:
    cfg = AmoebaConfig()
    ds = PolyhedralSceneDataset(
        n_samples=4, cfg=cfg, grid_n=24, min_bodies=2, max_bodies=4, max_slots=5,
        hard_prob=1.0, clutter_prob=0.75, seed=321,
    )
    raw = next(iter(DataLoader(ds, batch_size=4, shuffle=False)))
    syn = synthesize_p1_batch(raw, cfg, device, station_chunk=192)

    model = PolyhedralAmoebaNetV2(
        cfg=cfg, k_init=3, max_slots=5, n_evo_steps=5, spawn_before_steps=(2, 3),
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    # 1. Blind zero-prior parity
    model.eval()
    with torch.no_grad():
        o_none = model(syn["obs_gz"], syn["terrain"], syn["stations"], prior_vec=None)
        o_zero = model(syn["obs_gz"], syn["terrain"], syn["stations"], prior_vec=torch.zeros(4, 7, device=device))
    parity = float((o_none["final"]["gz_pred"] - o_zero["final"]["gz_pred"]).abs().max().item())
    assert parity == 0.0, f"Blind zero-prior parity broken in p2: {parity}"

    # 2. Verify progressive k_alive schedule & spawn events
    k_sched = [r["k_alive"] for r in o_none["trajectory"]]
    assert k_sched == [3, 3, 4, 5, 5, 5], f"Unexpected k_alive schedule: {k_sched}"
    assert len(o_none["spawn_events"]) == 2
    assert o_none["salience_tok"].shape == (4, 24 * 24)
    assert o_none["spawn_events"][0]["res_sal_tok"].shape == (4, 24 * 24)

    # Verify terrain & floor safety on final decoded polyhedra
    fdec = o_none["final"]["decoded"]
    ring = fdec["verts"][:, :, : cfg.n_slices * cfg.n_angles, :]
    z_terr = sample_map_at_xy(syn["terrain"], ring[..., :2], cfg.domain_x_m, cfg.domain_y_m).squeeze(-1)
    assert float((ring[..., 2] - z_terr).amin().item()) >= cfg.min_clearance_m - 1e-2
    assert float(ring[..., 2].amax().item()) <= cfg.z_floor_m + 1e-2

    # 3. Full gradient flow across encoder, seed_head, spawn_head, slice_cross_attn, evolver
    model.train()
    crit = PolyhedralAmoebaLossV2(cfg=cfg).to(device)
    t0 = time.perf_counter()
    out = model(syn["obs_gz"], syn["terrain"], syn["stations"], prior_vec=syn["prior_vec"])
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
    g_sp_ex = float(model.spawn_head.head_exist[-1].weight.grad.norm().item())
    g_slice = float(model.evolver.slice_cross_attn.rel_bias_mlp[-1].weight.grad.norm().item())
    g_evo = float(model.evolver.head_rad[-1].weight.grad.norm().item())
    assert all(g > 0.0 for g in (g_enc, g_seed, g_sp_sal, g_sp_rho, g_sp_ex, g_slice, g_evo)), (
        f"Zero gradient detected: enc={g_enc} seed={g_seed} sp_sal={g_sp_sal} sp_rho={g_sp_rho} "
        f"sp_ex={g_sp_ex} slice={g_slice} evo={g_evo}"
    )
    print(
        f"[Test 1] p2 ({n_params/1e6:.2f}M) | k_alive={k_sched} | parity={parity:.2e} | "
        f"fwd+bwd={dt_ms:.1f}ms (B=4) | loss={loss.item():.3f} res_sal={stats['res_salience']:.3f} | "
        f"grads: enc={g_enc:.3f} sp_sal={g_sp_sal:.3f} sp_rho={g_sp_rho:.3f} slice={g_slice:.4f} OK"
    )
    return syn


def test_p2_overfit_hard_spawning(syn: dict[str, torch.Tensor], device: torch.device) -> None:
    cfg = AmoebaConfig()
    torch.manual_seed(7)
    model = PolyhedralAmoebaNetV2(
        cfg=cfg, k_init=3, max_slots=5, n_evo_steps=5, spawn_before_steps=(2, 3),
    ).to(device)
    crit = PolyhedralAmoebaLossV2(cfg=cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=6.0e-4, weight_decay=1e-4)

    t0 = time.perf_counter()
    l0 = None
    for it in range(45):
        opt.zero_grad(set_to_none=True)
        out = model(syn["obs_gz"], syn["terrain"], syn["stations"], prior_vec=syn["prior_vec"])
        loss, stats = crit(
            out["trajectory"], syn["clean_gz"], syn["gt_dec"], syn["gt_mask"], syn["prior_vec"],
            salience_tok=out["salience_tok"], tok_coords_01=out["tok_coords_01"], spawn_events=out["spawn_events"],
        )
        if l0 is None:
            l0 = float(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()

    dt = time.perf_counter() - t0
    m_seq = [stats[f"misfit_t{t}"] for t in range(6)]
    assert float(loss.item()) < 0.55 * l0, f"Overfit loss did not drop enough: {l0:.3f} -> {loss.item():.3f}"
    assert m_seq[-1] < m_seq[0], f"Final misfit did not beat t=0 seed: {m_seq}"
    print(
        f"[Test 2] p2 hard-scene overfit ({dt:.1f}s) | loss {l0:.3f} -> {loss.item():.3f} | "
        f"mis [{' -> '.join(f'{m:.3f}' for m in m_seq)}] | res_sal={stats['res_salience']:.3f} OK"
    )


def test_p2_train_cli_smoke(device: torch.device) -> None:
    tmp_dir = tempfile.mkdtemp(prefix="mod3d_p2_smoke_")
    common = [
        "--steps", "4", "--batch-size", "2", "--grad-accum", "2",
        "--val-samples", "4", "--val-iou-samples", "4", "--workers", "2",
        "--warmup-epochs", "1", "--save-dir", tmp_dir, "--device", str(device),
    ]
    try:
        train_p2_main(["--epochs", "2", "--polish-eval-steps", "5", *common])
        for fname in (
            "best_p1.pt", "last_p1.pt", "history_p1.json", "dashboard.html",
            "vol3d_meta.json", "vol3d_latest.json", "vol3d_best.json",
        ):
            fp = os.path.join(tmp_dir, fname)
            assert os.path.exists(fp) and os.path.getsize(fp) > 0, f"Missing {fname}"
        ck = torch.load(os.path.join(tmp_dir, "last_p1.pt"), map_location="cpu", weights_only=False)
        assert ck["arch"] == "p2" and ck["model_kwargs"]["k_init"] == 3 and ck["model_kwargs"]["max_slots"] == 5
        with open(os.path.join(tmp_dir, "vol3d_latest.json"), "r", encoding="utf-8") as f:
            vlat = json.load(f)
        assert set(["t0", "t1", "t2", "t3", "t4", "polish"]).issubset(vlat["p1_steps"].keys())
        assert "pred_meshes" in vlat and "pred_meshes" in vlat["p1_steps"]["t2"]

        # Warm restart + dashboard_p1 sync compatibility with arch="p2"
        train_p2_main(["--epochs", "1", "--resume", os.path.join(tmp_dir, "last_p1.pt"), "--warm-restart", *common])
        with open(os.path.join(tmp_dir, "history_p1.json"), "r", encoding="utf-8") as f:
            hist = json.load(f)
        assert hist[-1]["epoch"] == 3
        print("[Test 3] train_p2.py CLI smoke + warm-restart + 3D polyhedral mesh sidecars (t0..t4 + polish) OK")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    device = resolve_device(os.environ.get("P2_TEST_DEVICE", "auto"))
    print(f"=== Running Phase-2 (p2) Residual-Spawning Verification Suite on {device} ===")
    syn = test_p2_structure_parity_and_grads(device)
    test_p2_overfit_hard_spawning(syn, device)
    test_p2_train_cli_smoke(device)
    print("=== ALL PHASE-2 (p2) TESTS PASSED ===")


if __name__ == "__main__":
    main()
