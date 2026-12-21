# `p2` Design Plan — Residual-Driven Spawning Polyhedral Neural Amoeba

**Date:** 2026-12-21  
**Branch:** `feature/inv-polyhedral`  
**Predecessor:** `p1_hard_sliceattn` (`60a5ab0`, 280 ep, 128-scene unseen benchmark: `IoU = 0.693`, `mis_hard = 7.16%`, `cnt = 84.4%`, `|dz| = 28 m`)

---

## 1. Motivation & Diagnosis from `p1` Benchmarks

Our 128-scene unseen benchmark comparing `p1_hard` vs. `p1_hard_sliceattn` proved two clear facts:

1. **Cross-body slice-level attention (`CrossBodySliceAttention`) works at zero MPS cost** (`165.7 s/ep` vs. `166.3 s/ep`):
   - `NestedHalo`: IoU `0.707 → 0.734`, misfit `9.19% → 5.03%`
   - `VertStack`: IoU `0.609 → 0.625`, count accuracy `77.8% → 88.9%`
   - `FaultSplit`: `|dz|` `53 m → 36 m`, misfit `11.80% → 8.87%`
2. **Simultaneous `t = 0` NMS placement is the remaining structural bottleneck**:
   - `TightCluster` (`IoU = 0.520`, `cnt = 66.7%`) and `FaultSplit` (`cnt = 50–63%`) fail when two bodies sit `< 420 m` apart or share a single merged gravity peak at `t = 0`.
   - `NestedHalo`, `VertStack`, and `SaltComplex` (caprock over salt) have **two bodies sharing the exact same `(x, y)` peak** in `obs_gz` — so `t = 0` NMS can only drop one seed there and forces a distant background slot to migrate hundreds of meters across the domain.

**Core `p2` idea:** Replace simultaneous all-slots-at-`t=0` placement with **staged residual-driven spawning** (an iterative Clean/OMP-style physics decomposition inside the differentiable neural amoeba loop). Once primary bodies grow at `t = 0 → 1`, subtracting their exact analytical Pohanka gravity exposes the **exact missing body** in `r^(t) = obs_gz - gz_pred^(t)` — whether it is a nested core, caprock, stacked partner, abutting contact, or close cluster neighbor.

---

## 2. `p2` Architecture (`model_p2.py`)

### 2.1 Zero-Extra-Compute Staged Schedule (`K_init = 3 → 4 → 5`, `T = 5`)

Instead of evaluating all `K = 5` slots at every step from `t = 0`, `p2` activates slots progressively along a fixed, static schedule (100% MPS / ONNX / CoreML-friendly — no jagged per-sample shapes):

| Step | Active Slots `k_alive` | Operation |
|---|---:|---|
| `t = 0` | `3` | Full-res `24×24` Salience-NMS (`nms_radius = 280 m`) drops `3` compact primary seeds → Pohanka `gz^(0)` |
| `t = 1` | `3` | `AmoebaEvolutionBlock` (1st bold grow/shrink step — fits primary bodies) → Pohanka `gz^(1)` |
| **Spawn #1** | `3 → 4` | **`ResidualSpawnHead`** inspects `r^(1) = obs_gz - gz^(1)` and drops slot 3 at the peak of the residual salience map (no XY exclusion against active bodies!) |
| `t = 2` | `4` | `AmoebaEvolutionBlock` + `CrossBodySliceAttention` → Pohanka `gz^(2)` |
| **Spawn #2** | `4 → 5` | **`ResidualSpawnHead`** inspects `r^(2) = obs_gz - gz^(2)` and drops slot 4 at any remaining unmodeled residual peak |
| `t = 3` | `5` | `AmoebaEvolutionBlock` + `CrossBodySliceAttention` → Pohanka `gz^(3)` |
| `t = 4` | `5` | `AmoebaEvolutionBlock` + `CrossBodySliceAttention` → Pohanka `gz^(4)` |
| `t = 5` | `5` | `AmoebaEvolutionBlock` + `CrossBodySliceAttention` (final refinement) → Pohanka `gz^(5)` |

- **Exact Pohanka compute parity with `p1`**:
  - `p1` (`K=5, T=4`): `5 + 5 + 5 + 5 + 5 = 25` body-evaluations per sample.
  - `p2` (`K_init=3, +1 @ t=2, +1 @ t=3, T=5`): `3 + 3 + 4 + 5 + 5 + 5 = 25` body-evaluations per sample (**identical compute**, while giving 5 evolution steps and 3–4 full grow/shrink steps to every spawned body!).
- Parameter count: `~2.45M` (`+~0.13M` over `p1_hard_sliceattn` for `ResidualSpawnHead` + `24×24` salience head).

### 2.2 Full-Resolution `24×24` Salience Map (`FieldEncoder2D`)
- Move `salience_head` from the coarse `12×12` token grid (`267 m` spacing) to the full-resolution `24×24` FPN map `enc_map` (`133 m` spacing).
- Tighten `t = 0` `nms_radius_m` from `420 m` → `280 m` (safely above diagonal `133 × √2 = 188 m`, avoiding diagonal duplicate anchors while separating `TightCluster` and `FaultSplit` peaks right at `t = 0`).

### 2.3 `ResidualSpawnHead` (Shared Across Spawn Checkpoints)
Given the live detached residual `res_norm = (obs_gz - gz_pred) / scale_s` and `res_feat` from `res_cnn`:

1. **Residual Salience Map `res_sal (B, H, W)`** (full `24×24` resolution):
   - Physics-anchored: `3.0 · |res_norm| + 0.5 · |∇res_norm| - 1.2 + learned_res_sal_head(res_feat, enc_map)`.
   - Supervised by a **missing-GT CenterNet heatmap** (see §3), teaching it to ignore smooth 2D geological background clutter while lighting up sharply on any unmodeled body (including `NestedHalo` cores and `VertStack` / `SaltComplex` partners directly above or inside an active body).
2. **Global Peak Selection (No XY Exclusion Against Active Bodies)**:
   - Picks the single argmax `(x*, y*)` of `res_sal` (with a mild border margin penalty only).
   - Because active bodies are already subtracted from `r^(t)`, a residual peak directly on top of an existing body is guaranteed to be a genuine depth/nested mismatch (caprock, core-in-host, or vertical stack).
3. **Context-Aware Seed Initialization**:
   - Builds a fresh slot query `q_spawn (B, 1, D)` by combining local `res_feat(x*, y*)`, `enc_map(x*, y*)`, peak coordinates/salience, `cond` (scale + bias-free prior), and cross-attending to the existing active body queries `q_active (B, k_alive, D)` so the new seed knows the depth and density of the body it is spawning inside/beside.
   - Predicts compact initial parameters:
     - `center_xy_raw`: anchored at `(x*, y*)` + bounded `±180 m` learned offset.
     - `z_top_raw`, `dz_raw`, compact `r0` (`~70–180 m`), zero dip drift, zero `h ≥ 1` harmonics.
     - `rho_raw`: **sign-nudged by the live residual polarity `res_norm(x*, y*)`** (`+0.85 * res_norm_at_peak`) — positive residual automatically nudges dense caprock/ore (`Δρ > 0`), negative residual automatically nudges cavity/salt (`Δρ < 0`).
     - `exist_logit`: calibrated to fire `> 0` only when a real missing body exists; stays `< -2` on clean/already-fitted scenes so reserve slots remain dormant even under correlated clutter.
4. **Trust-Region Step Schedule**:
   - Newly spawned slots track their own per-slot **age** `age_k = t - t_born_k` so a body spawned at `t = 2` takes bold initial grow steps (`step_scale(age_k) = 1 / (1 + 0.30 * age_k)`) while already-mature `t = 0` bodies make fine damped adjustments!

### 2.4 `CrossBodySliceAttention` Enabled by Default
- Uses the proven `CrossBodySliceAttention` from `model_p1.py` (`+66.7K` params, 7 pairwise 3D slice geometry features) at every evolution step `t = 1..5`, operating cleanly over `(B, k_alive * S, D)`.

---

## 3. Spawning-Aware Loss (`losses_p2.py`)

1. **Alive-Masked Multi-Step Deep Supervision**:
   - Each trajectory record carries `k_alive` (`3, 3, 4, 5, 5, 5`).
   - Final-step Hungarian matching (`t = 5`) assigns active slots to GT bodies.
   - At any earlier step `t`, a matched slot `pk` is supervised **only if `pk < k_alive`** (unborn reserve slots are never penalized before they spawn!).
   - Pohanka data misfit (`rel_l2 + 0.35 * rel_l1`) and monotonic step penalty (`lambda_mono`) apply across all steps `t = 0..5` as in `p1`.
2. **Missing-Body Residual Salience Loss (`lambda_res_sal = 1.0`)**:
   - At each spawn checkpoint (`t = 1` before Spawn #1, `t = 2` before Spawn #2):
     - Determine which GT bodies are **not yet well-covered** by currently active slots (`p_k >= 0.35`) via a fast no-grad bipartite match (or centroid distance + density sign check: a GT body is "missing" if no active slot is matched to it within `260 m` 3D distance and matching density sign).
     - Build a `24×24` CenterNet Gaussian target heatmap (`sigma = 200 m`) over **only those missing GT bodies** (all zeros if every GT body is already covered!).
     - Supervise `res_sal` with positive-weighted BCE (`w = 1 + 6 * tgt`).
   - This gives `ResidualSpawnHead` a razor-sharp training signal to spawn on real missing bodies and **stay silent on background clutter**.
3. **Preserve All Proven `p1` Losses**:
   - Volume-aware pairwise repulsion (`min_sep_m = 220 m`, `exp(-|log(V_i/V_j)|)`), smoothness + terrain-shift restoring gradient, `prior_bounds_loss`, `lambda_binary` ramp (`0.4 → 0.8`), and hard-gated validation selection score.

---

## 4. Compatibility, Files & Verification Plan

### Files to Add / Update (Clean Decoupling from `p1`)
- **Keep `model_p1.py` / `losses_p1.py` / `train_p1.py` untouched** so all existing `p1` checkpoints and tests remain 100% intact.
- Add:
  - `.inv/polyhedral/model_p2.py` — `FieldEncoder2D` (`24×24` salience), `ResidualSpawnHead`, `PolyhedralAmoebaNetV2` (`p2`).
  - `.inv/polyhedral/losses_p2.py` — `PolyhedralAmoebaLossV2` (alive-masked deep supervision + missing-body residual salience BCE).
  - `.inv/polyhedral/train_p2.py` — Training CLI reusing `dataset_p1.py`, `dashboard_p1.py` (works directly with `t=0..5` + `Polish` + `▶ Grow`!), and `amoeba.py`.
  - `.inv/polyhedral/test_p2.py` — Full MPS verification suite:
    1. Exact `0.00e+00` blind zero-prior parity (including across both spawn checkpoints!).
    2. Progressive `k_alive = [3, 3, 4, 5, 5, 5]` tensor shapes, terrain/floor clearance, and full gradient flow into `encoder`, `seed_head`, `spawn_head` (`res_sal` + `q_spawn` + heads), `slice_cross_attn`, and `evolver`.
    3. Targeted **`NestedHalo` + `VertStack` + `TightCluster` mini-overfit test** proving a slot actively spawns at `t=2` on the residual bullseye and grows to cut misfit!
    4. 2-epoch CLI smoke test + dashboard `vol3d_latest.json` (`p1_steps: t0..t4, polish`) + `jsc` check.
    5. 1-epoch MPS timing benchmark confirming `~165–170 s/ep` parity with `p1`.
- Update `dashboard_p1.py` & `export_demo_p.py` with a 5-line model-loader helper (`p1` vs `p2` based on `ckpt.get("arch", "p1")`) so the native WebGL2 3D Polyhedra dashboard and `.inv/demo/polyhedral.html` support `p2` seamlessly!

---

## 5. Expected Impact on Hard Regimes

| Regime | `p1_hard_sliceattn` (128 unseen) | `p2` Target | Mechanism |
|---|---:|---:|---|
| `TightCluster` IoU / Count | 0.520 / 67% | **> 0.65 / > 85%** | `24×24` `280 m` NMS + residual spawning of missed cluster bodies |
| `FaultSplit` IoU / Count | 0.614 / 50% | **> 0.70 / > 80%** | Spawn #1 drops directly on the unmodeled offset fault block |
| `NestedHalo` IoU / Misfit | 0.734 / 5.03% | **> 0.78 / < 3.5%** | Spawn #1 drops core right at the host-subtracted residual bullseye |
| `VertStack` IoU / Count | 0.625 / 89% | **> 0.68 / > 92%** | Spawn #1 drops secondary depth layer with residual-sign-nudged `ρ` |
| Overall 128-scene IoU / Misfit | 0.693 / 7.16% | **> 0.74 / < 5.0%** | Same 25 Pohanka body-evals/sample, zero runtime penalty |
