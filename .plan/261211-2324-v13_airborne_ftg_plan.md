# `v13` Plan — Airborne Gravity Gradiometry (FTG / AGG) via Analytical Pohánka Formula

**Date**: 2026-12-11 (23:24 UTC)  
**Branch**: `feature/v13` (branched from `feature/v12` commit `07ee9e3`)  
**Baseline**: Pruned `v12_heavy` (`use_deriv_stem=False`, `use_stage2_pd2=False`, 10.56 M params, 50.4 MB deduped ONNX)

---

## 1. Motivation & Physics Findings

Evaluating `v12_heavy_ws` showed that single-component vertical gravity ($g_z$) is close to the physical information ceiling:
- 94% of the remaining 3D difference volume cancels out in $g_z$ (`||G(diff)|| / ||G(|diff|)|| = 0.056`), and 85–90% of validation misfit stems from smooth low-frequency harmonic nuisance (off-grid exterior masses, 3D host-rock clutter, regional bowls).
- Porting Mod3D's analytical Pohánka gradient tensor (`pfld::Facet::FldVladoGrd` in `pfld/include/pfld/facet.hpp`) to 6-face voxel prisms quantified three major gains from airborne gravity gradiometry (FTG / AGG):
  - **2.4× higher effective degrees of freedom** on airborne surveys at 80 m AGL (21.2 DOF at 3 E vs. 8.7 DOF for 0.30 mGal airborne $g_z$; shallow 200–500 m resolution 0.312 vs. 0.130).
  - **12.2× stronger off-grid regional-mass rejection** in $g_{zz}$ after planar detrending (0.091 vs. 1.110 contamination ratio for $g_z$).
  - **1.27×–1.61× stronger visibility** of `v12`'s remaining 3D error volume across 1–80 m AGL, while keeping joint $g_z$ ($1/r^2$) + FTG ($1/r^3$) optimal for deep keels (+38% deep resolution over FTG alone).

---

## 2. Analytical Pohánka Forward Formulation

We adopt **Vladimír Pohánka's (1988, 1998) exact singularity-free analytical line-integral formula**, matching `pfld::Facet::FldVladoGrd` verbatim:
- **Zero singularities** on prism faces, edges, corners, and low-clearance draped DEM topography (`z_eps` regularization + sign-split `log` branch + `atan(2wd / ...)`).
- **Exact Laplace tracelessness**: $|g_{xx} + g_{yy} + g_{zz}| \le 10^{-12}\text{ E}$.
- **Exact derivative parity**: $g_{zz} = \partial g_z / \partial z$, $g_{xz} = \partial g_z / \partial x$, $g_{yz} = \partial g_z / \partial y$ to machine precision.
- **Scale invariance**: Gravity gradients scale as $G \rho \propto L^0$ (unlike $g_z \propto L^1$). Eötvös values are invariant under arbitrary domain cell scaling (`10 m`, `50 m`, `500 m`) — C++ resampling needs zero length-scale rescaling on FTG channels.
- **Canonical 5-component traceless basis** (in Eötvös, `1 E = 10^-9 s^-2 = 10^-4 mGal/m`):
  1. `g_zz` — vertical gradient (regional-rejection anchor; horizontal faces only in C++ `InterfaceMesh`)
  2. `g_xz` — x-derivative of $g_z$
  3. `g_yz` — y-derivative of $g_z$
  4. `g_uv = 0.5 * (g_xx - g_yy)` — differential curvature (Falcon AGG native component)
  5. `g_xy` — cross curvature (Falcon AGG native component)

---

## 3. Unified Modality-Masked Input Contract (13 Channels)

A single `v13` model handles **ground $g_z$ only**, **airborne FTG only** (full 5-tensor or Falcon partial `[g_zz, g_uv, g_xy]`), and **joint ground $g_z$ + airborne FTG at independent heights**:

| Channels | Meaning | Units / Normalization |
| :---: | :--- | :--- |
| 0–5 | Inherited `v12` contract (`gz`, `terr`, `valid_mask_gz`, `log_aspect`, `clearance_gz`, `detrend_mode`) | Identical to `v12` (`gz` scaled by `50 m / L_eff`) |
| 6–10 | Traceless Marussi tensor `[g_zz, g_xz, g_yz, g_uv, g_xy]` | Eötvös (length-scale invariant; 0 when unavailable) |
| 11 | `valid_mask_ftg` in [0, 1] | 0 = FTG absent / missing flight lines |
| 12 | `clearance_ftg` = `ftg_clearance_m / dxy` (clamped [0, 8.0]) | Independent of `clearance_gz` (supports ground $g_z$ + airborne FTG) |

*(Optional partial-tensor support: if Falcon `[g_uv, g_xy]` without `[g_xz, g_yz]` is needed explicitly, either reconstruct `g_zz` via standard Falcon Fourier integration before inference or reserve per-component mask bits.)*

### D4 Rank-2 Tensor Equivariance

Under 90° CCW grid rotation (`torch.rot90(t, k=1, dims=(-2, -1))` mapping `(i, j) -> (-j, i)`):
- `g_zz -> g_zz` (spin-0 scalar)
- `(g_xz, g_yz) -> (-g_yz, +g_xz)` (spin-1 vector)
- `(g_uv, g_xy) -> (-g_uv, -g_xy)` (spin-2 quadrupole)

Under y-axis reflection (`torch.flip(t, dims=(-1,))` matching `dataset.augment_d4`, mapping `(i, j) -> (i, -j)`):
- `g_zz -> g_zz`, `g_xz -> +g_xz`, `g_yz -> -g_yz`, `g_uv -> +g_uv`, `g_xy -> -g_xy`.

---

## 4. Phased Implementation Plan

### Phase A — Decoupled Analytical Pohánka FTG Engine (`.inv/python/v13/`)
1. `v13/pohanka.py`:
   - `pohanka_facet_grad`, `pohanka_prism_grad`, `pohanka_prism_grad_independent` (exact port of `pfld::Facet::FldVladoGrd`).
   - `TerrainPohankaFTGOperator`: differentiable batched 2D-FFT multi-level draped forward operator (`(B, C, nz, nx, ny) -> (B, C, 5, nx, ny)` in Eötvös), reusing `TerrainGravityOperator`'s unique-`w1` plane deduplication for fast initialization and exact autograd adjoints.
   - `apply_d4_ftg_tensor`: exact D4 rank-2 tensor augmentation verified against rotated 3D forward runs.
   - `simulate_airborne_ftg_batch`: realistic airborne FTG noise (1.5–6.0 E white + flight-line correlated), terrain-density Bouguer clutter (`_add_bouguer_topo_clutter`), and modality dropout (30% `gz`-only, 30% `FTG`-only, 40% joint `gz + FTG` with independent clearances).
2. `v13/test_v13_pohanka.py`:
   - Bit-level C++ `pfld::Facet::FldVladoGrd` parity test (`< 1e-12` error).
   - Laplace tracelessness, finite-difference `prism_gz` parity, dimensional scale invariance (`10 m / 50 m / 500 m`), brute-force vs. draped FFT parity, PyTorch autograd adjoint dot-product test, and exact 8-symmetry D4 tensor equivariance test.

### Phase B — `v13` Architecture & CoreML-Safe Physics (`v13/blocks.py`, `v13/model.py`)
1. Pruned `v12` backbone (`ch_vox = 48`, no `deriv_stem`, no `Stage-2 PD2`) widened block-triangularly at `enc0` (`20 -> 27` channels) + lightweight FTG modality conditioning in `scale_mlp`.
2. `OddPyramidPohankaFTG`: compact CoreML-safe near-field (`9×9`) + mid-field (`3×3`) Pohánka operator exploiting $1/r^3$ locality (`g_zz, g_xz, g_yz` at Stage-1 `32×32`; `g_zz` at Stage-2 `64×64`), with zero far-field bloat.
3. Modality-gated joint `(g_z, g_zz)` `PolarityAmplitudeProjector` + `load_v12_to_v13_warmstart` (zero regression on `gz`-only at Epoch 0).
4. ONNX opset-17 + constant deduplication + CoreML `MLProgram` (>97% ANE offload, ~54–57 MB target) + MPS FP16 NaN = 0 verification.

### Phase C — Training, Evaluation & C++ Drop-In Integration
1. Wire `--variant v13` into `train.py`, `evaluate.py` (adding airborne FTG & joint `gz + FTG` validation buckets), `losses.py` (modality-masked FTG forward data-misfit term), and `export_onnx.py`.
2. Extend `inv::NeuralPriorInference` ([neural_prior.hpp](file:///Users/igorcerovsky/Documents/Mod3D/.inv/include/inv/neural_prior.hpp)) to auto-detect 13-channel `v13` ONNX models and feed scale-invariant Eötvös FTG grids when available (zero-filling channels 6–12 seamlessly for `gz`-only surveys).
3. Warm-start Phase-1 training from pruned `v12_heavy` (~60–80 epochs) followed by Phase-2 FGN fine-tuning.
