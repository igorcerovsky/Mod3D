# 3D Potential Field Neural Inversion: Complete Training Guide

> **A Comprehensive Guide to Training Physics-Informed 3D Swin Transformers for Mod3D**  
> *Isolated Bodies & Cavities, Planar Dipping Faults, Multi-Aspect Anisotropy & Station Infill, Green's Vertical Decay Bias, Aleatoric Uncertainty NLL, Differentiable Nagy-Prism Physics, Apple Silicon CoreML/Pure FP32 MPS & Live Training GUI*

---

## 1. Executive Training Strategy

Inverting surface potential field data (gravity $\Delta g$ and magnetics $\Delta T$) into 3D subsurface physical properties ($\Delta \rho, \chi$) is ill-posed and non-unique. Because the Earth has no vast database of true subterranean 3D density volumes with matching surveys, naive deep learning approaches fail:
* Training purely on simple geometric shapes without terrain produces models that fail on real relief (*Out-of-Distribution breakdown*).
* Training purely unsupervised on data misfit $\|G\mathbf{m} - \mathbf{d}\|_2^2$ causes the network to collapse into the non-uniqueness trap, placing all anomalies directly at the ground surface (*Depth attenuation bias*).
* Symmetric L1/L2 penalties produce unphysical opposite-sign "compensating halos" (e.g. negative density halos wrapping a positive orebody to artificially cancel gravity tails) and classic L2 Soft Dice leads to spiky core overshoots on partial volume coverage.
* Global contrast normalization causes weak deep rock bodies to be ignored when high-contrast cavities are present in the same domain.

To solve this, `.inv` employs a **Three-Phase Hybrid Training Strategy**:

```
+---------------------------------------------------------------------------------------------------------+
|                                    3-PHASE HYBRID TRAINING FRAMEWORK                                    |
+---------------------------------------------------------------------------------------------------------+
|                                                                                                         |
|   PHASE 1: SYNTHETIC DATA GENERATION            PHASE 2: PHYSICS-GUIDED TRAINING      PHASE 3: TEST-TIME    |
|   (Stratified Bodies, Cavities & Terrain)       (Differentiable Forward Loop)         ADAPTATION (Mod3D)    |
|                                                                                                         |
|   +--------------------------+                  +---------------------------+         +-------------------+ |
|   | On-The-Fly Geometry      |                  | Draped Nagy Operator G    |         | Real Survey Data  | |
|   | - Waste & ore rock bands |                  | (2-ch batched forward)    |         | from Mod3D JSON   | |
|   | - 50/50 air & water cav. |                  +-------------+-------------+         +---------+---------+ |
|   | - 35/35/30% depth strat. |                                |                                 |           |
|   | - Taper / fold / bend    |                                v                                 v           |
|   | - Planar faults & offsets|                  +---------------------------+         +-------------------+ |
|   | - Ground to drone clear. |                  | Compound Inversion Loss   |         | Pre-trained v5.1  | |
|   | - Missing-station infill |                  | - Fused 3D dilations +gap | ------> | Domain-Scaled     | |
|   +------------+-------------+                  | - Shifted beta-Laplace NLL|         | 5-ch Input        | |
|                |                                | - Stride-2 delta-forward  |         | + Uncertainty Sig | |
|                v                                | - Class-bal CE + bdy Dice |         +---------+---------+ |
|   +--------------------------+                  | - Fixed-denom face jumps  |                   |           |
|   | v5.1 Physics/Geology Swin|                  | - Signed L1-IoU + EDT aux |                   v           |
|   | + Green's Vertical Bias  |                  | - Opposite-halo penalty   |         +-------------------+ |
|   | + Mid-Stage Log-Var Head |                  | - Charbonnier RMSE + grad |         | Uncertainty-      | |
|   | + 18-ch D4 Stem + Occ    |                  +---------------------------+         | Weighted IRLS     | |
|   +--------------------------+                                                        | Refinement        | |
|                                                                                       +-------------------+ |
+---------------------------------------------------------------------------------------------------------+
```

---

### 1.1 `v6.1` Upgrades Summary

Building on `v5.1` and `v6`, **`v6.1`** introduces drop-in architectural, physics, loss, training, and visualization upgrades while keeping the `(1, 5, 64, 64)` static ONNX contract and single-partition CoreML MLProgram compatibility:

* **Forward & Physics Conditioning ([`model_swin3d.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/model_swin3d.py))**:
  * `OddPyramidGravity` expands `aspect_knots` to 5 knots (`[0.55, 0.75, 1.00, 1.20, 1.40]`) and 32 rational `self_knots` (`u_self_knots`), cutting mid-aspect and self-column forward errors while avoiding redundant adjoint passes via analytical `sensitivity_norm`.
  * Restores `GreensVerticalBias` inside `CoreMLAxialGlobalBlock3D`, adds learnable depth-weighted feedback (`bp_z_beta`, init `0.85`), decouples Stage-1 output heads (`proto_head_init`), adds `cls_depth_prior` lithology depth logits, smooths `occ_4d` occupancy gating, initializes `logvar_out.bias = -4.0`, and auto-migrates `v6.0` checkpoints in `_load_from_state_dict`.
* **Dataset & Survey Parity ([`dataset.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/dataset.py), [`forward.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/forward.py))**:
  * Ground-primary survey mix plus elevated relief-draped airborne clearance (`CLEARANCE_CLAMP_V6 = 8.0`), C++ `BackgroundBasis::evaluate()` parity detrending (`cpp_border_eval`, `cpp_border_proj`), disabled Bouguer clutter poisoning (`bouguer_err_prob = 0.0`), bimodal `landfill_plume` thickness, steep dykes, and rebalanced structural archetypes (`listric_graben`, `folded_horizons`, `tight_cluster`, `vertical_stack`, `abutting_contact`).
* **Losses & Smooth Evaluation ([`losses.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/losses.py), [`evaluate.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/evaluate.py))**:
  * Removes asymmetric `+0.20 * overshoot` from `l_fg`, sets `lambda_rho_init = 0.10`, tunes Huber-Gaussian NLL (`c_h = 3.0`, stronger `nll_far` calibration), and uses detrend-invariant `_border_project_2d` data misfit.
  * Replaces hard step-cutoff IoU with an anchored smooth support transition (`_smooth_support` in `evaluate.py` and `_unit_and_instance_iou_loss_v6` in `losses.py`) plus far-background coverage (`w_bg_far = d3 + 0.20 * (1 - d3)`), penalizing sub-threshold empty-cell false positives continuously.
  * Adds 4-bucket stratified validation (`make_v6_val_buckets`) and uncertainty calibration metrics (`compute_calibration_metrics`: `unc_spearman`, `aurc`, `bd_sig_err_ratio`, `fg_1sig_cov`).
* **Resume & Scheduler Persistence ([`train.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/train.py))**:
  * Adds `build_resume_v6_scheduler` with `--warm-restart`, `--total-epochs`, `--reset-best`, and persisted `optimizer_state_dict` / `sched_state_dict` for seamless multi-stage continuation.
* **C++ Inference, Web Demo & Dashboards ([`neural_prior.hpp`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/include/inv/neural_prior.hpp), [`dashboard.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/dashboard.py), [`export_demo.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/export_demo.py))**:
  * Supports 2D spatial clearance conditioning (`ceiling 8.0`) in C++ `NeuralPriorInference` and `Inversion3DDialog`.
  * Updates `.inv/demo/` to 64 random validation scenes (8 samples $\times$ 8 categories) using versioned sidecars (`vol3d_v6.1_meta.js`, `vol3d_v6.1_best.js`), and adds independent 3D relief surface coloring toggles (`Topography` / `Field` on Truth; `Predicted` / `Difference` on Predicted).

### 1.2 `v9` & `v9.1` Upgrades Summary

Building on the controlled `v3`–`v8` ablation findings (where `v7`/`v8`'s 3-tier slab hierarchy and stripped CoreML blocks caused shallow depth bias and `centroid_dz` regression), **`v9`** (`PotentialFieldTransformer3DV9`, `2,729,729` params in `base`, `1,355,098` in `slim`) restores depth accuracy while keeping 6-channel survey/detrend conditioning, and **`v9.1`** adds composite-safe body-lithology coherence supervision:

* **Unified Full-Resolution Decoder (`v9` / `v9.1` in [`model_swin3d.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/model_swin3d.py))**:
  * Replaces `v7`/`v8`'s 3-tier slab hierarchy (`tier_preds` / `tier_blocks`) with a single unified `(32, 64, 64)` Stage-2 decoder.
  * Restores `GroupNorm` in `SepConv25DBlock`, trilinear residual skip in `SepSubpixelUp3D`, full `z_gate + d_bias` in `DepthConditionedSkip`, 2-layer `cls_depth_prior([d_surf, z_full])`, and `logsumexp + proto_bias` prototype scoring.
  * Uses occupancy-gated Stage-1 coarse prediction (`coarse_occ_head * coarse_rho_head`), detrend-mode-aware `w_bp` physics residual feedback, and `F.softplus(bp_z_beta)` vertical sensitivity scaling.
  * Accepts 6-channel `(1, 6, 64, 64)` input (`19`-channel physics/structural stem + `9`-dim `scale_mlp` conditioning) and outputs `(density_volume, log_var_volume)`.
  * Exports cleanly to ONNX (`density_volume`, `log_var_volume`) with verified CPU (`1.77e-6` max rel diff) and CoreML EP (`5.09e-4` max rel diff, 15 partitions) parity.
  * Pruned dead experimental paths (`focus_refine.py`, `model_flow3d.py`, `train_gen_refiner.py`).
* **`v9.1` Composite-Safe Body-Lithology Coherence Loss (`--variant v9.1`, [`losses.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/losses.py))**:
  * Adds `_lithology_coherence_loss` weighted by `--lambda-coherence` (default `0.12` for `v9.1`, `0.0` for earlier variants):
    $$\mathcal{L}_{\text{coherence}} = 0.45\,\mathcal{L}_{\text{incompat}} + 0.30\,\mathcal{L}_{\text{cls\_smooth}} + 0.25\,\mathcal{L}_{\text{unit\_purity}}$$
    strictly zero at exact ground-truth match — including **composite multi-lithology bodies** (e.g. coal + ore, or ore core in mafic halo).
  * **Geophysical Incompatibility ($\mathcal{L}_{\text{incompat}}$)**: $7 \times 7$ incompatibility matrix penalizes opposite-sign mixing (`{air, water, coal, sediment}` vs `{mafic, ore}` at `1.0`) and extreme air-cavity vs sediment/coal confusion (`0.35`/`0.15`) inside bodies and sign-exclusive $d_3$ halos, while sparing adjacent same-sign bands.
  * **Within-Unit Smoothness ($\mathcal{L}_{\text{cls\_smooth}}$)**: Penalizes class probability jumps strictly across same-unit, same-lithology interior faces (zeroed across composite unit contacts and outer walls).
  * **Unit Purity & Tightened Interior Core ($\mathcal{L}_{\text{unit\_purity}}$)**: Combines per-unit pooled lithology match (`0.45`), excess within-unit variance (`0.20`, allowing true graded spreads), and interior core occupancy/crispness (`0.35`, evaluating $0.50\,p_{\text{empty}} + 0.50\,(1 - \sum_{k \ge 1} p_k^2)$ strictly on the eroded `core_mask` so empty/washed-out cores are penalized without puffing out boundaries).
* **Loss-Component Observability & Dashboard ([`losses.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/losses.py), [`train.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/train.py), [`dashboard.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/dashboard.py))**:
  * Returns exact weighted loss contributions (`wloss_*` summing to `loss_total`) and logs `train_coherence`, `val_coherence`, `train_wloss_*`, and `val_wloss_*` per epoch in `training_history.json`.
  * Plots coherence in `svgMisfit` and `training_monitor.png`, and adds a full-width **Final Loss Components** chart (`svgLossComp`) with **Val/Train** and **Log/Lin** toggles, interactive legend filtering, and per-epoch `%` share.

### 1.3 `v9.2` Upgrades Summary

Building directly on **`v9.1`**'s sharp unified 3D architecture (`PotentialFieldTransformer3DV9`, preserving 1-to-1 warm-start compatibility from `checkpoints_v9.1_hard/best_swin3d.pt`), **`v9.2`** adds three focused, low-overhead physics and training upgrades (`+23k` parameters, `< 0.7%` overhead):

* **Dual 2D Observation Denoiser (`DualResidualDenoiser2D` in [`model_swin3d.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/model_swin3d.py))**:
  * Strips spatially correlated noise and mild quadratic drift from the Stage-1 (`32x32`) and Stage-2 (`64x64`) surface residuals *before* adjoint back-projection and 2D/3D residual feedback.
  * Zero-initialized nuisance head (`d_nuis = 0` at step 0, initial trust `sigmoid(2.5) ~ 0.924`) preserves `v9.1_hard` step-0 accuracy on warm-start while immediately providing gradients on noisy/drifted stations.
* **Extended Physics & Geology Curriculum (`v10_physics=True` in [`dataset.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/dataset.py))**:
  * Adds rooted `salt_dome` diapir scenes (`7%`, halite + caprock + rim syncline), wider `40–82°` dipping dykes, `48%` graded rock contrasts, and spatially correlated Gaussian noise ($\sigma_c \in [0.8, 2.2]$ cells) + mild quadratic bowl drift strictly on `obs_noisy` (leaving `obs_clean` 100% noise-free).
* **Targeted `v9.2` Losses & Diagnostics ([`losses.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/losses.py), [`evaluate.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/evaluate.py), [`dashboard.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/dashboard.py))**:
  * **Symmetric `unit_id`-Aware IoU, Volume-Normalized Voxel Misfit, 3D Gap Barrier & Contacts**: Blends `0.50` global + `0.50` per-`unit_id` volume/mass/surface-normalized `l_fg`, `l_rel_l1`, `l_grad`, and `l_amp_cons` (floored at `24` weighted voxels to avoid tiny-sliver spikes) so a small body's fractional miss outweighs a large body's smaller fractional miss; uses symmetric Dice (`0.5/0.5`) + crisp Jaccard support (`1.0/1.0`, slope `8.0`, fast contiguous `bmm`), unions 3D multi-unit gaps into `gap_mask`, and uses `unit_id`-based `contact_faces` / `same_faces`.
  * **Sign-Separated & Per-Unit Keel/Centroid Loss (`--lambda-keel`, default `0.12`)**: Gentle asymmetric centroid error (`1.10×` shallow vs `0.95×` deep) per sign (`+ρ`/`−ρ`) and per `unit_id` plus balanced deep-half keel mass (`0.35×` weight) to prevent shallow bias without overshooting large bodies.
  * **Locally Normalized Wide-Dynamic-Range Field Loss (`l_data`)**: Combines global relative RMSE (`0.45`), horizontal gradient RMSE (`0.30`), and `9×9` local-RMS-normalized field error (`0.25`, floored at `0.15·RMS`) with per-sample `2·log1p(0.5·r)` outlier damping so small secondary bodies and quiet-zone ghosts stay visible alongside large anomalies without early tiny-field spikes.
  * **Affine-Detrend-Invariant Denoiser Loss (`--lambda-denoise`, default `0.18`)**: Supervises `dual_64` and `dual_mid` strictly against noise-free `d_clean` after pure on-device FP32 centered affine trend projection, plus a `0.30×` affine-nullspace anchor on `d_nuis` to prevent DC/planar drift from leaking into adjoint feedback.
  * Tracks `signed_centroid_dz`, `pos_centroid_dz`, `neg_centroid_dz`, `keel_mass_ratio`, `gap_leak`, `far_fp_frac`, and `wloss_keel` / `wloss_denoise` in training logs and `dashboard.html`.

### 1.4 `v11` Weather/Physics Transformer & Unified FGN-CRPS Summary

Building on `v9.2`'s proven unified `(32, 64, 64)` decoder, per-unit volume-normalized losses, and `v10_physics` curriculum, **`v11`** (`PotentialFieldTransformer3DV11` in [`model_v11.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/model_v11.py); `1.88 M` `slim`, `3.81 M` `base`, `9.71 M` `heavy`) integrates modern AI weather-forecasting and PDE neural-operator breakthroughs to directly address `v9.2_heavy`'s measured bottlenecks while unifying deterministic and probabilistic inversion in one model class:

* **Swin-V2 / Poseidon (`scOT`) / FuXi Depth Stability**:
  * Adds `GroupNorm` to `enc0..enc2` (eliminating `v9.2_heavy`'s `61.4%` `enc0` gradient monopoly down to `10.39%`).
  * Replaces vanilla Pre-LN dot-product attention with **Scaled Cosine Attention** (fused `F.scaled_dot_product_attention` in PyTorch/MPS, explicit `matmul+softmax` for ONNX/CoreML) + **Sandwich-Norm** (`LayerNorm` on MLP inputs) + **Swin-V2 Res-Post-Norm** + pre-folded **LayerScale + Poseidon/FGN `AdaLN`** across all 3D bottleneck blocks (`CoreMLSwinV2Block3D`, `CoreMLAxialV2Block3D`), prototype cross-attention, and vertical CLA (raising deep-block gradient flow on `depth=8` from `b7/b0 ≈ 0.39` to `0.72`).
* **Front-End Zero-Mean Pre-Denoiser, Affine-Safe Dual Denoisers & Static 2D-DCT Depth Continuation (Local-NO / DRIFT-Net)**:
  * `pre_denoiser` (`CenteredResidualDenoiser2D(center_mean=True)`) strips colored noise *before* `enc0` with structural valid-station DC removal so all multiscale stem gradients see cleaned gravity; `dual_mid` and `dual_64` use `center_mean=False` (soft-anchored by `l_denoise`'s `0.30 × l_plane`) so they can cancel non-zero interior DC shifts produced when `BorderProjectorConv` detrends quadratic bowl drift or off-grid exterior masses.
  * `StaticDCT2DContinuation` exploits $\nabla^2 g_z = 0$ above terrain via 4 pure real Type-II DCT `matmul` ops (zero FFT/complex ops, 100% CoreML ANE native) with D4-symmetric radial matched upward-continuation depth-band filters modulated by survey-physics FiLM (`band_film(se)`), preserving harmonic missing-station infill (zero step-zero Gibbs ringing).
* **Aurora / UPT Physics-Guided 2D→3D Perceiver Cross-Attention Lifter**:
  * `PhysicsPerceiverLifter2DTo3D` augments local column lifting with 3D-voxel-query $\leftarrow$ 2D-surface cross-attention modulated by an analytical 3D vertical-dipole gravity log-kernel $\alpha_h\,(\log(\Delta z) - \frac{3}{2}\log(r^2 + 0.0025))$ (`80 m` softening, incorporating terrain relief, multi-aspect scaling, airborne clearance) and `valid_mask` station gating.
* **ArchesWeather Stage-1 Post-PD1 Vertical CLA + Untied 2-Step Primal-Dual Feedback + Pyramid Multi-Scale Stage-2**:
  * Uses untied 2-step coarse primal-dual heads (`coarse_occ_head/2`, `coarse_rho_head/2`) sharing a single analytical `g_mid.sensitivity_norm(...)` precomputation, with full $Z=16$ column-wise **Vertical Cross-Level Attention** (`VerticalCLABlock3D`) placed right after PD1 backprojection to resolve vertical smearing before PD2 predicts the refined `16×32×32` volume.
  * Widens Stage-2 `dec_vox2` with a fast **2×-pooled separable-4D pyramid** `3×3` XY + `(3,1)` Z context branch (`6×6×6` physical receptive field at 8× fewer voxels) and contiguous 3D FiLM residuals so Stage-2 physics feedback can move 3D geometry at minimal Apple Silicon MPS cost (`1.285×` vs `v9.2_base`, ~`9.1 min/ep`, `10.36 GB` MPS RAM for `base`; `1.306×` vs `v9.2_heavy`, ~`14.6 min/ep`, `16.58 GB` MPS RAM for `heavy`).
* **Unified Two-Phase Deterministic + DeepMind FGN / Fair-CRPS Posterior Mode**:
  * A zero-initialized 32-D latent MLP (`fgn_mlp`) injects `z_noise` into every layer's `AdaLN` conditioning vector:
    * **Phase 1 (`--fgn-k 1`, default):** `z_noise = None` — bit-identical deterministic training on the exact same `v9.2` validation loss ruler (with balanced default `--lambda-keel 0.07` and `--grad-clip 1.5`).
    * **Phase 2 (`--fgn-k 4`, warm-started from Phase 1):** Shared single-pass `encode_2d(x)` + `K`-draw `decode_3d(enc, z_noise)` trained with dual **Fair CRPS** (`0.80` density + `0.20` occupancy, `--lambda-crps 1.0`) while keeping per-member physics & target-free priors (`l_data`, `l_halo`, `l_coherence`, `l_mgs`, `l_denoise`, `l_nll`) at `1.0×`, scaling per-member single-truth shape/class losses to `0.25×` (preventing posterior collapse), and anchoring the ensemble mean (`0.55×` geometry/keel) — producing sharp, halo-free, gravity-consistent 3D posterior realizations in a single forward pass per draw.
* **CoreML MLProgram & Modular Ablations**:
  * Keeps every tensor strictly rank $\le 5$D (`4D` prototype `logsumexp`, no `torch.roll`, static `scale_factor=2.0` resize, FP16-safe continuous terrain masks with zero `GreaterOrEqual`/`Expand` splits). Verified `v11 base` ONNX opset-17 + CoreML MLProgram parity: `2.69e-4` (`2277/2333` CoreML nodes, `21` partitions, `21.3 MB`, 1-input drop-in C++ contract) and `3.16e-4` (`2294/2350` CoreML nodes, `21` partitions, `21.4 MB`, 2-input `--fgn-input` ensemble contract), with `NaN = 0` on MPS FP16 across `clr = [0.007, 4.0, 8.0]`.
  * Supports one-flag ablations: `--no-pre-denoiser`, `--no-dct-stem`, `--no-perceiver-lift`, `--no-stage1-cla`, `--no-stage1-pd2`.

### 1.5 Roadmap: `v11.1` (Warm-Start Physics Upgrade) vs. `v12` (Next-Gen Architecture)

Auditing `v11` across potential-field inverse theory, live `v11_heavy` telemetry, and denoising physics identified two cleanly separated tiers of upgrades. **Tier A (`v11.1`)** preserves every core channel width and the `(1, 6, 64, 64)` C++/ONNX/CoreML contract so training can **continue (warm-start)** directly from a completed `v11_heavy/best_swin3d.pt` checkpoint (~60–80 epochs instead of ~250 from scratch). **Tier B (`v12`)** changes core decoder widths, lifter resolution, or input contracts and requires a fresh from-scratch run.

#### Tier A — `v11.1` (Warm-Start Compatible from `v11_heavy`, Preserves 6-ch ONNX Contract)

1. **Learned Equivalent-Layer (Physics-Range) Front-End Denoiser (`pre_denoiser` replacement — Flagship Physics Upgrade)**:
   * **Motivation**: Unconstrained 2D CNN denoisers (`CenteredResidualDenoiser2D`) can invent smooth low-frequency residuals that erase real deep bodies, while classic fixed Fourier/DCT/Gaussian filters introduce flat-plane topography and border-ringing artifacts and blur compact shallow bodies.
   * **Physics Design (Green's Equivalent-Stratum Theorem, 100% CoreML-Safe)**:
     * Place a terrain-conforming 2D equivalent mass sheet $\sigma_{\text{eq}}(x, y)$ at physical depth $z_{\text{eq}}(x, y) = t(x, y) + \Delta z_{\text{eq}}$ ($\Delta z_{\text{eq}} \approx 1.0\,\Delta z = 50\text{ m}$ below topography, encoded via a continuous FP16-safe linear hat function over the top `nz_eq = 12` layers so steep terrain relief is followed smoothly).
     * Use a lightweight draped Nagy-prism operator $G_{\text{eq}}$ and its exact transpose adjoint $G_{\text{eq}}^T$ (reusing `OddPyramidGravity` mechanics with a `4`-cell lateral padding collar and affine border-trend preservation to eliminate edge roll-off). Because $G_{\text{eq}}$ uses the true draped `z_obs = t - clearance`, airborne altitude filtering ($e^{-k(z_{\text{eq}} + h)}$), multi-aspect scaling, steep relief, and missing-station voids (`valid_mask` masking residuals inside the loop) are handled with exact potential-field physics.
     * Run `2–3` unrolled learned proximal steps:
       $$\tilde{\sigma}^{(k)} = \sigma^{(k)} + \eta_k\,\frac{G_{\text{eq}}^T\!\big(\text{valid\_mask} \odot (g_{\text{obs}} - G_{\text{eq}}\sigma^{(k)})\big)}{\text{sens}_{\text{eq}}}, \qquad \sigma^{(k+1)} = \operatorname{Prox}_{\theta_k}\!\big(\tilde{\sigma}^{(k)},\,\text{clearance},\,\text{terr}\big)$$
       yielding $\hat{g}_{\text{clean}} = G_{\text{eq}}\,\sigma^{(T)}$ and $d_{\text{nuis,in}} = (g_{\text{obs}} - \hat{g}_{\text{clean}}) \cdot \text{valid\_mask}$ (detached before `gn_for_stem`).
     * **Guarantees**: Any real body at or below $z_{\text{eq}}$ has an exact smooth equivalent sheet (zero low-frequency signal loss), whereas non-harmonic station noise, cross-track flight-line stripes, sub-voxel slivers, and isolated 1-voxel surface speckles ($z < z_{\text{eq}}$) amplify exponentially under downward continuation to $z_{\text{eq}}$ and are cleanly suppressed by $\operatorname{Prox}_{\theta_k}$.
   * **Decoupled Denoiser Supervision**: Supervise `pre_denoiser` strictly against the high-frequency / shallow-clutter / line-drift noise component (`noise_mix + bg_vox_noise + subvox_cap + line_drift`), **not** smooth regional bowls or exterior off-grid mass ramps; leave smooth regional / `BorderProjectorConv` leakage exclusively to `dual_mid`/`dual_64` after `G(rho_init)`.
   * **Warm-Start Path**: `d_nuis_in` is a detached 1-channel `(B, 1, 64, 64)` residual, so swapping `pre_denoiser` changes zero downstream shapes (`strict=False` on `pre_denoiser.*` only; optional zero-init blend gate or short denoiser-only warmup before joint fine-tuning).
2. **Damped Li & Oldenburg $L_2$-Sensitivity Backprojection Channel (`vertical_stack` Deep-Body Fix — Ablate Explicitly)**:
   * **Historical Check (`v3`–`v11`)**: True integrated $L_2$ column sensitivity $S_j = \sqrt{\sum_i G_{ij}^2}$ has previously existed only in C++ `FocusingSolver` ([focusing_solver.hpp:251](file:///Users/igorcerovsky/Documents/Mod3D/.inv/include/inv/focusing_solver.hpp#L251), tuned to $\gamma = 0.75$) and never in PyTorch `v1`–`v11`. What *was* added in `v6.1` was a polynomial `w_bp_z` factor (`bp_z_beta`) on top of $L_1$ `d1_64`, which froze dead at `0.0` in `v6.1`/`v7`/`v8` due to `F.relu(0)` on `v6.0` warm-start migration — once `v9` switched to `F.softplus`, `bp_z_beta` consistently grew from `0.85 → 1.05–1.08` in `v9.2_heavy` and `v11_heavy`.
   * **Design & Noise Guard**: Because $S_j$ decays `~71×` (`S_j^2` decays `5,100×`) from `25 m` to `1525 m`, an undamped `1/S_j` boost risks amplifying deep noise. Add a **damped** $L_2$ channel $G^T(r) / (S_j + \epsilon)^\gamma$ ($\gamma \in [0.5, 0.75]$) alongside `bp_norm` in `res_bp_mid` and `res_vox_3d` (`2 → 3` input channels) plus Stage-1 `w_bp_z`, gated by an ablation flag so its impact on `vertical_stack` vs. deep-noise false positives is measured independently of Option C.
   * **Warm-Start Path**: Zero-pad the new 3rd input channel in `res_bp_mid.0.weight` and `res_vox_3d.0.weight` inside `_load_from_state_dict` for bit-identical step-0 output.
3. **Ramp-Invariant Post-Detrend Amplitude Feature `s_eff` in `scale_mlp`**:
   * Compute `s_eff = max|gn_eff * s|` *after* `bp_64` detrending and append `[log(s_eff / SLAB), s_eff / (s_eff + SLAB)]` to `s_vec` (`10 → 12` dims) so strong regional ramps or off-grid exterior masses do not distort amplitude conditioning.
   * **Warm-Start Path**: Zero-pad the 2 new input columns in `scale_mlp.0.weight` for bit-identical step-0 output.
4. **Fine-Band `StaticDCT2DContinuation` Cosine Edge Taper**:
   * Apply a parameter-free `4`-cell smooth cosine edge taper to fine high-$k$ DCT outputs (`df0`) to suppress Type-II DCT even-reflection boundary leakage on edge-truncated / `exterior_mass` anomalies.
   * **Warm-Start Path**: Zero new parameters.
5. **Zero-Init Stage-1 `32×32` Local XY Window Attention (Compact `ground_clean` Boost)**:
   * Compact shallow bodies (`60–180 m`) are sub-token at the `16×16` (`200 m`) transformer bottleneck and currently rely only on convolutional skips (`skip_mid`/`skip_vox`). Inserting a lightweight zero-init-LayerScale `4×4` windowed XY attention block at `16×32×32` (`100 m` stride) adds spatial reasoning for compact targets without altering channel dimensions.
   * **Warm-Start Path**: Zero-init LayerScale starts as an exact identity map at step 0.
6. **Low-Rank Spatial FGN Noise Injection (Phase-2 Multi-Body Posterior Independence)**:
   * Global-only `cond = se + fgn_mlp(z_noise)` modulates every `AdaLN`/`FiLM` uniformly `(B, 1, C)`, which can correlate depth draws across separated bodies in multi-body scenes.
   * Add a zero-init low-rank spatial noise basis mapped from `z_noise` (keeping the exact `(1, 32)` 2nd ONNX input contract) injected at the `(8, 16, 16)` 3D bottleneck before `blocks` during Phase-2 Fair-CRPS fine-tuning.
   * **Warm-Start Path**: Inactive during Phase 1 (`z_noise = None`); zero-init residual on Phase-2 launch.

#### Tier B — `v12` (IoU-Maximizing Architecture, Decoupled in [`.inv/python/v12/`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/v12/README.md))

Implemented as a self-contained package ([`v12/blocks.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/v12/blocks.py), [`v12/model.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/v12/model.py), [`v12/physics.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/v12/physics.py), [`v12/losses.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/v12/losses.py), [`v12/test_v12.py`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/v12/test_v12.py); `2.14 M` `slim`, `4.25 M` `base`, `10.65 M` `heavy`) while preserving the **6-channel `(1, 6, 64, 64)` C++ ONNX drop-in contract** (zero borehole inputs) and **CoreML MLProgram ANE compatibility (`97.6%`, MPS FP16 `NaN=0`)**:

* **5 Architecture Pillars (`v12/blocks.py` & `v12/model.py`)**:
  1. `PolarityAmplitudeProjector`: closed-form FP16-safe (`.mean()`) $2 \times 2$ Cramer's-rule polarity-separated gravity fit directly targeting `v11.1`'s `#1` `+0.037–0.044` under-amplitude IoU leak.
  2. `PotentialFieldDerivativeStem2D`: internal `[1VD, THDR, sin(TDR)]` computed via static 2D-DCT + Butterworth roll-off + 4-cell cosine taper from post-Option-C denoised gravity.
  3. **Stage-2 PD2 + Wider Full-Res Decoder (`ch_vox: 32 / 40 / 48`)**: 2nd full-resolution `(32, 64, 64)` `g_64` primal-dual step (`--no-stage2-pd2`).
  4. `MetricVerticalBiasMLP`: physical metric depth $z \cdot \text{aspect}$ and sensor clearance attention bias in `MetricAxialV2Block3D` and `MetricVerticalCLABlock3D`.
  5. **Normalized Spatial FGN (`fgn_spatial_adagn`)**: `LayerNorm(4)` + zero-init spatial `AdaGN` (`scale + shift`) at the `(8, 16, 16)` bottleneck for multi-body posterior independence.
* **Physical Resolvability Filtering & Option-B Clean/Noisy Pairing (`v12/physics.py`, `v12_physics=True`)**: Couples primitive burial depth to $R_{\text{eq}}$ and prunes unresolvable units ($N_{\text{vox}} < 27$, $R_{\text{eq}}/d_{\text{obs}} < 0.30$, or $g_{\text{est}} < 0.08 \max_u g_{\text{est}}$). In Phase 1, defaults to **Option-B partial clean/noisy pairing** (`--clean-pair-frac 0.25`, matching detrending & D4 aug, auto-off in Phase-2 FGN) plus a soft stacked-nuisance cap (`--max-nuisance-rms 0.22`) so deep-body difference fields are never drowned by stacked `40–60%` RMS noise outliers.
* **Extent-Normalized Per-Unit IoU Loss (`v12/losses.py`, `is_v12=True`)**: Normalizes each unit strictly by its own voxel extent $|T_u|$ (with $1/U_{\text{present}}$ far-background FP attribution and IoU-first `0.36` weight), verified at **`8.88×`** higher loss for a 10-voxel error on a 100-voxel body vs. a 1000-voxel body and exact **`1.00×`** invariance across large vs. small bodies at equal fractional error.
* Supports one-flag ablations: `--no-deriv-stem`, `--no-stage2-pd2`, `--no-amp-proj` (plus inherited `--no-eq-denoiser`, `--no-stage1-xy-attn`, `--no-spatial-fgn`). See [`v12/README.md`](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/v12/README.md) for full details and benchmarks.

#### Recommended Execution Plan (`v11` → `v11.1` → Phase 2)

1. **Finish `v11_heavy` Phase 1** *(completed Ep 200)*: `val_loss = 1.0886`, `IoU = 0.5842`, `|dz| = 43.7 m`, `misfit = 0.0625`.
2. **Offline Prototype & Unit-Test Option C (`EquivalentLayerDenoiser2D`)** *(completed, `test_denoiser_eq.py` 5/5)*: `72 → 24 → 8` 3-level multigrid Nagy-prism pyramid (`0.53%` ground / `1.06%` airborne accuracy, `9.10e-7` adjoint parity, `4.77e-7` ORT CPU parity). End-to-end trained Option C vs. `v11` CNN: **`1VoxRej 97.5% vs. 59.0%`**, **`LowKLeak 0.0193 vs. 0.0409` (`-53%`)**, `B1_RMSE 0.0219 vs. 0.0491`.
3. **Warm-Start `v11.1_heavy` Phase 1 + Controlled `--use-l2-bp` Ablation** *(completed)*:
   * Initial `60 ep` warm-start reached `val_loss = 1.0760`, `IoU = 0.5898`, `|dz| = 41.4 m`, beating `v11_heavy` on all 4 `--v10-physics` buckets.
   * Controlled `+30 ep` `--use-l2-bp` warm-restart reached **`val_loss = 1.0685`**, **`IoU = 0.5931`** (standalone `evaluate.py` `N=128`: **`IoU = 0.5917`**, `GC 0.590 / HL 0.645 / Air 0.606 / MA 0.526`, `misfit = 0.0591`, `keel = 0.648`, `spD3 = 0.738`). However, causal channel zero-out proved `ch2(L2)` contributed `ΔIoU ≤ +0.00002` (`l2_gamma = 0.6475`, `< 2%` RMS) — confirming damped $L_2$ backprojection is redundant given `bp_z_beta` + Perceiver + `VerticalCLA` + `PD2`, and the gain came from the 30 extra joint epochs. Stripping `ch2(L2)` into `checkpoints_v11_1_heavy_p1_clean/best_swin3d.pt` preserves `5.4e-4` parity with zero L2 overhead; exported `models/inv_v11_1_heavy.onnx` (`50.5 MB`, ORT CPU `5.31e-6`, CoreML MLProgram ANE `3593/3658` nodes, RMSE `2.39e-4`, MPS FP16 `NaN=0`).
4. **Launch `v11.1_heavy` Phase 2 (Calibrated FGN Fair-CRPS — Flagship Release `checkpoints_v11_1_heavy_fgn2/best_swin3d.pt`, Ep 61)** *(completed & archived in [models/README.md](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/models/README.md))*:
   * Initial `40 ep` pass at `--lambda-crps 1.0` preserved mean accuracy (`IoU = 0.589`, `misfit = 0.0588`) but stayed under-dispersed (`sprd = 0.0097`, `spD3 = 0.258`).
   * Calibrated `fgn2` (`39 ep`, `--lambda-crps 2.2 --crps-sup-scale 0.35 --member-target-scale 0.15 --fgn-lr-mult 5.0 --ema-decay 0.993` from `p1_clean`) set all-time project records on **both** deterministic `K=1` (`z=0`: **`IoU = 0.5952`**, `GC 0.593 / HL 0.650 / Air 0.616 / MA 0.522`, **`|dz| = 34.6 m`** [Air `-4.0 m`, shallow bias cut `-26.4 → -15.9 m`], **`keel = 0.672`**, **`cov1 = 0.661`**) and `K=8` empirical posterior ensembles (**`IoU = 0.5928`**, **`ens_spread = 0.0316`**, **`fair_crps = 0.0709`**, **`spD3 = 0.623`**, **`aurc = 0.0053`**, `cov1 = 0.294`, **`mHalo = 0.00005`**; `--v10-physics` `K=8`: `fair_crps = 0.0792`, `spD3 = 0.564`, `keel = 0.641`).
   * Both flagship models are exported and verified in `.inv/python/models/`: [inv_v11_1_heavy.onnx](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/models/inv_v11_1_heavy.onnx) (`50.5 MB`, CPU `4.03e-6`, CoreML ANE `3593/3658` nodes, RMSE `3.01e-4`) and [inv_v11_1_heavy_fgn.onnx](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/models/inv_v11_1_heavy_fgn.onnx) (`50.7 MB`, CPU `5.44e-6`, CoreML ANE `3613/3678` nodes, RMSE `3.19e-4`), accompanied by full JSON model cards and updated `.inv/demo/` interactive 3D previews. Reserve **Tier B (`v12`)** for the next from-scratch cycle.

---

## 2. Prerequisites & Environment Setup

The training pipeline requires **Python 3.10+** and **PyTorch 2.1+**. It natively supports **Apple Silicon Metal (MPS)**, **NVIDIA CUDA**, and CPU.

### 2.1 Installation

```bash
# Navigate to the python training directory
cd .inv/python

# Create and activate a clean virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

### 2.2 Verify Device Acceleration

Run the following one-liner to verify your acceleration backend:

```bash
python -c "import torch; print('CUDA Available:', torch.cuda.is_available(), '| MPS (Apple Silicon):', torch.backends.mps.is_available())"
```

---

## 3. Step-by-Step Training Pipeline

### Step 1: Isolated Bodies, Cavities & Terrain Data Generation

Rather than hand-labeling or hunting for paired data, `.inv/python/dataset.py` synthesizes thousands of 3D volumes containing isolated geological bodies and subsurface cavities strictly below random terrain relief:

1. **Physical Target Classes & Lithology Bounds**:
   * **Cavities (24% of bodies)**: Shallow, compact voids or elongated tunnels with **exact physical contrasts** — **air cavities** (`RHO_AIR = -2.67 g/cm³`, 50% of cavities) and **water-filled cavities** (`RHO_WATER = -1.67 g/cm³`, 50% of cavities).
   * **Non-Cavity Geological Lithologies (76% of bodies)**: Rotated compact ellipsoids/blocks and flat or dipping tabular seams/beds/sills across 4 distinct continuous contrast bands:
     * **Light Rock / Coal / Loose Clay & Fill** (`[-1.55, -0.85] g/cm³`, 21% of rocks): coal seams (lignite/bituminous/anthracite), peat, soft porous clay, unconsolidated overburden (55% tabular seam geometry).
     * **Sediments / Compacted Clay / Waste Rock** (`[-0.80, -0.10] g/cm³`, 32% of rocks): sandstone, shale, compacted clay, evaporites/halite, mining waste (45% tabular beds).
     * **Mafic / Ultramafic / Disseminated Ore** (`[+0.15, +0.75] g/cm³`, 32% of rocks): basalt, gabbro, peridotite/dunite/pyroxenite, skarn, weak mineralization (30% dipping sills/dikes).
     * **High-Grade Mineral Ore** (`[+0.80, +1.85] g/cm³`, 15% of rocks): massive sulfide, magnetite/hematite, chromite pods & veins.
2. **Depth Stratification, Hard Contact/Composite Scenes & Multi-Body SNR Guard**:
   * **Mixed Regime (`hard_prob = 0.50`, configurable via `--hard-prob`)**: Half of training scenes follow the standard isolated distribution (`40%` single body, `60%` 2–4 bodies with $\ge 2$-cell separation and lateral margin $\ge 3$ cells), and half sample 5 physically well-posed harder geological archetypes while avoiding full-domain DC Bouguer slab ambiguity and sub-noise companions:
     * `large_composite`: multi-lobe non-convex intrusions, bent seams, and L-shapes (`~1–2.4 km` span, bounded away from lateral edges so anomaly flanks remain inside the observation window, including ridge-hosted crops).
     * `nested_halo`: `ore` cores embedded inside `mafic` halos or `air`/`water` cavities carved inside rock hosts with analytical gravity parity (`0.20–5.0×`).
     * `abutting_contact`: zero-gap adjacent lithology boundaries, fault-thrown offset blocks, and steep dyke feeders intersecting shallower sills.
     * `vertical_stack`: shallow overburden/water lenses directly overlying deeper dense targets (`0.25–4.0×` mGal parity).
     * `tight_cluster`: `3–5` closely spaced (`1`-cell minimum clearance) mixed-lithology targets.
   * Non-cavity rock tops follow explicit **35% shallow / 35% mid / 30% deep** depth stratification below topography.
   * Depth-proportional minimum radii ($r_x, r_y \ge 0.20 \cdot \text{gap} \cdot (n_x/64)$, $r_z \ge 0.14 \cdot \text{gap} \cdot (n_z/32)$) and deep rock contrast floor ($|\Delta\rho| \ge 0.32\text{ g/cm}^3$ when $\text{gap} > 0.22\,n_z$).
   * **Multi-Body Analytical SNR Guard**: Estimates peak surface gravity contribution $\propto |\Delta\rho|\cdot V / z_{\text{eff}}^2$; boosts or skips weaker bodies below $0.10\text{–}0.14\times$ the scene peak so shallow air cavities do not drown weaker targets below noise.
   * **Continuous Geological Shape Deformations & Bounding-Box Dilation**: Non-cavity elongate/tabular bodies deterministically apply continuous strike **wedge tapering** (`taper`), harmonic **folding** (`fold_amp`, `fold_freq`), and **arcuate strike bending** (`bend`) inside `_rasterize_primitive` without perturbing RNG streams. Separation masks are updated via `_dilate_into_blocked` strictly inside each body's padded 3D bounding box.
3. **Random Topography Relief**:
   * Multi-scale Gaussian-filtered random terrain depth $t(x, y)$ with optional regional tilt.
   * Relief up to 25% of total domain depth (15% flat terrain cases for baseline stability).
   * Density strictly zeroed above relief surface (air cells carry zero density contrast).
4. **Realistic Gravimeter Sensor Clearance & Multi-Aspect Grids (`v5` / `v5.1`)**:
   * Covers both ground gravimeter tripod heights (`0.30–1.5 m`) and elevated drone/airborne drape flights (`1.5–80.0 m`), log-uniformly sampled via `_sample_clearance(rng, CLEARANCE_MULTI)`.
   * Multi-aspect ratio grids (`ASPECT_MULTI = (0.55, 0.75, 1.0, 1.20, 1.40)`) train the network on anisotropic vertical voxel aspect ratios ($dz / dx$) with per-aspect forward operator dispatch (`BatchAspectOperator`).
5. **Realistic Structural Augmentations (`v5.1`)**:
   * **Planar Dipping Faults** (`apply_planar_fault`, `--fault-prob 0.40`): Cuts 3D rock bodies along random dipping planes $\mathbf{n} \cdot \mathbf{x} > d$ with $1\text{–}4$ voxel vertical throws, strictly clamped below topography.
   * **Survey Missing-Station Dropout & Harmonic Infill** (`--dropout-prob 0.35`): Simulates flight-line dropouts, inaccessible topography gaps, or irregular station grids; harmonically infills missing observations using Neumann boundary relaxation (`infill_missing_obs`) and encodes station validity in input channel 2 (`valid_mask`).
   * **Decoupled Regional Trend & Regolith Overburden**: In standard geophysical processing, regional trends are decoupled and stripped prior to 3D inversion (residual Bouguer anomaly workflow), while test-time adaptation accounts for remaining shifts. In `v5.1`, synthetic regolith overburden and polynomial regional trend injections were completely removed from training data. This prevents near-surface density smearing and eliminates trend-induced depth metric saturation.
6. **Spatially Correlated 3D Petrophysical Clutter & Surface Noise (Denoising Supervision)**:
   * Real host rocks exhibit spatially correlated internal density variations and surficial station errors.
   * During forward simulation (`simulate_batch`), 3D subsurface heterogeneity (`0.72` white + `0.28` $3\times3\times3$ `avg_pool3d` correlated clutter scaled by $\sigma_{\text{body}} = 0.08 |\rho|$ and host-rock clutter below terrain) is combined with 2D station instrument noise (`0.80` white + `0.20` $3\times3$ `avg_pool2d` correlated noise at $\sigma = 0.5\%\text{–}4\% \cdot \max|g_z|$). Clean and cluttered volumes `[rho, rho_vox]` are evaluated in a single multi-channel `op` call.
   * **Crucial distinction**: The supervision target `rho` remains strictly clean in the background. The network is trained as a true **geological denoiser** that rejects correlated 3D subsurface clutter and correlated surface noise while outputting sharp bodies.
7. **Dihedral $D_4$ Horizontal Symmetry Augmentation**:
   * Gravity physics is strictly equivariant to horizontal rotations and reflections.
   * `augment_d4` applies random $90^\circ, 180^\circ, 270^\circ$ rotations and horizontal reflections on the GPU batch during training, providing $8\times$ effective directional coverage with zero forward modeling overhead.

#### On-The-Fly Generation (Zero Disk Footprint, Recommended)
`BodyTerrainDataset` generates fresh random geometry in DataLoader workers (numpy) while `simulate_batch` runs exact draped-station Nagy prism forward modeling batched on GPU/MPS (~2 ms per sample):
```python
from dataset import BodyTerrainDataset, simulate_batch
from forward import TerrainGravityOperator

# Generates infinite stochastic samples on the fly
dataset = BodyTerrainDataset(n_samples=2000, nx=64, ny=64, nz=32, cell=50.0)
op = TerrainGravityOperator(64, 64, 32, 50.0, 50.0, 50.0, h_min=-85.0).to("mps")
```

---

### Step 2: `v5` / `v5.1` Physics- & Geology-Informed Axial+Swin3D Architecture

The default `v5` / `v5.1` model (`PotentialFieldTransformer3DV5` in `.inv/python/model_swin3d.py`, `2,728,457` params (~2.73M), instantiated alongside legacy `v4`, `v3`, `v2`, and `v1` via `create_model(..., variant="v5")`) integrates learnable Green's decay bias, CoreML-native operators, and dual density + aleatoric uncertainty outputs:

1. **5-Channel Model Input**:
   * `[gz (scaled to 50 m equivalent), terrain_depth / depth_max, valid_mask, log(aspect), clearance / dxy_canon]`.
   * Unpacks to an 18-channel physics stem `_stem_features_v5` and 8-element `scale_mlp` conditioning vector (incorporating mean terrain, relief std, log-aspect, and log-clearance).
2. **Physics-Informed Green's Vertical Decay Attention Bias**:
   * Vertical self-attention in `SwinBlock3D` and `AxialGlobalBlock3D` incorporates a learnable Green's function vertical decay bias:
     $$B_z(|\Delta z|) = \text{gain} \cdot \frac{1}{1 + \text{raw\_decay} \cdot (\Delta z / \Delta z_0)^2} + \text{asym} \cdot \tanh(\Delta z)$$
   * Explicitly embeds Newtonian vertical potential fall-off into the multi-head attention weights.
3. **CoreML / Apple Silicon Optimization**:
   * Avoids `ConvTranspose3d` and 5D `LayerNorm` (which cause ONNX Runtime CoreML Execution Provider fallbacks to CPU).
   * Uses trilinear `nn.Upsample` followed by `nn.Conv3d`, `nn.GroupNorm`, and flattened 3D normalization.
   * Includes `nn.Dropout3d` in MLP blocks with an `enable_mc_dropout()` toggle for Monte Carlo epistemic uncertainty sampling at test time.
4. **Dual Output Heads (Density Contrast + Mid-Stage Aleatoric Log-Variance)**:
   * **Density Contrast** $\Delta\hat{\rho}$: `(B, 1, D, H, W)` in physical $\text{g/cm}^3$, clamped strictly within `[RHO_AIR, RHO_ORE_MAX]` and masked above relief.
   * **Aleatoric Log-Variance** $s = \log(\sigma^2)$: `(B, 1, D, H, W)` clamped to `[-8.0, 4.0]`, projected from mid-stage features (`ch_mid=40`) via `logvar_proj` + `logvar_head`, upsampled smoothly via trilinear interpolation, and masked above relief. This eliminates the heavy full-resolution `mid_swin` and `logvar_refine` blocks of early v5 prototypes, reducing compute while stabilizing uncertainty gradients.
5. **Bidirectional Lithology Prototypes + Calibrated Stage-1 Coarse Residual Feedback**:
   * 7 semantic classes (**0: bg**, **1: air `-2.67`**, **2: water `-1.67`**, **3: light/coal `[-1.55, -0.85]`**, **4: sediment/waste `[-0.80, -0.10]`**, **5: mafic `[+0.15, +0.75]`**, **6: ore `[+0.80, +1.85]`**) × `n_sub=3` sub-prototypes with bidirectional cross-attention (`voxels ↔ prototypes`).
   * At Stage-1 (`32×32×16`), `coarse_rho_head` predicts intermediate terrain-masked contrast `coarse_pred` initialized with zero-centered bias (`+0.3669` logit corresponding to background $\Delta\rho=0$). A frozen non-negative $5\times5$ inverse-cube kernel (`coarse_fwd_conv`, calibrated with $1.35\times$ scaling factor) computes coarse forward field $\hat{g}_{\text{mid}}$, and `res_feedback_2d` + `res_depth_gate` (weighted by learnable `res_gate.tanh()`) inject $[g_{\text{mid}}, \hat{g}_{\text{mid}}, g_{\text{mid}} - \hat{g}_{\text{mid}}]$ back into the 3D decoder.
6. **Terrain-Conditioned Zero-Copy Subpixel Decoder (`SepSubpixelUp3D` + `DepthConditionedSkip`)**:
   * Dual-stage upsampling (`16 → 32 → 64`, `ch_mid=40, ch_vox=24`) pairs a smooth trilinear base with learned XY `pixel_shuffle(2)` + Z `2×` detail, applying `1×1` convolutions on zero-copy `(B, C, D*H, W)` views and gating 2D skips by exact terrain-relative depth `(z - terr)` (`DepthConditionedSkip`).
7. **Depth-Conditioned Log-Odds Prior + Sharpened Foreground Occupancy / Conditional Lithology Mixture**:
   * `cls_depth_prior` adds depth-aware log-odds to prototype logits; a sharpened foreground occupancy gate `occ = sigmoid(occ_sharpness * (fg_lse - logits_bg) + occ_bias)` and conditional active class softmax `active_probs = softmax(logits[1:] * cls_sharpness)` blend as `w_active = 0.45 * probs[1:] + 0.55 * (occ * active_probs)`, preventing background softmax dilution while remaining strictly within `[RHO_AIR, RHO_ORE_MAX]` and masked above terrain. A training-only `edt_head` (`aux["edt"]`) is omitted on ONNX export.
8. **High-Throughput Draped-Station Forward Physics (`forward.py`)**:
   * `TerrainGravityOperator` supports multi-channel density inputs `(B, C, nz, nx, ny)` (evaluating `[rho, rho_vox]` in a single call), fuses real and imaginary frequency contractions into a single `torch.bmm`, and supports `level_stride` for fast loss evaluation.

---

### Step 3: Compound Inversion Loss, Lithology Supervision & Boundary Sharpening

The loss formulation in `.inv/python/losses.py` (`CompoundInversionLoss`) addresses the core physical challenges of potential field inversion:

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{sup}} + \lambda_{\text{cls}} \mathcal{L}_{\text{cls}} + \mathcal{L}_{\text{edt}} + \lambda_{\text{coarse}} \mathcal{L}_{\text{coarse}} + \lambda_{\text{nll}} \mathcal{L}_{\text{nll}} + \lambda_{\text{data}} \mathcal{L}_{\text{data}}$$

Every structural term is **scale-normalized per sample** by $a = \max |m_{\text{true}}|$, ensuring that a weak mineral/waste rock body and a $-2.67\text{ g/cm}^3$ air cavity contribute proportionally without collapsing to zero:

$$\mathcal{L}_{\text{sup}} = 0.23\left(\mathcal{L}_{\text{fg}} + \mathcal{L}_{\text{dist-L1}} + \mathcal{L}_{\text{Tanimoto}} + \mathcal{L}_{\text{grad}}\right) + 0.12\,\mathcal{L}_{\text{band}} + \mathcal{L}_{\text{halo}} + \lambda_{\text{ms}}\,\mathcal{L}_{\text{MGS}} + \lambda_{\text{amp}}\,\mathcal{L}_{\text{amp\_cons}}$$

#### 1. Depth-Weighted & Local-Contrast Foreground Error ($\mathcal{L}_{\text{fg}}$)
$$\mathcal{L}_{\text{fg}} = \frac{\sum_{j \in \text{body}} w_z(z_j) \left(e_{\text{loc}, j} + 0.35\,e_{\text{loc}, j}^2 + 0.20\,\text{Overshoot}_j\right)}{\sum_{j \in \text{body}} w_z(z_j)}$$
where:
* **Local Contrast Normalization**: $e_{\text{loc}, j} = \frac{|p_{n,j} - t_{n,j}|}{\max(|t_{n,j}|, 0.05)}$ normalizes error by the body's actual local contrast. In scenes containing both a $-2.67\text{ g/cm}^3$ cavity and a $+0.2\text{ g/cm}^3$ deep rock body, this prevents the cavity from dominating the supervised gradient.
* **Mild Core Overshoot Guard**: $\text{Overshoot}_j = \frac{\text{ReLU}(|p_{n,j}| - |t_{n,j}|)}{\max(|t_{n,j}|, 0.05)}$ guards against spiky cones without systematically pulling interior amplitudes down.
* **Depth Ramp**: $w_z(z) = 1.0 + \text{depth\_boost} \cdot z / z_{\max} \in [1.0, 1.5]$ (default `depth_boost = 0.5`) counteracts the natural $1/z^2$ decay of gravity sensitivity, specifically sharpening deep targets and bottom contacts.

#### 2. Multi-Scale 3D Distance & Inter-Body Gap Saddle Penalty ($\mathcal{L}_{\text{dist-L1}}$)
Using fused multi-channel separable 3D max-pooling dilations (3 chained calls computing $r = 1, 3, 7$ for foreground, sign zones, and contrast bands simultaneously) plus directional same-axis gap detection (`_gap_saddle_mask`, background voxels bracketed on opposite sides within `1–3` cells):
$$w_{\text{dist}} = 1.0 + 1.5\,(1 - m_{\text{fg}}) + 1.5\,(1 - d_1) + 2.0\,(1 - d_3) + 4.0\,(1 - d_7) + 6.0\,m_{\text{gap}}$$
* **Inside true body ($m_{\text{fg}} = 1$)**: $1.0\times$; **Immediate outer shell ($r = 1$)**: $2.5\times$; **Near ($r \in [2, 3]$)**: $4.0\times$; **Far ($r > 7$)**: $10.0\times$; **Inter-body gap saddle ($m_{\text{gap}} = 1$)**: $+6.0\times$ bonus penalty to prevent tightly clustered or stacked bodies from bridging.

#### 3. Opposite-Sign Compensating Halo Penalty ($\mathcal{L}_{\text{halo}}$)
Sign-aware proximity zones identify regions around positive and negative bodies; opposite-sign compensating halos receive a dedicated proximity-weighted penalty with multiplier $\beta_{\text{halo}} = 3.0$.

#### 4. Fixed-Denominator 3D Face-Jump Gradient & Interior Flatness ($\mathcal{L}_{\text{grad}}$)
To avoid denominator blow-up when predictions are flat inside bodies while enforcing razor-sharp step boundaries:
$$\mathcal{L}_{\text{grad}} = 0.40\,\frac{\sum_f |\Delta_f p - \Delta_f t| w_z}{\sum_f |\Delta_f t| w_z + 10^{-4}} + 0.35\,\frac{\sum_{f \in \text{contact}} |\Delta_f p - \Delta_f t| w_z}{\sum_{f \in \text{contact}} w_z} + 0.25\,\frac{\sum_{f \in \text{interior}} |\Delta_f p| w_z}{\sum_{f \in \text{interior}} w_z}$$
Using only the fixed true gradient norm in the denominator preserves steepness right on contact faces while driving interior body gradients to zero.

#### 5. Multi-Band Mass Conservation ($\mathcal{L}_{\text{band}}$) & Zhdanov MGS ($\mathcal{L}_{\text{MGS}}$)
* **$\mathcal{L}_{\text{band}}$**: Enforces regional mass balance separately across strong negative cavities ($t_n \le -0.5$), weak negative waste rock ($-0.5 < t_n < 0$), strong ore ($t_n \ge 0.5$), and weak ore ($0 < t_n < 0.5$) so weaker targets do not disappear beside cavities.
* **$\mathcal{L}_{\text{MGS}}$**: Evaluates `ZhdanovFocusingLoss.minimum_gradient_support` on predicted vs. true normalized models (weighted by `--lambda-ms`, default `0.05`).

#### 6. Class-Balanced Lithology Loss ($\mathcal{L}_{\text{cls}}$) & Surface-Distance ($\mathcal{L}_{\text{edt}}$)
When training `v2`/`v3`/`v4` (`aux["logits"]`, weighted by `--lambda-cls`, default `0.25`), `_lithology_loss` supervises the 7 classes `{bg, air, water, light, sediment, mafic, ore}` with:
* Class-balanced foreground CE (`50%` voxel-averaged + `50%` per-present-class mean so rare `air`/`water` cavities match `sediment`/`mafic` gradient strength), `gap_mask`-weighted boundary CE (`0.35`), and far background CE (`0.15`).
* Soft Dice over present foreground classes **plus boundary-shell background (`class 0` inside $d_3$)** and absent-class leakage suppression.
* **Surface-Distance Head ($\mathcal{L}_{\text{edt}}$, `v3`/`v4`)**: Supervises `aux["edt"]` against iterative 3D morphological interior depth (`_interior_edt_proxy`) with gap-saddle weighting (`+3×`) so body cores peak separately from narrow gaps.

#### 7. Signed L1-IoU / Tanimoto Loss & V6.1 Smooth Support IoU ($\mathcal{L}_{\text{Tanimoto}}, \mathcal{L}_{\text{unit-IoU}}$)
$$\mathcal{L}_{\text{Tanimoto}} = 1.0 - \frac{2 \sum \min\left(\text{ReLU}(p_n \cdot \text{sgn}(t_n)), |t_n|\right)}{\|p_n\|_1 + \|t_n\|_1 + \epsilon}$$
Guarantees the **unique global optimum is strictly $p_n = t_n$** regardless of partial spatial coverage.

In `v6.1` (`_unit_and_instance_iou_loss_v6`), per-instance Tversky ($\alpha = 0.35$, $\beta = 0.65$) and per-unit `unit_id` IoU use a **smooth anchored support transition** centered at $u = 0.5$ ($50\%$ of local reference contrast) instead of a steep step cutoff:
$$w(u) = \text{clamp}\!\left(0.85\,\frac{\sigma(6(u - 0.5)) - \sigma(-3)}{\sigma(3) - \sigma(-3)} + 0.15\,u,\; 0,\; 1\right)$$
* **Zero at exact background ($u = 0$), $0.5$ at $u = 0.5$, $1.0$ at $u \ge 1$**, with a strictly positive slope across $(0, 1)$ so sub-threshold predictions are penalized smoothly without a $0.49 \to 0.51$ cliff.
* **Far-background false-positive coverage**: Empty subsurface cells outside the 3-voxel body dilation $d_3$ remain active with weight $w_{\text{bg,far}} = d_3 + 0.20\,(1 - d_3)$ (using scene mean foreground contrast `bg_ref` as reference), preventing unpenalized background leakage outside $d_3$.

#### 8. Shifted Beta-Laplace Aleatoric NLL ($\mathcal{L}_{\text{nll}}$, `v5`)
When `aux["log_var"]` is present (weighted by `--lambda-nll`, default `0.06`):
$$\mathcal{L}_{\text{nll}} = \sigma^\beta \left(|\hat{\rho} - \rho| \exp(-0.5 s) + 0.5 s + 4.0\right)$$
where $s = \log(\sigma^2) \in [-8.0, 4.0]$ and $\sigma^\beta = \exp(0.5 \beta s)$ (detached, with $\beta = 0.5$).
Zone balancing divides NLL into:
* **Foreground body error** (`50%`)
* **Immediate boundary shell** (`35%` inside dilation $d_3$)
* **Far background** (`15%`)

This prevents empty zero-density regions from dominating uncertainty training while driving $\sigma$ down in solid formations and up on difficult or ambiguous contacts.

#### 9. Stage-1 Coarse Supervision & Amplitude Consistency ($\mathcal{L}_{\text{coarse}}, \mathcal{L}_{\text{amp\_cons}}$)
* **$\mathcal{L}_{\text{coarse}}$** (`lambda_coarse = 0.20`): Supervised coarse loss and signed IoU loss on Stage-1 intermediate prediction `coarse_pred` against $2\times$ average-pooled true density, anchoring the coarse multi-scale hierarchy before refinement. In `v5.1`, smooth L1 loss with $\beta=0.01$ and explicit FP32 casting is used to eliminate gradient saturation and numerical stutter around zero background contrast.
* **$\mathcal{L}_{\text{amp\_cons}}$** (`lambda_amp = 0.08`): Scale-invariant foreground and body-core mean amplitude ratio consistency, ensuring recovered body mass matches analytical expectations regardless of domain volume.

#### 10. Charbonnier RMSE & Horizontal-Gradient Data Misfit ($\mathcal{L}_{\text{data}}$)
$$\mathcal{L}_{\text{data}} = 0.65\,\mathcal{L}_{\text{amp}} + 0.35\,\mathcal{L}_{\nabla d}$$
where $\mathcal{L}_{\text{amp}}$ and $\mathcal{L}_{\nabla d}$ use zero-at-exact Charbonnier relative RMSE ($\sqrt{\|r\|_2^2 / \|d\|_2^2 + 10^{-6}} - 10^{-3}$) over surface $g_z$ and its horizontal $(x, y)$ differences evaluated by linearity on the model residual via `forward_op(m_pred - m_true, z_obs, level_stride=2)`, halving loss FFT slices while keeping exact zero misfit at $m_{\text{pred}} = m_{\text{true}}$.

#### 11. Domain Input Scaling & Linear Amplitude Projection at Inference
* Both `infer_prior.py` (`amplitude_scale`) and C++ `inv::NeuralPriorInference::predict` (`neural_prior.hpp`) rescale input surface `gz` by $50\text{ m} / L_{\text{eff}}$ before ONNX/PyTorch inference so real domains of arbitrary cell size map into calibrated $50\text{ m}$ training gravity units and true $\text{g/cm}^3$ contrast bounds.
* For legacy **v1** models, `infer_prior.py` (`project=None`, auto-enabled for v1) applies 1-step `project_amplitude` scaling; for calibrated **v2/v3/v4/v5/v5.1** models, raw bounded predictions are preserved unless `--project` / `project=True` is explicitly requested.

---

### Step 4: Executing the Training Run & Live Monitoring

Run the training loop using `train.py`:

```bash
# Basic run with automatic device selection (MPS on Mac, CUDA on Linux)
python train.py --epochs 20 --steps 200 --batch-size 8

# Live macOS GUI window with 6 visual panels updated every epoch
python train.py --epochs 20 --steps 200 --batch-size 8 --gui

# Smoke test (~1 minute)
python train.py --epochs 2 --steps 20 --n-val 8

# Extended multi-hour training run (v9.1 with lithology coherence, pure FP32)
python train.py --variant v9.1 --epochs 120 --steps 250 --batch-size 8 --lr 5e-4 --n-val 64 --gui --save-dir ./checkpoints_v9_1

# v11 Phase 1 (base quick benchmark vs v9.2_base, ~60 epochs)
caffeinate -i .venv/bin/python -u train.py \
  --variant v11 --model-size base \
  --epochs 60 --steps 200 --batch-size 8 --lr 4.5e-4 \
  --warmup-epochs 8 --curriculum-epochs 20 --dropout 0.05 \
  --lambda-keel 0.07 --grad-clip 1.5 --hard-prob 0.60 \
  --vol3d-stride 10 --save-dir ./checkpoints_v11_base

# v11 heavy Phase 1 (full deterministic training, z_noise=0, pure FP32 on MPS)
# Note: on 32 GB Apple Silicon, batch-size 4 x grad-accum 2 x steps 400 keeps identical
#       effective batch=8 (200 opt steps = 1600 scenes/ep) at ~10 GB MPS RAM (zero SSD swap).
caffeinate -i .venv/bin/python -u train.py \
  --variant v11 --model-size heavy \
  --epochs 250 --steps 400 --batch-size 4 --grad-accum 2 --lr 3.5e-4 \
  --warmup-epochs 10 --curriculum-epochs 25 --dropout 0.05 \
  --lambda-keel 0.07 --grad-clip 1.5 --hard-prob 0.60 \
  --vol3d-stride 10 --save-dir ./checkpoints_v11_heavy

# v12 heavy Phase 1 (from scratch: decoupled v12/ package, physical resolvability + extent-normalized IoU)
# M4 32 GB MPS benchmark: B=2 x grad-accum 4 -> eff B=8 (~1.33 s/step, 6.27 GB driver RAM; base B=4 -> 8.58 GB).
# Ablations: --no-deriv-stem, --no-stage2-pd2, --no-amp-proj (see .inv/python/v12/README.md).
caffeinate -i .venv/bin/python -u train.py \
  --variant v12 --model-size heavy \
  --epochs 200 --steps 400 --batch-size 2 --grad-accum 4 --lr 2.5e-4 \
  --warmup-epochs 10 --curriculum-epochs 20 --dropout 0.05 \
  --lambda-keel 0.10 --grad-clip 1.5 --hard-prob 0.60 \
  --vol3d-stride 10 --save-dir ./checkpoints_v12_heavy

# v11.1 heavy Phase 1 (warm-start from finished v11_heavy best: Option C EqLayer + Tier A upgrades)
# First 4 epochs freeze the backbone to warm up EquivalentLayerDenoiser2D cleanly before full fine-tuning.
# Append --use-l2-bp for the controlled damped Li & Oldenburg L2 backprojection ablation.
caffeinate -i .venv/bin/python -u train.py \
  --variant v11.1 --model-size heavy \
  --resume ./checkpoints_v11_heavy/best_swin3d.pt --warm-restart --reset-best \
  --freeze-backbone-epochs 4 \
  --epochs 70 --steps 400 --batch-size 4 --grad-accum 2 --lr 1.5e-4 \
  --warmup-epochs 6 --curriculum-epochs 0 --dropout 0.05 \
  --lambda-keel 0.07 --grad-clip 1.5 --hard-prob 0.60 \
  --vol3d-stride 10 --save-dir ./checkpoints_v11_1_heavy

# v11.1 heavy Phase 2 (Calibrated FGN Fair-CRPS + spatial FGN basis, warm-started from Phase-1 clean best)
# Note: on 32 GB Apple Silicon, batch-size 1 x fgn-k 4 = 4 3D draws/micro-batch (~10.4 GB peak MPS RAM,
#       zero swap vs ~20.4 GB at B=2), grad-accum 8 -> 8 scenes x 4 draws = 32 realizations/optimizer step.
#       --fgn-lr-mult 5.0 wakes up zero-init fgn_mlp / fgn_spatial_proj at 3e-4 while anchoring the 3D
#       backbone at 6e-5; --ema-decay 0.993 cuts EMA lag from 6.7 ep -> 2.8 ep at 50 opt steps/epoch.
caffeinate -i .venv/bin/python -u train.py \
  --variant v11.1 --model-size heavy \
  --resume ./checkpoints_v11_1_heavy_p1_clean/best_swin3d.pt --warm-restart --reset-best \
  --fgn-k 4 --fgn-val-k 4 --lambda-crps 2.2 --crps-sup-scale 0.35 --member-target-scale 0.15 \
  --fgn-lr-mult 5.0 --ema-decay 0.993 --epochs 35 --steps 400 --batch-size 1 --grad-accum 8 \
  --lr 6.0e-5 --warmup-epochs 2 --curriculum-epochs 0 --dropout 0.04 \
  --lambda-keel 0.07 --grad-clip 1.5 --hard-prob 0.60 \
  --vol3d-stride 10 --save-dir ./checkpoints_v11_1_heavy_fgn2

# v11 heavy Phase 2 (FGN Fair-CRPS probabilistic ensemble fine-tune from Phase-1 best)
# Note: batch-size 2 x fgn-k 4 = 8 3D draws/micro-batch (same MPS RAM as Phase-1 B=8),
#       grad-accum 4 -> effective 8 scenes x 4 draws = 32 realizations/optimizer step.
caffeinate -i .venv/bin/python -u train.py \
  --variant v11 --model-size heavy \
  --resume ./checkpoints_v11_heavy/best_swin3d.pt --warm-restart --reset-best \
  --fgn-k 4 --fgn-val-k 4 --lambda-crps 1.0 --crps-sup-scale 0.50 \
  --epochs 50 --steps 200 --batch-size 2 --grad-accum 4 --lr 1.0e-4 \
  --warmup-epochs 4 --curriculum-epochs 0 --dropout 0.04 \
  --lambda-keel 0.07 --grad-clip 1.5 --hard-prob 0.60 \
  --vol3d-stride 10 --save-dir ./checkpoints_v11_heavy_fgn

# Warm-start v9.1 from a finished v9 checkpoint on clean V3 ground data
python train.py --variant v9.1 --v3-data --resume checkpoints_v9_v3data/best_swin3d.pt --warm-restart --reset-best --epochs 40 --lr 1.5e-4 --n-val 128 --gui --save-dir ./checkpoints_v9_1_v3data

# Resuming / Fine-tuning with automatic Cosine Annealing decay
python train.py --resume checkpoints_v9_1/best_swin3d.pt --epochs 40 --lr 1.5e-4 --n-val 128 --gui --save-dir ./checkpoints_v9_1
```

#### Training Arguments

| Argument | Default | Description |
| :--- | :--- | :--- |
| `--epochs` | `20` | Number of training epochs. |
| `--steps` | `200` | Micro-batches per epoch (batches generated on the fly; optimizer steps = `ceil(steps / grad_accum)`). |
| `--batch-size` | `8` | Mini-batch size (`8` fits comfortably in Apple Silicon unified memory; use `2` with `--fgn-k 4 --grad-accum 4` for `v11` Phase 2). |
| `--grad-accum` | `1` | Gradient accumulation micro-steps per optimizer update. |
| `--lr` | `5e-4` | Learning rate (`OneCycleLR` from scratch for `v1`–`v5`; linear warmup + cosine decay for `v6`–`v11`). |
| `--lambda-data` | `0.50` (`v6`–`v11`) / `0.25` (`v1`–`v5`) | Weight on draped Charbonnier RMSE + gradient data misfit $\mathcal{L}_{\text{data}}$ (locally normalized wide-dynamic-range in `v9.2`/`v11`). |
| `--lambda-ms` | `0.05` | Weight on Zhdanov Minimum Gradient Support structural match. |
| `--lambda-cls` | `0.25` | Weight on 7-class lithology prototype cross-entropy + soft Dice ($\mathcal{L}_{\text{cls}}$). |
| `--lambda-coherence` | `0.12` (`v9.1`–`v11`) / `0.0` (others) | Weight on composite-safe body-lithology coherence loss ($\mathcal{L}_{\text{coherence}}$). |
| `--lambda-keel` | `0.07` (`v11`) / `0.12` (`v9.2`) / `0.0` (others) | Weight on sign-separated & per-unit gentle-asymmetric centroid + deep-keel loss. |
| `--lambda-denoise` | `0.18` (`v9.2`, `v11`) / `0.0` (others) | Weight on affine-detrend-invariant 2D denoiser supervision (+ affine-nullspace anchor). |
| `--fgn-k` | `1` | `v11` FGN ensemble draws per scene (`1` = Phase-1 deterministic `z=0`; `>= 2`, e.g. `4`, activates Phase-2 Fair-CRPS fine-tuning). |
| `--fgn-val-k` | `same as --fgn-k` | `v11` validation ensemble draws when `--fgn-k >= 2` (fixed seeded noise for reproducible `best_swin3d.pt` selection). |
| `--lambda-crps` | `1.0` (`--fgn-k >= 2`) / `0.0` | `v11` Phase-2 Fair CRPS loss weight (logged as `loss_crps` / `wloss_crps` in dashboard). |
| `--crps-sup-scale` | `0.50` | Scale on pointwise `l_fg + l_rel_l1` during Phase-2 CRPS fine-tuning so Fair CRPS drives calibrated spread while per-member physics/priors stay at `1.0×`. |
| `--member-target-scale` | `0.25` | Scale on per-member target-pinned shape/class/keel losses during Phase-2 CRPS fine-tuning (paired with `0.55×` ensemble-mean geometry anchor; lower e.g. `0.15` frees draws to explore depth/thickness non-uniqueness). |
| `--fgn-lr-mult` | `1.0` | AdamW LR multiplier applied exclusively to `fgn_*` noise-injection parameters (`fgn_mlp`, `fgn_xy`, `fgn_z`, `fgn_spatial_proj`) relative to backbone `--lr` during Phase-2 (e.g. `5.0` wakes up zero-init spatial FGN while anchoring the converged 3D backbone). |
| `--grad-clip` | `1.5` (`v11`) / `2.5` (`v9.2`) / `1.0` (others) | Global L2 gradient clip norm. |
| `--depth-boost`| `0.5` | Linear vertical sensitivity ramp $w_z(z) = 1.0 + \text{depth\_boost} \cdot z/z_{\max}$. |
| `--ema-decay` | `0.997` (`v6`–`v11`) / `0.995` (`v1`–`v5`) | Exponential moving average (`ModelEMA`) decay for validation and `best_swin3d.pt` weights (`0` disables). |
| `--n-val` | `64` | Fixed seeded validation samples (`128` across 4 stratified buckets for `v6`–`v11` when left at default). |
| `--hard-prob` | `0.50` | Fraction of training batches using harder composite, nested, abutting, stacked, and tight-cluster scenes `[0.0-1.0]`. |
| `--num-workers` | `4` (`v6`–`v11`) / `0` (`v1`–`v5`) | PyTorch DataLoader workers. |
| `--gui` | `False` | Opens a live native GUI window with 6 real-time training graphs. |
| `--save-dir` | `./checkpoints` | Checkpoint directory (`best_swin3d.pt`, `last_swin3d.pt`). |
| `--variant` | `v5` | Architecture variant (`v11`, `v9.2`, `v9.1`, `v9`, `v8`, `v7`, `v6`, `v5`, `v4`, `v3`, `v2`, `v1`). |
| `--model-size` | `base` | Capacity tier (`slim`, `base`, `heavy`) for `v5`–`v11`. |
| `--no-pre-denoiser` / `--no-dct-stem` / `--no-perceiver-lift` / `--no-stage1-cla` / `--no-stage1-pd2` | `False` | Modular `v11` ablation toggles to isolate individual weather/physics components. |
| `--v3-data` | `False` | Train and validate `v6`–`v11` on the clean V3 ground dataset (`v6_mode=False`). |
| `--v3-loss` | `False` | Use V3 symmetric Jaccard/supervision/NLL/data loss instead of V6 Tversky losses. |
| `--dropout` | `0.05` | Dropout3d/MLP rate for `v5`–`v11` (explicitly passing `--dropout` overrides checkpoint dropout on same-variant `--resume`). |
| `--fault-prob` | `0.40` | Probability of planar dipping fault cuts on 3D rock bodies. |
| `--dropout-prob` | `0.35` | Probability of survey missing-station dropout with harmonic infill. |
| `--no-amp` | `False` | Deprecated no-op; all training is executed in pure float32 (FP32). |
| `--resume` | `""` | Checkpoint path to resume or warm-start from (cross-variant migration supported into `v7`–`v11`). |
| `--warm-restart` | `False` | Start a fresh cosine warmup+decay LR schedule over `--epochs` when resuming. |
| `--reset-best` | `False` | Re-baseline best validation loss on `--resume`. |
| `--total-epochs` | `0` | Optional cumulative end epoch for continuous cosine decay across resumes. |

#### Precision & Hardware Acceleration (Pure FP32)
* **Pure `float32` Execution**: All training forward/backward loops execute strictly in single precision (`torch.float32`) across Apple Silicon (MPS), NVIDIA GPUs (CUDA), and CPU.
* **Why MPS `bfloat16` was removed**: On Apple Silicon Metal Performance Shaders (MPS), `bfloat16` autocast suffered from numerical subnormal zero-snapping during fine forward residual evaluation, leading to optimization stalls (`IoU ~0.47`, `centroid_dz ~50m`) and up to ~490s/epoch runtimes. In pure FP32, `v5.1` achieves stable non-saturating convergence and runs ~26–32% faster (~330–370s/epoch) on M-series unified memory.
* `--no-amp` is retained purely for backwards CLI compatibility as a deprecated no-op.

#### Live Monitoring & Decoupled Dashboard (`dashboard.py`) & Static Demo (`export_demo.py`)
`train.py` stays strictly focused on the training loop and delegates all visualization, GUI windows, HTML/WebGL2 dashboard generation, and compact sidecars (`vol3d_meta.js`, `vol3d_best.js`) to `dashboard.py`. Even when running headless or via SSH, `TrainingMonitor` continuously updates:
1. **Interactive GUI Window** (`--gui`): Native window with live loss curves, metrics, and geological sections.
2. **HTML5 Direct Canvas + WebGL2 3D Web Dashboard** (`checkpoints/dashboard.html`): Renders raw numerical voxel arrays onto HTML5 `<canvas>` and WebGL2 3D volume raycasting (shared `cam3d = { yaw: -0.62, pitch: -0.22, dist: 4.0 }` below-horizon camera with full exit caps on flat surfaces and terrain isolines visible from both above and below), supporting real-time epoch history and replay.
3. **Standalone Static Demo Export** (`python export_demo.py`): Generates `.inv/demo/` (`index.html`, `preview_2d.js`, `vol3d_meta.js`, `vol3d_best.js`) containing only the best-epoch 2D/3D visualizations in a `2×2` grid starting at scene `#5`, omitting training curves, metrics, and checkpoints.
4. **High-Resolution Snapshot** (`checkpoints/training_monitor.png`): 6-panel summary chart updated every epoch:
   * **Panel 1 (Losses)**: Train Loss, Val Loss, Relative Data Misfit, Opposite-Sign Halo loss.
   * **Panel 2 (3D Recovery)**: Smooth 3D Volumetric IoU (anchored support transition centered at $50\%$ ref), Amplitude Ratio ($\sum p / \sum t$), 1 - Body Rel L1.
   * **Panel 3 (Depth Accuracy)**: 3D Depth Centroid Error [m] with 1-cell reference line.
   * **Panel 4 (Draped Gravity Map)**: Surface $g_z$ anomaly [mGal] with profile slice marker.
   * **Panel 5 (Ground Truth X-Z Section)**: Vertical density cross-section below relief with shaded air cells.
   * **Panel 6 (Swin-3D Prediction X-Z Section)**: Predicted vertical density cross-section below relief.

<p align="center">
  <img src="img/training_monitor.png" alt="v3 Training Monitor Snapshot" width="100%">
  <br>
  <em><code>v3</code> training curves (loss, data misfit, opposite-sign halo, 3D IoU, amplitude recovery, depth centroid error) and Val #0 gravity &amp; X-Z density section.</em>
</p>

<p align="center">
  <img src="img/training_examples.png" alt="v3 Dashboard Validation and Category Showcase Examples" width="100%">
  <br>
  <em>Best <code>v3</code> checkpoint X-Z density predictions vs. ground truth across all 16 dashboard validation &amp; category showcase scenes (4 Std, 4 Hard, and 8 curated lithology/cluster archetypes).</em>
</p>

#### Validation Metrics Reference

| Metric | Meaning | Ideal Value | Zero Model |
| :--- | :--- | :--- | :--- |
| `l1_rel` | Mean whole-volume L1 error / $\max|m_{\text{true}}|$ | `0.000` | $\approx$ Body volume fraction ($\approx 0.003$) |
| `body_l1_rel` | Mean relative L1 error inside true bodies normalized per voxel by $|t_n|$ | `0.000` | `1.000` |
| `data_rel_misfit` | Gravity misfit $\|G m_{\text{pred}} - d\| / \|d\|$ | `0.000` | `1.000` |
| `iou` | Smooth 3D Volumetric Jaccard IoU with anchored support transition centered at $0.5 \times \text{ref}$ (penalizes sub-threshold empty-cell false positives) | `1.000` | `0.000` |
| `centroid_dz` | Mass-weighted per-body vertical-cylinder depth centroid error $|z_{\text{pred}} - z_{\text{true}}|$ | `0 m` | `NaN` (no body) |
| `amp_ratio` | Mass recovery ratio $\sum_{\text{body}} p \cdot \text{sgn}(t) / \sum |t|$ | `1.000` | `0.000` |
| `halo_opp` | Mass fraction sitting in opposite-sign compensating halos | `0.000` | `0.000` |

#### Standalone Evaluation CLI
To evaluate any trained checkpoint on independent standard, hard-only, 4-bucket, `--v10-physics`, or `v11`/`v11.1` FGN ensemble test sets:
```bash
python evaluate.py --checkpoint checkpoints_v11_1_heavy_fgn2/best_swin3d.pt --v6-buckets --samples 128 --fgn-k 1
python evaluate.py --checkpoint checkpoints_v11_1_heavy_fgn2/best_swin3d.pt --v6-buckets --samples 128 --fgn-k 8
python evaluate.py --checkpoint checkpoints_v11_1_heavy_fgn2/best_swin3d.pt --v6-buckets --v10-physics --samples 128 --fgn-k 8
python evaluate.py --checkpoint checkpoints_v5.1/best_swin3d.pt --export-examples ../img/training_examples.png
```

---

### Step 5: Exporting to ONNX & Updating `.inv/demo`

Once training is complete, convert the PyTorch model checkpoint into portable ONNX runtime models (see [models/README.md](file:///Users/igorcerovsky/Documents/Mod3D/.inv/python/models/README.md) for the archived `v11.1` release artifacts, checksums, and JSON model cards):

```bash
# Drop-in 1-input C++ export (observation_field -> density_volume, log_var_volume)
python export_onnx.py \
  --checkpoint ./checkpoints_v11_1_heavy_fgn2/best_swin3d.pt \
  --output ./models/inv_v11_1_heavy.onnx

# 2-input FGN ensemble export (observation_field, z_noise -> density_volume, log_var_volume)
python export_onnx.py \
  --checkpoint ./checkpoints_v11_1_heavy_fgn2/best_swin3d.pt \
  --output ./models/inv_v11_1_heavy_fgn.onnx \
  --fgn-input

# Export 64-scene interactive 2D+3D WebGL2 preview bundle into .inv/demo/
python export_demo.py \
  --checkpoint ./checkpoints_v11_1_heavy_fgn2/best_swin3d.pt \
  --version-tag v11.1_heavy \
  --label "v11.1 Heavy (EqLayer + FGN2)" \
  --fixed-seed --append
```

* **Model Input**:
  * **v7–v11 (6 channels)**: `(1, 6, 64, 64)` [surface gravity gz scaled by `50 m / L_eff`, normalized terrain depth, valid mask, log(aspect ratio $dz/dx$), normalized sensor clearance `clearance / dxy`, detrend mode].
  * **v11 with `--fgn-input`**: adds a 2nd static input `z_noise` of shape `(1, 32)` (`0` for deterministic mode; `N(0, I)` draws for single-pass posterior realizations).
  * **v5–v6 (5 channels)**: `(1, 5, 64, 64)` [surface gravity gz scaled by `50 m / L_eff`, normalized terrain depth, valid mask, log(aspect ratio $dz/dx$), normalized sensor clearance `clearance / dxy`].
  * **v2–v4 (2 channels)**: `(1, 2, 64, 64)` [surface gravity gz, normalized terrain depth].
* **Model Output**:
  * **v5–v11**: Dual outputs:
    1. `density_volume`: `(1, 1, 32, 64, 64)` density contrast ($\text{g/cm}^3$, calibrated in `[-2.67, +1.85]`).
    2. `log_var_volume`: `(1, 1, 32, 64, 64)` aleatoric log-variance $\log(\sigma^2) \in [-8.0, 4.0]$.
  * **v1–v4**: Single output `density_volume` `(1, 1, 32, 64, 64)`.
* **Relief Masking**: Built-in — cells above the terrain relief surface are automatically zeroed.
* **Apple Silicon CoreML & C++ Runtime**:
  * `export_onnx.py` automatically validates parity against ONNX Runtime CPU and Apple CoreML Execution Provider (`MLProgram` format).
  * Mod3D loads the model via `inv::NeuralPriorInference::predict` ([neural_prior.hpp](file:///Users/igorcerovsky/Documents/Mod3D/.inv/include/inv/neural_prior.hpp)), automatically enabling CoreML on macOS (`#ifdef __APPLE__`) with CPU fallback, and extracting the uncertainty buffer $\sigma_\rho = \exp(0.5 \cdot \text{log\_var})$ to modulate focusing regularization in [focusing_solver.hpp](file:///Users/igorcerovsky/Documents/Mod3D/.inv/include/inv/focusing_solver.hpp).

#### Generating Neural Priors for Mod3D Inversion JSON
To inject a neural prior into a Mod3D setup JSON:
```bash
python infer_prior.py \
  --setup setup.json \
  --checkpoint checkpoints_v5.1/best_swin3d.pt \
  --output setup_prior.json
```

---

## 4. Phase 3: Test-Time Adaptation on Real Field Surveys

When applying the model to real field data in Mod3D:

1. **Instant Prior Prediction ($< 50\text{ ms}$)**:
   The pre-trained Transformer takes the survey's residual gravity anomaly and predicts an initial 3D density volume $\mathbf{m}_0$.
2. **Test-Time Optimization (TTO / 10–20 Steps)**:
   Because real surveys have local baseline shifts and regional trends, Mod3D performs a quick gradient descent directly on the project's data (or analytically decouples background planar trends in `InversionEngine`):
   * Uses `pfld::InterfaceMesh` (`PfldInterfaceMeshOperator`) as the primary forward operator for exact terrain-conforming forward evaluations with triangular DEM relief facets and horizontal shared quad interfaces (skipping vertical planar facets for maximum speed).
   * Fast FFT block-Toeplitz operator (`ToeplitzGravityOperator`) is retained solely as an optional accelerator and benchmark baseline for flat grids (`use_fft_solver_benchmark = true`).
   * Drives the data misfit residual below $1\%$.
3. **Drillhole & Well Locking**:
   If wells (`mod3d::Well`) or seismic guidelines (`mod3d::Guideline`) exist in the project, known geological contacts and density logs are clamped as fixed Dirichlet boundaries:
   $$\mathbf{m}(\mathbf{r}_{\text{well}}) \equiv \rho_{\text{measured}}$$
   The inversion seamlessly fits the field around the known control points.

---

## 5. Hardware Recommendations & Training Times

| Platform | VRAM / RAM | Grid Resolution | Epochs | Approx. Training Time |
| :--- | :--- | :--- | :--- | :--- |
| **Apple Silicon (M1/M2/M3 Pro/Max)** | 16–36 GB Unified | $64 \times 64 \times 32$ | 35 | $\approx 1.0\text{–}1.5\text{ hours}$ |
| **NVIDIA RTX 3080 / 4080** | 10–16 GB VRAM | $64 \times 64 \times 32$ | 35 | $\approx 35\text{–}45\text{ minutes}$ |
| **NVIDIA RTX 4090 / A100** | 24–80 GB VRAM | $128 \times 128 \times 64$ | 50 | $\approx 2.5\text{–}4.0\text{ hours}$ |
| **Modern Multi-core CPU** | 32 GB RAM | $32 \times 32 \times 16$ | 20 | $\approx 2.0\text{ hours}$ |

---

## 6. Troubleshooting & Best Practices

1. **Out-of-Memory (OOM) Errors**:
   * Reduce `--batch-size` to `4` or `2`.
   * Lower the base grid resolution in `dataset.py` (e.g. from $128 \times 128 \times 64$ to $64 \times 64 \times 32$).
2. **Predictions Are Too Smooth (Blurred Blobs)**:
   * Increase `--lambda-ms` from `0.05` to `0.10` or `--lambda-cls` from `0.25` to `0.35` to sharpen prototype edges.
   * Verify that `--ema-decay` is active and gradients are not masked by missing `--lambda-data`.
3. **Artifacts Near Domain Boundaries**:
   * Ensure `dataset.py` applies zero-padding or periodic reflection along domain borders.
   * Enable 3-level coarse-to-fine hierarchy in `InversionConfig::coarse_to_fine_levels = 3`.

---

## 7. References & Bibliography

### Focusing Inversion & Regularization Theory
1. **Zhdanov, M. S. (2002)**: *Geophysical Inverse Theory and Regularization Problems*. Methods in Geochemistry and Geophysics, Vol. 36, Elsevier, Amsterdam, 628 pp.
2. **Portniaguine, O. & Zhdanov, M. S. (1999)**: *Focusing geophysical inversion images*. *Geophysics*, 64(3), 874–887. [doi:10.1190/1.1444596](https://doi.org/10.1190/1.1444596).
3. **Portniaguine, O. & Zhdanov, M. S. (2002)**: *3-D magnetic inversion with data compression and image focusing*. *Geophysics*, 67(5), 1532–1541. [doi:10.1190/1.1512749](https://doi.org/10.1190/1.1512749).
4. **Li, Y. & Oldenburg, D. W. (1996)**: *3-D inversion of magnetic data*. *Geophysics*, 61(2), 394–408. [doi:10.1190/1.1443968](https://doi.org/10.1190/1.1443968).
5. **Li, Y. & Oldenburg, D. W. (1998)**: *3-D inversion of gravity data*. *Geophysics*, 63(1), 109–119. [doi:10.1190/1.1444302](https://doi.org/10.1190/1.1444302).

### Vision Transformers & Deep Learning Inversion
6. **Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., & Guo, B. (2021)**: *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, pp. 10012–10022.
7. **Yu, P., Zhou, L., Zhou, S., Jiao, J., Huang, G., & Lu, P. (2025)**: *Physics-Constrained Three-Dimensional Swin Transformer for Gravity Data Inversion*. *Remote Sensing*, 17(2), 245. [doi:10.3390/rs17020245](https://doi.org/10.3390/rs17020245).

### AI Weather Modeling, PDE Operators & Probabilistic Ensembles
8. **Liu, Z., Hu, H., Lin, Y., Yao, Z., Xie, Z., Wei, Y., et al. (2022)**: *Swin Transformer V2: Scaling Up Capacity and Resolution* (Res-Post-Norm & Scaled Cosine Attention). In *CVPR 2022*, pp. 12009–12019.
9. **Bi, K., Xie, L., Zhang, H., Chen, X., Gu, X., & Tian, Q. (2023)**: *Accurate medium-range global weather forecasting with 3D neural networks (Pangu-Weather)*. *Nature*, 619, 533–538. [doi:10.1038/s41586-023-06185-3](https://doi.org/10.1038/s41586-023-06185-3).
10. **Lam, R., Sanchez-Gonzalez, A., Willson, M., Wirnsberger, P., Fortunato, M., Alet, F., et al. (2023)**: *Learning skillful medium-range global weather forecasting (GraphCast)*. *Science*, 382(6677), 1416–1421. [doi:10.1126/science.adi2336](https://doi.org/10.1126/science.adi2336).
11. **Nguyen, T., Brandstetter, J., Kapoor, A., Gupta, J. K., & Grover, A. (2023)**: *ClimaX: A foundation model for weather and climate*. In *International Conference on Machine Learning (ICML)*, PMLR 202:25909–25938.
12. **Herde, M., Raonić, B., Rohner, T., Käppeli, R., Molinaro, R., de Bézenac, E., & Mishra, S. (2024)**: *Poseidon: Efficient Foundation Models for PDEs* (`scOT` SwinV2 + ConvNeXt + AdaLN conditioning). *NeurIPS 2024*, [arXiv:2405.19101](https://arxiv.org/abs/2405.19101).
13. **Couairon, G., Singh, R., Charantonis, A., Lessig, C., & Monteleoni, C. (2024)**: *ArchesWeather: An efficient AI weather forecasting model at 1.5° resolution* (Cross-Level Vertical Attention). [arXiv:2405.14527](https://arxiv.org/abs/2405.14527).
14. **Kochkov, D., Yuval, J., Langmore, I., Norgaard, P., Smith, J., Mooers, G., et al. (2024)**: *Neural general circulation models for weather and climate (NeuralGCM)*. *Nature*, 632, 1060–1066.
15. **Bodnar, C., Bruinsma, W. P., Lucic, A., Stanley, M., Allen, A., Brandstetter, J., et al. (2025)**: *A Foundation Model for the Earth System (Aurora)* (3D Perceiver + 3D SwinV2). *Nature* / [arXiv:2405.13063](https://arxiv.org/abs/2405.13063).
16. **Lang, S., Alexe, M., Clare, M. C. A., Roberts, C., Adewoyin, R., Bouallègue, Z. B., et al. (2024–2025)**: *AIFS-CRPS: Ensemble forecasting using a model trained with a loss function based on the Continuous Ranked Probability Score*. ECMWF / [arXiv:2412.15832](https://arxiv.org/abs/2412.15832).
17. **Alet, F., Price, I., El-Kadi, A., Masters, D., Markou, S., Nunn, T. R., et al. (2025)**: *Skillful joint probabilistic weather forecasting from marginals* (Functional Generative Networks / WeatherNext-2). [arXiv:2506.10772](https://arxiv.org/abs/2506.10772).

### Analytical Potential Field Kernels & Reference Implementations
18. **Nagy, D. (1966)**: *The gravitational attraction of a right rectangular prism*. *Geophysics*, 31(2), 362–371. [doi:10.1190/1.1439779](https://doi.org/10.1190/1.1439779).
19. **Cerovský, I.**: *Inv3D: 3D Potential Field Inversion Research Repository*. [https://github.com/igorcerovsky/Inv3D](https://github.com/igorcerovsky/Inv3D).
