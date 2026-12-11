# `.inv` `v12` — IoU-Maximizing Potential-Field Neural Inversion

> **Decoupled `v12` Architecture, Physical Resolvability Filter & Extent-Normalized Per-Unit IoU Package**  
> *Zero Borehole / A Priori Inputs · 6-Channel `(1, 6, 64, 64)` C++ ONNX Drop-In · CoreML MLProgram ANE Native (`97.6%`)*

---

## 1. Motivation: `v11.1` IoU Forensics

Diagnosing the flagship `v11.1` Heavy checkpoint (`IoU = 0.5952`, `|dz| = 34.6 m`) across 16 geological categories and 4 validation buckets revealed three concrete bottlenecks limiting 3D IoU:

1. **Under-amplitude / support shrinkage is the #1 IoU leak (`+0.037` to `+0.044` across all 4 buckets):**
   * Oracle lateral shifts (`+XY`) add only `+0.001–0.003` IoU; oracle vertical shifts (`+Zsh`) add `+0.007–0.014`; rescaling predicted density amplitude (`+Amp`) alone recovers **`+0.037–0.044`** IoU (`Light/Coal +0.071`, `Cavities +0.058`, `Abutting +0.055`, `Tight Cluster +0.046`).
2. **Thin, multi-body, and multi-aspect scenes dominate false negatives:**
   * Weakest categories: `Tight Cluster` (`0.304`), `Listric Graben` (`0.333`, `83%` FN), `Abutting Contact` (`0.421`), `Folded Horizons` (`0.459`, `93%` FN), `multi_aspect` (`0.498`, `68%` FN), `small (<800 vox)` (`0.330–0.378`).
3. **Training set contained physically unresolvable sub-resolution bodies:**
   * Auditing 100 random scenes (`201` units) showed **`6.0%`** of units violated potential-field resolution geometry ($R_{\text{eq}} / d_{\text{obs}} < 0.30$, down to `35` voxels buried at `848 m` with SNR `1.9`), and **`4.5%`** carried `< 10%` of the scene's peak gravity.

`v12` targets all three bottlenecks theoretically — with **no borehole or a priori inputs** — while preserving 100% compatibility with the 6-channel C++ ONNX contract `(1, 6, 64, 64)`.

---

## 2. Decoupled Package Layout

All `v12`-specific architecture blocks, model assembly, physical resolvability filtering, extent-normalized IoU math, and tests live in `.inv/python/v12/`:

```text
.inv/python/v12/
├── __init__.py   # Public package exports (V12_SIZE_PRESETS, PotentialFieldTransformer3DV12, ...)
├── blocks.py     # CoreML-safe v12 building blocks:
│                 #   PotentialFieldDerivativeStem2D, MetricVerticalBiasMLP,
│                 #   MetricAxialV2Block3D, MetricVerticalCLABlock3D, PolarityAmplitudeProjector
├── model.py      # V12_SIZE_PRESETS, PotentialFieldTransformer3DV12, create_v12_model
├── physics.py    # max_resolvable_gap_cells, enforce_physical_resolvability_v12,
│                 #   cap_stacked_nuisance_rms, compute_clean_pair_count (Option-B pairing)
├── losses.py     # augment_unit_zones_with_far_bg, combine_extent_normalized_unit_iou,
│                 #   combine_v12_supervision_loss
├── test_v12.py   # End-to-end v12 verification (presets, resolvability, IoU math, ONNX/CoreML, MPS)
└── README.md     # This documentation
```

Shared pipeline scripts (`model_swin3d.py`, `dataset.py`, `losses.py`, `train.py`, `evaluate.py`, `export_onnx.py`, `export_demo.py`) only carry thin lazy dispatch hooks to `v12.*`, keeping `v1`–`v11.1` untouched and 100% backward compatible.

---

## 3. Five Architectural Pillars (`v12/blocks.py` & `v12/model.py`)

1. **Polarity-Separated Physics Amplitude Projector (`PolarityAmplitudeProjector`):**
   * Directly fixes the `+0.037–0.044` under-amplitude leak without overfitting.
   * Splits predicted density into positive/negative supports ($\rho_+ = \operatorname{ReLU}(\rho)$, $\rho_- = -\operatorname{ReLU}(-\rho)$), computes their draped forward gravity fields $(g_+, g_-)$ via `g_64` (detrend-aware `BorderProjectorConv`), and solves a closed-form damped $2 \times 2$ Cramer's-rule least-squares fit for per-polarity scale factors $(\alpha_+, \alpha_-) \in [0.65, 1.45]$, blended by a learned residual gate (`gamma`, init `0.25`, bounded `[0, 1]`).
   * Uses spatial `.mean()` (not `.sum()`) in the $2 \times 2$ normal equations so determinants stay $< 1.0$ and never overflow FP16 on CoreML/MPS (`NaN = 0` verified across `clr = [0.007, 4.0, 8.0]`), and applies full `P_BP` border-plane projection (`w_proj = (w_bp * 5.0).clamp(0, 1)`) for all detrended modes (`constant`, `planar`, `border_planar`) so predicted and observed gravity always share the exact same detrended subspace (`1.000×` invariance on ground truth).
2. **Internal Potential-Field Derivative Stem (`PotentialFieldDerivativeStem2D`):**
   * Computes `[1VD, THDR, sin(TDR)]` internally from post-Option-C denoised gravity using static real 2D-DCT (`_build_dct2_matrix`, zero FFT/complex ops) with a Butterworth high-frequency roll-off and 4-cell cosine edge taper.
   * Uses $\sin(\text{TDR}) = \text{1VD} / \sqrt{\text{1VD}^2 + \text{THDR}^2 + 10^{-4}}$ (CoreML-native, monotone-equivalent to $\operatorname{atan2}$), sharpening lateral contacts for `Tight Cluster` and `Abutting Contact` while keeping the external input strictly 6 channels.
3. **Stage-2 Full-Resolution Primal-Dual Step (`Stage-2 PD2`) & Wider Decoder (`ch_vox`):**
   * Adds a second full-resolution `(32, 64, 64)` `g_64` residual backprojection + separable refinement pass (`res_vox_3d_2`, `dec_vox_pd2`) and widens the full-resolution voxel decoder (`ch_vox`: `32 / 40 / 48` for `slim / base / heavy`, vs. `24 / 28 / 36` in `v11.1`).
4. **Metric-Depth Vertical Attention Bias (`MetricVerticalBiasMLP`):**
   * Replaces fixed index-only vertical relative bias in `MetricAxialV2Block3D` and `MetricVerticalCLABlock3D` with a continuous MLP conditioned on physical metric depth $z \cdot \text{aspect}$ and mean sensor clearance, improving `multi_aspect` and airborne depth accuracy.
5. **Normalized Spatial FGN (`fgn_spatial_adagn`):**
   * Replaces `v11.1`'s unnormalized additive `s_z * s_xy` spatial FGN residual with `LayerNorm(4)` + zero-init spatial `AdaGN` (`scale + shift`) at the `(8, 16, 16)` bottleneck, giving stronger multi-body posterior independence during Phase-2 Fair-CRPS training while staying an exact identity map in Phase 1 (`z_noise = None`).

---

## 4. Physically Meaningful Training Examples (`v12/physics.py`)

When `v12_physics=True` (enabled automatically for `--variant v12`), synthetic scene generation enforces two potential-field resolvability constraints:

1. **Depth-Coupled Primitive Placement (`max_resolvable_gap_cells`):**
   * Couples each primitive's burial gap to its physical equivalent radius $R_{\text{eq}} = (r_x \Delta x \cdot r_y \Delta x \cdot r_z \Delta z)^{1/3}$ so compact bodies are placed at physically resolvable depths rather than buried invisibly deep.
2. **Post-Rasterization Resolvability Pruning (`enforce_physical_resolvability_v12`):**
   * Relative to the true observation surface $z_{\text{obs}} = t - \text{clearance}$, every kept geological unit must satisfy:
     * **Minimum voxel support:** $N_{\text{vox}} \ge 27$,
     * **Geometric resolution ratio:** $R_{\text{eq}} / d_{\text{obs}} \ge 0.30$ (where $R_{\text{eq}} = (3V / 4\pi)^{1/3}$ and $d_{\text{obs}}$ is mean vertical distance from unit voxels to $z_{\text{obs}}$),
     * **Secondary anomaly visibility:** Bouguer proxy $g_{\text{est}} = |\bar{\rho}| V / d_{\text{obs}}^2 \ge 0.08 \cdot \max_u g_{\text{est}}$.
   * Scenes with zero resolvable units are redrawn (up to 5 attempts). Verified over 60 random `v12` scenes (`107` units): **`0` unresolvable units** (`min R_eq/d_obs = 0.324 >= 0.30`).
3. **Option-B Partial Clean/Noisy Pairing & Stacked-Nuisance Guard (`compute_clean_pair_count`, `cap_stacked_nuisance_rms`):**
   * By default in `v12` Phase 1 (`--clean-pair-frac 0.25`, auto-disabled in Phase-2 FGN `--fgn-k >= 2`), **25% of training slots** are paired clean twins (`[noisy_i, clean_i]`) of the exact same 3D geology, terrain, clearance, aspect, detrending mode, and D4 augmentation (with `50%` matching station-dropout masks on voids so no `raw`/`valid_mask` shortcut can form, and **zero** extra forward-gravity cost).
   * Gives `6` unique scenes per 8-sample optimizer step (`2` paired clean/noisy + `4` independent noisy = exact `25%` clean / `75%` noisy) for control-variate gradient stabilization and identity-on-clean denoiser supervision.
   * Simultaneously soft-caps stacked multi-source nuisance RMS (`--max-nuisance-rms 0.22`) relative to aligned clean signal RMS on valid stations so deep-body difference fields (`~4–10%` RMS) are never drowned by `40–60%` stacked outlier corruption.

---

## 5. Extent-Normalized Per-Unit IoU Loss (`v12/losses.py`)

In `CompoundInversionLoss` (triggered automatically when `aux["is_v12"] = True`):

* **Per-unit extent normalization (`combine_extent_normalized_unit_iou`):**
  Every geological unit $u$ is evaluated strictly relative to its own voxel extent $|T_u|$ (combining `65%` smooth Jaccard IoU $\text{TP}_u / (\text{TP}_u + \text{FP}_u + \text{FN}_u)$ and `35%` FN-aware Tversky with $\alpha=0.42, \beta=0.58$), averaged equally across all present units $U_{\text{present}}$.
* **Proportional far-background attribution (`augment_unit_zones_with_far_bg`):**
  Far-field background false positives outside the 3-voxel dilation shell $d_3$ are attributed proportionally ($1 / U_{\text{present}}$) to each active unit, preventing far-field hallucinations from escaping unit normalization.
* **IoU-first supervision weights (`combine_v12_supervision_loss`):**
  Elevates `l_iou_comb` (`0.20 * l_dice + 0.80 * l_unit_iou`) to weight `0.36` (up from `0.23`) and `eff_lambda_amp` to `0.32` (up from `0.20`).
* **Verified scaling properties (`v12/test_v12.py`):**
  * `100`-voxel body off by `10` voxels vs. `1000`-voxel body off by `10` voxels: **`8.88×`** higher loss (not treated equally).
  * `8000`-voxel large body off by `20%` vs. `100`-voxel body off by `20%`: exact **`1.00×`** normalized IoU loss (`0.0872` vs. `0.0872`).

---

## 6. Presets, Parity & Apple Silicon M4 Benchmarks

| Preset | Params | `embed_dim` / `depth` | `ch_vox` | M4 MPS Speed / Driver RAM |
| :--- | :---: | :---: | :---: | :---: |
| `slim` | `2.14 M` | `96` / `4` | `32` | Fast debug & ablation tier |
| `base` | `4.25 M` | `128` / `6` | `40` | `1.96 s/step` (`B=4`) · `8.58 GB` |
| `heavy` | `10.65 M` | `192` / `8` | `48` | `1.33 s/step` (`B=2`) · `6.27 GB` |

* **ONNX opset-17 & CoreML MLProgram ANE parity (`slim` verified):**
  * 1-input `(1, 6, 64, 64)`: ORT CPU `2.12e-6`, CoreML ANE **`97.6%`** (`3274/3354` nodes), RMSE `2.23e-4`, MPS FP16 `NaN = 0`.
  * 2-input FGN `(1, 6, 64, 64) + (1, 32)`: ORT CPU `2.12e-6`, CoreML ANE **`97.6%`** (`3313/3393` nodes), RMSE `2.23e-4`, MPS FP16 `NaN = 0`.

---

## 7. Usage & Commands

Run from `.inv/python/`:

```bash
# 1. Run full v12 verification suite (presets, physics filter, extent-IoU, ONNX/CoreML, MPS)
.venv/bin/python -u v12/test_v12.py

# 2a. Phase-1 warm-start from v11.1_p1_clean (recommended for fast v12 gain verification)
# Transfers 99.2% of v12_heavy weights (8.57M exact + 1.63M remapped + 0.35M sliced + PD2/logit-scale calibration),
# freezes the transferred 9.01M backbone for 4 epochs while new/adapted v12 modules (1.63M) align,
# and softens resolvability pruning (--v12-physics-prob 0.5) to prevent shallow-depth bias on unfiltered v6/v10 scenes.
caffeinate -i .venv/bin/python -u train.py \
  --variant v12 --model-size heavy \
  --resume ./checkpoints_v11_1_heavy_p1_clean/best_swin3d.pt \
  --freeze-backbone-epochs 4 --v12-physics-prob 0.5 \
  --epochs 80 --steps 400 --batch-size 2 --grad-accum 4 --lr 1.2e-4 \
  --warmup-epochs 4 --curriculum-epochs 0 --dropout 0.05 \
  --lambda-keel 0.10 --grad-clip 1.5 --hard-prob 0.60 \
  --vol3d-stride 10 --save-dir ./checkpoints_v12_heavy_ws

# 2b. Phase-1 deterministic training from scratch — v12 heavy (M4 32 GB: B=2 x grad-accum 4 -> eff B=8, ~6.3 GB RAM)
# Note: default --lambda-keel for v12 is 0.10 (tightens |dz| variance alongside IoU-first 0.36 weight).
caffeinate -i .venv/bin/python -u train.py \
  --variant v12 --model-size heavy \
  --epochs 200 --steps 400 --batch-size 2 --grad-accum 4 --lr 2.5e-4 \
  --warmup-epochs 10 --curriculum-epochs 20 --dropout 0.05 \
  --lambda-keel 0.10 --grad-clip 1.5 --hard-prob 0.60 \
  --vol3d-stride 10 --save-dir ./checkpoints_v12_heavy

# 3. Phase-2 calibrated FGN Fair-CRPS fine-tune (warm-started from Phase-1; optional surgical pruning of deriv_stem & Stage-2 PD2)
caffeinate -i .venv/bin/python -u train.py \
  --variant v12 --model-size heavy \
  --resume ./checkpoints_v12_heavy_ws/last_swin3d.pt \
  --no-deriv-stem --no-stage2-pd2 --warm-restart --reset-best \
  --v12-physics-prob 0.5 \
  --fgn-k 4 --fgn-val-k 4 --lambda-crps 2.2 --crps-sup-scale 0.35 --member-target-scale 0.15 \
  --fgn-lr-mult 5.0 --ema-decay 0.993 --epochs 40 --steps 400 --batch-size 1 --grad-accum 8 \
  --lr 6.0e-5 --warmup-epochs 2 --curriculum-epochs 0 --dropout 0.04 \
  --lambda-keel 0.10 --grad-clip 1.5 --hard-prob 0.60 \
  --vol3d-stride 10 --save-dir ./checkpoints_v12_heavy_fgn

# 4. Evaluate (legacy v6 buckets for v11.1 parity, plus --v12-physics for physically resolvable buckets)
.venv/bin/python evaluate.py --checkpoint checkpoints_v12_heavy_ws/last_swin3d.pt --v6-buckets --samples 128 --fgn-k 1
.venv/bin/python evaluate.py --checkpoint checkpoints_v12_heavy_ws/last_swin3d.pt --v6-buckets --v12-physics --samples 128 --fgn-k 1
.venv/bin/python evaluate.py --checkpoint checkpoints_v12_heavy_fgn/best_swin3d.pt --v6-buckets --samples 128 --fgn-k 8

# 5. Export 1-input C++ drop-in & 2-input FGN ONNX models (runs ORT CPU, CoreML MLProgram, and MPS FP16 checks by default)
.venv/bin/python export_onnx.py --checkpoint checkpoints_v12_heavy_ws/last_swin3d.pt --output models/inv_v12_heavy.onnx
.venv/bin/python export_onnx.py --checkpoint checkpoints_v12_heavy_fgn/best_swin3d.pt --output models/inv_v12_heavy_fgn.onnx --fgn-input
```

### Ablation Flags (`train.py`)

* `--no-deriv-stem` — disable internal `1VD / THDR / sin(TDR)` derivative stem
* `--no-stage2-pd2` — disable 2nd full-resolution Stage-2 primal-dual refinement pass
* `--no-amp-proj` — disable closed-form $2 \times 2$ polarity-separated physics amplitude projection
* `--no-eq-denoiser`, `--no-stage1-xy-attn`, `--no-spatial-fgn` — inherited `v11.1` module ablations
* `--clean-pair-frac 0.25` (`0.0` disables) & `--max-nuisance-rms 0.22` (`0.0` disables) — Option-B clean/noisy pairing and stacked-nuisance RMS cap
* `--v12-physics-prob 1.0` (`0.5` mixes resolvable & unfiltered scenes; `0.0` disables resolvability pruning) & `--freeze-backbone-epochs N` — warm-start backbone freeze for new/adapted `v12` modules
