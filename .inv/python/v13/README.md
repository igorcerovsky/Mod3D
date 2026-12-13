# `.inv` `v13` — Joint Gravity & Analytical Pohánka Airborne FTG Inversion

> **Modality-Masked Joint Gravity ($g_z$) + Airborne Full-Tensor Gradiometry (FTG / AGG) 3D Potential-Field Transformer**  
> *Exact Analytical Pohánka Formula (`pfld::Facet::FldVladoGrd` Parity) · 13-Channel `(1, 13, 64, 64)` C++ ONNX Contract · CoreML MLProgram ANE Native (97.9%)*

---

## 1. Motivation & Physics Foundation

`v12` analysis showed that roughly 94% of `v12_heavy`'s 3D density error volume lies inside the vertical-gravity ($g_z$) nullspace (shallow-vs-deep trade-offs, steep dipping flanks, and regional off-grid leakage). Adding airborne Full-Tensor Gravity Gradiometry (FTG / AGG) breaks these ambiguities physically:

* **Higher airborne effective degrees of freedom (2.4×):** Five independent traceless Marussi tensor components $[g_{zz}, g_{xz}, g_{yz}, g_{uv}, g_{xy}]$ measured along draped airborne flight lines constrain lateral edges ($g_{xz}, g_{yz}$), curvature/strike ($g_{uv}, g_{xy}$), and vertical depth decay ($g_{zz} \propto 1/r^3$ vs. $g_z \propto 1/r^2$).
* **12.2× regional off-grid rejection:** Vertical gradient $g_{zz}$ suppresses exterior/regional mass drift an order of magnitude more strongly than $g_z$.
* **Length-scale invariance:** Gravity gradients scale as $G \rho \propto L^0$ in Eötvös ($1\text{ E} = 10^{-9}\text{ s}^{-2} = 10^{-4}\text{ mGal/m}$), requiring zero domain-size rescaling across arbitrary C++ survey extents.
* **Exact analytical Pohánka formula (`v13/pohanka.py`):** All prism and facet gradients are computed via Vladimír Pohánka's closed-form polyhedral gravity-gradient formula (exact parity with `pfld::Facet::FldVladoGrd` in `pfld/include/pfld/facet.hpp`: max diff 8.88e-15 E on a tilted facet and 7.99e-15 E on a 6-face prism; Laplace trace error 2.66e-13 E).

---

## 2. Package Layout

```text
.inv/python/v13/
├── __init__.py          # Public exports (TerrainPohankaFTGOperator, V13_SIZE_PRESETS, ...)
├── pohanka.py           # Exact analytical Pohánka facet/prism tensor, TerrainPohankaFTGOperator,
│                        #   exact D4 rank-2 tensor augmentation, airborne FTG noise simulator
├── blocks.py            # CoreML-safe OddPyramidPohankaFTG (<=5D, zero einsum) and
│                        #   JointGravityFTGAmplitudeProjector (joint 2x2 g_z + g_zz calibration)
├── model.py             # V13_SIZE_PRESETS, PotentialFieldTransformer3DV13,
│                        #   create_v13_model, load_v12_to_v13_warmstart
├── data.py              # BatchAspectFTGOperator, build_v13_input, prepare_v13_batch
│                        #   (modality dropout + Option-B clean/noisy twins + D4), attach_v13_ftg_to_buckets
├── losses.py            # compute_v13_ftg_data_loss (modality-masked damped relative RMSE)
├── test_v13_pohanka.py  # 7 analytical Pohánka, FFT, adjoint, D4, and C++20 parity tests
├── test_v13.py          # 6 architecture, warm-start, Phase-C, FGN, and ONNX parity tests
└── README.md            # This documentation
```

Shared scripts (`model_swin3d.py`, `losses.py`, `train.py`, `evaluate.py`, `export_onnx.py`) delegate lazily to `v13.*`, keeping `v1`–`v12` untouched.

---

## 3. 13-Channel Input Contract & Modality Masking

`PotentialFieldTransformer3DV13` accepts `(B, 13, 64, 64)` (and auto-pads legacy 6-channel `(B, 6, 64, 64)` inputs to `gz`-only):

| Channels | Field | Units / Range | Inactive-Modality Behavior |
| :--- | :--- | :--- | :--- |
| 0 | Gravity anomaly $g_z$ | Canonical 50 m mGal | 0 when `valid_mask_gz == 0` |
| 1 | Normalized terrain depth | $[0, 0.25]$ | Always active |
| 2 | `valid_mask_gz` | $[0, 1]$ | 0 in `FTG-only` mode |
| 3 | `log(dz / dxy)` | $\log([0.1, 10.0])$ | Always active |
| 4 | Normalized $g_z$ clearance | `clearance_gz / dxy` in $[0, 8.0]$ | 0 in `FTG-only` mode |
| 5 | Detrend mode code | 0.0 / 0.33 / 0.67 / 1.0 | 0 in `FTG-only` mode |
| 6..10 | $[g_{zz}, g_{xz}, g_{yz}, g_{uv}, g_{xy}]$ | Eötvös (unscaled, $L^0$) | 0 when `valid_mask_ftg == 0` |
| 11 | `valid_mask_ftg` | $[0, 1]$ | 0 in `gz-only` mode |
| 12 | Normalized FTG clearance | `clearance_ftg / dxy` in $[0, 8.0]$ | 0 in `gz-only` mode |

Training samples three modalities per scene (default `--ftg-mode-probs 0.30,0.30,0.40`):

1. **`gz-only` (30%):** Exact `v12` compatibility; FTG channels, mask, and `compute_v13_ftg_data_loss` are strictly 0.
2. **`FTG-only` (30%):** Airborne Pohánka FTG at 15–140 m AGL; gravity input channels and `l_denoise` are strictly 0.
3. **`joint` (40%):** Both gravity (ground or airborne) and airborne FTG at independent survey heights and station masks.

In C++, `inv::NeuralPriorInference::build_input_tensor` and `predict` accept a trailing `const inv::FtgInputCols& ftg_cols = {}` argument in `.inv/include/inv/neural_prior.hpp` (zero breaking changes to existing callers; channels 6..10 are intentionally unscaled in Eötvös).

---

## 4. Architecture Highlights & `v12` Warm-Start

Built directly on the pruned `v12` backbone (omitting redundant `PotentialFieldDerivativeStem2D` and `Stage-2 PD2`):

* **`OddPyramidPohankaFTG` (`v13/blocks.py`):** Multi-scale separable 2D/3D CoreML-safe operator (self + 9×9 near + dilated 3×3 mid + stride-3 tent-upsampled far) using strictly $\le 5\text{D}$ `bmm`/`conv2d`/`conv_transpose2d` (zero `einsum`). Forward accuracy vs. exact draped Pohánka FFT: 1.98% ($g_{zz}$), 2.70% ($g_{xz}$), 2.95% ($g_{yz}$); transpose adjoint $< 10^{-5}$; max kernel 388.4 E.
* **Stage-1 & Stage-2 Pohánka Primal-Dual Feedback:** Stage 1 (`(16, 32, 32)`) feeds back `(g_zz, g_xz, g_yz)` residuals; Stage 2 (`(32, 64, 64)`) feeds back `g_zz` residuals via zero-initialized gates.
* **`JointGravityFTGAmplitudeProjector`:** Closed-form damped 2×2 per-polarity amplitude fit jointly over $(g_z, g_{zz})$ normal equations, reducing bit-identically to `v12`'s `PolarityAmplitudeProjector` when FTG is absent.
* **Exact Epoch-0 `v12 -> v13` Warm-Start (`load_v12_to_v13_warmstart`):** Transfers 99.39% of `v13_heavy` weights directly (10.55 M exact + 11.7 K widened `enc0` + 53.3 K new FTG modules), reproducing pruned `v12_heavy`'s `gz`-only predictions bit-for-bit at Epoch 0 (`dp = 0.00e+00`, `dlv = 0.00e+00`).

---

## 5. Presets & Verified Apple Silicon M4 Benchmarks

| Preset | Variant | Params | `embed_dim` / `depth` | `ch_vox` | Trained ONNX Size (1-in / 2-in FGN) | M4 MPS Speed / Driver RAM |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `slim` | `v13` (13-ch) | 2.12 M | 96 / 4 | 32 | 24.3 MB / 24.4 MB (fresh) | Fast debug & CI tier |
| `base` | `v13` (13-ch) | 4.22 M | 128 / 6 | 40 | — | — |
| `heavy` | `v13` (13-ch) | 10.61 M | 192 / 8 | 48 | 59.4 MB / 59.7 MB (deduped -16.1 MiB) | 1.23 s/step (`B=2`, joint) · 5.87 GB |
| `slim` | `v13_ground` (6-ch) | 2.10 M | 96 / 4 | 32 | 15.4 MB (fresh) | Fast debug & CI tier |
| `base` | `v13_ground` (6-ch) | 4.19 M | 128 / 6 | 40 | — | — |
| `heavy` | `v13_ground` (6-ch) | 10.56 M | 192 / 8 | 48 | 50.4 MB / 50.6 MB (deduped -7.4 MiB) | 1.06 s/step (`B=2`, ground) · 5.15 GB |

* **CoreML `MLProgram` ANE offload (`v13_heavy` warm-started):**
  * 1-input `(1, 13, 64, 64)`: 4,398 / 4,492 nodes = 97.9% ANE (31 partitions), relative RMSE 2.64e-4 (`joint`), 4.16e-4 (`gz_only_strong`), 8.10e-6 (`ftg_only`).
  * 2-input FGN `(1, 13, 64, 64) + (1, 32)`: 4,425 / 4,519 nodes = 97.9% ANE (31 partitions), relative RMSE 2.75e-4.
* **CoreML `MLProgram` ANE offload (`v13_ground` `heavy`, 6-ch C++ drop-in):**
  * 1-input `(1, 6, 64, 64)`: 3,909 / 4,001 nodes = 97.7% ANE (31 partitions), relative RMSE 2.89e-4.
  * 2-input FGN `(1, 6, 64, 64) + (1, 32)`: 3,936 / 4,028 nodes = 97.7% ANE (31 partitions), relative RMSE 3.28e-4.
* **MPS FP16 stability:** `NaN = 0`, `Inf = 0` across clearances `[0.007, 4.0, 8.0]` and all three modalities (`gz_only`, `ftg_only`, `joint`), including non-zero trained `ftg_only` predictions (RMSE 0.00011).

---

## 5b. Ground-Only $g_z$ Variant (`v13_ground` / `--ground-only`)

When targeting dedicated ground gravity surveys with zero aerial clearance, zero airborne FTG, and zero flight-profile noise, pass `--variant v13_ground` (or `--variant v13 --ground-only`):

* **6-channel C++ drop-in:** Uses the pruned `v13` backbone (`in_channels=6`, no FTG branch or `OddPyramidPohankaFTG`), giving 100.00% exact warm-start weight transfer from pruned `v12_heavy` (10.56 M / 10.56 M) and 50.4 MB ONNX export directly compatible with Mod3D's 6-channel C++ inference.
* **Strict tripod ground physics & ground-only validation:** Locks all training scenes, curriculum epochs, showcase scenes, and all 4 validation buckets (`ground_clean`, `ground_hard_large_detrend`, `ground_relief_voids`, `multi_aspect`) to tripod ground clearance `[0.30, 0.45 m]`, disables 1D flight-line leveling drift (`line_drift_prob = 0.0`), and excludes axis-aligned & oblique flight traverse-line dropout masks while keeping realistic ground-survey nuisances (station noise, Mod3D detrending, off-grid regional gradients, Bouguer terrain clutter, cutouts/sparse holes/polygon survey voids).
* **Configurable CLI flags (`train.py` & `evaluate.py`):**
  * `--variant v13_ground` or `--variant v13 --ground-only`: activate 6-channel ground-only mode (also compatible with `--variant v12 --ground-only`).
  * `--ground-clearance-min <m>` / `--ground-clearance-max <m>`: configure ground sensor height range (default 0.30–0.45 m in ground-only mode, 0.30–2.0 m in mixed mode).
  * `--line-drift-prob <0..1>`: 1D flight-line DC+tilt leveling noise probability (default 0.0 in ground-only mode, 0.30 otherwise).
  * `--no-flight-line-dropout` / `--flight-line-dropout`: disable (default in ground-only mode) or enable flight traverse-line stripe masks.
  * `--bouguer-err-prob <0..1>`: relief-correlated Bouguer terrain density error probability (default 0.25 for `v13`/`v13_ground`).
  * Checkpoints persist `ground_config`, so resuming training (`train.py --resume ...`) and evaluating (`evaluate.py --checkpoint ...`) automatically restore the exact ground-only regime unless overridden on the CLI.

---

## 6. Usage & Commands

Run from `.inv/python/`:

```bash
# 1. Run full v13 verification suites (7 Pohanka physics + C++20 parity; 6 architecture/Phase-C/ONNX)
.venv/bin/python -u v13/test_v13_pohanka.py
.venv/bin/python -u v13/test_v13.py

# 2. Phase-1 warm-start from pruned v12_heavy (recommended: 60 epochs ~ 8.2 h on M4 MPS)
# Freezes transferred 10.55M backbone for 3 epochs while 65K new/widened FTG modules align,
# then jointly trains all 10.61M weights across 30% gz-only / 30% FTG-only / 40% joint.
caffeinate -i .venv/bin/python -u train.py \
  --variant v13 --model-size heavy \
  --resume ./checkpoints_v12_heavy_fgn_pruned/last_swin3d.pt \
  --freeze-backbone-epochs 3 --v12-physics-prob 0.5 \
  --ftg-mode-probs 0.30,0.30,0.40 --lambda-ftg-data 0.35 \
  --epochs 60 --steps 400 --batch-size 2 --grad-accum 4 --lr 1.2e-4 \
  --warmup-epochs 3 --curriculum-epochs 0 --dropout 0.05 \
  --lambda-keel 0.10 --grad-clip 1.5 --hard-prob 0.60 \
  --vol3d-stride 10 --save-dir ./checkpoints_v13_heavy_ws

# 3. Phase-2 calibrated FGN Fair-CRPS fine-tune on joint gz + FTG (~12 h overnight)
caffeinate -i .venv/bin/python -u train.py \
  --variant v13 --model-size heavy \
  --resume ./checkpoints_v13_heavy_ws/last_swin3d.pt --warm-restart --reset-best \
  --v12-physics-prob 0.5 --ftg-mode-probs 0.30,0.30,0.40 --lambda-ftg-data 0.35 \
  --fgn-k 4 --fgn-val-k 4 --lambda-crps 2.2 --crps-sup-scale 0.35 --member-target-scale 0.15 \
  --fgn-lr-mult 5.0 --ema-decay 0.993 --epochs 36 --steps 400 --batch-size 1 --grad-accum 8 \
  --lr 6.0e-5 --warmup-epochs 2 --curriculum-epochs 0 --dropout 0.04 \
  --lambda-keel 0.10 --grad-clip 1.5 --hard-prob 0.60 \
  --vol3d-stride 10 --save-dir ./checkpoints_v13_heavy_fgn

# 4. Evaluate across all three modalities (logs ftg_rel_misfit & gzz_rel_misfit per bucket)
.venv/bin/python evaluate.py --checkpoint checkpoints_v13_heavy_ws/best_swin3d.pt --v6-buckets --samples 128 --ftg-mode gz_only
.venv/bin/python evaluate.py --checkpoint checkpoints_v13_heavy_ws/best_swin3d.pt --v6-buckets --samples 128 --ftg-mode ftg_only --ftg-height-m 80 --ftg-noise-e 3.0
.venv/bin/python evaluate.py --checkpoint checkpoints_v13_heavy_ws/best_swin3d.pt --v6-buckets --samples 128 --ftg-mode joint --ftg-height-m 80 --ftg-noise-e 3.0

# 5. Export 13-channel ONNX models (runs ORT CPU, CoreML MLProgram ANE, and MPS FP16 all-modality checks)
.venv/bin/python export_onnx.py --checkpoint checkpoints_v13_heavy_fgn/best_swin3d.pt --output models/inv_swin3d_v13.onnx
.venv/bin/python export_onnx.py --checkpoint checkpoints_v13_heavy_fgn/best_swin3d.pt --output models/inv_swin3d_v13_fgn.onnx --fgn-input

# 6. Ground-only gz variant (v13_ground, 6-ch C++ drop-in, strict [0.30-0.45m] tripod, zero flight-profile noise)
# 100% exact warm-start from pruned v12_heavy (~7.1 h for 60 epochs at 1.06 s/step on M4 MPS)
caffeinate -i .venv/bin/python -u train.py \
  --variant v13_ground --model-size heavy \
  --resume ./checkpoints_v12_heavy_fgn_pruned/last_swin3d.pt \
  --v12-physics-prob 0.5 \
  --ground-clearance-min 0.30 --ground-clearance-max 0.45 \
  --line-drift-prob 0.0 --no-flight-line-dropout --bouguer-err-prob 0.25 \
  --epochs 60 --steps 400 --batch-size 2 --grad-accum 4 --lr 8.0e-5 \
  --warmup-epochs 3 --curriculum-epochs 0 --dropout 0.05 \
  --lambda-keel 0.10 --grad-clip 1.5 --hard-prob 0.60 \
  --vol3d-stride 10 --save-dir ./checkpoints_v13_ground_heavy

# Equivalent shorthand using --variant v13 --ground-only (auto-promotes to 6-ch v13_ground):
# .venv/bin/python -u train.py --variant v13 --ground-only --model-size heavy ...

# Evaluate & export v13_ground (auto-detects ground-only buckets & 6-ch C++ ONNX drop-in)
.venv/bin/python evaluate.py --checkpoint checkpoints_v13_ground_heavy/best_swin3d.pt --v6-buckets --samples 128
.venv/bin/python export_onnx.py --checkpoint checkpoints_v13_ground_heavy/best_swin3d.pt --output models/inv_swin3d.onnx
```
