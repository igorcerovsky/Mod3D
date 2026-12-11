# `.inv` v12 Heavy Training Review (`checkpoints_v12_heavy_ws`)

**Date**: 2026-12-11  
**Branch**: `feature/v12` (commit `090fb00`)  
**Primary Checkpoint**: `.inv/python/checkpoints_v12_heavy_ws/last_swin3d.pt` (Epoch 120; `best_swin3d.pt` = Epoch 108)  
**Comparison Baselines**: `v11.1_p1_clean` (Phase-1 parent), `v11.1_fgn2` (flagship `inv_v11_1_heavy.onnx`, K = 1), and from-scratch `v12_heavy` (`checkpoints_v12_heavy`, Epoch 252)

---

## Executive Verdict

**Clear Win — Ready for Phase-2 FGN Fine-Tuning.**

Warm-starting `v12_heavy` (10.65 M params) from `v11.1_p1_clean` via block-triangular channel isolation (`load_v11_to_v12_warmstart`, transferring 99.2% of parameters with zero dead channels) and softened resolvability pruning (`--v12-physics-prob 0.5`) conclusively proves that the v12 additions bring real, consistent gains over `v11.1_heavy`:

- **First model to cross 0.600 3D volumetric IoU** on standard 128-sample `--v6-buckets` (**0.6003** vs. `v11.1_p1_clean` 0.5917 and flagship `v11.1_fgn2` 0.5952).
- **Beats `v11.1_heavy` across all three evaluation regimes** (`--v6-buckets`, hard `--v10-physics`, and resolvable `--v12-physics`) in IoU, depth centroid error |dz|, gravity data misfit (−5.2% to −12.1%), amplitude recovery (+0.018 to +0.021), keel mass recovery (+0.020 to +0.025), far-field false positive suppression (20× lower on `--v12-physics`), and uncertainty ranking (`unc_spearman_d3`).
- **Sweeps 8 / 8 clean geological showcase categories** (+0.0388 mean IoU over `v11.1_fgn2`) and wins **14 / 16** matched `vol3d` scenes overall (+0.0318 mean IoU).
- **Passes all runtime deployment gates** (62.7 MB opset-17 ONNX, 4.41e-6 ORT CPU diff, **97.7%** Apple CoreML `MLProgram` ANE offload with 2.01e-4 density RMSE, and NaN = 0 on Apple MPS FP16).

**Checkpoint choice (`last_swin3d.pt` Ep 120 over `best_swin3d.pt` Ep 108)**: Although Ep 108 had a 0.0008 lower raw `val_loss` (1.0596 vs. 1.0604), Ep 120 achieved higher `selection_score` (0.6012 vs. 0.5984), tighter signed depth bias (−0.9 m vs. −2.6 m), higher `amp_ratio` / `keel_mass_ratio`, and **beat Ep 108 on all three standalone 128-sample benchmarks**. Advance `last_swin3d.pt` (Ep 120) to Phase-2 FGN.

---

## 1. Training Trajectory & Stability (Ep 1–120)

Warm-started from `checkpoints_v11_1_heavy_p1_clean/best_swin3d.pt` with `--freeze-backbone-epochs 4`, `--v12-physics-prob 0.5`, `--clean-pair-frac 0.25`, `--max-nuisance-rms 0.22`, `--lr 1.2e-4`, `--epochs 80` (extended seamlessly at Ep 62 → `--total-epochs 120` after a power interruption).

| Ep | Train Loss | Val Loss | Gap | Sel Score | Val IoU | GC | HL | Air | MA | \|dz\| | Signed dz | Misfit | Amp | Keel | spD3 | Halo Opp |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.9058 | 1.3153 | −0.591 | 0.5042 | 0.5635 | .470 | .657 | .567 | .561 | 42.4 m | −1.8 m | 0.1339 | .694 | .647 | .695 | 0.00694 |
| 2 | 1.1818 | 1.1501 | −0.032 | 0.5512 | 0.5758 | .505 | .659 | .562 | .561 | 43.2 m | −2.9 m | 0.0828 | .705 | .653 | .755 | 0.00045 |
| 4 | 1.1472 | 1.1214 | −0.026 | 0.5425 | 0.5762 | .503 | .660 | .566 | .560 | 45.4 m | −4.8 m | 0.0788 | .702 | .648 | .736 | 0.00012 |
| 5\* | 1.1354 | 1.1098 | −0.026 | 0.5462 | 0.5781 | .511 | .658 | .572 | .554 | 46.4 m | −7.2 m | 0.0745 | .701 | .641 | .747 | 0.00018 |
| 20 | 1.0916 | 1.0786 | −0.013 | 0.5574 | 0.5826 | .509 | .667 | .574 | .565 | 44.0 m | −5.9 m | 0.0591 | .703 | .645 | .758 | 0.00013 |
| 40 | 1.0702 | 1.0661 | −0.004 | 0.5843 | 0.5869 | .515 | .670 | .570 | .577 | 41.6 m | −1.9 m | 0.0572 | .716 | .664 | .765 | 0.00032 |
| 58 | 1.0487 | 1.0614 | +0.013 | 0.5949 | 0.5912 | .521 | .674 | .574 | .580 | 41.5 m | −3.1 m | 0.0566 | .717 | .663 | .767 | 0.00061 |
| 62† | 1.0442 | 1.0660 | +0.022 | 0.5955 | 0.5906 | .519 | .673 | .576 | .580 | 41.5 m | −3.0 m | 0.0561 | .719 | .666 | .769 | 0.00099 |
| 70 | 1.0576 | 1.0750 | +0.017 | 0.5841 | 0.5884 | .514 | .674 | .573 | .578 | 42.1 m | −3.4 m | 0.0565 | .715 | .663 | .767 | 0.00147 |
| 91 | 1.0652 | 1.0617 | −0.004 | **0.6052** | 0.5931 | .524 | .674 | .575 | .583 | 41.2 m | −4.2 m | 0.0557 | .722 | .669 | .771 | 0.00102 |
| **108** | 1.0389 | **1.0596** | +0.021 | 0.5984 | 0.5931 | .520 | .678 | .576 | .583 | 41.5 m | −2.6 m | 0.0542 | .719 | .666 | .769 | 0.00113 |
| **120** | 1.0613 | 1.0604 | −0.001 | 0.6012 | 0.5931 | .521 | .677 | .576 | .583 | 41.8 m | **−0.9 m** | **0.0538** | **.722** | **.673** | .769 | 0.00110 |

*\*Ep 5: full backbone unfrozen (9.01 M + 1.63 M). †Ep 62 → 63: resumed from `last_swin3d.pt` with `--total-epochs 120` (LR stepped 1.79e-5 → 6.12e-5 and annealed smoothly to 2.40e-6 at Ep 120).*

**Observations**:
- **Zero warm-start shock**: Starting Ep 1 at IoU = 0.5635 (vs. 0.0846 from scratch) and hitting 0.5758 by Ep 2 saved ~250+ epochs of M4 compute.
- **Tight convergence**: Final 20 epochs (Ep 101–120) settled cleanly (`val_loss` std = 0.0005, IoU 0.5924–0.5933, train–val gap near 0).
- **Halo watch item**: In-training `val_halo_opp` drifted from 0.00013 (Ep 20) to 0.00110 (Ep 120) on `seed=2024`, but stayed at **0.00008** on 128-sample standalone `--v6-buckets` (0.0000 on GC, HL, and all 16 `vol3d` scenes).

---

## 2. Standalone Benchmarks (`evaluate.py --samples 128 --seed 12345 --fgn-k 1`)

### A. Standard `--v6-buckets` (GC / HL / Air / MA)

| Model | Mean IoU (GC / HL / Air / MA) | Mean \|dz\| | Misfit | Amp | Keel | spD3 | Halo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v12_heavy_ws` Ep 120 (`last`)** | **0.6003** (.603 / .658 / .609 / .531) | **33.7 m** | 0.0560 | **0.722** | **0.673** | 0.744 | 0.00008 |
| **`v12_heavy_ws` Ep 108 (`best`)** | 0.5996 (.604 / .656 / .606 / .533) | **33.7 m** | **0.0555** | 0.718 | 0.666 | 0.746 | 0.00013 |
| `v11.1_fgn2` (flagship K = 1) | 0.5952 (.593 / .650 / .616 / .522) | 34.6 m | 0.0593 | — | 0.672 | 0.723 | 0.00005 |
| `v11.1_p1_clean` (Phase-1 parent) | 0.5917 (.590 / .645 / .606 / .526) | 35.7 m | 0.0591 | 0.701 | 0.648 | 0.738 | 0.00008 |
| `v12_heavy` (from-scratch Ep 252) | 0.5710 (.580 / .621 / .576 / .507) | 42.5 m | 0.0626 | 0.684 | 0.629 | **0.751** | 0.00013 |

### B. Hard `--v6-buckets --v10-physics` (salt domes, quadratic bowl drift, correlated noise)

| Model | Mean IoU (GC / HL / Air / MA) | Mean \|dz\| | Misfit | Amp | Keel | spD3 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v12_heavy_ws` Ep 120 (`last`)** | **0.5559** (.528 / .620 / .589 / .486) | **44.9 m** | **0.0764** | **0.689** | **0.659** | **0.761** |
| **`v12_heavy_ws` Ep 108 (`best`)** | 0.5549 (.525 / .619 / .589 / .486) | 45.3 m | **0.0763** | 0.686 | 0.651 | 0.760 |
| `v11.1_fgn2` (flagship K = 1) | 0.5519 (.525 / .619 / .580 / .484) | 47.0 m | 0.0842 | — | 0.654 | 0.735 |
| `v11.1_p1_clean` (Phase-1 parent) | 0.5512 (.517 / .620 / .585 / .483) | 46.7 m | 0.0848 | 0.671 | 0.639 | 0.745 |
| `v12_heavy` (from-scratch Ep 252) | 0.5223 (.491 / .602 / .530 / .466) | 63.3 m | 0.0878 | 0.648 | 0.614 | 0.757 |

### C. Resolvable `--v6-buckets --v12-physics`

| Model | Mean IoU (GC / HL / Air / MA) | Mean \|dz\| | Misfit | Far FP | spD3 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`v12_heavy_ws` Ep 120 (`last`)** | **0.5962** (.600 / .642 / .628 / .515) | **35.1 m** | **0.0693** | **0.0003** | **0.776** |
| **`v12_heavy_ws` Ep 108 (`best`)** | 0.5946 (.598 / .640 / .626 / .514) | 35.5 m | **0.0693** | 0.0004 | 0.775 |
| `v11.1_fgn2` (flagship K = 1) | 0.5839 (.583 / .637 / .606 / .510) | 38.9 m | 0.0788 | 0.0067 | 0.752 |
| `v12_heavy` (from-scratch Ep 252) | 0.5716 (.584 / .620 / .583 / .498) | 42.0 m | 0.0767 | 0.0006 | 0.772 |

---

## 3. Per-Scene 3D IoU Across 16 Matched `vol3d` Scenes

Evaluated on the identical ground-truth volumes stored in `vol3d_meta.json` (0–7 noisy validation scenes, 8–15 clean geological category showcase scenes):

| # / Scene | `v11.1_p1` | `v11.1_fgn2` | `v12_scratch` | **`v12_heavy_ws`** | Δ (ws − fgn2) | Amp (fgn2 → ws) |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| 00 Ground | 0.749 | 0.723 | 0.768 | **0.780** | +0.057 | 0.887 → 0.911 |
| 01 Ground | **0.589** | 0.582 | 0.498 | 0.536 | −0.046 | 0.704 → 0.716 |
| 02 Ground | **0.581** | 0.561 | 0.521 | 0.542 | −0.019 | 0.685 → 0.782 |
| 03 Ground | 0.341 | 0.312 | 0.339 | **0.356** | +0.044 | 0.407 → 0.475 |
| 04 HardLarge | **0.512** | 0.452 | 0.510 | 0.490 | +0.038 | 0.751 → 0.733 |
| 05 HardLarge | 0.676 | 0.654 | 0.684 | **0.692** | +0.039 | 0.860 → 0.861 |
| 06 HardLarge | **0.722** | 0.714 | 0.699 | 0.717 | +0.003 | 0.701 → 0.754 |
| 07 HardLarge | 0.509 | 0.483 | **0.569** | 0.567 | +0.084 | 0.608 → 0.672 |
| 08 Cavities | 0.413 | 0.437 | **0.462** | 0.447 | +0.010 | 0.607 → 0.622 |
| 09 Light / Coal | 0.357 | 0.359 | 0.349 | **0.381** | +0.022 | 0.444 → 0.488 |
| 10 Tight Cluster | 0.291 | 0.286 | **0.332** | 0.308 | +0.023 | 0.324 → 0.345 |
| 11 Mafic / Ore | 0.699 | 0.727 | 0.753 | **0.782** | +0.055 | 0.817 → 0.859 |
| 12 Large Composite | 0.521 | 0.534 | 0.412 | **0.539** | +0.005 | 0.915 → 0.931 |
| 13 Nested Halo | 0.519 | 0.451 | 0.542 | **0.545** | **+0.094** | 0.460 → 0.495 |
| 14 Abutting Contact | 0.380 | 0.402 | **0.430** | 0.416 | +0.014 | 0.522 → 0.551 |
| 15 Vertical Stack | 0.460 | 0.392 | 0.440 | **0.479** | **+0.087** | 0.556 → 0.618 |
| **Mean (16 scenes)** | 0.5199 | 0.5043 | 0.5193 | **0.5361** | **+0.0318** | 0.641 → 0.676 |
| **Mean (8 Noisy Val 0–7)** | 0.5848 | 0.5602 | 0.5737 | **0.5851** | **+0.0249** | — |
| **Mean (8 Clean Showcase 8–15)** | 0.4551 | 0.4484 | 0.4650 | **0.4872** | **+0.0388** | — |

Opposite-sign halo was **0.0000** across all 16 scenes for both `v11.1_fgn2` and `v12_heavy_ws`.

---

## 4. Causal Module Ablations & Learned Weight Forensics

Inference-time causal knockouts on 64-sample `--v6-buckets` (`last_swin3d.pt`) combined with weight-norm inspection:

| Configuration | IoU | ΔIoU | \|dz\| | Misfit | Amp | Keel | Learned Weight Evidence |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Full `v12_heavy_ws` (Ep 120)** | 0.6102 | +0.0000 | 32.0 m | **0.0532** | 0.720 | 0.666 | Baseline |
| − `amp_proj` OFF | 0.6101 | −0.0000 | 32.0 m | 0.0613 | 0.722 | 0.667 | `gate` = 0.576 (`logit` +0.307) — cuts misfit **−13.2%** |
| − widened `ch_vox[36:48]` OFF | 0.3211 | **−0.2890** | 50.4 m | 0.7786 | 0.163 | 0.134 | `proto_head` RMS 0.0542 vs. 0.0543 (**full parity**) |
| − Stage-2 PD2 OFF | 0.6107 | +0.0005 | 32.1 m | 0.0547 | 0.722 | 0.669 | `res_vox_gate2` = +0.049, `dec_vox_pd2.ls` = 0.025 (marginal) |
| − `deriv_stem` `[20:23]` OFF | 0.6108 | +0.0006 | 31.3 m | 0.0529 | 0.720 | 0.667 | `enc0[:, 20:23]` RMS 0.0032 vs. 0.1673 (**unused**) |

### Attribution Summary

1. **High-ROI v12 winners**:
   - **Widened `ch_vox` = 48 + block-triangular warm-start**: Zeroing `ch_vox[36:48]` drops IoU by −0.289, proving the block-triangular widening eliminated the 0 × 0 dead-channel trap and let the decoder actively distribute representations across all 48 channels.
   - **`PolarityAmplitudeProjector` (`amp_proj`)**: Delivers −13.2% gravity misfit improvement at inference for minimal cost and absorbs forward-fit pressure during training so the backbone recovers +0.021 amplitude and +0.025 keel mass.
   - **Extent-normalized per-unit IoU + Option-B 25% clean pairing + `--v12-physics-prob 0.5` + `MetricVerticalBiasMLP`** (mean RMS = 0.145): Drove the 8/8 clean-showcase sweep (+0.0388 IoU), 20× far-FP reduction, and airborne depth gains (−7.8 m on `--v12-physics`) without introducing the −35 m shallow bias seen when `--v12-physics-prob` was 1.0.
2. **Surgical pruning directly into Phase-2 FGN (`--no-deriv-stem --no-stage2-pd2`)**:
   - **`PotentialFieldDerivativeStem2D`** and **Stage-2 PD2** remained largely unused even after the 4-epoch unfrozen warmup head start (`enc0[:, 20:23]` RMS 0.0032 vs. 0.1674; PD2 gate +0.050, `ls` 0.025), confirming functional redundancy with `stem_v5 + dct_branch` and `Stage-2 PD1 + amp_proj`.
   - Zero-retraining surgical pruning (`load_v12_pruned_warmstart`) **improved IoU on all 12 / 12 buckets across all 3 128-sample benchmarks**: `--v6-buckets` 0.6003 → **0.6018** (`|dz|` 33.7 → **33.4 m**, `amp` 0.722 → **0.727**, `keel` 0.673 → **0.680**, misfit 0.0560 → 0.0572), `--v10-physics` 0.5559 → **0.5570**, and `--v12-physics` 0.5962 → **0.5972**.
   - Measured efficiency gains: **−17.6%** CoreML ANE latency (267.5 → **220.4 ms**, 35 → 31 partitions), **−19.6%** ORT CPU latency (640.8 → **515.3 ms**), **−16.5%** Phase-2 FGN MPS step time (2.254 → **1.882 s/micro-step**, −1.07 GB driver RAM), and **−4.89 MiB** raw ONNX size (62.70 → **57.81 MiB**), dropping further to **50.37 MiB** (smaller than `inv_v11_1_heavy.onnx`) with ONNX constant deduplication in `export_onnx.py`.

---

## 5. Noise-vs-Misfit Floor Diagnostics

Late-stage validation misfit edged down slowly from Ep 20 to Ep 120 (0.0603 → 0.0542, −10.1%) while `val_wloss_denoise` flatlined at 0.0149–0.0151 from Ep 30 onward. Per-scene correlation analysis across 256 validation scenes plus a controlled 0%–35% noise sweep on 32 fixed `ground_clean` scenes confirms this plateau is physically healthy:

- **Dominant driver is residual low-frequency (harmonic) nuisance after `dual_64`**: Spearman r = +0.593 (`--v6-buckets`, p = 1.6e-13) and r = +0.771 (`--v10-physics`, p = 1.8e-26). Mean `after_dual64` error (0.0495 on `v6`, 0.0667 on `v10`) accounts for 85–90% of final clean misfit (0.0546 / 0.0737), with `mis_vs_obs` matching input noise (0.127 vs. 0.121 on `v6`; 0.156 vs. 0.155 on `v10`) — confirming zero noise overfitting.
- **High-frequency white noise vs. smooth low-frequency harmonic nuisance**: On 32 identical clean scenes, 20% white noise barely moves clean misfit (0.0354 → 0.0411; `pre_denoiser` cuts 35% white noise down to 5.75%), whereas 20% smooth-LF nuisance (σ = 5 cells, mimicking host-rock clutter, off-grid exterior masses, and bowls) quadruples clean misfit (0.0354 → 0.1379) and drops IoU from 0.630 → 0.430.
- **Clean zero-noise floor (0.0354 after `amp_proj`, 0.0453 before)**: Reflects the 3D-geometry vs. data-fit loss balance (`val_wloss_data` = 4.1% vs. `val_wloss_sup` = 63.1% of total loss) plus ~1.5% mild denoiser peak smoothing. `amp_proj` reduces misfit cleanly across every noise tier from 0% clean (−21.9%) through 20–40% nuisance without overfitting.

---

## 6. Runtime Export & Hardware Verification (`export_onnx.py`)

Verified on `checkpoints_v12_heavy_ws/last_swin3d.pt` (1-input deterministic export):

| Target / Check | `v12_full` (raw) | `v12_pruned` (deduped) | `inv_v11_1_heavy.onnx` |
| :--- | :--- | :--- | :--- |
| **ONNX Opset-17 Size** | 62.7 MiB | **50.4 MiB** (57.8 MiB raw) | 50.5 MiB |
| **ONNX Runtime CPU Parity** | 4.41e-6 / 3.93e-6 | Verified (bit-identical dedup) | 4.03e-6 / 1.43e-6 |
| **ORT CPU Latency** | 640.8 ms | **515.3 ms** (−19.6%) | — |
| **Apple CoreML `MLProgram` Offload** | **97.7%** (4208 / 4306, 35 parts) | **97.7%** (3909 / 4001, **31 parts**) | 98.2% (3593 / 3658, 25 parts) |
| **CoreML Latency / Density RMSE** | 267.5 ms / **2.01e-4** | **220.4 ms** (−17.6%) | — / 3.01e-4 |
| **Apple MPS FP16 Safety** | **NaN = 0** (`clr` = [0.007, 4.0, 8.0]) | **NaN = 0** | NaN = 0 |

---

## 7. Recommended Next Stage: Pruned Phase-2 Calibrated FGN Fine-Tune

Launch pruned Phase-2 Fair-CRPS FGN fine-tuning directly from `checkpoints_v12_heavy_ws/last_swin3d.pt` (from `.inv/python/`):

```bash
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
```
