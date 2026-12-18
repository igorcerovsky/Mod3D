# `.inv/python/models` — Exported ONNX Model Archive

Pre-trained, verified ONNX (opset 17) neural prior models for Mod3D's 3D gravity inversion engine (`inv::NeuralPriorInference`). Each `v11.1` release model is accompanied by a full machine-readable JSON model card (`*.json`) containing SHA-256 checksums, architecture configuration, multi-stage training lineage, CoreML MLProgram verification stats, and stratified evaluation metrics.

---

## Model Catalog

| Model File | Variant / Mode | Size | Params | Inputs | Outputs | Recommended Use |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| **`inv_v14_ground_heavy.onnx`** ([metadata](inv_v14_ground_heavy.json)) | `v14 ground heavy` (2-input deterministic `z=0` + geological prior) | `46.9 MB` | `10.05 M` | `observation_field (1,6,64,64)`, `prior_vec (1,7)` | `density_volume (1,1,32,64,64)`, `log_var_volume (1,1,32,64,64)` | **Flagship surface-$g_z$ model with optional geological prior** (all-zero `prior_vec` = blind `auto`; supports 13 presets + custom density bounds & style) |
| **`inv_v14_ground_heavy_fgn.onnx`** ([metadata](inv_v14_ground_heavy_fgn.json)) | `v14 ground heavy` (3-input FGN posterior ensemble + geological prior) | `47.1 MB` | `10.05 M` | `observation_field (1,6,64,64)`, `z_noise (1,32)`, `prior_vec (1,7)` | `density_volume`, `log_var_volume` | **Flagship probabilistic surface-$g_z$ posterior + prior** (`z=0` matches 2-input; `z ~ N(0,I)` yields sharp halo-free realizations + empirical ensemble uncertainty) |
| **`inv_v14_ground_heavy_blind.onnx`** ([metadata](inv_v14_ground_heavy_blind.json)) | `v14 ground heavy` (1-input blind drop-in) | `46.9 MB` | `10.05 M` | `observation_field (1,6,64,64)` | `density_volume`, `log_var_volume` | **Zero-code C++ drop-in for ground-$g_z$** (identical 1-input contract to `v11.1`, 3.6 MB smaller via Option-B pruning) |
| **`inv_v11_1_heavy.onnx`** ([metadata](inv_v11_1_heavy.json)) | `v11.1 heavy` (1-input deterministic `z=0`, ground + airborne) | `50.5 MB` | `9.85 M` | `observation_field (1,6,64,64)` | `density_volume (1,1,32,64,64)`, `log_var_volume (1,1,32,64,64)` | **Mixed ground + airborne relief-drape prior** |
| **`inv_v11_1_heavy_fgn.onnx`** ([metadata](inv_v11_1_heavy_fgn.json)) | `v11.1 heavy` (2-input FGN posterior ensemble, ground + airborne) | `50.7 MB` | `9.85 M` | `observation_field (1,6,64,64)`, `z_noise (1,32)` | `density_volume`, `log_var_volume` | **Mixed ground + airborne probabilistic posterior** |
| `inv_swin3d.onnx` | Legacy baseline | `16.7 MB` | — | Legacy contract | `density_volume` (+ `log_var_volume`) | Legacy compatibility |
| `inv_swin3d_v3.onnx` | Legacy `v3` ground-only | `10.5 MB` | — | `(1,2,64,64)` | `density_volume` | Legacy `v3` compatibility |

### Checksums (SHA-256)
- `inv_v14_ground_heavy.onnx`: `6cf3616e89ea4da1153c24617a91be2a5ca1521ed0f02e4f99b640ae96a23cd5`
- `inv_v14_ground_heavy_fgn.onnx`: `195d1217b05539ae9bead4eb0d21ec958a63f34878de5c7f913630ffeb778063`
- `inv_v14_ground_heavy_blind.onnx`: `f0b429780fee8e7dfbb2f4112f08fbd3647a1a7a893926460866284c0312131d`
- `inv_v11_1_heavy.onnx`: `c25914f6b75c8c6e09d3fd200606928ae666dbbcb8048a6fa4e29659792a106c`
- `inv_v11_1_heavy_fgn.onnx`: `91dd2033fcf038a25acda452354aeac85ceac4da69bcf74da28450f93e744d31`

---

## `v14 ground heavy` Architecture, Training Lineage & Verification

All three `v14` artifacts are exported from `checkpoints_v14_ground_heavy_fgn/best_swin3d.pt` (Ep 152), built on the Option-B pruned, Tier-A cached 6-channel ground-$g_z$ backbone (`10.05 M` params, `ch_vox=48`) plus a factorized 7-float geological prior conditioning branch (`prior_mlp` + `prior_cls_bias`):

1. **Stage 1 — `v13_ground_heavy` (`129 ep`)**: Option-B pruned 6-ch ground-only $g_z$ (`val=1.0425`, `IoU=0.6049`).
2. **Stage 2 — `v14` Phase-1 Warm-Start (`Ep 1..60`)**: Zero-initialized `prior_mlp` + `prior_cls_bias` with exact `0.00e+00` Epoch-0 parity (`Ep 59` blind `val=1.0390`, `IoU=0.6085`).
3. **Stage 3 — `v14` Phase-1 Continuation (`Ep 61..120`, `--prior-lr-mult 5.0`, `--lambda-prior-bounds 0.40`)**: `Ep 120` `val=1.0367` (`priorL=1.0359`, `pIoU=0.6093`, `pDz=33.9 m`, `misfit=0.0611`).
4. **Stage 4 — `v14` FGN Phase-2 Fair-CRPS (`Ep 121..152`, `K=4`, `crps=2.2`, `fgnLR=3.5x`, `priorLR=3.0x`)**: `Ep 152` all-time best `val=0.7759` (**blind `0.7779` / prior `0.7740`** vs. `v13` FGN `0.7817`), `IoU` **0.6057 blind / 0.6091 prior** (`+0.0085` vs. `v13`), `|dz|` **35.9 m / 34.9 m**, `misfit=0.0594`, `crps=0.0707`, `spread=0.0277`, `halo=0.0000` (`member_halo=0.0000`).

### `v14` Runtime Verification
- **ONNX Runtime CPU (`opset 17`)**: max rel diff `6.77e-6..7.71e-6` (`density`), `1.67e-6..1.97e-6` (`log_var`).
- **Apple CoreML (`MLProgram`, static shapes)**: `97.7%` graph offload (`3701/3789`, `3728/3816`, `3691/3779` nodes across `30` partitions), global RMSE `2.63e-4..3.67e-4` (`density`), `1.70e-4..2.52e-4` (`log_var`).
- **Apple MPS FP16 Safety**: `NaN = 0` across `clearance = [0.007, 4.0, 8.0]`.

---

## `v11.1 heavy` Architecture & Training Lineage

Both `inv_v11_1_heavy.onnx` and `inv_v11_1_heavy_fgn.onnx` are exported from the unified flagship checkpoint `checkpoints_v11_1_heavy_fgn2/best_swin3d.pt` (Ep 61), trained in pure FP32 on Apple Silicon M4 (32 GB Unified Memory) across four clean stages:

1. **Stage 1 — `v11 heavy` Phase 1 (`200 ep`)**: Swin-V2 Res-Post-Norm + Scaled Cosine Attention + `AdaLN`, 2D-DCT harmonic depth continuation, Perceiver 2D→3D Green's lifter, Stage-1 Vertical CLA + 2-step Primal-Dual Nagy-prism feedback (`val_loss = 1.0886`, `IoU = 0.5842`, `|dz| = 43.7 m`, `misfit = 0.0625`).
2. **Stage 2 — `v11.1 heavy` Phase 1 Warm-Start (`60 ep`, `4 ep` backbone freeze)**: Replaced unconstrained CNN `pre_denoiser` with **Option C `EquivalentLayerDenoiser2D`** (4-step FISTA multigrid Nagy-prism solver with affine trend preservation and conservative prox), plus `s_eff` ramp-invariant conditioning, fine-band DCT cosine edge taper, and zero-init Stage-1 XY window attention (`val_loss = 1.0760`, `IoU = 0.5898`, `|dz| = 41.4 m`). End-to-end Option C vs. `v11` CNN denoiser: **`1VoxRej 97.5% vs. 59.0%`**, **`LowKLeak 0.0193 vs. 0.0409` (`-53%`)**, `B1_RMSE 0.0219 vs. 0.0491`.
3. **Stage 3 — `+30 ep` Warm-Restart & Controlled `--use-l2-bp` Ablation (`best Ep 22`)**: Reached `val_loss = 1.0685`, `IoU = 0.5929` (standalone `0.5917`). Causal channel zero-out proved the damped Li & Oldenburg $L_2$ channel contributed `ΔIoU ≤ +0.00002` (`< 2%` RMS, `l2_gamma = 0.6475`); slicing out the unused 3rd channel produced `checkpoints_v11_1_heavy_p1_clean/best_swin3d.pt` (`5.42e-4` parity, zero L2 runtime overhead).
4. **Stage 4 — Calibrated Phase-2 FGN Fair-CRPS (`39 ep`, `Ep 23..61`)**: Resumed from `p1_clean` with `fgn-k=4`, `--lambda-crps 2.2`, `--crps-sup-scale 0.35`, `--member-target-scale 0.15`, `--fgn-lr-mult 5.0` (`6e-5` backbone / `3e-4` `fgn_*`), and `--ema-decay 0.993`. Improved **both** deterministic `K=1` accuracy and calibrated `K=8` posterior uncertainty simultaneously (`EMA/raw = 0.98–0.99`).

---

## Standalone Benchmark Results (`evaluate.py --v6-buckets --samples 128 --seed 12345`)

### Standard `--v6-buckets` (`GC / HL / Air / MA`)
| Mode | Mean `IoU` (`GC / HL / Air / MA`) | Mean `|dz|` | `misfit` | `keel` | `sprd` | `fair_crps` | `spD3` | `cov1` | `aurc` | `mHalo` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`inv_v11_1_heavy.onnx` (`K=1`, `log_var`)** | **`0.5952`** (`593/650/616/522`) | **`34.6 m`** | `0.0593` | **`0.672`** | — | — | `0.723` (`lv`) | **`0.661`** | **`0.0017`** | **`0.00005`** |
| **`inv_v11_1_heavy_fgn.onnx` (`K=8`, empirical)** | **`0.5928`** (`587/650/612/522`) | `35.9 m` | `0.0594` | `0.653` | **`0.0316`** | **`0.0709`** | **`0.623`** (`ens`) | **`0.294`** | **`0.0053`** | **`0.00005`** |

### Hard `--v10-physics` (`salt_dome`, quadratic bowl drift, correlated noise)
| Mode | Mean `IoU` (`GC / HL / Air / MA`) | Mean `|dz|` | `misfit` | `keel` | `sprd` | `fair_crps` | `spD3` | `cov1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`inv_v11_1_heavy.onnx` (`K=1`, `log_var`)** | **`0.5519`** (`525/619/580/484`) | `47.0 m` | `0.0842` | **`0.654`** | — | — | `0.735` (`lv`) | **`0.601`** |
| **`inv_v11_1_heavy_fgn.onnx` (`K=8`, empirical)** | `0.5504` (`523/621/576/481`) | **`46.8 m`** | **`0.0829`** | `0.641` | **`0.0261`** | **`0.0792`** | **`0.564`** (`ens`) | **`0.219`** |

---

## Runtime Verification

- **ONNX Runtime CPU (`opset 17`)**: `inv_v11_1_heavy.onnx` max rel diff `4.03e-6` (`density`) / `1.43e-6` (`log_var`); `inv_v11_1_heavy_fgn.onnx` `5.44e-6` / `1.55e-6`.
- **Apple CoreML Execution Provider (`MLProgram`, `MLComputeUnits=ALL`, static shapes)**: `98.2%` graph offload (`3593/3658` and `3613/3678` nodes across `25` partitions), global RMSE `3.01e-4` / `3.19e-4` (`density`) and `2.35e-4` / `2.48e-4` (`log_var`).
- **Apple MPS FP16 Safety**: `NaN = 0` across `clearance = [0.007, 4.0, 8.0]`.
