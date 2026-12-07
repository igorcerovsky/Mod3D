# `.inv/python/models` — Exported ONNX Model Archive

Pre-trained, verified ONNX (opset 17) neural prior models for Mod3D's 3D gravity inversion engine (`inv::NeuralPriorInference`). Each `v11.1` release model is accompanied by a full machine-readable JSON model card (`*.json`) containing SHA-256 checksums, architecture configuration, multi-stage training lineage, CoreML MLProgram verification stats, and stratified evaluation metrics.

---

## Model Catalog

| Model File | Variant / Mode | Size | Params | Inputs | Outputs | Recommended Use |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| **`inv_v11_1_heavy.onnx`** ([metadata](inv_v11_1_heavy.json)) | `v11.1 heavy` (1-input deterministic `z=0`) | `50.5 MB` | `9.85 M` | `observation_field (1,6,64,64)` | `density_volume (1,1,32,64,64)`, `log_var_volume (1,1,32,64,64)` | **Default drop-in C++ / CoreML prior** (highest deterministic IoU & depth accuracy + calibrated `log_var`) |
| **`inv_v11_1_heavy_fgn.onnx`** ([metadata](inv_v11_1_heavy_fgn.json)) | `v11.1 heavy` (2-input FGN posterior ensemble) | `50.7 MB` | `9.85 M` | `observation_field (1,6,64,64)`, `z_noise (1,32)` | `density_volume`, `log_var_volume` | **Probabilistic multi-draw posterior inversion** (`z=0` matches 1-input; `z ~ N(0,I)` yields sharp gravity-consistent realizations) |
| `inv_swin3d.onnx` | Legacy baseline | `16.7 MB` | — | Legacy contract | `density_volume` (+ `log_var_volume`) | Legacy compatibility |
| `inv_swin3d_v3.onnx` | Legacy `v3` ground-only | `10.5 MB` | — | `(1,2,64,64)` | `density_volume` | Legacy `v3` compatibility |

### Checksums (SHA-256)
- `inv_v11_1_heavy.onnx`: `c25914f6b75c8c6e09d3fd200606928ae666dbbcb8048a6fa4e29659792a106c`
- `inv_v11_1_heavy_fgn.onnx`: `91dd2033fcf038a25acda452354aeac85ceac4da69bcf74da28450f93e744d31`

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
