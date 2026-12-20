# `.inv/polyhedral` — `pN` Polyhedral Neural Amoeba Inversion

A new **polyhedral (`p`-type)** 3D potential-field inversion paradigm designed natively around Mod3D's analytical polyhedral modeling engine (`pfld::Facet`, Pohanka 1988/1998).

---

## 1. Motivation: From Voxel Grids (`vN`) to Evolving Polyhedra (`pN`)

Voxel neural networks (`v1`–`v14`) predict **131,072 continuous density values** (`64 × 64 × 32`) to describe scenes that typically contain **1–6 discrete geological bodies**. Most of the network's capacity and loss engineering (`keel`, `coherence`, `halo`, `edt`, `gap_leak`, `cls`) is spent coercing a blurry 3D voxel cloud into sharp, piecewise-constant bodies — and the output still requires marching-cubes post-processing to become editable in Mod3D.

The **`pN` paradigm** aligns the neural representation directly with **Mod3D-native watertight polyhedra** evolved through **differentiable analytical Pohanka facet physics**:

| Property | Voxel Paradigm (`v1`–`v14`) | Polyhedral Paradigm (`pN`) |
|---|---|---|
| Representation | `64 × 64 × 32` voxel grid (131,072 DOFs) | $K \le 4\text{–}6$ watertight stacked-section polyhedra (~70–90 DOFs / body) |
| Boundaries & density | Soft transitions, interior amplitude fadeout, possible halos | Crisp analytical facets, constant $\Delta\rho_k$ per body, zero halos by construction |
| Forward physics | Regular-grid Nagy FFT prisms (`50 m` voxels) | Exact analytical Pohanka (1988) facets at arbitrary `(x, y, z)` stations |
| Scale & stations | Fixed grid resolution, requires 2D gridding | Naturally scale-invariant (5 m cavity to 5 km pluton), supports scattered stations |
| Mod3D workflow | Opaque voxel volume (needs iso-surfacing) | Directly editable Mod3D sections + instant C++ `pfld` analytical vertex polish |

---

## 2. Method Description

### 2.1 Differentiable Analytical Pohanka Forward Operator (`pohanka_torch.py`)

Mod3D's C++ engine (`pfld/include/pfld/facet.hpp`, `Facet::FldVlado`) evaluates the exact singularity-free closed-form gravity of any planar polygonal facet from its outward unit normal $\mathbf{n}$ and edge frames $(\mathbf{m}_i, \mathbf{n}_i, d_i)$:

$$g_z(\mathbf{r}) = -G\,\Delta\rho \sum_{f=1}^{F} n_{f,z} \sum_{e=1}^{3} \Big[\, w_e \Big(\operatorname{sign}(v_e)\ln\frac{V_e + |v_e|}{W_e} - \operatorname{sign}(u_e)\ln\frac{U_e + |u_e|}{W_e}\Big) - 2z_f \arctan\frac{2 w_e d_e}{(T_e + d_e)|T_e - d_e| + 2 T_e z_f} \,\Big]$$

where $z_f = |\mathbf{n}_f \cdot (\mathbf{p}_0 - \mathbf{r})|$, $u_e = \mathbf{m}_e \cdot (\mathbf{p}_e - \mathbf{r})$, $v_e = u_e + d_e$, $w_e = \mathbf{n}_e \cdot (\mathbf{p}_e - \mathbf{r})$, $W_e = \sqrt{w_e^2 + z_f^2}$, $U_e = \sqrt{u_e^2 + W_e^2}$, $V_e = \sqrt{v_e^2 + W_e^2}$, and $T_e = U_e + V_e$.

To make this **exact to machine precision in FP64** AND **$C^\infty$-smooth and numerically stable for PyTorch autograd in FP32 (Apple Silicon MPS)**, `pohanka_torch.py` uses three exact algebraic reformulations:

1. **Smooth inverse hyperbolic sine** (eliminates discontinuous `sign`/`abs` kinks at $u_e = 0, v_e = 0$):
   $$\operatorname{sign}(v)\ln\!\left(\frac{\sqrt{v^2 + W^2} + |v|}{W}\right) \equiv \operatorname{asinh}\!\left(\frac{v}{W}\right)$$
2. **Cancellation-free $\arctan$ denominator** (using $(U + V)^2 - d^2 = 2(UV + uv + W^2)$ and rationalizing $UV + uv$ when $uv < 0$):
   $$UV + uv = \begin{cases} UV + uv & \text{if } uv \ge 0 \\ \dfrac{W^2(u^2 + v^2 + W^2)}{UV - uv} & \text{if } uv < 0 \end{cases}$$
   Every term in both numerator and denominator is strictly positive, preventing FP32 catastrophic cancellation near collinear edges.
3. **Smooth unsigned plane distance**: $z_f = \sqrt{(\mathbf{n}_f \cdot (\mathbf{p}_0 - \mathbf{r}))^2 + \varepsilon^2}$ with $\varepsilon = 10^{-12}$ (FP64) / $10^{-5}$ (FP32).

Signed mesh volume and exact 3D centroid are evaluated analytically via the divergence theorem (`mesh_volume_and_centroid`), confirming positive outward-normal winding ($V > 0$).

---

### 2.2 Mod3D-Native Stacked-Section Amoeba Parameterization (`amoeba.py`)

Unconstrained 3D vertex meshes easily self-intersect or flip triangle normals (which inverts the sign of Pohanka's integral). Instead, each body $k$ is parameterized as a **Mod3D-native stacked cross-section polyhedron** that is **guaranteed watertight, outward-normal, and non-self-intersecting** (every cross-section between two slices is a star-shaped polygon around the interpolated centre). Two parameterizations share this topology:

- **Phase 0 — `StackedPolygonAmoeba`** (single body, direct autograd fitting): softplus-based depths and radii, $H = 4$ harmonics, terrain checked at the top-slice centre. Described by the formulas below.
- **Phase 1 — batched functional API** (`AmoebaConfig`, `AmoebaState`, `decode_amoeba_batch`; used by `p1`): every quantity is **bounded** so the network can never produce degenerate geometry:
  - centre: $c = m + (L - 2m)\,\sigma(\tilde c)$ with a 4% margin; slice drift $4.5\tanh(\delta/4.5)$ (±450 m), zero-meaned across slices;
  - top depth: $z_0 = z_{\text{terr}}(c_0) + c_{\min} + \text{span}\cdot\sigma(\tilde z_0)$; slice thickness $\Delta z \in [20, 320]$ m via sigmoid, rescaled to stay above $z_{\text{floor}}$;
  - radii: $r_s(\theta_m) = r_{\min} + (r_{\max} - r_{\min})\,\sigma(\cdot)$ with $r \in [20, 950]$ m and $H = 3$ harmonics;
  - **per-vertex terrain & floor clearance**: after decoding, the body is shifted down rigidly by $\operatorname{relu}\big(\max_v (z_{\text{terr}}(x_v, y_v) + c_{\min} - z_v)\big)$ and softly re-clamped to $z_{\text{floor}}$, so every ring vertex stays at least $c_{\min}$ = 8 m below ground and $\le 1600$ m;
  - density $\tanh$-bounded in $[-2.67, 1.85]$ g/cm³, existence $p_k = \sigma(\text{logit})$.

Phase-0 details:

- **Topology**: $S$ horizontal polygon slices (default $S = 6$) × $M$ angular vertices per slice (default $M = 12$) + top and bottom cap centers:
  - Vertices: $V = S M + 2$ (`74` vertices for $S=6, M=12$)
  - Oriented triangular facets: $F = 2 S M$ (`144` triangles; every undirected edge shared by exactly 2 oppositely oriented half-edges)
- **Constrained smooth parameters** (scaled in 100 m units for well-conditioned gradients):
  - **Terrain-clamped monotonic depths**: $z_0 = z_{\text{terr}}(cx_0, cy_0) + c_{\min} + \operatorname{softplus}(\tilde{z}_0)$ and $z_s = z_0 + \sum_{j=1}^{s} (\Delta z_{\min} + \operatorname{softplus}(\Delta\tilde{z}_j))$, guaranteeing $z_{\text{terr}} < z_0 < z_1 < \dots < z_{S-1} \le z_{\text{floor}}$.
  - **Drifting slice centerlines**: $(cx_s, cy_s) = (cx, cy) + \delta_{s}$ (zero-mean drift $\delta_s$), enabling **dipping dikes, tilted intrusions, curved roots, and overhanging/mushrooming salt domes**.
  - **Smooth Fourier radial contours**:
    $$r_s(\theta_m) = r_{\min} + \operatorname{softplus}\!\left(a_{s,0} + \sum_{h=1}^{H}\big(a_{s,h}\cos(h\theta_m) + b_{s,h}\sin(h\theta_m)\big)\right)$$
    ($H = 4$ harmonics by default), producing smooth, strictly positive ($r_s > r_{\min}$) geological cross-sections without spiky artifacts.
  - **Bounded constant density contrast**: $\Delta\rho_k = \rho_{\text{mid}} + \rho_{\text{half}}\tanh(\tilde{\rho}_k) \in [\rho_{\min}, \rho_{\max}]$ (or fixed when a known density prior such as `-2.67 g/cm^3` air cavity is supplied).
- **Geological smoothness prior** (`smoothness_loss`): penalizes $h^2$-weighted high-frequency angular harmonics, slice-to-slice second-order radius curvature, and sharp centerline kinks.
- **Voxel rasterizer** (`rasterize_amoeba_grid`): exact slice-interpolated polar containment onto `(nz, nx, ny)` purely for apples-to-apples 3D IoU / BL1 benchmarking against `v14`.

---

### 2.3 The Closed-Loop Neural Amoeba Architecture (`p1`, `model_p1.py`)

```mermaid
flowchart LR
    OBS["Surface Gravity gz + Terrain + Optional Prior"] --> ENC["Scale-Invariant 2D ResNet-FPN + Salience Map"]
    ENC --> SEED["Step 0: Salience-NMS Compact Seeds (pos, compact r, rho, exist)"]
    SEED --> POH["Exact Analytical Pohanka gz"]
    POH --> RES["Live 2D Residual: gz_obs - gz_pred"]
    RES --> PROBE["Multi-Ring Perimeter & Center Probing (0.55r, 1.00r, 1.45r)"]
    PROBE --> EVOLVE["Shared AmoebaEvolutionBlock (t = 1..T): Grow / Shrink / Tilt / Density Updates"]
    EVOLVE -->|"Repeat T = 4 damped steps"| POH
    EVOLVE --> OUT["Mod3D Watertight Polyhedra + Optional Analytical Pohanka Polish"]
```

1. **Step 0 — Two-Stage Salience-NMS Compact Seed Placement (`SeedInitHead`)**:
   - A scale-invariant 2D gravity+terrain ResNet-FPN (`FieldEncoder2D`) produces full-resolution FPN features, coarse spatial tokens, and a physics-guided 2D anomaly salience map (`|gn| + grad_mag + learned CNN`).
   - Greedy spatial non-maximum suppression (`nms_radius = 420 m`) selects $K$ spatially separated candidate anomaly anchors — **eliminating DETR slot collapse by construction**.
   - Each anchor query coordinates with sibling slots via Transformer attention and drops a **compact circular/ellipsoidal initial seed** (`slice_drift_xy = 0`, higher harmonics $h \ge 1 = 0$, compact bounded radius `~75–205 m`), forcing the evolution loop to genuinely grow or shrink each amoeba to fit the gravity field.
   - Zero-initialized `prior_mlp` preserves exact blind parity (`0.00e+00`) when no `v14`-format 7-float geological prior is provided.
2. **Steps $t = 1 \dots T$ — Closed-Loop Grow/Shrink Amoeba Evolution (`AmoebaEvolutionBlock`)**:
   - At each step, exact analytical Pohanka $g_z$ evaluates the live 2D residual $r^{(t-1)} = (g_z^{\text{obs}} - \hat{g}_z^{(t-1)}) / s$.
   - Differentiable `F.grid_sample` (`sample_map_at_xy`, aligned with Mod3D's `(H=x, W=y)` convention) probes the residual at every slice center and **three concentric perimeter rings** (`0.55 r`, `1.00 r`, `1.45 r`) across all $M$ vertices.
   - Multiplying probed residuals by $\tanh(2.5\,\Delta\rho_k)$ converts both positive intrusions and negative cavities into a unified **sign-invariant grow/shrink force** (`> 0` pushes outward to grow, `< 0` pulls inward to shrink), projected directly onto the exact Fourier radial basis via the Moore–Penrose pseudoinverse.
   - 1D depth-slice residual convolutions, global residual cross-attention, and cross-body self-attention apply trust-region damped updates to center, dip drift, slice depths, Fourier radii, density, and existence logits.
3. **Optional Post-Inference Analytical Polish (`polish_amoeba_state`)**:
   - Runs 20–30 direct analytical Pohanka Adam steps on active predicted bodies to refine the field fit to ~1–3% relative misfit. Existence is binarized at p ≥ 0.5 first (`hard_gate=True`), so the polished field is exactly the field of the exported bodies.
4. **Training Objective (`losses_p1.py`)**:
   - Hungarian bipartite matching (`scipy.optimize.linear_sum_assignment`) on final step $T$, applied consistently across every step $t = 0 \dots T$.
   - Deep-supervised across all steps with geometrically increasing weights (`0.60^(T - t)`), combining exact analytical Pohanka data misfit (relative L2 + 0.35 L1), monotonic step-improvement margin (`lambda_mono`), matched 3D geometry (centroid, slice depths/XY, contour radii, log-volume), constant body density Smooth L1, existence BCE, CenterNet Gaussian heatmap salience BCE, geological smoothness, pairwise repulsion, and density prior bounds.
   - **Existence binarization**: during training the physics sees $\Delta\rho_k \cdot p_k$, but exported bodies are hard-gated at $p_k \ge 0.5$ with full density. A $p(1-p)$ penalty ramps in over the second half of the schedule (`--lambda-binary`, `--binary-ramp`), and validation reports `misfit_hard` (field of the hard-gated bodies), which is also what checkpoint selection uses.

---

## 3. Package Layout

- `pohanka_torch.py` — Differentiable PyTorch Pohanka (1988) triangle-mesh gravity (`pohanka_mesh_gz`, `pohanka_mesh_g`, `mesh_volume_and_centroid`).
- `amoeba.py` — `StackedPolygonAmoeba`, `MultiBodyAmoeba`, batched functional `AmoebaConfig` / `AmoebaState` / `decode_amoeba_batch` / `amoeba_batch_forward_gz` / `sample_map_at_xy`, voxel rasterizers, and `to_mod3d_dict()` Mod3D export.
- `dataset_p1.py` — Infinite on-the-fly multi-body polyhedral scene generator (`air_cavity`, `water_cavity`, `coal_light`, `sediment_basin`, `salt_dome`, `mafic_intrusion`, `dike_sill`, `ore_body`) with `v14`-difficulty hard structural regimes (`--hard-prob`: abutting contacts, fault splits, vertical stacks, nested core-in-host envelopes, salt dome + caprock/rim-syncline complexes, tight multi-body clusters, broad asymmetric basins/plutons), multi-scale terrain relief with regional slopes, and correlated 2D geological background clutter (`--clutter-prob`).
- `losses_p1.py` — Hungarian bipartite matching + multi-step deep-supervised `PolyhedralAmoebaLoss` with volume-aware pairwise repulsion (allowing concentric `nested_halo` cores while repelling duplicate clones).
- `model_p1.py` — `PolyhedralAmoebaNet` (`2.25M` params) and best-iterate noise-safe `polish_amoeba_state`.
- `dashboard_p1.py` — Interactive HTML5/WebGL2 `p1` training dashboard (`dashboard.html`) featuring a **native WebGL2 3D analytical polyhedral mesh renderer** (`Polyhedra` default with Blinn-Phong facet shading, Mod3D horizontal `Sections`, optional Pohanka `Facets` wireframe, auto-translucent nested shells, smooth hardware-rasterized terrain/Bouguer surface, and `3D Geometry Overlay` Pred Solid + GT Cage; plus one-click `Voxels` toggle), live `file://` polling, `p1` KPI/SVG charts, and an interactive **`Amoeba Step` (`t=0 Seed .. Final | Polish | ▶ Grow`)** animation player (`--sync-dir` / `--watch` CLI supported).
- `train_p1.py` — Training loop with EMA validation, 3D voxelized IoU benchmarking, live WebGL2 dashboard sidecars, checkpointing, and XZ evolution preview PNG (`evolution_preview.png`).
- `test_phase0.py` — Phase-0 physics, autograd, manifold, and pure-gradient evolution tests.
- `test_p1.py` — Phase-1 orientation, dataset/blind-parity, grad-flow, overfit grow/shrink + polish, and CLI smoke tests.

---

## 4. Running Verification & Training

### Phase-0 & Phase-1 Verification Suites

```bash
.inv/python/.venv/bin/python .inv/polyhedral/test_phase0.py
.inv/python/.venv/bin/python .inv/polyhedral/test_p1.py
```

### Training `p1` Polyhedral Neural Amoeba (Apple Silicon MPS)

```bash
caffeinate -i .inv/python/.venv/bin/python -u .inv/polyhedral/train_p1.py \
  --epochs 60 --steps 200 --batch-size 4 --grad-accum 2 \
  --lr 3.0e-4 --evo-steps 4 --max-bodies 3 --max-slots 4 \
  --grid-n 24 --workers 2 --polish-eval-steps 15 \
  --save-dir .inv/polyhedral/checkpoints_p1
```

### Verified Results (Apple Silicon MPS)

- **Phase 0**:
  - **Pohanka FP64 parity vs. Nagy prism**: max abs error `1.02e-14 mGal`; `torch.autograd.gradcheck` w.r.t. vertices and density **PASSED**.
  - **Manifold integrity**: 100% closed oriented 2-manifold (`144` triangles, `74` vertices per body), strictly positive signed volume, strictly below undulating terrain.
  - **Dipping Air Cavity (`−2.67 g/cm³`, pure Pohanka autograd)**: misfit `0.889 → 0.0130`, 3D IoU `0.000 → 0.715`, centroid error `xy = 8.4 m, dz = 11.1 m`, `7.7 ms/iter`.
  - **2-Body Dipole (unknown densities)**: misfit `0.0070`, 3D IoU `0.631`.
- **Phase 1 (`p1`)**:
  - `sample_map_at_xy` `(H=x, W=y)` parity: `9.54e-7`; zero-prior blind parity: `0.00e+00`.
  - Full grad flow across encoder, seed dropper, and evolver (`463.6 ms` for `B=2, K=4, T=4` on MPS).
  - 3-scene multi-body grow/shrink overfit check (50 AdamW steps, `20.8 s` on MPS):
    - Total loss `6.236 → 0.669`, per-step Pohanka misfit `0.200 → 0.125 → 0.076 → 0.056 → 0.059`, 3D volumetric IoU **`0.717`**.
    - Optional 20-step post-inference analytical Pohanka polish: misfit **`0.0191`** (1.9%).
  - 2-epoch multi-worker `train_p1.py` CLI smoke test (checkpoints + `history_p1.json` + `evolution_preview.png`) **PASSED**.
