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

Unconstrained 3D vertex meshes easily self-intersect or flip triangle normals (which inverts the sign of Pohanka's integral). Instead, each body $k$ is parameterized as a **Mod3D-native stacked cross-section polyhedron** (`StackedPolygonAmoeba`) that is **mathematically guaranteed watertight, outward-normal, non-self-intersecting, and strictly below terrain**:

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

### 2.3 The Neural Amoeba Architecture (`p1` Roadmap)

```mermaid
flowchart LR
    OBS["Surface Gravity gz + Terrain + Optional Prior"] --> ENC["2D Encoder + K Body Queries"]
    ENC --> SEED["Step 0: Compact Ellipsoidal Seeds (pos, scale, rho, conf)"]
    SEED --> POH["Exact Analytical Pohanka gz"]
    POH --> RES["2D Residual: gz_obs - gz_pred"]
    RES --> EVOLVE["Amoeba Refinement Step (t = 1..T): Smooth Slice & Density Updates"]
    EVOLVE -->|"Repeat T = 3..4 steps"| POH
    EVOLVE --> OUT["Mod3D Watertight Polyhedra (Editable Sections + Optional C++ pfld Polish)"]
```

1. **Step 0 — Seed Placement**: A lightweight 2D gravity/terrain encoder + $K$ DETR-style body queries predicts $K$ compact initial seeds (location, rough radii, initial constant $\Delta\rho_k$, existence probability $p_k$).
2. **Steps $t = 1 \dots T$ — Physics-Guided Evolution**: At each iteration, exact analytical Pohanka $g_z$ evaluates the live gravity residual $r^{(t)} = g_z^{\text{obs}} - \sum_k G_{\text{Pohanka}}(\mathcal{P}_k^{(t)}, \Delta\rho_k^{(t)})$, feeding residual features (and optionally analytical vertex sensitivities) into a lightweight refinement block that grows, tilts, and shapes each amoeba to match the anomaly.
3. **Training Objective (4 clean terms)**:
   - Hungarian bipartite matching between the $K$ predicted seeds and $M$ true bodies
   - Existence BCE + constant body density L1 ($|\Delta\hat{\rho}_k - \Delta\rho_k|$)
   - 3D slice/surface geometry loss + gentle `smoothness_loss`
   - Deep-supervised exact analytical Pohanka data misfit at every evolution step $t = 1 \dots T$

---

## 3. Package Layout

- `pohanka_torch.py` — Differentiable PyTorch Pohanka (1988) triangle-mesh gravity (`pohanka_mesh_gz`, `pohanka_mesh_g`, `mesh_volume_and_centroid`).
- `amoeba.py` — `StackedPolygonAmoeba`, `MultiBodyAmoeba`, `build_stacked_prism_faces`, `rasterize_amoeba_grid`, and `to_mod3d_dict()` Mod3D export.
- `test_phase0.py` — Verification suite: FP64 physics parity vs. Nagy prisms, `torch.autograd.gradcheck`, closed-manifold & terrain safety checks, MPS timing, and pure-gradient amoeba evolution experiments.

---

## 4. Running Verification & Phase-0 Results

```bash
.inv/python/.venv/bin/python .inv/polyhedral/test_phase0.py
```

Verified on Apple Silicon MPS:
- **Pohanka FP64 parity vs. Nagy prism**: max abs error `1.02e-14 mGal` (including directly above prism corners and 0.5 m above the top face); `torch.autograd.gradcheck` w.r.t. both vertices and density **PASSED**.
- **Manifold integrity**: 100% closed oriented 2-manifold (`144` triangles, `74` vertices per body), strictly positive signed volume, strictly below undulating terrain.
- **Experiment A (Dipping Air Cavity `−2.67 g/cm³`, starting from an offset sphere with `0.000` initial IoU)**:
  - Relative gravity misfit: `0.889 → 0.0130` (1.3%)
  - 3D volumetric IoU: `0.000 → 0.715`
  - Centroid accuracy: `xy = 8.4 m`, `dz = 11.1 m`, volume ratio `0.987`
  - Speed: `10.54 ms / iter` (forward + full autograd backward, 576 stations × 144 triangles on MPS)
- **Experiment B (2-Body Dipole, unknown densities)**:
  - Relative gravity misfit: `0.0070` (0.7%), 3D volumetric IoU `0.631` (illustrating the density–volume trade-off that Phase-1 neural seed/prior conditioning will anchor).
