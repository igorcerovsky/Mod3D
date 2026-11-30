# 3D Gravity Inversion Using Physics-Coupled Shifted-Window Transformers

**Igor Cerovský**\*  
*November 25, 2026*

> \*Independent Researcher; developer of Mod3D. E-mail: [igor.cerovsky@gmail.com](mailto:igor.cerovsky@gmail.com). Source code, frozen checkpoints, and reproducibility scripts: <https://github.com/igorcerovsky/Mod3D/tree/main/.inv>; interactive WebGL2 modeling demo: <https://igorcerovsky.github.io/Mod3D/>.

---

## Abstract

Three-dimensional vertical gravity inversion ($\Delta g_z \mapsto \Delta\rho$) is severely ill-posed due to analytical non-uniqueness and rapid geometric sensitivity decay with depth. Classical depth-weighted $L_2$ Tikhonov solvers smear geological contacts and underestimate contrasts, whereas focusing IRLS algorithms sharpen compact bodies but remain computationally costly and prone to shallow local minima on dipping or bipolar structures. We present `Swin3D v9.1`, a compact (2.73M parameters) physics-coupled 3D Shifted-Window (Swin) and axial Transformer inside `Mod3D` for ground ($h \approx 0.3\text{--}2\text{ m}$) and airborne ($h$ up to $160\text{ m}$) gravity inversion over undulating topography. The architecture integrates a fixed 19-channel analytical derivative stem, additive 9-D survey conditioning, $1/d^2$ depth lifting, learnable vertical Green's attention biases, 7-class lithology prototype cross-attention, and two frozen coarse-to-fine spatial-pyramid forward/adjoint residual stages. Jointly predicting 3D density contrast $\Delta\hat{\rho}$ and a heteroscedastic Laplace uncertainty scale $\hat{b}_\rho$, `Swin3D v9.1` attains a held-out composite Smooth 3D IoU of $0.617 \pm 0.164$, vertical centroid error $|\Delta z|$ of $37.9 \pm 36.0\text{ m}$, 3D SSIM of 0.903, and 5.41% gravity misfit across $N = 128$ disjoint test scenes spanning ground, detrended, airborne relief-draped, and anisotropic surveys. On four canonical models and three independent non-inverse-crime out-of-distribution benchmarks (a grid-free analytical sphere and two 25 m fine-mesh structures), `Swin3D v9.1` outperforms Python/PyTorch FFT Tikhonov $L_2$ (0.547 vs. 0.119 canonical; 0.609 vs. 0.125 OOD IoU) and Focusing IRLS (0.332 canonical; 0.192 OOD), executing in 172.1 ms on CPU (59×, 4 matched threads) and 103.1 ms on Apple CoreML Neural Engine (99×). Without calibrated field data, this study is framed strictly as a synthetic methodological investigation restricted to vertical gravity.

**Keywords:** 3D gravity inversion, Swin Transformer, potential fields, focusing regularization, physics-informed deep learning, Laplace aleatoric uncertainty.

---

## 1. Introduction

Inverting surface vertical gravity observations to reconstruct three-dimensional subsurface density contrast distributions is fundamental to mineral exploration, sedimentary basin imaging, tectonic modeling, and geotechnical cavity detection (Blakely, 1995; Zhdanov, 2002). Potential-field inversion is inherently non-unique and ill-posed: by Gauss's divergence theorem and Green's equivalent-layer principle, infinitely many distinct 3D density contrast distributions $\Delta\rho(\mathbf{r})$ reproduce a finite set of noisy surface gravity measurements $\Delta g_z(\mathbf{x})$ within observational uncertainty (Parker, 1994; Blakely, 1995). Furthermore, because the vertical gravitational kernel attenuates inversely with squared distance ($1/r^2$), minimum-norm inversion without depth compensation concentrates anomalous mass unphysically close to the observation surface (Li and Oldenburg, 1998). Although magnetic total-field ($\Delta T \mapsto \chi$) and full-tensor gravity gradiometry inversions share closely analogous linear Green's formulations (Li and Oldenburg, 1996; Portniaguine and Zhdanov, 2002), this study restricts its scope strictly to vertical gravity inversion ($\Delta g_z \mapsto \Delta\rho$).

Classical geophysical practice regularizes the inverse problem via variational Tikhonov stabilization (Tikhonov and Arsenin, 1977), trading data misfit against a quadratic model norm scaled by analytical depth weighting $(z + z_0)^{-\beta_{\mathrm{depth}}/2}$ (Li and Oldenburg, 1998) or integrated column sensitivity $\mathbf{S}^{1/2}$ (Zhdanov, 2002). Smooth $L_2$ stabilizers, however, diffuse sharp lithological contacts into broad halos and severely underestimate peak density contrasts. Image-focusing stabilizers—introduced via minimum-support (Last and Kubik, 1983) and minimum gradient support (MGS) functionals (Portniaguine and Zhdanov, 1999; Zhdanov, 2002)—recover compact blocky targets through Iteratively Reweighted Least Squares (IRLS). Nevertheless, iterative focusing remains sensitivity-driven at each linearized step: it can stall in shallow local minima when dipping sheets or opposite-sign bodies interfere, requires careful cooling of focusing thresholds, and consumes seconds to minutes per 3D volume.

### 1.1 Related Work in Deep Potential-Field Inversion

Amortized deep learning replaces per-survey iterative optimization with a learned inverse mapping trained across large procedural 3D ensembles. Early 3D convolutional architectures—including 3D CNNs (Huang et al., 2021; Yang et al., 2022), self-supervised forward-constrained networks (Li et al., 2022), augmented and dual 3D U-Nets (Zhou et al., 2023; Dong et al., 2023), and ResUnet gradiometry inverters (Xu et al., 2023)—demonstrated rapid subsurface reconstruction on fixed flat grids. Purely convolutional encoders, however, rely on spatially stationary local filters that struggle to couple narrow high-gradient anomaly edges with long-wavelength horizontal skirts radiated by deep sources across undulating topography, variable sensor clearances, partial station masks, and regional detrending.

Attention-based Transformers (Vaswani et al., 2017) and Vision Transformers (Dosovitskiy et al., 2021) model long-range pairwise token interactions directly, while the Shifted-Window (Swin) Transformer (Liu et al., 2021) achieves linear complexity in token count by alternating local and shifted window partitions. Hierarchical 3D attention and graph architectures have recently reshaped volumetric Earth-system forecasting (Bi et al., 2023; Lam et al., 2023; Nguyen et al., 2023). In parallel with the development of our model—which was designed and implemented independently without prior knowledge of Yu et al. (2025)—Yu et al. (2025) proposed a physics-constrained 3D Swin U-Net for gravity inversion on fixed flat grids by adding forward-data and prior-gradient terms to the training loss. Because the code and training datasets of Yu et al. (2025) are not publicly released (available only upon request), direct execution against their checkpoints is not possible. Structurally, whereas Yu et al. (2025) inject physics exclusively through training loss constraints on fixed grids, our `Swin3D v9.1` embeds analytical physics directly into the forward computation itself—via a fixed 19-channel derivative stem, explicit $1/d^2$ depth lifting, vertical Green's attention biases, and two frozen coarse-to-fine forward/adjoint residual refinement stages—while conditioning a single compact model continuously across undulating topography from ground (0.3–2 m) to airborne (2–160 m) sensor clearances, missing-station masks, anisotropic cell aspect ratios, and border-planar regional detrending, and outputting calibrated heteroscedastic Laplace aleatoric uncertainty $\hat{b}_\rho$.

### 1.2 Scope and Contributions

Calibrated proprietary or benchmark *field* gravity datasets were not accessible to the author during this study; accordingly, this paper is framed strictly as a **theoretical and synthetic methodological investigation**. All headline accuracy, progression, noise, clearance, and runtime benchmarks are evaluated on strictly disjoint held-out synthetic test sets (never seen during training or model selection), complemented by an independent non-inverse-crime out-of-distribution (OOD) benchmark suite synthesized with exact grid-free and 25 m fine-mesh forward formulas. Our primary contributions are:

1. **Physics-Coupled 3D Swin Architecture (`Swin3D v9.1`):** A compact 2.73M-parameter 2D-to-3D hierarchical Swin+axial Transformer inside `Mod3D` (Cerovský, 2026) combining a fixed 19-channel geophysical derivative stem, 9-D additive survey conditioning, $1/d^2$ depth lifting, learnable vertical Green's attention biases, 7-class lithology prototype cross-attention, and two frozen spatial-pyramid forward/adjoint residual stages.
2. **Lithology-Coherent Objective & Calibrated Laplace Uncertainty:** A compound structural, lithological, deep-supervision, and forward-misfit objective coupled with a zone-stratified heteroscedastic Laplace $\beta$-NLL head (Kendall and Gal, 2017; Seitzer et al., 2022), yielding well-calibrated voxel-wise scale estimates $\hat{b}_\rho$ whose empirical MAE tracks $\hat{b}_\rho$ across foreground deciles.
3. **Disjoint Held-Out, Classical, and Non-Inverse-Crime Benchmarking:** Rigorous evaluation on a disjoint $N = 128$ multi-regime test suite (seed 20260), chronological architecture progression (`v3`–`v9.1`) with explicit epoch accounting, head-to-head comparison against fairly weighted Tikhonov $L_2$ ($\gamma = 0.50$) and Focusing IRLS ($\gamma = 0.75$) on four canonical models and three independent non-inverse-crime OOD models, plus unified noise/clearance sweeps including paired Focusing IRLS on spatially correlated noise.
4. **Real-Time ONNX/CoreML Deployment & Frozen Artifact Reproducibility:** Matched-thread (4 CPU threads) ONNX Runtime CPU (172.1 ms, 59× speedup vs. Python/PyTorch FFT IRLS) and CoreML Neural Engine (103.1 ms, 99× speedup) execution, backed by frozen archived checkpoints with SHA-256 provenance in `.inv/paper/models/`.

The paper proceeds as follows. Section 2 derives the forward gravity physics, the `Swin3D v9.1` architecture, the compound loss, and the classical comparison solvers. Section 3 presents all held-out multi-regime, chronological progression, canonical, non-inverse-crime OOD, noise/clearance, and uncertainty calibration experiments. Section 4 evaluates ONNX/CoreML runtime efficiency, analyzes physical mechanisms and failure modes, and details key limitations, and Section 5 concludes with reproducibility details. Appendix A documents exact architectural dimensions, stem channels, lithology bounds, and loss hyperparameters.

---

## 2. Methodology

### 2.1 Forward Gravity Physics and Discretized Inverse Problem

Consider a three-dimensional subsurface domain $\Omega \subset \mathbb{R}^3$ discretized into $N_m = N_z \times N_x \times N_y$ right rectangular prisms of uniform horizontal spacing $(\Delta x, \Delta y)$ and vertical thickness $\Delta z$ (canonically $N_x = N_y = 64$, $N_z = 32$, $\Delta x = \Delta y = \Delta z = 50\text{ m}$, spanning $3.2 \times 3.2 \times 1.6\text{ km}$, with continuous aspect conditioning supporting $\Delta z / \Delta x \in [0.55, 1.40]$). Let $\mathbf{m} = \Delta\boldsymbol{\rho} \in \mathbb{R}^{N_m}$ denote the anomalous density contrast vector in $\text{g/cm}^3$ relative to a homogeneous crustal host background ($\rho_{\mathrm{bg}} = 2.67\text{ g/cm}^3$); voxels above the terrain surface $z_{\mathrm{terr}}(x,y)$ belong to air and are masked to zero prior to gravity integration, defining the active subsurface domain $\Omega_{\mathrm{sub}} = \{j \in \{1,\dots,N_m\} : z_{j,\mathrm{top}} \ge z_{\mathrm{terr}}(x_j, y_j)\}$. Subsurface air-filled cavities carry contrast $-2.67\text{ g/cm}^3$ and water-filled voids carry $-1.67\text{ g/cm}^3$.

Measured on an observation surface $z_{\mathrm{obs}}(x_i, y_i) = z_{\mathrm{terr}}(x_i, y_i) - h$ at sensor clearance $h > 0$ above local topography (ranging from ground gravimeters at $h \approx 0.3\text{--}2\text{ m}$ to airborne surveys at $h \approx 2\text{--}160\text{ m}$; with $+z$ oriented downward, so downward-positive attraction gives $\Delta g_z > 0$ for $\Delta\rho > 0$), the vertical gravitational anomaly vector $\mathbf{d} = \Delta\mathbf{g}_z \in \mathbb{R}^{N_d}$ ($N_d = 64 \times 64 = 4{,}096$ stations) in $\text{mGal}$ obeys the linear system:

$$
\begin{aligned}
  \mathbf{d} &= \mathbf{G}\mathbf{m} + \boldsymbol{\epsilon}, \\
  G_{ij} &= -\gamma_{\mathrm{mGal}} \sum_{u,v,w \in \{1,2\}} (-1)^{u+v+w}
  \left[
    \tilde{x}_u \ln(\tilde{y}_v + r_{uvw}) + \tilde{y}_v \ln(\tilde{x}_u + r_{uvw})
    - \tilde{z}_w \arctan\!\left(\frac{\tilde{x}_u \tilde{y}_v}{\tilde{z}_w r_{uvw}}\right)
  \right],
\end{aligned}
\tag{1}
$$

where $\gamma_{\mathrm{mGal}} = 6.6743 \times 10^{-3}\;\text{mGal}\cdot\text{cm}^3/(\text{g}\cdot\text{m})$, $(\tilde{x}_u, \tilde{y}_v, \tilde{z}_w) = (x_{j,u}-x_i,\, y_{j,v}-y_i,\, z_{j,w}-z_i)$ denote signed corner-minus-station Cartesian offsets for the eight corners of prism $j$ ($u=1$ lower corner, $u=2$ upper corner), $r_{uvw} = (\tilde{x}_u^2 + \tilde{y}_v^2 + \tilde{z}_w^2)^{1/2}$, and $\boldsymbol{\epsilon}$ is measurement noise (Nagy, 1966; Blakely, 1995). Removable branch singularities occurring when $\tilde{z}_w = 0$ or $\tilde{x}_u + r_{uvw} = 0$ evaluate to their analytical limit $0$.

We strictly separate two forward operators in our pipeline:

1. *Exact 2D FFT Toeplitz Operator (`TerrainGravityOperator`):* Used for synthetic training/test data generation, loss evaluation, and classical Tikhonov/IRLS benchmarks. For terrain relief bounded within 25% of total model thickness, (1) is evaluated via exact zero-padded 2D FFT convolution across horizontal elevation planes ($\Delta z / 8$ spacing) and linearly interpolated to $z_{\mathrm{obs}}(x_i,y_i)$, paired with an exact conjugate-kernel linear adjoint $\mathbf{G}^T\mathbf{r}$ verified dynamically by the dot-product test $|\langle\mathbf{G}\mathbf{m},\mathbf{r}\rangle - \langle\mathbf{m},\mathbf{G}^T\mathbf{r}\rangle|/|\langle\mathbf{G}\mathbf{m},\mathbf{r}\rangle| = 1.08 \times 10^{-7}$.
2. *Embedded Spatial-Pyramid Operator (`OddPyramidGravity`):* Used solely inside the neural network's frozen physics-feedback layers so the exported ONNX graph contains zero FFT ops and compiles cleanly to CoreML Neural Engine. It approximates (1) via a frozen 3-scale spatial convolution pyramid (5-aspect $9\times 9$ near-field kernels with 32-knot rational self-column depth weights, $3\times 3$ mid-field kernels, and stride-3 tent-upsampled $9\times 9$ far-field kernels) plus its exact transpose adjoint $\tilde{\mathbf{G}}^T$. Across held-out multi-altitude topographic scenes, `OddPyramidGravity` matches the exact Nagy operator within $1.63\% \pm 0.80\%$ relative $L_2$ error.

While `Mod3D`'s interactive modeling engine also supports exact flat-Earth polyhedral gravity integration (Pohánka, 1988, 1998), and continental-scale surveys require spherical tesseroid formulations (Uieda et al., 2016), neural inversion in this study operates strictly in the planar local/regional regime.

To handle linear regional trends $a_0 + a_1 x + a_2 y$ consistently, our `BorderPlanar` detrending operator $\mathcal{P}_{\mathrm{det}}$ fits a least-squares linear plane to the *1-station outer perimeter ring* of $\Delta g_z$ (weighted by squared radial distance from the grid center in the classical solver to emphasize corners) and projects out the same boundary-fitted plane during both input conditioning and physics residual evaluation. More generally, the solver's `BackgroundBasis` exposes four trend modes: `None` (0), `ConstantShift` (1), `PlanarRamp` (2), and `BorderPlanar` (3).

### 2.2 `Swin3D v9.1` Architecture

![Figure 1: Swin3D v9.1 Base Architecture](results/preview_png/fig1_architecture.png)

**Figure 1:** End-to-end schematic of `Swin3D v9.1` Base (2,729,729 parameters). Physical structure enters at four points: the fixed 19-channel analytical derivative stem, $1/d^2$ depth-conditioned 2D-to-3D lifting, learnable vertical Green's attention bias $B_z$, and two frozen coarse-to-fine spatial-pyramid forward/adjoint residual stages (`OddPyramidGravity`). ([Vector PDF](tex/figures/fig1_architecture.pdf))

Figure 1 depicts the `Swin3D v9.1` (`PotentialFieldTransformer3DV9`) forward pass; complete channel dimensions and hyperparameters are tabulated in Appendix A.

**Multi-Channel Survey Conditioning and Fixed Physics Stem.** The network accepts a 6-channel $(B, 6, 64, 64)$ surface tensor encoding: (1) observed or border-detrended $\Delta g_z$ $[\text{mGal}]$, (2) normalized terrain depth $z_{\mathrm{terr}} / Z_{\max} \in [0, 0.25]$, (3) valid observation station mask $\mathbf{v}_{\mathrm{mask}} \in [0,1]$, (4) log cell aspect ratio $\ln(\Delta z / \Delta x)$, (5) normalized sensor clearance $\tilde{h} = h / 50\;\text{m}$, and (6) detrending indicator flag ($\text{dt} \in [0,1]$). Normalizing $\Delta g_z$ by its peak magnitude $s = \max|\Delta g_z|$, a *fixed analytical* 19-channel stem (zero learnable parameters; Table 9) transforms the normalized anomaly into $\operatorname{asinh}$ compression, four multi-scale box-filter regional/residual bands, two $3\times 3$ finite-difference Laplacian vertical-derivative proxies $g_{zz} = -(g_{xx} + g_{yy})$, horizontal gradient magnitude, tilt-angle and Euler structural-depth proxies, structure-tensor coherence and strike orientation, terrain slope/curvature, station mask, and detrend flag. Concurrently, a 9-dimensional continuous metadata vector—encoding log and bounded peak gravity amplitude relative to a reference Bouguer slab, normalized $\max$ and $\min$ gravity polarity ratios, mean and standard deviation of terrain relief, mean log-aspect, $\ln(1 + \bar{h}/50\text{ m})$, and mean detrend flag—feeds a 2-layer conditioning MLP (`scale_mlp`) whose *additive* embeddings modulate the 2D bottleneck, 3D token volume, lithology prototypes, and full-resolution decoder.

**2D Encoder, $1/d^2$ Depth Lifter, and 3D Swin + Axial Backbone.** A 2D convolutional encoder compresses features from $64 \times 64$ (`enc0`, 32 channels) through $32\times 32$ (`enc1`, 64 channels) to $16 \times 16$ (`enc2`, 128 channels) followed by a global 2D self-attention block, retaining skip maps $(\mathbf{f}_0, \mathbf{f}_1)$. A linear Depth Lifter expands `enc2` across $D_p = 8$ coarse depth slabs into an $(8 \times 16 \times 16 \times 128)$ volumetric token grid, additively conditioned on normalized depth below terrain $d_{\mathrm{surf}}$, absolute depth, analytical sensitivity proxy $0.04 / (d_{\mathrm{surf}} + 0.08\,\tilde{h} + 0.12)^2$, clearance, and log-aspect. Six alternating 3D Swin Transformer blocks (`W-MSA` and shifted `SW-MSA` with $4\times 4$ lateral windows across full depth; Liu et al., 2021) interleaved with separable axial global attention layers exchange information across both local 3D contacts and full domain apertures. Every vertical self-attention logit in head $h$ receives a learnable additive vertical Green's bias (`GreensVerticalBias`):

$$
B_{z,h}(z_i, z_j) = \left(g_h + a_h \frac{z_j - z_i}{D_p}\right) \frac{1}{1 + \operatorname{softplus}(\gamma_h)\,(z_i - z_j)^2},
\tag{2}
$$

parameterized purely by vertical slab index offsets $(z_i, z_j)$ with learnable per-head gain $g_h$, asymmetry $a_h$, and decay rate $\gamma_h$ initialized to mirror $1/(1 + 0.1\,(z_i - z_j)^2)$ vertical coupling.

**7-Class Lithology Prototype Cross-Attention.** Volumetric tokens interact via bidirectional cross-attention with 21 learnable lithology prototypes partitioned evenly (3 sub-prototypes each) across 7 canonical density regimes: host background ($\Delta\rho = 0$), air cavity ($-2.67\;\text{g/cm}^3$), water-filled void ($-1.67$), light/coal/evaporite ($[-1.60, -0.80]$), sediment/waste ($[-0.85, -0.03]$), mafic/intermediate ($[+0.03, +0.80]$), and dense ore/ultramafic ($[+0.75, +1.95]\;\text{g/cm}^3$).

**Two-Stage Coarse-to-Fine Physics Residual Refinement.** Decoupling coarse volumetric reasoning from unified full-resolution decoding with closed-loop frozen physics feedback proceeds in two stages:

1. *Stage-1 Residual ($16\times 32\times 32$):* A separable subpixel decoder conditioned on $\mathbf{f}_1$ predicts coarse occupancy and preliminary density $\Delta\hat{\rho}_1$. A frozen half-resolution `OddPyramidGravity` operator $\tilde{\mathbf{G}}_1$ and frozen 1-cell border-ring plane projector `BorderProjectorConv` compute the peak-normalized masked residual $\hat{\mathbf{r}}_{\mathrm{mid}} = \mathbf{v}_{\mathrm{mask}}\odot\bigl(\hat{\mathbf{d}}_{\mathrm{obs}} - \mathcal{P}_{\mathrm{det}}^{\mathrm{dt}}(\tilde{\mathbf{G}}_1\Delta\hat{\rho}_1 / s)\bigr)$ (with $\hat{\mathbf{d}}_{\mathrm{obs}} = \mathbf{d}_{\mathrm{obs}}/s$ and $\mathcal{P}_{\mathrm{det}}^{\mathrm{dt}}$ applying border detrending when $\text{dt}=1$), feeding back the sensitivity-normalized adjoint back-projection $D_{1,\mathrm{mid}}^{-1}\tilde{\mathbf{G}}_1^T \hat{\mathbf{r}}_{\mathrm{mid}}$ alongside 2D residual features gated by depth.
2. *Stage-2 Unified Decoding & Physics Back-Projection ($32\times 64\times 64$):* Rather than splitting depth bands into disjoint decoders (`v7`/`v8`), `v9.1` decodes in a single unified $(32\times 64\times 64)$ grid using $\mathbf{f}_0$ skips to produce $\Delta\rho_{\mathrm{init}}$, evaluates the full-resolution normalized masked residual $\hat{\mathbf{r}}_{64}$, and injects sensitivity-normalized, depth-amplified adjoint gradients:

$$
\begin{aligned}
  \Delta_{\mathrm{phys}}(x,y,z) &= D_1^{-1}\tilde{\mathbf{G}}^T(\hat{\mathbf{r}}_{64}) \cdot w_{\mathrm{bp}}\bigl(d_{\mathrm{surf}}(x,y,z)\bigr), \\
  w_{\mathrm{bp}}(d_{\mathrm{surf}}) &= 1 + \operatorname{softplus}(\beta_{\mathrm{bp}})\,d_{\mathrm{surf}}\bigl(1 + 2\,d_{\mathrm{surf}}\bigr),
\end{aligned}
\tag{3}
$$

where $d_{\mathrm{surf}}(x,y,z) = \max\bigl(0,\, z/Z_{\max} - z_{\mathrm{terr}}(x,y)/Z_{\max}\bigr) \in [0,1]$ is dimensionless normalized depth below terrain, $D_1 = \operatorname{diag}\!\bigl(\max(0.15,\, \tilde{\mathbf{G}}^T\mathbf{v}_{\mathrm{mask}})\bigr)$ is clamped diagonal column-sensitivity normalization, and $\beta_{\mathrm{bp}}$ is learned. Final 2.5D separable convolution refinement outputs both the predicted density contrast $\Delta\hat{\rho}$ (occupancy-gated mixture across the 7 lithology bands plus a $\pm 0.10\;\text{g/cm}^3$ residual head) and an 8-cue heteroscedastic log-scale head predicting the Laplace scale parameter $\hat{b}_\rho = \exp(\hat{s}/2)$ with $\hat{s} \in [-8, 4]$.

The base configuration evaluated throughout this paper contains 2,729,729 (2.73M) trainable parameters; modular presets also define `slim` (1.36M) and `heavy` (6.90M) capacities.

### 2.3 Compound Physics-Informed Objective and Laplace $\beta$-NLL

Training a 3D gravity inverter solely with voxel-wise MSE collapses predictions toward smooth low-amplitude blobs. We minimize a weighted deep-supervision objective combining structural geometry, lithology semantics, interior distance regularization, intermediate coarse/initial supervision, forward gravity consistency, and calibrated Laplace uncertainty:

$$
\begin{aligned}
  \mathcal{L}_{\mathrm{total}} &= \mathcal{L}_{\mathrm{struct}}(\Delta\hat{\rho}, \Delta\rho)
  + \lambda_{\mathrm{cls}}\,\mathcal{L}_{\mathrm{cls}}(\hat{\mathbf{p}}_{\mathrm{cls}}, \mathbf{c})
  + \lambda_{\mathrm{coh}}\,\mathcal{L}_{\mathrm{coh}}(\hat{\mathbf{p}}_{\mathrm{cls}}, \Delta\hat{\rho}, \Delta\rho) \\
  &\quad + \mathcal{L}_{\mathrm{edt}}(\hat{\mathbf{e}}_{\mathrm{edt}}, \mathbf{e}_{\mathrm{edt}})
  + \lambda_{\mathrm{coarse}}\,\mathcal{L}_{\mathrm{coarse}}(\Delta\hat{\rho}_1, \Delta\rho)
  + \lambda_{\mathrm{init}}\,\mathcal{L}_{\mathrm{init}}(\Delta\rho_{\mathrm{init}}, \Delta\rho) \\
  &\quad + \lambda_{\mathrm{data}}\,\mathcal{L}_{\mathrm{data}}(\mathbf{G}\Delta\hat{\rho}, \mathbf{d}_{\mathrm{clean}})
  + \lambda_{\mathrm{nll}}\,\mathcal{L}_{\beta\text{-NLL}}(\Delta\hat{\rho}, \hat{s}, \Delta\rho),
\end{aligned}
\tag{4}
$$

with fixed weights $\lambda_{\mathrm{cls}}=0.25$, $\lambda_{\mathrm{coh}}=0.12$, $\lambda_{\mathrm{coarse}}=0.20$, $\lambda_{\mathrm{init}}=0.10$, $\lambda_{\mathrm{data}}=0.50$, and $\lambda_{\mathrm{nll}}=0.06$. Here $\hat{\mathbf{p}}_{\mathrm{cls}} \in [0,1]^{7\times N_m}$ are predicted 7-class voxel probabilities, $\mathbf{c} \in \{0,\dots,6\}^{N_m}$ are ground-truth lithology indices, and $\hat{\mathbf{e}}_{\mathrm{edt}}$ predicts a 4-step morphological interior distance proxy $\mathbf{e}_{\mathrm{edt}}$ to prevent hollow centers inside thick bodies. Full sub-term formulas for $\mathcal{L}_{\mathrm{struct}}$ (depth-weighted foreground $L_1$/$L_2$, distance-weighted relative $L_1$, opposite-sign halo suppression, Tanimoto + per-unit Smooth 3D IoU, 3D face-gradient sharpness, multi-band mass conservation, amplitude consistency, and Zhdanov MGS matching), $\mathcal{L}_{\mathrm{cls}}$, $\mathcal{L}_{\mathrm{coh}}$, and $\mathcal{L}_{\mathrm{data}}$ (Charbonnier relative amplitude and horizontal gradient misfit under the exact operator $\mathbf{G}$) are given in Appendix A.

For aleatoric uncertainty estimation, `Swin3D v9.1` minimizes a *zone-stratified Laplace $\beta$-NLL* objective adapting Seitzer et al. (2022) and Kendall and Gal (2017) to $L_1$ residuals, preventing background sparsity from overwhelming foreground calibration:

$$
\mathcal{L}_{\beta\text{-NLL}} = \sum_{r \in \{\mathrm{fg},\,\mathrm{bd},\,\mathrm{far}\}} \omega_r \left[
  \frac{1}{|\Omega_r|} \sum_{j \in \Omega_r} \operatorname{sg}\!\left(\hat{b}_{\rho,j}^{\beta_{\mathrm{NLL}}}\right)
  \left( \frac{|\Delta\hat{\rho}_j - \Delta\rho_j|}{\hat{b}_{\rho,j}} + \ln\hat{b}_{\rho,j} + 4 \right)
\right], \qquad \beta_{\mathrm{NLL}} = 0.5,
\tag{5}
$$

where $\hat{b}_{\rho,j} = \exp(\hat{s}_j/2)$, $\operatorname{sg}(\cdot)$ stops gradients through the weighting factor, and $\Omega_{\mathrm{sub}}$ is partitioned into ground-truth foreground $\Omega_{\mathrm{fg}}$ ($\omega_{\mathrm{fg}} = 0.50$), the 3-voxel dilated boundary shell $\Omega_{\mathrm{bd}}$ ($\omega_{\mathrm{bd}} = 0.35$), and far host rock $\Omega_{\mathrm{far}}$ ($\omega_{\mathrm{far}} = 0.15$). Under a well-calibrated Laplace predictive distribution $p(e) = (2\hat{b}_\rho)^{-1}\exp(-|e|/\hat{b}_\rho)$, the theoretical expected MAE equals $\hat{b}_\rho$, RMSE equals $\sqrt{2}\,\hat{b}_\rho$, and 1-scale coverage $P(|e| \le \hat{b}_\rho)$ equals $1 - e^{-1} \approx 63.2\%$. Figure 2(b) displays the empirical weighted share of each component in (4) at best epoch 498.

### 2.4 Procedural Data Generation, Training Protocol, and Classical Solvers

An on-the-fly procedural generator synthesizes 3D lithology and density volumes inside active terrain subvolumes ($\le 25\%$ relief fraction) drawing 1–4 interacting archetypes from compact blocks, elliptical lenses, dipping mafic dykes, subvertical stocks, buried basins, cavities, folded undulating strata, and nested core–halo complexes across the 7 lithology ranges. Training surveys span ground clearance ($h \in [0.30, 2.0]\text{ m}$, 67% probability), airborne relief drapes ($h \in [2.0, 160.0]\text{ m}$, 33%), missing-station masks with harmonic infill, anisotropic cell aspect ratios $\Delta z/\Delta x \in \{0.55, 0.75, 1.0, 1.20, 1.40\}$, 3D petrophysical voxel clutter (8% internal heterogeneity), 0.5–4% station noise, and raw vs. border-detrended regional modes, augmented by exact dihedral $D_4$ horizontal symmetries (Cerovský, 2026). Training runs in FP32 PyTorch MPS on a single consumer MacBook Air (Apple M4, 10-core CPU, 32 GB unified memory) with batch size 8, 200 optimizer steps per epoch, AdamW ($\text{lr}=5\times 10^{-4}$; Loshchilov and Hutter, 2019), cosine learning-rate annealing, a 25-epoch difficulty curriculum, and exponential moving average (EMA) weight averaging. Validation and best-checkpoint selection during training used fixed seed 2024; the flagship checkpoint archived in `.inv/paper/models/v9.1_hard_best.pt` corresponds to best epoch 498. All headline test benchmarks in Section 3 use a strictly disjoint held-out test seed (20260).

For head-to-head comparison on identical $64\times 64\times 32$ topographic forward operators, we run a pure Python/PyTorch FFT implementation (`scripts/classical_baselines.py`) of regularized Zhdanov inversion (Tikhonov and Arsenin, 1977; Last and Kubik, 1983; Li and Oldenburg, 1998; Portniaguine and Zhdanov, 1999; Zhdanov, 2002). At outer IRLS iteration $k$, the solver minimizes the sensitivity-weighted quadratic majorizer:

$$
\begin{aligned}
  \Phi^{(k)}(\mathbf{m}) &= \left\|\mathbf{W}_d \bigl(\mathbf{G}\mathbf{m} + \mathbf{b}^{(k)} - \mathbf{d}_{\mathrm{obs}}\bigr)\right\|_2^2 \\
  &\quad + \alpha^{(k)} \left(
    \mu_{\mathrm{MS}} \sum_{j \in \Omega_{\mathrm{sub}}} w_j^2 W_{e,j}^{(k)2} m_j^2
    + \mu_{\mathrm{MGS}} \sum_{(a,b) \in \mathcal{E}_{\mathrm{sub}}} A_{ab}\, w_{ab}^2 W_{f,ab}^{(k)2} (m_b - m_a)^2
  \right),
\end{aligned}
\tag{6}
$$

where $\mathbf{W}_d = \sigma_d^{-1}\operatorname{diag}(\mathbf{v}_{\mathrm{mask}})$, $\mathbf{b}^{(k)}$ is the perimeter-fitted `BackgroundBasis` trend when detrending is enabled, $w_j^2 = (S_j^2 / S_{\max}^2)^\gamma$ is normalized integrated column sensitivity ($S_j^2 = \sum_i G_{ij}^2$), $\mathcal{E}_{\mathrm{sub}}$ denotes adjacent active interior voxel faces with normalized face area $A_{ab}$ and face-averaged sensitivity $w_{ab}^2 = \frac{1}{2}(w_a^2 + w_b^2)$, and box bounds $\Delta\rho \in [-2.67, +1.95]\;\text{g/cm}^3$ are projected after each Jacobi-preconditioned conjugate-gradient solve.

- **Depth-Weighted Tikhonov $L_2$ ($\gamma = 0.50$):** Sets uniform quadratic weights $W_{e,j}^{(k)} = W_{f,ab}^{(k)} = s_{\mathrm{ref}}^{-1}$ (reference density scale $s_{\mathrm{ref}} = 0.25\;\text{g/cm}^3$) with standard Zhdanov sensitivity exponent $\gamma = 0.50$ ($w_j \propto S_j^{1/2}$), mild smoothness weight ($\mu_{\mathrm{MS}}=1.0$, $\mu_{\mathrm{MGS}}=0.25$), and up to 10 Morozov discrepancy cooling iterations targeting $\chi_{\mathrm{rms}} = \sqrt{\chi^2_{\mathrm{red}}} \in [0.95, 1.05]$.
- **Portniaguine–Zhdanov Focusing IRLS ($\gamma = 0.75$):** Uses reweighted minimum-support and minimum-gradient-support weights $W_{e,j}^{(k)} = (w_j^2 m_j^{(k-1)2} + e_k^2)^{-1/2}$ and $W_{f,ab}^{(k)} = (w_{ab}^2 (m_b^{(k-1)} - m_a^{(k-1)})^2 + e_k^2)^{-1/2}$ ($\mu_{\mathrm{MS}}=\mu_{\mathrm{MGS}}=1.0$, $\gamma = 0.75$), cooling $e_k$ from 1.0 to 0.01 relative amplitude over 12 iterations targeting $\chi_{\mathrm{rms}} \in [0.94, 1.06]$.

---

## 3. Synthetic Experiments

### 3.1 Evaluation Protocol and Exact Metric Definitions

All quantitative evaluations run deterministically on CPU (4 threads) from archived checkpoints in `.inv/paper/models/` on held-out seeds disjoint from training validation seed 2024. Every metric matches the exact code definitions in `evaluate.py` and `eval_paper_v9_1.py`:

- **Smooth 3D IoU ($\uparrow$):** Sign-consistent soft Jaccard index comparing the binary ground-truth support against a smooth $[0,1]$ support ramp of $|\Delta\hat{\rho}|$ normalized per geological unit at 50% of local target amplitude.
- **Global RMSE & FG-RMSE ($\downarrow$, $[\text{g/cm}^3]$):** Root-mean-square density error over all active subsurface voxels $\Omega_{\mathrm{sub}}$ (RMSE) and restricted strictly to ground-truth anomalous target voxels $\Omega_{\mathrm{fg}}$ (FG-RMSE).
- **3D SSIM & $\text{SSIM}_{d_3}$ ($\uparrow$):** Gaussian-windowed 3D structural similarity (Wang et al., 2004) averaged over $\Omega_{\mathrm{sub}}$ ($\text{SSIM}_{\mathrm{3D}}$) and restricted to the *3-voxel morphologically dilated foreground shell* ($\text{SSIM}_{d_3}$), eliminating background inflation.
- **Vertical Centroid Error $|\Delta z|$ ($\downarrow$, $[\text{m}]$):** Mass-weighted average over per-component 3D Voronoi partitions (within a $7\times 7$ laterally dilated same-sign column thresholded at 20% peak amplitude) of $|z_{\mathrm{pred}} - z_{\mathrm{true}}|$. For scatter diagnostics (Figure 7(c)), we also report scene-level global centroid depth $z_{\mathrm{pred}}$ vs. $z_{\mathrm{true}}$ and mean signed depth bias $\overline{z_{\mathrm{pred}} - z_{\mathrm{true}}}$.
- **Foreground Mass Recovery Ratio (Amp.) ($\to 1$):** Sign-consistent mass recovery inside the ground-truth body support, $\sum_{j \in \Omega_{\mathrm{fg}}} \Delta\hat{\rho}_j \operatorname{sgn}(\Delta\rho_j) / \sum_{j \in \Omega_{\mathrm{fg}}} |\Delta\rho_j|$, diagnosing amplitude underestimation.
- **Relative Gravity Misfit & $\chi^2_{\mathrm{red}}$:** Relative surface $L_2$ misfit $\|\mathbf{r}\|_2 / \|\mathbf{d}_{\mathrm{eff}}\|_2$ [%] evaluated under the exact forward and detrending operator, plus reduced chi-squared $\chi^2_{\mathrm{red}} = \frac{1}{N_{\mathrm{valid}}}\|\mathbf{v}_{\mathrm{mask}}\odot\mathbf{r}/\sigma_d\|_2^2$ ($N_{\mathrm{valid}}=\sum_i v_{\mathrm{mask},i}$) when noise $\sigma_d > 0$ is known.
- **Laplace Calibration Metrics:** Pooled Area Under the Risk–Coverage Curve ($\mathrm{AURC}\downarrow$, cumulative mean $|\Delta\hat{\rho}-\Delta\rho|$ ordered by $\hat{b}_\rho$), Spearman rank correlation on foreground voxels ($\rho_{\mathrm{fg}}$) and all subsurface voxels ($\rho_{\mathrm{all}}$), foreground $1$-$b$ coverage $P(|\Delta\hat{\rho}-\Delta\rho| \le \hat{b}_\rho)$ (ideal Laplace 63.2%), and 1-cell boundary calibration ratio $\overline{\hat{b}_\rho}_{\partial\mathcal{B}} / \overline{|\Delta\hat{\rho}-\Delta\rho|}_{\partial\mathcal{B}}$ (ideal Laplace 1.00).

### 3.2 Held-Out Multi-Regime Test and Chronological Progression

**Table 1:** Held-out multi-regime test performance of `Swin3D v9.1` (2.73M parameters, epoch 498) across four stratified survey regimes ($N = 128$ scenes, 32 per regime, disjoint test seed 20260). Columns report regime weight (Wt.), Smooth 3D IoU (mean ± std), subsurface RMSE and foreground target RMSE (FG-RMSE), 3-voxel dilated foreground SSIM ($\text{SSIM}_{d_3}$), vertical centroid error $|\Delta z|$ (mean ± std), foreground mass recovery ratio (Amp.), effective gravity misfit, and Laplace $1$-$b$ coverage (ideal 63.2%).

| Regime Bucket | Wt. | IoU ↑ | RMSE ↓ | FG-RMSE ↓ | $\text{SSIM}_{d_3}$ ↑ | $\|\Delta z\|$ [m] ↓ | Amp. → 1 | Misfit [%] ↓ | $1$-$b$ Cov. |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ground Clean | 0.35 | 0.531 ± 0.109 | 0.043 | 0.360 | 0.591 | 29.3 ± 24.1 | 0.653 | 3.98 | 63.0% |
| Hard-Large Detrended | 0.35 | 0.658 ± 0.176 | 0.091 | 0.283 | 0.569 | 46.4 ± 40.5 | 0.755 | 6.83 | 63.0% |
| Airborne Relief Drape | 0.15 | 0.633 ± 0.164 | 0.067 | 0.308 | 0.593 | 36.7 ± 23.2 | 0.734 | 5.97 | 73.7% |
| Multi-Aspect ($\Delta z/\Delta x$) | 0.15 | 0.702 ± 0.169 | 0.072 | 0.257 | 0.608 | 39.2 ± 53.4 | 0.807 | 4.86 | 65.1% |
| **Weighted Composite** | **1.00** | **0.617 ± 0.164** | **0.067** | **0.310** | **0.586** | **37.9 ± 36.0** | **0.724** | **5.41** | **64.9%** |

Table 1 reports `Swin3D v9.1` (epoch 498) performance across four stratified regimes totaling $N = 128$ held-out scenes (disjoint test seed 20260). The model achieves a weighted composite Smooth 3D IoU of $0.617 \pm 0.164$, $|\Delta z|$ of $37.9 \pm 36.0\text{ m}$ (sub-voxel relative to the 50 m grid spacing), $\text{SSIM}_{\mathrm{3D}} = 0.903$ ($\text{SSIM}_{d_3} = 0.586$), mass recovery of 0.724, FG-RMSE of 0.310 $\text{g/cm}^3$, global RMSE of 0.067 $\text{g/cm}^3$, opposite-sign halo energy of $0.68 \times 10^{-4}$, and 5.41% gravity misfit. Performance holds robustly across *Hard-Large Detrended* (IoU 0.658, $|\Delta z| = 46.4\text{ m}$), *Airborne Relief Drape* ($h \in [2, 160]\text{ m}$ over up to 25% topography; IoU 0.633, $|\Delta z| = 36.7\text{ m}$), and *Multi-Aspect* anisotropy (IoU 0.702, $|\Delta z| = 39.2\text{ m}$).

![Figure 2: Training Dynamics and Chronological Architecture Progression](results/preview_png/fig2_training_ablation.png)

**Figure 2:** Training dynamics and chronological architecture progression. (a) Validation Smooth 3D IoU, total loss, and vertical centroid error $|\Delta z|$ of `Swin3D v9.1` across logged epochs 34–514 (best checkpoint at epoch 498). (b) Relative weighted shares of the compound validation loss components at epoch 498. (c) Held-out multi-regime evaluation ($N = 64$, seed 20260) across historical model generations `v6`–`v9.1` with checkpoint epochs labeled and a dotted line marking `v9.1` validation IoU at matched epoch 97 (0.565). ([Vector PDF](tex/figures/fig2_training_ablation.pdf))

**Table 2:** Chronological architecture progression evaluated on identical held-out test sets (disjoint seed 20260). Panel A evaluates the 4-bucket realistic survey suite ($N = 64$, 16 scenes per bucket); Panel B evaluates the clean ground benchmark ($N = 48$ standard + 32 hard scenes). Columns include best checkpoint epoch (Ep.), parameter count, input channels (Ch.), Green's Vertical Bias (GVB), and lithology coherence (Coh.). $^\dagger$`v6.1` was warm-started from `v6` epoch 236. Because training budgets differ across historical runs, Section 3 also compares `v9.1` at matched epoch 97 (IoU 0.565, $|\Delta z| = 47.2\text{ m}$) to separate architectural gains from longer training. Bold marks best per panel (ties after rounding both bolded).

| Model | Ep. | Params | Ch. | Key Configuration | IoU (mean ± std) ↑ | $\|\Delta z\|$ [m] ↓ | Amp. → 1 | Misfit [%] ↓ | RMSE ↓ | $\text{SSIM}_{d_3}$ ↑ |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Panel A: Multi-Regime Realistic Survey Suite (ground, hard-detrended, airborne drape, multi-aspect)* | | | | | | | | | | |
| `v6` | 236 | 2.73M | 5 | 5-ch + 2-Stage Unified | 0.559 ± 0.194 | 50.2 | 0.677 | 10.49 | 0.068 | 0.535 |
| `v6.1`$^\dagger$ | 323 | 2.73M | 5 | 5-ch + GVB + Smooth IoU | 0.567 ± 0.183 | 54.5 | 0.696 | 8.58 | 0.068 | 0.546 |
| `v7` | 99 | 2.86M | 6 | 6-ch + 3-Tier Slab | 0.573 ± 0.187 | 52.0 | 0.705 | 8.03 | 0.066 | 0.555 |
| `v8` | 97 | 2.86M | 6 | 6-ch + 3-Tier Unrolled | 0.572 ± 0.184 | 48.2 | 0.693 | 6.49 | 0.067 | 0.555 |
| **`v9.1`** (ours) | 498 | 2.73M | 6 | 6-ch + Unified + Coh. | **0.623** ± 0.165 | **36.5** | **0.731** | **6.14** | **0.063** | **0.598** |
| *Panel B: Clean Ground Survey Benchmark (standard + hard composite targets)* | | | | | | | | | | |
| `v3` | 118 | 2.70M | 2 | 2-ch + Prototypes | 0.547 ± 0.151 | 22.8 | 0.718 | 7.43 | 0.048 | 0.658 |
| `v5.2` | 148 | 2.73M | 5 | 5-ch + GVB + NLL | 0.546 ± 0.147 | 24.1 | 0.714 | 6.21 | 0.047 | 0.661 |
| `v8` (clean) | 35 | 2.86M | 6 | 6-ch + 3-Tier Unrolled | 0.358 ± 0.170 | 65.6 | 0.465 | 11.99 | 0.057 | 0.519 |
| `v9` (clean) | 119 | 2.73M | 6 | 6-ch + Unified Decoder | 0.554 ± 0.146 | 23.1 | 0.715 | 4.41 | 0.047 | 0.666 |
| **`v9.1`** (clean) | 153 | 2.73M | 6 | 6-ch + Unified + Coh. | **0.571** ± 0.143 | **19.5** | **0.737** | **4.15** | **0.046** | **0.678** |
| `v9.1` (zero-shot xfer) | 498 | 2.73M | 6 | 6-ch Hard Zero-Shot | 0.541 ± 0.137 | 23.8 | 0.673 | 4.54 | 0.047 | 0.655 |

Table 2 and Figure 2(c) trace chronological model iterations across identical held-out test seeds without post-hoc tuning. Because historical runs terminated at different training budgets (explicitly listed in the Ep. column), we carefully separate architectural effects from training duration:

- On the realistic 4-regime suite (Panel A, $N = 64$), adding `GreensVerticalBias` and Smooth 3D IoU (`v6` → `v6.1`, warm-started from `v6`) raises IoU from 0.559 to 0.567 and reduces misfit from 10.49% to 8.58%. Adding 6-channel survey conditioning with 3-tier slab-split decoders (`v7`, ep 99; `v8`, ep 97) lowers misfit further to 6.49% and reaches 0.573–0.572 IoU ($|\Delta z| = 48.2\text{--}52.0\text{ m}$). At epoch 498, unified `v9.1` attains 0.623 IoU, $|\Delta z| = 36.5\text{ m}$, $\text{SSIM}_{d_3} = 0.598$, and 6.14% misfit. Crucially, examining `v9.1`'s logged trajectory at *matched epoch 97* yields validation IoU 0.565 and $|\Delta z| = 47.2\text{ m}$—comparable to `v8` at epoch 97—demonstrating that **extended multi-regime training (498 vs. 97 epochs) accounts for the majority of Panel A's final IoU gap**, while unified Stage-2 decoding eliminates slab-boundary complexity and stabilizes long-horizon convergence.
- On clean ground benchmarks (Panel B, $N = 48$ standard + 32 hard scenes), unified `v9` (ep 119, IoU 0.554) and `v9.1` (ep 153, IoU 0.571, $|\Delta z| = 19.5\text{ m}$, 4.15% misfit) clearly outperform both `v3` (0.547) and `v5.2` (0.546) at comparable training budgets (118–153 epochs), while the early-stopped 3-tier `v8` run (ep 35) lagged at 0.358 IoU (65.6 m). Zero-shot transfer of multi-regime `v9.1` holds 0.541 IoU (23.8 m centroid error) without clean-regime fine-tuning.

### 3.3 Head-to-Head Comparison Against Classical Solvers

![Figure 3: Canonical 3D Benchmark Cross-Section Comparison](results/preview_png/fig3_canonical_comparison.png)

**Figure 3:** Cross-section comparison on four canonical 3D benchmarks (2% white Gaussian noise). Column 1 shows surface $\Delta g_z$ with color scale and profile trace (dashed line, $Y = 1.6\text{ km}$). Columns 2–5 display vertical $X$–$Z$ density cross-sections ($Z = 0\text{--}1.6\text{ km}$; grey shading marks air above topography) for ground truth, depth-weighted Tikhonov $L_2$ ($\gamma = 0.50$), Focusing IRLS ($\gamma = 0.75$), and standalone `Swin3D v9.1`. ([Vector PDF](tex/figures/fig3_canonical_comparison.pdf))

**Table 3:** Head-to-head comparison against depth-weighted Tikhonov $L_2$ ($\gamma = 0.50$, up to 10 cooling iterations) and Portniaguine–Zhdanov Focusing IRLS ($\gamma = 0.75$, 12 iterations) on four canonical 3D benchmarks (single deterministic realizations, 2% white Gaussian noise, 4 CPU threads). Bold marks best method per benchmark (ties after rounding both bolded; closest to 1.0 for Amp. and $\chi^2_{\mathrm{red}}$).

| Benchmark | Method | IoU ↑ | RMSE ↓ | $\text{SSIM}_{d_3}$ ↑ | $\|\Delta z\|$ [m] ↓ | Amp. → 1 | Misfit [%] ↓ | $\chi^2_{\mathrm{red}}$ → 1 | Time [s] ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Compact Ore Block | Tikhonov $L_2$ ($\gamma=0.50$) | 0.091 | 0.060 | 0.124 | 29.5 | 0.154 | 3.60 | 0.76 | 0.76 |
| | Focusing IRLS ($\gamma=0.75$) | 0.220 | 0.056 | 0.208 | 127.4 | 0.192 | 7.26 | 1.39 | 1.45 |
| | `Swin3D v9.1` | **0.457** | **0.039** | **0.528** | **17.7** | **0.551** | **1.00** | **0.99** | **0.19** |
| Dipping Mafic Dyke ($45^\circ$) | Tikhonov $L_2$ ($\gamma=0.50$) | 0.144 | 0.051 | 0.149 | 165.5 | 0.247 | 3.06 | 0.71 | 2.59 |
| | Focusing IRLS ($\gamma=0.75$) | 0.290 | 0.047 | 0.199 | 73.3 | 0.292 | 4.25 | 1.23 | 8.38 |
| | `Swin3D v9.1` | **0.520** | **0.039** | **0.420** | **44.4** | **0.549** | **3.03** | **1.12** | **0.20** |
| Cavity + Deep Ore | Tikhonov $L_2$ ($\gamma=0.50$) | 0.064 | 0.080 | 0.302 | **14.6** | 0.195 | 9.79 | 0.72 | 7.15 |
| | Focusing IRLS ($\gamma=0.75$) | 0.091 | 0.080 | 0.372 | 93.6 | 0.223 | 15.24 | 1.45 | 11.96 |
| | `Swin3D v9.1` | **0.540** | **0.062** | **0.645** | 30.1 | **0.601** | **8.53** | **1.17** | **0.19** |
| Sedimentary Basin (Detrended) | Tikhonov $L_2$ ($\gamma=0.50$) | 0.176 | 0.084 | 0.143 | 449.3 | 0.538 | 3.24 | 0.73 | 4.69 |
| | Focusing IRLS ($\gamma=0.75$) | **0.726** | **0.030** | **0.618** | **17.9** | 0.846 | **2.65** | **1.06** | 13.85 |
| | `Swin3D v9.1` | 0.669 | 0.050 | 0.497 | 44.0 | **0.874** | 2.94 | 1.10 | **0.19** |
| **Mean (4 Benchmarks)** | Tikhonov $L_2$ ($\gamma=0.50$) | 0.119 | 0.069 | 0.180 | 164.7 | 0.284 | 4.92 | 0.73 | 3.80 |
| | Focusing IRLS ($\gamma=0.75$) | 0.332 | 0.053 | 0.349 | 78.0 | 0.388 | 7.35 | 1.28 | 8.91 |
| | `Swin3D v9.1` | **0.547** | **0.047** | **0.522** | **34.0** | **0.644** | **3.88** | **1.10** | **0.19** |

Figure 3 and Table 3 compare standalone `Swin3D v9.1` directly against fair depth-weighted Tikhonov $L_2$ ($\gamma = 0.50$) and Portniaguine–Zhdanov Focusing IRLS ($\gamma = 0.75$) on four canonical 3D models at 2% white noise:

1. **Compact Ore Block:** Centered dense prism ($\Delta\rho = +1.20\;\text{g/cm}^3$, 250–550 m depth). Standard $\gamma = 0.50$ Tikhonov $L_2$ localizes the mean depth reasonably ($|\Delta z| = 29.5\text{ m}$) but heavily smears boundaries and underestimates contrast (IoU 0.091), while Focusing IRLS pulls a vertical plume upward to the top surface (IoU 0.220, $|\Delta z| = 127.4\text{ m}$). `Swin3D v9.1` isolates the buried block sharply (IoU 0.457, $|\Delta z| = 17.7\text{ m}$, $\text{SSIM}_{d_3} = 0.528$, misfit 1.00%, $\chi^2_{\mathrm{red}} = 0.99$).
2. **Dipping Mafic Dyke ($45^\circ$):** Slanted intrusive sheet under undulating terrain. Tikhonov $L_2$ blurs the sheet broadly ($|\Delta z| = 165.5\text{ m}$) and Focusing IRLS compresses it into a subvertical shallow prism (IoU 0.290, $|\Delta z| = 73.3\text{ m}$). `Swin3D v9.1` resolves the true $45^\circ$ dip cleanly (IoU 0.520, $|\Delta z| = 44.4\text{ m}$, misfit 3.03%).
3. **Cavity + Deep Ore (Aligned Bipolar Target):** Shallow air cavity ($-2.67\;\text{g/cm}^3$, $X = 1.0\text{ km}$) and deeper dense orebody ($+1.35\;\text{g/cm}^3$, $X = 2.2\text{ km}$), both aligned along $Y = 1.6\text{ km}$ so Figure 3 (Row 3) displays both polarities directly. Focusing IRLS latches onto the high-amplitude shallow cavity while missing the deep orebody (IoU 0.091, misfit 15.24%), whereas `Swin3D v9.1` recovers both opposing bodies simultaneously (IoU 0.540, $|\Delta z| = 30.1\text{ m}$, $\text{SSIM}_{d_3} = 0.645$).
4. **Sedimentary Basin (Detrended):** Outcropping synformal basin under `BorderPlanar` detrending. Because the target meets the terrain surface without depth ambiguity, Focusing IRLS excels in geometry (IoU 0.726, $|\Delta z| = 17.9\text{ m}$ in 13.85 s). `Swin3D v9.1` achieves slightly closer mass recovery (0.874 vs. 0.846) and competitive IoU (0.669) in 0.19 s (73× faster), though it underestimates the deepest concave keel.

Averaged across all four canonical scenarios, `Swin3D v9.1` raises mean IoU from 0.119 (Tikhonov) and 0.332 (Focusing IRLS) to 0.547, raises $\text{SSIM}_{d_3}$ from 0.180 and 0.349 to 0.522, and reduces mean $|\Delta z|$ from 164.7 m and 78.0 m to 34.0 m.

### 3.4 Independent Non-Inverse-Crime OOD Benchmarks and Archetype Showcase

To test whether neural performance relies on an inverse crime (sharing the 50 m training forward operator and piecewise-constant primitive generator), Table 4 and Figure 4 evaluate three out-of-distribution structures whose surface gravity fields are synthesized *completely independently* of `TerrainGravityOperator` and `BodyTerrainDataset`: (i) an **Analytical Sphere** ($R = 260\text{ m}$, $\Delta\rho = +1.10\;\text{g/cm}^3$) computed via the exact closed-form point-mass/sphere law at exact station elevations $z_{\mathrm{obs}}(x,y)$ without any voxel mesh; (ii) a **Graded Antiform** with smoothly varying radial/vertical density contrast ($[+0.40, +1.05]\;\text{g/cm}^3$, violating piecewise-constant lithology assumptions); and (iii) a **Curved Bipolar** pair combining a shallow negative ellipsoidal trough ($-0.75\;\text{g/cm}^3$) and a $30^\circ$-tilted deep positive ellipsoid ($+1.25\;\text{g/cm}^3$). Models (ii) and (iii) are integrated via direct analytical Nagy prism summation on a $2\times$ finer 25 m mesh ($128\times 128\times 64$, $8\times$ finer cell volume) at exact un-interpolated station elevations and evaluated against volume-averaged 50 m ground truth.

![Figure 4: Independent Non-Inverse-Crime OOD Benchmark Comparison](results/preview_png/fig4_ood_noninversecrime.png)

**Figure 4:** Independent non-inverse-crime out-of-distribution (OOD) benchmark comparison (2% white noise). Surface gravity fields are generated via the exact grid-free analytical sphere formula (Row 1) and direct exact Nagy prism summation on a 25 m fine mesh at exact station heights (Rows 2–3), bypassing the 50 m training FFT operator entirely. Column 2 shows volume-averaged $25\to 50\text{ m}$ ground truth. ([Vector PDF](tex/figures/fig4_ood_noninversecrime.pdf))

**Table 4:** Independent non-inverse-crime out-of-distribution (OOD) benchmark comparison (2% white Gaussian noise). Forward anomalies are synthesized without the 50 m training operator: an exact closed-form analytical sphere and two continuous curved/depth-graded structures integrated via direct exact Nagy prism summation on a $2\times$ finer 25 m mesh ($128\times 128\times 64$) at exact station elevations. Bold marks best per benchmark.

| Benchmark | Method | IoU ↑ | RMSE ↓ | $\text{SSIM}_{d_3}$ ↑ | $\|\Delta z\|$ [m] ↓ | Amp. → 1 | Misfit [%] ↓ | $\chi^2_{\mathrm{red}}$ → 1 | Time [s] ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Analytical Sphere (Grid-Free) | Tikhonov $L_2$ ($\gamma=0.50$) | 0.094 | 0.065 | 0.111 | 21.4 | 0.177 | 3.33 | 0.72 | 2.18 |
| | Focusing IRLS ($\gamma=0.75$) | 0.068 | 0.062 | 0.183 | 22.8 | 0.190 | 6.04 | 1.26 | 7.03 |
| | `Swin3D v9.1` | **0.532** | **0.030** | **0.728** | **5.9** | **0.779** | **1.65** | **0.98** | **0.19** |
| Graded Antiform (25 m Exact) | Tikhonov $L_2$ ($\gamma=0.50$) | 0.186 | 0.089 | 0.181 | 35.6 | 0.336 | 2.52 | 0.72 | 2.90 |
| | Focusing IRLS ($\gamma=0.75$) | 0.344 | 0.072 | 0.375 | 14.3 | 0.648 | 4.24 | 1.32 | 9.19 |
| | `Swin3D v9.1` | **0.625** | **0.057** | **0.664** | **1.5** | **0.937** | **1.34** | **1.05** | **0.24** |
| Curved Bipolar (25 m Exact) | Tikhonov $L_2$ ($\gamma=0.50$) | 0.095 | 0.083 | 0.245 | 32.8 | 0.254 | **3.11** | 0.72 | 4.53 |
| | Focusing IRLS ($\gamma=0.75$) | 0.162 | 0.079 | 0.354 | 20.2 | 0.277 | 5.53 | 1.35 | 10.49 |
| | `Swin3D v9.1` | **0.670** | **0.047** | **0.795** | **1.4** | **0.976** | 4.22 | **1.23** | **0.20** |
| **Mean (3 Benchmarks)** | Tikhonov $L_2$ ($\gamma=0.50$) | 0.125 | 0.079 | 0.179 | 29.9 | 0.255 | 2.99 | 0.72 | 3.20 |
| | Focusing IRLS ($\gamma=0.75$) | 0.192 | 0.071 | 0.304 | 19.1 | 0.372 | 5.27 | 1.31 | 8.90 |
| | `Swin3D v9.1` | **0.609** | **0.045** | **0.729** | **2.9** | **0.897** | **2.40** | **1.09** | **0.21** |

Across all three non-inverse-crime tests, `Swin3D v9.1` generalizes cleanly without fine-tuning: it achieves IoU 0.532 ($|\Delta z| = 5.9\text{ m}$) vs. Focusing IRLS 0.068 on the grid-free sphere; IoU 0.625 ($|\Delta z| = 1.5\text{ m}$) vs. 0.344 on the continuously depth-graded antiform; and IoU 0.670 ($|\Delta z| = 1.4\text{ m}$) vs. 0.162 on the curved tilted bipolar pair. Across the OOD suite, `Swin3D v9.1` raises mean IoU from 0.125 (Tikhonov) and 0.192 (Focusing IRLS) to 0.609 while cutting mean $|\Delta z|$ from 29.9 m and 19.1 m down to 2.9 m. On the smoothly graded antiform (Row 2), note that the lithology prototype prior mildly homogenizes the interior gradient toward a uniform dense core—an instructive inductive bias to refine in future continuous-density work.

![Figure 5: Six Held-Out Multi-Lithology Archetypes](results/preview_png/fig5_showcase_composite.png)

**Figure 5:** Six held-out multi-lithology archetypes (disjoint seed 40260, fixed 2% white Gaussian noise, raw un-detrended mode): Surface gravity profile fit (Col. 1), Ground Truth $X$–$Z$ (Col. 2), Predicted $\Delta\hat{\rho}$ (Col. 3), and air-masked Laplace scale $\hat{b}_\rho$ (Col. 4). ([Vector PDF](tex/figures/fig5_showcase_composite.pdf))

Figure 5 complements the canonical and OOD comparisons across six held-out procedural phenotypes at fixed 2% white noise (raw un-detrended mode, interior cross-sections): a tiny edge-adjacent cavity (IoU 0.08, $|\Delta z| = 14\text{ m}$), light coal seam (IoU 0.45, $|\Delta z| = 8\text{ m}$), nested core–halo (IoU 0.63, $|\Delta z| = 17\text{ m}$), abutting positive/negative contacts (IoU 0.63, $|\Delta z| = 24\text{ m}$), vertical stack (IoU 0.53, $|\Delta z| = 40\text{ m}$), and folded strata (IoU 0.44, $|\Delta z| = 58\text{ m}$). Two diagnostic insights stand out: (i) predicted Laplace scale $\hat{b}_\rho$ (Col. 4, masked to active subsurface voxels) accurately traces contact shells, abutting interfaces, and poorly constrained deep undersides; and (ii) in Row 1 (*Cavities*), an uncurated tiny 2-cell void located near the left domain boundary ($X \approx 0.3\text{ km}$, peak anomaly $-0.20\text{ mGal}$) loses amplitude recovery (IoU 0.08) even though depth is localized within 14 m and $\hat{b}_\rho$ sharply flags elevated uncertainty right over the void.

### 3.5 Noise Sensitivity, Depth Resolution, Clearance, and Laplace Calibration

![Figure 6: Robustness and Physical Resolution Limits](results/preview_png/fig6_sensitivity_depth.png)

**Figure 6:** Robustness and physical resolution limits. (a) Sensitivity to white Gaussian noise vs. spatially correlated noise ($\sigma_c = 1.5\,\Delta x = 75\text{ m}$) on $N = 24$ ground scenes for `Swin3D v9.1` alongside paired classical Focusing IRLS ($N = 6$) on correlated noise, revealing a crossover above 3–4% colored noise. (b) Depth-quartile performance on the $N = 128$ held-out test suite. (c) Paired sensor-clearance sweep ($h = 0.35\text{--}160\text{ m}$ at 1.5% white noise) on the exact same $N = 24$ ground scenes. ([Vector PDF](tex/figures/fig6_sensitivity_depth.pdf))

**Table 5:** Sensitivity to surface measurement noise level and spatial correlation on unified ground-survey scenes ($N = 24$ for `Swin3D v9.1`, and a paired $N = 6$ subset for classical Focusing IRLS). White Gaussian noise is compared against spatially smoothed colored noise ($\sigma_c = 1.5\,\Delta x = 75\text{ m}$).

| Method | Noise Type | $\sigma / \max\|d\|$ | IoU (mean ± std) ↑ | RMSE ↓ | $\text{SSIM}_{d_3}$ ↑ | $\|\Delta z\|$ [m] ↓ | Amp. → 1 | Misfit [%] ↓ | $\chi^2_{\mathrm{red}}$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Swin3D v9.1` | White Gaussian | 0% | 0.692 ± 0.153 | 0.067 | 0.651 | 27.8 | 0.804 | 4.08 | — |
| | | 1% | 0.683 ± 0.160 | 0.068 | 0.642 | 30.6 | 0.800 | 3.61 | 2.74 |
| | | 2% | 0.671 ± 0.153 | 0.072 | 0.621 | 35.2 | 0.792 | 3.56 | 1.43 |
| | | 5% | 0.629 ± 0.151 | 0.082 | 0.564 | 45.5 | 0.765 | 4.25 | 1.07 |
| | | 10% | 0.580 ± 0.176 | 0.089 | 0.500 | 52.1 | 0.709 | 6.97 | 1.04 |
| `Swin3D v9.1` | Correlated ($\sigma_c=1.5\Delta x$) | 1% | 0.673 ± 0.160 | 0.070 | 0.622 | 33.7 | 0.796 | 4.34 | 2.69 |
| | | 2% | 0.627 ± 0.178 | 0.077 | 0.565 | 44.2 | 0.775 | 5.87 | 1.47 |
| | | 5% | 0.375 ± 0.227 | 0.110 | 0.351 | 131.4 | 0.493 | 22.06 | 2.28 |
| | | 10% | 0.182 ± 0.142 | 0.152 | 0.189 | 164.6 | 0.310 | 52.73 | 2.92 |
| Focusing IRLS ($N=6$) | Correlated ($\sigma_c=1.5\Delta x$) | 1% | 0.505 ± 0.067 | 0.178 | 0.326 | 94.9 | 0.701 | 2.58 | 1.19 |
| | | 2% | 0.485 ± 0.080 | 0.190 | 0.306 | 110.5 | 0.698 | 4.46 | 1.07 |
| | | 5% | 0.441 ± 0.102 | 0.223 | 0.264 | 177.3 | 0.687 | 8.63 | 0.98 |
| | | 10% | 0.377 ± 0.123 | 0.264 | 0.203 | 294.4 | 0.629 | 15.47 | 1.27 |

**Table 6:** Depth-quartile resolution across the held-out $N = 128$ test suite (Panel A) and paired sensor-clearance sweep at fixed 1.5% white noise on the same $N = 24$ ground scenes used in Table 5 (Panel B).

| Sub-group / Regime | $N$ | IoU (mean ± std) ↑ | RMSE ↓ | $\text{SSIM}_{d_3}$ ↑ | $\|\Delta z\|$ [m] ↓ | Amp. → 1 | Misfit [%] ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Panel A: Source Depth Quartiles (mass-weighted depth below terrain)* | | | | | | | |
| Q1 (144–338 m) | 32 | 0.669 ± 0.142 | 0.062 | 0.604 | 24.0 | 0.775 | 6.25 |
| Q2 (338–441 m) | 32 | 0.603 ± 0.142 | 0.054 | 0.596 | 31.9 | 0.751 | 4.66 |
| Q3 (441–557 m) | 32 | 0.623 ± 0.179 | 0.093 | 0.556 | 52.4 | 0.717 | 6.83 |
| Q4 (557–950 m) | 32 | 0.630 ± 0.200 | 0.063 | 0.605 | 43.3 | 0.706 | 3.91 |
| *Panel B: Paired Survey Clearance Height Above Terrain (1.5% white noise)* | | | | | | | |
| Clearance $h = 0.35$ m | 24 | 0.678 ± 0.156 | 0.070 | 0.632 | 33.0 | 0.796 | 3.59 |
| Clearance $h = 5$ m | 24 | 0.677 ± 0.158 | 0.070 | 0.631 | 33.0 | 0.796 | 3.52 |
| Clearance $h = 20$ m | 24 | 0.673 ± 0.161 | 0.071 | 0.626 | 33.5 | 0.794 | 3.35 |
| Clearance $h = 60$ m | 24 | 0.652 ± 0.168 | 0.074 | 0.603 | 35.9 | 0.778 | 3.31 |
| Clearance $h = 120$ m | 24 | 0.627 ± 0.179 | 0.078 | 0.576 | 40.2 | 0.754 | 3.86 |
| Clearance $h = 160$ m | 24 | 0.609 ± 0.183 | 0.082 | 0.550 | 43.2 | 0.740 | 3.75 |

**White vs. Spatially Correlated Noise (and Classical Crossover).** Table 5 and Figure 6(a) evaluate $N = 24$ ground scenes perturbed by zero-mean white Gaussian noise versus spatially smoothed colored noise ($\sigma_c = 1.5\,\Delta x = 75\text{ m}$ Gaussian blur normalized to equal variance), together with paired classical Focusing IRLS runs ($N = 6$ subset). Under white noise from 0% to 10% of peak signal, `Swin3D v9.1` degrades smoothly and monotonically: IoU moves from 0.692 (0%) to 0.629 (5%) and 0.580 (10%), while $|\Delta z|$ remains bounded within 52.1 m ($\approx 1$ voxel). Under **spatially correlated noise**, however, a stark regime crossover emerges: at 1–2% colored noise, `Swin3D v9.1` clearly leads Focusing IRLS (IoU 0.673–0.627, $|\Delta z| = 33.7\text{--}44.2\text{ m}$), whereas at 5% and 10% colored noise `Swin3D v9.1` drops sharply to 0.375 and 0.182 IoU ($|\Delta z| = 131.4\text{--}164.6\text{ m}$) and is **overtaken by classical Focusing IRLS** (0.377 IoU at 10% colored noise, though IRLS incurs $|\Delta z| = 294.4\text{ m}$). Physically, smooth 75 m lateral perturbations mimic real intermediate-wavelength gravitational anomalies from deep bodies along the $1/r^2$ manifold, confirming that variogram-aware pre-whitening or high-pass filtering is mandatory whenever coherent drift exceeds 2% of peak anomaly amplitude.

**Depth-Quartile Resolution and Reconciled Sensor Clearance.** Table 6 and Figure 6(b)–(c) isolate geometric attenuation. Across depth quartiles of the $N = 128$ held-out suite (Panel A), shallow quartile Q1 (144–338 m) reaches IoU 0.669, $|\Delta z| = 24.0\text{ m}$, and mass recovery 0.775, transitioning gradually to deep quartile Q4 (557–950 m) at IoU 0.630, $|\Delta z| = 43.3\text{ m}$, and mass recovery 0.706, while $\text{SSIM}_{d_3}$ holds tightly within 0.556–0.605. On the exact same $N = 24$ ground scenes as Table 5 at fixed 1.5% white noise (Panel B), ground clearance $h = 0.35\text{ m}$ attains IoU 0.678 (matching the 1%–2% white-noise bracket seamlessly), stays virtually flat through 20 m (0.673), and degrades mildly to 0.609 IoU and 43.2 m depth error at 160 m airborne altitude.

![Figure 7: Laplace Uncertainty Calibration and Centroid Recovery](results/preview_png/fig7_uncertainty_calib.png)

**Figure 7:** Laplace uncertainty calibration and centroid recovery across $N = 128$ held-out volumes (seed 20260). (a) Selective-prediction Risk–Coverage curve sorted by predicted Laplace scale $\hat{b}_\rho$ (exact pooled $\mathrm{AURC} = 0.0013$). (b) Binned foreground empirical MAE and RMSE versus predicted $\hat{b}_\rho$ compared against theoretical Laplace expectations ($\text{MAE}=\hat{b}_\rho$, $\text{RMSE}=\sqrt{2}\,\hat{b}_\rho$; $1$-$b$ coverage 64.9% vs. ideal 63.2%, foreground Spearman $\rho_{\mathrm{fg}} = 0.401$). (c) Global predicted vs. true centroid depth across all four regimes ($\pm 50\text{ m}$ corridor shaded; mean signed bias $-24.0\text{ m}$, 75.0% within $\pm 50\text{ m}$). ([Vector PDF](tex/figures/fig7_uncertainty_calib.pdf))

**Laplace Uncertainty Calibration and Failure Modes.** Figure 7 evaluates the heteroscedastic Laplace $\beta$-NLL head across all $N = 128$ held-out volumes. Ordering subsurface voxels by $\hat{b}_\rho$ (Figure 7(a)) tracks the post-hoc error oracle closely, attaining exact pooled $\mathrm{AURC} = 0.0013\;\text{g/cm}^3$ (all-subsurface Spearman $\rho_{\mathrm{all}} = 0.456$). Within ground-truth foreground bodies (Figure 7(b), foreground Spearman $\rho_{\mathrm{fg}} = 0.401$), empirical MAE aligns closely with the theoretical Laplace diagonal $\text{MAE} = \hat{b}_\rho$ across deciles 2–10 while empirical RMSE tracks $\sqrt{2}\,\hat{b}_\rho$, achieving $1$-$b$ coverage of 64.9% (close to the theoretical Laplace 63.2%) and a 1-cell boundary calibration ratio $\overline{\hat{b}_\rho}_{\partial\mathcal{B}} / \overline{|\Delta\hat{\rho}-\Delta\rho|}_{\partial\mathcal{B}} = 1.05$ (ideal 1.00). Two caveats must be stated candidly: (i) in the lowest-scale foreground decile ($\hat{b}_\rho \approx 0.04$), empirical error exhibits mild non-monotonic under-dispersion from missed faint margins, and on isolated sharp canonical targets (e.g., Compact Ore Block and Dipping Dyke) foreground $1$-$b$ coverage drops sharply (13.5% and 0.0%, and 45.3% under zero-shot clean transfer) because amplitude underestimation shifts entire body interiors uniformly beyond $\hat{b}_\rho$; and (ii) Figure 7(c) reveals a modest systematic shallow bias of $-24.0\text{ m}$ across the 128 held-out scenes, with 75.0% falling within the $\pm 1$-voxel ($\pm 50\text{ m}$) corridor.

---

## 4. Deployment Efficiency and Discussion

### 4.1 Matched-Thread ONNX and CoreML Production Performance

**Table 7:** Single-volume ($64\times 64\times 32$) median wall-clock runtime and ONNX numerical parity on a MacBook Air (Apple M4, 32 GB unified memory). Neural timings report the median of 10 runs; classical timings report the median across the 4 canonical benchmarks in Table 3, all constrained to 4 CPU threads for matched comparison.

| Solver / Execution Backend | Median Runtime | Speedup vs. IRLS | Max Rel. Parity Diff |
| :--- | :---: | :---: | :---: |
| `Swin3D v9.1` (ONNX CoreML ANE/CPU) | 103.1 ms | 99× | 1.02e-02 |
| `Swin3D v9.1` (ONNX Runtime CPU, 4 threads) | 172.1 ms | 59× | 6.34e-06 |
| `Swin3D v9.1` (PyTorch CPU, 4 threads) | 185.7 ms | 55× | Reference |
| Tikhonov $L_2$ (Python/PyTorch FFT, 10 iters, 4 threads) | 3.64 s | 2.8× | — |
| Focusing IRLS (Python/PyTorch FFT, 12 iters, 4 threads) | 10.17 s | 1.0× | — |

Table 7 benchmarks single-volume ($64\times 64\times 32$) median wall-clock latency and numerical parity on the MacBook Air (Apple M4, 32 GB unified memory), constraining PyTorch CPU, ONNX Runtime CPU, and the Python/PyTorch FFT classical solvers uniformly to 4 CPU threads for a fair comparison. Exporting `PotentialFieldTransformer3DV9` (opset-17, 3,747 raw ONNX ops before runtime graph optimization, outputting dual $(\Delta\hat{\rho}, \hat{s})$ tensors) to ONNX Runtime CPU achieves 172.1 ms median latency (185.7 ms in PyTorch CPU)—59× faster than 12-iteration Python/PyTorch FFT Focusing IRLS (10.17 s)—at `6.34e-06` maximum relative parity difference. Enabling Apple's `CoreMLExecutionProvider` (`CPUAndNeuralEngine`) offloads 1,449 of 1,508 optimized runtime graph nodes across 17 Neural Engine/CPU partitions (directly enabled by the FFT-free `OddPyramidGravity` design), accelerating inference to 103.1 ms (99× speedup) with `1.02e-02` maximum relative difference under FP16 accelerator arithmetic. We note explicitly that classical timings reflect our Python/PyTorch FFT implementation rather than an optimized native C++ binary, so speedups relative to multi-threaded C++ solvers would be narrower while still leaving neural inference firmly in the $\sim 100\text{--}200\text{ ms}$ interactive regime inside `Mod3D` (Cerovský, 2026).

### 4.2 Physical Mechanisms, Key Limitations, and Future Work

**Physics-in-the-Loop Attention vs. Classical Focusing.** Classical depth-weighted Tikhonov $L_2$ and focusing IRLS solvers enforce only generic smoothness or compactness priors; consequently, they struggle when dipping sheets or opposing polarities produce interfering gravity signatures, yet focusing IRLS retains a clear advantage on near-surface outcropping basins (Table 3, Row 4) and high-amplitude spatially correlated noise (Table 5). Embedding two frozen spatial-pyramid forward/adjoint residual stages directly inside a 3D Swin+axial backbone lets `Swin3D v9.1` reconcile global lateral gravity tails with local 3D lithology contacts while transferring cleanly to grid-free analytical and 25 m fine-mesh OOD targets (Table 4). Equally important, our chronological progression analysis (Table 2) clarifies that long multi-regime training (498 epochs) and unified Stage-2 decoding work synergistically; attributing the full Panel A gain solely to decoder architecture without epoch matching would overstate the architectural delta.

**Limitations and Roadmap Toward Field Surveys.** Four key limitations bound the present work and define concrete directions for future research:

1. *Absence of Field Validation & Conditioning Prerequisites:* Because calibrated field gravity datasets were inaccessible here, complex real-world effects—strong lateral petrophysical heterogeneity outside our 7 lithology classes, irregular station gridding, and non-linear regional gravity interference beyond border planes—remain empirically untested. Preparing field surveys for standalone inference will require standard complete Bouguer terrain reduction, consistent regional trend removal, variogram-based pre-whitening whenever spatially coherent drift exceeds 2% of peak anomaly amplitude (Section 3), and accurate survey clearance/aspect metadata keeping relief $\le 25\%$ of grid depth.
2. *Direct Deep-Learning Baselines:* While we benchmark thoroughly against classical $L_2$ and Focusing IRLS solvers across both in-distribution and non-inverse-crime OOD targets plus our own `v3`–`v9.1` progression, we did not re-train a matched-budget 3D U-Net/CNN or re-implement Yu et al. (2025) (whose code is unavailable) on our topographic ground-to-airborne multi-regime curriculum. Establishing a controlled matched-epoch 3D CNN vs. Swin benchmark remains a high-priority follow-up.
3. *Planar-Earth Approximation, Edge Truncation, and Lithology Bounds:* Both the training FFT operator and `OddPyramidGravity` assume flat Cartesian layers over local/regional apertures (3.2–10 km); anomalies intersecting the outer perimeter experience boundary truncation (as seen on the edge-adjacent cavity in Figure 5), and continental extents require spherical tesseroid operators (Uieda et al., 2016). In addition, the 7-class lithology mixture gently biases interiors toward piecewise-constant bands inside $[-2.67, +1.95]\;\text{g/cm}^3$ (visible on the graded antiform in Figure 4) and exhibits under-dispersed uncertainty on isolated sharp blocks where uniform amplitude attenuation dominates, pointing toward conformal calibration or deep ensembles for quantitative risk budgeting.
4. *Magnetic and Gradiometry Extensions:* Replacing the scalar vertical Nagy kernel in (1) with vector magnetic dipole kernels (passing inclination/declination into `scale_mlp`) or gravity gradient tensor kernels extends the same physics-coupled Swin framework directly to 3D magnetic susceptibility and joint multi-physics inversion.

---

## 5. Conclusion and Reproducibility

We presented `Swin3D v9.1`, a physics-coupled hierarchical 3D Shifted-Window and axial Transformer for ground and airborne vertical gravity inversion over undulating topography integrating a fixed 19-channel derivative stem, additive 9-D survey conditioning, vertical Green's attention biases, 7-class lithology prototype cross-attention, two frozen spatial-pyramid forward/adjoint residual stages, and a zone-stratified Laplace $\beta$-NLL uncertainty head. Evaluated on strictly disjoint held-out multi-regime test benchmarks ($N = 128$, seed 20260), four canonical targets, and three independent non-inverse-crime analytical and 25 m fine-mesh OOD benchmarks, `Swin3D v9.1` achieves strong volumetric accuracy (0.617 held-out composite IoU; 0.609 OOD IoU with 2.9 m mean centroid error) and calibrated foreground Laplace MAE tracking while executing in 172.1 ms on CPU (59× speedup vs. Python/PyTorch FFT Focusing IRLS) and 103.1 ms on Apple CoreML Neural Engine (99× speedup). At the same time, our controlled stress tests clearly delineate practical boundaries—most notably vulnerability to spatially correlated noise above 2%, mild $-24.0\text{ m}$ shallow centroid bias, and reduced $1$-$b$ coverage on isolated sharp blocks—providing a transparent foundation for future field validation and controlled CNN/Transformer benchmarking.

**Code, Frozen Checkpoints, and One-Command Reproducibility.** All neural architectures, forward physics simulators, classical solvers, and ONNX export wrappers are released openly inside `Mod3D` at <https://github.com/igorcerovsky/Mod3D/tree/main/.inv>, alongside an interactive WebGL2 modeling demo at <https://igorcerovsky.github.io/Mod3D/>. Every checkpoint evaluated in this manuscript (including flagship `v9.1_hard_best.pt` at epoch 498 and all `v3`–`v9.1` progression models) is archived in `.inv/paper/models/` with SHA-256 checksums and full configuration metadata in `MODEL_METADATA.json`. Every metric, macro, table, and vector figure in this manuscript is regenerated deterministically via `.inv/paper/scripts/update_paper.sh`.

---

## Acknowledgments

The author thanks colleagues in potential-field geophysics and computer vision whose foundational work inspired this synthesis of potential-field physics with hierarchical 3D Transformers inside `Mod3D`. No external funding was received for this independent study.

---

## References

- Bi, K., Xie, L., Zhang, H., Chen, X., Gu, X., and Tian, Q. (2023). Accurate medium-range global weather forecasting with 3D neural networks. *Nature*, 619:533–538. doi:[10.1038/s41586-023-06185-3](https://doi.org/10.1038/s41586-023-06185-3)
- Blakely, R. J. (1995). *Potential Theory in Gravity and Magnetic Applications*. Cambridge University Press, Cambridge.
- Cerovský, I. (2026). Mod3D: Interactive 3D potential field modeling and neural inversion engine (`.inv`). <https://github.com/igorcerovsky/Mod3D/tree/main/.inv>
- Dong, S., Jiao, J., Zhou, S., Lu, P., and Zeng, Z. (2023). 3-D gravity data inversion based on enhanced dual U-Net framework. *IEEE Transactions on Geoscience and Remote Sensing*, 61:1–11. doi:[10.1109/TGRS.2023.3306980](https://doi.org/10.1109/TGRS.2023.3306980)
- Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., Heigold, G., Gelly, S., Uszkoreit, J., and Houlsby, N. (2021). An image is worth 16x16 words: Transformers for image recognition at scale. In *International Conference on Learning Representations (ICLR)*.
- Huang, R., Liu, S., Qi, R., and Zhang, Y. (2021). Deep learning 3D sparse inversion of gravity data. *Journal of Geophysical Research: Solid Earth*, 126:e2021JB022476. doi:[10.1029/2021JB022476](https://doi.org/10.1029/2021JB022476)
- Kendall, A. and Gal, Y. (2017). What uncertainties do we need in Bayesian deep learning for computer vision? In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 30, pages 5574–5584.
- Lam, R., Sanchez-Gonzalez, A., Willson, M., Wirnsberger, P., Fortunato, M., Alet, F., Ravuri, S., Ewalds, T., Eaton-Rosen, Z., Hu, W., et al. (2023). Learning skillful medium-range global weather forecasting. *Science*, 382(6677):1416–1421. doi:[10.1126/science.adi2336](https://doi.org/10.1126/science.adi2336)
- Last, B. J. and Kubik, K. (1983). Compact gravity inversion. *Geophysics*, 48(6):713–721. doi:[10.1190/1.1441501](https://doi.org/10.1190/1.1441501)
- Li, Y. and Oldenburg, D. W. (1996). 3-D inversion of magnetic data. *Geophysics*, 61(2):394–408. doi:[10.1190/1.1443968](https://doi.org/10.1190/1.1443968)
- Li, Y. and Oldenburg, D. W. (1998). 3-D inversion of gravity data. *Geophysics*, 63(1):109–119. doi:[10.1190/1.1444302](https://doi.org/10.1190/1.1444302)
- Li, Y., Jia, Z., and Lu, W. (2022). Self-supervised deep learning for 3D gravity inversion. *IEEE Transactions on Geoscience and Remote Sensing*, 60:5924311. doi:[10.1109/TGRS.2022.3225449](https://doi.org/10.1109/TGRS.2022.3225449)
- Liu, Z., Lin, Y., Cao, Y., Hu, H., Wei, Y., Zhang, Z., Lin, S., and Guo, B. (2021). Swin Transformer: Hierarchical vision Transformer using shifted windows. In *Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)*, pages 10012–10022. doi:[10.1109/ICCV48922.2021.00986](https://doi.org/10.1109/ICCV48922.2021.00986)
- Loshchilov, I. and Hutter, F. (2019). Decoupled weight decay regularization. In *International Conference on Learning Representations (ICLR)*.
- Nagy, D. (1966). The gravitational attraction of a right rectangular prism. *Geophysics*, 31(2):362–371. doi:[10.1190/1.1439779](https://doi.org/10.1190/1.1439779)
- Nguyen, T., Brandstetter, J., Kapoor, A., Gupta, J. K., and Grover, A. (2023). ClimaX: A foundation model for weather and climate. In *Proceedings of the International Conference on Machine Learning (ICML)*, volume 202 of *PMLR*, pages 25909–25938.
- Parker, R. L. (1994). *Geophysical Inverse Theory*. Princeton University Press, Princeton, NJ.
- Pohánka, V. (1988). Optimum expression for computation of the gravity field of a homogeneous polyhedral body. *Geophysical Prospecting*, 36(7):733–751. doi:[10.1111/j.1365-2478.1988.tb02190.x](https://doi.org/10.1111/j.1365-2478.1988.tb02190.x)
- Pohánka, V. (1998). Optimum expression for computation of the gravity field of a polyhedral body with linearly increasing density. *Geophysical Prospecting*, 46(4):391–404. doi:[10.1046/j.1365-2478.1998.00096.x](https://doi.org/10.1046/j.1365-2478.1998.00096.x)
- Portniaguine, O. and Zhdanov, M. S. (1999). Focusing geophysical inversion images. *Geophysics*, 64(3):874–887. doi:[10.1190/1.1444596](https://doi.org/10.1190/1.1444596)
- Portniaguine, O. and Zhdanov, M. S. (2002). 3-D magnetic inversion with data compression and image focusing. *Geophysics*, 67(5):1532–1541. doi:[10.1190/1.1512749](https://doi.org/10.1190/1.1512749)
- Seitzer, M., Tavakoli, A., Antić, D., and Martius, G. (2022). On the pitfalls of heteroscedastic uncertainty estimation with probabilistic neural networks. In *International Conference on Learning Representations (ICLR)*.
- Tikhonov, A. N. and Arsenin, V. Y. (1977). *Solutions of Ill-Posed Problems*. V. H. Winston & Sons, Washington, D.C.
- Uieda, L., Barbosa, V. C. F., and Braitenberg, C. (2016). Tesseroids: Forward-modeling gravitational fields in spherical coordinates. *Geophysics*, 81(5):F41–F48. doi:[10.1190/geo2015-0204.1](https://doi.org/10.1190/geo2015-0204.1)
- Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., and Polosukhin, I. (2017). Attention is all you need. In *Advances in Neural Information Processing Systems (NeurIPS)*, volume 30, pages 5998–6008.
- Wang, Z., Bovik, A. C., Sheikh, H. R., and Simoncelli, E. P. (2004). Image quality assessment: From error visibility to structural similarity. *IEEE Transactions on Image Processing*, 13(4):600–612. doi:[10.1109/TIP.2003.819861](https://doi.org/10.1109/TIP.2003.819861)
- Xu, Z., Wang, R., Zhdanov, M. S., Wang, X., Li, J., Zhang, B., Liang, S., and Wang, Y. (2023). Inversion of the gravity gradiometry data by ResUnet network: An application in Nordkapp Basin, Barents Sea. *IEEE Transactions on Geoscience and Remote Sensing*, 61:4502410. doi:[10.1109/TGRS.2023.3271606](https://doi.org/10.1109/TGRS.2023.3271606)
- Yang, Q., Hu, X., Liu, S., Jie, Q., Wang, H., and Chen, Q. (2022). 3-D gravity inversion based on deep convolution neural networks. *IEEE Geoscience and Remote Sensing Letters*, 19:3001305. doi:[10.1109/LGRS.2020.3047131](https://doi.org/10.1109/LGRS.2020.3047131)
- Yu, P., Zhou, L., Zhou, S., Jiao, J., Huang, G., and Lu, P. (2025). Physics-constrained three-dimensional Swin Transformer for gravity data inversion. *Remote Sensing*, 17(1):113. doi:[10.3390/rs17010113](https://doi.org/10.3390/rs17010113)
- Zhdanov, M. S. (2002). *Geophysical Inverse Theory and Regularization Problems*, volume 36 of *Methods in Geochemistry and Geophysics*. Elsevier, Amsterdam.
- Zhou, X., Chen, Z., Lv, Y., and Wang, S. (2023). 3-D gravity intelligent inversion by U-Net network with data augmentation. *IEEE Transactions on Geoscience and Remote Sensing*, 61:5902713. doi:[10.1109/TGRS.2023.3241310](https://doi.org/10.1109/TGRS.2023.3241310)

---

## Appendix A. Architecture, Stem Features, and Compound Loss Specification

To ensure full methodological reproducibility independent of reading source code, Tables 8–10 summarize the exact architectural hyperparameters, fixed 19-channel stem features, 7 lithology density ranges, and compound loss components of `Swin3D v9.1` Base.

**Table 8:** Exact architectural dimensions and training hyperparameters of `Swin3D v9.1` Base (2,729,729 parameters).

| Architecture Parameter | Value | Training Hyperparameter | Value |
| :--- | :--- | :--- | :--- |
| Canonical 3D grid $(N_z, N_x, N_y)$ | $(32, 64, 64)$ @ 50 m | Optimizer | AdamW ($\text{lr} = 5\times 10^{-4}$) |
| 2D encoder channels $(c_0, c_1, c)$ | $(32, 64, 128)$ | Schedule | Cosine + 10-ep warmup |
| 3D token grid $(D_p, H_p, W_p)$ | $(8, 16, 16)$, patch 4 | Batch size / steps per epoch | 8 / 200 (1,600 scenes/ep) |
| Transformer depth / heads | 6 blocks / 4 heads | Curriculum / dropout | 25 epochs / 0.05 |
| 3D Swin window $(w_d, w_h, w_w)$ | $(8, 4, 4)$, shift 2 | Precision / weight shadow | FP32 (MPS) / EMA |
| Lithology prototypes | 7 classes × 3 = 21 | Best checkpoint epoch | 498 (hard), 153 (clean) |
| Decoder channels $(c_{\mathrm{mid}}, c_{\mathrm{vox}})$ | $(40, 24)$, depth 2 | Train val / held-out test seed | 2024 / 20260 |

**Table 9:** Fixed 19-channel geophysical stem features (zero learnable parameters) and 7-class lithology mixture bounds ($\text{g/cm}^3$ contrast relative to $2.67\;\text{g/cm}^3$ host rock).

| Ch. | Fixed Analytical Stem Feature | Class | Lithology Band ($\Delta\rho\;[\text{g/cm}^3]$) |
| :---: | :--- | :---: | :--- |
| 1–2 | Peak-normalized $g_n = \Delta g_z / s$; $\operatorname{asinh}(8 g_n)/\operatorname{asinh}(8)$ | 0 | Host background ($0.00$) |
| 3–6 | Box-filter residuals $g_n - \operatorname{LP}_k(g_n)$, $k \in \{3, 9, 17, 25\}$ | 1 | Air cavity (fixed $-2.67$) |
| 7–8 | $3\times 3$ FD Laplacian $g_{zz} = -(g_{xx}+g_{yy})$ (fine & $\text{LP}_3$) | 2 | Water void (fixed $-1.67$) |
| 9–11 | $\|\nabla_h g_n\|$; tilt-angle $\sin$; Euler depth proxy | 3 | Light / coal / evaporite ($[-1.60, -0.80]$) |
| 12–14 | Structure-tensor coherence, $\cos 2\theta$, $\sin 2\theta$ | 4 | Sediments / waste ($[-0.85, -0.03]$) |
| 15–18 | Valid mask ($2v-1$); terrain $4z_{\mathrm{terr}}$; terrain slope & curv. | 5 | Mafic / intermediate ($[+0.03, +0.80]$) |
| 19 | Detrending mode indicator ($2\,\text{dt} - 1$) | 6 | High-grade ore / ultramafic ($[+0.75, +1.95]$) |

**Table 10:** Exact compound loss terms and scalar weights in (4) for `Swin3D v9.1` (normalized contrast $p_n = \Delta\hat{\rho}/a$, $t_n = \Delta\rho/a$, $a=\max(0.05,\max|\Delta\rho|)$, depth ramp $w_z = 1 + 0.5\,z/Z_{\max}$).

| Term | Weight | Exact Mathematical Formulation |
| :--- | :---: | :--- |
| $\mathcal{L}_{\mathrm{struct}}$ | 1.00 | $0.23(\mathcal{L}_{\mathrm{fg}} + \mathcal{L}_{\mathrm{rel}L_1} + \mathcal{L}_{\mathrm{IoU}} + \mathcal{L}_{\mathrm{grad}}) + 0.12\,\mathcal{L}_{\mathrm{band}} + \mathcal{L}_{\mathrm{halo}} + 0.05\,\|S_{\mathrm{MGS}}(p_n)-S_{\mathrm{MGS}}(t_n)\| + 0.08\,\mathcal{L}_{\mathrm{amp}}$ |
| $\mathcal{L}_{\mathrm{cls}}$ | 0.25 | $0.50\,\text{CrossEntropy}(\hat{\mathbf{p}}_{\mathrm{cls}}, \mathbf{c}) + 0.50\,\text{Dice}(\hat{\mathbf{p}}_{\mathrm{cls}}, \mathbf{c}) + 0.25\,\text{AbsentClassLeak}$ |
| $\mathcal{L}_{\mathrm{coh}}$ | 0.12 | $0.45\,\mathcal{L}_{\mathrm{incompat}} + 0.30\,\mathcal{L}_{\mathrm{cls\text{-}smooth}} + 0.25\,\mathcal{L}_{\mathrm{unit\text{-}purity}}$ (ties $\Delta\hat{\rho}$ to $\hat{\mathbf{p}}_{\mathrm{cls}}$) |
| $\mathcal{L}_{\mathrm{edt}}$ | 1.00 | $0.25\,\text{SmoothL1}_{\beta=0.15}(\hat{\mathbf{e}}_{\mathrm{edt}}, \mathbf{e}_{\mathrm{edt}})$ on dilated foreground + contact mask |
| $\mathcal{L}_{\mathrm{coarse}}$ | 0.20 | $0.50\,\text{SmoothL1}_{\beta=0.01} + 0.50\,\text{SoftIoU}$ on Stage-1 $(16\times 32\times 32)$ density $\Delta\hat{\rho}_1$ |
| $\mathcal{L}_{\mathrm{init}}$ | 0.10 | $0.50\,\text{WeightedRel}L_1 + 0.50\,\text{Tversky}_{(0.35,0.65)}$ on Stage-2 pre-feedback $\Delta\rho_{\mathrm{init}}$ |
| $\mathcal{L}_{\mathrm{data}}$ | 0.50 | $0.65\,\text{CharbRelRMSE}(\mathbf{G}\Delta\hat{\rho}-\mathbf{d}_{\mathrm{clean}}, \mathbf{d}_{\mathrm{clean}}) + 0.35\,\text{CharbRelGradRMSE}$ |
| $\mathcal{L}_{\beta\text{-NLL}}$ | 0.06 | Zone-stratified Laplace $\beta$-NLL (5) ($\omega_{\mathrm{fg}}=0.50$, $\omega_{\mathrm{bd}}=0.35$, $\omega_{\mathrm{far}}=0.15$, $\beta_{\mathrm{NLL}}=0.5$) |
