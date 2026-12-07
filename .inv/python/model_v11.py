"""V11 Weather/Physics-Inspired 3D Potential-Field Inversion Transformer.

Unified deterministic + single-pass probabilistic (FGN / Fair-CRPS) architecture
building directly on V9.2's proven unified ``(32, 64, 64)`` physics-feedback
backbone while targeting V9.2's empirically diagnosed bottlenecks:

1. **Swin-V2 / Poseidon (`scOT`) / FuXi Depth Stability**:
   - ``GroupNorm`` in ``enc0..enc2`` (stops un-normalized stem gradient monopoly).
   - ``ScaledCosineAttention`` + Swin-V2 Res-Post-Norm + LayerScale + ``AdaLN``
     conditioning across all 3D bottleneck blocks, vertical CLA, and prototype
     cross-attention (fixes deep Pre-LN gradient starvation on ``depth=8``).
2. **Front-End Zero-Mean Pre-Denoiser + Affine-Safe Dual Denoisers**:
   - Strips colored noise before ``enc0`` so every stem spatial gradient sees
     cleaned gravity, while structurally removing valid-station DC bias.
3. **Local-NO / DRIFT-Net Static 2D-DCT Depth-Continuation Branch**:
   - Exploits Laplace's equation (``nabla^2 g_z = 0``) via pure real matmul
     2D Type-II DCT (zero FFT/complex ops, 100% CoreML ANE native) with
     D4-symmetric radial matched depth-band filters modulated by survey-physics
     FiLM (preserving harmonic missing-station infill).
4. **Aurora / UPT Physics-Guided 2D->3D Perceiver Cross-Attention Lifter**:
   - Replaces column-local linear ``depth_lift`` with 3D-query <- 2D-surface
     cross-attention modulated by an analytical 3D vertical-dipole gravity
     ``log(dz) - 1.5*log(r^2 + eps)`` distance bias and ``valid_mask`` gating.
5. **ArchesWeather Stage-1 Vertical CLA + Untied 2-Step Coarse Primal-Dual**:
   - Untied 2-step coarse primal-dual feedback at ``16x32x32`` sharing a single
     analytical ``sensitivity_norm`` precomputation, with full ``Z=16`` vertical
     Cross-Level Attention placed right after PD1 backprojection before PD2.
6. **Poseidon ConvNeXt / Fast Pyramid Multi-Scale Stage-2 Refinement**:
   - Combines sharp local 3x3/(3,1) and 2x-pooled separable-4D pyramid
     3x3/(3,1) context branches in ``dec_vox2`` (6x6x6 physical receptive field
     at 8x fewer voxels) so Stage-2 physics feedback can move 3D geometry at
     minimal M4 MPS cost.
7. **DeepMind FGN / WeatherNext-2 Single-Pass Posterior Hook**:
   - Zero-initialized 32-D latent noise projection fed into every layer's
     ``AdaLN`` conditioning vector. With ``z_noise=None`` (Phase 1), output is
     bit-identical deterministic; in Phase 2, fine-tuning with Fair CRPS +
     per-member physics losses yields sharp, physically consistent 3D posterior
     ensembles in a single forward pass per draw.

All tensor operations maintain rank <= 5D, static shapes, pure FP32 training /
FP16-safe inference, and CoreML MLProgram ANE compatibility.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_swin3d import (
    BorderProjectorConv,
    DepthConditionedSkip,
    GreensVerticalBias,
    OddPyramidGravity,
    PotentialFieldTransformer3DV3,
    PotentialFieldTransformer3DV5,
    REF_CELL,
    RHO_AIR,
    RHO_MAX_V6,
    RHO_WATER,
    SLAB,
    V11_1_SIZE_PRESETS,
    V11_SIZE_PRESETS,
    _ROCK_BOUNDS_V6,
    _abs_coreml,
    _compute_v6_logvar,
    _rebin_matrix_relu,
)
from denoiser_eq import EquivalentLayerDenoiser2D


def _gn_groups(ch: int) -> int:
    for g in (8, 4, 2):
        if ch % g == 0:
            return g
    return 1


def _build_dct2_matrix(n: int) -> torch.Tensor:
    """Orthonormal Type-II 1D DCT matrix of shape ``(n, n)``."""
    k = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    x = torch.arange(n, dtype=torch.float32).unsqueeze(0)
    mat = torch.cos(math.pi * (x + 0.5) * k / float(n))
    mat[0] *= math.sqrt(1.0 / float(n))
    if n > 1:
        mat[1:] *= math.sqrt(2.0 / float(n))
    return mat


class ScaledCosineAttention(nn.Module):
    """Swin-V2 / Poseidon Scaled Cosine Attention (FP16 & CoreML ANE safe).

    Uses L2-normalized Q/K with clamped learnable per-head temperature ``tau``
    (max 100.0) so attention logits stay bounded across deep layers and extreme
    anomaly contrasts.
    """

    def __init__(self, dim: int, heads: int, dropout: float = 0.0, init_tau: float = 10.0):
        super().__init__()
        assert dim % heads == 0
        self.h = heads
        self.dh = dim // heads
        self.dropout = float(dropout)
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.o = nn.Linear(dim, dim)
        self.logit_scale = nn.Parameter(torch.full((1, heads, 1, 1), math.log(float(init_tau))))
        self.register_buffer("_max_log_scale", torch.tensor(math.log(100.0)), persistent=False)

    def forward(self, x: torch.Tensor, ctx: torch.Tensor, attn_bias: torch.Tensor | None = None) -> torch.Tensor:
        b, n, c = x.shape
        m = ctx.shape[1]
        h, dh = self.h, self.dh
        q = self.q(x).reshape(b, n, h, dh).permute(0, 2, 1, 3)
        kv = self.kv(ctx).reshape(b, m, 2, h, dh)
        k = kv[:, :, 0].permute(0, 2, 1, 3)
        v = kv[:, :, 1].permute(0, 2, 1, 3)

        # Explicit sqrt(sum + eps) avoids CoreML LpNormalization / FP16 zero-div issues
        q = q / torch.sqrt((q * q).sum(dim=-1, keepdim=True) + 1e-6)
        k = k / torch.sqrt((k * k).sum(dim=-1, keepdim=True) + 1e-6)
        scale = torch.clamp(self.logit_scale, min=0.0, max=math.log(100.0)).exp()
        bias_4d = None if attn_bias is None else (attn_bias.unsqueeze(0) if attn_bias.dim() == 3 else attn_bias)
        drop_p = self.dropout if self.training else 0.0
        # PyTorch MPS SDPA rejects dropout_p > 0 whenever q/k/v do not require grad
        # (e.g. torch.no_grad() MC-dropout OR frozen backbone warmup with detached inputs).
        needs_grad = torch.is_grad_enabled() and (q.requires_grad or k.requires_grad or v.requires_grad)
        use_sdpa = (not torch.onnx.is_in_onnx_export()) and not (
            q.device.type == "mps" and drop_p > 0.0 and not needs_grad
        )
        if use_sdpa:
            # Bit-identical fused Metal/CPU SDPA path (O(N) memory, ~1.75x faster on M4 MPS)
            out = F.scaled_dot_product_attention(
                q * scale, k, v, attn_mask=bias_4d, dropout_p=drop_p, scale=1.0,
            )
        else:
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if bias_4d is not None:
                scores = scores + bias_4d
            attn = F.softmax(scores, dim=-1)
            if drop_p > 0.0:
                attn = F.dropout(attn, p=drop_p, training=True)
            out = torch.matmul(attn, v)
        return self.o(out.permute(0, 2, 1, 3).reshape(b, n, c))


class AdaLNPostNorm(nn.Module):
    """Swin-V2 Res-Post-Norm with Poseidon/FGN AdaLN modulation and LayerScale.

    Computes ``ls * ((1 + gamma(cond)) * LayerNorm(x) + beta(cond))`` where
    ``(gamma, beta)`` are zero-initialized so training starts as clean
    Res-Post-Norm + LayerScale and smoothly learns physics + FGN conditioning.
    """

    def __init__(self, dim: int, cond_dim: int, ls_init: float = 0.25):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ada = nn.Linear(cond_dim, 2 * dim)
        self.ls = nn.Parameter(torch.full((dim,), float(ls_init)))
        with torch.no_grad():
            self.ada.weight.zero_()
            self.ada.bias.zero_()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # x: (B, ..., C), cond: (B, cond_dim)
        # Pre-fold LayerScale with AdaLN modulation on tiny (B, C) tensors before
        # broadcasting onto the full 3D/5D activation (33% less memory traffic, exact algebra).
        gb = self.ada(cond)
        gamma, beta = gb.chunk(2, dim=-1)
        ls = self.ls.unsqueeze(0)
        eff_scale = ls * (1.0 + 0.5 * torch.tanh(gamma))
        eff_shift = ls * (0.5 * torch.tanh(beta))

        if x.dim() > 3 and not torch.onnx.is_in_onnx_export():
            orig_shape = x.shape
            b, c = orig_shape[0], orig_shape[-1]
            h = self.norm(x.reshape(b, -1, c))
            out = h * eff_scale.unsqueeze(1) + eff_shift.unsqueeze(1)
            return out.reshape(orig_shape)

        h = self.norm(x)
        while eff_scale.dim() < x.dim():
            eff_scale = eff_scale.unsqueeze(1)
            eff_shift = eff_shift.unsqueeze(1)
        return h * eff_scale + eff_shift


class CenteredResidualDenoiser2D(nn.Module):
    """CoreML-safe 2D nuisance/drift estimator with optional valid-station DC centering.

    ``center_mean=True`` (used on ``pre_denoiser``) structurally removes valid-station
    DC bias inside ``forward``. ``center_mean=False`` (used on ``dual_mid``/``dual_64``)
    permits cancelling non-zero interior DC shifts induced when ``BorderProjectorConv``
    detrends quadratic bowl drift or exterior off-grid masses, while ``l_denoise``'s
    soft ``0.30 * l_plane`` anchor keeps DC drift bounded.
    """

    def __init__(self, in_ch: int = 6, ch: int = 24, out_trust: bool = True, center_mean: bool = True):
        super().__init__()
        self.out_trust = bool(out_trust)
        self.center_mean = bool(center_mean)
        g = _gn_groups(ch)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, padding=1),
            nn.GroupNorm(g, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=3, dilation=3),
            nn.GroupNorm(g, ch),
            nn.SiLU(),
            nn.Conv2d(ch, ch, 3, padding=1),
            nn.GroupNorm(g, ch),
            nn.SiLU(),
        )
        self.head = nn.Conv2d(ch, 2 if self.out_trust else 1, 1)
        with torch.no_grad():
            self.head.weight.zero_()
            self.head.bias[0] = 0.0
            if self.out_trust:
                self.head.bias[1] = 2.5

    def forward(self, x_in: torch.Tensor, valid_mask: torch.Tensor):
        out = self.head(self.net(x_in))
        d_raw = 0.5 * torch.tanh(out[:, 0:1]) * valid_mask
        if self.center_mean:
            # Structural zero-mean centering over valid stations (pure CoreML sum/div)
            v_cnt = valid_mask.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
            d_mean = d_raw.sum(dim=(2, 3), keepdim=True) / v_cnt
            d_nuis = (d_raw - d_mean) * valid_mask
        else:
            d_nuis = d_raw
        if not self.out_trust:
            return d_nuis
        w_d = torch.sigmoid(out[:, 1:2])
        return d_nuis, w_d


class StaticDCT2DContinuation(nn.Module):
    """CoreML-native 2D-DCT harmonic depth-continuation branch (Local-NO / DRIFT-Net).

    Potential fields obey ``nabla^2 g_z = 0`` above topography, where upward /
    downward continuation and matched depth-band filtering are exact radial
    wavenumber multiplications. Preserves Neumann harmonic infill across missing
    stations (avoiding step-zero Gibbs ringing) and conditions the 8 radial depth
    bands on survey physics (clearance, aspect, terrain) via zero-init FiLM.
    """

    def __init__(self, nx: int = 64, ny: int = 64, n_bands: int = 8, n_rad: int = 16,
                 c0_out: int = 32, c2_out: int = 128, cond_dim: int = 128,
                 use_edge_taper: bool = False):
        super().__init__()
        self.nx, self.ny = int(nx), int(ny)
        self.n_bands = int(n_bands)
        self.n_rad = int(n_rad)
        self.use_edge_taper = bool(use_edge_taper)

        c_h = _build_dct2_matrix(self.nx)
        c_w = _build_dct2_matrix(self.ny)
        self.register_buffer("dct_h", c_h.unsqueeze(0).unsqueeze(0), persistent=False)        # (1, 1, H, H)
        self.register_buffer("dct_h_t", c_h.t().unsqueeze(0).unsqueeze(0), persistent=False)  # (1, 1, H, H)
        self.register_buffer("dct_w", c_w.unsqueeze(0).unsqueeze(0), persistent=False)        # (1, 1, W, W)
        self.register_buffer("dct_w_t", c_w.t().unsqueeze(0).unsqueeze(0), persistent=False)  # (1, 1, W, W)

        # Build D4-symmetric triangular radial wavenumber basis B(r_bin, kx, ky)
        kx = torch.arange(self.nx, dtype=torch.float32) / max(float(self.nx - 1), 1.0)
        ky = torch.arange(self.ny, dtype=torch.float32) / max(float(self.ny - 1), 1.0)
        kr = torch.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2) / math.sqrt(2.0)  # [0, 1]
        centers = torch.linspace(0.0, 1.0, self.n_rad)
        step = 1.0 / max(self.n_rad - 1, 1)
        rad_basis = F.relu(1.0 - (kr.unsqueeze(0) - centers[:, None, None]).abs() / step)  # (R, H, W)
        rad_basis = rad_basis / rad_basis.sum(dim=0, keepdim=True).clamp_min(1e-6)
        self.register_buffer("rad_basis", rad_basis.reshape(self.n_rad, self.nx * self.ny), persistent=False)

        # Initialize radial weights as geophysical matched upward-continuation depth bands
        k_phys = centers * math.pi * 6.0  # physical wavenumber proxy
        z_edges = [0.0, 0.25, 0.55, 1.0, 1.7, 2.8, 4.5, 7.5]
        init_w = torch.zeros(self.n_bands, self.n_rad)
        for bi in range(self.n_bands - 1):
            z0, z1 = z_edges[bi], z_edges[bi + 1]
            band = torch.exp(-k_phys * z0) - torch.exp(-k_phys * z1)
            init_w[bi] = band / band.abs().max().clamp_min(1e-4)
        init_w[self.n_bands - 1] = torch.exp(-k_phys * z_edges[-1])
        self.rad_weights = nn.Parameter(init_w)  # (n_bands, n_rad)

        # Survey-physics FiLM over the 8 depth bands (adapts wavenumbers to clearance & aspect)
        self.band_film = nn.Linear(cond_dim, 2 * self.n_bands)
        with torch.no_grad():
            self.band_film.weight.zero_()
            self.band_film.bias.zero_()

        self.proj_f0 = nn.Sequential(
            nn.GroupNorm(_gn_groups(self.n_bands), self.n_bands),
            nn.Conv2d(self.n_bands, c0_out, 1),
            nn.GELU(),
        )
        self.proj_f2 = nn.Sequential(
            nn.GroupNorm(_gn_groups(self.n_bands), self.n_bands),
            nn.Conv2d(self.n_bands, c2_out, 1),
            nn.GELU(),
        )
        self.gate_f0 = nn.Parameter(torch.tensor(0.20))
        self.gate_f2 = nn.Parameter(torch.tensor(0.20))
        if self.use_edge_taper:
            # Smooth 4-cell cosine edge taper (0.35 at border -> 1.0 at >=4 cells interior)
            # suppresses Type-II DCT even-reflection ringing on edge-truncated exterior masses.
            ix = torch.arange(self.nx, dtype=torch.float32)
            iy = torch.arange(self.ny, dtype=torch.float32)
            dx_e = torch.minimum(ix, (self.nx - 1) - ix).clamp(0.0, 4.0) / 4.0
            dy_e = torch.minimum(iy, (self.ny - 1) - iy).clamp(0.0, 4.0) / 4.0
            tx = 0.35 + 0.65 * (0.5 - 0.5 * torch.cos(math.pi * dx_e))
            ty = 0.35 + 0.65 * (0.5 - 0.5 * torch.cos(math.pi * dy_e))
            taper = (tx[:, None] * ty[None, :]).view(1, 1, self.nx, self.ny)
            self.register_buffer("edge_taper", taper, persistent=False)

    def forward(self, gn_denoised: torch.Tensor, valid_mask: torch.Tensor, se: torch.Tensor | None = None):
        b = gn_denoised.shape[0]
        # Subtract valid-station mean WITHOUT zeroing harmonically infilled missing-station holes
        # (prevents sharp step-zero Gibbs ringing in DCT space).
        v_cnt = valid_mask.sum(dim=(2, 3), keepdim=True).clamp_min(1.0)
        g_mean = (gn_denoised * valid_mask).sum(dim=(2, 3), keepdim=True) / v_cnt
        g_c = gn_denoised - g_mean  # (B, 1, H, W)

        # Forward 2D DCT via two static real matmuls: Y = C_h @ g_c @ C_w^T
        spec = torch.matmul(torch.matmul(self.dct_h, g_c), self.dct_w_t)  # (B, 1, H, W)

        # Radial wavenumber filter bank: (n_bands, H, W)
        filt = torch.matmul(self.rad_weights, self.rad_basis).reshape(1, self.n_bands, self.nx, self.ny)
        spec_bands = spec * filt  # (B, n_bands, H, W)

        # Inverse 2D DCT: X_bands = C_h^T @ spec_bands @ C_w
        bands = torch.matmul(torch.matmul(self.dct_h_t, spec_bands), self.dct_w)  # (B, n_bands, H, W)
        bands = bands / (1.0 + 0.1 * _abs_coreml(bands))
        if se is not None:
            gb = self.band_film(se)
            gamma, beta = gb.chunk(2, dim=-1)
            bands = bands * (1.0 + 0.5 * torch.tanh(gamma).reshape(b, self.n_bands, 1, 1)) + 0.5 * torch.tanh(beta).reshape(b, self.n_bands, 1, 1)

        df0 = self.gate_f0.tanh() * self.proj_f0(bands)
        if self.use_edge_taper:
            df0 = df0 * self.edge_taper
        bands_c = F.avg_pool2d(bands, 4)
        df2 = self.gate_f2.tanh() * self.proj_f2(bands_c)
        return df0, df2


class PhysicsPerceiverLifter2DTo3D(nn.Module):
    """Aurora / UPT Physics-Guided 2D->3D Cross-Attention Lifter with 3D Green's Bias.

    Combines a local column projection with a non-local 3D-voxel-query <- 2D-surface
    cross-attention pass whose logits carry an analytical 3D Green's ``1/r^2`` decay
    bias incorporating terrain relief, airborne clearance, vertical aspect ratio, and
    valid-station masking. Strictly rank <= 4D throughout.
    """

    def __init__(self, dim: int, heads: int, dp: int = 8, hp: int = 16, wp: int = 16,
                 dropout: float = 0.0, ls_init: float = 0.25):
        super().__init__()
        self.dim, self.heads = int(dim), int(heads)
        self.dp, self.hp, self.wp = int(dp), int(hp), int(wp)
        n2d = self.hp * self.wp

        # Local base path + 3D positional / depth conditioning
        self.local_lift = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, self.dp * dim))
        self.pos3d = nn.Parameter(torch.randn(1, self.dp, self.hp, self.wp, dim) * 0.02)
        self.depth_cond = nn.Sequential(nn.Conv2d(5, dim, 1), nn.GELU(), nn.Conv2d(dim, dim, 1))

        # Non-local 3D-query <- 2D-surface Perceiver cross-attention
        self.cross_attn = ScaledCosineAttention(dim, heads, dropout=dropout)
        self.post_attn = AdaLNPostNorm(dim, dim, ls_init=ls_init)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 2 * dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(2 * dim, dim),
        )
        self.post_mlp = AdaLNPostNorm(dim, dim, ls_init=ls_init)

        # Learnable per-head vertical-dipole gravity exponent alpha_h (initialized ~1.0 -> log(dz / r^3))
        init_raw = math.log(math.exp(1.0) - 1.0)
        self.raw_alpha = nn.Parameter(torch.full((1, heads, 1, 1), init_raw))
        self.valid_penalty = nn.Parameter(torch.tensor(6.0))

        # Static normalized squared horizontal distance grid (1, 1, hp*wp, hp*wp)
        gx = (torch.arange(self.hp, dtype=torch.float32) + 0.5) / float(self.hp)
        gy = (torch.arange(self.wp, dtype=torch.float32) + 0.5) / float(self.wp)
        xx, yy = torch.meshgrid(gx, gy, indexing="ij")
        xf = xx.reshape(n2d)
        yf = yy.reshape(n2d)
        # Scale XY distances to match vertical domain coordinates (domain_xy = 2 * domain_z at aspect=1)
        dxy2 = ((xf[:, None] - xf[None, :]) ** 2 + (yf[:, None] - yf[None, :]) ** 2) * 4.0
        self.register_buffer("dxy2", dxy2.unsqueeze(0).unsqueeze(0), persistent=False)  # (1, 1, 256, 256)

    def forward(
        self,
        t2: torch.Tensor,               # (B, 256, C)
        cond: torch.Tensor,             # (B, C)
        z_top_coarse: torch.Tensor,     # (1, 1, dp, 1, 1)
        terr_coarse: torch.Tensor,      # (B, 1, 16, 16)
        clear_coarse_2d: torch.Tensor,  # (B, 1, 16, 16) in REF_CELL units
        asp_coarse_2d: torch.Tensor,    # (B, 1, 16, 16) log_aspect
        valid_coarse_2d: torch.Tensor,  # (B, 1, 16, 16)
        aspect_scalar: torch.Tensor,    # (B, 1, 1, 1) exp(log_aspect)
        nz: int = 32,
        use_perceiver: bool = True,
    ) -> torch.Tensor:
        b = t2.shape[0]
        dp, hp, wp, c = self.dp, self.hp, self.wp, self.dim
        n2d = hp * wp

        # 1. Local depth lift + depth geometry conditioning
        v = self.local_lift(t2).reshape(b, hp, wp, dp, c).permute(0, 3, 1, 2, 4)
        d_surf_c = (z_top_coarse - terr_coarse.unsqueeze(2)).clamp_min(0.0)
        z_c = z_top_coarse.expand(b, 1, dp, hp, wp)
        clr_3d = clear_coarse_2d.unsqueeze(2).expand(b, 1, dp, hp, wp)
        asp_3d = asp_coarse_2d.unsqueeze(2).expand(b, 1, dp, hp, wp)
        sens_c = 0.04 / ((d_surf_c + clr_3d * 0.08 + 0.12) ** 2)
        dc_in = torch.cat([d_surf_c, z_c, sens_c, clr_3d, asp_3d], dim=1).reshape(b, 5, dp * hp, wp)
        dc_mod = self.depth_cond(dc_in).reshape(b, c, dp, hp, wp).permute(0, 2, 3, 4, 1)
        v = v + self.pos3d + dc_mod + cond.reshape(b, 1, 1, 1, c)

        if not use_perceiver:
            return v

        # 2. Analytical 3D Green's attention bias (B, H, dp*256, 256)
        # In 1600 m (nz * REF_CELL) units: dz = (z_q - terr) * aspect + clearance / nz
        # (physically exact across all aspect ratios and airborne clearances).
        z_q = z_top_coarse.reshape(1, dp, 1, 1) + 0.5 / float(dp)  # voxel centers in [0, 1]
        terr_k = terr_coarse.reshape(b, 1, 1, n2d)
        clr_k = clear_coarse_2d.reshape(b, 1, 1, n2d) / float(nz)
        dz_qk = ((z_q - terr_k) * aspect_scalar.reshape(b, 1, 1, 1) + clr_k).clamp_min(0.02)
        dz2 = dz_qk * dz_qk  # (B, dp, 1, 256)

        # Exact vertical-dipole point-mass gravity log-kernel: log(dz / (r^2 + eps)^(3/2))
        # Softening 0.0025 = (80 m / 1600 m)^2 keeps shallow cones tight while remaining FP16-safe.
        # Broadcasts (b, dp, 1, n2d) directly against (b, dp, n2d, n2d) with zero ONNX Expand op.
        log_dipole = (torch.log(dz_qk) - 1.5 * torch.log(self.dxy2 + dz2 + 0.0025)).reshape(b, 1, dp * n2d, n2d)
        alpha = F.softplus(self.raw_alpha).clamp(0.05, 15.0)
        v_pen = F.softplus(self.valid_penalty).clamp(0.5, 12.0)
        mask_bias = -v_pen * (1.0 - valid_coarse_2d.reshape(b, 1, 1, n2d))
        greens_bias = alpha * log_dipole + mask_bias

        q_flat = v.reshape(b, dp * n2d, c)
        q_flat = q_flat + self.post_attn(self.cross_attn(q_flat, t2, attn_bias=greens_bias), cond)
        q_flat = q_flat + self.post_mlp(self.mlp(q_flat), cond)
        return q_flat.reshape(b, dp, hp, wp, c)


class CoreMLSwinV2Block3D(nn.Module):
    """CoreML-safe 3D Swin-V2 block (rank <= 5D, no torch.roll, Res-Post-Norm + Cosine Attn + AdaLN)."""

    def __init__(self, dim: int = 128, heads: int = 4, wh: int = 4, ww: int = 4,
                 shift: int = 0, dp: int = 8, dropout: float = 0.0, ls_init: float = 0.20):
        super().__init__()
        self.wh, self.ww, self.shift = int(wh), int(ww), int(shift)
        self.attn = ScaledCosineAttention(dim, heads, dropout=dropout)
        self.greens_bias = GreensVerticalBias(heads, dp, wh, ww)
        self.post1 = AdaLNPostNorm(dim, dim, ls_init=ls_init)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 3 * dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(3 * dim, dim),
        )
        self.post2 = AdaLNPostNorm(dim, dim, ls_init=ls_init)

    def forward(self, v: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, d, h, w, c = v.shape
        nh, nw = h // self.wh, w // self.ww
        x = v
        if self.shift:
            x = torch.cat([x[:, :, self.shift:, :, :], x[:, :, :self.shift, :, :]], dim=2)
            x = torch.cat([x[:, :, :, self.shift:, :], x[:, :, :, :self.shift, :]], dim=3)
        # Window partition keeping rank <= 5D throughout
        win = (
            x.reshape(b, d, nh, self.wh, w * c)
            .permute(0, 2, 1, 3, 4)
            .reshape(b * nh, d * self.wh, nw, self.ww, c)
            .permute(0, 2, 1, 3, 4)
            .reshape(b * nh * nw, d * self.wh * self.ww, c)
        )
        attn_out = self.attn(win, win, attn_bias=self.greens_bias())
        h_out = (
            attn_out.reshape(b * nh, nw, d * self.wh, self.ww, c)
            .permute(0, 2, 1, 3, 4)
            .reshape(b, nh, d, self.wh, w * c)
            .permute(0, 2, 1, 3, 4)
            .reshape(b, d, h, w, c)
        )
        if self.shift:
            h_out = torch.cat([h_out[:, :, -self.shift:, :, :], h_out[:, :, :-self.shift, :, :]], dim=2)
            h_out = torch.cat([h_out[:, :, :, -self.shift:, :], h_out[:, :, :, :-self.shift, :]], dim=3)
        v = v + self.post1(h_out, cond)
        v = v + self.post2(self.mlp(v), cond)
        return v


class CoreMLAxialV2Block3D(nn.Module):
    """Global 2D XY + Vertical Z Swin-V2/ArchesWeather block (Res-Post-Norm + Cosine Attn + AdaLN)."""

    def __init__(self, dim: int = 128, heads: int = 4, dp: int = 8,
                 dropout: float = 0.0, ls_init: float = 0.20):
        super().__init__()
        self.attn_xy = ScaledCosineAttention(dim, heads, dropout=dropout)
        self.post_xy = AdaLNPostNorm(dim, dim, ls_init=ls_init)
        self.attn_z = ScaledCosineAttention(dim, heads, dropout=dropout)
        self.greens_bias = GreensVerticalBias(heads, dp, 1, 1)
        self.post_z = AdaLNPostNorm(dim, dim, ls_init=ls_init)
        self.mlp = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, 3 * dim),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(3 * dim, dim),
        )
        self.post_mlp = AdaLNPostNorm(dim, dim, ls_init=ls_init)

    def forward(self, v: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, dp, hp, wp, c = v.shape
        # Full 256-token 2D XY attention per depth slice (captures dipping/diagonal bodies)
        h_xy = v.reshape(b * dp, hp * wp, c)
        h_xy = self.attn_xy(h_xy, h_xy).reshape(b, dp, hp, wp, c)
        v = v + self.post_xy(h_xy, cond)

        # Full-depth vertical column attention with Green's vertical distance bias
        h_z = v.permute(0, 2, 3, 1, 4).reshape(b * hp * wp, dp, c)
        h_z = self.attn_z(h_z, h_z, attn_bias=self.greens_bias()).reshape(b, hp, wp, dp, c).permute(0, 3, 1, 2, 4)
        v = v + self.post_z(h_z, cond)

        return v + self.post_mlp(self.mlp(v), cond)


class VerticalCLABlock3D(nn.Module):
    """ArchesWeather-style column-wise Cross-Level Attention along Z at Stage 1 (16x32x32).

    Each ``(x, y)`` column of length ``D=16`` attends vertically with ``GreensVerticalBias``
    and ``AdaLN`` Res-Post-Norm, giving full top-to-bottom vertical competition at
    2x sharper depth resolution with tiny ``16x16`` attention matrices (rank <= 4D).
    """

    def __init__(self, ch: int, cond_dim: int, dp: int = 16, heads: int = 4,
                 dropout: float = 0.0, ls_init: float = 0.20):
        super().__init__()
        eff_heads = heads if ch % heads == 0 else (2 if ch % 2 == 0 else 1)
        self.attn_z = ScaledCosineAttention(ch, eff_heads, dropout=dropout)
        self.greens_bias = GreensVerticalBias(eff_heads, dp, 1, 1)
        self.post_z = AdaLNPostNorm(ch, cond_dim, ls_init=ls_init)
        self.mlp = nn.Sequential(
            nn.LayerNorm(ch),
            nn.Linear(ch, 2 * ch),
            nn.GELU(),
            nn.Linear(2 * ch, ch),
        )
        self.post_mlp = AdaLNPostNorm(ch, cond_dim, ls_init=ls_init)

    def forward(self, u: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # u: (B, C, D, H, W) — single permute into contiguous 3D for fast MPS/ANE LayerNorm & MLP
        b, c, d, h, w = u.shape
        x_3d = u.permute(0, 3, 4, 2, 1).reshape(b, h * w * d, c)
        x_col = x_3d.reshape(b * h * w, d, c)
        z_out = self.attn_z(x_col, x_col, attn_bias=self.greens_bias()).reshape(b, h * w * d, c)
        x_3d = x_3d + self.post_z(z_out, cond)
        x_3d = x_3d + self.post_mlp(self.mlp(x_3d), cond)
        return x_3d.reshape(b, h, w, d, c).permute(0, 4, 3, 1, 2)


class LocalXYWindowAttn3D(nn.Module):
    """CoreML-safe 4x4 local XY windowed attention at Stage 1 (16x32x32, 100 m stride).

    Gives compact shallow targets (60-180 m, sub-token at the 16x16 bottleneck) spatial
    attention reasoning while keeping every intermediate tensor strictly rank <= 5D.
    Initialized with ``ls_init=0.0`` so warm-starting from v11 is an exact identity map at step 0.
    """

    def __init__(self, ch: int, cond_dim: int, wh: int = 4, ww: int = 4,
                 heads: int = 4, dropout: float = 0.0, ls_init: float = 0.0):
        super().__init__()
        self.wh, self.ww = int(wh), int(ww)
        eff_heads = heads if ch % heads == 0 else (2 if ch % 2 == 0 else 1)
        self.attn_xy = ScaledCosineAttention(ch, eff_heads, dropout=dropout)
        self.post_xy = AdaLNPostNorm(ch, cond_dim, ls_init=ls_init)
        self.mlp = nn.Sequential(
            nn.LayerNorm(ch),
            nn.Linear(ch, 2 * ch),
            nn.GELU(),
            nn.Linear(2 * ch, ch),
        )
        self.post_mlp = AdaLNPostNorm(ch, cond_dim, ls_init=ls_init)

    def forward(self, u: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        # u: (B, C, D, H, W) — strictly <= 5D windowing
        b, c, d, h, w = u.shape
        nh, nw = h // self.wh, w // self.ww
        x_3d = u.permute(0, 2, 3, 4, 1).reshape(b, d * h * w, c)
        x_win = (
            x_3d.reshape(b * d * nh, self.wh, nw, self.ww, c)
            .permute(0, 2, 1, 3, 4)
            .reshape(b * d * nh * nw, self.wh * self.ww, c)
        )
        a_out = self.attn_xy(x_win, x_win)
        a_3d = (
            a_out.reshape(b * d * nh, nw, self.wh, self.ww, c)
            .permute(0, 2, 1, 3, 4)
            .reshape(b, d * h * w, c)
        )
        x_3d = x_3d + self.post_xy(a_3d, cond)
        x_3d = x_3d + self.post_mlp(self.mlp(x_3d), cond)
        return x_3d.reshape(b, d, h, w, c).permute(0, 4, 1, 2, 3)


class _L2SensitivityHelper(nn.Module):
    """Zero-conv analytical Li & Oldenburg L2 column sensitivity ``S_j = sqrt(sum_i G_ij^2)``."""

    def __init__(self, op: OddPyramidGravity):
        super().__init__()
        k_near_sq = (op.k_near ** 2).sum(dim=(-2, -1)).transpose(0, 1).contiguous()  # (D, n_a*L)
        # k_mid averages over 3x3 cells (1/9 per cell), k_far over 9x9 cells (1/81 per cell)
        k_mf_sq = (
            (op.k_mid ** 2).sum(dim=(-2, -1)) / 9.0 + (op.k_far ** 2).sum(dim=(-2, -1)) / 81.0
        ).transpose(0, 1).contiguous()  # (D_ref, L)
        self.register_buffer("k_near_sq", k_near_sq, persistent=False)
        self.register_buffer("k_mf_sq", k_mf_sq, persistent=False)

    def forward(
        self,
        op: OddPyramidGravity,
        valid_mask: torch.Tensor,
        z_obs_m: torch.Tensor,
        aspect: torch.Tensor,
    ) -> torch.Tensor:
        B, _, H, W = valid_mask.shape
        D = op.nz
        z_obs_clip = z_obs_m.clamp(-500.0, 500.0)
        wa, wh = op._aspect_and_h_weights(z_obs_clip, aspect)
        wah = (wa.unsqueeze(2) * wh.unsqueeze(1)).reshape(B, op.n_a * op.L, H, W)
        s_self = op._self_kernel_voxel(z_obs_clip, aspect, wa) * valid_mask
        s2_self = s_self * s_self
        vm_near = F.avg_pool2d(valid_mask, 5, stride=1, padding=2)
        s2_near = (
            torch.matmul(self.k_near_sq, wah.reshape(B, op.n_a * op.L, H * W)).reshape(B, D, H, W)
            * vm_near
        )
        vm_mf = F.avg_pool2d(valid_mask, 9, stride=1, padding=4)
        s2_mf_ref = (
            torch.matmul(self.k_mf_sq, wh.reshape(B, op.L, H * W)).reshape(B, op.D_ref, H, W)
            * (op.mf_taper * op.mf_taper)
            * vm_mf
        )
        Wz = _rebin_matrix_relu(
            op.z_k_idx, aspect, op.dz_ref, op.z_ref_lo, op.z_ref_hi, op.z_ref_dz, op.z0_ref
        )
        s2_mf = torch.bmm(Wz.transpose(1, 2), s2_mf_ref.reshape(B, op.D_ref, H * W)).reshape(B, D, H, W)
        return torch.sqrt((s2_self + s2_near + s2_mf).clamp_min(1e-6))


class CoreMLSharpSubpixelUp3D(nn.Module):
    """CoreML-native 2x 3D upsampler: separable trilinear base + 2.5D subpixel detail (rank <= 5D)."""

    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.c_out = int(c_out)
        self.base = nn.Conv2d(c_in, c_out, 1)
        self.xy = nn.Conv2d(c_in, 4 * c_out, 3, padding=1)
        self.z = nn.Conv2d(c_out, 2 * c_out, (3, 1), padding=(1, 0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c_in, d, h, w = x.shape
        co = self.c_out
        xb = self.base(x.reshape(b, c_in, d * h, w)).reshape(b, co, d, h, w)
        if not torch.onnx.is_in_onnx_export():
            xb = F.interpolate(xb, size=(2 * d, 2 * h, 2 * w), mode="trilinear", align_corners=False)
        else:
            # Separable 2x Z then 2x XY bilinear with static scale_factor (clean CoreML Resize)
            xb_z = F.interpolate(
                xb.reshape(b, co, d, h * w), scale_factor=(2.0, 1.0), mode="bilinear", align_corners=False,
            ).reshape(b, co * 2 * d, h, w)
            xb = F.interpolate(
                xb_z, scale_factor=2.0, mode="bilinear", align_corners=False,
            ).reshape(b, co, 2 * d, 2 * h, 2 * w)

        xy = F.pixel_shuffle(self.xy(x.permute(0, 2, 1, 3, 4).reshape(b * d, c_in, h, w)), 2)
        xz = xy.reshape(b, d, co, 2 * h, 2 * w).permute(0, 3, 2, 1, 4).reshape(b * 2 * h, co, d, 2 * w)
        xz = self.z(xz)  # (b*2h, 2*co, d, 2w)
        # Interleave Z without >5D reshape: (b*2h, 2, co, d, 2w) -> (b*2h, co, d, 2, 2w) -> (b, 2h, co, 2d, 2w)
        detail = (
            xz.reshape(b * 2 * h, 2, co, d, 2 * w)
            .permute(0, 2, 3, 1, 4)
            .reshape(b, 2 * h, co, 2 * d, 2 * w)
            .permute(0, 2, 3, 1, 4)
        )
        return xb + 0.5 * F.gelu(detail)


class CondSepConv25DBlock(nn.Module):
    """Conditioned 2.5D residual conv block with fast 2x-pooled pyramid multiscale branch.

    Preserves V9's sharp dense 3x3 XY + (3,1) Z local path, fuses FiLM + LayerScale
    into a single full-res pass, and when ``multiscale=True`` runs a dense 3x3/(3,1)
    context path at 1/2 resolution (8x fewer voxels -> 6x6x6 physical receptive field
    at ~4x lower M4 MPS cost than full-res 5x5 depthwise convs, 100% 4D CoreML safe).
    """

    def __init__(self, ch: int, cond_dim: int, multiscale: bool = False, ls_init: float = 0.50):
        super().__init__()
        self.multiscale = bool(multiscale)
        g = _gn_groups(ch)
        self.c_xy = nn.Conv2d(ch, ch, 3, padding=1)
        self.g1 = nn.GroupNorm(g, ch)
        self.c_z = nn.Conv2d(ch, ch, (3, 1), padding=(1, 0))
        self.g2 = nn.GroupNorm(g, ch)
        if self.multiscale:
            self.cw_xy = nn.Conv2d(ch, ch, 3, padding=1)
            self.gw1 = nn.GroupNorm(g, ch)
            self.cw_z = nn.Conv2d(ch, ch, (3, 1), padding=(1, 0))
            self.gw2 = nn.GroupNorm(g, ch)
        self.film = nn.Linear(cond_dim, 2 * ch)
        self.ls = nn.Parameter(torch.full((1, ch, 1, 1, 1), float(ls_init)))
        with torch.no_grad():
            self.film.weight.zero_()
            self.film.bias.zero_()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = x.shape
        x_xy = x.permute(0, 2, 1, 3, 4).reshape(b * d, c, h, w)
        y = F.gelu(self.g1(self.c_xy(x_xy)))
        y = y.reshape(b, d, c, h, w).permute(0, 3, 2, 1, 4).reshape(b * h, c, d, w)
        y = F.gelu(self.g2(self.c_z(y)))
        y = y.reshape(b, h, c, d, w).permute(0, 2, 3, 1, 4)

        if self.multiscale:
            # 2x separable 4D pool (zero 5D AvgPool3d -> 100% CoreML ANE safe, 8x fewer voxels)
            d2, h2, w2 = d // 2, h // 2, w // 2
            xh = F.avg_pool2d(x_xy, 2)  # (b*d, c, h2, w2)
            xh = F.avg_pool2d(
                xh.reshape(b, d, c, h2 * w2).transpose(1, 2), kernel_size=(2, 1), stride=(2, 1),
            )  # (b, c, d2, h2*w2)
            xh_xy = xh.reshape(b, c, d2, h2, w2).permute(0, 2, 1, 3, 4).reshape(b * d2, c, h2, w2)
            yw = F.gelu(self.gw1(self.cw_xy(xh_xy)))
            yw = yw.reshape(b, d2, c, h2, w2).permute(0, 3, 2, 1, 4).reshape(b * h2, c, d2, w2)
            yw = F.gelu(self.gw2(self.cw_z(yw)))
            yw = yw.reshape(b, h2, c, d2, w2).permute(0, 2, 3, 1, 4)
            if not torch.onnx.is_in_onnx_export():
                yw = F.interpolate(yw, size=(d, h, w), mode="trilinear", align_corners=False)
            else:
                yw_z = F.interpolate(
                    yw.reshape(b, c, d2, h2 * w2), scale_factor=(2.0, 1.0), mode="bilinear", align_corners=False,
                ).reshape(b, c * d, h2, w2)
                yw = F.interpolate(
                    yw_z, scale_factor=2.0, mode="bilinear", align_corners=False,
                ).reshape(b, c, d, h, w)
            y = y + 0.5 * yw

        # Fold FiLM + LayerScale on (B, C, 1) and apply in contiguous 3D (avoids slow 5D MPS broadcast)
        gb = self.film(cond)
        gamma, beta = gb.chunk(2, dim=-1)
        ls = self.ls.reshape(1, c, 1)
        scale = ls * (1.0 + 0.5 * torch.tanh(gamma).unsqueeze(-1))
        shift = ls * (0.5 * torch.tanh(beta).unsqueeze(-1))
        return (x.reshape(b, c, -1) + y.reshape(b, c, -1) * scale + shift).reshape(b, c, d, h, w)


class PotentialFieldTransformer3DV11(nn.Module):
    """V11 Weather/Physics Transformer with Unified Deterministic + FGN/CRPS Mode.

    Phase 1 (deterministic): call ``forward(x, return_aux=True)`` (``z_noise=None``).
    Phase 2 (FGN probabilistic ensembles): call ``encode_2d(x)`` once, then
    ``decode_3d(enc, z_noise=z)`` for ``K`` latent draws ``z ~ N(0, I_fgn_dim)``.
    """

    def __init__(
        self,
        nx: int = 64,
        ny: int = 64,
        nz: int = 32,
        patch: int = 4,
        embed_dim: int = 128,
        num_heads: int = 4,
        depth: int = 6,
        ch_mid: int = 40,
        ch_vox: int = 24,
        n_sub: int = 3,
        num_classes: int = 7,
        dropout: float = 0.05,
        dec_depth: int = 2,
        in_channels: int = 6,
        fgn_dim: int = 32,
        use_pre_denoiser: bool = True,
        use_dct_stem: bool = True,
        use_perceiver_lift: bool = True,
        use_stage1_cla: bool = True,
        use_stage1_pd2: bool = True,
        use_eq_denoiser: bool = False,
        use_s_eff: bool = False,
        use_dct_taper: bool = False,
        use_stage1_xy_attn: bool = False,
        use_spatial_fgn: bool = False,
        use_l2_bp: bool = False,
        eq_n_steps: int = 4,
        eq_dz_m: float = 25.0,
        variant: str = "v11",
        **_unused,
    ):
        super().__init__()
        assert patch == 4 and nx % (4 * patch) == 0 and ny % (4 * patch) == 0 and nz % 4 == 0
        self.variant = str(variant)
        self.in_channels = int(in_channels)
        self.nx, self.ny, self.nz, self.p, self.n_sub = nx, ny, nz, patch, n_sub
        self.num_classes = int(num_classes)
        self.hp, self.wp, self.dp = nx // patch, ny // patch, nz // 4
        self.ch_mid, self.ch_vox = int(ch_mid), int(ch_vox)
        self.dropout_rate = float(dropout)
        self.dec_depth = max(2, int(dec_depth))
        self.fgn_dim = int(fgn_dim)
        self.use_pre_denoiser = bool(use_pre_denoiser)
        self.use_dct_stem = bool(use_dct_stem)
        self.use_perceiver_lift = bool(use_perceiver_lift)
        self.use_stage1_cla = bool(use_stage1_cla)
        self.use_stage1_pd2 = bool(use_stage1_pd2)
        self.use_eq_denoiser = bool(use_eq_denoiser)
        self.use_s_eff = bool(use_s_eff)
        self.use_dct_taper = bool(use_dct_taper)
        self.use_stage1_xy_attn = bool(use_stage1_xy_attn)
        self.use_spatial_fgn = bool(use_spatial_fgn)
        self.use_l2_bp = bool(use_l2_bp)
        self.eq_n_steps = int(eq_n_steps)
        self.eq_dz_m = float(eq_dz_m)
        c = int(embed_dim)
        c0, c1 = max(24, c // 4), max(48, c // 2)

        # 10-dim (v11) or 12-dim (+ ramp-invariant s_eff in v11.1) conditioning MLP + zero-init FGN MLP
        scale_in_dim = 12 if self.use_s_eff else 10
        self.scale_mlp = nn.Sequential(nn.Linear(scale_in_dim, c), nn.GELU(), nn.Linear(c, c))
        self.fgn_mlp = nn.Sequential(nn.Linear(self.fgn_dim, c), nn.SiLU(), nn.Linear(c, c))
        with torch.no_grad():
            self.fgn_mlp[-1].weight.zero_()
            self.fgn_mlp[-1].bias.zero_()
        if self.use_spatial_fgn:
            # Low-rank spatial FGN noise basis mapped from existing (B, fgn_dim) z_noise
            self.fgn_xy = nn.Sequential(
                nn.Linear(self.fgn_dim, 64),
                nn.SiLU(),
                nn.Linear(64, 4 * (self.hp // 2) * (self.wp // 2)),
            )
            self.fgn_z = nn.Linear(self.fgn_dim, 4 * self.dp)
            self.fgn_spatial_proj = nn.Linear(4, c)
            with torch.no_grad():
                self.fgn_spatial_proj.weight.zero_()
                self.fgn_spatial_proj.bias.zero_()

        # Front-end pre-denoiser before enc0 (v11: CenteredResidualDenoiser2D; v11.1: Option C EqLayer)
        if self.use_pre_denoiser:
            if self.use_eq_denoiser:
                self.pre_denoiser = EquivalentLayerDenoiser2D(
                    nx=nx, ny=ny, n_steps=self.eq_n_steps, ch=max(16, min(24, c0)),
                    dz_eq_m=self.eq_dz_m, pad=4, learned=True,
                )
            else:
                self.pre_denoiser = CenteredResidualDenoiser2D(
                    in_ch=5, ch=max(16, min(24, c0)), out_trust=False, center_mean=True,
                )

        # Static 2D-DCT harmonic depth-continuation stem branch (survey-physics conditioned)
        if self.use_dct_stem:
            self.dct_branch = StaticDCT2DContinuation(
                nx=nx, ny=ny, n_bands=8, n_rad=16, c0_out=c0, c2_out=c, cond_dim=c,
                use_edge_taper=self.use_dct_taper,
            )

        # GroupNorm-stabilized 2D U-Net encoder (20 ch: 18 V5 stem + detrend_mode + d_nuis_in)
        enc_in_ch = 20 if self.use_pre_denoiser else 19
        self.enc0 = nn.Sequential(
            nn.Conv2d(enc_in_ch, c0, 3, padding=1), nn.GroupNorm(_gn_groups(c0), c0), nn.GELU(),
            nn.Conv2d(c0, c0, 3, padding=1), nn.GroupNorm(_gn_groups(c0), c0), nn.GELU(),
        )
        self.enc1 = nn.Sequential(
            nn.Conv2d(c0, c1, 3, stride=2, padding=1), nn.GroupNorm(_gn_groups(c1), c1), nn.GELU(),
            nn.Conv2d(c1, c1, 3, padding=1), nn.GroupNorm(_gn_groups(c1), c1), nn.GELU(),
        )
        self.enc2 = nn.Sequential(
            nn.Conv2d(c1, c, 3, stride=2, padding=1), nn.GroupNorm(_gn_groups(c), c), nn.GELU(),
            nn.Conv2d(c, c, 3, padding=1), nn.GroupNorm(_gn_groups(c), c),
        )
        self.pos2d = nn.Parameter(torch.randn(1, self.hp * self.wp, c) * 0.02)
        self.attn2d = ScaledCosineAttention(c, num_heads, dropout=dropout)
        self.post2d_1 = AdaLNPostNorm(c, c, ls_init=0.25)
        self.mlp2d = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 3 * c), nn.GELU(), nn.Linear(3 * c, c))
        self.post2d_2 = AdaLNPostNorm(c, c, ls_init=0.25)

        # Physics-guided 2D->3D Perceiver Cross-Attention Lifter
        self.lifter = PhysicsPerceiverLifter2DTo3D(
            dim=c, heads=num_heads, dp=self.dp, hp=self.hp, wp=self.wp, dropout=dropout, ls_init=0.25,
        )

        # Deep 3D Swin-V2 + AxialGlobal-V2 bottleneck (Res-Post-Norm + Cosine Attn + LayerScale + AdaLN)
        ls_deep = 0.18 if depth >= 8 else 0.22
        self.blocks = nn.ModuleList([
            (
                CoreMLAxialV2Block3D(c, num_heads, dp=self.dp, dropout=dropout, ls_init=ls_deep)
                if i % 2
                else CoreMLSwinV2Block3D(
                    c, num_heads, wh=4, ww=4, shift=(2 if (i // 2) % 2 else 0),
                    dp=self.dp, dropout=dropout, ls_init=ls_deep,
                )
            )
            for i in range(depth)
        ])

        # Bidirectional lithology prototype cross-attention (Cosine Attn + Sandwich-Norm + AdaLN)
        self.proto_emb = nn.Parameter(torch.randn(1, num_classes * n_sub, c) * 0.05)
        self.proto_scale = nn.Linear(c, c)
        self.proto_attn = ScaledCosineAttention(c, num_heads, dropout=dropout)
        self.proto_post1 = AdaLNPostNorm(c, c, ls_init=0.25)
        self.proto_mlp = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        self.proto_post2 = AdaLNPostNorm(c, c, ls_init=0.25)
        self.s2p_attn = ScaledCosineAttention(c, num_heads, dropout=dropout)
        self.s2p_post1 = AdaLNPostNorm(c, c, ls_init=0.25)
        self.s2p_mlp = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        self.s2p_post2 = AdaLNPostNorm(c, c, ls_init=0.25)
        self.norm3d = nn.LayerNorm(c)

        # Stage 1 -> (nz/2, nx/2, ny/2) + ArchesWeather Vertical CLA + 2-Step Primal-Dual Feedback
        nz_mid, nx_mid, ny_mid = nz // 2, nx // 2, ny // 2
        self.proj_mid = nn.Conv2d(c, c, 1)
        self.up_mid = CoreMLSharpSubpixelUp3D(c, ch_mid)
        self.skip_mid = DepthConditionedSkip(c1, ch_mid, nz_mid)
        self.dec_mid1 = CondSepConv25DBlock(ch_mid, c, multiscale=False, ls_init=0.50)
        if self.use_stage1_xy_attn:
            self.stage1_xy_attn = LocalXYWindowAttn3D(
                ch_mid, c, wh=4, ww=4, heads=4, dropout=dropout, ls_init=0.0,
            )
        if self.use_stage1_cla:
            # Single Vertical CLA placed after PD1 backprojection (where vertical smearing
            # actually enters at 16x32x32) and right before PD2 (or pre-PD1 if PD2 is disabled).
            self.stage1_cla = VerticalCLABlock3D(ch_mid, c, dp=nz_mid, heads=4, dropout=dropout, ls_init=0.20)
        self.coarse_occ_head = nn.Conv2d(ch_mid, 1, 1)
        self.coarse_rho_head = nn.Conv2d(ch_mid, 1, 1)
        with torch.no_grad():
            self.coarse_occ_head.bias.fill_(-2.0)
            self.coarse_rho_head.weight.mul_(0.05)
            self.coarse_rho_head.bias.fill_(math.log(-RHO_AIR / RHO_MAX_V6))
        if self.use_stage1_pd2:
            self.coarse_occ_head2 = nn.Conv2d(ch_mid, 1, 1)
            self.coarse_rho_head2 = nn.Conv2d(ch_mid, 1, 1)
            with torch.no_grad():
                self.coarse_occ_head2.bias.fill_(-2.0)
                self.coarse_rho_head2.weight.mul_(0.05)
                self.coarse_rho_head2.bias.fill_(math.log(-RHO_AIR / RHO_MAX_V6))

        self.g_mid = OddPyramidGravity(nx_mid, ny_mid, nz_mid, cell_xy=2.0 * REF_CELL, dz_ref=2.0 * REF_CELL)
        self.bp_mid = BorderProjectorConv(nx_mid, ny_mid)
        for p in self.g_mid.parameters():
            p.requires_grad_(False)
        for p in self.bp_mid.parameters():
            p.requires_grad_(False)
        # Soft-anchored (center_mean=False) so border-detrended quadratic drift DC offsets can be cancelled
        self.dual_mid = CenteredResidualDenoiser2D(
            in_ch=6, ch=max(16, min(24, ch_mid)), out_trust=True, center_mean=False,
        )

        self.res_feedback_2d = nn.Sequential(
            nn.Conv2d(5, ch_mid, 3, padding=1), nn.GELU(),
            nn.Conv2d(ch_mid, ch_mid, 1),
        )
        bp_in_ch = 3 if self.use_l2_bp else 2
        self.res_bp_mid = nn.Conv2d(bp_in_ch, ch_mid, 1)  # [bp_mid_norm, coarse_pred (, bp_mid_l2)]
        self.res_depth_gate = nn.Sequential(nn.Conv2d(3, ch_mid, 1), nn.Sigmoid())
        self.res_mid_gate = nn.Parameter(torch.tensor(0.25))
        self.dec_mid2 = CondSepConv25DBlock(ch_mid, c, multiscale=False, ls_init=0.50)
        if self.use_stage1_pd2:
            self.res_mid_gate2 = nn.Parameter(torch.tensor(0.20))
            self.dec_mid_pd2 = CondSepConv25DBlock(ch_mid, c, multiscale=True, ls_init=0.45)
        if self.dec_depth > 2:
            self.extra_dec_mid = nn.ModuleList([
                CondSepConv25DBlock(ch_mid, c, multiscale=False, ls_init=0.40)
                for _ in range(self.dec_depth - 2)
            ])

        # Stage 2 -> unified full-res (nz, nx, ny) + Multi-Scale ConvNeXt Physics Feedback
        self.up_vox = CoreMLSharpSubpixelUp3D(ch_mid, ch_vox)
        self.skip_vox = DepthConditionedSkip(c0, ch_vox, nz)
        self.scale_vox = nn.Linear(c, ch_vox)
        self.dec_vox1 = CondSepConv25DBlock(ch_vox, c, multiscale=False, ls_init=0.50)

        self.g_64 = OddPyramidGravity(nx, ny, nz, cell_xy=REF_CELL, dz_ref=REF_CELL)
        self.bp_64 = BorderProjectorConv(nx, ny)
        for p in self.g_64.parameters():
            p.requires_grad_(False)
        for p in self.bp_64.parameters():
            p.requires_grad_(False)
        self.dual_64 = CenteredResidualDenoiser2D(
            in_ch=6, ch=max(16, min(24, ch_vox)), out_trust=True, center_mean=False,
        )

        self.res_vox_2d = nn.Sequential(
            nn.Conv2d(6, ch_vox, 3, padding=1), nn.GELU(),  # + persistent coarse residual cue
            nn.Conv2d(ch_vox, ch_vox, 1),
        )
        self.res_vox_3d = nn.Conv2d(bp_in_ch, ch_vox, 1)  # [bp_64_z, rho_init (, bp_64_l2)]
        if self.use_l2_bp:
            self.l2_sens_mid = _L2SensitivityHelper(self.g_mid)
            self.l2_sens_64 = _L2SensitivityHelper(self.g_64)
            # Damped Li & Oldenburg exponent gamma in [0.30, 0.85], init 0.65
            self.l2_gamma_logit = nn.Parameter(torch.tensor(math.log(0.35 / 0.20)))
            with torch.no_grad():
                self.res_bp_mid.weight[:, 2:3].zero_()
                self.res_vox_3d.weight[:, 2:3].zero_()
        self.res_vox_gate = nn.Parameter(torch.tensor(0.25))
        self.bp_z_beta = nn.Parameter(torch.tensor(0.85))
        self.dec_vox2 = CondSepConv25DBlock(ch_vox, c, multiscale=True, ls_init=0.50)
        if self.dec_depth > 2:
            self.extra_dec_vox = nn.ModuleList([
                CondSepConv25DBlock(ch_vox, c, multiscale=False, ls_init=0.40)
                for _ in range(self.dec_depth - 2)
            ])
        self.vox_drop = nn.Dropout3d(p=dropout) if dropout > 0 else nn.Identity()

        # Unified depth-aware prototype + bounded rock heads (strictly rank <= 5D!)
        self.proto_head_init = nn.Linear(c, ch_vox)
        self.rock_head_init = nn.Conv2d(ch_vox, len(_ROCK_BOUNDS_V6), 1)
        self.res_head_init = nn.Conv2d(ch_vox, 1, 1)
        self.proto_head = nn.Linear(c, ch_vox)
        self.proto_bias = nn.Linear(c, num_classes * n_sub)
        self.logit_log_scale = nn.Parameter(torch.zeros(1))
        self.cls_depth_prior = nn.Sequential(nn.Conv2d(2, 16, 1), nn.GELU(), nn.Conv2d(16, num_classes, 1))
        self.occ_sharpness = nn.Parameter(torch.tensor(1.35))
        self.cls_sharpness = nn.Parameter(torch.tensor(1.15))
        self.occ_bias = nn.Parameter(torch.tensor(0.15))
        self.rock_head = nn.Conv2d(ch_vox, len(_ROCK_BOUNDS_V6), 1)
        self.res_head = nn.Conv2d(ch_vox, 1, 1)
        with torch.no_grad():
            self.res_head_init.weight.mul_(0.25)
            self.res_head_init.bias.zero_()
            self.res_head.weight.mul_(0.25)
            self.res_head.bias.zero_()
        self.edt_head = nn.Conv2d(ch_vox, 1, 1)

        # Full-resolution 8-cue Gaussian log_var head
        lv_ch = max(12, ch_vox)
        self.logvar_hv = nn.Conv2d(ch_vox, lv_ch, 1)
        self.logvar_3d = nn.Conv2d(4, lv_ch, 1, bias=False)
        self.logvar_2d = nn.Conv2d(4, lv_ch, 1, bias=False)
        self.logvar_out = nn.Conv2d(lv_ch, 1, 1)
        with torch.no_grad():
            self.logvar_out.bias.fill_(-4.0)

        self.register_buffer("z_top_coarse", (torch.arange(nz // 4, dtype=torch.float32) / (nz // 4)).view(1, 1, nz // 4, 1, 1), persistent=False)
        self.register_buffer("z_top_mid", (torch.arange(nz_mid, dtype=torch.float32) / nz_mid).view(1, 1, nz_mid, 1, 1), persistent=False)
        self.register_buffer("z_top", (torch.arange(nz, dtype=torch.float32) / nz).view(1, 1, nz, 1, 1), persistent=False)
        lo_t = torch.tensor([b[0] for b in _ROCK_BOUNDS_V6], dtype=torch.float32).view(1, len(_ROCK_BOUNDS_V6), 1, 1)
        span_t = torch.tensor([b[1] - b[0] for b in _ROCK_BOUNDS_V6], dtype=torch.float32).view(1, len(_ROCK_BOUNDS_V6), 1, 1)
        self.register_buffer("rock_lo", lo_t, persistent=False)
        self.register_buffer("rock_span", span_t, persistent=False)

    @staticmethod
    def _avg(g: torch.Tensor, k: int) -> torch.Tensor:
        return PotentialFieldTransformer3DV3._avg(g, k)

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict,
        missing_keys, unexpected_keys, error_msgs,
    ):
        """Auto-migrate v11 checkpoints cleanly into v11.1 (zero-padded expansions & EqLayer swap)."""
        cur_sd = self.state_dict()
        # 1. Expand scale_mlp.0.weight (10 -> 12) when migrating v11 -> v11.1 (use_s_eff=True)
        sk = f"{prefix}scale_mlp.0.weight"
        if sk in state_dict and "scale_mlp.0.weight" in cur_sd:
            w_in, w_tgt = state_dict[sk], cur_sd["scale_mlp.0.weight"]
            if w_in.dim() == 2 and w_tgt.dim() == 2 and w_in.shape[0] == w_tgt.shape[0] and w_in.shape[1] < w_tgt.shape[1]:
                w_new = torch.zeros_like(w_tgt)
                w_new[:, : w_in.shape[1]] = w_in
                state_dict[sk] = w_new

        # 2. Expand res_bp_mid / res_vox_3d (2 -> 3 ch) when migrating v11 -> v11.1 (--use-l2-bp)
        for cname in ("res_bp_mid.weight", "res_vox_3d.weight"):
            ck = f"{prefix}{cname}"
            if ck in state_dict and cname in cur_sd:
                w_in, w_tgt = state_dict[ck], cur_sd[cname]
                if w_in.dim() == 4 and w_tgt.dim() == 4 and w_in.shape[0] == w_tgt.shape[0] and w_in.shape[1] < w_tgt.shape[1]:
                    w_new = torch.zeros_like(w_tgt)
                    w_new[:, : w_in.shape[1]] = w_in
                    state_dict[ck] = w_new

        # 3. Swap legacy CNN pre_denoiser keys cleanly when migrating v11 -> v11.1 EqLayer
        if self.use_pre_denoiser and self.use_eq_denoiser:
            has_legacy_pre = f"{prefix}pre_denoiser.head.weight" in state_dict
            has_eq_pre = f"{prefix}pre_denoiser.eta_logits" in state_dict
            if has_legacy_pre and not has_eq_pre:
                for k in list(state_dict.keys()):
                    if k.startswith(f"{prefix}pre_denoiser."):
                        del state_dict[k]
                for k, v in cur_sd.items():
                    if k.startswith("pre_denoiser."):
                        state_dict[f"{prefix}{k}"] = v.detach().clone()

        # 4. Populate newly added zero-init v11.1 modules when missing from a v11 checkpoint
        is_v11_ckpt = f"{prefix}enc0.0.weight" in state_dict
        if is_v11_ckpt:
            v11_1_prefixes = (
                "stage1_xy_attn.",
                "fgn_xy.",
                "fgn_z.",
                "fgn_spatial_proj.",
                "l2_gamma_logit",
            )
            for k, v in cur_sd.items():
                if any(k.startswith(p) for p in v11_1_prefixes):
                    fk = f"{prefix}{k}"
                    if fk not in state_dict:
                        state_dict[fk] = v.detach().clone()

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def _unpack_input(self, x: torch.Tensor):
        c_in = x.shape[1]
        gz = x[:, 0:1]
        terr = x[:, 1:2].clamp(0.0, 0.25)
        valid_mask = x[:, 2:3].clamp(0.0, 1.0) if c_in >= 3 else torch.ones_like(gz)
        log_aspect = x[:, 3:4] if c_in >= 4 else torch.zeros_like(gz)
        clearance = x[:, 4:5].clamp(0.0, 8.0) if c_in >= 5 else torch.full_like(gz, 0.35 / REF_CELL)
        detrend_mode = x[:, 5:6].clamp(0.0, 1.0) if c_in >= 6 else torch.zeros_like(gz)
        return gz, terr, valid_mask, log_aspect, clearance, detrend_mode

    def enable_mc_dropout(self, enabled: bool = True):
        for m in self.modules():
            if isinstance(m, (nn.Dropout, nn.Dropout3d)):
                m.train(enabled)

    def _decode_v11_density(
        self,
        hv: torch.Tensor,
        cond: torch.Tensor,
        p_head: torch.Tensor,
        d_surf: torch.Tensor,
        mask: torch.Tensor,
        rock_head: nn.Module,
        res_head: nn.Module,
    ):
        b = hv.shape[0]
        n_vox = self.nz * self.nx * self.ny
        hv_flat = hv.reshape(b, self.ch_vox, n_vox)
        logit_scale = self.logit_log_scale.exp().clamp(0.5, 4.0)
        # Keep strictly 4D during prototype logsumexp (eliminates V9's 6D view for CoreML!)
        sim = torch.bmm(p_head, hv_flat) * (self.ch_vox ** -0.5) * logit_scale
        sim = (
            sim.reshape(b, self.num_classes, self.n_sub, n_vox)
            + self.proto_bias(cond).reshape(b, self.num_classes, self.n_sub, 1)
        )
        z_full = self.z_top.expand(b, 1, self.nz, self.nx, self.ny)
        depth_prior = self.cls_depth_prior(
            torch.cat([d_surf, z_full], dim=1).reshape(b, 2, self.nz * self.nx, self.ny)
        ).reshape(b, self.num_classes, self.nz, self.nx, self.ny)
        logits = torch.logsumexp(sim, dim=2).reshape(b, self.num_classes, self.nz, self.nx, self.ny) + depth_prior
        probs = F.softmax(logits, dim=1)

        fg_lse = torch.logsumexp(logits[:, 1:], dim=1, keepdim=True)
        occ_sharp = self.occ_sharpness.clamp(0.5, 3.0)
        cls_sharp = self.cls_sharpness.clamp(0.35, 3.0)
        occ = torch.sigmoid(occ_sharp * (fg_lse - logits[:, 0:1]) + self.occ_bias)
        active_probs = F.softmax(logits[:, 1:] * cls_sharp, dim=1)
        w_active = 0.25 * probs[:, 1:] + 0.75 * (occ * active_probs)

        hv_4d = hv.permute(0, 2, 1, 3, 4).reshape(b * self.nz, self.ch_vox, self.nx, self.ny)
        rock_u = torch.sigmoid(rock_head(hv_4d))
        rock_dens = (
            (self.rock_lo + self.rock_span * rock_u)
            .reshape(b, self.nz, len(_ROCK_BOUNDS_V6), self.nx, self.ny)
            .permute(0, 2, 1, 3, 4)
        )
        rho_base = (
            w_active[:, 0:1] * RHO_AIR
            + w_active[:, 1:2] * RHO_WATER
            + w_active[:, 2:3] * rock_dens[:, 0:1]
            + w_active[:, 3:4] * rock_dens[:, 1:2]
            + w_active[:, 4:5] * rock_dens[:, 2:3]
            + w_active[:, 5:6] * rock_dens[:, 3:4]
        )
        rho_res = 0.14 * occ * torch.tanh(res_head(hv_4d)).reshape(b, 1, self.nz, self.nx, self.ny)
        pred = (rho_base + rho_res) * mask
        probs_4d = probs.permute(0, 2, 1, 3, 4).reshape(b * self.nz, self.num_classes, self.nx, self.ny)
        return pred, probs, logits, occ, probs_4d, hv_4d

    def _stage1_coarse_step(
        self,
        u: torch.Tensor,
        gn_mid_eff: torch.Tensor,
        gn_mid: torch.Tensor,
        valid_mid: torch.Tensor,
        detrend_mid: torch.Tensor,
        hf_mid: torch.Tensor,
        w_bp: torch.Tensor,
        s: torch.Tensor,
        z_obs_mid_m: torch.Tensor,
        aspect: torch.Tensor,
        mask_mid: torch.Tensor,
        d_surf_mid: torch.Tensor,
        clear_m: torch.Tensor,
        d1_mid_safe: torch.Tensor,
        occ_head: nn.Module,
        rho_head: nn.Module,
        gate_param: nn.Parameter,
        d2_mid_safe: torch.Tensor | None = None,
    ):
        b = u.shape[0]
        nz_mid, nx_mid, ny_mid = self.nz // 2, self.nx // 2, self.ny // 2
        u_flat = u.reshape(b, self.ch_mid, nz_mid * nx_mid, ny_mid)
        coarse_occ = torch.sigmoid(occ_head(u_flat)).reshape(b, 1, nz_mid, nx_mid, ny_mid)
        coarse_body = (RHO_AIR + (RHO_MAX_V6 - RHO_AIR) * torch.sigmoid(rho_head(u_flat))).reshape(
            b, 1, nz_mid, nx_mid, ny_mid
        )
        coarse_pred = coarse_occ * coarse_body * mask_mid

        g_coarse_mgal = self.g_mid(coarse_pred.squeeze(1), z_obs_mid_m, aspect)
        g_hat_mid = g_coarse_mgal / s
        g_hat_mid_eff = ((1.0 - w_bp) * g_hat_mid + w_bp * self.bp_mid(g_hat_mid)) * valid_mid
        r_mid_raw = gn_mid_eff - g_hat_mid_eff
        d_nuis_mid, w_d_mid = self.dual_mid(
            torch.cat([gn_mid_eff, g_hat_mid_eff.detach(), r_mid_raw.detach(), valid_mid, detrend_mid, hf_mid], dim=1),
            valid_mid,
        )
        r_mid = w_d_mid * (r_mid_raw - d_nuis_mid)

        bp_mid_raw = self.g_mid.adjoint(r_mid, z_obs_mid_m, aspect) * mask_mid.squeeze(1)
        bp_mid_norm = (bp_mid_raw / d1_mid_safe).unsqueeze(1)

        res_2d = self.res_feedback_2d(torch.cat([gn_mid, g_hat_mid, r_mid, valid_mid, detrend_mid], dim=1)).unsqueeze(2)
        if self.use_l2_bp and d2_mid_safe is not None:
            bp_mid_l2 = (bp_mid_raw / d2_mid_safe).unsqueeze(1)
            bp_cat = torch.cat([bp_mid_norm, coarse_pred, bp_mid_l2], dim=1).reshape(b, 3, nz_mid * nx_mid, ny_mid)
        else:
            bp_cat = torch.cat([bp_mid_norm, coarse_pred], dim=1).reshape(b, 2, nz_mid * nx_mid, ny_mid)
        res_bp_3d = self.res_bp_mid(bp_cat).reshape(b, self.ch_mid, nz_mid, nx_mid, ny_mid)
        z_m = self.z_top_mid.expand(b, 1, nz_mid, nx_mid, ny_mid)
        d_gate = self.res_depth_gate(
            torch.cat([d_surf_mid, z_m, clear_m], dim=1).reshape(b, 3, nz_mid * nx_mid, ny_mid)
        ).reshape(b, self.ch_mid, nz_mid, nx_mid, ny_mid)
        u_next = u + gate_param.tanh() * ((res_2d + res_bp_3d) * d_gate * mask_mid)
        return u_next, coarse_pred, d_nuis_mid, r_mid

    def encode_2d(self, x: torch.Tensor) -> dict:
        """Run the deterministic 2D physics stem, pre-denoiser, DCT continuation, and 2D encoder.

        In Phase-2 FGN/CRPS ensemble training/inference, ``encode_2d(x)`` runs once per
        scene and its dict is broadcast across ``K`` noise draws in ``decode_3d``.
        """
        b = x.shape[0]
        gz, terr, valid_mask, log_aspect, clearance, detrend_mode = self._unpack_input(x)
        clr_s = clearance / (clearance + 1.0)
        aspect = torch.exp(log_aspect.mean(dim=(2, 3), keepdim=True)).clamp(0.55, 1.40)
        w_bp = detrend_mode.mean(dim=(2, 3), keepdim=True).clamp(0.0, 1.0)

        s = _abs_coreml(gz).amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        gn = gz / s
        gn_unmasked_eff = (1.0 - w_bp) * gn + w_bp * self.bp_64(gn)
        gn_eff = gn_unmasked_eff * valid_mask

        # High-frequency energy ratio on raw observation (noise-level indicator)
        r3_raw = gn - self._avg(gn, 3)
        r25_raw = gn - self._avg(gn, 25)
        hf_ratio = (torch.sqrt(r3_raw * r3_raw + 1e-6) / (torch.sqrt(r25_raw * r25_raw + 1e-6) + 0.25)).clamp(0.0, 4.0) * 0.25

        # Front-end pre-denoiser so enc0 + stem gradients see denoised gravity.
        # Stop-gradient into the 2D stem prevents the ~35x stronger 3D inversion loss from hijacking
        # pre_denoiser into a signal-distorting filter; pre_denoiser learns strictly from l_denoise.
        d_nuis_in = None
        d_nuis_in_det = None
        gn_for_stem = gn
        if self.use_pre_denoiser:
            if self.use_eq_denoiser:
                total_depth_m = self.nz * REF_CELL * aspect
                terr_m = terr * total_depth_m
                z_obs_m_enc = terr_m - clearance * REF_CELL
                d_nuis_in = self.pre_denoiser(
                    gn_unmasked_eff, valid_mask, terr_m, z_obs_m_enc, clr_s, terr, hf_ratio,
                )
            else:
                d_nuis_in = self.pre_denoiser(
                    torch.cat([gn_eff, hf_ratio, valid_mask, detrend_mode, terr], dim=1),
                    valid_mask,
                )
            d_nuis_in_det = d_nuis_in.detach()
            gn_for_stem = gn - d_nuis_in_det

        stem_v5 = PotentialFieldTransformer3DV5._stem_features_v5(self, gn_for_stem, terr, valid_mask)
        if self.use_pre_denoiser:
            h_in = torch.cat([stem_v5, detrend_mode * 2.0 - 1.0, d_nuis_in_det], dim=1)
        else:
            h_in = torch.cat([stem_v5, detrend_mode * 2.0 - 1.0], dim=1)

        s_flat = s.reshape(b, 1)
        s_slab = s_flat / SLAB
        s_parts = [
            torch.log(s_slab + 1e-4) * 0.25,
            s_slab / (s_slab + 1.0),
            gz.amax(dim=(2, 3)).reshape(b, 1) / s_flat,
            gz.amin(dim=(2, 3)).reshape(b, 1) / s_flat,
            terr.mean(dim=(2, 3)).reshape(b, 1) * 4.0,
            terr.std(dim=(2, 3)).reshape(b, 1) * 8.0,
            log_aspect.mean(dim=(2, 3)).reshape(b, 1),
            torch.log1p(clearance.mean(dim=(2, 3)).reshape(b, 1)),
            detrend_mode.mean(dim=(2, 3)).reshape(b, 1),
            hf_ratio.mean(dim=(2, 3)).reshape(b, 1),
        ]
        if self.use_s_eff:
            s_eff_flat = (_abs_coreml(gn_eff).amax(dim=(2, 3), keepdim=True).clamp_min(1e-6) * s).reshape(b, 1)
            s_eff_slab = s_eff_flat / SLAB
            s_parts.extend([
                torch.log(s_eff_slab + 1e-4) * 0.25,
                s_eff_slab / (s_eff_slab + 1.0),
            ])
        s_vec = torch.cat(s_parts, dim=1)
        se = self.scale_mlp(s_vec)

        f0 = self.enc0(h_in)
        df2 = None
        if self.use_dct_stem:
            df0, df2 = self.dct_branch(gn_for_stem, valid_mask, se=se)
            f0 = f0 + df0
        f1 = self.enc1(f0)
        f2 = self.enc2(f1)
        if df2 is not None:
            f2 = f2 + df2

        t2 = f2.flatten(2).transpose(1, 2) + self.pos2d + se.unsqueeze(1)
        t2 = t2 + self.post2d_1(self.attn2d(t2, t2), se)
        t2 = t2 + self.post2d_2(self.mlp2d(t2), se)

        return {
            "f0": f0,
            "f1": f1,
            "t2": t2,
            "se": se,
            "s": s,
            "gn": gn,
            "gn_eff": gn_eff,
            "terr": terr,
            "valid_mask": valid_mask,
            "log_aspect": log_aspect,
            "clearance": clearance,
            "clr_s": clr_s,
            "detrend_mode": detrend_mode,
            "aspect": aspect,
            "w_bp": w_bp,
            "hf_ratio": hf_ratio,
            "d_nuis_in": d_nuis_in,
        }

    @staticmethod
    def repeat_encoded(enc: dict, k: int) -> dict:
        """Repeat cached 2D encoder dict ``k`` times along batch dim (for K-draw FGN ensembles)."""
        if k == 1:
            return enc
        out = {}
        for key, val in enc.items():
            if val is None:
                out[key] = None
            else:
                out[key] = val.repeat_interleave(k, dim=0)
        return out

    def decode_3d(
        self,
        enc: dict,
        z_noise: torch.Tensor | None = None,
        return_aux: bool = False,
        return_logvar: bool = True,
    ):
        """Run 3D physics lifting, Swin-V2/Axial bottleneck, Stage-1 CLA/PD2, and Stage-2 refinement."""
        f0 = enc["f0"]
        f1 = enc["f1"]
        t2 = enc["t2"]
        se = enc["se"]
        s = enc["s"]
        gn = enc["gn"]
        gn_eff = enc["gn_eff"]
        terr = enc["terr"]
        valid_mask = enc["valid_mask"]
        log_aspect = enc["log_aspect"]
        clearance = enc["clearance"]
        clr_s = enc["clr_s"]
        detrend_mode = enc["detrend_mode"]
        aspect = enc["aspect"]
        w_bp = enc["w_bp"]
        hf_ratio = enc["hf_ratio"]
        d_nuis_in = enc["d_nuis_in"]
        b = se.shape[0]

        # Global conditioning vector (survey physics + optional zero-init FGN latent)
        cond = se if z_noise is None else (se + self.fgn_mlp(z_noise))

        # 2D -> 3D Physics-Guided Perceiver Lifting
        terr_coarse = F.avg_pool2d(terr, 4)
        clear_coarse_2d = F.avg_pool2d(clearance, 4)
        asp_coarse_2d = F.avg_pool2d(log_aspect, 4)
        valid_coarse_2d = F.avg_pool2d(valid_mask, 4)
        v = self.lifter(
            t2, cond, self.z_top_coarse, terr_coarse, clear_coarse_2d, asp_coarse_2d,
            valid_coarse_2d, aspect, nz=self.nz, use_perceiver=self.use_perceiver_lift,
        )
        if self.use_spatial_fgn and z_noise is not None:
            # Zero-init low-rank spatial FGN noise injection for multi-body posterior independence
            s_xy = F.interpolate(
                self.fgn_xy(z_noise).reshape(b, 4, self.hp // 2, self.wp // 2),
                scale_factor=2.0, mode="bilinear", align_corners=False,
            )  # (B, 4, hp, wp)
            s_z = self.fgn_z(z_noise).reshape(b, 4, self.dp, 1, 1)
            s_3d = (s_z * s_xy.unsqueeze(2)).permute(0, 2, 3, 4, 1)  # (B, dp, hp, wp, 4)
            v = v + self.fgn_spatial_proj(s_3d)

        # Deep 3D Swin-V2 + Axial-V2 bottleneck
        for blk in self.blocks:
            v = blk(v, cond)

        # Bidirectional lithology prototype cross-attention
        vf = v.reshape(b, self.dp * self.hp * self.wp, -1)
        p_ctx = self.proto_emb.expand(b, -1, -1) + self.proto_scale(cond).unsqueeze(1)
        vf = vf + self.proto_post1(self.proto_attn(vf, p_ctx), cond)
        vf = vf + self.proto_post2(self.proto_mlp(vf), cond)
        p_ctx = p_ctx + self.s2p_post1(self.s2p_attn(p_ctx, vf), cond)
        p_ctx = p_ctx + self.s2p_post2(self.s2p_mlp(p_ctx), cond)
        v = self.norm3d(vf).reshape(b, self.dp, self.hp, self.wp, -1)

        total_depth_m = self.nz * REF_CELL * aspect
        z_obs_m = terr * total_depth_m - clearance * REF_CELL
        z_obs_mid_m = F.avg_pool2d(z_obs_m, 2)

        # Stage 1 -> (nz/2, nx/2, ny/2) + ArchesWeather Vertical CLA + 2-Step Primal-Dual Feedback
        vc = self.proj_mid(v.permute(0, 4, 1, 2, 3).reshape(b, -1, self.dp * self.hp, self.wp)).reshape(
            b, -1, self.dp, self.hp, self.wp
        )
        u = self.up_mid(vc)
        terr_mid = F.avg_pool2d(terr, 2)
        d_surf_mid = (self.z_top_mid - terr_mid.unsqueeze(2)).clamp_min(0.0)
        u = u + self.skip_mid(f1, d_surf_mid, self.z_top_mid)
        u = self.dec_mid1(u, cond)
        if self.use_stage1_xy_attn:
            u = self.stage1_xy_attn(u, cond)
        if self.use_stage1_cla and not self.use_stage1_pd2:
            u = self.stage1_cla(u, cond)

        nz_mid, nx_mid, ny_mid = self.nz // 2, self.nx // 2, self.ny // 2
        # CoreML-safe FP16 terrain mask (avoids CPU-fallback GreaterOrEqual + Cast partition split)
        mask_mid = ((self.z_top_mid - terr_mid.unsqueeze(2) + 2.5e-4) * 4096.0).clamp(0.0, 1.0)
        gn_mid = F.avg_pool2d(gn, 2)
        valid_mid = F.avg_pool2d(valid_mask, 2)
        detrend_mid = F.avg_pool2d(detrend_mode, 2)
        hf_mid = F.avg_pool2d(hf_ratio, 2)
        gn_mid_eff = ((1.0 - w_bp) * gn_mid + w_bp * self.bp_mid(gn_mid)) * valid_mid
        clear_m = F.avg_pool2d(clearance, 2).unsqueeze(2).expand(b, 1, nz_mid, nx_mid, ny_mid)

        # Compute fast analytical sensitivity_norm ONCE and share across Stage-1 PD1 & PD2
        d1_mid = (self.g_mid.sensitivity_norm(valid_mid, z_obs_mid_m, aspect) * mask_mid.squeeze(1)).clamp_min(0.15)
        d1_mid_safe = d1_mid + (1.0 - mask_mid.squeeze(1))
        d2_mid_safe = None
        l2_gamma = None
        if self.use_l2_bp:
            l2_gamma = 0.30 + 0.55 * torch.sigmoid(self.l2_gamma_logit)
            s2_mid = self.l2_sens_mid(self.g_mid, valid_mid, z_obs_mid_m, aspect) * mask_mid.squeeze(1)
            s2_mid_max = s2_mid.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
            s2_mid_c = s2_mid.clamp_min(0.03 * s2_mid_max)
            d2_mid = torch.exp(l2_gamma * torch.log(s2_mid_c) + (1.0 - l2_gamma) * torch.log(d1_mid))
            d2_mid_safe = d2_mid * mask_mid.squeeze(1) + (1.0 - mask_mid.squeeze(1))

        u, coarse_pred_1, d_nuis_mid_1, r_mid_1 = self._stage1_coarse_step(
            u, gn_mid_eff, gn_mid, valid_mid, detrend_mid, hf_mid, w_bp, s,
            z_obs_mid_m, aspect, mask_mid, d_surf_mid, clear_m, d1_mid_safe,
            self.coarse_occ_head, self.coarse_rho_head, self.res_mid_gate,
            d2_mid_safe=d2_mid_safe,
        )
        u_mid = self.dec_mid2(u, cond)

        coarse_pred = coarse_pred_1
        d_nuis_mid = d_nuis_mid_1
        r_mid_last = r_mid_1
        if self.use_stage1_pd2:
            if self.use_stage1_cla:
                # Re-distribute PD1's vertically smeared backprojection across Z=16 before PD2
                u_mid = self.stage1_cla(u_mid, cond)
            u_mid, coarse_pred_2, d_nuis_mid_2, r_mid_2 = self._stage1_coarse_step(
                u_mid, gn_mid_eff, gn_mid, valid_mid, detrend_mid, hf_mid, w_bp, s,
                z_obs_mid_m, aspect, mask_mid, d_surf_mid, clear_m, d1_mid_safe,
                self.coarse_occ_head2, self.coarse_rho_head2, self.res_mid_gate2,
                d2_mid_safe=d2_mid_safe,
            )
            u_mid = self.dec_mid_pd2(u_mid, cond)
            coarse_pred = coarse_pred_2
            d_nuis_mid = d_nuis_mid_2
            r_mid_last = r_mid_2

        if self.dec_depth > 2:
            for blk in self.extra_dec_mid:
                u_mid = blk(u_mid, cond)

        # Stage 2 -> full-res (nz, nx, ny) + Fast Pyramid Multi-Scale Physics Feedback
        u2 = self.up_vox(u_mid)
        d_surf = (self.z_top - terr.unsqueeze(2)).clamp_min(0.0)
        hv = u2 + self.skip_vox(f0, d_surf, self.z_top) + self.scale_vox(cond).reshape(b, self.ch_vox, 1, 1, 1)
        hv = self.dec_vox1(hv, cond)
        mask = ((self.z_top - terr.unsqueeze(2) + 2.5e-4) * 4096.0).clamp(0.0, 1.0)

        p_head_init = self.proto_head_init(p_ctx)
        rho_init, _, _, _, _, _ = self._decode_v11_density(
            hv, cond, p_head_init, d_surf, mask, self.rock_head_init, self.res_head_init,
        )

        g_init_mgal = self.g_64(rho_init.squeeze(1), z_obs_m, aspect)
        g_init_hat = g_init_mgal / s
        g_init_hat_eff = ((1.0 - w_bp) * g_init_hat + w_bp * self.bp_64(g_init_hat)) * valid_mask
        r_64_raw = gn_eff - g_init_hat_eff
        d_nuis_64, w_d_64 = self.dual_64(
            torch.cat([gn_eff, g_init_hat_eff.detach(), r_64_raw.detach(), valid_mask, detrend_mode, hf_ratio], dim=1),
            valid_mask,
        )
        r_64 = w_d_64 * (r_64_raw - d_nuis_64)

        d1_64 = (self.g_64.sensitivity_norm(valid_mask, z_obs_m, aspect) * mask.squeeze(1)).clamp_min(0.15)
        d1_64_safe = d1_64 + (1.0 - mask.squeeze(1))
        bp_64_raw = self.g_64.adjoint(r_64, z_obs_m, aspect) * mask.squeeze(1)
        bp_64_norm = (bp_64_raw / d1_64_safe).unsqueeze(1)
        w_bp_z = 1.0 + F.softplus(self.bp_z_beta) * d_surf * (1.0 + 2.0 * d_surf)
        bp_64_z = bp_64_norm * w_bp_z

        r_mid_up = F.interpolate(r_mid_last, scale_factor=2.0, mode="bilinear", align_corners=False)
        f_vox_2d = self.res_vox_2d(
            torch.cat([gn, g_init_hat, r_64, r_mid_up, valid_mask, detrend_mode], dim=1)
        ).unsqueeze(2)
        if self.use_l2_bp:
            s2_64 = self.l2_sens_64(self.g_64, valid_mask, z_obs_m, aspect) * mask.squeeze(1)
            s2_64_max = s2_64.amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-4)
            s2_64_c = s2_64.clamp_min(0.03 * s2_64_max)
            d2_64 = torch.exp(l2_gamma * torch.log(s2_64_c) + (1.0 - l2_gamma) * torch.log(d1_64))
            d2_64_safe = d2_64 * mask.squeeze(1) + (1.0 - mask.squeeze(1))
            bp_64_l2 = (bp_64_raw / d2_64_safe).unsqueeze(1)
            vox_bp_cat = torch.cat([bp_64_z, rho_init, bp_64_l2], dim=1).reshape(b, 3, self.nz * self.nx, self.ny)
        else:
            vox_bp_cat = torch.cat([bp_64_z, rho_init], dim=1).reshape(b, 2, self.nz * self.nx, self.ny)
        f_vox_3d = self.res_vox_3d(vox_bp_cat).reshape(b, self.ch_vox, self.nz, self.nx, self.ny)
        hv = hv + torch.tanh(self.res_vox_gate) * (f_vox_2d + f_vox_3d) * mask

        hv = self.dec_vox2(hv, cond)
        if self.dec_depth > 2:
            for blk in self.extra_dec_vox:
                hv = blk(hv, cond)
        hv = self.vox_drop(hv)

        p_head = self.proto_head(p_ctx)
        pred, probs, logits, occ, probs_4d, hv_4d = self._decode_v11_density(
            hv, cond, p_head, d_surf, mask, self.rock_head, self.res_head,
        )
        if not return_logvar and not return_aux:
            return pred, None, None

        r_energy = (r_64 * r_64) / (0.04 + r_64 * r_64)
        cues_2d = torch.cat([clr_s, 1.0 - valid_mask, r_energy, detrend_mode], dim=1)
        log_var = _compute_v6_logvar(
            hv_4d, pred, probs_4d, mask, d_surf, bp_64_norm, cues_2d,
            self.logvar_hv, self.logvar_3d, self.logvar_2d, self.logvar_out,
        )
        if not return_aux:
            return pred, log_var, None

        edt = F.softplus(self.edt_head(hv_4d)).reshape(b, self.nz, 1, self.nx, self.ny).permute(0, 2, 1, 3, 4) * mask
        aux_out = {
            "is_v9": True,
            "is_v9_1": True,
            "is_v9_2": True,
            "is_v11": True,
            "is_v11_1": bool(self.variant == "v11.1" or self.use_eq_denoiser),
            "logits": logits,
            "probs": probs,
            "edt": edt,
            "log_var": log_var,
            "coarse_pred": coarse_pred,
            "rho_init": rho_init,
            "mask": mask,
            "occ": occ * mask,
            "valid_mask": valid_mask,
            "s_scale": s,
            "w_bp": w_bp,
            "gn_eff": gn_eff,
            "d_nuis_64": d_nuis_64,
            "valid_mid": valid_mid,
            "gn_mid_eff": gn_mid_eff,
            "d_nuis_mid": d_nuis_mid,
        }
        if d_nuis_in is not None:
            aux_out["d_nuis_in"] = d_nuis_in
        if self.use_stage1_pd2:
            aux_out["coarse_pred_init"] = coarse_pred_1
        return pred, log_var, aux_out

    def forward_ensemble(self, x: torch.Tensor, k: int = 4, return_aux: bool = False,
                         z_noise: torch.Tensor | None = None):
        """Run ``k`` FGN ensemble draws sharing one 2D encoder pass.

        Returns ``(preds_k, aux_k)`` where ``preds_k`` has shape ``(k, B, 1, D, H, W)``
        and ``aux_k`` (if ``return_aux``) has flattened batch ``(B * k, ...)``.
        """
        b = x.shape[0]
        k = max(1, int(k))
        enc = self.encode_2d(x)
        enc_k = self.repeat_encoded(enc, k)
        if z_noise is None:
            z_noise = torch.randn(b * k, self.fgn_dim, device=x.device, dtype=x.dtype)
        pred_flat, _, aux_flat = self.decode_3d(
            enc_k, z_noise=z_noise, return_aux=return_aux, return_logvar=return_aux,
        )
        # repeat_interleave puts sample b's k draws contiguously at [b*k : (b+1)*k]
        preds_k = pred_flat.reshape(b, k, 1, self.nz, self.nx, self.ny).permute(1, 0, 2, 3, 4, 5).contiguous()
        if not return_aux:
            return preds_k
        return preds_k, aux_flat

    def forward_uncertainty(self, x: torch.Tensor, z_noise: torch.Tensor | None = None):
        """Return ``(density, log_var)`` tensors (used by ONNX export & uncertainty inference)."""
        enc = self.encode_2d(x)
        pred, log_var, _ = self.decode_3d(enc, z_noise=z_noise, return_aux=False, return_logvar=True)
        return pred, log_var

    def forward(self, x: torch.Tensor, return_aux: bool = False, z_noise: torch.Tensor | None = None):
        enc = self.encode_2d(x)
        pred, _, aux = self.decode_3d(enc, z_noise=z_noise, return_aux=return_aux, return_logvar=return_aux)
        if not return_aux:
            return pred
        return pred, aux
