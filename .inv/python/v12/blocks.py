"""Decoupled v12 physics-guided building blocks (strictly rank <= 5D, CoreML & FP16 safe)."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_swin3d import BorderProjectorConv, OddPyramidGravity, _abs_coreml
from model_v11 import AdaLNPostNorm, ScaledCosineAttention, _build_dct2_matrix


class PotentialFieldDerivativeStem2D(nn.Module):
    """Amplitude-invariant potential-field edge & depth cues computed from denoised gravity.

    Outputs 3 channels ``[1VD_norm, THDR_norm, sin(TDR)]`` using static 2D-DCT spectral
    differentiation with smooth Butterworth high-k damping and 4-cell cosine edge taper
    (100% real matmuls, CoreML MLProgram ANE safe, FP16 safe).
    """

    def __init__(self, nx: int = 64, ny: int = 64):
        super().__init__()
        self.nx, self.ny = int(nx), int(ny)
        self.register_buffer("cx", _build_dct2_matrix(nx), persistent=False)
        self.register_buffer("cy", _build_dct2_matrix(ny), persistent=False)

        kx = torch.arange(nx, dtype=torch.float32) * (math.pi / float(nx))
        ky = torch.arange(ny, dtype=torch.float32) * (math.pi / float(ny))
        kr = torch.sqrt(kx[:, None] ** 2 + ky[None, :] ** 2)
        k_norm = kr / math.pi
        butter = 1.0 / (1.0 + (kr / 1.65) ** 4)
        filt_1vd = (k_norm * butter).reshape(1, 1, nx, ny)
        filt_1vd[0, 0, 0, 0] = 0.0
        self.register_buffer("filt_1vd", filt_1vd, persistent=False)

        def _taper_1d(n: int, m: int = 4) -> torch.Tensor:
            w = torch.ones(n, dtype=torch.float32)
            m_eff = min(m, n // 4)
            if m_eff > 0:
                idx = torch.arange(m_eff, dtype=torch.float32)
                ramp = 0.5 - 0.5 * torch.cos(math.pi * (idx + 0.5) / float(m_eff))
                w[:m_eff] = ramp
                w[-m_eff:] = ramp.flip(0)
            return w

        taper_2d = (_taper_1d(nx)[:, None] * _taper_1d(ny)[None, :]).reshape(1, 1, nx, ny)
        self.register_buffer("edge_taper", taper_2d, persistent=False)

        kx_sobel = torch.tensor(
            [[-0.125, -0.25, -0.125], [0.0, 0.0, 0.0], [0.125, 0.25, 0.125]], dtype=torch.float32
        ).view(1, 1, 3, 3)
        ky_sobel = kx_sobel.transpose(2, 3).contiguous()
        self.register_buffer("kx_sobel", kx_sobel, persistent=False)
        self.register_buffer("ky_sobel", ky_sobel, persistent=False)

    def forward(self, g: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        spec = torch.matmul(torch.matmul(self.cx, g), self.cy.transpose(-2, -1))
        vd1 = torch.matmul(torch.matmul(self.cx.transpose(-2, -1), spec * self.filt_1vd), self.cy)
        vd1 = vd1 * self.edge_taper * valid_mask

        g_pad = F.pad(g, (1, 1, 1, 1), mode="replicate")
        gx = F.conv2d(g_pad, self.kx_sobel) * valid_mask
        gy = F.conv2d(g_pad, self.ky_sobel) * valid_mask
        thdr = (torch.sqrt(gx * gx + gy * gy + 1e-4) - 1e-2).clamp_min(0.0) * valid_mask

        vd1_rms = torch.sqrt((vd1 * vd1).mean(dim=(2, 3), keepdim=True) + 1e-4)
        thdr_rms = torch.sqrt((thdr * thdr).mean(dim=(2, 3), keepdim=True) + 1e-4)
        vd1_n = (vd1 / vd1_rms).clamp(-4.0, 4.0) * 0.25
        thdr_n = (thdr / thdr_rms).clamp(0.0, 4.0) * 0.25
        sin_tdr = (vd1 / torch.sqrt(vd1 * vd1 + thdr * thdr + 1e-4)) * valid_mask
        return torch.cat([vd1_n, thdr_n, sin_tdr], dim=1)


class MetricVerticalBiasMLP(nn.Module):
    """Computes physical metric vertical attention bias ``(B, heads, D, D)`` from aspect & clearance."""

    def __init__(self, dp: int, heads: int):
        super().__init__()
        self.dp = int(dp)
        self.heads = int(heads)
        z = (torch.arange(dp, dtype=torch.float32) + 0.5) / float(dp)
        zi = z.view(1, dp, 1).expand(1, dp, dp)
        zj = z.view(1, 1, dp).expand(1, dp, dp)
        self.register_buffer("zi", zi, persistent=False)
        self.register_buffer("zj", zj, persistent=False)
        self.mlp = nn.Sequential(
            nn.Linear(4, 16),
            nn.GELU(),
            nn.Linear(16, heads),
        )
        with torch.no_grad():
            self.mlp[-1].weight.mul_(0.1)
            self.mlp[-1].bias.zero_()

    def forward(self, aspect: torch.Tensor, clr_norm: torch.Tensor) -> torch.Tensor:
        b = aspect.shape[0]
        asp = aspect.reshape(b, 1, 1)
        clr_rel = clr_norm.reshape(b, 1, 1) / float(self.dp)
        zi_m = self.zi * asp
        zj_m = self.zj * asp
        dz_m = zi_m - zj_m
        abs_dz = _abs_coreml(dz_m)
        lzi = torch.log(zi_m + clr_rel + 0.05)
        lzj = torch.log(zj_m + clr_rel + 0.05)
        feats = torch.stack([dz_m, abs_dz, lzi, lzj], dim=-1)
        return self.mlp(feats).permute(0, 3, 1, 2).contiguous()


class MetricAxialV2Block3D(nn.Module):
    """Swin-V2 Axial 3D attention block with metric physical vertical distance bias."""

    def __init__(self, dim: int, heads: int, dp: int = 8, dropout: float = 0.05, ls_init: float = 0.20):
        super().__init__()
        self.dp = int(dp)
        self.heads = int(heads)
        self.attn_x = ScaledCosineAttention(dim, heads, dropout=dropout)
        self.attn_y = ScaledCosineAttention(dim, heads, dropout=dropout)
        self.attn_z = ScaledCosineAttention(dim, heads, dropout=dropout)
        self.z_bias = nn.Parameter(torch.zeros(1, heads, dp, dp))
        self.metric_z_bias = MetricVerticalBiasMLP(dp, heads)
        self.post_xy = AdaLNPostNorm(dim, dim, ls_init=ls_init)
        self.post_z = AdaLNPostNorm(dim, dim, ls_init=ls_init)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 3 * dim), nn.GELU(), nn.Linear(3 * dim, dim))
        self.post_mlp = AdaLNPostNorm(dim, dim, ls_init=ls_init)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, aspect: torch.Tensor, clr_norm: torch.Tensor) -> torch.Tensor:
        b, d, h, w, c = x.shape
        xx = x.permute(0, 1, 3, 2, 4).reshape(b * d * w, h, c)
        ax = self.attn_x(xx, xx).reshape(b, d, w, h, c).permute(0, 1, 3, 2, 4)
        xy = x.reshape(b * d * h, w, c)
        ay = self.attn_y(xy, xy).reshape(b, d, h, w, c)
        x = x + self.post_xy((ax + ay).reshape(b, d * h * w, c), cond).reshape(b, d, h, w, c)
        xz = x.permute(0, 2, 3, 1, 4).reshape(b * h * w, d, c)
        zb = self.z_bias + self.metric_z_bias(aspect, clr_norm)
        zb_exp = zb.unsqueeze(1).expand(b, h * w, self.heads, d, d).reshape(b * h * w, self.heads, d, d)
        az = self.attn_z(xz, xz, attn_bias=zb_exp).reshape(b, h, w, d, c).permute(0, 3, 1, 2, 4)
        x = x + self.post_z(az.reshape(b, d * h * w, c), cond).reshape(b, d, h, w, c)
        x = x + self.post_mlp(self.mlp(x.reshape(b, d * h * w, c)), cond).reshape(b, d, h, w, c)
        return x


class MetricVerticalCLABlock3D(nn.Module):
    """ArchesWeather Vertical CLA at (16, 32, 32) with metric physical depth & clearance bias."""

    def __init__(self, ch: int, cond_dim: int, dp: int = 16, heads: int = 4,
                 dropout: float = 0.05, ls_init: float = 0.20):
        super().__init__()
        self.dp = int(dp)
        self.heads = int(heads)
        self.attn_z = ScaledCosineAttention(ch, heads, dropout=dropout)
        self.z_bias = nn.Parameter(torch.zeros(1, heads, dp, dp))
        self.metric_z_bias = MetricVerticalBiasMLP(dp, heads)
        self.post_z = AdaLNPostNorm(ch, cond_dim, ls_init=ls_init)
        self.mlp = nn.Sequential(nn.LayerNorm(ch), nn.Linear(ch, 2 * ch), nn.GELU(), nn.Linear(2 * ch, ch))
        self.post_mlp = AdaLNPostNorm(ch, cond_dim, ls_init=ls_init)

    def forward(self, u: torch.Tensor, cond: torch.Tensor, aspect: torch.Tensor, clr_norm: torch.Tensor) -> torch.Tensor:
        b, c, d, h, w = u.shape
        uz = u.permute(0, 3, 4, 2, 1).reshape(b * h * w, d, c)
        zb = self.z_bias + self.metric_z_bias(aspect, clr_norm)
        zb_exp = zb.unsqueeze(1).expand(b, h * w, self.heads, d, d).reshape(b * h * w, self.heads, d, d)
        az = self.attn_z(uz, uz, attn_bias=zb_exp).reshape(b, h * w * d, c)
        u_flat = u.permute(0, 3, 4, 2, 1).reshape(b, h * w * d, c)
        u_flat = u_flat + self.post_z(az, cond)
        u_flat = u_flat + self.post_mlp(self.mlp(u_flat), cond)
        return u_flat.reshape(b, h, w, d, c).permute(0, 4, 3, 1, 2).contiguous()


class PolarityAmplitudeProjector(nn.Module):
    """Closed-form bounded 2x2 polarity-separated physics amplitude calibration (CoreML & FP16 safe)."""

    def __init__(self, init_gate: float = 0.50, reg: float = 0.08, max_delta: float = 0.40):
        super().__init__()
        self.reg = float(reg)
        self.max_delta = float(max_delta)
        self.gate_logit = nn.Parameter(torch.tensor(math.log(init_gate / (1.0 - init_gate))))

    def forward(
        self,
        pred: torch.Tensor,
        g_op: OddPyramidGravity,
        bp_op: BorderProjectorConv,
        gn_eff: torch.Tensor,
        d_nuis: torch.Tensor,
        s: torch.Tensor,
        w_bp: torch.Tensor,
        valid_mask: torch.Tensor,
        z_obs_m: torch.Tensor,
        aspect: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        w_proj = (w_bp * 5.0).clamp(0.0, 1.0)
        m_pos = F.relu(pred)
        m_neg = F.relu(-pred)
        gp_raw = g_op(m_pos.squeeze(1), z_obs_m, aspect) / s
        gn_raw = g_op((-m_neg).squeeze(1), z_obs_m, aspect) / s
        gp = ((1.0 - w_proj) * gp_raw + w_proj * bp_op(gp_raw)) * valid_mask
        gn = ((1.0 - w_proj) * gn_raw + w_proj * bp_op(gn_raw)) * valid_mask

        g_tgt_raw = gn_eff - d_nuis
        g_tgt = ((1.0 - w_proj) * g_tgt_raw + w_proj * bp_op(g_tgt_raw)) * valid_mask
        r = g_tgt - (gp + gn)

        # mean() (not sum()) keeps d11*d22 < 1.0 so FP16 never overflows 65504
        a11 = (gp * gp).mean(dim=(1, 2, 3), keepdim=True)
        a22 = (gn * gn).mean(dim=(1, 2, 3), keepdim=True)
        a12 = (gp * gn).mean(dim=(1, 2, 3), keepdim=True)
        b1 = (gp * r).mean(dim=(1, 2, 3), keepdim=True)
        b2 = (gn * r).mean(dim=(1, 2, 3), keepdim=True)

        e_ref = (g_tgt * g_tgt).mean(dim=(1, 2, 3), keepdim=True).clamp_min(1e-3)
        lam = self.reg * e_ref + 1e-3
        d11 = a11 + lam
        d22 = a22 + lam
        det = (d11 * d22 - a12 * a12).clamp_min(1e-4)
        da_p = ((d22 * b1 - a12 * b2) / det).clamp(-self.max_delta, self.max_delta)
        da_n = ((d11 * b2 - a12 * b1) / det).clamp(-self.max_delta, self.max_delta)

        gate = torch.sigmoid(self.gate_logit)
        alpha_p = (1.0 + gate * da_p).unsqueeze(2)
        alpha_n = (1.0 + gate * da_n).unsqueeze(2)
        return (alpha_p * m_pos - alpha_n * m_neg) * mask
