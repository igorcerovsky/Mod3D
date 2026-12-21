"""Phase-2 (`p2`) Long-Wavelength Equilibrium & Residual-Spawning Polyhedral Neural Amoeba.

Combines four geophysical innovations at minimal compute overhead:
  1. **Full-Resolution 24x24 Salience Map** (133 m spacing, ``nms_radius_m = 280 m``) so
     closely spaced ``TightCluster`` and ``FaultSplit`` anomalies separate at ``t = 0``.
  2. **Staged Residual-Driven Spawning (``ResidualSpawnHead``)**: starts with ``k_init = 3``
     primary seeds at ``t = 0``, evolves them at ``t = 1``, and spawns additional slots from
     the **long-wavelength analytical Pohanka residual** before ``t = 2`` (``3 -> 4``) and
     ``t = 3`` (``4 -> 5``) with **no XY exclusion against active bodies** (enabling
     concentric ``NestedHalo`` cores, ``VertStack`` layers, and ``SaltComplex`` caprocks).
  3. **Long-Wavelength / Short-Wavelength Residual Split & Morozov Equilibrium Gate**:
     decomposes the live residual via a separable Gaussian low-pass filter into smooth
     geological signal residual ``res_lw`` and high-frequency station noise ``sigma_noise``.
     Perimeter grow/shrink forces probe ``res_lw`` (immune to station noise jitter), and
     update step sizes are gated by how far ``rms(res_lw)`` sits above ``sigma_noise`` so
     amoebas naturally lock into a fixed-point equilibrium once long-wavelength error
     reaches the noise floor.
  4. **Continuous Step-Invariant Age Conditioning + Adaptive Stopping**: replaces discrete
     step embeddings with a smooth bounded ``age_mlp`` valid for arbitrary rollout horizons
     ``t = 1..20+``, supporting variable-depth equilibrium training (``T in [5..9]``) and
     per-scene Morozov discrepancy stopping at inference (``max_evo_steps = 10..16``).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .amoeba import (
    AmoebaConfig,
    AmoebaState,
    _fourier_basis,
    amoeba_batch_forward_gz,
    build_stacked_prism_faces,
    decode_amoeba_batch,
    sample_map_at_xy,
)
from .model_p1 import (
    PRIOR_DIM,
    PRIOR_RHO_SCALE,
    CrossBodySliceAttention,
    _ResBlock1D,
    _ResBlock2D,
    _SeedDecoderLayer,
    _gn_groups,
    _safe_logit,
    _spatial_grad_2d,
)


def _gaussian_1d_weights(sigma: float, device: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, int]:
    radius = max(1, int(math.ceil(2.5 * float(sigma))))
    xs = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    w = torch.exp(-0.5 * (xs / max(1e-4, float(sigma))) ** 2)
    w = w / w.sum()
    return w, radius


def gaussian_blur_2d(x_bchw: torch.Tensor, sigma: float = 1.35) -> torch.Tensor:
    """Boundary-safe separable 2D Gaussian low-pass filter extracting long-wavelength field signal."""
    b, c, h, w = x_bchw.shape
    w1d, rad = _gaussian_1d_weights(sigma, x_bchw.device, x_bchw.dtype)
    kh = w1d.view(1, 1, -1, 1).expand(c, 1, -1, 1)
    kw = w1d.view(1, 1, 1, -1).expand(c, 1, 1, -1)
    xh = F.conv2d(F.pad(x_bchw, (0, 0, rad, rad), mode="replicate"), kh, groups=c)
    xw = F.conv2d(F.pad(xh, (rad, rad, 0, 0), mode="replicate"), kw, groups=c)
    return xw


def estimate_noise_floor_norm(gn_b1hw: torch.Tensor, obs_rms_over_scale: torch.Tensor) -> torch.Tensor:
    """Estimate per-scene short-wavelength station noise floor (in ``scale_s``-normalized units).

    Uses an exact impulse-energy-corrected high-pass filter ``gn - G_{0.95}(gn)`` so white
    noise standard deviation is recovered unbiasedly, floored at ``0.4%`` of ``obs_rms`` on
    clean synthetic scenes.
    """
    w1d, _ = _gaussian_1d_weights(0.95, gn_b1hw.device, gn_b1hw.dtype)
    w0 = w1d[w1d.numel() // 2]
    w_sq_sum = (w1d * w1d).sum()
    c_hp = torch.sqrt((1.0 - 2.0 * (w0 * w0) + w_sq_sum * w_sq_sum).clamp_min(1e-6))

    hp = gn_b1hw - gaussian_blur_2d(gn_b1hw, sigma=0.95)
    # sqrt(pi / 2) = 1.253314 converts E[|N(0, sigma^2)|] -> sigma
    sigma_white = 1.253314 * hp.abs().mean(dim=(1, 2, 3)) / c_hp  # (B,)

    # Account for smoothing attenuation when comparing against Gaussian-smoothed LW residual (sigma=1.35)
    w_lw, _ = _gaussian_1d_weights(1.35, gn_b1hw.device, gn_b1hw.dtype)
    lw_atten = float((w_lw * w_lw).sum().item())  # 2D white-noise RMS attenuation = sum(w_lw^2)
    min_floor = 0.004 * obs_rms_over_scale
    max_floor = 0.18 * obs_rms_over_scale
    # Blend attenuated white-noise floor + mild margin for correlated geological clutter
    est = torch.maximum(min_floor, sigma_white * max(0.45, lw_atten * 1.35))
    return torch.minimum(est, max_floor)


def _concat_amoeba_states(a: AmoebaState, b: AmoebaState) -> AmoebaState:
    return AmoebaState(
        center_xy_raw=torch.cat([a.center_xy_raw, b.center_xy_raw], dim=1),
        slice_drift_xy=torch.cat([a.slice_drift_xy, b.slice_drift_xy], dim=1),
        z_top_raw=torch.cat([a.z_top_raw, b.z_top_raw], dim=1),
        dz_raw=torch.cat([a.dz_raw, b.dz_raw], dim=1),
        radial_coeffs=torch.cat([a.radial_coeffs, b.radial_coeffs], dim=1),
        rho_raw=torch.cat([a.rho_raw, b.rho_raw], dim=1),
        exist_logit=torch.cat([a.exist_logit, b.exist_logit], dim=1),
    )


def _where_amoeba_state(mask_b: torch.Tensor, new_s: AmoebaState, old_s: AmoebaState) -> AmoebaState:
    """Select ``new_s`` where ``mask_b (B,)`` is True and freeze ``old_s`` where False."""
    m2 = mask_b.view(-1, 1)
    m3 = mask_b.view(-1, 1, 1)
    m4 = mask_b.view(-1, 1, 1, 1)
    return AmoebaState(
        center_xy_raw=torch.where(m3, new_s.center_xy_raw, old_s.center_xy_raw),
        slice_drift_xy=torch.where(m4, new_s.slice_drift_xy, old_s.slice_drift_xy),
        z_top_raw=torch.where(m2, new_s.z_top_raw, old_s.z_top_raw),
        dz_raw=torch.where(m3, new_s.dz_raw, old_s.dz_raw),
        radial_coeffs=torch.where(m4, new_s.radial_coeffs, old_s.radial_coeffs),
        rho_raw=torch.where(m2, new_s.rho_raw, old_s.rho_raw),
        exist_logit=torch.where(m2, new_s.exist_logit, old_s.exist_logit),
    )


class FieldEncoder2DV2(nn.Module):
    """Scale-invariant 2D ResNet-FPN returning full-resolution ``H x W`` anomaly salience."""

    def __init__(self, d_model: int = 128, fpn_ch: int = 48):
        super().__init__()
        self.d_model = int(d_model)
        self.fpn_ch = int(fpn_ch)
        self.stem = nn.Sequential(
            nn.Conv2d(7, fpn_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(fpn_ch), fpn_ch),
            nn.SiLU(),
            _ResBlock2D(fpn_ch, fpn_ch, stride=1),
        )
        self.stage1 = nn.Sequential(
            _ResBlock2D(fpn_ch, 96, stride=2),
            _ResBlock2D(96, 96, stride=1),
        )
        self.stage2 = nn.Sequential(
            _ResBlock2D(96, d_model, stride=2),
            _ResBlock2D(d_model, d_model, stride=1),
        )
        self.tok_fuse = nn.Sequential(
            nn.Conv2d(96 + d_model, d_model, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(d_model), d_model),
            nn.SiLU(),
        )
        self.tok_pos_mlp = nn.Sequential(
            nn.Linear(2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.fpn_p0 = nn.Conv2d(fpn_ch, fpn_ch, kernel_size=1)
        self.fpn_p1 = nn.Conv2d(96, fpn_ch, kernel_size=1)
        self.fpn_p2 = nn.Conv2d(d_model, fpn_ch, kernel_size=1)
        self.fpn_out = nn.Sequential(
            nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(fpn_ch), fpn_ch),
            nn.SiLU(),
        )
        self.salience_head = nn.Sequential(
            nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(fpn_ch), fpn_ch),
            nn.SiLU(),
            nn.Conv2d(fpn_ch, 1, kernel_size=1),
        )
        nn.init.normal_(self.salience_head[-1].weight, std=0.02)
        nn.init.zeros_(self.salience_head[-1].bias)

    def forward(
        self,
        gn: torch.Tensor,
        tn: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _, h, w = gn.shape
        dev, dt = gn.device, gn.dtype
        gn_lw = gaussian_blur_2d(gn, sigma=1.15)
        dx, dy, gmag = _spatial_grad_2d(gn_lw)

        xs = torch.linspace(-1.0, 1.0, h, device=dev, dtype=dt)
        ys = torch.linspace(-1.0, 1.0, w, device=dev, dtype=dt)
        xx, yy = torch.meshgrid(xs, ys, indexing="ij")
        inp = torch.cat([
            gn, dx, dy, gmag, tn,
            xx.view(1, 1, h, w).expand(b, -1, -1, -1),
            yy.view(1, 1, h, w).expand(b, -1, -1, -1),
        ], dim=1)

        f0 = self.stem(inp)
        f1 = self.stage1(f0)
        f2 = self.stage2(f1)

        h1, w1 = f1.shape[-2:]
        f2_up1 = F.interpolate(f2, size=(h1, w1), mode="bilinear", align_corners=False)
        tok_grid = self.tok_fuse(torch.cat([f1, f2_up1], dim=1))

        tx = torch.linspace(0.5 / h1, 1.0 - 0.5 / h1, h1, device=dev, dtype=dt)
        ty = torch.linspace(0.5 / w1, 1.0 - 0.5 / w1, w1, device=dev, dtype=dt)
        txx, tyy = torch.meshgrid(tx, ty, indexing="ij")
        tok_coords = torch.stack([txx, tyy], dim=-1).reshape(1, h1 * w1, 2).expand(b, -1, -1)
        tokens = tok_grid.flatten(2).transpose(1, 2) + self.tok_pos_mlp(2.0 * tok_coords - 1.0)

        fpn = (
            self.fpn_p0(f0)
            + F.interpolate(self.fpn_p1(f1), size=(h, w), mode="bilinear", align_corners=False)
            + F.interpolate(self.fpn_p2(f2), size=(h, w), mode="bilinear", align_corners=False)
        )
        enc_map = self.fpn_out(fpn)

        sal_grid = 3.0 * gn_lw.abs() + 0.5 * gmag - 1.2 + self.salience_head(enc_map)
        salience_full = sal_grid.flatten(1)

        sx = torch.linspace(0.0, 1.0, h, device=dev, dtype=dt)
        sy = torch.linspace(0.0, 1.0, w, device=dev, dtype=dt)
        sxx, syy = torch.meshgrid(sx, sy, indexing="ij")
        sal_coords_01 = torch.stack([sxx, syy], dim=-1).reshape(1, h * w, 2).expand(b, -1, -1)
        return enc_map, tokens, sal_coords_01, salience_full, gmag


class SeedInitHeadV2(nn.Module):
    """Step ``t = 0`` full-resolution (24x24) Salience-NMS compact primary seed dropper."""

    def __init__(
        self,
        cfg: AmoebaConfig,
        k_init: int = 3,
        d_model: int = 128,
        fpn_ch: int = 48,
        n_heads: int = 4,
        nms_radius_m: float = 280.0,
    ):
        super().__init__()
        self.cfg = cfg
        self.k_init = int(k_init)
        self.d_model = int(d_model)
        self.nms_radius_m = float(nms_radius_m)

        slot_init = torch.empty(k_init, d_model)
        nn.init.orthogonal_(slot_init)
        self.slot_embed = nn.Parameter(slot_init * 0.5)

        self.enc_anchor_proj = nn.Linear(fpn_ch, d_model)
        self.anchor_pos_mlp = nn.Sequential(
            nn.Linear(3, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.layers = nn.ModuleList([
            _SeedDecoderLayer(d_model, n_heads=n_heads),
            _SeedDecoderLayer(d_model, n_heads=n_heads),
        ])
        self.ln_out = nn.LayerNorm(d_model)

        self.xy_refine = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2),
        )
        nn.init.normal_(self.xy_refine[-1].weight, std=0.02)
        nn.init.zeros_(self.xy_refine[-1].bias)

        in_d = d_model + 5
        self.head_z_top = nn.Sequential(nn.Linear(in_d, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_dz = nn.Sequential(nn.Linear(in_d, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_r0 = nn.Sequential(nn.Linear(in_d, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_rho = nn.Sequential(nn.Linear(in_d, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_exist = nn.Sequential(nn.Linear(in_d, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))

        s_u = torch.linspace(-1.0, 1.0, cfg.n_slices, dtype=torch.float32)
        self.register_buffer("seed_taper", -0.25 * (s_u * s_u))

        rho_mid = 0.5 * (cfg.rho_min + cfg.rho_max)
        rho_half = 0.5 * (cfg.rho_max - cfg.rho_min)
        self.rho_zero_raw = float(math.atanh(max(-0.95, min(0.95, -rho_mid / rho_half))))

    def _select_nms_anchors(
        self,
        salience_full: torch.Tensor,
        sal_coords_01: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, _ = salience_full.shape
        k = self.k_init
        supp_r2_m = self.nms_radius_m * self.nms_radius_m
        lx = float(self.cfg.domain_x_m)
        ly = float(self.cfg.domain_y_m)

        work = salience_full.detach().clone()
        border_mask = (
            (sal_coords_01[..., 0] < 0.06) | (sal_coords_01[..., 0] > 0.94)
            | (sal_coords_01[..., 1] < 0.06) | (sal_coords_01[..., 1] > 0.94)
        )
        work = work - 0.15 * border_mask.to(work.dtype)

        sel_idx_list: list[torch.Tensor] = []
        for _ in range(k):
            idx = work.argmax(dim=-1)
            sel_idx_list.append(idx)
            chosen_xy = sal_coords_01.gather(1, idx.view(b, 1, 1).expand(b, 1, 2))
            dx_m = (sal_coords_01[..., 0] - chosen_xy[..., 0]) * lx
            dy_m = (sal_coords_01[..., 1] - chosen_xy[..., 1]) * ly
            work = work.masked_fill((dx_m * dx_m + dy_m * dy_m) < supp_r2_m, -1e4)

        sel_idx = torch.stack(sel_idx_list, dim=1)
        sel_sal = salience_full.gather(1, sel_idx)
        sel_xy = sal_coords_01.gather(1, sel_idx.unsqueeze(-1).expand(b, k, 2))
        return sel_idx, sel_xy, sel_sal

    def forward(
        self,
        enc_map: torch.Tensor,
        tokens: torch.Tensor,
        sal_coords_01: torch.Tensor,
        salience_full: torch.Tensor,
        cond: torch.Tensor,
        obs_gz: torch.Tensor,
        gn: torch.Tensor,
        gmag: torch.Tensor,
        tn: torch.Tensor,
    ) -> tuple[AmoebaState, torch.Tensor]:
        b = tokens.shape[0]
        k = self.k_init
        s_n = self.cfg.n_slices
        n_c = self.cfg.n_radial_coeffs

        sel_idx, anchor_xy_01, anchor_sal = self._select_nms_anchors(salience_full, sal_coords_01)
        enc_flat = enc_map.flatten(2).transpose(1, 2)
        anchor_enc = enc_flat.gather(1, sel_idx.unsqueeze(-1).expand(b, k, enc_map.shape[1]))
        anchor_meta = torch.cat([2.0 * anchor_xy_01 - 1.0, anchor_sal.unsqueeze(-1)], dim=-1)

        q = (
            self.enc_anchor_proj(anchor_enc)
            + self.anchor_pos_mlp(anchor_meta)
            + self.slot_embed.unsqueeze(0)
            + cond.unsqueeze(1)
        )
        for layer in self.layers:
            q = layer(q, tokens)
        q = self.ln_out(q)

        u_xy = ((anchor_xy_01 - 0.04) / 0.92).clamp(0.03, 0.97)
        center_xy_raw = (_safe_logit(u_xy) + 0.45 * torch.tanh(self.xy_refine(q))).clamp(-5.0, 5.0)

        c_sig = torch.sigmoid(center_xy_raw)
        seed_xy_m = torch.stack([
            (0.04 + 0.92 * c_sig[..., 0]) * self.cfg.domain_x_m,
            (0.04 + 0.92 * c_sig[..., 1]) * self.cfg.domain_y_m,
        ], dim=-1)
        probe_stack = torch.cat([gn, torch.tanh(obs_gz / 5.0), gmag, tn], dim=1)
        local_f = sample_map_at_xy(probe_stack, seed_xy_m.detach(), self.cfg.domain_x_m, self.cfg.domain_y_m)

        q_loc = torch.cat([q, local_f, anchor_sal.unsqueeze(-1)], dim=-1)

        z_top_raw = -1.3 + 1.5 * torch.tanh(self.head_z_top(q_loc).squeeze(-1))
        dz_scalar = -1.9 + 1.0 * torch.tanh(self.head_dz(q_loc).squeeze(-1))
        dz_raw = dz_scalar.unsqueeze(-1).expand(b, k, s_n - 1).clone()

        a0_base = -1.95 + 0.55 * torch.tanh(self.head_r0(q_loc).squeeze(-1))
        radial_coeffs = q.new_zeros((b, k, s_n, n_c))
        radial_coeffs[:, :, :, 0] = a0_base.unsqueeze(-1) + self.seed_taper.view(1, 1, s_n)
        slice_drift_xy = q.new_zeros((b, k, s_n, 2))

        rho_raw = (
            self.rho_zero_raw
            + 1.6 * torch.tanh(self.head_rho(q_loc).squeeze(-1))
            + 0.75 * local_f[..., 0]
        ).clamp(-3.5, 3.5)
        exist_logit = (
            self.head_exist(q_loc).squeeze(-1)
            + 1.5 * (local_f[..., 0].abs() - 0.25)
        ).clamp(-5.0, 5.0)

        state0 = AmoebaState(
            center_xy_raw=center_xy_raw,
            slice_drift_xy=slice_drift_xy,
            z_top_raw=z_top_raw,
            dz_raw=dz_raw,
            radial_coeffs=radial_coeffs,
            rho_raw=rho_raw,
            exist_logit=exist_logit,
        )
        return state0, q


class ResidualSpawnHead(nn.Module):
    """Long-wavelength residual-driven seed spawner with host query cross-attention."""

    def __init__(
        self,
        cfg: AmoebaConfig,
        d_model: int = 128,
        fpn_ch: int = 48,
        res_ch: int = 48,
        n_heads: int = 4,
        max_spawns: int = 4,
    ):
        super().__init__()
        self.cfg = cfg
        self.d_model = int(d_model)

        # Input: [res_lw, res_norm, gn, res_lw_dx, res_lw_dy, tn, enc_map] = 6 + fpn_ch
        self.res_sal_cnn = nn.Sequential(
            nn.Conv2d(6 + fpn_ch, res_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(res_ch), res_ch),
            nn.SiLU(),
            _ResBlock2D(res_ch, res_ch, stride=1),
        )
        self.res_sal_out = nn.Conv2d(res_ch, 1, kernel_size=1)
        nn.init.normal_(self.res_sal_out.weight, std=0.02)
        nn.init.zeros_(self.res_sal_out.bias)

        self.spawn_slot_embed = nn.Embedding(max_spawns, d_model)
        self.peak_feat_proj = nn.Sequential(
            nn.Linear(res_ch + fpn_ch + 5, d_model),  # [rs, enc, ax, ay, peak_sal, lw_rms, lw_excess]
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.ln_q = nn.LayerNorm(d_model)
        self.ln_kv = nn.LayerNorm(d_model)
        self.host_cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.ln_out = nn.LayerNorm(d_model)

        self.xy_refine = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2),
        )
        nn.init.normal_(self.xy_refine[-1].weight, std=0.02)
        nn.init.zeros_(self.xy_refine[-1].bias)

        # Probes at peak: [res_lw, res_norm, gn, res_lw_gmag, tn, peak_sal, lw_excess] = 7
        in_d = d_model + 7
        self.head_z_top = nn.Sequential(nn.Linear(in_d, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_dz = nn.Sequential(nn.Linear(in_d, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_r0 = nn.Sequential(nn.Linear(in_d, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_rho = nn.Sequential(nn.Linear(in_d, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_exist = nn.Sequential(nn.Linear(in_d, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        nn.init.constant_(self.head_exist[-1].bias, -0.5)

        s_u = torch.linspace(-1.0, 1.0, cfg.n_slices, dtype=torch.float32)
        self.register_buffer("seed_taper", -0.25 * (s_u * s_u))

        rho_mid = 0.5 * (cfg.rho_min + cfg.rho_max)
        rho_half = 0.5 * (cfg.rho_max - cfg.rho_min)
        self.rho_zero_raw = float(math.atanh(max(-0.95, min(0.95, -rho_mid / rho_half))))

    def forward(
        self,
        spawn_idx: int,
        obs_gz: torch.Tensor,
        gz_pred_flat: torch.Tensor,
        gn: torch.Tensor,
        tn: torch.Tensor,
        scale_s: torch.Tensor,
        noise_floor_norm: torch.Tensor,
        obs_rms_over_scale: torch.Tensor,
        enc_map: torch.Tensor,
        sal_coords_01: torch.Tensor,
        q_active: torch.Tensor,
        cond: torch.Tensor,
        detach_feedback: bool = True,
    ) -> tuple[AmoebaState, torch.Tensor, torch.Tensor]:
        b, _, h, w = obs_gz.shape
        s_n = self.cfg.n_slices
        n_c = self.cfg.n_radial_coeffs

        gz_map = gz_pred_flat.reshape(b, 1, h, w)
        if detach_feedback:
            gz_map = gz_map.detach()
        res_norm = ((obs_gz - gz_map) / scale_s).clamp(-4.0, 4.0)
        res_lw = gaussian_blur_2d(res_norm, sigma=1.35)
        res_dx, res_dy, res_gmag = _spatial_grad_2d(res_lw)

        lw_rms = torch.sqrt(res_lw.pow(2).mean(dim=(1, 2, 3)) + 1e-12)  # (B,)
        lw_excess_rel = ((lw_rms - 0.85 * noise_floor_norm) / obs_rms_over_scale.clamp_min(0.05)).clamp_min(0.0)

        rs_feat = self.res_sal_cnn(torch.cat([res_lw, res_norm, gn, res_dx, res_dy, tn, enc_map], dim=1))
        # Physics salience anchored on LONG-WAVELENGTH residual (ignores single-station white noise spikes)
        res_sal_grid = 3.2 * res_lw.abs() + 0.5 * res_gmag - 1.2 + self.res_sal_out(rs_feat)
        res_sal_flat = res_sal_grid.flatten(1)

        work = res_sal_flat.detach().clone()
        border_mask = (
            (sal_coords_01[..., 0] < 0.06) | (sal_coords_01[..., 0] > 0.94)
            | (sal_coords_01[..., 1] < 0.06) | (sal_coords_01[..., 1] > 0.94)
        )
        work = work - 0.15 * border_mask.to(work.dtype)
        peak_idx = work.argmax(dim=-1)
        peak_sal = res_sal_flat.gather(1, peak_idx.unsqueeze(1))
        peak_xy_01 = sal_coords_01.gather(1, peak_idx.view(b, 1, 1).expand(b, 1, 2))

        rs_flat = rs_feat.flatten(2).transpose(1, 2)
        enc_flat = enc_map.flatten(2).transpose(1, 2)
        pk_rs = rs_flat.gather(1, peak_idx.view(b, 1, 1).expand(b, 1, rs_feat.shape[1]))
        pk_enc = enc_flat.gather(1, peak_idx.view(b, 1, 1).expand(b, 1, enc_map.shape[1]))
        pk_meta = torch.cat([
            2.0 * peak_xy_01 - 1.0,
            peak_sal.unsqueeze(-1),
            lw_rms.view(b, 1, 1),
            lw_excess_rel.view(b, 1, 1),
        ], dim=-1)

        sp_i = min(int(spawn_idx), self.spawn_slot_embed.num_embeddings - 1)
        q_sp = (
            self.peak_feat_proj(torch.cat([pk_rs, pk_enc, pk_meta], dim=-1))
            + self.spawn_slot_embed.weight[sp_i].view(1, 1, self.d_model)
            + cond.unsqueeze(1)
        )
        kv = self.ln_kv(q_active)
        q_sp = q_sp + self.host_cross_attn(self.ln_q(q_sp), kv, kv, need_weights=False)[0]
        q_sp = q_sp + self.ffn(self.ln_ff(q_sp))
        q_sp = self.ln_out(q_sp)

        u_xy = ((peak_xy_01 - 0.04) / 0.92).clamp(0.03, 0.97)
        center_xy_raw = (_safe_logit(u_xy) + 0.35 * torch.tanh(self.xy_refine(q_sp))).clamp(-5.0, 5.0)

        c_sig = torch.sigmoid(center_xy_raw)
        seed_xy_m = torch.stack([
            (0.04 + 0.92 * c_sig[..., 0]) * self.cfg.domain_x_m,
            (0.04 + 0.92 * c_sig[..., 1]) * self.cfg.domain_y_m,
        ], dim=-1)
        probe_stack = torch.cat([res_lw, res_norm, gn, res_gmag, tn], dim=1)
        local_f = sample_map_at_xy(probe_stack, seed_xy_m.detach(), self.cfg.domain_x_m, self.cfg.domain_y_m)
        q_loc = torch.cat([q_sp, local_f, peak_sal.unsqueeze(-1), lw_excess_rel.view(b, 1, 1)], dim=-1)

        z_top_raw = -1.3 + 1.5 * torch.tanh(self.head_z_top(q_loc).squeeze(-1))
        dz_scalar = -2.0 + 1.0 * torch.tanh(self.head_dz(q_loc).squeeze(-1))
        dz_raw = dz_scalar.unsqueeze(-1).expand(b, 1, s_n - 1).clone()

        a0_base = -2.05 + 0.55 * torch.tanh(self.head_r0(q_loc).squeeze(-1))
        radial_coeffs = q_sp.new_zeros((b, 1, s_n, n_c))
        radial_coeffs[:, :, :, 0] = a0_base.unsqueeze(-1) + self.seed_taper.view(1, 1, s_n)
        slice_drift_xy = q_sp.new_zeros((b, 1, s_n, 2))

        # Polarity nudge driven by smooth LONG-WAVELENGTH residual at peak
        rho_raw = (
            self.rho_zero_raw
            + 1.6 * torch.tanh(self.head_rho(q_loc).squeeze(-1))
            + 0.90 * local_f[..., 0]
        ).clamp(-3.5, 3.5)
        exist_logit = (
            self.head_exist(q_loc).squeeze(-1)
            + 0.65 * peak_sal
        ).clamp(-5.0, 5.0)

        spawn_state = AmoebaState(
            center_xy_raw=center_xy_raw,
            slice_drift_xy=slice_drift_xy,
            z_top_raw=z_top_raw,
            dz_raw=dz_raw,
            radial_coeffs=radial_coeffs,
            rho_raw=rho_raw,
            exist_logit=exist_logit,
        )
        return spawn_state, q_sp, res_sal_flat


class AmoebaEvolutionBlockV2(nn.Module):
    """Step-invariant Morozov-equilibrium grow/shrink block with CrossBodySliceAttention."""

    def __init__(
        self,
        cfg: AmoebaConfig,
        d_model: int = 128,
        enc_ch: int = 48,
        res_ch: int = 48,
        n_heads: int = 4,
    ):
        super().__init__()
        self.cfg = cfg
        self.d_model = int(d_model)
        self.res_ch = int(res_ch)

        # 6 input channels: [res_lw, res_norm, gn, res_lw_dx, res_lw_dy, tn]
        self.res_cnn = nn.Sequential(
            nn.Conv2d(6, res_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(res_ch), res_ch),
            nn.SiLU(),
            _ResBlock2D(res_ch, res_ch, stride=1),
            _ResBlock2D(res_ch, res_ch, stride=1),
        )
        self.res_tok_proj = nn.Sequential(
            nn.Conv2d(res_ch, d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(d_model), d_model),
            nn.SiLU(),
        )
        self.res_pos_mlp = nn.Sequential(nn.Linear(2, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

        n_c = cfg.n_radial_coeffs
        slice_in_dim = res_ch + enc_ch + res_ch + 4 * n_c + 4 + 12
        self.slice_in_proj = nn.Sequential(
            nn.Linear(slice_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.slice_pos = nn.Parameter(torch.randn(1, 1, cfg.n_slices, d_model) * 0.02)
        # Continuous step-invariant age + LW-residual conditioning (valid for ANY t = 1..30+)
        self.age_mlp = nn.Sequential(
            nn.Linear(4, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )

        self.slice_conv1 = _ResBlock1D(d_model)
        self.slice_conv2 = _ResBlock1D(d_model)
        self.slice_cross_attn = CrossBodySliceAttention(d_model=d_model, n_heads=n_heads)

        self.ln_rc_q = nn.LayerNorm(d_model)
        self.ln_rc_kv = nn.LayerNorm(d_model)
        self.res_cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln_body = nn.LayerNorm(d_model)
        self.body_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.ln_ff = nn.LayerNorm(d_model)
        self.body_ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model),
        )
        self.cond_proj = nn.Linear(d_model, d_model)
        nn.init.normal_(self.cond_proj.weight, std=0.02)
        nn.init.zeros_(self.cond_proj.bias)
        self.q_gate = nn.Linear(2 * d_model, d_model)

        self.head_cxy = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 2))
        self.head_ztop = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_rho = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_exist = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_drift = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 2))
        self.head_dz = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_rad = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, n_c))

        self.force_rad_gain = nn.Parameter(torch.tensor([0.10, 0.14, 0.06, 0.00], dtype=torch.float32))
        self.force_shift_gain = nn.Parameter(torch.tensor([0.08, 0.05], dtype=torch.float32))

        for head in (
            self.head_cxy, self.head_ztop, self.head_rho,
            self.head_exist, self.head_drift, self.head_dz, self.head_rad,
        ):
            nn.init.normal_(head[-1].weight, std=0.02)
            nn.init.zeros_(head[-1].bias)

    def forward(
        self,
        slot_ages: torch.Tensor,
        state: AmoebaState,
        decoded: dict[str, torch.Tensor],
        gz_pred_flat: torch.Tensor,
        q: torch.Tensor,
        obs_gz: torch.Tensor,
        gn: torch.Tensor,
        tn: torch.Tensor,
        scale_s: torch.Tensor,
        noise_floor_norm: torch.Tensor,
        obs_rms_over_scale: torch.Tensor,
        enc_map: torch.Tensor,
        cond: torch.Tensor,
        cos_a: torch.Tensor,
        sin_a: torch.Tensor,
        fourier_pinv: torch.Tensor,
        detach_feedback: bool = True,
    ) -> tuple[AmoebaState, torch.Tensor]:
        cfg = self.cfg
        b, _, h, w = obs_gz.shape
        k = state.z_top_raw.shape[1]
        s_n, m_n = cfg.n_slices, cfg.n_angles
        dt = obs_gz.dtype

        gz_map = gz_pred_flat.reshape(b, 1, h, w)
        if detach_feedback:
            gz_map = gz_map.detach()
        res_norm = ((obs_gz - gz_map) / scale_s).clamp(-4.0, 4.0)
        res_lw = gaussian_blur_2d(res_norm, sigma=1.35)
        res_dx, res_dy, _ = _spatial_grad_2d(res_lw)

        lw_rms = torch.sqrt(res_lw.pow(2).mean(dim=(1, 2, 3)) + 1e-12)  # (B,)
        lw_rel = lw_rms / obs_rms_over_scale.clamp_min(0.05)             # (B,)
        noise_rel = noise_floor_norm / obs_rms_over_scale.clamp_min(0.05)
        # Morozov discrepancy gate: bold steps while LW residual > noise floor; smooth equilibrium floor at convergence
        lw_excess = (lw_rel - 0.85 * noise_rel).clamp_min(0.0)
        morozov_gate = (lw_excess / (lw_excess + 0.025)).clamp(0.08, 1.0)  # (B,)

        res_feat = self.res_cnn(torch.cat([res_lw, res_norm, gn, res_dx, res_dy, tn], dim=1))
        rt_grid = self.res_tok_proj(res_feat)
        rh1, rw1 = rt_grid.shape[-2:]
        rtx = torch.linspace(-1.0 + 1.0 / rh1, 1.0 - 1.0 / rh1, rh1, device=obs_gz.device, dtype=dt)
        rty = torch.linspace(-1.0 + 1.0 / rw1, 1.0 - 1.0 / rw1, rw1, device=obs_gz.device, dtype=dt)
        rxx, ryy = torch.meshgrid(rtx, rty, indexing="ij")
        rpos = self.res_pos_mlp(torch.stack([rxx, ryy], dim=-1).reshape(1, rh1 * rw1, 2))
        res_tokens = rt_grid.flatten(2).transpose(1, 2) + rpos

        xy_p = decoded["xy"].detach() if detach_feedback else decoded["xy"]
        r_p = decoded["radii"].detach() if detach_feedback else decoded["radii"]
        z_p = decoded["z_all"].detach() if detach_feedback else decoded["z_all"]
        rho_p = decoded["rho"].detach() if detach_feedback else decoded["rho"]
        prob_p = decoded["exist_prob"].detach() if detach_feedback else decoded["exist_prob"]
        vol_p = decoded["volume"].detach() if detach_feedback else decoded["volume"]

        # Probe smooth LW-dominant residual (80% LW + 20% raw) so perimeter forces ignore white station noise
        probe_res = 0.80 * res_lw + 0.20 * res_norm
        dir_xy = torch.stack([cos_a, sin_a], dim=-1).view(1, 1, 1, m_n, 2)
        r_exp = r_p.unsqueeze(-1)
        xy_exp = xy_p.unsqueeze(3)
        xy_rings = torch.stack([
            xy_exp + 0.55 * r_exp * dir_xy,
            xy_exp + 1.00 * r_exp * dir_xy,
            xy_exp + 1.45 * r_exp * dir_xy,
        ], dim=3)
        p_rings = sample_map_at_xy(probe_res, xy_rings, cfg.domain_x_m, cfg.domain_y_m).squeeze(-1)
        p_in, p_bd, p_out = p_rings[:, :, :, 0, :], p_rings[:, :, :, 1, :], p_rings[:, :, :, 2, :]
        p_ctr = sample_map_at_xy(probe_res, xy_p, cfg.domain_x_m, cfg.domain_y_m).squeeze(-1)

        sign_rho = torch.tanh(2.5 * rho_p).view(b, k, 1, 1)
        f_in = sign_rho * p_in
        f_bd = sign_rho * p_bd
        f_out = sign_rho * p_out
        f_grad = f_out - f_in
        f_ctr = sign_rho.squeeze(-1) * p_ctr

        f_stack = torch.stack([f_in, f_bd, f_out, f_grad], dim=-1)
        f_fourier = torch.einsum("cm,bksmq->bkscq", fourier_pinv, f_stack)
        f_fourier_flat = f_fourier.reshape(b, k, s_n, -1)

        cos_v = cos_a.view(1, 1, 1, m_n)
        sin_v = sin_a.view(1, 1, 1, m_n)
        shift_cues = torch.stack([
            (f_bd * cos_v).mean(dim=-1),
            (f_bd * sin_v).mean(dim=-1),
            (f_out * cos_v).mean(dim=-1),
            (f_out * sin_v).mean(dim=-1),
        ], dim=-1)

        ctr_res_f = sample_map_at_xy(res_feat, xy_p, cfg.domain_x_m, cfg.domain_y_m)
        ctr_enc_f = sample_map_at_xy(enc_map, xy_p, cfg.domain_x_m, cfg.domain_y_m)
        bd_res_f = sample_map_at_xy(res_feat, xy_exp + 1.00 * r_exp * dir_xy, cfg.domain_x_m, cfg.domain_y_m).mean(dim=3)

        s_u = torch.linspace(-1.0, 1.0, s_n, device=xy_p.device, dtype=dt).view(1, 1, s_n).expand(b, k, -1)
        r_mean = r_p.mean(dim=-1) / 500.0
        r_std = torch.sqrt(r_p.var(dim=-1, unbiased=False) + 1e-6) / 250.0
        dz_local = torch.zeros_like(z_p)
        dz_local[:, :, :-1] = (z_p[:, :, 1:] - z_p[:, :, :-1]) / 300.0
        dz_local[:, :, -1] = dz_local[:, :, -2]
        geom_desc = torch.stack([
            xy_p[..., 0] / cfg.domain_x_m - 0.5,
            xy_p[..., 1] / cfg.domain_y_m - 0.5,
            z_p / cfg.z_floor_m,
            s_u,
            r_mean,
            r_std,
            (rho_p / PRIOR_RHO_SCALE).unsqueeze(-1).expand(b, k, s_n),
            prob_p.unsqueeze(-1).expand(b, k, s_n),
            (torch.log(vol_p.clamp_min(1e4)) / 20.0).unsqueeze(-1).expand(b, k, s_n),
            lw_rel.clamp(0.0, 2.0).view(b, 1, 1).expand(b, k, s_n),
            f_ctr,
            dz_local,
        ], dim=-1)

        # Continuous step-invariant age + LW-residual conditioning (valid for ANY rollout depth t = 1..25+)
        age_f = slot_ages.to(dt).view(1, k).expand(b, k)  # (B, K)
        age_feat = torch.stack([
            1.0 / (1.0 + 0.35 * age_f),
            age_f / (age_f + 4.0),
            lw_rel.clamp(0.0, 1.5).unsqueeze(1).expand(b, k),
            morozov_gate.unsqueeze(1).expand(b, k),
        ], dim=-1)  # (B, K, 4)
        age_v = self.age_mlp(age_feat).unsqueeze(2)  # (B, K, 1, D)

        s_feat = torch.cat([ctr_res_f, ctr_enc_f, bd_res_f, f_fourier_flat, shift_cues, geom_desc], dim=-1)
        h_s = self.slice_in_proj(s_feat) + q.unsqueeze(2) + self.slice_pos + age_v

        h_s_1d = h_s.reshape(b * k, s_n, self.d_model).transpose(1, 2)
        h_s_1d = self.slice_conv2(self.slice_conv1(h_s_1d))
        h_s = h_s_1d.transpose(1, 2).reshape(b, k, s_n, self.d_model)
        h_s = self.slice_cross_attn(h_s, xy_p, z_p, r_p, rho_p, cfg)

        h_body = h_s.mean(dim=2) + self.cond_proj(cond).unsqueeze(1)
        rt_kv = self.ln_rc_kv(res_tokens)
        h_body = h_body + self.res_cross_attn(self.ln_rc_q(h_body), rt_kv, rt_kv, need_weights=False)[0]
        hb_ln = self.ln_body(h_body)
        h_body = h_body + self.body_attn(hb_ln, hb_ln, hb_ln, need_weights=False)[0]
        h_body = h_body + self.body_ffn(self.ln_ff(h_body))

        gate = torch.sigmoid(self.q_gate(torch.cat([q, h_body], dim=-1)))
        q_new = (1.0 - gate) * q + gate * h_body
        h_s_out = h_s + q_new.unsqueeze(2)

        # Morozov-gated trust-region step authority: 1 / (1 + 0.22 * age) retains strong mid/late authority
        # (0.48 @ age=5, 0.36 @ age=8) while remaining summable, and damps smoothly near the noise floor.
        age_decay = 1.0 / (1.0 + 0.22 * age_f)           # (B, K)
        s_scale = morozov_gate.unsqueeze(1) * age_decay  # (B, K)

        d_cxy = (0.65 * s_scale.unsqueeze(-1)) * torch.tanh(self.head_cxy(q_new))
        d_ztop = (0.75 * s_scale) * torch.tanh(self.head_ztop(q_new).squeeze(-1))
        d_rho = (0.65 * s_scale) * torch.tanh(self.head_rho(q_new).squeeze(-1))
        d_exist = (1.50 * s_scale) * torch.tanh(self.head_exist(q_new).squeeze(-1))

        phys_shift = (
            self.force_shift_gain[0] * shift_cues[..., 0:2]
            + self.force_shift_gain[1] * shift_cues[..., 2:4]
        )
        d_drift = (0.85 * s_scale.view(b, k, 1, 1)) * torch.tanh(self.head_drift(h_s_out) + phys_shift)

        h_pair = 0.5 * (h_s_out[:, :, :-1, :] + h_s_out[:, :, 1:, :])
        d_dz = (0.80 * s_scale.unsqueeze(-1)) * torch.tanh(self.head_dz(h_pair).squeeze(-1))

        phys_rad = torch.einsum("bkscq,q->bksc", f_fourier, self.force_rad_gain)
        d_rad = (1.20 * s_scale.view(b, k, 1, 1)) * torch.tanh(self.head_rad(h_s_out) + phys_rad)

        next_drift = state.slice_drift_xy + d_drift
        next_drift = (next_drift - next_drift.mean(dim=2, keepdim=True)).clamp(-5.0, 5.0)

        next_state = AmoebaState(
            center_xy_raw=(state.center_xy_raw + d_cxy).clamp(-5.5, 5.5),
            slice_drift_xy=next_drift,
            z_top_raw=(state.z_top_raw + d_ztop).clamp(-5.5, 5.5),
            dz_raw=(state.dz_raw + d_dz).clamp(-5.5, 5.5),
            radial_coeffs=(state.radial_coeffs + d_rad).clamp(-5.5, 5.5),
            rho_raw=(state.rho_raw + d_rho).clamp(-4.5, 4.5),
            exist_logit=(state.exist_logit + d_exist).clamp(-6.0, 6.0),
        )
        return next_state, q_new


class PolyhedralAmoebaNetV2(nn.Module):
    """Phase-2 (`p2`) Long-Wavelength Equilibrium & Residual-Spawning Polyhedral Neural Amoeba."""

    def __init__(
        self,
        cfg: AmoebaConfig | None = None,
        k_init: int = 3,
        max_slots: int = 5,
        n_evo_steps: int = 6,
        spawn_before_steps: tuple[int, ...] = (2, 3),
        d_model: int = 128,
        fpn_ch: int = 48,
        res_ch: int = 48,
        n_heads: int = 4,
        nms_radius_m: float = 280.0,
        station_chunk: int = 192,
        detach_feedback: bool = True,
    ):
        super().__init__()
        self.cfg = cfg if cfg is not None else AmoebaConfig()
        self.k_init = int(k_init)
        self.max_slots = int(max(k_init, max_slots))
        self.n_evo_steps = int(n_evo_steps)
        n_spawns = self.max_slots - self.k_init
        self.spawn_before_steps = tuple(int(s) for s in list(spawn_before_steps)[:n_spawns])
        self.d_model = int(d_model)
        self.station_chunk = int(station_chunk)
        self.detach_feedback = bool(detach_feedback)

        self.register_buffer("faces", build_stacked_prism_faces(self.cfg.n_slices, self.cfg.n_angles))
        angles, basis = _fourier_basis(self.cfg.n_angles, self.cfg.n_harmonics, dtype=torch.float32)
        self.register_buffer("angles", angles)
        self.register_buffer("fourier_basis", basis)
        self.register_buffer("fourier_pinv", torch.linalg.pinv(basis))
        self.register_buffer("cos_a", torch.cos(angles))
        self.register_buffer("sin_a", torch.sin(angles))

        self.encoder = FieldEncoder2DV2(d_model=d_model, fpn_ch=fpn_ch)
        self.scale_mlp = nn.Sequential(
            nn.Linear(8, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.prior_mlp = nn.Sequential(
            nn.Linear(PRIOR_DIM, d_model, bias=False),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=False),
        )
        nn.init.normal_(self.prior_mlp[-1].weight, std=0.02)

        self.seed_head = SeedInitHeadV2(
            self.cfg, k_init=self.k_init, d_model=d_model, fpn_ch=fpn_ch,
            n_heads=n_heads, nms_radius_m=nms_radius_m,
        )
        self.spawn_head = (
            ResidualSpawnHead(
                self.cfg, d_model=d_model, fpn_ch=fpn_ch, res_ch=res_ch,
                n_heads=n_heads, max_spawns=max(1, n_spawns),
            )
            if n_spawns > 0 else None
        )
        self.evolver = AmoebaEvolutionBlockV2(
            self.cfg, d_model=d_model, enc_ch=fpn_ch, res_ch=res_ch, n_heads=n_heads,
        )

    def _eval_step(
        self,
        step_idx: int,
        state: AmoebaState,
        born_at: list[int],
        terrain: torch.Tensor,
        stations: torch.Tensor,
        obs_gz: torch.Tensor,
        obs_flat: torch.Tensor,
        obs_rms: torch.Tensor,
        scale_s: torch.Tensor,
        station_chunk: int,
    ) -> dict:
        b, _, h, w = obs_gz.shape
        decoded = decode_amoeba_batch(
            state, self.cfg, self.fourier_basis, self.cos_a, self.sin_a, self.faces,
            terrain_depth_b1hw=terrain,
        )
        gz_total, gz_per_body = amoeba_batch_forward_gz(
            decoded, self.faces, stations, station_chunk=station_chunk, use_exist_gate=True,
        )
        res_rel = (torch.sqrt((gz_total - obs_flat).pow(2).mean(dim=1) + 1e-12) / obs_rms).detach()
        res_norm = ((obs_gz - gz_total.detach().reshape(b, 1, h, w)) / scale_s).clamp(-4.0, 4.0)
        lw_rms = torch.sqrt(gaussian_blur_2d(res_norm, sigma=1.35).pow(2).mean(dim=(1, 2, 3)) + 1e-12).detach()
        return {
            "step": step_idx,
            "k_alive": int(state.z_top_raw.shape[1]),
            "born_at": list(born_at),
            "state": state,
            "decoded": decoded,
            "gz_pred": gz_total,
            "gz_per_body": gz_per_body,
            "res_rel": res_rel,
            "lw_rms": lw_rms,
        }

    def forward(
        self,
        obs_gz: torch.Tensor,
        terrain: torch.Tensor,
        stations: torch.Tensor,
        prior_vec: torch.Tensor | None = None,
        n_evo_steps: int | None = None,
        station_chunk: int | None = None,
        adaptive_stop: bool = False,
        min_evo_steps: int | None = None,
        lw_stop_mult: float = 1.10,
        early_break: bool = False,
    ) -> dict:
        """Run ``t=0`` seed drop + staged residual spawning + Morozov-equilibrium evolution.

        When ``adaptive_stop=True``, each scene in the batch automatically freezes as soon as
        its long-wavelength residual ``lw_rms <= lw_stop_mult * noise_floor_norm`` (after at
        least ``min_evo_steps``), while unfinished complex scenes keep evolving up to
        ``n_evo_steps``.
        """
        b = obs_gz.shape[0]
        dev = obs_gz.device
        t_steps = self.n_evo_steps if n_evo_steps is None else int(n_evo_steps)
        s_chunk = self.station_chunk if station_chunk is None else int(station_chunk)
        min_spawn_ready = (max(self.spawn_before_steps) + 1) if self.spawn_before_steps else 2
        t_min = max(min_spawn_ready, int(min_evo_steps) if min_evo_steps is not None else min(4, t_steps))

        scale_s = obs_gz.abs().amax(dim=(2, 3), keepdim=True).clamp_min(1e-3)
        gn = obs_gz / scale_s
        tn = terrain / self.cfg.z_floor_m

        s_flat = scale_s.reshape(b)
        obs_flat = obs_gz.reshape(b, -1)
        obs_rms = torch.sqrt(obs_flat.pow(2).mean(dim=1) + 1e-12).clamp_min(0.05)
        obs_rms_over_scale = (obs_rms / s_flat).clamp(0.05, 1.0)
        noise_floor_norm = estimate_noise_floor_norm(gn, obs_rms_over_scale)  # (B,)

        scale_vec = torch.stack([
            torch.log(s_flat + 1e-3),
            s_flat / (s_flat + 1.0),
            s_flat / (s_flat + 10.0),
            obs_flat.amax(dim=1) / s_flat,
            obs_flat.amin(dim=1) / s_flat,
            obs_flat.mean(dim=1) / s_flat,
            tn.mean(dim=(1, 2, 3)),
            torch.sqrt(tn.var(dim=(1, 2, 3), unbiased=False) + 1e-8),
        ], dim=-1)
        cond = self.scale_mlp(scale_vec)
        if prior_vec is not None:
            cond = cond + self.prior_mlp(prior_vec)

        enc_map, tokens, sal_coords_01, salience_full, gmag = self.encoder(gn, tn)

        state, q = self.seed_head(enc_map, tokens, sal_coords_01, salience_full, cond, obs_gz, gn, gmag, tn)
        born_at = [0] * self.k_init
        cur_rec = self._eval_step(0, state, born_at, terrain, stations, obs_gz, obs_flat, obs_rms, scale_s, s_chunk)
        trajectory = [cur_rec]
        spawn_events: list[dict] = []
        spawn_counter = 0
        stop_step = torch.full((b,), t_steps, device=dev, dtype=torch.long)
        frozen_b = torch.zeros((b,), device=dev, dtype=torch.bool)

        for step_idx in range(1, t_steps + 1):
            if (
                self.spawn_head is not None
                and step_idx in self.spawn_before_steps
                and state.z_top_raw.shape[1] < self.max_slots
            ):
                sp_state, q_sp, res_sal_flat = self.spawn_head(
                    spawn_idx=spawn_counter,
                    obs_gz=obs_gz,
                    gz_pred_flat=cur_rec["gz_pred"],
                    gn=gn,
                    tn=tn,
                    scale_s=scale_s,
                    noise_floor_norm=noise_floor_norm,
                    obs_rms_over_scale=obs_rms_over_scale,
                    enc_map=enc_map,
                    sal_coords_01=sal_coords_01,
                    q_active=q,
                    cond=cond,
                    detach_feedback=self.detach_feedback,
                )
                spawn_events.append({
                    "before_step": step_idx,
                    "spawn_slot": int(state.z_top_raw.shape[1]),
                    "res_sal_tok": res_sal_flat,
                    "pre_decoded": cur_rec["decoded"],
                })
                sp_dec = decode_amoeba_batch(
                    sp_state, self.cfg, self.fourier_basis, self.cos_a, self.sin_a, self.faces,
                    terrain_depth_b1hw=terrain,
                )
                state = _concat_amoeba_states(state, sp_state)
                q = torch.cat([q, q_sp], dim=1)
                merged_dec = {
                    k_name: torch.cat([cur_rec["decoded"][k_name], sp_dec[k_name]], dim=1)
                    for k_name in cur_rec["decoded"].keys()
                }
                born_at.append(step_idx - 1)
                spawn_counter += 1
                evo_in_dec = merged_dec
            else:
                evo_in_dec = cur_rec["decoded"]

            # Per-scene Morozov noise-floor check once spawns have matured
            if adaptive_stop and (step_idx - 1) >= t_min:
                newly_done = (~frozen_b) & (cur_rec["lw_rms"] <= lw_stop_mult * noise_floor_norm)
                stop_step = torch.where(newly_done, torch.full_like(stop_step, step_idx - 1), stop_step)
                frozen_b = frozen_b | newly_done
                if early_break and bool(frozen_b.all().item()):
                    break

            slot_ages = torch.tensor(
                [max(0, (step_idx - 1) - tb) for tb in born_at],
                device=dev,
                dtype=torch.long,
            )
            cand_state, cand_q = self.evolver(
                slot_ages=slot_ages,
                state=state,
                decoded=evo_in_dec,
                gz_pred_flat=cur_rec["gz_pred"],
                q=q,
                obs_gz=obs_gz,
                gn=gn,
                tn=tn,
                scale_s=scale_s,
                noise_floor_norm=noise_floor_norm,
                obs_rms_over_scale=obs_rms_over_scale,
                enc_map=enc_map,
                cond=cond,
                cos_a=self.cos_a,
                sin_a=self.sin_a,
                fourier_pinv=self.fourier_pinv,
                detach_feedback=self.detach_feedback,
            )
            cand_rec = self._eval_step(
                step_idx, cand_state, born_at, terrain, stations, obs_gz, obs_flat, obs_rms, scale_s, s_chunk,
            )

            # Trust-region monotonic LW-residual acceptance for t > t_min:
            # accept cand_state per scene iff not frozen AND long-wavelength residual strictly improves!
            if adaptive_stop and step_idx > t_min:
                improved_b = (~frozen_b) & (cand_rec["lw_rms"] < cur_rec["lw_rms"] * 0.998)
                stalled_b = (~frozen_b) & (~improved_b)
                stop_step = torch.where(stalled_b, torch.full_like(stop_step, step_idx - 1), stop_step)
                frozen_b = frozen_b | stalled_b

                if bool(improved_b.all().item()):
                    state, q, cur_rec = cand_state, cand_q, cand_rec
                elif not bool(improved_b.any().item()):
                    # All scenes frozen/converged — carry forward exact best state with zero overshoot
                    cur_rec = {
                        **cur_rec,
                        "step": step_idx,
                    }
                    if early_break:
                        trajectory.append(cur_rec)
                        break
                else:
                    state = _where_amoeba_state(improved_b, cand_state, state)
                    q = torch.where(improved_b.view(-1, 1, 1), cand_q, q)
                    m2 = improved_b.view(-1, 1)
                    merged_step_dec = {}
                    for k_name, v_new in cand_rec["decoded"].items():
                        v_old = cur_rec["decoded"][k_name]
                        view_shape = (-1,) + (1,) * (v_new.ndim - 1)
                        merged_step_dec[k_name] = torch.where(improved_b.view(view_shape), v_new, v_old)
                    cur_rec = {
                        "step": step_idx,
                        "k_alive": cand_rec["k_alive"],
                        "born_at": cand_rec["born_at"],
                        "state": state,
                        "decoded": merged_step_dec,
                        "gz_pred": torch.where(m2, cand_rec["gz_pred"], cur_rec["gz_pred"]),
                        "gz_per_body": torch.where(improved_b.view(-1, 1, 1), cand_rec["gz_per_body"], cur_rec["gz_per_body"]),
                        "res_rel": torch.where(improved_b, cand_rec["res_rel"], cur_rec["res_rel"]),
                        "lw_rms": torch.where(improved_b, cand_rec["lw_rms"], cur_rec["lw_rms"]),
                    }
            else:
                state, q, cur_rec = cand_state, cand_q, cand_rec

            trajectory.append(cur_rec)

        return {
            "trajectory": trajectory,
            "final": trajectory[-1],
            "scale_s": scale_s,
            "noise_floor_norm": noise_floor_norm,
            "stop_step": stop_step,
            "salience_tok": salience_full,
            "tok_coords_01": sal_coords_01,
            "spawn_events": spawn_events,
        }
