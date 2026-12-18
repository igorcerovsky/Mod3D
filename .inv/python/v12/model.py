"""V12 IoU-Maximizing Physics-Guided 3D Potential-Field Transformer & Presets."""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from denoiser_eq import EquivalentLayerDenoiser2D
from model_swin3d import (
    BorderProjectorConv,
    DepthConditionedSkip,
    OddPyramidGravity,
    PotentialFieldTransformer3DV3,
    PotentialFieldTransformer3DV5,
    REF_CELL,
    RHO_AIR,
    RHO_MAX_V6,
    SLAB,
    V5_SIZE_PRESETS,
    _ROCK_BOUNDS_V6,
    _abs_coreml,
    _compute_v6_logvar,
)
from model_v11 import (
    AdaLNPostNorm,
    CenteredResidualDenoiser2D,
    CondSepConv25DBlock,
    CoreMLSharpSubpixelUp3D,
    CoreMLSwinV2Block3D,
    LocalXYWindowAttn3D,
    PhysicsPerceiverLifter2DTo3D,
    ScaledCosineAttention,
    StaticDCT2DContinuation,
    _gn_groups,
)
from v12.blocks import (
    MetricAxialV2Block3D,
    MetricVerticalCLABlock3D,
    PolarityAmplitudeProjector,
    PotentialFieldDerivativeStem2D,
)


_V12_CH_VOX = {"slim": 32, "base": 40, "heavy": 48}

V12_SIZE_PRESETS = {
    sz: {
        "variant": "v12",
        "model_size": sz,
        "embed_dim": cfg["embed_dim"],
        "num_heads": cfg["num_heads"],
        "depth": cfg["depth"],
        "ch_mid": cfg["ch_mid"],
        "ch_vox": _V12_CH_VOX[sz],
        "n_sub": cfg["n_sub"],
        "dec_depth": cfg["dec_depth"],
        "num_classes": cfg["num_classes"],
        "dropout": cfg["dropout"],
        "in_channels": 6,
        "fgn_dim": 32,
        "use_eq_denoiser": True,
        "use_deriv_stem": True,
        "use_stage2_pd2": True,
        "use_amp_proj": True,
        "use_metric_z_bias": True,
        "use_stage1_xy_attn": True,
        "use_proto_v2p": True,
        "use_dual_64": True,
        "use_spatial_fgn": True,
        "eq_n_steps": 4,
        "eq_dz_m": 25.0,
    }
    for sz, cfg in V5_SIZE_PRESETS.items()
}


_BROADCAST_CACHE_KEYS = frozenset({
    "skip_mid_out", "skip_vox_out", "d_gate_mid", "dp_bias",
    "d1_mid_safe", "d1_64_safe", "d1_ftg_mid_safe", "d1_ftg_64_safe", "w_bp_z",
})


class _V12V13SharedMixin:
    """Shared scene-cache, Stage-0 backbone, density decode, and FGN ensemble methods for v12 & v13."""

    @staticmethod
    def _avg(g: torch.Tensor, k: int) -> torch.Tensor:
        return PotentialFieldTransformer3DV3._avg(g, k)

    def _decode_density(
        self, hv, cond, p_head, d_surf, mask, rock_head, res_head,
        dp_bias: torch.Tensor | None = None,
    ):
        b, ch, d, h, w = hv.shape
        hv_4d = hv.permute(0, 2, 1, 3, 4).reshape(b * d, ch, h, w)
        hv_n = F.normalize(hv_4d, p=2, dim=1, eps=1e-4)
        p_n = F.normalize(p_head, p=2, dim=-1, eps=1e-4)
        scale = torch.exp(self.logit_log_scale.clamp(-2.0, 2.5)) * 6.0
        bias_sub = self.proto_bias(cond).reshape(b, self.num_classes * self.n_sub, 1)
        hv_flat = hv_n.reshape(b, d, ch, h * w).permute(0, 2, 1, 3).reshape(b, ch, d * h * w)
        sub_logits = (torch.bmm(p_n, hv_flat) * scale + bias_sub).reshape(b, self.num_classes, self.n_sub, d * h * w)
        logits_4d = torch.logsumexp(sub_logits, dim=2).reshape(b, self.num_classes, d, h, w)
        if dp_bias is None:
            z_t = self.z_top.expand(b, 1, d, h, w)
            dp_in = torch.cat([d_surf, z_t], dim=1).permute(0, 2, 1, 3, 4).reshape(b * d, 2, h, w)
            dp_bias = self.cls_depth_prior(dp_in).reshape(b, d, self.num_classes, h, w).permute(0, 2, 1, 3, 4)
        logits = logits_4d + dp_bias

        probs = F.softmax(logits, dim=1)
        probs_4d = probs.permute(0, 2, 1, 3, 4).reshape(b * d, self.num_classes, h, w)
        occ_k = self.occ_sharpness.clamp(0.75, 2.5)
        cls_k = self.cls_sharpness.clamp(0.75, 2.5)
        bg_l = logits[:, 0:1]
        fg_l = torch.logsumexp(logits[:, 1:], dim=1, keepdim=True)
        occ = torch.sigmoid(occ_k * (fg_l - bg_l + self.occ_bias))
        fg_probs = F.softmax(cls_k * logits[:, 1:], dim=1)
        fg_probs_4d = fg_probs.permute(0, 2, 1, 3, 4).reshape(b * d, self.num_classes - 1, h, w)

        rock_vals = self.rock_lo + self.rock_span * torch.sigmoid(rock_head(hv_4d))
        res_fine = 0.08 * torch.tanh(res_head(hv_4d))
        body_4d = (
            fg_probs_4d[:, 0:1] * RHO_AIR
            + fg_probs_4d[:, 1:2] * (-1.67)
            + (fg_probs_4d[:, 2:] * rock_vals).sum(dim=1, keepdim=True)
            + res_fine * (1.0 - fg_probs_4d[:, 0:1] - fg_probs_4d[:, 1:2]).clamp_min(0.0)
        )
        body = body_4d.reshape(b, d, 1, h, w).permute(0, 2, 1, 3, 4)
        pred = occ * body * mask
        return pred, probs, logits, occ, probs_4d, hv_4d

    def _build_scene_geometry_cache(
        self, f0, f1, gn, terr, valid_mask, log_aspect, clearance, detrend_mode,
        aspect, w_bp, hf_ratio, eff_clear=None, eff_valid=None,
    ) -> dict:
        """Precompute scene-only 2D/3D tensors, skips, depth priors, and gravity operator geometry once per scene."""
        b = terr.shape[0]
        nz_mid, nx_mid, ny_mid = self.nz // 2, self.nx // 2, self.ny // 2
        clr_for_pool = clearance if eff_clear is None else eff_clear
        val_for_pool = valid_mask if eff_valid is None else eff_valid

        terr_coarse = F.avg_pool2d(terr, 4)
        clear_coarse_2d = F.avg_pool2d(clr_for_pool, 4)
        asp_coarse_2d = F.avg_pool2d(log_aspect, 4)
        valid_coarse_2d = F.avg_pool2d(val_for_pool, 4)

        total_depth_m = self.nz * REF_CELL * aspect
        z_obs_m = terr * total_depth_m - clearance * REF_CELL
        z_obs_mid_m = F.avg_pool2d(z_obs_m, 2)

        terr_mid = F.avg_pool2d(terr, 2)
        d_surf_mid = (self.z_top_mid - terr_mid.unsqueeze(2)).clamp_min(0.0)
        mask_mid = ((self.z_top_mid - terr_mid.unsqueeze(2) + 2.5e-4) * 4096.0).clamp(0.0, 1.0)
        gn_mid = F.avg_pool2d(gn, 2)
        valid_mid = F.avg_pool2d(valid_mask, 2)
        detrend_mid = F.avg_pool2d(detrend_mode, 2)
        hf_mid = F.avg_pool2d(hf_ratio, 2)
        gn_mid_eff = ((1.0 - w_bp) * gn_mid + w_bp * self.bp_mid(gn_mid)) * valid_mid
        clear_m = F.avg_pool2d(clr_for_pool, 2).unsqueeze(2).expand(b, 1, nz_mid, nx_mid, ny_mid)

        g_mid_geom = self.g_mid.prepare_geometry(z_obs_mid_m, aspect)
        d1_mid = (self.g_mid.sensitivity_norm(valid_mid, z_obs_mid_m, aspect, geom=g_mid_geom) * mask_mid.squeeze(1)).clamp_min(0.15)
        d1_mid_safe = d1_mid + (1.0 - mask_mid.squeeze(1))

        skip_mid_out = self.skip_mid(f1, d_surf_mid, self.z_top_mid)
        z_m = self.z_top_mid.expand(b, 1, nz_mid, nx_mid, ny_mid)
        d_gate_mid = self.res_depth_gate(
            torch.cat([d_surf_mid, z_m, clear_m], dim=1).reshape(b, 3, nz_mid * nx_mid, ny_mid)
        ).reshape(b, self.ch_mid, nz_mid, nx_mid, ny_mid)

        d_surf = (self.z_top - terr.unsqueeze(2)).clamp_min(0.0)
        mask = ((self.z_top - terr.unsqueeze(2) + 2.5e-4) * 4096.0).clamp(0.0, 1.0)
        skip_vox_out = self.skip_vox(f0, d_surf, self.z_top)
        g_64_geom = self.g_64.prepare_geometry(z_obs_m, aspect)
        d1_64 = (self.g_64.sensitivity_norm(valid_mask, z_obs_m, aspect, geom=g_64_geom) * mask.squeeze(1)).clamp_min(0.15)
        d1_64_safe = d1_64 + (1.0 - mask.squeeze(1))
        w_bp_z = 1.0 + F.softplus(self.bp_z_beta) * d_surf * (1.0 + 2.0 * d_surf)

        z_t = self.z_top.expand(b, 1, self.nz, self.nx, self.ny)
        dp_in = torch.cat([d_surf, z_t], dim=1).permute(0, 2, 1, 3, 4).reshape(b * self.nz, 2, self.nx, self.ny)
        dp_bias = self.cls_depth_prior(dp_in).reshape(b, self.nz, self.num_classes, self.nx, self.ny).permute(0, 2, 1, 3, 4)

        return {
            "terr_coarse": terr_coarse, "clear_coarse_2d": clear_coarse_2d,
            "asp_coarse_2d": asp_coarse_2d, "valid_coarse_2d": valid_coarse_2d,
            "z_obs_m": z_obs_m, "z_obs_mid_m": z_obs_mid_m,
            "d_surf_mid": d_surf_mid, "mask_mid": mask_mid,
            "gn_mid": gn_mid, "valid_mid": valid_mid, "detrend_mid": detrend_mid,
            "hf_mid": hf_mid, "gn_mid_eff": gn_mid_eff,
            "g_mid_geom": g_mid_geom, "d1_mid_safe": d1_mid_safe,
            "skip_mid_out": skip_mid_out, "d_gate_mid": d_gate_mid,
            "d_surf": d_surf, "mask": mask, "skip_vox_out": skip_vox_out,
            "g_64_geom": g_64_geom, "d1_64_safe": d1_64_safe,
            "w_bp_z": w_bp_z, "dp_bias": dp_bias,
        }

    def _run_stage0_to_mid(
        self, t2, cond, terr_coarse, clear_coarse_2d, asp_coarse_2d, valid_coarse_2d,
        aspect, clr_for_blocks, z_noise,
    ):
        b = cond.shape[0]
        v = self.lifter(
            t2, cond, self.z_top_coarse, terr_coarse, clear_coarse_2d, asp_coarse_2d,
            valid_coarse_2d, aspect, nz=self.nz, use_perceiver=True,
        )
        if self.use_spatial_fgn and z_noise is not None:
            s_xy = F.interpolate(
                self.fgn_xy(z_noise).reshape(b, 4, self.hp // 2, self.wp // 2),
                scale_factor=2.0, mode="bilinear", align_corners=False,
            )
            s_z = self.fgn_z(z_noise).reshape(b, 4, self.dp, 1, 1)
            s_3d = self.fgn_spatial_norm((s_z * s_xy.unsqueeze(2)).permute(0, 2, 3, 4, 1))
            gb = self.fgn_spatial_adagn(s_3d)
            gamma, beta = gb.chunk(2, dim=-1)
            v = v * (1.0 + 0.25 * torch.tanh(gamma)) + beta

        for i, blk in enumerate(self.blocks):
            if i % 2:
                v = blk(v, cond, aspect, clr_for_blocks)
            else:
                v = blk(v, cond)

        vf = v.reshape(b, self.dp * self.hp * self.wp, -1)
        p_ctx = self.proto_emb.expand(b, -1, -1) + self.proto_scale(cond).unsqueeze(1)
        if self.use_proto_v2p:
            vf = vf + self.proto_post1(self.proto_attn(vf, p_ctx), cond)
            vf = vf + self.proto_post2(self.proto_mlp(vf), cond)
        p_ctx = p_ctx + self.s2p_post1(self.s2p_attn(p_ctx, vf), cond)
        p_ctx = p_ctx + self.s2p_post2(self.s2p_mlp(p_ctx), cond)
        v = self.norm3d(vf).reshape(b, self.dp, self.hp, self.wp, -1)
        vc = self.proj_mid(v.permute(0, 4, 1, 2, 3).reshape(b, -1, self.dp * self.hp, self.wp)).reshape(
            b, -1, self.dp, self.hp, self.wp
        )
        return self.up_mid(vc), p_ctx

    @staticmethod
    def repeat_encoded(enc: dict, k: int) -> dict:
        if k == 1:
            return enc
        out = {}
        for key, val in enc.items():
            if val is None:
                out[key] = None
            elif isinstance(val, dict):
                out[key] = OddPyramidGravity._repeat_geometry_interleave(val, k)
            elif key in _BROADCAST_CACHE_KEYS and val.shape[0] == 1:
                out[key] = val
            else:
                out[key] = val.repeat_interleave(k, dim=0)
        return out

    def forward_ensemble(self, x: torch.Tensor, k: int = 4, return_aux: bool = False,
                         z_noise: torch.Tensor | None = None):
        b = x.shape[0]
        k = max(1, int(k))
        enc = self.encode_2d(x)
        enc_k = self.repeat_encoded(enc, k)
        if z_noise is None:
            z_noise = torch.randn(b * k, self.fgn_dim, device=x.device, dtype=x.dtype)
        pred_flat, _, aux_flat = self.decode_3d(
            enc_k, z_noise=z_noise, return_aux=return_aux, return_logvar=return_aux,
        )
        preds_k = pred_flat.reshape(b, k, 1, self.nz, self.nx, self.ny).permute(1, 0, 2, 3, 4, 5).contiguous()
        if not return_aux:
            return preds_k
        return preds_k, aux_flat

    def forward_uncertainty(self, x: torch.Tensor, z_noise: torch.Tensor | None = None):
        enc = self.encode_2d(x)
        pred, log_var, _ = self.decode_3d(enc, z_noise=z_noise, return_aux=False, return_logvar=True)
        return pred, log_var

    def forward(self, x: torch.Tensor, return_aux: bool = False, z_noise: torch.Tensor | None = None):
        enc = self.encode_2d(x)
        pred, _, aux = self.decode_3d(enc, z_noise=z_noise, return_aux=return_aux, return_logvar=return_aux)
        if not return_aux:
            return pred
        return pred, aux


class PotentialFieldTransformer3DV12(_V12V13SharedMixin, nn.Module):
    """V12 IoU-maximizing physics-guided 3D gravity inversion transformer."""

    def __init__(
        self,
        nx: int = 64,
        ny: int = 64,
        nz: int = 32,
        embed_dim: int = 192,
        num_heads: int = 6,
        depth: int = 8,
        ch_mid: int = 64,
        ch_vox: int = 48,
        n_sub: int = 4,
        dec_depth: int = 3,
        num_classes: int = 7,
        dropout: float = 0.05,
        in_channels: int = 6,
        fgn_dim: int = 32,
        use_eq_denoiser: bool = True,
        use_deriv_stem: bool = True,
        use_stage2_pd2: bool = True,
        use_amp_proj: bool = True,
        use_metric_z_bias: bool = True,
        use_stage1_xy_attn: bool = True,
        use_proto_v2p: bool = True,
        use_dual_64: bool = True,
        use_spatial_fgn: bool = True,
        eq_n_steps: int = 4,
        eq_dz_m: float = 25.0,
        variant: str = "v12",
        model_size: str = "heavy",
    ):
        super().__init__()
        self.nx, self.ny, self.nz = int(nx), int(ny), int(nz)
        self.dp, self.hp, self.wp = nz // 4, nx // 4, ny // 4
        self.ch_mid, self.ch_vox = int(ch_mid), int(ch_vox)
        self.num_classes, self.n_sub = int(num_classes), int(n_sub)
        self.dec_depth = max(2, int(dec_depth))
        self.in_channels = int(in_channels)
        self.fgn_dim = int(fgn_dim)
        self.variant = str(variant)
        self.model_size = str(model_size)
        self.use_eq_denoiser = bool(use_eq_denoiser)
        self.use_deriv_stem = bool(use_deriv_stem)
        self.use_stage2_pd2 = bool(use_stage2_pd2)
        self.use_amp_proj = bool(use_amp_proj)
        self.use_metric_z_bias = bool(use_metric_z_bias)
        self.use_stage1_xy_attn = bool(use_stage1_xy_attn)
        self.use_proto_v2p = bool(use_proto_v2p)
        self.use_dual_64 = bool(use_dual_64)
        self.use_spatial_fgn = bool(use_spatial_fgn)
        self.eq_n_steps = int(eq_n_steps)
        self.eq_dz_m = float(eq_dz_m)

        c = int(embed_dim)
        c0, c1 = max(24, c // 4), max(48, c // 2)

        # 12-dim ramp-invariant survey conditioning MLP + zero-init FGN latent MLP
        self.scale_mlp = nn.Sequential(nn.Linear(12, c), nn.GELU(), nn.Linear(c, c))
        self.fgn_mlp = nn.Sequential(nn.Linear(self.fgn_dim, c), nn.SiLU(), nn.Linear(c, c))
        with torch.no_grad():
            self.fgn_mlp[-1].weight.zero_()
            self.fgn_mlp[-1].bias.zero_()
        if self.use_spatial_fgn:
            self.fgn_xy = nn.Sequential(
                nn.Linear(self.fgn_dim, 64),
                nn.SiLU(),
                nn.Linear(64, 4 * (self.hp // 2) * (self.wp // 2)),
            )
            self.fgn_z = nn.Linear(self.fgn_dim, 4 * self.dp)
            self.fgn_spatial_norm = nn.LayerNorm(4)
            self.fgn_spatial_adagn = nn.Linear(4, 2 * c)
            with torch.no_grad():
                self.fgn_spatial_adagn.weight.zero_()
                self.fgn_spatial_adagn.bias.zero_()

        # Option C Equivalent-Layer 2D Denoiser
        if self.use_eq_denoiser:
            self.pre_denoiser = EquivalentLayerDenoiser2D(
                nx=nx, ny=ny, n_steps=self.eq_n_steps, ch=max(16, min(24, c0)),
                dz_eq_m=self.eq_dz_m, pad=4, learned=True,
            )
        else:
            self.pre_denoiser = CenteredResidualDenoiser2D(
                in_ch=5, ch=max(16, min(24, c0)), out_trust=False, center_mean=True,
            )

        # Pillar 2: Potential-field derivative & tilt-angle stem (1VD, THDR, sin(TDR))
        if self.use_deriv_stem:
            self.deriv_stem = PotentialFieldDerivativeStem2D(nx=nx, ny=ny)

        self.dct_branch = StaticDCT2DContinuation(
            nx=nx, ny=ny, n_bands=8, n_rad=16, c0_out=c0, c2_out=c, cond_dim=c, use_edge_taper=True,
        )

        enc_in_ch = 23 if self.use_deriv_stem else 20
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

        self.lifter = PhysicsPerceiverLifter2DTo3D(
            dim=c, heads=num_heads, dp=self.dp, hp=self.hp, wp=self.wp, dropout=dropout, ls_init=0.25,
        )

        ls_deep = 0.18 if depth >= 8 else 0.22
        self.blocks = nn.ModuleList([
            (
                MetricAxialV2Block3D(c, num_heads, dp=self.dp, dropout=dropout, ls_init=ls_deep)
                if i % 2
                else CoreMLSwinV2Block3D(
                    c, num_heads, wh=4, ww=4, shift=(2 if (i // 2) % 2 else 0),
                    dp=self.dp, dropout=dropout, ls_init=ls_deep,
                )
            )
            for i in range(depth)
        ])

        self.proto_emb = nn.Parameter(torch.randn(1, num_classes * n_sub, c) * 0.05)
        self.proto_scale = nn.Linear(c, c)
        if self.use_proto_v2p:
            self.proto_attn = ScaledCosineAttention(c, num_heads, dropout=dropout)
            self.proto_post1 = AdaLNPostNorm(c, c, ls_init=0.25)
            self.proto_mlp = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
            self.proto_post2 = AdaLNPostNorm(c, c, ls_init=0.25)
        self.s2p_attn = ScaledCosineAttention(c, num_heads, dropout=dropout)
        self.s2p_post1 = AdaLNPostNorm(c, c, ls_init=0.25)
        self.s2p_mlp = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        self.s2p_post2 = AdaLNPostNorm(c, c, ls_init=0.25)
        self.norm3d = nn.LayerNorm(c)

        # Stage 1 -> (nz/2, nx/2, ny/2) + Local XY Attn + Metric Vertical CLA + 2-Step Primal-Dual
        nz_mid, nx_mid, ny_mid = nz // 2, nx // 2, ny // 2
        self.proj_mid = nn.Conv2d(c, c, 1)
        self.up_mid = CoreMLSharpSubpixelUp3D(c, ch_mid)
        self.skip_mid = DepthConditionedSkip(c1, ch_mid, nz_mid)
        self.dec_mid1 = CondSepConv25DBlock(ch_mid, c, multiscale=False, ls_init=0.50)
        if self.use_stage1_xy_attn:
            self.stage1_xy_attn = LocalXYWindowAttn3D(
                ch_mid, c, wh=4, ww=4, heads=4, dropout=dropout, ls_init=0.15,
            )
        self.stage1_cla = MetricVerticalCLABlock3D(ch_mid, c, dp=nz_mid, heads=4, dropout=dropout, ls_init=0.20)
        self.coarse_occ_head = nn.Conv2d(ch_mid, 1, 1)
        self.coarse_rho_head = nn.Conv2d(ch_mid, 1, 1)
        self.coarse_occ_head2 = nn.Conv2d(ch_mid, 1, 1)
        self.coarse_rho_head2 = nn.Conv2d(ch_mid, 1, 1)
        with torch.no_grad():
            for oh, rh in ((self.coarse_occ_head, self.coarse_rho_head), (self.coarse_occ_head2, self.coarse_rho_head2)):
                oh.bias.fill_(-2.0)
                rh.weight.mul_(0.05)
                rh.bias.fill_(math.log(-RHO_AIR / RHO_MAX_V6))

        self.g_mid = OddPyramidGravity(nx_mid, ny_mid, nz_mid, cell_xy=2.0 * REF_CELL, dz_ref=2.0 * REF_CELL)
        self.bp_mid = BorderProjectorConv(nx_mid, ny_mid)
        for p in self.g_mid.parameters():
            p.requires_grad_(False)
        for p in self.bp_mid.parameters():
            p.requires_grad_(False)
        self.dual_mid = CenteredResidualDenoiser2D(in_ch=6, ch=max(16, min(24, ch_mid)), out_trust=True, center_mean=False)
        self.res_feedback_2d = nn.Sequential(nn.Conv2d(5, ch_mid, 3, padding=1), nn.GELU(), nn.Conv2d(ch_mid, ch_mid, 1))
        self.res_bp_mid = nn.Conv2d(2, ch_mid, 1)
        self.res_depth_gate = nn.Sequential(nn.Conv2d(3, ch_mid, 1), nn.Sigmoid())
        self.res_mid_gate = nn.Parameter(torch.tensor(0.25))
        self.res_mid_gate2 = nn.Parameter(torch.tensor(0.20))
        self.dec_mid2 = CondSepConv25DBlock(ch_mid, c, multiscale=False, ls_init=0.50)
        self.dec_mid_pd2 = CondSepConv25DBlock(ch_mid, c, multiscale=True, ls_init=0.45)
        if self.dec_depth > 2:
            self.extra_dec_mid = nn.ModuleList([
                CondSepConv25DBlock(ch_mid, c, multiscale=False, ls_init=0.40)
                for _ in range(self.dec_depth - 2)
            ])

        # Stage 2 -> Full-Res (nz, nx, ny), Wider ch_vox + 2-Step Primal-Dual (PD1 -> PD2)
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
        if self.use_dual_64:
            self.dual_64 = CenteredResidualDenoiser2D(in_ch=6, ch=max(16, min(24, ch_vox)), out_trust=True, center_mean=False)

        self.res_vox_2d = nn.Sequential(nn.Conv2d(6, ch_vox, 3, padding=1), nn.GELU(), nn.Conv2d(ch_vox, ch_vox, 1))
        self.res_vox_3d = nn.Conv2d(2, ch_vox, 1)
        self.res_vox_gate = nn.Parameter(torch.tensor(0.25))
        self.bp_z_beta = nn.Parameter(torch.tensor(0.85))
        self.dec_vox2 = CondSepConv25DBlock(ch_vox, c, multiscale=True, ls_init=0.50)

        if self.use_stage2_pd2:
            self.proto_head_pd2 = nn.Linear(c, ch_vox)
            self.rock_head_pd2 = nn.Conv2d(ch_vox, len(_ROCK_BOUNDS_V6), 1)
            self.res_head_pd2 = nn.Conv2d(ch_vox, 1, 1)
            with torch.no_grad():
                self.res_head_pd2.weight.mul_(0.25)
                self.res_head_pd2.bias.zero_()
            self.res_vox_2d_pd2 = nn.Sequential(nn.Conv2d(6, ch_vox, 3, padding=1), nn.GELU(), nn.Conv2d(ch_vox, ch_vox, 1))
            self.res_vox_3d_pd2 = nn.Conv2d(2, ch_vox, 1)
            self.res_vox_gate2 = nn.Parameter(torch.tensor(0.20))
            self.dec_vox_pd2 = CondSepConv25DBlock(ch_vox, c, multiscale=True, ls_init=0.45)

        if self.dec_depth > 2:
            self.extra_dec_vox = nn.ModuleList([
                CondSepConv25DBlock(ch_vox, c, multiscale=False, ls_init=0.40)
                for _ in range(self.dec_depth - 2)
            ])
        self.vox_drop = nn.Dropout3d(p=dropout) if dropout > 0 else nn.Identity()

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

        if self.use_amp_proj:
            self.amp_proj = PolarityAmplitudeProjector(init_gate=0.50, reg=0.08, max_delta=0.40)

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

    def _unpack_input(self, x: torch.Tensor):
        c_in = x.shape[1]
        gz = x[:, 0:1]
        terr = x[:, 1:2]
        valid_mask = x[:, 2:3].clamp(0.0, 1.0) if c_in >= 3 else torch.ones_like(gz)
        log_aspect = x[:, 3:4] if c_in >= 4 else torch.zeros_like(gz)
        clearance = x[:, 4:5].clamp(0.0, 8.0) if c_in >= 5 else torch.full_like(gz, 0.35 / REF_CELL)
        detrend_mode = x[:, 5:6].clamp(0.0, 1.0) if c_in >= 6 else torch.zeros_like(gz)
        return gz, terr, valid_mask, log_aspect, clearance, detrend_mode

    def _decode_v12_density(self, hv, cond, p_head, d_surf, mask, rock_head, res_head, dp_bias=None):
        return self._decode_density(hv, cond, p_head, d_surf, mask, rock_head, res_head, dp_bias=dp_bias)

    def _stage1_coarse_step(
        self, u, gn_mid_eff, gn_mid, valid_mid, detrend_mid, hf_mid, w_bp, s,
        z_obs_mid_m, aspect, mask_mid, d_gate_mid, d1_mid_safe, g_mid_geom,
        occ_head, rho_head, gate_param,
    ):
        b = u.shape[0]
        nz_mid, nx_mid, ny_mid = self.nz // 2, self.nx // 2, self.ny // 2
        u_flat = u.reshape(b, self.ch_mid, nz_mid * nx_mid, ny_mid)
        coarse_occ = torch.sigmoid(occ_head(u_flat)).reshape(b, 1, nz_mid, nx_mid, ny_mid)
        coarse_body = (RHO_AIR + (RHO_MAX_V6 - RHO_AIR) * torch.sigmoid(rho_head(u_flat))).reshape(
            b, 1, nz_mid, nx_mid, ny_mid
        )
        coarse_pred = coarse_occ * coarse_body * mask_mid

        g_coarse_mgal = self.g_mid(coarse_pred.squeeze(1), z_obs_mid_m, aspect, geom=g_mid_geom)
        g_hat_mid = g_coarse_mgal / s
        g_hat_mid_eff = ((1.0 - w_bp) * g_hat_mid + w_bp * self.bp_mid(g_hat_mid)) * valid_mid
        r_mid_raw = gn_mid_eff - g_hat_mid_eff
        d_nuis_mid, w_d_mid = self.dual_mid(
            torch.cat([gn_mid_eff, g_hat_mid_eff.detach(), r_mid_raw.detach(), valid_mid, detrend_mid, hf_mid], dim=1),
            valid_mid,
        )
        r_mid = w_d_mid * (r_mid_raw - d_nuis_mid)
        bp_mid_raw = self.g_mid.adjoint(r_mid, z_obs_mid_m, aspect, geom=g_mid_geom) * mask_mid.squeeze(1)
        bp_mid_norm = (bp_mid_raw / d1_mid_safe).unsqueeze(1)

        res_2d = self.res_feedback_2d(torch.cat([gn_mid, g_hat_mid, r_mid, valid_mid, detrend_mid], dim=1)).unsqueeze(2)
        bp_cat = torch.cat([bp_mid_norm, coarse_pred], dim=1).reshape(b, 2, nz_mid * nx_mid, ny_mid)
        res_bp_3d = self.res_bp_mid(bp_cat).reshape(b, self.ch_mid, nz_mid, nx_mid, ny_mid)
        u_next = u + gate_param.tanh() * ((res_2d + res_bp_3d) * d_gate_mid * mask_mid)
        return u_next, coarse_pred, d_nuis_mid, r_mid

    def _stage2_full_step(
        self, hv, cond, p_head, d_surf, mask, dp_bias, rock_head, res_head,
        gn, gn_eff, r_mid_up, valid_mask, detrend_mode, hf_ratio, w_bp, s,
        z_obs_m, aspect, d1_64_safe, w_bp_z, g_64_geom, res_2d_mod, res_3d_mod, gate_param,
    ):
        b = hv.shape[0]
        rho_step, _, _, _, _, _ = self._decode_density(
            hv, cond, p_head, d_surf, mask, rock_head, res_head, dp_bias=dp_bias,
        )
        g_step_mgal = self.g_64(rho_step.squeeze(1), z_obs_m, aspect, geom=g_64_geom)
        g_step_hat = g_step_mgal / s
        g_step_hat_eff = ((1.0 - w_bp) * g_step_hat + w_bp * self.bp_64(g_step_hat)) * valid_mask
        r_raw = gn_eff - g_step_hat_eff
        if self.use_dual_64:
            d_nuis, w_d = self.dual_64(
                torch.cat([gn_eff, g_step_hat_eff.detach(), r_raw.detach(), valid_mask, detrend_mode, hf_ratio], dim=1),
                valid_mask,
            )
            r_64 = w_d * (r_raw - d_nuis)
        else:
            d_nuis = None
            r_64 = r_raw
        bp_raw = self.g_64.adjoint(r_64, z_obs_m, aspect, geom=g_64_geom) * mask.squeeze(1)
        bp_norm = (bp_raw / d1_64_safe).unsqueeze(1)
        bp_z = bp_norm * w_bp_z

        f_2d = res_2d_mod(torch.cat([gn, g_step_hat, r_64, r_mid_up, valid_mask, detrend_mode], dim=1)).unsqueeze(2)
        vox_cat = torch.cat([bp_z, rho_step], dim=1).reshape(b, 2, self.nz * self.nx, self.ny)
        f_3d = res_3d_mod(vox_cat).reshape(b, self.ch_vox, self.nz, self.nx, self.ny)
        hv_next = hv + torch.tanh(gate_param) * (f_2d + f_3d) * mask
        return hv_next, rho_step, d_nuis, r_64, bp_norm

    def encode_2d(self, x: torch.Tensor) -> dict:
        b = x.shape[0]
        gz, terr, valid_mask, log_aspect, clearance, detrend_mode = self._unpack_input(x)
        clr_s = clearance / (clearance + 1.0)
        aspect = torch.exp(log_aspect.mean(dim=(2, 3), keepdim=True)).clamp(0.55, 1.40)
        clr_mean = clearance.mean(dim=(2, 3), keepdim=True)
        # Any non-raw Mod3D detrending mode (constant=0.33, planar=0.67, border_planar=1.0)
        # has already removed its affine trend from gz; apply full P_BP projection (w_bp=1.0)
        # so G(m) and gn_eff live in the exact same plane-annihilated subspace (raw=0.0 -> 0.0).
        w_bp = (detrend_mode.mean(dim=(2, 3), keepdim=True) * 5.0).clamp(0.0, 1.0)

        s = _abs_coreml(gz).amax(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        gn = gz / s
        gn_unmasked_eff = (1.0 - w_bp) * gn + w_bp * self.bp_64(gn)
        gn_eff = gn_unmasked_eff * valid_mask

        r3_raw = gn - self._avg(gn, 3)
        r25_raw = gn - self._avg(gn, 25)
        hf_ratio = (torch.sqrt(r3_raw * r3_raw + 1e-6) / (torch.sqrt(r25_raw * r25_raw + 1e-6) + 0.25)).clamp(0.0, 4.0) * 0.25

        if self.use_eq_denoiser:
            total_depth_m = self.nz * REF_CELL * aspect
            terr_m = terr * total_depth_m
            z_obs_m_enc = terr_m - clearance * REF_CELL
            d_nuis_in = self.pre_denoiser(
                gn_unmasked_eff, valid_mask, terr_m, z_obs_m_enc, clr_s, terr, hf_ratio,
            )
        else:
            d_nuis_in = self.pre_denoiser(
                torch.cat([gn_eff, hf_ratio, valid_mask, detrend_mode, terr], dim=1), valid_mask,
            )
        d_nuis_in_det = d_nuis_in.detach()
        gn_for_stem = gn - d_nuis_in_det

        stem_v5 = PotentialFieldTransformer3DV5._stem_features_v5(self, gn_for_stem, terr, valid_mask)
        if self.use_deriv_stem:
            deriv_feats = self.deriv_stem(gn_for_stem, valid_mask)
            h_in = torch.cat([stem_v5, detrend_mode * 2.0 - 1.0, d_nuis_in_det, deriv_feats], dim=1)
        else:
            h_in = torch.cat([stem_v5, detrend_mode * 2.0 - 1.0, d_nuis_in_det], dim=1)

        s_flat = s.reshape(b, 1)
        s_slab = s_flat / SLAB
        s_eff_flat = (_abs_coreml(gn_eff).amax(dim=(2, 3), keepdim=True).clamp_min(1e-6) * s).reshape(b, 1)
        s_eff_slab = s_eff_flat / SLAB
        s_vec = torch.cat([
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
            torch.log(s_eff_slab + 1e-4) * 0.25,
            s_eff_slab / (s_eff_slab + 1.0),
        ], dim=1)
        se = self.scale_mlp(s_vec)

        f0 = self.enc0(h_in)
        df0, df2 = self.dct_branch(gn_for_stem, valid_mask, se)
        f0 = f0 + df0
        f1 = self.enc1(f0)
        f2 = self.enc2(f1) + df2

        t2 = f2.flatten(2).transpose(1, 2) + self.pos2d
        t2 = t2 + self.post2d_1(self.attn2d(t2, t2), se)
        t2 = t2 + self.post2d_2(self.mlp2d(t2), se)

        enc = {
            "t2": t2, "se": se,
            "s": s, "gn": gn, "gn_eff": gn_eff,
            "valid_mask": valid_mask, "clr_s": clr_s,
            "detrend_mode": detrend_mode, "aspect": aspect, "clr_mean": clr_mean,
            "w_bp": w_bp, "hf_ratio": hf_ratio, "d_nuis_in": d_nuis_in,
        }
        enc.update(self._build_scene_geometry_cache(
            f0, f1, gn, terr, valid_mask, log_aspect, clearance, detrend_mode, aspect, w_bp, hf_ratio,
        ))
        return enc

    def decode_3d(self, enc: dict, z_noise: torch.Tensor | None = None,
                  return_aux: bool = False, return_logvar: bool = True):
        t2, se = enc["t2"], enc["se"]
        s, gn, gn_eff = enc["s"], enc["gn"], enc["gn_eff"]
        valid_mask, clr_s, detrend_mode = enc["valid_mask"], enc["clr_s"], enc["detrend_mode"]
        aspect, clr_mean, w_bp = enc["aspect"], enc["clr_mean"], enc["w_bp"]
        hf_ratio, d_nuis_in = enc["hf_ratio"], enc["d_nuis_in"]
        z_obs_m, z_obs_mid_m = enc["z_obs_m"], enc["z_obs_mid_m"]
        mask_mid, gn_mid, valid_mid = enc["mask_mid"], enc["gn_mid"], enc["valid_mid"]
        detrend_mid, hf_mid, gn_mid_eff = enc["detrend_mid"], enc["hf_mid"], enc["gn_mid_eff"]
        g_mid_geom, d1_mid_safe, d_gate_mid = enc["g_mid_geom"], enc["d1_mid_safe"], enc["d_gate_mid"]
        d_surf, mask, dp_bias = enc["d_surf"], enc["mask"], enc["dp_bias"]
        g_64_geom, d1_64_safe, w_bp_z = enc["g_64_geom"], enc["d1_64_safe"], enc["w_bp_z"]
        b = se.shape[0]

        cond = se if z_noise is None else (se + self.fgn_mlp(z_noise))

        u, p_ctx = self._run_stage0_to_mid(
            t2, cond, enc["terr_coarse"], enc["clear_coarse_2d"],
            enc["asp_coarse_2d"], enc["valid_coarse_2d"], aspect, clr_mean, z_noise,
        )
        u = u + enc["skip_mid_out"]
        u = self.dec_mid1(u, cond)
        if self.use_stage1_xy_attn:
            u = self.stage1_xy_attn(u, cond)

        u, coarse_pred_1, _, _ = self._stage1_coarse_step(
            u, gn_mid_eff, gn_mid, valid_mid, detrend_mid, hf_mid, w_bp, s,
            z_obs_mid_m, aspect, mask_mid, d_gate_mid, d1_mid_safe, g_mid_geom,
            self.coarse_occ_head, self.coarse_rho_head, self.res_mid_gate,
        )
        u_mid = self.dec_mid2(u, cond)
        u_mid = self.stage1_cla(u_mid, cond, aspect, clr_mean)
        u_mid, coarse_pred, d_nuis_mid, r_mid_last = self._stage1_coarse_step(
            u_mid, gn_mid_eff, gn_mid, valid_mid, detrend_mid, hf_mid, w_bp, s,
            z_obs_mid_m, aspect, mask_mid, d_gate_mid, d1_mid_safe, g_mid_geom,
            self.coarse_occ_head2, self.coarse_rho_head2, self.res_mid_gate2,
        )
        u_mid = self.dec_mid_pd2(u_mid, cond)
        if self.dec_depth > 2:
            for blk in self.extra_dec_mid:
                u_mid = blk(u_mid, cond)

        u2 = self.up_vox(u_mid)
        hv = u2 + enc["skip_vox_out"] + self.scale_vox(cond).reshape(b, self.ch_vox, 1, 1, 1)
        hv = self.dec_vox1(hv, cond)

        r_mid_up = F.interpolate(r_mid_last, scale_factor=2.0, mode="bilinear", align_corners=False)

        p_head_init = self.proto_head_init(p_ctx)
        hv, rho_init, d_nuis_64, r_64, bp_64_norm = self._stage2_full_step(
            hv, cond, p_head_init, d_surf, mask, dp_bias, self.rock_head_init, self.res_head_init,
            gn, gn_eff, r_mid_up, valid_mask, detrend_mode, hf_ratio, w_bp, s,
            z_obs_m, aspect, d1_64_safe, w_bp_z, g_64_geom, self.res_vox_2d, self.res_vox_3d, self.res_vox_gate,
        )
        hv = self.dec_vox2(hv, cond)

        if self.use_stage2_pd2:
            p_head_pd2 = self.proto_head_pd2(p_ctx)
            hv, rho_init_2, d_nuis_64, r_64, bp_64_norm = self._stage2_full_step(
                hv, cond, p_head_pd2, d_surf, mask, dp_bias, self.rock_head_pd2, self.res_head_pd2,
                gn, gn_eff, r_mid_up, valid_mask, detrend_mode, hf_ratio, w_bp, s,
                z_obs_m, aspect, d1_64_safe, w_bp_z, g_64_geom, self.res_vox_2d_pd2, self.res_vox_3d_pd2, self.res_vox_gate2,
            )
            hv = self.dec_vox_pd2(hv, cond)
            rho_init = rho_init_2

        if self.dec_depth > 2:
            for blk in self.extra_dec_vox:
                hv = blk(hv, cond)
        hv = self.vox_drop(hv)

        p_head = self.proto_head(p_ctx)
        pred_raw, probs, logits, occ, probs_4d, hv_4d = self._decode_density(
            hv, cond, p_head, d_surf, mask, self.rock_head, self.res_head, dp_bias=dp_bias,
        )

        if self.use_amp_proj:
            pred = self.amp_proj(
                pred_raw, self.g_64, self.bp_64, gn_eff,
                None if d_nuis_64 is None else d_nuis_64.detach(),
                s, w_bp, valid_mask, z_obs_m, aspect, mask, g_geom=g_64_geom,
            )
        else:
            pred = pred_raw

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
            "is_v11_1": True,
            "is_v12": True,
            "logits": logits,
            "probs": probs,
            "edt": edt,
            "log_var": log_var,
            "coarse_pred": coarse_pred,
            "coarse_pred_init": coarse_pred_1,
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
            "d_nuis_in": d_nuis_in,
            "enc_t2": t2,
        }
        return pred, log_var, aux_out


def create_v12_model(nx: int = 64, ny: int = 64, nz: int = 32, model_size: str = "heavy", **overrides):
    """Instantiate a v12 model from ``V12_SIZE_PRESETS`` with optional keyword overrides."""
    cfg = dict(V12_SIZE_PRESETS[model_size])
    cfg.update(overrides)
    cfg["variant"] = "v12"
    return PotentialFieldTransformer3DV12(nx, ny, nz, **cfg)


def load_v11_to_v12_warmstart(
    target_model: torch.nn.Module,
    src_state_dict: dict[str, torch.Tensor],
) -> tuple[set[str], dict[str, int]]:
    """Warm-start a v12 model from a v11/v11.1 checkpoint with block-triangular channel isolation.

    Transfers:
      1. Exact name+shape tensors verbatim (~80.5% of heavy params).
      2. Odd-block FFN rename ``blocks.{i}.mlp.4.*`` -> ``blocks.{i}.mlp.3.*``.
      3. Odd-block ``blocks.{i}.attn_xy.*`` -> ``attn_x.*`` & ``attn_y.*`` (with ``o.*`` scaled by 0.5).
      4. Block-triangular widening for ``enc0.0.weight`` (20->23 ch) and ``ch_vox`` (36->48 ch):
         - Reader heads zero-init ``36:48`` so Epoch-0 predictions match ``0:36``.
         - Internal convs zero ONLY the upper-right cross-coupling block ``[:s0, s1:] = 0`` while
           retaining small ``0.08x`` Kaiming weights on ``[s0:]`` and ``ls[:, 36:48] = 0.10``, avoiding
           ``0 * 0`` dead-channel saddle points and keeping ``0:36`` uncontaminated.
         - FiLM ``(gamma, beta)`` halves are split and placed into their respective widened halves.
      5. Stage-2 PD2 heads warm-started from ``*_init`` with ``dec_vox_pd2.ls = 0.02`` and
         ``res_vox_gate2 = 0.02`` for immediate Step-1 gradients without Epoch-0 shock.
      6. Calibrates ``logit_log_scale = log(8.0)`` (``scale = 48.0``) to match ``v11.1``'s
         unnormalized ``||p_head|| * ||hv|| / sqrt(ch_vox)`` magnitude (~50) while keeping
         head-calibration biases unfrozen during warmup.

    Returns ``(exact_keys, stats)`` where ``exact_keys`` are the verbatim-transferred backbone keys
    that ``--freeze-backbone-epochs`` holds frozen while new/adapted v12 modules warm up.
    """
    dst_sd = target_model.state_dict()
    new_sd = {k: v.clone() for k, v in dst_sd.items()}
    exact_keys: set[str] = set()
    n_exact = n_remapped = n_sliced = n_pd2 = n_new = 0

    reader_zero_tail_prefixes = (
        "enc0.0.weight",
        "proto_head.", "proto_head_init.",
        "rock_head.", "rock_head_init.",
        "res_head.", "res_head_init.",
        "edt_head.", "logvar_out.",
    )
    unfrozen_head_prefixes = (
        "logit_log_scale", "proto_bias.", "cls_depth_prior.",
        "occ_bias", "occ_sharpness", "cls_sharpness",
    )

    def _copy_reader_zero_tail(dst_t: torch.Tensor, src_t: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(dst_t)
        sl = tuple(slice(0, s) for s in src_t.shape)
        out[sl] = src_t.to(device=dst_t.device, dtype=dst_t.dtype)
        return out

    def _copy_block_triangular(dst_t: torch.Tensor, src_t: torch.Tensor) -> torch.Tensor:
        st = src_t.to(device=dst_t.device, dtype=dst_t.dtype)
        if dst_t.ndim == 1:
            out = torch.zeros_like(dst_t)
            out[:st.shape[0]] = st
            return out
        # Keep tiny symmetry-breaking Kaiming init on new output channels [s0:] so gradients flow
        # without perturbing F.normalize(hv_4d), and zero upper-right [:s0, s1:] so 36:48 never leaks into 0:36.
        out = dst_t.clone() * 0.02
        s0 = st.shape[0]
        if dst_t.ndim >= 2 and st.shape[1] < dst_t.shape[1]:
            out[:s0, st.shape[1]:] = 0.0
        sl = tuple(slice(0, s) for s in st.shape)
        out[sl] = st
        return out

    with torch.no_grad():
        for k, dst_t in dst_sd.items():
            # 0) Recalibrate v12 cosine-normalized logit scale to match v11.1 unnormalized dot-product (~50)
            if k == "logit_log_scale":
                new_sd[k] = torch.full_like(dst_t, math.log(8.0))
                n_remapped += dst_t.numel()
                continue

            # 1) Direct exact match
            if k in src_state_dict and src_state_dict[k].shape == dst_t.shape:
                new_sd[k] = src_state_dict[k].to(device=dst_t.device, dtype=dst_t.dtype).clone()
                if not any(k.startswith(pref) for pref in unfrozen_head_prefixes):
                    exact_keys.add(k)
                n_exact += dst_t.numel()
                continue

            # 2) Odd-block FFN index shift: v11.1 mlp.4.* -> v12 mlp.3.*
            if ".mlp.3." in k:
                src_k = k.replace(".mlp.3.", ".mlp.4.")
                if src_k in src_state_dict and src_state_dict[src_k].shape == dst_t.shape:
                    new_sd[k] = src_state_dict[src_k].to(device=dst_t.device, dtype=dst_t.dtype).clone()
                    exact_keys.add(k)
                    n_remapped += dst_t.numel()
                    continue

            # 3) Odd-block factorized XY attention: v11.1 attn_xy.* -> v12 attn_x.* & attn_y.*
            if ".attn_x." in k or ".attn_y." in k:
                src_k = k.replace(".attn_x.", ".attn_xy.").replace(".attn_y.", ".attn_xy.")
                if src_k in src_state_dict and src_state_dict[src_k].shape == dst_t.shape:
                    t_src = src_state_dict[src_k].to(device=dst_t.device, dtype=dst_t.dtype).clone()
                    if k.endswith(".o.weight") or k.endswith(".o.bias"):
                        t_src.mul_(0.5)
                    new_sd[k] = t_src
                    n_remapped += dst_t.numel()
                    continue

            # 4) Same-name widened tensor (enc0 20->23 ch, ch_vox 36->48 ch)
            if k in src_state_dict:
                src_t = src_state_dict[k]
                if src_t.ndim == dst_t.ndim and all(s <= d for s, d in zip(src_t.shape, dst_t.shape)):
                    if ".film." in k and src_t.shape[0] % 2 == 0 and dst_t.shape[0] % 2 == 0:
                        s_half = src_t.shape[0] // 2
                        d_half = dst_t.shape[0] // 2
                        out = torch.zeros_like(dst_t)
                        st = src_t.to(device=dst_t.device, dtype=dst_t.dtype)
                        out[:s_half] = st[:s_half]
                        out[d_half:d_half + s_half] = st[s_half:]
                        new_sd[k] = out
                    elif k.endswith((".g1.weight", ".g2.weight")):
                        out = torch.ones_like(dst_t)
                        out[:src_t.shape[0]] = src_t.to(device=dst_t.device, dtype=dst_t.dtype)
                        new_sd[k] = out
                    elif k.endswith(".ls"):
                        # Non-zero LayerScale on widened channels prevents 0 * 0 gradient deadlock
                        out = torch.full_like(dst_t, 0.05)
                        sl = tuple(slice(0, s) for s in src_t.shape)
                        out[sl] = src_t.to(device=dst_t.device, dtype=dst_t.dtype)
                        new_sd[k] = out
                    elif any(k.startswith(pref) for pref in reader_zero_tail_prefixes):
                        new_sd[k] = _copy_reader_zero_tail(dst_t, src_t)
                    else:
                        new_sd[k] = _copy_block_triangular(dst_t, src_t)
                    n_sliced += dst_t.numel()
                    continue

            # 5) Stage-2 PD2 heads warm-started from *_init; small non-zero gate/LayerScale for Step-1 gradients
            if k.startswith(("proto_head_pd2.", "rock_head_pd2.", "res_head_pd2.")):
                src_k = k.replace("_pd2.", "_init.")
                if src_k in src_state_dict:
                    src_t = src_state_dict[src_k]
                    if src_t.ndim == dst_t.ndim and all(s <= d for s, d in zip(src_t.shape, dst_t.shape)):
                        new_sd[k] = _copy_reader_zero_tail(dst_t, src_t)
                        n_pd2 += dst_t.numel()
                        continue
            if k == "res_vox_gate2" or k == "dec_vox_pd2.ls":
                new_sd[k] = torch.full_like(dst_t, 0.02)
                n_pd2 += dst_t.numel()
                continue

            n_new += dst_t.numel()

    target_model.load_state_dict(new_sd, strict=True)
    stats = {
        "exact_params": n_exact,
        "remapped_params": n_remapped,
        "sliced_params": n_sliced,
        "pd2_init_params": n_pd2,
        "new_params": n_new,
        "total_params": n_exact + n_remapped + n_sliced + n_pd2 + n_new,
    }
    return exact_keys, stats


def load_v12_pruned_warmstart(
    target_model: torch.nn.Module,
    src_state_dict: dict[str, torch.Tensor],
) -> tuple[set[str], dict[str, int]]:
    """Surgically transfer weights from a full v12 checkpoint into a pruned v12 model.

    Preserves all trained parameters verbatim (including calibrated ``logit_log_scale``,
    head biases, ``amp_proj``, and ``fgn_*`` modules), slices ``enc0.0.weight`` along
    input channels (e.g. 23 -> 20 when ``use_deriv_stem=False``), and drops disabled
    submodules (e.g. Stage-2 PD2 when ``use_stage2_pd2=False``). Raises if any target
    parameter cannot be populated cleanly from ``src_state_dict``.
    """
    dst_sd = target_model.state_dict()
    new_sd: dict[str, torch.Tensor] = {}
    exact_keys: set[str] = set()
    n_exact = n_sliced = 0

    with torch.no_grad():
        for k, dst_t in dst_sd.items():
            if k not in src_state_dict:
                raise RuntimeError(
                    f"load_v12_pruned_warmstart: target key '{k}' missing from source v12 checkpoint"
                )
            src_t = src_state_dict[k]
            if src_t.shape == dst_t.shape:
                new_sd[k] = src_t.to(device=dst_t.device, dtype=dst_t.dtype).clone()
                exact_keys.add(k)
                n_exact += dst_t.numel()
            elif (
                k == "enc0.0.weight"
                and src_t.ndim == dst_t.ndim == 4
                and src_t.shape[0] == dst_t.shape[0]
                and src_t.shape[2:] == dst_t.shape[2:]
                and src_t.shape[1] > dst_t.shape[1]
            ):
                new_sd[k] = src_t[:, :dst_t.shape[1]].to(device=dst_t.device, dtype=dst_t.dtype).clone()
                n_sliced += dst_t.numel()
            else:
                raise RuntimeError(
                    f"load_v12_pruned_warmstart: incompatible shape for '{k}': "
                    f"src={tuple(src_t.shape)} vs dst={tuple(dst_t.shape)}"
                )

    target_model.load_state_dict(new_sd, strict=True)
    src_total = sum(int(v.numel()) for v in src_state_dict.values())
    dst_total = n_exact + n_sliced
    stats = {
        "exact_params": n_exact,
        "sliced_params": n_sliced,
        "dropped_params": max(0, src_total - dst_total),
        "total_params": dst_total,
    }
    return exact_keys, stats
