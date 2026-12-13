"""V13 Joint Gravity + Airborne Pohanka FTG 3D Potential-Field Transformer & Presets."""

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
from v12.blocks import MetricAxialV2Block3D, MetricVerticalCLABlock3D
from v13.blocks import JointGravityFTGAmplitudeProjector, OddPyramidPohankaFTG

_V13_CH_VOX = {"slim": 32, "base": 40, "heavy": 48}

V13_SIZE_PRESETS = {
    sz: {
        "variant": "v13",
        "model_size": sz,
        "embed_dim": cfg["embed_dim"],
        "num_heads": cfg["num_heads"],
        "depth": cfg["depth"],
        "ch_mid": cfg["ch_mid"],
        "ch_vox": _V13_CH_VOX[sz],
        "n_sub": cfg["n_sub"],
        "dec_depth": cfg["dec_depth"],
        "num_classes": cfg["num_classes"],
        "dropout": cfg["dropout"],
        "in_channels": 13,
        "fgn_dim": 32,
        "use_eq_denoiser": True,
        "use_ftg_physics": True,
        "use_amp_proj": True,
        "use_stage1_xy_attn": True,
        "use_spatial_fgn": True,
        "eq_n_steps": 4,
        "eq_dz_m": 25.0,
    }
    for sz, cfg in V5_SIZE_PRESETS.items()
}

V13_GROUND_SIZE_PRESETS = {
    sz: {
        "variant": "v13_ground",
        "model_size": sz,
        "embed_dim": cfg["embed_dim"],
        "num_heads": cfg["num_heads"],
        "depth": cfg["depth"],
        "ch_mid": cfg["ch_mid"],
        "ch_vox": _V13_CH_VOX[sz],
        "n_sub": cfg["n_sub"],
        "dec_depth": cfg["dec_depth"],
        "num_classes": cfg["num_classes"],
        "dropout": cfg["dropout"],
        "in_channels": 6,
        "fgn_dim": 32,
        "use_eq_denoiser": True,
        "use_deriv_stem": False,
        "use_stage2_pd2": False,
        "use_amp_proj": True,
        "use_metric_z_bias": True,
        "use_stage1_xy_attn": True,
        "use_spatial_fgn": True,
        "eq_n_steps": 4,
        "eq_dz_m": 25.0,
    }
    for sz, cfg in V5_SIZE_PRESETS.items()
}


class PotentialFieldTransformer3DV13(nn.Module):
    """V13 modality-masked joint gravity (g_z) + analytical Pohanka airborne FTG 3D transformer.

    Input contract ``(B, 13, 64, 64)`` (also accepts legacy 6-channel ``g_z``-only inputs):
      * 0..5  : ``[gz, terr, valid_mask_gz, log_aspect, clearance_gz, detrend_mode]`` (exact v12 contract)
      * 6..10 : ``[g_zz, g_xz, g_yz, g_uv, g_xy]`` in length-scale-invariant Eotvos
      * 11    : ``valid_mask_ftg`` in [0, 1] (0 = FTG absent / missing flight lines)
      * 12    : ``clearance_ftg`` = ``ftg_clearance_m / dxy`` in [0, 8.0] (independent of ``clearance_gz``)

    Built on the pruned v12 backbone (no redundant ``deriv_stem`` or ``Stage-2 PD2``) so warm-starting
    from pruned ``v12_heavy`` reproduces v12's exact ``g_z``-only predictions at Epoch 0 (<1e-5) while
    adding compact Pohanka ``OddPyramidPohankaFTG`` Stage-1/Stage-2 residual feedback and joint
    ``(g_z, g_zz)`` amplitude calibration.
    """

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
        in_channels: int = 13,
        fgn_dim: int = 32,
        use_eq_denoiser: bool = True,
        use_ftg_physics: bool = True,
        use_amp_proj: bool = True,
        use_stage1_xy_attn: bool = True,
        use_spatial_fgn: bool = True,
        eq_n_steps: int = 4,
        eq_dz_m: float = 25.0,
        variant: str = "v13",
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
        self.use_ftg_physics = bool(use_ftg_physics)
        self.use_amp_proj = bool(use_amp_proj)
        self.use_stage1_xy_attn = bool(use_stage1_xy_attn)
        self.use_spatial_fgn = bool(use_spatial_fgn)
        self.eq_n_steps = int(eq_n_steps)
        self.eq_dz_m = float(eq_dz_m)

        c = int(embed_dim)
        c0, c1 = max(24, c // 4), max(48, c // 2)

        # 12-dim v12 gravity conditioning MLP + zero-init 6-dim FTG conditioning branch + FGN latent MLP
        self.scale_mlp = nn.Sequential(nn.Linear(12, c), nn.GELU(), nn.Linear(c, c))
        self.ftg_scale_mlp = nn.Sequential(nn.Linear(6, c), nn.GELU(), nn.Linear(c, c))
        with torch.no_grad():
            self.ftg_scale_mlp[-1].weight.zero_()
            self.ftg_scale_mlp[-1].bias.zero_()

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

        if self.use_eq_denoiser:
            self.pre_denoiser = EquivalentLayerDenoiser2D(
                nx=nx, ny=ny, n_steps=self.eq_n_steps, ch=max(16, min(24, c0)),
                dz_eq_m=self.eq_dz_m, pad=4, learned=True,
            )
        else:
            self.pre_denoiser = CenteredResidualDenoiser2D(
                in_ch=5, ch=max(16, min(24, c0)), out_trust=False, center_mean=True,
            )

        self.dct_branch = StaticDCT2DContinuation(
            nx=nx, ny=ny, n_bands=8, n_rad=16, c0_out=c0, c2_out=c, cond_dim=c, use_edge_taper=True,
        )

        # 20 pruned-v12 gravity stem channels + 7 FTG channels ([gzz, gxz, gyz, guv, gxy, valid_ftg, clr_ftg_s])
        self.enc0 = nn.Sequential(
            nn.Conv2d(27, c0, 3, padding=1), nn.GroupNorm(_gn_groups(c0), c0), nn.GELU(),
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
        self.proto_attn = ScaledCosineAttention(c, num_heads, dropout=dropout)
        self.proto_post1 = AdaLNPostNorm(c, c, ls_init=0.25)
        self.proto_mlp = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        self.proto_post2 = AdaLNPostNorm(c, c, ls_init=0.25)
        self.s2p_attn = ScaledCosineAttention(c, num_heads, dropout=dropout)
        self.s2p_post1 = AdaLNPostNorm(c, c, ls_init=0.25)
        self.s2p_mlp = nn.Sequential(nn.LayerNorm(c), nn.Linear(c, 2 * c), nn.GELU(), nn.Linear(2 * c, c))
        self.s2p_post2 = AdaLNPostNorm(c, c, ls_init=0.25)
        self.norm3d = nn.LayerNorm(c)

        # Stage 1 -> (nz/2, nx/2, ny/2) + Local XY Attn + Metric Vertical CLA + Gravity & Pohanka FTG Primal-Dual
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

        if self.use_ftg_physics:
            self.ftg_mid = OddPyramidPohankaFTG(
                nx_mid, ny_mid, nz_mid, cell_xy=2.0 * REF_CELL, dz_ref=2.0 * REF_CELL,
                components=("g_zz", "g_xz", "g_yz"),
            )
            for p in self.ftg_mid.parameters():
                p.requires_grad_(False)
            # 2D feedback: [ftg_obs_3, ftg_hat_3, ftg_res_3, valid_ftg] = 10 ch
            self.res_ftg_mid_2d = nn.Sequential(nn.Conv2d(10, ch_mid, 3, padding=1), nn.GELU(), nn.Conv2d(ch_mid, ch_mid, 1))
            self.res_ftg_mid_3d = nn.Conv2d(2, ch_mid, 1)
            self.res_ftg_mid_gate = nn.Parameter(torch.tensor(0.02))
            self.res_ftg_mid_gate2 = nn.Parameter(torch.tensor(0.02))
            with torch.no_grad():
                for mod in (self.res_ftg_mid_2d[-1], self.res_ftg_mid_3d):
                    mod.weight.mul_(0.10)
                    mod.bias.zero_()

        self.dec_mid2 = CondSepConv25DBlock(ch_mid, c, multiscale=False, ls_init=0.50)
        self.dec_mid_pd2 = CondSepConv25DBlock(ch_mid, c, multiscale=True, ls_init=0.45)
        if self.dec_depth > 2:
            self.extra_dec_mid = nn.ModuleList([
                CondSepConv25DBlock(ch_mid, c, multiscale=False, ls_init=0.40)
                for _ in range(self.dec_depth - 2)
            ])

        # Stage 2 -> Full-Res (nz, nx, ny), Pruned 1-Step Primal-Dual (Gravity + Pohanka g_zz)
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
        self.dual_64 = CenteredResidualDenoiser2D(in_ch=6, ch=max(16, min(24, ch_vox)), out_trust=True, center_mean=False)

        self.res_vox_2d = nn.Sequential(nn.Conv2d(6, ch_vox, 3, padding=1), nn.GELU(), nn.Conv2d(ch_vox, ch_vox, 1))
        self.res_vox_3d = nn.Conv2d(2, ch_vox, 1)
        self.res_vox_gate = nn.Parameter(torch.tensor(0.25))
        self.bp_z_beta = nn.Parameter(torch.tensor(0.85))

        if self.use_ftg_physics:
            self.ftg_64 = OddPyramidPohankaFTG(
                nx, ny, nz, cell_xy=REF_CELL, dz_ref=REF_CELL, components=("g_zz",),
            )
            for p in self.ftg_64.parameters():
                p.requires_grad_(False)
            # 2D feedback: [gzz_obs, gzz_hat, r_gzz, r_gzz_mid_up, valid_ftg] = 5 ch
            self.res_ftg_vox_2d = nn.Sequential(nn.Conv2d(5, ch_vox, 3, padding=1), nn.GELU(), nn.Conv2d(ch_vox, ch_vox, 1))
            self.res_ftg_vox_3d = nn.Conv2d(2, ch_vox, 1)
            self.res_ftg_vox_gate = nn.Parameter(torch.tensor(0.02))
            with torch.no_grad():
                for mod in (self.res_ftg_vox_2d[-1], self.res_ftg_vox_3d):
                    mod.weight.mul_(0.10)
                    mod.bias.zero_()

        self.dec_vox2 = CondSepConv25DBlock(ch_vox, c, multiscale=True, ls_init=0.50)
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
            self.amp_proj = JointGravityFTGAmplitudeProjector(init_gate=0.50, init_ftg_weight=0.50, reg=0.08, max_delta=0.40)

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

    def _unpack_input(self, x: torch.Tensor):
        c_in = x.shape[1]
        gz = x[:, 0:1]
        terr = x[:, 1:2]
        valid_mask = x[:, 2:3].clamp(0.0, 1.0) if c_in >= 3 else torch.ones_like(gz)
        log_aspect = x[:, 3:4] if c_in >= 4 else torch.zeros_like(gz)
        clearance = x[:, 4:5].clamp(0.0, 8.0) if c_in >= 5 else torch.full_like(gz, 0.35 / REF_CELL)
        detrend_mode = x[:, 5:6].clamp(0.0, 1.0) if c_in >= 6 else torch.zeros_like(gz)
        if c_in >= 13:
            ftg = x[:, 6:11]
            valid_ftg = x[:, 11:12].clamp(0.0, 1.0)
            clearance_ftg = x[:, 12:13].clamp(0.0, 8.0)
        else:
            ftg = torch.zeros((x.shape[0], 5, x.shape[2], x.shape[3]), device=x.device, dtype=x.dtype)
            valid_ftg = torch.zeros_like(gz)
            clearance_ftg = torch.zeros_like(gz)
        return gz, terr, valid_mask, log_aspect, clearance, detrend_mode, ftg, valid_ftg, clearance_ftg

    def _decode_v13_density(self, hv, cond, p_head, d_surf, mask, rock_head, res_head):
        b, ch, d, h, w = hv.shape
        hv_4d = hv.permute(0, 2, 1, 3, 4).reshape(b * d, ch, h, w)
        hv_n = F.normalize(hv_4d, p=2, dim=1, eps=1e-4)
        p_n = F.normalize(p_head, p=2, dim=-1, eps=1e-4)
        scale = torch.exp(self.logit_log_scale.clamp(-2.0, 2.5)) * 6.0
        bias_sub = self.proto_bias(cond).reshape(b, self.num_classes * self.n_sub, 1)
        hv_flat = hv_n.reshape(b, d, ch, h * w).permute(0, 2, 1, 3).reshape(b, ch, d * h * w)
        sub_logits = (torch.bmm(p_n, hv_flat) * scale + bias_sub).reshape(b, self.num_classes, self.n_sub, d * h * w)
        logits_4d = torch.logsumexp(sub_logits, dim=2).reshape(b, self.num_classes, d, h, w)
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

    def _stage1_coarse_step(
        self, u, gn_mid_eff, gn_mid, valid_mid, detrend_mid, hf_mid, w_bp, s,
        z_obs_mid_m, aspect, mask_mid, d_surf_mid, clear_m, d1_mid_safe,
        ftg_mid_n3, valid_ftg_mid, z_obs_ftg_mid_m, s_ftg, d1_ftg_mid_safe, has_ftg_5d,
        occ_head, rho_head, gate_param, ftg_gate_param,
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
        bp_cat = torch.cat([bp_mid_norm, coarse_pred], dim=1).reshape(b, 2, nz_mid * nx_mid, ny_mid)
        res_bp_3d = self.res_bp_mid(bp_cat).reshape(b, self.ch_mid, nz_mid, nx_mid, ny_mid)
        z_m = self.z_top_mid.expand(b, 1, nz_mid, nx_mid, ny_mid)
        d_gate = self.res_depth_gate(
            torch.cat([d_surf_mid, z_m, clear_m], dim=1).reshape(b, 3, nz_mid * nx_mid, ny_mid)
        ).reshape(b, self.ch_mid, nz_mid, nx_mid, ny_mid)
        u_next = u + gate_param.tanh() * ((res_2d + res_bp_3d) * d_gate * mask_mid)

        r_gzz_mid = torch.zeros((b, 1, nx_mid, ny_mid), device=u.device, dtype=u.dtype)
        if self.use_ftg_physics:
            ftg_hat_mid = (self.ftg_mid(coarse_pred.squeeze(1), z_obs_ftg_mid_m, aspect) / s_ftg) * valid_ftg_mid
            r_ftg_mid = (ftg_mid_n3 - ftg_hat_mid) * valid_ftg_mid
            r_gzz_mid = r_ftg_mid[:, 0:1]
            bp_ftg_raw = self.ftg_mid.adjoint(r_ftg_mid, z_obs_ftg_mid_m, aspect) * mask_mid.squeeze(1)
            bp_ftg_norm = (bp_ftg_raw / d1_ftg_mid_safe).unsqueeze(1)
            f2d = self.res_ftg_mid_2d(
                torch.cat([ftg_mid_n3, ftg_hat_mid, r_ftg_mid, valid_ftg_mid], dim=1)
            ).unsqueeze(2)
            f3d_cat = torch.cat([bp_ftg_norm, coarse_pred], dim=1).reshape(b, 2, nz_mid * nx_mid, ny_mid)
            f3d = self.res_ftg_mid_3d(f3d_cat).reshape(b, self.ch_mid, nz_mid, nx_mid, ny_mid)
            u_next = u_next + has_ftg_5d * ftg_gate_param.tanh() * ((f2d + f3d) * d_gate * mask_mid)

        return u_next, coarse_pred, d_nuis_mid, r_mid, r_gzz_mid

    def encode_2d(self, x: torch.Tensor) -> dict:
        b = x.shape[0]
        gz, terr, valid_mask, log_aspect, clearance, detrend_mode, ftg, valid_ftg, clearance_ftg = self._unpack_input(x)
        has_gz = (valid_mask.mean(dim=(2, 3), keepdim=True) * 20.0).clamp(0.0, 1.0)
        has_ftg = (valid_ftg.mean(dim=(2, 3), keepdim=True) * 20.0).clamp(0.0, 1.0)
        clearance = clearance * has_gz
        clearance_ftg = clearance_ftg * has_ftg
        clr_s = clearance / (clearance + 1.0)
        clr_ftg_s = (clearance_ftg / (clearance_ftg + 1.0)) * valid_ftg
        aspect = torch.exp(log_aspect.mean(dim=(2, 3), keepdim=True)).clamp(0.55, 1.40)
        clr_mean = clearance.mean(dim=(2, 3), keepdim=True)
        clr_ftg_mean = clearance_ftg.mean(dim=(2, 3), keepdim=True)
        w_bp = (detrend_mode.mean(dim=(2, 3), keepdim=True) * 5.0).clamp(0.0, 1.0)

        s_raw = _abs_coreml(gz).amax(dim=(2, 3), keepdim=True).clamp_min(1e-4)
        s = has_gz * s_raw + (1.0 - has_gz) * 1.0
        gn = (gz / s) * has_gz
        gn_unmasked_eff = ((1.0 - w_bp) * gn + w_bp * self.bp_64(gn)) * has_gz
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
            ) * has_gz
        else:
            d_nuis_in = self.pre_denoiser(
                torch.cat([gn_eff, hf_ratio, valid_mask, detrend_mode, terr], dim=1), valid_mask,
            ) * has_gz
        d_nuis_in_det = d_nuis_in.detach()
        gn_for_stem = gn - d_nuis_in_det

        # Scale-invariant FTG normalization (strictly 0 when valid_ftg == 0; FP16-safe fallback s_ftg=50 E)
        ftg_masked = ftg * valid_ftg
        s_ftg_raw = _abs_coreml(ftg_masked).amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-1)
        s_ftg = has_ftg * s_ftg_raw + (1.0 - has_ftg) * 50.0
        ftg_n = (ftg_masked / s_ftg).clamp(-4.0, 4.0)

        stem_v5 = PotentialFieldTransformer3DV5._stem_features_v5(self, gn_for_stem, terr, valid_mask)
        h_in = torch.cat([
            stem_v5, detrend_mode * 2.0 - 1.0, d_nuis_in_det,
            ftg_n, valid_ftg, clr_ftg_s,
        ], dim=1)

        s_flat = s.reshape(b, 1)
        s_slab = s_flat / SLAB
        s_eff_flat = (_abs_coreml(gn_eff).amax(dim=(2, 3), keepdim=True).clamp_min(1e-4) * s).reshape(b, 1)
        s_eff_slab = s_eff_flat / SLAB
        s_vec = torch.cat([
            torch.log(s_slab + 1e-4) * 0.25,
            s_slab / (s_slab + 1.0),
            gz.amax(dim=(2, 3)).reshape(b, 1) / s_flat,
            gz.amin(dim=(2, 3)).reshape(b, 1) / s_flat,
            terr.mean(dim=(2, 3)).reshape(b, 1) * 4.0,
            terr.std(dim=(2, 3)).reshape(b, 1) * 8.0,
            log_aspect.mean(dim=(2, 3)).reshape(b, 1),
            torch.log1p((clearance * has_gz).mean(dim=(2, 3)).reshape(b, 1)),
            detrend_mode.mean(dim=(2, 3)).reshape(b, 1),
            hf_ratio.mean(dim=(2, 3)).reshape(b, 1),
            torch.log(s_eff_slab + 1e-4) * 0.25,
            s_eff_slab / (s_eff_slab + 1.0),
        ], dim=1)

        s_ftg_flat = s_ftg.reshape(b, 1)
        s_ftg_ref = s_ftg_flat / 50.0  # 50 E canonical airborne FTG reference
        gzz_m = ftg_masked[:, 0:1]
        s_ftg_vec = torch.cat([
            torch.log(s_ftg_ref + 1e-4) * 0.25,
            s_ftg_ref / (s_ftg_ref + 1.0),
            gzz_m.amax(dim=(2, 3)).reshape(b, 1) / s_ftg_flat,
            gzz_m.amin(dim=(2, 3)).reshape(b, 1) / s_ftg_flat,
            torch.log1p(clearance_ftg.mean(dim=(2, 3)).reshape(b, 1)),
            valid_ftg.mean(dim=(2, 3)).reshape(b, 1),
        ], dim=1)
        se = self.scale_mlp(s_vec) + has_ftg.reshape(b, 1) * self.ftg_scale_mlp(s_ftg_vec)

        f0 = self.enc0(h_in)
        df0, df2 = self.dct_branch(gn_for_stem, valid_mask, se)
        f0 = f0 + df0
        f1 = self.enc1(f0)
        f2 = self.enc2(f1) + df2

        t2 = f2.flatten(2).transpose(1, 2) + self.pos2d
        t2 = t2 + self.post2d_1(self.attn2d(t2, t2), se)
        t2 = t2 + self.post2d_2(self.mlp2d(t2), se)

        return {
            "f0": f0, "f1": f1, "t2": t2, "se": se,
            "s": s, "gn": gn, "gn_eff": gn_eff,
            "terr": terr, "valid_mask": valid_mask,
            "log_aspect": log_aspect, "clearance": clearance, "clr_s": clr_s,
            "detrend_mode": detrend_mode, "aspect": aspect, "clr_mean": clr_mean,
            "w_bp": w_bp, "hf_ratio": hf_ratio, "d_nuis_in": d_nuis_in,
            "ftg_obs": ftg_masked, "ftg_n": ftg_n, "s_ftg": s_ftg,
            "valid_ftg": valid_ftg, "clearance_ftg": clearance_ftg,
            "clr_ftg_s": clr_ftg_s, "clr_ftg_mean": clr_ftg_mean,
            "has_gz": has_gz, "has_ftg": has_ftg,
        }

    @staticmethod
    def repeat_encoded(enc: dict, k: int) -> dict:
        if k == 1:
            return enc
        return {key: (None if val is None else val.repeat_interleave(k, dim=0)) for key, val in enc.items()}

    def decode_3d(self, enc: dict, z_noise: torch.Tensor | None = None,
                  return_aux: bool = False, return_logvar: bool = True):
        f0, f1, t2, se = enc["f0"], enc["f1"], enc["t2"], enc["se"]
        s, gn, gn_eff = enc["s"], enc["gn"], enc["gn_eff"]
        terr, valid_mask, log_aspect = enc["terr"], enc["valid_mask"], enc["log_aspect"]
        clearance, clr_s, detrend_mode = enc["clearance"], enc["clr_s"], enc["detrend_mode"]
        aspect, clr_mean, w_bp = enc["aspect"], enc["clr_mean"], enc["w_bp"]
        hf_ratio, d_nuis_in = enc["hf_ratio"], enc["d_nuis_in"]
        ftg_obs, ftg_n, s_ftg = enc["ftg_obs"], enc["ftg_n"], enc["s_ftg"]
        valid_ftg, clearance_ftg, clr_ftg_s = enc["valid_ftg"], enc["clearance_ftg"], enc["clr_ftg_s"]
        clr_ftg_mean, has_gz, has_ftg = enc["clr_ftg_mean"], enc["has_gz"], enc["has_ftg"]
        b = se.shape[0]
        has_ftg_5d = has_ftg.unsqueeze(2)  # (B, 1, 1, 1, 1)

        cond = se if z_noise is None else (se + self.fgn_mlp(z_noise))

        eff_clear = has_gz * clearance + (1.0 - has_gz) * clearance_ftg
        eff_clr_mean = has_gz * clr_mean + (1.0 - has_gz) * clr_ftg_mean
        eff_clr_s = has_gz * clr_s + (1.0 - has_gz) * clr_ftg_s
        eff_valid = torch.maximum(valid_mask, valid_ftg)

        terr_coarse = F.avg_pool2d(terr, 4)
        clear_coarse_2d = F.avg_pool2d(eff_clear, 4)
        asp_coarse_2d = F.avg_pool2d(log_aspect, 4)
        valid_coarse_2d = F.avg_pool2d(eff_valid, 4)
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
                v = blk(v, cond, aspect, eff_clr_mean)
            else:
                v = blk(v, cond)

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
        z_obs_ftg_m = terr * total_depth_m - clearance_ftg * REF_CELL
        z_obs_ftg_mid_m = F.avg_pool2d(z_obs_ftg_m, 2)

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

        nz_mid, nx_mid, ny_mid = self.nz // 2, self.nx // 2, self.ny // 2
        mask_mid = ((self.z_top_mid - terr_mid.unsqueeze(2) + 2.5e-4) * 4096.0).clamp(0.0, 1.0)
        gn_mid = F.avg_pool2d(gn, 2)
        valid_mid = F.avg_pool2d(valid_mask, 2)
        detrend_mid = F.avg_pool2d(detrend_mode, 2)
        hf_mid = F.avg_pool2d(hf_ratio, 2)
        gn_mid_eff = ((1.0 - w_bp) * gn_mid + w_bp * self.bp_mid(gn_mid)) * valid_mid
        clear_m = F.avg_pool2d(eff_clear, 2).unsqueeze(2).expand(b, 1, nz_mid, nx_mid, ny_mid)

        d1_mid = (self.g_mid.sensitivity_norm(valid_mid, z_obs_mid_m, aspect) * mask_mid.squeeze(1)).clamp_min(0.15)
        d1_mid_safe = d1_mid + (1.0 - mask_mid.squeeze(1))

        ftg_mid_n3 = F.avg_pool2d(ftg_n[:, :3], 2)
        valid_ftg_mid = F.avg_pool2d(valid_ftg, 2)
        if self.use_ftg_physics:
            d1_ftg_mid = (self.ftg_mid.sensitivity_norm(valid_ftg_mid, z_obs_ftg_mid_m, aspect) * mask_mid.squeeze(1)).clamp_min(1.0)
            d1_ftg_mid_safe = d1_ftg_mid + (1.0 - mask_mid.squeeze(1))
            fg1, fg2 = self.res_ftg_mid_gate, self.res_ftg_mid_gate2
        else:
            d1_ftg_mid_safe = d1_mid_safe
            fg1 = fg2 = self.res_mid_gate

        u, coarse_pred_1, _, _, _ = self._stage1_coarse_step(
            u, gn_mid_eff, gn_mid, valid_mid, detrend_mid, hf_mid, w_bp, s,
            z_obs_mid_m, aspect, mask_mid, d_surf_mid, clear_m, d1_mid_safe,
            ftg_mid_n3, valid_ftg_mid, z_obs_ftg_mid_m, s_ftg, d1_ftg_mid_safe, has_ftg_5d,
            self.coarse_occ_head, self.coarse_rho_head, self.res_mid_gate, fg1,
        )
        u_mid = self.dec_mid2(u, cond)
        u_mid = self.stage1_cla(u_mid, cond, aspect, eff_clr_mean)
        u_mid, coarse_pred, d_nuis_mid, r_mid_last, r_gzz_mid_last = self._stage1_coarse_step(
            u_mid, gn_mid_eff, gn_mid, valid_mid, detrend_mid, hf_mid, w_bp, s,
            z_obs_mid_m, aspect, mask_mid, d_surf_mid, clear_m, d1_mid_safe,
            ftg_mid_n3, valid_ftg_mid, z_obs_ftg_mid_m, s_ftg, d1_ftg_mid_safe, has_ftg_5d,
            self.coarse_occ_head2, self.coarse_rho_head2, self.res_mid_gate2, fg2,
        )
        u_mid = self.dec_mid_pd2(u_mid, cond)
        if self.dec_depth > 2:
            for blk in self.extra_dec_mid:
                u_mid = blk(u_mid, cond)

        u2 = self.up_vox(u_mid)
        d_surf = (self.z_top - terr.unsqueeze(2)).clamp_min(0.0)
        hv = u2 + self.skip_vox(f0, d_surf, self.z_top) + self.scale_vox(cond).reshape(b, self.ch_vox, 1, 1, 1)
        hv = self.dec_vox1(hv, cond)
        mask = ((self.z_top - terr.unsqueeze(2) + 2.5e-4) * 4096.0).clamp(0.0, 1.0)

        d1_64 = (self.g_64.sensitivity_norm(valid_mask, z_obs_m, aspect) * mask.squeeze(1)).clamp_min(0.15)
        d1_64_safe = d1_64 + (1.0 - mask.squeeze(1))
        w_bp_z = 1.0 + F.softplus(self.bp_z_beta) * d_surf * (1.0 + 2.0 * d_surf)
        r_mid_up = F.interpolate(r_mid_last, scale_factor=2.0, mode="bilinear", align_corners=False)

        # Stage-2 1-step joint Primal-Dual (Gravity g_z + Pohanka g_zz)
        p_head_init = self.proto_head_init(p_ctx)
        rho_init, _, _, _, _, _ = self._decode_v13_density(
            hv, cond, p_head_init, d_surf, mask, self.rock_head_init, self.res_head_init,
        )
        g_step_hat = self.g_64(rho_init.squeeze(1), z_obs_m, aspect) / s
        g_step_hat_eff = ((1.0 - w_bp) * g_step_hat + w_bp * self.bp_64(g_step_hat)) * valid_mask
        r_raw = gn_eff - g_step_hat_eff
        d_nuis_64, w_d = self.dual_64(
            torch.cat([gn_eff, g_step_hat_eff.detach(), r_raw.detach(), valid_mask, detrend_mode, hf_ratio], dim=1),
            valid_mask,
        )
        r_64 = w_d * (r_raw - d_nuis_64)
        bp_raw = self.g_64.adjoint(r_64, z_obs_m, aspect) * mask.squeeze(1)
        bp_64_norm = (bp_raw / d1_64_safe).unsqueeze(1)
        bp_z = bp_64_norm * w_bp_z

        f_2d = self.res_vox_2d(torch.cat([gn, g_step_hat, r_64, r_mid_up, valid_mask, detrend_mode], dim=1)).unsqueeze(2)
        vox_cat = torch.cat([bp_z, rho_init], dim=1).reshape(b, 2, self.nz * self.nx, self.ny)
        f_3d = self.res_vox_3d(vox_cat).reshape(b, self.ch_vox, self.nz, self.nx, self.ny)
        hv = hv + torch.tanh(self.res_vox_gate) * (f_2d + f_3d) * mask

        r_gzz_64 = torch.zeros_like(r_64)
        bp_gzz_norm = torch.zeros_like(bp_64_norm)
        if self.use_ftg_physics:
            d1_ftg_64 = (self.ftg_64.sensitivity_norm(valid_ftg, z_obs_ftg_m, aspect) * mask.squeeze(1)).clamp_min(1.0)
            d1_ftg_64_safe = d1_ftg_64 + (1.0 - mask.squeeze(1))
            gzz_hat = (self.ftg_64(rho_init.squeeze(1), z_obs_ftg_m, aspect)[:, 0:1] / s_ftg) * valid_ftg
            r_gzz_64 = (ftg_n[:, 0:1] - gzz_hat) * valid_ftg
            r_gzz_mid_up = F.interpolate(r_gzz_mid_last, scale_factor=2.0, mode="bilinear", align_corners=False)
            bp_gzz_raw = self.ftg_64.adjoint(r_gzz_64, z_obs_ftg_m, aspect) * mask.squeeze(1)
            bp_gzz_norm = (bp_gzz_raw / d1_ftg_64_safe).unsqueeze(1)
            bp_gzz_z = bp_gzz_norm * w_bp_z
            ff_2d = self.res_ftg_vox_2d(
                torch.cat([ftg_n[:, 0:1], gzz_hat, r_gzz_64, r_gzz_mid_up, valid_ftg], dim=1)
            ).unsqueeze(2)
            ff_cat = torch.cat([bp_gzz_z, rho_init], dim=1).reshape(b, 2, self.nz * self.nx, self.ny)
            ff_3d = self.res_ftg_vox_3d(ff_cat).reshape(b, self.ch_vox, self.nz, self.nx, self.ny)
            hv = hv + has_ftg_5d * torch.tanh(self.res_ftg_vox_gate) * (ff_2d + ff_3d) * mask

        hv = self.dec_vox2(hv, cond)
        if self.dec_depth > 2:
            for blk in self.extra_dec_vox:
                hv = blk(hv, cond)
        hv = self.vox_drop(hv)

        p_head = self.proto_head(p_ctx)
        pred_raw, probs, logits, occ, probs_4d, hv_4d = self._decode_v13_density(
            hv, cond, p_head, d_surf, mask, self.rock_head, self.res_head,
        )

        if self.use_amp_proj:
            pred = self.amp_proj(
                pred_raw,
                self.g_64, self.bp_64, gn_eff, d_nuis_64.detach(), s, w_bp, valid_mask, z_obs_m,
                self.ftg_64 if self.use_ftg_physics else None,
                ftg_n[:, 0:1], s_ftg, valid_ftg, z_obs_ftg_m, aspect, mask,
            )
        else:
            pred = pred_raw

        if not return_logvar and not return_aux:
            return pred, None, None

        r_eff = has_gz * r_64 + (1.0 - has_gz) * r_gzz_64
        bp_eff = has_gz.unsqueeze(2) * bp_64_norm + (1.0 - has_gz.unsqueeze(2)) * bp_gzz_norm
        r_energy = (r_eff * r_eff) / (0.04 + r_eff * r_eff)
        cues_2d = torch.cat([eff_clr_s, 1.0 - eff_valid, r_energy, detrend_mode], dim=1)
        log_var = _compute_v6_logvar(
            hv_4d, pred, probs_4d, mask, d_surf, bp_eff, cues_2d,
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
            "is_v13": True,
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
            "ftg_obs": ftg_obs,
            "s_ftg": s_ftg,
            "valid_ftg": valid_ftg,
            "z_obs_ftg_m": z_obs_ftg_m,
        }
        return pred, log_var, aux_out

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


def create_v13_model(nx: int = 64, ny: int = 64, nz: int = 32, model_size: str = "heavy", **overrides):
    """Instantiate a v13 model from ``V13_SIZE_PRESETS`` with optional keyword overrides."""
    cfg = dict(V13_SIZE_PRESETS[model_size])
    cfg.update(overrides)
    cfg["variant"] = "v13"
    return PotentialFieldTransformer3DV13(nx, ny, nz, **cfg)


def create_v13_ground_model(nx: int = 64, ny: int = 64, nz: int = 32, model_size: str = "heavy", **overrides):
    """Instantiate a 6-channel ground-gz drop-in v13_ground model (pruned v13 backbone, no FTG)."""
    from v12.model import PotentialFieldTransformer3DV12
    cfg = dict(V13_GROUND_SIZE_PRESETS[model_size])
    cfg.update(overrides)
    cfg["variant"] = "v13_ground"
    return PotentialFieldTransformer3DV12(nx, ny, nz, **cfg)


def load_v12_to_v13_warmstart(
    target_model: torch.nn.Module,
    src_state_dict: dict[str, torch.Tensor],
) -> tuple[set[str], dict[str, int]]:
    """Warm-start a v13 model from any pruned or unpruned v12 checkpoint with exact g_z-only parity.

    Transfers:
      1. All matching tensors verbatim (preserving calibrated ``logit_log_scale``, ``amp_proj.gate_logit``,
         head biases, and trained ``fgn_*`` modules when warm-starting from Phase-2 FGN v12).
      2. ``enc0.0.weight`` (20 or 23 -> 27 ch): copies channels ``0:20`` verbatim and zero-inits
         channels ``20:27`` (the 7 FTG input channels), ensuring exact Epoch-0 ``g_z``-only parity
         (<1e-5) with immediate Step-1 gradients when FTG is present.
      3. Drops unused unpruned v12 Stage-2 PD2 keys cleanly if present in ``src_state_dict``.
    """
    dst_sd = target_model.state_dict()
    new_sd = {k: v.clone() for k, v in dst_sd.items()}
    exact_keys: set[str] = set()
    n_exact = n_widened = n_new = 0

    with torch.no_grad():
        for k, dst_t in dst_sd.items():
            if k in src_state_dict and src_state_dict[k].shape == dst_t.shape:
                new_sd[k] = src_state_dict[k].to(device=dst_t.device, dtype=dst_t.dtype).clone()
                exact_keys.add(k)
                n_exact += dst_t.numel()
                continue

            if k == "enc0.0.weight" and k in src_state_dict:
                src_t = src_state_dict[k]
                if src_t.ndim == 4 and src_t.shape[0] == dst_t.shape[0] and src_t.shape[2:] == dst_t.shape[2:]:
                    c_copy = min(20, int(src_t.shape[1]), int(dst_t.shape[1]))
                    out = torch.zeros_like(dst_t)
                    out[:, :c_copy] = src_t[:, :c_copy].to(device=dst_t.device, dtype=dst_t.dtype)
                    new_sd[k] = out
                    n_widened += dst_t.numel()
                    continue

            n_new += dst_t.numel()

    target_model.load_state_dict(new_sd, strict=True)
    stats = {
        "exact_params": n_exact,
        "widened_params": n_widened,
        "new_params": n_new,
        "total_params": n_exact + n_widened + n_new,
    }
    return exact_keys, stats
