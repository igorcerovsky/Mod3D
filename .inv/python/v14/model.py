"""V14 Geological-Prior-Conditioned Surface g_z 3D Potential-Field Transformer.

Builds on the Option-B pruned, Tier-A cached 6-channel ground-gz backbone (``v13_ground`` / ``v12``)
and adds a lightweight zero-initialized 7-float geological prior conditioning branch:
  * ``prior_mlp(prior_vec)`` added to ``se`` (modulates DCT, 2D attn/MLP, Stage-0/1/2 AdaLN, prototypes)
  * ``prior_cls_bias(prior_vec)`` added to ``dp_bias`` (direct lithology class prior on Stage-2 logits)

When ``prior_vec`` is omitted or all zeros (``auto`` mode), Epoch-0 outputs after warm-starting
from ``v13_ground`` or ``v12`` match the parent checkpoint with exact ``0.00e+00`` parity.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from model_swin3d import (
    PotentialFieldTransformer3DV5,
    REF_CELL,
    SLAB,
    V5_SIZE_PRESETS,
    _abs_coreml,
)
from v12.model import PotentialFieldTransformer3DV12
from v14.priors import PRIOR_DIM

_V14_CH_VOX = {"slim": 32, "base": 40, "heavy": 48}

V14_SIZE_PRESETS = {
    sz: {
        "variant": "v14",
        "model_size": sz,
        "embed_dim": cfg["embed_dim"],
        "num_heads": cfg["num_heads"],
        "depth": cfg["depth"],
        "ch_mid": cfg["ch_mid"],
        "ch_vox": _V14_CH_VOX[sz],
        "n_sub": cfg["n_sub"],
        "dec_depth": cfg["dec_depth"],
        "num_classes": cfg["num_classes"],
        "dropout": cfg["dropout"],
        "in_channels": 6,
        "prior_dim": PRIOR_DIM,
        "fgn_dim": 32,
        "use_eq_denoiser": True,
        "use_deriv_stem": False,
        "use_stage2_pd2": False,
        "use_amp_proj": True,
        "use_metric_z_bias": True,
        "use_stage1_xy_attn": False,
        "use_proto_v2p": False,
        "use_dual_64": False,
        "use_spatial_fgn": True,
        "eq_n_steps": 4,
        "eq_dz_m": 25.0,
    }
    for sz, cfg in V5_SIZE_PRESETS.items()
}


class PotentialFieldTransformer3DV14(PotentialFieldTransformer3DV12):
    """Surface g_z 3D gravity inversion transformer with factorized geological prior conditioning."""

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
        prior_dim: int = PRIOR_DIM,
        fgn_dim: int = 32,
        use_eq_denoiser: bool = True,
        use_deriv_stem: bool = False,
        use_stage2_pd2: bool = False,
        use_amp_proj: bool = True,
        use_metric_z_bias: bool = True,
        use_stage1_xy_attn: bool = False,
        use_proto_v2p: bool = False,
        use_dual_64: bool = False,
        use_spatial_fgn: bool = True,
        eq_n_steps: int = 4,
        eq_dz_m: float = 25.0,
        variant: str = "v14",
        model_size: str = "heavy",
    ):
        super().__init__(
            nx=nx, ny=ny, nz=nz, embed_dim=embed_dim, num_heads=num_heads, depth=depth,
            ch_mid=ch_mid, ch_vox=ch_vox, n_sub=n_sub, dec_depth=dec_depth,
            num_classes=num_classes, dropout=dropout, in_channels=in_channels,
            fgn_dim=fgn_dim, use_eq_denoiser=use_eq_denoiser,
            use_deriv_stem=use_deriv_stem, use_stage2_pd2=use_stage2_pd2,
            use_amp_proj=use_amp_proj, use_metric_z_bias=use_metric_z_bias,
            use_stage1_xy_attn=use_stage1_xy_attn, use_proto_v2p=use_proto_v2p,
            use_dual_64=use_dual_64, use_spatial_fgn=use_spatial_fgn,
            eq_n_steps=eq_n_steps, eq_dz_m=eq_dz_m, variant=variant, model_size=model_size,
        )
        self.prior_dim = int(prior_dim)
        self.prior_mlp = nn.Sequential(
            nn.Linear(self.prior_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, embed_dim),
        )
        self.prior_cls_bias = nn.Linear(self.prior_dim, num_classes)
        with torch.no_grad():
            self.prior_mlp[-1].weight.zero_()
            self.prior_mlp[-1].bias.zero_()
            self.prior_cls_bias.weight.zero_()
            self.prior_cls_bias.bias.zero_()

    def _resolve_prior(self, x: torch.Tensor, prior: torch.Tensor | None) -> torch.Tensor:
        b = x.shape[0]
        if prior is None:
            return x.new_zeros((b, self.prior_dim))
        p = prior.to(device=x.device, dtype=x.dtype)
        if p.ndim == 1:
            p = p.unsqueeze(0)
        if p.shape[0] == 1 and b > 1:
            p = p.expand(b, -1)
        return p

    def encode_2d(self, x: torch.Tensor, prior: torch.Tensor | None = None) -> dict:
        b = x.shape[0]
        gz, terr, valid_mask, log_aspect, clearance, detrend_mode = self._unpack_input(x)
        clr_s = clearance / (clearance + 1.0)
        aspect = torch.exp(log_aspect.mean(dim=(2, 3), keepdim=True)).clamp(0.55, 1.40)
        clr_mean = clearance.mean(dim=(2, 3), keepdim=True)
        w_bp = (detrend_mode.mean(dim=(2, 3), keepdim=True) * 5.0).clamp(0.0, 1.0)

        s = _abs_coreml(gz).amax(dim=(2, 3), keepdim=True).clamp_min(1e-4)
        gn = gz / s
        gn_unmasked_eff = (1.0 - w_bp) * gn + w_bp * self.bp_64(gn)
        gn_eff = gn_unmasked_eff * valid_mask

        r3_raw = gn - self._avg(gn, 3)
        r25_raw = gn - self._avg(gn, 25)
        hf_ratio = (
            torch.sqrt(r3_raw * r3_raw + 1e-6) / (torch.sqrt(r25_raw * r25_raw + 1e-6) + 0.25)
        ).clamp(0.0, 4.0) * 0.25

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
        prior_vec = self._resolve_prior(x, prior)
        se = self.scale_mlp(s_vec) + self.prior_mlp(prior_vec)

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
        prior_dp = self.prior_cls_bias(prior_vec).reshape(b, self.num_classes, 1, 1, 1)
        enc["dp_bias"] = enc["dp_bias"] + prior_dp
        return enc

    def forward_ensemble(
        self,
        x: torch.Tensor,
        k: int = 4,
        return_aux: bool = False,
        z_noise: torch.Tensor | None = None,
        prior: torch.Tensor | None = None,
    ):
        b = x.shape[0]
        k = max(1, int(k))
        enc = self.encode_2d(x, prior=prior)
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

    def forward_uncertainty(
        self,
        x: torch.Tensor,
        z_noise: torch.Tensor | None = None,
        prior: torch.Tensor | None = None,
    ):
        enc = self.encode_2d(x, prior=prior)
        pred, log_var, _ = self.decode_3d(enc, z_noise=z_noise, return_aux=False, return_logvar=True)
        return pred, log_var

    def forward(
        self,
        x: torch.Tensor,
        return_aux: bool = False,
        z_noise: torch.Tensor | None = None,
        prior: torch.Tensor | None = None,
    ):
        enc = self.encode_2d(x, prior=prior)
        pred, _, aux = self.decode_3d(enc, z_noise=z_noise, return_aux=return_aux, return_logvar=return_aux)
        if not return_aux:
            return pred
        return pred, aux


def create_v14_model(nx: int = 64, ny: int = 64, nz: int = 32, model_size: str = "heavy", **overrides):
    """Instantiate a v14 geological-prior-conditioned surface g_z model from ``V14_SIZE_PRESETS``."""
    cfg = dict(V14_SIZE_PRESETS[model_size])
    cfg.update(overrides)
    cfg["variant"] = "v14"
    return PotentialFieldTransformer3DV14(nx, ny, nz, **cfg)


def load_v13_to_v14_warmstart(
    target_model: torch.nn.Module,
    src_state_dict: dict[str, torch.Tensor],
) -> tuple[set[str], dict[str, int]]:
    """Warm-start a v14 model from ``v13_ground``, ``v12``, or ``v13`` with exact blind ``0.00e+00`` parity.

    Transfers:
      1. All matching backbone tensors verbatim (preserving calibrated ``logit_log_scale``,
         ``amp_proj.gate_logit``, head biases, and trained ``fgn_*`` heads).
      2. ``enc0.0.weight`` (23 or 27 -> 20 ch) sliced cleanly to the 20 gravity/terrain/denoiser channels.
      3. Keeps ``prior_mlp`` (zero-init output) and ``prior_cls_bias`` (zero-init) fresh so ``prior=0``
         predictions match the parent model bit-for-bit at Epoch 0 while receiving immediate Step-1 gradients.
    """
    dst_sd = target_model.state_dict()
    new_sd = {k: v.clone() for k, v in dst_sd.items()}
    exact_keys: set[str] = set()
    n_exact = n_sliced = n_new = 0

    with torch.no_grad():
        for k, dst_t in dst_sd.items():
            if k in src_state_dict and src_state_dict[k].shape == dst_t.shape:
                new_sd[k] = src_state_dict[k].to(device=dst_t.device, dtype=dst_t.dtype).clone()
                exact_keys.add(k)
                n_exact += dst_t.numel()
                continue

            if k == "enc0.0.weight" and k in src_state_dict:
                src_t = src_state_dict[k]
                if (
                    src_t.ndim == 4
                    and src_t.shape[0] == dst_t.shape[0]
                    and src_t.shape[1] >= dst_t.shape[1]
                    and src_t.shape[2:] == dst_t.shape[2:]
                ):
                    new_sd[k] = src_t[:, :dst_t.shape[1]].to(device=dst_t.device, dtype=dst_t.dtype).clone()
                    exact_keys.add(k)
                    n_sliced += dst_t.numel()
                    continue

            n_new += dst_t.numel()

    n_dropped = sum(
        v.numel() for k, v in src_state_dict.items()
        if k not in dst_sd or src_state_dict[k].shape != dst_sd[k].shape
    )
    target_model.load_state_dict(new_sd, strict=True)
    stats = {
        "exact_params": n_exact,
        "sliced_params": n_sliced,
        "new_params": n_new,
        "dropped_params": n_dropped,
        "total_params": n_exact + n_sliced + n_new,
    }
    return exact_keys, stats
