"""Phase-1 (`p1`) Closed-Loop Polyhedral Neural Amoeba Network.

Architecture overview:
  * **Step t = 0 (Two-Stage Salience-NMS Compact Seed Placement)**:
      A scale-invariant 2D gravity+terrain encoder (ResNet-FPN) extracts multi-scale
      features, a full-resolution FPN map, and a 2D anomaly salience map. Non-maximum
      suppression selects ``K`` spatially separated candidate anomaly anchors (eliminating
      DETR query collapse by construction). Each anchor query gathers its local token
      features, coordinates with sibling slots via Transformer self/cross-attention, and
      drops a compact circular/ellipsoidal initial amoeba seed (``slice_drift_xy = 0``,
      higher harmonics ``h >= 1 = 0``, compact bounded radius).
  * **Steps t = 1..T (Closed-Loop Grow/Shrink Amoeba Evolution)**:
      At every iteration, exact analytical Pohanka ``gz`` is computed on the current
      watertight stacked-section polyhedra, producing the live 2D residual
      ``r^(t-1) = g_obs - g_pred^(t-1)``. The shared ``AmoebaEvolutionBlock`` probes
      the residual map at each body's slice centers and three concentric perimeter rings
      (inner ``0.55 r``, boundary ``1.00 r``, outer ``1.45 r``), converts those probes
      into sign-invariant radial grow/shrink forces aligned with the Fourier contour
      basis, runs 1D depth-slice convolutions + residual cross-attention + cross-body
      self-attention, and applies bounded grow/shrink/shift/tilt/density/existence updates.
  * **Optional Post-Inference Polish**:
      ``polish_amoeba_state`` performs a few direct analytical Pohanka Adam steps on the
      predicted amoeba parameters to refine the final field fit to sub-percent precision.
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
    amoeba_batch_smoothness,
    amoeba_pairwise_overlap_loss,
    build_stacked_prism_faces,
    decode_amoeba_batch,
    sample_map_at_xy,
)

PRIOR_DIM = 7
PRIOR_RHO_SCALE = 2.67


def _spatial_grad_2d(x_b1hw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Central-difference 2D spatial gradients scaled by grid size so values are O(1)."""
    _, _, h, w = x_b1hw.shape
    dx_pad = F.pad(x_b1hw, (0, 0, 1, 1), mode="replicate")
    dy_pad = F.pad(x_b1hw, (1, 1, 0, 0), mode="replicate")
    dx = 0.5 * (dx_pad[:, :, 2:, :] - dx_pad[:, :, :-2, :]) * max(1.0, float(h) * 0.25)
    dy = 0.5 * (dy_pad[:, :, :, 2:] - dy_pad[:, :, :, :-2]) * max(1.0, float(w) * 0.25)
    gmag = torch.sqrt(dx * dx + dy * dy + 1e-6)
    return dx, dy, gmag


def _safe_logit(p: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    pc = p.clamp(eps, 1.0 - eps)
    return torch.log(pc / (1.0 - pc))


def _gn_groups(ch: int) -> int:
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1


class _ResBlock2D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        if stride != 1 or in_ch != out_ch:
            self.skip = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.GroupNorm(_gn_groups(out_ch), out_ch),
            )
        else:
            self.skip = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(h + self.skip(x))


class _ResBlock1D(nn.Module):
    """Depth-slice 1D residual conv block operating on ``(N, C, S)``."""

    def __init__(self, ch: int):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.gn1 = nn.GroupNorm(_gn_groups(ch), ch)
        self.conv2 = nn.Conv1d(ch, ch, kernel_size=3, padding=1, bias=False)
        self.gn2 = nn.GroupNorm(_gn_groups(ch), ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return F.silu(x + h)


class FieldEncoder2D(nn.Module):
    """Scale-invariant 2D gravity + terrain encoder returning tokens, salience map, and full-res FPN."""

    def __init__(self, d_model: int = 128, fpn_ch: int = 48):
        super().__init__()
        self.d_model = int(d_model)
        self.fpn_ch = int(fpn_ch)
        # Input channels: [gn, gn_dx, gn_dy, grad_mag, tn, coord_x, coord_y] = 7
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
        # Token projection at stage1 resolution (H/2 x W/2) fused with upsampled stage2 context
        self.tok_fuse = nn.Sequential(
            nn.Conv2d(96 + d_model, d_model, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(d_model), d_model),
            nn.SiLU(),
        )
        # Learned 2D anomaly salience head (augmented by |gn| + grad_mag physics cue)
        self.salience_head = nn.Sequential(
            nn.Conv2d(d_model, d_model // 2, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(d_model // 2, 1, kernel_size=1),
        )
        nn.init.normal_(self.salience_head[-1].weight, std=0.02)
        nn.init.zeros_(self.salience_head[-1].bias)

        self.tok_pos_mlp = nn.Sequential(
            nn.Linear(2, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # Full-resolution FPN feature map for sharp per-vertex probing
        self.fpn_p0 = nn.Conv2d(fpn_ch, fpn_ch, kernel_size=1)
        self.fpn_p1 = nn.Conv2d(96, fpn_ch, kernel_size=1)
        self.fpn_p2 = nn.Conv2d(d_model, fpn_ch, kernel_size=1)
        self.fpn_out = nn.Sequential(
            nn.Conv2d(fpn_ch, fpn_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(fpn_ch), fpn_ch),
            nn.SiLU(),
        )

    def forward(
        self,
        gn: torch.Tensor,
        tn: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode normalized gravity ``gn (B,1,H,W)`` and terrain ``tn (B,1,H,W)``.

        Returns:
            ``(enc_map (B, fpn_ch, H, W), tokens (B, N_tok, d_model), tok_coords_01 (B, N_tok, 2),
               salience_tok (B, N_tok), grad_mag (B, 1, H, W))``
        """
        b, _, h, w = gn.shape
        dev, dt = gn.device, gn.dtype
        dx, dy, gmag = _spatial_grad_2d(gn)

        xs = torch.linspace(-1.0, 1.0, h, device=dev, dtype=dt)
        ys = torch.linspace(-1.0, 1.0, w, device=dev, dtype=dt)
        xx, yy = torch.meshgrid(xs, ys, indexing="ij")
        cx_map = xx.view(1, 1, h, w).expand(b, -1, -1, -1)
        cy_map = yy.view(1, 1, h, w).expand(b, -1, -1, -1)

        inp = torch.cat([gn, dx, dy, gmag, tn, cx_map, cy_map], dim=1)  # (B, 7, H, W)
        f0 = self.stem(inp)        # (B, fpn_ch, H, W)
        f1 = self.stage1(f0)       # (B, 96, H1, W1)
        f2 = self.stage2(f1)       # (B, d_model, H2, W2)

        h1, w1 = f1.shape[-2:]
        f2_up1 = F.interpolate(f2, size=(h1, w1), mode="bilinear", align_corners=False)
        tok_grid = self.tok_fuse(torch.cat([f1, f2_up1], dim=1))  # (B, d_model, H1, W1)

        # Physics-guided salience logits: centered so background < 0 and anomaly peaks > 0
        gn_abs_1 = F.interpolate(gn.abs(), size=(h1, w1), mode="bilinear", align_corners=False)
        gmag_1 = F.interpolate(gmag, size=(h1, w1), mode="bilinear", align_corners=False)
        sal_grid = 3.0 * gn_abs_1 + 0.5 * gmag_1 - 1.2 + self.salience_head(tok_grid)  # (B, 1, H1, W1)
        salience_tok = sal_grid.flatten(1)  # (B, N_tok)

        # Exact (H=x, W=y) normalized token center coordinates in (0, 1)
        tx = torch.linspace(0.5 / h1, 1.0 - 0.5 / h1, h1, device=dev, dtype=dt)
        ty = torch.linspace(0.5 / w1, 1.0 - 0.5 / w1, w1, device=dev, dtype=dt)
        txx, tyy = torch.meshgrid(tx, ty, indexing="ij")
        coords_01 = torch.stack([txx, tyy], dim=-1).reshape(1, h1 * w1, 2).expand(b, -1, -1)
        pos_emb = self.tok_pos_mlp(2.0 * coords_01 - 1.0)  # (B, N_tok, d_model)
        tokens = tok_grid.flatten(2).transpose(1, 2) + pos_emb  # (B, N_tok, d_model)

        # Full-resolution FPN map
        fpn = (
            self.fpn_p0(f0)
            + F.interpolate(self.fpn_p1(f1), size=(h, w), mode="bilinear", align_corners=False)
            + F.interpolate(self.fpn_p2(f2), size=(h, w), mode="bilinear", align_corners=False)
        )
        enc_map = self.fpn_out(fpn)
        return enc_map, tokens, coords_01, salience_tok, gmag


class _SeedDecoderLayer(nn.Module):
    """Pre-LN Transformer decoder layer: cross-attention to field tokens + self-attention over K queries."""

    def __init__(self, d_model: int, n_heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.ln_c_q = nn.LayerNorm(d_model)
        self.ln_c_kv = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln_s = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ln_ff = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.SiLU(),
            nn.Linear(2 * d_model, d_model),
        )

    def forward(self, q: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        qh = self.ln_c_q(q)
        kv = self.ln_c_kv(tokens)
        q = q + self.cross_attn(qh, kv, kv, need_weights=False)[0]
        qs = self.ln_s(q)
        q = q + self.self_attn(qs, qs, qs, need_weights=False)[0]
        q = q + self.ffn(self.ln_ff(q))
        return q


class SeedInitHead(nn.Module):
    """Step ``t = 0`` Two-Stage Salience-NMS compact amoeba seed dropper.

    Selects ``K`` spatially separated anomaly anchors via non-maximum suppression on the
    encoder salience map (eliminating DETR query collapse from iteration 0), refines each
    anchor locally via attention, and drops compact circular/ellipsoidal initial seeds
    (zero dip drift, zero higher harmonics, compact bounded radii) so the closed-loop
    evolver at steps ``t = 1..T`` actively grows or shrinks them to fit the gravity field.
    """

    def __init__(
        self,
        cfg: AmoebaConfig,
        max_slots: int = 4,
        d_model: int = 128,
        n_heads: int = 4,
        nms_radius_m: float = 420.0,
    ):
        super().__init__()
        self.cfg = cfg
        self.max_slots = int(max_slots)
        self.d_model = int(d_model)
        self.nms_radius_m = float(nms_radius_m)

        # Orthogonal unit-scale slot rank embeddings (prevent slot symmetry collapse)
        slot_init = torch.empty(max_slots, d_model)
        nn.init.orthogonal_(slot_init)
        self.slot_embed = nn.Parameter(slot_init * 0.5)

        self.anchor_pos_mlp = nn.Sequential(
            nn.Linear(3, d_model),  # [ax_norm, ay_norm, salience]
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.layers = nn.ModuleList([
            _SeedDecoderLayer(d_model, n_heads=n_heads),
            _SeedDecoderLayer(d_model, n_heads=n_heads),
        ])
        self.ln_out = nn.LayerNorm(d_model)

        # Local offset refinement around each NMS anchor peak
        self.xy_refine = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.SiLU(),
            nn.Linear(d_model // 2, 2),
        )
        nn.init.normal_(self.xy_refine[-1].weight, std=0.02)
        nn.init.zeros_(self.xy_refine[-1].bias)

        # Local field-probed heads for density, depth, compact seed size, and existence
        # Probed local features: [gn_at_seed, obs_scaled, gmag_at_seed, tn_at_seed, anchor_salience] = 5
        in_d = d_model + 5
        self.head_z_top = nn.Sequential(nn.Linear(in_d, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_dz = nn.Sequential(nn.Linear(in_d, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_r0 = nn.Sequential(nn.Linear(in_d, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_rho = nn.Sequential(nn.Linear(in_d, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_exist = nn.Sequential(nn.Linear(in_d, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))

        # Subtle ellipsoidal taper across slices for compact initial seed
        s_u = torch.linspace(-1.0, 1.0, cfg.n_slices, dtype=torch.float32)
        self.register_buffer("seed_taper", -0.25 * (s_u * s_u))

        # Neutral zero-density offset in asymmetric tanh([rho_min, rho_max]) space
        rho_mid = 0.5 * (cfg.rho_min + cfg.rho_max)
        rho_half = 0.5 * (cfg.rho_max - cfg.rho_min)
        self.rho_zero_raw = float(math.atanh(max(-0.95, min(0.95, -rho_mid / rho_half))))

    def _select_nms_anchors(
        self,
        salience_tok: torch.Tensor,
        tok_coords_01: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Select ``K`` well-separated peak token indices per scene via greedy spatial NMS in metres."""
        b, _ = salience_tok.shape
        k = self.max_slots
        supp_r2_m = self.nms_radius_m * self.nms_radius_m
        lx = float(self.cfg.domain_x_m)
        ly = float(self.cfg.domain_y_m)

        work = salience_tok.detach().clone()
        # Slightly down-weight extreme border cells so anchors stay well inside domain
        border_mask = (
            (tok_coords_01[..., 0] < 0.08) | (tok_coords_01[..., 0] > 0.92)
            | (tok_coords_01[..., 1] < 0.08) | (tok_coords_01[..., 1] > 0.92)
        )
        work = work - 0.15 * border_mask.to(work.dtype)

        sel_idx_list: list[torch.Tensor] = []
        for _ in range(k):
            idx = work.argmax(dim=-1)  # (B,)
            sel_idx_list.append(idx)
            chosen_xy = tok_coords_01.gather(1, idx.view(b, 1, 1).expand(b, 1, 2))  # (B, 1, 2)
            dx_m = (tok_coords_01[..., 0] - chosen_xy[..., 0]) * lx
            dy_m = (tok_coords_01[..., 1] - chosen_xy[..., 1]) * ly
            d2_m = dx_m * dx_m + dy_m * dy_m  # (B, N_tok)
            work = work.masked_fill(d2_m < supp_r2_m, -1e4)

        sel_idx = torch.stack(sel_idx_list, dim=1)  # (B, K)
        # Gather differentiable salience & coordinates at chosen anchors
        sel_sal = salience_tok.gather(1, sel_idx)  # (B, K)
        sel_xy = tok_coords_01.gather(1, sel_idx.unsqueeze(-1).expand(b, k, 2))  # (B, K, 2)
        return sel_idx, sel_xy, sel_sal

    def forward(
        self,
        tokens: torch.Tensor,
        tok_coords_01: torch.Tensor,
        salience_tok: torch.Tensor,
        cond: torch.Tensor,
        obs_gz: torch.Tensor,
        gn: torch.Tensor,
        gmag: torch.Tensor,
        tn: torch.Tensor,
    ) -> tuple[AmoebaState, torch.Tensor]:
        b = tokens.shape[0]
        k = self.max_slots
        s_n = self.cfg.n_slices
        n_c = self.cfg.n_radial_coeffs

        # 1. Pick K spatially separated peak anchors via NMS
        sel_idx, anchor_xy_01, anchor_sal = self._select_nms_anchors(salience_tok, tok_coords_01)
        anchor_tok = tokens.gather(1, sel_idx.unsqueeze(-1).expand(b, k, self.d_model))  # (B, K, D)
        anchor_meta = torch.cat([2.0 * anchor_xy_01 - 1.0, anchor_sal.unsqueeze(-1)], dim=-1)  # (B, K, 3)

        q = anchor_tok + self.anchor_pos_mlp(anchor_meta) + self.slot_embed.unsqueeze(0) + cond.unsqueeze(1)
        for layer in self.layers:
            q = layer(q, tokens)
        q = self.ln_out(q)  # (B, K, d_model)

        # 2. Refined initial (cx, cy) anchored at the NMS peak (allows +/- ~350 m sub-cell shift)
        u_xy = ((anchor_xy_01 - 0.04) / 0.92).clamp(0.03, 0.97)
        center_xy_raw = (_safe_logit(u_xy) + 0.55 * torch.tanh(self.xy_refine(q))).clamp(-5.0, 5.0)

        # 3. Probe local field directly at the seed horizontal location
        c_sig = torch.sigmoid(center_xy_raw)
        seed_xy_m = torch.stack([
            (0.04 + 0.92 * c_sig[..., 0]) * self.cfg.domain_x_m,
            (0.04 + 0.92 * c_sig[..., 1]) * self.cfg.domain_y_m,
        ], dim=-1)  # (B, K, 2)
        probe_stack = torch.cat([gn, torch.tanh(obs_gz / 5.0), gmag, tn], dim=1)  # (B, 4, H, W)
        local_f = sample_map_at_xy(probe_stack, seed_xy_m.detach(), self.cfg.domain_x_m, self.cfg.domain_y_m)  # (B, K, 4)

        q_loc = torch.cat([q, local_f, anchor_sal.unsqueeze(-1)], dim=-1)  # (B, K, d_model + 5)

        # 4. Compact seed depth & uniform slice thickness
        # z_top fraction sigmoid(-2.8..0.2) ~ 0.06..0.55 of the available span -> ~85..820 m below terrain
        z_top_raw = (-1.3 + 1.5 * torch.tanh(self.head_z_top(q_loc).squeeze(-1)))
        # dz fraction sigmoid(-2.9..-0.9) ~ 0.05..0.29 of [20, 320] m -> ~36..106 m per slice
        dz_scalar = (-1.9 + 1.0 * torch.tanh(self.head_dz(q_loc).squeeze(-1)))
        dz_raw = dz_scalar.unsqueeze(-1).expand(b, k, s_n - 1).clone()

        # Compact isotropic seed radius: sigmoid(-2.75..-1.40 incl. taper) of [20, 950] m -> ~75..205 m,
        # strictly zero higher harmonics & zero drift
        a0_base = (-1.95 + 0.55 * torch.tanh(self.head_r0(q_loc).squeeze(-1)))  # (B, K)
        radial_coeffs = q.new_zeros((b, k, s_n, n_c))
        radial_coeffs[:, :, :, 0] = a0_base.unsqueeze(-1) + self.seed_taper.view(1, 1, s_n)
        slice_drift_xy = q.new_zeros((b, k, s_n, 2))

        # Physics sign-centered density & salience-assisted existence initialization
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


class CrossBodySliceAttention(nn.Module):
    """Cross-body slice-level self-attention with relative 3D geometric bias.

    Lets every depth slice ``(b, k, s)`` attend directly to every other slice across
    all ``K`` bodies (``L = K * S`` tokens), biased by their relative 3D geometry:
    ``[dx/Lx, dy/Ly, dz/Lz, dist/Lx, log(r_i/r_j), (rho_i - rho_j)/rho_scale, same_body]``.
    """

    def __init__(self, d_model: int = 128, n_heads: int = 4):
        super().__init__()
        self.d_model = int(d_model)
        self.n_heads = int(n_heads)
        self.head_dim = self.d_model // self.n_heads
        if self.head_dim * self.n_heads != self.d_model:
            raise ValueError(f"d_model={d_model} must be divisible by n_heads={n_heads}")

        self.ln = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.d_model)
        # Small init so cross-body slice attention turns on smoothly from proven p1 behavior
        nn.init.normal_(self.out_proj.weight, std=0.02)
        nn.init.zeros_(self.out_proj.bias)

        self.rel_bias_mlp = nn.Sequential(
            nn.Linear(7, 32),
            nn.SiLU(),
            nn.Linear(32, self.n_heads),
        )
        nn.init.normal_(self.rel_bias_mlp[-1].weight, std=0.02)
        nn.init.zeros_(self.rel_bias_mlp[-1].bias)

    def forward(
        self,
        h_s: torch.Tensor,
        xy_p: torch.Tensor,
        z_p: torch.Tensor,
        r_p: torch.Tensor,
        rho_p: torch.Tensor,
        cfg: AmoebaConfig,
    ) -> torch.Tensor:
        b, k, s_n, d = h_s.shape
        l_tok = k * s_n
        x = self.ln(h_s.reshape(b, l_tok, d))
        qkv = self.qkv(x).view(b, l_tok, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, kk, v = qkv[0], qkv[1], qkv[2]  # (B, H, L, hd)

        # Build pairwise 3D relative geometry descriptors (B, L, L, 7)
        xy_f = xy_p.reshape(b, l_tok, 2)
        z_f = z_p.reshape(b, l_tok)
        log_r = torch.log(r_p.mean(dim=-1).clamp_min(1.0)).reshape(b, l_tok)
        rho_f = rho_p.unsqueeze(-1).expand(b, k, s_n).reshape(b, l_tok)

        dx = (xy_f[:, :, 0:1] - xy_f[:, :, 0].unsqueeze(1)) / max(1.0, cfg.domain_x_m)
        dy = (xy_f[:, :, 1:2] - xy_f[:, :, 1].unsqueeze(1)) / max(1.0, cfg.domain_y_m)
        dz = (z_f.unsqueeze(2) - z_f.unsqueeze(1)) / max(1.0, cfg.z_floor_m)
        dist = torch.sqrt(dx * dx + dy * dy + dz * dz + 1e-6)
        d_logr = log_r.unsqueeze(2) - log_r.unsqueeze(1)
        d_rho = (rho_f.unsqueeze(2) - rho_f.unsqueeze(1)) / PRIOR_RHO_SCALE

        body_id = torch.arange(k, device=h_s.device).unsqueeze(1).expand(k, s_n).reshape(l_tok)
        same_body = (body_id.unsqueeze(1) == body_id.unsqueeze(0)).to(h_s.dtype).unsqueeze(0).expand(b, -1, -1)

        rel = torch.stack([dx, dy, dz, dist, d_logr, d_rho, same_body], dim=-1)  # (B, L, L, 7)
        attn_bias = self.rel_bias_mlp(rel).permute(0, 3, 1, 2)  # (B, H, L, L)

        attn_out = F.scaled_dot_product_attention(q, kk, v, attn_mask=attn_bias)  # (B, H, L, hd)
        attn_out = attn_out.transpose(1, 2).reshape(b, l_tok, d)
        return h_s + self.out_proj(attn_out).reshape(b, k, s_n, d)


class AmoebaEvolutionBlock(nn.Module):
    """Shared closed-loop grow/shrink update block driven by the live analytical Pohanka residual."""

    def __init__(
        self,
        cfg: AmoebaConfig,
        d_model: int = 128,
        enc_ch: int = 48,
        res_ch: int = 48,
        n_heads: int = 4,
        max_steps: int = 12,
        slice_cross_attn: bool = False,
    ):
        super().__init__()
        self.cfg = cfg
        self.d_model = int(d_model)
        self.res_ch = int(res_ch)
        self.max_steps = int(max_steps)

        # Live 2D residual CNN: [res_norm, gn, res_dx, res_dy, tn] = 5 channels
        self.res_cnn = nn.Sequential(
            nn.Conv2d(5, res_ch, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(res_ch), res_ch),
            nn.SiLU(),
            _ResBlock2D(res_ch, res_ch, stride=1),
            _ResBlock2D(res_ch, res_ch, stride=1),
        )
        # Coarse residual tokens (H/2 x W/2) so any slot can spot unmodeled residual peaks anywhere
        self.res_tok_proj = nn.Sequential(
            nn.Conv2d(res_ch, d_model, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(_gn_groups(d_model), d_model),
            nn.SiLU(),
        )
        self.res_pos_mlp = nn.Sequential(nn.Linear(2, d_model), nn.SiLU(), nn.Linear(d_model, d_model))

        # Slice feature dimension:
        #   center_res_feat (res_ch) + center_enc_feat (enc_ch) + bd_res_mean (res_ch)
        #   + fourier radial cues (4 * n_radial_coeffs) + shift dipole (4) + geom_desc (12)
        n_c = cfg.n_radial_coeffs
        slice_in_dim = res_ch + enc_ch + res_ch + 4 * n_c + 4 + 12
        self.slice_in_proj = nn.Sequential(
            nn.Linear(slice_in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.slice_pos = nn.Parameter(torch.randn(1, 1, cfg.n_slices, d_model) * 0.02)
        self.step_emb = nn.Embedding(max_steps, d_model)

        self.slice_conv1 = _ResBlock1D(d_model)
        self.slice_conv2 = _ResBlock1D(d_model)
        self.slice_cross_attn = (
            CrossBodySliceAttention(d_model=d_model, n_heads=n_heads)
            if slice_cross_attn else None
        )

        # Global residual cross-attention + cross-body self-attention across K amoebas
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

        # Bounded residual update heads
        self.head_cxy = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 2))
        self.head_ztop = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_rho = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_exist = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_drift = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 2))
        self.head_dz = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, 1))
        self.head_rad = nn.Sequential(nn.Linear(d_model, d_model // 2), nn.SiLU(), nn.Linear(d_model // 2, n_c))

        # Direct physics shortcut: sign-aligned perimeter residual force -> Fourier radial update
        # Positive weights on (f_in, f_bd, f_out) guarantee: missing mass -> GROW, excess mass -> SHRINK.
        # f_grad (slot 3) starts at 0 so the neural net learns its depth-vs-radius role cleanly.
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
        step_idx: int,
        state: AmoebaState,
        decoded: dict[str, torch.Tensor],
        gz_pred_flat: torch.Tensor,
        q: torch.Tensor,
        obs_gz: torch.Tensor,
        gn: torch.Tensor,
        tn: torch.Tensor,
        scale_s: torch.Tensor,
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

        # 1. Live normalized Pohanka gravity residual map
        gz_map = gz_pred_flat.reshape(b, 1, h, w)
        if detach_feedback:
            gz_map = gz_map.detach()
        res_norm = ((obs_gz - gz_map) / scale_s).clamp(-4.0, 4.0)
        res_dx, res_dy, _ = _spatial_grad_2d(res_norm)
        res_rms_b = res_norm.pow(2).mean(dim=(1, 2, 3)).sqrt()  # (B,)

        res_in = torch.cat([res_norm, gn, res_dx, res_dy, tn], dim=1)
        res_feat = self.res_cnn(res_in)  # (B, res_ch, H, W)

        # Coarse residual tokens for global residual awareness
        rt_grid = self.res_tok_proj(res_feat)  # (B, D, H1, W1)
        rh1, rw1 = rt_grid.shape[-2:]
        rtx = torch.linspace(-1.0 + 1.0 / rh1, 1.0 - 1.0 / rh1, rh1, device=obs_gz.device, dtype=obs_gz.dtype)
        rty = torch.linspace(-1.0 + 1.0 / rw1, 1.0 - 1.0 / rw1, rw1, device=obs_gz.device, dtype=obs_gz.dtype)
        rxx, ryy = torch.meshgrid(rtx, rty, indexing="ij")
        rpos = self.res_pos_mlp(torch.stack([rxx, ryy], dim=-1).reshape(1, rh1 * rw1, 2))
        res_tokens = rt_grid.flatten(2).transpose(1, 2) + rpos  # (B, N_tok, D)

        # 2. Multi-ring perimeter & slice-center probing in physical (x_m, y_m) space
        xy_p = decoded["xy"].detach() if detach_feedback else decoded["xy"]          # (B, K, S, 2)
        r_p = decoded["radii"].detach() if detach_feedback else decoded["radii"]     # (B, K, S, M)
        z_p = decoded["z_all"].detach() if detach_feedback else decoded["z_all"]     # (B, K, S)
        rho_p = decoded["rho"].detach() if detach_feedback else decoded["rho"]       # (B, K)
        prob_p = decoded["exist_prob"].detach() if detach_feedback else decoded["exist_prob"]
        vol_p = decoded["volume"].detach() if detach_feedback else decoded["volume"]

        dir_xy = torch.stack([cos_a, sin_a], dim=-1).view(1, 1, 1, m_n, 2)  # (1, 1, 1, M, 2)
        r_exp = r_p.unsqueeze(-1)  # (B, K, S, M, 1)
        xy_exp = xy_p.unsqueeze(3)  # (B, K, S, 1, 2)

        xy_in = xy_exp + 0.55 * r_exp * dir_xy
        xy_bd = xy_exp + 1.00 * r_exp * dir_xy
        xy_out = xy_exp + 1.45 * r_exp * dir_xy

        xy_rings = torch.stack([xy_in, xy_bd, xy_out], dim=3)  # (B, K, S, 3, M, 2)
        p_rings = sample_map_at_xy(res_norm, xy_rings, cfg.domain_x_m, cfg.domain_y_m).squeeze(-1)  # (B, K, S, 3, M)
        p_in, p_bd, p_out = p_rings[:, :, :, 0, :], p_rings[:, :, :, 1, :], p_rings[:, :, :, 2, :]
        p_ctr = sample_map_at_xy(res_norm, xy_p, cfg.domain_x_m, cfg.domain_y_m).squeeze(-1)  # (B, K, S)

        # Sign-invariant grow/shrink radial force cues:
        # > 0 means missing anomaly amplitude -> GROW outward; < 0 means excess -> SHRINK inward
        sign_rho = torch.tanh(2.5 * rho_p).view(b, k, 1, 1)  # (B, K, 1, 1)
        f_in = sign_rho * p_in
        f_bd = sign_rho * p_bd
        f_out = sign_rho * p_out
        f_grad = f_out - f_in
        f_ctr = sign_rho.squeeze(-1) * p_ctr  # (B, K, S)

        # Project 4 radial cues (B, K, S, M, 4) onto exact Fourier radial basis (1+2H, M)
        f_stack = torch.stack([f_in, f_bd, f_out, f_grad], dim=-1)  # (B, K, S, M, 4)
        f_fourier = torch.einsum("cm,bksmq->bkscq", fourier_pinv, f_stack)  # (B, K, S, C_f, 4)
        f_fourier_flat = f_fourier.reshape(b, k, s_n, -1)  # (B, K, S, 4 * C_f)

        # Directional residual dipole pulling each slice centerline toward remaining residual
        cos_v = cos_a.view(1, 1, 1, m_n)
        sin_v = sin_a.view(1, 1, 1, m_n)
        shift_bd_x = (f_bd * cos_v).mean(dim=-1)
        shift_bd_y = (f_bd * sin_v).mean(dim=-1)
        shift_out_x = (f_out * cos_v).mean(dim=-1)
        shift_out_y = (f_out * sin_v).mean(dim=-1)
        shift_cues = torch.stack([shift_bd_x, shift_bd_y, shift_out_x, shift_out_y], dim=-1)  # (B, K, S, 4)

        # Probe learned CNN features at slice centers and boundary rings
        ctr_res_f = sample_map_at_xy(res_feat, xy_p, cfg.domain_x_m, cfg.domain_y_m)  # (B, K, S, res_ch)
        ctr_enc_f = sample_map_at_xy(enc_map, xy_p, cfg.domain_x_m, cfg.domain_y_m)   # (B, K, S, enc_ch)
        bd_res_f = sample_map_at_xy(res_feat, xy_bd, cfg.domain_x_m, cfg.domain_y_m).mean(dim=3)  # (B, K, S, res_ch)

        # Per-slice geometric state descriptor (12 dims)
        s_u = torch.linspace(-1.0, 1.0, s_n, device=xy_p.device, dtype=xy_p.dtype).view(1, 1, s_n).expand(b, k, -1)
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
            res_rms_b.view(b, 1, 1).expand(b, k, s_n),
            f_ctr,
            dz_local,
        ], dim=-1)  # (B, K, S, 12)

        # 3. 1D depth-slice evolution + global residual cross-attention + cross-body self-attention
        s_feat = torch.cat([ctr_res_f, ctr_enc_f, bd_res_f, f_fourier_flat, shift_cues, geom_desc], dim=-1)
        s_idx_clamped = min(int(step_idx), self.max_steps - 1)
        step_v = self.step_emb.weight[s_idx_clamped].view(1, 1, 1, self.d_model)
        h_s = self.slice_in_proj(s_feat) + q.unsqueeze(2) + self.slice_pos + step_v  # (B, K, S, D)

        h_s_1d = h_s.reshape(b * k, s_n, self.d_model).transpose(1, 2)  # (B*K, D, S)
        h_s_1d = self.slice_conv2(self.slice_conv1(h_s_1d))
        h_s = h_s_1d.transpose(1, 2).reshape(b, k, s_n, self.d_model)
        if self.slice_cross_attn is not None:
            h_s = self.slice_cross_attn(h_s, xy_p, z_p, r_p, rho_p, cfg)

        h_body = h_s.mean(dim=2) + self.cond_proj(cond).unsqueeze(1)  # (B, K, D)
        rt_kv = self.ln_rc_kv(res_tokens)
        h_body = h_body + self.res_cross_attn(self.ln_rc_q(h_body), rt_kv, rt_kv, need_weights=False)[0]
        hb_ln = self.ln_body(h_body)
        h_body = h_body + self.body_attn(hb_ln, hb_ln, hb_ln, need_weights=False)[0]
        h_body = h_body + self.body_ffn(self.ln_ff(h_body))

        gate = torch.sigmoid(self.q_gate(torch.cat([q, h_body], dim=-1)))
        q_new = (1.0 - gate) * q + gate * h_body
        h_s_out = h_s + q_new.unsqueeze(2)

        # 4. Bounded trust-region damped grow/shrink/shift/tilt/density/existence updates
        # Early steps make bold coarse moves; later steps smoothly damp to prevent overshoot.
        step_scale = 1.0 / (1.0 + 0.30 * float(step_idx))
        d_cxy = (0.65 * step_scale) * torch.tanh(self.head_cxy(q_new))
        d_ztop = (0.75 * step_scale) * torch.tanh(self.head_ztop(q_new).squeeze(-1))
        d_rho = (0.65 * step_scale) * torch.tanh(self.head_rho(q_new).squeeze(-1))
        d_exist = (1.50 * step_scale) * torch.tanh(self.head_exist(q_new).squeeze(-1))

        phys_shift = (
            self.force_shift_gain[0] * shift_cues[..., 0:2]
            + self.force_shift_gain[1] * shift_cues[..., 2:4]
        )
        d_drift = (0.85 * step_scale) * torch.tanh(self.head_drift(h_s_out) + phys_shift)

        h_pair = 0.5 * (h_s_out[:, :, :-1, :] + h_s_out[:, :, 1:, :])
        d_dz = (0.80 * step_scale) * torch.tanh(self.head_dz(h_pair).squeeze(-1))

        phys_rad = torch.einsum("bkscq,q->bksc", f_fourier, self.force_rad_gain)
        d_rad = (1.20 * step_scale) * torch.tanh(self.head_rad(h_s_out) + phys_rad)

        # Keep slice_drift_xy zero-meaned across S before clamping so common-mode shift cannot saturate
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


class PolyhedralAmoebaNet(nn.Module):
    """Phase-1 (`p1`) Closed-Loop Polyhedral Neural Amoeba Gravity Inversion Network.

    Runs step ``t = 0`` (Two-Stage Salience-NMS compact seed placement) followed by
    ``n_evo_steps`` closed-loop Pohanka residual grow/shrink iterations ``t = 1..T``.
    """

    def __init__(
        self,
        cfg: AmoebaConfig | None = None,
        max_slots: int = 4,
        n_evo_steps: int = 4,
        d_model: int = 128,
        fpn_ch: int = 48,
        res_ch: int = 48,
        n_heads: int = 4,
        station_chunk: int = 192,
        detach_feedback: bool = True,
        slice_cross_attn: bool = False,
    ):
        super().__init__()
        self.cfg = cfg if cfg is not None else AmoebaConfig()
        self.max_slots = int(max_slots)
        self.n_evo_steps = int(n_evo_steps)
        self.d_model = int(d_model)
        self.station_chunk = int(station_chunk)
        self.detach_feedback = bool(detach_feedback)
        self.use_slice_cross_attn = bool(slice_cross_attn)

        # Register fixed mesh topology & Fourier basis buffers
        self.register_buffer("faces", build_stacked_prism_faces(self.cfg.n_slices, self.cfg.n_angles))
        angles, basis = _fourier_basis(self.cfg.n_angles, self.cfg.n_harmonics, dtype=torch.float32)
        self.register_buffer("angles", angles)
        self.register_buffer("fourier_basis", basis)  # (M, 1 + 2H)
        self.register_buffer("fourier_pinv", torch.linalg.pinv(basis))  # (1 + 2H, M)
        self.register_buffer("cos_a", torch.cos(angles))
        self.register_buffer("sin_a", torch.sin(angles))

        # 2D gravity + terrain encoder
        self.encoder = FieldEncoder2D(d_model=d_model, fpn_ch=fpn_ch)

        # Global amplitude + terrain summary conditioning (8 floats)
        self.scale_mlp = nn.Sequential(
            nn.Linear(8, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        # Bias-free geological prior projection: guarantees exact 0.00e+00 blind parity
        # for prior_vec == 0 across ALL training epochs (not only at initialization),
        # while giving immediate non-zero gradient flow into prior conditioning from step 1.
        self.prior_mlp = nn.Sequential(
            nn.Linear(PRIOR_DIM, d_model, bias=False),
            nn.SiLU(),
            nn.Linear(d_model, d_model, bias=False),
        )
        nn.init.normal_(self.prior_mlp[-1].weight, std=0.02)

        # Step 0 compact seed dropper + shared closed-loop evolver
        self.seed_head = SeedInitHead(self.cfg, max_slots=max_slots, d_model=d_model, n_heads=n_heads)
        self.evolver = AmoebaEvolutionBlock(
            self.cfg,
            d_model=d_model,
            enc_ch=fpn_ch,
            res_ch=res_ch,
            n_heads=n_heads,
            slice_cross_attn=self.use_slice_cross_attn,
        )

    def _eval_step(
        self,
        step_idx: int,
        state: AmoebaState,
        terrain: torch.Tensor,
        stations: torch.Tensor,
        obs_flat: torch.Tensor,
        obs_rms: torch.Tensor,
        station_chunk: int,
    ) -> dict:
        decoded = decode_amoeba_batch(
            state,
            self.cfg,
            self.fourier_basis,
            self.cos_a,
            self.sin_a,
            self.faces,
            terrain_depth_b1hw=terrain,
        )
        gz_total, gz_per_body = amoeba_batch_forward_gz(
            decoded,
            self.faces,
            stations,
            station_chunk=station_chunk,
            use_exist_gate=True,
        )
        res_rel = (torch.sqrt((gz_total - obs_flat).pow(2).mean(dim=1) + 1e-12) / obs_rms).detach()
        return {
            "step": step_idx,
            "state": state,
            "decoded": decoded,
            "gz_pred": gz_total,
            "gz_per_body": gz_per_body,
            "res_rel": res_rel,
        }

    def forward(
        self,
        obs_gz: torch.Tensor,
        terrain: torch.Tensor,
        stations: torch.Tensor,
        prior_vec: torch.Tensor | None = None,
        n_evo_steps: int | None = None,
        station_chunk: int | None = None,
    ) -> dict:
        """Run seed drop (t=0) and closed-loop amoeba growth/shrinking (t=1..T)."""
        b = obs_gz.shape[0]
        t_steps = self.n_evo_steps if n_evo_steps is None else int(n_evo_steps)
        s_chunk = self.station_chunk if station_chunk is None else int(station_chunk)

        # Scale-invariant normalization
        scale_s = obs_gz.abs().amax(dim=(2, 3), keepdim=True).clamp_min(1e-3)  # (B, 1, 1, 1)
        gn = obs_gz / scale_s
        tn = terrain / self.cfg.z_floor_m

        # Global amplitude + terrain summary conditioning
        s_flat = scale_s.reshape(b)
        obs_flat = obs_gz.reshape(b, -1)
        obs_rms = obs_flat.pow(2).mean(dim=1).sqrt().clamp_min(0.05)
        scale_vec = torch.stack([
            torch.log(s_flat + 1e-3),
            s_flat / (s_flat + 1.0),
            s_flat / (s_flat + 10.0),
            obs_flat.amax(dim=1) / s_flat,
            obs_flat.amin(dim=1) / s_flat,
            obs_flat.mean(dim=1) / s_flat,
            tn.mean(dim=(1, 2, 3)),
            torch.sqrt(tn.var(dim=(1, 2, 3), unbiased=False) + 1e-8),
        ], dim=-1)  # (B, 8)
        cond = self.scale_mlp(scale_vec)
        if prior_vec is not None:
            cond = cond + self.prior_mlp(prior_vec)

        # 2D field encoding + anomaly salience map
        enc_map, tokens, tok_coords_01, salience_tok, gmag = self.encoder(gn, tn)

        # Step t = 0: compact seed placement + exact analytical Pohanka forward
        state, q = self.seed_head(tokens, tok_coords_01, salience_tok, cond, obs_gz, gn, gmag, tn)
        rec0 = self._eval_step(0, state, terrain, stations, obs_flat, obs_rms, s_chunk)
        trajectory = [rec0]

        # Steps t = 1..T: closed-loop grow/shrink evolution driven by live Pohanka residual
        cur_rec = rec0
        for step_idx in range(1, t_steps + 1):
            state, q = self.evolver(
                step_idx=step_idx - 1,
                state=cur_rec["state"],
                decoded=cur_rec["decoded"],
                gz_pred_flat=cur_rec["gz_pred"],
                q=q,
                obs_gz=obs_gz,
                gn=gn,
                tn=tn,
                scale_s=scale_s,
                enc_map=enc_map,
                cond=cond,
                cos_a=self.cos_a,
                sin_a=self.sin_a,
                fourier_pinv=self.fourier_pinv,
                detach_feedback=self.detach_feedback,
            )
            cur_rec = self._eval_step(step_idx, state, terrain, stations, obs_flat, obs_rms, s_chunk)
            trajectory.append(cur_rec)

        return {
            "trajectory": trajectory,
            "final": trajectory[-1],
            "scale_s": scale_s,
            "salience_tok": salience_tok,
            "tok_coords_01": tok_coords_01,
        }


def polish_amoeba_state(
    init_state: AmoebaState,
    obs_gz: torch.Tensor,
    terrain: torch.Tensor,
    stations: torch.Tensor,
    cfg: AmoebaConfig,
    prior_vec: torch.Tensor | None = None,
    steps: int = 20,
    lr: float = 0.012,
    lambda_smooth: float = 0.08,
    lambda_overlap: float = 3.50,
    lambda_prior: float = 0.50,
    station_chunk: int = 192,
    hard_gate: bool = True,
) -> dict:
    """Optional test-time analytical Pohanka Adam polish on a predicted ``AmoebaState``.

    Freezes slot existence and directly refines geometry + constant density of active amoebas
    against the exact analytical Pohanka surface gravity field. With ``hard_gate=True`` (default)
    existence is binarized at ``p >= 0.5`` first, so the polished field is exactly the field of
    the bodies that get exported/rasterized (no partial-density phantom slots).
    """
    dev = obs_gz.device
    dt = obs_gz.dtype
    b = obs_gz.shape[0]
    faces = build_stacked_prism_faces(cfg.n_slices, cfg.n_angles).to(dev)
    angles, basis = _fourier_basis(cfg.n_angles, cfg.n_harmonics, dtype=dt)
    basis = basis.to(dev)
    cos_a = torch.cos(angles).to(dev)
    sin_a = torch.sin(angles).to(dev)

    p_cxy = init_state.center_xy_raw.detach().clone().requires_grad_(True)
    p_drift = init_state.slice_drift_xy.detach().clone().requires_grad_(True)
    p_ztop = init_state.z_top_raw.detach().clone().requires_grad_(True)
    p_dz = init_state.dz_raw.detach().clone().requires_grad_(True)
    p_rad = init_state.radial_coeffs.detach().clone().requires_grad_(True)
    p_rho = init_state.rho_raw.detach().clone().requires_grad_(True)
    fixed_exist = init_state.exist_logit.detach().clone()
    if hard_gate:
        fixed_exist = torch.where(fixed_exist >= 0.0, torch.full_like(fixed_exist, 20.0), torch.full_like(fixed_exist, -20.0))

    params = [p_cxy, p_drift, p_ztop, p_dz, p_rad, p_rho]
    opt = torch.optim.Adam(params, lr=lr)
    n_steps = max(1, int(steps))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_steps, eta_min=lr * 0.15)

    obs_flat = obs_gz.reshape(b, -1).detach()
    rms = torch.sqrt(obs_flat.pow(2).mean(dim=1) + 1e-12).clamp_min(0.05)
    active_w = torch.sigmoid(fixed_exist).clamp_min(0.1)

    best_loss = float("inf")
    best_snapshot = [p.detach().clone() for p in params]
    history: list[float] = []
    for _ in range(n_steps):
        opt.zero_grad()
        st = AmoebaState(
            center_xy_raw=p_cxy,
            slice_drift_xy=p_drift,
            z_top_raw=p_ztop,
            dz_raw=p_dz,
            radial_coeffs=p_rad,
            rho_raw=p_rho,
            exist_logit=fixed_exist,
        )
        dec = decode_amoeba_batch(st, cfg, basis, cos_a, sin_a, faces, terrain_depth_b1hw=terrain)
        gz_pred, _ = amoeba_batch_forward_gz(dec, faces, stations, station_chunk=station_chunk, use_exist_gate=True)
        diff = gz_pred - obs_flat
        rel_l2 = torch.sqrt(diff.pow(2).mean(dim=1) + 1e-12) / rms
        rel_l1 = diff.abs().mean(dim=1) / rms
        l_data = (rel_l2 + 0.25 * rel_l1).mean()
        l_sm = amoeba_batch_smoothness(st, cfg, weights_bk=active_w)
        l_ov = amoeba_pairwise_overlap_loss(dec, cos_a, sin_a, margin_m=10.0)
        l_tshift = (dec["terrain_shift"] * active_w).mean() * 0.002

        loss = l_data + lambda_smooth * l_sm + lambda_overlap * l_ov + l_tshift
        if prior_vec is not None:
            has_b = (prior_vec[:, 0] > 0.5).to(dt)
            if float(has_b.sum().item()) > 0.0:
                lo = (prior_vec[:, 1] * PRIOR_RHO_SCALE).unsqueeze(1)
                hi = (prior_vec[:, 2] * PRIOR_RHO_SCALE).unsqueeze(1)
                viol = (F.relu(lo - dec["rho"]) + F.relu(dec["rho"] - hi)) * dec["exist_prob"]
                l_pr = ((viol.sum(dim=1) / dec["exist_prob"].sum(dim=1).clamp_min(0.5)) * has_b).sum() / has_b.sum().clamp_min(1.0)
                loss = loss + lambda_prior * l_pr

        loss_val = float(loss.detach().item())
        if math.isfinite(loss_val) and loss_val < best_loss:
            best_loss = loss_val
            best_snapshot = [p.detach().clone() for p in params]
        history.append(float(rel_l2.mean().detach().item()))

        if not torch.isfinite(loss):
            break
        loss.backward()
        g_norm = torch.nn.utils.clip_grad_norm_(params, 3.0)
        if not torch.isfinite(g_norm):
            break
        opt.step()
        sched.step()
        with torch.no_grad():
            p_cxy.clamp_(-5.5, 5.5)
            p_drift.sub_(p_drift.mean(dim=2, keepdim=True)).clamp_(-5.0, 5.0)
            p_ztop.clamp_(-5.5, 5.5)
            p_dz.clamp_(-5.5, 5.5)
            p_rad.clamp_(-5.5, 5.5)
            p_rho.clamp_(-4.5, 4.5)

    with torch.no_grad():
        # Evaluate final post-step iterate as well so we never return worse than step 0 or final
        st_end = AmoebaState(
            center_xy_raw=p_cxy, slice_drift_xy=p_drift, z_top_raw=p_ztop,
            dz_raw=p_dz, radial_coeffs=p_rad, rho_raw=p_rho, exist_logit=fixed_exist,
        )
        dec_end = decode_amoeba_batch(st_end, cfg, basis, cos_a, sin_a, faces, terrain_depth_b1hw=terrain)
        gz_end, _ = amoeba_batch_forward_gz(dec_end, faces, stations, station_chunk=station_chunk, use_exist_gate=True)
        diff_end = gz_end - obs_flat
        loss_end = float(
            (
                (torch.sqrt(diff_end.pow(2).mean(dim=1) + 1e-12) / rms + 0.25 * diff_end.abs().mean(dim=1) / rms).mean()
                + lambda_smooth * amoeba_batch_smoothness(st_end, cfg, weights_bk=active_w)
                + (dec_end["terrain_shift"] * active_w).mean() * 0.002
            ).item()
        )
        if math.isfinite(loss_end) and loss_end < best_loss:
            best_snapshot = [p.detach().clone() for p in params]

        b_cxy, b_drift, b_ztop, b_dz, b_rad, b_rho = best_snapshot
        final_state = AmoebaState(
            center_xy_raw=b_cxy,
            slice_drift_xy=b_drift,
            z_top_raw=b_ztop,
            dz_raw=b_dz,
            radial_coeffs=b_rad,
            rho_raw=b_rho,
            exist_logit=fixed_exist,
        )
        final_dec = decode_amoeba_batch(final_state, cfg, basis, cos_a, sin_a, faces, terrain_depth_b1hw=terrain)
        final_gz, gz_per_body = amoeba_batch_forward_gz(
            final_dec, faces, stations, station_chunk=station_chunk, use_exist_gate=True,
        )
    return {
        "state": final_state,
        "decoded": final_dec,
        "gz_pred": final_gz,
        "gz_per_body": gz_per_body,
        "misfit_history": history,
    }
