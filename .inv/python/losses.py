"""Physics-informed, lithology-supervised & Zhdanov focusing losses for 3D potential-field inversion.

The focusing functionals use the SAME physical definitions as the C++ engine
(``inv::FocusingEvaluator``): volume-weighted Minimum Support and face-based, area-weighted
Minimum Gradient Support (jump form). On a regular lattice they are returned as fractions of the
domain volume / interior face area, hence independent of the grid resolution:

    S_MS  = sum_j V_j x_j^2 / (x_j^2 + e^2)  /  sum_j V_j,                x = m - m_ref
    S_MGS = sum_f A_f D_f^2 / (D_f^2 + e^2)  /  sum_f A_f,                D = jump across face f

Tensors are (B, 1, D=nz, H=nx, W=ny) with spacings (dz, dx, dy).

References:
- Portniaguine, O. & Zhdanov, M. S. (1999). Focusing geophysical inversion images.
- Zhdanov, M. S. (2002). Geophysical Inverse Theory and Regularization Problems.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ZhdanovFocusingLoss(nn.Module):
    def __init__(self, spacing=(1.0, 1.0, 1.0)):
        super().__init__()
        self.dz, self.dx, self.dy = spacing

    def minimum_support(self, m, e, m_ref=None):
        x = m if m_ref is None else m - m_ref
        x2 = x * x
        return torch.mean(x2 / (x2 + e * e))  # uniform lattice: volume weights cancel

    def minimum_gradient_support(self, m, e, m_ref=None):
        x = m if m_ref is None else m - m_ref
        e2 = e * e
        faces = (
            (x[:, :, 1:, :, :] - x[:, :, :-1, :, :], self.dx * self.dy),   # z-normal faces
            (x[:, :, :, 1:, :] - x[:, :, :, :-1, :], self.dz * self.dy),   # x-normal faces
            (x[:, :, :, :, 1:] - x[:, :, :, :, :-1], self.dz * self.dx),   # y-normal faces
        )
        num, den = 0.0, 0.0
        for d, area in faces:
            d2 = d * d
            num = num + area * torch.sum(d2 / (d2 + e2))
            den = den + area * d.numel()
        return num / den

    def forward(self, m, e, e_jump=None, m_ref=None):
        return (self.minimum_support(m, e, m_ref),
                self.minimum_gradient_support(m, e if e_jump is None else e_jump, m_ref))


def _dilate3d(mask, r: int):
    """Fast separable 3D max-pool dilation with Chebyshev radius ``r`` (supports multi-channel ``(B, C, D, H, W)``)."""
    B, C, D, H, W = mask.shape
    k = 2 * r + 1
    x = F.max_pool2d(mask.reshape(B * C * D, 1, H, W), kernel_size=k, stride=1, padding=r)
    x = x.reshape(B * C, D, H * W).transpose(1, 2)
    x = F.max_pool1d(x, kernel_size=k, stride=1, padding=r)
    return x.transpose(1, 2).reshape(B, C, D, H, W)


def _gap_saddle_mask(fg_mask, max_gap: int = 3):
    """Detect background voxels bracketed on opposite (-/+ axis) sides by foreground within ``max_gap`` cells."""
    bg = 1.0 - fg_mask
    saddle = torch.zeros_like(fg_mask)
    for dim, pad_fn in (
        (2, lambda t, k: F.pad(t, (0, 0, 0, 0, k, k))),
        (3, lambda t, k: F.pad(t, (0, 0, k, k, 0, 0))),
        (4, lambda t, k: F.pad(t, (k, k, 0, 0, 0, 0))),
    ):
        size = fg_mask.shape[dim]
        padded = pad_fn(fg_mask, max_gap)
        pos = torch.zeros_like(fg_mask)
        neg = torch.zeros_like(fg_mask)
        for off in range(1, max_gap + 1):
            pos = torch.maximum(pos, padded.narrow(dim, max_gap + off, size))
            neg = torch.maximum(neg, padded.narrow(dim, max_gap - off, size))
        saddle = torch.maximum(saddle, pos * neg * bg)
    return saddle


@torch.no_grad()
def _internal_unit_contact_mask(m_ref, fg_mask, tol: float = 1e-4, unit_id=None):
    """Detect foreground voxels touching an internal contact between distinct geological units."""
    contact = torch.zeros_like(fg_mask)
    fg_b = fg_mask > 0.5
    if unit_id is not None:
        uid = unit_id.long()
        cz = (uid[:, :, 1:, :, :] > 0) & (uid[:, :, :-1, :, :] > 0) & (uid[:, :, 1:, :, :] != uid[:, :, :-1, :, :])
        cx = (uid[:, :, :, 1:, :] > 0) & (uid[:, :, :, :-1, :] > 0) & (uid[:, :, :, 1:, :] != uid[:, :, :, :-1, :])
        cy = (uid[:, :, :, :, 1:] > 0) & (uid[:, :, :, :, :-1] > 0) & (uid[:, :, :, :, 1:] != uid[:, :, :, :, :-1])
    else:
        cz = fg_b[:, :, 1:, :, :] & fg_b[:, :, :-1, :, :] & ((m_ref[:, :, 1:, :, :] - m_ref[:, :, :-1, :, :]).abs() > tol)
        cx = fg_b[:, :, :, 1:, :] & fg_b[:, :, :, :-1, :] & ((m_ref[:, :, :, 1:, :] - m_ref[:, :, :, :-1, :]).abs() > tol)
        cy = fg_b[:, :, :, :, 1:] & fg_b[:, :, :, :, :-1] & ((m_ref[:, :, :, :, 1:] - m_ref[:, :, :, :, :-1]).abs() > tol)

    cf_z = cz.to(fg_mask.dtype)
    contact[:, :, 1:, :, :] = torch.maximum(contact[:, :, 1:, :, :], cf_z)
    contact[:, :, :-1, :, :] = torch.maximum(contact[:, :, :-1, :, :], cf_z)

    cf_x = cx.to(fg_mask.dtype)
    contact[:, :, :, 1:, :] = torch.maximum(contact[:, :, :, 1:, :], cf_x)
    contact[:, :, :, :-1, :] = torch.maximum(contact[:, :, :, :-1, :], cf_x)

    cf_y = cy.to(fg_mask.dtype)
    contact[:, :, :, :, 1:] = torch.maximum(contact[:, :, :, :, 1:], cf_y)
    contact[:, :, :, :, :-1] = torch.maximum(contact[:, :, :, :, :-1], cf_y)
    return contact


def _interior_edt_proxy(fg_mask, steps: int = 4, contact_mask=None):
    """Normalized interior distance-to-surface in [0, 1] via iterative 3D morphological erosion.

    When ``contact_mask`` is supplied, internal contacts between distinct abutting geological units
    also act as zero-depth boundaries so touching units do not merge into a single undifferentiated core.
    """
    seed = fg_mask if contact_mask is None else fg_mask * (1.0 - contact_mask)
    cur = seed
    acc = (fg_mask * 0.25 + 0.75 * seed) if contact_mask is not None else cur
    for _ in range(steps - 1):
        cur = (1.0 - _dilate3d(1.0 - cur, 1)).clamp_min(0.0)
        acc = acc + cur
    return acc / float(steps)


def _grad3d(u):
    """3D interior face jumps (dz, dx, dy) along depth and horizontal axes."""
    return (
        u[:, :, 1:, :, :] - u[:, :, :-1, :, :],
        u[:, :, :, 1:, :] - u[:, :, :, :-1, :],
        u[:, :, :, :, 1:] - u[:, :, :, :, :-1],
    )


def _charbonnier_rmse(num, den, sample_weight=None):
    """Zero-at-exact smooth relative L2 norm (avoids late-epoch squared-loss vanishing)."""
    vals = (torch.sqrt(num / den.clamp_min(1e-12) + 1e-6) - 1e-3).clamp_min(0.0)
    if sample_weight is None:
        return vals.mean()
    w = sample_weight.to(device=vals.device, dtype=vals.dtype)
    return (vals * w).sum() / w.sum().clamp_min(1.0)


class CompoundInversionLoss(nn.Module):
    """Scale-normalised supervised + lithology-embedding + distance + halo + sharpness + physics loss.

    Improvements over v1:
    1. Fixed true-norm denominator in ``l_grad`` + explicit interior body flatness (stops spiky cones).
    2. Per-contrast-band mass balance (keeps weak rocks intact alongside strong cavities).
    3. Non-squared Charbonnier RMSE data misfit + 2D horizontal anomaly gradient matching (physics
       gradients stay active through final fine-tuning epochs).
    4. Multi-class lithology CE + soft Dice on v2 embedding logits ``aux["logits"]`` ({bg, air,
       water, light/coal, sediment/waste, mafic/ultramafic, ore}) for exact cavities & bounded bands.
    5. Zhdanov Minimum Gradient Support structural match weighted by ``lambda_ms``.
    """

    def __init__(self, lambda_data=0.25, lambda_ms=0.05, lambda_cls=0.25, body_boost=9.0,
                 e_rel=0.05, depth_boost=0.5, halo_boost=3.0, forward_op=None,
                 lambda_nll=0.06, beta_nll=0.5, lambda_coarse=0.20, lambda_amp=0.08,
                 use_v6_losses=False, tversky_alpha=0.35, tversky_beta=0.65, lambda_rho_init=0.10,
                 lambda_tier=0.20, lambda_peak_amp=None, lambda_focus=None, lambda_coherence=None,
                 lambda_keel=None, lambda_denoise=None, lambda_crps=0.0,
                 ftg_forward_op=None, lambda_ftg_data=0.35, lambda_clean_cons=0.0):
        super().__init__()
        self.lambda_data, self.lambda_ms, self.lambda_cls = lambda_data, lambda_ms, lambda_cls
        self.body_boost, self.e_rel = body_boost, e_rel
        self.depth_boost, self.halo_boost = depth_boost, halo_boost
        self.lambda_nll = lambda_nll
        self.beta_nll = beta_nll
        self.lambda_coarse = lambda_coarse
        self.lambda_amp = lambda_amp
        self.use_v6_losses = bool(use_v6_losses)
        self.tversky_alpha = float(tversky_alpha)
        self.tversky_beta = float(tversky_beta)
        self.lambda_rho_init = float(lambda_rho_init)
        self.lambda_tier = float(lambda_tier)
        self.lambda_peak_amp = None if lambda_peak_amp is None else float(lambda_peak_amp)
        self.lambda_focus = None if lambda_focus is None else float(lambda_focus)
        self.lambda_coherence = None if lambda_coherence is None else float(lambda_coherence)
        self.lambda_keel = None if lambda_keel is None else float(lambda_keel)
        self.lambda_denoise = None if lambda_denoise is None else float(lambda_denoise)
        self.lambda_crps = float(lambda_crps)
        self.forward_op = forward_op
        self.ftg_forward_op = ftg_forward_op
        self.lambda_ftg_data = float(lambda_ftg_data)
        self.lambda_clean_cons = float(lambda_clean_cons)
        self.zhdanov = ZhdanovFocusingLoss()
        self._bp_cache = {}
        self._incompat_cache = {}
        self._xy_cache = {}
        self._lp_cache = {}

    def _lowpass_2d(self, x: torch.Tensor) -> torch.Tensor:
        """Fixed separable Gaussian low-pass (sigma=3.5 cells -> 175 m) for v11.1 HF denoiser decoupling."""
        key = (str(x.device), x.dtype)
        ker = self._lp_cache.get(key)
        if ker is None:
            coords = torch.arange(-7, 8, device=x.device, dtype=x.dtype)
            k1 = torch.exp(-0.5 * (coords / 3.5) ** 2)
            k1 = k1 / k1.sum()
            ker = (k1.view(1, 1, 15, 1), k1.view(1, 1, 1, 15))
            self._lp_cache[key] = ker
        kh, kw = ker
        xp = F.pad(x, (7, 7, 7, 7), mode="replicate")
        return F.conv2d(F.conv2d(xp, kh), kw)

    def _border_project_2d(self, g: torch.Tensor) -> torch.Tensor:
        """Project out perimeter-fitted affine plane P_BP(g) for detrend-invariant residual loss."""
        _, _, h, w = g.shape
        key = (int(h), int(w), str(g.device), str(g.dtype))
        cached = self._bp_cache.get(key)
        if cached is None:
            yy, xx = torch.meshgrid(
                torch.linspace(-1.0, 1.0, h, device="cpu", dtype=torch.float32),
                torch.linspace(-1.0, 1.0, w, device="cpu", dtype=torch.float32),
                indexing="ij",
            )
            phi = torch.stack([torch.ones_like(xx), xx, yy], dim=0)
            mask = torch.zeros(h, w, dtype=torch.bool)
            mask[0, :] = True
            mask[-1, :] = True
            mask[:, 0] = True
            mask[:, -1] = True
            q_b = torch.linalg.pinv(phi[:, mask].T.double())
            w_b = torch.zeros(3, 1, h, w, dtype=torch.float32)
            for k in range(3):
                buf = torch.zeros(h, w, dtype=torch.float32)
                buf[mask] = q_b[k].float()
                w_b[k, 0] = buf
            cached = (
                w_b.to(device=g.device, dtype=g.dtype),
                phi.unsqueeze(0).to(device=g.device, dtype=g.dtype),
            )
            self._bp_cache[key] = cached
        w_b, phi = cached
        coeffs = F.conv2d(g, w_b)
        return g - (coeffs * phi).sum(dim=1, keepdim=True)

    def _get_xy_flat(self, h: int, w: int, device, dtype):
        key = (int(h), int(w), str(device), str(dtype))
        xy = self._xy_cache.get(key)
        if xy is None:
            yy, xx = torch.meshgrid(
                torch.linspace(-1.0, 1.0, h, device=device, dtype=dtype),
                torch.linspace(-1.0, 1.0, w, device=device, dtype=dtype),
                indexing="ij",
            )
            xy = (xx.reshape(1, 1, h * w), yy.reshape(1, 1, h * w))
            self._xy_cache[key] = xy
        return xy

    @staticmethod
    def _remove_affine_trend(e: torch.Tensor, vm: torch.Tensor, xy=None) -> torch.Tensor:
        """Project out per-sample least-squares affine plane ``a + b*x + c*y`` over valid stations.

        Centers ``(x, y)`` by their ``vm``-weighted mean — exact in pure on-device FP32 (zero CPU sync,
        zero float64). Supports multi-channel ``e (B, C, H, W)`` so ``(err, clean)`` share one 2x2 solve.
        """
        b, c, h, w = e.shape
        if xy is None:
            yy, xx = torch.meshgrid(
                torch.linspace(-1.0, 1.0, h, device=e.device, dtype=e.dtype),
                torch.linspace(-1.0, 1.0, w, device=e.device, dtype=e.dtype),
                indexing="ij",
            )
            xf, yf = xx.reshape(1, 1, h * w), yy.reshape(1, 1, h * w)
        else:
            xf, yf = xy
        with torch.no_grad():
            wv_raw = vm.reshape(b, 1, h * w)
            wv = wv_raw / wv_raw.sum(dim=-1, keepdim=True).clamp_min(1.0)
            dx = xf - (wv * xf).sum(dim=-1, keepdim=True)
            dy = yf - (wv * yf).sum(dim=-1, keepdim=True)
            sxx = (wv * dx * dx).sum(dim=-1, keepdim=True) + 1e-6
            syy = (wv * dy * dy).sum(dim=-1, keepdim=True) + 1e-6
            sxy = (wv * dx * dy).sum(dim=-1, keepdim=True)
            inv_det = 1.0 / (sxx * syy - sxy * sxy).clamp_min(1e-12)
            w_dx = wv * dx
            w_dy = wv * dy
        ef = e.reshape(b, c, h * w)
        me = (wv * ef).sum(dim=-1, keepdim=True)
        de = ef - me
        r_x = (w_dx * de).sum(dim=-1, keepdim=True)
        r_y = (w_dy * de).sum(dim=-1, keepdim=True)
        bx = (syy * r_x - sxy * r_y) * inv_det
        by = (sxx * r_y - sxy * r_x) * inv_det
        plane = (me + bx * dx + by * dy).reshape(b, c, h, w)
        return (e - plane) * vm

    @staticmethod
    def _asym_centroid_err(zp: torch.Tensor, zt: torch.Tensor) -> torch.Tensor:
        """Gentle asymmetric depth-centroid error: nudges against shallow bias (1.10 vs 0.95) without deep overshoot."""
        return 1.10 * F.relu(zt - zp) + 0.95 * F.relu(zp - zt)

    def _compute_keel_centroid_loss(
        self,
        m_pred: torch.Tensor,
        m_true: torch.Tensor,
        sub_mask: torch.Tensor,
        fg_mask: torch.Tensor,
        pos_mask: torch.Tensor,
        neg_mask: torch.Tensor,
        d3_pos: torch.Tensor,
        d3_neg: torch.Tensor,
        a: torch.Tensor,
        u_id_masks: torch.Tensor | None = None,
        u_id_d3: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Sign-separated (+rho / -rho) & per-unit_id asymmetric centroid depth + deep-half keel loss.

        Strictly zero at exact match; uses contiguous ``torch.bmm`` and reuses precomputed 3D dilations.
        """
        b, _, d, _, _ = m_true.shape
        dev, dt = m_pred.device, m_pred.dtype

        z_rel = (torch.arange(d, device=dev, dtype=dt) + 0.5) / float(d)
        z_grid = z_rel.view(1, 1, d, 1, 1)

        sign_cent_acc = torch.zeros(b, device=dev, dtype=dt)
        sign_keel_acc = torch.zeros(b, device=dev, dtype=dt)
        sign_cnt = torch.zeros(b, device=dev, dtype=dt)

        for s_mask, d3_s, p_same, sgn_val in (
            (pos_mask, d3_pos, F.relu(m_pred), 1.0),
            (neg_mask, d3_neg, F.relu(-m_pred), -1.0),
        ):
            has_s = s_mask.flatten(1).sum(1) > 0
            w_t = m_true.abs() * s_mask
            w_p = p_same * d3_s
            t_sum = w_t.sum(dim=(1, 2, 3, 4)).clamp_min(1e-6)
            p_sum = w_p.sum(dim=(1, 2, 3, 4))
            zt_s = (w_t * z_grid).sum(dim=(1, 2, 3, 4)) / t_sum
            zp_s = ((w_p * z_grid).sum(dim=(1, 2, 3, 4)) + 1e-3 * zt_s) / (p_sum + 1e-3)
            c_err_s = torch.where(has_s, self._asym_centroid_err(zp_s, zt_s), torch.zeros_like(zt_s))
            sign_cent_acc = sign_cent_acc + c_err_s
            sign_cnt = sign_cnt + has_s.to(dt)

            keel_s = s_mask * (z_grid >= zt_s.view(b, 1, 1, 1, 1)).to(dt)
            t_abs_n = m_true.abs() / a
            p_ali_n = F.relu((m_pred / a) * sgn_val)
            under_k = 0.55 * F.relu(t_abs_n - p_ali_n) + 0.55 * (m_pred / a - m_true / a).abs()
            k_cnt = keel_s.sum(dim=(1, 2, 3, 4))
            has_k = k_cnt > 0
            k_err_s = torch.where(
                has_k,
                (under_k * keel_s).sum(dim=(1, 2, 3, 4)) / k_cnt.clamp_min(1.0),
                torch.zeros_like(k_cnt),
            )
            sign_keel_acc = sign_keel_acc + k_err_s

        has_any = sign_cnt > 0
        l_cent_sign = torch.where(has_any, sign_cent_acc / sign_cnt.clamp_min(1.0), torch.zeros_like(sign_cnt)).mean()
        l_keel_mass = torch.where(has_any, sign_keel_acc / sign_cnt.clamp_min(1.0), torch.zeros_like(sign_cnt)).mean()

        if u_id_masks is not None and u_id_masks.shape[1] >= 2:
            with torch.no_grad():
                u_d3 = u_id_d3 if u_id_d3 is not None else _dilate3d(_dilate3d(u_id_masks, 2), 1)
                u_zone_flat = (u_d3 * sub_mask * (1.0 - (fg_mask - u_id_masks)).clamp_min(0.0)).flatten(2)
                u_net = (m_true * u_id_masks).flatten(2).sum(2)
                u_is_pos = (u_net >= 0).to(dt)
                present_u = (u_id_masks.flatten(2).sum(2) > 0).to(dt)
                t_abs_1 = m_true.abs()
                t_pair = torch.cat([t_abs_1.reshape(b, -1, 1), (t_abs_1 * z_grid).reshape(b, -1, 1)], dim=2)
                tu_pair = torch.bmm(u_id_masks.flatten(2), t_pair)
                zt_u = tu_pair[:, :, 1] / tu_pair[:, :, 0].clamp_min(1e-6)
            p_pos = F.relu(m_pred)
            p_neg = F.relu(-m_pred)
            p_pos_pair = torch.cat([p_pos.reshape(b, -1, 1), (p_pos * z_grid).reshape(b, -1, 1)], dim=2)
            p_neg_pair = torch.cat([p_neg.reshape(b, -1, 1), (p_neg * z_grid).reshape(b, -1, 1)], dim=2)
            pu_pos = torch.bmm(u_zone_flat, p_pos_pair)
            pu_neg = torch.bmm(u_zone_flat, p_neg_pair)
            u_w_pos = u_is_pos.unsqueeze(-1)
            pu_pair = u_w_pos * pu_pos + (1.0 - u_w_pos) * pu_neg
            zp_u = (pu_pair[:, :, 1] + 1e-3 * zt_u) / (pu_pair[:, :, 0] + 1e-3)
            u_err = self._asym_centroid_err(zp_u, zt_u) * present_u
            l_cent_unit = (u_err.sum(dim=1) / present_u.sum(dim=1).clamp_min(1.0)).mean()
            l_cent = 0.50 * l_cent_sign + 0.50 * l_cent_unit
        else:
            l_cent = l_cent_sign

        return l_cent + 0.35 * l_keel_mass

    @staticmethod
    @torch.no_grad()
    def _lithology_class_targets(m_true: torch.Tensor, num_classes: int, is_v6: bool = False) -> torch.Tensor:
        t0 = m_true[:, 0]
        cls_tgt = torch.zeros_like(t0, dtype=torch.long)
        cls_tgt[t0 <= -2.17] = 1                                    # air cavity (-2.67)
        if num_classes >= 7:
            if is_v6:
                cls_tgt[(t0 > -2.17) & (t0 <= -1.635)] = 2          # water cavity (-1.67)
                cls_tgt[(t0 > -1.635) & (t0 <= -0.855)] = 3         # light rock / coal [-1.60, -0.80]
                cls_tgt[(t0 > -0.855) & (t0 < -1e-5)] = 4           # sediment / waste [-0.85, 0.00)
            else:
                cls_tgt[(t0 > -2.17) & (t0 <= -1.61)] = 2           # water cavity (-1.67)
                cls_tgt[(t0 > -1.61) & (t0 <= -0.825)] = 3          # light rock / coal [-1.55, -0.85]
                cls_tgt[(t0 > -0.825) & (t0 < -1e-5)] = 4           # sediment / waste [-0.80, -0.10]
            cls_tgt[(t0 > 1e-5) & (t0 <= 0.775)] = 5                # mafic / ultramafic [+0.15, +0.75] / [0, +0.80]
            cls_tgt[t0 > 0.775] = 6                                 # high-grade ore [+0.80, +1.85] / [+0.75, +1.95]
        else:
            cls_tgt[(t0 > -2.17) & (t0 <= -1.235)] = 2
            cls_tgt[(t0 > -1.235) & (t0 < -1e-5)] = 3
            cls_tgt[t0 > 1e-5] = 4
        return cls_tgt

    def _get_incompat_matrix(self, num_classes: int, device, dtype) -> torch.Tensor:
        """Return (K, K) geophysical lithology incompatibility weights W[true_c, pred_c]."""
        key = (int(num_classes), device, dtype)
        mat = self._incompat_cache.get(key)
        if mat is None:
            w = torch.zeros((num_classes, num_classes), device=device, dtype=dtype)
            if num_classes >= 7:
                # Negative-contrast classes {1=air, 2=water, 3=light/coal, 4=sediment} vs positive {5=mafic, 6=ore}
                neg_cls = (1, 2, 3, 4)
                pos_cls = (5, 6)
                for cn in neg_cls:
                    for cp in pos_cls:
                        w[cn, cp] = 1.0
                        w[cp, cn] = 1.0
                # Mild penalty for extreme negative-contrast confusion (air cavity vs sediment / coal)
                w[1, 4] = 0.35
                w[4, 1] = 0.35
                w[1, 3] = 0.15
                w[3, 1] = 0.15
            else:
                for cn in (1, 2, 3):
                    w[cn, 4] = 1.0
                    w[4, cn] = 1.0
            self._incompat_cache[key] = w
            mat = w
        return mat

    def _lithology_coherence_loss(
        self, aux, m_true, fg_mask, d3, w_z, wz_faces, pos_zone, neg_zone,
        contact_vox=None, unit_id=None, is_v6: bool = False, pre_unit_masks=None,
    ):
        """Composite-safe body-lithology coherence loss (zero at exact match).

        Combines:
          1. Geophysical incompatibility penalty (forbids opposite-sign mixing such as coal vs ore
             inside bodies and in each sign's exclusive halo).
          2. Within-unit lithology probability smoothness strictly on same-unit / same-lithology
             interior faces (zeroed across composite unit contacts and body walls).
          3. Per-unit pooled lithology match + within-unit variance + strict interior core crispness.
        """
        probs = aux["probs"].float()                                # (B, K, D, H, W)
        b, num_classes, D, H, W = probs.shape
        sub_mask = aux.get("mask")
        if sub_mask is None:
            sub_mask = torch.ones_like(fg_mask)
        else:
            sub_mask = sub_mask.to(dtype=probs.dtype)

        with torch.no_grad():
            cls_tgt = self._lithology_class_targets(m_true, num_classes, is_v6=is_v6)
            w_mat = self._get_incompat_matrix(num_classes, probs.device, probs.dtype)
            # (B, D, H, W, K) -> (B, K, D, H, W)
            w_incompat_fg = w_mat[cls_tgt].permute(0, 4, 1, 2, 3)

            # Same-unit & same-lithology interior faces (strictly excludes composite contacts & outer walls)
            c_pairs = (
                (cls_tgt[:, 1:, :, :], cls_tgt[:, :-1, :, :]),
                (cls_tgt[:, :, 1:, :], cls_tgt[:, :, :-1, :]),
                (cls_tgt[:, :, :, 1:], cls_tgt[:, :, :, :-1]),
            )
            if unit_id is not None:
                uid = unit_id[:, 0].long()
                u_pairs = (
                    (uid[:, 1:, :, :], uid[:, :-1, :, :]),
                    (uid[:, :, 1:, :], uid[:, :, :-1, :]),
                    (uid[:, :, :, 1:], uid[:, :, :, :-1]),
                )
                same_lith_faces = tuple(
                    ((ca > 0) & (ca == cb) & (ua > 0) & (ua == ub)).unsqueeze(1).to(probs.dtype)
                    for (ca, cb), (ua, ub) in zip(c_pairs, u_pairs)
                )
            else:
                same_lith_faces = tuple(
                    ((ca > 0) & (ca == cb)).unsqueeze(1).to(probs.dtype)
                    for ca, cb in c_pairs
                )

            # Per-unit masks (reuse precomputed u_id_masks when available to avoid extra GPU sync & one_hot)
            if pre_unit_masks is not None:
                grp_masks = pre_unit_masks.to(probs.dtype)
            elif unit_id is not None and int(unit_id.amax().item()) > 0:
                uid_3d = unit_id[:, 0].long()
                max_u = min(16, int(uid_3d.amax().item()))
                grp_masks = (
                    F.one_hot(uid_3d.clamp(0, max_u), num_classes=max_u + 1)[..., 1:]
                    .permute(0, 4, 1, 2, 3)
                    .to(probs.dtype)
                )
            else:
                grp_masks = (
                    F.one_hot(cls_tgt.clamp(0, num_classes - 1), num_classes=num_classes)[..., 1:]
                    .permute(0, 4, 1, 2, 3)
                    .to(probs.dtype)
                )
            y_onehot = (
                F.one_hot(cls_tgt.clamp(0, num_classes - 1), num_classes=num_classes)
                .permute(0, 4, 1, 2, 3)
                .to(probs.dtype)
            )
            # Strict interior core (at least 1 cell inside fg_mask and off internal composite contacts)
            eroded_fg = (1.0 - _dilate3d(1.0 - fg_mask, 1)).clamp_min(0.0)
            core_mask = eroded_fg * sub_mask if contact_vox is None else eroded_fg * (1.0 - contact_vox).clamp_min(0.0) * sub_mask

        # 1. Geophysical incompatibility (foreground + sign-exclusive d3 halo)
        incompat_vox = (probs * w_incompat_fg).sum(dim=1, keepdim=True)
        fg_w = fg_mask * w_z
        has_fg = fg_mask.flatten(1).sum(1) > 0
        l_inc_fg_b = (incompat_vox * fg_w).flatten(1).sum(1) / fg_w.flatten(1).sum(1).clamp_min(1.0)
        l_incompat_fg = torch.where(has_fg, l_inc_fg_b, torch.zeros_like(l_inc_fg_b)).mean()

        neg_end = 5 if num_classes >= 7 else 4
        p_neg = probs[:, 1:neg_end].sum(dim=1, keepdim=True)
        p_pos = probs[:, neg_end:].sum(dim=1, keepdim=True)
        bg_shell = (d3 - fg_mask).clamp_min(0.0) * sub_mask
        bg_pos_halo = bg_shell * pos_zone
        bg_neg_halo = bg_shell * neg_zone
        halo_incompat = p_neg * bg_pos_halo + p_pos * bg_neg_halo
        halo_w = (bg_pos_halo + bg_neg_halo) * w_z
        has_halo = halo_w.flatten(1).sum(1) > 0
        l_inc_h_b = (halo_incompat * w_z).flatten(1).sum(1) / halo_w.flatten(1).sum(1).clamp_min(1.0)
        l_incompat_halo = torch.where(has_halo, l_inc_h_b, torch.zeros_like(l_inc_h_b)).mean()
        l_incompat = 0.70 * l_incompat_fg + 0.30 * l_incompat_halo

        # 2. Within-unit lithology probability smoothness (strictly on same_lith_faces)
        dp_axes = (
            (probs[:, :, 1:, :, :] - probs[:, :, :-1, :, :]).abs().sum(dim=1, keepdim=True) * 0.5,
            (probs[:, :, :, 1:, :] - probs[:, :, :, :-1, :]).abs().sum(dim=1, keepdim=True) * 0.5,
            (probs[:, :, :, :, 1:] - probs[:, :, :, :, :-1]).abs().sum(dim=1, keepdim=True) * 0.5,
        )
        sm_num = sum((dp_a * sf * wz).flatten(1).sum(1) for dp_a, sf, wz in zip(dp_axes, same_lith_faces, wz_faces))
        sm_den = sum((sf * wz).flatten(1).sum(1) for sf, wz in zip(same_lith_faces, wz_faces))
        has_sf = sm_den > 0
        l_cls_smooth = torch.where(has_sf, sm_num / sm_den.clamp_min(1.0), torch.zeros_like(sm_num)).mean()

        # 3. Unit-level lithology match, within-unit variance, and strict-core Gini crispness
        m_units = grp_masks.shape[1]
        nvox = D * H * W
        grp_flat = grp_masks.reshape(b, m_units, nvox)
        cnt_u = grp_flat.sum(dim=2)                                 # (B, M)
        present_u = (cnt_u > 0).to(probs.dtype)
        inv_cnt = 1.0 / cnt_u.clamp_min(1.0)

        probs_flat = probs.reshape(b, num_classes, nvox)
        y_flat = y_onehot.reshape(b, num_classes, nvox)
        p_bar = torch.bmm(grp_flat, probs_flat.transpose(1, 2)) * inv_cnt.unsqueeze(-1)     # (B, M, K)
        y_bar = torch.bmm(grp_flat, y_flat.transpose(1, 2)) * inv_cnt.unsqueeze(-1)         # (B, M, K)

        unit_match_u = 0.5 * (p_bar - y_bar).abs().sum(dim=-1)                              # (B, M) in [0, 1]
        l_unit_match = ((unit_match_u * present_u).sum(dim=1) / present_u.sum(dim=1).clamp_min(1.0)).mean()

        # E[||p - p_bar||^2] = E[||p||^2] - ||p_bar||^2; allow true spread on graded units
        p2_vox = probs.pow(2).sum(dim=1).reshape(b, 1, nvox)
        mean_p2_u = torch.bmm(grp_flat, p2_vox.transpose(1, 2)).squeeze(-1) * inv_cnt       # (B, M)
        var_u = (mean_p2_u - p_bar.pow(2).sum(dim=-1)).clamp_min(0.0)
        true_spread_u = (1.0 - y_bar.pow(2).sum(dim=-1)).clamp_min(0.0)
        excess_var_u = F.relu(var_u - true_spread_u)
        l_unit_var = ((excess_var_u * present_u).sum(dim=1) / present_u.sum(dim=1).clamp_min(1.0)).mean()

        core_w = core_mask * w_z
        core_den = core_w.flatten(1).sum(1)
        has_core = core_den > 0
        # Penalize empty/nearly-empty core predictions (linear p_empty prevents vanishing gradient at p_0=1)
        # alongside foreground-only Gini crispness (zero at any confident non-empty lithology).
        p_empty = probs[:, 0:1]
        p_fg_sq = probs[:, 1:].pow(2).sum(dim=1, keepdim=True)
        core_void_crisp = (0.50 * p_empty + 0.50 * (1.0 - p_fg_sq)).clamp_min(0.0)
        l_core_crisp = torch.where(
            has_core, (core_void_crisp * core_w).flatten(1).sum(1) / core_den.clamp_min(1.0), torch.zeros_like(core_den)
        ).mean()

        l_unit_purity = 0.45 * l_unit_match + 0.20 * l_unit_var + 0.35 * l_core_crisp
        return 0.45 * l_incompat + 0.30 * l_cls_smooth + 0.25 * l_unit_purity

    def _lithology_loss(self, aux, m_true, fg_mask, d3, w_z, gap_mask, contact_vox=None, is_v6: bool = False):
        logits = aux["logits"].float()                              # (B, K, D, H, W)
        probs = aux["probs"].float()                                # (B, K, D, H, W)
        num_classes = logits.shape[1]
        sub_mask = aux.get("mask")
        if sub_mask is None:
            sub_mask = torch.ones_like(fg_mask)

        cls_tgt = self._lithology_class_targets(m_true, num_classes, is_v6=is_v6)

        ce = F.cross_entropy(logits, cls_tgt, reduction="none").unsqueeze(1)  # (B, 1, D, H, W)
        fg_w = fg_mask * w_z
        l_ce_fg_vox = ((ce * fg_w).flatten(1).sum(1) / fg_w.flatten(1).sum(1).clamp_min(1.0)).mean()
        cls_ce_list = []
        for c_idx in range(1, num_classes):
            cw = (cls_tgt == c_idx).float().unsqueeze(1) * w_z
            denom = cw.sum()
            if float(denom) > 0.0:
                cls_ce_list.append((ce * cw).sum() / denom)
        l_ce_fg_bal = (sum(cls_ce_list) / len(cls_ce_list)) if cls_ce_list else l_ce_fg_vox
        l_ce_fg = 0.50 * l_ce_fg_vox + 0.50 * l_ce_fg_bal

        bd_core = (d3 - fg_mask).clamp_min(0.0) * (1.0 + 4.0 * gap_mask)
        if contact_vox is not None:
            bd_core = bd_core + 3.0 * contact_vox
        bd_w = bd_core * sub_mask
        bg_far_w = (1.0 - d3).clamp_min(0.0) * sub_mask

        l_ce_bd = ((ce * bd_w).flatten(1).sum(1) / bd_w.flatten(1).sum(1).clamp_min(1.0)).mean()
        l_ce_far = ((ce * bg_far_w).flatten(1).sum(1) / bg_far_w.flatten(1).sum(1).clamp_min(1.0)).mean()
        l_ce = 0.50 * l_ce_fg + 0.35 * l_ce_bd + 0.15 * l_ce_far

        # Multi-class soft Dice (branchless GPU accumulation: zero .any() CPU syncs, exact same math)
        dice_sum = torch.zeros((), device=m_true.device, dtype=m_true.dtype)
        dice_cnt = torch.zeros((), device=m_true.device, dtype=m_true.dtype)
        absent_leak = torch.zeros(m_true.shape[0], device=m_true.device, dtype=m_true.dtype)
        for c_idx in range(1, num_classes):
            tgt_c = (cls_tgt == c_idx).float().unsqueeze(1)
            prob_c = probs[:, c_idx:c_idx + 1] * sub_mask
            present = tgt_c.flatten(1).sum(1) > 0
            present_f = present.to(m_true.dtype)
            p_cnt = present_f.sum()
            has_c = (p_cnt > 0).to(m_true.dtype)
            inter = (prob_c * tgt_c).flatten(1).sum(1)
            union = prob_c.flatten(1).sum(1) + tgt_c.flatten(1).sum(1)
            dc = 1.0 - (2.0 * inter + 1e-5) / (union + 1e-5)
            dice_sum = dice_sum + ((dc * present_f).sum() / p_cnt.clamp_min(1.0)) * has_c
            dice_cnt = dice_cnt + has_c
            absent_leak = absent_leak + torch.where(
                present, torch.zeros_like(absent_leak), prob_c.flatten(1).mean(1)
            )
        bg_shell = d3 * sub_mask
        bg_tgt = (1.0 - fg_mask) * bg_shell
        bg_prob = probs[:, 0:1] * bg_shell
        bg_inter = (bg_prob * bg_tgt).flatten(1).sum(1)
        bg_union = bg_prob.flatten(1).sum(1) + bg_tgt.flatten(1).sum(1)
        dice_sum = dice_sum + (1.0 - (2.0 * bg_inter + 1e-5) / (bg_union + 1e-5)).mean()
        dice_cnt = dice_cnt + 1.0
        l_dice_cls = dice_sum / dice_cnt.clamp_min(1.0)
        return 0.5 * l_ce + 0.5 * l_dice_cls + 0.25 * absent_leak.mean()

    def _unit_and_instance_iou_loss(self, pn, tn, fg_mask, d3, w_z, sub_mask, u_masks, u_d3, t_dil3):
        """Instance-balanced local-contrast IoU & per-unit 50%-isosurface IoU (scale-invariant & zero-at-exact)."""
        _, _, D, H, W = tn.shape
        kd = 9 if D >= 9 else (D if D % 2 == 1 else max(1, D - 1))
        kh = 9 if H >= 9 else (H if H % 2 == 1 else max(1, H - 1))
        kw = 9 if W >= 9 else (W if W % 2 == 1 else max(1, W - 1))
        with torch.no_grad():
            t_ref = torch.where(fg_mask > 0.5, tn.abs(), t_dil3).clamp_min(0.05)
            v_loc = F.avg_pool3d(
                fg_mask, kernel_size=(kd, kh, kw), stride=1, padding=(kd // 2, kh // 2, kw // 2)
            ).clamp_min(1e-3)
            w_vol = (1.0 / v_loc.sqrt()) * d3 * sub_mask * w_z
            t_loc = (tn / t_ref) * fg_mask
            t_abs_loc = t_loc.abs()
            u_zone = u_d3 * (1.0 - (fg_mask - u_masks)).clamp_min(0.0) * sub_mask
            u_vox = u_masks.flatten(2).sum(2)
            present_u = (u_vox > 0).to(pn.dtype)
            t0_sig = torch.sigmoid(pn.new_tensor(-5.0))
            t1_sig = torch.sigmoid(pn.new_tensor(5.0))
            inv_span = 1.0 / (t1_sig - t0_sig)
            a_true_1ch = ((torch.sigmoid(10.0 * (t_abs_loc - 0.5)) - t0_sig) * inv_span).clamp(0.0, 1.0) * fg_mask

        p_loc = (pn / t_ref) * d3 * sub_mask
        p_abs_loc = p_loc.abs()
        p_ali_fg = F.relu(p_loc * torch.sign(t_loc))
        inter_vox = torch.minimum(p_ali_fg, t_abs_loc)
        denom_vox = p_abs_loc + t_abs_loc

        inter_loc = (inter_vox * w_vol).flatten(1).sum(1)
        denom_loc = (denom_vox * w_vol).flatten(1).sum(1) + 1e-6
        l_inst_iou = (1.0 - (2.0 * inter_loc + 1e-6) / denom_loc).clamp_min(0.0).mean()

        p_eff = torch.where(fg_mask > 0.5, p_ali_fg, p_abs_loc)
        a_pred_1ch = ((torch.sigmoid(10.0 * (p_eff - 0.5)) - t0_sig) * inv_span).clamp(0.0, 1.0) * d3 * sub_mask
        iso_inter_vox = torch.minimum(a_pred_1ch, a_true_1ch)
        iso_union_vox = torch.maximum(a_pred_1ch, a_true_1ch)

        u_inter = (inter_vox * u_masks).flatten(2).sum(2)
        u_denom = (denom_vox * u_zone).flatten(2).sum(2) + 1e-6
        u_tan = (1.0 - (2.0 * u_inter + 1e-6) / u_denom).clamp_min(0.0)

        iso_inter = (iso_inter_vox * u_masks).flatten(2).sum(2)
        iso_union = (iso_union_vox * u_zone).flatten(2).sum(2) + 1e-6
        u_iso = (1.0 - (iso_inter + 1e-6) / iso_union).clamp_min(0.0)

        u_comb = (0.5 * u_tan + 0.5 * u_iso) * present_u
        l_unit_iou = (u_comb.sum(1) / present_u.sum(1).clamp_min(1.0)).mean()
        return 0.50 * l_inst_iou + 0.50 * l_unit_iou

    def _unit_and_instance_iou_loss_v6(self, pn, tn, fg_mask, d3, w_z, sub_mask,
                                       u_masks, u_d3, t_dil3, unit_id=None,
                                       symmetric: bool = False, pre_unit_masks=None, pre_unit_d3=None,
                                       extent_norm_v12: bool = False):
        """Unit_id-aware Tversky / symmetric Dice + smooth unit support IoU (fast contiguous bmm).

        When ``extent_norm_v12=True``, every geological unit ``u`` is normalized strictly by its
        own voxel extent ``|T_u|`` (including a proportional share of far background FP) so a
        10-voxel error on a 100-voxel body costs ~9x more than a 10-voxel error on a 1000-voxel
        body, and large bodies produce cleanly normalized ``[0, 1]`` IoU regardless of volume.
        """
        _, _, D, H, W = tn.shape
        kd = 9 if D >= 9 else (D if D % 2 == 1 else max(1, D - 1))
        kh = 9 if H >= 9 else (H if H % 2 == 1 else max(1, H - 1))
        kw = 9 if W >= 9 else (W if W % 2 == 1 else max(1, W - 1))
        if extent_norm_v12:
            alpha, beta = 0.42, 0.58  # gentle FN-aware Tversky for thin sheets / multi-aspect
            iso_alpha, iso_beta = 1.0, 1.0  # exact Jaccard IoU (TP / (TP + FP + FN))
            sig_slope = 8.0
        else:
            alpha, beta = (0.5, 0.5) if symmetric else (self.tversky_alpha, self.tversky_beta)
            iso_alpha, iso_beta = (1.0, 1.0) if symmetric else (alpha, beta)
            sig_slope = 8.0 if symmetric else 6.0
        with torch.no_grad():
            bg_ref = (
                (tn.abs() * fg_mask).flatten(1).sum(1) / fg_mask.flatten(1).sum(1).clamp_min(1.0)
            ).view(-1, 1, 1, 1, 1)
            t_ref_full = torch.where(
                fg_mask > 0.5, tn.abs(), torch.where(d3 > 0.5, t_dil3, bg_ref)
            ).clamp_min(0.05)
            v_loc = F.avg_pool3d(
                fg_mask, kernel_size=(kd, kh, kw), stride=1, padding=(kd // 2, kh // 2, kw // 2)
            ).clamp_min(1e-3)
            w_bg_far = (d3 + 0.20 * (1.0 - d3)) * sub_mask
            w_vol = (1.0 / v_loc.sqrt()) * w_bg_far * w_z
            t_loc = (tn / t_ref_full) * fg_mask
            t_abs_loc = t_loc.abs()
            t0_sig = torch.sigmoid(pn.new_tensor(-0.5 * sig_slope))
            t1_sig = torch.sigmoid(pn.new_tensor(0.5 * sig_slope))
            inv_span = 1.0 / (t1_sig - t0_sig)
            u_true = t_abs_loc.clamp(0.0, 1.0)
            a_true_1ch = (
                0.85 * ((torch.sigmoid(sig_slope * (u_true - 0.5)) - t0_sig) * inv_span) + 0.15 * u_true
            ).clamp(0.0, 1.0) * fg_mask

            if pre_unit_masks is not None:
                grp_masks = pre_unit_masks
                grp_d3 = pre_unit_d3 if pre_unit_d3 is not None else _dilate3d(_dilate3d(grp_masks, 2), 1)
            elif unit_id is not None and int(unit_id.amax().item()) > 0:
                uid_3d = unit_id[:, 0].long()
                max_u = min(16, int(uid_3d.amax().item()))
                grp_masks = (
                    F.one_hot(uid_3d.clamp(0, max_u), num_classes=max_u + 1)[..., 1:]
                    .permute(0, 4, 1, 2, 3)
                    .to(pn.dtype)
                )
                grp_d3 = _dilate3d(_dilate3d(grp_masks, 2), 1)
            else:
                grp_masks = u_masks
                grp_d3 = u_d3
            grp_zone = grp_d3 * (1.0 - (fg_mask - grp_masks)).clamp_min(0.0) * sub_mask
            present_u = (grp_masks.flatten(2).sum(2) > 0).to(pn.dtype)
            if extent_norm_v12:
                from v12.losses import augment_unit_zones_with_far_bg
                grp_zone = augment_unit_zones_with_far_bg(grp_zone, d3, sub_mask, present_u)
            gm_w = (grp_masks * w_z).flatten(2)
            gz_w = (grp_zone * w_z).flatten(2)

        p_loc = (pn / t_ref_full) * sub_mask
        p_abs_loc = p_loc.abs()
        p_ali_fg = F.relu(p_loc * torch.sign(t_loc))
        tp_vox = torch.minimum(p_ali_fg, t_abs_loc)
        fp_vox = F.relu(p_abs_loc - t_abs_loc)
        fn_vox = F.relu(t_abs_loc - p_ali_fg)

        tp_loc = (tp_vox * w_vol).flatten(1).sum(1)
        fp_loc = (fp_vox * w_vol).flatten(1).sum(1)
        fn_loc = (fn_vox * w_vol).flatten(1).sum(1)
        l_inst_tversky = (1.0 - (tp_loc + 1e-6) / (tp_loc + alpha * fp_loc + beta * fn_loc + 1e-6)).clamp_min(0.0).mean()

        p_eff = torch.where(fg_mask > 0.5, p_ali_fg, p_abs_loc)
        u_pred = p_eff.clamp(0.0, 1.0)
        a_pred_1ch = (
            0.85 * ((torch.sigmoid(sig_slope * (u_pred - 0.5)) - t0_sig) * inv_span) + 0.15 * u_pred
        ).clamp(0.0, 1.0) * w_bg_far
        iso_tp_vox = torch.minimum(a_pred_1ch, a_true_1ch)
        iso_fp_vox = F.relu(a_pred_1ch - a_true_1ch)
        iso_fn_vox = F.relu(a_true_1ch - a_pred_1ch)

        b_sz = pn.shape[0]
        fg4 = torch.cat([
            tp_vox.reshape(b_sz, -1, 1),
            fn_vox.reshape(b_sz, -1, 1),
            iso_tp_vox.reshape(b_sz, -1, 1),
            iso_fn_vox.reshape(b_sz, -1, 1),
        ], dim=2)
        fp2 = torch.cat([
            fp_vox.reshape(b_sz, -1, 1),
            iso_fp_vox.reshape(b_sz, -1, 1),
        ], dim=2)
        u_fg4 = torch.bmm(gm_w, fg4)
        u_fp2 = torch.bmm(gz_w, fp2)
        u_tp, u_fn, iso_tp, iso_fn = u_fg4[:, :, 0], u_fg4[:, :, 1], u_fg4[:, :, 2], u_fg4[:, :, 3]
        u_fp, iso_fp = u_fp2[:, :, 0], u_fp2[:, :, 1]
        u_tver = (1.0 - (u_tp + 1e-6) / (u_tp + alpha * u_fp + beta * u_fn + 1e-6)).clamp_min(0.0)
        u_iso = (1.0 - (iso_tp + 1e-6) / (iso_tp + iso_alpha * iso_fp + iso_beta * iso_fn + 1e-6)).clamp_min(0.0)

        if extent_norm_v12:
            from v12.losses import combine_extent_normalized_unit_iou
            return combine_extent_normalized_unit_iou(u_tver, u_iso, present_u)
        u_comb = (0.5 * u_tver + 0.5 * u_iso) * present_u
        l_unit_iou = (u_comb.sum(1) / present_u.sum(1).clamp_min(1.0)).mean()
        return 0.45 * l_inst_tversky + 0.55 * l_unit_iou

    @torch.no_grad()
    def _compute_depth_weight(self, m_true, sub_mask, aux, z_obs, is_v6: bool):
        D = m_true.shape[2]
        if is_v6:
            z_top = torch.arange(D, device=m_true.device, dtype=m_true.dtype).view(1, 1, D, 1, 1) / float(D)
            if aux is not None and "terr" in aux:
                terr_n = aux["terr"].float().to(m_true.device)
                if terr_n.dim() == 4:
                    terr_n = terr_n.unsqueeze(2)
                clr_n = aux["clr"].float().to(m_true.device) if "clr" in aux else torch.zeros_like(terr_n)
                if clr_n.dim() == 4:
                    clr_n = clr_n.unsqueeze(2)
            elif aux is not None and "mask" in aux:
                terr_n = (1.0 - sub_mask).sum(dim=2, keepdim=True) / float(D)
                clr_n = torch.zeros_like(terr_n)
            else:
                terr_n = (z_obs[:, None, None].clamp_min(0.0) / float(D * 50.0)).clamp(0.0, 0.5) if z_obs is not None else torch.zeros_like(z_top)
                clr_n = torch.zeros_like(terr_n)
            d_sub = (z_top - terr_n).clamp_min(0.0) / (1.0 - terr_n).clamp_min(0.25)
            clr_fac = 1.0 + 0.35 * (clr_n / (clr_n + 1.0))
            return (1.0 + max(self.depth_boost, 1.0) * d_sub * clr_fac).clamp(1.0, 3.0)
        z_rel = torch.linspace(0.0, 1.0, D, device=m_true.device, dtype=m_true.dtype).view(1, 1, D, 1, 1)
        return 1.0 + self.depth_boost * z_rel

    @torch.no_grad()
    def _build_truth_geometry_cache(
        self, tn, fg_mask, sub_mask, fg_w, unit_id,
        is_v6: bool, use_unit_id_v9_2: bool, max_unit_id: int | None, want_edt: bool,
    ) -> dict:
        pos_mask = (tn > 0).float()
        neg_mask = (tn < 0).float()
        hi_neg = ((tn <= -0.5) & (tn < 0)).float()
        lo_neg = ((tn > -0.5) & (tn < 0)).float()
        hi_pos = (tn >= 0.5).float()
        lo_pos = ((tn > 0) & (tn < 0.5)).float()
        u_masks = torch.cat([hi_neg, lo_neg, hi_pos, lo_pos], dim=1)

        # Fused multi-channel Chebyshev dilations: r=1 (all 8 channels), then chained +2 (r=3) and +4 (r=7)
        m_stack = torch.cat([fg_mask, pos_mask, neg_mask, u_masks, tn.abs()], dim=1)
        d1_all = _dilate3d(m_stack, 1)
        d3_all = _dilate3d(d1_all, 2)
        d7_sub = _dilate3d(d3_all[:, :3], 4)

        d1, d3, d7 = d1_all[:, 0:1], d3_all[:, 0:1], d7_sub[:, 0:1]
        d3_pos_m = d3_all[:, 1:2] * sub_mask
        d3_neg_m = d3_all[:, 2:3] * sub_mask
        pos_prox = d1_all[:, 1:2] + d3_all[:, 1:2] + d7_sub[:, 1:2]
        neg_prox = d1_all[:, 2:3] + d3_all[:, 2:3] + d7_sub[:, 2:3]
        band_d1 = (d1_all[:, 3:4], d1_all[:, 4:5], d1_all[:, 5:6], d1_all[:, 6:7])
        band_d3 = d3_all[:, 3:7]
        t_dil3 = d3_all[:, 7:8]

        u_id_masks = u_id_d2 = u_id_d3 = None
        u_fg_w = u_fg_den = u_zone_m = u_present = u_present_sum = None
        if (is_v6 or use_unit_id_v9_2) and unit_id is not None:
            uid_3d = unit_id[:, 0].long()
            max_u = min(16, int(max_unit_id)) if max_unit_id is not None else min(16, int(uid_3d.amax().item()))
            if max_u > 0:
                u_id_masks = (
                    F.one_hot(uid_3d.clamp(0, max_u), num_classes=max_u + 1)[..., 1:]
                    .permute(0, 4, 1, 2, 3)
                    .to(tn.dtype)
                )
                u_id_d2 = _dilate3d(u_id_masks, 2)
                u_id_d3 = _dilate3d(u_id_d2, 1)
                if use_unit_id_v9_2 and u_id_masks.shape[1] >= 2:
                    u_present = (u_id_masks.flatten(2).sum(2) > 0).to(tn.dtype)
                    u_present_sum = u_present.sum(dim=1).clamp_min(1.0)
                    u_fg_w = (u_id_masks * fg_w).flatten(2)
                    u_fg_den = u_fg_w.sum(dim=2).clamp_min(24.0)
                    u_zone_m = (u_id_d3 * (1.0 - (fg_mask - u_id_masks)).clamp_min(0.0) * sub_mask).flatten(2)

        gap_mask = _gap_saddle_mask(fg_mask, max_gap=3)
        if use_unit_id_v9_2 and u_id_d2 is not None and u_id_d2.shape[1] >= 2:
            multi_unit_gap = (u_id_d2.sum(dim=1, keepdim=True) >= 1.5).to(tn.dtype) * (1.0 - fg_mask)
            gap_mask = torch.maximum(gap_mask, multi_unit_gap)
        contact_vox = _internal_unit_contact_mask(tn, fg_mask, unit_id=unit_id)
        edt_tgt = _interior_edt_proxy(fg_mask, steps=4, contact_mask=contact_vox) if want_edt else None
        w_dist = (1.0 + 1.5 * (1.0 - fg_mask) + 1.5 * (1.0 - d1)
                  + 2.0 * (1.0 - d3) + 4.0 * (1.0 - d7) + 6.0 * gap_mask)

        only_pos = (neg_mask.amax(dim=(1, 2, 3, 4), keepdim=True) == 0).float()
        only_neg = (pos_mask.amax(dim=(1, 2, 3, 4), keepdim=True) == 0).float()
        pos_zone = (((pos_prox > neg_prox).float() + only_pos).clamp_max(1.0)) * (tn >= 0).float()
        neg_zone = (((neg_prox > pos_prox).float() + only_neg).clamp_max(1.0)) * (tn <= 0).float()
        return {
            "pos_mask": pos_mask, "neg_mask": neg_mask,
            "u_masks": u_masks, "d1": d1, "d3": d3, "d7": d7,
            "d3_pos_m": d3_pos_m, "d3_neg_m": d3_neg_m,
            "pos_prox": pos_prox, "neg_prox": neg_prox,
            "band_d1": band_d1, "band_d3": band_d3, "t_dil3": t_dil3,
            "u_id_masks": u_id_masks, "u_id_d2": u_id_d2, "u_id_d3": u_id_d3,
            "u_fg_w": u_fg_w, "u_fg_den": u_fg_den, "u_zone_m": u_zone_m,
            "u_present": u_present, "u_present_sum": u_present_sum,
            "gap_mask": gap_mask, "contact_vox": contact_vox, "edt_tgt": edt_tgt,
            "w_dist": w_dist, "pos_zone": pos_zone, "neg_zone": neg_zone,
        }

    @staticmethod
    def _repeat_truth_cache(tc: dict, k: int) -> dict:
        if k == 1:
            return tc
        out = {}
        for key, val in tc.items():
            if val is None:
                out[key] = None
            elif isinstance(val, tuple):
                out[key] = tuple(t.repeat_interleave(k, dim=0) for t in val)
            else:
                out[key] = val.repeat_interleave(k, dim=0)
        return out

    def forward(self, m_pred, m_true, d_clean=None, z_obs=None, aux=None, unit_id=None,
                pointwise_scale: float = 1.0, member_target_scale: float = 1.0,
                max_unit_id: int | None = None, stats_as_tensors: bool = False,
                ftg_clean=None, z_obs_ftg=None, _truth_cache: dict | None = None):
        force_v3_loss = bool(aux is not None and aux.get("use_v3_loss", False))
        is_v13 = bool(aux is not None and aux.get("is_v13", False))
        is_v12 = bool(aux is not None and (aux.get("is_v12", False) or is_v13))
        is_v11 = bool(aux is not None and (aux.get("is_v11", False) or is_v12))
        is_v9_2 = bool(aux is not None and aux.get("is_v9_2", False))
        is_v9 = bool(aux is not None and aux.get("is_v9", False))
        is_v7 = bool(aux is not None and aux.get("is_v7", False))
        is_v6 = False if (force_v3_loss or is_v9) else bool(
            self.use_v6_losses
            or unit_id is not None
            or is_v7
            or (aux is not None and (aux.get("is_v6", False) or "rho_init" in aux))
        )
        use_unit_id_v9_2 = bool(is_v9_2 and (not force_v3_loss))
        m_pred = m_pred.float()
        m_true = m_true.float()
        if d_clean is not None:
            d_clean = d_clean.float()
        if z_obs is not None:
            z_obs = z_obs.float()
        a = m_true.abs().amax(dim=(1, 2, 3, 4), keepdim=True).clamp_min(0.05)
        pn, tn = m_pred / a, m_true / a
        fg_mask = (m_true != 0).float()
        sub_mask = aux.get("mask") if aux is not None else None
        if sub_mask is None:
            sub_mask = torch.ones_like(fg_mask)

        w_z = self._compute_depth_weight(m_true, sub_mask, aux, z_obs, is_v6)

        # Per-voxel local contrast normalisation (symmetric core accuracy + mild spiky-overshoot guard)
        t_loc = tn.abs().clamp_min(0.05)
        e_loc = (pn - tn).abs() / t_loc
        overshoot = F.relu(pn.abs() - tn.abs()) / t_loc
        fg_w = fg_mask * w_z
        fg_cnt = fg_w.flatten(1).sum(1).clamp_min(1.0)
        err = (e_loc + 0.35 * e_loc ** 2) if is_v6 else (e_loc + 0.35 * e_loc ** 2 + 0.20 * overshoot)
        l_fg = ((err * fg_w).flatten(1).sum(1) / fg_cnt).mean()

        if _truth_cache is None:
            tc = self._build_truth_geometry_cache(
                tn, fg_mask, sub_mask, fg_w, unit_id,
                is_v6, use_unit_id_v9_2, max_unit_id,
                want_edt=(aux is not None and "edt" in aux),
            )
        else:
            tc = _truth_cache
        pos_mask, neg_mask = tc["pos_mask"], tc["neg_mask"]
        u_masks = tc["u_masks"]
        hi_neg, lo_neg, hi_pos, lo_pos = u_masks[:, 0:1], u_masks[:, 1:2], u_masks[:, 2:3], u_masks[:, 3:4]
        d1, d3, d7 = tc["d1"], tc["d3"], tc["d7"]
        d3_pos_m, d3_neg_m = tc["d3_pos_m"], tc["d3_neg_m"]
        pos_prox, neg_prox = tc["pos_prox"], tc["neg_prox"]
        band_d1, band_d3, t_dil3 = tc["band_d1"], tc["band_d3"], tc["t_dil3"]
        u_id_masks, u_id_d2, u_id_d3 = tc["u_id_masks"], tc["u_id_d2"], tc["u_id_d3"]
        u_fg_w, u_fg_den, u_zone_m = tc["u_fg_w"], tc["u_fg_den"], tc["u_zone_m"]
        u_present, u_present_sum = tc["u_present"], tc["u_present_sum"]
        gap_mask, contact_vox = tc["gap_mask"], tc["contact_vox"]
        edt_tgt = tc["edt_tgt"] if (aux is not None and "edt" in aux) else None
        w_dist, pos_zone, neg_zone = tc["w_dist"], tc["pos_zone"], tc["neg_zone"]

        opp_mag = F.relu(-pn) * pos_zone + F.relu(pn) * neg_zone
        opp_prox_w = 1.0 + pos_prox * pos_zone + neg_prox * neg_zone
        sum_l1 = pn.abs().flatten(1).sum(1) + tn.abs().flatten(1).sum(1) + 1e-6
        l_halo = (self.halo_boost * (opp_mag * opp_prox_w).flatten(1).sum(1) / sum_l1).mean()

        w_tot = w_dist + self.halo_boost * (opp_mag > 0).float()
        diff_l1 = ((pn - tn).abs() * w_tot).flatten(1).sum(1)
        l_rel_l1 = (diff_l1 / sum_l1).mean()
        if u_fg_w is not None:
            b_sz = pn.shape[0]
            u_fg_num = torch.bmm(u_fg_w, err.reshape(b_sz, -1, 1)).squeeze(-1)
            l_fg_unit = (((u_fg_num / u_fg_den) * u_present).sum(dim=1) / u_present_sum).mean()
            l_fg = 0.50 * l_fg + 0.50 * l_fg_unit

            rel_3 = torch.cat([
                ((pn - tn).abs() * w_tot).reshape(b_sz, -1, 1),
                pn.abs().reshape(b_sz, -1, 1),
                tn.abs().reshape(b_sz, -1, 1),
            ], dim=2)
            u_rel3 = torch.bmm(u_zone_m, rel_3)
            u_rel_l1 = (u_rel3[:, :, 0] / (u_rel3[:, :, 1] + u_rel3[:, :, 2] + 1e-6)) * u_present
            l_rel_l1 = 0.50 * l_rel_l1 + 0.50 * (u_rel_l1.sum(dim=1) / u_present_sum).mean()

        # Signed L1-IoU (Tanimoto) loss + per-instance / per-unit 50%-contrast IoU
        p_aligned = F.relu(pn * torch.sign(tn))
        inter = torch.minimum(p_aligned, tn.abs()).flatten(1).sum(1)
        l_dice = (1.0 - (2.0 * inter + 1e-6) / sum_l1).clamp_min(0.0).mean()
        if is_v6 or use_unit_id_v9_2:
            l_unit_inst_iou = self._unit_and_instance_iou_loss_v6(
                pn, tn, fg_mask, d3, w_z, sub_mask, u_masks, band_d3, t_dil3,
                unit_id=unit_id, symmetric=use_unit_id_v9_2,
                pre_unit_masks=u_id_masks, pre_unit_d3=u_id_d3,
                extent_norm_v12=is_v12,
            )
        else:
            l_unit_inst_iou = self._unit_and_instance_iou_loss(
                pn, tn, fg_mask, d3, w_z, sub_mask, u_masks, band_d3, t_dil3
            )
        l_iou_comb = (0.20 * l_dice + 0.80 * l_unit_inst_iou) if is_v12 else (0.45 * l_dice + 0.55 * l_unit_inst_iou)

        # Fixed-denominator 3D face-jump loss + local-contrast contact sharpness + interior body flatness
        dp, dt = _grad3d(pn), _grad3d(tn)
        wz_faces = (
            0.5 * (w_z[:, :, 1:, :, :] + w_z[:, :, :-1, :, :]),
            0.5 * (w_z[:, :, :, 1:, :] + w_z[:, :, :, :-1, :]) if w_z.shape[3] > 1 else w_z,
            0.5 * (w_z[:, :, :, :, 1:] + w_z[:, :, :, :, :-1]) if w_z.shape[4] > 1 else w_z,
        )
        fg_pairs = (
            (fg_mask[:, :, 1:, :, :] > 0) & (fg_mask[:, :, :-1, :, :] > 0),
            (fg_mask[:, :, :, 1:, :] > 0) & (fg_mask[:, :, :, :-1, :] > 0),
            (fg_mask[:, :, :, :, 1:] > 0) & (fg_mask[:, :, :, :, :-1] > 0),
        )
        g_diff = sum(((p - t).abs() * wz).flatten(1).sum(1) for p, t, wz in zip(dp, dt, wz_faces))
        g_true = sum((t.abs() * wz).flatten(1).sum(1) for t, wz in zip(dt, wz_faces)) + 1e-4
        if is_v6 or use_unit_id_v9_2:
            if unit_id is not None:
                uid = unit_id.long()
                uid_pairs = (
                    (uid[:, :, 1:, :, :], uid[:, :, :-1, :, :]),
                    (uid[:, :, :, 1:, :], uid[:, :, :, :-1, :]),
                    (uid[:, :, :, :, 1:], uid[:, :, :, :, :-1]),
                )
                contact_faces = tuple((ua != ub) & ((ua > 0) | (ub > 0)) for ua, ub in uid_pairs)
                same_faces = tuple((ua > 0) & (ua == ub) for ua, ub in uid_pairs)
            else:
                contact_faces = tuple(t.abs() > 0.02 for t in dt)
                same_faces = tuple((t.abs() <= 0.02) & fg_p for t, fg_p in zip(dt, fg_pairs))
            c_err = sum(((p - t).abs() * cf.float() * wz).flatten(1).sum(1)
                        for p, t, cf, wz in zip(dp, dt, contact_faces, wz_faces))
            c_err_loc = sum((((p - t).abs() / t.abs().clamp_min(0.12)) * cf.float() * wz).flatten(1).sum(1)
                            for p, t, cf, wz in zip(dp, dt, contact_faces, wz_faces))
            c_cnt = sum((cf.float() * wz).flatten(1).sum(1) for cf, wz in zip(contact_faces, wz_faces)).clamp_min(1.0)
            c_term = 0.5 * (c_err / c_cnt) + 0.5 * (c_err_loc / c_cnt)
            # Continuous interior residual: handles both piecewise-constant units and smooth graded halos
            int_err = sum(((p - t).abs() * sf.float() * wz).flatten(1).sum(1)
                          for p, t, sf, wz in zip(dp, dt, same_faces, wz_faces))
            int_cnt = sum((sf.float() * wz).flatten(1).sum(1) for sf, wz in zip(same_faces, wz_faces)).clamp_min(1.0)
        else:
            c_err = sum(((p - t).abs() * (t != 0).float() * wz).flatten(1).sum(1) for p, t, wz in zip(dp, dt, wz_faces))
            c_err_loc = sum((((p - t).abs() / t.abs().clamp_min(0.05)) * (t != 0).float() * wz).flatten(1).sum(1)
                            for p, t, wz in zip(dp, dt, wz_faces))
            c_cnt = sum(((t != 0).float() * wz).flatten(1).sum(1) for t, wz in zip(dt, wz_faces)).clamp_min(1.0)
            c_term = 0.5 * (c_err / c_cnt) + 0.5 * (c_err_loc / c_cnt)
            int_err = sum((p.abs() * ((t == 0) & fg_p).float() * wz).flatten(1).sum(1)
                          for p, t, fg_p, wz in zip(dp, dt, fg_pairs, wz_faces))
            int_cnt = sum((((t == 0) & fg_p).float() * wz).flatten(1).sum(1)
                          for t, fg_p, wz in zip(dt, fg_pairs, wz_faces)).clamp_min(1.0)
        l_grad = 0.40 * (g_diff / g_true).mean() + 0.35 * c_term.mean() + 0.25 * (int_err / int_cnt).mean()
        if u_fg_w is not None:
            b_sz = pn.shape[0]
            ez, ex, ey = ((p - t).abs() * wz for p, t, wz in zip(dp, dt, wz_faces))
            tz, tx, ty = (t.abs() * wz for t, wz in zip(dt, wz_faces))
            g_err_vox = (
                0.5 * (F.pad(ez, (0, 0, 0, 0, 1, 0)) + F.pad(ez, (0, 0, 0, 0, 0, 1)))
                + 0.5 * (F.pad(ex, (0, 0, 1, 0, 0, 0)) + F.pad(ex, (0, 0, 0, 1, 0, 0)))
                + 0.5 * (F.pad(ey, (1, 0, 0, 0, 0, 0)) + F.pad(ey, (0, 1, 0, 0, 0, 0)))
            )
            with torch.no_grad():
                g_true_vox = (
                    0.5 * (F.pad(tz, (0, 0, 0, 0, 1, 0)) + F.pad(tz, (0, 0, 0, 0, 0, 1)))
                    + 0.5 * (F.pad(tx, (0, 0, 1, 0, 0, 0)) + F.pad(tx, (0, 0, 0, 1, 0, 0)))
                    + 0.5 * (F.pad(ty, (1, 0, 0, 0, 0, 0)) + F.pad(ty, (0, 1, 0, 0, 0, 0)))
                )
                u_gt = torch.bmm(u_id_masks.flatten(2), g_true_vox.reshape(b_sz, -1, 1)).squeeze(-1).clamp_min(1.0)
            u_ge = torch.bmm(u_id_masks.flatten(2), g_err_vox.reshape(b_sz, -1, 1)).squeeze(-1)
            l_grad_unit = (((u_ge / u_gt) * u_present).sum(dim=1) / u_present_sum).mean()
            l_grad = 0.50 * l_grad + 0.50 * l_grad_unit

        # Multi-band mass conservation (branchless GPU accumulation: zero .any() CPU syncs)
        band_sum = torch.zeros((), device=m_pred.device, dtype=pn.dtype)
        band_cnt = torch.zeros((), device=m_pred.device, dtype=pn.dtype)
        t_sgn_band = torch.where(tn < 0, -torch.ones_like(tn), torch.ones_like(tn))
        for bm, bm_d1 in zip((hi_neg, lo_neg, hi_pos, lo_pos), band_d1):
            has_b = bm.flatten(1).sum(1) > 0
            has_b_any = has_b.any().to(pn.dtype)
            b_zone = bm_d1 * (1.0 - (fg_mask - bm)).clamp_min(0.0)
            m_true_b = (tn.abs() * bm).flatten(1).sum(1)
            m_pred_core = (F.relu(pn * t_sgn_band) * bm).flatten(1).sum(1)
            m_pred_zone = (F.relu(pn * t_sgn_band) * b_zone).flatten(1).sum(1)
            core_rel = (m_pred_core - m_true_b).abs() / m_true_b.clamp_min(1e-6)
            zone_rel = (m_pred_zone - m_true_b).abs() / m_true_b.clamp_min(1e-6)
            b_mean = torch.where(has_b, 0.65 * core_rel + 0.35 * zone_rel, torch.zeros_like(m_true_b)).mean()
            band_sum = band_sum + b_mean * has_b_any
            band_cnt = band_cnt + has_b_any
        l_band = band_sum / band_cnt.clamp_min(1.0)

        # Foreground amplitude consistency (prevents systematic underestimation in large bodies)
        l_amp_cons = torch.zeros((), device=m_pred.device, dtype=m_pred.dtype)
        if self.lambda_amp > 0:
            t_sgn = torch.where(tn < 0, -torch.ones_like(tn), torch.ones_like(tn))
            fg_m = fg_mask * w_z
            fg_sum = fg_m.flatten(1).sum(1).clamp_min(1.0)
            p_mean = (F.relu(pn * t_sgn) * fg_m).flatten(1).sum(1) / fg_sum
            t_mean = (tn.abs() * fg_m).flatten(1).sum(1) / fg_sum
            has_fg = fg_mask.flatten(1).sum(1) > 0
            w_core = tn.abs() * fg_mask
            w_core_sum = w_core.flatten(1).sum(1).clamp_min(1e-6)
            p_core = (F.relu(pn * t_sgn) * w_core).flatten(1).sum(1) / w_core_sum
            t_core = (tn.abs() * w_core).flatten(1).sum(1) / w_core_sum
            amp_err = 0.5 * (
                (p_mean - t_mean).abs() / t_mean.clamp_min(1e-6)
                + (p_core - t_core).abs() / t_core.clamp_min(1e-6)
            )
            l_amp_cons = torch.where(has_fg, amp_err, torch.zeros_like(amp_err)).mean()
            if u_fg_w is not None:
                b_sz = pn.shape[0]
                amp_2 = torch.cat([
                    (F.relu(pn * t_sgn) * fg_m).reshape(b_sz, -1, 1),
                    (tn.abs() * fg_m).reshape(b_sz, -1, 1),
                ], dim=2)
                u_amp2 = torch.bmm(u_id_masks.flatten(2), amp_2)
                u_amp_err = ((u_amp2[:, :, 0] - u_amp2[:, :, 1]).abs() / u_amp2[:, :, 1].clamp_min(1e-6)) * u_present
                l_amp_unit = (u_amp_err.sum(dim=1) / u_present_sum).mean()
                l_amp_cons = 0.50 * l_amp_cons + 0.50 * l_amp_unit

        # Zhdanov Minimum Gradient Support consistency (wired via lambda_ms)
        l_mgs = torch.zeros((), device=m_pred.device)
        if self.lambda_ms > 0:
            mgs_p = self.zhdanov.minimum_gradient_support(pn, self.e_rel)
            mgs_t = self.zhdanov.minimum_gradient_support(tn, self.e_rel)
            l_mgs = self.lambda_ms * (mgs_p - mgs_t).abs()

        eff_lambda_amp = (
            max(float(self.lambda_amp), 0.32 if is_v12 else 0.20)
            if is_v6 and self.lambda_amp > 0
            else float(self.lambda_amp)
        )
        pw_s = float(pointwise_scale)
        mt_s = float(member_target_scale)
        if is_v12:
            from v12.losses import combine_v12_supervision_loss
            l_sup = combine_v12_supervision_loss(
                l_fg, l_rel_l1, l_iou_comb, l_grad, l_band, l_amp_cons,
                l_halo, l_mgs, eff_lambda_amp, pw_s, mt_s,
            )
        else:
            l_sup = (mt_s * (0.23 * (pw_s * (l_fg + l_rel_l1) + l_iou_comb + l_grad) + 0.12 * l_band
                             + eff_lambda_amp * l_amp_cons)
                     + l_halo + l_mgs)

        l_cls = torch.zeros((), device=m_pred.device)
        if aux is not None and "logits" in aux and self.lambda_cls > 0:
            l_cls = self._lithology_loss(
                aux, m_true, fg_mask, d3, w_z, gap_mask, contact_vox=contact_vox, is_v6=is_v6
            )

        l_edt = torch.zeros((), device=m_pred.device)
        if edt_tgt is not None:
            edt_mask = d3 * sub_mask * (1.0 + 3.0 * gap_mask + 3.0 * contact_vox)
            edt_err = F.smooth_l1_loss(aux["edt"], edt_tgt, reduction="none", beta=0.15)
            l_edt = 0.25 * ((edt_err * edt_mask).flatten(1).sum(1) / edt_mask.flatten(1).sum(1).clamp_min(1.0)).mean()

        l_coarse = torch.zeros((), device=m_pred.device)
        if aux is not None and "coarse_pred" in aux and self.lambda_coarse > 0:
            ctn = F.avg_pool3d(m_true, 2) / a
            def _coarse_term(c_raw):
                cpn = c_raw.float() / a
                csum = cpn.abs().flatten(1).sum(1) + ctn.abs().flatten(1).sum(1) + 1e-6
                c_l1 = F.smooth_l1_loss(cpn, ctn, reduction="none", beta=0.01).flatten(1).sum(1) / csum
                c_ali = F.relu(cpn * torch.sign(ctn))
                c_int = torch.minimum(c_ali, ctn.abs()).flatten(1).sum(1)
                c_iou = (1.0 - (2.0 * c_int + 1e-6) / csum).clamp_min(0.0)
                return (0.5 * c_l1 + 0.5 * c_iou).mean()

            l_coarse = _coarse_term(aux["coarse_pred"])
            if is_v11 and "coarse_pred_init" in aux:
                l_coarse = 0.70 * l_coarse + 0.30 * _coarse_term(aux["coarse_pred_init"])

        l_tier = torch.zeros((), device=m_pred.device, dtype=m_pred.dtype)
        if aux is not None and "tier_preds" in aux and self.lambda_tier > 0:
            tier_preds = aux["tier_preds"]
            if isinstance(tier_preds, (tuple, list)) and len(tier_preds) == 3:
                nz_tot = m_true.shape[2]
                d0 = max(1, nz_tot // 4)
                n1_fine = (nz_tot - d0) // 2
                fine_slices = (
                    m_true[:, :, :d0],
                    m_true[:, :, d0:d0 + n1_fine],
                    m_true[:, :, d0 + n1_fine:],
                )
                tier_weights = (0.45, 0.35, 0.20)
                tier_terms = []
                for tp_raw, tf_slice, tw in zip(tier_preds, fine_slices, tier_weights):
                    tp = tp_raw.float()
                    t_shape = tp.shape[2:]
                    if tf_slice.shape[2:] == t_shape:
                        tt = tf_slice
                    elif (tf_slice.shape[2] % t_shape[0] == 0
                          and tf_slice.shape[3] % t_shape[1] == 0
                          and tf_slice.shape[4] % t_shape[2] == 0):
                        tt = F.avg_pool3d(
                            tf_slice,
                            kernel_size=(
                                tf_slice.shape[2] // t_shape[0],
                                tf_slice.shape[3] // t_shape[1],
                                tf_slice.shape[4] // t_shape[2],
                            ),
                        )
                    else:
                        # PyTorch aten::_adaptive_avg_pool3d is not implemented on MPS; evaluate on CPU for MPS inputs
                        if tf_slice.device.type == "mps":
                            tt = F.adaptive_avg_pool3d(tf_slice.cpu(), t_shape).to(tf_slice.device)
                        else:
                            tt = F.adaptive_avg_pool3d(tf_slice, t_shape)
                    tp_n = tp / a
                    tt_n = tt / a
                    tsum = tp_n.abs().flatten(1).sum(1) + tt_n.abs().flatten(1).sum(1) + 1e-6
                    t_l1 = (tp_n - tt_n).abs().flatten(1).sum(1) / tsum
                    t_ali = F.relu(tp_n * torch.sign(tt_n))
                    t_int = torch.minimum(t_ali, tt_n.abs()).flatten(1).sum(1)
                    t_iou = (1.0 - (2.0 * t_int + 1e-6) / tsum).clamp_min(0.0)
                    has_sig = (tp_n.abs().flatten(1).sum(1) + tt_n.abs().flatten(1).sum(1)) > 0
                    t_comb = torch.where(has_sig, 0.5 * t_l1 + 0.5 * t_iou, torch.zeros_like(t_l1))
                    tier_terms.append(tw * t_comb.mean())
                l_tier = sum(tier_terms)

        l_rho_init = torch.zeros((), device=m_pred.device)
        if (is_v6 or is_v9 or force_v3_loss) and aux is not None and "rho_init" in aux and self.lambda_rho_init > 0:
            ri_n = aux["rho_init"].float() / a
            ri_l1 = (((ri_n - tn).abs() * w_tot).flatten(1).sum(1) / (ri_n.abs().flatten(1).sum(1) + tn.abs().flatten(1).sum(1) + 1e-6)).mean()
            ri_ali = F.relu(ri_n * torch.sign(tn))
            ri_tp = torch.minimum(ri_ali, tn.abs())
            ri_fp = F.relu(ri_n.abs() - tn.abs())
            ri_fn = F.relu(tn.abs() - ri_ali)
            tp_i = (ri_tp * d3 * sub_mask * w_z).flatten(1).sum(1)
            fp_i = (ri_fp * d3 * sub_mask * w_z).flatten(1).sum(1)
            fn_i = (ri_fn * d3 * sub_mask * w_z).flatten(1).sum(1)
            ri_tver = (1.0 - (tp_i + 1e-6) / (tp_i + self.tversky_alpha * fp_i + self.tversky_beta * fn_i + 1e-6)).clamp_min(0.0).mean()
            l_rho_init = 0.5 * ri_l1 + 0.5 * ri_tver

        l_nll = torch.zeros((), device=m_pred.device)
        eff_lambda_nll = max(float(self.lambda_nll), 0.10) if is_v6 and self.lambda_nll > 0 else float(self.lambda_nll)
        if aux is not None and "log_var" in aux and eff_lambda_nll > 0:
            lv = aux["log_var"].float().clamp(-8.0, 4.0)
            sigma_b = torch.exp(0.5 * self.beta_nll * lv).detach()
            if is_v6:
                # Stratified Huber-Gaussian NLL aligned with Gaussian sigma = exp(0.5 * log_var)
                delta = (m_pred - m_true).abs()
                c_h = 3.0
                huber_sq = torch.where(delta <= c_h, delta * delta, 2.0 * c_h * delta - c_h * c_h)
                vox_nll = sigma_b * (0.5 * huber_sq * torch.exp(-lv) + 0.5 * lv + 4.0)
                fg_n = fg_mask * sub_mask
                d1_n = (d1 - fg_mask).clamp_min(0.0) * sub_mask
                d3_d1_n = (d3 - d1).clamp_min(0.0) * sub_mask
                far_n = (1.0 - d3).clamp_min(0.0) * sub_mask
                nll_fg = ((vox_nll * fg_n).flatten(1).sum(1) / fg_n.flatten(1).sum(1).clamp_min(1.0)).mean()
                nll_d1 = ((vox_nll * d1_n).flatten(1).sum(1) / d1_n.flatten(1).sum(1).clamp_min(1.0)).mean()
                nll_d3 = ((vox_nll * d3_d1_n).flatten(1).sum(1) / d3_d1_n.flatten(1).sum(1).clamp_min(1.0)).mean()
                nll_far = ((vox_nll * far_n).flatten(1).sum(1) / far_n.flatten(1).sum(1).clamp_min(1.0)).mean()
                l_nll = 0.45 * nll_fg + 0.18 * nll_d1 + 0.12 * nll_d3 + 0.25 * nll_far
            else:
                err_abs = (m_pred - m_true).abs()
                vox_nll = sigma_b * (err_abs * torch.exp(-0.5 * lv) + 0.5 * lv + 4.0)
                fg_n = fg_mask * sub_mask
                bd_n = (d3 - fg_mask).clamp_min(0.0) * sub_mask
                far_n = (1.0 - d3).clamp_min(0.0) * sub_mask
                nll_fg = ((vox_nll * fg_n).flatten(1).sum(1) / fg_n.flatten(1).sum(1).clamp_min(1.0)).mean()
                nll_bd = ((vox_nll * bd_n).flatten(1).sum(1) / bd_n.flatten(1).sum(1).clamp_min(1.0)).mean()
                nll_far = ((vox_nll * far_n).flatten(1).sum(1) / far_n.flatten(1).sum(1).clamp_min(1.0)).mean()
                l_nll = 0.50 * nll_fg + 0.35 * nll_bd + 0.15 * nll_far

        l_data = torch.zeros((), device=m_pred.device)
        if self.forward_op is not None and d_clean is not None:
            try:
                d_err = self.forward_op(m_pred - m_true, z_obs, level_stride=2)
            except TypeError:
                d_err = self.forward_op(m_pred, z_obs) - d_clean
            num = (d_err ** 2).flatten(1).sum(1)
            den = (d_clean ** 2).flatten(1).sum(1) + 1e-12
            l_amp = _charbonnier_rmse(num, den)
            dx_e, dy_e = d_err[:, :, 1:, :] - d_err[:, :, :-1, :], d_err[:, :, :, 1:] - d_err[:, :, :, :-1]
            dx_c, dy_c = d_clean[:, :, 1:, :] - d_clean[:, :, :-1, :], d_clean[:, :, :, 1:] - d_clean[:, :, :, :-1]
            g_num = (dx_e ** 2).flatten(1).sum(1) + (dy_e ** 2).flatten(1).sum(1)
            g_den = (dx_c ** 2).flatten(1).sum(1) + (dy_c ** 2).flatten(1).sum(1) + 1e-12
            l_dgrad = _charbonnier_rmse(g_num, g_den)
            if is_v9_2:
                with torch.no_grad():
                    rms_g = torch.sqrt((d_clean ** 2).mean(dim=(1, 2, 3), keepdim=True) + 1e-12)
                    min_hw = min(int(d_err.shape[-2]), int(d_err.shape[-1]))
                    k_loc = 9 if min_hw >= 9 else max(1, (min_hw // 2) * 2 - 1)
                    loc_s = torch.sqrt(
                        F.avg_pool2d(d_clean ** 2, k_loc, stride=1, padding=k_loc // 2)
                        + (0.15 * rms_g) ** 2
                    ).clamp_min(1e-6)
                r_amp = (torch.sqrt(num / den.clamp_min(1e-12) + 1e-6) - 1e-3).clamp_min(0.0)
                r_grad = (torch.sqrt(g_num / g_den.clamp_min(1e-12) + 1e-6) - 1e-3).clamp_min(0.0)
                loc_num = ((d_err / loc_s) ** 2).flatten(1).sum(1)
                loc_den = ((d_clean / loc_s) ** 2).flatten(1).sum(1) + 1e-12
                r_loc = (torch.sqrt(loc_num / loc_den.clamp_min(1e-12) + 1e-6) - 1e-3).clamp_min(0.0)
                r_comb = 0.45 * r_amp + 0.30 * r_grad + 0.25 * r_loc
                l_data = (2.0 * torch.log1p(0.5 * r_comb)).mean()
            elif is_v6 and d_err.shape[-2] >= 4 and d_err.shape[-1] >= 4:
                d_err_bp = self._border_project_2d(d_err)
                d_clean_bp = self._border_project_2d(d_clean)
                bp_num = (d_err_bp ** 2).flatten(1).sum(1)
                bp_den = (d_clean_bp ** 2).flatten(1).sum(1) + 1e-12
                l_bp_amp = _charbonnier_rmse(bp_num, bp_den)
                l_data = 0.50 * l_amp + 0.30 * l_dgrad + 0.20 * l_bp_amp
            else:
                l_data = 0.65 * l_amp + 0.35 * l_dgrad

        is_v8 = bool(aux is not None and aux.get("is_v8", False))
        eff_lambda_peak = (0.12 if is_v8 else 0.0) if self.lambda_peak_amp is None else self.lambda_peak_amp
        eff_lambda_focus = (0.06 if is_v8 else 0.0) if self.lambda_focus is None else self.lambda_focus

        l_peak_amp = torch.zeros((), device=m_pred.device, dtype=m_pred.dtype)
        if eff_lambda_peak > 0:
            t_sgn = torch.where(tn < 0, -torch.ones_like(tn), torch.ones_like(tn))
            p_pos = F.relu(pn * t_sgn)
            t_abs = tn.abs()
            if unit_id is not None and (unit_id > 0).any():
                u_max = int(unit_id.max().item())
                u_errs = []
                for uid_val in range(1, u_max + 1):
                    u_m = (unit_id == uid_val).to(dtype=pn.dtype)
                    has_u = u_m.flatten(1).sum(1) > 0
                    if has_u.any():
                        p_pk = (p_pos * u_m).flatten(1).amax(dim=1)
                        t_pk = (t_abs * u_m).flatten(1).amax(dim=1)
                        err_u = (p_pk - t_pk).abs() / t_pk.clamp_min(1e-6)
                        u_errs.append(torch.where(has_u, err_u, torch.zeros_like(err_u)).mean())
                if u_errs:
                    l_peak_amp = sum(u_errs) / float(len(u_errs))
            else:
                has_fg = fg_mask.flatten(1).sum(1) > 0
                if has_fg.any():
                    p_pk = (p_pos * fg_mask).flatten(1).amax(dim=1)
                    t_pk = (t_abs * fg_mask).flatten(1).amax(dim=1)
                    err_b = (p_pk - t_pk).abs() / t_pk.clamp_min(1e-6)
                    l_peak_amp = torch.where(has_fg, err_b, torch.zeros_like(err_b)).mean()

        l_focus = torch.zeros((), device=m_pred.device, dtype=m_pred.dtype)
        if eff_lambda_focus > 0:
            ext_halo = (d3 - fg_mask).clamp_min(0.0) * sub_mask * w_z
            focus_pen = (pn * pn) / (pn * pn + 0.0064)
            l_focus = ((focus_pen * ext_halo).flatten(1).sum(1) / ext_halo.flatten(1).sum(1).clamp_min(1.0)).mean()

        l_iter_data = torch.zeros((), device=m_pred.device, dtype=m_pred.dtype)
        if is_v8 and aux is not None and "rho_iter_preds" in aux and self.forward_op is not None and d_clean is not None:
            iter_preds = aux["rho_iter_preds"]
            iter_weights = (0.15, 0.30, 0.45)
            for idx_it, rho_k in enumerate(iter_preds):
                iw = iter_weights[min(idx_it, len(iter_weights) - 1)]
                try:
                    d_err_k = self.forward_op(rho_k - m_true, z_obs, level_stride=2)
                except TypeError:
                    d_err_k = self.forward_op(rho_k, z_obs) - d_clean
                num_k = (d_err_k ** 2).flatten(1).sum(1)
                den_k = (d_clean ** 2).flatten(1).sum(1) + 1e-12
                l_it_d = _charbonnier_rmse(num_k, den_k)
                rk_n = rho_k.float() / a
                l_it_l1 = (((rk_n - tn).abs() * w_tot).flatten(1).sum(1) / (rk_n.abs().flatten(1).sum(1) + tn.abs().flatten(1).sum(1) + 1e-6)).mean()
                l_iter_data = l_iter_data + iw * (l_it_d + 0.30 * l_it_l1)

        is_v9_1 = bool(aux is not None and aux.get("is_v9_1", False))
        eff_lambda_coh = (0.12 if is_v9_1 else 0.0) if self.lambda_coherence is None else self.lambda_coherence
        l_coherence = torch.zeros((), device=m_pred.device, dtype=m_pred.dtype)
        if eff_lambda_coh > 0 and aux is not None and "probs" in aux:
            l_coherence = self._lithology_coherence_loss(
                aux, m_true, fg_mask, d3, w_z, wz_faces, pos_zone, neg_zone,
                contact_vox=contact_vox, unit_id=unit_id, is_v6=is_v6, pre_unit_masks=u_id_masks,
            )

        # v9.2/v11/v12: lightweight sign-separated & per-unit_id gentle-asymmetric centroid + deep-keel loss
        eff_lambda_keel = (
            ((0.10 if is_v12 else (0.07 if is_v11 else 0.12)) if is_v9_2 else 0.0)
            if self.lambda_keel is None else self.lambda_keel
        )
        l_keel = torch.zeros((), device=m_pred.device, dtype=m_pred.dtype)
        if eff_lambda_keel > 0.0:
            l_keel = self._compute_keel_centroid_loss(
                m_pred, m_true, sub_mask, fg_mask, pos_mask, neg_mask,
                d3_pos_m, d3_neg_m, a, u_id_masks=u_id_masks, u_id_d3=u_id_d3,
            )

        # v9.2/v11: affine-detrend-invariant noise-free dual 2D denoiser supervision (+ affine-nullspace anchor on d_nuis)
        eff_lambda_denoise = (0.18 if is_v9_2 else 0.0) if self.lambda_denoise is None else self.lambda_denoise
        l_denoise = torch.zeros((), device=m_pred.device, dtype=m_pred.dtype)
        has_d64 = aux is not None and aux.get("d_nuis_64") is not None
        has_dmid = aux is not None and aux.get("d_nuis_mid") is not None and aux.get("gn_mid_eff") is not None
        has_din = aux is not None and is_v11 and aux.get("d_nuis_in") is not None
        if (
            eff_lambda_denoise > 0.0
            and aux is not None
            and "gn_eff" in aux
            and d_clean is not None
            and (has_d64 or has_dmid or has_din)
        ):
            s_scale = aux["s_scale"].float().clamp_min(1e-6)
            w_bp = aux["w_bp"].float()
            vm = aux["valid_mask"].float()
            den_w = (vm.mean(dim=(1, 2, 3)) > 0.05).float() if is_v13 else None
            d_clean_n = d_clean / s_scale
            d_clean_eff = ((1.0 - w_bp) * d_clean_n + w_bp * self._border_project_2d(d_clean_n)) * vm
            xy_64 = None
            d_clean_dt = dx_c = dy_c = None
            if has_d64:
                d_nuis_64 = aux["d_nuis_64"].float()
                denoised_64 = aux["gn_eff"].float() - d_nuis_64
                xy_64 = self._get_xy_flat(d_clean_eff.shape[-2], d_clean_eff.shape[-1], m_pred.device, d_clean_eff.dtype)
                dt_64 = self._remove_affine_trend(
                    torch.cat([denoised_64 - d_clean_eff, d_clean_eff, d_nuis_64], dim=1), vm, xy=xy_64,
                )
                err_64, d_clean_dt, dn64_dt = dt_64[:, 0:1], dt_64[:, 1:2], dt_64[:, 2:3]
                l_d64 = _charbonnier_rmse(
                    (err_64 ** 2).flatten(1).sum(1),
                    (d_clean_dt ** 2).flatten(1).sum(1) + 1e-6,
                    sample_weight=den_w,
                )
                dx_e = err_64[:, :, 1:, :] - err_64[:, :, :-1, :]
                dy_e = err_64[:, :, :, 1:] - err_64[:, :, :, :-1]
                dx_c = d_clean_dt[:, :, 1:, :] - d_clean_dt[:, :, :-1, :]
                dy_c = d_clean_dt[:, :, :, 1:] - d_clean_dt[:, :, :, :-1]
                l_g64 = _charbonnier_rmse(
                    (dx_e ** 2).flatten(1).sum(1) + (dy_e ** 2).flatten(1).sum(1),
                    (dx_c ** 2).flatten(1).sum(1) + (dy_c ** 2).flatten(1).sum(1) + 1e-6,
                    sample_weight=den_w,
                )
                dn64_plane = (d_nuis_64 - dn64_dt) * vm
                l_plane64 = _charbonnier_rmse(
                    (dn64_plane ** 2).flatten(1).sum(1),
                    vm.flatten(1).sum(1).clamp_min(1.0),
                    sample_weight=den_w,
                )
                l_denoise = 0.65 * l_d64 + 0.35 * l_g64 + 0.30 * l_plane64
            elif has_din:
                xy_64 = self._get_xy_flat(d_clean_eff.shape[-2], d_clean_eff.shape[-1], m_pred.device, d_clean_eff.dtype)
                d_clean_dt = self._remove_affine_trend(d_clean_eff, vm, xy=xy_64)
                dx_c = d_clean_dt[:, :, 1:, :] - d_clean_dt[:, :, :-1, :]
                dy_c = d_clean_dt[:, :, :, 1:] - d_clean_dt[:, :, :, :-1]

            if has_dmid:
                vm_m = aux["valid_mid"].float()
                d_mid_n = F.avg_pool2d(d_clean_n, 2)
                d_mid_eff = ((1.0 - w_bp) * d_mid_n + w_bp * self._border_project_2d(d_mid_n)) * vm_m
                d_nuis_mid = aux["d_nuis_mid"].float()
                denoised_mid = aux["gn_mid_eff"].float() - d_nuis_mid
                xy_m = self._get_xy_flat(d_mid_eff.shape[-2], d_mid_eff.shape[-1], m_pred.device, d_mid_eff.dtype)
                dt_m = self._remove_affine_trend(
                    torch.cat([denoised_mid - d_mid_eff, d_mid_eff, d_nuis_mid], dim=1), vm_m, xy=xy_m,
                )
                err_mid, d_mid_dt, dnm_dt = dt_m[:, 0:1], dt_m[:, 1:2], dt_m[:, 2:3]
                l_dm = _charbonnier_rmse(
                    (err_mid ** 2).flatten(1).sum(1),
                    (d_mid_dt ** 2).flatten(1).sum(1) + 1e-6,
                    sample_weight=den_w,
                )
                dnm_plane = (d_nuis_mid - dnm_dt) * vm_m
                l_planem = _charbonnier_rmse(
                    (dnm_plane ** 2).flatten(1).sum(1),
                    vm_m.flatten(1).sum(1).clamp_min(1.0),
                    sample_weight=den_w,
                )
                l_mid_term = l_dm + 0.30 * l_planem
                l_denoise = (0.75 * l_denoise + 0.25 * l_mid_term) if has_d64 else l_mid_term

            if has_din:
                d_nuis_in = aux["d_nuis_in"].float()
                denoised_in = aux["gn_eff"].float() - d_nuis_in
                dt_in = self._remove_affine_trend(
                    torch.cat([denoised_in - d_clean_eff, d_nuis_in], dim=1), vm, xy=xy_64,
                )
                err_in, dnin_dt = dt_in[:, 0:1], dt_in[:, 1:2]
                dx_in = err_in[:, :, 1:, :] - err_in[:, :, :-1, :]
                dy_in = err_in[:, :, :, 1:] - err_in[:, :, :, :-1]
                l_gin = _charbonnier_rmse(
                    (dx_in ** 2).flatten(1).sum(1) + (dy_in ** 2).flatten(1).sum(1),
                    (dx_c ** 2).flatten(1).sum(1) + (dy_c ** 2).flatten(1).sum(1) + 1e-6,
                    sample_weight=den_w,
                )
                dnin_plane = (d_nuis_in - dnin_dt) * vm
                l_planein = _charbonnier_rmse(
                    (dnin_plane ** 2).flatten(1).sum(1),
                    vm.flatten(1).sum(1).clamp_min(1.0),
                    sample_weight=den_w,
                )
                if bool(aux.get("is_v11_1", False)):
                    # v11.1 decoupled HF/clutter supervision: supervise pre_denoiser strictly on
                    # high-frequency/shallow-clutter residuals + gradients, and explicitly penalize
                    # low-frequency leakage (smooth regional/exterior-mass drift stays in dual_mid/dual_64).
                    err_in_hf = (err_in - self._lowpass_2d(err_in)) * vm
                    dnin_lp = self._lowpass_2d(dnin_dt) * vm
                    l_din_hf = _charbonnier_rmse(
                        (err_in_hf ** 2).flatten(1).sum(1),
                        (d_clean_dt ** 2).flatten(1).sum(1) + 1e-6,
                        sample_weight=den_w,
                    )
                    l_lowk_in = _charbonnier_rmse(
                        (dnin_lp ** 2).flatten(1).sum(1),
                        (d_clean_dt ** 2).flatten(1).sum(1) + 1e-6,
                        sample_weight=den_w,
                    )
                    l_in_term = 0.55 * l_din_hf + 0.45 * l_gin + 0.25 * l_lowk_in + 0.30 * l_planein
                else:
                    l_din = _charbonnier_rmse(
                        (err_in ** 2).flatten(1).sum(1),
                        (d_clean_dt ** 2).flatten(1).sum(1) + 1e-6,
                        sample_weight=den_w,
                    )
                    l_in_term = 0.65 * l_din + 0.35 * l_gin + 0.30 * l_planein
                if has_d64:
                    l_denoise = 0.70 * l_denoise + 0.30 * l_in_term
                elif has_dmid:
                    l_denoise = 0.40 * l_denoise + 0.60 * l_in_term
                else:
                    l_denoise = l_in_term

        l_ftg_data = torch.zeros((), device=m_pred.device, dtype=m_pred.dtype)
        if (
            is_v13
            and self.ftg_forward_op is not None
            and ftg_clean is not None
            and z_obs_ftg is not None
            and self.lambda_ftg_data > 0.0
        ):
            from v13.losses import compute_v13_ftg_data_loss
            l_ftg_data = compute_v13_ftg_data_loss(
                m_pred, m_true, ftg_clean, z_obs_ftg,
                None if aux is None else aux.get("valid_ftg"),
                self.ftg_forward_op, level_stride=2,
            )

        w_sup = l_sup
        w_cls = mt_s * self.lambda_cls * l_cls
        w_coherence = eff_lambda_coh * l_coherence
        w_keel = mt_s * eff_lambda_keel * l_keel
        w_denoise = eff_lambda_denoise * l_denoise
        w_edt = mt_s * l_edt
        w_coarse = mt_s * self.lambda_coarse * l_coarse
        w_tier = mt_s * self.lambda_tier * l_tier
        w_rho_init = mt_s * self.lambda_rho_init * l_rho_init
        w_nll = eff_lambda_nll * l_nll
        w_data = self.lambda_data * l_data
        w_ftg_data = self.lambda_ftg_data * l_ftg_data
        w_peak_amp = mt_s * eff_lambda_peak * l_peak_amp
        w_focus = eff_lambda_focus * l_focus
        w_iter_data = l_iter_data

        total = (w_sup + w_cls + w_coherence + w_keel + w_denoise + w_edt
                 + w_coarse + w_tier + w_rho_init
                 + w_nll + w_data + w_ftg_data + w_peak_amp + w_focus
                 + w_iter_data)
        stat_tensors = {
            "loss_total": total.detach(),
            "loss_sup": l_sup.detach(),
            "loss_data": l_data.detach(),
            "loss_ms": l_rel_l1.detach(),
            "loss_grad": l_grad.detach(),
            "loss_halo": l_halo.detach(),
            "loss_cls": l_cls.detach(),
            "loss_coherence": l_coherence.detach(),
            "loss_edt": l_edt.detach(),
            "loss_coarse": l_coarse.detach(),
            "loss_tier": l_tier.detach(),
            "loss_rho_init": l_rho_init.detach(),
            "loss_peak_amp": l_peak_amp.detach(),
            "loss_focus": l_focus.detach(),
            "loss_iter_data": l_iter_data.detach(),
            "loss_nll": l_nll.detach(),
            "loss_amp": l_amp_cons.detach(),
            "loss_unit_iou": l_unit_inst_iou.detach(),
            # Exact weighted additive contributions summing to loss_total
            "wloss_sup": w_sup.detach(),
            "wloss_data": w_data.detach(),
            "wloss_cls": w_cls.detach(),
            "wloss_coherence": w_coherence.detach(),
            "wloss_edt": w_edt.detach(),
            "wloss_coarse": w_coarse.detach(),
            "wloss_tier": w_tier.detach(),
            "wloss_rho_init": w_rho_init.detach(),
            "wloss_nll": w_nll.detach(),
            "wloss_peak_amp": w_peak_amp.detach(),
            "wloss_focus": w_focus.detach(),
            "wloss_iter_data": w_iter_data.detach(),
        }
        if eff_lambda_keel > 0.0 or is_v9_2:
            stat_tensors["loss_keel"] = l_keel.detach()
            stat_tensors["wloss_keel"] = w_keel.detach()
        if eff_lambda_denoise > 0.0 or is_v9_2:
            stat_tensors["loss_denoise"] = l_denoise.detach()
            stat_tensors["wloss_denoise"] = w_denoise.detach()
        if is_v13:
            stat_tensors["loss_ftg_data"] = l_ftg_data.detach()
            stat_tensors["wloss_ftg_data"] = w_ftg_data.detach()
        if stats_as_tensors:
            return total, stat_tensors
        # Single batched GPU->CPU transfer (1 sync instead of 34 separate .item() stalls)
        s_keys = list(stat_tensors.keys())
        s_vals = torch.stack([stat_tensors[k].float() for k in s_keys]).cpu().tolist()
        stats = dict(zip(s_keys, s_vals))
        return total, stats

    def compute_fair_crps_loss(self, preds_k, m_true, sub_mask=None, unit_id=None, occ_k=None,
                               max_unit_id: int | None = None):
        """Scale-normalized, depth- and unit-balanced Fair CRPS over ``K >= 2`` FGN ensemble draws.

        ``preds_k`` has shape ``(K, B, 1, D, H, W)``; ``m_true`` has shape ``(B, 1, D, H, W)``.
        When ``occ_k`` (shape ``(K, B, 1, D, H, W)``) is supplied, blends ``0.80`` density CRPS
        with ``0.20`` occupancy CRPS so geometric boundary/depth uncertainty is directly calibrated.
        Returns ``(l_crps, ens_spread_fg)`` where ``ens_spread_fg`` is the mean voxelwise std
        (in g/cm^3) over active foreground/boundary regions.
        """
        k = int(preds_k.shape[0])
        assert k >= 2, "Fair CRPS requires K >= 2 ensemble draws"
        preds_f = preds_k.float()
        y_f = m_true.float()
        D = y_f.shape[2]
        a = y_f.abs().amax(dim=(1, 2, 3, 4), keepdim=True).clamp_min(0.05)
        pk = preds_f / a.unsqueeze(0)
        yn = (y_f / a).unsqueeze(0)

        # Unbiased Fair CRPS per voxel: E|X - y| - 0.5 * E_{j != k}|X_j - X_k|
        term_err = (pk - yn).abs().mean(dim=0)  # (B, 1, D, H, W)
        # Pairwise L1 sum over all (j, l); diagonal j == l contributes 0 -> exact 2*K*(K-1) denom
        pair_l1 = (pk.unsqueeze(0) - pk.unsqueeze(1)).abs().sum(dim=(0, 1)) / float(2 * k * (k - 1))
        crps_vox = term_err - pair_l1

        fg_mask = (y_f != 0).float()
        if occ_k is not None:
            ok = occ_k.float().clamp(0.0, 1.0)
            occ_err = (ok - fg_mask.unsqueeze(0)).abs().mean(dim=0)
            occ_pair = (ok.unsqueeze(0) - ok.unsqueeze(1)).abs().sum(dim=(0, 1)) / float(2 * k * (k - 1))
            crps_vox = 0.80 * crps_vox + 0.20 * (occ_err - occ_pair)
        if sub_mask is None:
            sub_mask = torch.ones_like(fg_mask)
        else:
            sub_mask = sub_mask.float()
        z_rel = torch.linspace(0.0, 1.0, D, device=y_f.device, dtype=y_f.dtype).view(1, 1, D, 1, 1)
        w_z = 1.0 + self.depth_boost * z_rel
        with torch.no_grad():
            d3 = _dilate3d(fg_mask, 3)

        # Active region (body + 3-cell boundary halo) + full subsurface
        w_act = d3 * sub_mask * w_z
        l_act_glob = ((crps_vox * w_act).flatten(1).sum(1) / w_act.flatten(1).sum(1).clamp_min(1.0)).mean()
        l_sub = ((crps_vox * sub_mask * w_z).flatten(1).sum(1) / (sub_mask * w_z).flatten(1).sum(1).clamp_min(1.0)).mean()
        l_act = l_act_glob
        if unit_id is not None:
            with torch.no_grad():
                uid_3d = unit_id[:, 0].long()
                max_u = min(16, int(max_unit_id)) if max_unit_id is not None else min(16, int(uid_3d.amax().item()))
                if max_u >= 2:
                    u_masks = (
                        F.one_hot(uid_3d.clamp(0, max_u), num_classes=max_u + 1)[..., 1:]
                        .permute(0, 4, 1, 2, 3)
                        .to(y_f.dtype)
                    )
                    u_present = (u_masks.flatten(2).sum(2) > 0).to(y_f.dtype)
                    u_d3 = _dilate3d(u_masks, 3) * sub_mask * w_z
                    u_den = u_d3.flatten(2).sum(dim=2).clamp_min(24.0)
                else:
                    u_d3 = None
                    u_present = None
            if u_d3 is not None and u_present is not None:
                b_sz = y_f.shape[0]
                u_num = torch.bmm(u_d3.flatten(2), crps_vox.reshape(b_sz, -1, 1)).squeeze(-1)
                u_crps = (u_num / u_den) * u_present
                l_act_unit = (u_crps.sum(dim=1) / u_present.sum(dim=1).clamp_min(1.0)).mean()
                l_act = 0.50 * l_act_glob + 0.50 * l_act_unit

        l_crps = 0.70 * l_act + 0.30 * l_sub
        with torch.no_grad():
            std_vox = preds_f.std(dim=0, unbiased=True)
            ens_spread_fg = ((std_vox * w_act).flatten(1).sum(1) / w_act.flatten(1).sum(1).clamp_min(1.0)).mean()
        return l_crps, ens_spread_fg

    @staticmethod
    def compute_clean_twin_consistency(
        pred_student: torch.Tensor,
        pred_teacher: torch.Tensor,
        m_true: torch.Tensor,
        sub_mask: torch.Tensor | None = None,
        logits_student: torch.Tensor | None = None,
        logits_teacher: torch.Tensor | None = None,
        probs_student: torch.Tensor | None = None,
        probs_teacher: torch.Tensor | None = None,
        t2_student: torch.Tensor | None = None,
        t2_teacher: torch.Tensor | None = None,
        kl_temp: float = 2.0,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Stop-gradient clean-teacher -> noisy-student self-distillation (LUPI consistency).

        Aligns the noisy student's 3D density, lithology distribution, and 2D encoder bottleneck
        tokens ``enc_t2`` to the stop-gradient clean twin of the exact same geology, isolating
        noise/Bouguer/void degradation from the irreducible potential-field nullspace.

        Zero at exact match. Strictly detaches every teacher tensor so gradients flow only into
        the noisy student pathway.
        """
        ps = pred_student.float()
        pt = pred_teacher.detach().float()
        yt = m_true.detach().float()
        mask = torch.ones_like(ps) if sub_mask is None else sub_mask.detach().to(device=ps.device, dtype=ps.dtype)

        with torch.no_grad():
            a = torch.maximum(
                yt.abs().amax(dim=(1, 2, 3, 4), keepdim=True),
                pt.abs().amax(dim=(1, 2, 3, 4), keepdim=True),
            ).clamp_min(0.05)
            u_act = (
                ((yt != 0) | (pt.abs() > 0.05 * a) | (ps.detach().abs() > 0.05 * a)).to(ps.dtype)
                * mask
            )
            u_den = u_act.flatten(1).sum(1).clamp_min(16.0)
            mass_den = (0.5 * (pt.abs() + yt.abs()) * mask).flatten(1).sum(1).clamp_min(
                a.flatten(1).squeeze(1) * 16.0
            )

        diff = (ps - pt).abs()
        l_rho_act = ((diff / a) * u_act).flatten(1).sum(1) / u_den
        l_rho_glob = (diff * mask).flatten(1).sum(1) / mass_den
        l_rho = 0.55 * l_rho_act.mean() + 0.45 * l_rho_glob.mean()

        has_kl = False
        l_kl = torch.zeros((), device=ps.device, dtype=ps.dtype)
        if logits_student is not None and logits_teacher is not None:
            inv_t = 1.0 / max(float(kl_temp), 1e-3)
            lt = logits_teacher.detach().float() * inv_t
            ls = logits_student.float() * inv_t
            p_t = F.softmax(lt, dim=1)
            kl_vox = (
                p_t * (F.log_softmax(lt, dim=1) - F.log_softmax(ls, dim=1))
            ).sum(dim=1, keepdim=True).clamp_min(0.0)
            l_kl = ((kl_vox * u_act).flatten(1).sum(1) / u_den).mean()
            has_kl = True
        elif probs_student is not None and probs_teacher is not None:
            p_t = probs_teacher.detach().float().clamp_min(1e-4)
            p_s = probs_student.float().clamp_min(1e-4)
            kl_vox = (p_t * (p_t.log() - p_s.log())).sum(dim=1, keepdim=True).clamp_min(0.0)
            l_kl = ((kl_vox * u_act).flatten(1).sum(1) / u_den).mean()
            has_kl = True

        has_feat = False
        l_feat = torch.zeros((), device=ps.device, dtype=ps.dtype)
        if t2_student is not None and t2_teacher is not None:
            c_dim = (int(t2_student.shape[-1]),)
            t2_s_n = F.layer_norm(t2_student.float(), c_dim)
            t2_t_n = F.layer_norm(t2_teacher.detach().float(), c_dim)
            l_feat = F.smooth_l1_loss(t2_s_n, t2_t_n, beta=1.0)
            has_feat = True

        if has_kl and has_feat:
            l_cons = 0.50 * l_rho + 0.25 * l_kl + 0.25 * l_feat
        elif has_kl:
            l_cons = 0.65 * l_rho + 0.35 * l_kl
        elif has_feat:
            l_cons = 0.70 * l_rho + 0.30 * l_feat
        else:
            l_cons = l_rho
        return l_cons, {"rho": l_rho.detach(), "kl": l_kl.detach(), "feat": l_feat.detach()}

    def forward_fgn_ensemble(
        self,
        preds_k,
        m_true,
        d_clean=None,
        z_obs=None,
        aux_k=None,
        unit_id=None,
        lambda_crps: float | None = None,
        pointwise_scale: float = 0.50,
        member_target_scale: float = 0.25,
        mean_anchor_weight: float = 0.55,
        max_unit_id: int | None = None,
        stats_as_tensors: bool = False,
        ftg_clean=None,
        z_obs_ftg=None,
    ):
        """Phase-2 FGN posterior ensemble loss preventing single-truth posterior collapse.

        - **Per-member physics & target-free priors (1.0x)**: ``l_data`` (every draw must fit
          gravity), ``l_halo`` (zero opposite-sign halo cheating), ``l_coherence``, ``l_mgs``,
          ``l_denoise``, and ``l_nll`` run on all ``K`` draws.
        - **Per-member target-pinned losses (``member_target_scale = 0.25``)**: reduced so
          individual draws can explore genuine depth/thickness non-uniqueness without being
          clamped to one deterministic boundary.
        - **Ensemble-mean geometry anchor (``mean_anchor_weight = 0.55``)**: evaluates shape,
          IoU, gradient, and keel losses on ``preds_k.mean(dim=0)`` to anchor the posterior mean.
        - **Dual Density + Occupancy Fair CRPS**: strictly proper scoring rule on ``(preds_k, occ_k)``.
        """
        k, b = int(preds_k.shape[0]), int(preds_k.shape[1])
        eff_crps = float(self.lambda_crps if lambda_crps is None else lambda_crps)
        use_crps = (eff_crps > 0.0) and (k >= 2)
        if max_unit_id is None and unit_id is not None:
            max_unit_id = min(16, int(unit_id[:, 0].amax().item()))
        # Flatten (K, B, ...) -> (B * K, ...) matching repeat_interleave(K, dim=0)
        pred_flat = preds_k.permute(1, 0, 2, 3, 4, 5).reshape(b * k, *preds_k.shape[2:])
        y_rep = m_true.repeat_interleave(k, dim=0)
        d_rep = None if d_clean is None else d_clean.repeat_interleave(k, dim=0)
        z_rep = None if z_obs is None else z_obs.repeat_interleave(k, dim=0)
        u_rep = None if unit_id is None else unit_id.repeat_interleave(k, dim=0)
        ftg_rep = None if ftg_clean is None else ftg_clean.repeat_interleave(k, dim=0)
        z_ftg_rep = None if z_obs_ftg is None else z_obs_ftg.repeat_interleave(k, dim=0)

        # Precompute ground-truth 3D masks & dilations ONCE on (B, ...) instead of 5x across K draws + pred_mean
        sub_mask = None
        occ_k = None
        if aux_k is not None:
            if "mask" in aux_k:
                sub_mask = aux_k["mask"][::k]
            if "occ" in aux_k and aux_k["occ"] is not None:
                occ_k = aux_k["occ"].reshape(b, k, *aux_k["occ"].shape[1:]).permute(1, 0, 2, 3, 4, 5).contiguous()

        force_v3_ens = bool(aux_k is not None and aux_k.get("use_v3_loss", False))
        is_v9_ens = bool(aux_k is not None and aux_k.get("is_v9", False))
        is_v9_2_ens = bool(aux_k is not None and aux_k.get("is_v9_2", False))
        is_v7_ens = bool(aux_k is not None and aux_k.get("is_v7", False))
        is_v6_ens = False if (force_v3_ens or is_v9_ens) else bool(
            self.use_v6_losses
            or unit_id is not None
            or is_v7_ens
            or (aux_k is not None and (aux_k.get("is_v6", False) or "rho_init" in aux_k))
        )
        use_uid_v9_2_ens = bool(is_v9_2_ens and (not force_v3_ens))
        m_true_f = m_true.float()
        fg_m_1 = (m_true_f != 0).float()
        sub_m_1 = torch.ones_like(fg_m_1) if sub_mask is None else sub_mask
        a_1 = m_true_f.abs().amax(dim=(1, 2, 3, 4), keepdim=True).clamp_min(0.05)
        tn_1 = m_true_f / a_1
        aux_1 = None
        if is_v6_ens and aux_k is not None:
            aux_1 = {
                ak: (av[::k] if isinstance(av, torch.Tensor) and av.shape[0] == b * k else av)
                for ak, av in aux_k.items()
                if ak in ("terr", "clr", "mask")
            }
        w_z_1 = self._compute_depth_weight(
            m_true_f, sub_m_1, aux_1, None if z_obs is None else z_obs.float(), is_v6_ens,
        )
        t_cache_1 = self._build_truth_geometry_cache(
            tn_1, fg_m_1, sub_m_1, fg_m_1 * w_z_1, unit_id,
            is_v6_ens, use_uid_v9_2_ens, max_unit_id,
            want_edt=(aux_k is not None and "edt" in aux_k),
        )
        t_cache_k = self._repeat_truth_cache(t_cache_1, k)

        orig_asp = getattr(self.forward_op, "aspect_indices", None) if self.forward_op is not None else None
        orig_ftg_asp = getattr(self.ftg_forward_op, "aspect_indices", None) if self.ftg_forward_op is not None else None
        if orig_asp is not None and len(orig_asp) == b:
            if isinstance(orig_asp, (list, tuple)):
                self.forward_op.aspect_indices = [v for v in orig_asp for _ in range(k)]
            else:
                self.forward_op.aspect_indices = orig_asp.repeat_interleave(k, dim=0)
        if orig_ftg_asp is not None and len(orig_ftg_asp) == b:
            if isinstance(orig_ftg_asp, (list, tuple)):
                self.ftg_forward_op.aspect_indices = [v for v in orig_ftg_asp for _ in range(k)]
            else:
                self.ftg_forward_op.aspect_indices = orig_ftg_asp.repeat_interleave(k, dim=0)
        try:
            base_loss, stats = self.forward(
                pred_flat, y_rep, d_clean=d_rep, z_obs=z_rep, aux=aux_k, unit_id=u_rep,
                pointwise_scale=(pointwise_scale if use_crps else 1.0),
                member_target_scale=(member_target_scale if use_crps else 1.0),
                max_unit_id=max_unit_id,
                stats_as_tensors=stats_as_tensors,
                ftg_clean=ftg_rep, z_obs_ftg=z_ftg_rep,
                _truth_cache=t_cache_k,
            )
        finally:
            if orig_asp is not None and self.forward_op is not None:
                self.forward_op.aspect_indices = orig_asp
            if orig_ftg_asp is not None and self.ftg_forward_op is not None:
                self.ftg_forward_op.aspect_indices = orig_ftg_asp

        if not use_crps:
            return base_loss, stats

        # Anchor the ensemble mean's 3D geometry & keel without clamping individual draws
        w_mean_anchor = torch.zeros((), device=preds_k.device, dtype=preds_k.dtype)
        if mean_anchor_weight > 0.0:
            pred_mean = preds_k.mean(dim=0)
            aux_mean = {
                "is_v9": bool(aux_k.get("is_v9", False)) if aux_k is not None else False,
                "is_v9_1": bool(aux_k.get("is_v9_1", False)) if aux_k is not None else False,
                "is_v9_2": bool(aux_k.get("is_v9_2", False)) if aux_k is not None else False,
                "is_v11": bool(aux_k.get("is_v11", False)) if aux_k is not None else False,
                "is_v12": bool(aux_k.get("is_v12", False)) if aux_k is not None else False,
            }
            if aux_k is not None and aux_k.get("use_v3_loss", False):
                aux_mean["use_v3_loss"] = True
            if sub_mask is not None:
                aux_mean["mask"] = sub_mask
            mean_loss, mean_stats = self.forward(
                pred_mean, m_true, d_clean=None, z_obs=None, aux=aux_mean, unit_id=unit_id,
                pointwise_scale=1.0, member_target_scale=1.0,
                max_unit_id=max_unit_id,
                stats_as_tensors=stats_as_tensors,
                _truth_cache=t_cache_1,
            )
            w_mean_anchor = float(mean_anchor_weight) * mean_loss
            # Merge ensemble-mean sup/keel into wloss_sup / wloss_keel so wloss_* still sums to loss_total
            stats["wloss_sup"] = stats.get("wloss_sup", 0.0) + float(mean_anchor_weight) * mean_stats.get("wloss_sup", 0.0)
            if "wloss_keel" in mean_stats:
                stats["wloss_keel"] = stats.get("wloss_keel", 0.0) + float(mean_anchor_weight) * mean_stats.get("wloss_keel", 0.0)

        l_crps, ens_spread = self.compute_fair_crps_loss(
            preds_k, m_true, sub_mask=sub_mask, unit_id=unit_id, occ_k=occ_k, max_unit_id=max_unit_id,
        )
        w_crps = eff_crps * l_crps
        total = base_loss + w_mean_anchor + w_crps
        if stats_as_tensors:
            stats["loss_crps"] = l_crps.detach()
            stats["wloss_crps"] = w_crps.detach()
            stats["ens_spread"] = ens_spread.detach()
            stats["loss_total"] = total.detach()
        else:
            vals = torch.stack([l_crps.detach().float(), w_crps.detach().float(), ens_spread.detach().float(), total.detach().float()]).cpu().tolist()
            stats["loss_crps"], stats["wloss_crps"], stats["ens_spread"], stats["loss_total"] = vals
        return total, stats
