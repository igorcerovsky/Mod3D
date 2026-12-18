"""CoreML-safe & FP16-safe v13 building blocks powered by analytical Pohanka FTG physics."""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from model_swin3d import (
    BorderProjectorConv,
    OddPyramidGravity,
    _abs_coreml,
    _build_knot_weights_v6,
    _rebin_matrix_relu,
)
from v13.pohanka import pohanka_prism_grad

_COMP_INDEX = {"g_zz": 0, "g_xz": 1, "g_yz": 2, "g_uv": 3, "g_xy": 4}


def _eval_pohanka_components(r_obs: np.ndarray, x1: float, x2: float, y1: float, y2: float,
                             z1: float, z2: float, components: tuple[str, ...]) -> np.ndarray:
    """Evaluate selected Pohanka gradient tensor components ``(C, *r_obs.shape[:-1])`` [E / (g/cm^3)]."""
    gxx, gyy, gzz, gxy, gxz, gyz = pohanka_prism_grad(r_obs, x1, x2, y1, y2, z1, z2)
    lut = {
        "g_zz": gzz,
        "g_xz": gxz,
        "g_yz": gyz,
        "g_uv": 0.5 * (gxx - gyy),
        "g_xy": gxy,
    }
    return np.stack([lut[c] for c in components], axis=0)


class OddPyramidPohankaFTG(nn.Module):
    """Multi-aspect, variable-clearance analytical Pohanka FTG pyramid operator + exact transpose adjoint.

    Exploits the rapid ``1/r^3`` horizontal localization of gravity gradients: combines exact
    32-knot self-column weights (for ``g_zz``), exact 5-aspect ``9x9`` near-field Pohanka
    convolutions, and ``3x3``-dilated ``9x9`` mid-field Pohanka convolutions (covering +/-13.5 cells
    = +/-675 m at 50 m spacing) with zero far-field table bloat. Strictly rank <= 5D, CoreML
    MLProgram ANE safe, and FP16 safe.
    """

    def __init__(
        self,
        nx: int,
        ny: int,
        nz: int,
        cell_xy: float = 50.0,
        dz_ref: float = 50.0,
        z0_ref: float = 0.0,
        components: tuple[str, ...] = ("g_zz",),
    ):
        super().__init__()
        self.nx, self.ny, self.nz = int(nx), int(ny), int(nz)
        self.cell_xy = float(cell_xy)
        self.dz_ref = float(dz_ref)
        self.z0_ref = float(z0_ref)
        self.components = tuple(components)
        for c in self.components:
            if c not in _COMP_INDEX:
                raise ValueError(f"Unsupported FTG component '{c}'; expected one of {tuple(_COMP_INDEX)}")
        self.n_comp = len(self.components)

        aspect_knots = torch.tensor([0.55, 0.75, 1.00, 1.20, 1.40], dtype=torch.float32)
        self.n_a = int(aspect_knots.numel())
        self.self_c = 180.0
        near_w = torch.tensor([0.05, 0.25, 0.70, 1.50, 3.0, 6.0, 12.0, 22.0, 40.0], dtype=torch.float32)
        u_near = near_w / (near_w + self.self_c)
        u_rest = torch.linspace(40.0 / (40.0 + self.self_c), 2800.0 / (2800.0 + self.self_c), 24, dtype=torch.float32)[1:]
        u_self_knots = torch.cat([u_near, u_rest])
        self_knots = self.self_c * u_self_knots / (1.0 - u_self_knots)

        h_knots = torch.tensor(
            [-500.0, -350.0, -220.0, -120.0, -50.0, 0.0, 25.0, 50.0, 75.0, 100.0,
             130.0, 160.0, 195.0, 230.0, 270.0, 310.0, 355.0, 400.0, 450.0, 500.0],
            dtype=torch.float32,
        )
        self.register_buffer("aspect_knots", aspect_knots, persistent=False)
        self.register_buffer("u_self_knots", u_self_knots, persistent=False)
        self.register_buffer("self_knots", self_knots, persistent=False)
        self.register_buffer("h_knots", h_knots, persistent=False)
        L = int(h_knots.numel())
        self.L = L

        # 1. Self-column knots (du=0, dv=0): non-zero only for g_zz (and g_uv if dx!=dy; 0 for square cells)
        w_self_np = self_knots.numpy().astype(np.float64)
        r_self = np.stack([np.zeros_like(w_self_np), np.zeros_like(w_self_np), -w_self_np], axis=-1)
        k_self = np.zeros((self.n_comp, self.n_a, len(w_self_np)), dtype=np.float32)
        hx = 0.5 * self.cell_xy
        for ia, a in enumerate(aspect_knots.tolist()):
            dz_a = float(a) * self.dz_ref
            vals = _eval_pohanka_components(r_self, -hx, hx, -hx, hx, 0.0, dz_a, self.components)
            k_self[:, ia, :] = vals.astype(np.float32)
        self.register_buffer("k_self", torch.from_numpy(k_self), persistent=False)  # (C, n_a, 32)

        # 2. Exact 5-aspect 9x9 near-field Pohanka kernels (excluding self-column du=dv=0)
        offs = np.arange(-4, 5, dtype=np.float64)
        du_g, dv_g = np.meshgrid(offs, offs, indexing="ij")
        near_mask = ~((du_g == 0) & (dv_g == 0))
        mid_mask = ~((np.abs(du_g) <= 1) & (np.abs(dv_g) <= 1))

        # Observation offset relative to centered prism: r_obs = (+du*cell_xy, +dv*cell_xy, -w1)
        # Note: conv2d computes correlation, so flip(-2, -1) turns spatial kernel K(du, dv) into convolution kernel.
        h_np = h_knots.numpy().astype(np.float64)
        k_idx_np = np.arange(nz, dtype=np.float64)
        du_n = du_g[None, None, :, :] * self.cell_xy
        dv_n = dv_g[None, None, :, :] * self.cell_xy
        k_near = np.zeros((self.n_comp, self.n_a, L, nz, 9, 9), dtype=np.float32)
        for ia, a in enumerate(aspect_knots.tolist()):
            dz_a = float(a) * self.dz_ref
            z0_a = float(a) * self.z0_ref
            w1_grid = z0_a + k_idx_np[None, :] * dz_a - h_np[:, None]  # (L, nz)
            w1_grid = np.where(np.abs(w1_grid) < 1e-4, np.where(w1_grid >= 0.0, 1e-4, -1e-4), w1_grid)
            w1_b = np.broadcast_to(-w1_grid[:, :, None, None], (L, nz, 9, 9))
            r_n = np.stack([np.broadcast_to(du_n, (L, nz, 9, 9)), np.broadcast_to(dv_n, (L, nz, 9, 9)), w1_b], axis=-1)
            vals = _eval_pohanka_components(r_n, -hx, hx, -hx, hx, 0.0, dz_a, self.components)
            vals = np.where(near_mask[None, None, None, :, :], vals, 0.0)
            k_near[:, ia] = vals[:, :, :, ::-1, ::-1].astype(np.float32)

        k_near_flat = torch.from_numpy(k_near.reshape(self.n_comp * self.n_a * L, nz, 9, 9))
        self.register_buffer("k_near", k_near_flat, persistent=False)
        self.register_buffer(
            "k_near_t", k_near_flat.flip(-2, -1).transpose(0, 1).contiguous(), persistent=False,
        )
        k_near_mat = torch.from_numpy(
            k_near.transpose(1, 0, 2, 3, 4, 5).reshape(self.n_a, self.n_comp * L * nz * 81).copy()
        )
        self.register_buffer("k_near_mat", k_near_mat, persistent=False)
        # L1 magnitude sensitivity (never signed sum, because gradient kernels have zero/cancelled mean!)
        k_near_abs_sum = (
            k_near_flat.abs().sum(dim=(-2, -1)).reshape(self.n_comp, self.n_a * L, nz).permute(0, 2, 1).contiguous()
        )
        self.register_buffer("k_near_abs_sum", k_near_abs_sum, persistent=False)  # (C, nz, n_a*L)

        # 3. Mid-field 9x9 dilated-3 Pohanka kernels on 3x3 merged cells (covers +/-13.5 cells)
        z_end = self.z0_ref + nz * self.dz_ref
        z_max = z_end * 1.45
        edge_parts = []
        if self.z0_ref > 0.0:
            edge_parts.append(torch.linspace(0.50 * self.z0_ref, self.z0_ref, max(2, nz // 2) + 1, dtype=torch.float32)[:-1])
        edge_parts.append(self.z0_ref + torch.arange(nz + 1, dtype=torch.float32) * self.dz_ref)
        edge_parts.append(torch.linspace(z_end, z_max, max(4, nz // 4) + 1, dtype=torch.float32)[1:])
        z_ref_edges = torch.cat(edge_parts, dim=0)
        D_ref = int(z_ref_edges.numel() - 1)
        self.D_ref = D_ref
        self.register_buffer("z_ref_lo", z_ref_edges[:-1].view(1, D_ref, 1), persistent=False)
        self.register_buffer("z_ref_hi", z_ref_edges[1:].view(1, D_ref, 1), persistent=False)
        self.register_buffer("z_ref_dz", (z_ref_edges[1:] - z_ref_edges[:-1]).view(1, D_ref, 1), persistent=False)
        self.register_buffer("z_k_idx", torch.arange(nz, dtype=torch.float32).view(1, 1, nz), persistent=False)
        self.register_buffer("z_idx", torch.arange(nz, dtype=torch.float32).view(1, nz, 1, 1), persistent=False)

        hm = 1.5 * self.cell_xy
        z_edges_np = z_ref_edges.numpy().astype(np.float64)
        k_mid = np.zeros((self.n_comp, L, D_ref, 9, 9), dtype=np.float32)
        du_m = np.broadcast_to(du_g[None, :, :] * (3.0 * self.cell_xy), (L, 9, 9))
        dv_m = np.broadcast_to(dv_g[None, :, :] * (3.0 * self.cell_xy), (L, 9, 9))
        for j in range(D_ref):
            dz_j = float(z_edges_np[j + 1] - z_edges_np[j])
            w1_j = z_edges_np[j] - h_np  # (L,)
            w1_j = np.where(np.abs(w1_j) < 1e-4, np.where(w1_j >= 0.0, 1e-4, -1e-4), w1_j)
            r_m = np.stack([du_m, dv_m, np.broadcast_to(-w1_j[:, None, None], (L, 9, 9))], axis=-1)
            vals = _eval_pohanka_components(r_m, -hm, hm, -hm, hm, 0.0, dz_j, self.components)
            vals = np.where(mid_mask[None, None, :, :], vals, 0.0)
            k_mid[:, :, j] = vals[:, :, ::-1, ::-1].astype(np.float32)

        k_mid_flat = torch.from_numpy(k_mid.reshape(self.n_comp * L, D_ref, 9, 9))
        self.register_buffer("k_mid", k_mid_flat, persistent=False)
        self.register_buffer(
            "k_mid_t", k_mid_flat.flip(-2, -1).transpose(0, 1).contiguous(), persistent=False,
        )

        # 4. Stride-3 tent-upsampled far-field Pohanka kernels (covers >13.5 cells to full domain)
        self.use_far_stride3 = max(nx, ny) >= 32
        if self.use_far_stride3:
            self.far_dil = 3
            self.far_nc_h = (nx - 1 + 2) // 3 + 1
            self.far_nc_w = (ny - 1 + 2) // 3 + 1
            self.far_pad_rb_h = ((self.far_nc_h + 1) * 3 + 4) - (nx - 1)
            self.far_pad_rb_w = ((self.far_nc_w + 1) * 3 + 4) - (ny - 1)
            self.far_crop_h = ((self.far_nc_h - 1) * 3 + 1) - nx
            self.far_crop_w = ((self.far_nc_w - 1) * 3 + 1) - ny
            t1 = torch.tensor([1.0 / 3.0, 2.0 / 3.0, 1.0, 2.0 / 3.0, 1.0 / 3.0], dtype=torch.float32)
            tent2d = (t1[:, None] * t1[None, :]).view(1, 1, 5, 5).repeat(self.n_comp * L, 1, 1, 1)
            self.register_buffer("tent_up_w", tent2d, persistent=False)
            self.register_buffer("box_far_k", torch.full((D_ref, 1, 9, 9), 1.0 / 81.0, dtype=torch.float32), persistent=False)
        else:
            self.far_dil = 9

        r_far = int(math.ceil(max(nx, ny) / 9.0))
        self.r_far = r_far
        kf_sz = 2 * r_far + 1
        offs_f = np.arange(-r_far, r_far + 1, dtype=np.float64)
        duf, dvf = np.meshgrid(offs_f, offs_f, indexing="ij")
        far_mask = ~((np.abs(duf) <= 1) & (np.abs(dvf) <= 1))
        hf = 4.5 * self.cell_xy
        k_far = np.zeros((self.n_comp, L, D_ref, kf_sz, kf_sz), dtype=np.float32)
        du_f = np.broadcast_to(duf[None, :, :] * (9.0 * self.cell_xy), (L, kf_sz, kf_sz))
        dv_f = np.broadcast_to(dvf[None, :, :] * (9.0 * self.cell_xy), (L, kf_sz, kf_sz))
        for j in range(D_ref):
            dz_j = float(z_edges_np[j + 1] - z_edges_np[j])
            w1_j = z_edges_np[j] - h_np  # (L,)
            w1_j = np.where(np.abs(w1_j) < 1e-4, np.where(w1_j >= 0.0, 1e-4, -1e-4), w1_j)
            r_f = np.stack([du_f, dv_f, np.broadcast_to(-w1_j[:, None, None], (L, kf_sz, kf_sz))], axis=-1)
            vals = _eval_pohanka_components(r_f, -hf, hf, -hf, hf, 0.0, dz_j, self.components)
            vals = np.where(far_mask[None, None, :, :], vals, 0.0)
            k_far[:, :, j] = vals[:, :, ::-1, ::-1].astype(np.float32)

        k_far_flat = torch.from_numpy(k_far.reshape(self.n_comp * L, D_ref, kf_sz, kf_sz))
        self.register_buffer("k_far", k_far_flat, persistent=False)
        self.register_buffer(
            "k_far_t", k_far_flat.flip(-2, -1).transpose(0, 1).contiguous(), persistent=False,
        )
        k_mf_abs_sum = (
            (k_mid_flat.abs().sum(dim=(-2, -1)) + k_far_flat.abs().sum(dim=(-2, -1)))
            .reshape(self.n_comp, L, D_ref)
            .permute(0, 2, 1)
            .contiguous()
        )
        self.register_buffer("k_mf_abs_sum", k_mf_abs_sum, persistent=False)  # (C, D_ref, L)

    def _aspect_and_h_weights(self, z_obs_clip: torch.Tensor, aspect: torch.Tensor):
        wa = _build_knot_weights_v6(aspect.reshape(-1).clamp(0.55, 1.40), self.aspect_knots).view(-1, self.n_a, 1, 1)
        wh = _build_knot_weights_v6(z_obs_clip.squeeze(1), self.h_knots).permute(0, 3, 1, 2).contiguous()
        return wa, wh

    def _self_kernel_voxel(self, z_obs_clip: torch.Tensor, aspect: torch.Tensor, wa: torch.Tensor) -> torch.Tensor:
        """Returns ``(B, n_comp, D, H, W)`` self-column Pohanka kernel (strictly <=5D, CoreML ANE safe)."""
        b, _, h, w = z_obs_clip.shape
        d = self.nz
        w_top = ((self.z0_ref + self.z_idx * self.dz_ref) * aspect - z_obs_clip).clamp(0.05, 2800.0)
        u_top = w_top / (w_top + self.self_c)
        ws_self = _build_knot_weights_v6(u_top, self.u_self_knots)  # (B, D, H, W, 32)
        wa_b = wa.reshape(b, 1, self.n_a, 1)
        k_self_b = (wa_b * self.k_self.unsqueeze(0)).sum(dim=2)  # (B, C, 32)
        out_flat = torch.bmm(ws_self.reshape(b, d * h * w, -1), k_self_b.transpose(1, 2))  # (B, D*H*W, C)
        return out_flat.transpose(1, 2).reshape(b, self.n_comp, d, h, w)

    def prepare_geometry(self, z_obs_m: torch.Tensor, aspect: torch.Tensor) -> dict[str, torch.Tensor]:
        """Precompute scene-only knot weights, self kernel, rebin matrix, and aspect-blended 9x9 near kernel."""
        B = z_obs_m.shape[0]
        z_obs_clip = z_obs_m.clamp(-500.0, 500.0)
        wa, wh = self._aspect_and_h_weights(z_obs_clip, aspect)
        self_k = self._self_kernel_voxel(z_obs_clip, aspect, wa)
        Wz = _rebin_matrix_relu(
            self.z_k_idx, aspect, self.dz_ref, self.z_ref_lo, self.z_ref_hi, self.z_ref_dz, self.z0_ref,
        )
        kb = torch.matmul(wa.reshape(B, self.n_a), self.k_near_mat).reshape(
            B, self.n_comp * self.L, self.nz, 9, 9,
        )
        return {"wa": wa, "wh": wh, "self_k": self_k, "Wz": Wz, "kb": kb}

    @staticmethod
    def _tile_geometry_2x(geom: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        if geom["kb"].shape[0] == 1:
            return geom
        return {
            k: v.repeat(2, *([1] * (v.ndim - 1)))
            for k, v in geom.items()
            if isinstance(v, torch.Tensor)
        }

    def forward(
        self,
        rho: torch.Tensor,
        z_obs_m: torch.Tensor,
        aspect: torch.Tensor,
        geom: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Evaluate ``(B, n_comp, H, W)`` Pohanka FTG components in Eotvos."""
        if rho.dim() == 5:
            rho = rho.squeeze(1)
        B, D, H, W = rho.shape
        C = self.n_comp
        if geom is None:
            geom = self.prepare_geometry(z_obs_m, aspect)
        wh = geom["wh"]
        self_k = geom["self_k"]
        Wz = geom["Wz"]
        kb = geom["kb"]

        # Self-column contribution
        g_self = (rho.unsqueeze(1) * self_k).sum(dim=2)  # (B, C, H, W)

        # Aspect-preblended near-field 9x9 (5x fewer MACs than unblended n_a*L conv)
        if kb.shape[0] == 1:
            g_near_all = F.conv2d(rho, kb.reshape(self.n_comp * self.L, self.nz, 9, 9), padding=4).reshape(B, self.n_comp, self.L, H, W)
        else:
            g_near_all = F.conv2d(
                rho.reshape(1, B * D, H, W), kb.reshape(B * C * self.L, D, 9, 9), padding=4, groups=B,
            ).reshape(B, C, self.L, H, W)
        g_near = (g_near_all * wh.unsqueeze(1)).sum(dim=2)  # (B, C, H, W)

        # Mid-field 9x9 dilated-3 + Stride-3 tent-upsampled far-field on reference depth bins
        rho_ref = torch.matmul(Wz, rho.reshape(B, D, H * W)).reshape(B, self.D_ref, H, W)
        p_mid = F.avg_pool2d(F.pad(rho_ref, (2, 2, 2, 2), mode="constant", value=0.0), 3, stride=1, padding=0)
        g_mid_all = F.conv2d(p_mid, self.k_mid, padding=11, dilation=3)

        if self.use_far_stride3:
            r_pad = F.pad(rho_ref, (10, self.far_pad_rb_w, 10, self.far_pad_rb_h), mode="constant", value=0.0)
            p_far = F.conv2d(r_pad, self.box_far_k, stride=3, padding=0, groups=self.D_ref)
            g_far_c = F.conv2d(p_far, self.k_far, padding=self.far_dil * self.r_far - 2, dilation=self.far_dil)
            g_far_all = F.conv_transpose2d(
                g_far_c, self.tent_up_w, stride=3, padding=2, groups=C * self.L,
            )[:, :, :H, :W]
        else:
            p_far = F.avg_pool2d(F.pad(rho_ref, (4, 4, 4, 4), mode="constant", value=0.0), 9, stride=1, padding=0)
            g_far_all = F.conv2d(p_far, self.k_far, padding=9 * self.r_far, dilation=9)

        g_mf = ((g_mid_all + g_far_all).reshape(B, C, self.L, H, W) * wh.unsqueeze(1)).sum(dim=2)
        return g_self + g_near + g_mf

    def adjoint(
        self,
        y: torch.Tensor,
        z_obs_m: torch.Tensor,
        aspect: torch.Tensor,
        geom: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Exact transpose adjoint ``G^T y`` mapping ``(B, n_comp, H, W) -> (B, D, H, W)``."""
        B, C, H, W = y.shape
        D = self.nz
        if geom is None:
            geom = self.prepare_geometry(z_obs_m, aspect)
        wh = geom["wh"]
        self_k = geom["self_k"]
        Wz = geom["Wz"]
        kb = geom["kb"]
        kb_t = geom.get("kb_t")
        if kb_t is None:
            kb_t = kb.flip(-2, -1).transpose(1, 2).contiguous()
            geom["kb_t"] = kb_t

        # Self-column adjoint
        adj_self = (y.unsqueeze(2) * self_k).sum(dim=1)  # (B, D, H, W)

        # Shared weighted elevation channels for near + mid + far adjoints
        y_pl = (y.unsqueeze(2) * wh.unsqueeze(1)).reshape(B, C * self.L, H, W)
        if kb_t.shape[0] == 1:
            adj_near = F.conv2d(y_pl, kb_t.reshape(self.nz, self.n_comp * self.L, 9, 9), padding=4)
        else:
            adj_near = F.conv2d(
                y_pl.reshape(1, B * C * self.L, H, W), kb_t.reshape(B * D, C * self.L, 9, 9), padding=4, groups=B,
            ).reshape(B, D, H, W)

        # Mid-field + Far-field adjoint
        am_pad = F.pad(F.conv2d(y_pl, self.k_mid_t, padding=13, dilation=3), (2, 2, 2, 2), mode="constant", value=0.0)
        adj_mid_ref = F.avg_pool2d(am_pad, 3, stride=1, padding=0)[:, :, 2:-2, 2:-2]

        if self.use_far_stride3:
            y_full = F.pad(y_pl, (0, self.far_crop_w, 0, self.far_crop_h), mode="constant", value=0.0)
            y_c = F.conv2d(y_full, self.tent_up_w, stride=3, padding=2, groups=C * self.L)
            adj_far_c = F.conv2d(y_c, self.k_far_t, padding=self.far_dil * self.r_far + 2, dilation=self.far_dil)
            adj_far_ref = F.conv_transpose2d(
                adj_far_c, self.box_far_k, stride=3, padding=0, groups=self.D_ref,
            )[:, :, 10:10 + H, 10:10 + W]
        else:
            af_pad = F.pad(
                F.conv2d(y_pl, self.k_far_t, padding=9 * self.r_far, dilation=9),
                (8, 8, 8, 8), mode="constant", value=0.0,
            )
            adj_far_ref = F.avg_pool2d(af_pad, 9, stride=1, padding=0)[:, :, 4:-4, 4:-4]

        adj_mf = torch.matmul(Wz.transpose(1, 2), (adj_mid_ref + adj_far_ref).reshape(B, self.D_ref, H * W)).reshape(B, D, H, W)
        return adj_self + adj_near + adj_mf

    def sensitivity_norm(
        self,
        valid_mask: torch.Tensor,
        z_obs_m: torch.Tensor,
        aspect: torch.Tensor,
        geom: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Strictly-positive L1 column sensitivity ``sum_c |G_c|^T(valid_mask)`` (never cancels for odd kernels)."""
        B, _, H, W = valid_mask.shape
        D = self.nz
        if geom is None:
            z_obs_clip = z_obs_m.clamp(-500.0, 500.0)
            wa, wh = self._aspect_and_h_weights(z_obs_clip, aspect)
            self_k = self._self_kernel_voxel(z_obs_clip, aspect, wa)
            Wz = _rebin_matrix_relu(
                self.z_k_idx, aspect, self.dz_ref, self.z_ref_lo, self.z_ref_hi, self.z_ref_dz, self.z0_ref,
            )
        else:
            wa, wh, self_k, Wz = geom["wa"], geom["wh"], geom["self_k"], geom["Wz"]
        bg = wh.shape[0]
        wah = (wa.unsqueeze(2) * wh.unsqueeze(1)).reshape(bg, self.n_a * self.L, H * W)
        wh_flat = wh.reshape(bg, self.L, H * W)

        s_self = _abs_coreml(self_k).sum(dim=1) * valid_mask
        vm_near = F.avg_pool2d(valid_mask, 5, stride=1, padding=2)
        k_near_sum_c = self.k_near_abs_sum.sum(dim=0)  # (D, n_a*L)
        s_near = torch.matmul(k_near_sum_c, wah).reshape(bg, D, H, W) * vm_near

        vm_mf = F.avg_pool2d(valid_mask, 9, stride=1, padding=4)
        k_mf_sum_c = self.k_mf_abs_sum.sum(dim=0)  # (D_ref, L)
        s_mf_ref = torch.matmul(k_mf_sum_c, wh_flat).reshape(bg, self.D_ref, H, W) * vm_mf
        s_mf = torch.matmul(Wz.transpose(1, 2), s_mf_ref.reshape(B, self.D_ref, H * W)).reshape(B, D, H, W)
        return s_self + s_near + s_mf


class JointGravityFTGAmplitudeProjector(nn.Module):
    """Modality-gated closed-form 2x2 polarity amplitude calibration jointly fitting ``(g_z, g_zz)``.

    Reduces bit-identically to v12's ``PolarityAmplitudeProjector`` when ``valid_mask_ftg == 0``,
    projects cleanly onto ``g_zz`` alone when ``valid_mask_gz == 0``, and combines both via a
    learned relative FTG weight when both modalities are present. Strictly FP16 & CoreML safe.
    """

    def __init__(self, init_gate: float = 0.50, init_ftg_weight: float = 0.50,
                 reg: float = 0.08, max_delta: float = 0.40):
        super().__init__()
        self.reg = float(reg)
        self.max_delta = float(max_delta)
        self.gate_logit = nn.Parameter(torch.tensor(math.log(init_gate / (1.0 - init_gate))))
        self.ftg_weight_logit = nn.Parameter(torch.tensor(math.log(init_ftg_weight / (1.0 - init_ftg_weight))))

    def forward(
        self,
        pred: torch.Tensor,
        g_op: OddPyramidGravity,
        bp_op: BorderProjectorConv,
        gn_eff: torch.Tensor,
        d_nuis: torch.Tensor | None,
        s_gz: torch.Tensor,
        w_bp: torch.Tensor,
        valid_mask_gz: torch.Tensor,
        z_obs_gz_m: torch.Tensor,
        ftg_op: OddPyramidPohankaFTG | None,
        gzz_n: torch.Tensor | None,
        s_ftg: torch.Tensor | None,
        valid_mask_ftg: torch.Tensor | None,
        z_obs_ftg_m: torch.Tensor | None,
        aspect: torch.Tensor,
        mask: torch.Tensor,
        g_geom: dict[str, torch.Tensor] | None = None,
        ftg_geom: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        from v12.blocks import project_polarity_amplitude

        return project_polarity_amplitude(
            pred, g_op, bp_op, gn_eff, d_nuis, s_gz, w_bp, valid_mask_gz, z_obs_gz_m, aspect, mask,
            gate_logit=self.gate_logit, reg=self.reg, max_delta=self.max_delta, g_geom=g_geom,
            ftg_op=ftg_op, gzz_n=gzz_n, s_ftg=s_ftg, valid_mask_ftg=valid_mask_ftg,
            z_obs_ftg_m=z_obs_ftg_m, ftg_geom=ftg_geom,
            ftg_weight=(2.0 * torch.sigmoid(self.ftg_weight_logit)),
        )
