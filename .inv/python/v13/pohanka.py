"""Analytical Pohanka (1988, 1998) gravity gradient tensor (FTG / AGG) forward physics for v13.

Matches Mod3D's C++ ``pfld::Facet::FldVladoGrd`` (``pfld/include/pfld/facet.hpp``) verbatim:
  * Exact singularity-free line-integral evaluation on arbitrary planar polygon facets and
    6-face right rectangular voxel prisms (finite everywhere, including on faces/edges/corners).
  * Exact Laplace tracelessness (|gxx + gyy + gzz| <= 1e-12 E) and derivative consistency with
    ``prism_gz`` (gzz = d(gz)/dz, gxz = d(gz)/dx, gyz = d(gz)/dy).
  * Length-scale invariant Eotvos units (1 E = 1e-9 s^-2 = 1e-4 mGal/m; scales as G * rho ~ L^0).
  * Canonical 5-component traceless Marussi basis:
        [0] g_zz                          (vertical gradient; regional-drift anchor)
        [1] g_xz                          (x-derivative of gz)
        [2] g_yz                          (y-derivative of gz)
        [3] g_uv = 0.5 * (g_xx - g_yy)    (differential curvature; Falcon AGG native)
        [4] g_xy                          (cross curvature; Falcon AGG native)
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

# Same gravitational constant as pfld::constants::G<double> (6.67430e-11 m^3 kg^-1 s^-2).
# Density in g/cm^3 -> 1000 kg/m^3; 1 Eotvos = 1e-9 s^-2 -> 66.7430 E per (g/cm^3).
G_SI = 6.67430e-11
G_EOTVOS = G_SI * 1000.0 * 1e9  # 66.7430 E / (g/cm^3)

FTG_COMPONENT_NAMES = ("g_zz", "g_xz", "g_yz", "g_uv", "g_xy")


def pohanka_facet_grad(
    r_obs: np.ndarray,
    pts: np.ndarray,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact vectorized port of ``pfld::Facet::FldVladoGrd`` for unit density contrast (1 g/cm^3).

    Args:
        r_obs: Observation points ``(..., 3)`` in metres.
        pts: Polygon vertices ``(K, 3)`` in metres, ordered so ``n = unit((p0 - p1) x (p1 - p2))``
             points outward from the source body (matching ``pfld::Facet::Init``).
        eps: Singularity regularization matching ``pfld::constants::eps`` (default ``1e-12``).

    Returns:
        Tuple ``(gxx, gyy, gzz, gxy, gxz, gyz)`` in Eotvos per (g/cm^3), each of shape ``r_obs.shape[:-1]``.
    """
    r_obs = np.asarray(r_obs, dtype=np.float64)
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 3:
        raise ValueError(f"pts must have shape (K>=3, 3), got {pts.shape}")

    n = np.cross(pts[0] - pts[1], pts[1] - pts[2])
    n_norm = float(np.linalg.norm(n))
    if n_norm == 0.0:
        zeros = np.zeros(r_obs.shape[:-1], dtype=np.float64)
        return zeros, zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy(), zeros.copy()
    n = n / n_norm

    # Edge geometry matching pfld::Facet::Init: L[i] = pts[i+1] - pts[i], mi = unit(L), ni = mi x n
    nxt = np.roll(pts, -1, axis=0)
    L_vec = nxt - pts
    d_len = np.linalg.norm(L_vec, axis=1)
    mi = L_vec / d_len[:, None]
    ni = np.cross(mi, n[None, :])

    # Signed perpendicular distance Z = n . (p0 - r)
    Z = np.einsum("...j,j->...", pts[0] - r_obs, n)
    z = np.abs(Z)
    # Match pfld::sign(x): x < 0 -> -1, x > 0 -> +1, x == 0 -> 0 (or +1 for Z==0 where A*e -> 0)
    e = np.where(Z > 0.0, 1.0, np.where(Z < 0.0, -1.0, 0.0))
    z_eps = z + float(eps)

    tmp_fg = np.zeros(r_obs.shape, dtype=np.float64)
    for i in range(pts.shape[0]):
        tmp = pts[i] - r_obs
        u = np.einsum("...j,j->...", tmp, mi[i])
        d = d_len[i]
        v = u + d
        w = np.einsum("...j,j->...", tmp, ni[i])

        W2 = w * w + z_eps * z_eps
        U = np.sqrt(u * u + W2)
        V = np.sqrt(v * v + W2)
        TT = U + V
        A = -np.arctan((2.0 * w * d) / (TT * TT - (v - u) * (v - u) + 2.0 * TT * z_eps))

        su = np.where(u > 0.0, 1.0, np.where(u < 0.0, -1.0, 0.0))
        sv = np.where(v > 0.0, 1.0, np.where(v < 0.0, -1.0, 0.0))
        same = (su == sv)
        L_same = sv * np.log((V + np.abs(v)) / np.maximum(U + np.abs(u), 1e-300))
        L_diff = np.log(np.maximum((V + np.abs(v)) * (U + np.abs(u)), 1e-300) / np.maximum(W2, 1e-300))
        L = np.where(same, L_same, L_diff)

        tmp_fg += L[..., None] * ni[i] + (2.0 * e * A)[..., None] * n

    tmp_fg *= G_EOTVOS
    gxx = tmp_fg[..., 0] * n[0]
    gyy = tmp_fg[..., 1] * n[1]
    gzz = tmp_fg[..., 2] * n[2]
    gxy = 0.5 * (tmp_fg[..., 0] * n[1] + tmp_fg[..., 1] * n[0])
    gxz = 0.5 * (tmp_fg[..., 0] * n[2] + tmp_fg[..., 2] * n[0])
    gyz = 0.5 * (tmp_fg[..., 1] * n[2] + tmp_fg[..., 2] * n[1])
    return gxx, gyy, gzz, gxy, gxz, gyz


def pohanka_prism_grad(
    r_obs: np.ndarray,
    x1: float,
    x2: float,
    y1: float,
    y2: float,
    z1: float,
    z2: float,
    eps: float = 1e-12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact 6-face Pohanka Marussi tensor ``(gxx, gyy, gzz, gxy, gxz, gyz)`` [E / (g/cm^3)].

    Evaluates the unit-density prism ``[x1, x2] x [y1, y2] x [z1, z2]`` at observation coordinates
    ``r_obs`` of shape ``(..., 3)`` (z down, right-handed Cartesian frame).
    """
    r_obs = np.asarray(r_obs, dtype=np.float64)
    center = np.array([0.5 * (x1 + x2), 0.5 * (y1 + y2), 0.5 * (z1 + z2)], dtype=np.float64)
    raw_faces = (
        ((x1, y1, z1), (x2, y1, z1), (x2, y2, z1), (x1, y2, z1)),
        ((x1, y1, z2), (x1, y2, z2), (x2, y2, z2), (x2, y1, z2)),
        ((x1, y1, z1), (x1, y2, z1), (x1, y2, z2), (x1, y1, z2)),
        ((x2, y1, z1), (x2, y1, z2), (x2, y2, z2), (x2, y2, z1)),
        ((x1, y1, z1), (x1, y1, z2), (x2, y1, z2), (x2, y1, z1)),
        ((x1, y2, z1), (x2, y2, z1), (x2, y2, z2), (x1, y2, z2)),
    )
    acc = [np.zeros(r_obs.shape[:-1], dtype=np.float64) for _ in range(6)]
    for face in raw_faces:
        pts = np.asarray(face, dtype=np.float64)
        n = np.cross(pts[0] - pts[1], pts[1] - pts[2])
        if float(np.dot(n, pts.mean(axis=0) - center)) < 0.0:
            pts = pts[::-1].copy()
        res = pohanka_facet_grad(r_obs, pts, eps=eps)
        for k in range(6):
            acc[k] += res[k]
    return acc[0], acc[1], acc[2], acc[3], acc[4], acc[5]


def pohanka_prism_grad_independent(
    r_obs: np.ndarray,
    x1: float,
    x2: float,
    y1: float,
    y2: float,
    z1: float,
    z2: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """Return the 5 independent traceless FTG components ``[g_zz, g_xz, g_yz, g_uv, g_xy]`` [E/(g/cm^3)].

    Shape is ``(5, *r_obs.shape[:-1])``.
    """
    gxx, gyy, gzz, gxy, gxz, gyz = pohanka_prism_grad(r_obs, x1, x2, y1, y2, z1, z2, eps=eps)
    guv = 0.5 * (gxx - gyy)
    return np.stack([gzz, gxz, gyz, guv, gxy], axis=0)


def _pohanka_plane_quadrant_symmetry(
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    dz: float,
    w1: float,
    eps: float = 1e-12,
) -> np.ndarray:
    """Compute full ``(5, 2*nx-1, 2*ny-1)`` Pohanka prism plane using exact 4-quadrant parity.

    The source prism sits at ``[-dx/2, +dx/2] x [-dy/2, +dy/2] x [0, dz]`` and observation offsets
    are ``r_obs = (+di * dx, +dj * dy, -w1)`` where ``di = i_obs - i_src in [-(nx-1)..nx-1]``,
    ``dj = j_obs - j_src in [-(ny-1)..ny-1]``, and ``w1 = iz * dz - z_obs`` (positive when station
    is above the prism).

    Parity under ``(x -> -x, y -> -y)``:
        g_zz : (+, +)    g_xz : (-, +)    g_yz : (+, -)
        g_uv : (+, +)    g_xy : (-, -)
    """
    di_pos = np.arange(nx, dtype=np.float64) * dx
    dj_pos = np.arange(ny, dtype=np.float64) * dy
    xg, yg = np.meshgrid(di_pos, dj_pos, indexing="ij")
    r_q = np.stack([xg, yg, np.full_like(xg, -float(w1))], axis=-1)
    q = pohanka_prism_grad_independent(r_q, -0.5 * dx, 0.5 * dx, -0.5 * dy, 0.5 * dy, 0.0, dz, eps=eps)

    full = np.empty((5, 2 * nx - 1, 2 * ny - 1), dtype=np.float64)
    sx = (1.0, -1.0, 1.0, 1.0, -1.0)
    sy = (1.0, 1.0, -1.0, 1.0, -1.0)
    cx, cy = nx - 1, ny - 1
    for c in range(5):
        qc = q[c]
        # Quadrant (+x, +y): di in [0..nx-1], dj in [0..ny-1]
        full[c, cx:, cy:] = qc
        # Quadrant (-x, +y): di in [-(nx-1)..-1], dj in [0..ny-1]
        if nx > 1:
            full[c, :cx, cy:] = sx[c] * qc[1:][::-1, :]
        # Quadrant (+x, -y): di in [0..nx-1], dj in [-(ny-1)..-1]
        if ny > 1:
            full[c, cx:, :cy] = sy[c] * qc[:, 1:][:, ::-1]
        # Quadrant (-x, -y): di in [-(nx-1)..-1], dj in [-(ny-1)..-1]
        if nx > 1 and ny > 1:
            full[c, :cx, :cy] = (sx[c] * sy[c]) * qc[1:, 1:][::-1, ::-1]
    return full


class TerrainPohankaFTGOperator:
    """Differentiable draped-terrain Pohanka FTG operator using compressed unique-plane 2D FFTs.

    Mirrors ``TerrainGravityOperator`` in ``forward.py`` but computes all 5 independent traceless
    Marussi gradient tensor components ``[g_zz, g_xz, g_yz, g_uv, g_xy]`` in Eotvos using exact
    6-face Pohanka analytical kernels. Stores only unique ``w1 = iz * dz - h_k`` FFT planes
    (~9x smaller RAM than expanding ``(K, nz)``), and supports exact PyTorch autograd through the
    FFT convolution and linear vertical level interpolation.
    """

    def __init__(
        self,
        nx: int,
        ny: int,
        nz: int,
        dx: float = 50.0,
        dy: float = 50.0,
        dz: float = 50.0,
        h_min: float = -220.0,
        h_max: float | None = None,
        step: float | None = None,
        eps: float = 1e-12,
    ):
        self.nx, self.ny, self.nz = int(nx), int(ny), int(nz)
        self.dx, self.dy, self.dz = float(dx), float(dy), float(dz)
        # Default dz/4 (12.5 m) gives <0.1% interpolation error at airborne clearances (>=25 m)
        # while halving kernel RAM; pass step=dz/8 for ground-clearance parity with TerrainGravityOperator.
        self.step = float(step if step is not None else dz / 4.0)
        h_max_eff = float(h_max if h_max is not None else 0.25 * nz * dz + 1.0)
        n_above = max(2, int(np.ceil(max(0.0, -0.35 - float(h_min)) / self.step)))
        self.h0 = -0.35 - n_above * self.step
        self.n_levels = int(np.ceil((h_max_eff - self.h0) / self.step)) + 2
        self.px, self.py = 2 * self.nx, 2 * self.ny
        self.pyh = self.py // 2 + 1

        di = np.arange(-(self.nx - 1), self.nx)
        dj = np.arange(-(self.ny - 1), self.ny)
        ix = (di % self.px)[:, None]
        iy = (dj % self.py)[None, :]

        levels = self.h0 + self.step * np.arange(self.n_levels, dtype=np.float64)
        w1_all = np.arange(self.nz, dtype=np.float64)[None, :] * self.dz - levels[:, None]  # (K, nz)
        keys = np.round(w1_all / self.step * 1e3).astype(np.int64)
        uniq, inv = np.unique(keys, return_inverse=True)
        inv = inv.reshape(self.n_levels, self.nz)  # (K, nz) -> index into [0..U-1]

        n_u = len(uniq)
        khat_u = np.empty((5, n_u, self.px, self.pyh), dtype=np.complex128)
        for idx_u, u in enumerate(uniq):
            w1 = float(u) * self.step / 1e3
            planes = _pohanka_plane_quadrant_symmetry(
                self.nx, self.ny, self.dx, self.dy, self.dz, w1, eps=eps,
            )  # (5, 2nx-1, 2ny-1)
            for c in range(5):
                kpad = np.zeros((self.px, self.py), dtype=np.float64)
                kpad[ix, iy] = np.nan_to_num(planes[c])
                khat_u[c, idx_u] = np.fft.rfft2(kpad)

        # Compact unique-plane layout: (5, U, F) float32 real & imag
        kf = khat_u.reshape(5, n_u, self.px * self.pyh)
        self.k_re_u = torch.from_numpy(np.ascontiguousarray(kf.real, dtype=np.float32))
        self.k_im_u = torch.from_numpy(np.ascontiguousarray(kf.imag, dtype=np.float32))
        self.inv_idx = torch.from_numpy(np.ascontiguousarray(inv, dtype=np.int64))

    def to(self, device):
        self.k_re_u = self.k_re_u.to(device)
        self.k_im_u = self.k_im_u.to(device)
        self.inv_idx = self.inv_idx.to(device)
        return self

    def __call__(self, rho: torch.Tensor, z_obs: torch.Tensor, level_stride: int = 1) -> torch.Tensor:
        """Compute draped 5-component FTG tensor ``[g_zz, g_xz, g_yz, g_uv, g_xy]`` in Eotvos.

        Args:
            rho: Density contrast ``(B, 1, nz, nx, ny)`` or ``(B, C, nz, nx, ny)`` [g/cm^3].
            z_obs: Draped observation depth ``(B, nx, ny)`` [m, z down; negative above grid top].
            level_stride: Optional vertical level stride for faster coarse loss evaluation.

        Returns:
            If ``C == 1``: tensor of shape ``(B, 5, nx, ny)`` [Eotvos].
            If ``C > 1``: tensor of shape ``(B, C, 5, nx, ny)`` [Eotvos].
        """
        b, c_in = rho.shape[0], rho.shape[1]
        s_lvl = max(1, int(level_stride))
        eff_step = self.step * s_lvl
        max_idx = (self.n_levels - 1) // s_lvl
        pos = ((z_obs - self.h0) / eff_step).clamp(0.0, max_idx - 1e-4)
        i0 = torch.floor(pos)
        frac = (pos - i0).view(b, 1, 1, self.nx, self.ny)
        i0_long = i0.long()
        kmin = int(i0_long.amin().item())
        kmax = min(max_idx, int(i0_long.amax().item()) + 1)

        lvl_ids = torch.arange(kmin * s_lvl, kmax * s_lvl + 1, s_lvl, device=self.inv_idx.device)
        inv_sub = self.inv_idx[lvl_ids]  # (K', nz)
        k_cnt = int(inv_sub.shape[0])
        bc = b * c_in

        x = rho.reshape(bc, self.nz, self.nx, self.ny)
        x = F.pad(x, (0, self.py - self.ny, 0, self.px - self.nx))
        xf = torch.fft.rfft2(x).reshape(bc, self.nz, -1).permute(2, 0, 1)  # (F, B*C, nz)
        x_cat = torch.cat([xf.real, xf.imag], dim=1)                        # (F, 2*B*C, nz)

        j0 = (i0_long - kmin).view(b, 1, 1, self.nx, self.ny).expand(b, c_in, 1, self.nx, self.ny)
        inv_flat = inv_sub.reshape(-1)  # (K' * nz)

        comp_outs = []
        for comp in range(5):
            # Gather active (K', nz, F) -> (F, nz, K') for batched real matmul
            kr = self.k_re_u[comp, inv_flat].view(k_cnt, self.nz, -1).permute(2, 1, 0)
            ki = self.k_im_u[comp, inv_flat].view(k_cnt, self.nz, -1).permute(2, 1, 0)
            m_re = torch.bmm(x_cat, kr)
            m_im = torch.bmm(x_cat, ki)
            dr = m_re[:, :bc] - m_im[:, bc:]
            di = m_im[:, :bc] + m_re[:, bc:]
            df = torch.complex(dr, di).permute(1, 2, 0).reshape(bc, k_cnt, self.px, self.pyh)
            d = torch.fft.irfft2(df, s=(self.px, self.py))[:, :, : self.nx, : self.ny]
            d = d.view(b, c_in, k_cnt, self.nx, self.ny)
            lo = torch.gather(d, 2, j0)
            hi = torch.gather(d, 2, j0 + 1)
            comp_outs.append((lo * (1.0 - frac) + hi * frac).squeeze(2))  # (B, C, nx, ny)

        out = torch.stack(comp_outs, dim=2)  # (B, C, 5, nx, ny)
        return out[:, 0] if c_in == 1 else out

    def forward_numpy(self, rho: np.ndarray, z_obs: np.ndarray) -> np.ndarray:
        """Evaluate single ``(nz, nx, ny)`` volume -> ``(5, nx, ny)`` Eotvos array."""
        with torch.no_grad():
            dev = self.k_re_u.device
            r = torch.from_numpy(np.ascontiguousarray(rho, dtype=np.float32))[None, None].to(dev)
            z = torch.from_numpy(np.ascontiguousarray(z_obs, dtype=np.float32))[None].to(dev)
            return self(r, z)[0].cpu().numpy()


def apply_d4_ftg_tensor(ftg: torch.Tensor, k: int = 0, flip: bool = False) -> torch.Tensor:
    """Exact rank-2 D4 equivariant transformation of ``[g_zz, g_xz, g_yz, g_uv, g_xy]``.

    Matches ``dataset.augment_d4`` ordering exactly:
      1. ``k`` counterclockwise 90-degree rotations ``torch.rot90(..., k, dims=(-2, -1))``
         where each 90-deg step maps ``(x', y') = (-y, +x)`` so:
             g_zz -> g_zz,  (g_xz, g_yz) -> (-g_yz, +g_xz),  (g_uv, g_xy) -> (-g_uv, -g_xy).
      2. Optional y-axis reflection ``torch.flip(..., dims=(-1,))``
         mapping ``(x', y') = (+x, -y)`` so:
             g_zz -> g_zz,  g_xz -> +g_xz,  g_yz -> -g_yz,  g_uv -> +g_uv,  g_xy -> -g_xy.

    Args:
        ftg: Tensor of shape ``(..., 5, nx, ny)`` ordered ``[g_zz, g_xz, g_yz, g_uv, g_xy]``.
    """
    k_mod = int(k) % 4
    out = ftg
    if k_mod:
        out = torch.rot90(out, k_mod, dims=(-2, -1))
        gzz, gxz, gyz, guv, gxy = out.unbind(dim=-3)
        if k_mod == 1:
            out = torch.stack([gzz, -gyz, gxz, -guv, -gxy], dim=-3)
        elif k_mod == 2:
            out = torch.stack([gzz, -gxz, -gyz, guv, gxy], dim=-3)
        else:  # k_mod == 3
            out = torch.stack([gzz, gyz, -gxz, -guv, -gxy], dim=-3)
    if flip:
        out = torch.flip(out, dims=(-1,))
        gzz, gxz, gyz, guv, gxy = out.unbind(dim=-3)
        out = torch.stack([gzz, gxz, -gyz, guv, -gxy], dim=-3)
    return out


@torch.no_grad()
def simulate_airborne_ftg_noise(
    ftg_clean: torch.Tensor,
    noise_e_range: tuple[float, float] = (1.5, 6.0),
    line_drift_prob: float = 0.35,
    seed: int | None = None,
) -> torch.Tensor:
    """Add realistic Falcon Plus / Bell eFTG airborne noise [Eotvos] to clean ``(B, 5, nx, ny)`` FTG.

    Combines band-limited instrument white+correlated noise (default 1.5-6.0 E RMS, with slightly
    lower noise on ``g_uv, g_xy`` and realistic ~1.2x higher noise on reconstructed/measured ``g_zz``)
    and optional flight-line levelling streaks.
    """
    b, n_comp, nx, ny = ftg_clean.shape
    if n_comp != 5:
        raise ValueError(f"Expected 5 FTG components, got {n_comp}")
    dev, dtype = ftg_clean.device, ftg_clean.dtype
    gen = torch.Generator(device="cpu").manual_seed(int(seed)) if seed is not None else None

    def _randn(shape):
        if gen is None:
            return torch.randn(shape, device=dev, dtype=dtype)
        return torch.randn(shape, generator=gen, dtype=dtype).to(dev)

    def _rand(shape):
        if gen is None:
            return torch.rand(shape, device=dev, dtype=dtype)
        return torch.rand(shape, generator=gen, dtype=dtype).to(dev)

    lo, hi = float(noise_e_range[0]), float(noise_e_range[1])
    sigma_base = lo + (hi - lo) * _rand((b, 1, 1, 1))
    # Component noise scaling matching real FTG / AGG systems: [g_zz, g_xz, g_yz, g_uv, g_xy]
    comp_scale = torch.tensor([1.15, 1.00, 1.00, 0.75, 0.75], device=dev, dtype=dtype).view(1, 5, 1, 1)

    raw = _randn((b, 5, nx, ny))
    # Mild 3x3 spatial correlation representing airborne low-pass filtering (~150-200 m wavelength)
    corr = F.avg_pool2d(F.pad(raw, (1, 1, 1, 1), mode="reflect"), kernel_size=3, stride=1) * 3.0
    n_field = 0.65 * raw + 0.35 * corr
    n_field = n_field / n_field.std(dim=(2, 3), keepdim=True).clamp_min(1e-6)
    noisy = ftg_clean + n_field * (sigma_base * comp_scale)

    if line_drift_prob > 0.0:
        u_line = _rand((b,))
        u_axis = _rand((b,))
        for i in range(b):
            if float(u_line[i].item()) >= line_drift_prob:
                continue
            s_l = 0.40 * sigma_base[i] * comp_scale[0]  # (5, 1, 1)
            if float(u_axis[i].item()) < 0.5:
                drift = _randn((5, nx, 1)) * s_l
            else:
                drift = _randn((5, 1, ny)) * s_l
            noisy[i].add_(drift)

    return noisy
