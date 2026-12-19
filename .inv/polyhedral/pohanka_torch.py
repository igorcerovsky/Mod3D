"""Exact, autograd-differentiable Pohanka (1988) analytical gravity for 3D triangle meshes.

Vectorized PyTorch port of Mod3D's ``pfld::Facet::FldVlado`` / ``Fld_Gz``
(``pfld/include/pfld/facet.hpp``), formulated for exact machine-precision parity in float64
AND C^infinity-smooth, cancellation-free backpropagation in both float64 (CPU) and float32 (MPS).

Coordinate & unit conventions (matching ``.inv/python/forward.py`` & ``pfld``):
  * ``x, y, z`` in metres, with ``z`` pointing DOWN (depth positive).
  * Triangle vertex winding ``(p0, p1, p2)`` such that
    ``n = unit((p1 - p0) x (p2 - p1))`` points OUTWARD from the source body
    (exact match to ``pfld::Facet::Init`` where ``(p0 - p1) x (p1 - p2) == (p1 - p0) x (p2 - p1)``).
  * Density contrast ``rho`` in ``g/cm^3``.
  * Output vertical gravity ``gz`` in ``mGal``, downward-positive (positive density below station -> ``gz > 0``).
"""

from __future__ import annotations

import torch

# Gravitational constant matching inv::ForwardKernel & .inv/python/forward.py:
# G = 6.6743e-11 m^3 kg^-1 s^-2 * 1000 (kg/m^3 per g/cm^3) * 1e5 (mGal per m/s^2) = 6.6743e-3
G_MGAL = 6.6743e-3


def _triangle_geometry(verts: torch.Tensor, faces: torch.Tensor, eps: float):
    """Precompute outward unit normals and 3 edge frames for batched triangles.

    Args:
        verts: ``(B, V, 3)`` vertex coordinates in metres.
        faces: ``(F, 3)`` long tensor of vertex indices with outward-normal winding.

    Returns:
        ``p0, p1, p2`` each ``(B, F, 3)``, outward unit normal ``n (B, F, 3)``,
        edge unit vectors ``mi (B, F, 3, 3)``, in-plane outward normals ``ni (B, F, 3, 3)``,
        edge lengths ``d (B, F, 3)``, and triangle origins ``p_edge (B, F, 3, 3)``.
    """
    p0 = verts[:, faces[:, 0], :]  # (B, F, 3)
    p1 = verts[:, faces[:, 1], :]
    p2 = verts[:, faces[:, 2], :]

    # Outward normal matching pfld::Facet::Init: (p0 - p1) x (p1 - p2) == (p1 - p0) x (p2 - p1)
    raw_n = torch.cross(p1 - p0, p2 - p1, dim=-1)
    n_norm = torch.sqrt((raw_n * raw_n).sum(dim=-1, keepdim=True) + eps * eps)
    n = raw_n / n_norm  # (B, F, 3)

    # 3 edges per triangle: (p0->p1), (p1->p2), (p2->p0)
    p_edge = torch.stack([p0, p1, p2], dim=2)          # (B, F, 3, 3)
    p_next = torch.stack([p1, p2, p0], dim=2)          # (B, F, 3, 3)
    e_vec = p_next - p_edge                            # (B, F, 3, 3)
    d = torch.sqrt((e_vec * e_vec).sum(dim=-1) + eps * eps)  # (B, F, 3)
    mi = e_vec / d.unsqueeze(-1)                       # (B, F, 3, 3)
    ni = torch.cross(mi, n.unsqueeze(2).expand_as(mi), dim=-1)  # (B, F, 3, 3)
    return p0, n, p_edge, mi, ni, d


def _pohanka_facet_scalar_chunk(
    r_obs: torch.Tensor,
    p0: torch.Tensor,
    n: torch.Tensor,
    p_edge: torch.Tensor,
    mi: torch.Tensor,
    ni: torch.Tensor,
    d: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Compute dimensionless Pohanka facet scalar ``f_facet`` (before ``G * rho`` and ``n``).

    Args:
        r_obs: ``(B, N, 3)`` station coordinates in metres.
        p0, n: ``(B, F, 3)``.
        p_edge, mi, ni: ``(B, F, 3, 3)``.
        d: ``(B, F, 3)``.

    Returns:
        ``f_sum`` of shape ``(B, N, F)`` matching ``pfld::Facet::FldVlado / G``.
    """
    # Signed & smooth unsigned distance from station to facet plane
    # rel0: (B, N, F, 3)
    rel0 = p0.unsqueeze(1) - r_obs.unsqueeze(2)
    z_signed = (rel0 * n.unsqueeze(1)).sum(dim=-1)          # (B, N, F)
    z = torch.sqrt(z_signed * z_signed + eps * eps)         # smooth |z_signed| + eps

    # Vector from station to each edge start vertex: (B, N, F, 3, 3)
    rel_e = p_edge.unsqueeze(1) - r_obs.unsqueeze(2).unsqueeze(3)
    u = (rel_e * mi.unsqueeze(1)).sum(dim=-1)               # (B, N, F, 3)
    w = (rel_e * ni.unsqueeze(1)).sum(dim=-1)               # (B, N, F, 3)
    d_b = d.unsqueeze(1)                                    # (B, 1, F, 3)
    v = u + d_b                                             # (B, N, F, 3)

    z_e = z.unsqueeze(-1)                                   # (B, N, F, 1)
    w2 = w * w + z_e * z_e + eps * eps                      # (B, N, F, 3)
    W = torch.sqrt(w2)
    U = torch.sqrt(u * u + w2)
    V = torch.sqrt(v * v + w2)

    # Exact identity: sign(v)*ln((V+|v|)/W) - sign(u)*ln((U+|u|)/W) == asinh(v/W) - asinh(u/W)
    log_term = torch.asinh(v / W) - torch.asinh(u / W)

    # Exact cancellation-free identity for (TT + d)*|TT - d| = 2*(U*V + u*v + W^2):
    # When u*v < 0, U*V + u*v = W^2 * (u^2 + v^2 + W^2) / (U*V - u*v) (all positive terms!).
    uv = u * v
    uv_pos = U * V + uv
    uv_neg = (w2 * (u * u + v * v + w2)) / (U * V - uv + eps)
    uv_plus_UV = torch.where(uv >= 0.0, uv_pos, uv_neg)
    tt = U + V
    atan_denom = 2.0 * (uv_plus_UV + w2 + tt * z_e) + eps
    atan_term = 2.0 * z_e * torch.atan((2.0 * w * d_b) / atan_denom)

    return (w * log_term - atan_term).sum(dim=-1)           # (B, N, F)


def pohanka_mesh_g(
    verts: torch.Tensor,
    faces: torch.Tensor,
    rho: torch.Tensor,
    stations: torch.Tensor,
    station_chunk: int = 512,
    eps: float | None = None,
    g_const: float = G_MGAL,
) -> torch.Tensor:
    """Compute exact 3D gravity attraction vector ``(gx, gy, gz)`` in mGal for batched triangle meshes.

    Args:
        verts: ``(B, V, 3)`` or ``(V, 3)`` vertex coordinates in metres (z down).
        faces: ``(F, 3)`` long tensor of triangle vertex indices (outward normal winding).
        rho: ``(B,)`` or scalar density contrast in ``g/cm^3``.
        stations: ``(B, N, 3)`` or ``(N, 3)`` station coordinates in metres (z down).
        station_chunk: number of stations evaluated per chunk to bound peak VRAM/MPS memory.
        eps: singularity regularization (defaults to ``1e-12`` in float64, ``1e-5`` in float32).
        g_const: gravitational constant in mGal / (g/cm^3 * m) (default ``6.6743e-3``).

    Returns:
        ``g`` of shape ``(B, N, 3)`` (or ``(N, 3)`` if ``verts`` was unbatched) in mGal.
    """
    unbatched = verts.ndim == 2
    if unbatched:
        verts = verts.unsqueeze(0)
    b = verts.shape[0]
    dtype = verts.dtype
    device = verts.device

    if eps is None:
        eps = 1e-12 if dtype == torch.float64 else 1e-5

    faces = faces.to(device=device, dtype=torch.long)
    if stations.ndim == 2:
        r_all = stations.to(device=device, dtype=dtype).unsqueeze(0).expand(b, -1, -1)
    else:
        r_all = stations.to(device=device, dtype=dtype)
        if r_all.shape[0] == 1 and b > 1:
            r_all = r_all.expand(b, -1, -1)

    rho_t = torch.as_tensor(rho, device=device, dtype=dtype).reshape(-1)
    if rho_t.numel() == 1 and b > 1:
        rho_t = rho_t.expand(b)

    p0, n, p_edge, mi, ni, d = _triangle_geometry(verts, faces, eps=eps)
    n_obs = r_all.shape[1]
    out_chunks = []
    step = max(1, int(station_chunk))
    for i0 in range(0, n_obs, step):
        r_c = r_all[:, i0:i0 + step, :]
        f_sc = _pohanka_facet_scalar_chunk(r_c, p0, n, p_edge, mi, ni, d, eps=eps)  # (B, Nc, F)
        # g = -G * rho * sum_f (n_f * f_facet) -> verify sign: positive mass below station gives gz > 0!
        # In z-down coordinates, outward normal at top face points -z (n.z = -1) while f_facet < 0
        # (since w < 0 for interior projection), so sum(n * f_facet) has z > 0 -> +G * rho * sum(n * f).
        g_c = torch.einsum("bnf,bfc->bnc", f_sc, n)
        out_chunks.append(g_c)

    g_vec = torch.cat(out_chunks, dim=1) * (-g_const * rho_t.view(b, 1, 1))
    return g_vec[0] if unbatched else g_vec


def pohanka_mesh_gz(
    verts: torch.Tensor,
    faces: torch.Tensor,
    rho: torch.Tensor,
    stations: torch.Tensor,
    station_chunk: int = 512,
    eps: float | None = None,
    g_const: float = G_MGAL,
) -> torch.Tensor:
    """Compute exact vertical gravity ``gz`` in mGal (downward-positive) for batched triangle meshes.

    Faster than ``pohanka_mesh_g`` because it contracts only with ``n[..., 2]``.

    Returns:
        ``gz`` of shape ``(B, N)`` (or ``(N,)`` if ``verts`` was unbatched) in mGal.
    """
    unbatched = verts.ndim == 2
    if unbatched:
        verts = verts.unsqueeze(0)
    b = verts.shape[0]
    dtype = verts.dtype
    device = verts.device

    if eps is None:
        eps = 1e-12 if dtype == torch.float64 else 1e-5

    faces = faces.to(device=device, dtype=torch.long)
    if stations.ndim == 2:
        r_all = stations.to(device=device, dtype=dtype).unsqueeze(0).expand(b, -1, -1)
    else:
        r_all = stations.to(device=device, dtype=dtype)
        if r_all.shape[0] == 1 and b > 1:
            r_all = r_all.expand(b, -1, -1)

    rho_t = torch.as_tensor(rho, device=device, dtype=dtype).reshape(-1)
    if rho_t.numel() == 1 and b > 1:
        rho_t = rho_t.expand(b)

    p0, n, p_edge, mi, ni, d = _triangle_geometry(verts, faces, eps=eps)
    nz_comp = n[:, :, 2]  # (B, F)
    n_obs = r_all.shape[1]
    out_chunks = []
    step = max(1, int(station_chunk))
    for i0 in range(0, n_obs, step):
        r_c = r_all[:, i0:i0 + step, :]
        f_sc = _pohanka_facet_scalar_chunk(r_c, p0, n, p_edge, mi, ni, d, eps=eps)  # (B, Nc, F)
        gz_c = (f_sc * nz_comp.unsqueeze(1)).sum(dim=-1)  # (B, Nc)
        out_chunks.append(gz_c)

    gz = torch.cat(out_chunks, dim=1) * (-g_const * rho_t.view(b, 1))
    return gz[0] if unbatched else gz


def mesh_volume_and_centroid(
    verts: torch.Tensor,
    faces: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact signed volume and 3D centroid of a closed triangle mesh via divergence theorem.

    Positive volume confirms outward-pointing normals (matching ``pfld::Facet`` winding).

    Args:
        verts: ``(B, V, 3)`` or ``(V, 3)`` vertex coordinates.
        faces: ``(F, 3)`` triangle vertex indices.

    Returns:
        ``(volume, centroid)`` of shapes ``(B,)`` and ``(B, 3)`` (or scalar & ``(3,)`` if unbatched).
    """
    unbatched = verts.ndim == 2
    if unbatched:
        verts = verts.unsqueeze(0)
    faces = faces.to(device=verts.device, dtype=torch.long)
    p0 = verts[:, faces[:, 0], :]
    p1 = verts[:, faces[:, 1], :]
    p2 = verts[:, faces[:, 2], :]
    # Signed tetrahedron volume (with origin): 1/6 * det([p0, p1, p2]) = 1/6 * dot(p0, p1 x p2)
    v_tet = (p0 * torch.cross(p1, p2, dim=-1)).sum(dim=-1) / 6.0  # (B, F)
    vol = v_tet.sum(dim=-1)  # (B,)
    c_tet = (p0 + p1 + p2) * 0.25  # (B, F, 3)
    safe_vol = torch.where(vol.abs() > 1e-12, vol, torch.ones_like(vol))
    centroid = (v_tet.unsqueeze(-1) * c_tet).sum(dim=1) / safe_vol.unsqueeze(-1)
    if unbatched:
        return vol[0], centroid[0]
    return vol, centroid
