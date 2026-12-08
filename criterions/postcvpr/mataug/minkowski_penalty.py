"""Mesh-level Minkowski penalty E_M (Minarcik et al., "Untangling Surfaces via Shape and Mesh Repulsion",
TOG 2026, Sec. 3.2, Eq. 5-10) as a drop-in replacement for SENC's self_intersection_energy.

    phi(0, A-B) = max_{n in N} -h_n,   h_n = max_{i,j} <n, a_i - b_j>       (signed distance of 0 to A-B)
    E_M         = sum_{(A,B) in P} max(0, -phi(0, A-B))

N = {n_A, n_B} U {e_A x e_B / |e_A x e_B|} (11 axes), each used with both orientations (+n gives -h_n,
-n gives min_{i,j} <n, a_i - b_j>), as in EvaluateTriangleMinkowski of the reference CUDA code.
P = unordered pairs of triangles that share no vertex ("adjacent" = sharing at least one vertex).

Everything runs on the GPU: a uniform-grid spatial hash on triangle AABBs (no_grad) gives candidate pairs,
phi is evaluated batched on them (exact narrow phase: phi < 0 <=> the triangles overlap), and only the
pairs with phi < 0 are re-evaluated with autograd. Works on open meshes, no closing step needed.
"""
from dataclasses import dataclass, field
from typing import List

import torch
from torch import nn


@dataclass
class Config:
    weight: float = 1.0
    eps: float = 1e-6                  # skip axes with |u x v| <= eps * |u| |v| (near-parallel edges)
    detach_axes: bool = False          # True: hold the active axis fixed in backward (reference CUDA gradient)
    chunk_size: int = 1_000_000        # candidate pairs per broad/narrow-phase chunk
    # garments with no self-collision loss; SENC's self_intersection_energy skips tshirt_unzipped too
    skip_garments: List[str] = field(default_factory=lambda: ['tshirt_unzipped'])


def create(mcfg):
    return Criterion(weight=mcfg.weight, eps=mcfg.eps, detach_axes=mcfg.detach_axes, chunk_size=mcfg.chunk_size,
                     skip_garments=list(mcfg.skip_garments))


def triangle_phi(A, B, eps=1e-6, detach_axes=False):
    """Signed distance of the origin to the Minkowski difference A - B for batched triangles.

    :param A, B: (P, 3, 3) triangle vertex positions
    :return: (P,) phi; < 0 iff the triangles overlap (penetration depth = -phi), >= 0 for touching/separated
    """
    P = A.shape[0]
    eA = A.roll(-1, dims=1) - A                                   # a1-a0, a2-a1, a0-a2
    eB = B.roll(-1, dims=1) - B
    lA = eA.norm(dim=-1)
    lB = eB.norm(dim=-1)

    nA = torch.cross(eA[:, 0], -eA[:, 2], dim=-1)                 # (a1-a0) x (a2-a0)
    nB = torch.cross(eB[:, 0], -eB[:, 2], dim=-1)
    eAxB = torch.cross(eA[:, :, None].expand(P, 3, 3, 3), eB[:, None].expand(P, 3, 3, 3), dim=-1)
    axes = torch.cat([nA[:, None], nB[:, None], eAxB.reshape(P, 9, 3)], dim=1)               # (P, 11, 3)
    scale = torch.cat([(lA[:, 0] * lA[:, 2])[:, None], (lB[:, 0] * lB[:, 2])[:, None],
                       (lA[:, :, None] * lB[:, None, :]).reshape(P, 9)], dim=1)               # (P, 11)

    norm = axes.norm(dim=-1)
    valid = norm > eps * scale
    n = axes / torch.where(valid, norm, torch.ones_like(norm))[..., None]
    if detach_axes:
        n = n.detach()

    d = (A[:, :, None] - B[:, None, :]).reshape(P, 9, 3)          # a_i - b_j
    s = torch.einsum('pkc,pmc->pkm', n, d)                        # (P, 11, 9)
    phi_k = torch.maximum(-s.amax(-1), s.amin(-1))                # best of +n / -n per axis
    phi_k = torch.where(valid, phi_k, torch.full_like(phi_k, -torch.inf))
    phi = phi_k.amax(-1)
    # all axes degenerate (both triangles collapsed to segments/points): no penalty, as in the reference
    return torch.where(torch.isfinite(phi), phi, torch.zeros_like(phi))


def _excl_cumsum(x):
    return torch.cumsum(x, 0) - x


@torch.no_grad()
def candidate_pairs(pos, faces, chunk_size=1_000_000, cells_per_face=8):
    """Broad phase: unordered pairs of vertex-disjoint triangles whose AABBs overlap.

    Uniform grid on triangle AABBs; each pair is reported once, in the cell containing the min corner of the
    intersection of the two boxes.
    :return: (K, 2) int64 face index pairs with [:, 0] < [:, 1]
    """
    device = pos.device
    F = faces.shape[0]
    tri = pos[faces]
    lo, hi = tri.amin(1), tri.amax(1)

    origin = lo.amin(0)
    span = (hi.amax(0) - origin).max().clamp_min(1e-12)
    cell = ((hi - lo).amax(1).mean() * 2).clamp_min(span / 2 ** 18)
    while True:
        clo = torch.floor((lo - origin) / cell).long()
        chi = torch.floor((hi - origin) / cell).long()
        cnt3 = chi - clo + 1
        cnt = cnt3.prod(1)
        if cnt.sum() <= cells_per_face * F:
            break
        cell = cell * 2

    # one entry per (face, covered cell)
    E = int(cnt.sum())
    fid = torch.repeat_interleave(torch.arange(F, device=device), cnt)
    local = torch.arange(E, device=device) - torch.repeat_interleave(_excl_cumsum(cnt), cnt)
    c3 = cnt3[fid]
    off = torch.stack([local % c3[:, 0], (local // c3[:, 0]) % c3[:, 1], local // (c3[:, 0] * c3[:, 1])], 1)
    cc = clo[fid] + off
    G = chi.amax(0) + 1
    key = cc[:, 0] + G[0] * (cc[:, 1] + G[1] * cc[:, 2])

    key, order = torch.sort(key)
    fid = fid[order]
    _, gsize = torch.unique_consecutive(key, return_counts=True)
    rank = torch.arange(E, device=device) - torch.repeat_interleave(_excl_cumsum(gsize), gsize)
    m = torch.repeat_interleave(gsize, gsize) - 1 - rank       # partners after this entry in its cell
    mcum = torch.cumsum(m, 0)

    out = []
    start = 0
    while start < E:
        # entries [start, end) whose partner count fits in one chunk (at least one entry)
        base = mcum[start - 1] if start > 0 else mcum.new_zeros(())
        end = int(torch.searchsorted(mcum, base + chunk_size, right=True))
        end = max(end, start + 1)
        mm = m[start:end]
        M = int(mm.sum())
        if M > 0:
            src = torch.repeat_interleave(torch.arange(start, end, device=device), mm)
            dst = src + 1 + torch.arange(M, device=device) - torch.repeat_interleave(_excl_cumsum(mm), mm)
            fa, fb = fid[src], fid[dst]
            ok = ((lo[fa] <= hi[fb]) & (lo[fb] <= hi[fa])).all(1)
            # report only in the cell that holds the min corner of the box intersection
            corner = torch.floor((torch.maximum(lo[fa], lo[fb]) - origin) / cell).long()
            ok &= (corner[:, 0] + G[0] * (corner[:, 1] + G[1] * corner[:, 2])) == key[src]
            fa, fb = fa[ok], fb[ok]
            # drop adjacent pairs (sharing at least one vertex)
            shared = (faces[fa][:, :, None] == faces[fb][:, None, :]).flatten(1).any(1)
            fa, fb = fa[~shared], fb[~shared]
            out.append(torch.stack([torch.minimum(fa, fb), torch.maximum(fa, fb)], 1))
        start = end
    if not out:
        return torch.zeros(0, 2, dtype=torch.long, device=device)
    return torch.cat(out, 0)


def intersecting_pairs(pos, faces, eps=1e-6, chunk_size=1_000_000):
    """Non-adjacent triangle pairs with phi < 0 (exact narrow phase), plus their phi. No gradients."""
    with torch.no_grad():
        cand = candidate_pairs(pos, faces, chunk_size=chunk_size)
        keep, phis = [], []
        for i in range(0, cand.shape[0], chunk_size):
            c = cand[i:i + chunk_size]
            phi = triangle_phi(pos[faces[c[:, 0]]], pos[faces[c[:, 1]]], eps=eps)
            keep.append(c[phi < 0])
            phis.append(phi[phi < 0])
        if not keep:
            return cand, pos.new_zeros(0)
        return torch.cat(keep, 0), torch.cat(phis, 0)


def minkowski_energy(pos, faces, eps=1e-6, detach_axes=False, chunk_size=1_000_000):
    """E_M = sum over intersecting non-adjacent pairs of -phi. Differentiable w.r.t. pos.

    :return: (energy, pairs (K, 2))
    """
    pairs, _ = intersecting_pairs(pos, faces, eps=eps, chunk_size=chunk_size)
    if pairs.shape[0] == 0:
        return pos.sum() * 0., pairs
    phi = triangle_phi(pos[faces[pairs[:, 0]]], pos[faces[pairs[:, 1]]], eps=eps, detach_axes=detach_axes)
    return torch.relu(-phi).sum(), pairs


class Criterion(nn.Module):
    def __init__(self, weight, eps=1e-6, detach_axes=False, chunk_size=1_000_000, skip_garments=('tshirt_unzipped',)):
        super().__init__()
        self.name = "minkowski_penalty"
        self.weight = weight
        self.eps = eps
        self.detach_axes = detach_axes
        self.chunk_size = chunk_size
        self.skip_garments = set(skip_garments)
        self.last_num_pairs = 0     # intersecting non-adjacent pairs in the last call (summed over the batch)

    def calc_single(self, example):
        v = example['cloth'].pred_pos
        if getattr(example, 'garment_name', None) in self.skip_garments:
            return v.sum() * 0.
        faces = example['cloth'].faces_batch.T
        energy, pairs = minkowski_energy(v, faces, eps=self.eps, detach_axes=self.detach_axes,
                                         chunk_size=self.chunk_size)
        self.last_num_pairs += pairs.shape[0]
        return self.weight * energy

    def forward(self, sample):
        self.last_num_pairs = 0
        loss_list = []
        B = sample.num_graphs
        for i in range(B):
            loss_list.append(self.calc_single(sample.get_example(i)))

        loss = sum(loss_list) / B

        return dict(loss=loss)
