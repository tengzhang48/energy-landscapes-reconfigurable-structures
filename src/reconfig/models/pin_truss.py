"""Planar pin-jointed truss of linear axial springs.

Each bar connects two nodes and stores the energy ``k/2 (l - l0)^2`` where
``l`` is the current bar length and ``l0`` its rest length. This is the form
obtained by integrating the truss force law ``t = k x`` of Ai et al. (Nat.
Commun. 15, 4886, 2024), SI Eq. 32; the paper does not divide by ``l0``.

The unknowns are the coordinates of the free nodes; fixed nodes (a ground
plate) remove the rigid-body motions. The gradient and the tangent stiffness
are exact, so the model plugs into the landscape methods of this package.

The model is the one the authors of that paper use for their path finding:
plates are triangulated with stiff bars (four joint-to-joint edges plus one
diagonal) and the elastic bars between the plates are soft. The stiffnesses
are model values, not properties of printed parts.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..landscape import Landscape

#: Bars of a triangulated four-joint plate: the four edges and the diagonal
#: (0, 2) of the joint ordering.
def plate_bars(quad) -> list[tuple[int, int]]:
    """Bars that triangulate a plate whose joints are ``quad`` (4 node ids)."""
    a, b, c, d = quad
    return [(a, b), (b, c), (c, d), (d, a), (a, c)]


@dataclass
class PinTruss:
    """Planar truss of two-node axial springs.

    ``nodes`` are the reference coordinates of all nodes (only used to size
    the problem and to build the state), ``bars`` the pairs of node indices,
    ``k`` the axial stiffness of each bar, ``l0`` the rest lengths and
    ``fixed`` the nodes held in place (the ground plate).
    """

    nodes: np.ndarray                 # (n, 2) reference coordinates
    bars: np.ndarray                  # (m, 2) int
    k: np.ndarray                     # (m,)
    l0: np.ndarray                    # (m,)
    fixed: tuple[int, ...] = ()
    _free: np.ndarray = field(init=False, repr=False)
    _fixed: np.ndarray = field(init=False, repr=False)

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, dtype=float)
        self.bars = np.asarray(self.bars, dtype=int)
        self.k = np.broadcast_to(np.asarray(self.k, dtype=float), (len(self.bars),)).copy()
        self.l0 = np.broadcast_to(np.asarray(self.l0, dtype=float), (len(self.bars),)).copy()
        all_nodes = set(range(len(self.nodes)))
        self._fixed = np.array(sorted(self.fixed), dtype=int)
        self._free = np.array(sorted(all_nodes - set(self.fixed)), dtype=int)

    # -- state packing -----------------------------------------------------
    @property
    def n_free(self) -> int:
        return 2 * len(self._free)

    def pack(self, coords) -> np.ndarray:
        """Free-node coordinates ``coords`` (n, 2) -> unknown vector."""
        coords = np.asarray(coords, dtype=float)
        return coords[self._free].reshape(-1).copy()

    def unpack(self, u) -> np.ndarray:
        """Unknown vector -> coordinates of all nodes (n, 2)."""
        u = np.asarray(u, dtype=float)
        coords = self.nodes.copy()
        coords[self._free] = u.reshape(-1, 2)
        return coords

    # -- model -------------------------------------------------------------
    def lengths(self, coords) -> np.ndarray:
        """Current lengths of all bars at node coordinates ``coords``."""
        coords = np.asarray(coords, dtype=float)
        d = coords[self.bars[:, 1]] - coords[self.bars[:, 0]]
        return np.sqrt(np.sum(d * d, axis=1))

    def energy(self, u) -> float:
        coords = self.unpack(u)
        dl = self.lengths(coords) - self.l0
        if np.any(self.lengths(coords) < 1e-9):
            return np.inf
        return float(np.sum(self.k * dl * dl) / 2.0)

    def gradient(self, u) -> np.ndarray:
        coords = self.unpack(u)
        d = coords[self.bars[:, 1]] - coords[self.bars[:, 0]]
        l = np.sqrt(np.sum(d * d, axis=1))
        if np.any(l < 1e-9):
            return np.full(self.n_free, np.nan)
        e = d / l[:, None]                       # unit vectors along bars
        f = (self.k * (l - self.l0))[:, None] * e  # force on end node
        g_nodes = np.zeros_like(coords)
        np.add.at(g_nodes, self.bars[:, 1], f)
        np.add.at(g_nodes, self.bars[:, 0], -f)
        return g_nodes[self._free].reshape(-1)

    def hessian(self, u) -> np.ndarray:
        coords = self.unpack(u)
        d = coords[self.bars[:, 1]] - coords[self.bars[:, 0]]
        l = np.sqrt(np.sum(d * d, axis=1))
        H = np.zeros((self.n_free, self.n_free))
        pos = {n: 2 * i for i, n in enumerate(self._free)}
        for b in range(len(self.bars)):
            if l[b] < 1e-9:
                return np.full((self.n_free, self.n_free), np.nan)
            e = d[b] / l[b]
            ee = np.outer(e, e)
            t = self.k[b] * (ee + (l[b] - self.l0[b]) / l[b] * (np.eye(2) - ee))
            i, j = self.bars[b]
            for a, sa in (i, +1.0), (j, -1.0):
                for c, sc in (i, +1.0), (j, -1.0):
                    if a in pos and c in pos:
                        H[np.ix_(np.arange(pos[a], pos[a] + 2),
                                 np.arange(pos[c], pos[c] + 2))] += sa * sc * t
        return H

    def landscape(self) -> Landscape:
        return Landscape(self.energy, self.gradient, self.hessian)


def from_geometry(nodes: np.ndarray, bars: list, plates: dict, fixed: tuple[int, ...],
                  k_bar: float, k_plate: float, diagonal: tuple[int, int] = (0, 2)) -> PinTruss:
    """Build a plate-and-bar truss from a geometry of the Ai et al. form.

    ``bars`` is a list of ``(i, j, l0)`` interconnecting bars, ``plates`` maps
    a name to the four joint indices of each moving plate (triangulated with
    bars of stiffness ``k_plate``; the ground plate's nodes are ``fixed`` and
    carry no bars) and ``diagonal`` picks the diagonal within each plate.
    """
    nodes = np.asarray(nodes, dtype=float)
    bl, kk, l0 = [], [], []
    for i, j, length in bars:
        bl.append((i, j))
        kk.append(k_bar)
        l0.append(length)
    for quad in plates.values():
        a, b, c, d = quad
        edges = [(a, b), (b, c), (c, d), (d, a), (quad[diagonal[0]], quad[diagonal[1]])]
        for i, j in edges:
            bl.append((i, j))
            kk.append(k_plate)
            l0.append(float(np.linalg.norm(nodes[i] - nodes[j])))
    return PinTruss(nodes, np.array(bl, dtype=int), np.array(kk), np.array(l0), fixed)
