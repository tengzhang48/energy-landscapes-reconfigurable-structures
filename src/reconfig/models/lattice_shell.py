"""Lattice shell: a triangular lattice of stretching springs and bending hinges, with the cylinder of Panter et al. (2019).

The lattice of Seung and Nelson (Phys. Rev. A 38, 1005, 1988) as used by
Panter et al. for thin cylindrical shells; it was the model of the
cylinder-buckling example and moved here so that other examples can use it.

The shell is a triangulated mesh of nodes. Neighbouring nodes i, j are joined
by extensional springs, and neighbouring triangles a, b by angular springs:

    E = sum_ij k_s (r_ij - r0_ij)^2 + sum_ab k_b (1 - cos(theta_ab - theta0_ab))

(Panter, Chen, Zhang, Kusumaatmaja, Commun. Phys. 2, 151 (2019), Eq. 2). The
mesh and the energy follow the authors' Fortran and
MATLAB code (NewGMIN and NewString for buckling, Copyright (C) Jack Panter 2026,
GNU General Public License, version 2 or later; not public), ported to JAX in
November 2026 under the same terms. Lengths are in mesh units with radius
R0 = 50 by default, and energies are reduced, E_r = E / k_bend (the code's
printed energies are 100 E_r).

The cylinder axis is y. The nodes of the bottom and top rings are fixed; end
shortening moves the two end planes to y = +-lambda L0 / 2.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import jax.numpy as jnp


def _round_half_up(v: float) -> int:
    """MATLAB's round for positive numbers (Python rounds halves to even)."""
    return int(np.floor(v + 0.5))


@dataclass
class Cylinder:
    """A cylinder mesh: rest geometry, springs and fixed nodes (0-based)."""
    X0: np.ndarray          # (n_nodes, 3) rest positions, axis along y, centred
    bonds: np.ndarray       # (n_bonds, 2) node pairs
    r0: np.ndarray          # (n_bonds,) rest lengths
    k_stretch: float
    dihedrals: np.ndarray   # (n_dihedrals, 4): wing a, shared edge (2 nodes), wing b
    phi0: np.ndarray        # (n_dihedrals,) rest dihedral parameter (radians)
    k_bend: float
    fixed: np.ndarray       # (n_fixed,) indices of fixed nodes (both end rings)
    radius: float
    length: float
    nx: int                 # nodes around the circumference
    ny: int                 # rings along the axis

    @property
    def n_nodes(self) -> int:
        return self.X0.shape[0]

    @property
    def aspect_ratio(self) -> float:
        return self.length / (2 * self.radius)

    @property
    def control_ratio(self) -> float:
        """k_stretch R0^2 / k_bend, the paper's elastic control ratio."""
        return self.k_stretch * self.radius ** 2 / self.k_bend


def make_cylinder(aspect_ratio: float = 3.0, radius: float = 50.0, nx: int = 100,
                  k_stretch: float = 100.0, k_bend: float = 1.0) -> Cylinder:
    """Build the mesh exactly as the authors' code does.

    Rings of ``nx`` nodes alternate by half a step, so the triangles are as
    close to equilateral as an integer number of rings allows. The defaults
    give the paper's control ratio k_s R0^2 / k_b = 2.5e5.
    """
    height = 2 * radius * aspect_ratio
    d = 2 * np.pi / nx * radius
    ny = _round_half_up(height / (d * np.sqrt(3) / 2))

    # Nodes (1-based loop indices as in the MATLAB script).
    X = np.zeros((nx * ny, 3))
    s = 0
    for j in range(1, ny + 1):
        layer = 1 - j % 2
        for i in range(1, nx + 1):
            ang = 2 * np.pi / nx * (i + 0.5 * layer)
            X[s] = [radius * np.cos(ang), (j - 1) * height / (ny - 1), radius * np.sin(ang)]
            s += 1
    X[:, 1] -= height / 2

    def node(i, j):            # 1-based (i around, j along) -> 1-based node id
        return i + (j - 1) * nx

    # Faces, two per node per ring gap.
    faces = []
    for j in range(1, ny):
        layer = 1 - j % 2
        for i in range(1, nx + 1):
            faces.append([node(i, j), (i % nx) + 1 + (j - 1) * nx,
                          (i - 1 + layer) % nx + 1 + j * nx])
            faces.append([node(i, j + 1), (i % nx) + 1 + j * nx,
                          (i - layer) % nx + 1 + (j - 1) * nx])
    faces = np.array(faces)

    # Bonds: type 1 around each ring, type 2 between rings.
    bonds, btype = [], []
    for j in range(1, ny + 1):
        for i in range(1, nx + 1):
            bonds.append([node(i, j), (i % nx) + 1 + (j - 1) * nx])
            btype.append(1)
    for j in range(1, ny):
        layer = 1 - j % 2
        for i in range(1, nx + 1):
            bonds.append([node(i, j), (i - 1 + layer) % nx + 1 + j * nx])
            bonds.append([node(i, j), (i - 2 + layer) % nx + 1 + j * nx])
            btype += [2, 2]
    bonds = np.array(bonds)
    btype = np.array(btype)
    len1 = np.linalg.norm(X[0] - X[1])
    len2 = np.linalg.norm(X[0] - X[nx])
    r0 = np.where(btype == 1, len1, len2)

    def hinge(fa, fb):
        """(wing of a, shared, shared, wing of b) in the MATLAB order."""
        shared = []
        wing_a = None
        for v in fa:
            if v in fb:
                shared.append(v)
            else:
                wing_a = v
        wing_b = [v for v in fb if v not in shared][0]
        return [wing_a, shared[0], shared[1], wing_b]

    # Dihedrals across the quasi-axial edges (types 1, 2) ...
    dih, dtype = [], []
    s = 1
    for j in range(1, ny):
        for i in range(1, 2 * nx + 1):
            layer = (1 - j % 2) * (1 - i % 2)
            fa = faces[i + (j - 1) * 2 * nx - 1]
            fb = faces[(i - 4 * layer) % (2 * nx) + (j - 1) * 2 * nx]
            dtype.append(1 + s % 2 if j % 2 == 1 else 2 - s % 2)
            dih.append(hinge(fa, fb))
            s += 1
    # ... and across the circumferential edges (type 3).
    for j in range(2, ny):
        for i in range(1, nx + 1):
            fa = faces[2 * i + (j - 2) * 2 * nx - 1]
            fb = faces[2 * i + 2 * nx - 1 + (j - 2) * 2 * nx - 1]
            dtype.append(3)
            dih.append(hinge(fa, fb))
            s += 1
    dih = np.array(dih)
    dtype = np.array(dtype)

    # Rest dihedral angles, measured on the rest mesh as in the MATLAB script.
    def normal(row, sign):
        c1, c2, c3 = X[row[0] - 1], X[row[1] - 1], X[row[2] - 1]
        n = np.cross(c1 - c2, c1 - c3)
        return sign * n / np.linalg.norm(n)
    ang1 = np.arccos(np.dot(normal(dih[0], -1), normal(dih[1], 1)))
    ang2 = np.arccos(np.dot(normal(dih[1], 1), normal(dih[2 * nx], 1)))
    phi0 = np.select([dtype == 1, dtype == 2, dtype == 3], [ang1, -ang1, -ang2])

    fixed = np.concatenate([np.arange(nx), np.arange(nx * ny - nx, nx * ny)])
    return Cylinder(X0=X, bonds=bonds - 1, r0=r0, k_stretch=float(k_stretch),
                    dihedrals=dih - 1, phi0=phi0, k_bend=float(k_bend), fixed=fixed,
                    radius=float(radius), length=float(height), nx=nx, ny=ny)


def energy_terms(cyl: Cylinder):
    """Stretching and bending energies of all nodal positions X (n_nodes, 3).

    Returns a JAX function X -> (E_stretch, E_bend) in reduced units E / k_bend.
    The bending term is that of the authors' code: with c = cos(phi) and
    s = sin(phi) of the dihedral angle phi (180 degrees for a flat hinge),
    each hinge stores k_b (1 + c cos(phi0) + s sin(phi0)) = k_b (1 + cos(phi - phi0)),
    which is zero at rest and equals the paper's k_b (1 - cos(theta - theta0)).
    """
    b = jnp.asarray(cyl.bonds)
    r0 = jnp.asarray(cyl.r0)
    d = jnp.asarray(cyl.dihedrals)
    cos0 = jnp.asarray(np.cos(cyl.phi0))
    sin0 = jnp.asarray(np.sin(cyl.phi0))
    ks = cyl.k_stretch / cyl.k_bend
    kb = 1.0

    def terms(X):
        r = jnp.linalg.norm(X[b[:, 0]] - X[b[:, 1]], axis=1)
        e_s = ks * jnp.sum((r - r0) ** 2)
        x1, x2, x3, x4 = (X[d[:, k]] for k in range(4))
        v1 = x1 - x2
        v2m = x2 - x3
        v3 = x4 - x3
        a = jnp.cross(v1, v2m)
        c_ = jnp.cross(v3, v2m)
        ra = jnp.sum(a * a, axis=1)
        rb = jnp.sum(c_ * c_, axis=1)
        rg = jnp.linalg.norm(v2m, axis=1)
        inv = 1.0 / jnp.sqrt(ra * rb)
        cphi = jnp.sum(a * c_, axis=1) * inv
        sphi = rg * jnp.sum(a * v3, axis=1) * inv
        e_b = kb * jnp.sum(1.0 + cphi * cos0 + sphi * sin0)
        return e_s, e_b

    return terms


def compress(X: np.ndarray, lam: float) -> np.ndarray:
    """Scale every node's axial coordinate by ``lam`` (the code's end shortening).

    Applied to the rest mesh, this moves the fixed end rings to
    y = +-lam L0/2 and starts the free nodes from a uniform compression.
    """
    X = np.array(X, float)
    X[:, 1] *= lam
    return X


def add_dimple(cyl: Cylinder, X: np.ndarray, theta_deg: float, y: float,
               depth: float) -> np.ndarray:
    """Push a paraboloidal dimple into the cylinder (the code's perturbation).

    The dimple axis points from the cylinder axis along (-sin t, 0, cos t),
    t = ``theta_deg``, at height ``y``: t = 0 puts the dimple on the +z side,
    as ``BUCKTHETA = 0`` does in the code. Nodes lying beyond the
    paraboloid z' = 0.1 (y - y_c)^2 + 0.1 x'^2 + R - depth along that axis are
    moved back onto it. The end rings stay put. As in the code, the dimple is
    applied to the uncompressed mesh, before :func:`compress`, and the
    paraboloid's curvature 0.1 is in mesh units.
    """
    X = np.array(X, float)
    t = np.deg2rad(theta_deg)
    x1, x2, x3 = X[:, 0], X[:, 1], X[:, 2]
    xp = x1 * np.cos(t) + x3 * np.sin(t)
    zp = -x1 * np.sin(t) + x3 * np.cos(t)
    cap = 0.1 * (x2 - y) ** 2 + 0.1 * xp ** 2 + cyl.radius - depth
    zp = np.where(zp >= cap, cap, zp)
    move = np.ones(len(X), bool)
    move[cyl.fixed] = False
    X[move, 0] = (xp * np.cos(t) - zp * np.sin(t))[move]
    X[move, 2] = (xp * np.sin(t) + zp * np.cos(t))[move]
    return X
