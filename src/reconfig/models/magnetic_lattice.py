"""Magnetic lattice model of a hard-magnetic soft solid, from eight-node hexahedra.

The solid is meshed with trilinear hexahedra (Abaqus C3D8 node order). Its energy is that
of a compressible neo-Hookean solid carrying a remanent magnetisation (Zhao, Kim, Chester,
Sharma and Zhao, J. Mech. Phys. Solids 124, 244, 2019):

    W = G/2 (I1 - 3) - G ln J + lambda/2 (ln J)^2 - (1/mu0) F B~r . B^a,

with B~r the remanent flux density in the reference state and B^a the applied field. The
lattice model (Ye, Li and Zhang, Soft Matter 17, 3560, 2021) turns each element into

- 28 harmonic springs of zero rest length, one between every pair of its nodes, with the
  stiffness that makes their energy equal to the element's G/2 I1 term integrated with
  2 x 2 x 2 Gauss points: sum_ab K_ab |x_a - x_b|^2 with K_ab = -G/2 int(dN_a/dX . dN_b/dX);
- a volumetric term v0 (-G ln J + lambda/2 (ln J)^2), J = V / v0, with V the exact volume
  of the deformed trilinear element (``improper_style octa`` in the authors' LAMMPS code);
- nodal magnetic forces f_a = (1/mu0) B^a (B~r . int(dN_a/dX)), which do not depend on the
  deformation, so the magnetic energy is linear in the positions: -sum_a f_a . x_a.

The constant -3G/2 V of the I1 term is not included (as in the authors' code); energies are
therefore measured from 3G/2 V for an undeformed solid. Springs of shared node pairs are
merged. Units are those of the inputs (the authors' code uses 0.1 mm, 1e-6 N, 1e-10 J).

Also here: a 9-3 Lennard-Jones wall (LAMMPS ``fix wall/lj93``) for adhesion to a flat
substrate, and gravity. The checks against the authors' MATLAB and C++ code and the
patch tests are in ``verification/magnetic_lattice``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

import jax
import jax.numpy as jnp

# 2 x 2 x 2 Gauss points in the order of the authors' MATLAB code (weights 1).
_g = 1.0 / np.sqrt(3.0)
GAUSS = np.array([[(-_g, _g)[i], (-_g, _g)[j], (-_g, _g)[k]]
                  for k in range(2) for j in range(2) for i in range(2)])
# Natural coordinates of the C3D8 nodes.
CORNERS = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                    [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
# The 28 node pairs of an element, in the order of the MATLAB code.
PAIRS = np.array([(a, b) for a in range(8) for b in range(a + 1, 8)])


def _dN_dxi(xi):
    """Derivatives of the 8 trilinear shape functions at natural point ``xi`` (8 x 3)."""
    c = CORNERS
    s = 1.0 + c * xi[None, :]                     # (8, 3): 1 + c_i xi_i
    d = np.empty((8, 3))
    d[:, 0] = c[:, 0] * s[:, 1] * s[:, 2] / 8.0
    d[:, 1] = c[:, 1] * s[:, 0] * s[:, 2] / 8.0
    d[:, 2] = c[:, 2] * s[:, 0] * s[:, 1] / 8.0
    return d


def _N(xi):
    return np.prod(1.0 + CORNERS * xi[None, :], axis=1) / 8.0


DNDXI = jnp.asarray(np.stack([_dN_dxi(p) for p in GAUSS]))   # (8 gauss, 8 nodes, 3)
NGAUSS = jnp.asarray(np.stack([_N(p) for p in GAUSS]))       # (8 gauss, 8 nodes)


def element_integrals(Xe):
    """Reference integrals of hexahedra ``Xe`` (M, 8, 3), by 2 x 2 x 2 Gauss quadrature.

    Returns ``(L, Nmass, gint, vol)``: L (M, 8, 8) = int dN_a/dX . dN_b/dX dV; Nmass (M, 8, 8)
    = int N_a N_b dV; gint (M, 8, 3) = int dN_a/dX dV; vol (M,) = int dV.
    """
    Xe = jnp.asarray(Xe)
    J = jnp.einsum("gai,maj->mgji", DNDXI, Xe)               # dx_j/dxi_i -> (M, g, 3, 3), J[j, i]
    det = jnp.linalg.det(J)
    Jinv = jnp.linalg.inv(J)                                  # dxi/dx
    dNdX = jnp.einsum("gai,mgij->mgaj", DNDXI, Jinv)          # (M, g, 8, 3)
    L = jnp.einsum("mgaj,mgbj,mg->mab", dNdX, dNdX, det)
    Nm = jnp.einsum("ga,gb,mg->mab", NGAUSS, NGAUSS, det)
    gint = jnp.einsum("mgaj,mg->maj", dNdX, det)
    return L, Nm, gint, det.sum(axis=1)


def _det3(J):
    """Determinants of a stack of 3 x 3 matrices (explicit; a batched LU is much slower)."""
    return (J[..., 0, 0] * (J[..., 1, 1] * J[..., 2, 2] - J[..., 1, 2] * J[..., 2, 1])
            - J[..., 0, 1] * (J[..., 1, 0] * J[..., 2, 2] - J[..., 1, 2] * J[..., 2, 0])
            + J[..., 0, 2] * (J[..., 1, 0] * J[..., 2, 1] - J[..., 1, 1] * J[..., 2, 0]))


def hex_volumes(x, hexes):
    """Exact volumes of the deformed trilinear hexahedra.

    det J of a trilinear map is a polynomial of degree at most 2 in each natural
    coordinate, so 2 x 2 x 2 Gauss points integrate it exactly; this equals the volume
    formula of ``improper_style octa`` (checked in verification/magnetic_lattice).
    """
    xe = x[hexes]                                             # (M, 8, 3)
    J = jnp.einsum("gai,maj->mgji", DNDXI, xe)
    return _det3(J).sum(axis=1)


@dataclass(frozen=True)
class MagneticLattice:
    """A hexahedral mesh turned into the magnetic lattice.

    ``bonds`` (B, 2) and ``k_bond`` (B,) are the merged springs, with energy k r^2 per
    spring (the LAMMPS ``bond_style harmonic`` convention, rest length 0). ``mass`` are
    the lumped nodal masses (row sums of the consistent mass matrix), ``v0`` the element
    volumes, ``gint`` (M, 8, 3) the integrals of dN/dX used for the magnetic forces.
    """
    X0: np.ndarray
    hexes: np.ndarray
    bonds: np.ndarray
    k_bond: np.ndarray
    v0: np.ndarray
    mu: np.ndarray
    lam: np.ndarray
    mass: np.ndarray
    gint: np.ndarray

    @property
    def n_nodes(self) -> int:
        return self.X0.shape[0]

    def magnetic_coefficients(self, rhat):
        """Per-node coefficients c_a = sum_e mu_e (rhat_e . int dN_a/dX) for unit remanent
        directions ``rhat`` (M, 3) in the reference state, scaled so that the magnetic energy
        is -sum_a c_a (h . x_a) with h = B^a |B~r| / (mu0 G) (dimensionless; |h| is the
        field strength of the paper, B~r B^a / (mu0 G)). With h along x, c_a is the nodal
        force of the authors' force files."""
        rhat = jnp.asarray(rhat)
        per = jnp.einsum("maj,mj->ma", jnp.asarray(self.gint), rhat) * jnp.asarray(self.mu)[:, None]
        return jax.ops.segment_sum(per.ravel(), jnp.asarray(self.hexes).ravel(), num_segments=self.n_nodes)

    def spring_energy(self, x):
        d = x[self.bonds[:, 0]] - x[self.bonds[:, 1]]
        return jnp.sum(self.k_bond * jnp.sum(d * d, axis=1))

    def volumetric_energy(self, x):
        J = hex_volumes(x, self.hexes) / self.v0
        lnJ = jnp.log(J)
        return jnp.sum(self.v0 * (-self.mu * lnJ + 0.5 * self.lam * lnJ ** 2))

    def elastic_energy(self, x):
        """Springs plus volumetric term; ``x`` is (n_nodes, 3). Returns inf for an inverted element."""
        J = hex_volumes(x, self.hexes) / self.v0
        bad = jnp.any(J <= 0.0)
        lnJ = jnp.log(jnp.where(J > 0.0, J, 1.0))
        e = self.spring_energy(x) + jnp.sum(self.v0 * (-self.mu * lnJ + 0.5 * self.lam * lnJ ** 2))
        return jnp.where(bad, jnp.inf, e)

    def i1_energy_gauss(self, x):
        """The I1 part written on the element (G/2 tr(F^T F) at the Gauss points); equals
        ``spring_energy`` exactly. Used only as a check."""
        Xe = jnp.asarray(self.X0)[self.hexes]
        J = jnp.einsum("gai,maj->mgji", DNDXI, Xe)
        det = jnp.linalg.det(J)
        dNdX = jnp.einsum("gai,mgij->mgaj", DNDXI, jnp.linalg.inv(J))
        F = jnp.einsum("mai,mgaj->mgij", x[self.hexes], dNdX)
        return jnp.sum(0.5 * self.mu[:, None] * det * jnp.sum(F * F, axis=(2, 3)))


def build_lattice(X0, hexes, mu, lam, rho) -> MagneticLattice:
    """Turn a hexahedral mesh into the lattice (as in the authors' MATLAB generator).

    ``X0`` (N, 3) reference positions; ``hexes`` (M, 8) node indices in C3D8 order
    (positive volume); ``mu``, ``lam`` the shear modulus and the coefficient of
    (ln J)^2 / 2 (scalars or per element); ``rho`` the density.
    """
    X0 = np.asarray(X0, float)
    hexes = np.asarray(hexes, np.int64)
    M = hexes.shape[0]
    mu_e = np.broadcast_to(np.asarray(mu, float), (M,)).copy()
    lam_e = np.broadcast_to(np.asarray(lam, float), (M,)).copy()
    L, Nm, gint, vol = (np.asarray(a) for a in element_integrals(X0[hexes]))
    if np.any(vol <= 0):
        raise ValueError("an element has non-positive volume: check the node order (C3D8)")
    # springs: k = -mu L_ab / 2 per element pair, merged over shared pairs
    a, b = PAIRS[:, 0], PAIRS[:, 1]
    k_el = -0.5 * mu_e[:, None] * L[:, a, b]                 # (M, 28)
    i = hexes[:, a].ravel()
    j = hexes[:, b].ravel()
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    key = lo * X0.shape[0] + hi
    uniq, inv = np.unique(key, return_inverse=True)
    k_bond = np.bincount(inv, weights=k_el.ravel(), minlength=len(uniq))
    bonds = np.stack([uniq // X0.shape[0], uniq % X0.shape[0]], axis=1)
    mass = np.bincount(hexes.ravel(), weights=(rho * Nm.sum(axis=1)).ravel(), minlength=X0.shape[0])
    return MagneticLattice(X0=X0, hexes=jnp.asarray(hexes), bonds=jnp.asarray(bonds),
                           k_bond=jnp.asarray(k_bond), v0=jnp.asarray(vol), mu=jnp.asarray(mu_e),
                           lam=jnp.asarray(lam_e), mass=jnp.asarray(mass), gint=jnp.asarray(gint))


def magnetic_energy(x, coeff, h):
    """-sum_a c_a (h . x_a): the energy of the remanent magnetisation in a uniform field."""
    return -jnp.sum(coeff * (x @ h))


def field_vector(b, phi):
    """h = b (cos phi, 0, sin phi): field of strength ``b`` at angle ``phi`` (rad) from +x in the x-z plane."""
    return jnp.stack([b * jnp.cos(phi), jnp.zeros_like(phi * b), b * jnp.sin(phi)])


def wall_lj93_energy(z, z_wall, eps, sigma, rc, weight=1.0):
    """LAMMPS ``fix wall/lj93`` below the solid: eps [2/15 (s/r)^9 - (s/r)^3], shifted to zero at
    r = rc, for each node at distance r = z - z_wall < rc. ``weight`` scales eps per node (a coarse
    mesh standing for several nodes of a finer one). Returns inf if a node is at or below the wall."""
    r = z - z_wall
    inside = r < rc
    rr = jnp.where(inside & (r > 0), r, rc)
    s3 = (sigma / rr) ** 3
    off = 2.0 / 15.0 * (sigma / rc) ** 9 - (sigma / rc) ** 3
    e = eps * (2.0 / 15.0 * s3 ** 3 - s3 - off)
    total = jnp.sum(weight * jnp.where(inside, e, 0.0))
    return jnp.where(jnp.any(r <= 0), jnp.inf, total)


def gravity_energy(z, mass, g):
    """sum_a m_a g z_a (LAMMPS ``fix gravity`` along -z with its energy switched on)."""
    return g * jnp.sum(mass * z)
