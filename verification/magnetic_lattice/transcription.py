"""Literal NumPy transcription of the authors' code, kept as an independent reference.

Sources (Zenodo record 10.5281/zenodo.16934736, archive Magnetic_acutation.zip):

- ``matlab/creased_ribbon_lammps_octa_20240207.m``: converts the hexahedral mesh into the
  lattice (28 harmonic springs of zero rest length per element, lumped masses, element
  volumes) and computes the nodal magnetic forces for four magnetisation patterns;
- ``improper_octa.cpp`` (LAMMPS ``improper_style octa``, H. Ye 2018): the volume of an
  eight-node element and the force of the volumetric energy.

The record is licensed under CC BY 4.0. ``improper_octa.cpp`` is an add-on to LAMMPS and
carries its notice (Copyright (2003) Sandia Corporation, GNU General Public License).

The functions below follow the source line by line (loops, index tables and the order of
operations are kept), so that they can serve as a check of the JAX model in
``reconfig.models.magnetic_lattice``. They are slow; use them on a few elements at a time.
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# creased_ribbon_lammps_octa_20240207.m
# ---------------------------------------------------------------------------

N_LEFT = np.array([1] * 7 + [2] * 6 + [3] * 5 + [4] * 4 + [5] * 3 + [6, 6, 7]) - 1
N_RIGHT = np.array(list(range(2, 9)) + list(range(3, 9)) + list(range(4, 9)) + list(range(5, 9))
                   + list(range(6, 9)) + [7, 8, 8]) - 1


def gaussian_point_weight():
    """``Gaussian_point_weight``: 2 x 2 x 2 points, weights 1."""
    w = np.ones(8)
    xi = np.zeros((3, 8))
    x1d = [-1 / np.sqrt(3), 1 / np.sqrt(3)]
    for kk in range(2):
        for jj in range(2):
            for ii in range(2):
                nn = 4 * kk + 2 * jj + ii
                xi[0, nn] = x1d[ii]
                xi[1, nn] = x1d[jj]
                xi[2, nn] = x1d[kk]
    return xi, w


def shape_function(z1, z2, z3):
    """``shape_function``: trilinear shape functions (Abaqus C3D8 node order)."""
    return np.array([
        1 / 8 * (1 - z1) * (1 - z2) * (1 - z3),
        1 / 8 * (1 + z1) * (1 - z2) * (1 - z3),
        1 / 8 * (1 + z1) * (1 + z2) * (1 - z3),
        1 / 8 * (1 - z1) * (1 + z2) * (1 - z3),
        1 / 8 * (1 - z1) * (1 - z2) * (1 + z3),
        1 / 8 * (1 + z1) * (1 - z2) * (1 + z3),
        1 / 8 * (1 + z1) * (1 + z2) * (1 + z3),
        1 / 8 * (1 - z1) * (1 + z2) * (1 + z3)])


def shape_function_derivative(z1, z2, z3, xa, ya, za):
    """``shape_function_derivative``: returns dN/dx (8 x 3) and det J."""
    dNdz = np.array([
        [-((z2 - 1) * (z3 - 1)) / 8, -(z1 / 8 - 1 / 8) * (z3 - 1), -(z1 / 8 - 1 / 8) * (z2 - 1)],
        [((z2 - 1) * (z3 - 1)) / 8, (z1 / 8 + 1 / 8) * (z3 - 1), (z1 / 8 + 1 / 8) * (z2 - 1)],
        [-((z2 + 1) * (z3 - 1)) / 8, -(z1 / 8 + 1 / 8) * (z3 - 1), -(z1 / 8 + 1 / 8) * (z2 + 1)],
        [((z2 + 1) * (z3 - 1)) / 8, (z1 / 8 - 1 / 8) * (z3 - 1), (z1 / 8 - 1 / 8) * (z2 + 1)],
        [((z2 - 1) * (z3 + 1)) / 8, (z1 / 8 - 1 / 8) * (z3 + 1), (z1 / 8 - 1 / 8) * (z2 - 1)],
        [-((z2 - 1) * (z3 + 1)) / 8, -(z1 / 8 + 1 / 8) * (z3 + 1), -(z1 / 8 + 1 / 8) * (z2 - 1)],
        [((z2 + 1) * (z3 + 1)) / 8, (z1 / 8 + 1 / 8) * (z3 + 1), (z1 / 8 + 1 / 8) * (z2 + 1)],
        [-((z2 + 1) * (z3 + 1)) / 8, -(z1 / 8 - 1 / 8) * (z3 + 1), -(z1 / 8 - 1 / 8) * (z2 + 1)]])
    dxdz = np.array([xa @ dNdz, ya @ dNdz, za @ dNdz])
    yita = np.linalg.det(dxdz)
    dNdx = dNdz @ np.linalg.inv(dxdz)        # MATLAB: dNdz/dxdz
    return dNdx, yita


KAB = np.array([
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, -1, -1, 1, 1, 0, 0],
    [0, 1, 0, -1, 0, 0, 0, 0],
    [0, 1, 1, 0, -1, 0, 0, -1],
    [0, -1, 0, 1, 0, -1, 0, 1],
    [0, -1, 0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0, 0, 0],
    [0, 0, 0, 1, -1, 0, 0, 0]], float)

NC = np.array([
    [1, 4, 3, 2, 5, 8, 7, 6],
    [2, 1, 4, 3, 6, 5, 8, 7],
    [3, 2, 1, 4, 7, 6, 5, 8],
    [4, 3, 2, 1, 8, 7, 6, 5],
    [5, 8, 7, 6, 1, 4, 3, 2],
    [6, 5, 8, 7, 2, 1, 4, 3],
    [7, 6, 5, 8, 3, 2, 1, 4],
    [8, 7, 6, 5, 4, 3, 2, 1]]) - 1


def pressure_volume(mu, lam, v0, xa, ya, za):
    """``pressure_volume``: volume ve, energy pe, force fpe (24) and stiffness kpe of an element.

    The energy is v0 (-mu ln J + lam/2 (ln J)^2) with J = ve / v0.
    """
    ddve = np.zeros((24, 24))
    for i in range(4):
        ci = NC[:, i]
        K = KAB[np.ix_(ci, ci)]
        ddve[8:16, 16:24] += K * xa[i]
        ddve[16:24, 8:16] -= K * xa[i]
        ddve[16:24, 0:8] += K * ya[i]
        ddve[0:8, 16:24] -= K * ya[i]
        ddve[0:8, 8:16] += K * za[i]
        ddve[8:16, 0:8] -= K * za[i]
        cci = NC[:, i + 4]
        K = KAB[np.ix_(cci, cci)]
        ddve[8:16, 16:24] -= K * xa[i + 4]
        ddve[16:24, 8:16] += K * xa[i + 4]
        ddve[16:24, 0:8] -= K * ya[i + 4]
        ddve[0:8, 16:24] += K * ya[i + 4]
        ddve[0:8, 8:16] -= K * za[i + 4]
        ddve[8:16, 0:8] += K * za[i + 4]
    xyz = np.concatenate([xa, ya, za])
    dve = ddve @ xyz
    ve = dve @ xyz
    dve = dve / 24
    ddve = ddve / 12
    ve = ve / 72
    J = ve / v0
    pe = v0 * (-mu * np.log(J) + lam / 2 * np.log(J) ** 2)
    pp = v0 / J * (-mu + lam * np.log(J))
    dpp = v0 / J ** 2 * (mu + lam * (1 - np.log(J)))
    fpe = -pp * dve / v0
    kpe = pp * ddve / v0 + dpp * np.outer(dve, dve) / v0 ** 2
    return ve, pe, fpe, kpe


def element_lattice(xa, ya, za, rho):
    """The element loop of the MATLAB file for one element.

    Returns the 28 bond stiffnesses ks (before the factor mu/2), the lumped nodal masses
    ms (8), the volume v0 and kme (8 x 3, the integral of dN/dx over the element).
    """
    xi, w = gaussian_point_weight()
    kse = np.zeros((8, 8))
    me = np.zeros((8, 8))
    kme = np.zeros((8, 3))
    for k in range(8):
        dNdx, yita = shape_function_derivative(xi[0, k], xi[1, k], xi[2, k], xa, ya, za)
        kse += dNdx @ dNdx.T * yita * w[k]
        N = shape_function(xi[0, k], xi[1, k], xi[2, k])
        me += rho * np.outer(N, N) * yita * w[k]
        kme += dNdx * yita * w[k]
    ve, _, _, _ = pressure_volume(1.0, 1.0, 1.0, xa, ya, za)
    ms = me.sum(axis=0)
    ks = np.array([-kse[N_LEFT[j], N_RIGHT[j]] for j in range(28)])
    return ks, ms, ve, kme


def magnetic_angles(xc):
    """Residual-flux angles (rad, in the x-z plane) of an element with centre x-coordinate
    ``xc`` (mesh coordinates, before centring), for the patterns flat, left, center, right."""
    theta = np.pi * np.ones(4)
    if 12.6 < xc < 33.85:
        theta[1] = 110 / 180 * np.pi
        theta[2] = 120 / 180 * np.pi
    if 33.85 < xc < 59.65:
        theta[1] = -120 / 180 * np.pi
        theta[3] = 120 / 180 * np.pi
    if 59.65 < xc < 80.9:
        theta[2] = -120 / 180 * np.pi
        theta[3] = -110 / 180 * np.pi
    return theta


def magnetic_forces(coord, connect, mu, mu0=1.0, elements=None):
    """The magnetic-force loop: nodal x-forces (B_a along x, |B_r| = mu mu0) for the four
    patterns (flat, left, center, right); returns an array (4, n_nodes). The file output
    sets values below 1e-10 to zero and prints ten decimals."""
    B_a = np.array([1.0, 0.0, 0.0])
    nnode = coord.shape[0]
    fm = np.zeros((4, nnode, 3))
    idx = range(connect.shape[0]) if elements is None else elements
    xi, w = gaussian_point_weight()
    for ii in idx:
        node = connect[ii]
        xa, ya, za = coord[node, 0], coord[node, 1], coord[node, 2]
        kme = np.zeros((8, 3))
        for k in range(8):
            dNdx, yita = shape_function_derivative(xi[0, k], xi[1, k], xi[2, k], xa, ya, za)
            kme += dNdx * yita * w[k]
        xyz_c = coord[node].sum(axis=0) / 8
        theta = magnetic_angles(xyz_c[0])
        B_r = np.stack([np.cos(theta), np.zeros(4), np.sin(theta)], axis=1) * mu * mu0
        for jj in range(4):
            BBe = np.outer(B_a, B_r[jj])
            fme = (1.0 / mu0 * BBe) @ kme.T       # 3 x 8
            fm[jj, node, 0] += fme[0, :]
    return fm[:, :, 0]


# ---------------------------------------------------------------------------
# improper_octa.cpp, ImproperOcta::compute (one element)
# ---------------------------------------------------------------------------

def improper_octa_force(x8, mu, lamda, v0):
    """Force on the 8 nodes (8 x 3) of one element, as ImproperOcta::compute adds it,
    and the element volume ve. ``x8`` is (8, 3) in the order i1 i2 i3 i4 ele5..ele8
    (the C3D8 order of the data file). The C++ code computes no energy."""
    xa, ya, za = x8[:, 0], x8[:, 1], x8[:, 2]
    ddve = np.zeros((24, 24))
    for i in range(4):
        ci = [NC[j][i] for j in range(8)]
        for j in range(8):
            for k in range(8):
                ddve[8 + j][16 + k] += KAB[ci[j]][ci[k]] * xa[i]
                ddve[16 + j][8 + k] += -KAB[ci[j]][ci[k]] * xa[i]
                ddve[16 + j][k] += KAB[ci[j]][ci[k]] * ya[i]
                ddve[j][16 + k] += -KAB[ci[j]][ci[k]] * ya[i]
                ddve[j][8 + k] += KAB[ci[j]][ci[k]] * za[i]
                ddve[8 + j][k] += -KAB[ci[j]][ci[k]] * za[i]
        cci = [NC[j][i + 4] for j in range(8)]
        for j in range(8):
            for k in range(8):
                ddve[8 + j][16 + k] += -KAB[cci[j]][cci[k]] * xa[i + 4]
                ddve[16 + j][8 + k] += KAB[cci[j]][cci[k]] * xa[i + 4]
                ddve[16 + j][k] += -KAB[cci[j]][cci[k]] * ya[i + 4]
                ddve[j][16 + k] += KAB[cci[j]][cci[k]] * ya[i + 4]
                ddve[j][8 + k] += -KAB[cci[j]][cci[k]] * za[i + 4]
                ddve[8 + j][k] += KAB[cci[j]][cci[k]] * za[i + 4]
    xyz = np.concatenate([xa, ya, za])
    dve = np.array([sum(ddve[j][k] * xyz[k] for k in range(24)) for j in range(24)])
    ve = sum(dve[j] * xyz[j] for j in range(24)) / 72.0
    dve = dve / 24.0
    J = ve / v0
    if J < 0.0:
        raise ValueError("Negative volume!")
    pp = v0 / J * (-mu + lamda * np.log(J))
    fpe = -pp * dve / v0
    f = np.stack([fpe[0:8], fpe[8:16], fpe[16:24]], axis=1)
    return f, ve


# ---------------------------------------------------------------------------
# LAMMPS conventions used by the published input
# ---------------------------------------------------------------------------

def bond_harmonic(x_i, x_j, K, r0=0.0):
    """bond_style harmonic: E = K (r - r0)^2; returns E and the force on atom i."""
    d = x_i - x_j
    r = np.linalg.norm(d, axis=-1)
    E = K * (r - r0) ** 2
    fac = np.where(r > 0, -2 * K * (r - r0) / np.where(r > 0, r, 1), -2 * K)
    return E, fac[..., None] * d


def wall_lj93(z, zlo, eps, sigma, rc):
    """fix wall/lj93 (lo wall): energy (shifted to zero at rc) and z-force per atom."""
    delta = z - zlo
    inside = (delta < rc) & (delta > 0)
    d = np.where(inside, delta, 1.0)
    c1, c2 = 6 / 5 * eps * sigma ** 9, 3 * eps * sigma ** 3
    c3, c4 = 2 / 15 * eps * sigma ** 9, eps * sigma ** 3
    off = c3 / rc ** 9 - c4 / rc ** 3
    E = np.where(inside, c3 / d ** 9 - c4 / d ** 3 - off, 0.0)
    F = np.where(inside, c1 / d ** 10 - c2 / d ** 4, 0.0)
    return E, F
