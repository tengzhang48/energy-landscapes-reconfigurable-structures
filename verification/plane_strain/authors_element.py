"""Literal NumPy transcription of the authors' MATLAB element (an independent reference).

Source: Wan et al. (2024), public code, MATLAB/Example/Buckle_Beam_cp001/
fem_tri_planestrain_Newton_Stable.m, functions ``element_energy_force_stiffness``,
``strain_energy_density``, ``shape_function_derivative`` and
``Gaussian_point_weight``. Line by line, with MATLAB's column-major F(:) and
its 1-based indices shifted to 0. Forces come from complex steps (exact to
rounding); the stiffness from the real parts of complex steps with
dh = 1e-5, which is an approximation (the authors' choice).

Only NumPy is used here, so this file checks the JAX model without sharing
any code with it.
"""
import numpy as np


def strain_energy_density(I1xy, Jv, mu, lam):
    strain_energy = 1 / 2 * mu * (I1xy - 2)
    strain_energy = strain_energy + (-mu * np.log(Jv) + 1 / 2 * lam * (np.log(Jv)) ** 2)
    return strain_energy


def shape_function_derivative(z1, z2, xa, ya):
    dNdz = np.array([[1.0, 0.0],
                     [0.0, 1.0],
                     [-1.0, -1.0]])
    dxdz = np.array([xa @ dNdz, ya @ dNdz])
    yita = np.linalg.det(dxdz)
    dNdx = dNdz @ np.linalg.inv(dxdz)           # MATLAB: dNdz/dxdz
    return dNdx, yita


def gaussian_point_weight():
    w = [0.5]
    xi = np.array([[1.0 / 3.0], [1.0 / 3.0]])
    return xi, w


def _F_col(F):
    """MATLAB F(:) (column-major)."""
    return F.ravel(order="F")


def _F_mat(v):
    """MATLAB reshape(v, 2, 2) (column-major)."""
    return np.asarray(v).reshape(2, 2, order="F")


def element_energy_force_stiffness(xa, ya, coordx, coordy, mu, lam, force_true=1, hessian_true=1, dh=1e-5):
    """Energy, force (= -dE/dx, order x1 y1 x2 y2 x3 y3) and stiffness of one triangle.

    ``dh`` is the complex step; 1e-5 is the authors' value ("Change the value dh if
    the simulation does not converge"). A smaller step makes the force exact.
    """
    xa, ya = np.asarray(xa, float), np.asarray(ya, float)
    coordx, coordy = np.asarray(coordx, float), np.asarray(coordy, float)
    fxy = np.zeros(6)
    kxy = np.zeros((6, 6))
    xi, w = gaussian_point_weight()
    z1, z2 = xi[0, 0], xi[1, 0]
    dNdx, yita = shape_function_derivative(z1, z2, coordx, coordy)

    Fxy = np.array([xa, ya]) @ dNdx
    Cxy = Fxy.T @ Fxy
    I1xy = np.trace(Cxy)
    Jv = np.linalg.det(Fxy)
    strain_energy = strain_energy_density(I1xy, Jv, mu, lam)
    strain_energy = strain_energy * yita * w[0]

    if force_true > 0:
        Fxy_h = np.zeros((6, 4), complex)
        for aa in range(3):                     # MATLAB aa = 1:3 -> rows 2aa-1, 2aa
            Fxy_h[2 * aa, :] = _F_col(Fxy)
            Fxy_h[2 * aa + 1, :] = _F_col(Fxy)
            Fxy_h[2 * aa, 0] += dNdx[aa, 0] * dh * 1j
            Fxy_h[2 * aa, 2] += dNdx[aa, 1] * dh * 1j
            Fxy_h[2 * aa + 1, 1] += dNdx[aa, 0] * dh * 1j
            Fxy_h[2 * aa + 1, 3] += dNdx[aa, 1] * dh * 1j

        def se_of(Fc):
            Cc = Fc.T @ Fc                     # MATLAB transpose (not conjugate)
            I1c = np.trace(Cc)
            Jc = Fc[0, 0] * Fc[1, 1] - Fc[0, 1] * Fc[1, 0]
            return strain_energy_density(I1c, Jc, mu, lam) * yita * w[0]

        for aa in range(6):
            Fxy_aa = _F_mat(Fxy_h[aa, :])
            strain_energy_aa = se_of(Fxy_aa)
            fxy[aa] = -np.imag(strain_energy_aa / dh)
            if hessian_true > 0:
                kxy[aa, aa] = 2 * (np.real(strain_energy - strain_energy_aa) / dh) / dh
                for bb in range(aa + 1, 6):
                    Fxy_bb = _F_mat(Fxy_h[bb, :])
                    strain_energy_bb = se_of(Fxy_bb)
                    Fxy_ab = Fxy_aa + Fxy_bb - Fxy
                    strain_energy_ab = se_of(Fxy_ab)
                    kxy[aa, bb] = (np.real(strain_energy_aa + strain_energy_bb - strain_energy
                                           - strain_energy_ab) / dh) / dh
                    kxy[bb, aa] = kxy[aa, bb]
    return strain_energy, fxy, kxy


def read_inp(path):
    """Nodes and CPE3 elements of the authors' Abaqus file (as their ``inp2mat``),
    0-based connectivity, in the code's frame (beam along y)."""
    lines = open(path).read().splitlines()
    i = lines.index("*Node") + 1
    nodes = []
    while not lines[i].startswith("*"):
        a = lines[i].split(",")
        nodes.append([float(a[1]), float(a[2])])
        i += 1
    if not lines[i].startswith("*Element, type=CPE3"):
        raise ValueError("expected the CPE3 element block after the nodes")
    i += 1
    els = []
    while not lines[i].startswith("*"):
        a = lines[i].split(",")
        els.append([int(a[1]), int(a[2]), int(a[3])])
        i += 1
    return np.array(nodes), np.array(els) - 1


def total_energy(xy, coord, connect, mu, lam):
    """The authors' ``total_energy``: xy = [x1; y1; x2; y2; ...]."""
    xy = np.asarray(xy, float).ravel()
    E = 0.0
    for t in connect:
        xa, ya = xy[2 * t], xy[2 * t + 1]
        s_e, _, _ = element_energy_force_stiffness(xa, ya, coord[t, 0], coord[t, 1], mu, lam, 0, 0)
        E += s_e
    return E
