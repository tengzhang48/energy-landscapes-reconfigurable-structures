"""Bistable von Mises truss with two degrees of freedom.

Two rigid bars (lengths l1, l2) meet at a hinge A = (x, y). Their outer ends
slide on the x axis against linear springs (k1, k2) and rotate against
torsional springs (kt1, kt2). The truss is stress-free with A at (0, h), and
it has a second, self-stressed state with A below the axis.

Source: G. Wan et al., J. Mech. Phys. Solids 183, 105503 (2024), Section 2,
Eqs. (2.1)-(2.2) and Fig. 1.

Units. The paper prints k in N/mm and kt in J/rad, but its reported energies
(for example 0.148 at S2) are the plain sum of the spring terms (0.018 at S2)
and the torsional terms (0.130 at S2). That sum is consistent if kt is in
N mm/rad, which makes all energies N mm = mJ. We use the printed numbers and
leave energies unitless here; do not quote them in joules.

The bar angles exist only for |y| < l1 (the shorter bar); outside that range
the energy is infinite, so the methods treat such points as inadmissible.
"""
import numpy as np

from reconfig import Landscape

PARAMS = dict(l1=5.0, l2=7.0, h=3.5, k1=0.1, k2=0.08, kt1=0.1, kt2=0.08)


def make_landscape(l1, l2, h, k1, k2, kt1, kt2) -> Landscape:
    t1r, t2r = np.arcsin(h / l1), np.arcsin(h / l2)
    y_max = min(l1, l2)

    def energy(X):
        x, y = X
        if not abs(y) < y_max:
            return np.inf
        t1, t2 = np.arcsin(y / l1), np.arcsin(y / l2)
        s1 = x - l1 * np.cos(t1) + l1 * np.cos(t1r)     # stretch of spring 1
        s2 = -x - l2 * np.cos(t2) + l2 * np.cos(t2r)    # stretch of spring 2
        return (0.5 * k1 * s1**2 + 0.5 * k2 * s2**2
                + 0.5 * kt1 * (t1 - t1r) ** 2 + 0.5 * kt2 * (t2 - t2r) ** 2)

    def gradient(X):
        x, y = X
        if not abs(y) < y_max:
            return np.full(2, np.nan)
        t1, t2 = np.arcsin(y / l1), np.arcsin(y / l2)
        c1, c2 = np.sqrt(l1**2 - y**2), np.sqrt(l2**2 - y**2)  # dtheta_i/dy = 1/c_i
        s1 = x - l1 * np.cos(t1) + l1 * np.cos(t1r)
        s2 = -x - l2 * np.cos(t2) + l2 * np.cos(t2r)
        dEdx = k1 * s1 - k2 * s2
        dEdy = (k1 * s1 * y / c1 + k2 * s2 * y / c2
                + kt1 * (t1 - t1r) / c1 + kt2 * (t2 - t2r) / c2)
        return np.array([dEdx, dEdy])

    return Landscape(energy, gradient)


LANDSCAPE = make_landscape(**PARAMS)
