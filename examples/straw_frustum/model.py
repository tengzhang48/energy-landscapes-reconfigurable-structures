"""One elastic frustum of a bendy straw: two unknowns, one energy ratio.

The frustum has two unknowns: zeta, the distance between the centres of its
bases, and phi, the relative angle between them. Eq. (1) of the source gives
the force F and moment M that hold it at (zeta, phi). They are the
derivatives of one energy U (dF/dphi = dM/dzeta exactly), which is the
paper's Eq. (A.3) after the change of variables of Eq. (A.1):

    zh = zeta / zetabar,   ph = r phi / zetabar,   gamma = beta / (alpha zetabar^2),

    U / (alpha zetabar^4) = 2 zh^4 - 4 zh^2 + 3/4 ph^4 - 2 ph^2 + 6 ph^2 zh^2 + 2
                            + gamma (zh^2 - 2 zh + ph^2 / 2 + 1).

In (zh, ph) the landscape depends on gamma alone; alpha zetabar^4 only sets
its size. U = 0 at the stress-free state (zh, ph) = (1, 0).

Source: D. Ilssar, D. M. Kochmann, J. Mech. Phys. Solids 217, 106818 (2026),
Eq. (1), Eqs. (A.1)-(A.3); the frustum model is from D. Ilssar, M. Pukshansky,
Y. Or, A. D. Gat, Phys. Rev. Appl. 18, 034041 (2022). See SETUP.md.

Units: E in N/mm^2 and lengths in mm give F in N, M in N mm and U in
N mm = mJ.
"""
import numpy as np
from scipy.optimize import brentq

from reconfig import Landscape

# Printed parameters (p. 6). Lengths in mm; E of the first unit cell,
# 0.92 GPa = 920 N/mm^2, the frustum of Fig. 3.
PAPER = dict(r=11.1, R=14.65, h=0.508, zeta_bar=-2.28, E=920.0)
CHI, L1, L2 = 3.78, 20.0, 20.0          # stiff frustum height and rigid tubes (mm)
GAMMA_PRINTED = 0.398                    # p. 6 and Fig. A.8


# ---------------------------------------------------------------- dimensional

def coefficients(E, h, r, R):
    """alpha (N/mm^3) and beta (N/mm) of the frustum, as printed on p. 3."""
    L = np.log(R / r)
    alpha = np.pi * E * h / (8.0 * (R - r) ** 3) * ((R + r) / 2.0 - (R - r) / L)
    beta = np.pi * E * h ** 3 * L / (12.0 * (R - r) ** 2)
    return alpha, beta


def gamma_of(E, h, r, R, zeta_bar):
    """The ratio gamma = beta / (alpha zetabar^2); it does not depend on E."""
    alpha, beta = coefficients(E, h, r, R)
    return beta / (alpha * zeta_bar ** 2)


def force_moment(zeta, phi, alpha, beta, zeta_bar, r):
    """Eq. (1) as printed: the force F and moment M that hold (zeta, phi)."""
    F = 4 * alpha * zeta * (2 * zeta ** 2 - 2 * zeta_bar ** 2 + 3 * r ** 2 * phi ** 2) + 2 * beta * (zeta - zeta_bar)
    M = r ** 2 * phi * (alpha * (12 * zeta ** 2 - 4 * zeta_bar ** 2 + 3 * r ** 2 * phi ** 2) + beta)
    return F, M


def energy_dimensional(zeta, phi, alpha, beta, zeta_bar, r):
    """U(zeta, phi) in mJ, zero at the stress-free state. dU/dzeta = F, dU/dphi = M."""
    return (2 * alpha * zeta ** 4 + (beta - 4 * alpha * zeta_bar ** 2) * zeta ** 2 - 2 * beta * zeta_bar * zeta
            + 0.75 * alpha * r ** 4 * phi ** 4 + 0.5 * (beta - 4 * alpha * zeta_bar ** 2) * r ** 2 * phi ** 2
            + 6 * alpha * r ** 2 * zeta ** 2 * phi ** 2 + 2 * alpha * zeta_bar ** 4 + beta * zeta_bar ** 2)


def to_physical(x, zeta_bar, r):
    """(zh, ph) -> (zeta in mm, phi in degrees)."""
    zh, ph = np.asarray(x, float)[..., 0], np.asarray(x, float)[..., 1]
    return zh * zeta_bar + 0.0, np.degrees(ph * zeta_bar / r) + 0.0     # + 0.0 avoids printing -0.0


# ---------------------------------------------------------------- normalised

def energy(x, gamma):
    """U / (alpha zetabar^4) of Eq. (A.3)."""
    z, p = x
    return (2 * z ** 4 - 4 * z ** 2 + 0.75 * p ** 4 - 2 * p ** 2 + 6 * p ** 2 * z ** 2 + 2
            + gamma * (z ** 2 - 2 * z + 0.5 * p ** 2 + 1))


def gradient(x, gamma):
    """(dU/dzh, dU/dph) / (alpha zetabar^4) = (F, M / r) / (alpha zetabar^3), Eq. (A.2)."""
    z, p = x
    return np.array([4 * z * (2 * z ** 2 - 2 + 3 * p ** 2) + 2 * gamma * (z - 1),
                     p * (12 * z ** 2 - 4 + 3 * p ** 2 + gamma)])


def hessian(x, gamma):
    z, p = x
    return np.array([[24 * z ** 2 - 8 + 12 * p ** 2 + 2 * gamma, 24 * z * p],
                     [24 * z * p, 12 * z ** 2 - 4 + 9 * p ** 2 + gamma]])


def make_landscape(gamma) -> Landscape:
    return Landscape(lambda x: energy(x, gamma), lambda x: gradient(x, gamma),
                     lambda x: hessian(x, gamma))


# ------------------------------------------------- closed-form stationary points

def gamma_c1():
    """Where the bent states vanish: the cubic 20 z^3 - (4 - g) z + g has a double root.

    At the double root z* = sqrt((4 - g)/60), and the condition reduces to
    (3 sqrt(60) / 2) g = (4 - g)^(3/2).
    """
    return brentq(lambda g: 1.5 * np.sqrt(60.0) * g - (4.0 - g) ** 1.5, 0.3, 0.8, xtol=1e-15)


GAMMA_C2 = 1.0   # where the inverted state and the maximum meet: 4 z^2 + 4 z + g has a double root


def stationary_points(gamma):
    """All stationary points of Eq. (A.3) from closed forms, as a dict name -> (zh, ph).

    On the axis ph = 0: (zh - 1)(4 zh^2 + 4 zh + gamma) = 0. Off the axis:
    ph^2 = (4 - gamma - 12 zh^2)/3 > 0 with 20 zh^3 - (4 - gamma) zh + gamma = 0.
    Names follow Fig. A.8: the bent states and the two pairs of saddles;
    "+"/"-" is the sign of ph (bent left is ph < 0 when zetabar < 0, see SETUP.md).
    """
    pts = {"stress-free": np.array([1.0, 0.0])}
    if gamma < 1.0:
        s = np.sqrt(1.0 - gamma)
        pts["inverted"] = np.array([(-1.0 - s) / 2.0, 0.0])
        pts["maximum"] = np.array([(-1.0 + s) / 2.0, 0.0])
    roots = np.roots([20.0, 0.0, -(4.0 - gamma), gamma])
    real = sorted(z.real for z in roots if abs(z.imag) < 1e-9 * max(1.0, abs(z)))
    for z in real:
        p2 = (4.0 - gamma - 12.0 * z ** 2) / 3.0
        if p2 <= 0.0:
            continue
        if z < 0.0:
            name = "saddle I-B"          # next to the inverted state
        elif len(real) == 3 and z == real[1]:
            name = "bent"
        else:
            name = "saddle S-B"          # between the stress-free and bent states
        p = np.sqrt(p2)
        pts[name + "+"] = np.array([z, p])
        pts[name + "-"] = np.array([z, -p])
    return pts


MINIMA = ("stress-free", "inverted", "bent+", "bent-")
