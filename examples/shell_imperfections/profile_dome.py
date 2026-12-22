"""Clamped hemispherical shell with any axisymmetric dimple in its stress-free shape.

``ProfileDomeShell`` is ``ClampedDomeShell`` (reconfig.models.axisym_shell_clamped) with the
inward depth profile passed as a function instead of Abbasi's polynomial: the rest radius at polar
angle beta is R - depth(beta). The rest-shape construction below repeats its ``__init__`` step for
step with ``defect_depth(beta, delta, beta0)`` replaced by ``depth(beta)``; every other method
(energy, gradients, Hessian, volume, strains) is inherited unchanged. ``tests/test_shell_imperfections.py``
checks that with Abbasi's profile the two classes agree to round-off.

Profiles:
- ``gaussian_depth``: Lee et al. 2016, Eq. 2, w_I = -delta exp(-(beta/beta0)^2) (inward);
- ``tabulated_depth``: a profile read from a figure (Lee et al. 2016, Fig. 3b), as a smooth monotone
  interpolant of (beta, -w_I/delta) scaled by delta.
"""
from __future__ import annotations

import numpy as np
import jax.numpy as jnp
from scipy.interpolate import PchipInterpolator

from reconfig.models.axisym_shell_clamped import ClampedDomeShell

NU = 0.5


def lam_of(beta0: float, eta: float, nu: float = NU) -> float:
    """Lee et al. 2016, Eq. 3: lambda = [12(1 - nu^2)]^(1/4) eta^(1/2) beta0 (beta0 in rad)."""
    return (12.0 * (1.0 - nu ** 2)) ** 0.25 * np.sqrt(eta) * beta0


def beta0_of(lam: float, eta: float, nu: float = NU) -> float:
    """Inverse of :func:`lam_of`: the Gaussian width beta0 (rad) of a given lambda."""
    return lam / ((12.0 * (1.0 - nu ** 2)) ** 0.25 * np.sqrt(eta))


def gaussian_depth(delta: float, beta0: float):
    """Inward depth of Lee's Gaussian dimple (Eq. 2): delta exp(-(beta/beta0)^2), lengths in R."""
    def depth(beta):
        b = np.asarray(beta, float)
        return delta * np.exp(-(b / beta0) ** 2)
    return depth


def tabulated_depth(beta_tab, shape_tab, delta: float):
    """Inward depth delta * s(beta) from a table of the normalised shape s = -w_I/delta.

    s is the monotone cubic (PCHIP) interpolant of the table, s(0) = shape_tab[0] (normalised to 1 by
    the caller) and s = 0 beyond the last tabulated angle; the table must end at s = 0."""
    b_tab = np.asarray(beta_tab, float)
    s_tab = np.asarray(shape_tab, float)
    if abs(s_tab[-1]) > 1e-12:
        raise ValueError("the tabulated shape must end at zero")
    f = PchipInterpolator(b_tab, s_tab, extrapolate=False)
    b_end = float(b_tab[-1])

    def depth(beta):
        b = np.asarray(beta, float)
        v = np.where(b <= b_end, f(np.minimum(b, b_end)), 0.0)
        return delta * np.nan_to_num(v)
    return depth


class ProfileDomeShell(ClampedDomeShell):
    """Open hemisphere clamped at the equator whose stress-free shape carries the inward dimple
    R - depth(beta) (depth >= 0 inward, lengths in R); N segments on the meridian.

    ``delta`` is set to depth(0) and ``beta0`` to the optional ``width`` (bookkeeping only)."""

    def __init__(self, N: int, EB: float, depth, nu: float = NU, R: float = 1.0, Y: float = 1.0,
                 width: float | None = None):
        self.N = int(N)
        self.EB = float(EB)
        self.nu = float(nu)
        self.R = float(R)
        self.Y = float(Y)
        self.depth = depth
        self.delta = float(depth(np.array([0.0]))[0])
        self.beta0 = float("nan") if width is None else float(width)
        N = self.N
        # ---- rest shape: hemisphere of radius R with the inward dimple, equal rest arc length
        b = np.linspace(0.0, 0.5 * np.pi, 20001)
        rad = self.R - depth(b)
        r = rad * np.sin(b)
        z = rad * np.cos(b)
        ds = np.hypot(np.diff(r), np.diff(z))
        s = np.concatenate([[0.0], np.cumsum(ds)])
        L0 = s[-1]
        self.L0 = L0
        self.s0 = np.linspace(0.0, L0, N + 1)
        beta = np.interp(self.s0, s, b)
        rad = self.R - depth(beta)
        r0 = rad * np.sin(beta)
        z0 = rad * np.cos(beta)
        r0[0] = 0.0
        self.beta = beta
        self.r0, self.z0 = r0, z0
        # ---- rest quantities of the inscribed polygon (as in ``ClampedDomeShell``)
        dr, dz = np.diff(r0), np.diff(z0)
        self.l0 = np.hypot(dr, dz)
        lbar0 = np.empty(N + 1)
        lbar0[0], lbar0[-1] = self.l0[0], self.l0[-1]
        lbar0[1:-1] = 0.5 * (self.l0[:-1] + self.l0[1:])
        self.lbar0 = lbar0
        psi0 = np.unwrap(np.arctan2(dz, dr))
        self.psi0 = psi0
        self.dpsi0 = psi0[1:] - psi0[:-1]
        self.rbar0 = 0.5 * (r0[:-1] + r0[1:])
        self.A_seg = 2.0 * np.pi * self.rbar0 * self.l0
        A_node = np.zeros(N + 1)
        A_node[:-1] += np.pi * self.l0 / 2.0 * (r0[:-1] + self.rbar0)
        A_node[1:] += np.pi * self.l0 / 2.0 * (r0[1:] + self.rbar0)
        self.A_node = A_node
        self.psi0_node = 0.5 * (psi0[1:] + psi0[:-1])
        self.n_free = 2 * N - 3
        self.i_z0 = N - 2
        self.q_rest = np.zeros(self.n_free)
        self.V0 = float(self._volume_x(jnp.asarray(r0), jnp.asarray(z0)))
        self.A0 = float(np.sum(self.A_seg))
        self._build()


def make_gaussian_shell(N: int, eta: float, delta_bar: float, beta0: float) -> ProfileDomeShell:
    """Lee's Gaussian dimple on a hemisphere of R/t = eta: amplitude delta_bar thicknesses, width beta0."""
    EB = 1.0 / (eta ** 2 * 12.0 * (1.0 - NU ** 2))
    return ProfileDomeShell(N, EB, gaussian_depth(delta_bar / eta, beta0), width=beta0)


def make_tabulated_shell(N: int, eta: float, delta_bar: float, beta_tab, shape_tab) -> ProfileDomeShell:
    """A hemisphere of R/t = eta with a tabulated dimple shape scaled to delta_bar thicknesses."""
    EB = 1.0 / (eta ** 2 * 12.0 * (1.0 - NU ** 2))
    return ProfileDomeShell(N, EB, tabulated_depth(beta_tab, shape_tab, delta_bar / eta))
