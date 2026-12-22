"""Mode-by-mode stability of the pressurised sphere in the continuum shell theory of Knoche and Kierfeld (2011).

On the spherical branch the capsule is a sphere of radius lam R0 at the pressure
p1(lam) = 2 Y (lam - 1) / ((1 - nu) R0 lam^2) (their Eq. 31). Its energy is invariant
under rotations, so the second variation of G = F - p V does not couple
deformations of different spherical-harmonic degree l. For axisymmetric,
torsionless deformations of degree l there are two: a normal displacement
a P_l(cos theta) and a tangential displacement b dP_l(cos theta)/d theta. The
second variation restricted to them is a 2 x 2 matrix K_l(lam), and the sphere
is unstable to mode l (under pressure control) where det K_l < 0.

Here K_l is computed without discretising the meridian: the deformed meridian
X(theta) = c + (lam + a P_l) e_rho + b P_l' e_theta is differentiated exactly
(automatic differentiation in theta), the strains of the paper's Eqs. 5 and 6
and the energy density of its Eq. 7 are evaluated pointwise, and the integral
of Eq. 14 is taken by Gauss-Legendre quadrature in theta (the integrand is
smooth on [0, pi], so the quadrature converges exponentially; 200 and 400
points agree to round-off). The Hessian in (a, b) at a = b = 0 is again exact
automatic differentiation. This is an independent reference for the
discretised model: no grid in s0, no polygon.

For comparison, the shallow-shell (Donnell) estimate with the wavenumber
k^2 = l (l + 1) / R^2 of degree l is |p_l| = (2 / R) (E_B k^2 + Y / (R^2 k^2)),
whose minimum over a continuous k is the classical 4 sqrt(Y E_B) / R^2 (Eq. 35).
"""
from __future__ import annotations

import os
from functools import lru_cache

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def legendre(l: int, x):
    """P_l(x) by the three-term recurrence (differentiable)."""
    p0, p1 = jnp.ones_like(x), x
    if l == 0:
        return p0
    for n in range(1, l):
        p0, p1 = p1, ((2 * n + 1) * x * p1 - n * p0) / (n + 1)
    return p1


@lru_cache(maxsize=None)
def _compiled(l: int, n_quad: int):
    """Compiled K_l(lam, p, EB, nu) for one degree l and one quadrature size."""
    xg, wg = np.polynomial.legendre.leggauss(n_quad)
    th = jnp.asarray(0.5 * np.pi * (xg + 1.0))
    w = jnp.asarray(0.5 * np.pi * wg)

    def K(lam, p, EB, nu):
        def X(t, ab):
            a, b = ab
            P = legendre(l, jnp.cos(t))
            dP = jax.grad(lambda u: legendre(l, jnp.cos(u)))(t)
            erho = jnp.array([jnp.sin(t), -jnp.cos(t)])
            eth = jnp.array([jnp.cos(t), jnp.sin(t)])
            return jnp.array([0.0, 1.0]) + (lam + a * P) * erho + b * dP * eth

        def density(t, ab):
            x = X(t, ab)
            d1 = jax.jacfwd(X)(t, ab)
            d2 = jax.jacfwd(jax.jacfwd(X))(t, ab)
            r, z = x
            rp, zp = d1
            rpp, zpp = d2
            ls = jnp.sqrt(rp ** 2 + zp ** 2)
            dpsi = (rp * zpp - zp * rpp) / ls ** 2              # d psi / d s0
            es = ls - 1.0
            ephi = r / jnp.sin(t) - 1.0
            Ks = dpsi - 1.0
            Kphi = (zp / ls - jnp.sin(t)) / jnp.sin(t)          # (sin psi - sin psi0) / r0
            ws = 0.5 / (1.0 - nu ** 2) * (es ** 2 + 2 * nu * es * ephi + ephi ** 2)
            wb = 0.5 * EB * (Ks ** 2 + 2 * nu * Ks * Kphi + Kphi ** 2)
            return 2.0 * jnp.pi * jnp.sin(t) * (ws + wb) - p * jnp.pi * r ** 2 * zp

        def G(ab):
            return jnp.sum(w * jax.vmap(lambda t: density(t, ab))(th))

        return jax.hessian(G)(jnp.zeros(2))

    return jax.jit(K)


def second_variation(l: int, lam: float, EB: float, nu: float = 0.5, p: float | None = None, n_quad: int = 400):
    """The 2 x 2 matrix K_l of the second variation of G = F - p V at the sphere of stretch lam, in the amplitudes
    (a, b) of the normal displacement a P_l(cos theta) and the tangential displacement b dP_l/d theta (R0 = Y = 1).
    p defaults to the pressure of the spherical branch at lam."""
    if p is None:
        p = 2.0 * (lam - 1.0) / ((1.0 - nu) * lam ** 2)
    return np.asarray(_compiled(int(l), int(n_quad))(float(lam), float(p), float(EB), float(nu)))


def critical_stretch(l: int, EB: float, nu: float = 0.5, lo: float = 0.6, hi: float = 0.9999, n_quad: int = 400):
    """Stretch lam_l < 1 of the sphere where det K_l first vanishes on the spherical branch (bisection), with the
    pressure, the volume ratio lam^3 and the shape ratio b/a of the critical mode. None if det K_l > 0 on [lo, hi]."""
    def det(lam):
        if l == 0:
            return second_variation(l, lam, EB, nu, n_quad=n_quad)[0, 0]
        return np.linalg.det(second_variation(l, lam, EB, nu, n_quad=n_quad))

    grid = np.linspace(hi, lo, 41)
    vals = [det(x) for x in grid]
    k = next((i for i in range(1, len(grid)) if vals[i] < 0 <= vals[i - 1]), None)
    if k is None:
        return None
    a, b = grid[k], grid[k - 1]                              # det(a) < 0 <= det(b)
    for _ in range(60):
        m = 0.5 * (a + b)
        if det(m) < 0:
            a = m
        else:
            b = m
    lam = 0.5 * (a + b)
    K = second_variation(l, lam, EB, nu, n_quad=n_quad)
    w, v = np.linalg.eigh(K)
    vec = v[:, 0]
    p = 2.0 * (lam - 1.0) / ((1.0 - nu) * lam ** 2)
    return dict(l=l, lam=lam, p=p, v=lam ** 3, b_over_a=float(vec[1] / vec[0]) if l > 0 else 0.0)


def donnell_pressure(l: int, EB: float, R: float = 1.0) -> float:
    """Shallow-shell estimate |p_l| = (2/R) (E_B k^2 + 1/(R^2 k^2)), k^2 = l (l + 1) / R^2 (Y = 1)."""
    k2 = l * (l + 1) / R ** 2
    return 2.0 / R * (EB * k2 + 1.0 / (R ** 2 * k2))
