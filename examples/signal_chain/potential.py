"""The on-site potential V(x; d) of one bistable unit, from two sources.

- ``beam``: our corotational beam model (beam.py) with the inputs of SETUP.md; the unit force (twice the force of one
  beam) is fitted with a seventh-order polynomial and integrated, as in the Supporting Information (p. 2).
- ``fig3a``: the authors' own V, read from Fig. 3A (fig3a_potentials.json), fitted with an eighth-order polynomial
  as in the main text (p. 9725). Available for d = 17.0, 17.5, 18.0, 18.5 mm.

Both are shifted so that the lower minimum is at x = 0 with V = 0 (the paper's x^s1 = 0). Outside the fitted range
the polynomial is continued by the parabola that matches V, V' and V'' at the end of the range, so that V stays
convex there instead of following the polynomial's tail.

Units: mm, N, mJ (N mm).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

HERE = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Potential:
    """V(x) = P(x) on [lo, hi]; parabolic continuation outside. ``coef``: polynomial in numpy.polyval order."""
    coef: tuple
    lo: float
    hi: float
    label: str = ""

    # -- JAX functions --------------------------------------------------------------------------------
    def V(self, x):
        c = jnp.asarray(self.coef)
        d1 = jnp.polyder(c)
        d2 = jnp.polyder(d1)

        def tail(x0):
            return jnp.polyval(c, x0), jnp.polyval(d1, x0), jnp.polyval(d2, x0)

        v_lo, g_lo, h_lo = tail(self.lo)
        v_hi, g_hi, h_hi = tail(self.hi)
        inner = jnp.polyval(c, jnp.clip(x, self.lo, self.hi))
        left = v_lo + g_lo * (x - self.lo) + 0.5 * h_lo * (x - self.lo) ** 2
        right = v_hi + g_hi * (x - self.hi) + 0.5 * h_hi * (x - self.hi) ** 2
        return jnp.where(x < self.lo, left, jnp.where(x > self.hi, right, inner))

    def dV(self, x):
        return jax.grad(lambda y: self.V(y))(x) if jnp.ndim(x) == 0 else jax.vmap(jax.grad(self.V))(x)

    # -- NumPy helpers ----------------------------------------------------------------------------------
    def v(self, x):
        return np.asarray(self.V(jnp.asarray(x, dtype=float)))

    def f(self, x):
        x = jnp.atleast_1d(jnp.asarray(x, dtype=float))
        return np.asarray(jax.vmap(jax.grad(self.V))(x))

    def stationary(self):
        """(x_s1, x_b, x_s0) and (V there): the zeros of V' in the fitted range."""
        c = np.asarray(self.coef)
        r = np.roots(np.polyder(c))
        r = np.sort(r[(np.abs(r.imag) < 1e-9) & (r.real > self.lo) & (r.real < self.hi)].real)
        return r, np.polyval(c, r)

    def summary(self):
        r, v = self.stationary()
        if len(r) != 3:
            raise ValueError(f"{self.label}: expected 3 stationary points in the fitted range, found {len(r)}: {r}")
        x1, xb, x0 = r
        return dict(x_s1=float(x1), x_b=float(xb), x_s0=float(x0), V_b=float(v[1]), V_s0=float(v[2]),
                    barrier_from_s0=float(v[1] - v[2]), dV=float(v[2] - v[0]),
                    k_s1=float(np.polyval(np.polyder(np.asarray(self.coef), 2), x1)),
                    k_s0=float(np.polyval(np.polyder(np.asarray(self.coef), 2), x0)))


def _shifted(coef, lo, hi, label):
    """Shift x and V so that the lower minimum is at x = 0 with V = 0."""
    c = np.asarray(coef, float)
    r = np.roots(np.polyder(c))
    r = r[(np.abs(r.imag) < 1e-9) & (r.real > lo) & (r.real < hi)].real
    mins = [x for x in r if np.polyval(np.polyder(c, 2), x) > 0]
    x1 = min(mins, key=lambda x: np.polyval(c, x))
    # P_new(x) = P(x + x1) - P(x1): compose with a shift
    p = np.poly1d(c)
    q = p(np.poly1d([1.0, x1])) - p(x1)
    return Potential(tuple(np.asarray(q.coeffs, float)), lo - x1, hi - x1, label)


@lru_cache(maxsize=None)
def from_fig3a(d: float) -> Potential:
    data = json.loads((HERE / "fig3a_potentials.json").read_text())["curves"]
    key = f"{d:.1f}"
    if key not in data:
        raise KeyError(f"Fig. 3A has curves for d = {sorted(data)} mm, not {key}")
    x, V = np.asarray(data[key]["x"]), np.asarray(data[key]["V"])
    coef = np.polyfit(x, V, 8)
    return _shifted(coef, float(x.min()), float(x.max()), f"Fig. 3A, d = {key} mm")


def beam_curve(d: float, depth=5.4, theta0_deg=15.0, n_el=40, axial="neo-hookean", dx=0.02, x_lo=-1.0, beyond=1.2,
               counter=None, strain="plane-stress", L=None, t=None, d0=19.0):
    """Unit force and energy along the displacement-controlled path of the beam model: (x, V, F, lowest eigenvalue).

    x from x_lo to (the second stable state + ``beyond``) mm; V and F are for the unit (two beams).
    """
    from beam import TiltedBeam
    kw = {} if L is None else {"L": L}
    kw.update({} if t is None else {"t": t})
    bm = TiltedBeam(depth=depth, theta0_deg=theta0_deg, n_el=n_el, axial=axial, strain=strain, **kw)
    v0 = (d0 - d) / 2.0           # each beam takes half of the change of d from its undeformed value d0
    z0, uB0 = bm.precompressed(v0)
    E0 = bm.energy(z0, uB0, v0)
    rng = np.random.default_rng(0)
    pts = []
    for direction in (+1, -1):
        z, x, F_prev, x_end = z0.copy(), 0.0, 0.0, None
        while True:
            x = round(x + direction * dx, 10)
            uB = uB0 - x
            z, lam = bm.relax(z + 1e-7 * rng.standard_normal(z.size), uB, v0, counter=counter)
            F = -2.0 * bm.reaction(z, uB, v0)
            pts.append((x, 2.0 * (bm.energy(z, uB, v0) - E0), F, lam))
            if direction < 0 and x <= x_lo:
                break
            if direction > 0:
                if x_end is None and F_prev < 0.0 <= F and x > 1.0:
                    x_end = x + beyond                   # past the second stable state
                if x_end is not None and x >= x_end:
                    break
                if x > 12.0:
                    raise RuntimeError("no second stable state found up to x = 12 mm")
            F_prev = F
    pts.append((0.0, 0.0, -2.0 * bm.reaction(z0, uB0, v0), np.linalg.eigvalsh(bm.hessian(z0, uB0, v0))[0]))
    a = np.array(sorted(pts))
    return a[:, 0], a[:, 1], a[:, 2], a[:, 3]


def from_curve(x, F, label, order=7, fit_lo=-0.3, fit_beyond=0.3):
    """Fit the unit force with a polynomial of the given order (SI p. 2) and integrate it to V (V(0) = 0).

    The fit covers x from ``fit_lo`` to the second stable state + ``fit_beyond`` (the paper's Fig. S3B fit covers
    about 0 to 6.2 mm); a wider range lets the steep walls dominate the least-squares fit.
    """
    zero = x[:-1][(np.sign(F[:-1]) < 0) & (np.sign(F[1:]) >= 0) & (x[:-1] > 1.0)]
    x_s0 = float(zero[0])
    sel = (x >= fit_lo) & (x <= x_s0 + fit_beyond)
    cf = np.polyfit(x[sel], F[sel], order)
    cv = np.polyint(cf)
    cv[-1] = -np.polyval(cv, 0.0)
    return _shifted(cv, float(x[sel].min()), float(x[sel].max()), label)


@lru_cache(maxsize=None)
def from_beam(d: float, depth=5.4, theta0_deg=15.0, n_el=40, axial="neo-hookean", strain="plane-stress") -> Potential:
    x, V, F, lam = beam_curve(d, depth, theta0_deg, n_el, axial, strain=strain)
    return from_curve(x, F, f"beam model, d = {d:.1f} mm, b = {depth:g} mm, {strain}")


def get(source: str, d: float, **kw) -> Potential:
    if source == "fig3a":
        return from_fig3a(d)
    if source == "beam":
        return from_beam(d, **kw)
    raise ValueError(f"unknown potential source {source!r} (use 'beam' or 'fig3a')")
