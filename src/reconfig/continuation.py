"""Following a curve of equilibria through its limit points (pseudo-arc-length).

A loaded structure has a curve of equilibria: with a force F conjugate to one
unknown, the points y = (x, F) with grad E(x) = F e. In general the curve is
the solution set of G(y) = 0, G: R^(n+1) -> R^n. Raising the force step by
step stops at the first limit point, where F is largest, and prescribing the
displacement stops where the displacement turns back (snap-back). Following
the curve by its arc length passes both.

Each step predicts a point along the tangent and corrects it with Newton's
method on G(y) = 0 together with t . (y - y_k) = ds, where t is the tangent at
the last point y_k (pseudo-arc-length). The tangent is the null vector of the
Jacobian dG/dy, oriented so that the curve does not turn back on itself.
Lengths along the curve are measured in scaled variables y / scale, so that
unknowns of different units (lengths, angles, forces) count alike.

Every point returned satisfies G = 0 to the requested tolerance. Where the
force F passes zero, the point is an equilibrium of the unloaded structure: a
stable state, or, on a branch where the force falls with displacement, a
stationary point that is often the transition state (check it with
:func:`reconfig.classify`).

References: E. Riks, Int. J. Solids Struct. 15, 529 (1979),
doi:10.1016/0020-7683(79)90081-7; M. A. Crisfield, Comput. Struct. 13, 55
(1981), doi:10.1016/0045-7949(81)90108-5; E. Doedel, H. B. Keller,
J. P. Kernevez, Int. J. Bifurcation Chaos 1, 493 (1991),
doi:10.1142/S0218127491000397.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

Array = np.ndarray


@dataclass
class Curve:
    """Points of a solution curve of G(y) = 0, in the order they were followed."""

    y: Array                     # (m, n+1) points; each satisfies |G| <= tol
    dyds: Array                  # (m, n+1) tangents dy/ds (ds measured in scaled variables)
    converged: bool              # False if a step failed with ds at ds_min
    message: str
    n_residual: int = 0          # evaluations of G
    n_jacobian: int = 0          # evaluations of dG/dy
    newton_iterations: list = field(default_factory=list)
    counts: Array = None         # (m, 2) evaluations of G and dG/dy up to each point
    corner_steps: list = field(default_factory=list)   # indices of points reached by a corner step

    def sign_changes(self, values: Array) -> Array:
        """Indices k with values[k] and values[k + 1] of opposite sign (or values[k + 1] = 0)."""
        v = np.asarray(values)
        return np.where((v[:-1] != 0) & (np.sign(v[:-1]) != np.sign(v[1:])))[0]

    def folds(self, component: int) -> Array:
        """Indices k where component ``component`` turns back between points k and k + 1:
        limit points of that component (for example the largest and smallest force)."""
        return self.sign_changes(self.dyds[:, component])


class _Scaled:
    """G and its Jacobian in scaled variables z = y / scale, with evaluation counts."""

    def __init__(self, residual, jacobian, scale):
        self.residual, self.jacobian, self.scale = residual, jacobian, scale
        self.n_res = 0
        self.n_jac = 0

    def G(self, z):
        self.n_res += 1
        return np.asarray(self.residual(z * self.scale), float)

    def J(self, z):
        self.n_jac += 1
        return np.asarray(self.jacobian(z * self.scale), float) * self.scale[None, :]


def _tangent(J: Array, t_ref: Array) -> Array:
    """Unit null vector of J (n x (n+1)) with t . t_ref > 0, from the bordered system."""
    A = np.vstack([J, t_ref[None, :]])
    rhs = np.zeros(A.shape[0])
    rhs[-1] = 1.0
    try:
        t = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        t = None
    if t is None or not np.all(np.isfinite(t)):
        # t_ref is (nearly) orthogonal to the null space: take the null vector from the SVD
        t = np.linalg.svd(J)[2][-1]
        if t @ t_ref < 0:
            t = -t
    return t / np.linalg.norm(t)


def _correct(S: _Scaled, z_pred, z_k, t_k, ds, tol, xtol, max_newton):
    """Newton on [G(z); t_k . (z - z_k) - ds] = 0. Returns (z, iterations) or (None, iterations)."""
    z = z_pred.copy()
    for it in range(1, max_newton + 1):
        g = S.G(z)
        if not np.all(np.isfinite(g)):
            return None, it
        r = np.concatenate([g, [t_k @ (z - z_k) - ds]])
        A = np.vstack([S.J(z), t_k[None, :]])
        try:
            dz = np.linalg.solve(A, -r)
        except np.linalg.LinAlgError:
            return None, it
        z = z + dz
        if np.linalg.norm(dz) <= xtol:
            g = S.G(z)
            if np.all(np.isfinite(g)) and np.linalg.norm(g) <= tol:
                return z, it
    return None, max_newton


def follow(residual: Callable[[Array], Array], jacobian: Callable[[Array], Array], y0,
           direction, ds: float = 0.02, ds_min: float = 1e-7, ds_max: float = 0.1,
           max_steps: int = 5000, scale=None, tol: float = 1e-9, xtol: float = 1e-10,
           max_newton: int = 8, max_turn: Optional[float] = 30.0, corner_ds: float = 1e-4,
           stop: Optional[Callable[[Array], bool]] = None,
           corner_component: Optional[int] = None, corner_step: float = 1e-3) -> Curve:
    """Follow the curve G(y) = 0 from ``y0`` in the direction ``direction``.

    Parameters
    ----------
    residual : y -> G(y), n values for n + 1 unknowns.
    jacobian : y -> dG/dy, an n x (n + 1) array.
    y0 : a point on the curve (|G(y0)| <= tol); it is not corrected.
    direction : the first tangent is oriented so that it has a positive dot
        product with this vector (in scaled variables).
    ds, ds_min, ds_max : first, smallest and largest step in scaled arc length.
        The step grows after quick Newton convergence and shrinks after slow
        or failed convergence.
    scale : typical size of each unknown; lengths along the curve are measured
        in y / scale. Default: ones.
    tol, xtol : Newton stops when |G| <= tol and the last correction is below
        ``xtol`` in scaled variables.
    max_turn : a step whose tangent turns by more than this angle (degrees) is
        retried with half the step, down to ``corner_ds``; below that the turn
        is accepted as a corner of the curve (the Jacobian jumps where a
        contact closes). None turns the check off.
    stop : y -> bool, checked at every new point; the curve ends at the first
        point where it returns True.
    corner_component, corner_step : where the Jacobian jumps (a contact closes),
        the curve can turn by more than 90 degrees; the arc-length condition of
        the old tangent then has no solution beyond the corner. If a step fails
        and ``corner_component`` is given, steps of ``corner_step`` (scaled) are
        taken with that component prescribed instead, in the direction it was
        moving, until arc-length steps work again. Use a component that keeps
        growing through corners, such as the controlled displacement of a load
        path. These points are listed in ``Curve.corner_steps``.

    Returns a :class:`Curve`. ``converged`` is False if a step failed even at
    ``ds_min`` (and a corner step failed too); the points found up to then are
    returned.
    """
    y0 = np.asarray(y0, float)
    scale = np.ones_like(y0) if scale is None else np.asarray(scale, float)
    if scale.shape != y0.shape or np.any(scale <= 0):
        raise ValueError("scale must be positive, one entry per unknown")
    S = _Scaled(residual, jacobian, scale)
    z = y0 / scale
    g0 = S.G(z)
    if g0.shape[0] != y0.size - 1:
        raise ValueError("G must return one equation fewer than there are unknowns")
    if not np.linalg.norm(g0) <= tol:
        raise ValueError(f"the starting point is not on the curve: |G| = {np.linalg.norm(g0):.3g} > tol")
    d = np.asarray(direction, float) / scale
    if np.linalg.norm(d) == 0:
        raise ValueError("direction is zero")
    t = _tangent(S.J(z), d / np.linalg.norm(d))
    Z, T, its, C, corners = [z.copy()], [t.copy()], [], [(S.n_res, S.n_jac)], []
    cos_turn = None if max_turn is None else np.cos(np.deg2rad(max_turn))
    message, ok = f"stopped after {max_steps} steps", True
    for _ in range(max_steps):
        ds_try = ds
        while True:
            z_new, it = _correct(S, z + ds_try * t, z, t, ds_try, tol, xtol, max_newton)
            if z_new is not None:
                t_new = _tangent(S.J(z_new), t)
                if cos_turn is None or t_new @ t >= cos_turn or ds_try <= corner_ds:
                    break
            ds_try *= 0.5
            if ds_try < ds_min:
                z_new = None
                break
        corner = False
        if z_new is None and corner_component is not None:
            e = np.zeros_like(z)
            e[corner_component] = 1.0
            sgn = 1.0 if t[corner_component] >= 0 else -1.0
            z_new, it = _correct(S, z + sgn * corner_step * e, z, e, sgn * corner_step, tol, xtol, max_newton)
            if z_new is not None:
                t_new = _tangent(S.J(z_new), sgn * e)
                corner = True
        if z_new is None:
            ok, message = False, f"no convergence with step {ds_try:.2g} < ds_min at point {len(Z) - 1}"
            break
        its.append(it)
        z, t = z_new, t_new
        Z.append(z.copy())
        T.append(t.copy())
        C.append((S.n_res, S.n_jac))
        if corner:
            corners.append(len(Z) - 1)
            ds = max(corner_step, ds_min)
        else:
            ds = ds_try
            if it <= 2:
                ds = min(1.5 * ds, ds_max)
            elif it >= 5:
                ds = max(0.6 * ds, ds_min)
        if stop is not None and stop(z * scale):
            message = "stop condition met"
            break
    Y = np.array(Z) * scale
    return Curve(y=Y, dyds=np.array(T) * scale, converged=ok, message=message,
                 n_residual=S.n_res, n_jacobian=S.n_jac, newton_iterations=its,
                 counts=np.array(C), corner_steps=corners)


def refine_on_curve(residual, jacobian, curve: Curve, k: int, fn: Callable[[Array, Array], float],
                    scale=None, tol: float = 1e-9, xtol: float = 1e-10, max_newton: int = 8,
                    max_iter: int = 60, rtol: float = 1e-12, along: Optional[int] = None):
    """The point between curve points k and k + 1 where ``fn(y, dyds)`` changes sign.

    Steps of length 0 <= ds <= |z_(k+1) - z_k| are taken from point k along its
    tangent and corrected onto the curve; the sign change is bracketed in ds
    and narrowed by the Illinois (modified regula falsi) rule. Use
    ``fn = lambda y, t: t[j]`` for a limit point of component j and
    ``fn = lambda y, t: y[j]`` for a zero of component j. With ``along = j``
    the points between k and k + 1 are parametrised by component j instead
    (needed across a corner step, see :func:`follow`). Returns (y, dyds).
    """
    scale = np.ones(curve.y.shape[1]) if scale is None else np.asarray(scale, float)
    S = _Scaled(residual, jacobian, scale)
    z0 = curve.y[k] / scale
    t0 = curve.dyds[k] / scale
    t0 = t0 / np.linalg.norm(t0)
    z1 = curve.y[k + 1] / scale
    if along is None:
        h = t0
        b = float(t0 @ (z1 - z0))
    else:
        h = np.zeros_like(z0)
        h[along] = 1.0
        b = float(z1[along] - z0[along])
        t0 = _tangent(S.J(z0), np.sign(b) * h)

    def point(ds):
        if ds == 0.0:
            return z0, t0
        zz, _ = _correct(S, z0 + ds * h, z0, h, ds, tol, xtol, max_newton)
        if zz is None:
            raise RuntimeError(f"corrector failed at ds = {ds:.3g} while refining")
        return zz, _tangent(S.J(zz), t0 if along is None else np.sign(b) * h)

    a = 0.0
    za, ta = point(a)
    zb, tb = point(b)
    fa, fb = fn(za * scale, ta * scale), fn(zb * scale, tb * scale)
    if fa == 0.0:
        return za * scale, ta * scale
    if np.sign(fa) == np.sign(fb):
        raise ValueError("fn does not change sign between the two curve points")
    side = 0
    for _ in range(max_iter):
        c = b - fb * (b - a) / (fb - fa)
        zc, tc = point(c)
        fc = fn(zc * scale, tc * scale)
        if fc == 0.0 or abs(b - a) <= rtol * max(1.0, abs(b)):
            return zc * scale, tc * scale
        if np.sign(fc) == np.sign(fb):
            b, fb = c, fc
            if side == -1:
                fa *= 0.5
            side = -1
        else:
            a, fa = c, fc
            if side == 1:
                fb *= 0.5
            side = 1
        zb, tb = zc, tc
    return zc * scale, tc * scale


def equilibrium_path(landscape, x0, index: int, direction: float = 1.0, **kwargs) -> Curve:
    """Equilibria of a structure loaded by a force F conjugate to unknown ``index``.

    The curve is grad E(x) = F e_index, followed from the unloaded equilibrium
    ``x0`` (F = 0) in the direction in which x[index] grows (``direction`` =
    +1) or falls (-1). The unknowns are y = (x, F); ``landscape`` needs a
    gradient and a Hessian. Extra keyword arguments go to :func:`follow`; by
    default the loaded unknown is the ``corner_component``.
    """
    x0 = np.asarray(x0, float)
    n = x0.size
    e = np.zeros(n)
    e[index] = 1.0

    def G(y):
        return landscape.grad(y[:n]) - y[n] * e

    def J(y):
        return np.hstack([landscape.hess(y[:n]), -e[:, None]])

    d = np.zeros(n + 1)
    d[index] = direction
    kwargs.setdefault("corner_component", index)
    return follow(G, J, np.append(x0, 0.0), d, **kwargs)
