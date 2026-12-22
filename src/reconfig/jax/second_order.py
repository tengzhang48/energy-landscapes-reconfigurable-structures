"""The second-order routes of Wan et al.'s MATLAB code, for JAX models with sparse Hessians.

The authors solve each stage of the binary-image search and the elastic band
as a root problem with MATLAB's ``fsolve`` and the exact Jacobian: the BITSS gradient with its
Hessian (``bitss_hessian.m``, ``total_gradient_Hessian``), and the band force
with its Jacobian (``NEB_Jacobian_NewTangt*.m``, ``FB``). This module solves
the same root problems:

- :func:`dogleg_solve`: Powell's dogleg trust-region method for F(x) = 0, with
  the Jacobian given as products and a solver;
- :func:`bitss_matlab`: BITSS as in ``bitss_hessian.m`` (f, alpha, beta, the code's
  barrier estimate, the weights updated at every third evaluation, a dogleg solve
  of grad E_BITSS = 0 with the exact Hessian at each distance step, at most 200
  iterations and 200 evaluations per step, stop when the target distance is below
  5 % of the initial one);
- :func:`neb_matlab`: the elastic band as in ``NEB_Jacobian_NewTangt*.m``
  (bisector tangent, the code's spring sign, the highest image climbing in the
  climbing stage), each stage a dogleg solve of F = 0 with the exact Jacobian.

The Jacobian of grad E_BITSS is sparse (the two Hessians) plus a rank-two term
and is solved by the Woodbury identity. The band's Jacobian is used through
exact products (automatic differentiation); its sparse part (the Hessians and
the scaled identities from the tangent) differs from it by a term of rank at
most 4 per image, so GMRES preconditioned by the sparse part converges in a
few iterations.

The root solver is written from the published method: the trust-region
algorithm for nonlinear equations after Nocedal and Wright (Numerical
Optimization, 2nd ed., Springer, 2006, Algorithms 4.1 and 11.5) with Powell's
dogleg step (their Procedure 11.6; M. J. D. Powell, in Numerical Methods for
Nonlinear Algebraic Equations, 1970), and the first radius, largest radius and
acceptance threshold that SciPy's trust-region minimizers use by default (1,
1000, 0.15). A rejected step cuts the radius to a quarter of the step length. It is not MATLAB's implementation. ``fsolve`` applies the same
method with its own rules, so the two take different steps, and a run here
does not repeat a MATLAB run step by step. The three tolerances play the part
of the ``fsolve`` options FunctionTolerance, StepTolerance and
OptimalityTolerance that the authors' scripts set or leave at their defaults;
:func:`dogleg_solve` states the tests that they stand for here.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, gmres, splu

import jax
import jax.numpy as jnp

from .hessian import sparse_hessian


class Counts:
    """Work counters: gradient (and energy) evaluations, Hessian assemblies, factorisations,
    Hessian-vector products (Jacobian products of the band count one per image)."""

    def __init__(self):
        self.gradients = self.energies = self.hessians = self.factorisations = self.hvps = 0

    def as_dict(self):
        return dict(gradient_evaluations=self.gradients, energy_only_evaluations=self.energies,
                    hessian_assemblies=self.hessians, factorisations=self.factorisations,
                    hessian_vector_products=self.hvps)


# ---------------------------------------------------------------------------
# dogleg
# ---------------------------------------------------------------------------

_EPS = np.finfo(float).eps


@dataclass
class DoglegResult:
    x: np.ndarray
    F: np.ndarray
    iterations: int
    evaluations: int
    status: str          # why it stopped
    root: bool           # the largest component of F is at most ftol


def _dogleg_step(J, F, g, radius):
    """The dogleg step p in a ball of the given radius, and the reduction of |F + J p|^2 / 2 that it predicts.

    p is the Newton step when that lies inside the ball. Otherwise it is the point on the boundary of the path
    that runs from the origin to the minimiser of the model along -g (the Cauchy point), and from there to the
    Newton step. A Newton step that is not finite, or that predicts less than the Cauchy point because the linear
    solve was inexact, is not used. g = J^T F must not be zero.
    """
    def predicted(p):
        Jp = J.matvec(p)
        return -float(g @ p) - 0.5 * float(Jp @ Jp)

    norm_g = float(np.linalg.norm(g))
    Jg = J.matvec(g)
    curvature = float(Jg @ Jg)
    inside = curvature > 0.0 and norm_g ** 3 / curvature < radius
    cauchy = -(norm_g ** 2 / curvature) * g if inside else -(radius / norm_g) * g
    p, reduction = cauchy, predicted(cauchy)
    if inside:
        newton = -J.solve(F)
        if np.all(np.isfinite(newton)):
            if float(np.linalg.norm(newton)) <= radius:
                q = newton
            else:
                d = newton - cauchy
                a, hb = float(d @ d), float(cauchy @ d)
                norm_c = float(np.linalg.norm(cauchy))
                c = (norm_c - radius) * (norm_c + radius)                      # negative: the Cauchy point is inside
                s = np.sqrt(max(0.0, hb * hb - a * c))
                tau = -c / (hb + s) if hb >= 0.0 else (-hb + s) / a          # the root between 0 and 1, without cancellation
                q = cauchy + min(max(tau, 0.0), 1.0) * d
            reduction_q = predicted(q)
            if np.all(np.isfinite(q)) and reduction_q >= reduction:
                p, reduction = q, reduction_q
    return p, reduction


def dogleg_solve(evaluate: Callable, x0, *, max_iter: int = 200, max_fev: int = 200, ftol: float = 1e-8,
                 xtol: float = 1e-8, gtol: float = 1e-6, radius: float = 1.0, max_radius: float = 1000.0,
                 eta: float = 0.15) -> DoglegResult:
    """Powell's dogleg trust-region method for F(x) = 0 (module docstring).

    ``evaluate(x)`` returns ``(F, make_J)``; ``make_J()`` builds the Jacobian at that point, an object with
    ``matvec``, ``rmatvec`` (J^T v) and ``solve`` (J^-1 r). F is evaluated once per trial point, and the
    Jacobian is built only where a step is taken and the solve goes on.

    A step is taken when the reduction of |F|^2 / 2 is more than ``eta`` times the predicted one. The radius
    becomes a quarter of the step length when that ratio is below 1/4 (never more than a quarter of the radius),
    and doubles (up to ``max_radius``) when the ratio is above 3/4 and the step reached the boundary. A trial point
    where F is not finite counts as a rejected step.

    The solve stops when max|F_i| <= ``ftol`` (the only stop that counts as a root), when max|(J^T F)_i| <=
    ``gtol`` (a stationary point of |F|^2 / 2, which need not be a root; the test is not scaled), when a step is
    no longer than ``xtol`` (``xtol`` + |x|), or at the caps.
    """
    if not 0.0 <= eta < 0.25 or radius <= 0.0 or max_radius < radius or min(ftol, xtol, gtol) < 0.0:
        raise ValueError("dogleg_solve needs 0 <= eta < 1/4, 0 < radius <= max_radius and tolerances >= 0")
    x = np.asarray(x0, float).copy()
    F, make_J = evaluate(x)
    fev, it = 1, 0
    if not np.all(np.isfinite(F)):
        return DoglegResult(x, F, it, fev, "residual not finite at the start", False)
    if np.max(np.abs(F)) <= ftol:
        return DoglegResult(x, F, it, fev, "residual below tolerance at the start", True)
    J = make_J()
    g = J.rmatvec(F)
    status = None
    if not np.all(np.isfinite(g)):
        status = "gradient not finite"
    elif np.max(np.abs(g)) <= gtol:
        status = "first-order optimal at the start"
    elif max_iter < 1:
        status = "max_iter"
    elif max_fev < 2:
        status = "max_fev"
    while status is None:
        it += 1
        p, predicted = _dogleg_step(J, F, g, radius)
        if not np.all(np.isfinite(p)):
            status = "step not finite"
            break
        length = float(np.linalg.norm(p))
        F_trial, make_trial = evaluate(x + p)
        fev += 1
        ratio = -1.0
        if np.all(np.isfinite(F_trial)) and predicted > 0.0:
            actual = -0.5 * float((F_trial - F) @ (F_trial + F))             # |F|^2 / 2 - |F_trial|^2 / 2
            if np.isfinite(actual):
                ratio = actual / predicted
        taken = ratio > eta
        if ratio < 0.25:
            radius = 0.25 * length
        elif ratio > 0.75 and length >= (1.0 - 1e-10) * radius:
            radius = min(2.0 * radius, max_radius)
        if taken:
            x, F = x + p, F_trial
            if np.max(np.abs(F)) <= ftol:
                status = "residual below tolerance"
                break
            J = make_trial()
            g = J.rmatvec(F)
            if not np.all(np.isfinite(g)):
                status = "gradient not finite"
            elif np.max(np.abs(g)) <= gtol:
                status = "first-order optimal"
        if status is None:
            if length <= xtol * (xtol + float(np.linalg.norm(x))):
                status = "step below tolerance"
            elif radius <= _EPS * (1.0 + float(np.linalg.norm(x))):
                status = "trust radius below tolerance"
            elif it >= max_iter:
                status = "max_iter"
            elif fev >= max_fev:
                status = "max_fev"
    return DoglegResult(x, F, it, fev, status, bool(np.all(np.isfinite(F)) and np.max(np.abs(F)) <= ftol))


# ---------------------------------------------------------------------------
# BITSS, the MATLAB way
# ---------------------------------------------------------------------------

@dataclass
class BitssMatlabResult:
    x1: np.ndarray
    x2: np.ndarray
    midpoint: np.ndarray
    history: list = field(default_factory=list)     # rows as the code's *_springstiff_*.txt: target, distance, ke, kd, E1, E2
    stages: list = field(default_factory=list)      # per distance step: dogleg iterations, evaluations, status
    counts: dict = field(default_factory=dict)

    @property
    def distance(self):
        return float(np.linalg.norm(self.x1 - self.x2))


def bitss_matlab(energy, x1, x2, plan, *, args=(), f=0.05, alpha=10.0, beta=0.1, stop_fraction=0.05,
                 max_steps=200, max_iter=200, max_fev=200, ftol=1e-8, xtol=1e-8, gtol=1e-6,
                 count_per_step=False, log=None) -> BitssMatlabResult:
    """BITSS as the authors' ``bitss_hessian.m``.

    ``energy(x, *args)``; ``plan`` from :func:`reconfig.jax.plan_sparse_hessian` for the
    exact sparse Hessians. Weights: ke = alpha / (2 E_B), kd = max(sqrt(|g1|^2 + |g2|^2) /
    (2.8284 beta d_i), E_B / (beta d_i^2)), E_B = the highest energy at 9 interior points of
    the segment minus the higher image energy; recomputed after each distance step and
    inside the solves at evaluations 1, 4, 7, ... of one counter that runs over the whole
    search (the published line 231 tests ``min_iter``, which is undefined there; the
    counter it must mean is ``num_iter``, the one the code increments and prints as
    "min_iter"). With ``count_per_step`` the counter restarts at every distance step, so
    the first evaluation of each step uses weights for the new target distance.

    Because the weights change inside a solve, as in the script, the residual that the root
    solver compares before and after a step is not one fixed function there. Such a step can
    be rejected although it would lower the residual under either set of weights.
    """
    cnt = Counts()
    vg = jax.jit(jax.value_and_grad(energy))
    E = jax.jit(energy)
    n = np.asarray(x1).size
    x1 = np.asarray(x1, float).copy()
    x2 = np.asarray(x2, float).copy()
    ts = np.arange(1, 10) / 10.0
    st = dict(ke=None, kd=None, calls=0, d0=float(np.linalg.norm(x1 - x2)))

    def value_grad(x):
        cnt.gradients += 1
        e, g = vg(jnp.asarray(x), *args)
        return float(e), np.asarray(g)

    def coef(a, b, ga, gb, d0):
        emin = max(float(E(jnp.asarray(a), *args)), float(E(jnp.asarray(b), *args)))
        emax = max(float(E(jnp.asarray((1 - t) * a + t * b), *args)) for t in ts)
        cnt.energies += 11
        eb = emax - emin
        st["ke"] = alpha / (2.0 * eb)
        st["kd"] = max(np.sqrt(float(ga @ ga) + float(gb @ gb)) / (2.8284 * beta * d0), eb / (beta * d0 ** 2))

    def evaluate(X):
        a, b = X[:n], X[n:]
        E1, G1 = value_grad(a)
        E2, G2 = value_grad(b)
        st["calls"] += 1
        if (st["calls"] - 1) % 3 == 0:
            coef(a, b, G1, G2, st["d0"])
        ke, kd, d0 = st["ke"], st["kd"], st["d0"]
        diff = a - b
        ad = float(np.linalg.norm(diff))
        F = np.concatenate([(1 + 2 * ke * (E1 - E2)) * G1 + 2 * kd * (1 - d0 / ad) * diff,
                            (1 + 2 * ke * (E2 - E1)) * G2 - 2 * kd * (1 - d0 / ad) * diff])
        return F, lambda: jacobian(a, b, E1, E2, G1, G2, ke, kd, d0, ad, diff)

    def jacobian(a, b, E1, E2, G1, G2, ke, kd, d0, ad, diff):
        H1 = sparse_hessian(energy, jnp.asarray(a), plan, args)
        H2 = sparse_hessian(energy, jnp.asarray(b), plan, args)
        cnt.hessians += 2
        c = 2 * kd * (1 - d0 / ad)
        I = sp.identity(n, format="csc")
        S = sp.bmat([[(1 + 2 * ke * (E1 - E2)) * H1 + c * I, -c * I],
                     [-c * I, (1 + 2 * ke * (E2 - E1)) * H2 + c * I]], format="csc")
        U = np.stack([np.concatenate([G1, -G2]), np.concatenate([diff, -diff])], axis=1)
        C = np.array([2 * ke, 2 * kd * d0 / ad ** 3])
        lu = splu(S)
        cnt.factorisations += 1
        SU = lu.solve(U)
        K = np.diag(1.0 / C) + U.T @ SU

        class Jac:
            @staticmethod
            def matvec(v):
                return S @ v + U @ (C * (U.T @ v))

            rmatvec = matvec

            @staticmethod
            def solve(r):
                y = lu.solve(r)
                return y - SU @ np.linalg.solve(K, U.T @ y)

        return Jac

    d_init = st["d0"]
    _, g1 = value_grad(x1)
    _, g2 = value_grad(x2)
    coef(x1, x2, g1, g2, d_init)
    hist = [dict(target=d_init, distance=d_init, ke=st["ke"], kd=st["kd"],
                 E1=float(E(jnp.asarray(x1), *args)), E2=float(E(jnp.asarray(x2), *args)))]
    stages = []
    X = np.concatenate([x1, x2])
    for step in range(1, max_steps + 1):
        st["d0"] *= 1.0 - f
        if count_per_step:
            st["calls"] = 0
        r = dogleg_solve(evaluate, X, max_iter=max_iter, max_fev=max_fev, ftol=ftol, xtol=xtol, gtol=gtol)
        X = r.x
        a, b = X[:n], X[n:]
        _, ga = value_grad(a)
        _, gb = value_grad(b)
        coef(a, b, ga, gb, st["d0"])
        hist.append(dict(target=st["d0"], distance=float(np.linalg.norm(a - b)), ke=st["ke"], kd=st["kd"],
                         E1=float(E(jnp.asarray(a), *args)), E2=float(E(jnp.asarray(b), *args))))
        stages.append(dict(step=step, iterations=r.iterations, evaluations=r.evaluations, status=r.status,
                           root=r.root, residual=float(np.max(np.abs(r.F))), F_squared=float(r.F @ r.F),
                           evaluation_counter=st["calls"]))
        if log:
            h = hist[-1]
            log(f"  step {step}: target {h['target']:.5f}, distance {h['distance']:.5f}, E1 {h['E1']:.9f}, "
                f"E2 {h['E2']:.9f}, dogleg {r.iterations} its / {r.evaluations} evaluations ({r.status}, "
                f"{'root' if r.root else 'not a root'}; |F|^2 {float(r.F @ r.F):.3e}; counter {st['calls']})")
        if st["d0"] < stop_fraction * d_init:
            break
    a, b = X[:n], X[n:]
    return BitssMatlabResult(a, b, 0.5 * (a + b), hist, stages, cnt.as_dict())


# ---------------------------------------------------------------------------
# The elastic band, the MATLAB way
# ---------------------------------------------------------------------------

def _band_force(energy, args, xa, xb, k, climb):
    """F(R) of NEB_Jacobian_NewTangt(_Saddle).m for the movable images R (N, n):
    F_i = -g_i + (g_i.tau_i) tau_i - k(|R_i+1 - R_i| - |R_i - R_i-1|) tau_i (the code's sign), bisector
    tangent; with ``climb`` the highest image has F = -g + 2 (g.tau) tau instead."""
    vg = jax.vmap(jax.value_and_grad(lambda x: energy(x, *args)))

    def force(R, ci):
        Ef, G = vg(R)
        P = jnp.concatenate([xa[None], R, xb[None]])
        a = P[1:-1] - P[:-2]
        b = P[2:] - P[1:-1]
        na = jnp.linalg.norm(a, axis=1, keepdims=True)
        nb = jnp.linalg.norm(b, axis=1, keepdims=True)
        t = a / na + b / nb
        nt = jnp.linalg.norm(t, axis=1, keepdims=True)
        tau = t / nt
        gt = jnp.sum(G * tau, axis=1, keepdims=True)
        F = -G + gt * tau - k * (nb - na) * tau
        if climb:
            Fc = -G + 2.0 * gt * tau
            F = jnp.where((jnp.arange(R.shape[0]) == ci)[:, None], Fc, F)
        c = jnp.where((jnp.arange(R.shape[0]) == ci)[:, None] & climb, 2.0 * gt, gt - k * (nb - na))
        return F, Ef, c, na, nb, nt

    return force


@dataclass
class NebMatlabResult:
    images: np.ndarray            # (N + 2, n), end states included
    energies: np.ndarray
    stages: list = field(default_factory=list)
    counts: dict = field(default_factory=dict)


def neb_matlab(energy, xa, xb, R0, plan, *, args=(), k=1e-5, climb=False, max_iter=5000, max_fev=50000,
               ftol=1e-6, xtol=1e-6, gtol=1e-6, counts: Counts | None = None) -> NebMatlabResult:
    """One stage of NEB_Jacobian_NewTangt.m (``climb=False``; k = 1e-5, 5000 iterations,
    50000 evaluations, tolerances 1e-6) or NEB_Jacobian_NewTangt_Saddle.m (``climb=True``;
    k = 3e-5, 100 iterations, 100 evaluations): a dogleg solve of F(R) = 0 with the exact
    Jacobian. ``R0`` (N, n) are the movable images, ``xa``, ``xb`` the end states. In the
    climbing stage the climbing image is the highest one at each evaluation, as in the code."""
    cnt = counts if counts is not None else Counts()
    R0 = np.asarray(R0, float)
    N, n = R0.shape
    xa_j, xb_j = jnp.asarray(xa), jnp.asarray(xb)
    force = _band_force(energy, tuple(args), xa_j, xb_j, k, climb)
    fjit = jax.jit(force)
    Ejit = jax.jit(jax.vmap(lambda x: energy(x, *args)))

    def flat_force(Rf, ci):
        return force(Rf.reshape(N, n), ci)[0].ravel()

    jvp_at = jax.jit(lambda Rf, v, ci: jax.jvp(lambda X: flat_force(X, ci), (Rf,), (v,))[1])
    vjp_at = jax.jit(lambda Rf, w, ci: jax.vjp(lambda X: flat_force(X, ci), Rf)[1](w)[0])

    def evaluate(Xf):
        R = jnp.asarray(Xf.reshape(N, n))
        ci = int(np.argmax(np.asarray(Ejit(R)))) if climb else -1      # the highest image climbs
        cnt.energies += N
        cnt.gradients += N
        F, Ef, c, na, nb, nt = fjit(R, ci)
        return np.asarray(F).ravel(), lambda: jacobian(Xf, ci, c, na, nb, nt)

    def jacobian(Xf, ci, c, na, nb, nt):
        Rn = Xf.reshape(N, n)
        Hs = [sparse_hessian(energy, jnp.asarray(Rn[i]), plan, args) for i in range(N)]
        cnt.hessians += N
        c, na, nb, nt = (np.asarray(v).ravel() for v in (c, na, nb, nt))
        I = sp.identity(n, format="csc")
        blocks = [[None] * N for _ in range(N)]
        for i in range(N):
            blocks[i][i] = -Hs[i] + c[i] * (1 / na[i] - 1 / nb[i]) / nt[i] * I
            if i > 0:
                blocks[i][i - 1] = -c[i] / (na[i] * nt[i]) * I
            if i < N - 1:
                blocks[i][i + 1] = c[i] / (nb[i] * nt[i]) * I
        lu = splu(sp.bmat(blocks, format="csc"))
        cnt.factorisations += 1
        Rf = jnp.asarray(Xf)

        def mv(v):
            cnt.hvps += N
            return np.asarray(jvp_at(Rf, jnp.asarray(v), ci))

        def rmv(w):
            cnt.hvps += N
            return np.asarray(vjp_at(Rf, jnp.asarray(w), ci))

        Aop = LinearOperator((N * n, N * n), matvec=mv, dtype=float)
        Mop = LinearOperator((N * n, N * n), matvec=lu.solve, dtype=float)

        class Jac:
            matvec = staticmethod(mv)
            rmatvec = staticmethod(rmv)

            @staticmethod
            def solve(r):
                y, info = gmres(Aop, r, M=Mop, rtol=1e-10, atol=0.0, restart=4 * N + 20, maxiter=4)
                # an unconverged y is still a direction: the dogleg step keeps it only if it beats the Cauchy point
                return y if np.all(np.isfinite(y)) else np.full_like(r, np.nan)

        return Jac

    r = dogleg_solve(evaluate, R0.ravel(), max_iter=max_iter, max_fev=max_fev, ftol=ftol, xtol=xtol, gtol=gtol)
    R = r.x.reshape(N, n)
    imgs = np.vstack([np.asarray(xa)[None], R, np.asarray(xb)[None]])
    Ef = np.asarray(jax.vmap(lambda x: energy(x, *args))(jnp.asarray(imgs)))
    stage = dict(N=N, k=k, climb=climb, iterations=r.iterations, evaluations=r.evaluations, status=r.status,
                 root=r.root, residual=float(np.max(np.abs(r.F))), F_squared=float(r.F @ r.F))
    return NebMatlabResult(imgs, Ef, [stage], cnt.as_dict())


def refine_band(R, xa, xb):
    """The code's interpolation to the next band: a new image between each pair (the average),
    including the pairs with the end states: N movable images become 2N + 1."""
    R = np.asarray(R)
    P = np.vstack([np.asarray(xa)[None], R, np.asarray(xb)[None]])
    out = []
    for i in range(len(P) - 1):
        if i > 0:
            out.append(P[i])
        out.append(0.5 * (P[i] + P[i + 1]))
    return np.array(out)
