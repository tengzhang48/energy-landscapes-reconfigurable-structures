"""Static landscape of the chain: stationary points, the front coordinate, pinned fronts, Eq. 4.

The front coordinate is the number of switched units, p(x) = sum_i s_i(x), with s_i = (x^s0 - x_i)/(x^s0 - x^s1)
(0 unswitched, 1 switched). It is linear in x. The constrained profile E_c(p) is the lowest energy at fixed p,
found by Newton's method on the Lagrange conditions grad E = lambda grad p, p(x) = p. Along it dE_c/dp = lambda,
so where lambda = 0 the constrained minimum is a stationary point of E itself: a minimum where E_c has a minimum
(a pinned front), an index-1 saddle where E_c has a maximum (the constrained minimum is stable in every direction
but p). A profile without a zero of lambda has no stationary point along it.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from reconfig import classify


class Counter:
    """Counts energy, gradient and Hessian evaluations of a chain."""

    def __init__(self, chain):
        self.c, self.n_E, self.n_g, self.n_H = chain, 0, 0, 0

    def __getattr__(self, name):            # everything else (n, x_s0, switched_fraction, ...) from the chain
        return getattr(self.c, name)

    def E(self, x):
        self.n_E += 1
        return self.c.E(x)

    def grad(self, x):
        self.n_g += 1
        return self.c.grad(x)

    def hess(self, x):
        self.n_H += 1
        return self.c.hess(x)

    def landscape(self):
        from reconfig import Landscape
        return Landscape(self.E, self.grad, self.hess)


def newton(chain, x, tol=1e-11, max_iter=80):
    """Newton's method on grad E = 0 (no line search): converges to the stationary point nearest to a good start."""
    x = np.asarray(x, float).copy()
    for _ in range(max_iter):
        g = chain.grad(x)
        if np.max(np.abs(g)) < tol:
            return x, True
        x = x - np.linalg.solve(chain.hess(x), g)
        if not np.all(np.isfinite(x)):
            return x, False
    return x, bool(np.max(np.abs(chain.grad(x))) < 1e-9)


def kind(chain, x, tol=1e-10):
    c = classify(chain.landscape(), x, tol=tol)
    return c.kind, c.index, float(c.eigenvalues[0]), float(c.grad_norm)


def project(chain, x, p):
    """The point nearest to x (in x) with front coordinate p."""
    a = -1.0 / (chain.x_s0 - chain.x_s1)
    s = chain.switched_fraction(x).sum()
    return x + (p - s) / (a * chain.n) * np.ones(chain.n)


def _null_basis(n):
    """Orthonormal basis of the vectors with zero sum (the directions that keep p fixed)."""
    q, _ = np.linalg.qr(np.vstack([np.ones(n), np.eye(n)[:-1]]).T)
    return q[:, 1:]


_BASES = {}


def constrained_min(chain, x, p, tol=1e-11, max_iter=500):
    """Minimum of E at fixed p near x: trust-region Newton (SciPy trust-exact) in the directions that keep p fixed.

    p is linear in x, so x = x_p + Z y with Z an orthonormal basis of the zero-sum vectors and x_p the uniform shift
    of the start onto the constraint. Returns (x, lambda, converged), lambda = dE_c/dp from grad E = lambda grad p.
    """
    from scipy.optimize import minimize as sp_minimize
    n = chain.n
    Z = _BASES.setdefault(n, _null_basis(n))
    a = -1.0 / (chain.x_s0 - chain.x_s1)
    x0 = project(chain, np.asarray(x, float), p)
    res = sp_minimize(lambda y: chain.E(x0 + Z @ y), np.zeros(n - 1), jac=lambda y: Z.T @ chain.grad(x0 + Z @ y),
                      hess=lambda y: Z.T @ chain.hess(x0 + Z @ y) @ Z, method="trust-exact",
                      options={"gtol": tol, "maxiter": max_iter})
    y = res.x
    for _ in range(10):                       # Newton polish where the reduced Hessian is positive definite
        gy = Z.T @ chain.grad(x0 + Z @ y)
        if np.max(np.abs(gy)) < tol:
            break
        Hy = Z.T @ chain.hess(x0 + Z @ y) @ Z
        if np.linalg.eigvalsh(Hy)[0] <= 0:
            break
        y = y - np.linalg.solve(Hy, gy)
    x = x0 + Z @ y
    g = chain.grad(x)
    lam = float(np.mean(g) / a)
    ok = bool(np.max(np.abs(Z.T @ g)) < 1e-9)
    return x, lam, ok


def profile(chain, x_start, ps):
    """E_c(p) along ps, each solve started from the previous one. Returns dict of arrays and the states."""
    x = np.asarray(x_start, float)
    E, L, X, ok = [], [], [], []
    for p in ps:
        x, lam, conv = constrained_min(chain, x, p)
        E.append(chain.E(x))
        L.append(lam)
        X.append(x.copy())
        ok.append(conv)
    return dict(p=np.asarray(ps, float), E=np.asarray(E), lam=np.asarray(L), X=np.asarray(X), ok=np.asarray(ok))


def stationary_on_profile(chain, prof, jump=0.5):
    """Zeros of lambda along a profile, each solved exactly (lambda(p) = 0) and refined by Newton on grad E = 0.

    A sign change across a jump of the constrained minimum (a change of branch, |dx| > ``jump`` mm between
    neighbouring points) is not a stationary point and is skipped. Returns a list of dicts: p, x, energy, kind,
    index, lowest eigenvalue.
    """
    out = []
    p, lam, X = prof["p"], prof["lam"], prof["X"]
    for j in np.nonzero(np.sign(lam[:-1]) != np.sign(lam[1:]))[0]:
        if np.linalg.norm(X[j + 1] - X[j]) > jump or not (prof["ok"][j] and prof["ok"][j + 1]):
            continue
        cache = {}

        def lam_of(q):
            start = X[j] if abs(q - p[j]) < abs(q - p[j + 1]) else X[j + 1]
            x, l, _ = constrained_min(chain, start, q)
            cache[q] = x
            return l

        try:
            q = brentq(lam_of, p[j], p[j + 1], xtol=1e-12, rtol=1e-12)
        except ValueError:
            continue
        x, ok = newton(chain, cache.get(q, X[j]))
        k = kind(chain, x)
        out.append(dict(p=float(chain.switched_fraction(x).sum()), x=x, energy=chain.E(x), converged=ok, kind=k[0],
                        index=k[1], lowest=k[2]))
    return out


def follow_pinned(chain_of_k, k0, x_min, x_sad, k_max=1.0, factor=1.08, rtol=1e-3):
    """Follow a pinned front (minimum) and the saddle ahead of it as k grows, until they merge.

    chain_of_k(k) builds the chain for coupling k. Returns (rows, k_last, k_first_failed): rows are
    (k, barrier, lowest eigenvalue of the minimum, lowest eigenvalue of the saddle). The merging point is located
    by bisection between the last k where both exist and the first where they do not.
    """
    def both(k, xm, xs):
        ch = chain_of_k(k)
        xm2, okm = newton(ch, xm)
        xs2, oks = newton(ch, xs)
        if not (okm and oks):
            return None
        km, ks = kind(ch, xm2), kind(ch, xs2)
        if km[1] != 0 or ks[1] != 1 or np.linalg.norm(xm2 - xs2) < 1e-6:
            return None
        return xm2, xs2, ch.E(xs2) - ch.E(xm2), km[2], ks[2]

    rows, k = [], k0
    r = both(k, x_min, x_sad)
    if r is None:
        raise RuntimeError("no pinned front at the starting coupling")
    xm, xs = r[0], r[1]
    while k < k_max:
        r = both(k, xm, xs)
        if r is None:
            break
        xm, xs = r[0], r[1]
        rows.append((k, r[2], r[3], r[4]))
        k *= factor
    lo, hi = rows[-1][0], k
    xlo = (xm, xs)
    while hi - lo > rtol * lo:
        mid = 0.5 * (lo + hi)
        r = both(mid, *xlo)
        if r is None:
            hi = mid
        else:
            lo, xlo = mid, (r[0], r[1])
            rows.append((mid, r[2], r[3], r[4]))
    rows.sort()
    return rows, lo, hi


def e_tot(pot, N):
    """Eq. 4 (p. 9725): sum over j = 1..N of V(x_j) - V(x^s0), x_j = j (x^s0 - x^s1)/(N + 1)."""
    s = pot.summary()
    xs1, xs0 = s["x_s1"], s["x_s0"]
    j = np.arange(1, N + 1)
    xj = xs1 + j * (xs0 - xs1) / (N + 1)
    return float(np.sum(pot.v(xj) - s["V_s0"]))


def end_nucleus_guess(pot, k, n):
    """Critical front at a free end from the continuum first integral, sampled at the units.

    For a slowly varying profile u(s) (s in units) the static equation k u'' = V'(u) with u'(0) = 0 (free end)
    and u -> x^s0 far away has the first integral (k/2) u'^2 = V(u) - V(x^s0). The end value u_c is the root of
    V(u_c) = V(x^s0) between x^s1 and the barrier top; s(u) follows by quadrature.
    """
    from scipy.integrate import quad
    s = pot.summary()
    xb, xs0, Vs0 = s["x_b"], s["x_s0"], s["V_s0"]
    uc = brentq(lambda u: float(pot.v(u)) - Vs0, s["x_s1"] + 1e-6, xb)
    us = np.linspace(uc, xs0 - 1e-3 * (xs0 - uc), 400)
    integrand = lambda u: 1.0 / np.sqrt(max(2.0 * (float(pot.v(u)) - Vs0) / k, 1e-300))
    svals = [0.0]
    for a, b in zip(us[:-1], us[1:]):
        svals.append(svals[-1] + quad(integrand, a, b, limit=200)[0])
    svals = np.asarray(svals)
    x = np.interp(np.arange(n), svals, us, right=xs0)
    return x, uc
