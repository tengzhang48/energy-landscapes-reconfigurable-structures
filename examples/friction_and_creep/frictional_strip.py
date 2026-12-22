"""A strip pushed onto a frictional table (Sano, Yamaguchi and Wada 2017): elastica with a friction condition at the tip.

Lengths in units of the strip length L, forces in EI/L^2, energies in EI/L. The strip is clamped vertically at the
origin and its tip touches the table at height -(1 - eps), eps = 1 - y0/L the vertical strain. With theta the angle of
the tangent from the downward vertical, t = (sin theta, -cos theta), the paper's shape equation (arXiv version, p. 3)
is

    theta'' = -fx cos theta - fy sin theta,   theta(0) = 0,  theta'(1) = 0 (no moment at the tip),

where (fx, fy) is the force of the table on the tip. With the tip held at (xi, -(1 - eps)) the unknowns are
theta'(0), fx, fy and the conditions theta'(1) = 0, x(1) = xi, y(1) = -(1 - eps). The bending energy is
E = (1/2) int theta'^2 ds. By virtual work, dE/dxi = fx at fixed eps: the reduced energy E(xi; eps) is a landscape over
the tip position, its stationary points are the equilibria without friction, and Coulomb friction |fx| <= mu fy holds
every tip position where the slope is small enough.

Point contact only: when the tip angle reaches pi/2 the strip near the tip lies on the table (areal contact), which
this model does not describe.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ellipe, ellipk

K_PIN = 4.493409457909064            # first positive root of tan k = k (pinned strip at small strain)


def shoot(p, n=800):
    """Integrate the elastica from the clamp for shooting parameters p = (kappa0, fx, fy), shape (..., 3).

    Fixed-step RK4 with n steps, vectorised over the leading dimensions. Returns the end state (..., 5):
    theta(1), theta'(1), x(1), y(1), E (bending energy).
    """
    p = np.asarray(p, float)
    k0, fx, fy = p[..., 0], p[..., 1], p[..., 2]
    th = np.zeros_like(k0)
    ka = k0.copy()
    x = np.zeros_like(k0)
    y = np.zeros_like(k0)
    E = np.zeros_like(k0)
    h = 1.0 / n

    def f(th, ka):
        return ka, -fx * np.cos(th) - fy * np.sin(th), np.sin(th), -np.cos(th), 0.5 * ka * ka

    for _ in range(n):
        a = f(th, ka)
        b = f(th + 0.5 * h * a[0], ka + 0.5 * h * a[1])
        c = f(th + 0.5 * h * b[0], ka + 0.5 * h * b[1])
        d = f(th + h * c[0], ka + h * c[1])
        th, ka, x, y, E = (th + h / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0]),
                           ka + h / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1]),
                           x + h / 6 * (a[2] + 2 * b[2] + 2 * c[2] + d[2]),
                           y + h / 6 * (a[3] + 2 * b[3] + 2 * c[3] + d[3]),
                           E + h / 6 * (a[4] + 2 * b[4] + 2 * c[4] + d[4]))
    return np.stack([th, ka, x, y, E], axis=-1)


def shape(p, n=800):
    """theta(s), x(s), y(s) at n + 1 points for one parameter set (for plots and checks)."""
    k0, fx, fy = map(float, p)
    th, ka, x, y = 0.0, k0, 0.0, 0.0
    h = 1.0 / n
    out = [(0.0, 0.0, 0.0)]

    def f(th, ka):
        return ka, -fx * math.cos(th) - fy * math.sin(th), math.sin(th), -math.cos(th)

    for _ in range(n):
        a = f(th, ka)
        b = f(th + 0.5 * h * a[0], ka + 0.5 * h * a[1])
        c = f(th + 0.5 * h * b[0], ka + 0.5 * h * b[1])
        d = f(th + h * c[0], ka + h * c[1])
        th += h / 6 * (a[0] + 2 * b[0] + 2 * c[0] + d[0])
        ka += h / 6 * (a[1] + 2 * b[1] + 2 * c[1] + d[1])
        x += h / 6 * (a[2] + 2 * b[2] + 2 * c[2] + d[2])
        y += h / 6 * (a[3] + 2 * b[3] + 2 * c[3] + d[3])
        out.append((th, x, y))
    return np.array(out)


def _newton(residual, p0, tol=1e-11, max_iter=40, step=1e-7):
    """Newton with a finite-difference Jacobian (all columns in one vectorised shot) and step halving."""
    p = np.asarray(p0, float).copy()
    m = p.size
    r = residual(p[None, :])[0]
    for it in range(max_iter):
        if np.max(np.abs(r)) < tol:
            return p, True, it
        dp = step * np.maximum(1.0, np.abs(p))
        P = np.repeat(p[None, :], m, axis=0) + np.diag(dp)
        J = ((residual(P) - r[None, :]) / dp[:, None]).T
        try:
            delta = np.linalg.solve(J, -r)
        except np.linalg.LinAlgError:
            return p, False, it
        lam = 1.0
        for _ in range(30):
            q = p + lam * delta
            rq = residual(q[None, :])[0]
            if np.all(np.isfinite(rq)) and np.max(np.abs(rq)) < (1 - 0.25 * lam) * np.max(np.abs(r)) + 1e-14:
                break
            lam *= 0.5
        p, r = q, rq
    return p, bool(np.max(np.abs(r)) < tol), max_iter


def solve_pinned(eps, xi, guess, n=800):
    """Clamped-pinned elastica with the tip held at (xi, -(1 - eps)). Returns (p, ok)."""
    h = 1.0 - eps

    def res(P):
        e = shoot(P, n)
        return np.stack([e[..., 1], e[..., 2] - xi, e[..., 3] + h], axis=-1)
    p, ok, _ = _newton(res, guess)
    return p, ok


def solve_free(eps, guess, n=800):
    """Equilibrium without friction: fx = 0, the tip free to slide on the table. Unknowns kappa0, fy.

    Returns (p = (kappa0, 0, fy), xi0, ok).
    """
    h = 1.0 - eps

    def res(P):
        Q = np.stack([P[..., 0], np.zeros_like(P[..., 0]), P[..., 1]], axis=-1)
        e = shoot(Q, n)
        return np.stack([e[..., 1], e[..., 3] + h], axis=-1)
    q, ok, _ = _newton(res, np.array([guess[0], guess[2]]))
    p = np.array([q[0], 0.0, q[1]])
    return p, float(shoot(p[None, :], n)[0, 2]), ok


def end_state(p, n=800):
    e = shoot(np.asarray(p, float)[None, :], n)[0]
    return dict(theta_tip=float(e[0]), x=float(e[2]), y=float(e[3]), E=float(e[4]))


def linear_guess(eps, sign=+1.0):
    """The paper's small-strain pinned solution (p. 3): fy = k^2, fx/fy = 2 sqrt(eps)/k, theta'(0) = (fx/fy) k^2."""
    a = sign * 2.0 * math.sqrt(eps) / K_PIN
    fy = K_PIN ** 2
    return np.array([a * K_PIN ** 2, a * fy, fy])


def pinned_branch(eps_list, sign=+1.0, n=800):
    """Follow the pinned (P) state, tip below the clamp (xi = 0), along increasing eps. Bulge to +x for sign = +1."""
    out = []
    guess = linear_guess(eps_list[0], sign)
    for eps in eps_list:
        p, ok = solve_pinned(eps, 0.0, guess, n)
        if not ok:
            raise RuntimeError(f"pinned state not found at eps = {eps}")
        st = end_state(p, n)
        out.append(dict(eps=float(eps), p=p, fx=float(p[1]), fy=float(p[2]), ratio=float(p[1] / p[2]), **st))
        guess = p
    return out


def eps_areal(n=800, lo=0.25, hi=0.40):
    """Strain at which the pinned tip angle reaches -pi/2 (the paper's end of the elastica solution): bisection."""
    branch = pinned_branch(list(np.linspace(0.01, lo, 25)), n=n)
    p_lo = branch[-1]["p"]
    th_lo = branch[-1]["theta_tip"]
    if th_lo <= -math.pi / 2:
        raise RuntimeError("tip angle already beyond pi/2 at the lower bracket")
    # march up to bracket
    eps = lo
    p = p_lo
    step = 0.01
    while True:
        e2 = eps + step
        p2, ok = solve_pinned(e2, 0.0, p, n)
        if not ok:
            raise RuntimeError(f"pinned state lost at eps = {e2}")
        if end_state(p2, n)["theta_tip"] <= -math.pi / 2:
            a, b, pa = eps, e2, p
            break
        eps, p = e2, p2
        if eps > hi:
            raise RuntimeError("no areal contact below the upper bracket")
    for _ in range(40):
        m = 0.5 * (a + b)
        pm, ok = solve_pinned(m, 0.0, pa, n)
        if end_state(pm, n)["theta_tip"] <= -math.pi / 2:
            b = m
        else:
            a, pa = m, pm
    pm, _ = solve_pinned(0.5 * (a + b), 0.0, pa, n)
    return 0.5 * (a + b), pm


def tip_branch(eps, p_start, xi_list, n=800):
    """Reduced landscape at fixed eps: follow the clamped-pinned solution as the tip is moved through xi_list."""
    out = []
    p = np.asarray(p_start, float)
    for xi in xi_list:
        p, ok = solve_pinned(eps, xi, p, n)
        if not ok:
            raise RuntimeError(f"tip branch lost at eps = {eps}, xi = {xi}")
        st = end_state(p, n)
        out.append(dict(xi=float(xi), p=p, fx=float(p[1]), fy=float(p[2]), **st))
    return out


def cantilever_closed_form(eps):
    """Frictionless equilibrium (fx = 0) from elliptic integrals: Euler's cantilever elastica under a tip load.

    With tip angle alpha and q = sin(alpha/2): sqrt(fy) = K(q), vertical reach 2E(q)/K(q) - 1 = 1 - eps,
    horizontal reach 2q/K(q). Solved for q by bisection. Returns dict(fy, xi0, alpha).
    """
    def reach(q):
        m = q * q
        return 2.0 * ellipe(m) / ellipk(m) - 1.0
    a, b = 1e-9, 0.999999
    target = 1.0 - eps
    for _ in range(200):
        q = 0.5 * (a + b)
        if reach(q) > target:
            a = q
        else:
            b = q
    q = 0.5 * (a + b)
    K = ellipk(q * q)
    return dict(fy=float(K * K), xi0=float(2 * q / K), alpha=float(2 * math.asin(q)))


def slide_to(eps, p, xi, mu_stop, direction, n=800, dxi=0.01, tol=1e-9, max_iter=80, trace=None):
    """Slide the tip from xi in `direction` (+1 or -1) until |fx| = mu_stop fy; march along the branch in steps of dxi,
    then locate the stop by Illinois false position on g = |fx|/fy - mu_stop. Past the frictionless position (fx of
    the other sign) or past lift-off (fy <= 0) g is taken negative, so the stop found is the first one on the way.
    Returns (xi_stop, p_stop, ok); ok is False if the tip angle reaches pi/2 first or the stop is not converged."""
    def g(q):
        if q[2] <= 0:
            return -mu_stop - 1.0                      # the tip would lift off: beyond any stop
        if np.sign(q[1]) != s0:
            return -mu_stop - abs(q[1]) / q[2]         # past the frictionless position
        return abs(q[1]) / q[2] - mu_stop
    cur_p = np.asarray(p, float)
    s0 = np.sign(cur_p[1])
    cur_xi, g_cur = xi, g(cur_p)
    while True:
        nxt = cur_xi + direction * dxi
        q, ok = solve_pinned(eps, nxt, cur_p, n)
        if not ok:
            return cur_xi, cur_p, False
        if abs(end_state(q, n)["theta_tip"]) >= math.pi / 2:
            return nxt, q, False
        g_nxt = g(q)
        if trace is not None:
            trace.append((float(nxt), float(abs(q[1]) / q[2]) if q[2] > 0 else math.inf, float(q[2]),
                          bool(np.sign(q[1]) == s0)))
        if g_nxt <= 0:
            a, b, ga, gb, pa = cur_xi, nxt, g_cur, g_nxt, cur_p
            side = 0
            for _ in range(max_iter):
                m = b - gb * (b - a) / (gb - ga)
                qm, okm = solve_pinned(eps, m, pa, n)
                gm = g(qm)
                if okm and abs(gm) < tol:
                    return m, qm, True
                if gm > 0:
                    a, ga, pa = m, gm, qm
                    if side == +1:
                        gb *= 0.5                      # Illinois step: the retained end is weighted down
                    side = +1
                else:
                    b, gb = m, gm
                    if side == -1:
                        ga *= 0.5
                    side = -1
                if abs(b - a) < 1e-12:
                    break
            return m, qm, bool(abs(gm) < 1e-6)
        cur_xi, cur_p, g_cur = nxt, q, g_nxt


def _solve_continued(eps0, eps1, xi, p, n, max_jump=0.3):
    """Solve at (eps1, xi) from the solution p at (eps0, xi), halving the step while the tip angle jumps."""
    th0 = end_state(p, n)["theta_tip"]
    q, ok = solve_pinned(eps1, xi, p, n)
    if ok and abs(end_state(q, n)["theta_tip"] - th0) < max_jump:
        return q, True
    if abs(eps1 - eps0) < 1e-3:
        return q, False
    mid = 0.5 * (eps0 + eps1)
    pm, ok = _solve_continued(eps0, mid, xi, p, n, max_jump)
    if not ok:
        return pm, False
    return _solve_continued(mid, eps1, xi, pm, n, max_jump)


def protocol(mu, eps_out, mu_kinetic_ratio=0.8, sign=+1.0, n=800, sub=0.005):
    """Quasi-static push (or push then pull) through the strains eps_out (reported there), marching in substeps of at
    most `sub`. At every substep the tip stays if |fx| <= mu fy (fy > 0), else it slides downhill on E(xi) until
    |fx| = mu_k fy (an overdamped tip with kinetic friction mu_k = 0.8 mu, as in the paper's simulations). Starts from
    the pinned state at eps_out[0], bulge to +x for sign = +1.

    Returns a list of dicts at eps_out: eps, xi (tip position), state ("P" never slipped, "S" slipped, "areal" the tip
    angle reached pi/2: outside the point-contact model), ratio |fx|/fy, theta_tip.
    """
    mu_k = mu_kinetic_ratio * mu
    out = []
    xi = 0.0
    p, ok = solve_pinned(eps_out[0], 0.0, linear_guess(eps_out[0], sign), n)
    slipped = False
    eps_now = eps_out[0]
    for target in eps_out:
        steps = max(1, int(math.ceil(abs(target - eps_now) / sub - 1e-9)))
        ok = True
        for e in np.linspace(eps_now, target, steps + 1)[1:]:
            p, ok = _solve_continued(eps_now, e, xi, p, n)
            eps_now = e
            if not ok or abs(end_state(p, n)["theta_tip"]) >= math.pi / 2:
                ok = False
                break
            if p[2] <= 0 or abs(p[1]) > mu * p[2]:
                direction = -np.sign(p[1])          # downhill: dE/dxi = fx
                xi, p, ok = slide_to(eps_now, p, xi, mu_k, direction, n)
                slipped = True
                if not ok:
                    break
        st = end_state(p, n)
        if not ok:
            out.append(dict(eps=float(target), xi=float(xi), state="areal", ratio=float(abs(p[1]) / p[2]),
                            theta_tip=st["theta_tip"]))
            break
        out.append(dict(eps=float(target), xi=float(xi), state="S" if slipped else "P", ratio=float(abs(p[1]) / p[2]),
                        theta_tip=st["theta_tip"], fx=float(p[1]), fy=float(p[2]), p=p))
    return out


# ---- cheaper pieces used by run.py ---------------------------------------------------------------------------------

def first_slip(mu, branch, mu_kinetic_ratio=0.8, n=800):
    """First slip under a slow push: the strain where the pinned ratio fx/fy reaches mu (linear interpolation on the
    pinned branch, then a solve there) and the tip position where the slide stops (|fx| = mu_k fy).

    Returns dict(eps_slip, xi_stop, p_stop, ok) or None if the pinned branch never reaches mu.
    """
    r = np.array([b["ratio"] for b in branch])
    e = np.array([b["eps"] for b in branch])
    i = np.nonzero(r > mu)[0]
    if i.size == 0 or i[0] == 0:
        return None
    j = i[0]
    eps_s = e[j - 1] + (mu - r[j - 1]) * (e[j] - e[j - 1]) / (r[j] - r[j - 1])
    p, ok = solve_pinned(eps_s, 0.0, branch[j - 1]["p"], n)
    trace = []
    xi, q, ok2 = slide_to(eps_s, p, 0.0, mu_kinetic_ratio * mu, -np.sign(p[1]), n, dxi=0.025, trace=trace)
    path = [t for t in trace if t[2] > 0 and t[3]]          # before the frictionless position, tip on the table
    best = max(path, key=lambda t: t[1]) if path else None
    return dict(eps_slip=float(eps_s), xi_stop=float(xi), p_stop=q, p_before=p, ok=bool(ok and ok2),
                max_ratio=float(best[1]) if best else math.nan, xi_max_ratio=float(best[0]) if best else math.nan)


def pull_back(mu, eps_from, eps_to, xi, p, mu_kinetic_ratio=0.8, n=800, sub=0.005):
    """Decrease the strain from eps_from to eps_to with the slip condition checked every `sub`; returns (xi, p, ok)."""
    mu_k = mu_kinetic_ratio * mu
    e_now = eps_from
    steps = max(1, int(math.ceil(abs(eps_to - eps_from) / sub - 1e-9)))
    for e in np.linspace(eps_from, eps_to, steps + 1)[1:]:
        p, ok = _solve_continued(e_now, e, xi, p, n)
        e_now = e
        if not ok:
            return xi, p, False
        if p[2] <= 0 or abs(p[1]) > mu * p[2]:
            xi, p, ok = slide_to(e, p, xi, mu_k, -np.sign(p[1]), n, dxi=0.005)
            if not ok:
                return xi, p, False
    return xi, p, True


def intervals(xs, mask):
    """Contiguous intervals [a, b] of xs where mask is True (ends linearly interpolated is not attempted)."""
    out, start = [], None
    for x, m in zip(xs, mask):
        if m and start is None:
            start = x
        if not m and start is not None:
            out.append((start, prev))
            start = None
        prev = x
    if start is not None:
        out.append((start, prev))
    return out


# ---- a discrete chain, for Hessian indices -------------------------------------------------------------------------

class Chain:
    """N rigid links of length 1/N; unknowns the link angles phi_1..phi_N (phi_0 = 0 at the clamp).

    Bending energy (1/(2h)) sum (phi_i - phi_(i-1))^2, h = 1/N, no moment at the tip. The tip is kept on the table,
    y = -(1 - eps), by a stiff penalty; with xi given, also x = xi (tip held by friction). Used to give the Hessian
    index of shapes found by shooting, independently of the shooting code.
    """

    def __init__(self, N, eps, xi=None, kpen=1e7):
        self.N, self.eps, self.xi, self.k = N, eps, xi, kpen
        self.h = 1.0 / N

    def _parts(self, phi):
        h = self.h
        d = np.diff(np.concatenate([[0.0], phi]))
        cy = h * np.sum(np.cos(phi)) - (1.0 - self.eps)
        cx = h * np.sum(np.sin(phi)) - self.xi if self.xi is not None else 0.0
        return d, cy, cx

    def energy(self, phi):
        d, cy, cx = self._parts(phi)
        return 0.5 / self.h * np.sum(d * d) + 0.5 * self.k * (cy * cy + cx * cx)

    def grad(self, phi):
        h = self.h
        d, cy, cx = self._parts(phi)
        g = d / h
        g[:-1] -= d[1:] / h
        g += -self.k * cy * h * np.sin(phi)
        if self.xi is not None:
            g += self.k * cx * h * np.cos(phi)
        return g

    def hess(self, phi):
        h, N = self.h, self.N
        d, cy, cx = self._parts(phi)
        H = np.zeros((N, N))
        i = np.arange(N)
        H[i, i] = 2.0 / h
        H[N - 1, N - 1] = 1.0 / h
        H[i[:-1], i[:-1] + 1] = H[i[:-1] + 1, i[:-1]] = -1.0 / h
        s, c = np.sin(phi), np.cos(phi)
        H += self.k * h * h * np.outer(s, s) - np.diag(self.k * cy * h * c)
        if self.xi is not None:
            H += self.k * h * h * np.outer(c, c) - np.diag(self.k * cx * h * s)
        return H

    def tip_force(self, phi):
        """Table force on the tip (fx, fy) from the penalties (fx = 0 without the x penalty)."""
        d, cy, cx = self._parts(phi)
        return -self.k * cx if self.xi is not None else 0.0, -self.k * cy

    def newton(self, phi, tol=1e-10, max_iter=60):
        """Stationary point (minimum or saddle) by Newton's method on the gradient."""
        phi = np.asarray(phi, float).copy()
        for _ in range(max_iter):
            g = self.grad(phi)
            if np.max(np.abs(g)) < tol:
                return phi, True
            phi = phi - np.linalg.solve(self.hess(phi), g)
        return phi, bool(np.max(np.abs(self.grad(phi))) < tol)

    def from_shooting(self, p, n=800):
        """Link angles sampled from a shooting solution at the link midpoints."""
        th = shape(p, n)[:, 0]
        s = np.linspace(0.0, 1.0, n + 1)
        mid = (np.arange(self.N) + 0.5) * self.h
        return np.interp(mid, s, th)


# ---- where the landscape over the tip position ends, and the frictionless family ---------------------------------

def lift_off(eps, p_free, xi0, n=800, step=None):
    """Tip position beyond the frictionless position where the normal force fy reaches zero (the tip lifts off):
    march outward from xi0, then bisection on fy. Returns (xi_lift, p) with p the solution just inside."""
    step = 0.002 * abs(xi0) if step is None else step
    d = np.sign(xi0)
    xa, pa = xi0, np.asarray(p_free, float)
    while True:
        xb = xa + d * step
        pb, ok = solve_pinned(eps, xb, pa, n)
        if not ok:
            raise RuntimeError(f"branch lost before lift-off at xi = {xb}")
        if pb[2] <= 0:
            break
        xa, pa = xb, pb
    for _ in range(22):
        xm = 0.5 * (xa + xb)
        pm, _ = solve_pinned(eps, xm, pa, n)
        if pm[2] > 0:
            xa, pa = xm, pm
        else:
            xb = xm
    return 0.5 * (xa + xb), pa


def band_edges(eps, mu, p_free, xi0, xi_lift, n=800):
    """Edges of the interval around the frictionless position xi0 where friction mu holds the tip (|fx| <= mu fy,
    fy > 0): the inner edge toward xi = 0 and the outer edge toward lift-off (the lift-off point if mu holds all the
    way). Bisection from the frictionless solution."""
    def ratio(q):
        return abs(q[1]) / q[2] if q[2] > 0 else math.inf

    def edge(direction, limit):
        xa, pa = xi0, np.asarray(p_free, float)
        stp = 0.002 * abs(xi0)
        while True:
            xb = xa + direction * stp
            if direction * (xb - limit) >= 0:
                return limit
            pb, ok = solve_pinned(eps, xb, pa, n)
            if not ok or ratio(pb) > mu:
                break
            xa, pa = xb, pb
        for _ in range(22):
            xm = 0.5 * (xa + xb)
            pm, _ = solve_pinned(eps, xm, pa, n)
            if ratio(pm) <= mu:
                xa, pa = xm, pm
            else:
                xb = xm
        return 0.5 * (xa + xb)
    d = np.sign(xi0)
    return edge(-d, 0.0), edge(d, xi_lift)


def frictionless_mode(eps, m, n=800):
    """Mode m (1, 2, 3, ...) of the strip with a free-sliding tip (fx = 0): shooting from the guess of the cantilever
    buckling mode theta ~ sin((2m - 1) pi s / 2). Returns (p, xi, ok)."""
    k = (2 * m - 1) * math.pi / 2
    return solve_free(eps, np.array([0.8 * k, 0.0, k * k * 1.05]), n)


def downhill_from_saddle(chain, phi_saddle, step=0.05):
    """The two downhill runs from a saddle of the chain: start on either side along the eigenvector of the lowest
    Hessian eigenvalue, minimise (trust region with the exact Hessian), polish with Newton.
    Returns a list of two (phi, converged)."""
    from scipy.optimize import minimize
    w, V = np.linalg.eigh(chain.hess(phi_saddle))
    out = []
    for sgn in (+1.0, -1.0):
        res = minimize(chain.energy, phi_saddle + sgn * step * V[:, 0], jac=chain.grad, hess=chain.hess,
                       method="trust-exact", options=dict(gtol=1e-8, maxiter=1000))
        phi, ok = chain.newton(res.x)
        out.append((phi, ok))
    return out
