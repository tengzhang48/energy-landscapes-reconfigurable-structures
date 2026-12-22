"""Sweeps, branches and stationary points of the ring (examples/meta_ribbon/ring.py).

- :func:`relax`: trust-region Newton minimisation from a state with a small random perturbation (one seed);
- :func:`sweep`: the paper's protocol, the angle raised (or lowered) in steps and the ring relaxed from the
  previous shape each time: the energy of the shape reached (the paper uses dynamic relaxation, p. 3020);
- :func:`branch`: pseudo-arclength continuation of a stationary point in one angle, with the stability index
  at every point and the folds located (reconfig.jax.continuation);
- :func:`shape_measures`: radius of gyration of the centre line (1 for the circle, about 0.43 for the
  eight-pointed star) and the largest height above the mean plane, to tell the shapes apart.

Every energy, gradient and Hessian-vector product is counted through a callback in the energy.
"""
from __future__ import annotations

import time

import numpy as np

import jax
import jax.numpy as jnp

from reconfig.jax.continuation import continuation
from reconfig.jax.hessian import count_below, sparse_hessian  # noqa: F401
from reconfig.jax.newton import newton_minimize, newton_stationary


class Counter:
    def __init__(self, every=0, label=""):
        self.n, self.every, self.label, self.lam, self.t0 = 0, every, label, None, time.time()

    def bump(self, x):
        x = np.asarray(x)
        self.n += 1 if x.ndim == 0 else int(x.shape[0])
        if self.every and self.n % self.every == 0:
            lam = "" if self.lam is None else f", angle {np.rad2deg(self.lam):.3f} deg"
            print(f"    [{self.label}] {self.n} evaluations{lam} ({time.time() - self.t0:.0f} s)", flush=True)

    def at(self, lam):
        self.lam = float(np.asarray(lam))


def counted(R, counter, control="phi"):
    """The ring energy as ``f(x, lam, other)`` for continuation in ``control`` ("phi" or "psi"), with a count."""
    if control == "phi":
        def f(x, lam, other):
            jax.debug.callback(counter.bump, x[0])
            jax.debug.callback(counter.at, lam)
            return R.energy(x, other, lam)
    else:
        def f(x, lam, other):
            jax.debug.callback(counter.bump, x[0])
            jax.debug.callback(counter.at, lam)
            return R.energy(x, lam, other)
    return f


def shape_measures(R, x):
    C = R.centre_line(x)
    c = C - C.mean(axis=0)
    rg = float(np.sqrt(np.mean(np.sum(c ** 2, axis=1))) / (R.l / (2 * np.pi)))
    _, _, Vt = np.linalg.svd(c, full_matrices=False)
    h = float(np.max(np.abs(c @ Vt[2])))
    return dict(rg=rg, height=h)


def relax(R, x0, psi, phi, *, seed=None, amp=1e-6, gtol=1e-6, radius=1e-3, max_steps=100, counter=None):
    """Minimise from ``x0`` (+ amp x a unit-variance random vector of the given seed) at fixed angles."""
    x0 = np.asarray(x0, float)
    if seed is not None and amp > 0:
        x0 = x0 + amp * np.random.default_rng(seed).standard_normal(x0.size)
    args = (jnp.float64(psi), jnp.float64(phi))
    r = newton_minimize(R.energy, jnp.asarray(x0), R.plan, args=args, gtol=gtol, radius=radius,
                        max_steps=max_steps)
    if counter is not None:
        counter.n += r.n_grad + r.n_hvp + r.n_energy
    return r


def relax_homotopy(R, x0, psi, phi, *, scales=(1e-4, 1e-3, 1e-2, 1e-1, 1.0), gtol=1e-5, max_steps=60,
                   radius=1e-2):
    """Minimise with the strip's membrane energy first scaled down and then restored in stages (a penalty
    homotopy of the solver; the final stage is the full energy). Straight Newton steps along soft bending
    directions stretch the membrane at third order, so with the full membrane stiffness (about 1e9 times the
    softest bending modes) the trust region rejects long steps and the solver crawls when the shape must rotate
    a lot (as from the flat octagon to the saddle). Returns the last Newton result."""
    x = np.asarray(x0, float)
    r = None
    for s in scales:
        args = (jnp.float64(psi), jnp.float64(phi), jnp.float64(s))
        r = newton_minimize(R.energy_scaled, jnp.asarray(x), R.plan, args=args, gtol=gtol * max(s, 1e-2),
                            radius=radius, max_steps=max_steps)
        x = np.asarray(r.x)
    return r


_PRE = {}


def relax_pre(R, x0, psi, phi, *, max_iter=4000, gtol_pre=1e-6, max_step=0.5, polish_gtol=1e-5,
              polish_steps=40):
    """Minimise from ``x0`` with L-BFGS in coordinates y = C (x - x0), C^T C = H(x0) + mu I (dense Cholesky; mu
    the smallest of 0, 1e-8 s, 4e-8 s, ... that makes it positive definite, s a bound on |H|), then polish with
    trust-region Newton steps. The preconditioner removes the stiffness of the membrane (about 1e9 times the
    softest bending modes); the line search keeps every step downhill, so the minimiser also leaves unstable
    regions, where the Newton trust region of :func:`relax` crawls. Returns (Newton result, L-BFGS result)."""
    import scipy.linalg as sl
    import reconfig.jax as rj
    x0 = np.asarray(x0, float)
    H = R.hessian(x0, psi, phi).toarray()
    s = float(np.abs(H).sum(axis=1).max())
    mu = 0.0
    while True:
        try:
            C = sl.cholesky(H + mu * np.eye(len(H)), lower=False)
            break
        except np.linalg.LinAlgError:
            mu = max(4.0 * mu, 1e-8 * s)
    key = id(R)
    if key not in _PRE:
        def ey(y, Cj, xj, ps, ph):
            return R.energy(xj + jax.scipy.linalg.solve_triangular(Cj, y, lower=False), ps, ph)
        _PRE[key] = ey
    ey = _PRE[key]
    Cj, xj = jnp.asarray(C), jnp.asarray(x0)
    rl = rj.minimize(ey, jnp.zeros(x0.size), args=(Cj, xj, jnp.float64(psi), jnp.float64(phi)), gtol=gtol_pre,
                     max_step=max_step, max_iter=max_iter)
    x1 = x0 + sl.solve_triangular(C, np.asarray(rl.x), lower=False)
    rn = newton_minimize(R.energy, jnp.asarray(x1), R.plan, args=(jnp.float64(psi), jnp.float64(phi)),
                         gtol=polish_gtol, radius=1e-3, max_steps=polish_steps)
    rn.mu, rn.lbfgs_iterations, rn.lbfgs_message = mu, rl.iterations, rl.message
    return rn, rl


def relax_escape(R, x0, psi, phi, *, seed=0, amp=1e-6, gtol=1e-5, max_steps=60, kick=2e-3, tries=4):
    """:func:`relax`, and if it ends on an unstable shape (index > 0) or far from equilibrium (|g| > 1e-2), escape: displace the shape by
    ``kick`` l (largest nodal displacement) along a random combination (seeded) of the Hessian's unstable
    eigenvectors (or of its two softest, if none is negative) and relax again, up to ``tries`` times.

    Why: from a nearly symmetric unstable shape (the flat octagon just past psi = 2 pi / N, a symmetric ring at
    the angle where it buckles) the gradient has almost no component along the unstable directions, and a
    trust-region Newton step only multiplies that component by a factor between 4/3 and a few per step; dynamic
    relaxation, as in the paper, amplifies it exponentially instead. Returns (result, index, escapes used).
    """
    from reconfig.jax.hessian import sparse_lowest_eigenvalues
    r = relax(R, x0, psi, phi, seed=seed, amp=amp, gtol=gtol, max_steps=max_steps)
    H = R.hessian(r.x, psi, phi)
    idx = int(count_below(H, 0.0))
    rng = np.random.default_rng(10_000 + seed)
    used = 0
    # escape only from an unstable shape or from far off equilibrium: a stable shape that is not fully converged
    # (|g| small) sits on the almost free rolling mode of a saddle, which escapes cannot speed up
    while (idx > 0 or (not r.converged and r.grad_max > 1e-2)) and used < tries:
        w, V, _ = sparse_lowest_eigenvalues(H, k=4)
        U_ = V[:, w < 0] if np.any(w < 0) else V[:, :2]
        d = U_ @ rng.standard_normal(U_.shape[1])
        d = d / np.max(np.abs(d))
        r2 = relax(R, np.asarray(r.x) + kick * R.l * d, psi, phi, seed=None, gtol=gtol, max_steps=max_steps)
        used += 1
        H2 = R.hessian(r2.x, psi, phi)
        idx2 = int(count_below(H2, 0.0))
        if r2.converged or r2.energy < r.energy:
            r, H, idx = r2, H2, idx2
    return r, idx, used


def describe(R, x, psi, phi, with_index=True):
    out = dict(E=R.shell_E(x, psi, phi), E_crease=R.crease_energy(x, psi, phi), E_ghost=R.ghost_energy(x, psi, phi))
    if R.kind != "kinks":
        from ring import shell_fold_angle
        target = phi if R.kind == "creases" else float(shell_fold_angle(psi, phi))
        out["crease_dev_deg"] = float(np.rad2deg(np.max(np.abs(R.crease_angles(x) - target))))
    out.update(shape_measures(R, x))
    if with_index:
        out["index"] = int(count_below(R.hessian(x, psi, phi), 0.0))
    return out


def sweep(R, x0, psis, phis, *, seed=0, amp=1e-6, log=None, gtol=1e-6, max_steps=100):
    """Relax at each (psi, phi) in turn, starting from the previous shape; returns records and states."""
    recs, states = [], []
    x = np.asarray(x0, float)
    t0 = time.time()
    for k, (psi, phi) in enumerate(zip(psis, phis)):
        r, idx, used = relax_escape(R, x, psi, phi, seed=seed + k, amp=amp, gtol=gtol, max_steps=max_steps)
        x = np.asarray(r.x)
        d = describe(R, x, psi, phi)
        d.update(psi=float(psi), phi=float(phi), converged=bool(r.converged), steps=int(r.steps),
                 grad_max=float(r.grad_max), escapes=int(used))
        recs.append(d)
        states.append(x.copy())
        if log:
            log(f"  psi {np.rad2deg(psi):6.1f} phi {np.rad2deg(phi):6.1f}: E {d['E']:9.4f} index {d['index']} "
                f"rg {d['rg']:.3f} steps {r.steps} |g| {r.grad_max:.1e} escapes {used} ({time.time() - t0:.0f} s)")
    return recs, states


def branch(R, x0, lam0, other, *, control="phi", direction=1.0, lam_min=-np.inf, lam_max=np.inf, ds=0.02,
           ds_max=0.05, max_points=400, gtol=1e-7, stop_after_folds=None, weight=1.0):
    """Continuation of the stationary point near ``x0`` in ``control`` from ``lam0`` (radians)."""
    cnt = Counter(every=2000, label=f"continuation in {control}")
    f = counted(R, cnt, control)
    t0 = time.time()
    b = continuation(f, jnp.asarray(x0), float(lam0), R.plan, args=(jnp.float64(other),), ds=ds, ds_max=ds_max,
                     direction=direction, lam_min=lam_min, lam_max=lam_max, max_points=max_points, gtol=gtol,
                     stop_after_folds=stop_after_folds, weight=weight)
    b.evaluations = cnt.n
    b.wall = time.time() - t0
    return b


def switch_at_pitchfork(R, b, k, other, *, control="phi", ds_switch=0.05, bisect=12, log=None, combos=False,
                        gtol=1e-6):
    """Branch switching at the point where the branch ``b`` loses stability without a fold (between its points
    k-1 and k). (1) Bisection on the index along the branch: Newton steps at fixed angle from the interpolated
    state; (2) at the first unstable point, for each of the two lowest modes v and both signs, the corrector of
    the continuation solves F = 0 together with v . (x - x_p) = 0 from x_p = x_c + ds_switch v (the angle is free):
    the solution lies on the branch that leaves the bifurcation along v, since the old branch has no component
    along v. With ``combos``, also along (v0 + v1)/sqrt 2 and (v0 - v1)/sqrt 2 (modes 2 and 3): at a pair of equal
    eigenvalues (a ring with the symmetry of the N-gon) the two eigenvectors are any basis of the pair, and the
    branches leave along particular combinations. Returns the candidates [(x, lam, index, E, mode, sign)], the
    bracket and the lowest eigenvalues."""
    from reconfig.jax.continuation import _Problem
    from reconfig.jax.hessian import sparse_lowest_eigenvalues
    cnt = Counter()
    P = _Problem(counted(R, cnt, control), R.plan, (jnp.float64(other),), 1.0)
    lo, hi = float(b.lam[k - 1]), float(b.lam[k])
    xlo, xhi = np.asarray(b.x[k - 1]), np.asarray(b.x[k])
    for _ in range(bisect):
        mid = 0.5 * (lo + hi)
        w = (mid - lo) / (hi - lo)
        sol = P.correct((1 - w) * xlo + w * xhi, mid, np.zeros_like(xlo), 1.0, gtol, 20)
        if sol is None:
            break
        xm, lm, _ = sol
        if count_below(P.hess(xm, lm), 0.0) == 0:
            lo, xlo = lm, xm
        else:
            hi, xhi = lm, xm
    w_, V, idx = sparse_lowest_eigenvalues(P.hess(xhi, hi), k=3)
    cands = []
    v0, v1 = (V[:, j] / np.linalg.norm(V[:, j]) for j in range(2))
    dirs = [(0, v0), (1, v1)]
    if combos:
        dirs += [(2, (v0 + v1) / np.sqrt(2.0)), (3, (v0 - v1) / np.sqrt(2.0))]
    for j, v in dirs:
        for sgn in (1.0, -1.0):
            for ds in (ds_switch, 0.4 * ds_switch):
                sol = P.correct(xhi + sgn * ds * v, hi, sgn * v, 0.0, gtol, 25)
                if sol is not None:
                    break
            if sol is None:
                continue
            xn, ln, _ = sol
            ixn = int(count_below(P.hess(xn, ln), 0.0))
            psi, phi = (other, ln) if control == "phi" else (ln, other)
            cands.append((np.asarray(xn), float(ln), ixn, R.shell_E(xn, psi, phi), j, sgn))
    if log:
        log(f"  pitchfork bracketed in [{np.rad2deg(lo):.4f}, {np.rad2deg(hi):.4f}] deg, lowest "
            f"{np.round(w_, 5).tolist()}; new points: " + "; ".join(
                f"mode {c[4]} {'+' if c[5] > 0 else '-'}: {np.rad2deg(c[1]):.4f} deg, index {c[2]}, E {c[3]:.5f}"
                for c in cands))
    return cands, (lo, hi), w_.tolist()


def branch_switching(R, x0, lam0, other, *, control="phi", direction=1.0, lam_min=-np.inf, lam_max=np.inf,
                     max_switches=3, log=None, **kw):
    """Follow the stable shapes: continuation, and where the branch loses stability without a fold (a pitchfork:
    the index rises while the angle keeps going), switch to a stable branch that leaves the bifurcation
    (:func:`switch_at_pitchfork`) and continue it in the same direction. Returns the continuation results and the
    switches."""
    segs, switches = [], []
    x, lam = np.asarray(x0, float), float(lam0)
    for s in range(max_switches + 1):
        try:
            b = branch(R, x, lam, other, control=control, direction=direction, lam_min=lam_min, lam_max=lam_max,
                       **kw)
        except RuntimeError as err:                       # the start did not converge (recorded, not hidden)
            switches.append(dict(lam=lam, error=str(err)))
            if log:
                log(f"  continuation from {np.rad2deg(lam):.3f} deg failed: {err}")
            break
        segs.append(b)
        idx = b.index
        ks = [k for k in range(1, len(idx)) if idx[k - 1] == 0 and idx[k] > 0]
        if s > 0 and idx[0] > 0:                          # started on an index-1 candidate: wait until it is stable
            ks = [k for k in ks if any(i == 0 for i in idx[:k])]
        fold_lams = [f["lam"] for f in b.folds]
        if not ks or s == max_switches:
            break
        k = ks[0]
        if any(min(b.lam[k - 1], b.lam[k]) - 1e-9 <= fl <= max(b.lam[k - 1], b.lam[k]) + 1e-9 for fl in fold_lams):
            break                                         # a fold: the stable shape ends here (a jump), no switch
        cands, bracket, lowest = switch_at_pitchfork(R, b, k, other, control=control, log=log, combos=True)
        # at a bifurcation with two nearly equal modes (the orientations of a saddle) the two eigenvectors can be
        # two copies of the unstable orientation (index 1, rolling); their sum and difference give the other one.
        # Take a stable candidate if there is one, else the one with the lower energy, and let the index along the
        # branch tell.
        stable = [c for c in cands if c[2] == 0]
        rec = dict(bracket=list(bracket), lowest=lowest,
                   candidates=[dict(lam=c[1], index=c[2], E=c[3], mode=c[4], sign=c[5]) for c in cands])
        switches.append(rec)
        if not cands:
            break
        c = min(stable or cands, key=lambda c: c[3])
        x, lam = c[0], c[1]
    return segs, switches


def stationary(R, x0, psi, phi, gtol=1e-8, max_steps=40):
    """Plain Newton steps to the nearest stationary point (of any index)."""
    return newton_stationary(R.energy, jnp.asarray(x0), R.plan, args=(jnp.float64(psi), jnp.float64(phi)),
                             gtol=gtol, max_steps=max_steps)
