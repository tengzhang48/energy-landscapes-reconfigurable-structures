"""Transition states of the ribbon with the methods of ``reconfig.jax``, with evaluation counts.

- ``string_climb``: the simplified string method between two stable states
  (``reconfig.jax.string_method``), then a climb from its highest image along the softest mode
  (``reconfig.jax.climb``, warm-started at the string tangent), then Newton on the exact sparse
  Hessian, then the exact index.
- ``climb_from_minimum``: the single-ended search: from a stable state, a small random kick
  and the climb along the softest mode (the dimer idea with exact Hessian-vector products),
  then Newton and the index.

Energy evaluations are counted by a host callback inside the energy (one count per energy and
gradient evaluation, also inside compiled and vectorised loops); Hessian-vector products used
by the climb's eigenmode searches are counted the same way, since each evaluates the gradient's
linearisation once. Newton's Hessians are counted separately (each is n_colours x dof
Hessian-vector products).
"""
from __future__ import annotations

import time

import numpy as np

import jax
import jax.numpy as jnp

import reconfig.jax as rj

import solvers
from solvers import lu_inertia


class Counter:
    def __init__(self):
        self.n = 0

    def bump(self, a):
        self.n += int(np.size(a))


def counted_energy(r, h, c, counter):
    """energy(u) at fixed field and pattern, counting its evaluations."""
    def energy(u):
        jax.debug.callback(counter.bump, u[0])
        return r.energy(u, h, c)
    return energy


def refine(N, u, args, gtol=1e-6):
    """Newton to the nearest stationary point, then its exact index; a failure of the sparse factorisation (a
    singular Hessian on the way) is returned as a failed result with its message."""
    try:
        res = N.newton_stationary(u, args, gtol=gtol, max_steps=40, max_step=0.2)
    except RuntimeError as e:
        res = solvers.NewtonResult(np.asarray(u, float), float("nan"), float("nan"), 0, False, 0, 0, 0, 0,
                                   f"Newton stopped: {e}")
    idx, w, V = N.index(res.x, args, k=2) if res.converged else (None, [np.nan, np.nan], None)
    return res, idx, w, V


def _failure(res, idx):
    if res.converged and idx == 1:
        return None
    if not res.converged:
        return res.message if res.message.startswith("Newton stopped") else "Newton did not converge"
    return f"index {idx}"


def string_climb(r, N, u_a, u_b, b, phi, pattern, **kw):
    """String method from the straight chain between ``u_a`` and ``u_b``, then climb and Newton."""
    n_images = kw.pop("n_images", 12)
    t = np.linspace(0.0, 1.0, n_images)[:, None]
    init = (1 - t) * np.asarray(u_a) + t * np.asarray(u_b)
    return string_climb_init(r, N, init, b, phi, pattern, **kw)


def string_climb_init(r, N, init, b, phi, pattern, n_steps=40, relax_iter=50,
                      cap=lambda k: 0.1 if k < 10 else 0.03 if k < 25 else 0.01, climb_gtol=1e-3, log=None):
    """String method from the chain ``init`` (end states included), then climb and Newton."""
    counter = Counter()
    h, c = r.field(b, phi), r.coeff[pattern]
    E = counted_energy(r, h, c, counter)
    t0 = time.time()
    init = np.asarray(init)
    n_images = len(init)
    try:
        s = rj.string_method(E, init[0], init[-1], n_images=n_images, n_steps=n_steps,
                             relax_iter=relax_iter, max_step=cap, initial=init)
    except Exception as e:                                   # noqa: BLE001
        return dict(method="string+climb", success=False, failure=f"string error: {e}", evals=counter.n,
                    seconds=time.time() - t0)
    n_string = counter.n
    k = s.highest
    out = dict(method="string+climb", n_images=n_images, n_steps=n_steps, relax_iter=relax_iter,
               string_evals=n_string, highest_image=int(k), string_energies=s.energies.tolist(),
               max_energy_history=s.max_energy_history)
    if k in (0, len(s.images) - 1):
        out.update(success=False, failure="highest image is an end state", evals=counter.n,
                   seconds=time.time() - t0)
        return out
    try:
        cr, lam, v = rj.climb(E, jnp.asarray(s.images[k]), s.tangent(k), gtol=climb_gtol, max_step=0.02,
                              update_every=100, max_iter=10000, eig_iter=300)
        out["climb"] = dict(message=cr.message, iterations=cr.iterations, grad_max=cr.grad_max, lam=float(lam))
        x_start = cr.x
        if not np.isfinite(float(E(jnp.asarray(x_start)))):
            # the climb stops at the first step with infinite energy and returns that point
            out["climb"]["note"] = "ended where the energy is infinite; Newton starts from the highest image"
            x_start = s.images[k]
    except Exception as e:                                   # noqa: BLE001
        out["climb"] = dict(error=str(e))
        x_start = s.images[k]
    n_climb = counter.n - n_string
    res, idx, w, V = refine(N, x_start, (h, c))
    out.update(climb_evals=n_climb, evals=counter.n, newton_steps=res.steps, newton_hessians=res.n_hess,
               newton_grads=res.n_grad, converged=res.converged, index=None if idx is None else int(idx),
               energy=res.energy, eigs=[float(x) for x in w], seconds=time.time() - t0,
               success=bool(res.converged and idx == 1), x=res.x, failure=_failure(res, idx))
    return out


def climb_from_minimum(r, N, u_min, b, phi, pattern, seed=0, kick=0.05, climb_gtol=1e-3, max_iter=10000):
    counter = Counter()
    h, c = r.field(b, phi), r.coeff[pattern]
    E = counted_energy(r, h, c, counter)
    rng = np.random.default_rng(seed)
    t0 = time.time()
    d = rng.standard_normal(np.size(u_min))
    d *= kick / np.abs(d).max()
    try:
        cr, lam, v = rj.climb(E, jnp.asarray(np.asarray(u_min) + d), None, gtol=climb_gtol, max_step=0.02,
                              update_every=100, max_iter=max_iter, eig_iter=300)
        info = dict(message=cr.message, iterations=cr.iterations, grad_max=cr.grad_max, lam=float(lam))
        x = cr.x
    except Exception as e:                                   # noqa: BLE001
        return dict(method="climb from minimum", seed=seed, success=False, failure=f"climb error: {e}",
                    evals=counter.n, seconds=time.time() - t0)
    if not np.isfinite(float(E(jnp.asarray(x)))):
        return dict(method="climb from minimum", seed=seed, climb=info, success=False,
                    failure="the climb ended where the energy is infinite", evals=counter.n, seconds=time.time() - t0)
    n_climb = counter.n
    res, idx, w, V = refine(N, x, (h, c))
    return dict(method="climb from minimum", seed=seed, climb=info, climb_evals=n_climb, evals=counter.n,
                newton_steps=res.steps, newton_hessians=res.n_hess, converged=res.converged,
                index=None if idx is None else int(idx), energy=res.energy, eigs=[float(x) for x in w],
                seconds=time.time() - t0, success=bool(res.converged and idx == 1), x=res.x,
                failure=_failure(res, idx))


def _field_and_derivative(r, kind, fixed, pv):
    """Field at parameter pv (angle in degrees at strength ``fixed``, or strength at angle ``fixed``) and
    its derivative with respect to pv."""
    b, ph = (fixed, pv) if kind == "phi" else (pv, fixed)
    t = np.deg2rad(ph)
    if kind == "phi":
        dh = np.deg2rad(1.0) * np.array([-b * np.sin(t), 0.0, b * np.cos(t)])
    else:
        dh = np.array([np.cos(t), 0.0, np.sin(t)])
    return jnp.asarray(r.field(b, ph)), jnp.asarray(dh)


def saddle_near_minimum(N, u_min, args, gtol=1e-6, delta=1e-3):
    """The index-1 saddle next to a minimum close to a fold, where the two are about to merge. Along the softest
    mode v (eigenvalue lam) the energy is E0 + lam s^2 / 2 - kappa s^3 / 6 near a fold (its normal form), so the
    saddle is near s* = 2 lam / kappa, with kappa the rate at which the curvature along v falls (central
    difference of v.H.v at s = +-delta). Newton to a stationary point from u_min + f s* v for a few factors f;
    the first result with exactly one negative eigenvalue and an energy above the minimum is returned, with the
    normal-form estimate of the barrier, 2 lam^3 / (3 kappa^2). Returns (result or None, record)."""
    E0 = float(N.E(u_min, *args))
    _, w, V = N.index(u_min, args, k=1)
    lam, v = float(w[0]), V[:, 0] / np.linalg.norm(V[:, 0])
    curv = [float(v @ (N.hessian(u_min + sg * delta * v, args) @ v)) for sg in (1.0, -1.0)]
    kappa = (curv[1] - curv[0]) / (2.0 * delta)
    s_star = 2.0 * lam / kappa
    rec = dict(lowest=lam, kappa=kappa, s_star=s_star, barrier_estimate=2.0 * lam ** 3 / (3.0 * kappa ** 2),
               hessians=2, tries=[])
    if abs(s_star) * float(np.abs(v).max()) < 5.0:          # the normal form is usable (saddle within reach)
        for f in (1.0, 0.7, 1.4, 0.5, 2.0):
            res, idx, w2, _ = refine(N, np.asarray(u_min) + f * s_star * v, args, gtol=gtol)
            far = bool(np.abs(res.x - u_min).max() > 1e-6)
            rec["tries"].append(dict(factor=f, converged=bool(res.converged), index=idx, energy=res.energy,
                                     newton_steps=res.steps, hessians=res.n_hess, grads=res.n_grad))
            if res.converged and idx == 1 and far and res.energy > E0:
                return res, rec
    # otherwise (near-symmetric switches, where the cubic term is small: an imperfect pitchfork, with a saddle on
    # each side), climb out of the minimum along its softest mode with Newton steps on the exact Hessian
    # (``climb_newton``), both ways, and keep the lower saddle: the one that merges with the minimum at the fold
    found = []
    for sg in (1.0, -1.0):
        res, info = climb_newton(N, np.asarray(u_min) + sg * 0.05 * v / np.abs(v).max(), args, gtol=gtol)
        rec["tries"].append(dict(climb_newton=sg, energy=None if res is None else res.energy, **info))
        if res is not None and res.energy > E0:
            found.append(res)
    if found:
        return min(found, key=lambda x: x.energy), rec
    return None, rec


def climb_newton(N, u0, args, gtol=1e-6, max_steps=80, max_step=0.2):
    """From a point just off a minimum along its softest mode, Newton steps with the exact Hessian whose lowest
    eigenvalue is reflected (lam1 -> -lam1: uphill along that mode, downhill in all others) while the Hessian is
    positive definite; plain Newton to the stationary point once it has exactly one negative eigenvalue. Steps
    capped in length and shortened where the energy would be infinite. Returns (result or None, record)."""
    u = np.asarray(u0, float)
    nG = nH = 0
    for k in range(max_steps):
        g = np.asarray(N.G(jnp.asarray(u), *args))
        nG += 1
        H = N.hessian(u, args)
        nH += 1
        lu, neg = lu_inertia(H)
        gmax = float(np.abs(g).max())
        if neg == 1 and gmax <= gtol:
            E = float(N.E(jnp.asarray(u), *args))
            return solvers.NewtonResult(u, E, gmax, k, True, 1, nG, nH, nH * N.n_hvp_per_hessian), \
                dict(steps=k, grads=nG, hessians=nH, converged=True)
        if neg == 0:
            _, w, V = N.index(u, args, k=1)
            lam, v = float(w[0]), V[:, 0]
            p = -lu.solve(g) + 2.0 * float(v @ g) / lam * v
        elif neg == 1:
            p = -lu.solve(g)
        else:
            return None, dict(steps=k, grads=nG, hessians=nH, converged=False, failure=f"index {neg}")
        pn = float(np.abs(p).max())
        if pn > max_step:
            p *= max_step / pn
        for _ in range(20):
            if np.isfinite(float(N.E(jnp.asarray(u + p), *args))):
                break
            p *= 0.5
        u = u + p
    return None, dict(steps=max_steps, grads=nG, hessians=nH, converged=False, failure="max_steps")


def follow_saddle(r, N, u0, c, kind, fixed, params, gtol=1e-6, max_move=1.0, log=None):
    """Follow the index-1 saddle ``u0`` (at params[0]) through ``params`` (field angles in degrees at strength
    ``fixed``, or strengths at angle ``fixed``): predictor du/dp = -H^-1 dg/dp (exact: the gradient is linear in
    the field), Newton to the stationary point, exactly one negative eigenvalue required; the step is halved when
    either fails (at most 5 times), and the following stops there (the saddle merges with a minimum or turns
    back). Returns (rows, last saddle, last parameter, reason, gradient evaluations, Hessians)."""
    u, p = np.asarray(u0, float), float(params[0])
    rows, nG, nH = [], 0, 0
    for tgt in params[1:]:
        while abs(tgt - p) > 1e-12:
            dp = tgt - p
            h, dh = _field_and_derivative(r, kind, fixed, p)
            H = N.hessian(u, (h, c))
            nH += 1
            lu, _ = lu_inertia(H)
            dg = np.asarray(N.G(u, h + dh, c)) - np.asarray(N.G(u, h, c))
            nG += 2
            t = -lu.solve(dg)
            tm = float(np.abs(t).max())
            if tm * abs(dp) > max_move:
                dp = np.sign(dp) * max_move / tm
            ok = False
            for _ in range(6):
                h1, _ = _field_and_derivative(r, kind, fixed, p + dp)
                guess = u + t * dp
                res, idx, w, _ = refine(N, guess, (h1, c), gtol=gtol)
                nG += res.n_grad
                nH += res.n_hess
                if res.converged and idx == 1 and np.abs(res.x - guess).max() <= 0.1 + 0.2 * tm * abs(dp):
                    u, p, ok = res.x, p + dp, True
                    break
                dp *= 0.5
            if not ok:
                return rows, u, p, "the saddle could not be continued (merges with a minimum or turns back)", nG, nH
        h, _ = _field_and_derivative(r, kind, fixed, p)
        _, w, _ = N.index(u, (h, c), k=1)
        rows.append(dict(param=float(p), energy=float(N.E(u, h, c)), lowest=float(w[0])))
        if log:
            log(f"      saddle at {p:.5g}: E {rows[-1]['energy']:.4f}, unstable eigenvalue {w[0]:.3g}")
    return rows, u, p, "done", nG, nH


def climb_checked(r, N, u_min, b, phi, pattern, seed=0, kick=0.05, climb_gtol=1e-3, max_iter=10000, chunk=100,
                  max_step=0.02):
    """The single-ended climb with two changes against ``climb_from_minimum``: the softest mode at every refresh
    comes from the exact sparse Hessian (``reconfig.jax.climb`` with ``hessian=``: inverse iteration on the
    factorised Hessian) instead of at most 300 Rayleigh-quotient iterations, and a stretch of steps that reaches
    infinite energy is rejected: the climb goes back to the last point of finite energy and continues with half the
    step cap (the climb itself stops at the first such step). Then Newton and the index, as for the others."""
    from reconfig.jax.lbfgs import CONVERGED, DIVERGED
    counter = Counter()
    h, c = r.field(b, phi), r.coeff[pattern]
    E = counted_energy(r, h, c, counter)
    H = rj.SparseHessian(E, r.plan())
    rng = np.random.default_rng(seed)
    t0 = time.time()
    d = rng.standard_normal(np.size(u_min))
    x = np.asarray(u_min) + d * (kick / np.abs(d).max())
    tau, total, step, rejected, status = None, 0, max_step, 0, None
    while total < max_iter:
        cr, lam, v = rj.climb(E, jnp.asarray(x), tau, hessian=H, gtol=climb_gtol, max_step=step,
                              update_every=chunk, max_iter=chunk)
        total += cr.iterations
        if cr.status == DIVERGED or not np.isfinite(float(E(jnp.asarray(cr.x)))):
            rejected += 1
            step *= 0.5
            if step < max_step / 1024:
                status = "steps rejected down to 1/1024 of the cap"
                break
            continue
        x, tau = np.asarray(cr.x), v
        if cr.status == CONVERGED:
            status = "converged"
            break
    else:
        status = "max_iter"
    n_climb = counter.n
    res, idx, w, V = refine(N, x, (h, c))
    return dict(method="climb with exact modes and step rejection", seed=seed,
                climb=dict(status=status, iterations=total, rejected=rejected, final_step_cap=step, lam=float(lam)),
                climb_evals=n_climb, evals=counter.n, newton_steps=res.steps, newton_hessians=res.n_hess,
                newton_grads=res.n_grad, converged=res.converged, index=None if idx is None else int(idx),
                energy=res.energy, eigs=[float(x) for x in w], seconds=time.time() - t0,
                success=bool(res.converged and idx == 1), x=res.x, failure=_failure(res, idx))
