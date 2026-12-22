"""Survey methods side by side on the ribbon: string method with climb, single-ended climb
along the softest mode, and continuation of a transition state in the control.

Every energy evaluation is counted through a callback inside the energy, so that a
gradient and a Hessian-vector product each count one, for every method alike.

The repository's L-BFGS-based methods (reconfig.jax.string_method, reconfig.jax.climb)
are run in preconditioned coordinates y = C (u - u_ref), with C^T C = H(u_ref) + mu I the
Hessian at a minimum plus a shift: the rod's stiffest modes are about 1e11 times stiffer
than its softest, and L-BFGS in the raw unknowns does not converge in useful time (20000
iterations did not minimise the ribbon). The change of coordinates changes the metric of
the path, not the stationary points, so the transition state and the barrier are the same.
Newton refinement and the index check are done in the raw unknowns.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.linalg as sl

import reconfig.jax as rj
import jax
import jax.numpy as jnp

from reconfig.jax.continuation import continuation
from reconfig.jax.hessian import sparse_hessian
from reconfig.jax.newton import newton_stationary


class Counter:
    def __init__(self):
        self.n = 0

    def bump(self, x):
        x = np.asarray(x)
        self.n += 1 if x.ndim == 0 else int(x.shape[0])


def counted_energy(R, counter):
    """R.energy with a counting callback: energy(u, alpha, dL, dW)."""
    def energy(u, alpha, dL, dW):
        jax.debug.callback(counter.bump, u[0])
        return R.energy(u, alpha, dL, dW)
    return energy


def preconditioned(R, u_ref, loads, counter, mu=1.0):
    """E_y(y) = E(u_ref + C^-1 y) with C^T C = H(u_ref) + mu I (dense Cholesky)."""
    H = sparse_hessian(R.energy, jnp.asarray(u_ref), R.plan, loads).toarray()
    C = sl.cholesky(H + mu * np.eye(len(u_ref)), lower=False)
    Cj, uref = jnp.asarray(C), jnp.asarray(u_ref)
    a, dL, dW = loads

    def Ey(y):
        jax.debug.callback(counter.bump, y[0])
        return R.energy(uref + jax.scipy.linalg.solve_triangular(Cj, y, lower=False), a, dL, dW)

    to_y = lambda u: C @ (np.asarray(u) - np.asarray(u_ref))
    to_u = lambda y: np.asarray(u_ref) + sl.solve_triangular(C, np.asarray(y), lower=False)
    return Ey, to_y, to_u


def classify_saddle(R, u, loads, references, tol=1e-6):
    """Index of u and the name of the reference transition state it equals (by energy)."""
    a, dL, dW = loads
    idx = R.index(u, a, dL, dW)
    E = float(R.E(jnp.asarray(u), a, dL, dW))
    name = next((k for k, Er in references.items() if abs(E - Er) < tol * max(1.0, abs(Er))), "other")
    return idx, E, name


def string_with_climb(R, ua, ub, loads, references, n_images=12, n_steps=40, relax_iter=20, seed=None,
                      perturb=0.0, climb_steps=2000):
    """Repository string method (simplified string, L-BFGS relaxation) in preconditioned
    coordinates, then climb from the highest image along the softest mode, then Newton
    refinement in the raw unknowns."""
    cnt = Counter()
    t0 = time.time()
    Ey, to_y, to_u = preconditioned(R, ua, loads, cnt)
    cnt.n += 21                                   # the Hessian for the preconditioner
    ya, yb = to_y(ua), to_y(ub)
    spacing = float(np.linalg.norm(yb - ya)) / (n_images - 1)
    init = None
    if seed is not None and perturb > 0:
        rng = np.random.default_rng(seed)
        tt = np.linspace(0, 1, n_images)[:, None]
        init = (1 - tt) * ya + tt * yb
        bump = rng.standard_normal(len(ya)) * perturb * spacing
        init = init + np.sin(np.pi * tt) * bump[None, :]
    s = rj.string_method(Ey, jnp.asarray(ya), jnp.asarray(yb), n_images=n_images, n_steps=n_steps,
                         relax_iter=relax_iter, max_step=lambda k: 0.1 * spacing, initial=init)
    n_string = cnt.n
    i = s.highest
    r, lam, v = rj.climb(Ey, jnp.asarray(s.images[i]), s.tangent(i), gtol=1e-3, max_step=0.05 * spacing,
                         update_every=50, max_iter=climb_steps)
    n_climb = cnt.n - n_string
    E = counted_energy(R, cnt)
    nr = newton_stationary(E, jnp.asarray(to_u(r.x)), R.plan, args=loads, gtol=1e-5, max_steps=30)
    idx, En, name = classify_saddle(R, nr.x, loads, references)
    return dict(method="string + climb", seed=seed, ok=nr.converged and idx == 1, index=idx, energy=En, found=name,
                evaluations=cnt.n, eval_string=n_string, eval_climb=n_climb, eval_newton=cnt.n - n_string - n_climb,
                climb_status=r.message, newton_steps=nr.steps, wall=time.time() - t0,
                string_max_energy=float(np.max(s.energies)), max_energy_history=s.max_energy_history)


def single_ended_climb(R, u_min, loads, references, direction="lowest", seed=0, kick=0.1, climb_steps=4000,
                       max_step=0.02, climb_gtol=1e-3):
    """Repository climb (minimum-mode following) from a minimum, displaced along the softest
    mode (+ or -) or a random direction, in preconditioned coordinates; then Newton."""
    cnt = Counter()
    t0 = time.time()
    Ey, to_y, to_u = preconditioned(R, u_min, loads, cnt)
    cnt.n += 21
    y0 = np.zeros(len(u_min))
    w, V, _ = rj.lowest_eigenvalues(Ey, jnp.asarray(y0), k=1, require_converged=False)
    v = V[:, 0]
    if direction == "lowest+":
        d = v
    elif direction == "lowest-":
        d = -v
    else:
        rng = np.random.default_rng(seed)
        d = rng.standard_normal(len(y0))
        d /= np.linalg.norm(d)
    r, lam, vv = rj.climb(Ey, jnp.asarray(y0 + kick * d), d, gtol=climb_gtol, max_step=max_step, update_every=50,
                          max_iter=climb_steps)
    n_climb = cnt.n
    E = counted_energy(R, cnt)
    nr = newton_stationary(E, jnp.asarray(to_u(r.x)), R.plan, args=loads, gtol=1e-5, max_steps=30)
    idx, En, name = classify_saddle(R, nr.x, loads, references)
    return dict(method="single-ended climb", kick=kick, max_step=max_step, climb_gtol=climb_gtol,
                start_direction=direction, seed=seed, ok=nr.converged and idx == 1,
                index=idx, energy=En, found=name, evaluations=cnt.n, eval_climb=n_climb, climb_status=r.message,
                wall=time.time() - t0)


def ts_from_minimum(R, u_min, alpha, dL, dW, references, ds=0.02, ds_max=0.05):
    """The first transition state from a minimum alone: continue the minimum in alpha (increasing) through its
    fold and back along the index-1 branch that leaves the fold until alpha is passed, then Newton steps from
    the state interpolated at alpha (all counted)."""
    cnt = Counter()
    t0 = time.time()
    E = counted_energy(R, cnt)
    b = continuation(E, jnp.asarray(u_min), alpha, R.plan, args=(dL, dW), ds=ds, ds_max=ds_max, direction=1.0,
                     lam_min=alpha, max_points=800, gtol=1e-5)
    n_cont = cnt.n
    lam = b.lam
    j = len(lam) - 1                              # the last point is the first one below alpha on the way back
    w = (lam[j - 1] - alpha) / (lam[j - 1] - lam[j])
    x0 = (1 - w) * b.x[j - 1] + w * b.x[j]
    nr = newton_stationary(E, jnp.asarray(x0), R.plan, args=(alpha, dL, dW), gtol=1e-5, max_steps=30)
    idx, En, name = classify_saddle(R, nr.x, (alpha, dL, dW), references)
    return dict(method="continuation from a minimum through its fold", ok=nr.converged and idx == 1, index=idx,
                energy=En, found=name, evaluations=cnt.n, eval_continuation=n_cont, eval_newton=cnt.n - n_cont,
                points=len(lam), folds=[f["lam"] for f in b.folds], message=b.message, wall=time.time() - t0)


def ts_continuation(R, u_ts, alpha0, alpha_target, dL, dW, references_at_target):
    """Continuation of a transition state in alpha from alpha0 to alpha_target (counted)."""
    cnt = Counter()
    t0 = time.time()
    E = counted_energy(R, cnt)
    direction = np.sign(alpha_target - alpha0)
    b = continuation(E, jnp.asarray(u_ts), alpha0, R.plan, args=(dL, dW), ds=0.02, ds_max=0.05,
                     direction=direction, lam_min=min(alpha0, alpha_target) - 1e-9 if direction < 0 else -np.inf,
                     lam_max=max(alpha0, alpha_target) + 1e-9 if direction > 0 else np.inf, max_points=400,
                     gtol=1e-5, stop_after_folds=1)
    # the point at alpha_target: Newton from the interpolated state
    lam = b.lam
    j = int(np.argmin(np.abs(lam - alpha_target)))
    nr = newton_stationary(E, jnp.asarray(b.x[j]), R.plan, args=(alpha_target, dL, dW), gtol=1e-5, max_steps=30)
    idx, En, name = classify_saddle(R, nr.x, (alpha_target, dL, dW), references_at_target)
    return dict(method="TS continuation", alpha0=alpha0, ok=nr.converged and idx == 1, index=idx, energy=En, found=name,
                evaluations=cnt.n, points=len(lam), index_along=sorted(set(b.index.tolist())), wall=time.time() - t0,
                folds=[f["lam"] for f in b.folds])
