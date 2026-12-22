"""Survey methods side by side on one transition state of the ring (Part 3).

Methods (the repository's): the simplified string method (reconfig.jax.string_method), the nudged elastic band
with a climbing image (reconfig.neb), the binary-image transition state search (reconfig.bitss) and the climb along
the softest mode (reconfig.jax.climb) from a stable shape; each end point is finished by plain Newton steps in the
raw unknowns (reconfig.jax.newton.newton_stationary) and its index is counted.

Coordinates. Stretching modes of the strip are about 1e9 times stiffer than its softest bending modes, so first-
order methods run in coordinates y with x = x_A + S y, S = P U^-1, where U^T U = P^T (H(x_A) + mu I) P is the banded
Cholesky factor of the Hessian at the stable shape A plus a shift mu, after a reverse Cuthill-McKee ordering P of
the unknowns (the strip is a thin ring, so the band is narrow). Then S^T (H + mu I) S = I. The map is applied by
banded triangular solves (LAPACK dtbtrs) inside the energy, with its transpose for the gradient. The change of
coordinates changes the metric of a path, not its stationary points. The climb refreshes its mode with the exact
Hessian: the lowest pair of H(x) u = lambda (H(x_A) + mu I) u by shift-invert.

First path. The images of the path methods are taken from the held path of Fig. 6 (studies/switch.py), whose states
roll the saddle from A over the transition state to B without stretching the strip, respaced to equal distances.
The straight line between A and B, which stretches the strip, is kept as a set-up row.

Counting, the same for every method: gradient evaluations (an evaluation of the energy with or without its
gradient counts one) and Hessian-vector products (an assembled sparse Hessian counts as many products as its
colouring needs). The factor of the preconditioner is one assembled Hessian.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.linalg import cholesky_banded
from scipy.linalg.lapack import dtbtrs
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy.sparse.linalg import eigsh

import jax
import jax.numpy as jnp

import reconfig.jax as rj
from reconfig.jax.hessian import count_below, sparse_hessian
from reconfig.jax.newton import hessian_cost, newton_stationary


class Count:
    """Gradient evaluations and Hessian-vector products of one run."""

    def __init__(self):
        self.grad = 0
        self.hvp = 0
        self.t0 = time.time()

    def bump(self, _):
        self.grad += 1

    def wall(self):
        return time.time() - self.t0


class BandedPrecond:
    """x - x_a = S y with S^T A S = I, A = H + mu I (sparse, symmetric positive definite)."""

    def __init__(self, A):
        A = sp.csr_matrix(A)
        self.n = A.shape[0]
        self.p = reverse_cuthill_mckee(A, symmetric_mode=True)
        Ap = A[self.p][:, self.p].tocoo()
        self.u = int(np.max(np.abs(Ap.col - Ap.row)))
        ab = np.zeros((self.u + 1, self.n))
        up = Ap.col >= Ap.row
        ab[self.u + Ap.row[up] - Ap.col[up], Ap.col[up]] = Ap.data[up]
        self.ab = cholesky_banded(ab, lower=False)
        self.A = A
        # U as a sparse matrix, for y = U (x - x_a)[p]
        rows, cols, vals = [], [], []
        for k in range(self.u + 1):
            j = np.arange(self.u - k, self.n)
            i = j - (self.u - k)
            rows.append(i)
            cols.append(j)
            vals.append(self.ab[k, j])
        self.U = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                               shape=(self.n, self.n))

    def apply_S(self, y):
        w, info = dtbtrs(self.ab, np.asarray(y, float)[:, None], uplo="U", trans="N", diag="N")[:2]
        x = np.empty(self.n)
        x[self.p] = np.ravel(w)
        return x

    def apply_St(self, g):
        w, info = dtbtrs(self.ab, np.asarray(g, float)[self.p][:, None], uplo="U", trans="T", diag="N")[:2]
        return np.ravel(w)

    def to_y(self, dx):
        return self.U @ np.asarray(dx, float)[self.p]


def _transform(prec):
    n = prec.n
    out = jax.ShapeDtypeStruct((n,), jnp.float64)

    @jax.custom_vjp
    def S(y):
        return jax.pure_callback(prec.apply_S, out, y, vmap_method="sequential")

    def fwd(y):
        return S(y), None

    def bwd(_, g):
        return (jax.pure_callback(prec.apply_St, out, g, vmap_method="sequential"),)

    S.defvjp(fwd, bwd)
    return S


class Problem:
    """One ring at fixed angles: the reference states A, B and the transition state between them, the preconditioned
    coordinates, counters, Newton refinement and classification."""

    def __init__(self, R, psi, phi, x_a, x_b, x_ts, mu=0.05):
        self.R, self.psi, self.phi = R, float(psi), float(phi)
        self.args = (jnp.float64(psi), jnp.float64(phi))
        self.x_a, self.x_b, self.x_ts = (np.asarray(v, float) for v in (x_a, x_b, x_ts))
        self.E_a, self.E_b, self.E_ts = (float(R.E_total(jnp.asarray(v), *self.args)) for v in (x_a, x_b, x_ts))
        self.per_h = hessian_cost(R.plan)
        H = sparse_hessian(R.energy, jnp.asarray(self.x_a), R.plan, self.args)
        self.mu = mu
        self.prec = BandedPrecond(sp.csr_matrix(H) + mu * sp.identity(H.shape[0], format="csr"))
        self.S = _transform(self.prec)
        self.xa_j = jnp.asarray(self.x_a)

    def energy_y(self, cnt):
        R, args, S, xa = self.R, self.args, self.S, self.xa_j

        def ey(y):
            jax.debug.callback(cnt.bump, y[0])
            return R.energy(xa + S(y), *args)
        return ey

    def landscape(self, cnt):
        from reconfig import Landscape
        ey = self.energy_y(cnt)
        E, G = jax.jit(ey), jax.jit(jax.grad(ey))
        return Landscape(energy=lambda y: float(E(jnp.asarray(y))), gradient=lambda y: np.asarray(G(jnp.asarray(y))))

    def to_y(self, x):
        return self.prec.to_y(np.asarray(x) - self.x_a)

    def to_x(self, y):
        return self.x_a + self.prec.apply_S(y)

    def newton(self, x0, cnt, gtol=1e-6):
        r = newton_stationary(self.R.energy, jnp.asarray(x0), self.R.plan, args=self.args, gtol=gtol, max_steps=30)
        cnt.grad += int(r.n_grad)
        cnt.hvp += int(r.n_hvp)
        return r

    def classify(self, x, cnt):
        """Index of x (raw unknowns), energy, and which reference state it is (by energy; by distance when A and B
        are copies of one shape with equal energies)."""
        H = sparse_hessian(self.R.energy, jnp.asarray(x), self.R.plan, self.args)
        cnt.hvp += self.per_h
        idx = int(count_below(H, 0.0))
        E = float(self.R.E_total(jnp.asarray(x), *self.args))
        tol = 1e-6 * max(1.0, abs(self.E_ts))
        near_a, near_b = abs(E - self.E_a) < tol, abs(E - self.E_b) < tol
        if abs(E - self.E_ts) < tol:
            name = "TS"
        elif near_a and near_b:
            x = np.asarray(x)
            name = "A" if np.linalg.norm(x - self.x_a) <= np.linalg.norm(x - self.x_b) else "B"
        else:
            name = "A" if near_a else ("B" if near_b else "other")
        return idx, E, name

    def finish(self, x_end, cnt, out):
        """Newton from the method's end point, classification, success by the stated criterion."""
        r = self.newton(x_end, cnt)
        idx, E, name = self.classify(r.x, cnt)
        out.update(found=name, index=idx, E=E, newton_converged=bool(r.converged),
                   ok=bool(r.converged and idx == 1 and name == "TS"), grad=cnt.grad, hvp=cnt.hvp, wall=cnt.wall())
        return out


class ModeFinder:
    """Lowest mode of the Hessian in the preconditioned coordinates, for reconfig.jax.climb: the lowest pair of
    H(x) u = lambda A u (A = H(x_A) + mu I) by shift-invert; the mode in y is S^-1 u."""

    def __init__(self, P, cnt, sigma=-2.0):
        self.P, self.cnt, self.sigma = P, cnt, sigma

    def lowest_mode(self, y, v0=None, sigma=None, require_converged=False):
        P = self.P
        x = P.to_x(np.asarray(y))
        H = sp.csr_matrix(sparse_hessian(P.R.energy, jnp.asarray(x), P.R.plan, P.args))
        self.cnt.hvp += P.per_h
        u0 = None if v0 is None else P.prec.apply_S(np.asarray(v0))
        w, U = eigsh(H, k=1, M=P.prec.A, sigma=self.sigma, which="LM", v0=u0)
        v = P.to_y(U[:, 0] + P.x_a)                       # S^-1 u (to_y subtracts x_a)
        v /= np.linalg.norm(v)
        return float(w[0]), v, self.sigma


def first_path(P, X_path, n_images):
    """Images from the states of a path (raw unknowns, in order from A to B): the stored states nearest to equal
    distances along the path in y, ends replaced by A and B. The states are taken as they are, not interpolated:
    neighbouring states of a roll differ by a turn of the whole ring in the unknowns' frame, and a straight line
    between them would stretch the strip."""
    Y = np.array([P.to_y(x) for x in X_path])
    Y[0], Y[-1] = P.to_y(P.x_a), P.to_y(P.x_b)
    seg = np.linalg.norm(np.diff(Y, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    pick = sorted({int(np.argmin(np.abs(s - t))) for t in np.linspace(0.0, s[-1], n_images)})
    return Y[pick]


def perturbed(images, seed, amp, sigma=None):
    """The images moved by random noise (end images fixed), for further seeds: of ``amp`` times their spacing, or of
    standard deviation ``sigma`` in each coordinate when it is given."""
    if seed == 0:
        return images
    rng = np.random.default_rng(seed)
    if sigma is None:
        sigma = amp * float(np.mean(np.linalg.norm(np.diff(images, axis=0), axis=1)))
    tt = np.linspace(0, 1, len(images))[:, None]
    return images + np.sin(np.pi * tt) * rng.standard_normal(images.shape) * sigma


def run_string(P, images, seed=0, n_steps=12, relax_iter=40, perturb=0.1, label="string", sigma=None, noise=None):
    cnt = Count()
    cnt.hvp += P.per_h                                   # the preconditioner's Hessian
    init = perturbed(images, seed, perturb, sigma)
    spacing = float(np.mean(np.linalg.norm(np.diff(init, axis=0), axis=1)))
    s = rj.string_method(P.energy_y(cnt), jnp.asarray(init[0]), jnp.asarray(init[-1]), n_images=len(init),
                         n_steps=n_steps, relax_iter=relax_iter, max_step=lambda k: 0.1 * spacing, initial=init)
    h = s.max_energy_history
    barrier = P.E_ts - P.E_a
    out = dict(method=label, seed=seed, n_images=len(init), path_max=float(np.max(s.energies)),
               path_converged=bool(len(h) > 2 and abs(h[-1] - h[-2]) < 1e-3 * barrier), history=[float(v) for v in h],
               initial_max=float(max(P.energy_y(Count())(jnp.asarray(y)) for y in init)))
    if seed and noise:
        out["noise"] = noise
    return P.finish(P.to_x(s.images[s.highest]), cnt, out)


def run_neb(P, images, seed=0, max_iter=2000, perturb=0.1):
    from reconfig import neb
    cnt = Count()
    cnt.hvp += P.per_h
    init = perturbed(images, seed, perturb)
    barrier = P.E_ts - P.E_a
    spacing = float(np.mean(np.linalg.norm(np.diff(init, axis=0), axis=1)))
    ftol = 1e-3 * barrier / spacing
    res = neb(P.landscape(cnt), init, k=1.0, climb=True, ftol=ftol, max_iter=max_iter, climb_after=100 * ftol)
    out = dict(method="elastic band, climbing image", seed=seed, n_images=len(init), path_converged=bool(res.converged),
               path_max=float(np.max(res.energies)), message=res.message, iterations=int(res.iterations))
    return P.finish(P.to_x(res.images[int(np.argmax(res.energies))]), cnt, out)


def run_bitss(P, maxiter=230):
    from reconfig import bitss
    cnt = Count()
    cnt.hvp += P.per_h
    out = dict(method="binary image search", seed=0)
    try:
        res = bitss(P.landscape(cnt), P.to_y(P.x_a), P.to_y(P.x_b), f=0.5, alpha=10.0, beta=0.1, dist_rtol=1e-4,
                    maxiter=maxiter, refine=False)
    except Exception as err:                              # recorded as a failure with its cause
        out.update(ok=False, error=f"{type(err).__name__}: {err}", grad=cnt.grad, hvp=cnt.hvp, wall=cnt.wall())
        return out
    out.update(rounds=len(res.history), path_converged=None)
    return P.finish(P.to_x(res.midpoint), cnt, out)


def run_climb(P, seed=0, kick=0.05, max_iter=8000):
    """From A, kicked along its softest mode (seed 0: +, seed 1: -) or a random direction (seed 2)."""
    cnt = Count()
    cnt.hvp += P.per_h
    mf = ModeFinder(P, cnt)
    y0 = np.zeros(P.prec.n)
    lam0, v, _ = mf.lowest_mode(y0)
    if seed == 1:
        v = -v
    elif seed >= 2:
        v = np.random.default_rng(seed).standard_normal(len(v))
        v /= np.linalg.norm(v)
    r, lam, _ = rj.climb(P.energy_y(cnt), jnp.asarray(y0 + kick * v), v, hessian=mf, gtol=1e-5, max_step=0.05,
                         update_every=100, max_iter=max_iter)
    out = dict(method="climb along the softest mode from A", seed=seed, lowest_at_A=lam0, status=r.message,
               steps=int(r.iterations), path_converged=None)
    return P.finish(P.to_x(np.asarray(r.x)), cnt, out)


def run_ef_climb(P, seed=0, radius=0.004, max_steps=1500, max_wall=900.0):
    """Climb from A along its softest mode with the exact sparse Hessian at every step (eigenvector following, in
    the raw unknowns): the step goes uphill along the lowest eigenvector v (length ``radius``, sign set by the seed)
    and takes the Newton step in the other directions (its component along v removed, scaled to at most ``radius``
    in the largest coordinate). Stops when the lowest eigenvalue is negative and |g| <= 1e-6, after ``max_steps``
    steps or after ``max_wall`` seconds; then Newton steps and the classification."""
    from scipy.sparse.linalg import splu
    cnt = Count()
    R, args = P.R, P.args
    grad = jax.jit(jax.grad(R.energy))
    x = np.asarray(P.x_a, float).copy()
    sign = 1.0 if seed % 2 == 0 else -1.0
    status = "max_steps"
    v_prev = None
    for step in range(max_steps):
        H = sp.csc_matrix(sparse_hessian(R.energy, jnp.asarray(x), R.plan, args))
        cnt.hvp += P.per_h
        g = np.asarray(grad(jnp.asarray(x), *args))
        cnt.grad += 1
        w, U = eigsh(H, k=1, sigma=-1.0, which="LM", v0=v_prev)
        lam, v = float(w[0]), U[:, 0]
        if v_prev is not None and v @ v_prev < 0:
            v = -v
        v_prev = v
        if lam < 0 and np.max(np.abs(g)) <= 1e-6:
            status = "converged"
            break
        if cnt.wall() > max_wall:
            status = "wall"
            break
        gv = float(g @ v)
        lu = splu(H + max(0.0, -lam + 1e-3) * sp.identity(H.shape[0], format="csc"))
        dn = -lu.solve(g)
        dn -= (dn @ v) * v                                   # the Newton step without its part along v
        m = np.max(np.abs(dn))
        if m > radius:
            dn *= radius / m
        if lam > 0:                                          # still in the basin: go uphill along v
            dv = sign * radius / max(np.max(np.abs(v)), 1e-300) * v
        else:                                                # past the inflection: Newton step along v (towards the top)
            dv = -(gv / lam) * v
            mv = np.max(np.abs(dv))
            if mv > radius:
                dv *= radius / mv
        x = x + dn + dv
    out = dict(method="climb along the softest mode from A, exact Hessian every step", seed=seed, steps=step + 1,
               status=status, lowest_end=lam, path_converged=None)
    return P.finish(x, cnt, out)
