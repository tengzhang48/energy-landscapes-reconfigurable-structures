"""Damped dynamics of the clamped ribbon with the left end rotated in time.

Equations of motion (paper, Eqs. 14-15): M qddot = -grad E(q, alpha(t)) - nu M qdot,
with M the lumped (diagonal) mass matrix of the unknowns and mass-proportional
damping nu (units 1/s). The clamped entries follow alpha(t) and carry no inertia
here; the power they put in is (dE/d alpha) alpha_dot.

Two implicit schemes; each step is solved by Newton iterations:

- "be": implicit (backward) Euler, as in the paper (Eq. 14):
  M (q1 - q0 - h v0) / h^2 + nu M (q1 - q0) / h + grad E(q1, alpha1) = 0, v1 = (q1 - q0) / h.
  It damps oscillations numerically (a mode of frequency w loses amplitude at a rate
  of about w^2 h / 2).
- "im": implicit midpoint rule:
  2 M (q1 - q0 - h v0) / h^2 + nu M (q1 - q0) / h + grad E((q0 + q1)/2, alpha_mid) = 0,
  v1 = 2 (q1 - q0) / h - v0. No numerical damping of linear oscillations; the energy
  balance T + E - W_in + D = const holds to O(h^2), and is reported.

The Newton iterations reuse the factorised iteration matrix from earlier steps and
refresh it (exact sparse Hessian from one batched call of Hessian-vector products)
only when the residual stops falling fast; a step that still fails is split in two.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

import reconfig.jax as rj  # noqa: F401
import jax
import jax.numpy as jnp


class BatchedHessian:
    """Exact sparse Hessian of energy(x, *args) for a one-unknown-per-node plan, assembled
    from one jitted, batched call of Hessian-vector products (one per colour)."""

    def __init__(self, energy, plan, n):
        assert plan.dof == 1
        i, j = plan.pairs[:, 0], plan.pairs[:, 1]
        order = np.lexsort((j, i))
        i, j = i[order], j[order]
        self.indptr = np.searchsorted(i, np.arange(n + 1)).astype(np.int32)
        self.indices = j.astype(np.int32)
        self.n = n
        col_color = plan.color[j]
        self.gather = jnp.asarray(col_color * n + i)            # HV[color(j), i] = H[i, j]
        seeds = np.zeros((plan.n_colors, n))
        for c in range(plan.n_colors):
            seeds[c, plan.color == c] = 1.0
        seeds = jnp.asarray(seeds)
        grad = jax.grad(energy)
        tpos = np.searchsorted(i.astype(np.int64) * n + j, j.astype(np.int64) * n + i)

        def values(x, *args):
            HV = jax.vmap(lambda v: jax.jvp(lambda y: grad(y, *args), (x,), (v,))[1])(seeds)
            v = HV.ravel()[self.gather]
            return 0.5 * (v + v[tpos])

        self._values = jax.jit(values)

    def __call__(self, x, *args):
        return sp.csr_matrix((np.asarray(self._values(jnp.asarray(x), *args)), self.indices, self.indptr),
                             shape=(self.n, self.n))


class Integrator:
    def __init__(self, R, dL, dW, M, nu, scheme="im"):
        self.R, self.dL, self.dW, self.M, self.nu, self.scheme = R, dL, dW, np.asarray(M), nu, scheme
        self.E = jax.jit(R.energy)
        self.G = jax.jit(jax.grad(R.energy))
        self.dEda = jax.jit(jax.grad(R.energy, argnums=1))
        self.H = BatchedHessian(R.energy, R.plan, R.n)
        self.Md = sp.diags(self.M)
        self.n_grad = self.n_hess = self.n_halvings = 0
        self._lu = None
        self._lu_h = None

    def _grad(self, q, a):
        self.n_grad += 1
        return np.asarray(self.G(jnp.asarray(q), a, self.dL, self.dW))

    def _matrix(self, q, a, h):
        self.n_hess += 1
        H = self.H(q, a, self.dL, self.dW)
        if self.scheme == "be":
            J = self.Md * (1 / h ** 2 + self.nu / h) + H
        else:
            J = self.Md * (2 / h ** 2 + self.nu / h) + 0.5 * H
        self._lu, self._lu_h = splu(J.tocsc()), h

    def _solve(self, q0, v0, a0, a1, h, tol, max_iter):
        """One step by Newton iterations; None if it fails."""
        M, nu = self.M, self.nu
        am = 0.5 * (a0 + a1)
        q = q0 + h * v0
        last, fresh, rises = np.inf, False, 0
        if self._lu is None or self._lu_h != h:
            self._matrix(q, a1 if self.scheme == "be" else am, h)
            fresh = True
        for it in range(max_iter):
            if self.scheme == "be":
                r = M * (q - q0 - h * v0) / h ** 2 + nu * M * (q - q0) / h + self._grad(q, a1)
            else:
                r = 2 * M * (q - q0 - h * v0) / h ** 2 + nu * M * (q - q0) / h + self._grad(0.5 * (q0 + q), am)
            res = float(np.max(np.abs(r)))
            if res <= tol:
                break
            if not np.isfinite(res):
                return None
            if res > 0.3 * last and res > 10 * tol:   # slow and not yet near round-off: refresh the matrix
                if fresh and res > last:
                    rises += 1
                    if rises >= 2:                # rising twice with a fresh matrix: give up
                        return None
                qm = q if self.scheme == "be" else 0.5 * (q0 + q)
                self._matrix(qm, a1 if self.scheme == "be" else am, h)
                fresh = True
            last = res
            q = q - self._lu.solve(r)
        else:
            return None
        v = (q - q0) / h if self.scheme == "be" else 2 * (q - q0) / h - v0
        vm = (q - q0) / h
        damp = nu * float(vm @ (M * vm)) * h
        work = float(self.dEda(jnp.asarray(0.5 * (q0 + q)), am, self.dL, self.dW)) * (a1 - a0)
        return q, v, damp, work

    def step(self, q0, v0, a0, a1, h, tol=3e-5, max_iter=12, depth=0):
        """One step of length h; if the iterations fail, two half steps (up to 6 halvings)."""
        out = self._solve(q0, v0, a0, a1, h, tol, max_iter)
        if out is not None:
            return out
        if depth >= 6:
            raise RuntimeError("time step did not converge after 6 halvings")
        self.n_halvings += 1
        am = 0.5 * (a0 + a1)
        q, v, d1, w1 = self.step(q0, v0, a0, am, 0.5 * h, tol, max_iter, depth + 1)
        q, v, d2, w2 = self.step(q, v, am, a1, 0.5 * h, tol, max_iter, depth + 1)
        return q, v, d1 + d2, w1 + w2

    def run(self, q0, v0, alpha_of_t, t_end, h, record_every=1, stop=None, t0=0.0, observe=None):
        """Integrate from t0 to t_end with step h. ``alpha_of_t(t)`` gives the rotation.
        ``stop(t, q, v)`` may end the run early; ``observe(q)`` (a dict of numbers) is
        recorded with the rest. Returns a dict of time series: t, alpha, z(1/2), m1y(1/2),
        kinetic T, elastic E, input work W, dissipation D, the energy balance
        T + E - W + D - (T + E)(t0), the observed values, and the final state."""
        R, dL, dW = self.R, self.dL, self.dW
        q, v = np.asarray(q0, float).copy(), np.asarray(v0, float).copy()
        t = t0
        a = alpha_of_t(t)
        rec = dict(t=[], alpha=[], z=[], m1y=[], T=[], V=[], W=[], D=[])
        W = D = 0.0

        def record():
            z, ny = R.mid(q, a, dL, dW)
            rec["t"].append(t); rec["alpha"].append(a); rec["z"].append(z); rec["m1y"].append(ny)
            rec["T"].append(0.5 * float(v @ (self.M * v))); rec["V"].append(float(self.E(jnp.asarray(q), a, dL, dW)))
            rec["W"].append(W); rec["D"].append(D)
            if observe is not None:
                for key, val in observe(q).items():
                    rec.setdefault(key, []).append(val)

        record()
        k = 0
        while t < t_end - 1e-12:
            a1 = alpha_of_t(t + h)
            q, v, dd, ww = self.step(q, v, a, a1, h)
            D += dd
            W += ww
            t += h
            a = a1
            k += 1
            if k % record_every == 0:
                record()
            if stop is not None and stop(t, q, v):
                break
        if k % record_every != 0:
            record()
        out = {key: np.array(val) for key, val in rec.items()}
        out["q"], out["v"] = q, v
        out["balance"] = out["T"] + out["V"] - out["W"] + out["D"] - (out["T"][0] + out["V"][0])
        return out
