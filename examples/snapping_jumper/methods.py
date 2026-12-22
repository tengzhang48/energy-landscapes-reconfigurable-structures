"""Survey methods side by side on the transition state at fixed volume of one cap.

The volume constraint V(q) = V0 is eliminated exactly: with b0 a fixed unit vector (grad V at the transition
state found from the path) and Z an orthonormal basis of the space orthogonal to b0, every state on the
constraint is q = Z y + a(y) b0, with a(y) the root of V(Z y + a b0) = V0 (Newton's method, unrolled, so JAX
differentiates through it). The reduced energy E_red(y) = E(Z y + a(y) b0) is an ordinary function of n - 1
unknowns whose stationary points are the stationary points at fixed volume, with the same Hessian index. Every
method below works on E_red, so the comparison is between methods, not between ways of handling the
constraint. Two further rows use the constraint directly: Newton's method on the bordered (KKT) system with the
pressure as Lagrange multiplier, and the probe continuation at fixed volume.

Every evaluation is counted by kind (gradient, energy, Hessian-vector product and dense Hessian of E_red;
gradient, energy and sparse Hessian of the full model) and converted into gradients of the full model with
ratios measured once (studies/cost.py, results/cost.json).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

import jax
import jax.numpy as jnp

from reconfig import Landscape, bitss, neb, refine_saddle
from reconfig.jax import string as jstring


@dataclass
class Counter:
    grad: int = 0          # gradients of E_red
    energy: int = 0        # energies of E_red
    hvp: int = 0           # Hessian-vector products of E_red
    hess: int = 0          # dense Hessians of E_red
    fe_grad: int = 0       # gradients of the full finite-element model
    fe_energy: int = 0     # energies of the full model
    fe_hess: int = 0       # sparse Hessians of the full model

    def total(self, factors):
        """Cost in gradients of the full model, with the measured ratios ``factors`` (results/cost.json)."""
        f = factors
        return (self.grad * f["red_gradient"] + self.energy * f["red_energy"] + self.hvp * f["red_hvp"]
                + self.hess * f["red_dense_hessian"] + self.fe_grad + self.fe_energy * f["fe_energy"]
                + self.fe_hess * f["fe_sparse_hessian"])


class CountingSolid:
    """Wraps a structure so that calls of energy, grad_energy and hessian are counted in ``count``."""

    def __init__(self, s, count):
        self._s, self._c = s, count

    def __getattr__(self, name):
        return getattr(self._s, name)

    def energy(self, q):
        self._c.fe_energy += 1
        return self._s.energy(q)

    def grad_energy(self, q):
        self._c.fe_grad += 1
        return self._s.grad_energy(q)

    def hessian(self, q, p=0.0):
        self._c.fe_hess += 1
        return self._s.hessian(q, p)


class Reduced:
    """E_red(y) = E(Z y + a(y) b0) on the constraint V = V0."""

    def __init__(self, s, V0, q_ref, newton_steps=6):
        self.s, self.V0 = s, float(V0)
        b = np.asarray(s.grad_volume(jnp.asarray(q_ref)))
        self.b0 = b / np.linalg.norm(b)
        n = b.size
        Qm, _ = np.linalg.qr(np.column_stack([self.b0, np.eye(n)[:, : n - 1]]))
        if np.dot(Qm[:, 0], self.b0) < 0:
            Qm[:, 0] *= -1
        self.Z = Qm[:, 1:]
        self.n = n - 1
        Z, b0 = jnp.asarray(self.Z), jnp.asarray(self.b0)
        Vabs = s._volume_abs
        Vt = float(V0) + s.V_ref
        gV = jax.grad(Vabs)
        a0 = float(np.dot(self.b0, q_ref))

        def proj(y):
            ql = Z @ y
            a = jnp.asarray(a0, ql.dtype)
            for _ in range(newton_steps):
                q = ql + a * b0
                a = a - (Vabs(q) - Vt) / jnp.dot(gV(q), b0)
            return ql + a * b0

        def e_red(y):
            return s._energy(proj(y))

        self.proj = jax.jit(proj)
        self.e = jax.jit(e_red)
        self.g = jax.jit(jax.grad(e_red))
        self.hv = jax.jit(lambda y, v: jax.jvp(jax.grad(e_red), (y,), (v,))[1])
        self.h = jax.jit(jax.hessian(e_red))
        self.count = Counter()

    def y_of(self, q):
        return self.Z.T @ np.asarray(q, float)

    def q_of(self, y):
        return np.asarray(self.proj(jnp.asarray(y, jnp.float64)))

    # counted NumPy interface
    def E(self, y):
        self.count.energy += 1
        return float(self.e(jnp.asarray(y, jnp.float64)))

    def G(self, y):
        self.count.grad += 1
        return np.asarray(self.g(jnp.asarray(y, jnp.float64)))

    def HV(self, y, v):
        self.count.hvp += 1
        return np.asarray(self.hv(jnp.asarray(y, jnp.float64), jnp.asarray(v, jnp.float64)))

    def H(self, y):
        self.count.hess += 1
        return np.asarray(self.h(jnp.asarray(y, jnp.float64)))

    def landscape(self):
        return Landscape(self.E, self.G, self.H)

    def reset(self):
        self.count = Counter()


def index_dense(red, y):
    w = np.linalg.eigvalsh(np.asarray(red.h(jnp.asarray(y, jnp.float64))))
    return int(np.sum(w < 0)), w[:3]


# ---------------------------------------------------------------------------------------------- methods
def lbfgs_two_loop(g, S, Y):
    q = g.copy()
    al = []
    for s, y in zip(reversed(S), reversed(Y)):
        rho = 1.0 / np.dot(y, s)
        a = rho * np.dot(s, q)
        al.append((a, rho, s, y))
        q -= a * y
    if S:
        q *= np.dot(S[-1], Y[-1]) / np.dot(Y[-1], Y[-1])
    for a, rho, s, y in reversed(al):
        b = rho * np.dot(y, q)
        q += (a - b) * s
    return q


def climb_softest(red, y0, *, v0=None, gtol, max_step=0.02, update_every=20, max_iter=20000, history=10,
                  eig_tol=1e-6, rng=None, mode_solver="arpack"):
    """Minimum-mode following: uphill along the lowest Hessian eigenvector v, downhill in all other directions,
    on the force -(g - 2 (g.v) v); L-BFGS on that force with a capped step; v refreshed every ``update_every``
    steps, by ARPACK (eigsh) on exact Hessian-vector products, warm-started (``mode_solver="arpack"``), or exactly
    from the dense Hessian (``"dense"``, for small models whose stiffness ratio defeats Lanczos). Same scheme as
    reconfig.jax.climb (which offers an exact mode from the sparse Hessian for the same reason)."""
    from scipy.sparse.linalg import LinearOperator, eigsh
    y = np.asarray(y0, float).copy()
    n = y.size
    v = (rng.standard_normal(n) if v0 is None else np.asarray(v0, float))
    v /= np.linalg.norm(v)
    S, Yh = [], []
    g = red.G(y)
    lam = np.nan
    for it in range(max_iter):
        if it % update_every == 0:
            if mode_solver == "dense":
                w, U = np.linalg.eigh(red.H(y))
                w, U = w[:1], U[:, :1]
            else:
                op = LinearOperator((n, n), matvec=lambda u: red.HV(y, u), dtype=float)
                w, U = eigsh(op, k=1, which="SA", v0=v, tol=eig_tol, maxiter=2000)
            vn = U[:, 0] / np.linalg.norm(U[:, 0])
            if np.dot(vn, v) < 0:
                vn = -vn
            if abs(np.dot(vn, v)) < 0.99:
                S, Yh = [], []
            v, lam = vn, float(w[0])
        h = g - 2.0 * np.dot(g, v) * v
        if np.max(np.abs(g)) <= gtol:
            return y, True, it, lam
        p = -lbfgs_two_loop(h, S, Yh) if S else -h
        if np.dot(p, h) >= 0:
            p, S, Yh = -h, [], []
        nrm = np.linalg.norm(p)
        if nrm > max_step:
            p *= max_step / nrm
        # no energy to decrease at a saddle search; only reject steps that leave the model's valid range
        for _ in range(30):
            yn = y + p
            if np.isfinite(red.E(yn)):
                break
            p *= 0.5
        else:
            return y, False, it, lam
        gn = red.G(yn)
        hn = gn - 2.0 * np.dot(gn, v) * v
        sv, yv = p, hn - h
        if np.dot(sv, yv) > 1e-12 * np.linalg.norm(sv) * np.linalg.norm(yv):
            S.append(sv)
            Yh.append(yv)
            if len(S) > history:
                S.pop(0)
                Yh.pop(0)
        y, g = yn, gn
    return y, False, max_iter, lam


def string_simplified(red, yA, yB, *, n_images=11, n_steps=40, relax_iter=20, max_step=0.02, initial=None,
                      history=10):
    """Simplified string method (E, Ren and Vanden-Eijnden 2007): each image relaxes by ``relax_iter`` L-BFGS
    steps capped at ``max_step``, then the images are respaced evenly by arc length (reconfig.jax.string.reparameterize).
    End images relax too, as in the large-model version. Returns images, energies and the history of the highest energy."""
    if initial is None:
        t = np.linspace(0, 1, n_images)[:, None]
        Ys = (1 - t) * yA + t * yB
    else:
        Ys = np.array(initial, float)
    hist = []
    for _ in range(n_steps):
        for i in range(len(Ys)):
            y = Ys[i].copy()
            S, Yh = [], []
            Ey, g = red.E(y), red.G(y)
            for _ in range(relax_iter):
                p = -lbfgs_two_loop(g, S, Yh) if S else -g
                if np.dot(p, g) >= 0:
                    p, S, Yh = -g, [], []
                nrm = np.linalg.norm(p)
                if nrm > max_step:
                    p *= max_step / nrm
                # Armijo backtracking, as in reconfig.jax.minimize: a step must lower E (and stay valid)
                gp = float(np.dot(g, p))
                for _ in range(30):
                    yn = y + p
                    En = red.E(yn)
                    if np.isfinite(En) and En <= Ey + 1e-4 * gp:
                        break
                    p *= 0.5
                    gp *= 0.5
                else:
                    break
                gn = red.G(yn)
                Ey = En
                sv, yv = p, gn - g
                if np.dot(sv, yv) > 1e-12 * np.linalg.norm(sv) * np.linalg.norm(yv):
                    S.append(sv)
                    Yh.append(yv)
                    if len(S) > history:
                        S.pop(0)
                        Yh.pop(0)
                y, g = yn, gn
            Ys[i] = y
        Ys = jstring.reparameterize(Ys)
        Es = np.array([red.E(y) for y in Ys])
        hist.append(float(Es.max()))
    return Ys, np.array([red.E(y) for y in Ys]), hist


__all__ = ["Reduced", "Counter", "climb_softest", "string_simplified", "index_dense", "bitss", "neb",
           "refine_saddle"]
