"""Newton solvers on the exact sparse Hessian, for the ribbon.

The ribbon is thin, nearly incompressible and sits on a stiff adhesion wall, so the eigenvalues of
its Hessian span about eight decades (0.03 to 2.7e6 at the centre state) and L-BFGS needs tens of
thousands of steps. These solvers use the
exact sparse Hessian, assembled on the device from one batched call of Hessian-vector
products (the colouring of ``reconfig.jax.plan_sparse_hessian``; the same construction as
``reconfig.jax.SparseHessian``, here with the field and the magnetisation as arguments so
that one compiled function serves every field), and SciPy's sparse LU with symmetric
pivoting, whose pivots give the inertia (the exact number of negative eigenvalues).

- ``newton_minimize``: Newton with a Levenberg-Marquardt shift: the step solves
  (H + s I) p = -g with the smallest shift s >= 0 (found by inertia) that makes H + s I
  positive definite, capped in length and accepted by a backtracking (Armijo) line search.
  Near a minimum s = 0 and convergence is quadratic. It finds minima, not saddles. It also
  stops (as converged, with a message) when steps and energy changes vanish while |g| < 0.05:
  a minimum on a kink of the energy (the authors' adhesion wall has a force jump of about
  0.01 per node at its cutoff).
- ``newton_stationary``: plain Newton steps to the nearest stationary point of any kind (for
  transition states), with a step cap, shortened where the energy would be infinite; check the
  index of the result.
- ``index``: exact index and the lowest eigenpairs (shift-and-invert Lanczos).

Every solver counts its energy and gradient evaluations and its Hessian assemblies (each is
``n_colors x dof`` Hessian-vector products).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh, splu

import jax
import jax.numpy as jnp


@dataclass
class NewtonResult:
    x: np.ndarray
    energy: float
    grad_max: float
    steps: int
    converged: bool
    n_energy: int
    n_grad: int
    n_hess: int
    n_hvp: int
    message: str = ""


def lu_inertia(H, shift=0.0):
    """LU of H + shift I with symmetric pivoting; returns (lu, number of negative pivots)."""
    A = (H + shift * sp.identity(H.shape[0], format="csc")).tocsc() if shift else H.tocsc()
    lu = splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
    if not np.array_equal(lu.perm_r, lu.perm_c):
        raise RuntimeError("off-diagonal pivoting; inertia unavailable")
    d = lu.U.diagonal()
    if np.any(d == 0):
        raise RuntimeError("zero pivot")
    return lu, int(np.sum(d < 0))


class RibbonNewton:
    """Sparse-Hessian solvers for ``energy(u, *args)`` with a sparsity ``plan``."""

    def __init__(self, energy, plan):
        self.energy, self.plan = energy, plan
        self.E = jax.jit(energy)
        grad = jax.grad(energy)
        self.G = jax.jit(grad)
        d, nn = plan.dof, plan.color.size
        n = self.n = d * nn
        i, j = plan.pairs[:, 0], plan.pairs[:, 1]
        a = np.arange(d)
        R = np.broadcast_to(d * i[:, None, None] + a[None, :, None], (len(i), d, d)).ravel()
        C = np.broadcast_to(d * j[:, None, None] + a[None, None, :], (len(i), d, d)).ravel()
        key = R.astype(np.int64) * n + C
        order = np.argsort(key, kind="stable")
        R, C = R[order], C[order]
        self.indptr = np.searchsorted(R, np.arange(n + 1)).astype(np.int32)
        self.indices = C.astype(np.int32)
        gidx = (plan.color[C // d].astype(np.int64) * d + C % d) * n + R
        seeds = np.zeros((plan.n_colors, d, nn, d))
        for c in range(plan.n_colors):
            for k in range(d):
                seeds[c, k, plan.color == c, k] = 1.0
        seeds = jnp.asarray(seeds.reshape(plan.n_colors * d, n))
        gidx = jnp.asarray(gidx)
        self.n_hvp_per_hessian = plan.n_colors * d

        def values(u, *args):
            HV = jax.vmap(lambda v: jax.jvp(lambda y: grad(y, *args), (u,), (v,))[1])(seeds)
            return HV.ravel()[gidx]

        self._values = jax.jit(values)

    def hessian(self, u, args=()):
        v = np.asarray(self._values(jnp.asarray(u), *args))
        H = sp.csr_matrix((v, self.indices, self.indptr), shape=(self.n, self.n))
        return ((H + H.T) * 0.5).tocsc()

    def newton_minimize(self, u0, args=(), gtol=1e-6, max_steps=200, max_step=0.3, verbose=False):
        u = np.asarray(u0, float)
        nE = nG = nH = 0
        E = float(self.E(jnp.asarray(u), *args))
        g = np.asarray(self.G(jnp.asarray(u), *args))
        nE, nG = 1, 1
        shift = 0.0
        for k in range(max_steps + 1):
            gmax = float(np.abs(g).max())
            if gmax <= gtol:
                return NewtonResult(u, E, gmax, k, True, nE, nG, nH, nH * self.n_hvp_per_hessian)
            if k == max_steps:
                break
            H = self.hessian(u, args)
            nH += 1
            scale = float(abs(H).sum(axis=1).max())
            s = shift
            for _ in range(80):
                lu, neg = lu_inertia(H, s)
                if neg == 0:
                    break
                s = max(4.0 * s, 1e-9 * scale)
            else:
                raise RuntimeError("no positive-definite shift found")
            p = -lu.solve(g)
            pn = np.abs(p).max()
            if pn > max_step:
                p *= max_step / pn
            gp = float(g @ p)
            alpha, ok = 1.0, False
            for _ in range(30):
                un = u + alpha * p
                En = float(self.E(jnp.asarray(un), *args))
                nE += 1
                if np.isfinite(En) and En <= E + 1e-4 * alpha * gp:
                    ok = True
                    break
                if np.isfinite(En) and abs(En - E) <= 256 * np.finfo(float).eps * abs(E):
                    gn = np.asarray(self.G(jnp.asarray(un), *args))
                    nG += 1
                    if np.abs(gn).max() < gmax:
                        ok = True
                        break
                alpha *= 0.5
            if not ok:
                shift = max(10.0 * s, 1e-7 * scale)
                continue
            stalled = np.abs(alpha * p).max() < 1e-7 and abs(En - E) <= 1e-12 * abs(E)
            u, E = un, En
            g = np.asarray(self.G(jnp.asarray(u), *args))
            nG += 1
            if stalled and np.abs(g).max() < 0.05:
                # no further progress: a minimum on a kink of the energy (the adhesion wall's force jumps
                # by about 0.01 per node at its cutoff), where |g| cannot fall below the jump
                return NewtonResult(u, E, float(np.abs(g).max()), k + 1, True, nE, nG, nH,
                                    nH * self.n_hvp_per_hessian, "stalled on a kink of the energy")
            shift = 0.0 if (alpha == 1.0 and s < 1e-12 * scale) else (0.1 * s if alpha == 1.0 else s)
            if verbose:
                print(f"    newton {k}: E {E:.12g} |g| {np.abs(g).max():.3e} shift {s:.2e} alpha {alpha:g}")
        return NewtonResult(u, E, float(np.abs(g).max()), max_steps, False, nE, nG, nH,
                            nH * self.n_hvp_per_hessian, "max_steps")

    def newton_stationary(self, u0, args=(), gtol=1e-6, max_steps=40, max_step=0.3):
        u = np.asarray(u0, float)
        nG = nH = 0
        for k in range(max_steps + 1):
            g = np.asarray(self.G(jnp.asarray(u), *args))
            nG += 1
            gmax = float(np.abs(g).max())
            if gmax <= gtol:
                return NewtonResult(u, float(self.E(jnp.asarray(u), *args)), gmax, k, True, 1, nG, nH,
                                    nH * self.n_hvp_per_hessian)
            if k == max_steps:
                break
            H = self.hessian(u, args)
            nH += 1
            lu, _ = lu_inertia(H)
            p = -lu.solve(g)
            pn = np.abs(p).max()
            if pn > max_step:
                p *= max_step / pn
            # never step into a configuration where the energy is infinite (an inverted element or a node
            # through the adhesion wall): shorten the step
            for _ in range(20):
                if np.isfinite(float(self.E(jnp.asarray(u + p), *args))):
                    break
                p *= 0.5
            else:
                return NewtonResult(u, float(self.E(jnp.asarray(u), *args)), gmax, k, False, 1, nG, nH,
                                    nH * self.n_hvp_per_hessian, "Newton stopped: every step leads to infinite energy")
            u = u + p
        return NewtonResult(u, float(self.E(jnp.asarray(u), *args)), gmax, max_steps, False, 1, nG, nH,
                            nH * self.n_hvp_per_hessian, "max_steps")

    def index(self, u, args=(), k=3, tol=1e-9):
        """Exact index (Sylvester inertia) and the k lowest eigenpairs."""
        H = self.hessian(u, args)
        _, idx = lu_inertia(H)
        scale = float(abs(H).sum(axis=1).max())
        sigma = -1e-6 * scale
        while lu_inertia(H, -sigma)[1] > 0:
            sigma *= 4.0
        lu, _ = lu_inertia(H, -sigma)
        op = LinearOperator(H.shape, matvec=lu.solve, dtype=np.float64)
        w, V = eigsh(H, k=k, sigma=sigma, which="LM", OPinv=op, tol=tol)
        o = np.argsort(w)
        return idx, w[o], V[:, o]
