"""Exact sparse Hessians and the stability index of a point.

A discretised structure couples each node only to its neighbours, so its
Hessian is sparse. It is assembled exactly from a few Hessian-vector
products: nodes are coloured so that no two nodes of one colour share a
neighbour; one product per colour and coordinate then reads off all the
columns of that colour at once (Curtis-Powell-Reid seeding).

The stability index, the number of negative eigenvalues, follows from
Sylvester's law of inertia: factor H - sigma I = L D L^T and count the
negative entries of D. This is exact and does not depend on how well an
eigenvalue solver converges, which matters for shells, whose softest modes
come in nearly equal pairs. The same factorisation gives the lowest
eigenvalues by shift-and-invert Lanczos.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh, splu

import jax
import jax.numpy as jnp

from .lbfgs import check_dtype
from .modes import _hvp


def node_pairs(elements, n_nodes: int) -> np.ndarray:
    """All coupled node pairs (i, j), i == j included, from element node lists.

    ``elements`` is a list of integer arrays, each (n_elements, nodes per
    element); entries < 0 or >= n_nodes (e.g. fixed nodes) are ignored.
    """
    rows, cols = [np.arange(n_nodes)], [np.arange(n_nodes)]
    for E in elements:
        E = np.asarray(E)
        for a in range(E.shape[1]):
            for b in range(E.shape[1]):
                if a != b:
                    rows.append(E[:, a])
                    cols.append(E[:, b])
    r, c = np.concatenate(rows), np.concatenate(cols)
    keep = (r >= 0) & (r < n_nodes) & (c >= 0) & (c < n_nodes)
    A = sp.coo_matrix((np.ones(keep.sum()), (r[keep], c[keep])), shape=(n_nodes, n_nodes)).tocsr()
    A.sum_duplicates()
    A = A.tocoo()
    return np.stack([A.row, A.col], axis=1)


def color_nodes(pairs: np.ndarray, n_nodes: int) -> np.ndarray:
    """Greedy colouring: nodes sharing a neighbour get different colours."""
    A = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                      shape=(n_nodes, n_nodes)).tocsr()
    A2 = (A @ A).tocsr()                    # distance-2 neighbourhood
    color = -np.ones(n_nodes, int)
    for i in range(n_nodes):
        nb = A2.indices[A2.indptr[i]:A2.indptr[i + 1]]
        used = set(color[nb][color[nb] >= 0].tolist())
        c = 0
        while c in used:
            c += 1
        color[i] = c
    return color


@dataclass
class SparseHessianPlan:
    pairs: np.ndarray       # (n_pairs, 2) coupled nodes
    color: np.ndarray       # (n_nodes,)
    dof: int                # unknowns per node

    @property
    def n_colors(self) -> int:
        return int(self.color.max()) + 1


def plan_sparse_hessian(elements, n_nodes: int, dof: int = 3) -> SparseHessianPlan:
    """Prepare the colouring once per mesh; unknowns are ordered node by node."""
    pairs = node_pairs(elements, n_nodes)
    return SparseHessianPlan(pairs, color_nodes(pairs, n_nodes), dof)


def sparse_hessian(energy, x, plan: SparseHessianPlan, args: tuple = ()) -> sp.csc_matrix:
    """The exact Hessian at ``x`` of ``energy(x, *args)`` as a SciPy sparse matrix
    (symmetrised)."""
    x = check_dtype(x)
    f = _hvp(energy)
    d, n_nodes = plan.dof, plan.color.size
    if x.size != d * n_nodes:
        raise ValueError(f"x has {x.size} unknowns, the plan expects {d * n_nodes}")
    cols = np.empty((plan.n_colors, d, x.size))
    for c in range(plan.n_colors):
        mask = (plan.color == c)
        for a in range(d):
            v = np.zeros((n_nodes, d))
            v[mask, a] = 1.0
            cols[c, a] = np.asarray(f(x, jnp.asarray(v.ravel()), *args))
    i, j = plan.pairs[:, 0], plan.pairs[:, 1]
    ci = plan.color[j]
    R, C, V = [], [], []
    for a in range(d):              # row coordinate
        for b in range(d):          # column coordinate
            R.append(d * i + a)
            C.append(d * j + b)
            V.append(cols[ci, b, d * i + a])
    H = sp.coo_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))),
                      shape=(x.size, x.size)).tocsc()
    return ((H + H.T) * 0.5).tocsc()


def _ldl_lu(H, sigma):
    """LU of H - sigma I with symmetric pivoting only, so diag(U) = diag(D)."""
    A = (H - sigma * sp.identity(H.shape[0], format="csc")).tocsc()
    lu = splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
              options=dict(SymmetricMode=True))
    if not np.array_equal(lu.perm_r, lu.perm_c):
        raise RuntimeError("the factorisation pivoted off the diagonal; inertia unavailable")
    return lu


def count_below(H, sigma: float = 0.0) -> int:
    """Exact number of eigenvalues of symmetric ``H`` below ``sigma`` (Sylvester)."""
    d = _ldl_lu(H, sigma).U.diagonal()
    if np.any(d == 0):
        raise RuntimeError(f"sigma = {sigma} is an eigenvalue (zero pivot)")
    return int(np.sum(d < 0))


def sparse_lowest_eigenvalues(H, k: int = 3, tol: float = 1e-10):
    """The ``k`` lowest eigenvalues of sparse symmetric ``H``, and the index.

    Shift-and-invert Lanczos about a shift sigma placed below every
    eigenvalue, which the inertia count confirms. Returns ``(w, V, index)``
    with ``index`` the exact number of negative eigenvalues.
    """
    index = count_below(H, 0.0)
    if k >= H.shape[0] - 1:                      # small: dense is exact and cheap
        w, V = np.linalg.eigh(H.toarray())
        return w[:k], V[:, :k], index
    scale = float(abs(H).sum(axis=1).max())      # bound on |eigenvalues|
    # Find a shift below all eigenvalues, starting close to zero.
    sigma = -1e-6 * scale
    while count_below(H, sigma) > 0:
        sigma *= 4.0
        if -sigma > 2 * scale:
            raise RuntimeError("no shift below the spectrum found")
    lu = _ldl_lu(H, sigma)
    op = LinearOperator(H.shape, matvec=lu.solve, dtype=np.float64)
    w, V = eigsh(H, k=k, sigma=sigma, which="LM", OPinv=op, tol=tol)
    order = np.argsort(w)
    return w[order], V[:, order], index


class _SuperLU:
    """CPU factorisation of a fixed sparsity pattern (SuperLU, symmetric pivoting)."""

    def __init__(self, indptr, indices, n):
        self.indptr, self.indices, self.n = indptr, indices, n

    def factor(self, values) -> int:
        A = sp.csr_matrix((np.asarray(values), self.indices, self.indptr), shape=(self.n, self.n))
        self.lu = _ldl_lu(A.tocsc(), 0.0)
        d = self.lu.U.diagonal()
        if np.any(d == 0):
            raise RuntimeError("zero pivot: the shift is an eigenvalue")
        return int(np.sum(d < 0))

    def solve(self, b):
        return self.lu.solve(np.asarray(b))


class _CuDSS:
    """GPU factorisation of a fixed sparsity pattern (cuDSS LDL^T through nvmath-python).

    The fill-reducing ordering is computed once; each new set of values is
    refactorised in place. The inertia is read from the factorisation and
    trusted only if no pivot was perturbed. CuPy only holds the buffers that
    cuDSS reads and writes; all arithmetic stays in JAX (CuPy array
    operations would need its run-time compiler).
    """

    def __init__(self, indptr, indices, n):
        import cupy as cp
        import cupyx.scipy.sparse as csp
        from nvmath.sparse import advanced as nva
        self.cp, self.nva, self.n = cp, nva, n
        self.A = csp.csr_matrix((cp.zeros(len(indices)), cp.asarray(indices), cp.asarray(indptr)),
                                shape=(n, n))
        self.b = cp.zeros(n)
        self.solver = None

    def _copy_in(self, dst, src):
        """Device-to-device copy of a JAX array into a CuPy buffer (a plain memcpy:
        no CuPy kernel, so no run-time compilation is needed), on the stream the
        solver uses, finished before cuDSS reads the buffer."""
        src = self.cp.from_dlpack(jnp.asarray(src, dst.dtype).block_until_ready())
        stream = self.cp.cuda.get_current_stream()
        dst.data.copy_from_device_async(src.data, dst.nbytes, stream=stream)
        stream.synchronize()

    def factor(self, values) -> int:
        self._copy_in(self.A.data, values)
        if self.solver is None:
            opts = self.nva.DirectSolverOptions(
                sparse_system_type=self.nva.DirectSolverMatrixType.SYMMETRIC)
            self.solver = self.nva.DirectSolver(self.A, self.b, options=opts)
            self.solver.plan()
        self.solver.factorize()
        info = self.solver.factorization_info
        if int(info.npivots) != 0:
            raise RuntimeError(f"cuDSS perturbed {int(info.npivots)} pivots; the inertia is not exact")
        pos, neg = (int(v) for v in info.inertia)
        if pos + neg != self.n:
            raise RuntimeError("zero pivot: the shift is an eigenvalue")
        return neg

    def solve(self, b):
        self._copy_in(self.b, b)
        x = self.solver.solve()
        self.cp.cuda.get_current_stream().synchronize()
        # Hand the result to JAX and copy it there (the solver reuses its buffer).
        return jnp.array(jax.dlpack.from_dlpack(x), copy=True)


def _cudss_available() -> bool:
    try:                                   # importable, not just installed
        import cupy
        from nvmath.sparse import advanced
        del cupy, advanced
    except Exception:
        return False
    return jax.default_backend() == "gpu"


class LowestModeConvergenceError(RuntimeError):
    """The single-vector iteration failed to confirm a converged lowest mode."""


class SparseHessian:
    """The exact sparse Hessian of ``energy``, assembled and factorised on the device.

    Built once per mesh from a :class:`SparseHessianPlan`. The Hessian at a
    point comes from one batched call of Hessian-vector products (one per
    colour and coordinate) and one gather, all on the device. On a GPU with
    CuPy and nvmath-python it is factorised by cuDSS (symmetric LDL^T); on a
    CPU by SciPy's SuperLU with symmetric pivoting. Both give the inertia,
    and so the stability index, exactly.

    ``backend`` is "cudss", "scipy" or None (cuDSS when available).
    """

    def __init__(self, energy, plan: SparseHessianPlan, backend: str | None = None):
        self.energy, self.plan = energy, plan
        d, nn = plan.dof, plan.color.size
        n = self.n = d * nn
        i, j = plan.pairs[:, 0], plan.pairs[:, 1]
        a = np.arange(d)
        R = np.broadcast_to(d * i[:, None, None] + a[None, :, None], (len(i), d, d)).ravel()
        C = np.broadcast_to(d * j[:, None, None] + a[None, None, :], (len(i), d, d)).ravel()
        key = R.astype(np.int64) * n + C
        order = np.argsort(key, kind="stable")
        key, R, C = key[order], R[order], C[order]
        self.indptr = np.searchsorted(R, np.arange(n + 1)).astype(np.int32)
        self.indices = C.astype(np.int32)
        tpos = np.searchsorted(key, C.astype(np.int64) * n + R)
        if not np.array_equal(key[tpos], C.astype(np.int64) * n + R):
            raise ValueError("the coupling pattern is not symmetric")
        gidx = (plan.color[C // d].astype(np.int64) * d + C % d) * n + R
        seeds = np.zeros((plan.n_colors, d, nn, d))
        for c in range(plan.n_colors):
            for k in range(d):
                seeds[c, k, plan.color == c, k] = 1.0
        seeds = jnp.asarray(seeds.reshape(plan.n_colors * d, n))
        gidx, tpos = jnp.asarray(gidx), jnp.asarray(tpos)
        rows, cols = jnp.asarray(R), jnp.asarray(self.indices)
        diag = jnp.asarray(np.where(R == C)[0])
        grad = jax.grad(energy)

        def values(x):
            HV = jax.vmap(lambda v: jax.jvp(grad, (x,), (v,))[1])(seeds)
            v = HV.ravel()[gidx]
            return 0.5 * (v + v[tpos])

        self._values = jax.jit(values)
        self._shift = jax.jit(lambda v, s: v.at[diag].add(-s))
        self._scale = jax.jit(lambda v: jnp.max(jax.ops.segment_sum(jnp.abs(v), rows, num_segments=n)))
        self._matvec = jax.jit(lambda v, X: jax.ops.segment_sum(
            v.reshape((-1,) + (1,) * (X.ndim - 1)) * X[cols], rows, num_segments=n))
        self._grad = jax.jit(grad)
        if backend is None:
            backend = "cudss" if _cudss_available() else "scipy"
        self.backend = backend
        self._solver = (_CuDSS if backend == "cudss" else _SuperLU)(self.indptr, self.indices, n)

    # -- the matrix ------------------------------------------------------
    def values(self, x):
        """CSR values of H(x) on the device (pattern: ``indptr``, ``indices``)."""
        return self._values(check_dtype(x))

    def matrix(self, x) -> sp.csr_matrix:
        """H(x) as a SciPy CSR matrix (copied to the host)."""
        return sp.csr_matrix((np.asarray(self.values(x)), self.indices, self.indptr),
                             shape=(self.n, self.n))

    def _factor(self, vals, sigma: float) -> int:
        return self._solver.factor(self._shift(vals, sigma) if sigma else vals)

    def _solve(self, b):
        return jnp.asarray(self._solver.solve(b))

    # -- what it is used for --------------------------------------------------
    def count_below(self, x, sigma: float = 0.0) -> int:
        """Exact number of eigenvalues of H(x) below ``sigma`` (Sylvester)."""
        return self._factor(self.values(x), sigma)

    def newton(self, x, *, gtol: float = 1e-8, max_steps: int = 20):
        """Newton steps x <- x - H^-1 g to the nearest stationary point (of any kind).

        Returns ``(x, grad_max, steps)``; raises ``RuntimeError`` if ``gtol``
        is not reached in ``max_steps``. Check the index of the result.
        """
        x = check_dtype(x)
        for k in range(max_steps + 1):
            g = self._grad(x)
            gmax = float(jnp.max(jnp.abs(g)))
            if gmax <= gtol:
                return np.asarray(x), gmax, k
            if k == max_steps:
                break
            self._factor(self.values(x), 0.0)
            x = x - self._solve(g)
        raise RuntimeError(f"Newton refinement did not reach gtol = {gtol} in {max_steps} steps "
                           f"(largest gradient component {gmax:.3g})")

    def _below_spectrum(self, vals, scale, sigma=None):
        """A shift below every eigenvalue, confirmed by the inertia (factorisation left at it)."""
        floor = -1.01 * scale                 # below every eigenvalue (|lambda| <= scale)
        sigma = -1e-6 * scale if sigma is None or sigma >= 0 else max(sigma, floor)
        while self._factor(vals, sigma) > 0:
            if sigma <= floor:
                raise RuntimeError("no shift below the spectrum found (inconsistent inertia)")
            sigma = max(4.0 * sigma, floor)
        return sigma

    def lowest(self, x, k: int = 3, *, tol: float = 1e-10, max_iter: int = 500, seed: int = 0):
        """The ``k`` lowest eigenvalues and eigenvectors of H(x), and the exact index.

        Shift-and-invert subspace iteration with Rayleigh-Ritz and locking:
        the shift starts below the spectrum and, each time the lowest
        unconverged pair converges and is locked, moves up to just below the
        next one; the inertia confirms every shift (exactly the locked
        eigenvalues lie below it), so no eigenvalue is skipped. The block,
        wider than the pairs still sought, resolves the nearly equal pairs of
        a shell's softest modes. Returns ``(w, V, index)``; a pair is
        converged when |H v - w v| <= ``tol`` x (bound on |H|).
        """
        vals = self.values(x)
        index = self._factor(vals, 0.0)
        scale = float(self._scale(vals))
        n = self.n
        if n <= 3 * (k + 4):                                # tiny: dense is exact
            w, V = np.linalg.eigh(self.matrix(x).toarray())
            return w[:k], V[:, :k], index
        sigma = self._below_spectrum(vals, scale)
        rng = np.random.default_rng(seed)
        Lw, LV = [], jnp.zeros((n, 0))                      # locked pairs
        X = jnp.asarray(rng.standard_normal((n, k + 4)))
        res = np.inf
        for it in range(max_iter):
            p = X.shape[1]
            Y = jnp.stack([self._solve(X[:, c]) for c in range(p)], axis=1)
            Y = Y - LV @ (LV.T @ Y)
            Q, _ = jnp.linalg.qr(Y)
            Q = Q - LV @ (LV.T @ Q)
            Q, _ = jnp.linalg.qr(Q)
            HQ = self._matvec(vals, Q)
            T = Q.T @ HQ
            w, U = jnp.linalg.eigh(0.5 * (T + T.T))
            X, HX = Q @ U, HQ @ U
            r = np.asarray(jnp.linalg.norm(HX - X * w, axis=0))
            wn = np.asarray(w)
            need = k - len(Lw)
            conv = 0
            while conv < need and r[conv] <= tol * scale:
                conv += 1
            if conv:
                Lw += wn[:conv].tolist()
                LV = jnp.concatenate([LV, X[:, :conv]], axis=1)
                X = X[:, conv:]
                wn, r = wn[conv:], r[conv:]
                if len(Lw) >= k:
                    break
            res = r[0]
            # Shift: just below the lowest unconverged Ritz value, still above the
            # locked eigenvalues; accept it only if the inertia says exactly that.
            gap = max(wn[1] - wn[0], 1e-3 * abs(wn[0]), 1e-12 * scale)
            trial = wn[0] - 0.25 * gap
            if it >= 1 and trial - sigma > 0.5 * (wn[0] - sigma):     # a worthwhile move
                if self._factor(vals, trial) == len(Lw):
                    sigma = trial
                else:
                    self._factor(vals, sigma)
        else:
            raise RuntimeError(f"lowest eigenvalues did not converge (residual {res:.3g})")
        order = np.argsort(Lw)
        return np.asarray(Lw)[order][:k], np.asarray(LV)[:, order][:, :k], index

    def lowest_mode(self, x, v0=None, sigma=None, *, tol: float = 1e-8, max_iter: int = 200,
                    require_converged: bool = True):
        """The lowest eigenpair by inverse iteration from ``v0`` (for following a mode).

        ``sigma`` is a guess of a shift just below the lowest eigenvalue (as
        returned by the previous call); it is lowered until the inertia
        confirms it. During the iteration the shift moves up to just below
        lam - 2 r (Rayleigh quotient lam, residual r), again only if the
        inertia confirms that no eigenvalue lies below it, so convergence is
        fast even for close eigenvalues. A converged pair is accepted only if
        the inertia shows no eigenvalue below it (a start vector without a
        component along the lowest mode would otherwise give a higher one);
        if one lies below, the iteration restarts once from a random vector.
        Converged when |H v - lam v| <= ``tol`` x (bound on |H|) and the
        check is passed; otherwise raises ``RuntimeError`` unless
        ``require_converged`` is False (a climb only needs a direction).
        Returns ``(lam, v, sigma)``: v of unit length, lam its Rayleigh
        quotient, and sigma the last shift that the inertia confirmed to lie
        below every eigenvalue. Unconverged, v is the last iterate if it
        passed the check; if the check failed on both attempts, v is the
        iterate of the two with the lower Rayleigh quotient, which need not
        be the lowest mode (it can be a mixture of modes close to it).
        """
        vals = self.values(x)
        scale = float(self._scale(vals))
        rng = np.random.default_rng(0)
        v = jnp.asarray(v0) if v0 is not None else jnp.asarray(rng.standard_normal(self.n))
        best = None
        for attempt in range(2):
            sigma = self._below_spectrum(vals, scale, sigma)
            v = v / jnp.linalg.norm(v)
            res, converged = np.inf, False
            for it in range(max_iter):
                v = self._solve(v)
                v = v / jnp.linalg.norm(v)
                Hv = self._matvec(vals, v)
                lam = float(jnp.dot(v, Hv))
                res = float(jnp.linalg.norm(Hv - lam * v))
                if res <= tol * scale:
                    converged = True
                    break
                if it % 3 == 2:
                    trial = lam - 2.0 * res
                    if sigma < trial and self._factor(vals, trial) == 0:
                        sigma = trial
                    else:
                        self._factor(vals, sigma)
            # Is it the lowest? No eigenvalue may lie below lam - 2 r.
            if self._factor(vals, lam - 2.0 * res - 1e-12 * scale) == 0:
                break
            if best is None or lam < best[0]:
                best = (lam, v, res)
            converged = False
            if attempt == 0:
                v, sigma = jnp.asarray(rng.standard_normal(self.n)), None
        else:          # not confirmed on either attempt: keep the better iterate and the confirmed shift
            lam, v, res = best
        if not converged and require_converged:
            raise LowestModeConvergenceError(f"lowest mode did not converge in {max_iter} iterations "
                               f"(residual {res:.3g}, tolerance {tol * scale:.3g})")
        return lam, np.asarray(v), sigma


@lru_cache(maxsize=None)
def _jit_grad(energy):
    return jax.jit(jax.grad(energy))


def newton_refine(energy, x, plan, *, args: tuple = (), gtol: float = 1e-8,
                  max_steps: int = 20):
    """Newton steps x <- x - H^-1 g with the exact sparse Hessian.

    Converges quadratically to the nearest stationary point of any kind, so
    start close (e.g. after :func:`reconfig.jax.climb`) and check the index of
    the result. ``args`` are passed as ``energy(x, *args)`` (see
    :func:`reconfig.jax.minimize`). Returns ``(x, grad_max, steps)``; raises
    ``RuntimeError`` if ``gtol`` is not reached in ``max_steps``.
    """
    if isinstance(plan, SparseHessian):
        if args:
            raise ValueError("a SparseHessian has a fixed energy; pass a plan to use args")
        return plan.newton(x, gtol=gtol, max_steps=max_steps)
    grad = _jit_grad(energy)
    x = np.asarray(check_dtype(x))
    for k in range(max_steps + 1):
        g = np.asarray(grad(jnp.asarray(x), *args))
        gmax = float(np.max(np.abs(g)))
        if gmax <= gtol:
            return x, gmax, k
        if k == max_steps:
            break
        H = sparse_hessian(energy, x, plan, args)
        # Symmetric pivoting keeps the fill-reducing order; SuperLU's default
        # partial pivoting multiplied the fill and took minutes per step here.
        x = x - _ldl_lu(H, 0.0).solve(g)
    raise RuntimeError(f"Newton refinement did not reach gtol = {gtol} in {max_steps} steps "
                       f"(largest gradient component {gmax:.3g})")
