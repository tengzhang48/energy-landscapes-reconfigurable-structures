"""L-BFGS minimisation, compiled with JAX.

A whole minimisation runs as one ``lax.while_loop`` on the device. Every step
is capped at ``max_step`` (a length in the units of ``x``): a large step can
otherwise jump into a different energy well, which matters when wells are
close together, as for a buckled shell.

The loop never fails silently. A step must lower the energy (Armijo
condition); if no step along the L-BFGS direction does, the history is
cleared and the next step is steepest descent; if that fails too, the loop
stops and says so.

References: J. Nocedal, Math. Comp. 35, 773 (1980); D. C. Liu, J. Nocedal,
Math. Program. 45, 503 (1989).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

RUNNING, CONVERGED, MAX_ITER, LINE_SEARCH_FAILED, DIVERGED = range(5)
MESSAGES = {
    RUNNING: "running",
    CONVERGED: "converged: largest gradient component below gtol",
    MAX_ITER: "stopped at max_iter before convergence",
    LINE_SEARCH_FAILED: "no downhill step found along the steepest descent direction",
    DIVERGED: "diverged",
}


@dataclass
class MinimizeResult:
    x: np.ndarray
    energy: float
    grad_max: float       # largest |dE/dx_i|
    grad_rms: float
    iterations: int
    status: int

    @property
    def converged(self) -> bool:
        return self.status == CONVERGED

    @property
    def message(self) -> str:
        return MESSAGES[self.status]


def empty_history(history: int, n: int, dtype=jnp.float64):
    """An empty L-BFGS history: B = [S; Y] (2 history x n, ring buffers of the
    steps s and gradient changes y), rho = 1/(s.y) (0 marks an empty slot),
    and the slot of the newest pair."""
    return jnp.zeros((2 * history, n), dtype), jnp.zeros(history, dtype), jnp.int32(0)


def _direction(g, hist):
    """The L-BFGS direction -H g in compact form.

    H = gamma I + [S, gamma Y] M [S^T; gamma Y^T], with M built from
    S^T Y and Y^T Y (Byrd, Nocedal and Schnabel, Math. Program. 63, 129, 1994).
    It equals the two-loop recursion, but costs a few matrix-vector products
    instead of 4 x history small vector operations; on a GPU each small
    operation is a separate kernel launch, which made the two-loop the main
    cost of a step.
    """
    B, rho, head = hist
    m = rho.shape[0]
    order = (head + 1 + jnp.arange(m)) % m            # slots, oldest to newest
    valid = (rho[order] != 0).astype(g.dtype)          # empty slots are the oldest
    Bg = B @ g
    a = Bg[:m][order] * valid                          # S^T g
    yg = Bg[m:][order] * valid                         # Y^T g
    G = B @ B.T
    vv = valid[:, None] * valid[None, :]
    SY = G[:m, m:][order][:, order] * vv
    YY = G[m:, m:][order][:, order] * vv
    sy_new, yy_new = SY[-1, -1], YY[-1, -1]
    gamma = jnp.where(valid[-1] > 0, sy_new / jnp.where(yy_new > 0, yy_new, 1.0), 1.0)
    R = jnp.triu(SY) + jnp.diag(1.0 - valid)           # unit pivot for empty slots
    D = jnp.diag(jnp.diag(SY))
    c = jax.scipy.linalg.solve_triangular(R, a, lower=False)
    t = jax.scipy.linalg.solve_triangular(R.T, (D + gamma * YY) @ c - gamma * yg, lower=True)
    w = jnp.zeros(2 * m, g.dtype).at[order].set(t * valid).at[m + order].set(-gamma * c * valid)
    return -(gamma * g + w @ B)


def _push(hist, s, y, ok):
    """Store the pair (s, y) as the newest if ``ok`` (overwrites the oldest slot)."""
    B, rho, head = hist
    m = rho.shape[0]
    h = jnp.where(ok, (head + 1) % m, head)
    sy = jnp.dot(s, y)
    B = B.at[h].set(jnp.where(ok, s, B[h])).at[m + h].set(jnp.where(ok, y, B[m + h]))
    rho = rho.at[h].set(jnp.where(ok, 1.0 / jnp.where(sy != 0, sy, 1.0), rho[h]))
    return B, rho, h


def _has_history(hist):
    return hist[1][hist[2]] != 0


def _clear(hist, flag):
    """Empty the history where ``flag`` (stale vectors stay, marked empty)."""
    return hist[0], jnp.where(flag, 0.0, hist[1]), hist[2]


def lbfgs_loop(vg, x0, max_iter, gtol, max_step, history, ls_max=30, c1=1e-4, hist0=None,
               return_history=False):
    """Traceable L-BFGS loop on ``vg: x -> (f, grad)``; returns x, f, grad, k, status.

    Used inside compiled functions: for energies here, and for the Rayleigh
    quotient in :mod:`reconfig.jax.modes`. One pass of the loop evaluates one
    trial point: the line search is part of the main loop (a rejected trial
    is retried with half the step on the next pass), so that on a GPU each
    pass waits for the host only once.
    """
    E0, g0 = vg(x0)
    dt = x0.dtype
    hist0 = empty_history(history, x0.size, dt) if hist0 is None else hist0
    st0 = dict(x=x0, E=E0, g=g0, hist=hist0,
               p=jnp.zeros_like(x0), alpha=jnp.asarray(1.0, dt), trial=jnp.int32(0),
               steepest=jnp.asarray(False), k=jnp.int32(0),
               status=jnp.where(jnp.max(jnp.abs(g0)) <= gtol, CONVERGED,
                                jnp.where(max_iter <= 0, MAX_ITER, RUNNING)))

    def body(st):
        x, E, g, hist = st["x"], st["E"], st["g"], st["hist"]
        retry = st["trial"] > 0
        # A new direction, unless this pass retries the last one with half the step.
        pn = _direction(g, hist)
        good = jnp.all(jnp.isfinite(pn)) & (jnp.dot(g, pn) < 0) & _has_history(hist)
        pn = jnp.where(good, pn, -g)
        pn = pn * jnp.minimum(1.0, max_step / jnp.linalg.norm(pn))
        p = jnp.where(retry, st["p"], pn)
        alpha = jnp.where(retry, 0.5 * st["alpha"], 1.0)
        steepest = jnp.where(retry, st["steepest"], ~good)
        gp = jnp.dot(g, p)
        # Energy differences below this are rounding noise.
        floor = 64 * jnp.finfo(dt).eps * jnp.abs(E)
        Et, gt = vg(x + alpha * p)
        armijo = Et <= E + c1 * alpha * gp
        # Near convergence the energy change is below rounding; then accept
        # a step that does not raise E beyond noise and lowers |g|.
        noise = (Et <= E + floor) & (jnp.linalg.norm(gt) < jnp.linalg.norm(g))
        acc = jnp.isfinite(Et) & (armijo | noise)
        trial = jnp.where(acc, 0, st["trial"] + 1)
        failed = trial >= ls_max                  # no acceptable step along p
        xn = jnp.where(acc, x + alpha * p, x)
        En = jnp.where(acc, Et, E)
        gn = jnp.where(acc, gt, g)
        s, y = xn - x, gn - g
        ok = acc & (jnp.dot(s, y) > 1e-10 * jnp.linalg.norm(s) * jnp.linalg.norm(y))
        hist = _push(hist, s, y, ok)
        # A failed line search clears the history, so the next step is steepest descent.
        hist = _clear(hist, failed)
        k = st["k"] + jnp.where(acc | failed, 1, 0)
        status = jnp.where(acc & (jnp.max(jnp.abs(gn)) <= gtol), CONVERGED,
                 jnp.where(failed & steepest, LINE_SEARCH_FAILED,
                 jnp.where(k >= max_iter, MAX_ITER, RUNNING)))
        return dict(x=xn, E=En, g=gn, hist=hist, p=p, alpha=alpha,
                    trial=jnp.where(failed, 0, trial), steepest=steepest, k=k, status=status)

    st = lax.while_loop(lambda st: st["status"] == RUNNING, body, st0)
    out = st["x"], st["E"], st["g"], st["k"], st["status"]
    return (out, st["hist"]) if return_history else out


@lru_cache(maxsize=None)
def _continuing_minimizer(energy: Callable, history: int):
    """Like :func:`_minimizer`, but takes and returns the L-BFGS history, so a
    minimisation can be run in pieces (e.g. to record a path) without restarting."""
    vg = jax.value_and_grad(energy)

    def run(x0, hist0, max_iter, gtol, max_step):
        return lbfgs_loop(vg, x0, max_iter, gtol, max_step, history, hist0=hist0,
                          return_history=True)

    return jax.jit(run)


@lru_cache(maxsize=None)
def _minimizer(energy: Callable, history: int):
    def run(x0, args, max_iter, gtol, max_step):
        vg = jax.value_and_grad(lambda x: energy(x, *args))
        return lbfgs_loop(vg, x0, max_iter, gtol, max_step, history)

    return jax.jit(run), jax.jit(jax.vmap(run, in_axes=(0, None, None, None, None)))


def check_dtype(x):
    x = jnp.asarray(x)
    if x.dtype != jnp.float64:
        raise TypeError("x must be float64; import reconfig.jax before creating JAX arrays")
    return x


def make_result(x, E, g, k, status) -> MinimizeResult:
    g = np.asarray(g)
    return MinimizeResult(np.asarray(x), float(E), float(np.max(np.abs(g))),
                          float(np.sqrt(np.mean(g ** 2))), int(k), int(status))


def minimize(energy: Callable, x0, *, args: tuple = (), gtol: float = 1e-8,
             max_step: float = 0.25, max_iter: int = 100_000,
             history: int = 10) -> MinimizeResult:
    """Relax ``x0`` downhill with L-BFGS until every |dE/dx_i| <= ``gtol``.

    ``energy`` maps a 1D float64 JAX array to a scalar; pass the same function
    object on every call so the compiled loop is reused. Parameters that change
    between calls (a load, a prescribed displacement) go in ``args``, as
    ``energy(x, *args)``: they are inputs of the compiled loop, so changing
    them does not recompile, whereas a new closure per value would. ``gtol`` is in units
    of energy per unit of ``x``, so set it for your model's scale. Steps are
    capped at length ``max_step``. The result reports why it stopped and
    never raises: use :func:`find_minimum` for a converged minimum or an error.

    With ``max_iter`` small this is a partial relaxation, as the string method
    uses.
    """
    run, _ = _minimizer(energy, history)
    return make_result(*run(check_dtype(x0), tuple(args), max_iter, gtol, max_step))


def minimize_batch(energy: Callable, X0, *, args: tuple = (), gtol: float = 1e-8,
                   max_step: float = 0.25, max_iter: int = 100,
                   history: int = 10) -> list[MinimizeResult]:
    """:func:`minimize` applied to each row of ``X0`` at once (vectorised);
    ``args`` are shared by all rows."""
    _, runb = _minimizer(energy, history)
    out = runb(check_dtype(X0), tuple(args), max_iter, gtol, max_step)
    return [make_result(*(o[i] for o in out)) for i in range(X0.shape[0])]


def find_minimum(energy: Callable, x0, **kw) -> MinimizeResult:
    """:func:`minimize`, raising ``RuntimeError`` unless it converged."""
    r = minimize(energy, x0, **kw)
    if not r.converged:
        raise RuntimeError(f"minimization failed after {r.iterations} iterations: {r.message} "
                           f"(largest gradient component {r.grad_max:.3g})")
    return r
