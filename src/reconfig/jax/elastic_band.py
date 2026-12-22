"""The nudged elastic band with a climbing image, for large JAX models.

A chain of images joins two fixed end states. Each movable image feels the
energy force perpendicular to the path and a spring force along it,

    F_i = -(g_i - (g_i . tau_i) tau_i) + k (|R_i+1 - R_i| - |R_i - R_i-1|) tau_i,

with g_i the energy gradient and tau_i the unit tangent. Once the forces are
small, the highest image climbs: its force becomes -g_i + 2 (g_i . tau_i) tau_i
(uphill along the path, downhill across it), and it converges to the
transition state. All images relax together by FIRE (velocity Verlet with
velocity mixing and an adaptive time step), compiled as one loop on the device.

Tangents: ``"improved"``, the upwind tangent of Henkelman and Jonsson (2000)
(towards the higher neighbour, energy-weighted at extrema), or ``"bisector"``,
the normalised sum of the two unit segment vectors (Wan et al. 2024, Eq. 2.8).

The spring force has the restoring sign of Henkelman and Jonsson: an image
closer to its lower neighbour is pushed towards its upper one. (The authors'
MATLAB code, solving F = 0 with a root finder, uses the opposite sign, which
gives the same solution there; in a relaxation that sign is not restoring: an
image nearer one neighbour is pushed further towards it, so the spacing becomes
uneven.)

References: G. Henkelman, B. P. Uberuaga, H. Jonsson, J. Chem. Phys. 113, 9901
(2000) (climbing image); G. Henkelman, H. Jonsson, J. Chem. Phys. 113, 9978
(2000) (improved tangent); E. Bitzek, P. Koskinen, F. Gahler, M. Moseler,
P. Gumbsch, Phys. Rev. Lett. 97, 170201 (2006) (FIRE).
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Callable

import numpy as np

import jax
import jax.numpy as jnp
from jax import lax

from .lbfgs import check_dtype

RUNNING, CONVERGED, MAX_ITER, DIVERGED = range(4)
MESSAGES = {RUNNING: "running", CONVERGED: "converged: largest force component below ftol with the image climbing",
            MAX_ITER: "stopped at max_iter before convergence",
            DIVERGED: "an image reached a configuration with infinite energy"}


@dataclass
class NebResult:
    images: np.ndarray       # (N, n), end states included
    energies: np.ndarray
    iterations: int
    converged: bool
    max_force: float         # largest force component on a movable image
    climbing: int            # index of the climbing image (-1 if none)
    climb_started: int       # iteration at which the climb started (-1 if never)
    message: str

    @property
    def saddle(self) -> np.ndarray:
        return self.images[int(np.argmax(self.energies))]


def _tangents(R, E, kind):
    """Unit tangents at the movable images 1..N-2 of the chain R (N, n) with energies E (N,)."""
    tp = R[2:] - R[1:-1]
    tm = R[1:-1] - R[:-2]
    if kind == "bisector":
        t = tp / jnp.linalg.norm(tp, axis=1, keepdims=True) + tm / jnp.linalg.norm(tm, axis=1, keepdims=True)
    else:
        Ep, E0, Em = E[2:], E[1:-1], E[:-2]
        up = (Ep > E0) & (E0 > Em)
        down = (Ep < E0) & (E0 < Em)
        dmax = jnp.maximum(jnp.abs(Ep - E0), jnp.abs(Em - E0))
        dmin = jnp.minimum(jnp.abs(Ep - E0), jnp.abs(Em - E0))
        mixed = jnp.where((Ep > Em)[:, None], tp * dmax[:, None] + tm * dmin[:, None],
                          tp * dmin[:, None] + tm * dmax[:, None])
        mixed = jnp.where((dmax > 0)[:, None], mixed, tp + tm)     # three equal energies
        t = jnp.where(up[:, None], tp, jnp.where(down[:, None], tm, mixed))
    return t / jnp.linalg.norm(t, axis=1, keepdims=True)


@lru_cache(maxsize=None)
def _neb_loop(energy: Callable, tangent: str, climb: bool):
    vg = jax.vmap(jax.value_and_grad(energy))

    def forces(R, E, G, ci, k):
        tau = _tangents(R, E, tangent)
        gt = jnp.sum(G * tau, axis=1, keepdims=True)
        tp = jnp.linalg.norm(R[2:] - R[1:-1], axis=1, keepdims=True)
        tm = jnp.linalg.norm(R[1:-1] - R[:-2], axis=1, keepdims=True)
        F = -(G - gt * tau) + k * (tp - tm) * tau
        Fc = -G + 2.0 * gt * tau
        idx = jnp.arange(1, R.shape[0] - 1)[:, None]
        return jnp.where(idx == ci, Fc, F)

    def run(R0, k, ftol, climb_after, dt0, dt_max, max_move, max_iter):
        Ea, Eb = energy(R0[0]), energy(R0[-1])
        N_min, f_inc, f_dec, a_start, f_a = 5, 1.1, 0.5, 0.1, 0.99

        def evaluate(Rm):
            Em, G = vg(Rm)
            return Em, G

        Em0, G0 = evaluate(R0[1:-1])
        st0 = dict(R=R0, Em=Em0, G=G0, V=jnp.zeros_like(R0[1:-1]), dt=jnp.asarray(dt0, R0.dtype),
                   a=jnp.asarray(a_start, R0.dtype), npos=jnp.int32(0), it=jnp.int32(0),
                   ci=jnp.int32(-1), started=jnp.int32(-1), fmax=jnp.asarray(jnp.inf, R0.dtype),
                   status=jnp.int32(RUNNING))

        def body(st):
            R, Em, G = st["R"], st["Em"], st["G"]
            E = jnp.concatenate([Ea[None], Em, Eb[None]])
            highest = jnp.argmax(Em).astype(jnp.int32) + 1
            ci = jnp.where(st["ci"] >= 0, highest, st["ci"])        # climbing image: the highest, once started
            F = forces(R, E, G, ci, k)
            fmax = jnp.max(jnp.abs(F))
            start = climb & (st["ci"] < 0) & (fmax < climb_after)
            ci = jnp.where(start, highest, ci)
            F = jnp.where(start, forces(R, E, G, ci, k), F)
            V = jnp.where(start, 0.0, st["V"])
            done = (fmax < ftol) & ((ci >= 0) | (not climb)) & ~start
            # FIRE
            P = jnp.sum(F * V)
            Fn, Vn = jnp.linalg.norm(F), jnp.linalg.norm(V)
            mix = (1 - st["a"]) * V + st["a"] * Vn * F / jnp.maximum(Fn, 1e-300)
            V = jnp.where(P > 0, mix, 0.0)
            npos = jnp.where(P > 0, st["npos"] + 1, 0).astype(jnp.int32)
            dt = jnp.where(P > 0, jnp.where(npos > N_min, jnp.minimum(st["dt"] * f_inc, dt_max), st["dt"]),
                           st["dt"] * f_dec)
            a = jnp.where(P > 0, jnp.where(npos > N_min, st["a"] * f_a, st["a"]), a_start)
            V = V + dt * F
            step = dt * V
            norms = jnp.linalg.norm(step, axis=1, keepdims=True)
            step = step * jnp.minimum(1.0, max_move / jnp.maximum(norms, 1e-300))
            Rn = R.at[1:-1].add(jnp.where(done, 0.0, step))
            Emn, Gn = evaluate(Rn[1:-1])
            bad = ~jnp.all(jnp.isfinite(Emn))
            it = st["it"] + 1
            status = jnp.where(done, CONVERGED, jnp.where(bad, DIVERGED,
                                                          jnp.where(it >= max_iter, MAX_ITER, RUNNING)))
            status = status.astype(jnp.int32)
            keep = done | bad
            return dict(R=jnp.where(keep, R, Rn), Em=jnp.where(keep, Em, Emn), G=jnp.where(keep, G, Gn),
                        V=V, dt=dt, a=a, npos=npos, it=it, ci=ci,
                        started=jnp.where(start, it, st["started"]), fmax=fmax, status=status)

        st = lax.while_loop(lambda s: s["status"] == RUNNING, body, st0)
        E = jnp.concatenate([Ea[None], st["Em"], Eb[None]])
        return st["R"], E, st["it"], st["status"], st["fmax"], st["ci"], st["started"]

    return jax.jit(run)


def neb(energy: Callable, images, *, k: float = 1e-5, climb: bool = True, tangent: str = "improved",
        ftol: float = 1e-7, climb_after: float | None = None, dt: float = 0.05, dt_max: float = 0.3,
        max_move: float = 0.1, max_iter: int = 200_000) -> NebResult:
    """Relax a chain of ``images`` (N, n), end states first and last and fixed, to the
    minimum-energy path; with ``climb`` the highest image then climbs to the saddle.

    ``k``: spring constant (energy per length squared). ``ftol``: convergence on the
    largest force component of any movable image (energy per length). The climb
    starts when that falls below ``climb_after`` (default 100 ftol). FIRE with time
    step ``dt`` up to ``dt_max`` (unit mass per coordinate: keep dt_max below
    2 / sqrt(largest Hessian eigenvalue)); no image moves more than ``max_move``
    per step. Verify the climbing image (Newton, index) before calling it a
    transition state.
    """
    if tangent not in ("improved", "bisector"):
        raise ValueError("tangent must be 'improved' or 'bisector'")
    R = check_dtype(images)
    if R.ndim != 2 or R.shape[0] < 3:
        raise ValueError("need at least three images (two end states and one movable image)")
    seg = np.linalg.norm(np.diff(np.asarray(R), axis=0), axis=1)
    if np.any(seg <= 1e-12 * max(seg.sum(), 1e-300)):
        raise ValueError("two neighbouring images coincide; the tangent is undefined")
    run = _neb_loop(energy, tangent, bool(climb))
    ca = 100 * ftol if climb_after is None else climb_after
    Rf, E, it, status, fmax, ci, started = run(R, k, ftol, ca, dt, dt_max, max_move, max_iter)
    status = int(status)
    return NebResult(np.asarray(Rf), np.asarray(E), int(it), status == CONVERGED, float(fmax), int(ci),
                     int(started), MESSAGES[status])


def interpolate(xa, xb, n: int) -> np.ndarray:
    """``n`` images on the straight line from ``xa`` to ``xb`` (end states included)."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) * np.asarray(xa, float) + t * np.asarray(xb, float)
