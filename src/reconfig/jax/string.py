"""The string method and the downhill path, for large JAX models.

The simplified string method (E, Ren and Vanden-Eijnden 2007) keeps a chain
of images between two states. Each iteration lets every image relax downhill
for a few steps, then respaces the images evenly along the piecewise-linear
path through them. The respacing removes the motion along the path, so the
images settle on the minimum-energy path instead of sliding into the end
states. The highest image then climbs to the saddle (:func:`climb`), and
sliding downhill from either side of the saddle traces the path
(:func:`descent`).

As in Panter et al. (2019), the images relax with L-BFGS (a fixed number of
capped steps), rather than with the explicit Euler steps of the original
method.

References: W. E, W. Ren, E. Vanden-Eijnden, J. Chem. Phys. 126, 164103
(2007); J. R. Panter, J. Chen, T. Zhang, H. Kusumaatmaja, Commun. Phys. 2,
151 (2019).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

import jax
import jax.numpy as jnp

from .lbfgs import (CONVERGED, MAX_ITER, _continuing_minimizer, check_dtype, empty_history,
                    minimize_batch)


def reparameterize(images: np.ndarray) -> np.ndarray:
    """Respace images evenly by arc length along their piecewise-linear path."""
    P = np.asarray(images, float)
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    if s[-1] == 0.0:
        raise ValueError("the path has zero length")
    t = np.linspace(0.0, s[-1], len(P))
    j = np.clip(np.searchsorted(s, t, side="right") - 1, 0, len(P) - 2)
    w = ((t - s[j]) / np.where(seg[j] > 0, seg[j], 1.0))[:, None]
    out = (1 - w) * P[j] + w * P[j + 1]
    out[0], out[-1] = P[0], P[-1]
    return out


def panter_schedule(step: int) -> float:
    """Step cap of the authors' code for string iteration ``step`` (1-based)."""
    return 0.25 if step < 5 else 0.025 if step < 10 else 0.0025 if step < 20 else 0.00025


@dataclass
class StringResult:
    images: np.ndarray            # (n_images, n), end states included
    energies: np.ndarray
    max_energy_history: list = field(default_factory=list)

    @property
    def highest(self) -> int:
        return int(np.argmax(self.energies))

    def tangent(self, i: int | None = None) -> np.ndarray:
        """Unit tangent at image ``i`` (default: the highest), forward difference."""
        i = self.highest if i is None else i
        j = min(i + 1, len(self.images) - 1)
        t = self.images[j] - self.images[j - 1]
        return t / np.linalg.norm(t)


def string_method(energy: Callable, x_a, x_b, *, n_images: int = 10, n_steps: int = 20,
                  relax_iter: int = 100, max_step: Callable[[int], float] = panter_schedule,
                  history: int = 10, initial=None) -> StringResult:
    """Simplified string method between states ``x_a`` and ``x_b``.

    The images start on the straight line (or at ``initial``). Each of the
    ``n_steps`` iterations relaxes every image, end states included, by
    ``relax_iter`` L-BFGS steps capped at ``max_step(step)`` and then respaces
    them. The default cap shrinks from 0.25 to 0.00025 as in the authors'
    code; set it for the length scale of your model. Check convergence in
    ``max_energy_history``: the highest energy should settle.
    """
    xa, xb = np.asarray(x_a, float), np.asarray(x_b, float)
    if initial is None:
        t = np.linspace(0.0, 1.0, n_images)[:, None]
        images = (1 - t) * xa + t * xb
    else:
        images = np.asarray(initial, float)
    E = jax.jit(jax.vmap(energy))
    hist = []
    for step in range(1, n_steps + 1):
        res = minimize_batch(energy, jnp.asarray(images), gtol=0.0,
                             max_step=max_step(step), max_iter=relax_iter, history=history)
        images = reparameterize(np.stack([r.x for r in res]))
        hist.append(float(np.max(np.asarray(E(jnp.asarray(images))))))
    return StringResult(images, np.asarray(E(jnp.asarray(images))), hist)


@dataclass
class DescentResult:
    points: np.ndarray            # (n_points, n), from the start to the end
    energies: np.ndarray
    end_converged: bool


def descent(energy: Callable, x0, *, max_step: float = 0.025, chunk: int = 50,
            gtol: float = 1e-8, max_chunks: int = 2000, history: int = 1) -> DescentResult:
    """Slide downhill from ``x0`` and record the path every ``chunk`` steps.

    The path follows L-BFGS steps capped at ``max_step`` (with a short
    ``history`` it stays close to steepest descent, as in the authors' code).
    Started a small kick off a saddle along its negative mode, it traces one
    half of the minimum-energy path and ends in the connected minimum.
    """
    run = _continuing_minimizer(energy, history)
    x = check_dtype(x0)
    hist = empty_history(history, x.size)
    pts, Es = [x], [jax.jit(energy)(x)]
    converged = False
    for _ in range(max_chunks):
        # One continuous L-BFGS run, recorded every chunk: the history carries
        # over. The state stays on the device; only the status comes back.
        (x, E, _, _, status), hist = run(x, hist, chunk, gtol, max_step)
        pts.append(x)
        Es.append(E)
        status = int(status)
        if status == CONVERGED:
            converged = True
            break
        if status != MAX_ITER:
            break
    return DescentResult(np.asarray(jnp.stack(pts)), np.asarray(jnp.stack(Es)), converged)
