"""The simplified string method, for small models.

A chain of images joins two states. Each iteration has two steps:

1. every image moves downhill along the full potential force for one time
   step (forward Euler): x_i <- x_i - dt grad E(x_i);
2. the images are respaced evenly by arc length along the piecewise-linear
   path through them.

Step 2 removes the motion along the path, so the images settle on the
minimum energy path instead of sliding into the end states. There are no
springs and no tangents. The end images move too; started at two minima,
they stay there. The string has converged when it stops moving: the largest
image displacement per unit time falls below ``rtol`` times the largest
gradient on the starting string.

The highest image approximates the transition state. Refine it with
:func:`reconfig.refine_saddle` and check its index: a coarse string can put
the highest image nearer another stationary point.

For large JAX models see :func:`reconfig.jax.string_method`.

Reference: W. E, W. Ren, E. Vanden-Eijnden, J. Chem. Phys. 126, 164103
(2007), doi:10.1063/1.2720838.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .landscape import Landscape
from .path import resample


@dataclass
class StringResult:
    images: np.ndarray           # (n_images, n), end images included
    energies: np.ndarray
    iterations: int
    converged: bool
    velocity: float              # largest image displacement per unit time in the last iteration
    message: str = ""
    max_energy_history: list = field(default_factory=list)

    @property
    def highest(self) -> int:
        return int(np.argmax(self.energies))

    @property
    def saddle_guess(self) -> np.ndarray:
        return self.images[self.highest]


def string_method(landscape: Landscape, x_a, x_b, n_images: int = 11, dt: float | None = None,
                  rtol: float = 1e-6, max_iter: int = 20_000, initial=None,
                  dt_safety: float = 0.5) -> StringResult:
    """Simplified string method between ``x_a`` and ``x_b``.

    Parameters
    ----------
    n_images : number of images, end images included.
    dt : time step of the forward-Euler descent. If omitted, it is
        ``dt_safety / lambda_max`` with lambda_max the largest Hessian
        eigenvalue at the two end images (forward Euler is stable for
        dt < 2 / lambda_max near a minimum). Two Hessian evaluations.
    rtol : convergence threshold on the string velocity, relative to the
        largest gradient on the starting string.
    initial : starting images (n_images, n); default the straight line.
    """
    xa, xb = np.asarray(x_a, float), np.asarray(x_b, float)
    if initial is None:
        t = np.linspace(0.0, 1.0, n_images)[:, None]
        X = (1.0 - t) * xa + t * xb
    else:
        X = np.array(initial, float)
        n_images = len(X)
    if n_images < 3:
        raise ValueError("need at least three images")
    if dt is None:
        lam = max(np.max(np.linalg.eigvalsh(landscape.hess(xa))),
                  np.max(np.linalg.eigvalsh(landscape.hess(xb))))
        if not lam > 0:
            raise ValueError("the end images are not minima (no positive curvature); give dt")
        dt = dt_safety / lam
    dt0 = dt                                    # the starting step, to which the underflow test is relative
    E = np.array([landscape.E(x) for x in X])
    if not np.all(np.isfinite(E)):
        raise ValueError("a starting image is outside the model's valid range")
    G = np.array([landscape.grad(x) for x in X])
    scale = float(np.max(np.linalg.norm(G, axis=1)))
    if scale == 0.0:
        return StringResult(X, E, 0, True, 0.0, "the starting string is already stationary")
    hist = []
    vel = np.inf
    for it in range(1, max_iter + 1):
        X_new = resample(X - dt * G, n_images)
        E_new = np.array([landscape.E(x) for x in X_new])
        if not np.all(np.isfinite(E_new)):
            dt *= 0.5                           # an image left the valid range: smaller step
            if dt < 1e-12 * dt0:
                return StringResult(X, E, it, False, vel, "time step underflow at the model's boundary", hist)
            continue
        vel = float(np.max(np.linalg.norm(X_new - X, axis=1))) / dt
        X, E = X_new, E_new
        hist.append(float(np.max(E)))
        if vel <= rtol * scale:
            return StringResult(X, E, it, True, vel, "", hist)
        G = np.array([landscape.grad(x) for x in X])
    return StringResult(X, E, max_iter, False, vel, f"not converged after {max_iter} iterations", hist)
