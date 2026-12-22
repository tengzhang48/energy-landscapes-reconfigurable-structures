"""The energy landscape of a structure: energy, gradient and Hessian.

Every method in this package needs only an energy function of the unknowns x
(nodal coordinates, angles, ...). Supply the gradient when you have it; the
finite-difference fallbacks are for small models and for checking gradients.

A model may return ``inf`` for configurations outside its valid range (for
example, a bar longer than geometry allows); the methods treat such points as
inadmissible instead of propagating NaNs.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

Array = np.ndarray


def _steps(x: Array, h: float) -> Array:
    """Finite-difference steps relative to the size of each unknown."""
    return h * np.maximum(1.0, np.abs(x))


def fd_gradient(energy: Callable[[Array], float], x: Array, h: float = 1e-6) -> Array:
    """Central finite-difference gradient with steps relative to |x_i|."""
    x = np.asarray(x, dtype=float)
    hs = _steps(x, h)
    g = np.empty_like(x)
    for i in range(x.size):
        e = np.zeros_like(x)
        e[i] = hs[i]
        g[i] = (energy(x + e) - energy(x - e)) / (2 * hs[i])
    return g


@dataclass
class Landscape:
    """Energy of a structure as a function of its unknowns ``x``.

    Parameters
    ----------
    energy : x -> float (``inf`` outside the model's valid range)
    gradient : x -> array, optional. Finite differences are used if omitted.
    hessian : x -> 2D array, optional. Finite differences of the gradient
        are used if omitted.
    """

    energy: Callable[[Array], float]
    gradient: Optional[Callable[[Array], Array]] = None
    hessian: Optional[Callable[[Array], Array]] = None

    def E(self, x: Array) -> float:
        return float(self.energy(np.asarray(x, dtype=float)))

    def grad(self, x: Array) -> Array:
        x = np.asarray(x, dtype=float)
        if self.gradient is not None:
            return np.asarray(self.gradient(x), dtype=float)
        return fd_gradient(self.energy, x)

    def hess(self, x: Array, h: float = 1e-5) -> Array:
        x = np.asarray(x, dtype=float)
        if self.hessian is not None:
            return np.asarray(self.hessian(x), dtype=float)
        n = x.size
        hs = _steps(x, h)
        H = np.empty((n, n))
        for i in range(n):
            e = np.zeros(n)
            e[i] = hs[i]
            H[:, i] = (self.grad(x + e) - self.grad(x - e)) / (2 * hs[i])
        return 0.5 * (H + H.T)


def hessian_index(landscape: Landscape, x: Array, tol: float = 1e-8):
    """Number of clearly negative Hessian eigenvalues, and the eigenvalues.

    Eigenvalues with magnitude up to ``tol`` count as zero, not negative. A
    zero eigenvalue means the Hessian alone cannot decide stability; use
    :func:`classify`, which reports that case. ``tol`` is in energy per unit
    length squared: set it for your model's scale.
    """
    w = np.linalg.eigvalsh(landscape.hess(x))
    return int(np.sum(w < -tol)), w


@dataclass
class PointType:
    kind: str            # "minimum", "index-1 saddle", "higher-order saddle", "maximum", "undetermined"
    index: int           # number of negative eigenvalues
    n_zero: int          # eigenvalues within tol of zero
    eigenvalues: Array
    grad_norm: float


def classify(landscape: Landscape, x: Array, tol: float = 1e-8) -> PointType:
    """Classify a stationary point by its Hessian.

    ``kind`` is ``"undetermined"`` whenever an eigenvalue is within ``tol``
    of zero: then higher-order terms decide (x^6 - x^4 at 0 is a maximum with
    a zero Hessian). Zero eigenvalues also appear when rigid-body motions or
    symmetries are not removed by the boundary conditions.
    """
    x = np.asarray(x, dtype=float)
    idx, w = hessian_index(landscape, x, tol)
    n_zero = int(np.sum(np.abs(w) <= tol))
    if n_zero:
        kind = "undetermined"
    elif idx == 0:
        kind = "minimum"
    elif idx == 1:
        kind = "index-1 saddle"
    elif idx == w.size:
        kind = "maximum"
    else:
        kind = "higher-order saddle"
    return PointType(kind, idx, n_zero, w, float(np.linalg.norm(landscape.grad(x))))


def gradient_error(landscape: Landscape, x: Array, h: float = 1e-6) -> float:
    """Largest difference between the supplied and a finite-difference gradient."""
    if landscape.gradient is None:
        raise ValueError("no gradient was supplied, so there is nothing to check")
    x = np.asarray(x, dtype=float)
    return float(np.max(np.abs(landscape.grad(x) - fd_gradient(landscape.energy, x, h))))
