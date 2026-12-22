"""Small solvers for the origami unit (66 or 138 unknowns): relaxation, constrained volume, counting.

The unit's facets are a thousand times stiffer than its hinges, so plain L-BFGS
stalls short of a tight gradient. With an exact Hessian of this size, Newton
steps finish the job:

- :func:`relax`: L-BFGS (reconfig.find_minimum, loose) and then Newton steps on a
  Hessian shifted to be positive definite, with a backtracking line search;
- :func:`relax_at_volume`: the same for a fixed enclosed volume (a Lagrange
  multiplier, which is the pressure);
- :class:`Counted`: wraps a reconfig.Landscape and counts energy, gradient and
  Hessian evaluations, so every method is charged the same way.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize as _scipy_minimize

from reconfig import Landscape, find_minimum


class Counted(Landscape):
    """A Landscape that counts its evaluations (energy, gradient, Hessian)."""

    def __init__(self, base: Landscape):
        super().__init__(base.energy, base.gradient, base.hessian)
        self.n_E = self.n_g = self.n_H = 0

    def E(self, x):
        self.n_E += 1
        return super().E(x)

    def grad(self, x):
        self.n_g += 1
        return super().grad(x)

    def hess(self, x, h=1e-5):
        self.n_H += 1
        return super().hess(x, h)

    def counts(self):
        return dict(energy=self.n_E, gradient=self.n_g, hessian=self.n_H)


def newton_minimize(L: Landscape, x0, gtol: float, max_iter: int = 200, floor: float = 1e-9):
    """Newton steps with a positive-definite shift and backtracking; returns (x, |grad|, converged).

    Converged when |grad| <= gtol, or when |grad| <= ``floor`` and no step lowers it further. Near
    convergence the energy change of a Newton step falls below the rounding of E (64 eps |E|); the line
    search on E is then meaningless and the full Newton step is taken if it lowers |grad| (measured on
    this model: |grad| stalls between 1e-11 and 5e-10, depending on the state and kappa).
    """
    x = np.asarray(x0, float).copy()
    E, g = L.E(x), L.grad(x)
    gn = np.linalg.norm(g)
    for _ in range(max_iter):
        if gn <= gtol:
            return x, gn, True
        H = L.hess(x)
        w, Q = np.linalg.eigh(H)
        # flip negative curvature (a descent direction); floor only eigenvalues at the rounding level of the
        # largest one. (A floor of 1e-8 of the largest clipped the soft bending modes, whose eigenvalues are
        # 1e-10 of the facet modes at small kappa, and stalled Newton in the flat basin.)
        small = 1e-13 * max(abs(w).max(), 1e-30)
        w_mod = np.maximum(np.abs(w), small)
        step = -Q @ ((Q.T @ g) / w_mod)
        if abs(g @ step) < 64 * np.finfo(float).eps * max(abs(E), 1e-300) and w[0] > 0:
            xn = x + step                              # below the rounding of E: merit is |grad|
            gnew = np.linalg.norm(L.grad(xn))
            if not gnew < gn:
                return x, gn, gn <= floor
            x, E, gn = xn, L.E(xn), gnew
            g = L.grad(x)
            continue
        lam = 1.0
        while lam > 1e-6:
            xn = x + lam * step
            En = L.E(xn)
            if np.isfinite(En) and En <= E + 1e-4 * lam * (g @ step):
                break
            lam *= 0.5
        else:
            # below the rounding of E: accept the full step if it lowers |grad|, else stop
            xn = x + step
            gnew = np.linalg.norm(L.grad(xn))
            if not gnew < gn:
                return x, gn, gn <= floor
            En = L.E(xn)
        x, E = xn, En
        g = L.grad(x)
        gn = np.linalg.norm(g)
    return x, gn, gn <= max(gtol, floor)


def relax(L: Landscape, x0, gtol: float = 1e-11, max_iter: int = 100, floor: float = 1e-9):
    """Nearest local minimum from x0: L-BFGS, then Newton. Raises RuntimeError if not converged.

    L-BFGS (SciPy) runs until it stalls, which on this stiff model is typically a
    gradient reduction of 1e-4 to 1e-6; Newton steps then reach ``gtol`` (or the
    rounding level, accepted below ``floor``; see :func:`newton_minimize`).
    """
    x = np.asarray(x0, float)
    for _ in range(4):
        try:
            x = find_minimum(L, x, rtol=1e-9, accept=1e-12, atol=1e3 * gtol, restarts=2, maxiter=20000)
        except RuntimeError:
            res = _scipy_minimize(lambda z: (L.E(z), L.grad(z)), x, jac=True, method="L-BFGS-B",
                                  options={"gtol": 0.0, "ftol": 0.0, "maxiter": 20000})
            x = res.x
        x, gn, ok = newton_minimize(L, x, gtol, max_iter, floor=floor)
        if ok:
            return x
    raise RuntimeError(f"relaxation did not converge: |grad| = {gn:.3g}")


def relax_at_volume(unit, prm, x0, V0: float, gtol: float = 1e-11, max_iter: int = 100):
    """Minimise the elastic energy at enclosed volume V0 (Newton on the Lagrangian E - p (V - V0)).

    Returns (x, p, converged). ``prm`` must carry zero pressure. The multiplier
    p is the pressure that holds the unit at V0; the stationary point found is
    the nearest one, so check it with :func:`constrained_index`.
    """
    x = np.asarray(x0, float).copy()
    g = unit.grad(x, prm)
    dV = unit.dvolume(x)
    p = float(g @ dV / (dV @ dV))
    for _ in range(max_iter):
        g = unit.grad(x, prm)
        dV = unit.dvolume(x)
        V = unit.volume(x)
        r = np.concatenate([g - p * dV, [-(V - V0)]])
        if np.linalg.norm(r[:-1]) <= gtol and abs(V - V0) <= 1e-13:
            return x, p, True
        H = unit.hess(x, prm) - p * unit.hvolume(x)
        n = x.size
        K = np.zeros((n + 1, n + 1))
        K[:n, :n] = H
        K[:n, n] = -dV
        K[n, :n] = -dV
        try:
            d = np.linalg.solve(K, -r)
        except np.linalg.LinAlgError:
            return x, p, False
        lam = 1.0
        rn0 = np.linalg.norm(r)
        while lam > 1e-6:
            xn, pn = x + lam * d[:n], p + lam * d[n]
            gn_ = unit.grad(xn, prm) - pn * unit.dvolume(xn)
            rn = np.linalg.norm(np.concatenate([gn_, [unit.volume(xn) - V0]]))
            if rn < rn0 or lam < 1e-3:
                break
            lam *= 0.5
        x, p = xn, pn
    g = unit.grad(x, prm)
    dV = unit.dvolume(x)
    ok = np.linalg.norm(g - p * dV) <= 10 * gtol and abs(unit.volume(x) - V0) <= 1e-12
    return x, p, ok


def constrained_index(unit, prm, x, p: float, tol: float = 1e-10):
    """Negative eigenvalues of the Hessian of E - pV restricted to the tangent space of V = const."""
    H = unit.hess(x, prm) - p * unit.hvolume(x)
    dV = unit.dvolume(x)
    nrm = dV / np.linalg.norm(dV)
    P = np.eye(x.size) - np.outer(nrm, nrm)
    Hp = P @ H @ P
    w = np.linalg.eigvalsh(Hp)
    # one zero eigenvalue belongs to the normal direction removed by P
    w = np.delete(w, np.argmin(np.abs(w)))
    return int(np.sum(w < -tol)), w
