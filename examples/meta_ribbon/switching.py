"""Switching between rotated copies of the saddle-shaped ring (Fig. 6 of the paper), and the transition state.

The paper (p. 3016): "We apply vertical displacement (d) to the midpoints of two sides following the blue arrows.
At the same time, the midpoints (red) of two different sides are constrained to slide along the dashed line that
connects the two points." Here the midpoints (centre line) of two opposite sides are held at height d and the
midpoints of the two sides at 90 degrees to them on a horizontal line (the x axis); one of the latter is also held
along the line, which removes the last rigid motion. The reaction F = dE/dd (the vertical force on the two held
points together) follows from the energy at fixed shape (the envelope theorem). The path is followed in d by
pseudo-arclength continuation with the stability index of the held ring at every point.

A point of the path where F = 0 is a stationary shape of the free ring: Newton steps on the free ring (three-point
constraints only) refine it, and its index is counted. From a transition state (index 1) the two downhill runs
along its negative mode give the minimum energy path.
"""
from __future__ import annotations

import time

import numpy as np

import jax
import jax.numpy as jnp

from reconfig.jax.continuation import continuation
from reconfig.jax.hessian import count_below, sparse_hessian
from reconfig.jax.newton import newton_stationary
from reconfig.jax import descent

from paths import Counter


def side_midpoints(R, sides):
    mid = R.n_w // 2
    return [R.node_at(k * R.M + R.M // 2, mid) for k in sides]


def fold_points(R):
    mid = R.n_w // 2
    return [R.node_at(k * R.M, mid) for k in range(R.N)]


def heights(R, X):
    """Heights above the best-fit plane of the centre line: at the side midpoints and at the folds."""
    C = R.centre_line(R.x_of(X))
    c0 = C.mean(axis=0)
    _, _, Vt = np.linalg.svd(C - c0, full_matrices=False)
    n = Vt[2]
    X = np.asarray(X)
    hm = np.array([(X[i] - c0) @ n for i in side_midpoints(R, range(R.N))])
    hf = np.array([(X[i] - c0) @ n for i in fold_points(R)])
    return hm, hf


def place(X, blue, red):
    """Rigid motion: the red points on the x axis, symmetric about the origin, the blue points at equal height."""
    X = np.asarray(X, float)
    r1, r2 = X[red[0]], X[red[1]]
    c = 0.5 * (r1 + r2)
    ex = (r2 - r1) / np.linalg.norm(r2 - r1)
    db = X[blue[0]] - X[blue[1]]
    ez = np.cross(ex, db)
    ez /= np.linalg.norm(ez)
    ey = np.cross(ez, ex)
    Y = (X - c) @ np.stack([ex, ey, ez]).T
    if Y[blue[0], 2] < 0:                     # put the blue points above the line at the start (d > 0) or not
        pass
    return Y


class Held:
    """The ring held as in Fig. 6: blue points at height d, red points on the x axis. The points are the centre-line
    nodes at the midpoints of the given sides (``at="sides"``, the kinked ring of Fig. 6A) or at the given folds
    (``at="folds"``, the creased ring of Fig. 6D, where the marked points sit on creases)."""

    def __init__(self, R, X_state, psi, phi, blue_sides, red_sides, at="sides"):
        self.R, self.psi, self.phi = R, float(psi), float(phi)
        self.at = at
        if at == "folds":
            fp = fold_points(R)
            self.blue, self.red = [fp[k] for k in blue_sides], [fp[k] for k in red_sides]
        else:
            self.blue = side_midpoints(R, blue_sides)
            self.red = side_midpoints(R, red_sides)
        Y = place(X_state, self.blue, self.red)
        self.Y0 = Y
        fixed = np.zeros(Y.shape, bool)
        fixed[self.red[0], :] = True
        fixed[self.red[1], 1:] = True
        for b in self.blue:
            fixed[b, 2] = True
        lam = [3 * b + 2 for b in self.blue]
        self.f, self.full, self.plan, self.idx = R.held(fixed, Y, lam)
        self.d0 = float(Y[self.blue[0], 2])
        self.dF = jax.jit(jax.grad(self.f, argnums=1))

    def x_of(self, X):
        return jnp.asarray(np.asarray(X).ravel()[self.idx])

    def force(self, x, d):
        return float(self.dF(jnp.asarray(x), jnp.float64(d), jnp.float64(self.psi), jnp.float64(self.phi)))

    def path(self, direction, d_min, d_max, ds=0.01, ds_max=0.02, max_points=600, gtol=1e-7):
        cnt = Counter()

        def fc(x, lam, psi, phi):
            jax.debug.callback(cnt.bump, x[0])
            return self.f(x, lam, psi, phi)

        t0 = time.time()
        b = continuation(fc, self.x_of(self.Y0), self.d0, self.plan,
                         args=(jnp.float64(self.psi), jnp.float64(self.phi)), ds=ds, ds_max=ds_max,
                         direction=direction, lam_min=d_min, lam_max=d_max, max_points=max_points, gtol=gtol)
        F = np.array([self.force(x, d) for x, d in zip(b.x, b.lam)])
        E = np.array([self.shell_E(x, d) for x, d in zip(b.x, b.lam)])
        return dict(d=b.lam, E=E, E_total=b.energy, F=F, index=b.index, states=b.x, folds=b.folds,
                    evaluations=cnt.n, wall=time.time() - t0, message=b.message)

    def shell_E(self, x, d):
        """The paper's E of the held state. The ring's unknowns exclude the coordinates its three point
        constraints fix, so the held state is first moved rigidly onto those constraints (Ring.gauge)."""
        return self.R.shell_E(self.R.x_of(self.free_state(x, d)), self.psi, self.phi)

    def free_state(self, x, d):
        """The held state as a free-ring state (positions moved to satisfy the ring's three-point constraints)."""
        return self.R.gauge(np.asarray(self.full(x, d)))


def zero_crossings(d, F):
    """Linear interpolation of the zeros of F along a path."""
    out = []
    for i in range(len(F) - 1):
        if F[i] == 0.0 or F[i] * F[i + 1] < 0:
            w = F[i] / (F[i] - F[i + 1]) if F[i] != F[i + 1] else 0.0
            out.append((i, float(d[i] + w * (d[i + 1] - d[i])), w))
    return out


def refine_free(R, X_guess, psi, phi, gtol=1e-8, max_steps=40):
    """Newton steps on the free ring from X_guess; returns x, the shell energy, the index and the counts."""
    r = newton_stationary(R.energy, R.x_of(R.gauge(X_guess)), R.plan,
                          args=(jnp.float64(psi), jnp.float64(phi)), gtol=gtol, max_steps=max_steps)
    H = sparse_hessian(R.energy, jnp.asarray(r.x), R.plan, (jnp.float64(psi), jnp.float64(phi)))
    return dict(x=np.asarray(r.x), E=R.shell_E(r.x, psi, phi), index=int(count_below(H, 0.0)),
                converged=bool(r.converged), grad_max=float(r.grad_max), n_grad=r.n_grad, n_hvp=r.n_hvp)


def lowest_mode(R, x, psi, phi, k=2):
    from reconfig.jax.hessian import sparse_lowest_eigenvalues
    H = sparse_hessian(R.energy, jnp.asarray(x), R.plan, (jnp.float64(psi), jnp.float64(phi)))
    w, V, idx = sparse_lowest_eigenvalues(H, k=k)
    return w, V, idx


def downhill(R, x_ts, psi, phi, kick=None, max_step=2e-4, gtol=1e-7):
    """The two downhill runs from a transition state along its negative mode (+ and -)."""
    w, V, idx = lowest_mode(R, x_ts, psi, phi, k=2)
    v = V[:, 0]
    kick = kick if kick is not None else 1e-3 * R.w
    out = []
    E = lambda x: R.energy(x, jnp.float64(psi), jnp.float64(phi))
    for sgn in (+1.0, -1.0):
        d = descent(E, jnp.asarray(np.asarray(x_ts) + sgn * kick * v / np.max(np.abs(v))), max_step=max_step,
                    chunk=50, gtol=gtol, max_chunks=4000)
        out.append(d)
    return w, out
