"""Landscape tools for the clamped ribbon: branches, transition states, paths, folds.

All energies are those of :class:`ribbon.Ribbon` (the discrete elastic rod with
clamped ends), as functions of the unknowns u at fixed loads (alpha, dL, dW).
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

import reconfig.jax as rj  # noqa: F401
import jax
import jax.numpy as jnp

from reconfig.jax.continuation import continuation
from reconfig.jax.hessian import count_below, sparse_hessian
from reconfig.jax.newton import newton_minimize, newton_stationary


def trace_branch(R, u0, dL, dW, alpha0=0.0, direction=+1.0, folds=2, lam_min=-0.6, lam_max=1.2, ds=0.02,
                 ds_max=0.05, gtol=1e-5, max_points=600):
    """Arc-length continuation in alpha of the stationary point through u0 at alpha0.
    Returns the Branch (states stored) with (z(1/2), m1y(1/2)) observed at each point."""
    return continuation(R.energy, jnp.asarray(u0), alpha0, R.plan, args=(dL, dW), ds=ds, ds_max=ds_max,
                        direction=direction, lam_min=lam_min, lam_max=lam_max, max_points=max_points, gtol=gtol,
                        stop_after_folds=folds, observe=lambda x, lam: R.mid(x, lam, dL, dW))


def split_at_folds(branch):
    """Pieces of a branch between folds (sign changes of t_lam), with their indices."""
    s = np.sign(branch.t_lam)
    cuts = [0] + [i for i in range(1, len(s)) if s[i] != s[i - 1]] + [len(s)]
    return [(cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1)]


def on_branch(branch, piece, alpha):
    """Linear interpolation of energy, state and observables on one piece of a branch at alpha."""
    a, b = piece
    lam = branch.lam[a:b]
    order = np.argsort(lam)
    lam = lam[order]
    if not (lam[0] <= alpha <= lam[-1]):
        return None
    j = int(np.clip(np.searchsorted(lam, alpha) - 1, 0, len(lam) - 2))
    w = (alpha - lam[j]) / (lam[j + 1] - lam[j]) if lam[j + 1] > lam[j] else 0.0
    i0, i1 = a + order[j], a + order[j + 1]
    E = (1 - w) * branch.energy[i0] + w * branch.energy[i1]
    x = (1 - w) * branch.x[i0] + w * branch.x[i1]
    return dict(energy=E, x=x, index=int(branch.index[i0] if w < 0.5 else branch.index[i1]))


def refine(R, u, alpha, dL, dW, gtol=1e-5, kind="any"):
    """Newton refinement to a stationary point; returns u, energy, index, |g|."""
    r = newton_stationary(R.energy, jnp.asarray(u), R.plan, args=(alpha, dL, dW), gtol=gtol, max_steps=40)
    return r, R.index(r.x, alpha, dL, dW)


def lowest_mode(R, u, alpha, dL, dW, k=1):
    """Lowest Hessian eigenpairs (dense: the rod has under a thousand unknowns)."""
    H = sparse_hessian(R.energy, jnp.asarray(u), R.plan, (alpha, dL, dW)).toarray()
    w, V = np.linalg.eigh(H)
    return w[:k], V[:, :k]


def descent_path(R, u0, alpha, dL, dW, M, h0=1e-4, h_max=10.0, gtol=1e-5, max_steps=4000, stop=100.0,
                 max_ds=0.005):
    """Steepest-descent path in the metric of the mass matrix M (diagonal): M du/dt = -grad E,
    by linearly implicit Euler steps (M/h + H) du = -g with growing h, each at most max_ds long
    in the M metric so that the path is resolved. This is the path of
    the overdamped motion with mass-proportional damping (the paper's damping model).
    Returns the states, energies and the path length in the M metric; the end is polished
    by trust-region Newton steps."""
    E = jax.jit(R.energy)
    G = jax.jit(jax.grad(R.energy))
    args = (alpha, dL, dW)
    Md = sp.diags(M)
    x = np.asarray(u0, float)
    xs, Es, ss = [x.copy()], [float(E(jnp.asarray(x), *args))], [0.0]
    h = h0
    for k in range(max_steps):
        g = np.asarray(G(jnp.asarray(x), *args))
        if np.max(np.abs(g)) <= stop * gtol:
            break
        H = sparse_hessian(R.energy, jnp.asarray(x), R.plan, args)
        while True:
            try:
                dx = -splu((Md / h + H).tocsc()).solve(g)
            except RuntimeError:
                h *= 0.5
                continue
            ds = float(np.sqrt(dx @ (M * dx)))
            if ds > max_ds:                       # resolve the path: at most max_ds per step
                h *= 0.5 * max_ds / ds
                continue
            xn = x + dx
            En = float(E(jnp.asarray(xn), *args))
            if En < Es[-1]:
                break
            h *= 0.5
            if h < 1e-14:
                raise RuntimeError("descent step failed")
        ss.append(ss[-1] + ds)
        x = xn
        xs.append(x.copy())
        Es.append(En)
        h = min(1.5 * h, h_max)
    r = newton_minimize(R.energy, jnp.asarray(x), R.plan, args=args, gtol=gtol, radius=0.02)
    xs.append(np.asarray(r.x))
    Es.append(r.energy)
    ss.append(ss[-1] + float(np.sqrt((r.x - x) @ (M * (r.x - x)))))
    return dict(x=np.array(xs), energy=np.array(Es), s=np.array(ss), converged=r.converged)


def fold_normal_form(R, fold, dL, dW):
    """Coefficients of the fold's normal form e(xi) = A eps xi + b xi^3 / 6 along the null
    vector phi (eps = alpha - alpha_c): A = phi . d(grad E)/d alpha, b = E'''[phi, phi, phi].
    The barrier at distance eps from the fold is (4 sqrt(2) / 3) |A|^(3/2) |b|^(-1/2) |eps|^(3/2)."""
    x = jnp.asarray(fold["x"])
    a = fold["lam"]
    phi = jnp.asarray(fold["null_vector"])
    dF = jax.jvp(lambda al: jax.grad(R.energy)(x, al, dL, dW), (a,), (1.0,))[1]
    A = float(jnp.dot(phi, dF))
    e1 = lambda s: R.energy(x + s * phi, a, dL, dW)
    b = float(jax.grad(jax.grad(jax.grad(e1)))(0.0))
    return dict(A=A, b=b, prefactor=4 * np.sqrt(2) / 3 * abs(A) ** 1.5 / np.sqrt(abs(b)))


def snap_destination(R, fold, dL, dW, M, past=1e-3):
    """Where the ribbon goes when its state disappears at a fold: the steepest-descent path
    (mass metric) from the fold state, with the control just past the fold (alpha_c + past,
    on the side without the pair), where no stationary point is left nearby."""
    nf = fold_normal_form(R, fold, dL, dW)
    side = np.sign(nf["A"] * nf["b"])          # past the fold: A eps b > 0
    a = fold["lam"] + side * past
    path = descent_path(R, np.asarray(fold["x"]), a, dL, dW, M, stop=1.0)
    path["alpha"] = a
    return path, nf


def pair_near_fold(R, fold, nf, eps, dL, dW, branch=None, gtol=2e-6):
    """The minimum and the saddle at distance eps from a fold (on the side of the pair), by
    Newton steps from the normal-form guesses x_c +- xi phi, xi = (2 |A eps / b|)^(1/2), or,
    if xi is large, from the stored branch (pieces of index 0 and 1) at that alpha."""
    phi = np.asarray(fold["null_vector"])
    xf = np.asarray(fold["x"])
    side = -np.sign(nf["A"] * nf["b"])
    a = fold["lam"] + side * eps
    xi = np.sqrt(abs(2 * nf["A"] * eps / nf["b"]))
    guesses = {"min": xf + np.sign(nf["b"]) * xi * phi, "saddle": xf - np.sign(nf["b"]) * xi * phi}
    if xi > 0.05 and branch is not None:
        for lab, want in (("min", 0), ("saddle", 1)):
            for piece in split_at_folds(branch):
                st = on_branch(branch, piece, a)
                if st is not None and st["index"] == want:
                    guesses[lab] = st["x"]
    out = {}
    for lab, x0 in guesses.items():
        r = newton_stationary(R.energy, jnp.asarray(x0), R.plan, args=(a, dL, dW), gtol=gtol, max_steps=40)
        out[lab] = dict(x=r.x, energy=r.energy, grad_max=r.grad_max, converged=r.converged,
                        index=R.index(r.x, a, dL, dW))
    out["alpha"] = a
    out["barrier"] = out["saddle"]["energy"] - out["min"]["energy"]
    out["normal_form"] = nf["prefactor"] * eps ** 1.5
    return out
