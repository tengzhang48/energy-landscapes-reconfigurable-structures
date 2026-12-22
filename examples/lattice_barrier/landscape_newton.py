"""Damped-Newton descent on a released energy with its exact sparse Hessian.

One step solves ``(K + sigma I) p = -g``. ``sigma >= 0`` is raised until the shifted matrix has no
negative pivot (Sylvester inertia of a symmetric-pivot LU) and the step length ``|p|`` (Euclidean) is
at most the trust radius ``delta``. This is the trust-region Newton step (More and Sorensen 1983), and
also one backward-Euler step of the gradient flow dq/dt = -g with time step 1/sigma, so with a modest
``delta_max`` the accepted states follow the steepest-descent path from a saddle rather than jumping
between basins. Near a minimum sigma falls to 0 and the step is Newton's.

The energy, gradient and Hessian are supplied by the caller; the sparse factorization is SciPy's
(JAX has no sparse LU). Nothing here selects a stationary-point type: the caller checks the end state.
"""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

EPS = np.finfo(np.float64).eps


def shifted_factor(K, sigma: float):
    """LU of K + sigma I with symmetric pivoting; returns (lu, negative pivot count) or (None, None)."""
    A = (K + sigma * sp.identity(K.shape[0], format="csc")).tocsc()
    try:
        lu = splu(A, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                  options=dict(SymmetricMode=True))
    except RuntimeError:
        return None, None
    if not np.array_equal(lu.perm_r, lu.perm_c):
        return None, None
    d = lu.U.diagonal()
    if np.any(d == 0) or not np.all(np.isfinite(d)):
        return None, None
    return lu, int(np.sum(d < 0))


def trust_step(K, g, delta: float, sigma_start: float, *, sigma_unit: float = 1e-9,
               max_trials: int = 60):
    """Smallest-shift step with K + sigma I positive definite and |p| <= delta (within 5 %).

    Returns (p, sigma, info). ``sigma = 0`` with |p| <= delta is the plain Newton step.
    """
    sigma = max(0.0, float(sigma_start))
    lo = None       # the wanted shift lies above lo (indefinite there, or |p| > delta)
    hi = None       # smallest shift seen with K + sigma I positive definite and |p| <= 1.05 delta
    best = None
    factorizations = 0

    def safeguard(trial):
        lower = 0.0 if lo is None else lo
        if lo is None and trial <= 0.0:
            return 0.0                       # Newton step not yet excluded
        if hi is not None:
            return trial if lower < trial < hi else 0.5 * (lower + hi)
        if not np.isfinite(trial) or trial <= lower:
            return 2.0 * lower if lower > 0 else sigma_unit
        return trial

    for _ in range(max_trials):
        lu, neg = shifted_factor(K, sigma)
        factorizations += 1
        p = None if (lu is None or neg > 0) else -lu.solve(g)
        norm = np.inf if p is None else float(np.linalg.norm(p))
        if p is None or not np.isfinite(norm):
            lo = sigma if lo is None else max(lo, sigma)
            if hi is not None:
                sigma = 0.5 * (lo + hi)
            else:
                sigma = 2.0 * sigma if sigma > 0 else sigma_unit
            continue
        w = lu.solve(p)
        update = (norm ** 2 / float(p @ w)) * (norm - delta) / delta   # More-Sorensen Newton step
        if norm > 1.05 * delta:
            lo = sigma if lo is None else max(lo, sigma)
            sigma = safeguard(sigma + update)
            continue
        if best is None or sigma < best[1]:
            best = (p, sigma, norm)
        hi = sigma if hi is None else min(hi, sigma)
        if sigma == 0.0 or norm >= 0.8 * delta:
            break                             # Newton step inside, or a boundary step
        if lo is not None and hi - lo <= 1e-8 * hi:
            break
        trial = safeguard(sigma + update)
        if trial >= sigma:
            break
        sigma = trial
    if best is None:
        raise RuntimeError("no positive-definite shifted step within the trust radius was found")
    p, sigma, norm = best
    return p, sigma, dict(factorizations=factorizations, step_norm=norm)


def trust_region_descent(fun, grad, hess, q0, *, valid=None, delta0=0.5, delta_max=5.0,
                         gtol=1e-10, max_steps=1000, max_seconds=None, callback=None,
                         eta=0.1, record_index=True):
    """Minimize ``fun`` from ``q0`` by trust-region damped Newton with exact Hessians.

    ``fun(q) -> float`` (inf if invalid), ``grad(q) -> ndarray``, ``hess(q) -> sparse symmetric``.
    ``valid(q) -> bool`` rejects trial states (e.g. a nonpositive element Jacobian).
    ``callback(record, q)`` sees every accepted state. Returns (q, report, history).
    """
    q = np.array(q0, dtype=np.float64, copy=True)
    E = float(fun(q))
    g = np.asarray(grad(q), dtype=np.float64)
    if not np.isfinite(E) or not np.all(np.isfinite(g)):
        raise ValueError("descent start has nonfinite energy or gradient")
    if valid is not None and not valid(q):
        raise ValueError("descent start is not a valid state")
    delta = float(delta0)
    sigma = 0.0
    t0 = time.perf_counter()
    counts = dict(hessians=0, factorizations=0, energy_evaluations=1, gradient_evaluations=1,
                  rejected_trials=0, accepted_steps=0)
    history = []
    status = "max_steps"
    K = None
    for step in range(max_steps):
        gmax = float(np.max(np.abs(g)))
        if gmax <= gtol:
            status = "converged"
            break
        if max_seconds is not None and time.perf_counter() - t0 > max_seconds:
            status = "time_limit"
            break
        if K is None:
            K = hess(q).tocsc()
            counts["hessians"] += 1
            index = None
            if record_index:
                _, index = shifted_factor(K, 0.0)
                counts["factorizations"] += 1
        accepted = False
        for _ in range(40):
            p, sigma_used, info = trust_step(K, g, delta, 0.25 * sigma)
            counts["factorizations"] += info["factorizations"]
            norm = info["step_norm"]
            predicted = -float(g @ p + 0.5 * p @ (K @ p))
            trial = q + p
            ok = bool(np.all(np.isfinite(trial))) and (valid is None or valid(trial))
            E_t = float(fun(trial)) if ok else np.inf
            counts["energy_evaluations"] += int(ok)
            if not np.isfinite(E_t):
                counts["rejected_trials"] += 1
                delta = 0.25 * norm
                sigma = sigma_used
                continue
            actual = E - E_t
            rho = actual / predicted if predicted > 0 else -np.inf
            noise = 64 * EPS * abs(E)
            g_t = None
            if predicted <= noise:
                # Model change below energy rounding: accept if E does not rise beyond noise
                # and the gradient falls.
                g_t = np.asarray(grad(trial), dtype=np.float64)
                counts["gradient_evaluations"] += 1
                good = E_t <= E + noise and np.linalg.norm(g_t) < np.linalg.norm(g)
            else:
                good = rho >= eta
            if not good:
                counts["rejected_trials"] += 1
                delta = 0.25 * norm
                sigma = sigma_used
                continue
            if g_t is None:
                g_t = np.asarray(grad(trial), dtype=np.float64)
                counts["gradient_evaluations"] += 1
            record = dict(step=step, energy=E_t, energy_drop=actual, predicted_drop=predicted,
                          rho=rho if np.isfinite(rho) else None, step_norm=norm, sigma=sigma_used,
                          delta=delta, max_grad=float(np.max(np.abs(g_t))),
                          grad_norm=float(np.linalg.norm(g_t)), index_before=index,
                          seconds=time.perf_counter() - t0)
            history.append(record)
            q, E, g = trial, E_t, g_t
            counts["accepted_steps"] += 1
            if callback is not None:
                callback(record, q)
            if np.isfinite(rho) and rho > 0.75 and norm >= 0.8 * delta:
                delta = min(2.0 * delta, delta_max)
            elif np.isfinite(rho) and rho < 0.25:
                delta = 0.5 * norm
            sigma = sigma_used
            accepted = True
            break
        K = None
        if not accepted:
            status = "trust_region_collapsed"
            break
    else:
        status = "max_steps" if float(np.max(np.abs(g))) > gtol else "converged"
    report = dict(status=status, converged=bool(float(np.max(np.abs(g))) <= gtol),
                  energy=E, max_grad=float(np.max(np.abs(g))), grad_norm=float(np.linalg.norm(g)),
                  gtol=float(gtol), delta_max=float(delta_max), final_delta=float(delta),
                  final_sigma=float(sigma), seconds=time.perf_counter() - t0, **counts)
    return q, report, history


def reparametrize(images):
    """Redistribute images to equal Euclidean arc length along their polyline (ends fixed)."""
    images = np.asarray(images, dtype=np.float64)
    seg = np.linalg.norm(np.diff(images, axis=0), axis=1)
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    target = np.linspace(0.0, arc[-1], len(images))
    out = np.empty_like(images)
    out[0], out[-1] = images[0], images[-1]
    for i in range(1, len(images) - 1):
        k = int(np.clip(np.searchsorted(arc, target[i], side="right") - 1, 0, len(seg) - 1))
        t = (target[i] - arc[k]) / seg[k] if seg[k] > 0 else 0.0
        out[i] = (1.0 - t) * images[k] + t * images[k + 1]
    return out


def perpendicular_gradients(images, gradients):
    """Max-norm of each interior image's gradient with the central-difference tangent removed."""
    rows = []
    for i in range(1, len(images) - 1):
        tau = images[i + 1] - images[i - 1]
        tau = tau / np.linalg.norm(tau)
        g = gradients[i]
        rows.append(float(np.max(np.abs(g - (g @ tau) * tau))))
    return np.array(rows)


def string_relax(fun, grad, hess, images, *, valid=None, delta0=5.0, delta_max=20.0, tol_perp=1e-3,
                 tol_move=0.0, max_iter=200, max_seconds=None, callback=None, perpendicular=False):
    """Simplified string method (E, Ren, Vanden-Eijnden, J. Chem. Phys. 126, 164103, 2007).

    Each interior image takes one damped-Newton descent step (the step of ``trust_region_descent``,
    length <= its trust radius), then all images are put back at equal arc length; the ends are
    fixed. The fixed point lies on the MEP up to the chord error of one tangential step, so the
    step cap must be small against the image spacing. ``perpendicular=True`` steps on
    g - (g.tau) tau and removes the tangential part of the step instead (tested: unstable when
    the central-difference tangent is poor; kept for comparison only). Stops when every interior
    image's perpendicular gradient (max-norm) is below ``tol_perp``, or no image moves more than
    ``tol_move`` in one iteration.
    """
    images = np.array(images, dtype=np.float64, copy=True)
    n_img = len(images)
    deltas = np.full(n_img, float(delta0))
    sigmas = np.zeros(n_img)
    t0 = time.perf_counter()
    counts = dict(hessians=0, factorizations=0, energy_evaluations=0, gradient_evaluations=0,
                  rejected_trials=0)
    history = []
    status = "max_iter"
    for it in range(max_iter):
        grads = [None] * n_img
        energies = np.full(n_img, np.nan)
        before = images.copy()
        for i in range(1, n_img - 1):
            q = images[i]
            E = float(fun(q))
            g = np.asarray(grad(q), dtype=np.float64)
            counts["energy_evaluations"] += 1
            counts["gradient_evaluations"] += 1
            tau = images[i + 1] - images[i - 1]
            tau = tau / np.linalg.norm(tau)
            g_step = g - (g @ tau) * tau if perpendicular else g
            K = hess(q).tocsc()
            counts["hessians"] += 1
            for _ in range(30):
                p, sigma, info = trust_step(K, g_step, deltas[i], 0.25 * sigmas[i])
                counts["factorizations"] += info["factorizations"]
                if perpendicular:
                    p = p - (p @ tau) * tau
                trial = q + p
                ok = bool(np.all(np.isfinite(trial))) and (valid is None or valid(trial))
                E_t = float(fun(trial)) if ok else np.inf
                counts["energy_evaluations"] += int(ok)
                predicted = -float(g @ p + 0.5 * p @ (K @ p))
                rho = (E - E_t) / predicted if predicted > 0 else -np.inf
                if np.isfinite(E_t) and (rho >= 0.1 or (predicted <= 64 * EPS * abs(E)
                                                        and E_t <= E + 64 * EPS * abs(E))):
                    images[i] = trial
                    sigmas[i] = sigma
                    if rho > 0.75 and info["step_norm"] >= 0.8 * deltas[i]:
                        deltas[i] = min(2.0 * deltas[i], delta_max)
                    elif rho < 0.25:
                        deltas[i] = 0.5 * info["step_norm"]
                    break
                counts["rejected_trials"] += 1
                deltas[i] = 0.25 * info["step_norm"]
                sigmas[i] = sigma
        images = reparametrize(images)
        for i in range(n_img):
            energies[i] = float(fun(images[i]))
            grads[i] = np.asarray(grad(images[i]), dtype=np.float64)
        counts["energy_evaluations"] += n_img
        counts["gradient_evaluations"] += n_img
        perp = perpendicular_gradients(images, grads)
        top = int(np.argmax(energies))
        move = float(np.max(np.linalg.norm(images - before, axis=1)))
        row = dict(iteration=it, max_perpendicular_gradient=float(perp.max()), max_image_move=move,
                   top_index=top, top_energy=float(energies[top]),
                   length=float(np.sum(np.linalg.norm(np.diff(images, axis=0), axis=1))),
                   energies=energies.tolist(), seconds=time.perf_counter() - t0)
        history.append(row)
        if callback is not None:
            callback(row, images)
        if perp.max() <= tol_perp:
            status = "converged"
            break
        if move <= tol_move:
            status = "stagnated"        # fixed point of step + reparametrization
            break
        if max_seconds is not None and time.perf_counter() - t0 > max_seconds:
            status = "time_limit"
            break
    report = dict(status=status, iterations=len(history), seconds=time.perf_counter() - t0,
                  tol_perp=float(tol_perp), **counts)
    return images, report, history


def newton_stationary(fun, grad, hess, q0, *, valid=None, gtol=1e-10, max_steps=60, max_step=5.0):
    """Undamped Newton to the nearest stationary point of any index, with a step cap and a
    backtracking line search on |g|^2. Returns (q, report); the caller classifies the end."""
    q = np.array(q0, dtype=np.float64, copy=True)
    g = np.asarray(grad(q), dtype=np.float64)
    trace = []
    status = "max_steps"
    for k in range(max_steps):
        if float(np.max(np.abs(g))) <= gtol:
            status = "converged"
            break
        K = hess(q).tocsc()
        lu, neg = shifted_factor(K, 0.0)
        if lu is None:
            status = "singular_hessian"
            break
        p = -lu.solve(g)
        norm = float(np.linalg.norm(p))
        alpha = min(1.0, max_step / norm) if norm > 0 else 1.0
        accepted = False
        for _ in range(30):
            trial = q + alpha * p
            ok = bool(np.all(np.isfinite(trial))) and (valid is None or valid(trial))
            g_t = np.asarray(grad(trial), dtype=np.float64) if ok else None
            if ok and np.all(np.isfinite(g_t)) and \
                    float(g_t @ g_t) <= (1.0 - 1e-4 * alpha) * float(g @ g):
                accepted = True
                break
            alpha *= 0.5
        trace.append(dict(step=k, index=neg, newton_norm=norm, alpha=alpha if accepted else None,
                          max_grad_before=float(np.max(np.abs(g)))))
        if not accepted:
            status = "line_search_failed"
            break
        q, g = trial, g_t
    else:
        status = "converged" if float(np.max(np.abs(g))) <= gtol else "max_steps"
    return q, dict(status=status, converged=bool(float(np.max(np.abs(g))) <= gtol),
                   max_grad=float(np.max(np.abs(g))), energy=float(fun(q)), steps=len(trace), trace=trace)
