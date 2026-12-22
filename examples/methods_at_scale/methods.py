"""The five searches under one protocol, with exact evaluation counts (JAX; any energy of a flat vector).

Each method takes the energy, its starts and its settings, and returns a dict with the saddle estimate ``x_hat``,
whether its own stopping rule was met (``converged``), the reason it stopped, and the counts:

- ``grad``: gradient evaluations (one per configuration; a value-and-gradient counts once);
- ``energy``: energy-only evaluations;
- ``hvp``: Hessian-vector products.

Counts are carried inside the compiled loops (no host callbacks), so they are exact by construction; the tests in
``test_methods.py`` check them against an independent host-callback count on the truss.

Forms (the settings rules are in SETUP_CARD.md):

- ``bitss``: the binary-image search of reconfig.jax.binary_images (same weights, same inner L-BFGS, same step cap),
  with counted inner loops and the common stopping rule tested on the midpoint after every round;
- ``neb``: reconfig.jax.elastic_band.neb as it is (FIRE, improved tangent, climbing image); its count is
  (images - 2) x (iterations + 1) gradients, from its code (one batched evaluation before the loop and one per pass);
- ``string``: the string method with L-BFGS relaxation as in reconfig.jax.string, but in its original form
  (relaxation in the hyperplane perpendicular to the path, then respacing by arc length; E, Ren and Vanden-Eijnden
  2002), end images held at the minima, converged when the perpendicular gradient is below the common tolerance.
  (The simplified form, full force then respacing, did not meet any perpendicular-gradient test with L-BFGS
  relaxation on the truss: the images slide along the path farther than their spacing every round; see the record);
- ``climb``: minimum-mode following as in reconfig.jax.saddle.climb (L-BFGS on the force with its component along
  the softest mode reversed; the mode by Rayleigh-quotient minimisation on Hessian-vector products, warm-started,
  refreshed every ``update_every`` steps), counted;
- ``gad``: gentlest ascent dynamics, forward Euler for x and v as in the small comparison (reconfig.single_ended),
  with v' from exact Hessian-vector products instead of a dense Hessian.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

import reconfig.jax as rj  # noqa: F401  (64-bit JAX)
import jax
import jax.numpy as jnp
from jax import lax

from reconfig.jax.lbfgs import (CONVERGED, DIVERGED, LINE_SEARCH_FAILED, MAX_ITER, RUNNING, _clear, _direction,
                                _has_history, _push, empty_history)
from reconfig.jax.elastic_band import neb as _neb
from reconfig.jax.string import reparameterize

MESSAGES = {RUNNING: "running", CONVERGED: "converged", MAX_ITER: "stopped at its step or evaluation limit",
            LINE_SEARCH_FAILED: "no downhill step along steepest descent", DIVERGED: "diverged"}


# ---------------------------------------------------------------------------------------------------------------
# L-BFGS loop with an evaluation counter: reconfig.jax.lbfgs.lbfgs_loop, plus ``nev`` (value-and-gradient calls)
# and a limit ``max_evals`` on it. Everything else is the original line for line.
# ---------------------------------------------------------------------------------------------------------------

def lbfgs_loop_counted(vg, x0, max_iter, gtol, max_step, history, max_evals, ls_max=30, c1=1e-4, hist0=None):
    E0, g0 = vg(x0)
    dt = x0.dtype
    hist0 = empty_history(history, x0.size, dt) if hist0 is None else hist0
    st0 = dict(x=x0, E=E0, g=g0, hist=hist0,
               p=jnp.zeros_like(x0), alpha=jnp.asarray(1.0, dt), trial=jnp.int32(0),
               steepest=jnp.asarray(False), k=jnp.int32(0), nev=jnp.int32(1),
               status=jnp.where(jnp.max(jnp.abs(g0)) <= gtol, CONVERGED,
                                jnp.where((max_iter <= 0) | (max_evals <= 1), MAX_ITER, RUNNING)))

    def body(st):
        x, E, g, hist = st["x"], st["E"], st["g"], st["hist"]
        retry = st["trial"] > 0
        pn = _direction(g, hist)
        good = jnp.all(jnp.isfinite(pn)) & (jnp.dot(g, pn) < 0) & _has_history(hist)
        pn = jnp.where(good, pn, -g)
        pn = pn * jnp.minimum(1.0, max_step / jnp.linalg.norm(pn))
        p = jnp.where(retry, st["p"], pn)
        alpha = jnp.where(retry, 0.5 * st["alpha"], 1.0)
        steepest = jnp.where(retry, st["steepest"], ~good)
        gp = jnp.dot(g, p)
        floor = 64 * jnp.finfo(dt).eps * jnp.abs(E)
        Et, gt = vg(x + alpha * p)
        nev = st["nev"] + 1
        armijo = Et <= E + c1 * alpha * gp
        noise = (Et <= E + floor) & (jnp.linalg.norm(gt) < jnp.linalg.norm(g))
        acc = jnp.isfinite(Et) & (armijo | noise)
        trial = jnp.where(acc, 0, st["trial"] + 1)
        failed = trial >= ls_max
        xn = jnp.where(acc, x + alpha * p, x)
        En = jnp.where(acc, Et, E)
        gn = jnp.where(acc, gt, g)
        s, y = xn - x, gn - g
        ok = acc & (jnp.dot(s, y) > 1e-10 * jnp.linalg.norm(s) * jnp.linalg.norm(y))
        hist = _push(hist, s, y, ok)
        hist = _clear(hist, failed)
        k = st["k"] + jnp.where(acc | failed, 1, 0)
        status = jnp.where(acc & (jnp.max(jnp.abs(gn)) <= gtol), CONVERGED,
                 jnp.where(failed & steepest, LINE_SEARCH_FAILED,
                 jnp.where((k >= max_iter) | (nev >= max_evals), MAX_ITER, RUNNING)))
        return dict(x=xn, E=En, g=gn, hist=hist, p=p, alpha=alpha,
                    trial=jnp.where(failed, 0, trial), steepest=steepest, k=k, nev=nev, status=status)

    st = lax.while_loop(lambda st: st["status"] == RUNNING, body, st0)
    return st["x"], st["E"], st["g"], st["k"], st["status"], st["nev"], st["hist"]


class Counts:
    def __init__(self):
        self.grad = self.energy = self.hvp = 0

    def as_dict(self):
        return dict(grad=int(self.grad), energy=int(self.energy), hvp=int(self.hvp))


# ---------------------------------------------------------------------------------------------------------------
# BITSS
# ---------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _bitss_kernels(energy, history):
    vg1 = jax.value_and_grad(energy)

    def inner(X0, ke, kd, d, max_iter, gtol, max_step, max_evals):
        n = X0.size // 2

        def EB(X):
            x1, x2 = X[:n], X[n:]
            E1, E2 = energy(x1), energy(x2)
            return E1 + E2 + ke * (E1 - E2) ** 2 + kd * (jnp.linalg.norm(x1 - x2) - d) ** 2
        out = lbfgs_loop_counted(jax.value_and_grad(EB), X0, max_iter, gtol, max_step, history, max_evals)
        return out[:6]

    def line_max(x1, x2, ts):
        return jnp.max(jax.vmap(lambda t: energy((1 - t) * x1 + t * x2))(ts))

    def image_info(x1, x2):
        (E1, g1), (E2, g2) = vg1(x1), vg1(x2)
        return E1, E2, jnp.sum(g1 ** 2) + jnp.sum(g2 ** 2)

    def gmid(x):
        return jnp.max(jnp.abs(jax.grad(energy)(x)))
    return jax.jit(inner), jax.jit(line_max), jax.jit(image_info), jax.jit(gmid), jax.jit(energy)


def bitss(energy, x1, x2, *, f, alpha, eps, cap, beta=0.1, eb_reference="mean", updates_per_round=3,
          inner_iter=2000, step_frac=0.1, history=10, stop_rtol=1e-6):
    """Binary-image search (the rules of reconfig.jax.binary_images.bitss). Stops when the midpoint's largest
    gradient component is <= eps (the common rule, one counted gradient per round), when the target distance
    falls below stop_rtol x d0 (the small comparison's end), or when the gradient count reaches cap."""
    inner, line_max, image_info, gmid, E = _bitss_kernels(energy, history)
    C = Counts()
    x1, x2 = jnp.asarray(x1), jnp.asarray(x2)
    n = x1.size
    ts = jnp.arange(1, 10, dtype=x1.dtype) / 10.0
    d0 = float(jnp.linalg.norm(x1 - x2))
    rise = float(line_max(x1, x2, ts))
    E1s, E2s = float(E(x1)), float(E(x2))
    C.energy += 11
    rec = dict(history=[], start_energies=[E1s, E2s])
    if not rise > max(E1s, E2s):
        rec.update(x_hat=None, converged=False, message="the energy does not rise between the two images",
                   counts=C.as_dict(), rounds=0)
        return rec

    def weights(x1, x2, d):
        E1, E2, gg = (float(v) for v in image_info(x1, x2))
        C.grad += 2
        ref = max(E1, E2) if eb_reference == "max" else 0.5 * (E1 + E2)
        eb = float(line_max(x1, x2, ts)) - ref
        C.energy += 9
        eb = max(eb, 1e-12 * max(abs(E1), abs(E2), 1e-300))
        return alpha / (2.0 * eb), max(np.sqrt(gg) / (2.0 * np.sqrt(2.0) * beta * d), eb / (beta * d ** 2)), eb

    X = jnp.concatenate([x1, x2])
    d, rounds, inner_fail = d0, 0, 0
    converged, message = False, ""
    while True:
        rounds += 1
        d *= 1.0 - f
        for _ in range(updates_per_round):
            ke, kd, eb = weights(X[:n], X[n:], d)
            left = cap - C.grad
            if left <= 2:
                break
            out = inner(X, ke, kd, d, inner_iter, eps, step_frac * d, max(left // 2, 1))
            X = out[0]
            C.grad += 2 * int(out[5])
            inner_fail += int(out[4]) != CONVERGED
        mid = 0.5 * (X[:n] + X[n:])
        gm = float(gmid(mid))
        C.grad += 1
        E1, E2 = float(E(X[:n])), float(E(X[n:]))
        C.energy += 2
        rec["history"].append(dict(round=rounds, target=d, distance=float(jnp.linalg.norm(X[:n] - X[n:])), E1=E1,
                                   E2=E2, E_B=eb, gmax_mid=gm, grads=C.grad))
        if not (np.isfinite(E1) and np.isfinite(E2)):
            message = "an image reached infinite energy"
            break
        if gm <= eps:
            converged, message = True, "converged: midpoint gradient below eps"
            break
        if d <= stop_rtol * d0:
            message = "target distance below 1e-6 d0 before the midpoint gradient met eps"
            break
        if C.grad >= cap - 2:
            message = "budget cap reached"
            break
    x1n, x2n = np.asarray(X[:n]), np.asarray(X[n:])
    rec.update(x_hat=0.5 * (x1n + x2n), x1=x1n, x2=x2n, converged=converged, message=message, counts=C.as_dict(),
               rounds=rounds, inner_not_converged=inner_fail, d0=d0)
    return rec


# ---------------------------------------------------------------------------------------------------------------
# NEB (reconfig.jax.elastic_band.neb as it is)
# ---------------------------------------------------------------------------------------------------------------

def neb(energy, images, *, k, eps, cap, climb_after, dt, dt_max, max_move):
    images = jnp.asarray(images)
    m = images.shape[0] - 2
    max_iter = max(cap // m - 1, 1)
    r = _neb(energy, images, k=k, climb=True, tangent="improved", ftol=eps, climb_after=climb_after, dt=dt,
             dt_max=dt_max, max_move=max_move, max_iter=max_iter)
    C = Counts()
    C.grad = m * (r.iterations + 1)
    C.energy = 2
    x_hat = r.images[r.climbing] if r.climbing > 0 else r.saddle
    return dict(x_hat=np.asarray(x_hat), converged=bool(r.converged), message=r.message, counts=C.as_dict(),
                iterations=r.iterations, max_force=r.max_force, climb_started=r.climb_started,
                climbing=r.climbing, energies=np.asarray(r.energies).tolist(), images=np.asarray(r.images))


# ---------------------------------------------------------------------------------------------------------------
# the simplified string, L-BFGS relaxation
# ---------------------------------------------------------------------------------------------------------------

def _relax_in_plane(energy, history, x0, tau, max_iter, gtol, max_step, max_evals):
    """L-BFGS on the energy restricted to the hyperplane through x0 perpendicular to tau (fixed in a round)."""
    vg0 = jax.value_and_grad(energy)

    def vg(z):
        E, g = vg0(x0 + z)
        return E, g - jnp.dot(g, tau) * tau
    out = lbfgs_loop_counted(vg, jnp.zeros_like(x0), max_iter, gtol, max_step, history, max_evals)
    return (x0 + out[0],) + tuple(out[1:6])


@lru_cache(maxsize=None)
def _string_kernels(energy, history):
    f = (lambda x0, tau, max_iter, gtol, max_step, max_evals:
         _relax_in_plane(energy, history, x0, tau, max_iter, gtol, max_step, max_evals))
    return (jax.jit(jax.vmap(f, in_axes=(0, 0, None, None, None, None))), jax.jit(f),
            jax.jit(jax.vmap(jax.value_and_grad(energy))))


def _tangents(X):
    tau = X[2:] - X[:-2]
    return tau / np.linalg.norm(tau, axis=1, keepdims=True)


def string(energy, xa, xb, init, *, relax_iter, max_step, eps, cap, history=10, max_outer=100_000, batched=True):
    """The string method in its original form (E, Ren, Vanden-Eijnden, Phys. Rev. B 66, 052301, 2002): each round
    relaxes every interior image in the hyperplane perpendicular to the path (L-BFGS on the perpendicular force, at
    most ``relax_iter`` capped steps, to max |g_perp| <= eps), then respaces the images by arc length. End images
    stay at the minima. Converged when max |g_perp| <= eps at the respaced images (gradients counted).

    ``batched``: relax the images at once (vmap; the count is per image, as a loop over images would make it,
    although the batched loop also runs finished images until the last one finishes); False: one image at a time
    (the same algorithm; used by the tests to check the count)."""
    relax, one, vgb = _string_kernels(energy, history)
    if not batched:
        def relax(X0, T0, max_iter, gtol, max_step, max_evals):           # noqa: F811
            outs = [one(x, t, max_iter, gtol, max_step, max_evals) for x, t in zip(X0, T0)]
            return tuple(jnp.stack([o[j] for o in outs]) for j in range(6))
    C = Counts()
    X = np.array(init, float)
    X[0], X[-1] = xa, xb
    m = X.shape[0] - 2
    hist, converged, message = [], False, ""
    for it in range(1, max_outer + 1):
        left = cap - C.grad
        if left < 2 * m:
            message = "budget cap reached"
            break
        out = relax(jnp.asarray(X[1:-1]), jnp.asarray(_tangents(X)), relax_iter, eps, max_step,
                    max(left // m - 1, 1))
        C.grad += int(np.sum(np.asarray(out[5])))
        Xr = np.asarray(out[0])
        if not np.all(np.isfinite(np.asarray(out[1]))):
            message = "an image reached infinite energy"
            break
        X = reparameterize(np.vstack([xa[None], Xr, xb[None]]))
        E, G = vgb(jnp.asarray(X[1:-1]))
        C.grad += m
        E, G = np.asarray(E), np.asarray(G)
        tau = _tangents(X)
        gperp = G - np.sum(G * tau, axis=1, keepdims=True) * tau
        gp = float(np.max(np.abs(gperp)))
        hist.append(dict(it=it, gperp_max=gp, E_max=float(np.max(E)), i_max=int(np.argmax(E)) + 1, grads=C.grad))
        if not np.all(np.isfinite(E)):
            message = "an image reached infinite energy"
            break
        if gp <= eps:
            converged, message = True, "converged: perpendicular gradient below eps"
            break
    Es = np.asarray(jax.vmap(energy)(jnp.asarray(X)))
    C.energy += X.shape[0]
    i = int(np.argmax(Es[1:-1])) + 1
    return dict(x_hat=X[i], converged=converged, message=message, counts=C.as_dict(), iterations=len(hist),
                history=hist[-200:] if len(hist) > 200 else hist, history_len=len(hist), energies=Es.tolist(),
                images=X, highest=i)


# ---------------------------------------------------------------------------------------------------------------
# minimum-mode climb (reconfig.jax.saddle.climb, counted)
# ---------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _climb_kernels(energy, history):
    vg = jax.value_and_grad(energy)
    g_ = jax.grad(energy)

    def rayleigh(x, v0, max_iter, rtol):
        def hv(v):
            return jax.jvp(g_, (x,), (v,))[1]

        def vgR(v):
            Hv = hv(v)
            vv = jnp.dot(v, v)
            R = jnp.dot(v, Hv) / vv
            return R, 2.0 * (Hv - R * v) / vv
        r = jnp.sin(jnp.arange(1, x.size + 1, dtype=x.dtype) * 12.9898)
        scale = jnp.linalg.norm(hv(r)) / jnp.linalg.norm(r)
        v0 = v0 / jnp.linalg.norm(v0)
        v, R, gr, k, status, nev, _ = lbfgs_loop_counted(vgR, v0, max_iter, rtol * scale, 0.5, history,
                                                         max_iter + 1)
        w = v / jnp.linalg.norm(v)
        Hw = hv(w)
        lam = jnp.dot(w, Hw)
        return lam, w, nev + 2                     # + the scale and the final Rayleigh quotient

    def climb_steps(x0, tau, hist0, max_iter, gtol, max_step, E_max):
        def mod(g):
            return g - 2.0 * jnp.dot(g, tau) * tau
        E0, g0 = vg(x0)
        st0 = dict(x=x0, E=E0, g=g0, hist=hist0, k=jnp.int32(0),
                   status=jnp.where(jnp.max(jnp.abs(g0)) <= gtol, CONVERGED, RUNNING))

        def body(st):
            x, g, hist = st["x"], st["g"], st["hist"]
            h = mod(g)
            p = _direction(h, hist)
            good = jnp.all(jnp.isfinite(p)) & (jnp.dot(h, p) < 0) & _has_history(hist)
            p = jnp.where(good, p, -h)
            p = p * jnp.minimum(1.0, max_step / jnp.linalg.norm(p))
            En, gn = vg(x + p)
            s, y = p, mod(gn) - h
            ok = jnp.dot(s, y) > 1e-10 * jnp.linalg.norm(s) * jnp.linalg.norm(y)
            hist = _push(hist, s, y, ok)
            k = st["k"] + 1
            gmax = jnp.max(jnp.abs(gn))
            status = jnp.where(~jnp.isfinite(En) | (En > E_max), DIVERGED,
                     jnp.where(gmax <= gtol, CONVERGED, jnp.where(k >= max_iter, MAX_ITER, RUNNING)))
            bad = ~jnp.isfinite(En)
            return dict(x=jnp.where(bad, x, x + p), E=jnp.where(bad, st["E"], En), g=jnp.where(bad, g, gn),
                        hist=hist, k=k, status=status)
        st = lax.while_loop(lambda st: st["status"] == RUNNING, body, st0)
        return st["x"], st["E"], st["g"], st["k"], st["status"], st["hist"]
    return jax.jit(rayleigh), jax.jit(climb_steps)


def climb(energy, x0, u0, *, max_step, eps, cap, E_max, hessian=None, update_every=10, eig_iter=100,
          eig_rtol=1e-6, history=10, keep_overlap=0.99):
    """``hessian``: a counting sparse Hessian (structures.CountingSparseHessian): the softest mode is then exact at
    every refresh (inverse iteration on the factorised Hessian, warm-started at the previous mode and shift, as
    reconfig.jax.climb does with ``hessian=``); without it, Rayleigh-quotient L-BFGS on Hessian-vector products."""
    rayleigh, steps = _climb_kernels(energy, history)
    C = Counts()
    x = jnp.asarray(x0)
    tau = jnp.asarray(u0) / jnp.linalg.norm(u0)
    hist, total, message, converged = None, 0, "", False
    n = x.size
    lams = []
    trace = []
    shift = [None]

    def mode(x, tau):
        if hessian is None:
            lam, v, nh = rayleigh(x, tau, eig_iter, eig_rtol)
            C.hvp += int(nh)
            return float(lam), v
        lam, v, sigma = hessian.lowest_mode(x, v0=np.asarray(tau), sigma=shift[0], require_converged=False)
        shift[0] = lam - 0.5 * abs(lam) if lam < 0 else min(sigma, -1e-12)      # as reconfig.jax.climb
        return float(lam), jnp.asarray(v)

    while True:
        old = tau
        lam, v = mode(x, tau)
        v = jnp.where(jnp.dot(v, old) < 0, -v, v)
        lams.append(lam)
        if hist is None or abs(float(jnp.dot(old, v))) < keep_overlap:
            hist = empty_history(history, n)
        tau = v
        left = cap - C.grad
        hv = C.hvp + (0 if hessian is None else hessian.hvp_equivalent())
        if left <= 1 or hv >= cap:
            message = "budget cap reached" if left <= 1 else "budget cap reached (Hessian-vector products)"
            break
        out = steps(x, tau, hist, min(update_every, left - 1), eps, max_step, E_max)
        xn, En, gn, k, status, hist = out
        C.grad += int(k) + 1
        total += int(k)
        x = xn
        status = int(status)
        trace.append((total, float(En), float(jnp.max(jnp.abs(gn))), lam))     # record only (no effect on the run)
        if status == CONVERGED:
            # the common rule, with negative curvature along the mode (as in the small comparison)
            lam2, _ = mode(x, tau)
            lams.append(float(lam2))
            if float(lam2) < 0:
                converged, message = True, "converged: gradient below eps with negative curvature"
            else:
                message = "stopped at a point with no negative curvature"
            break
        if status == DIVERGED:
            message = ("left the model's valid range (infinite energy)" if not np.isfinite(float(En))
                       else "energy exceeded the cap E_A + 100 barrier")
            break
        if C.grad >= cap:
            message = "budget cap reached"
            break
    counts = C.as_dict()
    if hessian is not None:
        counts.update(hessians=hessian.assemblies, factorisations=hessian.factorisations,
                      hvp=counts["hvp"] + hessian.hvp_equivalent(), mode_fallbacks=getattr(hessian, "fallbacks", 0))
    return dict(x_hat=np.asarray(x), converged=converged, message=message, counts=counts, steps=total,
                curvature_history=lams[-50:], energy=float(En), grad_max=float(jnp.max(jnp.abs(gn))),
                trace=trace[-40:])


# ---------------------------------------------------------------------------------------------------------------
# gentlest ascent dynamics (forward Euler, as reconfig.single_ended.gentlest_ascent)
# ---------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _gad_kernel(energy):
    vg = jax.value_and_grad(energy)

    def chunk(x0, v0, n_steps, dt, max_step, gtol, E_max):
        def evalx(x, v):
            (E, g), (_, Hv) = jax.jvp(vg, (x,), (v,))
            return E, g, Hv
        E0, g0, Hv0 = evalx(x0, v0)
        st0 = dict(x=x0, v=v0, E=E0, g=g0, Hv=Hv0, k=jnp.int32(0), status=jnp.int32(RUNNING))

        def body(st):
            x, v, g, Hv = st["x"], st["v"], st["g"], st["Hv"]
            dx = dt * (-g + 2.0 * jnp.dot(g, v) * v)
            nrm = jnp.linalg.norm(dx)
            dx = dx * jnp.minimum(1.0, max_step / jnp.maximum(nrm, 1e-300))
            v = v - dt * (Hv - jnp.dot(v, Hv) * v)
            v = v / jnp.linalg.norm(v)
            x = x + dx
            E, g, Hv = evalx(x, v)
            k = st["k"] + 1
            curv = jnp.dot(v, Hv)
            gm = jnp.max(jnp.abs(g))
            status = jnp.where(~jnp.isfinite(E), DIVERGED, jnp.where(E > E_max, DIVERGED,
                     jnp.where(gm <= gtol, CONVERGED, jnp.where(k >= n_steps, MAX_ITER, RUNNING))))
            return dict(x=x, v=v, E=E, g=g, Hv=Hv, k=k, status=status.astype(jnp.int32))
        st = lax.while_loop(lambda s: s["status"] == RUNNING, body, st0)
        return st["x"], st["v"], st["E"], st["g"], st["Hv"], st["k"], st["status"]
    return jax.jit(chunk)


def gad(energy, x0, u0, *, dt, max_step, eps, cap, E_max, chunk_steps=20_000):
    run = _gad_kernel(energy)
    C = Counts()
    x, v = jnp.asarray(x0), jnp.asarray(u0) / jnp.linalg.norm(u0)
    total, message, converged = 0, "", False
    hist = []
    while True:
        left = cap - C.grad
        if left <= 1:
            message = "budget cap reached"
            break
        x, v, E, g, Hv, k, status = run(x, v, min(chunk_steps, left - 1), dt, max_step, eps, E_max)
        k, status = int(k), int(status)
        C.grad += k + 1
        C.hvp += k + 1
        total += k
        curv = float(jnp.dot(v, Hv))
        hist.append(dict(steps=total, E=float(E), grad_max=float(jnp.max(jnp.abs(g))), curvature=curv))
        if status == CONVERGED:
            if curv < 0:
                converged, message = True, "converged: gradient below eps with negative curvature"
            else:
                message = "stopped at a point with no negative curvature"
            break
        if status == DIVERGED:
            message = ("left the model's valid range (infinite energy)" if not np.isfinite(float(E))
                       else "energy exceeded the cap E_A + 100 barrier")
            break
        if C.grad >= cap:
            message = "budget cap reached"
            break
    return dict(x_hat=np.asarray(x), converged=converged, message=message, counts=C.as_dict(), steps=total,
                history=hist[-100:], energy=float(E), grad_max=float(jnp.max(jnp.abs(g))))


# ---------------------------------------------------------------------------------------------------------------
# the small comparison's own explicit forms (reconfig.single_ended.min_mode_climb, reconfig.string_method)
# ---------------------------------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def _vg_jit(energy):
    return jax.jit(jax.value_and_grad(energy))


def climb_explicit(energy, x0, u0, *, hessian, max_step, eps, cap, E_max, lam_max, dt_scale=0.5):
    """reconfig.single_ended.min_mode_climb (the small comparison's min-mode climb), with the exact softest mode at
    every step from the factorised sparse Hessian instead of a dense eigendecomposition: where the lowest curvature
    is positive, a step of length max_step uphill along the softest mode; where it is negative, the step
    (dt_scale / lambda_max) (-g + 2 (g.v) v), capped at max_step. lambda_max is the largest eigenvalue at the
    minima (the small version takes max |lambda| at the current point). Converged when max |g| <= eps with negative
    curvature."""
    vg = _vg_jit(energy)
    C = Counts()
    x = np.asarray(x0, float).copy()
    v_prev = np.asarray(u0, float) / np.linalg.norm(u0)
    shift = [None]
    lam0, message, converged, k = np.nan, "", False, 0
    lams = []
    while True:
        E, g = vg(jnp.asarray(x))
        C.grad += 1
        E, g = float(E), np.asarray(g)
        if not np.isfinite(E):
            message = "left the model's valid range (infinite energy)"
            break
        if E > E_max:
            message = "energy exceeded the cap E_A + 100 barrier"
            break
        lam0, v, sigma = hessian.lowest_mode(jnp.asarray(x), v0=v_prev, sigma=shift[0], require_converged=False)
        shift[0] = lam0 - 0.5 * abs(lam0) if lam0 < 0 else min(sigma, -1e-12)
        v = np.asarray(v)
        if v @ v_prev < 0:
            v = -v
        v_prev = v
        if k % 100 == 0:
            lams.append(float(lam0))
        if np.max(np.abs(g)) <= eps and lam0 < 0:
            converged, message = True, "converged: gradient below eps with negative curvature"
            break
        if C.grad >= cap or hessian.hvp_equivalent() >= cap:
            message = ("budget cap reached" if C.grad >= cap else "budget cap reached (Hessian-vector products)")
            break
        if lam0 > 0:
            s = np.sign(g @ v)
            dx = max_step * (s if s != 0 else 1.0) * v
        else:
            dx = (dt_scale / lam_max) * (-g + 2.0 * (g @ v) * v)
            nrm = np.linalg.norm(dx)
            if nrm > max_step:
                dx *= max_step / nrm
        x = x + dx
        k += 1
    counts = C.as_dict()
    counts.update(hessians=hessian.assemblies, factorisations=hessian.factorisations, hvp=hessian.hvp_equivalent(),
                  mode_fallbacks=getattr(hessian, "fallbacks", 0))
    return dict(x_hat=x, converged=converged, message=message, counts=counts, steps=k, lowest_eigenvalue=float(lam0),
                curvature_history=lams[-100:], energy=E, grad_max=float(np.max(np.abs(g))))


@lru_cache(maxsize=None)
def _euler_chunk(energy):
    vgb = jax.vmap(jax.value_and_grad(energy))

    def chunk(X, n_iter, dt, eps):
        """n_iter iterations of X <- respace(X - dt G) on the device; stops early when the largest displacement per
        unit time falls to eps."""
        def respace(P):
            seg = jnp.linalg.norm(P[1:] - P[:-1], axis=1)
            s = jnp.concatenate([jnp.zeros(1, P.dtype), jnp.cumsum(seg)])
            t = jnp.linspace(0.0, s[-1], P.shape[0])
            j = jnp.clip(jnp.searchsorted(s, t, side="right") - 1, 0, P.shape[0] - 2)
            w = ((t - s[j]) / jnp.where(seg[j] > 0, seg[j], 1.0))[:, None]
            out = (1 - w) * P[j] + w * P[j + 1]
            return out.at[0].set(P[0]).at[-1].set(P[-1])

        def body(st):
            X, k, vel, bad = st
            E, G = vgb(X[1:-1])
            Xn = respace(X.at[1:-1].add(-dt * G))
            veln = jnp.max(jnp.abs(Xn - X)) / dt
            badn = ~jnp.all(jnp.isfinite(E))
            return jnp.where(badn, X, Xn), k + 1, veln, badn

        def cond(st):
            X, k, vel, bad = st
            return (k < n_iter) & (vel > eps) & ~bad
        return lax.while_loop(cond, body, (X, jnp.int32(0), jnp.asarray(jnp.inf, X.dtype), jnp.asarray(False)))
    return jax.jit(chunk)


def string_euler(energy, init, *, dt, eps, cap, chunk=5000):
    """reconfig.string_method (the small comparison's simplified string): forward-Euler step dt of every interior
    image along -grad E, then respacing by arc length (the same linear respacing as reconfig.jax.reparameterize);
    end images held at the minima; converged when the largest image displacement per unit time is <= eps."""
    run = _euler_chunk(energy)
    C = Counts()
    X = jnp.asarray(init)
    m = X.shape[0] - 2
    vel, message, converged, its = np.inf, "", False, 0
    while True:
        left = cap - C.grad
        if left < m:
            message = "budget cap reached"
            break
        X, k, vel, bad = run(X, min(chunk, left // m), dt, eps)
        k = int(k)
        C.grad += m * k
        its += k
        vel = float(vel)
        if bool(bad):
            message = "an image reached infinite energy"
            break
        if vel <= eps:
            converged, message = True, "converged: string velocity below eps"
            break
    Es = np.asarray(jax.vmap(energy)(X))
    C.energy += X.shape[0]
    i = int(np.argmax(Es[1:-1])) + 1
    X = np.asarray(X)
    return dict(x_hat=X[i], converged=converged, message=message, counts=C.as_dict(), iterations=its, velocity=vel,
                energies=Es.tolist(), images=X, highest=i)
