"""Part 3: survey methods on the transition state at fixed volume of the thick roller cap (eta = 8.5, theta = 60 deg,
4 elements through the thickness), at a chosen ratio of bulk to shear modulus kappa/mu.

The volume constraint is eliminated exactly for the methods that need an unconstrained energy (methods.Reduced);
the bordered Newton, the probe and the path keep the pressure as a Lagrange multiplier. Path methods and the first
climb run in coordinates z with y = y_A + L^-T z, L L^T the Hessian of E_red at the stable state A (a fixed linear
change of variables; stationary points and energies do not depend on it, minimum energy paths do). The reference
transition state S is the crossing of the pressure-volume path with V = V0, refined by bordered Newton (index 1 on
the constraint). Each row records whether a failure is a failure of the method on this problem or of its set-up
(start, coordinates or parameters chosen here); a set-up that is corrected appears as a new row.

Costs: every evaluation is counted by kind and converted into gradients of the full model with the ratios
measured once by studies/cost.py (results/cost.json).

Run from the example folder: PYTHONPATH=../../src python compare_methods.py --kappa 1e4 [--seeds 3]
(7 to 11 min per value of kappa on a loaded machine, one thread). Writes results/methods_kappa<kappa>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
from scipy.linalg import solve_triangular

from reconfig import Landscape, bitss, neb, refine_saddle
from reconfig.volume_control import constrained_newton, residual_tolerance

from caps import single_cap
from landscape import energy_vs_pole, pole_y, states_at_volume
from methods import CountingSolid, Reduced, climb_softest, string_simplified

HERE = Path(__file__).resolve().parent
V0 = 0.70
CLIMB_STEP = 0.005          # step cap of the climb in original coordinates (units of R)


class Pre:
    """Coordinates z with y = y_A + L^-T z (L L^T = Hessian of E_red at y_A); counts go to ``red.count``."""

    def __init__(self, red, yA):
        self.red, self.yA = red, yA
        self.L = np.linalg.cholesky(np.asarray(red.h(yA)))

    def y(self, z):
        return self.yA + solve_triangular(self.L.T, z, lower=False)

    def z(self, y):
        return self.L.T @ (y - self.yA)

    def E(self, z):
        return self.red.E(self.y(z))

    def G(self, z):
        return solve_triangular(self.L, self.red.G(self.y(z)), lower=True)

    def HV(self, z, v):
        return solve_triangular(self.L, self.red.HV(self.y(z), solve_triangular(self.L.T, v, lower=False)), lower=True)

    def landscape(self):
        return Landscape(self.E, self.G, None)


def outcome(red, y, ref, tol_E):
    """Success: the end point is an index-1 stationary point with the reference energy."""
    g = np.max(np.abs(np.asarray(red.g(y))))
    w = np.linalg.eigvalsh(np.asarray(red.h(y)))
    idx = int(np.sum(w < 0))
    dE = float(red.e(y)) - ref["E"]
    ok = (idx == 1) and abs(dE) <= tol_E and np.isfinite(g)
    return dict(success=bool(ok), dE=dE, index=idx, grad_max=float(g), dist=float(np.linalg.norm(y - ref["y"])))


def _string(pre, init, **kw):
    class _Z:
        def E(self, z):
            return pre.E(z)

        def G(self, z):
            return pre.G(z)
    return string_simplified(_Z(), init[0], init[-1], n_images=len(init), initial=init, **kw)


def _climb_z(pre, z0, rng, **kw):
    class _Z:
        def E(self, z):
            return pre.E(z)

        def G(self, z):
            return pre.G(z)

        def HV(self, z, v):
            return pre.HV(z, v)
    return climb_softest(_Z(), z0, rng=rng, **kw)


def run(seeds=3, kappa=1e4):
    t0 = time.time()
    factors = json.loads((HERE / "results" / "cost.json").read_text())["in_fe_gradients"]
    r, d = single_cap("thick_roller", nt=4, kappa=kappa)
    s0, m, path, ev = d["solid"], d["mesh"], d["path"], d["events"]
    if not ev["M"]["V"] < V0 < ev["L"]["V"]:
        raise ValueError(f"V0 = {V0} is outside (V_M, V_L) = ({ev['M']['V']:.3f}, {ev['L']['V']:.3f}) at kappa {kappa}")
    A, S, B = states_at_volume(s0, path, V0)
    red = Reduced(s0, V0, S["q"])
    yA, yS, yB = red.y_of(A["q"]), red.y_of(S["q"]), red.y_of(B["q"])
    ref = dict(E=S["E"], y=yS)
    barrier = S["E"] - A["E"]
    tol_E = 1e-6 * barrier
    n = red.n
    pre = Pre(red, yA)
    zA, zB = pre.z(yA), pre.z(yB)
    line = [float(red.e((1 - t) * yA + t * yB) - A["E"]) for t in np.linspace(0, 1, 11)]
    tol_g = residual_tolerance(s0, 4 / 8.5 ** 2)
    amp = np.sqrt(0.2 * barrier / n)       # random z-perturbation: energy increase about 0.1 barrier at A
    rows = []

    def solid():
        return CountingSolid(s0, red.count)

    def record(method, setup, seed, constraint, y_end, message, t_start, failure_kind):
        c = red.count
        row = dict(method=method, setup=setup, seed=seed, constraint=constraint, kappa=kappa,
                   counts=dict(c.__dict__), cost_fe_gradients=float(c.total(factors)), seconds=time.time() - t_start,
                   message=message)
        if y_end is not None and np.all(np.isfinite(y_end)):
            row.update(outcome(red, y_end, ref, tol_E))
        else:
            row.update(success=False)
        row["failure_kind"] = "-" if row["success"] else failure_kind
        rows.append(row)
        print(json.dumps({k: (round(v, 9) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)

    def newton_red(y0):
        ys, conv = refine_saddle(red.landscape(), y0, gtol=1e-9)
        return (ys if conv else None), conv

    # drag start: equilibria at fixed volume with the pole held at 5 equally spaced values between A and B
    red.reset(); t = time.time()
    prof = energy_vs_pole(solid(), m, path, V0, q_start=A["q"], p_start=A["p"], direction=-1.0,
                          y_stop=pole_y(s0, m, B["q"]) - 0.02)
    targets = np.linspace(pole_y(s0, m, A["q"]), pole_y(s0, m, B["q"]), 7)[1:-1]
    drag = np.array([yA] + [red.y_of(prof["Q"][int(np.argmin(np.abs(prof["y"] - yt)))]) for yt in targets] + [yB])
    drag_E = [float(red.e(y) - A["E"]) for y in drag]
    k = int(np.argmax(drag_E))
    record("drag start (5 images, pole held at fixed volume)", "shared start of the path methods", 0,
           "Lagrange multiplier", None, f"image energies - E_A: {np.round(drag_E, 7).tolist()}", t, "start only")
    tt = np.linspace(0, 1, 11)[:, None]

    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        # ---- NEB, repository defaults (k = 1, dt = 0.05, dt_max = 0.5), straight start in z
        red.reset(); t = time.time()
        imgs = (1 - tt) * zA + tt * zB
        imgs[1:-1] += amp * rng.standard_normal(imgs[1:-1].shape)
        res = neb(pre.landscape(), imgs, k=1.0, climb=True, ftol=1e-6, max_iter=3000)
        finite = bool(np.all(np.isfinite(res.energies)))
        y_end = newton_red(pre.y(res.saddle))[0] if finite else None
        record("NEB + Newton", "repository defaults, straight start", seed, "eliminated (E_red)", y_end,
               (res.message or "converged") + f"; {res.iterations} iterations", t,
               "set-up: default step and spring constant (absolute units) send images out of the valid range"
               if not finite else "method")
        # ---- NEB, repository defaults, drag start
        red.reset(); t = time.time()
        zd = np.array([pre.z(y) for y in drag])
        zd[1:-1] += amp * rng.standard_normal(zd[1:-1].shape)
        res = neb(pre.landscape(), zd, k=1.0, climb=True, ftol=1e-6, max_iter=5000)
        finite = bool(np.all(np.isfinite(res.energies)))
        y_end = newton_red(pre.y(res.saddle))[0] if finite else None
        record("NEB + Newton", "repository defaults, drag start", seed, "eliminated (E_red)", y_end,
               (res.message or "converged") + f"; {res.iterations} iterations, largest force {res.max_force:.2e}", t,
               "set-up: default step and spring constant (absolute units) send images out of the valid range"
               if not finite else "method")
        # ---- NEB with the spring and step scaled to this landscape (corrected set-up), drag start
        red.reset(); t = time.time()
        zd = np.array([pre.z(y) for y in drag])
        spacing = float(np.mean(np.linalg.norm(np.diff(zd, axis=0), axis=1)))
        zd[1:-1] += amp * rng.standard_normal(zd[1:-1].shape)
        res = neb(pre.landscape(), zd, k=barrier / spacing ** 2, climb=True, ftol=1e-6 * barrier / spacing,
                  max_iter=5000, dt=0.01, dt_max=0.1, climb_after=1e-2 * barrier / spacing)
        finite = bool(np.all(np.isfinite(res.energies)))
        y_end = newton_red(pre.y(res.saddle))[0] if finite else None
        record("NEB + Newton", "spring = barrier / spacing^2, dt 0.01, drag start (corrected set-up)", seed,
               "eliminated (E_red)", y_end,
               (res.message or "converged") + f"; {res.iterations} iterations, largest force {res.max_force:.2e}", t,
               "method")
        # ---- simplified string with L-BFGS images, drag start
        red.reset(); t = time.time()
        zd = np.array([pre.z(y) for y in drag])
        zd[1:-1] += amp * rng.standard_normal(zd[1:-1].shape)
        Zs, Es, hist = _string(pre, zd, n_steps=30, relax_iter=20, max_step=0.5)
        y_end, conv = newton_red(pre.y(Zs[int(np.argmax(Es))]))
        record("string + Newton", "7 images (drag start), 30 iterations of 20 L-BFGS steps", seed,
               "eliminated (E_red)", y_end, f"highest image {hist[0]:.4g} -> {hist[-1]:.4g}", t, "method")
        # ---- BITSS between the drag images on either side of the highest one
        red.reset(); t = time.time()
        try:
            out = bitss(pre.landscape(), pre.z(drag[k - 1]) + amp * rng.standard_normal(n),
                        pre.z(drag[k + 1]) + amp * rng.standard_normal(n), refine=False, maxiter=200,
                        dist_rtol=1e-4)
            y_end, conv = newton_red(pre.y(out.midpoint))
            msg = f"{len(out.history)} rounds"
        except Exception as e:  # noqa: BLE001
            y_end, msg = None, repr(e)[:160]
        record("BITSS + Newton", "between the drag images next to the highest", seed, "eliminated (E_red)", y_end,
               msg, t, "method")
        # ---- climb along the softest mode, coordinates preconditioned at A
        red.reset(); t = time.time()
        zc, conv, its, lam = _climb_z(pre, zA + amp * rng.standard_normal(n), rng, gtol=1e-6, max_step=0.5,
                                      update_every=20, max_iter=5000)
        y_end, nconv = newton_red(pre.y(zc))
        record("climb + Newton", "coordinates preconditioned at A, start at A", seed, "eliminated (E_red)", y_end,
               f"{its} steps, lowest eigenvalue {lam:.3g}", t,
               "set-up: in these coordinates every direction at A has curvature 1, so the softest mode is arbitrary")
        # ---- climb in the original coordinates, exact mode, pushed along the softest mode at A (corrected set-up)
        red.reset(); t = time.time()
        w_A, U_A = np.linalg.eigh(np.asarray(red.h(yA)))
        red.count.hess += 1
        cc = rng.standard_normal(20)
        dy = U_A[:, :20] @ (cc / np.sqrt(w_A[:20]))
        dy *= np.sqrt(0.2 * barrier / np.sum(cc ** 2))
        push = (1 if seed % 2 == 0 else -1) * np.sqrt(barrier / w_A[0]) * U_A[:, 0]
        yc, conv, its, lam = climb_softest(red, yA + push + dy, v0=U_A[:, 0], gtol=1e-7, max_step=CLIMB_STEP,
                                           update_every=20, max_iter=6000, rng=rng, mode_solver="dense")
        y_end, nconv = newton_red(yc)
        record("climb + Newton", "original coordinates, exact mode every 20 steps, start pushed along the softest "
               "mode at A (corrected set-up)", seed, "eliminated (E_red)", y_end,
               f"{its} steps, lowest eigenvalue {lam:.3g}", t, "method")
        # ---- bordered Newton (exact constraint) from the straight-line midpoint and from the highest drag image
        for label, y0, kind in (("straight-line midpoint", 0.5 * (yA + yB), "set-up: start far outside the basin"),
                                ("highest drag image", drag[k], "method: small basin of convergence")):
            red.reset(); t = time.time()
            q0 = red.q_of(y0 + solve_triangular(pre.L.T, amp * rng.standard_normal(n), lower=False))
            try:
                q, p, _, it, _ = constrained_newton(solid(), q0, S["p"], V0, gtol=tol_g, max_iter=40)
                y_end, msg = red.y_of(q), f"converged in {it} iterations"
            except Exception as e:  # noqa: BLE001
                y_end, msg = None, repr(e)[:160]
            record("bordered Newton", f"from the {label}, randomly perturbed", seed, "Lagrange multiplier", y_end,
                   msg, t, kind)

    # ---- BITSS from the two stable shapes (straight start), once
    red.reset(); t = time.time()
    try:
        out = bitss(pre.landscape(), zA, zB, refine=False, maxiter=200, dist_rtol=1e-4)
        y_end, conv = newton_red(pre.y(out.midpoint))
        msg = f"{len(out.history)} rounds"
    except Exception as e:  # noqa: BLE001
        y_end, msg = None, repr(e)[:160]
    record("BITSS + Newton", "from the two stable shapes (straight start)", 0, "eliminated (E_red)", y_end, msg, t,
           "method")
    # ---- probe at fixed volume (pole held) and bordered Newton from the profile's maximum
    red.reset(); t = time.time()
    prof = energy_vs_pole(solid(), m, path, V0, q_start=A["q"], p_start=A["p"], direction=-1.0,
                          y_stop=pole_y(s0, m, B["q"]) - 0.05)
    j = int(np.argmax(prof["E"]))
    q, p, _, it, _ = constrained_newton(solid(), prof["Q"][j], prof["p"][j], V0, gtol=tol_g)
    record("probe at fixed volume + bordered Newton", "pole held, volume held (continuation)", 0,
           "Lagrange multiplier", red.y_of(q), f"{len(prof['y'])} probe points, Newton {it} iterations", t, "-")
    # ---- the pressure-volume path itself (computed in Part 1): its crossing with V = V0
    red.reset(); t = time.time()
    red.count.fe_grad += path.n_grad
    red.count.fe_energy += path.n_grad
    red.count.fe_hess += path.n_hess
    record("pressure-volume path, crossing V = V0", "the path of Part 1 (continuation in the volume)", 0,
           "volume along the path", yS, "stationary points at fixed volume on the branch connected to rest", t, "-")

    out = dict(V0=V0, kappa=kappa, barrier_A_to_B=barrier, barrier_B_to_A=S["E"] - B["E"], n_unknowns=n,
               tol_E=tol_E, straight_line_energy_minus_EA=line, straight_line_max_over_barrier=max(line) / barrier,
               perturbation_amplitude_z=amp, cost_factors=factors, rows=rows, seconds=time.time() - t0,
               V_L=ev["L"]["V"], V_M=ev["M"]["V"])
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"methods_kappa{kappa:.0e}.json").write_text(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--kappa", type=float, default=1e4)
    a = ap.parse_args()
    run(a.seeds, a.kappa)
