"""Where the unfolded creased ring loses stability, and the branch of transition states (Part 2.1).

    python studies/crease_ts.py 8

1. The unfolded branch from the sweep (results/sweep_creases_N<N>.json, last state) is followed upwards with Newton
   steps at fixed crease angle (steps of 2 deg, each from the previous state); the index is counted at every angle.
   Where it first becomes positive, bisection on the index (Newton at the mid angle) locates the loss of
   stability phi_c to 1e-3 deg. (Pseudo-arclength continuation through this point is slow: at a symmetric
   pitchfork its bordered system is singular.)
2. Just below phi_c the climb along the softest mode (reconfig.jax.climb, exact sparse Hessian) from the unfolded
   minimum reaches the transition state; Newton steps finish it; its index is counted.
3. The transition state is followed in phi by continuation, down until its branch folds or ends, and up to phi_c.
4. Barriers along it: E_TS - E_unfolded (unfolded energies from step 1, interpolated) and E_TS - E_folded (folded
   energies from results/folded_N<N>.json, interpolated).

Writes results/crease_ts_N<N>.json and the states to $META_RIBBON_STATES.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
STATES = Path(os.environ.get("META_RIBBON_STATES", HERE / "states"))
STATES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import jax.numpy as jnp  # noqa: E402

import reconfig.jax as rj  # noqa: E402
from reconfig.jax.hessian import SparseHessian, count_below  # noqa: E402
from reconfig.jax.newton import newton_stationary  # noqa: E402

from ring import Ring  # noqa: E402
from states import load_state  # noqa: E402
from paths import branch, shape_measures  # noqa: E402
from branches import summarise  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int)
    ap.add_argument("--step", type=float, default=2.0)
    ap.add_argument("--top", type=float, default=165.0)
    ap.add_argument("--resume", action="store_true", help="start from the stored unfolded states (crease_ts_N<N>_A.npz)")
    ap.add_argument("--W", type=float, default=100.0)
    ap.add_argument("--folds", type=int, default=2, help="stop the continuation through the fold after this many folds")
    a = ap.parse_args()
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:6.0f} s] {s}", flush=True)

    R = Ring("creases", a.N, W=a.W)
    wt = "" if a.W == 100 else f"_W{a.W:g}"
    gt = 1e-6 * (a.W / 100.0) ** 3
    sw = json.loads((HERE / "results" / f"sweep_creases_N{a.N}{wt}.json").read_text())
    st = load_state(f"sweep_creases_N{a.N}{wt}_states.npz")
    phis = st["phi"]
    k_last = int(np.argmax(phis))
    x, lam = np.asarray(st["states"][k_last]), float(phis[k_last])

    def newton_at(x0, phi):
        r = newton_stationary(R.energy, jnp.asarray(x0), R.plan, args=(jnp.float64(0.0), jnp.float64(phi)),
                              gtol=gt, max_steps=30)
        idx = int(count_below(R.hessian(r.x, 0.0, phi), 0.0)) if r.converged else -1
        return np.asarray(r.x), bool(r.converged), idx

    A = dict(lam=[lam], E=[R.shell_E(x, 0.0, lam)], index=[0])
    states_A = [x]
    if a.resume and (STATES / f"crease_ts_N{a.N}{wt}_A.npz").exists():
        z = load_state(f"crease_ts_N{a.N}{wt}_A.npz")
        states_A = list(z["x"])
        A = json.loads((HERE / "results" / f"crease_ts_N{a.N}{wt}.json").read_text())["A"]
        x, lam = np.asarray(states_A[-1]), float(A["lam"][-1])
        log(f"resumed: unfolded branch stored up to {np.rad2deg(lam):.2f} deg")
    else:
        log(f"unfolded branch from {np.rad2deg(lam):.1f} deg (sweep), E {A['E'][0]:.4f}")
    phi_c = None
    newton_failed = False
    while not a.resume and lam < np.deg2rad(a.top):
        lam_n = lam + np.deg2rad(a.step)
        xn, conv, idx = newton_at(x, lam_n)
        if not conv:
            log(f"  Newton did not converge at {np.rad2deg(lam_n):.2f} deg: the branch may fold below this angle")
            newton_failed = True
            break
        E = R.shell_E(xn, 0.0, lam_n)
        if idx > 0:
            lo, hi, xlo, xhi = lam, lam_n, x, xn
            for _ in range(11):
                mid = 0.5 * (lo + hi)
                xm, cm, im = newton_at(0.5 * (xlo + xhi), mid)
                if not cm:
                    break
                if im == 0:
                    lo, xlo = mid, xm
                else:
                    hi, xhi = mid, xm
            phi_c = (lo, hi)
            A["phi_c_bracket"] = [lo, hi]
            A["E_at_phi_c"] = R.shell_E(xlo, 0.0, lo)
            log(f"  index {idx} at {np.rad2deg(lam_n):.2f} deg (E {E:.4f}); loss of stability in "
                f"[{np.rad2deg(lo):.4f}, {np.rad2deg(hi):.4f}] deg, E {A['E_at_phi_c']:.4f}")
            states_A.append(xlo)
            A["lam"].append(lo)
            A["E"].append(A["E_at_phi_c"])
            A["index"].append(0)
            break
        x, lam = xn, lam_n
        A["lam"].append(lam)
        A["E"].append(E)
        A["index"].append(idx)
        states_A.append(x)
    if a.resume or newton_failed:
        # through the fold: arclength continuation from the last stable state; past the fold the branch returns
        # as the unstable branch, followed down until it leaves the range or meets another event
        log(f"continuation through the fold from {np.rad2deg(lam):.2f} deg")
        bF = branch(R, x, lam, 0.0, control="phi", direction=1.0, lam_min=np.deg2rad(15.0),
                    lam_max=np.deg2rad(a.top), ds=0.005, ds_max=0.03, max_points=500, gtol=gt, stop_after_folds=a.folds)
        idx = bF.index
        log(f"  {len(bF.lam)} points, {np.rad2deg(bF.lam[0]):.2f} -> {np.rad2deg(bF.lam[-1]):.2f} deg, index changes at "
            + ", ".join(f"{np.rad2deg(bF.lam[i]):.3f} ({idx[i - 1]}->{idx[i]})" for i in range(1, len(idx))
                        if idx[i] != idx[i - 1])
            + f"; folds {[(round(float(np.rad2deg(q['lam'])), 4), round(q['energy'], 4), q['index']) for q in bF.folds]}; "
            f"{bF.message}; {bF.evaluations} evaluations, {bF.wall:.0f} s")
        np.savez_compressed(STATES / f"crease_ts_N{a.N}{wt}_fold.npz", x=bF.x, lam=bF.lam)
        A["fold_branch"] = summarise(R, bF, "phi", 0.0)
        out = dict(N=a.N, A=A)
        out["seconds"] = time.time() - t0
        (HERE / "results" / f"crease_ts_N{a.N}{wt}.json").write_text(json.dumps(out, indent=1))
        log("done")
        return
    out = dict(N=a.N, A=A)
    np.savez_compressed(STATES / f"crease_ts_N{a.N}{wt}_A.npz", x=np.asarray(states_A), lam=np.asarray(A["lam"]))
    (HERE / "results" / f"crease_ts_N{a.N}{wt}.json").write_text(json.dumps(out, indent=1))
    if phi_c is None:
        log("the unfolded branch stays stable in range")
        return
    # 2. the transition state just below phi_c
    found = None
    for dlam in (2.0, 4.0, 1.0):
        lam_ts = phi_c[0] - np.deg2rad(dlam)
        j = int(np.argmin(np.abs(np.asarray(A["lam"]) - lam_ts)))
        xA, convA, iA = newton_at(states_A[j], lam_ts)
        args = (jnp.float64(0.0), jnp.float64(lam_ts))

        def energy_fixed(xx, args=args):
            return R.energy(xx, *args)

        Hf = SparseHessian(energy_fixed, R.plan, backend="scipy")
        w, V, idx0 = Hf.lowest(jnp.asarray(xA), k=3)
        log(f"TS search at {np.rad2deg(lam_ts):.3f} deg: unfolded E {R.shell_E(xA, 0.0, lam_ts):.5f}, index {idx0}, "
            f"lowest {np.round(w, 5).tolist()}")
        for sgn in (1.0, -1.0):
            v = sgn * V[:, 0]
            r, lam_min, vv = rj.climb(energy_fixed, jnp.asarray(np.asarray(xA) + 0.02 * R.w * v / np.max(np.abs(v))),
                                      v, hessian=Hf, gtol=1e-4, max_step=0.2 * R.cell, update_every=20, max_iter=3000)
            xs, conv, ix = newton_at(r.x, lam_ts)
            log(f"  climb {'+' if sgn > 0 else '-'}: {r.message}, {r.iterations} steps; Newton {conv}, index {ix}, "
                f"E {R.shell_E(xs, 0.0, lam_ts) if conv else float('nan'):.5f}")
            if conv and ix == 1:
                found = (xs, lam_ts)
                break
        if found:
            break
    if not found:
        log("no transition state found")
        return
    xts, lam_ts = found
    out["TS_seed"] = dict(phi=lam_ts, E=R.shell_E(xts, 0.0, lam_ts))
    # 3. follow it
    for d, nm in ((-1.0, "TS_down"), (1.0, "TS_up")):
        bT = branch(R, xts, lam_ts, 0.0, control="phi", direction=d, lam_min=np.deg2rad(5.0),
                    lam_max=phi_c[1] + np.deg2rad(1.0), ds=0.01, ds_max=0.03, max_points=500, gtol=1e-6,
                    stop_after_folds=1)
        out[nm] = summarise(R, bT, "phi", 0.0)
        idx = bT.index
        log(f"  {nm}: {len(bT.lam)} points, {np.rad2deg(bT.lam[0]):.2f} -> {np.rad2deg(bT.lam[-1]):.2f} deg, index "
            f"changes at " + ", ".join(f"{np.rad2deg(bT.lam[i]):.3f} ({idx[i - 1]}->{idx[i]})" for i in range(1, len(idx))
                                     if idx[i] != idx[i - 1])
            + f"; folds {[round(float(np.rad2deg(q['lam'])), 3) for q in bT.folds]}; {bT.message}; {bT.evaluations} "
            f"evaluations, {bT.wall:.0f} s")
        np.savez_compressed(STATES / f"crease_ts_N{a.N}{wt}_{nm}.npz", x=bT.x, lam=bT.lam)
        (HERE / "results" / f"crease_ts_N{a.N}{wt}.json").write_text(json.dumps(out, indent=1))
    out["seconds"] = time.time() - t0
    (HERE / "results" / f"crease_ts_N{a.N}{wt}.json").write_text(json.dumps(out, indent=1))
    log("done")


if __name__ == "__main__":
    main()
