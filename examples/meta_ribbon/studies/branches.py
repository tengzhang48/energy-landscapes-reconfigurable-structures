"""Branches of stationary shapes in one fold angle, with their stability index (Part 2.1 of the example).

    python studies/branches.py creases 8      # unfolded and folded branches, and the transition-state branch
    python studies/branches.py creases 6
    python studies/branches.py kinks 8        # the stable branch in psi (no jump expected: tested)

1. The stable branches found by the sweep (results/sweep_<kind>_N<N>.json and its states) are followed by
   pseudo-arclength continuation through the point where they lose stability; the index is counted at every point
   and folds of the branch are located.
2. Transition states: just below the angle where the unfolded branch loses stability, the climb along the softest
   mode from the unfolded minimum (reconfig.jax.climb with the exact sparse Hessian) reaches the nearby
   transition state; Newton steps finish it and its index is counted. That state is then followed in the angle in
   both directions, which traces the branch of transition states between the two stable branches.
3. Barriers: on the transition-state branch, E_TS - E_unfolded and E_TS - E_folded, with the stable energies at the
   same angle from Newton steps started at the nearest stable state of step 1.

Writes results/branches_<kind>_N<N>.json (and the states to $META_RIBBON_STATES).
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
from reconfig.jax.hessian import SparseHessian, count_below, sparse_hessian, sparse_lowest_eigenvalues  # noqa: E402
from reconfig.jax.newton import newton_stationary  # noqa: E402

from ring import Ring  # noqa: E402
from states import load_state  # noqa: E402
from paths import branch, describe, relax, shape_measures  # noqa: E402


def load_sweep(kind, N, tag=""):
    name = f"sweep_{kind}_N{N}{tag}"
    rec = json.loads((HERE / "results" / f"{name}.json").read_text())
    st = load_state(f"{name}_states.npz")
    return rec, st["states"], st["psi"], st["phi"]


def summarise(R, b, control, other):
    """Energies of the strip, shape measures and index along a continuation result."""
    out = dict(lam=b.lam.tolist(), index=b.index.tolist(), t_lam=b.t_lam.tolist(), message=b.message,
               evaluations=int(b.evaluations), wall=float(b.wall),
               folds=[dict(lam=float(f["lam"]), energy=float(f.get("energy", np.nan)),
                           index=int(f.get("index", -1)), located=bool(f.get("located", False))) for f in b.folds])
    E, rg = [], []
    for x, lam in zip(b.x, b.lam):
        psi, phi = (other, lam) if control == "phi" else (lam, other)
        E.append(R.shell_E(x, psi, phi))
        rg.append(shape_measures(R, x)["rg"])
    out["E"], out["rg"] = E, rg
    return out


def newton_at(R, x0, psi, phi, gtol=1e-6):
    r = newton_stationary(R.energy, jnp.asarray(x0), R.plan, args=(jnp.float64(psi), jnp.float64(phi)),
                          gtol=gtol, max_steps=40)
    idx = int(count_below(R.hessian(r.x, psi, phi), 0.0)) if r.converged else -1
    return np.asarray(r.x), bool(r.converged), idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["creases", "kinks"])
    ap.add_argument("N", type=int)
    ap.add_argument("--start", type=float, default=40.0, help="angle (deg) of the stable state to start from")
    ap.add_argument("--only-A", action="store_true", help="stop after the stable branch of the sweep's first state")
    a = ap.parse_args()
    control = "phi" if a.kind == "creases" else "psi"
    R = Ring(a.kind, a.N, start="flat" if a.kind == "creases" else "band")
    rec, states, psis, phis = load_sweep(a.kind, a.N)
    ang = phis if control == "phi" else psis
    recs = rec["records"]
    n_up = int(np.argmax(ang)) + 1                       # the sweep goes up (and possibly back down)
    t0 = time.time()
    out = dict(kind=a.kind, N=a.N, W=R.W, n_w=R.n_w, M=R.M, n_unknowns=R.n_free)

    def log(s):
        print(f"[{time.time() - t0:6.0f} s] {s}", flush=True)

    # 1a. the branch of the sweep's first stable state, followed upwards through its loss of stability
    i0 = int(np.argmin(np.abs(np.rad2deg(ang[:n_up]) - a.start)))
    lam0 = float(ang[i0])
    log(f"branch A from {np.rad2deg(lam0):.1f} deg upwards")
    bA = branch(R, states[i0], lam0, 0.0, control=control, direction=1.0, lam_max=np.deg2rad(165.0),
                ds=0.02, ds_max=0.04, max_points=400, gtol=1e-6)
    out["A_up"] = summarise(R, bA, control, 0.0)
    log(f"  {len(bA.lam)} points, index changes at " + ", ".join(
        f"{np.rad2deg(bA.lam[k]):.2f}" for k in range(1, len(bA.lam)) if bA.index[k] != bA.index[k - 1])
        + f"; folds at {[round(float(np.rad2deg(f['lam'])), 2) for f in bA.folds]}; {bA.message}")
    if a.kind == "kinks":
        bA2 = branch(R, states[i0], lam0, 0.0, control=control, direction=-1.0, lam_min=0.0, ds=0.02, ds_max=0.04,
                     max_points=200, gtol=1e-6)
        out["A_down"] = summarise(R, bA2, control, 0.0)
        log(f"  downwards: {len(bA2.lam)} points, indices {sorted(set(bA2.index.tolist()))}")
        (HERE / "results" / f"branches_{a.kind}_N{a.N}.json").write_text(json.dumps(out, indent=1))
        return
    np.savez_compressed(STATES / f"branches_{a.kind}_N{a.N}_A.npz", A=bA.x, lamA=bA.lam)
    (HERE / "results" / f"branches_{a.kind}_N{a.N}.json").write_text(json.dumps(out, indent=1))

    if a.only_A:
        log("done (only the first branch)")
        return
    # 2. transition state near the end of the stable part of A
    kA = [k for k in range(1, len(bA.lam)) if bA.index[k - 1] == 0 and bA.index[k] > 0]
    if not kA:
        log("branch A does not lose stability in range: no transition-state branch started")
        return
    k = kA[0]
    lam_c = float(bA.lam[k - 1])
    lam_ts = lam_c - np.deg2rad(2.0)
    kk = int(np.argmin(np.abs(bA.lam[:k] - lam_ts)))
    lam_ts = float(bA.lam[kk])
    xA = bA.x[kk]
    args = (jnp.float64(0.0), jnp.float64(lam_ts))

    def energy_fixed(x):
        return R.energy(x, *args)

    Hf = SparseHessian(energy_fixed, R.plan, backend="scipy")
    w, V, idx = Hf.lowest(jnp.asarray(xA), k=3)
    log(f"TS search at phi = {np.rad2deg(lam_ts):.2f} deg: lowest eigenvalues of A {np.round(w, 6).tolist()}, index {idx}")
    found = []
    for sgn in (+1.0, -1.0):
        v = sgn * V[:, 0]
        x_start = np.asarray(xA) + 0.02 * R.w * v / np.max(np.abs(v))
        r, lam_min, vv = rj.climb(energy_fixed, jnp.asarray(x_start), v, hessian=Hf, gtol=1e-4,
                                  max_step=0.2 * R.cell, update_every=20, max_iter=4000)
        xs, conv, ix = newton_at(R, r.x, 0.0, lam_ts)
        E_ts = R.shell_E(xs, 0.0, lam_ts) if conv else np.nan
        log(f"  climb {'+' if sgn > 0 else '-'}: {r.message}, {r.iterations} steps; Newton converged {conv}, "
            f"index {ix}, E {E_ts:.5f} (E_A {R.shell_E(xA, 0.0, lam_ts):.5f})")
        if conv and ix == 1:
            found.append(xs)
    if not found:
        log("no index-1 state found by the climb")
        return
    xts = found[0]
    out["TS_seed"] = dict(phi=lam_ts, E=R.shell_E(xts, 0.0, lam_ts), E_A=R.shell_E(xA, 0.0, lam_ts))
    # 3. follow the transition state in phi: down to where it meets the folded branch (a fold of this branch),
    #    and up to where it meets the unfolded branch
    res = {}
    for d, nm in ((-1.0, "TS_down"), (1.0, "TS_up")):
        bT = branch(R, xts, lam_ts, 0.0, control=control, direction=d, lam_min=np.deg2rad(-1.0),
                    lam_max=np.deg2rad(165.0), ds=0.01, ds_max=0.03, max_points=500, gtol=1e-6, stop_after_folds=1)
        res[nm] = bT
        out[nm] = summarise(R, bT, control, 0.0)
        log(f"  {nm}: {len(bT.lam)} points from {np.rad2deg(bT.lam[0]):.2f} to {np.rad2deg(bT.lam[-1]):.2f} deg, "
            f"indices {sorted(set(bT.index.tolist()))}, folds {[round(float(np.rad2deg(f['lam'])), 2) for f in bT.folds]}")
        (HERE / "results" / f"branches_{a.kind}_N{a.N}.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(STATES / f"branches_{a.kind}_N{a.N}_TS.npz", down=res["TS_down"].x,
                        lam_down=res["TS_down"].lam, up=res["TS_up"].x, lam_up=res["TS_up"].lam)
    # 4. the folded branch: relax off the transition state a little above the lower end of its branch, where the
    #    transition state is close to the folded state, then follow the folded branch both ways
    bT = res["TS_down"]
    lam_end = float(np.min(bT.lam))
    target = lam_end + np.deg2rad(2.0)
    k = int(np.argmin(np.where(np.arange(len(bT.lam)) <= int(np.argmin(bT.lam)), np.abs(bT.lam - target), np.inf)))
    lam_b, x_t = float(bT.lam[k]), bT.x[k]
    w, V, _ = sparse_lowest_eigenvalues(R.hessian(x_t, 0.0, lam_b), k=2)
    v = V[:, 0] / np.max(np.abs(V[:, 0]))
    best = None
    for sgn in (1.0, -1.0):
        rr = relax(R, np.asarray(x_t) + sgn * 2e-3 * R.l * v, 0.0, lam_b, seed=None, gtol=1e-6, max_steps=150)
        ix = int(count_below(R.hessian(rr.x, 0.0, lam_b), 0.0))
        Ex = R.shell_E(rr.x, 0.0, lam_b)
        log(f"  off the TS at {np.rad2deg(lam_b):.2f} deg along {'+' if sgn > 0 else '-'}v: E {Ex:.4f}, index {ix}, "
            f"converged {rr.converged}, rg {shape_measures(R, rr.x)['rg']:.3f}")
        if rr.converged and ix == 0:
            cand = (np.asarray(rr.x), Ex, shape_measures(R, rr.x)["rg"])
            if best is None or cand[2] < best[2]:       # the folded state is the more compact one
                best = cand
    if best is None:
        log("no folded state found off the transition state")
    else:
        out["B_seed"] = dict(phi=lam_b, E=best[1], rg=best[2])
        for d, nm in ((1.0, "B_up"), (-1.0, "B_down")):
            bB = branch(R, best[0], lam_b, 0.0, control=control, direction=d, lam_min=np.deg2rad(-1.0),
                        lam_max=np.deg2rad(165.0), ds=0.01, ds_max=0.04, max_points=500, gtol=1e-6)
            out[nm] = summarise(R, bB, control, 0.0)
            log(f"  {nm}: {len(bB.lam)} points to {np.rad2deg(bB.lam[-1]):.2f} deg, index changes at " + ", ".join(
                f"{np.rad2deg(bB.lam[i]):.2f}" for i in range(1, len(bB.lam)) if bB.index[i] != bB.index[i - 1])
                + f"; folds {[round(float(np.rad2deg(f['lam'])), 2) for f in bB.folds]}")
            np.savez_compressed(STATES / f"branches_{a.kind}_N{a.N}_{nm}.npz", x=bB.x, lam=bB.lam)
            (HERE / "results" / f"branches_{a.kind}_N{a.N}.json").write_text(json.dumps(out, indent=1))
    out["seconds"] = time.time() - t0
    (HERE / "results" / f"branches_{a.kind}_N{a.N}.json").write_text(json.dumps(out, indent=1))
    log("done")


if __name__ == "__main__":
    main()
