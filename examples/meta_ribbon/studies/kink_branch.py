"""The stable branch of the kinked ring above psi = 2 pi / N, where it buckles into a saddle (Part 1.2).

    python studies/kink_branch.py 8                                  # modes 0, 1 (peaks at kinks)
    python studies/kink_branch.py 8 --turns 1 --modes 2 --tag _sides # the stable saddle (peaks at side midpoints)
    python studies/kink_branch.py 8 --resume kink_branch_N8_one_turn_mode2.npz --tag _sides_cont

1. The flat polygon at psi = 2 pi / N (the closed layout: zero energy) and its lowest Hessian eigenvalues.
2. The planar branch just above it by continuation, up to the angle where it loses stability.
3. Branch switching there (paths.switch_at_pitchfork): bisection on the index, then the corrector off the
   bifurcation along the two eigenvectors of the pair (modes 0, 1) and, with --modes 2,3, along their sum and
   difference. For 8 kinks the two eigenvectors give two copies of the saddle with its peaks at kinks (index 1)
   and the sum and difference the saddle with its peaks at side midpoints (index 0).
4. Each chosen candidate's branch followed in psi by pseudo-arclength continuation, with the index at every point
   (--resume continues a stored branch from its last point).
5. The same at the three-fold covered polygon psi = 6 pi / N (zero energy), followed upwards (--turns 3).

Why not the sweep: just above 2 pi / N the planar ring is far above its buckling load (index 5 at 1 deg above
for N = 8), and the saddle lies an order-0.3 rad rotation away. Straight Newton steps that rotate triangles that
much stretch them at second order against a membrane about 1e9 times stiffer than the bending, so a relaxation from
the flat ring crawls. Near the point of instability the saddle is small, and from there continuation follows it.

Writes results/kink_branch_N<N>.json and the states to $META_RIBBON_STATES.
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

from reconfig.jax.hessian import sparse_lowest_eigenvalues  # noqa: E402

from ring import Ring  # noqa: E402
from states import load_state  # noqa: E402
from paths import branch, switch_at_pitchfork  # noqa: E402
from branches import summarise  # noqa: E402


def flat_polygon(R, turns):
    """The closed flat layout with N psi = 2 pi turns (turns = 1 or 3), gauged."""
    psi = 2 * np.pi * turns / R.N
    lay = np.asarray(R._layout(psi, np))
    X = np.zeros_like(R.X_flat)
    X[R.grid.glue] = lay
    return R.gauge(X), psi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int)
    ap.add_argument("--top", type=float, default=140.0)
    ap.add_argument("--turns", default="1,3", help="which flat polygons to start from: 1 (psi = 2 pi/N), 3 (6 pi/N)")
    ap.add_argument("--modes", default="0,1", help="which candidates to follow: 0, 1 (the two eigenvectors of the "
                    "pair), 2, 3 (their sum and difference)")
    ap.add_argument("--tag", default="", help="suffix of the result file")
    ap.add_argument("--resume", default=None, help="npz of a stored branch (x, lam): continue it from its last point "
                    "up to --top instead of starting at the flat polygon")
    a = ap.parse_args()
    modes = [int(m) for m in a.modes.split(",")]
    turns_wanted = [int(t) for t in a.turns.split(",")]
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:6.0f} s] {s}", flush=True)

    R = Ring("kinks", a.N, start="band")
    res = dict(N=a.N, W=R.W, n_w=R.n_w, M=R.M)
    if a.resume:
        z = load_state(a.resume)
        b = branch(R, np.asarray(z["x"][-1]), float(z["lam"][-1]), 0.0, control="psi", direction=1.0,
                   lam_max=np.deg2rad(a.top), ds=0.005, ds_max=0.04, max_points=300, gtol=1e-6, stop_after_folds=1)
        idx = b.index
        log(f"resumed {a.resume}: {len(b.lam)} points, {np.rad2deg(b.lam[0]):.3f} -> {np.rad2deg(b.lam[-1]):.2f} deg, "
            f"index changes at " + ", ".join(f"{np.rad2deg(b.lam[i]):.3f} ({idx[i - 1]}->{idx[i]})"
                                             for i in range(1, len(idx)) if idx[i] != idx[i - 1])
            + f"; folds {[round(float(np.rad2deg(q['lam'])), 2) for q in b.folds]}; {b.message}; "
            f"{b.evaluations} evaluations, {b.wall:.0f} s")
        stem = a.resume[:-4]
        np.savez_compressed(STATES / f"{stem}_cont.npz", x=b.x, lam=b.lam)
        res.update(resumed_from=a.resume, branch=summarise(R, b, "psi", 0.0), seconds=time.time() - t0)
        (HERE / "results" / f"kink_branch_N{a.N}{a.tag}.json").write_text(json.dumps(res, indent=1))
        log("done")
        return
    for turns, lam_hi, nm in ((1, np.deg2rad(a.top), "one_turn"), (3, np.deg2rad(157.0), "three_turns")):
        if turns not in turns_wanted:
            continue
        X0, psi0 = flat_polygon(R, turns)
        x0 = R.x_of(X0)
        E0 = R.shell_E(x0, psi0, 0.0)
        w0, _, i0 = sparse_lowest_eigenvalues(R.hessian(x0, psi0, 0.0), k=3)
        log(f"flat polygon, {turns} turn(s), psi = {np.rad2deg(psi0):.2f} deg: E {E0:.2e}, index {i0}, lowest "
            f"{np.round(w0, 4).tolist()}")
        # the planar branch, a short way: far enough to pass the loss of stability
        bP = branch(R, x0, psi0, 0.0, control="psi", direction=1.0, lam_max=psi0 + np.deg2rad(1.0), ds=0.002,
                    ds_max=0.01, max_points=200, gtol=1e-6)
        ks = [k for k in range(1, len(bP.index)) if bP.index[k - 1] == 0 and bP.index[k] > 0]
        entry = dict(psi_flat=float(psi0), E_flat=E0, index_flat=int(i0), lowest_flat=w0.tolist(),
                     planar=summarise(R, bP, "psi", 0.0))
        if not ks:
            log("  the planar branch stays stable within 1 deg")
            res[nm] = entry
            continue
        cands, bracket, lowest = switch_at_pitchfork(R, bP, ks[0], 0.0, control="psi", log=log,
                                                     combos=max(modes) > 1)
        entry.update(bracket=list(bracket), lowest_at_bracket=lowest,
                     candidates=[dict(lam=c[1], index=c[2], E=c[3], mode=c[4], sign=c[5]) for c in cands])
        # one candidate per mode (the two signs are mirror images), each followed upwards
        seen, branches_ = set(), {}
        for c in cands:
            if c[4] in seen or c[4] not in modes:
                continue
            seen.add(c[4])
            b = branch(R, c[0], c[1], 0.0, control="psi", direction=1.0, lam_max=lam_hi, ds=0.005, ds_max=0.04,
                       max_points=300, gtol=1e-6, stop_after_folds=1)
            key = f"mode{c[4]}"
            branches_[key] = summarise(R, b, "psi", 0.0)
            idx = b.index
            log(f"  {key}: {len(b.lam)} points, {np.rad2deg(b.lam[0]):.3f} -> {np.rad2deg(b.lam[-1]):.2f} deg, index "
                f"changes at " + ", ".join(f"{np.rad2deg(b.lam[i]):.3f} ({idx[i - 1]}->{idx[i]})"
                                         for i in range(1, len(idx)) if idx[i] != idx[i - 1])
                + f"; folds {[round(float(np.rad2deg(q['lam'])), 2) for q in b.folds]}; {b.message}; "
                f"{b.evaluations} evaluations, {b.wall:.0f} s")
            np.savez_compressed(STATES / f"kink_branch_N{a.N}_{nm}_{key}.npz", x=b.x, lam=b.lam)
            entry["branches"] = branches_
            res[nm] = entry
            (HERE / "results" / f"kink_branch_N{a.N}{a.tag}.json").write_text(json.dumps(res, indent=1))
        res[nm] = entry
    res["seconds"] = time.time() - t0
    (HERE / "results" / f"kink_branch_N{a.N}{a.tag}.json").write_text(json.dumps(res, indent=1))
    log("done")


if __name__ == "__main__":
    main()
