"""Part 2.3 from the branches: two neighbouring stable saddles and the transition state between them.

    python studies/rolling.py kinks 8 80

The kinked ring at psi = 80 deg has two saddle families (studies/kink_branch.py): peaks at side midpoints
(index 0) and peaks at kinks (index 1). Rolling the saddle by one side along the ring takes a stable saddle into its
copy one side further on, through a kink-peaked saddle. Here:

1. A: the stable saddle at the given angle, from the stored branch (Newton at exactly the angle).
2. The transition state: of the eight relabelled copies of the stored kink-peaked saddle (Ring.shifted), the one
   nearest to A; Newton at exactly the angle; its index.
3. B: of the copies of A one side further on and one side back, the one nearer to that transition state.

The copies are the same shape with the nodes relabelled, so they have the same energy and index (a check of the
mesh's symmetry). Writes results/rolling_<kind>_N<N>.json and the states A, TS, B to $META_RIBBON_STATES, which
studies/methods_run.py reads with --source rolling.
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

from ring import Ring  # noqa: E402
from states import load_state  # noqa: E402
from switching import heights, refine_free  # noqa: E402


def saddle_angle(R, X):
    """Material angle (deg, modulo 180) of the saddle's peaks: fit of the side-midpoint heights by
    c0 + A cos 2(theta - Theta); the normal is oriented with the centre line's circulation."""
    hm, _ = heights(R, X)                       # heights along the unoriented normal of the best-fit plane
    C = R.centre_line(R.x_of(X))
    c0 = C.mean(axis=0)
    _, _, Vt = np.linalg.svd(C - c0, full_matrices=False)
    if np.sum(np.cross(C - c0, np.roll(C, -1, axis=0) - c0) @ Vt[2]) < 0:
        hm = -hm                                # the same normal, oriented with the circulation of the centre line
    th = 2 * np.pi * (np.arange(R.N) + 0.5) / R.N
    G = np.stack([np.cos(2 * th), np.sin(2 * th), np.ones_like(th)], axis=1)
    c, *_ = np.linalg.lstsq(G, hm, rcond=None)
    return float(np.rad2deg(0.5 * np.arctan2(c[1], c[0])) % 180.0), float(np.hypot(c[0], c[1]))


def from_branch(R, npz, ang):
    z = load_state(npz)
    k = int(np.argmin(np.abs(z["lam"] - ang)))
    return np.asarray(R.full(z["x"][k])), float(np.rad2deg(z["lam"][k]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["kinks"])
    ap.add_argument("N", type=int)
    ap.add_argument("angle", type=float)
    ap.add_argument("--stable", default="kink_branch_N8_one_turn_mode2.npz")
    ap.add_argument("--ts", default="kink_branch_N8_one_turn_mode0.npz")
    a = ap.parse_args()
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:6.0f} s] {s}", flush=True)

    R = Ring(a.kind, a.N, start="band")
    ang = np.deg2rad(a.angle)
    psi, phi = ang, 0.0
    XA0, lamA = from_branch(R, a.stable, ang)
    XT0, lamT = from_branch(R, a.ts, ang)
    A = refine_free(R, XA0, psi, phi, gtol=1e-6)
    XA = R.gauge(np.asarray(R.full(A["x"])))
    log(f"A from {a.stable} at {lamA:.3f} deg: E {A['E']:.7f}, index {A['index']} (converged {A['converged']}), "
        f"saddle angle {saddle_angle(R, XA)[0]:.2f} deg")
    # the copy of the kink-peaked saddle nearest to A
    T = refine_free(R, XT0, psi, phi, gtol=1e-6)
    XT = np.asarray(R.full(T["x"]))
    copies = [R.gauge(R.shifted(XT, s)) for s in range(R.N)]
    dist = [float(np.linalg.norm(C - XA)) for C in copies]
    s_t = int(np.argmin(dist))
    TS = refine_free(R, copies[s_t], psi, phi, gtol=1e-6)
    XTS = R.gauge(np.asarray(R.full(TS["x"])))
    log(f"TS: copy {s_t} of {a.ts} (from {lamT:.3f} deg; distances to A {np.round(dist, 4).tolist()}): E "
        f"{TS['E']:.7f}, index {TS['index']} (converged {TS['converged']}), saddle angle {saddle_angle(R, XTS)[0]:.2f} deg")
    # B: the copy of A one side on or back that is nearer to the transition state
    cand = {s: R.gauge(R.shifted(XA, s)) for s in (1, -1)}
    dB = {s: float(np.linalg.norm(C - XTS)) for s, C in cand.items()}
    s_b = min(dB, key=dB.get)
    B = refine_free(R, cand[s_b], psi, phi, gtol=1e-6)
    XB = R.gauge(np.asarray(R.full(B["x"])))
    log(f"B: A shifted by {s_b} side(s) (distances to TS {dB}): E {B['E']:.7f}, index {B['index']} (converged "
        f"{B['converged']}), saddle angle {saddle_angle(R, XB)[0]:.2f} deg; |x_B - x_A| "
        f"{np.linalg.norm(XB - XA):.4f}, |x_TS - x_A| {np.linalg.norm(XTS - XA):.4f}, |x_TS - x_B| "
        f"{np.linalg.norm(XTS - XB):.4f}")
    barrier = TS["E"] - A["E"]
    log(f"barrier (TS - A) {barrier:.6f}; E_B - E_A {B['E'] - A['E']:.2e}")
    out = dict(kind=a.kind, N=a.N, angle_deg=a.angle, stable_source=a.stable, ts_source=a.ts,
               A=dict(E=A["E"], index=A["index"], converged=A["converged"], grad_max=A["grad_max"],
                      saddle_angle=saddle_angle(R, XA)),
               TS=dict(E=TS["E"], index=TS["index"], converged=TS["converged"], grad_max=TS["grad_max"],
                       copy=s_t, saddle_angle=saddle_angle(R, XTS)),
               B=dict(E=B["E"], index=B["index"], converged=B["converged"], grad_max=B["grad_max"], shift=s_b,
                      saddle_angle=saddle_angle(R, XB)),
               barrier=barrier, distances=dict(AB=float(np.linalg.norm(XB - XA)), ATS=float(np.linalg.norm(XTS - XA)),
                                               BTS=float(np.linalg.norm(XTS - XB))))
    for nm, X in (("A", XA), ("TS", XTS), ("B", XB)):
        np.save(STATES / f"rolling_{a.kind}_N{a.N}_{nm}.npy", R.x_of(X))
    out["seconds"] = time.time() - t0
    (HERE / "results" / f"rolling_{a.kind}_N{a.N}.json").write_text(json.dumps(out, indent=1))
    log("done")


if __name__ == "__main__":
    main()
