"""The paper's protocol: raise one fold angle in steps and relax the ring from the previous shape each time.

    python studies/sweep.py creases 8                 # crease angle 0 -> 160 deg, then back down to 0
    python studies/sweep.py kinks 8                   # kink angle 0 -> 160 deg from the cylinder band
    python studies/sweep.py both 8 --fixed 60 --control psi     # kink angle swept at crease angle 60 deg

Each step is a trust-region Newton minimisation from the previous shape plus a random perturbation of 1e-6 l
(seeded), so the ring settles in the stable shape it reaches, as with the paper's dynamic relaxation (p. 3020).
The stability index of every shape is counted (the inertia of the exact sparse Hessian). Writes
results/sweep_<kind>_N<N>[...].json with the energies, indices and shape measures; the states go to
$META_RIBBON_STATES (default: states/ beside the example, not part of it).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
STATES = Path(__import__("os").environ.get("META_RIBBON_STATES", HERE / "states"))
STATES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from ring import Ring  # noqa: E402
from paths import sweep  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["creases", "kinks", "both"])
    ap.add_argument("N", type=int)
    ap.add_argument("--W", type=float, default=100.0)
    ap.add_argument("--n_w", type=int, default=2)
    ap.add_argument("--control", choices=["phi", "psi"], default=None)
    ap.add_argument("--fixed", type=float, default=None, help="the other angle (deg) for kind 'both'")
    ap.add_argument("--step", type=float, default=2.0, help="angle step (deg)")
    ap.add_argument("--top", type=float, default=160.0)
    ap.add_argument("--no-down", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--gtol", type=float, default=1e-5)
    ap.add_argument("--max-steps", type=int, default=60)
    a = ap.parse_args()
    control = a.control or ("psi" if a.kind == "kinks" else "phi")
    start = "flat" if a.kind == "creases" else "band"
    R = Ring(a.kind, a.N, W=a.W, n_w=a.n_w, start=start)
    up = np.deg2rad(np.arange(0.0, a.top + 1e-9, a.step))
    if a.kind != "creases" and control == "psi":
        # a mitred corner shortens the inner rows by w tan(psi/2) (twice that for the ghost row): stop where a rest
        # triangle falls below 20 % of the area it has in the straight strip
        from reconfig.models import closed_strip as cs
        A0 = cs.rest_geometry(np.asarray(R._layout(0.0, np)), R.grid.tris)[1]
        ok = [np.min(cs.rest_geometry(np.asarray(R._layout(p, np)), R.grid.tris)[1] / A0) > 0.2 for p in up]
        if not all(ok):
            up = up[:ok.index(False)]
            print(f"kink angle limited to {np.rad2deg(up[-1]):.0f} deg (rest triangles of the mitred corners)",
                  flush=True)
    angles = up if a.no_down else np.concatenate([up, up[-2::-1]])
    fixed = np.deg2rad(a.fixed if a.fixed is not None else 0.0)
    x0 = R.x_of(R.X_band if start == "band" else R.X_flat)
    print(f"{a.kind} N = {a.N}, W = {a.W}, n_w = {a.n_w}, M = {R.M}, {R.n_free} unknowns, control {control}, "
          f"fixed {np.rad2deg(fixed):.1f} deg", flush=True)
    t0 = time.time()
    ramp = []
    if a.kind == "both" and fixed > 0:
        # bring the other angle to its value first, with the swept angle at zero (from the cylinder band)
        r_ang = np.deg2rad(np.arange(a.step, np.rad2deg(fixed) + 1e-9, a.step))
        if control == "phi":
            rp, rf = r_ang, np.zeros(r_ang.size)
        else:
            rp, rf = np.zeros(r_ang.size), r_ang
        ramp, rst = sweep(R, x0, rp, rf, seed=a.seed + 1000, log=lambda s: print("ramp" + s, flush=True),
                          gtol=a.gtol, max_steps=a.max_steps)
        x0 = rst[-1]
    if control == "phi":
        psis = np.full(angles.size, fixed if a.kind == "both" else 0.0)
        phis = angles
    else:
        psis, phis = angles, np.full(angles.size, fixed)
    recs, states = sweep(R, x0, psis, phis, seed=a.seed, log=lambda s: print(s, flush=True), gtol=a.gtol,
                         max_steps=a.max_steps)
    tag = f"sweep_{a.kind}_N{a.N}" + (f"_{control}_fixed{a.fixed:g}" if a.kind == "both" else "") \
        + ("" if a.W == 100 else f"_W{a.W:g}") + ("" if a.n_w == 2 else f"_nw{a.n_w}") + a.tag
    out = dict(kind=a.kind, N=a.N, W=a.W, n_w=a.n_w, M=R.M, control=control, fixed_deg=a.fixed, seed=a.seed,
               step_deg=a.step, gtol=a.gtol, max_steps=a.max_steps, n_unknowns=R.n_free, seconds=time.time() - t0, ramp=ramp, records=recs)
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{tag}.json").write_text(json.dumps(out, indent=1))
    # the states are large: they go to the states folder (not part of the example's results)
    STATES.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(STATES / f"{tag}_states.npz", states=np.asarray(states), psi=psis, phi=phis)
    print(f"done in {time.time() - t0:.0f} s -> results/{tag}.json", flush=True)


if __name__ == "__main__":
    main()
