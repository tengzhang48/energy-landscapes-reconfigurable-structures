"""Step 3: the smallest field strength at which a stable state disappears as the field rotates.

    python examples/magnetic_ribbon/threshold.py left L 0.002 0.01
    python examples/magnetic_ribbon/threshold.py left L 0.002 0.01 --direction cw    # the protocol's way only
    python examples/magnetic_ribbon/threshold.py center C 0.002 0.02 --phi0 2 --fixed-angle   # the authors' ramp

For a magnetisation pattern and a state (C, L or R of results/states.npz), the strength b is
bisected between ``b_lo`` (the state survives a full rotation) and ``b_hi`` (it disappears
somewhere). Each trial brings the state to b at its start angle and follows it around the
circle in steps of ``step`` degrees in both directions; a fold anywhere means the state can be
switched at that strength. Reports the bracket and, at the upper end, the angle and the state it
falls into. Writes results/threshold_<pattern>_<state>.json.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

import reconfig.jax  # noqa: E402,F401

import ribbon as rb  # noqa: E402
import solvers  # noqa: E402
import landscape_tools as lt  # noqa: E402
from states import ramp  # noqa: E402


def survives(r, N, u0, name, c, pattern, b, phi0, step, fixed_angle=False, directions=(+1, -1)):
    bs = np.round(np.linspace(0, b, 21)[1:], 9)
    u, events, _ = ramp(r, N, u0, pattern, phi0, bs, log=lambda *a: None)
    if events:
        return False, dict(phi=phi0, during="ramp", b_fold=events[0]["b"], falls_to=events[0]["to_state"])
    if fixed_angle:
        return True, None
    for sgn in directions:
        phis = phi0 + sgn * np.arange(step, 360.0 + 1e-9, step)
        f = lt.follow_minimum(r, N, u, c, b, phis, eig=False)
        if f["fold"] is not None:
            fo = f["fold"]
            return False, dict(phi_exists=fo["phi_exists"], phi_gone=fo["phi_gone"], falls_to=fo["falls_to"],
                               direction="ccw" if sgn > 0 else "cw")
    return True, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("state", choices=["C", "L", "R"])
    ap.add_argument("b_lo", type=float)
    ap.add_argument("b_hi", type=float)
    ap.add_argument("--phi0", type=float, default=180.0)
    ap.add_argument("--step", type=float, default=6.0)
    ap.add_argument("--tol", type=float, default=2.5e-4)
    ap.add_argument("--fixed-angle", action="store_true", help="only raise the field at phi0 (no rotation)")
    ap.add_argument("--direction", choices=["both", "ccw", "cw"], default="both",
                    help="rotate the field only this way from phi0 (e.g. the protocol's clockwise rotation)")
    a = ap.parse_args()
    t0 = time.time()
    S = np.load(HERE / "results" / "states.npz")
    r = rb.Ribbon(n_y=1, mode="xzsym", y_frozen=S["X_C"][:, 1])
    N = solvers.RibbonNewton(r.energy, r.plan())
    c = r.coeff[a.pattern]
    u0 = np.asarray(r.u_of(S[f"X_{a.state}"]))
    lo, hi = a.b_lo, a.b_hi
    dirs = {"both": (+1, -1), "ccw": (+1,), "cw": (-1,)}[a.direction]
    ok_lo, _ = survives(r, N, u0, a.state, c, a.pattern, lo, a.phi0, a.step, a.fixed_angle, dirs)
    ok_hi, info_hi = survives(r, N, u0, a.state, c, a.pattern, hi, a.phi0, a.step, a.fixed_angle, dirs)
    trials = [dict(b=lo, survives=ok_lo), dict(b=hi, survives=ok_hi, info=info_hi)]
    print(f"b = {lo}: survives {ok_lo}; b = {hi}: survives {ok_hi} {info_hi}", flush=True)
    if not ok_lo or ok_hi:
        result = dict(bracket=None, note="the bracket does not straddle the threshold", trials=trials)
    else:
        while hi - lo > a.tol:
            mid = 0.5 * (lo + hi)
            ok, info = survives(r, N, u0, a.state, c, a.pattern, mid, a.phi0, a.step, a.fixed_angle, dirs)
            trials.append(dict(b=mid, survives=ok, info=info))
            print(f"b = {mid:.5f}: survives {ok} {info if info else ''}", flush=True)
            if ok:
                lo = mid
            else:
                hi, info_hi = mid, info
        result = dict(bracket=[lo, hi], at_upper=info_hi, trials=trials)
    result.update(pattern=a.pattern, state=a.state, step=a.step, fixed_angle=a.fixed_angle, phi0=a.phi0,
                  direction=a.direction, seconds=time.time() - t0)
    tag = f"threshold_{a.pattern}_{a.state}" + (f"_at{a.phi0:g}" if a.fixed_angle else "") + \
        ("" if a.direction == "both" else f"_{a.direction}")
    (HERE / "results" / f"{tag}.json").write_text(json.dumps(result, indent=1, default=float))
    print(json.dumps({k: v for k, v in result.items() if k != "trials"}, indent=1, default=float))


if __name__ == "__main__":
    main()
