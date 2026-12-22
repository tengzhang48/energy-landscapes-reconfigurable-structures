"""Step 3: where each stable state exists as the field rotates, for one pattern and one strength.

    python examples/magnetic_ribbon/landscape_scan.py left 0.01

For the given magnetisation pattern and field strength b, each zero-field state (C, L, R of
results/states.npz) is brought quasi-statically to strength b at a start angle (180 deg, the
start of the authors' runs; if it does not survive, 0, 90 and 270 deg are tried), then followed
around the circle in both directions in steps of ``step`` degrees (Newton from the previous
solution) until it disappears. Each fold angle is bracketed to 0.05 deg, and the state the ribbon
falls into is found by sliding downhill from the last solution at the first angle where the
state is gone. The lowest stiffness eigenvalue is computed at the last angle before each fold
(and at every angle with --eig). Writes results/scan_<pattern>_b<b>.json.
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


def follow_both_ways(r, N, u, c, b, phi0, step, log, eig=False):
    out = {}
    for name, sgn in (("ccw", +1), ("cw", -1)):
        phis = phi0 + sgn * np.arange(step, 360.0 + 1e-9, step)
        f = lt.follow_minimum(r, N, u, c, b, phis, log=log, eig=eig, phi_start=phi0)
        if f["fold"] is not None and eig is False:
            _, w, _ = lt.lowest_eig(N, f["fold"]["u_last"], (r.field(b, f["fold"]["phi_exists"]), c))
            f["fold"]["lowest_eig_at_last"] = float(w[0])
        fold = f["fold"]
        if fold is not None:
            fold = {k: v for k, v in fold.items() if k not in ("u_last", "u_after", "path_energies")} | \
                dict(path_energy_drop=fold["energy_drop"])
        out[name] = dict(rows=f["rows"], fold=fold)
    return out


def scan(pattern, b, step=6.0, log=print, eig=False):
    S = np.load(HERE / "results" / "states.npz")
    r = rb.Ribbon(n_y=1, mode="xzsym", y_frozen=S["X_C"][:, 1])
    N = solvers.RibbonNewton(r.energy, r.plan())
    c = r.coeff[pattern]
    res = dict(pattern=pattern, b=b, step=step, states={})
    bs = np.round(np.linspace(0, b, 11)[1:], 8)
    for name in ("C", "L", "R"):
        u0 = np.asarray(r.u_of(S[f"X_{name}"]))
        done = False
        for phi0 in (180.0, 0.0, 90.0, 270.0):
            u, events, _ = ramp(r, N, u0, pattern, phi0, bs, log=lambda *a: None)
            lab = lt.state_of(r, u)["state"]
            if not events:
                log(f"{pattern} b={b}: {name} at {phi0} deg (looks {lab} there); following")
                res["states"][name] = dict(start_phi=phi0, **follow_both_ways(r, N, u, c, b, phi0, step, log, eig))
                done = True
                break
            log(f"{pattern} b={b}: {name} does not survive the ramp at {phi0} deg (falls to {lab})")
        if not done:
            res["states"][name] = dict(start_phi=None, note="did not survive the field ramp at 180, 0, 90, 270 deg")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern", choices=["left", "right", "center", "flat"])
    ap.add_argument("b", type=float)
    ap.add_argument("--step", type=float, default=6.0)
    ap.add_argument("--eig", action="store_true", help="also the lowest eigenvalue at every angle")
    a = ap.parse_args()
    t0 = time.time()
    res = scan(a.pattern, a.b, a.step, eig=a.eig)
    res["seconds"] = time.time() - t0
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"scan_{a.pattern}_b{a.b:g}.json").write_text(json.dumps(res, indent=1, default=float))
    for name, st in res["states"].items():
        if st.get("start_phi") is None:
            print(f"{name}: {st['note']}")
            continue
        for d in ("ccw", "cw"):
            f = st[d]["fold"]
            print(f"{name} {d}: " + ("exists all round" if f is None else
                  f"disappears at {f['phi_exists']:.2f}-{f['phi_gone']:.2f} deg, falls to {f['falls_to']}"))
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
