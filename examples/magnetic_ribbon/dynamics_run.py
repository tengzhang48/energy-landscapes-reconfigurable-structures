"""Step 2 the paper's way: damped dynamics under the field protocol of the authors' LAMMPS input.

    python examples/magnetic_ribbon/dynamics_run.py left 0.01        # case, field strength
    python examples/magnetic_ribbon/dynamics_run.py center 0.01 --dt 0.001

Starts from the centre state of results/states.npz (y frozen there, as in the authors' field
stage), at rest. Stages (time units of 0.1 ms): ramp 1000, hold 1500, rotate 180 deg in 2500,
pause 500, rotate 180 deg in 2500, final 500 (the published input; SETUP.md). Damping time 0.1 ms
and temperature 1e-4 code units as in the input. Writes results/dynamics_<case>_b<b>_dt<dt>.npz
(records every ``every`` steps: time, field angle, kinetic energy, logged potential energy,
total energy, heights of the three segment centres) and a JSON summary with the state at the end
of every stage and the kinetic-energy peaks (snaps) with their field angles.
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
import dynamics as dyn  # noqa: E402


def snaps(rec, rel=2.5):
    """Local maxima of the kinetic energy above ``rel`` times its median: (time, angle, KE)."""
    ke = rec[:, 2]
    base = np.median(ke)
    out = []
    for k in range(1, len(ke) - 1):
        if ke[k] > rel * base and ke[k] >= ke[k - 1] and ke[k] >= ke[k + 1]:
            out.append(dict(t=float(rec[k, 0]), phi=float(rec[k, 1]), kinetic=float(ke[k])))
    return out


def run(case, b, dt=rb.DT, every=1000, seed=6994831, log=print):
    S = np.load(HERE / "results" / "states.npz")
    r = rb.Ribbon(n_y=1, mode="xzsym", y_frozen=S["X_C"][:, 1])
    u0 = np.asarray(r.u_of(S["X_C"]))
    t0 = time.time()
    rec, ends = dyn.run_protocol(r, case, b, u0, dt=dt, every=every, seed=seed, log=log)
    summary = dict(case=case, b=b, dt=dt, seconds=time.time() - t0, stages={})
    for name, R in rec.items():
        d = r.describe(r.full(ends[name]))
        summary["stages"][name] = dict(end_phi=float(R[-1, 1]), state=d["state"], peak_x_mm=d["peak_x_mm"],
                                       peak_height_mm=d["peak_height_mm"], max_kinetic=float(R[:, 2].max()),
                                       snaps=snaps(R))
    tag = f"{case}_b{b:g}_dt{dt:g}"
    np.savez_compressed(HERE / "results" / f"dynamics_{tag}.npz",
                        **{k: v.astype(np.float32) for k, v in rec.items()},
                        **{f"end_{k}": v.astype(np.float32) for k, v in ends.items()})
    (HERE / "results" / f"dynamics_{tag}.json").write_text(json.dumps(summary, indent=1))
    log(f"{case} b = {b}: {time.time() - t0:.0f} s; states at the stage ends: " +
        ", ".join(f"{k} {v['state']}" for k, v in summary["stages"].items()))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["left", "right", "center", "flat"])
    ap.add_argument("b", type=float)
    ap.add_argument("--dt", type=float, default=rb.DT)
    ap.add_argument("--every", type=int, default=1000)
    a = ap.parse_args()
    run(a.case, a.b, a.dt, a.every)
