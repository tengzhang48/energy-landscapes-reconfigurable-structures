"""Step 2 the paper's way, all cases at once: damped dynamics under the published field protocol.

    python examples/magnetic_ribbon/dynamics_batch.py                  # 4 patterns x b = 0.01, 0.02, dt = 50 ns
    python examples/magnetic_ribbon/dynamics_batch.py --dt 0.001 --b 0.01
    python examples/magnetic_ribbon/dynamics_batch.py --dt 0.002 --b 0.01 --resume-after-pause --seed 1

The replicas (left, right, centre and flat patterns, each at the chosen strengths) start from
the centre state of results/states.npz at rest and run through the published stages together
(one compiled loop, vectorised over the replicas; ``dynamics.run_protocol_batch``). Writes, per
replica, results/dynamics_<case>_b<b>_dt<dt>.npz (records: time, field angle, kinetic energy,
logged potential energy, total energy, heights of the three segment centres) and .json (state at
the end of each stage, kinetic-energy peaks with their field angles).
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
from dynamics_run import snaps  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dt", type=float, default=rb.DT)
    ap.add_argument("--b", type=float, nargs="+", default=[rb.B_CODE, rb.B_PAPER])
    ap.add_argument("--cases", nargs="+", default=["left", "right", "center", "flat"])
    ap.add_argument("--record", type=float, default=0.5, help="recording interval (time units)")
    ap.add_argument("--short", type=float, nargs="?", const=4.0, default=None,
                    help="a test of every stage, each this many time units long (default 4)")
    ap.add_argument("--resume-after-pause", action="store_true",
                    help="start the second rotation from the states saved at the end of the pause (positions only: "
                         "velocities start at zero and the thermostat noise is re-seeded)")
    ap.add_argument("--seed", type=int, default=6994831)
    a = ap.parse_args()
    S = np.load(HERE / "results" / "states.npz")
    r = rb.Ribbon(n_y=1, mode="xzsym", y_frozen=S["X_C"][:, 1])
    cases = [c for c in a.cases for _ in a.b]
    bs = [b for _ in a.cases for b in a.b]
    start, suffix = 0, ""
    if a.resume_after_pause:
        u0 = np.stack([np.load(HERE / "results" / f"dynamics_{c}_b{b:g}_dt{a.dt:g}.npz")["end_pause"].astype(float)
                       for c, b in zip(cases, bs)])
        start, suffix = 4, "_resumed"                  # stages: ramp, hold, rotate1, pause, rotate2, final
    else:
        u0 = np.asarray(r.u_of(S["X_C"]))
    every = int(round(a.record / a.dt))
    if a.short:
        for name in ("RAMP", "HOLD", "ROTATE", "PAUSE", "FINAL"):
            setattr(dyn, name, a.short)
    t0 = time.time()

    def save(rec, ends, final=False):
        secs = time.time() - t0
        for i, (case, b) in enumerate(zip(cases, bs)):
            summary = dict(case=case, b=b, dt=a.dt, seconds=secs, replicas=len(cases), complete=final, stages={})
            for name, R in rec.items():
                d = r.describe(r.full(ends[name][i]))
                summary["stages"][name] = dict(end_phi=float(R[-1, i, 1]), state=d["state"], peak_x_mm=d["peak_x_mm"],
                                               peak_height_mm=d["peak_height_mm"], max_kinetic=float(R[:, i, 2].max()),
                                               snaps=snaps(R[:, i]))
            tag = f"{case}_b{b:g}_dt{a.dt:g}{suffix}"
            np.savez_compressed(HERE / "results" / f"dynamics_{tag}.npz",
                                **{k: v[:, i].astype(np.float32) for k, v in rec.items()},
                                **{f"end_{k}": v[i].astype(np.float32) for k, v in ends.items()})
            (HERE / "results" / f"dynamics_{tag}.json").write_text(json.dumps(summary, indent=1))
            if final:
                print(f"{case} b = {b}: " + ", ".join(f"{k} {v['state']}" for k, v in summary["stages"].items()),
                      flush=True)

    rec, ends = dyn.run_protocol_batch(r, cases, bs, u0, dt=a.dt, every=every, seed=a.seed, start=start,
                                       on_stage=None if a.short else save)
    secs = time.time() - t0
    print(f"{len(cases)} replicas, {secs:.0f} s", flush=True)
    if a.short:
        return
    save(rec, ends, final=True)


if __name__ == "__main__":
    main()
