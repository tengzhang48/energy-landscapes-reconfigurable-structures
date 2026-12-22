"""A short window of the authors' damped dynamics through one switch, on the CPU.

    python examples/magnetic_ribbon/dynamics_window.py left rotate2 -75 -40      # case, stage, start angle, span
    python examples/magnetic_ribbon/dynamics_window.py center rotate2 297 25 --dt 0.001     # time-step check

The full protocol (8500 time units, 4.25e6 steps at 200 ns) needs a GPU; here a switch of the
second rotation is simulated alone. The start state is the end of the pause of the full run
(results/dynamics_<case>_b0.01_dt0.002.npz, key end_pause), minimised and carried
quasi-statically (continuation) to the start angle, a few degrees before the quasi-static fold.
From there the field rotates at the protocol rate (180 deg per 2500 time units, in the stage's
direction) for ``span`` degrees, with the authors' damping, temperature and time step 200 ns.
A window assumes that the ribbon of the full run is at its quasi-static state at the start angle.
A thermal-level kinetic energy does not show that: a soft state creeps behind the turning field
(at the end of the first rotation the centre state lags 0.038 mm behind its minimum). Against the
full run (dynamics_batch.py --resume-after-pause) the windows give the same peak for the left and
right patterns and 1.2 deg less for the centre. Writes results/window_<case>_<stage>.json (with
the time step and damping in the name when they differ from 200 ns and 1 time unit).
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
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import ribbon as rb  # noqa: E402
import solvers  # noqa: E402
import dynamics as dyn  # noqa: E402
import landscape_tools as lt  # noqa: E402

RATE = 180.0 / dyn.ROTATE          # deg per time unit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case", choices=["left", "right", "center", "flat"])
    ap.add_argument("stage", choices=["rotate2"])
    ap.add_argument("phi_start", type=float, help="start angle (deg), before the fold in the rotation direction")
    ap.add_argument("span", type=float, help="degrees of rotation to simulate (signed: the rotation direction)")
    ap.add_argument("--b", type=float, default=rb.B_CODE)
    ap.add_argument("--dt", type=float, default=0.002)
    ap.add_argument("--damp", type=float, default=rb.DAMP, help="Langevin damping time (the authors': 1 time unit)")
    a = ap.parse_args()
    tag = "" if (a.dt == 0.002 and a.damp == rb.DAMP) else f"_dt{a.dt:g}_damp{a.damp:g}"
    t0 = time.time()
    S = np.load(HERE / "results" / "states.npz")
    r = rb.Ribbon(n_y=1, mode="xzsym", y_frozen=S["X_C"][:, 1])
    N = solvers.RibbonNewton(r.energy, r.plan())
    D = np.load(HERE / "results" / f"dynamics_{a.case}_b{a.b:g}_dt0.002.npz")
    prot = {s.name: s for s in dyn.protocol(a.case)}
    phi_pause = prot["pause"].phi0
    c = r.coeff[a.case]
    u = N.newton_minimize(np.asarray(D["end_pause"], float), (r.field(a.b, phi_pause), c), gtol=1e-6,
                          max_step=0.1).x
    look_pause = lt.state_of(r, u)["state"]
    # quasi-static from the pause angle to the start angle (in the rotation direction)
    n = max(2, int(np.ceil(abs(a.phi_start - phi_pause) / 3.0)))
    path = list(phi_pause + (a.phi_start - phi_pause) * np.arange(1, n + 1) / n)
    f = lt.continuation(r, N, u, c, "phi", a.b, [phi_pause] + path, eig=False)
    if f["fold"] is not None:
        raise SystemExit(f"the state of the pause ends before the start angle, at {f['fold']['phi_exists']:.2f} deg")
    u = f["u_end"]
    look_start = lt.state_of(r, u)["state"]
    T = abs(a.span) / RATE
    every = int(round(1.0 / a.dt))
    runner = dyn.make_batched_runner(r, every=every, dt=a.dt, damp=a.damp)
    nsteps = int(round(T / a.dt))
    nsteps -= nsteps % every
    U, V, keys, rec = runner(jnp.asarray(u)[None], jnp.zeros((1, u.size)), jax.random.split(jax.random.PRNGKey(5), 1),
                             nsteps, T, jnp.asarray([a.phi_start]), jnp.asarray([np.sign(a.span) * abs(a.span)]),
                             1.0, 1.0, jnp.asarray([a.b]), jnp.stack([c]))
    rec = np.array(rec)[:, 0]
    ke = rec[:, 2]
    base = np.median(ke[: max(5, len(ke) // 10)])
    k = int(np.argmax(ke))
    end_look = lt.state_of(r, np.asarray(U[0]))["state"]
    out = dict(case=a.case, stage=a.stage, b=a.b, dt=a.dt, damp=a.damp, phi_start=a.phi_start, span=a.span,
               steps=nsteps,
               look_at_pause=look_pause, look_at_start=look_start, end_state=end_look,
               phi_peak_kinetic=float(rec[k, 1]), peak_kinetic=float(ke[k]), kinetic_baseline=float(base),
               phi=rec[:, 1].tolist(), kinetic=ke.tolist(), heights=rec[:, 5:].tolist(), seconds=time.time() - t0)
    (HERE / "results" / f"window_{a.case}_{a.stage}{tag}.json").write_text(json.dumps(out, indent=1))
    print(f"{a.case} {a.stage}: from {look_start} at {a.phi_start} deg, {nsteps} steps; kinetic energy peaks at "
          f"{rec[k, 1]:.1f} deg ({ke[k]:.3g}, baseline {base:.3g}); ends as {end_look}; {time.time() - t0:.0f} s",
          flush=True)


if __name__ == "__main__":
    main()
