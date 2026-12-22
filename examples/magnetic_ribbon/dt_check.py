"""Check of the time step: one snap simulated with dt = 50 ns (the authors'), 100 ns and 200 ns.

    python examples/magnetic_ribbon/dt_check.py left 0.01 180     # pattern, b, phi (deg)

Starts from the centre state of results/states.npz at rest, with the field switched on at
(b, phi) at once, and runs ``--time`` time units of the authors' damped dynamics with each time
step. The field is strong enough for the centre state not to exist (for the left pattern at 180
deg it is gone above b = 0.0013), so the ribbon is driven away from it; in the 150 time units run
for the check it has not yet left the centre-peak look (the snaps themselves are compared through
the ramp stage of the full runs at 100 and 200 ns). Compared: the state at the end, the time at
which the kinetic energy peaks, and the heights of the three segment centres along the run. Writes results/dt_check_<pattern>_b<b>_phi<phi>.json.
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
import dynamics as dyn  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pattern")
    ap.add_argument("b", type=float)
    ap.add_argument("phi", type=float)
    ap.add_argument("--time", type=float, default=150.0)
    a = ap.parse_args()
    S = np.load(HERE / "results" / "states.npz")
    r = rb.Ribbon(n_y=1, mode="xzsym", y_frozen=S["X_C"][:, 1])
    u0 = jnp.asarray(r.u_of(S["X_C"]))[None]
    C = jnp.stack([r.coeff[a.pattern]])
    out = dict(pattern=a.pattern, b=a.b, phi=a.phi, time=a.time, runs={})
    for dt in (0.0005, 0.001, 0.002):
        every = int(round(0.5 / dt))
        runner = dyn.make_batched_runner(r, every=every, dt=dt)
        n = int(round(a.time / dt))
        n -= n % every
        t0 = time.time()
        U, V, keys, rec = runner(u0, jnp.zeros_like(u0), jax.random.split(jax.random.PRNGKey(6994831), 1), n, a.time,
                                 jnp.asarray([a.phi]), jnp.asarray([0.0]), 1.0, 1.0, jnp.asarray([a.b]), C)
        rec = np.array(rec)[:, 0]
        k = int(np.argmax(rec[:, 2]))
        d = r.describe(r.full(U[0]))
        out["runs"][str(dt)] = dict(seconds=time.time() - t0, state=d["state"], t_peak_kinetic=float(rec[k, 0]),
                                    peak_kinetic=float(rec[k, 2]), t=rec[:, 0].tolist(),
                                    heights=rec[:, 5:].tolist())
        print(f"dt = {dt}: ends in {d['state']}, kinetic energy peaks at t = {rec[k, 0]:.1f} ({rec[k, 2]:.4g}), "
              f"{time.time() - t0:.0f} s", flush=True)
    ref = np.array(out["runs"]["0.0005"]["heights"])
    for dt in ("0.001", "0.002"):
        h = np.array(out["runs"][dt]["heights"])
        m = min(len(h), len(ref))
        out["runs"][dt]["max_height_difference_vs_50ns"] = float(np.abs(h[:m] - ref[:m]).max())
        print(f"dt = {dt}: largest difference of the segment heights from the 50 ns run: "
              f"{out['runs'][dt]['max_height_difference_vs_50ns']:.4f} code units", flush=True)
    (HERE / "results" / f"dt_check_{a.pattern}_b{a.b:g}_phi{a.phi:g}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
