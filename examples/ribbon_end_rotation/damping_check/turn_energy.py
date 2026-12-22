"""Turning-clamp runs: energy left at the end against the barrier at the final clamp angle, and at the first crossing."""
import json

import numpy as np

import reconfig.jax as rj  # noqa: F401
import jax.numpy as jnp
from reconfig.jax.newton import newton_minimize, newton_stationary

from common import HERE, load_states
from ribbon import Ribbon

if not list((HERE / "data_turn").glob("*.npz")):
    raise SystemExit("no runs in data_turn/: make them with run_turn.py first (LARGE_FILES.md)")
R = Ribbon(200)
s = load_states()[0.40]
dL, dW = 0.40, s["dW"]


def pair(alpha):
    """U+S- minimum and s2 followed from the held-clamp angle to alpha in small steps."""
    xm, xs = s["x_min"], s["x_s2"]
    for a in np.linspace(s["alpha"], alpha, max(2, int(abs(alpha - s["alpha"]) / 0.005) + 2))[1:]:
        xm = newton_minimize(R.energy, jnp.asarray(xm), R.plan, args=(a, dL, dW), gtol=1e-5, radius=0.02).x
        r = newton_stationary(R.energy, jnp.asarray(xs), R.plan, args=(a, dL, dW), gtol=1e-5, max_steps=40)
        assert r.converged and R.index(r.x, alpha=a, dL=dL, dW=dW) == 1
        xs = r.x
    E = lambda x: float(R.E(jnp.asarray(x), alpha, dL, dW))
    return E(xm), E(xs)


out = {}
for p in sorted((HERE / "data_turn").glob("*.npz")):
    z = np.load(p)
    Et = z["T"] + z["V"]
    low = np.flatnonzero(z["z"] < 0)
    row = {}
    for lab, i in (("end", len(z["t"]) - 1), ("first_crossing", int(low[0]) if low.size else None)):
        if i is None:
            continue
        a = float(z["alpha"][i])
        Em, Es = pair(a)
        row[lab] = dict(t=float(z["t"][i]), alpha=a, barrier=Es - Em, E_minus_barrier=float(Et[i] - Es))
    out[p.stem] = row
    print(p.stem, json.dumps(row))
(HERE / "results" / "turning_energy.json").write_text(json.dumps(out, indent=1))
