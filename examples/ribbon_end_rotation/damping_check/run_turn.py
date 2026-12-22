"""Check beyond the held-clamp releases: the clamp keeps turning at 0.01 rad/s through the first fold.
Start at rest in the static U+S+ state at alpha_c1 - 0.002 (not the paper's full history from alpha = 0).

python run_turn.py TAG --dL 0.40 --nu 0.1 [--scheme be|im] [--h 1e-4] [--t-end 6]
"""
import argparse
import json
import time

import numpy as np

import reconfig.jax as rj  # noqa: F401
import jax.numpy as jnp
from reconfig.jax.newton import newton_minimize

from common import HERE, load_states
from dynamics import Integrator
from ribbon import Ribbon
ap = argparse.ArgumentParser()
ap.add_argument("tag")
ap.add_argument("--dL", type=float, default=0.40)
ap.add_argument("--nu", type=float, default=0.1)
ap.add_argument("--scheme", default="be")
ap.add_argument("--h", type=float, default=1e-4)
ap.add_argument("--t-end", type=float, default=6.0)
ap.add_argument("--rate", type=float, default=0.01)
ap.add_argument("--before", type=float, default=0.002)
args = ap.parse_args()

R = Ribbon(200)
s = load_states()[args.dL]
M = R.mass_diagonal()
dL, dW = args.dL, s["dW"]
a0 = s["alpha_c1"] - args.before
r = newton_minimize(R.energy, jnp.asarray(s["fold_x"]), R.plan, args=(a0, dL, dW), gtol=1e-5, radius=0.02)
assert r.converged and R.index(r.x, a0, dL, dW) == 0 and R.mode_name(r.x, a0, dL, dW) == "U+S+"
alpha = lambda t: a0 + args.rate * t
I = Integrator(R, dL, dW, M, args.nu, scheme=args.scheme)
h = args.h
every = int(round(2e-3 / h))
q, v, t, k = np.asarray(r.x, float).copy(), np.zeros(R.n), 0.0, 0
a = alpha(0.0)
rec = dict(t=[], alpha=[], z=[], m1y=[], T=[], V=[], q=[])
t0 = time.time()


def record():
    z, ny = R.mid(q, a, dL, dW)
    rec["t"].append(t); rec["alpha"].append(a); rec["z"].append(z); rec["m1y"].append(ny)
    rec["T"].append(0.5 * float(v @ (M * v))); rec["V"].append(float(I.E(jnp.asarray(q), a, dL, dW)))
    rec["q"].append(q.copy())


def save():
    (HERE / "data_turn").mkdir(exist_ok=True)
    np.savez(HERE / "data_turn" / f"{args.tag}.npz", meta=json.dumps(dict(vars(args), alpha0=a0, alpha_c1=s["alpha_c1"])),
             **{key: np.array(val) for key, val in rec.items()})


record()
while t < args.t_end - 1e-12:
    a1 = alpha(t + h)
    q, v, _, _ = I.step(q, v, a, a1, h)
    t += h
    a = a1
    k += 1
    if k % every == 0:
        record()
        if k % (every * 250) == 0:
            z = np.array(rec["z"])
            low = np.flatnonzero(z < 0)
            print(f"t {t:.2f} alpha {a:.4f} z {z[-1]:+.4f} first z<0 "
                  f"{rec['t'][low[0]] if low.size else None} wall {time.time() - t0:.0f} s", flush=True)
            save()
record()
save()
z = np.array(rec["z"])
low = np.flatnonzero(z < 0)
rmin = newton_minimize(R.energy, jnp.asarray(q), R.plan, args=(a, dL, dW), gtol=1e-5, radius=0.02)
print("done", json.dumps(dict(vars(args), first_z_negative=float(rec["t"][low[0]]) if low.size else None,
                              ends=R.mode_name(rmin.x, a, dL, dW), alpha_end=a, wall=time.time() - t0)), flush=True)
