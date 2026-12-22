"""One release from the fold state with the clamp held at alpha_c1 + 1e-3, as studies.skip does it
(same Integrator, same step sequence), but keeping q and v so that energies can be split afterwards.
Writes data/TAG.npz (about 30 to 130 MB).

python run_one.py TAG --dL 0.40 --nu 0.1 [--scheme be|im] [--h 1e-4] [--t-end 2.5] [--inertia 1.0]
"""
import argparse
import json
import time

import numpy as np
import scipy.linalg as sl

import reconfig.jax as rj  # noqa: F401
import jax.numpy as jnp
from reconfig.jax.hessian import sparse_hessian

from common import HERE, load_states
from dynamics import Integrator
from ribbon import Ribbon


def setup(dL, inertia):
    R = Ribbon(200)
    s = load_states()[dL]
    M0 = R.mass_diagonal()
    M = M0.copy()
    theta = np.asarray(R.free) % 4 == 3
    M[theta] *= inertia
    a, dW = s["alpha"], s["dW"]
    Hs = sparse_hessian(R.energy, jnp.asarray(s["x_s2"]), R.plan, (a, dL, dW)).toarray()
    w, V = sl.eigh(Hs, np.diag(M), subset_by_index=[0, 1])
    vu = V[:, 0] / np.sqrt(V[:, 0] @ (M * V[:, 0]))
    if vu @ (M0 * s["v_unstable"]) < 0:       # positive toward the lower shape, as in the stored mode
        vu = -vu
    return R, s, M, vu, w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--dL", type=float, required=True)
    ap.add_argument("--nu", type=float, required=True)
    ap.add_argument("--scheme", default="be")
    ap.add_argument("--h", type=float, default=1e-4)
    ap.add_argument("--t-end", type=float, default=2.5)
    ap.add_argument("--inertia", type=float, default=1.0)
    a_ = ap.parse_args()
    R, s, M, vu, w = setup(a_.dL, a_.inertia)
    a, dW, h = s["alpha"], s["dW"], a_.h
    I = Integrator(R, a_.dL, dW, M, a_.nu, scheme=a_.scheme)
    every = int(round(1e-3 / h))
    q, v = np.asarray(s["fold_x"], float).copy(), np.zeros(R.n)
    t, D, k = 0.0, 0.0, 0
    rec = dict(t=[], q=[], v=[], T=[], V=[], D=[])

    def record():
        rec["t"].append(t)
        rec["q"].append(q.copy())
        rec["v"].append(v.copy())
        rec["T"].append(0.5 * float(v @ (M * v)))
        rec["V"].append(float(I.E(jnp.asarray(q), a, a_.dL, dW)))
        rec["D"].append(D)

    record()
    t0 = time.time()
    while t < a_.t_end - 1e-12:
        q, v, dd, _ = I.step(q, v, a, a, h)
        D += dd
        t += h
        k += 1
        if k % every == 0:
            record()
            if k % (every * 500) == 0:
                e = rec["T"][-1] + rec["V"][-1] - s["E_min"]
                print(f"t {t:.3f}  E-Emin {e:.4f}  xi {vu @ (M * (q - s['x_s2'])):+.4f}  "
                      f"wall {time.time() - t0:.0f} s", flush=True)
    meta = dict(vars(a_), alpha=a, dW=dW, E_min=s["E_min"], E_s2=s["E_s2"], E_min_c1=s["E_min_at_c1"],
                E_s2_c1=s["E_s2_at_c1"], E_fold=s["E_fold"], saddle_eig=[float(x) for x in w],
                n_halvings=I.n_halvings, wall=time.time() - t0)
    (HERE / "data").mkdir(exist_ok=True)
    np.savez(HERE / "data" / f"{a_.tag}.npz", meta=json.dumps(meta), vu=vu, M=M,
             **{key: np.array(val) for key, val in rec.items()})
    print("done", json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
