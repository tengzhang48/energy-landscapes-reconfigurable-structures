"""Three ways to the transition state at fixed volume V_c, counted the same way.

Every method runs on the shell wrapped by ``capsule.Counted``, which counts energy evaluations, energy gradients,
volume evaluations, volume gradients and Hessians separately, each call once. All three start from what is known
at V_c before the search (the volume V_c itself, the sphere and the dimpled state there; locating them is not
counted for any method) and end at the transition state:

- continuation: from the dimpled state at V_c, branch 2 followed by arc length through its turning point until
  its volume falls back below V_c, then Newton's method at V_c on the last step (residual 1e-10);
- eigenvector following from the sphere plus a smooth random perturbation (four seeds, both signs of the first
  uphill step), residual 1e-9; failures counted apart;
- the string between the two minima, then a climbing image: the counts of studies/string_path.py
  (results/string_*.json), which stops on the movement of the images (1e-7 for the string, 1e-8 for the climbing
  image).

    python studies/method_costs.py --EB 0.001
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402


def main(EB, N=200):
    import run as R
    from capsule import Counted, follow_branch, p_cb, random_smooth_start, stationary_at_volume
    from landscape import fixed_volume_triplet
    from reconfig.volume_control import constrained_newton
    c, st = R.case(EB, N, search=False, saddles=False, verbose=False)
    s = st["s"]
    vc = c["V_c"]
    V = vc * s.V0
    sph, ts, dim = fixed_volume_triplet(s, st["b2"], c["branches"]["b2"]["k_turn"], V)
    out = dict(EB=EB, N=N, v=vc, E_ts=ts["E"])
    # continuation
    sc = Counted(s)
    t0 = time.time()
    b = np.asarray(s.grad_volume(dim["q"]))
    passed = {"turn": False}

    def stop(q, p, Vq, dV):
        if dV < 0:
            passed["turn"] = True
        return passed["turn"] and Vq < V

    path = follow_branch(sc, dim["q"], dim["p"], b, p_ref=abs(p_cb(EB)), ds=0.01, ds_max=0.04, stop=stop, max_steps=2000)
    k = len(path.V) - 2
    t = (V - path.V[k]) / (path.V[k + 1] - path.V[k])
    q0 = (1 - t) * path.q[k] + t * path.q[k + 1]
    p0 = (1 - t) * path.p[k] + t * path.p[k + 1]
    q, p, *_ = constrained_newton(sc, q0, p0, V, gtol=1e-10, max_iter=40)
    out["continuation"] = dict(counts=dict(sc.counts), E=float(s.energy(q)), dE_from_ts=float(s.energy(q)) - ts["E"],
                               path_points=len(path.V), seconds=time.time() - t0, success=True)
    # eigenvector following
    runs = []
    for seed in range(4):
        q0 = random_smooth_start(s, sph["q"], 0.01, seed)
        for sign in (1.0, -1.0):
            sc = Counted(s)
            t0 = time.time()
            res = stationary_at_volume(sc, q0, V, mode="saddle", uphill_sign=sign, gtol=1e-9, trust=0.005,
                                       max_iter=300, stop_energy=10.0 * sph["E"])
            ok = bool(res["converged"] and res["index_v"] == 1 and abs(res["E"] - ts["E"]) < 1e-8 * abs(ts["E"]))
            runs.append(dict(seed=seed, sign=sign, success=ok, converged=res["converged"], E=res["E"],
                             counts=dict(sc.counts), seconds=time.time() - t0))
    out["eigenvector_following"] = runs
    f = HERE / "results" / f"string_EB{EB:g}_N{N}_straight_rest.json"
    if f.exists():
        d = json.loads(f.read_text())
        key = min(d, key=lambda k: abs(float(k) - vc))
        o = d[key]
        if "counts" in o:
            out["string"] = dict(v=float(key), string=o["counts"], climbing=o["climb"]["counts"],
                                 dE_from_ts=o["climb"]["E_climb"] - o["E_ts"])
    (HERE / "results" / f"method_costs_EB{EB:g}.json").write_text(json.dumps(out, indent=1))
    co = out["continuation"]["counts"]
    print(f"continuation: {co['grad_energy']} energy gradients, {co['grad_volume']} volume gradients, {co['hessian']} "
          f"Hessians, {co['energy']} energies, {co['volume']} volumes; E - E_ts = {out['continuation']['dE_from_ts']:.1e}")
    ok = [x for x in runs if x["success"]]
    print(f"eigenvector following: {len(ok)}/{len(runs)} reach the transition state")
    for x in runs:
        cc = x["counts"]
        print(f"  seed {x['seed']} sign {x['sign']:+.0f}: success {x['success']}; {cc['grad_energy']} energy gradients, "
              f"{cc['grad_volume']} volume gradients, {cc['hessian']} Hessians")
    if "string" in out:
        a, b_ = out["string"]["string"], out["string"]["climbing"]
        print(f"string: {a['grad_energy']} + {b_['grad_energy']} energy gradients, {a['grad_volume']} + {b_['grad_volume']} "
              f"volume gradients, {a['hessian']} + {b_['hessian']} Hessians (string + climbing image)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--EB", type=float, default=1e-3)
    a = ap.parse_args()
    main(a.EB)
