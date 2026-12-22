"""Part 3: survey methods side by side on the transition state between two neighbouring saddles (Fig. 6 case).

    python studies/methods_run.py kinks 8 80 --held _A

Needs results/switch_<kind>_N<N><held>.json and its states (studies/switch.py, the held path from the stable saddle
A): A and the transition state are zeros of the held force refined on the free ring, B is the next zero beyond the
transition state or, where the held displacement turns round there, the state at the turning point refined on the
free ring (studies/switch.py --ends); the held states between A and B give the first path of the path methods.

Every method has the same budget, about 20,000 gradient evaluations (string: 12 images x 12 steps x 40 relaxation
steps of L-BFGS, which uses about 3.5 evaluations per step; elastic band: 10 images x 2,000 steps; binary image
search: 14 rounds x 3 minimisations of at most 230 steps of two images; climb: at most 8,000 steps of about 2.5
evaluations), followed by Newton steps in the raw unknowns; the counts actually used are reported. Success criterion (one
for every method): the Newton-refined end point (|dE/dx_i| <= 1e-6) has exactly one negative Hessian eigenvalue
and the energy of the reference transition state within 1e-6 (relative). "Path converged" (path methods): the
highest image's energy changed by less than 1e-3 of the barrier over the last two steps (string) or the elastic band
met its force tolerance. Seeds: for the path methods, seed 0 is the held path and seeds 1 and 2 move its images by
random noise of 0.1 times their spacing or, with --noise-energy F (string), by noise whose energy in the
preconditioned coordinates, |dy|^2 / 2, is F times the barrier; for the climb, the kick from A is along the softest mode (seed 0), against
it (seed 1) or along a random direction (seed 2); the binary image search has no random element (one run). The
second-order climb (exact sparse Hessian and its lowest eigenvector at every step, raw unknowns) runs from A along and
against the softest mode, at most 1,500 steps or 15 minutes each.

Writes results/methods_<kind>_N<N>.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
STATES = Path(os.environ.get("META_RIBBON_STATES", HERE / "states"))
STATES.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from ring import Ring  # noqa: E402
from states import load_state  # noqa: E402
import methods as M  # noqa: E402


def references(sw, tag, kind, N):
    """A (the start, d0), the transition state next to it on the side of positive d, and B beyond it."""
    zs = sw["zeros"]
    d0 = sw["path"]["d"][int(np.argmin(np.abs(np.asarray(sw["path"]["d"]))))]
    ok = [(j, z) for j, z in enumerate(zs) if z["converged"]]
    ja = min((j for j, z in ok if z["index"] == 0), key=lambda j: abs(zs[j]["d"] - d0))
    ts = sorted((j for j, z in ok if z["index"] == 1 and z["d"] > zs[ja]["d"] + 1e-6), key=lambda j: zs[j]["d"])
    if not ts:
        raise SystemExit("no transition state on the side of positive d")
    jt = ts[0]
    def load(j):
        return load_state(f"switch_{kind}_N{N}{tag}_zero{j}.npy")
    bs = sorted((j for j, z in ok if z["index"] == 0 and z["d"] > zs[jt]["d"] + 1e-6), key=lambda j: zs[j]["d"])
    if bs:
        return (ja, jt, ("zero", bs[0])), load(ja), load(jt), load(bs[0]), zs[bs[0]]["d"]
    # B where the held path turns round in d beyond the transition state (studies/switch.py --ends): the held
    # displacement cannot exceed that of B, so the path reaches B at its turning point
    ends = [(j, e) for j, e in enumerate(sw.get("ends", [])) if e["d"] > zs[jt]["d"] and e["index"] == 0
            and e["converged"]]
    if not ends:
        raise SystemExit("no minimum beyond the transition state (run studies/switch.py --ends)")
    je, e = min(ends, key=lambda t: t[1]["d"])
    return (ja, jt, ("end", je)), load(ja), load(jt), load_state(f"switch_{kind}_N{N}{tag}_end{je}.npy"), e["d"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["creases", "kinks"])
    ap.add_argument("N", type=int)
    ap.add_argument("angle", type=float)
    ap.add_argument("--held", default="_A", help="tag of the held path (studies/switch.py --tag)")
    ap.add_argument("--only", default="", help="comma-separated subset: straight,string,neb,bitss,climb")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--append", action="store_true", help="add the runs to the stored result file")
    ap.add_argument("--noise-energy", type=float, help="string seeds > 0: noise whose energy in the preconditioned "
                    "coordinates (1/2 |dy|^2) is this fraction of the barrier, instead of 0.1 times the image spacing")
    a = ap.parse_args()
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:6.0f} s] {s}", flush=True)

    R = Ring(a.kind, a.N, start="flat" if a.kind == "creases" else "band")
    ang = np.deg2rad(a.angle)
    psi, phi = (0.0, ang) if a.kind == "creases" else (ang, 0.0)
    sw = json.loads((HERE / "results" / f"switch_{a.kind}_N{a.N}{a.held}.json").read_text())
    (ja, jt, jb), x_a, x_ts, x_b, zb = references(sw, a.held, a.kind, a.N)
    P = M.Problem(R, psi, phi, x_a, x_b, x_ts, mu=0.05)
    log(f"references (held-path zeros {ja}, {jt}, {jb}): E_A {P.E_a:.6f}, E_B {P.E_b:.6f}, E_TS {P.E_ts:.6f}; "
        f"barrier {P.E_ts - P.E_a:.4e}; |x_B - x_A| {np.linalg.norm(x_b - x_a):.3f}; band of the preconditioner "
        f"{P.prec.u}; Hessian = {P.per_h} products")
    # the first path: held states from A to B, in path order
    d = np.asarray(sw["path"]["d"])
    free = load_state(f"switch_{a.kind}_N{a.N}{a.held}_free.npy")
    za = sw["zeros"][ja]["d"]
    k_a = int(np.argmin(np.abs(d - za)))
    k_b = k_a + int(np.argmin(np.abs(d[k_a:] - zb)))
    images_12 = M.first_path(P, free[k_a:k_b + 1], 12)
    images_10 = M.first_path(P, free[k_a:k_b + 1], 10)
    E_img = [float(R.E_total(np.asarray(P.to_x(y)), psi, phi)) for y in images_12]
    E_held = [float(R.E_total(free[k], psi, phi)) for k in range(k_a, k_b + 1)]
    log(f"held states {k_a}..{k_b}: E from {min(E_held):.6f} to {max(E_held):.6f}; images: "
        + ", ".join(f"{e:.4f}" for e in E_img))
    log(f"first path: held states {k_a}..{k_b} (d {d[k_a]:.4f} -> {d[k_b]:.4f}), 12 images, highest E "
        f"{max(E_img):.6f} (transition state {P.E_ts:.6f})")
    # a straight segment between neighbouring held states (the same in x and in y, which is affine in x)
    E_mid = [float(R.E_total(0.5 * (free[k] + free[k + 1]), psi, phi)) for k in range(k_a, k_b)]
    log(f"midpoints of straight segments between neighbouring held states: E up to {max(E_mid):.4f}")
    out = dict(kind=a.kind, N=a.N, angle_deg=a.angle, held=a.held, E_A=P.E_a, E_B=P.E_b, E_TS=P.E_ts, mu=P.mu,
               band=P.prec.u, hessian_cost=P.per_h, first_path_highest=max(E_img), straight_midpoints_max=max(E_mid),
               runs=[],
               criterion="Newton-refined end point (|g| <= 1e-6) with index 1 and E within 1e-6 (relative) of E_TS",
               budget="about 20,000 gradient evaluations per run, then Newton steps")
    only = set(a.only.split(",")) if a.only else {"straight", "string", "neb", "bitss", "climb", "ef"}
    res_file = HERE / "results" / f"methods_{a.kind}_N{a.N}.json"
    if a.append and res_file.exists():
        out["runs"] = json.loads(res_file.read_text())["runs"]
    seeds = [int(s) for s in a.seeds.split(",")]

    def save():
        out["seconds"] = time.time() - t0
        (HERE / "results" / f"methods_{a.kind}_N{a.N}.json").write_text(json.dumps(out, indent=1, default=float))

    def record(r):
        out["runs"].append(r)
        log(f"{r['method']} (seed {r.get('seed')}): found {r.get('found')} index {r.get('index')} ok {r.get('ok')} "
            f"path converged {r.get('path_converged')}; {r.get('grad')} gradient evaluations, {r.get('hvp')} Hessian-"
            f"vector products, {r.get('wall', 0):.0f} s" + (f"; {r['error']}" if r.get("error") else ""))
        save()

    def guarded(fn, name, *args, **kw):
        try:
            return fn(*args, **kw)
        except Exception as err:                         # recorded as a failure with its cause
            return dict(method=name, seed=kw.get("seed"), ok=False, error=f"{type(err).__name__}: {err}")

    if "straight" in only:                               # set-up row: the straight line between A and B
        t = np.linspace(0, 1, 12)[:, None]
        line = (1 - t) * P.to_y(x_a) + t * P.to_y(x_b)
        record(guarded(M.run_string, "string from the straight line", P, line, seed=0,
                       label="string from the straight line"))
    if "string" in only:
        kw = dict(noise="0.1 x image spacing")
        if a.noise_energy:
            n = images_12.shape[1]
            kw = dict(sigma=float(np.sqrt(2 * a.noise_energy * (P.E_ts - P.E_a) / n)),
                      noise=f"energy {a.noise_energy:g} x barrier")
        for s in seeds:
            record(guarded(M.run_string, "string", P, images_12, seed=s, **kw))
    if "neb" in only:
        for s in seeds:
            record(guarded(M.run_neb, "elastic band, climbing image", P, images_10, seed=s))
    if "bitss" in only:
        record(guarded(M.run_bitss, "binary image search", P))
    if "climb" in only:
        for s in seeds:
            record(guarded(M.run_climb, "climb along the softest mode from A", P, seed=s))
    if "ef" in only:                                     # second order, raw unknowns: a few seeds as the time allows
        for s in seeds[:2]:
            record(guarded(M.run_ef_climb, "climb along the softest mode from A, exact Hessian every step", P, seed=s))
    save()
    log("done")


if __name__ == "__main__":
    main()
