"""Fig. 6 of the paper: rotated copies of the saddle-shaped ring, switched by a prescribed displacement (Parts 1.4
and 2.3 of the example).

    python studies/switch.py kinks 8 80        # 8 kinks, psi = 80 deg
    python studies/switch.py creases 8 80      # 8 creases, phi = 80 deg

1. The stable shape at the given angle is taken from the sweep and relaxed again from five random perturbations
   (seeds 0-4, 1e-4 l): the distinct minima found, their energies and indices.
2. Its orientation: the heights of the centre line above its mean plane at the side midpoints and at the folds.
3. The held path (switching.Held): the midpoints of two opposite sides at height d, those of the two sides at 90
   degrees on a horizontal line; followed in d both ways by continuation, with E, the reaction F = dE/dd and the
   index of the held ring.
4. Every zero of F is refined on the free ring (Newton) and its index counted; the copy one side further on
   (relabelled nodes) is compared with the end of the path.

Writes results/switch_<kind>_N<N>.json.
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

import jax.numpy as jnp  # noqa: E402

from ring import Ring  # noqa: E402
from states import load_state  # noqa: E402
from paths import relax  # noqa: E402
from switching import Held, heights, refine_free, zero_crossings  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["creases", "kinks"])
    ap.add_argument("N", type=int)
    ap.add_argument("angle", type=float)
    ap.add_argument("--dmax", type=float, default=0.25)
    ap.add_argument("--ds", type=float, default=0.05, help="first arclength step in (x, d)")
    ap.add_argument("--ds-max", type=float, default=0.3, help="largest arclength step: the shape changes much more "
                    "than d when the saddle rolls (|dx/dd| ~ 400 for 8 creases at 80 deg)")
    ap.add_argument("--max-points", type=int, default=400)
    ap.add_argument("--source", required=True, help="npz in the states folder with arrays x and lam (a branch), or "
                    "npy with one state")
    ap.add_argument("--at", choices=["sides", "folds"], default="sides", help="held points at side midpoints "
                    "(Fig. 6A) or at folds (Fig. 6D: creases)")
    ap.add_argument("--blue", default="", help="the two held sides or folds, e.g. 0,4 (default: from the saddle fit)")
    ap.add_argument("--red", default="", help="the two sliding sides or folds, e.g. 2,6")
    ap.add_argument("--tag", default="", help="suffix of the result and state files")
    ap.add_argument("--ends", action="store_true", help="only refine on the free ring the states where the stored "
                    "path turns round in d, and compare them with the start relabelled by whole sides")
    ap.add_argument("--recompute", action="store_true", help="only recompute E along the stored path (the stored "
                    "values before 13 November 16:00 UTC took the held state without moving it onto the ring's "
                    "three point constraints)")
    a = ap.parse_args()
    t0 = time.time()

    def log(s):
        print(f"[{time.time() - t0:6.0f} s] {s}", flush=True)

    R = Ring(a.kind, a.N, start="flat" if a.kind == "creases" else "band")
    ang = np.deg2rad(a.angle)
    psi, phi = (0.0, ang) if a.kind == "creases" else (ang, 0.0)
    if a.ends:
        res_file = HERE / "results" / f"switch_{a.kind}_N{a.N}{a.tag}.json"
        out = json.loads(res_file.read_text())
        d = np.asarray(out["path"]["d"])
        free = load_state(f"switch_{a.kind}_N{a.N}{a.tag}_free.npy")
        x0 = load_state(f"switch_{a.kind}_N{a.N}{a.tag}_min.npy")
        X0 = R.gauge(np.asarray(R.full(x0)))
        ends = []
        for k in range(1, len(d) - 1):
            if (d[k] - d[k - 1]) * (d[k + 1] - d[k]) < 0:            # d turns round here
                st = refine_free(R, np.asarray(R.full(free[k])), psi, phi, gtol=1e-6)
                X = R.gauge(np.asarray(R.full(st["x"])))
                dist = {s_: float(np.linalg.norm(R.gauge(R.shifted(X0, s_)) - X)) for s_ in range(-R.N // 2, R.N // 2 + 1)}
                close = [s_ for s_ in dist if dist[s_] < 1e-5]           # several shifts can give the same state
                near = min(close, key=abs) if close else min(dist, key=dist.get)
                ends.append(dict(k=k, d=float(d[k]), E_path=float(out["path"]["E"][k]), F=float(out["path"]["F"][k]),
                                 E_free=st["E"], index=st["index"], converged=st["converged"], copy_of_start=near,
                                 distance_to_copy=dist[near], copies=close))
                np.save(STATES / f"switch_{a.kind}_N{a.N}{a.tag}_end{len(ends) - 1}.npy", st["x"])
                log(f"  d turns round at {d[k]:+.5f} (E on the path {out['path']['E'][k]:.6f}, F {out['path']['F'][k]:+.3f}):"
                    f" free ring E {st['E']:.7f}, index {st['index']}; the start relabelled by {near} side(s), distance "
                    f"{dist[near]:.1e}")
        out["ends"] = ends
        res_file.write_text(json.dumps(out, indent=1))
        return
    if a.recompute:
        res_file = HERE / "results" / f"switch_{a.kind}_N{a.N}.json"
        out = json.loads(res_file.read_text())
        x0 = load_state(f"switch_{a.kind}_N{a.N}_min.npy")
        held = Held(R, np.asarray(R.full(x0)), psi, phi, tuple(out["blue_sides"]), tuple(out["red_sides"]),
                    at=out.get("held_at", "sides"))
        z = load_state(f"switch_{a.kind}_N{a.N}_path.npz")
        d, X = z["d"], z["X"]
        E = np.array([held.shell_E(x, dd) for x, dd in zip(X, d)])
        out["path"]["E"] = E.tolist()
        for j, zz in enumerate(out["zeros"]):
            k = int(np.argmin(np.abs(d - zz["d"]) + 1e9 * (np.abs(d - zz["d"]) > 0.01)))
            zz["E_path_nearest"] = float(E[k])
            zz.pop("E_path", None)
            xz = load_state(f"switch_{a.kind}_N{a.N}_zero{j}.npy")
            em, eb, ep, eg = (float(v) for v in R.parts(jnp.asarray(xz), jnp.float64(psi), jnp.float64(phi)))
            zz["parts"] = dict(membrane=em, bending=eb, crease_penalty=ep, ghost=eg, total=em + eb + ep + eg)
        out["E_max_path"], out["d_at_E_max"] = float(np.max(E)), float(d[int(np.argmax(E))])
        out["E_min_path"] = float(np.min(E))
        out["recomputed"] = "E along the path recomputed with the held state moved onto the ring's constraints"
        res_file.write_text(json.dumps(out, indent=1))
        log(f"recomputed E along {len(d)} path points: min {np.min(E):.6f}, max {np.max(E):.6f} at d = "
            f"{out['d_at_E_max']:.5f}; free stationary states: " + ", ".join(
                f"d {zz['d']:.4f} E {zz['E_free']:.6f} index {zz['index']}" for zz in out["zeros"][:4]))
        return
    if a.source.endswith(".npy"):
        x_start = load_state(a.source)
        log(f"{a.kind} N = {a.N} at {a.angle} deg: start from {a.source}")
    else:
        src = load_state(a.source)
        xs = src[[k for k in src.files if k.startswith("x") or k == "A"][0]]
        lams = src[[k for k in src.files if k.startswith("lam")][0]]
        i = int(np.argmin(np.abs(lams - ang)))
        x_start = xs[i]
        log(f"{a.kind} N = {a.N} at {a.angle} deg: start from {a.source} at {np.rad2deg(lams[i]):.3f} deg")
    # Newton at exactly the angle from the nearest branch point
    st = refine_free(R, np.asarray(R.full(x_start)), psi, phi, gtol=1e-6)
    x0, E0 = st["x"], st["E"]
    hm, hf = heights(R, np.asarray(R.full(x0)))
    out = dict(kind=a.kind, N=a.N, angle_deg=a.angle, source=a.source,
               start=dict(E=E0, index=st["index"], converged=st["converged"], h_mid=hm.tolist(), h_fold=hf.tolist()))
    log(f"  start: E {E0:.6f} index {st['index']} (converged {st['converged']}); heights at side midpoints "
        f"{np.round(hm, 4).tolist()}")
    # saddle orientation from the side-midpoint heights: h ~ A cos(2 (theta - Theta)); the held sides are those
    # nearest to the zeros of the fitted saddle (the paper's middle stable shape has its four marked points there)
    th = 2 * np.pi * (np.arange(a.N) + 0.5) / a.N
    G = np.stack([np.cos(2 * th), np.sin(2 * th), np.ones_like(th)], axis=1)
    c, *_ = np.linalg.lstsq(G, hm, rcond=None)
    Theta = 0.5 * np.arctan2(c[1], c[0])
    zeros = Theta + np.pi / 4 + np.arange(4) * np.pi / 2
    near = [int(np.argmin(np.abs(np.angle(np.exp(1j * (th - z)))))) for z in zeros]
    blue, red = (near[0], near[2]), (near[1], near[3])
    if a.blue and a.red:
        blue = tuple(int(k) for k in a.blue.split(","))
        red = tuple(int(k) for k in a.red.split(","))
    out.update(blue_sides=list(blue), red_sides=list(red), held_at=a.at, saddle_amplitude=float(np.hypot(c[0], c[1])),
               saddle_angle_deg=float(np.rad2deg(Theta)))
    log(f"  fitted saddle amplitude {np.hypot(c[0], c[1]):.4f} at {np.rad2deg(Theta):.2f} deg; held sides: blue "
        f"{blue}, red {red}")
    held = Held(R, np.asarray(R.full(x0)), psi, phi, blue, red, at=a.at)
    log(f"  held at {a.at}: blue {blue}, red {red}")
    log(f"  d0 = {held.d0:.5f}, F(d0) = {held.force(held.x_of(held.Y0), held.d0):.3e}")
    paths = {}
    for direction, nm in ((1.0, "up"), (-1.0, "down")):
        p = held.path(direction, -a.dmax, a.dmax, ds=a.ds, ds_max=a.ds_max, max_points=a.max_points, gtol=1e-6)
        paths[nm] = p
        log(f"  path {nm}: {len(p['d'])} points, d {p['d'][0]:.4f} -> {p['d'][-1]:.4f}, indices "
            f"{sorted(set(p['index'].tolist()))}, {p['message']}, {p['evaluations']} evaluations")
    # join: down reversed + up
    d = np.concatenate([paths["down"]["d"][::-1], paths["up"]["d"][1:]])
    E = np.concatenate([paths["down"]["E"][::-1], paths["up"]["E"][1:]])
    F = np.concatenate([paths["down"]["F"][::-1], paths["up"]["F"][1:]])
    idx = np.concatenate([paths["down"]["index"][::-1], paths["up"]["index"][1:]])
    X = np.concatenate([paths["down"]["states"][::-1], paths["up"]["states"][1:]])
    out["path"] = dict(d=d.tolist(), E=E.tolist(), F=F.tolist(), index=idx.tolist(),
                       evaluations=int(paths["up"]["evaluations"] + paths["down"]["evaluations"]))
    # 3. zeros of F, refined on the free ring
    zs = []
    for k, dz, w in zero_crossings(d, F):
        xg = (1 - w) * X[k] + w * X[min(k + 1, len(X) - 1)]
        Xfree = held.free_state(xg, dz)
        rf = refine_free(R, Xfree, psi, phi, gtol=1e-6)
        zs.append(dict(d=dz, E_path=float((1 - w) * E[k] + w * E[min(k + 1, len(E) - 1)]), E_free=rf["E"],
                       index=rf["index"], converged=rf["converged"], held_index=int(idx[k])))
        log(f"  F = 0 at d = {dz:.5f}: E on the path {zs[-1]['E_path']:.6f}; free ring: E {rf['E']:.6f}, index "
            f"{rf['index']} (converged {rf['converged']})")
        np.save(STATES / f"switch_{a.kind}_N{a.N}{a.tag}_zero{len(zs) - 1}.npy", rf["x"])
    out["zeros"] = zs
    out["E_max_path"] = float(np.max(E))
    out["d_at_E_max"] = float(d[int(np.argmax(E))])
    np.savez_compressed(STATES / f"switch_{a.kind}_N{a.N}{a.tag}_path.npz", d=d, X=X)
    # the same states as free-ring unknowns (moved onto the ring's three point constraints): a first path for the
    # path methods of Part 3 (studies/methods_run.py --first-path held)
    free = np.array([np.asarray(R.x_of(held.free_state(x, dd))) for x, dd in zip(X, d)])
    np.save(STATES / f"switch_{a.kind}_N{a.N}{a.tag}_free.npy", free)
    np.save(STATES / f"switch_{a.kind}_N{a.N}{a.tag}_min.npy", x0)
    out["seconds"] = time.time() - t0
    (HERE / "results" / f"switch_{a.kind}_N{a.N}{a.tag}.json").write_text(json.dumps(out, indent=1))
    log("done")


if __name__ == "__main__":
    main()
