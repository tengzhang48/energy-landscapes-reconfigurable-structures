"""The energy at fixed volume against a prescribed pole displacement (the probe behind landscape.png) on 4, 8 and 12
elements through the thickness, at Delta V / R^3 = 0.70 and 0.75 (closer to the limit point).

For each case: the folds of the pole-controlled curve (points where the prescribed pole displacement turns back),
the zeros of the pole force f (stationary points at fixed volume; each is refined by Newton's method with the pole
free and classified by its index on the volume constraint), and the largest energy along the curve. At 8 elements
and 0.70 the curve is recomputed with a five times smaller step, and the softest mode of the problem with the pole
and the volume held is computed at each fold. The same is done with a distributed coordinate instead of the
pole node: the area-weighted mean vertical displacement of the outer face within 20 deg of the pole (the coordinate
of landscape.png).

Run from the example folder: PYTHONPATH=../../src python studies/probe_mesh.py   (about 6 min on a loaded machine;
--plot-only redraws the figures from results/probe_mesh.json). Writes results/probe_mesh.json, probe_mesh.png
(pole node held) and probe_patch.png (pole region held).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from scipy.linalg import null_space  # noqa: E402

from caps import single_cap  # noqa: E402
from landscape import (classify_fixed_volume, energy_vs_patch, energy_vs_pole, pole_patch_weights,  # noqa: E402
                       pole_y, states_at_volume)
from reconfig.volume_control import constrained_newton, residual_tolerance  # noqa: E402

VOLUMES = (0.70, 0.75)
MESHES = (4, 8, 12)
DENSE_LIMIT = 2000           # dense eigenvalues only below this many unknowns
PATCH_DEG = 20.0             # the distributed coordinate: mean vertical displacement of the outer face within 20 deg


def _match(st, ref, barrier):
    for name, x in ref.items():
        if abs(st["E"] - x["E"]) <= 1e-6 * barrier and abs(st["y"] - x["y"]) <= 1e-6:
            return name
    return "other"


def _held_pole_mode(s, mesh, q, p, dof):
    """Lowest eigenvalue of the Hessian on {b . dq = 0, dq_pole = 0} and where its mode is largest on the outer
    face (polar angle in degrees; 0 is the pole)."""
    H = s.hessian(q, p).toarray()
    b = np.asarray(s.grad_volume(q))
    e = np.zeros_like(b)
    e[dof] = 1.0
    Z = null_space(np.vstack([b, e]))
    w, U = np.linalg.eigh(Z.T @ H @ Z)
    u = np.zeros(2 * mesh.n_nodes)
    u[s.free] = Z @ U[:, 0]
    surf = mesh.surfaces["outer"]
    X = np.asarray(mesh.X)
    mag = np.linalg.norm(u.reshape(-1, 2)[surf], axis=1)
    phi = np.degrees(np.arctan2(X[surf, 0], X[surf, 1]))
    j = int(np.argmax(mag))
    return dict(lowest=float(w[0]), next=float(w[1]), peak_polar_angle=float(phi[j]),
                pole_over_peak=float(mag[0] / mag[j]), base_over_peak=float(mag[-1] / mag[j]))


def analyse(s, mesh, path, nt, V0, *, step=1.0, modes=False, coord="pole"):
    t0 = time.time()
    dense = s.n_free < DENSE_LIMIT
    st = states_at_volume(s, path, V0, dense=dense)
    if len(st) != 3:
        return dict(nt=nt, V0=V0, n_states=len(st))
    A, S, B = st
    if coord == "pole":
        ycoord = lambda q: pole_y(s, mesh, q)  # noqa: E731
    else:
        c = pole_patch_weights(s, mesh, PATCH_DEG)
        ycoord = lambda q: float(c @ np.asarray(q))  # noqa: E731
    ref = {k: dict(E=x["E"], y=ycoord(x["q"]), index_v=x["index_v"]) for k, x in zip("ASB", st)}
    barrier = S["E"] - A["E"]
    if coord == "pole":
        prof = energy_vs_pole(s, mesh, path, V0, q_start=A["q"], p_start=A["p"], direction=-1.0,
                              y_stop=ref["B"]["y"] - 0.02, max_steps=int(5000 / step), ds=0.004 * step,
                              ds_max=0.02 * step)
    else:
        prof = energy_vs_patch(s, mesh, path, V0, q_start=A["q"], p_start=A["p"], direction=-1.0,
                               stop_at=ref["B"]["y"] - 0.02, phi_deg=PATCH_DEG, max_steps=int(5000 / step),
                               ds=0.004 * step, ds_max=0.02 * step)
    y, E, f = prof["y"], prof["E"] - A["E"], prof["f"]
    dy = np.diff(y)
    folds = [k for k in range(1, len(dy)) if dy[k - 1] * dy[k] < 0]
    zeros = [k for k in range(1, len(f) - 1) if f[k] * f[k + 1] < 0]
    gtol = residual_tolerance(s, float(path.scale[-1]))
    stationary = []
    for k in zeros:
        t = f[k] / (f[k] - f[k + 1])            # linear interpolation to the zero of f between points k and k+1
        starts = [((1 - t) * prof["Q"][k] + t * prof["Q"][k + 1], (1 - t) * prof["p"][k] + t * prof["p"][k + 1]),
                  (prof["Q"][k], prof["p"][k]), (prof["Q"][k + 1], prof["p"][k + 1])]
        x = dict(k=k, y_probe=float((1 - t) * y[k] + t * y[k + 1]), E_probe=float((1 - t) * E[k] + t * E[k + 1]))
        for q0, p0 in starts:
            try:
                q, p, _, it, _ = constrained_newton(s, q0, p0, V0, gtol=gtol, max_iter=60)
            except RuntimeError as err:
                x["newton"] = str(err)
                continue
            cl = classify_fixed_volume(s, q, p, dense=dense)
            x.update(E=float(s.energy(q)), y=ycoord(q), index_v=cl["index_v"],
                     index_v_dense=cl.get("index_v_dense"), newton_iterations=it, newton="converged")
            x["is"] = _match(x, ref, barrier)
            x["E"] -= A["E"]
            break
        stationary.append(x)
    km = int(np.argmax(E))
    # Newton with the pole free started at the curve's highest point (the start the probe row of Part 3 uses)
    try:
        q, p, _, it, _ = constrained_newton(s, prof["Q"][km], prof["p"][km], V0, gtol=gtol, max_iter=60)
        x = dict(E=float(s.energy(q)), y=ycoord(q))
        newton_from_max = dict(newton="converged", iterations=it, is_=_match(x, ref, barrier))
    except RuntimeError as err:
        newton_from_max = dict(newton=str(err))
    dz = np.linalg.norm(np.diff(prof["Q"], axis=0), axis=1)
    out = dict(nt=nt, V0=V0, coord=coord, step=step, n_free=s.n_free, n_states=3, barrier=barrier,
               states={k: dict(E=v["E"] - A["E"], y=v["y"], index_v=v["index_v"]) for k, v in ref.items()},
               points=len(y), message=prof["message"], monotone=bool(np.all(dy < 0)),
               folds=[dict(k=k, y=float(y[k]), E=float(E[k]), f=float(f[k])) for k in folds],
               stationary=stationary, max=dict(k=km, y=float(y[km]), E=float(E[km]), f=float(f[km])),
               newton_from_max=newton_from_max,
               largest_step_over_median=float(np.max(dz) / np.median(dz)),
               y=y.tolist(), E=E.tolist(), f=f.tolist(), p=prof["p"].tolist())
    if modes:
        dof = s.dof(mesh.nodes["pole_outer"], 1)
        out["fold_modes"] = [dict(k=k, **_held_pole_mode(s, mesh, prof["Q"][k], prof["p"][k], dof)) for k in folds]
        out["shapes"] = {name: np.asarray(s.full_x(prof["Q"][k]))[mesh.surfaces["outer"]].tolist()
                         for name, k in [("A", 0), ("largest energy", km)] + [(f"fold {i + 1}", k) for i, k in
                                                                              enumerate(folds)]}
        out["shapes"]["S"] = np.asarray(s.full_x(S["q"]))[mesh.surfaces["outer"]].tolist()
    out["seconds"] = time.time() - t0
    return out


def plot(res, coord="pole"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
    colors = {4: "#9db9e8", 8: "#2a6fdb", 12: "#0b2e6b"}
    fig, axs = plt.subplots(len(VOLUMES), 3, figsize=(11.5, 3.0 * len(VOLUMES)), squeeze=False)
    for i, V0 in enumerate(VOLUMES):
        for r in res["runs"]:
            if r["V0"] != V0 or r.get("n_states") != 3 or r["step"] != 1.0 or r.get("coord", "pole") != coord:
                continue
            c = colors[r["nt"]]
            y, E, f = np.array(r["y"]), np.array(r["E"]) * 1e4, np.array(r["f"])
            lab = f"{r['nt']} elements"
            axs[i, 0].plot(y, E, color=c, lw=1.4, label=lab)
            axs[i, 1].plot(y, f, color=c, lw=1.4, label=lab)
            axs[i, 2].plot(np.arange(len(y)), y, color=c, lw=1.4, label=lab)
            for fd in r["folds"]:
                axs[i, 0].plot(fd["y"], fd["E"] * 1e4, "x", color=c, ms=6)
                axs[i, 1].plot(fd["y"], fd["f"], "x", color=c, ms=6)
                axs[i, 2].plot(fd["k"], fd["y"], "x", color=c, ms=6)
            sS = r["states"]["S"]
            axs[i, 0].plot(sS["y"], sS["E"] * 1e4, "^", color=c, mec="k", ms=6)
            axs[i, 1].plot(sS["y"], 0.0, "^", color=c, mec="k", ms=6)
        axs[i, 0].set_ylabel(f"E - E_A at fixed volume (1e-4 mu R^3)\nDelta V / R^3 = {V0}")
        word = "pole" if coord == "pole" else "mean displacement of the pole region"
        axs[i, 1].set_ylabel("force on the held " + ("pole" if coord == "pole" else "region") + " f (mu R^2)")
        axs[i, 1].axhline(0.0, color="#888", lw=0.6)
        axs[i, 2].set_ylabel(("pole displacement" if coord == "pole" else "mean displacement") + " / R")
        for ax in axs[i, :2]:
            ax.set_xlabel(("prescribed pole displacement" if coord == "pole" else "prescribed " + word) + " / R")
        axs[i, 2].set_xlabel("step along the curve")
    axs[0, 0].legend(frameon=False)
    held = "the pole node held" if coord == "pole" else "the pole region held"
    axs[0, 0].set_title(f"energy, {held} (x: folds, triangles: S)", fontsize=8)
    axs[0, 1].set_title("force on the held part (zeros: stationary points at fixed volume)", fontsize=8)
    axs[0, 2].set_title("prescribed displacement along the curve", fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / ("probe_mesh.png" if coord == "pole" else "probe_patch.png"), dpi=130)


def main():
    t0 = time.time()
    runs = []
    for nt in MESHES:
        r, d = single_cap("thick_roller", nt=nt)
        s, mesh, path = d["solid"], d["mesh"], d["path"]
        for V0 in VOLUMES:
            a = analyse(s, mesh, path, nt, V0, modes=(nt == 8 and V0 == VOLUMES[0]))
            runs.append(a)
            print(json.dumps({k: v for k, v in a.items() if k not in ("y", "E", "f", "p", "shapes")}), flush=True)
            if nt == 8 and V0 == VOLUMES[0]:
                b = analyse(s, mesh, path, nt, V0, step=0.2)
                runs.append(b)
                print(json.dumps({k: v for k, v in b.items() if k not in ("y", "E", "f", "p", "shapes")}), flush=True)
            c = analyse(s, mesh, path, nt, V0, coord="patch")
            runs.append(c)
            print(json.dumps({k: v for k, v in c.items() if k not in ("y", "E", "f", "p", "shapes")}), flush=True)
        res = dict(volumes=VOLUMES, meshes=MESHES, runs=runs, seconds=time.time() - t0)
        (HERE / "results").mkdir(exist_ok=True)
        (HERE / "results" / "probe_mesh.json").write_text(json.dumps(res, indent=1))
    plot(res, "pole")
    plot(res, "patch")


if __name__ == "__main__":
    if "--plot-only" in sys.argv:
        res = json.loads((HERE / "results" / "probe_mesh.json").read_text())
        plot(res, "pole")
        plot(res, "patch")
    else:
        main()
