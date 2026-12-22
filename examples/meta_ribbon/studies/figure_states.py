"""The ring states that the figures draw, in one small file of the repository (single precision, node positions).

    python studies/figure_states.py

From the full states of the studies (``$META_RIBBON_STATES``): the eight shapes of the crease fold and the six of
the kink fold in snapshots.png (four of the crease shapes are also those of demo.png), with their angle, energy and
stability index, and the two stable saddles of the held paths drawn in setup.png. The flat octagon and the flat
star are the rigid polygons of the model (exact). Needs the states of studies/sweep.py, crease_ts.py, folded.py,
kink_branch.py, rolling.py and switch.py.

Writes results/figure_states.npz.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from ring import Ring  # noqa: E402
from states import load_state  # noqa: E402


def load(name):
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def nearest(lam_rad, deg):
    return int(np.argmin(np.abs(np.rad2deg(np.asarray(lam_rad)) - deg)))


def main():
    t0 = time.time()
    Rc, Rk = Ring("creases", 8, start="flat"), Ring("kinks", 8, start="band")
    crease, kink = [], []                                  # (label, angle in deg, E, index, X)
    sw, st = load("sweep_creases_N8"), load_state("sweep_creases_N8_states.npz")
    ts, fo = load("crease_ts_N8"), load("folded_N8")
    A, fb = ts["A"], ts["A"]["fold_branch"]
    zA, zf, zd = load_state("crease_ts_N8_A.npz"), load_state("crease_ts_N8_fold.npz"), load_state("folded_N8_down.npz")
    for deg in (0.0, 40.0):
        k = nearest(st["phi"], deg)
        crease.append(("flat annulus" if deg == 0 else "open loop", deg, sw["records"][k]["E"], sw["records"][k]["index"],
                       Rc.full(st["states"][k])))
    k = nearest(zA["lam"], 80.0)
    crease.append(("open loop", 80.0, A["E"][k], A["index"][k], Rc.full(zA["x"][k])))
    turn = int(np.argmax(zf["lam"]))
    crease.append(("end of open family", float(np.rad2deg(zf["lam"][turn])), fb["E"][turn], fb["index"][turn],
                   Rc.full(zf["x"][turn])))
    k = turn + nearest(zf["lam"][turn:], 80.0)
    crease.append(("transition state", float(np.rad2deg(zf["lam"][k])), fb["E"][k], fb["index"][k], Rc.full(zf["x"][k])))
    for deg in (80.0, 110.0):
        k = nearest(zd["lam"], deg)
        crease.append(("folded star", float(np.rad2deg(zd["lam"][k])), fo["down"]["E"][k], fo["down"]["index"][k],
                       Rc.full(zd["x"][k])))
    crease.append(("zero energy", float(np.rad2deg(zd["lam"][0])), fo["down"]["E"][0], fo["down"]["index"][0],
                   Rc.full(zd["x"][0])))
    swk, stk = load("sweep_kinks_N8"), load_state("sweep_kinks_N8_states.npz")
    k = nearest(stk["psi"], 20.0)
    kink.append(("dome", 20.0, swk["records"][k]["E"], swk["records"][k]["index"], Rk.full(stk["states"][k])))
    kb, ks, kc, ro = load("kink_branch_N8"), load("kink_branch_N8_sides"), load("kink_branch_N8_sides_cont"), \
        load("rolling_kinks_N8")
    _, X, _ = Rk.rigid_polygon(np.pi / 4, 1)
    kink.append(("flat octagon", 45.0, kb["one_turn"]["E_flat"], kb["one_turn"]["index_flat"], X))
    m2, z2 = ks["one_turn"]["branches"]["mode2"], load_state("kink_branch_N8_one_turn_mode2.npz")
    k = nearest(z2["lam"], 60.0)
    kink.append(("saddle", float(np.rad2deg(z2["lam"][k])), m2["E"][k], m2["index"][k], Rk.full(z2["x"][k])))
    zc = load_state("kink_branch_N8_one_turn_mode2_cont.npz")
    k = nearest(zc["lam"], 110.0)
    kink.append(("saddle", float(np.rad2deg(zc["lam"][k])), kc["branch"]["E"][k], kc["branch"]["index"][k],
                 Rk.full(zc["x"][k])))
    kink.append(("peaks at kinks", 80.0, ro["TS"]["E"], ro["TS"]["index"], Rk.full(load_state("rolling_kinks_N8_TS.npy"))))
    psi = 3 * np.pi / 4
    _, X, _ = Rk.rigid_polygon(psi, 3)
    kink.append(("flat star", 135.0, Rk.shell_E(Rk.x_of(X), psi, 0.0), int(Rk.index(Rk.x_of(X), psi, 0.0)), X))
    out = {}
    for fam, rows in (("creases", crease), ("kinks", kink)):
        out[f"{fam}_label"] = np.array([r[0] for r in rows])
        out[f"{fam}_angle"] = np.array([r[1] for r in rows], float)
        out[f"{fam}_E"] = np.array([r[2] for r in rows], float)
        out[f"{fam}_index"] = np.array([r[3] for r in rows], int)
        out[f"{fam}_X"] = np.array([np.asarray(r[4]) for r in rows], np.float32)
    # the stable saddles at which the held paths of Fig. 6 start (setup.png, panels e and f)
    out["setup_kinks_X"] = np.asarray(Rk.full(load_state("switch_kinks_N8_A_min.npy")), np.float32)
    out["setup_creases_X"] = np.asarray(Rc.full(load_state("switch_creases_N8_folds_min.npy")), np.float32)
    path = HERE / "results" / "figure_states.npz"
    np.savez_compressed(path, **out)
    print(f"wrote {path.name}: {len(crease)} + {len(kink)} + 2 states, {path.stat().st_size / 1e3:.0f} kB, "
          f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
