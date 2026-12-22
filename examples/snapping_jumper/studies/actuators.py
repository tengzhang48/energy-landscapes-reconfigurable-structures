"""The two-cap actuators A, B, C of the paper as the paper simulates them (S4.B, "Full actuators"): one axisymmetric
body with one fluid cavity between the caps, u_x = 0 on the axis and u_y = 0 at the point of contact of the two caps
(point 6, Fig. S13A); geometry from Eqs. S1-S6 (R_i = 30 mm, ring R_i/30 by R_i/10); Gent, J_m = 24, mu = 0.35 MPa
(Elite Double 32) for both caps of A and B and for the inner cap of C, 0.06 MPa (Elite Double 8) for the outer cap of
C (p. 2, S2, S4). The joint of the outer cap on the ring is not stated; both variants the drawings allow are run:
"bond" (the outer cap's base bonded to the ring's top face) and "point6" (only point 6 shared, the line contact of
Fig. S1). Meshes: nt_min elements through the thinner cap and elements aspect times as long along the arcs.

Run from the example folder: PYTHONPATH=../../src python studies/actuators.py DESIGN   (DESIGN = A, B or C; about 30
min for A, 7 min for B or C on a loaded machine). Writes results/actuator_DESIGN.json. Units: mm, MPa, so energies in
mJ, volumes in mm^3 (1 mL = 1000 mm^3), pressures x 1000 in kPa.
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

from caps import JM, snap_summary  # noqa: E402
from reconfig.models.axisym_solid import AxisymSolid, actuator_mesh  # noqa: E402
from reconfig.volume_control import pressure_volume_path  # noqa: E402

MU_32, MU_8 = 0.35, 0.06             # MPa (S4)
R_I = 30.0                           # mm (S2)
DESIGNS = {"A": (30.0, 60.0, 16.5, 90.0, MU_32), "B": (8.5, 60.0, 16.5, 90.0, MU_32),
           "C": (8.5, 60.0, 16.5, 90.0, MU_8)}          # eta_i, theta_i, eta_o, theta_o, mu_o (S2)
PAPER = {"A": (0.875, 7.68), "B": (5.67, 7.55), "C": (31.4, 20.89)}  # Delta E (mJ), Delta y_pole (mm), p. 2
MESHES = {"A": [(4, 1.0), (6, 1.0), (4, 0.5)], "B": [(4, 1.0), (8, 1.0), (4, 0.5)], "C": [(4, 1.0), (8, 1.0), (4, 0.5)]}
POLES = ("pole_i_outer", "pole_i_mid", "pole_i_inner")


def one(design, joint, nt_min, aspect, kappa=1e4):
    t0 = time.time()
    eta_i, th_i, eta_o, th_o, mu_o = DESIGNS[design]
    mesh = actuator_mesh(eta_i, th_i, eta_o, th_o, R_i=R_I, nt_min=nt_min, aspect=aspect, joint=joint)
    s = AxisymSolid(mesh, [(MU_32, JM), (mu_o, JM)], kappa, cavity=[("outer_inner", 1.0), ("inner_outer", -1.0)])
    v_stop = 70e3 if design == "C" else 45e3
    path = pressure_volume_path(s, p_ref=4e-3, v_ref=30e3, ds=0.005, ds_max=0.03, max_steps=6000,
                                stop=lambda q, p, V, dV: V > v_stop)
    V, p = np.asarray(path.V), np.asarray(path.p)
    out = dict(design=design, joint=joint, nt_min=nt_min, aspect=aspect, n_free=s.n_free, points=len(V),
               message=path.curve.message)
    X = np.asarray(mesh.X)
    ground = mesh.info["ring_bottom"]
    try:
        summ, ev = snap_summary(s, mesh, path, pole_names=POLES)
        L = ev["L"]
        out.update(snaps=True, dE_drop=summ["dE_drop"], dE_area=summ["dE_area"], dy=summ["dy"],
                   L_mL=L["V"] / 1e3, L_kPa=L["p"] * 1e3, I_kPa=ev["I"]["p"] * 1e3, M_mL=ev["M"]["V"] / 1e3,
                   pmax_kPa=summ["p_max"] * 1e3, V_pmax_mL=summ["V_at_p_max"] / 1e3,
                   h_imp={nm: float(X[mesh.nodes[nm], 1] + s.node_disp(L["q"], mesh.nodes[nm])[1] - ground)
                          for nm in POLES},
                   pole_disp_before={nm: float(s.node_disp(L["q"], mesh.nodes[nm])[1]) for nm in POLES})
        if joint == "point6":
            # the outer cap's base nodes against the ring's top nodes they started on (no contact in this variant)
            info = mesh.info
            pairs = [(int(info["cap_o"][-1, j]), int(info["ring_top"][info["nti"] + j])) for j in
                     range(1, info["nto"] + 1)]
            gaps = []
            for qq in (L["q"], ev["I"]["q"]):
                x = np.asarray(s.full_x(qq)).reshape(-1, 2)
                gaps.append([float(x[a, 1] - x[b, 1]) for a, b in pairs])
            out["base_gap_mm_before_after"] = gaps            # > 0: lifted off; < 0: would penetrate the ring
    except ValueError as e:
        out.update(snaps=False, error=str(e))
    k = np.linspace(0, len(V) - 1, min(len(V), 400)).astype(int)
    out["curve"] = dict(V_mL=(V[k] / 1e3).tolist(), p_kPa=(p[k] * 1e3).tolist())
    vol = {"A": (2.0, 4.0, 6.0), "B": (5.0, 10.0, 15.0), "C": (10.8, 20.7, 30.8)}[design]
    first = int(np.argmax(np.diff(V) < 0)) if np.any(np.diff(V) < 0) else len(V) - 1   # before the first fold
    out["p_kPa_at"] = {str(v): float(np.interp(v * 1e3, V[:first + 1], p[:first + 1]) * 1e3) for v in vol
                       if v * 1e3 <= V[first]}
    out["seconds"] = time.time() - t0
    return out


def main(design):
    res = dict(design=design, paper=PAPER[design], runs=[])
    for joint in ("bond", "point6"):
        for nt_min, aspect in MESHES[design]:
            r = one(design, joint, nt_min, aspect)
            res["runs"].append(r)
            print(json.dumps({k: v for k, v in r.items() if k != "curve"}), flush=True)
            (HERE / "results").mkdir(exist_ok=True)
            (HERE / "results" / f"actuator_{design}.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
