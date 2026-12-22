"""The outer cap alone, as the paper simulates it for Fig. S17: eta_o = 12.9, theta_o = 77 deg (Fig. S17B), the base
"completely fixed" (S4, separate inner and outer caps), the fluid on the concave face, Gent with J_m = 24, p and
Delta V normalised by mu_o and R_o^3 (R_o: mid-surface radius, Eqs. S1c-S1d). Compared with the highlighted curve of
Fig. S17D, read at 600 dpi (READ below), on 4, 8 and 12 elements through the thickness, a finer arc and a stiffer
bulk modulus, and with a coarse arc (elements three times longer than thick). Then the whole family of Fig. S17D
(20 values of eta_o at theta_o = 76.84 deg) at Delta V / R^3 = 3 and 5, to find which member the highlighted curve is.

Run from the example folder: PYTHONPATH=../../src python studies/outer_cap.py   (about 8 min on a loaded machine).
Writes results/outer_cap.json.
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

from reconfig.models.axisym_solid import AxisymSolid, spherical_cap_mesh  # noqa: E402
from reconfig.volume_control import pressure_volume_path  # noqa: E402

ETA, THETA, JM = 12.9, 77.0, 24.0
# Fig. S17D, highlighted curve (points 1-3 of Fig. S17B on it): p/mu_o at Delta V / R_o^3. Page rendered at 600 dpi;
# axes from the tick marks (in the crop of the panel: Delta V / R^3 = 0, 10, 20, 30 at x = 262.5, 611.0, 959.5, 1308.0
# px; p/mu = 0.1 ... 0.5 at y = 859, 698, 536.5, 375, 213.5 px, 161.4 px per 0.1, p/mu = 0 on the bottom frame); the
# curve is the centre of the black-outlined band (+-3 px = +-0.002 in p/mu, +-0.09 in Delta V / R^3). (A first
# calibration from the tick labels put the readings 0.0005 to 0.005 too low; corrected after the review.)
READ = {1.5: 0.1419, 2.0: 0.1516, 3.0: 0.1620, 5.0: 0.1719, 7.5: 0.1836, 10.0: 0.1978, 12.5: 0.2159, 15.0: 0.2394,
        17.5: 0.2713, 20.0: 0.3151, 22.5: 0.3800, 24.0: 0.4364}
CASES = [dict(nt=4, aspect=1.0), dict(nt=8, aspect=1.0), dict(nt=12, aspect=1.0), dict(nt=8, aspect=0.5),
         dict(nt=8, aspect=1.0, kappa=1e5), dict(nt=4, aspect=3.0)]
# The whole family of Fig. S17D: 20 curves (counted at Delta V / R^3 = 3 and 5 and at p/mu = 0.45); the grid of the map
# in Fig. S17A is eta_o = 5 + 15 k / 19 and theta_o = 40 + 50 k / 19 (k = 0..19: the box at eta 7.37, the marker at
# 12.87 and the column at 76.84 deg). p/mu_o of the 20 curves at Delta V / R^3 = 3, from the top (thickest) down,
# the highlighted one 10th; the 19th and 20th merge into one band at this volume (0.0926, 13 px wide).
FAMILY_V3 = [0.4064, 0.3487, 0.3054, 0.2713, 0.2440, 0.2218, 0.2029, 0.1874, 0.1737, 0.1620, 0.1515, 0.1425, 0.1341,
             0.1273, 0.1205, 0.1146, 0.1093, 0.1043, 0.0975, 0.0975]
FAMILY_V5 = [0.4308, 0.3698, 0.3236, 0.2878, 0.2592, 0.2351, 0.2159, 0.1988, 0.1842, 0.1719, 0.1610, 0.1515, 0.1427,
             0.1353, 0.1282, 0.1217, 0.1161, 0.1109, 0.1040, 0.1040]


def _path(eta, theta, nt, aspect, kappa, v_stop):
    mesh = spherical_cap_mesh(eta, theta, nt=nt, base="clamped", ring=False, aspect=aspect)
    s = AxisymSolid(mesh, [(1.0, JM)], kappa, cavity=[("inner", 1.0)])
    path = pressure_volume_path(s, p_ref=4.0 / eta ** 2, v_ref=1.0, ds=0.005, ds_max=0.05, max_steps=8000,
                                stop=lambda q, p, V, dV: p > 0.505 or V > v_stop)
    V, p = np.asarray(path.V), np.asarray(path.p)
    if np.any(np.diff(V) <= 0):
        raise RuntimeError("the volume does not grow monotonically along the path")
    return s, path, V, p


def run_case(nt, aspect=1.0, kappa=1e4, eta=ETA, theta=THETA):
    t0 = time.time()
    s, path, V, p = _path(eta, theta, nt, aspect, kappa, 32.0)
    out = dict(eta=eta, theta=theta, nt=nt, aspect=aspect, kappa=kappa, n_free=s.n_free, points=len(V),
               message=path.curve.message, V_end=float(V[-1]), p_end=float(p[-1]),
               p_at={str(v): float(np.interp(v, V, p)) for v in READ if v <= V[-1]},
               initial_dpdV=float((p[1] - p[0]) / (V[1] - V[0])), seconds=time.time() - t0)
    out["difference_percent"] = {str(v): 100.0 * (out["p_at"][str(v)] / READ[v] - 1.0) for v in READ if v <= V[-1]}
    return out


def family(theta=40.0 + 50.0 * 14 / 19, nt=4):
    rows = []
    for k in range(20):
        eta = 5.0 + 15.0 * k / 19
        s, path, V, p = _path(eta, theta, nt, 1.0, 1e4, 5.5)
        p3, p5 = float(np.interp(3.0, V, p)), float(np.interp(5.0, V, p))
        rows.append(dict(k=k, eta=eta, p_V3=p3, p_V5=p5, read_V3=FAMILY_V3[k], read_V5=FAMILY_V5[k],
                         diff_V3_percent=100 * (p3 / FAMILY_V3[k] - 1), diff_V5_percent=100 * (p5 / FAMILY_V5[k] - 1)))
        print(json.dumps(rows[-1]), flush=True)
    return dict(theta=theta, nt=nt, rows=rows)


def main():
    res = dict(eta=ETA, theta=THETA, read=READ, cases=[])
    res["family"] = family()
    for c in CASES + [dict(nt=8, aspect=1.0, eta=5.0 + 15.0 * 9 / 19, theta=40.0 + 50.0 * 14 / 19)]:
        r = run_case(**c)
        res["cases"].append(r)
        print(json.dumps({k: v for k, v in r.items() if k != "p_at"}), flush=True)
        (HERE / "results").mkdir(exist_ok=True)
        (HERE / "results" / "outer_cap.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
