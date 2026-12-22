"""Structures of the example: loading the geometries, poses, compatible states.

Geometries (see SETUP.md): the 2P4B is the paper's SI Table 1; the 3P6B is
reconstructed from the source-data MATLAB figures of SI Figs. 11d and 12d
(the paper's own design; node coordinates at configuration 1, fixed nodes of
the ground plate, bars with rest lengths).

Units: the paper gives none for the design coordinates; the stiffnesses are
N/m (main text p. 5-6), so coordinates are metres and energies joules.
"""
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from reconfig.models.pin_truss import PinTruss, from_geometry

HERE = Path(__file__).resolve().parent

#: Model stiffnesses (N/m), main text p. 5-6. Plate = triangulated plate bars,
#: bar = bars between plates. Model values of the path finding, not printed
#: parts.
STIFFNESS = {"2P4B": dict(k_bar=1.0, k_plate=10.0),
             "3P6B": dict(k_bar=0.1, k_plate=40.0)}

#: NEB band springs ("elastic bands", main text p. 5-6, SI Sec. 4.2).
BAND_SPRING = {"2P4B": 10.0, "3P6B": 0.5}


def load(name):
    """Geometry dict of ``p2p4b`` or ``p3p6b``."""
    return json.loads((HERE / "data" / f"{name}_geometry.json").read_text())


def build(name, k_bar=None, k_plate=None):
    """(PinTruss, geometry) for 'p2p4b' or 'p3p6b', with optional stiffness overrides."""
    g = load(name)
    s = dict(STIFFNESS[g["name"]])
    if k_bar is not None:
        s["k_bar"] = k_bar
    if k_plate is not None:
        s["k_plate"] = k_plate
    plates = {k: v for k, v in g["plates"].items() if k not in ("ground", "A")}
    t = from_geometry(g["nodes_cfg1"], [(*b["nodes"], b["l0"]) for b in g["bars"]],
                      plates, tuple(g["fixed"]), **s)
    return t, g


def moving_plates(g):
    """(name, joint indices) of each moving plate, in name order."""
    order = sorted(g["plates"].items(), key=lambda kv: kv[0])
    return [(k, v) for k, v in order if k not in ("ground", "A")]


def pose(t: PinTruss, u, joints, reference=None):
    """Pose (x, y, theta in degrees) of a plate from its joints.

    ``reference`` is the position at configuration 1 of the plate's reference
    point (the point the paper prescribes); the returned (x, y) is where that
    material point sits now. Without ``reference`` the joint centroid is used.
    """
    X = t.unpack(u)[joints]
    X0 = t.nodes[joints]
    X0c, Xc = X0 - X0.mean(0), X - X0.mean(0)
    U, S, Vt = np.linalg.svd(X0c.T @ Xc)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, d]) @ U.T
    th = np.arctan2(R[1, 0], R[0, 0])
    t_tr = X.mean(0) - R @ X0.mean(0)
    p = t_tr if reference is None else t_tr + R @ np.asarray(reference, float)
    return float(p[0]), float(p[1]), float(np.degrees(th))


def plate_reference_points(g):
    """Reference point of each plate at configuration 1 (SI Eqs. 54-55)."""
    if "reference" in g:
        return g["reference"]
    return {k: None for k in g["plates"]}


def compatible_states(t: PinTruss, g, n_grid=14, seed=0):
    """All poses of the moving plate where every elastic bar is at rest.

    Only meaningful for the 2P4B (one moving plate, three pose unknowns,
    four bar constraints). Returns poses (x, y, theta in degrees) whose pose
    energy (sum of the bar energies) is zero to the design's precision.
    Multistart minimization of the pose energy over a pose grid.
    """
    mv, gr = g["plates"]["moving"], g["plates"]["ground"]
    m0 = t.nodes[mv]                       # moving joints in the plate frame
    gnodes = t.nodes[gr]
    l0 = np.array([b["l0"] for b in g["bars"]])

    def elong(p):
        x, y, th = p
        R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        m = np.array([x, y]) + m0 @ R.T
        return np.linalg.norm(m - gnodes, axis=1) - l0

    def pose_energy(p):
        e = elong(p)
        return float(np.sum(t.k[:len(l0)] * e * e) / 2.0)

    from scipy.optimize import minimize as _min

    starts = []
    for x in np.linspace(-1, 5, 12):
        for y in np.linspace(-1, 4, 12):
            for th in np.radians(np.linspace(-180, 180, 25)[:-1]):
                starts.append([x, y, th])
    found = []
    for s in starts:
        r = _min(pose_energy, s, method="Nelder-Mead",
                 options=dict(xatol=1e-10, fatol=1e-14, maxiter=4000))
        if r.fun < 1e-6:                     # compatible to the design's precision
            p = r.x
            p[2] = np.degrees((p[2] + np.pi) % (2 * np.pi) - np.pi)
            if not any(np.linalg.norm(np.array(q) - p) < 5e-2 for q in found):
                found.append(list(p))
    return sorted(found, key=lambda p: (round(p[0], 3), round(p[1], 3)))


def dedupe(states, tol=0.05):
    """Keep one representative per cluster of coordinate vectors."""
    out = []
    for s in np.asarray(states):
        if not any(np.linalg.norm(s - o) < tol for o in out):
            out.append(s)
    return out
