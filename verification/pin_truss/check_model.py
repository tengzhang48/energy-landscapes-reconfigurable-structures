"""Verification of the pin-jointed truss model against finite differences and closed forms.

Run from the repository root:

    PYTHONPATH=src python verification/pin_truss/check_model.py

Writes the numbers below to stdout; the summary is copied into REPORT.md.
"""
import json
from pathlib import Path

import numpy as np

from reconfig.landscape import fd_gradient
from reconfig.models.pin_truss import PinTruss, from_geometry

DATA = Path(__file__).resolve().parents[2] / "examples" / "multicompatible_truss" / "data"


def build(name, k_bar, k_plate):
    g = json.loads((DATA / f"{name}_geometry.json").read_text())
    plates = {k: v for k, v in g["plates"].items() if k not in ("ground", "A")}
    t = from_geometry(g["nodes_cfg1"], [(*b["nodes"], b["l0"]) for b in g["bars"]],
                      plates, tuple(g["fixed"]), k_bar, k_plate)
    return t, g


def check(name, k_bar, k_plate):
    print(f"===== {name} (bar k = {k_bar}, plate k = {k_plate} N/m)")
    t, g = build(name, k_bar, k_plate)
    L = t.landscape()
    rng = np.random.default_rng(1)
    print(f"nodes {len(t.nodes)}, free DOF {t.n_free}, bars {len(t.bars)} "
          f"({len(g['bars'])} elastic, {len(t.bars) - len(g['bars'])} plate)")
    grad_err = hes_err = 0.0
    for spread in (0.0, 0.05, 0.4):
        for _ in range(3):
            u = t.pack(np.asarray(g["nodes_cfg1"]) + spread * (rng.random((len(t.nodes), 2)) - 0.5))
            grad_err = max(grad_err, float(np.max(np.abs(L.grad(u) - fd_gradient(L.energy, u)))))
            Hfd = np.empty((u.size, u.size))
            for i in range(u.size):
                e = np.zeros(u.size)
                e[i] = 1e-6
                Hfd[:, i] = (L.grad(u + e) - L.grad(u - e)) / 2e-6
            hes_err = max(hes_err, float(np.max(np.abs(L.hess(u) - Hfd))))
    print(f"max |grad - fd grad|  over 9 states: {grad_err:.2e}")
    print(f"max |hess - fd hess| over 9 states: {hes_err:.2e}")
    for cfg in ["nodes_cfg1", "nodes_cfg2", "nodes_cfg3"]:
        u = t.pack(g[cfg])
        w = np.linalg.eigvalsh(L.hess(u))
        print(f"{cfg}: E = {L.E(u):.3e} J, |grad| = {np.linalg.norm(L.grad(u)):.3e} N, "
              f"min Hessian eigenvalue = {w[0]:.4f} N/m (all > 0: {bool(w[0] > 0)})")


def single_bar():
    print("===== hand case: one bar, k = 2, l0 = 5, stretched to l = 6")
    t = PinTruss(nodes=[(0.0, 0.0), (3.0, 4.0)], bars=[(0, 1)], k=[2.0], l0=[5.0], fixed=(0,))
    L = t.landscape()
    u = np.array([3.6, 4.8])
    print(f"E = {L.E(u):.6f} (closed form 1.0)")
    print(f"grad = {np.round(L.grad(u), 8)} (closed form [1.2, 1.6])")
    ev = sorted(np.linalg.eigvalsh(L.hess(u)))
    print(f"Hessian eigenvalues = {np.round(ev, 6)} (closed form [1/3, 2]: radial k, "
          f"transverse k (l - l0)/l)")


if __name__ == "__main__":
    single_bar()
    check("p2p4b", 1.0, 10.0)
    check("p3p6b", 0.1, 40.0)
