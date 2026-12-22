"""Single spherical caps of Gorissen et al. (2020) and their snap at constant volume.

Shared by run.py and the scripts in studies/. Units: R = 1 and mu = 1 (results in R, mu R^3, mu, R^3, as the paper
normalises them).
"""
from __future__ import annotations

import time

import numpy as np

from reconfig.models.axisym_solid import AxisymSolid, spherical_cap_mesh
from reconfig.volume_control import add_indices, pressure_volume_path, released_energy, snap_points

JM = 24.0                                      # Gent J_m of both rubbers (S4)
POLE_NODES = ("pole_outer", "pole_mid", "pole_inner")

# printed single-cap values, p. 1-2: (Delta E / (mu R^3), Delta y_pole / R)
PAPER_CAPS = {"thin_clamped": (1.50e-5, 1.31e-1), "thick_clamped": (4.78e-6, 6.30e-2),
              "thick_roller": (8.00e-4, 2.67e-1)}
CAPS = {"thin_clamped": (30.0, 60.0, "clamped"), "thick_clamped": (8.5, 60.0, "clamped"),
        "thick_roller": (8.5, 60.0, "roller")}


def build_cap(eta, theta, base, *, ring=True, nt=4, kappa=1e4, Jm=JM, aspect=1.0):
    mesh = spherical_cap_mesh(eta, theta, nt=nt, base=base, ring=ring, aspect=aspect)
    return mesh, AxisymSolid(mesh, [(1.0, Jm)], kappa, cavity=[("outer", -1.0)])


def cap_path(solid, eta, *, v_stop, max_steps=4000, ds=0.005, ds_max=0.03, indices=False):
    """Pressure-volume path from rest to volume ``v_stop``."""
    path = pressure_volume_path(solid, p_ref=4.0 / eta ** 2, v_ref=1.0, ds=ds, ds_max=ds_max, max_steps=max_steps,
                                stop=lambda q, p, V, dV: V > v_stop)
    if indices:
        add_indices(solid, path)
    return path


def snap_summary(solid, mesh, path, pole_names=POLE_NODES):
    """Limit point L, volume minimum M, isochoric point I, Delta E two ways, Delta y of each pole node."""
    ev = snap_points(solid, path)
    area, drop = released_energy(path, ev)
    L, I = ev["L"], ev["I"]
    dy = {nm: float(solid.node_disp(L["q"], mesh.nodes[nm])[1] - solid.node_disp(I["q"], mesh.nodes[nm])[1])
          for nm in pole_names}
    k = int(np.argmax(path.p[: ev["kL"] + 2]))
    out = dict(dE_area=area, dE_drop=drop, dy=dy,
               L=dict(V=L["V"], p=L["p"], E=L["E"]), M=dict(V=ev["M"]["V"], p=ev["M"]["p"], E=ev["M"]["E"]),
               I=dict(V=I["V"], p=I["p"], E=I["E"]), p_max=float(path.p[k]), V_at_p_max=float(path.V[k]),
               points=len(path.p), points_in_loop=int(ev["kI"] - ev["kL"]))
    if ev["Pmax"] is not None:
        out["p_max"], out["V_at_p_max"] = ev["Pmax"]["p"], ev["Pmax"]["V"]
    return out, ev


def initial_stiffness(solid):
    """dp/dV of the rest state, 1 / (b . H^-1 b)."""
    from scipy.sparse.linalg import splu
    q0 = np.zeros(solid.n_free)
    b = np.asarray(solid.grad_volume(q0))
    return float(1.0 / (b @ splu(solid.hessian(q0, 0.0).tocsc()).solve(b)))


def single_cap(name, *, ring=True, nt=4, kappa=1e4, base=None, indices=False, aspect=1.0, eta=None):
    eta0, theta, base0 = CAPS[name]
    eta = eta0 if eta is None else eta
    base = base0 if base is None else base
    t0 = time.time()
    mesh, s = build_cap(eta, theta, base, ring=ring, nt=nt, kappa=kappa, aspect=aspect)
    v_stop = 1.0 if base.startswith("roller") else (0.2 if eta < 20 else 0.08)
    path = cap_path(s, eta, v_stop=v_stop, indices=indices)
    out = dict(name=name, eta=eta, theta=theta, base=base, ring=ring, nt=nt, aspect=aspect, ns=mesh.info["ns"],
               kappa=kappa, n_free=s.n_free, n_grad=path.n_grad, n_hess=path.n_hess, dpdV0=initial_stiffness(s))
    out["path_message"] = path.curve.message
    try:
        summ, ev = snap_summary(s, mesh, path)
        out.update(summ)
        out["snaps"] = True
    except ValueError as e:
        # "no limit point in volume" on a path that reached its end means no snap; a path that stopped before
        # the volume minimum or the isochoric point leaves the question open
        out["snaps"] = False if "no limit point" in str(e) and path.curve.converged else None
        out["message"] = f"{e} (continuation: {path.curve.message})"
        k = int(np.argmax(path.p))
        out["p_max"], out["V_at_p_max"] = float(path.p[k]), float(path.V[k])
        ev = None
    out["seconds"] = time.time() - t0
    return out, dict(mesh=mesh, solid=s, path=path, events=ev)
