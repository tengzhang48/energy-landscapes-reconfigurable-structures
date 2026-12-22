"""Part 1: the published geometry (closed form) and the measured pressure-volume curves read from the figures.

Everything here is a closed-form computation from SI section 1 (geometry.py)
or a number read from a figure (expected.toml says which and how).
"""
from __future__ import annotations

from itertools import product

import numpy as np

import geometry as G

DEG = G.DEG


def triangles():
    """Fig. 1d,e: the triangles (30 deg, 50 deg) and (30 deg, 33 deg)."""
    out = {}
    for key, (a, b) in {"tri1": (30.0, 50.0), "tri2": (30.0, 33.0)}.items():
        f = G.triangle_features(a * DEG, b * DEG)
        w = np.linspace(0.0, np.sin(b * DEG) * (1 - 1e-12), 400001)
        V = G.volume(a * DEG, b * DEG, w)
        D = G.incompatibility(a * DEG, b * DEG, w)
        hmin, hmax = G.h_range_over_axis_ratio(w, V, D, f["w_c"])
        f.update(V_max_eq14=float(G.v_max(a * DEG, b * DEG)), V_c_eq5=float(G.v_compatible(a * DEG, b * DEG)),
                 h_min_any_metric=hmin, h_max_any_metric=hmax, alpha=a, beta=b)
        out[key] = f
    return out


def rounding_box(kind, a1, b1, da, db):
    """Range of (beta2, Delta_max, h, V_c) when the printed angles move by their rounding.

    alpha(2) follows alpha(1) as the design rules require: alpha(2) = alpha(1) for Designs III,
    alpha(2) = 90 deg - alpha(1) for the two-sector Designs I and II. h is given for the Euclidean arc length
    ("h") and over every scaling of the Delta axis against the V axis ("h_any_scaling").
    """
    vals = []
    for ea, eb in product([-da, 0.0, da], [-db, 0.0, db]):
        aa, bb = a1 + ea, b1 + eb
        d = G.make_design(kind, aa, bb, aa if kind == "III" else 90.0 - aa)
        w, V, D = G.design_curve(d, 100001)
        f = G.features(w, V, D, d.w_c)
        hmin, hmax = G.h_range_over_axis_ratio(w, V, D, d.w_c, ratios=np.logspace(-4, 4, 161))
        vals.append((d.b2 / DEG, f["D_max"], f["h"], f["V_c"], hmin, hmax))
    v = np.array(vals)
    out = dict(zip(["beta2", "D_max", "h", "V_c"], zip(v[:, :4].min(axis=0), v[:, :4].max(axis=0))))
    out["h_any_scaling"] = (float(v[:, 4].min()), float(v[:, 5].max()))
    return out


def boundary_range_I(a_lo=21.5, a_hi=22.5):
    """Delta_max of Designs I on the boundary log h = 0 for alpha(1) within the rounding of 22 deg."""
    vals = [G.design_features(G.on_inflation_boundary("I", a), 100001)["D_max"] for a in (a_lo, 22.0, a_hi)]
    return min(vals), max(vals)


def designs():
    out = {}
    designs = {**G.paper_designs(), **G.boundary_designs(),
               "II-B43.6": G.on_inflation_boundary("II", 43.6)}       # beside II-B*, at the printed alpha(1)
    for name, d in designs.items():
        f = G.design_features(d)
        w, V, D = G.design_curve(d)
        hmin, hmax = G.h_range_over_axis_ratio(w, V, D, d.w_c)
        f.update(angles=d.degrees(), w_c2=d.w_c2, dVdw_at_wc=G.dV_dw_at_wc(d), h_min_any_metric=hmin,
                 h_max_any_metric=hmax)
        out[name] = f
    out["boxes"] = {"III-C": rounding_box("III", 37.1, 30.0, 0.05, 0.05),
                    "II-B": rounding_box("II", 43.6, 25.2, 0.05, 0.05),
                    "I-A": rounding_box("I", 22.0, 35.0, 0.5, 0.5)}
    out["I_boundary_Dmax_range"] = boundary_range_I()
    return out


def boundary_maxima(kinds=("I", "II"), step=0.5):
    """Largest Delta_max on the boundary log h = 0 (n = 2), scanned in alpha(1)."""
    out = {}
    for kind in kinds:
        best = (0.0, None)
        for a1 in np.arange(5.0, 85.0 + 1e-9, step):
            d = G.on_inflation_boundary(kind, float(a1), num=300)
            if d is None:
                continue
            Dm = G.design_features(d, 40001)["D_max"]
            if Dm > best[0]:
                best = (Dm, d.degrees())
        out[kind] = dict(D_max=best[0], angles=best[1])
    return out


def sample_fig2i(count=2000, seed=0):
    """A smaller random sample than the paper's 500,000 for Fig. 2i: Delta_max and log10 h per design family."""
    out = {}
    for kind in ("I", "II", "III"):
        rows = []
        for d in G.random_designs(kind, count, seed=seed):
            f = G.design_features(d, 4001)
            rows.append((f["D_max"], f["log10_h"], d.n))
        out[kind] = np.array(rows)
    return out


# --- the measured curves, read from Fig. 2j (pixel positions at 300 dpi; see expected.toml) ---------------
# Curves in Fig. 2j are shifted along V; volumes here are measured from each curve's start (open circle).
MEASURED_FIG2J = {
    "I-A": dict(start=5.2, monotonic=True, p_at_end=3.97, V_end=14.5 - 5.2),
    "II-B": dict(start=20.3, V_zero_down=45.28 - 20.3, V_min=54.35 - 20.3, p_min=-0.495, V_zero_up=60.28 - 20.3),
    "III-C": dict(start=13.0, V_pmax=16.55 - 13.0, p_max=0.959, V_zero_down=19.42 - 13.0, V_min=21.45 - 13.0,
                  p_min=-2.852, V_zero_up=23.38 - 13.0),
}
