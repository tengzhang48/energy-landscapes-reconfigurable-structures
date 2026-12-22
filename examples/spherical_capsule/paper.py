"""The paper's curves (paper_readings.toml) beside ours: distances measured on the page, in points (1/72 inch).

A curve of ours is mapped into the page coordinates of a panel; each of its points inside the panel frame is given
its distance to the nearest of the paper's curves of the same colour (the paper's polylines resampled every 0.02 pt,
nearest neighbour by a k-d tree). A distance on the page is converted to the units of either axis by the panel's
scale. The reading itself is checked on branch 1, whose closed form is known (Eqs. 31 to 34).
"""
from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
NU = 0.5
KIND = {"fig4": "FV", "fig5": "pV", "fig6": "Gp", "fig7": "FV", "fig8": "pV", "fig9": "Gp"}


@lru_cache(maxsize=1)
def readings():
    return tomllib.loads((HERE / "paper_readings.toml").read_text())


def panel(key):
    return readings()["panels"][key]


def to_pt(pan, X, Y):
    cx, cy = pan["calib_x"], pan["calib_y"]
    px = cx[0] + (np.asarray(X) - cx[1]) * (cx[2] - cx[0]) / (cx[3] - cx[1])
    py = cy[0] + (np.asarray(Y) - cy[1]) * (cy[2] - cy[0]) / (cy[3] - cy[1])
    return np.column_stack([px, py])


def _resample(P, step=0.02):
    out = [P[:1]]
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        t = np.linspace(0, 1, n + 1)[1:, None]
        out.append(a + t * (b - a))
    return np.vstack(out)


def family_tree(key, family, dashed=None):
    pan = panel(key)
    pts = []
    for c in pan.get("curves", []):
        if c["family"] != family or (dashed is not None and c["dashed"] != dashed):
            continue
        pts.append(_resample(to_pt(pan, c["x"], c["y"])))
    return cKDTree(np.vstack(pts)) if pts else None


def inside(pan, P, margin=0.0):
    x0, y0, x1, y1 = pan["frame_pt"]
    return (P[:, 0] >= x0 + margin) & (P[:, 0] <= x1 - margin) & (P[:, 1] >= y0 + margin) & (P[:, 1] <= y1 - margin)


def solid_spans(key, family):
    """x-intervals covered by the paper's points of the solid curves of one colour (a stretch between a point inside
    the panel and one far outside it is a straight chord, not data, and is not compared)."""
    return [(min(c["x"]), max(c["x"])) for c in panel(key).get("curves", [])
            if c["family"] == family and not c["dashed"]]


def compare_curve(key, family, X, Y, margin=1.0):
    """Distances (pt) of our curve (X, Y) from the paper's solid curves of one colour in one panel, for our points
    inside the frame and within the x-range of the paper's points (dashed lines are curves the authors did not
    compute, Figs. 7, 8 captions, or self-intersecting shapes, Fig. 4 caption, and are not compared)."""
    pan = panel(key)
    P = to_pt(pan, X, Y)
    X = np.asarray(X)
    spans = solid_spans(key, family)
    within = np.zeros(len(X), bool)
    for a, b in spans:
        within |= (X >= a) & (X <= b)
    m0 = inside(pan, P, margin)
    m = m0 & within
    pts, ends = [], []
    for c in pan.get("curves", []):
        if c["family"] != family or c["dashed"]:
            continue
        R = _resample(to_pt(pan, c["x"], c["y"]))
        e = np.zeros(len(R), bool)
        e[0] = e[-1] = True                      # where the paper's data in this panel start and stop
        pts.append(R)
        ends.append(e)
    if not pts or not np.any(m):
        return None
    R, ends = np.vstack(pts), np.concatenate(ends)
    tree = cKDTree(R)
    d, i = tree.query(P[m])
    beyond = ends[i] & (d > 0.3)                 # nearest to an end of the paper's data: beyond what it drew
    mm = np.nonzero(m)[0]
    m[mm[beyond]] = False
    d = d[~beyond]
    if len(d) == 0:
        return None
    j = int(np.argmax(d))
    Xm, Ym = np.asarray(X)[m], np.asarray(Y)[m]
    return dict(n=int(m.sum()), n_outside_paper=int((m0 & ~within).sum()) + int(beyond.sum()),
                x_ours=(float(X[m0].min()), float(X[m0].max())),
                x_paper=(min(a for a, _ in spans), max(b for _, b in spans)),
                max_pt=float(d[j]), mean_pt=float(d.mean()), at_x=float(Xm[j]), at_y=float(Ym[j]),
                max_in_y=float(d[j] / pan["pt_per_y"]), max_in_x=float(d[j] / pan["pt_per_x"]), d=d, X=Xm, Y=Ym)


def branch1_closed(kind, EB, lam=None):
    lam = np.linspace(0.5, 1.2, 200001) if lam is None else lam
    p = 2 * (lam - 1) / ((1 - NU) * lam ** 2)
    F = 4 * np.pi * (lam - 1) ** 2 / (1 - NU)
    V = 4 * np.pi / 3 * lam ** 3
    pcb = 4 * np.sqrt(EB)
    if kind == "FV":
        return lam ** 3, F
    if kind == "pV":
        return lam ** 3, p / pcb
    return p / pcb, F - p * V


def reading_check():
    """The paper's branch 1 (blue) in every panel against the closed form: largest distance of its points from the
    closed-form curve, in pt."""
    rows = []
    for key, pan in readings()["panels"].items():
        X, Y = branch1_closed(KIND[pan["figure"]], pan["EB"])
        C = to_pt(pan, X, Y)
        x0, y0, x1, y1 = pan["frame_pt"]
        C = C[(C[:, 0] > x0 - 10) & (C[:, 0] < x1 + 10) & (C[:, 1] > y0 - 10) & (C[:, 1] < y1 + 10)]
        if len(C) < 2:
            continue
        tree = cKDTree(_resample(C, 0.01))
        dmax, n = 0.0, 0
        for c in pan.get("curves", []):
            if c["family"] != "blue":
                continue
            P = to_pt(pan, c["x"], c["y"])
            P = P[inside(pan, P, 0.5)]
            if len(P) == 0:
                continue
            d, _ = tree.query(P)
            dmax, n = max(dmax, float(d.max())), n + len(P)
        if n:
            rows.append(dict(panel=key, points=n, max_pt=dmax, max_in_y=dmax / pan["pt_per_y"]))
    return rows


def marker(key):
    return readings()["markers"][key]["value"]


def compare_reverse(key, family, X, Y, cap=3.0, margin=1.0):
    """Distances (pt) from the paper's data points (solid curves of one colour, inside the frame and within the
    x-range of our curve) to our curve (X, Y), densified. Points farther than ``cap`` pt are counted separately:
    they belong to other branches of the same colour (2', 2c; 3', 3'', 3c) or to stretches we do not have."""
    pan = panel(key)
    X, Y = np.asarray(X), np.asarray(Y)
    C = _resample(to_pt(pan, X, Y), 0.02)
    tree = cKDTree(C)
    lo, hi = X.min(), X.max()
    pts, xs, ys = [], [], []
    for c in pan.get("curves", []):
        if c["family"] != family or c["dashed"]:
            continue
        P = to_pt(pan, c["x"], c["y"])
        m = inside(pan, P, margin) & (np.asarray(c["x"]) >= lo) & (np.asarray(c["x"]) <= hi)
        pts.append(P[m])
        xs.append(np.asarray(c["x"])[m])
        ys.append(np.asarray(c["y"])[m])
    if not pts:
        return None
    P, xs, ys = np.vstack(pts), np.concatenate(xs), np.concatenate(ys)
    if len(P) == 0:
        return None
    d, _ = tree.query(P)
    near = d <= cap
    if not np.any(near):
        return dict(n=0, n_far=int((~near).sum()))
    j = int(np.argmax(np.where(near, d, -1)))
    far_x = (float(xs[~near].min()), float(xs[~near].max())) if np.any(~near) else None
    return dict(n=int(near.sum()), n_far=int((~near).sum()), far_x=far_x, max_pt=float(d[j]),
                mean_pt=float(d[near].mean()), at_x=float(xs[j]), at_y=float(ys[j]),
                max_in_y=float(d[j] / pan["pt_per_y"]), max_in_x=float(d[j] / pan["pt_per_x"]))


def crossings_at(key, svg_path, x, family="red"):
    """y values where the paper's solid curve ``svg_path`` of a panel crosses the vertical line at x (all pieces)."""
    ys = []
    for c in panel(key).get("curves", []):
        if c["svg_path"] != svg_path or c["family"] != family:
            continue
        X, Y = np.asarray(c["x"]), np.asarray(c["y"])
        for i in range(len(X) - 1):
            if (X[i] - x) * (X[i + 1] - x) <= 0 and X[i] != X[i + 1]:
                t = (x - X[i]) / (X[i + 1] - X[i])
                ys.append(float(Y[i] + t * (Y[i + 1] - Y[i])))
    return ys


def centre_line(key, svg_path, x, near, window=0.05, family="red"):
    """Centre of the drawn line at x: the mean of the crossings of its outline within ``window`` of ``near``
    (the filled paths of the paper are outlines of the drawn line, two sides about 0.44 pt apart)."""
    ys = [y for y in crossings_at(key, svg_path, x, family) if abs(y - near) < window]
    return (float(np.mean(ys)), len(ys)) if ys else (None, 0)
