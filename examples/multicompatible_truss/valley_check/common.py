"""Shared loading for the valley-frame checks. Paths are relative to this file; the scripts read and write results/.

The joint coordinates of the paper's two three-plate paths come from the source data of L. Ai, S. Yin, W. He,
P. Zhang and Y. Li, Nat. Commun. 15, 4886 (2024), doi:10.1038/s41467-024-49210-3, licensed CC BY 4.0: the MATLAB
figure files "Supplementary Figure 11a.fig" and "Supplementary Figure 12a.fig", which are not copied here.
results/authors_frames_global.npz holds the coordinates read from them, moved into the model's frame. To read the
figure files again, put them in source_data/ and run step0.py."""
import csv
import sys
from pathlib import Path

import numpy as np
import scipy.io
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
EX = HERE.parent                                # examples/multicompatible_truss
SOURCE = HERE / "source_data"                   # the two figure files, if downloaded
OUT = HERE / "results"
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE.parents[2] / "src"))
sys.path.insert(0, str(EX))

from model import build, pose  # noqa: E402

PLATES = {"A": [0, 1, 2, 3], "B": [4, 5, 6, 7], "C": [8, 9, 10, 11]}


def authors_frames(name):
    """(n_frames, 12, 2) joint coordinates from the plate-A frame of SI Fig. 11a / 12a.

    Axes 0 of the figure is drawn in the ground-plate frame: each frame is the
    ground polyline (joints 0-3) followed by plates B and C as three coloured
    segments each through their joints 4-7 and 8-11.
    """
    fig = {"1-2": "Supplementary Figure 11a.fig", "2-3": "Supplementary Figure 12a.fig"}[name]
    m = scipy.io.loadmat(SOURCE / fig, squeeze_me=True, struct_as_record=False)
    ax = [c for c in np.atleast_1d(m["hgS_070000"].children) if c.type == "axes"][0]
    lines = [c.properties for c in np.atleast_1d(ax.children) if c.type == "graph2d.lineseries"]
    xy = [np.c_[np.atleast_1d(l.XData), np.atleast_1d(l.YData)].astype(float) for l in lines]
    starts = [i for i, p in enumerate(xy) if len(p) == 4]
    frames = []
    for s in starts:
        seg = [xy[s + 3], xy[s + 6], xy[s + 9], xy[s + 12], xy[s + 15], xy[s + 18]]
        for a, b in [(0, 1), (1, 2), (3, 4), (4, 5)]:
            assert np.allclose(seg[a][1], seg[b][0]), "polyline is not continuous"
        B = np.vstack([seg[0][0], seg[1][0], seg[2][0], seg[2][1]])
        C = np.vstack([seg[3][0], seg[4][0], seg[5][0], seg[5][1]])
        frames.append(np.vstack([xy[s], B, C]))
    return np.array(frames)


def to_global(frames, t):
    """Map ground-plate-frame coordinates to the model's global frame (rigid fit on joints 0-3)."""
    P, Q = frames[0, :4], t.nodes[:4]
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    U, _, Vt = np.linalg.svd(Pc.T @ Qc)
    R = Vt.T @ np.diag([1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    d = Q.mean(0) - R @ P.mean(0)
    return frames @ R.T + d, float(np.abs(P @ R.T + d - Q).max())


def published(name):
    """Energies of the published 3P6B path (Fig. 4c worksheet)."""
    with open(EX / "data/paper_fig4_paths.csv") as f:
        return np.array([float(r["Ee_J"]) for r in csv.DictReader(f)
                         if r["structure"] == "3P6B" and r["path"] == name])


def relax(E, grad, x0, gtol=1e-10, restarts=6, maxiter=20000):
    """L-BFGS relaxation repeated until the gradient stops improving."""
    x = np.asarray(x0, float)
    for _ in range(restarts):
        res = minimize(E, x, jac=grad, method="L-BFGS-B",
                       options={"gtol": gtol, "ftol": 0.0, "maxiter": maxiter, "maxcor": 60})
        x = res.x
        if np.linalg.norm(grad(x)) <= 3 * gtol:
            break
    return x
