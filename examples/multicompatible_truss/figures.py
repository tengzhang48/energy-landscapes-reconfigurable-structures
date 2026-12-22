"""Figures of the example: setup, snapshots, paths, cable forces, disconnectivity.

Made by ``python run.py --plot`` from the results of the same run; the setup
and snapshot figures are drawn from the model geometry at true scale.
"""
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from model import moving_plates, plate_reference_points, pose

import run as R

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
OUTPUT = HERE

PLATE_FACE = {"ground": "#d9d9d9", "moving": "#9ecae1", "B": "#9ecae1", "C": "#c7e9c0"}
DESIGNED_COLOR = "#2171b5"
EXTRA_COLOR = "#f28e2b"


def draw_truss(ax, t, u, g, ghost=None, cable=None, lw_bar=3.0, label=False):
    """Draw a configuration: plates filled, elastic bars thick, plate bars thin."""
    coords = t.unpack(u)
    n_elastic = len(g["bars"])
    for bi, (i, j) in enumerate(t.bars):
        elastic = bi < n_elastic
        ax.plot(*coords[[i, j]].T, color="#444444" if elastic else "#b0b0b0",
                lw=lw_bar if elastic else 1.0, zorder=3 if elastic else 2,
                solid_capstyle="round")
    for name, joints in g["plates"].items():
        ground = name in ("ground", "A")
        poly = np.vstack([coords[joints], coords[joints][0]])
        ax.fill(*poly.T, facecolor="#c8c8c8" if ground else "#aec7e840",
                edgecolor="#555555", lw=1.4, zorder=4)
        if ground:
            xs, ys = poly[:, 0], poly[:, 1]
            for k in range(len(xs) - 1):
                n = max(2, int(np.hypot(xs[k + 1] - xs[k], ys[k + 1] - ys[k]) / 0.12))
                for q in np.linspace(0, 1, n)[1:-1]:
                    x0, y0 = xs[k] + q * (xs[k + 1] - xs[k]), ys[k] + q * (ys[k + 1] - ys[k])
                    ax.plot([x0, x0 - 0.08], [y0, y0 - 0.14], color="#888888", lw=0.7, zorder=4)
    if ghost:
        for u_g, color in ghost:
            cg = t.unpack(u_g)
            for name, joints in g["plates"].items():
                if name in ("ground", "A"):
                    continue
                poly = np.vstack([cg[joints], cg[joints][0]])
                ax.plot(*poly.T, color=color, lw=1.0, ls=(0, (3, 2)), zorder=1)
    if cable is not None:
        R0, S = cable
        ax.plot([R0[0], S[0]], [R0[1], S[1]], color="#d95f02", lw=1.6, ls=(0, (2, 2)), zorder=5)
        ax.plot(*R0, "s", color="#d95f02", ms=5, zorder=6)
        ax.plot(*S, "o", color="#d95f02", ms=5, zorder=6)
    if label:
        ax.set_aspect("equal")


def fig_setup(r, t2, g2, t3, g3):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    for ax, name, t, g in [(axes[0], "2P4B", t2, g2), (axes[1], "3P6B", t3, g3)]:
        u1, u2, u3 = (t.pack(g[c]) for c in ["nodes_cfg1", "nodes_cfg2", "nodes_cfg3"])
        best = r["cables"][f"{name} 1-2"]
        joints = moving_plates(g)[0][1]
        w = R.cable_weights(t, joints, best["v"][2:])
        S = R.plate_point(t, u1, joints, w)
        draw_truss(ax, t, u1, g, ghost=[(u2, "#1b6ca8"), (u3, "#238b45")],
                   cable=(best["v"][:2], S), label=True)
        ax.set_title(f"{name}: two plates + bars" if name == "2P4B"
                     else f"{name}: three plates + bars")
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (m)")
    axes[0].text(0.02, 0.02,
                 "bars k = 1 N/m, plate bars k = 10 N/m\nprescribed poses dashed; cable R-S for pull 1-2",
                 transform=axes[0].transAxes, fontsize=8, va="bottom")
    axes[1].text(0.02, 0.02,
                 "bars k = 0.1 N/m, plate bars k = 40 N/m\nground plate hatched and fixed",
                 transform=axes[1].transAxes, fontsize=8, va="bottom")
    fig.tight_layout()
    fig.savefig(OUTPUT / "setup.png", dpi=150)
    plt.close(fig)


def frame_shape(ax, truss, states):
    points = np.vstack([truss.unpack(u) for _, u in states])
    low = points.min(axis=0) - 0.2
    high = points.max(axis=0) + 0.2
    ax.set(xlim=(low[0], high[0]), ylim=(low[1], high[1]), aspect="equal")


def fig_snapshots(r, t2, g2, t3, g3):
    fig = plt.figure(figsize=(12, 6.6))
    gs = fig.add_gridspec(2, 5, height_ratios=[1, 1])
    # row 1: 2P4B path 1-2
    path = r["paths"][("2P4B", "1-2")]
    L2 = t2.landscape()
    saddle = r["saddles"]["2P4B C1-C2"]["x"]
    picks = [("Config. 1", r["states_2P4B"][0]["x"]), ("mid-band image", path.images[len(path.images) // 2]),
             ("saddle", saddle), ("Config. 2", r["states_2P4B"][1]["x"])]
    axes = [fig.add_subplot(gs[0, k]) for k in range(4)]
    for ax, (lab, u) in zip(axes, picks):
        draw_truss(ax, t2, u, g2)
        frame_shape(ax, t2, picks)
        ax.set_title(f"{lab}\nE = {L2.E(u):.4f} J", fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
    axE = fig.add_subplot(gs[0, 4])
    s = arc_length(path.images)
    axE.plot(s, path.energies, color=DESIGNED_COLOR)
    for k, (lab, u) in enumerate(picks):
        i = int(np.argmin([np.linalg.norm(p - u) for p in path.images]))
        axE.plot(s[i], path.energies[i], "ko", ms=5)
        axE.annotate(str(k + 1), (s[i], path.energies[i]), xytext=(4, 4 if k != 2 else -11),
                     textcoords="offset points", fontsize=9)
    axE.set_xlabel("path length (m)"), axE.set_ylabel("energy (J)")
    axE.set_title("2P4B path 1-2", fontsize=9)
    # row 2: 3P6B path 1-2 with the additional state
    path3 = r["paths"][("3P6B", "1-2")]
    L3 = t3.landscape()
    a1 = r["path_minima_3P6B"]["1-2"][0]["x"] if r["path_minima_3P6B"]["1-2"] else \
        r["states_3P6B"][1]["x"]
    saddle3 = r["saddles"]["3P6B C1-C2"]["x"]
    picks3 = [("Config. 1", r["states_3P6B"][0]["x"]), ("saddle", saddle3),
              ("additional state", a1), ("Config. 2", r["states_3P6B"][1]["x"])]
    axes = [fig.add_subplot(gs[1, k]) for k in range(4)]
    for ax, (lab, u) in zip(axes, picks3):
        draw_truss(ax, t3, u, g3)
        frame_shape(ax, t3, picks3)
        ax.set_title(f"{lab}\nE = {L3.E(u):.4f} J", fontsize=9)
        ax.set_xticks([]), ax.set_yticks([])
    axE = fig.add_subplot(gs[1, 4])
    s3 = arc_length(path3.images)
    axE.plot(s3, path3.energies, color=DESIGNED_COLOR)
    for k, (lab, u) in enumerate(picks3):
        i = int(np.argmin([np.linalg.norm(p - u) for p in path3.images]))
        value = path3.energies[i]
        if lab == "additional state":
            i = r["path_minima_3P6B"]["1-2"][0]["image"]
            value = L3.E(u)
            axE.plot([s3[i], s3[i]], [path3.energies[i], value], ":", color=EXTRA_COLOR)
        axE.plot(s3[i], value, "ko", ms=5)
        axE.annotate(str(k + 1), (s3[i], value), xytext=(4, 4),
                     textcoords="offset points", fontsize=9)
    axE.set_xlabel("path length (m)"), axE.set_ylabel("energy (J)")
    axE.set_title("3P6B path 1-2", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUTPUT / "snapshots.png", dpi=150)
    plt.close(fig)
    return picks, picks3


def arc_length(images):
    seg = np.linalg.norm(np.diff(images, axis=0), axis=1)
    return np.concatenate([[0.0], np.cumsum(seg)])


def selftest_snapshots(r, t2, g2, t3, g3, picks, picks3):
    """Each panel's state has the energy printed in its title and the right index."""
    from reconfig import classify
    checks = []
    for t, picks_i in [(t2, picks),
                       (t3, picks3)]:
        L = t.landscape()
        for k, (lab, u) in enumerate(picks_i):
            c = classify(L, u, tol=1e-6)
            if lab.startswith("Config"):
                ok = c.kind == "minimum"
            elif lab == "saddle":
                ok = c.kind == "index-1 saddle"
            else:
                ok = c.kind in ("minimum", "index-1 saddle", "undetermined")
            checks.append((f"panel {lab}: {c.kind}, E = {L.E(u):.4f} J", ok))
    bad = [c for c in checks if not c[1]]
    return checks, bad


def fig_paths(r, t2, g2, t3, g3):
    paper = {}
    with open(DATA / "paper_fig4_paths.csv") as f:
        for row in csv.DictReader(f):
            paper.setdefault((row["structure"], row["path"]), [[], []])
            paper[(row["structure"], row["path"])][0].append(float(row["Ee_J"]))
    with open(DATA / "paper_si_fig6_1111.csv") as f:
        for tr in ("1-2", "2-3"):
            paper[("2P4B", tr)] = [[], []]
        for record in csv.DictReader(f):
            paper[("2P4B", record["path"])][0].append(float(record["Ee_J"]))
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), layout="constrained")
    for row, (name, t, g) in enumerate([("2P4B", t2, g2), ("3P6B", t3, g3)]):
        for col, tr in enumerate(("1-2", "2-3")):
            ax = axes[row, col]
            path = r["paths"][(name, tr)]
            arc = arc_length(path.images)
            progress = arc / arc[-1]
            energy = path.energies - path.energies[0]
            ref = "SI Fig. 6 (1111)" if name == "2P4B" else "Fig. 4 source"
            pe = np.asarray(paper[(name, tr)][0])
            ax.plot(progress, energy, color=DESIGNED_COLOR, lw=1.7,
                    label="Model" + ("" if path.converged else " (iteration limit)"))
            ax.plot(np.linspace(0, 1, len(pe)), pe - pe[0], "--", color="#a23e27", label=ref)
            if name == "3P6B":
                for dip in r["path_minima_3P6B"][tr]:
                    image = dip["image"]
                    low = dip["E"] - path.energies[0]
                    ax.plot([progress[image]]*2, [energy[image], low], ":", color="0.4")
                    ax.scatter(progress[image], low, facecolor="white", edgecolor="0.2",
                               s=30, zorder=4, label="After free relaxation")
            ax.set(xlabel="Normalized path progress", ylabel="Energy above start (J)",
                   title=f"{name} · path {tr}")
            ax.legend(fontsize=8)
        ax = axes[row, 2]
        plates = moving_plates(g)
        refs = plate_reference_points(g)
        for tr, color in [("1-2", DESIGNED_COLOR), ("2-3", "#cb181d")]:
            path = r["paths"][(name, tr)]
            P = np.array([pose(t, u, plates[0][1], refs[plates[0][0]]) for u in path.images])
            ax.plot(P[:, 0], P[:, 1], "-o", color=color, ms=2, label=f"path {tr}")
        for st, marker in [("C1", "o"), ("C2", "s"), ("C3", "^")]:
            i = {"C1": 0, "C2": 1, "C3": 2}[st]
            P = pose(t, r[f"states_{name}"][i]["x"], plates[0][1], refs[plates[0][0]])
            ax.plot(P[0], P[1], marker, color="k", ms=7)
            ax.annotate(st, (P[0], P[1]), xytext=(-12, 5), textcoords="offset points", fontsize=9)
        if name == "3P6B":
            for tr in ["1-2", "2-3"]:
                for m in r["path_minima_3P6B"][tr]:
                    P = pose(t, m["x"], plates[0][1], refs[plates[0][0]])
                    ax.plot(P[0], P[1], "*", color=EXTRA_COLOR, ms=12)
                    ax.annotate("A1" if tr == "1-2" else "A2", (P[0], P[1]), xytext=(5, -10),
                                textcoords="offset points", fontsize=8, color=EXTRA_COLOR)
        ax.margins(x=0.12, y=0.15)
        ax.set_xlabel("Moving plate reference point x (m)")
        ax.set_ylabel("y (m)")
        ax.legend(fontsize=8)
        ax.set_title(f"{name} · moving plate trajectory")
    fig.savefig(OUTPUT / "paths.png", dpi=150)
    plt.close(fig)


def fig_cable(r, t2, g2, t3, g3):
    fig, axes = plt.subplots(2, 4, figsize=(13, 5.8), layout="constrained")
    work_rows = []
    for col, (name, num) in enumerate([("2P4B", 5), ("3P6B", 6)]):
        with open(DATA / f"paper_fig{num}_{name.lower()}_force.csv") as f:
            records = list(csv.DictReader(f))
        for k, tr in enumerate(["1-2", "2-3"]):
            sweep = r["sweeps"][f"{name} {tr}"]
            length, force = np.asarray(sweep["sweep"]).T
            ax = axes[k, 2 * col]
            ax.plot(length[0] - length, force, color=DESIGNED_COLOR)
            ax.set(xlabel="Cable contraction (m)", ylabel="Predicted force (N)",
                   title=f"{name} pull {tr} · ideal model")
            key = "force_" + tr.replace("-", "_") + "_N"
            x, y = zip(*[(float(row["displacement_mm"]), float(row[key]))
                         for row in records if row[key]])
            assert len(y) == {"2P4B": (22, 16), "3P6B": (41, 42)}[name][k]
            work_rows.append([name, tr, len(x), x[-1], float(np.trapezoid(y, np.array(x)/1000))])
            ax = axes[k, 2 * col + 1]
            ax.plot(x, y, ".-", color="#4e545a")
            ax.set(xlabel="Displacement (mm)", ylabel="Measured force (N)",
                   title=f"Fig. {num}{'ab'[k]} · prototype {tr}")
    result_dir = OUTPUT / "results"
    result_dir.mkdir(exist_ok=True)
    with (result_dir / "experimental_work.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["design", "pull", "samples", "travel_mm", "measured_work_J"])
        writer.writerows(work_rows)
    fig.savefig(OUTPUT / "cable.png", dpi=150)
    plt.close(fig)


def fig_stable_states(r, t2, g2, t3, g3):
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), layout="constrained")
    for col, name in enumerate(["2P4B", "3P6B"]):
        ax = axes[0, col]
        counts = r[f"zero_states_{name}"]["orientation"]
        ax.bar(["Preserved", "Diagonal fold", "Reflected"], list(counts[k] for k in
               ("preserved", "diagonal_fold", "reflected")), color=["#2171b5", "#f2a144", "#929598"])
        ax.bar_label(ax.containers[0], padding=2)
        ax.margins(y=0.18)
        ax.set(ylabel="Sample count", title=f"{name} · sampled zero-energy configurations")
        ax = axes[1, col]
        nodes = ["C1", "C2", "C3"] if col == 0 else ["C1", "A1", "C2", "A2", "C3"]
        seen = set()
        for key, sd in r["saddles"].items():
            if not key.startswith(name) or not sd["verified"]:
                continue
            edge = tuple(sorted(sd["destinations"]))
            if edge in seen:
                continue
            seen.add(edge)
            i, j = [nodes.index(n) for n in sd["destinations"]]
            ax.plot([i, i, j, j], [sd["ends_E"][0], sd["E"], sd["E"], sd["ends_E"][1]],
                    color=DESIGNED_COLOR, lw=1.7)
            ax.scatter([i,j], sd["ends_E"], color="#24292e", s=18)
        ax.set_xticks(range(len(nodes)), nodes)
        ax.set(xlim=(-0.4, len(nodes)-0.6), xlabel="Relaxed endpoint identity",
               ylabel="Energy (J)", title="Index-one saddles with two matched releases")
    fig.savefig(OUTPUT / "stable_states.png", dpi=150)
    plt.close(fig)


def make_figures(r, t2, g2, t3, g3, output=HERE):
    global OUTPUT
    OUTPUT = output
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig_setup(r, t2, g2, t3, g3)
    picks, picks3 = fig_snapshots(r, t2, g2, t3, g3)
    checks, bad = selftest_snapshots(r, t2, g2, t3, g3, picks, picks3)
    print("snapshot self-test:")
    for name, ok in checks:
        print(f"  [{'ok' if ok else 'BAD'}] {name}")
    if bad:
        raise RuntimeError(f"snapshot self-test failed: {bad}")
    fig_paths(r, t2, g2, t3, g3)
    fig_cable(r, t2, g2, t3, g3)
    fig_stable_states(r, t2, g2, t3, g3)
    print("figures written:", sorted(p.name for p in OUTPUT.glob("*.png")))
