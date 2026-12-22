"""Figure: energy along A -> saddle -> B, the actuated branch, and the three shapes."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from landscape_descent import CASES, Released, load_branch  # noqa: E402

INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#fcfcfb"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"


def mep(local, suffix="", plus_suffix=None):
    tag = CASES[local]["tag"]
    out = {}
    for side in ("minus", "plus"):
        sfx = plus_suffix if (side == "plus" and plus_suffix is not None) else suffix
        stem = HERE / "results" / "landscape" / f"descent_{tag}_ua4_{side}{sfx}"
        with np.load(stem.with_suffix(".npz")) as d:
            q = np.concatenate([d["q_saddle"][None], d["q"]])
            out[side] = dict(q=q, energy=None, sep=None, shear=None)
            out["q_saddle"], out["q_A"] = d["q_saddle"], d["q_A"]
            out[side]["energy"] = np.concatenate([[np.nan], d["energy"]])
            out[side]["sep"] = np.concatenate([[d["q_saddle"][-1]], d["separation"]])
            out[side]["shear"] = np.concatenate([[np.nan], d["shear"]])
        out[side]["json"] = json.loads(stem.with_suffix(".json").read_text())
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
        out[side]["arc"] = arc
    return out


def shape_axes(ax, R, q, title, colour):
    X = R.system.coordinates(q[:-1], float(q[-1]))
    T = R.model.mesh.triangles
    c0, c1, c2, m01, m12, m20 = (T[:, i] for i in range(6))
    sub = np.concatenate([np.stack(t, axis=1) for t in (
        (c0, m01, m20), (m01, c1, m12), (m20, m12, c2), (m01, m12, m20))])
    ax.add_collection(PolyCollection(X[sub], facecolors=colour, edgecolors="none", alpha=0.85))
    p = R.model
    for node in (p.load_top, p.load_bottom):
        ax.plot(*X[node], marker="o", ms=4, color=INK, zorder=3)
    ax.set_xlim(-28, 38)
    ax.set_ylim(-27, 25)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=9, color=INK, loc="left")


def main():
    local = float(sys.argv[1]) if len(sys.argv) > 1 else 0.8
    suffix = sys.argv[2] if len(sys.argv) > 2 else ""
    plus_suffix = sys.argv[3] if len(sys.argv) > 3 else None
    string_file = sys.argv[4] if len(sys.argv) > 4 else None
    tag = CASES[local]["tag"]
    R = Released(local)
    b = load_branch(local)
    checks = json.loads((HERE / "results" / "landscape" / f"checks_{tag}_ua4.json").read_text())
    m = mep(local, suffix, plus_suffix)
    EA = float(b["energy"][0])
    fl, dl = checks["force_limit"]["index"], checks["displacement_limit"]["index"]

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "axes.facecolor": SURFACE,
                         "figure.facecolor": SURFACE})
    fig = plt.figure(figsize=(11.5, 8.2))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1.0], hspace=0.42, wspace=0.30)
    ax1, ax2, ax3 = (fig.add_subplot(gs[0, i]) for i in range(3))

    # (a) energy against separation change s.
    ax1.plot(b["control"], b["energy"] - EA, color=BLUE, lw=2, label="actuated branch")
    for side, colour, name in (("minus", ORANGE, "descent from S, - mode"),
                               ("plus", AQUA, "descent from S, + mode")):
        ax1.plot(m[side]["sep"][1:], m[side]["energy"][1:] - EA, color=colour, lw=2, label=name)
    ES = R.energy(m["q_saddle"])
    pts = [(b["control"][fl], b["energy"][fl] - EA, "force limit", "v"),
           (b["control"][dl], b["energy"][dl] - EA, "displacement limit", "D"),
           (m["q_saddle"][-1], ES - EA, "zero force = saddle S", "o"),
           (0.0, 0.0, "A", "s")]
    qB = m["plus"]["q"][-1]
    pts.append((qB[-1], R.energy(qB) - EA, "B", "s"))
    for x, y, lab, mk in pts:
        ax1.plot(x, y, marker=mk, ms=7, color=INK, mfc=SURFACE, mew=1.5, zorder=4, ls="none")
    ax1.annotate("A", (0, 0), xytext=(6, 4), textcoords="offset points", color=INK)
    ax1.annotate("S", (m["q_saddle"][-1], ES - EA), xytext=(8, 4), textcoords="offset points", color=INK)
    ax1.annotate("B", (qB[-1], R.energy(qB) - EA), xytext=(6, -10), textcoords="offset points", color=INK)
    ins = ax1.inset_axes([0.56, 0.10, 0.41, 0.42])
    ins.plot(b["control"], b["energy"] - EA, color=BLUE, lw=1.5)
    ins.plot(m["minus"]["sep"][1:], m["minus"]["energy"][1:] - EA, color=ORANGE, lw=1.5)
    ins.plot(m["plus"]["sep"][1:], m["plus"]["energy"][1:] - EA, color=AQUA, lw=1.5)
    for x, y, lab, mk in pts[:3]:
        ins.plot(x, y, marker=mk, ms=6, color=INK, mfc=SURFACE, mew=1.2, ls="none", zorder=4)
    xs = [x for x, _, _, _ in pts[:3]]
    ys = [y for _, y, _, _ in pts[:3]]
    ins.set_xlim(min(xs) - 0.03, max(xs) + 0.04)
    ins.set_ylim(min(ys) - 0.02, max(ys) + 0.012)
    ins.tick_params(labelsize=6.5)
    ins.grid(color=GRID, lw=0.5)
    ins.annotate("force limit", (b["control"][fl], b["energy"][fl] - EA), xytext=(4, -9),
                 textcoords="offset points", fontsize=6.5, color=INK)
    ins.annotate("displ. limit", (b["control"][dl], b["energy"][dl] - EA), xytext=(-46, 3),
                 textcoords="offset points", fontsize=6.5, color=INK)
    ins.annotate("S", (m["q_saddle"][-1], ES - EA), xytext=(-3, -11), textcoords="offset points",
                 fontsize=6.5, color=INK)
    ax1.set_xlabel("separation change s (mm)")
    ax1.set_ylabel("E - E(A) (N mm)")
    ax1.grid(color=GRID, lw=0.6)

    ax1.set_title("(a) energy against s", loc="left", fontsize=10, color=INK)

    # (b) energy along the released path, signed Euclidean arc length from S.
    eplus = np.concatenate([[ES], m["plus"]["energy"][1:]])
    ax2.plot(-m["minus"]["arc"], np.concatenate([[ES], m["minus"]["energy"][1:]]) - EA, color=ORANGE, lw=2)
    ax2.plot(m["plus"]["arc"], eplus - EA, color=AQUA, lw=2)
    qAend = m["minus"]["q"][-1]
    EAend, EB = R.energy(qAend), R.energy(qB)
    for x, y, lab in ((-m["minus"]["arc"][-1], EAend - EA, "A"), (0.0, ES - EA, "S"),
                      (m["plus"]["arc"][-1], EB - EA, "B")):
        ax2.plot(x, y, marker="o" if lab == "S" else "s", ms=7, color=INK, mfc=SURFACE, mew=1.5, ls="none")
        ax2.annotate(lab, (x, y), xytext=(6, 5), textcoords="offset points", color=INK)
    if string_file is not None:
        with np.load(HERE / "results" / "landscape" / string_file) as sd:
            simg, sen = np.array(sd["images"]), np.array(sd["energies"])
        P = np.concatenate([m["minus"]["q"][::-1], m["plus"]["q"][1:]])
        seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
        arcP = np.concatenate([[0.0], np.cumsum(seg)]) - m["minus"]["arc"][-1]
        xs = []
        for q in simg:
            best = (np.inf, 0.0)
            for k in range(len(P) - 1):
                ab = P[k + 1] - P[k]
                t = float(np.clip((q - P[k]) @ ab / (ab @ ab), 0.0, 1.0))
                dist = float(np.linalg.norm(q - (P[k] + t * ab)))
                if dist < best[0]:
                    best = (dist, arcP[k] + t * seg[k])
            xs.append(best[1])
        ax2.plot(xs, sen - EA, ls="none", marker="o", ms=4.5, color=INK, mfc=INK, zorder=5,
                 label="string images")
        ax2.legend(frameon=False, fontsize=7.5, loc="lower right", markerscale=1.0, handletextpad=0.3)
    ax2.annotate(f"A to B: {ES - EAend:.4f} N mm", (0.02, 0.93), xycoords="axes fraction", color=INK2)
    ax2.annotate(f"B to A: {ES - EB:.4f} N mm", (0.02, 0.86), xycoords="axes fraction", color=INK2)
    ax2.set_xlabel("arc length from S (mm, Euclidean norm of (x, s))")
    ax2.set_ylabel("E - E(A) (N mm)")
    ax2.grid(color=GRID, lw=0.6)
    ax2.set_title("(b) released landscape: A - S - B", loc="left", fontsize=10, color=INK)

    # (c) route projection: top-plate shear against s.
    ax3.plot(b["control"], b["shear"], color=BLUE, lw=2)
    ax3.plot(m["minus"]["sep"][1:], m["minus"]["shear"][1:], color=ORANGE, lw=2)
    ax3.plot(m["plus"]["sep"][1:], m["plus"]["shear"][1:], color=AQUA, lw=2)
    for x, y, mk in ((b["control"][fl], b["shear"][fl], "v"), (b["control"][dl], b["shear"][dl], "D"),
                     (m["q_saddle"][-1], R.shear(m["q_saddle"]), "o"), (0, 0, "s"),
                     (qB[-1], R.shear(qB), "s")):
        ax3.plot(x, y, marker=mk, ms=7, color=INK, mfc=SURFACE, mew=1.5, ls="none", zorder=4)
    ax3.set_xlabel("separation change s (mm)")
    ax3.set_ylabel("top-plate shear u_s (mm)")
    ax3.grid(color=GRID, lw=0.6)
    ax3.set_title("(c) the two routes in (s, u_s)", loc="left", fontsize=10, color=INK)
    from matplotlib.lines import Line2D
    handles, labels = ax1.get_legend_handles_labels()
    for mk, lab in (("s", "minima A, B"), ("o", "S (zero force)"), ("v", "force limit"),
                    ("D", "displacement limit")):
        handles.append(Line2D([], [], marker=mk, ms=6, color=INK, mfc=SURFACE, mew=1.2, ls="none"))
        labels.append(lab)
    fig.legend(handles, labels, frameon=False, fontsize=8, loc="center", bbox_to_anchor=(0.5, 0.462), ncol=7)

    for i, (q, title, colour) in enumerate((
            (qAend, f"A, polarised minimum\nE = {EAend:.4f} N mm\ns = {abs(qAend[-1]):.3f} mm, "
                    f"u_s = {abs(R.shear(qAend)):.2f} mm", "#9fb9de"),
            (m["q_saddle"], f"S, index-one saddle (zero force)\nE = {ES:.4f} N mm\ns = {m['q_saddle'][-1]:.3f} mm, "
                            f"u_s = {R.shear(m['q_saddle']):.2f} mm", "#f2b49b"),
            (qB, f"B, sheared minimum\nE = {EB:.4f} N mm\ns = {qB[-1]:.3f} mm, u_s = {R.shear(qB):.2f} mm",
             "#93d6bd"))):
        shape_axes(fig.add_subplot(gs[1, i]), R, q, title, colour)
    fig.suptitle(f"Perforated lattice, u_a = 4 mm, T6 local size {local:g} mm: released energy landscape",
                 fontsize=11, color=INK, x=0.07, ha="left")
    out = HERE / "results" / "landscape" / f"landscape_{tag}_ua4{suffix}{plus_suffix or ''}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(out)


if __name__ == "__main__":
    main()
