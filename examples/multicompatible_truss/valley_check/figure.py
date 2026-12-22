"""Paper's valley frame and the relaxed state A1, overlaid."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

from common import *

t, g = build("p3p6b")
s = np.load(OUT / "states.npz")
states = [(s["frame"], "#c0392b", "paper's valley shape (3.3 mJ, not in equilibrium)", "-"),
          (s["A1"], "#1f5fa8", "A1: where it relaxes (0 mJ)", "-")]
fig, ax = plt.subplots(figsize=(7.6, 5.6))
outline = lambda X, p: X[[PLATES[p][k] for k in (0, 2, 1, 3)]]
ax.add_patch(Polygon(outline(t.nodes, "A"), closed=True, fc="0.75", ec="0.3", lw=1))
for u, col, label, ls in states:
    X = t.unpack(u)
    for p in "BC":
        ax.add_patch(Polygon(outline(X, p), closed=True, fc=col, ec=col, alpha=0.28, lw=1.2))
        ax.add_patch(Polygon(outline(X, p), closed=True, fc="none", ec=col, lw=1.4))
    for i, b in enumerate(g["bars"]):
        a, c = b["nodes"]
        ax.plot(*X[[a, c]].T, ls, color=col, lw=1.3, label=label if i == 0 else None)
    ax.plot(*X[4:].T, "o", ms=3.5, color=col)
ax.plot(*t.nodes[:4].T, "ko", ms=3.5)
Xf, Xa = t.unpack(s["frame"]), t.unpack(s["A1"])
for p, txt, where in (("B", "B: moves 0.70 m,\nturns 1°", (-4.6, 2.3)),
                      ("C", "C: turns 18°,\ncentre moves 0.58 m", (2.3, 4.35))):
    a, b = Xf[PLATES[p]].mean(0), Xa[PLATES[p]].mean(0)
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2))
    ax.text(*where, txt, fontsize=9)
ax.text(*(t.nodes[:4].mean(0) + [0.35, -0.55]), "A (ground)", fontsize=9)
ax.set_aspect("equal")
ax.set_xlabel("x (m)")
ax.set_ylabel("y (m)")
ax.set_xlim(-4.8, 4.6)
ax.set_ylim(-1.4, 5.0)
ax.legend(loc="lower right", fontsize=8, frameon=False)
ax.set_title("3P6B, path 1→2: the two intermediate shapes", fontsize=10.5)
fig.tight_layout()
fig.savefig(OUT / "shapes.png", dpi=180)
