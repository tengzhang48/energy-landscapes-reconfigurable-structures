"""Figure 1 of the review: the two-rod system, its energy landscape, the pathways, and the arm rotations.

Design by Jack Panter; redrawn from Equation 1 with the parameters of Supplementary Note 1 (tworod.py).
Every curve, point, and shape is computed here.    python make_figure_1.py   ->  figure_1.png, figure_1.pdf
Angles as in panel a: left tip L(cos t1, sin t1), right tip (D - L cos t2, -L sin t2); a falling angle is a clockwise turn."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Arc, Polygon, Wedge
import tworod as R

HERE = Path(__file__).resolve().parent
plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "pdf.fonttype": 42})
PT = 72 * 7.087 / 1133                       # points per layout unit (the layout is 1133 units = 180 mm wide)
FS, FL = 7.0, 7.6
BLUE, ORANGE, GRAY, LINE = "#1195f5", "#f28e1c", "#595959", "#6f6f6f"
CMAP = LinearSegmentedColormap.from_list("land", ["#62ad92", "#93cb97", "#bcdc95", "#dcea96", "#ffff99"])
rad, deg = np.radians, np.degrees

# ---- the landscape
S = R.stationary()
near = lambda a, b: min(S, key=lambda s: np.hypot(*(deg(s["t"]) - (a, b))))
PTS = {n: near(*x) for n, x in {"M1": (42, 112), "M2": (-52, 136), "M3": (-93, -42), "T1-2": (-11, 150),
                                "T2-3": (-125, -1), "T1-3": (19, -119), "X1": (2, -3)}.items()}
assert [PTS[n]["index"] for n in PTS] == [0, 0, 0, 1, 1, 1, 2]
E0, E1 = PTS["M1"]["E"], 38.0
LEV = np.geomspace(E0 * 1.02, 130, 27)
ends = lambda p: min(("M1", "M2", "M3"), key=lambda m: np.linalg.norm(p[-1] - PTS[m]["t"]))
MEP = {}
for n in ("T1-2", "T2-3", "T1-3"):
    a, b = R.mep(PTS[n]["t"]); assert {ends(a), ends(b)} == {"M" + n[1], "M" + n[3]}, n
    MEP[n] = np.vstack([a[::-1], b]) if ends(a) == "M" + n[1] else np.vstack([b[::-1], a])
# a route over the maximum on which both arms only turn clockwise: a monotone curve through M1, X1 and M3
from scipy.interpolate import PchipInterpolator
Q3 = np.array([PTS[n]["t"] for n in ("M3", "X1", "M1")]); a = np.linspace(Q3[2, 0], Q3[0, 0], 801); XPATH = np.c_[a, PchipInterpolator(Q3[:, 0], Q3[:, 1])(a)]
e = np.array([R.energy(t) for t in XPATH]); assert (np.diff(XPATH, axis=0) < 0).all() and abs(e.max() - PTS["X1"]["E"]) < 0.02, e.max()
STARTS = [(48, 57), (116, 115), (-4, 81), (-70, 68), (-101, 120), (-46, -34)]
DESC = [R.descend(rad(np.array(s, float))) for s in STARTS]

fig = plt.figure(figsize=(7.087, 7.087 * 790 / 1133)); bg = fig.add_axes([0, 0, 1, 1]); bg.set(xlim=(0, 1133), ylim=(790, 0)); bg.axis("off")
def txt(x, y, s, c="k", fs=FS, ax=bg, **k): return ax.text(x, y, s, color=c, fontsize=fs, **{"va": "center", **k})
def title(x, y, l, s): txt(x, y, rf"$\bf{{{l}}}$ {s}", fs=FL)
def lead(p, q): bg.plot(*zip(p, q), color="#8a8a8a", lw=.7, solid_capstyle="round")
def arrow(p, q, c="k", lw=.9, st="-|>", ax=bg, ms=7, **k): ax.annotate("", q, p, arrowprops=dict(arrowstyle=st, color=c, lw=lw, shrinkA=0, shrinkB=0, mutation_scale=ms, **k))
def mark(ax, x, y, n, s=1.0, z=9):
    m, c, z0 = {"M": ("o", "k", 26), "T": ("D", "w", 26), "X": ("^", "w", 38)}[n[0]]
    ax.scatter([x], [y], s=z0 * s, marker=m, c=c, edgecolors="k", linewidths=.9, zorder=z)
def spring(p, q, ax=bg, w=9): ax.plot(*zip(p, q), color="k", lw=w * PT, ls=(0, (.45, .42)), solid_capstyle="butt", dash_capstyle="butt")

# ---- a: the system, drawn to scale at theta1 = 45 deg, theta2 = 48 deg
title(48, 36, "a", "Defining the elastic system")
ax0, ay0, sc = 70, 168, 168
def tips(t1, t2, x0, y0, s): L = R.P0["L"]; return (x0 + s * L * np.cos(t1), y0 - s * L * np.sin(t1)), (x0 + s * (1 - L * np.cos(t2)), y0 + s * L * np.sin(t2))
ta, tb = rad(45), rad(50); p, q = tips(ta, tb, ax0, ay0, sc * 1.06); xr = ax0 + sc * 1.06
bg.plot([ax0, xr], [ay0, ay0], color="#9a9a9a", lw=.7)
bg.add_patch(Wedge((ax0, ay0), 50, -45, 0, fc="#e3e3e3", ec="none")); bg.add_patch(Wedge((xr, ay0), 50, 130, 180, fc="#e3e3e3", ec="none"))
bg.add_patch(Arc((ax0, ay0), 100, 100, theta1=-45, theta2=0, lw=1)); bg.add_patch(Arc((xr, ay0), 100, 100, theta1=130, theta2=180, lw=1))
spring(p, q); bg.plot([ax0, p[0]], [ay0, p[1]], "k", lw=2.6); bg.plot([xr, q[0]], [ay0, q[1]], "k", lw=2.6)
for x, s in ((ax0, 1), (xr, -1)):
    bg.add_patch(Polygon([(x, ay0), (x - 8, ay0 + 14 * s), (x + 8, ay0 + 14 * s)], fc="w", ec="k", lw=.9, zorder=5)); bg.plot([x - 11, x + 11], [ay0 + 14 * s] * 2, "k", lw=.9); bg.plot([x], [ay0], "ko", ms=2.6, zorder=6)
txt(ax0 + 36, ay0 - 14, r"$\theta_1$", ha="center"); txt(xr - 36, ay0 + 17, r"$\theta_2$", ha="center")
o = np.array([-12, -12]) * .9; arrow((ax0 + o[0], ay0 + o[1]), (p[0] + o[0], p[1] + o[1]), GRAY, .8, "<|-|>", ms=5); txt(ax0 + 10, ay0 - 48, "$L$", GRAY, ha="center")
o = np.array([13, 10]) * .9; arrow((xr + o[0], ay0 + o[1]), (q[0] + o[0], q[1] + o[1]), GRAY, .8, "<|-|>", ms=5); txt(xr + 6, ay0 + 34, "$L$", GRAY, ha="center")
for x in (ax0, xr): bg.plot([x, x], [ay0 + 18, ay0 + 86], color="#8a8a8a", lw=.6, ls=":")
arrow((ax0, ay0 + 80), (xr, ay0 + 80), GRAY, .8, "<|-|>", ms=5); txt((ax0 + xr) / 2, ay0 + 95, "$D$", GRAY, ha="center")
for s, y, x, a in (("torsional spring", 92, 186, (ax0 + 45, ay0 - 26)), ("extensional spring", 128, 246, (ax0 + 76, ay0 - 18)), ("torsional spring", 150, 300, (xr + 7, ay0 - 3)), ("rods of fixed length", 226, 290, (xr - 40, ay0 + 47)), ("pinned ends, fixed separation", 274, 184, (ax0 + 104, ay0 + 86))):
    txt(x, y, s, GRAY); lead((x - 6, y), a)

# ---- energy on a grid
g = np.linspace(-np.pi, np.pi, 721); A, B = np.meshgrid(g, g); Z = R.energy((A, B)); LZ = np.log(Z); l0, l1 = np.log(E0), np.log(E1)
def land(x, y, w, h, lw):
    a = fig.add_axes([x / 1133, 1 - (y + h) / 790, w / 1133, h / 790])
    a.imshow(np.clip(LZ, l0, l1), extent=(-180, 180, -180, 180), origin="lower", cmap=CMAP, vmin=l0, vmax=l1, aspect="auto", interpolation="bilinear")
    a.contour(deg(g), deg(g), LZ, levels=np.log(LEV), colors=LINE, linewidths=lw, linestyles="solid")
    a.set(xlim=(180, -180), ylim=(180, -180), xticks=[], yticks=[]); [s.set_visible(False) for s in a.spines.values()]; return a

# ---- b
title(48, 316, "b", "Mapping the landscape"); b = land(68, 336, 376, 388, .8)
for q in DESC: b.plot(*deg(q).T, color="w", lw=1.3); b.plot(*deg(q[0]), "o", mfc="w", mec="k", ms=3.2, mew=.9)
halo = [__import__("matplotlib.patheffects", fromlist=["x"]).withStroke(linewidth=2, foreground="w", alpha=.75)]
for m, dx, ha in (("M1", 13, "right"), ("M2", -13, "left"), ("M3", -13, "left")):
    t = deg(PTS[m]["t"]); mark(b, *t, m, 1.5); txt(t[0] + dx, t[1] + 2, m, ax=b, ha=ha, path_effects=halo)
arrow((54, 336), (54, 722)); txt(50, 340, "−180°", ha="right", fs=6.6); txt(50, 720, "180°", ha="right", fs=6.6); txt(38, 530, r"$\theta_2$", ha="center")
arrow((444, 738), (68, 738)); txt(68, 756, "180°", ha="center"); txt(436, 756, "−180°", ha="center"); txt(256, 758, r"$\theta_1$", ha="center")

# ---- shapes at the three minima
for m, y in (("M3", 446), ("M2", 556), ("M1", 668)):
    s = 112; x0 = 470; p, q = tips(*PTS[m]["t"], x0, y, s); bg.plot([x0, x0 + s], [y, y], color="#b5b5b5", lw=.8)
    spring(p, q, w=8); bg.plot([x0, p[0]], [y, p[1]], "k", lw=2.3); bg.plot([x0 + s, q[0]], [y, q[1]], "k", lw=2.3); bg.plot([x0, x0 + s], [y, y], "ko", ms=3.6); txt(x0 - 8, y + (62 if m == "M3" else 52), m)

# ---- c: the surface, height = log energy, orthographic view, hidden parts removed with a depth buffer
title(482, 36, "c", "Exploring the pathways")
AZ, EL, HZ, CUT = rad(-11), rad(36), .79, rad(163)          # turn, elevation, height scale, front edge of theta2
def proj(t1, t2, lz):
    x, y, z = -np.asarray(t1), -np.asarray(t2), HZ * (np.asarray(lz) - l0)
    u, v = x * np.cos(AZ) - y * np.sin(AZ), x * np.sin(AZ) + y * np.cos(AZ)
    return u, v * np.sin(EL) + z * np.cos(EL), v * np.cos(EL) - z * np.sin(EL)          # right, up, depth
ZT = np.log(75.0); K, CX, CY = 60.0, 700, 318
to = lambda u, v: (CX + K * u, CY - K * v)
def surface(ss=4):
    n = 5200; a1 = np.linspace(-np.pi, np.pi, n); a2 = np.linspace(rad(-143), CUT, n); X0, X1, Y0, Y1 = 470, 950, 30, 470
    W, H = int((X1 - X0) * ss), int((Y1 - Y0) * ss); depth = np.full(W * H, np.inf); col = np.ones((W * H, 4)); col[:, 3] = 0
    step = np.log(LEV[1] / LEV[0])
    for k in range(0, n, 400):
        T1, T2 = np.meshgrid(a1, a2[k:k + 400]); lz = np.log(R.energy((T1, T2))); ok = lz <= ZT
        gr = np.hypot(*np.gradient(lz, a2[1] - a2[0], a1[1] - a1[0])); f = (lz - np.log(LEV[0])) / step; dist = np.abs(f - np.round(f)) * step / np.maximum(gr, 1e-6)
        u, v, d = proj(T1, T2, lz); x, y = to(u, v); i = ((y - Y0) * ss).astype(int); j = ((x - X0) * ss).astype(int); ok &= (i >= 0) & (i < H) & (j >= 0) & (j < W)
        c = CMAP(np.clip((lz - l0) / (l1 - l0), 0, 1)); w = np.clip((.015 - dist) / .007, 0, 1)[..., None]; w = w * (np.round(f) >= 0)[..., None]
        c[..., :3] = c[..., :3] * (1 - w) + np.array([.36, .36, .36]) * w
        id_, dd, cc = (i * W + j)[ok], d[ok], c[ok]; o = np.argsort(-dd); id_, dd, cc = id_[o], dd[o], cc[o]
        last = np.full(W * H, -1); last[id_] = np.arange(len(id_)); hit = np.flatnonzero(last >= 0); s = last[hit]; m = dd[s] < depth[hit]; depth[hit[m]] = dd[s[m]]; col[hit[m]] = cc[s[m]]
    im = col.reshape(H, W, 4); im = im[..., :3] * im[..., 3:] + 1 - im[..., 3:]; im = im.reshape(H // 2, 2, W // 2, 2, 3).mean((1, 3))
    return im, (X0, X1, Y1, Y0)
im, ext = surface(); bg.imshow(np.clip(im, 0, 1), extent=ext, aspect="auto", interpolation="antialiased", zorder=1); bg.set(xlim=(0, 1133), ylim=(790, 0))
on = lambda q: to(*proj(q[:, 0], q[:, 1], np.log([R.energy(t) for t in q]))[:2])
for n in MEP: bg.plot(*on(MEP[n]), color=BLUE, lw=2.4, zorder=4, solid_capstyle="round")
bg.plot(*on(XPATH), color=ORANGE, lw=2.2, ls=(0, (2.2, 1.1)), zorder=3)
pos = {n: [float(c[0]) for c in on(PTS[n]["t"][None])] for n in PTS}
for n, (dx, dy, ha) in {"M1": (0, 18, "center"), "M2": (12, 13, "left"), "M3": (0, 18, "center"), "T1-2": (-2, -17, "center"), "T2-3": (12, 4, "left"), "T1-3": (0, -18, "center"), "X1": (-17, 13, "center")}.items():
    mark(bg, *pos[n], n, 1.15); txt(pos[n][0] + dx, pos[n][1] + dy, n, ha=ha, path_effects=halo, zorder=11)
up = to(*proj(*PTS["M2"]["t"], np.log(PTS["T2-3"]["E"]))[:2]); arrow((pos["M2"][0], pos["M2"][1] - 8), up, lw=1.3, st="<|-|>", ms=8, zorder=8); bg.plot([up[0], pos["T2-3"][0]], [up[1], pos["T2-3"][1]], "k:", lw=1.1, zorder=8)
txt(905, 330, "barrier", GRAY, ha="left"); lead((900, 330), (up[0] + 3, (up[1] + pos["M2"][1]) / 2))
for k, (n, s) in enumerate((("M", "Minimum (M)"), ("T", "Transition state (T)"), ("X", "Maximum (X)"))): mark(bg, 956, 70 + 34 * k, n, 1.25); txt(977, 70 + 34 * k, s)
bg.plot([942, 970], [172, 172], color=BLUE, lw=2.6); txt(977, 172, "Minimum\nenergy path"); bg.plot([942, 970], [214, 214], color=ORANGE, lw=2.2, ls=(0, (2.2, 1.1))); txt(977, 214, "Path over\nmaximum X1")

# ---- d
title(634, 456, "d", "Controlling the routes"); d = land(654, 474, 244, 252, .5)
for n in MEP: d.plot(*deg(MEP[n]).T, color=BLUE, lw=2)
d.plot(*deg(XPATH).T, color=ORANGE, lw=1.8, ls=(0, (2.2, 1.1)))
def head(path, frac, c):
    q = deg(path); s = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]; k = np.searchsorted(s, frac * s[-1]); j = np.searchsorted(s, frac * s[-1] - 9); arrow(q[j], q[k], c, 1.8, ax=d, ms=9)
head(MEP["T1-3"], .87, BLUE); head(MEP["T1-3"], .25, BLUE); head(MEP["T2-3"], .55, BLUE); head(MEP["T1-2"], .42, BLUE); head(XPATH, .80, ORANGE)
for n, (dx, dy, ha) in {"M1": (12, 2, "right"), "M2": (-13, 2, "left"), "M3": (-13, -5, "left"), "T1-2": (12, 18, "center"), "T2-3": (12, 13, "right"), "T1-3": (0, 22, "center"), "X1": (2, 22, "center")}.items():
    t = deg(PTS[n]["t"]); mark(d, *t, n, .8); txt(t[0] + dx, t[1] + dy, n, ax=d, ha=ha, fs=6.6, path_effects=halo)
for y, a, c, s in ((496, "M1 M3", BLUE, "rotate right arm,\nthen left arm,\nclockwise"), (564, "M1 M3", ORANGE, "rotate both arms\nclockwise"), (626, "M2 M3", BLUE, "rotate right arm\nclockwise"), (688, "M1 M2", BLUE, "rotate left arm\nclockwise")):
    i, j = a.split(); txt(908, y, i); arrow((934, y), (956, y), c, 1.6, ms=8); txt(960, y, j); txt(990, y, s, GRAY, linespacing=1.15)
fig.savefig(HERE / "figure_1.png", dpi=400, facecolor="w"); fig.savefig(HERE / "figure_1.pdf", dpi=400, facecolor="w")
print({n: (deg(PTS[n]["t"]).round(1).tolist(), round(PTS[n]["E"], 3)) for n in PTS}); print("descents end at", [ends(p) for p in DESC])
