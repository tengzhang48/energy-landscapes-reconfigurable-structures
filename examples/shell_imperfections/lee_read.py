"""Reading the figures of Lee et al. (2016) from pixels.

All figures in the PDF are embedded raster images (Figs. 2-6 JPEG, Fig. 7 PNG; xrefs 54, 68, 67, 167,
183, 184); the only vector drawings in the PDF are equation fraction bars, so there are no curve
vectors to extract. The images are taken out at native resolution with PyMuPDF. Run with the
interpreter that has PyMuPDF, isolated, from the repository root:

    python -I examples/shell_imperfections/lee_read.py <paper.pdf> <image dir>

Calibration uses the axis frames and tick marks only (pixel rows/columns found by the frame/tick
search in this file, values from the tick labels). The calibration is checked on a curve of known
formula: the envelope of Fig. 6b, Eq. 23, kappa = 0.068 + 0.25/(0.28 + deltā), read with the same
calibration as Fig. 6a; its deviation from the formula is the stated reading accuracy.

Writes results/lee_data.npz (all read curves and points) and results/lee_data.txt (summary).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
XREF = {"fig3": 68, "fig4": 67, "fig5": 167, "fig6": 183, "fig7": 184}


# ----------------------------------------------------------------------------- images
def extract_images(pdf, out_dir):
    import pymupdf
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(pdf)
    paths = {}
    for name, xref in XREF.items():
        info = doc.extract_image(xref)
        p = out_dir / f"{name}_native.{info['ext']}"
        p.write_bytes(info["image"])
        paths[name] = p
    return paths


def load(path):
    return np.asarray(Image.open(path).convert("RGB")).astype(int)


# ----------------------------------------------------------------------------- colour classes
def colour_mask(a, name):
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    mx, mn = a.max(axis=2), a.min(axis=2)
    if name == "black":
        return (mx <= 100) & ((mx - mn) <= 40)
    if name == "red":
        return (R >= 170) & (G <= 110) & (B <= 120)
    if name == "magenta":
        return (R >= 170) & (B >= 170) & (G <= 120)
    if name == "blue":
        return (B >= 170) & (R <= 110) & (G <= 110)
    if name == "green":
        return (G >= 150) & (R <= 120) & (B <= 120)
    if name == "cyan":
        return (G >= 170) & (B >= 170) & (R <= 120)
    if name == "gray":
        return (mx >= 70) & (mx <= 190) & ((mx - mn) <= 25)
    raise ValueError(name)


def runs(col):
    """Centres and lengths of the runs of True in a 1-D boolean array."""
    idx = np.nonzero(col)[0]
    if not len(idx):
        return []
    out, start = [], idx[0]
    for i, j in zip(idx[:-1], idx[1:]):
        if j != i + 1:
            out.append((0.5 * (start + i), i - start + 1))
            start = j
    out.append((0.5 * (start + idx[-1]), idx[-1] - start + 1))
    return out


def track(mask, x_seed, y_seed, x_lo, x_hi, max_jump=5.0, max_gap=25, max_run=14, nfit=6):
    """Follow a curve of one colour through the columns x_lo..x_hi from (x_seed, y_seed): in each
    column take the centre of the run nearest to the value predicted from the last points (linear
    fit of the last ``nfit``); a column with no run within ``max_jump`` px is a gap. Runs longer
    than ``max_run`` px (vertical lines, text) are ignored. Returns (x, y) arrays."""
    pts = {}
    for direction in (+1, -1):
        hist = [(x_seed, y_seed)]
        gap = 0
        x = x_seed if direction == 1 else x_seed - 1
        while x_lo <= x <= x_hi:
            if len(hist) >= 3:
                h = np.array(hist[-nfit:])
                c = np.polyfit(h[:, 0], h[:, 1], 1)
                pred = np.polyval(c, x)
            else:
                pred = hist[-1][1]
            cand = [(abs(yc - pred), yc) for yc, n in runs(mask[:, x]) if n <= max_run]
            cand = [c for c in cand if c[0] <= max_jump * (1 + 0.3 * gap)]
            if cand:
                yc = min(cand)[1]
                pts[x] = yc
                hist.append((x, yc))
                gap = 0
            else:
                gap += 1
                if gap > max_gap:
                    break
            x += direction
    xs = np.array(sorted(pts))
    return xs, np.array([pts[x] for x in xs])


# ----------------------------------------------------------------------------- Fig. 6
# Frames found by the dark-line search (rows/columns with > 40 % / 15 % dark pixels):
# panel (a) x 167-168 .. 894-895, y 34-35 .. 608-610; panel (b) y 772-773 .. 1346-1347.
# Tick marks (dark pixels inside the frame next to its edges): x ticks at 410.0 (deltā = 1) and
# 652.5 (2), frame edges 167.5 (0) and 894.5 (3) -> 242.33 px per unit; y ticks in (a) at 150.0,
# 264.5, 379.0, 493.5 (kappa = 0.8, 0.6, 0.4, 0.2), in (b) at 886.5, 1002.0, 1116.5, 1231.0.
F6_X0, F6_SX = 167.5, 242.333
F6A_Y08, F6B_Y08, F6_SY = 150.0, 886.5, 572.5


def f6_dbar(x):
    return (np.asarray(x, float) - F6_X0) / F6_SX


def f6_kappa(y, panel="a"):
    y08 = F6A_Y08 if panel == "a" else F6B_Y08
    return 0.8 - (np.asarray(y, float) - y08) / F6_SY


def f6_y(kappa, panel="a"):
    y08 = F6A_Y08 if panel == "a" else F6B_Y08
    return y08 + (0.8 - np.asarray(kappa, float)) * F6_SY


# lambda -> (colour, segments); a segment is (seed deltā, seed kappa, deltā_lo, deltā_hi). The
# colours repeat (MATLAB order): two black curves (lambda = 1.5, 4.5) cross near deltā = 1.17 and two
# red curves (2, 5) near 1.75, where a column holds one merged run; each of these four curves is
# therefore read in two segments, seeded at its own end (left seeds at deltā = 0.25 from the run
# list of that column; right seeds on the plateaus at 2.9, told apart by the plateau levels of
# Fig. 7a: 0.353 for 1.5, 0.164 for 4.5, 0.292 for 2, 0.152 for 5), and the crossing zone is left out.
F6A_CURVES = {1.5: ("black", [(0.25, 0.560, 0.15, 1.05), (2.9, 0.355, 1.35, 2.98)]),
              2.0: ("red", [(0.25, 0.551, 0.15, 1.60), (2.9, 0.293, 1.95, 2.98)]),
              2.5: ("blue", [(2.9, 0.251, 0.15, 2.98)]),
              3.0: ("green", [(2.9, 0.220, 0.15, 2.98)]),
              3.5: ("magenta", [(2.9, 0.198, 0.15, 2.98)]),
              4.0: ("cyan", [(2.9, 0.180, 0.15, 2.98)]),
              4.5: ("black", [(0.25, 0.753, 0.15, 1.05), (2.9, 0.165, 1.35, 2.98)]),
              5.0: ("red", [(0.25, 0.803, 0.15, 1.60), (2.9, 0.152, 1.95, 2.98)])}


def _exclude_fig6a(mask):
    m = mask.copy()
    m[:, :172] = False                     # left frame and its ticks
    m[:, 890:] = False                     # right frame and its ticks
    m[:40, :] = False
    m[604:, :] = False
    m[36:250, 525:892] = False             # legend box
    m[295:352, 590:820] = False            # the text "lambda = 1.5, 2, ..., 5"
    yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]
    ax, ay, bx, by = 685.0, 362.0, 817.0, 562.0   # the arrow (shaft and head)
    t = np.clip(((xx - ax) * (bx - ax) + (yy - ay) * (by - ay)) / ((bx - ax) ** 2 + (by - ay) ** 2), 0, 1)
    d = np.hypot(xx - (ax + t * (bx - ax)), yy - (ay + t * (by - ay)))
    m[d < 6.0] = False
    m[540:575, 790:830] = False            # arrow head
    return m


def read_fig6a(a):
    out = {}
    for lam, (col, segments) in F6A_CURVES.items():
        mask = _exclude_fig6a(colour_mask(a, col))
        X, Y = [], []
        for d_seed, k_seed, d_lo, d_hi in segments:
            x_seed = int(round(F6_X0 + d_seed * F6_SX))
            y_seed = float(f6_y(k_seed, "a"))
            # snap the seed to the nearest run in its column
            rr = [yc for yc, n in runs(mask[:, x_seed]) if n <= 14]
            if not rr:
                raise RuntimeError(f"no {col} pixels at the seed of lambda = {lam}")
            y_seed = min(rr, key=lambda v: abs(v - y_seed))
            x_lo = max(172, int(np.ceil(F6_X0 + d_lo * F6_SX)))
            x_hi = min(889, int(np.floor(F6_X0 + d_hi * F6_SX)))
            xs, ys = track(mask, x_seed, y_seed, x_lo, x_hi)
            X.append(xs)
            Y.append(ys)
        xs, ys = np.concatenate(X), np.concatenate(Y)
        o = np.argsort(xs)
        out[lam] = (f6_dbar(xs[o]), f6_kappa(ys[o], "a"))
    return out


def read_fig6b_fit(a):
    """The red Eq. 23 envelope of Fig. 6b, read with the panel-(b) calibration."""
    mask = colour_mask(a, "red")
    mask[:, :172] = False
    mask[:, 890:] = False
    mask[:778, :] = False
    mask[1342:, :] = False
    mask[778:960, 500:892] = False         # legend box (its red sample line)
    x_seed = int(round(F6_X0 + 1.0 * F6_SX))
    y_seed = float(f6_y(0.068 + 0.25 / 1.28, "b"))
    rr = [yc for yc, n in runs(mask[:, x_seed]) if n <= 14]
    y_seed = min(rr, key=lambda v: abs(v - y_seed))
    xs, ys = track(mask, x_seed, y_seed, 172, 889, max_run=20)
    return f6_dbar(xs), f6_kappa(ys, "b")


def eq23(dbar):
    return 0.068 + 0.25 / (0.28 + np.asarray(dbar, float))


# ----------------------------------------------------------------------------- seeds
def seed_near(mask, x_c, y_expect, dx=40, dy=15.0, max_run=16):
    """A starting point for track(): the column nearest x_c (within dx) holding a run within dy px
    of y_expect (dashed lines have gaps, so the nominal column may be empty)."""
    for off in sorted(range(-dx, dx + 1), key=abs):
        x = int(x_c + off)
        rr = [yc for yc, n in runs(mask[:, x]) if n <= max_run and abs(yc - y_expect) <= dy]
        if rr:
            return x, min(rr, key=lambda v: abs(v - y_expect))
    raise RuntimeError(f"no run near ({x_c}, {y_expect:.0f})")


# ----------------------------------------------------------------------------- Fig. 7a
# Frame x 185 (lambda = 1) .. 889 (5), ticks at 361.5, 537.5, 713.5 (lambda = 2, 3, 4): 176 px per
# unit; y ticks at 171.5, 310.5, 450.0 (0.4, 0.3, 0.2), frame 32 (0.5) .. 588.5 (0.1): 1390 px per unit.
F7_X1, F7_SX, F7_Y04, F7_SY = 185.0, 176.0, 171.5, 1390.0


def read_fig7a(a):
    """Plateau level <kappa>_plateau at each marker column of Fig. 7a. The four threshold markers
    overlap within 0.35 % (paper); the vertical centre (mid-extent) of all marker pixels in the
    column group is taken, and lambda is snapped to the 0.125 grid of the markers."""
    ink = (a.max(axis=2) - a.min(axis=2) > 60) | (a.max(axis=2) < 120)
    ink[:, :190] = False
    ink[:, 885:] = False
    ink[:46, :] = False                                # top frame and its tick marks
    ink[575:, :] = False                               # bottom frame and its tick marks
    ink[45:270, 600:880] = False                       # legend box
    for yt in (171.5, 310.5, 450.0):                   # y tick marks at both frames
        ink[int(yt) - 3:int(yt) + 4, :199] = False
        ink[int(yt) - 3:int(yt) + 4, 875:] = False
    colsum = ink.sum(axis=0)
    xs = np.nonzero(colsum > 0)[0]
    groups, start = [], xs[0]
    for i, j in zip(xs[:-1], xs[1:]):
        if j > i + 2:
            groups.append((start, i))
            start = j
    groups.append((start, xs[-1]))
    lam, kap = [], []
    for g0, g1 in groups:
        if g1 - g0 < 5:
            continue
        yy, xx = np.nonzero(ink[:, g0:g1 + 1])
        lam.append(np.round((1.0 + (0.5 * (g0 + g1) - F7_X1) / F7_SX) / 0.125) * 0.125)
        kap.append(0.4 - (0.5 * (yy.min() + yy.max()) - F7_Y04) / F7_SY)
    return np.array(lam), np.array(kap)


# ----------------------------------------------------------------------------- Fig. 5b
# Frame x 161 (w̄ = 0) .. 945 (10), tick at 552.5 (5): 78.4 px per unit; y ticks at 923.5, 1047.5,
# 1171.5, 1295.5 (p̄ = 0.8 .. 0.2), frame 799.5 (1) .. 1419 (0): 620 px per unit.
F5_X0, F5_SX, F5_Y08, F5_SY = 161.0, 78.4, 923.5, 620.0
F5B_CURVES = {0.03: ("black", 2.6, 0.405), 0.1: ("red", 2.6, 0.375), 0.3: ("green", 2.6, 0.335),
              1.0: ("blue", 2.6, 0.246)}


def f5_wbar(x):
    return (np.asarray(x, float) - F5_X0) / F5_SX


def f5_p(y):
    return 0.8 - (np.asarray(y, float) - F5_Y08) / F5_SY


def read_fig5b(a):
    """(w̄, p̄) of the four branches of Fig. 5b (ODE and FEM lines of one colour read together), from
    the columns past the steep rise, and each branch's maximum from a parabola through the top."""
    out = {}
    for dbar, (col, w_seed, p_seed) in F5B_CURVES.items():
        m = colour_mask(a, col)
        m[:, :166] = False
        m[:, 940:] = False
        m[:805, :] = False
        m[1414:, :] = False
        m[815:1170, 560:925] = False               # legend box
        m[985:1035, 290:330] = False               # the label of the arrow
        m[1035:1320, 301:316] = False              # the arrow shaft and head
        for yt in (923.5, 1047.5, 1171.5, 1295.5):   # y tick marks at both frames
            m[int(yt) - 3:int(yt) + 4, :178] = False
            m[int(yt) - 3:int(yt) + 4, 928:] = False
        x_seed, y_seed = seed_near(m, F5_X0 + w_seed * F5_SX, F5_Y08 + (0.8 - p_seed) * F5_SY)
        xs, ys = track(m, x_seed, y_seed, 166, 939, max_jump=6.0, max_run=30, max_gap=30)
        w, p = f5_wbar(xs), f5_p(ys)
        j = int(np.argmax(p))
        sel = np.abs(w - w[j]) <= 0.25 * max(w[j], 0.4)
        c = np.polyfit(w[sel], p[sel], 2)
        pmax = float(np.polyval(c, -c[1] / (2 * c[0]))) if c[0] < 0 else float(p[j])
        out[dbar] = (w, p, pmax, float(w[j]))
    return out


# ----------------------------------------------------------------------------- Fig. 4
# Frame x 155.5 (deltā = 0) .. 961.5 (3), ticks at 290, 424.5, 558.5, 692.5, 827 (0.5 .. 2.5):
# 268.6 px per unit; y ticks at 150.5, 277.5, 405, 532.5 (0.8 .. 0.2), frame 22.5 (1) .. 659.5 (0):
# 636.7 px per unit. Legend box x 425-939, y 44.5-335.5. Markers and the FEM line of one mold share
# one colour: markers are the blobs that survive an opening that removes lines (3-4 px wide).
F4_X0, F4_SX, F4_Y08, F4_SY = 155.5, 268.6, 150.5, 636.7
F4_COL = {585: "blue4", 975: "yellow4", 1170: "orange4"}


def f4_mask(a, name):
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    if name == "blue4":
        return (R <= 80) & (G >= 70) & (G <= 170) & (B >= 140)
    if name == "yellow4":
        return (R >= 200) & (G >= 140) & (G <= 215) & (B <= 110)
    if name == "orange4":
        return (R >= 170) & (G >= 20) & (G <= 130) & (B <= 90)
    raise ValueError(name)


def _split_blobs(lab, n, a1):
    """Centres of the labelled blobs; a blob of area about k single markers (k = round(area/a1) >= 2)
    is split by k-means on its pixel coordinates."""
    cx, cy, area, nk = [], [], [], []
    for k in range(1, n + 1):
        yy, xx = np.nonzero(lab == k)
        if len(yy) < 0.15 * a1:
            continue
        kk = int(round(len(yy) / a1)) if len(yy) >= 1.6 * a1 else 1
        pts = np.column_stack([xx, yy]).astype(float)
        if kk == 1:
            cen = pts.mean(axis=0)[None, :]
        else:
            o = np.argsort(pts[:, 0] + 0.01 * pts[:, 1])
            cen = np.array([pts[o[int((i + 0.5) * len(o) / kk)]] for i in range(kk)])
            for _ in range(50):
                d = ((pts[:, None, :] - cen[None, :, :]) ** 2).sum(axis=2)
                lab_k = np.argmin(d, axis=1)
                cen = np.array([pts[lab_k == i].mean(axis=0) if np.any(lab_k == i) else cen[i]
                                for i in range(kk)])
        for c in cen:
            cx.append(c[0])
            cy.append(c[1])
            area.append(len(yy) / kk)
            nk.append(kk)
    return np.array(cx), np.array(cy), np.array(area), np.array(nk)


def _merge_close(cx, cy, area, dmin):
    """Merge marker centres closer than dmin px (a marker cut in two by the frame line), weighted
    by area."""
    cx, cy, area = list(cx), list(cy), list(area)
    merged = True
    while merged:
        merged = False
        for i in range(len(cx)):
            for j in range(i + 1, len(cx)):
                if np.hypot(cx[i] - cx[j], cy[i] - cy[j]) < dmin:
                    w = area[i] + area[j]
                    cx[i] = (cx[i] * area[i] + cx[j] * area[j]) / w
                    cy[i] = (cy[i] * area[i] + cy[j] * area[j]) / w
                    area[i] = w
                    del cx[j], cy[j], area[j]
                    merged = True
                    break
            if merged:
                break
    return np.array(cx), np.array(cy), np.array(area)


LEFT_SEEDS = {975: (0.12, 0.805), 1170: (0.12, 0.815)}


def read_fig4(a):
    """Experimental points (marker centres) and FEM lines of Fig. 4, per mold thickness."""
    from scipy import ndimage
    out = {}
    seeds = {585: (2.8, 0.198), 975: (2.8, 0.177), 1170: (2.8, 0.170)}
    for t_mold, col in F4_COL.items():
        m = f4_mask(a, col)
        m[:, :140] = False
        m[:, 966:] = False
        m[:15, :] = False
        m[664:, :] = False
        # area of one marker after the opening: the unoccluded legend marker of this colour
        leg = ndimage.binary_opening(m[40:340, 420:945], structure=np.ones((7, 7)))
        lab_l, n_l = ndimage.label(leg)
        a1 = float(max(np.bincount(lab_l.ravel())[1:])) if n_l else 400.0
        m[40:340, 420:945] = False                 # legend box
        opened = ndimage.binary_opening(m, structure=np.ones((7, 7)))
        lab, n = ndimage.label(opened)
        cx, cy, area, nk = _split_blobs(lab, n, a1)
        cx, cy, area = _merge_close(cx, cy, area, 0.75 * np.sqrt(a1))
        line = m & ~ndimage.binary_dilation(opened, structure=np.ones((9, 9)))
        d_seed, k_seed = seeds[t_mold]
        x_seed, y_seed = seed_near(line, F4_X0 + d_seed * F4_SX, F4_Y08 + (0.8 - k_seed) * F4_SY, dy=6)
        xs, ys = track(line, x_seed, y_seed, 170, 958, max_jump=4.0, max_gap=70, max_run=20, nfit=25)
        if t_mold in LEFT_SEEDS:
            # the two wide-mold lines run within a few px of each other and of the markers at small
            # deltā: read them from their own left end up to deltā = 1 and join the right-end track there
            dl, kl = LEFT_SEEDS[t_mold]
            xl0, yl0 = seed_near(line, F4_X0 + dl * F4_SX, F4_Y08 + (0.8 - kl) * F4_SY, dx=10, dy=8)
            x_join = int(F4_X0 + 1.0 * F4_SX)
            xl, yl = track(line, xl0, yl0, 170, x_join, max_jump=4.0, max_gap=70, max_run=24, nfit=25)
            keep = xs > x_join
            xs, ys = np.concatenate([xl, xs[keep]]), np.concatenate([yl, ys[keep]])
        out[t_mold] = dict(exp_dbar=(cx - F4_X0) / F4_SX, exp_kappa=0.8 - (cy - F4_Y08) / F4_SY,
                           exp_area=area, single_area=a1,
                           fem_dbar=(xs - F4_X0) / F4_SX, fem_kappa=0.8 - (ys - F4_Y08) / F4_SY)
    return out


# ----------------------------------------------------------------------------- Fig. 3b
# x ticks at 356.5, 551.5, 748.5 (beta = 10, 20, 30 deg): 19.6 px per degree, beta = 0 at 160.5;
# y ticks at 597.5, 825.5, 1053.5 (-wI/delta = 1, 0.5, 0): 456 px per unit. Legend x 455-944, y 560-815.
F3_X0, F3_SX, F3_Y0, F3_SY = 160.5, 19.6, 1053.5, 456.0
F3_FEM = {585: ("navy", 12.0, 0.19), 975: ("green3", 12.0, 0.33), 1170: ("red3", 12.0, 0.38)}


def f3_mask(a, name):
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    if name == "navy":
        return (B >= 160) & (B <= 228) & (G <= 45) & (R <= 70)
    if name == "green3":
        return (G >= 120) & (G - np.maximum(R, B) >= 50)
    if name == "red3":
        return (R >= 200) & (G <= 90) & (B <= 90)
    raise ValueError(name)


def read_fig3b(a):
    """The three FEM profiles -wI/delta(beta) of Fig. 3b (delta = 207 um), tracked from seeds near
    beta = 12 deg to both sides; returns raw (beta_deg, s) per mold."""
    out = {}
    for t_mold, (col, b_seed, s_seed) in F3_FEM.items():
        m = f3_mask(a, col)
        m[:, :165] = False
        m[:, 941:] = False
        m[:557, :] = False
        m[1140:, :] = False
        m[557:820, 450:945] = False                # legend box
        x_seed, y_seed = seed_near(m, F3_X0 + b_seed * F3_SX, F3_Y0 - s_seed * F3_SY, dy=25)
        xs, ys = track(m, x_seed, y_seed, 165, 940, max_jump=5.0, max_gap=30, max_run=16, nfit=10)
        out[t_mold] = ((xs - F3_X0) / F3_SX, (F3_Y0 - ys) / F3_SY)
    return out


# ----------------------------------------------------------------------------- profiles for the model
def profile_table(beta_deg, shape, bin_deg=0.5):
    """A table for profile_dome.tabulated_depth from a read profile: medians in bins of bin_deg up
    to the first zero crossing (the small outward tail beyond it, |s| <= 0.02, is dropped), with
    s(0) = 1 prepended and s = 0 appended at the crossing; monotone by construction (running min)."""
    b = np.asarray(beta_deg, float)
    s = np.asarray(shape, float)
    o = np.argsort(b)
    b, s = b[o], s[o]
    neg = np.nonzero((b > 5.0) & (s <= 0.0))[0]
    b_end = float(b[neg[0]]) if len(neg) else float(b[-1])
    edges = np.arange(bin_deg, b_end, bin_deg)
    bb, ss = [0.0], [1.0]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (b >= lo) & (b < hi)
        if np.count_nonzero(m) >= 3:
            bb.append(0.5 * (lo + hi))
            ss.append(float(np.median(s[m])))
    bb.append(b_end)
    ss.append(0.0)
    ss = np.minimum.accumulate(np.clip(ss, 0.0, 1.0))
    return np.deg2rad(np.array(bb)), np.array(ss), b_end


# ----------------------------------------------------------------------------- main
def main(pdf, img_dir):
    paths = extract_images(pdf, img_dir)
    out, lines = {}, []
    a6 = load(paths["fig6"])
    d, k = read_fig6b_fit(a6)
    e = k - eq23(d)
    out["fig6b_eq23_dbar"], out["fig6b_eq23_kappa"] = d, k
    lines.append(f"Fig. 6b Eq. 23 check ({len(d)} columns, deltā {d.min():.2f}-{d.max():.2f}): mean {e.mean():+.4f}, "
                 f"rms {np.sqrt(np.mean(e ** 2)):.4f}, max |dev| {np.abs(e).max():.4f}")
    for lo, hi in [(0.15, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 3.0)]:
        m = (d >= lo) & (d < hi)
        lines.append(f"   deltā {lo}-{hi}: mean {e[m].mean():+.4f}, rms {np.sqrt(np.mean(e[m] ** 2)):.4f}")
    for lam, (dd, kk) in read_fig6a(a6).items():
        out[f"fig6a_dbar_{lam:g}"], out[f"fig6a_kappa_{lam:g}"] = dd, kk
        lines.append(f"Fig. 6a lambda = {lam:g}: {len(dd)} columns, deltā {dd.min():.2f}-{dd.max():.2f}")
    lam, kap = read_fig7a(load(paths["fig7"]))
    out["fig7a_lambda"], out["fig7a_kappa"] = lam, kap
    lines.append("Fig. 7a plateau levels: " + " ".join(f"{l:g}:{v:.4f}" for l, v in zip(lam, kap)))
    for dbar, (w, p, pmax, wmax) in read_fig5b(load(paths["fig5"])).items():
        out[f"fig5b_w_{dbar:g}"], out[f"fig5b_p_{dbar:g}"] = w, p
        out[f"fig5b_pmax_{dbar:g}"] = np.array([pmax, wmax])
        lines.append(f"Fig. 5b deltā = {dbar:g}: {len(w)} columns, w̄ {w.min():.2f}-{w.max():.2f}, maximum p̄ = {pmax:.4f} at w̄ = {wmax:.2f}")
    for t, dd in read_fig4(load(paths["fig4"])).items():
        o = np.argsort(dd["exp_dbar"])
        out[f"fig4_exp_dbar_{t}"], out[f"fig4_exp_kappa_{t}"] = dd["exp_dbar"][o], dd["exp_kappa"][o]
        out[f"fig4_fem_dbar_{t}"], out[f"fig4_fem_kappa_{t}"] = dd["fem_dbar"], dd["fem_kappa"]
        lines.append(f"Fig. 4 t_mold = {t}: {len(o)} experimental points; FEM line {len(dd['fem_dbar'])} columns, deltā "
                     f"{dd['fem_dbar'].min():.2f}-{dd['fem_dbar'].max():.2f}")
        lines.append("   points: " + " ".join(f"({x:.3f},{y:.3f})" for x, y in zip(dd["exp_dbar"][o], dd["exp_kappa"][o])))
    for t, (b, sh) in read_fig3b(load(paths["fig3"])).items():
        out[f"fig3b_raw_beta_deg_{t}"], out[f"fig3b_raw_shape_{t}"] = b, sh
        bt, st, b_end = profile_table(b, sh)
        out[f"fig3b_beta_{t}"], out[f"fig3b_shape_{t}"] = bt, st
        lines.append(f"Fig. 3b FEM profile t_mold = {t}: {len(b)} columns; zero crossing at {b_end:.2f} deg; table of {len(bt)} points; "
                     "s at 2, 5, 10, 15, 20 deg: " + " ".join(f"{np.interp(np.deg2rad(v), bt, st):.3f}" for v in (2, 5, 10, 15, 20)))
    np.savez(RES / "lee_data.npz", **out)
    head = ["# Lee et al. 2016, figures read from pixels by lee_read.py (calibration: axis frames and ticks;",
            "# check: Eq. 23 drawn in Fig. 6b; reading accuracy 0.005 in kappa for deltā < 0.5, 0.002 beyond)"]
    (RES / "lee_data.txt").write_text("\n".join(head + lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
