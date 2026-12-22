"""Dimensions read from the photographs of Fig. 1 (page 2 of the paper, rendered at 600 dpi).

    python examples/signal_chain/photo_estimates.py                 # print the stored pixel readings and the estimates
    python examples/signal_chain/photo_estimates.py --page p2.png   # measure again on a render of page 2

The render is made with `pdftoppm -r 600 -f 2 -l 2 -png <paper.pdf> p2` (4875 x 6525 px); the paper is not part of
the repository, so the readings of the last measurement are stored in results/photo_estimates.json and the estimates
are derived from them. All positions are page pixels at 600 dpi; boxes are (x0, y0, x1, y1).

What is read (Fig. 1D: top image = lower-energy state x = 0, bottom image = higher-energy state x = x_s0, p. 9723):
- the scale bars (5 mm) of both images of Fig. 1D and of Fig. 1A;
- the blur of the photographs: the 10-90 % rise of the straight lower edge of the upper support of Fig. 1D;
- the distance between the two supports in both images of Fig. 1D (same d in both images or not);
- the white tops of the copper cylinders (SI p. 1): unit spacing, and the travel of each mass between the two images,
  measured against the posts of the supports that hold its beams;
- the beams: centre line row by row, then intensity profiles perpendicular to the local tangent; for each profile the
  full width at half maximum, the 10-90 % ramps of both sides, and twice the distance from the brightness ridge to the
  half-maximum point of the sharper side;
- the upper beams in the top image: the ends of the slender part (chord and arc length).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

# readings of the last measurement (python photo_estimates.py --page <render of page 2>)
PIXELS_FILE = HERE / "results" / "photo_estimates.json"

TOP = (652, 3990, 1185, 4370)        # Fig. 1D, top image (lower-energy state)
BOT = (652, 4425, 1185, 4800)        # Fig. 1D, bottom image (higher-energy state)
BAR_TOP = (1050, 4295, 1185, 4315)   # scale bar of the top image
BAR_BOT = (1050, 4738, 1185, 4756)   # scale bar of the bottom image
FIG1A_DOTS = (300, 2920, 2400, 2990)   # Fig. 1A: row of copper tops
FIG1A_BAR = (2270, 3120, 2343, 3140)   # Fig. 1A: scale bar (drawn over the grey support; the photograph ends at 2345)
GAP_COLS = list(range(930, 1001, 5))   # columns between the posts, where both support edges are straight


def load(page):
    from PIL import Image
    return np.asarray(Image.open(page).convert("L")).astype(float)


def crossing(prof, i0, level, step):
    """Sub-pixel position where prof, walked from index i0 in direction step, first drops below level."""
    j = i0
    while 0 <= j + step < len(prof) and prof[j + step] >= level:
        j += step
    k = j + step
    if not 0 <= k < len(prof):
        return np.nan
    return j + step * (prof[j] - level) / (prof[j] - prof[k])


def bar_length(im, box):
    """Longest bright run (half maximum between bar and background), sub-pixel, over the rows of the box."""
    x0, y0, x1, y1 = box
    best = 0.0
    for y in range(y0, y1):
        row = im[y, x0:x1]
        if row.max() < 200:
            continue
        lvl = 0.5 * (row.max() + np.percentile(row, 5))
        i = int(np.argmax(row))
        # walk to the middle of the run
        r = crossing(row, i, lvl, 1)
        l = crossing(row, i, lvl, -1)
        best = max(best, r - l)
    return best


def edge_ramp(prof):
    """10-90 % width of the bright-to-dark edge in a profile that goes from bright (start) to dark (end)."""
    hi = np.max(prof[: len(prof) // 2 + 1])
    i_hi = int(np.argmax(prof[: len(prof) // 2 + 1]))
    lo = np.min(prof[i_hi:])
    a = crossing(prof, i_hi, lo + 0.9 * (hi - lo), 1)
    b = crossing(prof, i_hi, lo + 0.1 * (hi - lo), 1)
    return b - a


def blur(im, cols=range(930, 1000, 5), rows=(4000, 4030)):
    """10-90 % ramp of the lower edge of the upper support of the top image, between two posts."""
    return [float(edge_ramp(im[rows[0]:rows[1], x])) for x in cols]


def support_edges(im, box, cols, dark=70.0):
    """Rows of the lower edge of the upper support and of the upper edge of the lower support: half way between the
    support level (brightest of the 8 px before the first dark pixel) and the dark background (median of 10 px after)."""
    x0, y0, x1, y1 = box
    out = []
    for x in cols:
        col = im[y0:y1, x]
        i = int(np.nonzero(col < dark)[0][0])
        hi, lo = col[i - 8:i].max(), np.median(col[i:i + 10])
        top = crossing(col, i - 8 + int(np.argmax(col[i - 8:i])), 0.5 * (hi + lo), 1)
        j = int(np.nonzero(col < dark)[0][-1])
        hi, lo = col[j + 1:j + 9].max(), np.median(col[j - 9:j + 1])
        bot = crossing(col, j + 1 + int(np.argmax(col[j + 1:j + 9])), 0.5 * (hi + lo), -1)
        out.append((x, y0 + top, y0 + bot))
    return out


def blobs(im, box, thr=235, min_area=300, round_only=True):
    """Bright blobs: centre, area, width, height (round ones only: width/height 0.8-1.25)."""
    from scipy import ndimage
    x0, y0, x1, y1 = box
    lab, n = ndimage.label(im[y0:y1, x0:x1] > thr)
    res = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        w, h = int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)
        if len(xs) >= min_area and (not round_only or 0.8 <= w / h <= 1.25):
            res.append((float(xs.mean() + x0), float(ys.mean() + y0), int(len(xs)), w, h))
    return sorted(res)


def bar_length_on_grey(im, box):
    """Scale bar drawn over a grey background: half maximum between bar and background, median over bright rows."""
    x0, y0, x1, y1 = box
    out = []
    for y in range(y0, y1):
        row = im[y, x0:x1]
        if row.max() < 245:
            continue
        bg = np.median(row[:10])
        i = int(np.argmax(row))
        lvl = 0.5 * (row.max() + bg)
        out.append(crossing(row, i, lvl, 1) - crossing(row, i, lvl, -1))
    return float(np.median(out)), len(out)


def segments(row, lvl, min_len):
    on = row > lvl
    out, i = [], 0
    while i < len(row):
        if on[i]:
            j = i
            while j + 1 < len(row) and on[j + 1]:
                j += 1
            if j - i + 1 >= min_len:
                out.append(0.5 * (i + j))
            i = j + 1
        else:
            i += 1
    return out


def posts(im, box, y_edge, side, min_len=14):
    """x centres of the posts that stand on a support: bright runs in rows just inside the edge."""
    x0, _, x1, _ = box
    ys = range(int(y_edge) + 3, int(y_edge) + 9) if side == "top" else range(int(y_edge) - 8, int(y_edge) - 2)
    cents = []
    for y in ys:
        row = im[y, x0:x1]
        lvl = 0.5 * (np.percentile(row, 95) + np.percentile(row, 10))
        cents.append([c + x0 for c in segments(row, lvl, min_len)])
    n = min(len(c) for c in cents)
    return [float(np.mean([c[k] for c in cents if len(c) == n])) for k in range(n)] if n else []


def ridge(im, ys, x_of_y, hw=12):
    pts = []
    for y in ys:
        xg = int(round(x_of_y(y)))
        prof = im[y, xg - hw: xg + hw + 1]
        i = int(np.argmax(prof))
        if 0 < i < len(prof) - 1:
            a, b, c = prof[i - 1], prof[i], prof[i + 1]
            den = a - 2 * b + c
            pts.append((xg - hw + i + (0.5 * (a - c) / den if den else 0.0), y, b))
    return np.array(pts)


def profiles(im, pts, every=3, half=16.0, step=0.25):
    """Perpendicular profiles along a centre line (x(y) fitted by a cubic): widths in px."""
    from scipy.ndimage import map_coordinates
    y = pts[:, 1]
    c = np.polyfit(y, pts[:, 0], 3)
    dc = np.polyder(c)
    out = []
    for yy in y[2:-2:every]:
        xx = np.polyval(c, yy)
        u = np.array([np.polyval(dc, yy), 1.0])
        u /= np.linalg.norm(u)
        n = np.array([u[1], -u[0]])
        ts = np.arange(-half, half + 1e-9, step)
        P = np.array([xx, yy])[None, :] + ts[:, None] * n[None, :]
        prof = map_coordinates(im, [P[:, 1], P[:, 0]], order=1)
        ipk = int(np.argmax(prof))
        bg_r, bg_l = np.percentile(prof[ipk:], 5), np.percentile(prof[:ipk + 1], 5)
        pk = prof[ipk]
        if ipk < 8 or ipk > len(prof) - 9:
            continue

        def ramp(bg, s):
            a = crossing(prof, ipk, bg + 0.9 * (pk - bg), s)
            b = crossing(prof, ipk, bg + 0.1 * (pk - bg), s)
            return abs(b - a) * step

        r_half = crossing(prof, ipk, 0.5 * (pk + bg_r), 1)
        l_half = crossing(prof, ipk, 0.5 * (pk + bg_l), -1)
        # ridge position: parabola through the peak
        a, b, cc = prof[ipk - 1], prof[ipk], prof[ipk + 1]
        den = a - 2 * b + cc
        pk_pos = ipk + (0.5 * (a - cc) / den if den else 0.0)
        ramp_r, ramp_l = ramp(bg_r, 1), ramp(bg_l, -1)
        sharp = (r_half - pk_pos) if ramp_r <= ramp_l else (pk_pos - l_half)
        out.append(dict(y=float(yy), fwhm=float((r_half - l_half) * step), ramp_sharp=float(min(ramp_r, ramp_l)),
                        ramp_soft=float(max(ramp_r, ramp_l)), mirrored=float(2 * sharp * step),
                        side_soft="+n" if ramp_r > ramp_l else "-n"))
    return out


def chord(pts, widths_ok):
    P = pts[widths_ok]
    seg = np.hypot(np.diff(P[:, 0]), np.diff(P[:, 1]))
    return dict(x_top=float(P[0, 0]), y_top=float(P[0, 1]), x_bottom=float(P[-1, 0]), y_bottom=float(P[-1, 1]),
                arc=float(seg.sum()))


def run_width(im, y, x, hw=20):
    prof = im[y, int(x) - hw: int(x) + hw + 1]
    i = int(np.argmax(prof))
    lvl = 0.5 * (prof[i] + np.percentile(prof, 5))
    return crossing(prof, i, lvl, 1) - crossing(prof, i, lvl, -1)


# beams: (name, image, row range, x guess as a line through two points (x at y0, x at y1))
BEAMS = [
    # the upper beam of unit 1 in the top image lies under the drawn label L and its arrow: not measured
    ("top image, unit 2, upper beam", "top", (4048, 4128), (1060.0, 1092.0)),
    ("top image, unit 2, upper beam, root to root", "top", (4022, 4160), (1055.0, 1098.0)),
    ("top image, unit 2, lower beam, root to root", "top", (4225, 4330), (1092.0, 1050.0)),
    ("bottom image, unit 1, upper beam, root to root", "bot", (4455, 4595), (862.0, 862.0)),
    ("bottom image, unit 2, upper beam, root to root", "bot", (4455, 4595), (1070.0, 1068.0)),
    ("bottom image, unit 1, lower beam, root to root", "bot", (4640, 4785), (858.0, 860.0)),
    ("bottom image, unit 2, lower beam, root to root", "bot", (4640, 4785), (1066.0, 1068.0)),
    ("top image, unit 1, lower beam", "top", (4240, 4305), (880.0, 850.0)),
    ("top image, unit 2, lower beam", "top", (4240, 4305), (1088.0, 1058.0)),
    ("bottom image, unit 1, upper beam", "bot", (4478, 4572), (862.0, 862.0)),
    ("bottom image, unit 2, upper beam", "bot", (4478, 4572), (1068.0, 1068.0)),
    ("bottom image, unit 1, lower beam", "bot", (4668, 4760), (862.0, 862.0)),
    ("bottom image, unit 2, lower beam", "bot", (4668, 4760), (1068.0, 1068.0)),
]


def track(im, rows, xs, hw=12):
    """Follow the brightness ridge row by row, starting from a guess line and updating with the last point."""
    y0, y1 = rows
    pts = []
    xg = xs[0]
    for y in range(y0, y1):
        guess = xg if pts else xs[0] + (xs[1] - xs[0]) * (y - y0) / (y1 - y0)
        p = ridge(im, [y], lambda _y: guess, hw)
        if len(p):
            pts.append(p[0])
            xg = p[0][0] + (p[0][0] - pts[-2][0] if len(pts) > 1 else (xs[1] - xs[0]) / (y1 - y0))
    return np.array(pts)


def measure(page):
    im = load(page)
    out = {"page_shape": list(im.shape)}
    out["scale_bar_px"] = {"top": bar_length(im, BAR_TOP), "bottom": bar_length(im, BAR_BOT)}
    out["fig1a_bar_px"] = bar_length_on_grey(im, FIG1A_BAR)
    out["fig1a_dots"] = blobs(im, FIG1A_DOTS, thr=235, min_area=150, round_only=False)
    out["blur_ramp_px"] = blur(im)
    for key, box in (("top", TOP), ("bottom", BOT)):
        out[f"supports_{key}"] = support_edges(im, box, GAP_COLS)
    # copper tops and posts
    for key, box in (("top", TOP), ("bottom", BOT)):
        x0, y0, x1, y1 = box
        mid = (x0, y0 + (y1 - y0) // 3, x1, y0 + 2 * (y1 - y0) // 3)
        out[f"dots_{key}"] = blobs(im, mid, thr=220, min_area=300, round_only=False)
        e = np.array(out[f"supports_{key}"])
        ytop = float(np.median(e[:, 1]))
        ybot = float(np.median(e[:, 2]))
        out[f"posts_{key}"] = {"upper": posts(im, box, ytop, "top"), "lower": posts(im, box, ybot, "bottom"),
                               "y_upper_edge": ytop, "y_lower_edge": ybot}
    # height of the block that holds each mass (along d), in columns beside the copper top where no beam is attached
    hubs = {}
    for key in ("top", "bottom"):
        for d_ in clean_dots(out[f"dots_{key}"]):
            xd, yd = d_[0], d_[1]
            hs = []
            for dx in (-30, -25, 20, 25, 30):
                col = im[int(yd) - 70:int(yd) + 71, int(round(xd)) + dx]
                hi = np.percentile(col[45:95], 50)            # the grey level of the block, not the white top
                lo_top, lo_bot = np.median(col[:15]), np.median(col[-15:])
                i = 70
                a = crossing(col, i, 0.5 * (hi + lo_top), -1)
                b = crossing(col, i, 0.5 * (hi + lo_bot), 1)
                hs.append(float(b - a))
            hubs[f"{key} {xd:.0f}"] = hs
    out["hub_heights_px"] = hubs
    # beams
    beams = {}
    for name, key, rows, xs in BEAMS:
        pts = track(im, rows, xs)
        prof = profiles(im, pts)
        wid = np.array([run_width(im, int(p[1]), p[0]) for p in pts])
        beams[name] = dict(points=pts[:, :2].round(2).tolist(), row_widths=wid.round(2).tolist(), profiles=prof)
    out["beams"] = beams
    return out


def clean_dots(dots, min_area=1000):
    """Copper tops seen whole: large and round (a label drawn over a top makes it smaller or not round)."""
    return [d for d in dots if d[2] >= min_area and 0.8 <= d[3] / d[4] <= 1.25]


def slender_part(b, factor=1.6):
    """Rows of the tracked centre line where the horizontal width stays below factor x the median of the middle rows."""
    w = np.array(b["row_widths"])
    n = len(w)
    ref = np.median(w[n // 3: 2 * n // 3])
    ok = w < factor * ref
    mid = n // 2
    a = mid
    while a - 1 >= 0 and ok[a - 1]:
        a -= 1
    z = mid
    while z + 1 < n and ok[z + 1]:
        z += 1
    return a, z


def summary(px, quiet=False):
    """Derived dimensions (mm); prints a report and returns a dict."""
    s_top, s_bot = px["scale_bar_px"]["top"] / 5.0, px["scale_bar_px"]["bottom"] / 5.0
    S = 0.5 * (s_top + s_bot)
    res = {"px_per_mm": {"top": s_top, "bottom": s_bot, "mean": S}}
    L = []
    L.append(f"Fig. 1D scale: {px['scale_bar_px']['top']:.1f} px (top image) and {px['scale_bar_px']['bottom']:.1f} px "
             f"(bottom image) for 5 mm: {s_top:.2f} and {s_bot:.2f} px/mm; mean {S:.2f}")
    blur_px = float(np.median(px["blur_ramp_px"]))
    res["blur_ramp_px"] = blur_px
    L.append(f"blur: 10-90 % rise of the straight lower edge of the upper support {blur_px:.1f} px (median of "
             f"{len(px['blur_ramp_px'])} columns, {min(px['blur_ramp_px']):.1f}-{max(px['blur_ramp_px']):.1f}) "
             f"= {blur_px / S:.3f} mm")
    for key in ("top", "bottom"):
        e = np.array(px[f"supports_{key}"])
        gap = e[:, 2] - e[:, 1]
        res[f"support_gap_{key}_px"] = float(np.median(gap))
        L.append(f"{key} image: distance between the edges of the two supports {np.median(gap):.1f} px "
                 f"({gap.min():.1f}-{gap.max():.1f} over {len(gap)} columns) = {np.median(gap) / S:.2f} mm")
    # unit spacing
    for key in ("top", "bottom"):
        d = clean_dots(px[f"dots_{key}"])
        xs = np.array([c[0] for c in d])
        res[f"dots_{key}"] = xs.tolist()
        diam = [2 * np.sqrt(c[2] / np.pi) / S for c in d]
        L.append(f"{key} image: copper tops seen whole at x = " + ", ".join(f"{x:.1f}" for x in xs)
                 + " px (equivalent diameters " + ", ".join(f"{v:.2f}" for v in diam) + " mm; the cylinders are "
                 "3.175 mm, SI p. 1)")
    sp_top = (res["dots_top"][-1] - res["dots_top"][0]) / 2 / S       # two units apart (the middle top is covered)
    sp_bot = (res["dots_bottom"][-1] - res["dots_bottom"][0]) / S
    res["spacing_fig1d_mm"] = [sp_top, sp_bot]
    L.append(f"unit spacing, Fig. 1D: {sp_top:.2f} mm (top image, two units: the copper top between them is partly "
             f"covered by the label x) and {sp_bot:.2f} mm (bottom image)")
    bar1a, nrows = px["fig1a_bar_px"]
    dots1a = np.array([c[0] for c in px["fig1a_dots"]])
    gaps = np.diff(dots1a)
    inner = dots1a[1:-1]                      # the first and last blobs touch the ends of the photograph
    a1a_px = (inner[-1] - inner[0]) / (len(inner) - 1)
    res["fig1a"] = dict(bar_px=bar1a, spacing_px=a1a_px, n=len(inner), spacing_mm=a1a_px * 5.0 / bar1a,
                        spacing_mm_bar_pm1=[a1a_px * 5.0 / (bar1a + 1), a1a_px * 5.0 / (bar1a - 1)])
    L.append(f"Fig. 1A: scale bar {bar1a:.1f} px for 5 mm (median of {nrows} rows); {len(inner)} copper tops, mean "
             f"spacing {a1a_px:.2f} px (single gaps {np.min(gaps[1:-1]):.1f}-{np.max(gaps[1:-1]):.1f}): "
             f"{a1a_px * 5.0 / bar1a:.2f} mm ({a1a_px * 5.0 / (bar1a + 1):.2f}-{a1a_px * 5.0 / (bar1a - 1):.2f} mm "
             f"for the bar +-1 px)")
    # travel of the masses between the two images, against the posts of their own supports
    trav = {}
    for key in ("top", "bottom"):
        p = px[f"posts_{key}"]
        for xd in res[f"dots_{key}"]:
            up = min(p["upper"], key=lambda v: abs(v - xd))
            lo = min(p["lower"], key=lambda v: abs(v - xd))
            if abs(up - xd) < 100 and abs(lo - xd) < 100:
                trav.setdefault(key, []).append((xd, 0.5 * (up + lo), xd - 0.5 * (up + lo), up - lo))
    res["offsets"] = trav
    for key, rows in trav.items():
        for xd, xp, off, lean in rows:
            L.append(f"{key} image: copper top at {xd:.1f} px, middle of its two posts at {xp:.1f} px: offset "
                     f"{off:+.1f} px = {off / S:+.2f} mm (upper post minus lower post {lean:+.1f} px)")
    if "top" in trav and "bottom" in trav:
        t_off = [r[2] for r in trav["top"]]
        b_off = [r[2] for r in trav["bottom"]]
        travel = [(t - b) / S for t in t_off for b in b_off]
        res["travel_mm"] = travel
        L.append("travel of a mass between the two states (top-image offset minus bottom-image offset): "
                 + ", ".join(f"{v:.2f}" for v in travel) + " mm")
    if "hub_heights_px" in px:
        hh = np.array([v for vals in px["hub_heights_px"].values() for v in vals])
        res["hub_height_mm"] = [float(np.median(hh) / S), float(hh.min() / S), float(hh.max() / S)]
        L.append(f"block that holds the mass, height along d (columns 20-30 px beside the copper top, "
                 f"{len(px['hub_heights_px'])} blocks): median {np.median(hh):.1f} px ({hh.min():.1f}-{hh.max():.1f}) = "
                 f"{np.median(hh) / S:.2f} mm")
        h = np.median(hh) / S
        L.append(f"geometry: d0 - h = 19.0 - {h:.2f} = {19.0 - h:.2f} mm against 2 L cos(theta0) = "
                 f"{2 * 7.0 * np.cos(np.radians(15.0)):.2f} mm (L = 7 mm, 15 deg): the beams end in stubs of about "
                 f"{(19.0 - h - 2 * 7.0 * np.cos(np.radians(15.0))) / 4:.2f} mm at each of their four ends; no tilt closes "
                 f"it with L = 7 mm (2 L = 14.0 mm)")
    # beams
    res["beams"] = {}
    for name, b in px["beams"].items():
        if "root to root" in name:
            pts = np.array(b["points"])
            a, z = slender_part(b)
            P = pts[a:z + 1]
            # arc of a quintic x(y) through the centre line (the row-by-row ridge jitters by a fraction of a pixel)
            yy = np.linspace(P[0, 1], P[-1, 1], 400)
            ym = P[:, 1].mean()
            xx = np.polyval(np.polyfit(P[:, 1] - ym, P[:, 0], 5), yy - ym)
            seg = np.hypot(np.diff(xx), np.diff(yy))
            dx, dy = P[-1, 0] - P[0, 0], P[-1, 1] - P[0, 1]
            res["beams"][name] = dict(arc_mm=float(seg.sum() / S), dx_mm=float(dx / S), dy_mm=float(dy / S),
                                      chord_mm=float(np.hypot(dx, dy) / S), rows=[float(P[0, 1]), float(P[-1, 1])])
            L.append(f"{name}: slender part rows {P[0, 1]:.0f}-{P[-1, 1]:.0f}; arc {seg.sum() / S:.2f} mm, chord "
                     f"{np.hypot(dx, dy) / S:.2f} mm, horizontal offset {dx / S:.2f} mm, vertical {dy / S:.2f} mm")
            continue
        pr = b["profiles"]
        f = np.array([q["fwhm"] for q in pr])
        m = np.array([q["mirrored"] for q in pr])
        rs = np.array([q["ramp_sharp"] for q in pr])
        rf = np.array([q["ramp_soft"] for q in pr])
        res["beams"][name] = dict(fwhm_px=float(np.median(f)), mirrored_px=float(np.median(m)),
                                  ramp_sharp_px=float(np.median(rs)), ramp_soft_px=float(np.median(rf)), n=len(pr))
        L.append(f"{name}: {len(pr)} profiles; FWHM {np.median(f):.1f} px ({np.percentile(f, 10):.1f}-"
                 f"{np.percentile(f, 90):.1f}) = {np.median(f) / S:.3f} mm; twice the ridge-to-sharp-edge distance "
                 f"{np.median(m):.1f} px ({np.percentile(m, 10):.1f}-{np.percentile(m, 90):.1f}) = "
                 f"{np.median(m) / S:.3f} mm; 10-90 % ramps: sharp side {np.median(rs):.1f}, other side "
                 f"{np.median(rf):.1f} px")
    W = [v for v in res["beams"].values() if "fwhm_px" in v]
    fw = np.array([v["fwhm_px"] for v in W]) / S
    mi = np.array([v["mirrored_px"] for v in W]) / S
    rs = np.array([v["ramp_sharp_px"] for v in W])
    res["thickness"] = dict(fwhm_mm=fw.tolist(), mirrored_mm=mi.tolist(), ramp_sharp_px=rs.tolist())
    L.append(f"beams ({len(W)}): FWHM {fw.min():.3f}-{fw.max():.3f} mm (median {np.median(fw):.3f}); twice the "
             f"ridge-to-sharp-edge distance {mi.min():.3f}-{mi.max():.3f} mm (median {np.median(mi):.3f}); sharp-side "
             f"ramps {rs.min():.1f}-{rs.max():.1f} px against the blur of a straight edge {blur_px:.1f} px; design "
             f"L/18 = {7 / 18:.3f} mm = {7 / 18 * S:.1f} px")
    if not quiet:
        print("\n".join(L))
    return res


def estimates(res):
    """Low, best, high of the inputs the paper does not give (SETUP.md, "Estimated inputs"), from the readings.

    t: low = the stated L/t = 18 with L = 7 mm; high = the narrowest beam's FWHM, an upper bound; no best value: the
    photograph cannot fix the thickness inside this range (see readings()). L: stated 7 mm; range = spread of the
    photographed slender parts. a: Fig. 1A with the bar +-1 px; high = Fig. 1D. The others come from the text (depth:
    connector thickness and cylinder length; theta0: the drawing of Fig. S3A; d0: stated, +-0.2 mm for the printing;
    plane stress or strain: limits of the depth-to-thickness ratio).
    """
    th = res["thickness"]
    arcs = sorted(v["arc_mm"] for k, v in res["beams"].items() if "arc_mm" in v and v["arc_mm"] > 5.0)
    f1a = res["fig1a"]
    return {
        "t": (round(7.0 / 18.0, 3), None, round(float(min(th["fwhm_mm"])), 2)),
        "depth": (5.17, 5.4, 5.4),
        "theta0_deg": (14.0, 15.0, 16.0),
        "L": (round(arcs[0], 1), 7.0, round(arcs[-1], 1)),
        "d0": (18.8, 19.0, 19.2),
        "strain": ("plane-stress", "plane-strain", "plane-strain"),
        "spacing": (round(float(f1a["spacing_mm_bar_pm1"][0]), 1), round(float(f1a["spacing_mm"]), 1),
                    round(float(np.mean(res["spacing_fig1d_mm"])), 2)),
    }


def readings(res):
    """Thickness readings that are reported but are not estimates.

    Twice the distance from the brightness ridge to the half-maximum point of the sharper side would be the width of
    the top face only if the ridge were the centre line of that face. The photograph is a top view through 5.4 mm of
    translucent depth (a wall leaning by 4 deg adds 5.4 tan 4 deg = 0.38 mm to the apparent width) under unknown
    lighting, so that is not guaranteed; the full widths at half maximum (0.69-0.99 mm) bound the thickness from
    above, against a blur of 0.30 mm and a design thickness of 0.389 mm.
    """
    th = res["thickness"]
    m, f = np.array(th["mirrored_mm"]), np.array(th["fwhm_mm"])
    return {"t_sharp_edge_mm": (float(m.min()), float(np.median(m)), float(m.max())),
            "t_fwhm_mm": (float(f.min()), float(np.median(f)), float(f.max())),
            "blur_mm": float(res["blur_ramp_px"] / res["px_per_mm"]["mean"]),
            "px_per_mm": float(res["px_per_mm"]["mean"])}


def load_summary():
    return summary(json.loads(PIXELS_FILE.read_text()), quiet=True)


def load_estimates():
    return estimates(load_summary())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", help="render of page 2 of the paper at 600 dpi")
    args = ap.parse_args()
    if args.page:
        px = measure(args.page)
        PIXELS_FILE.parent.mkdir(exist_ok=True)
        PIXELS_FILE.write_text(json.dumps(px, indent=1))
    else:
        px = json.loads(PIXELS_FILE.read_text())
    res = summary(px)
    print("\nestimates (low, best, high; no best for t):")
    for k, v in estimates(res).items():
        print(f"   {k}: {v}")
    r = readings(res)
    print(f"thickness readings, not estimates (min, median, max): sharp-edge widths "
          f"{', '.join(f'{v:.3f}' for v in r['t_sharp_edge_mm'])} mm; full widths at half maximum "
          f"{', '.join(f'{v:.3f}' for v in r['t_fwhm_mm'])} mm; blur {r['blur_mm']:.2f} mm")


if __name__ == "__main__":
    sys.exit(main())
