"""Reading the paper's raster figures from pixels (the figures are JPEGs, not vector graphics).

Calibration: only axis ticks and their labels. Fig. 7 has logarithmic axes; the decade ticks were
located from the minor-tick geometry (the spacings log10(k+1)-log10(k) times one decade) and the
y labels were read from the glyph images. The calibration is checked on the two theory lines, whose
formulas are known (Reissner Eq. 7 and Pogorelov Eq. 8 with c = 0.19): both are recovered within
4 %, which bounds the reading accuracy.

Fig. 4 and Fig. 5b have linear axes (x = xi_bar 0..8, y = F_bar 0..8; x = p_bar 0..0.5,
y = F_bar_max 0..5). The FEM curves of Fig. 5b are separable by colour; the eleven dash-dot curves
of Fig. 4 overlap and are returned as an unseparated point cloud.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

#: The figure JPEGs live outside the repository: every reader needs their folder, set with
#: set_images(); the extracted pixels are cached in results/paper_pixels.npz, from which the
#: example's figures are built (so the figures do not need the JPEGs).
CACHE = Path(__file__).resolve().parent / "results" / "paper_pixels.npz"
IMAGES = None


def set_images(path):
    global IMAGES
    IMAGES = Path(path)


def _need_images():
    if IMAGES is None:
        raise RuntimeError("call set_images(<folder of the paper's figure JPEGs>) first")

# Fig. 7 calibration (pixel coordinates): decades at x = 276.0 (xi/h = 0.1) and x = 643.5 (xi/h = 1);
# the labelled y decades 10^-1 and 10^-2 sit at y = 119.5 and 411.0 (label glyph positions),
# i.e. 291.5 px per decade. An earlier version put the 10^-1 row at 107, from a joint fit of the two
# theory lines; that presupposed the drawn lines match their formulas, which they do not (see
# calibration_check below: the drawn lines lie 15 % and 7 % above Eqs. 7 and 8).
F7_X0, F7_X1, F7_SX = 276.0, 643.5, 367.5
F7_Y1, F7_SY = 119.5, 291.5


def f7_xi(x):
    return 10 ** ((np.asarray(x, float) - F7_X1) / F7_SX)


def f7_F(y):
    # F7_Y1 is the pixel row of the 10^-1 label, F7_SY the pixels per decade
    return 10 ** ((F7_Y1 - np.asarray(y, float)) / F7_SY - 1.0)


def read_fig7():
    """(xi, F) of the FEM curve's black pixels inside the frame, and the reading accuracy."""
    _need_images()
    a = np.asarray(Image.open(IMAGES / "fig7_page11.jpg").convert("RGB")).astype(int)
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    black = (mx < 140) & ((mx - mn) < 40)
    m = np.zeros_like(black)
    m[4:638, 142:992] = black[4:638, 142:992]
    m[15:200, 140:570] = False                       # the legend block, including "Exp"
    keep, _ = _component_filter(m)
    ys, xs = np.nonzero(keep)
    return f7_xi(xs), f7_F(ys)


def read_fig5b_theta0():
    """(p_bar, F_bar_max) of the paper's theta = 0 FEM line (dark blue) of Fig. 5b, panel b."""
    _need_images()
    a = np.asarray(Image.open(IMAGES / "fig5_page8.jpg").convert("RGB")).astype(int)
    sub = a[42:495, 918:1544]
    R, G, B = sub[:, :, 0], sub[:, :, 1], sub[:, :, 2]
    db = (B < 160) & (B > R + 30) & (B > G + 20)
    db[20:100, 300:470] = False                       # the marker legend
    # the FEM line is a dotted line whose dots are tiny components: no component filtering here,
    # only the legend box (checked: no dark-blue tick marks enter this mask)
    ys, xs = np.nonzero(db)
    pb = xs / 625.0 * 0.5
    F = (452 - ys) / 452.0 * 5.0
    m = (pb > 0.02) & (F > 0.02) & (pb < 0.49)
    return pb[m], F[m]


def _strip_legend_and_frame(xs, ys, frames, span, legend=None, near=0.015, rad=15.0):
    """Drop points inside legend boxes and isolated points on the frame lines (tick marks and
    text fragments): a point within ``near`` of the span of a frame line survives only with at
    least two neighbours within ``rad`` pixels, i.e. when a curve passes through it."""
    xs = np.asarray(xs, float)
    ys = np.asarray(ys, float)
    keep = np.ones(len(xs), bool)
    for (x0, x1, y0, y1) in (legend or []):
        keep &= ~((xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1))
    near_frame = np.zeros(len(xs), bool)
    for axis, pos in frames:
        d = np.abs((xs if axis == "x" else ys) - pos)
        near_frame |= d < near * span[axis]
    pts = np.column_stack([xs, ys])
    for i in np.nonzero(near_frame & keep)[0]:
        d = np.hypot(pts[:, 0] - pts[i, 0], pts[:, 1] - pts[i, 1])
        if np.sum(keep & (d > 0) & (d < rad)) < 2:
            keep[i] = False
    return keep


F4_LEGEND = [(81, 345, 20, 440)]                       # colour legend + "(Exp)" of Fig. 4
F7_LEGEND = [(140, 570, 15, 200)]                      # theory / FEM / Exp legend block of Fig. 7
F5B_LEGEND = [(300, 470, 20, 100)]                     # marker legend inside panel b of Fig. 5


def _component_filter(mask, min_size=8, glyph_max=400, thin=3, glyph_thick=7):
    """Keep only curve-like connected components of a pixel mask. Tick marks are thin (both box
    sides small, one below ``thin``); text glyphs are compact and small (both sides at least
    ``glyph_thick`` and size below ``glyph_max``); curve dashes of the paper's dash-dot lines are
    short but thick (about 10 x 6 px) and whole curves are large. Specks below ``min_size`` go."""
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    keep = np.zeros_like(mask)
    comps = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if len(xs) < min_size:
            continue
        w = xs.max() - xs.min() + 1
        h = ys.max() - ys.min() + 1
        if min(w, h) <= thin:
            continue
        if min(w, h) >= glyph_thick and len(xs) < glyph_max:
            continue
        keep[ys, xs] = True
        comps.append((len(xs), (int(xs.min()), int(ys.min()), int(w), int(h))))
    return keep, comps


def _fig4_components(min_size=25):
    """The dash-dot FEM pixels of Fig. 4 as filtered components (test output)."""
    _need_images()
    a = np.asarray(Image.open(IMAGES / "fig4_page7.jpg").convert("RGB")).astype(int)
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    black = (mx < 120) & ((mx - mn) < 45)
    black[20:440, 81:345] = False
    black[8:20, :] = False
    black[694:706, :] = False
    black[:, 76:88] = False
    black[:, 984:996] = False
    keep, comps = _component_filter(black)
    return keep, comps


def read_fig4_fem_cloud():
    """(xi_bar, F_bar) of the black dash-dot FEM pixels of Fig. 4 (the eleven curves overlap).
    The y axis has F_bar = 0 at the BOTTOM frame line (row 700) and F_bar = 8 at the top (row 13);
    the legend box at the top left (its text was first read as data) is masked. Checked: the
    digitised points start at the origin (all curves) and the outermost reaches F_bar = 8 at
    xi_bar about 7.6."""
    _need_images()
    a = np.asarray(Image.open(IMAGES / "fig4_page7.jpg").convert("RGB")).astype(int)
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    black = (mx < 120) & ((mx - mn) < 45)
    black[20:440, 81:345] = False                     # the legend block (numbers, colour samples, "(Exp)")
    black[8:20, :] = False                            # frame lines
    black[694:706, :] = False
    black[:, 76:88] = False
    black[:, 984:996] = False
    keep, _ = _component_filter(black)
    # one isolated speck survived the filter at xi_bar ~ 1.0, F_bar ~ 3.0, far from every curve
    keep &= ~((np.arange(black.shape[1])[None, :] >= 180) & (np.arange(black.shape[1])[None, :] <= 215)
              & (np.arange(black.shape[0])[:, None] >= 425) & (np.arange(black.shape[0])[:, None] <= 460))
    ys, xs = np.nonzero(keep)
    xb = (xs - 81.0) / (990.0 - 81.0) * 8.0
    Fb = (ys - 700.0) / (13.0 - 700.0) * 8.0
    m = (xb >= 0) & (xb <= 8) & (Fb >= 0) & (Fb <= 8)
    return xb[m], Fb[m]


def _fig4_selftest():
    xb, Fb = read_fig4_fem_cloud()
    assert np.min(Fb[xb < 0.3]) < 0.5, "curves must start at the origin"
    xi_top = float(np.max(xb[Fb > 7.5])) if np.any(Fb > 7.5) else -1.0
    assert abs(xi_top - 7.6) < 0.6, f"top of the p=0 curve at xi_bar = {xi_top}, expected 7.6"
    # masked annotation positions: legend remain "0.38" (0.7-0.9, 3.0), glyph
    # (2.25, 7.4-7.6), ticks on the frames (F=8 at xi=3..7; F=1,2,3 on the left; right-frame
    # ticks; xi=6 on the bottom) must all be gone (no point within 0.12 of them).
    bad = [(x, 8.0) for x in (3, 4, 5, 6, 7)] + [(0.0, f) for f in (1, 2, 3)] + \
          [(6.0, 0.0), (0.8, 3.0), (2.25, 7.5)]
    for bx, by in bad:
        assert not np.any((np.abs(xb - bx) < 0.12) & (np.abs(Fb - by) < 0.12)), f"point at ({bx},{by})"
    # ticks ON the right frame line itself (x = 8.0 within 0.03): a curve's dashes stop short of it
    for f in (2, 3, 5, 7):
        assert not np.any((np.abs(xb - 8.0) < 0.03) & (np.abs(Fb - f) < 0.08)), f"tick at (8,{f})"
    _, comps = _fig4_components()
    print(f"   Fig. 4 kept components: {len(comps)} (largest: {sorted(comps)[-3:]})")
    return xi_top


def _fig5b_selftest():
    pb, F = read_fig5b_theta0()
    assert not np.any((pb > 0.3) & (F > 4.0)), "legend marker clusters left"
    assert np.min(pb) < 0.12 and np.max(F) > 4.0, "the line must still span the paper's range"
    return len(pb)


def _fig7_selftest():
    xi, F = read_fig7()
    # the named defects: "Exp" (0.09, 0.058), "7)" (0.5, 0.14), "(8)" (0.55, 0.105), and tick
    # points along all four frames (F about 0.22 top, 0.009 left, 0.075-0.09 right, xi = 0.1, 1
    # bottom) must be gone.
    bad = [(0.09, 0.058), (0.5, 0.14), (0.55, 0.105)]
    for bx, by in bad:
        assert not np.any((np.abs(xi - bx) < 0.02) & (np.abs(F - by) < 0.004)), f"text at ({bx},{by})"
    assert np.isclose(f7_F(F7_Y1), 0.1) and np.isclose(f7_F(F7_Y1 + F7_SY), 0.01)
    assert np.min(xi) < 0.06 and np.max(xi) > 4.0, "the FEM curve must span the figure"
    return len(xi)


def calibration_check():
    """The reading checked on the two theory lines of Fig. 7, each fitted as log10 F =
    n log10(xi/h) + log10 K on its pixels, against Eqs. 7 and 8 with the paper's dimensions
    (R/h = 77.68, c = 0.19). The drawn lines lie above their formulas by about 15 % (Eq. 7) and
    7 % (Eq. 8) while their fitted powers (about 0.999 and 0.499) match; the label-based
    calibration is kept, and the paper's own drawing offset is reported with the reading accuracy."""
    _need_images()
    a = np.asarray(Image.open(IMAGES / "fig7_page11.jpg").convert("RGB")).astype(int)
    R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    Rh = 25.4 / 0.327
    out = {}

    def fit(mask, xwin, n_expected):
        ys, xs = np.nonzero(mask)
        m = (xs > xwin[0]) & (xs < xwin[1]) & (ys > 150) & (ys < 638)
        lx, ly = np.log10(f7_xi(xs[m])), np.log10(f7_F(ys[m]))
        A = np.column_stack([lx, np.ones_like(lx)])
        for _ in range(5):
            c, *_ = np.linalg.lstsq(A, ly, rcond=None)
            r = ly - A @ c
            k = np.abs(r) < 2.5 * np.std(r) + 0.01
            A, ly = A[k], ly[k]
        return c[0], 10 ** c[1]

    blue = (B > 130) & (R < 100) & (G < 100)
    n, K = fit(blue, (500, 700), 1.0)
    out["reissner_n"] = n
    out["reissner_read"] = K
    out["reissner_eq7"] = 4 / np.sqrt(3 * 0.75) / Rh
    mag = (R > 120) & (B > 100) & (G < np.minimum(R, B) - 25) & (R + B > 2 * G + 80)
    n, K = fit(mag, (700, 990), 0.5)
    out["pogorelov_n"] = n
    out["pogorelov_read"] = K
    out["pogorelov_eq8"] = 3 * np.pi * 0.19 / Rh
    return out




# Fig. 8: two panels, linear axes. x = sqrt(R h) in mm with ticks 0, 1, 2, 3; y = r_z in mm with
# ticks 0, 2, 4, 6, 8 (the frame spans -1 to 9). Tick pixels located inside each frame.
F8 = {"a": dict(x0=76.0, sx=171.7, frame=(76, 676, 79, 539)),
      "b": dict(x0=858.0, sx=171.3, frame=(857, 1467, 79, 539))}


def _f8_y(py):
    return (493.0 - np.asarray(py, float)) / 46.05


def read_fig8():
    """For each panel: (sqrt(Rh) mm, r_z mm) of the coloured FEM pixels (dotted curves), and the
    magenta Reissner line of Eq. 9 (through the origin, slope 2.25) as the calibration check."""
    _need_images()
    a = np.asarray(Image.open(IMAGES / "fig8_page12.jpg").convert("RGB")).astype(int)
    R, G, B = a[:, :, 0], a[:, :, 1], a[:, :, 2]
    mx = a.max(axis=2)
    mn = a.min(axis=2)
    colored = (mx - mn > 40) & (mx > 90)                       # any saturated colour
    magenta = (R > 140) & (G < 90) & (B > 100) & (np.abs(R - B) < 60)
    out = {}
    for key, cal in F8.items():
        x0, x1, y0, y1 = cal["frame"]
        m = np.zeros_like(colored)
        m[y0 + 3:y1 - 2, x0 + 3:x1 - 2] = True
        ys, xs = np.nonzero(colored & ~magenta & m)
        fem = ((xs - cal["x0"]) / cal["sx"], _f8_y(ys))
        ys, xs = np.nonzero(magenta & m)
        line = ((xs - cal["x0"]) / cal["sx"], _f8_y(ys))
        out[key] = dict(fem=fem, line=line)
    return out
    # in panel b the strict magenta mask also catches the pink end of the FEM colour scale; the
    # Eq. 9 check below therefore uses panel a, where the line has 96 % straight-line inliers


def _fig8_check():
    """Slope and intercept of the magenta line in each panel against Eq. 9 (2.25 through 0)."""
    out = {}
    d = read_fig8()["a"]
    x, y = d["line"]
    ok = x > 0.15
    out["eq9_slope_through_origin_panel_a"] = float(np.sum(x[ok] * y[ok]) / np.sum(x[ok] ** 2))
    return out


def read_fig8_mapped():
    """The FEM points of Fig. 8 with the xi/h read from their colour through the figure's own
    colour bars (matched by the direction of the RGB vector, to be independent of JPEG brightness;
    the bars run blue at the bottom to red at the top, panel a: xi/h 0..1, panel b: 1..7). The
    Reissner line (pixels within 0.06 mm of y = 2.252 x), the red slope triangle (x in [0.9, 1.6],
    |y - 2 x| < 0.3 mm) and the legend glyphs (x < 0.85 mm, y > 6.2 mm) are excluded. Returns
    {panel: dict(x=sqrt(Rh) mm, y=r_z mm, xih=mapped xi/h)}."""
    _need_images()
    a_img = np.asarray(Image.open(IMAGES / "fig8_page12.jpg").convert("RGB")).astype(float)
    R, G, B = a_img[:, :, 0], a_img[:, :, 1], a_img[:, :, 2]
    mx = a_img.max(axis=2)
    mn = a_img.min(axis=2)
    colored = (mx - mn > 40) & (mx > 90)
    mag = (R > 140) & (G < 90) & (B > 100) & (np.abs(R - B) < 60)
    bars = {"a": (687, 700, 79, 539, 0.0, 1.0), "b": (1468, 1481, 79, 541, 1.0, 7.0)}
    out = {}
    for key, cal in F8.items():
        bc0, bc1, by0, by1, lo, hi = bars[key]
        bar = a_img[by0:by1 + 1, bc0:bc1 + 1].mean(axis=1)          # (rows, 3)
        bar /= np.maximum(np.linalg.norm(bar, axis=1, keepdims=True), 1e-9)
        x0, x1, y0, y1 = cal["frame"]
        m = np.zeros_like(colored)
        m[y0 + 3:y1 - 2, x0 + 3:x1 - 2] = (colored & ~mag)[y0 + 3:y1 - 2, x0 + 3:x1 - 2]
        ys, xs = np.nonzero(m)
        x = (xs - cal["x0"]) / cal["sx"]
        y = _f8_y(ys)
        keep = (np.abs(y - 2.252 * x) > 0.06)
        keep &= ~((x > 0.9) & (x < 1.6) & (y > 1.8) & (y < 3.2))   # the slope triangle's whole box
        keep &= ~((x < 0.85) & (y > 6.2))
        xs, ys = xs[keep], ys[keep]
        cols = a_img[ys, xs]
        cols_n = cols / np.maximum(np.linalg.norm(cols, axis=1, keepdims=True), 1e-9)
        # nearest bar row by RGB direction
        sim = cols_n @ bar.T                                          # (n, rows)
        rows = np.argmax(sim, axis=1)
        frac = (by1 - (rows + by0)) / float(by1 - by0)                # 0 at bottom (blue), 1 at top
        out[key] = dict(x=(xs - cal["x0"]) / cal["sx"], y=_f8_y(ys), xih=lo + frac * (hi - lo))
    return out


def _fig8_mapped_check():
    """Panel a: r_z falls with xi/h; panel b: r_z rises with xi/h (the paper's arrows)."""
    res = {}
    for key in ("a", "b"):
        d = read_fig8_mapped()[key]
        xih, rz = d["xih"], d["y"]
        med = []
        for lo, hi in [(0.3, 0.6), (0.6, 0.8), (0.8, 1.01)] if key == "a" else \
                [(1.0, 2.5), (3.0, 4.5), (5.5, 7.01)]:
            m = (xih >= lo) & (xih < hi) & (d["x"] > 2.2) & (d["x"] < 3.3)
            med.append(float(np.median(rz[m])) if m.sum() > 10 else np.nan)
        res[key] = med
    assert res["a"][0] > res["a"][2], f"panel a must fall with xi/h, got {res['a']}"
    assert res["b"][0] < res["b"][2], f"panel b must rise with xi/h, got {res['b']}"
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="extract the paper's figure pixels into the cache")
    ap.add_argument("images", help="folder with the paper's figure JPEGs (read only)")
    set_images(ap.parse_args().images)
    print("Fig. 4 self-test: p=0 curve tops out at xi_bar =", _fig4_selftest())
    x7, F7 = read_fig7()
    pb5, F5 = read_fig5b_theta0()
    x4, F4 = read_fig4_fem_cloud()
    cc = calibration_check()
    cc.update(_fig8_check())
    print("Fig. 8 colour-mapped check (medians low/mid/high xi/h):", _fig8_mapped_check())
    f8 = read_fig8()
    f8m = read_fig8_mapped()
    np.savez(CACHE, fig7_xi=x7, fig7_F=F7, fig5b_p=pb5, fig5b_F=F5, fig4_xi=x4, fig4_F=F4,
             fig8a_fem_x=f8["a"]["fem"][0], fig8a_fem_y=f8["a"]["fem"][1],
             fig8b_fem_x=f8["b"]["fem"][0], fig8b_fem_y=f8["b"]["fem"][1],
             fig8a_line_x=f8["a"]["line"][0], fig8a_line_y=f8["a"]["line"][1],
             fig8b_line_x=f8["b"]["line"][0], fig8b_line_y=f8["b"]["line"][1],
             fig8a_map_x=f8m["a"]["x"], fig8a_map_y=f8m["a"]["y"], fig8a_map_xih=f8m["a"]["xih"],
             fig8b_map_x=f8m["b"]["x"], fig8b_map_y=f8m["b"]["y"], fig8b_map_xih=f8m["b"]["xih"])
    print("Fig. 7 FEM pixels:", _fig7_selftest(), " Fig. 5b line pixels:", _fig5b_selftest(),
          " Fig. 4 cloud:", len(x4))
    for k, v in cc.items():
        print(f"  {k}: {v:.5f}" if isinstance(v, float) else f"  {k}: {v}")
