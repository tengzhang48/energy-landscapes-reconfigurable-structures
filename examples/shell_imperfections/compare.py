"""Comparisons of the stored results with Lee et al. 2016, under tolerances that were fixed before the
first comparison: every line gives our value, the reference, the difference, the tolerance with its
basis, and the status (within / outside). Writes results/comparisons.txt and results/b1_table.txt.
``run.py`` recomputes the underlying cases and uses the same reading rules and tolerances.

    PYTHONPATH=src python examples/shell_imperfections/compare.py
    PYTHONPATH=src python examples/shell_imperfections/compare.py --out DIR   # leave results/ as it is
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
LAMS = (1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0)


def load_kd(path):
    """Rows of a knockdown file: deltā, kappa (largest p), w̄ there, kappa_first, w̄_first, n_max, ..."""
    return np.loadtxt(path, comments="#", ndmin=2)


def r_read(dbar):
    return 0.005 if dbar < 0.5 else 0.002


# the tolerances T1 to T4 (T3: the rms against the experiments may exceed that of Lee's FEM line by
# at most T3_MARGIN)
def tol_t1(ref, dbar):
    return 0.014 * ref + r_read(dbar)


def tol_t2(ref):
    return 0.014 * ref + 0.002


T3_MARGIN = 0.005


def tol_t4(ref):
    return 0.014 * ref + 0.003


def lee_at(d_lee, k_lee, x, max_gap=0.02):
    """Lee's read curve at deltā = x, or nan where the read curve has no column within max_gap."""
    if len(d_lee) == 0 or np.min(np.abs(d_lee - x)) > max_gap:
        return np.nan
    return float(np.interp(x, d_lee, k_lee))


def line(name, ours, ref, tol, basis):
    d = ours - ref
    st = "within" if abs(d) <= tol else "OUTSIDE"
    return (f"{name}: ours {ours:.4f}, Lee {ref:.4f}, diff {d:+.4f} ({100 * d / ref:+.2f} %), "
            f"tol {tol:.4f} ({basis}), {st}"), abs(d) <= tol


def b1_table(out_dir=RES):
    """Check B1 from the stored barrier files only (no computation): for every pressure, the direct
    barrier and the difference branch integral - direct barrier, absolute (E t^3 = model units x eta^2)
    and relative, for each stored run (branch step 0.004; step 0.001; step 0.001 with residual 3e-11)."""
    eta2 = 100.0 ** 2
    runs = [("", "step 0.004"), ("_ds001", "step 0.001"), ("_ds001_tol", "step 0.001, tol 3e-11")]
    lines = ["# B1: branch integral of V dp minus the direct barrier G(saddle) - G(prebuckled), from the stored",
             "# barrier files (no new runs). Energies in E t^3. Tolerance (fixed before the runs): 1 % relative.",
             "# deltā  p/p_max  p/p_c  barrier  | for each run: integral - barrier (E t^3), relative"]
    for d in (0.03, 0.1, 0.3, 1.0):
        base = RES / f"barrier_dbar{d:g}.txt"
        if not base.exists():
            continue
        R0 = np.loadtxt(base, comments="#", ndmin=2)
        cols = []
        for tag, name in runs:
            f = RES / f"barrier_dbar{d:g}{tag}.txt"
            cols.append((name, np.loadtxt(f, comments="#", ndmin=2) if f.exists() else None))
        lines.append(f"## deltā = {d:g}; runs: " + ", ".join(n for n, R in cols if R is not None))
        for i, r in enumerate(R0):
            if not np.isfinite(r[4]):
                continue
            parts = [f"{d:<5g} {r[0]:7.3f} {r[1]:.5f} {r[4] * eta2:.4e}"]
            for name, R in cols:
                if R is None:
                    continue
                a = (R[i, 5] - R[i, 4]) * eta2
                parts.append(f"| {a:+.3e} {a / (R[i, 4] * eta2):+.2e}{'' if abs(a) <= 0.01 * R[i, 4] * eta2 else ' OUTSIDE'}")
            lines.append(" ".join(parts))
    (out_dir / "b1_table.txt").write_text("\n".join(lines) + "\n")
    return lines


def main(out_dir=RES):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    L = np.load(RES / "lee_data.npz")
    out, n_in, n_all = [], 0, 0

    # T1a: Gaussian knockdown against Fig. 6a
    out.append("## T1a Gaussian dimple, eta = 100, against Fig. 6a (ODE and FEM lines read together); "
               "tol = 0.014 kappa + r, r = 0.005 (deltā < 0.5) / 0.002")
    worst = {}
    for lam in LAMS:
        f = RES / f"knockdown_gauss_eta100_lam{lam:g}.txt"
        if not f.exists():
            continue
        rows = load_kd(f)
        dl, kl = L[f"fig6a_dbar_{lam:g}"], L[f"fig6a_kappa_{lam:g}"]
        for r in rows:
            ref = lee_at(dl, kl, r[0])
            if not np.isfinite(ref):
                out.append(f"lambda {lam:g} deltā {r[0]:.2f}: ours {r[1]:.4f}, no read Lee value here (crossing zone)")
                continue
            s, ok = line(f"lambda {lam:g} deltā {r[0]:.2f}", r[1], ref, tol_t1(ref, r[0]), "T1")
            out.append(s + ("" if r[1] == r[3] else f" [first maximum {r[3]:.4f} at w̄ {r[4]:.2f}; largest at w̄ {r[2]:.2f}]"))
            n_in += ok
            n_all += 1
            worst[lam] = max(worst.get(lam, 0.0), abs(r[1] - ref) / ref)
    out.append("largest |diff|/kappa per lambda: " + ", ".join(f"{k:g}: {100 * v:.2f} %" for k, v in worst.items()))

    # T1b: Fig. 5b maxima
    out.append("## T1b Fig. 5 shell (beta0 = 8.83 deg), maxima of Fig. 5b; same tolerance")
    f5 = load_kd(RES / "knockdown_fig5.txt")
    for d in (0.03, 0.1, 0.3, 1.0):
        r = f5[np.isclose(f5[:, 0], d)][0]
        ref = float(L[f"fig5b_pmax_{d:g}"][0])
        s, ok = line(f"deltā {d:g} p_max/p_c", r[1], ref, tol_t1(ref, d), "T1")
        out.append(s)
        n_in += ok
        n_all += 1

    # T2: plateau levels
    out.append("## T2 plateau level against Fig. 7a markers (lambda = 5: the 0.15 printed in Sec. 8.2); "
               "tol = 0.014 kappa + 0.002; ours = kappa at deltā = 3 and mean over our plateau points")
    lam7, kap7 = L["fig7a_lambda"], L["fig7a_kappa"]
    for lam in LAMS:
        f = RES / f"knockdown_gauss_eta100_lam{lam:g}.txt"
        if not f.exists():
            continue
        rows = load_kd(f)
        ref = 0.15 if lam == 5.0 else float(kap7[np.isclose(lam7, lam)][0])
        k3 = rows[np.isclose(rows[:, 0], 3.0), 1][0]
        slope = np.gradient(rows[:, 1], rows[:, 0])
        plat = rows[np.abs(slope) < 0.01, 1]
        s, ok = line(f"lambda {lam:g} plateau (kappa at deltā = 3)", k3, ref, tol_t2(ref), "T2")
        out.append(s + (f"; mean over {len(plat)} plateau points {plat.mean():.4f}" if len(plat) else "; no plateau points"))
        n_in += ok
        n_all += 1

    # collapse in lambda (eta = 200 against eta = 100), reported without a verdict (no tolerance set)
    f200 = RES / "knockdown_gauss_eta200_lam2.5.txt"
    if f200.exists():
        a, b = load_kd(f200), load_kd(RES / "knockdown_gauss_eta100_lam2.5.txt")
        diffs = [(x[0], x[1], y[1]) for x in a for y in b if np.isclose(x[0], y[0])]
        out.append("## lambda collapse, lambda = 2.5: eta = 200 against eta = 100 (difference reported, no verdict): "
                   + ", ".join(f"deltā {d:g}: {100 * (k2 - k1) / k1:+.2f} %" for d, k2, k1 in diffs))

    # T3: experiments
    out.append("## T3 experiments of Fig. 4 (points with deltā >= 0.1): rms of kappa_exp - kappa_model; "
               "tol = rms about Lee's FEM line + 0.005")
    for t in (585, 975, 1170):
        f = RES / f"knockdown_mold{t}.txt"
        if not f.exists():
            out.append(f"mold {t}: not computed")
            continue
        rows = load_kd(f)
        de, ke = L[f"fig4_exp_dbar_{t}"], L[f"fig4_exp_kappa_{t}"]
        dF, kF = L[f"fig4_fem_dbar_{t}"], L[f"fig4_fem_kappa_{t}"]
        o = np.argsort(dF)
        dF, kF = dF[o], kF[o]
        # only points where Lee's FEM line was actually read (a read column within 0.02 in deltā);
        # the yellow and red lines run within a few px of each other and through markers, so parts
        # of them could not be read (gaps listed below)
        read = np.array([np.min(np.abs(dF - x)) <= 0.02 for x in de])
        m = (de >= 0.1) & (de <= rows[-1, 0]) & read
        gaps = np.nonzero(np.diff(dF) > 0.03)[0]
        out.append(f"mold {t}: Lee FEM line read over deltā {dF.min():.2f}-{dF.max():.2f}, gaps "
                   + ", ".join(f"{dF[g]:.2f}-{dF[g + 1]:.2f}" for g in gaps)
                   + f"; {int(np.sum((de >= 0.1) & ~read))} points in gaps left out")
        ours = np.interp(de[m], rows[:, 0], rows[:, 1])
        lee = np.interp(de[m], dF, kF)
        rms_o = float(np.sqrt(np.mean((ke[m] - ours) ** 2)))
        rms_l = float(np.sqrt(np.mean((ke[m] - lee) ** 2)))
        bias_o = float(np.mean(ours - ke[m]))
        st = "within" if rms_o <= rms_l + T3_MARGIN else "OUTSIDE"
        out.append(f"mold {t}: {int(m.sum())} points; rms(exp - ours) {rms_o:.4f} (mean ours - exp {bias_o:+.4f}); "
                   f"rms(exp - Lee FEM) {rms_l:.4f}; tol {rms_l + T3_MARGIN:.4f} (T3), {st}")
        n_in += st == "within"
        n_all += 1
        cmp = []
        for x in (0.2, 0.5, 1.0, 1.5, 2.0, 2.5):
            ko = float(np.interp(x, rows[:, 0], rows[:, 1]))
            kl = lee_at(dF, kF, x, max_gap=0.05)
            cmp.append(f"{x:g}: {ko:.3f} vs {kl:.3f} ({100 * (ko - kl) / kl:+.1f} %)")
        out.append(f"   ours vs Lee's FEM line (not like for like: shape fixed at delta = 207 um), deltā "
                   + "; ".join(cmp))

    # T4: descending branches of Fig. 5b
    out.append("## T4 Fig. 5b branches past the maximum: p̄ at w̄ = 2, 4, 6, 8; tol = 0.014 p̄ + 0.003")
    for d in (0.03, 0.1, 0.3, 1.0):
        f = RES / f"branch_fig5_dbar{d:g}.npz"          # branches to w̄ = 10.5 (branches.py)
        if not f.exists():
            out.append(f"deltā {d:g}: branch not computed")
            continue
        B = np.load(f)
        wb, pb = B["branch_wbar"], B["branch_p"]
        k = int(np.argmax(pb))
        wd, pdsc = wb[k:], pb[k:]
        wl, pl = L[f"fig5b_w_{d:g}"], L[f"fig5b_p_{d:g}"]
        for w in (2.0, 4.0, 6.0, 8.0):
            if w > wd.max() or w > wl.max() or w < wl.min():
                out.append(f"deltā {d:g} w̄ {w:g}: outside the computed or read range")
                continue
            o = np.argsort(wd)
            ours = float(np.interp(w, wd[o], pdsc[o]))
            ref = float(np.interp(w, wl, pl))
            s, ok = line(f"deltā {d:g} p̄ at w̄ = {w:g}", ours, ref, tol_t4(ref), "T4")
            out.append(s)
            n_in += ok
            n_all += 1
    # barrier checks B1, B3, B4 (B2 in the probe file when it exists)
    out.append("## barrier checks: B1 branch integral vs direct difference (1 %), B3 index 0/1, "
               "B4 local exponent from the three pressures nearest the fold (1.5 +/- 0.05)")
    for d in (0.03, 0.1, 0.3, 1.0):
        for tag in ("", "_ds001"):
            f = RES / f"barrier_dbar{d:g}{tag}.txt"
            if not f.exists():
                continue
            R = np.loadtxt(f, comments="#", ndmin=2)
            R = R[np.isfinite(R[:, 4])]
            pm = float([l.split("p_max/p_c = ")[1].split()[0] for l in f.read_text().splitlines()
                        if "p_max/p_c =" in l][0])
            rel = (R[:, 5] - R[:, 4]) / R[:, 4]
            b1 = ", ".join(f"{fr:g}: {v:+.1e}{'' if abs(v) <= 0.01 else ' OUTSIDE'}" for fr, v in zip(R[:, 0], rel))
            b3 = int(np.sum((R[:, 6] == 0) & (R[:, 7] == 1)))
            near = R[R[:, 0] >= 0.99]
            if len(near) >= 3:
                expo = np.polyfit(np.log(pm - near[:, 1]), np.log(near[:, 4]), 1)[0]
                b4 = f"exponent {expo:.4f} ({'within' if abs(expo - 1.5) <= 0.05 else 'OUTSIDE'})"
            else:
                b4 = "fewer than three pressures near the fold"
            out.append(f"deltā {d:g}{tag}: B1 {b1}; B3 {b3} of {len(R)} pairs with index 0/1; B4 {b4}")
    out.append(f"## total: {n_in} of {n_all} comparisons within their tolerance")
    (out_dir / "comparisons.txt").write_text("\n".join(out) + "\n")
    out += [""] + b1_table(out_dir)
    print("\n".join(out))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=RES, help="where to write the two text files (default: results/)")
    main(ap.parse_args().out)
