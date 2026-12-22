"""Thresholds of the paper's design study (Figs. 6, 7, 9, C.1) and the sensitivity to l_A.

    python examples/three_bit_toggle/scans.py                     # all sections, about 20 min on one core
    python examples/three_bit_toggle/scans.py --sections lambda,sensitivity   # a subset; merged into scans.json

Each threshold is where a hysteresis ratio H = F_min / F_max (Eq. 16) of a
load path changes sign, found by bisection on one parameter. H < 0 means
that the pushed bit stays closed when released (bistable).

1. Onset of bistability of C (Section 2.5, step 1; Fig. 6): C3-symmetric
   structure, l_A = l_B = l_C and all spacing angles 138 deg; and, as the other
   limit, l_A = 19.5 mm, l_B = 22.5 mm, alpha_A = 114 deg. Also the largest U*
   along u*_C for l_C/s = 1.30.
2. Fig. 7: the signs of H_AB,A, H_BA,B and H_BA,A on the paper's grid
   (l_A, l_B = 18, 18.5, ..., 22.5 mm, l_A < l_B, l_C = 22.5 mm), cell by cell
   against the signs read from Fig. 7, and the three boundaries.
3. Section 2.6: the lambda where H_AB,A and H_BA,A change sign (C open), with
   the contact stiffness scaled with k_bit and kept fixed, against the printed
   0.53 and 1.92.
4. Fig. C.1: the extreme forces on B with C closed at l_c/s = 1.15 and 1.32.
5. Sensitivity to l_A (information, no pass criterion): the lambda bounds and
   the summed barriers with C closed at l_A = 19.45, 19.55 and 19.575 mm.

Writes results/scans.json.
"""
from __future__ import annotations

import os

# 15 unknowns: threaded BLAS only adds overhead, and its threads spin on a busy machine
# (measured: 18x slower wall time under load). Set before NumPy is imported.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")
# The model runs on the CPU; without this JAX would also open a context on a GPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import json
import sys
import time
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import model as M  # noqa: E402
import run as paper  # noqa: E402

from reconfig.checks import compare  # noqa: E402

GRID = np.arange(18.0, 22.51, 0.5)      # mm; the cells of Fig. 7 (l / l_C = 0.800 ... 1.000)
L_C = 22.5


def _H(lp):
    """Eq. (16) for a load path; a force without a limit point (no snap) counts as monostable (+1)."""
    if np.isfinite(lp.H):
        return lp.H
    if not np.isfinite(lp.F_max):
        return 1.0
    k = int(np.argmax(lp.F))
    return float(np.min(lp.F[k:]) / lp.F_max)


FAILURES = []


def H(over, case):
    """Hysteresis ratio of one load; a failed continuation is recorded in FAILURES and gives NaN."""
    try:
        return _H_case(over, case)
    except RuntimeError as err:
        FAILURES.append(dict(l=[float(x) for x in over.get("l", ())], case=case,
                             k_bit_scale=over.get("k_bit_scale", 1.0), error=str(err)))
        print(f"  continuation failed: {FAILURES[-1]}", flush=True)
        return np.nan


def H_BA_pair(over):
    """H_BA,B and H_BA,A from one push on B (C open), followed by the push on A."""
    try:
        m = M.Model(**over)
        q0 = np.zeros(M.N)
        pb = paper.load_path(m, q0, "B")
        up = [z for z in pb.zeros if z[0] == "up"]
        if not up or m.state_label(up[0][1]) != "010":
            return _H(pb), np.nan                # B did not stay closed: H_BA,A is not defined
        q01 = paper.polish(m.landscape(), up[0][1])
        return _H(pb), _H(paper.load_path(m, q01, "A"))
    except RuntimeError as err:
        FAILURES.append(dict(l=[float(x) for x in over.get("l", ())], case="BA", error=str(err)))
        print(f"  continuation failed: {FAILURES[-1]}", flush=True)
        return np.nan, np.nan


def _H_case(over, case):
    """Hysteresis ratio of one load (C open): 'AB_A', 'BA_B', 'BA_A', or 'C' (C from rest)."""
    m = M.Model(**over)
    q0 = np.zeros(M.N)
    if case == "AB_A":
        return _H(paper.load_path(m, q0, "A"))
    if case == "BA_B":
        return _H(paper.load_path(m, q0, "B"))
    if case == "C":
        return _H(paper.load_path(m, q0, "C"))
    if case == "BA_A":
        q01, _ = paper.sequence(m, q0, "B")
        if m.state_label(q01) != "010":
            return np.nan                    # B did not stay closed: H_BA,A is not defined
        return _H(paper.load_path(m, q01, "A"))
    raise ValueError(case)


def bisect(fun, lo, hi, tol):
    """Root of a sign change of fun on [lo, hi]."""
    flo, fhi = fun(lo), fun(hi)
    if not (np.sign(flo) * np.sign(fhi) < 0):
        return np.nan, (lo, flo, hi, fhi)
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        fm = fun(mid)
        if np.sign(fm) == np.sign(flo):
            lo, flo = mid, fm
        else:
            hi, fhi = mid, fm
    return 0.5 * (lo + hi), (lo, flo, hi, fhi)


# Signs read from Fig. 7 (+1: H > 0, -1: H < 0), keyed (l_A, l_B) in mm, for the cells the paper colours
# or labels. (a) H_AB,A > 0 for l_A <= 20.0 mm and < 0 for l_A >= 20.5 mm. (b) H_BA,B < 0 for l_B >= 20.5 mm
# and > 0 for l_B <= 20.0 mm. (c) inside l_A <= 20.0, l_B >= 20.5: H_BA,A < 0 from l_A = 18.5 (l_B = 22.5),
# from 19.0 (l_B = 22.0), from 19.5 (l_B = 20.5 ... 21.5); H_BA,A > 0 to the left of these.
def paper_signs():
    a, b, c = {}, {}, {}
    for lA in GRID:
        for lB in GRID:
            if not lA < lB:
                continue
            a[(lA, lB)] = 1 if lA <= 20.0 else -1
            if lA <= 20.0:
                b[(lA, lB)] = -1 if lB >= 20.5 else 1
            if lA <= 20.0 and lB >= 20.5:
                first = 18.5 if lB >= 22.5 else (19.0 if lB >= 22.0 else 19.5)
                c[(lA, lB)] = -1 if lA >= first else 1
    return a, b, c


SECTIONS = ("onset", "fig7", "boundaries", "lambda", "c1", "sensitivity")


def main(sections=SECTIONS):
    """Run the chosen sections; results are merged into results/scans.json."""
    exp = tomllib.loads((HERE / "expected.toml").read_text())
    sp = exp["scans"]
    base = dict(paper.GEOMETRIES["a"])
    path = HERE / "results" / "scans.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    for old in ("barrier_sums", "lambda_b_scaled", "lambda_c_scaled"):     # results of an earlier version
        out.pop(old, None)
    checks, info = [], []
    t_all = time.time()

    # 1. onset of bistability of C
    if "onset" in sections:
        for name, mk in (("C3-symmetric", lambda x: dict(base, l=(x, x, x), alpha=(138.0, 138.0, 138.0))),
                         ("A, B as built", lambda x: dict(base, l=(19.5, 22.5, x)))):
            x, br = bisect(lambda x: H(mk(x), "C"), 19.5, 21.5, 1e-2)
            out[f"onset_C_{name}"] = dict(l_C=x, l_C_over_s=x / paper.S_MM, bracket=br)
            spec = sp["bistable_C_onset_lC"]
            ref = 0.5 * (spec["low"] + spec["high"])          # the printed "approximately 20.5 mm"
            checks.append((f"onset of bistability of C, {name}, against Section 2.5 and Fig. 6",
                           spec["low"] < x <= spec["high"],
                           f"l_C = {x:.3f} mm (l_C/s = {x / paper.S_MM:.4f}) vs the printed approximately {ref} mm; "
                           f"difference {x - ref:+.2f} mm ({100 * (x - ref) / ref:+.1f} %); range used "
                           f"({spec['low']}, {spec['high']}] mm: {spec['basis']}"))
        m130 = M.Model(**dict(base, l=(1.30 * paper.S_MM,) * 3, alpha=(138.0,) * 3))
        lp = paper.load_path(m130, np.zeros(M.N), "C")
        sel = lp.u_star < 1.8
        Umax = float(np.max(lp.E[sel]) / m130.p["U0"])
        out["fig6_max_U_star_130"] = Umax
        spec = sp["fig6_max_U_star_130"]
        checks.append(compare("largest U* along u*_C at l_C/s = 1.30 against Fig. 6 (read)", Umax, spec["value"],
                              spec["tol"], spec["basis"], spec["from"]))

    # 2. Fig. 7 on the paper's grid
    if "fig7" in sections:
        pa, pb, pc = paper_signs()
        maps = {"AB_A": {}, "BA_B": {}, "BA_A": {}}
        for lA in GRID:
            for lB in GRID:
                if not lA < lB:
                    continue
                over = dict(base, l=(lA, lB, L_C))
                maps["AB_A"][(lA, lB)] = H(over, "AB_A")
                maps["BA_B"][(lA, lB)], maps["BA_A"][(lA, lB)] = H_BA_pair(over)
        agree = {}
        for case, ref in (("AB_A", pa), ("BA_B", pb), ("BA_A", pc)):
            n_ok = sum(1 for key, s in ref.items() if np.isfinite(maps[case][key]) and np.sign(maps[case][key]) == s)
            bad = [(k[0] / L_C, k[1] / L_C, maps[case][k]) for k, s in ref.items()
                   if not (np.isfinite(maps[case][k]) and np.sign(maps[case][k]) == s)]
            agree[case] = dict(cells=len(ref), agree=n_ok, disagree=[(round(a, 3), round(b, 3), None if not np.isfinite(h)
                                                                        else round(h, 3)) for a, b, h in bad])
            checks.append((f"Fig. 7, signs of H_{case[:2]},{case[3]} on the paper's grid (read)", n_ok == len(ref),
                           f"{n_ok} of {len(ref)} cells agree; differing cells (l_A/l_C, l_B/l_C, H): "
                           f"{agree[case]['disagree']}"))
        out["fig7"] = dict(grid_mm=GRID.tolist(), agree=agree,
                           H={case: {f"{k[0]:.1f},{k[1]:.1f}": v for k, v in d.items()} for case, d in maps.items()})

    # boundaries by bisection
    if "boundaries" in sections:
        bA, _ = bisect(lambda x: H(dict(base, l=(x, 22.5, L_C)), "AB_A"), 19.5, 21.0, 1e-2)
        bB, _ = bisect(lambda x: H(dict(base, l=(19.5, x, L_C)), "BA_B"), 19.6, 21.5, 1e-2)
        bAA, _ = bisect(lambda x: H(dict(base, l=(x, 22.5, L_C)), "BA_A"), 17.5, 19.5, 1e-2)
        out["fig7_boundaries"] = dict(H_AB_A=bA / L_C, H_BA_B=bB / L_C, H_BA_A_at_lB_1=bAA / L_C)
        for key, val, name, printed in (
                ("H_AB_A_boundary", bA / L_C, "H_AB,A (A monostable when loaded first below)", 0.9),
                ("H_BA_B_boundary", bB / L_C, "H_BA,B (B bistable above), at l_A = 19.5 mm", 0.9),
                ("H_BA_A_boundary", bAA / L_C, "H_BA,A along l_B/l_C = 1 (A bistable after B above)", 0.82)):
            spec = sp[key]
            checks.append((f"Fig. 7 boundary of {name} against Section 2.5", spec["low"] < val <= spec["high"],
                           f"l/l_C = {val:.4f} vs the printed {printed}; difference {val - printed:+.4f} "
                           f"({100 * (val - printed) / printed:+.1f} %); range used ({spec['low']}, {spec['high']}]: "
                           f"{spec['basis']}"))

    # 3. lambda bounds (printed geometry), with the contact stiffness scaled with k_bit and kept fixed
    if "lambda" in sections:
        for key in [k for k in out if k.startswith("lambda_")]:
            out.pop(key)
        for contact in ("scaled", "fixed"):
            o = dict(base, contact_scales_with_k_bit=(contact == "scaled"))
            lo, _ = bisect(lambda x: H(dict(o, k_bit_scale=x), "AB_A"), 0.3, 0.8, 1e-3)
            hi, _ = bisect(lambda x: H(dict(o, k_bit_scale=x), "BA_A"), 1.5, 2.4, 1e-3)
            out[f"lambda_{contact}"] = dict(low=lo, high=hi)
            for key, val in (("lambda_low", lo), ("lambda_high", hi)):
                spec = sp[key]
                checks.append(compare(f"{key}, contact stiffness {contact}, against Section 2.6", val, spec["value"],
                                      spec["tol"], spec["basis"], spec["from"]))

    # 4. Fig. C.1 ends: B pushed with C closed
    if "c1" in sections:
        ce = sp["figC1_ends"]
        for ratio, kmax, kmin in ((1.15, "Fmax_115", "Fmin_115"), (1.32, "Fmax_132", "Fmin_132")):
            m = M.Model(**dict(base, l=(19.5, 22.5, ratio * paper.S_MM)))
            try:
                qC, _ = paper.closed_C(m)
            except RuntimeError as err:
                out[f"figC1_{ratio}"] = dict(error=str(err))
                checks.append((f"Fig. C.1 at l_c/s = {ratio}: C closes", False, str(err)))
                continue
            lpB = paper.load_path(m, qC, "B")
            fmax, fmin = lpB.F_max / m.p["F0"], lpB.F_min / m.p["F0"]
            out[f"figC1_{ratio}"] = dict(Fmax_star=fmax, Fmin_star=fmin, start_u_star=float(lpB.u_star[0]))
            checks.append(compare(f"Fig. C.1 at l_c/s = {ratio}: F*_B,max against the figure (read)", fmax, ce[kmax],
                                  ce["tol_max"], ce["basis"], ce["from"]))
            checks.append(compare(f"Fig. C.1 at l_c/s = {ratio}: F*_B,min against the figure (read)", fmin, ce[kmin],
                                  ce["tol_min"], ce["basis"], ce["from"]))

    # 5. sensitivity to l_A (no pass criterion): the printed 19.5 mm carries +-0.05 mm; the printed ratio
    #    l_A/l_C = 0.87 would mean 19.575 mm. lambda bounds (contact scaled) and summed barriers with C closed.
    if "sensitivity" in sections:
        sens = {}
        for lA in (19.45, 19.55, 0.87 * 22.5):
            o = dict(base, l=(lA, 22.5, 22.5))
            lo, _ = bisect(lambda x: H(dict(o, k_bit_scale=x), "AB_A"), 0.3, 0.8, 1e-3)
            hi, _ = bisect(lambda x: H(dict(o, k_bit_scale=x), "BA_A"), 1.5, 2.4, 1e-3)
            m = M.Model(**o)
            qC, _ = paper.closed_C(m)
            sums = {}
            for order, key in (("AB", "sum_00_10_11"), ("BA", "sum_00_01_11")):
                _, loads = paper.sequence(m, qC, order)
                sums[key] = sum(ld["barrier"] for ld in loads) / m.p["U0"]
            sens[f"{lA:.3f}"] = dict(lambda_low=lo, lambda_high=hi, **sums)
            info.append(f"l_A = {lA:.3f} mm: lambda bounds {lo:.4f}, {hi:.4f}; summed barriers "
                        f"{sums['sum_00_10_11']:.4e}, {sums['sum_00_01_11']:.4e}")
        out["sensitivity_l_A"] = sens

    out["continuation_failures"] = FAILURES
    checks.append(("every continuation of the scans converged", not FAILURES, f"{len(FAILURES)} failures: {FAILURES}"))
    out[f"seconds_{'_'.join(sections)}"] = time.time() - t_all
    (HERE / "results").mkdir(exist_ok=True)
    path.write_text(json.dumps(paper._json(out), indent=1))
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    for line in info:
        print(f"[INFO] {line}")
    print(f"sections {', '.join(sections)} took {time.time() - t_all:.0f} s")
    return all(ok for _, ok, _ in checks)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--sections", default=",".join(SECTIONS),
                    help="comma-separated subset of " + ", ".join(SECTIONS) + " (default: all)")
    args = ap.parse_args()
    sys.exit(0 if main(tuple(x for x in args.sections.split(",") if x)) else 1)
