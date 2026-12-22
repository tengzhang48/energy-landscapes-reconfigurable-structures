"""Knockdown and barrier of dimpled clamped hemispheres, recomputed and compared with Lee et al. 2016.

    python examples/shell_imperfections/run.py              # everything, 4 processes (6 min on a shared machine)
    python examples/shell_imperfections/run.py --jobs 1     # one process, about four times as long
    python examples/shell_imperfections/run.py --stored     # the same table from results/ (seconds)

Recomputed: the Gaussian knockdown for eight widths and 13 depths at R/t = 100, the 13 depths of one
width at R/t = 200, the four depths of the paper's Fig. 5, the three mold shapes of the experiments
at R/t = 108, the four branches past the maximum, and the barrier against pressure at four depths.
The new files are written to runs/ (not in Git); results/ is not changed.

The reading of the paper's figures is in results/lee_data.npz. The tolerances of the comparisons
with the paper are those of compare.py; the values printed in the review are in expected.toml.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import tomllib
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")          # each process uses one core
os.environ.setdefault("JAX_PLATFORMS", "cpu")  # small problems; several processes must not share a GPU

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

from reconfig.checks import PRINTED, compare  # noqa: E402

import barrier  # noqa: E402
import branch  # noqa: E402
import compare as lee  # noqa: E402  (reading rules and tolerances of the comparisons)
import dome  # noqa: E402  (from examples/probing_spherical_shell; branch puts it on the path)
import knockdown  # noqa: E402
import profile_dome as pd  # noqa: E402

RES, RUNS = HERE / "results", HERE / "runs"
N = 800                                       # meridian segments (results/mesh_check.txt)
LAMS = lee.LAMS
AMPS = (0.03, 0.1, 0.3, 1.0)                  # dimple depths of the paper's Fig. 5, in thicknesses
MOLDS = (585, 975, 1170)                      # mold thickness, micrometres
FIG5_WIDTH = np.deg2rad(8.83)


# ------------------------------------------------------------------ computation
def tasks():
    out = [("gauss", 100.0, lam, d) for lam in LAMS for d in knockdown.DBARS]
    out += [("gauss", 200.0, 2.5, d) for d in knockdown.DBARS]
    out += [("fig5", d) for d in AMPS]
    out += [("mold", t, d) for t in MOLDS for d in knockdown.DBARS_MOLD]
    out += [("branch", d) for d in AMPS]
    out += [("barrier", d) for d in AMPS]
    return out


def work(task):
    """One case. Knockdown cases return their row of the result file."""
    kind = task[0]
    if kind == "gauss":
        _, eta, lam, d = task
        r = branch.knockdown(pd.make_gaussian_shell(N, eta, d, pd.beta0_of(lam, eta)))
        return task, knockdown._row(d, r)
    if kind == "fig5":
        r = branch.knockdown(pd.make_gaussian_shell(N, 100.0, task[1], FIG5_WIDTH))
        return task, knockdown._row(task[1], r)
    if kind == "mold":
        _, t, d = task
        with np.load(RES / "lee_data.npz") as data:
            shell = pd.make_tabulated_shell(N, 108.0, d, data[f"fig3b_beta_{t}"], data[f"fig3b_shape_{t}"])
        return task, knockdown._row(d, branch.knockdown(shell))
    if kind == "branch":
        d = task[1]
        s = pd.make_gaussian_shell(N, 100.0, d, FIG5_WIDTH)
        pc = dome.p_classic(s.EB)
        path, _ = branch.follow(s, ds=0.002, ds_max=0.01, p_drop=0.95, wbar_max=10.5)
        wb = np.array([branch.wbar(s, q) for q in path.q])
        np.savez(RUNS / f"branch_fig5_dbar{d:g}.npz", branch_wbar=wb, branch_p=path.p / pc, branch_V=path.V, N=N)
        return task, None
    out = barrier.barrier_curve(task[1], N=N)
    out.update(tag="", ds_max=0.004, tol="default 1e-9 (N/200)^2")
    barrier.RES = RUNS
    barrier.write(out)
    return task, None


def recompute(jobs):
    RUNS.mkdir(exist_ok=True)
    todo, rows, t0 = tasks(), {}, time.time()
    print(f"{len(todo)} cases on {jobs} process(es)", flush=True)

    def keep(task, row, k):
        rows[task] = row
        if k % 20 == 0 or k == len(todo):
            print(f"  {k} of {len(todo)} cases, {time.time() - t0:.0f} s", flush=True)

    if jobs == 1:
        for k, task in enumerate(todo, 1):
            keep(*work(task), k)
    else:
        with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn")) as pool:
            for k, future in enumerate(as_completed([pool.submit(work, t) for t in todo]), 1):
                keep(*future.result(), k)

    def write(name, keys):
        (RUNS / name).write_text("\n".join([knockdown.HEADER] + [rows[k] for k in keys]) + "\n")

    for lam in LAMS:
        write(f"knockdown_gauss_eta100_lam{lam:g}.txt", [("gauss", 100.0, lam, d) for d in knockdown.DBARS])
    write("knockdown_gauss_eta200_lam2.5.txt", [("gauss", 200.0, 2.5, d) for d in knockdown.DBARS])
    write("knockdown_fig5.txt", [("fig5", d) for d in AMPS])
    for t in MOLDS:
        write(f"knockdown_mold{t}.txt", [("mold", t, d) for d in knockdown.DBARS_MOLD])


# ------------------------------------------------------------------ comparisons
def table(path):
    return np.loadtxt(path, comments="#", ndmin=2)


def knockdown_files():
    return ([f"knockdown_gauss_eta100_lam{lam:g}.txt" for lam in LAMS]
            + ["knockdown_gauss_eta200_lam2.5.txt", "knockdown_fig5.txt"]
            + [f"knockdown_mold{t}.txt" for t in MOLDS])


def branch_p(path, w):
    """p/p_c on the descending part of a stored branch at the pole deflection w (thicknesses)."""
    with np.load(path) as b:
        k = int(np.argmax(b["branch_p"]))
        wd, pdsc = b["branch_wbar"][k:], b["branch_p"][k:]
    o = np.argsort(wd)
    return float(np.interp(w, wd[o], pdsc[o])), float(wd.max())


def regression_checks(src, read_points):
    """The recomputed values against the stored ones."""
    out, diffs = [], []
    for name in knockdown_files():
        new, old = table(src / name), table(RES / name)
        for row in new:
            diffs.append(abs(row[1] - old[np.isclose(old[:, 0], row[0])][0, 1]))
    out.append(compare(f"knockdown, largest |recomputed - stored| over {len(diffs)} cases", max(diffs), 0.0, 1e-6,
                       "stored with seven decimals; round-off of the continuation", "results/knockdown_*.txt"))
    diffs = [abs(branch_p(src / f"branch_fig5_dbar{d:g}.npz", w)[0]
                 - branch_p(RES / f"branch_fig5_dbar{d:g}.npz", w)[0]) for d, w in read_points]
    out.append(compare(f"branches, largest |recomputed - stored| p/p_c at {len(diffs)} points", max(diffs), 0.0, 1e-6,
                       "round-off of the continuation", "results/branch_fig5_*.npz"))
    diffs = []
    for d in AMPS:
        new, old = table(src / f"barrier_dbar{d:g}.txt"), table(RES / f"barrier_dbar{d:g}.txt")
        diffs += list(np.abs(new[:, 4] / old[:, 4] - 1.0))
    out.append(compare(f"barrier, largest relative |recomputed - stored| over {len(diffs)} values", max(diffs), 0.0,
                       1e-5, "a small difference of two enthalpies", "results/barrier_dbar*.txt"))
    return out


def gaussian_checks(src, L, exp):
    out, n_read, n_in, largest = [], 0, 0, 0.0
    for lam in LAMS:
        rows = table(src / f"knockdown_gauss_eta100_lam{lam:g}.txt")
        pts = []
        for r in rows:
            ref = lee.lee_at(L[f"fig6a_dbar_{lam:g}"], L[f"fig6a_kappa_{lam:g}"], r[0])
            if np.isfinite(ref):
                pts.append((abs(r[1] - ref) / ref, abs(r[1] - ref) <= lee.tol_t1(ref, r[0]), r[0]))
        worst = max(pts)
        inside = sum(p[1] for p in pts)
        n_read, n_in, largest = n_read + len(pts), n_in + inside, max(largest, worst[0])
        out.append((f"lambda = {lam:g}: read points of Fig. 6a within 0.014 kappa + reading", inside == len(pts),
                    f"{inside} of {len(pts)} within; largest |difference| {100 * worst[0]:.2f} % "
                    f"at delta/t = {worst[2]:g}"))
    e = exp["read_points"]
    out.append(("read points of Fig. 6a (all at delta/t <= 2.5)", n_read == e["value"],
                f"{n_read} vs {e['value']} ({e['source']}); a count"))
    e = exp["gauss_largest_percent"]
    out.append(compare("largest difference over the read points (%)", 100 * largest, e["value"], e["tol"], PRINTED,
                       e["source"], percent=False))
    return out, n_read, n_in


def fig5_checks(src, L):
    out = []
    rows = table(src / "knockdown_fig5.txt")
    for d in AMPS:
        ref = float(L[f"fig5b_pmax_{d:g}"][0])
        got = rows[np.isclose(rows[:, 0], d)][0, 1]
        out.append(compare(f"Fig. 5 shell, delta/t = {d:g}: p_max/p_c", got, ref, lee.tol_t1(ref, d),
                           "reading of the figure and discretization", "Lee et al., Fig. 5b"))
    return out


def plateau_checks(src, L, exp):
    out, largest = [], 0.0
    for lam in LAMS:
        rows = table(src / f"knockdown_gauss_eta100_lam{lam:g}.txt")
        got = rows[np.isclose(rows[:, 0], 3.0)][0, 1]
        ref = 0.15 if lam == 5.0 else float(L["fig7a_kappa"][np.isclose(L["fig7a_lambda"], lam)][0])
        largest = max(largest, abs(got - ref) / ref)
        out.append(compare(f"lambda = {lam:g}: plateau level (delta/t = 3)", got, ref, lee.tol_t2(ref),
                           "reading of the figure and discretization",
                           "Lee et al., Sec. 8.2" if lam == 5.0 else "Lee et al., Fig. 7a"))
    e = exp["plateau_largest_percent"]
    out.append(("largest plateau difference is below the value printed in the review",
                bool(100 * largest < e["value"]), f"{100 * largest:.2f} % < {e['value']} % ({e['source']})"))
    return out


def experiment_checks(src, L, exp):
    checks, diffs = [], []
    for t in MOLDS:
        rows = table(src / f"knockdown_mold{t}.txt")
        de, ke = L[f"fig4_exp_dbar_{t}"], L[f"fig4_exp_kappa_{t}"]
        o = np.argsort(L[f"fig4_fem_dbar_{t}"])
        dF, kF = L[f"fig4_fem_dbar_{t}"][o], L[f"fig4_fem_kappa_{t}"][o]
        model = np.interp(de, rows[:, 0], rows[:, 1])
        # T3: only the points where the paper's FEM line could be read
        read = np.array([np.min(np.abs(dF - x)) <= 0.02 for x in de])
        m = (de >= 0.1) & (de <= rows[-1, 0]) & read
        rms_model = np.sqrt(np.mean((ke[m] - model[m]) ** 2))
        rms_fem = np.sqrt(np.mean((ke[m] - np.interp(de[m], dF, kF)) ** 2))
        checks.append((f"mold {t} um, {int(m.sum())} points: rms from the experiments no worse than the paper's FEM "
                       f"line + {lee.T3_MARGIN}", bool(rms_model <= rms_fem + lee.T3_MARGIN),
                       f"{rms_model:.4f} against {rms_fem:.4f} for the paper's FEM line"))
        a = de >= 0.1
        e = exp[f"rms_mold_{t}"]
        checks.append(compare(f"mold {t} um, all {int(a.sum())} measured points: rms(experiment - model)",
                              np.sqrt(np.mean((ke[a] - model[a]) ** 2)), e["value"], e["tol"], PRINTED, e["source"]))
        rel = []
        for x in (0.2, 0.5, 1.0, 1.5, 2.0, 2.5):
            ref = lee.lee_at(dF, kF, x, max_gap=0.05)
            if np.isfinite(ref):
                rel.append(100 * (np.interp(x, rows[:, 0], rows[:, 1]) - ref) / ref)
        diffs.append((f"mold {t} um against the paper's FEM line at {len(rel)} depths from 0.2 to 2.5",
                      f"{min(rel):+.1f} % to {max(rel):+.1f} %; not like for like: the dimple shape is that of "
                      "delta = 207 um, scaled, and the paper's widens with delta"))
        if t == MOLDS[0]:
            for key, got in (("thin_mold_low_percent", min(rel)), ("thin_mold_high_percent", max(rel))):
                e = exp[key]
                checks.append(compare(f"thinnest mold against the paper's FEM line, {key.split('_')[2]}est "
                                      "difference (%)", got, e["value"], e["tol"], PRINTED, e["source"],
                                      percent=False))
    return checks, diffs


def read_branch_points(L):
    """(delta/t, w/t) at which the paper's Fig. 5b could be read on the descending part."""
    out = []
    for d in AMPS:
        wl = L[f"fig5b_w_{d:g}"]
        _, w_end = branch_p(RES / f"branch_fig5_dbar{d:g}.npz", 2.0)
        out += [(d, w) for w in (2.0, 4.0, 6.0, 8.0) if wl.min() <= w <= min(wl.max(), w_end)]
    return out


def branch_checks(src, L, points, exp):
    out, largest, n_in = [], 0.0, 0
    for d in AMPS:
        rel = []
        for _, w in [p for p in points if p[0] == d]:
            got = branch_p(src / f"branch_fig5_dbar{d:g}.npz", w)[0]
            ref = float(np.interp(w, L[f"fig5b_w_{d:g}"], L[f"fig5b_p_{d:g}"]))
            rel.append((abs(got - ref) / ref, abs(got - ref) <= lee.tol_t4(ref), w))
        inside = sum(r[1] for r in rel)
        n_in += inside
        largest = max(largest, max(rel)[0])
        out.append((f"Fig. 5 shell, delta/t = {d:g}: branch past the maximum within 0.014 p + 0.003",
                    inside == len(rel), f"{inside} of {len(rel)} read points within; largest |difference| "
                    f"{100 * max(rel)[0]:.2f} % at w/t = {max(rel)[2]:g}"))
    e = exp["branch_largest_percent"]
    out.append(compare("largest difference on the branches (%)", 100 * largest, e["value"], e["tol"], PRINTED,
                       e["source"], percent=False))
    return out, n_in


def barrier_checks(src):
    """The paper gives no barriers: index, fold scaling and the branch-integral check."""
    checks, known, values = [], [], []
    n_pairs = n_index = 0
    b1_far, b1_near = [], []
    for d in AMPS:
        path = src / f"barrier_dbar{d:g}.txt"
        R = table(path)
        p_max = float(path.read_text().split("p_max/p_c = ")[1].split()[0])
        values.append((f"delta/t = {d:g}: barrier/(E t^3) at p/p_max = " + ", ".join(f"{f:g}" for f in R[:, 0]),
                       ", ".join(f"{v * barrier.ETA ** 2:.3g}" for v in R[:, 4]) + f"; p_max/p_c = {p_max:.4f}"))
        n_pairs += len(R)
        n_index += int(np.sum((R[:, 6] == 0) & (R[:, 7] == 1)))
        near = R[R[:, 0] >= 0.99]
        slope = np.polyfit(np.log(p_max - near[:, 1]), np.log(near[:, 4]), 1)[0]
        checks.append(compare(f"delta/t = {d:g}: exponent of the barrier near the fold", slope, 1.5, 0.05,
                              "fixed before the runs", "3/2 of a fold"))
        rel = np.abs((R[:, 5] - R[:, 4]) / R[:, 4])
        b1_far += list(rel[R[:, 0] <= 0.95])
        b1_near += list(rel[R[:, 0] > 0.95])
    checks.insert(0, ("Hessian index 0 before and 1 at the saddle at every pressure", n_index == n_pairs,
                      f"{n_index} of {n_pairs} pressures"))
    checks.append(("barrier against the branch integral of V dp, p <= 0.95 p_max, within 1 %",
                   bool(max(b1_far) <= 0.01), f"largest relative difference {max(b1_far):.2e}"))
    # fails near the fold, as stored: the cause is not established (README)
    known.append(("barrier against the branch integral of V dp, p > 0.95 p_max, within 1 %",
                  bool(max(b1_near) <= 0.01),
                  f"largest relative difference {max(b1_near):.2e}; {sum(x > 0.01 for x in b1_near)} of "
                  f"{len(b1_near)} values outside"))
    return values + checks, known


def report(src, recomputed):
    """Print every comparison; returns (number passed, known failures, other failures)."""
    exp = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    with np.load(RES / "lee_data.npz") as data:
        L = {k: data[k] for k in data.files}
    points = read_branch_points(L)
    gauss, n_read, n_gauss = gaussian_checks(src, L, exp)
    fig5, plateau = fig5_checks(src, L), plateau_checks(src, L, exp)
    experiments, experiment_differences = experiment_checks(src, L, exp)
    branches, n_branch = branch_checks(src, L, points, exp)
    barriers, known = barrier_checks(src)

    # one count of all comparisons with the paper under the tolerances T1 to T4
    n_in = (n_gauss + sum(c[1] for c in fig5) + sum(c[1] for c in plateau[:len(LAMS)])
            + sum(c[1] for c in experiments if "no worse" in c[0]) + n_branch)
    n_all = n_read + len(fig5) + len(LAMS) + len(MOLDS) + len(points)
    total = [("all comparisons with the paper under the tolerances fixed beforehand", n_in == n_all,
              f"{n_in} of {n_all} within tolerance")]

    a = table(src / "knockdown_gauss_eta200_lam2.5.txt")
    b = table(src / "knockdown_gauss_eta100_lam2.5.txt")
    collapse = 100 * np.max(np.abs(a[:, 1] / b[:, 1] - 1.0))
    others = [("lambda = 2.5: R/t = 200 against R/t = 100", f"kappa differs by at most {collapse:.2f} % over "
               "13 depths; no tolerance set (the paper states that the curves collapse in lambda, Sec. 8.1)")]

    sections = [("Recomputed against stored values", regression_checks(src, points) if recomputed else []),
                ("Published simulation: Gaussian dimples (Lee et al., Figs. 5b, 6a, 7a)", gauss + fig5 + plateau),
                ("Published experiments: three mold shapes (Fig. 4)", experiments + experiment_differences),
                ("Branches past the maximum (Fig. 5b)", branches),
                ("Barrier against pressure (not in the paper)", barriers + known),
                ("Summary", total + others)]
    passed = failed = known_failed = 0
    for title, lines in sections:
        if not lines:
            continue
        print(f"\n{title}")
        for c in lines:
            if len(c) == 2:
                print(f"[----] {c[0]}: {c[1]}")
                continue
            is_known = c in known
            note = " (known; see README)" if is_known and not c[1] else ""
            print(f"[{'PASS' if c[1] else 'FAIL'}] {c[0]}: {c[2]}{note}")
            passed += bool(c[1])
            known_failed += is_known and not c[1]
            failed += not is_known and not c[1]
    return passed, known_failed, failed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="processes (default: up to 4)")
    ap.add_argument("--stored", action="store_true", help="compare the stored results; compute nothing")
    args = ap.parse_args()
    t0 = time.time()
    if not args.stored:
        recompute(args.jobs)
    passed, known, failed = report(RES if args.stored else RUNS, not args.stored)
    print(f"\n{passed} passed, {failed} failed, {known} known failure(s) documented in the README; "
          f"{time.time() - t0:.0f} s")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
