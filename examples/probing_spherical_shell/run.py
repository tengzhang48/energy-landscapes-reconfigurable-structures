"""Probing the buckling of pressurized spherical shells: stage 1 (the probe at the defect,
theta = 0, axisymmetric).

Reproduces the paper's axisymmetric results with an energy model of the clamped hemispherical shell
(reconfig.models.axisym_shell_clamped) and computes the landscape the paper does not contain: the
transition states, the energy barrier and what the probe reads on it.

run()    the quick pass (about 1 min at N = 100: every number below is computed here or read from a
         result file written by probing.py / landscape.py / the mesh reference run),
check()  every comparison with its tolerance (reconfig.checks); values marked not like for like are
         reported without a verdict, because our model differs from the paper's,
--full   the eleven pressures of Fig. 4 and the landscape table at N = 200 (about 1 min),
--plot   the figures from the stored results.

Paper: A. Abbasi, D. Yan, P. M. Reis, J. Mech. Phys. Solids 155, 104545 (2021),
doi:10.1016/j.jmps.2021.104545.
"""
from __future__ import annotations

import sys
import tomllib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from reconfig.checks import compare, difference  # noqa: E402
from reconfig.models.axisym_shell_clamped import ClampedDomeShell  # noqa: E402
import dome  # noqa: E402
import probing  # noqa: E402
import landscape as landscape_mod  # noqa: E402

EXPECTED = tomllib.loads((HERE / "expected.toml").read_text())
RESULTS = HERE / "results"


def buckling_pressure(s, p_hi=None):
    """p_max of the imperfect shell: Newton steps up the prebuckled branch until they fail, then
    pseudo-arclength through the fold; the fold is the first local maximum of p."""
    pc = dome.p_classic(s.EB)
    p_hi = p_hi or 0.7 * pc
    q = np.zeros(s.n_free)
    p, dp = 0.0, 0.005 * pc
    while p < p_hi:
        qn = dome.newton_at_pressure(s, q, p + dp, gtol=dome.gtol_of(s, p + dp))[0]
        if qn is None:
            dp *= 0.5
            if dp < 1e-6 * pc:
                break
            continue
        q, p = qn, p + dp
        dp = min(dp * 1.3, 0.01 * pc)
    dq = -np.asarray(s.grad_volume(q))
    dq /= np.linalg.norm(dq)
    path = dome.follow_pressure_branch(s, q, p, dq, p_ref=pc, ds=0.003, ds_max=0.015, max_steps=200,
                                       direction_p=1.0, stop=lambda qq, pp: s.pole_z(qq) < 0.8)
    P = path.p
    folds = np.where(np.diff(np.sign(np.diff(P))) < 0)[0]
    return (float(P[folds[0]]) if len(folds) else float(np.max(P))) / pc


def F_max_source(N=200, curves=None):
    """F_max rows from the given curves (run(full=True) passes its own), else from the stored
    eleven-pressure run (probe_curves.npz, N = 200), else recomputed on the same eleven-pressure grid."""
    if curves is not None:
        source = "fresh full grid (N = 200)"
    elif (RESULTS / "probe_curves.npz").exists():
        with np.load(RESULTS / "probe_curves.npz") as stored:
            curves = {k: stored[k] for k in stored.files if not k.startswith("q_")}
        source = "results/probe_curves.npz (N = 200)"
    else:
        curves = probing.probe_all(N, out=None)
        source = f"fresh eleven-pressure grid (N = {N})"
    return probing.F_max_curve(curves), source


def mesh_order(Ns=(100, 200), state_file=RESULTS / "mesh_N400.txt"):
    """Richardson order of F_bar at (p_bar = 0.19, xi/h = 2) from N = Ns and the stored N = 400."""
    ref = None
    if state_file.exists():
        ref = float([l.split("F_bar=")[1] for l in state_file.read_text().splitlines()
                     if "F_bar=" in l][0])
    vals = []
    for N in Ns:
        s = probing.make_shell(N)
        pc = dome.p_classic(s.EB)
        h = 3.0 * np.sqrt(s.EB)
        q_pre = dome.equilibrate(s, 0.19 * pc, steps=25)
        # the indentation is measured from the PRELOADED pole, as in Fig. 4 (the paper sets zero
        # at contact with the pressurised shell, Sec. 3.3)
        qn, F, _ = dome.newton_probed(s, q_pre, 0.19 * pc, s.pole_z(q_pre) - 2.0 * h,
                                      gtol=dome.gtol_of(s, 0.19 * pc))
        assert qn is not None and abs(s.pole_z(qn) - (s.pole_z(q_pre) - 2.0 * h)) < 1e-9, \
            "the curve must reach the requested endpoint"
        vals.append(dome.F_bar(s, F))
    if ref is None:
        return None, vals
    order = np.log2((vals[1] - vals[0]) / (ref - vals[1]))
    return float(order), vals + [ref]


def run(N=100, full=False):
    """The quick pass: every number that check() compares is computed here (or read from a result
    file written by this example's scripts); nothing is typed in from a previous run."""
    out = {"N": N}
    s = probing.make_shell(N)
    pc = dome.p_classic(s.EB)
    h = 3 * np.sqrt(s.EB)
    q0 = np.zeros(s.n_free)
    out["rest_energy"] = float(s.energy(q0))
    sp0 = probing.make_shell(N, imperfect=False)     # the membrane solution is that of the sphere
    q = dome.equilibrate(sp0, 0.3 * pc, steps=20)
    e = 0.5 * 0.3 * pc / 2
    out["membrane_pole_reldev_0p3"] = abs(sp0.pole_z(q) - (1 - e)) / (1 - e)
    # axisymmetric buckling of the perfect dome (bisection on the index)
    sp = probing.make_shell(N, imperfect=False)
    lo, hi = 0.5 * pc, 1.3 * pc
    qp = dome.equilibrate(sp, lo, steps=25)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        qm = dome.newton_at_pressure(sp, qp, mid, gtol=dome.gtol_of(sp, mid))[0]
        if qm is None:
            hi = mid
            continue
        idx, _ = dome.stability(sp, qm, mid)
        qp, (lo, hi) = qm, (mid, hi) if idx == 0 else (lo, mid)
    out["axisym_buckling_pc"] = lo / pc
    out["p_max"] = buckling_pressure(probing.make_shell(N))
    out["p_max_N"] = N
    # perfect shell, p = 0, xi/h = 4.35 (the paper's Fig. 7 FEM end point)
    s200 = probing.make_shell(200, imperfect=False)
    h200 = 3 * np.sqrt(s200.EB)
    qn, F, _ = dome.newton_probed(s200, np.zeros(s200.n_free), 0.0,
                                  float(s200.z0[0]) - 4.35 * h200,
                                  gtol=dome.gtol_of(s200, 0.1))
    out["F_over_Eh2_xih44"] = float(F) / h200
    # r_z, linear and nonlinear
    for key, xh in [("rz_linear", 0.5), ("rz_nonlinear", 3.0)]:
        qn, F, _ = dome.newton_probed(s200, np.zeros(s200.n_free), 0.0,
                                      float(s200.z0[0]) - xh * h200,
                                      gtol=dome.gtol_of(s200, 0.1))
        r, z = s200.shape(qn)
        w = np.hypot(r, z) - 1.0
        kk = np.nonzero((w[1:-1] < 0) & (w[2:] >= 0))[0]
        k = int(kk[0] + 2)
        rz = float(np.interp(0.0, [w[k - 1], w[k]], [s200.s0[k - 1], s200.s0[k]]))
        out[key] = rz / np.sqrt(h200)
    # F_max rows and the extrapolation
    curves = probing.probe_all(200) if full else None
    rows, src = F_max_source(curves=curves)
    if len(rows) != len(probing.P_BAR):
        raise ValueError("incomplete probe pressure grid")
    out["F_max_rows"] = rows
    out["F_max_source"] = src
    out["kappa_cubic"] = probing.cubic_extrapolation(rows)
    fin = np.isfinite(rows[:, 3])
    out["zero_force_threshold"] = float(np.min(rows[fin, 0])) if fin.any() else np.nan
    if not np.all(np.isfinite([out["kappa_cubic"], out["zero_force_threshold"]])):
        raise ValueError("pressure grid yielded an undefined cubic fit or zero-force threshold")
    order, vals = mesh_order()
    out["mesh_order"] = order
    out["mesh_vals"] = vals
    if full:
        out["landscape_rows"] = landscape_mod.landscape(200)
    return out


def check(out=None):
    """Every comparison, with its tolerance and its reason; the 'ours' side is always computed."""
    if out is None:
        out = run()
    checks = []
    mc = EXPECTED["model_checks"]
    checks.append(compare("rest state free of strain (energy)", out["rest_energy"],
                          mc["rest_energy"]["value"], mc["rest_energy"]["tol"],
                          mc["rest_energy"]["basis"], "regression", percent=False))
    checks.append(compare(f"membrane pole at p_bar=0.3, relative deviation (N={out['N']})",
                          out["membrane_pole_reldev_0p3"], mc["membrane_pole_reldev_0p3"]["value"],
                          mc["membrane_pole_reldev_0p3"]["tol"], mc["membrane_pole_reldev_0p3"]["basis"],
                          "membrane solution; see verification/axisym_shell_clamped", percent=False))
    checks.append(compare(f"perfect dome, first axisymmetric index loss p/p_c (N={out['N']})",
                          out["axisym_buckling_pc"], mc["axisym_buckling_pc"]["value"],
                          mc["axisym_buckling_pc"]["tol"], mc["axisym_buckling_pc"]["basis"],
                          "Eq. 1 offset quantified in verification/axisym_shell_clamped", percent=False))
    if out.get("mesh_order") is not None:
        checks.append(compare("mesh convergence order of F_bar (N=100/200/400)", out["mesh_order"],
                              mc["mesh_order"]["value"], mc["mesh_order"]["tol"],
                              mc["mesh_order"]["basis"], "regression", percent=False))
    pc = EXPECTED["paper_comparisons"]
    pm_ref = ""
    if (RESULTS / "pmax_N400.txt").exists():
        pm400 = float([l.split("=")[1] for l in (RESULTS / "pmax_N400.txt").read_text().splitlines()
                       if l.startswith("p_max=")][0])
        pm_ref = f", {pm400:.4f} at N=400"
    checks.append(difference(f"p_max/p_c of the dimpled shell (N={out['p_max_N']}{pm_ref})",
                             out["p_max"], pc["p_max"]["ref"], pc["p_max"]["differs"], pc["p_max"]["source"]))
    rows = out["F_max_rows"]
    for name, pb in [("Fmax_008", 0.08), ("Fmax_015", 0.15), ("Fmax_025", 0.25), ("Fmax_035", 0.35)]:
        e = pc[name]
        got = float(np.interp(pb, rows[:, 0], rows[:, 1]))
        checks.append(difference(f"{name} ({out['F_max_source']})", got, e["ref"], e["differs"], e["source"]))
    checks.append(difference("kappa from the cubic extrapolation (p_lim = 0.36)", out["kappa_cubic"],
                             pc["kappa_cubic"]["ref"], pc["kappa_cubic"]["differs"], pc["kappa_cubic"]["source"]))
    checks.append(difference("F/(Eh^2) of the perfect shell at xi/h = 4.35 (N=200)",
                             out["F_over_Eh2_xih44"], pc["F_over_Eh2_xih4"]["ref"],
                             pc["F_over_Eh2_xih4"]["differs"], pc["F_over_Eh2_xih4"]["source"]))
    checks.append(difference("r_z/sqrt(Rh) at xi/h = 0.5, R/h = 78 (N=200)", out["rz_linear"],
                             pc["rz_over_sqrtrh_linear"]["ref"], pc["rz_over_sqrtrh_linear"]["differs"],
                             pc["rz_over_sqrtrh_linear"]["source"]))
    checks.append(difference("r_z/sqrt(Rh) at xi/h = 3 (nonlinear growth, N=200)", out["rz_nonlinear"],
                             2.25, "Eq. 9 has no xi dependence; the paper's Fig. 8b FEM grows with xi as ours does",
                             "Eq. 9 / Fig. 8b"))
    checks.append(difference("first of the eleven probe pressures whose force returns to zero within xi_bar = 8 (a direct solve puts the threshold at p_bar = 0.180)",
                             out["zero_force_threshold"], pc["zero_force_threshold"]["ref"],
                             pc["zero_force_threshold"]["differs"], pc["zero_force_threshold"]["source"]))
    if (RESULTS / "landscape.npy").exists():
        lrows = np.load(RESULTS / "landscape.npy")
        pb_all = lrows[:, 0]
        m = np.isfinite(lrows[:, 5])
        pb, bar = pb_all[m], lrows[m, 5]
        pm = buckling_pressure(probing.make_shell(200))   # the mesh of the stored landscape
        tail = pb > pm - 0.05
        expo = np.polyfit(np.log(pm - pb[tail]), np.log(bar[tail]), 1)[0]
        lc = EXPECTED["landscape"]
        checks.append(compare("barrier exponent near the fold (uses the computed p_max)", expo,
                              lc["barrier_exponent"]["value"], lc["barrier_exponent"]["tol"],
                              lc["barrier_exponent"]["basis"], "regression", percent=False))
        required = (0.19, 0.23, 0.26, 0.31, 0.34, 0.38, 0.40, 0.41)
        mf = np.isin(np.round(pb_all, 4), required) | np.isfinite(lrows[:, 3])
        if not all(np.count_nonzero(np.isclose(pb_all, p)) == 1 for p in required):
            raise ValueError("missing or duplicate required saddle pressure")
        n_idx = int(np.sum(lrows[mf, 3] == 1))
        checks.append(compare(f"Hessian index 1 at every zero-force state ({n_idx} of {int(mf.sum())})",
                              float(n_idx) / int(mf.sum()), lc["ts_index"]["value"],
                              lc["ts_index"]["tol"], lc["ts_index"]["basis"], "regression",
                              percent=False))
        k = int(np.argmin(np.abs(pb_all - 0.19)))
        ratio = lrows[k, 6] / lrows[k, 5]
        checks.append(compare("probe work / barrier at p_bar=0.19", ratio,
                              lc["work_over_barrier_019"]["value"], lc["work_over_barrier_019"]["tol"],
                              lc["work_over_barrier_019"]["basis"], "regression", percent=False))
    fine_file = RESULTS / "work_barrier_fine.npy"
    if fine_file.exists():
        fine = np.load(fine_file)
        for pressure in (0.40, 0.41):
            values = fine[np.isclose(fine[:, 0], pressure), 1]
            if values.size != 1:
                raise ValueError(f"missing or duplicate fine-work result at {pressure}")
            checks.append(compare(f"fine probe work / barrier at {pressure}", values[0],
                                  1.0, 0.015, "quadrature at 0.05 h near the fold",
                                  "work versus enthalpy integral", percent=False))
    return [c for c in checks if c is not None]


if __name__ == "__main__":
    full = "--full" in sys.argv
    if "--plot" in sys.argv:
        from figures import make_all
        make_all()
        sys.exit(0)
    o = run(full=full)
    lines = check(o)
    n_pass = sum(1 for c in lines if len(c) == 3 and c[1])
    print()
    for c in lines:
        if len(c) == 3:
            print(f"[{'PASS' if c[1] else 'FAIL'}] {c[0]}: {c[2]}")
        else:
            print(f"[----] {c[0]}: {c[1]}")
    n_fail = sum(1 for c in lines if len(c) == 3 and not c[1])
    print(f"\n{n_pass} passed, {n_fail} failed, "
          f"{sum(1 for c in lines if len(c) == 2)} differences (no verdict)")
    sys.exit(1 if n_fail else 0)
