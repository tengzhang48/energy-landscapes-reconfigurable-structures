"""Holey lattice: released states, barriers and force curve, recomputed from the stored states.

    python examples/lattice_barrier/run.py            # both meshes, one CPU core
    python examples/lattice_barrier/run.py --quick    # the 0.8 mm mesh only
    python examples/lattice_barrier/run.py --remesh   # also make the meshes again with gmsh and compare

No path is followed again. The stored coordinates of each state are put back into the energy
(two-dimensional plane strain, six-node triangles), and the energy, the residual force, the Jacobians
and the number of negative directions of the released Hessian are computed again. The force curve is
computed again at four of its states; its work is the integral of the stored force values. A state
saved in single precision (one of the 5 mm curve) is first brought back to equilibrium by Newton steps,
and the script says so.
The meshes are read from results/run_inputs/, so gmsh is not needed. README.md says which script made what.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tomllib
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np  # noqa: E402
from scipy.sparse.linalg import splu  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

from reconfig.checks import PRINTED, compare, difference  # noqa: E402
from reconfig.models import holey_lattice, plane_strain  # noqa: E402

from landscape_descent import CASES, Released  # noqa: E402
from released import released_census  # noqa: E402

RES = HERE / "results"
INPUTS = RES / "run_inputs"
LAND = RES / "landscape"
REFERENCE = ROOT / "verification" / "holey_lattice" / "reference_data"
RELEASED_UA4 = {0.8: "released_t6full0p8a0p3_ua4.json", 0.5: "released_t6full0p5a0p3_s30_ua4.json"}
NOT_LIKE = "2D plane strain here, 3D bricks in the paper; its imperfection amplitude is not given"


class Table:
    """Prints checks as they are made and counts them."""

    def __init__(self):
        self.passed = self.failed = 0

    def section(self, title):
        print(f"\n{title}", flush=True)

    def check(self, name, ok, detail):
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
        self.passed += bool(ok)
        self.failed += not ok

    def compare(self, *args, **kwargs):
        self.check(*compare(*args, **kwargs))

    def info(self, name, detail):
        print(f"[----] {name}: {detail}", flush=True)

    def difference(self, *args, **kwargs):
        self.info(*difference(*args, **kwargs))


def stored_model(local):
    """The seeded model on the stored mesh: the same class as the runs, without calling gmsh."""
    tag = CASES[local]["tag"]
    with np.load(INPUTS / f"mesh_{tag}.npz") as d:
        mesh = plane_strain.TriMesh(d["X0"], d["triangles"])
    original = holey_lattice.holey_mesh
    holey_lattice.holey_mesh = lambda *args, **kwargs: mesh      # corners already carry the imperfection
    try:
        return holey_lattice.HoleyLattice(2.0, top_mode="shared", local_size=local, element="T6")
    finally:
        holey_lattice.holey_mesh = original


def remeshed(t, local, model):
    """Make the mesh with gmsh again and compare it with the stored one."""
    from prepare_case import selected_model
    fresh = selected_model("shared", -0.3, 2.0, local_size=local, element="T6")
    same = fresh.mesh.X0.shape == model.mesh.X0.shape
    diff = float(np.abs(fresh.mesh.X0 - model.mesh.X0).max()) if same else np.inf
    t.check(f"{local} mm: a new gmsh mesh gives the stored node coordinates", diff <= 1e-9,
            f"{fresh.mesh.n_nodes} nodes; largest difference {diff:.1e} mm (another gmsh version may differ)")


def released_states(t, R, summary, local):
    """A, S and B: energy, residual force, Jacobians and the count of negative directions."""
    with np.load(LAND / f"landscape_states_{CASES[local]['tag']}_ua4.npz") as d:
        states = {"A": d["q_A"], "S": d["q_saddle"], "B": d["q_B"]}
    stored = {"A": summary["A"], "S": summary["saddle"], "B": summary["B"]}
    census, energy, grad, jac = {}, {}, {}, {}
    print(f"       {'':2s} {'E (N mm)':>18s} {'s (mm)':>9s} {'u_s (mm)':>9s} {'max|g| (N)':>10s} "
          f"{'force F (N)':>11s} {'min J':>7s}  Sturm counts")
    for name, q in states.items():
        energy[name] = R.energy(q)
        g = R.gradient(q)
        grad[name], force = float(np.abs(g).max()), float(g[-1])
        jac[name] = R.jacobian_min(q)
        census[name] = R.census(q)
        print(f"       {name:2s} {energy[name]:18.12f} {q[-1]:9.6f} {R.shear(q):9.4f} {grad[name]:10.1e} "
              f"{force:11.1e} {jac[name]:7.4f}  {census[name]['negatives_below_shift']}", flush=True)
    worst = max(abs(energy[n] - stored[n]["energy_Nmm"]) for n in states)
    t.compare(f"{local} mm: energies of A, S, B, largest |recomputed - stored|", worst, 0.0, 1e-9,
              "the same coordinates and energy function", "landscape summary", unit="N mm")
    t.check(f"{local} mm: the three states are stationary and no element is inverted",
            max(grad.values()) <= 2e-8 and min(jac.values()) > 0,
            f"largest residual force {max(grad.values()):.1e} N (tolerance 2e-8, fixed before the runs); "
            f"smallest Jacobian {min(jac.values()):.3f}")
    counts = {n: census[n]["negatives_below_shift"] for n in states}
    t.check(f"{local} mm: number of unstable directions, A 0, S 1, B 0",
            counts == {"A": [0, 0, 0], "S": [1, 1, 1], "B": [0, 0, 0]},
            f"A {counts['A']}, S {counts['S']}, B {counts['B']} (Sturm counts at -1e-9, 0, +1e-9 N/mm)")
    old = json.loads((RES / RELEASED_UA4[local]).read_text())
    t.compare(f"{local} mm: lowest eigenvalue of the released Hessian at S",
              census["S"]["nearest_zero_eigenvalues_N_per_mm"][0], old["nearest_zero_eigenvalues_N_per_mm"][0],
              1e-6, "eigensolver tolerance", RELEASED_UA4[local], relative=True, unit="N/mm")

    barrier = dict(AB=energy["S"] - energy["A"], BA=energy["S"] - energy["B"], B_A=energy["B"] - energy["A"])
    old = summary["barriers"]
    worst = max(abs(barrier["AB"] - old["A_to_B_pair_Nmm"]), abs(barrier["BA"] - old["B_to_A_pair_Nmm"]),
                abs(barrier["B_A"] - old["E_B_minus_E_A_Nmm"]))
    t.info(f"{local} mm: barriers", f"A -> B {barrier['AB']:.6f} N mm, B -> A {barrier['BA']:.6f} N mm, "
           f"E(B) - E(A) {barrier['B_A']:.6f} N mm (both bars; per bar as in the paper's Table 2: "
           f"{barrier['AB'] / 2:.6f}, {barrier['BA'] / 2:.6f})")
    t.compare(f"{local} mm: barriers, largest |recomputed - stored|", worst, 0.0, 1e-9,
              "difference of two recomputed energies", "landscape summary", unit="N mm")
    return states, energy, barrier


def newton(system, x, s, gtol=1e-11, max_steps=6):
    """Newton steps at a fixed actuation until the residual force is below ``gtol`` (N)."""
    steps = 0
    while steps < max_steps and system.grad_max(x, s) > gtol:
        x = x - splu(system.hessian(x, s).tocsc()).solve(np.asarray(system._G(x, s)))
        steps += 1
    return x, steps


def branch_states(t, system, path, label):
    """Energy and force recomputed at the four stored states of an actuated path."""
    with np.load(path) as d:
        b = {k: np.array(d[k]) for k in d.files}
    out, worst_E, worst_F = {}, 0.0, 0.0
    for name in ("start", "force_limit", "displacement_limit", "zero"):
        i = int(b[f"index_{name}"])
        x, s = b[f"x_{name}"], float(b["control"][i])
        if np.array_equal(x, x.astype(np.float32)):
            raw = (system.energy_of(x, s) - b["energy"][i], system.reaction(x, s) - b["reaction"][i],
                   system.grad_max(x, s))
            x, steps = newton(system, x, s)
            t.info(f"{label}: the state '{name}' was saved in single precision",
                   f"as saved it differs from the stored values by {raw[0]:.1e} N mm and {raw[1]:.1e} N "
                   f"(residual force {raw[2]:.1e} N); {steps} Newton steps at the same actuation are taken first")
        E, F = system.energy_of(x, s), system.reaction(x, s)
        out[name] = dict(index=i, x=x, s=s, E=E, F=F)
        worst_E = max(worst_E, abs(E - b["energy"][i]))
        worst_F = max(worst_F, abs(F - b["reaction"][i]))
    return b, out, worst_E, worst_F


def work(b, index):
    """Work of one bar, integral of F du_n with u_n = s/2, up to a stored state."""
    return float(0.5 * np.trapezoid(b["reaction"][:index + 1], b["control"][:index + 1]))


def force_curve(t, R, summary, states, local):
    """The actuated path at u_a = 4 mm."""
    b, at, worst_E, worst_F = branch_states(t, R.system, INPUTS / f"branch_{CASES[local]['tag']}_ua4.npz",
                                            f"{local} mm")
    t.check(f"{local} mm: force curve at four states, recomputed against stored",
            worst_E <= 1e-9 and worst_F <= 1e-9,
            f"largest difference {worst_E:.1e} N mm in energy, {worst_F:.1e} N in force (tolerance 1e-9)")
    fl, dl = at["force_limit"], at["displacement_limit"]
    W_fl, W_dl = work(b, fl["index"]), work(b, dl["index"])
    old = summary["actuated_branch"]
    t.compare(f"{local} mm: work to the force limit, one bar", W_fl,
              old["force_limit"]["single_bar_area_to_force_limit_Nmm"], 1e-9,
              "the same stored force values", "landscape summary", unit="N mm")
    t.info(f"{local} mm: force limit", f"u_n = {fl['s'] / 2:.6f} mm, F = {fl['F']:.7f} N; displacement limit at "
           f"u_n = {dl['s'] / 2:.6f} mm, work one bar {W_dl:.6f} N mm")
    zero = at["zero"]
    on_saddle = float(np.abs(np.append(zero["x"], zero["s"]) - states["S"]).max())
    t.check(f"{local} mm: the zero-force state of the curve is the saddle S", on_saddle <= 1e-6,
            f"largest coordinate difference {on_saddle:.1e} mm; force {zero['F']:.1e} N")
    pair = float(np.trapezoid(b["reaction"][:zero["index"] + 1], b["control"][:zero["index"] + 1]))
    rel = 100 * abs(zero["E"] - at["start"]["E"] - pair) / (zero["E"] - at["start"]["E"])
    t.check(f"{local} mm: work along the curve to S equals E(S) - E(A)", rel <= 0.01,
            f"{rel:.4f} % apart (tolerance 0.01 %, fixed before the runs; trapezoid rule)")
    return dict(W_fl=W_fl, u_n=fl["s"] / 2, F=fl["F"])


def preload_5mm(t, model):
    """The path at u_a = 5 mm (0.8 mm mesh only) and its zero-force state."""
    tag = CASES[0.8]["tag"]
    with np.load(RES / f"preloaded_{tag}_ua5.npz") as pre:
        system = model.actuated(pre["x"], 5.0)
    b, at, worst_E, worst_F = branch_states(t, system, INPUTS / f"branch_{tag}_ua5.npz", "0.8 mm, u_a = 5 mm")
    t.check("0.8 mm: force curve at four states, recomputed against stored",
            worst_E <= 1e-9 and worst_F <= 1e-9,
            f"largest difference {worst_E:.1e} N mm in energy, {worst_F:.1e} N in force (tolerance 1e-9)")
    fl, zero = at["force_limit"], at["zero"]
    W_fl = work(b, fl["index"])
    t.info("0.8 mm: force limit", f"u_n = {fl['s'] / 2:.6f} mm, F = {fl['F']:.7f} N, work one bar {W_fl:.7f} N mm")
    census = released_census(system, zero["x"], zero["s"])
    old = json.loads((RES / f"released_{tag}_ua5.json").read_text())
    t.compare("0.8 mm: energy of the zero-force state", zero["E"], old["energy_Nmm"], 1e-9,
              "the same coordinates and energy function", "released JSON", unit="N mm", percent=False)
    t.check("0.8 mm: the zero-force state has one unstable direction",
            census["negatives_below_shift"] == [1, 1, 1],
            f"Sturm counts {census['negatives_below_shift']}; residual force "
            f"{census['maximum_unforced_gradient_N']:.1e} N")
    return dict(W_fl=W_fl, u_n=fl["s"] / 2, F=fl["F"])


def printed_numbers(t, exp, curve4, curve5, barrier, reference):
    """Percentages printed in the companion review, computed again."""
    def check(key, got, name):
        e = exp[key]
        t.compare(name, got, e["value"], e["tol"], PRINTED, e["source"], percent=False)

    check("barrier_over_work_0p8_percent", 100 * (barrier[0.8]["AB"] / 2 / curve4[0.8]["W_fl"] - 1),
          "0.8 mm: barrier above work to the force limit (%)")
    if 0.5 in barrier:
        check("barrier_over_work_0p5_percent", 100 * (barrier[0.5]["AB"] / 2 / curve4[0.5]["W_fl"] - 1),
              "0.5 mm: barrier above work to the force limit (%)")
        check("reverse_barrier_mesh_change_percent", 100 * (barrier[0.5]["BA"] / barrier[0.8]["BA"] - 1),
              "barrier B -> A, change from the 0.8 to the 0.5 mm mesh (%)")
        t.info("barrier A -> B, change from the 0.8 to the 0.5 mm mesh",
               f"{100 * (barrier[0.5]['AB'] / barrier[0.8]['AB'] - 1):+.2f} %; two meshes do not show convergence")
    if reference is None:
        t.info("work and force against the simulation curves", "not checked: reference_data/ is not in this copy")
        return
    for local, key in ((0.8, "work_above_fe_0p8_percent"), (0.5, "work_above_fe_0p5_percent")):
        if local in curve4:
            check(key, 100 * (curve4[local]["W_fl"] / reference["fe4"]["area"] - 1),
                  f"{local} mm, u_a = 4 mm: work to the force limit above the paper's curve (%)")
    check("force_below_fe_ua5_percent", 100 * (1 - curve5["F"] / reference["fe5"]["F"]),
          "0.8 mm, u_a = 5 mm: force limit below the paper's curve (%)")
    check("work_below_fe_ua5_percent", 100 * (1 - curve5["W_fl"] / reference["fe5"]["area"]),
          "0.8 mm, u_a = 5 mm: work to the force limit below the paper's curve (%)")


def read_reference():
    """Force limit, work and barriers of the paper's finite-element curves (authors' data, data.bris)."""
    if not (REFERENCE / "Fig3_NudgeTestExpFECompare_Pre4.npz").exists():
        return None
    sys.path.insert(0, str(ROOT / "verification" / "holey_lattice"))
    from extract_reference import fig3_report
    from landscape_paper_curve import curve_barriers
    out = {}
    for ua in (4, 5):
        r = fig3_report(REFERENCE / f"Fig3_NudgeTestExpFECompare_Pre{ua}.npz")["reported_force_limit"]
        out[f"fe{ua}"] = dict(u_n=r["u_n_mm"], F=r["F_n_N"], area=r["single_bar_area_Nmm"])
    out["barriers"] = curve_barriers()
    return out


def against_paper(t, exp, curve4, curve5, barrier, reference):
    for local, c in curve4.items():
        for who, key in (("simulation", "paper_fe_work_ua4"), ("experiment", "paper_experiment_work_ua4")):
            t.difference(f"{local} mm, u_a = 4 mm: work to the force limit against the paper's {who}",
                         c["W_fl"], exp[key]["value"], NOT_LIKE, exp[key]["source"], unit="N mm")
    for who, key in (("simulation", "paper_fe_work_ua5"), ("experiment", "paper_experiment_work_ua5")):
        t.difference(f"0.8 mm, u_a = 5 mm: work to the force limit against the paper's {who}",
                     curve5["W_fl"], exp[key]["value"], NOT_LIKE, exp[key]["source"], unit="N mm")
    if reference is None:
        return
    t.compare("the paper's curve, u_a = 4 mm: work to its force limit against its Table 2",
              reference["fe4"]["area"], exp["paper_fe_work_ua4"]["value"], 0.0005, PRINTED, "Table 2", unit="N mm")
    for ua, curve in ((4, curve4[0.8]), (5, curve5)):
        fe = reference[f"fe{ua}"]
        t.difference(f"0.8 mm, u_a = {ua} mm: force limit", curve["F"], fe["F"], NOT_LIKE, "paper's curve", unit="N")
        t.difference(f"0.8 mm, u_a = {ua} mm: u_n at the force limit", curve["u_n"], fe["u_n"], NOT_LIKE,
                     "paper's curve", unit="mm")
    fe = reference["barriers"]
    for local, b in barrier.items():
        t.difference(f"{local} mm: barrier A -> B, one bar", b["AB"] / 2, fe["barrier_A_to_B_single_bar_Nmm"],
                     NOT_LIKE, "integral of the paper's curve to its zero force", unit="N mm")
        t.difference(f"{local} mm: barrier B -> A, one bar", b["BA"] / 2, fe["barrier_B_to_A_single_bar_Nmm"],
                     NOT_LIKE, "integral of the paper's curve between its zeros", unit="N mm")
    t.info("the paper's own curve: barrier A -> B over work to the force limit",
           f"{fe['barrier_over_force_limit_area']:.3f} (this model, 0.8 mm: "
           f"{barrier[0.8]['AB'] / 2 / curve4[0.8]['W_fl']:.3f}); the paper does not report this barrier")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true", help="the 0.8 mm mesh only")
    ap.add_argument("--remesh", action="store_true", help="also make the meshes with gmsh and compare them")
    args = ap.parse_args()
    t0, t = time.time(), Table()
    exp = tomllib.loads((HERE / "expected.toml").read_text())["expected"]
    reference = read_reference()
    curve4, barrier, model08 = {}, {}, None
    for local in (0.8,) if args.quick else (0.8, 0.5):
        model = stored_model(local)
        model08 = model08 or model
        R = Released(local, model=model)
        t.section(f"Released states at u_a = 4 mm, {local} mm mesh ({R.n} unknowns)")
        if args.remesh:
            remeshed(t, local, model)
        tag = CASES[local]["tag"]
        summary = json.loads((LAND / f"landscape_summary_{tag}_ua4.json").read_text())
        states, _, barrier[local] = released_states(t, R, summary, local)
        t.section(f"Force curve at u_a = 4 mm, {local} mm mesh")
        curve4[local] = force_curve(t, R, summary, states, local)
    t.section("Force curve at u_a = 5 mm")
    curve5 = preload_5mm(t, model08)
    t.section("Numbers printed in the companion review")
    printed_numbers(t, exp, curve4, curve5, barrier, reference)
    t.section("Against the paper (no tolerance: not like for like)")
    against_paper(t, exp, curve4, curve5, barrier, reference)
    print(f"\n{t.passed} passed, {t.failed} failed; {time.time() - t0:.0f} s")
    sys.exit(1 if t.failed else 0)


if __name__ == "__main__":
    main()
