"""The authors' MATLAB route solved in Python with the same kind of solver (second order).

    python examples/buckled_beam/matlab_route.py --authors-repo PATH
    python examples/buckled_beam/matlab_route.py --authors-repo PATH --matlab bitss_published=DIR ...

Same mesh, same data and same parameters as the published MATLAB code
(MATLAB/Example/Buckle_Beam_cp001): the authors' mesh as printed in their Abaqus file
(in our frame and node numbering), their stored stable states and starting bands. The
solver is of the same kind: a trust-region dogleg with the exact Jacobian
(reconfig.jax.second_order, written from the published method). MATLAB's fsolve applies
its own rules, so the two do not take the same steps.

1. BITSS (bitss_hessian.m) from the stored states: f = 0.05, alpha = 10, beta = 0.1, the
   code's barrier estimate and weights, at most 200 iterations and 200 evaluations per
   distance step, FunctionTolerance = StepTolerance = 1e-8; stop when the target distance is
   below 5 % of the initial one. Four variants: the weights updated at evaluations 1, 4, 7,
   ... of one counter over the whole search (bitss_published: the published code once line
   231 reads num_iter for the undefined min_iter) or of a counter restarted at every distance
   step (bitss_reset); each with fsolve's default first-order tolerance 1e-6, which the code
   does not set, and with 1e-8 (bitss_opttol, bitss_reset_opttol). Each history is compared
   with the stored one (60 rows) and, when given, with a MATLAB run of the same variant (a
   folder holding the run's output files and its screen output saved as matlab_output.txt);
   the MATLAB run's final midpoint is refined by Newton like ours.
2. The band (NEB_Jacobian_NewTangt.m, then NEB_Jacobian_NewTangt_Saddle.m): the published
   N = 3 stage from the code's start (the 30th and 25th stored descent iterates and the
   stored BITSS midpoint) and the N = 15 stage from the stored N = 7 band (the script's
   commented block), each without climbing (k = 1e-5, at most 5000 iterations and 50000
   evaluations, tolerances 1e-6) and then with the highest image climbing (k = 3e-5, at most
   100 and 100). Compared with the stored N = 3 and N = 15 bands.

Work is counted (gradients, energy-only evaluations, Hessian assemblies, factorisations,
Hessian-vector products). Writes results/matlab_route_flat.json.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import beam as bm  # noqa: E402
import methods as M  # noqa: E402
import run as R  # noqa: E402

import jax.numpy as jnp  # noqa: E402
from reconfig.jax.second_order import Counts, bitss_matlab, neb_matlab, refine_band  # noqa: E402
from reconfig.models.plane_strain import ClampedBeam, TriMesh, strain_energy  # noqa: E402

DATA = Path("MATLAB/Example/Buckle_Beam_cp001/Data_Files")
HIST = "BuckleBeam_y1_mesh4-50_BITSS_alpha10_beta01_dist005-005_re1e-8_iter3_springstiff_dist0.txt"
COLUMNS = ("target", "distance", "ke", "kd", "E1", "E2")


def log(m):
    print(m, flush=True)


def gradient_equivalents(cnt, n_colors):
    """One number for comparing costs: a Hessian-vector product counts as two gradient
    evaluations, an assembled Hessian as n_colors products, an energy alone as half."""
    return (cnt["gradient_evaluations"] + 0.5 * cnt["energy_only_evaluations"]
            + 2 * (cnt["hessian_vector_products"] + n_colors * cnt["hessian_assemblies"]))


def read_inp(path):
    """Nodes and elements of the authors' Abaqus file (their inp2mat), 0-based."""
    lines = Path(path).read_text().splitlines()
    i = lines.index("*Node") + 1
    nodes = []
    while not lines[i].startswith("*"):
        a = lines[i].split(",")
        nodes.append([float(a[1]), float(a[2])])
        i += 1
    i += 1
    els = []
    while not lines[i].startswith("*"):
        a = lines[i].split(",")
        els.append([int(a[1]), int(a[2]), int(a[3])])
        i += 1
    return np.array(nodes), np.array(els) - 1


class AuthorsBeam:
    """The 1 % beam on the authors' mesh as printed (node coordinates to 9 digits), in our
    frame (x = their y, y = minus their x) and our node numbering; their state vectors
    [x1, y1, x2, y2, ...] convert both ways."""

    def __init__(self, repo: Path):
        self.D = repo / DATA
        Xc, _ = read_inp(self.D / "BuckleBeam_y1_Left_mesh4-50.inp")
        Xp = np.stack([Xc[:, 1], -Xc[:, 0]], 1)
        cb = ClampedBeam(99, 4, mu=bm.MU, lam=bm.LAM)
        d = np.linalg.norm(Xp[:, None] - cb.mesh.X0[None], axis=2)
        self.perm = perm = d.argmin(1)                  # their node i is our node perm[i]
        if len(set(perm.tolist())) != len(perm) or d.min(1).max() > 1e-5:
            raise ValueError("the authors' mesh does not match the 99 x 4 mesh")
        X0 = np.empty_like(cb.mesh.X0)
        X0[perm] = Xp
        base = strain_energy(TriMesh(X0, cb.mesh.triangles), bm.MU, bm.LAM)
        fi, ci, X0f = jnp.asarray(cb.free_idx), jnp.asarray(cb.fixed_idx), jnp.asarray(X0.ravel())
        self.energy = lambda x, xc: base(X0f.at[fi].set(x).at[ci].set(xc).reshape(-1, 2))
        self.cb = cb
        self.plan = cb.hessian_plan()
        self.S1, self.xc = self.state("BuckleBeam_y1_Left_mesh4-50.txt")
        self.S2, xc2 = self.state("BuckleBeam_y1_Right_mesh4-50.txt")
        if np.abs(self.xc - xc2).max() > 1e-8:
            raise ValueError("the stored states have different end coordinates")

    def from_code(self, xy):
        Xc = np.asarray(xy, float).reshape(-1, 2)
        X = np.empty_like(Xc)
        X[self.perm] = np.stack([Xc[:, 1], -Xc[:, 0]], 1)
        return self.cb.x_of(X), self.cb.prescribed(X)

    def state(self, name):
        return self.from_code(np.loadtxt(self.D / name))

    def band(self, name):
        B = np.loadtxt(self.D / name, delimiter=",", ndmin=2)
        return np.array([self.from_code(B[:, j])[0] for j in range(B.shape[1])])

    def E(self, x):
        return float(self.energy(jnp.asarray(x), jnp.asarray(self.xc)))


# ---------------------------------------------------------------------------
# MATLAB screen output of PlaneStrain_Saddle_BITSS.m
# ---------------------------------------------------------------------------

MESSAGES = ("Equation solved", "No solution found", "fsolve stopped", "Solver stopped prematurely")


def parse_matlab_bitss(text):
    """Per distance step: fsolve iterations, evaluations (Func-count, the first included), the
    first line of fsolve's exit message, and the code's evaluation counter (printed as min_iter)."""
    steps, cur = [], None
    for line in text.splitlines():
        m = re.match(r"iteration number (\d+)", line)
        if m:
            cur = dict(step=int(m.group(1)), iterations=0, evaluations=0, message=None, counter=None)
            steps.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"\s+(\d+)\s+(\d+)\s+\S+", line)
        if m and cur["message"] is None:
            cur["iterations"], cur["evaluations"] = int(m.group(1)), int(m.group(2))
        elif cur["message"] is None and line.startswith(MESSAGES):
            cur["message"] = line.strip()
        m = re.match(r"min_iter ([\d.]+)", line)
        if m:
            cur["counter"] = int(float(m.group(1)))
    return steps


# ---------------------------------------------------------------------------
# 1. BITSS
# ---------------------------------------------------------------------------

VARIANTS = {"bitss_published": (False, 1e-6), "bitss_reset": (True, 1e-6),
            "bitss_opttol": (False, 1e-8), "bitss_reset_opttol": (True, 1e-8)}     # (counter per step, gtol)


def bitss(ab, count_per_step, gtol, c, refs):
    t0 = time.time()
    b = bitss_matlab(ab.energy, ab.S1, ab.S2, ab.plan, args=(jnp.asarray(ab.xc),), f=0.05, alpha=10.0, beta=0.1,
                     stop_fraction=0.05, count_per_step=count_per_step, gtol=gtol, log=log)
    out = dict(count_per_step=count_per_step, gtol=gtol, history=b.history, stages=b.stages, counts=b.counts,
               seconds=time.time() - t0, final_distance=b.distance, midpoint_energy=ab.E(b.midpoint),
               gradient_equivalents=gradient_equivalents(b.counts, ab.plan.n_colors))
    out["identified"] = M.identify(c, b.midpoint, refs)
    log(f"BITSS ({'counter per step' if count_per_step else 'one counter, as published'}, first-order tolerance "
        f"{gtol:g}): {len(b.stages)} steps, "
        f"final distance {b.distance:.6f} mm, images {b.history[-1]['E1']:.9f} / {b.history[-1]['E2']:.9f} mJ, "
        f"midpoint {out['midpoint_energy']:.9f}; Newton from the midpoint reaches {out['identified']['reached']}; "
        f"{sum(s['evaluations'] for s in b.stages)} evaluations; counts {b.counts}; {out['seconds']:.0f} s")
    return out


def matlab_final(ab, run_dir, c, refs):
    """The MATLAB run's last two images: the published code appends both images of every step to the
    pt1 *_Interm_* file (line 136 writes x2 there too), so they are its last two blocks."""
    n2 = 2 * len(ab.perm)
    P = np.loadtxt(run_dir / "BuckleBeam_y1_mesh4-50_BITSS_pt1_alpha10_beta01_dist005-005_re1e-8_iter3_Interm_dist0.txt")
    x1, x2 = ab.from_code(P[-2 * n2:-n2])[0], ab.from_code(P[-n2:])[0]
    mid = 0.5 * (x1 + x2)
    out = dict(E1=ab.E(x1), E2=ab.E(x2), distance=float(np.linalg.norm(x1 - x2)), midpoint_energy=ab.E(mid),
               identified=M.identify(c, mid, refs))
    log(f"  MATLAB run's final images: {out['E1']:.9f} / {out['E2']:.9f} mJ, distance {out['distance']:.6f} mm; "
        f"Newton from their midpoint reaches {out['identified']['reached']}")
    return out


def compare_history(ours, H, label):
    """Row by row with a reference history (stored file or a MATLAB run): the actual distance and E1."""
    n = min(len(H), len(ours))
    rows = [[i, float(H[i][1]), ours[i]["distance"], float(H[i][4]), ours[i]["E1"]] for i in range(n)]
    rel = [abs(ours[i]["distance"] - H[i][1]) / H[i][1] for i in range(n)]
    first = next((i for i in range(n) if rel[i] > 1e-3), None)
    log(f"  vs {label}: rows {len(ours)} / {len(H)}; first row with the actual distance more than 0.1 % apart: "
        f"{first}; final distance {ours[-1]['distance']:.6f} / {H[-1][1]:.6f}, "
        f"E1 {ours[-1]['E1']:.9f} / {H[-1][4]:.9f}")
    return dict(label=label, rows_distance_and_E1=dict(columns=["row", "reference distance", "distance",
                                                               "reference E1", "E1"], rows=rows),
                first_row_apart=first,
                largest_relative_distance_difference_before=float(max(rel if first is None else rel[:first], default=0.0)))


def compare_steps(stages, steps, label):
    """Iterations and evaluations per distance step, ours and MATLAB's."""
    same_ev = [s["evaluations"] == m["evaluations"] for s, m in zip(stages, steps)]
    first = next((i + 1 for i, ok in enumerate(same_ev) if not ok), None)
    log(f"  vs {label}: evaluations per step equal for steps 1-{(first or len(same_ev) + 1) - 1} "
        f"(first difference at step {first}); totals {sum(s['evaluations'] for s in stages)} / "
        f"{sum(m['evaluations'] for m in steps)}")
    for s, m in list(zip(stages, steps))[:12]:
        log(f"    step {s['step']:2d}: ours {s['iterations']:3d} its / {s['evaluations']:3d} evals ({s['status']}, "
            f"{'root' if s['root'] else 'not a root'});  MATLAB {m['iterations']:3d} / {m['evaluations']:3d} ({m['message']})")
    return dict(label=label, first_step_with_different_evaluations=first,
                steps=[dict(step=s["step"], ours=dict(iterations=s["iterations"], evaluations=s["evaluations"],
                                                      status=s["status"], root=s["root"]),
                            matlab=m) for s, m in zip(stages, steps)])


# ---------------------------------------------------------------------------
# 2. The band
# ---------------------------------------------------------------------------

def band(ab):
    D = ab.D
    nn = len(ab.perm)

    def descent(name):
        v = np.loadtxt(D / name)
        return v.reshape(-1, 2 * nn).T                  # MATLAB's reshape(v, 2 nnode, n)

    d1 = descent("BuckleBeam_y1_mesh4-50_EnergyDescent_BITSS1.txt")
    d2 = descent("BuckleBeam_y1_mesh4-50_EnergyDescent_BITSS2.txt")
    p1 = np.loadtxt(D / "BuckleBeam_y1_mesh4-50_BITSS_pt1_alpha10_beta01_dist005-005_re1e-8_iter3_dist0.txt")
    p2 = np.loadtxt(D / "BuckleBeam_y1_mesh4-50_BITSS_pt2_alpha10_beta01_dist005-005_re1e-8_iter3_dist0.txt")
    starts = {3: np.array([ab.from_code(d1[:, 29])[0], ab.from_code(0.5 * (p1 + p2))[0], ab.from_code(d2[:, 24])[0]]),
              15: refine_band(ab.band("BuckleBeam_y1_mesh4-50_NEB_N=7_EngDes_BITSS_kk=1e-5.txt"), ab.S1, ab.S2)}
    stored = {N: ab.band(f"BuckleBeam_y1_mesh4-50_NEB_N={N}_EngDes_BITSS_kk=1e-5.txt") for N in (3, 15)}
    out = {}
    for N, R0 in starts.items():
        cnt = Counts()
        t0 = time.time()
        Rb, stages = R0, []
        for climb, k, mi, mf in ((False, 1e-5, 5000, 50000), (True, 3e-5, 100, 100)):
            r = neb_matlab(ab.energy, ab.S1, ab.S2, Rb, ab.plan, args=(jnp.asarray(ab.xc),), k=k, climb=climb,
                           max_iter=mi, max_fev=mf, ftol=1e-6, xtol=1e-6, counts=cnt)
            Rb = r.images[1:-1]
            stages.append(dict(r.stages[0], energies=r.energies[1:-1].tolist()))
            log(f"  band N = {N}, {'climbing' if climb else 'no climbing'} (k = {k:g}): {r.stages[0]['iterations']} "
                f"iterations, {r.stages[0]['evaluations']} evaluations ({r.stages[0]['status']}), |F|^2 "
                f"{r.stages[0]['F_squared']:.2e}, highest image {r.energies.max():.12f} mJ")
        Es = [ab.E(x) for x in stored[N]]
        Eo = stages[-1]["energies"]
        out[N] = dict(stages=stages, counts=cnt.as_dict(), seconds=time.time() - t0,
                      gradient_equivalents=gradient_equivalents(cnt.as_dict(), ab.plan.n_colors),
                      stored_energies=Es, max_coordinate_difference_to_stored=float(np.abs(Rb - stored[N]).max()),
                      largest_energy_difference_to_stored=float(np.max(np.abs(np.array(Eo) - np.array(Es)))))
        log(f"  band N = {N}: highest image {max(Eo):.12f} (stored band {max(Es):.12f}); largest coordinate "
            f"difference to the stored band {out[N]['max_coordinate_difference_to_stored']:.2e} mm, largest energy "
            f"difference {out[N]['largest_energy_difference_to_stored']:.2e} mJ")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--authors-repo", type=Path, required=True)
    ap.add_argument("--matlab", nargs="*", default=[], metavar="VARIANT=DIR",
                    help="MATLAB runs of PlaneStrain_Saddle_BITSS.m to compare with, e.g. bitss_published=DIR")
    ap.add_argument("--parts", default=",".join(list(VARIANTS) + ["band"]))
    a = ap.parse_args()
    ab = AuthorsBeam(a.authors_repo)
    c = bm.Case(**R.CASES["flat"])
    refs = M.references("flat")
    log(f"authors' mesh: S1 {ab.E(ab.S1):.12f}, S2 {ab.E(ab.S2):.12f} mJ (stored 0.011286689375)")
    path = HERE / "results" / "matlab_route_flat.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out = {k: v for k, v in out.items() if k in list(VARIANTS) + ["band"]}
    out["setup"] = ("authors' mesh as printed, stored states and starting bands, a trust-region dogleg with the "
                    "exact Jacobian (reconfig.jax.second_order; not MATLAB's fsolve)")
    H = np.loadtxt(ab.D / HIST, delimiter=",")
    parts = a.parts.split(",")
    runs = {k: Path(v) for k, v in (m.split("=", 1) for m in a.matlab)}
    for key, (per_step, gtol) in VARIANTS.items():
        if key in parts:
            res = bitss(ab, per_step, gtol, c, refs)
            res["vs_stored"] = compare_history(res["history"], H, "stored history")
            run_dir = runs.get(key)
            if run_dir is not None:
                Hm = np.loadtxt(run_dir / HIST, delimiter=",", ndmin=2)
                steps = parse_matlab_bitss((run_dir / "matlab_output.txt").read_text())
                res["vs_matlab"] = dict(history=compare_history(res["history"], Hm, "MATLAB run"),
                                        steps=compare_steps(res["stages"], steps, "MATLAB run"),
                                        matlab_evaluations=sum(m["evaluations"] for m in steps),
                                        matlab_vs_stored=compare_history([dict(zip(COLUMNS, h)) for h in Hm], H,
                                                                         "stored history (MATLAB run)"),
                                        matlab_final=matlab_final(ab, run_dir, c, refs))
            out[key] = res
    if "band" in parts:
        out["band"] = band(ab)
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
