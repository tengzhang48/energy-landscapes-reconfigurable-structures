"""The JAX plane-strain model against the authors' MATLAB element, mesh and stored states.

    python verification/plane_strain/check_authors.py --authors-repo PATH

PATH is a clone of github.com/tengzhang48/Transition-State-and-Minimum-Energy-Path-of-Bistable-Elastic-Continua
(checked at commit 7ffa9d4). Without it only check 2 runs.

1. Mesh: ``beam_mesh(nx=99, ny=4, diagonal="up")`` against the authors' Abaqus file
   (nodes, triangles, vertex order), after rotating their frame (beam along y) into ours.
2. Element: the JAX energy, its gradient and Hessian against the literal NumPy
   transcription of the authors' element (authors_element.py) on random triangles
   with random nodal positions.
3. Stored states: the energies of the authors' stored states (stable states, BITSS
   images, NEB images) computed three ways (the transcription, and the JAX energy on
   their printed mesh and on the generated mesh) against the energies they stored.

Writes results/authors_check.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "src"))

import reconfig.jax  # noqa: E402,F401  (64-bit JAX)
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

import authors_element as ae  # noqa: E402
from reconfig.models.plane_strain import TriMesh, beam_mesh, energy_density, strain_energy  # noqa: E402

MU, LAM = 1.0, 3.0
DATA = Path("MATLAB/Example/Buckle_Beam_cp001/Data_Files")


def code_to_paper(Xc):
    """The authors' frame (beam along y) to ours (beam along x): x = y_code, y = -x_code."""
    Xc = np.asarray(Xc, float).reshape(-1, 2)
    return np.stack([Xc[:, 1], -Xc[:, 0]], 1)


def check_mesh(repo, out):
    Xc, Tc = ae.read_inp(repo / DATA / "BuckleBeam_y1_Left_mesh4-50.inp")
    Xp = code_to_paper(Xc)
    m = beam_mesh(100.0, 2.0, 99, 4, "up")
    d = np.linalg.norm(Xp[:, None, :] - m.X0[None, :, :], axis=2)
    perm = d.argmin(1)
    bij = len(set(perm.tolist())) == len(perm)
    ours = {tuple(sorted(t)): tuple(t) for t in m.triangles.tolist()}
    same_set = set(ours) == {tuple(sorted(perm[t])) for t in Tc}
    same_order = sum(tuple(perm[t]) in {ours[tuple(sorted(perm[t]))][k:] + ours[tuple(sorted(perm[t]))][:k]
                                        for k in range(3)} for t in Tc)
    r = dict(n_nodes=[len(Xc), m.n_nodes], n_triangles=[len(Tc), len(m.triangles)],
             max_node_distance_mm=float(d.min(1).max()), one_to_one=bool(bij),
             same_triangles=bool(same_set), same_vertex_order=int(same_order))
    ok = (len(Xc) == m.n_nodes and len(Tc) == len(m.triangles) and bij and same_set
          and same_order == len(Tc) and r["max_node_distance_mm"] < 1e-5)
    out.append(("mesh: generated 99 x 4 mesh is the authors' mesh", ok,
                f"{m.n_nodes} nodes, {len(m.triangles)} triangles, same triangles {same_set}, same vertex "
                f"order {same_order}/{len(Tc)}, largest node offset {r['max_node_distance_mm']:.1e} mm "
                "(their coordinates are printed to 9 digits)"))
    return r, Xp, Tc, perm, m


def random_triangles(n, seed=0):
    """Random counter-clockwise reference triangles and random current positions (det F > 0.05)."""
    rng = np.random.default_rng(seed)
    P0s, Ps = [], []
    while len(P0s) < n:
        P0 = rng.uniform(-1, 1, (3, 2))
        a2 = (P0[1, 0] - P0[0, 0]) * (P0[2, 1] - P0[0, 1]) - (P0[2, 0] - P0[0, 0]) * (P0[1, 1] - P0[0, 1])
        if abs(a2) < 0.05:
            continue
        if a2 < 0:
            P0 = P0[[0, 2, 1]]
        A = np.eye(2) + 0.6 * rng.standard_normal((2, 2))
        P = P0 @ A.T + 0.15 * rng.standard_normal((3, 2)) + rng.standard_normal(2)
        F = (P - P[2])[:2].T @ np.linalg.inv((P0 - P0[2])[:2].T)
        if np.linalg.det(F) < 0.05:
            continue
        P0s.append(P0)
        Ps.append(P)
    return np.array(P0s), np.array(Ps)


def check_element(out, n=2000, seed=0):
    P0s, Ps = random_triangles(n, seed)
    mesh = TriMesh(P0s.reshape(-1, 2), np.arange(3 * n).reshape(n, 3))   # n separate triangles

    def W_tri(p, G, A):
        F = jnp.einsum("ai,aj->ij", p.reshape(3, 2), G)
        return energy_density(F, MU, LAM) * A

    G, A = jnp.asarray(mesh.grad), jnp.asarray(mesh.area)
    p = jnp.asarray(Ps.reshape(n, 6))
    E = np.asarray(jax.jit(jax.vmap(W_tri))(p, G, A))
    g = np.asarray(jax.jit(jax.vmap(jax.grad(W_tri)))(p, G, A))
    K = np.asarray(jax.jit(jax.vmap(jax.hessian(W_tri)))(p, G, A))
    e_rel, f_rel, f_rel_tiny, k_rel = [], [], [], []
    for k in range(n):
        P0, P = P0s[k], Ps[k]
        E_ref, f_ref, K_ref = ae.element_energy_force_stiffness(P[:, 0], P[:, 1], P0[:, 0], P0[:, 1], MU, LAM)
        _, f_tiny, _ = ae.element_energy_force_stiffness(P[:, 0], P[:, 1], P0[:, 0], P0[:, 1], MU, LAM,
                                                         hessian_true=0, dh=1e-20)
        e_rel.append(abs(E[k] - E_ref) / abs(E_ref))
        f_rel.append(np.max(np.abs(-g[k] - f_ref)) / np.max(np.abs(f_ref)))
        f_rel_tiny.append(np.max(np.abs(-g[k] - f_tiny)) / np.max(np.abs(f_tiny)))
        k_rel.append(np.max(np.abs(K[k] - K_ref)) / np.max(np.abs(K[k])))
    # The complex step's truncation error is proportional to dh^2: doubling the
    # authors' step should multiply the difference by 4 (tested on the triangle
    # with the largest difference).
    kw = int(np.argmax(f_rel))
    P0, P = P0s[kw], Ps[kw]
    _, f_2h, _ = ae.element_energy_force_stiffness(P[:, 0], P[:, 1], P0[:, 0], P0[:, 1], MU, LAM,
                                                   hessian_true=0, dh=2e-5)
    ratio = (np.max(np.abs(-g[kw] - f_2h)) / np.max(np.abs(f_2h))) / f_rel[kw]
    r = dict(n_triangles=n, energy_max_rel_diff=float(max(e_rel)), force_max_rel_diff=float(max(f_rel)),
             force_max_rel_diff_tiny_step=float(max(f_rel_tiny)), force_diff_ratio_doubled_step=float(ratio),
             stiffness_max_rel_diff=float(max(k_rel)), stiffness_median_rel_diff=float(np.median(k_rel)))
    out.append(("element: energy equals the authors' element", r["energy_max_rel_diff"] < 1e-12,
                f"largest relative difference {r['energy_max_rel_diff']:.1e} over {n} random triangles"))
    out.append(("element: gradient equals the authors' complex-step force with a tiny step (dh = 1e-20)",
                r["force_max_rel_diff_tiny_step"] < 1e-12,
                f"largest relative difference {r['force_max_rel_diff_tiny_step']:.1e}"))
    out.append(("element: with the authors' dh = 1e-5 the force differs by the complex step's truncation",
                r["force_max_rel_diff"] < 1e-4 and 3.9 < ratio < 4.1,
                f"largest relative difference {r['force_max_rel_diff']:.1e} (most distorted random triangles); "
                f"doubling dh multiplies it by {ratio:.3f} (truncation error proportional to dh^2 gives 4)"))
    out.append(("element: Hessian agrees with the authors' complex-step stiffness to its accuracy",
                r["stiffness_max_rel_diff"] < 1e-4,
                f"largest relative difference {r['stiffness_max_rel_diff']:.1e} (median "
                f"{r['stiffness_median_rel_diff']:.1e}); their second derivative comes from real parts of "
                "complex steps of 1e-5, which carry rounding of about 1e-16/1e-10"))
    return r


def check_states(repo, Xp, Tc, perm, m, out):
    D = repo / DATA
    stored = np.loadtxt(D / "BuckleBeam_y1_mesh4-50_EnergyLandscape_N=15.txt", delimiter=",")
    neb = np.loadtxt(D / "BuckleBeam_y1_mesh4-50_NEB_N=15_EngDes_BITSS_kk=1e-5.txt", delimiter=",")
    states = [("S1 (Left)", np.loadtxt(D / "BuckleBeam_y1_Left_mesh4-50.txt")),
              ("S2 (Right)", np.loadtxt(D / "BuckleBeam_y1_Right_mesh4-50.txt")),
              ("BITSS image 1", np.loadtxt(D / "BuckleBeam_y1_mesh4-50_BITSS_pt1_alpha10_beta01_dist005-005_re1e-8_iter3_dist0.txt")),
              ("BITSS image 2", np.loadtxt(D / "BuckleBeam_y1_mesh4-50_BITSS_pt2_alpha10_beta01_dist005-005_re1e-8_iter3_dist0.txt"))]
    stored_E = [stored[0, 1], stored[1, 1], stored[2, 1], stored[3, 1]]
    stored_y = [stored[0, 0], stored[1, 0], stored[2, 0], stored[3, 0]]
    for k in range(15):
        states.append((f"NEB image {k + 1}", neb[:, k]))
        stored_E.append(stored[5 + k, 1])
        stored_y.append(stored[5 + k, 0])
    states.append(("BITSS midpoint", 0.5 * (states[2][1] + states[3][1])))
    stored_E.append(stored[4, 1])
    stored_y.append(stored[4, 0])
    Xc_ref, _ = ae.read_inp(D / "BuckleBeam_y1_Left_mesh4-50.inp")
    E_their_mesh = jax.jit(strain_energy(TriMesh(Xp, Tc), MU, LAM))
    E_gen_mesh = jax.jit(strain_energy(m, MU, LAM))
    rows = []
    worst = dict(transcription=0.0, jax_their_mesh=0.0, jax_generated_mesh=0.0, y_c=0.0)
    for (name, xy), Es, ys in zip(states, stored_E, stored_y):
        E_tr = ae.total_energy(xy, Xc_ref, Tc, MU, LAM)
        X = code_to_paper(xy)
        E_j1 = float(E_their_mesh(jnp.asarray(X)))
        Xg = np.empty_like(X)
        Xg[perm] = X
        E_j2 = float(E_gen_mesh(jnp.asarray(Xg)))
        y_c = float(X[55, 1])               # node 56 (1-based) of the authors' mesh; y_c = -x_code
        rows.append(dict(state=name, stored=Es, transcription=E_tr, jax_their_mesh=E_j1,
                         jax_generated_mesh=E_j2, y_c_stored=ys, y_c=y_c))
        worst["transcription"] = max(worst["transcription"], abs(E_tr - Es))
        worst["jax_their_mesh"] = max(worst["jax_their_mesh"], abs(E_j1 - Es))
        worst["jax_generated_mesh"] = max(worst["jax_generated_mesh"], abs(E_j2 - Es))
        worst["y_c"] = max(worst["y_c"], abs(y_c - ys))
    out.append(("stored states: the transcription gives the authors' stored energies",
                worst["transcription"] <= 1e-12,
                f"largest difference {worst['transcription']:.1e} mJ over {len(rows)} states (stored to 1e-12)"))
    out.append(("stored states: the JAX energy on the authors' mesh gives their stored energies",
                worst["jax_their_mesh"] <= 1e-12, f"largest difference {worst['jax_their_mesh']:.1e} mJ"))
    out.append(("stored states: the JAX energy on the generated mesh agrees to the mesh's printed precision",
                worst["jax_generated_mesh"] <= 1e-8,
                f"largest difference {worst['jax_generated_mesh']:.1e} mJ (reference nodes differ by up to "
                "2e-6 mm)"))
    out.append(("stored states: y_c is minus the code's x of node 56", worst["y_c"] <= 1e-11,
                f"largest difference {worst['y_c']:.1e} mm"))
    return dict(states=rows, largest_differences=worst)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--authors-repo", type=Path, default=None)
    a = p.parse_args()
    out, res = [], {}
    if a.authors_repo is not None:
        res["mesh"], Xp, Tc, perm, m = check_mesh(a.authors_repo, out)
    res["element"] = check_element(out)
    if a.authors_repo is not None:
        res["stored_states"] = check_states(a.authors_repo, Xp, Tc, perm, m, out)
        res["authors_commit"] = "7ffa9d4"
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "authors_check.json").write_text(json.dumps(res, indent=1))
    for name, ok, detail in out:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    sys.exit(0 if all(ok for _, ok, _ in out) else 1)


if __name__ == "__main__":
    main()
