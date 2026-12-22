"""Check C: the ribbon mesh of the example against the authors' mesh, and fewer elements across the width.

    PYTHONPATH=src python verification/magnetic_lattice/check_C_reduction.py <zenodo folder>

1. ``creased_ribbon_mesh(27)`` (examples/magnetic_ribbon/ribbon.py) must reproduce the
   ribbon part of the authors' Abaqus mesh (nodes between the two pad planes and the
   elements between them), and with the example's magnetisation table the nodal magnetic
   forces of the authors' four force files at the free nodes.
2. In the magnetic stage of the authors' input y is frozen, so the deformation is the same
   across the width. For such deformations a mesh with n_y elements across the width must
   give the same energy as the 27 of the authors' mesh: lattice energy, magnetic energy of
   each pattern, wall energy (strength per node scaled by 28 / (n_y + 1)) and gravity. The
   deformations used: random smooth fields x(X, Z), z(X, Z) and a y-stretch varying with
   X and Z, applied to the reference.

Writes results/check_C_reduction.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples" / "magnetic_ribbon"))
sys.path.insert(0, str(HERE))

import reconfig.jax  # noqa: E402,F401
import jax.numpy as jnp  # noqa: E402

import ribbon as rb  # noqa: E402
from reconfig.models import magnetic_lattice as ml  # noqa: E402
from check_A_published import read_inp, read_force_file  # noqa: E402


def smooth_field(seed, X):
    """A random smooth deformation of the reference X (centred), uniform across the width."""
    rng = np.random.default_rng(seed)
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    s = x / 40.0
    ux = sum(rng.normal() * 2.0 / (k + 1) * np.sin((k + 1) * np.pi * s + rng.uniform(0, 6)) for k in range(5))
    uz = sum(rng.normal() * 4.0 / (k + 1) * np.cos((k + 1) * np.pi * s + rng.uniform(0, 6)) for k in range(5))
    rot = 0.3 * np.sin(np.pi * s + rng.uniform(0, 6))       # rotation of the cross-section
    ey = 0.02 * rng.normal() * np.cos(2 * np.pi * s) + 0.01 * rng.normal() * z
    Y = np.empty_like(X)
    Y[:, 0] = 0.75 * x + ux - np.sin(rot) * z
    Y[:, 1] = y * (1.0 + ey)
    Y[:, 2] = uz + np.cos(rot) * z
    # lowest node just above the wall, so that the wall term is finite and many nodes feel it
    Y[:, 2] += (rb.WALL["z"] + 0.09) - Y[:, 2].min()
    return Y


def energies(r, X, h):
    x = jnp.asarray(X)
    out = dict(lattice=float(r.lat.elastic_energy(x)),
               wall=float(ml.wall_lj93_energy(x[:, 2], rb.WALL["z"], rb.WALL["eps"], rb.WALL["sigma"],
                                              rb.WALL["rc"], r.wall_weight)),
               gravity=float(ml.gravity_energy(x[:, 2], r.lat.mass, rb.GRAV)))
    for p in rb.PATTERNS:
        out[f"magnetic_{p}"] = float(ml.magnetic_energy(x, r.coeff[p], h))
    return out


def main(zenodo):
    base = Path(zenodo) / "uniform-B-reconfiguration-simulations"
    res = {}
    Xp, Hp = read_inp(base / "matlab" / "creased_ribbon_3D_01mm_m03_t18c09_1207.inp")
    # ribbon part of the published mesh: elements with centre between the pad planes
    xc = Xp[Hp].mean(axis=1)[:, 0]
    inside = (xc > 9.2) & (xc < 84.3)
    Hr = Hp[inside]
    nodes_r = np.unique(Hr)
    r27 = rb.Ribbon(n_y=27, mode="xyz")
    Xm = r27.X + np.array([rb.X_CENTRE, 0.0, rb.Z_CENTRE])
    # match nodes by coordinates (nearest node; the mesh file has single-precision coordinates)
    from scipy.spatial import cKDTree
    dist, nn = cKDTree(Xp[nodes_r]).query(Xm)
    match = np.where(dist < 1e-4, nodes_r[nn], -1)
    all_found = bool(np.all(match >= 0)) and len(nodes_r) == len(Xm) and len(np.unique(match)) == len(Xm)
    dmax = float(np.abs(Xp[match] - Xm).max()) if all_found else float("nan")
    # elements: same node sets
    set_p = {tuple(sorted(e)) for e in Hr.tolist()}
    set_m = {tuple(sorted(match[e])) for e in r27.hexes_np.tolist()} if all_found else set()
    same_elements = set_p == set_m
    res["mesh"] = dict(published_ribbon_nodes=int(len(nodes_r)), example_nodes=int(len(Xm)),
                       published_ribbon_elements=int(len(Hr)), example_elements=int(len(r27.hexes_np)),
                       all_nodes_matched=all_found, max_coordinate_diff=dmax, same_elements=bool(same_elements))
    print(f"ribbon part of the authors' mesh: {len(nodes_r)} nodes, {len(Hr)} elements; example mesh n_y = 27: "
          f"{len(Xm)} nodes, {len(r27.hexes_np)} elements; all matched {all_found}, max |dx| {dmax:.1e} "
          f"(single-precision mesh file); same elements {same_elements}")
    # magnetic forces at the free nodes against the published files: (a) the example mesh
    # (double-precision coordinates); (b) the example's magnetisation rule on the authors'
    # own (single-precision) coordinates, which isolates the rule
    res["magnetic_files"] = {}
    free = ~r27.fixed
    lat_p = ml.build_lattice(Xp[match], r27.hexes_np, rb.G, rb.LAM, rb.RHO)
    xc_p = Xp[match][r27.hexes_np].mean(axis=1)[:, 0]
    for p in rb.PATTERNS:
        f_pub = read_force_file(base / "matlab" / f"crease_ribbon_{p}_forcex.txt")
        c = np.asarray(r27.coeff[p])
        d = float(np.abs(c[free] - f_pub[match[free]]).max())
        th = np.array([rb.magnetisation_angle(x, p) for x in xc_p])
        cp = np.asarray(lat_p.magnetic_coefficients(np.stack([np.cos(th), 0 * th, np.sin(th)], axis=1)))
        dp = float(np.abs(np.where(np.abs(cp) < 1e-10, 0, cp)[free] - f_pub[match[free]]).max())
        res["magnetic_files"][p] = dict(example_mesh=d, authors_coordinates=dp, largest=float(np.abs(f_pub).max()))
        print(f"  magnetic force file '{p}' at the {int(free.sum())} free nodes: max |diff| {d:.2e} on the example "
              f"mesh, {dp:.2e} with the authors' coordinates (largest force {np.abs(f_pub).max():.1f})")

    # reduction: n_y = 1, 2, 5 against 27 for deformations uniform across the width
    h = jnp.asarray(ml.field_vector(0.01, np.deg2rad(37.0)))
    res["reduction"] = {}
    for n_y in (1, 2, 5):
        r = rb.Ribbon(n_y=n_y, mode="xyz")
        worst = {}
        for seed in range(3):
            E27 = energies(r27, smooth_field(seed, r27.X), h)
            En = energies(r, smooth_field(seed, r.X), h)
            for k in E27:
                if not (np.isfinite(En[k]) and np.isfinite(E27[k])) or E27[k] == 0.0:
                    rel = np.inf                       # a comparison that tests nothing fails
                else:
                    rel = abs(En[k] - E27[k]) / abs(E27[k])
                worst[k] = max(worst.get(k, 0.0), rel)
        res["reduction"][n_y] = worst
        print(f"n_y = {n_y} vs 27, largest relative difference over 3 deformations: " +
              ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
        if n_y == 1:
            ex = energies(r27, smooth_field(0, r27.X), h)
            res["example_energies_n27"] = ex
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "check_C_reduction.json").write_text(json.dumps(res, indent=1))
    mf = res["magnetic_files"].values()
    ok = all_found and same_elements and dmax < 1e-5 \
        and max(v["authors_coordinates"] for v in mf) < 1e-9 \
        and max(v["example_mesh"] / v["largest"] for v in mf) < 1e-4 \
        and all(max(w.values()) < 1e-10 for w in res["reduction"].values())
    print(f"\n{'PASS' if ok else 'FAIL'}  example mesh = authors' mesh; fewer elements across the width give the "
          "same energy for width-uniform deformations")
    return res


if __name__ == "__main__":
    main(sys.argv[1])
