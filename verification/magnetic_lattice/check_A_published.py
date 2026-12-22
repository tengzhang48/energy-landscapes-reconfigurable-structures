"""Check A: the JAX lattice against the authors' published model files.

    PYTHONPATH=src python verification/magnetic_lattice/check_A_published.py <zenodo folder>

<zenodo folder> is the unpacked archive Magnetic_acutation.zip of Zenodo record
10.5281/zenodo.16934736 (it contains uniform-B-reconfiguration-simulations/). From the
authors' Abaqus mesh, ``reconfig.models.magnetic_lattice.build_lattice`` must give the
springs, masses and element volumes of their LAMMPS data file and, with the paper's
magnetisation table, the nodal magnetic forces of their four force files. The literal
transcription of their MATLAB loops (transcription.py) is compared on a sample of
elements, and the spring energy at the reference state with the first line of their log.

Writes results/check_A_published.json.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

import reconfig.jax  # noqa: E402,F401  (64-bit JAX)
import jax.numpy as jnp  # noqa: E402

from reconfig.models import magnetic_lattice as ml  # noqa: E402
import transcription as tr  # noqa: E402

MU, LAM, RHO = 0.72e6 / 1e2, 10 * 0.72e6 / 1e2, 2e3 / 1e2     # the MATLAB file's normalised values


def read_inp(path):
    lines = Path(path).read_text().splitlines()
    i = lines.index("*Node") + 1
    nodes = []
    while not lines[i].startswith("*"):
        nodes.append([float(v) for v in lines[i].split(",")[1:4]])
        i += 1
    i += 1
    els = []
    while i < len(lines) and not lines[i].startswith("*"):
        els.append([int(v) for v in lines[i].split(",")[1:9]])
        i += 1
    return np.array(nodes), np.array(els) - 1


def read_lammps_data(path):
    """Sections of the authors' data file as arrays (ids kept 1-based)."""
    sec, out = None, {}
    heads = {"Masses", "Bond Coeffs", "Improper Coeffs", "Atoms", "Bonds", "Impropers"}
    with open(path) as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s in heads:
                sec = s
                out[sec] = []
                continue
            if sec is not None:
                out[sec].append(s.split())
    return {k: np.array(v, dtype=float) for k, v in out.items()}


def read_force_file(path):
    d = np.loadtxt(path, skiprows=1)
    return d[:, 1]


def magnetisation_directions(X0, hexes, pattern):
    """Unit remanent directions per element: the table of the MATLAB file (angles in the x-z
    plane, by the x-coordinate of the element centre, strict inequalities)."""
    xc = X0[hexes].mean(axis=1)[:, 0]
    th = np.array([tr.magnetic_angles(x)[pattern] for x in xc])
    return np.stack([np.cos(th), np.zeros_like(th), np.sin(th)], axis=1)


def main(zenodo):
    base = Path(zenodo) / "uniform-B-reconfiguration-simulations"
    out = {}
    t0 = time.time()
    X0, hexes = read_inp(base / "matlab" / "creased_ribbon_3D_01mm_m03_t18c09_1207.inp")
    lat = ml.build_lattice(X0, hexes, MU, LAM, RHO)
    out["mesh"] = dict(nodes=int(X0.shape[0]), elements=int(hexes.shape[0]), bonds=int(lat.bonds.shape[0]))
    print(f"mesh: {X0.shape[0]} nodes, {hexes.shape[0]} hexahedra, {lat.bonds.shape[0]} merged springs "
          f"({time.time() - t0:.0f} s)")

    data = read_lammps_data(base / "lammps" / "Lmag-cw" / "creased_ribbon_3D_E2p1_rho2-cube-lattice.lam")
    # atoms: id mol type x y z (coordinates centred: x - Lx/2, z - Lz/2)
    atoms = data["Atoms"]
    order = np.argsort(atoms[:, 0])
    atoms = atoms[order]
    Lx, Lz = X0[:, 0].max() - X0[:, 0].min(), X0[:, 2].max() - X0[:, 2].min()
    xyz_data = atoms[:, 3:6]
    xyz_ours = X0 - np.array([Lx / 2, 0.0, Lz / 2])
    d_coord = float(np.abs(xyz_data - xyz_ours).max())
    out["coordinates_max_abs_diff"] = d_coord
    print(f"coordinates vs data file: max |diff| {d_coord:.2e} (printed with 10 decimals)")

    # masses: per-atom type -> mass (uniquetol with tol 1e-4 relative to the largest mass)
    mtype = dict((int(r[0]), r[1]) for r in data["Masses"])
    m_data = np.array([mtype[int(t)] for t in atoms[:, 2]])
    m_ours = np.asarray(lat.mass)
    d_mass = float(np.abs(m_data - m_ours).max())
    tol_mass = 1e-4 * m_ours.max() + 5e-9
    out["mass"] = dict(max_abs_diff=d_mass, tolerance=tol_mass, n_types=len(mtype), total_ours=float(m_ours.sum()),
                       total_data=float(m_data.sum()))
    print(f"masses: max |diff| {d_mass:.2e} (uniquetol merges within {1e-4 * m_ours.max():.2e}); "
          f"total {m_ours.sum():.6f} vs {m_data.sum():.6f}")

    # bonds: (id type i j) and coefficients (type K r0)
    kc = dict((int(r[0]), r[1]) for r in data["Bond Coeffs"])
    r0 = np.array([r[2] for r in data["Bond Coeffs"]])
    bd = data["Bonds"].astype(np.int64)
    pairs_data = np.sort(bd[:, 2:4] - 1, axis=1)
    k_data = np.array([kc[int(t)] for t in bd[:, 1]])
    key_d = pairs_data[:, 0] * X0.shape[0] + pairs_data[:, 1]
    bo = np.asarray(lat.bonds)
    key_o = bo[:, 0] * X0.shape[0] + bo[:, 1]
    same_set = (len(key_d) == len(key_o)) and np.array_equal(np.sort(key_d), np.sort(key_o))
    od, oo = np.argsort(key_d), np.argsort(key_o)
    k_ours = np.asarray(lat.k_bond)
    d_k = float(np.abs(k_data[od] - k_ours[oo]).max())
    tol_k = 1e-9 * np.abs(k_ours).max() + 5e-10
    out["springs"] = dict(same_pairs=bool(same_set), n_data=int(len(key_d)), n_ours=int(len(key_o)),
                          max_abs_diff_K=d_k, tolerance=tol_k, max_K=float(np.abs(k_ours).max()),
                          n_negative=int(np.sum(k_ours < -1e-9)), rest_length_max=float(np.abs(r0).max()),
                          n_types=len(kc))
    print(f"springs: same node pairs {same_set} ({len(key_d)} vs {len(key_o)}); max |K diff| {d_k:.2e} "
          f"(uniquetol 1e-9 x max K = {1e-9 * np.abs(k_ours).max():.1e}); rest lengths all {r0.max():g}; "
          f"{int(np.sum(k_ours < -1e-9))} springs with negative K")

    # impropers: (id type n1 n2 n3 n4), coeffs (type mu lambda v0 n5 n6 n7 n8)
    imp = data["Impropers"].astype(np.int64)
    ic = data["Improper Coeffs"]
    ic = ic[np.argsort(ic[:, 0])]
    conn = np.concatenate([imp[np.argsort(imp[:, 0])][:, 2:6], ic[:, 4:8].astype(np.int64)], axis=1) - 1
    same_conn = bool(np.array_equal(conn, hexes))
    d_v0 = float(np.abs(ic[:, 3] - np.asarray(lat.v0)).max())
    out["elements"] = dict(same_connectivity=same_conn, max_abs_diff_v0=d_v0,
                           mu=sorted(set(ic[:, 1].tolist())), lam=sorted(set(ic[:, 2].tolist())))
    print(f"elements: connectivity identical {same_conn}; max |v0 diff| {d_v0:.2e}; mu {set(ic[:, 1])}, "
          f"lambda {set(ic[:, 2])}")

    # reference spring energy against the log (PotEng per atom at step 0 of the compression run)
    E_ref = float(lat.spring_energy(jnp.asarray(xyz_data)))
    pe_log = 238.76287
    out["reference_energy"] = dict(spring_energy=E_ref, per_atom=E_ref / X0.shape[0], log_per_atom=pe_log,
                                   three_halves_G_V=1.5 * MU * float(np.sum(lat.v0)))
    print(f"spring energy at the data-file positions: {E_ref:.6f} = {E_ref / X0.shape[0]:.6f} per atom "
          f"(log: {pe_log}); 3/2 G V = {1.5 * MU * float(np.sum(lat.v0)):.6f}")

    # magnetic forces, four patterns
    names = ["flat", "left", "center", "right"]
    out["magnetic"] = {}
    for p, name in enumerate(names):
        f_pub = read_force_file(base / "matlab" / f"crease_ribbon_{name}_forcex.txt")
        c = np.asarray(lat.magnetic_coefficients(magnetisation_directions(X0, hexes, p)))
        c_print = np.where(np.abs(c) < 1e-10, 0.0, c)
        d = float(np.abs(c_print - f_pub).max())
        out["magnetic"][name] = dict(max_abs_diff=d, max_force=float(np.abs(f_pub).max()),
                                     n_nonzero=int(np.sum(f_pub != 0)))
        print(f"magnetic force file '{name}': max |diff| {d:.2e} (largest force {np.abs(f_pub).max():.3f}, "
              f"printed with 10 decimals)")
    # the lammps folders hold copies of three of them
    for case, name in [("Lmag-cw", "left"), ("Rmag-cw", "right"), ("Cmag-ccw", "center")]:
        a = read_force_file(base / "lammps" / case / f"crease_ribbon_{name}_forcex.txt")
        b = read_force_file(base / "matlab" / f"crease_ribbon_{name}_forcex.txt")
        out["magnetic"][f"{case}_copy_identical"] = bool(np.array_equal(a, b))

    # literal transcription of the MATLAB element loop on a sample of elements
    rng = np.random.default_rng(1)
    sample = rng.choice(hexes.shape[0], 400, replace=False)
    L, Nm, gint, vol = (np.asarray(a) for a in ml.element_integrals(X0[hexes[sample]]))
    worst = dict(ks=0.0, ms=0.0, v0=0.0, kme=0.0)
    for s, e in enumerate(sample):
        n = hexes[e]
        ks, ms, ve, kme = tr.element_lattice(X0[n, 0], X0[n, 1], X0[n, 2], RHO)
        ks_j = np.array([-L[s, a, b] for a, b in ml.PAIRS])
        worst["ks"] = max(worst["ks"], np.abs(ks - ks_j).max() / np.abs(ks).max())
        worst["ms"] = max(worst["ms"], np.abs(ms - RHO * Nm[s].sum(axis=1)).max() / ms.max())
        worst["v0"] = max(worst["v0"], abs(ve - vol[s]) / ve)
        worst["kme"] = max(worst["kme"], np.abs(kme - gint[s]).max() / np.abs(kme).max())
    out["transcription_sample"] = dict(n_elements=len(sample), **{k: float(v) for k, v in worst.items()})
    print("MATLAB transcription vs JAX on 400 elements: max rel diff " +
          ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))
    # the transcription's own magnetic-force loop over all elements, against the files
    t1 = time.time()
    fm = tr.magnetic_forces(X0, hexes, MU)
    for p, name in enumerate(names):
        f_pub = read_force_file(base / "matlab" / f"crease_ribbon_{name}_forcex.txt")
        fp = np.where(np.abs(fm[p]) < 1e-10, 0.0, fm[p])
        out["magnetic"][name]["transcription_max_abs_diff"] = float(np.abs(fp - f_pub).max())
    print("MATLAB transcription magnetic loop vs files: " +
          ", ".join(f"{n} {out['magnetic'][n]['transcription_max_abs_diff']:.1e}" for n in names) +
          f" ({time.time() - t1:.0f} s)")

    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "check_A_published.json").write_text(json.dumps(out, indent=1))
    checks = [
        ("coordinates", d_coord < 1e-6),
        ("same spring pairs", same_set),
        ("spring stiffnesses", d_k <= tol_k),
        ("masses", d_mass <= tol_mass),
        ("connectivity", same_conn),
        ("element volumes", d_v0 < 1e-8),
        ("reference energy vs log", abs(E_ref / X0.shape[0] - pe_log) < 1e-5),
    ] + [(f"magnetic forces {n}", out["magnetic"][n]["max_abs_diff"] < 1e-9) for n in names] \
      + [(f"transcription magnetic {n}", out["magnetic"][n]["transcription_max_abs_diff"] < 1e-9) for n in names] \
      + [("transcription element sample", max(worst.values()) < 1e-12)]
    print("\nchecks:")
    for n, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {n}")
    return out


if __name__ == "__main__":
    main(sys.argv[1])
