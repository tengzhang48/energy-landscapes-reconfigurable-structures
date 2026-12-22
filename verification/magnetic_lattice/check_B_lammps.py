"""Check B: LAMMPS on the authors' data file against the JAX energy and forces.

    PYTHONPATH=src python verification/magnetic_lattice/check_B_lammps.py <zenodo folder> <lmp> [workdir]

The published input needs ``improper_style octa``, a custom style (improper_octa.cpp in the
Zenodo record) that no LAMMPS build on our machine contains; it cannot be run as published
without compiling LAMMPS. This check therefore runs an existing LAMMPS binary on the
authors' data file without the impropers, at a deformed configuration, with the other
terms of their input: ``bond_style harmonic`` (the springs), ``fix wall/lj93 zlo -1.0 0.25
0.10 1.0`` (adhesion), ``fix gravity 9.8e-4 vector 0 0 -1`` and ``fix addforce`` with their
left-pattern force file times b (cos phi, 0, sin phi), each with its energy switched on.
The volumetric term (the improper) is checked against the C++ transcription in check A and
in the tests.

Writes results/check_B_lammps.json.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
sys.path.insert(0, str(HERE))

import reconfig.jax  # noqa: E402,F401
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from reconfig.models import magnetic_lattice as ml  # noqa: E402
from check_A_published import MU, LAM, RHO, read_inp, read_lammps_data, read_force_file  # noqa: E402

B, PHI = 0.01, np.deg2rad(37.0)
WALL = (-1.0, 0.25, 0.10, 1.0)
GRAV = 9.8e-4


def deform(X, seed=0):
    """A smooth deformation of the centred positions, with the lowest node 0.09 above the wall."""
    rng = np.random.default_rng(seed)
    x, y, z = X[:, 0], X[:, 1], X[:, 2]
    s = x / 40.0
    Y = X.copy()
    Y[:, 0] = 0.8 * x + sum(rng.normal() * 1.5 / (k + 1) * np.sin((k + 1) * np.pi * s) for k in range(4))
    Y[:, 1] = y * (1 + 0.02 * np.cos(np.pi * s))
    Y[:, 2] = z + sum(rng.normal() * 3.0 / (k + 1) * np.cos((k + 1) * np.pi * s) for k in range(4)) \
        + 0.02 * rng.standard_normal(len(x))
    Y[:, 2] += (WALL[0] + 0.09) - Y[:, 2].min()
    return Y


def write_data(path, src, Y):
    """The authors' data file with new coordinates and without the impropers."""
    lines = Path(src).read_text().splitlines()
    out, sec = [], None
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        if s.endswith("impropers") and not s.startswith("Impropers"):
            out.append("0\timpropers")
        elif s.endswith("improper types"):
            out.append("0\timproper types")
        elif s in ("Improper Coeffs", "Impropers"):
            sec = "skip"
            i += 1
            continue
        elif s in ("Masses", "Bond Coeffs", "Atoms", "Bonds"):
            sec = s
            out.append(lines[i])
        elif sec == "skip":
            if s == "" or s[0].isdigit() or s[0] == "-":
                i += 1
                continue
            sec = None
            out.append(lines[i])
        elif sec == "Atoms" and s:
            p = s.split()
            a = int(p[0]) - 1
            out.append(f"{p[0]} {p[1]} {p[2]} {Y[a, 0]:.16e} {Y[a, 1]:.16e} {Y[a, 2]:.16e}")
        else:
            out.append(lines[i])
        i += 1
    Path(path).write_text("\n".join(out) + "\n")


INPUT = """units lj
dimension 3
atom_style molecular
boundary p p f
atom_modify map array
bond_style harmonic
read_data deformed.lam
variable mf1 atomfile forcex.txt
variable fx atom "{b}*v_mf1*cos({phi})"
variable fz atom "{b}*v_mf1*sin({phi})"
fix wall all wall/lj93 zlo {wz} {we} {ws} {wc}
fix_modify wall energy yes
fix grav all gravity {g} vector 0 0 -1
fix_modify grav energy yes
fix mag all addforce v_fx 0.0 v_fz
fix_modify mag energy yes
thermo_style custom step pe ebond f_wall f_grav f_mag
thermo_modify norm no format float %.16e
dump d all custom 1 forces.dump id fx fy fz
dump_modify d sort id format float %.16e
run 0
"""


def main(zenodo, lmp, workdir=None):
    base = Path(zenodo) / "uniform-B-reconfiguration-simulations"
    X0, hexes = read_inp(base / "matlab" / "creased_ribbon_3D_01mm_m03_t18c09_1207.inp")
    datafile = base / "lammps" / "Lmag-cw" / "creased_ribbon_3D_E2p1_rho2-cube-lattice.lam"
    forcefile = base / "matlab" / "crease_ribbon_left_forcex.txt"
    data = read_lammps_data(datafile)
    atoms = data["Atoms"][np.argsort(data["Atoms"][:, 0])]
    Xc = atoms[:, 3:6]
    Y = deform(Xc)
    tmp = Path(workdir) if workdir else Path(tempfile.mkdtemp())
    tmp.mkdir(parents=True, exist_ok=True)
    write_data(tmp / "deformed.lam", datafile, Y)
    shutil.copy(forcefile, tmp / "forcex.txt")
    (tmp / "in.check").write_text(INPUT.format(b=B, phi=PHI, wz=WALL[0], we=WALL[1], ws=WALL[2], wc=WALL[3], g=GRAV))
    run = subprocess.run([lmp, "-in", "in.check", "-log", "log.check", "-screen", "none"], cwd=tmp,
                         capture_output=True, text=True)
    if run.returncode != 0:
        raise RuntimeError(f"LAMMPS failed: {run.stdout[-2000:]} {run.stderr[-2000:]}")
    log = (tmp / "log.check").read_text().splitlines()
    k = next(i for i, l in enumerate(log) if l.split()[:2] == ["Step", "PotEng"])
    vals = [float(v) for v in log[k + 1].split()]
    lam_E = dict(pe=vals[1], bond=vals[2], wall=vals[3], gravity=vals[4], magnetic=vals[5])
    version = log[0]
    d = np.loadtxt(tmp / "forces.dump", skiprows=9)
    F_lmp = d[np.argsort(d[:, 0]), 1:4]

    # JAX: the same terms with the lattice built from the authors' mesh
    lat = ml.build_lattice(X0, hexes, MU, LAM, RHO)
    # the lattice uses the bond stiffnesses of the data file (merged by uniquetol in their file)
    kc = dict((int(r[0]), r[1]) for r in data["Bond Coeffs"])
    bd = data["Bonds"].astype(np.int64)
    bonds = jnp.asarray(bd[:, 2:4] - 1)
    kb = jnp.asarray(np.array([kc[int(t)] for t in bd[:, 1]]))
    c = jnp.asarray(read_force_file(forcefile))
    h = jnp.asarray([B * np.cos(PHI), 0.0, B * np.sin(PHI)])
    mass_type = dict((int(r[0]), r[1]) for r in data["Masses"])
    mass = jnp.asarray(np.array([mass_type[int(t)] for t in atoms[:, 2]]))

    def parts(x):
        dd = x[bonds[:, 0]] - x[bonds[:, 1]]
        return dict(bond=jnp.sum(kb * jnp.sum(dd * dd, axis=1)),
                    wall=ml.wall_lj93_energy(x[:, 2], *WALL),
                    gravity=ml.gravity_energy(x[:, 2], mass, GRAV),
                    magnetic=ml.magnetic_energy(x, c, h))

    x = jnp.asarray(Y)
    E = {k: float(v) for k, v in parts(x).items()}
    F = -np.asarray(jax.grad(lambda x: sum(parts(x).values()))(x))
    res = dict(lammps_version=version, lammps=lam_E, jax=E,
               rel_diff={k: abs(E[k] - lam_E[k]) / abs(lam_E[k]) for k in E},
               force_max_abs_diff=float(np.abs(F - F_lmp).max()), force_max=float(np.abs(F_lmp).max()),
               n_atoms=int(len(Y)))
    res["force_rel"] = res["force_max_abs_diff"] / res["force_max"]
    # the lattice built here (not the file's merged stiffnesses) at the same configuration
    res["jax_own_lattice_bond_energy"] = float(lat.spring_energy(x))
    print(version)
    for k in E:
        print(f"  {k:9s} LAMMPS {lam_E[k]: .12e}   JAX {E[k]: .12e}   rel diff {res['rel_diff'][k]:.1e}")
    print(f"  forces on {len(Y)} atoms: max |diff| {res['force_max_abs_diff']:.2e} (largest force {res['force_max']:.3e}, "
          f"relative {res['force_rel']:.1e})")
    print(f"  bond energy of the lattice built from the mesh (unmerged stiffnesses): {res['jax_own_lattice_bond_energy']:.12e}")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / "check_B_lammps.json").write_text(json.dumps(res, indent=1))
    ok = max(res["rel_diff"].values()) < 1e-10 and res["force_rel"] < 1e-10
    print(f"\n{'PASS' if ok else 'FAIL'}  LAMMPS and JAX agree (springs, wall, gravity, applied magnetic forces)")
    if not workdir:
        shutil.rmtree(tmp)
    return res


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
