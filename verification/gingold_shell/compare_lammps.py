"""Cross-check the JAX Gingold discrete shell against our LAMMPS shell implementation (not public).

    PYTHONPATH=src python verification/gingold_shell/compare_lammps.py [--lmp BINARY] [--keep]

For three meshes (a regular flat plate, an irregular spherical cap, a cylinder
patch), each with a seeded random 3D perturbation of size 0.1 edge lengths,
the total energy and every force component of the JAX model are compared with
the LAMMPS shell fix (run 0, dumped fx fy fz, energy read from the fix's
global scalar). Each case runs bending only, membrane only, and both.

The LAMMPS input does two run-0 passes: the fix computes its reference
geometry at the first (the undeformed data file), then read_dump moves the
atoms to the perturbed configuration and the second pass reports energy and
forces. Requires a LAMMPS binary with this fix: --lmp, else the environment
variable LMP, else `lmp` on the search path. The environment variable SHELL_FIX
gives the name of the fix style in that binary.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))

import jax  # noqa: E402

jax.config.update("jax_enable_x64", True)

import jax.numpy as jnp  # noqa: E402

from reconfig.models import meshes  # noqa: E402
from reconfig.models.gingold_shell import (ShellMesh, shell_energy_terms,  # noqa: E402
                                       write_shell_elements, write_lammps_data)

E, NU, T = 1000.0, 0.3, 0.05
STYLE = os.environ.get("SHELL_FIX", "shell")

INPUT = """units lj
dimension 3
boundary f f f
atom_style molecular
atom_modify map yes
comm_modify cutoff {cutoff}
read_data {data}
bond_style zero
bond_coeff 1 0.0
pair_style zero 2.0
pair_coeff * *
fix shell all {style} {elements} membrane {membrane} bending {bending}
fix_modify shell energy yes
thermo_style custom step pe f_shell
run 0
print "E0 $(f_shell)"
read_dump {dump} 0 x y z
run 0
print "SHELL_ENERGY $(f_shell)"
print "PE_TOTAL $(pe)"
write_dump all custom {forces} id fx fy fz modify sort id format float %.17g
"""

DUMP_HEADER = """ITEM: TIMESTEP
0
ITEM: NUMBER OF ATOMS
{n}
ITEM: BOX BOUNDS ff ff ff
{lo[0]:.17g} {hi[0]:.17g}
{lo[1]:.17g} {hi[1]:.17g}
{lo[2]:.17g} {hi[2]:.17g}
ITEM: ATOMS id x y z
"""


def make_case(name, X0, tris, seed):
    mesh = ShellMesh(X0, tris)
    edge = float(np.median(mesh.L))
    rng = np.random.default_rng(seed)
    X = mesh.X0 + 0.1 * edge * rng.standard_normal(mesh.X0.shape)
    return mesh, X


def cases():
    X0, tris = meshes.regular_plate(8, 8)
    yield "regular_plate", *make_case("plate", X0, tris, seed=101)
    X0, tris = meshes.spherical_cap(R=2.0, alpha=0.45, n_rings=6, seed=11)
    yield "spherical_cap", *make_case("cap", X0, tris, seed=202)
    X0, tris = meshes.cylinder_patch(R=2.0, span=0.9, nx=8, ny=8)
    yield "cylinder_patch", *make_case("cyl", X0, tris, seed=303)


def run_lammps(lmp: str, workdir: Path, mesh, X, membrane: bool, bending: bool) -> dict:
    workdir.mkdir(parents=True, exist_ok=True)
    write_shell_elements(workdir / "m.elements", mesh, E, NU, T)
    write_lammps_data(workdir / "m.data", mesh.X0, triangles=mesh.triangles)
    lo, hi = mesh.X0.min(axis=0) - 1.0, mesh.X0.max(axis=0) + 1.0
    with open(workdir / "perturbed.dump", "w") as f:
        f.write(DUMP_HEADER.format(n=len(X), lo=lo, hi=hi))
        for i, p in enumerate(X):
            f.write(f"{i + 1} {p[0]:.17g} {p[1]:.17g} {p[2]:.17g}\n")
    inp = INPUT.format(style=STYLE, cutoff=4 * float(np.max(mesh.L)), data="m.data",
                       elements="m.elements", membrane="yes" if membrane else "no",
                       bending="yes" if bending else "no", dump="perturbed.dump",
                       forces="forces.dump")
    (workdir / "in.lammps").write_text(inp)
    out = subprocess.run([lmp, "-in", "in.lammps", "-log", "log.lammps"],
                         cwd=workdir, capture_output=True, text=True, timeout=600)
    if out.returncode != 0:
        raise RuntimeError(f"LAMMPS failed:\n{out.stdout[-3000:]}\n{out.stderr[-2000:]}")

    def scalar(tag):
        return float(re.findall(rf'^{tag} (\S+)$', out.stdout, re.M)[-1])

    lines = (workdir / "forces.dump").read_text().splitlines()
    atoms = lines.index("ITEM: ATOMS id fx fy fz") + 1
    arr = np.array([[float(v) for v in l.split()] for l in lines[atoms:]])
    F = arr[np.argsort(arr[:, 0].astype(int) - 1), 1:4]
    return dict(e0=scalar("E0"), e=scalar("SHELL_ENERGY"), pe=scalar("PE_TOTAL"), F=F)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--keep", action="store_true", help="keep the LAMMPS run directories")
    p.add_argument("--lmp", default=os.environ.get("LMP", "lmp"),
                   help="LAMMPS binary with the shell fix (default: $LMP, else lmp on the search path)")
    a = p.parse_args()
    root = HERE / "runs"
    rows = []
    print(f"{'case':16s} {'mode':9s} {'E_jax':>22s} {'rel |dE|':>10s} "
          f"{'max|dF|/max|F|':>14s}  pass")
    worst = 0.0
    for name, mesh, X in cases():
        for mode, flags in (("bending", dict(membrane=False, bending=True)),
                            ("membrane", dict(membrane=True, bending=False)),
                            ("both", dict(membrane=True, bending=True))):
            terms = shell_energy_terms(mesh, E, NU, T, **flags)
            e_jax = float(jax.jit(lambda X: sum(terms(X)))(jnp.asarray(X)))
            f_jax = -np.asarray(jax.jit(jax.grad(lambda X: sum(terms(X))))(
                jnp.asarray(X)))
            wd = root / f"{name}_{mode}"
            r = run_lammps(a.lmp, wd, mesh, X, **flags)
            assert abs(r["e0"]) <= 1e-9 * abs(e_jax) + 1e-12, (name, mode, r["e0"], e_jax)
            # With fix_modify energy yes, thermo pe = f_shell / n_atoms exactly
            # in this build (an energy_global_flag accounting quirk; recorded,
            # not relied on). The comparison uses the fix's own scalar.
            assert abs(r["pe"] * len(X) - r["e"]) <= 1e-8 * max(abs(r["e"]), 1.0), (name, mode, r)
            rel = abs(r["e"] - e_jax) / max(abs(e_jax), 1e-300)
            dF = np.max(np.abs(r["F"] - f_jax))
            fmax = max(np.max(np.abs(f_jax)), 1e-300)
            relf = dF / fmax
            ok = rel <= 1e-10 and relf <= 1e-9
            worst = max(worst, rel, relf)
            rows.append((name, mode, e_jax, r["e"], rel, relf, ok))
            print(f"{name:16s} {mode:9s} {e_jax:22.15e} {rel:10.2e} {relf:14.2e}  "
                  f"{'PASS' if ok else 'FAIL'}")
    results = HERE / "results"
    results.mkdir(exist_ok=True)
    with open(results / "lammps_comparison.txt", "w") as f:
        f.write(f"# E = {E}, nu = {NU}, t = {T}; perturbation 0.1 x edge (3D, seeded)\n")
        f.write(f"{'case':16s} {'mode':9s} {'E_jax':>24s} {'E_lammps':>24s} "
                f"{'rel |dE|':>10s} {'max|dF|/max|F|':>14s}\n")
        for name, mode, ej, el, rel, relf, ok in rows:
            f.write(f"{name:16s} {mode:9s} {ej:24.17e} {el:24.17e} {rel:10.2e} "
                    f"{relf:14.2e}  {'PASS' if ok else 'FAIL'}\n")
    if not a.keep:
        subprocess.run(["rm", "-rf", str(root)], check=False)
    print(f"\nworst energy rel diff / force rel diff: {worst:.2e}")
    if not all(r[-1] for r in rows):
        sys.exit(1)


if __name__ == "__main__":
    main()
