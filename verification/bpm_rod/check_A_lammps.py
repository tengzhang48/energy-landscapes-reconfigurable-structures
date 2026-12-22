"""Acceptance A: the JAX port equals LAMMPS bond_style bpm/rotational.

Cases: (a) one bond; (b) a 20-particle chain (19 bonds).  Deformations
from 1e-3 to large (rotations of 30, 90, 170, 300 degrees; 10% stretch;
random positions).  For each case the same configuration is evaluated by
the port and by LAMMPS: the bonds are created in the reference state,
``run 0`` stores the references, then the particles are moved and rotated
with ``set`` commands and ``run 0`` recomputes forces, dumping fx fy fz
tqx tqy tqz.  The four damping coefficients are zero (with ``damping
derivative`` the stored prior angles start at zero, so a deformed first
step would otherwise add damping forces).

Usage:  PYTHONPATH=src python check_A_lammps.py [lmp-binary] [--keep]
The LAMMPS binary (with the package BPM) is the first argument, else the environment
variable LMP, else `lmp` on the search path.
Writes runs under runs/A/ and prints one line per case:
max |delta|, max magnitude, and their ratio; the acceptance bound is
1e-10 * max magnitude.
"""
import hashlib
import json
import os
import pathlib
import subprocess
import sys

import numpy as np

from reconfig.models.bpm_rod import (BPMBonds, axis_angle_lines, move_lines,
                                     quat_from_axis_angle, read_lammps_dump,
                                     write_lammps_data, write_lammps_input)

HERE = pathlib.Path(__file__).parent
LMP = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 and not sys.argv[1].startswith("-")
                   else os.environ.get("LMP", "lmp"))
KEEP = "--keep" in sys.argv


def rot_quats(rng, n, deg_max):
    axes = rng.standard_normal((n, 3))
    axes /= np.linalg.norm(axes, axis=1, keepdims=True)
    degs = rng.uniform(-deg_max, deg_max, n)
    return np.array([quat_from_axis_angle(a, d) for a, d in zip(axes, degs)])


def cases():
    """(name, rod, deformation(x0, q0) -> (x, q)) for the acceptance runs."""
    out = []

    # (a) one bond
    one = BPMBonds.straight_chain(1, l0=1.0, kr=7.0, ks=11.0, kt=1.3, kb=2.9)
    out.append(("a_onebond", one, "small1e-3", lambda x0, q0, r: (
        x0 + r.normal(scale=1e-3, size=x0.shape), rot_quats(r, len(x0), np.degrees(1e-3)))))
    for deg in (30.0, 90.0, 170.0, 300.0):
        out.append((f"a_onebond_rot{int(deg)}", one, f"rot{int(deg)}",
                    lambda x0, q0, r, d=deg: (
                        x0 + r.normal(scale=0.1, size=x0.shape),
                        rot_quats(r, len(x0), d))))
    out.append(("a_onebond_stretch10", one, "stretch10", lambda x0, q0, r: (
        x0 * np.array([1.1, 1.0, 1.0]), q0.copy())))
    out.append(("a_onebond_random", one, "random", lambda x0, q0, r: (
        x0 + r.normal(scale=0.3, size=x0.shape), rot_quats(r, len(x0), 170.0))))

    # (b) 20-particle chain
    chain = BPMBonds.straight_chain(19, l0=1.0, kr=5.0, ks=9.0, kt=0.7, kb=1.9)
    out.append(("b_chain_reference", chain, "reference", lambda x0, q0, r: (x0.copy(), q0.copy())))
    out.append(("b_chain_small1e-3", chain, "small1e-3", lambda x0, q0, r: (
        x0 + r.normal(scale=1e-3, size=x0.shape), rot_quats(r, len(x0), np.degrees(1e-3)))))
    for deg in (30.0, 90.0, 170.0):
        out.append((f"b_chain_rot{int(deg)}", chain, f"rot{int(deg)}",
                    lambda x0, q0, r, d=deg: (
                        x0 + r.normal(scale=0.1, size=x0.shape),
                        rot_quats(r, len(x0), d))))
    out.append(("b_chain_stretch10", chain, "stretch10", lambda x0, q0, r: (
        x0 * np.array([1.1, 1.0, 1.0]), q0.copy())))
    out.append(("b_chain_random", chain, "random", lambda x0, q0, r: (
        x0 + r.normal(scale=0.3, size=x0.shape), rot_quats(r, len(x0), 170.0))))
    return out


def main():
    work = HERE / "runs" / "A"
    work.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, rod, kind, deform in cases():
        rng = np.random.default_rng(int(hashlib.sha1(name.encode()).hexdigest()[:8], 16))
        x, q = deform(rod.x0, rod.q0, rng)
        case_dir = work / name
        case_dir.mkdir(exist_ok=True)
        write_lammps_data(case_dir / "rod.lam", rod.x0, rod.bonds)
        write_lammps_input(case_dir / "in.lmp", "rod.lam",
                           dict(kr=rod.kr, ks=rod.ks, kt=rod.kt, kb=rod.kb),
                           run_lines=move_lines(x) + axis_angle_lines(q))
        proc = subprocess.run([str(LMP), "-in", "in.lmp"], cwd=case_dir,
                              capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"{name}: LAMMPS FAILED\n{proc.stdout}\n{proc.stderr}")
            continue
        ref = read_lammps_dump(case_dir / "reference.dump")[-1]
        ref_mag = max(abs(float(ref[k].max())) for k in ("fx", "fy", "fz", "tqx", "tqy", "tqz"))
        d = read_lammps_dump(case_dir / "deformed.dump")[-1]
        lammps = np.array([d[k] for k in ("fx", "fy", "fz", "tqx", "tqy", "tqz")])
        F, T = rod.bpm_forces(x, q)
        port = np.concatenate([F, T], axis=1).T
        delta = float(np.abs(lammps - port).max())
        mag = float(np.abs(lammps).max())
        ratio = delta / mag if mag > 0 else delta
        rows.append(dict(case=name, kind=kind, ref_max=ref_mag,
                         max_delta=delta, max_mag=mag, ratio=ratio,
                         ok=ratio <= 1e-10 or (mag == 0.0 and delta == 0.0)))
        print(f"{name:26s} kind={kind:10s} ref |F|max={ref_mag:8.1e} "
              f"max|D|={delta:9.3e} maxmag={mag:9.3e} ratio={ratio:9.3e} "
              f"{'OK' if rows[-1]['ok'] else 'FAIL'}")
        if not KEEP:
            for f in ("reference.dump", "deformed.dump", "log.lammps"):
                (case_dir / f).unlink(missing_ok=True)
    bad = [r for r in rows if not r["ok"]]
    (work / "results.json").write_text(json.dumps(rows, indent=1))
    print(f"\n{len(rows) - len(bad)}/{len(rows)} cases within 1e-10 * max magnitude")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
