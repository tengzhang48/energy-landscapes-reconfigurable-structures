"""Acceptance C, last part: the ported force law and LAMMPS at a cantilever equilibrium.

mu = P L^2/(EI) = 1, N = 16 (the rod of check_C_cantilever.py). The energy
model's equilibrium is the start; damped dynamics with the ported force law
(``relax_port``) moves it to the port's own equilibrium; LAMMPS run 0 at
that state gives the forces and torques of bond_style bpm/rotational there.

Reported: how far the two equilibria are apart, the port's residual, and
LAMMPS's residual and its difference from the port at the same state.

Usage:  PYTHONPATH=src python check_C_port.py [lmp-binary]   (writes runs/C/port.json)
The LAMMPS binary is the first argument, else the environment variable LMP, else `lmp`
on the search path; if it is not found, the LAMMPS part is skipped.
"""
import json
import os
import pathlib
import shutil
import sys

import numpy as np

import jax.numpy as jnp
from check_C_cantilever import EI, HERE, L, Cantilever, lammps_residual
from reconfig.models.bpm_rod import exp_quat, read_lammps_dump, relax_port

LMP = pathlib.Path(sys.argv[1] if len(sys.argv) > 1
                   else os.environ.get("LMP", "lmp"))


def main():
    c = Cantilever(16)
    for mu in (0.25, 0.5, 0.75, 1.0):
        x, phi, _ = c.relax(mu * EI / L ** 2)
    P = EI / L ** 2
    q = np.asarray(exp_quat(jnp.asarray(phi)))
    loads = np.zeros_like(x)
    loads[-1, 1] = P
    F0, T0 = c.rod.bpm_forces(x, q)
    start_res = float(max(np.abs(np.asarray(F0)[1:] + loads[1:]).max() / P,
                          np.abs(np.asarray(T0)[1:]).max() / (P * L)))
    xp, qp, res = relax_port(c.rod, x, q, loads=loads, tol=1e-8 * P, steps=60000)
    Fp, Tp = c.rod.bpm_forces(xp, qp)
    port_res = float(max(np.abs(np.asarray(Fp)[1:] + loads[1:]).max() / P,
                         np.abs(np.asarray(Tp)[1:]).max() / (P * L)))
    out = dict(mu=1.0, N=16, tip_y_energy_model=float(x[-1, 1]), tip_y_port=float(xp[-1, 1]),
               max_position_diff=float(np.abs(xp - x).max()),
               port_residual_at_energy_equilibrium=start_res, port_residual_after_relax=port_res)
    print(f"energy-model equilibrium: tip y = {x[-1, 1]:.10f}; port residual there {start_res:.2e} "
          f"(relative to P and P L)")
    print(f"port equilibrium (damped dynamics): tip y = {xp[-1, 1]:.10f}; residual {port_res:.2e}; "
          f"max |dx| between the two equilibria = {out['max_position_diff']:.2e}")
    if shutil.which(str(LMP)):
        work = HERE / "runs" / "C" / "lammps_mu1_N16"
        f_rel, t_rel = lammps_residual(c.rod, xp, qp, P, work)
        d = read_lammps_dump(work / "deformed.dump")[-1]
        lam = np.stack([d[k] for k in ("fx", "fy", "fz", "tqx", "tqy", "tqz")], 1)
        port = np.concatenate([np.asarray(Fp), np.asarray(Tp)], 1)
        diff = float(np.abs(lam - port).max() / np.abs(lam).max())
        out.update(lammps_force_residual_over_P=f_rel, lammps_torque_residual_over_PL=t_rel,
                   lammps_vs_port_same_state=diff)
        print(f"LAMMPS run 0 at the port equilibrium: residual |F + load|/P = {f_rel:.2e}, |T|/(P L) = "
              f"{t_rel:.2e}; LAMMPS vs port forces and torques at this state: {diff:.1e} of the largest")
    (HERE / "runs" / "C").mkdir(parents=True, exist_ok=True)
    (HERE / "runs" / "C" / "port.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
