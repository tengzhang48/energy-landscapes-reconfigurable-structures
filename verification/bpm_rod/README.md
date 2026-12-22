# Bonded-particle rod: verification

The model: `src/reconfig/models/bpm_rod.py`, the rod of LAMMPS `bond_style bpm/rotational` (Alkuino,
Clemmer, Santangelo and Zhang, arXiv:2603.27279, 2026) in JAX: a faithful port of the force law and an energy
model whose forces come from automatic differentiation. Results and every number with its command:
`REPORT.md`.

| Script | What it checks | Needs |
|---|---|---|
| `check_A_lammps.py` | forces and torques against LAMMPS on one bond and a 20-particle chain, small to large rotations: 13 of 14 cases within 1e-10 (the 14th 3.2e-10, rounding through acos at 1e-3 rad) | LAMMPS with BPM |
| `check_B_energy.py` | the energy model: finite differences, invariance, agreement with the port to first order | |
| `check_C_cantilever.py` | cantilever under a tip load against the exact elastica (mu up to 10, N = 4 to 128) and linear theory | |
| `check_C_port.py` | the port's equilibrium and LAMMPS at it | LAMMPS with BPM |
| `check_E_hessian.py` | the sparse Hessian; buckling load of a column against Euler; index of straight and buckled states | |

```bash
PYTHONPATH=src python verification/bpm_rod/check_C_cantilever.py
```

The scripts write to `runs/` (not kept in git); copies of their results are in `results/`. Not done: twisting
and the onset of writhing.
