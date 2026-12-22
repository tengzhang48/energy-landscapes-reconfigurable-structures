# Verification of the models

Each model in `reconfig.models` is checked here against the code it comes
from and against known solutions. These checks need external programs
(LAMMPS builds; give the binary by the environment variable `LMP` or as the
script says) or take minutes, so they are not part of `pytest`; their
outputs are kept in each folder's `results/`, and each folder's `REPORT.md`
gives every number with the command that produced it. The fast checks of
each model are in `tests/`.

| Model | Folder | Checked against |
|---|---|---|
| Gingold discrete shell (`reconfig.models.gingold_shell`) | [gingold_shell](gingold_shell/) | our LAMMPS shell implementation (not public; energy and forces to about 1e-16); invariance; patch tests of stretching and bending; plate and sphere benchmarks |
| bonded-particle rod (`reconfig.models.bpm_rod`) | [bpm_rod](bpm_rod/) | LAMMPS `bond_style bpm/rotational` (forces and torques to about 1e-15); energy model; cantilever against the elastica; buckling load against Euler |
| lattice shell (`reconfig.models.lattice_shell`) | [examples/cylinder_buckling](../examples/cylinder_buckling/) | the authors' Fortran code and its outputs (to 1e-9), in the example itself |
| capsule shell (`reconfig.models.axisym_shell`) | [axisym_shell](axisym_shell/) | derivatives and invariance; the spherical branch against the closed form; convergence of a dimpled state; loss of stability of the sphere; two opposite point forces at the poles |
| clamped dome (`reconfig.models.axisym_shell_clamped`) | [axisym_shell_clamped](axisym_shell_clamped/) | gradient and Hessian against finite differences and the dense Hessian; the strain-free rest state; further checks in its README |
| axisymmetric solid (`reconfig.models.axisym_solid`) | [axisym_solid](axisym_solid/) | a thick sphere under internal pressure against the closed form; volumetric locking; derivatives |
| discrete elastic rod (`reconfig.models.discrete_elastic_rod`) | [discrete_elastic_rod](discrete_elastic_rod/) | closed forms, invariance and the fold of a compressed beam (the authors' code is not public) |
| plane-strain triangles (`reconfig.models.plane_strain`) | [plane_strain](plane_strain/) | the authors' MATLAB element and stored states; closed forms and rigid motion; beam theory; Euler buckling |
| perforated lattice (`reconfig.models.holey_lattice`, `quadratic_plane_strain`) | [holey_lattice](holey_lattice/) | small-strain and geometry checks that use no result of the paper; the six-node triangle on the beam benchmark (scripts and `results/`, no report) |
| magnetic lattice (`reconfig.models.magnetic_lattice`) | [magnetic_lattice](magnetic_lattice/) | the authors' deposited code and logs; a LAMMPS run; closed forms; the reduction across the width |
| pin-jointed truss (`reconfig.models.pin_truss`) | [pin_truss](pin_truss/) | one bar against the closed form; derivatives against finite differences; energy and force at the prescribed poses |

The first versions of the shell and rod folders were written by two AI agents (GLM) from a written plan, then
reviewed and completed by Claude; each `REPORT.md` says which parts were redone in review and why, and each
`LOG.md` keeps the agent's working log.
