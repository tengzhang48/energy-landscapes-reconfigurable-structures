# Gingold discrete shell: verification

The model: `src/reconfig/models/gingold_shell.py`, a JAX port of our LAMMPS shell implementation (not public), which
implements the discrete shell of Gingold, Secord, Han, Grinspun and Zorin ("A Discrete Model for Inelastic
Deformation of Thin Shells", NYU, 2004). Results and every number with its command: `REPORT.md`.

| Script | What it checks | Needs |
|---|---|---|
| `compare_lammps.py` | energy and forces against our LAMMPS shell implementation on a plate, a cap and a cylinder patch (bending, membrane, both): 9 of 9 cases agree to about 1e-16 | a LAMMPS build with our shell fix (not public) |
| `invariance.py` | zero energy and force at the reference; invariance under rigid motion | |
| `plate_limit.py` | patch tests: uniform stretching gives E t and nu; uniform curvature gives the plate energy | |
| `benchmarks.py` | simply supported and clamped plates under pressure; pressurised sphere | |
| `clamped_plate.py` | where the discrete clamp acts (fixed rows inside vs straddling the edge) | |
| `hessian_check.py` | the sparse Hessian against `jax.hessian`, and the exact inertia | |

```bash
PYTHONPATH=src python verification/gingold_shell/compare_lammps.py --lmp <LAMMPS binary>   # or set LMP
```

Open points (see `REPORT.md`): the simply supported plate converges at first order; on irregular meshes the
bending energy has a bias of the order of the mesh distortion squared.
