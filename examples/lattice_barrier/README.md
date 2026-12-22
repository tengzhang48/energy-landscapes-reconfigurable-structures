# A perforated elastomer lattice: what barrier does the switch cross?

[Q. Zhang, Shen, Garrad, Scarpa, Pirrera & Groh (2024)](https://doi.org/10.1016/j.tws.2024.112222)
pre-compress a square elastomer block with a 3 by 3 array of round holes (50.2 mm square, 40 mm
deep). Its ligaments buckle into a polarised pattern. Two opposite forces on the central hole then
switch it into a sheared pattern. They computed the switch with three-dimensional finite elements and
measured it. Their Table 2 gives, as the energy barrier, the work of the actuator up to the force
limit: 0.417 N mm (simulation) and 0.476 N mm (experiment) at a pre-compression u_a = 4 mm, and
0.927 and 1.002 N mm at 5 mm.

That work is not the energy barrier between the two states of the block without actuator force. This
example computes that barrier.

## What we computed

The model is two-dimensional plane strain with six-node triangles and a compressible neo-Hookean
material, with the geometry and material of the paper's Table 1. The bottom edge is fixed and the top
edge is a plate that can move sideways. The paper does not give the amplitude of its mould
imperfection; we seed 0.3 mm of a computed polarised mode ([SETUP.md](SETUP.md)).

At u_a = 4 mm we followed the actuated path by pseudo-arclength continuation. Its force limit is a
pitchfork. After it the force falls to zero again. That zero-force state S has exactly one unstable
direction, so it is a transition state of the block without actuator force. Descending from S both
ways reaches the polarised state A and a stable sheared state B ([LANDSCAPE.md](LANDSCAPE.md)).

![Energy along the actuated path and from A over S to B](results/landscape/landscape_t6full0p8a0p3_ua4_d1.png)

| (N mm) | 0.8 mm mesh | 0.5 mm mesh | change |
|---|---|---|---|
| E(A), polarised state | 12.923783 | 12.628822 | |
| E(S), transition state | 13.865376 | 13.602018 | |
| E(B), sheared state | 13.682468 | 13.445856 | |
| barrier A to B, E(S) − E(A), both bars | 0.941594 | 0.973196 | +3.4 % |
| barrier B to A, E(S) − E(B), both bars | 0.182909 | 0.156162 | −14.6 % |
| largest residual force at A, S, B (N) | 1.6e-12 | 8.8e-10 | |
| unstable directions at A, S, B | 0, 1, 0 | 0, 1, 0 | |

The paper counts one bar: its work is half of the pair work. In that convention:

| one bar | paper, simulation | paper, experiment | 0.8 mm | 0.5 mm |
|---|---|---|---|---|
| work to the force limit, u_a = 4 mm (N mm) | 0.417 | 0.476 | 0.4247 | 0.4298 |
| force limit, u_a = 4 mm (N) | 0.787 | | 0.788 | 0.787 |
| displacement at the force limit, u_a = 4 mm (mm) | 0.976 | | 1.030 | 1.045 |
| barrier A to B, u_a = 4 mm (N mm) | 0.463 (a) | not measured | 0.471 | 0.487 |
| barrier B to A, u_a = 4 mm (N mm) | 0.080 (a) | not measured | 0.091 | 0.078 |
| work to the force limit, u_a = 5 mm (N mm) | 0.927 | 1.002 | 0.778 | not obtained |
| force limit, u_a = 5 mm (N) | 1.252 | | 1.065 | not obtained |

(a) Not reported by the paper. We integrated the force of the paper's own simulation curve up to its
zero-force points.

What this shows:

- At 4 mm the barrier of the unloaded block is larger than the work to the force limit, by 11 % on
  the coarser mesh and 13 % on the finer one. The paper's own simulation curve gives the same ratio
  (1.11).
- The work to the force limit at 4 mm is 1.9 % (0.8 mm) and 3.1 % (0.5 mm) above the paper's curve.
- At 5 mm the force limit is 15 % and the work 16 % below the paper's curve (0.8 mm mesh).

## Known differences and limits

- The model is two-dimensional plane strain. The paper uses three-dimensional eight-node bricks
  (C3D8R). The differences in the table are not assigned to one cause.
- The imperfection amplitude of the paper is not known. The displacement at the force limit is 5.6 %
  above the paper's at 4 mm and 2.5 % below it at 5 mm. Nothing was fitted.
- Two meshes do not show convergence. The barrier from B back to A, a small difference of two large
  energies, changes by −14.6 % from the 0.8 mm to the 0.5 mm mesh.
- At 5 mm on the 0.5 mm mesh no start of the sheared branch was obtained; the cause is not
  established (`results/embedded_launch_attempt_*_ua5_*.json`).
- The experiment never returns to zero force, so it has no unloaded barrier to compare with.
- The index of the paper's zero-force state cannot be checked from its data.
- In the full 5 mm branch file, the coordinates of 77 of its 140 states were saved in single
  precision. The stored energies and forces are right: a few Newton steps recover them. `run.py`
  takes these steps for the one such state that it uses, and says so.
- Only one family of paths other than the descent was tried for a lower transition state.

## Run

From the repository root:

```sh
PYTHONPATH=src python examples/lattice_barrier/run.py            # both meshes, about 70 s, one CPU core
PYTHONPATH=src python examples/lattice_barrier/run.py --quick    # 0.8 mm mesh only, about 30 s
PYTHONPATH=src python examples/lattice_barrier/run.py --remesh   # also compare a new gmsh mesh with the stored one
```

`run.py` does not follow any path again. It puts the stored states back into the energy and computes
again the energies, the residual forces, the number of unstable directions and the barriers, on both
meshes. It checks four states of each force curve, the zero-force state at 5 mm, and the numbers that
the companion review prints (`expected.toml`). The comparisons with the paper have no PASS or FAIL,
because the models differ. It needs NumPy, SciPy and JAX. gmsh is needed only to make a mesh.

**Data of the paper, not included.** A few comparisons use the paper's curves. Their numbers come from the MATLAB figure
files of the authors' data set (University of Bristol, <https://doi.org/10.5523/bris.1n7g692ynrlht214cxm7yk77qi>). The data
set has its own terms of use, so it is not part of this repository. To use it, download the figure files and run

```bash
python verification/holey_lattice/extract_reference.py FILES.fig --out-dir verification/holey_lattice/reference_data
```

with `Fig3_NudgeTestExpFECompare_Pre4`, `Fig3_NudgeTestExpFECompare_Pre5`, `Fig4_EnergyBarrier`,
`FigAppendix1_PolarisedMode` and `FigAppendix1_ShearMode`. Without them `run.py` leaves out the comparison with the full
curves and still compares with the values printed in the paper. `prepare_case.py`, `inspect_paths.py`, `branch_switch.py`,
`landscape_paper_curve.py` and `verification/holey_lattice/small_strain_family.py` need the files.

## Which script made which result

Run times are those of the stored runs, one CPU core of a shared machine.

| Script | What it does; files in `results/` | Time |
|---|---|---|
| `mechanics.py`, `observed_arclength.py` | continuation used by the scripts below | |
| `convergence_case.py` | compression paths and preloaded states for the meshes (`compression_*`, `convergence_*`, `preloaded_*`) | path: 550 s (0.8 mm), 1750 s (0.5 mm) |
| `mesh_convergence.py` | mesh topology and ligament sizes (`mesh_family*.json`) | |
| `locate_bifurcation.py`, `seed.py` | first bifurcation of the perfect lattice and the seed from its mode | |
| `symmetric_search.py`, `find_polarised.py` | polarised equilibria of the perfect lattice (`symmetric_trial*`, `polarised_trial*`) | |
| `inspect_paths.py` | compression paths against the paper's Fig. A.1 (`compression_comparison.json`) | |
| `prepare_case.py` | preloaded states (`preloaded_shared_*`, `preload_validation_*`) | |
| `actuate.py`, `scan_actuated.py` | actuated path before the pitchfork and where it loses stability (`actuated_*`) | 1200 s (0.8 mm), 800 s (0.5 mm) |
| `branch_switch.py` | the pitchfork, the sheared branch and the zero-force state (`embedded_*`, `actuated_*_branched_*`, `nudge_convention_*`, `mapped_seed_*`) | 900 s (0.8 mm), 1100 s (0.5 mm) |
| `released.py` | unstable directions of the zero-force state (`released_*.json`) | 10 s |
| `free_landscape.py` | first descents without actuator force; they stalled (`unforced_descent_*`) | |
| `landscape_descent.py`, `landscape_newton.py` | damped Newton descents from S (`landscape/descent_*`) | 100 to 1700 s each |
| `landscape_continue.py` | cross-check of B by continuation (`landscape/continue_forward_*`) | 500 s (0.8 mm), 1600 s (0.5 mm) |
| `landscape_string.py`, `landscape_refine_top.py` | string between A and B and Newton from its top images (`landscape/string_*`) | 3200 s |
| `landscape_checks.py`, `_quadrature.py`, `_mirror.py`, `_perp_relax.py`, `_mep_check.py`, `_paper_curve.py`, `_probe.py` | the checks of `LANDSCAPE.md` | |
| `landscape_summary.py`, `landscape_figure.py` | summaries, stored states and figures (`landscape/landscape_*`) | |
| `pack_run_inputs.py` | the compact inputs of `run.py` (`run_inputs/`) from the full branch files | |

`force_work_comparison_ua4_t6.json`, `symmetric_fundamental_modes.json` and
`unforced_descent_diagnostics_*.json` were written by one-off commands that are not kept.

Run logs are not kept, except the one that `LANDSCAPE.md` cites. In the stored JSON files a
machine-specific folder at the start of a path is written as `<repo>`; no number was changed.

## Large files

Path files and checkpoints (about 920 MB) are not in the repository. They are listed with size and
SHA-256 in `results/LARGE_FILES_NOT_IN_GIT.txt` and `results/landscape/LARGE_FILES.txt`, and are kept
by the authors. `results/run_inputs/` holds what `run.py` needs from them: the two meshes and, for
three branches, the force curve with the full state at four points. Most `landscape_*` scripts and
`released.py` need the full branch files.
