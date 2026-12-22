# Magnetic lattice: verification

The model: `src/reconfig/models/magnetic_lattice.py`, the magnetic lattice of a hard-magnetic soft solid
(Ye, Li and Zhang, *Soft Matter* 17, 3560, 2021; energy density of Zhao, Kim, Chester, Sharma and Zhao,
*J. Mech. Phys. Solids* 124, 244, 2019) as used by Wang et al., *Device* 4, 100986 (2026). The reference is
the authors' published code (Zenodo record 10.5281/zenodo.16934736): a MATLAB file that turns an Abaqus
hexahedral mesh into springs, masses, element volumes and nodal magnetic forces, a LAMMPS input, and the custom
LAMMPS style `improper_style octa` for the volumetric term. The results, with every number and its script, are
below; the outputs are in `results/`.

| Script | What it checks | Needs |
|---|---|---|
| `transcription.py` | literal NumPy transcription of the authors' MATLAB loops and of `improper_octa.cpp` (the independent reference) | |
| `check_A_published.py` | from the authors' mesh: all 761,894 springs, the masses, element volumes and connectivity of their data file; their four magnetic force files; their logged energy of the reference state | the Zenodo record |
| `check_B_lammps.py` | energies and forces against LAMMPS on the authors' data file at a deformed state (springs, adhesion wall, gravity, applied magnetic forces) | the Zenodo record, a LAMMPS binary |
| `check_C_reduction.py` | the example's ribbon mesh equals the authors' ribbon mesh; with fewer elements across the width the energy of width-uniform deformations is unchanged | the Zenodo record |
| `check_D_closed_forms.py` | patch test (homogeneous deformations), plane-strain bending stiffness and its convergence, magnetic energy and torque of a rotated strip, magnetised cantilever, gradient | |
| `check_E_published_log.py` | the centre-peak state of the example against the authors' logged energy after relaxation | the Zenodo record; the state file `examples/magnetic_ribbon/results/states.npz` |
| `check_F_full_width.py` | that state relaxed in the authors' full-width model with y free: shape change, energy, logged energy | as check E; a GPU helps |
| `check_G_field_stage_width.py` | the zero-field states C and L in the authors' field-stage freedom (27 elements across, y frozen, x and z free at every node): energy released, node moves, index, lowest modes | the example's `results/states.npz` |

```bash
PYTHONPATH=src python verification/magnetic_lattice/check_A_published.py <unpacked Magnetic_acutation.zip>
PYTHONPATH=src python verification/magnetic_lattice/check_D_closed_forms.py
PYTHONPATH=src python verification/magnetic_lattice/check_E_published_log.py <unpacked Magnetic_acutation.zip> examples/magnetic_ribbon/results/states.npz
PYTHONPATH=src python verification/magnetic_lattice/check_G_field_stage_width.py
```

The published input itself cannot be run without compiling LAMMPS with `improper_octa.cpp`; check B runs every
other term of it with a standard LAMMPS build. The volumetric term is therefore not in check B: it is checked
against the transcription of `improper_octa.cpp` (element level, below). An independent check outside this
repository compiled lines 116-241 of the authors' `improper_octa.cpp` unchanged and compared 30 randomly distorted
elements with the model: volume to 5.9e-16, force to 1.7e-14 (relative).

## Results (every number with its script; outputs in `results/`)

Units are the code's (length 0.1 mm, energy 1e-10 J, stress 100 Pa).

**Element level** (`tests/test_magnetic_lattice.py`, 20 randomly distorted hexahedra): the JAX element integrals
equal the literal transcription to rounding (largest relative differences 8.7e-16 for the springs, 1.0e-15 for
the masses, 7.0e-16 for int dN/dX, 6.7e-16 for the volume; the test asserts 1e-12). The volume formula of
`improper_octa.cpp` equals the Gauss-point integral of det J: it is the exact volume of a trilinear element.
Volumetric force vs the C++ transcription 4.5e-16; volumetric stiffness vs MATLAB's `kpe` 1.0e-15.

**Check A** (24 s, 16 of 16 PASS): the same 761,894 spring pairs, stiffnesses within 1.88e-7 (the authors merge
them with `uniquetol`, tolerance 1.9e-7), all rest lengths 0, 75,784 negative stiffnesses; masses within 1.07e-5
(merging tolerance 5.6e-5); connectivity identical; volumes within 5.0e-10; reference spring energy
16,125,089.357 = 238.762872 per atom against the log's 238.76287 (= 3/2 G V); the four magnetic force files to
4.9e-11-6.9e-11 (printed to 1e-10), and to 4.8e-11-5.0e-11 by the transcription's own loop.

**Check B** (PASS; LAMMPS 30 Sep 2026, Update 1): springs 1.441974356507e+07 (relative difference 1.6e-14), wall
-2.907089585341e+01 (2.7e-15), gravity 1.013200375448e+02 (4.1e-15), applied magnetic forces 5.267976411440e+04
(3.3e-15); forces on 67,536 atoms to 4.8e-13 of 893. No build on our machine has `improper_style octa` (five
builds checked with `lmp -h`), so the published input cannot run as it is.

**Check C** (PASS): the example's 27-element-wide ribbon mesh equals the ribbon part of the authors' mesh (44,464
nodes within 3.7e-6, single-precision file; 35,802 identical elements); with the example's magnetisation rule on
the authors' coordinates the force files are reproduced at the 44,240 free nodes to 4.4e-11-7.8e-11. For random
width-uniform deformations, 1, 2 and 5 elements across give the energy of 27 to 3.3e-15 (lattice), 5.8e-16 (wall,
strength per node x 28/(n_y + 1)), 3.4e-16 (gravity), 6.2e-16 (magnetic).

**Check D** (62 s, 5 of 5 PASS): homogeneous deformations exact to 3.2e-12 (of 6958). Plane-strain bending
stiffness / E'I (E' = 4G(lambda+G)/(lambda+2G)), element length / layer height in mm:

| a / dz | segment, t = 0.18 mm | crease, t = 0.09 mm |
|---|---|---|
| 0.06 / 0.03 | 1.01008 | 1.04037 |
| 0.03 / 0.03 (authors' mesh) | 0.98731 | 0.94947 |
| 0.015 / 0.03 | 0.98164 | 0.92675 |
| 0.03 / 0.015 | 1.00247 | |
| 0.015 / 0.015 | 0.99679 | 0.98736 |
| 0.01 / 0.01 | 0.99855 | 0.99438 |
| 0.0075 / 0.0075 | | 0.99683 |

The fully integrated I1 term stiffens bending by about (G/E')(a/t)^2; the volumetric term, one J per element,
softens it by about (dz/t)^2; refining both converges. On the authors' mesh segments are 1.3 % and creases 5.1 %
softer than the continuum (kept: it is the published model). Rotated uniformly magnetised strip: energy and
torque equal -bGV cos and -bGV sin to 5.5e-16. Magnetised cantilever (b = 1e-6): tip force b G A exactly; tip
deflection / Timoshenko 0.9988, / Euler-Bernoulli 1.0091. Gradient vs central differences: 1.8e-8.

**Checks E and F**, the example's centre state on the authors' mesh:

| | spring energy per atom | ribbon I1 change | ribbon elastic energy |
|---|---|---|---|
| authors' log after 0.1 s of relaxation | 224.95455 (224.95439-224.95498 over the last 0.05 s) | 3,889.1 (log minus pads) | not logged |
| example state mapped (check E) | 224.95788 | 4,114.1 | 5,238.7 |
| relaxed in the full-width model, y free (check F) | 224.95463 | 3,894.2 | 4,879.8 |

Relaxation in the full-width model moves nodes by at most 0.021 mm (side segments 60.29 -> 60.08 deg, peak
2.401 -> 2.422 mm) and brings the logged energy within the log's spread. The pads contribute -936,447.9 in both.
With y free (the buckling stage), the one-element-wide state has 7.4 % more elastic energy than the full-width one
(no anticlastic bending). The state file of checks E and F is the example's `results/states.npz` (key `X_C`); the
runs recorded here used an identical copy (largest difference 1.9e-12).

**Check G** (131 s, 2 of 2 PASS), the field stage: in the authors' field-stage freedom (27 elements across, y frozen,
x and z free at every node; 88,480 unknowns) the copied zero-field states have the reduced model's energies (to
2e-8; the reduction is exact for width-uniform x and z). Relaxed with Newton, C releases 40.243 and L 35.780 code
units (0.8 % of the ribbon's elastic energy, 5,239), nodes move by at most 0.0016 mm, both stay minima, and the four
lowest eigenvalues equal the reduced model's divided by 28 (C: 0.00108, 0.03499, 0.07588, 0.08236 against 0.00108,
0.03499, 0.07589, 0.08237; L within 0.5 %). E(L) - E(C) is 1417.697 against 1413.234. Saddles and folds under field
are not tested in full width.
