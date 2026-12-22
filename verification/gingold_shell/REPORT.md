# The Gingold discrete shell in JAX: port, verification and first benchmarks

Implementer: GLM (an AI agent). Every
number below is labelled **MEASURED** (from a run of a script in this
directory; the raw output is in `results/`), **READ** (from the code,
file:line) or **ESTIMATE**. Scripts: `compare_lammps.py` (A), `invariance.py`
(B), `plate_limit.py` (C), `benchmarks.py` (D), `hessian_check.py` (E),
`clamped_plate.py` (D, review); the cap is now `examples/spherical_cap`. Tests: `tests/test_gingold_shell.py` (19 tests, CPU,
about 25 s). The model is the "Gingold discrete shell": a faithful JAX
port of our LAMMPS shell implementation (not public), the elastic model of Gingold, Secord, Han, Grinspun and Zorin,
"A Discrete Model for Inelastic Deformation of Thin Shells" (NYU, 2004; the
triangle shape operator on p. 5 and Koiter's bending energy on p. 6, with
phi(theta) = theta; checked against the paper in review). Implementation: `src/reconfig/models/gingold_shell.py` (renamed
from `shell.py`), meshes in `meshes.py`.

## A. Equivalence with the C++ (acceptance: energy rel <= 1e-10, force rel <= 1e-9)

Three meshes (regular flat plate 8x8; irregular spherical cap, R = 2,
alpha = 0.45, seeded; cylinder patch, R = 2, span = 0.9), each with a seeded
random 3D perturbation of 0.1 edge lengths, bending-only, membrane-only and
both. Energy read from the fix's global scalar, forces dumped with 17
digits, one serial LAMMPS run per case (two `run 0` passes: reference from
the undeformed data file, then `read_dump` to the perturbed state).

MEASURED (results/lammps_comparison.txt; E = 1000, nu = 0.3, t = 0.05):
all nine cases pass; worst energy relative difference **8.4e-16**, worst
force difference **3.9e-16 of max|F|**. The energy at the undeformed state
read 0.0 in every case.

Consequences (MEASURED + READ): the C++ hand-coded forces are the exact
gradient of the C++ energy (they agree with JAX automatic differentiation of
the ported energy to 4e-16, and the port's energies agree to 8e-16); the
hinge angle `atan2(rhat32.(n1 x n2), -(n1.n2))` used here is exactly the
C++ branch construction (READ, lines 803-814 of the source of our shell fix: the branches
give sgn(r32.(n1 x n2)) * arccos(-(n1.n2)), and n1 x n2 is parallel to
+-r32; also asserted against a literal transcription of the C++ in
`tests/test_shell.py`, tolerance 1e-12).

Operational findings (MEASURED, `compare_lammps.py`):
- the default LAMMPS dump prints 6 significant digits; without
  `format float %.17g` the force comparison saturates at 1e-6;
- with `fix_modify shell energy yes`, thermo `pe` equals `f_shell` divided
  by the number of atoms, exactly, in all cases (READ lines 76-80 of the source of our shell fix
  for the flags; the aggregation is a LAMMPS-side quirk; we read `f_shell`
  directly);
- this build rejects `bond_style zero nocoeff` ("Bond coeffs are not set");
  plain `bond_style zero` plus `bond_coeff 1 0.0` works.

## B. Invariance

MEASURED (results/invariance.txt; same meshes and perturbations as A):
E(X0)/Es = 0.98e-33 to 2.0e-33 and max|F(X0)|/Fs = 5.2e-19 to 1.3e-18 (Es
and Fs are natural energy/force scales), so energy and forces vanish at the
reference. Under a random rigid rotation and translation of the deformed
state the energy changes by <= **1.4e-15 relative** (limit 1e-12) and the
forces rotate with it to <= 4.4e-15 of max|F|.

## C. Continuum limit

Membrane patch test (uniform strain; energy density symmetrised in +-
eps so the remainder is O(eps^4)). MEASURED (results/plate_limit_membrane.txt):
on the regular 12x12 lattice and on jittered-Delaunay meshes (n = 16, 32),
for nu in = 0.3 and 0.45, the fitted 2D Young's modulus is
**Y2D = E t to 1.0e-8** and the fitted Poisson ratio is **nu to 1.0e-8**
(nu is free). The membrane is patch-exact element-by-element on arbitrary
triangles.

Bending patch test (z = x^T kappa x / 2, bending only, interior elements,
|kappa| = 1e-3), against w = (D/2)(tr kappa)^2 - D(1-nu) det kappa with
D = E t^3/(12(1-nu^2)). MEASURED (results/plate_limit_bending.txt), regular
24x24 equilateral lattice, six curvatures (cylinder, cylinder rotated 17
deg, sphere, saddle, twist, random), nu = 0.3 and 0.45: relative errors
**2.1e-5 to 4.0e-5**; fitted back out: **D_fit/D = 0.999976** (nu = 0.3),
0.999975 (nu = 0.45), **nu_fit = 0.299980 / 0.449978**. So the model
reproduces the full Kirchhoff plate bending with the input nu, both nu free.

Irregular meshes (results/plate_limit_convergence.txt), MEASURED: at
n = 32 the bending error grows with distortion: 4.5e-8 (jitter 0, exact
square grid) / 6.8e-4 (0.03) / 5.0e-3 (0.1) / 3.9e-2 (0.3) - roughly
quadratic in jitter; at fixed jitter 0.1 the error is h-independent within
noise (2.9e-3 to 5.1e-3 for n = 8 to 64, 3 seeds). The jitter-0 error is a
finite-slope floor, not a mesh error: it falls 4.5e-8 -> 2.8e-9 as kappa
drops 1e-3 -> 2.5e-4. **Finding**: the bending stiffness carries an
O(distortion^2), h-independent bias on irregular triangulations (a few
percent at strong distortion); membrane has no such bias.

## D. Benchmarks

All minimisations L-BFGS (`reconfig.jax.minimize`), the pressure a separate
work term (q times the volume under the surface; p times the enclosed
volume). MEASURED (results/benchmarks.txt; nu = 0.3, L = 1, E = 1e6,
t = 0.01, w/t ~ 0.1):

- simply supported plate, c = w D/(q a^4) -> 0.00406: 0.003417 (n = 4),
  0.003672 (8), 0.003840 (16), 0.003941 (32), 0.003977 (48), **0.003996
  (n = 64; 98.4% of the reference)**; at w/t = 0.02, c(64) = 0.004003, so
  geometric nonlinearity accounts for ~0.2%.
- clamped plate (boundary nodes fixed, first inner ring z = 0), c ->
  0.00126: 0.000215 (4), 0.000694 (8), 0.000962 (16), 0.001107 (32),
  0.001157 (48), **0.001182 (n = 64; 93.8%)** - converging, but slowly.
  *Cause (added in review by Claude, MEASURED, `clamped_plate.py`,
  results/clamped_plate.txt):* the test setup, not the model. c/c_ref
  follows (1 - 1/n)^4 (0.7638 vs 0.7725 at n = 16, 0.8784 vs 0.8807 at
  n = 32), the ratio for a clamped plate of span a - h: the two fixed rows
  act as a clamp half a spacing inside the edge. One change - the mesh
  shifted outward by h/2 so that the two fixed rows straddle the true edge
  - gives c/c_ref = 0.8608, 0.9628, 0.9895, 0.9966 for n = 5, 9, 17, 33
  (about second order; odd n so that a node sits at the centre).
- note (review): the simply supported plate also converges at about first
  order (errors 9.6, 5.4, 2.9, 1.6% for n = 8 to 64), although its
  support line is exact. A likely place is the boundary elements, whose
  boundary edges have no hinge; not investigated.
- pressurised closed sphere (icosphere), u_r / (p R^2 (1-nu)/(2 E t)) ->
  1: 0.937/0.982/**0.9972** (subdiv 1/2/3, nu = 0.3) and
  0.936/0.982/**0.9970** (nu = 0.45).

## E. Sparse Hessian

MEASURED (results/hessian.txt; cap, 227 nodes, 681 unknowns; SuperLU):
`SparseHessian` equals `jax.hessian` to **1.4e-16 / 1.7e-16 of max|H|** at a
mildly and a strongly perturbed configuration, and its exact inertia
(Sylvester, at a shift below the 6 rigid zero modes, which sit at rounding
level) matches the dense eigenvalue count: 53 vs 53 and 10 vs 10.

## Stretch: the Panter cap at nu = 0.3 (GLM's run; the cap is now the example `examples/spherical_cap`)

*Moved later:* GLM's `panter_cap.py` and its outputs are superseded by
`examples/spherical_cap/run.py --nu 0.3` and removed. The text below is GLM's record of its run.

`panter_cap.py` (E = 71000 MPa, t = 0.7984 mm, R = 151 mm, alpha = 0.2 rad,
**nu = 0.3**; irregular seeded cap, 1076 nodes, median edge 1.82 mm; edge
free to rotate with u_z = 0, apex fixed in x-y, as Suppl. Note 9).
MEASURED (results/panter_cap.json, panter_cap.png):

- displacement-controlled point indentation of the apex: limit point
  **F_max = 361.9 N at delta = 1.85 mm** (step 0.05 mm), then softening to
  F ~ 106 N near delta = 4.5 mm, then re-stiffening as the inverted cap is
  stretched against the rim;
- **no inverted local minimum exists at nu = 0.3**: the mirror image of the
  cap through the rim plane (E = 2125.8 mJ, apex z = 144.98 mm) is an
  index-1 point (softest eigenvalue -0.0041 against +1.99 next) and
  relaxes monotonically back to the rest state even with 0.02 mm capped
  L-BFGS steps (9011 iterations, E -> 0, apex z -> 151.000 mm). The paper's
  Suppl. Note 9 chose nu = -0.3 so that the cap has an inverted minimum, so
  this is consistent with its lattice choice, and matches the bending-nu
  dependence quantified in C;
- minimum-mode climbing from the mirror (exact sparse modes; a
  per-component dof = 1 Hessian plan handles the mixed rim constraints)
  reaches an **index-1 point at E = 1103.7 mJ** (apex z = 146.78 mm) with
  |g|max = 10.9 mJ/mm after 6000 steps - not fully converged; the landscape
  is nearly degenerate (the rest state's softest eigenvalue is ~4e-9 of the
  next). Downhill from there returns to rest (135 points, E -> 0).

Because there is no second minimum, a rest-to-inverted minimum-energy path
does not exist at nu = 0.3; the string method was therefore not run.

## Stretch, added in review by Claude: the Panter cap at nu = -0.3 against the paper (now `examples/spherical_cap`)

The paper's FE model used nu = -0.3, chosen "so that the spherical cap has an
inverted local minimum" (Suppl. Note 9). `examples/spherical_cap/run.py` (MEASURED,
examples/spherical_cap/results/panter_cap_<tag>.json; one extra constraint, the y
displacement of one rim node on the +x axis, removes the rigid rotation about
z and nothing else):

1. probe: the apex lowered in 0.1 mm steps (point displacement control; the
   paper used a hemispherical indenter), force F = -dE/dz_apex;
2. B: where F falls back through zero the probed state is a stationary point
   of the free cap; Newton steps on the exact sparse Hessian refine it, and its
   index is counted;
3. C: the deepest probed state released and relaxed; index counted;
4. the path: steepest descent from B, kicked both ways along its negative
   mode.

| mesh (nu = -0.3) | F_max (N) at z (mm) | B: E (N mm), z (mm), index | C: E (N mm), z (mm), index |
|---|---|---|---|
| 1076 nodes, jitter 0.3 | 349.1 at 1.31 | 917.6, -0.921, 1 | 852.0, -2.211, 0 |
| 2207 nodes, jitter 0.3 | 347.8 at 1.31 | 911.7, -0.920, 1 | 848.5, -2.200, 0 |
| 1076 nodes, regular | 345.0 at 1.31 | 906.3, -0.905, 1 | 832.7, -2.244, 0 |
| 2207 nodes, regular | 343.8 at 1.31 | 900.3, -0.902, 1 | 828.8, -2.234, 0 |
| paper, read off Suppl. Fig. 13 | about 350 near 1.2 | about 870, -0.89 | about 800, -2.28 |

z is the apex position from the rim plane (rest 3.01 mm). The descent from B
ends in A (E = 0) and in C on every mesh. The paper's values are read off its
figure (about +-15 N mm and +-0.05 mm). Positions and force agree; energies
are about 3.5% higher on the regular 2207-node mesh, 5-6% on the jittered
mesh (the shell's bending bias on irregular meshes, see C); refinement lowers
them by about 0.7% per step here.

At nu = +0.3 (results/panter_cap_nu+0.30_nr18.json and _nr26_j0.json) the
probe force never returns to zero and the cap released from z = -3.99 mm
springs back to its rest shape: no inverted state, as GLM found.

## Unfinished / open

- ~~Clamped plate converges slowly~~ resolved in review: the two fixed rows
  clamp half a spacing inside the edge; straddling the edge converges at
  about second order (see D). The simply supported plate's first-order
  convergence is still open.
- The exact transition state of the cap was not converged (|g|max ~ 11
  mJ/mm at the index-1 point); damped Newton and climbing both stall near a
  nearly-singular fold (Hessian eigenvalue ~ 4e-5 there, MEASURED in an
  interactive run). Compare with FE later, as planned.
- The irregular-mesh bending bias (C) deserves a closer look: per-element
  calibration or a distortion-robust variant could remove it; not attempted
  (port faithfully first).
- ~~Attribution to be confirmed~~ confirmed (Gingold et al. 2004; see the top).
- Stretch goal at nu = -0.3: done in review (above); the remaining gap is a
  few percent in energy against values read off the paper's figure; an FE
  run at nu = -0.3 and 0.3 would settle it.
