# Log: the NYU shell in JAX

*Later moved from `examples/03_shell` to `verification/gingold_shell` (paths below are as written at the time).*

Format: what was done, what failed, what changed. Rules of the written plan:
port faithfully first, compare, improve only afterwards; label claims
MEASURED / READ / ESTIMATE.

## Implementation

- READ the whole plan; READ the source and the preprocessing script of our
  LAMMPS shell implementation (not public), its plate-limit derivation and
  check script, the existing
  `reconfig.jax` package (lbfgs, hessian, string) and example 02.
- Derivation of the dihedral: with unit face normals n1, n2 of the planes
  (v1,v2,v3) and (v2,v3,v4), the C++ branches give
  theta = sgn(r32.(n1 x n2)) * arccos(-(n1.n2)) (READ from the code). Since
  n1 x n2 is parallel to +-r32, r32.(n1 x n2) = +-|r32||n1 x n2| and
  theta = atan2(rhat32.(n1 x n2), -(n1.n2)) reproduces the C++ angle exactly
  for every non-degenerate configuration. Implemented as atan2 (JAX-smooth);
  equivalence against a literal transcription of the C++ branches is asserted
  in tests and in the LAMMPS cross-check.
- Implemented `src/reconfig/jax/models/` (`meshes.py`, `shell.py`): ShellMesh
  (outer vertices, orientation check, reference quantities), energy terms,
  element-file and LAMMPS-data writers, element node lists for the sparse
  Hessian.
- MEASURED (compare_lammps.py, results/lammps_comparison.txt): on the three
  cases of the note (regular plate, irregular cap, cylinder patch; bending /
  membrane / both), energy matches the LAMMPS fix to 8.4e-16 relative
  and forces to 3.9e-16 of max|F| (9/9 PASS). So the C++ hand-coded force is
  the exact gradient of the C++ energy (no finding against it), and the
  atan2 dihedral is equivalent as derived.
- Two operational findings, not model errors:
  - The default LAMMPS dump prints 6 significant digits; the first force
    comparison failed at 1e-6 until `format float %.17g` was set in
    write_dump.
  - With `fix_modify shell energy yes`, thermo pe = f_shell / n_atoms
    exactly (MEASURED, all cases). The fix's own global scalar f_shell is
    correct; only the aggregation into thermo pe is odd. Reported, not used.
  - `bond_style zero nocoeff` is rejected by this build ("Bond coeffs are
    not set"); plain `bond_style zero` + `bond_coeff 1 0.0` works.

Later (all numbers in REPORT.md, raw outputs in results/):

- B (invariance.py): PASS with margin; worst rigid-motion energy change
  1.4e-15 relative.
- C (plate_limit.py): first attempt reported nonsense membrane constants -
  my own bug: the shear formula missed the tensor-strain factor 4, and
  earlier I had divided by the bounding-box area of the sheared lattice
  (not the parallelogram). After fixing: membrane patch-exact (Y2D and nu
  to 1e-8, any mesh); bending Kirchhoff-exact on regular lattices (2-4e-5).
  Found and fixed a meshes.py bug: delaunay_plate jittered z as well (not a
  plate); it had silently produced 1e7-level bending "errors".
  FINDING (kept, model not changed): bending stiffness bias ~ O(jitter^2),
  h-independent, on irregular meshes.
- D (benchmarks.py): SS 98.4% of 0.00406 at n = 64; clamped 93.8% of
  0.00126 (slow - discrete rotation clamp); sphere 99.7%. An earlier
  icosphere had a vertex list that did not match its face list (mixed
  winding) and ndarray.resize inside the subdivision loop corrupted
  midpoints; rewritten with the canonical ordering and list-based
  subdivision. One GPU L-BFGS run failed once with "no downhill step"
  and could not be reproduced; CPU and later GPU runs agree.
- E (hessian_check.py): PASS at 1.7e-16; the inertia at shift 0 differs by
  one from the dense count because of the 6 rigid zero modes at rounding
  level - compared at a shift below the noise instead (this is the honest
  comparison; noted in the results file).
- Stretch (panter_cap.py): first attempt released the deep indented state
  and relaxed to rest - so no inverted minimum. Verified from the mirror
  image with small capped steps: not metastable at nu = 0.3 (the paper's
  Suppl. Note 9 chose nu = -0.3 so the cap has one). The mirror is an
  index-1 point; climbing reaches an index-1 point at E = 1103.7 mJ but
  stalls (|g|max 10.9 mJ/mm; near-degenerate landscape, rest lambda_1
  ~ 4e-9 of lambda_2). Newton (damped and undamped) also stalls near a
  nearly-singular fold (Hessian eigenvalue ~ 4e-5). String method not run:
  with one minimum there is no path to compute.
- REPORT.md written.
  Not finished: better discrete clamping for the plate benchmark, the exact
  cap transition state, FE comparison, the attribution.

## Review and completion by Claude (after GLM's work)

- Clamped plate: the slow convergence is where the discrete clamp acts (half a spacing
  inside the edge); straddling the edge converges at about second order (clamped_plate.py).
- Cap at nu = -0.3 (the paper's value): panter_cap_states.py finds A, B (index 1) and C
  (index 0), with descent from B ending in A and C, on four meshes; compared with Suppl.
  Fig. 13 in REPORT. At nu = +0.3 it confirms GLM's finding (no inverted state).
- nu = 0.3 had been asked for (by Claude, in the plan) without checking that the inverted
  state exists; the paper chose nu = -0.3 for that reason.
- Reran compare_lammps.py: identical to GLM's numbers.
