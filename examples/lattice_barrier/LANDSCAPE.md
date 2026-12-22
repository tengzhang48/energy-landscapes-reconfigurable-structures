# Released energy landscape at u_a = 4 mm

This completes the landscape that `SETUP.md` left open: which stable states the verified zero-force
state connects, their energies, and the barriers in both directions. The model is that of the
actuated path, unchanged (plane-strain T6, compressible neo-Hookean, Table 1 geometry and material,
seed -0.3 mm, shared top plate, u_a = 4 mm). Nothing was fitted. `README.md` summarises the example;
`run.py` recomputes the energies, barriers and counts below from the stored states.

## Result

The zero-force state S of the actuated path is an index-one saddle of the released (unforced) lattice.
Its two descent directions end in the polarised start **A** and a stable sheared state **B**. B lies on
the actuated branch itself: it is the next zero-force state after S (continuation check below).

| 0.8 mm mesh | E (N mm) | s (mm) | u_n = s/2 (mm) | u_s (mm) | max\|g\| (N) | Sturm counts | min J |
|---|---|---|---|---|---|---|---|
| A, polarised minimum | 12.923782549046 | 0 | 0 | 0 | 9.0e-13 | [0, 0, 0] | 0.9335 |
| S, saddle (zero force) | 13.865376267591 | 2.191515 | 1.095757 | 8.7405 | 1.6e-12 | [1, 1, 1] | 0.9396 |
| B, sheared minimum | 13.682467595205 | 4.052551 | 2.026276 | 9.9585 | 1.1e-12 | [0, 0, 0] | 0.9461 |

Barriers (pair work = energy change; Table 2's single-bar convention is half of it, because each bar
moves by u_n = s/2):

| 0.8 mm mesh | pair work (N mm) | single-bar (N mm) |
|---|---|---|
| barrier A -> B, E(S) - E(A) | 0.941594 | 0.470797 |
| barrier B -> A, E(S) - E(B) | 0.182909 | 0.091454 |
| E(B) - E(A) | 0.758685 | 0.379343 |
| work to the force limit (Table 2's quantity) | 0.849378 | 0.424689 |
| work to the displacement limit | 0.945834 | 0.472917 |

B is metastable: 0.759 N mm above A, held by a barrier one fifth of the forward one. By the exact mirror
symmetry of mesh, seed and supports, B's mirror image (u_s = -9.96 mm) is an equal minimum with an equal
saddle (checked: energies equal to 5e-14 N mm, mirror B has Sturm counts [0, 0, 0]).

## The paper's "barrier" against the barrier of the unloaded structure

Table 2 reports the area under the one-bar F_n-u_n curve up to the **force limit** (FE 0.417, experiment
0.476 N mm at u_a = 4 mm). That is the actuator work needed to reach the force-controlled instability,
not the energy barrier of the unloaded structure, E(S) - E(A).

- In this model the work to the force limit is 0.424689 N mm (single-bar) and the unloaded barrier is
  0.470797 N mm: the barrier is 10.9 % larger (ratio 1.109). At the force limit the energy is still
  0.0922 N mm (pair) below E(S); the work to the force limit is the energy needed to make the loaded
  state unstable, not the energy needed to cross S.
- **The paper's own FE curve says the same.** Our extraction of Fig. 3 (u_a = 4 mm) contains the whole FE
  path, with a descending zero (u_n 1.0169 mm, shear 7.92 mm) and an ascending zero (u_n 1.8216 mm,
  shear 9.10 mm, the stable sheared state ES1). Integrated in path order with the paper's trapezoid rule:
  area to the force limit 0.416876 N mm (Table 2's 0.417); area to the first zero, i.e. the unloaded
  barrier A -> B, **0.462826 N mm**; reverse barrier B -> A **0.079596 N mm**. Ratio barrier / force-limit
  work 1.110, against 1.109 here. (The index of the paper's zero state cannot be checked from published
  data; it is identified with S by the same curve structure.)
- Model against the paper's FE, single-bar, A -> B: 0.470797 against 0.462826 N mm (+1.7 %); B -> A
  0.091454 against 0.079596 N mm (+14.9 %). These compare a 2D plane-strain model with a 3D C3D8R model;
  they are differences, not passes.
- The experiment never returns to F_n = 0 after its force limit (paper p. 6; checked in the data), so no
  experimental unloaded barrier exists. The measured 0.476 N mm is work to the force limit.
- The area to the displacement limit (the paper's "displacement-controlled barrier") is 0.472917 N mm
  here, 0.45 % above the unloaded barrier, because the displacement-limit state lies only 0.0043 N mm
  above S. It is close to, but not the same as, the barrier.

## Method

- **Why the first descent stalled.** `reconfig.jax.lbfgs` caps the Euclidean norm of the whole step at
  `max_step` (0.02 mm). S and A are 485 mm apart in that norm (14,713 unknowns), so capped L-BFGS needs at
  least 24,000 iterations; the 800 tried first moved it 6.2 mm. That energy drop (about 0.001 N mm)
  equals 0.5 x 5.15e-5 N/mm x 6.2^2 mm^2: the descent never left the quadratic neighbourhood of S.
- **Descent used here** (`landscape_newton.py`, `landscape_descent.py`): trust-region damped Newton on the
  released energy with its exact sparse Hessian. Each step solves (K + sigma I) p = -g with K + sigma I
  positive definite (inertia of a symmetric-pivot LU) and |p| <= delta (Euclidean; 5 mm cap, B side also 1 mm); the step is
  accepted if the energy falls (ratio >= 0.1) and every T6 quadrature Jacobian stays positive. This is a
  backward-Euler step of the gradient flow with time step 1/sigma; near a minimum it becomes Newton's
  method. Start: S kicked by 0.05 mm along +-(negative mode). Tested first on known double wells.
- **Cross-check by continuation** (`landscape_continue.py`): the pseudo-arclength corrector of the actuated path, unchanged,
  forward from S. The force falls to -0.153 N and returns to zero at s = 4.0525 mm; relaxing that state
  gives B again (Euclidean distance 1.3e-10 mm).

## Checks (fixed before the runs)

| check | tolerance | result | status |
|---|---|---|---|
| A is a released minimum | max\|g\| <= 2e-8 N, J > 0, Sturm [0,0,0] | 9.0e-13 N, 0.9335, [0,0,0] | met |
| B is a released minimum | same | 1.1e-12 N, 0.9461, [0,0,0] | met |
| minus-side end is A | (identification) | Euclidean distance 1.1e-12 mm, dE 9e-15 N mm | same state |
| energy identity A -> S on the branch | 0.01 % | +0.0031 % (0.5 mm: +0.0025 %) | within |
| A and B at 0.5 mm are released minima | as above | 8.8e-10 / 6.7e-11 N, [0,0,0] both | met |
| no fitting; geometry, material, seed, u_a unchanged | - | the `selected_model` of the actuated path, same flags and preload | met |

Identifications (same state or not; distances are Euclidean in (x, s)): minus-side end and A, 1.1e-12 mm;
continuation zero and B, 1.3e-10 mm (0.5 mm: 4.8e-8 mm); 1 mm and 5 mm descents' B, 1.3e-10 mm; string
top images after Newton and S, 6e-11 to 2.5e-10 mm.

Further comparisons, no tolerance fixed in advance (reported as differences):

- Energy identity S -> B on the continuation: trapezoid +0.092 %; cubic-spline quadrature of the same
  states -0.0001 % (the trapezoid rule is the cause; A -> S: trapezoid -0.0031 %, spline -0.00005 %).
- Mirror twins of B and S: energy differences -4.6e-14 and -1.4e-14 N mm.

## 0.5 mm mesh (29,997 unknowns)

The same descent from the verified 0.5 mm zero state ends in A (Euclidean distance 3.1e-6 mm to the
branch's A) and in a stable sheared B.

| 0.5 mm mesh | E (N mm) | s (mm) | u_s (mm) | max\|g\| (N) | Sturm counts | min J |
|---|---|---|---|---|---|---|
| A | 12.628821674071 | 0 | 0 | 8.8e-10 | [0, 0, 0] | 0.9352 |
| S | 13.602017795794 | 2.269200 | 8.8876 | 1.9e-12 | [1, 1, 1] | 0.9381 |
| B | 13.445855512837 | 4.037638 | 9.9735 | 6.7e-11 | [0, 0, 0] | 0.9435 |

| 0.5 mm mesh | pair work (N mm) | single-bar (N mm) | change from 0.8 mm |
|---|---|---|---|
| barrier A -> B | 0.973196 | 0.486598 | +3.36 % |
| barrier B -> A | 0.156162 | 0.078081 | -14.62 % |
| E(B) - E(A) | 0.817034 | 0.408517 | +7.69 % |
| work to the force limit | 0.859642 | 0.429821 | +1.21 % |
| work to the displacement limit | 0.974718 | 0.487359 | +3.05 % |

Barrier over force-limit work: 1.132 (0.8 mm: 1.109). Two meshes do not establish convergence; the
reverse barrier, a small difference of two large energies, is the most mesh-sensitive number. The 0.5 mm
energy identity A -> S on the branch: +0.0025 % (tolerance 0.01 %: within). The continuation from S
(same corrector) again reaches F = 0 at s = 4.0376 mm and relaxes to the same B (4.8e-8 mm); S -> B
identity: trapezoid +0.106 %, spline -0.00009 %.

## Question 3: is A - S - B a minimum-energy path?

- **The descent path.** On the A side the stored descent states lie within 0.17 mm (Euclidean norm of
  (x, s); at most 0.006 mm per coordinate) of states with the gradient parallel to the path, and they
  lose at most 3e-5 N mm when relaxed normal to the path (`perp_relax_t6full0p8a0p3_ua4.json`). With a
  5 mm step cap the B side cut the corner of the curved valley (offsets up to 17 mm, 0.006 N mm); retraced
  with a 1 mm cap it lies within 1.4 mm and 2e-5 N mm (`perp_relax_t6full0p8a0p3_ua4_d1.json`) and ends in
  the same B (1.3e-10 mm). The figure uses the 1 mm path for the B side.
- **An independent string** (`landscape_string.py`): 17 images started on the straight line between A and
  B in (x, s), which peaks 178.6 N mm above A, relaxed by the simplified string method (E, Ren and
  Vanden-Eijnden 2007) with the same damped-Newton image steps and equal-arc-length reparametrization.
  Undamped Newton from its highest images converges onto S itself, at two snapshots: after 27
  iterations (top image 20.2 mm from S: Euclidean distance after Newton 8.9e-11 mm, Sturm [1, 1, 1]) and
  after 40 + 15 iterations (top image 16.2 mm from S: 6.4e-11 mm, Sturm [1, 1, 1]); the neighbour on the
  A side also lands on S, the neighbour on the B side on B. So the climbing image lands on the same
  saddle and no lower saddle was found on this route. This tests one family of paths, not all of them.
- In the later snapshot images 1-11 lie within 0.06-1.1 mm of the descent path (energy excess at most
  9e-4 N mm). Images 12-15, near S and on the short, curved S-B side (three images over about 108 mm),
  were still 3.6-24 mm off (up to 0.073 N mm); the string was stopped after 40 + 20 iterations (3196 s)
  because its answer no longer changed. Files: `string_snapshot_*.npz`, `string_refine_*.json`,
  `string_vs_descent_stage2_iter15.json`, log `string_0p8.log`.

## Files (all under `results/landscape/`)

- `landscape_summary_t6full0p8a0p3_ua4.json`: energies, barriers, gradients, Sturm counts, comparisons.
- `landscape_states_t6full0p8a0p3_ua4.npz` (small): A, S, B coordinates and the energy, s, u_s profiles.
- `landscape_t6full0p8a0p3_ua4_d1.png`: **the figure** (energy against s with force limit, displacement
  limit and S; energy along A - S - B with the string images; the two routes in (s, u_s); shapes of A, S,
  B). The B side is the 1 mm-cap descent. `landscape_t6full0p8a0p3_ua4.png` is the earlier version with the
  5 mm-cap B side (kept, superseded); `landscape_t6full0p5a0p3_ua4.png` is the 0.5 mm version.
- `landscape_summary_t6full0p5a0p3_ua4.json`, `landscape_states_t6full0p5a0p3_ua4.npz`: the same at 0.5 mm.
- `checks_*.json`, `descent_*.{npz,json}`, `continue_forward_*.{npz,json}`, `quadrature_check_0p{8,5}.json`,
  `mirror_check_*.json`, `paper_fe_curve_barriers_ua4.json`, `perp_relax_*.json`, `string_*`, logs.
- Large path files (> 1 MiB) are listed with SHA-256 in `results/landscape/LARGE_FILES.txt`. The actuated branch
  files (`actuated_*_branched_verified.npz`) are too large for the repository; `results/run_inputs/`
  holds compact copies (`pack_run_inputs.py`), each with the SHA-256 of its source, as listed in
  `results/LARGE_FILES_NOT_IN_GIT.txt`.
- Code: `landscape_newton.py` (descent, string, Newton; tests in `tests/test_landscape_descent.py`),
  `landscape_descent.py`, `landscape_continue.py`, `landscape_string.py`, `landscape_refine_top.py`,
  `landscape_checks.py`, `landscape_quadrature.py`, `landscape_mirror.py`, `landscape_paper_curve.py`,
  `landscape_perp_relax.py`, `landscape_mep_check.py`, `landscape_summary.py`, `landscape_figure.py`,
  `landscape_probe.py`.

## Open items

- Mesh convergence: two meshes only. A -> B changes by +3.4 % from 0.8 to 0.5 mm and B -> A by -14.6 %;
  a third mesh (0.3 mm) would be needed to state converged values.
- The model is 2D plane strain; the paper's FE is 3D C3D8R. The model-paper differences above are not
  attributed to any single cause.
- The paper's zero-force state is identified with S by the shape of its curve; its Hessian index cannot be
  checked from published data.
- Only one alternative family of paths (the straight-line string) was tested for a lower saddle.
- The 0.5 mm B-side energy profile in `landscape_t6full0p5a0p3_ua4.png` comes from the 5 mm-cap descent and
  is approximate by up to about 0.006 N mm (measured at 0.8 mm); its end states are exact.

## Failures found on the way

- The capped L-BFGS descent tried first stalled: its 0.02 mm cap on the Euclidean step against a path of
  485 mm (numerical).
- The first damped-Newton descent, with a 5 mm cap, cut the curved S-B valley (by 0.006 N mm); a 1 mm cap
  fixed it.
- Two variants of the string failed the known-answer test and were not used.
- The displacement limit was first taken as the global maximum of s, which is wrong at 0.5 mm; corrected to
  the first local maximum.
- The 0.09 % difference of the S -> B energy identity is error of the trapezoid rule (spline: 0.0001 %).
