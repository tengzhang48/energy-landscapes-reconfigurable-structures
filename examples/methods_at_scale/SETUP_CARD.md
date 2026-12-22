# Setup card: the search methods on larger structures, one protocol

Written before any benchmark run (after the known-answer tests on the truss and probe runs of at most 20,000
gradient evaluations, which only fixed the forms and the budget below), then kept fixed.

## Question

The review compares the searches for a transition state (double-ended: BITSS, the climbing-image elastic band, the
string method; single-ended: the minimum-mode climb, gentlest ascent dynamics) side by side only on landscapes with
two unknowns (`examples/methods_side_by_side`). Does what they show there (which methods
succeed, how they fail, what they cost) hold on three larger structures?

## Structures and their verified inputs

Verified by `references.py` (results/refs_<name>.json): energy, largest gradient component, exact index (inertia of
the sparse Hessian), and the minima reached by sliding down from each saddle.

| Structure | Unknowns | A, B (minima) | Reference saddle(s) | Barriers from A, B | D = \|x_B - x_A\| | lambda_max (minima) | lowest eigenvalue at A | Newton tolerance (the example's) |
|---|---|---|---|---|---|---|---|---|
| von Mises truss, h = 3.5 (anchor, n = 2) | 2 | S2 (0.1478), S1 (0) | T 0.17333 | 0.02553, 0.17333 | 6.323 | 0.213 | 0.0464 | 1e-12 |
| clamped buckled beam, 1 %, authors' mesh | 980 | S1, S2 (0.0112867 mJ) | T 0.0204289; T' 0.0205608 (both join S1-S2) | 0.009142 (T), 0.009274 (T') | 155.35 mm | 45.7 mJ/mm^2 | 1.24e-5 | 1e-11 mJ/mm |
| magnetic strip, no field, one element across | 3160 | C (10622043.59), L (10623456.83) | TS 10623594.54 (from the example's route (c), recomputed) | 1550.95, 137.72 (code units, 0.1 nJ) | 416.8 (0.1 mm) | 2.71e6 | 0.0304 | 1e-6 |
| cylinder, A0 = 3, the authors' case | 32,400 | unbuckled (11.0951542), dimple (10.9256387) | TS 11.1199181 (Newton from the authors' stored climbing image) | 0.02476, 0.19428 | 33.31 | 1206 | 8.2e-4 | 1e-8 |

Known stationary points that are not targets: beam Sigma (index 2, 0.0307088) and the nearly straight state (index 3,
0.0323711, recognised by energy and index); the cylinder's single-dimple minima form a cluster (README there).

## Methods and their forms

All in JAX, in `methods.py`; every gradient evaluation counted inside the compiled loops (exact; checked against an
independent host count in `test_methods.py`).

| Method | Form | Settings rule (two settings each) |
|---|---|---|
| BITSS | `reconfig.jax.binary_images` (two images, weights of Avis et al. / Wan et al., inner L-BFGS with step cap 0.1 x target distance, 3 weight updates per round, inner limit 2000 steps); barrier estimate minus the mean image energy (the paper's text and the small comparison) | f = 0.5 and 0.2; alpha = 10, beta = 0.1 |
| NEB, climbing image | `reconfig.jax.elastic_band.neb` as it is (FIRE, improved tangent) | 7 and 13 images; k = lambda_max; dt = 0.1 / sqrt(lambda_max), dt_max = 1 / sqrt(lambda_max) (the small comparison's rules); climb starts below 100 eps (the code's default form; the small comparison's 2e-2 G0 is set by the stiff straight line here, see below); no image moves more than 0.02 D per step |
| string | relaxation in the hyperplane perpendicular to the path (L-BFGS, at most 20 steps per round, step cap 0.01 D), then respacing by arc length; end images held at the minima | 7 and 13 images |
| min-mode climb | `reconfig.jax.climb`: L-BFGS on the force with its component along the softest mode reversed; the softest mode exact (inverse iteration on the factorised sparse Hessian, as the examples did), refreshed every 10 steps | step cap 0.01 D and 0.001 D |
| gentlest ascent (GAD) | forward Euler for x and v as in the small comparison, v' from exact Hessian-vector products | dt = 0.1 / lambda_max and 0.3 / lambda_max (the small comparison's rules); step cap 0.03 D |
| string, the small comparison's form ("euler") | forward Euler X <- respace(X - dt grad E), converged when the largest displacement per unit time is <= eps | 13 images; dt = 0.5 / lambda_max |
| min-mode climb, the small comparison's form ("climbx") | exact softest mode at every step; positive curvature: a step of max_step uphill along it; negative: (0.5 / lambda_max) times the reversed force, capped | step 0.01 D |

The matrix (`matrix.py`): every structure, every row above, every setting, three starts: 36 runs per structure, 144
with the truss. Run order: start 0 / +soft of everything, then 1 / -soft, then 2 / rand1.

Decisions taken from the tests and probes (before the benchmark):

- **String.** The simplified form (full force, then respacing) with L-BFGS relaxation never met a
  perpendicular-gradient test on the truss (1e6 evaluations; the images slide along the path farther than their
  spacing each round). The original form (E, Ren, Vanden-Eijnden 2002: perpendicular force, then respacing) meets
  it (419 evaluations on the truss). The forward-Euler form of the small comparison is not used: its step is
  0.5 / lambda_max, so it needs about lambda_max / lambda_min (10^6 to 10^8) steps here.
- **Climb.** With the softest mode from Hessian-vector products only (Rayleigh quotient, 100 iterations per refresh)
  the beam probe never left S1: the estimate alternated between two directions of positive curvature (the two
  softest modes of S1 differ by 1e-7 of the spectrum). With the exact mode it reached T' (10,637 gradients). The
  small comparison also used the exact softest mode. Hessian work is counted separately (assemblies, each n_colours
  x dof Hessian-vector products, and factorisations).
- **Climb step.** The small comparison used 0.01 D and 0.03 D. On the cylinder probe a step of 0.01 D raised the
  energy by 18 (700 barriers) in one step (the L-BFGS direction on the reversed force had a stiff component and the
  climb has no energy test); the second setting is therefore 0.001 D instead of 0.03 D.
- **Climb start of the band.** 2e-2 G0 (small comparison) is 2e4 code units on the strip, where G0 = 9.96e5 comes
  from chords that compress the segments; 100 eps is used everywhere instead.

## Stopping rule (one for all)

Each method stops when max_i |dE/dx_i| <= eps on the quantity it drives to zero, with

    eps = 1e-3 x F,   F = (the smaller barrier of the reference saddle) / D

| | truss | beam | strip | cylinder |
|---|---|---|---|---|
| F | 4.04e-3 | 5.885e-5 mJ/mm | 0.3304 | 7.433e-4 |
| eps | 4.04e-6 | 5.885e-8 mJ/mm | 3.304e-4 | 7.433e-7 |

Quantities: NEB, the largest force component over the movable images with the climbing image on; string, the largest
perpendicular gradient component over the interior images; BITSS, the midpoint's gradient after each round (one
counted gradient), with the target distance 1e-6 d0 as a backstop; climb and GAD, the iterate's gradient, with
negative curvature along the mode (otherwise "stopped at a point with no negative curvature"). Single-ended runs also
stop when the energy exceeds E_A + 100 (E_T - E_A) or becomes infinite.

(The small comparison used 1e-6 G0, G0 the largest gradient on the straight line. Here G0 is set by stiff
straight-line states: 1.15 mJ/mm on the beam, 9.96e5 on the strip, where 1e-6 G0 would be 3,000 times looser than the
saddle's own scale. The barrier over D is the same kind of scale on every structure. On the truss eps = 4.04e-6 is
looser than the small comparison's 8.2e-8, which lowers the truss costs only.)

## Budget

200,000 gradient evaluations per run; Hessian-vector products (and Hessian assemblies at n_colours x dof each)
capped at 200,000 separately. A run that reaches a cap fails.

## Starts and variants

- Double-ended: start 0 = the two minima (BITSS) or the straight line between them (bands); starts 1, 2 = seeded
  perturbations: s D sum_k a_k v_k / sqrt(10) over the 10 softest exact modes v_k of a minimum, a_k ~ N(0, 1);
  s = 0.02 for each BITSS image (its own minimum's modes), 0.05 for each interior band image (modes of the nearer
  minimum). (The small comparison used Gaussian noise on every coordinate; at scale that excites the stiff modes
  with energies far above the barriers.)
- Single-ended, from A: x0 = x_A + 0.005 D u, u = +v_1, -v_1 (softest mode), or a random combination of the 10
  softest modes (rand1).
- Priority: every method and setting from start 0 / +soft, then 1 / -soft, then 2 / rand1; the third start is run
  where the wall-time budget allows, the same for all methods of a structure.

## Judging (the common finish)

The saddle estimate (NEB climbing image, string highest image, BITSS midpoint, single-ended end point) goes to Newton
on the exact sparse Hessian of the example (its own solver and tolerance, table above); then the exact index; for
index 1, the minima reached by sliding down both sides (the example's own descent); identification of every point
within 1e-3 D of a verified one.

- **Success, double-ended**: own stopping rule met within the budget; Newton converges; index 1; the two sides reach
  A and B. **Single-ended**: the same, with one side reaching A.
- **Cost**: gradient evaluations of the method to success. Hessian-vector products, Hessian assemblies and
  factorisations, and the Newton finish are reported separately; wall times are secondary (shared machine).
- **Failure classes**, each with its evidence: numerical (the method's numerics: budget reached while converging,
  Newton diverging, an unstable step); physical (the landscape: converged to another stationary point, a symmetric
  start kept, an image sliding over a low ridge, a climb without negative curvature); setup (the inputs or settings:
  a perturbed start outside its basin, a cap set too low).

## What the small problems predict (written before the runs)

| # | Behaviour on two unknowns | Prediction for the larger structures |
|---|---|---|
| P1 | A double-ended start on a symmetry line stays on it and ends on a higher-index point (frustum, folded to deployed: all three methods on the index-2 maximum); perturbed starts break it | beam (S2 is the half turn of S1; the straight line passes the nearly straight index-3 state): bands and BITSS from start 0 end on the index-3 state; perturbed starts reach T or T'. Strip and cylinder: no such symmetry, no such failure |
| P2 | BITSS with f = 0.5 fails when the barriers are very unequal (ratios 23 and 56): the image in the shallow well slides over; f = 0.2 helps; at ratio 6.8 (truss h = 3.5) f = 0.5 works | strip (ratio 11.3): BITSS f = 0.5 fails with L's image sliding into C, f = 0.2 does better; cylinder (ratio 7.8): works; beam (equal): works |
| P3 | Single-ended climbs reach only saddles along the softest mode; one side of the mode can climb without bound | beam: +-v_1 reach T and T' (the two S-shapes); strip: +-v_1 tilt the centre peak towards L or R, so one sign reaches the C-L saddle and the other the C-R saddle (both connected to C: success); cylinder: a dimple saddle connected to the unbuckled state |
| P4 | Cost: string cheapest (140-1250), NEB 820-4200, BITSS 880-3800; climbs cheapest when they succeed (52-137 + one Hessian per step), GAD 124-823 | the same ranking, with costs that do not depend on the number of unknowns (the small problems say nothing about the condition number, which is 5 on the truss and 1e6 to 1e8 here) |
| P5 | Almost every failure ends without an error (on a maximum, a minimum, or in a run-away); the index and position catch them | the same |
