# Search methods on larger structures, one protocol

The review compares the searches for a transition state side by side only on two landscapes with two unknowns
(`examples/methods_side_by_side`): the double-ended BITSS, climbing-image elastic band and
string method, and the single-ended minimum-mode climb and gentlest ascent. This example runs the same five methods
under one fixed protocol, written before the runs (`SETUP_CARD.md`), on three larger structures of this repository
and on the two-unknown truss, and reports where the small problems predicted the behaviour on the larger ones and
where they did not.

## Answer

Under one protocol (`SETUP_CARD.md`: one stopping rule relative to the barrier, one budget of 200,000 gradient
evaluations, the same kinds of starts, the same Newton finish and the same test of success), the two-unknown
problems predicted **how** several searches fail on larger structures, but neither **what they cost** nor
**which of them finish**:

- **Predicted, and seen.** Bands started on the beam's straight line, which the half turn of the mesh maps onto
  itself, sat on the nearly straight index-3 state when the budget ran out (the frustum's symmetric starts ended on its
  maximum). BITSS lost the image in the shallower well, the small comparison's diagnostic included (the image's energy
  falls below that of the minimum it started in): on the strip (barrier ratio 11) and on the cylinder (ratio 7.8).
  Single-ended climbs reached whichever saddle lies on their side of the softest mode: T from -v1 and the mirror
  saddle T' from +v1 on the beam; a copy of the transition state or a neighbouring saddle on the cylinder.
- **Not predicted: the cost.** On the truss 20 of the 21 double-ended runs finished, in 115 to 2,156 gradient
  evaluations. On the three larger structures 2 of the 63 double-ended runs finished within 200,000 (BITSS with
  f = 0.5 on the beam, 77,739 and 80,866 gradients, 180 times its truss cost); no band or string finished. Gentlest ascent finished nowhere:
  it needs about 53 lambda_max/lambda_min steps, 2e8 on the beam. The cost follows the stiffness ratio (4 on the truss,
  1e6 to 1e8 here), not the number of unknowns. The cheapest search that succeeded at scale was the minimum-mode climb
  with exact modes (1 to 2 x 10^4 gradients plus 1 to 2 x 10^3 Hessian assemblies).
- **Not predicted: failure modes that need size or stiffness.** The straight line between the minima runs through
  stiff states 17 to 1,090 barriers high, which weakens BITSS's energy penalty by 2 to 4 decades (so BITSS failed in
  all three cylinder runs at a barrier ratio of 7.8, where it works on the truss at 6.8 in 5 of 6 runs of the small
  comparison and 2 of 3 here); climbs without an energy test take single steps that raise the energy by hundreds of
  barriers; and with many saddles close together a climb can end at a saddle that is not connected to its start.
- **On the strip no run of the five methods reached the transition state**; that example's own route (the state
  followed to its fold, the saddle followed back, with the exact Hessian) does.

So the two-unknown examples are enough to show the failure modes the review describes (symmetric starts, BITSS with
unequal wells, single-ended searches finding the soft-mode saddle), but too simple to rank the methods by cost or to
say which one will finish on a structure.

## Results

| Method | Setting | truss (2) | beam (980) | strip (3160) | cylinder (32,400) |
|---|---|---|---|---|---|
| BITSS | 0.5 | **2/3** 433 (1p) | **2/3** 79,302 (1p) | **0/3** (3p) | **0/3** (3p) |
| BITSS | 0.2 | **3/3** 1,104 | **0/3** (3n) | **0/3** (3p) | **0/3** (3n) |
| NEB, climbing image | 13 | **3/3** 1,639 | **0/3** (3n) | **0/3** (3n) | **0/3** (3n) |
| NEB, climbing image | 7 | **3/3** 625 | **0/3** (3n) | **0/3** (3n) | **0/3** (3n) |
| string (L-BFGS) | 13 | **3/3** 456 | **0/3** (3n) | **0/3** (3n) | **0/3** (3n) |
| string (L-BFGS) | 7 | **3/3** 115 | **0/3** (3n) | **0/3** (3n) | **0/3** (3n) |
| string, forward Euler | 13 | **3/3** 209 | **0/3** (3n) | **0/3** (3n) | **0/3** (3n) |
| min-mode climb (L-BFGS) | 0.01 | **1/3** 127 (2p) | **3/3** 17,773 | **0/3** (3n) | **0/3** (3n) |
| min-mode climb (L-BFGS) | 0.001 | **1/3** 381 (2p) | **3/3** 19,709 | **0/3** (3n) | **2/3** 13,126 (1p) |
| min-mode climb, explicit | 0.01 | **1/3** 164 (2p) | **0/3** (3n) | **0/3** (1n 2p) | **0/3** (3n) |
| gentlest ascent | 0.3 | **1/3** 318 (2p) | **0/3** (3n) | **0/3** (3n) | **0/3** (3n) |
| gentlest ascent | 0.1 | **1/3** 957 (2p) | **0/3** (3n) | **0/3** (3n) | **0/3** (3n) |

Each cell: **successes / runs** (runs: two settings x three starts, split by setting here), the median gradient
evaluations of the successful runs, and the failures by class (n numerical, p physical, s setup). Per run, with the
point each run reached, where its two sides slide, the cause of each failure and the wall time: `results/table.md`.

![Gradient evaluations against the number of unknowns](cost_vs_size.png)

### The small problems' predictions, one by one

Written in `SETUP_CARD.md` before the runs; the verdict is a plain comparison with what the runs did.

| # | On two unknowns | Predicted for the larger structures | What the runs did | Verdict |
|---|---|---|---|---|
| P1 | A double-ended start on a symmetry line keeps to it and ends on a higher-index point; perturbed starts break it | beam: bands and BITSS from the straight line end on the nearly straight index-3 state; perturbed starts reach T or T' | All 15 band runs (NEB 13 and 7, both strings, the Euler string) stood next to the nearly straight index-3 state (13) or an index-2 point with Sigma's energy (2) when the budget ran out, from the straight line and from the perturbed starts alike; the NEB band from the straight line stayed half-turn symmetric to 2e-6. BITSS from the two minima reached T (and T' from start 2) | held for the bands from the straight line; perturbed starts did not take the bands off the high-index path within the budget (the frustum's did); BITSS was not held there (the beam's symmetric set contains T and T' too) |
| P2 | BITSS with f = 0.5 fails when the barriers are very unequal (ratios 23, 56); f = 0.2 helps; at ratio 6.8 it works | strip (ratio 11.3): f = 0.5 fails, L's image sliding into C; f = 0.2 does better. Cylinder (7.8) and beam (1): f = 0.5 works | strip: L's image fell below E(L) in round 1 (f = 0.5) or 2 (f = 0.2) in all 6 runs. Cylinder (ratio 7.8): f = 0.5, the unbuckled image fell below its minimum's energy in round 2 in all 3 runs; f = 0.2 kept the images apart but reached the cap in all 3 (its finish at the TS each time; with ten times the budget it converged at 247,346). Beam: f = 0.5 2 of 3 (the third: both images in one basin); f = 0.2 0 of 3 at the cap (converged at 227,852 with ten times the budget) | held on the strip and the beam; not on the cylinder, where f = 0.5 failed at a ratio close to the truss's; f = 0.2 did not rescue the strip |
| P3 | Single-ended climbs reach only saddles along the softest mode; one side of the mode can climb without bound | beam: +-v1 reach T and T'; strip: +-v1 reach the C-L and C-R saddles; cylinder: a dimple saddle connected to the unbuckled state | beam: -v1 reached T, +v1 and rand1 T' (all 6 L-BFGS climbs). Strip: no climb reached a saddle (the L-BFGS climb blew up in its first step or cycled near C; the explicit climb ran along the softest mode past the energy cap). Cylinder: 2 of 6 L-BFGS climbs, a copy of the TS and the neighbouring saddle; a third reached a saddle not connected to the start | held on the beam; not on the strip; partly on the cylinder |
| P4 | Cost: string cheapest (140-1250), NEB 820-4200, BITSS 880-3800; climbs cheapest when they succeed | the same ranking and costs | no band or string finished on any larger structure (0 of 45); BITSS 2 of 18, at 77,739 and 80,866 gradients (180 times its truss cost); the L-BFGS climb was the cheapest success (10,637-21,397 gradients plus 968-1,947 Hessians); gentlest ascent and the explicit climb finished nowhere | not held |
| P5 | Almost every failure ends without an error, on another stationary point or in a run-away; the index and the position catch them | the same | no run raised an error. Of the 98 failures at scale 89 stopped at the budget cap (or at the end of BITSS's schedule), 8 in a run-away or a blow-up, 1 on another saddle; what each had reached was told only by the finish (the beam bands next to an index-3 state; the cylinder's BITSS images 0.004 apart inside the dimple's basin) | held |

### Ten times the budget (post hoc, not part of the protocol)

To see whether the budget alone decided the slowest cases, three cylinder runs and three beam runs were repeated with
a cap of 2 x 10^6 gradient evaluations (`results/budget_x10/`):

| Structure | Run | At the protocol's cap (2e5) | With 2e6 |
|---|---|---|---|
| cylinder | BITSS f = 0.2, start 0 | 18 rounds, images 0.64 apart; the finish reaches the TS | converged after 247,346 gradients (46 rounds) on the TS (2e-11 from it) |
| cylinder | NEB, 13 images, start 1 | largest force 0.0138 | 0.0060 (eps 7.4e-7); the climb never started |
| cylinder | string, 13 images, start 1 | perpendicular gradient 8.6e-3 | 6.5e-3; the highest image is below the barrier (images 2.8 apart) |
| beam | BITSS f = 0.2, start 0 | 22 rounds, images 1.24 mm apart; the finish reaches T | converged after 227,852 gradients (36 rounds) on T, sides S1 and S2 |
| beam | NEB, 13 images, start 1 | largest force 3.3e-4, next to the index-3 state | 2.4e-4 (eps 5.9e-8); still next to the index-3 state; the climb never started |
| beam | string, 13 images, start 1 | perpendicular gradient 3.8e-4, next to the index-3 state | 4.5e-5; the finish from its highest image now reaches T' (index 1, sides S1 and S2) |

So BITSS with f = 0.2 needed 1.1 to 1.2 times the budget on the beam and the cylinder, while the bands are not a
matter of budget: ten times more evaluations lowered their largest forces 1.3- to 8.5-fold, against the 760- to
8,800-fold still missing. The beam's 13-image string had left the index-3 state for T' by 2e6.

## How to run

```bash
python examples/methods_at_scale/test_methods.py               # known-answer tests on the truss (15 s)
python examples/methods_at_scale/references.py beam            # verify a structure's states and measure its scales
python examples/methods_at_scale/run.py beam bitss 0.5 0       # one run of the protocol
python examples/methods_at_scale/matrix.py --structures truss beam ribbon --cores 28 29  # the matrix, CPU, one core per job
python examples/methods_at_scale/matrix.py --structures cylinder --cores 31              # the cylinder, GPU
python examples/methods_at_scale/summarize.py                  # table (results/table.md) and figure
```

Set `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JAX_PLATFORMS=cpu` for the CPU structures; `matrix.py --cores` also
pins each job to one core, because XLA's CPU thread pool ignores those variables. The cylinder needs a GPU (a run
takes 0.5 to 3 minutes on an A100); the strip's runs take 5 to 22 minutes on one core. The cylinder also needs node
positions close to its transition state (`CYLINDER_CLIMBING_IMAGE`): the stored runs started Newton's method from a file of
the authors that is not public.

## The protocol in short

`SETUP_CARD.md` has all of it, with the reason for each choice.

- **Inputs.** Double-ended methods start from the two verified minima A and B (or the straight line between them);
  single-ended ones from A. Every reference point was re-verified here (`references.py`): energy, gradient, exact
  index from the inertia of the sparse Hessian, and the minima reached by sliding down from each saddle.
- **One stopping rule.** Each method stops when the largest gradient component of what it drives to zero is below
  eps = 1e-3 x (smaller barrier) / D, with D the distance between A and B.
- **One budget.** 200,000 gradient evaluations per run, and 200,000 Hessian-vector products (a Hessian assembly
  counts as its colours x unknowns per node).
- **Variants.** Two settings per method (image counts, f, step or time step) and three starts (the unperturbed one
  and two seeded perturbations along the softest modes; for single-ended methods +v1, -v1 and a random combination of
  the 10 softest modes).
- **One finish.** The saddle estimate goes to Newton on the exact sparse Hessian of each example, then the exact
  index, then a slide down both sides. **Success**: the method's own rule met within the budget, index 1, and the two
  sides reaching A and B (single-ended: one side reaching A). **Cost**: gradient evaluations to success; Hessian work
  and the Newton finish are reported separately.
- **Counting.** Every evaluation is counted inside the compiled loops; `test_methods.py` checks each count against an
  independent count on the truss.

Changes after the card was frozen (the record has each with its evidence; none changes a method's steps, the stopping
rule or the budget): the guard against the `lowest_mode` defect (so that the climbs get the exact mode the card
specifies; every climb run repeated with it); the cylinder's descent, used only to judge, finishes with L-BFGS when its
recorded path stops at its step limit (one run re-judged); every CPU job pinned to one core; the start "-soft" passed
after "--" (five cylinder jobs had ended in argument errors and were run again).

| Structure | Unknowns | A, B | Reference saddle(s) | Barriers from A, B | lambda_max / lambda_min at A |
|---|---|---|---|---|---|
| von Mises truss, h = 3.5 | 2 | S2, S1 | T | 0.0255, 0.173 | 4 |
| clamped buckled beam, 1 % (`examples/buckled_beam`) | 980 | S1, S2 | T and its mirror T' (both join S1 and S2) | 0.00914 mJ (T) | 3.7e6 |
| magnetic strip, no field (`examples/magnetic_ribbon`) | 3160 | C, L | the C-L saddle (155.1 nJ above C) | 1551, 138 (0.1 nJ) | 8.9e7 |
| cylinder, A0 = 3 (`examples/cylinder_buckling`) | 32,400 | unbuckled, single dimple | the authors' transition state | 0.0248, 0.194 | 1.5e6 |

## Why the methods behave differently at scale

Five mechanisms, each measured in the runs (numbers from `results/runs/*.json` and `results/refs_*.json`).

1. **Stiffness, not the number of unknowns, sets the cost of the explicit and FIRE methods.** The ratio of the
   largest to the smallest Hessian eigenvalue at the start minimum is 4 on the truss, 3.7e6 on the beam, 1.5e6 on the
   cylinder and 8.9e7 on the strip. Gentlest ascent with dt = 0.1/lambda_max needs about ln(200)/lambda_1 of time to
   leave x_A + 0.005 D v1 along v1, i.e. 53 lambda_max/lambda_1 steps: 215 on the truss (it converged in 956), but
   2.0e8, 7.8e7 and 4.7e9 on the beam, cylinder and strip, against a budget of 2e5; in every GAD run the finish from
   the last point returned to the start minimum. The FIRE band's largest force fell about tenfold per tenfold of
   evaluations on the beam (3.0e-4 at 2e4 gradients, 3.7e-5 at 2e5) and 2.7-fold on the cylinder (8.6e-2, 3.2e-2),
   against tolerances of 5.9e-8 and 7.4e-7. On two unknowns none of this can show: the truss is nearly isotropic.
2. **The straight line between the minima passes through stiff states.** Its highest energy is 1.24 barriers above A
   on the truss, but 17 on the beam, 301 on the cylinder and 1090 on the strip (chords through stretched or compressed
   elements). BITSS sets its energy weight from that line (ke = alpha / 2 E_B, E_B the line's maximum above the image
   energies): in the first round E_B was 2.07 on the cylinder against barriers of 0.025 and 0.194, and 8.5e4 to 6.4e5
   on the strip against 1551 and 138, so the penalty that holds the two image energies together was 2 to 4 decades
   too weak, and the image in the shallower well slid over (below the energy of its own minimum within one or two
   rounds). On the beam E_B was twice the barrier and BITSS with f = 0.5 reached T or T' in 2 of 3 runs. The bands start on the same line, far above the
   path (the strip's 7-image band was still 15,897 code units above C after 2e5 gradients; barrier 1551).
3. **Steps without an energy test.** The L-BFGS climb (`reconfig.jax.climb`) accepts every step. With the step cap
   0.01 D, one step with stiff components raised the energy by 738 and 848 barriers on the cylinder (+v1 and -v1, step
   71) and by 202 barriers (rand1, step 461); on the strip the first step raised it by 11,051 barriers. With 0.001 D
   the strip's climb cycled for 90,900 steps between two points 0.006 barriers above C, with largest gradients 29 and
   33 (it bounced across a stiff direction instead of climbing), until the Hessian budget ran out. The explicit climb
   of the small comparison moves along the softest mode without relaxing the other directions while the curvature is
   positive; on the strip that line rose past the energy cap 1.5 D from C (169 steps); on the cylinder the climb
   entered negative curvature 32 barriers above the start and then crawled at dt = 0.5/lambda_max until the Hessian
   budget ran out; on the beam it crawled near the saddle's energy.
4. **Many saddles close together.** The three L-BFGS climbs with step 0.001 D on the cylinder ended at three
   different saddles: a copy of the transition state elsewhere on the cylinder (same energy to 1e-15, 6.0 away), the
   neighbouring saddle 4.7e-6 above it (the one the cylinder example had also reached once), and a saddle at 10.9502, below
   the start, whose two sides slide to two other minima (10.9390 and 10.9435): the climb left the start's basin while
   descending in every direction but one. On the beam the climbs reached the mirror saddle T' (1.3e-4 mJ above T).
   "Index 1 and connected to the start" is met by several points, and which one a search reaches depends on its
   start. Even the descent from one saddle can end in different members of the cylinder's single-dimple cluster from
   run to run (rounding): from the reference transition state itself, 10.9256387 in `references.py` and 10.9220515 in
   the post-hoc BITSS run (end points 2e-11 apart).
5. **A defect in shared code that only large symmetric structures expose.** `reconfig.jax.SparseHessian.lowest_mode`
   returns its random restart vector, unnormalised (norm about sqrt(n)), as the mode when its own check fails twice.
   On the cylinder (softest modes in exact pairs) the small comparison's explicit climb took a step of 0.333 times
   that vector: the end point's displacement from the start has a component of -60.055 along the second
   `standard_normal(32400)` draw of `default_rng(0)` (expected 60.046) and 6.9 left over. The harness guards against
   it (the lowest pair from the inertia-checked subspace iteration instead) and every climb run was repeated with the
   guard. The fallback was taken in four runs, all on the cylinder (the three explicit climbs and the L-BFGS climb
   from +v1 with step 0.001 D). That last climb had succeeded before the guard, at the neighbouring saddle, but only
   because of the random step: with the exact mode it ends at a saddle not connected to the start.

## Checks (tolerances written before the comparison)

| Check | Value here | Reference (source) | Difference | Tolerance (reason) | Status |
|---|---|---|---|---|---|
| beam E(S1) | 0.0112866893504 mJ | 0.0112867 (`examples/buckled_beam/README.md`, 7 digits) | -6.5e-9 | 5e-8 (half a unit of the last printed digit) | within |
| beam E(T) | 0.0204289409927 | 0.0204289 (same) | +4.1e-8 | 5e-8 (same) | within |
| beam E(T') | 0.0205607950818 | 0.0205608 (same) | -4.9e-9 | 5e-8 (same) | within |
| strip E(C), E(L), E(TS) | 10622043.590617662, 10623456.825117603, 10623594.540538708 | `examples/magnetic_ribbon/results/methods_zero.json` | 0, 0, +2e-9 | 1e-3 code units (that example's tolerance for energies) | within |
| cylinder E(unbuckled) | 11.0951542238 | 11.0951542237 (`expected.toml`) | +1e-10 | 1e-7 (expected.toml) | within |
| cylinder E(dimple) | 10.9256386940 | 10.925638695 (same) | -1e-9 | 1e-7 (same) | within |
| cylinder E(TS) | 11.1199180987 | 11.1199180986 (same) | +1e-10 | 1e-7 (same) | within |
| cylinder TS eigenvalue | -0.0045753901 | -0.0045755661 (same) | +1.8e-7 | 1e-6 (same) | within |
| truss E(S2) | 0.1478033 | 0.148 (Wan et al. 2024, printed) | -2e-4 | 5e-4 (rounding) | within |
| every method's gradient count on the truss | counted in the loops | an independent host-callback count | 0 in every case | exact | equal |
| known answers (`test_methods.py`): every method on the truss from start 0 (double-ended) or -v1 (single-ended) | Newton finish at T, index 1 | T | - | identified within 1e-3 D | all reach T |
| guard of lowest_mode | lowest pair at the beam's T with the failure path imitated | exact pair | eigenvalue equal, overlap 0.999999999998 | 1e-9 relative, overlap 1 - 1e-8 | equal |

Each reference point is a stationary point with the stated index (inertia of the sparse Hessian) and its saddles
slide down to the stated minima (`results/refs_<name>.json`).

## Limits

- One loading and one mesh per structure (beam 1 % on the authors' mesh; strip without field, one element across;
  cylinder, the authors' case). Single-ended runs start only from A.
- Two settings per method and three starts per setting (the small comparison ran six). Other forms were not tried:
  a preconditioned or L-BFGS-driven band, a string with more relaxation per round, a dimer with a line search or
  trust radius, implicit gentlest ascent. The costs are those of the forms and settings in `SETUP_CARD.md`.
- The explicit forms (gentlest ascent, the forward-Euler string, the explicit climb) are limited by
  lambda_max/lambda_min by construction; their failure at this budget follows from that ratio.
- The budget (2e5 gradients) decides many outcomes; the post-hoc runs with ten times the budget show what more buys
  for the slowest cases tested.
- Wall times are from a shared machine; every CPU job ran on one core (the first two strip runs partly on more,
  which changes no count).

## Files

| File | Content |
|---|---|
| `SETUP_CARD.md` | the protocol, written before the runs and kept fixed. `results/frozen_before_matrix.sha256` has its checksum from before the runs; an author line and a branch name were removed from the card for publication, so the present file no longer matches it |
| `structures.py` | the four structures: energy, verified states, the finish (Newton, index, descent), counting sparse Hessian with the guard |
| `references.py` | verification of the reference points and the scales (`results/refs_<name>.json`) |
| `methods.py` | the searches with exact counters |
| `test_methods.py` | known-answer tests on the truss (counts, outcomes) |
| `run.py`, `matrix.py` | one run of the protocol; the matrix (one core per job, lock files) |
| `rejudge.py`, `move_preguard.py` | repeat a descent with the fixed tool; re-queue the climbs made before the guard |
| `summarize.py` | `results/matrix.md`, `results/table.md`, `results/summary.json`, `cost_vs_size.png` |
| `results/runs/` | every run of the protocol (counts, histories, the finish) |
| `results/runs_before_guard/` | climb runs made before the guard of `lowest_mode` (kept as evidence) |
| `results/budget_x10/` | post-hoc runs with ten times the budget |
| `results/probes/` | the probes that fixed the forms (20,000 gradients each) |

End points and band images are in `runs/` (git-ignored, 130 MB).

## Report

**What was run.** BITSS, the climbing-image band (NEB), the string method, the minimum-mode climb and gentlest
ascent (plus the small comparison's forward-Euler string and explicit climb) under one protocol written before the
runs (`SETUP_CARD.md`): 144 runs (12 method settings x 3 starts on each structure) on the truss (2 unknowns), the
clamped beam (980), the magnetic strip (3160, one core per job) and the cylinder (32,400, GPU), and six post-hoc
runs with ten times the budget. Every gradient is counted inside the loops (checked against an
independent count).

**Key numbers** (`results/matrix.md`, `results/table.md`, `cost_vs_size.png`). Truss: 20 of 21 double-ended runs
succeed (115-2,156 gradients), single-ended 5 of 15 (only from -v1). Beam: BITSS f = 0.5 2 of 3 (77,739 and 80,866
gradients); the L-BFGS climb 6 of 6 (T or T' by the sign of v1; 10,637-21,397 gradients plus 968-1,947 Hessians);
bands and strings 0 of 15 (next to the nearly straight index-3 state at the cap); gentlest ascent 0 of 6. Strip: 0 of
36. Cylinder: 2 of 36 (L-BFGS climb, step 0.001 D). Post hoc: BITSS f = 0.2 converges at 227,852 (beam) and 247,346
(cylinder) gradients; the bands do not converge with 2e6.

**Checks.** The reference states agree with each example's values within their tolerances (table above); the counts
equal independent host counts; every method finds T on the truss.

**What failed and why.** Stiffness (lambda_max/lambda_min 1e6-1e8 against 4 on the truss) stopped the bands, the
explicit forms and gentlest ascent at the budget; the straight line through stiff states weakened BITSS's energy
penalty and the image in the shallower well slid over (strip, cylinder); unchecked climb steps blew up; one climb
ended at a saddle not connected to its start. A defect in shared code (`reconfig.jax.SparseHessian.lowest_mode`
returns an unnormalised random vector after two failed checks) was found, guarded in the harness, and every climb
repeated.

**Open items.** `lowest_mode` in `src/reconfig/jax/hessian.py` was repaired after these runs: it now raises an error
when its check fails, or returns the better of its two iterates to a caller that only needs a direction. The runs stored
here used the guard described above. Forms not tried: preconditioned or L-BFGS bands, a dimer with a line search,
implicit gentlest ascent. On the cylinder the descent from one saddle ends in different single-dimple minima from
run to run, so "connected to B" is decided by rounding there.
