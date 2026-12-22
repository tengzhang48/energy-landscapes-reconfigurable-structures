# Clamped buckled beam: two shapes, two mirror transition states, and the routes between them

A straight beam clamped at both ends and compressed buckles up or down. The two
shapes are the stable states; between them lie transition states, and the
route over the lowest one is the easiest way from one shape to the other.
This example computes them for the plane-strain finite-element beam of Wan et
al. (2024), checks the published barriers, maps the landscape behind them
(every stationary point found, its index, the paths, and how they change with
compression, end rotation and indentation), runs the authors' MATLAB scripts,
and compares their second-order route with five gradient-only searches on the
same problem.

Source: G. Wan, S. J. Avis, Z. Wang, X. Wang, H. Kusumaatmaja, T. Zhang,
*J. Mech. Phys. Solids* 183, 105503 (2024), Section 3 and Figs. 2-6, and the
authors' code,
[github.com/tengzhang48/Transition-State-and-Minimum-Energy-Path-of-Bistable-Elastic-Continua](https://github.com/tengzhang48/Transition-State-and-Minimum-Energy-Path-of-Bistable-Elastic-Continua)
(MATLAB; the 1 % case without rotation).

```bash
python examples/buckled_beam/run.py                    # the paper's three loadings on the authors' mesh, with checks
python examples/buckled_beam/run.py --variants         # also corner pivots and the mirrored 17-degree loading
python examples/buckled_beam/run.py --meshes refined   # the same on a mesh refined twice (198 x 8)
python examples/buckled_beam/landscape.py              # the landscape: figures landscape_a.png ... landscape_d.png
python examples/buckled_beam/methods.py --mesh-test --alpha-test   # survey methods side by side
python examples/buckled_beam/matlab_route.py --authors-repo PATH   # the authors' route with a second-order solver
```

Each script takes minutes on one CPU core (the beam has 980 unknowns; more
threads do not help). `SETUP.md` lists every input with its place in the paper
and in the authors' code.

## The model

- **Beam.** Length 100 mm, thickness 2 mm, plane strain, compressible
  neo-Hookean (mu = 1 MPa, lambda = 3 MPa; the paper's Eq. 2.9), linear
  triangles (`reconfig.models.plane_strain`). Energies are per 1 mm of depth,
  in mJ, as in the paper.
- **Mesh.** The authors' mesh, rebuilt and checked node by node against their
  Abaqus file: 99 divisions along the length (1.0101 mm; the paper says 1 mm), 4
  through the thickness, every quad cut by the same diagonal: 500 nodes, 980
  unknowns once the clamped ends are removed.
- **Loading.** All nodes of both end edges are clamped; one end is moved by
  eps_c L (as in the authors' code), and an end section is rotated rigidly about
  its mid-thickness node.
- **The model is the authors'.** Our JAX energy, evaluated on their mesh and
  their stored states, gives their stored energies to 5e-13 mJ
  (`verification/plane_strain`).
- **Two properties of this mesh matter for what follows** (both measured in
  `verification/plane_strain/REPORT.md`):
  - linear triangles are too stiff in bending: on this mesh the beam deflects
    32.6 % less than beam theory and buckles at 1.47 times the classical Euler
    strain. The paper's energies are those of this mesh;
  - the uniform diagonals break both mirror symmetries (the mesh keeps only a
    half turn about the centre). Under compression alone the beam already bends
    antisymmetrically by about 3 micrometres, so the two mirror-image transition
    states are not equivalent.

## The published numbers (authors' mesh)

`run.py`: stable shapes from random starts (the straight compressed beam plus
2 micrometre noise, 8 seeds); transition states from several searches (string
method with a climb, BITSS, mirror images, and for a rotated end the transition
states of the unrotated beam carried through the rotation); each refined by
Newton steps on the exact Hessian, classified by its index, and tested by
sliding downhill from it. T is the lowest index-1 saddle whose two downhill
paths reach S1 and S2.

Energies printed in the paper, compared like for like (printed with four
decimals in mJ, so half a unit of the last digit is 0.00005 mJ):

| Loading | Quantity (mJ) | Paper (where) | Authors' mesh (99 x 4) | Difference | Tolerance and its reason | Within tolerance | Refined mesh (198 x 8), for information |
|---|---|---|---|---|---|---|---|
| 1 % | E(S1) | 0.0113 (p. 9) | 0.011287 | -0.000013 (-0.12 %) | 0.00005 (0.44 %): rounding of the printed value | yes | 0.008783 |
| 1 % | E(S2) | 0.0113 (p. 9) | 0.011287 | -0.000013 (-0.12 %) | 0.00005 (0.44 %): rounding of the printed value | yes | 0.008783 |
| 1 % | E(T) | 0.0204 (p. 9) | 0.020429 | +0.000029 (+0.14 %) | 0.00005 (0.25 %): rounding of the printed value | yes | 0.016448 |
| 1 % | barrier out of S1 | 0.0091 (p. 9) | 0.009142 | +0.000042 (+0.46 %) | 0.0001 (1.1 %): two roundings (the printed barrier is the difference of two printed energies) | yes | 0.007665 |
| 1 %, right end 5 deg | E(S1) | 0.0084 (p. 10) | 0.008431 | +0.000031 (+0.37 %) | 0.00005 (0.60 %): rounding of the printed value | yes | 0.006554 |
| 1 %, right end 5 deg | E(S2) | 0.0144 (p. 10) | 0.014402 | +0.000002 (+0.017 %) | 0.00005 (0.35 %): rounding of the printed value | yes | 0.011226 |
| 1 %, right end 5 deg | E(T) | 0.0171 (p. 10) | 0.017116 | +0.000016 (+0.094 %) | 0.00005 (0.29 %): rounding of the printed value | yes | 0.013718 |
| 1 %, right end 5 deg | barrier out of S1 | 0.0087 (p. 10) | 0.008685 | -0.000015 (-0.17 %) | 0.0001 (1.1 %): two roundings | yes | 0.007164 |
| 1 %, right end 5 deg | barrier out of S2 | 0.0027 (p. 10) | 0.002714 | +0.000014 (+0.51 %) | 0.0001 (3.7 %): two roundings | yes | 0.002491 |
| 1 % | symmetric barrier, middle section held straight | 0.0193 (p. 10) | 0.019358 | +0.000058 (+0.30 %) | 0.0001 (0.52 %): chosen as for the other barriers; this barrier is printed alone, so one rounding (0.00005) would apply | yes | 0.018053 |
| 1 % | symmetric barrier, middle section held at its S1 positions | 0.0193 (p. 10) | 0.019167 | -0.000133 (-0.69 %) | not a check (another reading of the constraint) | - | 0.018043 |
| 1 % | symmetric barrier, free index-2 saddle | 0.0193 (p. 10) | 0.019422 | +0.000122 (+0.63 %) | not a check (another reading of the constraint) | - | not found |
| 1 % | the paper's symmetric barrier within the three readings | 0.0193 (p. 10) | 0.019167 to 0.019422 | inside the range | the range widened by 0.0001 on each side | yes | - |

`run.py` prints PASS or FAIL for each check with both numbers, the difference
and the tolerance (`python examples/buckled_beam/run.py`; the refined mesh is
for information). The 1 % and 5-degree energies differ from the printed values
by at most 0.000031 mJ (0.37 %; tolerance 0.00005 mJ, the rounding of the
printed value), and the barriers by at most 0.000058 mJ (the symmetric barrier,
0.30 %; tolerance 0.0001 mJ). The 17-degree values are reported below as
differences, without PASS or FAIL. The refined mesh lowers the stable energies
by 22 %, E(T) by 19 % and the 1 % barrier by 16 %; there the free index-2 saddle
was not reached (Newton steps from the held-section saddle did not end at one).

### The 17-degree case: differences, not like for like

The paper does not give the inputs of this case in full, and the authors'
repository has no rotated case. At 1 % compression and at 5 degrees the same
element and mesh give the printed values within their rounding (table above).
So the 17-degree values are reported as differences (`differences()` in `run.py`):

| Quantity (mJ) | Paper (where) | Here (authors' mesh, 5 %, left end clockwise, centre pivot) | Difference | What is not the same |
|---|---|---|---|---|
| E(S1) | 0.0391 (p. 11) | 0.039658 | +0.00056 (+1.4 %) | the 17-degree run is not in the authors' repository and the paper does not give its inputs in full (about which point the end turns; the text and Fig. 6 differ on the sense of the turn); the cause of the difference is not established |
| E(S2) | 0.0878 (p. 11) | 0.087335 | -0.00047 (-0.53 %) | the same |
| E(T) | 0.0957 (p. 11) | 0.094890 | -0.00081 (-0.85 %) | the same |
| barrier out of S1 | 0.0566 (p. 11) | 0.055232 | -0.0014 (-2.4 %) | the same |
| barrier out of S2 | 0.0079 (p. 11) | 0.007555 | -0.00034 (-4.4 %) | the same |

What could differ, measured on the stored runs (`results/run_authors.json` from
`run.py --variants`; `results/run_refined.json` from `run.py --meshes refined`):

- **The pivot of the end rotation**, which the paper does not state. Turning the
  end about its top or bottom corner instead of its mid-thickness point moves
  E(S1) from 0.039658 to 0.036785 or 0.042562 mJ (-7.2 % and +7.3 %), E(S2) from
  0.087335 to 0.082675 or 0.091962 mJ (-5.3 % and +5.3 %), and E(T) from
  0.094890 to 0.088702 or 0.101127 mJ (-6.5 % and +6.6 %). The paper's E(S1)
  lies between the top-corner and centre values, its E(S2) and E(T) between the
  centre and bottom-corner values: both corners move S1 and S2 the same way, so
  no pivot gives all three.
- **The sense of the turn** (clockwise in the text, p. 11; Fig. 6 draws the
  other): the counterclockwise turn gives 0.039638, 0.087381 and 0.095125 mJ, at
  most 2.3e-4 mJ (0.25 %) from the clockwise turn.
- **The mesh**, for information: the twice-refined mesh (198 x 8) gives 0.030229,
  0.066629 and 0.072729 mJ, 23 to 24 % below the authors' mesh (barriers 0.042500
  and 0.006100 mJ). The printed numbers of the other cases are this mesh's
  numbers; linear triangles are too stiff in bending on it, and a converged value
  needs a finer mesh or another element.
- The angle or compression that would give each printed value is under
  Differences below (17.57, 17.37 and 16.15 degrees; 4.94, 5.03 and 5.04 %).

**The landscape picture at 17 degrees is the paper's.** Two stable shapes, S1
(0.039658 mJ) below S2 (0.087335 mJ), joined by the index-1 transition state T,
with the barrier out of S1 7.3 times that out of S2: 0.0552 and 0.0076 mJ here,
0.0566 and 0.0079 mJ (7.2 times) in the paper. Here a second index-1 saddle also
joins S1 and S2, at 0.1622 mJ, 0.067 mJ above T (the mirror transition state of
the unrotated beam, carried through the rotation); it does not set the barrier.

## The authors' MATLAB code, run

The published scripts were run in MATLAB R2025a (table and details in
`SETUP.md`). The stable-shape, descent and indentation scripts run as
published. The indentation output equals the stored curve to all 12 printed
decimals at 998 of 1000 steps. The descent's iterates differ from the stored
ones; the stored descent does not start at the stored BITSS image (largest
coordinate difference 0.90 mm, Euclidean distance 11.6 mm). Two scripts stop
with an error as published. In `bitss_hessian.m`, line 231 tests `min_iter`,
which is not defined in that function (line 156 prints the call counter
`num_iter` under the label "min_iter"); MATLAB stops at the first fsolve
evaluation with "Unrecognized function or variable 'min_iter'" and "FSOLVE
cannot continue". `PlaneStrain_Saddle.m` sets N = 3 but writes 15 columns, so
MATLAB stops in the output block after solving the band. Writing N columns, the
computed bands equal the stored N = 3 and N = 15 bands to 6e-6 mm, and their
highest image is 0.020428941025 mJ, as stored.

For the BITSS script we ran readings of line 231 and compared each with the
stored 60-row history (actual image distance per distance step):

- `num_iter` as one counter over the whole search: rows 1-5 agree within
  1.2e-6 (relative); from step 6 every trial point is rejected and the images
  stay at 121.88 mm for 27 steps (the stored history has 115.90 mm at row 6);
- the counter restarted at every distance step: within 0.4 % through row 19;
  the images stop moving at the same rows as in the stored history there (13,
  15, 17, 18); later the frozen stretches fall on other rows;
- either of these with fsolve's OptimalityTolerance set to 1e-8: within 0.1 %
  through row 8.

In the stored history the two images do not move in 39 of the 59 distance
steps (Fig. 3c shows these as flat stretches of ke). In MATLAB R2025a such a
step ends at fsolve's first evaluation, because fsolve's first-order measure
||J^T F||_inf is below its default OptimalityTolerance (1e-6), which the script
does not set (it sets FunctionTolerance, which fsolve uses for another test).
The stored BITSS files differ from what the published driver writes (it writes
no final file for image 2, and line 136 appends image 2 to the image-1
intermediate file); which version wrote them is not known. The final images
end 9.1 to 21.1 mm apart in our MATLAB runs and 9.7 to 63.8 mm apart in the
Python runs below (stored: 11.96 mm); in every run Newton steps from their
midpoint reach T. The stored final midpoint is 8.4e-6 mJ above T, so the
printed 0.0204 mJ does not depend on this.

`matlab_route.py` repeats the authors' route in Python on their mesh and
inputs. Its root solver is a trust-region dogleg written from the published
method (`reconfig.jax.second_order`). It is not MATLAB's fsolve, which applies
its own rules, so the two take different steps: the evaluations per distance
step equal MATLAB's for the first four steps only. With the counter restarted
at every step the images end 21.07 mm apart (MATLAB: 21.11 mm), and with a
first-order tolerance of 1e-8 they end 9.67 and 9.66 mm apart (MATLAB: 9.13
and 9.18 mm). With one counter and the default tolerance, 54 of the 59 distance
steps end on the solver's step test before the images reach the target
distance, and the images end 63.80 mm apart (MATLAB: 9.77 mm). The band stages
take 9 iterations (N = 3; MATLAB: 12) and 4 (N = 15; MATLAB: 4) and give the
stored band energies.

## The landscape

`landscape.py`, on the authors' mesh. Numbers in `results/landscape_<part>.json`.

### a. Every stationary point at 1 %, and the paths through them

![Stationary points, paths and shapes](landscape_a.png)

The curves of panel a are the records of descents with capped steps, not minimum-energy paths. Their hooks and vertical
steps are numerical: the curve through T lies up to 30 to 32 % of the barrier above the path of steepest descent. The
energies and indices of the points do not depend on them.

| Point | Shape | Energy (mJ) | y_c (mm) | Index | Sliding downhill along each unstable direction reaches |
|---|---|---|---|---|---|
| S1, S2 | one bump, up / down | 0.0112867 | +5.709 / -5.708 | 0 | |
| T | S-shape | 0.0204289 | +0.098 | 1 | S1 and S2 |
| T' | mirror S-shape | 0.0205608 | -0.098 | 1 | S1 and S2 |
| Sigma | symmetric, ends flipped (and its half-turn image) | 0.0307088 | -0.002 | 2 | symmetric mode: S1 and S2; antisymmetric mode: S2 both ways |
| straight | the compressed beam, nearly straight | 0.0323711 | -0.002 | 3 | two symmetric modes: S1 and S2; antisymmetric mode: T and T' |

- **Two transition states, not one.** The S-shape and its mirror image are
  both index-1 saddles joining S1 and S2. On a mirror-symmetric mesh they would
  have equal energies; on the authors' mesh T' is 1.3e-4 mJ (1.4 % of the
  barrier) higher, so a search that finds the lowest saddle finds T.
- **The symmetric path is a transition path of the held beam, not of the
  free beam.** With the middle section held, as in the paper (p. 9), the
  symmetric stationary point is an index-1 saddle of the held beam. Released,
  it is an index-2 saddle: it is also unstable along an antisymmetric
  direction, and sliding that way leads into S2.
- **The nearly straight beam sits on top.** Its antisymmetric unstable
  direction leads down to T and T' (the descent keeps the mesh's half-turn
  symmetry, under which these saddles are minima), its symmetric ones to S1
  and S2.

### b. The barrier against the compression

![Barriers against compression](landscape_b.png)

The stationary points of 1 % were followed (Newton continuation in steps of
0.05 %) down to just above buckling and up to 5 %.

| Compression | 0.3 % | 0.45 % | 0.5 % | 1 % | 2 % | 5 % |
|---|---|---|---|---|---|---|
| barrier over T (mJ) | 0.000365 (index 1, straight) | 0.002008 | 0.002653 | 0.009142 | 0.02217 | 0.06144 |
| T' minus T (mJ) | 0 | 3.8e-5 | 5.3e-5 | 1.32e-4 | 2.3e-4 | 4.7e-4 |
| Sigma above the stable shapes (mJ) | (does not exist) | (does not exist) | (does not exist) | 0.019422 | 0.05721 | 0.1716 |

- **The transition state changes character with the compression.** On this
  mesh the beam buckles at 0.194 % (verification, check 4). Between 0.194 % and
  about 0.40 % the nearly straight beam is the transition state (index 1); at
  about 0.40 % (2.05 times the buckling strain; 2.05 is the classical ratio of
  the first antisymmetric to the first symmetric clamped mode) T and T' branch
  off it, and from there on they carry the barrier, which grows almost linearly
  with the compression.
- **More unstable directions appear in order.** The nearly straight beam has
  index 2 below 0.8 %, 3 above, 4 above 1.2-1.25 %, 5 above 1.7-1.75 % (4.1,
  6.2-6.5 and 8.8-9.0 times the buckling strain; the classical ratios of the
  next symmetric, antisymmetric and symmetric clamped modes are 4, 6.05 and 9).
  Sigma branches off it near 0.8 %. (Above about 2.2 % the continuation
  of the straight state left that branch; its y_c departs from zero in panel b.)
- **The mirror bias grows with the compression**, from 3.8e-5 mJ at 0.45 % to
  4.7e-4 mJ at 5 %.

### c. The barriers and the stable shapes against the end rotation

![Stable shapes, transition states and barriers against the rotation of the right end](landscape_c.png)

At 1 % compression the right end was turned clockwise in steps of 0.5 degrees,
each stationary point followed by Newton steps from the previous one.

| Rotation (deg) | 0 | 2 | 5 | 8 |
|---|---|---|---|---|
| E(S1) (mJ) | 0.011287 | 0.010070 | 0.008431 | 0.007133 |
| E(S2) (mJ) | 0.011287 | 0.012549 | 0.014402 | 0.015906 |
| E(T) (mJ) | 0.020429 | 0.018950 | 0.017116 | 0.016092 |
| E(T') (mJ) | 0.020561 | 0.022163 | 0.024574 | 0.026574 |
| barrier out of S2 over T (mJ) | 0.009142 | 0.006400 | 0.002714 | 0.000186 |
| barrier out of S1 over T (mJ) | 0.009142 | 0.008879 | 0.008685 | 0.008959 |

- **S2 disappears at 8.582 degrees, where it meets T.** Approaching the fold,
  at rotations of 8.08, 8.48, 8.572 and 8.5814 degrees, the barrier out of S2 is
  1.5e-4, 1.3e-5, 4.0e-7 and 6.3e-9 mJ, and S2 and T are 24.9, 11.2, 3.5 and
  0.95 mm apart. Fitting y = A (phi_c - phi)^p to these ten points with phi_c
  free gives p = 1.498 for the barrier and 0.499 for the distance, with phi_c =
  8.5820 and 8.5821 degrees; a saddle-node fold gives 3/2 and 1/2. (A bisection
  on whether a relaxed S2 survives gave 8.5823 to 8.5824 degrees in three runs,
  2.7e-4 to 4.0e-4 degrees above the fitted fold; with phi_c fixed at that value the
  fit gives 1.55 to 1.59 and 0.51 to 0.52.)
- **S1 survives to 40 degrees** (the largest rotation tried), its energy lowest
  near 14 degrees.
- **The mirror transition state T' does not disappear when the symmetry is
  broken.** It stays an index-1 saddle, its energy rising with the rotation
  (0.024574 mJ at 5 degrees, where it still joins S1 and S2). It could be
  followed by Newton steps to 8.38 degrees; between 8.38 and 8.48 degrees the
  continuation fails, and whether T' meets another stationary point there was
  not determined.

### d. The centre indentation against the minimum-energy path

![Indentation against the minimum-energy path](landscape_d.png)

As in the authors' code (`fem_tri_planestrain_Newton_Indent.m`), the indenter is
a prescribed transverse position of one node, the mid-plane node at x = +0.505
mm (their node 56, whose position is y_c), with its axial position free; the
node is moved from S2 to past S1 (here in 485 steps of 0.025 mm), and the beam
is relaxed at each step.

- **The indentation passes through the transition state.** The force on the
  node returns to zero at y_c = +0.09793 mm, and the indented beam there is
  2.2e-4 mm (in the 980-unknown norm) from T, with the energy of T
  (0.0204289410 mJ); it is 70 mm from T' and 41 mm from Sigma. This is the
  paper's statement (p. 9), and it passes through the lower saddle, T. The
  authors' own indentation script, run in MATLAB (1000 steps of 0.012 mm),
  peaks at 0.020428940148 mJ at y_c = +0.0996 mm, 8.8e-10 mJ below E(T).
- **Why it must.** T is stationary with its centre node wherever it is, so it is
  an equilibrium of the indented beam with zero indenter force; with the node
  held, T (and T') have no negative eigenvalue (lowest 2.5e-5 mJ/mm^2), so the
  indented beam can rest there.
- **It is not the minimum-energy path.** At equal y_c the indented beam is the
  lowest-energy shape with that centre position, so its energy is below the path
  (by up to 5.5e-4 mJ) everywhere except at the transition state and the stable
  shapes; both reach the same highest energy, E(T). The path itself is a band
  of 17 images relaxed from the downhill paths (its climbing image stopped
  4.8e-6 mJ below the saddle at the iteration limit).

## Survey methods side by side

Two kinds of solver. The authors' code is second order: each stage is a root
solve with MATLAB's fsolve and the exact Jacobian. `matlab_route.py` solves the
same root problems in Python (`reconfig.jax.second_order`, a trust-region
dogleg written from the published method, with the limits and tolerances that
the scripts set) on the authors' mesh as printed, from their stored states. `methods.py` runs gradient-only searches (no Hessian except where
stated) on the same beam, each from the stable shapes (or one of them), each
finished by Newton steps and classified against the reference states of
`run.py`:

- **BITSS** (`reconfig.jax.bitss`), the paper's search with gradient-only
  inner solves: two images, f = 0.05, alpha = 10, beta = 0.1, stop at 5 % of
  the initial distance; each inner L-BFGS minimisation capped at 300 steps (the
  authors' fsolve: 200 iterations), a cap that every inner minimisation in this
  study reached;
- **string + climb**: simplified string method (11 images, 20 iterations of
  100 capped L-BFGS steps) from the straight line, then a climb along the
  softest mode from the highest image (exact sparse Hessian for the mode);
- **NEB, straight start**: 17 images, k = 1e-5 N/mm, climbing image, FIRE, at
  most 200,000 iterations (one run per tangent and loading: each run reaches
  that cap, 3.0 million evaluations and 13 to 16 minutes);
- **NEB, descent start**: the paper's pipeline: BITSS, descent from its two
  final images, the joined paths resampled into 17 images, NEB (two runs at
  1 %, one at 5 degrees);
- **single-ended climb** from one stable shape, kicked 0.5 mm in a random
  direction.

Repeats were cut where runs are long: the searches marked with fewer runs in
the tables below, and three runs per search at 5 degrees. Seed 0 starts from
the exact stable shapes (or the straight line); seeds 1-4 change each starting
image by a random combination of the 10 softest modes of a stable shape
(coefficients of standard deviation 0.5 mm). Every evaluation of the energy and
its gradient for one configuration counts once, for every method (a counter
inside the energy); Hessian work is counted separately. Wall times were
measured on one CPU core of a shared, loaded machine, so they are indicative
only.

How often each search reached T (runs reaching T of runs made; what the
others reached, after Newton steps):

| Search | Inner solver | 1 % | 1 %, right end 5 deg |
|---|---|---|---|
| BITSS, the code's route, one weight counter | second order | 1 of 1 | - |
| BITSS, the code's route, weight counter per step | second order | 1 of 1 | - |
| BITSS, f = 0.05, alpha = 10, E_B higher image | gradient-only | 4 of 5 (1 T') | 3 of 3 |
| BITSS, f = 0.05, alpha = 10, E_B image average | gradient-only | 5 of 5 | 2 of 2 |
| BITSS, f = 0.5, alpha = 10, E_B higher image | gradient-only | 0 of 5 (5 straight state (index 3)) | - |
| string + climb | gradient-only | 3 of 5 (2 T') | 1 of 3 (2 T') |
| NEB, straight start | gradient-only | 0 of 1 (1 straight state (index 3)) | 0 of 1 (1 not converged, near no stationary point) |
| NEB, straight start, bisector tangent | gradient-only | 0 of 1 (1 straight state (index 3)) | - |
| NEB from the descent paths (the paper's pipeline) | gradient-only | 0 of 2 (2 not converged, near no stationary point) | 0 of 1 (1 not converged, near no stationary point) |
| single-ended climb from S1 | gradient-only | 1 of 5 (4 T') | 3 of 3 |
| single-ended climb from S2 | gradient-only | - | 2 of 3 (1 S2) |

The row of the single-ended climb from S1 at 1 % is the stored run. A rerun on 13 November 2026 reached T from each of
its first three starts, so the code no longer reproduces this row; it was not replaced. The outcomes of these searches
can differ between runs and machines.

Cost of the gradient-only searches: gradient evaluations to the end of the
search, median over the runs [range], and the sparse Hessians assembled by the
searches that use them:

| Search (gradient-only) | 1 % | 1 %, right end 5 deg |
|---|---|---|
| BITSS, f = 0.05, alpha = 10, E_B higher image | 113,006 [112,962, 113,036] | 98,328 [96,644, 100,182] |
| BITSS, f = 0.05, alpha = 10, E_B image average | 112,992 [112,904, 113,038] | 99,543 [98,406, 100,680] |
| BITSS, f = 0.5, alpha = 10, E_B higher image | 13,440 [11,502, 14,174] | - |
| string + climb | 392,259 [387,945, 394,748]; Hessians 139 [96, 163] | 336,006 [335,525, 337,155]; Hessians 128 [123, 139] |
| NEB, straight start | 3,000,017 (1 run) | 3,000,017 (1 run) |
| NEB, straight start, bisector tangent | 3,000,017 (1 run) | - |
| NEB from the descent paths (the paper's pipeline) | 3,173,798 [3,165,113, 3,182,483] | 3,200,353 (1 run) |
| single-ended climb from S1 | 23,137 [20,281, 25,673]; Hessians 231 [202, 256] | 25,518 [23,063, 26,545]; Hessians 254 [230, 264] |
| single-ended climb from S2 | - | 24,111 [20,657, 202,001]; Hessians 240 [206, 2001] |

Cost of the second-order route at 1 % (from the stored states, one run each;
each evaluation computes both images' gradients, the two Hessians are
assembled where a step is taken and the solve goes on, and each Jacobian is
factorised once):

| Counter reading | evaluations | gradient evaluations | energy-only evaluations | Hessian assemblies | sparse LU factorisations | wall time (s) |
|---|---|---|---|---|---|---|
| one counter over the search | 706 | 1,532 | 3,256 | 320 | 160 | 4 |
| counter restarted every step | 315 | 750 | 2,134 | 460 | 230 | 4 |

The two kinds of cost are given side by side, not as a ratio. Every inner
minimisation of the gradient-only BITSS stopped at its 300-step cap, so the
cap sets that count (59 x 3 x 300 x 2 = 106,200 of its 113,006 evaluations);
the second-order route stops on its tolerances and also assembles Hessians and
factorises them. Turning a Hessian into gradient evaluations takes a
convention: counting an assembly as its 18 colours x 2 gradient evaluations per
Hessian-vector product, and an energy as half a gradient evaluation, the two
second-order runs come to 14,680 and 18,377. In the run with one counter the
images were still 63.80 mm apart at the end, so its count is not the cost of a
completed search. A comparison with the same stopping rule and converged inner
solves was not run.

- **What they found.** BITSS reached T from almost every start: 4 of 5 at 1 %
  (once T') and every start at 5 degrees, with either barrier estimate. The
  string method with a climb found T in 3 of 5 and 1 of 3 runs, otherwise T'. A
  climb from one stable shape found T' in 4 of 5 runs at 1 %, where T' is only
  1.3e-4 mJ higher, but T in 5 of 6 at 5 degrees, where T' is 0.0074 mJ higher.
  BITSS with f = 0.5 and the 300-step inner cap ended on the nearly straight
  index-3 state in all runs; with a 2000-step cap (in `run.py`) it reached T.
- **The bands relaxed by FIRE did not converge with our settings.** None of
  the six bands converged within 200,000 iterations: unit masses, no
  preconditioning, a time step up to 0.3 (above 2/sqrt(lambda_max) = 0.296, the
  stability limit of the stiffest mode, lambda_max = 45.7 mJ/mm^2), k = 1e-5,
  force tolerance 1e-7 and the climbing image started below a force of 1e-5,
  one or two runs. From the straight line the highest image sat on the nearly
  straight index-3 state at 1 % (the straight line between S1 and S2 passes
  through it) and on no stationary point at 5 degrees; from the descent paths
  the climbing image was still approaching T at 1 % (2.6 and 4.2 mm from it)
  and never started at 5 degrees. The elastic band was not tested further
  (another time step, preconditioning, other k). The root solves in
  `matlab_route.py` start from the authors' stored, nearly converged bands, so
  their 4 to 9 iterations are not comparable with these runs.
- **The paper's alpha test** (5 %, left end 17 degrees, Fig. 6), with the
  second-order route from our 17-degree stable shapes. With the weight counter
  restarted at every step (the reading closest to the stored 1 % history),
  alpha = 10 ends with the midpoint falling into S1 and alpha = 20 ends with
  both images at 0.094677 mJ, their midpoint 0.40 mm from T, and Newton steps
  reach T, as in Fig. 6. With one counter over the search the outcome is the
  same: alpha = 10 ends with the midpoint falling into S1 (its images are still
  254 mm apart), and alpha = 20 ends with both images at 0.094781 mJ, their
  midpoint 0.20 mm from T. Our 17-degree energies
  differ from the printed ones by 0.5 to 1.4 % (see Differences). The
  gradient-only BITSS does not reach the saddle region with either alpha
  (images at 0.086 to 0.088 mJ, 26 to 34 mm apart, every inner minimisation
  stopped by its cap), so it does not test alpha
  (`results/methods_rot17_alpha.json`).

## Differences from the paper and the authors' code

Model and setup (details and sources in `SETUP.md`):

- **Mesh.** The printed numbers belong to the repository's 99 x 4
  linear-triangle mesh (99 divisions of 1.0101 mm; the paper, p. 6, says 1 mm).
  On this mesh the beam deflects 32.6 % less than beam theory in bending and
  buckles at 1.47 times the classical clamped strain (the bending stiffness of
  linear triangles; `verification/plane_strain`). The paper reports no mesh
  study. On our twice-refined mesh (198 x 8) the 1 % barrier is 0.0077 mJ (table
  above).
- **End rotation.** The paper does not say about which point an end turns.
  Turning about the end's mid-thickness point gives the 5-degree numbers
  (0.0084, 0.0144, 0.0171 mJ); turning about a corner changes the stable
  energies by about 11 % (`run.py --variants`). The 5-degree text (pp. 7 and 10)
  turns the right end clockwise (p. 10 calls the angle phi_1, Fig. 5 labels it
  phi_2), the Fig. 2 caption says counterclockwise; the clockwise turn gives
  the printed energies. For 17 degrees the text (p. 11) turns the left end
  clockwise, which makes the downward shape the lower one, while Fig. 6
  (caption on p. 10) draws it upward; both turns are run.
- **The 17-degree case** (5 % compression) is not in the authors' repository:
  the Abaqus file's step named "Rotate" moves the right indenter across the
  beam and turns no end. Our energies differ from the printed 0.0391 / 0.0878 /
  0.0957 mJ by +1.4, -0.5 and -0.8 % (left end clockwise). Turning the right end
  clockwise gives identical energies on this mesh, which keeps a half turn
  about the centre; the counterclockwise turn differs by at most 2.3e-4 mJ;
  corner pivots move S1 and S2 the same way. No single change of the angle or
  of the compression gives all three printed values: from the slopes of the
  energies at 17 degrees and 5 %, the angles that would give each printed value
  are 17.57, 17.37 and 16.15 degrees, and the compressions 4.94, 5.03 and
  5.04 %; the pair (17.48 degrees, 4.991 %), which gives the printed S1 and S2,
  gives T = 0.0942 mJ, 1.5 % below the printed value. The cause is not
  established without the authors' 17-degree inputs.
- **The symmetric path.** The paper (p. 9) holds "the middle section of the
  beam (x = 0)", but the authors' mesh has no node row at x = 0. The section
  nearest to it (x = +0.505 mm) held straight gives 0.019358 mJ; held at its
  positions in S1, 0.019167 mJ; the free index-2 point, 0.019422 mJ. The paper's
  0.0193 lies within this range.
- **Derivatives.** The authors' code computes the force by complex steps
  (dh = 1e-5; relative error about 1e-5 on distorted triangles) and the
  stiffness from real parts of complex steps (median relative error 3e-7,
  largest 7e-5; verification check 1); here derivatives are exact (automatic
  differentiation).

Methods (text and code):

- **BITSS barrier estimate.** The paper (p. 5) takes the highest energy along
  the straight line between the images minus the *average* of the two image
  energies; the code (`bitss_hessian.m`, line 189) subtracts the *higher* of the
  two. Both are available (`eb_reference`) and compared.
- **BITSS weight updates.** The paper updates ke and kd "every three
  callings"; the published `bitss_hessian.m` tests `min_iter`, which is not
  defined there, and stops (above). The second-order route uses the call
  counter `num_iter` (over the whole search, or restarted every step); the
  gradient-only BITSS recomputes the weights before each of three minimisations
  per distance step.
- **BITSS inner solver and stop.** fsolve on the gradient with the exact
  Jacobian (at most 200 iterations per distance step) in the code; a dogleg
  root solve with the same Jacobian and limits in the second-order route;
  L-BFGS on the BITSS energy in the gradient-only BITSS. All
  stop on the *target* distance; in the stored run the two images stopped moving
  11.96 mm apart (7.7 % of the initial 155.35 mm) after step 50, while the target
  shrank to 7.53 mm. Their final midpoint is 8.4e-6 mJ above the saddle. The
  stored band's highest image (0.020428941025 mJ) and our Newton-refined saddle
  (0.0204289410 mJ) agree within the 2e-10 mJ effect of the 9-digit node
  coordinates.
- **Descent.** The paper (pp. 3, 5) says gradient descent; the code
  (`EnergyDescentMethod.m`, lines 54-56) uses MATLAB's trust-region `fminunc`
  with the exact Hessian and records its iterates. Here a memory-1 L-BFGS path
  with capped steps, followed on the energy times 1e4 (the path does not depend
  on the scale). The second-order route starts its band from the authors'
  stored descent iterates.
- **Elastic band.** Eq. 2.7 (p. 5) and the code (`NEB_Jacobian_NewTangt.m`, FB)
  carry the opposite sign to the usual restoring spring force of Henkelman and
  Jonsson. Since the code solves the band as a root problem, the converged band
  is unaffected. In a relaxation that sign is not restoring (an image nearer
  one neighbour is pushed further towards it, so the spacing becomes uneven), so
  the FIRE relaxation here uses the restoring sign; the second-order route uses
  the code's sign. The code's climbing stage uses k = 3e-5
  (`NEB_Jacobian_NewTangt_Saddle.m`, line 15); the paper gives only 1e-5. The
  paper's tangent is the bisector (Eq. 2.8); for FIRE the improved tangent is
  the default and the bisector an option; the second-order route uses the
  bisector.
- **The mirror saddle at 5 degrees.** The paper (p. 10): "In this case, the
  mirror symmetry is lost for both stable states, and there is only one
  sinusoidal saddle point that exists - its mirror reflection disappears when
  the boundary symmetry is lost." We find, besides T (0.0171 mJ), a second
  index-1 saddle joining S1 and S2 at 0.0246 mJ, 0.0075 mJ above T, so the
  barrier is set by T; followed in rotation, it remains to at least 8.38 degrees
  (part c).

## What to take away

- **The printed numbers are this mesh's numbers.** With the authors' mesh,
  energy and boundary conditions the 1 % and 5-degree values agree with the
  paper within the rounding of its printed digits (largest differences
  0.000031 mJ for an energy and 0.000058 mJ for a barrier, against tolerances
  of 0.00005 and 0.0001 mJ; table above). Linear triangles are too stiff in
  bending on that mesh: on our twice-refined mesh the stable shapes are 22 %
  and the barrier 16 % lower (table above); a converged barrier needs a finer
  mesh or another element.
- **A transition state is one of several stationary points.** The landscape
  of this beam has two mirror transition states, symmetric index-2 saddles and
  the nearly straight index-3 state on top; which one a search finds depends on
  the search, and only the index tells them apart.
- **The mesh decides which mirror transition state is lower.** A mesh whose
  quads are all cut the same way bends the compressed beam antisymmetrically
  and favours one S-shape by 1.4 % of the barrier at 1 %; on a mesh symmetric
  under both mirrors the two are equal to 1e-16 mJ.
- **Barriers follow the loading continuously, until a shape is lost.** The
  barrier grows almost linearly with compression above the antisymmetric
  bifurcation (about 0.40 % here, below which the straight beam is the
  transition state), and the barrier out of S2 falls to zero as
  (phi_c - phi)^1.50 where S2 meets T at 8.582 degrees of end rotation.
- **Indentation reaches the transition state but not along the minimum-energy
  path**, as the paper says: the centre-controlled path passes through T, below
  the path elsewhere.
- **The authors' scripts and their stored outputs.** The stable-shape and
  indentation scripts run as published and give the stored outputs (S2 to
  6e-10 mm; the indentation to all 12 printed decimals at 998 of 1000 steps).
  The band script needs a two-line change to its output block and then gives the
  stored bands to 6e-6 mm. The BITSS script needs a change to run (line 231); no
  reading of that line that we tried follows the stored history beyond row 19.
  Every run ends next to T.
- **Which saddle a search finds depends on its start and settings.** The climb
  from one stable shape found the higher mirror saddle T' in 4 of 5 runs at
  1 %, the string method in 2 of 5. With our settings, BITSS with f = 0.5 and a
  300-step inner cap ended on the nearly straight index-3 state (with a
  2000-step cap it reached T), and the band from the straight line stopped
  there unconverged.
- **The costs of the two solver kinds are not comparable as run.** The
  gradient-only BITSS count is set by its inner cap; the second-order route
  also assembles and factorises Hessians (both given above,
  side by side). Our FIRE settings did not converge the band, and the elastic
  band was not tested with other settings.
