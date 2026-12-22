# Setup check: the clamped buckled beam of Wan et al. (2024)

Written before any long run. Each item gives the place in the paper and in the
authors' code, and what this example uses. Where the two differ, or the paper
leaves a choice open, the last column says what is run.

- Paper: G. Wan, S. J. Avis, Z. Wang, X. Wang, H. Kusumaatmaja, T. Zhang,
  *J. Mech. Phys. Solids* 183, 105503 (2024), Section 3 and Figs. 2-6.
- Code: github.com/tengzhang48/Transition-State-and-Minimum-Energy-Path-of-Bistable-Elastic-Continua
  (commit 7ffa9d4, 3 Oct 2023), folder `MATLAB/Example/Buckle_Beam_cp001`.
  Only the 1 % case without end rotation is in the repository.

Coordinates. The paper puts the beam along x, with the origin at its centre
and y through the thickness. The code puts the beam along y (from -50 to 50
mm) and the thickness along x. This example uses the paper's frame:
x_paper = y_code, y_paper = -x_code (a rotation, so element orientations and
energies are unchanged). The paper's y_c is minus the code's x of node 56.

## Material

| Item | Paper | Code | Used here |
|---|---|---|---|
| Strain energy density | Eq. 2.9: W = mu/2 [tr(F^T F) - 2] - mu ln det F + lambda/2 (ln det F)^2 | `strain_energy_density`: the same, with I1 = tr(F^T F) of the 2x2 F | the same |
| mu, lambda | 1 MPa, 3 MPa (Section 3, p. 6) | `mu = 1; lambda = 3` | the same |
| Plane strain | "plane strain" (Section 2.3); F is 2x2, F33 = 1 | F is 2x2 | the same |
| Small-strain constants (derived) | not stated | not stated | E = mu(3 lambda + 2 mu)/(lambda + mu) = 2.75 MPa, nu = lambda/(2(lambda + mu)) = 0.375, plane-strain modulus E' = E/(1 - nu^2) = 4 mu (lambda + mu)/(lambda + 2 mu) = 3.2 MPa |

The Abaqus input in the repository uses E = 0.18 MPa, nu = 0.45. It only
makes initial guesses; every reported state is re-solved in MATLAB with the
energy above.

## Element and energy unit

| Item | Paper | Code | Used here |
|---|---|---|---|
| Element | linear triangles (Section 2.3) | `element_energy_force_stiffness`: constant F from dN/dX, one-point rule, weight 1/2 times det(dx/dxi) = element area | the same |
| Derivatives | not stated | force by complex step, dh = 1e-5 (relative error up to 1e-5 on distorted triangles; verification check 1); Hessian from the real part of complex steps, dh = 1e-5 (median relative error 3e-7, largest 7e-5) | exact automatic differentiation (JAX) |
| Energy unit | mJ | energy per unit out-of-plane depth, N mm/mm | N mm per mm of depth, reported as mJ, i.e. a beam 1 mm deep (the paper's unit) |

## Geometry and mesh

| Item | Paper | Code | Used here |
|---|---|---|---|
| Length L, thickness t | 100 mm, 2 mm (p. 6) | .inp: y from -50 to 50, x from -1 to 1 | the same |
| Mesh size | 1 mm along the length, 0.5 mm through the thickness (p. 6) | .inp: 99 divisions along the length (100/99 = 1.0101 mm), 4 through the thickness; 500 nodes, 792 triangles | the code's mesh, 99 x 4, rebuilt by `beam_mesh` and checked node by node against the .inp |
| Triangulation | not stated | every quad split by the same diagonal (lower left to upper right in the paper's frame) | the same; the opposite diagonal for the mirror check (the paper's remark on p. 8) |
| Symmetry of the mesh | p. 8: the mesh "introduces numerical bias to the ideally mirror symmetry" | invariant under a half turn about the centre, not under either mirror | the same; consequences in the landscape step |
| Node at the centre | p. 7: y_c is "the y-coordinate of the beam's center" | node 56, on the mid-plane but 0.505 mm (half an element) from the centre; the mesh has no node at mid-span | node 56's position (x = +0.505 mm in the paper's frame) for y_c |
| Refined mesh | none | none | the same pattern at twice the resolution, 198 x 8 (one run to show the mesh dependence) |

## Loading and boundary conditions

| Item | Paper | Code | Used here |
|---|---|---|---|
| Clamped ends | "two clamped ends" (p. 6) | all 5 nodes of each end edge fixed in x and y | the same |
| Compression | eps_c = (L - l)/L, l the distance between the ends; 1 % (Section 3.1), 5 % (Fig. 6) | the top end moved by 1 mm along the beam, the bottom end fixed (stored states) | one end moved by eps_c L (the right end in the paper's frame, as in the code); moving both ends gives the same energies |
| End rotation | rotation after compression (p. 7); right end clockwise by 5 degrees (pp. 7 and 10; p. 10 calls the angle phi_1, Fig. 5 labels it phi_2; the Fig. 2 caption says counterclockwise); 17 degrees at the left end, clockwise, at 5 % (p. 11; Fig. 6, caption on p. 10, draws the lower state upward) | not in the repository (the Abaqus step named "Rotate" moves the right indenter; no end turns) | each end section rotated rigidly; the right-end clockwise rotation lowers the upward state S1, as the text and the printed energies say. On this mesh mirror-image loadings give barriers up to 2.3e-4 mJ apart (the diagonals' bias) |
| Rotation centre | not stated | not in the repository | **open: run both.** About the end's mid-thickness node (primary), and about the end's corner (moves the end centre by (t/2) sin(phi) along the beam: 0.087 mm at 5 degrees, 9 % of the 1 mm shortening) |
| Symmetric path | "we prevent the middle section of the beam (x = 0) from any displacement along x-direction" (p. 9) | not in the repository | **open: run both.** The authors' mesh has no node row at x = 0. (a) hold the x displacement of the nearest row (x = +0.505 mm, the row of node 56); (b) the free stationary point found by Newton from (a), classified by its index. On a mesh with a row at x = 0 (198 x 8) the constraint is exact |
| Indentation | "a mechanical indentation on the beam's center through displacement control" (p. 9) | `fem_tri_planestrain_Newton_Indent.m`: the transverse coordinate of node 56 prescribed, its axial coordinate free; from S2, 12 mm in 1000 steps of 0.012 mm, Newton at each step | the same (point displacement of one mid-plane node) |

## Algorithm parameters

| Item | Paper | Code | Used here |
|---|---|---|---|
| BITSS shrink factor f | 5 % (p. 7) | `dist_step = 0.05` | the same |
| BITSS stop | "when the distance between two images d is below 5 % of its initial value" (p. 7) | stops when the target distance is below 5 %; the stored run's actual distance stopped at 11.96 mm, 7.7 % of 155.35 mm | stop on the target distance as the code does; record the actual distance |
| alpha, beta | 10, 0.1; alpha = 20 for 5 % with 17 degrees (Fig. 6) | 10, 0.1 | the same |
| Barrier estimate E_B | highest energy on the straight line minus the average of the two images (p. 5) | maximum over 9 interior points minus the higher of the two images | **differ: run both**; the code's form is the default |
| ke, kd update | "every three callings of the BITSS energy" (p. 5) | the update test uses an undefined variable (`min_iter`, line 231 of bitss_hessian.m): the published file stops with an error | recomputed before each of 3 minimisations per distance step, as in this repository's NumPy BITSS |
| Inner solver | fsolve (p. 4) | fsolve on the BITSS gradient with its exact Jacobian; at most 200 iterations and 200 evaluations per distance step | L-BFGS on the BITSS energy (JAX, compiled), to a stated gradient tolerance |
| Saddle estimate | average of the last two images (p. 8) | the same | the average, then Newton steps on the exact Hessian, then the index |
| Descent seeding the band | gradient descent from each BITSS image (p. 5) | `fminunc` trust-region with the Hessian, every iterate recorded | steepest-descent-like path (L-BFGS, memory 1, capped steps), recorded; the path is resampled into the band |
| NEB images | N = 5, then 9, then 17 (Fig. 3); 7 then 13 (Fig. 4); 9 and 17 (Fig. 5); N includes the end states | N counts movable images (N = 3, 7, 15) | the paper's counts (end states included) |
| NEB spring constant | 1e-5 N/mm (Figs. 3, 5); 5e-4 N/mm (Fig. 4) | 1e-5 without climbing, 3e-5 with climbing | 1e-5 (and a scan) |
| NEB spring sign | Eq. 2.7: k(|R_i - R_i-1| - |R_i+1 - R_i|) | the same sign | the restoring sign of Henkelman and Jonsson. The code's root finder converges to the same equal spacing with either sign; a relaxation needs the restoring sign |
| NEB tangent | Eq. 2.8, the bisector | the same | the improved tangent of Henkelman and Jonsson by default; the bisector as an option |
| NEB solver | fsolve (p. 5) | fsolve on the NEB force with its Jacobian; 5000 iterations without climbing, then 100 with climbing | relaxation (FIRE, JAX, all images at once) with a climbing image |

## Checks before computing

- The authors' element, transcribed literally in NumPy, evaluated on their mesh
  and their stored states, gives their stored energies to all 12 printed
  digits: S1 = S2 = 0.011286689375 mJ; the two final BITSS images
  0.020362487236 and 0.020362489159 mJ; the 15 NEB images, highest
  0.020428941025 mJ (image 8). (verification/plane_strain, check 4.)
- The paper's printed values for this case (S1 = S2 = 0.0113 mJ, saddle
  0.0204 mJ, barrier 0.0091 mJ) agree with these stored outputs within the
  rounding of the printed digits (differences -0.000013, +0.000029 and
  +0.000042 mJ; half a unit of the last digit is 0.00005 mJ).

## Each step: the authors' MATLAB solver and this example's

Files of `MATLAB/Example/Buckle_Beam_cp001`. "MATLAB route" is
`reconfig.jax.second_order` (`matlab_route.py`); "gradient-only" are the
first-order variants in `methods.py`. A difference is marked **D**.

| Step | Authors' MATLAB (file: line) | This example | |
|---|---|---|---|
| Stable shapes | Newton, dxy = kxy\fxy with the complex-step Hessian, stop when norm(f) < 1e-8, at most 1000 iterations, from an Abaqus initial guess (fem_tri_planestrain_Newton_Stable.m: 53-69) | L-BFGS from random starts (8 seeds), then Newton with the exact sparse Hessian to max\|g\| <= 1e-11 | **D** start and first solver; same end point (S2 to 6e-10 mm, energies to 1e-12) |
| BITSS stage | fsolve (default trust-region-dogleg) on grad E_BITSS with the exact Jacobian (total_gradient_Hessian), MaxIterations 200, MaxFunctionEvaluations 200, StepTolerance and FunctionTolerance 1e-8 (bitss_hessian.m: 92-95); OptimalityTolerance not set (fsolve's default 1e-6 on max\|J^T F\|, its first stop test); weights every third call (line 231, see below); E_B with the higher image energy (line 189); 2.8284 for 2 sqrt(2) (line 182) | MATLAB route: a trust-region dogleg written from the published method (Nocedal and Wright; not MATLAB's fsolve, whose rules differ), the same residual, the exact Jacobian (sparse Hessians + rank 2, Woodbury) built where a step is taken; the same limits and tolerances; weights at evaluations 1, 4, 7, ... of one counter (or of a counter restarted every step); E_B as the code. Gradient-only: L-BFGS on E_BITSS, at most 300 steps, weights before each of 3 minimisations per step | MATLAB route: **D** the solver's rules; the Jacobian is exact (the code's Hessian: complex steps). Gradient-only: **D** solver |
| BITSS outer loop | target d_i = 0.95 d_(i-1); stop when the target < 0.05 x initial (lines 63-66, 159) | the same | |
| Weight update line | `if (mod(min_iter-1,3) == 0)` (line 231): `min_iter` is defined nowhere; in MATLAB R2025a the published script stops at the first evaluation: "Unrecognized function or variable 'min_iter'" | the counter of calls (`num_iter`, declared global in the same function and printed by the code as "min_iter") | **D**: the published file cannot run; our MATLAB runs use the one-word change `min_iter` -> `num_iter` |
| Descent from the BITSS images | fminunc 'trust-region' with the Hessian, StepTolerance and FunctionTolerance 1e-6, every iterate recorded (EnergyDescentMethod.m: 54-56; starts from image 2 although the file is named BITSS1) | L-BFGS (memory 1), steps capped at 0.05 mm, on the energy x 1e4, recorded every 50 steps; the like-for-like band starts from the stored descent iterates instead | **D** solver |
| Band, no climbing | fsolve on the band force with its Jacobian (FB), k = 1e-5, MaxIterations 5000, MaxFunctionEvaluations 50000, tolerances 1e-6 (NEB_Jacobian_NewTangt.m: 15, 81-83); bisector tangent; spring force -k(\|R_i+1 - R_i\| - \|R_i - R_i-1\|) tau | MATLAB route: dogleg with the exact Jacobian (products by automatic differentiation, GMRES preconditioned by its sparse part), same k, limits and tangent, the code's sign. Gradient-only: FIRE relaxation, improved tangent (or bisector), restoring sign, k = 1e-5 | MATLAB route: the code's Jacobian treats the climbing image like the others (an approximation); ours is exact. Gradient-only: **D** solver and sign |
| Band, climbing | the same with k = 3e-5, MaxIterations 100, MaxFunctionEvaluations 100 (NEB_Jacobian_NewTangt_Saddle.m: 15, 74-76); the highest image climbs, chosen at every evaluation | the same choices | |
| Band stages | N = 3 movable images from the stored descent iterates 30 and 25 and the stored BITSS midpoint (PlaneStrain_Saddle.m: 65-70); N = 15 from the stored N = 7 band by inserting averages (lines 74-83, commented out); the step from 3 to 7 is not in the published script | MATLAB route: the same two stages from the same stored files | none |
| Indentation | node 56's x coordinate (the code's frame) prescribed, 1000 steps of 0.012 mm from S2, Newton at each step to norm(f) < 1e-8 (fem_tri_planestrain_Newton_Indent.m: 33-70) | the same node and component, 485 steps of 0.025 mm, L-BFGS at each step | **D** step size and solver |
| Band output | the output block writes 15 columns whatever N (PlaneStrain_Saddle.m: 126-133) | - | with N = 3, as published, MATLAB stops there with "Index in position 2 exceeds array bounds" after solving the band; our MATLAB runs write N columns (two-line change) |

## The published scripts, run in MATLAB R2025a

Each script was run with `matlab -batch` (two computational threads) in a copy
of `Buckle_Beam_cp001`; the repository clone was not changed. Wall times
include MATLAB's start-up (about 20 s) on a shared, loaded machine.

| Script | As published | Change made to run it | Solver work | Wall | Output against the stored files |
|---|---|---|---|---|---|
| fem_tri_planestrain_Newton_Stable.m | runs | none | Newton, 4 iterations | 49 s | S2 equals the stored state to 5.9e-10 mm |
| PlaneStrain_Saddle_BITSS.m with bitss_hessian.m | stops at the first evaluation: "Unrecognized function or variable 'min_iter'" (line 231) | `min_iter` -> `num_iter` | 59 distance steps, 1016 fsolve evaluations | 450 s | rows 1-5 of the history equal the stored rows to 5-6 digits; from step 6 the images stop moving (below); final distance 9.77 mm (stored 11.96) |
| EnergyDescentMethod.m | runs; starts from image 2 and writes the file named BITSS1 | none | fminunc trust-region, 58 iterations | 63 s | the stored descent does not start at the stored BITSS image (largest coordinate difference 0.90 mm, Euclidean distance 11.6 mm), this run starts at the image itself, so the iterates differ; both end next to S2 (largest coordinate difference 0.033 and 0.029 mm) |
| PlaneStrain_Saddle.m, N = 3 | solves the band, then stops in the output block (line 130): "Index in position 2 exceeds array bounds" (it writes 15 columns) | write N columns | no climbing: 12 iterations, 13 evaluations; climbing: solved at the start | 76 s | the band equals the stored N = 3 band to 5.4e-6 mm; middle image 0.020428941025 mJ, as stored |
| PlaneStrain_Saddle.m, N = 15 | the N = 15 block is commented out; it starts from the stored N = 7 band, which no published script makes | N = 3 block commented, N = 15 block active | 4 iterations, 5 evaluations; climbing: solved at the start | 213 s | the band equals the stored N = 15 band to 2.0e-6 mm; highest image 0.020428941025 mJ, as stored |
| fem_tri_planestrain_Newton_Indent.m | runs | none | 1000 load steps, 4392 Newton iterations | 431 s | 998 of the 1000 lines equal the stored file to all 12 decimals (largest energy difference 3.8e-7 mJ, next to the snap); peak 0.020428940148 mJ at the same step |

**The BITSS history.** Readings of line 231, each against the stored 60-row
history (actual image distance per distance step):

| Reading | Agreement with the stored history | MATLAB run |
|---|---|---|
| `num_iter`, one counter over the whole search | rows 1-5 within 1.2e-6 (relative); from step 6 every trial point is rejected ("solver stalled") and the images stay at 121.88 mm for 27 steps (stored row 6: 115.90 mm) | 1016 evaluations, 450 s, final distance 9.77 mm |
| the counter restarted at every distance step (one added line, `num_iter = 0;`) | within 0.4 % through row 19; frozen at the same rows as the stored history there (13, 15, 17, 18); later the frozen stretches fall on other rows | 439 evaluations, 242 s, final distance 21.11 mm |
| either, with `'OptimalityTolerance',1e-8` added | within 0.1 % through row 8 | 902 and 681 evaluations, 424 and 344 s, final distances 9.13 and 9.18 mm |

The step-6 stall in the first reading: steps 1-4 take 6 calls and step 5
takes 32, so step 6 starts at call 57, which does not update the weights; call
58 does, and every trial point is then rejected until the radius reaches the
step tolerance. The added line removes this stall; the mechanism itself was
not measured (the residual under the old and the new weights was not
compared). In the
stored history the images do not move in 39 of the 59 steps (for example rows
30-47 at 46.01 mm and 51-59 at 11.96 mm; Fig. 3c shows them as flat stretches
of ke). In MATLAB R2025a such a step ends at fsolve's first evaluation, because
fsolve's first-order measure ||J^T F||_inf is below its default
OptimalityTolerance (1e-6), which the script does not set; FunctionTolerance =
1e-8, which it sets, governs the change-in-||F||^2 test and the message. That
the stored run froze for the same reason is inferred from the per-step reading,
which freezes at the same rows 13-18. The stored BITSS files differ from what
the published driver writes (no final file for image 2; line 136 appends image
2 to the image-1 intermediate file); which version wrote them is not known. In
every MATLAB run both final images are at 0.02022-0.02040 mJ, in the Python
runs at 0.01865-0.02039 mJ, and in every run Newton steps from their midpoint
reach T.

**The same route in Python** (`matlab_route.py`, the same mesh as printed, the
same stored inputs, and a trust-region dogleg written from the published
method; it is not MATLAB's fsolve, so the steps differ): the evaluations per
distance step equal MATLAB's for the first four steps only. The images end
63.80 mm apart with one counter (MATLAB: 9.77 mm; 54 of the 59 distance steps
end on the solver's step test before the target distance is reached), 21.07 mm
with the counter per step (MATLAB: 21.11 mm), and 9.67 and 9.66 mm with a
first-order tolerance of 1e-8 (MATLAB: 9.13 and 9.18 mm). The band stages take
9 iterations / 10 evaluations (N = 3; MATLAB: 12 / 13) and 4 / 5 (N = 15;
MATLAB: 4 / 5), each followed by a climbing stage solved at the start, as in
MATLAB; the highest image is 0.020428941025 mJ in both, as stored.

## The 17-degree case

The repository has no rotated case: the Abaqus file's step named "Rotate"
(BuckleBeam_y1_Left_mesh4-50.inp, lines 1616-1630) moves the right indenter
across the beam and holds the top edge along it; no end turns. On the authors'
mesh at 5 % with the left end turned clockwise by 17 degrees about its
mid-thickness point, S1, S2 and T are 0.0396575, 0.0873347 and 0.0948900 mJ,
+1.4, -0.5 and -0.8 % from the printed 0.0391, 0.0878 and 0.0957. Turning the
right end clockwise gives identical energies (the mesh keeps a half turn about
the centre); the counterclockwise turn differs by at most 2.3e-4 mJ; corner
pivots move S1 and S2 the same way. From the slopes of the energies at 17
degrees and 5 % (dE/dphi -0.000978, +0.001243, -0.000954 mJ per degree; dE/deps
+0.00985, +0.01593, +0.02151 mJ per 1 %), the angle that would give each printed
value is 17.57, 17.37 and 16.15 degrees, and the compression 4.94, 5.03 and
5.04 %; the pair (17.48 degrees, 4.991 %), which gives the printed S1 and S2,
gives T = 0.0942 mJ, 1.5 % below the printed value. No single change of angle or
compression gives all three. The cause is not established without the
authors' 17-degree inputs.
