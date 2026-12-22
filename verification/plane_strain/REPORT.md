# Verification of the plane-strain model

`reconfig.models.plane_strain`: linear triangles with the compressible
neo-Hookean energy of Wan et al. (2024), Eq. 2.9,

W(F) = mu/2 (tr F^T F - 2) - mu ln J + lambda/2 (ln J)^2,

in plane strain (F is 2x2), per unit out-of-plane depth. Parameters of every
check: mu = 1 MPa, lambda = 3 MPa, beam L = 100 mm, t = 2 mm. Commands are run
from the repository root with `XLA_PYTHON_CLIENT_PREALLOCATE=false` on one NVIDIA
A100 (JAX 0.10, float64). Outputs are in `results/`.

The plane-strain modulus used against beam theory is E' = E/(1 - nu^2) =
4 mu (lambda + mu)/(lambda + 2 mu) = 3.2 MPa (E = 2.75 MPa, nu = 0.375): at small
strain the energy is linear elasticity with Lame constants mu and lambda (check 2),
and a beam bending in the plane with eps_zz = 0 and sigma_yy = 0 has
sigma_xx = E/(1 - nu^2) eps_xx. Bending stiffness E' I with I = t^3/12 per unit
depth; shear modulus G = mu.

## 1. Against the authors' code and data

```
python verification/plane_strain/check_authors.py --authors-repo PATH
```

PATH is a clone of the authors' repository (commit 7ffa9d4). `authors_element.py`
is a literal NumPy transcription of their MATLAB element
(`element_energy_force_stiffness`, complex-step force and stiffness).
Output: `results/authors_check.txt`, `.json`. All 9 checks PASS.

| Check | Result |
|---|---|
| Mesh: `beam_mesh(99, 4, "up")` against `BuckleBeam_y1_Left_mesh4-50.inp` (rotated into the paper's frame) | 500 nodes, 792 triangles; the same triangles with the same vertex order (792/792); nodes within 1.8e-6 mm (their coordinates are printed to 9 digits) |
| Element energy, 2000 random triangles and nodal positions | largest relative difference 3.4e-14 |
| Gradient against their complex-step force with a tiny step (dh = 1e-20) | 1.1e-13 |
| Gradient against their force with their step dh = 1e-5 | 1.0e-5 for the most distorted random triangles; doubling dh multiplies the difference by 4.000, the dh^2 truncation of the complex step |
| Hessian against their stiffness (real parts of complex steps, dh = 1e-5) | largest relative difference 7.1e-5, median 3.1e-7 (their second derivatives carry rounding of about 1e-16/dh^2) |
| Energies of their 20 stored states (S1, S2, two BITSS images and their midpoint, 15 NEB images) | the transcription and the JAX energy on their printed mesh reproduce the stored energies to 5e-13 mJ (stored to 12 digits); on the generated mesh to 6.8e-10 mJ, from the 2e-6 mm rounding of their node coordinates |
| y_c | minus the code's x of node 56 (the paper's frame), to 5e-13 mm |

## 2. Closed forms, rigid motion, gradient

```
python verification/plane_strain/check_closed_form.py
```

Output: `results/closed_form.txt`, `.json`. All 12 checks PASS.

| Check | Result |
|---|---|
| Affine deformations (two stretches, two shears, one random F) on the up, down and checkerboard meshes: E = W(F) L t | largest relative difference 7.5e-15 |
| Simple shear, g = 0.37: E = mu g^2/2 L t | 13.6899999999999 vs 13.69 |
| Rigid rotation (0.7 rad) and translation | E = 5e-15, largest gradient component 1.6e-13 |
| Gradient against central differences (h = 1e-5) along random directions, six configurations of the clamped beam | largest relative error 4.6e-9 |
| Second derivative of W at F = I | equals lambda d_ij d_kl + mu (d_ik d_jl + d_il d_jk) exactly |
| Inverted triangle | E = inf, gradient finite |

## 3. Small-deflection bending against beam theory

```
python verification/plane_strain/check_bending.py
```

Uniform transverse body force, linear response u = K^-1 f with the exact Hessian at
the reference state. Reference: Euler-Bernoulli with E' = 3.2 MPa plus Timoshenko's
shear term (kappa = 5/6; 0.6 % of the bending term clamped-clamped, 0.05 % for the
cantilever). Output: `results/bending.txt`, `.json`. All 4 checks PASS.

FE deflection / beam theory:

| Mesh (divisions along x thickness) | 99 x 4 | 198 x 8 | 396 x 16 | 792 x 32 |
|---|---|---|---|---|
| clamped at both ends, authors' pattern (every quad cut the same way) | 0.6736 | 0.8876 | 0.9661 | 0.9886 |
| clamped at both ends, checkerboard | 0.7628 | 0.9251 | 0.9770 | 0.9915 |
| cantilever, authors' pattern | 0.6765 | 0.8911 | 0.9688 | 0.9906 |
| cantilever, checkerboard | 0.7707 | 0.9285 | 0.9796 | 0.9935 |

Linear triangles are too stiff in bending (shear locking). On the authors' mesh
the beam deflects 32.6 % less than beam theory, i.e. its bending stiffness is
1.48 times too high; the error falls by about 3 to 4 per halving of the mesh.

## 4. Euler buckling strains

```
python verification/plane_strain/check_buckling.py
```

The compressed equilibrium (Newton from the uniformly compressed beam) and the
strain at which an eigenvalue of its Hessian crosses zero (secant method).
Classical clamped-clamped values (independent of the modulus):
eps_1 = pi^2 t^2/(3 L^2) = 1.31595e-3; eps_2 = 2.0457 eps_1; eps_3 = 4 eps_1;
with Timoshenko's shear correction eps_1 = 1.30933e-3. Output:
`results/buckling.txt`, `.json`. All 5 checks PASS.

| Mesh | unknowns | eps_1 | eps_1 / classical |
|---|---|---|---|
| 99 x 4, authors' pattern | 980 | 1.93613e-3 | 1.4713 |
| 198 x 8 | 3546 | 1.47184e-3 | 1.1185 |
| 396 x 16 | 13430 | 1.35466e-3 | 1.0294 |
| 792 x 32 | 52206 | 1.32503e-3 | 1.0069 |
| 100 x 4, checkerboard | 990 | 1.69382e-3 | 1.2872 |
| 200 x 8, checkerboard | 3582 | 1.41115e-3 | 1.0723 |

On the checkerboard meshes (symmetric under both mirrors) the first three modes
are symmetric, antisymmetric and symmetric, with eps_2/eps_1 = 2.0433 and 2.0427
(classical 2.0457) and eps_3/eps_1 = 3.9997 and 3.9952 (classical 4).

**The authors' mesh buckles at 1.47 times the classical strain.** This is the
locking of check 3 (the buckling strain is proportional to the bending stiffness).
The finest mesh is 1.2 % above the Timoshenko-corrected value; the error falls by
about 4 per halving.

### The compressed beam is not straight on the authors' mesh

On the meshes whose quads are all cut the same way, the compressed equilibrium
bends antisymmetrically (largest mid-plane deflection, odd in x; the even part is
below 1.4e-13 mm in every case):

| Mesh | 0.5 eps_1 | eps_1 | 2 eps_1 |
|---|---|---|---|
| 99 x 4, "up" (authors) | -1.26e-3 mm | -2.99e-3 mm | -1.08e-2 mm |
| 99 x 4, "down" (mirror) | +1.26e-3 mm | +2.99e-3 mm | +1.08e-2 mm |
| 198 x 8, "up" | -4.9e-4 mm | -1.26e-3 mm | -9.9e-3 mm |
| 100 x 4, checkerboard | below 1e-15 mm | below 1e-15 mm | below 1e-15 mm |

The diagonals couple compression to shear. Such a mesh is symmetric under a half
turn about the centre but not under either mirror. The symmetric buckling modes
change sign under the half turn, so their bifurcations stay clean (eps_1 above);
the antisymmetric mode does not, so on these meshes its bifurcation (eps_2) is
imperfect: the eigenvalue has no clean zero crossing (Newton jumped branches when
we tried), and the two mirror-image antisymmetric shapes are not equivalent. This
is the "numerical bias" that the paper (p. 8) says selects one of the two mirror
transition states.

## Fast tests

`tests/test_plane_strain.py` (12 tests, about 15 s): mesh layout and symmetry,
affine closed forms, rigid motion, small-strain limit, the transcribed element on
a small mesh, gradient against finite differences, inverted triangles, end
positions under compression and rotation (centre and corner pivots), held
coordinates, and the locking ratio 0.6736 on the authors' mesh.
