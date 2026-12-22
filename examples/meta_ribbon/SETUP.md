# Setup of the meta-ribbon example (Step 0)

Source: W. Huang, T. Yu, K. J. Hsia, S. Adriaenssens, M. Liu, Integration of kinks and creases enables tunable
folding in meta-ribbons, *Matter* 7, 3007–3023 (2024), doi:10.1016/j.matt.2024.04.031 (open access). Pages of the
article are cited as printed (p. 3007–3023); the supplemental information (Document S1) by its printed page
(supp. p. 1–17). The videos were not available.

Each item gives the paper's value with its source, then what this example does. The paper's model is a discrete
elastic rod; this example uses the repository's shell (`reconfig.models.gingold_shell`). Every comparison with the
paper is therefore a difference between two models, reported without PASS or FAIL.

## 1. The paper's model

| Item | Paper | Source | Here |
|---|---|---|---|
| model | discrete elastic rod (DER), closed loop, 4N unknowns (positions and twist angles) | p. 3018–3019, Eqs. 4–9 | Gingold discrete shell: triangles with membrane energy and hinge bending (Koiter density), nodal positions only |
| energies | stretching EA (a penalty), bending EI1 (in plane), EI2 (out of plane), twisting GJ | Eq. 9, p. 3019–3020 | membrane (stretching and in-plane bending of the strip) and bending (out-of-plane bending, twisting, anticlastic bending) of the shell |
| stiffness ratios | a = EI1/GJ = 274.66, b = EI2/GJ = 0.69, c = 1.00, from w/t = 20 and lambda = 0.32 | supp. p. 2, Eqs. S6–S7 | in the narrow-strip limit the shell has EI1 = E t w³/12, EI2 = E t³ w/12, GJ = E w t³/(6(1 + nu)) (Kirchhoff plate: lambda = 1/3), so a = (1 + nu)/2 (w/t)², b = (1 + nu)/2. With w/t = 20 and nu = 0.373 these are 274.6 and 0.6866, the paper's values |
| Poisson's ratio | not given (nu appears only as a symbol) | supp. p. 1–2 | 0.373, chosen so that the shell has the paper's a and b (above). The paper's own numbers imply nu = 6 lambda b − 1 = 0.318 with its lambda = 0.32: the shell needs a different nu because plate theory has no edge correction of the torsion constant |
| length | l = 1 m | supp. p. 5 | l = 1 |
| width, thickness | w/t = 20 (simulation); samples w = 5.0 mm, t = 0.25 mm | supp. p. 2; p. 3021 | t = w/20; w = l/100 (chosen; the rod is the limit w/l -> 0: Section 4) |
| energy unit | E is normalised by GJ (with l = 1 m) | p. 3011 (Eq. 1); supp. p. 5 | the shell's own GJ = E w t³/(6(1 + nu)) is set to 1 and l = 1, so the energy is the paper's E |
| energy at the folds | not counted: "as we ignore the energy at the creases" | p. 3013 | the shell energy of the strip is E; the rigid-crease penalty (below) is reported apart and is small |
| discretisation | N nodes; N not given | p. 3018 | near-equilateral triangles, two rows across the width, cell length about w/1.73 along: 176 cells along an 8-fold ring (Section 4) |
| solver | dynamic relaxation (implicit Euler, Rayleigh damping) to the stable state reached | p. 3020, Eqs. 10–11 | trust-region Newton minimisation with the exact sparse Hessian from the previous state plus a random perturbation of 1e-6 l (seeded), and pseudo-arclength continuation through folds (`reconfig.jax.continuation`) |
| continuation | AUTO 07P on the Kirchhoff rod with tanh-regularised folds; stable and unstable branches | p. 3021; supp. p. 3–4, 9–12 | the shell's equilibria followed in the fold angle with the stability index at every point |
| rigid-body motion | not stated (the damping term alpha M q-dot acts on it, p. 3020) | — | three point constraints on the centre line (one node fixed, one node opposite fixed in y and z, one node a quarter round fixed in z): they remove the six rigid motions and carry no load at any equilibrium |
| contact, gravity | contact and friction ignored; gravity not stated | p. 3020 | none |

## 2. Geometry and how the folds enter

| Item | Paper | Source | Here |
|---|---|---|---|
| kinks | in-plane turn psi at a node: rest curvature kappa_bar_1 Delta l = 2 tan(psi/2), with "a relatively large stiffness a_i" | p. 3011, Eq. 2; supp. p. 9, Eq. S16 | a corner of the flat planform: the strip turns in its plane by psi; the nodes of the corner lie on its bisector (a mitre joint, as for a strip cut with a kink, p. 3021) |
| polygon between kinks | straight (zero rest curvature) | supp. p. 9 | straight sides of length l/N |
| psi = 0 | "makes a circular cylinder" | p. 3011 | the straight strip closed into a cylindrical band |
| creases | out-of-plane turn phi at a node: kappa_bar_2 Delta l = 2 tan(phi/2), with "a relatively large stiffness b_i" | p. 3013, Eq. 3; supp. p. 11, Eq. S17 | a rest dihedral angle phi on the hinges of a straight line of edges across the strip (a seam of the mesh), made rigid by a penalty (k/2)(theta − phi)² per hinge, k = 100 times the shell's own hinge stiffness D L/s; ``Th0`` is used, which acts on interior hinges only (``kappa0`` of the shell would also act on boundary edges) |
| annulus between creases | non-zero rest geodesic curvature, flat and stress-free at phi = 0 | supp. p. 11; p. 3013 | a flat annulus of centre-line radius l/(2 pi) |
| crease directions | "the prefactor ±1 is used to prescribe the bending direction", written (−1)^i in Eq. S12 | supp. p. 4 | all creases fold the same way. Reason: the paper's statement that two creases give a zero-energy mode (p. 3013) holds only when both fold the same way (two half-annuli turning about their common diameter); with opposite signs it does not. The figures (Fig. 3 insets) show all creases folded to the same side |
| kink and crease at one fold | both at the same node, the two rest curvatures at once | p. 3013–3014 | the mitred corner of the kinked strip is folded about its bisector. The rod's node turns the frame by one rotation with Rodrigues vector (tan(psi/2) about the normal, tan(phi/2) about the width); the mitred corner folded by phi_s does the same when tan(phi_s/2) = cos(psi/2) tan(phi/2). The paper's phi is converted with this relation (`ring.shell_fold_angle`) |
| ground states of the octagon | (psi, phi) = (45°, 0) and (135°, 0), E = 0 | p. 3014 | the same (a check of the model) |

## 3. Loading and protocols

| Item | Paper | Source | Here |
|---|---|---|---|
| fold angles | raised from 0 to 160° | p. 3011, p. 3013 | the paper's protocol (steps of 2°, each relaxed from the previous shape) where the relaxation converges: the creased rings up to 70-100°, the kinked ring's dome (0-44°); everywhere else the equilibria are followed by pseudo-arclength continuation from exact zero-energy shapes (the flat annulus, the flat octagon and star, the folded creased ring at phi\*, the rigid meta-ribbon polygons), with the stability index at every point and branch switching at pitchforks. Relaxation from far away crawls in this model: a rotation of order 0.3 rad stretches the triangles at second order against a membrane far stiffer than the softest bending modes |
| order of the angles | the angle is only raised; no sweep back | p. 3011–3016; supp. p. 13 | both directions: each branch is followed up and down through its folds, so both ends of a bistable interval are found |
| Fig. 4 cuts | phi fixed at 60°, 120° with psi swept; psi fixed at 60°, 120° with phi swept | p. 3014; Fig. 4 on p. 3015 | the same cuts, by continuation from the rigid polygon (zero energy) where the cut meets tan²(psi/2) + tan²(phi/2) = tan²(3 pi/8), both ways, and from the stable state at the small end of the cut (the paper does not say how its starting state was made) |
| Fig. 6 | N = 8 kinks with psi = 80° and N = 8 creases with phi = 80°; a vertical displacement d at the midpoints of two sides; the midpoints of two other sides slide on the line through them; "the boundary and loading conditions are identical" for the creased ring | p. 3016; Fig. 6A, 6D | the same held path, followed in d by continuation from the stable saddle: for the kinked ring the centre-line nodes at the midpoints of two opposite sides are held at height d and those of the two sides at 90° to them slide on a horizontal line (one of them also fixed along it, which removes the last rigid motion); for the creased ring the marked points are creases, as Fig. 6D shows (the lower red circle sits on a cusp of the lower outline in every shape), so the centre-line nodes at four creases are used; E and the reaction F = dE/dd are recorded and every zero of F is refined on the free ring and its index counted |
| dynamic runs (Fig. 5, S5) | E = 10 MPa, rho = 10.0 g/m³, alpha = 0.001, beta = 0, 0.1–0.3 rad/s | supp. p. 13–14 | not computed (not required) |

## 4. Choices this example makes, and their checks

- **Mesh.** On right-angled triangles (a quad mesh cut along diagonals) the Gingold shape operator gives 3.17–4.98
  times Koiter's energy for a uniform twist, while cylindrical bending is exact; on equilateral triangles both are
  exact (`tests/test_closed_strip.py`). A folding strip twists everywhere, so the ring is meshed with
  near-equilateral triangles, one edge along the strip; at each fold a straight seam crosses the strip (two
  half-equilateral triangles per row, which add about the twisting energy of half a strip width per seam).
- **Free edges: the ghost rows.** The Gingold shell computes a triangle's curvature from the dihedral angles at its
  three edges; at an edge with no neighbouring triangle it takes that angle as zero. On the equilateral grid a strip
  bent along its length needs a non-zero angle at its boundary edges, so with that rule the band of Section 5 came
  out 30 % too stiff (17.58 against 13.55). The model therefore has one row of triangles outside each free edge, the
  ghost rows, with Young's modulus 1e-6 of the strip's (`ghost_ratio`): every boundary edge of the strip becomes a
  hinge whose angle the strip sets by minimising its own bending, a discrete moment-free edge. The ghost rows'
  energy is not part of E (it is reported apart). On the band it is 2e-5 and the band energy is the same for
  ghost moduli 1e-4, 1e-6 and 1e-8 of the strip's. At the mitred corners of the kinked saddle the ghost rows are
  strained (README Part 2.1): there the barrier between neighbouring copies of the saddle depends on their modulus
  (`studies/ghost_check.py`), and is not established at this mesh.
- **Width.** w = l/100, two rows across. The band (Section 5) gives 13.765 against the rod's 13.551 (+1.6 %), with
  +0.61 % at w = l/200 and +0.24 % at l/400: a finite strip cannot bend anticlastically for free, and the rod is
  the limit w/l -> 0. One refinement of the creased ring's key numbers at w = l/200 (README Part 2.1): the folded
  family loses stability at 27.75 deg instead of 23.11 deg; the open family, followed by continuation from the
  flat annulus with branch switching where the eight-fold symmetric ring loses stability, ends at 113.71 deg instead of
  116.31 deg; at 80 deg the barriers fall from 12.89 and 17.69 to 11.45 and 15.91 (about -10 %). Every one of these
  numbers moves towards the paper's rod values; the barriers are not converged in the width at w = l/100.
- **Rigid creases.** Penalty factor 100: the crease angle is held to within the deviation printed with each result.
- **In-plane stiffness.** With two rows of constant-strain triangles the strip's in-plane bending stiffness is 1.5
  times E t w³/12 (a = 413 instead of 275, from a planar over-curved ring). The paper notes that its results do not
  depend on a once EI1 ≫ EI2 (supp. p. 9–10).

## 5. Statements about the paper checked in the PDF

Confirmed: ring of N kinks at the corners of a polygon (psi) or N radial creases of an annulus (phi) (p. 3009,
Fig. 1A); E = 0 at psi = 2 pi/N and 6 pi/N (p. 3011); collapse against psi N (Fig. 2K); creases continuous for
N <= 6 and jumping for N >= 7 (p. 3013); collapse with (N − 2)² before the jump (Fig. 3K, p. 3013); the map over
(psi, phi) for N = 8 with cuts at phi = 60°, 120° and psi = 60°, 120° (Fig. 4, p. 3014); three stable saddle-like
shapes at psi = 80° and phi = 80° switched by a displacement (Fig. 6, p. 3016); DER with a stiff local constraint
and dynamic relaxation (p. 3011, 3013, 3020); samples w = 5.0 mm, t = 0.25 mm (p. 3021); l = 1 m (supp. p. 5);
dynamic parameters (supp. p. 13).

Additions: the paper's text gives 6 pi/N for the creases' second zero-energy angle too (p. 3013,
"the second energy-free configuration after folding occurs when the creased angle equals 6 pi/N_c"); the folded
creased annulus closes at the closure angle cos(phi\*/2) = cos(3 pi/N)/cos(pi/N), 131.06 deg for N = 8 (geometry,
README Part 1.1), where the paper's own computed curve has its minimum (Fig. 3F, 131.3 deg read). The supplement
prints "2 pi b ~ 13.55" (supp. p. 7, 9); 13.55 is 2 pi² b. The text of p. 3015 and the movie list (supp. p. 15) say
psi = 60° folds smoothly under creasing, the legend of Fig. 5B and Fig. 4D–E with p. 3014 say it jumps; this example
computes it.

Not given in the paper: the number of nodes, the fold stiffness factor, Poisson's ratio, EA, the static damping,
the sides loaded in Fig. 6 and the units of d and F there (read here as lengths in l and forces in GJ/l²).
