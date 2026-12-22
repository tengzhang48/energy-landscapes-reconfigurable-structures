# Setup of the spherical-capsule example (Step 0)

Source: S. Knoche and J. Kierfeld, Buckling of spherical capsules, *Phys. Rev. E* 84, 046608 (2011),
doi:10.1103/PhysRevE.84.046608, 13 pages, no supplement. Pages are those of the article (046608-1 to -13).

Each item gives the paper's statement with its source, then what this example does. This example computes the
shapes without contact; the branches with opposite sides in contact (2c, 3c, 4c) and the critical pressure p_c are
not computed here.

## 1. The paper's model

| Item | Paper | Source | Here |
|---|---|---|---|
| kinematics | axisymmetric, torsionless deformations of a thin shell of revolution | p. 2, Sec. II A | the same |
| rest shape | sphere of radius R0: r0 = R0 sin(s0/R0), z0 = R0 (1 - cos(s0/R0)), psi0 = s0/R0, s0 in [0, pi R0] | Eqs. 3, 4, p. 2 | the polygon inscribed in it, N segments of equal rest arc length |
| stretches | lambda_s = ds/ds0, lambda_phi = r/r0; e_s = lambda_s - 1, e_phi = lambda_phi - 1 | Eq. 5, p. 2 | the same, discretised (Section 2) |
| bending strains | K_s = lambda_s kappa_s - kappa_s0, K_phi = lambda_phi kappa_phi - kappa_phi0, kappa_s = d psi/ds, kappa_phi = sin psi / r; so K_s = d psi/ds0 - d psi0/ds0 and K_phi = (sin psi - sin psi0)/r0 (Eq. A5) | Eqs. 2, 6, A5, pp. 2, 12 | the same, discretised |
| energy density | w_S = (1/2) E H0/(1 - nu^2) (e_s^2 + 2 nu e_s e_phi + e_phi^2) + (1/2) E_B (K_s^2 + 2 nu K_s K_phi + K_phi^2), per rest area | Eq. 7, p. 2 | the same |
| stored energy, volume | F = int 2 pi r0 w_S ds0; V = int pi r^2 lambda_s sin psi ds0 (= int pi r^2 dz) | Eqs. 14, 33, pp. 3, 6 | sums over segments and nodes; V of the polygon of revolution exactly |
| loading | enthalpy G = F - p V; p < 0 deflates; "stored elastic energy F as a function of the volume V" at fixed V, G(p) at fixed p | Eqs. 14, 34, p. 6 | volume control: V(q) = V held, p its Lagrange multiplier; pressure control: E - p V |
| boundary conditions | r(0) = r(L) = z(0) = 0, psi(0) = 0, psi(L) = pi (closed, no kinks at the poles) | p. 2, p. 4 | r = 0 at both poles; z = 0 at the south pole (fixes the axial translation); smoothness at the poles from the mirror image of the first and last segments (Section 2) |
| units | R0 for length, E H0 for tension | after Eq. 25, p. 5 | the same; energies in E H0 R0^2, pressures in E H0/R0 |
| parameters | nu = 0.5; E_B~ = E_B/(E H0 R0^2) = 0.01 and 0.001, "relative shell thicknesses of H0/R0 = 0.3 and 0.095" | Eq. 29, p. 6 | the same |
| spherical branch | R^2 - [2 E H0/(p (1 - nu))] (R - R0) = 0, + root for p < 0 | Eqs. 31, 32, p. 6 | closed form for the checks (`axisym_shell.sphere_branch`); the discrete branch is solved |
| classical buckling | p_cb = -4 sqrt(E H0 E_B)/R0^2; V_cb = (4 pi/3) R1(p_cb)^3 | Eqs. 35, 36, p. 7 | evaluated in code: p_cb = -0.12649 and -0.4; V_cb = 0.91333 and 0.76878 V0 |
| method | shooting and multiple shooting on the shape equations, "with parameter tracing" | Sec. IV, p. 5 | energy discretised on the meridian, Newton's method, arc-length continuation (a different method for the same continuum problem) |
| stability | least F at fixed V, least G at fixed p, sign of dp/dV, Maddocks' theorem (Ref. 26) | Sec. V B, pp. 6-7 | index of the Hessian of F - pV, on the volume constraint (volume control) and without it (pressure control) |

## 2. The discretisation (`reconfig.models.axisym_shell`)

- Unknowns: nodal (r_i, z_i) at s0_i = i pi R0/N, i = 0..N, with r_0 = r_N = 0 and z_0 = 0: 2N - 1 unknowns (399 at
  N = 200). Holding z_0 removes the rigid translation along the axis; energy and volume do not depend on it, so the
  Hessian on the remaining unknowns has the same negative eigenvalues as the full one and no zero eigenvalue from
  the translation.
- Rest quantities are those of the inscribed polygon (rest segment length 2 R0 sin(h/2), mean nodal radii), so the
  rest state is strain-free exactly (energy 8e-30 at N = 40).
- Stretching on segments: e_s from the segment length, e_phi from the mean of the two nodal radii, both at the
  segment midpoint, weighted by the frustum's rest area. Bending at nodes: K_s from the turning angle between the
  two segments (rest value h), K_phi from the mean of the two segment angles (rest value s0_i/R0 exactly), both at
  the node, weighted by the node's half-segment rest areas. The two coupling terms 2 nu e_s e_phi and
  2 nu K_s K_phi multiply quantities taken at the same place. An alternative with everything on segments needs
  K_s averaged from nodes, which leaves a zig-zag of the segment angles unpenalised; it was not used.
- Poles: the meridian continues as its mirror image, so the turning angle at a pole is twice the first (last)
  segment angle, and K_phi = K_s there (equal principal curvatures on the axis, the limit of Eq. 6).
- Volume: exact volume of the stack of frustums, sum (pi/3) dz (r_a^2 + r_a r_b + r_b^2). The reduced volume is
  v = V / V0,h with V0,h the volume of the rest polygon (it differs from 4 pi R0^3/3 by -0.15 % at N = 40 and by
  O(N^-2)).
- Order: second order in N^-1 for the sphere branch, a dimpled state and the loss of stability of the sphere
  (verification/axisym_shell/README.md).
- Known property: the discrete sphere is not uniform at O(N^-2) (a polygon of revolution is not exactly area-critical
  at fixed volume). This top-down symmetric imperfection turns the bifurcations of even (symmetric) modes of the
  sphere into folds of the discrete branch 1; odd modes, including the one from which branch 2 leaves the sphere
  for E_B~ = 0.001, are not affected. Its effect is measured by refinement (README, Part 1).

## 3. Controls, searches, branch following

- Fixed volume: stationary points of E on V(q) = V; minimisation by a dense saddle-free Newton method in the
  tangent space of the constraint (each eigen-direction scaled by 1/|eigenvalue|), the volume restored after each
  step; saddle search by eigenvector following (uphill along the softest direction).
- Random starts: the sphere at the chosen volume plus (a) independent normal nodal displacements of RMS 1e-4 and
  1e-3 R0 (at N = 200; scaled with the segment length on other meridians) or (b) a smooth normal displacement
  sum c_l P_l(cos theta), l = 2..20, c_l independent normal, largest displacement 0.01, 0.05, 0.15 R0; six seeds
  each. Two-dimple states are searched in the same way among top-down symmetric shapes (a subspace invariant under
  the mirror symmetry of the energy, so its stationary points are stationary points of the full model).
- Branches: pseudo-arc-length continuation in (q, p) (`reconfig.arclength`), residual grad E - p grad V; arc length
  counts the RMS nodal displacement and p / |p_cb|.
- Stability: `reconfig.volume_control.stability_indices` (Sylvester inertia of the sparse Hessian and the Haynsworth
  count), dense eigenvalues where the sparse factorisation pivots off the diagonal.

## 4. Quantities compared, and choices the paper leaves open

| Quantity | Paper | Here |
|---|---|---|
| V_c | where F of branches 1 and 2 cross (p. 7) | bisection on F(lower branch 2) - F(sphere) at fixed volume |
| self-intersection | "these configurations start to intersect themselves" (p. 7); criterion not stated | first volume at which the closed curve made of the meridian and its mirror image crosses itself (bisection) |
| minimal radius of curvature | 1/kappa_edge = min_s (1/kappa_s), kappa_s along the contour (p. 10); Fig. 11 axis "(1/kappa_s max)/R0" | 1/max kappa_s, kappa_s = turning angle at a node over the mean of its two deformed segment lengths, the maximum at the vertex of the parabola through the largest nodal value and its neighbours |
| fit range of Eq. 37 | "for E_B~ <= 0.004" (p. 11, Fig. 11 caption); lower end not stated (Fig. 11 dots start at 1.50e-5, read; the lowest 15 touch the axes) | 1.5e-5 to 0.004, and four other ranges to show how the fit moves |
| fit range of Table II | not stated | as for Eq. 37 |
| pressure axes of Figs. 5, 6, 8, 9 | labelled p/p_cb, with negative values for p < 0 | read as p/|p_cb| (branch 1 then lies on the closed form within 0.3 pt) |

## 5. Numbers of the task message, checked in the PDF

| Item | Value in the task message | PDF | Confirmed |
|---|---|---|---|
| rest shape, s0 in [0, pi R0] | Eqs. 3, 4 | p. 2: r0 = R0 sin(s0/R0), z0 = R0 [1 - cos(s0/R0)], L0 = pi R0, psi0 = s0/R0 | yes |
| deformation | axisymmetric, no torsion | p. 2, Sec. II A | yes |
| stretches | Eq. 5 | p. 2 | yes |
| bending strains | Eqs. 2, 6 | p. 2 | yes |
| energy density | Eq. 7 | p. 2 | yes |
| F, V | Eqs. 14, 33 | pp. 3, 6 | yes |
| G = F - pV, p < 0 deflates | Eqs. 14, 34 | pp. 3, 6 ("negative pressure", p. 1) | yes |
| units | after Eq. 25 | p. 5 | yes |
| nu = 0.5; E_B~ = 0.001, 0.01 (H0/R0 = 0.095, 0.3) | Sec. V, Eq. 29 | p. 6 | yes |
| spherical branch | Eqs. 31, 32 | p. 6 | yes |
| classical buckling | Eqs. 35, 36 | p. 7 | yes |
| 0.001: p_cb ~ -0.126, V_cb ~ 0.914, V_c ~ 0.944, branch 2 self-intersects for V < 0.14 V0, branch 3 for V < 0.51 V0, p_c ~ -0.23 abs(p_cb) | Sec. V C | p_cb p. 8; V_cb, V_c, 0.14, 0.51 p. 7; p_c p. 8 | yes |
| 0.01: p_cb ~ -0.4, V_cb ~ 0.77, V_c ~ 0.79, p_c ~ -0.46 abs(p_cb) | Sec. V C | p. 8 | yes |
| edge curvature, c and b of Table II, exponent 0.2356 at v = 0.8 | Eq. 37, Fig. 11, Table II | p. 11 | yes; "fitted for values up to 0.004" is stated for Fig. 11 (v = 0.8) only; for Table II the range is not stated |
| method | shooting, parameter tracing | p. 5 | yes |
| branches | Table I | p. 7 | yes |

Not in the task message, found while checking: Eq. 36 with the exact p_cb gives V_cb = 0.91333 (code), with the
printed, rounded p_cb = -0.126 it gives 0.91364 (code); the text prints 0.914; the authors' lines labelled V_cb in
the insets of Figs. 4 and 5 lie at 0.91316 and 0.91339 (read). The inset of Fig. 4 marks V_c at 0.94322 (read; the
text prints 0.944); the upper inset of Fig. 7 marks V_c at 0.79020 (text 0.79).
