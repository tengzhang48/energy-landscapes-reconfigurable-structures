# Checks of the discretised capsule shell (`reconfig.models.axisym_shell`)

The model: the energy of Knoche and Kierfeld (Phys. Rev. E 84, 046608, 2011; Eq. 7) on the meridian of a shell
with a spherical rest shape, nodal (r, z) on a uniform grid in the rest arc length s0, stretching strains on the
segments, bending strains at the nodes (`examples/spherical_capsule/SETUP.md`, Section 2). Every number below comes
from `check_model.py` (`PYTHONPATH=src python verification/axisym_shell/check_model.py`, about 2 minutes on one
core), saved in `results/checks.json`; the mode-by-mode reference is `modal.py`. Units: R0 = 1, E H0 = 1.

## A. Derivatives and invariance (N = 60, a random smooth state at p = -0.1)

| check | result |
|---|---|
| gradient against central differences (step 1e-6), relative | 1.2e-8 |
| volume gradient against central differences, relative | 1.2e-9 |
| coloured sparse Hessian (10 Hessian-vector products) against the dense JAX Hessian | 1.7e-13 (largest entry 319) |
| energy after an axial shift of all nodes by 0.4321, relative change | 6.7e-16 |
| energy of the rest polygon | 7.9e-29 |

## B. Spherical branch against the closed form

On a sphere of radius lam R0 both strains equal lam - 1 and both bending strains vanish, so Eq. 7 gives
F = 4 pi R0^2 E H0 (lam - 1)^2/(1 - nu), V = 4 pi lam^3 R0^3/3 and p = dF/dV = 2 E H0 (lam - 1)/((1 - nu) R0 lam^2),
which is Eq. 31. The discrete equilibrium at pressure p is solved by Newton's method. Relative error of F
(E_B~ = 0.001):

| N | p = -0.04 | p = -0.08 | p = -0.12 |
|---|---|---|---|
| 50 | -1.46e-3 | -1.43e-3 | -1.30e-3 |
| 100 | -3.65e-4 | -3.60e-4 | -3.51e-4 |
| 200 | -9.13e-5 | -9.02e-5 | -8.88e-5 |
| 400 | -2.28e-5 | -2.25e-5 | -2.23e-5 |
| 800 | -5.71e-6 | -5.64e-6 | -5.57e-6 |

The error falls by four when N doubles (second order). The relative error of v is 30 to 100 times smaller.

## C. Convergence of one dimpled state (branch 2, E_B~ = 0.001, V = 0.8 V0)

| N | F | p | kappa_edge | observed order (F, p, kappa_edge) |
|---|---|---|---|---|
| 50 | 0.02841026 | -0.02837464 | 5.37830 | |
| 100 | 0.02861601 | -0.02855007 | 5.38411 | |
| 200 | 0.02866757 | -0.02859402 | 5.38561 | 2.00, 2.00, 1.95 |
| 400 | 0.02868047 | -0.02860502 | 5.38599 | 2.00, 2.00, 1.99 |
| 800 | 0.02868370 | -0.02860777 | 5.38608 | 2.00, 2.00, 2.03 |

Richardson extrapolation: F = 0.02868477, p = -0.02860868, kappa_edge = 5.38612. N = 200 is within 0.06 % of the
extrapolated F and N = 400 within 0.015 %; 0.1 % needs N of about 150.

## D. Loss of stability of the sphere

The continuum reference (`modal.py`): the second variation of G = F - pV of the paper's theory at the sphere of
stretch lam does not couple different spherical-harmonic degrees l; for axisymmetric deformations of degree l it is a
2 x 2 matrix in the amplitudes of a normal displacement a P_l(cos theta) and a tangential displacement
b dP_l/d theta, computed with exact derivatives in theta and Gauss quadrature (200 and 400 points agree to 3e-11),
without a grid in s0. The sphere becomes unstable to mode l (pressure control) where its determinant vanishes on the
spherical branch. The shallow-shell estimate with k^2 = l(l + 1)/R^2 is |p_l| = (2/R)(E_B k^2 + E H0/(R^2 k^2)),
whose minimum over a continuous k is Eq. 35.

| E_B~ | l | p_l / p_cb (continuum) | v = lam^3 | shallow-shell p_l / p_cb |
|---|---|---|---|---|
| 0.001 | 5 | 1.007324 | 0.912748 | 1.0014 |
| 0.001 | 6 | 1.068786 | 0.907911 | 1.0405 |
| 0.001 | 4 | 1.097336 | 0.905682 | 1.1068 |
| 0.01 | 3 | 1.030021 | 0.763452 | 1.0167 |
| 0.01 | 2 | 1.030628 | 0.763345 | 1.1333 |

So the sphere first loses stability to an odd mode in both cases (l = 5 and l = 3, top-down asymmetric), 0.7 % and
3.0 % beyond Eq. 35, and for E_B~ = 0.01 the even mode l = 2 follows only 0.06 % later.

The discrete branch 1 is followed by arc length from the rest state and the first eigenvalue crossing located on it:

| N | E_B~ = 0.001: first crossing p/p_cb (mode) | second event | E_B~ = 0.01: first event p/p_cb (mode) |
|---|---|---|---|
| 100 | 0.999899 (l = 5) | fold at 1.04003 (l = 6) | fold at 1.01164 (l = 2) |
| 200 | 1.005480 (l = 5) | fold at 1.05738 (l = 6) | fold at 1.02116 (l = 2) |
| 400 | 1.006864 (l = 5) | fold at 1.06404 (l = 6) | fold at 1.02590 (l = 2) |
| 800 | 1.007209 (l = 5) | fold at 1.06667 (l = 6) | fold at 1.02827 (l = 2) |

The odd mode converges at second order to the continuum value (difference 1.2e-4 at N = 800). Even modes appear as
folds of the discrete branch, converging at first order: the discrete sphere is not uniform at O(N^-2) (a polygon
of revolution is not exactly area-critical at fixed volume), and this top-down symmetric imperfection splits the
transcritical bifurcations of even modes. For E_B~ = 0.01 the fold of l = 2 therefore comes before the l = 3
bifurcation at every N used (the continuum has them 0.06 % apart); the l = 3 crossing is found just after the fold.

## E. Bending and stretching together at a pole: two opposite point forces

For a shallow spherical shell under a point force the deflection under the force is w = F R/(8 sqrt(D Y)), with
D the bending modulus and Y the surface Young modulus. The shallow-shell equations are Reissner's (E. Reissner,
Stresses and small displacements of shallow spherical shells. I and II, J. Math. Phys. 25, 80 and 279, 1946,
doi:10.1002/sapm194625180 and doi:10.1002/sapm1946251279); the formula is derived here from them rather than copied:
for a point force they reduce to (D k^4 + Y/R^2) w_k = F in Fourier space, and
w(0) = (F/2 pi) int_0^inf k dk/(D k^4 + Y/R^2) = F R/(8 sqrt(D Y)). For two opposite forces at the
poles the poles approach by 2 w, so F/delta = 4 sqrt(D Y)/R, here 4 sqrt(E_B~) E H0 (D = E_B, Y = E H0, R0 = 1). The
condition of validity is a thin shell (bending length l_B = R0 E_B~^(1/4) small against R0), small deflection, and
poles far apart against l_B. The model is loaded at the north pole node with z_0 held, at p = 0, and solved once
with the Hessian at rest.

| E_B~ | N | l_B / R0 | segments per l_B | F/delta (model) | 4 sqrt(E_B~) | ratio |
|---|---|---|---|---|---|---|
| 1e-3 | 800 | 0.178 | 45 | 0.114428 | 0.126491 | 0.9046 |
| 1e-4 | 400 | 0.100 | 13 | 0.038143 | 0.040000 | 0.9536 |
| 1e-4 | 800 | 0.100 | 25 | 0.038256 | 0.040000 | 0.9564 |
| 1e-4 | 1600 | 0.100 | 51 | 0.038289 | 0.040000 | 0.9572 |
| 1e-5 | 1600 | 0.056 | 29 | 0.012419 | 0.012649 | 0.9818 |
| 1e-6 | 1600 | 0.032 | 16 | 0.003962 | 0.004000 | 0.9906 |

The ratio approaches 1 as the shell gets thinner (the difference falls from 9.5 % to 0.9 % over three decades of
E_B~, roughly in proportion to l_B/R0, the size of the curvature terms the shallow-shell result leaves out); at
fixed E_B~ = 1e-4 it is converged in N to 0.1 %.

## Not checked here

Large deformations against an independent solution: the paper's own curves are the reference for those (example
README, Part 1, curves read from the vector graphics of its Figs. 4 to 9 and 11).
