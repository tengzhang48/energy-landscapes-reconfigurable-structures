# Checks of the axisymmetric solid (`reconfig.models.axisym_solid`)

The model: 4-node quadrilaterals in the meridian plane, 2 x 2 Gauss points; the Gent (or neo-Hookean) energy of
the isochoric invariant at each Gauss point; a volumetric energy (kappa/2)(ln J_bar)^2 on the volume ratio J_bar
of each element (mean dilatation, the Q1/P0 element). Pressure on a surface with the potential -p V, V the volume
under the surface profile. Every number below comes from `check_model.py`
(`PYTHONPATH=src python verification/axisym_solid/check_model.py`), saved in `results/checks.json`.

## A. Thick sphere under internal pressure against the closed form

Incompressible sphere, inner radius A = 1, outer radius B = 1.2, quarter meridian. Closed form (derived in the
docstring of `check_model.py` from radial equilibrium and incompressibility):
p = int from l_b to l_a of w'(l) / (l^3 - 1) dl. The finite element path is followed by arc length through the
pressure maximum (l_a = 1.470 for neo-Hookean, 1.579 for Gent J_m = 24) to l_a of about 1.9; the table gives the
largest difference over all path points, divided by the closed-form maximum pressure.

| material | elements through the thickness x along the arc | kappa / mu | max abs(p - p_closed) / p_max |
|---|---|---|---|
| neo-Hookean | 2 x 8 | 1e4 | 6.0e-3 |
| neo-Hookean | 4 x 16 | 1e4 | 1.5e-3 |
| neo-Hookean | 8 x 32 | 1e4 | 3.2e-4 |
| neo-Hookean | 8 x 32 | 1e3 | 1.3e-3 |
| neo-Hookean | 8 x 32 | 1e5 | 3.7e-4 |
| Gent, J_m = 24 | 2 x 8 | 1e4 | 5.8e-3 |
| Gent, J_m = 24 | 4 x 16 | 1e4 | 1.4e-3 |
| Gent, J_m = 24 | 8 x 32 | 1e4 | 3.1e-4 |
| Gent, J_m = 24 | 8 x 32 | 1e3 | 2.2e-3 |
| Gent, J_m = 24 | 8 x 32 | 1e5 | 3.6e-4 |

The error falls by about four when the element size halves (second order). At kappa/mu = 1e4 the effect of the
remaining compressibility is below the discretisation error of the finest mesh.

## B. Volumetric locking

The same element with the volume change taken at each Gauss point, (kappa/2)(ln J)^2 at every point instead of one
J_bar per element, is a locking element. Sphere of section A (neo-Hookean, 4 x 16, path to l_a = 1.3):

| kappa / mu | mean dilatation (used) | volume change at each Gauss point |
|---|---|---|
| 1e2 | 7.7e-3 | 2.1e-2 |
| 1e3 | 1.0e-3 | 2.6e-1 |
| 1e4 | 1.5e-3 | 2.6 |
| 1e5 | 1.6e-3 | 26 |

Initial stiffness dp/dV (in mu / R^3) of the clamped cap eta = 30, theta = 60 deg, 4 elements through the
thickness, without ring:

| kappa / mu | mean dilatation (used) | volume change at each Gauss point |
|---|---|---|
| 1e2 | 0.13765 | 0.14719 |
| 1e3 | 0.13943 | 0.18207 |
| 1e4 | 0.13961 | 0.35891 |
| 1e5 | 0.13963 | 1.59885 |

With one volume ratio per element the stiffness converges as kappa grows; with the pointwise volume change it grows
in proportion to kappa, the signature of volumetric locking. The caps of the example use kappa/mu = 1e4; their
Delta E changes by less than 2 % between kappa/mu = 1e3 and 1e5 (example README).

## C. Derivatives

| case | gradient against central differences (relative) | volume gradient (relative) | assembled sparse Hessian against the dense JAX Hessian (largest difference / largest entry) |
|---|---|---|---|
| cap eta = 8.5, roller, ring | 2.9e-8 | 5.8e-11 | 2.9e-11 / 1.0e5 |
| cap eta = 8.5, clamped, no ring | 6.5e-7 | 2.3e-10 | 2.2e-11 / 9.6e4 |

The central differences use a step of 1e-6 on an energy with stiffness up to 1e5; their own error is of the size
of the gradient differences listed.

## Not checked here

Bending of thin caps has no closed form in this setting; it is checked by mesh refinement in the example
(4, 6 and 8 elements through the thickness, and the element aspect ratio along the arc).
