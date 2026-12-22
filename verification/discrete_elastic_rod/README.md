# Discrete elastic rod: verification

The model: `src/reconfig/models/discrete_elastic_rod.py`, the discrete elastic rod of Bergou et al. (2008,
2010) as written in Huang, Yu, Vella, Hsia and Liu, *J. Mech. Phys. Solids* 190, 105721 (2024), Section 3.2: a
centreline of nodes, a material frame on each edge, stretching, two bending stiffnesses (in the plane of the
ribbon, EI1, and out of it, EI2) and twist (GJ). The authors' code is not public ("Data will be made available
on request"), so the checks are against closed-form solutions and invariances.

| Script | What it checks |
|---|---|
| `check_A_closed_form.py` | which stiffness resists which bending (circular arcs in and out of the plane of the ribbon); uniform twist beyond a full turn; helices with the material frame along the Frenet frame (bending and twist together, with a non-zero reference twist); the clamped-clamped elastica under end-shortening against the elliptic-integral solution, N = 50 to 800; the Euler load of the clamped strip |
| `check_B_invariance.py` | energy unchanged by rigid motions and by a change of the reference field; gradient and Hessian against finite differences |
| `check_C_beam_fold.py` | the fold of the planar clamped beam with one end rotated against the small-slope theory of the paper (its Eq. 37), extrapolated in N and in the end-shortening; found by arc-length continuation |

```bash
PYTHONPATH=src python verification/discrete_elastic_rod/check_A_closed_form.py
```

The scripts write to `results/`. The fast checks are in `tests/test_discrete_elastic_rod.py`. Every number
below comes from these scripts (CPU, 64-bit JAX). Stiffnesses are those of the ribbon of the paper:
E = 100 MPa, W = 0.2 m, h = 0.01 m, so EA = 2.0e5 N, EI2 = E W h^3/12 = 1.6667 N m^2, EI1 = 400 EI2,
GJ = 1.4562 EI2; L = 1 m.

## Kinematics, as implemented

Nodes x_0 .. x_{N-1}; edges e^i = x_{i+1} - x_i with unit tangents t^i. Each edge has a reference frame
d_1^i = P(tbar^i -> t^i) dbar_1^i, d_2^i = t^i x d_1^i, where P(a -> b) is the rotation about a x b taking a to
b and (tbar, dbar_1) a fixed field (default e_x, e_z). This makes the energy a single-valued function of the
unknowns (the paper's codes carry the reference frame along in time instead; the discrete twist is the same).
The material frame is m_1 = cos(theta) d_1 + sin(theta) d_2, m_2 = -sin(theta) d_1 + cos(theta) d_2, m_3 = t
(the paper's Eq. 9); m_1 is the surface normal and m_2 the width direction. The curvature binormal
kb_i = 2 t^{i-1} x t^i / (1 + t^{i-1} . t^i) gives the material curvatures as components of the Darboux vector:
kappa_1 = kb . (m_1^{i-1} + m_1^i) / (2 l), rotation about the normal (bending in the plane of the ribbon,
stiffness EI1), and kappa_2 = kb . (m_2^{i-1} + m_2^i) / (2 l), rotation about the width (bending out of the
plane, EI2). The reference twist is the signed angle about t^i from P(t^{i-1} -> t^i) d_1^{i-1} to d_1^i, and the
twist is tau_i = (theta^i - theta^{i-1} + reference twist) / l.

The paper uses two labellings of the frame. On p. 5 and in Eq. (12) (the convention of Bergou et al.) m_1 is the
width direction; in Eq. (7), Fig. 1A and the definition of S+/S- (p. 3) m_1 is the surface normal, and Eqs. (3)-(5)
are written for that choice. Read with m_1 the normal, Eq. (12) would give in-plane bending EI2. Here m_1 is the
normal (Eq. 7) and in-plane bending has EI1 = E W^3 h / 12; check A1 fixes which stiffness resists which bending.

## A. Closed-form solutions (`check_A_closed_form.py`, results/closed_form.json)

A1. Circular arcs of curvature 2 /m, N = 101 (nodes on the arc; the exact discrete curvature is
2 tan(phi/2)/l with phi = l/R):

| arc | bend1 (EI1) | bend2 (EI2) | twist | expected |
|---|---|---|---|---|
| out of the plane of the ribbon | 0 | 3.30022001 J | 0 | bend2 = 3.30022001 J |
| in the plane of the ribbon | 1320.088 J | 0 | 0 | bend1 = 1320.088 J |

A2. Uniform twist of the straight rod, 1.5 turns: E = 108.879681279 J, equal to the expected value.

A3. Helices of one turn (curvature 3.9478 /m, torsion 4.88804 /m, axis e_x), the material normal along the
principal normal or the binormal; energy per unit length carried by the interior nodes, continuum value in
brackets:

| m_1 | N | bend1 | bend2 | twist | mean tau (torsion 4.88804) |
|---|---|---|---|---|---|
| principal normal | 51 | 5.7e-24 (0) | 12.9496 (12.9879) | 29.0393 (28.9941) | 4.89185 |
| principal normal | 101 | 1.6e-22 | 12.9783 | 29.0054 | 4.88900 |
| principal normal | 201 | 1.7e-21 | 12.9855 | 28.9969 | 4.88828 |
| principal normal | 401 | 3.6e-20 | 12.9873 | 28.9948 | 4.88810 |
| binormal | 51 | 5179.85 (5195.15) | 1.4e-26 (0) | 29.0393 | 4.89185 |
| binormal | 401 | 5194.91 | 9.0e-23 | 28.9948 | 4.88810 |

The errors fall by four for each doubling of N (second order). The largest reference twist is 0.028 to 0.0035
rad per node, so this checks the reference-twist bookkeeping: the discrete twist of the Frenet frame equals the
torsion with its sign.

A4. Clamped-clamped elastica (dW = 0, alpha = 0) against the elliptic-integral solution:

| dL/L | N | z(1/2)/L | exact, length L | exact, length L - l, with axial strain | difference |
|---|---|---|---|---|---|
| 0.1 | 50 | 0.192175 | 0.194924 | 0.192472 | -3.0e-4 |
| 0.1 | 100 | 0.193484 | 0.194924 | 0.193554 | -7.0e-5 |
| 0.1 | 200 | 0.194068 | 0.194924 | 0.194084 | -1.6e-5 |
| 0.1 | 400 | 0.194344 | 0.194924 | 0.194347 | -3.3e-6 |

Against the exact solution for the nominal length the error is first order in 1/N: the discrete clamp (the
first and last edge held, as in the paper) acts like a continuum clamp at the middle of the end edge, so the
effective length is L - l with l = L/(N-1). With that length and the shortening of the centreline by the axial
strain P/EA (to first order) the error is second order. The axial force then keeps a relative offset of about
3e-4 (about P/EA): the rod measures curvature per undeformed length, which the inextensible solution does not
have. The results for dL/L = 0.4 and N = 800 are in results/closed_form.json. All shapes have index 0.

A5. Euler load of the clamped strip (the lowest Hessian eigenvalue of the straight compressed strip crosses
zero): P_c L^2/EI2 = 41.0959, 40.2879, 39.8881, 39.6894 for N = 50, 100, 200, 400 (4 pi^2 = 39.4784; with the
effective length L - l: 41.1405, 40.2882, 39.8782, 39.6771). The mode is purely out of plane (z fraction
1.000000) and its correlation with 1 - cos(2 pi s/L) is 0.99984 to 0.999998.

## B. Invariance and derivatives (`check_B_invariance.py`, results/invariance.json)

- Rigid motion (five random rotations and translations of strongly deformed rods, N = 60, the material frames
  rotated with the rod and theta recomputed in the fixed reference field): relative energy change 2.8e-15,
  3.0e-15, 7.2e-15, 1.4e-15, 2.7e-15.
- Change of the reference field to the current configuration: relative change 0, 0, 1.8e-16.
- Gradient against central differences (step 1e-6, 40 entries): largest relative difference 3.5e-8. Hessian
  (10 columns): 8.1e-9; asymmetry 2.5e-16.

## C. The beam fold against the paper's Eq. (37) (`check_C_beam_fold.py`, results/beam_fold.json)

The paper's small-slope theory puts the fold of the planar clamped beam with one end rotated at
mu = alpha (dL/L)^(-1/2) = 1.781776, Z(1/2) = z(1/2)/L (dL/L)^(-1/2) = 0.347601 (magnitude) and
sigma = (P L^2 / EI2)^(1/2) = 7.586378 (recomputed from its Eqs. 35-36). The fold of the discrete rod was found by
arc-length continuation in alpha for N = 200, 400, 800 and dL/L = 0.0025, 0.01, 0.04, with the two corrections of
A4 (effective length L - l, effective end-shortening dL - P (L - l - dL)/EA), extrapolated first in N
(2 f(800) - f(400)) and then linearly in dL/L to zero:

| EA | mu | Z(1/2) | sigma |
|---|---|---|---|
| 100 x the paper's | 1.78178 (+0.00 %) | 0.34768 (+0.02 %) | 7.58620 (-0.00 %) |
| the paper's | 1.78126 (-0.03 %) | 0.35669 (+2.6 %) | 7.55997 (-0.35 %) |

With the paper's EA the first-order axial-strain correction is 13 % of dL at dL/L = 0.0025 and is not accurate
enough for Z; with a stiffer EA the limit agrees with Eq. (37) to 0.02 %. On the stable side of every fold the
index is 0.

## Not done

- No comparison with the authors' code, which is not public.
- The angular mass of an edge in the dynamics (not given in the paper) is part of the example
  (`examples/ribbon_end_rotation/SETUP.md`), not of this verification.
