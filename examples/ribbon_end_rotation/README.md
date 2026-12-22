# Ribbon with a rotated end

A narrow ribbon clamped at both ends, compressed and then sheared at one end, has four stable shapes. Rotating
one clamp makes it snap from one shape to another, along one of two paths; rotated quickly, it snaps late and
can skip a shape. This example reproduces the paper's static results with the paper's own discrete rod model:
26 of the 28 fold angles of its Figs. 5 and 10 are within their tolerance of 2 % (largest difference 1.7 %, and
4.1 % at one point where a floor of 1e-3 rad applies), and two first-fold angles differ by 5.5 % and 2.1 %
(`--study folds`, `results/folds.json`; section 1). It then maps the energy landscape behind them: the transition
states between the shapes, the paths through them, and how each barrier falls to zero where a shape disappears. The landscape explains which snap goes where, why an energy release does
not by itself decide whether a shape is skipped, and what a fast rotation has to supply to select a shape.

Source: W. Huang, T. Yu, D. Vella, K. J. Hsia, M. Liu, "Exploiting dynamic bifurcation in elastic ribbons for
mode skipping and selection", *J. Mech. Phys. Solids* 190, 105721 (2024), doi:10.1016/j.jmps.2024.105721. The
paper follows the equilibrium branches by continuation (AUTO-07P on the Kirchhoff rod) and with discrete elastic
rods, simulates the dynamics with discrete elastic rods, and derives scaling laws for the delayed snap. It
computes no transition state, path or barrier.

```bash
python -m pip install -e ".[jax,plot]"
python examples/ribbon_end_rotation/run.py                 # the paper's Fig. 4 case, with checks (CPU, minutes)
python examples/ribbon_end_rotation/run.py --study folds   # also: convergence, skip, fast, delay,
                                                           #   delay_sensitivity, energy, methods, methods2,
                                                           #   ts_from_minimum
python examples/ribbon_end_rotation/figures.py             # figures of the studies
```

## The structure, the model and the setup

The ribbon of the paper (Section 5): L = 1 m, W = 0.2 m, h = 0.01 m, E = 100 MPa, rho = 1000 kg/m^3,
EI1/EI2 = 400, GJ/EI2 = 1.4562. It is the paper's **discrete elastic rod** with N = 200 nodes
(`reconfig.models.discrete_elastic_rod`): a centreline of nodes, a material frame on each edge, stretching,
bending in the plane of the ribbon (EI1) and out of it (EI2), and twist (GJ); 785 unknowns. Its checks against
closed-form solutions, invariances and the paper's small-slope theory are in
[verification/discrete_elastic_rod](../../verification/discrete_elastic_rod/). The repository's bonded-particle
rod (`bpm_rod`) has a single bending stiffness and cannot represent a ribbon.

Both end edges are clamped (paper's Eq. 7). The right end is moved to (L - dL, -dW, 0) with its frame fixed; the
left end stays at the origin and its frame turns by alpha about +e_y, so that its tangent tilts toward -z. Shapes
are named by the signs of the midpoint height z(1/2) (U+/U-) and of m1(1/2) . e_y, the y-component of the
midpoint surface normal (S+/S-), as defined on p. 3 of the paper, at alpha = 0. Every value of the setup, its
source in the paper, and the open choices are in [SETUP.md](SETUP.md).

Solvers: trust-region Newton steps with the exact sparse Hessian (`reconfig.jax.newton_minimize`), because the
rod's stiffest modes are about 1e11 times stiffer than its softest and L-BFGS did not converge in 20,000 steps;
pseudo-arclength continuation in alpha through the folds (`reconfig.jax.continuation`), with the number of
negative Hessian eigenvalues (the index) from the inertia of the factorised Hessian at every point.

## 1. The published result, like for like

![Branches of the four shapes and their energies against the end rotation](bifurcation.png)

Default case dL/L = 0.40, dW/L = 0.37 (`run.py`; checks against [expected.toml](expected.toml), which gives each
tolerance its reason, `basis`). Paper values are read from the vector paths of the published figures (exact to
about 1e-4). Their tolerances, 2 % for angles and heights, 3 % for heights at a fold and 5 % for curvatures, were
set before the runs; no reason for their size is recorded.

| Fact | Paper (where) | Here | Same |
|---|---|---|---|
| stable shapes at alpha = 0 | four (Fig. 1D) | four, U+S+, U+S-, U-S+, U-S-, each 36.66359 J (from random starts) | yes |

Fold angles, read from figures:

| Quantity | Paper (where) | Here (N = 200) | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|
| alpha_c1, where U+S+ disappears (path 2, first snap) | 0.0684 rad (discrete, Fig. 5B; AUTO 0.0660) | 0.06865 rad | +0.00025 rad (+0.37 %) | 0.0014 rad (2 %): set before the runs, no reason recorded | yes |
| alpha_c2, where U+S- disappears (path 1) | 0.5648 rad (discrete, Fig. 5B; AUTO 0.5691) | 0.56237 rad | −0.0024 rad (−0.43 %) | 0.011 rad (2 %): set before the runs, no reason recorded | yes |

Midpoint heights z(1/2)/L, read from figures:

| Quantity | Paper (where) | Here | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|
| at alpha = 0 | 0.2545 (discrete, Fig. 4B; AUTO 0.2543) | 0.2518 | −0.0028 (−1.1 %) | 0.0051 (2 %): set before the runs, no reason recorded | yes |
| at the first fold | 0.2771 (Fig. 4B, fold dot) | 0.2740 | −0.0031 (−1.1 %) | 0.0083 (3 %): set before the runs, no reason recorded | yes |
| at the second fold | 0.1091 (Fig. 4A, 4B, fold dot) | 0.1064 | −0.0027 (−2.5 %) | 0.0033 (3 %): set before the runs, no reason recorded | yes |

Curvatures of U+S+ at alpha = 0, as turning angles per node (kappa times L/(N-1)), read from Fig. A.15A:

| Quantity | Paper (where) | Here | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|
| largest kappa2 L/(N-1) | 0.0416 (blue curve) | 0.04185 | +0.00025 (+0.61 %) | 0.0021 (5 %): set before the runs, no reason recorded | yes |
| smallest kappa2 L/(N-1) | −0.0341 (blue curve) | −0.03432 | −0.00022 (−0.63 %) | 0.0017 (5 %): set before the runs, no reason recorded | yes |
| largest abs tau L/(N-1) | 0.0382 (red curve; the paper's twist has the opposite sign) | 0.03835 | +0.00014 (+0.38 %) | 0.0019 (5 %): set before the runs, no reason recorded | yes |

The fold of the planar beam (dW = 0) against the number printed in Eq. (37), the small-slope limit dL/L -> 0:

| Quantity | Paper (where) | Here | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|
| fold in mu = alpha (dL/L)^(-1/2) at dL/L = 0.20 | 1.7818 (Eq. 37) | 1.7822 | +0.0004 (+0.02 %) | 0.018 (1 %): chosen here, no reason recorded | yes |
| fold angle at dL/L = 0.40 (a guard on the code: the error of the small-slope theory grows with dL/L) | 1.1269 rad (Eq. 37 times 0.40^(1/2)) | 1.1197 rad | −0.0072 rad (−0.64 %) | 0.023 rad (2 %): chosen here, no reason recorded | yes |

Of the 24 fold angles of the paper's Fig. 5 (dL/L = 0.35-0.40 at dW/L = 0.37, and dW/L = 0.35-0.40 at
dL/L = 0.40), 22 are within their tolerance of its discrete-model symbols (2 %, set before the runs; plus 1e-4 rad
for alpha_c1 along dW/L = 0.37, and at least 1e-3 rad for alpha_c1 along dL/L = 0.40): 21 differ by at most 1.7 %,
and alpha_c1 at dW/L = 0.35 by 4.1 % (0.0009 rad, against the floor of 1e-3 rad). The folds of the mode-skipping
cases differ from the fold dots of its Fig. 10 by −0.19 % and −0.10 % at (0.40, 0.40) (0.1649 and 0.4381 against
0.1652 and 0.4385) and by +0.06 % and −0.01 % at (0.35, 0.40) (0.2434 and 0.3177 against 0.2432 and 0.3177),
against a tolerance of 2 % (`--study folds`). Refining the rod (N = 100, 200, 400) converges at first order (ratios
of successive differences 0.455, 0.489 and 0.468, against 1/2), and the extrapolation N -> infinity differs from
the paper's AUTO values by −0.06 %, −0.12 % and −0.02 %: alpha_c1 0.06596 (AUTO 0.0660), alpha_c2 0.56843
(0.5691), z(1/2) 0.25426 (0.2543), against a tolerance of 1 % (chosen here, no reason recorded; `--study
convergence`).

The two misses are alpha_c1 at dW/L = 0.36 and 0.38: 0.04356 and 0.09739 against the paper's symbols 0.0413 and
0.0954 (5.5 % and 2.1 %, against tolerances of 2.4 %, the floor of 1e-3 rad, and 2 %). Their cause is not
established. What is known (`--study convergence`): our N = 200
values lie 0.00225 (dW/L 0.36), 0.00269 (0.37) and 0.00313 (0.38) above our N -> infinity values 0.04131,
0.06596 and 0.09426, which equal the paper's AUTO line (0.0413, 0.0658-0.0660, 0.0945) to within 0.0003 (at most
0.25 %, against the 1 % tolerance of the convergence checks). The paper's
own N = 200 symbols lie above its AUTO line by 0.0000, 0.0026 and 0.0009 at the same three points (by 0.0007,
0.0000, 0.0026, 0.0009, 0.0015 and 0.0037 over dW/L = 0.35-0.40). At dW/L = 0.37 its symbol has the
same offset as ours; at the two missed points its symbols lie on or near its continuum line.

## 2. The landscape

![Barriers near the folds and paths at alpha = 0](landscape.png)

At alpha = 0 the four stable shapes have equal energy (36.66359 J) and sit on a cycle of four transition states.
Three are computed here, each found by continuing a shape through its fold and refined by Newton steps, each with
exactly one negative Hessian eigenvalue; descending from each saddle along its negative mode, in the metric of the
mass matrix, gives the two shapes it joins:

| transition state at alpha = 0 | energy | joins | barrier |
|---|---|---|---|
| symmetric U+ shape (z(1/2) = 0.288, m1(1/2) . e_y = 0) | 37.0586 J | U+S+ and U+S- | 0.3950 J |
| its mirror image (z(1/2) = -0.288, m1(1/2) . e_y = 0) | 37.0586 J | U-S+ and U-S- | 0.3950 J |
| flat-midpoint shape (z(1/2) = 0, m1(1/2) . e_y = +0.324) | 42.0449 J | U+S- and U-S- | 5.3813 J |
| its mirror image (by symmetry, not computed here) | | U+S+ and U-S+ | |

Changing the sign of S costs 0.395 J, changing the sign of U 5.381 J. Rotating the left end tilts the cycle:

- The barrier from U+S+ to U+S- falls to zero at alpha_c1 = 0.06865, and the barrier from U+S- to the lower
  shape falls to zero at alpha_c2 = 0.56237 (from 5.38 J at alpha = 0 and 1.97 J at alpha = 0.3). Near each fold
  the barrier follows the normal form of a fold, (4 sqrt(2)/3) |A|^(3/2) |b|^(-1/2) (alpha_c - alpha)^(3/2), with
  A and b computed at the fold point (A = d(grad E)/d alpha along the null vector, b = third derivative of E along
  it): the computed barrier over the normal form is 1.0002 (c1) and 0.9996 (c2) at alpha_c - alpha = 1e-3; the
  log-log slope over 1e-4 to 1e-2 is 1.5005 and 1.4995.
- Where each snap goes, read from the paths: from the fold state just past alpha_c1 the steepest-descent path
  ends in U+S- (releasing 0.95 J), and from alpha_c2 it ends in the lower shape U-S- (releasing 7.29 J). These are
  the paper's path 2 (first snap) and path 1.
- The number of stable shapes for alpha >= 0, from the branches of all four shapes: **4** up to alpha_c1 =
  0.06865 (where U+S+ disappears), **3** (U+S-, U-S+, U-S-) up to 0.11267 (where U-S+ meets the mirror image of
  the S-flip transition state), **2** (U+S-, U-S-) up to alpha_c2 = 0.56237, and **1** (U-S-) beyond, at least to
  alpha = 1.
- Random starts (several seeds, both buckling directions) find only minima that lie on these branches, but they
  do not find all of them: at alpha = 0.1, 20 starts (19 converged) reach U+S- and U-S- and none reaches U-S+
  (36.84786 J, 0.013 rad from its fold); the check that every stable shape on the branches is reached by a random
  start fails there, and `run.py` reports it. At alpha = 0.3 and 0.5 six starts each reach both stable shapes.

**Names of the lower shapes.** The paper names the shapes by the signs of z(1/2) and of m1(1/2) . e_y (p. 3) and
calls U+S+ and U-S- "symmetric" (pp. 3, 19). With the clamp frames of its Eq. (7), the mirror z -> -z changes
the sign of m1(1/2) . e_y, so the definition and the text agree. The figures name the mirror image of U+S+ "U-S+":
in our reading of Fig. A.15, panel C (labelled U-S+) is panel A (U+S+) with kappa2 and tau reversed in sign (to
3e-5), and each of our four shapes is closest to one panel, with kappa2 within 0.0026 and tau within 0.0016 of it
with the opposite sign (largest differences over the nodes, printed by `run.py`, not a check; `results/default.json`,
"figA15"):

| this example (the definition, frame of Eq. 7) | the paper's figures | closest Fig. A.15 panel |
|---|---|---|
| U+S+ | U+S+ | A |
| U+S- | U+S- | B |
| U-S- (the lower shape of both paths) | U-S+ | C |
| U-S+ | U-S- | D |

Here the shapes are named by the definition with the frame of Eq. (7). The lower shape reached by both paths is
then U-S-, which is "U-S+" in the paper's figures. Which of the paper's names depart from its definition cannot be
decided from the paper: in the setup of Eq. (7) its U+ names agree with ours, and the U- names do not.

## 3. What the landscape explains about the paper's results

The dynamics use the paper's model: lumped masses (node mass rho W h times the node's length; the angular mass of
an edge, not given in the paper, rho W h (W^2 + h^2)/12 times its length), mass-proportional damping
F = -nu M qdot (nu in 1/s) and implicit Euler with dt = 0.1 ms, as in the paper. The implicit midpoint rule
keeps the energy balance T + E - W_in + D to 1.1e-3 J over a 1 s snap whose kinetic energy peaks at 6.94 J; the
paper's implicit Euler loses 7.2e-2 J of it to numerical damping at dt = 0.1 ms (`--study energy`).

**Skipping a shape by the energy of the first snap** (the paper's Type 1, dW/L = 0.40). At alpha_c1 the ribbon
snaps from U+S+ into U+S- and releases energy; the next barrier, from U+S- to the lower shape, is low there:

| dL/L | 0.40 | 0.39 | 0.38 | 0.37 | 0.36 | 0.35 |
|---|---|---|---|---|---|---|
| alpha_c1, alpha_c2 | 0.1649, 0.4381 | 0.1785, 0.4171 | 0.1930, 0.3948 | 0.2086, 0.3709 | 0.2254, 0.3452 | 0.2433, 0.3177 |
| energy released by the first snap (J) | 2.84 | 3.15 | 3.50 | 3.88 | 4.30 | 4.77 |
| barrier U+S- to U-S- at alpha_c1 (J) | 1.70 | 1.35 | 1.02 | 0.71 | 0.43 | 0.20 |
| barrier / energy released | 0.60 | 0.43 | 0.29 | 0.18 | 0.10 | 0.04 |
| paper, slowest rate of Fig. 11 (0.01 rad/s; symbol rows nu = 0.56 to 45) | no skip | no skip | skip for nu <= 2.1, none from 3.2 | skip for nu <= 3.2, none from 5 | skip for nu <= 5, none from 7.7 | skip for nu <= 7.7, none from 12 |

The released energy exceeds the barrier for every dL/L, yet at the slowest rate the paper's runs skip U+S- only
for dL/L <= 0.38, and there only at low damping: an energy budget is necessary, not sufficient. Releasing the fold
state at alpha just past alpha_c1 with the paper's damping (`--study skip`, the slow-rotation limit: at 0.01
rad/s alpha changes by 0.005 rad during a snap) gives, at the paper's time step of 0.1 ms, the paper's outcome in all
seven cases tried: (0.40, nu
0.1), (0.40, 10), (0.39, 0.5), (0.38, 5) and (0.35, 30) stay in U+S-; (0.38, 0.5) and (0.35, 0.3) skip to the
lower shape. What separates them is where the trajectory goes relative to the transition state. In the mass
metric, take the coordinate along the saddle's unstable mode, positive toward the lower shape: it never becomes
positive at (0.40, 0.1) and (0.39, 0.5) (largest -0.059 and -0.020), although the trajectory passes within 0.068
and 0.022 of the saddle (the minimum is 0.174 and 0.162 from it); it reaches +0.245 at (0.38, 0.5) and +0.247 at
(0.35, 0.3). At nu = 0.5 the two runs place the limit of skipping between a barrier of 0.43 and of 0.29 of the
released energy.

A later check ([damping_check/](damping_check/README.md)) split the energy along these releases. The motion sits in
essentially two soft modes, not in many. At strong damping (nu = 10) the energy has fallen below the barrier before
the ribbon comes nearest the transition state. At nu = 0.1 the first approach still has 1.1 J more than the barrier
but turns back, with 7 % of the kinetic energy on the unstable mode. **The result at (0.40, 0.1) holds only for the
step of 0.1 ms:** with smaller steps or the implicit midpoint rule the ribbon skips the shape after about 2 s, and it
stays when the estimated angular inertia is halved or doubled. This later outcome is not converged, so no conclusion
is drawn about the final shape at damping 0.1.

![Energy released against the next barrier, and the snap trajectories with the path through the transition state](skip.png)

**Selecting a shape with a fast rotation** (Figs. 12-14). Stopping the rotation between the folds selects
U+S- or the lower shape. The barrier the ribbon has to cross at the stop is 0.288 J (dL/L = 0.40,
alpha_stop = 0.36) and 0.107 J (dL/L = 0.35, alpha_stop = 0.27): the kinetic energy a fast rotation must leave in
the ribbon. The paper's runs at 1.00 rad/s from alpha = 0 at rest (`--study fast`) end where the paper's do in
all eight cases: rotated on, the ribbon skips U+S- (Fig. 10A-D, both damping values); stopped, it reaches the
lower shape at low damping (Figs. 12A, 13A) and stays in U+S- at high damping (Figs. 12B, 13B).

![The paper's fast runs](fast.png)

**Delayed snap** (Fig. 8; path 1, dL/L = 0.40, dW/L = 0.37; `--study delay`, `--study delay_sensitivity`). The
paper marks the snap with a circle: in its overdamped runs (Fig. 8A, also Figs. 6A and 9A) where the curve
z(1/2)(alpha) arrives on the static lower branch, in its underdamped runs (Fig. 8B) at the first minimum of z
after the jump; Fig. 8C plots the rotation from the fold to that point. It does not state when a curve counts as
arrived. Here the arrival is the first time z(1/2) comes within 1e-3 L of the static lower branch at the current
alpha (also 5e-4 and 2e-3 L), and the first minimum is the lowest z before z rises 0.01 L above it. Each run
stops on its event (2 s after the arrival within 5e-4 L); continuing twice as long after it changes no delay
(rate 0.025 rad/s, change 0). Every delay is an event inside its run, not its last sample.

The runs:

| nu (1/s) | start | rates (rad/s) | event | rotation past alpha_c2 (rad) | power of the rate |
|---|---|---|---|---|---|
| 1e3 | at rest at alpha = 0, as in the paper | 7.5e-4, 2.5e-3, 0.01, 0.025 (Fig. 8A legend) | z(1/2) = 0 | 0.0363, 0.0777, 0.1807, 0.3079 | 0.610 |
| 1e3 | same | same | arrival within 1e-3 L | 0.0451, 0.1065, 0.2893, 0.5563 | 0.717 (0.719 at 5e-4, 0.713 at 2e-3) |
| 1e-3 | on the static branch at alpha_c2 - 0.05 with the branch velocity | 0.01, 0.025, 0.05, 0.1, 0.25 | first minimum | 0.00785, 0.0162, 0.0278, 0.0477, 0.0980 | 0.783 |
| 1e-3 | at rest at alpha = 0 | 0.1, 0.25 | first minimum | 0.0479, 0.0961 (+0.4 % and −1.9 % against the start on the branch; limit of the check 5 %) | |

Against the paper (read from Figs. 8A and 8C; where the paper's rates differ from ours, our delays are
interpolated in log-log to its rates):

| Quantity | Paper (where) | Here | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|
| nu = 1e3: rotation past alpha_c2 to z(1/2) = 0 at 7.5e-4, 2.5e-3, 0.01, 0.025 rad/s | 0.0369, 0.0790, 0.1839, 0.3134 rad (curves of Fig. 8A) | 0.0363, 0.0777, 0.1807, 0.3079 rad | −1.6 %, −1.6 %, −1.8 %, −1.8 % | 20 % at every rate: chosen here, no reason recorded | yes |
| nu = 1e3: power of the rate, z(1/2) = 0 | 0.613 over its 7 rates (Fig. 8A) | 0.610 | −0.003 | not checked | |
| nu = 1e3: rotation past alpha_c2 to the arrival within 1e-3 L, at the paper's 7 rates | 0.0533 to 0.5905 rad (circles of Fig. 8C) | 0.0451 to 0.5563 rad at our 4 rates | −15.3 % to −5.8 % | 20 % at every rate: chosen here, no reason recorded | yes |
| nu = 1e3: power of the rate, arrival within 1e-3 L | 2/3 (Eq. 49); 0.690 from its 7 points of Fig. 8C | 0.717 | +0.0503 | 0.05 (7.5 %): chosen here, no reason recorded | no |
| nu = 1e-3: power of the rate, first minimum | 4/5 (Eq. 47); 0.775 from its points of Fig. 8C | 0.783 | −0.017 | 0.05 (6.2 %): chosen here, no reason recorded | yes |
| nu = 1e-3: rotation past alpha_c2 to the first minimum, at the paper's 6 rates within ours | circles of Fig. 8C | 0.00785 to 0.0980 rad | −3.7 % to −0.8 % | 20 % at every rate: chosen here, no reason recorded | yes |

Overdamped, like for like in the start (at rest in U+S- at alpha = 0), the damping and the rates (four of the
seven of Fig. 8A); the time step is 0.02 s against the paper's 0.1 ms, and 0.01 s changes the delays by 0.04 % or
less. On the event both sides define the same way, z(1/2) = 0, our delays are 1.6 % to 1.8 % below the paper's
curves (tolerance 20 %) and the power of the rate differs by 0.003 (0.610 against 0.613; not checked). On the arrival the criterion is not like for
like: the paper's circles come 11.4 s (0.025 rad/s) to 20.5 s (7.5e-4 rad/s) after its curves pass z = 0; ours
come 9.9 s to 11.7 s after it at 1e-3 L, and halving the tolerance adds less than 1 s. So our arrival delays are
6 % to 15 % below the paper's circles (inside the 20 % of the check), and their power, 0.717, misses
2/3 +- 0.05 by 0.0003 (FAIL). The angular mass of the thin direction alone (an open choice) changes the overdamped
delays by 0.5 % or less.

Underdamped, the event is the paper's (its circles in Fig. 8B sit at the first minimum, below the branch), and the
damping and rates are its (0.01-0.25 rad/s inside its 7.5e-3-0.25). The start of the five runs is not (on the
branch near the fold); starting at rest at alpha = 0 instead changes the delay by less than 2 % at 0.1 and 0.25
rad/s. Starting the three slower rates from rest too would take about 118,000, 231,000 and 570,000 implicit Euler steps at dt = 0.1 ms, about 6,
12 and 30 min at the 3.1-3.3 ms per step measured here on a shared, loaded machine; not run.

![Overdamped runs from rest, and the delay against the rotation rate](delay.png)

## 4. Survey methods side by side

The transition state between U+S- and the lower shape at alpha = 0.3 (s2, 38.5669 J; 1.97 J above U+S-) and the
S-flip transition state at alpha = 0.03 (s1, 37.2226 J), on the 785 unknowns of the ribbon (`--study methods`,
`--study methods2`, `--study ts_from_minimum`). Every energy evaluation is counted the same way (an energy, a
gradient and a Hessian-vector product count one each; a sparse Hessian counts 21). One cost is not counted: the
string and the climb run in preconditioned coordinates y = C (u - u_min), C^T C = H(u_min) + I (a dense Cholesky
factor, with a shift of 1 in mixed units of m and rad), which changes the metric of the path but not its
stationary points; in the raw unknowns L-BFGS does not converge on this rod. In these coordinates U+S- and U-S- are
374.5 apart and s2 is 103.4 from U+S-. Wall times were measured on a shared, loaded machine (one thread per job)
and are not comparable between methods.

| method and settings | case | ends at the transition state | evaluations | what the run did |
|---|---|---|---|---|
| string, 12 images, 40 iterations of 20 L-BFGS steps; then the climb from the highest image (at most 2000 steps of 0.05 image spacing, 3,405 units); then Newton (at most 30 steps) | alpha 0.3, U+S- to U-S-, from the straight line (highest image 6,522 J: an up- and a down-buckled ribbon interpolate to a compressed flat one) | no | 65,378 | after 40 iterations the highest image is at 49.86 J and still falling (s2: 38.57 J); the climb stops at its step limit; Newton does not converge in 30 steps and stops at 7.8e12 J (index 72): no stationary point was reached |
| same | same, from the straight line plus random noise of 2 image spacings in every coordinate (highest image 3.6e7 J) | no | 64,792 | after 40 iterations the highest image is at 1.17e6 J; Newton stops at 7.4e13 J (index 112) without converging. The start is not a reasonable perturbation |
| same, 200 iterations | same, from the straight line | yes | 141,058 (string 91,773, climb 49,173, Newton 112) | the highest image falls 433.6, 58.5, 49.4, 44.7, ..., 39.1, 38.92 J every 20 iterations; the climb stops at its step limit near the saddle and Newton finishes in 5 steps |
| string + climb + Newton, 40 iterations | alpha 0.03, U+S+ to U+S- | yes | 19,671 | |
| climb along the softest mode from a minimum, configuration 1: kick 0.1, at most 4000 steps of 0.02 (80 units, less than the 103 to s2); it stops when the largest gradient component is below 1e-3, which a minimum also satisfies; then Newton | alpha 0.3, from U+S- (softest mode +, -, random) and U-S- (+, -) | 0 of 5 | 183 to 87,598 | 3 runs reach the step limit and Newton then diverges, unchecked, to 2.8e12-1.6e14 J (no stationary point); 1 run (random direction) stops at the minimum after 137 evaluations; 1 run reaches the step limit and Newton returns to the minimum |
| same, configuration 2: kick 1, steps of at most 0.5, tolerance 1e-4 | alpha 0.3, from U+S- (+, -, random) | 0 of 3 | 804 to 38,569 | 2 runs reach the step limit and Newton diverges (2.6e13-1.9e14 J); 1 run stops at the minimum |
| same, configuration 1 | alpha 0.03, from U+S+ (+, -) | 0 of 2 | 156, 188 | both stop at the minimum (after 66 and 98 evaluations in the climb) |
| continuation of the minimum U+S- in alpha through its fold alpha_c2 and back along the index-1 branch to 0.3, then Newton: the first transition state from the minimum alone | alpha 0.3 | yes | 7,292 (continuation 7,246 in 69 points, Newton 46) | |
| continuation of a known transition state in alpha | from alpha 0 to 0.3, and from 0.2 to 0.3 | 2 of 2 | 1,981 (27 points), 884 (11 points) | |

Counted the same way, the first transition state at alpha = 0.3 cost 7,292 evaluations by continuing the minimum
through its fold, and 141,058 by the string from the straight line (200 iterations); once one transition state is
known, following it to another alpha costs 884 to 1,981. The runs that did not end at the transition state were
stopped by their settings: the 40-iteration strings were still descending; configuration 1 of the climb could not
travel the distance to s2; and the climb's stopping test also accepts a minimum: 4 of its 10 runs stopped at the
minimum they started from (3 of them within 140 evaluations), and a fifth ended there after Newton. These runs do not show that a method fails here. That would need the string converged to a stated
tolerance at a stated budget, a better initial path (for example interpolated in the tangent and edge angles, or
through the z = 0 shape), CI-NEB at the same budget, and a climb whose step budget covers the distance, that stops
only at negative curvature, starts with kicks along several low modes with 10 or more seeds, works in the mass
metric and counts any index-1 saddle it reaches; none of this was run.

## Differences from the paper

- The names of the two U- shapes (section 2): the lower shape of paths 1 and 2 is U-S- by the paper's definition
  and U-S+ in its figures; which of its names depart from the definition cannot be decided from the paper.
- For the same shape (identified by its out-of-plane curvature), the twist plotted in Fig. A.15 has the opposite
  sign to the twist here (here a right-handed twist is positive). The paper gives no sign convention; a setup
  mirrored in y would give the same difference.
- The paper uses two labellings of the frame. On p. 5 and in Eq. (12) (the convention of Bergou et al.) m1 is the
  width direction; in Eq. (7), Fig. 1A and the definition of S (p. 3) m1 is the surface normal, and Eqs. (3)-(5)
  are written for that choice. Read with m1 the normal, Eq. (12) would give in-plane bending EI2. Here m1 is the
  normal (Eq. 7) and in-plane bending has EI1 = E W^3 h / 12.
- Two of the 28 fold checks (24 from Fig. 5, 4 from Fig. 10) are outside their tolerance: alpha_c1 at dW/L = 0.36
  and 0.38 differ by 5.5 % and 2.1 % against 2.4 % and 2 % (section 1); the cause is not established. The paper
  does not give the clamp position within the end edge (here x_0 = r(0); SETUP.md).
- Statics from the discrete model by Newton steps and arc-length continuation, not AUTO; the continuum limit is
  reached by refining N.
- The reference frames of the rod are carried by parallel transport from a fixed field, not along in time; the
  discrete twist is the same.
- Dynamics: the angular mass of an edge is not given in the paper (here the polar moment of the rectangle). The
  overdamped delay runs use dt = 0.02 s; the underdamped delay runs at 0.01-0.05 rad/s start on the static branch
  shortly before the fold, and the slow skip tests hold alpha just past the fold; the paper starts every run at
  alpha = 0 at rest with dt = 0.1 ms. The paper's criterion for the arrival on the lower branch is not stated
  (section 3).

## Open

- When the paper counts an overdamped curve as arrived on the lower branch: its circles come 1 to 9 s later than
  any of the z tolerances here gives (section 3).
- Random starts at alpha = 0.1 do not reach U-S+ (20 starts); only the branches find it.
- The two missed first-fold angles (section 1).
- The final shape at (0.40, nu 0.1) in the release of section 3: not converged (`damping_check/`).
- A comparison of the survey methods that is fair to each (section 4).
- The full slow-rotation runs of Figs. 10 and 11 (0.01 rad/s from alpha = 0, 25 to 45 s of simulated time each)
  were not run; the fixed-alpha snap test stands for their slow limit.

## Files

| File | What it is |
|---|---|
| `run.py` | the default case: `run()`, `check()`, `plot()`; `--study NAME` runs a longer study |
| `ribbon.py` | the clamped ribbon as an energy of the 785 unknowns, the loads as arguments, the mass matrix |
| `landscape.py` | branches, saddle refinement, steepest-descent paths, fold normal forms, snap destinations |
| `dynamics.py` | implicit Euler (the paper's) and implicit midpoint time stepping with energy bookkeeping |
| `methods.py` | the survey methods with a common count of energy evaluations |
| `studies.py`, `figures.py` | the longer studies and their figures |
| `paper_data.json` | values read from the paper's figures |
| `results/*.json` | the numbers behind every check and figure, written by `run.py` and the studies (the skip and fast studies also write a cache of states, `results/cache_states_dW040.pkl`, not kept) |
| `SETUP.md` | the setup check against the paper |
| `expected.toml` | the values `run.py` checks, with tolerances and sources |
| `damping_check/` | later check of the releases: where the surplus energy goes ([its README](damping_check/README.md)) |
