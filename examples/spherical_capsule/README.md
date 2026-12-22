# Spherical capsule: the dent a slowly emptied shell makes, and the barrier in front of it

S. Knoche and J. Kierfeld, Buckling of spherical capsules, *Phys. Rev. E* 84, 046608 (2011),
doi:10.1103/PhysRevE.84.046608. The paper computes, by shooting on the shape equations of a nonlinear shell theory,
every axisymmetric shape a spherical capsule takes when its volume is reduced or its pressure lowered: the sphere
(branch 1), one dimple (branch 2), two dimples (branch 3), crumpled shapes and shapes with opposite sides in contact.
It argues, without computing it, that the upper part of branch 2 "most likely represents the unstable transition
state" between the sphere and the dimpled shape, and that "the energy barrier can be estimated by the energy
difference between the upper and lower parts of branch 2 at V = Vc" (p. 7). It prints no barrier.

This example (1) discretises the paper's energy (its Eq. 7) on the meridian and reproduces its results for the
shapes without contact, and (2) computes the landscape: the index of every branch point from the Hessian, the
transition states at fixed volume and at fixed pressure, the barriers in both directions, minimum energy paths, and
a search for a lower pass. All within axisymmetric deformations, as in the paper. Not computed here: the shapes
with opposite sides in contact (branches 2c, 3c, 4c), the critical pressure p_c defined by them, and the barrier back
from the collapsed contact shape.

![problem setup](setup.png)

*The model, to scale: a closed shell of rest radius R0 (shell thickness drawn for both stiffnesses), held on the
axis at both poles and in z at the south pole; the enclosed volume is prescribed and the pressure is its Lagrange
multiplier (or the pressure is prescribed). Right: the first 12 segments of the N = 200 meridian at their real
size, with the places where the strains are evaluated.*

![simulation snapshots](snapshots.png)

*Computed shapes for E_B/(E H0 R0^2) = 0.001, N = 200: the rest sphere (1); at the critical volume V_c the sphere
(2), the transition state (3) and the dimpled shape (4) at the same volume, 2 and 4 with equal energy; deeper
dimples (5) up to the last computed point before self-contact (6). Right: the same states on the energy-volume
curves.*

Commands (`PYTHONPATH=src`, from the repository root; all times on one core):

    python examples/spherical_capsule/run.py               # both stiffnesses, N = 200, checks (about 3 min)
    python examples/spherical_capsule/run.py --plot        # also the figures of this README
    python examples/spherical_capsule/run.py --EB 0.003 --plot   # another stiffness; figures in results/figures_EB0.003_N200/
    python examples/spherical_capsule/run.py --volume 0.93 --plot  # also the states and barriers at V/V0 = 0.93; figures in results/figures_paper_N200_v0.93/
    python examples/spherical_capsule/run.py --N 400 --plot        # finer meridian (about 25 min); figures in results/figures_paper_N400/
    python examples/spherical_capsule/figures.py           # the figures from the stored results (about 20 s)
    python examples/spherical_capsule/studies/refinement.py run 0.001 400   # then: refinement.py combine
    python examples/spherical_capsule/studies/edge_curvature.py             # Fig. 11 and Table II (about 2 min)
    python examples/spherical_capsule/studies/string_path.py --EB 0.001 --dt 0.05 --steps 4000   # minimum energy paths (3 min)
    #   49 images at V_c: add --images 49 --steps 6000 --volumes Vc; E_B~ = 0.01: --EB 0.01 --dt 0.01 --steps 8000 --climb-steps 30000 (17 min)
    python examples/spherical_capsule/studies/method_costs.py --EB 0.001   # Part 3, the three methods counted alike
    python examples/spherical_capsule/studies/mode_content.py              # Legendre content of the transition states near the bifurcation (about 1 min)
    python examples/spherical_capsule/studies/tables.py                    # the numbers of this README
    python verification/axisym_shell/check_model.py                         # the model against known answers

The model and its verification are described in `SETUP.md` and `verification/axisym_shell/README.md`: second-order
convergence; the loss of stability of the discrete sphere converges to the continuum mode-by-mode value; the
point-load stiffness of the unpressurised shell tends to Reissner's thin-shell value as the shell gets thinner.

## Part 1: the paper's results

Numbers compared with printed values are extrapolated from N = 200, 400, 800 segments (`studies/refinement.py`,
observed order 2.0 for all of them); the tolerance is the rounding of the printed value plus our discretisation
error. `run.py` prints every check with both numbers, the difference, the tolerance and its reason.

### Classical buckling (Eqs. 35, 36)

| quantity | paper (source) | ours | difference | tolerance and reason |
|---|---|---|---|---|
| p_cb, E_B~ = 0.001 | -0.126 E H0/R0 (p. 8) | -0.12649 (Eq. 35) | -0.00049 | 0.0005, rounding of the printed value |
| p_cb, E_B~ = 0.01 | -0.4 (p. 8) | -0.4 | 0 | 0.05, rounding |
| V_cb, 0.001, Eq. 36 with the printed p_cb = -0.126 | 0.914 V0 (p. 7) | 0.91364 | -0.000365 | 0.0005, rounding |
| V_cb, 0.001, Eq. 36 with the exact p_cb | 0.914 V0 (p. 7) | 0.91333 | -0.000672 | none: reported as a difference (the printed value is within rounding only of the value with the rounded p_cb) |
| V_cb, 0.01 | 0.77 V0 (p. 8) | 0.76878 | -0.00122 | 0.005, rounding |

### Where the sphere loses stability (pressure control), and the region near the classical buckling point

A closed sphere has whole-number modes; Eq. 35 minimises over a continuous wavenumber. The reference for this
region is therefore the mode-by-mode second variation of the paper's theory (`verification/axisym_shell/modal.py`),
not the paper's insets:

| quantity | Eq. 35 | continuum, mode by mode | ours (N = 800; extrapolated) | difference from the continuum |
|---|---|---|---|---|
| p/p_cb, E_B~ = 0.001 | 1 | 1.007324 (l = 5, odd) | 1.007209; 1.007324 | 1.1e-4 at N = 800 (second order) |
| v at that point, 0.001 | 0.91333 | 0.912748 | 0.912757; 0.912748 | 9e-6 at N = 800 |
| p/p_cb, E_B~ = 0.01 | 1 | 1.030021 (l = 3, odd), then 1.030628 (l = 2, even) | 1.028268 at N = 800: a fold of the discrete sphere caused by l = 2 | the fold converges at first order only (1.01164, 1.02116, 1.02590, 1.02827 for N = 100 to 800, against 1.030628) |

- For E_B~ = 0.001 the first mode is odd, the discrete model converges to it at second order, and branch 2 leaves
  the sphere there by a pitchfork (Part 1, turning points).
- The discrete sphere is not exactly uniform (SETUP.md, Section 2). This symmetric imperfection turns every
  bifurcation of an even mode into a fold that converges at first order. For E_B~ = 0.01, where the even mode l = 2
  is only 0.06 % behind the odd mode l = 3 in the continuum, the fold comes before the true first mode at every
  resolution tried (N = 100 to 800), and branch 2 passes close to the sphere without ending on it. Near the classical
  buckling point of the thick capsule our branch diagram is therefore that of a slightly imperfect sphere, not the
  continuum's; the continuum's order of events there is the modal table above.

### What is stable at a fixed volume below V_cb

Random perturbations of the sphere (Section 3 of SETUP.md), N = 200, then minimisation at fixed volume:

| E_B~, volume | starts | ended at | energy (E H0 R0^2) | index at fixed volume |
|---|---|---|---|---|
| 0.001, v = 0.85 | 30 (12 nodal, 18 smooth) | one dimple: 30 | 0.0225361 | 0 |
| 0.01, v = 0.70 | 30 | one dimple: 29; 1 nodal start (RMS 1e-3) did not converge in 400 steps | 0.2202668 | 0 |
| 0.001, top-down symmetric starts | 12 | two dimples: 10; a symmetric crumpled state: 2 | 0.0265854; 0.0559641 | 1; 1 (in the full model) |
| 0.01, top-down symmetric starts | 12 | two dimples: 9; a symmetric shape without reversed curvature: 3 | 0.2307912; 0.3114963 | 1; 0 |

No other stable shape without contact was found. (For 0.01 the discrete sphere does not exist at v = 0.70, beyond
the l = 2 fold; the starts there perturb the scaled rest polygon.)

For E_B~ = 0.001, side by side: printed V_cb 0.914; Eq. 36 with the exact p_cb 0.91333, with the rounded p_cb
0.91364; the lines labelled V_cb in the insets of Figs. 4 and 5 at 0.91316 and 0.91339 (read).

### Critical volume V_c (F of branches 1 and 2 equal)

| E_B~ | paper (source) | ours (N = 200, 400, 800; extrapolated) | difference | tolerance and reason |
|---|---|---|---|---|
| 0.001 | 0.944 V0 (p. 7) | 0.9435258, 0.9435007, 0.9434945; 0.9434924 | -0.000508 | 0.000502: rounding 0.0005 plus our discretisation 2.1e-6. **FAIL by 5.5e-6** (6e-6 rounded) |
| 0.01 | 0.79 V0 (p. 8) | 0.7896854, 0.7896528, 0.7896447; 0.789642 | -0.00036 | 0.005, rounding plus 3e-6 |

For E_B~ = 0.001, side by side: printed 0.944, the line marked V_c in the inset of the paper's Fig. 4 at 0.94322
(read), ours 0.94349. The tolerance is not widened; the paper's own text and figure differ by 0.0008.

### Volume of the first self-contact

| branch, E_B~ | paper (source) | ours (N = 200, 400, 800; extrapolated) | difference | tolerance and reason |
|---|---|---|---|---|
| 2, 0.001 | 0.14 V0, "For volumes V < 0.14 V0, these configurations start to intersect themselves" (p. 7) | 0.1379428, 0.1380075, 0.1380204; 0.1380236 | -0.00198 | 0.005, rounding |
| 3, 0.001 | 0.51 V0 (p. 7) | 0.5143631, 0.5144106, 0.5144227; 0.5144268 | +0.00443 | 0.005, rounding |
| 2, 0.01 | not printed; the paper's computed branch 2 ends at 0.4762 (Fig. 7, read) and a dashed "gap" that "could not be calculated numerically" follows | 0.4406825 | - | reported as a difference: our branch continues without self-contact below the paper's last computed point |
| 3, 0.01 | not printed; computed branch 3 ends at 0.5109 (Fig. 7, read) | 0.500686 | - | as above |

The first contact of branch 2 is between the two poles on the axis (the dimpled pole reaches the opposite pole).

### Turning points and where the branches meet the sphere (extrapolated)

| quantity | E_B~ = 0.001 | E_B~ = 0.01 |
|---|---|---|
| largest volume of branch 2 (its turning point) | 0.9480231 | 0.7931012 |
| largest volume of branch 3 | 0.9385718 | 0.7865101 |
| branch 2 meets the sphere | v = 0.9127907, p/p_cb = 1.006691, by a pitchfork (its top-down asymmetry goes to zero; both poles are equivalent), at the first loss of stability of the sphere (0.912748, 1.007324) | it passes close to the sphere (asphericity 0.01263 at v = 0.76557, p/p_cb = 1.0179, N = 200) and continues to smaller volume and larger abs(p), as the inset of the paper's Fig. 8 also draws |

### The paper's curves (Figs. 4 to 9) beside ours

The curves were read from the PDF's vector graphics (`paper_readings.toml`): axes calibrated from labelled major
ticks; the reading was tested on branch 1 against its closed form (largest distance 0.22 to 0.55 pt in the main
panels, 0.002 to 0.14 pt in the insets; 1 pt = 1/72 inch on the page). Our branch 2 and 3 (N = 200) are compared
where the paper drew them with solid lines (largest distance of our points from the paper's curve, on the page):

| panel | branch 2 (pt) | branch 3 (pt) | tolerance (pt): reading accuracy of the panel (branch-1 check) plus 0.25 pt for the half line width and our discretisation |
|---|---|---|---|
| Fig. 4 main, F(V), 0.001 | 0.19 | 0.16 | 0.80 |
| Fig. 4 inset | 0.036 | 0.049 | 0.50 |
| Fig. 5 main, p(V), 0.001 | 0.22 | 0.22 | 0.57 |
| Fig. 5 inset | 0.033 | 0.059 | 0.50 |
| Fig. 6 main, G(p), 0.001 | 0.43 | 0.22 | 0.50 |
| Fig. 6 inset | 0.046 | 0.030 | 0.50 |
| Fig. 7 main, F(V), 0.01 | 0.15 | 0.17 | 0.70 |
| Fig. 7 upper inset | 0.18 | 0.18 | 0.50 |
| Fig. 8 main, p(V), 0.01 | 0.21 | 0.21 | 0.64 |
| Fig. 8 inset | 0.14 | 0.14 | 0.50 |
| Fig. 9 main, G(p), 0.01 | 0.21 | 0.21 | 0.50 |
| Fig. 9 inset | 0.035 | 0.052 | 0.50 |

All 24 pass. In units of the axes the largest, 0.43 pt in Fig. 6, is 3e-3 in G/(E H0 R0^2); in the insets 0.05 pt is
2e-5 in F/(E H0 R0^2) (Fig. 4). Our branches are compared only where the paper drew solid lines and down to where
they stop (its last computed point); `run.py` prints each line with the number of points compared.

![our curves on the paper's](compare_paper.png)

*Thick light lines: the paper's curves read from the vector graphics; thin lines: this model (N = 200; N = 800 for
the rim curvature).*

### Rim curvature (Fig. 11, Eq. 37, Table II)

The paper defines the minimal radius of curvature as 1/kappa_edge = min_s(1/kappa_s) along the contour (p. 10); ours
is 1/max kappa_s with kappa_s = d psi/ds, the maximum taken at the vertex of a parabola through the largest nodal
value: the same quantity. The dots of Fig. 11 run from E_B~ = 1.50e-5 to 9.38e-3; the 15 lowest (1.50e-5 to
1.60e-5) touch the axes, which clip them, so their centres are less certain and they are reported apart. At
V = 0.8 V0 (N = 800; N = 400 agrees to 1.8e-3) our curve lies up to 2.74 % below the other dots at small E_B~ (at
1.8e-5) and up to 0.9 % above them near 0.004; at the corner dots the difference reaches -2.9 %
(`compare_paper.png`, right). The difference exceeds the reading (0.2 %) and the difference between our N = 400
and N = 800 (1.1e-4 for E_B~ <= 0.004); its cause is not established. A fit to the paper's own dots over
E_B~ <= 0.004 gives 0.94401 E_B~^0.23550 (printed: 0.946 E_B~^0.2356). Table II against our fits over
1.5e-5 <= E_B~ <= 0.004 (the paper gives the range for v = 0.8 only):

| v | paper c, b (Table II) | ours c, b | range of c and b over five fitting ranges | end of the one-dimple branch (E_B~) |
|---|---|---|---|---|
| 0.9 | 0.73, 0.246 | 0.8071, 0.2579 | 0.706 to 0.914; 0.2437 to 0.2754 | 0.00284 |
| 0.8 | 0.63, 0.236 | 0.6443, 0.2382 | 0.634 to 0.654; 0.2359 to 0.2398 | 0.00933 |
| 0.75 | 0.59, 0.229 | 0.6228, 0.2364 | 0.606 to 0.640; 0.2326 to 0.2393 | 0.01319 |
| 0.67 | 0.54, 0.221 | 0.5985, 0.2349 | 0.577 to 0.621; 0.2298 to 0.2388 | 0.02382 |
| 0.5 | 0.50, 0.217 | 0.5598, 0.2332 | 0.535 to 0.586; 0.2269 to 0.2380 | beyond 0.05 |

At v = 0.9 the one-dimple state exists only up to E_B~ = 0.00284, inside the fitting range "up to 0.004"; near its end
1/kappa_edge rises steeply, which raises the fitted c and b; fitting only up to 0.002 gives 0.7254 and 0.2465. Our
fitted exponent is above the paper's at all five volumes (0.2579/0.246, 0.2382/0.236, 0.2364/0.229, 0.2349/0.221,
0.2332/0.217 over the paper's range, and for 0.75, 0.67, 0.5 over every range tried): the difference is systematic,
our 1/kappa_edge falls faster towards small stiffness; it is not scatter. Its cause is not established.

## Part 2: the landscape the paper does not compute

All statements are within axisymmetric, torsionless deformations. "Index" is the number of negative eigenvalues of
the Hessian of F - pV: on the volume constraint (volume control) or without it (pressure control).

![landscape](landscape.png)

*Left: energy along approximate minimum energy paths at fixed volume (string inside the constraint, metric P, then
a climbing image), divided by the barrier; the star is the climbing image, which lands on the transition state from
continuation; the dimpled states of the two paths nearer buckling lie far below the frame (the legend gives how far).
Middle: barriers at fixed volume in both directions against V/V0; dotted lines mark V_c, dash-dot lines the volume
where the continuum sphere first loses stability (mode analysis: 0.912748 for 0.001, 0.763452 for 0.01). For 0.01
the curves start near the closest approach of branch 2 to the discrete sphere, not at a meeting with it. Right: barrier
at fixed pressure, seen from the sphere.*

![stability along the branches](branches.png)

*Branches coloured by their index under the two controls (N = 200). On the lower part of branch 2 the colour changes
at the pressure extremum located on the path (dV/dp changes sign there), not at a path point.*

### 1. Stability from the Hessian

Index (pressure control, volume control) along the branches, N = 200 and N = 400 (same stretches; boundaries move by
less than the spacing of the path points):

| branch part | paper says (criterion) | Hessian, E_B~ = 0.001 | Hessian, E_B~ = 0.01 |
|---|---|---|---|
| branch 1 above V_cb | stable (least F, least G, dp/dV > 0) | (0, 0) | (0, 0) |
| branch 1 below the first loss of stability | unstable under pressure (classical buckling) | index >= 1 under both controls | index >= 1 (first the l = 2 fold) |
| branch 2, upper part (turning point to the sphere) | unstable, transition state (Maddocks' theorem, Ref. 26) | (1, 1) for v 0.9480 to 0.9129 | (1, 1) for v 0.7931 to 0.7094 (it continues past the sphere) |
| branch 2, lower part, below the turning point | stable at fixed V (least F); unstable at fixed p (dp/dV < 0) | (1, 0) for v 0.948 to 0.510, **(0, 0) for v 0.470 to 0.140** | (1, 0) for v 0.793 to 0.441 |
| branch 3, lower part | "energetically next-best" at fixed V; unstable at fixed p | (2, 1) | (2, 1) |
| branch 3, upper part | (not discussed) | (2, 2) | (2, 2) |

Two results beyond the paper's text: (a) the lower part of branch 3 is a saddle at fixed volume (index 1: one
dimple grows at the cost of the other), so the two-dimple shape is not a stable alternative; (b) for E_B~ = 0.001
the lower part of branch 2 below v = 0.4932 is stable also at fixed pressure: p(V) has a maximum there
(p/p_cb = 0.20822, located on the followed path where dp/ds changes sign) and dp/dV > 0 below it, down to
p/p_cb = 0.21860 at the first self-contact. The paper's text states that branches 2 and 3 "exhibit a negative slope
in the p(V) diagram" (p. 7). Its own Fig. 5 shows the reversal: the centre line of its branch 2 gives
p/abs(p_cb) = -0.20459, -0.20343, -0.20656, -0.21296 at v = 0.6, 0.48, 0.3, 0.15. So the sentence on p. 7
overstates, and the paper's figure agrees with the Hessian result. `run.py` checks the change of p/abs(p_cb) between
v = 0.48 and 0.15: -0.009528 on the paper's curve, -0.00969 on ours (difference -0.000161, tolerance 0.000504, twice
the reading accuracy along one path).

### 2. The transition state at fixed volume and the barriers

The upper part of branch 2 has index 1 on the volume constraint at every point computed. At V_c, steps of 0.01 (RMS
nodal displacement) along +- its unstable direction followed by minimisation at the same volume end on the sphere and
on the dimpled state (both index 0, energies equal to the branch values to 1e-16). So the paper's statement holds in
the model, within axisymmetric deformations.

Hutchinson and Thompson (2017, their Fig. 7) computed this barrier at fixed volume for thin shells (R/t = 100,
nu = 0.3, moderate-rotation shell theory, axisymmetric): "The energy associated with A is always greater than that of
the unbuckled shell UO and, as noted in figure 7, this serves as an energy barrier that must be overcome if state B
is to be attained." Here it is computed in the 2011 theory for the paper's much thicker capsules.

Barrier at V_c (extrapolated in N): 3.4266e-4 E H0 R0^2 for E_B~ = 0.001 (3.7 % of the energy stored in the sphere,
9.267e-3) and 6.7263e-4 for 0.01 (0.47 % of 0.14405). Against volume (N = 200, `landscape.png` middle): for 0.001
the barrier out of the sphere falls to 1.32e-7 at v = 0.9136, the lowest volume tabulated, and vanishes where branch 2
meets the sphere (v = 0.9128, extrapolated); for 0.01 it falls to 2.65e-7 at v = 0.7661, near the closest approach of
branch 2 to the discrete sphere (v = 0.76557), which the branch passes without meeting it. The barrier out of the
dimple vanishes at the turning point (v = 0.9480 and 0.7931). Between the two, the sphere is metastable at fixed
volume.

### 3. Is there a lower pass?

Eigenvector following from the sphere at V_c (uphill along the softest direction, downhill along all others), four
smooth random starts, both directions of the first step:

| E_B~ | runs | converged | stationary points found | failures |
|---|---|---|---|---|
| 0.001 | 8 | 5 | the upper branch-2 state, E = 0.00959722, index 1 (all 5) | 3 runs climbed to shapes with one reversed region (E 0.0933 to 0.0946) and were stopped when the energy passed ten times the sphere's |
| 0.01 | 8 | 3 | the upper branch-2 state, E = 0.14464815, index 1 (all 3) | 5 runs climbed to crumpled shapes (E 1.441 to 1.447) and were stopped by the same rule |

No stationary point below the branch-2 transition state was found. Upper branch 3 (index 2) is not a target of an
index-1 search and did not appear.

### 4. Under pressure control

Barriers of pressurised spherical shells have been computed before. Hutchinson and Thompson (Phil. Trans. R. Soc. A
375, 20160154, 2017, doi:10.1098/rsta.2016.0154) computed, in moderate-rotation shell theory for axisymmetric
dimples of thin shells (R/t = 100, nu = 0.3), the energy barrier between the unbuckled shell and the lower buckled
state through the upper unstable state at the same volume (their Fig. 7) and compared the barriers for dead pressure
and rigid volume control (their Fig. 12c, R/t = 100). Baumgarten and Kierfeld computed the pressure-dependent barrier by
numerical energy minimisation for thermal activation (arXiv:1805.01058, 2018) and in nonlinear shallow-shell theory
for an axisymmetric barrier state probed by a point force (Phys. Rev. E 99, 022803, 2019, arXiv:1808.10183): their
barrier is 2 pi Y R0^2 gamma^(-3/2) f_p(p/p_c) with gamma = Y R0^2/kappa (= 1/E_B~ here), p_c from Eq. 35 and f_p
their interpolation formula (73) of their numerical data; it vanishes as (1 - p/p_c)^(3/2) near p_c and grows as
(p/p_c)^(-3) at low pressure. Ours is the closed sphere of the 2011 theory at finite thickness (R/t = 10.5 and 3.3
for E_B~ = 0.001 and 0.01); the transition state is the branch-2 state of index 1 under pressure control nearest the
sphere. Values extrapolated from N = 200, 400, 800 (observed order 1.86 to 2.00; `studies/refinement.py`; in the
columns below the error estimates run from 1.7e-4 of the value at 0.22 p_cb to 1.4 % at 0.99 p_cb for 0.001, and
from 6.6e-5 at 0.5 p_cb to 0.51 % at 0.99 p_cb for 0.01; 2.7 % and 0.78 % at 0.998 p_cb), side by side
(E H0 R0^2):

| p/p_cb | 0.22 | 0.3 | 0.5 | 0.7 | 0.9 | 0.99 |
|---|---|---|---|---|---|---|
| barrier, E_B~ = 0.001, ours (extrapolated) | 6.6352e-3 | 2.6433e-3 | 6.7511e-4 | 1.6241e-4 | 1.4640e-5 | 4.0820e-7 |
| at N = 200 | 6.6169e-3 | 2.6368e-3 | 6.7237e-4 | 1.6111e-4 | 1.4214e-5 | 3.2756e-7 |
| Baumgarten and Kierfeld 2019, gamma = 1000 | 4.2963e-3 | 2.0685e-3 | 5.8853e-4 | 1.6022e-4 | 1.4850e-5 | 2.1999e-7 |
| ours relative to the energy stored in the sphere | 5.61 | 1.21 | 0.114 | 0.0144 | 8.0e-4 | 1.87e-5 |
| barrier, E_B~ = 0.01, ours (extrapolated) | - | - | 2.8739e-2 | 5.7572e-3 | 3.0861e-4 | 8.6552e-6 |
| Baumgarten and Kierfeld 2019, gamma = 100 | - | 6.5413e-2 | 1.8611e-2 | 5.0665e-3 | 4.6959e-4 | 6.9567e-6 |

The N = 200 values are 3 % low at 0.9 p_cb and 20 % low at 0.99 p_cb (the mesh moves the bifurcation from 1.00732
to 1.00548 p_cb, which matters where the barrier is small). With the extrapolated values (`run.py` prints them as
differences, with what differs), the thin capsule's barrier agrees with the shallow-shell interpolation to within
3.3 % between 0.7 and 0.9 p_cb (ratios 0.9679 to 1.0137); at low pressure ours is higher (1.54 at 0.22 p_cb: deep
dimples, where the shallow-shell approximation and the finite thickness matter), and near p_cb ours is higher again
(1.86 at 0.99 p_cb). There the closed sphere bifurcates at 1.00732 p_cb by a single whole-number mode: our barrier
falls as a power 1.950 of (p_bif - p), p_bif the continuum first bifurcation (fit over p/p_cb = 0.9 to 0.998, seven
points; 1.932 over 0.97 to 0.998; an isolated pitchfork gives 2), theirs as (1 - p/p_c)^(3/2). For E_B~ = 0.01 the
same fit gives 3.03 (0.9 to 0.998) and 3.00 (0.97 to 0.998), against p_bif = 1.03002 p_cb with the even mode only
0.06 % further. That is the exponent of a transcritical bifurcation. The transition state at fixed pressure is
mainly the even mode l = 2 (77 % of the sum of c_l^2 2/(2l+1) over l >= 2 of its normal displacement from the
sphere, the rest l = 3, at p/p_cb = 0.97, 0.99 and 0.998; N = 200, `studies/mode_content.py`); the integral of
P_l^3 over [-1, 1] is non-zero for even l (0.1143 for l = 2), so the energy has a term cubic in the amplitude and
the barrier falls as the cube of the distance. For 0.001 the transition state is mainly the odd mode l = 5 (89 % at
0.99 p_cb), whose cube integrates to zero, which gives the square. Below p/p_cb = 0.208 (0.001) and 0.367 (0.01) there is no
branch-2 state without contact at that pressure. At half the classical pressure the thin capsule's barrier is
6.75e-4 E H0 R0^2, 11.4 % of the energy stored in the sphere.

This is the barrier seen from the sphere only. On the far side of the transition state lies, at these pressures,
the collapsed shape with opposite sides in contact (branch 2c): the barrier back from it and the pressure p_c where
the two have equal enthalpy are not computed here.

### 5. The path

Approximate minimum energy paths at fixed volume in the metric P (`studies/string_path.py`, N = 200; the string is
kept on V = const by Newton steps along P^-1 grad V, P the Hessian of the unloaded shell; time step 0.05, and 0.01
for E_B~ = 0.01 where 0.05 was not stable; the string stops when no image moves by more than 1e-7 in the P-norm;
then a climbing image after Henkelman, Uberuaga and Jonsson, J. Chem. Phys. 113, 9901, 2000, doi:10.1063/1.1329672,
stopping at a movement of 1e-8). The residual is the largest force perpendicular to the path over the images,
divided by the largest force (P-norm, central-chord tangent projected on the constraint):

| E_B~, volume | images | barrier: string / climbing image / continuation | perpendicular residual: string / after climbing | energy gradients, volume gradients (string + climbing) |
|---|---|---|---|---|
| 0.001, V_c = 0.943526 | 25 | 3.415978e-4 / 3.415976e-4 / 3.415976e-4 | 5.64 % / 5.91 % | 17526 + 38801, 52247 + 114643 |
| 0.001, V_c | 49 | 3.415976e-4 / 3.415976e-4 / 3.415976e-4 | 2.66 % / 2.59 % | 36190 + 73743, 107856 + 217770 |
| 0.001, 0.922114 | 25 | 1.773901e-5 (one image near the top) / 1.838835e-5 / 1.838835e-5 | 4.85 % / 4.76 % | 23184 + 28589, 69644 + 84524 |
| 0.01, V_c = 0.789685 | 25 | 6.708955e-4 / 6.708952e-4 / 6.708952e-4 | 1.88 % / 1.83 % | 84571 + 152444, 251038 + 450704 |
| 0.01, 0.772806 | 25 | 2.090046e-5 / 2.090679e-5 / 2.090680e-5 | 3.02 % / 3.03 % | 94760 + 241684, 280900 + 714529 |

The barriers are those of the saddle: every climbing image reached its stopping target (for 0.01 at 0.772806 after
10507 iterations, with 30000 allowed) and ends within 2.4e-5 (P-norm) of the transition state from continuation, at
an energy equal to it within 1.2e-11. The paths themselves are approximate: the perpendicular residual halves from 25 to 49 images,
so the path shape still carries a discretisation error of a few per cent of the force. No Hessians are used. The
path leaves the sphere by a small dimple growing at the pole (`snapshots.png`, state 3).

### 6. One control varied

Barriers against volume and against pressure for both stiffnesses are in `landscape.png` (middle, right). Not done:
the power law of the barrier at V_c over more stiffnesses.

## Part 3: three ways to the transition state at V_c (E_B~ = 0.001, N = 200)

All three start from what is known at V_c before the search (the volume, the sphere and the dimpled state there) and
end at the transition state; every call is counted on the same wrapper of the model, energy gradients, volume
gradients and Hessians separately (`studies/method_costs.py`, `results/method_costs_EB0.001.json`). Locating V_c
itself, which all three need, is not counted.

| method | success | energy gradients | volume gradients | Hessians | end |
|---|---|---|---|---|---|
| continuation of branch 2 from the dimpled state through its turning point, then Newton at V_c | 1/1 | 39 | 90 | 36 (sparse) | residual 1e-10; energy equal to the transition state to 4e-15 |
| eigenvector following from the sphere plus a smooth perturbation | 5/8 | 22 to 25 per success | 56 to 63 | 22 to 25 (dense) | residual 1e-9; the 3 failures were stopped after 87 to 88 steps each, when the energy passed ten times the sphere's |
| string between the two minima, then a climbing image (25 images) | 1/1 | 17526 + 38801 | 52247 + 114643 | 0 | image movement 1e-8; 2.3e-6 (P-norm) from the transition state |

The Hessian-based methods need a few tens of gradients and as many Hessians; the string needs only gradients, but
several ten thousand of them, and gives the path as well (approximately, section 5).

## Differences from the paper

- Eq. 36 with the exact p_cb gives V_cb = 0.91333; the printed 0.914 is within rounding of the value with the
  rounded p_cb (0.91364).
- V_c for E_B~ = 0.001: 0.94349 against the printed 0.944 (5.5e-6 beyond the rounding interval) and against the
  authors' marker line at 0.94322.
- For E_B~ = 0.01 our branches 2 and 3 continue without self-contact to v = 0.4407 and 0.5007, below the paper's last
  computed points (0.4762 and 0.5109, its dashed gap).
- The lower part of branch 2 for E_B~ = 0.001 is stable at fixed pressure for v below 0.4932, where p(V) has a
  maximum. The paper's text calls the whole branch unstable at fixed pressure (p. 7); its Fig. 5 draws the same
  minimum (centre line -0.20343 at v = 0.48, -0.21296 at 0.15), and our change between these volumes agrees with
  it (checked).
- Rim curvature at v = 0.8: up to 2.74 % below the paper's dots (at E_B~ = 1.8e-5; 2.9 % at the dots clipped by the
  frame); Table II prefactors 2 % to 12 %
  above the printed ones, depending on volume and fitting range (the range is not given for v != 0.8).

## Limits

- Axisymmetric, torsionless deformations only, as in the paper: every index, transition state and barrier is
  within that class. A non-axisymmetric route could have a lower barrier; it is not tested. Hutchinson and Thompson
  (2017, Section 4, Table 2) found the axisymmetric dimple of a thin shell (R/t = 300, nu = 0.3) to bifurcate into
  non-axisymmetric, multi-lobed dimples "deep into the post-buckling regime" (first at m = 4 circumferential waves,
  pole deflection 22.8 w_R, p/p_C = 0.0964); their threshold is for thin shells (R/t > 200) and cannot be carried
  over to the capsules here (R/t = 10.5 and 3.3), so stability against such modes is open.
- Shapes without contact only. Under pressure control the barrier is the one seen from the sphere; the collapsed
  contact shape on the far side, the barrier back, and p_c are not computed here.
- Every state used in Part 2 was tested for self-contact (meridian and its mirror image): none of the 73
  (E_B~ = 0.001) and 67 (0.01) states of the barrier tables, transition states at fixed pressure, relaxation ends and
  saddles intersects itself; neither do the 50 images (25 of the string, 25 after climbing) at each of the four
  volumes of the minimum energy paths, nor the 98 of the path with 49 images (`studies/string_path.py`,
  `results/string_*.json`).
- Near the classical buckling point of the thick capsule (0.01) the discrete sphere's even-mode fold comes first at
  every resolution tried (first-order convergence); there our branch diagram is not the continuum's (Part 1).
- Two checks fail: V_c for 0.001 (by 5.5e-6 beyond the rounding of 0.944) and the rim curvature at v = 0.8 (up to
  2.74 % below the paper's dots, at E_B~ = 1.8e-5; cause not established).

## Files

`run.py` (Parts 1 and 2, checks), `capsule.py` (states, constrained minimisation and saddle search, branch
following, shape descriptors), `branches.py`, `landscape.py`, `paper.py` (comparison with the paper's curves),
`figures.py`, `paper_readings.toml`, `expected.toml`, `SETUP.md`, `SETUP_CARD.md`, `DEMO.md`; `studies/`:
`refinement.py`, `edge_curvature.py`, `string_path.py`, `method_costs.py`, `mode_content.py`, `tables.py`; `results/`: the stored results the figures and
checks read.
