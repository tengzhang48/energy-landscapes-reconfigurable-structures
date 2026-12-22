# Three-bit structure: the landscape behind commutative and non-commutative responses

Two bistable bits, A and B, are pushed one after the other. With a third bit C open, the final
shape depends on the order of the pushes; with C closed, it does not. Wu and Pasini explain this
with a rolling-ball picture of the energy landscape (their Fig. 2) and say that bit C toggles the
response "by altering the number and distribution of local energy minima". They compute
equilibrium paths, not the landscape. This example computes the landscape: every stable shape, the
transition states between them, the paths, and how they change under load and with the hinge
stiffness.

Source: L. Wu and D. Pasini, *J. Mech. Phys. Solids* 210, 106544 (2026),
doi:10.1016/j.jmps.2026.106544, Sections 2.3-2.7, Figs. 6-10 and Appendices A-D.

```bash
python examples/three_bit_toggle/run.py            # the published result, with checks (30-60 s)
python examples/three_bit_toggle/run.py --plot     # also response.png and states.png
python examples/three_bit_toggle/scans.py          # thresholds of Figs. 6, 7, 9 and C.1, l_A sensitivity (about 30 min)
python examples/three_bit_toggle/landscape.py      # the landscape, with checks and figures (about 17 min)
python examples/three_bit_toggle/methods.py        # survey methods side by side (about 20 min)
python examples/three_bit_toggle/methods.py --extra   # band in scaled coordinates, Newton minimiser (about 6 min)
python examples/three_bit_toggle/methods.py --table   # the methods table from the stored results
python examples/three_bit_toggle/run.py --set zeta=1000   # the same with another contact penalty
```

Times are for one core of a shared machine. The model runs on the CPU (each script sets
`JAX_PLATFORMS=cpu` and one BLAS thread unless told otherwise); a GPU gains nothing for 15 unknowns.

[SETUP.md](SETUP.md) lists every unknown, energy term, parameter and loading step with its place in the
paper, and the choices the paper leaves open.

## The structure and its energy

Rigid triangles: a coupler of three (D, E, F) with a pinned common centre, and three bits of two
triangles each, hinged at the bit's midpoint. Each bit triangle is joined to a coupler triangle by a
flexible hinge whose two vertices may separate.

- **Unknowns (15):** the coupler rotations φ_D, φ_E, φ_F and, for each bit, its midpoint displacements
  u_i (towards the centre) and v_i and the rotations θ_i1, θ_i2 of its triangles.
- **Energy:** rotational springs between the coupler triangles (Eq. 9), within each bit (Eq. 10) and
  between bits and coupler (Eq. 11); a stiff penalty η on the separation of hinge vertices (Eq. 12); a
  one-sided penalty ζ k_bit when a bit's outer gap α_i closes (Eq. 13); and 50 k_coupler φ_D², which
  removes the rigid rotation. A push on bit i is a force F_i conjugate to u_i (Eq. 14).
- **Code:** `model.py` writes the energy in JAX; the gradient and the Hessian are exact (automatic
  differentiation). Units: mm, N, N mm (mJ). The paper's figures use U* = U / 389.2 J and
  u* = u_i / (l_i − s cos(β/2)).

## Steps (`run.py`)

0. **Check the model.** The gradient against finite differences; the closed-form vertex positions
   (Eqs. 3-6) against rigid motions of the reference triangles; the rest state is stress-free; each bit's
   second compatible state has no hinge stretching; the energy is unchanged by a rigid rotation; Eq. (9)
   with the angles of Appendix A gives k_coupler = 0.4263 N m (printed 0.4261).
1. **The paper's Algorithm 1.** A bit is pushed under displacement control, following the equilibrium
   path by pseudo-arc-length continuation (`reconfig.continuation`), and released at the first
   point where its reaction force turns from negative to positive. C is pushed and released first when it
   is to be closed; then A and B in both orders.
2. **Compare with the paper**: final states, the ratio of the summed barriers (the two sums themselves are
   reported as differences), hysteresis ratios, energy terms, forces and zero modes (tables below).

## The published result

Values marked "read" are read from the paper's figures (positions measured on 300 dpi renders, with the axis
taken from the tick marks; colours compared with the colour bar by eye). `expected.toml` gives each value, its
tolerance, the reason for the tolerance (`basis`) and its source. Numbers printed in the paper are checked
within the rounding of the printed value (half a unit of the last printed digit), the thresholds of the design
maps within the paper's grid; the two summed barriers are reported as differences, without a tolerance (see
below). The tolerances of the values read from figures run from 6 % to 48 % of the value, and for most of them
no reason was recorded ("chosen here"); two independent pixel measurements of the Fig. 8 values differ by at
most 2.4 %.

**Facts compared with the paper (no tolerance).**

| Quantity | Paper (where) | Here | Same |
|---|---|---|---|
| C open, push A then B: final state | 01 (Fig. 10(a), Fig. 12(a)) | 01 | yes |
| C open, push B then A: final state | 11 | 11 | yes |
| C closed, both orders: final state | 11, 11 (Fig. 10(b), Fig. 12(c-d)) | 11, 11 | yes |
| order of the two summed barriers, C closed | 00→10→11 above 00→01→11 (Fig. 10 caption) | 3.158e-3 above 2.211e-3 | yes |
| zero modes N0 of 00, 01, 11 (C open) and 00, 10, 01, 11 (C closed) | 2, 1, 1, 1, 1, 0, 0 (Fig. D.1) | 2, 1, 1, 1, 1, 0, 0 | yes |
| signs of H_AB,A, H_BA,B, H_BA,A in the cells of Fig. 7 | Fig. 7 (read) | 45 of 45, 35 of 35, 25 of 25 cells agree | yes |

**Numbers printed in the paper, checked.** A ratio of energies:

| Quantity | Paper (where) | Here | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|
| ratio of the two summed barriers, C closed | 3.4/2.4 = 1.417 (Fig. 10 caption) | 1.428 | +0.012 (+0.8 %) | 0.05 (3.5 %): rounding of the two printed values (3.35/2.45 to 3.45/2.35) | yes |

The stiffness factor λ at the ends of the non-commutative range (`scans.py`; the paper does not say whether the
contact stiffness ζ k_bit scales with λ, so both are run):

| Bound | Paper (where) | Here | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|
| lower, contact stiffness scaled with λ | 0.53 (Section 2.6, Fig. 9(a)) | 0.5017 | −0.028 (−5.3 %) | 0.005 (0.94 %): rounding of the printed value | no |
| upper, contact stiffness scaled with λ | 1.92 (Section 2.6, Fig. 9(b)) | 1.8502 | −0.070 (−3.6 %) | 0.005 (0.26 %): rounding of the printed value | no |
| lower, contact stiffness fixed | 0.53 | 0.5017 | −0.028 (−5.3 %) | 0.005 (0.94 %): as above | no |
| upper, contact stiffness fixed | 1.92 | 1.8274 | −0.093 (−4.8 %) | 0.005 (0.26 %): as above | no |

The onset of bistability of C (`scans.py`), a length:

| Quantity | Paper (where) | Here | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|
| l_C at the onset, C3-symmetric | about 20.5 mm (Section 2.5, Fig. 6) | 20.30 mm (l_C/s = 1.141) | −0.20 mm (−1.0 %) | range (20.0, 21.0] mm, ±0.5 mm (2.4 %): one grid step of the curves of Fig. 6 | yes |
| the same, l_A and l_B as built | about 20.5 mm | 20.32 mm (l_C/s = 1.142) | −0.18 mm (−0.9 %) | as above | yes |

The boundaries of the design maps (`scans.py`), ratios of lengths:

| Boundary (l/l_C) | Paper (where) | Here | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|
| H_AB,A = 0 (A monostable when pushed first, below) | 0.9 (Section 2.5, Fig. 7(a)) | 0.906 | +0.006 (+0.7 %) | range (0.889, 0.911], ±0.011 (1.2 %): the grid of Fig. 7(a), columns 20/22.5 and 20.5/22.5 | yes |
| H_BA,B = 0 (B bistable above) | 0.9 (Section 2.5, Fig. 7(b)) | 0.904 | +0.004 (+0.4 %) | range (0.889, 0.911]: the grid of Fig. 7(b), rows 20/22.5 and 20.5/22.5 | yes |
| H_BA,A = 0 along l_B/l_C = 1 (A bistable after B, above) | 0.82 (Section 2.5, Fig. 7(c)) | 0.808 | −0.012 (−1.5 %) | range (0.800, 0.822], −0.020 and +0.002 (−2.4 % and +0.3 %): the grid of Fig. 7(c), first bistable column 18.5/22.5 | yes |

**Numbers printed in the paper, reported as differences without PASS or FAIL (not like for like).**

| Quantity | Paper (where) | Here | Difference | What is not the same |
|---|---|---|---|---|
| summed barrier U*_00→10 + U*_10→11, C closed | 3.4e-3 (Fig. 10 caption) | 3.158e-3 | −7.1 % | the model and the loading are the paper's, built from its inputs as printed (rounded); the authors' code and inputs are not available; the cause of the difference is not established |
| summed barrier U*_00→01 + U*_01→11, C closed | 2.4e-3 (Fig. 10 caption) | 2.211e-3 | −7.9 % | as above |

What could differ, with the numbers already computed: the rounding of the printed l_A (19.5 ± 0.05 mm) moves the
two sums by 1.5 % and 1.0 % (3.111e-3 and 2.189e-3 at 19.45 mm, 3.206e-3 and 2.234e-3 at 19.55 mm; `scans.py`,
section 5); with l_A/l_C = 0.87 exactly (19.575 mm) they are 3.230e-3 and 2.245e-3, 5.0 % and 6.4 % below the
printed values. The rounding of the other printed inputs was not tested. As a sensitivity, not as an
explanation: the sums change with the contact penalty ζ, printed as 10², to 0.94e-3 and 0.85e-3 at ζ = 10 and to
15.3e-3 and 10.1e-3 at ζ = 10³ (section "The second transition with C closed depends on the contact penalty").

The landscape picture is the same as the paper's in everything the paper reports: the same final states (01 and
11 with C open, 11 and 11 with C closed), the same seven stable shapes with the same zero modes (Fig. D.1), and
the same order of the two summed barriers (3.158e-3 above 2.211e-3 here, 3.4e-3 above 2.4e-3 in the paper),
whose ratio, 1.428, differs from the paper's 1.417 by +0.8 %, within the 3.5 % that the rounding of the two
printed values allows. The paper computes no transition states, so these cannot be compared.

**Values read from figures, checked.** Hysteresis ratios, from the colours of Fig. 7 at the design point:

| Quantity | Figure value (where) | Here | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|
| H_AB,A (A pushed first, C open) | 0.40 (Fig. 7(a)) | 0.405 | +0.005 (+1.2 %) | 0.10 (25 %): chosen here, no reason recorded; colour compared by eye with the continuous colour bar (ticks every 0.2) | yes |
| H_BA,B (B pushed first) | −1.25 (Fig. 7(b)) | −1.250 | +6e-5 (+0.005 %) | 0.15 (12 %): chosen here, no reason recorded; colour by eye (ticks every 0.4) | yes |
| H_BA,A (A pushed after B) | −0.50 (Fig. 7(c)) | −0.467 | +0.033 (+6.6 %) | 0.10 (20 %): chosen here, no reason recorded; colour by eye (ticks every 0.2) | yes |

Energies U*, from curves and markers (the Fig. 8 values measured in pixels):

| Quantity | Figure value (where) | Here | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|
| largest U*_coupler along u*_A, A pushed first | 4.94e-5 (Fig. 8(a), yellow dot) | 4.72e-5 | −2.2e-6 (−4.5 %) | 0.5e-5 (10 %): chosen here, no reason recorded; an independent pixel measurement gave the same value | yes |
| the same, A pushed after B | 1.25e-4 (Fig. 8(b), yellow dot) | 1.175e-4 | −7.5e-6 (−6.0 %) | 1.3e-5 (10 %): chosen here, no reason recorded; an independent pixel measurement gave 1.28e-4 | yes |
| U*_bit in state 01 | 1.41e-4 (Fig. 8(b), start of the curve) | 1.405e-4 | −5.5e-7 (−0.4 %) | 1e-5 (7.1 %): chosen here, no reason recorded (1e-5 is 11 px at 300 dpi) | yes |
| U*_interact in state 01 | 1.31e-4 (Fig. 8(b), start of the curve) | 1.290e-4 | −2.0e-6 (−1.5 %) | 1e-5 (7.6 %): as above | yes |
| U*_coupler in state 01 | 2.1e-5 (Fig. 8(b), start of the curve) | 1.89e-5 | −2.1e-6 (−9.8 %) | 1e-5 (48 %): chosen here, no reason recorded (the same absolute tolerance as the two terms above) | yes |
| largest U* along u*_C at l_C/s = 1.30, C3-symmetric | 4.8e-4 (Fig. 6, top curve) | 4.86e-4 | +6.4e-6 (+1.3 %) | 3e-5 (6.2 %): chosen here, no reason recorded | yes |

Positions u* (measured from the open state of the bit):

| Quantity | Figure value (where) | Here | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|
| u*_A at the largest U*_coupler, A pushed first | 1.27 (Fig. 8(a), pixel 1.266) | 1.258 | −0.012 (−0.9 %) | 0.10 (7.9 %): chosen here, no reason recorded; an independent pixel measurement gave 1.27 | yes |
| the same, A pushed after B | 1.26 (Fig. 8(b), pixel 1.263) | 1.251 | −0.009 (−0.7 %) | 0.10 (7.9 %): chosen here, no reason recorded; an independent pixel measurement gave 1.25 | yes |
| u*_A in state 01 (start of Fig. 8(b)) | −0.214 (Fig. 8(b)) | −0.199 | +0.015 (+6.9 %) | 0.02 (9.3 %): 2 px of reading plus the line width | yes |
| u*_B where the curves start, C closed | −0.15 (Fig. C.1, interpolated to the green bar) | −0.122 | +0.028 (+19 %) | 0.05 (33 %): chosen here, no reason recorded | yes |

Forces on B with C closed, F/(k_coupler/s), from the black markers of Fig. C.1:

| Quantity | Figure value (where) | Here | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|
| largest, at the design point (green bar, l_c/s = 1.264) | 0.96 (marker ends interpolated linearly) | 0.941 | −0.019 (−2.0 %) | 0.10 (10 %): chosen here, no reason recorded | yes |
| smallest, at the design point | −2.19 (marker ends interpolated linearly) | −1.965 | +0.22 (+10 %) | 0.35 (16 %): the colours along this steep marker are hard to separate | yes |
| largest at l_c/s = 1.15 | 0.75 (marker end) | 0.724 | −0.026 (−3.4 %) | 0.08 (11 %): chosen here, no reason recorded | yes |
| smallest at l_c/s = 1.15 | −1.15 (marker end) | −1.117 | +0.033 (+2.8 %) | 0.20 (17 %): chosen here, no reason recorded | yes |
| largest at l_c/s = 1.32 | 1.07 (marker end) | 1.063 | −0.007 (−0.7 %) | 0.08 (7.5 %): chosen here, no reason recorded | yes |
| smallest at l_c/s = 1.32 | −2.70 (marker end) | −2.589 | +0.11 (+4.1 %) | 0.20 (7.4 %): chosen here, no reason recorded | yes |

Two further figure readings are not checks (no tolerance set): A's contact closes at u*_A = 2.03 in the model
and at 2.00 and 2.05 in Fig. 8(a) and (b) (differences +0.03 and −0.02); at λ = 1.92 the state 01 sits at
u*_A = −0.285, against −0.28 at the start of Fig. 9(b) (difference −0.005).

**Geometry.** Figs. 4 and A.1 give l_A = 19.5 mm, l_B = l_C = 22.5 mm and s = 17.8 mm. The text gives the ratios
rounded: l_A/l_C = 0.87 (19.5/22.5 = 0.867) and l_C/s = 1.27 (22.5/17.8 = 1.264). The paper's Fig. 7(c) and
Fig. C.1 mark the design at 0.867 and 1.264. We use the millimetre values.

**Two differences without a known cause.** With these values the summed barriers differ by −7.1 % and −7.9 %
from the printed 3.4e-3 and 2.4e-3 (reported above as differences), and the coupler maxima of Fig. 8 are 4.5 %
and 6 % below the values read from the figure (inside their tolerance of 10 %, for which no reason was
recorded); the ratio of the two sums is within the rounding of the printed values (+0.8 % against 3.5 %). The
λ bounds, 0.502 and 1.850, are 5.3 % and 3.6 % below the printed 0.53 and 1.92, outside the rounding of the
printed values (0.94 % and 0.26 %). The λ bounds are
sensitive to l_A (`scans.py`, section 5): 0.478 and 1.812 at l_A = 19.45 mm, 0.526 and 1.890 at 19.55 mm,
and 0.539 and 1.909 at 19.575 mm (l_A/l_C = 0.87 exactly). The paper's bounds would need l_A of about
19.56-19.59 mm: inside the range allowed by the printed ratio 0.87 (19.46-19.69 mm), just outside that of
the printed 19.5 mm. The summed barriers move by only 0.95e-3 per mm of l_A (3.11e-3 and 3.21e-3 at 19.45
and 19.55 mm), so l_A does not explain their difference.

![Force and energy along the paper's loading paths](response.png)

![The seven stable shapes; N0 is the number of zero modes of the pin-jointed structure](states.png)

## The landscape behind it (`landscape.py`)

### Seven stable shapes, nine transition states

From 120 random starts (three seeds of 40) every minimisation reached a minimum, and each seed found the
same seven shapes; no other minimum appeared. Every shape is a minimum (no negative Hessian eigenvalue,
gradient below 1e-7). With C open there are three shapes, 00, 01 and 11; the shape 10 does not exist.
With C closed there are four. The transition states between shapes that differ in one bit were found by
binary-image search and refined by Newton's method; each has exactly one negative Hessian eigenvalue, and the
two steepest-descent paths from it end in its two shapes.

![Networks of stable shapes and transition states](network.png)

| Transition | U* of the transition state | barrier out of the first shape | barrier back |
|---|---|---|---|
| 00 → 01, C open (push B) | 0.391e-3 | 0.391e-3 | 0.103e-3 |
| 01 → 11, C open (push A) | 0.477e-3 | 0.188e-3 | 0.021e-3 |
| 00 → 10, C closed (push A) | 0.477e-3 | 0.188e-3 | 0.021e-3 |
| 00 → 01, C closed (push B) | 0.899e-3 | 0.611e-3 | 0.272e-3 |
| 10 → 11, C closed (push B) | 3.426e-3 | 2.970e-3 | 2.328e-3 |
| 01 → 11, C closed (push A) | 2.228e-3 | 1.601e-3 | 1.130e-3 |
| reset of C from 00, 01, 11 | 0.391e-3, 0.899e-3, 3.426e-3 | 0.103e-3, 0.272e-3, 2.328e-3 (out of the C-closed shape) | |

(U* is measured from the rest state 00 with C open; barriers in units of U0 = 389.2 J.) From 10 with C
closed there is no one-bit reset, because 10 with C open does not exist; binary-image searches from it
towards 00 and 11 with C open ended on known transition states (00 with C opening, and 10→11).

![Energy along the paths from each transition state](paths.png)

These paths are steepest-descent paths in the unscaled unknowns (mm and rad), plotted against arc length with
displacements divided by 10 mm. Their profiles depend on that metric; their end points and the energies of
the transition states do not.

**What the paper reports as an energy barrier is a transition-state barrier.** The saddle that each
load path crosses where its reaction force falls through zero coincides with the transition state of the
network (distance below 1e-10), so the paper's barriers (the work done up to that point, Fig. 10(b),
Fig. 12) are the barriers of the transition states. This holds because the controlled displacement
carries the structure continuously over the saddle: along each path the Hessian has no negative
eigenvalue while the force rises and exactly one while it falls.

**Mirror symmetry.** With l_B = l_C and α_B = α_C the structure is symmetric about bit A's axis, which
swaps B and C. Closing C does to bit A exactly what closing B does: the shape 01 with C open and the
shape 00 with C closed have the same energy (112.35 mJ), and A's transition next to a closed C has the
same barrier as next to a closed B (0.188e-3 out, 0.021e-3 back). This is the paper's remark that "the
historical effect of bit C on bit A is similar to that of bit B on bit A" (Section 2.5), here exact for the
energies. The code does not use the symmetry; `landscape.py` checks that every mirror pair of shapes and
transition states has equal energy. The symmetry holds for the unloaded energy, not for the forces of a
push: the rigid rotation is removed by holding the coupler triangle D, which is next to B and not to C.
Pushing B or C from rest gives F_max 15.35 and 15.87 N and F_min −19.18 and −17.67 N, with the same barrier,
152.29 mJ. This comes from the paper's model, not from a code error.

### The rolling-ball picture, computed

The energy minimised over all unknowns except u_A and u_B, with C kept open or closed, is the computed
counterpart of the paper's Fig. 2. Its valleys are the stable shapes, its passes the transition states;
the steepest-descent paths (red) and the paper's loading routes (A blue, B green; A then B solid, B then A
dashed) are drawn on it. With C open, the valley from 00 leads only to 01 and on to 11; along u*_A the
energy rises with no basin at 10, so a push on A first has nowhere to stay. With C closed, the valleys
form a ring around a high plateau, with four basins and four passes: the closed loop of the paper's
Fig. 10(b). (Hatched: points where C does not stay in its state, 35 of 550 with C closed.)

![Relaxed energy over (u*_A, u*_B) with C open and closed](landscape.png)

### Where a shape disappears: the loaded landscape

Under a constant force F on the pushed bit, the stationary points of U − F u_i are the points of the
load path where the reaction equals F. Their energies give the barrier out of the start shape and back out
of the pushed-closed shape as functions of F. Each barrier falls to zero at a limit point of the force,
where a shape meets a transition state and disappears. At zero force the barriers equal those of the
network (for example 0.103e-3 back out of 01 and 0.021e-3 back out of 11 with C open).

![Barriers against the force on the pushed bit](loaded.png)

- **C open, push A first:** the pushed-closed shape exists only for F_A above 2.77 N (F_min of the path).
  Released, it disappears and the structure returns to 00. This is why 10 is missing with C open.
- **C open, push A after B, or C closed, push A first:** the pushed-closed shape survives down to
  F_A = −4.80 N, so it stays at zero load (01→11 and 00→10, with a small barrier back, 0.021e-3).
- The order matters with C open because the route 00 → 10 has no stable end: a push on A first is
  undone when it is released. With C closed the network is a square, every push has a stable end, and
  both routes reach 11.

### One control: the hinge stiffness λ

Following the shapes and transition states with C open as k_bit is scaled by λ (the paper's Section 2.6):
the shape 10 exists only for λ below a fold at 0.502, and the shape 11 only below a fold at 1.850.
Between the two folds the C-open network is 00-01-11 without 10, and the order matters; at λ = 0.3 both
orders end in 11 (through 10 or 01) and at λ = 2.2 both end in 01. The paper's bounds are where H = 0
(Eq. 16). In this model H = 0 is a fold where a stable shape meets its transition state in the unloaded
landscape: H = 0 means that the smallest force on the load path is zero. The folds are at 0.502 and 1.850
(paper 0.53 and 1.92). The two computations here, folds in λ and H = 0 by bisection in `scans.py`, agree to
three digits (0.502 and 0.5017; 1.850 and 1.8502).

![Stable shapes and transition states with C open against λ](lambda.png)

### The second transition with C closed depends on the contact penalty

The paper takes ζ = 10² to represent hard contact ("a sufficiently large parameter used to represent the hard
normal contact behavior", after Eq. 13). With C closed and one more bit closed, the pin-jointed structure has
no zero mode (N0 = 0, Fig. D.1), so closing the third bit needs something stiff to give. With ζ = 10², the
outer edges of the closed bits rotate past contact: by 31° (bit C) and 25° (bit A) at the transition state
10→11, and by 22° (bits B and C) at 01→11. At these transition states 77 % and 86 % of the energy above the
start is contact penalty. The final shape 11 itself sits 6.5-9° past contact. The first transitions (from 00)
have at most 6 mJ of contact energy at their saddles.

| ζ | U*_00→10 + U*_10→11 | U*_00→01 + U*_01→11 | final states with C closed |
|---|---|---|---|
| 10 | 0.94e-3 | 0.85e-3 | 11, 11 |
| 10² (printed) | 3.16e-3 | 2.21e-3 | 11, 11 |
| 10³ | 15.3e-3 | 10.1e-3 | 11, 11 |
| 10⁴ | 27.2e-3 | 19.6e-3 | 11, 11 |

(`run.py --set zeta=VALUE`.) The final states do not change from ζ = 10 to 10⁴. From 10² to 10³ the first
transitions change by at most 2.3 % (73.3 to 74.5 mJ for A next to one closed bit, 237.7 to 243.2 mJ for B
with C closed, 152.3 mJ unchanged for B from rest); the second transitions grow 5.1 and 5.9 times (1156 to
5882 mJ, 623 to 3703 mJ). So the condition under which ζ = 10² stands for hard contact, results unchanged when
ζ is raised, holds for the final states and the first transitions, and does not hold for the second
transitions or the summed barriers. The printed barriers therefore belong to ζ = 10², not to hard contact.
This is a model assumption whose stated condition is not met for these quantities, not an error. (Lowering
ζ to 10 changes the first transitions with C closed by up to 12 %, because C's own contact softens. With
ζ = 10⁴ the hinges stretch instead: in the shape 11 three quarters of the energy is hinge stretching. The
hinge penalty η, which the paper ties to the stretching stiffness of the hinges, matters less: η/10 gives
1.93e-3 and 1.55e-3, 10 η gives 3.38e-3 and 2.31e-3.)

## Methods side by side (`methods.py`)

Three transitions, with the saddle crossed by the paper's load path as the reference. (The reset of C from 00
crosses the mirror image of the 00→01 transition state, with the same energy, and is not repeated.) One
counting wrapper counts energy, gradient and Hessian evaluations for every method. A Hessian is counted as
5 gradient-equivalents, its measured cost here (130 µs against 27 µs; 15 if it were built from finite
differences). Wall times are for one core of a shared machine. `results/methods.json` and
`results/methods_extra.json` have every run; `methods.py --table` prints the full table.

| Case | Method and settings | Success | Gradient-equivalents per run | Wall time | Why it stopped |
|---|---|---|---|---|---|
| all shapes | L-BFGS from random starts in a box, then Newton | 120 of 120 starts; all 7 shapes in each of 3 seeds | 1239 per start | 0.23 s | - |
| all shapes | trust-region Newton (exact Hessian) from the same starts, then Newton | 120 of 120; all 7 shapes in each seed | 147 per start (23 gradients, 25 Hessians) | 0.04 s | - |
| 00→01, 01→11, 10→11 | load path: continuation in the pushed bit's displacement to the zero of the force, then Newton | 3 of 3 | 7242, 4926, 9342 (1207, 821, 1557 gradients and as many Hessians) | 0.4-0.5 s | reached the saddle; it finds only the saddle on that path |
| 00→01 (barriers 152 / 40 mJ) | binary-image search, α = 10, shrink factor f = 0.5 / 0.2 / 0.05, from the shapes | ended in a minimum / saddle / saddle | 102k / 286k / 1.0M | 15 / 42 / 148 s | at f = 0.5 an image slid over the ridge |
| 00→01 | the same, f = 0.2, from perturbed starts (2 seeds) | 2 of 2 | 289k | 43 s | - |
| 01→11 (barriers 73 / 8 mJ) | binary-image search, α = 10, f = 0.5 / 0.2 / 0.05 | minimum / minimum / saddle | 299k / 649k / 772k | 44 / 94 / 114 s | the image in the shallow well slid over the ridge (the known case of very unequal wells) |
| 01→11 | the same, f = 0.2, perturbed starts (2 seeds) | 0 of 2 | 618k-706k | 95 s | as above |
| 10→11 (barriers 1156 / 906 mJ) | binary-image search, α = 10, f = 0.5 / 0.2 / 0.05 | minimum / saddle / saddle | 103k / 65k / 237k | 15 / 10 / 37 s | at f = 0.5 an image slid over |
| 10→11 | the same, f = 0.2, perturbed starts (2 seeds) | 2 of 2 | 65k | 10 s | - |
| each case | elastic band, 11 images, k = 1, unscaled (mm, rad), FIRE step 0.05 (default), absolute force tolerance 1e-6, climbing image from a largest force of 1e-2 | 0 of 3 | 180k (20000 iterations) | 26 s | the step is above the stability limit 2/√λ_max (λ_max = 1.6-1.7e6): the band runs away; the climbing image never switched on |
| each case | the same, FIRE step 1/√λ_max ≈ 8e-4, straight start (2 seeds) | band 0 of 6; Newton from its top image 4 of 6 | 180k | 26 s | not converged in 20000 iterations (largest force 0.4-36, so the climbing image never switched on); the soft modes, eigenvalues near 1, relax slowly at this step |
| each case | the same, started through the known saddle | band 0 of 3; Newton 2 of 3 | 180k | 26 s | as above (largest force 0.15-13) |
| each case | elastic band in coordinates scaled by the Hessian at the first shape (z = C(x − x_a), H = CᵀC), FIRE step 1/√λ_max of the scaled Hessian, force tolerances 1e-3 and 0.05 (climbing image) of the largest starting force | 3 of 3; Newton reaches the saddle in 3 of 3 | 46k, 19k, 49k | 3-8 s | converged in 2100-5400 iterations, climbing image on |
| every result | Newton refinement and Hessian index | | 3-4 gradients, 2-3 Hessians from a good start | milliseconds | does not converge from three of the unscaled band results |

- **Stiffness and units decide.** The hinge penalty makes the Hessian span 0.93 to 1.3e6 at rest, and the
  unknowns mix mm and rad. Methods that use the Hessian (continuation, Newton, trust-region minimisation) are
  not affected. The elastic band with an absolute tolerance, unscaled coordinates and no preconditioner did
  not converge in 20,000 iterations, and its climbing image never switched on. With the end-state Hessian as
  a fixed preconditioner and tolerances relative to the force scale, the same band converged in all three
  cases with 19k-49k gradient evaluations.
- **The paper's own load path is the cheapest way to these transition states** (5k-9k gradient-equivalents),
  because the controlled displacement passes the saddle (see above). It finds only that saddle.
- **The binary-image search** was run with its default energy weight α = 10, varying only f. f = 0.05
  reached the saddle in all three cases, f = 0.5 in none. Distances in it also mix mm and rad.
- **Not tried here:** a quasi-Newton optimiser on the band; the binary-image search with α raised (its
  documentation suggests this for the shallow-well failure) or in scaled coordinates; the string method; and
  single-ended searches, which would test that the network is complete without knowing the end shapes (the
  binary-image search needs both), for example the reset of C from 10.

## Differences from the paper and from the experiment

- **Summed barriers:** 3.16e-3 and 2.21e-3 against the printed 3.4e-3 and 2.4e-3: they differ by −7.1 % and
  −7.9 %; cause not known; reported without PASS or FAIL (see above). The ratio of the two, 1.428 against
  1.417, is within the rounding of the printed values (difference +0.8 %, tolerance 3.5 %).
- **λ bounds:** 0.502 and 1.850 against 0.53 and 1.92 (−5.3 %, −3.6 %, against tolerances of 0.94 % and
  0.26 %, the rounding of the printed values); within the l_A range allowed by the printed ratio 0.87, not by
  the printed 19.5 mm.
- **Energies:** the coupler maxima of Fig. 8 are 4-8 % above ours, and the colours of Fig. 7 slightly more
  negative, in the same direction as the summed barriers.
- **No authors' code** was available ("data will be made available on request").
- **Experiment (Fig. 12).** The paper compares only the order of the two summed energies ("an inequality
  consistent with the prediction of the computational model", Section 3.1). In numbers:
  - Summed barriers: measured 516.5 and 481.8 mJ, against 1229 and 861 mJ in this model (ratios 0.42 and
    0.56) and against the paper's printed model values, 3.4e-3 and 2.4e-3 of U0 = 1323 and 934 mJ (ratios 0.39
    and 0.52).
  - First transitions (C closed): measured 98.9 mJ (00→10) and 212.8 mJ (00→01), against 73.3 and 237.7 mJ;
    the test is 35 % higher and 10 % lower.
  - Second transitions (C closed): measured 417.6 mJ (10→11) and 269.0 mJ (01→11), against 1156 and 623 mJ.
  - Peak forces: with C open, the measured F_A,max = 15.4 N and F_A,min = 6.2 N are 2.25 times the model's
    6.83 and 2.77 N (their ratio, 6.2/15.4 = 0.403 measured and H = 0.405 here, differs by +0.6 %, within the
    1.1 % that the rounding of the two printed forces allows); after B, 20.6 against 10.27 N; on B about 28 against
    15.35 N. With C closed, the second pushes peak at about 97 and 74 N, against 109 and 74 N (within 12 %);
    the first pushes at about 21 and 37 N, against 10.3 and 22.5 N.
  - Travel to zero force of the second pushes: about 7.7 and 6 mm of indenter travel in the test
    (Fig. 12(c, d), read by eye), against 15.4 and 11.9 mm of midpoint travel in the model. So the ratio of
    the second-transition barriers comes from the travel, and the two travels are not the same measure.

## Files

| File | Content |
|---|---|
| `model.py` | the energy (JAX), the vertex rebuild from rigid motions, the zero-mode count |
| `run.py` | the paper's Algorithm 1 and the checks against the paper; `results/run_a.json` (`run_a_<parameter>.json` with `--set`) |
| `scans.py` | the thresholds of Figs. 6, 7, 9 and C.1 and the sensitivity to l_A; `results/scans.json` |
| `landscape.py` | shapes, transition states, paths, maps, loaded landscape, λ; `results/landscape.json` and the figures |
| `methods.py` | survey methods side by side; `results/methods.json` and (with `--extra`) `results/methods_extra.json` |
| `expected.toml` | the paper's values, their tolerances and sources |
| `SETUP.md` | the setup check against the paper |

## What to take away

- **The paper's barriers are transition-state barriers** because the controlled displacement carries the
  structure over the saddle continuously.
- **The controlling bit changes the network**: three shapes in a line (00-01-11) with C open, four in a
  square with C closed. A push that has no stable end (A first with C open) is undone on release.
- **A design threshold is a fold of the unloaded landscape**: in this model, H = 0 in the paper's design maps
  is where a stable shape and its transition state merge.
- **Penalties are model assumptions with conditions**: ζ = 10² stands for hard contact for the final states
  and the first transitions, but the barriers that need the closed bits to deform depend on ζ.
