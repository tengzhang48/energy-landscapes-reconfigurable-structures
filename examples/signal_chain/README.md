# Signal chain: why a front runs through a lossy chain, and why it stops at a soft-stiff junction

A printed rubber chain carries a mechanical signal. Each unit is a pair of tilted beams holding a small mass, with
two stable shapes; one of them stores extra elastic energy. With every unit in that shape, a push at one end makes
the units switch one after another, and the switching front runs at constant speed although rubber damps ordinary
vibrations within a few units. A junction from soft to stiff springs lets the front pass in one direction only.
Raney et al. explain speed, width and the diode with an "energy barrier": the on-site barrier of one unit and an
estimate E_tot for the whole pulse (their Eq. 4). They compute no transition states or paths. This example computes
the landscape of the chain: the stable states with a front, the transition states (Hessian index 1) and the paths,
and asks what holds a front, what it costs to start one, and what stops it at the junction.

Source: J. R. Raney, N. Nadkarni, C. Daraio, D. M. Kochmann, J. A. Lewis, K. Bertoldi, *Proc. Natl. Acad. Sci. USA*
113, 9722 (2016), doi:10.1073/pnas.1604838113, Eq. 3, Figs. 1-4 and the Supporting Information (SI).

```bash
python examples/signal_chain/verify_beam.py        # the beam elements against closed forms (10 s)
python examples/signal_chain/run.py --plot         # the published result, with checks (about 2.5 min)
python examples/signal_chain/landscape.py --plot   # the landscape, with checks (about 6 min)
python examples/signal_chain/methods.py            # survey methods side by side (about 45 min)
python examples/signal_chain/diode_energy.py       # the energy a front brings to the junction, for decreasing damping (10 s)
python examples/signal_chain/chain_length.py       # why the 2100 N/m fronts are run in 300 units (20 s)
python examples/signal_chain/run.py --set k=10     # one parameter changed (DEMO.md)
python examples/signal_chain/beam_inputs.py --report   # the inputs the paper does not give, estimated (Step 5)
python examples/signal_chain/figures.py            # setup.png and snapshots.png from stored states (3 s; --compute: 12 s more)
```

Times are for one core of a shared machine (`JAX_PLATFORMS=cpu`, one BLAS thread). [SETUP.md](SETUP.md) gives
every input with its page and the inputs the paper does not state. [DEMO.md](DEMO.md) is a one-page version for a
general reader.

![setup](setup.png)

*The problem as modelled: one unit at d = 17.5 mm drawn to scale from the beam model at the stated inputs (a), its
on-site potential from Fig. 3A, which the chain uses, beside the beam model's (b), the chain at t = 0 with unit 1 held
at x = 0 (c), and the diode (d). The rigid part between the two beams, d0 - 2L cos(theta0) = 5.48 mm, is drawn as the
mass; the mass's width is not modelled. A one-page summary of the setup: [SETUP_CARD.md](SETUP_CARD.md).*

![snapshots](snapshots.png)

*Computed states. Top: the three equilibria of one unit from the beam model (stated inputs, d = 17.5 mm). Middle and
bottom: the uniform chain (k = 80 N/m) and the diode with the potential read from Fig. 3A at d = 17.5 mm, m = 0.419 g
and gamma = 0.08 N s/m, at the times shown; the same states are marked on the energy curves at the right (for the
diode, the curve of demo.png at each snapshot's front position).*

## Model

- **Chain (Eq. 3, p. 9724):** m x_i'' − k (x_{i+1} − 2x_i + x_{i−1}) + γ x_i' + V'(x_i) = 0, with m = 0.419 g,
  γ = 0.08 N s/m (the authors' fitted value, used as given), k = 80 or 2100 N/m, free ends. The static energy is
  E = Σ V(x_i) + Σ (k_i/2)(x_{i+1} − x_i)². x_i is measured from the lower-energy state of a unit (x = 0); the
  higher-energy state is x^s0. Code: `chain.py` (JAX energy; central-difference Newmark integrator).
- **On-site potential V(x; d), two sources** (`potential.py`):
  - *the paper's V*: the curves of Fig. 3A (d = 17.0, 17.5, 18.0, 18.5 mm) read from the figure and fitted with an
    eighth-order polynomial as in the paper (`fig3a_potentials.json`). With this V the comparisons with the authors'
    simulations are like for like, within the reading of the figure.
  - *our beam V*: one tilted beam (L = 7 mm, L/t = 18, neo-Hookean, E = 1.8 MPa), clamped at both ends,
    precompressed by v0 = (19 mm − d)/2, then moved across under displacement control, as in SI p. 2 and Fig. S3A;
    corotational Euler-Bernoulli elements (`beam.py`); unit force fitted with a seventh-order polynomial. The beam
    depth is not stated; 5.4 mm (the printed thickness of the connector) is used, and V is proportional to it. The
    material law is one-dimensional with modulus E (plane stress), as the SI describes it; plane strain (4E/3, the
    usual assumption for a strip 14 times deeper than thick) is also run and raises V by 1.333.
- **Front coordinate** (`statics.py`): p = number of switched units, Σ (x^s0 − x_i)/x^s0. The lowest energy at fixed p,
  E_c(p), has dE_c/dp = λ (the Lagrange multiplier); where λ = 0 the constrained minimum is a stationary point of E: a
  minimum (a pinned front) where E_c has a minimum, an index-1 saddle where it has a maximum.

## Step 1: the beam model, checked (`verify_beam.py`)

| Quantity | Reference | Here | Difference | Tolerance and its reason |
|---|---|---|---|---|
| first buckling load of a clamped column, 40 and 80 elements extrapolated | 4π²EI/L² (closed form) | 2.79826e-5 N | +0.0082 % | 0.05 %: axial strain at buckling (1.6e-4) and the extrapolation remainder |
| second buckling load | 80.763 EI/L² (closed form) | 5.72503e-5 N | +0.0167 % | 0.05 %: as above |
| order of convergence of the buckling loads (20 to 40 elements) | 2 | 1.96 (both loads) | | limit 1.8 |
| cantilever tip deflection, PL²/EI = 1, 2, 5 | elastica (shooting, checked by collocation) | 0.301726, 0.493478, 0.713848 L | +0.0017 %, +0.0042 %, +0.0080 % | 0.2 %: discretisation |
| beam force against dV/dx along the path, d = 17.5 mm | central differences, step 1e-3 mm | | 4.6e-8 N | 1e-5 of the largest force |

The beam path is stable at every step (lowest Hessian eigenvalue positive) and bistable for every d from 16.7 to
19.0 mm. Linear and neo-Hookean stretching give V_b within 0.02 %; 40 and 80 elements within 0.16 %.

## Step 2: the published result (`run.py`)

Values "read" come from the paper's figures (SETUP.md, section 5). Like-for-like rows use the paper's V; their
tolerance is stated with its reason. All other rows are differences, without a verdict, with what is not the same.

**On-site potential: our beam model (depth 5.4 mm) against the paper (differences).** The shape agrees and the
energies are lower by a nearly constant factor:

| Quantity | Paper (read) | Our beam | Difference | Not the same |
|---|---|---|---|---|
| V_b, d = 17.0 / 17.5 / 18.0 / 18.5 mm (mJ) | 0.2176 / 0.1722 / 0.1268 / 0.0808 (Fig. 3A) | 0.0889 / 0.0709 / 0.0529 / 0.0347 | −59 % / −59 % / −58 % / −57 % | depth not stated (5.4 mm used); tilt read from Fig. S3A; v0(d) deduced |
| V(x^s0), same d (mJ) | 0.0981 / 0.082 / 0.0701 / 0.0554 (Fig. 3A) | 0.0380 / 0.0334 / 0.0283 / 0.0222 | −61 % / −59 % / −60 % / −60 % | as above |
| position of the barrier top (mm) | 3.54 / 3.46 / 2.94 / 2.38 (Fig. 3A) | 3.82 / 3.47 / 3.05 / 2.53 | +0.28 / +0.01 / +0.11 / +0.15 | tilt read, v0(d) deduced (positions do not depend on the depth) |
| position of x^s0 (mm) | 6.52 / 5.95 / 5.1 / 3.97 (Fig. 3A) | 6.85 / 6.15 / 5.30 / 4.23 | +0.33 / +0.20 / +0.20 / +0.26 | as above |
| largest force, d = 17.5 mm (N) | 0.0904 at 0.32 mm (Fig. S3B) | 0.0372 at 0.22 mm | −59 % | depth; tilt; v0(d) |
| smallest force, d = 17.5 mm (N) | −0.0618 at 5.36 mm (Fig. S3B) | −0.0259 at 5.50 mm | −58 % | as above |
| unstable zero of the force, d = 17.5 mm (mm) | 3.43 (Fig. S3B) | 3.468 | +0.04 | tilt, v0(d) |

The ratio paper/ours is 2.33-2.58 at every d, so the difference behaves as a force scale (the depth, or E t³); the
depth that would close it, about 13 mm, is not used. A tilt of 14 or 16° changes V(x^s0) by 8 %. In plane strain
(4E/3) the same quantities read 0.1185 / 0.0945 / 0.0705 / 0.0463 mJ (V_b) and 0.0506 / 0.0446 / 0.0377 / 0.0297 mJ
(V(x^s0)): the remaining factor to the paper is 1.75-1.94 instead of 2.33-2.58. An independent beam model (a
rotation-free discrete elastica, in the review of this example) gives our curve to 0.2 %, so the factor is not a code
error. Fig. S3A, from which the tilt is read, draws the second equilibrium at a travel of 5.43 mm (an independent
reading: 5.44 mm), where the fit of Fig. S3B for the same d crosses zero at 6.06 mm (6.00 mm) and our beam at
6.15 mm.

**Front speed (units per second; the paper gives m/s only for experiments and maps).**

| Quantity | Paper value and source | Here | Difference | Tolerance and its reason, or what differs |
|---|---|---|---|---|
| paper's V, d = 17.5 mm, k = 80 N/m | 142.4 units/s, Fig. S4B (read, simulation; an independent reading 141.9) | 125.0 | −12.2 % | 9.7 %, the sum of: γ printed with one digit, 0.075-0.085 N s/m (132.4 and 118.4 units/s, 5.9 %), V × 1.03 (1.1 %), x × 1.03 (2.2 %), slope read (0.5 %). **FAIL**, cause not established |
| paper's V at 18.5 mm, k = 80 N/m | 364.6 units/s, Fig. 2E (read, simulation at 18.6 mm; an independent reading 368-372) | 181.7 | −50 % | difference, unexplained: the 0.1 mm step from 18.5 to 18.6 mm raises the speed of the beam V by 7.3 % (113.9 to 122.2 units/s) |
| paper's V, d = 17.5 mm, k = 80 N/m, in m/s | about 1.9 m/s, SI p. 1 (experiment) | 1.55 m/s | −18 % | difference: experiment; unit spacing 12.4 mm read from Fig. 1A |
| paper's V at 18.5 mm, k = 80 N/m, in m/s | 3.4 ± 0.1 m/s, p. 9724 (experiment, 18.6 mm) | 2.25 m/s | −34 % | difference: experiment; d; spacing read |
| paper's V at 18.5 mm, k = 2100 N/m, in m/s | about 18 m/s, SI p. 1 (experiment, 18.6 mm) | 12.0 m/s | −33 % | difference: experiment; d; spacing read; 300 units; the slope of Fig. S8A itself is 618 units/s (7.7 m/s) |
| paper's V, d = 17.5 mm, k = 2100 N/m, in m/s | 16.6 m/s (printed d axis) or 15.6 m/s (mirrored axis), Fig. 3B (read) | 8.32 m/s | −50 % or −47 % | difference: spacing not stated; the chain length behind Fig. 3B is not stated (300 units here) |
| our beam V, d = 17.5 / 18.6 mm, k = 80 N/m | as above | 75.6 / 122.2 units/s | | difference: our V is 2.4 times weaker |

The speed check fails and its cause is not established. Ruled out here: the time step (2 and 1 us agree to nine
digits), the chain length (50 and 100 units agree), the mass (0.30 and 0.60 g give 126.9 and 122.2 units/s) and the
reading of V (above). Ruled out in the review of this example: the integrator (an independent DOP853 run gives 124.99
units/s), the mass of the copper piece, 0.47 g (124.2), the paper's other depiction of V at 17.5 mm, the fit of
Fig. S3B integrated (119.2, slower), and releasing the first unit instead of holding it (no front). The 2100 N/m
fronts are run in 300 units: in 50 units they are not steady (`chain_length.py`: E/v misses ΔV/(2γ) by 142 %).
What depends on the speed: every speed, width and energy of motion below, including the energy that reaches the
diode's junction. What does not: the static landscape (stable states, transition states, barriers, k_c).

The model's speed rises less with d than the authors' simulated speeds do: ×1.45 from 17.5 to 18.5 mm (125.0 to
181.7 units/s), against ×2.56 from Fig. S4B to Fig. 2E (17.5 to 18.6 mm, read) and ×1.85 in the experiments
(Figs. S4A and 2A, read). The gap at 18.6 mm (−50 %) stays unexplained.

**Pulse width (units between 10 % and 90 % of the transition, averaged over time).**

| Quantity | Paper value and source | Here | Difference | Tolerance and its reason, or what differs |
|---|---|---|---|---|
| paper's V, d = 17.5 mm, k = 80 N/m | 3.38, Fig. 3C (read) | 3.19 (the count is 3 or 4 at any time) | −0.19 | 1.3: k = 80 N/m lies on the boundary of two cells (2.10 and 4.12). PASS |
| paper's V, d = 17.5 mm, k = 2100 N/m, 300 units | 16.39 (our reading) or 16.79 (an independent reading), Fig. 3C | 16.97 (the count is 16 or 17 at any time) | +0.58 or +0.18 | difference: the chain length behind Fig. 3C is not stated; the two readings of the cell differ by 0.40 |
| paper's V at 18.5 mm, k = 80 N/m | about 4, p. 9724 (experiment) | 3.31 | −0.69 | difference: experiment |
| paper's V at 18.5 mm, k = 2100 N/m | about 25, SI p. 2 (experiment) | 17.6 | −7.4 | difference: experiment |

**E_tot of Eq. 4 with the paper's V.**

| Quantity | Paper value and source | Here | Difference | Tolerance and its reason, or what differs |
|---|---|---|---|---|
| N = 4, the width the text pairs with the value (soft part of the diode) | 0.2-0.3 mJ, p. 9726 | 0.204 mJ | within the range | the printed range. PASS |
| N = 3, our simulated width (3.19) | 0.2-0.3 mJ, p. 9726 | 0.169 mJ | −0.031 below the range | difference: Eq. 4 takes N from the simulated width, the text pairs the value with about 4 |
| N = 20 (stiff part) | 1 mJ, p. 9726 | 0.735 mJ | −27 % | 0.5 mJ: one printed digit. PASS |

**Fig. 3D read at two d axes (E_tot, mJ).** Read at the printed d axis, Fig. 3D disagrees with Eq. 4 computed from
the paper's own V and widths; read at the mirrored axis (the row printed as 35.5 mm − d), it agrees within 0.04 mJ.
Readings: colour against the calibrated colour bar; an independent reading of the 17.5 mm row gives 0.13 and 0.36 mJ
(ours 0.11 and 0.36). A reversed d axis is a possibility that the paper by itself cannot decide.

| d (mm) | Eq. 4, N = 3 / N = 17 | Fig. 3D, printed axis | Difference | Fig. 3D, mirrored axis | Difference |
|---|---|---|---|---|---|
| 17.0 | 0.252 / 1.016 | 0.03 / 0.05 | +0.22 / +0.97 | 0.26 / 1.05 | −0.01 / −0.03 |
| 17.5 | 0.169 / 0.636 | 0.11 / 0.36 | +0.06 / +0.28 | 0.20 / 0.66 | −0.03 / −0.02 |
| 18.0 | 0.107 / 0.372 | 0.20 / 0.66 | −0.09 / −0.29 | 0.11 / 0.36 | −0.00 / +0.01 |
| 18.5 | 0.035 / 0.068 | 0.26 / 1.05 | −0.22 / −0.98 | 0.03 / 0.05 | +0.01 / +0.02 |

| Statement of the text (p. 9725-9726) | Printed axis | Mirrored axis |
|---|---|---|
| diode at d = 17.5 mm: "E_tot = 0.2-0.3 mJ" (soft), "E_tot = 1 mJ" (stiff) | 0.11, 0.36: disagrees | 0.20, 0.66: agrees within the printed digits |
| OR gate, d_out = 18.6 mm: output barrier "less than 0.1 mJ" | 0.28: disagrees | 0.02: agrees |
| AND gate, d_out = 16.7 mm: "the energy barrier is sufficiently high" (higher than for the OR gate) | −0.01: disagrees | 0.30: agrees |
| E_tot grows with the barrier of a unit (largest at small d, Fig. 3A) | falls with it: disagrees | grows: agrees |

**Fig. 3B read at two d axes (speed at k = 80 N/m, m/s; ours with the unit spacing 12.4 mm read from Fig. 1A).**
k = 80 N/m lies on a cell boundary; the cell at 100 N/m reads 2.69, 1.97, 1.49, 1.49 m/s on the printed axis.

| d (mm) | Ours (units/s, m/s) | Fig. 3B, printed axis | Fig. 3B, mirrored axis |
|---|---|---|---|
| 17.0 | 109.2, 1.35 | 2.39 | 1.55 |
| 17.5 | 125.0, 1.55 | 1.67 | 1.55 |
| 18.0 | 139.5, 1.73 | 1.55 | 1.67 |
| 18.5 | 181.7, 2.25 | 1.55 | 2.39 |

| Statement or figure of the paper | Printed axis | Mirrored axis |
|---|---|---|
| Figs. S6 and S7 (measured speed rises with d); for the graded chain "at each location it matches the expected velocities from Fig. 3B" | speed falls with d: disagrees | rises: agrees |
| "the d values corresponding to high-energy barriers show lower velocity and width" (high barriers at small d) | disagrees | agrees |
| "The wave velocity is highly sensitive to changes in d when d is small but much less sensitive when d is large" | agrees (3.35 to 1.67 m/s from 16.6 to 17.5 mm, flat above 18 mm) | disagrees |
| our model (speed rises with d) | disagrees | agrees |

**Facts.** The diode behaves as in Fig. 4 with both potentials and with either choice of the interface spring:
started at the soft end the front stops with its partly switched units between unit 21 and unit 25, and the chain
comes to rest (kinetic energy below 2e-25 mJ after 1.5 s); started at the stiff end all 50 units switch. In every
run E/v equals ΔV/(2γ) (p. 9726) within 3e-6, and the paper's speed measure (the point of largest velocity) agrees
with the crossing times within 0.02 %.

## Step 3: the landscape (`landscape.py`)

![landscape](landscape.png)

**1. Is a front held in place in a uniform chain?** Only if the springs are very weak. Following a pinned front and
the saddle ahead of it from weak coupling (where every unit keeps its own barrier) as k grows, the two merge at
k_c. The bisection is to 0.1 %, but the reading of V moves k_c by about 10 %: at d = 17.5 mm, V read 3 % larger gives
15.1 N/m and x read 3 % larger 13.8 N/m (−5.7 %); in the review of this example, 3 uJ of noise on the read points gave
14.4-15.0 N/m and the potential of Fig. S3B 13.3 N/m.

| d (mm) | 17.0 | 17.5 | 18.0 | 18.5 |
|---|---|---|---|---|
| k_c, paper's V (N/m, about ±10 %) | 15.3 | 14.6 | 13.4 | 9.5 |

Our beam V: k_c = 6.4, 5.6, 4.2 and 2.0 N/m at d = 16.7, 17.5, 18.6 and 19.0 mm. The paper's k runs from 50 to
2500 N/m. So at every k of the paper and every d computed (17.0-18.5 mm with the paper's V, 16.7-19.0 mm with the
beam V; the paper's d range is 14.5-19.0 mm) the front has no static barrier: the energy falls monotonically as it
advances, by ΔV = 0.0849 mJ per unit (dE_c/dp between −0.0865 and −0.0826 mJ per unit at k = 80 N/m; panel b).
The dynamics agree: at k = 5, 10 and 14 N/m the front never starts; at 16 N/m it runs (27.9 units/s), at 20 and
40 N/m faster (44.9, 82.7 units/s). Below k_c, a front waits between neighbouring minima separated by a saddle (at
5 N/m: barrier 45.8 uJ, energy change −ΔV per unit to 3e-13, relative).

**2. What does E_tot measure?** It is not the barrier for the front to advance, which is zero. It is of the size of
the barrier to *start* a front at a free end and of the static energy of a front, and it grows with k as they do,
but it is 2 to 5 times smaller, and it grows less (by 3.6 from 80 to 2100 N/m, against 5.2 for the start barrier):

| d = 17.5 mm, paper's V | k = 80 N/m | k = 2100 N/m |
|---|---|---|
| barrier for the front to advance one unit | none (no stationary point) | none |
| E_tot, Eq. 4 (N = width) | 0.169 (N = 3), 0.204 (N = 4) mJ | 0.636 (N = 17), 0.735 (N = 20) mJ |
| barrier to start a front at a free end (index-1 saddle) | 0.416 mJ (2.1 units switched at the saddle) | 2.163 mJ (11 units) |
| static energy of a front (excess over the two uniform states) | 0.60 mJ | 3.16 mJ |

With our beam V (2.4 times weaker) the same rows read: none, 0.078 (N = 3) and 0.31 (N = 17) mJ, 0.295 and 1.52 mJ,
0.41 and 2.14 mJ.

The saddle for starting a front comes from the continuum profile (k/2) u'² = V(u) − V(x^s0) with zero slope at the
free end, sampled at the units and refined by Newton (the guess is within 0.1 % of the saddle). Releasing the first
unit at x = 0 does not start a front: that state lies on the unswitched side of this saddle, which is why the
first unit is held in the runs.

**3. The diode.** With the front coordinate across the junction (25 soft + 25 stiff units, d = 17.5 mm):

| Direction | Stationary states found | Barrier |
|---|---|---|
| soft to stiff (switched on the soft side) | a minimum with the front at 24.1 units (index 0: the frozen pulse) and a saddle at 35.0 units (index 1) | 1.437 mJ (1.450 mJ with a stiff interface spring); beam V 0.677 mJ |
| stiff to soft (switched on the stiff side) | none with the front within 10 units of the junction; 20 relaxations from fronts at 24-27 units with random perturbations all end fully switched | none |

Along the stiff-to-soft direction the front coordinate also crosses an index-1 saddle far from the junction, with
11.0 units switched at the stiff end (paper's V; 2.119 mJ above the unswitched chain) or 12.0 units (beam V;
1.076 mJ): the energy rises as the front forms at the stiff end and falls after it, so it is the saddle for starting
the front there, not a state at the junction.

The front energy is 2.56 mJ higher in the stiff part than in the soft part (3.16 against 0.60 mJ). A front coming
from the soft side must pay that difference while gaining ΔV per unit, so it meets a hill; coming from the stiff side
it releases it.

*Does the front bring enough energy to climb the hill?* What can carry it over is its total mechanical energy
H = E_static + K, which only falls (the held first unit does no work, the damping removes energy). So the number to
compare with the barrier is H − E_frozen when the front arrives, not the kinetic energy by itself (`diode_energy.py`; H
falls monotonically in every run, largest rise between samples 1e-13 mJ):

| γ (N s/m) | H − E_frozen with the front at p = 20 / 22 / 24 (mJ) | of which kinetic at p = 22 | Barrier | Largest p | Outcome |
|---|---|---|---|---|---|
| 0.08 (paper) | 0.331 / 0.162 / 0.010 | 0.028 | 1.437 | 24.24 | stops (p = 24.08) |
| 0.02 | 0.676 / 0.498 / 0.323 | 0.258 | 1.437 | 25.29 | stops |
| 0.005 | 1.783 / 1.654 / 1.514 | 0.884 | 1.437 | 25.48 | stops |
| 0.00125 | 2.474 / 2.433 / 2.386 | 1.291 | 1.437 | 25.49 | stops |
| 0.0003125 | 2.703 / 2.691 / 2.678 | 1.717 | 1.437 | 25.19 | stops |
| 0.000078 (the lower limit tried) | 2.764 / 2.761 / 2.757 | 1.794 | 1.437 | 26.01 | does not cross in 1.5 s |

At the paper's damping and at 0.02 N s/m the energy on arrival is below the barrier (0.16 and 0.50 mJ two units
before the valley, against 1.44 mJ), and the energy criterion explains the stop. From 0.005 N s/m down to the lowest
damping tried, the energy on arrival is above the barrier (1.5 to 2.8 mJ) and the front still stops; there the outcome
is decided by the dynamics, not by the energy budget. To cross, about 20 stiff units have to move together: the
unstable direction of the saddle lies entirely on the stiff units (90 % of it on 18 units), and between the frozen
front and the saddle 21 units move more than 1 mm. The arriving front is about 3 units wide and pushes the units at
the junction; at its closest approach it is at most 1.9 units past the valley (the saddle is 10.9 units past it), and
most of the energy above the frozen front is then in the motion and deformation of the soft part behind it, not in the
stiff part:

| γ (N s/m) | Energy above the frozen front at the largest p (mJ) | In units 1-20 (soft, behind the front) | In units 21-30 (junction) | In units 31-50 (stiff) |
|---|---|---|---|---|
| 0.02 | 0.238 | 0.051 | 0.155 | 0.031 |
| 0.005 | 0.836 | 0.571 | 0.187 | 0.079 |
| 0.00125 | 2.009 | 1.535 | 0.352 | 0.122 |
| 0.0003125 | 2.284 | 1.885 | 0.327 | 0.072 |
| 0.000078 | 2.297 | 1.435 | 0.555 | 0.306 |

(each unit carries its kinetic energy, its on-site energy and half of each spring to a neighbour, relative to the
frozen front). So the static landscape shows a barrier in one direction and none in the other; at the paper's damping
the front brings far less energy than the barrier; at much lower damping the energy is there but stays behind the
front, and the front still stops.

**Barriers in both directions** (paper's V; our beam V in brackets). Each transition state has Hessian index 1:

| Transition state | Barrier from the first state | Barrier from the second state |
|---|---|---|
| front advancing one unit, k = 5 N/m (front at 15 units, at 16 units) | 45.85 uJ (1.43) | 130.75 uJ (33.88) |
| start at a free end, k = 80 N/m (all unswitched, all switched) | 0.4164 mJ (0.2954) | 3.8123 mJ (1.5934) |
| junction, soft to stiff (frozen front, all switched) | 1.4369 mJ (0.6771) | 4.2985 mJ (1.9903) |

The first barrier falls to zero as k rises to k_c (panel a); k_c falls with d (table above); a stiff instead of a soft
spring at the junction raises the junction barrier from 1.4369 to 1.4498 mJ.

**4. Why the signal keeps going.** In the steady front each unit releases ΔV and dissipates, through γ, exactly that
amount: 0.0848965 against 0.0848965 mJ at k = 80 N/m (relative difference 7e-9) and at 2100 N/m (3e-8). Nothing
has to be climbed once the front exists; the speed sets itself so that dissipation equals release
(E/v = ΔV/(2γ)). That other motions die out in the rubber is the paper's measurement, not computed here: above 550 Hz
"all energy is essentially dissipated before traveling through only six bistable units" (SI p. 1, Fig. S2).

**What the paper says and what the calculation gives.** The paper: "when the energy barrier is high, each element
needs to absorb more energy to overcome the barrier, thereby causing a slower transition rate" (p. 9725), and E_tot
is "the total energy barrier required to initiate the pulse" (p. 9725); the pulse "is unable to continue propagating
when it reaches the stiff region ... where a wide pulse (~20 units) and high-energy barrier are encountered (E_tot = 1
mJ)" (p. 9726). The calculation: in the paper's range of k a front faces no barrier while it runs; a barrier exists
to start it (0.42 mJ at 80 N/m, 2.16 mJ at 2100 N/m, the same order as E_tot) and at the junction (1.44 mJ), and the
junction barrier exists in one direction only. At the paper's damping the front reaches the junction with less
energy than the barrier (0.16 against 1.44 mJ, two units before the valley); at much lower damping it brings more and
still stops, which the static picture does not explain. The paper's comparison of E_tot in the two parts points to the right
cause, the higher energy of a front in the stiff part (3.16 against 0.60 mJ). The barrier, 1.44 mJ, is of the size of
that difference less the energy released over the 11 units between the frozen front and the saddle
(2.56 − 0.92 = 1.63 mJ).

## Step 4: methods side by side (`methods.py`)

Three transition states, the paper's V at d = 17.5 mm: **P1** a pinned front advancing one unit (k = 5 N/m, 30 units;
at the paper's k there is no such transition state), **P2** the front entering the stiff part at the junction (the
diode, the paper's parameters), **P3** starting a front at a free end (k = 80 N/m, 40 units; two mirror-image
saddles). Methods, each with the same settings for every seed: BITSS, NEB with climbing image, the simplified string
method (counted in NumPy), Newton from the midpoint of the two minima, the front coordinate, and, for P3, the
repository's single-ended climb along the softest Hessian mode (`reconfig.jax.climb`, started from the unswitched
state displaced 0.05 mm along its softest mode) and NEB-CI started from step states. Every result is finished by the
same Newton refinement. Seeds 1-9 perturb the starting points by 0.05 mm. Wall times are for one core of a shared
machine; gradients are the cost measure. The climb's gradient count is its steps; the Hessian-vector products of its
mode refreshes (4-11 refreshes per run) run inside a compiled loop and are not counted.

Success criterion, the same for every method: after the common Newton refinement, largest |grad| below 1e-8 N, Hessian index 1, and energy within 1e-6 mJ of the reference transition state (or its mirror image). 'Path converged' is asked only of the band and string methods: the band or string met its own stopping test before the cap of 20,000 iterations. A gradient count marked 'cap' is the count at the cap, not a cost of convergence.

| Problem | Method | Transition state found | Path converged | Gradients (median, range) | Hessians (median) | Wall time per run (s, median) | Failures and causes |
|---|---|---|---|---|---|---|---|
| P1 front advance | BITSS | 10/10 | not a path method | 3508 (2931-3857) | 1 | 1.9 | none |
| P1 front advance | NEB-CI | 10/10 | 10/10 | 1370 (857-1469) | 1 | 0.6 | none |
| P1 front advance | String | 10/10 | 10/10 | 615 (588-669) | 3 | 0.1 | none |
| P1 front advance | Newton | 10/10 | not a path method | 5 (4-5) | 4 | 0.0 | none |
| P1 front advance | Front coordinate | 0/1 | not a path method | 132 (132-132) | 108 | 0.1 | 1 x no maximum between the minima |
| P2 junction | BITSS | 10/10 | not a path method | 6055 (5893-6413) | 1 | 3.1 | none |
| P2 junction | NEB-CI | 10/10 | 10/10 | 7165 (6348-7792) | 1 | 2.8 | none |
| P2 junction | String | 10/10 | 10/10 | 145572 (145316-145924) | 4 | 24.1 | none |
| P2 junction | Newton | 0/10 | not a path method | 124 (47-238) | 15 | 0.0 | 10 x Newton stalled (no step lowered the gradient) |
| P2 junction | Front coordinate | 1/1 | not a path method | 2841 (2841-2841) | 2136 | 2.4 | none |
| P3 start | BITSS | 1/10 | not a path method | 226510 (1041-248427) | 1 | 89.3 | 1 x transition state not found: ends at the symmetric state, every unit equal (index 10, 3.4961 mJ); 7 x transition state not found: ends in the all-switched minimum; 1 x transition state not found: ends at a nucleus inside the chain (index 1, 0.8327 mJ, twice the end barrier) |
| P3 start | NEB-CI | 8/10 | 2/10 | 380004 (3118-380005); 8 run(s) at the cap | 3 | 143.0 | 1 x transition state not found: ends at the symmetric state, every unit equal (index 10, 3.4961 mJ); 8 x path stopped at the cap (20,000 iterations); 1 x transition state not found: ends at a nucleus inside the chain (index 1, 0.8327 mJ, twice the end barrier) |
| P3 start | String | 9/10 | 1/10 | 380004 (23-380004); 9 run(s) at the cap | 4 | 61.7 | 1 x transition state not found: ends at the symmetric state, every unit equal (index 10, 3.4961 mJ); 9 x path stopped at the cap (20,000 iterations) |
| P3 start | Newton | 0/10 | not a path method | 5 (4-7) | 4 | 0.0 | 9 x transition state not found: ends at the symmetric state, every unit equal (index 10, 3.4961 mJ); 1 x transition state not found: ends at a saddle of index 9 (3.4697 mJ above the first minimum) |
| P3 start | Front coordinate | 0/1 | not a path method | 2420 (2420-2420) | 807 | 1.3 | 1 x no maximum between the minima |
| P3 start | NEB-CI, start from step states (variant) | 1/1 | 0/1 | 380004 (380004-380004); 1 run(s) at the cap | 3 | 158.8 | 1 x path stopped at the cap (20,000 iterations) |
| P3 start | Climb along the softest mode (single-ended) | 4/10 | not a path method | 435 (299-904) | 2 | 0.0 | 5 x transition state not found: ends at a nucleus inside the chain (index 1, 0.8327 mJ, twice the end barrier); 1 x transition state not found: ends at a nucleus inside the chain (index 1, 0.8326 mJ, twice the end barrier) |

- **P1:** every path method and Newton find the transition state on every seed, and the band and string converge.
  Newton from the midpoint of the two front states costs 5 gradients and 4 Hessians: in this weakly coupled chain the
  midpoint is already near the saddle. The front coordinate fails: at fixed p the lowest energy spreads the advance
  over 15-16 units instead of carrying one unit over its barrier, and along that branch the energy rises all the way
  to the next front position, so there is no maximum between the two minima.
- **P2:** BITSS and NEB-CI find it on every seed (6-7 thousand gradients). The explicit string needs 146 thousand,
  because its step is limited by the stiff springs while the path relaxes along soft directions. Newton from the
  midpoint never converges. The front coordinate works in one sweep, because here the transition is the front itself
  moving.
- **P3:** started on the straight line between the two uniform states (seed 0), BITSS, NEB-CI, string and Newton stay
  in the subspace where every unit has the same displacement and reach its saddle (index 10). With random
  perturbations, NEB-CI finds the transition state in 8 of 10 seeds and the string in 9 of 10, but in all of these
  runs the path itself did not converge: it stopped at the cap of 20,000 iterations (the string images still moved
  0.014-0.027 mm per step), and the transition state came from Newton refinement of the highest image. BITSS finds it
  in 1 of 10 (7 seeds collapse into the all-switched basin, one ends at a nucleus inside the chain). The single-ended
  climb finds it in 4 of 10 seeds with 300-900 gradients; the other 6 end at a nucleus inside the chain (units 22-30
  or 29-37, index 1, twice the end barrier), which is a transition state too, but not the one asked for. The cheapest
  route here is not a path method: the continuum profile refined by Newton (landscape.py) reaches the saddle with one
  Newton solve.

## Step 5: the inputs the paper does not give, estimated (`photo_estimates.py`, `beam_inputs.py`)

```bash
python examples/signal_chain/photo_estimates.py             # readings of the photographs and the estimates (1 s)
python examples/signal_chain/beam_inputs.py --sensitivity   # one input at a time (about 3 min)
python examples/signal_chain/beam_inputs.py --range         # the beam V at the corners of the estimated ranges (about 5 min)
python examples/signal_chain/beam_inputs.py --implied       # the thickness calibrated on Fig. 3A (about 2 min)
python examples/signal_chain/beam_inputs.py --chain         # the chain at the ends of the t range and at the calibrated t (about 4 min)
python examples/signal_chain/beam_inputs.py --report        # the tables and difference lines of this step
```

The beam V at the stated inputs is 2.4 times weaker than Fig. 3A. The inputs behind it that the paper does not give
are estimated from the paper's own text and photographs; SETUP.md, section 6, gives the evidence, the pixel
readings and the reason for each range. Every comparison in this step uses estimated or calibrated inputs, so it is
a difference (no PASS or FAIL).

| Input | Low | Best | High | Main evidence |
|---|---|---|---|---|
| beam thickness t | 0.389 mm | none | 0.69 mm | design L/t = 18 (p. 9723); Fig. 1D: apparent widths 0.69-0.99 mm, an upper bound |
| depth b | 5.17 mm | 5.4 mm | 5.4 mm | copper cylinder length (SI p. 1); connector thickness (p. 9723) |
| tilt theta0 | 14 deg | 15.0 deg | 16 deg | Fig. S3A drawing |
| length L | 6.3 mm | 7.0 mm | 7.3 mm | stated 7 mm; slender parts in Fig. 1D 6.25-7.27 mm |
| undeformed d0 | 18.8 mm | 19.0 mm | 19.2 mm | stated (SI p. 2); +-0.2 mm for the printing |
| plane stress or strain | stress | strain | strain | depth 7.5-13.9 times the thickness |
| unit spacing a | 11.9 mm | 12.2 mm | 13.35 mm | Fig. 1A (k = 80 N/m chain); Fig. 1D |

**The photograph does not fix the thickness.** At 16.34 px/mm the design thickness (0.389 mm) is 6.4 px and the
blur (10-90 % rise of a straight edge) is 4.9 px = 0.30 mm; the beams appear 0.69-0.99 mm wide at half maximum. A
top view through 5.4 mm of translucent depth widens the image by any lean of the wall (4 deg adds 0.38 mm) and by the
lighting, so the apparent width is an upper bound, and the design value is the lower end. Twice the distance from
the brightness ridge to the half-maximum point of the sharper side, 0.465-0.619 mm, is a reading, not an estimate:
it would be the width of the top face only if the ridge were the centre line of that face. Inside 0.389-0.69 mm the
photograph decides nothing.

**The potential over the ranges.** The corners of the ranges (each energy extreme, every input at the end that
lowers or raises V; the position extremes, theta0, L and d0 together, at both ends of t; the ends of t with the rest
stated) against the paper's values:

| d (mm) | Quantity | Paper (source) | Ours over the range | Paper's value |
|---|---|---|---|---|
| 17.0 | V_b, V_s0 (mJ) | 0.2176, 0.0981 (Fig. 3A, read) | 0.0700-0.8446, 0.0301-0.3664 | inside, inside |
| 17.0 | x_b, x_s0 (mm) | 3.54, 6.52 | 3.34-4.11, 5.98-7.36 | inside, inside |
| 17.5 | V_b, V_s0 (mJ) | 0.1722, 0.0820 (Fig. 3A, read) | 0.0543-0.6739, 0.0261-0.3243 | inside, inside |
| 17.5 | x_b, x_s0 (mm) | 3.46, 5.95 | 2.98-3.78, 5.23-6.69 | inside, inside |
| 18.0 | V_b, V_s0 (mJ) | 0.1268, 0.0701 (Fig. 3A, read) | 0.0386-0.5042, 0.0215-0.2776 | inside, inside |
| 18.0 | x_b, x_s0 (mm) | 2.94, 5.10 | 2.54-3.39, 4.29-5.90 | inside, inside |
| 18.5 | V_b, V_s0 (mJ) | 0.0808, 0.0554 (Fig. 3A, read) | 0.0226-0.3339, 0.0158-0.2232 | inside, inside |
| 18.5 | x_b, x_s0 (mm) | 2.38, 3.97 | 1.97-2.92, 2.95-4.94 | inside, inside |
| 17.5 | F_max, F_min (N) | 0.0904, -0.0618 (Fig. S3B, numerical, read) | 0.0300-0.3627, -0.2506 to -0.0205 | inside, inside |
| 17.5 | x_b, x_s0 (mm) | 3.43, 6.06 (Fig. S3B) | 2.98-3.78, 5.23-6.69 | inside, inside |

The range in V is wide because of the thickness (V grows about as t^2.9, and t is known only to 0.389-0.69 mm).

**One stiffness scale separates the two potentials.** The ratio of the paper's potential to the beam model's
hardly depends on d: at a thickness near 0.5 mm it is the same at the four d within 0.7-2.5 % for the barrier and
within about 5 % for the higher stable state (table below); at the design thickness it drifts by 5 % (2.45 at 17.0
mm to 2.33 at 18.5 mm, because the exponent of t is 2.93 at 17.5 mm and 2.85 at 18.5 mm). Inputs that only scale the
stiffness, the thickness, the depth, the modulus and plane stress or strain, therefore cannot be told apart by the
potential.

**The implied thickness (calibrated on Fig. 3A).** The one thickness at which the beam model, every other input at
its stated value, gives the barrier of Fig. 3A at d = 17.5 mm (0.1722 mJ) is **0.528 mm in plane stress** (1.36 L/18)
and **0.478 mm in plane strain** (1.23 L/18). Both lie inside the range the photograph allows; the photograph neither
confirms nor excludes them. With this one calibrated number, the rest is a comparison of shape (the barrier at 17.5
mm is not compared, it is the calibration):

| d (mm) | Quantity | Fig. 3A (read) | Plane stress, t = 0.528 mm (calibrated on Fig. 3A) | Plane strain, t = 0.478 mm (calibrated on Fig. 3A) |
|---|---|---|---|---|
| 17.0 | V_b (mJ) | 0.2176 | 0.2175 (−0.1 %) | 0.2169 (−0.3 %) |
| 18.0 | V_b (mJ) | 0.1268 | 0.1270 (+0.1 %) | 0.1276 (+0.6 %) |
| 18.5 | V_b (mJ) | 0.0808 | 0.0813 (+0.6 %) | 0.0826 (+2.2 %) |
| 17.0 / 17.5 / 18.0 / 18.5 | V_s0 (mJ) | 0.0981 / 0.0820 / 0.0701 / 0.0554 | 0.0945 / 0.0830 / 0.0701 / 0.0547 (−3.7 to +1.2 %) | 0.0936 / 0.0823 / 0.0695 / 0.0544 (−4.6 to +0.3 %) |
| 17.0 / 17.5 / 18.0 / 18.5 | x_b (mm) | 3.54 / 3.46 / 2.94 / 2.38 | 3.81 / 3.45 / 3.04 / 2.52 (−0.01 to +0.27) | 3.81 / 3.46 / 3.04 / 2.52 (0.00 to +0.27) |
| 17.0 / 17.5 / 18.0 / 18.5 | x_s0 (mm) | 6.52 / 5.95 / 5.10 / 3.97 | 6.81 / 6.10 / 5.24 / 4.15 (+0.14 to +0.29) | 6.83 / 6.12 / 5.26 / 4.18 (+0.16 to +0.31) |
| 17.5 | F_max, F_min (N), Fig. S3B numerical | 0.0904, −0.0618 | 0.0912, −0.0626 (+0.9 %, 1.3 % deeper) | 0.0909, −0.0629 (+0.5 %, 1.7 % deeper) |

The two calibrations differ from each other by at most 1.6 % in V_b and 1 % in V_s0, within the reading of Fig. 3A.
Two readings remain possible, and the paper cannot decide between them. If the authors' model used a beam about 0.5
mm thick (as printed beams may be), the thickness accounts for the whole factor. If it used t = L/18 = 0.389 mm, as the
paper describes its model (pp. 9723-9724), every other input at the end of its range that raises V (L 6.3 mm, d0
19.2 mm, theta0 16 deg, depth 5.4 mm, plane strain) gives V_b = 0.1297 mJ at 17.5 mm, 25 % below Fig. 3A (14-27 %
below at the four d): then no estimated input accounts for the factor.

**The chain with the beam V** (d = 17.5 mm; `beam_inputs.py --chain`).

| Quantity | Paper's V (Fig. 3A) | Stated inputs (t 0.389 mm, plane stress) | Implied t, plane stress, 0.528 mm (calibrated on Fig. 3A) | Implied t, plane strain, 0.478 mm (calibrated on Fig. 3A) | t = 0.389 mm, plane strain | t = 0.69 mm, plane strain |
|---|---|---|---|---|---|---|
| k_c (N/m) | 14.6 | 5.57 | 14.2 | 13.8 | 7.43 | 42.9 |
| start barrier, k = 80 N/m (mJ) | 0.416 | 0.295 | 0.439 | 0.446 | 0.341 | 0.680 (a) |
| start barrier, k = 2100 N/m (mJ) | 2.16 | 1.52 | 2.28 | 2.32 | 1.76 | 3.62 |
| junction barrier, soft to stiff (mJ) | 1.44 | 0.677 | 1.54 | 1.57 | 0.929 | 2.53 |
| energy a front brings to the junction, H − E_frozen at p = 22 (mJ) | 0.162 | 0.022 | 0.153 | 0.150 | 0.047 | 0.711 |
| front crosses the junction | no | no | no | no | no | no |
| speed, k = 80 N/m (units/s) | 125.0 | 75.6 | 117.7 | 114.9 | 86.3 | 157.8 |
| width, k = 80 N/m (units) | 3.19 | 5.10 | 3.14 | 3.14 | 4.36 | 1.57 |

(a) Newton from the continuum guess of the critical nucleus falls to the all-switched state here (the nucleus spans
about two units); the saddle was found by the single-ended climb of Step 4 and Newton (index 1, at the left end,
p = 1.17).

With the thickness calibrated on Fig. 3A, the chain quantities are comparisons of shape: k_c is 3-5 % lower, the
barriers 5-9 % higher, the energy brought to the junction 5-7 % lower, the speed 6-8 % lower and the width 2 % lower
than with the paper's V. The landscape conclusions hold over the whole range of the thickness: k_c stays below
80 N/m (7.4-42.9 N/m), so no front is pinned at the paper's couplings; starting a front at a free end costs a finite
barrier; and at the soft-stiff junction the energy a front brings (0.047-0.71 mJ) stays below the barrier
(0.93-2.53 mJ), so the front stops there in every case.

**Speeds in m/s over the unit spacing** (speeds in units/s from `run.py`, paper's V).

| Case | Paper (source) | Ours at a = 12.2 mm | Ours over a = 11.9-13.35 mm | Paper's value |
|---|---|---|---|---|
| d = 17.5 mm, k = 80 N/m | about 1.9 m/s (SI p. 1, experiment) | 1.52 m/s | 1.49-1.67 m/s | outside |
| 18.5 mm (paper 18.6), k = 80 N/m | 3.4 m/s (p. 9724, experiment) | 2.22 m/s | 2.16-2.43 m/s | outside |
| 18.5 mm (paper 18.6), k = 2100 N/m | about 18 m/s (SI p. 1, experiment) | 11.8 m/s | 11.5-12.9 m/s | outside |
| 17.5 mm, k = 2100 N/m | 16.6 m/s (Fig. 3B, printed d axis) or 15.6 m/s (mirrored axis) | 8.19 m/s | 7.99-8.96 m/s | outside |

**The 12 % speed difference stays open.** It compares our chain with the paper's V against the authors' simulated
map (Fig. S4B), both in units per second; no estimated input enters it. With the beam V at the thickness calibrated
on Fig. 3A the speed is 117.7 units/s (plane stress) or 114.9 units/s (plane strain), 17-19 % below Fig. S4B, and over
the thickness range 86.3-157.8 units/s; the damping is not fitted.

**What the photographs show besides.** Against the posts of its own supports, a mass travels 4.43-4.83 mm between
the two images of Fig. 1D (the same d in both: the supports are 20.32 and 20.56 mm apart), while x_s0 at 17.5 mm is
5.95 mm in Fig. 3A, 6.06 mm in Fig. S3B and 6.10-6.12 mm for our beam at the calibrated thickness (5.23-6.69 mm over
the ranges): the photographed travel lies outside the range of ours and below the paper's potential. The two beams
of one unit are not mirror images in the photograph (the model treats one beam and doubles its force). The block that
holds the mass is 4.18 mm high, so d0 − h = 14.82 mm against 2 L cos(theta0) = 13.52 mm: the beams end in stubs of
about 0.33 mm.

## Differences from the paper

- Our beam V is 2.3-2.6 times weaker than the paper's at every d in plane stress, 1.75-1.94 times in plane strain
  (depth not stated); positions of the stationary points agree within 0.01-0.33 mm. Over the inputs estimated from
  the paper's photographs and text (Step 5) the paper's potential lies inside the range of ours; the two differ by
  one stiffness scale, which the beam model matches with t = 0.528 mm (plane stress) or 0.478 mm (plane strain),
  calibrated on Fig. 3A, inside the range the photograph allows (0.389-0.69 mm) but not confirmed by it.
- With the paper's own V, our front at d = 17.5 mm, k = 80 N/m is 12.2 % slower than the authors' simulated map
  (Fig. S4B, read), beyond the 9.7 % that the rounding of γ and the reading of V and of the slope allow; cause not
  established.
- At d = 18.5 mm our front (181.7 units/s) is half as fast as the authors' simulated map at 18.6 mm (Fig. 2E, read:
  364.6 units/s); the 0.1 mm step in d accounts for about 7-10 %; unexplained.
- Figures of the paper read against each other (readings to about 1 %, agreed by an independent reading): the front
  of Fig. 2E is 1.30 times faster (364.6 against 279.4 units/s) than that of Fig. 2A at the same d and k, where the
  caption reports "excellent quantitative agreement"; the slope of Fig. S8A is 618 units/s, which with the unit spacing
  read from Fig. 1A (12.4 mm) is 7.7 m/s, against "~18" m/s in the text (SI p. 1).
- Fig. 3D and Fig. 3B read at the printed d axis disagree with Eq. 4 and with Figs. S6 and S7; read at the mirrored
  axis they agree (tables in Step 2). Which axis is meant the paper by itself cannot decide.
- A front does not start when the first unit is only displaced and released; it is held at x = 0 here.

## Unfinished or uncertain

- The cause of the 12.2 % speed difference at d = 17.5 mm, and of the factor 2 at 18.6 mm (Fig. 2E).
- Whether Figs. 3B and 3D have a reversed d axis.
- The chain length behind Figs. 3B and 3C (here 300 units at 2100 N/m), on which the width and speed at 2100 N/m
  depend.
- The beam depth, plane stress or plane strain, the tilt of the undeformed beam (read from a drawing) and the unit
  spacing are not stated in the paper; they are estimated in Step 5 with ranges. The photographs bound the thickness
  of the printed beams only from above (0.69 mm; design 0.389 mm), and whether the authors' model used the printed
  thickness or L/18 is not stated; that decides whether the thickness explains the factor between our beam V and
  Fig. 3A.
- The photographed travel of a mass between the two states (4.43-4.83 mm) is below x_s0 of the paper's potential and
  of ours (5.95-6.15 mm at 17.5 mm); not explained.
- The AND and OR gates (Fig. 5) are not computed.
