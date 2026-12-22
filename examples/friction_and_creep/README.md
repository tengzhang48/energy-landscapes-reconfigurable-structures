# Friction and creep: what an energy landscape tells, and what it does not

Static friction and viscoelastic creep change which shapes a structure can hold. Two small models show it, each
built as the paper states it and checked against its numbers:

- **Part A, creep.** A Mises truss with a viscoelastic vertical element (Gomez, Moulton and Vella 2019). Pushed
  to its inverted shape, held, and released, it either snaps back at once or stays inverted, creeps, and snaps
  later. With the internal (viscous) variable held fixed the truss has an ordinary elastic energy. That energy curve
  changes while the material relaxes; its inverted well appears during the hold and fills in after release.
- **Part B, static friction.** An elastic strip clamped upright and pushed onto a table (Sano, Yamaguchi and Wada
  2017). Friction at the tip holds shapes that are not equilibria without friction. The bending energy as a function
  of the tip position, with the shape relaxed at each position, shows which tip positions friction can hold and
  where the tip would slide without friction.

![setup](setup.png)

**The two problems as modelled** (`setup.png`). (a) The truss with its springs, mass, viscoelastic element and supports,
the coordinate X, the parameters of the default run and its protocol (vertical direction stretched). (b) The strip to
scale at ε = 0.2: the clamp pushed down, the tip on the table with its normal and friction forces, and the tip position
ξ used in the energy pictures. The same setup in a table: [SETUP_CARD.md](SETUP_CARD.md).

![snapshots](snapshots.png)

**Computed snapshots** (`snapshots.png`). Top: the truss of the default run at six times (held, just after release,
creeping, when the inverted well disappears, snapping, after the snap), with X(T) and the frozen energy at those
times. Bottom: computed shapes of the strip for µ = 0.2 as the push proceeds (just touched, pinned, at the slip
threshold, after the slide) and, at the slip strain, the frictionless shape and the S-shaped second mode, marked on
the energy over the tip position and on the force ratio. Both figures are drawn by
`python examples/friction_and_creep/figures.py` (about 25 s on one core) and also by `run.py --plot`.

Sources (page and equation numbers refer to the arXiv versions):

- M. Gomez, D. E. Moulton, D. Vella, Dynamics of viscoelastic snap-through, *J. Mech. Phys. Solids* 124, 781
  (2019), doi:10.1016/j.jmps.2018.11.020; arXiv:1807.05978.
- T. G. Sano, T. Yamaguchi, H. Wada, Slip Morphology of Elastic Strips on Frictional Rigid Substrates, *Phys. Rev.
  Lett.* 118, 178001 (2017), doi:10.1103/PhysRevLett.118.178001; arXiv:1609.00886.

```bash
python examples/friction_and_creep/run.py            # both parts and all checks (about a minute on one core)
python examples/friction_and_creep/run.py --plot     # also creep.png, friction.png, demo.png
python examples/friction_and_creep/run.py --set Tind=3      # one release of the truss with another hold time
python examples/friction_and_creep/run.py --set mu=0.3      # one push of the strip with another friction coefficient
```

Times are for one core of a shared machine (one BLAS thread). [SETUP.md](SETUP.md) gives every input with its page
and how the figures were read. [DEMO.md](DEMO.md) is a one-page version for a general reader. Each comparison with a
paper prints both numbers, the difference and the tolerance with its reason; comparisons that are not like for like
print the difference and what differs, without a verdict. The run ends with the number of failed lines and exits with
a non-zero code if any line fails.

**Result of the default run: 94 of 96 check lines pass; 2 fail.** Both are snap times read from Fig. 9b at the
shortest delay, where the computed snap time changes in steps of one elastic period within the reading accuracy
(Step 2 of Part A). The check lines are in the tables below.

## Part A: creep (Gomez, Moulton and Vella 2019)

### Model

The paper's dimensionless equations (Section 2): the standard linear solid (SLS) as a stress-strain relation, Eq. (3),
and the motion of the mass, Eq. (5). Here the SLS is written with its internal variable V, the strain of the dashpot
(scaled like X): the spring in series with the dashpot is stretched by X − V, the stress is
Σ = X + β/(1 − β) (X − V), and the dashpot obeys dV/dT = X − V. Eq. (3) follows. With V held fixed the truss is
elastic, with the energy

    U(X; V) = X²(X − 2)²/4 + (λ/2) X² + (c/2)(X − V)²,     c = λβ/(1 − β),

and De⁻² X'' = −∂U/∂X + F. ∂U/∂X = Feq(X; λ/(1 − β)) − cV with the paper's Feq(X; λ) = −X(X − 2)(1 − X) + λX (p. 9).
The hold at X = Xind for a time Tind, from rest, gives V = Xind(1 − e^−Tind) at release. Code: `creep_truss.py`. Inputs
(all from the paper): β = 1/2, Xind = 3/2 (also 1.3 and 1.7), De = 100 (also 10 and 1000), λ near 1/4.

### Step 1: the model, checked

| Quantity | Reference | Here | Difference | Tolerance and its reason |
|---|---|---|---|---|
| X(T) after release, the paper's Eq. (8) integrated as printed against the energy form (De 10, λ 0.2501, Tind 5) | Eqs. (3), (5), (8), (9) | max \|ΔX\| 3.1e-10 | | 1e-7: two transcriptions of one model, DOP853 at tolerance 1e-10 |
| indenter force before release, Xind 1.5 / 1.7 / 1.3 | Eq. (7), p. 11 | equal | ≤ 6e-17 | 1e-12: an identity |
| V at which the inverted well of U(·; V) appears (λ 0.24), bisection | cV = Feq(X+; λ/(1 − β)), X+ from p. 18 | 1.398629822 | −2e-16 | 1e-9: bisection |
| λ at which the relaxed truss loses its inverted state, bisection | 1/4 (p. 9) | 0.250000000000 | +2e-16 | 1e-9: exact fraction |
| displacement there | 3/2 (p. 9) | 1.5000000000 | 0 | 1e-9: exact fraction |
| snap time, vectorised RK4 (step 0.02/De) against DOP853, 3 cases | DOP853, tolerance 1e-10 | | ≤ 4.6e-7 relative | 1e-5: step of the RK4 used for the maps |

**Hold time needed to stay inverted: the energy criterion on the frozen landscape against the paper's formulas**
(bisection on V; tolerance 1e-8):

| Xind, λ | Paper: Eq. (22) or (21) | Energy criterion | Difference |
|---|---|---|---|
| 1.5, 0.15 / 0.20 / 0.24 | Eq. (22): 0.40336 / 1.34800 / 2.79267 | equal | ≤ 2e-14 |
| 1.5, 0.25 / 0.252 / 0.255 | Eq. (22): 3.80036 / 4.20009 / 5.47670 | equal | ≤ 3e-13 |
| 1.3, 0.15 / 0.18 / 0.20 | Eq. (21): 0.91629 / 1.79176 / 2.99573 | equal | ≤ 3e-15 |
| 1.7, 0.15 / 0.20 / 0.26 | Eq. (22): 0.45480 / 1.27490 / 3.14788 | equal | ≤ 3e-15 |

### Step 2: the published result

**The hold time after which the truss stays inverted (no immediate snap)**, full ODE at De = 100, β = 1/2,
Xind = 3/2, against Fig. 5a. "Immediate" means the truss crosses X = 0 during its first fast excursion after release.
Fig. 5a was read in pixels (SETUP.md, section 5). Its map is a 100 × 100 grid of cells, so the reading tolerance is
one cell in Tind plus one cell in λ times the local slope of the boundary (geometry of the figure; this term was set
after a first comparison with the values of this example):

| Quantity | Paper value and source | Ours | Difference | Tolerance and its reason |
|---|---|---|---|---|
| boundary at λ → 1/4 (λ = 0.25 here) | "Tind ≈ 4" (p. 12) | 3.824 | −0.176 | 0.5: one significant figure |
| boundary at λ = 0.1507 | 0.3614 (Fig. 5a, read) | 0.3757 | +0.014 | 0.093: one map cell in each direction (slope 16.5) |
| boundary at λ = 0.2007 | 1.2764 (Fig. 5a, read) | 1.3172 | +0.041 | 0.107: one map cell in each direction (slope 23.4) |
| boundary at λ = 0.2400 | 2.6846 (Fig. 5a, read) | 2.7615 | +0.077 | 0.194: one map cell in each direction (slope 66.5) |

The computed boundary lies above the drawn edge in all 13 pixel columns read (λ from 0.140 to 0.248): by 0.012 to
0.077 (0.2 to 1.5 map cells) in 11 columns; by 0.19 at λ = 0.2451, a column next to a step of the map in λ (the
next pixel column, one map cell further, reads 3.18); by 0.06 at λ = 0.2480, where the edge lies under the red
dotted curve. The cause is not established. The computed boundary does not change with a halved RK4 step or a longer
integration cap.

**Snap time** after release in the pseudo-bistable band (λ = 1/4 + ε), full ODE at De = 100, against Fig. 9 (read).
Each marker was read by one rule (SETUP.md, section 5): its outline is matched to the legend symbol of its series and
the data point of the legend symbol is carried over, so a triangle's data point is offset from its box as measured on
the legend, and dots of the same-coloured curve joined to a marker do not move it. Each marker is compared at its own
measured ε. Tolerance (relative): ±2 px for the data point in both directions (185 px per decade vertically in panel
a, 217 in panel b; 202 and 198 px per decade horizontally), the horizontal part converted with the local slope
dlogT/dlogε of the computed curve. Values: paper / this model / difference / tolerance.

| Series | log10 ε: paper (read) / this model / difference / tolerance |
|---|---|
| Xind 1.5, Tind 5 (circles) | −5.999: 9.474 / 9.370 / −1.1 % / 2.5 %; −5.627: 9.242 / 9.313 / +0.8 % / 2.5 %; −5.266: 9.242 / 9.193 / −0.5 % / 2.6 %; −4.895: 9.015 / 8.923 / −1.0 % / 2.6 %; −4.524: 8.366 / 8.361 / −0.1 % / 2.8 %; −4.162: 7.296 / 7.365 / +0.9 % / 3.0 %; −3.791: 5.761 / 5.831 / +1.2 % / 3.3 %; −3.420: 4.066 / 4.018 / −1.2 % / 3.7 %; −3.053: 2.323 / 2.341 / +0.8 % / 4.3 %; −2.682: 1.074 / 1.059 / −1.4 % / 5.9 %; −2.311: 0.1705 / 0.1671 / −2.0 % / 4.8 % |
| Xind 1.5, Tind 6 (up-triangles) | −5.999: 34.98 / 34.84 / −0.4 % / 2.6 %; −5.627: 34.12 / 33.68 / −1.3 % / 2.6 %; −5.266: 32.06 / 31.45 / −1.9 % / 2.8 %; −4.895: 27.96 / 27.51 / −1.6 % / 3.0 %; −4.524: 22.08 / 22.03 / −0.2 % / 3.2 %; −4.162: 16.38 / 16.11 / −1.6 % / 3.5 % |
| Xind 1.5, Tind 7 (squares) | −5.999: 94.62 / 94.80 / +0.2 % / 2.8 %; −5.627: 80.49 / 81.60 / +1.3 % / 3.0 %; −5.266: 65.15 / 65.11 / −0.1 % / 3.3 %; −4.895: 47.15 / 47.67 / +1.1 % / 3.5 %; −4.524: 32.46 / 32.57 / +0.3 % / 3.6 %; −2.311: 0.4123 / 0.4087 / −0.9 % / 6.7 % |
| Xind 1.5, Tind 10 (right-triangles) | −6.004: 237.5 / 240.5 / +1.3 % / 3.7 %; −5.632: 157.6 / 156.3 / −0.9 % / 3.7 %; −5.266: 100.7 / 100.9 / +0.2 % / 3.7 %; −4.895: 64.34 / 63.81 / −0.8 % / 3.8 %; −4.524: 40.61 / 39.63 / −2.4 % / 3.8 %; −4.162: 24.38 / 24.32 / −0.3 % / 3.9 %; −3.791: 14.46 / 14.25 / −1.5 % / 4.0 %; −3.420: 8.060 / 7.930 / −1.6 % / 4.2 %; −3.053: 4.117 / 4.101 / −0.4 % / 4.5 %; −2.682: 1.812 / 1.808 / −0.2 % / 5.3 %; −2.311: 0.5158 / 0.461 / −10.7 % / 10.9 % |
| Xind 1.7, Tind 4 (circles, panel b; the others hidden by overlapping markers) | −2.308: 3.138 / 3.209 / +2.3 % / 4.9 %; **−1.939: 1.032 / 0.929 / −10.0 % / 4.6 %, FAIL** |
| Xind 1.7, Tind 10 (right-triangles, panel b) | −6.000: 523.5 / 519.3 / −0.8 % / 3.3 %; −5.631: 339.0 / 338.0 / −0.3 % / 3.3 %; −4.523: 93.10 / 91.30 / −1.9 % / 3.4 %; −3.790: 37.04 / 36.85 / −0.5 % / 3.5 %; −3.421: 22.99 / 22.70 / −1.3 % / 3.5 %; −3.052: 13.83 / 13.54 / −2.1 % / 3.6 %; −2.678: 7.722 / 7.648 / −1.0 % / 3.8 %; −2.308: 4.090 / 3.930 / −3.9 % / 4.2 %; **−1.939: 1.680 / 1.537 / −8.5 % / 5.6 %, FAIL** |

At the shortest delays (the last marker of each series) the computed snap time is not smooth in ε: the truss crosses
X = 0 on a given cycle of the fast oscillation, and a small change of ε moves the crossing by one elastic period
(0.1 to 0.16). Near Xind = 1.7, Tind = 10 it drops from 1.704 to 1.541 between log10 ε = −1.945 and −1.940, which is
1 px of the figure. The two failing lines are such points, and so is the last Tind = 10 marker of panel (a): it passes
at the stored reading (log10 ε = −2.311; −10.7 % against 10.9 %) but differs by −11.1 % at the unrounded reading.
A first reading rule (centre of the marker's bounding box, with a symmetric 4 px allowance for triangles) gave two
failed lines for the squares at Tind = 7, because the dotted curve of the same colour enlarges their boxes: box
readings 67.20 and 33.49 against 65.15 and 32.46 by the outline (this model: 65.11 and 32.57).

**Differences (not like for like)**:

| Quantity | Paper value and source | Ours | Difference | What differs |
|---|---|---|---|---|
| snap time, Xind 1.5, Tind 5, ε 1e-6 | Eq. (27): 16.43 | full ODE 9.37 | Eq. (27) +75 % | leading-order asymptotics; the paper states an O(1) error (p. 23) |
| same, Tind 10, ε 1e-6 / 1e-4 | Eq. (27): 249.5 / 25.07 | 239.4 / 19.35 | +4 % / +30 % | as above |
| snap time, Xind 1.7, Tind 10, ε 1e-6 / 1e-4 | Eq. (E.1): 523.6 / 52.36 | 519.3 / 48.07 | +0.8 % / +9 % | as above |
| widest pseudo-bistable band λ − 1/4, β 1/2, Tind ≤ 10 | "≲ 6 × 10⁻³" (p. 37) | 0.0056 | −7 % | an approximate bound read off Fig. 5b |
| shortest hold giving pseudo-bistability, β 1/2 | "≳ 4" (p. 37) | 3.83 | −0.17 | approximate |
| widest band, β 0.3 | "≲ 10⁻³" (p. 37) | 0.00086 | −14 % | approximate |
| shortest hold, β 0.3 | "≳ 5" (p. 37) | 4.73 | −0.27 | approximate |

### Step 3: the landscape, a frozen landscape that drifts

The drawn case (λ = 0.2502, β = 1/2, Xind = 3/2, Tind = 6, De = 100), stationary points of U(X; V) with their
Hessian index (one unknown: the sign of U''; classified with `reconfig.classify`):

| Stage | V | Natural minimum (X, U) | Transition state (X, U) | Inverted minimum (X, U) | Barrier inverted → natural |
|---|---|---|---|---|---|
| start of the hold (unrelaxed) | 0 | 0, 0 (index 0) | none | none | — |
| release | 1.4963 | 0.1905, 0.24755 | 1.3146, 0.42329 (index 1) | 1.4949, 0.42210 (index 0) | 0.00119 |
| inverted well disappears (fold) | 1.4568 | 0.1838, 0.23480 | merges with the minimum at X+ = 1.4081 | | 0 |

At release the truss sits at Xind = 1.5 with U = 0.42210, below the saddle (0.42329): it stays. The relaxed truss is
monostable (λ > 1/4), so V creeps back (dV/dT = X − V < 0), the inverted well fills in, and at V = 1.4568 it merges
with the transition state. On the frozen landscape this takes 9.29; the full dynamics snaps at T = 9.45.

**What decides between snapping at once and staying.** Four criteria from the landscape at release, against the full
dynamics (hold time needed to stay; Xind = 1.5, β = 1/2):

| λ | Eq. (6), stiffness at release | inverted well exists (C.5) | release point in its basin | energy at release below the saddle | Eq. (22) | full ODE, De 10 | De 100 | De 1000 |
|---|---|---|---|---|---|---|---|---|
| 0.15 | 0.405 | 0.403 | 0.403 | 0.403 | 0.403 | 0.185 | 0.364 | 0.397 |
| 0.20 | 1.386 | 1.336 | 1.336 | 1.348 | 1.348 | 1.084 | 1.301 | 1.342 |
| 0.24 | 3.178 | 2.694 | 2.694 | 2.793 | 2.793 | 2.547 | 2.761 | 2.789 |
| 0.25 | ∞ | 3.522 | 3.522 | 3.800 | 3.800 | 4.026 | 3.824 | 3.803 |
| 0.252 | ∞ | 3.800 | 3.800 | 4.200 | 4.200 | 6.418 | 4.269 | 4.207 |
| 0.255 | ∞ | 4.438 | 4.438 | 5.477 | 5.477 | none ≤ 10 | 5.998 | 5.517 |

The energy criterion (the truss released from rest at Xind, with V frozen, stays when its energy is below the
transition state of U(·; V0)) is the paper's Eq. (22), and Eq. (21) at Xind = 1.3, to better than 1e-12: the paper's
homoclinic orbit of Appendix C is energy conservation on the frozen landscape. The full dynamics approaches it as De
grows (De 1000 within 0.006 at λ ≤ 0.25). At De = 10 the boundary lies lower for λ ≤ 0.24 (0.185, 1.084, 2.547
against 0.403, 1.348, 2.793) and higher for λ ≥ 0.25 (4.026 and 6.418 against 3.800 and 4.200; no hold up to 10 is
enough at λ = 0.255); the cause was not studied here. The existence of the inverted well at release is not enough:
between those two curves the well exists but the release point lies above its rim. The paper's Eq. (6) asks whether
a truss with the relaxed effective stiffness would be bistable; it gives hold times 6.6 % longer at λ = 0.2 and 15 %
longer at λ = 0.24.

**What sets the delay.** The time for V to creep until the inverted well vanishes is the paper's own leading-order
slow solution: Eq. (20) integrated from the initial value Eq. (19) (the bottom of the inverted well of U(·; V0)) to
the vertical asymptote X+ (p. 18), which is the fold of the frozen landscape. The paper plots such solutions (black
dotted curves in Fig. 4c) and notes that integrating Eq. (20) gives the O(1) correction to its Eq. (27) (p. 23). Read
on the frozen landscape, it is the time for the well that holds the inverted shape to vanish. To leading order in
1/De it is the delay:

| Xind, Tind, ε | full ODE (De 100) | creep to the fold of the frozen landscape (Eq. 20 from Eq. 19) | Eq. (27) or (E.1) |
|---|---|---|---|
| 1.5, 5, 1e-6 | 9.367 | 9.590 | 16.43 |
| 1.5, 5, 1e-4 | 6.752 | 6.791 | 12.52 |
| 1.5, 5, 1e-3 | 2.138 | 2.030 | 5.796 |
| 1.5, 10, 1e-6 | 239.4 | 239.2 | 249.5 |
| 1.5, 10, 1e-4 | 19.35 | 19.14 | 25.07 |
| 1.7, 10, 1e-6 | 519.3 | 520.9 | 523.6 |
| 1.7, 10, 1e-4 | 48.07 | 49.68 | 52.36 |
| 1.7, 10, 1e-3 | 12.55 | 13.91 | 16.56 |

Over the 12 cases of the run (ε from 1e-6 to 1e-3, Tind 5 and 10, Xind 1.5 and 1.7) the creep-to-fold time differs
from the full dynamics by −5.1 % to +10.8 %, and Eq. (27) or (E.1) by +0.8 % to +171 %, as expected for a leading-order
evaluation of the same integral. Near λ = 1/4 the well becomes very shallow just before it vanishes and the creep
slows down (the ghost of the fold): T ∝ ε^(−1/2) when the hold is long.

**What the picture explains, and what it does not.** The frozen landscape gives the stable states and the transition
state at every moment, when the inverted state exists (V above the fold value), why a minimum hold time is needed
(the well must form), the delay (the drift of V up to the fold) and the slowing near λ = 1/4. The effect of the
indentation depth comes out of the same criterion: at λ = 0.2 the hold time needed is 3.00 for Xind = 1.3, 1.35 for
1.5 and 1.27 for 1.7; at λ = 0.26, beyond the band for Xind = 1.5, Xind = 1.7 stays after a hold of 3.15 (Step 1
table). The landscape does not give the motion of V: that is the dashpot law, an evolution equation outside the
energy. And the landscape alone does not decide the regime at release: which well the truss ends in depends on its
energy at release compared with the rim, i.e. on the dynamics just after release (the model has no external damping;
for a strongly damped release the basin criterion would apply instead, which is not computed here). The paper's
statement that inertia matters just after release is, in this picture, the statement that the release point is not
at the bottom of the well.

## Part B: static friction (Sano, Yamaguchi and Wada 2017)

### Model

The paper's elastica theory (p. 3; supplement Section VII): θ'' = −fx cos θ − fy sin θ on 0 ≤ s ≤ 1, clamped
vertically at the top (θ(0) = 0), no moment at the tip (θ'(1) = 0), lengths in units of L, forces in EI/L². The tip
touches the table at height −(1 − ε), ε = 1 − y0/L. With the tip held at (ξ, −(1 − ε)) the unknowns θ'(0), fx, fy are
found by shooting (RK4, 200 steps; `frictional_strip.py`). Coulomb friction holds the tip if |fx| ≤ µ fy (Eq. 1).
The **reduced energy** E(ξ; ε) = ½∫θ'² ds is the bending energy with the tip held at ξ and the shape relaxed; by
virtual work dE/dξ = fx. Its stationary points are the equilibria without friction. Friction holds every ξ with
|dE/dξ| ≤ µ fy. E(ξ) describes a contact state only while the normal force is positive, fy > 0; where fy reaches
zero the tip lifts off. Point contact only: when the tip angle reaches 90° the strip near the tip lies on the table
(areal contact), which this model does not describe.

### Step 1: the model, checked

| Quantity | Reference | Here | Difference | Tolerance and its reason |
|---|---|---|---|---|
| pinned force ratio at ε 0.2, 200 against 400 RK4 steps | 400 steps | 0.2377737849 | 3e-10 relative | 1e-8: discretisation |
| no friction, ε 0.05 / 0.2 / 0.4: fy | Euler's cantilever in elliptic integrals | 2.53087316 / 2.74557274 / 3.10586342 | ≤ 7e-9 relative | 1e-7: shooting tolerances |
| no friction: tip position | same | −0.28022121 / −0.53263718 / −0.69742504 | ≤ 4e-12 | 1e-7 |
| dE/dξ against fx at ξ −0.1, −0.3, +0.1 (ε 0.2) | fx | 7.0538, 8.3162, 2.5168 | ≤ 3e-6 relative | 1e-5: central difference |
| Hessian index, chain of 100 and 200 links (independent of the shooting) | — | bent frictionless shape 0, S-shaped second mode 1, pinned shape with the tip held 0 | | exact counts |
| fy of the frictionless shape, chain of 100 / 200 links | shooting | 2.717 / 2.731 | −1.05 % / −0.53 % | 2.1 % / 1.05 %: first-order convergence of the chain (twice the rate measured at 40 and 80 links) |
| Hessian index of frictionless modes 3 and 4, chain of 200 and 400 links | — | 2 and 3 at both | | exact counts |
| tip position after the two downhill runs from the S-shaped saddle (chain of 100 links) | ±0.53264 (shooting) | +0.53414 / −0.53414 (index 0 both) | ±0.0015 | 0.011: first-order convergence of the chain |

### Step 2: the published result

**Slip threshold of the pinned strip**, fx/fy at the tip (the paper's µc), against the paper's linear theory and the
solid curve of Fig. 2 (the paper's exact elastica; read in pixels, SETUP.md):

| Quantity | Paper value and source | Ours | Difference | Tolerance and its reason |
|---|---|---|---|---|
| √fy, pinned, small strain (ε 1e-6) | 4.4934 (p. 3) | 4.493410 | +1.0e-5 | 5e-5: rounding |
| (fx/fy)/√ε, small strain | 0.4451 (Eq. 3) | 0.4450967 | −3.3e-6 | 5e-5: rounding |
| µc at ε 0.05 | 0.1038 (Fig. 2, read) | 0.1035 | −0.0003 | 0.004: line centre ±2 px and 1 px in ε |
| µc at ε 0.10 | 0.1529 (Fig. 2, read) | 0.1528 | −0.0001 | 0.004 |
| µc at ε 0.25 | 0.2803 (Fig. 2, read) | 0.2807 | +0.0004 | 0.004 |
| µc at ε 0.30 | 0.3260 (Fig. 2, read) | 0.3265 | +0.0005 | 0.004 |
| strain at which the pinned tip angle reaches 90° | end of the curve, 0.328 (Fig. 2, read) | 0.3303 | +0.0023 | 0.006: end of the line minus its round cap |
| µc there | 0.3551 (Fig. 2, read) | 0.3564 | +0.0013 | 0.004 |

At ε = 0.25 the exact threshold (0.281) is 26 % above the small-strain Eq. (3) (0.223).

**Differences (not like for like)**: the paper's simulations (a chain of 30 spheres, extensible, Lennard-Jones contact
at every sphere, steps of 0.025, kinetic friction 0.8 µ) and experiments, against the continuum elastica:

| Quantity | Paper value and source | Ours | Difference | What differs |
|---|---|---|---|---|
| strain where areal contact begins | 1 − 2/π = 0.363 (p. 3) | 0.3303 | −0.033 | the paper's semicircle estimate |
| µc at ε 0.19 | experiment 0.225 (p. 4) | 0.2294 | +0.0044 | experiment on aluminium; µ = 0.225 estimated by matching simulated forces (p. 3) |
| µc at ε 0.14 | experiment 0.175 (p. 4) | 0.1875 | +0.0125 | experiment on aluminium; how its µ was obtained is not stated |
| pinned → slipped strain, µ 0.10 | between 0.025 and 0.075 (Fig. 2, read) | 0.047 | inside | chain of 30 spheres |
| same, µ 0.15 | between 0.075 and 0.125 | 0.097 | inside | |
| same, µ 0.20 | between 0.100 and 0.175 | 0.155 | inside | |
| same, µ 0.25 | between 0.200 and 0.225 | 0.214 | inside | |
| same, µ 0.30 | between 0.250 and 0.300 | 0.272 | inside | |
| end of the pinned state, µ 0.45-0.90 | between 0.325 and 0.350 | 0.330 | inside | here: tip angle 90°, areal contact not modelled |
| µ separating partial from complete slip at large strain | between 0.30 and 0.35 | 0.356 | +0.006 above | here: µc at the onset of areal contact (a strip with more friction reaches areal contact still pinned) |
| fy at ε 0.175 (last pinned point), µ 0.225 | 22.37 (Fig. 3a simulation, read) | 21.53 | −3.7 % | chain of 30 spheres against the elastica |
| fx at ε 0.175, µ 0.225 | 4.62 (Fig. 3a, read) | 4.67 | +1.1 % | as above |
| fy at ε 0.2 (first point after the slip), µ 0.225 | 3.84 (Fig. 3a, read) | 3.455 | −10 % | here: quasi-static tip stopped at \|fx\| = 0.8 µ fy, pushed on to ε 0.2 |
| fx at ε 0.2, µ 0.225 | 0.88 (Fig. 3a, read) | 0.622 | −29 % | as above; the paper's ratio fx/fy after the slip is 0.23, here 0.18 |
| tip position after the first slip, µ 0.2 | x_end/L 0.414 at ε 0.125 (Fig. 4c, read) | 0.473 at ε 0.155 | +0.059 | the paper sees the slip after steps of 0.025, here at the exact slip strain |
| strain of the first slip, µ 0.2 | between 0.100 and 0.125 (Fig. 4c, read) | 0.155 | +0.03 to +0.055 | the paper's own exact curve (Fig. 2, read) gives 0.155 as well |

### Step 3: the landscape, energy over the tip position

At ε = 0.2, along the branch through the pinned shape (`friction.png`):

| Point on E(ξ) | ξ (tip position) | E (EI/L) | fx/fy | Hessian index (chain) | Meaning |
|---|---|---|---|---|---|
| tip lifts off | −0.5440 | | fy = 0 | | end of the contact branch |
| bent shape, tip slid sideways | −0.5326 | 0.5202 | 0 | 0 | stable without friction |
| pinned shape, tip where it touched | 0 | 4.1916 | 0.2378 | 0 with the tip held; not stationary with the tip free | held only by friction, for µ ≥ 0.238 |
| S-shaped second mode | +0.1775 | 4.6817 | 0 | 1 | transition state without friction |

**Without friction** the equilibria are a family: the bent shape with the tip slid sideways (mode 1, index 0,
ξ = ±0.533), the S-shaped second mode (index 1, ξ = ±0.178), mode 3 (index 2, ξ = ±0.107, E = 13.00) and mode 4
(index 3, ξ = ±0.076, E = 25.49), each with its mirror image (modes 3 and 4 computed; higher modes not computed). The
two downhill runs from the S-shaped saddle end at the two mirror bent shapes (ξ = ±0.534 on the chain of 100 links):
it is the transition state between them. No equilibrium has the tip below the clamp. **With friction** the pinned
shape is held although it sits on the slope of E(ξ): the slope is fx, and the table supplies it up to µ fy. It is held
at strain ε as long as µ ≥ µc(ε) (Step 2). The held tip positions at ε = 0.2 are: for µ = 0.25, ξ in [0, +0.293] (on
the computed grid, which ends at +0.293) and [−0.5356, −0.5264] around the frictionless position; for µ = 0.4,
[−0.133, +0.293] and [−0.5367, −0.5180]. Past the frictionless position the normal force falls quickly (fy = 2.75 at
ξ0, 0.29 at −0.543) and reaches zero at ξ = −0.5440, where the tip lifts off and the contact branch of E(ξ) ends.

**When the tip starts to slip, and where it ends.** The pinned strip slips when fx/fy reaches µ. For µ = 0.2 this
happens at ε = 0.155; along the slip path at that strain the force ratio rises from 0.2 to 0.52 (on the computed
steps of 0.025) before it falls to zero at the frictionless position. At ε = 0.2 the path from the pinned shape
(0.238) reaches 0.619 at ξ ≈ −0.42. Once the tip moves it cannot stop until it is close to the frictionless position:
the slip is a jump (complete slip). For µ = 0.2 the tip stops at ξ = −0.473, where |fx| has fallen to 0.8 µ fy. The
normal force drops with it: for µ = 0.225 (the paper's Fig. 3a) fy falls from 21.61 to 3.48 at the slip and is 3.455
at ε = 0.2, against 22.37 before and 3.84 after in the paper's simulation (table above). Above µ ≈ 0.356 the pinned
strip reaches areal contact (tip angle 90° at ε = 0.330) before it can slip at the tip; the paper finds partial slip
there, from µ = 0.35 up.

**What the landscape gives, and what it does not.** E(ξ) gives the set of shapes friction can hold at a given
compression (every ξ with |dE/dξ| ≤ µ fy and fy > 0) and the equilibria without friction to which they would relax.
It does not give which held shape the strip is in: that depends on the history. At ε = 0.2 and µ = 0.25 a slow push
from straight holds the pinned shape (ξ = 0, fx/fy = 0.238). A push to ε = 0.2145 (just past the slip) and back to
0.2 leaves the tip at ξ = −0.535 (fx/fy = 0.200, fy = 2.24), inside the band [−0.5356, −0.5264], also held. Same
compression, same friction, two held shapes: an instance of the protocol dependence the paper attributes to the
friction law (p. 4). Sliding friction also dissipates energy, so the energy alone does not say where a sliding tip
stops: here it stops where |fx| = 0.8 µ fy (the paper's kinetic friction), which is a property of the sliding, not of
the landscape.

## What had to be added to the landscape tools

- **Part A, the internal variable and its evolution.** The repository's methods take an energy of the unknowns. Here
  the energy U(X; V) has a second argument that is not minimised: V is fixed on the fast time scale and evolves by
  dV/dT = X − V on the slow one. The landscape methods (stationary points, `classify`) are applied at fixed V, and a
  separate evolution law moves V. The regime at release needs one more rule, energy conservation from the release
  point, to say which well the structure falls into.
- **Part B, the inequalities at the contact.** Friction turns "gradient zero" into "gradient inside a cone":
  |∂E/∂ξ| ≤ µ fy, with fy itself a derivative of the energy (the normal force). Contact without adhesion adds the
  condition fy > 0: where fy reaches zero the tip lifts off and the contact landscape ends. Held states are a set,
  not points, and the state reached inside that set depends on the path. The reduced energy E(ξ) needs a constrained
  solve (tip held) at every ξ.

## Estimated inputs

None. Both models are dimensionless and every input is stated in the papers (SETUP.md lists them with pages).

## Limits and open points

- The offset of the Fig. 5a edge (the computed boundary above the drawn one in every column read, by 0.2 to 1.5 map
  cells away from steps of the map) has no established cause.
- Fig. 9 at the shortest delays: the computed snap time steps by one elastic period within the reading accuracy;
  three markers lie at such steps (two lines fail, one passes narrowly).
- Part B has no areal contact: the partially slipped state, the force curve after it (Fig. 3b) and the reverse
  diagram (Fig. 4e) are not computed. The paper's simulation chain is extensible (arc length varying by a few
  percent, p. 2), has excluded volume, a Lennard-Jones contact at every sphere and random initial noise; the elastica
  here (like the paper's theory) is inextensible with the bending direction fixed. That chain is not rebuilt.
- The tip in Part B slides quasi-statically (shape relaxed at every tip position); in the paper's overdamped chain the
  shape and the tip move on similar time scales.
- The arch of Gomez et al. (Section 4) is not computed.

## Files

| File | Content |
|---|---|
| `creep_truss.py` | Part A: energy at frozen V, stationary points, criteria at release, the paper's Eq. (8), integrators, creep-to-fold time |
| `frictional_strip.py` | Part B: shooting for the elastica with the tip held or free, closed-form cantilever, reduced energy, slip and pull, lift-off and band edges, a discrete chain for Hessian indices and downhill runs |
| `run.py` | both parts, checks, differences, single cases with `--set` |
| `figures.py` | `setup.png` and `snapshots.png` (alone: `python examples/friction_and_creep/figures.py`), `creep.png`, `friction.png`, `demo.png` |
| `SETUP_CARD.md` | the setup of both parts in one table |
| `expected.toml` | every compared value with its tolerance, basis and source |
| `sano_fig2_grid.json` | the state of each grid point of Sano et al. Fig. 2, read from the figure (P, CS, PS; "." hidden) |
| `results/run.json` | numbers of the last run |
