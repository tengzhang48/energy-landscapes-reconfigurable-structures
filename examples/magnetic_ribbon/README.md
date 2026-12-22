# Magnetic ribbon: which shapes a rotating field can reach

A creased ribbon of magnetic elastomer, buckled between two bonded pads, has three stable shapes: a centre
peak C, a left peak L and a right peak R. It is magnetised while held in one shape, so its remanence rotates
with the material, and it is switched by rotating a uniform field. The paper reports that a ribbon magnetised
in the left-peak shape switches between L and R only, one magnetised in the centre-peak shape reaches all
three, and one magnetised flat does not switch. It computes this with damped dynamics; it computes no
transition states, paths or barriers. This example computes the published switching with the authors' model,
reduced to one element across the width (x and z the same across the width), in damped dynamics as in the paper
and quasi-statically, then maps the energy landscape behind it as the field rotates: where each shape exists,
where it disappears, the barriers that vanish there, and why the three magnetisations reach two, three and one
shape.

Source: Z. Wang, G. Alkuino, S. J. Avis, Y. Li, X. Zhang, Y. Zhang, S. Li, H. Kusumaatmaja, T. Zhang,
X. Wang, "Magnetically reconfigurable multistable ribbon arrays for liquid manipulation", *Device* 4, 100986
(2026), doi 10.1016/j.device.2025.100986 (Fig. 2, Fig. S3, methods). Code: Zenodo record
10.5281/zenodo.16934736. The liquid parts of the paper are not used here.

```bash
python -m pip install -e ".[jax,plot]"
python examples/magnetic_ribbon/states.py                         # the three states without a field (about 10 min, CPU)
python examples/magnetic_ribbon/run.py                            # Fig. 2 quasi-statically, with checks (about 11 min, CPU)
python examples/magnetic_ribbon/landscape_scan.py left 0.01       # where each state exists as the field rotates
python examples/magnetic_ribbon/barrier_path.py left 0.01         # transition states and barriers of the switches
python examples/magnetic_ribbon/threshold.py left L 0.0005 0.01   # smallest field strength that removes a state
python examples/magnetic_ribbon/states.py --search left 0.01 60   # random search for stable states at one field
python examples/magnetic_ribbon/dynamics_batch.py --b 0.01 --dt 0.002     # the paper's way, four patterns (GPU)
python examples/magnetic_ribbon/dynamics_batch.py --b 0.01 --dt 0.002 --resume-after-pause --seed 1   # second rotation
python examples/magnetic_ribbon/dynamics_window.py left rotate2 -68 -30   # one switch of the dynamics (CPU)
python examples/magnetic_ribbon/barrier_path.py --fit             # how each barrier vanishes at its fold
python examples/magnetic_ribbon/methods_run.py field              # survey methods side by side
python examples/magnetic_ribbon/figures.py
```

`SETUP.md` lists every value of the model, the loading and the protocol with its source in the paper or the
code, and the differences between them.

## The structure and its model

The authors' magnetic lattice: the ribbon (7.51 mm long between the pads, 0.82 mm wide, segments 0.18 mm thick,
creases 0.09 mm, the bottom half) is meshed with hexahedra of about 0.03 mm; each element becomes 28 springs of
zero rest length (its G/2 I1 energy), a volumetric term v0 (-G ln J + 5 G (ln J)^2) and nodal magnetic forces
that do not depend on the deformation, so the magnetic energy is linear in the positions. A 9-3
Lennard-Jones wall holds the ribbon to the substrate (adhesion), gravity acts, the pads are fixed and moved in by
the 30 % compression. G = 0.72 MPa, density 2 g/cm^3. The model is `reconfig.models.magnetic_lattice`; its
checks against the authors' MATLAB, C++ and data files, against LAMMPS, and against closed forms are in
`verification/magnetic_lattice` (all agree to 1e-14 or to the printing precision of the files).

Two reductions:

- **One element across the width** (the authors have 27). In the field stage the authors freeze y but keep x and
  z free at every node; here x and z are in addition the same across the width (3160 unknowns). That is an
  assumption. For width-uniform motion the reduced mesh has exactly the energy of the full one (to 1e-15, check
  C). At the zero-field minima the assumption holds in the authors' field-stage freedom (check G): with x and z
  free at every node of the 27-element ribbon, C and L relax by 40 and 36 code units (0.8 % of the ribbon's elastic
  energy), nodes move by at most 0.0016 mm, both stay minima with the same lowest modes, and E(L) - E(C) is
  1417.7 against 1413.2. Saddles and folds under field were not tested in full width, so every fold angle and
  barrier under field below is a result of the reduced model. (With y also free, as in the buckling stage, the
  one-element state has 7.4 % more elastic energy than the full-width one, for lack of anticlastic bending: check
  F; relaxed there, it reproduces the authors' logged energy within its spread: numbers in section 1.)
- **The buckling stage** follows the authors' path (compression with a rising indenter) quasi-statically, with
  the two nodes across the width moving symmetrically (the one-element-wide model with y free can twist and
  escape sideways; the authors' states are planar).

## Results

### 1. Three stable states without a field

![The three stable states without a field](states.png)

| State | E - E(C) | Lowest stiffness eigenvalue | Peak of the mid-line | Segment inclinations (left, centre, right) |
|---|---|---|---|---|
| C, centre peak | 0 | 0.0304 | 2.31 mm at x = 0 | 60.3, 0, -60.3 deg |
| L, left peak | 0.141 uJ | 0.583 | 2.06 mm at x = -1.32 mm | 67, -55, 0 deg |
| R, right peak | 0.141 uJ | 0.583 | 2.06 mm at x = +1.32 mm | 0, 55, -67 deg |

The centre state comes from the authors' buckling path; L and R from the field of the left (right) pattern at
180 deg, raised to b = 0.01 and lowered back to zero. All have no negative stiffness eigenvalue (exact count) and
|g| < 1e-8. A random search (the centre state plus random smooth perturbations, 3 amplitudes x 8 seeds) found in
addition one variant of the left peak (L', crease 2 bent the other way, 0.740 uJ above L, stable) and two
minima in which the ribbon passes through itself or a pad (excluded; the model has no self-contact). The
centre state relaxed in the authors' full-width model reproduces their logged energy after relaxation
(224.95463 against 224.95455 per atom, a difference of +0.00008, within the spread of their log over its last 0.05 s,
224.95439 to 224.95498; verification check F). The authors'
magnetisation table assumes 60 deg inclination for the centre state; the model gives 60.3 deg. (The ribbons of
the experiments, Fig. S1, have a different span; their centre peak is 2.6-2.8 mm high.)

### 2. The published switching

**The paper's way, damped dynamics.** The paper's switching comes from damped dynamics of the whole deposited
protocol: the field raised over 0.1 s at the start angle, held 0.15 s, rotated by 180 deg in 0.25 s, held 0.05 s,
rotated by another 180 deg in 0.25 s and held 0.05 s, with the authors' Langevin damping (damping time 0.1 ms) and
temperature. Here the same protocol was run at b = 0.01 for the four patterns together (`dynamics_batch.py`, time
step 200 ns, see Differences): the ramp, hold, first rotation and pause in one GPU run, and the second rotation and
the final hold in a second GPU run started from the positions saved at the end of the pause. That restart is not
exact: the velocities were not saved, so they start at zero and the thermostat noise is re-seeded; with a damping
time of one time unit the velocities forget their start within a few time units, and at the end of the pause the
left, right and centre states are within 0.0001 mm of their minima (flat: 0.04 mm). The second run took 861 s for
1.5e6 steps on a GPU shared with two other jobs (0.57 ms per step for the four patterns). The peaks of the kinetic
energy, against the authors' logs (which sample the field every 0.18 deg). Where `run.py` checks a peak, the value
compared is the one in `expected.toml`, the middle of the logged peaks of that switch; its tolerance, 15 deg (0.0015
in b), was written before the comparison, and no reason for its size is recorded. Field strength at the peak of
the ramp:

| Pattern | Switch | Authors' log | This model | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|---|
| left | ramp at 180 deg: C -> L | b = 0.00325 | b = 0.00343 | +0.00018 (+5.5 %) | none (not a check) | - |
| right | ramp at 180 deg: C -> R | b = 0.00343 | b = 0.00361 | +0.00018 (+5.2 %) | none (not a check) | - |
| centre | ramp at 2 deg: C -> R | b = 0.00847 (value compared: 0.008) | b = 0.00839 | +0.00039 (+4.9 %) from 0.008; -0.00008 (-0.9 %) from 0.00847 | 0.0015 (19 %): chosen here, no reason recorded | yes |

Field angle at the peaks of each rotation (no per cent: the zero of an angle is a convention):

| Pattern | Switch | Authors' log | This model | Difference | Tolerance and its reason | Within tolerance |
|---|---|---|---|---|---|---|
| left | rotation 1: L -> R | 6.7 and 4.1 deg (value compared: 5.4) | rising from 14.5 deg; peak in the pause (field stopped at 0 deg) | not measured: the peak comes after the field stopped | 15 deg: chosen here, no reason recorded | not decided |
| left | rotation 2: R -> C branch | -87.5 to -90.5 deg (value compared: -89) | -90.5 deg | -1.5 deg | 15 deg: chosen here, no reason recorded | yes |
| left | rotation 2: C branch -> L | -162.5 deg (small) | -154.8 deg (small) | +7.7 deg | none (not a check) | - |
| right | rotation 1: R -> L | 32.6 and 39.4 deg, a small one near 135 deg (value compared: 36) | 32.5 and 39 deg, a small event near 122 deg before | -3.5 deg (main peak 32.5 deg) | 15 deg: chosen here, no reason recorded | yes |
| right | rotation 2: L -> R | -129.4 to -141.1 and -149.2 deg (value compared: -135) | -132.1, -142.5 and -149.7 deg | +2.9 deg (main peak -132.1 deg) | 15 deg: chosen here, no reason recorded | yes |
| centre | rotation 1: R -> C | 72.4-73.5 deg (value compared: 73) | 76.2 deg | +3.2 deg | 15 deg: chosen here, no reason recorded | yes |
| centre | rotation 2: C -> L | 312.5 deg | 312.0 deg | -0.5 deg | 15 deg: chosen here, no reason recorded | yes |
| flat | all | no run in the archive; Fig. 2C: no change | no event | - | - | - |

The shapes at the ends of the stages (end of the hold, of the pause and of the final hold; this example's shape
measure) are L-R-L, R-L-R, R-C-L and C-C-C, those of Fig. 2 and S3. At the end of the final hold the left-magnetised
ribbon has its peak at x = -1.364 mm, 2.062 mm high, with the right segment on the substrate; the right-magnetised
one the mirror image (+1.364 mm); the centre-magnetised one its peak at -0.971 mm, 2.035 mm high, right segment on
the substrate; the flat one its peak at +0.024 mm, 2.377 mm high. The left ribbon passes through the C branch in the
second rotation (R -> C branch at -90.5 deg) and reaches L at -154.8 deg, in a small second event like the one in the
authors' log at -162.5 deg. The energies of the snaps (total kinetic energy at the peak; not checks, no tolerance)
differ from the authors' by -26 to +22 %: 64.1 against 62.3 code units (left, rotation 2), 87.4 against 71.9 (right,
rotation 1), 55.5 against 51.4 (right, rotation 2), 9.2 against 12.4 (centre, rotation 1); for the centre's rotation
2, 63.3 against 35.6 (+78 %), the authors' log being sampled every 0.18 deg across a narrower peak. The thermal
levels differ (0.16 against 4.4 code units) because the reduced model has about 1/40 of the authors' degrees of
freedom.

![Total kinetic energy against the field angle, this model and the authors' logs, with the quasi-static folds](dynamics.png)

| Part of the published result | Basis here |
|---|---|
| ramp, hold, first rotation, pause | full damped dynamics (first GPU run) |
| second rotation, final hold | full damped dynamics, resumed after the pause (second GPU run) |
| which states exist at each field, where they end | quasi-static following (below) |

Two earlier stand-ins for the second rotation are kept as checks. CPU windows that start at rest on the
quasi-static state a few degrees before each fold give the same peaks for the left (-90.5 deg; the window ends at
-98 deg in the C branch, before L is reached) and the right pattern (-132.0 against -132.1 deg); for the centre
pattern 310.8 against 312.0 deg: the window misses the creep of the soft C state that the full run shows before the
switch (at the end of the first rotation the centre state lags 0.038 mm behind its minimum, the flat one 0.11 mm,
the right pattern's L 0.0006 mm; the left ribbon is then mid-snap). The quasi-static protocol (below) gives the same
end shapes.

**Time step and damping**, tested on the centre's second-rotation switch with the window (from rest at 297 deg):
at 100 ns instead of 200 ns the peak stays at 310.8 deg (3.47e5 steps, 660 s; 200 ns is 70 % of the stability
limit of the scheme); with twice the friction (damping time 0.5 instead of 1 time unit) it moves to 316.2 deg.

**The landscape's way, quasi-statically** (`run.py`). The same protocol with the field changed slowly: each
state is followed as the field turns (continuation with a tangent predictor on the exact sparse Hessian) until
it disappears at a fold, where the ribbon slides downhill into the state it falls into. The shapes at the ends
of the stages are again those of the paper in all four cases. At the end of the first rotation the
quasi-static protocol and the damped dynamics are in the same minimum for the left, right and centre patterns
(the dynamic state at the end of the pause, relaxed at the field there, has the energy of the quasi-static one
to within 1e-3 code units, the tolerance of the check; the printed values agree to 1e-4). Where each state ceases to exist
(b = 0.01; "looks" is the shape just before the fold, by the creases that turn; energy released down to the
minimum the ribbon comes to rest in; run in 639 s):

| Pattern | Stage | Fold | Looks | Comes to rest in | Energy released |
|---|---|---|---|---|---|
| left | ramp at 180 deg | b = 0.00125 | L (the zero-field C branch) | L | 28 nJ |
| left | rotation 1 | 16.7 deg | L | R | 6.13 uJ |
| left | rotation 2 | -71.3 deg | R | the zero-field C branch (looks C) | 0.70 uJ |
| left | rotation 2 | -146.4 deg | L (C branch) | L | 11 nJ |
| right | ramp at 180 deg | b = 0.00125 | R (the zero-field C branch) | R | 28 nJ |
| right | rotation 1 | 131.2 deg | R | another R-looking branch | 13 nJ |
| right | rotation 1 | 61.8 deg | C | L | 0.13 uJ |
| right | rotation 2 | -113.4 deg | L | a C-looking branch, which ends at -113.7 deg | 0.18 uJ |
| right | rotation 2 | -113.7 deg | C | R | 0.66 uJ |
| centre | ramp at 2 deg | b = 0.00147 | C | R | 0.16 uJ |
| centre | rotation 1 | 66.0 deg | R | the C branch (left segment lifted; looks C from 83 deg) | 24 nJ |
| centre | rotation 2 | 300.3 deg | L (C branch) | L | 35 nJ |
| flat | all | none | | C throughout | |

The right pattern is the mirror image of the left one (the energy satisfies E_R(MX, -phi) = E_L(X, phi), checked
in `tests/test_magnetic_ribbon.py`), but its protocol is not: both rotate clockwise from 180 deg, so the right
ribbon meets the mirror images of folds that the left ribbon never meets (131.2, 61.8 and -113.4 deg are the
mirror images of the left pattern's folds at 228.8, 298.3 and 113.4 deg, met when the field turns the other way).

**Folds and kinetic-energy peaks.** A quasi-static fold and a dynamic peak are different quantities: the fold is
where the state the ribbon is in ceases to exist, the peak where the ribbon, already moving, is fastest. Every
dynamic peak comes after the fold of its switch, in the direction the field moves (dotted lines in the figure
above). The delay is a result of the dynamics (`run.py` prints this table; the main switch of each stage, largest
energy released; one time unit is 0.1 ms, in which the field turns by 0.072 deg or its strength grows by 1e-5):

| Switch | Fold | Peak, this model | Delay, this model | Authors' peak | Its delay after this model's fold |
|---|---|---|---|---|---|
| left, ramp: C -> L | b = 0.00125 | b = 0.00343 | 218 time units | b = 0.00325 | |
| right, ramp: C -> R | b = 0.00125 | b = 0.00361 | 236 | b = 0.00343 | |
| centre, ramp: C -> R | b = 0.00147 | b = 0.00839 | 692 | b = 0.008 | 653 |
| left, rotation 1: L -> R | 16.7 deg | 0 deg, in the pause | 294 (the field stopped 62 units before the peak) | 5.4 deg | 157 |
| left, rotation 2: R -> C branch | -71.3 deg | -90.5 deg | 267 | -89 deg | 247 |
| right, rotation 1: R -> L | 61.8 deg | 32.5 deg | 406 | 36 deg | 358 |
| right, rotation 2: L -> R | -113.7 deg | -132.1 deg | 256 | -135 deg | 296 |
| centre, rotation 1: R -> C | 66.0 deg | 76.2 deg | 142 | 73 deg | 97 |
| centre, rotation 2: C -> L | 300.3 deg | 312.0 deg | 163 | 312.5 deg | 170 |

(The authors' peaks are those of `expected.toml`; their logs contain no fold, so their delays are measured from this
model's folds.) What sets the delay: after the fold the ribbon leaves what is left of its valley, whose floor has
just become flat, slowly at first, against the Langevin friction of the input. For the centre ramp the lowest
stiffness eigenvalue of C falls linearly from 0.030 at b = 0 to 0.002 at b = 0.00147, where C ends and the ribbon
slides straight into R (156 nJ released); in the dynamics the left segment has moved down by 0.004 mm at b = 0.002
and by 0.02 mm at b = 0.004, and lands on the substrate (1 mm lower) at b = 0.0085. The authors' peak is at the same
strength as this model's; their log cannot locate the fold. Doubling the friction (above) moves the centre's
second-rotation peak from 10.5 to 15.9 deg after the fold, a delay 1.51 times longer; the rate at which the field
turns or grows was not varied here, so its part is not measured.

`run.py` tests that each fold comes before the dynamic peak of its switch (this model's and the authors'); there is
no tolerance between a fold and a peak. Its tolerance (15 deg, 0.0015 in b, written in `expected.toml` before the
comparison; no reason for these sizes is recorded) is used only between this model's dynamic peaks and the authors'.
The five angles compared differ by 0.5 to 3.5 deg, the centre ramp by 0.00039 in b (4.9 %, against 19 %; tables in
section 2). The left pattern's first rotation is
not decided by that comparison: this model's peak comes in the pause (t = 5062), after the field has stopped at 0
deg (t = 5000), while the authors' peaks come during the rotation, at 6.7 and 4.1 deg (t = 4907 and 4943).

### 3. The landscape as the field rotates

![Where each state exists as the field rotates, b = 0.01](windows.png)

Each zero-field state was carried to b = 0.01 at an angle where it survives and followed around the circle in
both directions until it disappears (`landscape_scan.py`, 445-560 s per pattern). In the figure, bars show where
each branch exists, ticks the folds (labelled with the state the ribbon falls into), and triangles the authors'
kinetic-energy peaks (their right-magnetised run mirrored onto the left pattern). At b = 0.01 the branches exist over these field
angles (counterclockwise, from +x towards +z; 90 deg points up, 270 deg down into the substrate):

| Pattern | C | L | R |
|---|---|---|---|
| left | 213.6 to 298.3 deg | 16.7 to 228.8 deg | -71.3 to 113.4 deg |
| centre | 59.7 to 300.3 deg | -66.0 to 119.0 deg | -119.0 to 66.0 deg |
| flat | all angles | -168.4 to 142.0 deg | -142.0 to 168.4 deg |

(For the left pattern C is carried to b = 0.01 at 270 deg; it does not survive the field raised at 180, 0 or 90
deg. The centre and flat patterns are their own mirror images, so their L and R windows are mirror images.)

This explains the three outcomes:

- *Left-magnetised*: with the field along -x only L exists, along +x only R. C exists only while the field
  points down (213.6-298.3 deg). The second rotation passes through it: R ends at -71.3 deg and the ribbon falls
  into the C branch (its energies agree with those of the C branch of the scan to 2e-8 code units at all twelve
  common angles from 216 to 288 deg), which it leaves for L at -146.4 deg (the authors' log has a small second
  event at -162.5 deg; in this model's full dynamics L is reached at -154.8 deg). So a field rotating between
  +-x leaves the ribbon in L or R. The C branch at 270 deg is
  reached from the zero-field C by raising the field there without a fold, so lowering the field slowly when it
  points straight down in the second rotation would leave this ribbon in C. This is a prediction of the reduced
  model, from quasi-static following; it is not tested by dynamics or by experiment, and the paper does not try
  it.
- *Centre-magnetised*: along -x only C exists; along +x both L and R exist and C does not, so the side is decided
  by how the field gets there: the 2 deg tilt of the start (C ends at b = 0.00147 and falls to R), and the
  rotation direction later (C ends at 300.3 deg and falls to L). So it reaches all three.
- *Flat-magnetised*: C exists at every field angle at b = 0.01, so a ribbon in C stays there whatever the
  rotation; L and R disappear only near -x (at 142.0 and -168.4 deg for L) and fall to C. The field can take this
  ribbon to C but never out of it.

**Barriers of the switches** (`barrier_path.py`). At each fold of the protocol path the state the ribbon is in
merges with a transition state. Half a degree before the fold (1e-4 in strength for the ramp) the transition state
was found next to the old state, from the normal form of the fold along the softest mode or, at the nearly
symmetric folds of the centre pattern where the cubic term of that form almost vanishes, by Newton steps that
climb out of the minimum along that mode (both ways; the lower saddle kept); exactly one negative eigenvalue
each. It was then followed towards the fold and away from it by Newton steps from a tangent prediction, with the
old state followed through the same fields (6 and 7.5 minutes for the two patterns on 4 CPU threads):

| Switch (fold) | Barrier of the old state at 0.025, 0.5 and 4 deg from the fold | How it vanishes | The saddle ends at |
|---|---|---|---|
| left, L -> R (16.7 deg) | 0.001, 0.072, 1.6 nJ; 15.6 nJ at 16 deg | as distance^1.5 (smooth fold) | followed to 32.7 deg, where its two paths end in L and R |
| left, R -> C branch (-71.3 deg) | 0.012, 0.39, 18 nJ; 57 nJ at 8 deg | not determined | -63.1 deg (the C branch ends at -61.7 deg) |
| left, C branch -> L (-146.4 deg) | 0.0007, 0.033, 1.0 nJ; 8.6 nJ at 12 deg | not determined | -131.2 deg, where L ends (-131.25 deg) |
| centre, ramp C -> R (b = 0.00147) | 0.24 nJ at 5e-6 and 2.6 nJ at 1e-4 before the bracketed fold | not determined | zero field: 155 nJ above C, its paths end in C and R |
| centre, R -> C branch (66.0 deg) | 0.019, 0.69, 20 nJ | not determined | 59.74 deg, where the C branch ends (59.74 deg) |
| centre, C branch -> L (300.3 deg) | 0.027, 0.56, 11 nJ | not determined | 294.0 deg, where L ends (294.0 deg) |

![Barriers of the switches against the distance from the fold](barriers.png)

At every fold the barrier goes to zero. How it does so is shown for one fold only (`barrier_path.py --fit`
prints the fits). Near a smooth fold the square of the transition state's unstable eigenvalue is linear in the
distance and the barrier vanishes as the distance to the power 3/2. At 16.7 deg both hold: the eigenvalue
squared is linear (zero at 16.679 deg, inside the fold's bracket of 16.634-16.688 deg) and the barrier exponent is
1.51 for the best-fitting fold position and 1.55 at 16.679 deg. At the other five folds the two do not agree. For
four of them the line through the eigenvalue squared of the three points nearest the fold reaches zero outside the
fold's bracket (at 300.3 deg the eigenvalue squared over the distance changes 69-fold between 0.025 and 0.25 deg);
for the centre ramp it reaches zero inside the bracket, but the barrier exponent there is 1.33. The exponent also
moves by 0.3-0.8 when the fold is placed at either end of its 0.03-0.09 deg bracket (1.43-1.98 for the left
pattern's R -> C, whose switch peels the left segment off the substrate where the adhesion force is cut off
discontinuously). For these five the exponent is not determined. For the centre ramp the eigenvalue of C
falls linearly with b, as for a slightly unfolded pitchfork (the pattern is nearly symmetric at 2 deg). Where it
could be followed that far, the transition state ends at the fold where the new state
appears (at 59.74, 294.0 and -131.2 deg above): between the two folds both states exist and the switch has
hysteresis; beyond them only one exists. Without
a field the centre peak is 155 nJ deep (the transition state towards R, followed down from the ramp's fold), while
R and L sit 0.141 uJ higher behind barriers of only 14 nJ.

**Random search at a field.** At b = 0.01 and 60 deg (left pattern), where L and R both exist, the centre state
plus random smooth perturbations (3 amplitudes x 8 seeds, as without a field) relaxed at that field: 22 of 24
starts reach R (the state carried there, to 5e-11), one an R-like minimum 3.65 uJ above R and 0.23 mm from it,
and one a minimum in which the ribbon passes through itself (excluded). L, which exists there 4.26 uJ above R, is
not reached from these starts (`states.py --search left 0.01 60`, 454 s).

**Smallest field that removes a state** (`threshold.py`: bisection in b, each trial a full rotation followed by
continuation):

| Pattern, state, rotation | Survives the whole rotation at | Removed at | Where it ends and falls to |
|---|---|---|---|
| left, L, clockwise from 180 deg (the protocol) | b = 0.0005 | b = 0.0008 | -51.4 deg, to C; from b = 0.0011 to R (-25.3 deg; 7.7 deg at 0.00525, 16.7 at 0.01, 63.0 at 0.02) |
| left, L, either way from 180 deg | b = 0.0005 | b = 0.0008 | 269.9 deg (field pointing down), to C |
| left, R, clockwise from 0 deg (the protocol) | not even at b = 0.0005 | | at b = 0.01: -71.2 deg, to C |
| flat, C, either way from 180 deg | b = 0.0494 | b = 0.0522 | 348.1 deg, to R |

L and R are held without a field by barriers of only 14 nJ, so a tenth of the authors' field or less removes them;
C of the flat-magnetised ribbon needs five times the authors' field (2.5 times the paper's stated 0.02), in line
with the small bias the flat magnetisation can exert on the shape (section 4). In the reduced model a weak field
pointing down takes the left-magnetised ribbon from L to C (b = 0.0008), which the protocol of the paper never
does; this is a quasi-static prediction, not tested by dynamics or by experiment.

**The paper's stated field, b = 0.02** (`run.py --b 0.02`, 566 s). The shapes at the ends of the stages are again
those of Fig. 2 and S3 for all four patterns. The right-magnetised ribbon switches directly from L to R at b = 0.02, while it passes through C at b = 0.01. The centre-magnetised ribbon has two additional folds that preserve the state. Most fold angles shift by less than 8 deg:

| Fold | b = 0.01 | b = 0.02 |
|---|---|---|
| left, L -> R | 16.7 deg | 63.0 deg |
| left, R -> C branch | -71.3 deg | -70.5 deg |
| left, C branch -> L | -146.4 deg | -154.4 deg |
| right, R -> L | 61.8 deg | 59.2 deg |
| right, L -> R | -113.4 deg | -110.5 deg |
| centre, ramp C -> R | b = 0.00147 | b = 0.00149 |
| centre, R -> C branch | 66.0 deg | 63.7 deg |
| centre, C branch -> L | 300.3 deg | 302.4 deg |

The exception is the left pattern's L -> R, 46 deg earlier at b = 0.02. (The deposited logs ran at b = 0.01, as
they echo, so they cannot tell which value was used for Fig. 2.)

### 4. Why each magnetisation reaches the shapes it does

**What the field can tell apart.** The magnetic energy is linear in the positions, so for a given shape it is
exactly -b m_S . n(phi), with m_S = sum_a c_a (x_a, z_a) the effective moment of the shape in that magnetisation
pattern. The largest bias a field of strength b can put between two shapes is b |m_S1 - m_S2|
(`results/moments.json`; code units, energy per unit b):

| Pattern | m_C | m_L | m_R | \|m_L - m_C\| | \|m_R - m_C\| | \|m_R - m_L\| |
|---|---|---|---|---|---|---|
| left | 4.67e6 at 178.7 deg | 6.93e6 at -178.6 deg | 2.00e6 at 121.8 deg | 2.27e6 | 3.95e6 | 6.16e6 |
| centre | 6.96e6 at 180 deg | 4.99e6 at -178.5 deg | 4.99e6 at 178.5 deg | 1.97e6 | 1.97e6 | 0.27e6 |
| flat | 4.87e6 at 180 deg | 4.80e6 at -180 deg | 4.80e6 at 180 deg | 0.07e6 | 0.07e6 | 0.006e6 |

- *Left-magnetised*: m_C and m_L point nearly the same way (178.7 and 181.4 deg) and L's is larger. A field
  that favours C over L points into the right half (along m_C - m_L, at 6.9 deg, give or take 90 deg), and over
  most of that half it favours R even more (m_R - m_C = 3.95e6 at 23.8 deg): a strong field switches the ribbon
  between L and R, whose moments differ most. Only a field pointing down, where C and L differ little along it
  and R is disfavoured, leaves room for C: that is where the C branch exists (section 3).
- *Centre-magnetised*: L and R have nearly the same moment (difference 0.27e6), while C's differs from both by
  1.97e6. The field along -x holds C, along +x it drives C away, and whether the ribbon goes to L or R is
  decided by the side the field turns to (the 2 deg bias of the code at the start, the rotation direction
  later). So it reaches all three.
- *Flat-magnetised*: all three moments are nearly equal; at b = 0.01 the field can bias C against L by at most
  729 code units (0.07 uJ), less than the energy difference of the two states without a field (0.14 uJ). The
  reason is geometric: a uniform remanence along the ribbon gives, by the divergence theorem, a magnetic energy
  that depends only on the faces with a normal along the ribbon, i.e. the fixed pads and the six step faces
  where a segment meets a half-thickness crease (`tests/test_magnetic_ribbon.py` checks that all other nodes
  carry no magnetic force). The field acts only through the short creases.

### 5. Methods side by side

`methods_run.py` seeks the transition state between two stable states at one field, with every result refined by
Newton on the exact sparse Hessian and accepted only with exactly one negative eigenvalue. Cost is counted the same
way for all: one unit per energy or gradient evaluation or Hessian-vector product, and 22 per Hessian (11 colours
x 2 unknowns per node); the sparse LU factorisations and shift-and-invert solves of Newton and of route (c) are not
counted. Wall times were measured on a shared, loaded machine (4 threads per job) and are not comparable between
runs; the cost column is. The settings of (a) and (b) were fixed before any run, as in the other examples:

- (a) the simplified string of `reconfig.jax`: 12 images on the straight line between the two states in the
  unknowns (seeds 1-2 with random smooth perturbations), 40 iterations of 50 L-BFGS steps, step caps 0.1, 0.03,
  0.01, no preconditioning; then the climb from the highest image, warm-started at the string's tangent;
- (b) the climb from the first state after a random kick of 0.05;
- in both, the climb's softest mode is refreshed every 100 steps by at most 300 Rayleigh-quotient iterations
  (no exact Hessian: `plan=` not given), on a Hessian whose eigenvalues span 0.03 to 2.7e6; steps follow L-BFGS on
  the modified force, capped at 0.02, at most 10,000 steps; the climb stops at the first step whose energy is
  infinite (an inverted element) and returns that point;
- (c) the state is followed to its fold, the saddle is found next to it by Newton steps with the exact Hessian, and
  followed back by Newton steps from a tangent prediction, with steps shortened before infinite energy.

So (c) had the exact Hessian and step control that (a) and (b) did not; the comparison is of these settings.

| Case | Method | Found (of seeds) | Barrier from the first state | Cost (evaluations) | Wall time | Why the run stopped |
|---|---|---|---|---|---|---|
| field: left, b = 0.01, 60 deg, L <-> R | (a) string + climb | 0 of 3 | | 36,075-66,154 | 102-207 s | the string stayed near the straight chain (seed 0: highest image 23 uJ above L, 12 negative eigenvalues); the climb reached infinite energy after 892-8,073 steps; Newton from the highest image stopped after 40 steps 19-24 uJ above L |
| | (b) climb from L | 0 of 3 | | 1,069-1,221 | 7-8 s | infinite energy after 387-394 steps |
| | (c) the saddle from L's fold (16.7 deg), followed back to 60 deg | 1 of 1 | 117.9 nJ | 26,134 | 80 s | |
| no field, C <-> L | (a) string + climb | 0 of 3 | | 71,601-71,720 | 176-255 s | the climb used its 10,000 steps without converging; Newton from its end did not converge in 40 steps (2 seeds) or fell back to C (1 seed) |
| | (b) climb from C | 0 of 3 | | 412-1,850 | 5-10 s | infinite energy after 189-984 steps |
| | (c) the saddle from C's fold under the left pattern's field at 180 deg (b = 0.00125), followed down to b = 0 | 1 of 1 | 155.1 nJ | 16,662 | 55 s | |
| field: left, b = 0.01, 60 deg, L <-> R | (b') climb from L with exact modes and step rejection | 0 of 1 | | 10,598 | 53 s | used its 10,000 steps without leaving L's basin (lowest eigenvalue still +0.28 at the end; one stretch rejected); Newton returned to L |
| no field, C <-> L | (b') climb from C with exact modes and step rejection | 0 of 1 | | 10,588 | 61 s | the same: lowest eigenvalue still +0.030 at the end, one stretch rejected; Newton returned to C |

Route (c) for the zero-field case and the barrier path of the centre pattern's ramp reach the zero-field saddle from
different folds (different patterns, field angles and sides, C <-> L and C <-> R) and give the same saddle energy to
1e-8 code units, as the mirror symmetry of the field-free energy requires.

Run once per case after the review of these settings, the climb (b') takes its softest mode from the exact sparse
Hessian at every refresh (`reconfig.jax.climb` with `hessian=`) and rejects a stretch of steps that reaches infinite
energy (back to the last point of finite energy, step cap halved). It no longer reaches infinite energy, but in
10,000 steps of at most 0.02 (then 0.01) it does not leave the basin of the state it starts from. So with these
settings neither (a) nor (b) reached the transition state; better starting paths and longer climbs were not tried.

Not tried: a string or elastic band started from a better path (through the states of the quasi-static protocol,
or interpolated in crease angles) and preconditioned by the end states' Hessian; a climb only from an image whose
index is close to 1.

## Not done, and open

- **Restart of the second GPU run.** It started from the positions saved at the end of the pause, with zero
  velocities and a new thermostat seed, not from the full state; a run of the whole protocol in one piece (4.25e6
  steps at 200 ns, about 40 minutes on the shared GPU) was not made.
- **Full width under field.** The one-element-wide field stage is tested in the authors' field-stage freedom (27
  elements, y frozen, x and z free) at the zero-field minima only (check G). Saddles, folds and the dynamics under
  field were not computed in full width, so the fold angles, barriers and switch angles are those of the reduced
  model.
- **Time step.** 200 ns is 70 % of the stability limit; one switch was compared at 100 ns (same peak angle), the
  others not.
- **What sets the delays.** Doubling the friction lengthens one delay 1.51 times; the rotation and ramp rates were
  not varied.
- **Transition states by the string method and the climb.** With the settings of section 5 they did not reach the
  transition states of this ribbon; better starting paths, preconditioning and longer climbs were not tried. The
  transition states here come from the folds.
- **How the barriers vanish** is determined for one fold (16.7 deg) only; for the other five the exponent is not
  determined (section 3).
- **Adhesion cutoff.** The authors' wall cuts the adhesion force off discontinuously; near that cutoff Newton
  stops at |g| < 0.05 instead of 1e-6 (see Differences).
- **Predictions** (C reached by the left-magnetised ribbon under a weak downward field, or by lowering the field
  while it points down; thresholds) are quasi-static results of the reduced model, not tested by dynamics or by
  experiment.
- **Self-contact** is absent from the model (as from the authors'); the states used here do not pass through
  themselves (checked), but paths far from them might.

## Differences from the paper and from the authors' code

- **Field strength.** The deposited inputs set B~r B^a/(mu0 G) = 0.01 (`variable bmax`, echoed in the three
  logs); the methods text gives 0.02. Both refer to the same normalisation (the deposited force files correspond
  to B~r B^a/(mu0 G) = 1). Which value was used for Fig. 2 cannot be decided from the archive. Here the
  comparison with the deposited logs uses 0.01; the stage-end shapes are the same at 0.02 (quasi-static
  protocol).
- **Adhesion parameters.** The deposited input uses eps = 2.5e-11 J, sigma = 0.01 mm, rc = 0.1 mm (0.25, 0.10,
  1.0 in the code's units of 1e-10 J and 0.1 mm); the methods text gives values ten times larger. With the node
  density of the deposited mesh, the deposited values give an adhesion energy of 29 mJ/m^2 in the model; the
  methods text states 36 mJ/m^2. This example uses the deposited values.
- **Start state.** All three published runs start from the centre peak (indenter at the middle); the paper says
  the indenter set the start state. The left and right peaks of Fig. 2A and S3 are reached by the field.
- **Flat-magnetised run.** Not in the archive; run here with the left-magnetised protocol (start 180 deg,
  clockwise), the field directions drawn in Fig. 2C.
- **Text and figure.** The sentence on p. 3 ("Further clockwise rotation returns the ribbon structure to the
  right-peak state") names the right-peak state after the second clockwise rotation; Fig. 2A, its caption and the
  deposited snapshot show the left-peak state. This example compares with the figure.
- **"K = 10 G" is the coefficient of (ln J)^2 / 2**, as in the code (called lambda there); the small-strain bulk
  modulus of this energy is K + 2G/3.
- **Reductions made here** (see above for their tests): one element across the width, x and z shared across
  the width in the field stage (tested at the zero-field minima only), width-symmetric buckling; the buckling
  stage done quasi-statically; dynamics at 200 ns, which is 70 % of the stability limit of the scheme (285 ns, from
  the highest frequency of the compressed flat state); the authors use 50 ns. A window of the centre's second-rotation switch at 100 ns gives the same peak angle as at 200 ns (310.8 deg);
the other switches were not compared across time steps.
- **Discretisation of the authors' model** (kept): on their 0.03 mm mesh the segments are 1.3 % and the creases
  5.1 % softer in bending than the continuum (verification/magnetic_lattice, check D).
- **No self-contact** in the model (nor in the authors'): parts of the ribbon can pass through each other or
  through the pads. Minima found by the random search that do so are excluded.
- **Adhesion wall cutoff.** `fix wall/lj93` shifts the energy to zero at the cutoff but not the force, which
  jumps by about 0.01 per node there. Newton cannot always reach |g| < 1e-6 with a node next to the cutoff; the
  solvers here stop when steps and energy changes vanish with |g| < 0.05, and a continuation step that cannot
  be completed is tested by sliding downhill (a fold only if the energy drops by more than 1 code unit).

## Files

| File | Content |
|---|---|
| `SETUP.md` | every value of the model, loading and protocol with its source; differences paper / code |
| `ribbon.py` | the mesh (the authors' x-planes and layers), boundary conditions, magnetisation table, energy |
| `states.py` | the three states without a field; random search (also at one field, `--search`) |
| `run.py`, `expected.toml` | the protocol quasi-statically, compared with Fig. 2/S3, the authors' logs and this model's dynamics |
| `landscape_tools.py` | continuation of states (tangent predictor), folds, downhill paths, the quasi-static protocol |
| `landscape_scan.py` | where each state exists around the circle of field angles |
| `barrier_path.py` | transition states, paths and barriers of the switches on the protocol path |
| `threshold.py` | smallest field strength that removes a state |
| `dynamics.py`, `dynamics_batch.py`, `dynamics_window.py`, `dynamics_run.py`, `dt_check.py` | the authors' damped dynamics: all stages vectorised (GPU; resumable after the pause), single windows (CPU; other time step or damping), time-step check |
| `saddles.py`, `methods_run.py` | transition states from the folds (normal form or Newton climb, then Newton following); survey methods with evaluation counts |
| `solvers.py` | Newton with the exact sparse Hessian (minimisation with a shift, stationary points, index) |
| `figures.py` | the figures |
| `results/` | results of every script (JSON, NPZ); `authors_logs_field_stage.json` holds the kinetic and potential energy of the authors' three logs in the field stage |
