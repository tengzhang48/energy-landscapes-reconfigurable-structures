# Inflatable origami: the energy landscape of one bistable unit

Melancon and co-workers design closed origami shapes from stiff triangular facets joined by flexible hinges.
The facets fit together without strain in a flat and in an expanded shape, and not in between. Inflated with
water, centimetre-scale prototypes of some designs show a region of negative pressure (Designs II-B, III-C) and
others do not (Design I-A). At the metre scale the paper builds an arch from units of Designs III-C and III-C′,
cut and joined by rectangular facets (Fig. 3), and a shelter that merges a Design I layer with Design IV layers
(Fig. 4); the shelter's folded state is the expanded compatible state of its layers and its inflated state their
initial state, the reverse of the III-C unit. The paper argues that the energy has "two local minima ...
separated by an energy barrier" (p. 546), computes the geometry in closed form and measures pressure–volume
curves; it contains no mechanical model, no transition state and no path.

This example checks the closed-form geometry against the paper's numbers and figures (Part 1). It builds an
elastic model of one closed unit, the centimetre III-C unit of Fig. 2e, j (one of the two unit types of the
arch), and of the I-A and II-B units, and computes their landscapes: the stable states, the transition state,
the minimum energy path, the barriers, which designs are bistable for which hinge properties, the
pressure–volume curve under volume control, the pressures at which a state disappears under pressure control,
and what the paper's inflation constraint h means for the path (Part 2). It compares methods for the transition
state (Part 3). The arch, Designs IV and the shelter are not modelled.

Source: D. Melancon, B. Gorissen, C. J. García-Mora, C. Hoberman, K. Bertoldi, *Nature* 592, 545–550 (2021),
doi:10.1038/s41586-021-03407-4, and its Supplementary Information (SI, pages "N of 31").

```bash
python examples/inflatable_origami/run.py            # Part 1, model checks, Part 2 at kappa = 1e-6 (about 22 min)
python examples/inflatable_origami/run.py --quick    # the same with Part 2 for III-C only (about 5 min)
python examples/inflatable_origami/run.py --plot     # also the figures (python plots.py redraws them from results/)
python examples/inflatable_origami/scans.py          # kappa_c, rho and rest checks, path comparison, downhill finish, pressure curves (about 20 min)
python examples/inflatable_origami/rest_map.py       # stable states over (kappa, rest), six designs (about 70 min)
python examples/inflatable_origami/methods.py        # transition-state methods side by side (about 28 min)
python examples/inflatable_origami/estimate.py --grid; python examples/inflatable_origami/estimate.py --compare film
python examples/inflatable_origami/estimate.py --compare calibrated; python examples/inflatable_origami/estimate.py
                                                     # estimated inputs: 10 min, 17 min, 2 min, then the tables
python examples/inflatable_origami/run.py --design III-C --kappa 3e-5   # one parameter at a time (DEMO.md)
```

Times are wall times on one core of a shared, loaded machine. Everything runs on the CPU with one BLAS thread.
Every `run.py` run ends with the number of check lines that failed, names them, and exits with code 1 if any did.
The three lines for the printed II-B angles (Δmax, V_c and log h = 0, Part 1) fail in every run: they are open
differences from the paper, so a run ends with "3 of N check lines failed" and exit code 1 unless another line
fails as well.
`rest_map.py` takes design names, so the designs can run in separate jobs. [SETUP.md](SETUP.md) gives every input
with its place in the paper and the choices the paper leaves open; [DEMO.md](DEMO.md) is the one-page version for
a general reader.

## The problem as modelled

![Design III-C as modelled: a building block, the unit flat and closed, one hinge with its springs, how the unit is held and loaded](setup.png)

Design III-C as the model sees it (lengths in ‖AB‖ of triangle 1): (a) one building block, seen from above, and
the misfit Δ that the incompatibility makes; (b) the unit folded flat and closed; (c) one hinge with its
stretching and bending springs and the ratio κ; (d) how it is held (facet 0, the rigid motions only) and loaded
(the water volume inside is prescribed, the pressure follows), with the coordinate V/V_c of the landscape pictures.
The same in a table: [SETUP_CARD.md](SETUP_CARD.md).

![The computed III-C unit at five moments of filling, and the same states on the energy and pressure curves](snapshots.png)

The computed unit at five moments while water is pumped in (κ = 10⁻⁶, rest = 0): flat, largest pressure, the
transition state, deepest suction, open; the numbers mark the same states on the energy and pressure curves.
Both figures: `python examples/inflatable_origami/plots.py --setup` (about 9 s; also drawn by `run.py --plot`).

## The model

- **Closed-form geometry** (`geometry.py`): SI Eqs. 1–15 for one triangle turned about its edge BC, and SI
  Eqs. 33–40 for Designs I–III, transcribed in NumPy. Lengths in ‖AB‖ of triangle 1.
- **Elastic unit** (`model.py`, JAX): every facet has its own three nodes; facet edges are springs
  (k_f/2) L0 ε²; along every hinge the two facets' copies of the edge are tied by a distributed zero-length spring
  (k_s/2) ∫|gap|² ds (hinge stretching, the same in every direction); every hinge has a rotational spring
  (k_b/2) L0 (θ − θ0)², with θ0 = rest × (the fold angle of the deployed state): rest = 0 means hinges free of
  moment in the flat state, rest = 1 in the deployed state. The volume is that of the surface through the mean
  vertex positions; pressure enters as −pV. Designs I and II have 16 facets (138 unknowns), Designs III 8 facets
  (66 unknowns); rigid motions are removed by holding facet 0. Gradients and Hessians are exact (automatic
  differentiation).
- **Inputs not in the paper**: κ = k_b/(k_s‖AB‖²), hinge bending against hinge stretching; ρ = k_f/(k_s‖AB‖²),
  facets against hinges; and the rest angle. ρ = 10³ throughout (10² and 10⁴ tested). κ and rest decide which
  designs are bistable (Part 2, section 2). The pictures and most numbers use κ = 10⁻⁶ and rest = 0, a choice made
  inside the region of (κ, rest) where the model gives the measured classification. Energies in k_s‖AB‖³
  (k_s is per unit hinge length and per unit gap area, N/m²), pressures in k_s, volumes in ‖AB‖³ or as V/V_c, with V_c the closed-form volume of the expanded state.

**Checks of the model** (run.py, PASS within the tolerance given). Two facets folded by 0.3 rad about their
hinge: E = (k_b/2) L θ² to 4e-16 relative; a uniform gap d: E = k_s L |d|²/2 exactly; a gap growing linearly along
the hinge: k_s L |d|²/6 to 2e-16 (tolerance 1e-12 relative: rounding). For I-A, II-B and III-C: the flat state
carries no energy and no volume; the expanded compatible state carries no stretching (below 4e-28; tolerance
1e-20) and its volume equals the closed form of SI Eqs. 5, 33, 38 to 1.4e-15 relative (tolerance 1e-12); a random
rigid motion changes the energy by at most 5e-15 relative (tolerance 1e-12); gradient and Hessian agree with
central differences (step 1e-6) to 1e-10 relative (tolerance 1e-6).

## Part 1: the published geometry

Values marked "read" are read from the paper's figures: positions measured on the pages rendered at 300 dpi,
with the axes calibrated on the frame lines and tick marks; the tolerance is 3 pixels. Printed design angles are
rounded (I-A to 1°, II-B and III-C to 0.1°), so a printed result is compared within the range its inputs' rounding
allows ("rounding box", computed here with α(2) following α(1) as each design family requires), plus its own
rounding. `expected.toml` gives every value, tolerance, reason and source. Each table below holds one quantity.

**Largest incompatibility Δmax/‖AB‖** (closed form, Eqs. 3, 34, 39; every facet counted, SETUP.md point 3b).

| Design | Paper (where) | Here | Difference | Tolerance (reason) | Status |
|---|---|---|---|---|---|
| III-C (printed angles) | 9.93e-2 (p. 548) | 9.934e-2 | +4.1e-5 (+0.04 %) | 4.5e-3: rounding box of the angles [0.0950, 0.1038] | PASS |
| I-A on log h = 0 at α(1) = 22° (I-A*) | 2.67e-2 (p. 547) | 2.749e-2 | +7.9e-4 (+3.0 %) | 8.5e-4: α(1) = 22° ± 0.5° on log h = 0 gives [0.0267, 0.0283] | PASS, at the edge: the printed value is the lower end of the range (α(1) = 21.5°) |
| II-B (printed angles) | 8.58e-2 (p. 548) | 1.229e-1 | +3.71e-2 (+43 %) | 8.9e-3: rounding box [0.1142, 0.1318] | FAIL |
| II-B* (on log h = 0 at α(1) = 45°, chosen here) | 8.58e-2 (p. 548) | 8.588e-2 | +8e-5 (+0.1 %) | not like for like: not the printed angles | — |
| II-B43.6 (on log h = 0 at the printed α(1) = 43.6°) | 8.58e-2 (p. 548) | 8.496e-2 | −8.4e-4 (−1.0 %) | not like for like: β(1), β(2) moved to reach log h = 0 | — |

**Volume of the expanded state V_c/‖AB‖³** (closed form, Eqs. 1, 33, 38) against the end of the Δ–V curves of
Figs. S11c–S13c (read).

| Design | Paper (where) | Here | Difference | Tolerance (reason) | Status |
|---|---|---|---|---|---|
| III-C | 0.0475 (Fig. S13c, read) | 0.04754 | +3.5e-5 (+0.07 %) | 0.0010: reading and rounding box | PASS |
| I-A* | 0.1000 (Fig. S11c, read) | 0.1013 | +0.0013 (+1.3 %) | 0.0028: reading and α(1) ± 0.5° | PASS |
| II-B (printed angles) | 0.0840 (Fig. S12c, read) | 0.0909 | +0.0069 (+8.2 %) | 0.0016: reading and rounding box | FAIL |
| II-B* | 0.0840 (Fig. S12c, read) | 0.0843 | +0.0003 (+0.4 %) | not like for like | — |
| II-B43.6 | 0.0840 (Fig. S12c, read) | 0.0861 | +0.0021 (+2.5 %) | not like for like | — |

II-B* is chosen here as the boundary design closest to the printed Δmax. At the printed α(1) the boundary design
(II-B43.6: β(1) = 24.86°, β(2) = 31.37°) is 1.0 % below the printed Δmax and 2.5 % above the V_c read from Fig.
S12c, outside that reading's tolerance (0.0016). The 0.1 % agreement of II-B* therefore follows from the choice of
α(1) = 45°. The choice changes little else: the stiffness above which the expanded state is lost differs by 0.2 %
between the two (4.26e-6 and 4.27e-6, Part 2), the barriers at κ = 10⁻⁶ by at most 0.4 % (Part 2, section 1).

**β(2) from the angle relations** (Eqs. 36, 37, 40): III-C 40.52° (printed 40.6°, rounding box [40.23, 40.81]),
II-B 33.31° (33.5°, box [32.87, 33.76]), I-A 14.47° (14°, box [11.6, 17.1]): PASS. With the edges joined as the
text says, ‖AB(1)‖ = ‖AC(2)‖, Eqs. 37 and 40 do not give equal compatible heights; with ‖AB(2)‖ = ‖AC(1)‖ they do
to 1e-15 (SETUP.md point 3a).

**The inflation constraint log h = 0 of II-B** (SI p. 12): with the printed angles h runs over [0.700, 0.995]
over the rounding box and every scaling of the Δ axis against the V axis in the arc length ([0.735, 0.807] with
the Euclidean arc length used here), so h < 1 and log h < 0 (expanded state after the largest volume): FAIL. h = 1
does not depend on the unstated arc-length metric (it says the expanded state is at the largest volume), so this
is like for like.

**Sign of log h for the two triangles of Fig. 1 and for III-C**: negative for (30°, 50°), positive for
(30°, 33°) and for III-C, for every scaling of the Δ and V axes in the arc length: PASS. The magnitudes cannot be
compared like for like (the metric and the base of the logarithm are not stated): with log10 of the Euclidean arc
length in (V/‖AB‖³, Δ/‖AB‖) we get −0.356, +0.098 and +0.282 (printed −1.46, 0.322, 0.544). For (30°, 50°), no
scaling of the axes gives h below 0.412 (log10 −0.385, ln −0.886, log2 −1.278), so −1.46 is out of reach of any
arc-length ratio on this curve; the colour of the paper's own map (Fig. S5e) at (30°, 50°) is that of −0.70.

**Fig. 1d, read** (triangles (30°, 50°) and (30°, 33°)), closed form against the reading: w_c 0.7576 against
0.7564 and 0.3377 against 0.3336; height at the largest volume of (30°, 50°) 0.5417 against 0.5450; largest volume
2.483e-2 against 2.494e-2 and 1.387e-2 against 1.396e-2; largest Δ of (30°, 50°) 6.930e-2 against 6.95e-2: PASS
(3 px). A second calibration of the same page on the tick marks (zero 1 px to the left) moves each reading by up
to 0.0021 and keeps them within 3 px. The height at the largest volume of (30°, 33°) is at the reading limit: the
dotted line reads 0.3761 and 0.3782 with the two calibrations, the closed form sin 33°/√2 is 0.3851, 2.9 to 3.8 px
away; reported as a difference, not established. Figure: `geometry.png`.

**Fig. 2i** (`sample_fig2i.png`): 1,500 random geometries per family instead of 500,000. On the boundary log h = 0
with two sectors, the largest Δmax of Designs I is 4.78e-2 (at α(1) = α(2) = 45°) and of Designs II 8.65e-2 (at
α(1) = 47.5°), from a scan of α(1) in 0.5° steps; the paper's I-A (2.67e-2) is on the boundary but is not its
maximum, II-B (8.58e-2) is 0.8 % below it.

**Measured pressure–volume curves (Fig. 2j, read; `results/fig2j_read.csv`).** Each curve is shifted along V in
the figure; volumes below are from the start of each curve. III-C: peak 0.96 kPa at 3.6 ml, p = 0 at 6.4 ml,
lowest −2.85 kPa at 8.5 ml, p = 0 again at 10.4 ml. II-B: p = 0 at 25.0 ml, lowest −0.50 kPa at 34.1 ml, p = 0 at
40.0 ml. I-A: rises monotonically to the top of the axes (4 kPa) 9.3 ml after its start. Reading accuracy 0.3 ml
and 0.05 kPa. Two plotted markers hide the III-C curve: the open start marker (0 to 1.2 ml) and the start marker of
the II-B curve, which sits on the descending zero of III-C. Bridged by straight lines, the descending zero moves to
6.2 ml and the two lobes become 4.10 and 7.37 mJ (3.88 and 7.28 mJ as traced). Fig. S23 shows the means of three
specimens of the same designs and differs (II-B lowest −0.78 kPa).

## Part 2: the landscape

All numbers at κ = 10⁻⁶, ρ = 10³, rest = 0, unless stated. Energies in k_s‖AB‖³, pressures in k_s. Main
figure: `landscape_III-C.png` (energy along the deployment, pressure while filling, barriers under pressure, and
the three shapes); `landscape_II-B.png`, `landscape_II-Bstar.png` and `landscape_II-B43.6.png` for the II-B
designs.

![III-C: energy along the deployment, pressure while filling, barriers under pressure, three shapes](landscape_III-C.png)

### 1. Stable states, transition state, path and barriers

**III-C** has two minima, flat (E = 0) and expanded (E = 8.98e-6, V/V_c = 0.999, smallest Hessian eigenvalue
1.65e-3), and between them a transition state with one negative Hessian eigenvalue (−8.47e-4; the next two are
+1.26e-2 and +3.78e-2): E = 7.362e-5 at V/V_c = 0.803, |grad| 4e-12. Sliding downhill from it (the minimum energy
path, `reconfig.jax.descent`) ends in the expanded minimum on one side; on the other the descent stops at its step
limit (4,000 × 10 steps) at V/V_c = 0.14 (E = 0.003 E_TS), and a relaxation from there ends in the flat minimum. The
highest energy on that path is the transition state's. At the transition state 94 % of the energy is hinge stretching (6.94e-5) and 6 % hinge bending
(4.2e-6); facet stretching is 1e-4 of it. Randomly perturbed shapes (4 seeds, three starting shapes) relaxed for
III-C: all 12 end in one of the two minima (the flat and the compatible starts in their own, the half-open starts
in the flat one); no other stable shape was found.

**II-B, II-B* and II-B43.6** have the same two minima and one transition state each, with lower barriers (table
below). Their descents from the transition state stop at the step limit on both sides. Where they stop changes with
differences in the transition state far below its tolerance, because the explicit descent zigzags across the
stiff directions (in `results/run_default.json` the flat sides stop at V/V_c = 0.67, 0.72 and 0.79, at 0.31, 0.53
and 0.71 E_TS; with the saddle refined from another start they stopped at 0.56, 0.80 and 0.75). From there, run.py continues
downhill: a relaxation (L-BFGS, then Newton), or, where it does not converge (the flat sides of II-B* and II-B43.6),
about 14,400 further L-BFGS iterations and then Newton. Every step of these lowers the energy, and they end in the
flat minimum on one side and in the expanded minimum on the other, for all three (end points within 3e-9 of the
minima). The last part of such a path is a descending sequence of points, not the steepest-descent path. The
volume-controlled path also joins each transition state to the flat state with the energy falling monotonically
(every step converged, p > 0 at every volume below the transition state's).

**I-A and I-A*** have only the flat minimum at κ = 10⁻⁶, rest = 0: the energy at fixed volume rises all the way to
the expanded shape and no transition state exists. Below κ_c (section 2) I-A has both minima: at κ = 3 × 10⁻⁷
(`run.py --design I-A --kappa 3e-7`) the saddle has E = 4.72e-6 at V/V_c = 0.965 (one negative eigenvalue,
−1.32e-5; |grad| 5e-12), and the barrier back, 1.64e-7, is only 3.5 % of the barrier forward: the open valley is
very shallow so close to κ_c. Downhill from the saddle (descent, then relaxation) ends in the flat and in the
expanded minimum. The saddle is found from the minimum at the volume where the pressure of the volume path is
zero; there the gradient p∇V vanishes. A straight interpolation between path shapes stretches the stiff facets
and Newton does not recover from it.

**Barrier from the expanded state back to flat** (the energy that keeps a deployed unit up):

| Design | Δmax/‖AB‖ | κ = 10⁻⁸ (bending negligible) | κ = 10⁻⁶ |
|---|---|---|---|
| I-A* | 0.0275 | 1.67e-6 | no expanded minimum |
| I-A | 0.0292 | — | no expanded minimum |
| II-B43.6 | 0.0850 | — | 8.87e-6 |
| II-B* | 0.0859 | 1.33e-5 | 8.83e-6 |
| II-B (printed angles) | 0.1229 | 2.88e-5 | 2.35e-5 |
| II-neg (log h < 0, section 5) | 0.1808 | 6.29e-5 | 5.65e-5 (a) |
| III-C | 0.0993 | 6.94e-5 | 6.46e-5 |

(a) From the index-1 point of the pressure curve (section 5), refined to |grad| above 1e-10 only; all other
transition states are refined to |grad| ≤ 4e-11.

**Barrier from flat to expanded**: at κ = 10⁻⁸ within 1 % of the barrier back (I-A* 1.83e-6, II-B*
1.34e-5, II-B 2.90e-5, II-neg 6.31e-5, III-C 6.95e-5); at κ = 10⁻⁶: II-B43.6 1.86e-5, II-B* 1.86e-5, II-B 3.49e-5,
III-C 7.36e-5.

**Barrier and Δmax.** Within Designs I and II the barrier with bending negligible is (1.8–2.2) × 10⁻³ ×
(Δmax/‖AB‖)² k_s‖AB‖³ (I-A*, II-B*, II-B, II-neg): Δmax predicts the barrier through its square. III-C does not
follow this line: its barrier is 3.6 times larger for its Δmax, and its κ_c is the highest although its Δmax
is below II-B's. Why is not established here: Δmax sums the gaps over all facets (Eqs. 34, 39), and a Design III
unit has 8 facets against 16, but sharing the same total gap equally among half as many facets would explain a
factor 2, not 3.6.

### 2. Which designs are bistable: hinge stiffness and rest angle

The paper gives no hinge stiffness, and its hinges are not free of moment in the flat state: the hinge sheets are
joined to the faces flat (SI p. 20, steps 4–6), the silicone coat is applied and cured in the deployed state (SI
p. 19 and p. 20, steps 7–8), and the prototypes "have a non-zero rest angle in the initial stable state" (SI
p. 20). The model has the two corresponding inputs, κ and rest. `rest_map.py` follows the flat-side and the
deployed-side minimum of each design by Newton steps from κ = 10⁻⁸ upwards (κ × 1.15 per step, smaller where a
minimum moves fast) and declares a minimum lost when a step of 0.055 % fails, for rest = 0, 0.25, 0.5, 0.75, 1, and
also 0.55, 0.6, 0.65, 0.7 for I-A, where its classification changes (`results/rest_map.json`, `rest_map.png`;
68 min on one core in all). Below the smaller of a design's two values it
has two stable states; between them one, on the side whose value is larger.

**Physics first.** Hinge stretching vanishes at the flat and at the deployed state and rises between them to a
ridge whose height grows with the incompatibility (about 2 × 10⁻³ (Δmax/‖AB‖)² for Designs I and II, section 1).
Hinge bending has a single minimum, at the rest angles, and tilts the landscape towards it. A state is lost when
the tilt towards the other side is more than the stretching ridge can hold: a design with a small Δmax (I-A)
loses a state at a smaller κ, and the rest angle decides which state goes. For small rest bending pulls towards flat
and the deployed state is the one lost; for rest near 1 it pulls towards the deployed state and the flat state is
lost. In the map the switch lies between rest = 0.5 and 0.75 for every design; for I-A it lies near 0.7, where both
minima are lost at finite κ (the flat side at 1.82e-6, the deployed side at 2.14e-6; above that neither followed
minimum exists, and the stable state there was not looked for). A rest angle above zero
also opens the flat-side minimum: at κ = 10⁻⁸ and rest = 0.25 to 1 it lies at V/V_c = 0.12–0.21 (I-A),
0.06–0.10 (II-B designs) and 0.03–0.04 (III-C).

**κ at which the deployed-side minimum is lost** (— : kept up to κ = 10⁻³, the end of the scan):

| rest | I-A* | I-A | II-B* | II-B43.6 | II-B | III-C |
|---|---|---|---|---|---|---|
| 0 | 3.37e-7 | 3.72e-7 | 4.26e-6 | 4.27e-6 | 7.91e-6 | 2.17e-5 |
| 0.25 | 4.71e-7 | 5.19e-7 | 5.95e-6 | 5.97e-6 | 1.11e-5 | 3.08e-5 |
| 0.5 | 7.87e-7 | 8.68e-7 | 9.95e-6 | 9.98e-6 | 1.86e-5 | 5.40e-5 |
| 0.55 | | 1.01e-6 | | | | |
| 0.6 | | 1.20e-6 | | | | |
| 0.65 | | 1.51e-6 | | | | |
| 0.7 | | 2.14e-6 | | | | |
| 0.75 | — | — | — | — | — | — |
| 1 | — | — | — | — | — | — |

**κ at which the flat-side minimum is lost** (— : kept up to κ = 10⁻³):

| rest | I-A* | I-A | II-B* | II-B43.6 | II-B | III-C |
|---|---|---|---|---|---|---|
| 0, 0.25, 0.5 | — | — | — | — | — | — |
| 0.55, 0.6, 0.65 | | — | | | | |
| 0.7 | | 1.82e-6 | | | | |
| 0.75 | 8.82e-7 | 9.72e-7 | 1.16e-5 | 1.15e-5 | 2.13e-5 | 5.35e-5 |
| 1 | 3.60e-7 | 3.97e-7 | 4.48e-6 | 4.50e-6 | 8.31e-6 | 2.47e-5 |

Every loss is a fold: the smallest Hessian eigenvalue at the last minimum found is 10 to 100 times below its
largest value along the branch.

**(a) Where the model gives the measured classification** (I-A with one stable state, on the flat side; II-B and
III-C with two). The lower end is where I-A loses its deployed state, the upper end where the II-B design or III-C
loses one of its states:

| rest | lower end: I-A loses its deployed state (I-A*) | upper end: II-B* loses a state (II-B43.6; II-B, printed angles) | factor |
|---|---|---|---|
| 0 | 3.72e-7 (3.37e-7) | 4.26e-6 (4.27e-6; 7.91e-6) | 11.5 |
| 0.25 | 5.19e-7 (4.71e-7) | 5.95e-6 (5.97e-6; 1.11e-5) | 11.5 |
| 0.5 | 8.68e-7 (7.87e-7) | 9.95e-6 (9.98e-6; 1.86e-5) | 11.5 |
| 0.55 | 1.01e-6 | at least 9.95e-6 (a) | at least 9.9 |
| 0.6 | 1.20e-6 | at least 9.95e-6 (a) | at least 8.3 |
| 0.65 | 1.51e-6 | at least 9.95e-6 (a) | at least 6.6 |
| 0.7 | none: I-A loses its flat state (1.82e-6) before its deployed one (2.14e-6) | | |
| 0.75, 1 | none: I-A keeps its deployed state and loses the flat one (9.72e-7, 3.97e-7) | | |

(a) II-B* and III-C were not computed at these rest values; their values grow with rest up to 0.5 and fall from
0.75 to 1, so between 0.5 and 0.75 they do not fall below the smaller of the two neighbouring values (9.95e-6 for
II-B*, 5.35e-5 for III-C).

So the measured classification needs rest below a value between 0.65 and 0.7 and, at each such rest, κ in a
window of about one decade (a factor 11.5 up to rest 0.5), which moves up as rest grows: at rest = 0 it is
3.7e-7 < κ < 4.3e-6 with II-B* (7.9e-6 with the printed II-B angles). III-C never sets the upper end. At κ = 10⁻⁶
the printed I-A has one stable state (flat side) for rest up to 0.5, two for rest 0.55 to 0.7, and one (deployed
side) for rest 0.75 and 1.

**(b) The physical estimate.** A thin polyester strip stretched in its plane gives κ = t²/(12‖AB‖²) ≈ 6e-8
(t = 0.002 in, ‖AB‖ = 60 mm). This lies below every value in the map: there all six designs have two stable states
at every rest angle, so the model would make I-A bistable, against the measurement. A real hinge is soft when its
edges move out of plane and is coated with silicone, which would give a larger effective κ; the isotropic hinge of
the model cannot say how much.

**(c) What the fabrication suggests about the rest angle.** The polyester sheet is joined flat, so it is free of
moment flat (rest = 0); the silicone is cured deployed (rest = 1). The combined hinge lies between, weighted by
the two bending stiffnesses, which the paper does not give. The coated II-B prototype shows "a more pronounced
rotation of the faces in the initial state" than an uncoated cardboard one, which is "initially almost flat" (SI
p. 20, Fig. S19): rest above zero. The region of (a) needs rest below 0.65 to 0.7, that is a hinge whose moment comes more from the
polyester than from the silicone. The paper does not say which.

**(d) What does not depend on the choice** (within the map): the order of the values. At every rest angle the I-A
designs lose a state at a smaller κ than the II-B designs, and these at a smaller κ than III-C, and the ratios
barely change: the II-B* value is 11.3 to 11.9 times the I-A value at every rest computed for both, for either
state. So where the window of (a) exists it spans about a decade in κ. What depends on the choice: whether I-A is bistable, and
every barrier height and pressure (given here at κ = 10⁻⁶ and rest = 0, with the III-C barriers also at κ = 10⁻⁸
and at rest = 0.25 and 1). The lines of run.py that compare the classification with the measurement are therefore
reported as differences ("κ = 1e-6 and rest = 0 chosen inside the region where the model and the measurement
agree"), not as PASS.

![stable states over (rest, kappa) for six designs](rest_map.png)

The bending stiffness at rest = 0 above which the expanded state is no longer stable, κ_c (`scans.py`, followed
from small κ; the smallest Hessian eigenvalue of the expanded state falls to about 1e-5 just below κ_c, a fold;
`kappa_critical.png`):

| Design | Δmax/‖AB‖ | κ_c (ρ = 10³) |
|---|---|---|
| I-A* | 0.0275 | 3.37e-7 |
| I-A | 0.0292 | 3.72e-7 |
| II-B43.6 | 0.0850 | 4.27e-6 |
| II-B* | 0.0859 | 4.26e-6 |
| II-B (printed angles) | 0.1229 | 7.90e-6 |
| II-neg | 0.1808 | 1.48e-5 |
| III-C | 0.0993 | 2.17e-5 (2.17e-5 at ρ = 10² and 10⁴) |

![kappa_c of every design against Delta_max](kappa_critical.png)

### 3. Pressure–volume curve under volume control

The volume is prescribed step by step (as the syringe pump does, SI p. 24) and the energy minimised at each
volume; the multiplier is the pressure (`pressure_volume.png`, left; the measured curves of Fig. 2j, read, right).
III-C: p rises to 4.55e-3 at V/V_c = 0.64, falls through zero at 0.80 (the transition state), reaches −1.22e-2 at
0.95, rises through zero at 0.999 (the expanded state) and then steeply. II-B*: p = 0 at 0.925 and 0.999, lowest
−3.47e-3; II-B43.6: p = 0 at 0.924 and 0.999, lowest −3.40e-3. II-B (printed angles): p = 0 at 0.955; past it the
curve of equilibria turns back in volume at V/V_c = 0.988, p = −8.99e-3 (section 5), so under volume control the
unit jumps there, and −8.99e-3 is the lowest pressure reached before the jump. I-A, I-A*: p > 0 everywhere.

Steps of the volume path that did not converge are left out of every number and figure: II-B at V/V_c = 0.99 (past
the fold of the curve of equilibria, where the stretched branch no longer exists), II-B* at 1.02, 1.03, 1.04, 1.06
and 1.07, and II-B43.6 at 1.02–1.04 (beyond the expanded state). III-C, I-A and I-A*: every step converged.

The constrained Hessian index is 0 along the whole III-C path and the transition state lies on it (its energy
exceeds that of the neighbouring path points by 1e-8, 1.3e-4 of the barrier, within the volume step). So the
barrier heights read from E(V) along the volume path are the barriers of the transition state. Elsewhere the
volume path has the lower energy at each volume, and the energy along the minimum energy path lies above it. By
how much is not resolved: the explicit descent zigzags across the stiff directions, and two descents from the same
transition state, refined from two different starts to |grad| below 1e-11 (`scans.py`: lowest energy of the
descent points in bins of 0.0025 V_c, against a volume path of 501 steps), give 1.01 and 1.08 times the volume-path energy at V/V_c = 0.6, 1.04 and 1.14 at 0.9, 1.12 and 1.16 at
0.95, and 1.31 and 1.22 at 0.98. The measured E(V) of Fig. S23 is the energy along the volume-controlled path, not
along the minimum energy path; only its maximum and its ends are those of the landscape.

Shape against Fig. 2j (reported as differences: the stiffnesses and the start state are not the experiment's):

| Quantity (III-C) | Fig. 2j (read) | Fig. S23c (read) | Model | Difference from Fig. 2j |
|---|---|---|---|---|
| peak pressure / \|lowest pressure\| | 0.336 | 0.42 | 0.374 | +11 % |
| volume at the descending zero / volume of the expanded state | 0.617 (0.593 bridged) | 0.64 | 0.803 | +30 % (+35 %) |
| barrier back / barrier forward (integrals of the two lobes) | 1.88 (1.80 bridged) | 1.28 | 0.878 | −53 % (−51 %) |

The peak-to-suction ratio agrees within 11 %; the other two disagree. In the measurement the expanded state lies
below the start (leaving it costs more than reaching it); in the model it lies above the start
(E_expanded = 0.12 E_TS), and the suction begins at 0.80 of V_c against about 0.6 measured. The prototypes start
from a fabricated state with a non-zero rest angle (SI p. 20) and the volume is counted from there; the model
starts flat. With the rest angles moved all the way to the expanded state (rest = 1) the flat minimum moves to
V/V_c = 0.20, the expanded state becomes free of stress and barrier back / barrier forward becomes 1.11 (6.33e-5
forward, 7.05e-5 back); rest = 0.25 gives 0.93. For II-B the model's peak / |lowest| pressure is 0.13 (printed
angles) and 0.18 (II-B*) against 0.26 read from Fig. 2j, and barrier back / forward 0.67 and 0.48 against 2.14.
The ratio of the lowest pressures of III-C and II-B is 1.35 in the model with the printed II-B angles and 3.5 with
II-B*, against 5.8 in Fig. 2j and 3.5 in Fig. S23 (the prototype sizes of II-B and III-C are not stated).

### 4. Pressure tilts the landscape: deployment, staying up, folding back

Under a prescribed pressure the energy is E − pV. The flat-side state disappears at the largest pressure of the
rising branch, **p_deploy = 4.55e-3** (III-C): below it the unit needs a push over a barrier that shrinks with
pressure (`landscape_III-C.png`, right: 7.36e-5 at p = 0, 0.58e-5 at 0.79 p_deploy, 0.07e-5 at 0.95 p_deploy); at
p_deploy it snaps open. When the pressure is removed the unit sits in the expanded minimum, all Hessian
eigenvalues positive, behind a **barrier of 6.46e-5** (88 % of the deployment barrier). To fold it back, a suction
beyond **|p_fold| = 1.22e-2** is needed (2.7 times p_deploy); under suction the barrier back falls to zero there.
Following the minima of E − pV directly (Newton at each pressure) gives the same two pressures (checks in run.py).
Measured: peak 0.96 kPa, lowest −2.85 kPa, ratio 3.0 (Fig. 2j); model ratio 2.7. For II-B (printed angles) the two
pressures are 1.20e-3 and −8.99e-3, the second at the fold of the volume (section 5).

### 5. What the inflation constraint h means in the landscape

The curve of equilibria under pressure, ∇E = p∇V, followed by arc length from the flat state
(`reconfig.continuation`, `inflation_constraint.png`), passes the folds of both p and V. At κ = 10⁻⁶, rest = 0:

- **log h ≥ 0** (III-C, II-B*, II-B43.6): the curve runs from flat over the deployment pressure, through the transition state
  (p = 0), through the negative-pressure region and into the expanded state, with no fold of the volume. A
  syringe pump carries the unit across the barrier without a jump.
- **log h < 0** (II-B with the printed angles, log10 h = −0.11; II-neg, α(1) = 45°, β(1) = 25°, log10 h = −0.21):
  the curve passes the transition state and then **turns back in volume** at V/V_c = 0.988 (II-B, p = −8.99e-3)
  and 1.010 (II-neg, p = −5.84e-3), and continues to smaller volumes under stronger suction as far as it was
  followed. The continuation stopped there: for II-B at V/V_c = 0.69 (no convergence with the smallest step,
  7.4e-9, at point 5,080), for II-neg at its limit of 6,000 steps, at V/V_c = 0.48. The expanded minimum is not on
  the followed part of the branch; whether the branch reaches it further on is not known. Under volume control the
  unit has to jump at the fold, from the stretched branch to the expanded one: for II-B the energy falls by 2.12e-5
  between the converged volume steps at V/V_c = 0.98 and 1.00, more than the 1.63e-5 that ∫p dV could give even at
  the fold pressure throughout, so no equilibrium path joins them: a snap at constant volume.

![equilibria under pressure for log h = 0 and log h < 0](inflation_constraint.png)

So for these two designs at this κ and rest, log h < 0 does not make the expanded state unreachable: it makes the
controlled path end before it, and the last step is a snap. The paper's statement that such a state "cannot be
reached when V_ABC is controlled" (p. 546) holds for the controlled path, not for where the unit ends up. Other κ
and rest values were not checked (the map of section 2 does not follow the pressure curve).


## Part 3: methods side by side

`methods.py`, on the flat-to-expanded transition state of III-C (66 unknowns, κ = 10⁻⁶). Reference: the
transition state of Part 2, E = 7.3619e-5, index 1. Success: the end point is stationary (|grad| ≤ 1e-9), has one
negative Hessian eigenvalue and the reference energy to 1e-6 relative. Wall times on one core of a loaded machine.

**Counting rule, the same for every method.** One gradient equivalent is one evaluation that returns a gradient:
a gradient call of the NumPy methods, an energy-and-gradient evaluation of the JAX methods, or a Hessian-vector
product. A dense Hessian counts as 66. Evaluations of the energy alone are given in their own column and not
added, for every method. The cost of producing each method's start (the two minima, the volume path, the scans
of 201 energies along the straight segment and the rigid-facet path) is measured with the same counter and
given in its own column.

| Method | Start | Success | Cost of the method | Cost of the start | Total | Energy-only evaluations, not added (method + start) | Wall time | Failures and their cause |
|---|---|---|---|---|---|---|---|---|
| Newton (reconfig.refine_saddle) | volume-path point where p falls through zero (route of run.py) | 1 of 1 | 404 (8 gradients, 6 Hessians) | volume path: 130,589 | 130,993 | 7 + 116 | 4 s with the volume path | — |
| Newton | top of the straight segment between the minima; top of the rigid-facet path | 0 of 2 | 7,261; 7,603 | both minima and 201 energies: 9,007 | 16,268; 16,610 | 660 + 9,138; 1,002 + 9,138 | 1 s | too far from the transition state: stops at \|grad\| 7e-2 and 6e-2 |
| BITSS (reconfig.bitss) + Newton | the two minima (α = 10, α = 25); perturbed minima (3 seeds) | 0 of 5 | 58,308–84,806 | both minima: 9,007 | 67,315–93,813 | 61,579–84,832 + 8,937 | 33–43 s | the two images slide together into one basin (flat) while keeping their distance: both basins have very soft directions (smallest eigenvalue of the flat state 2.9e-6) along which the pair can stay apart without straddling the ridge (seen in the per-round energies) |
| BITSS + Newton | volume-path states at V/V_c = 0.70 and 0.90 | 0 of 1 | 95,758 | volume path: 130,589 | 226,347 | 99,312 + 116 | 53 s | as above, into the expanded basin |
| NEB with climbing image (reconfig.neb), 13 images | straight segment; rigid-facet path; rigid-facet path perturbed (2 seeds) | 0 of 4 | 223,837–223,876 (20,000 iterations, the limit) | both minima: 9,007 | 232,844–232,883 | 260,549–260,588 + 8,937 | 129–137 s | not converged: largest force 4e-3 to 1e-2 after 20,000 FIRE steps. The step is held at 0.5/√λ_max = 5.9e-3 by the stiff facet modes (λ_max 7.1e3) while the soft modes (eigenvalues down to 2.9e-6) need far more steps; the straight segment also crosses facet stretching 10⁶ times the barrier |
| string (reconfig.jax.string_method, 13 images, 30 × 100 L-BFGS steps) + climb along the softest mode + Newton | straight segment; rigid-facet path; rigid-facet path perturbed (2 seeds) | 4 of 4 | 230,683; 258,019; 288,389; 294,507 | both minima: 9,007 | 239,690; 267,026; 297,396; 303,514 | 393–407 + 8,937 | 69–80 s | — |
| climb along the softest mode (reconfig.jax.climb, gtol 1e-7) + Newton, single-ended | expanded minimum, perturbed by 1e-3 (3 seeds) | 2 of 3 | 195,106; 284,546; 409,920 | expanded minimum: 9,003 | 204,109; 293,549; 418,923 | 2–153 + 8,934 | 54–113 s | seed 2 found another index-1 saddle, E = 1.92e-3 (26 times higher) |
| climb along the softest mode, gtol 1e-7 | flat minimum, perturbed by 1e-3 (3 seeds) | 0 of 3 | 22,224–24,052 | flat minimum: 4 | 22,228–24,056 | 653–697 + 3 | 5–6 s | a set-up failure: near the flat minimum the force along its very soft mode is below the tolerance, so the climb reports convergence close to where it started (after 770–854 iterations, E ≤ 7e-11) |
| climb along the softest mode, gtol 1e-10 (the corrected setting) | the same three starts | 0 of 3 | 350,608–445,903 | flat minimum: 4 | 350,612–445,907 | 791–850 + 3 | 96–124 s | runs to its limit of 20,000 iterations and ends at E = 4e-9 to 2.5e-8 (at most 3e-4 of the barrier), \|grad\| 4e-6 to 3e-5: from the flat minimum the softest mode does not lead to the transition state within the limit |

The route that works best here uses the physics of the problem: prescribing the volume, the control of the
experiment, gives a path through the transition state that Newton finishes; nearly all of its cost (130,589 of
130,993) is the volume sweep. The string method followed by a climb and Newton works from all four starts at 1.8
to 2.3 times that total, with the two minima charged. The climb along the softest mode works from the expanded
minimum in 2 of 3 runs and from the flat minimum in none, with either tolerance. BITSS and NEB fail on this model
for reasons that are its own: two basins with floppy directions (BITSS), and a stiffness ratio of 10⁹ between facet
stretching and hinge bending (NEB with an explicit relaxation; it also makes about 260,000 energy-only
evaluations, not added).


## Estimated inputs: where the prototypes lie in the model

The paper gives no stiffness, no rest angle and no size of the III-C and II-B prototypes. `estimate.py` estimates
them from the paper's own text, photographs and curves and from material data sheets (SETUP.md, section 9: every
input with its evidence, low, best and high). Every comparison below uses estimated inputs, so it is a difference,
not a check. Measured values: Fig. S23c (III-C, mean of three specimens) and Fig. 2j (one specimen), read at
600 dpi. ‖AB‖ of III-C = 61.3 mm (60.3–67.5; calibrated on the injected volume to the expanded state).

**1. What takes up the incompatibility in the prototype.** At the model's III-C saddle the gaps at the hinges
reach 1.11 mm (median 0.33 mm at ‖AB‖ = 61.3 mm). Energy needed to take up these gaps in each way the prototype
has (best inputs, range over the material data), against the measured barriers (5.22 mJ forward, 6.63 mJ back):

| Way | Energy (mJ) | Against the forward barrier |
|---|---|---|
| hinge film stretched across the gap (strains up to 65 %; the film's tensile strength is reached at 4.8 %) | 1865 (1795–1936) | 360 × |
| facets bent out of their plane until the edge shortens by the gap | 248 (212–284) | 48 × |
| hinge strip (film and coat) bowed across the gap, for gaps that close | 27 (21–41) | 5 × |
| hinge film sheared along the hinge | 13 (13–14) | 2.5 × |
| silicone coat stretched alone | 0.7 (0.3–1.1) | 0.13 × |
| play of the pins in their sockets | none, up to 0.15 mm per hinge | — |

Stretching the film is off by more than two orders of magnitude and would break it; bending the facets is off by
almost two. Shearing the film costs 13 mJ, but takes up only the small part of the gaps that runs along the
hinges. The measured energies lie between the coat alone and the bowing strip, with the play taking up about half
of a typical gap. So the model's k_s is not the stretching stiffness of the hinge film but an effective
stiffness of the softest way the prototype has. Bowing after buckling costs energy in proportion to the gap and
the play costs none up to 0.15 mm, so the model's form (energy quadratic in the gap) describes them only as an
effective stiffness at one size of gap.

**2. The stiffness scale k_s.** (a) Independent: the film stretched across the gap gives 1.19e8 N/m² (1.14e8 to
1.23e8), the coat alone 4.1e4 N/m² (2.0e4 to 7.0e4). (b) Calibrated on the forward barrier of Fig. S23c (5.22 mJ,
no longer a check), with κ = k_b/(k_s‖AB‖²) solved together with it: a solution exists only near rest = 0.5,
k_s = 3.9e5 N/m² (3.7e5 to 3.95e5). At rest = 0.07 and 0.25 there is none: wherever the expanded state exists the
model's forward barrier exceeds the measured one. The calibrated value lies between the two independent ones, 300
times below the film and 9.5 times above the coat alone; they do not agree, which is what point 1 says.

**3. The bending stiffness of the hinges and κ.** The film and the coat as a two-layer strip: D = 5.8e-5 N m per
unit width (4.5e-5 to 8.7e-5), k_b = D/w = 0.034 N (0.023 to 0.062). κ = k_b/(k_s‖AB‖²):

| k_s from | κ low | κ best | κ high |
|---|---|---|---|
| the film stretched in its plane | 4.1e-8 | 7.6e-8 | 1.5e-7 |
| the measured forward barrier (calibrated, rest ≈ 0.5) | 1.5e-5 | 2.3e-5 | 4.4e-5 |
| the coat stretched alone | 7.2e-5 | 2.2e-4 | 8.4e-4 |

**4. The rest angle.** From the fabrication: the coat is cured on the deployed unit and the film is joined flat,
so the hinge's rest is the coat's share of the strip's bending stiffness: 0.25 (0.07 to 0.51). From Fig. S19b: the
coated II-B prototype opens in its initial state to 0.43 (0.38–0.48) of its deployed apex height, V/V_c = 0.55
(0.49–0.61) for II-B* moved to that height. The model's flat-side state opens that far only at large κ: at
κ = 10⁻⁵ for rest = 0.49 (0.42–0.55); at κ ≤ 10⁻⁶ no rest value opens it that far. The uncoated cardboard sample
(Fig. S19a) is nearly flat, as a hinge without a coat cured deployed should be. The initial volume of III-C cannot
be fixed independently (its size is not stated); the insets of Fig. S23c show its initial state visibly open, and
at the calibrated point the model's flat-side state of III-C sits at V/V_c = 0.37 (0.33–0.44).

**5. Where the estimate lies in the map, and what the model gives there.** κ is scaled by 1/‖AB‖² for each design
(I-A 60 mm, stated; II-B at least 51 mm from the span in Fig. S19, or 76–78 mm from the 40.0 ml injected to its
expanded state in Fig. 2j with a flat start; the two do not agree):

| Estimate | κ (III-C size) | rest | I-A | II-B | II-B* | II-B43.6 | III-C |
|---|---|---|---|---|---|---|---|
| measured (p. 548) | | | one | two | two | two | two |
| k_s of the film | 4e-8 to 1.5e-7 | 0.07–0.51 | two | two | two | two | two |
| k_s calibrated | 1.5e-5 to 4.4e-5 | ≈ 0.5 | one | one at 51 mm; two at 77 mm for the low and best κ | one; two at 77 mm for the low κ | one; two at 77 mm for the low κ | two |
| k_s of the coat alone | 7e-5 to 8e-4 | 0.07–0.51 | one | one | one | one | one |

No estimate gives the measured classification for every design. The calibrated one, which also matches the
fabrication's high end and the photograph for the rest angle, gives I-A one state and III-C two; the II-B designs
get two only if their prototype is as large as its measured volumes say (77 mm) and κ is at the low end. With one κ for all designs, the region of Part 2, section 2a, at
rest 0.5 is 8.7e-7 < κ < 1.0e-5 (with II-B*) or 1.9e-5 (with the printed II-B angles). The calibrated estimate,
1.5e-5 to 4.4e-5, lies above it except at its low end with the printed angles; the film estimate (κ ≤ 1.5e-7) lies
below it at every rest. That is a result about the model: with an isotropic hinge whose energy is quadratic in
the gap it cannot hold the measured barriers, the estimated hinge bending and the measured classification at the
same time.

III-C at the estimates, beside the measurements (differences; volumes counted from the start, the model's start
being its flat-side state):

| Quantity (III-C) | Fig. 2j | Fig. S23c | k_s calibrated, rest 0.5: best k_b (range over k_b) | k_s of the film: best (range over κ and rest) | Measured value inside the model's range? |
|---|---|---|---|---|---|
| barrier back / barrier forward | 1.80–1.88 | 1.27 | 0.51 (0.09–0.70) | 0.99 (0.99–1.00) | no, for both |
| volume at the descending zero / at the expanded state, from the start | 0.59–0.62 | 0.64 | 0.74 (0.73–0.82) | 0.79 (0.78–0.79) | no, for both |
| peak pressure / \|lowest pressure\| | 0.336 | 0.43 | 0.67 (0.51–2.38) | 0.34 (0.34–0.34) | Fig. 2j: yes with the film's k_s; otherwise no |
| lowest pressure III-C / lowest pressure II-B | 5.8 | 3.5 | II-B has one stable state there | II-B 1.32, II-B* 2.64, II-B43.6 2.69 (best point only) | no |

**6. In physical units** (k_s ‖AB‖³ per model energy unit, k_s per model pressure unit; the forward barrier is the
calibration target at the calibrated point):

| Quantity (III-C) | Fig. 2j | Fig. S23c | k_s calibrated, rest 0.5: best k_b (range over k_b) | k_s of the film: best (range over κ and rest) | Measured value inside the model's range? |
|---|---|---|---|---|---|
| barrier forward (mJ) | 3.9–4.1 (lobe) | 5.22 (calibration target) | 5.31 (5.22–5.49) (c) | 1910 (1900–1910) | calibrated (c); film: no, 370 × |
| barrier back (mJ) | 7.3–7.4 (lobe) | 6.63 | 2.71 (0.49–3.85) | 1900 (1890–1900) | no, for both |
| peak pressure (kPa) | 0.96 | 1.17 | 1.74 (1.74–1.78) | 519 (518–520) | no, for both |
| lowest pressure (kPa) | −2.85 | −2.71 | −2.60 (−3.41 to −0.75) | −1520 | calibrated: yes; film: no |

(c) The calibrated forward barrier differs from its target, 5.22 mJ, by 2–5 % because k_s is solved on a grid of
five κ values; the film column uses the film's best k_s, so its range shows κ and rest only. ‖AB‖ = 61.3 mm.

The default of `run.py` stays κ = 10⁻⁶, rest = 0, a choice inside the region where the model gives the measured
classification; the estimate puts the prototypes at rest ≈ 0.5 and, with the calibrated k_s, at κ ≈ 2e-5.

## Differences from the paper

- **II-B, printed angles.** With the formulas that reproduce I-A and III-C, the printed II-B angles give
  Δmax/‖AB‖ = 0.123 (printed 0.0858), log h < 0 (printed 0) and V_c = 0.0909 (Fig. S12c: 0.0840). On the boundary
  log h = 0, the design at the printed α(1) = 43.6° gives Δmax = 0.0850 and V_c = 0.0861, the design at α(1) = 45°
  (II-B*, β(1) = 24.20°, β(2) = 32.33°) 0.0859 and 0.0843. Cause not established; II-B and II-B* are carried through
  Part 2, II-B43.6 beside them.
- **Edges joined in Designs II and III.** The text says ‖AB(1)‖ = ‖AC(2)‖; Eqs. 37 and 40 need ‖AB(2)‖ = ‖AC(1)‖.
- **Facets counted in V and Δ for Designs I and II.** Eqs. 33–34 print 2n(V1 + V2) with n from α(1) + α(2) = π/n;
  the figures (S11c, S12c) and the printed Δmax agree with 4n, the number of facets of each type in a closed star.
- **log h.** Signs agree; magnitudes do not (metric and base not stated); −1.46 for (30°, 50°) is outside what any
  arc-length ratio on that curve can give, and the paper's own colour map shows −0.70 there.
- **Design I-A as the maximum.** The paper fabricates "the geometry with log h ≥ 0 and the highest Δmax" (p. 547);
  on the boundary log h = 0 (two sectors) we find larger Δmax, up to 0.0478 at α(1) = α(2) = 45° (two identical
  triangles; for nearly identical ones nearly the same).
- **The model against the measured curves** (Part 2, section 3): the peak-to-suction ratio of III-C agrees within
  11 %; barrier back / barrier forward does not (model 0.88, Fig. 2j 1.8–1.9, Fig. S23c 1.28), nor does the volume
  of the descending zero (model 0.80 of V_c, measured 0.59–0.64), nor the ratio of the lowest pressures of III-C
  and II-B (model 1.35, Fig. 2j 5.8, Fig. S23 3.5).
- **The model with estimated hinge properties** (Estimated inputs): with the stiffnesses estimated from the paper's
  materials and the measured barrier, no estimate gives the measured classification for every design, and the
  measured barrier back, peak pressure and zero-crossing volume of III-C lie outside the model's range.
- **Part 2** has no counterpart in the paper; its comparisons with the measured curves are differences.


## Unfinished or uncertain

- **The elastic model is an assumption.** The hinge is isotropic: a gap costs the same in every direction. A real
  film hinge is stiff when stretched in its plane and soft out of plane, and the prototypes are coated with silicone
  (SI p. 19). Which κ applies is not decided here (Part 2, section 2b).
- **κ = 10⁻⁶ and rest = 0** for the pictures were chosen inside the region where the model agrees with the paper's
  classification; they are not fitted to a measured number, but the choice is informed by the result. The
  estimate from the paper's materials (Estimated inputs) puts the prototypes at rest ≈ 0.5 and, with k_s
  calibrated on the measured barrier, at κ ≈ 2e-5, where the model gives the II-B designs one stable state.
- **Contact** is not modelled: shapes with negative volume (the two layers passing through each other) exist in the
  model and are excluded by contact in reality.
- **Minimum energy paths of the 16-facet stars.** The explicit descent stops at its step limit on both sides of
  the II-B designs (the facet modes are about 10⁹ times stiffer than the softest bending modes). The rest of the
  way to the minima is computed by relaxation (L-BFGS and Newton), which lowers the energy at every step but does
  not follow the steepest-descent path; the transition states and the barriers do not depend on it.
- **Fig. 1d**, height at the largest volume of (30°, 33°): at the reading limit (Part 1).
- **The arch** (units of two types joined by rectangular facets), **Designs IV and the shelter** were not
  modelled. Nothing is said here about the shelter or the arch beyond the single unit.
