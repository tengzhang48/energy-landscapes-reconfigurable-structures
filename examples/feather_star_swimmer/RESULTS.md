# Swimmer results

[Qing et al., *Science Advances* 12, eaeg9211 (2026)](https://doi.org/10.1126/sciadv.aeg9211).

## Force and work along the fixture path

![Fixture force, reconstructed work and scalar probe-force stability](results/landscape.png)

The color traces in Fig. 2B come from displacement-controlled tests of precurved ribbon frames. Fig. 2C gives the corresponding work profiles. Fig. 2D is the authors' analytical geometry, with a scan overlay in Fig. S11. Movie S2 ends with the specimens still in the displacement fixture. Fig. S6 and the fabrication-state classification in Fig. S9 provide separate evidence about stable shapes.

In the scalar model, the original and trimmed paths pass from index 0 to 1 to 0. Downhill numerical releases begun 0.015 in normalized displacement on either side of each maximum approach the two different minima. The treated path has a single one-sided minimum at its observed start. All three starts tested at 0.25, 0.75 and 0.98 return there. These checks probe the indentation direction. The 16 experimentally observed original assembly states in Fig. S6 require multiple arm coordinates. The trimmed assembly remains bistable at AL = 45 mm, even after trimming has removed individual-arm bistability, according to the fabrication sequence. Thermal treatment adds the assembled-frame monostability observed in Fig. S9.

| Quantity | Original | Trimmed | Treated |
|---|---:|---:|---:|
| Zero-force positions, normalized | 0, 0.6263, 0.8666 | 0, 0.5297, 0.8803 | 0 |
| Maximum fixture force, N | 1.236 | 1.052 | 0.861 |
| Local post-peak force minimum, N | −0.336 | −0.611 | +0.055 |
| Movie S2 stroke, mm | 30.74 | 30.37 | 30.00 |
| Work from initial minimum to projected maximum, mJ (Movie S2 scale) | 15.65 | 10.72 | — |
| Work from inverted minimum to projected maximum, mJ (Movie S2 scale) | 1.64 | 4.17 | — |
| Work maximum and inverted minimum digitized from Fig. 2C at Fig. 2B zero-force positions, mJ | 17.74, 15.74 | 14.35, 8.61 | — |
| End work from Fig. 2B + Movie S2, mJ | 17.01 | 9.17 | 15.40 |
| End work digitized from Fig. 2C, mJ | 19.19 | 12.15 | 17.38 |
| End work difference, mJ | −2.17 | −2.98 | −1.98 |
| Whole-curve RMS with Movie S2 scale, mJ | 1.61 | 2.61 | 1.20 |
| Effective stroke from fitting the two panels, mm | 34.80 | 40.51 | 33.80 |
| Whole-curve RMS after separate stroke fits, mJ | 0.036 | 0.063 | 0.017 |
| Whole-curve RMS using best common stroke (35.66 mm), mJ | 0.345 | 1.249 | 0.587 |
| RMS after dividing each curve by its own end work, percent of that work | 0.334 | 0.740 | 0.153 |

The Movie S2 scale bar is 54 px wide for 20 mm. The 9 template matching pairs per case yield combined ranges of 30.37–31.11, 30.00–30.74 and 29.63–30.37 mm. Those ranges cover endpoint sampling in the movie and omit possible differences in the plot normalizations, perspective and editing. The fitted B/C stroke tests compatibility of the two plots and shares their input curves. The fitted scale is a diagnostic, with no independent validation or claim that the specimen travelled that distance.

Changing the regularization window from 17 to 35 columns and using as little as one in four raster columns moves the zero-force points by less than 0.0004 of full stroke. At very small displacement the curves overlap, so their fitted initial slopes are not used as experimental stiffness estimates. Exact cubic work integration and an independent trapezoidal calculation differ by at most 3.6 × 10⁻⁷ N in work divided by stroke (numerical tolerance 10⁻⁵ N). The computed downhill work increases by at most 6 × 10⁻¹⁷ N in the same normalization (numerical tolerance 10⁻⁹ N).

The treated force remains positive away from its initial state. In the scalar potential with a prescribed dead probe force, the stable branch leading from rest ends at about 0.861 N. A second branch appears under positive load and disappears on unloading near 0.055 N. These are force-controlled folds of the one-coordinate reconstruction, different from the displacement-controlled test and the pneumatic actuator. The actuator resets repeatedly in the stationary underwater measurement. Pressure-dependent stability remains undetermined because the geometry-dependent volume of each air chamber is needed. The reported equal channel actuation was 40 kPa.

## Independent joined-arm model

The predicted rise and projected radial reach at the upper minimum are 14.18 and 28.12 mm for AL = 35 mm, 16.13 and 38.90 mm for AL = 45 mm, and 17.64 and 54.99 mm for AL = 60 mm. These are three-dimensional anisotropic-rod solutions with flat clamped roots, a pin-joined tip and straight reference strips. The qualitative curved shapes and their increasing reach can be compared with Fig. 2D. That illustration uses an uncalibrated projection of a full frame and the scan overlay in Fig. S11 lacks published centerline coordinates. The quantitative size comparison and updates for trimming and thermal treatment require assembled constraints and reference strains that are not specified. In particular, the pinned arm has a reflected counterpart at every length, whereas Fig. S9 reports configuration-specific assembly stability, including an original monostable assembly at 60 mm.

For AL = 45 mm and G/E = 0.4, at 8, 16 and 32 elements per ribbon the upper tip height is 16.257, 16.131 and 16.100 mm. At 16 elements the height varies from 15.771 mm to 16.472 mm over G/E = 1/3 to 1/2. Both reflected solutions are index-zero minima. The analytically planar state also solves equilibrium and has index three at both 12 and 24 elements. A straight rod gives exact normalized extension and zero stored energy. For uniform bend and twist the relative strain-energy errors at 8, 16 and 32 elements are 0.0469%, 0.0117% and 0.00293%. The normalized circular-arc tip error decreases from 2.31 × 10⁻⁴ to 1.44 × 10⁻⁵. `run.py` prints all numerical tolerances.

The fixed-height search from each minimum lands on different rod shapes at the same tip height. The two branches cross in energy and can jump between solutions under a height increment. Newton refinement from the apparent maxima of those sweeps gives two index-two states. These points demonstrate shape information lost by projecting onto tip height. Two initial string paths at each of 12 and 24 elements remained unconverged after 1,500 iterations. With the stiffness-scaled time step their maximum energies were 3.3057–3.3101 and normal-force residuals were 0.393–0.421. Those trial paths are excluded from the barrier estimates.

### Routes hidden by tip height

![Descending paths from each of the four saddles, shown in two projections](results/swimmer_transition_graph.png)

A separate search started at the planar equilibrium, perturbed along its negative-curvature directions and refined the resulting shapes to force balance. Four stable shapes and four index-one saddles persist on meshes of 8, 12 and 24 elements per strip. At 24 elements the two main minima put the tip at ±16.108 mm and have energy 2.04262 in units of weak-axis bending stiffness divided by strip length. At the two intermediate minima the tip is level with the clamps and the two strip midpoints have height differences of ±6.06 mm. Both intermediate energies are 2.80697. All four saddles have energy 2.89103 and tip height +8.119 or −8.119 mm. The planar equilibrium at 3.30658 has three unstable modes.

Each saddle connects a main minimum to one of the two intermediate minima. The barriers along these routes are 0.84842 from a main minimum and 0.08407 from an intermediate. Releasing either sign of the unstable mode, at two amplitudes, and comparing full centerlines identified each destination. A separate numerical relaxation traced all eight downhill paths. The stored energies decrease at every accepted step. Beyond the final 9 mm around the ideal pin, opposing strip centerlines remain at least 5.80 mm apart along the sampled paths. The screen excludes the joint region, and the descent parameter has no physical time calibration. Predictions for the welded, heat-treated device would require its joint mechanics, reference strains and frame constraints. [Stationary points and mesh checks](results/swimmer_stationary_points.csv) · [Saddle destinations](results/swimmer_stationary_edges.csv) · [Individual relaxation paths](results/swimmer_relaxation_paths.csv)

## Stroke timing and force surrogate

![Jelly kinematics and prescribed-motion impulse](results/jelly.png)

The two visible tips have 0.998 correlation in vertical position through the Movie S3 stroke. The largest smoothed downward and upward angular rates are at 88.3 and 238.6 ms, respectively, using the chosen origin near the start of Movie S3's slow-motion jelly cycle. They fall inside the jelly windows in Fig. S13. Fig. 2H gives about 59.9 and 58.8 mm vertical travel for the left and right tips. The corresponding movie reads give 48.8 and 47.6 mm. The separate coordinate systems show similar curved paths and a difference of about 11 mm in the vertical range. No length rescaling between these camera products is used to make them agree.

The protocol speeds up motion along the same angle path to the lowest pose (110.4 ms baseline and 88.3 ms candidate) and extends the remainder to keep both periods at 400 ms. The objective is upward impulse of the fixed-body model. The total includes the negative recovery contribution. Angle limits remain about −31.6° and +40.3°. The two motions have identical geometry, amplitude and period. Chamber pressure, work and buoyancy can differ.

| Prescribed timing | Down to lowest pose | Rest of cycle | Full cycle |
|---|---:|---:|---:|
| Baseline, mN·s per $C_D$ | +6.98 | −4.39 | +2.58 |
| Candidate, mN·s per $C_D$ | +8.72 | −4.08 | +4.64 |
| Difference, mN·s per $C_D$ | +1.74 | +0.31 | +2.06 |

At movie resamplings of 12, 24 and 36 playback fps the baseline impulse is +2.38, +2.58 and +2.50 mN·s per $C_D$, and the candidate is +4.38, +4.64 and +4.52. Doubling and refining the force integration has much smaller effect than movie resampling. Numerical linear normal drag cancels for both histories (residual 3.6 × 10⁻⁶ in the dimensionless angle integral, tolerance 10⁻⁵), as does the impulse of a periodic added fluid momentum term. The four-fin quadratic drag responds to the faster downward part of the cycle. Actual fin-to-fin flow, added-mass history, wake effects, body pressure and buoyancy are omitted in this calculation.

## Single-fin immersed-boundary test

![Isolated-fin fluid force and startup-cycle impulse](results/ibm.png)

One triangular membrane fin is driven with each prescribed angle history in quiescent fluid. We used a lattice Boltzmann immersed-boundary solver written in Taichi, with split-stress coupling and four Inamuro iterations. The solver is not part of this repository, so this test cannot be rerun from here. The stored force histories are in `results/ibm_baseline.csv` and `results/ibm_candidate.csv`; `ibm_compare.py` sums and plots them. Its span is 9 lattice cells, root chord 4.10 cells, and nominal width-to-span ratio is the same as the surrogate. It has 199 markers (350 faces), a 30³ grid, a maximum frontal blockage of 2.05%, a minimum marker clearance of 6 cells, and zero far-field velocity at the six faces. Lattice viscosity is 0.04 (relaxation time 0.62). The body and three other fins are absent. Each cycle uses 960 timesteps from still water.

| First-cycle result | Baseline | Candidate |
|---|---:|---:|
| Peak tip-speed Reynolds number, mean fin chord | 5.70 | 7.06 |
| Peak tip-speed lattice Mach number | 0.193 | 0.238 |
| Maximum force over first 10 resting steps | 0 | 0 |
| Down to lowest pose, lattice impulse | +4.90268 | +5.42093 |
| Remaining recovery and settling, lattice impulse | −4.91098 | −5.12176 |
| Full cycle, lattice impulse | −0.00830 | +0.29917 |

The matched IBM candidate gains 0.30747 lattice impulse in this test. The order matches the drag surrogate, but the nominal IBM baseline is nearly zero and has the opposite sign. The two sign contributions are each about five lattice impulse units. Peak Reynolds numbers in this IBM test are much lower than in water for this geometry and motion, and the coarse chord, lattice Mach number and first-cycle history can affect the result. No grid or periodic-state convergence has been established. The paper's jelly-mode PIV establishes flow structures and its free-swimming tests measure ascent, while this diagnostic estimates only the force on an isolated fin in its simulated conditions.
