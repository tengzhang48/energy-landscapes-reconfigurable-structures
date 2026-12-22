# Setup: every input with its source

Page, equation and figure numbers refer to the arXiv versions: Gomez, Moulton and Vella, arXiv:1807.05978v2 (50
pages); Sano, Yamaguchi and Wada, arXiv:1609.00886v2 (10 pages including the supplementary material, SM, pp. 6-10).

## 1. Part A: the viscoelastic Mises truss

| Item | Value used | Source |
|---|---|---|
| structure | two linear central springs (stiffness k, angle α0 ≪ 1, base 2w0), a point mass moving vertically, a vertical standard linear solid (E1 parallel; E2 in series with the dashpot η; rest length h0) | Fig. 2c, p. 6; Section 2.1, p. 7 |
| shallow geometry | Δl ≈ x(x − 2α0w0)/(2w0), α ≈ (α0w0 − x)/w0; central-spring force 2kαΔl | p. 7 |
| constitutive law | Eq. (1); dimensionless Eq. (3) with β = E2/(E1 + E2) (Eq. 4) | pp. 7-8 |
| motion | De⁻² X'' = X(X − 2)(1 − X) − λΣ + F (Eq. 5); De = α0(η/E2)/√(m/k), λ = AE1/(kh0α0²) | pp. 8-9 |
| equilibria | Feq(X; λ) = −X(X − 2)(1 − X) + λX; λfold = 1/4, Xfold = 3/2 | p. 9 |
| loading: hold | X = Xind H(T + Tind) from rest (X = V = 0); indentation applied suddenly at T = −Tind | p. 9 |
| loading: release | F = Find[1 − H(T)]; X, dX/dT continuous; De⁻² X''(0+) = −Find (Eq. 9); Find from Eq. (7) | p. 11 |
| release equation | Eq. (8), a third-order ODE in X; here the equivalent system X' = W, De⁻² W' = −∂U/∂X, V' = X − V | p. 11 |
| parameters | β = 1/2; Xind = 3/2 (also 1.3, 1.7); De = 100 (Figs. 5, 6, 9), 10 (Fig. 4); 1 ≤ Xind ≤ 2 | pp. 11-15, 24 |
| snap time | first crossing of X = 0 | p. 12 |
| paper's solver | MATLAB ode45, error tolerances 1e-10, integration to T = 50; 100 × 100 grids | p. 12; captions of Figs. 5, 6 |
| solvers here | DOP853 (SciPy), rtol = atol = 1e-10, for single trajectories; vectorised RK4 with step 0.02/De for the regime maps (checked against DOP853 to 5e-7 relative) | `creep_truss.py` |
| delay on the frozen landscape | the paper's slow equation (20) integrated from its initial value (19) to the vertical asymptote X+ (p. 18), the fold of U(·; V) | pp. 17-18; Fig. 4c plots such solutions |

The internal variable: with V the strain of the dashpot (scaled like X), Σ = X + β/(1 − β)(X − V) and dV/dT = X − V
reproduce Eq. (3) exactly (substitute and differentiate). The elastic energy at fixed V,
U(X; V) = X²(X − 2)²/4 + (λ/2)X² + (λβ/(2(1 − β)))(X − V)², gives Eq. (5) with −∂U/∂X. Checked numerically: Eq. (8)
integrated as printed and the energy form agree to 3e-10 (README, Step 1).

**Choices the paper leaves open, and what is done.**

- "Immediate snap" (the paper's Tsnap = O(De⁻¹)) is not defined as a test on a trajectory. Here: the truss crosses
  X = 0 during its first fast excursion after release (before the first minimum of X). This is the paper's
  distinction between X(0+) < X− and X(0+) > X+ (p. 20). A test by elapsed time (a crossing before a fixed T) is not
  used: near the end of the pseudo-bistable band the creep before the snap lasts only about 0.4, shorter than such a
  threshold.
- The paper integrates to T = 50 and leaves cells blank if there is no crossing. For λ < 1/4 the relaxed truss has its
  inverted state and a truss that does not snap at once never snaps; for λ > 1/4 every truss snaps eventually. The
  boundary computed here (first excursion) is therefore the edge of the blank region for λ < 1/4 and the lower edge of
  the pseudo-bistable band for λ > 1/4.

## 2. Part B: the strip on a frictional table

| Item | Value used | Source |
|---|---|---|
| strip | planar inextensible elastica of length L, bending stiffness EI; gravity neglected (L/Lg ≪ 1) | pp. 2-3 |
| boundary conditions | clamped vertically at the top, θ(0) = 0; no moment at the tip, θ'(L) = 0; tip in point contact with the table | p. 3 |
| shape equation | EIθ'' = −Fx cos θ − Fy sin θ; t = (sin θ, −cos θ) | p. 3 |
| friction | tip held if \|Fx\| ≤ µFy (Eq. 1); kinetic friction µk = 0.8 µ once it slides | pp. 1-2 |
| contact | without adhesion: the normal force Fy > 0; where it reaches zero the tip lifts off | p. 1 (contact force from the substrate) |
| loading | vertical strain εy = 1 − y0/L increased slowly from the straight strip | p. 2; SM p. 7 (steps of 0.025 to 0.7) |
| small-strain solution | tan √fy = √fy, fx/fy = √(4εy/fy), √fy ≃ 4.4934, µc ≃ 0.4451√εy (Eq. 3) | p. 3; SM Eqs. (14)-(18), p. 9 |
| end of point contact | when θ(L) reaches π/2; semicircle estimate εy ≃ 1 − 2/π ≃ 0.363 | p. 3 |
| paper's simulation | chain of N = 30 spheres, overdamped, extensible (arc length within a few percent), excluded volume, Lennard-Jones contact at every sphere, small random initial displacements, kb = 9.0e4 γub0, kst = 2.25e5 γu/b0 | p. 2; SM pp. 6-7 |
| solver here | shooting from the clamp with unknowns θ'(0), fx, fy; RK4 with 200 steps (converged to 1e-9 against 400 and 800); Newton with a finite-difference Jacobian, tolerance 1e-11 | `frictional_strip.py` |
| sliding tip | the tip moves downhill on E(ξ) until \|fx\| = 0.8 µ fy; the stop is found by Illinois false position to \|fx/fy − 0.8 µ\| < 1e-9 | `frictional_strip.py` |
| lift-off and held bands | the point beyond the frictionless position where fy = 0, and the edges of the interval held by µ around it, by bisection | `frictional_strip.py` |
| index check | chain of 100, 200 and 400 rigid links, bending energy (1/(2h))Σ(φi − φi−1)², the tip kept on the table by a stiff penalty (1e7) | `frictional_strip.py` |

**Choices the paper leaves open, and what is done.**

- How the slip proceeds is not part of the elastica theory. Here the tip slides quasi-statically (the shape relaxed at
  every tip position) downhill on E(ξ) until |fx| = 0.8 µ fy, the kinetic friction of the paper's simulations. The
  slip condition is checked continuously in the strain (the paper's simulations check it during a continuous push;
  its phase diagram is sampled every 0.025).
- After the first slip the tip position at larger strain depends on the further history; the default run reports
  the first slip, the push on to ε = 0.2 at µ = 0.225 (for Fig. 3a) and one push-and-back history.
- The partially slipped state needs areal contact and is not modelled. Its onset (tip angle 90°) is computed.

## 3. References and numbers, confirmed in the PDFs

Confirmed in the PDFs: the arXiv numbers, versions
and page counts (50 pages; 10 pages with the supplement), the titles and authors. Not printed in the arXiv PDFs, so
not confirmed there: the journal volumes, pages or article numbers and DOIs (taken from the published
references).

## 4. Inputs not stated

None is needed. Both models are dimensionless and complete as printed. Neither paper states data or code
availability.

## 5. How the figures were read

All figures were rendered from the arXiv PDFs at 300 dpi and read in pixels. Axes were calibrated on tick marks found
in the image (dark runs leaving the axis frame), except where stated.

- **Gomez Fig. 5a** (p. 14). Frame x = 365 (λ = 0.1) to 1193.5 (λ = 0.3); y = 1096.5 (Tind = 0) to 527.5 (Tind = 5),
  ticks at y = 982, 868, 755, 641 for Tind = 1-4. Map colours compared with the colour bar (ticks at x = 419, 558,
  696, 833, 972, 1110 for log10 Tsnap = −1.5 ... 1). Rule: in the single pixel column of λ (no averaging), scan down
  from Tind = 5 to the first pixel whose colour lies within distance 10 of the colour bar; the pixel above it, when it
  is a blend of white and that colour, places the white/map interface by its coverage. Columns where the pixel above
  belongs to a drawn curve are marked (λ = 0.2480: under the red dotted curve). The steps of the map in λ fall at the
  grid values λ = 0.1 + 0.2i/99 (seen at three steps). The tolerance term of one map cell in each direction was set
  after a first comparison with the values of this example.
- **Gomez Fig. 9** (p. 24). Panel (a): x = 406.5 (ε = 1e-6), 1e-4 tick at 810.5 (202 px per decade); y fitted to 16
  tick marks, y = 967.27 − 185.11 log10 T (rms 0.22 px). Panel (b): 1e-4 tick at x = 1773.5, 1e-2 tick at 2169
  (197.75 px per decade; the axis ends at 10^−1.92, not at 1e-2); y fitted to 21 ticks, y = 1110.20 − 217.35 log10 T
  (rms 0.20 px). The markers are spaced 0.369 decade in ε, so each marker is compared at its own measured ε.
  **Data points of the legend symbols.** The "=" sign of each legend entry gives its row centre (panel a: y = 931.0,
  977.0, 1023.0, 1069.0; panel b: 926.75, 972.75, 1018.75, 1064.75). The box centres of the circle and the square lie
  0.5 px below their rows (panel b: 0.75 and 0.25), and these symmetric symbols define the data points: x = 460.75
  (panel a) and 1432.0 (panel b), y = row centre + 0.5 px. Measured offsets of the box centre from the data point:
  up-triangle 2.5 px up (panel b: 2.75 px), right-triangle 3.25 px right and 1.0 px down (panel b: 3.5 px right,
  0.75 px down). **Reading rule, the same for every marker of both panels.** The colour mask around a marker is
  cross-correlated with the mask of the legend symbol of its series; the best integer shift carries the legend data
  point to the marker. A marker is used when at least three quarters of the legend symbol's pixels are matched
  (partly hidden markers below that are not used). Dots of the same-coloured dotted curve joined to a marker add
  pixels but do not move the match. With the box centre instead, two squares of the Tind = 7 series read 67.20 and
  33.49 (boxes 21 × 21 and 20 × 23 px, enlarged by the curve), with the outline rule 65.15 and 32.46.
- **Sano Fig. 2** (p. 2). Least-squares fits to the tick marks: x = 322.73 + 985.29 ε (ticks at x = 421.5, 519.5,
  618.5, 716.5, 815.5, 1012.5 for ε = 0.1-0.7; rms 0.23 px) and y = 963.95 − 722.25 µ (ticks at y = 819.5, 675, 530.5,
  386.5, 241.5 for µ = 0.2-1.0; rms 0.19 px). Markers by colour (P magenta, CS green, PS cyan), kept only within 5 px
  of a grid node ε = 0.025k, µ = 0.05j (`sano_fig2_grid.json`; "." = hidden by the curve, the crosses or the
  photographs). Solid curve: centre of the topmost dark run of at least 5 px in each pixel column (the line is 10-16 px
  thick); its end at the last column with a thick run (x = 650-651, ε = 0.333), minus the round cap of half the line
  width (5 px).
- **Sano Fig. 3a** (p. 3). Frame x = 1422.5 (ε = 0) to 1818.5 (ε = 0.3); f = (2444.5 − y)/23.8 from the zero line and
  the tick at f = 10 (y = 2206.5). Simulation markers (µ = 0.225): cyan squares (fx) and blue diamonds (fy), centres of
  their boxes. Used only as differences.
- **Sano Fig. 4c** (p. 4). Small panel; calibrated on the labels "0" and "0.6" (ε) and "0" and "0.8" (x_end/L),
  centred on their ticks. Used only as a difference.
