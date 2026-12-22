# Setup check: the signal chain of Raney et al. (2016)

Source: J. R. Raney, N. Nadkarni, C. Daraio, D. M. Kochmann, J. A. Lewis, K. Bertoldi, "Stable propagation of
mechanical signals in soft media using stored elastic energy", *Proc. Natl. Acad. Sci. USA* 113, 9722-9727 (2016),
doi:10.1073/pnas.1604838113, and its Supporting Information (SI, 9 pages). Page numbers below are the journal's
(9722-9727) or the SI's (SI p. 1-9).

## 1. The chain model (Eq. 3, p. 9724)

    m x_i'' - k (x_{i+1} - 2 x_i + x_{i-1}) + gamma x_i' + dV/dx_i = 0

x_i is the displacement of the mass of unit i perpendicular to d, measured from the lower-energy stable state
x^s1 = 0; the higher-energy stable state is x^s0 > 0 (p. 9723, Fig. 1C, D). The static energy used for the landscape
is the potential part of the same model:

    E(x) = sum_i V(x_i) + sum_i (k_i / 2) (x_{i+1} - x_i)^2.

| Quantity | Value | Source |
|---|---|---|
| m | 0.419 g | SI p. 2 |
| gamma | 0.08 N s/m, fitted by the authors at k = 80 N/m, d = 17.5 mm; used as given, not refitted | p. 9724, SI p. 2, Fig. S4 |
| k | 80 N/m (soft), 2100 N/m (stiff); range 50-2500 N/m | p. 9723, p. 9725, SI p. 2 |
| d | 14.5-19.0 mm; 19.0 mm is the undeformed state | SI p. 2 |
| chain length | 50 units (Figs. 2, S4, S6, S8); diode 25 + 25 units | figures; p. 9725; the length behind the maps of Fig. 3B, 3C is not stated |
| start state | all units at x^s0; unit 1 displaced to x^s1 | p. 9724 |
| time integration | Newmark-beta, parameters not stated | p. 9724 |
| speed | "tracking the point of maximum particle velocity" | p. 9725 |
| width | number of units "between 10% and 90% of the transition displacement" | p. 9725 |

## 2. The on-site potential V(x; d): one tilted beam (SI p. 2, Fig. S3)

| Quantity | Value | Source |
|---|---|---|
| beam length L | 7 mm | p. 9723 |
| L/t | 18, so t = 0.389 mm | p. 9723 |
| material | neo-Hookean in one dimension, initial modulus E = 1.8 MPa | SI p. 2 (the main text, p. 9724, says "linear elastic beam") |
| elements | corotational beam elements (ref. 36, Le, Battini and Hjiaj 2011) | p. 9724, SI p. 2 |
| boundary conditions | A: u = 0, v = v0, theta = theta0; B: v = 0, theta = theta0 | Fig. S3A |
| loading | precompression v0 "according to the d value", then B moved horizontally under displacement control | SI p. 2 |
| unit force | twice the force of one beam | SI p. 2, Fig. S3 caption |
| fit | force: seventh-order polynomial (SI p. 2); V: eighth-order polynomial (p. 9725) | |

Our model (`beam.py`): corotational Euler-Bernoulli elements, 40 per beam (117 unknowns: two displacements and a
rotation at each of the 39 interior nodes; both ends clamped as in Fig. S3A); stretching neo-Hookean,
(mu/2)(lambda^2 + 2/lambda - 3) per reference volume with mu = E/3; bending EI per element. Each equilibrium is a
minimum of the beam energy at fixed u_B (trust-region Newton on the exact Hessian), so the displacement-controlled path
stays on stable branches through bifurcations. x = 0 is the equilibrium after the precompression with B free to slide;
x grows as B moves towards the other stable state. The unit force is fitted with a seventh-order polynomial between
x = -0.3 mm and the second stable state + 0.3 mm (the paper's Fig. S3B fit covers about 0 to 6.2 mm; a wider range
lets the steep walls dominate the least-squares fit); the fitted V stays within 2.8 % of V_b of the beam's own curve
at d = 17.5 mm and 4.5 % at 18.6 mm.

**Inputs the paper does not state, and what is done.**

1. **Out-of-plane depth b of the beams: not stated.** The only out-of-plane dimension printed is the thickness of the
   zigzag connector, 5.4 mm (p. 9723); the copper cylinders are 5.17 mm long (SI p. 1). We use b = 5.4 mm and do not
   fit b. Forces and V are proportional to b in this model (E b appears in both EA and EI), so the dependence is exact:
   V(x; d, b) = (b / 5.4 mm) V(x; d, 5.4 mm).
2. **Tilt of the undeformed beam theta0: not stated in the text.** Fig. S3A draws the undeformed beam as a straight
   line at 15.0 deg from the direction of d (line fitted to 946 pixels of the 400 dpi render, rms 0.002 mm), from
   A = (0, 0) to B = (1.80, -6.72) mm. We use 15.0 deg and report 14 and 16 deg.
3. **v0 as a function of d: not stated.** The two beams of a unit are mirror images about the mass, so each takes half
   of the change of d: v0 = (19.0 mm - d)/2. Fig. S3A draws v0 = 0.76 mm, which is d = 17.5 mm, the value of Fig. S3B.
4. **Stretching law.** SI: neo-Hookean; main text: linear. Both are run; V_b differs by 0.02 % at d = 17.5 mm
   (axial strains stay below about 1 %).
5. **Beam mesh: not stated.** 40 and 80 elements give V_b within 0.16 % at d = 17.5 mm (20 elements: 0.8 %); 40 is
   used. The element itself is checked against Euler buckling loads and the cantilever elastica (`verify_beam.py`).
6. **Plane stress or plane strain: not stated.** The SI describes "one-dimensional stretching and bending deformation
   ... governed by a nonlinear Neo-Hookean material model with an initial slope of E = 1.8 MPa", a one-dimensional law
   with modulus E, which is what the beam model uses by default (plane stress). The beam is 5.4 mm deep and 0.389 mm
   thick (14:1, if the depth is 5.4 mm); a strip that wide bends without strain across its depth, so plane strain,
   with modulus E/(1 - nu^2) = 4E/3 for an incompressible rubber (nu = 1/2), is the usual assumption for it. Both are
   run (`TiltedBeam(strain=...)`): plane strain raises V by a factor 1.333 at every d and leaves the positions of the
   stationary points unchanged.
7. **Fig. S3A against Fig. S3B.** The drawing of Fig. S3A (from which the tilt is read) puts the second equilibrium at
   a travel of 5.43 mm from the first (an independent reading: 5.44 mm), while the fit of Fig. S3B, for the same
   d = 17.5 mm, crosses zero again at 6.06 mm (an independent reading: 6.00 mm), and our beam gives 6.15 mm. The first
   equilibrium is drawn at B = 3.43 mm (ours 3.468 mm).

**A second potential: the paper's own V, read from Fig. 3A.** Fig. 3A plots V(x) for d = 17.0, 17.5, 18.0 and
18.5 mm from the authors' beam model. Each curve was tracked column by column on the 400 dpi render (axis from the
tick marks: 46.25 px/mm, 749 px/mJ), filled where the curves overlap (x < 1.2 mm for 17.5 mm from the mean of the
17.0 and 18.0 mm curves; x < 0.15 mm for 18.5 mm from the 18.0 mm curve), and fitted with an eighth-order polynomial,
as the paper did (rms residual 2.4-4.1 uJ). The fit is shifted so that its low minimum is at x = 0 with V = 0.
The points are in `fig3a_potentials.json`. This is the input of the authors' dynamics and statics; comparisons with
the authors' simulated numbers are like for like only with this potential, within the reading accuracy.

## 3. What is not stated about the chain, and what is done

| Item | Choice here | Why |
|---|---|---|
| chain ends | free (no spring beyond the first and last unit) | not stated |
| interface spring of the diode | soft (spring 25-26 is soft); the stiff choice is also run | not stated |
| excitation | unit 1 moved to x^s1 = 0 at t = 0 and held there; all others at x^s0, at rest (the diode is also started from its stiff end, unit 50) | p. 9724 ("displacing it ... to the low-energy one"); released at t = 0 instead, unit 1 returns to x^s0 and no front starts, for every case run |
| time integration | Newmark beta = 0, gamma = 1/2 (central difference) with dt = 2 us; checked against dt = 1 us | any consistent scheme converges to the same solution |
| chain length for k = 2100 N/m | 300 units; the speed and width are measured over units 150-250 | in 50 units the front at 2100 N/m is not steady: E/v misses DeltaV/(2 gamma) by 142 %, and the speed depends on the units fitted (`chain_length.py`); 200 and 300 units give the same steady front |
| unit spacing a (to give speeds in m/s) | 12.4 mm | not stated; Fig. 1A: dot spacing 105.4 px, scale bar 5 mm = 42.6 px at 600 dpi. Fig. 1D gives 13.5 mm. The measured speeds and the front slopes of Figs. S4A, S6A, S6B, S8B imply 12.2-12.6 mm |

Speeds are therefore compared in units per second where the paper gives a space-time map (Figs. 2E, S4B: front
slopes read from the maps) and in m/s, with a = 12.4 mm, where it gives only m/s.

## 4. Numbers used from the paper, checked against the PDF

All confirmed:

| Number | Where |
|---|---|
| L = 7 mm, L/t = 18 | p. 9723 |
| d = 19.0 mm undeformed | SI p. 2 |
| m = 0.419 g, gamma = 0.08 N s/m | SI p. 2 |
| gamma fitted at k = 80 N/m, d = 17.5 mm | p. 9724, SI p. 2 |
| k from 50 to 2500 N/m | SI p. 2 |
| neo-Hookean beam, E = 1.8 MPa, corotational elements, force doubled, polynomial fit | SI p. 2 (p. 9724: "linear elastic") |
| about 1.9 m/s (d = 17.5 mm, k = 80 N/m) | SI p. 1 (Fig. S6) |
| 3.4 +- 0.1 m/s (d = 18.6 mm, k = 80 N/m) | p. 9724 (Fig. 2) |
| about 18 m/s (d = 18.6 mm, k = 2100 N/m) | SI p. 1 (Fig. S8) |
| width about 4 (k = 80 N/m); about 20 (p. 9726) and about 25 (SI p. 2) for k = 2100 N/m | |
| width between 10 % and 90 % of the transition | p. 9725 |
| E/v = DeltaV/(2 gamma) | p. 9726 |
| E_tot, Eq. 4, N units equally spaced between x^s1 and x^s0 | p. 9725 |
| E_tot 0.2-0.3 mJ (soft) and 1 mJ (stiff), diode at d = 17.5 mm | p. 9726 |
| diode 25 + 25 units, k = 80 and 2100 N/m, d = 17.5 mm | pp. 9725-9726 |
| AND gate d_out = 16.7 mm, OR gate d_out = 18.6 mm | p. 9726 |
| no transition-state or path search in the paper | whole text |

Two remarks. The measured speeds (1.9, 3.4, 18 m/s) are experiments; the authors' simulated speeds appear only as
maps (Figs. 2E, F, S4B, 3B). And E/v = DeltaV/(2 gamma) is dimensionally consistent when v is in units per second
(the energy balance of Eq. 3 gives DeltaV v = 2 gamma E with v in units per second).

## 5. Figure readings used as references

All on 400 dpi renders, axes from the pixel positions of tick marks or tick labels (scripts kept outside the
repository; positions in the record).

| Reading | Value |
|---|---|
| Fig. S3B, d = 17.5 mm, numerical force | maximum 0.0904 N at x = 0.32 mm; minimum -0.0618 N at 5.36 mm; zero (unstable) at 3.43 mm; the fit crosses zero again at 6.06 mm |
| Fig. 3A, V_max and second well | 17.0: 0.218 mJ at 3.54 mm, 0.098 mJ at 6.52 mm; 17.5: 0.172 at 3.46, 0.082 at 5.95; 18.0: 0.127 at 2.94, 0.070 at 5.1; 18.5: 0.081 at 2.38, 0.055 at 3.97 |
| front slopes of the maps | Fig. S4B (simulation, d = 17.5, k = 80): 142.4 units/s; Fig. S4A (experiment): 150.7; Fig. 2E, 2F (simulation, d = 18.6, k = 80): 364.6, 364.5; Fig. 2A, 2B (experiment): 279.4, 281.5; Fig. S8A (experiment, k = 2100): 617.7 |
| Fig. 3C width | about 3.4 at k = 80 N/m (2.1-4.1 in the neighbouring cells), 16.4-17.1 at k = 2100 N/m (d = 17.5-18.6 mm); an independent reading of the cell at d = 17.5 mm, k = 2100 N/m gives 16.79 against our 16.39 |
| Fig. 3D E_tot | at the printed d axis, d = 17.5 mm: 0.11 mJ (k = 80), 0.36 mJ (k = 2100); d = 18.6 mm: 0.28, 1.05 mJ. The README also gives the readings at the mirrored axis (row 35.5 mm - d) |

## 6. Estimated inputs

The paper gives the beam's thickness and length as design values (L/t = 18 with L = 7 mm, p. 9723) and does not
give the depth of the beams, the tilt in the text, plane stress or plane strain, or the unit spacing. They are
estimated here from the paper's own text and photographs (`photo_estimates.py`, measured on page 2 rendered at
600 dpi; the pixel readings are stored in `results/photo_estimates.json`, so the estimates can be derived without the
paper). Every comparison that uses them is a difference (`beam_inputs.py --report`), never a PASS or FAIL.

**Which input matters (`beam_inputs.py --sensitivity`).** In the post-buckled beam the axial force stays near a
buckling load ~ E b t^3 / L^2, so V ~ E b t^3 / L times a function of theta0 and v0/L. One input at a time
(d = 17.5 and 18.5 mm): d ln V/d ln t = 2.8-3.0; depth exactly 1; plane strain x4/3 exactly; d ln V/d ln L =
-1.3 to -1.7; theta0 +-2 deg: V_b x0.86-1.16; d0 +-0.2 mm: V_b x0.79-1.21 (at 18.5 mm). The positions of the
stationary points move only with theta0, L and d0 (up to 0.54 mm), not with t, b or plane strain.

| Input | Evidence (page, figure; how it was measured) | Low | Best | High |
|---|---|---|---|---|
| beam thickness t | L/t = 18 with L = 7 mm (p. 9723), the design; beam width set by the print velocity (p. 9723), 200 um nozzle (SI p. 1). Fig. 1D, 7 beams in both images (the upper beam of unit 1 in the top image lies under the drawn label L), 19-30 intensity profiles each, perpendicular to the local tangent: full width at half maximum 0.691-0.994 mm per beam; twice the distance from the brightness ridge to the half-maximum point of the sharper side 0.465-0.619 mm (median 0.519). The sharper side rises over 4.7-5.1 px (10-90 %), the same as a straight edge of the support (4.9 px): it is an outline. The other side rises over 7.3-13.1 px: not an outline (a side face, the rounded flank of the printed filament, or layers offset in depth, seen through the translucent PDMS) | 0.389 mm (design, p. 9723) | none: the photograph cannot fix t inside the range (below) | 0.69 mm (the narrowest apparent width: an upper bound) |
| depth b | connector thickness 5.4 mm (p. 9723), the structure printed layer by layer to one height; copper cylinders 5.17 mm long, press fit, with their painted tops seen at the top surface (SI p. 1, Fig. 1D); a top view gives no depth | 5.17 mm | 5.4 mm | 5.4 mm |
| tilt theta0 | Fig. S3A drawing, line fitted at 15.0 deg. No photograph of the undeformed state. The photographed lower-energy state (Fig. 1D, top image, d = 17.5 mm) cannot narrow it: theta0 +-2 deg moves the horizontal offset of the beam's ends by about 0.1 mm, while the two beams of one unit differ by 1.07 mm (2.56 and 3.63 mm; the model at 15 deg: 3.47 mm) | 14 deg | 15.0 deg | 16 deg |
| beam length L | 7 mm (p. 9723); the drawing of Fig. S3A, 6.96 mm. Fig. 1D: the slender part of 5 beams (rows where the beam's width stays below 1.6 times its median; quintic centre line) 6.25-7.27 mm, median 6.99 mm; the range is the spread of these readings (where the roots begin) | 6.3 mm | 7.0 mm | 7.3 mm |
| undeformed d0 | 19.0 mm (SI p. 2). No photograph of the undeformed state; the range is the order of one printed filament (200 um nozzle, SI p. 1) | 18.8 mm | 19.0 mm | 19.2 mm |
| plane stress or strain | depth/thickness 7.5-13.9 over the ranges above. The free edges bend anticlastically over zones about 0.8 sqrt(R t) = 0.7-1.8 mm wide (bending radii R = 2-7 mm); the middle of the 5.4 mm depth bends in plane strain, so the factor on V lies between 1 and 4/3, below 4/3 by the edge zones | plane stress (x1) | plane strain (x4/3) | plane strain (x4/3) |
| unit spacing a | Fig. 1A (the chain with k = 80 N/m, p. 9723): 18 copper tops, mean spacing 105.64 px, scale bar 43.4 px for 5 mm: 12.17 mm (11.89-12.45 for the bar +-1 px). Fig. 1D: 13.35 mm in both images (16.34 px/mm). The stated connector length, 10 mm (p. 9723), plus a holder at least as wide as the 3.175 mm cylinder gives at least 13.2 mm. The 12.4 mm of section 3 (an earlier reading of the same photograph, bar 42.6 px) lies inside | 11.9 mm | 12.2 mm | 13.35 mm |

**Why the photograph cannot fix the thickness.** At 16.34 px/mm the design thickness, 0.389 mm, is 6.4 px, and
the blur of the photograph (10-90 % rise of a straight edge) is 4.9 px = 0.30 mm; the beams appear 0.69-0.99 mm wide
(full width at half maximum). The photograph is a top view through 5.4 mm of translucent depth: any lean of the wall
widens the image (4 deg adds 5.4 tan 4 deg = 0.38 mm), and so can the lighting. The apparent width is therefore an
upper bound. Twice the distance from the brightness ridge to the half-maximum point of the sharper side (0.465-0.619
mm, median 0.52 mm) would be the width of the top face only if the ridge were the centre line of that face, which
neither the view nor the lighting guarantees; it is reported as a reading, not as an estimate (an earlier version of
this example used it as a best value after the sensitivity run had shown which thickness closes the factor; it was
withdrawn). Inside 0.389-0.69 mm the photograph decides nothing.

**What the photographs show besides.** The supports are 20.32 and 20.56 mm apart (edge to edge) in the two images of
Fig. 1D: the same d. Against the posts of its own supports, a mass travels 4.43-4.83 mm between the two images
(Fig. 3A at 17.5 mm: x_s0 = 5.95 mm; Fig. S3B: 6.06 mm; the drawing of Fig. S3A: 5.43 mm; our beam at the stated
inputs: 6.15 mm). The two beams of one unit are not mirror images in the photograph (the model, like the paper's,
treats one beam and doubles its force). The block that holds the mass is 4.18 mm high along d (median of 20
columns beside 4 copper tops); then d0 - h = 14.82 mm against 2 L cos(theta0) = 13.52 mm, so the beams end in stubs
of about 0.33 mm, wider than the beam, and no tilt closes the geometry with L = 7 mm (2 L = 14.0 mm). The painted
copper tops measure 2.76-2.97 mm across, smaller than the 3.175 mm cylinders; they are not used as a scale.

**What the photographs cannot give.** Fig. 3A and Fig. S3B (numerical) come from the authors' beam model, which the
paper describes with L/t = 18 (pp. 9723-9724). The photographs bound the thickness of the printed beams (the
experiment) from above; whether the authors' model used the printed thickness is not stated.

**Thickness calibrated on Fig. 3A** (`beam_inputs.py --implied`). The ratio of the paper's potential to the beam
model's is nearly the same at the four d (within 0.7-2.5 % for the barrier near t = 0.5 mm, 5 % at t = 0.389 mm), so
the two differ by one stiffness scale, and inputs that only scale the stiffness (thickness, depth, modulus, plane
stress or strain) cannot be told apart by the potential. The one thickness at which the beam model, every other
input at its stated value (theta0 15 deg, b 5.4 mm, L 7 mm, d0 19.0 mm, E 1.8 MPa), gives the barrier of Fig. 3A at
d = 17.5 mm (0.1722 mJ) is 0.528 mm in plane stress and 0.478 mm in plane strain: calibrated on Fig. 3A, not
estimated. Both lie inside the range the photograph allows; the photograph neither confirms nor excludes them. The
barrier of Fig. 3A at 17.5 mm is not used as a comparison afterwards; the barrier at the other d, the higher stable
state, the positions and Fig. S3B are comparisons of shape (README, Step 5).
