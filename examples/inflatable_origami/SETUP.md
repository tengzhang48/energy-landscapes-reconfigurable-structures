# Setup check

Source: D. Melancon, B. Gorissen, C. J. García-Mora, C. Hoberman, K. Bertoldi, "Multistable inflatable origami
structures at the metre scale", *Nature* 592, 545–550 (2021), doi:10.1038/s41586-021-03407-4, and its
Supplementary Information (SI; pages as printed, "N of 31"). Main-text pages are the journal pages 545–550.

## 1. What the paper computes and what it does not

- Closed-form geometry of a triangle turned about its edge BC: volume V_ABC (Eq. 1, p. 545; SI Eq. 1), compatible
  height w_A^c (Eq. 2, p. 545; SI Eq. 3), incompatibility Δ_ABC = ||AC_xy|| sin(α_xy − α) (Eq. 3, p. 546; SI
  Eqs. 6, 8, 11), largest volume (SI Eq. 14), inflation constraint h = Γ^Vmax/Γ^c (Eq. 4, p. 546; SI Eq. 15).
- Designs from two triangles: Designs I (SI Eqs. 33–36), II (Eq. 37), III (Eqs. 38–40).
- Pressure–volume curves of centimetre-scale prototypes (Fig. 2j; SI Fig. S23) and the energy E = ∫ p dV of the
  mean curves (SI Eq. 44, p. 24).
- No mechanical model, no finite elements, no stiffness or modulus, no transition state, no minimum energy path.

## 2. Units and conventions

Lengths in units of ||AB|| of triangle 1 (||AB(1)|| = 1), volumes in ||AB||³. Angles: α at A between AB and AC, β at
B between AB and BC (p. 545). A triangle is deployable if β ∈ [π/4 − α/2, π/2 − α] (SI Eq. 2). Both triangles of a
design share vertex A, so one height w describes the whole closed-form deployment.

## 3. Choices where the paper leaves room

| Point | What the paper says | What is done here | Why |
|---|---|---|---|
| a. Which edges are joined in Designs II, III | text: ||AB(1)|| = ||AC(2)|| (SI pp. 12, 14) | ||AB(2)|| = ||AC(1)|| | Eqs. (37), (40) give w_c(1) = w_c(2) only this way (checked to 1e-15); the printed III-C Δmax is then reproduced |
| b. Number of facets counted in V and Δ for Designs I, II | V = 2n(V1+V2), Δ = 2n(Δ1+Δ2) with α1+α2 = π/n (SI Eqs. 33–34) | V = 4n(V1+V2), Δ = 4n(Δ1+Δ2): every facet of both layers | a closed star with α1+α2 = π/n has 2n facets of each type per layer; Figs. S11c, S12c plot this volume (V_c ≈ 0.10 and 0.085) |
| c. Arc-length metric and logarithm in h | "arc lengths measured on the Δ_ABC–V_ABC curve" (p. 546); base not stated | Euclidean arc length in (V/‖AB‖³, Δ/‖AB‖), log10 | the sign of log h does not depend on the metric (it says whether the expanded state comes before the largest volume); magnitudes are compared as differences only |
| d. Rounded design angles | I-A printed to 1°, II-B and III-C to 0.1° | printed angles, β(2) from Eqs. (36), (37), (40); I-A and II-B also on the boundary log h = 0 (below) | the printed I-A and II-B are said to have log h = 0 (SI p. 12) |
| e. Rest angle of the hinges | prototypes assembled flat (SI p. 20, steps 4–6), coated with silicone in the deployed state and cured there (SI p. 19, lines 295–296; SI p. 20, steps 7–8); "our prototypes have a non-zero rest angle in the initial stable state" (SI p. 20) | rest = fraction of the deployed fold angle at which a hinge carries no moment (0 = flat, 1 = deployed); rest = 0 for the pictures; the stable states are mapped over (κ, rest) for rest = 0, 0.25, 0.5, 0.75, 1 and finer where they change, for I-A, I-A*, II-B, II-B*, II-B43.6 and III-C (`rest_map.py`) | the paper gives neither the hinge stiffness nor the rest angle, and the number of stable states depends on both |
| f. Prototype size | ||AB|| = 60 mm for I-A (p. 547); not stated for II-B, III-C | results in ||AB|| units; millilitres only where ||AB|| = 60 mm is stated | — |

## 4. Designs used

Angles in degrees; β(2) from the angle relation unless printed values are used.

| Design | α(1), β(1) | α(2), β(2) | source |
|---|---|---|---|
| I-A (printed) | 22, 35 | 68, 14.466 (printed 14) | p. 547; SI p. 12 |
| I-A* (on log h = 0 at α(1) = 22) | 22, 34.971 | 68, 14.366 | rounds to the printed angles |
| II-B (printed) | 43.6, 25.2 | 46.4, 33.314 (printed 33.5) | p. 548; SI p. 12 |
| II-B* (on log h = 0 at α(1) = 45, chosen here) | 45, 24.203 | 45, 32.334 | the design on log h = 0 closest to the printed Δmax (0.1 %) and to V_c read from Fig. S12c (0.4 %) |
| II-B43.6 (on log h = 0 at the printed α(1) = 43.6) | 43.6, 24.855 | 46.4, 31.370 | the boundary design at the printed α(1): Δmax −1.0 % and V_c +2.5 % from the paper |
| III-C (printed) | 37.1, 30.0 | 37.1, 40.522 (printed 40.6) | p. 548; SI p. 14 |
| II-neg (chosen here) | 45, 25 | 45, 36.78 | a Design II next to II-B* with log10 h = −0.21, to see what log h < 0 does |

The printed II-B angles give log h < 0 (not inflatable) and Δmax/||AB|| = 0.123 with these formulas, not the
printed 0.0858 and log h = 0. On the boundary log h = 0, Δmax changes slowly with α(1): 0.0850 at the printed
α(1) = 43.6° (II-B43.6) and 0.0859 at α(1) = 45° (II-B*). II-B* is chosen here as the boundary design closest to the
printed Δmax; the choice moves Δmax by 1 % and V_c by 2 %, and the bending stiffness above which the expanded
state is lost by the amount given in the README. II-B and II-B* are both carried through Part 2; II-B43.6 is
computed beside II-B*.

## 5. The elastic model (an assumption; none is given in the paper)

The paper's words: "stiff triangular building blocks" connected "to stretchable hinges", and "for hinges with low
enough bending stiffness, we expect the energy profile of the closed origami to show two local minima ... separated
by an energy barrier caused by the deformation of the facets and the hinges required to accommodate geometric
incompatibility" (p. 546). The model (model.py):

- each facet has its own three nodes; facet edges are springs, energy (k_f/2) L0 ε²;
- along each hinge the two facets' copies of the edge are tied by a distributed zero-length spring:
  (k_s/2) ∫ |gap|² ds, gap linear along the hinge; this is hinge stretching (in any direction);
- each hinge has a rotational spring (k_b/2) L0 (θ − θ0)², θ0 from the flat state (point 3e);
- enclosed volume of the surface through the mean positions of each vertex's copies;
- pressure as −pV; no gravity (samples were submerged in water, SI p. 24); no contact between facets.

Dimensionless ratios (||AB|| = 1, k_s = 1): κ = k_b/(k_s ||AB||²) and ρ = k_f/(k_s ||AB||²). Energy unit
k_s ||AB||³, pressure unit k_s (k_s is per unit hinge length and per unit gap area, N/m²). Assumed: ρ = 10³ (facets stiff; 10² and 10⁴ tested); κ is scanned (it
decides bistability, Part 2). Not modelled: anisotropy of the hinge (a film hinge is soft out of plane and stiff in
plane), the silicone layer as a separate material, facet thickness (SI Fig. S19), contact.

Unknowns: 9 per facet (16 facets for Designs I, II: 138 unknowns after removing 6; 8 facets for III: 66).
Rigid motions are removed by holding facet 0 (node 0 fully, node 1 in y and z, node 2 in z).

## 6. Loading, start state, boundary conditions

- Inflation with water from a syringe pump at 10 ml min⁻¹ (p. 548; SI p. 24): quasi-static volume control.
  Model: the elastic energy minimised at prescribed enclosed volume V; the Lagrange multiplier is the pressure p.
- Start state: the flat state, V = 0 (the prototypes start near flat with a rest angle, SI Fig. S19).
- Pressure control (Part 2, section 4): E − pV at fixed p; deployment and folding pressures are the folds of the
  equilibrium path.
- Free unit: no support (submerged); only rigid motions removed.

## 7. Algorithm parameters (not in the paper; chosen here)

| Step | Method | Parameters |
|---|---|---|
| minima | L-BFGS (reconfig.find_minimum) then Newton with a positive-definite shift | |grad| ≤ 1e-11, or ≤ 1e-9 where the energy change of a Newton step is below the rounding of E (measured floor 1e-11 to 5e-10) |
| volume control | Newton on the Lagrangian, natural continuation in V | ΔV = V_c/100 (115 steps) to 1.15 V_c; constrained Hessian index at every step |
| transition state | Newton refinement (reconfig.refine_saddle), started from the minimum at the volume where the pressure of the volume path falls through zero (an equilibrium at fixed volume, p = 0 there), then from the two path points beside it, then from their straight interpolation | |grad| ≤ 1e-10 and one negative Hessian eigenvalue; otherwise "transition state not found" and no barrier is reported |
| minimum energy path | reconfig.jax.descent from the transition state ± 1e-3 along the negative mode | steps ≤ 2e-3, at most 40,000; an unfinished end is relaxed (L-BFGS, then Newton); where that does not converge it is continued downhill (L-BFGS up to 20,000 iterations, then up to 2,000 Newton steps), in run.py and in scans.py |
| κ_c | follow the expanded minimum, κ × 1.1 per step from 1e-8 or 1e-7, then 8 bisections | Newton at each κ; minimum = converged, positive-definite, V > V_c/2 |
| stable states over (κ, rest) | follow the flat-side and the deployed-side minimum from κ = 1e-8 to 1e-3, κ × 1.15 per step, the factor square-rooted after a failed step and squared back after a success; a minimum is lost when a step of 0.055 % fails | Newton at each κ, \|grad\| ≤ max(2e-11, 1e-3 κ); a step is accepted if Newton converges, the Hessian stays positive definite and the shape moves by less than 0.2 of the flat-to-deployed distance |
| pressure curve (Part 2, sections 3–5) | ∇E = p∇V followed by pseudo-arc-length in (x, p) (reconfig.continuation) | p scaled by 1e-2; steps 0.01–0.2; at most 6,000 steps or V = 1.12 V_c |
| methods compared (Part 3) | BITSS, NEB with climbing image, simplified string method, climb along the softest mode, Newton | listed in methods.py with every setting |

## 8. Numbers checked in the PDF

| Number or statement | In the PDF? | Where |
|---|---|---|
| triangles (30°, 50°), (30°, 33°); log h = −1.46 and 0.322 | yes, as printed | p. 546 |
| I-A (22°, 35°), (68°, 14°); Δmax/‖AB‖ = 2.67 × 10⁻² | yes | p. 547; SI p. 12 |
| II-B (43.6°, 25.2°), (46.4°, 33.5°); 8.58 × 10⁻² | yes | p. 548; SI p. 12 |
| III-C (37.1°, 30.0°), (37.1°, 40.6°); 9.93 × 10⁻² | yes | p. 548; SI p. 14 |
| Designs IV from one triangle with threshold β*_IV | yes | Eq. 5, p. 548; SI Eq. 32 |
| ‖AB‖ = 60 mm | yes, for I-A only | p. 547 |
| 3D-printed facets, thin polyester hinges, 0.5-mm silicone | yes (two 0.5-mm PLA layers, 0.002-in polyester, two 0.5-mm coats of Ecoflex 00-30) | p. 547; SI p. 19 |
| water at 10 ml/min | yes | p. 548; SI p. 24 |
| I-A pressure rises monotonically; II-B and III-C negative pressure, larger for III-C | yes | p. 548 |
| threshold of Δmax/‖AB‖ dependent on materials and fabrication | yes | p. 548 |
| arch built from Design III units | yes (6 III-C and 7 III-C′, cut and joined by rectangular facets) | p. 549, Fig. 3 |
| what the shelter is built from | a Design I layer merged with Design IV layers truncated into quadrilaterals; its folded state is the expanded compatible state of both layers, its inflated state their initial state (not modelled here) | Fig. 4, p. 549 |
| no energy, transition state or minimum energy path in the main text | yes; the SI has only E = ∫ p dV of measured curves | SI p. 24, Fig. S23 |
| log h of I-A, II-B (0), III-C (0.544), IV-D (0.508) | yes, in the SI | SI pp. 12, 14, 15 |

## 9. Estimated inputs

The paper gives no stiffness, no rest angle and no size of the III-C and II-B prototypes. They are estimated from
the paper's own text, photographs and curves, with material data from data sheets; `estimate.py` computes
everything that follows from them. Figures were measured on the pages rendered at 600 dpi. Results that use these
inputs are differences, never checks (README, "Estimated inputs").

| Input | Evidence and how it was measured | Low | Best | High |
|---|---|---|---|---|
| hinge film thickness | "0.002-in thick polyester film" (SI p. 19) | 50.8 µm | 50.8 µm | 50.8 µm |
| film modulus | Mylar A 50 µm product information (DuPont Teijin Films): 3800 MPa machine direction, 4100 MPa transverse (ASTM D882) | 3.8 GPa | 3.95 GPa | 4.1 GPa |
| facet thickness | two 0.5-mm PLA layers per face (SI p. 19) | 1.0 mm | 1.0 mm | 1.0 mm |
| facet modulus | Ultimaker PLA technical data sheet, version 3.006: tensile 2346.5 MPa (ISO 527), flexural 3150 MPa (ISO 178) | 2.35 GPa | 2.75 GPa | 3.15 GPa |
| silicone coat thickness | "0.5 mm-thick layer" (SI p. 19); the coating is repeated, two layers (SI p. 20) | 0.5 mm | 0.75 mm | 1.0 mm |
| coat modulus | Ecoflex Series technical bulletin (Smooth-On): Ecoflex 00-30, 100 % modulus 10 psi = 68.9 kPa; small-strain modulus of a neo-Hookean solid with that secant, 3 × 68.9/1.75 | 69 kPa | 94 kPa | 118 kPa |
| Poisson's ratio of film and facets | assumed (a typical value; the paper gives none) | 0.4 | 0.4 | 0.4 |
| hinge gap width | Fig. S17 (SI p. 19): gaps between the printed faces of a building block 10, 12, 14 px wide (half-maximum width; median of 27 profiles 12 px); cutting-mat grid 90 px per half inch beside the block | 1.41 mm | 1.69 mm | 1.97 mm |
| play of the pins | pins 2.65 mm, sockets 2.8 mm inside (SI p. 19): 0.075 mm each way, 0.15 mm across a hinge | | 0.15 mm | |
| ‖AB‖ of III-C (calibrated on a volume) | injected volume from the start to the expanded state: 10.40 ml (Fig. 2j), 10.97 ml (Fig. S23c, energy minimum); V_c = 0.04754 ‖AB‖³; start flat (low, best) or at V_0 = 0.25 V_c (high). The paper states 60 mm for I-A only | 60.3 mm | 61.3 mm | 67.5 mm |
| opening of the initial state | Fig. S19b (SI p. 22), II-B with coat, side views, scale bar 1 cm = 127 px: apex to apex 125 px initial, 239 px deployed (outer surfaces), less two layers of facet and coat (3–4 mm = 38–51 px; the deployed value divided by cos 30° for the facet slope at the apex). Apex-height ratio | 0.38 | 0.43 | 0.48 |
| measured barriers of III-C | Fig. S23c (SI p. 25), energy curve, 86.0 px per mJ: E(0) = 1.413 mJ (rows 1146–1157), peak 6.634 mJ at 7.11 ml (rows 697–708), minimum 0.006 mJ at 10.97 ml; ±0.07 mJ per point (half the line width) | | forward 5.22 mJ, back 6.63 mJ | |
| rest from the fabrication | the coat is cured on the deployed unit (rest 1, SI p. 20, steps 7–8), the film is joined flat (rest 0, steps 4–6): rest = the coat's share of the bending stiffness of the film-and-coat strip about its neutral axis, over the material ranges | 0.069 | 0.252 | 0.505 |

Derived (estimate.py): bending stiffness of the hinge strip per unit width D = 4.5e-5, 5.8e-5, 8.7e-5 N m;
k_b = D / w = 0.023, 0.034, 0.062 N. Two independent values of k_s: the film stretched across the gap,
E_film t / w = 1.14e8 to 1.23e8 N/m²; the coat stretched alone, E_coat t_coat / w = 2.0e4 to 7.0e4 N/m². A third,
calibrated on the measured forward barrier of III-C (5.22 mJ), is given in the README with the model results.
Not estimated: the facet stiffness ratio ρ of the model (its facets stand for the printed faces only in that they
are much stiffer in their plane than the hinges; ρ = 10³ is kept, and κ_c changed by 0.1 % between 10² and 10⁴).
