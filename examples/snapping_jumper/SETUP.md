# Setup of the snapping jumper example (Step 0)

Source: B. Gorissen, D. Melancon, N. Vasios, M. Torbati, K. Bertoldi, Inflatable soft jumper inspired by shell
snapping, *Sci. Robot.* 5, eabb1967 (2020), doi:10.1126/scirobotics.abb1967. Pages 1–7 are the article; the
Supplementary Materials (sections S1–S6, no printed page numbers) are cited by section, equation and figure.

Each item gives the paper's value with its source, then what this example does. Where the paper leaves a choice
open, both limits are run.

## 1. The paper's model

| Item | Paper | Source | Here |
|---|---|---|---|
| code | ABAQUS 2018/Standard | p. 1; S4 | JAX finite elements written for this example (`reconfig.models.axisym_solid`) |
| kinematics | axisymmetric, finite strain | p. 1; S4.B | the same |
| element | CAX4H: 4-node bilinear axisymmetric quadrilateral, hybrid | S4.B, S4 "Separate inner and outer caps" | 4-node bilinear quadrilateral, 2 x 2 Gauss points, constant volume change per element (mean dilatation, the Q1/P0 element; CAX4H is its exactly incompressible limit) |
| mesh | "at least four elements through thickness" of the thinnest cap | S4.B | 4 to 24 elements through the thickness, elements 0.25 to 3 times as long along the arc as through the thickness (`studies/convergence.py`; README) |
| material | incompressible Gent, W = −(μ J_lim/2) ln(1 − (I1 − 3)/J_lim) | Eq. 11, S4 | the same with the isochoric invariant Ī1 = J^(−2/3) I1, plus a volumetric energy (κ/2)(ln J̄)² per element, κ/μ = 10⁴; at 10⁵ ΔE changes by 0.02 % (roller) and 0.45 % (thick clamped) with 8 elements through the thickness (README; Section 4 below) |
| parameters | (μ, J_m) = (0.35 MPa, 24) for Elite Double 32, (0.06 MPa, 24) for Elite Double 8 | S4, after Eq. 11 | the same; single caps in units μ = 1, R = 1, as the paper normalises them |
| loading | incompressible fluid supplied to a cavity; hydraulic fluid ρ = 1000 kg/m³, B = 2000 MPa | p. 1; S4.A, S4.B | cavity volume prescribed exactly, the pressure is its Lagrange multiplier (the fluid compressibility changes the volume by p V/B, about 10⁻⁶ of ΔV here, and is neglected) |
| solver | modified Riks | p. 1; S4.B | pseudo-arc-length continuation in (displacements, pressure) with Newton corrections and the exact Hessian |
| end of the analysis | p = 1.5 p_c, p_c = 2E(t/R)²/√(3(1 − ν²)), E = 3μ, ν = 0.5, so p_c = 4μ/η² | Eqs. 13, 14 | each path is followed past the isochoric point, which is all that ΔE and Δy_pole need |

## 2. Single caps (Fig. 1)

Geometry. A spherical cap of mid-surface radius R, thickness t = R/η and polar angle θ (Fig. 1B, p. 1). The base is
the horizontal plane y = R cos θ: S1, Eqs. 1f and 1h, put the outer and inner base corners (points 6 and 7) at
y = R_i cos θ_i on the spheres of radius R(1 ± 1/(2η)). Cases (p. 1–2):

| Case | η | θ | base |
|---|---|---|---|
| thin, clamped | 30 | 60° | clamped |
| thick, clamped | 8.5 | 60° | clamped |
| thick, roller | 8.5 | 60° | roller |

Ring. The actuators' inner cap has a ring under its base, from the inner corner x7 to x6 + w_ring, of thickness
t_ring (S1.B, Eqs. 6a–6c), with R/t_ring = 30 and R/w_ring = 10 for all prototypes (S2). Fig. 1 does not say
whether the single caps carry it; the sketches of Fig. 1B (inset) and Fig. 1C (legend) draw a flange at the base, of
about that size. Here: with the ring of S2 (first choice) and without it (other limit).

Boundary conditions. u_x = 0 on the axis (S4.B, S4 "Separate inner and outer caps").
- Clamped: "clamped boundary conditions at the base" (p. 1), not defined further. The sketches draw the clamp
  (hatching) under the ring. Here: the bottom face of the ring fixed (first choice); without the ring, the base face
  of the cap fixed (other limit).
- Roller: for the separate inner cap the paper imposes "u_y = 0 at the connection between the base of the cap and the
  angular ring" (S4, "Separate inner and outer caps"). The legend of Fig. 1C draws a pin on rollers whose triangle
  overlaps the ring with its apex at the point where the cap's outer face meets the ring's top face: on the page
  rendered at 600 dpi the triangle's axis lies 1 to 2 px from that junction and 32 px from the ring's outer end.
  The inset of Fig. S15A and the snapshots of Fig. S15E put the pin at the same outer base corner. Here: u_y = 0 at
  the outer base corner (x6, R cos θ) on the ring's top face, nothing else; the cap and its ring can turn and slide
  about that circle. The other reading, u_y = 0 at the ring's bottom node below the corner, is run as a
  sensitivity (README).

Pressure and volume. The fluid fills a cavity above the cap (p. 1, gray region of the Fig. 1B inset), so the
pressure p acts on the convex face; Movie S1 is described as "uniform external pressure" (S6, movie legends). The
cavity is drawn with walls at the outer base corner (Fig. 1B inset, Fig. S15A inset). The paper does not give the
cavity reference node or how the cavity is closed at the base. Here: the cavity is closed by the fixed base plane
z = R cos θ and a vertical wall at the corner, and ΔV is the increase of its volume. The pressure then acts on the
convex face only: the derivative of ΔV with respect to the vertical displacement of every node, the corner
included, is the consistent nodal load of a unit pressure on the face, and the equilibrium path is the set of
stationary points of E_el − p ΔV. One extra term remains, a radial load 2π p r_c (z_c − R cos θ) at the corner,
which is zero when the corner stays in the base plane (roller, and clamped without ring) and of second order when
it rides on the clamped ring. `tests/test_cavity_closure.py` checks this for every support option. (A closure by
the plane through the corner's current height would load a corner that is free in z with the pressure of the
closing disk, p π r_c², cancelling the whole vertical pressure force on the face.)

Start state: the stress-free cap at p = 0, ΔV = 0 (Fig. 1B, Fig. 1C).

## 3. Quantities compared

- ΔE, Eq. 1 (p. 1): the area between the equilibrium path Γ, from the volume limit point (black marker) to the
  isochoric point on the lower branch (white marker), and the vertical line between them. Fig. S14 (S4) gives the
  same area as ΔE23 − ΔE34. Here it is computed two ways: the area, −∫_Γ p dV along the computed path, and the drop
  of elastic energy E_el(limit point) − E_el(isochoric point). Along an equilibrium path dE_el = p dV, so the two
  agree when the path is resolved.
- Δy_pole: "the distance traveled by the pole during the instability" (p. 1). The paper does not say which point of
  the pole (outer face, mid-surface or inner face). Here: all three are reported; the outer face (the loaded face)
  is compared.
- Printed values (p. 1–2): thin clamped ΔE = 1.50 × 10⁻⁵ μR³, Δy_pole = 1.31 × 10⁻¹ R; thick clamped
  4.78 × 10⁻⁶ μR³, 6.30 × 10⁻² R; thick roller 8.00 × 10⁻⁴ μR³, 2.67 × 10⁻¹ R.

## 4. Choices this example tests

| Choice | Values run | Why |
|---|---|---|
| ring at the base | with (R/30 by R/10), without | not stated for Fig. 1 |
| clamp | ring bottom face fixed; cap base face fixed (no ring) | not defined in the paper |
| roller support | outer base corner on the ring's top face; ring's bottom node below it | read from sketches |
| pole point | outer face, mid-surface, inner face | not stated |
| elements through the thickness | 4 to 24 | the paper gives only the minimum, 4 |
| element length along the arc / element thickness | 3, 2, 1, 0.5, 0.25 | not stated |
| κ/μ | 10⁴ (all parts), 10⁵ (convergence check), 10³ and 10² (Part 3 only, to test the survey methods) | our nearly incompressible stand-in for the hybrid element |

## 5. Two-cap actuators and the jump (Fig. 2; S1, S2, S4, S5)

Attempted, not reproduced (README, Part 1). The paper simulates each actuator as one axisymmetric body with one
fluid cavity, "roller boundary conditions (ux = 0) on the rotational axis of symmetry" and "a no vertical
displacement boundary condition at the point of contact between the two caps (Fig. S13A)" (S4.B, PDF p. 21); the
supports it gives for separate caps (PDF p. 23) belong to its design maps (Fig. 3, S15, S17), which "neglect the
coupling between the two caps" (p. 4). `studies/actuators.py` does the same (Eqs. S1-S6, R_i = 30 mm, the ring of
Eqs. 6a-6c, μ = 0.35 MPa for both caps of A and B and the inner cap of C, 0.06 MPa for the outer cap of C), with the
outer cap's base bonded to the ring; sharing only point 6 lets the base sink into the ring. The outer cap alone
(`studies/outer_cap.py`, base fully fixed) is compared with Fig. S17D: its highlighted curve is the 10th of 20
(η_o = 12.105 on the grid of Fig. S17A, not the caption's 12.9). Readings of the paper's figures: `paper_readings.toml`.

## 6. Estimated inputs (the paper does not give them)

Used only in `studies/jump_model.py`, which evaluates the paper's own mass-spring model (S5) with the paper's printed
ΔE and Δy_pole. Every result that depends on them is given at the best value and over the range (README).

| input | evidence (page, figure, how measured) | low | best | high |
|---|---|---|---|---|
| rubber density (g/cm³) | low: the paper's own 3D simulations, "a density of ρ = 1000 kg/m3 for the silicone rubber" (S4.A, PDF p. 20); best: Elite Transparent base, the same maker's addition silicone, safety data sheet of 27/11/2023 (cut-dental.de, Elite_Transparent_20231127_GB.pdf), 1.08 g/cm³; the sheets of Elite Double 8 (16/05/2024) and Elite Double 32 (17/05/2024) give "not available"; high: typical value for filled addition silicones, source needed | 1.00 | 1.08 | 1.15 |
| inner cap volume, design C / D (cm³) | stated geometry, Eqs. 1-6, R_i = 30 mm (S1, S2); volume of revolution | 10.00 / 22.67 | 10.00 / 22.67 | 10.00 / 22.67 |
| ring volume, C / D (cm³) | Eqs. 6a-6c, R_i/30 by R_i/10 | 1.22 / 1.54 | 1.22 / 1.54 | 1.22 / 1.54 |
| outer cap volume, C / D (cm³) | Eqs. 1, 3; η_o, θ_o of C (S2) and D (p. 5) | 9.17 / 17.17 | 9.17 / 17.17 | 9.17 / 17.17 |
| m_i, C / D (g) | "the mass of the inner ... cap" (p. 4): low without the ring at 1.00 g/cm³, best and high with the ring (molded with the cap, Fig. S2) at 1.08 and 1.15 | 10.0 / 22.7 | 12.1 / 26.2 | 12.9 / 27.8 |
| m_o, C / D (g) | outer cap volume at the three densities | 9.17 / 17.2 | 9.90 / 18.5 | 10.55 / 19.7 |
| h_imp, C (mm) | y_i at t = 0 in the paper's Fig. S19 (PDF p. 26, 600 dpi, 9.85 px per mm), ±3 px; cross-check: the rest pole height above the ring's bottom (17.8 / 16.0 / 14.2 mm, outer / mid / inner face) minus the pole displacement at the volume limit in Fig. S13E (8.65 mm, `paper_readings.toml`) gives 9.1 / 7.4 / 5.6 mm, which bracket 6.8 | 6.5 | 6.8 | 7.1 |
| h_imp, D (mm) | as above, Fig. S19, 2.44 px per mm, ±3 px | 13.2 | 14.4 | 15.6 |

Not included in the masses: the air in the cavity (the jumps are made with air, S3; 0.05 g) and the tube (not in the
paper's model).

## 7. Numbers used from the paper, checked in the PDF

| Number | Found | Where |
|---|---|---|
| ABAQUS/Standard, axisymmetric, four-node bilinear axisymmetric solid elements, incompressible Gent, modified Riks | yes | p. 1; S4 (CAX4H) |
| (μ, J_m) = (0.35 MPa, 24) and (0.06 MPa, 24) | yes | S4, after Eq. 11 |
| thin cap θ = 60°, η = 30, clamped: ΔE = 1.50 × 10⁻⁵ μR³, Δy_pole = 1.31 × 10⁻¹ R | yes | p. 1 |
| thick η = 8.5 clamped: 4.78 × 10⁻⁶ μR³, 6.30 × 10⁻² R | yes | p. 2 |
| thick η = 8.5 roller: 8.00 × 10⁻⁴ μR³, 2.67 × 10⁻¹ R | yes | p. 2 |
| R_i = 30 mm; θ_o = 90°, η_o = 16.5 | yes | p. 2; S2 |
| designs A (η_i = 30, ratio 1), B (8.5, 1), C (8.5, 5.8) | yes | p. 2; S2 |
| ΔE = 0.875, 5.67, 31.4 mJ; Δy_pole = 7.68, 7.55, 20.89 mm | yes | p. 2 |
| only design C jumps, 42.9 mm | yes | p. 3; S3.B (design D also jumps, 283 mm) |
| mass-spring model predicts the jump from ΔE and the pole positions | yes | p. 4; S5 |
| Fig. 3 maps ΔE and Δy_pole over (η_i, θ_i); no isochoric snapping for thick shallow caps | yes | p. 3; Fig. 3; Fig. S15 |
| asymmetric deformation for some designs | yes | p. 3–4; Figs. S12, S16 |
| no search for transition states or minimum energy paths; no statement of stability under each control | yes: none of "barrier", "saddle", "transition state", "minimum energy", "Hessian" occurs; "stable" occurs only in reference titles | whole PDF |

Also needed, and found in the PDF: the base is a horizontal cut (Eqs. 1f, 1h); the ring
dimensions (S2); the roller position (S4; Figs. S15A, S15E); the fluid bulk modulus (S4); the joint of the two caps
(S2; Fig. S2); the supports of the actuator (S4.B; Fig. S13A). Not found anywhere: the definition of "clamped", the
ring of the single caps, the pole point, the mesh size, the masses of the reduced model.
