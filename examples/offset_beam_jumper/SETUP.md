# Offset elastica setup

Guo et al., *Advanced Science* 11, 2404404 (2024), pp. 3–4 and 9 and Supporting Information (ADVS-11-2404404-s012), Supplementary Texts 1–2 and Figs. S1, S3 and S4. [Article and supplement](https://doi.org/10.1002/advs.202404404)

| Input | Value and source |
|---|---|
| Straight reference | Length S = 100 mm, width b = 12.7 mm, thickness t = 50 µm. Beam bends across its thin section. Fig. 2 and finite element methods. |
| Material | E = 194 GPa, ν = 0.3, density 7850 kg m⁻³ in the reported model. The static inextensible elastica uses E only. |
| Clamps | Left at (0,0), right at (S−h,−v), both horizontal, as drawn in Fig. 2A–D. Positive y points up. |
| Geometry controls | h/S = 0.4 and v/S = 0, 0.1, 0.2, 0.3, 0.4, 0.5 for Fig. 2D–H. Vary fixed h/S and solve for v/S at the free pitchfork for Fig. 2C. |
| Driven tests | A rigid body moves up at a fixed horizontal station 0.1S inside each clamp, as described on pp. 4 and 9. The central reference uses x = (S−h)/2 and the symmetric shortening h/S = 0.4 from the adjacent tests. |
| Probe approximation | Smooth frictionless point tip under the centerline. Contact material coordinate is solved on the evolving beam. The guide supplies the horizontal reaction. The paper illustrates the probe and gives its station. Tip radius, contact law settings, initial gaps and center loading details remain unspecified. Supplementary Fig. S1 gives a separate h/S = 0.60 comparison with downward actuation. |
| Actuation zero | D = 0 at first contact in the computed configuration. The E/F overlays use a contact-zero estimate for each digitized FEA series. |
| Numerical resolution | 40 sine modes and 120 Gauss points on each integrated interval. Refine mode count and arclength step independently. |

Write normalized arclength as s ∈ [0, 1] and express the tangent angle as θ(s) = Σ aₖ sin(kπs). Integrate (cos θ, sin θ) to construct the centerline. This makes the beam exactly inextensible at the kinematic level. Elastic energy in units of EI/S is ½ ∫ (dθ/ds)² ds, with I = bt³/12. The endpoint multipliers enforce both coordinate constraints. For unloaded equilibria count eigenvalue signs in the nullspace of the endpoint Jacobian using the Lagrangian Hessian. This covers small perturbations in the planar angle basis with both clamps fixed. The paths use stiffness-preconditioned projected descent and line search. This model treats a uniform strip, omitting gravity, transverse plate stiffness, axial and shear compliance, and self-contact. It resolves the first-period free buckling family in the phase map.

At the free pitchfork the tangent oscillates over one complete pendulum period with a turning angle at each end. For excursion α relative to the end force, use m = sin²(α/2) and normalized chord c = 2E(m)/K(m) − 1. The turning-angle condition gives 1 − h/S = c cos α and v/S = c sin α. The same full-period solution predicts either well energy from the chord length and resolves its phase from the end angle. The numerical check solves the symmetric free equilibrium and localizes its symmetry-breaking eigenvalue without imposing the turning-angle constraint.

For an engaged probe solve the horizontal and vertical contact position at an unknown arclength. Stationarity in that coordinate aligns the contact force with the normal. The guide fixes x and does zero work. F ≥ 0 denotes upward probe reaction on the beam. Upward unilateral contact is valid on the chosen branch when the normal points upward and all beam crossings of the shaft at x are at or above the tip. Under prescribed force, the Hessian includes admissible variations of the contact height. Under imposed contact height it includes only variations compatible with the fixed tip and clamps. Pseudo-arclength tracks stationary shapes through the fold for diagnostic purposes. A held-tip relaxation includes the tip as a unilateral boundary. The stress comparison uses the maximum bending section stress recovered by integration of force and moment balance, apart from possible through-width or local contact stress in the FEA fields.

## Figure readings

The stored readings are in `fig2_readings.json`; the calculations need nothing else from the paper. To repeat the
readings, render page 3 of the article PDF at 1900 px height (with your own copy) and run the digitizer from this folder:

```bash
pdftoppm -f 3 -l 3 -scale-to 1900 -png article.pdf page
python digitize.py page-03.png
```

Fig. 2C samples the purple boundary and tabulates the experimental symbols on their printed grid. Fig. 2D traces each stress-colored centerline and uses the clamp separation to set the physical scale. The printed stress maxima are transcribed. The colored traces in Fig. 2E/F and point values in Fig. 2G/H represent the paper's FEA. Hatched bars in G/H are experimental means read at the tops of the bars. The readings use the printed axes and the original native raster orientation. At that size, one pixel is about 0.004 N and 0.15 mm on G/H. Marker center and bar edge estimates are typically within two pixels. The E/F force traces have approximately 0.01 N vertical reading precision and a contact zero read to about 0.5 mm. A two-sided nearest point distance measures agreement between shapes, allowing for different sample locations from the digitized centerline. [Digitized values](fig2_readings.json)
