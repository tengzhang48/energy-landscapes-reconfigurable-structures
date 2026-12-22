# Setup of the probing-spherical-shell example (Step 0)

Source: A. Abbasi, D. Yan, P. M. Reis, "Probing the buckling of pressurized spherical shells",
J. Mech. Phys. Solids 155, 104545 (2021), doi:10.1016/j.jmps.2021.104545, 15 pages. Pages are those
of the article (104545-1 to -15). Every item of the task brief's table was confirmed in the PDF text
(_flow.txt) unless marked below; the figure axes and curves were read from the raster figures by
pixel analysis (`paper_read.py`; calibration from the axis ticks, checked on the theory lines).

## 1. The paper's setup, confirmed in the PDF

| Item | Paper | Source | Confirmed |
|---|---|---|---|
| shell | hemisphere, R = 25.4 mm, h = 327 ± 11 um, R/h = 78 | Secs. 2, 3.2 | yes (p. 3, Sec. 3.2) |
| support | clamped at the equator (thick band in the experiments, ~5 mm) | Secs. 2, 3.3 | yes |
| defect | axisymmetric dimple at the north pole, INWARD, w_I(beta)/h = (delta/h)(1 - beta^2/beta0^2)^2 for beta <= beta0, 0 beyond; Fig. 2b shows w_I(0)/h = -0.4; delta/h = 0.4 ± 0.02, beta0 = 11.7° ± 0.05° | Eq. 2, Fig. 2b | yes (p. 4) |
| material | incompressible neo-Hookean in the FEM, E = 1.26 ± 0.01 MPa, nu ~ 0.5 | Sec. 4 | yes (p. 6) |
| paper's FEM | Abaqus/Standard, S4R, 300 x 600 elements, a quarter of the shell with symmetry; rigid indenter (R3D4), hard frictionless contact; geometric nonlinearity | Sec. 4 | yes (p. 6) |
| loading | (i) uniform live pressure on the outer surface (inside depressurised); (ii) at fixed p, indentation displacement xi imposed along the radial line at polar angle theta; F the reaction | Secs. 2, 4 | yes (pp. 3, 6) |
| indenter | rigid sphere, tip radius a = 200 um | Sec. 3.3 | yes (p. 5) |
| normalisation | xi_bar = sqrt(1 - nu^2) xi/h; F_bar = FR/(2 pi D), D = Eh^3/12(1 - nu^2); p_bar = p/p_c, p_c = 2E/sqrt(3(1 - nu^2)) (h/R)^2 (Eq. 1) | Eqs. 1, 3-5 | yes (pp. 2, 5); p_c = 278 Pa with the printed values (computed) |
| pressures, Fig. 4 | 11 levels p_bar = 0 to 0.38; xi_bar up to 8; experiments solid, FEM dash-dot | Fig. 4 legend, Sec. 5.1 | axis ranges 0..8 on both axes read from the labelled ticks; the eleven legend entries overlap in the raster and are taken from the text ("11 levels, 0 to 0.38") |
| knockdown | measured 0.42 ± 0.01; FEM 0.43; probing extrapolation (cubic on F_bar_max) 0.44; upper limit p_lim = 0.36 gives the critical load within 2 % | Secs. 3.2, 5.2, Fig. 5b | yes (pp. 4, 8-9) |
| probe angles | theta = 0, 5, 10, 12, 15, 30 deg (stage 1 uses theta = 0 only) | Sec. 5.2, Fig. 5b | yes (p. 8) |
| perfect shell, p = 0 | F/(Eh^2) against xi/h; Reissner Eq. 7 (linear), Pogorelov Eq. 8 (c = 0.19); transition 0.3 < xi/h < 0.5 | Fig. 7, Eqs. 7, 8 | yes (p. 10); the axes are LOG-LOG (from the tick geometry); Eq. 8's printed form has the squares on (R/h) and (F/(Eh^2)): F/(Eh^2) = 3 pi c (h/R) sqrt(xi/h) - confirmed on the figure's magenta line, which fits sqrt(xi/h) with power 0.4994 |
| zone of the probe | r_z = first zero of w(r); Reissner: r_z = 3.9 [12(1 - nu^2)]^{-1/4} sqrt(Rh) = 2.25 sqrt(Rh); FEM for 64 <= R/h <= 121 in Fig. 8 | Eq. 9, Fig. 8, App. B | yes (pp. 11-13, 13) |

Figure axes and curves were read from the raster JPEGs by pixel analysis (`paper_read.py`;
calibration from the labelled ticks, checked on the theory lines); the marker styles of Fig. 5b and
the legend colours of Fig. 4 are taken from the figure legend as read.

## 2. The model here (`reconfig.models.axisym_shell_clamped` + `dome.py`)

- Continuum energy: the Hookean shell of the spherical-capsule example (Knoche and Kierfeld 2011,
  Eqs. 3-7): stretching e_s, e_phi and bending K_s, K_phi per rest area
  w = Y/(2(1-nu^2)) (e_s^2 + 2 nu e_s e_phi + e_phi^2) + EB/2 (K_s^2 + 2 nu K_s K_phi + K_phi^2),
  discretised on the meridian: stretching on segments, bending at nodes, second order in N^-1.
- Geometry: OPEN hemisphere, meridian from pole to equator, nodes at equal REST arc length; the
  stress-free shape carries the dimple of Eq. 2 (radial inward deviation), so the rest state is
  strain-free exactly.
- Boundary conditions: r = 0 at the pole (the meridian continues as its mirror image: K_phi = K_s
  there); the equator is clamped by holding the last two nodes at their rest position (edge point
  and edge rotation; the true clamped solution displaces the penultimate node by O(h^2), the order
  of the scheme - refinement in verification/axisym_shell_clamped).
- Loading: live pressure as an enthalpy G = E + pV with V the volume enclosed between the shell and
  the plane of the equator (the edge does not move); p > 0 is the depressurisation. A net external
  pressure does the work -p dV on the shell, hence the + sign.
- Probe (theta = 0): the pole height z_0 is imposed (equivalently the indentation xi), the other
  unknowns equilibrate, and F = -dG/dz_0 is the probe force. The paper's rigid sphere of radius
  a = 200 um (a/h = 0.61) was also modelled (`dome.ContactProbe`: active nodes constrained to the
  sphere, the contact set only grows, and the pole is pinned to its lowest point): over the
  COMPRESSIVE part of the response (F >= 0) the contact stays a single point at the pole - at
  p = 0 up to xi_bar = 4 and at p_bar = 0.38 through the last positive-force sample - because the
  sphere is sharper than the dimple it makes, so the pole-imposed model and the contact model agree
  there. The equivalence is not tested for the tensile part: past xi/h ~ 1.2 at p_bar = 0.38 the
  equilibrium continuation would need a tensile force, which a one-sided contact cannot supply, and
  the constrained Hessian at the zero-force point is positive (releasing the pole exposes the
  negative mode), so a contact-only tip releases there.
- Units: R = 1, Y = Eh = 1, EB = (h/R)^2/(12(1-nu^2)) = (h/R)^2/9 for nu = 0.5; p_c = 4 sqrt(EB)
  exactly. Paper normalisations in `dome.py` (xi_bar, F_bar, F/(Eh^2)).
- Material difference (assumption with condition of validity): the paper's FEM is 3D incompressible
  neo-Hookean; ours is a small-strain Hookean shell. Condition: membrane strains remain small.
  Largest absolute meridional or hoop membrane strain, by state (max over |e_s|, |e_phi|; N = 200
  unless stated): 0.25 % on the prebuckled pressurised states (0.12 % at p_bar = 0.19, 0.25 % at
  0.38); 1.17 % on the p_bar = 0 probe path over its compressive part to xi_bar = 8 (0.84 % at
  N = 400; 0.36 % on the p_bar = 0.38 path); 0.98 % at the p_bar = 0.19 transition state; 6.2 % at
  the inverted state (6.1 % at N = 151). The assumption holds for the displayed responses and is
  weak at the inverted state.

## 3. Numbers chosen here (not in the paper)

| Quantity | Value | Reason |
|---|---|---|
| meridian segments N | 200 for the curves, 400 for the reference numbers | refinement study with the indentation taken from the PRELOADED pole (the paper zeroes the travel at contact with the pressurised shell, Sec. 3.3): F_bar at (p_bar = 0.19, xi/h = 2) is 1.477154, 1.536796, 1.552584 and 1.556677 at N = 50, 100, 200 and 400. N = 400 is 0.0875% below the Richardson reference 1.558041 |
| Newton tolerance | max |grad G| below 1e-8 of the pressure-force scale, above a round-off floor 1e-17 N^2 | measured round-off floor: 1e-13 at N = 100, 1.5e-11 at N = 800 |
| probe stepping | adaptive, starts at 0.3 h, halved on failure | cold-start Newton fails for large indentation at N >= 800 (the pole tilt grows like ln N under a point constraint) |
