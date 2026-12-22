# Setup card: probing a pressurized spherical shell

| Row | Value |
|---|---|
| Structure | hemispherical shell of radius R = 25.4 mm, thickness h = 327 um (R/h = 78), with an inward dimple at the pole (depth 0.4 h, half-width 11.7 deg, the paper's Eq. 2) |
| Material | E = 1.26 MPa, nu = 0.5 (paper Sec. 4); modelled as a Hookean shell (small strain: largest membrane strain 0.25 % on the preloads, 1.2 % on the p = 0 probe path, 1 % at the saddles, 6 % at the inverted state; N = 200) |
| Model | axisymmetric shell on the meridian: N = 200 segments, 2N-3 unknowns (nodal r, z); energy of stretching and bending (Knoche and Kierfeld 2011), discretised second order |
| Held | clamped at the equator by holding the last two nodes. The experimental acrylic base is absent from the energy model; pole on the axis |
| Loaded | live depressurisation p on the shell as the enthalpy G = E + pV (V: volume to the equator plane); then the pole height imposed = the probe, force F = -dG/dz0 |
| Varied | pressure p/p_c = 0 to 0.38 (the paper's eleven levels); perfect and dimpled shells; R/h = 64 to 121 for the indentation length |
| Computed | force-displacement curves, F_max(p), buckling pressure, transition states (index 1), energy barriers, probe work |
| From the paper | geometry, material, defect, pressures, normalisations (Secs. 2-4, Eqs. 1-5); all inputs are the paper's - none fitted |
| Chosen here | N (from a refinement study), Newton tolerances (from the measured round-off), the probe as an imposed pole height (the paper's rigid sphere of radius 0.61 h is represented by pole contact over the sampled compressive branch. Physical contact releases at zero force) |
