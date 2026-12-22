# Setup card: a dimple in a pressurized hemispherical shell (Lee et al. 2016)

Source: A. Lee, F. López Jiménez, J. Marthelot, J. W. Hutchinson, P. M. Reis, "The geometric role of
precisely engineered imperfections on the critical buckling load of spherical elastic shells",
J. Appl. Mech. 83, 111005 (2016), doi:10.1115/1.4034431 (final published version, MIT Open Access
copy). Pages are the journal's (111005-1 to -11). All figures in that PDF are embedded raster images
(no vector curves), so the data below were read from pixels (`lee_read.py`).

## The paper's setup

| Row | Paper | Where |
|---|---|---|
| Structure | hemispherical shell, clamped at the equator; experiments R = 24.85 mm, t = 230 ± 11 µm, R/t = η = 108; computations also at η = 100 and 200 | Secs. 2.1, 2.4, 8.1; p. 3-4, 8 |
| Material | VPS, E = 1.255 MPa, ν = 0.5 (assumed); FEM: incompressible neo-Hookean | Sec. 2.1, Sec. 3; p. 3-4 |
| Clamp | thick band (2 mm) at the equator in the experiments; u = W = W' = 0 at the equator in the shell theory | Sec. 2.1 p. 3; Sec. 6 p. 7 |
| Load | depressurisation of the inside: uniform live pressure p on the outer surface; p_max = largest pressure difference reached (maximum of the Riks path in the FEM) | Secs. 2.3, 3.2; p. 3, 5 |
| Normalisation | κ_d = p_max/p_c with p_c = 2E/√(3(1−ν²)) (t/R)² (Eq. 1); δ̄ = δ/t; w̄ = w/t (pole deflection beyond the defect) | Eq. 1, Secs. 4, 7 |
| Defect, experiments | inward axisymmetric dimple at the pole, amplitude δ = −w_I(0) from 0 to 542 µm (δ̄ ≤ 2.36), shape set by the mold thickness t_mold = 585, 975, 1170 µm; shapes from the FEM of the mold indentation, shown only at δ = 207 µm (Fig. 3b); width grows with t_mold and with δ | Secs. 2.1-2.2, 3.1; Fig. 3 |
| Defect, computations | Gaussian dimple w_I = −δ exp(−(β/β0)²) (Eq. 2; the PDF text layer drops the minus sign, Fig. 3b plots −w_I/δ = 1 at the pole); width parameter λ = [12(1−ν²)]^¼ η^½ β0 (Eq. 3, β0 in rad) | Eqs. 2-3, p. 5 |
| Paper's FEM | Abaqus/Standard, axisymmetric CAX4RH, 1000 elements along the meridian, 6-30 through the thickness, NLGEOM, Riks | Sec. 3, p. 4-5 |
| Paper's shell theory | small strain/moderate rotation (Sanders-Koiter), axisymmetric ODEs, pole deflection prescribed and p unknown, live pressure | Secs. 5-6, p. 5-7 |
| Data compared | Fig. 4: κ_d against δ̄, experiments (3 molds) and FEM lines; Fig. 5b: p̄ against w̄ for η = 100, β0 = 8.83°, δ̄ = 0.03, 0.1, 0.3, 1 (ODE and FEM; ODE-FEM p_max within 0.9 %); Fig. 6a: κ_d against δ̄ for λ = 1.5 to 5 (ODE, FEM η = 100 and 200); Fig. 6b: envelope Eq. 23; Fig. 7a: plateau level against λ | pp. 4, 8, 9 |
| Mode | FEM and ODE assume axisymmetry; Hutchinson's analysis (their ref. 23) found no non-axisymmetric bifurcation before the axisymmetric maximum; non-axisymmetric localized structures appear only far into postbuckling | Sec. 6, p. 7-8 |

## The model here and each choice the paper leaves open

| Row | Value | Basis |
|---|---|---|
| Model | the axisymmetric Hookean shell on the meridian (Knoche and Kierfeld 2011 energy), open hemisphere, `reconfig.models.axisym_shell_clamped`; the dimple through `ProfileDomeShell` (`profile_dome.py`), which builds the same rest shape with any inward depth profile | the model reproduces Abbasi et al. 2021 (p_max 0.4168 vs 0.42 ± 0.01 measured; `examples/probing_spherical_shell`); the profile class is tested against `ClampedDomeShell` |
| Material | Hookean, ν = 0.5, in units R = 1, Y = Et = 1, bending modulus (t/R)²/9 | paper's ν; assumption: membrane strains stay small at the states compared (largest strain reported per state) |
| Clamp | last two meridian nodes held (the discrete clamp of that model) | equivalent to u = W = W' = 0 to the order of the scheme (the model's verification) |
| Load | live pressure through the enthalpy G = E + pV, V to the equator plane | the paper's live pressure; its "dead vs live: virtually no difference" is not tested here |
| p_max | the largest maximum of p along the equilibrium branch (pseudo-arclength in (q, p) from the rest state), over pole deflections w/t <= 15; every maximum located on the curve where dp/ds changes sign; the first maximum is reported too | the paper's definition, "the maximum pressure attained in the analysis" (Sec. 3.2); the w/t <= 15 window is a choice (the paper's Fig. 5b shows w/t <= 10) |
| Gaussian cases | η = 100, the paper's λ grid; the Fig. 5 width β0 = 8.83° (λ = 2.669) | the paper's FEM η = 100; the paper shows λ collapses η = 100 and 200 |
| Experimental cases | η = 108; the three FEM profiles of Fig. 3b (δ = 207 µm, δ̄ = 0.90) read from the figure, normalised to 1 at the pole and scaled by δ̄ | assumption: the paper's width growth with δ is left out (only the δ = 207 µm shapes are published); exact in shape at δ̄ = 0.90 only |
| Mesh | N = 800 meridian segments | refinement study (`results/mesh_check.txt`): second order, N = 800 within 2e-4 of the Richardson value |
| Barrier route | the free-shell branch through the fold: states on its descending part at the target pressure, Newton at that pressure, Hessian index checked | each state is an equilibrium of the unprobed shell; a check against the probe route at two pressures was planned and not completed (README) |
| Not modelled | non-axisymmetric deformation; the experiments' intrinsic defects (δ̄ = 0 shells buckle at 0.69 ± 0.06); thickness variation (6.6 %) | outside an axisymmetric model of a single dimple |
