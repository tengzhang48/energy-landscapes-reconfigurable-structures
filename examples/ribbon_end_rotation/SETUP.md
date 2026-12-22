# Setup check: the ribbon with a rotated end

Source: W. Huang, T. Yu, D. Vella, K. J. Hsia, M. Liu, "Exploiting dynamic bifurcation in elastic ribbons for
mode skipping and selection", *J. Mech. Phys. Solids* 190, 105721 (2024), doi:10.1016/j.jmps.2024.105721.
Page numbers are those printed in the article (1 to 21).

Written before the long runs; the rates, the frame labellings and the dynamics rows (start, snap point) were
corrected after an independent review. Each line gives the value used here and where it comes from.

## Geometry and material

| Quantity | Value | Source |
|---|---|---|
| length L | 1.0 m | p. 9 |
| width W | 0.2 m ("trivial and can be canceled out") | p. 9 |
| thickness h | 0.01 m | p. 9 |
| Young's modulus E | 100 MPa | p. 9 |
| density rho | 1000 kg/m^3 | p. 9 |
| EI1 / EI2 | 400.00 (= (W/h)^2, Eq. 5) | p. 9, Eq. (5) |
| GJ / EI2 | 1.4562 | p. 9 |
| EA | E W h = 2.0e5 N | Eq. (5) |
| EI2 = E W h^3 / 12 | 1.6667 N m^2 | Eq. (5) |
| natural shape | straight, no natural curvature or twist | p. 6 |

EI1 resists rotation about the surface normal m1 (bending in the plane of the ribbon); EI2 resists rotation
about the width direction m2 (bending out of the plane). This is the pairing of Eqs. (3)-(5) with the frame of
Eq. (7). The paper uses two labellings of the frame. On p. 5 (the frame is "aligned to the width, the surface
normal, and the local tangent") and in Eq. (12) (the convention of Bergou et al.) m1 is the width direction; in
Eq. (7), Fig. 1A and the definition of S+/S- (p. 3: "m1(1/2) is the surface normal") m1 is the surface normal, and
Eqs. (3)-(5) are written for that choice. Read with m1 the normal, Eq. (12) would give in-plane bending EI2. Here
m1 is the normal (Eq. 7) and in-plane bending has the stiffness E W^3 h / 12. The test with circular arcs is in
`verification/discrete_elastic_rod`.

## Model

The paper's discrete elastic rod (Section 3.2, Eqs. 8-13), implemented in `reconfig.models.discrete_elastic_rod`:
N nodes and N - 1 edges, edge angles theta, stretching, two bending terms and twist, curvatures from the
averaged directors as in Eq. (12). N = 200 (p. 9). The paper's static diagrams come from AUTO-07P on the
continuous Kirchhoff rod (Section 3.1) and from the discrete model by dynamic relaxation. Here the statics use
the discrete model only, solved by Newton steps and arc-length continuation. The continuum limit is
checked by repeating at N = 100, 200 and 400.

Reference frames: the paper (following the DER literature) carries the reference frame along in time. Here the
reference frame of each edge is the parallel transport of a fixed field (e_x, e_z) to the current tangent. The
discrete twist (theta^i - theta^(i-1) + reference twist) is the same physical quantity in both. This gauge makes
the energy a function of the unknowns alone, which the saddle searches and the continuation need. The
invariance under a change of gauge is one of the model checks.

## Boundary conditions (Eq. 7, p. 5; discrete form p. 6)

| End | Prescribed | Source |
|---|---|---|
| left, s = 0 | nodes x0, x1 and angle theta^0: x0 = (0, 0, 0); first edge along m3(0) = (cos a, 0, -sin a); m1(0) = (sin a, 0, cos a), m2(0) = (0, -1, 0) | Eq. (7); p. 6 "the first two nodes {x0, x1} ... as well as the first twisting angle theta0 ... are constrained" |
| right, s = L | nodes x_{N-2}, x_{N-1} and angle theta^{N-2}: x_{N-1} = (L - dL, -dW, 0); last edge along e_x; m1 = e_z, m2 = -e_y | Eq. (7); p. 6 |
| rotation | the left end turns by alpha about +e_y through x0 (right-hand rule: the end tangent tilts toward -z for alpha > 0) | Eq. (7), Fig. 1D ("Rotate about y axis") |
| external loads | none (no gravity) | Eq. (6) with f_e = 0, tau_e = 0; the paper gives no external load |

Open: the paper does not say where the clamp sits within the clamped end edge. Here x0 = r(0) and
x_{N-1} = r(L). The elastica check (`verification/discrete_elastic_rod`) shows that the discrete clamp then acts
like a continuum clamp at the middle of the end edge, so the effective length is L - L/(N-1) (0.5 % shorter at
N = 200). This is the same for any rod model clamped this way, and it vanishes as N grows.

## Loading (Section 2, Sections 5-7)

Order: (1) end-shortening dL along x; (2) shear dW of the right end along -y; (3) rotation alpha of the left end.
Pages 3, 10-11 and Figs. 1, 4.

| Case | dL/L | dW/L | alpha | Source |
|---|---|---|---|---|
| planar beam | 0.20, 0.25, 0.30, 0.35, 0.40 | 0 | 0 to 1.5 | Fig. 3 |
| ribbon, both paths | 0.40 | 0.37 | 0 to 1.0 | Fig. 4 |
| fold angles | 0.35 to 0.40 | 0.37 | | Fig. 5A, B |
| fold angles | 0.40 | 0.35 to 0.40 | | Fig. 5C, D |
| dynamics, path 1 and path 2 | 0.40 | 0.37 | rate 7.5e-4 (Fig. 8A; 5e-4 in Fig. 9A) to 0.25 rad/s (legends "75e-5" ... "25e-2") | Figs. 8, 9 (the p. 13 text writes "pre-shear dL/L = 0.37", a typo for dW/L) |
| mode skipping | 0.35 to 0.40 | 0.40 | rates 0.01 and 1.00 rad/s | Figs. 10, 11 |
| mode selection | 0.40 and 0.35 | 0.40 | stop at 0.36 and 0.27 | Figs. 12-14 |

Start state of the rotation: the U+S- shape (path 1) or the U+S+ shape (path 2) at alpha = 0. These are reached
in the paper by compressing into U+ and shearing. Which S branch is reached depends on the shearing (p. 3). Here
the start states are the stable shapes at alpha = 0 found by minimisation, named by the signs of z(1/2) and
m1(1/2) . e_y (p. 3).

## Dynamics (Eqs. 6, 14, 15; p. 6, p. 9)

| Item | Paper | Here |
|---|---|---|
| damping | F_dam = -nu M qdot (Eq. 15); nu is called dimensionless but has units 1/s (nu~ = nu t*, Eq. 29) | the same |
| inertial time | t* = (rho h L^4 / B)^(1/2), B = E h^3 / 12 (Eq. 26) | t* = 1.0954 s |
| integrator | implicit Euler (Eq. 14), dt = 0.1 ms (p. 9) | implicit Euler with dt = 0.1 ms as in the paper for all underdamped and moderately damped runs; dt = 0.02 s for the overdamped (nu = 1e3) delays, where halving it changes the delays by 0.04 % or less (0.01 rad/s); the implicit midpoint rule (dt = 0.5 ms) to check the energy balance |
| masses | "a lumped mass (and angular mass) at each node (and edge)" (p. 6); values not given | node mass rho W h times the node's length; edge angular mass rho W h (W^2 + h^2) / 12 times the edge length (polar moment of the rectangle). Open choice, both limits run for the overdamped delay: the angular mass of the thin direction only, rho W h^3 / 12 (400 times smaller), changes it by 0.5 % or less (0.01 rad/s) |
| start | alpha0 = 0 with the rotation rate switched on at t = 0 (Section 6.1) | the fast runs (1.00 rad/s, Figs. 10, 12, 13): the same. The overdamped delay runs (nu = 1e3): the same, from rest in U+S- at alpha = 0. The underdamped delay runs (nu = 1e-3): on the static branch at alpha_c2 - 0.05 with the branch velocity, so that no start transient is excited, and at 0.1 and 0.25 rad/s also from rest at alpha = 0. The slow-rotation skip tests: alpha held at alpha_c1 + 1e-3, the fold state released at rest (at 0.01 rad/s alpha changes by about 0.005 rad during a snap) |
| snap point | "the difference between the actual snap-through point and the quasi-static fold point is defined as the angle delay" (p. 12); the circles mark it: in the overdamped runs (Figs. 6A, 8A, 9A) where the curve arrives on the static lower branch, in the underdamped runs (Figs. 6B, 8B, 9B) at the first minimum of z(1/2) after the jump; in Fig. 6C T_s runs from the fold time to the circle. No tolerance for the arrival is stated. Section 7.1 uses "the first local minimum" to classify skips | overdamped: the first time z(1/2) comes within 1e-3 L of the static lower branch at the current alpha (also 5e-4 and 2e-3 L); underdamped: the first minimum of z(1/2), the lowest value before z rises 0.01 L above it; for both also the angle where z(1/2) passes zero, an event the paper's curves define the same way (read from Fig. 8A). Each run stops on its event, not after a fixed time |

Scaling laws of the paper (Section 4.4): underdamped T_s ~ alpha_dot^(-1/5), Delta alpha ~ alpha_dot^(4/5)
(Eqs. 46, 47); overdamped T_s ~ alpha_dot^(-1/3) nu^(2/3), Delta alpha ~ alpha_dot^(2/3) nu^(2/3) (Eqs. 48, 49).

## Numbers from the task message

| Statement | In the PDF? |
|---|---|
| mu_fold = +-1.7818, Z_fold(1/2) = -+0.3476, sigma_fold = 7.5864 | Confirmed, Eq. (37), p. 8. Recomputed from Eqs. (35)-(36): sigma = 7.586378, mu = 1.781776, Z(1/2) = -0.347601, each within half a unit of the last printed digit (differences 2.2e-5, 2.4e-5, 1e-6). They are the fold of the planar small-slope (quasi-linear) clamped beam with one end rotated, without shear, in the rescaled variables mu = alpha (dL/L)^(-1/2) (end rotation), Z = z/L (dL/L)^(-1/2) (midpoint height) and sigma = (P L^2 / B)^(1/2) (axial force). The paper compares them with the beam (Fig. 3C), not with the ribbon. Sign: with dz/dx(0) = +mu the lower branch folds at Z = -0.3476; Fig. 3 shows the mirror image. Eq. (34) as printed lacks a factor mu (it is the shape for unit end slope). |
| delay ~ rate^(4/5) underdamped and (rate x damping)^(2/3) overdamped | Confirmed, Eqs. (47) and (49). In the text of Section 6.1 the T_s exponents are given as "-1/5 and -1/3 for over- and underdamped cases, respectively", the reverse of Eqs. (46), (48) and Fig. 7B |
| statics by AUTO-07P continuation of an anisotropic rod; dynamics by DER | Confirmed, Sections 3.1-3.2 |
| no transition state and no minimum energy path in the paper | Confirmed: the text mentions "energy barrier" only qualitatively (pp. 14-15); no saddle, path or barrier is computed |

## Further inconsistencies in the paper, noted, not used

- Section 7.2 text: fast rate "alpha_dot = 100"; Fig. 12 caption: 1.00 rad/s; Fig. 12C shows the rotation
  reaching 0.36 at t of about 0.36 s, so 1.00 rad/s.
- Section 7.1 text: "fast loading (alpha_dot = 0.01 rad/s, blue curve)" for Fig. 10C; the caption gives
  fast = 1.00 rad/s.
- Fig. 11: the legend gives squares for Type 1 and triangles for Type 2; the text calls the energy-release jump
  Type 1 (Fig. 10C, slow) and the delay jump Type 2 (Fig. 10A, fast), but the slow, weakly damped points of
  Fig. 11F (where Fig. 10C lies) are triangles. The symbol labels appear exchanged.
