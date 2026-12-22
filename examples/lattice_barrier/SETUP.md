# Setup check: embedded switching of a perforated elastomer lattice

Written before any equilibrium or continuation run; later sections add results. What they list as open
or in progress is as of that time; `LANDSCAPE.md` and `README.md` say what was computed later.
The source is Q. Zhang, J. Shen, M. Garrad, F. Scarpa, A. Pirrera and R. M. J. Groh, *Thin-Walled Structures*
203, 112222 (2024), doi:10.1016/j.tws.2024.112222. Page numbers are PDF pages. The differences from the
paper are stated here rather than hidden in the model.

## Step 0: paper statements and the model used here

| Item | Paper and location | Model here; confirmation or open choice |
|---|---|---|
| Structure | Elastomer with a 3 by 3 square array of circular holes (Sec. 2, Fig. 1a, pp. 2–3) | Same in-plane geometry in a two-dimensional mesh. Confirmed in the text. |
| Hole pitch and porosity | $\phi_0=\pi r^2/a^2=0.6$ (Sec. 2, p. 2) | Same ideal input, before rounding to the listed dimensions. The listed $r,a$ give 0.59577. |
| Dimensions | $L=H=50.2$ mm, $a=12.55$ mm, $r=5.46$ mm, depth $D=40$ mm (Table 1, p. 3) | Exact listed dimensions. Confirmed; $L=H=4a$. Hole centres are at $(-a,0,a)$ in each coordinate. |
| Vertical edges | Columns of semicircles with straight segments of height $a-r$ (Sec. 2, p. 2) | Three side disks per vertical edge, centred on the edge at the same $y=-a,0,a$ as the full-hole rows and clipped by the rectangle. Text confirms semicircles, but does not state their centre spacing. The supplied Fig. 1a raster is consistent with row alignment. Consecutive centres on pitch $a$ imply inter-arc straight gaps $a-2r$, so the phrase $a-r$ is not a complete construction rule. This remains a stated geometric uncertainty. |
| Material | Dragon Skin 10 NV, $\mu=49$ kPa, $\nu=0.48$ (Table 1, p. 3) | $\mu=0.049$ MPa and $\lambda=2\mu\nu/(1-2\nu)=1.176$ MPa. The derived $\lambda$ follows from isotropic small strain. |
| Constitutive law | FE setup refers to Shen et al. (Secs. 2–3, ref. [15]). The obtained Shen 2023 paper (DOI:10.1103/PhysRevB.107.214103) uses a compressible neo-Hookean material in a plane-strain, 16-node 2D discretisation. | Compressible neo-Hookean $W=\mu(I_1-2)/2-\mu\log J+\lambda(\log J)^2/2$, implemented and independently checked in `models/plane_strain.py`. This is a model choice, not an identification of Zhang et al.'s 3D Abaqus coefficients/formulation. The reference's different dimensionality and discretisation remain explicit. |
| Dimension and depth | Three-dimensional C3D8R elements, 0.8 mm through depth (Sec. 3.4, pp. 5–6) | Two-dimensional **plane strain**, with energy multiplied by $D$. The initial linear-triangle model was retained for diagnostics; straight-sided six-node quadratic triangles with seven-point quadrature are now used for the converged-field comparisons. Plane strain is a simplification of a 40 mm-deep specimen with free faces, not the paper's discretisation. |
| Plane-strain effect | Not estimated in the paper | A small-strain bound is used here. For an isotropic material in wide-strip deformation, the axial tangent changes from plane-stress $E$ to plane-strain $E/(1-\nu^2)$. At $\nu=0.48$ the upper stiffness ratio is $1/(1-\nu^2)=1.299$, a 29.9% change. Free front/back faces of the finite-depth specimen put its response between appropriate limiting idealisations; this argument bounds the small-strain stiffness effect, not every large-deformation barrier difference. |
| Geometric seed | A scaled polarised deformation profile; magnitude only "large enough" for polarised buckling first (Secs. 2 and 3.2, Fig. 1, pp. 2–4) | No amplitude is stated. A computed opposite-sign, left–right-symmetric deformation profile displaces the reference coordinates. On the `.8 mm` local straight-seeded T6 mesh, magnitude `.25 mm` has a sampled odd-mode instability before the preloads and is rejected; `.3 mm` has no such sampled negative eigenvalue through 5 mm and is provisionally selected. `.5 mm` is retained for sensitivity. This is a discrete numerical seed choice, not recovery of the authors' mould; finer-mesh stability and actuation sensitivity are separate checks. |
| Stable paths | Perfect: two natural sheared modes and an isolated polarised mode. Seeded: natural polarised and isolated sheared modes (Sec. 2, Fig. 1b–d, pp. 2–3) | Check the perfect compressed fundamental state and lowest Hessian modes before seeding. Test the seeded natural path independently. The supplied Fig. A.1 curves compare a seeded sample, not the perfect one. |
| Global supports | Bottom constrained; top axial displacement $u_a$, axial reaction $F_a$, horizontal shear displacement $u_s$ free (Fig. 1a and caption, p. 3) | Every bottom node is fixed in X and Y and every top node has prescribed Y. The implemented symmetric cases use `top_mode="shared"`: all top X nodes share one **free** loading-plate translation, so $u_s$ is that common displacement. Independent top-X freedom remains available as a support sensitivity, but the shared-plate constraint is not asserted to be identical to the paper's exact FE contact/surfaces. |
| Pre-compression | $u_a=4$ and 5 mm, applied before embedded loading (Sec. 3.3, p. 5) | Increase $u_a$ first, relax, then define the embedded displacement relative to the pre-compressed load-point separation. Confirmed. |
| Embedded rig | Equal and opposite Y forces through two steel bars in adjacent 1.5 mm-diameter holes; points free in X (Secs. 2, 3.1; Figs. 1e, 2f, pp. 2–4) | The 2D continuum model follows the paper's central-hole FE idealisation, not two extra small holes or steel bars. No rod contact, friction, weight or viscoelasticity. |
| FE load positions | A pair of opposite concentrated loads "applied to the central hole" (Sec. 3.4, p. 6) | Use the nearest boundary nodes to the ideal central hole's top and bottom positions $(0,\pm r)$, one upward and one downward generalized displacement. Their exact mesh coordinates are reported. The text does not locate two material points more precisely; this is an explicit load-point assumption. |
| Embedded control and force | Force remains vertical, points free in X. The 90° wedge constrains the frames' opposite Y displacements to equal each other and the moving-wedge X displacement measured by sensor 2 (Sec. 3.1). | The model controls the **full separation change** $s=(y_t-y_b)-(y_t-y_b)_{\rm precompressed}$, eliminating $y_b$ in terms of free $y_t$ and $s$; mean Y and both X remain free. Compare to the paper using $u_n=s/2$, **without halving force**. At equilibrium, the generalized point forces are $F_t=-F_b=F=\partial E/\partial s$; this includes the free-mean-Y constraint and is not an assertion that each point's raw gradient vanishes. The model does not impose the experiments' exact equal/opposite wedge motion. |
| Paper FE solver | General Static for pre-compression, then Riks for embedded forcing (Sec. 3.4, pp. 5–6) | Capped-step L-BFGS and exact-Hessian Newton for minima/refinement; sparse pseudo-arclength for the embedded equilibrium curve. Same order of physical operations, different numerical methods. |
| Work and Table-2 barrier | Area to the **force** limit by MATLAB `trapz`; Table 2: FE 0.417/0.927 N mm, experiment 0.476/1.002 N mm at 4/5 mm (Sec. 4, Table 2, Fig. 4, pp. 6–7) | Report the plotted single-bar/per-point area $A=\int F\,d(s/2)$ and the actual pair work $W=2A=\int F\,ds$ separately. For the marked FE curves 0→index 53/94, $A=0.416875609/0.926576271$ N mm, reproducing the rounded Table-2 FE values; $W=0.833751218/1.853152543$ N mm if $F$ is each of the opposite bar forces. Do not call the total pair work Table 2's plotted area or use the whole raw file as that barrier. |
| Initial slope and peak | Table 2 caption names $k_{\rm ini}$ and $F_{\max}$ but its cells do not print them (Table 2, p. 6) | Take the first marked force-limit peak from the saved Fig. 4 marker, verified against Fig. 3: $(u_n,F_n)=(0.97554,0.7874087)$ and $(1.34082,1.2519208)$ at 4/5 mm. Raw FE fits over $0\le u_n\le0.1$ give slopes 0.956531381/1.131439260 N/mm (also report [0,0.2] fits and through-origin fits). Explicitly call these figure-data-derived, not the authors' fit protocol. |
| Displacement control | Barrier is area to the displacement limit point, not measured (Sec. 4, p. 6) | Continue in relative displacement/arclength and report a displacement limit only if one occurs. Do not identify the force-limit area with the true landscape barrier without testing the zero-force stationary state. |
| Post-limit experiment | Neither experiment reaches a stable sheared state with $F_n=0$; friction, viscoelasticity and finite rods are suggested causes (Sec. 4, pp. 6–7) | The elastic model excludes all three named experimental effects. Compare only like-for-like numerical quantities with PASS/FAIL; all paper FE and experimental comparisons here otherwise use `difference`. |

## Settled wedge displacement and force/work conventions

- Primary Sec. 3.1 states that the 90° wedge makes the frames' Y displacements equal and opposite and equal to moving-wedge-support-2's X displacement. Therefore the sensor-2 displacement corresponds to **half** my relative opening separation. The coordinate conversion is $u_n=s/2$ and $F(u_n)=F(s=2u_n)$: a separation-space slope $dF/ds$ becomes $2\,dF/ds$ in paper coordinates; the force intercept is unchanged.
- This is also an energy statement. At a constrained equilibrium, the remaining pair has zero net force, so if $F=F_t=-F_b$, the virtual pair work is $F\,ds=dE$. Thus $\int F\,ds$ is pair work and $\int F\,d(s/2)$ is the lower single-bar shaded area corresponding to Table 2. This distinction must not be removed by multiplying or dividing out-of-plane depth, material stiffness, or the force itself.
- An explicit selected-ua5 model check at $s=0.2141968861490117$ mm gave point gradients $+0.10489209656908212$ and $-0.1048920965690692$ N and stored $\partial E/\partial s=0.1048920965690692$ N. Point Y changes were $+0.10822092948107606/-0.10597595666793502$ mm versus $s/2=0.10709844307450585$ mm. The small free mean-Y motion shows why the two individual raw point gradients need not separately be zero. This validates derivatives, not exact experimental wedge symmetry.
- Exact initial constrained branch slopes for the selected-seed local-0.8 T6 model at $s=0$ are **0.8672581484 N/mm at ua4** and **0.9873630564 N/mm at ua5**, in per-point/one-bar coordinates. They include the equilibrium response $G_u^Tq_u$, not just the frozen-configuration derivative. The saved ua5 ordinary-path fits over $[0,0.1]/[0,0.2]$ mm in paper coordinates are 0.983780874/0.981605439 N/mm. The comparison is with the figure-data-derived paper fits; neither set justifies fitting material, depth or seed to match the paper.
- The primary full text identifies Zhang's reference FE as 3D C3D8R with in-plane .265/.523 mm element sizes and .8 mm longitudinal size. Shen 2023's compressible-neo-Hookean plane-strain 16-node model is a different reference and must not be attributed directly to Zhang's Fig. 3 discretisation.
- The selected `.8 mm` T6 ua4 and ua5 actuated branches and released index-one checks are now complete. A `.5 mm` natural-path seed screen has passed its sampled criterion. Finer-mesh **actuated** force/critical-control convergence, larger-seed sensitivity and the actual landscape/NEB barrier remain to be evaluated; a scalar integral, a pitch or an index-one point alone is not proof of any of these.

## Verified selected-.8-mm T6 ua5 result

- Source: `results/actuated_t6full0p8a0p3_ua5_branched_verified.json` and its float64 NPZ. Internal separation control is converted here using the settled $u_n=s/2$ convention. The pitch is at $u_n=1.1633708952$ mm and $F=1.0374612195$ N. Its below/above states have first reported algebraic eigenvalues $+2.540400474e-7/-5.052459400e-7$ N/mm, confirming the constrained stability exchange.
- The independently refined force-controlled limit is $u_n=1.3075511815$ mm, $F=1.0646724143$ N. Relative to the extracted paper FE marked first limit, these are -2.48123% in displacement and -14.95689% in force; material, depth and seed were not fitted. The sheared state at this peak has first reported eigenvalue $+4.070957931e-6$ N/mm, so it is locally stable on the reported free-Hessian modes.
- The force-limit single-bar area is **0.7782633393 N mm**, versus the paper FE marked limit area 0.9265762713 N mm (-16.00655%). The corresponding opposite-pair work is 1.5565266786 N mm. These are curve integrals, not automatically the relaxed-landscape transition-state barrier. The first zero is at $u_n=1.3576941010$ mm with single-bar area 0.9847188611 N mm and pair work 1.9694377222 N mm.
- The first zero-force state has an **indefinite actuation-constrained Hessian**, with smallest reported algebraic eigenvalue $-1.348915554e-5$ N/mm. Independent event checks use sparse symmetric shift inversion at zero, sorting four near-zero eigenvalues algebraically. Those checks alone do not certify a released or whole-space Hessian index. The separate released-Hessian census below supplies that index. Refined event residuals are below $1.55e-12$ N, the stored curve's maximum is $5.28e-12$ N, and quadrature Jacobians are positive. Full event values and the exact method/tolerance are in the JSON.
- A rerun from the complete zero-refined source repaired a cached energy entry which had mixed old coordinates with the refined peak control. Correct peak energy is 18.27580706476702 N mm. The initial-to-peak energy difference is 1.556561038089999 N mm against ordered pair work 1.556526678636648 N mm (0.002207% discrepancy); the initial-to-zero energy difference is 1.96953944447327 against 1.969437722191533 N mm (0.005165%). These are reported separately, with the finite ordered-quadrature/branch-stitch discrepancies retained. They are not agreement with the paper's force-limit barrier and do not establish a minimum-energy transition. Subsequent mesh/actuation and sensitivity checks remain in progress.

## Verified ua4 event and released-space indices

- The selected `.8 mm` T6 ua4 source is `results/actuated_t6full0p8a0p3_ua4_branched_verified.json` and the corresponding float64 NPZ. Its force-controlled limit coincides with the independently located pitch, at $s=2.06011584956096$ mm, $u_n=1.03005792478048$ mm and $F=0.7878816882948019$ N. This is a **pitch-cusp force limit**, not a sampled smooth maximum: left/right force secants are $+0.328054568/ -0.328193422$ N/mm. Do not fit a derivative root or a parabola across this branch switch. The constrained below/above first algebraic eigenvalues are $+4.358965341e-7/-4.663921758e-8$ N/mm; the near-singular pitch mode is odd.
- Compared to the matching extracted Fig. 4 marker, ua4's $u_n$, $F$ and single-bar area differ by **+5.58849%, +0.06007% and +1.87423%**, respectively. The area is $0.4246888025246449$ N mm; pair work to the pitch is twice this area. The first descending zero is at $u_n=1.0957572960632445$ mm with $F=-9.885e-14$ N and full reduced residual $1.552e-12$ N. Pair work there is $0.9415648392241621$ N mm and the initial-to-zero energy difference is $0.9415937185452279$ N mm (0.0030672% discrepancy). These curve/energy comparisons do not establish a transition path or mesh convergence.
- Releasing the embedded scalar control makes the lower-load Y free and preserves mean Y and both X freedoms. The unforced variables are $(q,s)$, with full stationarity $(\nabla_qE,\partial E/\partial s)=0$ and exact sparse coupled Hessian
  $$K=\begin{bmatrix}H_{qq}&G_s\\G_s^T&E_{ss}\end{bmatrix}.$$
  A dense independent autodiff comparison on a coarse model covers the shared-top-X and lower-load-Y couplings. At each first-zero point, `released.py` checks the original float64 state, full gradient and positive deformation Jacobian, counts the **whole** negative index by symmetric-pivot LU/Sturm inertia at shifts `-1e-9, 0, +1e-9 N/mm`, and separately computes four near-zero eigenvalues.
- Both selected `.8 mm` zero states have **resolved released index one**, not stable sheared-minimum status. The three negative-count entries are `[1,1,1]` for both. The first two sorted near-zero eigenvalues are $[-5.150800463e-5,+2.688065875e-5]$ N/mm at ua4 and $[-7.375425519e-5,+1.814537839e-5]$ N/mm at ua5. Their full gradient maxima are $1.552e-12$ and $1.456e-12$ N, respectively. Reports are `results/released_t6full0p8a0p3_ua{4,5}.json`, with source-coordinate hashes and complete physical parameters. Local positive definiteness under the old constraint must not be substituted for this released classification.
- The focused tests of this census passed. Verified unforced polarised/sheared endpoint minima, a converged minimum-energy path connecting them, and the distinction between these potential transition states and the paper's force-area quantity remain open. Actuated `.5 mm` sensitivity is in progress; neither these index-one points nor the force curves are yet a completed global-barrier reproduction.

## Discretisation, convergence and algorithms

- Mesh: Gmsh OCC Boolean cuts and linear counter-clockwise triangles. Start at
  2.0 mm target size for topology and one-pre-compression smoke checks. Refine
  through 1.5 and 1.0 mm before using quantitative values. The paper's much
  finer 3D sizes (0.265 mm in the hole region and 0.523 mm at the top, Table in
  Sec. 3.4, pp. 5–6) are references for the difference statement, not a claim
  of matching resolution.
- Linear CST elements can lock in bending and near incompressibility. The
  beam verification already shows this failure mode. Require gradient
  and constraint tests first, then measure $F_{\max}$ and the force-limit area
  on successive meshes. If errors are not decreasing or exceed the disclosed
  discretisation tolerance, report locking; do not compensate by changing the
  material or seed.
- A Gmsh distance/threshold field keeps exact left/right mirror symmetry and
  gives `.8`, `.5` and `.3 mm` local target sizes around ligaments, with a
  2.0 mm coarse cap and scalar fallback option. The CST `F_a` values changed by
  17.7% and 15.7% between those meshes, violating the disclosed 5% criterion.
  A six-node quadratic element is therefore required for the converged-field
  comparisons. Its quadrature and sparse-Hessian implementation is independent
  of the CST assembly. Plain quadrilateral sheet meshes are not used.
- The tested T6 element is straight-sided: its seeded corner coordinates and
  triangle areas exactly match the corresponding straight-seeded CST input,
  and midsides are at the midpoint of seeded corners. Reference geometry is
  established before loading. The energy uses seven quadrature points per
  triangle, with $\mathbf F_{33}=1$ and the same units/constants; finite
  natural-log energy rejects nonpositive quadrature Jacobians. Do not infer
  a T6 result from CST force or displacement interpolation. A P1-coordinate
  embedding/refinement can initialize a T6 Newton solve, which must converge
  independently; its force agreement was tested locally, not assumed globally.
- At the old seed, the exact zero-load linear-response axial tangent on local
  `.8/.5/.3` T6 meshes is `1.896972/1.883416/1.878592 N/mm`. This uses
  $K=E_{uu}+\mathbf m^T(d\mathbf q/du)$ with
  $H(d\mathbf q/du)=-\mathbf m$, not a sign-flipped mixed-derivative estimate.
  Paper Fig. A.1 raw FE data over $u_a\le0.2$ mm has fitted initial tangent
  `2.364199 N/mm`. The approximately 0.80 ratio does not support a uniform
  factor-two correction, and plane strain cannot explain a softer model by
  using the small-strain stiffening argument alone.
- Mode symmetry is recorded as parity under `x -> -x`: `-1` corresponds to
  `(+vx,-vy)` under reflection (odd/sheared), while `+1` is `(-vx,+vy)` (even).
  The actuated parity includes shared top-X and lower-load-point alias maps;
  a stored mode must be checked using full coordinates rather than assumed
  antisymmetric because some reduced coordinates are eliminated.
- Reference energy: zero to round-off. Gradient: automatic differentiation
  against central finite differences on a distorted but uninverted state.
  Reactions: checked against energy differences of converged constrained
  states. Supports: explicit coordinate checks on every constrained degree of
  freedom.
- Small strain: compare the effective axial tangent on two meshes with an
  area-scaled independent modulus estimate, and separately extract the initial
  slope of the stored Fig. A.1 curve. These are model-difference comparisons,
  not like-for-like pass criteria.
- Continuation: scaled pseudo-arclength on $(q,u_n)$, exact sparse Hessian
  $H_{qq}$ and mixed derivative $\partial^2E/(\partial q\partial u_n)$. Record
  residual and Jacobian counts. Report all solver failures; refine stationary
  states and verify the Hessian index by Sylvester inertia.
- Relative-displacement stepping is used only for the smallest initial test.
  Arc length is required for the force curve beyond its force maximum.
- Units: mm, N, MPa and N mm; $D=40$ mm is included in energy and reaction.
  All output JSON records the mesh and model parameters needed to reproduce it.

## What could not be confirmed

1. The numeric seed amplitude in Zhang et al.'s mould and any further
   state-specific material/contact details not stated in the source. The primary
   text and Shen 2023 are available from DOI:10.1016/j.tws.2024.112222
   (Figshare `files/56857142`, MD5 `2842f6e508e08ee6bb73d2b8c8967663`) and
   DOI:10.1103/PhysRevB.107.214103 (MD5 `bd7eb008a29a6dc8a5bb6a7880e664fe`).
   These establish wedge geometry and modelling statements, not the missing amplitude.
2. The exact two material load nodes and the complete geometric meaning of the
   textual $a-r$ side-segment phrase. No visual reading of figure images is used
   for this; the statements on the source rig use the extracted text
   and captions, while force curves use the supplied numerical MATLAB arrays.
3. The paper's precise fitting range for $k_{\rm ini}$. The 10% convention above
   is therefore ours.
4. Self-contact is not represented by the copied energy. A configuration with
   an inverted triangle has infinite energy; any contact or interpenetration
   before inversion must be reported as outside this model's valid regime.
