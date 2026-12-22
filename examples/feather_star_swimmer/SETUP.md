# Geometry, fixtures and evidence

[Qing et al., *Science Advances* 12, eaeg9211 (2026)](https://doi.org/10.1126/sciadv.aeg9211).

| Evidence | What the paper did | Use here |
|---|---|---|
| Fig. 2B, methods p. 12, Fig. S7, Movie S2 | Slow displacement-controlled Instron loading at 5 mm/min of the ribbon frame between lower and upper holders. Opposite wing tips connected to the moving indenter. The tests plot normalized displacement. | Digitize force in N and normalized stroke. Estimate dimensional travel by tracking the moving and fixed holders in Movie S2 using its 20 mm scale. |
| Fig. 2C and Movie S2 | Corresponding energy profiles, linked to the measured force curves. | Compare a separate raster digitization to integrated Fig. 2B force across the full path. Both panels share the mechanical test. |
| Figs. S3, S5–S6, S9–S11 | The flat polyester pattern is cut, paired tips are bonded, selected central frame beams are cut, and the frame is thermally treated. Fig. S6 shows 16 states for the original four-arm assembly. At AL = 45 mm, S9C classifies the original as multistable, trimmed assembly as bistable, and thermally treated as monostable after 15–18 min at 52 °C. | Separate the single-arm and assembled-frame observations. Check the projected minimum counts against the experimental classifications at 45 mm. Fig. S9C records other outcomes at 35 and 60 mm. |
| Fig. 2D, main Eq. 1, supplement Eqs. 1–24, Fig. S11 | Static geometrically exact rod analysis of a 12-beam closed topology and an optical 3D scan overlay at AL = 45 mm. Fig. 2D shows AL = 35, 45 and 60 mm. | Compare a separately specified isolated-arm model qualitatively. The published views lack a common calibrated projection and numeric centerlines. |
| Fig. 2G–H, Fig. S13, Movie S3 | Fixed robot underwater, tracked at 500 fps in synchronised views. Simultaneous dual-channel jelly actuation at 2.5 Hz. S13 gives 86–112 ms for snapthrough and 220–246 ms for snapback. | Read both outer arm tips versus time from one visible S3 side view. Digitize Fig. 2H trajectories separately. |
| Fig. 3A, p. 12, Figs. S1–S2, S16 | Ecoflex 00-50 pneumatic actuator, supplied through a 3 m tube. Authors used 40 kPa for jelly snapthrough and 45 kPa for single-channel fish/rotor actuation. | Preserve 40 kPa as a reported operating input. No pressure threshold is obtained from these sources. |
| Fig. 3E–F, methods p. 13, Figs. S20–S23 | Stereo PIV in jelly mode, with suspended swimmer and external flow. CFD driven by kinematics reconstructed from Movie S3 for the fish and rotor modes. | The impulse comparison uses no prescribed wake, force or speed target. |

## Indentation reconstruction

Use shape-preserving cubic interpolation of the Fig. 2B digitization, then regularize over 25 of the 412 reconstructed raster columns (about 6% of stroke). A median prefilter rejects isolated color fringes where two curves touch. The zero at the observed start is set to exactly zero. The force derivative is meaningful where the curve is smooth at the resolution of the source. Prominence equivalent to two vertical pixels distinguishes the main force extrema from residual raster ripples. Checked sensitivities vary both the raster stride and the filter width.

Let $q=\bar u=u/D$, with $D$ the dimensional travel. Reconstruction uses
$W(q)=D\int_0^q F(s)\,ds$, with $W(0)=0$. In the separate scalar dead-load calculation the potential is $W(q)-FDq$. Negative derivative of the reconstructed force is one unstable direction in that scalar model. Unloaded release integrates $\dot q=-F(q)$ in an arbitrary descent clock. The observation domain is $0\leq q\leq1$. The positive right derivative at the starting state describes a one-sided minimum for the measured branch. The descending paths resolve only changes in $q$ and retain the fixture boundary conditions implicit in the curve.

Movie S2 shows three edited clips at 20× speed. All three show the moving holder under displacement control until the clips end. Template matching uses three early and three late timestamps, a second stationary reference to remove camera drift, and the single visible 20 mm scale bar in the lower panel. The three holders and scales appear aligned. Projection and editing can affect dimensional accuracy. The force and energy curves also lack replicate/error data. This calculation therefore reports any disagreement between the dimensional work from B and the plotted C directly.

## Isolated joined-arm model

Two 0.55 mm-thick, 2.5 mm-wide uniform rectangular polyester strips (Fig. S3) are stress-free as straight rods before joining and each has reference length AL. The 18 mm dimension is treated as the clear spacing seen in S3B, giving 20.5 mm between strip centerlines. The two bases and their material frames are fixed in that flat precursor geometry. A common tip enforces three positional equalities and tip orientations are free. The mechanical test therefore treats the tip as a pin. The starred ring, extra frame members, glue and film, body and actuator, weld rotation and contact are excluded. Reflection through the precursor plane is an exact symmetry of these conditions.

Inextensible and unshearable kinematics use material frames represented by unit quaternions. Each pair of adjacent frames sets the segment midpoint tangent. Three rotations per free node on each strip determine position and orientation. Diagonal stiffnesses use supplement Eqs. 3–4. Weak bending uses $I=wt^3/12$, strong bending uses $tw^3/12$, and rectangular torsion uses the series in Eq. 3. Energy is divided by $EI/L$ because $E$ and $G$ are unreported. Report $G/E=0.4$ as an isotropic trial with limits $1/3$ and $1/2$ (from Poisson ratios $1/2$ and 0). The supplement describes reference strain parameters and gives a representative joint rotation. It does not give the complete joint transformations, reference strain fields by fabrication step, or as-built fixture boundary data. The isolated arm is a test of the geometry in a stated limit.

The code solves with exact discrete closure, minimizes with fixed tip height where stated, and evaluates the constrained Hessian of the energy plus closure multipliers on the tangent space. Downhill relaxation at free tip height enforces closure by projection. Centerlines and model coordinates are stored. The model gives no dimensional force scale and no treated arm or assembled-frame pressures.

## Synchronous stroke and pressure

For Movie S3 the chosen phase origin is playback time 7.15 s near the beginning of the jelly sequence. The on-screen rate is 1/20×. Physical time is the elapsed playback time divided by 20. The plotted axes in Fig. 2H have independent horizontal and vertical scale factors. The two camera products and their positions are aligned at rest for shape comparison. The main caption and Fig. S13 support rapid repeatable motion. Fig. 2G labels its lower image 0.4 s while Fig. S13 shows return to the upper pose by 400 ms. Timing uses Fig. S13 rather than the ambiguous Fig. 2G label. Fish-mode timing in S13 is 98–124 ms and 292–318 ms.

Pressure-controlled stability would require a pressure potential with a volume function, $U(\mathbf{x})-\sum_i p_iV_i(\mathbf{x})$, or the equivalent virtual-work map under the prescribed pressure protocol. The pressure signal and uninflated drawings do not give this coupling. No pneumatic fold, reset pressure, channel work, efficiency gain or optimal supply waveform follows from the fixture force. The body and fins also displace water; the fixed-body fluid model below omits that buoyancy contribution.

## Functional test

[The prescribed-motion protocol](FUNCTIONAL_PROTOCOL.md) fixes both matched cases, the figure extraction, period, the sign test and the objective. The fixed-body, four-fin surrogate treats each fin as a rigid triangular plate of span 45 mm and base chord 20.5 mm, using the two-outer-arm mean angle for all four. A constant unknown $C_D$ multiplies normal quadratic drag. The infinite-fluid quiescent reference density is 1000 kg/m³. The model includes neither multi-fin flow interactions nor pressure history. The up-positive instantaneous drag result for four fins is

$$
F_z/C_D=-2\rho\,\frac{b_0 L^3}{12}\cos\theta\,\dot\theta|\dot\theta|.
$$

A closed reciprocal angle gives zero impulse under a linear normal drag law, $\int\cos\theta\dot\theta\,dt=0$, and zero net impulse of the time derivative of a periodic added fluid momentum. The quadratic law responds to the speed difference between the two parts of the prescribed cycle. The single-fin immersed-boundary test instead solves the fluid around one driven fin and has its own resolution, flow regime and startup limits. Its solver is not part of this repository.
