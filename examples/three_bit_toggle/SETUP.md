# Setup check: the three-bit structure of Wu and Pasini (2026)

Source: L. Wu and D. Pasini, "Toggling energy landscape to enable commutative and non-commutative
responses in multistable structures", *J. Mech. Phys. Solids* 210, 106544 (2026),
doi:10.1016/j.jmps.2026.106544. Equation, figure and section numbers below are the paper's.

## Structure and unknowns (Section 2.3, Fig. 4)

Rigid triangular panels. The coupler is three triangles D (top), E (lower left) and F (lower right)
with a common, pinned centre. Each bit is two triangles joined at the bit's midpoint by a revolute
hinge; bit A sits in the gap between D and F, bit B between D and E, bit C between E and F. Each bit
triangle is joined to a coupler triangle by a flexible hinge whose two vertices may separate.

| # | Unknown | Meaning | Source |
|---|---|---|---|
| 1-3 | φ_D, φ_E, φ_F | rotations of the coupler triangles (counterclockwise) | Fig. 4(b), Eqs. (5)-(6) |
| 4, 8, 12 | u_A, u_B, u_C | midpoint displacement towards the centre (local y) | Fig. 4(b), Eqs. (3)-(4) |
| 5, 9, 13 | v_A, v_B, v_C | midpoint displacement across the bit (local x) | Fig. 4(b), Eqs. (3)-(4) |
| 6-7, 10-11, 14-15 | θ_i1, θ_i2 | rotations of the two triangles of bit i (both counterclockwise) | Fig. 4(b), Eqs. (3)-(4) |

Fifteen unknowns. Both θ_i1 and θ_i2 turn counterclockwise: this follows from Eqs. (3)-(4) and was
checked by rebuilding the vertices from rigid motions of the reference triangles (agreement 2e-14 mm),
and by the invariance of the energy under a rigid rotation of the whole structure (the six relative
rotations of Eq. (11) and the six vertex gaps of Eq. (12) are then unchanged).

Geometry: r_i (Eq. 1) and ω_i (Eq. 2) from l_i, s, β; vertex positions x_ij from Eqs. (3)-(6), with
γ_A = 2π/3, γ_B = 4π/3, γ_C = γ_D = 0, γ_E = 2π/3, γ_F = 4π/3 and the rotation matrix of Eq. (7).
Eqs. (1)-(2) assume l_i > s cos(β/2) (true for every case below).

## Energy (Section 2.4)

| Term | Equation | Form |
|---|---|---|
| U_coupler | (9) | k_coupler/2 [(φ_D − φ_E)² + (φ_D − φ_F)² + (φ_E − φ_F)²] |
| U_bit | (10) | Σ_i k_bit/2 (θ_i1 − θ_i2)² |
| U_interact | (11) | k_interact/2 Σ over the six pairs (φ_D, θ_A2), (φ_D, θ_B1), (φ_E, θ_B2), (φ_E, θ_C1), (φ_F, θ_C2), (φ_F, θ_A1) of the squared difference |
| U_hinge | (12) | η Σ over the six vertex pairs (A1, F2), (A2, D1), (D2, B1), (B2, E1), (E2, C1), (C2, F1) of the squared distance |
| U_contact | (13) | Σ_i ζ k_bit (θ_i1 − θ_i2 − α_i)² H(θ_i1 − θ_i2 − α_i) |
| U_constraint | text after (8) | 50 k_coupler φ_D² (removes the rigid rotation) |
| Π | (14) | U − Σ F_i u_i: a force F_i on bit i along its local y axis, conjugate to u_i |

The contact term (13) is the only contact in the model: the outer edges of the two triangles of a bit
touch when their relative rotation reaches the spacing angle α_i. It is a one-sided quadratic penalty
with a continuous first derivative and a jump in the second derivative at the onset of contact.

At every stationary point of the unloaded energy φ_D = 0 exactly: U without U_constraint is invariant
under a rigid rotation, so the derivative of U along the rotation is zero and only 100 k_coupler φ_D
remains. U_constraint therefore changes neither the energy nor the Hessian index of an unloaded
stationary point. Under a load it can act: F_i exerts a torque F_i v_i about the centre.

## Parameters

Units used in the code: mm, N, N mm (= mJ), radians.

| Quantity | Value | Source |
|---|---|---|
| l_A, l_B, l_C | 19.5, 22.5, 22.5 mm | Fig. 4 caption, Fig. A.1 |
| s | 17.8 mm | Fig. 4 caption, Fig. A.1, Fig. 6 caption |
| β | 83.0° | Fig. 4 caption, Fig. A.1, Fig. 6 caption |
| α_A, α_B, α_C | 114.0°, 138.0°, 138.0° | Fig. 4 caption, Fig. A.1 |
| h_A, h_B, h_C | 8.1, 8.8, 8.8 mm | Fig. 4 caption (not in the energy; used only to draw the panels) |
| k_bit | 0.0187 N m | Appendix A |
| k_interact | 0.0302 N m | Appendix A |
| k_coupler | 0.4261 N m | Appendix A (checked: Eq. (9) with φ_D = −14.25°, φ_E = 12.54°, φ_F = 0 and 0.07 J gives 0.4263 N m, +0.05 % from the printed value; tolerance 0.001 N m = 0.23 %, chosen here) |
| η | 10⁶ N/m | text after Eq. (12) |
| ζ | 10² | text after Eq. (13) |
| E0, t0 | 146 MPa, 15 mm | Fig. 6 caption; only in the normalisation U* = U / [E0 s² t0 cos²(β/2)] = U / 389.2 J |
| u*_i | u_i / (l_i − s cos(β/2)) | Fig. 6 and Fig. 10 captions |
| F* | F / (k_coupler / s) = F / 23.94 N | Fig. C.1 caption |
| λ | k_bit → λ k_bit, 0.1 ≤ λ ≤ 2.5 | Section 2.6, Fig. 9 |
| H_ij,k | F_min / F_max of bit k under the order i → j; H < 0 means bistable | Eq. (16) |

Parameters of each result computed here:

| Result | Parameters |
|---|---|
| Fig. 10 and Section 2.7 (final states, barrier sums) | the table above |
| Fig. 8 (energy terms along u_A) | the table above |
| Fig. 9 and Section 2.6 (λ bounds 0.53, 1.92) | the table above, k_bit scaled by λ |
| Fig. 7 (H maps, boundaries 0.82, 0.9, 0.9) | l_C = 22.5 mm, l_A and l_B on the paper's grid 18, 18.5, ..., 22.5 mm (read from the cell edges of Fig. 7), other values as above |
| Fig. 6 and Section 2.5, step 1 (onset of bistability of C near l_C = 20.5 mm, l_C/s = 1.15) | C3-symmetric: l_A = l_B = l_C varied, α_A = α_B = α_C = 138° |
| Fig. C.1 (force on B with C closed) | the table above (its green bar marks l_C/s = 1.264, printed as 1.27), and l_C/s = 1.15 and 1.32 at the ends of its range with l_A, l_B fixed |
| Fig. D.1 (zero modes N0 of each stable state) | the table above |

## Loading (Algorithm 1, Appendix B)

- Displacement control: u_i is the controlling parameter of a pseudo-arc-length continuation of
  ∂Π/∂q = 0 (Eq. 15), from q = 0 (the stress-free state 00, C open). F_i is the reaction force, conjugate
  to u_i; the other 14 unknowns are free. Here the curve ∇U(q) = F_i e_(u_i) is followed in (q, F_i), which
  is the same curve parametrised by its arc length (it passes limit points of both F_i and u_i).
- Order F_i → F_j: load bit i until u_i is "sufficiently large"; the start state of the second load is the
  first point where F_i changes sign from negative to positive (lines 10-15), or q = 0 if there is none
  (bit i monostable). Then load bit j from there.
- Controlling bit closed: "bit C is always compressed prior to bits A and B" (Section 2.5). C is loaded first
  in the same way and released at its stable zero; that state is the start of both orders.
- Final configuration after the second load: the same rule applied to F_j.
- Energy barrier of a transition (Fig. 10(b) and Fig. 12 caption): the work along the loading branch between
  the first two zeros of the force, which equals U(second zero) − U(start).

## Is the printed information sufficient?

Yes for the energy and the loading: every term, every stiffness and the algorithm are printed. Points that
had to be settled, and how:

1. **Geometry.** Figs. 4 and A.1 print l_A = 19.5 mm, l_B = l_C = 22.5 mm and s = 17.8 mm. The text gives the
   ratios rounded: l_A/l_C = 0.87 (19.5/22.5 = 0.867) and l_C/s = 1.27 (22.5/17.8 = 1.264, so 1.27 is a
   misrounding). The paper's own figures mark the design at the millimetre values: the cells of Fig. 7 lie on
   a 0.5 mm grid with the green design spot at l_A/l_C = 19.5/22.5, the green bar of Fig. C.1 is at
   l_c/s = 1.264, and Fig. 6 pairs l_C = 20.5 mm with l_C/s = 1.15, which needs s = 17.8 mm. We use the
   millimetre values. The sensitivity of the results to l_A (printed with three digits) is computed in
   `scans.py`, section 5, as information.
2. **Sign conventions** follow from Eqs. (3)-(6) and were checked (above).
3. **"Sufficiently large" u_i** (Algorithm 1, lines 5 and 18) is not given. We stop when u*_i reaches 2.3
   or when the force exceeds 5000 N; both come after the stable zero in every case here.
4. **Fig. 6**: the insets show three equal bits (C3 symmetry, Section 2.5 step 1). We take l_A = l_B = l_C and
   α_A = α_B = α_C = 138°, and as the other limit keep l_A = 19.5 mm, l_B = 22.5 mm, α_A = 114° (the paper
   says the other two bits have a negligible effect on C).
5. **Fig. 7**: we keep α_A = 114° and α_B = 138° while l_A and l_B vary (not stated).
6. **Section 2.6**: whether the contact stiffness ζ k_bit of Eq. (13) scales with λ is not stated. Both limits
   are run (scaled, as Eq. (13) reads literally; and fixed).
7. **Fig. C.1**: l_A and l_B are kept at 19.5 and 22.5 mm while l_C varies (not stated).
8. **Penalty parameters.** η and ζ are printed, so they are not a choice. The paper takes ζ = 10² to represent
   hard contact ("a sufficiently large parameter used to represent the hard normal contact behavior", after
   Eq. 13) and ties η to the stretching stiffness of the hinges. The final states and the first transitions
   hardly change when ζ is raised, but the barriers of the second transition with C closed do (README, "The
   second transition with C closed depends on the contact penalty"; `run.py --set zeta=...`). This is reported
   as a model assumption whose condition is not met for those quantities; nothing is tuned.
9. **The paper's figure normalisation of U* in Fig. 10** is taken to be that of the Fig. 6 caption.

Model differences from the experiment (not from the paper's model): the prototype is TPU, hyperelastic and
viscoelastic (Section 3.1, Appendix E); in the test a third of the coupler is held and an indenter pushes the
bit (Fig. 11), while the model pins the coupler centre and penalises φ_D.

## Numbers from the task message, checked in the PDF

| Item | Found in the PDF |
|---|---|
| About 15 unknowns | yes: 15 (Fig. 4(b)) |
| Energy terms in closed form, contact penalty "10²" | yes: Eqs. (8)-(13); ζ = 10² after Eq. (13); η = 10⁶ N/m after Eq. (12) |
| Pseudo-arc-length, Algorithm 1 in Appendix B | yes (Section 2.4, citing Doedel, Keller and Kernevez 1991) |
| E0 = 146 MPa, t0 = 15 mm, s = 17.8 mm | yes, in the caption of **Fig. 6** (not Fig. 5); s also in Fig. 4 and Fig. A.1 |
| Summed barriers 516.5 and 481.8 mJ | yes, experiment with C closed (Section 3.1, Fig. 12 caption): 98.9 + 417.6 (00→10→11) and 212.8 + 269.0 (00→01→11) |
| No transition states or minimum energy paths in the paper | yes: no occurrence of "saddle", "transition state", "minimum energy path", "elastic band", "string method", "binary image" in the text |
| "altering the number and distribution of local energy minima" | yes, abstract |

## Algorithm parameters of this example

| Step | Setting |
|---|---|
| Continuation (`reconfig.continuation.equilibrium_path`) | arc length in scaled unknowns (angles / 1 rad, u and v / 10 mm, F / 23.94 N); first step 0.01, largest 0.05; Newton to residual 1e-7 and correction 1e-9; at most 20000 steps (a push that ends there without a stable zero is reported as undetermined); where a contact closes while the force falls, the curve turns by more than 90° and steps are taken with the pushed bit's u prescribed (corner steps) |
| Zero and limit points on a load path | `refine_on_curve` (regula falsi on the arc length, each point corrected onto the curve) |
| Stationary points | Newton on the gradient (`refine_saddle`) or L-BFGS (`find_minimum`); index from the exact (automatic-differentiation) Hessian, counting eigenvalues below −1e-6 (absolute; `classify(tol=1e-6)`); the smallest \|eigenvalue\| at any stationary point here is 0.93, so no count is ambiguous |
| Random starts | uniform boxes around each bit's open and closed ranges, several seeds (see `landscape.py`) |
