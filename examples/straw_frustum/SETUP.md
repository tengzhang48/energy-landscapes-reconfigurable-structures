# Setup check: one elastic frustum of a bendy straw

Source: D. Ilssar and D. M. Kochmann, "How to efficiently bend straws: Nudged elastic band-based method for
minimally actuated targeted reconfiguration", *J. Mech. Phys. Solids* 217, 106818 (2026),
doi:10.1016/j.jmps.2026.106818 (open access, CC BY 4.0). Page numbers below are those printed in the article.
The frustum model itself is from D. Ilssar, M. Pukshansky, Y. Or and A. D. Gat, *Phys. Rev. Appl.* 18, 034041
(2022), as cited on p. 3.

This file was written before the example code. It lists the model, every parameter the paper uses for the results
compared here, and which statements of the paper were found where.

## 1. The unknowns

A unit cell of the straw is a stiff frustum and an elastic frustum (Fig. 1b). The elastic frustum has two unknowns
(p. 3, Fig. 1b,d):

- ζ, the distance between the centres of its two bases (the uniaxial unknown);
- φ, the relative angle between its two bases (the rotational unknown).

Its stress-free state is (ζ, φ) = (ζ̄, 0). Assumptions stated on p. 3: thin walls, linear elastic material, small
and purely tangential deformation (diametral cross-sections do not deform), and no torque along the tangent to the
base circles.

## 2. Force, moment and their energy

Eq. (1), p. 3, gives the force F and moment M that hold the frustum at (ζ, φ):

    F ≈ 4αζ (2ζ² − 2ζ̄² + 3r²φ²) + 2β (ζ − ζ̄)                       (1a)
    M ≈ r²φ [α (12ζ² − 4ζ̄² + 3r²φ²) + β]                            (1b)

with (p. 3)

    α = πEh / (8 (R − r)³) · ((R + r)/2 − (R − r)/ln(R/r)),   β = πEh³ ln(R/r) / (12 (R − r)²),

r and R the inner and outer radii, E Young's modulus, h the wall thickness.

**Integrability.** ∂F/∂φ = ∂M/∂ζ = 24 α r² ζ φ, exactly. So F and M are the derivatives of one energy U(ζ, φ)
(F = ∂U/∂ζ, M = ∂U/∂φ):

    U = 2αζ⁴ + (β − 4αζ̄²) ζ² − 2βζ̄ ζ + (3/4) α r⁴ φ⁴ + ((β − 4αζ̄²)/2) r² φ² + 6α r² ζ² φ² + (2αζ̄⁴ + βζ̄²).

The constant makes U = 0 at the stress-free state. The paper itself uses this energy:

- Eq. (A.3), p. 15, is U/(αζ̄⁴) in the variables of Eq. (A.1):
  ζ̂ = ζ/ζ̄, φ̂ = rφ/ζ̄, γ = β/(αζ̄²):

      U/(αζ̄⁴) = 2ζ̂⁴ − 4ζ̂² + (3/4)φ̂⁴ − 2φ̂² + 6φ̂²ζ̂² + 2 + γ (ζ̂² − 2ζ̂ + φ̂²/2 + 1).   (A.3)

- Eq. (D.4), p. 17, is the same polynomial with the constant of integration set to zero, so
  V(D.4) = U − (2 + γ) αζ̄⁴.

All three statements (integrability, U equals (A.3), U − (D.4) = (2 + γ)αζ̄⁴) were checked symbolically.
`run.py` checks numerically that the gradient of the energy in `model.py` equals Eq. (1) as printed.

**Consequence used throughout:** in the variables (ζ̂, φ̂) the energy depends on the single number γ, and its size
scales with αζ̄⁴ (p. 15). The example therefore works in (ζ̂, φ̂) and converts to millimetres, degrees and
millijoules only to compare with the paper's figures.

**Units.** With E in N/mm² and lengths in mm, α is in N/mm³, β in N/mm, F in N, M in N mm and U in
N mm = mJ, the unit of Fig. 3.

## 3. Parameter values used in the paper

| Quantity | Value | Where |
|---|---|---|
| inner radius r | 11.1 mm | p. 6 |
| outer radius R | 14.65 mm | p. 6 |
| wall thickness h | 0.508 mm | p. 6 |
| stress-free height ζ̄ | −2.28 mm (negative: the folded state is stress-free) | p. 6 |
| height of the stiff frustum χ | 3.78 mm | p. 6 |
| Young's modulus of cell j | E_j = 0.92 [1 + 0.01 (j − 1)] GPa, j = 1 … 6 (graded straw); all cells as cell 1 (uniform straw) | p. 6, p. 8 |
| rigid tubes | l₁ = l₂ = 2 cm | p. 6 |
| γ = β/(αζ̄²) | "≈ 0.398", the same for all cells because γ does not depend on E | p. 6, Fig. A.8 |
| frustum of Fig. 3 | the first unit cell (E = 0.92 GPa) | Fig. 3 caption, p. 9 |

Straw-level settings, needed only for step 4 (the straw of J cells): J = 6; damping matrix
C = diag(10³, 10⁻¹, …) (p. 4); Baumgarte constant κ = 10 (p. 4); actuation time constant t* = 10 (p. 5);
elastic band with N = 50 images, spring k = 100 N, regularising springs from ε_init = 0.3 N down by
Δε = 2 × 10⁻⁶ N when the RMS force stays below 5 × 10⁻⁸ for 50 iterations, final ε_min in Table 1, perturbation
δ = 10⁻⁸ for the linearised actuation forces, FIRE relaxation, convergence at RMS force 10⁻¹⁰ or after 10⁸
iterations (p. 8); ζ_typ and φ_typ are the largest |ζ| and |φ| of a frustum at a stable state of the free straw
(p. 7). Fig. 3 used N = 30 images (caption, p. 9).

## 4. What the example computes

The elastic energy of one free frustum, U(ζ, φ), with no actuation. This is the landscape of Fig. 3 and
Fig. A.8. Its stationary points solve (from (A.3)):

- ∂U/∂φ̂ = φ̂ (12ζ̂² − 4 + 3φ̂² + γ) = 0;
- on the axis φ̂ = 0: ∂U/∂ζ̂ = 2 (ζ̂ − 1)(4ζ̂² + 4ζ̂ + γ) = 0, so ζ̂ = 1 and, for γ < 1,
  ζ̂ = (−1 ± √(1 − γ))/2;
- off the axis: φ̂² = (4 − γ − 12ζ̂²)/3 > 0 and 20ζ̂³ − (4 − γ) ζ̂ + γ = 0.

These closed forms are the reference. `run.py` also finds the stationary points numerically from random starts
(without the closed forms) and checks that both sets agree.

## 5. Statements in the paper, and where they were found

Earlier reading notes made five claims. Each was looked up in the PDF.

| Claim in the notes | In the paper | Where |
|---|---|---|
| 4 stable shapes, 4 saddles and 1 maximum for γ below about 0.551 | "four local minima … five unstable equilibria: two saddle points … two additional saddle points … and a single local maximum" for 0 < γ ≲ 0.551 | p. 16; also p. 3 and Fig. 3 |
| two stable shapes for 0.551 < γ < 1 | "bistable … only the local maximum and the two saddle points that formerly separated the inverted and bent configurations persist" | p. 16, p. 3 |
| one stable shape for γ > 1 | "monostable with only the stress-free equilibrium configuration" | p. 16, p. 3 |
| "20 mJ vs 218 mJ" | W_uniaxial ≈ 217.81 mJ; W_multiaxial ≈ 20 mJ. Fig. 4(e) prints the parts: 15.36, 17.28 and −12.64 mJ (sum 20.00 mJ) | p. 10, Fig. 4(e) |
| "1 vs 8 intermediate configurations" | "a single intermediate configuration compared to eight in the uniaxial case" | p. 10; eight also on p. 6 and Fig. 2(c) |

The notes' "218 mJ" is the paper's 217.81 mJ rounded. All five claims were found as stated.

Further statements of the paper used as checks (p. 16 unless noted):

- the inverted state lies in −1 ≤ ζ̂ < 0;
- the energy crossover is at γ ≈ 0.292: for γ ≲ 0.292 the inverted state is lower than the bent states, above it
  higher;
- the stress-free state is the global minimum for all γ;
- the saddles between the stress-free and bent states are the lowest energy barriers in the multistable range;
- in the multistable and bistable ranges the local maximum is higher than the saddles next to the inverted state;
- p. 9: the minimum energy path between the folded and deployed states passes through a bent state, and the path
  between the two bent states passes through the folded (stress-free) state.

## 6. Values read from figures, and open points

The paper prints no coordinates or energies of the stationary points. Two figures can be read:

- **Fig. 3** (p. 9) is an embedded image (1325 × 1061 pixels). The centres of the nine equilibrium dots were
  located from their colour and the axes calibrated from the centres of the tick labels (1 pixel = 0.0053 mm in ζ
  and 0.030° in φ). These positions are listed in `expected.toml` as read from the figure.
- **Fig. A.8** (p. 16) is an embedded image (1886 × 783 pixels; 1 pixel = 0.0061 in U/(αζ̄⁴)). Energies were read
  at one column near the used γ. The stress-free line, which is zero by definition, reads 0.010, which sets the read
  accuracy.
- Fig. 3's colour scale starts near −20 mJ, while U = 0 at the stress-free state. This fits Eq. (D.4) without the
  constant: V(D.4) at the folded state is −(2 + γ)αζ̄⁴ = −21.8 mJ. Read from the figure, not stated in the text.
- "Bent left" and "bent right": Figs. 5 and 7 show φ ≈ +12.6° for the fully bent-left straw and a dashed line at
  φ ≈ −12.6° for the bent-right state of cell 1. In the normalised variables φ̂ = rφ/ζ̄ with ζ̄ < 0, bent left is
  φ̂ < 0. Read from figures; the text does not define the sign.
- The printed geometry gives γ = 0.39765, which rounds to the printed 0.398 (difference −0.00035, within half a
  unit of the last printed digit, 0.0005). γ depends strongly on h and ζ̄
  (±0.0005 mm in h changes γ by ±0.0008), weakly on r and R.
