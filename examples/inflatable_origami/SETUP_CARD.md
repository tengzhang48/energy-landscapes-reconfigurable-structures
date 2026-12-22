# Setup card: inflatable origami unit (Design III-C)

| | |
|---|---|
| Structure | one closed origami unit, Design III-C: 8 triangular facets, two layers of 4; triangle 1 (α, β) = (37.1°, 30.0°), triangle 2 (37.1°, 40.52° from Eq. 40) (p. 548; SI p. 14) |
| Size and material | lengths in ‖AB‖ of triangle 1 (= 1); prototypes: 3D-printed PLA faces 2 × 0.5 mm, 0.002-in polyester hinges, 0.5-mm silicone coat (SI p. 19); ‖AB‖ = 60 mm stated for I-A only (p. 547) |
| Model | each facet has its own 3 nodes (9 unknowns); facet edge springs k_f; hinge stretching springs k_s (gap in any direction); hinge bending springs k_b with a rest angle; 66 unknowns |
| How it is held | facet 0 holds 6 degrees of freedom (node 0: x, y, z; node 1: y, z; node 2: z), the rigid motions only; otherwise free, no gravity (submerged, SI p. 24) |
| How it is loaded | water volume V inside prescribed step by step (syringe pump, 10 ml/min, quasi-static; p. 548, SI p. 24); the pressure p follows as the Lagrange multiplier; also prescribed pressure, E − pV |
| What is varied | κ = k_b / (k_s‖AB‖²), the rest angle, ρ = k_f / (k_s‖AB‖²) (10² to 10⁴); the designs I-A, II-B (three versions), III-C |
| What is computed | stable states, transition state, minimum energy path, barriers, pressure under volume control, pressures at which a state disappears, curve of equilibria under pressure; methods for the transition state |
| From the paper | design angles (pp. 547–548; SI pp. 12, 14), closed-form geometry (SI Eqs. 1–15, 33–40), volume-controlled filling (p. 548; SI p. 24), measured curves for comparison (Fig. 2j, Fig. S23) |
| Chosen or estimated here | κ = 10⁻⁶, ρ = 10³, rest = 0 (chosen inside the region where the model gives the measured classification); stiffnesses, rest angle and sizes estimated in SETUP.md, section 9 |
| Coordinate of the landscape pictures | V / V_c: enclosed volume over the volume of the open (compatible) state, V_c = 0.0475 ‖AB‖³ |
