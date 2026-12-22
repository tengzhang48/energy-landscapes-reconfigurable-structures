# Setup card: spherical capsule (Knoche and Kierfeld, Phys. Rev. E 84, 046608, 2011)

| item | this example |
|---|---|
| structure | closed spherical shell (capsule) filled with liquid or gas; axisymmetric deformations without torsion, as in the paper |
| size and material | rest radius R0 (unit of length); Hookean shell energy of Eq. 7 with surface Young modulus E H0 (unit of tension), Poisson ratio 0.5, reduced bending stiffness E_B/(E H0 R0^2) = 0.001 (H0/R0 = 0.095) and 0.01 (H0/R0 = 0.3) |
| model | meridian cut into N = 200 segments of equal rest length (400 and 800 in the refinement study); unknowns: nodal r and z, 399 at N = 200, and the pressure |
| how it is held | r = 0 at both poles; z = 0 at the south pole (removes the rigid translation along the axis) |
| how it is loaded, what is controlled | the enclosed volume V is prescribed and the pressure p is its Lagrange multiplier (volume control); or p is prescribed (pressure control) |
| what is varied | V/V0 from 1 down to the first self-contact; p/p_cb from 0.22 to 1 for the barrier at fixed pressure; E_B~ from 1.49e-5 to the end of the one-dimple branch for the rim curvature |
| what is computed | branches 1 (sphere), 2 (one dimple), 3 (two dimples) by arc length; V_c, turning points, self-contact volumes; Hessian index at fixed volume and at fixed pressure; transition states, barriers both ways, minimum energy paths (string with climbing image); rim curvature and its fits |
| inputs from the paper (page) | energy Eq. 7 and rest shape Eqs. 3, 4 (p. 2); nu = 0.5 and E_B~ = 0.001, 0.01 (p. 6, Eq. 29); units (p. 5); printed values compared (pp. 7, 8, 11) |
| chosen here | the discretisation (N, strains co-located on segments and at nodes); self-contact = first crossing of the meridian with itself or its mirror image; rim curvature at the vertex of a parabola through the nodal maximum; fit ranges for Table II (not given in the paper); reduced volume relative to the discrete rest volume |
