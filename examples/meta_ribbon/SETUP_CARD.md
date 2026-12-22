# Setup card: meta-ribbon

| Item | Value |
|---|---|
| Structure | a closed loop of thin ribbon, length l = 1, folded at 8 corners by in-plane kinks (angle psi), by creases across the ribbon (angle phi), or by both (Huang et al., *Matter* 2024) |
| Size and material | width w = l/100, thickness t = w/20 (the paper's w/t = 20, supp. p. 2); Poisson's ratio 0.373, which gives the paper's stiffness ratios a = EI1/GJ = 274.6 and b = EI2/GJ = 0.6866 in the narrow-strip limit; Young's modulus chosen so that GJ = 1 |
| Model | Gingold discrete shell: near-equilateral triangles, two rows across the width, 176 cells along, a ghost row of negligible stiffness outside each edge; unknowns: the node positions, 2682 |
| Rest shape | the open flat layout (a polygon strip with mitred corners for kinks, a flat annulus for creases), glued into a ring; a crease is a rest dihedral angle on the hinges of its crease line, held by a stiff penalty |
| How it is held | three points of the centre line: one fixed, one fixed in y and z, one fixed in z (they remove the six rigid motions and carry no load) |
| How it is loaded | by the rest angles: the kink angle psi and the crease angle phi are the controls; for Fig. 6, two side midpoints (kinks) or creases (creases) are moved to height d while two others slide on a line |
| What is varied | psi from 0 to 132 deg (8 kinks), phi from 0 to 165 deg (8 and 6 creases), both along four cuts (Fig. 4), d at psi = 80 or phi = 80 deg (Fig. 6) |
| What is computed | the stable and unstable equilibria in families with their Hessian index, where a stable family ends, the transition states between stable shapes and the barriers; the paper's quantity E = energy x l / GJ |
| From the paper | w/t = 20, a and b (supp. p. 2), l = 1 (supp. p. 5), the angles and the loading of Figs. 2-6; the paper's model is a discrete elastic rod |
| Chosen here | the width l/100 and two rows (one check at l/200), Poisson's ratio from a and b, the ghost rows (modulus 1e-6 of the strip's), the crease penalty (100 x the hinge stiffness), the three point constraints |
