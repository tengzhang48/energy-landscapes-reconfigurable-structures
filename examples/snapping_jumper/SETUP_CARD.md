# Setup card: snapping cap (Gorissen et al., Sci. Robot. 5, eabb1967, 2020)

| item | this example |
|---|---|
| structure | rubber spherical cap with a ring at its rim, axisymmetric; liquid fills a cavity on its convex side |
| size and material | mid-surface radius R (results in units of R), thickness R/8.5 (thin cap R/30), opening angle 60 deg, ring R/30 by R/10; Gent rubber, shear modulus mu (results in units of mu), J_m = 24, bulk modulus 1e4 mu |
| model | axisymmetric 4-node quadrilaterals with one volume change per element; 4 to 24 elements through the thickness; 386 unknown displacements (4 elements) and the pressure |
| how it is held | u_r = 0 on the axis; roller: u_z = 0 at the outer base corner only; clamped variant: the ring's bottom face fixed |
| how it is loaded, what is controlled | pressure p of the liquid on the convex face; the liquid volume Delta V is controlled and p follows (stability is also given under pressure control) |
| what is varied | Delta V / R^3 from 0 to about 1.06; R/t from 5 to 10 (where snapping begins); mesh and bulk modulus in the studies |
| what is computed | the pressure-volume path by arc length; limit volume, released energy Delta E, pole travel; stability under each control; the stable shapes, the transition state and the barriers at fixed volume; survey methods on that transition state |
| from the paper (page) | R/t, angle, ring (p. 1-2; S1, S2), Gent constants (S4), liquid on the convex face (p. 1), roller at the cap-ring connection (S4, Figs. S15A, S15E) |
| chosen or estimated here | ring on the single caps, meaning of "clamped", pole point (outer face), mesh, bulk modulus (SETUP.md 2, 4); masses and impact height of the paper's jump model, estimated (SETUP.md 6) |
