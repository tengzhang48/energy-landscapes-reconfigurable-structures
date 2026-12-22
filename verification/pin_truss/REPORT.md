# Verification of the pin-jointed truss model

Model: `reconfig.models.pin_truss` (planar two-node axial springs, `E = k/2 (l - l0)^2`,
energy form from the force law of Ai et al. 2024, SI Eq. 32). Command:

    PYTHONPATH=src python verification/pin_truss/check_model.py

Full output in `output.txt`. Summary (2026-11-18):

| Check | Result |
|---|---|
| one bar, k = 2 N/m, l0 = 5, stretched to l = 6: energy | 1.000000 (closed form 1.0) |
| same bar: gradient | (1.2, 1.6) (closed form k(l-l0)e = (1.2, 1.6)) |
| same bar: Hessian eigenvalues | 1/3 and 2 (closed form: transverse k(l-l0)/l and radial k) |
| 2P4B (8 nodes, 9 bars): max gradient error vs central differences, 9 states | 2.6e-10 |
| 2P4B: max Hessian error vs finite differences of the gradient | 1.5e-09 |
| 3P6B (12 nodes, 16 bars): max gradient error | 3.3e-09 |
| 3P6B: max Hessian error | 2.8e-08 |
| 2P4B energy at the three prescribed poses | 0, 3.3e-07, 3.6e-08 J (limit: Table 1 prints 4 decimals) |
| 3P6B energy at the three prescribed poses | 0, 2.6e-27, 2.1e-26 J (geometry exact by construction) |
| 2P4B force norm at the poses | 0, 4.8e-03, 1.0e-03 N |
| 3P6B force norm at the poses | <= 1.5e-13 N |
| smallest Hessian eigenvalue at the poses (2P4B) | 0.0008 to 0.0019 N/m, positive definite |
| smallest Hessian eigenvalue at the poses (3P6B) | 0.0004 to 0.0027 N/m, positive definite |

The paper compares local stiffnesses graphically (SI Sec. 3, SI Fig. 4) with a different stiffness
scaling (rigid bars 1000, elastic 1) and prints no stiffness values, so no numerical comparison of
the eigenvalues with the paper is possible.

The prescribed-pose check is the multi-compatibility of the design itself (Eqs. 1-2 of the paper):
every bar at its rest length at each pose, so zero energy and zero nodal force.
