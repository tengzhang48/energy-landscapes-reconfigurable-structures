# Verification of the clamped dome model (`axisym_shell_clamped`)

`check_model.py` (about 35 s on one core) prints and stores `results/check_model.txt`;
`tests/test_axisym_shell_clamped.py` holds the fast versions.

1. **Gradient and Hessian.** The energy and volume gradients match central finite differences to
   2e-10 and 3e-9 (random state, N = 60/100); the sparse Hessian (assembled from 10 exact
   Hessian-vector products) matches the dense autodiff Hessian to 4e-13 relative. The rest state is
   free of strain exactly (energy 4e-32, perfect and dimpled), and the clamped nodes hold.

2. **Perfect dome under pressure.** The prebuckled pole displacement matches the membrane solution
   R(1 - e), e = (1 - nu) pR/(2Y), to 5.5e-5 relative at p_bar = 0.1 (1.5e-4 at 0.3, 2.4e-4 at 0.6;
   bending boundary layer at the clamp). The pressure where the Hessian of G = E + pV first loses
   positive definiteness (the lowest AXISYMMETRIC eigenvalue; bisection on the equilibrium branch):
   p/p_c = 0.9391 (N = 100), 0.9482 (200), 0.9509 (400) against Eq. 1 (= 1 by construction of EB).
   Offset -4.9 %, with the causes separated as far as measured: the value converges with N (0.9391,
   0.9482, 0.9509 at N = 100, 200, 400), so about 1 point of the deficit at N = 100 is mesh, and the
   converged -4.5 % or so is physical - an independent exact-clamp reference gives 0.95233 for the
   fixed edge (against 1.00723 when the equatorial radius is free), so most of it is the clamp; the
   exact spherical model itself sits about 0.72 % above the ideal classical pressure.

3. **Perfect dome under the probe at p = 0.**
   - Linear stiffness (the Schur complement of the rest Hessian along z_0, the exact linear
     response): ratio to Reissner's Eq. 7 = 0.891 (N = 50), 0.947 (100), 0.967 (200), 0.975 (400),
     0.975 (800), 0.975 (1600). The converged offset -2.5 % decays with R/h roughly like (h/R)^0.7
     (measured 0.965 at R/h = 39 to 0.990 at R/h = 312); cause not established (candidates: the
     reflection of the Green's function off the clamped edge at arc distance pi R/2, since kei decays
     only as r^{-1/2}; deep-shell corrections; the point constraint at the pole node). The paper's
     FEM follows the shallow Reissner line, but a 2.5 % difference is within the line thickness of
     their log-log Fig. 7.
   - Large indentation: F/(Eh^2) = 0.0216, 0.0299, 0.0400 at xi/h = 1, 2, 4 (N = 400) against
     Pogorelov's Eq. 8 (with the sqrt power read from the paper's Fig. 7): 0.0230, 0.0325, 0.0459 -
     6 to 13 % below, the same softening below the asymptotic law as the paper's own FEM (its curve
     end at xi/h = 4.35 reads 0.0445 ± 0.0008; our value there is 0.0417).
   - r_z (first zero of the radial deflection, xi/h = 0.5): 2.17 sqrt(Rh) for R/h = 64 to 121
     (Eq. 9: 2.252); the paper's FEM also lies below the line with a shift that grows with xi
     (Sec. 5.4, Fig. 8a). In the nonlinear regime ours grows with xi (2.07 at xi/h = 1 - 2,
     2.21 at xi/h = 3), as in the paper's Fig. 8b.

4. **Mesh convergence** (imperfect shell, p_bar = 0.19, xi/h = 2, F_bar): 1.477154, 1.536796, 1.552584 and 1.556677 at N = 50, 100, 200 and 400, taking the pole displacement from the preloaded shape. At N = 400 the force is 0.0875% below the Richardson estimate of 1.558041. The buckling pressure of the imperfect shell: 0.4141 / 0.4163 / 0.4168
   at N = 100 / 200 / 400.

The figure readings (`paper_read.py`) are calibrated on the axis ticks only and checked on the two
theory lines of Fig. 7, which exposes a property of the figure itself: with the label-based
calibration (the decades 10^-1 and 10^-2 at 119.5 and 411.0 px) the drawn Reissner line reads
K = 0.0396 against Eq. 7's 0.0343 (+15.3 %) and the drawn Pogorelov line K = 0.0247 against Eq. 8's
0.0231 (+7.3 %), while their fitted powers (0.999 and 0.499) match; an earlier calibration was
fitted to these lines (which assumed they match their formulas) and put the 10^-1 decade 12.5 px
lower. The line-fit residuals bound the READING precision at about 2 %; the offset of the paper's
own drawing is reported separately.
