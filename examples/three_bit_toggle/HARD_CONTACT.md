# The three-bit switch in the hard-contact limit

Purpose: finish the contact-penalty sweep of the README section
"The second transition with C closed depends on the contact penalty" (zeta = 10 to 10^4) at its
large-penalty end, to see whether the barriers converge as the contact becomes hard.

Runs: `python examples/three_bit_toggle/run.py --set zeta=VALUE` with zeta = 10^4 (a rerun as a check),
10^5 and 10^6; all other inputs as printed; one thread each, about 50 s each. Logs in
`results/hard_contact_logs/`, results in `results/run_a_zeta100000.json` and
`results/run_a_zeta1e+06.json`. The zeta = 10^4 rerun gave the stored `run_a_zeta10000.json` exactly
(only the wall time differed), so that file was left unchanged.

Barriers in mJ; sums in units of U0 = 389.2 J (as in the README). Rows 10^2 and 10^3 are the README's.

| zeta | first, A next to closed C | first, B with C closed | B from rest | second, C closed, A then B | second, C closed, B then A | U*_00→10 + U*_10→11 | U*_00→01 + U*_01→11 | U* of state 111 |
|---|---|---|---|---|---|---|---|---|
| 10^2 (printed) | 73.3 | 237.7 | 152.3 | 1156 | 623 | 3.16e-3 | 2.21e-3 | 1.10e-3 |
| 10^3 | 74.5 | 243.2 | 152.3 | 5882 | 3703 | 15.30e-3 | 10.14e-3 | 2.93e-3 |
| 10^4 | 74.6 | 243.8 | 152.3 | 10501 | 7368 | 27.17e-3 | 19.56e-3 | 5.61e-3 |
| 10^5 | 74.7 | 243.8 | 152.3 | 11272 | 8071 | 29.15e-3 | 21.36e-3 | 6.25e-3 |
| 10^6 | 74.7 | 243.8 | 152.3 | 11353 | 8147 | 29.36e-3 | 21.56e-3 | 6.32e-3 |

Paper (Fig. 10 caption): 3.4e-3 and 2.4e-3.

What this shows:
- The second transitions converge as the contact becomes hard: from 10^5 to 10^6 the two sums change
  by +0.7 % and +0.9 %. Their hard-contact values, about 29.4e-3 and 21.6e-3 U0, are 9.3 and 9.8 times
  the values at the paper's zeta = 10^2 and 8.6 and 9.0 times the printed ones.
- The first transitions change by less than 0.3 % above zeta = 10^3; from the paper's zeta = 10^2 to 10^6 they rise
  by up to 2.6 % (237.7 to 243.8 mJ for B with C closed). The final states, the order effect
  (non-commutative with C open, commutative with C closed), the seven minima and their zero modes are the
  same at every zeta (all those checks pass in the logs).
- The path through 10 stays the more costly one; the ratio of the two sums is 1.389, 1.365 and 1.362 at
  10^4, 10^5 and 10^6 (printed values: 1.417). The script's ratio check fails at 10^5 and 10^6 (-3.7 % and
  -3.9 % against a tolerance of 3.5 %); that check compares with the printed values, which belong to
  zeta = 10^2, so the failure is expected and is not an error.
- In the hard-contact limit the compliance left for closing the third bit is the hinge stretching, whose
  penalty eta the paper ties to the hinge stiffness (1e6 N/m). The README found three quarters of the
  energy of state 111 in hinge stretching at zeta = 10^4.

Not obtained: the dependence of the hard-contact barriers on eta. At zeta = 10^6 with eta/10 the Newton
refinement of the C-closed pushes did not converge (it stopped at |grad| = 2.1e-8 and 1.0e-8); with
10 eta the continuation step fell below its minimum (5.1e-8 and 8.6e-8). Both are numerical failures of
the solver at these stiffness contrasts (logs `zeta_1e6_eta_100.log`, `zeta_1e6_eta_10000.log`); they were
not pursued further.
