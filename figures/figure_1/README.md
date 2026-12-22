# Figure 1: the two-rod energy landscape

Designed by J. Panter and drawn from Equation 1 of the review with the parameters of Supplementary Note 1.

- `make_figure_1.py` computes and draws the figure (`figure_1.png` at 400 dpi, and `figure_1.pdf`).
- `tworod.py` holds the energy, its gradient and Hessian, the search for stationary points, and the steepest-descent paths.
- `check_routes.py` carries out the arm rotations named in panel d and reports the minimum that each one reaches.

Run `python make_figure_1.py` (numpy, scipy, matplotlib).
