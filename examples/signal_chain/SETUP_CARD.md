# Setup card: the signal chain of Raney et al. (2016)

| Item | Setup |
|---|---|
| Structure | a row of 3D-printed PDMS units, each two tilted beams holding a 0.419 g mass, joined by zigzag springs; a diode of 25 soft and 25 stiff units |
| Size and material | beams L = 7 mm, t = 0.389 mm (L/t = 18), depth 5.4 mm, tilt 15 deg; neo-Hookean, E = 1.8 MPa; supports d = 17.5 mm apart (19.0 mm unloaded) |
| Model and unknowns | chain (Eq. 3): one displacement x_i per unit, 50 units (300 at 2100 N/m); one beam: 40 corotational elements, 117 unknowns |
| How it is held | each beam clamped at both ends (support and mass); the mass moves along x only; chain ends free |
| Loading and control | beam: supports moved in by v0 = (19.0 mm - d)/2, then the mass displaced along x; chain: unit 1 (diode: unit 1 or 50) moved to x = 0 at t = 0 and held; time |
| What is varied | k = 80 or 2100 N/m (paper's range 50-2500 N/m); d = 17.0-18.5 mm (curves of Fig. 3A); diode interface spring soft or stiff |
| What is computed | V(x) of one unit; speed and width of the front (p. 9725 definitions); the landscape of E(x) = sum V(x_i) + sum (k_i/2)(x_(i+1) - x_i)^2 |
| From the paper | m = 0.419 g, gamma = 0.08 N s/m, E = 1.8 MPa, d0 = 19.0 mm (SI p. 2); k (pp. 9723, 9725); L, L/t (p. 9723); V read from Fig. 3A |
| Chosen or estimated here | depth 5.4 mm; tilt 15 deg (drawing of Fig. S3A); plane stress; free ends; soft interface spring; 300 units at 2100 N/m; spacing 12.4 mm (m/s only); estimates: SETUP.md section 6 |

Details and sources: [SETUP.md](SETUP.md). Figures of the setup and of computed states: `setup.png`, `snapshots.png`
(`python examples/signal_chain/figures.py`).
