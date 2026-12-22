# DEMO card

| Row | Content |
|---|---|
| Structure | Two planar examples of Ai et al. (2024): 2P4B (two plates, four elastic bars, 4 joints per plate, bars k = 1 N/m, plate bars k = 10 N/m) and 3P6B (three plates, six bars, bars k = 0.1 N/m, plate bars k = 40 N/m); coordinates in metres, energies in joules |
| Size and material | Model structures (about 3 m across in the design coordinates); stiffnesses are model values of the paper's path finding, not printed parts |
| Model | Pin-jointed truss; unknowns are the free node coordinates (8 for the 2P4B, 16 for the 3P6B); each bar stores k/2 (l - l0)^2 |
| How it is held | The ground plate's four nodes are fixed (hatched in the figures); nothing else is constrained |
| How it is loaded | A single pulling cable between a ground point and a plate point, shortened quasi-statically; the control is the cable length |
| What is varied | The transition (1 to 2 or 2 to 3) per structure; the stiffnesses and sampling density from the command line |
| What is computed | Prescribed zero-energy states, elastic-band paths, sampled minima, transition states and barriers, the designed cable route and its force |
| Inputs from the paper | Geometry of the 2P4B (SI Table 1), geometry of the 3P6B (reconstructed from the source-data figures of SI Figs. 11d, 12d), prescribed poses (SI Eqs. 54-55), stiffnesses (p. 5-6), reference paths and forces (source-data sheets 'SI Fig. 6' (1111), 'Fig. 4', 'Fig. 5', 'Fig. 6') |
| Chosen here | Cable mounting points (the paper's are only graphical), plate diagonals, sampling density |
