# Setup card

| Item | Model and inputs |
|---|---|
| Structure | Rectangular PLA strips with naturally curved centerlines. Leanza varies curvature in one rod and repeats a rod six times. Lee uses four rods each of three types. |
| Leanza rod | 200 mm long, 2.2 mm high, 0.55 mm thick. Natural turns 0.50, 1.27, 1.75 and 2.00. Fig. 2 and Materials and Methods. |
| Lee rods | 251.3 mm long and 0.60 mm thick, aspect ratios 6, 4, 4, natural turns 2.00, 1.60, 1.32. Fig. 4 and Experimental Section. |
| Material | E = 2.6 GPa and ν = 0.33 from the authors' simulation inputs. |
| Discretization | 32 intervals along each rod. Three frame-rotation unknowns at each of 31 interior nodes, plus end-force multipliers. Mesh refinement to 64 intervals. |
| Single-rod clamps | Coaxial end span with orientation fixed at both ends and end shortening Δ imposed. |
| Six-rod unit | 64 mm hexagon edges with radial edge-midpoint attachment, top frame mass 1.2 g, relative twist or compression imposed. Contact screened from segment geometry. |
| Lee frame release | Hold the frames coaxial and parallel and let the common shortening move under a tensile load −0.34335 N. |
| Outputs | Whole force–displacement curves, Hessian index, released states, downhill relaxations, geometric clearances and estimated frame-only frequencies. |
