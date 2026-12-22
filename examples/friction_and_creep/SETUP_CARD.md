# Setup card: friction and creep

Both models are dimensionless; the units are given in each row. Details and pages: [SETUP.md](SETUP.md). Picture:
`setup.png`.

| Item | Part A, creep (Gomez, Moulton and Vella 2019) | Part B, static friction (Sano, Yamaguchi and Wada 2017) |
|---|---|---|
| Structure | Mises truss: two inclined springs k, a point mass m, a vertical standard linear solid (spring E1 in parallel with spring E2 and dashpot η in series) | elastic strip clamped upright and pushed onto a rigid table, with friction at its tip |
| Size and material | shallow truss (angle α0 ≪ 1, base 2w0); lengths in α0 w0, time in η/E2; λ = 0.2502, β = E2/(E1 + E2) = 1/2, De = 100 | inextensible elastica of length L and bending stiffness EI, gravity neglected; units L, EI/L², EI/L |
| Model (unknowns) | 2 unknowns in time: the displacement X of the mass and the dashpot strain V (internal variable) | 3 unknowns per tip position ξ: θ'(0), fx, fy (shooting of the elastica equation, 200 RK4 steps) |
| How it is held | pins at both base points (both directions); the mass moves only vertically; the vertical element fixed at the top | clamp holds the top end (position and angle); tip on the table, free to rotate; held if \|fx\| ≤ µ fy, in contact while fy > 0 |
| Loading and control | displacement imposed from rest: X = Xind = 1.5 for a time Tind = 6, then released (force zero) at T = 0 | clamp moved down slowly: strain ε = 1 − y0/L imposed (also pushed past the slip and back) |
| What is varied | λ (0.13 to 0.26), Tind (0 to 10), Xind (1.3, 1.5, 1.7), β (0.3, 0.5), De (10, 100, 1000) | ε (0 to 0.33), µ (0.10 to 0.40), tip position ξ (the landscape coordinate) |
| What is computed | hold time needed to stay (full dynamics, four criteria), snap time, frozen energy U(X; V) and its stationary points | slip threshold fx/fy, energy over the tip position E(ξ), frictionless modes 1-4 with Hessian index, slip, stop and lift-off |
| Inputs from the paper | Eqs. (1)-(9), λfold = 1/4, β, Xind, Tind, De = 10 and 100 (pp. 7-12, Figs. 4, 5, 9) | shape equation, boundary conditions, friction law, µk = 0.8 µ (pp. 1-3; SM pp. 6-9) |
| Chosen here | the drawn case λ = 0.2502; "immediate snap" = crossing during the first fast excursion; DOP853 and RK4 solvers | quasi-static slide of the tip, stop at \|fx\| = 0.8 µ fy; point contact only (no areal contact) |
