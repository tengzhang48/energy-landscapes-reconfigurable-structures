# Choosing which side to push

Two clamps give a thin steel beam two shapes it can hold on its own. An actuator pushes near one end until the beam loses its shape.

![Beam and probe setup](setup.png)

The same beam can be pushed at either of the two arrowheads.

![Computed shapes along the two tests](snapshots.png)

B is the force peak. C is the later point where the beam loses stability when the tip position is held. D is an unloaded shape on the ridge between the two resting shapes.

![Unloaded routes and work needed to reach the driven folds](landscape.png)

The offset opens up an easier route on the left. The two resting shapes have the same stored energy, even with the offset. At 50 mm offset, the left actuator needs around 0.094 N and 3.42 mm to trigger the beam. The right actuator needs around 0.524 N and 20.53 mm. The model also explains a practical constraint. After a left push the new shape can clear the actuator. A right actuator held in place would intersect that unloaded shape.

The standard run in [README.md](README.md) sweeps the vertical offset and both sides. Changing `--modes` from 40 to 24 tests whether the curves depend on how many terms describe the beam shape (this overwrites `results/`).
