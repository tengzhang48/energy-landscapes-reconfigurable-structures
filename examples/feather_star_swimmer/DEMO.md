# A reusable snap for a swimming stroke

The swimmer bends all four arms down with two air channels. After the air is released, the arms return upward. Qing et al. measured how trimming and heating changed this response.

![The fixture, isolated ribbon model and fin](results/setup.png)

The fixture measures force while holding and moving particular points of the frame. The ribbon calculation joins the ends of two rods, and the fluid calculation uses a hinged fin whose movement comes from Movie S3.

![Calculated ribbon states](results/snapshots.png)

The ribbon calculation shows how a joined pair can choose one of two curved shapes even when both strips start straight. The calculation keeps the roots fixed, so only the isolated arm is represented.

![Probe force and measured-path work](results/landscape.png)

Two resting positions are accessible along the original and trimmed fixture paths. The treated path has one. A temporary load can still make the treated frame jump to a different shape. Removing that load leaves the initial shape as the sole resting state on this path. The pressure required for such a jump depends on how the actuator chambers change volume when the arms move.

![Jelly timing and impulse](results/jelly.png)

In the normal-drag calculation, speeding the downstroke while keeping the same motion and cycle time increases upward impulse. The experiment supplies the motion. Predicting free swimming would also require the flow around the combined fins and the changing buoyancy of the inflatable body.
