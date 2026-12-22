# One origami unit that pops open and stays open

![How the unit is modelled: a panel, the closed unit, one hinge, how it is held and filled](setup.png)

How the computer model is set up: stiff triangular panels joined by hinges that can bend and stretch a little; the
amount of water inside is set step by step, and the pressure follows.

![The computed unit at five moments while it is filled](snapshots.png)

The computed unit at five moments while water is pumped in; the numbers mark the same moments on the energy and
pressure curves.

![Three shapes of one origami unit and the energy and pressure on the way between them](demo.png)

**The device.** Melancon and co-workers (*Nature*, 2021) build arches and shelters from stiff plastic panels
joined by thin flexible hinges, folded flat like a paper star. Pumping water or air in unfolds them, and they stay
open when the pump is switched off. To fold them again you suck the air out. The calculation here is for one
closed unit of the paper's centimetre-scale prototypes (its Design III-C). The paper's arch is built from units
of this kind and of a second, related kind. The shelter is built from other units, which are not computed here.

**Why it can stay open.** The panels fit together without strain in exactly two shapes: folded flat (1) and open
(3). Between the two they do not fit, so the hinges must stretch (2). A computer model of one unit (top row,
shapes from the calculation) gives the energy stored in the hinges at each step (bottom left). The energy is a
path over a hill: a valley at the flat shape, a hump, and a second valley at the open shape. The top of the hump
is the *transition state*: the highest shape on the easiest way over the hill. Its height above a valley is the *barrier*,
the energy needed to leave that valley. In the model the open valley lies only an eighth of the way up the
hump, so leaving it costs almost as much (88 %) as getting there from flat: a small knock cannot close the unit.

The paper gives no hinge stiffness, and it does not say at which angle the hinges are relaxed. The picture is
drawn for hinge properties chosen so that the model gives the measured behaviour: one valley for the paper's
Design I-A, two for Designs II-B and III-C. With hinges as soft as a thin plastic strip, the model gives Design
I-A two valleys as well. With hinges relaxed at three quarters of the open fold angle or more, it gives I-A only
the open valley. With hinge properties estimated from the paper's materials and photographs, the model does not
give the measured behaviour for every design (README, "Estimated inputs"): the stiffness that resists the misfit in
the prototypes is about 300 times lower than that of the hinge film stretched in its plane. The model shows the
mechanism; it is not a calibrated model of the prototypes.

**What the pressure does.** Pumping water in at a steady rate, the pressure first rises (pushing the unit up the
hill), then turns into suction (bottom right, shaded): past the hump the unit pulls itself open. When the pump
stops, the unit is at the bottom of the second valley: nothing pushes it back. The measured pressure in the paper
has the same rise and the same suction region. Other features differ:

- In the measurement, leaving the open valley takes about 1.8 times the energy needed to reach it from flat (1.3
  in the paper's averaged curves). In the model it takes 0.88 times as much.
- The suction starts at 0.80 of the final volume in the model, and at about 0.6 in the measurement.
- The deepest suction of Design III-C is 1.35 times that of Design II-B in the model, against about 6 times in the
  measurement (3.5 in the averaged curves).

**Try it** (each command changes one thing; run from the repository folder). Every run ends with the list of
checks that failed. Three always fail: they concern one of the paper's designs whose printed angles do not give
the paper's own numbers (README, Part 1).

```bash
python examples/inflatable_origami/run.py --design III-C --kappa 3e-5
```
Hinges thirty times stiffer in bending. The second valley disappears: the unit springs back flat when the pump
stops (the output says "expanded none" and the pressure never turns negative).

```bash
python examples/inflatable_origami/run.py --design I-A
```
A shape whose panels are almost compatible all the way (the paper's Design I-A). With the same hinges the hill is
too low and the shape has only one valley, as the paper measured. Softer hinges would give it two:

```bash
python examples/inflatable_origami/run.py --design I-A --kappa 3e-7
```
The same shape with hinges about three times softer in bending. Now it has two valleys, but the open one is very
shallow: leaving it costs only 3.5 % of the energy needed to reach it from flat.

```bash
python examples/inflatable_origami/run.py --design III-C --kappa 3e-7
```
Softer hinges. The open valley becomes deeper (the barrier that keeps the unit open rises from 88 % to 96 % of
the hump) and a little more suction is needed to fold it back (4 % more).

The model's stiffnesses are not those of the paper's prototypes. What carries over without the choice of hinge
properties is the order in which the designs lose one of their two valleys as the hinges get stiffer: first I-A,
then II-B, last III-C, at every rest angle computed.
