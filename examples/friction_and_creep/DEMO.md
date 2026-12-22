# Why a rubber popper jumps late, and why a pushed strip stays put

**Creep.** Turn a rubber popper toy inside out, hold it for a few seconds and put it down: it waits, then jumps.
Gomez, Moulton and Vella (2019) explain this with a simple two-spring frame whose third spring is made of rubber-like
material that slowly relaxes. **Friction.** Push a plastic strip straight down onto a table: it bends, and its lower
end stays where it touched. On a slippery table (a friction coefficient below about 0.36) the end then suddenly slides
far to one side; on a less slippery one the strip first comes to lie flat on the table near its end. Sano, Yamaguchi
and Wada (2017) measured and computed when this happens.

![setup](setup.png)

**The two set-ups.** Left: the frame, drawn taller than it is, with its rubber-like element (two springs and a damper)
above the mass; it is pushed down, held, then let go. Right: the strip to scale, clamped at the top and pushed down;
the table pushes up on its lower end and friction acts sideways.

![snapshots](snapshots.png)

**What the computer finds.** Top row: the frame at six moments: held inside out, just let go, creeping slowly, the
moment its dent is gone, snapping, and after the snap. Third row: the strip as it is pushed further (blue) until its
end slides (orange), with, for comparison, the shapes it could take without friction (green: bent to one side;
yellow: an S shape that is a balance point between the two sides).

![demo](demo.png)

**What the picture shows.** An *energy landscape* is the stored elastic energy as a function of the shape. A valley
is a shape that stays put; the rim between two valleys is the *transition state*, the easiest way over.

- **Left (creep).** The energy near the inside-out shape. While the frame is held inside out, the rubber relaxes and
  a small dent forms in the energy curve (blue): a valley that can hold the inside-out shape. Released at the black
  dot, the frame lies below the rim and stays. But the rubber now slowly recovers, and the dent fills in (green),
  until it is gone (orange). Then the frame snaps back, 9.4 relaxation times after release. Hold it too briefly and
  the dent is not deep enough: the frame starts above the rim and snaps at once. The landscape shows when the dent
  exists; how fast it fills in comes from the material's relaxation law, which is not part of the landscape.
- **Right (friction).** The bending energy of the strip against the position of its tip on the table, with the
  strip's shape relaxed at each position. Without friction the tip slides downhill to the valley on the left (green):
  the strip bends to one side. With friction the tip stays where it touched (blue dot), although that is on a slope:
  friction can supply the push the slope asks for, up to the friction coefficient times the downward force. The
  shaded positions are all held at this compression. Friction holds a whole range of shapes, not only valleys, and
  which one the strip is in depends on how it got there. Just past the valley the table would have to pull the tip
  down (orange cross): there the tip lifts off and the curve ends.

**Try it** (in `examples/friction_and_creep/`, a few seconds for the frame, about 15 s for the strip):

1. `python run.py --set Tind=3` — a shorter hold (3 relaxation times instead of 6): at release there is no dent yet,
   and the frame snaps back at once (in 0.1 relaxation times). From about 3.8 relaxation times on it stays.
2. `python run.py --set Tind=10` — a longer hold: a deeper dent; the frame waits 12.4 relaxation times before it
   snaps.
3. `python run.py --set mu=0.4` — more friction: the tip does not slide before the end of the strip would lie flat
   on the table (at a compression of 33 % of its length). The model stops there; the paper finds that the strip then
   slips partly while it lies on the table, which this model does not contain. With `--set mu=0.15` the tip slides
   already at 9.7 % compression and jumps 0.38 strip lengths sideways.

Details, checks against both papers and the limits: [README.md](README.md).
