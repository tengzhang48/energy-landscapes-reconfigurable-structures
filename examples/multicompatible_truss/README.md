# Navigating a multi-compatible truss with a cable

Ai et al. designed two planar trusses with three prescribed stable poses. The energy map asks how much elastic energy a transition requires. A separate calculation shortens a cable and checks which pose the system reaches. The two-plate design has four inter-plate bars (2P4B). The three-plate design has six (3P6B). [Ai et al. (2024)](https://doi.org/10.1038/s41467-024-49210-3)

## What agrees along the energy paths

![Computed and published energy profiles alongside the computed plate trajectories](paths.png)

| Design and transition | Published barrier (J) | Computed barrier (J) | Difference |
|---|---:|---:|---:|
| Two plates, 1 → 2 | 0.003402 | 0.002953 | −13.2% |
| Two plates, 2 → 3 | 0.033621 | 0.033927 | +0.9% |
| Three plates, 1 → 2 | 0.013197 | 0.01266 | −4.1% |
| Three plates, 2 → 3 | 0.031584 | 0.03193 | +1.1% |

Each barrier is the largest energy rise above its own starting image. The model curves use normalized arc length in the full joint coordinates. The source curves use normalized image order. Horizontal offsets can reflect that difference. For two plates, the all-elastic 1111 series on the SI Fig. 6 worksheet agrees with the drawn scale of Fig. 4a and with the first path in SI Eq. 60. The worksheet labeled Fig. 4 gives conflicting peak energies of 0.025355 and 0.256139 J. SI Eq. 58 also includes a moving-plate reference node P. Our four-joint moving plate uses a simpler triangulation. [Source-data extracts](data/)

For three plates, both paths contain an intermediate dip. On the first path the published valley sits at 0.003335 J. The corresponding band image stores 0.002569 J (23% lower). When released from the band, it relaxes to an essentially strain-free state. The open circle shows this separate free relaxation. Agreement in the largest barrier does not extend to this valley. A later check ([valley_check/](valley_check/README.md)) relaxed the published valley shape itself: in our model it goes to a different, strain-free shape, with one plate turned by 18° and the other shifted by 0.70 m. Overlap of the plates, which the design permits, does not explain the difference. The energy changes very little around that shape, so even small forces, such as friction, can shift it. Only the two-plate 2 → 3 band reached the specified force tolerance. The other three reached the 6,000-iteration limit. Their profiles are approximate. Separate saddle refinements and two downhill releases verify the edges in the graph below. [Numerical results](results/summary.json)

![Relaxed configurations, transition candidates and energies along the path](snapshots.png)

## Which connections are supported

![Orientation of sampled compatible states and saddle connections verified by two releases](stable_states.png)

The search sampled 39 distinct three-plate configurations below 10⁻⁷ J. Five preserve the orientation of both moving plates, 21 fold across a plate diagonal and 13 reflect a whole plate without a diagonal fold. The model allows bars and plates to cross. The five orientation-preserving states still require a physical accessibility check before comparison with the prototype photographs in SI Fig. 21.

The lower panels draw an edge only when a refined index-one saddle releases to two distinct, identified minima. We compare all free joint coordinates, using a distance threshold of 0.08 m in the model coordinates. C1–C3 are prescribed poses. A1 and A2 are the relaxed intermediates found on the two paths. The three-plate searches resolve the chain C1 ↔ A1 ↔ C2 ↔ A2 ↔ C3. The direct end-to-end searches fall onto outer segments of this chain.

## What the cable experiments show

![Predicted and measured force–displacement curves for all four pulls](cable.png)

The prototype traces in Figs. 5a,b and 6a,b use the two force columns in each worksheet. The printed displacement axes give 5 mm between samples. Both two-plate pulls have a single main hump. The three-plate 1 → 2 pull has an extended interval of zero force between peaks. The 2 → 3 pull returns briefly to zero before a long second loading interval. The ideal axial-spring model uses independently selected cable mounts and model dimensions. Its force-free configurations are checked against the target by coordinates. The two two-plate pulls and the three-plate 2 → 3 pull reach within 0.0005 m of their prescribed targets in full coordinates. For the three-plate 1 → 2 pull, even the closest force-free rest is 2.83 m away. Thus the model reproduces peaks and a slack interval on that pull but misses the target shape.

Integrating the two-plate prototype curves gives 0.183015 J for 1 → 2 and 0.110495 J for 2 → 3. SI Fig. 5c lists 1.83015 and 1.10495 J, ten times these integrals. Both readings give greater prototype work for 1 → 2, while the model stores more energy on 2 → 3. A quasistatic barrier and total actuator work are different observables. The simple ground-to-joint control would have to lengthen to reach its target, so that calculation supplies no evidence for trapping under a pull. [Experimental curve integrals](results/experimental_work.csv)

![Ground plates, bars, prescribed poses and the selected cable mounts](setup.png)

## Reproduce the analysis

From the repository root, run `PYTHONPATH=src python examples/multicompatible_truss/run.py --plot`. Add `--fresh` to repeat the random-start search for minima. Stiffness or seed-count overrides recompute the sampled states and write a separate summary. [Inputs and reconstruction](SETUP.md)

To regenerate the prototype and all-elastic reference CSVs from the authors’ workbook, run `python examples/multicompatible_truss/read_source_data.py "Source Data.xlsx"` in an environment containing openpyxl.
