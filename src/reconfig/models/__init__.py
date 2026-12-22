"""Structural models: energies of discretised structures, for the methods of :mod:`reconfig.jax`.

Each model is a JAX energy (forces and Hessians by automatic differentiation),
checked against the code it comes from; the checks are in ``verification/``.

- :mod:`.lattice_shell`: triangular lattice of stretching springs and bending
  hinges (Seung and Nelson 1988), with the cylinder of Panter et al. (2019);
- :mod:`.gingold_shell`: the discrete thin shell of Gingold, Secord, Han,
  Grinspun and Zorin (NYU, 2004), as in our C++ implementation for LAMMPS;
- :mod:`.bpm_rod`: the bonded-particle rod of LAMMPS ``bond_style
  bpm/rotational`` (Alkuino, Clemmer, Santangelo and Zhang, 2026);
- :mod:`.discrete_elastic_rod`: the discrete elastic rod (Bergou et al. 2008,
  2010) with two bending stiffnesses and twist, for narrow ribbons;
- :mod:`.meshes`: plate, jittered plate, spherical cap and sphere meshes;
- :mod:`.plane_strain`: linear triangles with the compressible neo-Hookean
  energy of Wan et al. (2024), and their clamped beam.
"""
from .. import jax as _jax  # turns on 64-bit JAX before any model is built
from .bpm_rod import BPMBonds
from .discrete_elastic_rod import ClampedEnds, RibbonRod
from .plane_strain import ClampedBeam

del _jax
__all__ = ["BPMBonds", "RibbonRod", "ClampedEnds", "ClampedBeam"]
