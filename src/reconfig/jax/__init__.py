"""Methods for large models (10^4 to 10^6 unknowns), written in JAX.

The NumPy methods in :mod:`reconfig` suit models with a handful of unknowns.
A discretised shell has tens of thousands, so here the energy is a JAX
function, its gradient comes from automatic differentiation, and each method
runs as a compiled loop (on a GPU when one is available):

- :func:`minimize`, :func:`find_minimum`: L-BFGS with a capped step;
- :func:`string_method`: the simplified string method (images relaxed, then
  respaced along the path);
- :func:`climb`: from the highest image, climb to the saddle by following
  the softest Hessian mode; :func:`newton_refine` finishes it;
- :func:`lowest_eigenvalues`: the softest Hessian mode from exact
  Hessian-vector products (used by :func:`climb`);
- :class:`SparseHessian`: the exact sparse Hessian, assembled and factorised on
  the GPU (cuDSS) or CPU (SuperLU): stability index, Newton, lowest modes.
- :func:`sparse_hessian`, :func:`sparse_lowest_eigenvalues`: the exact sparse
  Hessian and its exact stability index (number of negative eigenvalues),
  to verify minima and saddles;
- :func:`descent`: the path that slides downhill from a point, which traces
  the minimum-energy path from a saddle;
- :func:`newton_minimize`, :func:`newton_stationary`: trust-region Newton
  minimisation and plain Newton steps with the exact sparse Hessian, for stiff
  models such as rods;
- :func:`continuation`: pseudo-arclength continuation of a stationary point in
  a control, through folds, with the stability index along the branch.
- :func:`bitss`: the binary-image transition state search (two images that
  climb together to the saddle);
- :func:`neb`: the nudged elastic band with a climbing image (FIRE relaxation
  of all images at once).

Energies need double precision, so importing this module turns on JAX's
64-bit mode.
"""
import jax

jax.config.update("jax_enable_x64", True)

from .lbfgs import MinimizeResult, find_minimum, minimize, minimize_batch  # noqa: E402
from .hessian import (SparseHessian, count_below, newton_refine, plan_sparse_hessian,  # noqa: E402
                      sparse_hessian, sparse_lowest_eigenvalues)
from .modes import hvp, lowest_eigenvalues  # noqa: E402
from .saddle import climb  # noqa: E402
from .string import DescentResult, StringResult, descent, reparameterize, string_method  # noqa: E402
from .newton import NewtonResult, newton_minimize, newton_stationary  # noqa: E402
from .continuation import Branch, continuation  # noqa: E402
from .binary_images import BitssResult, bitss  # noqa: E402
from .elastic_band import NebResult, interpolate, neb  # noqa: E402

__all__ = [
    "minimize", "minimize_batch", "find_minimum", "climb", "MinimizeResult",
    "lowest_eigenvalues", "hvp",
    "plan_sparse_hessian", "SparseHessian", "sparse_hessian", "sparse_lowest_eigenvalues", "count_below",
    "newton_refine",
    "string_method", "reparameterize", "StringResult",
    "descent", "DescentResult",
    "newton_minimize", "newton_stationary", "NewtonResult",
    "continuation", "Branch",
    "bitss", "BitssResult", "neb", "NebResult", "interpolate",
]
