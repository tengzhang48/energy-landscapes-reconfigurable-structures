"""Companion code for *Mapping and Navigating Energy Landscapes of
Reconfigurable Structures with AI Agents*.

Write the energy of your structure; find its stable states, the saddles
between them and the minimum-energy paths; and check each result.
"""
from .continuation import Curve, equilibrium_path, follow, refine_on_curve
from .landscape import (Landscape, PointType, classify, fd_gradient, gradient_error,
                        hessian_index)
from .path import NebResult, descent_path, neb, resample
from .saddle import BitssResult, bitss, max_along_segment, refine_saddle
from .states import find_minimum
from .counting import CountingLandscape, Counts
from .string_method import StringResult, string_method
from .single_ended import SingleEndedResult, gentlest_ascent, min_mode_climb
from .hisd import HisdResult, SolutionLandscape, hisd, solution_landscape
from .sampling import basin_hopping, newton_stationary_points, random_start_minima, uniform_starts
from .network import Connection, connect_saddle, lowest_route

__all__ = [
    "Landscape", "PointType", "classify", "fd_gradient", "gradient_error", "hessian_index",
    "find_minimum",
    "bitss", "BitssResult", "max_along_segment", "refine_saddle",
    "neb", "NebResult", "descent_path", "resample",
    "follow", "refine_on_curve", "equilibrium_path", "Curve",
    "CountingLandscape", "Counts",
    "string_method", "StringResult",
    "min_mode_climb", "gentlest_ascent", "SingleEndedResult",
    "hisd", "solution_landscape", "HisdResult", "SolutionLandscape",
    "random_start_minima", "basin_hopping", "newton_stationary_points", "uniform_starts",
    "connect_saddle", "lowest_route", "Connection",
]
__version__ = "0.1.0.dev0"
