"""Checks that state their tolerance, and differences that are reported without one.

PASS or FAIL means little without the tolerance behind it. A number printed in a
paper is known to half a unit of its last digit, often 0.1 %; a number read from
a figure to a few per cent; a switching angle taken from a dynamic run to a few
degrees. :func:`compare` writes both numbers, their difference and the tolerance
into the detail of the check, with the reason for the tolerance, so a reader can
tell a difference of 1 % against a tolerance of 0.1 % from a difference of 20 %
against a tolerance of 25 %.

A tolerance as tight as the rounding of a printed number is right only when the
comparison is like for like: the same model, the same discretisation and the
same inputs. Where the reference was obtained with another method, or with
inputs its source does not give in full, a difference is expected and is not a
failure. :func:`difference` reports such a comparison without PASS or FAIL: both
numbers, the difference and what is not the same.
"""
from __future__ import annotations

import math

#: The reason to give for a number printed in a paper: half a unit of its last digit
#: (twice that for a difference of two printed numbers).
PRINTED = "rounding of the printed value"


def _decimals(tol: float, diff: float) -> int:
    """Decimals that resolve a tenth of the tolerance and a tenth of the difference."""
    small = min(x for x in (tol, abs(diff), math.inf) if x > 0)
    return 6 if math.isinf(small) else min(12, max(0, 1 - math.floor(math.log10(small))))


def compare(name: str, got: float, ref: float, tol: float, basis: str, source: str = "", *,
            relative: bool = False, unit: str = "", percent: bool = True) -> tuple[str, bool, str]:
    """Compare a computed number with a reference: ``(name, passed, detail)``.

    ``tol`` is in the unit of the value, or a fraction of ``|ref|`` with
    ``relative=True``. The check passes when ``|got - ref| <= tol``. ``basis``
    is the reason for the tolerance in a few words, for example :data:`PRINTED`,
    "reading of the figure" or "regression value computed here"; ``source`` is
    where the reference comes from (page, equation, figure or file).

    The detail gives the two numbers, the difference and the tolerance. Both are
    also given as a percentage of the reference, unless the reference is zero or
    ``percent=False`` (an angle or a position, whose zero is a convention).
    """
    got, ref = float(got), float(ref)
    tol_abs = float(tol) * abs(ref) if relative else float(tol)
    diff = got - ref
    show = percent and ref != 0.0

    def with_percent(x: float, sign: str) -> str:
        text = f"{x:{sign}.3g}"
        return f"{text} ({100.0 * x / abs(ref):{sign}.3g} %)" if show else text

    u = f" {unit}" if unit else ""
    where = f" ({source})" if source else ""
    detail = (f"{got:.{_decimals(tol_abs, diff)}f} vs {ref:.10g}{u}{where}; difference {with_percent(diff, '+')}; "
              f"tolerance {with_percent(tol_abs, '')}: {basis}")
    return name, bool(abs(diff) <= tol_abs), detail


def difference(name: str, got: float, ref: float, differs: str, source: str = "", *,
               unit: str = "", percent: bool = True) -> tuple[str, str]:
    """Report a computed number beside a reference that is not like for like: ``(name, detail)``.

    Use this where the reference was obtained with another method or with inputs
    its source does not give in full. ``differs`` says in a few words what is not
    the same, or that the cause is not established. There is no tolerance and no
    PASS or FAIL. The detail gives both numbers and the difference, also as a
    percentage of the reference unless the reference is zero or ``percent=False``.

    Whether a comparison is like for like is decided by its setup, not by its
    outcome: every comparison that shares the reason is reported this way,
    including those that would have been within a tolerance.
    """
    got, ref = float(got), float(ref)
    diff = got - ref
    text = f"{diff:+.3g}"
    if percent and ref != 0.0:
        text += f" ({100.0 * diff / abs(ref):+.3g} %)"
    resolve = min(x for x in (abs(diff), 1e-3 * abs(ref), math.inf) if x > 0)
    u = f" {unit}" if unit else ""
    where = f" ({source})" if source else ""
    detail = f"{got:.{_decimals(resolve, diff)}f} vs {ref:.10g}{u}{where}; difference {text}; not like for like: {differs}"
    return name, detail
