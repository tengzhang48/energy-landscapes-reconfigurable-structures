"""Counting how often a method evaluates the energy, gradient and Hessian.

To compare methods on the same problem, every call of the supplied energy,
gradient and Hessian functions is counted, whatever the method does with it.
A finite-difference gradient (used when no gradient is supplied) counts as
its energy calls; a finite-difference Hessian counts as its gradient calls.
"""
from __future__ import annotations

from dataclasses import dataclass

from .landscape import Landscape


@dataclass
class Counts:
    energy: int = 0
    gradient: int = 0
    hessian: int = 0

    def copy(self) -> "Counts":
        return Counts(self.energy, self.gradient, self.hessian)

    def __sub__(self, other: "Counts") -> "Counts":
        return Counts(self.energy - other.energy, self.gradient - other.gradient,
                      self.hessian - other.hessian)

    def as_dict(self) -> dict:
        return dict(energy=self.energy, gradient=self.gradient, hessian=self.hessian)


class CountingLandscape(Landscape):
    """The same landscape, with a running count of evaluations in ``counts``.

    ``reset()`` sets the counts to zero; ``snapshot()`` returns a copy, so the
    cost of one stage is ``counter.snapshot() - before``.
    """

    def __init__(self, landscape: Landscape):
        counts = Counts()
        inner = landscape

        def energy(x):
            counts.energy += 1
            return inner.energy(x)

        gradient = hessian = None
        if inner.gradient is not None:
            def gradient(x):
                counts.gradient += 1
                return inner.gradient(x)
        if inner.hessian is not None:
            def hessian(x):
                counts.hessian += 1
                return inner.hessian(x)
        super().__init__(energy, gradient, hessian)
        self.counts = counts
        self.inner = inner

    def reset(self) -> None:
        self.counts.energy = self.counts.gradient = self.counts.hessian = 0

    def snapshot(self) -> Counts:
        return self.counts.copy()
