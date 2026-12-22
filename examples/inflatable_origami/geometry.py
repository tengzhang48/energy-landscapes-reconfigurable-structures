"""Closed-form geometry of the triangular building block and of Designs I-III.

A literal transcription of Supplementary Information section 1 of Melancon et
al., Nature 592, 545 (2021) (SI Eqs. 1-15 and 33-40), in NumPy. Lengths are in
units of ||AB|| of triangle 1, so ||AB(1)|| = 1.

A triangle ABC has the angle alpha at A (between AB and AC) and beta at B
(between AB and BC). It starts in the x-y plane and turns about its edge BC,
which lifts vertex A by w. Its projected angle at A is alpha again at w = 0 and
at w = w_c (inscribed angle theorem); in between the projection misses by
Delta (Eq. 3 of the main text).

Choices this module makes where the paper leaves room (SETUP.md, point 3):

- Designs II and III join the edge AB of triangle 2 to the edge AC of triangle 1.
  The text says AB(1) = AC(2), but the angle relations Eqs. (37) and (40) give
  equal compatible heights only for AB(2) = AC(1).
- Designs I and II are counted over all their facets: a star with n sectors has
  4n triangles of each type (two layers, each with 2n of each type, mirror
  images included), so V = 4n (V1 + V2) and Delta = 4n (Delta1 + Delta2). The
  paper prints 2n (Eqs. 33-34) with n from alpha1 + alpha2 = pi/n; its plots
  (Figs. S11c, S12c) and printed Delta_max agree with 4n.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

DEG = np.pi / 180.0


# --- one triangle (SI Eqs. 1-15) ------------------------------------------------------------------

def volume(alpha, beta, w, AB=1.0):
    """Eq. (1): volume of the tetrahedron between the triangle and the x-y plane."""
    s = np.sqrt(np.maximum(np.sin(beta) ** 2 - (w / AB) ** 2, 0.0))
    return w * AB ** 2 / 6.0 * np.sin(alpha) / np.sin(alpha + beta) * s


def w_compatible(alpha, beta, AB=1.0):
    """Eq. (2) / SI Eq. (3): the height of A at the expanded compatible state."""
    return AB * np.sqrt(1.0 - np.cos(beta) ** 2 / np.sin(alpha + beta) ** 2)


def v_compatible(alpha, beta, AB=1.0):
    """SI Eq. (5): the volume at the expanded compatible state."""
    a, b = alpha, beta
    return (AB ** 3 / 6.0 * np.sin(a) * np.sin(b) * np.cos(b) / np.sin(a + b) / np.tan(a + b)
            * np.sqrt(1.0 - (np.cos(b) / np.sin(b)) ** 2 / np.tan(a + b) ** 2))


def v_max(alpha, beta, AB=1.0):
    """SI Eq. (14): the largest volume under the triangle (at w = AB sin(beta)/sqrt(2))."""
    return AB ** 3 * np.sin(alpha) * np.sin(beta) ** 2 / (12.0 * np.sin(alpha + beta))


def projected_alpha(alpha, beta, w, AB=1.0):
    """SI Eq. (6): the angle at A of the triangle projected on the x-y plane."""
    r = w / AB
    num = 1.0 - 2.0 * r ** 2 - np.sin(alpha - beta) / np.sin(alpha + beta)
    den = 2.0 * np.sqrt(1.0 - r ** 2) * np.sqrt(np.maximum((np.sin(beta) / np.sin(alpha + beta)) ** 2 - r ** 2, 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.arccos(np.clip(num / den, -1.0, 1.0))


def ac_projected(alpha, beta, w, AB=1.0):
    """SI Eq. (8): length of the projection of AC."""
    return np.sqrt(np.maximum((AB * np.sin(beta) / np.sin(alpha + beta)) ** 2 - w ** 2, 0.0))


def incompatibility(alpha, beta, w, AB=1.0):
    """Eq. (3) / SI Eq. (11): Delta_ABC = ||AC_xy|| sin(alpha_xy - alpha)."""
    return ac_projected(alpha, beta, w, AB) * np.sin(projected_alpha(alpha, beta, w, AB) - alpha)


def deployable(alpha, beta):
    """SI Eq. (2): beta in [pi/4 - alpha/2, pi/2 - alpha]."""
    return (np.pi / 4 - alpha / 2 <= beta) & (beta <= np.pi / 2 - alpha)


# --- the two-triangle designs (SI Eqs. 33-40) ------------------------------------------------------

def beta2_design_I(a1, b1, a2):
    """SI Eq. (36): beta(2) for Designs I (shared edge AB(1) = AB(2))."""
    return np.arctan(np.sin(a1 + b1) / (np.cos(b1) * np.cos(a2)) - np.tan(a2))


def beta2_design_II(a1, b1, a2):
    """SI Eqs. (37) and (40): beta(2) for Designs II and III (AB(2) = AC(1))."""
    return np.arctan(np.sin(b1) / (np.cos(a1 + b1) * np.cos(a2)) - np.tan(a2))


@dataclass(frozen=True)
class Design:
    """Two triangle types; angles in radians; n = number of sectors of a star (Designs I, II)."""
    kind: str            # "I", "II" or "III"
    a1: float
    b1: float
    a2: float
    b2: float
    n: int = 2
    name: str = ""

    @property
    def AB2(self) -> float:
        """||AB(2)||: 1 for Designs I; ||AC(1)|| for Designs II and III."""
        return 1.0 if self.kind == "I" else float(np.sin(self.b1) / np.sin(self.a1 + self.b1))

    @property
    def counts(self) -> tuple[float, float]:
        """(multiplier, sign of triangle 2) in V and Delta: 4n(V1 + V2) or 4(V1 - V2)."""
        if self.kind == "III":
            return 4.0, -1.0
        return 4.0 * self.n, 1.0

    @property
    def w_c(self) -> float:
        return float(w_compatible(self.a1, self.b1))

    @property
    def w_c2(self) -> float:
        return float(w_compatible(self.a2, self.b2, self.AB2))

    @property
    def w_end(self) -> float:
        """Largest height of A: one of the triangles stands vertical."""
        return float(min(np.sin(self.b1), self.AB2 * np.sin(self.b2)))

    def degrees(self) -> tuple[float, float, float, float]:
        return tuple(float(x / DEG) for x in (self.a1, self.b1, self.a2, self.b2))


def make_design(kind: str, a1_deg: float, b1_deg: float, a2_deg: float | None = None,
                b2_deg: float | None = None, n: int = 2, name: str = "") -> Design:
    """A design from the angles of triangle 1; beta(2) from Eq. (36), (37) or (40) unless given."""
    a1, b1 = a1_deg * DEG, b1_deg * DEG
    if kind == "III":
        a2 = a1 if a2_deg is None else a2_deg * DEG
    else:
        a2 = np.pi / n - a1 if a2_deg is None else a2_deg * DEG
    if b2_deg is None:
        b2 = beta2_design_I(a1, b1, a2) if kind == "I" else beta2_design_II(a1, b1, a2)
    else:
        b2 = b2_deg * DEG
    return Design(kind, float(a1), float(b1), float(a2), float(b2), n, name)


def design_curve(d: Design, num: int = 200001):
    """w, V(w), Delta(w) of a design, both triangles lifted to the same height w of their shared vertex A."""
    w = np.linspace(0.0, d.w_end * (1.0 - 1e-12), num)
    m, s = d.counts
    V = m * (volume(d.a1, d.b1, w) + s * volume(d.a2, d.b2, w, d.AB2))
    D = m * (incompatibility(d.a1, d.b1, w) + incompatibility(d.a2, d.b2, w, d.AB2))
    return w, V, D


def arc_length(x, y):
    return np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(x), np.diff(y)))])


def features(w, V, D, w_c):
    """w_c, V_c, V_max, w at V_max, Delta_max (before w_c), w at Delta_max, and h (Eq. 4)."""
    ic = int(np.searchsorted(w, w_c))
    iV = int(np.argmax(V))
    iD = int(np.argmax(D[:ic + 1]))
    s = arc_length(V, D)
    h = s[iV] / s[ic]
    return dict(w_c=float(w_c), V_c=float(V[ic]), V_max=float(V[iV]), w_Vmax=float(w[iV]),
                D_max=float(D[iD]), w_Dmax=float(w[iD]), V_at_Dmax=float(V[iD]), h=float(h),
                log10_h=float(np.log10(h)))


def triangle_features(alpha, beta, num: int = 400001):
    w = np.linspace(0.0, np.sin(beta) * (1.0 - 1e-12), num)
    return features(w, volume(alpha, beta, w), incompatibility(alpha, beta, w), w_compatible(alpha, beta))


def design_features(d: Design, num: int = 200001):
    w, V, D = design_curve(d, num)
    return features(w, V, D, d.w_c)


def h_range_over_axis_ratio(w, V, D, w_c, ratios=np.logspace(-4, 4, 801)):
    """Smallest and largest h when the Delta axis is scaled against the V axis by any ratio."""
    ic, iV = int(np.searchsorted(w, w_c)), int(np.argmax(V))
    hs = []
    for r in ratios:
        s = arc_length(V, r * D)
        hs.append(s[iV] / s[ic])
    return float(min(hs)), float(max(hs))


def dV_dw_at_wc(d: Design, eps: float = 1e-7) -> float:
    """Slope of V(w) at w_c: positive means the expanded state comes before the largest volume."""
    m, s = d.counts
    def V(w):
        return m * (volume(d.a1, d.b1, w) + s * volume(d.a2, d.b2, w, d.AB2))
    return float((V(d.w_c + eps) - V(d.w_c - eps)) / (2 * eps))


def on_inflation_boundary(kind: str, a1_deg: float, n: int = 2, num: int = 600) -> Design | None:
    """The design with this alpha(1) whose expanded state is exactly at the largest volume (log h = 0)."""
    from scipy.optimize import brentq
    lo, hi = 45.0 - a1_deg / 2.0 + 1e-3, 90.0 - a1_deg - 1e-3

    def f(b1):
        d = make_design(kind, a1_deg, b1, n=n)
        if not (deployable(d.a2, d.b2) and d.w_c < d.w_end):
            return np.nan
        return dV_dw_at_wc(d)

    bs = np.linspace(lo, hi, num)
    vals = np.array([f(b) for b in bs])
    for j in range(num - 1):
        if np.isfinite(vals[j]) and np.isfinite(vals[j + 1]) and vals[j] > 0 >= vals[j + 1]:
            b1 = brentq(f, bs[j], bs[j + 1], xtol=1e-12)
            return make_design(kind, a1_deg, b1, n=n)
    return None


def random_designs(kind: str, count: int, seed: int = 0, n_values=(2, 3, 4, 5)):
    """Random geometries as in SI section 1: n in [2, 5] (Designs I, II), alpha in ]0, pi/n[ (]0, pi/2[ for
    Designs III), beta in [pi/4 - alpha/2, pi/2 - alpha]; kept if triangle 2 is deployable."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < count:
        n = int(rng.choice(n_values)) if kind != "III" else 2
        amax = np.pi / n if kind != "III" else np.pi / 2
        a1 = rng.uniform(0.0, amax)
        b1 = rng.uniform(np.pi / 4 - a1 / 2, np.pi / 2 - a1)
        d = make_design(kind, a1 / DEG, b1 / DEG, n=n)
        if deployable(d.a2, d.b2) and d.w_c < d.w_end and d.w_c > 1e-4:
            out.append(d)
    return out


# --- the designs of the paper ------------------------------------------------------------------------

def paper_designs() -> dict[str, Design]:
    """The designs built in the paper, as printed (beta(2) from the angle relation, not the rounded print)."""
    return {
        "I-A": make_design("I", 22.0, 35.0, 68.0, name="I-A"),
        "II-B": make_design("II", 43.6, 25.2, 46.4, name="II-B"),
        "III-C": make_design("III", 37.1, 30.0, name="III-C"),
    }


def boundary_designs() -> dict[str, Design]:
    """Designs on the inflation boundary log h = 0 next to the printed ones (SETUP.md, point 4)."""
    a = on_inflation_boundary("I", 22.0)
    b = on_inflation_boundary("II", 45.0)
    return {"I-A*": replace(a, name="I-A*"), "II-B*": replace(b, name="II-B*")}
