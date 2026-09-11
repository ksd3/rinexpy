"""Harmonic synthesis for the expanded ocean-loading model.

The optional pyhardisp package supplies the Cartwright-Tayler-Edden
potential heights and Doodson numbers only. A real interpolation matrix
maps complex station responses at the 11 measured frequencies to all 342
lines. The same matrix applies to every station and component on a day.

References
----------
IERS Conventions 2010, chapters 5 (Eq. 5.43, Delaunay arguments) and 7
(ocean loading and the admittance convention). See
https://iers-conventions.obspm.fr/chapter7.php for the HARDISP reference.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .tides import _tidal_time_arguments

# Coefficients in arcseconds of the five IAU 2000 fundamental arguments,
# in order of increasing powers of Julian centuries of terrestrial time.
_DELAUNAY = np.array(
    [
        [485868.249036, 1717915923.2178, 31.8792, 0.051635, -0.00024470],
        [1287104.79305, 129596581.0481, -0.5532, 0.000136, -0.00001149],
        [335779.526232, 1739527262.8478, -12.7512, -0.001037, 0.00000417],
        [1072260.70369, 1602961601.2090, -6.3706, 0.006593, -0.00003169],
        [450160.398036, -6962890.5431, 7.4722, 0.007702, -0.00005939],
    ]
)
_DERIVATIVE = _DELAUNAY[:, 1:] * np.arange(1, 5)
# The conventional BLQ order, encoded as multipliers of the six Doodson
# variables (lunar time, S, H, P, negative node and solar perigee).
_MAIN = (
    (2, 0, 0, 0, 0, 0),
    (2, 2, -2, 0, 0, 0),
    (2, -1, 0, 1, 0, 0),
    (2, 2, 0, 0, 0, 0),
    (1, 1, 0, 0, 0, 0),
    (1, -1, 0, 0, 0, 0),
    (1, 1, -2, 0, 0, 0),
    (1, -2, 0, 1, 0, 0),
    (0, 2, 0, 0, 0, 0),
    (0, 1, 0, -1, 0, 0),
    (0, 0, 2, 0, 0, 0),
)
_NS_DAY = 86_400_000_000_000


@lru_cache(maxsize=1)
def _catalogue() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Find the main tides by identifier, independent of catalogue ordering."""
    try:
        from pyhardisp.core import IDD, TAMP
    except ImportError as exc:
        raise ImportError(
            "342 constituents require the ocean extra. Run uv sync --extra ocean."
        ) from exc
    numbers = np.asarray(IDD, dtype=int)
    heights = np.asarray(TAMP, dtype=float)
    if numbers.shape != (342, 6) or heights.shape != (342,) or not np.isfinite(heights).all():
        raise ValueError("unexpected tide catalogue in pyhardisp")
    lookup = {tuple(row): i for i, row in enumerate(numbers)}
    if len(lookup) != len(numbers) or not all(key in lookup for key in _MAIN):
        raise ValueError("missing or duplicated tide in pyhardisp catalogue")
    main = np.asarray([lookup[key] for key in _MAIN])
    if not heights[main].all() or not np.isin(numbers[:, 0], [0, 1, 2]).all():
        raise ValueError("invalid tidal potential catalogue")
    return numbers, heights, main


def _arguments(day: int) -> tuple[np.ndarray, np.ndarray]:
    """Doodson phases at UTC midnight and instantaneous rates in cycles/day."""
    t, _ = _tidal_time_arguments(np.datetime64(day, "D"))
    # Differentiate the same polynomial used for phases. Represent both
    # in turns to combine mean lunar time with the astronomical angles.
    phase = np.polynomial.polynomial.polyval(t, _DELAUNAY.T) / 1296000
    rate = np.polynomial.polynomial.polyval(t, _DERIVATIVE.T) / (1296000 * 36525)
    moon, sun, latitude, elongation, node = np.column_stack([phase, rate])
    s = latitude + node
    h = s - elongation
    tau = [0, 1] - elongation
    elements = np.array([tau, s, h, s - moon, -node, h - sun])
    return elements[:, 0] % 1.0, elements[:, 1]


def _spline_weights(nodes: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Map each of three or four main admittances to every nearby frequency.

    Outside each band the endpoint response is held constant. The three
    long-period samples use straight lines. Four-point bands use a cubic
    spline clamped to the slopes of the two endpoint parabolas.
    """
    n = nodes.size
    x = np.clip(query, nodes[0], nodes[-1])
    left = (np.searchsorted(nodes, x) - 1).clip(0, n - 2)
    gap = np.diff(nodes)
    frac = ((x - nodes[left]) / gap[left])[:, None]
    eye = np.eye(n)
    weights = (1 - frac) * eye[left] + frac * eye[left + 1]
    if n == 3:
        return weights

    # Solve for all basis functions at once. The two outer conditions
    # equate the endpoint derivatives to quadratic extrapolations of
    # the neighbouring secant slopes.
    secants = np.diff(eye, axis=0) / gap[:, None]
    slopes = np.diff(secants, axis=0)
    rhs = np.vstack(
        [
            slopes[0] * (gap[0] / (gap[0] + gap[1])),
            slopes,
            slopes[-1] * (gap[-1] / (gap[-1] + gap[-2])),
        ]
    )
    diag = 2 * (np.r_[0, gap] + np.r_[gap, 0])
    tri = np.diag(diag) + np.diag(gap, -1) + np.diag(gap, 1)
    curvature = np.linalg.solve(tri, rhs)
    a, b = 1 - frac, frac
    weights += gap[left, None] ** 2 * (
        (a**3 - a) * curvature[left] + (b**3 - b) * curvature[left + 1]
    )
    return weights


@lru_cache(maxsize=8)
def _spectrum(day: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Angles, angular rates and a station-independent admittance matrix."""
    numbers, heights, main = _catalogue()
    angle, rate = _arguments(day)
    frequencies = numbers @ rate
    order = numbers[:, 0]
    # The signed potential heights are relative to a phase shifted by a
    # half-turn for long-period waves and a quarter-turn for daily waves.
    phases = (numbers @ angle + (2 - order) * 0.25) * (2 * np.pi)
    projection = np.zeros((len(heights), len(main)))
    for band in range(3):
        rows = np.flatnonzero(order == band)
        columns = np.flatnonzero(order[main] == band)
        columns = columns[np.argsort(frequencies[main[columns]])]
        knots = frequencies[main[columns]]
        projection[np.ix_(rows, columns)] = _spline_weights(knots, frequencies[rows])
    projection *= heights[:, None] / np.abs(heights[main])
    return phases, frequencies * (2 * np.pi), projection


def expanded_loading(ns: np.ndarray, cosine: np.ndarray, sine: np.ndarray) -> np.ndarray:
    """Evaluate the 342-line model on arbitrary, possibly unsorted UTC times."""
    _catalogue()
    days, ticks = np.divmod(ns.ravel(), _NS_DAY)
    if np.any(days < 3657):  # start of the GPS era, 1980-01-06 UTC
        raise ValueError("expanded ocean loading requires valid UTC dates from 1980-01-06")
    output = np.empty((ns.size, 3))
    for day in np.unique(days):
        selected = np.flatnonzero(days == day)
        phase, rate, weights = _spectrum(int(day))
        c, s = weights @ cosine, weights @ sine
        for start in range(0, len(selected), 512):
            indices = selected[start : start + 512]
            theta = phase + (ticks[indices, None] / _NS_DAY) * rate
            output[indices] = np.cos(theta) @ c + np.sin(theta) @ s
    return output.reshape((*ns.shape, 3))
