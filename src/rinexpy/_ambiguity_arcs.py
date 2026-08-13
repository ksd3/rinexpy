"""Track carrier-phase arcs and eliminate completed ambiguity states."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import xarray as xr
from numpy.typing import ArrayLike


@dataclass(frozen=True, slots=True)
class AmbiguityArcs:
    """Contiguous arc IDs in satellite order, then first-observation order."""

    ids: np.ndarray
    sv_index: np.ndarray
    start: np.ndarray
    stop: np.ndarray
    last: np.ndarray


def phase_segments(
    has_phase: np.ndarray,
    pr_if,
    slip_mask: ArrayLike | None,
    split_on_gaps: bool,
) -> AmbiguityArcs | None:
    """Assign one ID to all usable phase measurements on the same arc."""
    if not isinstance(split_on_gaps, (bool, np.bool_)):
        raise ValueError("split_on_gaps must be Boolean")
    if slip_mask is None and not split_on_gaps:
        return None
    if slip_mask is not None:
        flags = np.asarray(slip_mask)
        if flags.shape != has_phase.shape or flags.dtype.kind != "b" or np.ma.is_masked(slip_mask):
            raise ValueError("slip_mask must be a Boolean array matching pr_if shape")
        if isinstance(slip_mask, xr.DataArray):
            if tuple(slip_mask.dims) != ("time", "sv"):
                raise ValueError("labelled slip_mask must have dimensions (time, sv)")
            if isinstance(pr_if, xr.DataArray):
                if pr_if.dims != slip_mask.dims:
                    raise ValueError("slip_mask dimensions must match pr_if")
                for label in ("time", "sv", "time_residual_ps"):
                    if label not in pr_if.coords and label not in slip_mask.coords:
                        continue
                    default = np.zeros(flags.shape[0]) if label == "time_residual_ps" else None
                    left = pr_if.coords.get(label, default)
                    right = slip_mask.coords.get(label, default)
                    if left is None or right is None or not np.array_equal(left, right):
                        raise ValueError(f"slip_mask must match pr_if coordinate {label}")
    else:
        flags = None

    ids = np.full(has_phase.shape, -1, dtype=np.int32)
    last = np.full(has_phase.shape[1], -1, dtype=np.intp)
    satellites: list[int] = []
    starts: list[int] = []
    stops: list[int] = []
    for j in np.flatnonzero(has_phase.any(axis=0)):
        epochs = np.flatnonzero(has_phase[:, j])
        new = np.zeros(epochs.size, dtype=bool)
        new[0] = True
        if flags is not None:
            # Comparing cumulative counts carries a flag on a blank row
            # forward to the next measurement without making empty arcs.
            marks = np.cumsum(flags[:, j])[epochs]
            new[1:] = marks[1:] != marks[:-1]
        if split_on_gaps:
            new[1:] |= np.diff(epochs) > 1
        ids[epochs, j] = len(starts) - 1 + np.cumsum(new)
        boundaries = np.flatnonzero(new)
        satellites.extend([int(j)] * len(boundaries))
        starts.extend(epochs[boundaries].tolist())
        stops.extend((epochs[boundaries[1:] - 1] + 1).tolist())
        stops.append(int(epochs[-1]) + 1)
        last[j] = len(starts) - 1

    return AmbiguityArcs(
        ids,
        np.asarray(satellites, dtype=np.intp),
        np.asarray(starts, dtype=np.intp),
        np.asarray(stops, dtype=np.intp),
        last,
    )


class ArcElimination:
    """Factor the ambiguity block without a dense arc-by-arc matrix.

    Two ambiguity columns can couple only through clocks of epochs
    shared by their tracks. In order of last observation, an arc's
    remaining neighbours therefore fit in one slot per satellite. The
    factor stores one such row per arc and reuses it for every nonlinear
    position iteration.
    """

    def __init__(
        self,
        arcs: AmbiguityArcs,
        tracked: np.ndarray,
        coupling: np.ndarray,
        inverse: np.ndarray,
        prior: np.ndarray,
    ) -> None:
        self.order = np.argsort(arcs.stop, kind="stable")
        self.slot = np.searchsorted(tracked, arcs.sv_index)
        self.factors = np.empty((len(self.order), tracked.size))
        self.pivots = np.empty(len(self.order))
        active = np.zeros((tracked.size, tracked.size))
        begin = 0
        diagonal = np.diag_indices(tracked.size)
        cutoff = 64 * np.finfo(float).eps * coupling.sum(axis=0).max()

        for arc in self.order:
            end = arcs.stop[arc]
            if end > begin:
                values = coupling[begin:end]
                active[diagonal] += values.sum(axis=0)
                active -= values.T @ (values * inverse[begin:end, None])
                begin = end

            i = self.slot[arc]
            pivot = active[i, i] + prior[arc]
            if not pivot > cutoff:
                raise RuntimeError("PPP static-batch phase arcs are rank deficient")
            self.pivots[arc] = pivot
            row = self.factors[arc]
            row[:] = active[i] / pivot
            row[i] = 0.0
            active -= np.outer(active[:, i], row)
            active[:, i] = 0.0
            active[i] = 0.0

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        """Apply the stored elimination and back-substitute all RHS columns."""
        answer = rhs.copy()
        active = np.zeros((self.factors.shape[1], rhs.shape[1]))
        for arc in self.order:
            i = self.slot[arc]
            answer[arc] += active[i]
            active -= self.factors[arc, :, None] * answer[arc]
            active[i] = 0.0
            answer[arc] /= self.pivots[arc]
        for arc in self.order[::-1]:
            answer[arc] -= self.factors[arc] @ active
            active[self.slot[arc]] = answer[arc]
        return answer
