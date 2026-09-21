"""Dual-frequency slant electron content using carrier-to-code leveling."""

from __future__ import annotations

import re
from collections.abc import Mapping
from numbers import Integral

import numpy as np
import xarray as xr

from ._signals import (
    phase_arcs,
    select_signals,
    signal_dataset,
    signal_values,
    validated_slip_masks,
)
from .ionosphere import _C, _IONO


def _code_selection(
    obs: xr.Dataset, codes: tuple[str, str], bands: tuple[int, int] | None
) -> tuple[xr.Dataset, tuple[int, int]]:
    if (
        not isinstance(codes, tuple)
        or len(codes) != 2
        or any(
            not isinstance(name, str) or not re.fullmatch("C[1-9][A-Z]?|P[12]", name)
            for name in codes
        )
        or codes[0][1] == codes[1][1]
    ):
        raise ValueError("codes must be two RINEX pseudoranges on distinct bands")
    if any(name not in obs.data_vars for name in codes):
        raise ValueError(f"observations lack a requested pseudorange in {codes}")
    order = (int(codes[0][1]), int(codes[1][1]))
    if bands is not None and bands != order:
        raise ValueError("codes and bands must use the same band order")
    other = [
        key
        for key in obs.data_vars
        if isinstance(key, str) and key.startswith(("C", "P")) and key not in codes
    ]
    return obs.drop_vars(other), order if bands is None else bands


def _aligned_dcb(
    data: xr.DataArray, result: xr.Dataset, codes: tuple[str, str] | None
) -> np.ndarray:
    if not isinstance(data, xr.DataArray) or data.dims not in (
        ("sv",),
        ("time", "sv"),
        ("sv", "time"),
    ):
        raise ValueError("dcb_m must be a DataArray on sv or on time and sv")
    if data.attrs.get("units", "m") != "m":
        raise ValueError("dcb_m units must be m")
    for dim in data.dims:
        if dim not in data.coords or not np.array_equal(data[dim].values, result[dim].values):
            raise ValueError(f"dcb_m must match the {dim} coordinate")
    if "time" in data.dims:
        if "time_residual_ps" in data.coords or "time_residual_ps" in result.coords:
            zeros = np.zeros(data.sizes["time"], dtype=np.int16)
            actual = data.coords.get("time_residual_ps")
            expected = np.asarray(result.coords.get("time_residual_ps", zeros))
            if (actual is not None and actual.dims != ("time",)) or not np.array_equal(
                zeros if actual is None else actual.values, expected
            ):
                raise ValueError("dcb_m must match time_residual_ps")
        data = data.transpose("time", "sv")
    for name in ("p1", "p2"):
        if name not in data.coords:
            if codes is None:
                raise ValueError("provide codes or identify the dcb_m pair with p1 and p2 along sv")
            continue
        target = result[name].values
        if data[name].dims != ("sv",) or np.any((target != "") & (data[name].values != target)):
            raise ValueError(f"dcb_m must match selected {name} observables")
    if data.dtype.kind not in "iuf" or np.isinf(data.values).any():
        raise ValueError("dcb_m must contain finite values or NaN")
    return np.broadcast_to(
        np.asarray(data.values, dtype=float), (result.sizes["time"], result.sizes["sv"])
    )


def _level(
    first: np.ndarray,
    second: np.ndarray,
    code: np.ndarray,
    valid: np.ndarray,
    start: np.ndarray,
    counts: np.ndarray,
    f1: float,
    f2: float,
    minimum: int,
) -> None:
    """Overwrite one SV's first phase and code difference with TEC in TECU."""
    coefficient = _IONO * (1 / f2**2 - 1 / f1**2)
    code[~valid] = np.nan
    code /= coefficient
    idx = np.flatnonzero(valid)
    if not idx.size:
        first[:] = np.nan
        return
    # Reference cycles to the arc's first epoch before scaling to metres.
    # This removes the ambiguity and avoids averaging large carrier offsets.
    starts = start[idx]
    arc = np.cumsum(starts) - 1
    anchors = idx[starts]
    base = anchors[arc]
    relative = (
        (first[idx] - first[base]) * (_C / f1) - (second[idx] - second[base]) * (_C / f2)
    ) / coefficient
    error = code[idx] - relative
    usable = np.isfinite(error)
    groups = arc[usable]
    samples = np.bincount(groups, minlength=anchors.size)
    sums = np.bincount(groups, weights=error[usable], minlength=anchors.size)
    level = np.full(anchors.size, np.nan)
    np.divide(sums, samples, out=level, where=samples >= minimum)
    counts[idx] = samples[arc]
    first[:] = np.nan
    first[idx] = relative + level[arc]


def code_leveled_tec(
    obs: xr.Dataset,
    *,
    nav: xr.Dataset | None = None,
    bands: tuple[int, int] | None = None,
    codes: tuple[str, str] | None = None,
    dcb_m: xr.DataArray | None = None,
    min_samples: int = 3,
    max_gap_s: float | None = None,
    slip_masks: Mapping[str, np.ndarray | xr.DataArray] | None = None,
    reject_half_cycle: bool = True,
) -> xr.Dataset:
    """Estimate slant TEC by leveling carrier phase to code within each arc.

    This is an offline, first-order estimate. Without both satellite and
    receiver bias corrections it includes an unknown offset for each link.
    Multipath, unflagged cycle slips and phase wind-up can affect the result.
    No elevation screening or outlier rejection is applied.

    Parameters
    ----------
    obs : xarray.Dataset
        Pseudorange in metres and phase in cycles, at increasing epochs.
        Load with ``useindicators=True`` to honor loss of lock and half cycles.
    nav : xarray.Dataset, optional
        Supply missing GLONASS frequency channels from navigation messages.
    bands : tuple of int, optional
        Ordered RINEX bands. By default choose the code and phase pair
        with the most simultaneous usable observations per satellite.
    codes : tuple of str, optional
        Require two specific pseudoranges such as ``("C1W", "C2W")``.
        Their order defines the band order. Phases on the same frequencies
        may have different tracking codes.
    dcb_m : xarray.DataArray, optional
        Signed satellite plus receiver bias of the first code minus the
        second, in metres. Supply matching sv or (time, sv) labels and
        either ``codes`` or ``p1(sv)``, ``p2(sv)`` coordinates. NaN marks
        missing calibration and breaks the arc. Omit for uncalibrated TEC.
    min_samples : int, default 3
        Minimum simultaneous code and phase samples for a level. Phase
        tracking may continue through gaps in the pseudoranges.
    max_gap_s : float, optional
        Restart arcs after longer gaps. Defaults to 1.5 times the median
        time step. Missing phase, loss of lock and power events also reset.
    slip_masks : mapping, optional
        Additional arc starts keyed by satellite, one Boolean per input
        epoch. Use masks for the selected signals.
    reject_half_cycle : bool, default True
        Exclude RINEX 3/4 phase samples with possible half-cycle ambiguity.

    Returns
    -------
    xarray.Dataset
        ``stec`` and instantaneous ``code_tec`` in TECU, arc-wide ``n_samples``
        and ``arc_start`` on (time, sv). Missing and short arcs yield NaN
        for ``stec``. Coordinates identify the chosen codes, phases and
        frequencies. A supplied correction is retained as ``dcb_m``.

    Notes
    -----
    Let P = P2 - P1 + DCB and L = L1 - L2 in metres. The leveled TEC
    is (L + mean_arc(P - L)) / (40.3e16 * (1/f2² - 1/f1²)) for Hz
    frequencies. See equations 3-6 in https://doi.org/10.1186/s40645-022-00533-z
    and the bias sign convention in IONEX 1.0 Appendix B.
    """
    if isinstance(min_samples, bool) or not isinstance(min_samples, Integral) or min_samples < 1:
        raise ValueError("min_samples must be a positive integer")
    if codes is not None:
        obs, bands = _code_selection(obs, codes, bands)
    masks = validated_slip_masks(obs, slip_masks)
    pairs = select_signals(
        obs, nav=nav, bands=bands, require_code=True, reject_half_cycle=reject_half_cycle
    )
    if len({p.sv for p in pairs}) != len(pairs):
        raise ValueError("TEC observations require unique satellite labels")
    first, second = (signal_values(obs, pairs, role) for role in ("l1", "l2"))
    arcs = phase_arcs(
        obs, pairs, max_gap_s=max_gap_s, reject_half_cycle=reject_half_cycle, phases=(first, second)
    )
    result = signal_dataset(obs, pairs, include_code=True)
    code = signal_values(obs, pairs, "p2")
    code -= signal_values(obs, pairs, "p1")
    dims = ("time", "sv")
    if dcb_m is not None:
        correction = _aligned_dcb(dcb_m, result, codes)
        code += correction
        arcs.valid[:] &= np.isfinite(correction)
        arcs.start[:] &= arcs.valid
        arcs.start[1:] |= arcs.valid[1:] & ~arcs.valid[:-1]
        result["dcb_m"] = (dims, correction, {"units": "m"})
    counts = np.zeros(first.shape, dtype=np.int64, order="F")
    for j, pair in enumerate(pairs):
        if pair.f1_hz is None or pair.f2_hz is None:
            continue
        if pair.sv in masks:
            arcs.start[:, j] |= masks[pair.sv] & arcs.valid[:, j]
        _level(
            first[:, j],
            second[:, j],
            code[:, j],
            arcs.valid[:, j],
            arcs.start[:, j],
            counts[:, j],
            pair.f1_hz,
            pair.f2_hz,
            min_samples,
        )
    result["stec"] = (dims, first, {"units": "TECU", "long_name": "Code-leveled slant TEC"})
    result["code_tec"] = (dims, code, {"units": "TECU", "long_name": "Code slant TEC"})
    result["n_samples"] = (dims, counts)
    result["arc_start"] = (dims, arcs.start)
    result.attrs.update(
        min_samples=int(min_samples), bias_correction="none" if dcb_m is None else "dcb_m"
    )
    return result
