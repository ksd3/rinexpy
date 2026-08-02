"""Code-based GPS positioning from RINEX observations and broadcasts."""

from __future__ import annotations

import re
from typing import Literal

import numpy as np
import xarray as xr

from .broadcast import BroadcastEphemeris
from .gpstime import _require_gps_time
from .positioning import iono_free_pseudorange

_C = 299_792_458.0
_Code = str | tuple[str, str] | None
_Selection = Literal["nearest", "available"]
_L1 = ("C1C", "C1", "C1W", "P1", "C1P", "C1Y", "C1M", "C1S", "C1L", "C1X")
_L2 = ("C2W", "P2", "C2P", "C2Y", "C2C", "C2", "C2L", "C2S", "C2X", "C2M", "C2D")


def _gps_ranges(
    obs: xr.Dataset, dual_frequency: bool, codes: _Code
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Choose one code or pair per satellite by jointly usable coverage."""
    first: tuple[str, ...]
    second: tuple[str, ...]
    if codes is None:
        first = ("C1W", "P1", "C1P", *_L1[:2], *_L1[5:]) if dual_frequency else _L1
        second = _L2
    elif isinstance(codes, str) and not dual_frequency and codes in _L1:
        first, second = (codes,), ()
    elif (
        dual_frequency
        and isinstance(codes, tuple)
        and len(codes) == 2
        and codes[0] in _L1
        and codes[1] in _L2
    ):
        first, second = (codes[0],), (codes[1],)
    else:
        raise ValueError("codes must specify one GPS L1 code or an L1/L2 pair in dual mode")

    arrays = {}
    for name in (*first, *(second if dual_frequency else ())):
        if name not in obs.data_vars:
            continue
        var = obs[name]
        if "G" not in var.attrs.get("systems", "G"):
            continue
        values = var.transpose("time", "sv").values.astype(float, copy=False)
        arrays[name] = values, np.isfinite(values) & (values > 0)
    left = [code for code in first if code in arrays]
    right = [code for code in second if code in arrays] if dual_frequency else [""]
    if not left or not right:
        raise ValueError("observation data lack the requested GPS pseudorange codes")
    shape = (obs.sizes["time"], obs.sizes["sv"])
    ranges = np.full(shape, np.nan)
    l1, l2 = (np.full(shape[1], "", dtype="U3") for _ in range(2))
    best = np.zeros(shape[1], dtype=np.int64)
    for a in left:
        x, valid1 = arrays[a]
        for b in right:
            mask = valid1 & arrays[b][1] if b else valid1
            count = np.count_nonzero(mask, axis=0)
            update = count > best
            if not update.any():
                continue
            best[update] = count[update]
            l1[update], l2[update] = a, b
            pr = x[:, update]
            if b:
                pr = iono_free_pseudorange(pr, arrays[b][0][:, update])
            ranges[:, update] = np.where(mask[:, update], pr, np.nan)
    return ranges, l1, l2


def gps_transmit_states(
    obs: xr.Dataset,
    nav: xr.Dataset,
    *,
    dual_frequency: bool = False,
    codes: _Code = None,
    max_age_s: float = 7200.0,
    selection: _Selection = "nearest",
) -> xr.Dataset:
    """Match GPS ranges to healthy LNAV states at each signal's emission.

    Parameters
    ----------
    obs:
        GPS or mixed observation dataset in GPS time. Code values are
        metres and zero or negative values are treated as missing.
    nav:
        RINEX 2/3/4 navigation dataset, dense or ``records=True``.
    dual_frequency:
        Combine L1 and L2 to remove the first-order ionospheric delay.
        This also cancels the broadcast group delay. It increases code noise.
    codes:
        A single L1 code such as ``"C1C"``, or an L1/L2 tuple such as
        ``("C1W", "C2W")`` in dual mode. By default use the code or pair
        with the most valid samples independently for each satellite.
    max_age_s, selection:
        Ephemeris age and lookup policy as in :meth:`BroadcastEphemeris.state`.
        Use ``selection="available"`` for causal message selection.

    Returns
    -------
    xarray.Dataset
        GPS columns with selected code labels, observed range, transmit
        time (GPST, rounded to ns), satellite ECEF position at transmission
        in metres, signal clock bias in seconds and clock-corrected range
        in metres. Missing products have NaN states and NaT times. For
        L1 the clock includes the broadcast group delay if available.
        Additional code-specific biases are not estimated. The coordinates
        have not yet been rotated to reception time.

    Notes
    -----
    See ESA Navipedia, "Emission Time Computation", equation 4. First
    estimate the satellite clock at the measured transmission timestamp,
    then re-evaluate it and the orbit at the corrected GPS time. All valid
    pairs are evaluated in batches, skipping empty satellite/epoch cells.
    """
    for product, source in (("OBS", obs), ("NAV", nav)):
        _require_gps_time(source.attrs.get("time_system"), product)
    if obs.time.dims != ("time",) or obs.sv.dims != ("sv",) or obs.time.dtype.kind != "M":
        raise ValueError("expected time and satellite axes in observation data")
    if not obs.get_index("sv").is_unique:
        raise ValueError("observations require unique satellite labels")
    gps = [i for i, sv in enumerate(obs.sv.values) if re.fullmatch(r"G\d{2}", str(sv))]
    if not gps:
        raise ValueError("observation data have no GPS satellites")
    source = obs.isel(sv=gps)
    times = source.time.values.astype("datetime64[ns]", copy=False)
    if np.isnat(times).any():
        raise ValueError("observation times must be valid")
    labels = source.sv.values.astype(str)
    ranges, l1, l2 = _gps_ranges(source, dual_frequency, codes)
    # A malformed multi-billion-metre value must never wrap a timestamp.
    rows, cols = np.nonzero(np.isfinite(ranges) & (ranges > 0) & (ranges < _C))
    residual = np.zeros(times.size)
    if "time_residual_ps" in source.coords:
        residual = source.time_residual_ps.values * 1e-3
    measured_ns = ranges[rows, cols] * (1e9 / _C) - residual[rows]
    epoch = times[rows]
    sv = labels[cols]
    index = BroadcastEphemeris(nav)
    tx = epoch - np.rint(measured_ns).astype("timedelta64[ns]")
    for iteration in range(2):
        state = index.state(sv, tx, max_age_s=max_age_s, selection=selection)
        bias = state["clock_bias_s"]
        if not dual_frequency:
            bias = bias - np.nan_to_num(state["tgd_s"], nan=0.0)
        if iteration == 0:
            valid = state["valid"] & np.isfinite(bias) & (np.abs(bias) < 1)
            delay = measured_ns + np.where(valid, bias, 0.0) * 1e9
            tx = epoch - np.rint(delay).astype("timedelta64[ns]")
    valid &= state["valid"] & np.isfinite(bias) & (np.abs(bias) < 1)
    where = rows[valid], cols[valid]
    xyz = np.full((*ranges.shape, 3), np.nan)
    xyz[where] = state["position_m"][valid]
    clocks, age, tgd = (np.full(ranges.shape, np.nan) for _ in range(3))
    clocks[where] = bias[valid]
    age[where] = state["age_s"][valid]
    tgd[where] = state["tgd_s"][valid]
    transmission = np.full(ranges.shape, np.datetime64("NaT", "ns"))
    transmission[where] = tx[valid]
    dims = ("time", "sv")
    coords = {"time": source.time, "sv": labels, "ECEF": ["x", "y", "z"], "code_l1": ("sv", l1)}
    if dual_frequency:
        coords["code_l2"] = ("sv", l2)
    return xr.Dataset(
        {
            "position": ((*dims, "ECEF"), xyz, {"units": "m"}),
            "transmit_time": (dims, transmission),
            "range_m": (dims, ranges, {"units": "m"}),
            "corrected_range_m": (dims, ranges + _C * clocks, {"units": "m"}),
            "clock_bias_s": (dims, clocks, {"units": "s"}),
            "age_s": (dims, age, {"units": "s"}),
            "tgd_s": (dims, tgd, {"units": "s"}),
            "valid": (dims, np.isfinite(clocks)),
        },
        coords=coords,
        attrs={
            "time_system": "GPS",
            "selection": selection,
            "combination": "L1/L2" if dual_frequency else "L1",
        },
    )
