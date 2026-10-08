"""Code-leveled slant electron content and map-based receiver code biases."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from numbers import Integral
from typing import Any

import numpy as np
import xarray as xr

from ._obs import applied_corrections
from ._signals import (
    SignalPair,
    _frequencies,
    epoch_steps,
    phase_arcs,
    select_signals,
    signal_dataset,
    signal_values,
    validated_slip_masks,
)
from .dcb import BiasIndex
from .gpstime import _nominal_gpst, gpst_to_utc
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


def _aligned_array(
    data: xr.DataArray, result: xr.Dataset, label: str, units: str, *, static: bool = False
) -> np.ndarray:
    if not isinstance(data, xr.DataArray) or (
        data.dims not in (("time", "sv"), ("sv", "time")) and not (static and data.dims == ("sv",))
    ):
        dims = "sv or on time and sv" if static else "time and sv"
        raise ValueError(f"{label} must be a DataArray on {dims}")
    if data.attrs.get("units", units) != units:
        raise ValueError(f"{label} units must be {units}")
    for dim in data.dims:
        if dim not in data.coords or not np.array_equal(data[dim].values, result[dim].values):
            raise ValueError(f"{label} must match the {dim} coordinate")
    if "time" in data.dims:
        if "time_residual_ps" in data.coords or "time_residual_ps" in result.coords:
            zeros = np.zeros(data.sizes["time"], dtype=np.int16)
            actual = data.coords.get("time_residual_ps")
            expected = np.asarray(result.coords.get("time_residual_ps", zeros))
            if (actual is not None and actual.dims != ("time",)) or not np.array_equal(
                zeros if actual is None else actual.values, expected
            ):
                raise ValueError(f"{label} must match time_residual_ps")
        data = data.transpose("time", "sv")
    values = data.values
    if values.dtype.kind not in "iuf" or np.isinf(values).any():
        raise ValueError(f"{label} must contain finite values or NaN")
    return np.broadcast_to(
        np.asarray(values, dtype=float), (result.sizes["time"], result.sizes["sv"])
    )


def _aligned_dcb(
    data: xr.DataArray, result: xr.Dataset, codes: tuple[str, str] | None, label: str = "dcb_m"
) -> np.ndarray:
    values = _aligned_array(data, result, label, "m", static=True)
    for name in ("p1", "p2"):
        if name not in data.coords:
            if codes is None:
                raise ValueError("provide codes or identify the dcb_m pair with p1 and p2 along sv")
            continue
        target = result[name].values
        if data[name].dims != ("sv",) or np.any((target != "") & (data[name].values != target)):
            raise ValueError(f"{label} must match selected {name} observables")
    return values


def _guard_preapplied(obs: xr.Dataset, pairs: list[SignalPair], usable: np.ndarray) -> None:
    records = applied_corrections(obs.attrs["dcbs_applied"], "SYS / DCBS APPLIED")
    systems = {line[0] for line in records}
    for j, pair in enumerate(pairs):
        if pair.sv[:1] not in systems and not (records and pair.sv == "<single>"):
            continue
        if usable[:, j].any():
            raise ValueError(f"SYS / DCBS APPLIED already reports a code correction for {pair.sv}")


def _bias_times(obs: xr.Dataset, scale: str) -> np.ndarray:
    """Use nominal whole-second clock relations for bias interval selection."""
    times = obs.time.values
    if times.dtype.kind != "M":
        raise ValueError("indexed biases require datetime64 observation times")
    if not scale:
        return times
    # Bias-SINEX 1.00 section 4.6 permits UTC, TAI or a GNSS system flag.
    gpst = _nominal_gpst(times, obs.attrs.get("time_system"))
    if scale in ("UTC", "GLO", "R"):
        return np.asarray(gpst_to_utc(gpst, leap_second="nat"))
    if scale in ("G", "GPS", "GPST", "E", "GAL", "J", "QZS", "I", "IRN", "S"):
        return gpst
    if scale not in ("C", "BDT", "TAI"):
        raise ValueError(f"unsupported bias time system {scale!r}")
    # RINEX 4.02 section 4.1, BIPM Time Annual Report 2020 page 48.
    delta = 19 if scale == "TAI" else -14
    shifted = gpst + np.timedelta64(delta, "s")
    if np.isnat(shifted).any() or np.any(shifted < gpst if delta > 0 else shifted > gpst):
        raise ValueError("bias times outside datetime64[ns] range")
    return shifted


def _indexed_dcb(
    obs: xr.Dataset, pairs: list[SignalPair], index: BiasIndex, station: str | None
) -> np.ndarray:
    """Require each requested DSB. A missing station argument means satellite only."""
    times = _bias_times(obs, index.time_system)
    out = np.full((times.size, len(pairs)), np.nan, order="F")
    receivers: dict[tuple[str, str, str], np.ndarray] = {}
    for j, pair in enumerate(pairs):
        if not pair.p1 or not pair.p2:
            continue
        if not re.fullmatch("[A-Z][0-9]{2}", pair.sv):
            raise ValueError("indexed biases require satellite PRNs")
        sat = index.values(times, prn=pair.sv, obs1=pair.p1, obs2=pair.p2)
        if station is None:
            out[:, j] = sat
            continue
        if not np.isfinite(sat).any():
            continue
        rx = index.values(times, prn=pair.sv, station=station, obs1=pair.p1, obs2=pair.p2)
        # Some products report a separate receiver bias for each satellite.
        # Use the station/constellation estimate only where that is absent.
        missing = np.isnan(rx)
        if missing.any():
            system = pair.sv[0]
            key = (system, pair.p1, pair.p2)
            if key not in receivers:
                receivers[key] = index.values(
                    times, system=system, station=station, obs1=pair.p1, obs2=pair.p2
                )
            rx[missing] = receivers[key][missing]
        out[:, j] = sat + rx
    return out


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
    biases: BiasIndex | Iterable[dict[str, Any]] | None = None,
    station: str | None = None,
    dcb_m: xr.DataArray | None = None,
    min_samples: int = 3,
    max_gap_s: float | None = None,
    slip_masks: Mapping[str, np.ndarray | xr.DataArray] | None = None,
    reject_half_cycle: bool = True,
) -> xr.Dataset:
    """Estimate slant TEC by leveling carrier phase to code within each arc.

    This is an offline, first-order estimate. Without both satellite and
    receiver bias corrections it includes an unknown offset for each link.
    Supplying a correction for observations already marked with
    ``SYS / DCBS APPLIED`` raises ValueError. The header identifies the
    corrected constellation and cannot disambiguate individual signals.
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
    biases : BiasIndex or iterable of records, optional
        Signed DSBs from ``read_ionex_dcb`` or Bias-SINEX. Use ``codes`` to
        select the exact ordered pair in both satellite and receiver records.
        A station/PRN bias takes priority over its station/constellation
        counterpart. Missing or mismatched biases yield NaN, including
        gaps in validity. No reversal or tracking-code substitution is made.
        Bias lookup uses nanosecond observation timestamps converted to
        the product's declared clock. Unlabelled observations assume GPS.
        Unlabelled bias products use observation clock labels unchanged.
    station : str, optional
        Explicit station identifier in the product. Required with ``biases``.
    dcb_m : xarray.DataArray, optional
        Signed satellite plus receiver bias of the first code minus the
        second, in metres. Supply matching sv or (time, sv) labels and
        either ``codes`` or ``p1(sv)``, ``p2(sv)`` coordinates. NaN marks
        missing calibration and breaks the arc. Mutually exclusive with
        ``biases``. Omit both for uncalibrated TEC.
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

    Examples
    --------
    Use the exact satellite and receiver codes declared by CODE for ALGO
    on day 200 of 2018. Verify that the observations are uncorrected.

    >>> import rinexpy as rp
    >>> rows = rp.read_ionex_dcb("CODG2000.18I.Z")  # doctest: +SKIP
    >>> data = rp.code_leveled_tec(obs, codes=("C1W", "C2W"), biases=rows, station="ALGO")  # doctest: +SKIP
    """
    if isinstance(min_samples, bool) or not isinstance(min_samples, Integral) or min_samples < 1:
        raise ValueError("min_samples must be a positive integer")
    if biases is not None:
        if dcb_m is not None:
            raise ValueError("provide only one of biases and dcb_m")
        if not isinstance(station, str) or not station.strip():
            raise ValueError("biases require an explicit station identifier")
    elif station is not None:
        raise ValueError("station requires biases")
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
    correction = None
    if biases is not None and station is not None:
        index = biases if isinstance(biases, BiasIndex) else BiasIndex(biases)
        correction = _indexed_dcb(obs, pairs, index, station.strip().upper())
        result.attrs.update(
            bias_station=station.strip().upper(), bias_time_system=index.time_system
        )
    elif dcb_m is not None:
        correction = _aligned_dcb(dcb_m, result, codes)
    if correction is not None:
        if "dcbs_applied" in obs.attrs:
            _guard_preapplied(obs, pairs, arcs.valid & np.isfinite(code) & np.isfinite(correction))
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
    mode = "DSB" if biases is not None else "dcb_m" if dcb_m is not None else "none"
    result.attrs.update(min_samples=int(min_samples), bias_correction=mode)
    return result


def estimate_receiver_dcb(
    obs: xr.Dataset,
    reference_stec: xr.DataArray,
    *,
    codes: tuple[str, str],
    biases: BiasIndex | Iterable[dict[str, Any]] | None = None,
    satellite_dcb_m: xr.DataArray | None = None,
    min_samples: int = 30,
    min_satellites: int = 3,
) -> xr.Dataset:
    """Estimate one receiver's differential code bias from external slant TEC.

    Use one stable hardware interval, one constellation, and two uncorrected
    pseudoranges in metres on distinct fixed frequencies. A single receiver
    estimate across GLONASS FDMA channels is unsupported. No phases are needed.

    Parameters
    ----------
    obs : xarray.Dataset
        RINEX code observations with increasing time and unique PRNs.
    reference_stec : xarray.DataArray
        External slant TEC in TECU with matching time and sv coordinates.
        For a global map, sample VTEC at each pierce point and multiply by
        the product's mapping factor. Use NaN to exclude low elevations,
        poor observations, or missing reference values.
    codes : tuple of str
        Ordered pair of code names, for example ``("C1W", "C2W")``.
    biases : BiasIndex or iterable of records, optional
        Use only exact satellite DSBs for the supplied pair. Receiver
        records are ignored. Clock alignment follows :func:`code_leveled_tec`.
    satellite_dcb_m : xarray.DataArray, optional
        Alternative signed satellite-only DCB in metres on sv or
        (time, sv). Supply exactly one of this argument and ``biases``.
    min_samples : int, default 30
        Minimum valid observations for a satellite to participate.
    min_satellites : int, default 3
        Minimum number of qualifying satellites for a receiver estimate.

    Returns
    -------
    xarray.Dataset
        Signed ``receiver_dcb_m`` and ``receiver_dcb_ns``, or NaN with too
        few satellites. For each PRN, ``receiver_by_sv_m`` is its receiver
        estimate, ``residual_std_m`` is sample scatter around that mean,
        ``n_samples`` counts matched epochs and ``eligible`` marks qualifying
        satellites. ``satellite_scatter_m`` is the sample standard deviation
        across qualifying estimates. Neither scatter is a formal uncertainty.

    Notes
    -----
    Following Montenbruck et al. (2014), equations 6-8, average
    P1 - P2 + 40.3e16 * (1/f2² - 1/f1²) * STEC - satellite_DCB per PRN.
    Here satellite biases are known. Give each qualifying PRN equal weight
    in the final mean. Map error, receiver changes, multipath and outliers
    can bias this estimate. Check the per-satellite diagnostics.

    https://elib.dlr.de/87753/1/IONITM_14A55.pdf#page=4
    """
    for name, value in (("min_samples", min_samples), ("min_satellites", min_satellites)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if (biases is None) == (satellite_dcb_m is None):
        raise ValueError("provide exactly one of biases and satellite_dcb_m")
    obs, _ = _code_selection(obs, codes, None)
    epoch_steps(obs)
    if "sv" not in obs.coords or obs.sv.dims != ("sv",):
        raise ValueError("receiver DCB estimation requires an sv axis with PRNs")
    svs = obs.sv.values.astype(str).tolist()
    if len(set(svs)) != len(svs) or not all(re.fullmatch("[A-Z][0-9]{2}", sv) for sv in svs):
        raise ValueError("receiver DCB estimation requires unique satellite PRNs")
    if len({sv[0] for sv in svs}) != 1:
        raise ValueError("estimate receiver DCB for a single constellation at a time")
    system = svs[0][0]
    freq = _frequencies(system, float(obs.attrs.get("version", 3)), None)
    f1, f2 = freq.get(codes[0][1]), freq.get(codes[1][1])
    if f1 is None or f2 is None or f1 == f2:
        raise ValueError("receiver DCB estimation requires two distinct fixed frequencies")
    for code in codes:
        if system not in obs[code].attrs.get("systems", system):
            raise ValueError(f"{code} is not declared for {system}")
    reference = _aligned_array(reference_stec, obs, "reference_stec", "TECU")
    pairs = [SignalPair(sv, p1=codes[0], p2=codes[1]) for sv in svs]
    if satellite_dcb_m is not None:
        layout = signal_dataset(obs, pairs, include_code=True)
        sat = _aligned_dcb(satellite_dcb_m, layout, codes, "satellite_dcb_m")
    else:
        assert biases is not None
        index = biases if isinstance(biases, BiasIndex) else BiasIndex(biases)
        sat = _indexed_dcb(obs, pairs, index, station=None)

    values = signal_values(obs, pairs, "p1")
    values -= signal_values(obs, pairs, "p2")
    values += (_IONO * (1 / f2**2 - 1 / f1**2)) * reference
    values -= sat
    valid = np.isfinite(values)
    if "dcbs_applied" in obs.attrs:
        _guard_preapplied(obs, pairs, valid)
    count = valid.sum(axis=0)
    means = np.full(len(svs), np.nan)
    np.divide(values.sum(axis=0, where=valid), count, out=means, where=count > 0)
    values -= means
    np.square(values, out=values)
    variance = np.full(len(svs), np.nan)
    np.divide(values.sum(axis=0, where=valid), count - 1, out=variance, where=count > 1)
    eligible = count >= min_samples
    selected = means[eligible]
    estimate = float(selected.mean()) if selected.size >= min_satellites else np.nan
    scatter = float(selected.std(ddof=1)) if selected.size >= 2 else np.nan
    result = xr.Dataset(coords={"sv": obs.sv.variable})
    result["receiver_dcb_m"] = ((), estimate, {"units": "m"})
    result["receiver_dcb_ns"] = ((), estimate / (_C * 1e-9), {"units": "ns"})
    result["satellite_scatter_m"] = ((), scatter, {"units": "m"})
    result["receiver_by_sv_m"] = ("sv", means, {"units": "m"})
    result["residual_std_m"] = ("sv", np.sqrt(variance), {"units": "m"})
    result["n_samples"] = ("sv", count)
    result["eligible"] = ("sv", eligible)
    result.attrs.update(
        system=system,
        obs1=codes[0],
        obs2=codes[1],
        f1_hz=f1,
        f2_hz=f2,
        min_samples=int(min_samples),
        min_satellites=int(min_satellites),
    )
    for key in ("marker_name", "marker_number", "filename"):
        if key in obs.attrs:
            result.attrs[key] = obs.attrs[key]
    return result
