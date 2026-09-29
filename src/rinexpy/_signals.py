"""Choose fixed phase and code signals for each observation satellite."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import xarray as xr

from .glonass import _slot_assignments, l1_frequency_hz, l2_frequency_hz

# RINEX 4.02 Tables 10-16, Hz. The insertion order breaks coverage ties.
# GLONASS G1/G2 need a separate frequency-channel assignment.
_FREQUENCIES = {
    "G": {"1": 1575.42e6, "2": 1227.60e6, "5": 1176.45e6},
    "R": {"3": 1202.025e6, "4": 1600.995e6, "6": 1248.06e6},
    "E": {"1": 1575.42e6, "5": 1176.45e6, "7": 1207.14e6, "8": 1191.795e6, "6": 1278.75e6},
    "C": {
        "1": 1575.42e6,
        "2": 1561.098e6,
        "5": 1176.45e6,
        "7": 1207.14e6,
        "6": 1268.52e6,
        "8": 1191.795e6,
    },
    "J": {"1": 1575.42e6, "2": 1227.60e6, "5": 1176.45e6, "6": 1278.75e6},
    "S": {"1": 1575.42e6, "5": 1176.45e6},
    "I": {"1": 1575.42e6, "5": 1176.45e6, "9": 2492.028e6},
}
_MEASUREMENT = re.compile(r"[LC][1-9][A-Z]?|P[12]")


@dataclass(frozen=True, slots=True)
class SignalPair:
    """One stable set of observation names for an SV, possibly incomplete."""

    sv: str
    l1: str | None = None
    l2: str | None = None
    p1: str | None = None
    p2: str | None = None
    f1_hz: float | None = None
    f2_hz: float | None = None


def _labels(obs: xr.Dataset) -> list[str]:
    if "sv" not in obs.dims:
        return [str(obs.sv.item()) if "sv" in obs.coords else "<single>"]
    if "sv" not in obs.coords or obs.sv.dims != ("sv",):
        raise ValueError("observations need satellite labels along the sv dimension")
    return obs.sv.values.astype(str, copy=False).tolist()


def validated_slip_masks(
    obs: xr.Dataset,
    slip_masks: Mapping[str, np.ndarray | xr.DataArray] | None,
    *,
    satellites: Sequence[str] | None = None,
) -> dict[str, np.ndarray]:
    """Check per-SV flags against the full input before subsetting epochs.

    Plain Boolean arrays follow input order. Labelled arrays must agree
    with the time coordinates, including any sub-nanosecond residuals.
    Reject unknown satellite names, but ignore masks for known satellites
    outside an optional selection. Arrays may share storage with callers.
    """
    if slip_masks is None:
        return {}
    if not isinstance(slip_masks, Mapping):
        raise ValueError("slip_masks must map satellite labels to Boolean arrays")
    labels = _labels(obs)
    known = set(labels)
    if len(known) != len(labels):
        raise ValueError("slip_masks require unique satellite labels")
    selected = known if satellites is None else set(satellites)
    result = {}
    for key, mask in slip_masks.items():
        # detect_slips keeps the historical <single> key for squeezed data.
        sv = labels[0] if key == "<single>" and "sv" not in obs.dims else key
        if sv not in known:
            raise ValueError(f"slip_masks for unknown satellite {key!r}")
        if sv not in selected:
            continue
        if sv in result:
            raise ValueError(f"slip_masks provided twice for {sv}")
        flags = np.asarray(mask)
        if flags.dtype.kind != "b" or flags.shape != (obs.sizes["time"],):
            raise ValueError(f"slip_masks for {sv} must provide one Boolean per input epoch")
        if isinstance(mask, xr.DataArray):
            if mask.dims != ("time",) or not np.array_equal(mask.time.values, obs.time.values):
                raise ValueError(f"slip_masks for {sv} must be aligned with observation times")
            if (
                "sv" in mask.coords
                and sv != "<single>"
                and (mask.sv.ndim != 0 or str(mask.sv.item()) != sv)
            ):
                raise ValueError(f"slip_masks for {sv} must match the satellite coordinate")
            if "time_residual_ps" in obs or "time_residual_ps" in mask.coords:
                zeros = np.zeros(len(flags), dtype=np.int16)
                original = np.asarray(obs.get("time_residual_ps", zeros))
                supplied = np.asarray(mask.coords.get("time_residual_ps", zeros))
                if not np.array_equal(original, supplied):
                    raise ValueError(f"slip_masks for {sv} must match time_residual_ps")
        result[sv] = flags
    return result


def _values(obs: xr.Dataset, name: str) -> np.ndarray:
    """View one measurement in (time, sv) order, including a squeezed SV."""
    variable = obs[name]
    if "sv" not in obs.dims and variable.dims == ("time",):
        return variable.values[:, None]
    if variable.dims == ("time", "sv"):
        return variable.values
    if variable.dims == ("sv", "time"):
        return variable.values.T
    raise ValueError(f"{name} must have time and sv dimensions")


def _coverage(
    obs: xr.Dataset,
    labels: list[str],
    bands: str | None,
    reject_half_cycle: bool,
    include_empty: bool,
) -> list[dict[str, int]]:
    """Encode valid epochs as bit sets, one per observed signal and satellite.

    Intersections and population counts then score all candidate pairs
    without allocating another time-length array for every combination.
    """
    masks: list[dict[str, int]] = [{} for _ in labels]
    all_columns = list(range(len(labels)))
    for name, variable in obs.data_vars.items():
        if not isinstance(name, str) or _MEASUREMENT.fullmatch(name) is None:
            continue
        if bands is not None and name[1] not in bands:
            continue
        systems = variable.attrs.get("systems")
        columns = all_columns
        if systems:
            columns = [j for j, sv in enumerate(labels) if sv == "<single>" or sv[:1] in systems]
        if not columns:
            continue
        # Gather only the declared systems, contiguous along time for
        # bit packing. A mixed file has many wholly empty columns.
        data = _values(obs, name)[:, columns].T
        # Pseudoranges must be positive. A carrier reference, by contrast,
        # can produce legitimately negative cycle counts.
        valid = np.isfinite(data) & ((data != 0) if name.startswith("L") else (data > 0))
        present = None
        if reject_half_cycle and name.startswith("L") and name + "lli" in obs:
            flags = _values(obs, name + "lli")[:, columns].T
            present = valid.any(axis=1)
            valid &= ~((flags == 2) | (flags == 3) | (flags == 6) | (flags == 7))
        packed = np.packbits(valid, axis=1, bitorder="little")
        for i, (j, row) in enumerate(zip(columns, packed, strict=True)):
            coverage = int.from_bytes(row, "little")
            # Retain a lone flagged phase so phase_arcs can explain its
            # exclusion even if there are no other available signals.
            if include_empty or coverage or (present is not None and present[i]):
                masks[j][name] = coverage
    return masks


def _frequencies(system: str, version: float, channel: int | None) -> dict[str, float]:
    bands = _FREQUENCIES.get(system, {})
    if system == "R" and channel is not None:
        return {"1": l1_frequency_hz(channel), "2": l2_frequency_hz(channel), **bands}
    if system == "C" and version == 3.02:
        # 3.02 used both 1I/Q/X and 2I/Q/X for the same B1 frequency.
        # RINEX 3.05 Table 19 explicitly requires reading both aliases.
        return {**bands, "1": bands["2"]}
    return bands


def _choose(
    sv: str,
    mask: dict[str, int],
    frequencies: dict[str, float],
    bands: str | None,
    require_code: bool,
    prefer_tec: bool,
    allow_partial: bool,
    prefer_multipath: bool,
) -> SignalPair:
    """Maximize simultaneous coverage, then prefer matching tracking codes."""
    order = bands or "".join(frequencies)
    rank = {band: i for i, band in enumerate(order)}
    phases = sorted(
        (name for name in mask if name.startswith("L")),
        key=lambda name: (rank.get(name[1], 10), name not in ("L1C", "L2W"), name),
    )
    codes = {
        phase: [name for name in mask if not name.startswith("L") and name[1] == phase[1]]
        for phase in phases
    }
    best = SignalPair(sv)
    best_score: tuple[float, ...] = ()
    min_steps = 0
    if prefer_tec:
        most_steps = 0
        for first, second in combinations(phases, 2):
            f1, f2 = frequencies.get(first[1]), frequencies.get(second[1])
            if f1 is not None and f2 is not None and f1 != f2:
                overlap = mask[first] & mask[second]
                most_steps = max(most_steps, (overlap & (overlap >> 1)).bit_count())
        min_steps = (4 * most_steps + 4) // 5
    for first, second in combinations(phases, 2):
        f1 = frequencies.get(first[1])
        f2 = frequencies.get(second[1])
        if f1 is None or f2 is None or f1 == f2:
            continue
        both = mask[first] & mask[second]
        if not both and not allow_partial:
            continue
        steps = (both & (both >> 1)).bit_count()
        if steps < min_steps:
            continue
        n = both.bit_count()
        if prefer_multipath:
            # A lone dual-phase sample cannot define a centered arc.
            neighbors = both & ((both << 1) | (both >> 1))
            if not neighbors:
                continue
        # At equal noise in meters the geometry-free TEC variance is
        # proportional to 1 / (1/f1² - 1/f2²)². GHz scaling only changes
        # the common factor in the score.
        weight = steps * ((1e9 / f1) ** 2 - (1e9 / f2) ** 2) ** 2 if prefer_tec else 0.0
        primary: Sequence[str | None] = codes[first] or (None,)
        secondary: Sequence[str | None] = codes[second] or (None,)
        for code1 in primary:
            for code2 in secondary:
                if require_code and not (code1 and code2):
                    continue
                coded = mask[code1] & mask[code2] if code1 and code2 else 0
                complete = both & coded
                if require_code and not complete and not (allow_partial and (both or coded)):
                    continue
                joint = complete.bit_count()
                consecutive = (complete & (complete >> 1)).bit_count()
                matched = int(code1 == "C" + first[1:]) + int(code2 == "C" + second[1:])
                score: tuple[float, ...]
                if prefer_multipath:
                    # A multipath combination requires only one code.
                    # Favor the most usable samples over both bands even
                    # if the two pseudoranges never overlap one another.
                    one = (neighbors & mask[code1]).bit_count() if code1 else 0
                    two = (neighbors & mask[code2]).bit_count() if code2 else 0
                    if not (one or two):
                        continue
                    # One sample on each code cannot determine an RMS.
                    available = (one if one >= 2 else 0) + (two if two >= 2 else 0)
                    score = (available, one + two, joint, steps, matched, n)
                elif require_code:
                    # Prioritize complete observations, then the epochs
                    # usable for at least one of the two filter updates.
                    coverage = (both | coded).bit_count() if allow_partial else 0
                    score = (joint, consecutive, coverage, matched, steps, n)
                else:
                    score = (weight, steps, n, consecutive, joint, matched)
                if score > best_score:
                    best = SignalPair(sv, first, second, code1, code2, f1, f2)
                    best_score = score

    if best.l1 is not None or require_code or prefer_multipath or not phases:
        return best
    # A single-frequency detector needs no wavelength. This also allows
    # GLONASS phase-only checks in the absence of an assigned channel.
    phase = max(phases, key=lambda name: mask[name].bit_count())
    code = max(codes[phase], key=lambda name: (mask[phase] & mask[name]).bit_count(), default=None)
    return SignalPair(sv, l1=phase, p1=code, f1_hz=frequencies.get(phase[1]))


def select_signals(
    obs: xr.Dataset,
    *,
    nav: xr.Dataset | None = None,
    bands: tuple[int, int] | None = None,
    require_code: bool = False,
    prefer_tec: bool = False,
    reject_half_cycle: bool = True,
    allow_partial: bool = False,
    prefer_multipath: bool = False,
) -> list[SignalPair]:
    """Choose one signal pair per satellite in OBS order.

    By default maximize consecutive samples of two phases at distinct
    frequencies, then simultaneous code coverage. A missing second phase
    permits a single-phase fallback. Use ``bands=(1, 2), require_code=True``
    for GPS L1/L2 positioning, maximizing joint code and phase coverage
    and returning an empty pair for an SV with no usable quadruple.
    With ``allow_partial=True``, require all four variables to be declared
    but accept a usable pair of codes or phases on its own when no
    simultaneous quadruple is available for that satellite.

    Blank and zero observations and negative pseudoranges count as
    missing. By default, half-cycle flags in RINEX 3/4 exclude a sample
    when ranking phase coverage. Tracking codes stay fixed over the
    selected time range to avoid changes of bias.

    For ionospheric rates, ``prefer_tec=True`` ranks phase pairs by
    ``n_adjacent * (f1**-2 - f2**-2)**2`` under an equal, independent
    phase-noise assumption in meters. The 80% minimum relative coverage
    is a heuristic to avoid selecting a sparse signal with high TEC
    sensitivity. This option is independent of the positioning workflow.

    For code multipath, ``prefer_multipath=True`` maximizes the number of
    code samples on either band with simultaneous carriers, excluding
    isolated phase pairs. A single code is sufficient. Gaps and resets
    may further reduce the number of usable observations.
    """
    if "time" not in obs.dims:
        raise ValueError("observations require a time dimension")
    require_code = require_code or allow_partial
    if prefer_tec and require_code:
        raise ValueError("prefer_tec and require_code are mutually exclusive")
    if prefer_multipath and (require_code or prefer_tec):
        raise ValueError("prefer_multipath cannot be combined with require_code or prefer_tec")
    order = None
    if bands is not None:
        if (
            len(bands) != 2
            or bands[0] == bands[1]
            or any(
                isinstance(b, bool) or not isinstance(b, (int, np.integer)) or not 1 <= b <= 9
                for b in bands
            )
        ):
            raise ValueError("bands must be two distinct RINEX band numbers")
        order = f"{bands[0]}{bands[1]}"
    labels = _labels(obs)
    version = float(obs.attrs.get("version", 3))
    masks = _coverage(obs, labels, order, reject_half_cycle and version >= 3, allow_partial)
    glonass = [
        sv
        for sv, mask in zip(labels, masks)
        if sv.startswith("R") and any(name[:2] in ("L1", "L2") for name in mask)
    ]
    slots = _slot_assignments(obs, glonass, nav) if glonass else {}
    result = []
    for sv, mask in zip(labels, masks):
        system = sv[:1] if sv != "<single>" else "G"
        frequencies = _frequencies(system, version, slots.get(sv))
        result.append(
            _choose(
                sv,
                mask,
                frequencies,
                order,
                require_code,
                prefer_tec,
                allow_partial,
                prefer_multipath,
            )
        )
    return result


def signal_values(obs: xr.Dataset, pairs: Sequence[SignalPair], role: str) -> np.ndarray:
    """Gather ``l1/l2/p1/p2/l1lli/l2lli`` into a (time, sv) float array.

    Missing observations become NaN. Zero for an LLI is a valid flag.
    """
    if role not in ("l1", "l2", "p1", "p2", "l1lli", "l2lli"):
        raise ValueError(f"unknown signal role {role!r}")
    if [pair.sv for pair in pairs] != _labels(obs):
        raise ValueError("signal pairs must match the observation satellite order")
    groups: dict[str, list[int]] = {}
    for j, pair in enumerate(pairs):
        name = getattr(pair, role[:2])
        if name:
            name += role[2:]
            if name in obs:
                groups.setdefault(name, []).append(j)
    out = np.full((obs.sizes["time"], len(pairs)), np.nan, order="F")
    for name, columns in groups.items():
        data = _values(obs, name)
        for j in columns:
            out[:, j] = data[:, j]
    out[~np.isfinite(out)] = np.nan
    if role.startswith("p"):
        out[out <= 0] = np.nan
    elif not role.endswith("lli"):
        out[out == 0] = np.nan
    return out


def signal_dataset(
    obs: xr.Dataset, pairs: Sequence[SignalPair], *, include_code: bool = False
) -> xr.Dataset:
    """Build result coordinates for phase or code-and-phase diagnostics."""
    result = xr.Dataset(
        coords={"time": obs.time.variable, "sv": np.array([p.sv for p in pairs], dtype=str)}
    )
    for key in ("time_residual_ps", "epoch_flag", "receiver_clock_offset"):
        if key in obs and obs[key].dims == ("time",):
            result.coords[key] = obs[key].variable
    for key in ("l1", "l2", "p1", "p2") if include_code else ("l1", "l2"):
        result.coords[key] = ("sv", np.array([getattr(p, key) or "" for p in pairs], dtype=str))
    for key in ("f1_hz", "f2_hz"):
        freq = np.array([getattr(p, key) for p in pairs], dtype=float)
        result.coords[key] = ("sv", freq, {"units": "Hz"})
    for key in (
        "marker_name",
        "time_system",
        "interval",
        "filename",
        "dcbs_applied",
        "pcvs_applied",
    ):
        if key in obs.attrs:
            result.attrs[key] = obs.attrs[key]
    return result


def epoch_steps(obs: xr.Dataset) -> np.ndarray:
    """Return positive adjacent time differences in seconds, including OBS4 picoseconds."""
    if "time" not in obs.dims or obs.time.dims != ("time",):
        raise ValueError("observations require a one-dimensional time axis")
    time = obs.time.values
    if time.dtype.kind in "Mm":
        if np.isnat(time).any():
            raise ValueError("observation time contains NaT")
        # Difference before conversion to float so modern absolute times
        # do not lose their last several nanosecond digits.
        dtype = "datetime64[ns]" if time.dtype.kind == "M" else "timedelta64[ns]"
        ns = np.diff(time.astype(dtype)).astype(np.float64)
        steps = ns / 1e9
    elif time.dtype.kind in "iuf" and np.isfinite(time).all():
        steps = np.diff(time.astype(np.float64))
    else:
        raise ValueError("observation time must contain finite seconds or datetimes")
    if "time_residual_ps" in obs:
        extra = obs["time_residual_ps"]
        ps = extra.values
        if (
            extra.dims != ("time",)
            or ps.dtype.kind not in "iuf"
            or not np.all((ps >= 0) & (ps <= 999))
            or np.any(ps != np.trunc(ps))
        ):
            raise ValueError("time_residual_ps must contain integer picoseconds from 0 to 999")
        if time.dtype.kind in "Mm":
            steps = (ns * 1000 + np.diff(ps.astype(np.int64))) / 1e12
        else:
            steps += np.diff(ps.astype(np.int64)) / 1e12
    if np.any(steps <= 0) or not np.isfinite(steps).all():
        raise ValueError("observation times must be strictly increasing")
    return steps


@dataclass(frozen=True, slots=True)
class ArcMasks:
    """Tracking status as boolean arrays aligned with (time, sv)."""

    valid: np.ndarray
    start: np.ndarray
    loss_of_lock: np.ndarray
    half_cycle: np.ndarray
    power_failure: np.ndarray


def phase_arcs(
    obs: xr.Dataset,
    pairs: Sequence[SignalPair],
    *,
    max_gap_s: float | None = None,
    reject_half_cycle: bool = True,
    phases: tuple[np.ndarray, np.ndarray] | None = None,
) -> ArcMasks:
    """Identify continuous tracking of each selected phase or phase pair.

    A valid sample starts a new arc after missing data, at loss of lock
    or power interruption, after an interval larger than ``max_gap_s``
    (default 1.5 times the median observed step), and when LLI bit 1
    changes. RINEX 3/4 bit 1 indicates a possible half-cycle ambiguity,
    excluded by default. RINEX 2 bit 1 indicates a change of wavelength
    factor and does not by itself invalidate a phase measurement.

    If ``phases`` is given it must contain the already gathered ``l1`` and
    ``l2`` values from :func:`signal_values`. Missing codes alone do not
    interrupt carrier tracking.
    """
    steps = epoch_steps(obs)
    if max_gap_s is None:
        max_gap_s = 1.5 * float(np.median(steps)) if steps.size else np.inf
    elif not np.isfinite(max_gap_s) or max_gap_s <= 0 or isinstance(max_gap_s, (bool, np.bool_)):
        raise ValueError("max_gap_s must be positive and finite")
    shape = (obs.sizes["time"], len(pairs))
    if phases is None:
        first = signal_values(obs, pairs, "l1")
        second = signal_values(obs, pairs, "l2")
    else:
        first, second = phases
        if first.shape != shape or second.shape != shape or [p.sv for p in pairs] != _labels(obs):
            raise ValueError("phases must match the observation times and satellite order")
    need_second = np.asarray([pair.l2 is not None for pair in pairs], dtype=bool)
    valid = np.isfinite(first) & (first != 0)
    valid &= ~need_second | (np.isfinite(second) & (second != 0))
    loss = np.zeros(shape, dtype=bool)
    half_cycle = np.zeros(shape, dtype=bool)
    change = np.zeros(shape, dtype=bool)
    for role in ("l1", "l2"):
        if not any((getattr(p, role) or "") + "lli" in obs for p in pairs):
            continue
        lli = signal_values(obs, pairs, role + "lli")
        lli[np.isnan(lli)] = 0
        if not np.all((lli >= 0) & (lli <= 7)) or np.any(lli != np.trunc(lli)):
            raise ValueError("phase LLI must contain integer flags from 0 to 7")
        bits = lli.astype(np.uint8)
        loss |= (bits & 1) != 0
        opposite = (bits & 2) != 0
        change[1:] |= opposite[1:] != opposite[:-1]
        if float(obs.attrs.get("version", 3)) >= 3:
            half_cycle |= opposite
    if reject_half_cycle:
        valid &= ~half_cycle

    power = np.zeros(shape, dtype=bool)
    if "epoch_flag" in obs:
        if obs["epoch_flag"].dims != ("time",):
            raise ValueError("epoch_flag must have only the time dimension")
        power[:] = (obs["epoch_flag"].values == 1)[:, None]
    start = valid.copy()
    start[1:] &= ~valid[:-1] | loss[1:] | change[1:] | power[1:] | (steps > max_gap_s)[:, None]
    return ArcMasks(valid, start, loss, half_cycle, power)
