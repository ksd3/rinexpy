"""GLONASS frequency-division multiple access (FDMA) helpers.

Unlike GPS / Galileo / BeiDou, GLONASS satellites transmit on slightly
different carrier frequencies indexed by the per-satellite channel
number (also called frequency slot, FCN). The channel number ranges
from -7 to +6 on L1OF / L2OF and is fixed per spacecraft by ground
allocation (the same channel can be reused by two antipodal SVs).

Carrier frequencies (per GLONASS ICD L1 L2 v5.1):

    f_L1OF(k) = 1602.0 MHz + k * 0.5625 MHz
    f_L2OF(k) = 1246.0 MHz + k * 0.4375 MHz

with k the channel number. Wavelengths follow ``c / f``. Operationally
this means that a single ``wavelength`` constant is *wrong* for GLONASS
-- a Melbourne-Wuebbena combination over two GLONASS SVs with different
channel numbers has to use each SV's own wavelength.

This module ships the constants table and the small helpers that take
a channel number and return frequencies / wavelengths / iono-free
combinations for GLONASS observations.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

import numpy as np
import xarray as xr

C_M_PER_S = 299_792_458.0

#: GLONASS L1OF base frequency in Hz (channel 0).
F_L1OF_BASE_HZ = 1_602_000_000.0
#: GLONASS L2OF base frequency in Hz (channel 0).
F_L2OF_BASE_HZ = 1_246_000_000.0
#: L1OF channel step in Hz.
F_L1OF_STEP_HZ = 562_500.0
#: L2OF channel step in Hz.
F_L2OF_STEP_HZ = 437_500.0

#: Valid GLONASS channel numbers (inclusive).
CHANNEL_MIN = -7
CHANNEL_MAX = 6


_SLOT = re.compile(r"R([0-9]{2}| ?[0-9]) +([+-]?[0-9]{1,2})\s*")
_BIAS_LABEL = "GLONASS COD/PHS/BIS"
_BIAS_ATTR = "glonass_code_phase_bias_m"
_BIAS_CODES = ("C1C", "C1P", "C2C", "C2P")


def _bias_metres(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{_BIAS_LABEL} must contain numeric corrections in metres")
    try:
        bias = float(value)
    except OverflowError as exc:
        raise ValueError(f"{_BIAS_LABEL} must fit an F8.3 field") from exc
    text = f"{bias:8.3f}"
    if not np.isfinite(bias) or len(text) != 8 or float(text) != bias:
        raise ValueError(f"{_BIAS_LABEL} must fit an F8.3 field")
    return bias


def _parse_code_phase_biases(raw: str) -> dict[str, float]:
    """Parse already applied corrections in RINEX 3.05 section 5.2.16.

    Some receivers omit the padding in the four F8.3 fields. A blank
    payload leaves alignment unknown, unlike an explicit zero.
    """
    fields = raw.split()
    if len(fields) % 2:
        raise ValueError(f"incomplete {_BIAS_LABEL} record")
    biases: dict[str, float] = {}
    for code, field in zip(fields[::2], fields[1::2]):
        if (
            code not in _BIAS_CODES
            or code in biases
            or len(field) > 8
            or not re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]{0,3})?|\.[0-9]{1,3})", field)
        ):
            raise ValueError(f"invalid {_BIAS_LABEL} pair {code!r} {field!r}")
        biases[code] = _bias_metres(float(field))
    return biases


def _code_phase_biases(obs: xr.Dataset) -> dict[str, float | None]:
    """Collect the common correction from each declared GLONASS code/phase pair."""
    result: dict[str, float | None] = {}
    variables = obs.variables
    for code in _BIAS_CODES:
        for name in (code, "L" + code[1:]):
            if name not in variables or "R" not in variables[name].attrs.get("systems", "R"):
                continue
            result.setdefault(code, None)
            raw = variables[name].attrs.get(_BIAS_ATTR)
            if raw is not None:
                value = _bias_metres(raw)
                if result[code] is not None and value != result[code]:
                    raise ValueError(f"conflicting {_BIAS_LABEL} for {code} and L{code[1:]}")
                result[code] = value
    return result


def _format_slot_freq(slots: Mapping[str, int]) -> str:
    """Store a normalized slot table in one NetCDF-compatible string."""
    return f"{len(slots):3d}" + "".join(f" {sv} {k:2d}" for sv, k in slots.items())


def _parse_slot_freq(content: str) -> dict[str, int]:
    """Parse joined GLONASS SLOT / FRQ # records (RINEX 4.02, Table A2).

    Some receivers omit the trailing blank after each pair, for example
    ``R11 -5R19 +3``. Require the count and consume every character so a
    partial or corrupted table cannot silently bias a phase conversion.
    """
    prefix = re.match(r"\s*([0-9]{1,3})\s*", content)
    if prefix is None:
        raise ValueError("missing GLONASS slot count")
    count = int(prefix[1])
    cursor = prefix.end()
    channels: dict[str, int] = {}
    while cursor < len(content):
        pair = _SLOT.match(content, cursor)
        if pair is None:
            raise ValueError(f"invalid GLONASS slot near {content[cursor : cursor + 12]!r}")
        sv = f"R{int(pair[1]):02d}"
        channel = int(pair[2])
        if sv == "R00" or sv in channels:
            raise ValueError(f"invalid or duplicate GLONASS slot {sv}")
        _check_channel(channel)
        channels[sv] = channel
        cursor = pair.end()
    if count != len(channels):
        raise ValueError(f"expected {count} GLONASS slots, found {len(channels)}")
    return channels


def _check_channel(k: int | float) -> None:
    if (
        isinstance(k, bool)
        or not isinstance(k, (int, float, np.integer, np.floating))
        or not CHANNEL_MIN <= k <= CHANNEL_MAX
        or k != int(k)
    ):
        raise ValueError(
            f"GLONASS channel number must be an integer in [{CHANNEL_MIN}, {CHANNEL_MAX}], got {k}"
        )


def _nav_channels(nav: xr.Dataset, needed: set[str]) -> dict[str, int]:
    """Require a single unambiguous channel across all broadcasts for each PRN."""
    if "FreqNum" not in nav or "sv" not in nav.coords or nav.sv.ndim != 1:
        raise ValueError("navigation data must contain FreqNum and a one-dimensional sv coordinate")
    axis = nav.sv.dims[0]
    freq = nav["FreqNum"]
    if axis not in freq.dims or freq.dtype.kind not in "iuf":
        raise ValueError("navigation FreqNum must contain numeric values indexed by satellite")

    # In the record layout PRNs repeat. The dense layout uses numeric
    # suffixes for simultaneous broadcasts. Include both in consistency
    # checks, independent of satellite ordering in the OBS dataset.
    indices: dict[str, list[int]] = {sv: [] for sv in sorted(needed)}
    for i, label in enumerate(nav.sv.values):
        sv, sep, suffix = str(label).partition("_")
        if sv in needed and (not sep or suffix.isdecimal()):
            indices[sv].append(i)

    # Read a file-backed FreqNum column once, even for many satellites.
    data = freq.transpose(axis, ...).values
    channels: dict[str, int] = {}
    for sv, rows in indices.items():
        if not rows:
            continue
        values = data[rows]
        values = values[~np.isnan(values)]
        if not values.size:
            continue
        if np.any(values != values[0]):
            raise ValueError(f"conflicting navigation FreqNum values for {sv}")
        _check_channel(values[0])
        channels[sv] = int(values[0])
    return channels


def _slot_assignments(
    obs: xr.Dataset, svs: list[str], nav: xr.Dataset | None
) -> dict[str, int]:
    """Resolve known slots. Callers decide whether to allow missing channels."""
    slots: dict[str, int] = {}
    if "glonass_slot_freq" in obs.attrs:
        content = obs.attrs["glonass_slot_freq"]
        if not isinstance(content, str):
            raise ValueError("glonass_slot_freq must contain a RINEX slot table string")
        slots = _parse_slot_freq(content)
    missing = set(svs) - slots.keys()
    if missing and nav is not None:
        slots.update(_nav_channels(nav, missing))
    return slots


def glonass_channels(obs: xr.Dataset, nav: xr.Dataset | None = None) -> xr.DataArray:
    """Resolve GLONASS FDMA channel numbers in observation satellite order.

    Parameters
    ----------
    obs:
        RINEX observations. The ``GLONASS SLOT / FRQ #`` header, when
        available, is stored in ``obs.attrs["glonass_slot_freq"]``.
    nav:
        Optional navigation data from the observation period. Used only
        for satellites missing from the OBS table. Both a dense NAV grid
        and a dataset loaded with ``records=True`` are supported. Each
        satellite must have one consistent non-missing ``FreqNum`` across
        the supplied broadcasts. Slice NAV to the relevant period first
        if it spans a reassignment.

    Returns
    -------
    xarray.DataArray
        Signed integer ``glonass_channel(sv)`` with just the GLONASS
        satellites, including valid assignments to channel zero.

    Raises
    ------
    ValueError
        If a required channel is missing, conflicting or out of range.
    """
    if "sv" not in obs.coords or obs.sv.dims != ("sv",):
        raise ValueError("observations must have a one-dimensional sv axis")
    svs = obs.sv.values.astype(str, copy=False)
    svs = svs[np.char.startswith(svs, "R")]
    slots = _slot_assignments(obs, svs.tolist(), nav)
    missing = set(svs.tolist()) - slots.keys()
    if missing:
        raise ValueError(f"missing GLONASS frequency channel for {', '.join(sorted(missing))}")
    return xr.DataArray(
        np.asarray([slots[sv] for sv in svs], dtype=np.int8),
        dims=("sv",),
        coords={"sv": svs},
        name="glonass_channel",
    )


def l1_frequency_hz(channel: int) -> float:
    """L1OF carrier frequency in Hz for one GLONASS channel number."""
    _check_channel(channel)
    return F_L1OF_BASE_HZ + int(channel) * F_L1OF_STEP_HZ


def l2_frequency_hz(channel: int) -> float:
    """L2OF carrier frequency in Hz for one GLONASS channel number."""
    _check_channel(channel)
    return F_L2OF_BASE_HZ + int(channel) * F_L2OF_STEP_HZ


def l1_wavelength_m(channel: int) -> float:
    """L1OF carrier wavelength in meters."""
    return C_M_PER_S / l1_frequency_hz(channel)


def l2_wavelength_m(channel: int) -> float:
    """L2OF carrier wavelength in meters."""
    return C_M_PER_S / l2_frequency_hz(channel)


def frequencies_array(channels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized ``(f_L1, f_L2)`` arrays for a list of channels.

    Parameters
    ----------
    channels:
        ``(n,)`` channel numbers (int).

    Returns
    -------
    f_l1, f_l2 : ndarray
        ``(n,)`` arrays of L1OF and L2OF frequencies in Hz.
    """
    # NAV fields are floats. Check the original values before any cast,
    # including for fractions, infinities, NaNs and unsigned overflow.
    k = np.asarray(channels)
    if (
        k.dtype.kind not in "iuf"
        or not np.all((k >= CHANNEL_MIN) & (k <= CHANNEL_MAX))
        or (k.dtype.kind == "f" and np.any(k != np.trunc(k)))
    ):
        raise ValueError(
            f"channel numbers must be integers in [{CHANNEL_MIN}, {CHANNEL_MAX}]"
        )
    k = k.astype(np.float64, copy=False)
    return (
        F_L1OF_BASE_HZ + k * F_L1OF_STEP_HZ,
        F_L2OF_BASE_HZ + k * F_L2OF_STEP_HZ,
    )


def iono_free_pseudorange(
    p1_m: np.ndarray,
    p2_m: np.ndarray,
    channels: np.ndarray,
) -> np.ndarray:
    """Per-SV iono-free code combination for GLONASS observations.

    The standard iono-free combination

        IF = (f1^2 * P1 - f2^2 * P2) / (f1^2 - f2^2)

    uses each SV's own ``(f1, f2)`` because GLONASS frequencies depend
    on the channel number. This function broadcasts the right pair
    for each row.

    Parameters
    ----------
    p1_m, p2_m:
        ``(n_sv,)`` L1OF and L2OF code pseudoranges in meters.
    channels:
        ``(n_sv,)`` GLONASS channel numbers.

    Returns
    -------
    ndarray
        ``(n_sv,)`` iono-free pseudoranges in meters.
    """
    f1, f2 = frequencies_array(channels)
    f1sq = f1 * f1
    f2sq = f2 * f2
    p1 = np.asarray(p1_m, dtype=float)
    p2 = np.asarray(p2_m, dtype=float)
    return (f1sq * p1 - f2sq * p2) / (f1sq - f2sq)


def iono_free_phase(
    l1_m: np.ndarray,
    l2_m: np.ndarray,
    channels: np.ndarray,
) -> np.ndarray:
    """Per-SV iono-free carrier phase combination for GLONASS.

    Inputs are phase in meters (cycles times the per-SV wavelength).
    """
    f1, f2 = frequencies_array(channels)
    f1sq = f1 * f1
    f2sq = f2 * f2
    l1 = np.asarray(l1_m, dtype=float)
    l2 = np.asarray(l2_m, dtype=float)
    return (f1sq * l1 - f2sq * l2) / (f1sq - f2sq)


def phase_cycles_to_meters(
    phi_cycles: np.ndarray,
    channels: np.ndarray,
    *,
    band: str = "L1",
) -> np.ndarray:
    """Convert per-SV phase from cycles to meters using each SV's wavelength.

    Parameters
    ----------
    phi_cycles:
        ``(n_sv,)`` carrier phase in cycles.
    channels:
        ``(n_sv,)`` GLONASS channel numbers.
    band:
        ``"L1"`` or ``"L2"``. Default ``"L1"``.
    """
    if not isinstance(band, str) or band.upper() not in ("L1", "L2"):
        raise ValueError("GLONASS FDMA band must be L1 or L2")
    f = frequencies_array(channels)[0 if band.upper() == "L1" else 1]
    lam = C_M_PER_S / f
    return np.asarray(phi_cycles, dtype=float) * lam


def glonass_dual_phase(
    obs: xr.Dataset,
    nav: xr.Dataset | None = None,
    *,
    l1: str = "L1C",
    l2: str = "L2P",
) -> xr.Dataset:
    """Convert two GLONASS FDMA phases to meters and combine them.

    Parameters
    ----------
    obs:
        RINEX observations with carrier phase in full cycles.
    nav:
        Optional broadcast navigation data for missing channel assignments.
        See :func:`glonass_channels` for the consistency requirements.
    l1, l2:
        Exact phase variables. Choose ``L1C`` or ``L1P`` and ``L2C`` or
        ``L2P`` for RINEX 3/4. Specify ``l1="L1", l2="L2"`` for RINEX 2.

    Returns
    -------
    xarray.Dataset
        ``l1_m``, ``l2_m`` and ``iono_free_phase_m`` on ``(time, sv)`` for
        GLONASS satellites, with the channel and both frequencies on ``sv``.
        The combination is missing wherever either phase is missing.

    Notes
    -----
    This removes the first-order ionospheric term. Phase ambiguities,
    hardware biases and cycle slips remain. The channel-dependent carrier
    frequencies follow RINEX 4.02 Table A45, with a fixed ratio of 9/7.
    """
    for band, signal in (("L1", l1), ("L2", l2)):
        if signal not in (band, band + "C", band + "P"):
            raise ValueError(f"invalid GLONASS FDMA {band} phase variable {signal!r}")
        if signal not in obs.data_vars:
            raise KeyError(f"missing phase variable {signal}")
        phase = obs[signal]
        if set(phase.dims) != {"time", "sv"}:
            raise ValueError(f"{signal} must have time and sv dimensions")
        if "systems" in phase.attrs and "R" not in phase.attrs["systems"]:
            raise ValueError(f"{signal} was not declared for GLONASS")

    channels = glonass_channels(obs, nav)
    f1, f2 = frequencies_array(channels.values)
    keep = np.char.startswith(obs.sv.values.astype(str, copy=False), "R")
    phases = obs[[l1, l2]].isel(sv=keep).transpose("time", "sv")
    first = phases[l1] * (C_M_PER_S / f1)
    second = phases[l2] * (C_M_PER_S / f2)
    # f2² / (f1² - f2²) = 49/32 for every FDMA channel. Computing
    # the difference in meters first avoids subtracting large products.
    combined = first + (49 / 32) * (first - second)
    first.attrs = {"units": "m", "signal": l1}
    second.attrs = {"units": "m", "signal": l2}
    combined.attrs = {"units": "m", "signals": f"{l1} {l2}"}
    return xr.Dataset(
        {"l1_m": first, "l2_m": second, "iono_free_phase_m": combined},
        coords={
            "glonass_channel": channels,
            "l1_frequency_hz": ("sv", f1, {"units": "Hz"}),
            "l2_frequency_hz": ("sv", f2, {"units": "Hz"}),
        },
        attrs={key: obs.attrs[key] for key in ("time_system", "interval") if key in obs.attrs},
    )


# ---------------------------------------------------------------------------
# Raw string decoders (GLONASS ICD §4.4)
# ---------------------------------------------------------------------------
#
# Each GLONASS string is 100 bits / 2 s; the first 85 are data, the
# trailing 15 are an idle gap. ICD numbering counts bit 85 first
# (idle, =0) and bit 1 last (LSB of the 8-bit Hamming KX).
#
# The decoders below take the 85 data bits packed MSB-first into 11
# bytes (the last byte is left-shifted by 3 zero pad bits). That is
# the layout produced by u-blox RXM-SFRBX after byte-swapping into
# big-endian.
#
# IMPORTANT: GLONASS numeric fields use **sign-magnitude** encoding,
# not two's complement. The MSB is a sign bit; the remaining (n-1)
# bits are the unsigned magnitude.

KM_TO_M = 1000.0


def _bits(data: bytes, start: int, n: int) -> int:
    """MSB-first unsigned bit extraction (matches gps_cnav._bits)."""
    try:
        from . import _native
        if _native.have_read_bits():
            return _native.read_bits(bytes(data), start, n, False)
    except Exception:
        pass
    value = 0
    for i in range(n):
        byte_idx, bit_idx = divmod(start + i, 8)
        value = (value << 1) | ((data[byte_idx] >> (7 - bit_idx)) & 1)
    return value


def _sign_magnitude(raw: int, n: int) -> int:
    """GLONASS sign-magnitude decode: MSB is the sign, low (n-1) bits
    are the unsigned magnitude. (Sign bit set → negative.)"""
    sign = (raw >> (n - 1)) & 1
    mag = raw & ((1 << (n - 1)) - 1)
    return -mag if sign else mag


def _icd_bit_offset(icd_bit: int) -> int:
    """Translate ICD bit number (1..85, MSB=85) to our 0-based MSB-first
    offset within the 85-data-bit buffer."""
    return 85 - icd_bit


def _string_number(payload: bytes) -> int:
    # ICD bits 84..81 -> offsets 1..4 (4 bits) holds string number m.
    return _bits(payload, 1, 4)


def decode_glonass_string1(payload: bytes) -> dict[str, Any]:
    """Decode GLONASS NAV String 1 (ephemeris X + X_dot + X_dot_dot).

    Per ICD §4.4 Table 4.5. ``payload`` must be the 85 data bits packed
    MSB-first into 11 bytes (the 8th bit of the 11th byte is the LSB of
    the 8-bit Hamming code; trailing 3 bits are pad).
    """
    m = _string_number(payload)
    if m != 1:
        raise ValueError(f"expected GLONASS string 1, got m={m}")
    # ICD bits 78-77 = P1
    p1 = _bits(payload, _icd_bit_offset(78), 2)
    # ICD bits 76-65 = t_k (12 bits, time at start of frame, encoded as
    # 5+6+1 = hours/min/30s subgroups)
    t_k_raw = _bits(payload, _icd_bit_offset(76), 12)
    t_k_h = (t_k_raw >> 7) & 0x1F
    t_k_m = (t_k_raw >> 1) & 0x3F
    t_k_30s = t_k_raw & 1
    t_k_s = t_k_h * 3600 + t_k_m * 60 + t_k_30s * 30
    # ICD bits 64-41 = X_dot (24 bits, sign-magnitude, 2^-20 km/s)
    xdot_raw = _bits(payload, _icd_bit_offset(64), 24)
    xdot_km_s = _sign_magnitude(xdot_raw, 24) * 2 ** -20
    # ICD bits 40-36 = X_dot_dot (5 bits, sign-magnitude, 2^-30 km/s^2)
    xddot_raw = _bits(payload, _icd_bit_offset(40), 5)
    xddot_km_s2 = _sign_magnitude(xddot_raw, 5) * 2 ** -30
    # ICD bits 35-9 = X (27 bits, sign-magnitude, 2^-11 km)
    x_raw = _bits(payload, _icd_bit_offset(35), 27)
    x_km = _sign_magnitude(x_raw, 27) * 2 ** -11
    return {
        "string": 1,
        "P1": p1,
        "t_k_s": t_k_s,
        "x_m": x_km * KM_TO_M,
        "x_dot_m_s": xdot_km_s * KM_TO_M,
        "x_dot_dot_m_s2": xddot_km_s2 * KM_TO_M,
    }


def decode_glonass_string2(payload: bytes) -> dict[str, Any]:
    """Decode GLONASS NAV String 2 (ephemeris Y + Y_dot + Y_dot_dot,
    plus B_n / P2 / t_b)."""
    m = _string_number(payload)
    if m != 2:
        raise ValueError(f"expected GLONASS string 2, got m={m}")
    # ICD bits 80-78 = B_n
    b_n = _bits(payload, _icd_bit_offset(80), 3)
    # ICD bit 77 = P2
    p2 = _bits(payload, _icd_bit_offset(77), 1)
    # ICD bits 76-70 = t_b (7 bits, 15-minute increments, 1..96)
    t_b = _bits(payload, _icd_bit_offset(76), 7)
    # ICD bits 64-41 = Y_dot (sign-magnitude, 2^-20 km/s)
    ydot_raw = _bits(payload, _icd_bit_offset(64), 24)
    ydot_km_s = _sign_magnitude(ydot_raw, 24) * 2 ** -20
    # ICD bits 40-36 = Y_dot_dot
    yddot_raw = _bits(payload, _icd_bit_offset(40), 5)
    yddot_km_s2 = _sign_magnitude(yddot_raw, 5) * 2 ** -30
    # ICD bits 35-9 = Y
    y_raw = _bits(payload, _icd_bit_offset(35), 27)
    y_km = _sign_magnitude(y_raw, 27) * 2 ** -11
    return {
        "string": 2,
        "B_n": b_n,
        "P2": p2,
        "t_b_s": t_b * 15 * 60,
        "y_m": y_km * KM_TO_M,
        "y_dot_m_s": ydot_km_s * KM_TO_M,
        "y_dot_dot_m_s2": yddot_km_s2 * KM_TO_M,
    }


def decode_glonass_string3(payload: bytes) -> dict[str, Any]:
    """Decode GLONASS NAV String 3 (ephemeris Z + Z_dot + Z_dot_dot,
    clock relative-frequency gamma_n, P3, l_n)."""
    m = _string_number(payload)
    if m != 3:
        raise ValueError(f"expected GLONASS string 3, got m={m}")
    # ICD bit 80 = P3
    p3 = _bits(payload, _icd_bit_offset(80), 1)
    # ICD bits 79-69 = gamma_n (11 bits, sign-magnitude, 2^-40)
    gamma_raw = _bits(payload, _icd_bit_offset(79), 11)
    gamma_n = _sign_magnitude(gamma_raw, 11) * 2 ** -40
    # ICD bits 67-66 = P (mode flag, 2 bits)
    p_mode = _bits(payload, _icd_bit_offset(67), 2)
    # ICD bit 65 = l_n (SV health for string-3-only check)
    l_n = _bits(payload, _icd_bit_offset(65), 1)
    # ICD bits 64-41 = Z_dot
    zdot_raw = _bits(payload, _icd_bit_offset(64), 24)
    zdot_km_s = _sign_magnitude(zdot_raw, 24) * 2 ** -20
    # ICD bits 40-36 = Z_dot_dot
    zddot_raw = _bits(payload, _icd_bit_offset(40), 5)
    zddot_km_s2 = _sign_magnitude(zddot_raw, 5) * 2 ** -30
    # ICD bits 35-9 = Z
    z_raw = _bits(payload, _icd_bit_offset(35), 27)
    z_km = _sign_magnitude(z_raw, 27) * 2 ** -11
    return {
        "string": 3,
        "P3": p3,
        "gamma_n": gamma_n,
        "P": p_mode,
        "l_n": l_n,
        "z_m": z_km * KM_TO_M,
        "z_dot_m_s": zdot_km_s * KM_TO_M,
        "z_dot_dot_m_s2": zddot_km_s2 * KM_TO_M,
    }


def decode_glonass_string(payload: bytes) -> dict[str, Any]:
    """Dispatch to the matching string decoder by reading the 4-bit
    string number. Strings outside 1..3 return ``{"string": m, "raw":
    bytes(...)}``."""
    m = _string_number(payload)
    if m == 1:
        return decode_glonass_string1(payload)
    if m == 2:
        return decode_glonass_string2(payload)
    if m == 3:
        return decode_glonass_string3(payload)
    return {"string": m, "raw": bytes(payload)}


__all__ = [
    "CHANNEL_MAX",
    "CHANNEL_MIN",
    "C_M_PER_S",
    "F_L1OF_BASE_HZ",
    "F_L1OF_STEP_HZ",
    "F_L2OF_BASE_HZ",
    "F_L2OF_STEP_HZ",
    "decode_glonass_string",
    "decode_glonass_string1",
    "decode_glonass_string2",
    "decode_glonass_string3",
    "frequencies_array",
    "glonass_channels",
    "glonass_dual_phase",
    "iono_free_phase",
    "iono_free_pseudorange",
    "l1_frequency_hz",
    "l1_wavelength_m",
    "l2_frequency_hz",
    "l2_wavelength_m",
    "phase_cycles_to_meters",
]
