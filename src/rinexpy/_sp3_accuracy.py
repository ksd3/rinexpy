"""IGS SP3 accuracy header, per-record exponents and optional EP/EV fields."""

from __future__ import annotations

from functools import cache

import numpy as np
import xarray as xr

# P/V columns 62-73, relative to the start of the 14-byte accuracy
# suffix. A blank exponent and zero have different meanings here.
_EXPONENTS = np.dtype(
    {
        "names": ["x", "y", "z", "clock"],
        "formats": ["S2", "S2", "S2", "S3"],
        "offsets": [1, 4, 7, 10],
        "itemsize": 14,
    }
)
# EP and EV have no satellite identifiers. Their parent P/V record
# establishes the satellite, epoch and scale (IGS SP3-d, pp. 12-13).
PAIRS = ("xy", "xz", "xc", "yz", "yc", "zc")
_DETAILS = np.dtype(
    {
        "names": ["x", "y", "z", "clock", *PAIRS],
        "formats": ["S4", "S4", "S4", "S7", *(["S8"] * 6)],
        "offsets": [4, 9, 14, 19, 27, 36, 45, 54, 63, 72],
        "itemsize": 80,
    }
)
SIGMA_UNITS = {"position": "m", "velocity": "m/s", "clock": "s", "dclock": "s/s"}


def parse_base(token: str) -> float:
    """Missing or invalid bases cannot define per-epoch uncertainties."""
    try:
        base = float(token)
    except ValueError:
        return np.nan
    return base if np.isfinite(base) and base > 0 else np.nan


def decode_header(lines: list[str], n: int) -> np.ndarray:
    """Decode header ++ fields, whose exponents use base two in mm."""
    accuracy = np.full(n, np.nan)
    for i in range(min(17 * len(lines), n)):
        start = 9 + 3 * (i % 17)
        try:
            exponent = int(lines[i // 17][start : start + 3])
        except ValueError:
            continue
        if exponent:
            accuracy[i] = (2.0**exponent) * 1e-3
    return accuracy


def _optional_integers(fields: np.ndarray) -> np.ndarray:
    """Decode present integer fields independently of damaged neighbours."""
    out = np.full(fields.shape, np.nan)
    present = (fields != b"") & (fields != b" " * fields.itemsize)
    if present.any():
        try:
            out[present] = fields[present].astype(np.int64)
        except ValueError:
            for i in np.flatnonzero(present):
                try:
                    out.flat[i] = int(fields.flat[i])
                except ValueError:
                    continue
    return out


def decode_samples(rows: np.ndarray, bases: tuple[float, float] | None) -> dict[str, np.ndarray]:
    """Convert SP3 per-axis standard deviations to SI units."""
    sigma = np.full((*rows.shape, 4), np.nan)
    if bases is not None:
        fields = rows["accuracy"].view(_EXPONENTS)
        for axis, key in enumerate(("x", "y", "z", "clock")):
            base = bases[1 if axis == 3 else 0]
            if not np.isfinite(base):
                continue
            exponent = _optional_integers(fields[key])
            saturation = 999 if axis == 3 else 99
            valid = np.isfinite(exponent) & (exponent != saturation)
            with np.errstate(over="ignore", invalid="ignore"):
                np.power(base, exponent, out=sigma[..., axis], where=valid)
        sigma[~np.isfinite(sigma)] = np.nan

    correlation = np.full((*rows.shape, len(PAIRS)), np.nan)
    if "detail" in (rows.dtype.names or ()):
        fields = rows["detail"].view(_DETAILS)
        for axis, key in enumerate(("x", "y", "z", "clock")):
            exact = _optional_integers(fields[key])
            reported = np.isfinite(exact)
            saturation = 9_999_999 if axis == 3 else 9_999
            exact[(exact < 0) | (exact >= saturation)] = np.nan
            # An omitted value leaves the P/V estimate available. An
            # explicit overflow cannot be treated as a small uncertainty.
            sigma[..., axis][reported] = exact[reported]
        for i, pair in enumerate(PAIRS):
            code = _optional_integers(fields[pair])
            code[np.abs(code) >= 10_000_000] = np.nan
            correlation[..., i] = code / 10_000_000

    # P has units mm and ps. V uses 10^-4 mm/s and 10^-4 ps/s.
    sigma[..., :3] *= 1e-3
    sigma[..., 3] *= 1e-12
    position = np.ascontiguousarray(sigma[:, :, 0, :3])
    clock = np.ascontiguousarray(sigma[:, :, 0, 3])
    if rows.shape[2] == 2:
        velocity = np.ascontiguousarray(sigma[:, :, 1, :3] * 1e-4)
        dclock = np.ascontiguousarray(sigma[:, :, 1, 3] * 1e-4)
    else:
        velocity = np.full_like(position, np.nan)
        dclock = np.full_like(clock, np.nan)
    return {
        "position_sigma": position,
        "clock_sigma": clock,
        "velocity_sigma": velocity,
        "dclock_sigma": dclock,
        "position_clock_correlation": np.ascontiguousarray(correlation[:, :, 0]),
        "velocity_dclock_correlation": (
            np.ascontiguousarray(correlation[:, :, 1])
            if rows.shape[2] == 2
            else np.full_like(correlation[:, :, 0], np.nan)
        ),
    }


def _accuracy_values(field: xr.DataArray, units: str, *dims: str) -> np.ndarray:
    """Check optional uncertainty units before converting to file codes."""
    if field.attrs.get("units", units) != units or field.dtype.kind not in "fiu":
        raise ValueError(f"SP3 {field.name} requires numeric values in {units}")
    return np.asarray(field.transpose(*dims).values, dtype=float)


def encode_header(ds: xr.Dataset, n_lines: int) -> list[str]:
    """Encode one base-two accuracy exponent per satellite, zero if unknown."""
    if "orbit_accuracy" not in ds:
        return ["++       " + "  0" * 17 + "\n"] * n_lines
    field = ds.orbit_accuracy
    if "time" in field.dims:
        values = _accuracy_values(field, "m", "time", "sv")
        if not np.array_equal(values, np.broadcast_to(values[0], values.shape), equal_nan=True):
            raise ValueError(
                "SP3 has one orbit_accuracy per satellite. Split the product or "
                "drop time-varying orbit_accuracy before export."
            )
        values = values[0]
    else:
        values = _accuracy_values(field, "m", "sv")
    known = ~np.isnan(values)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        codes = np.rint(np.log2(values[known] * 1000))
        if not np.all((codes >= -99) & (codes <= 999) & (codes != 0)) or not np.allclose(
            np.exp2(codes) * 1e-3, values[known], rtol=1e-12, atol=0
        ):
            raise ValueError("SP3 orbit_accuracy must equal 2**n mm for a nonzero I3 exponent")
    padded = np.zeros(n_lines * 17, dtype=int)
    padded[np.flatnonzero(known)] = codes
    return [
        "++       " + "".join(f"{code:3d}" for code in row) + "\n" for row in padded.reshape(-1, 17)
    ]


def output_bases(ds: xr.Dataset) -> tuple[float, float]:
    """Choose a single header base for each vector/scalar pair of sigmas."""

    def choose(names: tuple[str, str], default: float, digits: int) -> float:
        given = {
            parse_base(str(ds[name].attrs["sp3_exponent_base"]))
            for name in names
            if name in ds and "sp3_exponent_base" in ds[name].attrs
        }
        if len(given) > 1:
            raise ValueError(f"SP3 {names[0]} and {names[1]} require the same exponent base")
        base = given.pop() if given else default
        text = f"{base:.{digits}f}"
        if not np.isfinite(base) or len(text) > digits + 3 or float(text) != base:
            raise ValueError(f"invalid SP3 exponent base for {names[0]}")
        return base

    return (
        choose(("position_sigma", "velocity_sigma"), 1.25, 7),
        choose(("clock_sigma", "dclock_sigma"), 1.025, 9),
    )


@cache
def _exponents(clock: bool) -> np.ndarray:
    """Right-aligned I2 or I3 codes. The final entry denotes a blank field."""
    width, low, high = (3, -99, 999) if clock else (2, -9, 99)
    text = [f"{i:{width}d}" for i in range(low, high)] + [" " * width]
    return np.asarray(text, dtype=f"S{width}")


def _sigma_codes(
    values: np.ndarray, base: float, clock: bool, name: str
) -> tuple[np.ndarray, np.ndarray]:
    """Return the nearest P/V codes and mask values requiring EP/EV precision."""
    if np.any(~np.isfinite(values) | (values < 0)):
        raise ValueError(f"SP3 {name} requires finite nonnegative values or NaN")
    low, high = (-99, 999) if clock else (-9, 99)
    with np.errstate(divide="ignore", over="ignore"):
        if base == 1:
            codes = np.where(values == 1, 0, high)
        else:
            codes = np.rint(np.log(values) / np.log(base))
        valid = (codes >= low) & (codes < high)
        codes = np.where(valid, codes, high).astype(int)
        exact = valid & np.isclose(np.power(base, codes), values, rtol=1e-12, atol=0)
    return _exponents(clock)[codes - low], ~exact


def _detail_codes(values: np.ndarray, name: str, width: int) -> np.ndarray:
    """Format integer EP/EV standard deviations or signed correlations."""
    nearest = np.rint(values)
    # I4 and I7 all-nines sigmas indicate saturation. I8 correlations
    # instead represent multiples of 1e-7 and never include ±1.
    limit = 9_999_999 if width == 8 else 10**width - 2
    if np.any(~np.isfinite(values) | (np.abs(nearest) > limit)) or not np.allclose(
        nearest, values, rtol=1e-12, atol=0
    ):
        raise ValueError(f"SP3 cannot represent {name} in its EP/EV fields")
    return np.char.rjust(nearest.astype(int).astype(f"S{width}"), width)


def _pairs(ds: xr.Dataset) -> list[str]:
    """Keep correlations aligned when their coordinate is reordered or subset."""
    if "correlation_pair" not in ds.coords:
        if ds.sizes.get("correlation_pair") == len(PAIRS):
            return list(PAIRS)
        raise ValueError("SP3 requires six correlations or a labelled correlation_pair axis")
    pairs = [str(pair).lower() for pair in ds.correlation_pair.values]
    if len(set(pairs)) != len(pairs) or not set(pairs).issubset(PAIRS):
        raise ValueError("invalid SP3 correlation_pair labels")
    return pairs


def encode_samples(
    ds: xr.Dataset, n_kinds: int, bases: tuple[float, float]
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Validate and encode available suffixes and optional EP/EV rows."""
    shape = (ds.sizes["time"], ds.sizes["sv"], n_kinds)
    suffix = detail = None
    for i, (vector, scalar) in enumerate((("position", "clock"), ("velocity", "dclock"))):
        for source in (vector, scalar):
            name = source + "_sigma"
            if name not in ds:
                continue
            clock = source == scalar
            dims = ("time", "sv") if clock else ("time", "sv", "ECEF")
            data = _accuracy_values(ds[name], SIGMA_UNITS[source], *dims)
            if clock:
                data = data[..., None]
            scale = (1e-12 if clock else 1e-3) * (1e-4 if i else 1)
            for axis, key in enumerate(("clock",) if clock else ("x", "y", "z")):
                values = data[..., axis]
                row, col = np.where(~np.isnan(values))
                if not row.size:
                    continue
                if i >= n_kinds:
                    raise ValueError(f"SP3 {name} requires velocity records")
                with np.errstate(over="ignore"):
                    native = values[row, col] / scale
                codes, extra = _sigma_codes(native, bases[int(clock)], clock, name)
                if suffix is None:
                    suffix = np.full(shape, b" " * 14, dtype="S14")
                suffix.view(_EXPONENTS)[key][row, col, i] = codes
                if np.any(extra):
                    if detail is None:
                        detail = np.full(shape, b" " * 80, dtype="S80")
                    exact = _detail_codes(native[extra], name, 7 if clock else 4)
                    detail.view(_DETAILS)[key][row[extra], col[extra], i] = exact

        name = f"{vector}_{scalar}_correlation"
        if name not in ds:
            continue
        data = _accuracy_values(ds[name], "1", "time", "sv", "correlation_pair")
        for j, pair in enumerate(_pairs(ds)):
            values = data[..., j]
            present = ~np.isnan(values)
            if not np.any(present):
                continue
            if i >= n_kinds:
                raise ValueError(f"SP3 {name} requires velocity records")
            if detail is None:
                detail = np.full(shape, b" " * 80, dtype="S80")
            with np.errstate(over="ignore"):
                scaled = values[present] * 10_000_000
            detail.view(_DETAILS)[pair][:, :, i][present] = _detail_codes(scaled, name, 8)
    return suffix, detail


def _project(
    weights: np.ndarray,
    valid: np.ndarray,
    coefficients: dict[tuple[int, int], np.ndarray],
    assume_independent: bool,
) -> np.ndarray:
    """Compute the quadratic form, checking the reported correlation matrix."""
    size = weights.shape[-1]
    if not assume_independent and len(coefficients) != size * (size - 1) // 2:
        return np.full(valid.shape, np.nan)
    active = np.zeros(valid.shape, bool)
    for rho in coefficients.values():
        missing = np.isnan(rho)
        valid &= (np.abs(rho) <= 1) | (assume_independent & missing)
        active |= ~missing & (rho != 0)

    # Most products have no EP records. The diagonal case requires no
    # eigenproblem and never materializes a matrix for each satellite.
    variance = np.einsum("...i,...i->...", weights, weights)
    rows, cols = np.nonzero(valid & active)
    identity = np.eye(size)
    for start in range(0, rows.size, 16384):
        stop = start + 16384
        cells = rows[start:stop], cols[start:stop]
        block = weights[cells]
        corr = np.broadcast_to(identity, (len(block), size, size)).copy()
        for (i, j), rho in coefficients.items():
            values = rho[cells]
            values[np.isnan(values)] = 0
            corr[:, i, j] = corr[:, j, i] = values
        # A positive projection alone cannot certify the covariance.
        # Allow roundoff at a semidefinite boundary, never repair bad data.
        psd = np.linalg.eigvalsh(corr)[:, 0] >= -64 * np.finfo(float).eps
        projected = np.einsum("ki,kij,kj->k", block, corr, block)
        variance[cells] = np.where(psd, np.maximum(0, projected), np.nan)
    variance[~valid | ~np.isfinite(variance)] = np.nan
    return np.sqrt(variance, out=variance)


def range_sigma(
    ds: xr.Dataset,
    receiver: np.ndarray,
    include_clock: bool,
    assume_independent: bool,
) -> np.ndarray:
    """Scale range derivatives by their formal uncertainties in SI units."""
    units = ds.position.attrs.get("units", "m")
    if units not in {"km", "m"}:
        raise ValueError("SP3 position units must be km or m")
    dims = ("time", "sv", "ECEF")
    xyz = _accuracy_values(ds.position, units, *dims)
    sigma = _accuracy_values(ds.position_sigma, "m", *dims)
    valid = np.any(xyz != 0, axis=-1) & np.all(sigma >= 0, axis=-1)
    valid &= np.any(receiver != 0, axis=-1)[:, None]
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        delta = xyz * (1000.0 if units == "km" else 1.0) - receiver[:, None, :]
        length = np.linalg.norm(delta, axis=-1)
        valid &= (length > 0) & np.isfinite(length)
        weights = np.empty((*valid.shape, 4 if include_clock else 3))
        weights[..., :3] = delta / length[..., None] * sigma
        if include_clock:
            clock_units = ds.clock.attrs.get("units", "us")
            if clock_units not in {"us", "s"}:
                raise ValueError("SP3 clock units must be us or s")
            clock = _accuracy_values(ds.clock, clock_units, "time", "sv")
            if clock_units == "s":
                clock = clock * 1e6
            clock_sigma = _accuracy_values(ds.clock_sigma, "s", "time", "sv")
            valid &= np.isfinite(clock) & ((clock < 999999) | (clock >= 1_000_000))
            valid &= clock_sigma >= 0
            weights[..., 3] = -299_792_458.0 * clock_sigma
        valid &= np.all(np.isfinite(weights), axis=-1)
        coefficients = {}
        if "position_clock_correlation" in ds:
            rho = _accuracy_values(
                ds.position_clock_correlation, "1", "time", "sv", "correlation_pair"
            )
            for k, pair in enumerate(_pairs(ds)):
                if include_clock or "c" not in pair:
                    i, j = map("xyzc".index, pair)
                    coefficients[i, j] = rho[..., k]
        return _project(weights, valid, coefficients, assume_independent)
