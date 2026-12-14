"""Single-point positioning (SPP) — iterative least-squares solver.

Given pseudorange observations and broadcast ephemeris, solve for the
receiver position (x, y, z) and clock bias dt. The implementation is the
classical 4-unknown linearised LSQ:

    rho = ||X_sv - X_rx|| + c * dt + e

iterated until ``|delta| < tol`` (default 1e-3 m). Standard SPP error
sources (ionosphere, troposphere, Earth rotation) are not corrected by
default. Use :func:`apply_klobuchar_correction` to remove the
broadcast ionospheric delay before solving.
"""

from __future__ import annotations

import logging
import math
from datetime import datetime
from functools import lru_cache

import numpy as np
from numpy.typing import ArrayLike

from . import _native
from .dcb import BiasIndex, correct_pseudorange
from .geodesy import ecef_to_lla, klobuchar
from .gpstime import _datetime_ns, datetime_to_gps

log = logging.getLogger(__name__)

_C = 299_792_458.0  # speed of light, m/s


def _norm_quantile(p: float) -> float:
    """Inverse standard-normal cumulative probability."""
    from statistics import NormalDist

    return NormalDist().inv_cdf(p)


def _chi2_quantile(p: float, df: int) -> float:
    """Quantile of a chi-squared distribution with integer degrees of freedom."""
    return _chi2_threshold(1.0 - p, df)


@lru_cache(maxsize=256)
def _chi2_threshold(p_fa: float, df: int) -> float:
    """Upper-tail threshold for a given false-alarm probability.

    The one- and two-degree cases are squares of a standard normal and
    twice an exponential. For more satellites, invert the exact finite
    sum for Q(df/2, x/2) by bisection. See NIST DLMF 8.8.6 and 8.8.12
    (https://dlmf.nist.gov/8.8). Typically a whole log uses just a
    handful of (probability, satellite count) pairs.
    """
    if not 0 < p_fa < 1 or df < 1:
        raise ValueError("chi-squared threshold requires 0 < p_fa < 1 and df >= 1")
    if df == 1 and p_fa * 0.5 > 0:
        return _norm_quantile(p_fa * 0.5) ** 2
    if df == 2:
        return -2.0 * math.log(p_fa)

    # Start the recurrence at shape 1/2 or 1. Evaluate each subsequent
    # term in log space to avoid underflow for many degrees of freedom.
    terms = [(k * 0.5, math.lgamma(k * 0.5 + 1.0)) for k in range(1 if df % 2 else 2, df, 2)]

    def upper_tail(x: float) -> float:
        z = x * 0.5
        q = math.erfc(math.sqrt(z)) if df % 2 else math.exp(-z)
        log_z = math.log(z)
        return q + math.fsum(math.exp(a * log_z - z - lgamma) for a, lgamma in terms)

    lo, hi = 0.0, float(df)
    while upper_tail(hi) > p_fa:
        hi *= 2.0
    for _ in range(56):
        mid = (lo + hi) * 0.5
        if upper_tail(mid) > p_fa:
            lo = mid
        else:
            hi = mid
    return (lo + hi) * 0.5


def spp_solve(
    sv_ecef: np.ndarray,
    pseudoranges: np.ndarray,
    *,
    initial_guess: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_iter: int = 10,
    tol: float = 1e-3,
    raim: bool = False,
    sigma_pr: float = 5.0,
    p_fa: float = 1e-4,
    max_exclusions: int = 2,
    sv_labels: ArrayLike | None = None,
    dcb_records: list[dict] | BiasIndex | None = None,
    dcb_obs_code: str = "",
    dcb_station: str = "",
    dcb_epoch: datetime | None = None,
    tgd_map: dict[str, float] | None = None,
    tgd_gamma: float = 1.0,
) -> dict:
    """Single-point positioning least-squares.

    Parameters
    ----------
    sv_ecef:
        ``(n_sv, 3)`` satellite ECEF positions in meters at signal-emission
        time. The caller is expected to have applied the standard
        light-time correction (typically ~70 ms ahead of receive time).
    pseudoranges:
        ``(n_sv,)`` measured pseudoranges in meters. Missing ranges or
        satellite coordinates are omitted. Their residuals are NaN.
    initial_guess:
        ECEF receiver guess; default is Earth's center, which converges
        from anywhere on the planet within ~5 iterations.
    max_iter:
        Iteration cap. Raises ``RuntimeError`` if not converged in time.
    tol:
        Convergence tolerance on the position update norm, in meters.
    raim:
        Run chi-squared RAIM fault detection + exclusion on the SPP
        residuals (delegates to :func:`spp_solve_raim`). Default False.
    sigma_pr, p_fa, max_exclusions:
        Forwarded to :func:`spp_solve_raim` when ``raim=True``.
    sv_labels:
        Optional ``(n_sv,)`` array of RINEX-3 satellite identifiers
        (e.g. ``["G01", "G05", ...]``) parallel to ``sv_ecef`` /
        ``pseudoranges``. Required when applying SINEX DCB or
        broadcast TGD corrections.
    dcb_records:
        Optional Bias-SINEX records or a reusable :class:`rinexpy.dcb.BiasIndex`.
        Subtracts the signed satellite and optional receiver OSBs before
        solving, following Bias-SINEX 1.00 equations 3c and 5. Earlier versions
        added the published biases. Use biases consistent with the clock
        product. Requires ``sv_labels`` and ``dcb_obs_code``.
    dcb_obs_code:
        RINEX-3 observation code that ``pseudoranges`` were measured
        on (e.g. ``"C1C"``, ``"C1W"``). Required when ``dcb_records``
        is supplied.
    dcb_station:
        Optional four- or nine-character station code for receiver biases.
    dcb_epoch:
        Optional epoch for the SINEX validity-window check. If
        omitted, the first record matching the SV / obs-code wins
        regardless of time.
    tgd_map:
        Optional ``{sv_label: tgd_seconds}`` from
        :func:`tgd_from_nav` to apply the broadcast group-delay
        correction before solving. Requires ``sv_labels``.
    tgd_gamma:
        Frequency scaling for the TGD application. ``1.0`` on L1,
        ``(f1/f2)**2`` on L2, ``0.0`` for the iono-free combination.
        Default ``1.0``.

    Returns
    -------
    dict
        ``{"position": (x, y, z) ECEF in m, "clock_bias": dt in s,
        "n_iter": int, "residuals": post-fit errors in m,
        "lla": (lat, lon, alt)}``. When ``raim=True`` the dict gains
        ``raim_test``, ``raim_threshold``, ``fault_detected``,
        ``excluded_svs`` and ``raim_failed`` (see
        :func:`spp_solve_raim`).

    Raises
    ------
    ValueError
        If fewer than 4 satellites are supplied (or fewer than 5 when
        ``raim=True``).
    RuntimeError
        If the iteration does not converge within ``max_iter``.
    """
    # Pre-correct pseudoranges by DCB / TGD if either was supplied.
    if dcb_records is not None or tgd_map is not None:
        labels = np.asarray(sv_labels, dtype=str)
        if labels.ndim != 1 or labels.shape != np.shape(pseudoranges):
            raise ValueError("dcb_records and tgd_map require matching sv_labels")
        if dcb_records is not None:
            if not dcb_obs_code:
                raise ValueError("dcb_records requires dcb_obs_code")
            biases = dcb_records if isinstance(dcb_records, BiasIndex) else BiasIndex(dcb_records)
            pseudoranges = np.array(pseudoranges, dtype=float, copy=True)
            for i, sv_id in enumerate(labels):
                pseudoranges[i] = correct_pseudorange(
                    pseudoranges[i],
                    prn=sv_id,
                    obs_code=dcb_obs_code,
                    records=biases,
                    epoch=dcb_epoch,
                    station=dcb_station,
                )
        if tgd_map is not None:
            pseudoranges = apply_tgd_correction(
                pseudoranges,
                labels,
                tgd_map,
                gamma=tgd_gamma,
            )

    if raim:
        return spp_solve_raim(
            sv_ecef,
            pseudoranges,
            initial_guess=initial_guess,
            max_iter=max_iter,
            tol=tol,
            sigma_pr=sigma_pr,
            p_fa=p_fa,
            max_exclusions=max_exclusions,
        )
    return _solve_ranges(sv_ecef, pseudoranges, initial_guess, max_iter, tol)


def _solve_ranges(sv_ecef, pseudoranges, initial_guess, max_iter, tol) -> dict:
    """Solve corrected ranges with position and receiver clock both in metres."""
    sv = np.ascontiguousarray(sv_ecef, dtype=float)
    pr = np.ascontiguousarray(pseudoranges, dtype=float)
    init = np.ascontiguousarray(initial_guess, dtype=float)
    if sv.ndim != 2 or sv.shape[1] != 3 or pr.shape != (sv.shape[0],):
        raise ValueError("expected sv_ecef shape (n_sv, 3) and pseudoranges shape (n_sv,)")
    if sv.shape[0] < 4:
        raise ValueError("SPP needs >= 4 pseudoranges")
    if init.shape != (3,) or not (
        math.isfinite(init[0]) and math.isfinite(init[1]) and math.isfinite(init[2])
    ):
        raise ValueError("initial_guess must contain three finite coordinates")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not math.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")

    if _native.have_spp_solve():
        x, y, z, dt_s, n_iter, conv, residuals = _native.spp_solve(
            sv,
            pr,
            init,
            tol,
            int(max_iter),
        )
        if not conv:
            if np.count_nonzero(np.isfinite(pr) & np.isfinite(sv).all(axis=1)) < 4:
                raise ValueError("SPP needs >= 4 usable pseudoranges")
            raise RuntimeError(
                f"SPP geometry singular or solution did not converge in {max_iter} iterations"
            )
    else:
        state, n_iter, residuals = _solve_ranges_numpy(sv, pr, init, max_iter, tol)
        x, y, z = state[:3]
        dt_s = state[3] / _C
    try:
        lla = ecef_to_lla(x, y, z)
    except (ValueError, ZeroDivisionError):
        lla = (float("nan"),) * 3
    return {
        "position": (float(x), float(y), float(z)),
        "clock_bias": float(dt_s),
        "n_iter": int(n_iter),
        "residuals": residuals,
        "lla": lla,
    }


def _solve_ranges_numpy(sv, pr, init, max_iter, tol):
    valid = np.isfinite(pr) & np.isfinite(sv).all(axis=1)
    n = np.count_nonzero(valid)
    if n < 4:
        raise ValueError("SPP needs >= 4 usable pseudoranges")
    if n != pr.size:
        sv = sv[valid]
        pr = pr[valid]

    state = np.zeros(4)
    state[:3] = init
    design = np.ones((n, 4))
    for it in range(1, max_iter + 1):
        diff = state[:3] - sv
        rho = np.linalg.norm(diff, axis=1)
        if rho.min() <= 0.0:
            raise RuntimeError("SPP requires nonzero satellite ranges")
        design[:, :3] = diff / rho[:, None]
        try:
            update, _, rank, _ = np.linalg.lstsq(design, pr - (rho + state[3]), rcond=None)
        except np.linalg.LinAlgError as e:
            raise RuntimeError(f"SPP geometry singular: {e}") from e
        if rank < 4:
            raise RuntimeError("SPP geometry singular")
        state += update
        if np.linalg.norm(update[:3]) < tol:
            # Clock updates can be large even with a perfect position guess.
            rho = np.linalg.norm(state[:3] - sv, axis=1)
            residuals = np.full(valid.shape, np.nan)
            residuals[valid] = pr - (rho + state[3])
            return state, it, residuals
    raise RuntimeError(f"SPP did not converge in {max_iter} iterations")


def apply_klobuchar_correction(
    pseudoranges: np.ndarray,
    sv_ecef: np.ndarray,
    rx_ecef: tuple[float, float, float],
    iono_alpha: tuple[float, float, float, float],
    iono_beta: tuple[float, float, float, float],
    epoch: datetime,
) -> np.ndarray:
    """Subtract the Klobuchar L1 ionospheric delay from each pseudorange.

    Parameters
    ----------
    pseudoranges:
        ``(n_sv,)`` measured pseudoranges in meters.
    sv_ecef:
        ``(n_sv, 3)`` satellite ECEF positions.
    rx_ecef:
        Approximate receiver ECEF for the az/el geometry. Re-running SPP
        after applying the correction is the standard pattern.
    iono_alpha, iono_beta:
        Klobuchar 8-coef parameters (4 + 4) from the GPS NAV header.
    epoch:
        Observation time (UTC).

    Returns
    -------
    ndarray
        Corrected pseudoranges as float64 metres. Below-horizon links
        retain their original measurements. A missing satellite position
        gives NaN for that link. The input vector is unchanged.
    """
    from .geodesy import azimuth_elevation

    out = np.array(pseudoranges, dtype=float, copy=True)
    if out.ndim != 1 or np.shape(sv_ecef) != (out.size, 3):
        raise ValueError("expected one satellite position per pseudorange")
    az, el = azimuth_elevation(rx_ecef, sv_ecef)
    lla = ecef_to_lla(*rx_ecef)
    _, sow = datetime_to_gps(epoch)
    delay = klobuchar(iono_alpha, iono_beta, lla, az, el, sow)
    np.subtract(out, delay, out=out, where=np.isfinite(out) & ~(el < 0))
    return out


def spp_solve_raim(
    sv_ecef: np.ndarray,
    pseudoranges: np.ndarray,
    *,
    initial_guess: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_iter: int = 10,
    tol: float = 1e-3,
    sigma_pr: float = 5.0,
    p_fa: float = 1e-4,
    max_exclusions: int = 2,
) -> dict:
    """SPP with chi-squared RAIM fault detection and exclusion.

    After each fit compare the squared residuals to the chi-squared
    threshold for the given false-alarm probability. On failure, drop
    the SV with the largest standardized residual and re-fit. Keep at
    least five observed satellites so the new solution can be tested.
    Missing ranges and coordinates do not consume the exclusion budget.

    This is a sequential test. Multiple simultaneous faults can mask
    one another. Check ``raim_failed`` before using the returned position.

    Parameters
    ----------
    sv_ecef, pseudoranges, initial_guess, max_iter, tol:
        As for :func:`spp_solve`.
    sigma_pr:
        Assumed 1-sigma pseudorange noise in meters. Default 5.0.
    p_fa:
        Per-epoch false-alarm probability. Default 1e-4 (about one false
        alarm per 10,000 epochs). The chi-squared test uses
        ``df = n_sv - 4`` and an upper-tail probability of ``p_fa``.
    max_exclusions:
        Cap on how many SVs to drop before giving up.

    Returns
    -------
    dict
        Same keys as :func:`spp_solve`, plus:

        - ``raim_test``: SSE divided by ``sigma_pr ** 2`` (chi-squared
          statistic).
        - ``raim_threshold``: chi-squared threshold for the kept SV set.
        - ``fault_detected``: True if any solve failed the test.
        - ``excluded_svs``: original indices removed by the fault test.
        - ``used_svs``: original indices in the final fit, in the same
          order as ``residuals``.
        - ``raim_failed``: True if the returned fit still fails the test.

    Raises
    ------
    ValueError
        If fewer than 5 usable SVs remain or the test settings are invalid.
    RuntimeError
        If the geometry is singular or the least-squares fit fails to converge.
    """
    sv = np.asarray(sv_ecef, dtype=float)
    pr = np.asarray(pseudoranges, dtype=float)
    if sv.ndim != 2 or sv.shape[1] != 3 or pr.shape != (sv.shape[0],):
        raise ValueError("expected sv_ecef shape (n_sv, 3) and pseudoranges shape (n_sv,)")
    if not math.isfinite(sigma_pr) or sigma_pr <= 0:
        raise ValueError("sigma_pr must be positive and finite")
    if not 0 < p_fa < 1:
        raise ValueError("p_fa must be between zero and one")
    if (
        isinstance(max_exclusions, bool)
        or not isinstance(max_exclusions, (int, np.integer))
        or max_exclusions < 0
    ):
        raise ValueError("max_exclusions must be a nonnegative integer")

    if pr.size < 5:
        raise ValueError("RAIM needs >= 5 usable pseudoranges")
    # The range solver already skips unavailable observations and leaves
    # NaN residuals. Avoid a second validity scan on complete epochs.
    kept = list(range(pr.size))
    excluded: list[int] = []
    while True:
        sub_sv, sub_pr = (sv, pr) if not excluded else (sv[kept], pr[kept])
        sol = _solve_ranges(sub_sv, sub_pr, initial_guess, max_iter, tol)
        residuals = sol["residuals"]
        sse = float(residuals @ residuals)
        if math.isnan(sse):
            kept = np.flatnonzero(np.isfinite(residuals)).tolist()
            if len(kept) < 5:
                raise ValueError("RAIM needs >= 5 usable pseudoranges")
            sub_sv = sub_sv[kept]
            residuals = sol["residuals"] = residuals[kept]
            sse = float(residuals @ residuals)
        test = sse / sigma_pr / sigma_pr
        threshold = _chi2_threshold(p_fa, len(kept) - 4)
        failed = test > threshold
        if not failed or len(excluded) >= max_exclusions or len(kept) == 5:
            break

        # For equal range noise, residual variance is sigma² * (1 - h_ii),
        # where h_ii is leverage in the linearized fit. A high-leverage
        # faulty SV can have a smaller raw residual than a healthy one.
        diff = sub_sv - sol["position"]
        design = np.ones((len(kept), 4))
        design[:, :3] = diff / np.linalg.norm(diff, axis=1)[:, None]
        q, _ = np.linalg.qr(design)
        variance = 1.0 - np.einsum("ij,ij->i", q, q)
        # Removing an observation with unit leverage destroys observability.
        scores = np.full(len(kept), -np.inf)
        np.divide(
            residuals * residuals,
            variance,
            out=scores,
            where=variance > 64 * np.finfo(float).eps,
        )
        worst = int(np.argmax(scores))
        excluded.append(kept.pop(worst))
        initial_guess = sol["position"]

    sol.update(
        raim_test=test,
        raim_threshold=threshold,
        fault_detected=bool(excluded) or failed,
        excluded_svs=excluded,
        used_svs=kept,
        raim_failed=failed,
    )
    return sol


_GPS_F1 = 1575.42e6
_GPS_F2 = 1227.60e6
_GAMMA_L2 = (_GPS_F1 / _GPS_F2) ** 2


def _group_delay_rows(nav, field: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Gather finite NAV cells by physical PRN, respecting Galileo signal validity."""
    from .keplerian import _nav_field, _NavRows

    if field not in nav:
        return np.empty(0, "U3"), np.empty(0, "datetime64[ns]"), np.empty(0)
    if "sv" not in nav or "time" not in nav:
        raise ValueError("group delay selection requires NAV sv and time coordinates")
    variable = _nav_field(nav, field)
    data = np.asarray(variable.values, dtype=float)
    rows = _NavRows(nav, variable, np.isfinite(data), None)
    values = np.atleast_1d(data[rows.index])
    if field not in ("BGDe5a", "BGDe5b"):
        return rows.sv, rows.toc, values

    # RINEX 3.05 Table A8. I/NAV supplies both BGDs. F/NAV only
    # supplies E5a/E1, even when zero is written into the other slot.
    if rows.message is not None:
        message = rows.message.astype(str, copy=False)
        inav, fnav = message == "INAV", message == "FNAV"
    elif "DataSrc" in nav:
        source = rows.get("DataSrc")
        valid = (
            np.isfinite(source) & (source >= 0) & (source < 2**31) & (source == np.floor(source))
        )
        bits = np.where(valid, source, 0).astype(np.int64) & 7
        inav, fnav = ((bits & 5) != 0) & ((bits & 2) == 0), bits == 2
    else:
        # Preselected tables without source metadata retain their
        # original meaning: every finite entry is an eligible delay.
        return rows.sv, rows.toc, values

    # Put F/NAV first at equal epochs for E5a/E1, the combination used
    # by the F/NAV clock. Keep input order within each message family.
    order = np.flatnonzero(inav)
    if field == "BGDe5a":
        order = np.concatenate((np.flatnonzero(fnav), order))
    return rows.sv[order], rows.toc[order], values[order]


def _group_delay_age(max_age_s: float | None) -> int | None:
    if max_age_s is None:
        return None
    if (
        isinstance(max_age_s, bool)
        or not isinstance(max_age_s, (int, float, np.integer, np.floating))
        or not math.isfinite(max_age_s)
        or max_age_s < 0
    ):
        raise ValueError("max_age_s must be finite and nonnegative")
    # No two datetime64[ns] calendar labels can be further apart.
    if max_age_s >= 2**64 / 1e9:
        return None
    return math.floor(float(max_age_s) * 1e9)


def _delay_epoch(epoch) -> np.ndarray:
    stamp = _datetime_ns(epoch, utc=True, allow_iso=True)
    if stamp.ndim or stamp == np.iinfo(np.int64).min:
        raise ValueError("epoch must be one valid calendar reading")
    return stamp


class GroupDelayIndex:
    """Prepare one NAV group-delay field for repeated snapshots or grids.

    The input can be a dense or compact navigation dataset. Selection
    follows :func:`tgd_from_nav`, including simultaneous Galileo messages.
    Time arguments use the native calendar labels of the chosen field
    (e.g. BDT for legacy BeiDou). The index is a snapshot. Rebuild it
    after changing the source data.

    For an OBS dataset in the same time system, the following returns
    seconds in ``(time, sv)`` order, with NaN for unavailable delays.

    >>> delays = GroupDelayIndex(nav, field="TGD")  # doctest: +SKIP
    >>> seconds = delays.sample(obs.sv.values, obs.time.values[:, None])  # doctest: +SKIP
    """

    def __init__(self, nav, *, field: str = "TGD") -> None:
        from .broadcast import _Index

        self.field = field
        labels, self._times, self._values = _group_delay_rows(nav, field)
        self._index = _Index(labels, self._times, np.ones(labels.size, dtype=bool))
        self._labels = np.unique(labels)

    def at(self, epoch, *, max_age_s: float | None = None) -> dict[str, float]:
        """Return a delay dictionary at one epoch, omitting missing and expired values."""
        time = _delay_epoch(epoch).view("datetime64[ns]")
        values = self.sample(self._labels, time, max_age_s=max_age_s)
        valid = np.isfinite(values)
        return dict(zip(self._labels[valid].tolist(), values[valid].tolist(), strict=True))

    def sample(
        self, sv: ArrayLike, time: ArrayLike, *, max_age_s: float | None = None
    ) -> np.ndarray:
        """Return delays in seconds with ``sv`` and ``time`` broadcast together.

        Missing satellites, NaT times, future-only broadcasts or records
        older than ``max_age_s`` produce NaN. The age limit is inclusive
        and defaults to unlimited. The result has the broadcast shape,
        including a zero-dimensional array for one scalar lookup.
        """
        from .keplerian import _physical_prns

        age = _group_delay_age(max_age_s)
        labels = np.asarray(sv, dtype=str)
        labels = _physical_prns(labels.ravel()).reshape(labels.shape)
        times = _datetime_ns(time, utc=True, allow_iso=True).view("datetime64[ns]")
        shape = np.broadcast_shapes(labels.shape, times.shape)
        if not self._index.rows.size:
            return np.full(shape, np.nan)
        result = np.empty(shape)

        # Broadcast small input vectors without expanding an entire
        # station day into arrays of repeated labels and search keys.
        with np.nditer(
            (labels, times, result),
            flags=["external_loop", "buffered", "zerosize_ok"],
            op_flags=[["readonly"], ["readonly"], ["writeonly"]],
            order="C",
            buffersize=32_768,
        ) as blocks:
            for names, epochs, output in blocks:
                rows, valid = self._index.select(names, epochs, "available")
                if age is not None:
                    # Valid ages are nonnegative. Unsigned subtraction
                    # also supports archives spanning more than 292 years.
                    delta = epochs.view(np.uint64) - self._times[rows].view(np.uint64)
                    valid &= delta <= age
                output[:] = np.where(valid, self._values[rows], np.nan)
        return result


def tgd_from_nav(
    nav, epoch, *, field: str = "TGD", max_age_s: float | None = None
) -> dict[str, float]:
    """Return the latest finite group delay in seconds for each physical satellite.

    Both dense and ``records=True`` NAV datasets are supported. The
    cutoff is the clock reference epoch (``time <= epoch``), independent
    of input order. This is a field lookup and does not screen satellite
    health or establish when a message was received. Use
    :class:`GroupDelayIndex` for repeated lookups and grids.

    Parameters
    ----------
    nav:
        NAV dataset with satellite and time coordinates. Simultaneous
        records such as ``E01_1`` belong to PRN ``E01``. Ties use the
        first eligible row. With Galileo message type or data-source
        bits, only I/NAV supplies ``BGDe5b``. F/NAV takes precedence
        over I/NAV for ``BGDe5a`` at the same epoch.
    epoch:
        Datetime, numpy.datetime64 or ISO reading in the NAV field's
        native time scale (e.g. BDT for BeiDou). Explicit offsets are
        normalized to UTC clock readings. No leap seconds are applied.
    field:
        ``TGD`` for GPS by default. Other examples include Galileo
        ``BGDe5a`` and ``BGDe5b`` and legacy BeiDou ``TGD1`` (B1I)
        and ``TGD2`` (B2I), both referenced to B3I. Values retain the
        broadcast sign and have no frequency scaling applied.
    max_age_s:
        Optional maximum age from the clock epoch in seconds, inclusive.
        Zero requires an exact timestamp. The default allows all past epochs.
    """
    stamp = _delay_epoch(epoch)
    age = _group_delay_age(max_age_s)
    labels, times, values = _group_delay_rows(nav, field)
    ns = times.view(np.int64)
    valid = ~np.isnat(times) & (ns <= stamp)
    if age is not None:
        valid &= ns >= max(np.iinfo(np.int64).min, int(stamp) - age)
    idx = np.flatnonzero(valid)
    if not idx.size:
        return {}
    # Stable tie handling and no sorted-input assumption. Sorting only
    # candidates keeps sparse mixed-constellation grids inexpensive.
    order = idx[np.lexsort((-ns[idx], labels[idx]))]
    names = labels[order]
    first = order[np.r_[True, names[1:] != names[:-1]]]
    return dict(zip(labels[first].tolist(), values[first].tolist(), strict=True))


def apply_tgd_correction(
    pseudoranges: ArrayLike,
    sv_labels: ArrayLike,
    tgd_by_sv: dict[str, float],
    *,
    gamma: float = 1.0,
) -> np.ndarray:
    """Subtract the broadcast group delay from each pseudorange.

    The standard correction is ``PR_corrected = PR - c * gamma * TGD``.
    For GPS, ``gamma=1`` on L1 and ``gamma=(f_L1/f_L2)**2`` on L2. For the
    ionosphere-free L1/L2 combination, TGD cancels and ``gamma=0`` leaves
    the pseudoranges unchanged.

    Parameters
    ----------
    pseudoranges:
        ``(..., n_sv)`` pseudoranges in meters. All epochs must use
        the same delay map. For time-varying delays use
        :meth:`GroupDelayIndex.sample` and apply the formula above.
    sv_labels:
        One-dimensional SV identifiers along the final axis. Missing
        and non-finite delays leave that satellite unchanged.
    tgd_by_sv:
        ``{sv_label: tgd_seconds}`` map, typically from :func:`tgd_from_nav`.
    gamma:
        Frequency scale. 1.0 for the primary frequency, ``(f1/f2)**2`` for
        the secondary, 0 for the ionosphere-free combination.

    Returns
    -------
    ndarray
        Corrected pseudoranges (a copy).
    """
    labels = np.asarray(sv_labels, dtype=str)
    if labels.ndim != 1 or np.shape(pseudoranges)[-1:] != labels.shape:
        raise ValueError("sv_labels must match the last axis of pseudoranges")
    if not isinstance(gamma, (float, int, np.floating, np.integer)) or not math.isfinite(gamma):
        raise ValueError("gamma must be a finite scalar")
    out = np.array(pseudoranges, dtype=float, copy=True)
    if gamma == 0.0:
        return out
    delays = np.array([tgd_by_sv.get(sv, 0.0) for sv in labels], dtype=float)
    delays[~np.isfinite(delays)] = 0.0
    out -= _C * gamma * delays
    return out


_OMEGA_EARTH = 7.2921151467e-5  # WGS-84 Earth rotation rate, rad/s


def apply_light_time_and_earth_rotation(
    sp3,
    receive_time,
    rx_ecef: ArrayLike,
    sv_label: ArrayLike,
    *,
    order: int = 10,
    max_iter: int = 3,
    extrapolate: bool = True,
    max_gap: float | None = None,
) -> np.ndarray:
    """Interpolate satellite ECEF positions at signal-emission times.

    A GPS signal takes ~70 ms to travel from satellite to receiver. During
    that interval the satellite moves ~300 m along its orbit and the Earth
    rotates ~32 m at the equator. For sub-meter positioning, both effects
    are corrected by an iterative fixed-point loop:

    1. Compute the range from ``rx_ecef`` to the satellite at receive time.
    2. Light time = range / c.
    3. Interpolate the SP3 to ``receive_time - light_time`` (emission time).
    4. Rotate the resulting position around the Earth's z-axis by
       ``-Omega_e * light_time`` so the ECEF frame at emission lines up
       with the ECEF frame at receive.
    5. Repeat until the light-time changes by less than a nanosecond,
       which happens within 2-3 iterations.

    Parameters
    ----------
    sp3:
        Dataset with positions in km or m, indicated by
        ``sp3.position.attrs["units"]``. Untagged positions retain the
        historical SP3 convention of km.
    receive_time:
        One epoch or a one-dimensional array of epochs when signals
        arrived, in the product's time system. Explicit ISO offsets are
        normalized to UTC calendar readings without leap-second shifts.
        This geometric calculation assumes clock-corrected receive times.
    rx_ecef:
        Receiver ECEF position in meters, shape ``(3,)``, or a moving
        receiver track of shape ``(n_times, 3)``.
    sv_label:
        One satellite identifier (e.g. ``"G07"``) or a one-dimensional
        array of satellites. Every satellite is evaluated at every epoch.
    order:
        Lagrange interpolation order for the SP3 lookup. Default 10.
    max_iter:
        Cap on the fixed-point iteration. Default 3 is plenty.
    extrapolate, max_gap:
        As in :func:`rinexpy.interpolate_sp3`, for both receive and
        transmission times. Extrapolation is enabled by default to allow
        transmission shortly before the first product epoch. Use False
        to require full product coverage.

    Returns
    -------
    ndarray
        Corrected positions in meters, shape ``(n_times, n_sv, 3)`` with
        scalar input axes omitted. One satellite at one scalar epoch
        returns ``(3,)``. Missing positions, NaT and unavailable
        interpolation windows yield NaN.
    """
    from .interp import _interpolate_positions, _orbit_table
    from .sp3 import _xyz_order

    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    times = _datetime_ns(receive_time, utc=True, allow_iso=True).view("datetime64[ns]")
    rx = np.asarray(rx_ecef, dtype=float)
    labels = np.asarray(sv_label, dtype=str)
    if times.ndim > 1 or labels.ndim > 1:
        raise ValueError("receive_time and sv_label must be scalar or one-dimensional")
    if rx.shape != (3,) and rx.shape != times.shape + (3,):
        raise ValueError("rx_ecef must be a single (3,) position or one per receive_time")

    source, position, span = _orbit_table(sp3, order, max_gap)
    unit = position.attrs.get("units", "km")
    if unit not in ("km", "m"):
        raise ValueError("SP3 position units must be km or m")
    index = sp3.get_index("sv")
    if not index.is_unique:
        raise ValueError("SP3 satellite labels must be unique")
    if labels.ndim == 0:
        column = index.get_loc(labels.item())
        selected = position.isel(sv=slice(column, column + 1))
    else:
        columns = index.get_indexer(labels)
        if (columns < 0).any():
            raise KeyError(f"satellite absent from SP3: {labels[columns < 0][0]}")
        selected = position.isel(sv=columns)
    xyz = np.array(_xyz_order(selected).values, dtype=float, copy=True, order="C")
    # Missing SP3 samples must not draw neighbouring orbits toward Earth.
    xyz[(xyz == 0).all(axis=-1) | ~np.isfinite(xyz).all(axis=-1)] = np.nan
    if unit == "km":
        xyz *= 1_000

    # All satellites share the receive times, so reuse the interpolation
    # weights here. Each subsequent iteration has distinct transmit epochs.
    query = times.reshape(-1)
    result = _interpolate_positions(
        source, xyz, query, span, extrapolate=extrapolate, max_gap=max_gap
    )
    receivers = np.broadcast_to(rx, (query.size, 3))
    for j in range(labels.size):
        orbit = np.ascontiguousarray(xyz[:, j : j + 1])
        for start in range(0, query.size, 32_768):
            rows = slice(start, start + 32_768)
            _correct_flight_track(
                source,
                orbit,
                span,
                query[rows],
                receivers[rows],
                result[rows, j],
                max_iter=max_iter,
                extrapolate=extrapolate,
                max_gap=max_gap,
            )
    return result.reshape((*times.shape, *labels.shape, 3))


def _correct_flight_track(
    source: np.ndarray,
    orbit: np.ndarray,
    span: int,
    times: np.ndarray,
    rx: np.ndarray,
    pos: np.ndarray,
    *,
    max_iter: int,
    extrapolate: bool,
    max_gap: float | None,
) -> None:
    """Refine one satellite's receive-frame positions in place."""
    from .interp import _interpolate_positions

    previous = np.zeros(times.size)
    for _ in range(max_iter):
        with np.errstate(over="ignore", invalid="ignore"):
            delta = pos - rx
            ns = np.sqrt(np.einsum("ij,ij->i", delta, delta)) * (1e9 / _C)
        valid = ns < 2**63  # excludes NaN, infinity and out-of-range delays
        pos[~valid] = np.nan
        ns[~valid] = 0.0
        update = valid & (np.abs(ns - previous) >= 1.0)
        if not update.any():
            break
        previous = ns
        # Convergence must not depend on other satellites or epochs.
        rows = slice(None) if update.all() else np.flatnonzero(update)
        flight = ns[rows]
        emission = times[rows] - np.rint(flight).astype("timedelta64[ns]")
        emission[emission > times[rows]] = np.datetime64("NaT", "ns")  # underflow
        transmit = _interpolate_positions(
            source, orbit, emission, span, extrapolate=extrapolate, max_gap=max_gap
        )[:, 0]
        angle = flight * (1e-9 * _OMEGA_EARTH)
        c, s = np.cos(angle), np.sin(angle)
        x, y, z = transmit.T
        pos[rows, 0] = c * x + s * y
        pos[rows, 1] = c * y - s * x
        pos[rows, 2] = z


def iono_free_phase(
    l1_m: np.ndarray,
    l2_m: np.ndarray,
    *,
    f1: float = _GPS_F1,
    f2: float = _GPS_F2,
) -> np.ndarray:
    """Iono-free carrier-phase combination, in meters.

    Same formula as :func:`iono_free_pseudorange` but applied to carrier
    phase (passed in meters, i.e. cycles * wavelength):
    ``L_IF = (alpha * L1 - L2) / (alpha - 1)``, ``alpha = (f1/f2)**2``.

    Parameters
    ----------
    l1_m, l2_m:
        ``(n,)`` carrier phase on the two frequencies, in meters.
    f1, f2:
        Frequencies in Hz. Defaults are GPS L1, L2.

    Returns
    -------
    ndarray
        Iono-free phase in meters.
    """
    alpha = (f1 / f2) ** 2
    l1 = np.asarray(l1_m, dtype=float)
    l2 = np.asarray(l2_m, dtype=float)
    return (alpha * l1 - l2) / (alpha - 1.0)


def iono_free_pseudorange(
    p1_m: np.ndarray,
    p2_m: np.ndarray,
    *,
    f1: float = _GPS_F1,
    f2: float = _GPS_F2,
) -> np.ndarray:
    """Form the ionosphere-free pseudorange combination.

    ``PR_IF = (alpha * P1 - P2) / (alpha - 1)``, with ``alpha = (f1/f2)**2``.
    Cancels the first-order ionospheric delay (which scales as 1/f^2).
    Residual second-order iono is sub-cm and ignored here.

    Parameters
    ----------
    p1_m, p2_m:
        ``(n_sv,)`` pseudoranges on the two frequencies, in meters.
    f1, f2:
        Frequencies in Hz. Defaults are GPS L1, L2.

    Returns
    -------
    ndarray
        ``(n_sv,)`` iono-free pseudorange in meters.
    """
    alpha = (f1 / f2) ** 2
    p1 = np.asarray(p1_m, dtype=float)
    p2 = np.asarray(p2_m, dtype=float)
    return (alpha * p1 - p2) / (alpha - 1.0)


def ppp_solve_code_only(
    pseudoranges_if: np.ndarray,
    sv_ecef: np.ndarray,
    sat_clock_s: np.ndarray,
    *,
    tropospheric_delay_m: np.ndarray | None = None,
    initial_guess: tuple[float, float, float] = (0.0, 0.0, 0.0),
    max_iter: int = 20,
    tol: float = 1e-3,
) -> dict:
    """Float code-only Precise Point Positioning.

    Per-epoch least-squares solve for ``(x, y, z, dt_rx)`` using the
    ionosphere-free pseudorange combination and precise satellite
    products. Differs from :func:`spp_solve` in that the caller supplies
    precise satellite ECEF positions (typically from SP3 +
    :func:`rinexpy.interp.interpolate_sp3`), precise satellite clock
    offsets (from CLK + :func:`rinexpy.clk.interpolate_clk`), and an
    optional tropospheric delay correction (e.g. Saastamoinen or VMF1).

    Expected accuracy: 30 - 50 cm horizontal, 50 - 100 cm vertical with
    IGS final SP3 + CLK and a Saastamoinen-grade tropo model. Cm-level
    accuracy needs carrier-phase observations with ambiguity estimation,
    which is a follow-up.

    Parameters
    ----------
    pseudoranges_if:
        ``(n_sv,)`` iono-free pseudorange in meters, e.g. from
        :func:`iono_free_pseudorange`.
    sv_ecef:
        ``(n_sv, 3)`` precise satellite positions at signal emission
        time, in meters ECEF.
    sat_clock_s:
        ``(n_sv,)`` precise satellite clock offsets in seconds. Positive
        means the satellite clock is ahead of true GPS time. Subtracted
        from the pseudorange as ``PR + c * dt_sat``.
    tropospheric_delay_m:
        Optional ``(n_sv,)`` slant tropospheric delay in meters (e.g.
        :func:`rinexpy.geodesy.saastamoinen` evaluated per SV). Subtracted
        from the pseudorange.
    initial_guess:
        ECEF receiver position guess; default Earth's center.
    max_iter:
        Iteration cap. Raises ``RuntimeError`` if not converged in time.
    tol:
        Convergence tolerance on the position update norm, in meters.

    Returns
    -------
    dict
        Same keys as :func:`spp_solve`: ``position`` (ECEF tuple),
        ``clock_bias`` (s), ``n_iter`` (int), ``residuals``
        (``(n_sv,)``), ``lla`` (lat, lon, alt). Post-fit residuals are in
        metres. Missing ranges or products leave NaNs in their original
        slots and do not contribute to the solution.

    Raises
    ------
    ValueError
        If fewer than 4 SVs are supplied or input shapes don't match.
    RuntimeError
        If the iteration does not converge within ``max_iter``.
    """
    pr = np.asarray(pseudoranges_if, dtype=float)
    sv = np.asarray(sv_ecef, dtype=float)
    dt_sv = np.asarray(sat_clock_s, dtype=float)
    if sv.ndim != 2 or sv.shape[1] != 3:
        raise ValueError(f"sv_ecef must have shape (n_sv, 3), got {sv.shape}")
    if pr.shape != (sv.shape[0],) or dt_sv.shape != pr.shape:
        raise ValueError(
            f"input shapes must match: PR={pr.shape}, SV={sv.shape}, dt_sat={dt_sv.shape}"
        )

    # Positive satellite clock offsets shorten the measured range.
    corrected = pr + _C * dt_sv
    if tropospheric_delay_m is not None:
        tropo = np.asarray(tropospheric_delay_m, dtype=float)
        if tropo.shape != pr.shape:
            raise ValueError("tropospheric_delay_m shape must match pseudoranges_if")
        corrected -= tropo
    return _solve_ranges(sv, corrected, initial_guess, max_iter, tol)


def ppp_solve_static_batch(
    pr_if: np.ndarray,
    phase_if: np.ndarray,
    sv_ecef: np.ndarray,
    sat_clock_s: np.ndarray,
    *,
    tropo: np.ndarray | None = None,
    initial_position: tuple[float, float, float],
    sigma_code: float = 1.0,
    sigma_phase: float = 0.005,
    max_iter: int = 10,
    tol: float = 1e-3,
    slip_mask: ArrayLike | None = None,
    split_on_gaps: bool = False,
) -> dict:
    """Static-receiver float-ambiguity carrier-phase PPP across many epochs.

    Solves a weighted least-squares problem for

        x = [dx, dy, dz, dt_1, ..., dt_n_epoch, dN_1, ..., dN_n_sv]

    where ``(dx, dy, dz)`` is the position offset from ``initial_position``,
    ``dt_k`` is the receiver clock at epoch ``k`` (in seconds), and ``dN_i``
    is the float iono-free phase ambiguity for SV ``i`` (in meters,
    constant across all epochs).

    Code observations: ``PR_IF - geom = -u·dx + c·dt_k + noise(sigma_code)``
    Phase observations: ``L_IF  - geom = -u·dx + c·dt_k + dN_i + noise(sigma_phase)``

    Weights are inverse variances. The solver subtracts weighted epoch
    means to eliminate each clock before solving the small system for
    the position and observed phase ambiguities. The full design matrix
    would need one column per epoch and is never materialized.

    By default each satellite has one ambiguity for the session. Use
    ``slip_mask`` for discontinuities, ``split_on_gaps`` for breaks in
    tracking, or both. Each resulting phase arc has its own ambiguity.
    Completed arcs are eliminated in time order so the working matrix
    has at most one active ambiguity slot per satellite.

    Parameters
    ----------
    pr_if:
        ``(n_epoch, n_sv)`` iono-free code pseudoranges in meters. NaN
        for missing observations.
    phase_if:
        ``(n_epoch, n_sv)`` iono-free phase observations in meters.
    sv_ecef:
        ``(n_epoch, n_sv, 3)`` precise satellite positions at signal
        emission time (use :func:`apply_light_time_and_earth_rotation`
        per epoch beforehand).
    sat_clock_s:
        ``(n_epoch, n_sv)`` precise satellite clock offsets in seconds.
    tropo:
        Optional ``(n_epoch, n_sv)`` slant tropospheric delay in meters.
    initial_position:
        ECEF receiver position guess in meters. Pull from the OBS marker
        XYZ or a code-only PPP first pass.
    sigma_code, sigma_phase:
        1-sigma observation noise. Defaults 1.0 m for code, 5 mm for
        phase.
    max_iter, tol:
        LSQ outer-iteration cap and convergence threshold on the
        position update norm, in meters.
    slip_mask:
        Optional Boolean array with the same epoch and satellite order
        as ``pr_if``. True starts a new phase ambiguity for that satellite
        before the current sample. A flag on a missing sample takes
        effect at the next usable phase. If both inputs are labelled,
        their time, satellite and picosecond coordinates must agree.
    split_on_gaps:
        Also start a new ambiguity after one or more missing phase rows
        or unavailable products. Mark time jumps without intervening
        rows directly in ``slip_mask``.

    Returns
    -------
    dict
        ``position`` (tuple ECEF in m), ``clock_per_epoch``
        ``(n_epoch,)`` in seconds, ``ambiguities_m`` ``(n_sv,)``,
        ``n_iter`` (int), ``code_residuals`` and ``phase_residuals``
        in metres, flattened separately in epoch-major order over usable
        observations. Empty epochs have NaN clocks. Satellites without
        phase have NaN ambiguities. Missing positions, satellite clocks
        or tropospheric corrections disable both measurements for that slot.

        With either arc option, ``ambiguities_m`` reports the last usable
        arc per satellite. ``arc_id`` has shape ``(n_epoch, n_sv)`` and
        indexes ``arc_ambiguities_m``, with -1 where no phase was used.
        ``arc_sv_index``, ``arc_start_index`` and ``arc_stop_index`` give
        the zero-based satellite column and half-open epoch span of each
        arc, in satellite order then chronological order.

    Raises
    ------
    ValueError
        If inputs are inconsistent or there are fewer observations than
        active unknowns.
    RuntimeError
        If the geometry is rank deficient or the position fails to converge.
    """
    return _ppp_solve_static_batch_with_constraints(
        pr_if,
        phase_if,
        sv_ecef,
        sat_clock_s,
        tropo=tropo,
        initial_position=initial_position,
        sigma_code=sigma_code,
        sigma_phase=sigma_phase,
        ambig_constraints={},
        max_iter=max_iter,
        tol=tol,
        slip_mask=slip_mask,
        split_on_gaps=split_on_gaps,
    )


def ppp_solve_static_batch_with_ar(
    pr_if: np.ndarray,
    phase_if: np.ndarray,
    sv_ecef: np.ndarray,
    sat_clock_s: np.ndarray,
    *,
    p1_m: np.ndarray,
    p2_m: np.ndarray,
    phi1_cycles: np.ndarray,
    phi2_cycles: np.ndarray,
    tropo: np.ndarray | None = None,
    initial_position: tuple[float, float, float],
    sigma_code: float = 1.0,
    sigma_phase: float = 0.005,
    sigma_wl_cycles: float = 0.25,
    sigma_nl_cycles: float = 0.15,
    max_iter: int = 10,
    tol: float = 1e-3,
    slip_mask: ArrayLike | None = None,
    split_on_gaps: bool = False,
) -> dict:
    """Closed-loop static PPP with integer ambiguity resolution.

    Pipeline:

    1. Float solve via :func:`ppp_solve_static_batch` using the iono-free
       code + phase observations.
    2. For each SV or uninterrupted tracking arc, attempt
       :func:`rinexpy.multifreq.fix_iono_free_ambiguity` on the raw L1/L2
       code + phase observations using the float iono-free ambiguity
       from step 1.
    3. If any SVs got integer fixes, re-run the batch LSQ with those
       ambiguities held at their fixed values via tight pseudo-
       observation rows (sigma 1 mm). Ambiguities that didn't fix stay
       as float unknowns.

    Keep both the float and constrained fits for comparison. An accepted
    integer hypothesis can be wrong, especially on short or noisy arcs.
    Use bias-corrected observations for meaningful integer tests.

    Parameters
    ----------
    pr_if, phase_if, sv_ecef, sat_clock_s, tropo, initial_position,
    sigma_code, sigma_phase, max_iter, tol, slip_mask, split_on_gaps:
        As for :func:`ppp_solve_static_batch`.
    p1_m, p2_m, phi1_cycles, phi2_cycles:
        ``(n_epoch, n_sv)`` raw L1 / L2 code (m) and phase (cycles).
        Used by per-SV AR. NaN entries are tolerated.
    sigma_wl_cycles, sigma_nl_cycles:
        Per-SV fix-acceptance thresholds, passed to
        :func:`fix_iono_free_ambiguity`.

    Returns
    -------
    dict
        ``{"float": <ppp_solve_static_batch dict>,
           "fixed": <re-solved dict>,
           "fixed_ambig_mask": ndarray[bool] of shape (n_sv,),
           "n1_per_sv": ndarray[int|nan] of shape (n_sv,),
           "n2_per_sv": ndarray[int|nan] of shape (n_sv,),
           "ar_applied": bool}``.
        If no ambiguities were fixed, ``fixed`` is the float solution and
        ``ar_applied`` is False. With either arc option, ``fixed_arc_mask``,
        ``n1_per_arc`` and ``n2_per_arc`` follow the same arc order as
        ``float["arc_ambiguities_m"]``. Per-SV arrays then summarize the
        last usable arc, even if an earlier arc had a successful fix.
    """
    from .multifreq import fix_iono_free_ambiguity

    shape = np.shape(pr_if)
    raw = [np.asarray(x, dtype=float) for x in (p1_m, p2_m, phi1_cycles, phi2_cycles)]
    if any(x.shape != shape for x in raw):
        raise ValueError("raw code and phase arrays must match pr_if shape")
    float_sol = ppp_solve_static_batch(
        pr_if,
        phase_if,
        sv_ecef,
        sat_clock_s,
        tropo=tropo,
        initial_position=initial_position,
        sigma_code=sigma_code,
        sigma_phase=sigma_phase,
        max_iter=max_iter,
        tol=tol,
        slip_mask=slip_mask,
        split_on_gaps=split_on_gaps,
    )

    n_sv = shape[1]
    segmented = "arc_id" in float_sol
    ambiguities = float_sol["arc_ambiguities_m"] if segmented else float_sol["ambiguities_m"]
    fixed_mask = np.zeros(ambiguities.size, dtype=bool)
    n1_arr = np.full(ambiguities.size, np.nan)
    n2_arr = np.full(ambiguities.size, np.nan)
    constraints: dict[int, float] = {}

    for group, ambiguity in enumerate(ambiguities):
        if not np.isfinite(ambiguity):
            continue
        if segmented:
            j = float_sol["arc_sv_index"][group]
            span = slice(float_sol["arc_start_index"][group], float_sol["arc_stop_index"][group])
            keep = float_sol["arc_id"][span, j] == group
            # Omit missing phase or product rows inside the original arc.
            samples = [x[span, j][keep] for x in raw]
        else:
            samples = [x[:, group] for x in raw]
        ar = fix_iono_free_ambiguity(
            samples[0],
            samples[1],
            samples[2],
            samples[3],
            float(ambiguity),
            sigma_wl_cycles=sigma_wl_cycles,
            sigma_nl_cycles=sigma_nl_cycles,
        )
        if ar["wl_fixed"] and ar["nl_fixed"] and ar["parity_ok"]:
            fixed_mask[group] = True
            constraints[group] = ar["fixed_iono_free_ambig_m"]
            n1_arr[group] = ar["n1"]
            n2_arr[group] = ar["n2"]

    fixed_sol = float_sol
    if constraints:
        fixed_sol = _ppp_solve_static_batch_with_constraints(
            pr_if,
            phase_if,
            sv_ecef,
            sat_clock_s,
            tropo=tropo,
            initial_position=float_sol["position"],
            sigma_code=sigma_code,
            sigma_phase=sigma_phase,
            ambig_constraints=constraints,
            max_iter=max_iter,
            tol=tol,
            slip_mask=slip_mask,
            split_on_gaps=split_on_gaps,
        )
    result = {
        "float": float_sol,
        "fixed": fixed_sol,
        "fixed_ambig_mask": fixed_mask,
        "n1_per_sv": n1_arr,
        "n2_per_sv": n2_arr,
        "ar_applied": bool(constraints),
    }
    if segmented:
        last = np.full(n_sv, -1, dtype=np.intp)
        np.maximum.at(last, float_sol["arc_sv_index"], np.arange(ambiguities.size))
        # Append an explicit empty slot for untracked satellites.
        result.update(
            fixed_arc_mask=fixed_mask,
            n1_per_arc=n1_arr,
            n2_per_arc=n2_arr,
            fixed_ambig_mask=np.append(fixed_mask, False)[last],
            n1_per_sv=np.append(n1_arr, np.nan)[last],
            n2_per_sv=np.append(n2_arr, np.nan)[last],
        )
    return result


def _ppp_solve_static_batch_with_constraints(
    pr_if: np.ndarray,
    phase_if: np.ndarray,
    sv_ecef: np.ndarray,
    sat_clock_s: np.ndarray,
    *,
    tropo: np.ndarray | None,
    initial_position: tuple[float, float, float],
    sigma_code: float,
    sigma_phase: float,
    ambig_constraints: dict[int, float],
    max_iter: int,
    tol: float,
    slip_mask: ArrayLike | None = None,
    split_on_gaps: bool = False,
) -> dict:
    """Eliminate the diagonal clock block via a Schur complement.

    A fixed integer ambiguity contributes a 1 mm Gaussian prior. Float
    and constrained fits share the same observations and weight model.
    """
    from ._ambiguity_arcs import ArcElimination, phase_segments

    pr = np.asarray(pr_if, dtype=float)
    ph = np.asarray(phase_if, dtype=float)
    sv = np.asarray(sv_ecef, dtype=float)
    dt_sv = np.asarray(sat_clock_s, dtype=float)
    if pr.ndim != 2 or ph.shape != pr.shape or dt_sv.shape != pr.shape:
        raise ValueError("pr_if, phase_if and sat_clock_s must have shape (n_epoch, n_sv)")
    if sv.shape != (*pr.shape, 3):
        raise ValueError("sv_ecef must have shape (n_epoch, n_sv, 3)")
    rx = np.array(initial_position, dtype=float, copy=True)
    if rx.shape != (3,) or not np.isfinite(rx).all():
        raise ValueError("initial_position must contain three finite coordinates")
    if isinstance(max_iter, bool) or not isinstance(max_iter, (int, np.integer)) or max_iter < 1:
        raise ValueError("max_iter must be a positive integer")
    if not all(math.isfinite(x) and x > 0 for x in (sigma_code, sigma_phase, tol)):
        raise ValueError("sigma_code, sigma_phase and tol must be positive and finite")

    n_epoch, n_sv = pr.shape
    valid = np.isfinite(dt_sv)
    for axis in range(3):
        valid &= np.isfinite(sv[:, :, axis])
    if tropo is not None:
        tropo = np.asarray(tropo, dtype=float)
        if tropo.shape != pr.shape:
            raise ValueError("tropo must match pr_if shape")
        valid &= np.isfinite(tropo)
    has_code = valid & np.isfinite(pr)
    has_phase = valid & np.isfinite(ph)
    observed = has_code | has_phase
    epoch, sat = np.nonzero(observed)
    tracked_phase = has_phase.any(axis=0)
    tracked = np.flatnonzero(tracked_phase)
    arcs = phase_segments(has_phase, pr_if, slip_mask, split_on_gaps)
    if arcs is None:
        labels = sat
        active = tracked
        n_groups = n_sv
    else:
        # Rows with no phase have zero phase weight. Give them an in-range
        # placeholder so all measurement rows share the same gather.
        labels = np.maximum(arcs.ids[epoch, sat], 0)
        active = np.arange(arcs.sv_index.size)
        n_groups = max(1, active.size)
    n_state = 3 + active.size
    n_obs = np.count_nonzero(has_code) + np.count_nonzero(has_phase) + len(ambig_constraints)
    n_clocks = np.count_nonzero(observed.any(axis=1))
    if n_obs < n_state + n_clocks:
        raise ValueError(
            f"PPP static-batch has {n_obs} observations for {n_state + n_clocks} unknowns"
        )

    # Compact only the observed pairs. A missing code does not invalidate
    # a phase on the same satellite, or vice versa.
    xyz = sv[epoch, sat]
    correction = _C * dt_sv[epoch, sat]
    if tropo is not None:
        correction -= tropo[epoch, sat]
    use_code = has_code[epoch, sat]
    use_phase = has_phase[epoch, sat]
    code = np.where(use_code, pr[epoch, sat], 0.0) + correction
    phase = np.where(use_phase, ph[epoch, sat], 0.0) + correction

    # Centre the unknowns near the solution even for receivers whose
    # phase counters differ from the geometric range by millions of metres.
    amb = np.zeros(n_groups)
    if arcs is None:
        paired = has_code & has_phase
        paired_sv = np.flatnonzero(paired.any(axis=0))
        first = paired.argmax(axis=0)[paired_sv]
        amb[paired_sv] = ph[first, paired_sv] - pr[first, paired_sv]
    else:
        pair_rows = np.flatnonzero(use_code & use_phase)
        first = np.full(n_groups, epoch.size, dtype=np.intp)
        np.minimum.at(first, labels[pair_rows], pair_rows)
        first = first[first < epoch.size]
        amb[labels[first]] = phase[first] - code[first]

    # Scale all weights together, retaining the inverse-variance ratios.
    scale = min(sigma_code, sigma_phase)
    if ambig_constraints:
        scale = min(scale, 0.001)
    wc = (scale / sigma_code) ** 2
    wp = (scale / sigma_phase) ** 2
    if not wc or not wp:
        raise ValueError("unrepresentable code to phase weight ratio")
    code_w = wc * use_code
    phase_w = wp * use_phase
    weights = code_w + phase_w
    sums = np.bincount(epoch, weights, minlength=n_epoch)
    inverse = np.divide(1.0, sums, out=np.zeros(n_epoch), where=sums > 0)

    def mean(weighted_values: np.ndarray) -> np.ndarray:
        return np.bincount(epoch, weighted_values, minlength=n_epoch) * inverse

    def residuals(ranges: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # The optimal clock range at fixed XYZ and ambiguity is the
        # weighted mean of all corrected observations minus predictions.
        rc = code - ranges
        rp = phase - ranges - amb[labels]
        clocks = mean(code_w * rc + phase_w * rp)
        rc -= clocks[epoch]
        rp -= clocks[epoch]
        return rc, rp, clocks

    # For phase indicator matrix B and diagonal clock weights D, the
    # ambiguity block is diag(sum(B)) - B.T @ inv(D) @ B. It is constant
    # throughout the position iterations.
    fixed = np.array(list(ambig_constraints), dtype=int)
    targets = np.array(list(ambig_constraints.values()), dtype=float)
    prior = np.zeros(active.size)
    if fixed.size:
        if not np.isin(fixed, active).all() or not np.isfinite(targets).all():
            raise ValueError("fixed ambiguities must be finite and have usable phase observations")
        slots = np.searchsorted(active, fixed)
        prior[slots] = (scale / 0.001) ** 2
        amb[fixed] = targets

    coupling = wp * has_phase[:, tracked]
    factor = None
    if arcs is not None and active.size > tracked.size:
        factor = ArcElimination(arcs, tracked, coupling, inverse, prior)
        normal = np.empty((3, 3))
    else:
        normal = np.empty((n_state, n_state))
        normal[3:, 3:] = np.diag(coupling.sum(axis=0) + prior) - coupling.T @ (
            coupling * inverse[:, None]
        )
    del coupling
    rhs = np.empty(normal.shape[0])
    # Test rank against the original design scale. Eliminating many short
    # phase arcs can leave a small matrix dominated by round-off.
    rank_floor = 64.0 * np.finfo(float).eps * sums.sum()
    # One row per observed ambiguity. The first three columns couple to
    # position and the last holds the weighted phase residual.
    terms = np.empty((active.size, 4))

    for iteration in range(1, max_iter + 1):
        u = rx - xyz
        rho = np.sqrt(np.einsum("ij,ij->i", u, u))
        if rho.min() <= 0 or not np.isfinite(rho).all():
            raise RuntimeError("PPP static-batch requires finite, nonzero satellite ranges")
        u /= rho[:, None]
        rc, rp, _ = residuals(rho)

        # Weighted centering projects out the epoch clocks. The position
        # and ambiguity cross terms then need only three sums per SV.
        for axis in range(3):
            column = u[:, axis]
            column -= mean(weights * column)[epoch]
            terms[:, axis] = np.bincount(labels, phase_w * column, minlength=n_groups)[active]
        normal[:3, :3] = u.T @ (weights[:, None] * u)
        rhs[:3] = np.einsum("ij,i->j", u, code_w * rc + phase_w * rp)
        terms[:, 3] = np.bincount(labels, phase_w * rp, minlength=n_groups)[active]
        if fixed.size:
            terms[slots, 3] += prior[slots] * (targets - amb[fixed])
        if factor is None:
            normal[:3, 3:] = terms[:, :3].T
            normal[3:, :3] = terms[:, :3]
            rhs[3:] = terms[:, 3]
        else:
            solved = factor.solve(terms)
            normal -= terms[:, :3].T @ solved[:, :3]
            rhs -= terms[:, :3].T @ solved[:, 3]

        try:
            update, _, rank, singular_values = np.linalg.lstsq(normal, rhs, rcond=None)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError(f"PPP static-batch solve failed: {exc}") from exc
        if rank < normal.shape[0] or singular_values[-1] <= rank_floor:
            raise RuntimeError("PPP static-batch geometry or ambiguity system is rank deficient")
        rx += update[:3]
        if factor is None:
            amb[active] += update[3:]
        else:
            amb[active] += solved[:, 3] - solved[:, :3] @ update
        if np.linalg.norm(update[:3]) < tol:
            np.subtract(rx, xyz, out=u)
            rc, rp, clocks = residuals(np.sqrt(np.einsum("ij,ij->i", u, u)))
            clocks[sums == 0] = np.nan
            latest = np.full(n_sv, np.nan)
            latest[tracked] = amb[tracked] if arcs is None else amb[arcs.last[tracked]]
            result = {
                "position": (float(rx[0]), float(rx[1]), float(rx[2])),
                "clock_per_epoch": clocks / _C,
                "ambiguities_m": latest,
                "n_iter": iteration,
                "code_residuals": rc[use_code],
                "phase_residuals": rp[use_phase],
            }
            if arcs is not None:
                result.update(
                    arc_id=arcs.ids,
                    arc_sv_index=arcs.sv_index,
                    arc_start_index=arcs.start,
                    arc_stop_index=arcs.stop,
                    arc_ambiguities_m=amb[active],
                )
            return result
    raise RuntimeError(f"PPP static-batch did not converge in {max_iter} iterations")


__all__ = [
    "apply_klobuchar_correction",
    "apply_light_time_and_earth_rotation",
    "apply_tgd_correction",
    "iono_free_phase",
    "iono_free_pseudorange",
    "ppp_solve_code_only",
    "ppp_solve_static_batch",
    "ppp_solve_static_batch_with_ar",
    "spp_solve",
    "spp_solve_raim",
    "tgd_from_nav",
]
