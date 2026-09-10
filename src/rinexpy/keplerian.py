"""Convert Keplerian orbital elements to ECEF coordinates.

References
----------
- IS-GPS-200N, Table 20-IV
  https://www.gps.gov/sites/default/files/2025-07/IS-GPS-200N.pdf
- Galileo OS SIS ICD 2.1, Table 66
  https://www.gsc-europa.eu/sites/default/files/sites/all/files/Galileo_OS_SIS_ICD_v2.1.pdf
- RINEX 3.05, Section 4.1.3 and Table A8 (continuous Galileo weeks)
  https://files.igs.org/pub/data/format/rinex305.pdf
- IS-QZSS-PNT-003, Tables 5.6.1-3 and 5.6.2-3
  https://qzss.go.jp/en/technical/download/pdf/ps-is-qzss/is-qzss-pnt-003.pdf
- IRNSS SPS ICD 1.1, Appendix B
  https://www.isro.gov.in/media_isro/pdf/SateliteNavigation/irnss_sps_icd_version1.1-2017.pdf
- NavIC L1 SPS ICD 1.0, Appendix A
  https://www.isro.gov.in/media_isro/pdf/SateliteNavigation/NavIC_SPS_ICD_L1_final.pdf
- RINEX 4.02, Tables A10-A11, A20-A21 and A31 (modern clock epochs)
  https://files.igs.org/pub/data/format/rinex_4.02.pdf
- BDS-SIS-ICD-B1I-1.0, pp. 33-34 (MEO, IGSO and GEO transformations)
  https://www.unavco.org/help/glossary/docs/ICD_BeiDou_1.0_%282012%29_en.pdf
- BDS-SIS-ICD-B1C-1.0, Table 7-9 (modern MEO/IGSO)
  https://labsticc.univ-ubs.fr/nb_ldpc/matrices/BeiDou_2017_B1C.pdf
- ASCE manual chapter Ap03:
  https://ascelibrary.org/doi/pdf/10.1061/9780784411506.ap03
- Schwarz (2014), Keplerian Orbit Elements -> Cartesian State Vectors:
  https://downloads.rene-schwarz.com/download/M001-Keplerian_Orbit_Elements_to_Cartesian_State_Vectors.pdf
"""

from __future__ import annotations

import numpy as np
import xarray as xr

from ._common import _TIME_SYSTEMS
from ._nav import KEPLERIAN_FIELDS, NAV_LABEL
from .gpstime import _datetime_ns

# Gravitational parameters are specific to each broadcast model, in m³/s².
_GM = 3.986004418e14  # Galileo and BeiDou
_GPS_GM = 3.986005e14  # GPS
_OMEGA_E = 7.2921151467e-5  # [rad s^-1]    Earth's mean angular velocity
_BDS_OMEGA_E = 7.2921150e-5  # CGCS2000
_BDS_GEO_TILT = np.deg2rad(5)
_GPS_EPOCH = np.datetime64("1980-01-06", "ns")
_WEEK_S = 604800
_LAST_WEEK, _LAST_TOW_NS = divmod(
    np.iinfo(np.int64).max - int(_GPS_EPOCH.view(np.int64)), _WEEK_S * 1_000_000_000
)


def _systems(nav: xr.Dataset) -> set[str]:
    """An SV selection retains the original file's constellation metadata."""
    advertised = set(nav.attrs.get("svtype", ()))
    unknown = advertised.difference("GERSJCIM")
    if unknown:
        raise ValueError(f"unsupported satellite system {sorted(unknown)}")
    if "sv" in nav.coords:
        return set(np.unique(nav.variables["sv"].values.astype("U1")))
    if len(advertised) != 1:
        raise ValueError("mixed navigation data need an sv coordinate")
    return advertised


def _physical_prns(labels: np.ndarray) -> np.ndarray:
    """Only a numeric duplicate suffix may be removed from an SV label."""
    labels = labels.astype(str, copy=False)
    # The constellation was already selected or checked by _systems.
    # Validate ordinary compact labels without a Python loop or sort.
    if labels.dtype == np.dtype("U3"):
        digits = np.ascontiguousarray(labels).view("U1").reshape(-1, 3)[:, 1:]
        if np.all((digits >= "0") & (digits <= "9")):
            return labels
    for label in np.unique(labels):
        if NAV_LABEL.fullmatch(label) is None:
            raise ValueError(f"invalid NAV satellite label {str(label)!r}")
    return labels.astype("U3", copy=False)


def _nav_field(nav: xr.Dataset, name: str) -> xr.Variable:
    """Broadcast a shared scalar or vector across the epoch and satellite axes."""
    field = nav.variables[name]
    if field.ndim < len(nav.sizes):
        sizes = dict(field.sizes)
        for coord in ("time", "sv"):
            if coord in nav.coords:
                sizes.update(nav.variables[coord].sizes)
        if len(sizes) > field.ndim:
            return field.set_dims(sizes)
    return field


def _labelled_field(nav: xr.Dataset, name: str) -> xr.DataArray:
    """Also attach auxiliary coordinates on any newly broadcast dimensions."""
    field = _nav_field(nav, name)
    if field is not nav.variables[name]:
        return nav.assign({name: field})[name]
    return nav[name]


class _NavRows:
    """Gather populated NAV cells and coordinates by dimension name."""

    def __init__(
        self, nav: xr.Dataset, template: xr.Variable, present: np.ndarray, system: str | None
    ) -> None:
        self._variables = nav.variables
        indices = np.nonzero(np.atleast_1d(present))
        self.size = indices[0].size
        self._axes = dict(zip(template.dims, indices))
        labels = (
            self.get("sv")
            if "sv" in self._variables
            else np.full(self.size, next(iter(_systems(nav))))
        )
        self.system = labels.astype("U1")
        if system is not None:
            keep = self.system == system
            labels = labels[keep]
            self.system = self.system[keep]
            self.size = labels.size
            self._axes = {key: idx[keep] for key, idx in self._axes.items()}
        self.sv = _physical_prns(labels) if "sv" in self._variables else labels
        self.index = tuple(self._axes.values())
        self.toc = _datetime_ns(self.get("time"), utc=system == "R", allow_iso=True).view(
            "datetime64[ns]"
        )
        self.message = self.get("message_type") if "message_type" in self._variables else None

    def get(self, name: str, default: float | None = None) -> np.ndarray:
        """Read a data field or coordinate in broadcast order."""
        if default is not None and name not in self._variables:
            return np.full(self.size, default)
        var = self._variables[name]
        if not var.dims:
            return np.full(self.size, var.values[()])
        return var.values[tuple(self._axes[dim] for dim in var.dims)]


def _check_time_system(expected: str, tags: object, *, nominal: bool = False) -> None:
    """Reject explicit epoch tags inconsistent with the requested model."""
    if tags is None:
        return
    values = np.asarray(tags)
    if values.dtype.kind == "S":
        values = values.astype(str)
    if values.dtype.kind == "U" and (values == expected).all():
        return
    accepted: tuple[str, ...]
    if expected == "GLO":
        accepted = ("", "GLO", "UTC", "UTC(SU)")
    elif expected == "BDT":
        accepted = ("", "BDT")
    elif nominal:
        # RINEX 4.02 Table 1. Orbit geometry at a clock epoch uses the
        # same whole-second readings for these four time systems.
        accepted = ("", "GPS", "G", "GPST", "GAL", "QZS", "IRN")
    else:
        accepted = ("", "GPS", "G", "GPST")
    for tag in values.flat:
        if tag is not None and str(tag).strip().upper() not in accepted:
            system = "GLONASS (UTC)" if expected == "GLO" else expected
            raise ValueError(f"broadcast epochs require {system} time, got {str(tag)!r}")


def _check_nav_time(nav: xr.Dataset, rows: _NavRows, expected: str | None = None) -> None:
    """Check labels only for the populated rows of each model."""
    global_scale = nav.attrs.get("time_system")
    epoch_scale = nav.variables["time"].attrs.get("time_system")
    tags = None
    if "time_system" in nav.variables:
        try:
            tags = rows.get("time_system")
        except KeyError as exc:
            raise ValueError("NAV time_system must use the broadcast dimensions") from exc
    if expected is not None:
        for source in (global_scale, epoch_scale, tags):
            _check_time_system(expected, source)
    else:
        for code in np.unique(rows.system):
            scale = _TIME_SYSTEMS[str(code)]
            _check_time_system(scale, global_scale, nominal=True)
            _check_time_system(scale, epoch_scale, nominal=True)
            if tags is not None:
                _check_time_system(scale, tags[rows.system == code], nominal=True)


class _OrbitRows(_NavRows):
    """Gather only populated Keplerian cells, matching coordinates by dimension.

    On a mixed NAV grid fewer than one cell in a hundred may be populated.
    Both the trigonometric work and intermediate arrays scale with the
    number of ephemerides. Record arrays and scalar slices work as well.
    """

    def __init__(self, nav: xr.Dataset, *, gps_only: bool = False) -> None:
        template = _nav_field(nav, "sqrtA")
        roots = template.values
        eccentricity = nav.variables["Eccentricity"]
        if eccentricity.dims != template.dims:
            eccentricity = eccentricity.set_dims(template.sizes)
        ecc = eccentricity.values
        present = np.isfinite(roots) & (roots > 0) & (ecc >= 0) & (ecc < 1)
        super().__init__(nav, template, present, "G" if gps_only else None)
        self.modern_bds = None
        if self.message is not None and not gps_only:
            self.modern_bds = (self.system == "C") & np.isin(self.message, ("CNV1", "CNV2", "CNV3"))

    def elements(self) -> dict[str, np.ndarray]:
        return {field: self.get(field).astype(float, copy=False) for field in KEPLERIAN_FIELDS}

    def reference(self) -> tuple[np.ndarray, np.ndarray]:
        """Return absolute ephemeris epochs and seconds of the indicated week."""
        # RINEX writers align Galileo, QZSS and NavIC to the GPS week.
        week = self.get("GPSWeek", np.nan).astype(float, copy=False)
        for code, name in (("E", "GALWeek"), ("I", "IRNWeek")):
            if name in self._variables:
                selected = self.system == code
                week[selected] = self.get(name)[selected]
        if "BDTWeek" in self._variables:
            # BeiDou time labels and Toe both use BDT. Its calendar
            # origin, 1 January 2006, is 1356 weeks after 6 January 1980.
            bds = self.system == "C"
            week[bds] = self.get("BDTWeek")[bds] + 1356
        toe = self.get("Toe", np.nan).astype(float, copy=False)
        # A fractional week must never be truncated into an apparently
        # current broadcast. Limit the last week to representable ns.
        valid = (
            (week >= 0)
            & (week == np.trunc(week))
            & ((week < _LAST_WEEK) | ((week == _LAST_WEEK) & (toe <= _LAST_TOW_NS * 1e-9)))
            & (toe >= 0)
            & (toe <= _WEEK_S)
        )
        ref = np.full(week.shape, np.datetime64("NaT", "ns"))
        ref[valid] = (
            _GPS_EPOCH
            + week[valid].astype("timedelta64[W]")
            + np.rint(toe[valid] * 1e9).astype("timedelta64[ns]")
        )
        if self.message is not None:
            # CNAV/CNAV-2 store Top and WnOp, which describe prediction
            # time. Toe is the clock epoch. NavIC L1NV likewise uses one
            # shared clock/orbit epoch and stores IODEC in the Toe slot.
            message = self.message
            shared = (
                ((self.system == "G") | (self.system == "J"))
                & ((message == "CNAV") | (message == "CNV2"))
            ) | ((self.system == "I") & (message == "L1NV"))
            ref[shared] = self.toc[shared]
            within_week = (ref[shared] - _GPS_EPOCH) % np.timedelta64(7, "D")
            toe[shared] = within_week / np.timedelta64(1, "s")
        if self.modern_bds is not None:
            # A BeiDou civil message carries Toe but no continuous BDT
            # week. Resolve it to the week nearest the BDT clock epoch.
            civil = self.modern_bds & (toe >= 0) & (toe <= _WEEK_S) & ~np.isnat(self.toc)
            within_week = (self.toc[civil] - _GPS_EPOCH) % np.timedelta64(7, "D")
            delta = toe[civil] - within_week / np.timedelta64(1, "s")
            delta[delta > _WEEK_S / 2] -= _WEEK_S
            delta[delta < -_WEEK_S / 2] += _WEEK_S
            ref[civil] = self.toc[civil] + np.rint(delta * 1e9).astype("timedelta64[ns]")
        return ref, toe


_OrbitVector = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]


def _position(
    orbit: dict[str, np.ndarray],
    tk: np.ndarray,
    toe: np.ndarray,
    gm: float | np.ndarray = _GPS_GM,
    earth_rate: float | np.ndarray = _OMEGA_E,
    geo: np.ndarray | None = None,
    *,
    velocity: bool = False,
) -> tuple[_OrbitVector, _OrbitVector | None]:
    """ECEF x, y, z, sin(E) and optionally their four time derivatives."""
    a = orbit["sqrtA"] ** 2
    e = orbit["Eccentricity"]
    mean_motion = np.sqrt(gm / (a * a * a)) + orbit["DeltaN"]
    if "ADot" in orbit:
        # IS-GPS-200N Table 30-II uses A0 for mean motion and the
        # time-varying semi-major axis for the radius. Integrate the
        # broadcast motion derivative over the entire interval.
        mean_motion += 0.5 * orbit["DeltaNDot"] * tk
        a += orbit["ADot"] * tk
    mean = orbit["M0"] + mean_motion * tk
    # Three Newton steps suffice at typical GPS eccentricities. Some
    # Galileo vehicles occupy more eccentric orbits and need extra steps.
    eccentric = mean.copy()
    steps = 3 if np.all(e < 0.05) else 6
    if steps > 3 and np.any(e > 0.75):
        eccentric += 0.85 * e * np.sign(np.sin(mean))
        steps = 12
    for _ in range(steps):
        eccentric -= (eccentric - e * np.sin(eccentric) - mean) / (1.0 - e * np.cos(eccentric))
    sin_e = np.sin(eccentric)
    cos_e = np.cos(eccentric)
    beta = np.sqrt(1 - e * e)
    true_anomaly = np.arctan2(beta * sin_e, cos_e - e)

    phi = true_anomaly + orbit["omega"]
    cos2p = np.cos(2 * phi)
    sin2p = np.sin(2 * phi)
    u = phi + orbit["Cuc"] * cos2p + orbit["Cus"] * sin2p
    i = orbit["Io"] + orbit["IDOT"] * tk + orbit["Cic"] * cos2p + orbit["Cis"] * sin2p
    q = 1 - e * cos_e
    r = a * q + orbit["Crc"] * cos2p + orbit["Crs"] * sin2p
    node_rate = orbit["OmegaDot"] - earth_rate
    if geo is not None:
        # BeiDou GEO elements first define an inertial frame. Its
        # rotation to CGCS2000 is applied after the orbital plane tilt.
        node_rate[geo] = orbit["OmegaDot"][geo]
    node = orbit["Omega0"] + node_rate * tk - earth_rate * toe
    cos_u, sin_u = np.cos(u), np.sin(u)
    cos_i, sin_i = np.cos(i), np.sin(i)
    x_orbit = r * cos_u
    y_orbit = r * sin_u
    y_cos_i = y_orbit * cos_i
    cos_node = np.cos(node)
    sin_node = np.sin(node)
    x = x_orbit * cos_node - y_cos_i * sin_node
    y = x_orbit * sin_node + y_cos_i * cos_node
    z = y_orbit * sin_i
    rates = None
    if velocity:
        # IS-GPS-200N Tables 20-IV and 30-II, sheet 3. Differentiate
        # M0 + (n + 0.5 * DeltaNDot * tk) * tk for the instantaneous rate.
        if "DeltaNDot" in orbit:
            mean_motion += 0.5 * orbit["DeltaNDot"] * tk
        eccentric_rate = mean_motion / q
        anomaly_rate = eccentric_rate * beta / q
        twice = 2 * anomaly_rate
        i_rate = orbit["IDOT"] + twice * (orbit["Cis"] * cos2p - orbit["Cic"] * sin2p)
        u_rate = anomaly_rate + twice * (orbit["Cus"] * cos2p - orbit["Cuc"] * sin2p)
        r_rate = a * e * sin_e * eccentric_rate + twice * (
            orbit["Crs"] * cos2p - orbit["Crc"] * sin2p
        )
        if "ADot" in orbit:
            r_rate += orbit["ADot"] * q
        vx_orbit = r_rate * cos_u - y_orbit * u_rate
        vy_orbit = r_rate * sin_u + x_orbit * u_rate
        vy_projected = vy_orbit * cos_i - z * i_rate
        vx = vx_orbit * cos_node - vy_projected * sin_node - y * node_rate
        vy = vx_orbit * sin_node + vy_projected * cos_node + x * node_rate
        vz = vy_orbit * sin_i + y_cos_i * i_rate
        rates = vx, vy, vz, cos_e * eccentric_rate

    if geo is not None:
        # Rz(omega_e * tk) Rx(-5 degrees), BDS-SIS-ICD-B1I-1.0, p. 34.
        angle = _BDS_OMEGA_E * tk[geo]
        cos_t, sin_t = np.cos(angle), np.sin(angle)
        cos_tilt, sin_tilt = np.cos(_BDS_GEO_TILT), np.sin(_BDS_GEO_TILT)

        def rotate(axis_x: np.ndarray, axis_y: np.ndarray, axis_z: np.ndarray) -> None:
            local_x = axis_x[geo]
            tilted_y = axis_y[geo] * cos_tilt - axis_z[geo] * sin_tilt
            axis_z[geo] = axis_y[geo] * sin_tilt + axis_z[geo] * cos_tilt
            axis_x[geo] = local_x * cos_t + tilted_y * sin_t
            axis_y[geo] = tilted_y * cos_t - local_x * sin_t

        rotate(x, y, z)
        if rates is not None:
            rotate(vx, vy, vz)
            vx[geo] += _BDS_OMEGA_E * y[geo]
            vy[geo] -= _BDS_OMEGA_E * x[geo]
    return (x, y, z, sin_e), rates


def keplerian2ecef(
    sv: xr.Dataset,
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    """Compute ECEF positions at the broadcast clock epochs.

    Parameters
    ----------
    sv:
        Navigation dataset, single satellite, or scalar broadcast from
        a NAV reader. GPS, Galileo, QZSS and NavIC legacy messages use the
        Keplerian elements and continuous RINEX week. GPS/QZSS CNAV and
        CNV2, and NavIC L1NV, share one clock and orbit epoch. GLONASS
        and SBAS report ECEF directly. BeiDou D1, D2 and CNV1/2/3 use
        BDT and the BeiDou rotation rate. Civil BeiDou messages use
        the MEO/IGSO orbit model. RINEX 3 lacks the D1/D2 tag, so low-inclination
        orbits (below 20 degrees) with a semi-major axis above
        36,000 km use the BeiDou geostationary transformation.
        The ``sv`` coordinate identifies each system in a mixed file.
        If missing, a single-system ``svtype`` attribute is required.
        Explicit Keplerian epoch labels must match the native time
        system to whole seconds. GPS, GAL, QZS and IRN are nominally
        aligned. BeiDou requires BDT, 14 seconds behind GPS time.

    Returns
    -------
    X, Y, Z : xarray.DataArray
        Position components in metres with the original dimensions
        and coordinates. Empty slots on a dense grid remain NaN.
        No health or age selection is applied.

    Raises
    ------
    ValueError
        If a satellite system is unsupported, cannot be identified or
        has a conflicting time system for Keplerian propagation.
    """
    systems = _systems(sv)
    unsupported = systems.difference("GERSJIC")
    if unsupported:
        raise ValueError(f"unsupported satellite system {sorted(unsupported)}")
    if not systems and not sv.data_vars and 0 in sv.sizes.values():

        def empty(name: str) -> xr.DataArray:
            return xr.DataArray(
                np.empty(tuple(sv.sizes.values())),
                dims=tuple(sv.dims),
                coords=sv.coords,
                name=name,
                attrs={"units": "m"},
            )

        return empty("X"), empty("Y"), empty("Z")
    if systems.issubset({"R", "S"}) and "X" in sv:
        return _labelled_field(sv, "X"), _labelled_field(sv, "Y"), _labelled_field(sv, "Z")

    template = _labelled_field(sv, "sqrtA")
    rows = _OrbitRows(sv)
    _check_nav_time(sv, rows)
    ref, toe = rows.reference()
    tk = (rows.toc - ref) / np.timedelta64(1, "s")
    orbit = rows.elements()
    bds = rows.system == "C"
    gm = np.where((rows.system == "E") | bds, _GM, _GPS_GM)
    earth_rate: float | np.ndarray = _OMEGA_E
    geo = None
    if "C" in systems:
        earth_rate = np.where(bds, _BDS_OMEGA_E, _OMEGA_E)
        # Use the orbital family when message tags are absent. Individual
        # PRNs can be reassigned to a different spacecraft over time.
        geo = bds & (orbit["sqrtA"] > 6000) & (np.abs(orbit["Io"]) < np.deg2rad(20))
        if rows.message is not None:
            geo[rows.message == "D1"] = False
            geo[rows.message == "D2"] = True
        if rows.modern_bds is not None and rows.modern_bds.any():
            # Civil BDS messages describe MEO/IGSO orbits, even when
            # receivers disagree on the SatType of a duplicate record.
            geo[rows.modern_bds] = False
            for name in ("ADot", "DeltaNDot"):
                orbit[name] = np.where(rows.modern_bds, rows.get(name, np.nan), 0.0)
    (x, y, z, _), _ = _position(orbit, tk, toe, gm, earth_rate, geo)

    def component(name: str, values: np.ndarray) -> xr.DataArray:
        if name in sv:
            data = _nav_field(sv, name).transpose(*template.dims).values.astype(float, copy=True)
        else:
            data = np.full(template.shape, np.nan)
        if rows.size:
            data[rows.index] = values if rows.index else values[0]
        result = template.copy(deep=False, data=data)
        result.name = name
        result.attrs = {"units": "m"}
        return result

    return component("X", x), component("Y", y), component("Z", z)


__all__ = ["keplerian2ecef"]
