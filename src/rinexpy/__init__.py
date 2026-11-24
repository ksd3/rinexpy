"""rinexpy - modern, fast RINEX 2/3/4 / CRINEX / SP3 reader for Python.

Public API:

- :func:`load` - auto-detect format and dispatch to the right reader
- :func:`rinexnav` / :func:`rinexobs` - version-agnostic readers
- :func:`load_sp3`, :func:`load_clk`, :func:`load_ionex`, :func:`load_antex`
- :func:`batch_convert` - parallel directory-of-files NetCDF conversion
- :func:`iter_obs3_epochs` - per-epoch streaming for files larger than RAM
- :func:`gettime` - extract just the timestamp axis
- :func:`rinexheader`, :func:`rinexinfo` - header inspection
- :func:`keplerian2ecef` - Keplerian orbital elements to ECEF position
- :func:`interpolate_sp3` - Lagrange interpolation of SP3 ephemerides
- :func:`to_datetime` - convert xarray time coords to plain ``datetime``
- :func:`to_rinex_obs` - write a parsed dataset back to RINEX
- :func:`spp_solve` - single-point positioning least-squares solver
- :mod:`rinexpy.tools` - validate / concat / diff helpers
- :mod:`rinexpy.geodesy` - ECEF/LLA, az/el, DOP, Klobuchar
- :mod:`rinexpy.gpstime` - GPS week and leap-second utilities
- :mod:`rinexpy.rtcm3` - RTCM3 streaming-feed decoder
- :mod:`rinexpy.nmea` - NMEA-0183 sentence decoder
- :mod:`rinexpy.ubx` - u-blox UBX binary decoder
- :mod:`rinexpy.sbf` - Septentrio SBF binary decoder
- :mod:`rinexpy.novatel` - NovAtel OEM binary decoder
- :mod:`rinexpy.binex` - UNAVCO BINEX archival decoder
- :mod:`rinexpy.rtcm2` - legacy RTCM SC-104 v2.x DGPS decoder
- :mod:`rinexpy.beidou` - BeiDou D1/D2 raw subframe decoder
- :mod:`rinexpy._native` - optional C++ acceleration dispatcher
  (auto-active when ``rinexpy-native`` is installed)
- :mod:`rinexpy.plots` - matplotlib timeseries / skyplot / map plots
- :mod:`rinexpy.asyncio` - asyncio-friendly load wrappers

The version-specific entry points (``rinexnav2``, ``rinexnav3``,
``rinexobs2``, ``rinexobs3``, ``obsheader2`` etc.) remain importable for
parity with georinex, but the high-level :func:`load` / :func:`rinexnav` /
:func:`rinexobs` are the recommended entry points.
"""

from __future__ import annotations

from importlib import import_module as _import_module
from typing import TYPE_CHECKING

# The public function and its submodule have the same name. Bind it
# explicitly so importing rinexpy.gpt2w first never changes rp.gpt2w.
from .gpt2w import (
    askne_nordius_zwd as askne_nordius_zwd,
)
from .gpt2w import (
    gpt2w as gpt2w,
)
from .gpt2w import (
    load_gpt2w_grid as load_gpt2w_grid,
)
from .gpt2w import (
    precipitable_water_vapor as precipitable_water_vapor,
)

__version__ = "0.1.0"

if TYPE_CHECKING:
    from ._common import globber as globber
    from ._io import opener as opener
    from ._time import to_datetime as to_datetime
    from .antex import apply_antex_pcv as apply_antex_pcv
    from .antex import find_antenna as find_antenna
    from .antex import load_antex as load_antex
    from .antex import pcv_corrections_for_observations as pcv_corrections_for_observations
    from .antex import receiver_antenna as receiver_antenna
    from .antex import receiver_offset_enu as receiver_offset_enu
    from .api import batch_convert as batch_convert
    from .api import gettime as gettime
    from .api import load as load
    from .api import rinexnav as rinexnav
    from .api import rinexobs as rinexobs
    from .asyncio import aiter_load as aiter_load
    from .asyncio import aiter_obs_chunks as aiter_obs_chunks
    from .asyncio import aload as aload
    from .asyncio import aload_many as aload_many
    from .broadcast import BroadcastEphemeris as BroadcastEphemeris
    from .broadcast import GlonassEphemeris as GlonassEphemeris
    from .broadcast import broadcast_state as broadcast_state
    from .broadcast import glonass_state as glonass_state
    from .clk import clktime as clktime
    from .clk import clock_stations as clock_stations
    from .clk import interpolate_clk as interpolate_clk
    from .clk import interpolate_clocks as interpolate_clocks
    from .clk import load_clk as load_clk
    from .clk import load_clock_products as load_clock_products
    from .clk import load_receiver_clocks as load_receiver_clocks
    from .clk import stitch_clk as stitch_clk
    from .dcb import BiasIndex as BiasIndex
    from .dcb import get_bias as get_bias
    from .dcb import read_bsx as read_bsx
    from .eop import interp_eop as interp_eop
    from .eop import load_eop as load_eop
    from .glonass import glonass_channels as glonass_channels
    from .glonass import glonass_dual_phase as glonass_dual_phase
    from .gnssr import reflector_heights as reflector_heights
    from .gnssr import snr_to_sea_height as snr_to_sea_height
    from .gpstime import gpst_to_utc as gpst_to_utc
    from .gpstime import utc_to_gpst as utc_to_gpst
    from .headers import navheader2 as navheader2
    from .headers import navheader3 as navheader3
    from .headers import obsheader2 as obsheader2
    from .headers import obsheader3 as obsheader3
    from .headers import rinexheader as rinexheader
    from .headers import rinexinfo as rinexinfo
    from .interp import interpolate_sp3 as interpolate_sp3
    from .ionex import interp_tec as interp_tec
    from .ionex import ionospheric_delay as ionospheric_delay
    from .ionex import load_ionex as load_ionex
    from .ionex import mslm_mapping as mslm_mapping
    from .ionex import pierce_point as pierce_point
    from .ionex import pierce_point_ecef as pierce_point_ecef
    from .ionex import slant_tec as slant_tec
    from .ionex_bias import read_ionex_dcb as read_ionex_dcb
    from .ionosphere import roti as roti
    from .keplerian import keplerian2ecef as keplerian2ecef
    from .lambda_ar import lambda_resolve as lambda_resolve
    from .lazy import load_lazy as load_lazy
    from .met import load_met as load_met
    from .multifreq import lambda_dual_freq as lambda_dual_freq
    from .nav2 import navtime2 as navtime2
    from .nav2 import rinexnav2 as rinexnav2
    from .nav3 import navtime3 as navtime3
    from .nav3 import rinexnav3 as rinexnav3
    from .nav4 import iter_nav4_records as iter_nav4_records
    from .nav4 import load_nav4 as load_nav4
    from .nav4 import navtime4 as navtime4
    from .nav4 import rinexnav4 as rinexnav4
    from .nav_writer import write_nav3 as write_nav3
    from .obs2 import obstime2 as obstime2
    from .obs2 import rinexobs2 as rinexobs2
    from .obs3 import obstime3 as obstime3
    from .obs3 import rinexobs3 as rinexobs3
    from .orbit_comparison import compare_orbits as compare_orbits
    from .orbit_comparison import sisre as sisre
    from .orbit_comparison import sisre_weights as sisre_weights
    from .otl import ocean_tide_loading_displacement as ocean_tide_loading_displacement
    from .otl import ocean_tide_loading_ecef as ocean_tide_loading_ecef
    from .otl import read_blq as read_blq
    from .phase_shifts import phase_shift_cycles as phase_shift_cycles
    from .positioning import GroupDelayIndex as GroupDelayIndex
    from .positioning import spp_solve as spp_solve
    from .ppp import ppp_solve as ppp_solve
    from .qc import code_multipath as code_multipath
    from .qc import detect_slips as detect_slips
    from .qc import hatch_filter as hatch_filter
    from .qc import hatch_filter_divergence_free as hatch_filter_divergence_free
    from .receiver_clock import align_receiver_clock as align_receiver_clock
    from .receiver_clock import apply_receiver_clock as apply_receiver_clock
    from .rtcm3 import RTCM3Decoder as RTCM3Decoder
    from .rtcm_obs import load_rtcm3 as load_rtcm3
    from .rtcm_obs import msm_lock_bounds as msm_lock_bounds
    from .rtcm_obs import msm_time as msm_time
    from .rtk_rinex import rtk_from_rinex as rtk_from_rinex
    from .satellite_antenna import gps_antenna_corrections as gps_antenna_corrections
    from .sinex import load_sinex as load_sinex
    from .sinex import sinex_position as sinex_position
    from .sp3 import load_sp3 as load_sp3
    from .sp3 import sp3_range_sigma as sp3_range_sigma
    from .sp3 import sp3time as sp3time
    from .sp3 import stitch_sp3 as stitch_sp3
    from .sp3 import write_sp3 as write_sp3
    from .spp import gps_transmit_states as gps_transmit_states
    from .spp import spp_from_rinex as spp_from_rinex
    from .stability import clock_stability as clock_stability
    from .streaming import iter_obs3_epochs as iter_obs3_epochs
    from .streaming import iter_obs_chunks as iter_obs_chunks
    from .tdcp import tdcp_from_rinex as tdcp_from_rinex
    from .tec import code_leveled_tec as code_leveled_tec
    from .tec import estimate_receiver_dcb as estimate_receiver_dcb
    from .tides import load_ocean_pole_grid as load_ocean_pole_grid
    from .tides import ocean_pole_tide_displacement as ocean_pole_tide_displacement
    from .tides import pole_tide_displacement as pole_tide_displacement
    from .tides import solid_earth_tides as solid_earth_tides
    from .time_transfer import receiver_clock_difference as receiver_clock_difference
    from .tro import load_tro as load_tro
    from .ubx import UBXDecoder as UBXDecoder
    from .ubx_obs import iter_ubx_chunks as iter_ubx_chunks
    from .ubx_obs import load_ubx as load_ubx
    from .writer import to_rinex_obs as to_rinex_obs
    from .zarr_io import to_zarr as to_zarr


# Keep runtime discovery free of scientific dependencies. A name is
# looked up once, so calls through the package retain the real function
# (including its signature, docstring and identity).
_BY_MODULE = {
    "_common": ("globber",),
    "_io": ("opener",),
    "_time": ("to_datetime",),
    "antex": (
        "apply_antex_pcv",
        "find_antenna",
        "load_antex",
        "pcv_corrections_for_observations",
        "receiver_antenna",
        "receiver_offset_enu",
    ),
    "api": ("batch_convert", "gettime", "load", "rinexnav", "rinexobs"),
    "asyncio": ("aiter_load", "aiter_obs_chunks", "aload", "aload_many"),
    "broadcast": ("BroadcastEphemeris", "GlonassEphemeris", "broadcast_state", "glonass_state"),
    "clk": (
        "clktime",
        "clock_stations",
        "interpolate_clk",
        "interpolate_clocks",
        "load_clk",
        "load_clock_products",
        "load_receiver_clocks",
        "stitch_clk",
    ),
    "dcb": ("BiasIndex", "get_bias", "read_bsx"),
    "eop": ("interp_eop", "load_eop"),
    "glonass": ("glonass_channels", "glonass_dual_phase"),
    "gnssr": ("reflector_heights", "snr_to_sea_height"),
    "gpstime": ("gpst_to_utc", "utc_to_gpst"),
    "gpt2w": ("askne_nordius_zwd", "gpt2w", "load_gpt2w_grid", "precipitable_water_vapor"),
    "headers": ("navheader2", "navheader3", "obsheader2", "obsheader3", "rinexheader", "rinexinfo"),
    "interp": ("interpolate_sp3",),
    "ionex": (
        "interp_tec",
        "ionospheric_delay",
        "load_ionex",
        "mslm_mapping",
        "pierce_point",
        "pierce_point_ecef",
        "slant_tec",
    ),
    "ionex_bias": ("read_ionex_dcb",),
    "ionosphere": ("roti",),
    "keplerian": ("keplerian2ecef",),
    "lambda_ar": ("lambda_resolve",),
    "lazy": ("load_lazy",),
    "met": ("load_met",),
    "multifreq": ("lambda_dual_freq",),
    "nav2": ("navtime2", "rinexnav2"),
    "nav3": ("navtime3", "rinexnav3"),
    "nav4": ("iter_nav4_records", "load_nav4", "navtime4", "rinexnav4"),
    "nav_writer": ("write_nav3",),
    "obs2": ("obstime2", "rinexobs2"),
    "obs3": ("obstime3", "rinexobs3"),
    "orbit_comparison": ("compare_orbits", "sisre", "sisre_weights"),
    "otl": ("ocean_tide_loading_displacement", "ocean_tide_loading_ecef", "read_blq"),
    "phase_shifts": ("phase_shift_cycles",),
    "positioning": ("GroupDelayIndex", "spp_solve"),
    "ppp": ("ppp_solve",),
    "qc": ("code_multipath", "detect_slips", "hatch_filter", "hatch_filter_divergence_free"),
    "receiver_clock": ("align_receiver_clock", "apply_receiver_clock"),
    "rtcm3": ("RTCM3Decoder",),
    "rtcm_obs": ("load_rtcm3", "msm_lock_bounds", "msm_time"),
    "rtk_rinex": ("rtk_from_rinex",),
    "satellite_antenna": ("gps_antenna_corrections",),
    "sinex": ("load_sinex", "sinex_position"),
    "sp3": ("load_sp3", "sp3_range_sigma", "sp3time", "stitch_sp3", "write_sp3"),
    "spp": ("gps_transmit_states", "spp_from_rinex"),
    "stability": ("clock_stability",),
    "streaming": ("iter_obs3_epochs", "iter_obs_chunks"),
    "tdcp": ("tdcp_from_rinex",),
    "tec": ("code_leveled_tec", "estimate_receiver_dcb"),
    "tides": (
        "load_ocean_pole_grid",
        "ocean_pole_tide_displacement",
        "pole_tide_displacement",
        "solid_earth_tides",
    ),
    "time_transfer": ("receiver_clock_difference",),
    "tro": ("load_tro",),
    "ubx": ("UBXDecoder",),
    "ubx_obs": ("iter_ubx_chunks", "load_ubx"),
    "writer": ("to_rinex_obs",),
    "zarr_io": ("to_zarr",),
}
_EXPORTS = {name: module for module, names in _BY_MODULE.items() for name in names}
__all__ = ["__version__"]
__all__.extend(_EXPORTS)
__all__.sort()

# Also preserve module attributes historically brought in by readers.
_MODULES = set(_BY_MODULE) | {
    "_native",
    "_jit",
    "crinex",
    "geodesy",
    "kalman",
    "kalman_ztd",
    "netcdf",
    "rtk",
    "tools",
}


def __getattr__(name: str):
    if name in _EXPORTS:
        module = _import_module("." + _EXPORTS[name], __name__)
        obj = getattr(module, name)
    elif name in _MODULES:
        obj = _import_module("." + name, __name__)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = obj
    return obj


def __dir__() -> list[str]:
    return sorted(set(globals()) | _MODULES | set(__all__))
