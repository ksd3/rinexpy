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

__version__ = "0.1.0"

from ._common import globber
from ._io import opener
from ._time import to_datetime
from .antex import (
    apply_antex_pcv,
    find_antenna,
    load_antex,
    pcv_corrections_for_observations,
    receiver_antenna,
    receiver_offset_enu,
)
from .api import batch_convert, gettime, load, rinexnav, rinexobs
from .asyncio import aiter_load, aiter_obs_chunks, aload, aload_many
from .broadcast import BroadcastEphemeris, GlonassEphemeris, broadcast_state, glonass_state
from .clk import (
    clktime,
    clock_stations,
    interpolate_clk,
    interpolate_clocks,
    load_clk,
    load_clock_products,
    load_receiver_clocks,
    stitch_clk,
)
from .dcb import BiasIndex, get_bias, read_bsx
from .eop import interp_eop, load_eop
from .glonass import glonass_channels, glonass_dual_phase
from .gnssr import reflector_heights, snr_to_sea_height
from .gpstime import gpst_to_utc, utc_to_gpst
from .gpt2w import askne_nordius_zwd, gpt2w, load_gpt2w_grid, precipitable_water_vapor
from .headers import (
    navheader2,
    navheader3,
    obsheader2,
    obsheader3,
    rinexheader,
    rinexinfo,
)
from .interp import interpolate_sp3
from .ionex import (
    interp_tec,
    ionospheric_delay,
    load_ionex,
    mslm_mapping,
    pierce_point,
    pierce_point_ecef,
    slant_tec,
)
from .ionex_bias import read_ionex_dcb
from .ionosphere import roti
from .keplerian import keplerian2ecef
from .lambda_ar import lambda_resolve
from .lazy import load_lazy
from .met import load_met
from .multifreq import lambda_dual_freq
from .nav2 import navtime2, rinexnav2
from .nav3 import navtime3, rinexnav3
from .nav4 import iter_nav4_records, load_nav4, navtime4, rinexnav4
from .nav_writer import write_nav3
from .obs2 import obstime2, rinexobs2
from .obs3 import obstime3, rinexobs3
from .orbit_comparison import compare_orbits, sisre, sisre_weights
from .otl import ocean_tide_loading_displacement, ocean_tide_loading_ecef, read_blq
from .phase_shifts import phase_shift_cycles
from .positioning import GroupDelayIndex, spp_solve
from .ppp import ppp_solve
from .qc import code_multipath, detect_slips, hatch_filter, hatch_filter_divergence_free
from .receiver_clock import align_receiver_clock, apply_receiver_clock
from .rtcm3 import RTCM3Decoder
from .rtcm_obs import load_rtcm3, msm_lock_bounds, msm_time
from .rtk_rinex import rtk_from_rinex
from .satellite_antenna import gps_antenna_corrections
from .sinex import load_sinex, sinex_position
from .sp3 import load_sp3, sp3_range_sigma, sp3time, stitch_sp3, write_sp3
from .spp import gps_transmit_states, spp_from_rinex
from .stability import clock_stability
from .streaming import iter_obs3_epochs, iter_obs_chunks
from .tdcp import tdcp_from_rinex
from .tec import code_leveled_tec, estimate_receiver_dcb
from .tides import (
    load_ocean_pole_grid,
    ocean_pole_tide_displacement,
    pole_tide_displacement,
    solid_earth_tides,
)
from .time_transfer import receiver_clock_difference
from .tro import load_tro
from .ubx import UBXDecoder
from .ubx_obs import iter_ubx_chunks, load_ubx
from .writer import to_rinex_obs
from .zarr_io import to_zarr

__all__ = [
    "BiasIndex",
    "BroadcastEphemeris",
    "GlonassEphemeris",
    "GroupDelayIndex",
    "RTCM3Decoder",
    "UBXDecoder",
    "__version__",
    "aiter_load",
    "aiter_obs_chunks",
    "align_receiver_clock",
    "aload",
    "aload_many",
    "apply_antex_pcv",
    "apply_receiver_clock",
    "askne_nordius_zwd",
    "batch_convert",
    "broadcast_state",
    "clktime",
    "clock_stability",
    "clock_stations",
    "code_leveled_tec",
    "code_multipath",
    "compare_orbits",
    "detect_slips",
    "estimate_receiver_dcb",
    "find_antenna",
    "get_bias",
    "gettime",
    "globber",
    "glonass_channels",
    "glonass_dual_phase",
    "glonass_state",
    "gps_antenna_corrections",
    "gps_transmit_states",
    "gpst_to_utc",
    "gpt2w",
    "hatch_filter",
    "hatch_filter_divergence_free",
    "interp_eop",
    "interp_tec",
    "interpolate_clk",
    "interpolate_clocks",
    "interpolate_sp3",
    "ionospheric_delay",
    "iter_nav4_records",
    "iter_obs3_epochs",
    "iter_obs_chunks",
    "iter_ubx_chunks",
    "keplerian2ecef",
    "lambda_dual_freq",
    "lambda_resolve",
    "load",
    "load_antex",
    "load_clk",
    "load_clock_products",
    "load_eop",
    "load_gpt2w_grid",
    "load_ionex",
    "load_lazy",
    "load_met",
    "load_nav4",
    "load_ocean_pole_grid",
    "load_receiver_clocks",
    "load_rtcm3",
    "load_sinex",
    "load_sp3",
    "load_tro",
    "load_ubx",
    "mslm_mapping",
    "msm_lock_bounds",
    "msm_time",
    "navheader2",
    "navheader3",
    "navtime2",
    "navtime3",
    "navtime4",
    "obsheader2",
    "obsheader3",
    "obstime2",
    "obstime3",
    "ocean_pole_tide_displacement",
    "ocean_tide_loading_displacement",
    "ocean_tide_loading_ecef",
    "opener",
    "pcv_corrections_for_observations",
    "phase_shift_cycles",
    "pierce_point",
    "pierce_point_ecef",
    "pole_tide_displacement",
    "ppp_solve",
    "precipitable_water_vapor",
    "read_blq",
    "read_bsx",
    "read_ionex_dcb",
    "receiver_antenna",
    "receiver_clock_difference",
    "receiver_offset_enu",
    "reflector_heights",
    "rinexheader",
    "rinexinfo",
    "rinexnav",
    "rinexnav2",
    "rinexnav3",
    "rinexnav4",
    "rinexobs",
    "rinexobs2",
    "rinexobs3",
    "roti",
    "rtk_from_rinex",
    "sinex_position",
    "sisre",
    "sisre_weights",
    "slant_tec",
    "snr_to_sea_height",
    "solid_earth_tides",
    "sp3_range_sigma",
    "sp3time",
    "spp_from_rinex",
    "spp_solve",
    "stitch_clk",
    "stitch_sp3",
    "tdcp_from_rinex",
    "to_datetime",
    "to_rinex_obs",
    "to_zarr",
    "utc_to_gpst",
    "write_nav3",
    "write_sp3",
]
