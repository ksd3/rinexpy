"""rinexpy_native — optional C++ acceleration for rinexpy.

The compiled extension currently exposes:

- :func:`decode_obs_batch` — fixed-width values with LLI and SSI.
- :func:`decode_obs_values` — fixed-width values only.
- :func:`scan_clk_rows` — validate primary clock records and locate satellite rows.
- :func:`decode_clk_fields` — canonical RINEX E19.12 clock fields.
- :func:`decode_sp3_fields` — four SP3 position or velocity fields per record.
- :func:`format_obs_rows` — fixed-width observation output with optional indicators.
- :func:`crc24q` — the RTCM3 CRC-24Q checksum.
- :func:`read_bits` — MSB-first bit-cursor extraction (RTCM3 / SSR / MSM).
- :func:`lambda_ils` — LAMBDA branch-and-bound integer least squares.
- :func:`decode_msm` — full MSM1 through MSM7 frame decoder.
- :func:`interpolate_sp3_lagrange` — batched order-N SP3 Lagrange interp.

These are wired up by ``rinexpy.obs3`` / ``rinexpy.rtcm3`` when the
package is importable, so end users typically never call into here
directly.

Install from the parent rinexpy checkout:

    uv sync --extra native

The pure-Python ``rinexpy`` package is unchanged whether this is
installed or not — installing ``rinexpy-native`` only adds faster
back-ends for a few inner loops.
"""

from __future__ import annotations

from ._ext import (
    CrinexChannel,
    CrinexSVDecoder,
    TextDiffState,
    apply_ssr_clock_correction,
    apply_ssr_orbit_correction,
    crc24q,
    decode_beidou_d1_sf1,
    decode_beidou_d2_page1,
    decode_lnav_subframe,
    decode_msm,
    decode_obs_batch,
    gpt2w_eval_cell,
    interpolate_sp3_lagrange,
    kalman_scalar_update_sparse,
    lambda_ils,
    read_bits,
)
from ._ext import (
    hatch_filter as hatch_filter_native,
)
from ._ext import (
    spp_solve as spp_solve_native,
)

__version__ = "0.1.0"

__all__ = [
    "CrinexChannel",
    "CrinexSVDecoder",
    "TextDiffState",
    "__version__",
    "apply_ssr_clock_correction",
    "apply_ssr_orbit_correction",
    "crc24q",
    "decode_beidou_d1_sf1",
    "decode_beidou_d2_page1",
    "decode_lnav_subframe",
    "decode_msm",
    "decode_obs_batch",
    "gpt2w_eval_cell",
    "hatch_filter_native",
    "interpolate_sp3_lagrange",
    "kalman_scalar_update_sparse",
    "lambda_ils",
    "read_bits",
    "spp_solve_native",
]

# An editable checkout may still have the previous extension until rebuilt.
try:
    from ._ext import decode_obs_values as decode_obs_values
except ImportError:
    pass
else:
    __all__.append("decode_obs_values")

try:
    from ._ext import scan_clk_rows as scan_clk_rows
except ImportError:
    pass
else:
    __all__.append("scan_clk_rows")

try:
    from ._ext import decode_clk_fields as decode_clk_fields
except ImportError:
    pass
else:
    __all__.append("decode_clk_fields")

try:
    from ._ext import decode_sp3_fields as decode_sp3_fields
except ImportError:
    pass
else:
    __all__.append("decode_sp3_fields")

try:
    from ._ext import format_obs_rows as format_obs_rows
except ImportError:
    pass
else:
    __all__.append("format_obs_rows")

try:
    from ._ext import pack_obs3_rows as pack_obs3_rows
except ImportError:
    pass
else:
    __all__.append("pack_obs3_rows")

try:
    from ._ext import interpolate_ionex as interpolate_ionex
except ImportError:
    pass
else:
    __all__.append("interpolate_ionex")

try:
    from ._ext import interpolate_ionex_sites as interpolate_ionex_sites
except ImportError:
    pass
else:
    __all__.append("interpolate_ionex_sites")

try:
    from ._ext import lambda_ils_reduced as lambda_ils_reduced
except ImportError:
    pass
else:
    __all__.append("lambda_ils_reduced")

try:
    from ._ext import kalman_correct_observations as kalman_correct_observations
except ImportError:
    pass
else:
    __all__.append("kalman_correct_observations")

try:
    from ._ext import kalman_epoch_update as kalman_epoch_update
except ImportError:
    pass
else:
    __all__.append("kalman_epoch_update")

try:
    from ._ext import ppp_antenna_effects as ppp_antenna_effects
except ImportError:
    pass
else:
    __all__.append("ppp_antenna_effects")

try:
    from ._ext import gpt2w_surface as gpt2w_surface
except ImportError:
    pass
else:
    __all__.append("gpt2w_surface")

try:
    from ._ext import saastamoinen_slant as saastamoinen_slant
except ImportError:
    pass
else:
    __all__.append("saastamoinen_slant")

try:
    from ._ext import troposphere_mapping as troposphere_mapping
except ImportError:
    pass
else:
    __all__.append("troposphere_mapping")

try:
    from ._ext import dop_qr as dop_qr
except ImportError:
    pass
else:
    __all__.append("dop_qr")

try:
    from ._ext import klobuchar_epoch as klobuchar_epoch
except ImportError:
    pass
else:
    __all__.append("klobuchar_epoch")

try:
    from ._ext import receive_frame as receive_frame
except ImportError:
    pass
else:
    __all__.append("receive_frame")

try:
    from ._ext import rotate_enu as rotate_enu
except ImportError:
    pass
else:
    __all__.append("rotate_enu")

try:
    from ._ext import receiver_geometry as receiver_geometry
except ImportError:
    pass
else:
    __all__.append("receiver_geometry")

try:
    from ._ext import receiver_pcv as receiver_pcv
except ImportError:
    pass
else:
    __all__.append("receiver_pcv")

try:
    from ._ext import ppp_prefit as ppp_prefit
except ImportError:
    pass
else:
    __all__.append("ppp_prefit")

try:
    from ._ext import ppp_transmit_positions as ppp_transmit_positions
except ImportError:
    pass
else:
    __all__.append("ppp_transmit_positions")

try:
    from ._ext import spp_solve_postfit as spp_solve_postfit
except ImportError:
    pass
else:
    __all__.append("spp_solve_postfit")


# Identifies wheels with the IGS SSR 1.00 §4.2 clock bias sign and C2 scale.
try:
    from ._ext import apply_ssr_clock_bias as apply_ssr_clock_bias
except ImportError:
    pass
else:
    __all__.append("apply_ssr_clock_bias")

try:
    from ._ext import ubx_checksum as ubx_checksum
except ImportError:
    pass
else:
    __all__.append("ubx_checksum")

try:
    from ._ext import decode_msm_standard as decode_msm_standard
except ImportError:
    pass
else:
    __all__.append("decode_msm_standard")

try:
    from ._ext import decode_msm_message as decode_msm_message
except ImportError:
    pass
else:
    __all__.append("decode_msm_message")
