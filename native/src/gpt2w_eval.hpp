// GPT2w surface evaluation on four corners of a regular grid.
#pragma once

namespace rinexpy_native {

// Each pointer addresses 42 values in TU Wien's gpt2_1w.grd layout
// (or the historical geoid-first layout when legacy is set). The rows
// correspond to the two longitudes on the first and then second latitude.
// days = MJD - 51544.5. The station height is ellipsoidal in metres.
// Results in order: pressure (hPa), temperature (K), vapour pressure (hPa),
// VMF1 a_h, a_w, lapse rate (K/m), undulation (m), Tm (K), decrease factor.
void gpt2w_surface(const double* const* cells, double wy, double wx, double days,
                   double height, bool seasonal, bool legacy, double* out) noexcept;

}  // namespace rinexpy_native
