// EKF scalar-update kernel implementation.
//
// Derivation. With H a row-vector (size n) and r the scalar variance:
//
//   K  = P H^T / s         where s = H P H^T + r
//   x' = x + K * innov
//   P' = (I - K H) P (I - K H)^T + K K^T r
//
// Algebraically (writing h = H^T as a column vector):
//
//   A = (I - K H) P = P - K (H P) = P - k * hp     where hp = H P
//   P' = A (I - K H)^T = A - A H^T K^T = A - (A h) k^T = A - q k^T
//        + K K^T r
//
// where q = A h. H has at most seven nonzeros in a PPP filter. Compute
// each q entry from those columns, then fuse the remaining rank-one
// updates into one pass over P. Only hp and k require scratch space.

#include "kalman_update.hpp"

#include <cmath>
#include <limits>
#include <vector>

namespace rinexpy_native {

namespace {

// Inline helper to index row-major (i, j) of an n x n matrix.
inline std::size_t IJ(std::size_t i, std::size_t j, std::size_t n) noexcept {
    return i * n + j;
}

// Let GCC select a wider covariance loop on capable x86-64 CPUs.
// The automatic resolver needs glibc and ELF, and other targets keep
// the same portable implementation. No global -march flags or fast math.
#if defined(__x86_64__) && defined(__ELF__) && defined(__GLIBC__) && \
    defined(__GNUC__) && __GNUC__ >= 9 && !defined(__clang__)
[[gnu::target_clones("avx2", "default")]]
#endif
void update_sparse(
    double* x, double* P, std::size_t n,
    const int* h_idx, const double* h_val, int hn,
    double innov, double r, double* scratch) noexcept {
    if (hn <= 0) return;
    double* hp = scratch;
    double* k = scratch + n;
    // Accumulate H P one contiguous row at a time.
    for (int a = 0; a < hn; ++a) {
        const double* row = P + static_cast<std::size_t>(h_idx[a]) * n;
        const double coeff = h_val[a];
        if (a == 0) {
            for (std::size_t j = 0; j < n; ++j) hp[j] = coeff * row[j];
        } else {
            for (std::size_t j = 0; j < n; ++j) hp[j] += coeff * row[j];
        }
    }

    // s = H P H^T + r = sum_a h_val[a] * hp[h_idx[a]] + r.
    double s_scalar = r;
    for (int a = 0; a < hn; ++a) {
        s_scalar += h_val[a] * hp[static_cast<std::size_t>(h_idx[a])];
    }
    if (!(s_scalar > 0.0)) {
        // Mirror the Python: refuse to invert nonpositive innovation cov.
        return;
    }

    // K = P H^T / s.  P H^T row i = sum_a h_val[a] P[i, h_idx[a]]. With
    // P symmetric this is hp by columns but using rows of P (same
    // values). For sparse H, compute K directly column-by-column.
    for (std::size_t i = 0; i < n; ++i) {
        double s_ = 0.0;
        for (int a = 0; a < hn; ++a) {
            s_ += h_val[a] * P[IJ(i, static_cast<std::size_t>(h_idx[a]), n)];
        }
        k[i] = s_ / s_scalar;
    }

    // State update.
    for (std::size_t i = 0; i < n; ++i) {
        x[i] += k[i] * innov;
    }

    // q[i] is the dot product of row i of A with h. Evaluate its
    // few terms before updating the row so A never has to be stored.
    for (std::size_t i = 0; i < n; ++i) {
        double* row = P + i * n;
        const double ki = k[i];
        const double ki_r = ki * r;
        double qi = 0.0;
        for (int a = 0; a < hn; ++a) {
            const int j = h_idx[a];
            qi += h_val[a] * (row[j] - ki * hp[j]);
        }
        // Unseen or reset ambiguities have no covariance with the
        // measured states. Both Joseph row corrections vanish exactly.
        // A previously tracked satellite can retain correlations across
        // a gap, so its current visibility alone is not a sufficient test.
        if (ki == 0.0 && qi == 0.0) continue;
        for (std::size_t j = 0; j < n; ++j) {
            row[j] = (row[j] - ki * hp[j]) + (-qi * k[j] + ki_r * k[j]);
        }
    }
}

}  // namespace

void kalman_scalar_update_sparse(
    double* x, double* P, std::size_t n,
    const int* h_idx, const double* h_val, int hn,
    double innov, double r) {
    std::vector<double> scratch(2 * n);
    update_sparse(x, P, n, h_idx, h_val, hn, innov, r, scratch.data());
}

void kalman_correct_observations(
    const double* sv, const double* clocks, const double* code, const double* phase,
    const double* tropo, const double* wet, std::size_t n_sv, double* output) {
    constexpr double missing = std::numeric_limits<double>::quiet_NaN();
    for (std::size_t j = 0; j < n_sv; ++j) {
        const double* xyz = sv + 3 * j;
        if (!std::isfinite(xyz[0]) || !std::isfinite(xyz[1]) || !std::isfinite(xyz[2]) ||
            (wet && !std::isfinite(wet[j]))) {
            output[j] = output[n_sv + j] = missing;
            continue;
        }
        // Apply corrections in the same order as the NumPy path.
        // Code and phase can be independently unavailable.
        const double clock_m = 299792458.0 * clocks[j];
        output[j] = code[j] + clock_m;
        output[n_sv + j] = phase[j] + clock_m;
        if (tropo) {
            output[j] -= tropo[j];
            output[n_sv + j] -= tropo[j];
        }
    }
}

void kalman_epoch_update(
    double* x, double* P, std::size_t n, bool* initialized,
    const double* sv, const double* code, const double* phase,
    const double* wet, const int* isb, std::size_t n_sv,
    double code_var, double phase_var) {
    std::vector<double> scratch(2 * n);
    const int amb_start = static_cast<int>(n - n_sv);
    int indices[7] = {0, 1, 2, 3, 4, 0, 0};
    double values[7] = {0, 0, 0, 1, 0, 1, 1};

    // Code updates improve the common station and clock estimates. All
    // newly seen carriers must initialize against the same snapshot of
    // those estimates before any of the phase updates can change them.
    for (int pass = 0; pass < 3; ++pass) {
        const double* obs = pass == 0 ? code : phase;
        for (std::size_t j = 0; j < n_sv; ++j) {
            if ((pass == 1 && initialized[j]) || !std::isfinite(obs[j])) continue;
            const double dx = x[0] - sv[3 * j];
            const double dy = x[1] - sv[3 * j + 1];
            const double dz = x[2] - sv[3 * j + 2];
            const double rho = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (!(rho > 0.0) || !std::isfinite(rho)) continue;
            const int amb = amb_start + static_cast<int>(j);
            const int bias = isb ? isb[j] : -1;
            const double offset = bias >= 0 ? x[bias] : 0.0;
            const double delay = wet ? wet[j] * x[4] : 0.0;
            if (!std::isfinite(delay)) continue;
            if (pass == 1) {
                x[amb] = phase[j] - rho - x[3] - delay - offset;
                initialized[j] = true;
                continue;
            }

            values[0] = dx / rho;
            values[1] = dy / rho;
            values[2] = dz / rho;
            int hn = 4;
            double predicted = rho + x[3] + delay + offset;
            if (wet) {
                indices[hn] = 4;
                values[hn++] = wet[j];
            }
            if (bias >= 0) {
                indices[hn] = bias;
                values[hn++] = 1.0;
            }
            if (pass == 2) {
                indices[hn] = amb;
                values[hn++] = 1.0;
                predicted += x[amb];
            }
            update_sparse(x, P, n, indices, values, hn, obs[j] - predicted,
                          pass == 0 ? code_var : phase_var, scratch.data());
        }
    }
}

}  // namespace rinexpy_native
