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
// where q = A h. With H having only ~4 nonzeros (indices 0..3 always,
// plus 4+sv_index when is_phase), computing hp and q is O(n) instead
// of O(n^2). The remaining O(n^2) work is the outer-product updates,
// which we do with two dense loops.

#include "kalman_update.hpp"

#include <cmath>
#include <cstring>
#include <vector>

namespace rinexpy_native {

namespace {

// Inline helper to index row-major (i, j) of an n x n matrix.
inline std::size_t IJ(std::size_t i, std::size_t j, std::size_t n) noexcept {
    return i * n + j;
}

}  // namespace

void kalman_scalar_update_sparse(
    double* x, double* P, std::size_t n,
    const int* h_idx, const double* h_val, int hn,
    double innov, double r) noexcept {
    if (hn <= 0) return;

    // hp = H @ P; column-major access of P (P is symmetric so row=col).
    std::vector<double> hp(n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        double s_ = 0.0;
        for (int a = 0; a < hn; ++a) {
            s_ += h_val[a] * P[IJ(static_cast<std::size_t>(h_idx[a]), j, n)];
        }
        hp[j] = s_;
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
    std::vector<double> k(n);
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

    // A = P - outer(k, hp). Row-major: A[i,j] = P[i,j] - k[i] * hp[j].
    // Compute and store A in P directly; that's the standard
    // covariance update except we still need q = A @ h before doing
    // the final correction. We compute q on the fly while writing A.

    // First overwrite P with A (P_new = P - k * hp^T).
    for (std::size_t i = 0; i < n; ++i) {
        const double ki = k[i];
        for (std::size_t j = 0; j < n; ++j) {
            P[IJ(i, j, n)] -= ki * hp[j];
        }
    }

    // q = A h: q[i] = sum_a h_val[a] * A[i, h_idx[a]].
    std::vector<double> q(n);
    for (std::size_t i = 0; i < n; ++i) {
        double s_ = 0.0;
        for (int a = 0; a < hn; ++a) {
            s_ += h_val[a] * P[IJ(i, static_cast<std::size_t>(h_idx[a]), n)];
        }
        q[i] = s_;
    }

    // Final: P' = A - outer(q, k) + outer(k, k) * r.
    for (std::size_t i = 0; i < n; ++i) {
        const double qi = q[i];
        const double ki = k[i];
        const double ki_r = ki * r;
        for (std::size_t j = 0; j < n; ++j) {
            P[IJ(i, j, n)] += -qi * k[j] + ki_r * k[j];
        }
    }
}

void kalman_epoch_update(
    double* x, double* P, std::size_t n, bool* initialized,
    const double* sv, const double* code, const double* phase,
    const double* wet, const int* isb, std::size_t n_sv,
    double code_var, double phase_var) {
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
            kalman_scalar_update_sparse(x, P, n, indices, values, hn,
                                        obs[j] - predicted,
                                        pass == 0 ? code_var : phase_var);
        }
    }
}

}  // namespace rinexpy_native
