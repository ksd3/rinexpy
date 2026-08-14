// LAMBDA ILS kernel. Keep the triangular orientation in sync with lambda_ar.py.
#include "lambda_ils.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <vector>

namespace rinexpy_native {

namespace {

using Integer = std::int64_t;
using Clock = std::chrono::steady_clock;
constexpr double kMaxExact = 9007199254740992.0;  // 2^53

Integer exact_integer(double x) {
    if (!(std::abs(x) < kMaxExact)) {
        throw std::overflow_error("integer solution exceeds exact floating-point range");
    }
    return static_cast<Integer>(x);
}

struct Deadline {
    double seconds;
    Clock::time_point start;
    bool reached() const {
        return seconds >= 0.0 &&
            std::chrono::duration<double>(Clock::now() - start).count() >= seconds;
    }
};

struct Operation {
    std::size_t j, i;
    double multiplier, offset;  // zero multiplier denotes a swap
};

// Unit triangular row operations and adjacent interchanges preserve the
// integer lattice. Record their inverses for the final candidates only.
std::vector<Operation> reduce(std::vector<double>& z, std::vector<double>& L,
                              std::vector<double>& D, const Deadline& deadline) {
    std::vector<Operation> history;
    const std::size_t n = z.size();
    std::size_t j = 1;
    while (j < n && !deadline.reached()) {
        double* row = L.data() + j * n;
        for (std::size_t k = j; k-- > 0;) {
            if (std::abs(row[k]) <= 0.5) continue;
            const double mu = std::nearbyint(row[k]);
            exact_integer(mu);
            for (std::size_t t = 0; t <= k; ++t) {
                row[t] -= mu * L[k * n + t];
            }
            // Recenter after each operation to retain fractional cycles.
            const double value = z[j] - mu * z[k];
            const double offset = std::nearbyint(value);
            z[j] = value - offset;
            history.push_back({j, k, mu, offset});
        }

        const std::size_t i = j - 1;
        const double coupling = row[i];
        const double marginal = D[j] + coupling * coupling * D[i];
        if (marginal >= D[i] * (1.0 - 1e-12)) {
            ++j;
            continue;
        }

        // Swap adjacent variables and refactor their two columns.
        const double eta = D[j] / marginal;
        const double gain = coupling * (D[i] / marginal);
        D[j] = D[i] * eta;
        D[i] = marginal;
        std::swap_ranges(row, row + i, L.data() + i * n);
        row[i] = gain;
        for (std::size_t t = j + 1; t < n; ++t) {
            double* tail = L.data() + t * n;
            const double left = tail[i], right = tail[j];
            tail[i] = gain * left + eta * right;
            tail[j] = left - coupling * right;
        }
        std::swap(z[i], z[j]);
        history.push_back({j, i, 0.0, 0.0});
        j = std::max<std::size_t>(1, i);
    }
    return history;
}

// Conditional rounding and cost via forward substitution in L. The
// public bootstrap routine needs only the integers, so D is optional.
double round_conditional(const double* L, const double* a, std::size_t n,
                         Integer* result, const double* D) {
    std::vector<double> residual(n);
    double score = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        double center = a[i];
        for (std::size_t k = 0; k < i; ++k) {
            center += L[i * n + k] * residual[k];
        }
        result[i] = exact_integer(std::nearbyint(center));
        residual[i] = static_cast<double>(result[i]) - center;
        if (D) score += residual[i] * residual[i] / D[i];
    }
    return score;
}

}  // namespace

void ldl(const double* Q, std::size_t n, double* L, double* D) {
    double scale = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        scale = std::max(scale, std::abs(Q[i * n + i]));
    }
    std::fill_n(L, n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        L[i * n + i] = 1.0;
        double diag = Q[i * n + i];
        if (!std::isfinite(diag)) throw std::invalid_argument("Q must contain finite values");
        for (std::size_t k = 0; k < i; ++k) {
            const double v = L[i * n + k];
            diag -= v * v * D[k];
        }
        if (!(diag > 0.0)) {
            throw LdlNotPositiveDefinite("Q is not positive definite");
        }
        D[i] = diag;
        for (std::size_t j = i + 1; j < n; ++j) {
            const double lower = Q[j * n + i], upper = Q[i * n + j];
            if (!std::isfinite(lower) || !std::isfinite(upper)) {
                throw std::invalid_argument("Q must contain finite values");
            }
            const double delta = upper - lower;
            if (std::abs(delta) > 1e-8 * scale) {
                throw std::invalid_argument("Q must be symmetric");
            }
            double s = lower + 0.5 * delta;
            for (std::size_t k = 0; k < i; ++k) {
                s -= L[j * n + k] * L[i * n + k] * D[k];
            }
            L[j * n + i] = s / diag;
        }
    }
}

void bootstrap(const double* L, const double* a_float, std::size_t n,
               Integer* a_int_out) {
    round_conditional(L, a_float, n, a_int_out, nullptr);
}

IlsResult integer_least_squares(const double* a_float,
                                const double* Q,
                                std::size_t n,
                                std::size_t n_cands,
                                std::uint64_t max_nodes,
                                double max_seconds) {
    if (n == 0 || n_cands == 0) {
        throw std::invalid_argument("n and n_cands must be positive");
    }
    if (!std::isfinite(max_seconds)) {
        throw std::invalid_argument("max_seconds must be finite");
    }
    const Deadline deadline{max_seconds, Clock::now()};
    IlsResult out;
    std::vector<double> original_D(n), z(n);
    std::vector<Integer> origin(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!(std::abs(a_float[i]) < kMaxExact)) {
            throw std::invalid_argument("a_float must contain finite ambiguities below 2**53 cycles");
        }
        origin[i] = static_cast<Integer>(std::nearbyint(a_float[i]));
        z[i] = a_float[i] - static_cast<double>(origin[i]);
    }
    out.L_factor.resize(n * n);
    ldl(Q, n, out.L_factor.data(), original_D.data());
    std::vector<double> L(out.L_factor), D(original_D);
    const auto history = reduce(z, L, D, deadline);

    std::vector<double> centers(n), current(n), step(n), residual(n), cost(n + 1);
    std::vector<std::vector<double>> candidates;
    auto& errors = out.sq_errors;
    double bound = std::numeric_limits<double>::infinity();
    std::size_t i = 0;
    bool descend = true;
    while (true) {
        if (out.nodes_visited == max_nodes) {
            out.aborted_reason = 1;
            break;
        }
        if (deadline.reached()) {
            out.aborted_reason = 2;
            break;
        }
        ++out.nodes_visited;
        if (descend) {
            double center = z[i];
            for (std::size_t k = 0; k < i; ++k) {
                center += L[i * n + k] * residual[k];
            }
            centers[i] = center;
            current[i] = std::nearbyint(center);
            step[i] = center >= current[i] ? 1.0 : -1.0;
        } else {
            // Alternate around the nearest integer in increasing distance.
            current[i] += step[i];
            step[i] = -step[i] + (step[i] > 0.0 ? -1.0 : 1.0);
        }
        const double diff = current[i] - centers[i];
        const double score = cost[i] + diff * diff / D[i];
        descend = false;
        if (score >= bound) {
            if (i == 0) break;
            --i;
        } else if (i + 1 < n) {
            residual[i] = diff;
            cost[++i] = score;
            descend = true;
        } else {
            const auto pos = std::upper_bound(errors.begin(), errors.end(), score);
            candidates.insert(candidates.begin() + (pos - errors.begin()), current);
            errors.insert(pos, score);
            if (errors.size() > n_cands) {
                candidates.pop_back();
                errors.pop_back();
            }
            if (errors.size() == n_cands) bound = errors.back();
        }
    }

    if (candidates.empty()) {
        if (!out.aborted_reason) {
            throw LdlNotPositiveDefinite("non-finite integer search cost");
        }
        // No leaf reached. Return the original-coordinate bootstrap.
        out.n_returned = 1;
        out.candidates.resize(n);
        for (std::size_t k = 0; k < n; ++k) z[k] = a_float[k] - origin[k];
        errors.push_back(round_conditional(out.L_factor.data(), z.data(), n,
                                           out.candidates.data(), original_D.data()));
        for (std::size_t k = 0; k < n; ++k) out.candidates[k] += origin[k];
        return out;
    }

    out.n_returned = candidates.size();
    out.candidates.reserve(candidates.size() * n);
    for (auto& candidate : candidates) {
        for (auto op = history.rbegin(); op != history.rend(); ++op) {
            if (op->multiplier != 0.0) {
                const double delta = op->multiplier * candidate[op->i];
                exact_integer(delta);
                exact_integer(delta + op->offset);
                candidate[op->j] += delta + op->offset;
                exact_integer(candidate[op->j]);
            } else {
                std::swap(candidate[op->i], candidate[op->j]);
            }
        }
        for (std::size_t k = 0; k < n; ++k) {
            out.candidates.push_back(origin[k] + exact_integer(candidate[k]));
        }
    }
    return out;
}

}  // namespace rinexpy_native
