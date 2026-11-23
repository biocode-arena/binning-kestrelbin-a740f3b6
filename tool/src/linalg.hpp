#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <utility>
#include <vector>

namespace kb {

// Cyclic Jacobi symmetric eigendecomposition for small dense matrices (n <= 256).
// Input A (n*n, symmetric, row-major) is overwritten; returns eigenvalues sorted descending
// and eigenvectors stored column-major in evecs (column k is evecs[row * n + k]).
inline void jacobi_eigh(int n, std::vector<double> A,
                        std::vector<double>& evals,
                        std::vector<double>& evecs) {
    evecs.assign((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) evecs[(size_t)i * n + i] = 1.0;

    std::vector<double> b(n), d(n), z(n, 0.0);
    for (int i = 0; i < n; ++i) {
        b[i] = d[i] = A[(size_t)i * n + i];
    }

    const int max_sweeps = 80;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double sm = 0.0;
        for (int p = 0; p < n - 1; ++p) {
            const size_t row_p = (size_t)p * n;
            for (int q = p + 1; q < n; ++q) {
                sm += std::abs(A[row_p + q]);
            }
        }
        if (sm < 1e-13) break;

        double thresh = (sweep < 3) ? (0.2 * sm / ((double)n * n)) : 0.0;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = A[(size_t)p * n + q];
                double g = 100.0 * std::abs(apq);
                if (sweep > 3 && (std::abs(d[p]) + g == std::abs(d[p])) &&
                    (std::abs(d[q]) + g == std::abs(d[q]))) {
                    A[(size_t)p * n + q] = 0.0;
                } else if (std::abs(apq) > thresh) {
                    double h = d[q] - d[p];
                    double t;
                    if (std::abs(h) + g == std::abs(h)) {
                        t = apq / h;
                    } else {
                        double theta = 0.5 * h / apq;
                        t = 1.0 / (std::abs(theta) + std::sqrt(1.0 + theta * theta));
                        if (theta < 0.0) t = -t;
                    }
                    double c = 1.0 / std::sqrt(1.0 + t * t);
                    double s = t * c;
                    double tau = s / (1.0 + c);
                    double h_upd = t * apq;
                    z[p] -= h_upd;
                    z[q] += h_upd;
                    d[p] -= h_upd;
                    d[q] += h_upd;
                    A[(size_t)p * n + q] = 0.0;

                    for (int j = 0; j < p; ++j) {
                        double g1 = A[(size_t)j * n + p];
                        double h1 = A[(size_t)j * n + q];
                        A[(size_t)j * n + p] = g1 - s * (h1 + g1 * tau);
                        A[(size_t)j * n + q] = h1 + s * (g1 - h1 * tau);
                    }
                    for (int j = p + 1; j < q; ++j) {
                        double g1 = A[(size_t)p * n + j];
                        double h1 = A[(size_t)j * n + q];
                        A[(size_t)p * n + j] = g1 - s * (h1 + g1 * tau);
                        A[(size_t)j * n + q] = h1 + s * (g1 - h1 * tau);
                    }
                    for (int j = q + 1; j < n; ++j) {
                        double g1 = A[(size_t)p * n + j];
                        double h1 = A[(size_t)q * n + j];
                        A[(size_t)p * n + j] = g1 - s * (h1 + g1 * tau);
                        A[(size_t)q * n + j] = h1 + s * (g1 - h1 * tau);
                    }
                    for (int j = 0; j < n; ++j) {
                        double g1 = evecs[(size_t)j * n + p];
                        double h1 = evecs[(size_t)j * n + q];
                        evecs[(size_t)j * n + p] = g1 - s * (h1 + g1 * tau);
                        evecs[(size_t)j * n + q] = h1 + s * (g1 - h1 * tau);
                    }
                }
            }
        }
        for (int i = 0; i < n; ++i) {
            b[i] += z[i];
            d[i] = b[i];
            z[i] = 0.0;
        }
    }

    // Sort eigenvalues descending
    std::vector<int> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b_idx) {
        return d[a] > d[b_idx];
    });

    evals.resize(n);
    std::vector<double> sorted_vecs((size_t)n * n);
    for (int k = 0; k < n; ++k) {
        int src = order[k];
        evals[k] = d[src];
        for (int r = 0; r < n; ++r) {
            sorted_vecs[(size_t)r * n + k] = evecs[(size_t)r * n + src];
        }
    }
    evecs.swap(sorted_vecs);
}

inline double weighted_median(std::vector<std::pair<double, double>>& vw) {
    if (vw.empty()) return 0.0;
    std::sort(vw.begin(), vw.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    double total = 0.0;
    for (const auto& p : vw) total += p.second;
    if (total <= 0.0) return vw[vw.size() / 2].first;
    double half = 0.5 * total;
    double acc = 0.0;
    for (const auto& p : vw) {
        acc += p.second;
        if (acc >= half) return p.first;
    }
    return vw.back().first;
}

inline double weighted_quantile(std::vector<std::pair<double, double>>& vw, double q) {
    if (vw.empty()) return 0.0;
    std::sort(vw.begin(), vw.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });
    double total = 0.0;
    for (const auto& p : vw) total += p.second;
    if (total <= 0.0) return vw[(size_t)(q * (vw.size() - 1))].first;
    double target = q * total;
    double acc = 0.0;
    for (const auto& p : vw) {
        acc += p.second;
        if (acc >= target) return p.first;
    }
    return vw.back().first;
}

}  // namespace kb
