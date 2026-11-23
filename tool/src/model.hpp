#pragma once

#include "depth.hpp"
#include "fasta_kmer.hpp"
#include "linalg.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace kb {

static constexpr float D0_SHIFT = 0.5f;
static constexpr float L_EFF_FRAG = 350.0f;
static constexpr float PI_F = 3.14159265358979323846f;
static constexpr float LOG_2PI_F = 1.83787706640934548356f;

inline float soft_cap(float x, float cap) {
    // Smooth mixture cap: -log(exp(-cap) + exp(-x)), saturates at cap for x >> cap, ~x for x << cap
    if (x > cap) {
        return cap - std::log1p(std::exp(cap - x));
    } else {
        return x - std::log1p(std::exp(x - cap));
    }
}

struct SampleKDE {
    static constexpr int NBINS = 512;
    static constexpr int NBW = 5;
    float bw_vals[NBW] = {0.10f, 0.20f, 0.35f, 0.60f, 1.10f};
    float log_bw[NBW];
    float y_min = -2.0f;
    float y_max = 10.0f;
    float inv_step = 1.0f;
    float step = 0.02f;
    float log_density[NBW][NBINS];
    float std_y = 1.0f;
    float mean_y = 0.0f;
    bool degenerate = false;

    void build(const std::vector<float>& ys, const std::vector<float>& ws) {
        for (int b = 0; b < NBW; ++b) log_bw[b] = std::log(bw_vals[b]);

        double sum_w = 0.0, sum_wy = 0.0, sum_wy2 = 0.0;
        float mn = std::numeric_limits<float>::max();
        float mx = std::numeric_limits<float>::lowest();
        for (size_t i = 0; i < ys.size(); ++i) {
            float y = ys[i];
            float w = ws[i];
            if (w <= 0.0f) continue;
            if (y < mn) mn = y;
            if (y > mx) mx = y;
            sum_w += w;
            sum_wy += (double)w * y;
            sum_wy2 += (double)w * y * y;
        }
        if (sum_w <= 0.0) {
            degenerate = true;
            return;
        }
        mean_y = (float)(sum_wy / sum_w);
        double var = std::max(0.0, sum_wy2 / sum_w - (double)mean_y * mean_y);
        std_y = (float)std::sqrt(var);
        if (std_y < 1e-4f) {
            degenerate = true;
        }

        y_min = mn - 1.5f;
        y_max = mx + 1.5f;
        if (y_max - y_min < 2.0f) {
            y_min -= 1.0f;
            y_max += 1.0f;
        }
        step = (y_max - y_min) / (float)(NBINS - 1);
        inv_step = 1.0f / step;

        double hist[NBINS];
        std::fill(std::begin(hist), std::end(hist), 0.0);
        for (size_t i = 0; i < ys.size(); ++i) {
            float w = ws[i];
            if (w <= 0.0f) continue;
            float pos = (ys[i] - y_min) * inv_step;
            int idx = (int)pos;
            if (idx < 0) idx = 0;
            if (idx >= NBINS - 1) idx = NBINS - 2;
            float frac = pos - (float)idx;
            hist[idx] += (double)w * (1.0 - frac);
            hist[idx + 1] += (double)w * frac;
        }
        for (int i = 0; i < NBINS; ++i) hist[i] /= sum_w;

        // Convolve histogram with exact Gaussian kernel for each bandwidth
        for (int b = 0; b < NBW; ++b) {
            double bw = bw_vals[b];
            int rad = std::min(NBINS - 1, (int)std::ceil(5.0 * bw * inv_step));
            std::vector<double> kern(2 * rad + 1);
            double norm = 1.0 / (std::sqrt(2.0 * 3.14159265358979323846) * bw);
            for (int d = -rad; d <= rad; ++d) {
                double dy = (double)d * step;
                kern[d + rad] = norm * std::exp(-0.5 * (dy * dy) / (bw * bw));
            }
            for (int i = 0; i < NBINS; ++i) {
                double acc = 0.0;
                int j0 = std::max(0, i - rad);
                int j1 = std::min(NBINS - 1, i + rad);
                for (int j = j0; j <= j1; ++j) {
                    acc += hist[j] * kern[j - i + rad];
                }
                log_density[b][i] = (float)std::log(std::max(acc, 1e-8));
            }
        }
    }

    inline float eval_log_density(float y, float bw) const {
        float pos = (y - y_min) * inv_step;
        if (pos < 0.0f) pos = 0.0f;
        if (pos > (float)(NBINS - 2)) pos = (float)(NBINS - 2);
        int i0 = (int)pos;
        float fy = pos - (float)i0;

        float lb = std::log(std::clamp(bw, bw_vals[0], bw_vals[NBW - 1]));
        int b0 = 0;
        while (b0 < NBW - 2 && lb > log_bw[b0 + 1]) ++b0;
        float fb = (lb - log_bw[b0]) / (log_bw[b0 + 1] - log_bw[b0]);
        fb = std::clamp(fb, 0.0f, 1.0f);

        float v0 = log_density[b0][i0] * (1.0f - fy) + log_density[b0][i0 + 1] * fy;
        float v1 = log_density[b0 + 1][i0] * (1.0f - fy) + log_density[b0 + 1][i0 + 1] * fy;
        return v0 * (1.0f - fb) + v1 * fb;
    }
};

struct PairScore {
    float llr_comp;
    float llr_cov;
    float llr_total;
};

struct BinningModel {
    int n_contigs = 0;
    int n_samples = 0;
    int plda_dim = 0;
    uint32_t core_min_len = 2000;
    uint32_t recruit_min_len = 1000;

    // Composition PLDA parameters
    double c0 = 0.15;
    double c1 = 3400.0;
    double alpha_lr = 1.75;
    std::vector<double> mu_h4;     // [136]
    std::vector<double> proj_P;    // [136 * plda_dim], row-major (row = k4, col = dim)
    std::vector<float> lam;        // [plda_dim]
    std::vector<float> U;          // [n_contigs * plda_dim] (valid where k4_row >= 0)
    std::vector<float> tau;        // [n_contigs]

    // Coverage model parameters
    std::vector<float> Y;          // [n_contigs * n_samples]
    std::vector<float> sig2;       // [n_contigs * n_samples]
    std::vector<float> kappa;      // [n_samples]
    std::vector<SampleKDE> bg_kde; // [n_samples]
    float s_eff = 1.0f;
    float cov_pos_scale = 1.0f;

    // Prior & calibration
    float est_n_genomes = 10.0f;
    float beta_prior = 2.0f;
    float comp_cap = 7.5f;
    float cov_cap = 8.0f;
    float eta_comp = 0.90f;

    // Compact joint ANN embedding (for core contigs)
    int ann_dim = 0;
    int ann_comp_dim = 0;

    inline void project_hellinger(const double* h4, float* out_u) const {
        double hc[N_K4];
        for (int i = 0; i < N_K4; ++i) hc[i] = h4[i] - mu_h4[i];
        for (int k = 0; k < plda_dim; ++k) {
            double s = 0.0;
            for (int i = 0; i < N_K4; ++i) {
                s += hc[i] * proj_P[(size_t)i * plda_dim + k];
            }
            out_u[k] = (float)s;
        }
    }

    inline void project_k4_u64(const uint64_t* counts, float* out_u) const {
        double h4[N_K4];
        counts_to_hellinger_u64(counts, h4);
        project_hellinger(h4, out_u);
    }

    __attribute__((target_clones("default", "avx2")))
    static float plda_llr_kernel(const float* __restrict__ ui, float ti,
                                 const float* __restrict__ uj, float tj,
                                 const float* __restrict__ lam_p, int K) {
        float sum = 0.0f;
        const float titj = ti * tj;
        const float tipj = ti + tj;
        for (int k = 0; k < K; ++k) {
            float lk = lam_p[k];
            float a = lk + ti;
            float b = lk + tj;
            float det = titj + lk * tipj;
            float inv_det = 1.0f / det;
            float ratio = (a * b) * inv_det;
            float x = ui[k];
            float y = uj[k];
            float quad = (lk * lk * (x * x / a + y * y / b) - 2.0f * lk * x * y) * inv_det;
            sum += std::log(ratio) - quad;
        }
        return 0.5f * sum;
    }

    inline float comp_llr_vec(const float* ui, float ti, const float* uj, float tj) const {
        return eta_comp * plda_llr_kernel(ui, ti, uj, tj, lam.data(), plda_dim);
    }

    inline float cov_llr_vec(const float* yi, const float* s2i,
                             const float* yj, const float* s2j) const {
        if (n_samples == 0) return 0.0f;
        float pos_sum = 0.0f;
        float pen_sum = 0.0f;
        for (int s = 0; s < n_samples; ++s) {
            if (bg_kde[s].degenerate) continue;
            float va = s2i[s];
            float vb = s2j[s];
            float s2 = va + vb;
            float diff = yi[s] - yj[s];
            float ybar = (yi[s] * vb + yj[s] * va) / s2;
            float bw = std::sqrt(s2);
            float log_same0 = -0.5f * (LOG_2PI_F + std::log(s2));
            float log_bg = bg_kde[s].eval_log_density(ybar, bw);
            float sample_pos = log_same0 - log_bg;
            // When both contigs/clusters are near zero depth (absent in this sample),
            // do not grant a large positive bonus (absent genomes should separate by composition).
            static const float LOG_D0_NEAR = std::log(D0_SHIFT + 0.12f);
            if (yi[s] < LOG_D0_NEAR && yj[s] < LOG_D0_NEAR && sample_pos > 0.55f) {
                sample_pos = 0.55f;
            }
            pos_sum += sample_pos;
            pen_sum += -0.5f * (diff * diff) / s2;
        }
        if (pos_sum > 0.0f) pos_sum *= cov_pos_scale;
        return pos_sum + pen_sum;
    }

    inline PairScore score_pair(int i, int j) const {
        float lc = comp_llr_vec(&U[(size_t)i * plda_dim], tau[i],
                                &U[(size_t)j * plda_dim], tau[j]);
        float lv = cov_llr_vec(&Y[(size_t)i * n_samples], &sig2[(size_t)i * n_samples],
                               &Y[(size_t)j * n_samples], &sig2[(size_t)j * n_samples]);
        float lc_safe = soft_cap(lc, comp_cap);
        float lv_safe = soft_cap(lv, cov_cap);
        return {lc, lv, lc_safe + lv_safe};
    }

    inline void build_ann_vector(int i, float* out,
                                 const std::vector<float>& comp_scales,
                                 float cov_weight) const {
        const float* ui = &U[(size_t)i * plda_dim];
        for (int k = 0; k < ann_comp_dim; ++k) {
            out[k] = ui[k] * comp_scales[k];
        }
        const float* yi = &Y[(size_t)i * n_samples];
        for (int s = 0; s < n_samples; ++s) {
            if (bg_kde[s].degenerate) {
                out[ann_comp_dim + s] = 0.0f;
            } else {
                out[ann_comp_dim + s] = ((yi[s] - bg_kde[s].mean_y) / std::max(bg_kde[s].std_y, 0.1f)) * cov_weight;
            }
        }
    }
};

inline BinningModel fit_model(const ContigData& cd, const DepthData& dd) {
    BinningModel m;
    m.n_contigs = (int)cd.names.size();
    m.n_samples = dd.n_samples;

    // Adaptive core_min_len: default 2000; lower to 1500 if >40% of assembly bp is in contigs < 2000
    uint64_t bp_ge_2000 = 0, bp_ge_1500 = 0, bp_ge_1000 = 0;
    for (uint32_t L : cd.lengths) {
        if (L >= 2000) bp_ge_2000 += L;
        if (L >= 1500) bp_ge_1500 += L;
        if (L >= 1000) bp_ge_1000 += L;
    }
    if (cd.total_bp > 0 && (double)bp_ge_2000 < 0.60 * (double)cd.total_bp &&
        (double)bp_ge_1500 >= 0.70 * (double)cd.total_bp) {
        m.core_min_len = 1500;
    } else if (cd.total_bp > 0 && (double)bp_ge_1500 < 0.50 * (double)cd.total_bp &&
               bp_ge_1000 > 0) {
        m.core_min_len = 1000;
    } else {
        m.core_min_len = 2000;
    }
    m.recruit_min_len = 1000;

    // Collect core contig indices
    std::vector<int> core_ids;
    core_ids.reserve(m.n_contigs);
    for (int i = 0; i < m.n_contigs; ++i) {
        if (cd.lengths[i] >= m.core_min_len && cd.k4_row[i] >= 0) {
            core_ids.push_back(i);
        }
    }
    if (core_ids.empty()) {
        for (int i = 0; i < m.n_contigs; ++i) {
            if (cd.k4_row[i] >= 0) core_ids.push_back(i);
        }
    }

    // 1. Estimate length-variance law tau(L) = c0 + c1/L and within-genome Sw from split pairs
    std::vector<double> Sw((size_t)N_K4 * N_K4, 0.0);
    if (cd.split_pairs.size() >= 25) {
        const size_t P = cd.split_pairs.size();
        std::vector<double> sq(P);
        for (size_t i = 0; i < P; ++i) {
            double s = 0.0;
            for (int k = 0; k < N_K4; ++k) {
                double d = cd.split_pairs[i].diff[k];
                s += d * d;
            }
            sq[i] = 0.5 * s;
        }
        std::vector<double> sq_sorted = sq;
        std::sort(sq_sorted.begin(), sq_sorted.end());
        double p95 = sq_sorted[(size_t)(0.95 * (P - 1))];

        // 2x2 least squares: sq ~ a0 + a1 * (1/L)
        double s00 = 0.0, s01 = 0.0, s11 = 0.0, b0 = 0.0, b1 = 0.0;
        std::vector<size_t> kept;
        kept.reserve(P);
        for (size_t i = 0; i < P; ++i) {
            if (sq[i] <= p95) {
                kept.push_back(i);
                double x = 1.0 / (double)cd.split_pairs[i].window_len;
                s00 += 1.0;
                s01 += x;
                s11 += x * x;
                b0 += sq[i];
                b1 += x * sq[i];
            }
        }
        double det = s00 * s11 - s01 * s01;
        double a0 = 0.0018, a1 = 38.0;
        if (det > 1e-18) {
            double c_a0 = (s11 * b0 - s01 * b1) / det;
            double c_a1 = (-s01 * b0 + s00 * b1) / det;
            if (c_a1 > 10.0 && c_a1 < 200.0) {
                a1 = c_a1;
                a0 = std::clamp(c_a0, 0.0005, 0.03);
            } else {
                // Weak length spread in split pairs: estimate a0 given multinomial slope a1=38
                double mean_res = (b0 - 38.0 * s01) / std::max(s00, 1.0);
                a1 = 38.0;
                a0 = std::clamp(mean_res, 0.0008, 0.03);
            }
        }
        double ref_v = a0 + a1 / 4000.0;
        m.c0 = std::max(a0 / ref_v, 0.12);
        m.c1 = a1 / ref_v;

        // Compute normalized Sw across kept split pairs in parallel
        int nthreads = omp_get_max_threads();
        std::vector<std::vector<double>> local_Sw(nthreads, std::vector<double>((size_t)N_K4 * N_K4, 0.0));
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& LSw = local_Sw[tid];
            #pragma omp for schedule(static)
            for (size_t idx = 0; idx < kept.size(); ++idx) {
                const auto& sp = cd.split_pairs[kept[idx]];
                double inv_sqrt_tau = 1.0 / std::sqrt(m.c0 + m.c1 / (double)sp.window_len);
                double v[N_K4];
                for (int k = 0; k < N_K4; ++k) v[k] = (double)sp.diff[k] * inv_sqrt_tau;
                for (int r = 0; r < N_K4; ++r) {
                    double vr = v[r];
                    double* row = &LSw[(size_t)r * N_K4];
                    for (int c = r; c < N_K4; ++c) {
                        row[c] += vr * v[c];
                    }
                }
            }
        }
        double inv_2n = 1.0 / (2.0 * (double)kept.size());
        for (int t = 0; t < nthreads; ++t) {
            for (int r = 0; r < N_K4; ++r) {
                for (int c = r; c < N_K4; ++c) {
                    Sw[(size_t)r * N_K4 + c] += local_Sw[t][(size_t)r * N_K4 + c];
                }
            }
        }
        for (int r = 0; r < N_K4; ++r) {
            for (int c = r; c < N_K4; ++c) {
                double val = Sw[(size_t)r * N_K4 + c] * inv_2n;
                Sw[(size_t)r * N_K4 + c] = val;
                Sw[(size_t)c * N_K4 + r] = val;
            }
        }
    } else {
        // Fallback analytical multinomial Hellinger covariance at L_ref = 4000
        m.c0 = 0.15;
        m.c1 = 3400.0;
        double v = 1.0 / (4.0 * 4000.0);
        for (int r = 0; r < N_K4; ++r) Sw[(size_t)r * N_K4 + r] = v;
    }

    // Adaptive Ledoit-Wolf style shrinkage regularization of Sw (prevents rank deficiency when split_pairs is small!)
    double tr_sw = 0.0;
    for (int i = 0; i < N_K4; ++i) tr_sw += Sw[(size_t)i * N_K4 + i];
    double mean_diag = tr_sw / (double)N_K4;
    const double n_sp = (double)cd.split_pairs.size();
    const double reg = std::clamp((double)N_K4 / ((double)N_K4 + 0.4 * n_sp), 0.12, 0.85);
    for (int r = 0; r < N_K4; ++r) {
        for (int c = 0; c < N_K4; ++c) {
            double val = (1.0 - reg) * Sw[(size_t)r * N_K4 + c];
            if (r == c) {
                val += reg * (0.65 * Sw[(size_t)r * N_K4 + r] + 0.35 * mean_diag) + 1e-8;
            }
            Sw[(size_t)r * N_K4 + c] = val;
        }
    }

    // 2. Compute length-weighted mean mu_h4 and total covariance St over core contigs
    m.mu_h4.assign(N_K4, 0.0);
    double sum_w = 0.0;
    double sum_w_tau = 0.0;
    {
        int nthreads = omp_get_max_threads();
        std::vector<std::vector<double>> l_mu(nthreads, std::vector<double>(N_K4, 0.0));
        std::vector<double> l_w(nthreads, 0.0), l_wt(nthreads, 0.0);
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            float h[N_K4];
            #pragma omp for schedule(static)
            for (size_t idx = 0; idx < core_ids.size(); ++idx) {
                int id = core_ids[idx];
                double w = (double)std::min<uint32_t>(cd.lengths[id], 50000u);
                counts_to_hellinger(&cd.k4_counts[(size_t)cd.k4_row[id] * N_K4], h);
                l_w[tid] += w;
                l_wt[tid] += w * (m.c0 + m.c1 / (double)std::max<uint32_t>(cd.lengths[id], 500u));
                for (int k = 0; k < N_K4; ++k) l_mu[tid][k] += w * (double)h[k];
            }
        }
        for (int t = 0; t < nthreads; ++t) {
            sum_w += l_w[t];
            sum_w_tau += l_wt[t];
            for (int k = 0; k < N_K4; ++k) m.mu_h4[k] += l_mu[t][k];
        }
        if (sum_w > 0.0) {
            for (int k = 0; k < N_K4; ++k) m.mu_h4[k] /= sum_w;
        }
    }
    double mean_tau = (sum_w > 0.0) ? (sum_w_tau / sum_w) : 1.0;

    std::vector<double> St((size_t)N_K4 * N_K4, 0.0);
    {
        int nthreads = omp_get_max_threads();
        std::vector<std::vector<double>> l_St(nthreads, std::vector<double>((size_t)N_K4 * N_K4, 0.0));
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& LSt = l_St[tid];
            float h[N_K4];
            double hc[N_K4];
            #pragma omp for schedule(static)
            for (size_t idx = 0; idx < core_ids.size(); ++idx) {
                int id = core_ids[idx];
                double w = (double)std::min<uint32_t>(cd.lengths[id], 50000u) / sum_w;
                counts_to_hellinger(&cd.k4_counts[(size_t)cd.k4_row[id] * N_K4], h);
                for (int k = 0; k < N_K4; ++k) hc[k] = (double)h[k] - m.mu_h4[k];
                for (int r = 0; r < N_K4; ++r) {
                    double wr = w * hc[r];
                    double* row = &LSt[(size_t)r * N_K4];
                    for (int c = r; c < N_K4; ++c) {
                        row[c] += wr * hc[c];
                    }
                }
            }
        }
        for (int t = 0; t < nthreads; ++t) {
            for (int r = 0; r < N_K4; ++r) {
                for (int c = r; c < N_K4; ++c) {
                    St[(size_t)r * N_K4 + c] += l_St[t][(size_t)r * N_K4 + c];
                }
            }
        }
        for (int r = 0; r < N_K4; ++r) {
            for (int c = r; c < N_K4; ++c) {
                St[(size_t)c * N_K4 + r] = St[(size_t)r * N_K4 + c];
            }
        }
    }

    // 3. Generalized eigendecomposition: W_inv_half = Sw^-1/2, M = W_inv_half * St * W_inv_half
    std::vector<double> eigw, Vw;
    jacobi_eigh(N_K4, Sw, eigw, Vw);

    // W_inv_half = Vw * diag(1/sqrt(max(eigw, floor))) * Vw^T
    double eigw_floor = std::max(1e-8, eigw[0] * 1e-5);
    std::vector<double> Winv((size_t)N_K4 * N_K4, 0.0);
    for (int r = 0; r < N_K4; ++r) {
        for (int c = r; c < N_K4; ++c) {
            double s = 0.0;
            for (int k = 0; k < N_K4; ++k) {
                double inv_sq = 1.0 / std::sqrt(std::max(eigw[k], eigw_floor));
                s += Vw[(size_t)r * N_K4 + k] * inv_sq * Vw[(size_t)c * N_K4 + k];
            }
            Winv[(size_t)r * N_K4 + c] = s;
            Winv[(size_t)c * N_K4 + r] = s;
        }
    }

    // Tmp = Winv * St, M = Tmp * Winv
    std::vector<double> Tmp((size_t)N_K4 * N_K4, 0.0);
    for (int r = 0; r < N_K4; ++r) {
        for (int k = 0; k < N_K4; ++k) {
            double wrk = Winv[(size_t)r * N_K4 + k];
            for (int c = 0; c < N_K4; ++c) {
                Tmp[(size_t)r * N_K4 + c] += wrk * St[(size_t)k * N_K4 + c];
            }
        }
    }
    std::vector<double> Mmat((size_t)N_K4 * N_K4, 0.0);
    for (int r = 0; r < N_K4; ++r) {
        for (int c = r; c < N_K4; ++c) {
            double s = 0.0;
            for (int k = 0; k < N_K4; ++k) {
                s += Tmp[(size_t)r * N_K4 + k] * Winv[(size_t)k * N_K4 + c];
            }
            Mmat[(size_t)r * N_K4 + c] = s;
            Mmat[(size_t)c * N_K4 + r] = s;
        }
    }

    std::vector<double> eigt, Vt;
    jacobi_eigh(N_K4, Mmat, eigt, Vt);

    // Long-range assembly/biological variance inflation factor
    // Check bottom of 103-dim de Bruijn subspace (index 80..95)
    double p_sub = eigt[std::min(85, N_K4 - 1)] / std::max(mean_tau, 0.05);
    m.alpha_lr = std::clamp(std::max(1.75, 1.15 * p_sub), 1.75, 3.5);

    std::vector<double> all_lam(N_K4);
    int keep = 0;
    for (int k = 0; k < N_K4; ++k) {
        all_lam[k] = std::max(0.0, eigt[k] / m.alpha_lr - mean_tau);
        if (all_lam[k] > 0.12 && keep < 80) ++keep;
    }
    if (keep < 8) {
        keep = std::min(8, N_K4);
        for (int k = 0; k < keep; ++k) all_lam[k] = std::max(all_lam[k], 0.15);
    }
    m.plda_dim = keep;
    m.lam.resize(keep);
    for (int k = 0; k < keep; ++k) m.lam[k] = (float)all_lam[k];

    // Projection matrix P = (Winv * Vt[:, :keep]) / sqrt(alpha_lr)
    m.proj_P.assign((size_t)N_K4 * keep, 0.0);
    double inv_sqrt_a = 1.0 / std::sqrt(m.alpha_lr);
    for (int r = 0; r < N_K4; ++r) {
        for (int k = 0; k < keep; ++k) {
            double s = 0.0;
            for (int j = 0; j < N_K4; ++j) {
                s += Winv[(size_t)r * N_K4 + j] * Vt[(size_t)j * N_K4 + k];
            }
            m.proj_P[(size_t)r * keep + k] = s * inv_sqrt_a;
        }
    }

    // 4. Project all contigs with k4_row >= 0 to U and compute tau[i]
    m.U.assign((size_t)m.n_contigs * keep, 0.0f);
    m.tau.assign(m.n_contigs, 1.0f);
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < m.n_contigs; ++i) {
        double L = (double)std::max<uint32_t>(cd.lengths[i], 500u);
        m.tau[i] = (float)(m.c0 + m.c1 / L);
        int32_t row = cd.k4_row[i];
        if (row >= 0) {
            float h[N_K4];
            counts_to_hellinger(&cd.k4_counts[(size_t)row * N_K4], h);
            double hc[N_K4];
            for (int q = 0; q < N_K4; ++q) hc[q] = (double)h[q] - m.mu_h4[q];
            float* out_u = &m.U[(size_t)i * keep];
            for (int k = 0; k < keep; ++k) {
                double s = 0.0;
                for (int q = 0; q < N_K4; ++q) {
                    s += hc[q] * m.proj_P[(size_t)q * keep + k];
                }
                out_u[k] = (float)s;
            }
        }
    }

    // 5. Coverage model
    const int S = m.n_samples;
    m.Y.assign((size_t)m.n_contigs * S, 0.0f);
    m.sig2.assign((size_t)m.n_contigs * S, 0.1f);
    m.kappa.assign(S, 0.10f);
    m.bg_kde.resize(S);

    for (int s = 0; s < S; ++s) {
        std::vector<float> vm_vals;
        vm_vals.reserve(core_ids.size());
        for (int id : core_ids) {
            float d = dd.depths[(size_t)id * S + s];
            float v = dd.vars[(size_t)id * S + s];
            if (d > 2.0f && v > 0.0f) vm_vals.push_back(v / d);
        }
        float vm_med = 1.2f;
        if (!vm_vals.empty()) {
            size_t mid = vm_vals.size() / 2;
            std::nth_element(vm_vals.begin(), vm_vals.begin() + mid, vm_vals.end());
            vm_med = vm_vals[mid];
        }
        m.kappa[s] = 0.08f + 0.02f * std::clamp(vm_med, 1.0f, 5.0f);
    }

    #pragma omp parallel for schedule(static)
    for (int i = 0; i < m.n_contigs; ++i) {
        float n_eff = std::max((float)cd.lengths[i] / L_EFF_FRAG, 1.0f);
        for (int s = 0; s < S; ++s) {
            float d = dd.depths[(size_t)i * S + s];
            float v = dd.vars[(size_t)i * S + s];
            float dp = d + D0_SHIFT;
            m.Y[(size_t)i * S + s] = std::log(dp);
            float v_eff = std::max({v, d, 0.25f});
            float samp = v_eff / (n_eff * dp * dp);
            float frac = d / dp;
            float sys = (m.kappa[s] * m.kappa[s]) * (frac * frac);
            m.sig2[(size_t)i * S + s] = std::max(samp + sys, 0.008f);
        }
    }

    // Build 1D KDE background density per sample (weighted by capped length over core contigs)
    std::vector<float> core_w(core_ids.size());
    for (size_t idx = 0; idx < core_ids.size(); ++idx) {
        core_w[idx] = (float)std::min<uint32_t>(cd.lengths[core_ids[idx]], 50000u);
    }
    for (int s = 0; s < S; ++s) {
        std::vector<float> ys(core_ids.size());
        for (size_t idx = 0; idx < core_ids.size(); ++idx) {
            ys[idx] = m.Y[(size_t)core_ids[idx] * S + s];
        }
        m.bg_kde[s].build(ys, core_w);
    }

    // Compute effective independent sample count S_eff from sample correlation matrix
    int active_s = 0;
    for (int s = 0; s < S; ++s) {
        if (!m.bg_kde[s].degenerate) ++active_s;
    }
    if (active_s <= 1) {
        m.s_eff = (float)active_s;
        m.cov_pos_scale = 1.0f;
    } else {
        std::vector<double> R((size_t)S * S, 0.0);
        double sw = 0.0;
        for (float w : core_w) sw += w;
        for (int a = 0; a < S; ++a) {
            if (m.bg_kde[a].degenerate) continue;
            for (int b = a; b < S; ++b) {
                if (m.bg_kde[b].degenerate) continue;
                double cov = 0.0;
                for (size_t idx = 0; idx < core_ids.size(); ++idx) {
                    int id = core_ids[idx];
                    double ya = m.Y[(size_t)id * S + a] - m.bg_kde[a].mean_y;
                    double yb = m.Y[(size_t)id * S + b] - m.bg_kde[b].mean_y;
                    cov += (double)core_w[idx] * ya * yb;
                }
                double r = cov / (sw * std::max((double)m.bg_kde[a].std_y * m.bg_kde[b].std_y, 1e-8));
                r = std::clamp(r, -1.0, 1.0);
                R[(size_t)a * S + b] = R[(size_t)b * S + a] = r;
            }
        }
        double sum_r2 = 0.0;
        for (int a = 0; a < S; ++a) {
            if (m.bg_kde[a].degenerate) continue;
            for (int b = 0; b < S; ++b) {
                if (m.bg_kde[b].degenerate) continue;
                sum_r2 += R[(size_t)a * S + b] * R[(size_t)a * S + b];
            }
        }
        m.s_eff = std::clamp((float)((double)active_s * active_s / std::max(sum_r2, 1.0)), 1.0f, (float)active_s);
        m.cov_pos_scale = m.s_eff / (float)active_s;
    }

    // 6. Prior and mixture caps
    m.est_n_genomes = std::max(5.0f, (float)((double)cd.total_bp / 3.0e6));
    m.beta_prior = std::log(m.est_n_genomes);
    if (active_s <= 1) {
        m.comp_cap = 11.0f;
        m.cov_cap = 4.5f;
    } else {
        m.comp_cap = 7.5f;
        m.cov_cap = 5.0f + 1.5f * std::min(m.s_eff, 4.0f);
    }
    m.eta_comp = 0.90f;

    m.ann_comp_dim = std::min(m.plda_dim, 32);
    m.ann_dim = m.ann_comp_dim + S;

    return m;
}

}  // namespace kb
