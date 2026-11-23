#pragma once

#include "model.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace kb {

struct GraphEdge {
    int32_t to;
    float weight;
    float llr;
};

struct SparseGraph {
    int n_nodes = 0;
    std::vector<int> core_to_orig;       // [n_nodes] -> original contig id
    std::vector<int> orig_to_core;       // [n_contigs] -> core id or -1
    std::vector<float> node_weight;      // [n_nodes] length-based node mass
    std::vector<std::vector<GraphEdge>> adj;
};

// Optional external links (e.g. BAM PE links), indexed by original contig id
struct ExternalLink {
    int32_t u;
    int32_t v;
    float llr_bonus;
    int32_t count;
};

__attribute__((target_clones("default", "avx2")))
inline float sq_l2_dist(const float* __restrict__ a, const float* __restrict__ b, int d) {
    float s = 0.0f;
    for (int i = 0; i < d; ++i) {
        float diff = a[i] - b[i];
        s += diff * diff;
    }
    return s;
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

struct RPTreeLeaves {
    std::vector<int32_t> order;       // permutation of [0..N-1]
    std::vector<int32_t> leaf_start;  // per leaf
    std::vector<int32_t> leaf_end;
    std::vector<int32_t> node_to_leaf;  // [N] -> leaf id
};

inline RPTreeLeaves build_rp_tree(const float* Z, int N, int D, int leaf_max, uint64_t seed) {
    RPTreeLeaves tree;
    tree.order.resize(N);
    std::iota(tree.order.begin(), tree.order.end(), 0);
    tree.node_to_leaf.assign(N, 0);

    struct Task {
        int l, r;
        uint64_t rng;
    };
    std::vector<Task> stack;
    stack.reserve(N / std::max(leaf_max / 2, 1) + 64);
    stack.push_back({0, N, seed});

    std::vector<float> dir(D);
    std::vector<std::pair<float, int32_t>> proj;

    while (!stack.empty()) {
        Task t = stack.back();
        stack.pop_back();
        int len = t.r - t.l;
        if (len <= leaf_max) {
            int lid = (int)tree.leaf_start.size();
            tree.leaf_start.push_back(t.l);
            tree.leaf_end.push_back(t.r);
            for (int i = t.l; i < t.r; ++i) tree.node_to_leaf[tree.order[i]] = lid;
            continue;
        }
        uint64_t r1 = splitmix64(t.rng ^ (uint64_t)t.l * 1315423911ULL);
        uint64_t r2 = splitmix64(r1);
        int ia = t.l + (int)(r1 % (uint64_t)len);
        int ib = t.l + (int)(r2 % (uint64_t)len);
        if (ia == ib) ib = t.l + ((ia - t.l + 1) % len);
        const float* za = &Z[(size_t)tree.order[ia] * D];
        const float* zb = &Z[(size_t)tree.order[ib] * D];
        float norm2 = 0.0f;
        for (int k = 0; k < D; ++k) {
            dir[k] = za[k] - zb[k];
            norm2 += dir[k] * dir[k];
        }
        if (norm2 < 1e-12f) {
            // Try a deterministic coordinate split if two sampled points coincide
            for (int k = 0; k < D; ++k) {
                uint64_t rk = splitmix64(r2 + (uint64_t)k);
                dir[k] = ((rk & 1) ? 1.0f : -1.0f);
            }
        }
        proj.resize(len);
        for (int i = 0; i < len; ++i) {
            int id = tree.order[t.l + i];
            const float* z = &Z[(size_t)id * D];
            float dp = 0.0f;
            for (int k = 0; k < D; ++k) dp += z[k] * dir[k];
            proj[i] = {dp, id};
        }
        int mid = len / 2;
        std::nth_element(proj.begin(), proj.begin() + mid, proj.end(),
                         [](const auto& x, const auto& y) { return x.first < y.first; });
        for (int i = 0; i < len; ++i) tree.order[t.l + i] = proj[i].second;

        stack.push_back({t.l + mid, t.r, splitmix64(r2 + 1)});
        stack.push_back({t.l, t.l + mid, splitmix64(r2 + 2)});
    }
    return tree;
}

inline SparseGraph build_core_graph(const ContigData& cd, const BinningModel& model,
                                    const std::vector<ExternalLink>& ext_links) {
    SparseGraph G;
    G.orig_to_core.assign(model.n_contigs, -1);
    for (int i = 0; i < model.n_contigs; ++i) {
        if (cd.lengths[i] >= model.core_min_len && cd.k4_row[i] >= 0) {
            G.orig_to_core[i] = (int)G.core_to_orig.size();
            G.core_to_orig.push_back(i);
        }
    }
    if (G.core_to_orig.empty()) {
        for (int i = 0; i < model.n_contigs; ++i) {
            if (cd.k4_row[i] >= 0) {
                G.orig_to_core[i] = (int)G.core_to_orig.size();
                G.core_to_orig.push_back(i);
            }
        }
    }

    const int N = (int)G.core_to_orig.size();
    G.n_nodes = N;
    G.node_weight.resize(N);
    G.adj.resize(N);
    if (N == 0) return G;

    for (int ci = 0; ci < N; ++ci) {
        uint32_t L = cd.lengths[G.core_to_orig[ci]];
        G.node_weight[ci] = std::sqrt(std::min((float)L, 100000.0f) / 4000.0f);
    }

    // Index external links between core contigs
    std::vector<std::vector<std::pair<int32_t, float>>> ext_adj(N);
    for (const auto& el : ext_links) {
        if (el.u < 0 || el.u >= model.n_contigs || el.v < 0 || el.v >= model.n_contigs) continue;
        int cu = G.orig_to_core[el.u];
        int cv = G.orig_to_core[el.v];
        if (cu >= 0 && cv >= 0 && cu != cv) {
            ext_adj[cu].push_back({cv, el.llr_bonus});
            ext_adj[cv].push_back({cu, el.llr_bonus});
        }
    }
    for (int i = 0; i < N; ++i) {
        if (ext_adj[i].size() > 1) {
            std::sort(ext_adj[i].begin(), ext_adj[i].end());
        }
    }
    auto find_ext_bonus = [&](int cu, int cv) -> float {
        const auto& v = ext_adj[cu];
        if (v.empty()) return 0.0f;
        auto it = std::lower_bound(v.begin(), v.end(), std::make_pair(cv, -1e9f),
                                   [](const auto& a, const auto& b) { return a.first < b.first; });
        if (it != v.end() && it->first == cv) return it->second;
        return 0.0f;
    };

    // Edge acceptance threshold based on prior log-odds
    int active_s = 0;
    for (int s = 0; s < model.n_samples; ++s) {
        if (!model.bg_kde[s].degenerate) ++active_s;
    }
    const float beta_edge = (active_s <= 1) ? (0.50f * model.beta_prior) : (0.65f * model.beta_prior);
    const float comp_veto = (active_s <= 1) ? -8.0f : -12.0f;
    const float cov_veto = (active_s <= 1) ? -8.0f : -12.0f;
    const int K_KEEP = 64;
    const int K_NEG = 32;
    const float REP_SCALE = 0.75f;

    // Returns +1 for positive attraction edge, -1 for negative repulsion edge, 0 for neutral/ignore
    auto eval_signed_edge = [&](int cu, int cv, float& out_w, float& out_llr) -> int {
        int oi = G.core_to_orig[cu];
        int oj = G.core_to_orig[cv];
        PairScore ps = model.score_pair(oi, oj);
        float ext_b = find_ext_bonus(cu, cv);

        float c_veto = (ext_b > 2.0f) ? (comp_veto - 6.0f) : comp_veto;
        float v_veto = (ext_b > 2.0f) ? (cov_veto - 6.0f) : cov_veto;
        float total = ps.llr_total + ext_b;
        out_llr = total;

        if (ps.llr_comp >= c_veto && ps.llr_cov >= v_veto && total > beta_edge) {
            float diff = total - beta_edge;
            float prob = 1.0f / (1.0f + std::exp(-std::clamp(diff, -20.0f, 20.0f)));
            out_w = prob * G.node_weight[cu] * G.node_weight[cv];
            return 1;
        }

        // Negative repulsion edge ONLY on clear statistical contradiction against same-genome
        // In multi-sample mode, avoid composition-only repulsion when multi-sample coverage strongly agrees
        // (protects isochore-rich eukaryotes and genomic islands like cagPAI / pMJ100!).
        if (ext_b >= 3.0f) return 0;
        if (active_s >= 2 && ps.llr_cov > 4.0f && ps.llr_comp > -22.0f) return 0;
        float worst = std::min({total - beta_edge, ps.llr_comp, ps.llr_cov});
        if (worst < -5.5f && (total < beta_edge - 1.5f || ps.llr_cov < -10.0f || (active_s <= 1 && ps.llr_comp < -10.0f))) {
            float rep_p = 1.0f / (1.0f + std::exp(-std::clamp((-worst - 5.5f) * 0.45f, -20.0f, 20.0f)));
            out_w = -REP_SCALE * rep_p * G.node_weight[cu] * G.node_weight[cv];
            return -1;
        }
        return 0;
    };

    if (N <= 5000) {
        // Exact all-pairs for small/medium datasets: keep top K_KEEP positive + K_NEG closest-borderline negative edges
        #pragma omp parallel for schedule(dynamic, 16)
        for (int cu = 0; cu < N; ++cu) {
            std::vector<GraphEdge> pos_cands;
            std::vector<GraphEdge> neg_cands;
            pos_cands.reserve(64);
            neg_cands.reserve(64);
            for (int cv = 0; cv < N; ++cv) {
                if (cu == cv) continue;
                float w = 0.0f, llr = 0.0f;
                int sgn = eval_signed_edge(cu, cv, w, llr);
                if (sgn > 0) {
                    pos_cands.push_back({cv, w, llr});
                } else if (sgn < 0) {
                    neg_cands.push_back({cv, w, llr});
                }
            }
            if ((int)pos_cands.size() > K_KEEP) {
                std::partial_sort(pos_cands.begin(), pos_cands.begin() + K_KEEP, pos_cands.end(),
                                  [](const GraphEdge& a, const GraphEdge& b) { return a.llr > b.llr; });
                pos_cands.resize(K_KEEP);
            }
            // Keep the K_NEG highest-LLR (i.e. closest / most dangerous borderline!) negative peers
            if ((int)neg_cands.size() > K_NEG) {
                std::partial_sort(neg_cands.begin(), neg_cands.begin() + K_NEG, neg_cands.end(),
                                  [](const GraphEdge& a, const GraphEdge& b) { return a.llr > b.llr; });
                neg_cands.resize(K_NEG);
            }
            pos_cands.insert(pos_cands.end(), neg_cands.begin(), neg_cands.end());
            G.adj[cu] = std::move(pos_cands);
        }
    } else {
        // Scalable multi-view RP-Trees + 2-round NN-Descent for large datasets (up to 1M+ contigs)
        const int Dc = model.ann_comp_dim;
        const int S = model.n_samples;
        const int D = Dc + S;

        std::vector<float> comp_scales(Dc);
        double comp_var_sum = 0.0;
        for (int k = 0; k < Dc; ++k) {
            float lk = model.lam[k];
            // Weight by signal-to-noise sqrt(lam / (lam + 1))
            comp_scales[k] = std::sqrt(lk / (lk + 1.0f));
            comp_var_sum += (double)(lk + 0.5f) * comp_scales[k] * comp_scales[k];
        }
        float comp_norm = 1.0f / (float)std::sqrt(std::max(comp_var_sum, 1e-6));
        for (int k = 0; k < Dc; ++k) comp_scales[k] *= comp_norm;

        float cov_base_w = (active_s <= 1) ? 0.45f : (1.15f / std::sqrt((float)std::max(active_s, 1)));

        // View 1: balanced joint embedding
        std::vector<float> Z_joint((size_t)N * D);
        // View 2: coverage-heavy (when S>=2) or pure composition (when S<=1)
        std::vector<float> Z_alt((size_t)N * D);
        float alt_comp_mult = (active_s <= 1) ? 1.0f : 0.35f;
        float alt_cov_mult = (active_s <= 1) ? 0.0f : 1.60f;

        #pragma omp parallel for schedule(static)
        for (int ci = 0; ci < N; ++ci) {
            int oi = G.core_to_orig[ci];
            float* zj = &Z_joint[(size_t)ci * D];
            model.build_ann_vector(oi, zj, comp_scales, cov_base_w);
            float* za = &Z_alt[(size_t)ci * D];
            for (int k = 0; k < Dc; ++k) za[k] = zj[k] * alt_comp_mult;
            for (int s = 0; s < S; ++s) za[Dc + s] = zj[Dc + s] * alt_cov_mult;
        }

        const int T_JOINT = 10;
        const int T_ALT = 6;
        const int T_TOT = T_JOINT + T_ALT;
        const int LEAF_MAX = 64;
        std::vector<RPTreeLeaves> trees(T_TOT);

        #pragma omp parallel for schedule(dynamic, 1)
        for (int t = 0; t < T_TOT; ++t) {
            const float* Zsrc = (t < T_JOINT) ? Z_joint.data() : Z_alt.data();
            trees[t] = build_rp_tree(Zsrc, N, D, LEAF_MAX, 0x123456789ABCDEFULL ^ (uint64_t)(t + 1) * 0x9E3779B97F4A7C15ULL);
        }

        // Initial candidate KNN from union of RP-tree leaves
        const int K_NN = 48;
        std::vector<std::vector<std::pair<float, int32_t>>> knn(N);
        int nthreads = omp_get_max_threads();
        std::vector<std::vector<uint32_t>> seen_buf(nthreads, std::vector<uint32_t>(N, 0));
        std::vector<uint32_t> epoch_buf(nthreads, 1);

        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& seen = seen_buf[tid];
            uint32_t& ep = epoch_buf[tid];
            std::vector<std::pair<float, int32_t>> cands;
            cands.reserve(1024);

            #pragma omp for schedule(dynamic, 64)
            for (int ci = 0; ci < N; ++ci) {
                ++ep;
                if (ep == 0) {
                    std::fill(seen.begin(), seen.end(), 0);
                    ep = 1;
                }
                seen[ci] = ep;
                cands.clear();
                const float* zi = &Z_joint[(size_t)ci * D];

                for (int t = 0; t < T_TOT; ++t) {
                    int lid = trees[t].node_to_leaf[ci];
                    int s = trees[t].leaf_start[lid];
                    int e = trees[t].leaf_end[lid];
                    for (int p = s; p < e; ++p) {
                        int cj = trees[t].order[p];
                        if (seen[cj] == ep) continue;
                        seen[cj] = ep;
                        float d2 = sq_l2_dist(zi, &Z_joint[(size_t)cj * D], D);
                        cands.push_back({d2, cj});
                    }
                }
                if ((int)cands.size() > K_NN) {
                    std::partial_sort(cands.begin(), cands.begin() + K_NN, cands.end(),
                                      [](const auto& a, const auto& b) { return a.first < b.first; });
                    cands.resize(K_NN);
                } else {
                    std::sort(cands.begin(), cands.end());
                }
                knn[ci] = cands;
            }
        }
        trees.clear();
        trees.shrink_to_fit();

        // 2 iterations of NN-Descent refinement
        const int MAX_REV = 24;
        for (int iter = 0; iter < 2; ++iter) {
            std::vector<std::vector<int32_t>> rev(N);
            for (int ci = 0; ci < N; ++ci) {
                for (const auto& p : knn[ci]) {
                    if ((int)rev[p.second].size() < MAX_REV) {
                        rev[p.second].push_back(ci);
                    }
                }
            }
            std::vector<std::vector<std::pair<float, int32_t>>> next_knn(N);

            #pragma omp parallel
            {
                int tid = omp_get_thread_num();
                auto& seen = seen_buf[tid];
                uint32_t& ep = epoch_buf[tid];
                std::vector<std::pair<float, int32_t>> cands;
                cands.reserve(512);

                #pragma omp for schedule(dynamic, 64)
                for (int ci = 0; ci < N; ++ci) {
                    ++ep;
                    if (ep == 0) {
                        std::fill(seen.begin(), seen.end(), 0);
                        ep = 1;
                    }
                    seen[ci] = ep;
                    cands.clear();
                    const float* zi = &Z_joint[(size_t)ci * D];

                    auto try_add = [&](int cj) {
                        if (seen[cj] == ep) return;
                        seen[cj] = ep;
                        float d2 = sq_l2_dist(zi, &Z_joint[(size_t)cj * D], D);
                        cands.push_back({d2, cj});
                    };

                    // Keep current neighbors
                    for (const auto& p : knn[ci]) {
                        seen[p.second] = ep;
                        cands.push_back(p);
                    }
                    // Explore neighbors of top-20 forward neighbors and reverse neighbors
                    int f_lim = std::min((int)knn[ci].size(), 20);
                    for (int a = 0; a < f_lim; ++a) {
                        int nb = knn[ci][a].second;
                        int nb_lim = std::min((int)knn[nb].size(), 16);
                        for (int b = 0; b < nb_lim; ++b) try_add(knn[nb][b].second);
                    }
                    for (int nb : rev[ci]) {
                        try_add(nb);
                        int nb_lim = std::min((int)knn[nb].size(), 12);
                        for (int b = 0; b < nb_lim; ++b) try_add(knn[nb][b].second);
                    }
                    if ((int)cands.size() > K_KEEP) {
                        std::partial_sort(cands.begin(), cands.begin() + K_KEEP, cands.end(),
                                          [](const auto& a, const auto& b) { return a.first < b.first; });
                        cands.resize(K_KEEP);
                    } else {
                        std::sort(cands.begin(), cands.end());
                    }
                    next_knn[ci] = cands;
                }
            }
            knn.swap(next_knn);
        }

        // Exact signed Bayesian LLR scoring of ANN candidates + external PE links
        #pragma omp parallel
        {
            int tid = omp_get_thread_num();
            auto& seen = seen_buf[tid];
            uint32_t& ep = epoch_buf[tid];
            #pragma omp for schedule(dynamic, 64)
            for (int cu = 0; cu < N; ++cu) {
                ++ep;
                if (ep == 0) {
                    std::fill(seen.begin(), seen.end(), 0);
                    ep = 1;
                }
                seen[cu] = ep;
                std::vector<GraphEdge> edges;
                edges.reserve(K_KEEP + K_NEG);
                int neg_added = 0;

                auto test_peer = [&](int cv) {
                    if (seen[cv] == ep) return;
                    seen[cv] = ep;
                    float w = 0.0f, llr = 0.0f;
                    int sgn = eval_signed_edge(cu, cv, w, llr);
                    if (sgn > 0) {
                        edges.push_back({cv, w, llr});
                    } else if (sgn < 0 && neg_added < K_NEG) {
                        edges.push_back({cv, w, llr});
                        ++neg_added;
                    }
                };
                for (const auto& p : knn[cu]) test_peer(p.second);
                for (const auto& p : ext_adj[cu]) test_peer(p.first);
                G.adj[cu] = std::move(edges);
            }
        }
    }

    // Symmetrize signed graph: keep edge with largest |weight| (since score_pair is symmetric, u->v and v->u match)
    std::vector<std::vector<GraphEdge>> sym_adj(N);
    for (int u = 0; u < N; ++u) {
        for (const auto& e : G.adj[u]) {
            sym_adj[u].push_back(e);
            sym_adj[e.to].push_back({u, e.weight, e.llr});
        }
    }
    #pragma omp parallel for schedule(dynamic, 64)
    for (int u = 0; u < N; ++u) {
        auto& vec = sym_adj[u];
        if (vec.empty()) continue;
        std::sort(vec.begin(), vec.end(), [](const GraphEdge& a, const GraphEdge& b) {
            return a.to < b.to;
        });
        size_t out = 0;
        for (size_t i = 0; i < vec.size(); ++i) {
            if (out == 0 || vec[i].to != vec[out - 1].to) {
                vec[out++] = vec[i];
            } else if (std::abs(vec[i].weight) > std::abs(vec[out - 1].weight)) {
                vec[out - 1] = vec[i];
            }
        }
        vec.resize(out);
    }
    G.adj.swap(sym_adj);
    return G;
}

}  // namespace kb
