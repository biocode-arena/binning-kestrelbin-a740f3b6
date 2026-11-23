#pragma once

#include "ann.hpp"
#include "linalg.hpp"
#include "model.hpp"

#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kb {

// ============================================================================
// Phase A: Fast Length-Weighted Constant Potts Model (CPM) Leiden Clustering
// ============================================================================
struct LeidenGraph {
    int n = 0;
    std::vector<double> mass;
    std::vector<std::vector<std::pair<int, double>>> adj;
};

inline void leiden_local_move(const LeidenGraph& g, double gamma,
                              std::vector<int>& comm, std::vector<double>& comm_mass,
                              std::vector<int>& order) {
    const int n = g.n;
    std::vector<int> in_queue(n, 1);
    std::vector<int> q = order;
    size_t head = 0;

    std::vector<int> touched;
    std::vector<double> comm_w(n, 0.0);
    std::vector<int> comm_stamp(n, 0);
    int stamp = 1;

    std::vector<int> comm_count(n, 0);
    for (int i = 0; i < n; ++i) comm_count[comm[i]]++;
    int empty_hint = 0;

    auto find_empty = [&]() -> int {
        while (empty_hint < n && comm_count[empty_hint] > 0) ++empty_hint;
        if (empty_hint < n) return empty_hint;
        for (int c = 0; c < n; ++c) {
            if (comm_count[c] == 0) {
                empty_hint = c;
                return c;
            }
        }
        return -1;
    };

    const size_t MAX_VISITS = (size_t)n * 24 + 10000;
    size_t visits = 0;

    while (head < q.size() && visits < MAX_VISITS) {
        int u = q[head++];
        in_queue[u] = 0;
        ++visits;

        int cur_c = comm[u];
        double mu = g.mass[u];

        comm_mass[cur_c] -= mu;
        comm_count[cur_c]--;

        ++stamp;
        if (stamp == 0) {
            std::fill(comm_stamp.begin(), comm_stamp.end(), 0);
            stamp = 1;
        }
        touched.clear();

        comm_stamp[cur_c] = stamp;
        comm_w[cur_c] = 0.0;
        touched.push_back(cur_c);

        for (const auto& e : g.adj[u]) {
            int c = comm[e.first];
            if (comm_stamp[c] != stamp) {
                comm_stamp[c] = stamp;
                comm_w[c] = e.second;
                touched.push_back(c);
            } else {
                comm_w[c] += e.second;
            }
        }

        int best_c = -1;
        double best_gain = 0.0;
        if (comm_count[cur_c] == 0) {
            best_c = cur_c;
            best_gain = 0.0;
        }

        for (int c : touched) {
            if (comm_count[c] == 0) continue;
            double gain = comm_w[c] - gamma * mu * comm_mass[c];
            if (gain > best_gain + 1e-12) {
                best_gain = gain;
                best_c = c;
            }
        }
        if (best_c == -1) {
            best_c = find_empty();
            if (best_c == -1) best_c = cur_c;
        }

        comm[u] = best_c;
        comm_mass[best_c] += mu;
        comm_count[best_c]++;
        if (comm_count[cur_c] == 0 && cur_c < empty_hint) {
            empty_hint = cur_c;
        }

        if (best_c != cur_c) {
            for (const auto& e : g.adj[u]) {
                int v = e.first;
                bool should_check = (e.second > 0.0) ? (comm[v] != best_c) : (comm[v] == best_c);
                if (should_check && !in_queue[v]) {
                    in_queue[v] = 1;
                    q.push_back(v);
                }
            }
        }
    }
}

inline std::vector<int> leiden_refine(const LeidenGraph& g, double gamma,
                                      const std::vector<int>& comm) {
    const int n = g.n;
    int max_c = 0;
    for (int c : comm) max_c = std::max(max_c, c);
    std::vector<std::vector<int>> members(max_c + 1);
    for (int i = 0; i < n; ++i) members[comm[i]].push_back(i);

    std::vector<int> sub(n);
    std::iota(sub.begin(), sub.end(), 0);
    std::vector<double> sub_mass = g.mass;
    std::vector<int> sub_size(n, 1);

    std::vector<double> w_to_sub(n, 0.0);
    std::vector<int> stamp_arr(n, 0);
    int stamp = 1;
    std::vector<int> touched;

    for (auto& nodes : members) {
        if (nodes.size() <= 1) continue;
        double tot_m = 0.0;
        for (int u : nodes) tot_m += g.mass[u];

        std::vector<double> deg_in(nodes.size(), 0.0);
        for (size_t idx = 0; idx < nodes.size(); ++idx) {
            int u = nodes[idx];
            int cu = comm[u];
            double s = 0.0;
            for (const auto& e : g.adj[u]) {
                if (comm[e.first] == cu) s += e.second;
            }
            deg_in[idx] = s;
        }

        std::vector<size_t> ord(nodes.size());
        std::iota(ord.begin(), ord.end(), 0);
        std::sort(ord.begin(), ord.end(), [&](size_t a, size_t b) {
            return g.mass[nodes[a]] > g.mass[nodes[b]];
        });

        for (size_t idx : ord) {
            int u = nodes[idx];
            if (sub_size[sub[u]] != 1) continue;
            if (deg_in[idx] < gamma * g.mass[u] * (tot_m - g.mass[u]) * 0.5) continue;

            int cu = comm[u];
            ++stamp;
            if (stamp == 0) {
                std::fill(stamp_arr.begin(), stamp_arr.end(), 0);
                stamp = 1;
            }
            touched.clear();
            for (const auto& e : g.adj[u]) {
                int v = e.first;
                if (comm[v] != cu) continue;
                int sv = sub[v];
                if (sv == sub[u]) continue;
                if (stamp_arr[sv] != stamp) {
                    stamp_arr[sv] = stamp;
                    w_to_sub[sv] = e.second;
                    touched.push_back(sv);
                } else {
                    w_to_sub[sv] += e.second;
                }
            }
            int best_s = -1;
            double best_gain = 0.0;
            for (int sv : touched) {
                double gain = w_to_sub[sv] - gamma * g.mass[u] * sub_mass[sv];
                if (gain > best_gain + 1e-12) {
                    best_gain = gain;
                    best_s = sv;
                }
            }
            if (best_s != -1) {
                int old_s = sub[u];
                sub_mass[old_s] -= g.mass[u];
                sub_size[old_s]--;
                sub[u] = best_s;
                sub_mass[best_s] += g.mass[u];
                sub_size[best_s]++;
            }
        }
    }

    std::vector<int> remap(n, -1);
    int next_id = 0;
    for (int i = 0; i < n; ++i) {
        int s = sub[i];
        if (remap[s] == -1) remap[s] = next_id++;
        sub[i] = remap[s];
    }
    return sub;
}

inline std::vector<int> run_cpm_leiden(const SparseGraph& sg, double gamma) {
    const int N = sg.n_nodes;
    if (N == 0) return {};

    LeidenGraph cur;
    cur.n = N;
    cur.mass.resize(N);
    cur.adj.resize(N);
    for (int i = 0; i < N; ++i) {
        cur.mass[i] = (double)sg.node_weight[i];
        cur.adj[i].reserve(sg.adj[i].size());
        for (const auto& e : sg.adj[i]) {
            cur.adj[i].push_back({e.to, (double)e.weight});
        }
    }

    std::vector<int> orig_to_cur(N);
    std::iota(orig_to_cur.begin(), orig_to_cur.end(), 0);

    for (int level = 0; level < 12; ++level) {
        const int n = cur.n;
        std::vector<int> comm(n);
        std::iota(comm.begin(), comm.end(), 0);
        std::vector<double> comm_mass = cur.mass;

        std::vector<int> order(n);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            if (cur.mass[a] != cur.mass[b]) return cur.mass[a] > cur.mass[b];
            return a < b;
        });

        leiden_local_move(cur, gamma, comm, comm_mass, order);

        std::vector<int> remap(n, -1);
        int n_comm = 0;
        for (int i = 0; i < n; ++i) {
            if (remap[comm[i]] == -1) remap[comm[i]] = n_comm++;
            comm[i] = remap[comm[i]];
        }

        if (n_comm == n) break;

        std::vector<int> sub = leiden_refine(cur, gamma, comm);
        int n_sub = 0;
        for (int s : sub) n_sub = std::max(n_sub, s + 1);

        for (int i = 0; i < N; ++i) {
            orig_to_cur[i] = sub[orig_to_cur[i]];
        }

        if (n_sub == n) break;

        LeidenGraph next;
        next.n = n_sub;
        next.mass.assign(n_sub, 0.0);
        next.adj.resize(n_sub);
        for (int i = 0; i < n; ++i) {
            next.mass[sub[i]] += cur.mass[i];
        }

        std::vector<std::vector<std::pair<int, double>>> raw_edges(n_sub);
        for (int u = 0; u < n; ++u) {
            int su = sub[u];
            for (const auto& e : cur.adj[u]) {
                int sv = sub[e.first];
                if (su != sv) raw_edges[su].push_back({sv, e.second});
            }
        }
        for (int s = 0; s < n_sub; ++s) {
            auto& vec = raw_edges[s];
            if (vec.empty()) continue;
            std::sort(vec.begin(), vec.end(), [](const auto& a, const auto& b) {
                return a.first < b.first;
            });
            for (const auto& p : vec) {
                if (!next.adj[s].empty() && next.adj[s].back().first == p.first) {
                    next.adj[s].back().second += p.second;
                } else {
                    next.adj[s].push_back(p);
                }
            }
        }

        cur = std::move(next);
    }

    // Polish boundary nodes on the original graph
    {
        std::vector<int> remap(N, -1);
        int next_id = 0;
        for (int i = 0; i < N; ++i) {
            if (remap[orig_to_cur[i]] == -1) remap[orig_to_cur[i]] = next_id++;
            orig_to_cur[i] = remap[orig_to_cur[i]];
        }
        LeidenGraph full;
        full.n = N;
        full.mass.resize(N);
        full.adj.resize(N);
        std::vector<double> cm(N, 0.0);
        for (int i = 0; i < N; ++i) {
            full.mass[i] = (double)sg.node_weight[i];
            cm[orig_to_cur[i]] += full.mass[i];
            full.adj[i].reserve(sg.adj[i].size());
            for (const auto& e : sg.adj[i]) full.adj[i].push_back({e.to, (double)e.weight});
        }
        std::vector<int> order(N);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) {
            return full.mass[a] > full.mass[b];
        });
        leiden_local_move(full, gamma, orig_to_cur, cm, order);

        std::fill(remap.begin(), remap.end(), -1);
        next_id = 0;
        for (int i = 0; i < N; ++i) {
            if (remap[orig_to_cur[i]] == -1) remap[orig_to_cur[i]] = next_id++;
            orig_to_cur[i] = remap[orig_to_cur[i]];
        }
    }
    return orig_to_cur;
}

// ============================================================================
// Cluster Summary Statistics for Phases B, C, D
// ============================================================================
struct ClusterStats {
    bool active = false;
    std::vector<int32_t> members;  // original contig ids
    uint64_t total_bp = 0;
    double n_eff = 1.0;
    uint64_t k4_sum[N_K4];
    float gc_norm_res[N_K4];       // 0th-order GC-normalized Hellinger residual (isochore-invariant signature!)
    float gc_frac = 0.5f;
    std::vector<float> U;          // [plda_dim]
    float tau_eff = 1.0f;          // for contig-vs-cluster recruitment
    float tau_merge = 1.0f;        // for cluster-vs-cluster merging (preserves biological floor!)
    float comp_disp = 1.0f;        // empirical internal composition dispersion
    float depth_mad = 0.0f;        // empirical internal depth dispersion
    std::vector<float> Y;          // [n_samples] robust length-weighted median log-depth
    std::vector<float> sig2;       // [n_samples] cluster-level log-depth variance
    std::vector<float> sig2_point; // [n_samples] centroid uncertainty for recruitment
};

inline void recompute_cluster_stats(ClusterStats& cs, const ContigData& cd, const BinningModel& model) {
    const int K = model.plda_dim;
    const int S = model.n_samples;
    cs.total_bp = 0;
    std::fill(std::begin(cs.k4_sum), std::end(cs.k4_sum), uint64_t(0));

    double sum_w = 0.0, sum_w2 = 0.0;
    for (int id : cs.members) {
        uint32_t L = cd.lengths[id];
        cs.total_bp += L;
        double w = (double)std::min<uint32_t>(L, 50000u);
        sum_w += w;
        sum_w2 += w * w;
        int32_t row = cd.k4_row[id];
        if (row >= 0) {
            const uint32_t* cnt = &cd.k4_counts[(size_t)row * N_K4];
            for (int k = 0; k < N_K4; ++k) cs.k4_sum[k] += cnt[k];
        }
    }
    cs.n_eff = (sum_w2 > 0.0) ? std::max(1.0, (sum_w * sum_w) / sum_w2) : 1.0;

    cs.U.assign(K, 0.0f);
    model.project_k4_u64(cs.k4_sum, cs.U.data());
    counts_to_gc_norm_residual(cs.k4_sum, cs.gc_norm_res, cs.gc_frac);

    float base_tau = (float)(model.c0 / std::pow(cs.n_eff, 0.35) + model.c1 / (double)std::max<uint64_t>(cs.total_bp, 500ULL));
    cs.comp_disp = 1.0f;
    if (cs.members.size() >= 6) {
        std::vector<float> ratios;
        ratios.reserve(cs.members.size());
        for (int id : cs.members) {
            if (cd.k4_row[id] < 0) continue;
            const float* ui = &model.U[(size_t)id * K];
            float d2 = 0.0f;
            for (int k = 0; k < K; ++k) {
                float diff = ui[k] - cs.U[k];
                d2 += diff * diff;
            }
            float expected = (float)K * model.tau[id];
            if (expected > 1e-6f) ratios.push_back(d2 / expected);
        }
        if (ratios.size() >= 5) {
            size_t mid = ratios.size() / 2;
            std::nth_element(ratios.begin(), ratios.begin() + mid, ratios.end());
            cs.comp_disp = std::clamp(ratios[mid], 0.90f, 3.0f);
        }
    }
    cs.tau_eff = base_tau * cs.comp_disp;
    // Do NOT collapse biological floor c0 to near-zero when comparing two large sub-clusters of a genome!
    float floor_merge = (float)(0.35 * model.c0) + (float)(model.c1 / (double)std::max<uint64_t>(cs.total_bp, 500ULL));
    cs.tau_merge = std::max(base_tau, floor_merge) * cs.comp_disp;

    cs.Y.assign(S, 0.0f);
    cs.sig2.assign(S, 0.01f);
    cs.sig2_point.assign(S, 0.01f);
    cs.depth_mad = 0.0f;

    std::vector<std::pair<double, double>> vw;
    vw.reserve(cs.members.size());
    double max_mad = 0.0;

    for (int s = 0; s < S; ++s) {
        vw.clear();
        double inv_samp_sum = 0.0;
        for (int id : cs.members) {
            double y = model.Y[(size_t)id * S + s];
            double w = (double)std::min<uint32_t>(cd.lengths[id], 50000u);
            vw.push_back({y, w});
            inv_samp_sum += 1.0 / (double)model.sig2[(size_t)id * S + s];
        }
        double med_y = weighted_median(vw);
        cs.Y[s] = (float)med_y;

        double emp_var = 0.0;
        if (cs.members.size() >= 5) {
            std::vector<std::pair<double, double>> devs;
            devs.reserve(cs.members.size());
            for (const auto& p : vw) devs.push_back({std::abs(p.first - med_y), p.second});
            double mad = weighted_median(devs) * 1.4826;
            emp_var = mad * mad;
            if (!model.bg_kde[s].degenerate && mad > max_mad) max_mad = mad;
        }

        double d_est = std::max(0.0, std::exp(med_y) - (double)D0_SHIFT);
        double frac = d_est / (d_est + (double)D0_SHIFT);
        double sys_var = (double)(model.kappa[s] * model.kappa[s]) * frac * frac;
        double se_samp = (inv_samp_sum > 0.0) ? (1.0 / inv_samp_sum) : 0.05;

        // Cluster-vs-cluster depth variance: keep realistic oriC/ter & GC-bias floor (0.008 => ~9% std)
        double c_var = std::max({se_samp, sys_var / std::pow(cs.n_eff, 0.35), emp_var / std::sqrt(cs.n_eff), 0.008});
        cs.sig2[s] = (float)std::min(c_var, 0.25);
        cs.sig2_point[s] = (float)std::min(std::max(se_samp, 0.35 * emp_var / std::sqrt(cs.n_eff)), 0.15);
    }
    cs.depth_mad = (float)max_mad;
}

// ============================================================================
// Phase B: Conductance-Aware Aggregate Cluster-Level Bayesian Merging
// ============================================================================
inline void merge_clusters_bayesian(std::vector<ClusterStats>& clusters,
                                    const ContigData& cd,
                                    const BinningModel& model,
                                    const SparseGraph& sg,
                                    const std::vector<ExternalLink>& ext_links) {
    const int M = (int)clusters.size();
    if (M <= 1) return;

    int active_s = 0;
    for (int s = 0; s < model.n_samples; ++s) {
        if (!model.bg_kde[s].degenerate) ++active_s;
    }

    std::vector<int> contig_to_cl(model.n_contigs, -1);
    for (int c = 0; c < M; ++c) {
        if (!clusters[c].active) continue;
        for (int id : clusters[c].members) contig_to_cl[id] = c;
    }

    auto pair_key = [](int a, int b) -> uint64_t {
        if (a > b) std::swap(a, b);
        return ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    };

    // Aggregate exact positive degree, positive cross-edges, and negative repulsion edges from sg!
    std::vector<double> cl_pos_deg(M, 0.0);
    std::unordered_map<uint64_t, double> cl_pos_edge;
    std::unordered_map<uint64_t, double> cl_neg_edge;
    cl_pos_edge.reserve((size_t)M * 10 + 64);
    cl_neg_edge.reserve((size_t)M * 10 + 64);
    for (int cu = 0; cu < sg.n_nodes; ++cu) {
        int ca = contig_to_cl[sg.core_to_orig[cu]];
        if (ca < 0) continue;
        for (const auto& e : sg.adj[cu]) {
            int cb = contig_to_cl[sg.core_to_orig[e.to]];
            if (e.weight > 0.0f) {
                cl_pos_deg[ca] += (double)e.weight;
                if (cb >= 0 && ca < cb) cl_pos_edge[pair_key(ca, cb)] += (double)e.weight;
            } else if (e.weight < 0.0f) {
                if (cb >= 0 && ca < cb) cl_neg_edge[pair_key(ca, cb)] += (double)(-e.weight);
            }
        }
    }

    // Aggregate BAM PE links between clusters
    std::unordered_map<uint64_t, int> cl_pe_links;
    cl_pe_links.reserve(ext_links.size() * 2 + 16);
    for (const auto& el : ext_links) {
        int ca = (el.u >= 0 && el.u < model.n_contigs) ? contig_to_cl[el.u] : -1;
        int cb = (el.v >= 0 && el.v < model.n_contigs) ? contig_to_cl[el.v] : -1;
        if (ca >= 0 && cb >= 0 && ca != cb) {
            cl_pe_links[pair_key(ca, cb)] += el.count;
        }
    }

    const float merge_thresh = (active_s <= 1) ? (0.75f * model.beta_prior + 0.5f)
                                               : (0.90f * model.beta_prior + 0.7f);
    const float comp_floor = (active_s <= 1) ? -2.5f : -4.0f;
    const float cov_floor = (active_s <= 1) ? -2.5f : -3.5f;

    auto score_cluster_pair = [&](int a, int b, float& out_score) -> bool {
        const auto& ca = clusters[a];
        const auto& cb = clusters[b];
        if (!ca.active || !cb.active) return false;

        float lc = model.comp_llr_vec(ca.U.data(), ca.tau_merge, cb.U.data(), cb.tau_merge);
        float lv = model.cov_llr_vec(ca.Y.data(), ca.sig2.data(), cb.Y.data(), cb.sig2.data());

        // Signed cross-cluster graph conductance & repulsion check
        double pos_e = 0.0, neg_e = 0.0;
        uint64_t pk = pair_key(a, b);
        auto itp_e = cl_pos_edge.find(pk);
        if (itp_e != cl_pos_edge.end()) pos_e = itp_e->second;
        auto itn_e = cl_neg_edge.find(pk);
        if (itn_e != cl_neg_edge.end()) neg_e = itn_e->second;

        double min_deg = std::min(cl_pos_deg[a], cl_pos_deg[b]);
        double phi = (min_deg > 1e-6) ? ((pos_e - neg_e) / min_deg) : 0.0;
        double neg_frac = (min_deg > 1e-6) ? (neg_e / min_deg) : 0.0;

        int pe = 0;
        auto itp = cl_pe_links.find(pk);
        if (itp != cl_pe_links.end()) pe = itp->second;
        float pe_bonus = (pe >= 2) ? std::min(6.0f, 1.8f * std::log1p((float)pe)) : 0.0f;

        // Per-sample max & mean depth z^2 check (protects against merging sibling strains with different depth!)
        float max_z2 = 0.0f;
        float sum_z2 = 0.0f;
        int cnt_s = 0;
        for (int s = 0; s < model.n_samples; ++s) {
            if (model.bg_kde[s].degenerate) continue;
            float diff = ca.Y[s] - cb.Y[s];
            float z2 = (diff * diff) / (ca.sig2[s] + cb.sig2[s]);
            if (z2 > max_z2) max_z2 = z2;
            sum_z2 += z2;
            ++cnt_s;
        }
        float mean_z2 = (cnt_s > 0) ? (sum_z2 / (float)cnt_s) : 0.0f;
        if (active_s >= 2 && max_z2 > 16.0f && pe < 6) return false;
        if (active_s == 1 && max_z2 > 14.0f && pe < 6) return false;

        // Multi-sample Isochore-Aware Eukaryote / Chromosome Merge Check:
        // Two isochores or chromosomes of the SAME eukaryote share identical multi-sample coverage
        // (max_z2 < 3.0, mean_z2 < 1.5) AND ultra-tight 0th-order GC-normalized 4-mer signature
        // (d_gcn < 0.045; distinct species are >= 0.09, even sibling strains are ~0.057).
        if (active_s >= 2 && lv > 1.5f && max_z2 < 3.0f && mean_z2 < 1.5f &&
            ca.total_bp >= 150000ULL && cb.total_bp >= 150000ULL &&
            std::abs(ca.gc_frac - cb.gc_frac) < 0.11f) {
            float d_gcn = std::sqrt(sq_l2_dist(ca.gc_norm_res, cb.gc_norm_res, N_K4));
            if (d_gcn < 0.045f) {
                float iso_score = soft_cap(lv, model.cov_cap) + (0.060f - d_gcn) * 140.0f + pe_bonus;
                if (iso_score > merge_thresh) {
                    out_score = iso_score;
                    return true;
                }
            }
        }

        // Strong negative repulsion wall between clusters -> block merge!
        if (neg_e > pos_e * 1.5 && neg_frac > 0.12 && pe < 6) return false;

        // Strong graph continuity (two halves of ONE continuous cloud cut by graph sparsity!)
        float cond_bonus = 0.0f;
        bool strong_cond = (phi >= 0.12 && pos_e > 2.0 * neg_e && lv > -1.5f && max_z2 < 9.0f);
        if (strong_cond) {
            cond_bonus = std::min(7.5f, (float)(20.0 * phi));
        }

        float cf = (pe >= 4 || strong_cond) ? (comp_floor - 5.0f) : comp_floor;
        float vf = (pe >= 4) ? (cov_floor - 3.0f) : cov_floor;
        if (lc < cf || lv < vf) return false;

        float total = soft_cap(lc, model.comp_cap) + soft_cap(lv, model.cov_cap) + pe_bonus + cond_bonus;
        if (total <= merge_thresh) return false;
        out_score = total;
        return true;
    };

    const int K = model.plda_dim;
    const int S = model.n_samples;
    const int Dc = std::min(K, 24);
    const int D = Dc + S;

    std::vector<float> c_scale(Dc);
    double vsum = 0.0;
    for (int k = 0; k < Dc; ++k) {
        c_scale[k] = std::sqrt(model.lam[k] / (model.lam[k] + 0.5f));
        vsum += (double)(model.lam[k] + 0.3f) * c_scale[k] * c_scale[k];
    }
    float cnorm = 1.0f / (float)std::sqrt(std::max(vsum, 1e-6));
    for (int k = 0; k < Dc; ++k) c_scale[k] *= cnorm;
    float cov_w = (active_s <= 1) ? 0.5f : (1.2f / std::sqrt((float)std::max(active_s, 1)));

    auto make_vec = [&](const ClusterStats& cs, float* out) {
        for (int k = 0; k < Dc; ++k) out[k] = cs.U[k] * c_scale[k];
        for (int s = 0; s < S; ++s) {
            if (model.bg_kde[s].degenerate) out[Dc + s] = 0.0f;
            else out[Dc + s] = ((cs.Y[s] - model.bg_kde[s].mean_y) / std::max(model.bg_kde[s].std_y, 0.1f)) * cov_w;
        }
    };

    std::vector<int> cand_cls;
    for (int c = 0; c < M; ++c) {
        if (!clusters[c].active) continue;
        // Include all substantial clusters (small singletons still enter via cl_pos_edge/cl_pe_links or Phase D)
        if (clusters[c].total_bp >= 25000ULL || clusters[c].members.size() >= 3 || M <= 4000) {
            cand_cls.push_back(c);
        }
    }
    const int Mc = (int)cand_cls.size();
    std::vector<float> Zc((size_t)Mc * D);
    for (int i = 0; i < Mc; ++i) make_vec(clusters[cand_cls[i]], &Zc[(size_t)i * D]);

    std::vector<int> version(M, 0);
    struct MergeCand {
        float score;
        int a, b;
        int va, vb;
        bool operator<(const MergeCand& o) const {
            if (score != o.score) return score < o.score;
            if (a != o.a) return a > o.a;
            return b > o.b;
        }
    };
    std::priority_queue<MergeCand> pq;

    const int K_CL = 20;
    std::vector<std::vector<MergeCand>> local_cands(Mc);
    if (Mc > 6000) {
        // Sub-quadratic RP-tree candidate search for massive cluster counts
        const int T_CL = 8;
        std::vector<RPTreeLeaves> c_trees(T_CL);
        #pragma omp parallel for schedule(dynamic, 1)
        for (int t = 0; t < T_CL; ++t) {
            c_trees[t] = build_rp_tree(Zc.data(), Mc, D, 48, 0xCAFEBABEULL ^ ((uint64_t)t * 0x9E3779B97F4A7C15ULL));
        }
        #pragma omp parallel for schedule(dynamic, 32)
        for (int i = 0; i < Mc; ++i) {
            int ci = cand_cls[i];
            std::vector<int> peers;
            peers.reserve(256);
            for (int t = 0; t < T_CL; ++t) {
                int lid = c_trees[t].node_to_leaf[i];
                for (int p = c_trees[t].leaf_start[lid]; p < c_trees[t].leaf_end[lid]; ++p) {
                    int j = c_trees[t].order[p];
                    if (j != i) peers.push_back(cand_cls[j]);
                }
            }
            std::sort(peers.begin(), peers.end());
            peers.erase(std::unique(peers.begin(), peers.end()), peers.end());
            for (int cj : peers) {
                if (ci < cj) {
                    float sc = 0.0f;
                    if (score_cluster_pair(ci, cj, sc)) local_cands[i].push_back({sc, ci, cj, 0, 0});
                }
            }
        }
    } else {
        #pragma omp parallel for schedule(dynamic, 32)
        for (int i = 0; i < Mc; ++i) {
            int ci = cand_cls[i];
            const float* zi = &Zc[(size_t)i * D];
            if (Mc <= 400) {
                for (int j = i + 1; j < Mc; ++j) {
                    int cj = cand_cls[j];
                    float sc = 0.0f;
                    if (score_cluster_pair(ci, cj, sc)) {
                        local_cands[i].push_back({sc, ci, cj, 0, 0});
                    }
                }
            } else {
                std::vector<std::pair<float, int>> nearest;
                nearest.reserve(Mc);
                for (int j = 0; j < Mc; ++j) {
                    if (i == j) continue;
                    float d2 = sq_l2_dist(zi, &Zc[(size_t)j * D], D);
                    nearest.push_back({d2, cand_cls[j]});
                }
                int lim = std::min((int)nearest.size(), K_CL);
                std::partial_sort(nearest.begin(), nearest.begin() + lim, nearest.end(),
                                  [](const auto& x, const auto& y) { return x.first < y.first; });
                std::vector<int> peers;
                peers.reserve(lim + 10);
                for (int t = 0; t < lim; ++t) peers.push_back(nearest[t].second);

                if (active_s >= 2 && S > 0) {
                    nearest.clear();
                    for (int j = 0; j < Mc; ++j) {
                        if (i == j) continue;
                        float d2 = sq_l2_dist(zi + Dc, &Zc[(size_t)j * D + Dc], S);
                        nearest.push_back({d2, cand_cls[j]});
                    }
                    int lim_c = std::min((int)nearest.size(), 10);
                    std::partial_sort(nearest.begin(), nearest.begin() + lim_c, nearest.end(),
                                      [](const auto& x, const auto& y) { return x.first < y.first; });
                    for (int t = 0; t < lim_c; ++t) peers.push_back(nearest[t].second);
                }
                std::sort(peers.begin(), peers.end());
                peers.erase(std::unique(peers.begin(), peers.end()), peers.end());

                for (int cj : peers) {
                    if (ci < cj) {
                        float sc = 0.0f;
                        if (score_cluster_pair(ci, cj, sc)) {
                            local_cands[i].push_back({sc, ci, cj, 0, 0});
                        }
                    }
                }
            }
        }
    }
    for (auto& vec : local_cands) {
        for (const auto& mc : vec) pq.push(mc);
    }
    // Inject all positive graph-connected & PE-linked cluster pairs
    for (const auto& kv : cl_pos_edge) {
        int a = (int)(kv.first >> 32), b = (int)(kv.first & 0xFFFFFFFFu);
        float sc = 0.0f;
        if (score_cluster_pair(a, b, sc)) pq.push({sc, a, b, 0, 0});
    }
    for (const auto& kv : cl_pe_links) {
        int a = (int)(kv.first >> 32), b = (int)(kv.first & 0xFFFFFFFFu);
        float sc = 0.0f;
        if (score_cluster_pair(a, b, sc)) pq.push({sc, a, b, 0, 0});
    }

    std::vector<std::vector<int>> cl_neighbors(M);
    {
        auto pq_copy = pq;
        while (!pq_copy.empty()) {
            auto mc = pq_copy.top();
            pq_copy.pop();
            cl_neighbors[mc.a].push_back(mc.b);
            cl_neighbors[mc.b].push_back(mc.a);
        }
        for (const auto& kv : cl_pos_edge) {
            int a = (int)(kv.first >> 32), b = (int)(kv.first & 0xFFFFFFFFu);
            cl_neighbors[a].push_back(b);
            cl_neighbors[b].push_back(a);
        }
        for (const auto& kv : cl_neg_edge) {
            int a = (int)(kv.first >> 32), b = (int)(kv.first & 0xFFFFFFFFu);
            cl_neighbors[a].push_back(b);
            cl_neighbors[b].push_back(a);
        }
    }
    for (int c = 0; c < M; ++c) {
        auto& v = cl_neighbors[c];
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
    }

    while (!pq.empty()) {
        MergeCand top = pq.top();
        pq.pop();
        int a = top.a, b = top.b;
        if (!clusters[a].active || !clusters[b].active) continue;
        if (version[a] != top.va || version[b] != top.vb) continue;

        float sc_now = 0.0f;
        if (!score_cluster_pair(a, b, sc_now)) continue;

        if (clusters[b].members.size() > clusters[a].members.size()) std::swap(a, b);
        for (int id : clusters[b].members) {
            clusters[a].members.push_back(id);
            contig_to_cl[id] = a;
        }
        clusters[b].members.clear();
        clusters[b].active = false;
        recompute_cluster_stats(clusters[a], cd, model);
        cl_pos_deg[a] += cl_pos_deg[b];
        cl_pos_deg[b] = 0.0;
        version[a]++;

        for (int nb : cl_neighbors[b]) {
            if (nb != a && clusters[nb].active) {
                cl_neighbors[a].push_back(nb);
                cl_neighbors[nb].push_back(a);
                auto ite = cl_pos_edge.find(pair_key(b, nb));
                if (ite != cl_pos_edge.end()) cl_pos_edge[pair_key(a, nb)] += ite->second;
                auto itn = cl_neg_edge.find(pair_key(b, nb));
                if (itn != cl_neg_edge.end()) cl_neg_edge[pair_key(a, nb)] += itn->second;
                auto itp = cl_pe_links.find(pair_key(b, nb));
                if (itp != cl_pe_links.end()) cl_pe_links[pair_key(a, nb)] += itp->second;
            }
        }
        cl_neighbors[b].clear();

        auto& nbs = cl_neighbors[a];
        std::sort(nbs.begin(), nbs.end());
        nbs.erase(std::unique(nbs.begin(), nbs.end()), nbs.end());
        for (int nb : nbs) {
            if (nb == a || !clusters[nb].active) continue;
            float sc = 0.0f;
            if (score_cluster_pair(a, nb, sc)) {
                pq.push({sc, std::min(a, nb), std::max(a, nb),
                         version[std::min(a, nb)], version[std::max(a, nb)]});
            }
        }
    }
}

// ============================================================================
// Phase C: True-Bimodality Verified Chimera Split Safety Net
// ============================================================================
inline void split_bimodal_chimeras(std::vector<ClusterStats>& clusters,
                                   const ContigData& cd,
                                   const BinningModel& model,
                                   const SparseGraph& sg,
                                   const std::vector<ExternalLink>& ext_links) {
    int active_s = 0;
    for (int s = 0; s < model.n_samples; ++s) {
        if (!model.bg_kde[s].degenerate) ++active_s;
    }

    // Linear-time PE adjacency list (avoids O(|C|^2) on 10,000-contig eukaryotes!)
    std::vector<std::vector<std::pair<int32_t, int32_t>>> pe_adj;
    if (!ext_links.empty()) {
        pe_adj.resize(model.n_contigs);
        for (const auto& el : ext_links) {
            if (el.u >= 0 && el.u < model.n_contigs && el.v >= 0 && el.v < model.n_contigs && el.u != el.v) {
                pe_adj[el.u].push_back({el.v, el.count});
                pe_adj[el.v].push_back({el.u, el.count});
            }
        }
    }

    const int K = model.plda_dim;
    const int S = model.n_samples;
    std::vector<int> local_side(model.n_contigs, -1);

    for (int pass = 0; pass < 2; ++pass) {
        int cur_M = (int)clusters.size();
        bool any_split = false;

        for (int c = 0; c < cur_M; ++c) {
            if (!clusters[c].active) continue;
            if (clusters[c].total_bp < 500000ULL || clusters[c].members.size() < 12) continue;

            const auto& mems = clusters[c].members;
            const int n = (int)mems.size();

            bool did_split = false;
            for (int mode = 0; mode < 2 && !did_split; ++mode) {
                if (mode == 0 && active_s == 0) continue;
                int dim = (mode == 0) ? S : std::min(K, 16);
                std::vector<float> X((size_t)n * dim, 0.0f);
                std::vector<double> w(n);
                for (int i = 0; i < n; ++i) {
                    int id = mems[i];
                    w[i] = (double)std::min<uint32_t>(cd.lengths[id], 50000u);
                    if (mode == 0) {
                        for (int s = 0; s < S; ++s) {
                            X[(size_t)i * dim + s] = model.bg_kde[s].degenerate
                                                         ? 0.0f
                                                         : model.Y[(size_t)id * S + s];
                        }
                    } else {
                        for (int k = 0; k < dim; ++k) {
                            float lk = model.lam[k];
                            X[(size_t)i * dim + k] = model.U[(size_t)id * K + k] * std::sqrt(lk / (lk + 1.0f));
                        }
                    }
                }

                std::vector<double> mean(dim, 0.0);
                double sw = 0.0;
                for (int i = 0; i < n; ++i) {
                    sw += w[i];
                    for (int d = 0; d < dim; ++d) mean[d] += w[i] * X[(size_t)i * dim + d];
                }
                for (int d = 0; d < dim; ++d) mean[d] /= sw;

                int s0 = 0;
                double best_d = -1.0;
                for (int i = 0; i < n; ++i) {
                    double d2 = 0.0;
                    for (int d = 0; d < dim; ++d) {
                        double df = X[(size_t)i * dim + d] - mean[d];
                        d2 += df * df;
                    }
                    double score = d2 * std::min(w[i], 10000.0);
                    if (score > best_d) {
                        best_d = score;
                        s0 = i;
                    }
                }
                int s1 = 0;
                best_d = -1.0;
                for (int i = 0; i < n; ++i) {
                    double d2 = 0.0;
                    for (int d = 0; d < dim; ++d) {
                        double df = X[(size_t)i * dim + d] - X[(size_t)s0 * dim + d];
                        d2 += df * df;
                    }
                    double score = d2 * std::min(w[i], 10000.0);
                    if (score > best_d) {
                        best_d = score;
                        s1 = i;
                    }
                }
                if (s0 == s1) continue;

                std::vector<double> c0(dim), c1(dim);
                for (int d = 0; d < dim; ++d) {
                    c0[d] = X[(size_t)s0 * dim + d];
                    c1[d] = X[(size_t)s1 * dim + d];
                }

                std::vector<int> assign(n, 0);
                for (int it = 0; it < 15; ++it) {
                    bool changed = false;
                    for (int i = 0; i < n; ++i) {
                        double d0 = 0.0, d1 = 0.0;
                        for (int d = 0; d < dim; ++d) {
                            double v = X[(size_t)i * dim + d];
                            d0 += (v - c0[d]) * (v - c0[d]);
                            d1 += (v - c1[d]) * (v - c1[d]);
                        }
                        int a = (d1 < d0) ? 1 : 0;
                        if (a != assign[i]) {
                            assign[i] = a;
                            changed = true;
                        }
                    }
                    if (!changed && it > 0) break;
                    std::fill(c0.begin(), c0.end(), 0.0);
                    std::fill(c1.begin(), c1.end(), 0.0);
                    double w0 = 0.0, w1 = 0.0;
                    for (int i = 0; i < n; ++i) {
                        if (assign[i] == 0) {
                            w0 += w[i];
                            for (int d = 0; d < dim; ++d) c0[d] += w[i] * X[(size_t)i * dim + d];
                        } else {
                            w1 += w[i];
                            for (int d = 0; d < dim; ++d) c1[d] += w[i] * X[(size_t)i * dim + d];
                        }
                    }
                    if (w0 <= 0.0 || w1 <= 0.0) break;
                    for (int d = 0; d < dim; ++d) {
                        c0[d] /= w0;
                        c1[d] /= w1;
                    }
                }

                uint64_t bp0 = 0, bp1 = 0;
                int n0 = 0, n1 = 0;
                for (int i = 0; i < n; ++i) {
                    if (assign[i] == 0) {
                        bp0 += cd.lengths[mems[i]];
                        ++n0;
                    } else {
                        bp1 += cd.lengths[mems[i]];
                        ++n1;
                    }
                }
                if (bp0 < 200000ULL || bp1 < 200000ULL || n0 < 4 || n1 < 4) continue;
                double min_frac = (double)std::min(bp0, bp1) / (double)(bp0 + bp1);
                if (min_frac < 0.12) continue;

                // GATE 1: 1D Fisher Axis Valley Depth & Per-Contig Ashman's D!
                // Project every contig onto line connecting c0 (-1) and c1 (+1)
                std::vector<double> axis(dim), mid(dim);
                double norm2 = 0.0;
                for (int d = 0; d < dim; ++d) {
                    axis[d] = c1[d] - c0[d];
                    mid[d] = 0.5 * (c0[d] + c1[d]);
                    norm2 += axis[d] * axis[d];
                }
                if (norm2 < 1e-10) continue;

                double w_left = 0.0, w_val = 0.0, w_right = 0.0;
                double sum0 = 0.0, sum1 = 0.0, sum0_2 = 0.0, sum1_2 = 0.0, sw0 = 0.0, sw1 = 0.0;
                for (int i = 0; i < n; ++i) {
                    double dot = 0.0;
                    for (int d = 0; d < dim; ++d) dot += (X[(size_t)i * dim + d] - mid[d]) * axis[d];
                    double t = 2.0 * dot / norm2;  // c0 -> -1, c1 -> +1
                    if (t >= -1.5 && t <= -0.5) w_left += w[i];
                    else if (t > -0.35 && t < 0.35) w_val += w[i];
                    else if (t >= 0.5 && t <= 1.5) w_right += w[i];

                    if (assign[i] == 0) {
                        sw0 += w[i];
                        sum0 += w[i] * t;
                        sum0_2 += w[i] * t * t;
                    } else {
                        sw1 += w[i];
                        sum1 += w[i] * t;
                        sum1_2 += w[i] * t * t;
                    }
                }
                double min_peak = std::min(w_left, w_right);
                if (min_peak <= 0.0) continue;
                double valley_ratio = w_val / min_peak;
                if (valley_ratio > 0.25) continue;  // Unimodal! No real valley!

                double m0 = sum0 / sw0, m1 = sum1 / sw1;
                double v0 = std::max(1e-6, sum0_2 / sw0 - m0 * m0);
                double v1 = std::max(1e-6, sum1_2 / sw1 - m1 * m1);
                double ashman_D = std::abs(m1 - m0) / std::sqrt(0.5 * (v0 + v1));
                if (ashman_D < 3.5) continue;  // Must clearly exceed cut-Gaussian D=2.65!

                // GATE 2: Graph Conductance Check on POSITIVE edges (must be a bottleneck cut in sg!)
                for (int i = 0; i < n; ++i) local_side[mems[i]] = assign[i];
                double deg0 = 0.0, deg1 = 0.0, cut_w = 0.0;
                for (int i = 0; i < n; ++i) {
                    int oi = mems[i];
                    int cu = sg.orig_to_core[oi];
                    if (cu < 0) continue;
                    int side_u = assign[i];
                    for (const auto& e : sg.adj[cu]) {
                        if (e.weight <= 0.0f) continue;
                        int ov = sg.core_to_orig[e.to];
                        int side_v = local_side[ov];
                        if (side_v < 0) continue;
                        if (side_u == 0) deg0 += e.weight;
                        else deg1 += e.weight;
                        if (side_u == 0 && side_v == 1) cut_w += e.weight;
                    }
                }
                for (int i = 0; i < n; ++i) local_side[mems[i]] = -1;

                double min_d = std::min(deg0, deg1);
                double phi = (min_d > 1e-6) ? (cut_w / min_d) : 0.0;
                // Overwhelming depth-valley bypass catches identical-TNF sibling strains that shared positive TNF edges
                bool overwhelming_depth_valley = (mode == 0 && valley_ratio < 0.12 && ashman_D > 4.5);
                if (phi > 0.08 && !overwhelming_depth_valley) continue;

                // GATE 3: Check BAM PE bridges and cluster-level LLR incompatibility
                ClusterStats st0, st1;
                st0.active = st1.active = true;
                for (int i = 0; i < n; ++i) {
                    if (assign[i] == 0) st0.members.push_back(mems[i]);
                    else st1.members.push_back(mems[i]);
                }
                recompute_cluster_stats(st0, cd, model);
                recompute_cluster_stats(st1, cd, model);

                int bridge_pe = 0;
                if (!pe_adj.empty()) {
                    for (int i = 0; i < n; ++i) local_side[mems[i]] = assign[i];
                    for (int u : st0.members) {
                        for (const auto& p : pe_adj[u]) {
                            if (local_side[p.first] == 1) bridge_pe += p.second;
                        }
                    }
                    for (int i = 0; i < n; ++i) local_side[mems[i]] = -1;
                }
                if (bridge_pe >= 6) continue;

                float lc = model.comp_llr_vec(st0.U.data(), st0.tau_merge, st1.U.data(), st1.tau_merge);
                float lv = model.cov_llr_vec(st0.Y.data(), st0.sig2.data(), st1.Y.data(), st1.sig2.data());
                float max_z2 = 0.0f;
                for (int s = 0; s < model.n_samples; ++s) {
                    if (model.bg_kde[s].degenerate) continue;
                    float df = st0.Y[s] - st1.Y[s];
                    float z2 = (df * df) / (st0.sig2[s] + st1.sig2[s]);
                    if (z2 > max_z2) max_z2 = z2;
                }
                bool ok_split = false;
                if (mode == 0) {
                    ok_split = (phi <= 0.08 && lv < -6.0f) ||
                               (overwhelming_depth_valley && lv < -12.0f && max_z2 > 16.0f && bridge_pe < 4);
                } else {
                    ok_split = (lc < -8.0f);
                }
                if (ok_split) {
                    clusters[c] = std::move(st0);
                    clusters.push_back(std::move(st1));
                    did_split = true;
                    any_split = true;
                }
            }
        }
        if (!any_split) break;
    }
}

// ============================================================================
// Phase D: Precision Recruitment of Short & Unbinned Contigs + Final Output
// ============================================================================
inline std::vector<int> cluster_and_refine(const ContigData& cd,
                                           const BinningModel& model,
                                           const SparseGraph& sg,
                                           const std::vector<ExternalLink>& ext_links) {
    const int N_all = model.n_contigs;
    std::vector<int> contig_bin(N_all, -1);
    if (sg.n_nodes == 0) return contig_bin;

    int active_s = 0;
    for (int s = 0; s < model.n_samples; ++s) {
        if (!model.bg_kde[s].degenerate) ++active_s;
    }

    // Phase A: Scale-free non-shattering CPM Leiden
    const double gamma = (active_s <= 1) ? 0.035 : 0.025;
    std::vector<int> core_comm = run_cpm_leiden(sg, gamma);

    int n_cl = 0;
    for (int c : core_comm) n_cl = std::max(n_cl, c + 1);
    std::vector<ClusterStats> clusters(n_cl);
    for (int ci = 0; ci < sg.n_nodes; ++ci) {
        int c = core_comm[ci];
        clusters[c].active = true;
        clusters[c].members.push_back(sg.core_to_orig[ci]);
    }
    #pragma omp parallel for schedule(dynamic, 16)
    for (int c = 0; c < n_cl; ++c) {
        if (clusters[c].active) recompute_cluster_stats(clusters[c], cd, model);
    }

    // Phase B: Conductance-Aware Aggregate Cluster-Level Bayesian Merging
    merge_clusters_bayesian(clusters, cd, model, sg, ext_links);

    // Phase C: True-Bimodality Verified Chimera Split Check
    split_bimodal_chimeras(clusters, cd, model, sg, ext_links);

    // Compact solid viable clusters for recruitment
    // Suppress amorphous heterogeneous multi-species trash clumps from attracting stray short contigs!
    auto is_coherent_bin = [&](const ClusterStats& cs) -> bool {
        if (cs.total_bp < 1200000ULL && cs.members.size() >= 25) {
            if (cs.comp_disp > 1.70f) return false;
            if (cs.comp_disp > 1.38f && cs.depth_mad > 0.44f) return false;
        }
        return true;
    };

    std::vector<ClusterStats> viable;
    viable.reserve(clusters.size());
    for (auto& cs : clusters) {
        if (!cs.active) continue;
        if (cs.total_bp >= 100000ULL && is_coherent_bin(cs)) {
            viable.push_back(std::move(cs));
        }
    }
    if (viable.empty()) {
        for (auto& cs : clusters) {
            if (cs.active && cs.total_bp >= 15000ULL) viable.push_back(std::move(cs));
        }
    }

    const int V = (int)viable.size();
    for (int b = 0; b < V; ++b) {
        for (int id : viable[b].members) contig_bin[id] = b;
    }

    // Phase C.5 & D: Core Boundary Polishing + Precision Recruitment of Short/Unbinned Contigs
    if (V > 0) {
        std::vector<std::vector<std::pair<int, int>>> pe_to_bin(N_all);
        for (const auto& el : ext_links) {
            if (el.u < 0 || el.u >= N_all || el.v < 0 || el.v >= N_all) continue;
            int bu = contig_bin[el.u];
            int bv = contig_bin[el.v];
            if (bu >= 0 && bv != bu) pe_to_bin[el.v].push_back({bu, el.count});
            if (bv >= 0 && bu != bv) pe_to_bin[el.u].push_back({bv, el.count});
            if (bu >= 0 && bv == bu) {
                pe_to_bin[el.u].push_back({bu, el.count});
                pe_to_bin[el.v].push_back({bv, el.count});
            }
        }
        for (int i = 0; i < N_all; ++i) {
            auto& v = pe_to_bin[i];
            if (v.size() <= 1) continue;
            std::sort(v.begin(), v.end());
            size_t out = 0;
            for (size_t j = 0; j < v.size(); ++j) {
                if (out == 0 || v[j].first != v[out - 1].first) v[out++] = v[j];
                else v[out - 1].second += v[j].second;
            }
            v.resize(out);
        }

        const int K = model.plda_dim;
        const int S = model.n_samples;
        const int Dc = std::min(K, 24);
        const int D = Dc + S;
        std::vector<float> c_scale(Dc);
        double vsum = 0.0;
        for (int k = 0; k < Dc; ++k) {
            c_scale[k] = std::sqrt(model.lam[k] / (model.lam[k] + 1.0f));
            vsum += (double)(model.lam[k] + 0.5f) * c_scale[k] * c_scale[k];
        }
        float cnorm = 1.0f / (float)std::sqrt(std::max(vsum, 1e-6));
        for (int k = 0; k < Dc; ++k) c_scale[k] *= cnorm;
        float cov_w = (active_s <= 1) ? 0.45f : (1.15f / std::sqrt((float)std::max(active_s, 1)));

        std::vector<float> Z_bin((size_t)V * D);
        for (int b = 0; b < V; ++b) {
            float* zb = &Z_bin[(size_t)b * D];
            for (int k = 0; k < Dc; ++k) zb[k] = viable[b].U[k] * c_scale[k];
            for (int s = 0; s < S; ++s) {
                if (model.bg_kde[s].degenerate) zb[Dc + s] = 0.0f;
                else zb[Dc + s] = ((viable[b].Y[s] - model.bg_kde[s].mean_y) / std::max(model.bg_kde[s].std_y, 0.1f)) * cov_w;
            }
        }

        const float rec_thresh = (active_s <= 1) ? (0.35f * model.beta_prior) : (0.45f * model.beta_prior);
        const float rec_margin = (active_s <= 1) ? 1.8f : 1.5f;
        const int TOP_BINS = 16;

        std::vector<int> new_assign = contig_bin;

        #pragma omp parallel
        {
            std::vector<float> zi(D);
            std::vector<int> cand_b;
            std::vector<std::pair<float, int>> dists;
            if (V > 64) dists.resize(V);

            #pragma omp for schedule(dynamic, 128)
            for (int i = 0; i < N_all; ++i) {
                if (cd.k4_row[i] < 0) continue;
                int cur_b = contig_bin[i];
                uint32_t L = cd.lengths[i];
                bool has_pe = !pe_to_bin[i].empty();

                if (cur_b >= 0 && L >= 15000u) continue;
                if (cur_b < 0 && L < model.recruit_min_len && !has_pe) continue;

                cand_b.clear();
                if (V <= 64) {
                    cand_b.resize(V);
                    std::iota(cand_b.begin(), cand_b.end(), 0);
                } else {
                    const float* ui = &model.U[(size_t)i * K];
                    for (int k = 0; k < Dc; ++k) zi[k] = ui[k] * c_scale[k];
                    for (int s = 0; s < S; ++s) {
                        if (model.bg_kde[s].degenerate) zi[Dc + s] = 0.0f;
                        else zi[Dc + s] = ((model.Y[(size_t)i * S + s] - model.bg_kde[s].mean_y) / std::max(model.bg_kde[s].std_y, 0.1f)) * cov_w;
                    }
                    for (int b = 0; b < V; ++b) {
                        dists[b] = {sq_l2_dist(zi.data(), &Z_bin[(size_t)b * D], D), b};
                    }
                    int lim = std::min(V, TOP_BINS);
                    std::partial_sort(dists.begin(), dists.begin() + lim, dists.end(),
                                      [](const auto& x, const auto& y) { return x.first < y.first; });
                    for (int t = 0; t < lim; ++t) cand_b.push_back(dists[t].second);
                    if (active_s >= 2 && S > 0) {
                        for (int b = 0; b < V; ++b) {
                            dists[b] = {sq_l2_dist(zi.data() + Dc, &Z_bin[(size_t)b * D + Dc], S), b};
                        }
                        int lim_c = std::min(V, 4);
                        std::partial_sort(dists.begin(), dists.begin() + lim_c, dists.end(),
                                          [](const auto& x, const auto& y) { return x.first < y.first; });
                        for (int t = 0; t < lim_c; ++t) cand_b.push_back(dists[t].second);
                    }
                    if (cur_b >= 0) cand_b.push_back(cur_b);
                    for (const auto& p : pe_to_bin[i]) cand_b.push_back(p.first);
                    std::sort(cand_b.begin(), cand_b.end());
                    cand_b.erase(std::unique(cand_b.begin(), cand_b.end()), cand_b.end());
                }

                int best_b = -1;
                float best_s = -1e9f, second_s = -1e9f;
                float best_lc = -1e9f, best_lv = -1e9f;
                int best_pe = 0;
                float cur_s = -1e9f, cur_lc = -1e9f, cur_lv = -1e9f;

                const float* ui = &model.U[(size_t)i * K];
                const float* yi = &model.Y[(size_t)i * S];
                const float* s2i = &model.sig2[(size_t)i * S];

                for (int b : cand_b) {
                    float lc = model.comp_llr_vec(ui, model.tau[i], viable[b].U.data(), viable[b].tau_eff);
                    float lv = model.cov_llr_vec(yi, s2i, viable[b].Y.data(), viable[b].sig2_point.data());
                    int pe = 0;
                    for (const auto& p : pe_to_bin[i]) {
                        if (p.first == b) {
                            pe = p.second;
                            break;
                        }
                    }
                    float pe_bonus = (pe >= 2) ? std::min(7.5f, 2.3f * std::log1p((float)pe)) : 0.0f;
                    float tot = soft_cap(lc, model.comp_cap) + soft_cap(lv, model.cov_cap) + pe_bonus;
                    if (b == cur_b) {
                        cur_s = tot;
                        cur_lc = lc;
                        cur_lv = lv;
                    }
                    if (tot > best_s) {
                        second_s = best_s;
                        best_s = tot;
                        best_b = b;
                        best_lc = lc;
                        best_lv = lv;
                        best_pe = pe;
                    } else if (tot > second_s) {
                        second_s = tot;
                    }
                }

                if (cur_b >= 0) {
                    if (best_b >= 0 && best_b != cur_b && best_s > cur_s + 3.5f &&
                        best_lc > -6.5f && best_lv > -6.5f) {
                        new_assign[i] = best_b;
                    } else if (cur_lc < -15.0f && cur_lv < -15.0f) {
                        new_assign[i] = -1;
                    }
                } else if (best_b >= 0) {
                    float c_veto = -6.5f;
                    float v_veto = -6.5f;
                    float marg = rec_margin;
                    if (best_pe >= 3) {
                        c_veto = -12.0f;
                        v_veto = -18.0f;
                        marg = 0.5f;
                    } else if (best_pe >= 2) {
                        c_veto = -10.0f;
                        v_veto = -12.0f;
                        marg = 0.5f;
                    } else if (active_s >= 2 && best_lv > 4.5f && (best_s - second_s) > 2.5f) {
                        c_veto = -14.0f;
                    }
                    if (best_lc > c_veto && best_lv > v_veto &&
                        best_s > rec_thresh && (best_s - second_s) > marg) {
                        new_assign[i] = best_b;
                    } else if (!pe_to_bin[i].empty()) {
                        int tot_pe = 0, dom_pe = 0, dom_b = -1;
                        for (const auto& p : pe_to_bin[i]) {
                            tot_pe += p.second;
                            if (p.second > dom_pe) {
                                dom_pe = p.second;
                                dom_b = p.first;
                            }
                        }
                        if (dom_b >= 0 && dom_pe >= 4 && (float)dom_pe >= 0.85f * (float)tot_pe) {
                            float dlc = model.comp_llr_vec(ui, model.tau[i], viable[dom_b].U.data(), viable[dom_b].tau_eff);
                            float dlv = model.cov_llr_vec(yi, s2i, viable[dom_b].Y.data(), viable[dom_b].sig2_point.data());
                            bool island_ok = (dlv > (active_s <= 1 ? -2.0f : 1.0f)) && (dlc > -45.0f);
                            bool ge_1x = true;
                            for (int s = 0; s < S; ++s) {
                                if (!model.bg_kde[s].degenerate && yi[s] < viable[dom_b].Y[s] - 0.30f) {
                                    ge_1x = false;
                                    break;
                                }
                            }
                            bool repeat_ok = (dlc > -8.0f) && ge_1x;
                            if (island_ok || repeat_ok) {
                                new_assign[i] = dom_b;
                            }
                        }
                    }
                }
            }
        }

        contig_bin.swap(new_assign);
        for (int b = 0; b < V; ++b) viable[b].total_bp = 0;
        for (int i = 0; i < N_all; ++i) {
            if (contig_bin[i] >= 0) viable[contig_bin[i]].total_bp += cd.lengths[i];
        }
    }

    // Final bin size filter: keep bins >= 200 kb (fallback >= 20 kb only if zero bins >= 200 kb)
    uint64_t min_emit_bp = 200000ULL;
    int kept_bins = 0;
    for (int b = 0; b < V; ++b) {
        if (viable[b].total_bp >= min_emit_bp) ++kept_bins;
    }
    if (kept_bins == 0) {
        min_emit_bp = 20000ULL;
        for (int b = 0; b < V; ++b) {
            if (viable[b].total_bp >= min_emit_bp) ++kept_bins;
        }
        if (kept_bins == 0) min_emit_bp = 1ULL;
    }

    std::vector<int> final_id(V, -1);
    int next_bin = 1;
    std::vector<int> bin_ord(V);
    std::iota(bin_ord.begin(), bin_ord.end(), 0);
    std::sort(bin_ord.begin(), bin_ord.end(), [&](int a, int b) {
        if (viable[a].total_bp != viable[b].total_bp) return viable[a].total_bp > viable[b].total_bp;
        return a < b;
    });
    for (int b : bin_ord) {
        if (viable[b].total_bp >= min_emit_bp) {
            final_id[b] = next_bin++;
        }
    }

    for (int i = 0; i < N_all; ++i) {
        if (contig_bin[i] >= 0) {
            contig_bin[i] = final_id[contig_bin[i]];
        }
    }
    return contig_bin;
}

}  // namespace kb
