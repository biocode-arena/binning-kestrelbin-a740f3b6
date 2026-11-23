#pragma once

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace kb {

static constexpr int N_K4 = 136;

struct KmerTables {
    int8_t base_lut[256];
    uint8_t canon4[256];
    uint8_t canon4_gc[N_K4];
    uint8_t canon4_mult[N_K4];

    KmerTables() {
        std::fill(std::begin(base_lut), std::end(base_lut), int8_t(-1));
        base_lut[(uint8_t)'A'] = base_lut[(uint8_t)'a'] = 0;
        base_lut[(uint8_t)'C'] = base_lut[(uint8_t)'c'] = 1;
        base_lut[(uint8_t)'G'] = base_lut[(uint8_t)'g'] = 2;
        base_lut[(uint8_t)'T'] = base_lut[(uint8_t)'t'] = 3;

        std::memset(canon4_gc, 0, sizeof(canon4_gc));
        std::memset(canon4_mult, 0, sizeof(canon4_mult));
        int comp[4] = {3, 2, 1, 0};
        int map_code[256];
        std::fill(std::begin(map_code), std::end(map_code), -1);
        int next_id = 0;
        for (int code = 0; code < 256; ++code) {
            int rc = 0, tmp = code, gc = 0;
            for (int j = 0; j < 4; ++j) {
                int b = tmp & 3;
                if (b == 1 || b == 2) ++gc;
                rc = (rc << 2) | comp[b];
                tmp >>= 2;
            }
            int ck = std::min(code, rc);
            if (map_code[ck] == -1) {
                map_code[ck] = next_id++;
                canon4_gc[map_code[ck]] = (uint8_t)gc;
            }
            canon4[code] = (uint8_t)map_code[ck];
            canon4_mult[map_code[ck]]++;
        }
    }
};

inline const KmerTables& get_kmer_tables() {
    static const KmerTables tbl;
    return tbl;
}

inline void counts_to_gc_norm_residual(const uint64_t* counts, float* out_res, float& out_gc) {
    const auto& tbl = get_kmer_tables();
    double tot = 0.0, gc_sum = 0.0;
    for (int k = 0; k < N_K4; ++k) {
        double c = (double)counts[k];
        tot += c;
        gc_sum += c * (double)tbl.canon4_gc[k];
    }
    double gc = (tot > 0.0) ? std::clamp(gc_sum / (4.0 * tot), 0.05, 0.95) : 0.5;
    out_gc = (float)gc;
    double p_gc = 0.5 * gc;
    double p_at = 0.5 * (1.0 - gc);
    double pow_gc[5] = {1.0, p_gc, p_gc * p_gc, p_gc * p_gc * p_gc, p_gc * p_gc * p_gc * p_gc};
    double pow_at[5] = {1.0, p_at, p_at * p_at, p_at * p_at * p_at, p_at * p_at * p_at * p_at};
    double inv_denom = 1.0 / (tot + 0.5 * N_K4);
    for (int k = 0; k < N_K4; ++k) {
        int g = tbl.canon4_gc[k];
        double exp_p = (double)tbl.canon4_mult[k] * pow_gc[g] * pow_at[4 - g];
        double obs_p = ((double)counts[k] + 0.5) * inv_denom;
        out_res[k] = (float)(std::sqrt(obs_p) - std::sqrt(exp_p));
    }
}

struct SplitPair {
    float diff[N_K4];
    float window_len;
};

struct ContigData {
    std::vector<std::string> names;
    std::vector<uint32_t> lengths;
    // Map from contig id (0..N-1) to compact k4 row (-1 if len < min_store_len)
    std::vector<int32_t> k4_row;
    // Flat array: n_stored * N_K4
    std::vector<uint32_t> k4_counts;
    std::vector<float> gc_frac;
    std::vector<SplitPair> split_pairs;
    uint64_t total_bp = 0;
    int32_t n_stored = 0;
};

inline void count_k4_slice(const char* seq, size_t len, const KmerTables& tbl,
                           uint32_t* out_counts, uint64_t& out_gc, uint64_t& out_acgt) {
    std::memset(out_counts, 0, sizeof(uint32_t) * N_K4);
    uint32_t raw256[256];
    std::memset(raw256, 0, sizeof(raw256));
    uint32_t code = 0;
    int run = 0;
    uint64_t gc = 0, acgt = 0;
    for (size_t i = 0; i < len; ++i) {
        int8_t b = tbl.base_lut[(uint8_t)seq[i]];
        if (b >= 0) {
            ++acgt;
            if (b == 1 || b == 2) ++gc;
            code = ((code << 2) | (uint32_t)b) & 0xFFu;
            if (++run >= 4) {
                ++raw256[code];
            }
        } else {
            run = 0;
            code = 0;
        }
    }
    for (int k = 0; k < 256; ++k) {
        out_counts[tbl.canon4[k]] += raw256[k];
    }
    out_gc = gc;
    out_acgt = acgt;
}

inline void counts_to_hellinger(const uint32_t* counts, float* out_h) {
    double sum = 0.0;
    for (int k = 0; k < N_K4; ++k) sum += (double)counts[k];
    const double denom = sum + 0.25 * N_K4;
    const double inv = 1.0 / denom;
    for (int k = 0; k < N_K4; ++k) {
        out_h[k] = (float)std::sqrt(((double)counts[k] + 0.25) * inv);
    }
}

inline void counts_to_hellinger_u64(const uint64_t* counts, double* out_h) {
    double sum = 0.0;
    for (int k = 0; k < N_K4; ++k) sum += (double)counts[k];
    const double denom = sum + 0.25 * N_K4;
    const double inv = 1.0 / denom;
    for (int k = 0; k < N_K4; ++k) {
        out_h[k] = std::sqrt(((double)counts[k] + 0.25) * inv);
    }
}

inline ContigData parse_fasta_and_kmers(const std::string& fasta_path,
                                        uint32_t min_store_len = 500,
                                        size_t max_split_pairs = 40000) {
    FILE* fp = std::fopen(fasta_path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open FASTA: " + fasta_path);

    // 4 MB stdio read buffer
    std::vector<char> io_buf(4 * 1024 * 1024);
    std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());

    KmerTables tbl;
    ContigData data;

    struct RawRec {
        std::string name;
        std::string seq;
    };
    std::vector<RawRec> batch;
    size_t batch_bytes = 0;
    const size_t BATCH_LIMIT = 64 * 1024 * 1024;  // 64 MB per parallel batch

    // Deterministic thinning stride for split pairs when dataset is huge
    uint32_t split_stride = 1;
    uint64_t split_seen = 0;

    auto process_batch = [&]() {
        if (batch.empty()) return;
        const size_t B = batch.size();
        const size_t base_id = data.names.size();
        data.names.resize(base_id + B);
        data.lengths.resize(base_id + B);
        data.k4_row.resize(base_id + B, -1);
        data.gc_frac.resize(base_id + B, 0.5f);

        // Allocate rows for contigs >= min_store_len
        size_t new_rows = 0;
        for (size_t i = 0; i < B; ++i) {
            data.names[base_id + i] = std::move(batch[i].name);
            uint32_t L = (uint32_t)batch[i].seq.size();
            data.lengths[base_id + i] = L;
            data.total_bp += L;
            if (L >= min_store_len) {
                data.k4_row[base_id + i] = data.n_stored + (int32_t)new_rows;
                ++new_rows;
            }
        }
        data.n_stored += (int32_t)new_rows;
        data.k4_counts.resize((size_t)data.n_stored * N_K4);

        // Decide deterministically which contigs in batch generate split pairs
        std::vector<uint8_t> do_split(B, 0);
        for (size_t i = 0; i < B; ++i) {
            uint32_t L = (uint32_t)batch[i].seq.size();
            if (L >= 3000) {
                if ((split_seen % split_stride) == 0) {
                    do_split[i] = (L >= 12000) ? 2 : 1;
                }
                ++split_seen;
            }
        }
        std::vector<std::array<SplitPair, 2>> batch_splits(B);

        #pragma omp parallel for schedule(dynamic, 8)
        for (size_t i = 0; i < B; ++i) {
            const std::string& seq = batch[i].seq;
            const size_t L = seq.size();
            int32_t row = data.k4_row[base_id + i];
            if (row >= 0) {
                uint64_t gc = 0, acgt = 0;
                count_k4_slice(seq.data(), L, tbl,
                               &data.k4_counts[(size_t)row * N_K4], gc, acgt);
                data.gc_frac[base_id + i] = (acgt > 0) ? (float)((double)gc / (double)acgt) : 0.5f;
            }
            if (do_split[i] > 0) {
                uint32_t c1[N_K4], c2[N_K4];
                float h1[N_K4], h2[N_K4];
                uint64_t g1, a1;
                size_t w1 = (L >= 8000) ? std::min(L / 4, (size_t)15000) : (L / 2);
                count_k4_slice(seq.data(), w1, tbl, c1, g1, a1);
                count_k4_slice(seq.data() + (L - w1), w1, tbl, c2, g1, a1);
                counts_to_hellinger(c1, h1);
                counts_to_hellinger(c2, h2);
                SplitPair& sp0 = batch_splits[i][0];
                sp0.window_len = (float)w1;
                for (int k = 0; k < N_K4; ++k) sp0.diff[k] = h1[k] - h2[k];

                if (do_split[i] == 2) {
                    size_t w2 = 2000;
                    count_k4_slice(seq.data(), w2, tbl, c1, g1, a1);
                    count_k4_slice(seq.data() + (L - w2), w2, tbl, c2, g1, a1);
                    counts_to_hellinger(c1, h1);
                    counts_to_hellinger(c2, h2);
                    SplitPair& sp1 = batch_splits[i][1];
                    sp1.window_len = (float)w2;
                    for (int k = 0; k < N_K4; ++k) sp1.diff[k] = h1[k] - h2[k];
                }
            }
        }

        for (size_t i = 0; i < B; ++i) {
            if (do_split[i] >= 1) data.split_pairs.push_back(batch_splits[i][0]);
            if (do_split[i] >= 2) data.split_pairs.push_back(batch_splits[i][1]);
        }
        // Keep split_pairs bounded deterministically
        if (data.split_pairs.size() > max_split_pairs) {
            std::vector<SplitPair> thinned;
            thinned.reserve(data.split_pairs.size() / 2 + 1);
            for (size_t i = 0; i < data.split_pairs.size(); i += 2) {
                thinned.push_back(data.split_pairs[i]);
            }
            data.split_pairs.swap(thinned);
            split_stride *= 2;
        }

        batch.clear();
        batch_bytes = 0;
    };

    std::vector<char> line_buf(1 << 20);  // 1 MB line buffer
    RawRec cur;
    bool in_rec = false;
    bool at_line_start = true;
    bool skip_hdr_rest = false;

    while (std::fgets(line_buf.data(), (int)line_buf.size(), fp)) {
        char* s = line_buf.data();
        size_t n = std::strlen(s);
        bool ends_nl = (n > 0 && s[n - 1] == '\n');
        while (n > 0 && (s[n - 1] == '\n' || s[n - 1] == '\r')) --n;
        bool was_start = at_line_start;
        at_line_start = ends_nl;

        if (skip_hdr_rest) {
            if (ends_nl) skip_hdr_rest = false;
            continue;
        }
        if (n == 0) continue;

        if (was_start && s[0] == '>') {
            if (in_rec) {
                batch_bytes += cur.seq.size();
                batch.push_back(std::move(cur));
                cur = RawRec{};
                if (batch_bytes >= BATCH_LIMIT) process_batch();
            }
            size_t p = 1;
            while (p < n && (s[p] == ' ' || s[p] == '\t')) ++p;
            size_t e = p;
            while (e < n && s[e] != ' ' && s[e] != '\t') ++e;
            cur.name.assign(s + p, e - p);
            cur.seq.clear();
            in_rec = true;
            if (!ends_nl) skip_hdr_rest = true;
        } else if (in_rec) {
            size_t start = 0;
            while (start < n && (s[start] == ' ' || s[start] == '\t')) ++start;
            while (n > start && (s[n - 1] == ' ' || s[n - 1] == '\t')) --n;
            cur.seq.append(s + start, n - start);
        }
    }
    if (in_rec) {
        batch.push_back(std::move(cur));
    }
    process_batch();
    std::fclose(fp);
    return data;
}

}  // namespace kb
