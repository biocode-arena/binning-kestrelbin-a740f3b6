#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace kb {

struct DepthData {
    int n_samples = 0;
    // Flat arrays of size N * n_samples
    std::vector<float> depths;
    std::vector<float> vars;
    std::vector<float> total_depth;
};

inline DepthData parse_depth_tsv(const std::string& depth_path,
                                 const std::vector<std::string>& contig_names) {
    FILE* fp = std::fopen(depth_path.c_str(), "rb");
    if (!fp) throw std::runtime_error("Cannot open depth.tsv: " + depth_path);

    std::vector<char> io_buf(4 * 1024 * 1024);
    std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());

    const size_t N = contig_names.size();
    std::unordered_map<std::string, int32_t> name_to_id;
    name_to_id.reserve(N * 2 + 16);
    for (size_t i = 0; i < N; ++i) {
        name_to_id[contig_names[i]] = (int32_t)i;
    }

    std::vector<char> line_buf(1 << 20);
    if (!std::fgets(line_buf.data(), (int)line_buf.size(), fp)) {
        std::fclose(fp);
        throw std::runtime_error("Empty depth.tsv: " + depth_path);
    }

    // Count columns in header
    auto split_tabs = [](char* s, std::vector<char*>& cols) {
        cols.clear();
        size_t len = std::strlen(s);
        while (len > 0 && (s[len - 1] == '\n' || s[len - 1] == '\r')) s[--len] = '\0';
        if (len == 0) return;
        char* p = s;
        while (true) {
            cols.push_back(p);
            char* tab = std::strchr(p, '\t');
            if (!tab) break;
            *tab = '\0';
            p = tab + 1;
        }
    };

    std::vector<char*> cols;
    split_tabs(line_buf.data(), cols);
    int ncols = (int)cols.size();

    DepthData dd;
    bool has_var = true;
    if (ncols >= 5) {
        dd.n_samples = (ncols - 3) / 2;
    } else if (ncols == 4) {
        dd.n_samples = 1;
        has_var = false;
    } else if (ncols == 3) {
        dd.n_samples = 1;
        has_var = false;
    } else {
        std::fclose(fp);
        throw std::runtime_error("Malformed depth.tsv header");
    }

    dd.depths.assign(N * (size_t)dd.n_samples, 0.0f);
    dd.vars.assign(N * (size_t)dd.n_samples, 0.0f);
    dd.total_depth.assign(N, 0.0f);

    while (std::fgets(line_buf.data(), (int)line_buf.size(), fp)) {
        split_tabs(line_buf.data(), cols);
        if ((int)cols.size() < 3) continue;
        auto it = name_to_id.find(cols[0]);
        if (it == name_to_id.end()) continue;
        int32_t id = it->second;

        float tot = std::strtof(cols[2], nullptr);
        if (!std::isfinite(tot) || tot < 0.0f) tot = 0.0f;
        dd.total_depth[id] = tot;

        if (ncols >= 5 && has_var) {
            for (int s = 0; s < dd.n_samples; ++s) {
                int c_d = 3 + 2 * s;
                int c_v = 4 + 2 * s;
                float d = (c_d < (int)cols.size()) ? std::strtof(cols[c_d], nullptr) : 0.0f;
                float v = (c_v < (int)cols.size()) ? std::strtof(cols[c_v], nullptr) : 0.0f;
                if (!std::isfinite(d) || d < 0.0f) d = 0.0f;
                if (!std::isfinite(v) || v < 0.0f) v = 0.0f;
                dd.depths[(size_t)id * dd.n_samples + s] = d;
                dd.vars[(size_t)id * dd.n_samples + s] = v;
            }
        } else {
            float d = (cols.size() >= 4) ? std::strtof(cols[3], nullptr) : tot;
            if (!std::isfinite(d) || d < 0.0f) d = 0.0f;
            dd.depths[(size_t)id] = d;
            dd.vars[(size_t)id] = d * 1.25f;
        }
    }

    std::fclose(fp);
    return dd;
}

}  // namespace kb
