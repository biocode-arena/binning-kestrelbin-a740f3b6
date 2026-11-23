#include "ann.hpp"
#include "bam_links.hpp"
#include "cluster.hpp"
#include "depth.hpp"
#include "fasta_kmer.hpp"
#include "model.hpp"

#include <omp.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "Usage: %s <contigs.fna> <depth.tsv> <bams_manifest|-> <out.tsv> <threads>\n", argv[0]);
        return 1;
    }

    const std::string fasta_path = argv[1];
    const std::string depth_path = argv[2];
    const std::string bams_path = argv[3];
    const std::string out_path = argv[4];
    int threads = std::max(1, std::atoi(argv[5]));
    omp_set_num_threads(threads);

    auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&]() -> double {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    };

    try {
        kb::ContigData cd = kb::parse_fasta_and_kmers(fasta_path, 500, 40000);
        double t_fasta = elapsed();

        kb::DepthData dd = kb::parse_depth_tsv(depth_path, cd.names);
        double t_depth = elapsed();

        std::vector<kb::ExternalLink> ext_links = kb::extract_bam_pe_links(bams_path, cd, dd.n_samples);
        double t_bam = elapsed();

        kb::BinningModel model = kb::fit_model(cd, dd);
        double t_model = elapsed();

        kb::SparseGraph sg = kb::build_core_graph(cd, model, ext_links);
        double t_graph = elapsed();

        std::vector<int> bins = kb::cluster_and_refine(cd, model, sg, ext_links);
        double t_clust = elapsed();

        FILE* out = std::fopen(out_path.c_str(), "wb");
        if (!out) {
            std::fprintf(stderr, "Cannot open output file: %s\n", out_path.c_str());
            return 1;
        }
        std::vector<char> obuf(4 * 1024 * 1024);
        std::setvbuf(out, obuf.data(), _IOFBF, obuf.size());

        int n_binned = 0;
        int max_bin = 0;
        for (size_t i = 0; i < cd.names.size(); ++i) {
            if (bins[i] > 0) {
                std::fprintf(out, "%s\tbin_%d\n", cd.names[i].c_str(), bins[i]);
                ++n_binned;
                if (bins[i] > max_bin) max_bin = bins[i];
            }
        }
        std::fclose(out);

        std::fprintf(stderr,
                     "[KestrelBin] contigs=%zu total_bp=%llu samples=%d (S_eff=%.2f) plda_dim=%d core=%d pe_links=%zu bins=%d binned=%d | "
                     "fasta=%.2fs depth=%.2fs bam=%.2fs model=%.2fs graph=%.2fs cluster=%.2fs total=%.2fs\n",
                     cd.names.size(), (unsigned long long)cd.total_bp, dd.n_samples, model.s_eff,
                     model.plda_dim, sg.n_nodes, ext_links.size(), max_bin, n_binned,
                     t_fasta, t_depth - t_fasta, t_bam - t_depth, t_model - t_bam,
                     t_graph - t_model, t_clust - t_graph, elapsed());
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "[KestrelBin] ERROR: %s\n", ex.what());
        return 1;
    }

    return 0;
}
