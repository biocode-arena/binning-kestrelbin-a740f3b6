#pragma once

#include "ann.hpp"

#include <omp.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace kb {

// ============================================================================
// Pure C++17 Zero-Dependency RFC 1951 (DEFLATE) Inflater for BGZF Blocks
// ============================================================================
namespace inflate_impl {

struct HuffTable {
    static constexpr int MAX_BITS = 15;
    static constexpr int FAST_BITS = 9;
    static constexpr int FAST_MASK = (1 << FAST_BITS) - 1;

    // Fast table entry: bits 0..11 = symbol, bits 12..15 = code length (0 = slow path)
    uint16_t fast[1 << FAST_BITS];
    int count[MAX_BITS + 1];
    int first_code[MAX_BITS + 1];
    int first_sym[MAX_BITS + 1];
    uint16_t syms[320];
    int max_len = 0;

    bool build(const uint8_t* lens, int n_syms) {
        std::memset(count, 0, sizeof(count));
        max_len = 0;
        for (int i = 0; i < n_syms; ++i) {
            int l = lens[i];
            if (l > MAX_BITS) return false;
            if (l > 0) {
                ++count[l];
                if (l > max_len) max_len = l;
            }
        }
        std::memset(fast, 0, sizeof(fast));
        if (max_len == 0) return true;

        int code = 0;
        int sym_off = 0;
        int offsets[MAX_BITS + 1];
        for (int bits = 1; bits <= MAX_BITS; ++bits) {
            code = (code + count[bits - 1]) << 1;
            first_code[bits] = code;
            first_sym[bits] = sym_off;
            offsets[bits] = sym_off;
            sym_off += count[bits];
        }
        // Check over-subscribed tree
        if ((code + count[MAX_BITS]) > (1 << MAX_BITS)) return false;

        for (int i = 0; i < n_syms; ++i) {
            int l = lens[i];
            if (l > 0) {
                int idx = offsets[l]++;
                syms[idx] = (uint16_t)i;
                if (l <= FAST_BITS) {
                    int c = first_code[l] + (idx - first_sym[l]);
                    // Reverse lowest l bits for LSB-first DEFLATE bit stream
                    int rev = 0;
                    for (int b = 0; b < l; ++b) {
                        rev = (rev << 1) | ((c >> b) & 1);
                    }
                    uint16_t entry = (uint16_t)((l << 12) | i);
                    int step = 1 << l;
                    for (int fill = rev; fill < (1 << FAST_BITS); fill += step) {
                        fast[fill] = entry;
                    }
                }
            }
        }
        return true;
    }
};

struct BitReader {
    const uint8_t* ptr;
    const uint8_t* end;
    uint64_t buf = 0;
    int bits = 0;

    BitReader(const uint8_t* p, size_t n) : ptr(p), end(p + n) {}

    inline void refill() {
        while (bits <= 56 && ptr < end) {
            buf |= (uint64_t)(*ptr++) << bits;
            bits += 8;
        }
    }

    inline uint32_t peek(int n) {
        if (bits < n) refill();
        return (uint32_t)(buf & ((1ULL << n) - 1ULL));
    }

    inline uint32_t read_bits(int n) {
        if (n == 0) return 0;
        if (bits < n) refill();
        uint32_t v = (uint32_t)(buf & ((1ULL << n) - 1ULL));
        buf >>= n;
        bits -= n;
        return v;
    }

    inline void align_byte() {
        int drop = bits & 7;
        buf >>= drop;
        bits -= drop;
    }

    inline int decode(const HuffTable& t) {
        if (bits < 15) refill();
        uint16_t f = t.fast[buf & HuffTable::FAST_MASK];
        if (f != 0) {
            int l = f >> 12;
            if (bits < l) return -1;
            buf >>= l;
            bits -= l;
            return f & 0x0FFF;
        }
        // Slow path for codes > FAST_BITS
        int code = 0;
        for (int len = 1; len <= t.max_len; ++len) {
            if (bits == 0) {
                refill();
                if (bits == 0) return -1;
            }
            code = (code << 1) | (int)(buf & 1ULL);
            buf >>= 1;
            --bits;
            int idx = code - t.first_code[len];
            if (idx >= 0 && idx < t.count[len]) {
                return t.syms[t.first_sym[len] + idx];
            }
        }
        return -1;
    }
};

struct FixedTables {
    HuffTable litlen;
    HuffTable dist;
    FixedTables() {
        uint8_t ll[288];
        for (int i = 0; i <= 143; ++i) ll[i] = 8;
        for (int i = 144; i <= 255; ++i) ll[i] = 9;
        for (int i = 256; i <= 279; ++i) ll[i] = 7;
        for (int i = 280; i <= 287; ++i) ll[i] = 8;
        litlen.build(ll, 288);
        uint8_t dl[32];
        std::memset(dl, 5, 32);
        dist.build(dl, 32);
    }
};

inline const FixedTables& get_fixed_tables() {
    static const FixedTables ft;
    return ft;
}

inline bool inflate_raw(const uint8_t* src, size_t src_len,
                        uint8_t* dst, size_t dst_cap, size_t& out_len) {
    static const uint16_t len_base[29] = {
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31,
        35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
    static const uint8_t len_extra[29] = {
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2,
        3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
    static const uint16_t dist_base[30] = {
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193,
        257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
    static const uint8_t dist_extra[30] = {
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6,
        7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};
    static const uint8_t cl_order[19] = {
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};

    BitReader br(src, src_len);
    size_t pos = 0;
    HuffTable dyn_ll, dyn_d;

    while (true) {
        uint32_t bfinal = br.read_bits(1);
        uint32_t btype = br.read_bits(2);
        if (btype == 0) {
            br.align_byte();
            uint32_t len = br.read_bits(16);
            uint32_t nlen = br.read_bits(16);
            if (((len ^ 0xFFFFu) & 0xFFFFu) != nlen) return false;
            if (pos + len > dst_cap) return false;
            // Drain remaining bytes in bit buffer first
            while (len > 0 && br.bits >= 8) {
                dst[pos++] = (uint8_t)br.read_bits(8);
                --len;
            }
            if (br.ptr + len > br.end) return false;
            if (len > 0) {
                std::memcpy(dst + pos, br.ptr, len);
                br.ptr += len;
                pos += len;
            }
        } else if (btype == 1 || btype == 2) {
            const HuffTable* ll_tbl = nullptr;
            const HuffTable* d_tbl = nullptr;
            if (btype == 1) {
                const auto& ft = get_fixed_tables();
                ll_tbl = &ft.litlen;
                d_tbl = &ft.dist;
            } else {
                int hlit = (int)br.read_bits(5) + 257;
                int hdist = (int)br.read_bits(5) + 1;
                int hclen = (int)br.read_bits(4) + 4;
                if (hlit > 286 || hdist > 30) return false;
                uint8_t cl_lens[19];
                std::memset(cl_lens, 0, sizeof(cl_lens));
                for (int i = 0; i < hclen; ++i) {
                    cl_lens[cl_order[i]] = (uint8_t)br.read_bits(3);
                }
                HuffTable cl_tbl;
                if (!cl_tbl.build(cl_lens, 19)) return false;

                uint8_t all_lens[320];
                int total = hlit + hdist;
                int idx = 0;
                while (idx < total) {
                    int sym = br.decode(cl_tbl);
                    if (sym < 0) return false;
                    if (sym < 16) {
                        all_lens[idx++] = (uint8_t)sym;
                    } else if (sym == 16) {
                        if (idx == 0) return false;
                        int rep = (int)br.read_bits(2) + 3;
                        uint8_t prev = all_lens[idx - 1];
                        if (idx + rep > total) return false;
                        while (rep--) all_lens[idx++] = prev;
                    } else if (sym == 17) {
                        int rep = (int)br.read_bits(3) + 3;
                        if (idx + rep > total) return false;
                        while (rep--) all_lens[idx++] = 0;
                    } else if (sym == 18) {
                        int rep = (int)br.read_bits(7) + 11;
                        if (idx + rep > total) return false;
                        while (rep--) all_lens[idx++] = 0;
                    } else {
                        return false;
                    }
                }
                if (!dyn_ll.build(all_lens, hlit)) return false;
                if (!dyn_d.build(all_lens + hlit, hdist)) return false;
                ll_tbl = &dyn_ll;
                d_tbl = &dyn_d;
            }

            while (true) {
                int sym = br.decode(*ll_tbl);
                if (sym < 0) return false;
                if (sym < 256) {
                    if (pos >= dst_cap) return false;
                    dst[pos++] = (uint8_t)sym;
                } else if (sym == 256) {
                    break;
                } else {
                    int li = sym - 257;
                    if (li >= 29) return false;
                    size_t length = len_base[li] + br.read_bits(len_extra[li]);
                    int dsym = br.decode(*d_tbl);
                    if (dsym < 0 || dsym >= 30) return false;
                    size_t distance = dist_base[dsym] + br.read_bits(dist_extra[dsym]);
                    if (distance > pos || pos + length > dst_cap) return false;
                    if (distance >= length) {
                        std::memcpy(dst + pos, dst + pos - distance, length);
                        pos += length;
                    } else {
                        for (size_t k = 0; k < length; ++k) {
                            dst[pos + k] = dst[pos + k - distance];
                        }
                        pos += length;
                    }
                }
            }
        } else {
            return false;
        }
        if (bfinal) break;
    }

    out_len = pos;
    return true;
}

inline uint16_t rd_u16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}
inline uint32_t rd_u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline int32_t rd_i32(const uint8_t* p) {
    int32_t v;
    std::memcpy(&v, p, 4);
    return v;
}
inline uint64_t rd_u64(const uint8_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    return v;
}

// Parse BGZF block header at `blk[0..avail)`: returns total compressed block size,
// payload offset, payload size, and uncompressed ISIZE. Returns false if invalid/truncated.
struct BgzfBlockInfo {
    size_t bsize = 0;       // total compressed block size in bytes
    size_t cdata_off = 0;   // offset of raw DEFLATE stream within block
    size_t cdata_len = 0;   // length of raw DEFLATE stream
    size_t isize = 0;       // expected uncompressed size (<= 65536)
};

inline bool parse_bgzf_header(const uint8_t* blk, size_t avail, BgzfBlockInfo& info) {
    if (avail < 18) return false;
    if (blk[0] != 31 || blk[1] != 139 || blk[2] != 8 || (blk[3] & 4) == 0) return false;
    uint16_t xlen = rd_u16(blk + 10);
    if (12u + xlen + 8u > avail) return false;
    // Search extra subfields for 'B','C' (SLEN=2, BSIZE)
    size_t p = 12;
    size_t xend = 12u + xlen;
    bool found_bc = false;
    uint16_t bsize_m1 = 0;
    while (p + 4 <= xend) {
        uint8_t si1 = blk[p], si2 = blk[p + 1];
        uint16_t slen = rd_u16(blk + p + 2);
        if (p + 4 + slen > xend) return false;
        if (si1 == 'B' && si2 == 'C' && slen == 2) {
            bsize_m1 = rd_u16(blk + p + 4);
            found_bc = true;
            break;
        }
        p += 4 + slen;
    }
    if (!found_bc) return false;
    size_t bsize = (size_t)bsize_m1 + 1;
    if (bsize > avail || bsize < 12u + xlen + 8u) return false;
    info.bsize = bsize;
    info.cdata_off = 12u + xlen;
    info.cdata_len = bsize - info.cdata_off - 8u;
    info.isize = (size_t)rd_u32(blk + bsize - 4);
    if (info.isize > 65536u) return false;
    return true;
}

}  // namespace inflate_impl

// ============================================================================
// Parallel BGZF + .bai Selective Contig-End Paired-End Link Extractor
// ============================================================================
struct ByteRange {
    uint64_t beg_coff;  // compressed BGZF block offset of start
    uint16_t beg_uoff;  // uncompressed offset inside first block
    uint64_t end_coff;  // exclusive compressed offset (after last needed BGZF block)
};

// Parse .bai index to get compressed-byte ranges covering [0, END_WIN] and [L-END_WIN, L] of each ref
inline bool build_bai_end_ranges(const std::string& bai_path,
                                 const std::vector<uint32_t>& ref_lens,
                                 uint64_t bam_file_size,
                                 uint32_t end_win,
                                 std::vector<ByteRange>& out_ranges) {
    FILE* fp = std::fopen(bai_path.c_str(), "rb");
    if (!fp) return false;
    std::fseek(fp, 0, SEEK_END);
    long fsz = std::ftell(fp);
    if (fsz < 8) {
        std::fclose(fp);
        return false;
    }
    std::fseek(fp, 0, SEEK_SET);
    std::vector<uint8_t> buf((size_t)fsz);
    if (std::fread(buf.data(), 1, (size_t)fsz, fp) != (size_t)fsz) {
        std::fclose(fp);
        return false;
    }
    std::fclose(fp);

    using inflate_impl::rd_u32;
    using inflate_impl::rd_u64;

    if (std::memcmp(buf.data(), "BAI\x01", 4) != 0) return false;
    size_t pos = 4;
    uint32_t n_ref = rd_u32(buf.data() + pos);
    pos += 4;
    if (n_ref != ref_lens.size()) return false;

    std::vector<std::pair<uint64_t, uint64_t>> raw_voff_intervals;
    raw_voff_intervals.reserve(n_ref * 2);

    for (uint32_t r = 0; r < n_ref; ++r) {
        if (pos + 4 > buf.size()) return false;
        uint32_t n_bin = rd_u32(buf.data() + pos);
        pos += 4;

        uint64_t min_voff = UINT64_MAX;
        uint64_t max_voff = 0;
        for (uint32_t b = 0; b < n_bin; ++b) {
            if (pos + 8 > buf.size()) return false;
            uint32_t bin_id = rd_u32(buf.data() + pos);
            uint32_t n_chunk = rd_u32(buf.data() + pos + 4);
            pos += 8;
            if (pos + (size_t)n_chunk * 16 > buf.size()) return false;
            if (bin_id != 37450u) {
                for (uint32_t c = 0; c < n_chunk; ++c) {
                    uint64_t cbeg = rd_u64(buf.data() + pos + (size_t)c * 16);
                    uint64_t cend = rd_u64(buf.data() + pos + (size_t)c * 16 + 8);
                    if (cbeg < min_voff) min_voff = cbeg;
                    if (cend > max_voff) max_voff = cend;
                }
            }
            pos += (size_t)n_chunk * 16;
        }

        if (pos + 4 > buf.size()) return false;
        uint32_t n_intv = rd_u32(buf.data() + pos);
        pos += 4;
        if (pos + (size_t)n_intv * 8 > buf.size()) return false;
        const uint8_t* intv_ptr = buf.data() + pos;
        pos += (size_t)n_intv * 8;

        if (min_voff == UINT64_MAX || max_voff <= min_voff) continue;

        uint32_t L = ref_lens[r];
        // For contigs <= 48 kb, linear index (16 kb bins) covers almost the whole contig anyway
        if (L <= 48000u || n_intv < 3) {
            raw_voff_intervals.push_back({min_voff, max_voff});
        } else {
            // Left end [0, end_win]: stops at linear bin 1 (16384 bp)
            uint64_t left_beg = min_voff;
            uint64_t left_end = max_voff;
            if (n_intv > 1) {
                uint64_t v1 = rd_u64(intv_ptr + 8);
                if (v1 > left_beg && v1 < left_end) left_end = v1;
            }
            // Right end [L - end_win, L]: starts at linear bin (L - end_win) >> 14
            uint32_t rpos = (L > end_win + 2000u) ? (L - end_win - 2000u) : 0u;
            uint32_t rbin = rpos >> 14;
            uint64_t right_beg = min_voff;
            if (rbin < n_intv) {
                // Walk backwards to nearest non-zero linear offset if empty
                int k = (int)rbin;
                while (k >= 0 && rd_u64(intv_ptr + (size_t)k * 8) == 0) --k;
                if (k >= 0) right_beg = std::max(min_voff, rd_u64(intv_ptr + (size_t)k * 8));
            }
            if (right_beg <= left_end) {
                raw_voff_intervals.push_back({min_voff, max_voff});
            } else {
                raw_voff_intervals.push_back({left_beg, left_end});
                raw_voff_intervals.push_back({right_beg, max_voff});
            }
        }
    }

    if (raw_voff_intervals.empty()) return true;

    std::sort(raw_voff_intervals.begin(), raw_voff_intervals.end());
    // Convert virtual offsets to compressed byte ranges and coalesce close intervals (within 128 KB)
    out_ranges.clear();
    for (const auto& iv : raw_voff_intervals) {
        uint64_t b_coff = iv.first >> 16;
        uint16_t b_uoff = (uint16_t)(iv.first & 0xFFFFu);
        uint64_t e_coff = (iv.second >> 16) + (((iv.second & 0xFFFFu) > 0) ? 65536ULL : 0ULL);
        if (e_coff > bam_file_size) e_coff = bam_file_size;
        if (b_coff >= bam_file_size) continue;

        if (!out_ranges.empty() && b_coff <= out_ranges.back().end_coff + 131072ULL) {
            if (e_coff > out_ranges.back().end_coff) out_ranges.back().end_coff = e_coff;
        } else {
            out_ranges.push_back({b_coff, b_uoff, e_coff});
        }
    }
    return true;
}

inline std::vector<ExternalLink> extract_bam_pe_links(const std::string& bams_manifest_path,
                                                      const ContigData& cd,
                                                      int n_samples_depth) {
    std::vector<ExternalLink> result;
    if (bams_manifest_path.empty() || bams_manifest_path == "-") return result;

    std::vector<std::string> bam_paths;
    std::error_code ec;
    if (std::filesystem::is_directory(bams_manifest_path, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(bams_manifest_path, ec)) {
            if (entry.is_regular_file(ec)) {
                std::string p = entry.path().string();
                if (p.size() >= 4 && p.compare(p.size() - 4, 4, ".bam") == 0) {
                    bam_paths.push_back(p);
                }
            }
        }
        std::sort(bam_paths.begin(), bam_paths.end());
    } else {
        // Parse bams manifest (paths are relative to manifest's own directory!)
        FILE* mf = std::fopen(bams_manifest_path.c_str(), "rb");
        if (!mf) return result;

        std::string manifest_dir;
        size_t slash = bams_manifest_path.find_last_of('/');
        if (slash != std::string::npos) manifest_dir = bams_manifest_path.substr(0, slash + 1);

        char lbuf[4096];
        while (std::fgets(lbuf, sizeof(lbuf), mf)) {
            size_t n = std::strlen(lbuf);
            while (n > 0 && (lbuf[n - 1] == '\n' || lbuf[n - 1] == '\r' || lbuf[n - 1] == ' ' || lbuf[n - 1] == '\t')) --n;
            lbuf[n] = '\0';
            if (n == 0) continue;
            if (std::strcmp(lbuf, "-") == 0) {
                std::fclose(mf);
                return result;
            }
            if (lbuf[0] == '/') bam_paths.emplace_back(lbuf);
            else bam_paths.emplace_back(manifest_dir + lbuf);
        }
        std::fclose(mf);
    }
    if (bam_paths.empty()) return result;

    // Build contig name -> fasta id map
    const int N_contigs = (int)cd.names.size();
    std::unordered_map<std::string, int32_t> name_to_id;
    name_to_id.reserve((size_t)N_contigs * 2 + 16);
    for (int i = 0; i < N_contigs; ++i) name_to_id[cd.names[i]] = i;

    // Adaptive compressed-byte budget across all BAMs so BAM parsing NEVER bottlenecks huge datasets
    const uint64_t TOTAL_BYTE_BUDGET = (n_samples_depth <= 1 || bam_paths.size() == 1)
                                           ? (2500ULL << 20)   // 2.5 GB for single-BAM ablation (~2s on 8 threads)
                                           : (1500ULL << 20);  // 1.5 GB total across multi-BAMs (~1.5s on 8 threads)
    const uint64_t PER_BAM_BUDGET = std::max<uint64_t>(256ULL << 20, TOTAL_BYTE_BUDGET / bam_paths.size());
    const uint32_t END_WIN = 1200u;

    // Accumulate raw cross-contig end-pair observations:
    // Key encodes (u_id, u_side, v_id, v_side) where u_id < v_id and side in {0=left, 1=right}
    struct EndPairKey {
        uint64_t key;  // (u_end << 32) | v_end where u_end = (u << 1) | side_u
    };
    std::unordered_map<uint64_t, uint32_t> end_pair_counts;
    end_pair_counts.reserve(std::min<size_t>((size_t)N_contigs * 4 + 1024, 1 << 22));

    using inflate_impl::BgzfBlockInfo;
    using inflate_impl::inflate_raw;
    using inflate_impl::parse_bgzf_header;
    using inflate_impl::rd_i32;
    using inflate_impl::rd_u16;
    using inflate_impl::rd_u32;

    uint64_t bytes_read_total = 0;

    for (const std::string& bam_path : bam_paths) {
        if (bytes_read_total >= TOTAL_BYTE_BUDGET) break;

        FILE* fp = std::fopen(bam_path.c_str(), "rb");
        if (!fp) continue;
        fseeko(fp, 0, SEEK_END);
        off_t fsz_l = ftello(fp);
        if (fsz_l < 28) {
            std::fclose(fp);
            continue;
        }
        uint64_t fsz = (uint64_t)fsz_l;
        fseeko(fp, 0, SEEK_SET);

        // 1. Read and decompress BAM header (may span multiple BGZF blocks on 1M-contig assemblies!)
        std::vector<uint8_t> hdr_uncomp;
        hdr_uncomp.reserve(256 * 1024);
        std::vector<uint8_t> blk_buf(65536);
        uint64_t cur_coff = 0;
        size_t hdr_consumed = 0;
        uint32_t n_ref = 0;
        std::vector<int32_t> ref_to_cid;
        std::vector<uint32_t> ref_lens;
        bool hdr_ok = false;

        auto read_one_bgzf = [&](uint64_t offset, std::vector<uint8_t>& out_u, uint64_t& next_off) -> bool {
            uint8_t h18[18];
            if (fseeko(fp, (off_t)offset, SEEK_SET) != 0) return false;
            if (std::fread(h18, 1, 18, fp) != 18) return false;
            if (h18[0] != 31 || h18[1] != 139 || h18[2] != 8 || (h18[3] & 4) == 0) return false;
            uint16_t xlen = rd_u16(h18 + 10);
            if (12u + xlen > 65536u) return false;
            fseeko(fp, (off_t)offset, SEEK_SET);
            size_t peek_n = std::min<size_t>(65536u, (size_t)(fsz - offset));
            if (std::fread(blk_buf.data(), 1, peek_n, fp) < 18) return false;
            BgzfBlockInfo bi;
            if (!parse_bgzf_header(blk_buf.data(), peek_n, bi)) return false;
            size_t old_sz = out_u.size();
            out_u.resize(old_sz + bi.isize);
            size_t got = 0;
            if (bi.isize > 0) {
                if (!inflate_raw(blk_buf.data() + bi.cdata_off, bi.cdata_len,
                                 out_u.data() + old_sz, bi.isize, got) ||
                    got != bi.isize) {
                    return false;
                }
            }
            next_off = offset + bi.bsize;
            return true;
        };

        // Stream BGZF blocks until we have parsed the complete BAM binary header
        int hdr_stage = 0;  // 0=magic+l_text, 1=text+n_ref, 2=refs
        uint32_t l_text = 0;
        uint32_t refs_parsed = 0;
        uint64_t data_start_coff = 0;
        uint16_t data_start_uoff = 0;

        while (cur_coff < fsz) {
            uint64_t block_coff = cur_coff;
            size_t prev_sz = hdr_uncomp.size();
            uint64_t next_off = 0;
            if (!read_one_bgzf(cur_coff, hdr_uncomp, next_off)) break;
            cur_coff = next_off;

            bool need_more = false;
            while (!need_more) {
                if (hdr_stage == 0) {
                    if (hdr_uncomp.size() - hdr_consumed < 8) {
                        need_more = true;
                        break;
                    }
                    if (std::memcmp(hdr_uncomp.data() + hdr_consumed, "BAM\x01", 4) != 0) {
                        hdr_stage = -1;
                        break;
                    }
                    l_text = rd_u32(hdr_uncomp.data() + hdr_consumed + 4);
                    hdr_consumed += 8;
                    hdr_stage = 1;
                } else if (hdr_stage == 1) {
                    if (hdr_uncomp.size() - hdr_consumed < (size_t)l_text + 4) {
                        need_more = true;
                        break;
                    }
                    hdr_consumed += l_text;
                    n_ref = rd_u32(hdr_uncomp.data() + hdr_consumed);
                    hdr_consumed += 4;
                    ref_to_cid.assign(n_ref, -1);
                    ref_lens.assign(n_ref, 0);
                    hdr_stage = 2;
                } else if (hdr_stage == 2) {
                    while (refs_parsed < n_ref) {
                        if (hdr_uncomp.size() - hdr_consumed < 4) {
                            need_more = true;
                            break;
                        }
                        uint32_t l_name = rd_u32(hdr_uncomp.data() + hdr_consumed);
                        if (hdr_uncomp.size() - hdr_consumed < 4 + (size_t)l_name + 4) {
                            need_more = true;
                            break;
                        }
                        const char* rname_p = (const char*)(hdr_uncomp.data() + hdr_consumed + 4);
                        size_t slen = (l_name > 0 && rname_p[l_name - 1] == '\0') ? (l_name - 1) : l_name;
                        std::string rname(rname_p, slen);
                        uint32_t l_ref = rd_u32(hdr_uncomp.data() + hdr_consumed + 4 + l_name);
                        auto it = name_to_id.find(rname);
                        if (it != name_to_id.end()) ref_to_cid[refs_parsed] = it->second;
                        ref_lens[refs_parsed] = l_ref;
                        hdr_consumed += 4 + (size_t)l_name + 4;
                        ++refs_parsed;
                    }
                    if (refs_parsed == n_ref) {
                        hdr_ok = true;
                        if (hdr_consumed >= hdr_uncomp.size()) {
                            data_start_coff = cur_coff;
                            data_start_uoff = 0;
                        } else {
                            data_start_coff = block_coff;
                            data_start_uoff = (uint16_t)(hdr_consumed - prev_sz);
                        }
                        break;
                    }
                } else {
                    break;
                }
            }
            if (hdr_ok || hdr_stage < 0) break;
        }

        if (!hdr_ok || n_ref == 0) {
            std::fclose(fp);
            continue;
        }

        // 2. Build byte ranges via .bai index (skips interiors of long contigs > 48 kb!),
        //    or fall back to full sequential scan starting at (data_start_coff, data_start_uoff).
        std::vector<ByteRange> ranges;
        bool has_bai = build_bai_end_ranges(bam_path + ".bai", ref_lens, fsz, END_WIN, ranges);
        if (!has_bai && bam_path.size() >= 4 && bam_path.compare(bam_path.size() - 4, 4, ".bam") == 0) {
            has_bai = build_bai_end_ranges(bam_path.substr(0, bam_path.size() - 4) + ".bai", ref_lens, fsz, END_WIN, ranges);
        }
        if (!has_bai) {
            ranges.push_back({data_start_coff, data_start_uoff, fsz});
        }
        // Clamp range starts to at least data_start_coff
        for (auto& rg : ranges) {
            if (rg.beg_coff < data_start_coff) {
                rg.beg_coff = data_start_coff;
                rg.beg_uoff = data_start_uoff;
            }
        }

        // 3. Process ranges in 16 MB compressed chunks with parallel BGZF block decompression!
        const size_t CHUNK_COMP_BYTES = 16 * 1024 * 1024;
        std::vector<uint8_t> comp_buf(CHUNK_COMP_BYTES + 131072);
        std::vector<uint8_t> tail_bytes;
        uint64_t bam_bytes_read = 0;

        int nthreads = omp_get_max_threads();
        std::vector<std::unordered_map<uint64_t, uint32_t>> local_maps(nthreads);

        for (const auto& rg : ranges) {
            if (bam_bytes_read >= PER_BAM_BUDGET || bytes_read_total >= TOTAL_BYTE_BUDGET) break;
            if (rg.beg_coff >= rg.end_coff) continue;

            uint64_t cur = rg.beg_coff;
            bool first_block_in_range = true;
            tail_bytes.clear();

            while (cur < rg.end_coff && bam_bytes_read < PER_BAM_BUDGET && bytes_read_total < TOTAL_BYTE_BUDGET) {
                // Read up to CHUNK_COMP_BYTES + 65536 slack (to finish the last BGZF block cleanly)
                uint64_t rem = std::min(rg.end_coff, fsz) - cur;
                uint64_t to_read = std::min<uint64_t>(rem, CHUNK_COMP_BYTES + 65536ULL);
                if (to_read < 18) break;
                if (fseeko(fp, (off_t)cur, SEEK_SET) != 0) break;
                size_t got_bytes = std::fread(comp_buf.data(), 1, (size_t)to_read, fp);
                if (got_bytes < 18) break;

                // Scan complete BGZF blocks inside comp_buf[0..got_bytes)
                struct BlkJob {
                    size_t c_off;
                    size_t cdata_off;
                    size_t cdata_len;
                    size_t u_off;
                    size_t isize;
                };
                std::vector<BlkJob> jobs;
                jobs.reserve(got_bytes / 16000 + 8);
                size_t cpos = 0;
                size_t total_u = 0;
                while (cpos + 18 <= got_bytes) {
                    BgzfBlockInfo bi;
                    if (!parse_bgzf_header(comp_buf.data() + cpos, got_bytes - cpos, bi)) break;
                    jobs.push_back({cpos, cpos + bi.cdata_off, bi.cdata_len, total_u, bi.isize});
                    cpos += bi.bsize;
                    total_u += bi.isize;
                    if (cpos >= CHUNK_COMP_BYTES) break;
                }
                if (jobs.empty()) break;

                cur += cpos;
                bam_bytes_read += cpos;
                bytes_read_total += cpos;

                // Parallel decompress all BGZF blocks in this chunk!
                size_t prefix_sz = tail_bytes.size();
                std::vector<uint8_t> uncomp(prefix_sz + total_u);
                if (prefix_sz > 0) std::memcpy(uncomp.data(), tail_bytes.data(), prefix_sz);
                std::vector<uint8_t> ok_flags(jobs.size(), 1);

                #pragma omp parallel for schedule(dynamic, 8)
                for (size_t j = 0; j < jobs.size(); ++j) {
                    if (jobs[j].isize == 0) continue;
                    size_t out_n = 0;
                    if (!inflate_raw(comp_buf.data() + jobs[j].cdata_off, jobs[j].cdata_len,
                                     uncomp.data() + prefix_sz + jobs[j].u_off, jobs[j].isize, out_n) ||
                        out_n != jobs[j].isize) {
                        ok_flags[j] = 0;
                    }
                }
                bool all_ok = true;
                for (uint8_t f : ok_flags) {
                    if (!f) {
                        all_ok = false;
                        break;
                    }
                }
                if (!all_ok) {
                    tail_bytes.clear();
                    break;
                }

                // Walk BAM alignment records sequentially (super fast: only 32-byte fixed header!)
                size_t upos = 0;
                if (first_block_in_range) {
                    upos = std::min<size_t>(rg.beg_uoff, uncomp.size());
                    first_block_in_range = false;
                }
                auto& lmap = local_maps[0];
                const size_t usz = uncomp.size();
                while (upos + 4 <= usz) {
                    uint32_t bsz = rd_u32(uncomp.data() + upos);
                    if (bsz < 32 || upos + 4 + (size_t)bsz > usz) break;
                    const uint8_t* rec = uncomp.data() + upos + 4;
                    upos += 4 + (size_t)bsz;

                    // BAM core layout:
                    // 0: int32 refID, 4: int32 pos, 8: uint8 l_read_name, 9: uint8 mapq,
                    // 10: uint16 bin, 12: uint16 n_cigar_op, 14: uint16 flag,
                    // 16: uint32 l_seq, 20: int32 next_refID, 24: int32 next_pos, 28: int32 tlen
                    uint16_t flag = rd_u16(rec + 14);
                    // Require paired (1), mapped (!4), mate mapped (!8), primary/clean (!(256|512|1024|2048))
                    if ((flag & 1u) == 0 || (flag & (4u | 8u | 256u | 512u | 1024u | 2048u)) != 0) continue;
                    uint8_t mapq = rec[9];
                    if (mapq < 20) continue;

                    int32_t refID = rd_i32(rec + 0);
                    int32_t nrefID = rd_i32(rec + 20);
                    if (refID < 0 || nrefID < 0 || refID == nrefID) continue;
                    if ((uint32_t)refID >= n_ref || (uint32_t)nrefID >= n_ref) continue;

                    int32_t cid1 = ref_to_cid[refID];
                    int32_t cid2 = ref_to_cid[nrefID];
                    if (cid1 < 0 || cid2 < 0 || cid1 == cid2) continue;

                    int32_t pos1 = rd_i32(rec + 4);
                    int32_t pos2 = rd_i32(rec + 24);
                    uint32_t L1 = ref_lens[refID];
                    uint32_t L2 = ref_lens[nrefID];
                    if (pos1 < 0 || pos2 < 0) continue;

                    bool near_l1 = ((uint32_t)pos1 < END_WIN);
                    bool near_r1 = ((uint32_t)pos1 + END_WIN >= L1);
                    if (!near_l1 && !near_r1) continue;

                    bool near_l2 = ((uint32_t)pos2 < END_WIN);
                    bool near_r2 = ((uint32_t)pos2 + END_WIN >= L2);
                    if (!near_l2 && !near_r2) continue;

                    // Pick closer end for each contig (0 = left, 1 = right)
                    uint32_t side1 = ((uint32_t)pos1 * 2u < L1) ? 0u : 1u;
                    uint32_t side2 = ((uint32_t)pos2 * 2u < L2) ? 0u : 1u;

                    uint32_t e1 = ((uint32_t)cid1 << 1) | side1;
                    uint32_t e2 = ((uint32_t)cid2 << 1) | side2;
                    if (e1 > e2) std::swap(e1, e2);
                    uint64_t key = ((uint64_t)e1 << 32) | e2;
                    lmap[key] += 1;
                }

                // Carry incomplete BAM record tail to next chunk
                tail_bytes.assign(uncomp.begin() + upos, uncomp.end());
            }
        }

        for (const auto& kv : local_maps[0]) {
            end_pair_counts[kv.first] += kv.second;
        }
        std::fclose(fp);
    }

    if (end_pair_counts.empty()) return result;

    // 4. Repeat / Branching-Hub Suppression on the Contig-End Graph!
    // Each cross-contig read pair is counted twice (once at each mate), so raw_obs >= 4 => >= 2 read pairs.
    struct EndEdge {
        uint32_t other_end;
        uint32_t obs;
    };
    std::vector<std::vector<EndEdge>> end_adj((size_t)N_contigs * 2);
    for (const auto& kv : end_pair_counts) {
        if (kv.second < 4u) continue;  // Require >= 2 independent read pairs!
        uint32_t e1 = (uint32_t)(kv.first >> 32);
        uint32_t e2 = (uint32_t)(kv.first & 0xFFFFFFFFu);
        end_adj[e1].push_back({e2, kv.second});
        end_adj[e2].push_back({e1, kv.second});
    }

    // Mark branching repeat ends (degree >= 3 without a single dominant >=80% partner)
    std::vector<uint8_t> end_is_repeat((size_t)N_contigs * 2, 0);
    std::vector<uint32_t> end_dom_partner((size_t)N_contigs * 2, UINT32_MAX);
    for (size_t e = 0; e < end_adj.size(); ++e) {
        if (end_adj[e].size() >= 3) {
            uint64_t tot = 0;
            uint32_t mx = 0, dom = UINT32_MAX;
            for (const auto& x : end_adj[e]) {
                tot += x.obs;
                if (x.obs > mx) {
                    mx = x.obs;
                    dom = x.other_end;
                }
            }
            if ((double)mx < 0.80 * (double)tot) {
                end_is_repeat[e] = 1;
            } else {
                end_dom_partner[e] = dom;
            }
        }
    }

    // Collapse clean end-pair links into contig-pair links (summing valid end pairs)
    std::unordered_map<uint64_t, uint32_t> clean_pairs;
    clean_pairs.reserve(end_pair_counts.size());
    for (const auto& kv : end_pair_counts) {
        if (kv.second < 4u) continue;
        uint32_t e1 = (uint32_t)(kv.first >> 32);
        uint32_t e2 = (uint32_t)(kv.first & 0xFFFFFFFFu);
        if (end_is_repeat[e1] || end_is_repeat[e2]) continue;
        if (end_dom_partner[e1] != UINT32_MAX && end_dom_partner[e1] != e2) continue;
        if (end_dom_partner[e2] != UINT32_MAX && end_dom_partner[e2] != e1) continue;

        int32_t u = (int32_t)(e1 >> 1);
        int32_t v = (int32_t)(e2 >> 1);
        if (u == v) continue;
        if (u > v) std::swap(u, v);
        uint64_t ckey = ((uint64_t)(uint32_t)u << 32) | (uint32_t)v;
        clean_pairs[ckey] += kv.second;
    }

    result.reserve(clean_pairs.size());
    for (const auto& kv : clean_pairs) {
        int32_t u = (int32_t)(kv.first >> 32);
        int32_t v = (int32_t)(kv.first & 0xFFFFFFFFu);
        int32_t pairs = std::max(1, (int32_t)(kv.second / 2u));
        float bonus = std::min(6.0f, 1.8f * std::log1p((float)pairs));
        result.push_back({u, v, bonus, pairs});
    }
    return result;
}

}  // namespace kb
