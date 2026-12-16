// Byte-parity harness for cpp/zerop_feat55.h against a 0PDBv4 gallery.
// Usage: feat55_parity <db_prefix> [max_report] [domain_limit]

#include "../cpp/zerop_ca_d16.h"
#include "../cpp/zerop_feat55.h"

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <omp.h>

struct DbHeader {
    char     magic[8];
    uint32_t n_doms;
    uint32_t n_alignable;
    uint32_t dim;
    uint32_t tier0_dim;
    uint64_t total_res;
    uint32_t max_L;
    uint32_t hash_cap;
    uint64_t names_bytes;
    uint64_t reserved[2];
};
static_assert(sizeof(DbHeader) == 64, "DbHeader must be 64 bytes");

struct DomRec {
    uint64_t res_off;
    uint32_t name_off;
    uint16_t name_len;
    uint16_t L;
    uint32_t flags;
    uint32_t pad[3];
};
static_assert(sizeof(DomRec) == 32, "DomRec must be 32 bytes");

struct MapFile {
    int fd = -1;
    size_t size = 0;
    const uint8_t* data = nullptr;
    ~MapFile() { close(); }
    bool open(const std::string& path, bool required = true) {
        close();
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (required) std::cerr << "cannot open " << path << "\n";
            return false;
        }
        struct stat st{};
        if (::fstat(fd, &st) != 0 || st.st_size < 0) {
            if (required) std::cerr << "cannot stat " << path << "\n";
            return false;
        }
        size = (size_t)st.st_size;
        if (size == 0) {
            data = nullptr;
            return true;
        }
        void* p = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) {
            if (required) std::cerr << "cannot mmap " << path << "\n";
            return false;
        }
        data = (const uint8_t*)p;
        return true;
    }
    void close() {
        if (data && size) ::munmap((void*)data, size);
        if (fd >= 0) ::close(fd);
        data = nullptr; size = 0; fd = -1;
    }
};

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: feat55_parity <db_prefix> [max_report] [domain_limit]\n";
        return 2;
    }
    const std::string prefix = argv[1];
    const int max_report = argc > 2 ? std::atoi(argv[2]) : 10;

    MapFile meta, ca, feat, rscale, segments_file;
    if (!meta.open(prefix + ".meta")) return 1;
    if (!feat.open(prefix + ".feat_u8")) return 1;
    if (!rscale.open(prefix + ".rscale_f32")) return 1;
    if (meta.size < sizeof(DbHeader)) return 1;
    const DbHeader* hdr = (const DbHeader*)meta.data;
    if (std::memcmp(hdr->magic, "0PDBv4", 6) != 0 || hdr->dim != zerop_feat55::DIM) {
        std::cerr << "unsupported .meta\n";
        return 1;
    }
    const uint32_t limit = argc > 3 ? std::min(hdr->n_doms, uint32_t(std::stoul(argv[3]))) : hdr->n_doms;
    const size_t names_offset = sizeof(DbHeader) + size_t(hdr->n_doms) * sizeof(DomRec) +
                                size_t(hdr->hash_cap) * 8;
    if (names_offset > meta.size || hdr->names_bytes > meta.size - names_offset ||
        hdr->total_res > feat.size / zerop_feat55::DIM || hdr->total_res > rscale.size / sizeof(float))
        return 1;
    const DomRec* doms = (const DomRec*)(meta.data + sizeof(DbHeader));

    bool opened_d16 = ca.open(prefix + ".ca_d16", false);
    if (!opened_d16 && !ca.open(prefix + ".ca")) return 1;
    CaD16View view{};
    bool is_d16 = false;
    const float* ca_soa = nullptr;
    if (opened_d16 || ca_d16_has_magic(ca.data, ca.size)) {
        const uint32_t crc = ca_d16_crc32(doms, (size_t)hdr->n_doms * sizeof(DomRec));
        if (!ca_d16_open_view(ca.data, ca.size, hdr->n_doms, hdr->total_res, crc,
                              opened_d16 ? prefix + ".ca_d16" : prefix + ".ca", view)) return 1;
        is_d16 = true;
    } else {
        if (hdr->total_res > ca.size / (3 * sizeof(float))) return 1;
        ca_soa = (const float*)ca.data;
    }
    const int32_t* segment_ids = nullptr;
    if (!view.segment_breaks && segments_file.open(prefix + ".seg_i32", false)) {
        if (segments_file.size % sizeof(int32_t) != 0 ||
            segments_file.size / sizeof(int32_t) != hdr->total_res) {
            std::cerr << "invalid .seg_i32 size\n";
            return 1;
        }
        segment_ids = reinterpret_cast<const int32_t*>(segments_file.data);
    }

    std::vector<uint64_t> byte_bad(hdr->n_doms, 0), rs_bad(hdr->n_doms, 0), bad_rows(hdr->n_doms, 0), scale_bytes(hdr->n_doms, 0);
    std::vector<uint8_t> decoded(hdr->n_doms, 0);
    std::vector<uint64_t> first_bad_row(hdr->n_doms, UINT64_MAX), first_bad_col(hdr->n_doms, UINT64_MAX);
    const auto t0 = std::chrono::steady_clock::now();

    #pragma omp parallel
    {
        zerop_feat55::Workspace ws;
        std::vector<float> dca, f, rs;
        std::vector<int32_t> segments;
        std::vector<uint8_t> u8;
        #pragma omp for schedule(dynamic, 8)
        for (uint32_t di = 0; di < limit; ++di) {
            const DomRec& dr = doms[di];
            if (dr.L == 0 || !(dr.flags & 1u)) continue;
            if (dr.res_off > hdr->total_res || dr.L > hdr->total_res - dr.res_off ||
                uint64_t(dr.name_off) + dr.name_len > hdr->names_bytes) continue;
            const float* ca_p = nullptr;
            if (is_d16) {
                dca.resize((size_t)dr.L * 3);
                if (!ca_d16_decode_soa(view, (uint32_t)di, dr.res_off, dr.L, dca.data())) continue;
                ca_p = dca.data();
            } else {
                ca_p = ca_soa + (size_t)dr.res_off * 3;
            }
            decoded[di] = 1;
            f.resize(size_t(dr.L) * zerop_feat55::DIM);
            rs.resize(dr.L);
            u8.resize(f.size());
            const int32_t* seg = segment_ids ? segment_ids + dr.res_off : nullptr;
            if (view.segment_breaks) {
                segments.resize(dr.L);
                ca_d16_decode_segments(view, dr.res_off, dr.L, segments.data());
                seg = segments.data();
            }
            zerop_feat55::featurize_quantize_ca_soa(ca_p, dr.L, f.data(), u8.data(), rs.data(), ws, seg);
            const uint8_t* ref_u8 = feat.data + (size_t)dr.res_off * zerop_feat55::DIM;
            const float* ref_rs = (const float*)(rscale.data + (size_t)dr.res_off * sizeof(float));
            uint64_t nb = 0, nr = 0;
            for (uint32_t r = 0; r < dr.L; ++r) {
                bool row_bad = false;
                for (int k = 0; k < zerop_feat55::DIM; ++k) {
                    if (u8[(size_t)r * zerop_feat55::DIM + k] != ref_u8[(size_t)r * zerop_feat55::DIM + k]) {
                        ++nb;
                        row_bad = true;
                        if (first_bad_row[di] == UINT64_MAX) {
                            first_bad_row[di] = r;
                            first_bad_col[di] = (uint64_t)k;
                        }
                    }
                }
                if (row_bad) ++nr;
                uint32_t a, b;
                std::memcpy(&a, &rs[r], 4);
                std::memcpy(&b, &ref_rs[r], 4);
                if (a != b) {
                    ++rs_bad[di];
                    for (unsigned shift = 0; shift < 32; shift += 8)
                        scale_bytes[di] += (((a ^ b) >> shift) & 255u) != 0;
                }
            }
            byte_bad[di] = nb;
            bad_rows[di] = nr;
        }
    }

    uint64_t total_byte_bad = 0, total_row_bad = 0, total_rs_bad = 0, dom_bad = 0, alignable = 0, residues = 0;
    uint64_t total_rs_bytes = 0, skipped = 0;
    int reported = 0;
    for (uint32_t di = 0; di < limit; ++di) {
        const DomRec& dr = doms[di];
        if (dr.L == 0 || !(dr.flags & 1u)) continue;
        if (!decoded[di]) { ++skipped; continue; }
        ++alignable;
        residues += dr.L;
        total_byte_bad += byte_bad[di];
        total_row_bad += bad_rows[di];
        total_rs_bad += rs_bad[di];
        total_rs_bytes += scale_bytes[di];
        if (byte_bad[di] || rs_bad[di]) {
            ++dom_bad;
            if (reported < max_report) {
                const std::string name(reinterpret_cast<const char*>(meta.data) + names_offset + dr.name_off, dr.name_len);
                std::cout << "BAD dom=" << di << " name=" << name << " L=" << dr.L
                          << " byte_bad=" << byte_bad[di] << " row_bad=" << bad_rows[di]
                          << " first_row=" << first_bad_row[di] << " first_col=" << first_bad_col[di]
                          << " rs_bad=" << rs_bad[di] << "\n";
                ++reported;
            }
        }
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cout << "FEAT55_PARITY prefix=" << prefix
              << " ca_format=" << (is_d16 ? "ca_d16" : "ca")
              << " domains=" << alignable << " residues=" << residues
              << " byte_mismatches=" << total_byte_bad
              << " bad_rows=" << total_row_bad
              << " bad_domains=" << dom_bad
              << " rscale_bitdiffs=" << total_rs_bad
              << " rscale_byte_mismatches=" << total_rs_bytes
              << " skipped=" << skipped
              << " seconds=" << sec
              << " residues_per_sec=" << (sec > 0.0 ? residues / sec : 0.0)
              << "\n";
    return !skipped && !total_byte_bad && !total_rs_bad &&
           (limit != hdr->n_doms || alignable == hdr->n_alignable) ? 0 : 1;
}
