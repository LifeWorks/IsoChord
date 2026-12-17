// True On-Disk (mmap / Zero-RAM-Preload) 0p Tier-0 + Gotoh Smith-Waterman + Stage-3 3D CLI.
// License: MIT (see LICENSE). Composition-bias code and BLOSUM62 tables adapted from MMseqs2 (MIT);
// see THIRD_PARTY_LICENSES.md.
//
// Stage-3 3D rescoring:
//   - --rescore3d (default, pure MIT): sw * sqrt(TM_ms * lrLDDT); see zerop_tm.h.
//   - --rescore3d-legacy (paper v1): Foldseek's lib/tmalign, linked only with -DZEROP_WITH_TMALIGN=ON
//     (parameter_set4search + standard_TMscore + detailed_search_standard stride 40) + all-pair lDDT.
//
// Strictly enforces csls = 0.0 and Stage-2 3D fairness:
//   - Default 3D path: independent scalar O(K^2) CA-only lDDT (Mariani et al. 2013; 15 A inclusion
//     radius, <0.5/<1/<2/<4 A thresholds, full-query neighbor normalization).
//   - Pipeline (independent implementation of standard techniques):
//       1. `createdb`: writes pre-indexed binary DB files once (`Tier-0` fp16 512D +
//          exact 55 B/res uint8 features + fp32 residue scales (.rscale_f32) + 1 B/res AA + fp32 SoA C-alpha
//          coords + static open-addressing hash index).
//       2. `search`: mmaps DB files directly from disk with ZERO gallery RAM preload or float32
//          conversion, executing F16C+AVX2 Tier-0 shortlist retrieval, query-centric OpenMP
//          scheduling, a once-per-query striped query profile (Farrar, Bioinformatics 2007),
//          score-only forward + 180-deg-invariant reverse Farrar int16 passes with a running
//          column-max guard and early reverse termination, and a bounded prefix `[0..bj]` uint8
//          striped traceback before the local `_ca` mmap read.
//
// Build: see ../CMakeLists.txt (cmake -S . -B build && cmake --build build).

#include "zerop_tm.h"  // MIT TM_ms; optional legacy TM-align (CMake option ZEROP_WITH_TMALIGN)
#include "zerop_ca_d16.h"
#include "zerop_feat55.h"
#include "zerop_diag_cpu.h"
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <array>
#include <fstream>
#include <sstream>
#include <iostream>
#include <iomanip>
#include <vector>
#include <string>
#include <unordered_map>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <cstdio>
#include <climits>
#include <cstring>
#include <cstdint>
#include <limits>
#include <random>
#include <atomic>
#include <omp.h>

static const float B62[20][20] = {
#include "blosum62.inc"
};
static const char* B62_ORDER = "ARNDCQEGHILKMFPSTWYV";
static const char* FS_ORDER  = "ACDEFGHIKLMNPQRSTVWY";

static const double PROBM[20][20] = {
    { 3.9291,-0.4085,-1.7534,-0.8639,-2.2101, 0.1596,-1.6251,-1.3218,-0.7340,-1.4646,-0.9353,-1.5307,-0.8143,-0.8040,-1.4135, 1.1158,-0.0454,-0.1894,-2.5269,-1.7640},
    {-0.4085, 8.5821,-3.4600,-3.6125,-2.3755,-2.5004,-2.9878,-1.2277,-3.0363,-1.2775,-1.4198,-2.6598,-2.7952,-2.9019,-3.3892,-0.8750,-0.8667,-0.8077,-2.3041,-2.4071},
    {-1.7534,-3.4600, 5.7742, 1.5103,-3.4839,-1.3135,-1.1189,-3.1212,-0.7018,-3.6057,-3.0585, 1.2717,-1.4801,-0.3134,-1.6058,-0.2610,-1.0507,-3.1426,-4.2143,-3.0650},
    {-0.8639,-3.6125, 1.5103, 4.9028,-3.1924,-2.1102,-0.1177,-3.1944, 0.7753,-2.8465,-1.9980,-0.2680,-1.1162, 1.8546,-0.1154,-0.1469,-0.8633,-2.4423,-2.8354,-2.0205},
    {-2.2101,-2.3755,-3.4839,-3.1924, 6.0461,-3.1074,-1.2342,-0.1609,-3.0787, 0.4148, 0.0126,-2.9940,-3.5973,-3.1644,-2.7863,-2.3690,-2.1076,-0.8490, 0.9176, 2.9391},
    { 0.1596,-2.5004,-1.3135,-2.1102,-3.1074, 5.5633,-2.0409,-3.7249,-1.5280,-3.6270,-2.6766,-0.4228,-2.1335,-1.7852,-2.3041,-0.2925,-1.5754,-3.1387,-2.4915,-3.0398},
    {-1.6251,-2.9878,-1.1189,-0.1177,-1.2342,-2.0409, 7.5111,-3.2316,-0.7210,-2.7867,-1.5513, 0.5785,-2.1609, 0.4480,-0.2499,-0.8816,-1.6859,-3.1175,-2.3422, 1.6926},
    {-1.3218,-1.2277,-3.1212,-3.1944,-0.1609,-3.7249,-3.2316, 3.9985,-2.6701, 1.5216, 1.1268,-3.2170,-2.7567,-2.7696,-2.9902,-2.3482,-0.7176, 2.5470,-2.5805,-1.3314},
    {-0.7340,-3.0363,-0.7018, 0.7753,-3.0787,-1.5280,-0.7210,-2.6701, 4.5046,-2.4468,-1.3547,-0.1790,-1.0136, 1.2726, 2.1087,-0.2034,-0.6696,-2.2624,-2.9564,-1.8200},
    {-1.4646,-1.2775,-3.6057,-2.8465, 0.4148,-3.6270,-2.7867, 1.5216,-2.4468, 3.8494, 1.9918,-3.3789,-2.8601,-2.1339,-2.1546,-2.4426,-1.1975, 0.7884,-1.6319,-1.0621},
    {-0.9353,-1.4198,-3.0585,-1.9980, 0.0126,-2.6766,-1.5513, 1.1268,-1.3547, 1.9918, 5.3926,-2.1509,-2.4764,-0.4210,-1.3671,-1.4809,-0.6663, 0.6872,-1.4248,-0.9949},
    {-1.5307,-2.6598, 1.2717,-0.2680,-2.9940,-0.4228, 0.5785,-3.2170,-0.1790,-3.3789,-2.1509, 5.6532,-2.0004, 0.0017,-0.4398, 0.6009,-0.0461,-2.8763,-3.6959,-2.0818},
    {-0.8143,-2.7952,-1.4801,-1.1162,-3.5973,-2.1335,-2.1609,-2.7567,-1.0136,-2.8601,-2.4764,-2.0004, 7.3646,-1.2819,-2.1086,-0.8090,-1.0753,-2.3487,-3.6542,-2.9198},
    {-0.8040,-2.9019,-0.3134, 1.8546,-3.1644,-1.7852, 0.4480,-2.7696, 1.2726,-2.1339,-0.4210, 0.0017,-1.2819, 5.2851, 0.9828,-0.1011,-0.6753,-2.1984,-1.9465,-1.4211},
    {-1.4135,-3.3892,-1.6058,-0.1154,-2.7863,-2.3041,-0.2499,-2.9902, 2.1087,-2.1546,-1.3671,-0.4398,-2.1086, 0.9828, 5.4735,-0.7648,-1.1223,-2.5026,-2.6794,-1.6939},
    { 1.1158,-0.8750,-0.2610,-0.1469,-2.3690,-0.2925,-0.8816,-2.3482,-0.2034,-2.4426,-1.4809, 0.6009,-0.8090,-0.1011,-0.7648, 3.8844, 1.3811,-1.6462,-2.7519,-1.6858},
    {-0.0454,-0.8667,-1.0507,-0.8633,-2.1076,-1.5754,-1.6859,-0.7176,-0.6696,-1.1975,-0.6663,-0.0461,-1.0753,-0.6753,-1.1223, 1.3811, 4.5453,-0.0555,-2.4289,-1.6060},
    {-0.1894,-0.8077,-3.1426,-2.4423,-0.8490,-3.1387,-3.1175, 2.5470,-2.2624, 0.7884, 0.6872,-2.8763,-2.3487,-2.1984,-2.5026,-1.6462,-0.0555, 3.7689,-2.8343,-1.2075},
    {-2.5269,-2.3041,-4.2143,-2.8354, 0.9176,-2.4915,-2.3422,-2.5805,-2.9564,-1.6319,-1.4248,-3.6959,-3.6542,-1.9465,-2.6794,-2.7519,-2.4289,-2.8343,10.5040, 2.1542},
    {-1.7640,-2.4071,-3.0650,-2.0205, 2.9391,-3.0398, 1.6926,-1.3314,-1.8200,-1.0621,-0.9949,-2.0818,-2.9198,-1.4211,-1.6939,-1.6859,-1.6060,-1.2075, 2.1542, 6.5950}
};

static const double PBACK_RAW[21] = {
    0.07422, 0.02469, 0.05363, 0.05431, 0.04742, 0.07415, 0.02621, 0.06792, 0.05815, 0.09891,
    0.02499, 0.04465, 0.03854, 0.03426, 0.05161, 0.05723, 0.05089, 0.07292, 0.01303, 0.03228, 0.00001
};

static inline short clamp_submat_i16(double v) {
    if (!std::isfinite(v)) return 0;
    double r = (v < 0.0 ? v - 0.5 : v + 0.5);
    if (r > 32767.0) return 32767;
    if (r < -32768.0) return -32768;
    return (short)r;
}

static void build_stock_submat(double bitFactor, short M[21][21], double pBack[21]) {
    const double lam_over_ln2 = 0.34657 / std::log(2.0);
    for (int i = 0; i < 20; i++) pBack[i] = PBACK_RAW[i] * (1.0 - PBACK_RAW[20]);
    pBack[20] = PBACK_RAW[20];
    for (int i = 0; i < 20; i++) {
        for (int j = 0; j < 20; j++) {
            double v = bitFactor * lam_over_ln2 * PROBM[i][j];
            M[i][j] = clamp_submat_i16(v);
        }
    }
    for (int k = 0; k < 21; k++) {
        double v = bitFactor * lam_over_ln2 * (-1.0);
        short sv = clamp_submat_i16(v);
        M[k][20] = sv;
        M[20][k] = sv;
    }
}

static void comp_bias_int8(const int* seq, int N, const short M[21][21], const double pBack[21],
                           float scale, std::vector<float>& out) {
    const int windowSize = 40;
    out.resize(N);
    for (int i = 0; i < N; i++) {
        const int minPos = std::max(0, i - windowSize / 2);
        const int maxPos = std::min(N, i + windowSize / 2);
        const int windowLength = maxPos - minPos;
        int sum = 0;
        const short* row = M[seq[i]];
        for (int j = minPos; j < maxPos; j++) sum += row[seq[j]];
        sum -= row[seq[i]];
        float deltaS = (float)sum / (-1.0f * (float)windowLength);
        for (int a = 0; a < 21; a++) deltaS += (float)(pBack[a] * (float)row[a]);
        float t = scale * deltaS;
        out[i] = (float)((t < 0.0f) ? t - 0.5f : t + 0.5f);
        out[i] = (float)(int)(out[i]);
    }
}

static constexpr int16_t SW_ZERO    = -28000;
static constexpr int16_t SW_NEGINF  = -32000;
static constexpr int16_t SW_SAT_LIM =  32750;
static constexpr int     Q_INT8_MAX =  90; // t_u8 in [0..180], q_s8 in [-90..90] -> max pair 32,400 <= 32,767

static const int LANE_A[8] = {0, 1, 2, 3, 8, 9, 10, 11};
static const int LANE_B[8] = {4, 5, 6, 7, 12, 13, 14, 15};

static inline uint16_t fp32_to_fp16(float f) {
    __m128 vf = _mm_set_ss(f);
    __m128i vh = _mm_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
    return (uint16_t)_mm_extract_epi16(vh, 0);
}

static inline float fp16_to_fp32(uint16_t h) {
    __m128i vh = _mm_cvtsi32_si128((int)h);
    __m128 vf = _mm_cvtph_ps(vh);
    return _mm_cvtss_f32(vf);
}

static inline uint32_t fnv1a_32(const char* s, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h ? h : 1u;
}

struct AlignedBuf {
    void* ptr = nullptr;
    size_t bytes = 0;
    AlignedBuf() = default;
    explicit AlignedBuf(size_t b) { reset(b); }
    ~AlignedBuf() { if (ptr) free(ptr); }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    AlignedBuf(AlignedBuf&& o) noexcept : ptr(o.ptr), bytes(o.bytes) { o.ptr = nullptr; o.bytes = 0; }
    AlignedBuf& operator=(AlignedBuf&& o) noexcept {
        if (this != &o) { if (ptr) free(ptr); ptr = o.ptr; bytes = o.bytes; o.ptr = nullptr; o.bytes = 0; }
        return *this;
    }
    void reset(size_t b) {
        if (ptr) free(ptr);
        bytes = ((b + 63) & ~size_t(63));
        ptr = bytes ? aligned_alloc(64, bytes) : nullptr;
        if (bytes && !ptr) { std::cerr << "aligned_alloc failed\n"; std::exit(1); }
    }
    void ensure(size_t b) {
        if (b > bytes) reset(b);
    }
};

// ============================================================================
// On-Disk Pre-Indexed Database Format (`createdb` & `mmap` `MmapFile`/`MmapDB`)
// ============================================================================
struct DbHeader {
    char     magic[8];      // "0PDBv4\0\0"
    uint32_t n_doms;
    uint32_t n_alignable;
    uint32_t dim;           // 55
    uint32_t tier0_dim;     // 512
    uint64_t total_res;
    uint32_t max_L;
    uint32_t hash_cap;      // power of 2 >= 2 * n_doms
    uint64_t names_bytes;
    uint64_t reserved[2];
};
static_assert(sizeof(DbHeader) == 64, "DbHeader must be 64 bytes");

struct DomRec {
    uint64_t res_off;       // residue offset into .feat_u8, .rscale_f32, .aa, .ca
    uint32_t name_off;      // byte offset into names table inside .meta
    uint16_t name_len;
    uint16_t L;             // 0 if unalignable placeholder
    uint32_t flags;         // bit 0: alignable
    uint32_t pad[3];
};
static_assert(sizeof(DomRec) == 32, "DomRec must be 32 bytes");

struct HashSlot {
    uint32_t hash;
    uint32_t dom_id;        // 0xFFFFFFFFu if empty
};
static_assert(sizeof(HashSlot) == 8, "HashSlot must be 8 bytes");

struct MmapFile {
    int fd = -1;
    size_t size = 0;
    const uint8_t* data = nullptr;

    MmapFile() = default;
    ~MmapFile() { close_map(); }
    MmapFile(const MmapFile&) = delete;
    MmapFile& operator=(const MmapFile&) = delete;

    bool open_map(const std::string& path, bool required = true) {
        close_map();
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            if (required) std::cerr << "ERROR: cannot open " << path << "\n";
            return false;
        }
        struct stat st;
        if (::fstat(fd, &st) != 0) {
            ::close(fd); fd = -1;
            if (required) std::cerr << "ERROR: fstat failed " << path << "\n";
            return false;
        }
        size = (size_t)st.st_size;
        if (size > 0) {
            void* p = ::mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
            if (p == MAP_FAILED) {
                ::close(fd); fd = -1; size = 0;
                if (required) std::cerr << "ERROR: mmap failed " << path << "\n";
                return false;
            }
            data = (const uint8_t*)p;
        }
        return true;
    }

    void close_map() {
        if (data && size > 0) ::munmap((void*)data, size);
        if (fd >= 0) ::close(fd);
        data = nullptr; size = 0; fd = -1;
    }
};

struct MmapDB {
    MmapFile f_meta, f_tier0, f_feat, f_rscale, f_aa, f_ca, f_conf, f_seg;
    const DbHeader* hdr = nullptr;
    const DomRec*   doms = nullptr;
    const HashSlot* htab = nullptr;
    const char*     names_base = nullptr;
    const uint16_t* tier0_fp16 = nullptr;
    const uint8_t*  feat_u8 = nullptr;
    const float*    rscale_f32 = nullptr;
    const uint8_t*  aa_code = nullptr;
    const float*    ca_soa = nullptr;
    const uint8_t*  conf_u8 = nullptr;
    const int32_t*  segment_ids = nullptr;
    bool            ca_is_d16 = false;
    bool            compact_features = false;
    CaD16View       ca_d16;

    bool has_ca() const { return ca_is_d16 || ca_soa != nullptr; }

    void decode_ca_split(uint32_t dom_id, float* ox, float* oy, float* oz) const {
        const DomRec& dr = doms[dom_id];
        if (dr.L == 0) return;
        if (ca_is_d16) {
            if (!ca_d16_decode_split(ca_d16, dom_id, dr.res_off, dr.L, ox, oy, oz)) {
                throw std::runtime_error("corrupt 0PCAD16 coordinates");
            }
        } else {
            const float* ca = ca_soa + dr.res_off * 3;
            std::memcpy(ox, ca, (size_t)dr.L * sizeof(float));
            std::memcpy(oy, ca + dr.L, (size_t)dr.L * sizeof(float));
            std::memcpy(oz, ca + 2 * (size_t)dr.L, (size_t)dr.L * sizeof(float));
        }
    }

    const float* get_ca_ptr(uint32_t dom_id, std::vector<float>& scratch) const {
        const DomRec& dr = doms[dom_id];
        if (!ca_is_d16) return ca_soa + dr.res_off * 3;
        scratch.resize((size_t)dr.L * 3);
        if (dr.L > 0 && !ca_d16_decode_soa(ca_d16, dom_id, dr.res_off, dr.L, scratch.data())) {
            throw std::runtime_error("corrupt 0PCAD16 coordinates");
        }
        return scratch.data();
    }

    bool open(const std::string& prefix, bool need_tier0, bool need_ca, bool need_residues = true) {
        ca_soa = nullptr;
        ca_is_d16 = false;
        compact_features = false;
        segment_ids = nullptr;
        ca_d16 = CaD16View{};
        if (!f_meta.open_map(prefix + ".meta")) return false;
        if (f_meta.size < sizeof(DbHeader)) { std::cerr << "Corrupt .meta\n"; return false; }
        hdr = (const DbHeader*)f_meta.data;
        if (std::memcmp(hdr->magic, "0PDBv4", 6) != 0) {
            std::cerr << "Invalid magic in " << prefix << ".meta\n";
            return false;
        }
        if (hdr->dim == 0 || hdr->dim > 64) {
            std::cerr << "ERROR: unsupported feature dim " << hdr->dim << " (expected 1..64)\n";
            return false;
        }
        if (need_tier0) {
            if (hdr->tier0_dim == 0 || (hdr->tier0_dim % 8) != 0) {
                std::cerr << "ERROR: unsupported tier0_dim " << hdr->tier0_dim << " (expected positive multiple of 8)\n";
                return false;
            }
        } else if (hdr->tier0_dim != 0 && (hdr->tier0_dim % 8) != 0) {
            std::cerr << "ERROR: unsupported tier0_dim " << hdr->tier0_dim << " (expected 0 or multiple of 8)\n";
            return false;
        }
        if (hdr->hash_cap == 0 || (hdr->hash_cap & (hdr->hash_cap - 1)) != 0) {
            std::cerr << "ERROR: invalid hash_cap in " << prefix << ".meta\n";
            return false;
        }
        size_t off_doms  = sizeof(DbHeader);
        size_t off_htab  = off_doms + (size_t)hdr->n_doms * sizeof(DomRec);
        size_t off_names = off_htab + (size_t)hdr->hash_cap * sizeof(HashSlot);
        if (off_names > f_meta.size || (size_t)hdr->names_bytes > f_meta.size - off_names) {
            std::cerr << "ERROR: truncated .meta file: " << prefix << ".meta\n";
            return false;
        }
        doms       = (const DomRec*)(f_meta.data + off_doms);
        htab       = (const HashSlot*)(f_meta.data + off_htab);
        names_base = (const char*)(f_meta.data + off_names);

        uint64_t prev_end = 0;
        for (uint32_t i = 0; i < hdr->n_doms; ++i) {
            const auto& dom = doms[i];
            if (uint64_t(dom.name_off) + dom.name_len > hdr->names_bytes || dom.L > hdr->max_L ||
                dom.res_off > hdr->total_res || dom.L > hdr->total_res - dom.res_off ||
                (dom.L && dom.res_off < prev_end)) {
                std::cerr << "ERROR: invalid domain record " << i << " in " << prefix << ".meta\n";
                return false;
            }
            if (dom.L) prev_end = dom.res_off + dom.L;
        }
        for (uint32_t i = 0; i < hdr->hash_cap; ++i) {
            if (htab[i].dom_id != UINT32_MAX && htab[i].dom_id >= hdr->n_doms) {
                std::cerr << "ERROR: hash slot references out-of-range domain in " << prefix << ".meta\n";
                return false;
            }
        }

        if (need_tier0) {
            if (!f_tier0.open_map(prefix + ".tier0_fp16")) return false;
            size_t need = 0;
            if (!ca_d16_checked_mul(hdr->n_doms, size_t(hdr->tier0_dim) * sizeof(uint16_t), need) ||
                f_tier0.size < need) { std::cerr << "ERROR: truncated .tier0_fp16\n"; return false; }
            tier0_fp16 = (const uint16_t*)f_tier0.data;
        }
        if (need_residues) {
            if (!f_aa.open_map(prefix + ".aa")) return false;
            const bool feat_present = f_feat.open_map(prefix + ".feat_u8", false);
            const bool rs_present = f_rscale.open_map(prefix + ".rscale_f32", false);
            if ((!feat_present && ::access((prefix + ".feat_u8").c_str(), F_OK) == 0) ||
                (!rs_present && ::access((prefix + ".rscale_f32").c_str(), F_OK) == 0)) {
                std::cerr << "ERROR: cannot map feature sidecars for " << prefix << '\n';
                return false;
            }
            if (feat_present != rs_present) {
                std::cerr << "ERROR: .feat_u8 and .rscale_f32 must either both be present or both be absent for " << prefix << "\n";
                return false;
            }
            if (f_aa.size < (size_t)hdr->total_res) {
                std::cerr << "ERROR: truncated DB .aa sidecar file for " << prefix << "\n";
                return false;
            }
            aa_code = f_aa.data;
            if (feat_present) {
                if (f_feat.size / hdr->dim < hdr->total_res ||
                    f_rscale.size / sizeof(float) < hdr->total_res) {
                    std::cerr << "ERROR: truncated DB feature sidecar file for " << prefix << "\n";
                    return false;
                }
                feat_u8    = f_feat.data;
                rscale_f32 = (const float*)f_rscale.data;
            } else {
                compact_features = true;
                f_feat.close_map();
                f_rscale.close_map();
            }
        }
        if (f_conf.open_map(prefix + ".conf_u8", false)) {
            if (f_conf.size != (size_t)hdr->total_res) {
                std::cerr << "ERROR: " << prefix << ".conf_u8 must contain one byte per residue\n";
                return false;
            }
            conf_u8 = f_conf.data;
        }

        if (need_ca || compact_features) {
            std::string ca_path = prefix + ".ca_d16";
            bool opened_d16_ext = f_ca.open_map(ca_path, false);
            if (!opened_d16_ext) {
                ca_path = prefix + ".ca";
                if (!f_ca.open_map(ca_path, true)) return false;
            }
            if (opened_d16_ext || ca_d16_has_magic(f_ca.data, f_ca.size)) {
                const uint32_t doms_crc = ca_d16_crc32(doms, size_t(hdr->n_doms) * sizeof(DomRec));
                if (!ca_d16_open_view(f_ca.data, f_ca.size, hdr->n_doms, hdr->total_res, doms_crc, ca_path, ca_d16))
                    return false;
                ca_is_d16 = true;
            } else {
                size_t need = 0;
                if (!ca_d16_checked_mul((size_t)hdr->total_res, 3u * sizeof(float), need) || f_ca.size < need) {
                    std::cerr << "ERROR: truncated .ca file for " << prefix << "\n";
                    return false;
                }
                ca_soa = (const float*)f_ca.data;
            }
        }
        if (f_ca.fd >= 0 && !ca_d16.segment_breaks && f_seg.open_map(prefix + ".seg_i32", false)) {
            if (f_seg.size % sizeof(int32_t) != 0 || f_seg.size / sizeof(int32_t) != hdr->total_res) {
                std::cerr << "ERROR: " << prefix << ".seg_i32 must contain one int32 per residue\n";
                return false;
            }
            segment_ids = reinterpret_cast<const int32_t*>(f_seg.data);
        }
        if (compact_features && hdr->dim != zerop_feat55::DIM) {
            std::cerr << "ERROR: compact gallery requires 55D ca_reflect features\n";
            return false;
        }
        if (compact_features && !has_ca()) {
            std::cerr << "ERROR: compact gallery " << prefix << " omits .feat_u8/.rscale_f32 but has no .ca_d16/.ca coordinates\n";
            return false;
        }
        return true;
    }

    inline const char* dom_name(uint32_t id) const {
        return names_base + doms[id].name_off;
    }

    int find_name(const char* s, size_t len) const {
        uint32_t h = fnv1a_32(s, len);
        uint32_t mask = hdr->hash_cap - 1;
        uint32_t slot = h & mask;
        while (true) {
            uint32_t id = htab[slot].dom_id;
            if (id == 0xFFFFFFFFu) return -1;
            if (htab[slot].hash == h && doms[id].name_len == len &&
                std::memcmp(names_base + doms[id].name_off, s, len) == 0) {
                return (int)id;
            }
            slot = (slot + 1) & mask;
        }
    }
};

typedef std::vector<std::pair<int,int>> Path;

static inline float dotD_exact(const float* a, const float* b, int D) {
    float s = 0.0f;
    #pragma omp simd reduction(+:s)
    for (int k = 0; k < D; k++) s += a[k] * b[k];
    return s;
}

// ============================================================================
// Scalar fp32 reference Gotoh SW (for --prec fp32 & int16 overflow fallback)
// ============================================================================
template<class ScoringRow>
static float gotohScoreOnlyFp32Rows(ScoringRow scoring_row, const float* row_bias, bool rev_rows,
                                    int n, int m, float gap_open, float gap_extend,
                                    std::vector<float>& Hprev, std::vector<float>& Hcur,
                                    std::vector<float>& Fcol, int& out_bi, int& out_bj) {
    const float NEG = -1e30f;
    const size_t stride = (size_t)m + 1;
    if (Hprev.size() < stride) Hprev.resize(stride);
    if (Hcur.size() < stride) Hcur.resize(stride);
    if (Fcol.size() < stride) Fcol.resize(stride);
    std::fill(Hprev.begin(), Hprev.begin() + stride, 0.0f);
    std::fill(Fcol.begin(), Fcol.begin() + stride, NEG);
    float best = 0.0f;
    int bi = 0, bj = 0;
    for (int i = 1; i <= n; i++) {
        Hcur[0] = 0.0f;
        float E = NEG;
        const int src_row = rev_rows ? (n - i) : (i - 1);
        const auto urow = scoring_row(src_row);
        const float b_i = row_bias ? row_bias[i - 1] : 0.0f;
        for (int j = 1; j <= m; j++) {
            float e_open = Hcur[j - 1] - gap_open;
            float e_ext  = E - gap_extend;
            E = (e_ext > e_open) ? e_ext : e_open;
            float f_open = Hprev[j] - gap_open;
            float f_ext  = Fcol[j] - gap_extend;
            float F = (f_ext > f_open) ? f_ext : f_open;
            Fcol[j] = F;
            float h_diag = Hprev[j - 1] + (urow(j - 1) + b_i);
            float h = 0.0f;
            if (h_diag > h) h = h_diag;
            if (E > h)      h = E;
            if (F > h)      h = F;
            Hcur[j] = h;
            if (h > best) { best = h; bi = i; bj = j; }
        }
        std::swap(Hprev, Hcur);
    }
    out_bi = bi;
    out_bj = bj;
    return best;
}

static float gotohScoreOnlyFp32(const float* u_raw, const float* row_bias, bool rev_rows,
                                int n, int m, float gap_open, float gap_extend,
                                std::vector<float>& Hprev, std::vector<float>& Hcur,
                                std::vector<float>& Fcol, int& out_bi, int& out_bj) {
    auto scoring_row = [=](int i) {
        const float* urow = u_raw + (size_t)i * m;
        return [=](int j) { return urow[j]; };
    };
    return gotohScoreOnlyFp32Rows(scoring_row, row_bias, rev_rows, n, m, gap_open, gap_extend,
                                    Hprev, Hcur, Fcol, out_bi, out_bj);
}

static Path gotohTraceBoundedFp32(const float* u_raw, const float* row_bias,
                                  int max_i, int m, int bi, int bj,
                                  float gap_open, float gap_extend,
                                  std::vector<float>& Hprev, std::vector<float>& Hcur,
                                  std::vector<float>& Fcol, std::vector<unsigned char>& trace) {
    Path path;
    if (bi <= 0 || bj <= 0) return path;
    const float NEG = -1e30f;
    const size_t stride = (size_t)m + 1;
    const size_t need = (size_t)(max_i + 1) * stride;
    if (Hprev.size() < stride) Hprev.resize(stride);
    if (Hcur.size() < stride) Hcur.resize(stride);
    if (Fcol.size() < stride) Fcol.resize(stride);
    if (trace.size() < need) trace.resize(need);
    std::fill(Hprev.begin(), Hprev.begin() + stride, 0.0f);
    std::fill(Fcol.begin(), Fcol.begin() + stride, NEG);
    for (int i = 1; i <= max_i; i++) {
        Hcur[0] = 0.0f;
        float E = NEG;
        const float* urow = u_raw + (size_t)(i - 1) * m;
        const float b_i = row_bias ? row_bias[i - 1] : 0.0f;
        unsigned char* trow = trace.data() + (size_t)i * stride;
        for (int j = 1; j <= m; j++) {
            float e_open = Hcur[j - 1] - gap_open;
            float e_ext  = E - gap_extend;
            unsigned char e_src = (e_ext > e_open) ? 1 : 0;
            E = e_src ? e_ext : e_open;
            float f_open = Hprev[j] - gap_open;
            float f_ext  = Fcol[j] - gap_extend;
            unsigned char f_src = (f_ext > f_open) ? 1 : 0;
            float F = f_src ? f_ext : f_open;
            Fcol[j] = F;
            float h_diag = Hprev[j - 1] + (urow[j - 1] + b_i);
            float h = 0.0f;
            unsigned char h_src = 0;
            if (h_diag > h) { h = h_diag; h_src = 1; }
            if (E > h)      { h = E;      h_src = 2; }
            if (F > h)      { h = F;      h_src = 3; }
            Hcur[j] = h;
            trow[j] = (unsigned char)(h_src | (e_src << 2) | (f_src << 3));
        }
        std::swap(Hprev, Hcur);
    }
    int i = bi, j = bj, state = 0;
    while (i > 0 && j > 0) {
        unsigned char t = trace[(size_t)i * stride + j];
        if (state == 0) {
            unsigned char hs = t & 3;
            if (hs == 0) break;
            if (hs == 1) { path.emplace_back(i - 1, j - 1); i--; j--; }
            else if (hs == 2) state = 1;
            else state = 2;
        } else if (state == 1) {
            unsigned char es = (t >> 2) & 1;
            j--;
            if (es == 0) state = 0;
        } else {
            unsigned char fs = (t >> 3) & 1;
            i--;
            if (fs == 0) state = 0;
        }
    }
    std::reverse(path.begin(), path.end());
    return path;
}

// ============================================================================
// AVX2 + F16C Stage-1 & Query-Striped Farrar Stage-2 Kernels
// ============================================================================
static inline __m256i shift_left_1_epi16(__m256i v, __m256i v_fill) {
    __m256i lo_src = _mm256_permute2x128_si256(v, v_fill, 0x02);
    return _mm256_alignr_epi8(v, lo_src, 14);
}

static inline int16_t hmax_epi16(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i m = _mm_max_epi16(lo, hi);
    m = _mm_max_epi16(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(1, 0, 3, 2)));
    m = _mm_max_epi16(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 3, 0, 1)));
    m = _mm_max_epi16(m, _mm_shufflelo_epi16(m, _MM_SHUFFLE(2, 3, 0, 1)));
    return (int16_t)_mm_extract_epi16(m, 0);
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

// Per-query prepared state (allocated once per OpenMP thread, reused across queries;
// builds the striped query profile and the 3D-rescoring query state once per query).
struct QueryProfile {
    zerop_feat55::RowBuffer feature_buffer;
    int L = 0;
    int segQ = 0;
    int nPairs4 = 14;
    bool has_rev_delta = false;

    std::vector<float> qcx, qcy, qcz;
    std::vector<int>   aa;        // 0..19 (B62_ORDER)
    std::vector<int>   fsaa;      // 0..20 (FS_ORDER)
    std::vector<float> rscale;    // L
    std::vector<float> conf;      // L (decoded .conf_u8 / 255; 1 when absent or disabled)
    bool has_nonunit_conf = false;
    bool all_zero_conf = false;
    float conf_shift_neg = 0.0f;  // -(sw_scale * cos_shift)
    std::vector<int8_t> q_s8_lin; // L * 64
    std::vector<float> bias_fwd;
    std::vector<float> bias_rev;
    std::vector<float> lddt_norm;
    std::vector<int32_t> lddt_row_off; // L + 1 (CSR upper-triangle <15A neighbor graph)
    std::vector<int32_t> lddt_nbr_j;
    std::vector<float>   lddt_nbr_dq;
    std::vector<float>   lddt_norm_lr;   // 1/#(|i-j|>=12 neighbours <15A), inf if none (lrLDDT)
    std::vector<int32_t> lddt_row_lr;    // first CSR edge of row a with j-a>=12
    double               lddt_n_lr = 0;  // number of long-range query pairs (0 -> lrLDDT falls back to lDDT)

    AlignedBuf q_packed_buf;      // segQ * 16 * 2 * 32 bytes (__m256i int8)
    AlignedBuf q_sum90_buf;       // segQ * 2 * 32 bytes (__m256i int32: 90 * sum_k q_s8)
    AlignedBuf q_scale_buf;       // segQ * 2 * 32 bytes (__m256 float: cos_scale * sw_scale * q_rscale [* conf])
    AlignedBuf q_conf_shift_buf;  // segQ * 2 * 32 bytes (__m256 float: sw_scale * cos_shift * conf)
    AlignedBuf q_b62_off_buf;     // 21 * segQ * 2 * 32 bytes (__m256 float: prebuilt AA + shift + bias_fwd)
    AlignedBuf q_rev_delta_buf;   // segQ * 32 bytes (__m256i int16: round(sw_scale * (bias_rev[L-1-i] - bias_fwd[i])))

    void init_from_mmap(const MmapDB& db, uint32_t q_dom, int D,
                        float cos_scale, float cos_shift, float sw_scale,
                        const float aa_pair_tbl[21][21], bool use_fsaa_tbl,
                        bool doBias, bool doRev, bool do3d,
                        const short subM[21][21], const double pBack[21], float comp_bias_scale,
                        const int b62_to_fs[21], bool use_conf = false) {
        const DomRec& dr = db.doms[q_dom];
        L = (int)dr.L;
        segQ = (L + 15) / 16;
        nPairs4 = (D + 3) / 4;

        qcx.resize(L); qcy.resize(L); qcz.resize(L);
        aa.resize(L); fsaa.resize(L); rscale.resize(L); conf.assign(L, 1.0f);
        has_nonunit_conf = false;
        q_s8_lin.assign((size_t)L * 64, 0);

        const auto rows = feature_buffer.get(db, q_dom);
        const uint8_t* f_u8 = rows.features;
        const float* rs_f = rows.scales;
        const uint8_t* aac  = db.aa_code + dr.res_off;
        const uint8_t* qcf  = (use_conf && db.conf_u8) ? (db.conf_u8 + dr.res_off) : nullptr;
        all_zero_conf = qcf != nullptr;

        std::vector<int32_t> qsum90(L, 0);
        for (int i = 0; i < L; i++) {
            uint8_t c = aac[i];
            aa[i]   = (c < 20) ? (int)c : 19;
            fsaa[i] = b62_to_fs[c <= 20 ? c : 20];
            rscale[i] = rs_f[i];
            if (qcf) {
                conf[i] = (float)qcf[i] / 255.0f;
                if (conf[i] != 1.0f) has_nonunit_conf = true;
                if (qcf[i] != 0) all_zero_conf = false;
            }
            int32_t ssum = 0;
            const uint8_t* row = f_u8 + (size_t)i * D;
            int8_t* dst = &q_s8_lin[(size_t)i * 64];
            for (int k = 0; k < D; k++) {
                int qv = (int)row[k] - Q_INT8_MAX;
                dst[k] = (int8_t)qv;
                ssum += qv;
            }
            qsum90[i] = Q_INT8_MAX * ssum;
        }

        if (do3d && db.has_ca()) {
            db.decode_ca_split(q_dom, qcx.data(), qcy.data(), qcz.data());
            lddt_norm.resize(L);
            lddt_row_off.resize(L + 1);
            lddt_nbr_j.clear();
            lddt_nbr_dq.clear();
            std::vector<int> cnts(L, 0);
            for (int a = 0; a < L; a++) {
                lddt_row_off[a] = (int32_t)lddt_nbr_j.size();
                float xa = qcx[a], ya = qcy[a], za = qcz[a];
                for (int b = a + 1; b < L; b++) {
                    float dx = xa - qcx[b], dy = ya - qcy[b], dz = za - qcz[b];
                    float d2 = dx*dx + dy*dy + dz*dz;
                    if (d2 < 225.0f) {
                        float d = std::sqrt(d2);
                        if (d < 15.0f) {
                            cnts[a]++;
                            cnts[b]++;
                            lddt_nbr_j.push_back((int32_t)b);
                            lddt_nbr_dq.push_back(d);
                        }
                    }
                }
            }
            lddt_row_off[L] = (int32_t)lddt_nbr_j.size();
            for (int a = 0; a < L; a++) {
                lddt_norm[a] = cnts[a] ? (1.0f / (float)cnts[a]) : std::numeric_limits<float>::infinity();
            }
            {   // long-range lDDT bookkeeping (same definition as the GPU's per-residue lrLDDT norms)
                std::vector<int> cl(L, 0);
                lddt_row_lr.resize(L);
                lddt_norm_lr.resize(L);
                lddt_n_lr = 0.0;
                for (int a = 0; a < L; a++) {
                    int e = lddt_row_off[a], e1 = lddt_row_off[a + 1];
                    while (e < e1 && lddt_nbr_j[e] - a < 12) e++;
                    lddt_row_lr[a] = e;
                    for (; e < e1; e++) { cl[a]++; cl[lddt_nbr_j[e]]++; lddt_n_lr += 1.0; }
                }
                for (int a = 0; a < L; a++)
                    lddt_norm_lr[a] = cl[a] ? (1.0f / (float)cl[a]) : std::numeric_limits<float>::infinity();
            }
        }

        has_rev_delta = false;
        if (doBias) {
            comp_bias_int8(fsaa.data(), L, subM, pBack, comp_bias_scale, bias_fwd);
            if (doRev) {
                std::vector<int> revseq(L);
                for (int k = 0; k < L; k++) revseq[k] = fsaa[L - 1 - k];
                comp_bias_int8(revseq.data(), L, subM, pBack, comp_bias_scale, bias_rev);
            }
        }

        q_packed_buf.ensure((size_t)segQ * 32 * 32);
        q_sum90_buf.ensure((size_t)segQ * 2 * 32);
        q_scale_buf.ensure((size_t)segQ * 2 * 32);
        q_conf_shift_buf.ensure((size_t)segQ * 2 * 32);
        conf_shift_neg = -(sw_scale * cos_shift);
        q_b62_off_buf.ensure((size_t)42 * segQ * 2 * 32);
        q_rev_delta_buf.ensure((size_t)segQ * 32);

        std::memset(q_packed_buf.ptr, 0, (size_t)segQ * 32 * 32);
        int8_t*  pack_b = (int8_t*)q_packed_buf.ptr;
        int32_t* qsum_p = (int32_t*)q_sum90_buf.ptr;
        float*   qscl_p = (float*)q_scale_buf.ptr;
        float*   qcs_p = (float*)q_conf_shift_buf.ptr;
        const float conf_shift_base = sw_scale * cos_shift;
        int16_t* rdel_p = (int16_t*)q_rev_delta_buf.ptr;

        for (int s = 0; s < segQ; s++) {
            for (int u = 0; u < 8; u++) {
                int iA = LANE_A[u] * segQ + s;
                int iB = LANE_B[u] * segQ + s;
                qsum_p[(2 * s + 0) * 8 + u] = (iA < L) ? qsum90[iA] : 0;
                qsum_p[(2 * s + 1) * 8 + u] = (iB < L) ? qsum90[iB] : 0;
                qscl_p[(2 * s + 0) * 8 + u] = (iA < L) ? (cos_scale * sw_scale * rscale[iA] * (use_conf ? conf[iA] : 1.0f)) : 0.0f;
                qscl_p[(2 * s + 1) * 8 + u] = (iB < L) ? (cos_scale * sw_scale * rscale[iB] * (use_conf ? conf[iB] : 1.0f)) : 0.0f;
                qcs_p[(2 * s + 0) * 8 + u] = (iA < L) ? (conf_shift_base * conf[iA]) : 0.0f;
                qcs_p[(2 * s + 1) * 8 + u] = (iB < L) ? (conf_shift_base * conf[iB]) : 0.0f;
                for (int p = 0; p < 16; p++) {
                    int8_t* dstA = pack_b + ((size_t)s * 32 + 2 * p + 0) * 32 + 4 * u;
                    int8_t* dstB = pack_b + ((size_t)s * 32 + 2 * p + 1) * 32 + 4 * u;
                    if (iA < L) std::memcpy(dstA, &q_s8_lin[(size_t)iA * 64 + 4 * p], 4);
                    if (iB < L) std::memcpy(dstB, &q_s8_lin[(size_t)iB * 64 + 4 * p], 4);
                }
            }
            for (int l = 0; l < 16; l++) {
                int i = l * segQ + s;
                int16_t dv = 0;
                if (doBias && doRev && i < L) {
                    float diff = bias_rev[L - 1 - i] - bias_fwd[i];
                    dv = (int16_t)std::lrintf(sw_scale * diff);
                    if (dv != 0) has_rev_delta = true;
                }
                rdel_p[s * 16 + l] = dv;
            }
        }

        // Prebuild all 21 target-AA striped offset vectors once per query:
        // Zero gathers, zero permutes, zero blends inside the target loop!
        for (int b = 0; b < 21; b++) {
            float* dst_b = (float*)q_b62_off_buf.ptr + (size_t)b * segQ * 16;
            for (int s = 0; s < segQ; s++) {
                for (int u = 0; u < 8; u++) {
                    int iA = LANE_A[u] * segQ + s;
                    int iB = LANE_B[u] * segQ + s;
                    if (iA < L) {
                        int qa = use_fsaa_tbl ? fsaa[iA] : aa[iA];
                        float bf = doBias ? bias_fwd[iA] : 0.0f;
                        dst_b[(2 * s + 0) * 8 + u] = sw_scale * (aa_pair_tbl[qa][b] + cos_shift + bf);
                    } else {
                        dst_b[(2 * s + 0) * 8 + u] = -32000.0f;
                    }
                    if (iB < L) {
                        int qa = use_fsaa_tbl ? fsaa[iB] : aa[iB];
                        float bf = doBias ? bias_fwd[iB] : 0.0f;
                        dst_b[(2 * s + 1) * 8 + u] = sw_scale * (aa_pair_tbl[qa][b] + cos_shift + bf);
                    } else {
                        dst_b[(2 * s + 1) * 8 + u] = -32000.0f;
                    }
                    float* dst_seq = (float*)q_b62_off_buf.ptr + (size_t)(b + 21) * segQ * 16;
                    if (iA < L) {
                        int qa = use_fsaa_tbl ? fsaa[iA] : aa[iA];
                        float bf = doBias ? bias_fwd[iA] : 0.0f;
                        dst_seq[(2 * s + 0) * 8 + u] = sw_scale * (aa_pair_tbl[qa][b] + bf);
                    } else {
                        dst_seq[(2 * s + 0) * 8 + u] = -32000.0f;
                    }
                    if (iB < L) {
                        int qa = use_fsaa_tbl ? fsaa[iB] : aa[iB];
                        float bf = doBias ? bias_fwd[iB] : 0.0f;
                        dst_seq[(2 * s + 1) * 8 + u] = sw_scale * (aa_pair_tbl[qa][b] + bf);
                    } else {
                        dst_seq[(2 * s + 1) * 8 + u] = -32000.0f;
                    }
                }
            }
        }
    }
};


static inline __m256 conf_adjusted_off_avx2(__m256 off, __m256 off_seq, __m256 qcs, float pj, float qneg) {
    const __m256 v_pj = _mm256_set1_ps(pj);
    const __m256 corr = _mm256_fmadd_ps(v_pj, qcs, _mm256_set1_ps(qneg));
    const __m256 offw = _mm256_add_ps(off, corr);
    const __m256 zero = _mm256_setzero_ps();
    const __m256 zmask = _mm256_or_ps(_mm256_cmp_ps(v_pj, zero, _CMP_EQ_OQ),
                                      _mm256_cmp_ps(qcs, zero, _CMP_EQ_OQ));
    return _mm256_blendv_ps(offw, off_seq, zmask);
}

static inline float conf_decode_u8(const uint8_t* conf, int i) {
    return conf ? ((float)conf[i] / 255.0f) : 1.0f;
}

// Build u_striped[m * segQ] directly from mmap'd 55 B/res target features (zero target repacking, zero gather).
static void build_unary_qstriped_mmap_avx2(const QueryProfile& Q,
                                           const uint8_t* __restrict t_feat_u8,
                                           const float* __restrict t_rscale_f,
                                           [[maybe_unused]] const uint8_t* __restrict t_conf_u8,
                                           const uint8_t* __restrict t_aa_code,
                                           bool use_fsaa_tbl,
                                           const int b62_to_fs[21],
                                           int m, int D,
                                           __m256i* __restrict u_striped) {
    const int segQ = Q.segQ;
    const int nPairs4 = Q.nPairs4;
    const __m256i* __restrict q_pack = (const __m256i*)Q.q_packed_buf.ptr;
    const __m256i* __restrict q_qsum = (const __m256i*)Q.q_sum90_buf.ptr;
    const __m256*  __restrict q_scl  = (const __m256*)Q.q_scale_buf.ptr;
    const __m256*  __restrict q_off_base = (const __m256*)Q.q_b62_off_buf.ptr;
    const __m256i v_ones = _mm256_set1_epi16(1);

    alignas(64) uint8_t tj0[64] = {0};
    alignas(64) uint8_t tj1[64] = {0};

    int j = 0;
    if (D == 55) {
        for (; j + 1 < m; j += 2) {
            const uint8_t* tr0 = t_feat_u8 + (size_t)j * 55;
            const uint8_t* tr1 = tr0 + 55;
            const int32_t tail0 = (int32_t)tr0[52] | ((int32_t)tr0[53] << 8) | ((int32_t)tr0[54] << 16);
            const int32_t tail1 = (int32_t)tr1[52] | ((int32_t)tr1[53] << 8) | ((int32_t)tr1[54] << 16);
            const __m256i vtail0 = _mm256_set1_epi32(tail0);
            const __m256i vtail1 = _mm256_set1_epi32(tail1);
            const __m256 v_ts0 = _mm256_set1_ps(t_rscale_f[j]);
            const __m256 v_ts1 = _mm256_set1_ps(t_rscale_f[j + 1]);

            uint8_t c0 = t_aa_code[j], c1 = t_aa_code[j + 1];
            int tb0 = use_fsaa_tbl ? b62_to_fs[c0 <= 20 ? c0 : 20] : ((c0 < 20) ? (int)c0 : 19);
            int tb1 = use_fsaa_tbl ? b62_to_fs[c1 <= 20 ? c1 : 20] : ((c1 < 20) ? (int)c1 : 19);
            const __m256* off0 = q_off_base + (size_t)tb0 * segQ * 2;
            const __m256* off1 = q_off_base + (size_t)tb1 * segQ * 2;

            __m256i* out0 = u_striped + (size_t)j * segQ;
            __m256i* out1 = u_striped + (size_t)(j + 1) * segQ;

            for (int s = 0; s < segQ; s++) {
                __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
                __m256i acc1A = _mm256_setzero_si256(), acc1B = _mm256_setzero_si256();
                const __m256i* qp = q_pack + (size_t)s * 32;
                #pragma GCC unroll 13
                for (int p = 0; p < 13; p++) {
                    const __m256i vqA = qp[2 * p + 0];
                    const __m256i vqB = qp[2 * p + 1];
                    int32_t w0, w1;
                    std::memcpy(&w0, tr0 + 4 * p, 4);
                    std::memcpy(&w1, tr1 + 4 * p, 4);
                    const __m256i vt0 = _mm256_set1_epi32(w0);
                    const __m256i vt1 = _mm256_set1_epi32(w1);
                    acc0A = _mm256_add_epi32(acc0A, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqA), v_ones));
                    acc0B = _mm256_add_epi32(acc0B, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqB), v_ones));
                    acc1A = _mm256_add_epi32(acc1A, _mm256_madd_epi16(_mm256_maddubs_epi16(vt1, vqA), v_ones));
                    acc1B = _mm256_add_epi32(acc1B, _mm256_madd_epi16(_mm256_maddubs_epi16(vt1, vqB), v_ones));
                }
                {
                    const __m256i vqA = qp[26], vqB = qp[27];
                    acc0A = _mm256_add_epi32(acc0A, _mm256_madd_epi16(_mm256_maddubs_epi16(vtail0, vqA), v_ones));
                    acc0B = _mm256_add_epi32(acc0B, _mm256_madd_epi16(_mm256_maddubs_epi16(vtail0, vqB), v_ones));
                    acc1A = _mm256_add_epi32(acc1A, _mm256_madd_epi16(_mm256_maddubs_epi16(vtail1, vqA), v_ones));
                    acc1B = _mm256_add_epi32(acc1B, _mm256_madd_epi16(_mm256_maddubs_epi16(vtail1, vqB), v_ones));
                }
                const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
                const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];

                __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
                __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
                __m256 f0A = _mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), off0[2 * s + 0]);
                __m256 f0B = _mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), off0[2 * s + 1]);
                out0[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f0A), _mm256_cvtps_epi32(f0B));

                __m256 d1A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1A, qsA));
                __m256 d1B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1B, qsB));
                __m256 f1A = _mm256_fmadd_ps(d1A, _mm256_mul_ps(v_ts1, scA), off1[2 * s + 0]);
                __m256 f1B = _mm256_fmadd_ps(d1B, _mm256_mul_ps(v_ts1, scB), off1[2 * s + 1]);
                out1[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f1A), _mm256_cvtps_epi32(f1B));
            }
        }
    }
    for (; j + 1 < m; j += 2) {
        std::memcpy(tj0, t_feat_u8 + (size_t)j * D, (size_t)D);
        std::memcpy(tj1, t_feat_u8 + (size_t)(j + 1) * D, (size_t)D);
        const __m256 v_ts0 = _mm256_set1_ps(t_rscale_f[j]);
        const __m256 v_ts1 = _mm256_set1_ps(t_rscale_f[j + 1]);

        uint8_t c0 = t_aa_code[j], c1 = t_aa_code[j + 1];
        int tb0 = use_fsaa_tbl ? b62_to_fs[c0 <= 20 ? c0 : 20] : ((c0 < 20) ? (int)c0 : 19);
        int tb1 = use_fsaa_tbl ? b62_to_fs[c1 <= 20 ? c1 : 20] : ((c1 < 20) ? (int)c1 : 19);
        const __m256* off0 = q_off_base + (size_t)tb0 * segQ * 2;
        const __m256* off1 = q_off_base + (size_t)tb1 * segQ * 2;

        __m256i* out0 = u_striped + (size_t)j * segQ;
        __m256i* out1 = u_striped + (size_t)(j + 1) * segQ;

        if (nPairs4 == 14) {
            for (int s = 0; s < segQ; s++) {
                __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
                __m256i acc1A = _mm256_setzero_si256(), acc1B = _mm256_setzero_si256();
                const __m256i* qp = q_pack + (size_t)s * 32;
                #pragma GCC unroll 14
                for (int p = 0; p < 14; p++) {
                    const __m256i vqA = qp[2 * p + 0];
                    const __m256i vqB = qp[2 * p + 1];
                    const __m256i vt0 = _mm256_set1_epi32(*(const int32_t*)(tj0 + 4 * p));
                    const __m256i vt1 = _mm256_set1_epi32(*(const int32_t*)(tj1 + 4 * p));
                    acc0A = _mm256_add_epi32(acc0A, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqA), v_ones));
                    acc0B = _mm256_add_epi32(acc0B, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqB), v_ones));
                    acc1A = _mm256_add_epi32(acc1A, _mm256_madd_epi16(_mm256_maddubs_epi16(vt1, vqA), v_ones));
                    acc1B = _mm256_add_epi32(acc1B, _mm256_madd_epi16(_mm256_maddubs_epi16(vt1, vqB), v_ones));
                }
                const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
                const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];

                __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
                __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
                __m256 f0A = _mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), off0[2 * s + 0]);
                __m256 f0B = _mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), off0[2 * s + 1]);
                out0[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f0A), _mm256_cvtps_epi32(f0B));

                __m256 d1A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1A, qsA));
                __m256 d1B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1B, qsB));
                __m256 f1A = _mm256_fmadd_ps(d1A, _mm256_mul_ps(v_ts1, scA), off1[2 * s + 0]);
                __m256 f1B = _mm256_fmadd_ps(d1B, _mm256_mul_ps(v_ts1, scB), off1[2 * s + 1]);
                out1[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f1A), _mm256_cvtps_epi32(f1B));
            }
        } else {
            for (int s = 0; s < segQ; s++) {
                __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
                __m256i acc1A = _mm256_setzero_si256(), acc1B = _mm256_setzero_si256();
                const __m256i* qp = q_pack + (size_t)s * 32;
                for (int p = 0; p < nPairs4; p++) {
                    const __m256i vqA = qp[2 * p + 0];
                    const __m256i vqB = qp[2 * p + 1];
                    const __m256i vt0 = _mm256_set1_epi32(*(const int32_t*)(tj0 + 4 * p));
                    const __m256i vt1 = _mm256_set1_epi32(*(const int32_t*)(tj1 + 4 * p));
                    acc0A = _mm256_add_epi32(acc0A, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqA), v_ones));
                    acc0B = _mm256_add_epi32(acc0B, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqB), v_ones));
                    acc1A = _mm256_add_epi32(acc1A, _mm256_madd_epi16(_mm256_maddubs_epi16(vt1, vqA), v_ones));
                    acc1B = _mm256_add_epi32(acc1B, _mm256_madd_epi16(_mm256_maddubs_epi16(vt1, vqB), v_ones));
                }
                const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
                const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];
                __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
                __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
                out0[s] = _mm256_packs_epi32(
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), off0[2 * s + 0])),
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), off0[2 * s + 1])));
                __m256 d1A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1A, qsA));
                __m256 d1B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1B, qsB));
                out1[s] = _mm256_packs_epi32(
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d1A, _mm256_mul_ps(v_ts1, scA), off1[2 * s + 0])),
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d1B, _mm256_mul_ps(v_ts1, scB), off1[2 * s + 1])));
            }
        }
    }
    for (; j < m; j++) {
        std::memset(tj0, 0, 64);
        std::memcpy(tj0, t_feat_u8 + (size_t)j * D, (size_t)D);
        const __m256 v_ts0 = _mm256_set1_ps(t_rscale_f[j]);
        uint8_t c0 = t_aa_code[j];
        int tb0 = use_fsaa_tbl ? b62_to_fs[c0 <= 20 ? c0 : 20] : ((c0 < 20) ? (int)c0 : 19);
        const __m256* off0 = q_off_base + (size_t)tb0 * segQ * 2;
        __m256i* out0 = u_striped + (size_t)j * segQ;
        for (int s = 0; s < segQ; s++) {
            __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
            const __m256i* qp = q_pack + (size_t)s * 32;
            for (int p = 0; p < nPairs4; p++) {
                const __m256i vqA = qp[2 * p + 0];
                const __m256i vqB = qp[2 * p + 1];
                const __m256i vt0 = _mm256_set1_epi32(*(const int32_t*)(tj0 + 4 * p));
                acc0A = _mm256_add_epi32(acc0A, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqA), v_ones));
                acc0B = _mm256_add_epi32(acc0B, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqB), v_ones));
            }
            const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
            const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];
            __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
            __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
            out0[s] = _mm256_packs_epi32(
                _mm256_cvtps_epi32(_mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), off0[2 * s + 0])),
                _mm256_cvtps_epi32(_mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), off0[2 * s + 1])));
        }
    }
}


static void build_unary_qstriped_mmap_avx2_conf(const QueryProfile& Q,
                                           const uint8_t* __restrict t_feat_u8,
                                           const float* __restrict t_rscale_f,
                                           [[maybe_unused]] const uint8_t* __restrict t_conf_u8,
                                           const uint8_t* __restrict t_aa_code,
                                           bool use_fsaa_tbl,
                                           const int b62_to_fs[21],
                                           int m, int D,
                                           __m256i* __restrict u_striped) {
    const int segQ = Q.segQ;
    const int nPairs4 = Q.nPairs4;
    const __m256i* __restrict q_pack = (const __m256i*)Q.q_packed_buf.ptr;
    const __m256i* __restrict q_qsum = (const __m256i*)Q.q_sum90_buf.ptr;
    const __m256*  __restrict q_scl  = (const __m256*)Q.q_scale_buf.ptr;
    const __m256*  __restrict q_off_base = (const __m256*)Q.q_b62_off_buf.ptr;
    const __m256*  __restrict q_qcs = (const __m256*)Q.q_conf_shift_buf.ptr;
    static thread_local std::vector<float> ts_conf, pj_conf;
    ts_conf.resize((size_t)m);
    pj_conf.resize((size_t)m);
    for (int z = 0; z < m; z++) {
        pj_conf[(size_t)z] = conf_decode_u8(t_conf_u8, z);
        ts_conf[(size_t)z] = t_rscale_f[z] * pj_conf[(size_t)z];
    }
    t_rscale_f = ts_conf.data();
    const __m256i v_ones = _mm256_set1_epi16(1);

    alignas(64) uint8_t tj0[64] = {0};
    alignas(64) uint8_t tj1[64] = {0};

    int j = 0;
    if (D == 55) {
        for (; j + 1 < m; j += 2) {
            const uint8_t* tr0 = t_feat_u8 + (size_t)j * 55;
            const uint8_t* tr1 = tr0 + 55;
            const int32_t tail0 = (int32_t)tr0[52] | ((int32_t)tr0[53] << 8) | ((int32_t)tr0[54] << 16);
            const int32_t tail1 = (int32_t)tr1[52] | ((int32_t)tr1[53] << 8) | ((int32_t)tr1[54] << 16);
            const __m256i vtail0 = _mm256_set1_epi32(tail0);
            const __m256i vtail1 = _mm256_set1_epi32(tail1);
            const __m256 v_ts0 = _mm256_set1_ps(t_rscale_f[j]);
            const __m256 v_ts1 = _mm256_set1_ps(t_rscale_f[j + 1]);

            uint8_t c0 = t_aa_code[j], c1 = t_aa_code[j + 1];
            int tb0 = use_fsaa_tbl ? b62_to_fs[c0 <= 20 ? c0 : 20] : ((c0 < 20) ? (int)c0 : 19);
            int tb1 = use_fsaa_tbl ? b62_to_fs[c1 <= 20 ? c1 : 20] : ((c1 < 20) ? (int)c1 : 19);
            const __m256* off0 = q_off_base + (size_t)tb0 * segQ * 2;
            const __m256* off1 = q_off_base + (size_t)tb1 * segQ * 2;

            __m256i* out0 = u_striped + (size_t)j * segQ;
            __m256i* out1 = u_striped + (size_t)(j + 1) * segQ;

            for (int s = 0; s < segQ; s++) {
                __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
                __m256i acc1A = _mm256_setzero_si256(), acc1B = _mm256_setzero_si256();
                const __m256i* qp = q_pack + (size_t)s * 32;
                #pragma GCC unroll 13
                for (int p = 0; p < 13; p++) {
                    const __m256i vqA = qp[2 * p + 0];
                    const __m256i vqB = qp[2 * p + 1];
                    int32_t w0, w1;
                    std::memcpy(&w0, tr0 + 4 * p, 4);
                    std::memcpy(&w1, tr1 + 4 * p, 4);
                    const __m256i vt0 = _mm256_set1_epi32(w0);
                    const __m256i vt1 = _mm256_set1_epi32(w1);
                    acc0A = _mm256_add_epi32(acc0A, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqA), v_ones));
                    acc0B = _mm256_add_epi32(acc0B, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqB), v_ones));
                    acc1A = _mm256_add_epi32(acc1A, _mm256_madd_epi16(_mm256_maddubs_epi16(vt1, vqA), v_ones));
                    acc1B = _mm256_add_epi32(acc1B, _mm256_madd_epi16(_mm256_maddubs_epi16(vt1, vqB), v_ones));
                }
                {
                    const __m256i vqA = qp[26], vqB = qp[27];
                    acc0A = _mm256_add_epi32(acc0A, _mm256_madd_epi16(_mm256_maddubs_epi16(vtail0, vqA), v_ones));
                    acc0B = _mm256_add_epi32(acc0B, _mm256_madd_epi16(_mm256_maddubs_epi16(vtail0, vqB), v_ones));
                    acc1A = _mm256_add_epi32(acc1A, _mm256_madd_epi16(_mm256_maddubs_epi16(vtail1, vqA), v_ones));
                    acc1B = _mm256_add_epi32(acc1B, _mm256_madd_epi16(_mm256_maddubs_epi16(vtail1, vqB), v_ones));
                }
                const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
                const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];

                __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
                __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
                __m256 f0A = _mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), conf_adjusted_off_avx2(off0[2 * s + 0], off0[(size_t)21 * segQ * 2 + 2 * s + 0], q_qcs[2 * s + 0], pj_conf[(size_t)j], Q.conf_shift_neg));
                __m256 f0B = _mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), conf_adjusted_off_avx2(off0[2 * s + 1], off0[(size_t)21 * segQ * 2 + 2 * s + 1], q_qcs[2 * s + 1], pj_conf[(size_t)j], Q.conf_shift_neg));
                out0[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f0A), _mm256_cvtps_epi32(f0B));

                __m256 d1A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1A, qsA));
                __m256 d1B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1B, qsB));
                __m256 f1A = _mm256_fmadd_ps(d1A, _mm256_mul_ps(v_ts1, scA), conf_adjusted_off_avx2(off1[2 * s + 0], off1[(size_t)21 * segQ * 2 + 2 * s + 0], q_qcs[2 * s + 0], pj_conf[(size_t)j + 1], Q.conf_shift_neg));
                __m256 f1B = _mm256_fmadd_ps(d1B, _mm256_mul_ps(v_ts1, scB), conf_adjusted_off_avx2(off1[2 * s + 1], off1[(size_t)21 * segQ * 2 + 2 * s + 1], q_qcs[2 * s + 1], pj_conf[(size_t)j + 1], Q.conf_shift_neg));
                out1[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f1A), _mm256_cvtps_epi32(f1B));
            }
        }
    }
    for (; j + 1 < m; j += 2) {
        std::memcpy(tj0, t_feat_u8 + (size_t)j * D, (size_t)D);
        std::memcpy(tj1, t_feat_u8 + (size_t)(j + 1) * D, (size_t)D);
        const __m256 v_ts0 = _mm256_set1_ps(t_rscale_f[j]);
        const __m256 v_ts1 = _mm256_set1_ps(t_rscale_f[j + 1]);

        uint8_t c0 = t_aa_code[j], c1 = t_aa_code[j + 1];
        int tb0 = use_fsaa_tbl ? b62_to_fs[c0 <= 20 ? c0 : 20] : ((c0 < 20) ? (int)c0 : 19);
        int tb1 = use_fsaa_tbl ? b62_to_fs[c1 <= 20 ? c1 : 20] : ((c1 < 20) ? (int)c1 : 19);
        const __m256* off0 = q_off_base + (size_t)tb0 * segQ * 2;
        const __m256* off1 = q_off_base + (size_t)tb1 * segQ * 2;

        __m256i* out0 = u_striped + (size_t)j * segQ;
        __m256i* out1 = u_striped + (size_t)(j + 1) * segQ;

        if (nPairs4 == 14) {
            for (int s = 0; s < segQ; s++) {
                __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
                __m256i acc1A = _mm256_setzero_si256(), acc1B = _mm256_setzero_si256();
                const __m256i* qp = q_pack + (size_t)s * 32;
                #pragma GCC unroll 14
                for (int p = 0; p < 14; p++) {
                    const __m256i vqA = qp[2 * p + 0];
                    const __m256i vqB = qp[2 * p + 1];
                    const __m256i vt0 = _mm256_set1_epi32(*(const int32_t*)(tj0 + 4 * p));
                    const __m256i vt1 = _mm256_set1_epi32(*(const int32_t*)(tj1 + 4 * p));
                    acc0A = _mm256_add_epi32(acc0A, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqA), v_ones));
                    acc0B = _mm256_add_epi32(acc0B, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqB), v_ones));
                    acc1A = _mm256_add_epi32(acc1A, _mm256_madd_epi16(_mm256_maddubs_epi16(vt1, vqA), v_ones));
                    acc1B = _mm256_add_epi32(acc1B, _mm256_madd_epi16(_mm256_maddubs_epi16(vt1, vqB), v_ones));
                }
                const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
                const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];

                __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
                __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
                __m256 f0A = _mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), conf_adjusted_off_avx2(off0[2 * s + 0], off0[(size_t)21 * segQ * 2 + 2 * s + 0], q_qcs[2 * s + 0], pj_conf[(size_t)j], Q.conf_shift_neg));
                __m256 f0B = _mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), conf_adjusted_off_avx2(off0[2 * s + 1], off0[(size_t)21 * segQ * 2 + 2 * s + 1], q_qcs[2 * s + 1], pj_conf[(size_t)j], Q.conf_shift_neg));
                out0[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f0A), _mm256_cvtps_epi32(f0B));

                __m256 d1A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1A, qsA));
                __m256 d1B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1B, qsB));
                __m256 f1A = _mm256_fmadd_ps(d1A, _mm256_mul_ps(v_ts1, scA), conf_adjusted_off_avx2(off1[2 * s + 0], off1[(size_t)21 * segQ * 2 + 2 * s + 0], q_qcs[2 * s + 0], pj_conf[(size_t)j + 1], Q.conf_shift_neg));
                __m256 f1B = _mm256_fmadd_ps(d1B, _mm256_mul_ps(v_ts1, scB), conf_adjusted_off_avx2(off1[2 * s + 1], off1[(size_t)21 * segQ * 2 + 2 * s + 1], q_qcs[2 * s + 1], pj_conf[(size_t)j + 1], Q.conf_shift_neg));
                out1[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f1A), _mm256_cvtps_epi32(f1B));
            }
        } else {
            for (int s = 0; s < segQ; s++) {
                __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
                __m256i acc1A = _mm256_setzero_si256(), acc1B = _mm256_setzero_si256();
                const __m256i* qp = q_pack + (size_t)s * 32;
                for (int p = 0; p < nPairs4; p++) {
                    const __m256i vqA = qp[2 * p + 0];
                    const __m256i vqB = qp[2 * p + 1];
                    const __m256i vt0 = _mm256_set1_epi32(*(const int32_t*)(tj0 + 4 * p));
                    const __m256i vt1 = _mm256_set1_epi32(*(const int32_t*)(tj1 + 4 * p));
                    acc0A = _mm256_add_epi32(acc0A, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqA), v_ones));
                    acc0B = _mm256_add_epi32(acc0B, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqB), v_ones));
                    acc1A = _mm256_add_epi32(acc1A, _mm256_madd_epi16(_mm256_maddubs_epi16(vt1, vqA), v_ones));
                    acc1B = _mm256_add_epi32(acc1B, _mm256_madd_epi16(_mm256_maddubs_epi16(vt1, vqB), v_ones));
                }
                const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
                const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];
                __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
                __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
                out0[s] = _mm256_packs_epi32(
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), conf_adjusted_off_avx2(off0[2 * s + 0], off0[(size_t)21 * segQ * 2 + 2 * s + 0], q_qcs[2 * s + 0], pj_conf[(size_t)j], Q.conf_shift_neg))),
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), conf_adjusted_off_avx2(off0[2 * s + 1], off0[(size_t)21 * segQ * 2 + 2 * s + 1], q_qcs[2 * s + 1], pj_conf[(size_t)j], Q.conf_shift_neg))));
                __m256 d1A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1A, qsA));
                __m256 d1B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1B, qsB));
                out1[s] = _mm256_packs_epi32(
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d1A, _mm256_mul_ps(v_ts1, scA), conf_adjusted_off_avx2(off1[2 * s + 0], off1[(size_t)21 * segQ * 2 + 2 * s + 0], q_qcs[2 * s + 0], pj_conf[(size_t)j + 1], Q.conf_shift_neg))),
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d1B, _mm256_mul_ps(v_ts1, scB), conf_adjusted_off_avx2(off1[2 * s + 1], off1[(size_t)21 * segQ * 2 + 2 * s + 1], q_qcs[2 * s + 1], pj_conf[(size_t)j + 1], Q.conf_shift_neg))));
            }
        }
    }
    for (; j < m; j++) {
        std::memset(tj0, 0, 64);
        std::memcpy(tj0, t_feat_u8 + (size_t)j * D, (size_t)D);
        const __m256 v_ts0 = _mm256_set1_ps(t_rscale_f[j]);
        uint8_t c0 = t_aa_code[j];
        int tb0 = use_fsaa_tbl ? b62_to_fs[c0 <= 20 ? c0 : 20] : ((c0 < 20) ? (int)c0 : 19);
        const __m256* off0 = q_off_base + (size_t)tb0 * segQ * 2;
        __m256i* out0 = u_striped + (size_t)j * segQ;
        for (int s = 0; s < segQ; s++) {
            __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
            const __m256i* qp = q_pack + (size_t)s * 32;
            for (int p = 0; p < nPairs4; p++) {
                const __m256i vqA = qp[2 * p + 0];
                const __m256i vqB = qp[2 * p + 1];
                const __m256i vt0 = _mm256_set1_epi32(*(const int32_t*)(tj0 + 4 * p));
                acc0A = _mm256_add_epi32(acc0A, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqA), v_ones));
                acc0B = _mm256_add_epi32(acc0B, _mm256_madd_epi16(_mm256_maddubs_epi16(vt0, vqB), v_ones));
            }
            const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
            const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];
            __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
            __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
            out0[s] = _mm256_packs_epi32(
                _mm256_cvtps_epi32(_mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), conf_adjusted_off_avx2(off0[2 * s + 0], off0[(size_t)21 * segQ * 2 + 2 * s + 0], q_qcs[2 * s + 0], pj_conf[(size_t)j], Q.conf_shift_neg))),
                _mm256_cvtps_epi32(_mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), conf_adjusted_off_avx2(off0[2 * s + 1], off0[(size_t)21 * segQ * 2 + 2 * s + 1], q_qcs[2 * s + 1], pj_conf[(size_t)j], Q.conf_shift_neg))));
        }
    }
}


static inline bool cpu_supports_vnni256() {
#ifdef ZEROP_ENABLE_VNNI256
    return __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512vnni");
#else
    return false;
#endif
}

using UnaryBuildFn = void(*)(const QueryProfile&, const uint8_t*, const float*, const uint8_t*, const uint8_t*,
                             bool, const int[21], int, int, __m256i*);

#ifdef ZEROP_ENABLE_VNNI256
// DB invariant: t_u8 is in [0..180] and q_s8 in [-90..90], so the two-product pairs
// summed by _mm256_maddubs_epi16 are bounded by 2*180*90 = 32,400 <= 32,767.
// Hence _mm256_dpbusd_epi32 is bit-identical to the AVX2 maddubs+madd sequence.
__attribute__((target("avx512f,avx512vl,avx512vnni,prefer-vector-width=256")))
static void build_unary_qstriped_mmap_vnni256(const QueryProfile& Q,
                                              const uint8_t* __restrict t_feat_u8,
                                              const float* __restrict t_rscale_f,
                                              [[maybe_unused]] const uint8_t* __restrict t_conf_u8,
                                              const uint8_t* __restrict t_aa_code,
                                              bool use_fsaa_tbl,
                                              const int b62_to_fs[21],
                                              int m, int D,
                                              __m256i* __restrict u_striped) {
    const int segQ = Q.segQ;
    const int nPairs4 = Q.nPairs4;
    const __m256i* __restrict q_pack = (const __m256i*)Q.q_packed_buf.ptr;
    const __m256i* __restrict q_qsum = (const __m256i*)Q.q_sum90_buf.ptr;
    const __m256*  __restrict q_scl  = (const __m256*)Q.q_scale_buf.ptr;
    const __m256*  __restrict q_off_base = (const __m256*)Q.q_b62_off_buf.ptr;

    alignas(64) uint8_t tj0[64] = {0};
    alignas(64) uint8_t tj1[64] = {0};

    int j = 0;
    if (D == 55) {
        for (; j + 3 < m; j += 4) {
            const uint8_t* tr0 = t_feat_u8 + (size_t)j * 55;
            const uint8_t* tr1 = tr0 + 55;
            const uint8_t* tr2 = tr1 + 55;
            const uint8_t* tr3 = tr2 + 55;
            const int32_t tail0 = (int32_t)tr0[52] | ((int32_t)tr0[53] << 8) | ((int32_t)tr0[54] << 16);
            const int32_t tail1 = (int32_t)tr1[52] | ((int32_t)tr1[53] << 8) | ((int32_t)tr1[54] << 16);
            const int32_t tail2 = (int32_t)tr2[52] | ((int32_t)tr2[53] << 8) | ((int32_t)tr2[54] << 16);
            const int32_t tail3 = (int32_t)tr3[52] | ((int32_t)tr3[53] << 8) | ((int32_t)tr3[54] << 16);
            const __m256i vtail0 = _mm256_set1_epi32(tail0);
            const __m256i vtail1 = _mm256_set1_epi32(tail1);
            const __m256i vtail2 = _mm256_set1_epi32(tail2);
            const __m256i vtail3 = _mm256_set1_epi32(tail3);
            const __m256 v_ts0 = _mm256_set1_ps(t_rscale_f[j]);
            const __m256 v_ts1 = _mm256_set1_ps(t_rscale_f[j + 1]);
            const __m256 v_ts2 = _mm256_set1_ps(t_rscale_f[j + 2]);
            const __m256 v_ts3 = _mm256_set1_ps(t_rscale_f[j + 3]);

            uint8_t c0 = t_aa_code[j], c1 = t_aa_code[j + 1];
            uint8_t c2 = t_aa_code[j + 2], c3 = t_aa_code[j + 3];
            int tb0 = use_fsaa_tbl ? b62_to_fs[c0 <= 20 ? c0 : 20] : ((c0 < 20) ? (int)c0 : 19);
            int tb1 = use_fsaa_tbl ? b62_to_fs[c1 <= 20 ? c1 : 20] : ((c1 < 20) ? (int)c1 : 19);
            int tb2 = use_fsaa_tbl ? b62_to_fs[c2 <= 20 ? c2 : 20] : ((c2 < 20) ? (int)c2 : 19);
            int tb3 = use_fsaa_tbl ? b62_to_fs[c3 <= 20 ? c3 : 20] : ((c3 < 20) ? (int)c3 : 19);
            const __m256* off0 = q_off_base + (size_t)tb0 * segQ * 2;
            const __m256* off1 = q_off_base + (size_t)tb1 * segQ * 2;
            const __m256* off2 = q_off_base + (size_t)tb2 * segQ * 2;
            const __m256* off3 = q_off_base + (size_t)tb3 * segQ * 2;

            __m256i* out0 = u_striped + (size_t)j * segQ;
            __m256i* out1 = u_striped + (size_t)(j + 1) * segQ;
            __m256i* out2 = u_striped + (size_t)(j + 2) * segQ;
            __m256i* out3 = u_striped + (size_t)(j + 3) * segQ;

            for (int s = 0; s < segQ; s++) {
                __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
                __m256i acc1A = _mm256_setzero_si256(), acc1B = _mm256_setzero_si256();
                __m256i acc2A = _mm256_setzero_si256(), acc2B = _mm256_setzero_si256();
                __m256i acc3A = _mm256_setzero_si256(), acc3B = _mm256_setzero_si256();
                const __m256i* qp = q_pack + (size_t)s * 32;
                #pragma GCC unroll 13
                for (int p = 0; p < 13; p++) {
                    const __m256i vqA = qp[2 * p + 0];
                    const __m256i vqB = qp[2 * p + 1];
                    int32_t w0, w1, w2, w3;
                    std::memcpy(&w0, tr0 + 4 * p, 4);
                    std::memcpy(&w1, tr1 + 4 * p, 4);
                    std::memcpy(&w2, tr2 + 4 * p, 4);
                    std::memcpy(&w3, tr3 + 4 * p, 4);
                    const __m256i vt0 = _mm256_set1_epi32(w0);
                    const __m256i vt1 = _mm256_set1_epi32(w1);
                    const __m256i vt2 = _mm256_set1_epi32(w2);
                    const __m256i vt3 = _mm256_set1_epi32(w3);
                    acc0A = _mm256_dpbusd_epi32(acc0A, vt0, vqA);
                    acc0B = _mm256_dpbusd_epi32(acc0B, vt0, vqB);
                    acc1A = _mm256_dpbusd_epi32(acc1A, vt1, vqA);
                    acc1B = _mm256_dpbusd_epi32(acc1B, vt1, vqB);
                    acc2A = _mm256_dpbusd_epi32(acc2A, vt2, vqA);
                    acc2B = _mm256_dpbusd_epi32(acc2B, vt2, vqB);
                    acc3A = _mm256_dpbusd_epi32(acc3A, vt3, vqA);
                    acc3B = _mm256_dpbusd_epi32(acc3B, vt3, vqB);
                }
                {
                    const __m256i vqA = qp[26], vqB = qp[27];
                    acc0A = _mm256_dpbusd_epi32(acc0A, vtail0, vqA);
                    acc0B = _mm256_dpbusd_epi32(acc0B, vtail0, vqB);
                    acc1A = _mm256_dpbusd_epi32(acc1A, vtail1, vqA);
                    acc1B = _mm256_dpbusd_epi32(acc1B, vtail1, vqB);
                    acc2A = _mm256_dpbusd_epi32(acc2A, vtail2, vqA);
                    acc2B = _mm256_dpbusd_epi32(acc2B, vtail2, vqB);
                    acc3A = _mm256_dpbusd_epi32(acc3A, vtail3, vqA);
                    acc3B = _mm256_dpbusd_epi32(acc3B, vtail3, vqB);
                }
                const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
                const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];

                auto pack_col = [&](__m256i accA, __m256i accB, __m256 v_ts, const __m256* off) -> __m256i {
                    __m256 dA = _mm256_cvtepi32_ps(_mm256_sub_epi32(accA, qsA));
                    __m256 dB = _mm256_cvtepi32_ps(_mm256_sub_epi32(accB, qsB));
                    __m256 fA = _mm256_fmadd_ps(dA, _mm256_mul_ps(v_ts, scA), off[2 * s + 0]);
                    __m256 fB = _mm256_fmadd_ps(dB, _mm256_mul_ps(v_ts, scB), off[2 * s + 1]);
                    return _mm256_packs_epi32(_mm256_cvtps_epi32(fA), _mm256_cvtps_epi32(fB));
                };
                out0[s] = pack_col(acc0A, acc0B, v_ts0, off0);
                out1[s] = pack_col(acc1A, acc1B, v_ts1, off1);
                out2[s] = pack_col(acc2A, acc2B, v_ts2, off2);
                out3[s] = pack_col(acc3A, acc3B, v_ts3, off3);
            }
        }
        for (; j + 1 < m; j += 2) {
            const uint8_t* tr0 = t_feat_u8 + (size_t)j * 55;
            const uint8_t* tr1 = tr0 + 55;
            const int32_t tail0 = (int32_t)tr0[52] | ((int32_t)tr0[53] << 8) | ((int32_t)tr0[54] << 16);
            const int32_t tail1 = (int32_t)tr1[52] | ((int32_t)tr1[53] << 8) | ((int32_t)tr1[54] << 16);
            const __m256i vtail0 = _mm256_set1_epi32(tail0);
            const __m256i vtail1 = _mm256_set1_epi32(tail1);
            const __m256 v_ts0 = _mm256_set1_ps(t_rscale_f[j]);
            const __m256 v_ts1 = _mm256_set1_ps(t_rscale_f[j + 1]);

            uint8_t c0 = t_aa_code[j], c1 = t_aa_code[j + 1];
            int tb0 = use_fsaa_tbl ? b62_to_fs[c0 <= 20 ? c0 : 20] : ((c0 < 20) ? (int)c0 : 19);
            int tb1 = use_fsaa_tbl ? b62_to_fs[c1 <= 20 ? c1 : 20] : ((c1 < 20) ? (int)c1 : 19);
            const __m256* off0 = q_off_base + (size_t)tb0 * segQ * 2;
            const __m256* off1 = q_off_base + (size_t)tb1 * segQ * 2;

            __m256i* out0 = u_striped + (size_t)j * segQ;
            __m256i* out1 = u_striped + (size_t)(j + 1) * segQ;

            for (int s = 0; s < segQ; s++) {
                __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
                __m256i acc1A = _mm256_setzero_si256(), acc1B = _mm256_setzero_si256();
                const __m256i* qp = q_pack + (size_t)s * 32;
                #pragma GCC unroll 13
                for (int p = 0; p < 13; p++) {
                    const __m256i vqA = qp[2 * p + 0];
                    const __m256i vqB = qp[2 * p + 1];
                    int32_t w0, w1;
                    std::memcpy(&w0, tr0 + 4 * p, 4);
                    std::memcpy(&w1, tr1 + 4 * p, 4);
                    const __m256i vt0 = _mm256_set1_epi32(w0);
                    const __m256i vt1 = _mm256_set1_epi32(w1);
                    acc0A = _mm256_dpbusd_epi32(acc0A, vt0, vqA);
                    acc0B = _mm256_dpbusd_epi32(acc0B, vt0, vqB);
                    acc1A = _mm256_dpbusd_epi32(acc1A, vt1, vqA);
                    acc1B = _mm256_dpbusd_epi32(acc1B, vt1, vqB);
                }
                {
                    const __m256i vqA = qp[26], vqB = qp[27];
                    acc0A = _mm256_dpbusd_epi32(acc0A, vtail0, vqA);
                    acc0B = _mm256_dpbusd_epi32(acc0B, vtail0, vqB);
                    acc1A = _mm256_dpbusd_epi32(acc1A, vtail1, vqA);
                    acc1B = _mm256_dpbusd_epi32(acc1B, vtail1, vqB);
                }
                const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
                const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];

                __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
                __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
                __m256 f0A = _mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), off0[2 * s + 0]);
                __m256 f0B = _mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), off0[2 * s + 1]);
                out0[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f0A), _mm256_cvtps_epi32(f0B));

                __m256 d1A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1A, qsA));
                __m256 d1B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1B, qsB));
                __m256 f1A = _mm256_fmadd_ps(d1A, _mm256_mul_ps(v_ts1, scA), off1[2 * s + 0]);
                __m256 f1B = _mm256_fmadd_ps(d1B, _mm256_mul_ps(v_ts1, scB), off1[2 * s + 1]);
                out1[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f1A), _mm256_cvtps_epi32(f1B));
            }
        }
    }
    for (; j + 1 < m; j += 2) {
        std::memcpy(tj0, t_feat_u8 + (size_t)j * D, (size_t)D);
        std::memcpy(tj1, t_feat_u8 + (size_t)(j + 1) * D, (size_t)D);
        const __m256 v_ts0 = _mm256_set1_ps(t_rscale_f[j]);
        const __m256 v_ts1 = _mm256_set1_ps(t_rscale_f[j + 1]);

        uint8_t c0 = t_aa_code[j], c1 = t_aa_code[j + 1];
        int tb0 = use_fsaa_tbl ? b62_to_fs[c0 <= 20 ? c0 : 20] : ((c0 < 20) ? (int)c0 : 19);
        int tb1 = use_fsaa_tbl ? b62_to_fs[c1 <= 20 ? c1 : 20] : ((c1 < 20) ? (int)c1 : 19);
        const __m256* off0 = q_off_base + (size_t)tb0 * segQ * 2;
        const __m256* off1 = q_off_base + (size_t)tb1 * segQ * 2;

        __m256i* out0 = u_striped + (size_t)j * segQ;
        __m256i* out1 = u_striped + (size_t)(j + 1) * segQ;

        if (nPairs4 == 14) {
            for (int s = 0; s < segQ; s++) {
                __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
                __m256i acc1A = _mm256_setzero_si256(), acc1B = _mm256_setzero_si256();
                const __m256i* qp = q_pack + (size_t)s * 32;
                #pragma GCC unroll 14
                for (int p = 0; p < 14; p++) {
                    const __m256i vqA = qp[2 * p + 0];
                    const __m256i vqB = qp[2 * p + 1];
                    const __m256i vt0 = _mm256_set1_epi32(*(const int32_t*)(tj0 + 4 * p));
                    const __m256i vt1 = _mm256_set1_epi32(*(const int32_t*)(tj1 + 4 * p));
                    acc0A = _mm256_dpbusd_epi32(acc0A, vt0, vqA);
                    acc0B = _mm256_dpbusd_epi32(acc0B, vt0, vqB);
                    acc1A = _mm256_dpbusd_epi32(acc1A, vt1, vqA);
                    acc1B = _mm256_dpbusd_epi32(acc1B, vt1, vqB);
                }
                const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
                const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];

                __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
                __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
                __m256 f0A = _mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), off0[2 * s + 0]);
                __m256 f0B = _mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), off0[2 * s + 1]);
                out0[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f0A), _mm256_cvtps_epi32(f0B));

                __m256 d1A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1A, qsA));
                __m256 d1B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1B, qsB));
                __m256 f1A = _mm256_fmadd_ps(d1A, _mm256_mul_ps(v_ts1, scA), off1[2 * s + 0]);
                __m256 f1B = _mm256_fmadd_ps(d1B, _mm256_mul_ps(v_ts1, scB), off1[2 * s + 1]);
                out1[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f1A), _mm256_cvtps_epi32(f1B));
            }
        } else {
            for (int s = 0; s < segQ; s++) {
                __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
                __m256i acc1A = _mm256_setzero_si256(), acc1B = _mm256_setzero_si256();
                const __m256i* qp = q_pack + (size_t)s * 32;
                for (int p = 0; p < nPairs4; p++) {
                    const __m256i vqA = qp[2 * p + 0];
                    const __m256i vqB = qp[2 * p + 1];
                    const __m256i vt0 = _mm256_set1_epi32(*(const int32_t*)(tj0 + 4 * p));
                    const __m256i vt1 = _mm256_set1_epi32(*(const int32_t*)(tj1 + 4 * p));
                    acc0A = _mm256_dpbusd_epi32(acc0A, vt0, vqA);
                    acc0B = _mm256_dpbusd_epi32(acc0B, vt0, vqB);
                    acc1A = _mm256_dpbusd_epi32(acc1A, vt1, vqA);
                    acc1B = _mm256_dpbusd_epi32(acc1B, vt1, vqB);
                }
                const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
                const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];
                __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
                __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
                out0[s] = _mm256_packs_epi32(
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), off0[2 * s + 0])),
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), off0[2 * s + 1])));
                __m256 d1A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1A, qsA));
                __m256 d1B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1B, qsB));
                out1[s] = _mm256_packs_epi32(
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d1A, _mm256_mul_ps(v_ts1, scA), off1[2 * s + 0])),
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d1B, _mm256_mul_ps(v_ts1, scB), off1[2 * s + 1])));
            }
        }
    }
    for (; j < m; j++) {
        std::memset(tj0, 0, 64);
        std::memcpy(tj0, t_feat_u8 + (size_t)j * D, (size_t)D);
        const __m256 v_ts0 = _mm256_set1_ps(t_rscale_f[j]);
        uint8_t c0 = t_aa_code[j];
        int tb0 = use_fsaa_tbl ? b62_to_fs[c0 <= 20 ? c0 : 20] : ((c0 < 20) ? (int)c0 : 19);
        const __m256* off0 = q_off_base + (size_t)tb0 * segQ * 2;
        __m256i* out0 = u_striped + (size_t)j * segQ;
        for (int s = 0; s < segQ; s++) {
            __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
            const __m256i* qp = q_pack + (size_t)s * 32;
            for (int p = 0; p < nPairs4; p++) {
                const __m256i vqA = qp[2 * p + 0];
                const __m256i vqB = qp[2 * p + 1];
                const __m256i vt0 = _mm256_set1_epi32(*(const int32_t*)(tj0 + 4 * p));
                acc0A = _mm256_dpbusd_epi32(acc0A, vt0, vqA);
                acc0B = _mm256_dpbusd_epi32(acc0B, vt0, vqB);
            }
            const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
            const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];
            __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
            __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
            out0[s] = _mm256_packs_epi32(
                _mm256_cvtps_epi32(_mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), off0[2 * s + 0])),
                _mm256_cvtps_epi32(_mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), off0[2 * s + 1])));
        }
    }
}

__attribute__((target("avx512f,avx512vl,avx512vnni,prefer-vector-width=256")))
static void build_unary_qstriped_mmap_vnni256_conf(const QueryProfile& Q,
                                              const uint8_t* __restrict t_feat_u8,
                                              const float* __restrict t_rscale_f,
                                              [[maybe_unused]] const uint8_t* __restrict t_conf_u8,
                                              const uint8_t* __restrict t_aa_code,
                                              bool use_fsaa_tbl,
                                              const int b62_to_fs[21],
                                              int m, int D,
                                              __m256i* __restrict u_striped) {
    const int segQ = Q.segQ;
    const int nPairs4 = Q.nPairs4;
    const __m256i* __restrict q_pack = (const __m256i*)Q.q_packed_buf.ptr;
    const __m256i* __restrict q_qsum = (const __m256i*)Q.q_sum90_buf.ptr;
    const __m256*  __restrict q_scl  = (const __m256*)Q.q_scale_buf.ptr;
    const __m256*  __restrict q_off_base = (const __m256*)Q.q_b62_off_buf.ptr;
    const __m256*  __restrict q_qcs = (const __m256*)Q.q_conf_shift_buf.ptr;
    static thread_local std::vector<float> ts_conf, pj_conf;
    ts_conf.resize((size_t)m);
    pj_conf.resize((size_t)m);
    for (int z = 0; z < m; z++) {
        pj_conf[(size_t)z] = conf_decode_u8(t_conf_u8, z);
        ts_conf[(size_t)z] = t_rscale_f[z] * pj_conf[(size_t)z];
    }
    t_rscale_f = ts_conf.data();

    alignas(64) uint8_t tj0[64] = {0};
    alignas(64) uint8_t tj1[64] = {0};

    int j = 0;
    if (D == 55) {
        for (; j + 3 < m; j += 4) {
            const uint8_t* tr0 = t_feat_u8 + (size_t)j * 55;
            const uint8_t* tr1 = tr0 + 55;
            const uint8_t* tr2 = tr1 + 55;
            const uint8_t* tr3 = tr2 + 55;
            const int32_t tail0 = (int32_t)tr0[52] | ((int32_t)tr0[53] << 8) | ((int32_t)tr0[54] << 16);
            const int32_t tail1 = (int32_t)tr1[52] | ((int32_t)tr1[53] << 8) | ((int32_t)tr1[54] << 16);
            const int32_t tail2 = (int32_t)tr2[52] | ((int32_t)tr2[53] << 8) | ((int32_t)tr2[54] << 16);
            const int32_t tail3 = (int32_t)tr3[52] | ((int32_t)tr3[53] << 8) | ((int32_t)tr3[54] << 16);
            const __m256i vtail0 = _mm256_set1_epi32(tail0);
            const __m256i vtail1 = _mm256_set1_epi32(tail1);
            const __m256i vtail2 = _mm256_set1_epi32(tail2);
            const __m256i vtail3 = _mm256_set1_epi32(tail3);
            const __m256 v_ts0 = _mm256_set1_ps(t_rscale_f[j]);
            const __m256 v_ts1 = _mm256_set1_ps(t_rscale_f[j + 1]);
            const __m256 v_ts2 = _mm256_set1_ps(t_rscale_f[j + 2]);
            const __m256 v_ts3 = _mm256_set1_ps(t_rscale_f[j + 3]);

            uint8_t c0 = t_aa_code[j], c1 = t_aa_code[j + 1];
            uint8_t c2 = t_aa_code[j + 2], c3 = t_aa_code[j + 3];
            int tb0 = use_fsaa_tbl ? b62_to_fs[c0 <= 20 ? c0 : 20] : ((c0 < 20) ? (int)c0 : 19);
            int tb1 = use_fsaa_tbl ? b62_to_fs[c1 <= 20 ? c1 : 20] : ((c1 < 20) ? (int)c1 : 19);
            int tb2 = use_fsaa_tbl ? b62_to_fs[c2 <= 20 ? c2 : 20] : ((c2 < 20) ? (int)c2 : 19);
            int tb3 = use_fsaa_tbl ? b62_to_fs[c3 <= 20 ? c3 : 20] : ((c3 < 20) ? (int)c3 : 19);
            const __m256* off0 = q_off_base + (size_t)tb0 * segQ * 2;
            const __m256* off1 = q_off_base + (size_t)tb1 * segQ * 2;
            const __m256* off2 = q_off_base + (size_t)tb2 * segQ * 2;
            const __m256* off3 = q_off_base + (size_t)tb3 * segQ * 2;

            __m256i* out0 = u_striped + (size_t)j * segQ;
            __m256i* out1 = u_striped + (size_t)(j + 1) * segQ;
            __m256i* out2 = u_striped + (size_t)(j + 2) * segQ;
            __m256i* out3 = u_striped + (size_t)(j + 3) * segQ;

            for (int s = 0; s < segQ; s++) {
                __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
                __m256i acc1A = _mm256_setzero_si256(), acc1B = _mm256_setzero_si256();
                __m256i acc2A = _mm256_setzero_si256(), acc2B = _mm256_setzero_si256();
                __m256i acc3A = _mm256_setzero_si256(), acc3B = _mm256_setzero_si256();
                const __m256i* qp = q_pack + (size_t)s * 32;
                #pragma GCC unroll 13
                for (int p = 0; p < 13; p++) {
                    const __m256i vqA = qp[2 * p + 0];
                    const __m256i vqB = qp[2 * p + 1];
                    int32_t w0, w1, w2, w3;
                    std::memcpy(&w0, tr0 + 4 * p, 4);
                    std::memcpy(&w1, tr1 + 4 * p, 4);
                    std::memcpy(&w2, tr2 + 4 * p, 4);
                    std::memcpy(&w3, tr3 + 4 * p, 4);
                    const __m256i vt0 = _mm256_set1_epi32(w0);
                    const __m256i vt1 = _mm256_set1_epi32(w1);
                    const __m256i vt2 = _mm256_set1_epi32(w2);
                    const __m256i vt3 = _mm256_set1_epi32(w3);
                    acc0A = _mm256_dpbusd_epi32(acc0A, vt0, vqA);
                    acc0B = _mm256_dpbusd_epi32(acc0B, vt0, vqB);
                    acc1A = _mm256_dpbusd_epi32(acc1A, vt1, vqA);
                    acc1B = _mm256_dpbusd_epi32(acc1B, vt1, vqB);
                    acc2A = _mm256_dpbusd_epi32(acc2A, vt2, vqA);
                    acc2B = _mm256_dpbusd_epi32(acc2B, vt2, vqB);
                    acc3A = _mm256_dpbusd_epi32(acc3A, vt3, vqA);
                    acc3B = _mm256_dpbusd_epi32(acc3B, vt3, vqB);
                }
                {
                    const __m256i vqA = qp[26], vqB = qp[27];
                    acc0A = _mm256_dpbusd_epi32(acc0A, vtail0, vqA);
                    acc0B = _mm256_dpbusd_epi32(acc0B, vtail0, vqB);
                    acc1A = _mm256_dpbusd_epi32(acc1A, vtail1, vqA);
                    acc1B = _mm256_dpbusd_epi32(acc1B, vtail1, vqB);
                    acc2A = _mm256_dpbusd_epi32(acc2A, vtail2, vqA);
                    acc2B = _mm256_dpbusd_epi32(acc2B, vtail2, vqB);
                    acc3A = _mm256_dpbusd_epi32(acc3A, vtail3, vqA);
                    acc3B = _mm256_dpbusd_epi32(acc3B, vtail3, vqB);
                }
                const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
                const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];

                auto pack_col = [&](__m256i accA, __m256i accB, __m256 v_ts, const __m256* off, float pj) -> __m256i {
                    __m256 dA = _mm256_cvtepi32_ps(_mm256_sub_epi32(accA, qsA));
                    __m256 dB = _mm256_cvtepi32_ps(_mm256_sub_epi32(accB, qsB));
                    __m256 fA = _mm256_fmadd_ps(dA, _mm256_mul_ps(v_ts, scA), conf_adjusted_off_avx2(off[2 * s + 0], off[(size_t)21 * segQ * 2 + 2 * s + 0], q_qcs[2 * s + 0], pj, Q.conf_shift_neg));
                    __m256 fB = _mm256_fmadd_ps(dB, _mm256_mul_ps(v_ts, scB), conf_adjusted_off_avx2(off[2 * s + 1], off[(size_t)21 * segQ * 2 + 2 * s + 1], q_qcs[2 * s + 1], pj, Q.conf_shift_neg));
                    return _mm256_packs_epi32(_mm256_cvtps_epi32(fA), _mm256_cvtps_epi32(fB));
                };
                out0[s] = pack_col(acc0A, acc0B, v_ts0, off0, pj_conf[(size_t)j + 0]);
                out1[s] = pack_col(acc1A, acc1B, v_ts1, off1, pj_conf[(size_t)j + 1]);
                out2[s] = pack_col(acc2A, acc2B, v_ts2, off2, pj_conf[(size_t)j + 2]);
                out3[s] = pack_col(acc3A, acc3B, v_ts3, off3, pj_conf[(size_t)j + 3]);
            }
        }
        for (; j + 1 < m; j += 2) {
            const uint8_t* tr0 = t_feat_u8 + (size_t)j * 55;
            const uint8_t* tr1 = tr0 + 55;
            const int32_t tail0 = (int32_t)tr0[52] | ((int32_t)tr0[53] << 8) | ((int32_t)tr0[54] << 16);
            const int32_t tail1 = (int32_t)tr1[52] | ((int32_t)tr1[53] << 8) | ((int32_t)tr1[54] << 16);
            const __m256i vtail0 = _mm256_set1_epi32(tail0);
            const __m256i vtail1 = _mm256_set1_epi32(tail1);
            const __m256 v_ts0 = _mm256_set1_ps(t_rscale_f[j]);
            const __m256 v_ts1 = _mm256_set1_ps(t_rscale_f[j + 1]);

            uint8_t c0 = t_aa_code[j], c1 = t_aa_code[j + 1];
            int tb0 = use_fsaa_tbl ? b62_to_fs[c0 <= 20 ? c0 : 20] : ((c0 < 20) ? (int)c0 : 19);
            int tb1 = use_fsaa_tbl ? b62_to_fs[c1 <= 20 ? c1 : 20] : ((c1 < 20) ? (int)c1 : 19);
            const __m256* off0 = q_off_base + (size_t)tb0 * segQ * 2;
            const __m256* off1 = q_off_base + (size_t)tb1 * segQ * 2;

            __m256i* out0 = u_striped + (size_t)j * segQ;
            __m256i* out1 = u_striped + (size_t)(j + 1) * segQ;

            for (int s = 0; s < segQ; s++) {
                __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
                __m256i acc1A = _mm256_setzero_si256(), acc1B = _mm256_setzero_si256();
                const __m256i* qp = q_pack + (size_t)s * 32;
                #pragma GCC unroll 13
                for (int p = 0; p < 13; p++) {
                    const __m256i vqA = qp[2 * p + 0];
                    const __m256i vqB = qp[2 * p + 1];
                    int32_t w0, w1;
                    std::memcpy(&w0, tr0 + 4 * p, 4);
                    std::memcpy(&w1, tr1 + 4 * p, 4);
                    const __m256i vt0 = _mm256_set1_epi32(w0);
                    const __m256i vt1 = _mm256_set1_epi32(w1);
                    acc0A = _mm256_dpbusd_epi32(acc0A, vt0, vqA);
                    acc0B = _mm256_dpbusd_epi32(acc0B, vt0, vqB);
                    acc1A = _mm256_dpbusd_epi32(acc1A, vt1, vqA);
                    acc1B = _mm256_dpbusd_epi32(acc1B, vt1, vqB);
                }
                {
                    const __m256i vqA = qp[26], vqB = qp[27];
                    acc0A = _mm256_dpbusd_epi32(acc0A, vtail0, vqA);
                    acc0B = _mm256_dpbusd_epi32(acc0B, vtail0, vqB);
                    acc1A = _mm256_dpbusd_epi32(acc1A, vtail1, vqA);
                    acc1B = _mm256_dpbusd_epi32(acc1B, vtail1, vqB);
                }
                const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
                const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];

                __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
                __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
                __m256 f0A = _mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), conf_adjusted_off_avx2(off0[2 * s + 0], off0[(size_t)21 * segQ * 2 + 2 * s + 0], q_qcs[2 * s + 0], pj_conf[(size_t)j], Q.conf_shift_neg));
                __m256 f0B = _mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), conf_adjusted_off_avx2(off0[2 * s + 1], off0[(size_t)21 * segQ * 2 + 2 * s + 1], q_qcs[2 * s + 1], pj_conf[(size_t)j], Q.conf_shift_neg));
                out0[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f0A), _mm256_cvtps_epi32(f0B));

                __m256 d1A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1A, qsA));
                __m256 d1B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1B, qsB));
                __m256 f1A = _mm256_fmadd_ps(d1A, _mm256_mul_ps(v_ts1, scA), conf_adjusted_off_avx2(off1[2 * s + 0], off1[(size_t)21 * segQ * 2 + 2 * s + 0], q_qcs[2 * s + 0], pj_conf[(size_t)j + 1], Q.conf_shift_neg));
                __m256 f1B = _mm256_fmadd_ps(d1B, _mm256_mul_ps(v_ts1, scB), conf_adjusted_off_avx2(off1[2 * s + 1], off1[(size_t)21 * segQ * 2 + 2 * s + 1], q_qcs[2 * s + 1], pj_conf[(size_t)j + 1], Q.conf_shift_neg));
                out1[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f1A), _mm256_cvtps_epi32(f1B));
            }
        }
    }
    for (; j + 1 < m; j += 2) {
        std::memcpy(tj0, t_feat_u8 + (size_t)j * D, (size_t)D);
        std::memcpy(tj1, t_feat_u8 + (size_t)(j + 1) * D, (size_t)D);
        const __m256 v_ts0 = _mm256_set1_ps(t_rscale_f[j]);
        const __m256 v_ts1 = _mm256_set1_ps(t_rscale_f[j + 1]);

        uint8_t c0 = t_aa_code[j], c1 = t_aa_code[j + 1];
        int tb0 = use_fsaa_tbl ? b62_to_fs[c0 <= 20 ? c0 : 20] : ((c0 < 20) ? (int)c0 : 19);
        int tb1 = use_fsaa_tbl ? b62_to_fs[c1 <= 20 ? c1 : 20] : ((c1 < 20) ? (int)c1 : 19);
        const __m256* off0 = q_off_base + (size_t)tb0 * segQ * 2;
        const __m256* off1 = q_off_base + (size_t)tb1 * segQ * 2;

        __m256i* out0 = u_striped + (size_t)j * segQ;
        __m256i* out1 = u_striped + (size_t)(j + 1) * segQ;

        if (nPairs4 == 14) {
            for (int s = 0; s < segQ; s++) {
                __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
                __m256i acc1A = _mm256_setzero_si256(), acc1B = _mm256_setzero_si256();
                const __m256i* qp = q_pack + (size_t)s * 32;
                #pragma GCC unroll 14
                for (int p = 0; p < 14; p++) {
                    const __m256i vqA = qp[2 * p + 0];
                    const __m256i vqB = qp[2 * p + 1];
                    const __m256i vt0 = _mm256_set1_epi32(*(const int32_t*)(tj0 + 4 * p));
                    const __m256i vt1 = _mm256_set1_epi32(*(const int32_t*)(tj1 + 4 * p));
                    acc0A = _mm256_dpbusd_epi32(acc0A, vt0, vqA);
                    acc0B = _mm256_dpbusd_epi32(acc0B, vt0, vqB);
                    acc1A = _mm256_dpbusd_epi32(acc1A, vt1, vqA);
                    acc1B = _mm256_dpbusd_epi32(acc1B, vt1, vqB);
                }
                const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
                const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];

                __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
                __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
                __m256 f0A = _mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), conf_adjusted_off_avx2(off0[2 * s + 0], off0[(size_t)21 * segQ * 2 + 2 * s + 0], q_qcs[2 * s + 0], pj_conf[(size_t)j], Q.conf_shift_neg));
                __m256 f0B = _mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), conf_adjusted_off_avx2(off0[2 * s + 1], off0[(size_t)21 * segQ * 2 + 2 * s + 1], q_qcs[2 * s + 1], pj_conf[(size_t)j], Q.conf_shift_neg));
                out0[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f0A), _mm256_cvtps_epi32(f0B));

                __m256 d1A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1A, qsA));
                __m256 d1B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1B, qsB));
                __m256 f1A = _mm256_fmadd_ps(d1A, _mm256_mul_ps(v_ts1, scA), conf_adjusted_off_avx2(off1[2 * s + 0], off1[(size_t)21 * segQ * 2 + 2 * s + 0], q_qcs[2 * s + 0], pj_conf[(size_t)j + 1], Q.conf_shift_neg));
                __m256 f1B = _mm256_fmadd_ps(d1B, _mm256_mul_ps(v_ts1, scB), conf_adjusted_off_avx2(off1[2 * s + 1], off1[(size_t)21 * segQ * 2 + 2 * s + 1], q_qcs[2 * s + 1], pj_conf[(size_t)j + 1], Q.conf_shift_neg));
                out1[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f1A), _mm256_cvtps_epi32(f1B));
            }
        } else {
            for (int s = 0; s < segQ; s++) {
                __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
                __m256i acc1A = _mm256_setzero_si256(), acc1B = _mm256_setzero_si256();
                const __m256i* qp = q_pack + (size_t)s * 32;
                for (int p = 0; p < nPairs4; p++) {
                    const __m256i vqA = qp[2 * p + 0];
                    const __m256i vqB = qp[2 * p + 1];
                    const __m256i vt0 = _mm256_set1_epi32(*(const int32_t*)(tj0 + 4 * p));
                    const __m256i vt1 = _mm256_set1_epi32(*(const int32_t*)(tj1 + 4 * p));
                    acc0A = _mm256_dpbusd_epi32(acc0A, vt0, vqA);
                    acc0B = _mm256_dpbusd_epi32(acc0B, vt0, vqB);
                    acc1A = _mm256_dpbusd_epi32(acc1A, vt1, vqA);
                    acc1B = _mm256_dpbusd_epi32(acc1B, vt1, vqB);
                }
                const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
                const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];
                __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
                __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
                out0[s] = _mm256_packs_epi32(
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), conf_adjusted_off_avx2(off0[2 * s + 0], off0[(size_t)21 * segQ * 2 + 2 * s + 0], q_qcs[2 * s + 0], pj_conf[(size_t)j], Q.conf_shift_neg))),
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), conf_adjusted_off_avx2(off0[2 * s + 1], off0[(size_t)21 * segQ * 2 + 2 * s + 1], q_qcs[2 * s + 1], pj_conf[(size_t)j], Q.conf_shift_neg))));
                __m256 d1A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1A, qsA));
                __m256 d1B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1B, qsB));
                out1[s] = _mm256_packs_epi32(
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d1A, _mm256_mul_ps(v_ts1, scA), conf_adjusted_off_avx2(off1[2 * s + 0], off1[(size_t)21 * segQ * 2 + 2 * s + 0], q_qcs[2 * s + 0], pj_conf[(size_t)j + 1], Q.conf_shift_neg))),
                    _mm256_cvtps_epi32(_mm256_fmadd_ps(d1B, _mm256_mul_ps(v_ts1, scB), conf_adjusted_off_avx2(off1[2 * s + 1], off1[(size_t)21 * segQ * 2 + 2 * s + 1], q_qcs[2 * s + 1], pj_conf[(size_t)j + 1], Q.conf_shift_neg))));
            }
        }
    }
    for (; j < m; j++) {
        std::memset(tj0, 0, 64);
        std::memcpy(tj0, t_feat_u8 + (size_t)j * D, (size_t)D);
        const __m256 v_ts0 = _mm256_set1_ps(t_rscale_f[j]);
        uint8_t c0 = t_aa_code[j];
        int tb0 = use_fsaa_tbl ? b62_to_fs[c0 <= 20 ? c0 : 20] : ((c0 < 20) ? (int)c0 : 19);
        const __m256* off0 = q_off_base + (size_t)tb0 * segQ * 2;
        __m256i* out0 = u_striped + (size_t)j * segQ;
        for (int s = 0; s < segQ; s++) {
            __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
            const __m256i* qp = q_pack + (size_t)s * 32;
            for (int p = 0; p < nPairs4; p++) {
                const __m256i vqA = qp[2 * p + 0];
                const __m256i vqB = qp[2 * p + 1];
                const __m256i vt0 = _mm256_set1_epi32(*(const int32_t*)(tj0 + 4 * p));
                acc0A = _mm256_dpbusd_epi32(acc0A, vt0, vqA);
                acc0B = _mm256_dpbusd_epi32(acc0B, vt0, vqB);
            }
            const __m256i qsA = q_qsum[2 * s + 0], qsB = q_qsum[2 * s + 1];
            const __m256  scA = q_scl[2 * s + 0],  scB = q_scl[2 * s + 1];
            __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, qsA));
            __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, qsB));
            out0[s] = _mm256_packs_epi32(
                _mm256_cvtps_epi32(_mm256_fmadd_ps(d0A, _mm256_mul_ps(v_ts0, scA), conf_adjusted_off_avx2(off0[2 * s + 0], off0[(size_t)21 * segQ * 2 + 2 * s + 0], q_qcs[2 * s + 0], pj_conf[(size_t)j], Q.conf_shift_neg))),
                _mm256_cvtps_epi32(_mm256_fmadd_ps(d0B, _mm256_mul_ps(v_ts0, scB), conf_adjusted_off_avx2(off0[2 * s + 1], off0[(size_t)21 * segQ * 2 + 2 * s + 1], q_qcs[2 * s + 1], pj_conf[(size_t)j], Q.conf_shift_neg))));
        }
    }
}
#endif


// Scalar reference for the unary-builder self-test. It follows the striped memory layout
// explicitly and uses the same fused multiply-add and round-to-nearest-even semantics as AVX2.
static void build_unary_qstriped_mmap_scalar_ref(const QueryProfile& Q,
                                                 const uint8_t* __restrict t_feat_u8,
                                                 const float* __restrict t_rscale_f,
                                                 [[maybe_unused]] const uint8_t* __restrict t_conf_u8,
                                              const uint8_t* __restrict t_aa_code,
                                                 bool use_fsaa_tbl,
                                                 const int b62_to_fs[21],
                                                 int m, int D,
                                                 __m256i* __restrict u_striped) {
    const int segQ = Q.segQ;
    const float* qscl_p = (const float*)Q.q_scale_buf.ptr;
    const float* qoff_p = (const float*)Q.q_b62_off_buf.ptr;

    for (int j = 0; j < m; j++) {
        const uint8_t* trow = t_feat_u8 + (size_t)j * D;
        uint8_t tc = t_aa_code[j];
        const int ta = use_fsaa_tbl ? b62_to_fs[tc <= 20 ? tc : 20] : ((tc < 20) ? (int)tc : 19);
        const float* off_base = qoff_p + (size_t)ta * segQ * 16;
        int16_t* out16 = (int16_t*)(u_striped + (size_t)j * segQ);
        for (int s = 0; s < segQ; s++) {
            for (int l = 0; l < 16; l++) {
                const int i = l * segQ + s;
                int16_t v = -32000;
                if (i < Q.L) {
                    int u = -1, half = -1;
                    for (int x = 0; x < 8; x++) {
                        if (LANE_A[x] == l) { u = x; half = 0; break; }
                        if (LANE_B[x] == l) { u = x; half = 1; break; }
                    }
                    const int packed_idx = (2 * s + half) * 8 + u;
                    const int8_t* qrow = &Q.q_s8_lin[(size_t)i * 64];
                    int32_t acc = 0;
                    int32_t qsum = 0;
                    for (int k = 0; k < D; k++) {
                        const int qv = (int)qrow[k];
                        acc += (int)trow[k] * qv;
                        qsum += qv;
                    }
                    qsum *= Q_INT8_MAX;
                    const float d = (float)(acc - qsum);
                    const float mult = t_rscale_f[j] * qscl_p[packed_idx];
                    const float f = std::fma(d, mult, off_base[packed_idx]);
                    long iv = std::lrintf(f);
                    if (iv > 32767) iv = 32767;
                    if (iv < -32768) iv = -32768;
                    v = (int16_t)iv;
                }
                out16[s * 16 + l] = v;
            }
        }
    }
}

static void build_unary_qstriped_mmap_scalar_ref_conf(const QueryProfile& Q,
                                                 const uint8_t* __restrict t_feat_u8,
                                                 const float* __restrict t_rscale_f,
                                                 [[maybe_unused]] const uint8_t* __restrict t_conf_u8,
                                              const uint8_t* __restrict t_aa_code,
                                                 bool use_fsaa_tbl,
                                                 const int b62_to_fs[21],
                                                 int m, int D,
                                                 __m256i* __restrict u_striped) {
    const int segQ = Q.segQ;
    const float* qscl_p = (const float*)Q.q_scale_buf.ptr;
    const float* qoff_p = (const float*)Q.q_b62_off_buf.ptr;
    const float* qcs_p = (const float*)Q.q_conf_shift_buf.ptr;

    for (int j = 0; j < m; j++) {
        const uint8_t* trow = t_feat_u8 + (size_t)j * D;
        uint8_t tc = t_aa_code[j];
        const int ta = use_fsaa_tbl ? b62_to_fs[tc <= 20 ? tc : 20] : ((tc < 20) ? (int)tc : 19);
        const float* off_base = qoff_p + (size_t)ta * segQ * 16;
        int16_t* out16 = (int16_t*)(u_striped + (size_t)j * segQ);
        for (int s = 0; s < segQ; s++) {
            for (int l = 0; l < 16; l++) {
                const int i = l * segQ + s;
                int16_t v = -32000;
                if (i < Q.L) {
                    int u = -1, half = -1;
                    for (int x = 0; x < 8; x++) {
                        if (LANE_A[x] == l) { u = x; half = 0; break; }
                        if (LANE_B[x] == l) { u = x; half = 1; break; }
                    }
                    const int packed_idx = (2 * s + half) * 8 + u;
                    const int8_t* qrow = &Q.q_s8_lin[(size_t)i * 64];
                    int32_t acc = 0;
                    int32_t qsum = 0;
                    for (int k = 0; k < D; k++) {
                        const int qv = (int)qrow[k];
                        acc += (int)trow[k] * qv;
                        qsum += qv;
                    }
                    qsum *= Q_INT8_MAX;
                    const float d = (float)(acc - qsum);
                    const float pj = conf_decode_u8(t_conf_u8, j);
                    const float pi = (i < Q.L) ? Q.conf[i] : 1.0f;
                    const float mult = (t_rscale_f[j] * pj) * qscl_p[packed_idx];
                    const float corr = std::fma(pj, qcs_p[packed_idx], Q.conf_shift_neg);
                    const float offw = (pi == 0.0f || pj == 0.0f)
                        ? off_base[(size_t)21 * segQ * 16 + packed_idx]
                        : (off_base[packed_idx] + corr);
                    const float f = std::fma(d, mult, offw);
                    long iv = std::lrintf(f);
                    if (iv > 32767) iv = 32767;
                    if (iv < -32768) iv = -32768;
                    v = (int16_t)iv;
                }
                out16[s * 16 + l] = v;
            }
        }
    }
}

// Forward score + end-pos pass: Farrar (2007) striped int16 SW with lazy-F correction and a
// running column-max guard before the horizontal max. Zero trace memory writes.
static int16_t farrar_qstriped_fwd_endpos_avx2(const __m256i* __restrict u_striped,
                                               int n, int m, int segQ,
                                               int16_t gap_open_i16, int16_t gap_ext_i16,
                                               bool want_endpos,
                                               __m256i* __restrict Hprev,
                                               __m256i* __restrict Hcur,
                                               __m256i* __restrict Fcol,
                                               __m256i* __restrict Hbest_col,
                                               int& out_bi, int& out_bj) {
    const __m256i v_zero   = _mm256_set1_epi16(SW_ZERO);
    const __m256i v_neginf = _mm256_set1_epi16(SW_NEGINF);
    const __m256i v_go     = _mm256_set1_epi16(gap_open_i16);
    const __m256i v_ge     = _mm256_set1_epi16(gap_ext_i16);
    const __m256i v_go_ge  = _mm256_set1_epi16((int16_t)(gap_open_i16 - gap_ext_i16));

    for (int s = 0; s < segQ; s++) {
        Hprev[s] = v_zero;
        Fcol[s]  = v_neginf;
    }
    __m256i v_max_score = v_zero;
    __m256i v_global_m1 = v_zero; // triggers on col_max >= global_best (when > SW_ZERO)
    int16_t global_best = SW_ZERO;
    int best_i = -1, best_j = -1;

    for (int j = 0; j < m; j++) {
        const __m256i* __restrict u_col = u_striped + (size_t)j * segQ;
        __m256i vE = v_neginf;
        __m256i v_col_max = v_zero;
        __m256i vH_diag_s0 = shift_left_1_epi16(Hprev[segQ - 1], v_zero);

        for (int s = 0; s < segQ; s++) {
            __m256i vH_prev_diag = (s == 0) ? vH_diag_s0 : Hprev[s - 1];
            __m256i vH = _mm256_adds_epi16(vH_prev_diag, u_col[s]);
            __m256i vF = _mm256_max_epi16(_mm256_subs_epi16(Hprev[s], v_go),
                                          _mm256_subs_epi16(Fcol[s], v_ge));
            Fcol[s] = vF;
            vH = _mm256_max_epi16(_mm256_max_epi16(v_zero, vH), _mm256_max_epi16(vF, vE));
            Hcur[s] = vH;
            v_col_max = _mm256_max_epi16(v_col_max, vH);
            vE = _mm256_max_epi16(_mm256_subs_epi16(vH, v_go), _mm256_subs_epi16(vE, v_ge));
        }

        vE = shift_left_1_epi16(vE, v_neginf);
        int s = 0;
        while (true) {
            __m256i thresh = _mm256_subs_epi16(Hcur[s], v_go_ge);
            __m256i cmp = _mm256_cmpgt_epi16(vE, thresh);
            if (_mm256_testz_si256(cmp, cmp)) break;
            __m256i vH = _mm256_max_epi16(Hcur[s], vE);
            Hcur[s] = vH;
            v_col_max = _mm256_max_epi16(v_col_max, vH);
            vE = _mm256_subs_epi16(vE, v_ge);
            if (++s == segQ) {
                s = 0;
                vE = shift_left_1_epi16(vE, v_neginf);
            }
        }

        if (want_endpos) {
            __m256i cmp_ge = _mm256_cmpgt_epi16(v_col_max, v_global_m1);
            if (!_mm256_testz_si256(cmp_ge, cmp_ge)) {
                int16_t cbest = hmax_epi16(v_col_max);
                if (cbest > SW_ZERO && cbest >= global_best) {
                    const int16_t* hc = (const int16_t*)Hcur;
                    int col_bi = -1;
                    for (int i = 0; i < n; i++) {
                        if (hc[(i % segQ) * 16 + (i / segQ)] == cbest) { col_bi = i; break; }
                    }
                    // Exact t548 lexicographic optimum: strictly higher score, OR tied score at smaller query row i!
                    if (cbest > global_best || (cbest == global_best && col_bi >= 0 && col_bi < best_i)) {
                        global_best = cbest;
                        best_i = col_bi;
                        best_j = j;
                        v_global_m1 = _mm256_set1_epi16((int16_t)(global_best - 1));
                    }
                }
            }
        } else {
            v_max_score = _mm256_max_epi16(v_max_score, v_col_max);
        }
        std::swap(Hprev, Hcur);
    }

    if (!want_endpos) {
        out_bi = -1; out_bj = -1;
        return hmax_epi16(v_max_score);
    }
    if (best_j < 0 || best_i < 0 || global_best <= SW_ZERO) {
        out_bi = -1; out_bj = -1;
        return SW_ZERO;
    }
    (void)Hbest_col;
    out_bi = best_i;
    out_bj = best_j;
    return global_best;
}

// 180-deg-invariant reverse score-only pass (target scanned in reverse order)
// with optional exact `terminate_ge` early exit once the forward score is reached.
static int16_t farrar_qstriped_rev_score_avx2(const __m256i* __restrict u_striped,
                                              const __m256i* __restrict q_rev_delta,
                                              bool has_delta,
                                              int m, int segQ,
                                              int16_t gap_open_i16, int16_t gap_ext_i16,
                                              int16_t terminate_ge,
                                              __m256i* __restrict Hprev,
                                              __m256i* __restrict Hcur,
                                              __m256i* __restrict Fcol) {
    const __m256i v_zero   = _mm256_set1_epi16(SW_ZERO);
    const __m256i v_neginf = _mm256_set1_epi16(SW_NEGINF);
    const __m256i v_go     = _mm256_set1_epi16(gap_open_i16);
    const __m256i v_ge     = _mm256_set1_epi16(gap_ext_i16);
    const __m256i v_go_ge  = _mm256_set1_epi16((int16_t)(gap_open_i16 - gap_ext_i16));
    const __m256i v_term_m1 = _mm256_set1_epi16((int16_t)(terminate_ge - 1));

    for (int s = 0; s < segQ; s++) {
        Hprev[s] = v_zero;
        Fcol[s]  = v_neginf;
    }
    __m256i v_best = v_zero;

    for (int j = m - 1; j >= 0; j--) {
        const __m256i* __restrict u_col = u_striped + (size_t)j * segQ;
        __m256i vE = v_neginf;
        __m256i vH_diag_s0 = shift_left_1_epi16(Hprev[segQ - 1], v_zero);

        for (int s = 0; s < segQ; s++) {
            __m256i vH_prev_diag = (s == 0) ? vH_diag_s0 : Hprev[s - 1];
            __m256i vu = has_delta ? _mm256_adds_epi16(u_col[s], q_rev_delta[s]) : u_col[s];
            __m256i vH = _mm256_adds_epi16(vH_prev_diag, vu);
            __m256i vF = _mm256_max_epi16(_mm256_subs_epi16(Hprev[s], v_go),
                                          _mm256_subs_epi16(Fcol[s], v_ge));
            Fcol[s] = vF;
            vH = _mm256_max_epi16(_mm256_max_epi16(v_zero, vH), _mm256_max_epi16(vF, vE));
            Hcur[s] = vH;
            v_best = _mm256_max_epi16(v_best, vH);
            vE = _mm256_max_epi16(_mm256_subs_epi16(vH, v_go), _mm256_subs_epi16(vE, v_ge));
        }

        vE = shift_left_1_epi16(vE, v_neginf);
        int s = 0;
        while (true) {
            __m256i thresh = _mm256_subs_epi16(Hcur[s], v_go_ge);
            __m256i cmp = _mm256_cmpgt_epi16(vE, thresh);
            if (_mm256_testz_si256(cmp, cmp)) break;
            __m256i vH = _mm256_max_epi16(Hcur[s], vE);
            Hcur[s] = vH;
            v_best = _mm256_max_epi16(v_best, vH);
            vE = _mm256_subs_epi16(vE, v_ge);
            if (++s == segQ) {
                s = 0;
                vE = shift_left_1_epi16(vE, v_neginf);
            }
        }
        if (terminate_ge < SW_SAT_LIM) {
            __m256i hit = _mm256_cmpgt_epi16(v_best, v_term_m1);
            if (!_mm256_testz_si256(hit, hit)) {
                return hmax_epi16(v_best);
            }
        }
        std::swap(Hprev, Hcur);
    }
    return hmax_epi16(v_best);
}

// Bounded prefix `[0..best_j]` compact uint8 striped traceback (16 bytes/segment via _mm_packus_epi16).
// Only executed on surviving hits (`fwd_i16 > rev_i16`).
static void farrar_qstriped_trace_prefix_avx2(const __m256i* __restrict u_striped,
                                              int best_j, int segQ,
                                              int16_t gap_open_i16, int16_t gap_ext_i16,
                                              __m256i* __restrict Hprev,
                                              __m256i* __restrict Hcur,
                                              __m256i* __restrict Fcol,
                                              uint8_t* __restrict trace_u8) {
    const __m256i v_zero   = _mm256_set1_epi16(SW_ZERO);
    const __m256i v_neginf = _mm256_set1_epi16(SW_NEGINF);
    const __m256i v_go     = _mm256_set1_epi16(gap_open_i16);
    const __m256i v_ge     = _mm256_set1_epi16(gap_ext_i16);
    const __m256i v_go_ge  = _mm256_set1_epi16((int16_t)(gap_open_i16 - gap_ext_i16));
    const __m256i v_1 = _mm256_set1_epi16(1);
    const __m256i v_2 = _mm256_set1_epi16(2);
    const __m256i v_3 = _mm256_set1_epi16(3);
    const __m256i v_4 = _mm256_set1_epi16(4);
    const __m256i v_8 = _mm256_set1_epi16(8);

    for (int s = 0; s < segQ; s++) {
        Hprev[s] = v_zero;
        Fcol[s]  = v_neginf;
    }

    for (int j = 0; j <= best_j; j++) {
        const __m256i* __restrict u_col = u_striped + (size_t)j * segQ;
        uint8_t* __restrict t_col = trace_u8 + (size_t)j * segQ * 16;
        __m256i vE = v_neginf;
        __m256i vH_diag_s0 = shift_left_1_epi16(Hprev[segQ - 1], v_zero);

        for (int s = 0; s < segQ; s++) {
            __m256i vH_prev_diag = (s == 0) ? vH_diag_s0 : Hprev[s - 1];
            __m256i vH_diag = _mm256_adds_epi16(vH_prev_diag, u_col[s]);

            __m256i f_open = _mm256_subs_epi16(Hprev[s], v_go);
            __m256i f_ext  = _mm256_subs_epi16(Fcol[s], v_ge);
            __m256i f_src  = _mm256_and_si256(_mm256_cmpgt_epi16(f_ext, f_open), v_8);
            __m256i vF     = _mm256_max_epi16(f_open, f_ext);
            Fcol[s] = vF;

            // Tie-break strictly matching t548: 0 -> diag(1) -> F_target_gap(3) -> E_query_gap(2)
            __m256i vH = v_zero;
            __m256i h_src = _mm256_setzero_si256();
            __m256i m_diag = _mm256_cmpgt_epi16(vH_diag, vH);
            vH = _mm256_blendv_epi8(vH, vH_diag, m_diag);
            h_src = _mm256_blendv_epi8(h_src, v_1, m_diag);

            __m256i m_f = _mm256_cmpgt_epi16(vF, vH);
            vH = _mm256_blendv_epi8(vH, vF, m_f);
            h_src = _mm256_blendv_epi8(h_src, v_3, m_f);

            __m256i m_e = _mm256_cmpgt_epi16(vE, vH);
            vH = _mm256_blendv_epi8(vH, vE, m_e);
            h_src = _mm256_blendv_epi8(h_src, v_2, m_e);

            Hcur[s] = vH;

            __m256i e_open_out = _mm256_subs_epi16(vH, v_go);
            __m256i e_ext_out  = _mm256_subs_epi16(vE, v_ge);
            __m256i e_out      = _mm256_and_si256(_mm256_cmpgt_epi16(e_ext_out, e_open_out), v_4);
            vE = _mm256_max_epi16(e_open_out, e_ext_out);

            __m256i tr = _mm256_or_si256(h_src, _mm256_or_si256(e_out, f_src));
            __m128i lo = _mm256_castsi256_si128(tr);
            __m128i hi = _mm256_extracti128_si256(tr, 1);
            _mm_store_si128((__m128i*)(t_col + s * 16), _mm_packus_epi16(lo, hi));
        }

        // Lazy-E wrap-around pass with exact uint8 trace updates
        vE = shift_left_1_epi16(vE, v_neginf);
        int s = 0;
        const __m128i v128_not3 = _mm_set1_epi8((char)~3);
        const __m128i v128_2    = _mm_set1_epi8(2);
        const __m128i v128_4    = _mm_set1_epi8(4);
        while (true) {
            __m256i thresh = _mm256_subs_epi16(Hcur[s], v_go_ge);
            __m256i cmp = _mm256_cmpgt_epi16(vE, thresh);
            if (_mm256_testz_si256(cmp, cmp)) break;

            __m256i m_e = _mm256_cmpgt_epi16(vE, Hcur[s]);
            Hcur[s] = _mm256_max_epi16(Hcur[s], vE);

            __m128i tr8 = _mm_load_si128((const __m128i*)(t_col + s * 16));
            __m128i me8 = _mm_packs_epi16(_mm256_castsi256_si128(m_e), _mm256_extracti128_si256(m_e, 1));
            __m128i cmp8 = _mm_packs_epi16(_mm256_castsi256_si128(cmp), _mm256_extracti128_si256(cmp, 1));
            __m128i new_hsrc = _mm_or_si128(_mm_and_si128(tr8, v128_not3), v128_2);
            tr8 = _mm_blendv_epi8(tr8, new_hsrc, me8);
            if (gap_open_i16 > gap_ext_i16) {
                tr8 = _mm_or_si128(tr8, _mm_and_si128(cmp8, v128_4));
            }
            _mm_store_si128((__m128i*)(t_col + s * 16), tr8);

            vE = _mm256_subs_epi16(vE, v_ge);
            if (++s == segQ) {
                s = 0;
                vE = shift_left_1_epi16(vE, v_neginf);
            }
        }
        std::swap(Hprev, Hcur);
    }
}

static void decode_qstriped_trace_u8(const uint8_t* __restrict trace_u8,
                                     int segQ, int bi, int bj, Path& path) {
    path.clear();
    if (bi < 0 || bj < 0) return;
    int i = bi, j = bj, state = 0;
    while (i >= 0 && j >= 0) {
        int s = i % segQ;
        int l = i / segQ;
        uint8_t t = trace_u8[((size_t)j * segQ + s) * 16 + l];
        if (state == 0) {
            int hs = t & 3;
            if (hs == 0) break;
            if (hs == 1) { path.emplace_back(i, j); i--; j--; }
            else if (hs == 2) state = 1; // E: gap along striped query i
            else state = 2;              // F: gap along outer target j
        } else if (state == 1) {
            i--;
            if (i < 0) break;
            int s_prev = i % segQ;
            int l_prev = i / segQ;
            uint8_t t_prev = trace_u8[((size_t)j * segQ + s_prev) * 16 + l_prev];
            if (((t_prev >> 2) & 1) == 0) state = 0;
        } else {
            int fs = (t >> 3) & 1;
            j--;
            if (fs == 0) state = 0;
        }
    }
    std::reverse(path.begin(), path.end());
}

// ============================================================================
// Stage-3 3D rescoring: scalar O(K^2) lDDT / lrLDDT.
//   default  (--rescore3d):        sw * sqrt(TM_ms * lrLDDT), pure MIT (zerop_tm.h)
//   legacy   (--rescore3d-legacy): sw * sqrt(TM-align * lDDT), Foldseek libtmalign (GPL build only)
// ============================================================================
static bool g_rescore3d_legacy = false;  // set once from the CLI before any scoring

// LR=true: only query pairs with |qi-qj| >= 12 contribute (pass the long-range norms).
template <bool LR>
static float aln_lddt_stock_soa_t(const Path& p,
                                const float* __restrict qcx, const float* __restrict qcy, const float* __restrict qcz,
                                const float* __restrict qnorm,
                                const float* __restrict tcx, const float* __restrict tcy, const float* __restrict tcz,
                                std::vector<float>& red) {
    const int K = (int)p.size();
    if (K == 0) return 0.0f;
    if ((int)red.size() < K) red.resize(K);
    std::fill(red.begin(), red.begin() + K, 0.0f);
    for (int a = 0; a < K; a++) {
        const int qi = p[a].first;
        const int ti = p[a].second;
        const float qxi = qcx[qi], qyi = qcy[qi], qzi = qcz[qi];
        const float txi = tcx[ti], tyi = tcy[ti], tzi = tcz[ti];
        float acc_a = red[a];
        for (int b = a + 1; b < K; b++) {
            const int qj = p[b].first;
            if (LR && qj - qi < 12) continue;
            const float dx = qxi - qcx[qj], dy = qyi - qcy[qj], dz = qzi - qcz[qj];
            const float dq2 = dx*dx + dy*dy + dz*dz;
            if (dq2 >= 225.0f) continue;
            const float dq = std::sqrt(dq2);
            if (dq >= 15.0f) continue;
            const int tj = p[b].second;
            const float ex = txi - tcx[tj], ey = tyi - tcy[tj], ez = tzi - tcz[tj];
            const float dl = std::abs(dq - std::sqrt(ex*ex + ey*ey + ez*ez));
            const float sc = 0.25f * ((dl < 0.5f) + (dl < 1.0f) + (dl < 2.0f) + (dl < 4.0f));
            acc_a += sc;
            red[b] += sc;
        }
        red[a] = acc_a;
    }
    float sum = 0.0f;
    int cnt = 0;
    for (int a = 0; a < K; a++) {
        float v = red[a] * qnorm[p[a].first];
        if (v == v) { sum += v; cnt++; }
    }
    return cnt ? sum / (float)cnt : 0.0f;
}

struct QueryProfile;
// Dispatch: lrLDDT in the default mode (all-pair lDDT if the query has no long-range contact),
// all-pair lDDT in legacy mode.
static float aln_lddt_stock_soa(const Path& p, const QueryProfile& Q,
                                const float* __restrict qcx, const float* __restrict qcy, const float* __restrict qcz,
                                const float* __restrict qnorm,
                                const float* __restrict tcx, const float* __restrict tcy, const float* __restrict tcz,
                                std::vector<float>& red);

struct MiniTMStock {
    int maxL;
    Coordinates r1, r2, xtm, ytm, xt, xa, ya;
    float* mem;
    float* qx; float* qy; float* qz;
    float* tx; float* ty; float* tz;
    int* invmap;
    int queryLen = 0;

    explicit MiniTMStock(int L) : maxL(L), r1(L), r2(L), xtm(L), ytm(L), xt(L) {
        mem = zerop_alloc_aligned64_f32(6 * (size_t)maxL * 4);
        qx  = zerop_alloc_aligned64_f32((size_t)maxL);
        qy  = zerop_alloc_aligned64_f32((size_t)maxL);
        qz  = zerop_alloc_aligned64_f32((size_t)maxL);
        tx  = zerop_alloc_aligned64_f32((size_t)maxL);
        ty  = zerop_alloc_aligned64_f32((size_t)maxL);
        tz  = zerop_alloc_aligned64_f32((size_t)maxL);
        invmap = new int[maxL];
        xa.x = tx; xa.y = ty; xa.z = tz;
        ya.x = qx; ya.y = qy; ya.z = qz;
    }
    ~MiniTMStock() { free(mem); free(qx); free(qy); free(qz); free(tx); free(ty); free(tz); delete[] invmap; }

    void setQuery(int qL, const float* qcx, const float* qcy, const float* qcz) {
        queryLen = qL;
        std::memcpy(qx, qcx, (size_t)qL * sizeof(float));
        std::memcpy(qy, qcy, (size_t)qL * sizeof(float));
        std::memcpy(qz, qcz, (size_t)qL * sizeof(float));
    }

    double approxTM(const Path& p, int tL, const float* tcx, const float* tcy, const float* tcz, bool tm_fast1) {
        if (!g_rescore3d_legacy) return zerop::tm_ms(p, qx, qy, qz, tcx, tcy, tcz);
#ifndef ZEROP_WITH_TMALIGN
        (void)tL; (void)tm_fast1;
        zerop_no_tmalign();
#else
        std::memcpy(tx, tcx, (size_t)tL * sizeof(float));
        std::memcpy(ty, tcy, (size_t)tL * sizeof(float));
        std::memcpy(tz, tcz, (size_t)tL * sizeof(float));
        int qStart = p.front().first, qEnd = p.back().first;
        int tStart = p.front().second, tEnd = p.back().second;
        int normLen = std::min(qEnd - qStart, tEnd - tStart);
        if (normLen < 1) normLen = 1;
        std::fill(invmap, invmap + queryLen, -1);
        for (auto& pr : p) invmap[pr.first] = pr.second;
        float t[3], u[3][3];
        float D0_MIN, Lnorm, score_d8, d0, d0_search, dcu0;
        parameter_set4search(normLen, normLen, D0_MIN, Lnorm, score_d8, d0, d0_search, dcu0);
        double local_d0_search = d0_search;
        if (tm_fast1) {
            return detailed_search_standard(r1, r2, xtm, ytm, xt, xa, ya, queryLen,
                                            invmap, t, u, 40, local_d0_search, true, Lnorm, score_d8, d0, mem);
        }
        float prevD0_MIN = D0_MIN, prevLnorm = Lnorm, prevd0 = d0;
        float rmsd0 = 0.0f;
        int L_ali = 0;
        double TMaln = standard_TMscore(r1, r2, xtm, ytm, xt, xa, ya, queryLen, invmap,
                                        L_ali, rmsd0, D0_MIN, Lnorm, d0, score_d8, t, u, mem);
        D0_MIN = prevD0_MIN; Lnorm = prevLnorm; d0 = prevd0;
        double TM = detailed_search_standard(r1, r2, xtm, ytm, xt, xa, ya, queryLen,
                                             invmap, t, u, 40, local_d0_search, true, Lnorm, score_d8, d0, mem);
        return std::max(TM, TMaln);
#endif
    }
};

// ============================================================================
// Optional Vectorized AVX2+FMA Stage-2 3D Rescoring (--vec3d: CSR LDDT + MiniTMVec)
// ============================================================================
alignas(64) static int32_t COMPRESS_LUT[256][8];
static void init_compress_lut() {
    static bool done = false;
    if (done) return;
    for (int m = 0; m < 256; m++) {
        int pos = 0;
        for (int b = 0; b < 8; b++) {
            if ((m >> b) & 1) COMPRESS_LUT[m][pos++] = b;
        }
        while (pos < 8) COMPRESS_LUT[m][pos++] = 0;
    }
    done = true;
}

template <bool LR>
static float aln_lddt_csr_avx2_t(const Path& p, const QueryProfile& Q,
                               const float* __restrict tcx, const float* __restrict tcy, const float* __restrict tcz,
                               std::vector<float>& red, std::vector<int32_t>& q2a) {
    const int K = (int)p.size();
    if (K == 0) return 0.0f;
    if ((int)red.size() < K + 8) red.resize(K + 8);
    if ((int)q2a.size() < Q.L) q2a.assign(Q.L, -1);
    std::fill(red.begin(), red.begin() + K, 0.0f);

    for (int a = 0; a < K; a++) q2a[p[a].first] = (int32_t)a;

    const int32_t* __restrict row_off = Q.lddt_row_off.data();
    const int32_t* __restrict nbr_j   = Q.lddt_nbr_j.data();
    const float*   __restrict nbr_dq  = Q.lddt_nbr_dq.data();

    alignas(32) float dq_buf[64], tx_buf[64], ty_buf[64], tz_buf[64], sc_buf[64];
    int b_buf[64];

    const __m256 v_abs_mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const __m256 v_05  = _mm256_set1_ps(0.5f);
    const __m256 v_10  = _mm256_set1_ps(1.0f);
    const __m256 v_20  = _mm256_set1_ps(2.0f);
    const __m256 v_40  = _mm256_set1_ps(4.0f);
    const __m256 v_025 = _mm256_set1_ps(0.25f);

    for (int a = 0; a < K; a++) {
        const int qi = p[a].first;
        const int ti = p[a].second;
        const int e_beg = LR ? Q.lddt_row_lr[qi] : row_off[qi];
        const int e_end = row_off[qi + 1];
        if (e_beg == e_end) continue;

        const float txi = tcx[ti], tyi = tcy[ti], tzi = tcz[ti];
        const __m256 v_txi = _mm256_set1_ps(txi);
        const __m256 v_tyi = _mm256_set1_ps(tyi);
        const __m256 v_tzi = _mm256_set1_ps(tzi);

        float acc_a = red[a];
        int m = 0;
        for (int e = e_beg; e < e_end; e++) {
            int b = q2a[nbr_j[e]];
            if (b < 0) continue;
            int tj = p[b].second;
            b_buf[m]  = b;
            dq_buf[m] = nbr_dq[e];
            tx_buf[m] = tcx[tj];
            ty_buf[m] = tcy[tj];
            tz_buf[m] = tcz[tj];
            if (++m == 64) {
                for (int c = 0; c < 64; c += 8) {
                    __m256 ex = _mm256_sub_ps(v_txi, _mm256_load_ps(tx_buf + c));
                    __m256 ey = _mm256_sub_ps(v_tyi, _mm256_load_ps(ty_buf + c));
                    __m256 ez = _mm256_sub_ps(v_tzi, _mm256_load_ps(tz_buf + c));
                    __m256 dt2 = _mm256_fmadd_ps(ex, ex, _mm256_fmadd_ps(ey, ey, _mm256_mul_ps(ez, ez)));
                    __m256 dt  = _mm256_sqrt_ps(dt2);
                    __m256 dl  = _mm256_and_ps(_mm256_sub_ps(_mm256_load_ps(dq_buf + c), dt), v_abs_mask);
                    __m256 c0  = _mm256_and_ps(_mm256_cmp_ps(dl, v_05, _CMP_LT_OQ), v_025);
                    __m256 c1  = _mm256_and_ps(_mm256_cmp_ps(dl, v_10, _CMP_LT_OQ), v_025);
                    __m256 c2  = _mm256_and_ps(_mm256_cmp_ps(dl, v_20, _CMP_LT_OQ), v_025);
                    __m256 c3  = _mm256_and_ps(_mm256_cmp_ps(dl, v_40, _CMP_LT_OQ), v_025);
                    _mm256_store_ps(sc_buf + c, _mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3)));
                }
                for (int c = 0; c < 64; c++) { float s = sc_buf[c]; acc_a += s; red[b_buf[c]] += s; }
                m = 0;
            }
        }
        if (m > 0) {
            int m8 = (m + 7) & ~7;
            for (int pad = m; pad < m8; pad++) { dq_buf[pad] = 0.0f; tx_buf[pad] = txi; ty_buf[pad] = tyi; tz_buf[pad] = tzi; }
            for (int c = 0; c < m8; c += 8) {
                __m256 ex = _mm256_sub_ps(v_txi, _mm256_load_ps(tx_buf + c));
                __m256 ey = _mm256_sub_ps(v_tyi, _mm256_load_ps(ty_buf + c));
                __m256 ez = _mm256_sub_ps(v_tzi, _mm256_load_ps(tz_buf + c));
                __m256 dt2 = _mm256_fmadd_ps(ex, ex, _mm256_fmadd_ps(ey, ey, _mm256_mul_ps(ez, ez)));
                __m256 dt  = _mm256_sqrt_ps(dt2);
                __m256 dl  = _mm256_and_ps(_mm256_sub_ps(_mm256_load_ps(dq_buf + c), dt), v_abs_mask);
                __m256 c0  = _mm256_and_ps(_mm256_cmp_ps(dl, v_05, _CMP_LT_OQ), v_025);
                __m256 c1  = _mm256_and_ps(_mm256_cmp_ps(dl, v_10, _CMP_LT_OQ), v_025);
                __m256 c2  = _mm256_and_ps(_mm256_cmp_ps(dl, v_20, _CMP_LT_OQ), v_025);
                __m256 c3  = _mm256_and_ps(_mm256_cmp_ps(dl, v_40, _CMP_LT_OQ), v_025);
                _mm256_store_ps(sc_buf + c, _mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3)));
            }
            for (int c = 0; c < m; c++) { float s = sc_buf[c]; acc_a += s; red[b_buf[c]] += s; }
        }
        red[a] = acc_a;
    }

    for (int a = 0; a < K; a++) q2a[p[a].first] = -1;

    float sum = 0.0f;
    int cnt = 0;
    const float* __restrict qnorm = LR ? Q.lddt_norm_lr.data() : Q.lddt_norm.data();
    for (int a = 0; a < K; a++) {
        float v = red[a] * qnorm[p[a].first];
        if (v == v) { sum += v; cnt++; }
    }
    return cnt ? sum / (float)cnt : 0.0f;
}

static float aln_lddt_csr_avx2(const Path& p, const QueryProfile& Q,
                               const float* __restrict tcx, const float* __restrict tcy, const float* __restrict tcz,
                               std::vector<float>& red, std::vector<int32_t>& q2a) {
    if (!g_rescore3d_legacy && Q.lddt_n_lr > 0.5) return aln_lddt_csr_avx2_t<true>(p, Q, tcx, tcy, tcz, red, q2a);
    return aln_lddt_csr_avx2_t<false>(p, Q, tcx, tcy, tcz, red, q2a);
}
static float aln_lddt_stock_soa(const Path& p, const QueryProfile& Q,
                                const float* __restrict qcx, const float* __restrict qcy, const float* __restrict qcz,
                                const float* __restrict qnorm,
                                const float* __restrict tcx, const float* __restrict tcy, const float* __restrict tcz,
                                std::vector<float>& red) {
    if (!g_rescore3d_legacy && Q.lddt_n_lr > 0.5)
        return aln_lddt_stock_soa_t<true>(p, qcx, qcy, qcz, Q.lddt_norm_lr.data(), tcx, tcy, tcz, red);
    return aln_lddt_stock_soa_t<false>(p, qcx, qcy, qcz, qnorm, tcx, tcy, tcz, red);
}

#ifdef ZEROP_WITH_TMALIGN
// ----------------------------------------------------------------------------
// Legacy (--rescore3d-legacy) vectorized TM-align search. This block follows the
// structure of Foldseek/TM-align TMscore8_search_standard and is compiled ONLY with
// -DZEROP_WITH_TMALIGN=ON (GPL-3.0 build). Default MIT builds contain none of it;
// their MiniTMVec below returns the clean-room TM_ms score (zerop_tm.h).
// ----------------------------------------------------------------------------
bool Kabsch(Coordinates &x, Coordinates &y, int n, int mode, float *rms, float t[3], float u[3][3]);

static inline void theobald_quat_to_rot(double d, const double r[3][3], double u[3][3]) {
    double a01 = (r[1][2] - r[2][1]);
    double a02 = (r[2][0] - r[0][2]);
    double a03 = (r[0][1] - r[1][0]);
    double a11 = (r[0][0] - r[1][1] - r[2][2]) - d;
    double a12 = (r[0][1] + r[1][0]);
    double a13 = (r[2][0] + r[0][2]);
    double a22 = (-r[0][0] + r[1][1] - r[2][2]) - d;
    double a23 = (r[1][2] + r[2][1]);
    double a33 = (-r[0][0] - r[1][1] + r[2][2]) - d;
    double a2233_3223 = a22 * a33 - a23 * a23;
    double a1233_3123 = a12 * a33 - a13 * a23;
    double a1223_3122 = a12 * a23 - a13 * a22;
    double a0232_3022 = a02 * a23 - a03 * a22;
    double a0233_3023 = a02 * a33 - a03 * a23;
    double a0231_3021 = a02 * a13 - a03 * a12;
    double q0 =  a11 * a2233_3223 - a12 * a1233_3123 + a13 * a1223_3122;
    double q1 = -a01 * a2233_3223 + a12 * a0233_3023 - a13 * a0232_3022;
    double q2 =  a01 * a1233_3123 - a11 * a0233_3023 + a13 * a0231_3021;
    double q3 = -a01 * a1223_3122 + a11 * a0232_3022 - a12 * a0231_3021;
    double len2q = q0*q0 + q1*q1 + q2*q2 + q3*q3;
    if (!(len2q > 0.0)) {
        u[0][0] = 1.0; u[0][1] = 0.0; u[0][2] = 0.0;
        u[1][0] = 0.0; u[1][1] = 1.0; u[1][2] = 0.0;
        u[2][0] = 0.0; u[2][1] = 0.0; u[2][2] = 1.0;
    } else {
        double inv = 1.0 / len2q;
        double aj = q0*q0*inv, xj = q1*q1*inv, yj = q2*q2*inv, zj = q3*q3*inv;
        double xy = q1*q2*inv, az = q0*q3*inv, zx = q3*q1*inv;
        double ay = q0*q2*inv, yz = q2*q3*inv, ax = q0*q1*inv;
        u[0][0] = aj + xj - yj - zj; u[0][1] = 2.0 * (xy + az);   u[0][2] = 2.0 * (zx - ay);
        u[1][0] = 2.0 * (xy - az);   u[1][1] = aj - xj + yj - zj; u[1][2] = 2.0 * (yz + ax);
        u[2][0] = 2.0 * (zx + ay);   u[2][1] = 2.0 * (yz - ax);   u[2][2] = aj - xj - yj + zj;
    }
}

static void kabsch_nocopy_avx2(int nat,
                               const float* __restrict x1, const float* __restrict y1, const float* __restrict z1,
                               const float* __restrict x2, const float* __restrict y2, const float* __restrict z2,
                               float t[3], float u[3][3],
                               Coordinates& fb_r1, Coordinates& fb_r2) {
    __m256 vsx1 = _mm256_setzero_ps(), vsy1 = _mm256_setzero_ps(), vsz1 = _mm256_setzero_ps();
    __m256 vsx2 = _mm256_setzero_ps(), vsy2 = _mm256_setzero_ps(), vsz2 = _mm256_setzero_ps();
    __m256 vcxx = _mm256_setzero_ps(), vcxy = _mm256_setzero_ps(), vcxz = _mm256_setzero_ps();
    __m256 vcyx = _mm256_setzero_ps(), vcyy = _mm256_setzero_ps(), vcyz = _mm256_setzero_ps();
    __m256 vczx = _mm256_setzero_ps(), vczy = _mm256_setzero_ps(), vczz = _mm256_setzero_ps();

    int i = 0;
    const int n8 = nat & ~7;
    for (; i < n8; i += 8) {
        __m256 a_x = _mm256_loadu_ps(x1 + i), a_y = _mm256_loadu_ps(y1 + i), a_z = _mm256_loadu_ps(z1 + i);
        __m256 b_x = _mm256_loadu_ps(x2 + i), b_y = _mm256_loadu_ps(y2 + i), b_z = _mm256_loadu_ps(z2 + i);
        vsx1 = _mm256_add_ps(vsx1, a_x); vsy1 = _mm256_add_ps(vsy1, a_y); vsz1 = _mm256_add_ps(vsz1, a_z);
        vsx2 = _mm256_add_ps(vsx2, b_x); vsy2 = _mm256_add_ps(vsy2, b_y); vsz2 = _mm256_add_ps(vsz2, b_z);
        vcxx = _mm256_fmadd_ps(a_x, b_x, vcxx); vcxy = _mm256_fmadd_ps(a_x, b_y, vcxy); vcxz = _mm256_fmadd_ps(a_x, b_z, vcxz);
        vcyx = _mm256_fmadd_ps(a_y, b_x, vcyx); vcyy = _mm256_fmadd_ps(a_y, b_y, vcyy); vcyz = _mm256_fmadd_ps(a_y, b_z, vcyz);
        vczx = _mm256_fmadd_ps(a_z, b_x, vczx); vczy = _mm256_fmadd_ps(a_z, b_y, vczy); vczz = _mm256_fmadd_ps(a_z, b_z, vczz);
    }
    if (i < nat) {
        const int rem = nat - i;
        const __m256i v_lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256 m_tail  = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(rem), v_lane));
        __m256 a_x = _mm256_and_ps(_mm256_loadu_ps(x1 + i), m_tail);
        __m256 a_y = _mm256_and_ps(_mm256_loadu_ps(y1 + i), m_tail);
        __m256 a_z = _mm256_and_ps(_mm256_loadu_ps(z1 + i), m_tail);
        __m256 b_x = _mm256_and_ps(_mm256_loadu_ps(x2 + i), m_tail);
        __m256 b_y = _mm256_and_ps(_mm256_loadu_ps(y2 + i), m_tail);
        __m256 b_z = _mm256_and_ps(_mm256_loadu_ps(z2 + i), m_tail);
        vsx1 = _mm256_add_ps(vsx1, a_x); vsy1 = _mm256_add_ps(vsy1, a_y); vsz1 = _mm256_add_ps(vsz1, a_z);
        vsx2 = _mm256_add_ps(vsx2, b_x); vsy2 = _mm256_add_ps(vsy2, b_y); vsz2 = _mm256_add_ps(vsz2, b_z);
        vcxx = _mm256_fmadd_ps(a_x, b_x, vcxx); vcxy = _mm256_fmadd_ps(a_x, b_y, vcxy); vcxz = _mm256_fmadd_ps(a_x, b_z, vcxz);
        vcyx = _mm256_fmadd_ps(a_y, b_x, vcyx); vcyy = _mm256_fmadd_ps(a_y, b_y, vcyy); vcyz = _mm256_fmadd_ps(a_y, b_z, vcyz);
        vczx = _mm256_fmadd_ps(a_z, b_x, vczx); vczy = _mm256_fmadd_ps(a_z, b_y, vczy); vczz = _mm256_fmadd_ps(a_z, b_z, vczz);
    }

    const float invn = 1.0f / (float)nat;
    const float sx1 = hsum256_ps(vsx1), sy1 = hsum256_ps(vsy1), sz1 = hsum256_ps(vsz1);
    const float sx2 = hsum256_ps(vsx2), sy2 = hsum256_ps(vsy2), sz2 = hsum256_ps(vsz2);
    const float c1x = sx1 * invn, c1y = sy1 * invn, c1z = sz1 * invn;
    const float c2x = sx2 * invn, c2y = sy2 * invn, c2z = sz2 * invn;

    double mr[3][3];
    mr[0][0] = (double)(hsum256_ps(vcxx) - c1x * sx2);
    mr[0][1] = (double)(hsum256_ps(vcxy) - c1x * sy2);
    mr[0][2] = (double)(hsum256_ps(vcxz) - c1x * sz2);
    mr[1][0] = (double)(hsum256_ps(vcyx) - c1y * sx2);
    mr[1][1] = (double)(hsum256_ps(vcyy) - c1y * sy2);
    mr[1][2] = (double)(hsum256_ps(vcyz) - c1y * sz2);
    mr[2][0] = (double)(hsum256_ps(vczx) - c1z * sx2);
    mr[2][1] = (double)(hsum256_ps(vczy) - c1z * sy2);
    mr[2][2] = (double)(hsum256_ps(vczz) - c1z * sz2);

    double rr0 = mr[0][0]*mr[0][0] + mr[0][1]*mr[0][1] + mr[0][2]*mr[0][2];
    double rr1 = mr[0][0]*mr[1][0] + mr[0][1]*mr[1][1] + mr[0][2]*mr[1][2];
    double rr2 = mr[1][0]*mr[1][0] + mr[1][1]*mr[1][1] + mr[1][2]*mr[1][2];
    double rr3 = mr[0][0]*mr[2][0] + mr[0][1]*mr[2][1] + mr[0][2]*mr[2][2];
    double rr4 = mr[1][0]*mr[2][0] + mr[1][1]*mr[2][1] + mr[1][2]*mr[2][2];
    double rr5 = mr[2][0]*mr[2][0] + mr[2][1]*mr[2][1] + mr[2][2]*mr[2][2];
    double det = mr[0][0] * (mr[1][1]*mr[2][2] - mr[1][2]*mr[2][1])
               - mr[0][1] * (mr[1][0]*mr[2][2] - mr[1][2]*mr[2][0])
               + mr[0][2] * (mr[1][0]*mr[2][1] - mr[1][1]*mr[2][0]);
    double detsq = det * det;
    constexpr double inv3  = 1.0 / 3.0;
    constexpr double sqrt3 = 1.732050807568877;
    double spur = (rr0 + rr2 + rr5) * inv3;
    double cof  = (rr2*rr5 - rr4*rr4 + rr0*rr5 - rr3*rr3 + rr0*rr2 - rr1*rr1) * inv3;
    double e0 = spur, e1 = spur, e2 = spur;
    double h = (spur > 0.0) ? (spur * spur - cof) : -1.0;
    if (h > 0.0) {
        double g = (spur * cof - detsq) * 0.5 - spur * h;
        double sqrth = std::sqrt(h);
        double d1 = h*h*h - g*g;
        d1 = (d1 < 0.0) ? std::atan2(0.0, -g) * inv3 : std::atan2(std::sqrt(d1), -g) * inv3;
        double cth = sqrth * std::cos(d1);
        double sth = sqrth * sqrt3 * std::sin(d1);
        e0 +=  cth + cth;
        e1 += -cth + sth;
        e2 += -cth - sth;
    }
    e0 = (e0 < 0.0) ? 0.0 : std::sqrt(e0);
    e1 = (e1 < 0.0) ? 0.0 : std::sqrt(e1);
    e2 = (e2 < 0.0) ? 0.0 : std::sqrt(e2);
    double d_eig = (det < 0.0) ? (e0 + e1 - e2) : (e0 + e1 + e2);

    double ud[3][3];
    theobald_quat_to_rot(d_eig, mr, ud);
    u[0][0] = (float)ud[0][0]; u[0][1] = (float)ud[1][0]; u[0][2] = (float)ud[2][0];
    u[1][0] = (float)ud[0][1]; u[1][1] = (float)ud[1][1]; u[1][2] = (float)ud[2][1];
    u[2][0] = (float)ud[0][2]; u[2][1] = (float)ud[1][2]; u[2][2] = (float)ud[2][2];

    t[0] = c2x - u[0][0]*c1x - u[0][1]*c1y - u[0][2]*c1z;
    t[1] = c2y - u[1][0]*c1x - u[1][1]*c1y - u[1][2]*c1z;
    t[2] = c2z - u[2][0]*c1x - u[2][1]*c1y - u[2][2]*c1z;

    if (std::isnan(u[0][0]) || std::isnan(u[0][1]) || std::isnan(u[0][2]) ||
        std::isnan(u[1][0]) || std::isnan(u[1][1]) || std::isnan(u[1][2]) ||
        std::isnan(u[2][0]) || std::isnan(u[2][1]) || std::isnan(u[2][2])) {
        for (int k = 0; k < nat; k++) {
            fb_r1.x[k] = x1[k]; fb_r1.y[k] = y1[k]; fb_r1.z[k] = z1[k];
            fb_r2.x[k] = x2[k]; fb_r2.y[k] = y2[k]; fb_r2.z[k] = z2[k];
        }
        float rms_fb = 0.0f;
        Kabsch(fb_r1, fb_r2, nat, 2, &rms_fb, t, u);
    }
}

static int rotate_and_score_avx2(const Coordinates& xtm, const Coordinates& ytm,
                                 int n_ali, float d, int* __restrict i_ali,
                                 float* __restrict score1, float Lnorm,
                                 float score_d8, float d0, float* __restrict dist_buf,
                                 const float t[3], const float u[3][3]) {
    const float score_d8_cut = score_d8 * score_d8;
    const float inv_d02      = 1.0f / (d0 * d0);
    float d_tmp              = d * d;

    const __m256 vt0  = _mm256_set1_ps(t[0]),    vt1  = _mm256_set1_ps(t[1]),    vt2  = _mm256_set1_ps(t[2]);
    const __m256 vu00 = _mm256_set1_ps(u[0][0]), vu01 = _mm256_set1_ps(u[0][1]), vu02 = _mm256_set1_ps(u[0][2]);
    const __m256 vu10 = _mm256_set1_ps(u[1][0]), vu11 = _mm256_set1_ps(u[1][1]), vu12 = _mm256_set1_ps(u[1][2]);
    const __m256 vu20 = _mm256_set1_ps(u[2][0]), vu21 = _mm256_set1_ps(u[2][1]), vu22 = _mm256_set1_ps(u[2][2]);

    const __m256 vd8      = _mm256_set1_ps(score_d8_cut);
    const __m256 vinv_d02 = _mm256_set1_ps(inv_d02);
    const __m256 vone     = _mm256_set1_ps(1.0f);
    const __m256 vtwo     = _mm256_set1_ps(2.0f);
    const __m256 vd_tmp0  = _mm256_set1_ps(d_tmp);
    const __m256i v_step8 = _mm256_set1_epi32(8);
    __m256i v_idx_base    = _mm256_set1_epi32(0);

    __m256 v_sum = _mm256_setzero_ps();
    int n_cut = 0;

    const int n8 = n_ali & ~7;
    int i = 0;
    for (; i < n8; i += 8) {
        __m256 xx = _mm256_load_ps(xtm.x + i), xy = _mm256_load_ps(xtm.y + i), xz = _mm256_load_ps(xtm.z + i);
        __m256 rx = _mm256_fmadd_ps(vu00, xx, _mm256_fmadd_ps(vu01, xy, _mm256_fmadd_ps(vu02, xz, vt0)));
        __m256 ry = _mm256_fmadd_ps(vu10, xx, _mm256_fmadd_ps(vu11, xy, _mm256_fmadd_ps(vu12, xz, vt1)));
        __m256 rz = _mm256_fmadd_ps(vu20, xx, _mm256_fmadd_ps(vu21, xy, _mm256_fmadd_ps(vu22, xz, vt2)));
        __m256 dx = _mm256_sub_ps(rx, _mm256_load_ps(ytm.x + i));
        __m256 dy = _mm256_sub_ps(ry, _mm256_load_ps(ytm.y + i));
        __m256 dz = _mm256_sub_ps(rz, _mm256_load_ps(ytm.z + i));
        __m256 di = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dz, dz)));
        _mm256_store_ps(dist_buf + i, di);

        __m256 m_d8 = _mm256_cmp_ps(di, vd8, _CMP_LT_OQ);
        __m256 den  = _mm256_fmadd_ps(di, vinv_d02, vone);
        __m256 r0   = _mm256_rcp_ps(den);
        __m256 term = _mm256_mul_ps(r0, _mm256_fnmadd_ps(den, r0, vtwo));
        v_sum = _mm256_add_ps(v_sum, _mm256_and_ps(m_d8, term));

        int mask = _mm256_movemask_ps(_mm256_cmp_ps(di, vd_tmp0, _CMP_LT_OQ));
        if (mask) {
            __m256i perm = _mm256_load_si256((const __m256i*)COMPRESS_LUT[mask]);
            _mm256_storeu_si256((__m256i*)(i_ali + n_cut), _mm256_add_epi32(v_idx_base, perm));
            n_cut += __builtin_popcount((unsigned)mask);
        }
        v_idx_base = _mm256_add_epi32(v_idx_base, v_step8);
    }
    if (i < n_ali) {
        const int rem = n_ali - i;
        const int valid_mask = (1 << rem) - 1;
        const __m256i v_lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
        const __m256 m_tail  = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(rem), v_lane));
        __m256 xx = _mm256_load_ps(xtm.x + i), xy = _mm256_load_ps(xtm.y + i), xz = _mm256_load_ps(xtm.z + i);
        __m256 rx = _mm256_fmadd_ps(vu00, xx, _mm256_fmadd_ps(vu01, xy, _mm256_fmadd_ps(vu02, xz, vt0)));
        __m256 ry = _mm256_fmadd_ps(vu10, xx, _mm256_fmadd_ps(vu11, xy, _mm256_fmadd_ps(vu12, xz, vt1)));
        __m256 rz = _mm256_fmadd_ps(vu20, xx, _mm256_fmadd_ps(vu21, xy, _mm256_fmadd_ps(vu22, xz, vt2)));
        __m256 dx = _mm256_sub_ps(rx, _mm256_load_ps(ytm.x + i));
        __m256 dy = _mm256_sub_ps(ry, _mm256_load_ps(ytm.y + i));
        __m256 dz = _mm256_sub_ps(rz, _mm256_load_ps(ytm.z + i));
        __m256 di = _mm256_fmadd_ps(dx, dx, _mm256_fmadd_ps(dy, dy, _mm256_mul_ps(dz, dz)));
        _mm256_store_ps(dist_buf + i, di);

        __m256 m_d8 = _mm256_and_ps(_mm256_cmp_ps(di, vd8, _CMP_LT_OQ), m_tail);
        __m256 den  = _mm256_fmadd_ps(di, vinv_d02, vone);
        __m256 r0   = _mm256_rcp_ps(den);
        __m256 term = _mm256_mul_ps(r0, _mm256_fnmadd_ps(den, r0, vtwo));
        v_sum = _mm256_add_ps(v_sum, _mm256_and_ps(m_d8, term));

        int mask = _mm256_movemask_ps(_mm256_cmp_ps(di, vd_tmp0, _CMP_LT_OQ)) & valid_mask;
        if (mask) {
            __m256i perm = _mm256_load_si256((const __m256i*)COMPRESS_LUT[mask]);
            _mm256_storeu_si256((__m256i*)(i_ali + n_cut), _mm256_add_epi32(v_idx_base, perm));
            n_cut += __builtin_popcount((unsigned)mask);
        }
    }

    int inc = 0;
    while (n_cut < 3 && n_ali > 3) {
        inc++;
        double dinc = (double)d + (double)inc * 0.5;
        d_tmp = (float)(dinc * dinc);
        n_cut = 0;
        for (int k = 0; k < n_ali; k++) if (dist_buf[k] < d_tmp) i_ali[n_cut++] = k;
    }

    *score1 = hsum256_ps(v_sum) / Lnorm;
    return n_cut;
}

static double tmscore8_search_standard_avx2(Coordinates& r1, Coordinates& r2,
                                            const Coordinates& xtm, const Coordinates& ytm,
                                            int Lali, int simplify_step,
                                            float local_d0_search, float score_d8, float d0,
                                            float* __restrict dist_buf,
                                            int* __restrict i_ali, int* __restrict k_ali) {
    float score_max = -1.0f, score = 0.0f;
    float t[3], u[3][3];
    const int n_it = 20;
    const int n_init_max = 6;
    int L_ini[n_init_max];
    int L_ini_min = (Lali < 4) ? Lali : 4;
    int n_init = 0;
    int ii = 0;
    for (; ii < n_init_max - 1; ii++) {
        n_init++;
        L_ini[ii] = Lali >> ii;
        if (L_ini[ii] <= L_ini_min) { L_ini[ii] = L_ini_min; break; }
    }
    if (ii == n_init_max - 1) { n_init++; L_ini[ii] = L_ini_min; }

    for (int i_init = 0; i_init < n_init; i_init++) {
        const int L_frag = L_ini[i_init];
        const int iL_max = Lali - L_frag;
        int i = 0;
        while (true) {
            for (int k = 0; k < L_frag; k++) k_ali[k] = k + i;
            int ka = L_frag;
            kabsch_nocopy_avx2(L_frag, xtm.x + i, xtm.y + i, xtm.z + i,
                               ytm.x + i, ytm.y + i, ytm.z + i, t, u, r1, r2);
            float d = local_d0_search - 1.0f;
            int n_cut = rotate_and_score_avx2(xtm, ytm, Lali, d, i_ali, &score,
                                              (float)Lali, score_d8, d0, dist_buf, t, u);
            if (score > score_max) score_max = score;
            d = local_d0_search + 1.0f;
            for (int it = 0; it < n_it; it++) {
                ka = n_cut;
                for (int k = 0; k < n_cut; k++) {
                    int m = i_ali[k];
                    r1.x[k] = xtm.x[m]; r1.y[k] = xtm.y[m]; r1.z[k] = xtm.z[m];
                    r2.x[k] = ytm.x[m]; r2.y[k] = ytm.y[m]; r2.z[k] = ytm.z[m];
                    k_ali[k] = m;
                }
                kabsch_nocopy_avx2(n_cut, r1.x, r1.y, r1.z, r2.x, r2.y, r2.z, t, u, r1, r2);
                n_cut = rotate_and_score_avx2(xtm, ytm, Lali, d, i_ali, &score,
                                              (float)Lali, score_d8, d0, dist_buf, t, u);
                if (score > score_max) score_max = score;
                if (n_cut == ka && std::memcmp(i_ali, k_ali, (size_t)n_cut * sizeof(int)) == 0) break;
            }
            if (i < iL_max) { i += simplify_step; if (i > iL_max) i = iL_max; }
            else break;
        }
    }
    return (double)score_max;
}

struct MiniTMVec {
    int maxL;
    Coordinates r1, r2, xtm, ytm;
    float* dist_buf;
    int* i_ali;
    int* k_ali;

    explicit MiniTMVec(int L) : maxL(L + 16), r1(L + 16), r2(L + 16), xtm(L + 16), ytm(L + 16) {
        dist_buf = zerop_alloc_aligned64_f32((size_t)maxL);
        i_ali    = (int*)aligned_alloc(64, (((size_t)maxL * sizeof(int)) + 63u) & ~size_t(63u));
        k_ali    = (int*)aligned_alloc(64, (((size_t)maxL * sizeof(int)) + 63u) & ~size_t(63u));
    }
    ~MiniTMVec() { free(dist_buf); free(i_ali); free(k_ali); }

    double approxTM(const Path& p, const QueryProfile& Q,
                    const float* __restrict tcx, const float* __restrict tcy, const float* __restrict tcz,
                    bool fast1) {
        if (!g_rescore3d_legacy) return zerop::tm_ms(p, Q.qcx.data(), Q.qcy.data(), Q.qcz.data(), tcx, tcy, tcz);
        const int K = (int)p.size();
        const float* __restrict qcx = Q.qcx.data();
        const float* __restrict qcy = Q.qcy.data();
        const float* __restrict qcz = Q.qcz.data();
        for (int k = 0; k < K; k++) {
            int qi = p[k].first, ti = p[k].second;
            xtm.x[k] = tcx[ti]; xtm.y[k] = tcy[ti]; xtm.z[k] = tcz[ti];
            ytm.x[k] = qcx[qi]; ytm.y[k] = qcy[qi]; ytm.z[k] = qcz[qi];
        }
        for (int k = K; k < K + 8; k++) {
            xtm.x[k] = 0.0f; xtm.y[k] = 0.0f; xtm.z[k] = 0.0f;
            ytm.x[k] = 0.0f; ytm.y[k] = 0.0f; ytm.z[k] = 0.0f;
        }
        int normLen = std::min(p.back().first - p.front().first, p.back().second - p.front().second);
        if (normLen < 1) normLen = 1;
        float D0_MIN, Lnorm, score_d8, d0, d0_search, dcu0;
        parameter_set4search(normLen, normLen, D0_MIN, Lnorm, score_d8, d0, d0_search, dcu0);
        double tm_det = tmscore8_search_standard_avx2(
            r1, r2, xtm, ytm, K, 40, d0_search, score_d8, d0, dist_buf, i_ali, k_ali) * (double)K / (double)Lnorm;
        if (fast1) return tm_det;
        float d0_std = 0.5f;
        if (Lnorm > 21.0f) {
            d0_std = (float)(1.24 * std::pow((double)Lnorm - 15.0, 1.0 / 3.0) - 1.8);
            if (d0_std < 0.5f) d0_std = 0.5f;
        }
        double tm_aln = tmscore8_search_standard_avx2(
            r1, r2, xtm, ytm, K, 40, d0_std, score_d8, d0_std, dist_buf, i_ali, k_ali) * (double)K / (double)Lnorm;
        return std::max(tm_det, tm_aln);
    }
};
#else  // !ZEROP_WITH_TMALIGN: MIT build -- TM_ms only, no TM-align search code.
struct MiniTMVec {
    explicit MiniTMVec(int /*L*/) {}
    double approxTM(const Path& p, const QueryProfile& Q,
                    const float* __restrict tcx, const float* __restrict tcy, const float* __restrict tcz,
                    bool /*fast1*/) {
        if (g_rescore3d_legacy) zerop_no_tmalign();
        return zerop::tm_ms(p, Q.qcx.data(), Q.qcy.data(), Q.qcz.data(), tcx, tcy, tcz);
    }
};
#endif  // ZEROP_WITH_TMALIGN

// ============================================================================
// Stage-1 F16C+AVX2 On-Disk mmap Tier-0 Search (Zero Gallery Float32 Conversion)
// ============================================================================
static inline void dot512_fp16_4q_2t(const float* __restrict q0, const float* __restrict q1,
                                     const float* __restrict q2, const float* __restrict q3,
                                     const uint16_t* __restrict t0_h, const uint16_t* __restrict t1_h,
                                     int D0, float* out_s0, float* out_s1) {
    __m256 a00 = _mm256_setzero_ps(), a10 = _mm256_setzero_ps(), a20 = _mm256_setzero_ps(), a30 = _mm256_setzero_ps();
    __m256 a01 = _mm256_setzero_ps(), a11 = _mm256_setzero_ps(), a21 = _mm256_setzero_ps(), a31 = _mm256_setzero_ps();
    for (int k = 0; k < D0; k += 8) {
        __m256 vt0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(t0_h + k)));
        __m256 vt1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(t1_h + k)));
        __m256 vq0 = _mm256_load_ps(q0 + k);
        __m256 vq1 = _mm256_load_ps(q1 + k);
        __m256 vq2 = _mm256_load_ps(q2 + k);
        __m256 vq3 = _mm256_load_ps(q3 + k);
        a00 = _mm256_fmadd_ps(vq0, vt0, a00);
        a10 = _mm256_fmadd_ps(vq1, vt0, a10);
        a20 = _mm256_fmadd_ps(vq2, vt0, a20);
        a30 = _mm256_fmadd_ps(vq3, vt0, a30);
        a01 = _mm256_fmadd_ps(vq0, vt1, a01);
        a11 = _mm256_fmadd_ps(vq1, vt1, a11);
        a21 = _mm256_fmadd_ps(vq2, vt1, a21);
        a31 = _mm256_fmadd_ps(vq3, vt1, a31);
    }
    out_s0[0] = hsum256_ps(a00); out_s0[1] = hsum256_ps(a10);
    out_s0[2] = hsum256_ps(a20); out_s0[3] = hsum256_ps(a30);
    out_s1[0] = hsum256_ps(a01); out_s1[1] = hsum256_ps(a11);
    out_s1[2] = hsum256_ps(a21); out_s1[3] = hsum256_ps(a31);
}

static void stage1_mmap_fp16_select(const MmapDB& qdb, const std::vector<uint32_t>& q_dom_ids,
                                    const std::vector<int>& self_tids,
                                    const MmapDB& tdb, int topk,
                                    bool thresh_mode, float stage1_thresh,
                                    int stage1_min_k, int stage1_max_k,
                                    std::vector<std::vector<uint32_t>>& out_cands,
                                    std::vector<std::vector<float>>* out_s1) {
    const int Q_cnt = (int)q_dom_ids.size();
    const int N_tgt = (int)tdb.hdr->n_doms;
    const int D0    = (int)tdb.hdr->tier0_dim;
    out_cands.assign(Q_cnt, {});
    if (out_s1) out_s1->assign(Q_cnt, {});
    if (Q_cnt == 0 || N_tgt == 0 || (!thresh_mode && topk <= 0)) return;

    const int K_keep = std::min(topk, (int)tdb.hdr->n_alignable);
    AlignedBuf q_f32_buf((size_t)(Q_cnt + 4) * D0 * sizeof(float));
    float* q_f32 = (float*)q_f32_buf.ptr;
    std::memset(q_f32, 0, q_f32_buf.bytes);

    #pragma omp parallel for schedule(static)
    for (int qi = 0; qi < Q_cnt; qi++) {
        const uint16_t* src = qdb.tier0_fp16 + (size_t)q_dom_ids[qi] * D0;
        float* dst = q_f32 + (size_t)qi * D0;
        for (int k = 0; k < D0; k += 8) {
            _mm256_store_ps(dst + k, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(src + k))));
        }
    }

    constexpr int BQ = 64;
    std::vector<float> scores_blk((size_t)std::min(Q_cnt, BQ) * N_tgt);

    for (int q_base = 0; q_base < Q_cnt; q_base += BQ) {
        const int bq = std::min(BQ, Q_cnt - q_base);
        const int bq4 = (bq + 3) & ~3;

        #pragma omp parallel
        {
            // 1. Streaming F16C+AVX2 inner products directly over mmap'd tdb.tier0_fp16
            #pragma omp for schedule(static, 32)
            for (int t = 0; t < N_tgt; t += 2) {
                const bool ok0 = (tdb.doms[t].L > 0);
                const bool has1 = (t + 1 < N_tgt);
                const bool ok1 = has1 && (tdb.doms[t + 1].L > 0);
                if (ok0 && ok1) {
                    const uint16_t* t0_h = tdb.tier0_fp16 + (size_t)t * D0;
                    const uint16_t* t1_h = tdb.tier0_fp16 + (size_t)(t + 1) * D0;
                    for (int dq = 0; dq < bq4; dq += 4) {
                        float s0[4], s1[4];
                        dot512_fp16_4q_2t(
                            q_f32 + (size_t)(q_base + dq + 0) * D0,
                            q_f32 + (size_t)(q_base + dq + 1) * D0,
                            q_f32 + (size_t)(q_base + dq + 2) * D0,
                            q_f32 + (size_t)(q_base + dq + 3) * D0,
                            t0_h, t1_h, D0, s0, s1);
                        for (int r = 0; r < 4 && dq + r < bq; r++) {
                            scores_blk[(size_t)(dq + r) * N_tgt + t]     = s0[r];
                            scores_blk[(size_t)(dq + r) * N_tgt + t + 1] = s1[r];
                        }
                    }
                } else {
                    for (int sub = 0; sub < 2 && t + sub < N_tgt; sub++) {
                        int tid = t + sub;
                        if (tdb.doms[tid].L == 0) {
                            for (int dq = 0; dq < bq; dq++) scores_blk[(size_t)dq * N_tgt + tid] = -1e30f;
                        } else {
                            const uint16_t* th = tdb.tier0_fp16 + (size_t)tid * D0;
                            for (int dq = 0; dq < bq; dq++) {
                                const float* qv = q_f32 + (size_t)(q_base + dq) * D0;
                                __m256 acc = _mm256_setzero_ps();
                                for (int k = 0; k < D0; k += 8) {
                                    acc = _mm256_fmadd_ps(_mm256_load_ps(qv + k),
                                                          _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)(th + k))), acc);
                                }
                                scores_blk[(size_t)dq * N_tgt + tid] = hsum256_ps(acc);
                            }
                        }
                    }
                }
            }

            // 2. Parallel per-query ranking and either fixed-top-k or nested threshold admission.
            std::vector<uint32_t> idx_buf(N_tgt);
            #pragma omp for schedule(static)
            for (int dq = 0; dq < bq; dq++) {
                int qi = q_base + dq;
                float* srow = &scores_blk[(size_t)dq * N_tgt];
                int self_id = self_tids[qi];
                if (self_id >= 0 && self_id < N_tgt) srow[self_id] = -1e30f;

                int n_cand = 0;
                for (int t = 0; t < N_tgt; t++) {
                    if (tdb.doms[t].L > 0 && t != self_id && std::isfinite(srow[t])) idx_buf[n_cand++] = (uint32_t)t;
                }
                auto cmp = [srow](uint32_t a, uint32_t b) {
                    return (srow[a] != srow[b]) ? (srow[a] > srow[b]) : (a < b);
                };

                int admit_n = 0;
                if (thresh_mode) {
                    auto it_pass = std::partition(idx_buf.begin(), idx_buf.begin() + n_cand,
                                                  [srow, stage1_thresh](uint32_t tid) { return srow[tid] >= stage1_thresh; });
                    const int p_end = (int)(it_pass - idx_buf.begin());
                    if (stage1_max_k > 0 && p_end >= stage1_max_k) {
                        if (stage1_max_k < p_end) {
                            std::nth_element(idx_buf.begin(), idx_buf.begin() + stage1_max_k, idx_buf.begin() + p_end, cmp);
                        }
                        std::sort(idx_buf.begin(), idx_buf.begin() + stage1_max_k, cmp);
                        admit_n = stage1_max_k;
                    } else if (p_end >= stage1_min_k) {
                        std::sort(idx_buf.begin(), idx_buf.begin() + p_end, cmp);
                        admit_n = p_end;
                    } else {
                        const int need = std::min(stage1_min_k, n_cand);
                        if (need < n_cand) {
                            std::nth_element(idx_buf.begin() + p_end, idx_buf.begin() + need, idx_buf.begin() + n_cand, cmp);
                        }
                        std::sort(idx_buf.begin(), idx_buf.begin() + need, cmp);
                        admit_n = need;
                    }
                } else {
                    const int kk = std::min(K_keep, n_cand);
                    if (kk < n_cand) {
                        std::nth_element(idx_buf.begin(), idx_buf.begin() + kk, idx_buf.begin() + n_cand, cmp);
                    }
                    std::sort(idx_buf.begin(), idx_buf.begin() + kk, cmp);
                    admit_n = kk;
                }

                out_cands[qi].assign(idx_buf.begin(), idx_buf.begin() + admit_n);
                if (out_s1) {
                    std::vector<float>& s1dst = (*out_s1)[qi];
                    s1dst.resize((size_t)admit_n);
                    for (int i = 0; i < admit_n; i++) s1dst[(size_t)i] = srow[idx_buf[i]];
                }
            }
        }
    }
}

static void stage1_mmap_fp16_topk(const MmapDB& qdb, const std::vector<uint32_t>& q_dom_ids,
                                  const std::vector<int>& self_tids,
                                  const MmapDB& tdb, int topk,
                                  std::vector<std::vector<uint32_t>>& out_cands,
                                  std::vector<std::vector<float>>* out_s1 = nullptr) {
    stage1_mmap_fp16_select(qdb, q_dom_ids, self_tids, tdb, topk,
                            false, 0.0f, 0, 0, out_cands, out_s1);
}

static void stage1_mmap_fp16_thresh(const MmapDB& qdb, const std::vector<uint32_t>& q_dom_ids,
                                    const std::vector<int>& self_tids,
                                    const MmapDB& tdb, float stage1_thresh,
                                    int stage1_min_k, int stage1_max_k,
                                    std::vector<std::vector<uint32_t>>& out_cands,
                                    std::vector<std::vector<float>>* out_s1 = nullptr) {
    stage1_mmap_fp16_select(qdb, q_dom_ids, self_tids, tdb, 0,
                            true, stage1_thresh, stage1_min_k, stage1_max_k, out_cands, out_s1);
}

// ============================================================================
// Built-in Self-Test: F16C, AVX2 Shift, 180-deg Reverse Invariance, & Q-Striped Trace
// ============================================================================
static int run_self_test() {
    // 1. F16C round-trip check
    for (int k = 1; k <= 100; k++) {
        float x = (float)k * 0.0075f;
        float y = fp16_to_fp32(fp32_to_fp16(x));
        if (std::abs(x - y) > 1e-3f) { std::cerr << "FAIL fp16 " << x << " vs " << y << "\n"; return 1; }
    }

    // 2. Test Q-striped fwd + 180-deg-rotated rev + bounded uint8 trace vs exact scalar int16 Gotoh SW
    std::mt19937 rng(20261118);
    const int16_t go = 160, ge = 16;
    for (int tc = 0; tc < 60; tc++) {
        int n = 2 + (rng() % 97);   // query length
        int m = 2 + (rng() % 115);  // target length
        int segQ = (n + 15) / 16;
        std::vector<int16_t> u_raw((size_t)n * m);
        std::vector<int16_t> bfwd(n, 0), brev(n, 0);
        for (int i = 0; i < n * m; i++) {
            u_raw[i] = (tc % 3 == 0) ? (int16_t)((int)(rng() % 340) - 120)
                                     : (int16_t)((int)(rng() % 200) - 130);
        }
        for (int i = 0; i < n; i++) {
            bfwd[i] = (int16_t)((int)(rng() % 25) - 12);
            brev[i] = (int16_t)((int)(rng() % 25) - 12);
        }
        if (tc % 2 == 1 && n > 20) {
            u_raw[0 * m + (rng() % m)] = 950; // force multi-wrap lazy-E across all query segments!
        }

        auto scalar_sw = [&](bool rev_q) -> int16_t {
            std::vector<int16_t> hp(m + 1, SW_ZERO), hc(m + 1, SW_ZERO), fc(m + 1, SW_NEGINF);
            int16_t best = SW_ZERO;
            for (int i = 1; i <= n; i++) {
                hc[0] = SW_ZERO;
                int16_t E = SW_NEGINF;
                int src_i = rev_q ? (n - i) : (i - 1);
                int16_t bi_val = rev_q ? brev[i - 1] : bfwd[i - 1];
                for (int j = 1; j <= m; j++) {
                    int16_t eo = (int16_t)std::max(-32768, (int)hc[j - 1] - go);
                    int16_t ee = (int16_t)std::max(-32768, (int)E - ge);
                    E = (ee > eo) ? ee : eo;
                    int16_t fo = (int16_t)std::max(-32768, (int)hp[j] - go);
                    int16_t fe = (int16_t)std::max(-32768, (int)fc[j] - ge);
                    int16_t F = (fe > fo) ? fe : fo;
                    fc[j] = F;
                    int hd_i = (int)hp[j - 1] + (int)u_raw[src_i * m + (j - 1)] + (int)bi_val;
                    int16_t hd = (int16_t)std::min(32767, std::max(-32768, hd_i));
                    int16_t h = SW_ZERO;
                    if (hd > h) h = hd;
                    if (E > h)  h = E;
                    if (F > h)  h = F;
                    hc[j] = h;
                    if (h > best) best = h;
                }
                std::swap(hp, hc);
            }
            return best;
        };

        int16_t ref_fwd = scalar_sw(false);
        int16_t ref_rev = scalar_sw(true);

        // Pack u_raw + bfwd into Q-striped layout [m * segQ], plus q_rev_delta[segQ]
        AlignedBuf u_buf((size_t)m * segQ * 32), del_buf((size_t)segQ * 32),
                   hp_b((size_t)segQ * 32), hc_b((size_t)segQ * 32),
                   fc_b((size_t)segQ * 32), hb_b((size_t)segQ * 32),
                   tr_b((size_t)m * segQ * 16);
        int16_t* us = (int16_t*)u_buf.ptr;
        int16_t* ds = (int16_t*)del_buf.ptr;
        for (int s = 0; s < segQ; s++) {
            for (int l = 0; l < 16; l++) {
                int i = l * segQ + s;
                ds[s * 16 + l] = (i < n) ? (int16_t)(brev[n - 1 - i] - bfwd[i]) : 0;
                for (int j = 0; j < m; j++) {
                    us[(j * segQ + s) * 16 + l] = (i < n) ? (int16_t)(u_raw[i * m + j] + bfwd[i]) : (int16_t)-32000;
                }
            }
        }

        int bi = -1, bj = -1;
        int16_t got_fwd = farrar_qstriped_fwd_endpos_avx2(
            (const __m256i*)u_buf.ptr, n, m, segQ, go, ge, true,
            (__m256i*)hp_b.ptr, (__m256i*)hc_b.ptr, (__m256i*)fc_b.ptr, (__m256i*)hb_b.ptr, bi, bj);
        int16_t got_rev = farrar_qstriped_rev_score_avx2(
            (const __m256i*)u_buf.ptr, (const __m256i*)del_buf.ptr, true, m, segQ, go, ge, SW_SAT_LIM,
            (__m256i*)hp_b.ptr, (__m256i*)hc_b.ptr, (__m256i*)fc_b.ptr);

        if (got_fwd != ref_fwd || got_rev != ref_rev) {
            std::cerr << "FAIL tc=" << tc << " fwd=" << got_fwd << "/" << ref_fwd
                      << " rev=" << got_rev << "/" << ref_rev << "\n";
            return 1;
        }

        if (ref_fwd > SW_ZERO && ref_fwd < SW_SAT_LIM) {
            farrar_qstriped_trace_prefix_avx2(
                (const __m256i*)u_buf.ptr, bj, segQ, go, ge,
                (__m256i*)hp_b.ptr, (__m256i*)hc_b.ptr, (__m256i*)fc_b.ptr, (uint8_t*)tr_b.ptr);
            Path path;
            decode_qstriped_trace_u8((const uint8_t*)tr_b.ptr, segQ, bi, bj, path);
            if (path.empty() || path.back().first != bi || path.back().second != bj) {
                std::cerr << "FAIL trace endpoints tc=" << tc << "\n";
                return 1;
            }
            int pscore = 0;
            for (size_t k = 0; k < path.size(); k++) {
                if (k > 0) {
                    int di = path[k].first - path[k - 1].first;
                    int dj = path[k].second - path[k - 1].second;
                    if (di < 1 || dj < 1) { std::cerr << "FAIL non-monotonic path\n"; return 1; }
                    if (di > 1) pscore -= go + (di - 2) * ge;
                    if (dj > 1) pscore -= go + (dj - 2) * ge;
                }
                pscore += (int)u_raw[path[k].first * m + path[k].second] + (int)bfwd[path[k].first];
            }
            if (pscore != (int)ref_fwd - (int)SW_ZERO) {
                std::cerr << "FAIL trace score tc=" << tc << " got=" << pscore
                          << " exp=" << ((int)ref_fwd - (int)SW_ZERO) << "\n";
                return 1;
            }
        }
    }

    // 3. Unary-builder kernel-level tests: direct scalar reference, plus VNNI-256 bit-parity
    // across the D==55 direct fast path, the generic nPairs4==14 path, and a shorter generic path.
    {
        int b62_to_fs_ut[21];
        for (int i = 0; i < 20; i++) {
            char c = B62_ORDER[i];
            int fsi = 20;
            for (int j = 0; j < 20; j++) if (FS_ORDER[j] == c) { fsi = j; break; }
            b62_to_fs_ut[i] = fsi;
        }
        b62_to_fs_ut[20] = 20;
        short subM_ut[21][21];
        double pBack_ut[21];
        build_stock_submat(1.4, subM_ut, pBack_ut);
        float aa_pair_ut[21][21];
        std::memset(aa_pair_ut, 0, sizeof(aa_pair_ut));
        for (int a = 0; a < 21; a++) {
            for (int b = 0; b < 21; b++) aa_pair_ut[a][b] = 0.0f;
        }
        for (int a = 0; a < 20; a++) {
            for (int b = 0; b < 20; b++) aa_pair_ut[a][b] = 1.4f * B62[a][b];
        }

        const int n_ut = 19;
        const int m_ut = 11; // exercises 4-col, 2-col, and 1-col tails in a single pass
        const float cos_scale_ut = 55.0f, cos_shift_ut = -20.0f;
        const float sw_scale_ut = 16.0f / 2.1f;
#ifdef ZEROP_ENABLE_VNNI256
        int n_vnni_cases = 0;
#endif
        for (int D_ut : {55, 56, 40}) {
            for (int stock_pass = 0; stock_pass < 2; stock_pass++) {
                for (int bias_pass = 0; bias_pass < 2; bias_pass++) {
                    const bool stock_ut = (stock_pass != 0);
                    const bool bias_ut = (bias_pass != 0);
                    float aa_tbl_ut[21][21];
                    std::memset(aa_tbl_ut, 0, sizeof(aa_tbl_ut));
                    if (stock_ut) {
                        for (int a = 0; a < 21; a++)
                            for (int b = 0; b < 21; b++)
                                aa_tbl_ut[a][b] = (float)subM_ut[a][b];
                    } else {
                        for (int a = 0; a < 20; a++)
                            for (int b = 0; b < 20; b++)
                                aa_tbl_ut[a][b] = aa_pair_ut[a][b];
                    }

                    std::mt19937 urng(20261202u + (unsigned)D_ut * 131u + (unsigned)stock_pass * 17u + (unsigned)bias_pass);
                    std::vector<uint8_t> qfeat((size_t)n_ut * D_ut), tfeat((size_t)m_ut * D_ut);
                    std::vector<uint8_t> qaa(n_ut), taa(m_ut);
                    std::vector<float> qrs(n_ut), trs(m_ut);
                    for (int i = 0; i < n_ut; i++) {
                        qaa[i] = (uint8_t)((i * 7 + D_ut) % 21);
                        qrs[i] = 0.0025f + 0.0001f * (float)((i * 5 + D_ut) % 23);
                        for (int k = 0; k < D_ut; k++) {
                            int qv = (int)(urng() % 181) - 90;
                            qfeat[(size_t)i * D_ut + k] = (uint8_t)(qv + Q_INT8_MAX);
                        }
                    }
                    for (int j = 0; j < m_ut; j++) {
                        taa[j] = (uint8_t)((j * 11 + D_ut) % 21);
                        trs[j] = 0.0030f + 0.0001f * (float)((j * 3 + D_ut) % 19);
                        for (int k = 0; k < D_ut; k++) tfeat[(size_t)j * D_ut + k] = (uint8_t)(urng() % 181);
                    }
                    // Explicitly exercise both byte-range endpoints on both operands.
                    qfeat[0] = 0;
                    qfeat[(size_t)1 * D_ut] = 180;
                    qfeat[(size_t)(n_ut - 1) * D_ut + (D_ut - 1)] = 0;
                    tfeat[0] = 0;
                    tfeat[(size_t)1 * D_ut] = 180;
                    tfeat[(size_t)(m_ut - 1) * D_ut + (D_ut - 1)] = 180;

                    DomRec dr_ut{};
                    dr_ut.res_off = 0;
                    dr_ut.L = (uint16_t)n_ut;
                    DbHeader hdr_ut{};
                    hdr_ut.dim = D_ut;
                    MmapDB db_ut;
                    db_ut.hdr = &hdr_ut;
                    db_ut.doms = &dr_ut;
                    db_ut.feat_u8 = qfeat.data();
                    db_ut.rscale_f32 = qrs.data();
                    db_ut.aa_code = qaa.data();
                    QueryProfile qp_ut;
                    qp_ut.init_from_mmap(db_ut, 0, D_ut, cos_scale_ut, cos_shift_ut, sw_scale_ut,
                                         aa_tbl_ut, stock_ut, bias_ut, true, false,
                                         subM_ut, pBack_ut, 1.0f, b62_to_fs_ut);

                    const size_t bytes_ut = (size_t)m_ut * qp_ut.segQ * 32;
                    AlignedBuf ref_ut(bytes_ut), avx2_ut(bytes_ut), vnni_ut(bytes_ut);
                    build_unary_qstriped_mmap_scalar_ref(qp_ut, tfeat.data(), trs.data(), nullptr, taa.data(),
                                                         stock_ut, b62_to_fs_ut, m_ut, D_ut,
                                                         (__m256i*)ref_ut.ptr);
                    build_unary_qstriped_mmap_avx2(qp_ut, tfeat.data(), trs.data(), nullptr, taa.data(),
                                                   stock_ut, b62_to_fs_ut, m_ut, D_ut,
                                                   (__m256i*)avx2_ut.ptr);
                    if (std::memcmp(ref_ut.ptr, avx2_ut.ptr, bytes_ut) != 0) {
                        std::cerr << "FAIL unary scalar-vs-avx2 D=" << D_ut
                                  << " stock=" << stock_ut << " bias=" << bias_ut << "\n";
                        return 1;
                    }
#ifdef ZEROP_ENABLE_VNNI256
                    if (cpu_supports_vnni256()) {
                        build_unary_qstriped_mmap_vnni256(qp_ut, tfeat.data(), trs.data(), nullptr, taa.data(),
                                                          stock_ut, b62_to_fs_ut, m_ut, D_ut,
                                                          (__m256i*)vnni_ut.ptr);
                        if (std::memcmp(avx2_ut.ptr, vnni_ut.ptr, bytes_ut) != 0) {
                            std::cerr << "FAIL unary avx2-vs-vnni256 D=" << D_ut
                                      << " stock=" << stock_ut << " bias=" << bias_ut << "\n";
                            return 1;
                        }
                        n_vnni_cases++;
                    }
#endif


                    // Design-2 confidence-weighted builders: scalar, AVX2, and VNNI must agree bit-exactly
                    // for mixed confidence bytes. The query profile carries p_i in q_scale/q_conf_shift.
                    std::vector<uint8_t> qconf((size_t)n_ut), tconf((size_t)m_ut);
                    for (int i = 0; i < n_ut; i++) qconf[(size_t)i] = (uint8_t)((i * 37 + D_ut * 11) % 256);
                    for (int j = 0; j < m_ut; j++) tconf[(size_t)j] = (uint8_t)((j * 53 + D_ut * 7) % 256);
                    if (n_ut > 4) {
                        qconf[0] = 0; qconf[1] = 64; qconf[2] = 128; qconf[3] = 200; qconf[4] = 255;
                    }
                    if (m_ut > 4) {
                        tconf[0] = 0; tconf[1] = 64; tconf[2] = 128; tconf[3] = 200; tconf[4] = 255;
                    }
                    db_ut.conf_u8 = qconf.data();
                    QueryProfile qp_conf;
                    qp_conf.init_from_mmap(db_ut, 0, D_ut, cos_scale_ut, cos_shift_ut, sw_scale_ut,
                                           aa_tbl_ut, stock_ut, bias_ut, true, false,
                                           subM_ut, pBack_ut, 1.0f, b62_to_fs_ut, true);
                    AlignedBuf ref_conf(bytes_ut), avx2_conf_buf(bytes_ut), vnni_conf_buf(bytes_ut);
                    build_unary_qstriped_mmap_scalar_ref_conf(qp_conf, tfeat.data(), trs.data(), tconf.data(), taa.data(),
                                                              stock_ut, b62_to_fs_ut, m_ut, D_ut,
                                                              (__m256i*)ref_conf.ptr);
                    build_unary_qstriped_mmap_avx2_conf(qp_conf, tfeat.data(), trs.data(), tconf.data(), taa.data(),
                                                        stock_ut, b62_to_fs_ut, m_ut, D_ut,
                                                        (__m256i*)avx2_conf_buf.ptr);
                    if (std::memcmp(ref_conf.ptr, avx2_conf_buf.ptr, bytes_ut) != 0) {
                        const int16_t* a16 = (const int16_t*)ref_conf.ptr;
                        const int16_t* b16 = (const int16_t*)avx2_conf_buf.ptr;
                        size_t n16 = bytes_ut / 2, bad = 0;
                        for (size_t z = 0; z < n16; z++) if (a16[z] != b16[z]) {
                            std::cerr << "first_conf_mismatch z=" << z << " scalar=" << a16[z] << " avx2=" << b16[z] << "\n";
                            break;
                        }
                        for (size_t z = 0; z < n16; z++) bad += (a16[z] != b16[z]);
                        std::cerr << "FAIL conf unary scalar-vs-avx2 D=" << D_ut
                                  << " stock=" << stock_ut << " bias=" << bias_ut << " nbad=" << bad << "/" << n16 << "\n";
                        return 1;
                    }
#ifdef ZEROP_ENABLE_VNNI256
                    if (cpu_supports_vnni256()) {
                        build_unary_qstriped_mmap_vnni256_conf(qp_conf, tfeat.data(), trs.data(), tconf.data(), taa.data(),
                                                               stock_ut, b62_to_fs_ut, m_ut, D_ut,
                                                               (__m256i*)vnni_conf_buf.ptr);
                        if (std::memcmp(avx2_conf_buf.ptr, vnni_conf_buf.ptr, bytes_ut) != 0) {
                            const int16_t* a16 = (const int16_t*)avx2_conf_buf.ptr;
                            const int16_t* b16 = (const int16_t*)vnni_conf_buf.ptr;
                            size_t n16 = bytes_ut / 2, bad = 0;
                            for (size_t z = 0; z < n16; z++) if (a16[z] != b16[z]) {
                                std::cerr << "first_conf_vnni_mismatch z=" << z << " avx2=" << a16[z] << " vnni=" << b16[z] << "\n";
                                break;
                            }
                            for (size_t z = 0; z < n16; z++) bad += (a16[z] != b16[z]);
                            std::cerr << "FAIL conf unary avx2-vs-vnni256 D=" << D_ut
                                      << " stock=" << stock_ut << " bias=" << bias_ut << " nbad=" << bad << "/" << n16 << "\n";
                            return 1;
                        }
                    }
#endif
                }
            }
        }
        std::cout << "UNARY_SELF_TEST_OK: scalar==AVX2";
#ifdef ZEROP_ENABLE_VNNI256
        if (cpu_supports_vnni256()) std::cout << ", VNNI256 bit-identical (" << n_vnni_cases << " cases)";
#endif
        std::cout << "\n";
    }
    std::cout << "SELF_TEST_OK: F16C + 60x Q-striped AVX2 int16 fwd/180deg-rev/bounded-u8-trace bit-exact\n";
    return 0;
}

// ============================================================================
// Mode 1: `createdb` (pre-indexes coords + 55D feat + 512D Tier-0 -> compact disk DB)
// ============================================================================
static int run_createdb(int argc, char** argv) {
    if (argc < 6) {
        std::cerr << "Usage: sw_fast_0p_mmap_bdw createdb <coords_bin> <feat_bin> <tier0_f32_bin|none> <out_db_prefix>"
                  << " [--dim 55] [--tier0-dim 512] [--no-tier0] [--pad-names all_names.txt] [--conf-u8 conf.bin]\n";
        return 1;
    }
    std::string coords_path = argv[2];
    std::string feat_path   = argv[3];
    std::string tier0_path  = argv[4];
    std::string out_prefix  = argv[5];
    int D = 55, D0 = 512;
    bool no_tier0 = (tier0_path == "none" || tier0_path == "-");
    std::string pad_names_path;
    std::string conf_u8_path;

    for (int a = 6; a < argc; a++) {
        std::string arg = argv[a];
        if (arg == "--dim" && a + 1 < argc) D = std::stoi(argv[++a]);
        else if (arg == "--tier0-dim" && a + 1 < argc) D0 = std::stoi(argv[++a]);
        else if (arg == "--no-tier0") no_tier0 = true;
        else if (arg == "--pad-names" && a + 1 < argc) pad_names_path = argv[++a];
        else if ((arg == "--conf-u8" || arg == "--conf-bin") && a + 1 < argc) conf_u8_path = argv[++a];
        else { std::cerr << "Unknown createdb arg: " << arg << "\n"; return 1; }
    }
    if (no_tier0) D0 = 0;
    if (D <= 0 || D > 64) {
        std::cerr << "ERROR: --dim must be in 1..64 (got " << D << ")\n";
        return 1;
    }
    if (!no_tier0 && (D0 <= 0 || (D0 % 8) != 0)) {
        std::cerr << "ERROR: --tier0-dim must be a positive multiple of 8 (got " << D0 << ")\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    int aa_code_map[256];
    for (int i = 0; i < 256; i++) aa_code_map[i] = 20;
    for (int i = 0; i < 20; i++) aa_code_map[(unsigned char)B62_ORDER[i]] = i;

    std::ifstream fc(coords_path, std::ios::binary);
    if (!fc.good()) { std::cerr << "Cannot open " << coords_path << "\n"; return 1; }
    int n_align = 0;
    fc.read((char*)&n_align, sizeof(int));
    if (!fc || n_align < 0) { std::cerr << "ERROR: invalid or truncated coords file " << coords_path << "\n"; return 1; }

    struct RawDom {
        std::string name;
        int L = 0;
        std::vector<float> cx, cy, cz;
        std::vector<uint8_t> aac;
    };
    std::vector<RawDom> raws(n_align);
    std::unordered_map<std::string, int> align_map;
    align_map.reserve((size_t)n_align * 2);

    uint64_t total_res = 0;
    uint32_t max_L = 1;
    for (int i = 0; i < n_align; i++) {
        int nlen = 0;
        fc.read((char*)&nlen, sizeof(int));
        if (!fc || nlen < 0 || nlen > 65535) {
            std::cerr << "ERROR: invalid record name length in " << coords_path << '\n';
            return 1;
        }
        raws[i].name.resize(nlen);
        fc.read(raws[i].name.data(), nlen);
        int L = 0;
        fc.read((char*)&L, sizeof(int));
        if (!fc || nlen < 0 || nlen > 65535 || L < 0 || L > 65535) {
            std::cerr << "ERROR: invalid record length in " << coords_path << " (L=" << L << ", max 65535)\n";
            return 1;
        }
        raws[i].L = L;
        raws[i].cx.resize(L); raws[i].cy.resize(L); raws[i].cz.resize(L);
        fc.read((char*)raws[i].cx.data(), (size_t)L * sizeof(float));
        fc.read((char*)raws[i].cy.data(), (size_t)L * sizeof(float));
        fc.read((char*)raws[i].cz.data(), (size_t)L * sizeof(float));
        std::vector<char> aab(L);
        fc.read(aab.data(), L);
        if (!fc) { std::cerr << "ERROR: short read in " << coords_path << "\n"; return 1; }
        raws[i].aac.resize(L);
        for (int k = 0; k < L; k++) raws[i].aac[k] = (uint8_t)aa_code_map[(unsigned char)aab[k]];
        fc.seekg(L, std::ios::cur);
        align_map[raws[i].name] = i;
        total_res += (uint64_t)L;
        if ((uint32_t)L > max_L) max_L = (uint32_t)L;
    }

    std::vector<float> tier0_f32;
    if (D0 > 0) {
        std::ifstream ft0(tier0_path, std::ios::binary);
        if (!ft0.good()) { std::cerr << "Cannot open " << tier0_path << "\n"; return 1; }
        tier0_f32.resize((size_t)n_align * D0);
        ft0.read((char*)tier0_f32.data(), (std::streamsize)tier0_f32.size() * sizeof(float));
        if (!ft0) { std::cerr << "Short read on " << tier0_path << "\n"; return 1; }
    }

    std::ifstream fv(feat_path, std::ios::binary);
    if (!fv.good()) { std::cerr << "Cannot open " << feat_path << "\n"; return 1; }
    fv.seekg(0, std::ios::end);
    std::streamoff fv_bytes = fv.tellg();
    uint64_t need_fv_bytes = total_res * (uint64_t)D * sizeof(float);
    if (fv_bytes < 0 || (uint64_t)fv_bytes < need_fv_bytes) {
        std::cerr << "ERROR: truncated feature file " << feat_path
                  << " (got " << fv_bytes << " bytes, need " << need_fv_bytes << ")\n";
        return 1;
    }
    fv.seekg(0, std::ios::beg);

    // Build final domain catalog: all alignable domains first, plus any extra non-alignable names in --pad-names
    std::vector<std::string> final_names;
    std::vector<int> final_raw_idx;
    final_names.reserve(n_align + 2048);
    final_raw_idx.reserve(n_align + 2048);
    for (int i = 0; i < n_align; i++) {
        final_names.push_back(raws[i].name);
        final_raw_idx.push_back(i);
    }
    if (!pad_names_path.empty()) {
        std::ifstream fp(pad_names_path);
        std::string nm;
        while (fp >> nm) {
            if (align_map.find(nm) == align_map.end()) {
                final_names.push_back(nm);
                final_raw_idx.push_back(-1);
            }
        }
    }

    const uint32_t n_doms = (uint32_t)final_names.size();
    uint32_t hash_cap = 1;
    while (hash_cap < n_doms * 2) hash_cap <<= 1;

    std::vector<DomRec> dom_recs(n_doms);
    std::memset(dom_recs.data(), 0, dom_recs.size() * sizeof(DomRec));
    std::vector<HashSlot> htab(hash_cap, HashSlot{0u, 0xFFFFFFFFu});
    std::string names_blob;
    names_blob.reserve((size_t)n_doms * 12);

    std::ofstream of_t0;
    if (D0 > 0) of_t0.open(out_prefix + ".tier0_fp16", std::ios::binary);
    std::ofstream of_fu8(out_prefix + ".feat_u8", std::ios::binary);
    std::ofstream of_rs(out_prefix + ".rscale_f32", std::ios::binary);
    std::ofstream of_aa(out_prefix + ".aa", std::ios::binary);
    std::remove((out_prefix + ".ca_d16").c_str());
    std::ofstream of_ca(out_prefix + ".ca", std::ios::binary);
    std::ifstream in_conf;
    std::ofstream of_conf;
    if (!conf_u8_path.empty()) {
        in_conf.open(conf_u8_path, std::ios::binary);
        if (!in_conf.good()) { std::cerr << "Cannot open " << conf_u8_path << "\n"; return 1; }
        in_conf.seekg(0, std::ios::end);
        std::streamoff cb = in_conf.tellg();
        if (cb < 0 || (uint64_t)cb < total_res) {
            std::cerr << "ERROR: truncated confidence file " << conf_u8_path
                      << " (got " << cb << " bytes, need " << total_res << ")\n";
            return 1;
        }
        in_conf.seekg(0, std::ios::beg);
        of_conf.open(out_prefix + ".conf_u8", std::ios::binary);
    }

    std::vector<float> feat_dom;
    std::vector<uint8_t> fu8_dom;
    std::vector<float> rs_dom;
    std::vector<uint16_t> t0_h(D0);

    uint64_t cur_res_off = 0;
    for (uint32_t id = 0; id < n_doms; id++) {
        const std::string& nm = final_names[id];
        if (nm.size() > UINT16_MAX || names_blob.size() > UINT32_MAX) {
            std::cerr << "ERROR: name table exceeds 0PDBv4 limits\n";
            return 1;
        }
        DomRec& dr = dom_recs[id];
        dr.name_off = (uint32_t)names_blob.size();
        dr.name_len = (uint16_t)nm.size();
        names_blob.append(nm);
        names_blob.push_back('\0');

        uint32_t h = fnv1a_32(nm.data(), nm.size());
        uint32_t slot = h & (hash_cap - 1);
        while (htab[slot].dom_id != 0xFFFFFFFFu) slot = (slot + 1) & (hash_cap - 1);
        htab[slot].hash = h;
        htab[slot].dom_id = id;

        int ridx = final_raw_idx[id];
        if (ridx < 0) {
            dr.res_off = cur_res_off;
            dr.L = 0;
            dr.flags = 0;
            std::fill(t0_h.begin(), t0_h.end(), (uint16_t)0);
            if (D0 > 0) of_t0.write((const char*)t0_h.data(), (std::streamsize)D0 * sizeof(uint16_t));
            continue;
        }

        const RawDom& rd = raws[ridx];
        int L = rd.L;
        dr.res_off = cur_res_off;
        dr.L = (uint16_t)L;
        dr.flags = L > 0 ? 1 : 0;
        cur_res_off += (uint64_t)L;

        // Tier-0 fp32 -> L2-normalize -> fp16 (skipped when --no-tier0)
        if (D0 > 0) {
            const float* zf = &tier0_f32[(size_t)ridx * D0];
            double zn2 = 0.0;
            for (int k = 0; k < D0; k++) zn2 += (double)zf[k] * (double)zf[k];
            float zinv = (zn2 > 1e-24) ? (float)(1.0 / std::sqrt(zn2)) : 0.0f;
            for (int k = 0; k < D0; k++) t0_h[k] = fp32_to_fp16(zf[k] * zinv);
            of_t0.write((const char*)t0_h.data(), (std::streamsize)D0 * sizeof(uint16_t));
        }

        // 55D residue features -> L2-normalize -> exact 55 B/res uint8 + fp32 scale
        feat_dom.resize((size_t)L * D);
        fv.read((char*)feat_dom.data(), (std::streamsize)L * D * sizeof(float));
        if (!fv) { std::cerr << "ERROR: short read on " << feat_path << "\n"; return 1; }
        fu8_dom.resize((size_t)L * D);
        rs_dom.resize(L);
        zerop_feat55::quantize_createdb_rows(feat_dom.data(), L, fu8_dom.data(), rs_dom.data(), D);
        of_fu8.write((const char*)fu8_dom.data(), (std::streamsize)fu8_dom.size());
        of_rs.write((const char*)rs_dom.data(), (std::streamsize)L * sizeof(float));
        of_aa.write((const char*)rd.aac.data(), (std::streamsize)L);
        if (!conf_u8_path.empty()) {
            std::vector<uint8_t> cb((size_t)L);
            in_conf.read((char*)cb.data(), (std::streamsize)L);
            if (!in_conf) { std::cerr << "ERROR: short read on " << conf_u8_path << "\n"; return 1; }
            bool all255 = true;
            for (uint8_t c : cb) if (c != 255) { all255 = false; break; }
            if (all255) dr.flags |= 2u;
            of_conf.write((const char*)cb.data(), (std::streamsize)L);
        }
        of_ca.write((const char*)rd.cx.data(), (std::streamsize)L * sizeof(float));
        of_ca.write((const char*)rd.cy.data(), (std::streamsize)L * sizeof(float));
        of_ca.write((const char*)rd.cz.data(), (std::streamsize)L * sizeof(float));
    }

    DbHeader hdr;
    std::memset(&hdr, 0, sizeof(hdr));
    std::memcpy(hdr.magic, "0PDBv4", 6);
    hdr.n_doms      = n_doms;
    hdr.n_alignable = std::count_if(dom_recs.begin(), dom_recs.end(),
                                    [](const DomRec& d) { return d.L > 0; });
    hdr.dim         = (uint32_t)D;
    hdr.tier0_dim   = (uint32_t)D0;
    hdr.total_res   = total_res;
    hdr.max_L       = max_L;
    hdr.hash_cap    = hash_cap;
    hdr.names_bytes = (uint64_t)names_blob.size();
    hdr.reserved[0] = conf_u8_path.empty() ? 0u : 1u;

    if (conf_u8_path.empty()) std::remove((out_prefix + ".conf_u8").c_str());

    std::ofstream of_meta(out_prefix + ".meta", std::ios::binary);
    of_meta.write((const char*)&hdr, sizeof(hdr));
    of_meta.write((const char*)dom_recs.data(), (std::streamsize)dom_recs.size() * sizeof(DomRec));
    of_meta.write((const char*)htab.data(), (std::streamsize)htab.size() * sizeof(HashSlot));
    of_meta.write(names_blob.data(), (std::streamsize)names_blob.size());
    of_meta.close(); if (D0 > 0) of_t0.close(); of_fu8.close(); of_rs.close(); of_aa.close(); of_ca.close();
    if (of_conf.is_open()) of_conf.close();
    if (!of_meta || (D0 > 0 && !of_t0) || !of_fu8 || !of_rs || !of_aa || !of_ca || (!conf_u8_path.empty() && !of_conf)) {
        std::cerr << "ERROR: write failure while creating DB " << out_prefix << "\n";
        return 1;
    }

    std::remove((out_prefix + ".ca_d16").c_str());
    std::remove((out_prefix + ".seg_i32").c_str());
    if (no_tier0) std::remove((out_prefix + ".tier0_fp16").c_str());
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "CREATEDB_OK: prefix=" << out_prefix << " n_doms=" << n_doms
              << " n_alignable=" << hdr.n_alignable << " total_res=" << total_res
              << " seconds=" << el << "\n";
    return 0;
}


// ============================================================================
// Mode 1b: `compressca` (encode raw float32 .ca -> lossless delta-int16 .ca_d16)
// ============================================================================
// Absolute path with the parent directory resolved (the file itself need not exist).
static std::string compressca_canonical(const std::string& path) {
    const size_t slash = path.find_last_of('/');
    const std::string dir = slash == std::string::npos ? "." : (slash == 0 ? "/" : path.substr(0, slash));
    const std::string base = slash == std::string::npos ? path : path.substr(slash + 1);
    char buf[PATH_MAX];
    if (!::realpath(dir.c_str(), buf)) return path;
    std::string out(buf);
    if (out.empty() || out.back() != '/') out.push_back('/');
    return out + base;
}

// The output must not replace one of the DB's own sidecars (by name, symlink or hard link).
static bool compressca_output_aliases_db(const std::string& prefix, const std::string& out_path, std::string& which) {
    static const char* sfx[] = {".meta", ".aa", ".ca", ".feat_u8", ".rscale_f32", ".conf_u8", ".seg_i32", ".tier0_fp16"};
    const std::string out_c = compressca_canonical(out_path);
    struct stat so{};
    const bool out_exists = ::stat(out_path.c_str(), &so) == 0;
    for (const char* x : sfx) {
        const std::string side = prefix + x;
        struct stat ss{};
        if (out_c == compressca_canonical(side) ||
            (out_exists && ::stat(side.c_str(), &ss) == 0 && ss.st_dev == so.st_dev && ss.st_ino == so.st_ino)) {
            which = side;
            return true;
        }
    }
    return false;
}

static int run_compressca(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: sw_fast_0p_mmap compressca <db_prefix> [out_ca_path] [--scale 1000] [--verify]\n";
        return 1;
    }
    std::string prefix = argv[2];
    std::string out_path;
    double scale = 1000.0;
    bool verify = false;
    for (int a = 3; a < argc; a++) {
        std::string arg = argv[a];
        if (arg == "--scale" && a + 1 < argc) {
            scale = std::stod(argv[++a]);
        } else if (arg == "--verify") {
            verify = true;
        } else if (!arg.empty() && arg[0] != '-' && out_path.empty()) {
            out_path = arg;
        } else {
            std::cerr << "Unknown compressca arg: " << arg << "\n";
            return 1;
        }
    }
    if (out_path.empty()) out_path = prefix + ".ca_d16";
    {
        std::string which;
        if (compressca_output_aliases_db(prefix, out_path, which)) {
            std::cerr << "ERROR: compressca output " << out_path << " would overwrite the DB sidecar " << which
                      << "; write <db_prefix>.ca_d16 (the default) instead\n";
            return 1;
        }
    }
    if (!(scale > 0.0) || !std::isfinite(scale)) {
        std::cerr << "ERROR: invalid --scale " << scale << "\n";
        return 1;
    }

    auto t0 = std::chrono::steady_clock::now();
    MmapDB db;
    if (!db.open(prefix, false, true, false)) return 1;
    if (db.ca_is_d16) {
        std::cerr << "ERROR: " << prefix << " already uses 0PCAD16 delta-int16 .ca\n";
        return 1;
    }

    const uint32_t n_doms = db.hdr->n_doms;
    const uint64_t total_res = db.hdr->total_res;
    const size_t in_bytes = (size_t)total_res * 3u * sizeof(float);

    std::vector<float> anchors((size_t)n_doms * 3u, 0.0f);
    std::vector<int16_t> deltas((size_t)total_res * 3u, 0);
    std::vector<CaD16Jump> jumps;
    std::vector<uint8_t> segment_breaks;
    if (db.segment_ids) segment_breaks.resize(total_res / 8 + (total_res % 8 != 0));

    for (uint32_t d = 0; d < n_doms; d++) {
        const DomRec& dr = db.doms[d];
        if (dr.L == 0) continue;
        if (db.segment_ids) {
            for (uint64_t i = dr.res_off + 1; i < dr.res_off + dr.L; ++i)
                if (db.segment_ids[i] != db.segment_ids[i - 1])
                    segment_breaks[i / 8] |= 1u << (i % 8);
        }
        ca_d16_encode_domain(
            db.ca_soa + (size_t)dr.res_off * 3u,
            dr.res_off,
            dr.L,
            scale,
            &anchors[(size_t)d * 3u],
            &deltas[(size_t)dr.res_off * 3u],
            jumps
        );
    }
    std::sort(jumps.begin(), jumps.end(), [](const CaD16Jump& a, const CaD16Jump& b) {
        return a.global_res_idx < b.global_res_idx;
    });

    CaD16Header chdr{};
    std::memcpy(chdr.magic, "0PCAD16\0", 8);
    chdr.version = db.segment_ids ? 2 : 1;
    chdr.n_doms = n_doms;
    chdr.total_res = total_res;
    chdr.scale = scale;
    chdr.n_jumps = (uint64_t)jumps.size();
    chdr.flags = CA_D16_FLAG_META_CRC32;
    chdr.reserved[0] = (uint64_t)ca_d16_crc32(db.doms, (size_t)n_doms * sizeof(DomRec));

    double max_err = 0.0;
    uint64_t bit_mismatches = 0;
    if (verify) {
        CaD16View view{};
        view.active = true;
        view.scale = scale;
        view.n_jumps = (uint64_t)jumps.size();
        view.anchors = anchors.data();
        view.deltas = deltas.data();
        view.jumps = jumps.empty() ? nullptr : jumps.data();
        std::vector<float> dec;
        for (uint32_t d = 0; d < n_doms; d++) {
            const DomRec& dr = db.doms[d];
            if (dr.L == 0) continue;
            dec.resize((size_t)dr.L * 3u);
            if (!ca_d16_decode_soa(view, d, dr.res_off, dr.L, dec.data())) {
                std::cerr << "ERROR: decode failed during --verify on domain " << d << "\n";
                return 1;
            }
            const float* orig = db.ca_soa + (size_t)dr.res_off * 3u;
            for (size_t k = 0; k < (size_t)dr.L * 3u; k++) {
                if (!ca_d16_bits_eq(dec[k], orig[k])) {
                    bit_mismatches++;
                }
                if (std::isfinite(dec[k]) && std::isfinite(orig[k])) {
                    double e = std::abs((double)dec[k] - (double)orig[k]);
                    if (e > max_err) max_err = e;
                } else if (!ca_d16_bits_eq(dec[k], orig[k])) {
                    max_err = std::numeric_limits<double>::infinity();
                }
            }
        }
        if (bit_mismatches > 0) {
            std::cerr << "ERROR: --verify found " << bit_mismatches
                      << " bit mismatches (max_coord_err=" << max_err << ")\n";
            return 1;
        }
    }

    db.f_ca.close_map();
    db.f_meta.close_map();

    const size_t raw_jumps_off = sizeof(chdr) + anchors.size() * sizeof(float) + deltas.size() * sizeof(int16_t);
    size_t jumps_off = 0;
    if (!ca_d16_align8(raw_jumps_off, jumps_off)) {
        std::cerr << "ERROR: size overflow computing aligned jump offset\n";
        return 1;
    }
    const size_t pad_bytes = jumps_off - raw_jumps_off;
    static const uint8_t zero_pad[8] = {0};

    AtomicFileDraft draft(out_path);
    size_t out_bytes = 0;
    auto write = [&](const void* data, size_t size) {
        draft.write(data, size, out_bytes);
        out_bytes += size;
    };
    write(&chdr, sizeof(chdr));
    write(anchors.data(), anchors.size() * sizeof(float));
    write(deltas.data(), deltas.size() * sizeof(int16_t));
    write(zero_pad, pad_bytes);
    write(jumps.data(), jumps.size() * sizeof(CaD16Jump));
    write(segment_breaks.data(), segment_breaks.size());
    draft.publish();
    double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "COMPRESSCA_OK: out=" << out_path << " n_doms=" << n_doms
              << " total_res=" << total_res << " scale=" << scale
              << " n_jumps=" << jumps.size()
              << " in_bytes=" << in_bytes << " out_bytes=" << out_bytes
              << " ratio=" << (out_bytes ? (double)in_bytes / (double)out_bytes : 0.0);
    if (verify) std::cerr << " max_coord_err=" << max_err << " bit_mismatches=" << bit_mismatches;
    std::cerr << " seconds=" << el << "\n";
    return 0;
}

// ============================================================================
// Mode 2: `search` (mmap from disk, 0 preloaded RAM, Stage-1 + Stage-2 + TSV out)
// ============================================================================
struct HitOut {
    uint32_t tid;
    float score;
    float lddt;
    float tm;
};

static inline float geometric_factor(float lddt, double tmv) {
    const float product = std::max(0.0f, lddt) * (float)std::max(0.0, tmv);
    return std::sqrt(g_rescore3d_legacy ? product : std::min(product, 1.0f));
}

static float alignment_confidence(const Path& aln, const QueryProfile& Q, const uint8_t* tconf) {
    double sum = 0.0;
    for (const auto& pr : aln) {
        const float pi = Q.conf[(size_t)pr.first];
        const float pj = conf_decode_u8(tconf, pr.second);
        sum += (double)pi * (double)pj;
    }
    return (float)(sum / (double)aln.size());
}

static float gotoh_aa_only_fwd_minus_rev(const QueryProfile& Q, const uint8_t* taa, int m,
                                         const float aa_pair_tbl[21][21], bool stock_aa,
                                         const int* b62_to_fs, bool do_bias,
                                         float gap_open, float gap_extend,
                                         std::vector<float>& Hprev, std::vector<float>& Hcur,
                                         std::vector<float>& Fcol) {
    const auto& qaa = stock_aa ? Q.fsaa : Q.aa;
    auto scoring_row = [&](int i) {
        const float* row = aa_pair_tbl[qaa[i]];
        return [=](int j) {
            const uint8_t c = taa[j];
            return row[stock_aa ? b62_to_fs[std::min<int>(c, 20)] : std::min<int>(c, 19)];
        };
    };
    int bi, bj;
    const float fwd = gotohScoreOnlyFp32Rows(scoring_row, do_bias ? Q.bias_fwd.data() : nullptr,
                                             false, Q.L, m, gap_open, gap_extend, Hprev, Hcur, Fcol, bi, bj);
    const float rev = gotohScoreOnlyFp32Rows(scoring_row, do_bias ? Q.bias_rev.data() : nullptr,
                                             true, Q.L, m, gap_open, gap_extend, Hprev, Hcur, Fcol, bi, bj);
    return fwd - rev;
}


struct BnbCand {
    uint32_t tid;
    uint32_t ci;
    float score_1d;
    float u_bound;
    int bi;
    int bj;
};

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object };
    Type type = Type::Null;
    bool boolean = false;
    double number = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    std::vector<std::pair<std::string, JsonValue>> obj;
};

class MiniJsonParser {
public:
    explicit MiniJsonParser(const std::string& text) : text_(text) {}

    bool parse(JsonValue& out, std::string& err) {
        skip_ws();
        if (!parse_value(out, err, 0)) return false;
        skip_ws();
        if (pos_ != text_.size()) return fail(err, "trailing characters after JSON value");
        return true;
    }

private:
    const std::string& text_;
    size_t pos_ = 0;

    static bool is_ws(char c) {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r';
    }

    static int hex_digit(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back((char)cp);
        } else if (cp < 0x800) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    void skip_ws() {
        while (pos_ < text_.size() && is_ws(text_[pos_])) pos_++;
    }

    bool fail(std::string& err, const std::string& msg) const {
        err = msg + " at byte " + std::to_string(pos_);
        return false;
    }

    bool consume_literal(const char* lit) {
        const size_t n = std::strlen(lit);
        if (text_.compare(pos_, n, lit) != 0) return false;
        pos_ += n;
        return true;
    }

    bool parse_hex4(uint32_t& cp, std::string& err) {
        if (pos_ + 4 > text_.size()) return fail(err, "truncated unicode escape");
        cp = 0;
        for (int k = 0; k < 4; k++) {
            const int h = hex_digit(text_[pos_ + (size_t)k]);
            if (h < 0) return fail(err, "invalid unicode escape");
            cp = (cp << 4) | (uint32_t)h;
        }
        pos_ += 4;
        return true;
    }

    bool parse_string(std::string& out, std::string& err) {
        if (pos_ >= text_.size() || text_[pos_] != '"') return fail(err, "expected string");
        pos_++;
        out.clear();
        while (pos_ < text_.size()) {
            const unsigned char c = (unsigned char)text_[pos_++];
            if (c == '"') return true;
            if (c < 0x20) return fail(err, "unescaped control character in string");
            if (c != '\\') {
                out.push_back((char)c);
                continue;
            }
            if (pos_ >= text_.size()) return fail(err, "truncated string escape");
            const char e = text_[pos_++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!parse_hex4(cp, err)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (pos_ + 2 > text_.size() || text_[pos_] != '\\' || text_[pos_ + 1] != 'u') {
                            return fail(err, "unpaired high surrogate in unicode escape");
                        }
                        pos_ += 2;
                        uint32_t lo = 0;
                        if (!parse_hex4(lo, err)) return false;
                        if (lo < 0xDC00 || lo > 0xDFFF) return fail(err, "invalid low surrogate in unicode escape");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return fail(err, "unpaired low surrogate in unicode escape");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default:
                    return fail(err, "invalid string escape");
            }
        }
        return fail(err, "unterminated string");
    }

    bool parse_number(JsonValue& out, std::string& err) {
        const size_t start = pos_;
        if (pos_ < text_.size() && text_[pos_] == '-') pos_++;
        if (pos_ >= text_.size()) return fail(err, "truncated number");
        if (text_[pos_] == '0') {
            pos_++;
        } else if (text_[pos_] >= '1' && text_[pos_] <= '9') {
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') pos_++;
        } else {
            return fail(err, "invalid number");
        }
        if (pos_ < text_.size() && text_[pos_] == '.') {
            pos_++;
            if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9') {
                return fail(err, "missing digits after decimal point");
            }
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') pos_++;
        }
        if (pos_ < text_.size() && (text_[pos_] == 'e' || text_[pos_] == 'E')) {
            pos_++;
            if (pos_ < text_.size() && (text_[pos_] == '+' || text_[pos_] == '-')) pos_++;
            if (pos_ >= text_.size() || text_[pos_] < '0' || text_[pos_] > '9') {
                return fail(err, "missing exponent digits");
            }
            while (pos_ < text_.size() && text_[pos_] >= '0' && text_[pos_] <= '9') pos_++;
        }
        const std::string tok = text_.substr(start, pos_ - start);
        char* endptr = nullptr;
        const double v = std::strtod(tok.c_str(), &endptr);
        if (!endptr || *endptr != '\0') return fail(err, "invalid number");
        if (!std::isfinite(v)) return fail(err, "non-finite number");
        out.type = JsonValue::Type::Number;
        out.number = v;
        return true;
    }

    bool parse_array(JsonValue& out, std::string& err, int depth) {
        pos_++;  // '['
        out.type = JsonValue::Type::Array;
        out.arr.clear();
        skip_ws();
        if (pos_ < text_.size() && text_[pos_] == ']') {
            pos_++;
            return true;
        }
        for (;;) {
            JsonValue elem;
            if (!parse_value(elem, err, depth + 1)) return false;
            out.arr.push_back(std::move(elem));
            skip_ws();
            if (pos_ >= text_.size()) return fail(err, "unterminated array");
            if (text_[pos_] == ']') {
                pos_++;
                return true;
            }
            if (text_[pos_] != ',') return fail(err, "expected ',' or ']' in array");
            pos_++;
            skip_ws();
        }
    }

    bool parse_object(JsonValue& out, std::string& err, int depth) {
        pos_++;  // '{'
        out.type = JsonValue::Type::Object;
        out.obj.clear();
        skip_ws();
        if (pos_ < text_.size() && text_[pos_] == '}') {
            pos_++;
            return true;
        }
        for (;;) {
            skip_ws();
            std::string key;
            if (!parse_string(key, err)) return false;
            skip_ws();
            if (pos_ >= text_.size() || text_[pos_] != ':') return fail(err, "expected ':' in object");
            pos_++;
            skip_ws();
            JsonValue val;
            if (!parse_value(val, err, depth + 1)) return false;
            for (const auto& kv : out.obj) {
                if (kv.first == key) return fail(err, "duplicate object key '" + key + "'");
            }
            out.obj.emplace_back(std::move(key), std::move(val));
            skip_ws();
            if (pos_ >= text_.size()) return fail(err, "unterminated object");
            if (text_[pos_] == '}') {
                pos_++;
                return true;
            }
            if (text_[pos_] != ',') return fail(err, "expected ',' or '}' in object");
            pos_++;
            skip_ws();
        }
    }

    bool parse_value(JsonValue& out, std::string& err, int depth) {
        if (depth > 128) return fail(err, "JSON nesting too deep");
        skip_ws();
        if (pos_ >= text_.size()) return fail(err, "expected JSON value");
        const char c = text_[pos_];
        if (c == '{') return parse_object(out, err, depth);
        if (c == '[') return parse_array(out, err, depth);
        if (c == '"') {
            out.type = JsonValue::Type::String;
            return parse_string(out.str, err);
        }
        if (c == '-' || (c >= '0' && c <= '9')) return parse_number(out, err);
        if (consume_literal("true")) {
            out.type = JsonValue::Type::Bool;
            out.boolean = true;
            return true;
        }
        if (consume_literal("false")) {
            out.type = JsonValue::Type::Bool;
            out.boolean = false;
            return true;
        }
        if (consume_literal("null")) {
            out.type = JsonValue::Type::Null;
            return true;
        }
        return fail(err, "expected JSON value");
    }
};

struct CqrMondrianModel {
    double alpha = 0.0;
    std::array<double, 8> center{};
    std::array<double, 8> scale{};
    double bias = 0.0;
    std::array<double, 8> w1{};
    std::array<double, 8> w2{};
    std::vector<double> min_len_bin_edges;
    std::vector<double> bin_eta;
};

static const JsonValue* json_member(const JsonValue& obj, const std::string& key) {
    if (obj.type != JsonValue::Type::Object) return nullptr;
    for (const auto& kv : obj.obj) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

static bool json_finite_number(const JsonValue* v, double& out) {
    if (!v || v->type != JsonValue::Type::Number || !std::isfinite(v->number)) return false;
    out = v->number;
    return true;
}

static bool load_cqr_model(const std::string& path, CqrMondrianModel& model, std::string& err) {
    std::ifstream in(path);
    if (!in) {
        err = "cannot open --bnb-cqr '" + path + "'";
        return false;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    if (in.bad()) {
        err = "failed to read --bnb-cqr '" + path + "'";
        return false;
    }

    JsonValue root;
    std::string parse_err;
    if (!MiniJsonParser(ss.str()).parse(root, parse_err)) {
        err = "invalid --bnb-cqr JSON '" + path + "': " + parse_err;
        return false;
    }
    if (root.type != JsonValue::Type::Object) {
        err = "invalid --bnb-cqr '" + path + "': root must be a JSON object";
        return false;
    }

    static const std::array<const char*, 10> required = {
        "schema", "alpha", "features", "center", "scale", "bias", "w1", "w2",
        "min_len_bin_edges", "bin_eta"
    };
    for (const auto& kv : root.obj) {
        bool known = false;
        for (const char* key : required) known = known || (kv.first == key);
        if (!known) {
            err = "invalid --bnb-cqr '" + path + "': unknown key '" + kv.first + "'";
            return false;
        }
    }
    for (const char* key : required) {
        if (!json_member(root, key)) {
            err = "invalid --bnb-cqr '" + path + "': missing key '" + key + "'";
            return false;
        }
    }

    const JsonValue* schema = json_member(root, "schema");
    if (!schema || schema->type != JsonValue::Type::String || schema->str != "zerop_cqr_quad_mondrian_v1") {
        err = "invalid --bnb-cqr '" + path + "': schema must be exactly 'zerop_cqr_quad_mondrian_v1'";
        return false;
    }
    if (!json_finite_number(json_member(root, "alpha"), model.alpha)) {
        err = "invalid --bnb-cqr '" + path + "': alpha must be a finite number";
        return false;
    }

    static const std::array<const char*, 8> expected_features = {
        "score_1d", "score_1d/sqrt(min_len)", "score_1d/min_len",
        "min_len/max_len", "log(min_len)", "log(max_len)", "s1", "log1p(s1_rank)"
    };
    const JsonValue* features = json_member(root, "features");
    if (!features || features->type != JsonValue::Type::Array || features->arr.size() != expected_features.size()) {
        err = "invalid --bnb-cqr '" + path + "': features must contain exactly 8 names";
        return false;
    }
    for (size_t k = 0; k < expected_features.size(); k++) {
        if (features->arr[k].type != JsonValue::Type::String || features->arr[k].str != expected_features[k]) {
            err = "invalid --bnb-cqr '" + path + "': features are missing, mistyped, or out of order";
            return false;
        }
    }

    auto read_vec8 = [&](const char* key, std::array<double, 8>& out) -> bool {
        const JsonValue* v = json_member(root, key);
        if (!v || v->type != JsonValue::Type::Array || v->arr.size() != out.size()) return false;
        for (size_t k = 0; k < out.size(); k++) {
            if (v->arr[k].type != JsonValue::Type::Number || !std::isfinite(v->arr[k].number)) return false;
            out[k] = v->arr[k].number;
        }
        return true;
    };
    if (!read_vec8("center", model.center)) {
        err = "invalid --bnb-cqr '" + path + "': center must contain 8 finite numbers";
        return false;
    }
    if (!read_vec8("scale", model.scale)) {
        err = "invalid --bnb-cqr '" + path + "': scale must contain 8 finite numbers";
        return false;
    }
    for (size_t k = 0; k < model.scale.size(); k++) {
        if (!(model.scale[k] > 0.0)) {
            err = "invalid --bnb-cqr '" + path + "': every scale value must be > 0";
            return false;
        }
    }
    if (!json_finite_number(json_member(root, "bias"), model.bias)) {
        err = "invalid --bnb-cqr '" + path + "': bias must be a finite number";
        return false;
    }
    if (!read_vec8("w1", model.w1) || !read_vec8("w2", model.w2)) {
        err = "invalid --bnb-cqr '" + path + "': w1 and w2 must each contain 8 finite numbers";
        return false;
    }

    const JsonValue* edges = json_member(root, "min_len_bin_edges");
    if (!edges || edges->type != JsonValue::Type::Array) {
        err = "invalid --bnb-cqr '" + path + "': min_len_bin_edges must be an array";
        return false;
    }
    model.min_len_bin_edges.clear();
    for (size_t i = 0; i < edges->arr.size(); i++) {
        if (edges->arr[i].type != JsonValue::Type::Number || !std::isfinite(edges->arr[i].number)) {
            err = "invalid --bnb-cqr '" + path + "': min_len_bin_edges must contain only finite numbers";
            return false;
        }
        const double e = edges->arr[i].number;
        if (!model.min_len_bin_edges.empty() && !(e > model.min_len_bin_edges.back())) {
            err = "invalid --bnb-cqr '" + path + "': min_len_bin_edges must be strictly ascending";
            return false;
        }
        model.min_len_bin_edges.push_back(e);
    }

    const JsonValue* eta = json_member(root, "bin_eta");
    if (!eta || eta->type != JsonValue::Type::Array || eta->arr.empty()) {
        err = "invalid --bnb-cqr '" + path + "': bin_eta must be a non-empty array";
        return false;
    }
    model.bin_eta.clear();
    for (const JsonValue& ev : eta->arr) {
        if (ev.type != JsonValue::Type::Number || !std::isfinite(ev.number)) {
            err = "invalid --bnb-cqr '" + path + "': bin_eta must contain only finite numbers";
            return false;
        }
        model.bin_eta.push_back(ev.number);
    }
    if (model.min_len_bin_edges.size() + 1 != model.bin_eta.size()) {
        err = "invalid --bnb-cqr '" + path + "': min_len_bin_edges.size() + 1 must equal bin_eta.size()";
        return false;
    }
    return true;
}

static inline float cqr_upper_bound(const CqrMondrianModel& model,
                                    float score_1d, int n, int m,
                                    float s1, size_t s1_rank) {
    const double min_len = (double)std::min(n, m);
    const double max_len = (double)std::max(n, m);
    const double s1d = (double)score_1d;
    const double x[8] = {
        s1d,
        s1d / std::sqrt(min_len),
        s1d / min_len,
        min_len / max_len,
        std::log(min_len),
        std::log(max_len),
        (double)s1,
        std::log1p((double)s1_rank)
    };
    double q_hat = model.bias;
    for (size_t k = 0; k < 8; k++) {
        const double z = (x[k] - model.center[k]) / model.scale[k];
        q_hat += model.w1[k] * z + model.w2[k] * z * z;
    }
    size_t b = 0;
    while (b < model.min_len_bin_edges.size() && min_len > model.min_len_bin_edges[b]) b++;
    double shifted = q_hat + model.bin_eta[b];
    if (std::isnan(shifted)) shifted = 1.0;
    const double g_upper = std::clamp(shifted, 0.0, 1.0);
    return (float)(s1d * g_upper);
}


enum GateMode { GM_RAW = 0, GM_SQRT_LQ = 1, GM_SQRT_MINL = 2, GM_KA_LOG = 3 };

static inline bool parse_gate_mode(const std::string& s, GateMode& gm) {
    if (s == "raw") gm = GM_RAW;
    else if (s == "sqrt_lq") gm = GM_SQRT_LQ;
    else if (s == "sqrt_minl") gm = GM_SQRT_MINL;
    else if (s == "ka_log") gm = GM_KA_LOG;
    else return false;
    return true;
}

static inline bool parse_int_strict(const std::string& val, int& out) {
    try {
        size_t idx = 0;
        out = std::stoi(val, &idx);
        return idx == val.size();
    } catch (const std::exception&) {
        return false;
    }
}

static inline bool parse_float_strict(const std::string& val, float& out) {
    try {
        size_t idx = 0;
        out = std::stof(val, &idx);
        return idx == val.size();
    } catch (const std::exception&) {
        return false;
    }
}

static inline float compute_gate_stat(float s, int n, int m, GateMode gm) {
    switch (gm) {
        case GM_SQRT_LQ:   return s / std::sqrt((float)n);
        case GM_SQRT_MINL: return s / std::sqrt((float)std::min(n, m));
        // Prespecified heuristic on the 2.1-bit scale: 3.0296597 = 2.1 / ln(2).
        case GM_KA_LOG:    return (float)((double)s - 3.0296597 * std::log((double)n * (double)m));
        case GM_RAW:
        default:           return s;
    }
}

static inline float rejected_tail_score(float F) {
    float fp = (F > 0.0f) ? F : 0.0f;
    return std::min(-1e-7f, -1.0f / (1.0f + 0.01f * fp));
}

static inline void append_pre3d_line(std::string& dst,
                                     const char* qname, size_t qn_len,
                                     const char* tname, size_t tn_len,
                                     int lq, int lt, float fwd, float score_1d, int elig3d,
                                     float s1) {
    dst.append(qname, qn_len);
    dst.push_back('\t');
    dst.append(tname, tn_len);
    char numbuf[160];
    int nb = std::snprintf(numbuf, sizeof(numbuf), "\t%d\t%d\t%.9g\t%.9g\t%d\t%.9g\n",
                           lq, lt, fwd, score_1d, elig3d, s1);
    dst.append(numbuf, (size_t)nb);
}

static constexpr const char* CPU_DIAG_FLAGS =
    "[--diag-d 256|512] [--diag-w W] [--diag-tstride S] [--diag-null-n N] "
    "[--diag-null-list FILE] [--diag-seed N] [--diag-popcount auto|scalar|avx2]";

static bool parse_cpu_diag_arg(const std::string& arg, int& i, int argc, char** argv,
                               zerop_diag_cpu::Options& opt) {
    if (arg != "--diag-index" && arg != "--diag-load-index" && arg != "--diag-d" &&
        arg != "--diag-w" && arg != "--diag-qstride" && arg != "--diag-tstride" &&
        arg != "--diag-query-mode" && arg != "--diag-null" && arg != "--diag-reducer" &&
        arg != "--diag-null-list" && arg != "--diag-null-n" && arg != "--diag-seed" &&
        arg != "--diag-tau" && arg != "--diag-rev" && arg != "--diag-popcount") return false;
    if (++i == argc) throw std::runtime_error("missing value for " + arg);
    const std::string value = argv[i];
    auto as_int = [&](int& dest) {
        if (!parse_int_strict(value, dest)) throw std::runtime_error("invalid value for " + arg);
    };
    if (arg == "--diag-d") as_int(opt.diag_d);
    else if (arg == "--diag-w") as_int(opt.diag_w);
    else if (arg == "--diag-qstride") as_int(opt.qstride);
    else if (arg == "--diag-tstride") as_int(opt.diag_tstride);
    else if (arg == "--diag-null-n") as_int(opt.diag_null_n);
    else if (arg == "--diag-tau") {
        if (!parse_float_strict(value, opt.tau)) throw std::runtime_error("invalid --diag-tau");
    } else if (arg == "--diag-seed") {
        const auto parsed = std::from_chars(value.data(), value.data() + value.size(), opt.diag_seed);
        if (parsed.ec != std::errc{} || parsed.ptr != value.data() + value.size())
            throw std::runtime_error("invalid --diag-seed");
    } else if (arg == "--diag-null-list") opt.diag_null_list = value;
    else if (arg == "--diag-index" || arg == "--diag-load-index") opt.diag_load_index = value;
    else if (arg == "--diag-query-mode" && (value == "1bit" || value == "ternary")) opt.ternary = value == "ternary";
    else if (arg == "--diag-null" && (value == "gaussian" || value == "empirical")) opt.empirical = value == "empirical";
    else if (arg == "--diag-reducer" && (value == "top1" || value == "top2_b32")) opt.top2 = value == "top1" ? 0 : 32;
    else if (arg == "--diag-rev" && (value == "0" || value == "1")) opt.reverse = value == "1";
    else if (arg == "--diag-popcount" && (value == "auto" || value == "scalar" || value == "avx2"))
        opt.popcount = value == "auto" ? 0 : value == "scalar" ? 1 : 2;
    else throw std::runtime_error("invalid value for " + arg);
    return true;
}

static void validate_cpu_diag(const zerop_diag_cpu::Options& opt, bool query) {
    if (opt.diag_d != 256 && opt.diag_d != 512)
        throw std::runtime_error("--diag-d must be 256 or 512");
    if (opt.diag_w < 1 || opt.diag_w > 20 || opt.diag_tstride < 1 || opt.diag_tstride > opt.diag_w)
        throw std::runtime_error("diag requires 1 <= tstride <= w <= 20");
    if (query && (opt.qstride < 1 || opt.qstride > opt.diag_w || std::gcd(opt.qstride, opt.diag_tstride) != 1))
        throw std::runtime_error("diag query stride must be in [1, w] and coprime to target stride");
    if (opt.diag_null_n < 256 || !std::isfinite(opt.tau) || opt.tau < 0 || opt.tau > 10)
        throw std::runtime_error("diag requires --diag-null-n >= 256 and --diag-tau in [0, 10]");
}

static int run_builddiag(int argc, char** argv) {
    if (argc < 3 || std::string(argv[2]) == "--help") {
        std::cerr << "Usage: sw_fast_0p_mmap builddiag <db_prefix> [index_path] [--threads N] "
                  << CPU_DIAG_FLAGS << '\n';
        return argc < 3 ? 1 : 0;
    }
    const std::string prefix = argv[2];
    int threads = omp_get_max_threads();
    zerop_diag_cpu::Options opt;
    std::string output;
    for (int i = 3; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--threads" && i + 1 < argc) {
            if (!parse_int_strict(argv[++i], threads) || threads < 1)
                throw std::runtime_error("invalid --threads");
        } else if (arg == "--diag-save-index" && i + 1 < argc) {
            output = argv[++i];
        } else if (parse_cpu_diag_arg(arg, i, argc, argv, opt)) {
            continue;
        } else if (i == 3 && !arg.empty() && arg[0] != '-') {
            output = arg;
        } else throw std::runtime_error("unknown builddiag argument " + arg);
    }
    if (output.empty()) output = opt.diag_load_index.empty() ? prefix + ".diagidx" : opt.diag_load_index;
    validate_cpu_diag(opt, false);
    omp_set_num_threads(threads);
    MmapDB db;
    if (!db.open(prefix, false, false)) return 1;
    zerop_diag_cpu::build(db, opt, output);
    return 0;
}

static int run_search(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: sw_fast_0p_mmap_bdw search <query_db_or_qlist> <target_db_prefix> <out_hits.tsv>"
                  << " [--cands-tsv cands.tsv] [--topk 1000] [--max-out 1000]"
                  << " [--stage1-thresh x] [--stage1-min-k 0] [--stage1-max-k 0] [--threads 16]"
                  << " [--stage1-mode tier0|diag] [--stage1-only] [--diag-index FILE] "
                  << CPU_DIAG_FLAGS
                  << " [--diag-query-mode 1bit|ternary] [--diag-null gaussian|empirical]"
                  << " [--diag-reducer top1|top2_b32] [--prec int8|fp32] [--feat-f32 feat.bin]"
                  << " [--cos-scale 55.0] [--cos-shift -20.0]"
                  << " [--aa-weight 1.4] [--stock-submat-aa] [--comp-bias-scale 1.0]"
                  << " [--gap-open 21.0] [--gap-extend 2.1] [--csls 0.0]"
                  << " [--rev] [--comp-bias] [--rescore3d | --rescore3d-legacy] [--vec3d] [--tm-fast1] [--t548-neg-3d]"
                  << " [--bnb-exact] [--bnb-cqr model.json]"
                  << " [--isa auto|avx2|vnni256] [--conf-weight] [--conf-3d-blend]"
                  << " [--gate-enable] [--gate-mode raw|sqrt_lq|sqrt_minl|ka_log] [--gate-thresh 0.0]"
                  << " [--skip-rev-early] [--dump-pre3d pre3d.tsv]"
                  << " [--dump-aln aln.tsv] [--dump-top 50] [--exclude-name name] [--no-exclude-self]"
                  << " [--sort-hits 1] [--timing-json timing.json]\n";
        return 1;
    }

    auto t_cli_start = std::chrono::steady_clock::now();
    std::string q_input  = argv[2];
    std::string t_prefix = argv[3];
    std::string out_path = argv[4];

    std::string cands_tsv_path, feat_f32_path, timing_json_path;
    std::string dump_aln_path, exclude_name, dump_pre3d_path, bnb_cqr_path;
    std::string prec = "int8", stage1_mode = "tier0";
    zerop_diag_cpu::Options diag;
    bool diag_flags = false, stage1_only = false;
    std::string isa_req = "auto";
    std::string gateMode = "sqrt_minl";
    GateMode gateModeEnum = GM_SQRT_MINL;
    float gateThresh = 0.0f;
    float stage1Thresh = 0.0f;
    int stage1MinK = 0, stage1MaxK = 0;
    int topk = 1000, max_out = 1000, dump_top = 50;
    bool topkSet = false, maxOutSet = false;
    bool stage1ThreshSet = false, stage1MinKSet = false, stage1MaxKSet = false;
    int threads = omp_get_max_threads();
    float cos_scale = 55.0f, cos_shift = -20.0f;
    float aa_weight = 1.4f, comp_bias_scale = 1.0f;
    float gap_open = 21.0f, gap_extend = 2.1f, csls_alpha = 0.0f;
    bool stockSubmatAA = false;
    bool doRev = false, doBias = false, do3d = false, doVec3d = false, tmFast1 = false, t548Neg3d = false;
    bool noExcludeSelf = false;
    bool gateEnabled = false, skipRevEarly = false;
    bool gateModeSet = false, gateThreshSet = false;
    bool bnbExact = false, bnbCqrSet = false;
    bool conf_weight = false;
    bool conf_3d_blend = false;
    int sortHits = 1;

    for (int a = 5; a < argc; a++) {
        std::string arg = argv[a];
        if (arg == "--stage1-mode" && a + 1 < argc) stage1_mode = argv[++a];
        else if (arg == "--stage1-only") stage1_only = true;
        else if (parse_cpu_diag_arg(arg, a, argc, argv, diag)) diag_flags = true;
        else if (arg == "--cands-tsv" && a + 1 < argc) cands_tsv_path = argv[++a];
        else if (arg == "--topk" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_int_strict(val, topk)) { std::cerr << "ERROR: invalid --topk '" << val << "'\n"; return 1; }
            topkSet = true;
        }
        else if (arg == "--max-out" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_int_strict(val, max_out)) { std::cerr << "ERROR: invalid --max-out '" << val << "'\n"; return 1; }
            maxOutSet = true;
        }
        else if (arg == "--stage1-thresh" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_float_strict(val, stage1Thresh)) { std::cerr << "ERROR: invalid --stage1-thresh '" << val << "'\n"; return 1; }
            stage1ThreshSet = true;
        }
        else if (arg == "--stage1-min-k" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_int_strict(val, stage1MinK)) { std::cerr << "ERROR: invalid --stage1-min-k '" << val << "'\n"; return 1; }
            stage1MinKSet = true;
        }
        else if (arg == "--stage1-max-k" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_int_strict(val, stage1MaxK)) { std::cerr << "ERROR: invalid --stage1-max-k '" << val << "'\n"; return 1; }
            stage1MaxKSet = true;
        }
        else if (arg == "--threads" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_int_strict(val, threads)) { std::cerr << "ERROR: invalid --threads '" << val << "'\n"; return 1; }
        }
        else if (arg == "--prec" && a + 1 < argc) prec = argv[++a];
        else if (arg == "--feat-f32" && a + 1 < argc) feat_f32_path = argv[++a];
        else if (arg == "--cos-scale" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_float_strict(val, cos_scale)) { std::cerr << "ERROR: invalid --cos-scale '" << val << "'\n"; return 1; }
        }
        else if (arg == "--cos-shift" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_float_strict(val, cos_shift)) { std::cerr << "ERROR: invalid --cos-shift '" << val << "'\n"; return 1; }
        }
        else if (arg == "--aa-weight" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_float_strict(val, aa_weight)) { std::cerr << "ERROR: invalid --aa-weight '" << val << "'\n"; return 1; }
        }
        else if (arg == "--stock-submat-aa") stockSubmatAA = true;
        else if (arg == "--comp-bias-scale" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_float_strict(val, comp_bias_scale)) { std::cerr << "ERROR: invalid --comp-bias-scale '" << val << "'\n"; return 1; }
        }
        else if (arg == "--gap-open" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_float_strict(val, gap_open)) { std::cerr << "ERROR: invalid --gap-open '" << val << "'\n"; return 1; }
        }
        else if (arg == "--gap-extend" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_float_strict(val, gap_extend)) { std::cerr << "ERROR: invalid --gap-extend '" << val << "'\n"; return 1; }
        }
        else if (arg == "--csls" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_float_strict(val, csls_alpha)) { std::cerr << "ERROR: invalid --csls '" << val << "'\n"; return 1; }
        }
        else if (arg == "--rev") doRev = true;
        else if (arg == "--comp-bias") doBias = true;
        else if (arg == "--rescore3d") do3d = true;
        else if (arg == "--rescore3d-legacy") { do3d = true; g_rescore3d_legacy = true; }
        else if (arg == "--vec3d") doVec3d = true;
        else if (arg == "--tm-fast1") tmFast1 = true;
        else if (arg == "--t548-neg-3d") t548Neg3d = true;
        else if (arg == "--bnb-exact") bnbExact = true;
        else if (arg == "--bnb-cqr" && a + 1 < argc) { bnb_cqr_path = argv[++a]; bnbCqrSet = true; }
        else if (arg == "--isa" && a + 1 < argc) isa_req = argv[++a];
        else if (arg == "--conf-weight") conf_weight = true;
        else if (arg == "--conf-3d-blend") conf_3d_blend = true;
        else if (arg == "--gate-enable") gateEnabled = true;
        else if (arg == "--gate-mode" && a + 1 < argc) {
            gateMode = argv[++a];
            gateModeSet = true;
            if (!parse_gate_mode(gateMode, gateModeEnum)) {
                std::cerr << "ERROR: unknown --gate-mode '" << gateMode << "' (expected raw|sqrt_lq|sqrt_minl|ka_log)\n";
                return 1;
            }
        }
        else if (arg == "--gate-thresh" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_float_strict(val, gateThresh)) {
                std::cerr << "ERROR: invalid --gate-thresh '" << val << "'\n";
                return 1;
            }
            gateThreshSet = true;
        }
        else if (arg == "--skip-rev-early") skipRevEarly = true;
        else if (arg == "--dump-pre3d" && a + 1 < argc) dump_pre3d_path = argv[++a];
        else if (arg == "--dump-aln" && a + 1 < argc) dump_aln_path = argv[++a];
        else if (arg == "--dump-top" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_int_strict(val, dump_top)) { std::cerr << "ERROR: invalid --dump-top '" << val << "'\n"; return 1; }
        }
        else if (arg == "--exclude-name" && a + 1 < argc) exclude_name = argv[++a];
        else if (arg == "--no-exclude-self") noExcludeSelf = true;
        else if (arg == "--sort-hits" && a + 1 < argc) {
            const std::string val = argv[++a];
            if (!parse_int_strict(val, sortHits)) { std::cerr << "ERROR: invalid --sort-hits '" << val << "'\n"; return 1; }
        }
        else if (arg == "--timing-json" && a + 1 < argc) timing_json_path = argv[++a];
        else { std::cerr << "Unknown search arg: " << arg << "\n"; return 1; }
    }

    const bool diag_mode = stage1_mode == "diag";
    if (!diag_mode && (stage1_mode != "tier0" || diag_flags))
        throw std::runtime_error("diag flags require --stage1-mode diag");
    if (diag_mode) {
        if (!cands_tsv_path.empty()) throw std::runtime_error("diag conflicts with --cands-tsv");
        validate_cpu_diag(diag, true);
        if (diag.diag_load_index.empty()) diag.diag_load_index = t_prefix + ".diagidx";
        diag.confidence = conf_weight;
    }
    if (threads < 1) throw std::runtime_error("invalid --threads");
    if (diag_mode && topk < 0) throw std::runtime_error("invalid --topk in diag mode");
    if (stage1_only && (do3d || !dump_aln_path.empty() || !dump_pre3d_path.empty() || bnbExact || bnbCqrSet))
        throw std::runtime_error("--stage1-only conflicts with alignment and 3D output flags");

    if (stage1ThreshSet && (std::isnan(stage1Thresh) || (std::isinf(stage1Thresh) && stage1Thresh > 0.0f))) {
        std::cerr << "ERROR: --stage1-thresh must be finite or -inf (got " << stage1Thresh << ")\n";
        return 1;
    }
    if ((stage1MinKSet || stage1MaxKSet) && !stage1ThreshSet) {
        std::cerr << "ERROR: --stage1-min-k and --stage1-max-k require --stage1-thresh\n";
        return 1;
    }
    if (stage1MinK < 0 || stage1MaxK < 0 ||
        (stage1MaxK > 0 && stage1MinK > stage1MaxK)) {
        std::cerr << "ERROR: invalid Stage-1 rank bounds (min_k=" << stage1MinK
                  << ", max_k=" << stage1MaxK << ")\n";
        return 1;
    }
    if (stage1ThreshSet && topkSet) {
        std::cerr << "ERROR: --topk cannot be combined with --stage1-thresh\n";
        return 1;
    }
    if (stage1ThreshSet && !cands_tsv_path.empty()) {
        std::cerr << "ERROR: --cands-tsv cannot be combined with --stage1-thresh\n";
        return 1;
    }
    if (stage1ThreshSet && max_out < 0) {
        std::cerr << "ERROR: --max-out must be nonnegative in --stage1-thresh mode (got " << max_out << ")\n";
        return 1;
    }
    if (stage1ThreshSet && !maxOutSet) max_out = 0;

    if (csls_alpha != 0.0f) {
        std::cerr << "ERROR: csls = 0.0 strictly enforced (got " << csls_alpha << ")\n";
        return 1;
    }
    if (!std::isfinite(gap_extend) || gap_extend <= 0.0f || !std::isfinite(gap_open) || gap_open < 0.0f) {
        std::cerr << "ERROR: invalid gap penalties (open=" << gap_open << ", extend=" << gap_extend << ")\n";
        return 1;
    }
    if (!std::isfinite(cos_scale) || !std::isfinite(cos_shift) || !std::isfinite(comp_bias_scale)) {
        std::cerr << "ERROR: scoring parameters must be finite\n";
        return 1;
    }
    if (!std::isfinite(aa_weight) || aa_weight < 0.0f || aa_weight > 1000.0f) {
        std::cerr << "ERROR: --aa-weight must be finite and in [0, 1000] (got " << aa_weight << ")\n";
        return 1;
    }
    if (prec != "int8" && prec != "fp32") {
        std::cerr << "ERROR: --prec must be int8 or fp32\n";
        return 1;
    }
    if (!std::isfinite(gateThresh)) {
        std::cerr << "ERROR: --gate-thresh must be finite (got " << gateThresh << ")\n";
        return 1;
    }
    if (gateEnabled && !gateThreshSet) {
        std::cerr << "ERROR: --gate-enable requires --gate-thresh\n";
        return 1;
    }
    if (!gateEnabled && gateThreshSet) {
        std::cerr << "ERROR: --gate-thresh requires --gate-enable\n";
        return 1;
    }
    if (!gateEnabled && gateModeSet) {
        std::cerr << "ERROR: --gate-mode requires --gate-enable\n";
        return 1;
    }
    if (gateEnabled && !do3d) {
        std::cerr << "ERROR: --gate-enable requires --rescore3d\n";
        return 1;
    }
    if (skipRevEarly && !gateEnabled) {
        std::cerr << "ERROR: --skip-rev-early requires --gate-enable\n";
        return 1;
    }
    if (gateEnabled && t548Neg3d) {
        std::cerr << "ERROR: --gate-enable and --t548-neg-3d are mutually exclusive\n";
        return 1;
    }
    const bool doDumpPre3d = !dump_pre3d_path.empty();
    if (doDumpPre3d && !doRev) {
        std::cerr << "ERROR: --dump-pre3d requires --rev\n";
        return 1;
    }
    if (doDumpPre3d && (gateEnabled || skipRevEarly)) {
        std::cerr << "ERROR: --dump-pre3d cannot be combined with --gate-enable or --skip-rev-early\n";
        return 1;
    }
    if (isa_req != "auto" && isa_req != "avx2" && isa_req != "vnni256") {
        std::cerr << "ERROR: unknown --isa '" << isa_req << "' (expected auto|avx2|vnni256)\n";
        return 1;
    }
    if (isa_req == "vnni256" && !cpu_supports_vnni256()) {
        std::cerr << "ERROR: --isa vnni256 requested, but this binary/CPU lacks AVX-512F+VL+VNNI support\n";
        return 1;
    }
    if (bnbExact && bnbCqrSet) {
        std::cerr << "ERROR: --bnb-exact and --bnb-cqr are mutually exclusive\n";
        return 1;
    }
    if (bnbCqrSet && bnb_cqr_path.empty()) {
        std::cerr << "ERROR: --bnb-cqr requires a non-empty model path\n";
        return 1;
    }
    if (bnbCqrSet && g_rescore3d_legacy) {
        std::cerr << "ERROR: --bnb-cqr models are fit on the MIT TM_ms score and cannot prune --rescore3d-legacy; "
                     "use --bnb-exact or --rescore3d\n";
        return 1;
    }
    const bool requestedBnb = bnbExact || bnbCqrSet;
    if (requestedBnb) {
        if (!do3d) {
            std::cerr << "ERROR: --bnb-exact/--bnb-cqr require --rescore3d\n";
            return 1;
        }
        if (!doRev) {
            std::cerr << "ERROR: --bnb-exact/--bnb-cqr require --rev\n";
            return 1;
        }
        if (sortHits == 0) {
            std::cerr << "ERROR: --bnb-exact/--bnb-cqr require --sort-hits 1\n";
            return 1;
        }
        if (max_out <= 0) {
            std::cerr << "ERROR: --bnb-exact/--bnb-cqr require --max-out > 0\n";
            return 1;
        }
        if (gateEnabled) {
            std::cerr << "ERROR: --bnb-exact/--bnb-cqr cannot be combined with --gate-enable\n";
            return 1;
        }
        if (skipRevEarly) {
            std::cerr << "ERROR: --bnb-exact/--bnb-cqr cannot be combined with --skip-rev-early\n";
            return 1;
        }
        if (doDumpPre3d) {
            std::cerr << "ERROR: --bnb-exact/--bnb-cqr cannot be combined with --dump-pre3d\n";
            return 1;
        }
        if (t548Neg3d) {
            std::cerr << "ERROR: --bnb-exact/--bnb-cqr cannot be combined with --t548-neg-3d\n";
            return 1;
        }
        if (!cands_tsv_path.empty()) {
            std::cerr << "ERROR: --bnb-exact/--bnb-cqr cannot be combined with --cands-tsv\n";
            return 1;
        }
    }
    // The AA floor can exceed the weighted 1D score. The legacy blend can also
    // exceed the trace-based geometric bound. Use exhaustive rescoring for both.
    const bool doBnb = requestedBnb && !conf_weight;
    if (requestedBnb && !doBnb) {
        std::cerr << "INFO: --conf-weight disables branch-and-bound pruning\n";
    }
    CqrMondrianModel cqr_model;
    if (doBnb && bnbCqrSet) {
        std::string cqr_err;
        if (!load_cqr_model(bnb_cqr_path, cqr_model, cqr_err)) {
            std::cerr << "ERROR: " << cqr_err << "\n";
            return 1;
        }
    }
#ifndef ZEROP_WITH_TMALIGN
    if (do3d && g_rescore3d_legacy) zerop_no_tmalign();
#endif
    if (do3d && !doRev) {
        std::cerr << "ERROR: --rescore3d requires --rev\n";
        return 1;
    }
    if (prec == "int8") {
        double sw_scale_d = 16.0 / (double)gap_extend;
        double go_scaled = std::round((double)gap_open * sw_scale_d);
        if (!std::isfinite(go_scaled) || go_scaled < 0.0 || go_scaled > 3980.0) {
            std::cerr << "ERROR: scaled gap_open exceeds int16 Farrar range (use --prec fp32) (open="
                      << gap_open << ", extend=" << gap_extend << ")\n";
            return 1;
        }
        double max_aa = stockSubmatAA ? (5.3 * (double)aa_weight) : (11.0 * (double)aa_weight);
        double max_bias = doBias ? (2.0 * std::fabs((double)comp_bias_scale) * (5.3 * (double)aa_weight) + 2.0) : 0.0;
        double max_cell_scaled = (1.05 * std::fabs((double)cos_scale)
                                + std::fabs((double)cos_shift)
                                + max_aa + max_bias) * sw_scale_d;
        if (!std::isfinite(max_cell_scaled) || max_cell_scaled > 32700.0) {
            std::cerr << "ERROR: scaled per-cell score exceeds int16 range (use --prec fp32)\n";
            return 1;
        }
    }
    UnaryBuildFn build_unary_fn = build_unary_qstriped_mmap_avx2;
    UnaryBuildFn build_unary_conf_fn = build_unary_qstriped_mmap_avx2_conf;
    std::string resolved_isa = "avx2";
#ifdef ZEROP_ENABLE_VNNI256
    if ((isa_req == "auto" || isa_req == "vnni256") && cpu_supports_vnni256()) {
        build_unary_fn = build_unary_qstriped_mmap_vnni256;
        build_unary_conf_fn = build_unary_qstriped_mmap_vnni256_conf;
        resolved_isa = "vnni256";
    }
#endif
#define ZEROP_PAIR_UNARY_FN(QPREF, DRREF) \
    ((conf_weight && ((QPREF).has_nonunit_conf || (tdb.conf_u8 && !((DRREF).flags & 2u)))) \
        ? build_unary_conf_fn : build_unary_fn)
    omp_set_num_threads(threads);

    const bool use_cands_tsv = !cands_tsv_path.empty();
    const bool q_is_db = (::access((q_input + ".meta").c_str(), R_OK) == 0) && (!use_cands_tsv || q_input != t_prefix);

    const bool t_has_tier0_file = (::access((t_prefix + ".tier0_fp16").c_str(), R_OK) == 0);
    const bool need_tier0_mmap = !diag_mode && !use_cands_tsv && (t_has_tier0_file || stage1ThreshSet || doDumpPre3d || doBnb);
    MmapDB tdb, qdb_sep;
    if (!tdb.open(t_prefix, need_tier0_mmap, do3d || (diag_mode && diag_index_coordinate_bound(diag.diag_load_index)))) return 1;
    const bool all_targets_no_tier0 = !diag_mode && !use_cands_tsv && !t_has_tier0_file &&
                                      !stage1ThreshSet && !doDumpPre3d && !doBnb &&
                                      (topk >= (int)tdb.hdr->n_alignable);
    if (!diag_mode && !use_cands_tsv && !t_has_tier0_file && !all_targets_no_tier0) {
        std::cerr << "ERROR: missing " << t_prefix << ".tier0_fp16\n";
        return 1;
    }
    const bool need_q_tier0 = need_tier0_mmap && !all_targets_no_tier0;
    if (q_is_db) {
        if (!qdb_sep.open(q_input, need_q_tier0, do3d)) return 1;
        if (qdb_sep.hdr->dim != tdb.hdr->dim || (need_q_tier0 && qdb_sep.hdr->tier0_dim != tdb.hdr->tier0_dim)) {
            std::cerr << "ERROR: query DB dims (" << qdb_sep.hdr->dim << ", " << qdb_sep.hdr->tier0_dim
                      << ") do not match target DB dims (" << tdb.hdr->dim << ", " << tdb.hdr->tier0_dim << ")\n";
            return 1;
        }
    }
    const MmapDB& qdb = q_is_db ? qdb_sep : tdb;
    DiagIndexFile<MmapFile> diag_index;
    if (diag_mode) {
        if (tdb.hdr->dim != 55 || qdb.hdr->dim != 55 || tdb.hdr->n_doms > uint32_t(INT_MAX))
            throw std::runtime_error("diag requires 55D features and signed domain IDs");
        if (conf_weight && tdb.conf_u8 &&
            std::any_of(tdb.conf_u8, tdb.conf_u8 + tdb.hdr->total_res, [](uint8_t p) { return p != 255; }))
            throw std::runtime_error("DIAGIDX1 requires unit target confidence for confidence-weighted Stage 1");
        diag_index.open(tdb, diag);
        diag_index.verify_range(diag_index.hdr.offsets[DI_CODES],
                                diag_index.hdr.windows * (diag_index.hdr.d / 8));
        if (!diag.empirical) {
            const auto finite = [](double v) { return std::isfinite(v); };
            if (!std::all_of(diag_index.mean(), diag_index.mean() + diag.diag_d, finite) ||
                !std::all_of(diag_index.covariance(), diag_index.covariance() + diag.diag_d * diag.diag_d, finite))
                throw std::runtime_error("invalid DIAGIDX1 null moments");
        }
    }
    if (conf_weight) {
        auto has_nonunit = [](const MmapDB& db) {
            return db.conf_u8 && std::any_of(db.conf_u8, db.conf_u8 + db.hdr->total_res,
                                            [](uint8_t value) { return value != 255; });
        };
        if (!has_nonunit(tdb) && (!q_is_db || !has_nonunit(qdb)))
            std::cerr << "WARNING: --conf-weight found no non-unit .conf_u8 confidence in the query or target DB.\n";
    }

    MmapFile f_feat_f32;
    const float* feat_f32_mmap = nullptr;
    if (!feat_f32_path.empty()) {
        if (!f_feat_f32.open_map(feat_f32_path)) return 1;
        feat_f32_mmap = (const float*)f_feat_f32.data;
    }

    auto t_mmap_done = std::chrono::steady_clock::now();

    // Build AA lookup tables
    int b62_to_fs[21];
    for (int i = 0; i < 20; i++) {
        char c = B62_ORDER[i];
        int fsi = 20;
        for (int j = 0; j < 20; j++) if (FS_ORDER[j] == c) { fsi = j; break; }
        b62_to_fs[i] = fsi;
    }
    b62_to_fs[20] = 20;

    short subM[21][21];
    double pBack[21];
    build_stock_submat((double)aa_weight, subM, pBack);

    float aa_pair_tbl[21][21];
    std::memset(aa_pair_tbl, 0, sizeof(aa_pair_tbl));
    if (stockSubmatAA) {
        for (int a = 0; a < 21; a++)
            for (int b = 0; b < 21; b++)
                aa_pair_tbl[a][b] = (float)subM[a][b];
    } else {
        for (int a = 0; a < 20; a++)
            for (int b = 0; b < 20; b++)
                aa_pair_tbl[a][b] = aa_weight * B62[a][b];
    }

    auto score_3d = [&](float score, const Path* aln, float lddt, double tmv,
                        const QueryProfile& Q, const DomRec& dr,
                        std::vector<float>& hp, std::vector<float>& hc, std::vector<float>& fc) {
        const bool aligned = aln && !aln->empty();
        const float g = aligned ? geometric_factor(lddt, tmv) : 1.0f;
        const float s_struct3d = score * g;
        const bool target_nonunit = tdb.conf_u8 && !(dr.flags & 2u);
        if (!conf_weight || (!Q.has_nonunit_conf && !target_nonunit)) return s_struct3d;

        const uint8_t* tconf = tdb.conf_u8 ? tdb.conf_u8 + dr.res_off : nullptr;
        const float rho = aligned ? alignment_confidence(*aln, Q, tconf) : 1.0f;
        if (conf_3d_blend) return score * (rho * g + (1.0f - rho));
        if (aa_weight <= 0.0f || (rho >= 0.999f && score > 0.0f)) return s_struct3d;

        // A zero-confidence trace alone cannot rule out structure changing a
        // competing forward or reverse alignment. Reuse SW only for an AA-only matrix.
        if (Q.all_zero_conf || (target_nonunit && std::all_of(tconf, tconf + dr.L,
                                                            [](uint8_t c) { return c == 0; }))) {
            return std::max(0.0f, score);
        }
        const float s_aa_out = gotoh_aa_only_fwd_minus_rev(Q, tdb.aa_code + dr.res_off, dr.L,
            aa_pair_tbl, stockSubmatAA, b62_to_fs, doBias, gap_open, gap_extend, hp, hc, fc);
        return std::max(s_struct3d, s_aa_out);
    };

    // Resolve queries and Stage-1 candidates
    std::vector<uint32_t> q_dom_ids;
    std::vector<int> self_tids;
    std::vector<std::vector<uint32_t>> cand_lists;
    std::vector<std::vector<float>> cand_s1;

    if (use_cands_tsv) {
        // Grouped candidate TSV loader preserving exact pair order if sortHits==0
        std::unordered_map<uint32_t, int> q2slot;
        std::ifstream ft(cands_tsv_path);
        if (!ft.good()) { std::cerr << "Cannot open " << cands_tsv_path << "\n"; return 1; }
        std::string line, qn, tn;
        while (std::getline(ft, line)) {
            if (line.empty()) continue;
            size_t tab1 = line.find('\t');
            if (tab1 == std::string::npos) continue;
            size_t tab2 = line.find('\t', tab1 + 1);
            int qid = qdb.find_name(line.data(), tab1);
            size_t tlen = (tab2 == std::string::npos) ? (line.size() - tab1 - 1) : (tab2 - tab1 - 1);
            int tid = tdb.find_name(line.data() + tab1 + 1, tlen);
            if (qid < 0 || tid < 0 || qdb.doms[qid].L == 0 || tdb.doms[tid].L == 0) continue;
            auto it = q2slot.find((uint32_t)qid);
            int slot;
            if (it == q2slot.end()) {
                slot = (int)q_dom_ids.size();
                q2slot[(uint32_t)qid] = slot;
                q_dom_ids.push_back((uint32_t)qid);
                self_tids.push_back((!q_is_db && !noExcludeSelf) ? qid : -1);
                cand_lists.emplace_back();
            } else {
                slot = it->second;
            }
            cand_lists[slot].push_back((uint32_t)tid);
        }
        cand_s1.resize(cand_lists.size());
        for (size_t qi = 0; qi < cand_lists.size(); qi++) {
            cand_s1[qi].assign(cand_lists[qi].size(), 0.0f);
        }
    } else if (q_is_db) {
        int excl_tid = (!exclude_name.empty()) ? tdb.find_name(exclude_name.data(), exclude_name.size()) : -1;
        for (uint32_t qi = 0; qi < qdb.hdr->n_doms; qi++) {
            if (qdb.doms[qi].L == 0) continue;
            q_dom_ids.push_back(qi);
            if (noExcludeSelf) {
                self_tids.push_back(-1);
            } else if (excl_tid >= 0) {
                self_tids.push_back(excl_tid);
            } else {
                const char* nm = qdb.dom_name(qi);
                self_tids.push_back(tdb.find_name(nm, qdb.doms[qi].name_len));
            }
        }
    } else {
        std::ifstream fq(q_input);
        if (!fq.good()) { std::cerr << "Cannot open " << q_input << "\n"; return 1; }
        std::string qn;
        int excl_tid = (!exclude_name.empty()) ? tdb.find_name(exclude_name.data(), exclude_name.size()) : -1;
        while (fq >> qn) {
            int qid = tdb.find_name(qn.data(), qn.size());
            if (qid >= 0 && tdb.doms[qid].L > 0) {
                q_dom_ids.push_back((uint32_t)qid);
                self_tids.push_back(noExcludeSelf ? -1 : (excl_tid >= 0 ? excl_tid : qid));
            }
        }
    }

    if (diag_mode) {
        auto run = [&](auto dimension, auto ternary) {
            zerop_diag_cpu::search<decltype(dimension)::value, decltype(ternary)::value>(
                qdb, tdb, diag_index, diag, q_dom_ids, self_tids, topk, stage1ThreshSet,
                stage1Thresh, stage1MinK, stage1MaxK, cand_lists, cand_s1);
        };
        auto width = [&](auto d) {
            if (diag.ternary) run(d, std::true_type{});
            else run(d, std::false_type{});
        };
        if (diag.diag_d == 256) width(std::integral_constant<int, 256>{});
        else width(std::integral_constant<int, 512>{});
    } else if (!use_cands_tsv) {
        auto* scores = doDumpPre3d || doBnb || stage1_only ? &cand_s1 : nullptr;
        if (all_targets_no_tier0) {
            cand_lists.resize(q_dom_ids.size());
            if (scores) scores->resize(q_dom_ids.size());
            for (size_t qi = 0; qi < cand_lists.size(); qi++) {
                for (uint32_t ti = 0; ti < tdb.hdr->n_doms; ti++) {
                    if (tdb.doms[ti].L > 0 && (int)ti != self_tids[qi]) cand_lists[qi].push_back(ti);
                }
                if (scores) (*scores)[qi].assign(cand_lists[qi].size(), 0.0f);
            }
        } else if (stage1ThreshSet) {
            stage1_mmap_fp16_thresh(qdb, q_dom_ids, self_tids, tdb, stage1Thresh, stage1MinK, stage1MaxK,
                                    cand_lists, scores);
        } else {
            stage1_mmap_fp16_topk(qdb, q_dom_ids, self_tids, tdb, topk, cand_lists, scores);
        }
    }

    auto t_stage1_done = std::chrono::steady_clock::now();

    if (stage1_only) {
        std::ofstream out(out_path);
        out.precision(std::numeric_limits<float>::max_digits10);
        for (size_t qi = 0; qi < q_dom_ids.size(); ++qi) {
            const uint32_t q = q_dom_ids[qi];
            for (size_t j = 0; j < cand_lists[qi].size(); ++j) {
                const uint32_t t = cand_lists[qi][j];
                out.write(qdb.dom_name(q), qdb.doms[q].name_len) << '\t';
                out.write(tdb.dom_name(t), tdb.doms[t].name_len) << '\t' << cand_s1[qi][j] << '\n';
            }
        }
        out.close();
        if (!out) throw std::runtime_error("cannot write Stage-1 output");
        if (!timing_json_path.empty()) {
            const double seconds = std::chrono::duration<double>(t_stage1_done - t_mmap_done).count();
            std::ofstream timing(timing_json_path);
            timing << "{\n  \"stage1_mode\": \"" << stage1_mode << "\",\n  \"queries\": " << q_dom_ids.size()
                   << ",\n  \"stage1_s\": " << seconds << ",\n  \"stage1_ms_per_query\": "
                   << (q_dom_ids.empty() ? 0.0 : 1000.0 * seconds / q_dom_ids.size()) << "\n}\n";
            timing.close();
            if (!timing) throw std::runtime_error("cannot write Stage-1 timing JSON");
        }
        return 0;
    }

    const int Q_cnt = (int)q_dom_ids.size();
    const int D = (int)tdb.hdr->dim;
    const uint32_t maxL = std::max(qdb.hdr->max_L, tdb.hdr->max_L);
    const int maxSeg = ((int)maxL + 15) / 16;

    const float sw_scale = 16.0f / gap_extend;
    const float inv_sw_scale = 1.0f / sw_scale;
    const int16_t go_i16 = (int16_t)std::lrintf(gap_open * sw_scale);
    const int16_t ge_i16 = (int16_t)std::lrintf(gap_extend * sw_scale);
    const bool useInt8 = (prec == "int8");

    uint64_t total_pairs = 0;
    for (int qi = 0; qi < Q_cnt; qi++) total_pairs += cand_lists[qi].size();

    std::vector<std::string> q_out_tsv(Q_cnt);
    std::vector<std::string> q_out_aln(Q_cnt);
    std::vector<std::string> q_out_pre3d(Q_cnt);
    const bool doDumpAln = !dump_aln_path.empty();
    // Longest-Processing-Time-first (LPT) query order eliminates OpenMP tail stragglers on q=64/q=250
    // while preserving exact original query order in q_out_tsv[qi]!
    std::atomic<uint64_t> total_3d_calls{0};
    std::atomic<uint64_t> total_rev_skips{0};
    std::atomic<uint64_t> total_fp32_fallbacks{0};
    std::atomic<uint64_t> total_bnb_3d_skips{0};
    std::atomic<uint64_t> total_emitted{0};

    std::vector<int> q_sched(Q_cnt);
    for (int i = 0; i < Q_cnt; i++) q_sched[i] = i;
    std::stable_sort(q_sched.begin(), q_sched.end(), [&](int a, int b) {
        return qdb.doms[q_dom_ids[a]].L > qdb.doms[q_dom_ids[b]].L;
    });

    // Helper: format one alignment traceback path line for --dump-aln
    auto append_aln_line = [](std::string& dst, const char* qname, size_t qn_len,
                              const char* tname, size_t tn_len, float score, const Path& p) {
        dst.append(qname, qn_len);
        dst.push_back('\t');
        dst.append(tname, tn_len);
        char sbuf[48];
        int nb = std::snprintf(sbuf, sizeof(sbuf), "\t%.6g\t", score);
        dst.append(sbuf, (size_t)nb);
        for (size_t k = 0; k < p.size(); k++) {
            if (k) dst.push_back(',');
            int pb = std::snprintf(sbuf, sizeof(sbuf), "%d:%d", p[k].first, p[k].second);
            dst.append(sbuf, (size_t)pb);
        }
        dst.push_back('\n');
    };

    if (doVec3d) init_compress_lut();
    if (Q_cnt == 1 && !doBnb) {
        // Single-query fast path (web / interactive CLI): parallelize Stage-2 across all candidates!
        const int qi = 0;
        const uint32_t q_dom = q_dom_ids[0];
        QueryProfile QP_shared;
        QP_shared.init_from_mmap(qdb, q_dom, D, cos_scale, cos_shift, sw_scale,
                                 aa_pair_tbl, stockSubmatAA, doBias, doRev, do3d,
                                 subM, pBack, comp_bias_scale, b62_to_fs, conf_weight);
        const int n = QP_shared.L;
        const int segQ = QP_shared.segQ;
        const auto& cands = cand_lists[0];
        const size_t n_cands = cands.size();
        std::vector<HitOut> hits(n_cands);
        std::vector<uint8_t> hit_valid(n_cands, 0);
        std::vector<std::string> cand_pre3d(doDumpPre3d ? n_cands : 0);
        const char* qname = qdb.dom_name(q_dom);
        const size_t qn_len = qdb.doms[q_dom].name_len;

        #pragma omp parallel
        {
            uint64_t local_3d_calls = 0;
            uint64_t local_rev_skips = 0;
            uint64_t local_fp32_fallbacks = 0;
            zerop_feat55::RowBuffer target_features;
            AlignedBuf u_i16_buf, hp_buf, hc_buf, fc_buf, hb_buf, tr_u8_buf;
            if (useInt8) {
                u_i16_buf.reset((size_t)maxL * maxSeg * 32);
                hp_buf.reset((size_t)maxSeg * 32);
                hc_buf.reset((size_t)maxSeg * 32);
                fc_buf.reset((size_t)maxSeg * 32);
                hb_buf.reset((size_t)maxSeg * 32);
                if (do3d || doDumpAln) tr_u8_buf.reset((size_t)maxL * maxSeg * 16);
            }
            std::vector<float> q_f32_deq, t_f32_deq, tca_buf, u_fp32, Hprev_f, Hcur_f, Fcol_f, lddt_red;
            std::vector<int32_t> q2a_buf(n, -1);
            std::vector<unsigned char> trace_f;
            Path path;
            path.reserve(maxL);
            MiniTMStock* tm = (do3d && !doVec3d) ? new MiniTMStock((int)maxL + 8) : nullptr;
            MiniTMVec* tm_vec = (do3d && doVec3d) ? new MiniTMVec((int)maxL + 8) : nullptr;
            if (tm) tm->setQuery(n, QP_shared.qcx.data(), QP_shared.qcy.data(), QP_shared.qcz.data());

            #pragma omp for schedule(dynamic, 8)
            for (size_t ci = 0; ci < n_cands; ci++) {
                const uint32_t t_dom = cands[ci];
                const DomRec& tdr = tdb.doms[t_dom];
                const int m = (int)tdr.L;
                if (m <= 0) continue;
                const auto target_rows = target_features.get(tdb, t_dom);

                auto append_pre3d = [&](float fwd_val, float score_1d, int ebi, int ebj, bool fp32_endpos) {
                    if (!doDumpPre3d) return;
                    const bool endpos_ok = fp32_endpos ? (ebi > 0 && ebj > 0) : (ebi >= 0 && ebj >= 0);
                    const int elig = (((!t548Neg3d) ? (score_1d > 0.0f) : (fwd_val > 0.0f)) && endpos_ok) ? 1 : 0;
                    append_pre3d_line(cand_pre3d[ci], qname, qn_len,
                                      tdb.dom_name(t_dom), tdr.name_len,
                                      n, m, fwd_val, score_1d, elig, cand_s1[qi][ci]);
                };

                auto run_fp32_pair = [&](bool has_reject_override = false, float reject_override = 0.0f) -> HitOut {
                    const float* q_feat_ptr = nullptr;
                    const float* t_feat_ptr = nullptr;
                    if (feat_f32_mmap && !q_is_db) {
                        q_feat_ptr = feat_f32_mmap + qdb.doms[q_dom].res_off * (size_t)D;
                        t_feat_ptr = feat_f32_mmap + tdr.res_off * (size_t)D;
                    } else {
                        q_f32_deq.resize((size_t)n * D);
                        for (int r = 0; r < n; r++) {
                            float sc = QP_shared.rscale[r];
                            const int8_t* qs = &QP_shared.q_s8_lin[(size_t)r * 64];
                            for (int k = 0; k < D; k++) q_f32_deq[(size_t)r * D + k] = (float)qs[k] * sc;
                        }
                        t_f32_deq.resize((size_t)m * D);
                        const uint8_t* tfu = target_rows.features;
                        const float*   trs = target_rows.scales;
                        for (int r = 0; r < m; r++) {
                            float sc = trs[r];
                            for (int k = 0; k < D; k++)
                                t_f32_deq[(size_t)r * D + k] = (float)((int)tfu[(size_t)r * D + k] - Q_INT8_MAX) * sc;
                        }
                        q_feat_ptr = q_f32_deq.data();
                        t_feat_ptr = t_f32_deq.data();
                    }
                    const uint8_t* taac = tdb.aa_code + tdr.res_off;
                    const uint8_t* tconf = tdb.conf_u8 ? (tdb.conf_u8 + tdr.res_off) : nullptr;
                    const bool pair_conf_weight = conf_weight &&
                        (QP_shared.has_nonunit_conf || (tconf && !(tdr.flags & 2u)));
                    u_fp32.resize((size_t)n * m);
                    for (int i = 0; i < n; i++) {
                        const float* vi = q_feat_ptr + (size_t)i * D;
                        const int qa = stockSubmatAA ? QP_shared.fsaa[i] : QP_shared.aa[i];
                        const float* aar = aa_pair_tbl[qa];
                        float* urow = &u_fp32[(size_t)i * m];
                        for (int j = 0; j < m; j++) {
                            uint8_t tc = taac[j];
                            int ta = stockSubmatAA ? b62_to_fs[tc <= 20 ? tc : 20] : ((tc < 20) ? (int)tc : 19);
                            const float cij = pair_conf_weight ? (QP_shared.conf[i] * conf_decode_u8(tconf, j)) : 1.0f;
                            urow[j] = pair_conf_weight ? (cij * (cos_scale * dotD_exact(vi, t_feat_ptr + (size_t)j * D, D) + cos_shift) + aar[ta])
                                                  : (cos_scale * dotD_exact(vi, t_feat_ptr + (size_t)j * D, D) + cos_shift + aar[ta]);
                        }
                    }
                    const float* bfwd = doBias ? QP_shared.bias_fwd.data() : nullptr;
                    const float* brev = (doBias && doRev) ? QP_shared.bias_rev.data() : nullptr;
                    int bi = 0, bj = 0, rbi = 0, rbj = 0;
                    float fwd_best = gotohScoreOnlyFp32(u_fp32.data(), bfwd, false, n, m,
                                                        gap_open, gap_extend, Hprev_f, Hcur_f, Fcol_f, bi, bj);
                    const float F = std::max(0.0f, fwd_best);
                    const bool gate_fwd_nonpositive = gateEnabled && (fwd_best <= 0.0f);
                    const bool gate_skip_rev = gateEnabled && skipRevEarly && !gate_fwd_nonpositive &&
                                               (compute_gate_stat(F, n, m, gateModeEnum) < gateThresh);
                    float rev_best = 0.0f;
                    float score = fwd_best;
                    if (doRev && !(gate_fwd_nonpositive || gate_skip_rev)) {
                        rev_best = gotohScoreOnlyFp32(u_fp32.data(), brev, true, n, m,
                                                      gap_open, gap_extend, Hprev_f, Hcur_f, Fcol_f, rbi, rbj);
                        score = fwd_best - rev_best;
                    }
                    if (doDumpPre3d) append_pre3d(F, score, bi, bj, true);
                    if (gateEnabled) {
                        const float reject = has_reject_override ? reject_override : rejected_tail_score(F);
                        if (gate_fwd_nonpositive || gate_skip_rev) {
                            if (gate_skip_rev) local_rev_skips++;
                            return HitOut{t_dom, reject, 0.0f, 0.0f};
                        }
                        if (rev_best >= fwd_best || compute_gate_stat(score, n, m, gateModeEnum) < gateThresh ||
                            bi <= 0 || bj <= 0) {
                            return HitOut{t_dom, reject, 0.0f, 0.0f};
                        }
                        Path pf = gotohTraceBoundedFp32(u_fp32.data(), bfwd, bi, m, bi, bj,
                                                        gap_open, gap_extend, Hprev_f, Hcur_f, Fcol_f, trace_f);
                        if (pf.empty()) return HitOut{t_dom, reject, 0.0f, 0.0f};
                        float lddt = 0.0f, tmv_f = 0.0f;
                        local_3d_calls++;
                        const float* tca = tdb.get_ca_ptr(t_dom, tca_buf);
                        lddt = doVec3d
                            ? aln_lddt_csr_avx2(pf, QP_shared, tca, tca + m, tca + 2 * m, lddt_red, q2a_buf)
                            : aln_lddt_stock_soa(pf, QP_shared, QP_shared.qcx.data(), QP_shared.qcy.data(), QP_shared.qcz.data(),
                                                 QP_shared.lddt_norm.data(), tca, tca + m, tca + 2 * m, lddt_red);
                        double tmv = 0.0;
                        if ((int)pf.size() >= 3) {
                            tmv = doVec3d
                                ? tm_vec->approxTM(pf, QP_shared, tca, tca + m, tca + 2 * m, tmFast1)
                                : tm->approxTM(pf, m, tca, tca + m, tca + 2 * m, tmFast1);
                        }
                        tmv_f = (float)tmv;
                        score = score_3d(score, &pf, lddt, tmv, QP_shared, tdr,
                                         Hprev_f, Hcur_f, Fcol_f);
                        return HitOut{t_dom, score, lddt, tmv_f};
                    }
                    float lddt = 0.0f, tmv_f = 0.0f;
                    if (do3d) {
                        Path pf;
                        double tmv = 0.0;
                        bool need3d = t548Neg3d ? (fwd_best > 0.0f) : (score > 0.0f);
                        if (need3d && bi > 0 && bj > 0) {
                            pf = gotohTraceBoundedFp32(u_fp32.data(), bfwd, bi, m, bi, bj,
                                                            gap_open, gap_extend, Hprev_f, Hcur_f, Fcol_f, trace_f);
                            if (!pf.empty()) {
                                local_3d_calls++;
                                const float* tca = tdb.get_ca_ptr(t_dom, tca_buf);
                                lddt = doVec3d
                                    ? aln_lddt_csr_avx2(pf, QP_shared, tca, tca + m, tca + 2 * m, lddt_red, q2a_buf)
                                    : aln_lddt_stock_soa(pf, QP_shared, QP_shared.qcx.data(), QP_shared.qcy.data(), QP_shared.qcz.data(),
                                                         QP_shared.lddt_norm.data(), tca, tca + m, tca + 2 * m, lddt_red);
                                if ((int)pf.size() >= 3) {
                                    tmv = doVec3d
                                        ? tm_vec->approxTM(pf, QP_shared, tca, tca + m, tca + 2 * m, tmFast1)
                                        : tm->approxTM(pf, m, tca, tca + m, tca + 2 * m, tmFast1);
                                }
                                tmv_f = (float)tmv;
                            }
                        } else if (!t548Neg3d && score <= 0.0f) {
                            score = 0.0f;
                        }
                        score = score_3d(score, &pf, lddt, tmv, QP_shared, tdr, Hprev_f, Hcur_f, Fcol_f);
                    }
                    return HitOut{t_dom, score, lddt, tmv_f};
                };

                if (!useInt8) {
                    hits[ci] = run_fp32_pair();
                    hit_valid[ci] = 1;
                    continue;
                }

                __m256i* u_str = (__m256i*)u_i16_buf.ptr;
                ZEROP_PAIR_UNARY_FN(QP_shared, tdr)(
                    QP_shared,
                    target_rows.features,
                    target_rows.scales,
                    tdb.conf_u8 ? (tdb.conf_u8 + tdr.res_off) : nullptr,
                    tdb.aa_code + tdr.res_off,
                    stockSubmatAA, b62_to_fs, m, D, u_str);

                int bi = -1, bj = -1;
                int16_t fwd_i16 = farrar_qstriped_fwd_endpos_avx2(
                    u_str, n, m, segQ, go_i16, ge_i16, (do3d || doDumpPre3d),
                    (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr,
                    (__m256i*)hb_buf.ptr, bi, bj);
                if (fwd_i16 >= SW_SAT_LIM) {
                    local_fp32_fallbacks++;
                    hits[ci] = run_fp32_pair();
                    hit_valid[ci] = 1;
                    continue;
                }

                if (!do3d) {
                    float fwd_best = (float)((int)fwd_i16 - (int)SW_ZERO) * inv_sw_scale;
                    float score = fwd_best;
                    if (doRev) {
                        int16_t rev_i16 = farrar_qstriped_rev_score_avx2(
                            u_str, (const __m256i*)QP_shared.q_rev_delta_buf.ptr, QP_shared.has_rev_delta,
                            m, segQ, go_i16, ge_i16, SW_SAT_LIM,
                            (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr);
                        if (rev_i16 >= SW_SAT_LIM) {
                            local_fp32_fallbacks++;
                            hits[ci] = run_fp32_pair();
                            hit_valid[ci] = 1;
                            continue;
                        }
                        float rev_best = (float)((int)rev_i16 - (int)SW_ZERO) * inv_sw_scale;
                        score = fwd_best - rev_best;
                        if (doDumpPre3d) {
                            append_pre3d(std::max(0.0f, fwd_best),
                                         (float)((int)fwd_i16 - (int)rev_i16) * inv_sw_scale,
                                         bi, bj, false);
                        }
                    }
                    hits[ci] = HitOut{t_dom, score, 0.0f, 0.0f};
                    hit_valid[ci] = 1;
                } else {
                    if (gateEnabled) {
                        const float F = std::max(0.0f, (float)((int)fwd_i16 - (int)SW_ZERO) * inv_sw_scale);
                        const float reject = rejected_tail_score(F);
                        if (fwd_i16 <= SW_ZERO) {
                        hits[ci] = HitOut{t_dom, reject, 0.0f, 0.0f};
                        hit_valid[ci] = 1;
                        continue;
                        }
                        if (skipRevEarly && compute_gate_stat(F, n, m, gateModeEnum) < gateThresh) {
                            local_rev_skips++;
                        hits[ci] = HitOut{t_dom, reject, 0.0f, 0.0f};
                        hit_valid[ci] = 1;
                        continue;
                        }
                        int16_t term_ge = fwd_i16;
                        int16_t rev_i16 = farrar_qstriped_rev_score_avx2(
                            u_str, (const __m256i*)QP_shared.q_rev_delta_buf.ptr, QP_shared.has_rev_delta,
                            m, segQ, go_i16, ge_i16, term_ge,
                            (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr);
                        if (rev_i16 >= SW_SAT_LIM) {
                            local_fp32_fallbacks++;
                        hits[ci] = run_fp32_pair(true, reject);
                        hit_valid[ci] = 1;
                        continue;
                        }
                        if (rev_i16 >= fwd_i16) {
                        hits[ci] = HitOut{t_dom, reject, 0.0f, 0.0f};
                        hit_valid[ci] = 1;
                        continue;
                        }
                        float score = (float)((int)fwd_i16 - (int)rev_i16) * inv_sw_scale;
                        if (compute_gate_stat(score, n, m, gateModeEnum) < gateThresh || bi < 0 || bj < 0) {
                        hits[ci] = HitOut{t_dom, reject, 0.0f, 0.0f};
                        hit_valid[ci] = 1;
                        continue;
                        }
                        farrar_qstriped_trace_prefix_avx2(
                            u_str, bj, segQ, go_i16, ge_i16,
                            (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr,
                            (uint8_t*)tr_u8_buf.ptr);
                        decode_qstriped_trace_u8((const uint8_t*)tr_u8_buf.ptr, segQ, bi, bj, path);
                        if (path.empty()) {
                        hits[ci] = HitOut{t_dom, reject, 0.0f, 0.0f};
                        hit_valid[ci] = 1;
                        continue;
                        }
                        float lddt = 0.0f, tmv_f = 0.0f;
                        local_3d_calls++;
                        const float* tca = tdb.get_ca_ptr(t_dom, tca_buf);
                        lddt = doVec3d
                            ? aln_lddt_csr_avx2(path, QP_shared, tca, tca + m, tca + 2 * m, lddt_red, q2a_buf)
                            : aln_lddt_stock_soa(path, QP_shared, QP_shared.qcx.data(), QP_shared.qcy.data(), QP_shared.qcz.data(),
                                                 QP_shared.lddt_norm.data(), tca, tca + m, tca + 2 * m, lddt_red);
                        double tmv = 0.0;
                        if ((int)path.size() >= 3) {
                            tmv = doVec3d
                                ? tm_vec->approxTM(path, QP_shared, tca, tca + m, tca + 2 * m, tmFast1)
                                : tm->approxTM(path, m, tca, tca + m, tca + 2 * m, tmFast1);
                        }
                        tmv_f = (float)tmv;
                        score = score_3d(score, &path, lddt, tmv, QP_shared, tdr,
                                         Hprev_f, Hcur_f, Fcol_f);
                        hits[ci] = HitOut{t_dom, score, lddt, tmv_f};
                        hit_valid[ci] = 1;
                        continue;
                    } else {

                    if (!t548Neg3d && fwd_i16 <= SW_ZERO && !doDumpPre3d) {
                        const float score = score_3d(0.0f, nullptr, 0.0f, 0.0, QP_shared, tdr,
                                                     Hprev_f, Hcur_f, Fcol_f);
                        hits[ci] = HitOut{t_dom, score, 0.0f, 0.0f};
                        hit_valid[ci] = 1;
                        continue;
                    }
                    int16_t term_ge = (t548Neg3d || doDumpPre3d) ? SW_SAT_LIM : fwd_i16;
                    int16_t rev_i16 = farrar_qstriped_rev_score_avx2(
                        u_str, (const __m256i*)QP_shared.q_rev_delta_buf.ptr, QP_shared.has_rev_delta,
                        m, segQ, go_i16, ge_i16, term_ge,
                        (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr);
                    if (rev_i16 >= SW_SAT_LIM) {
                        local_fp32_fallbacks++;
                        hits[ci] = run_fp32_pair();
                        hit_valid[ci] = 1;
                        continue;
                    }
                    if (doDumpPre3d) {
                        append_pre3d(std::max(0.0f, (float)((int)fwd_i16 - (int)SW_ZERO) * inv_sw_scale),
                                     (float)((int)fwd_i16 - (int)rev_i16) * inv_sw_scale,
                                     bi, bj, false);
                    }
                    if (!t548Neg3d && fwd_i16 <= SW_ZERO) {
                        const float score = score_3d(0.0f, nullptr, 0.0f, 0.0, QP_shared, tdr,
                                                     Hprev_f, Hcur_f, Fcol_f);
                        hits[ci] = HitOut{t_dom, score, 0.0f, 0.0f};
                        hit_valid[ci] = 1;
                        continue;
                    }
                    if (!t548Neg3d && rev_i16 >= fwd_i16) {
                        const float score = score_3d(0.0f, nullptr, 0.0f, 0.0, QP_shared, tdr,
                                                     Hprev_f, Hcur_f, Fcol_f);
                        hits[ci] = HitOut{t_dom, score, 0.0f, 0.0f};
                        hit_valid[ci] = 1;
                        continue;
                    }

                    float score = (float)((int)fwd_i16 - (int)rev_i16) * inv_sw_scale;
                    float lddt = 0.0f, tmv_f = 0.0f;
                    path.clear();
                    double tmv = 0.0;
                    bool need3d = t548Neg3d ? (fwd_i16 > SW_ZERO) : (fwd_i16 > rev_i16);
                    if (need3d && bi >= 0 && bj >= 0) {
                        farrar_qstriped_trace_prefix_avx2(
                            u_str, bj, segQ, go_i16, ge_i16,
                            (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr,
                            (uint8_t*)tr_u8_buf.ptr);
                        decode_qstriped_trace_u8((const uint8_t*)tr_u8_buf.ptr, segQ, bi, bj, path);
                        if (!path.empty()) {
                            local_3d_calls++;
                            const float* tca = tdb.get_ca_ptr(t_dom, tca_buf);
                            lddt = doVec3d
                                ? aln_lddt_csr_avx2(path, QP_shared, tca, tca + m, tca + 2 * m, lddt_red, q2a_buf)
                                : aln_lddt_stock_soa(path, QP_shared, QP_shared.qcx.data(), QP_shared.qcy.data(), QP_shared.qcz.data(),
                                                     QP_shared.lddt_norm.data(), tca, tca + m, tca + 2 * m, lddt_red);
                            if ((int)path.size() >= 3) {
                                tmv = doVec3d
                                    ? tm_vec->approxTM(path, QP_shared, tca, tca + m, tca + 2 * m, tmFast1)
                                    : tm->approxTM(path, m, tca, tca + m, tca + 2 * m, tmFast1);
                            }
                            tmv_f = (float)tmv;
                        }
                    }
                    score = score_3d(score, &path, lddt, tmv, QP_shared, tdr, Hprev_f, Hcur_f, Fcol_f);
                    hits[ci] = HitOut{t_dom, score, lddt, tmv_f};
                    hit_valid[ci] = 1;

                    }
                }
            }
            total_3d_calls.fetch_add(local_3d_calls, std::memory_order_relaxed);
            total_rev_skips.fetch_add(local_rev_skips, std::memory_order_relaxed);
            total_fp32_fallbacks.fetch_add(local_fp32_fallbacks, std::memory_order_relaxed);
            delete tm;
            delete tm_vec;
        }

        if (doDumpPre3d) {
            for (size_t ci = 0; ci < n_cands; ci++) {
                if (!cand_pre3d[ci].empty()) q_out_pre3d[qi] += cand_pre3d[ci];
            }
        }

        // Compact valid hits preserving candidate order
        size_t wpos = 0;
        for (size_t ci = 0; ci < n_cands; ci++) {
            if (hit_valid[ci]) hits[wpos++] = hits[ci];
        }
        hits.resize(wpos);

        int n_emit = (int)hits.size();
        if (sortHits) {
            auto hcmp = [](const HitOut& a, const HitOut& b) {
                return (a.score != b.score) ? (a.score > b.score) : (a.tid < b.tid);
            };
            if (max_out > 0 && max_out < n_emit) {
                std::nth_element(hits.begin(), hits.begin() + max_out, hits.end(), hcmp);
                n_emit = max_out;
            }
            std::sort(hits.begin(), hits.begin() + n_emit, hcmp);
        } else if (max_out > 0 && max_out < n_emit) {
            n_emit = max_out;
        }
        total_emitted.fetch_add((uint64_t)n_emit, std::memory_order_relaxed);

        std::string& out_s = q_out_tsv[qi];
        out_s.reserve((size_t)n_emit * 44);
        char numbuf[96];
        for (int h = 0; h < n_emit; h++) {
            const HitOut& ho = hits[h];
            out_s.append(qname, qn_len);
            out_s.push_back('\t');
            out_s.append(tdb.dom_name(ho.tid), tdb.doms[ho.tid].name_len);
            int nb = do3d
                ? std::snprintf(numbuf, sizeof(numbuf), "\t%.6g\t%.6g\t%.6g\n", ho.score, ho.lddt, ho.tm)
                : std::snprintf(numbuf, sizeof(numbuf), "\t%.6g\n", ho.score);
            out_s.append(numbuf, (size_t)nb);
        }

        if (doDumpAln && n_emit > 0) {
            const int n_dump = (dump_top > 0) ? std::min(n_emit, dump_top) : n_emit;
            std::vector<Path> dump_paths(n_dump);
            #pragma omp parallel
            {
                zerop_feat55::RowBuffer target_features;
                AlignedBuf u_i16_buf, hp_buf, hc_buf, fc_buf, hb_buf, tr_u8_buf;
                if (useInt8) {
                    u_i16_buf.reset((size_t)maxL * maxSeg * 32);
                    hp_buf.reset((size_t)maxSeg * 32);
                    hc_buf.reset((size_t)maxSeg * 32);
                    fc_buf.reset((size_t)maxSeg * 32);
                    hb_buf.reset((size_t)maxSeg * 32);
                    tr_u8_buf.reset((size_t)maxL * maxSeg * 16);
                }
                std::vector<float> q_f32_deq, t_f32_deq, u_fp32, Hprev_f, Hcur_f, Fcol_f;
                std::vector<unsigned char> trace_f;

                #pragma omp for schedule(dynamic, 4)
                for (int h = 0; h < n_dump; h++) {
                    const uint32_t t_dom = hits[h].tid;
                    const DomRec& tdr = tdb.doms[t_dom];
                    const int m = (int)tdr.L;
                    if (m <= 0 || (gateEnabled && hits[h].score < 0.0f)) continue;
                    const auto target_rows = target_features.get(tdb, t_dom);

                    auto trace_fp32 = [&]() {
                        q_f32_deq.resize((size_t)n * D);
                        for (int r = 0; r < n; r++) {
                            float sc = QP_shared.rscale[r];
                            const int8_t* qs = &QP_shared.q_s8_lin[(size_t)r * 64];
                            for (int k = 0; k < D; k++) q_f32_deq[(size_t)r * D + k] = (float)qs[k] * sc;
                        }
                        t_f32_deq.resize((size_t)m * D);
                        const uint8_t* tfu = target_rows.features;
                        const float*   trs = target_rows.scales;
                        for (int r = 0; r < m; r++) {
                            float sc = trs[r];
                            for (int k = 0; k < D; k++)
                                t_f32_deq[(size_t)r * D + k] = (float)((int)tfu[(size_t)r * D + k] - Q_INT8_MAX) * sc;
                        }
                        const uint8_t* taac = tdb.aa_code + tdr.res_off;
                        const uint8_t* tconf = tdb.conf_u8 ? (tdb.conf_u8 + tdr.res_off) : nullptr;
                        u_fp32.resize((size_t)n * m);
                        for (int i = 0; i < n; i++) {
                            const float* vi = q_f32_deq.data() + (size_t)i * D;
                            const int qa = stockSubmatAA ? QP_shared.fsaa[i] : QP_shared.aa[i];
                            const float* aar = aa_pair_tbl[qa];
                            float* urow = &u_fp32[(size_t)i * m];
                            for (int j = 0; j < m; j++) {
                                uint8_t tc = taac[j];
                                int ta = stockSubmatAA ? b62_to_fs[tc <= 20 ? tc : 20] : ((tc < 20) ? (int)tc : 19);
                                const float cij = conf_weight ? (QP_shared.conf[i] * conf_decode_u8(tconf, j)) : 1.0f;
                                urow[j] = conf_weight ? (cij * (cos_scale * dotD_exact(vi, t_f32_deq.data() + (size_t)j * D, D) + cos_shift) + aar[ta])
                                                      : (cos_scale * dotD_exact(vi, t_f32_deq.data() + (size_t)j * D, D) + cos_shift + aar[ta]);
                            }
                        }
                        const float* bfwd = doBias ? QP_shared.bias_fwd.data() : nullptr;
                        int bi = 0, bj = 0;
                        float fwd_best = gotohScoreOnlyFp32(u_fp32.data(), bfwd, false, n, m,
                                                            gap_open, gap_extend, Hprev_f, Hcur_f, Fcol_f, bi, bj);
                        if (fwd_best > 0.0f && bi > 0 && bj > 0) {
                            dump_paths[h] = gotohTraceBoundedFp32(u_fp32.data(), bfwd, bi, m, bi, bj,
                                                                  gap_open, gap_extend, Hprev_f, Hcur_f, Fcol_f, trace_f);
                        }
                    };

                    if (!useInt8) {
                        trace_fp32();
                        continue;
                    }
                    __m256i* u_str = (__m256i*)u_i16_buf.ptr;
                    ZEROP_PAIR_UNARY_FN(QP_shared, tdr)(
                        QP_shared,
                        target_rows.features,
                        target_rows.scales,
                        tdb.conf_u8 ? (tdb.conf_u8 + tdr.res_off) : nullptr,
                        tdb.aa_code + tdr.res_off,
                        stockSubmatAA, b62_to_fs, m, D, u_str);
                    int bi = -1, bj = -1;
                    int16_t fwd_i16 = farrar_qstriped_fwd_endpos_avx2(
                        u_str, n, m, segQ, go_i16, ge_i16, true,
                        (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr,
                        (__m256i*)hb_buf.ptr, bi, bj);
                    if (fwd_i16 >= SW_SAT_LIM) {
                        trace_fp32();
                    } else if (fwd_i16 > SW_ZERO && bi >= 0 && bj >= 0) {
                        farrar_qstriped_trace_prefix_avx2(
                            u_str, bj, segQ, go_i16, ge_i16,
                            (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr,
                            (uint8_t*)tr_u8_buf.ptr);
                        decode_qstriped_trace_u8((const uint8_t*)tr_u8_buf.ptr, segQ, bi, bj, dump_paths[h]);
                    }
                }
            }
            for (int h = 0; h < n_dump; h++) {
                const HitOut& ho = hits[h];
                append_aln_line(q_out_aln[qi], qname, qn_len,
                                tdb.dom_name(ho.tid), tdb.doms[ho.tid].name_len, ho.score, dump_paths[h]);
            }
        }
    } else {
    #pragma omp parallel
    {
        uint64_t local_3d_calls = 0;
        uint64_t local_rev_skips = 0;
        uint64_t local_fp32_fallbacks = 0;
        uint64_t local_bnb_3d_skips = 0;
        QueryProfile QP;
        zerop_feat55::RowBuffer target_features;
        AlignedBuf u_i16_buf, hp_buf, hc_buf, fc_buf, hb_buf, tr_u8_buf;
        if (useInt8) {
            u_i16_buf.reset((size_t)maxL * maxSeg * 32);
            hp_buf.reset((size_t)maxSeg * 32);
            hc_buf.reset((size_t)maxSeg * 32);
            fc_buf.reset((size_t)maxSeg * 32);
            hb_buf.reset((size_t)maxSeg * 32);
            if (do3d || doDumpAln) tr_u8_buf.reset((size_t)maxL * maxSeg * 16);
        }

        std::vector<float> q_f32_deq, t_f32_deq, tca_buf, u_fp32, Hprev_f, Hcur_f, Fcol_f, lddt_red;
        std::vector<int32_t> q2a_buf;
        std::vector<unsigned char> trace_f;
        Path path;
        path.reserve(maxL);
        std::vector<HitOut> hits;
        std::vector<HitOut> fp32_hits;
        std::vector<HitOut> zero_hits;
        std::vector<BnbCand> bnb_cands;

        MiniTMStock* tm = (do3d && !doVec3d) ? new MiniTMStock((int)maxL + 8) : nullptr;
        MiniTMVec* tm_vec = (do3d && doVec3d) ? new MiniTMVec((int)maxL + 8) : nullptr;

        #pragma omp for schedule(dynamic, 1)
        for (int ord = 0; ord < Q_cnt; ord++) {
            const int qi = q_sched[ord];
            const uint32_t q_dom = q_dom_ids[qi];
            QP.init_from_mmap(qdb, q_dom, D, cos_scale, cos_shift, sw_scale,
                              aa_pair_tbl, stockSubmatAA, doBias, doRev, do3d,
                              subM, pBack, comp_bias_scale, b62_to_fs, conf_weight);
            const int n = QP.L;
            const int segQ = QP.segQ;
            if (tm) tm->setQuery(n, QP.qcx.data(), QP.qcy.data(), QP.qcz.data());
            if (doVec3d && (int)q2a_buf.size() < n) q2a_buf.assign(n, -1);

            const auto& cands = cand_lists[qi];
            hits.clear();
            fp32_hits.clear();
            zero_hits.clear();
            bnb_cands.clear();
            hits.reserve(std::max<size_t>(64, cands.size()));
            fp32_hits.reserve(cands.size());
            zero_hits.reserve(cands.size());
            bnb_cands.reserve(cands.size());

            for (size_t ci = 0; ci < cands.size(); ci++) {
                const uint32_t t_dom = cands[ci];
                const DomRec& tdr = tdb.doms[t_dom];
                const int m = (int)tdr.L;
                if (m <= 0) continue;
                const auto target_rows = target_features.get(tdb, t_dom);

                const char* qname_pre3d = qdb.dom_name(q_dom);
                const size_t qn_len_pre3d = qdb.doms[q_dom].name_len;
                auto append_pre3d = [&](float fwd_val, float score_1d, int ebi, int ebj, bool fp32_endpos) {
                    if (!doDumpPre3d) return;
                    const bool endpos_ok = fp32_endpos ? (ebi > 0 && ebj > 0) : (ebi >= 0 && ebj >= 0);
                    const int elig = (((!t548Neg3d) ? (score_1d > 0.0f) : (fwd_val > 0.0f)) && endpos_ok) ? 1 : 0;
                    append_pre3d_line(q_out_pre3d[qi], qname_pre3d, qn_len_pre3d,
                                      tdb.dom_name(t_dom), tdr.name_len,
                                      n, m, fwd_val, score_1d, elig, cand_s1[qi][ci]);
                };

                auto run_fp32_pair = [&](bool has_reject_override = false, float reject_override = 0.0f) -> HitOut {
                    const float* q_feat_ptr = nullptr;
                    const float* t_feat_ptr = nullptr;
                    if (feat_f32_mmap && !q_is_db) {
                        q_feat_ptr = feat_f32_mmap + qdb.doms[q_dom].res_off * (size_t)D;
                        t_feat_ptr = feat_f32_mmap + tdr.res_off * (size_t)D;
                    } else {
                        q_f32_deq.resize((size_t)n * D);
                        for (int r = 0; r < n; r++) {
                            float sc = QP.rscale[r];
                            const int8_t* qs = &QP.q_s8_lin[(size_t)r * 64];
                            for (int k = 0; k < D; k++) q_f32_deq[(size_t)r * D + k] = (float)qs[k] * sc;
                        }
                        t_f32_deq.resize((size_t)m * D);
                        const uint8_t* tfu = target_rows.features;
                        const float*   trs = target_rows.scales;
                        for (int r = 0; r < m; r++) {
                            float sc = trs[r];
                            for (int k = 0; k < D; k++)
                                t_f32_deq[(size_t)r * D + k] = (float)((int)tfu[(size_t)r * D + k] - Q_INT8_MAX) * sc;
                        }
                        q_feat_ptr = q_f32_deq.data();
                        t_feat_ptr = t_f32_deq.data();
                    }

                    const uint8_t* taac = tdb.aa_code + tdr.res_off;
                    const uint8_t* tconf = tdb.conf_u8 ? (tdb.conf_u8 + tdr.res_off) : nullptr;
                    const bool pair_conf_weight = conf_weight &&
                        (QP.has_nonunit_conf || (tconf && !(tdr.flags & 2u)));
                    u_fp32.resize((size_t)n * m);
                    for (int i = 0; i < n; i++) {
                        const float* vi = q_feat_ptr + (size_t)i * D;
                        const int qa = stockSubmatAA ? QP.fsaa[i] : QP.aa[i];
                        const float* aar = aa_pair_tbl[qa];
                        float* urow = &u_fp32[(size_t)i * m];
                        for (int j = 0; j < m; j++) {
                            uint8_t tc = taac[j];
                            int ta = stockSubmatAA ? b62_to_fs[tc <= 20 ? tc : 20] : ((tc < 20) ? (int)tc : 19);
                            const float cij = pair_conf_weight ? (QP.conf[i] * conf_decode_u8(tconf, j)) : 1.0f;
                            urow[j] = pair_conf_weight ? (cij * (cos_scale * dotD_exact(vi, t_feat_ptr + (size_t)j * D, D) + cos_shift) + aar[ta])
                                                  : (cos_scale * dotD_exact(vi, t_feat_ptr + (size_t)j * D, D) + cos_shift + aar[ta]);
                        }
                    }

                    const float* bfwd = doBias ? QP.bias_fwd.data() : nullptr;
                    const float* brev = (doBias && doRev) ? QP.bias_rev.data() : nullptr;
                    int bi = 0, bj = 0, rbi = 0, rbj = 0;
                    float fwd_best = gotohScoreOnlyFp32(u_fp32.data(), bfwd, false, n, m,
                                                        gap_open, gap_extend, Hprev_f, Hcur_f, Fcol_f, bi, bj);
                    const float F = std::max(0.0f, fwd_best);
                    const bool gate_fwd_nonpositive = gateEnabled && (fwd_best <= 0.0f);
                    const bool gate_skip_rev = gateEnabled && skipRevEarly && !gate_fwd_nonpositive &&
                                               (compute_gate_stat(F, n, m, gateModeEnum) < gateThresh);
                    float rev_best = 0.0f;
                    float score = fwd_best;
                    if (doRev && !(gate_fwd_nonpositive || gate_skip_rev)) {
                        rev_best = gotohScoreOnlyFp32(u_fp32.data(), brev, true, n, m,
                                                      gap_open, gap_extend, Hprev_f, Hcur_f, Fcol_f, rbi, rbj);
                        score = fwd_best - rev_best;
                    }
                    if (doDumpPre3d) append_pre3d(F, score, bi, bj, true);
                    if (gateEnabled) {
                        const float reject = has_reject_override ? reject_override : rejected_tail_score(F);
                        if (gate_fwd_nonpositive || gate_skip_rev) {
                            if (gate_skip_rev) local_rev_skips++;
                            return HitOut{t_dom, reject, 0.0f, 0.0f};
                        }
                        if (rev_best >= fwd_best || compute_gate_stat(score, n, m, gateModeEnum) < gateThresh ||
                            bi <= 0 || bj <= 0) {
                            return HitOut{t_dom, reject, 0.0f, 0.0f};
                        }
                        Path pf = gotohTraceBoundedFp32(u_fp32.data(), bfwd, bi, m, bi, bj,
                                                        gap_open, gap_extend, Hprev_f, Hcur_f, Fcol_f, trace_f);
                        if (pf.empty()) return HitOut{t_dom, reject, 0.0f, 0.0f};
                        float lddt = 0.0f, tmv_f = 0.0f;
                        local_3d_calls++;
                        const float* tca = tdb.get_ca_ptr(t_dom, tca_buf);
                        lddt = doVec3d
                            ? aln_lddt_csr_avx2(pf, QP, tca, tca + m, tca + 2 * m, lddt_red, q2a_buf)
                            : aln_lddt_stock_soa(pf, QP, QP.qcx.data(), QP.qcy.data(), QP.qcz.data(),
                                                 QP.lddt_norm.data(), tca, tca + m, tca + 2 * m, lddt_red);
                        double tmv = 0.0;
                        if ((int)pf.size() >= 3) {
                            tmv = doVec3d
                                ? tm_vec->approxTM(pf, QP, tca, tca + m, tca + 2 * m, tmFast1)
                                : tm->approxTM(pf, m, tca, tca + m, tca + 2 * m, tmFast1);
                        }
                        tmv_f = (float)tmv;
                        score = score_3d(score, &pf, lddt, tmv, QP, tdr,
                                         Hprev_f, Hcur_f, Fcol_f);
                        return HitOut{t_dom, score, lddt, tmv_f};
                    }
                    float lddt = 0.0f, tmv_f = 0.0f;
                    if (do3d) {
                        Path pf;
                        double tmv = 0.0;
                        bool need3d = t548Neg3d ? (fwd_best > 0.0f) : (score > 0.0f);
                        if (need3d && bi > 0 && bj > 0) {
                            pf = gotohTraceBoundedFp32(u_fp32.data(), bfwd, bi, m, bi, bj,
                                                            gap_open, gap_extend, Hprev_f, Hcur_f, Fcol_f, trace_f);
                            if (!pf.empty()) {
                                local_3d_calls++;
                                const float* tca = tdb.get_ca_ptr(t_dom, tca_buf);
                                lddt = doVec3d
                                    ? aln_lddt_csr_avx2(pf, QP, tca, tca + m, tca + 2 * m, lddt_red, q2a_buf)
                                    : aln_lddt_stock_soa(pf, QP, QP.qcx.data(), QP.qcy.data(), QP.qcz.data(),
                                                         QP.lddt_norm.data(), tca, tca + m, tca + 2 * m, lddt_red);
                                if ((int)pf.size() >= 3) {
                                    tmv = doVec3d
                                        ? tm_vec->approxTM(pf, QP, tca, tca + m, tca + 2 * m, tmFast1)
                                        : tm->approxTM(pf, m, tca, tca + m, tca + 2 * m, tmFast1);
                                }
                                tmv_f = (float)tmv;
                            }
                        } else if (!t548Neg3d && score <= 0.0f) {
                            score = 0.0f;
                        }
                        score = score_3d(score, &pf, lddt, tmv, QP, tdr, Hprev_f, Hcur_f, Fcol_f);
                    }
                    return HitOut{t_dom, score, lddt, tmv_f};
                };

                if (doBnb) {
                    if (!useInt8) {
                        fp32_hits.push_back(run_fp32_pair());
                        continue;
                    }

                    __m256i* u_str = (__m256i*)u_i16_buf.ptr;
                    ZEROP_PAIR_UNARY_FN(QP, tdr)(
                        QP,
                        target_rows.features,
                        target_rows.scales,
                        tdb.conf_u8 ? (tdb.conf_u8 + tdr.res_off) : nullptr,
                        tdb.aa_code + tdr.res_off,
                        stockSubmatAA, b62_to_fs, m, D, u_str);
                    int bi = -1, bj = -1;
                    int16_t fwd_i16 = farrar_qstriped_fwd_endpos_avx2(
                        u_str, n, m, segQ, go_i16, ge_i16, true,
                        (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr,
                        (__m256i*)hb_buf.ptr, bi, bj);
                    if (fwd_i16 >= SW_SAT_LIM) {
                        local_fp32_fallbacks++;
                        fp32_hits.push_back(run_fp32_pair());
                    } else if (fwd_i16 <= SW_ZERO) {
                        zero_hits.push_back(HitOut{t_dom, 0.0f, 0.0f, 0.0f});
                    } else {
                        int16_t rev_i16 = farrar_qstriped_rev_score_avx2(
                            u_str, (const __m256i*)QP.q_rev_delta_buf.ptr, QP.has_rev_delta,
                            m, segQ, go_i16, ge_i16, fwd_i16,
                            (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr);
                        if (rev_i16 >= SW_SAT_LIM) {
                            local_fp32_fallbacks++;
                            fp32_hits.push_back(run_fp32_pair());
                        } else if (rev_i16 >= fwd_i16) {
                            zero_hits.push_back(HitOut{t_dom, 0.0f, 0.0f, 0.0f});
                        } else {
                            const float score_1d = (float)((int)fwd_i16 - (int)rev_i16) * inv_sw_scale;
                            if (bi >= 0 && bj >= 0) {
                                // Legacy TM can reach K/(K-1) <= 1.5. TM_ms is capped at 1.
                                float u_bound = g_rescore3d_legacy ? score_1d * 1.224745f : score_1d;
                                if (bnbCqrSet) {
                                    u_bound = cqr_upper_bound(cqr_model, score_1d, n, m,
                                                              cand_s1[qi][ci], ci);
                                }
                                bnb_cands.push_back(BnbCand{t_dom, (uint32_t)ci, score_1d, u_bound, bi, bj});
                            } else {
                                zero_hits.push_back(HitOut{t_dom, 0.0f, 0.0f, 0.0f});
                            }
                        }
                    }
                    continue;
                }

                if (!useInt8) {
                    hits.push_back(run_fp32_pair());
                    continue;
                }

                __m256i* u_str = (__m256i*)u_i16_buf.ptr;
                ZEROP_PAIR_UNARY_FN(QP, tdr)(
                    QP,
                    target_rows.features,
                    target_rows.scales,
                    tdb.conf_u8 ? (tdb.conf_u8 + tdr.res_off) : nullptr,
                    tdb.aa_code + tdr.res_off,
                    stockSubmatAA, b62_to_fs, m, D, u_str);

                int bi = -1, bj = -1;
                int16_t fwd_i16 = farrar_qstriped_fwd_endpos_avx2(
                    u_str, n, m, segQ, go_i16, ge_i16, (do3d || doDumpPre3d),
                    (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr,
                    (__m256i*)hb_buf.ptr, bi, bj);
                if (fwd_i16 >= SW_SAT_LIM) {
                    local_fp32_fallbacks++;
                    hits.push_back(run_fp32_pair());
                    continue;
                }

                if (!do3d) {
                    float fwd_best = (float)((int)fwd_i16 - (int)SW_ZERO) * inv_sw_scale;
                    float score = fwd_best;
                    if (doRev) {
                        int16_t rev_i16 = farrar_qstriped_rev_score_avx2(
                            u_str, (const __m256i*)QP.q_rev_delta_buf.ptr, QP.has_rev_delta,
                            m, segQ, go_i16, ge_i16, SW_SAT_LIM,
                            (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr);
                        if (rev_i16 >= SW_SAT_LIM) {
                            local_fp32_fallbacks++;
                            hits.push_back(run_fp32_pair());
                            continue;
                        }
                        float rev_best = (float)((int)rev_i16 - (int)SW_ZERO) * inv_sw_scale;
                        score = fwd_best - rev_best;
                        if (doDumpPre3d) {
                            append_pre3d(std::max(0.0f, fwd_best),
                                         (float)((int)fwd_i16 - (int)rev_i16) * inv_sw_scale,
                                         bi, bj, false);
                        }
                    }
                    hits.push_back(HitOut{t_dom, score, 0.0f, 0.0f});
                } else {
                    if (gateEnabled) {
                        const float F = std::max(0.0f, (float)((int)fwd_i16 - (int)SW_ZERO) * inv_sw_scale);
                        const float reject = rejected_tail_score(F);
                        if (fwd_i16 <= SW_ZERO) {
                        hits.push_back(HitOut{t_dom, reject, 0.0f, 0.0f});
                        continue;
                        }
                        if (skipRevEarly && compute_gate_stat(F, n, m, gateModeEnum) < gateThresh) {
                            local_rev_skips++;
                        hits.push_back(HitOut{t_dom, reject, 0.0f, 0.0f});
                        continue;
                        }
                        int16_t term_ge = fwd_i16;
                        int16_t rev_i16 = farrar_qstriped_rev_score_avx2(
                            u_str, (const __m256i*)QP.q_rev_delta_buf.ptr, QP.has_rev_delta,
                            m, segQ, go_i16, ge_i16, term_ge,
                            (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr);
                        if (rev_i16 >= SW_SAT_LIM) {
                            local_fp32_fallbacks++;
                        hits.push_back(run_fp32_pair(true, reject));
                        continue;
                        }
                        if (rev_i16 >= fwd_i16) {
                        hits.push_back(HitOut{t_dom, reject, 0.0f, 0.0f});
                        continue;
                        }
                        float score = (float)((int)fwd_i16 - (int)rev_i16) * inv_sw_scale;
                        if (compute_gate_stat(score, n, m, gateModeEnum) < gateThresh || bi < 0 || bj < 0) {
                        hits.push_back(HitOut{t_dom, reject, 0.0f, 0.0f});
                        continue;
                        }
                        farrar_qstriped_trace_prefix_avx2(
                            u_str, bj, segQ, go_i16, ge_i16,
                            (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr,
                            (uint8_t*)tr_u8_buf.ptr);
                        decode_qstriped_trace_u8((const uint8_t*)tr_u8_buf.ptr, segQ, bi, bj, path);
                        if (path.empty()) {
                        hits.push_back(HitOut{t_dom, reject, 0.0f, 0.0f});
                        continue;
                        }
                        float lddt = 0.0f, tmv_f = 0.0f;
                        local_3d_calls++;
                        const float* tca = tdb.get_ca_ptr(t_dom, tca_buf);
                        lddt = doVec3d
                            ? aln_lddt_csr_avx2(path, QP, tca, tca + m, tca + 2 * m, lddt_red, q2a_buf)
                            : aln_lddt_stock_soa(path, QP, QP.qcx.data(), QP.qcy.data(), QP.qcz.data(),
                                                 QP.lddt_norm.data(), tca, tca + m, tca + 2 * m, lddt_red);
                        double tmv = 0.0;
                        if ((int)path.size() >= 3) {
                            tmv = doVec3d
                                ? tm_vec->approxTM(path, QP, tca, tca + m, tca + 2 * m, tmFast1)
                                : tm->approxTM(path, m, tca, tca + m, tca + 2 * m, tmFast1);
                        }
                        tmv_f = (float)tmv;
                        score = score_3d(score, &path, lddt, tmv, QP, tdr,
                                         Hprev_f, Hcur_f, Fcol_f);
                        hits.push_back(HitOut{t_dom, score, lddt, tmv_f});
                        continue;
                    } else {

                    if (!t548Neg3d && fwd_i16 <= SW_ZERO && !doDumpPre3d) {
                        const float score = score_3d(0.0f, nullptr, 0.0f, 0.0, QP, tdr,
                                                     Hprev_f, Hcur_f, Fcol_f);
                        hits.push_back(HitOut{t_dom, score, 0.0f, 0.0f});
                        continue;
                    }
                    int16_t term_ge = (t548Neg3d || doDumpPre3d) ? SW_SAT_LIM : fwd_i16;
                    int16_t rev_i16 = farrar_qstriped_rev_score_avx2(
                        u_str, (const __m256i*)QP.q_rev_delta_buf.ptr, QP.has_rev_delta,
                        m, segQ, go_i16, ge_i16, term_ge,
                        (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr);
                    if (rev_i16 >= SW_SAT_LIM) {
                        local_fp32_fallbacks++;
                        hits.push_back(run_fp32_pair());
                        continue;
                    }
                    if (doDumpPre3d) {
                        append_pre3d(std::max(0.0f, (float)((int)fwd_i16 - (int)SW_ZERO) * inv_sw_scale),
                                     (float)((int)fwd_i16 - (int)rev_i16) * inv_sw_scale,
                                     bi, bj, false);
                    }
                    if (!t548Neg3d && fwd_i16 <= SW_ZERO) {
                        const float score = score_3d(0.0f, nullptr, 0.0f, 0.0, QP, tdr,
                                                     Hprev_f, Hcur_f, Fcol_f);
                        hits.push_back(HitOut{t_dom, score, 0.0f, 0.0f});
                        continue;
                    }
                    if (!t548Neg3d && rev_i16 >= fwd_i16) {
                        const float score = score_3d(0.0f, nullptr, 0.0f, 0.0, QP, tdr,
                                                     Hprev_f, Hcur_f, Fcol_f);
                        hits.push_back(HitOut{t_dom, score, 0.0f, 0.0f});
                        continue;
                    }

                    float score = (float)((int)fwd_i16 - (int)rev_i16) * inv_sw_scale;
                    float lddt = 0.0f, tmv_f = 0.0f;
                    path.clear();
                    double tmv = 0.0;
                    bool need3d = t548Neg3d ? (fwd_i16 > SW_ZERO) : (fwd_i16 > rev_i16);
                    if (need3d && bi >= 0 && bj >= 0) {
                        farrar_qstriped_trace_prefix_avx2(
                            u_str, bj, segQ, go_i16, ge_i16,
                            (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr,
                            (uint8_t*)tr_u8_buf.ptr);
                        decode_qstriped_trace_u8((const uint8_t*)tr_u8_buf.ptr, segQ, bi, bj, path);
                        if (!path.empty()) {
                            local_3d_calls++;
                            const float* tca = tdb.get_ca_ptr(t_dom, tca_buf);
                            lddt = doVec3d
                                ? aln_lddt_csr_avx2(path, QP, tca, tca + m, tca + 2 * m, lddt_red, q2a_buf)
                                : aln_lddt_stock_soa(path, QP, QP.qcx.data(), QP.qcy.data(), QP.qcz.data(),
                                                     QP.lddt_norm.data(), tca, tca + m, tca + 2 * m, lddt_red);
                            if ((int)path.size() >= 3) {
                                tmv = doVec3d
                                    ? tm_vec->approxTM(path, QP, tca, tca + m, tca + 2 * m, tmFast1)
                                    : tm->approxTM(path, m, tca, tca + m, tca + 2 * m, tmFast1);
                            }
                            tmv_f = (float)tmv;
                        }
                    }
                    score = score_3d(score, &path, lddt, tmv, QP, tdr, Hprev_f, Hcur_f, Fcol_f);
                    hits.push_back(HitOut{t_dom, score, lddt, tmv_f});

                    }
                }
            }

            if (doBnb) {
                auto hcmp = [](const HitOut& a, const HitOut& b) {
                    return (a.score != b.score) ? (a.score > b.score) : (a.tid < b.tid);
                };
                std::vector<HitOut> top_heap;
                top_heap.reserve(std::min<size_t>((size_t)max_out, cands.size()));
                auto heap_insert = [&](const HitOut& h) {
                    if ((int)top_heap.size() < max_out) {
                        top_heap.push_back(h);
                        std::push_heap(top_heap.begin(), top_heap.end(), hcmp);
                    } else if (!top_heap.empty() && hcmp(h, top_heap.front())) {
                        std::pop_heap(top_heap.begin(), top_heap.end(), hcmp);
                        top_heap.back() = h;
                        std::push_heap(top_heap.begin(), top_heap.end(), hcmp);
                    }
                };
                for (const HitOut& h : fp32_hits) heap_insert(h);

                std::sort(bnb_cands.begin(), bnb_cands.end(), [](const BnbCand& a, const BnbCand& b) {
                    return (a.u_bound != b.u_bound) ? (a.u_bound > b.u_bound) : (a.tid < b.tid);
                });
                for (size_t k = 0; k < bnb_cands.size(); k++) {
                    const BnbCand& cand = bnb_cands[k];
                    if ((int)top_heap.size() == max_out && cand.u_bound < top_heap.front().score) {
                        local_bnb_3d_skips += (uint64_t)(bnb_cands.size() - k);
                        break;
                    }

                    const DomRec& cdr = tdb.doms[cand.tid];
                    const int cm = (int)cdr.L;
                    path.clear();
                    if (cm > 0) {
                        const auto target_rows = target_features.get(tdb, cand.tid);
                        __m256i* u_str = (__m256i*)u_i16_buf.ptr;
                        ZEROP_PAIR_UNARY_FN(QP, cdr)(
                            QP,
                            target_rows.features,
                            target_rows.scales,
                            tdb.conf_u8 ? (tdb.conf_u8 + cdr.res_off) : nullptr,
                            tdb.aa_code + cdr.res_off,
                            stockSubmatAA, b62_to_fs, cm, D, u_str);
                        farrar_qstriped_trace_prefix_avx2(
                            u_str, cand.bj, segQ, go_i16, ge_i16,
                            (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr,
                            (uint8_t*)tr_u8_buf.ptr);
                        decode_qstriped_trace_u8((const uint8_t*)tr_u8_buf.ptr, segQ, cand.bi, cand.bj, path);
                    }

                    float score = cand.score_1d;
                    float lddt = 0.0f, tmv_f = 0.0f;
                    if (!path.empty()) {
                        if (bnbExact && (int)top_heap.size() == max_out && (int)path.size() >= 3) {
                            int nl = std::min(path.back().first - path.front().first,
                                              path.back().second - path.front().second);
                            if (nl < 1) nl = 1;
                            float trace_ub = cand.score_1d * (float)(std::sqrt((double)path.size() / (double)nl) * 1.00001);
                            if (!g_rescore3d_legacy) trace_ub = std::min(trace_ub, cand.score_1d);
                            if (trace_ub < top_heap.front().score) {
                                local_bnb_3d_skips++;
                                continue;
                            }
                        }
                        local_3d_calls++;
                        const float* tca = tdb.get_ca_ptr(cand.tid, tca_buf);
                        lddt = doVec3d
                            ? aln_lddt_csr_avx2(path, QP, tca, tca + cm, tca + 2 * cm, lddt_red, q2a_buf)
                            : aln_lddt_stock_soa(path, QP, QP.qcx.data(), QP.qcy.data(), QP.qcz.data(),
                                                 QP.lddt_norm.data(), tca, tca + cm, tca + 2 * cm, lddt_red);
                        double tmv = 0.0;
                        if ((int)path.size() >= 3) {
                            tmv = doVec3d
                                ? tm_vec->approxTM(path, QP, tca, tca + cm, tca + 2 * cm, tmFast1)
                                : tm->approxTM(path, cm, tca, tca + cm, tca + 2 * cm, tmFast1);
                        }
                        tmv_f = (float)tmv;
                        score = score * geometric_factor(lddt, tmv);
                    }
                    heap_insert(HitOut{cand.tid, score, lddt, tmv_f});
                }

                // Zero-score non-candidates are final hits too. Inserting all of them (rather
                // than only filling empty slots) preserves the exact score/tid Top-K ordering
                // when zero-filled tails compete on target-id ties.
                for (const HitOut& h : zero_hits) heap_insert(h);
                hits = std::move(top_heap);
            }

            int n_emit = (int)hits.size();
            if (sortHits) {
                auto hcmp = [](const HitOut& a, const HitOut& b) {
                    return (a.score != b.score) ? (a.score > b.score) : (a.tid < b.tid);
                };
                if (max_out > 0 && max_out < n_emit) {
                    std::nth_element(hits.begin(), hits.begin() + max_out, hits.end(), hcmp);
                    n_emit = max_out;
                }
                std::sort(hits.begin(), hits.begin() + n_emit, hcmp);
            } else if (max_out > 0 && max_out < n_emit) {
                n_emit = max_out;
            }
            total_emitted.fetch_add((uint64_t)n_emit, std::memory_order_relaxed);

            std::string& out_s = q_out_tsv[qi];
            out_s.reserve((size_t)n_emit * 44);
            const char* qname = qdb.dom_name(q_dom);
            const size_t qn_len = qdb.doms[q_dom].name_len;
            char numbuf[96];
            for (int h = 0; h < n_emit; h++) {
                const HitOut& ho = hits[h];
                out_s.append(qname, qn_len);
                out_s.push_back('\t');
                out_s.append(tdb.dom_name(ho.tid), tdb.doms[ho.tid].name_len);
                int nb = do3d
                    ? std::snprintf(numbuf, sizeof(numbuf), "\t%.6g\t%.6g\t%.6g\n", ho.score, ho.lddt, ho.tm)
                    : std::snprintf(numbuf, sizeof(numbuf), "\t%.6g\n", ho.score);
                out_s.append(numbuf, (size_t)nb);
            }
            if (doDumpAln && n_emit > 0) {
                const int n_dump = (dump_top > 0) ? std::min(n_emit, dump_top) : n_emit;
                for (int h = 0; h < n_dump; h++) {
                    const uint32_t t_dom = hits[h].tid;
                    const DomRec& tdr = tdb.doms[t_dom];
                    const int m = (int)tdr.L;
                    path.clear();
                    if (m > 0 && !(gateEnabled && hits[h].score < 0.0f)) {
                        const auto target_rows = target_features.get(tdb, t_dom);
                        auto trace_fp32 = [&]() {
                            q_f32_deq.resize((size_t)n * D);
                            for (int r = 0; r < n; r++) {
                                float sc = QP.rscale[r];
                                const int8_t* qs = &QP.q_s8_lin[(size_t)r * 64];
                                for (int k = 0; k < D; k++) q_f32_deq[(size_t)r * D + k] = (float)qs[k] * sc;
                            }
                            t_f32_deq.resize((size_t)m * D);
                            const uint8_t* tfu = target_rows.features;
                            const float*   trs = target_rows.scales;
                            for (int r = 0; r < m; r++) {
                                float sc = trs[r];
                                for (int k = 0; k < D; k++)
                                    t_f32_deq[(size_t)r * D + k] = (float)((int)tfu[(size_t)r * D + k] - Q_INT8_MAX) * sc;
                            }
                            const uint8_t* taac = tdb.aa_code + tdr.res_off;
                            const uint8_t* tconf = tdb.conf_u8 ? (tdb.conf_u8 + tdr.res_off) : nullptr;
                            u_fp32.resize((size_t)n * m);
                            for (int i = 0; i < n; i++) {
                                const float* vi = q_f32_deq.data() + (size_t)i * D;
                                const int qa = stockSubmatAA ? QP.fsaa[i] : QP.aa[i];
                                const float* aar = aa_pair_tbl[qa];
                                float* urow = &u_fp32[(size_t)i * m];
                                for (int j = 0; j < m; j++) {
                                    uint8_t tc = taac[j];
                                    int ta = stockSubmatAA ? b62_to_fs[tc <= 20 ? tc : 20] : ((tc < 20) ? (int)tc : 19);
                                    const float cij = conf_weight ? (QP.conf[i] * conf_decode_u8(tconf, j)) : 1.0f;
                                urow[j] = conf_weight ? (cij * (cos_scale * dotD_exact(vi, t_f32_deq.data() + (size_t)j * D, D) + cos_shift) + aar[ta])
                                                      : (cos_scale * dotD_exact(vi, t_f32_deq.data() + (size_t)j * D, D) + cos_shift + aar[ta]);
                                }
                            }
                            const float* bfwd = doBias ? QP.bias_fwd.data() : nullptr;
                            int bi = 0, bj = 0;
                            float fwd_best = gotohScoreOnlyFp32(u_fp32.data(), bfwd, false, n, m,
                                                                gap_open, gap_extend, Hprev_f, Hcur_f, Fcol_f, bi, bj);
                            if (fwd_best > 0.0f && bi > 0 && bj > 0) {
                                path = gotohTraceBoundedFp32(u_fp32.data(), bfwd, bi, m, bi, bj,
                                                             gap_open, gap_extend, Hprev_f, Hcur_f, Fcol_f, trace_f);
                            }
                        };
                        if (!useInt8) {
                            trace_fp32();
                        } else {
                            __m256i* u_str = (__m256i*)u_i16_buf.ptr;
                            ZEROP_PAIR_UNARY_FN(QP, tdr)(
                                QP,
                                target_rows.features,
                                target_rows.scales,
                                tdb.conf_u8 ? (tdb.conf_u8 + tdr.res_off) : nullptr,
                                tdb.aa_code + tdr.res_off,
                                stockSubmatAA, b62_to_fs, m, D, u_str);
                            int bi = -1, bj = -1;
                            int16_t fwd_i16 = farrar_qstriped_fwd_endpos_avx2(
                                u_str, n, m, segQ, go_i16, ge_i16, true,
                                (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr,
                                (__m256i*)hb_buf.ptr, bi, bj);
                            if (fwd_i16 >= SW_SAT_LIM) {
                                trace_fp32();
                            } else if (fwd_i16 > SW_ZERO && bi >= 0 && bj >= 0) {
                                farrar_qstriped_trace_prefix_avx2(
                                    u_str, bj, segQ, go_i16, ge_i16,
                                    (__m256i*)hp_buf.ptr, (__m256i*)hc_buf.ptr, (__m256i*)fc_buf.ptr,
                                    (uint8_t*)tr_u8_buf.ptr);
                                decode_qstriped_trace_u8((const uint8_t*)tr_u8_buf.ptr, segQ, bi, bj, path);
                            }
                        }
                    }
                    append_aln_line(q_out_aln[qi], qname, qn_len,
                                    tdb.dom_name(t_dom), tdr.name_len, hits[h].score, path);
                }
            }
        }
        total_3d_calls.fetch_add(local_3d_calls, std::memory_order_relaxed);
        total_rev_skips.fetch_add(local_rev_skips, std::memory_order_relaxed);
        total_fp32_fallbacks.fetch_add(local_fp32_fallbacks, std::memory_order_relaxed);
        total_bnb_3d_skips.fetch_add(local_bnb_3d_skips, std::memory_order_relaxed);
        delete tm;
        delete tm_vec;
    }
    }

    auto t_stage2_done = std::chrono::steady_clock::now();

    if (!out_path.empty() && out_path != "/dev/null") {
        FILE* fp = std::fopen(out_path.c_str(), "wb");
        if (!fp) { std::cerr << "Cannot write " << out_path << "\n"; return 1; }
        static thread_local char io_buf[1 << 20];
        std::setvbuf(fp, io_buf, _IOFBF, sizeof(io_buf));
        for (int qi = 0; qi < Q_cnt; qi++) {
            if (!q_out_tsv[qi].empty()) {
                size_t wr = std::fwrite(q_out_tsv[qi].data(), 1, q_out_tsv[qi].size(), fp);
                if (wr != q_out_tsv[qi].size()) {
                    std::cerr << "ERROR: short write to " << out_path << "\n";
                    std::fclose(fp);
                    return 1;
                }
            }
        }
        if (std::fclose(fp) != 0) {
            std::cerr << "ERROR: failed to close " << out_path << "\n";
            return 1;
        }
    }

    if (doDumpAln) {
        FILE* fa = std::fopen(dump_aln_path.c_str(), "wb");
        if (!fa) { std::cerr << "Cannot write " << dump_aln_path << "\n"; return 1; }
        for (int qi = 0; qi < Q_cnt; qi++) {
            if (!q_out_aln[qi].empty()) {
                size_t wr = std::fwrite(q_out_aln[qi].data(), 1, q_out_aln[qi].size(), fa);
                if (wr != q_out_aln[qi].size()) {
                    std::cerr << "ERROR: short write to " << dump_aln_path << "\n";
                    std::fclose(fa);
                    return 1;
                }
            }
        }
        if (std::fclose(fa) != 0) {
            std::cerr << "ERROR: failed to close " << dump_aln_path << "\n";
            return 1;
        }
    }

    if (doDumpPre3d) {
        FILE* fpd = std::fopen(dump_pre3d_path.c_str(), "wb");
        if (!fpd) { std::cerr << "Cannot write " << dump_pre3d_path << "\n"; return 1; }
        static thread_local char pre3d_io_buf[1 << 20];
        std::setvbuf(fpd, pre3d_io_buf, _IOFBF, sizeof(pre3d_io_buf));
        for (int qi = 0; qi < Q_cnt; qi++) {
            if (!q_out_pre3d[qi].empty()) {
                size_t wr = std::fwrite(q_out_pre3d[qi].data(), 1, q_out_pre3d[qi].size(), fpd);
                if (wr != q_out_pre3d[qi].size()) {
                    std::cerr << "ERROR: short write to " << dump_pre3d_path << "\n";
                    std::fclose(fpd);
                    return 1;
                }
            }
        }
        if (std::fclose(fpd) != 0) {
            std::cerr << "ERROR: failed to close " << dump_pre3d_path << "\n";
            return 1;
        }
    }

    auto t_cli_done = std::chrono::steady_clock::now();

    double mmap_s   = std::chrono::duration<double>(t_mmap_done - t_cli_start).count();
    double stage1_s = std::chrono::duration<double>(t_stage1_done - t_mmap_done).count();
    double stage2_s = std::chrono::duration<double>(t_stage2_done - t_stage1_done).count();
    double write_s  = std::chrono::duration<double>(t_cli_done - t_stage2_done).count();
    double total_s  = std::chrono::duration<double>(t_cli_done - t_cli_start).count();

    if (!timing_json_path.empty()) {
        char s1_thresh_json[64];
        if (!stage1ThreshSet) {
            std::snprintf(s1_thresh_json, sizeof(s1_thresh_json), "0");
        } else if (!std::isfinite(stage1Thresh)) {
            std::snprintf(s1_thresh_json, sizeof(s1_thresh_json), "\"-inf\"");
        } else {
            std::snprintf(s1_thresh_json, sizeof(s1_thresh_json), "%.9g", stage1Thresh);
        }
        std::ofstream jf(timing_json_path);
        if (!jf) {
            std::cerr << "ERROR: failed to write --timing-json '" << timing_json_path << "'\n";
            return 1;
        }
        jf << std::setprecision(9)
           << "{\n"
           << "  \"mode\": \"mmap_search\",\n"
           << "  \"prec\": \"" << prec << "\",\n"
           << "  \"isa\": \"" << resolved_isa << "\",\n"
           << "  \"diag_popcount\": \"" << (diag_mode ? (zerop_diag_cpu::use_avx2(diag) ? "avx2_vpshufb_4way_qtile2" : "scalar_popcnt") : "none") << "\",\n"
           << "  \"threads\": " << threads << ",\n"
           << "  \"n_targets\": " << tdb.hdr->n_doms << ",\n"
           << "  \"n_alignable_targets\": " << tdb.hdr->n_alignable << ",\n"
           << "  \"n_queries\": " << Q_cnt << ",\n"
           << "  \"topk\": " << (stage1ThreshSet ? 0 : topk) << ",\n"
           << "  \"max_out\": " << max_out << ",\n"
           << "  \"stage1_thresh_enabled\": " << (stage1ThreshSet ? "true" : "false") << ",\n"
           << "  \"stage1_thresh\": " << s1_thresh_json << ",\n"
           << "  \"stage1_min_k\": " << stage1MinK << ",\n"
           << "  \"stage1_max_k\": " << stage1MaxK << ",\n"
           << "  \"total_pairs\": " << total_pairs << ",\n"
           << "  \"mean_stage1_cands_per_query\": " << (Q_cnt > 0 ? (double)total_pairs / (double)Q_cnt : 0.0) << ",\n"
           << "  \"mean_emitted_per_query\": " << (Q_cnt > 0 ? (double)total_emitted.load() / (double)Q_cnt : 0.0) << ",\n"
           << "  \"csls\": 0.0,\n"
           << "  \"cos_scale\": " << cos_scale << ",\n"
           << "  \"cos_shift\": " << cos_shift << ",\n"
           << "  \"aa_weight\": " << aa_weight << ",\n"
           << "  \"stock_submat_aa\": " << (stockSubmatAA ? "true" : "false") << ",\n"
           << "  \"comp_bias_scale\": " << comp_bias_scale << ",\n"
           << "  \"gap_open\": " << gap_open << ",\n"
           << "  \"gap_extend\": " << gap_extend << ",\n"
           << "  \"rev\": " << (doRev ? "true" : "false") << ",\n"
           << "  \"comp_bias\": " << (doBias ? "true" : "false") << ",\n"
           << "  \"conf_weight\": " << (conf_weight ? "true" : "false") << ",\n"
           << "  \"conf_3d_blend\": " << (conf_3d_blend ? "true" : "false") << ",\n"
           << "  \"conf_present\": " << ((tdb.conf_u8 || qdb.conf_u8) ? "true" : "false") << ",\n"
           << "  \"rescore3d\": " << (do3d ? "true" : "false") << ",\n"
           << "  \"rescore3d_mode\": \"" << (!do3d ? "none" : (g_rescore3d_legacy ? "legacy_tmalign_lddt" : "mit_tm_ms_lrlddt")) << "\",\n"
           << "  \"bnb_mode\": \"" << (!doBnb ? "none" : (bnbExact ? "exact" : "cqr")) << "\",\n"
           << "  \"bnb_3d_skips\": " << total_bnb_3d_skips.load() << ",\n"
           << "  \"mean_bnb_3d_skips_per_query\": " << (Q_cnt > 0 ? (double)total_bnb_3d_skips.load() / (double)Q_cnt : 0.0) << ",\n"
           << "  \"gate_enabled\": " << (gateEnabled ? "true" : "false") << ",\n"
           << "  \"gate_mode\": \"" << gateMode << "\",\n"
           << "  \"gate_thresh\": " << gateThresh << ",\n"
           << "  \"skip_rev_early\": " << (skipRevEarly ? "true" : "false") << ",\n"
           << "  \"total_3d_calls\": " << total_3d_calls.load() << ",\n"
           << "  \"mean_3d_calls_per_query\": " << (Q_cnt > 0 ? (double)total_3d_calls.load() / (double)Q_cnt : 0.0) << ",\n"
           << "  \"rev_skips\": " << total_rev_skips.load() << ",\n"
           << "  \"mean_rev_skips_per_query\": " << (Q_cnt > 0 ? (double)total_rev_skips.load() / (double)Q_cnt : 0.0) << ",\n"
           << "  \"fp32_fallbacks\": " << total_fp32_fallbacks.load() << ",\n"
           << "  \"tm_fast1\": " << (tmFast1 ? "true" : "false") << ",\n"
           << "  \"mmap_open_s\": " << mmap_s << ",\n"
           << "  \"stage1_s\": " << stage1_s << ",\n"
           << "  \"stage2_s\": " << stage2_s << ",\n"
           << "  \"tsv_write_s\": " << write_s << ",\n"
           << "  \"internal_total_s\": " << total_s << ",\n"
           << "  \"internal_ms_per_query\": " << (Q_cnt > 0 ? 1000.0 * total_s / Q_cnt : 0.0) << ",\n"
           << "  \"stage1_ms_per_query\": " << (Q_cnt > 0 ? 1000.0 * stage1_s / Q_cnt : 0.0) << ",\n"
           << "  \"stage2_ms_per_query\": " << (Q_cnt > 0 ? 1000.0 * stage2_s / Q_cnt : 0.0) << "\n"
           << "}\n";
        jf.flush();
        if (!jf) {
            std::cerr << "ERROR: failed to write --timing-json '" << timing_json_path << "'\n";
            return 1;
        }
    }
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && std::string(argv[1]) == "--has-tmalign") {
        return zerop_print_has_tmalign();
    }
    if (argc >= 2 && std::string(argv[1]) == "--has-rescore3d") {
        return zerop_print_has_rescore3d();
    }
    if (argc >= 2 && std::string(argv[1]) == "--has-vnni256") {
        std::cout << (cpu_supports_vnni256() ? 1 : 0) << "\n";
        return 0;
    }
    if (argc >= 2 && std::string(argv[1]) == "--self-test") {
        return run_self_test();
    }
    if (argc >= 2 && std::string(argv[1]) == "createdb") {
        return run_createdb(argc, argv);
    }
    try {
        if (argc >= 2 && std::string(argv[1]) == "compressca") return run_compressca(argc, argv);
        if (argc >= 2 && std::string(argv[1]) == "search") return run_search(argc, argv);
        if (argc >= 2 && std::string(argv[1]) == "builddiag") return run_builddiag(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << '\n';
        return 1;
    }
    std::cerr << "Usage:\n"
              << "  sw_fast_0p_mmap_bdw --self-test\n"
              << "  sw_fast_0p_mmap_bdw createdb <coords_bin> <feat_bin> <tier0_f32_bin|none> <out_db_prefix> [--no-tier0] [--pad-names all.txt]\n"
              << "  sw_fast_0p_mmap_bdw compressca <db_prefix> [out_ca_path] [--scale 1000] [--verify]\n"
              << "  sw_fast_0p_mmap_bdw builddiag <db_prefix> [index_path] [options]\n"
              << "  sw_fast_0p_mmap_bdw search <query_db_or_qlist> <target_db_prefix> <out_hits.tsv> [options]\n";
    return 1;
}
