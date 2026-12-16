// sw_fast_0p_gpu: standalone CUDA 0PDBv4 Stage-1/Stage-2 search engine.
// License: MIT (see LICENSE and THIRD_PARTY_LICENSES.md). Strictly enforces csls = 0.0 and
// zero-parameter 0p scoring.
// Provenance: the Stage-3 TM_ms score (zerop_tm_ms.h) is an independent clean-room implementation
// of Horn (1987) quaternion superposition with TM-weighted refits (Zhang & Skolnick 2004 d0); it
// contains no TM-align or Foldseek code. The optional legacy score (--rescore3d-legacy) uses a
// TM-align-derived GPU search (tm_search_warp); it is compiled only with -DZEROP_WITH_TMALIGN=ON,
// so default builds are pure MIT and reject --rescore3d-legacy. Composition bias (build_stock_submat / comp_bias_int8)
// follows MMseqs2's MIT-licensed composition-bias formulation, and the BLOSUM62 table matches the
// one shipped with MMseqs2 (MIT); see THIRD_PARTY_LICENSES.md.
//
// Build: cmake -S . -B build -DZEROP_WITH_CUDA=ON && cmake --build build --target sw_fast_0p_gpu

#include <cuda_runtime.h>

#include "zerop_tm_ms.h"
#include <cuda_fp16.h>
#include <cublas_v2.h>
#if __has_include(<cub/cub.cuh>)
#include <cub/cub.cuh>
#elif __has_include(<cccl/cub/cub.cuh>)
#include <cccl/cub/cub.cuh>
#else
#error "CUB header (<cub/cub.cuh> or <cccl/cub/cub.cuh>) not found in CUDA include path"
#endif

#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include "zerop_ca_d16.h"
#include "zerop_diag_index.h"
#include "zerop_feat55.h"
#include "zerop_feat55_cuda.cuh"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cfloat>
#include <cstddef>
#include <chrono>
#include <climits>
#include <clocale>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>
#include <thread>
#include <type_traits>
#include <atomic>
#include <dirent.h>
#include <mutex>

static const float B62[20][20] = {
// BLOSUM62, row/column order ARNDCQEGHILKMFPSTWYV.
{ 4,-1,-2,-2, 0,-1,-1, 0,-2,-1,-1,-1,-1,-2,-1, 1, 0,-3,-2, 0},
{-1, 5, 0,-2,-3, 1, 0,-2, 0,-3,-2, 2,-1,-3,-2,-1,-1,-3,-2,-3},
{-2, 0, 6, 1,-3, 0, 0, 0, 1,-3,-3, 0,-2,-3,-2, 1, 0,-4,-2,-3},
{-2,-2, 1, 6,-3, 0, 2,-1,-1,-3,-4,-1,-3,-3,-1, 0,-1,-4,-3,-3},
{ 0,-3,-3,-3, 9,-3,-4,-3,-3,-1,-1,-3,-1,-2,-3,-1,-1,-2,-2,-1},
{-1, 1, 0, 0,-3, 5, 2,-2, 0,-3,-2, 1, 0,-3,-1, 0,-1,-2,-1,-2},
{-1, 0, 0, 2,-4, 2, 5,-2, 0,-3,-3, 1,-2,-3,-1, 0,-1,-3,-2,-2},
{ 0,-2, 0,-1,-3,-2,-2, 6,-2,-4,-4,-2,-3,-3,-2, 0,-2,-2,-3,-3},
{-2, 0, 1,-1,-3, 0, 0,-2, 8,-3,-3,-1,-2,-1,-2,-1,-2,-2, 2,-3},
{-1,-3,-3,-3,-1,-3,-3,-4,-3, 4, 2,-3, 1, 0,-3,-2,-1,-3,-1, 3},
{-1,-2,-3,-4,-1,-2,-3,-4,-3, 2, 4,-2, 2, 0,-3,-2,-1,-2,-1, 1},
{-1, 2, 0,-1,-3, 1, 1,-2,-1,-3,-2, 5,-1,-3,-1, 0,-1,-3,-2,-2},
{-1,-1,-2,-3,-1, 0,-2,-3,-2, 1, 2,-1, 5, 0,-2,-1,-1,-1,-1, 1},
{-2,-3,-3,-3,-2,-3,-3,-3,-1, 0, 0,-3, 0, 6,-4,-2,-2, 1, 3,-1},
{-1,-2,-2,-1,-3,-1,-1,-2,-2,-3,-3,-1,-2,-4, 7,-1,-1,-4,-3,-2},
{ 1,-1, 1, 0,-1, 0, 0, 0,-1,-2,-2, 0,-1,-2,-1, 4, 1,-3,-2,-2},
{ 0,-1, 0,-1,-1,-1,-1,-2,-2,-1,-1,-1,-1,-2,-1, 1, 5,-2,-2, 0},
{-3,-3,-4,-4,-2,-2,-3,-2,-2,-3,-2,-3,-1, 1,-4,-3,-2,11, 2,-3},
{-2,-2,-2,-3,-2,-1,-2,-3, 2,-1,-1,-2,-1, 3,-3,-2,-2, 2, 7,-1},
{ 0,-3,-3,-3,-1,-2,-2,-3,-3, 3, 1,-2, 1,-1,-2,-2, 0,-3,-1, 4}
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
static constexpr int     Q_INT8_MAX =  90;
static constexpr int     WARPS_PER_CTA = 4;
static constexpr int     TARGET_RING_STRIDE = 33;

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

struct HashSlot {
    uint32_t hash;
    uint32_t dom_id;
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
    void evict_range(size_t off, size_t len) const {
        if (fd < 0 || !data || len == 0 || off >= size) return;
        size_t end = std::min(size, off + len);
        long ps = ::sysconf(_SC_PAGESIZE);
        size_t page = (ps > 0) ? (size_t)ps : 4096u;
        size_t a_off = off & ~(page - 1u);
        size_t a_end = (end == size) ? size : (end & ~(page - 1u));
        if (a_end > a_off) {
            (void)::madvise((void*)(data + a_off), a_end - a_off, MADV_DONTNEED);
            (void)::posix_fadvise(fd, (off_t)a_off, (off_t)(a_end - a_off), POSIX_FADV_DONTNEED);
        }
    }
    void evict_all() const {
        if (fd < 0 || !data || size == 0) return;
        (void)::madvise((void*)data, size, MADV_DONTNEED);
        (void)::posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
};

static inline bool checked_add(size_t a, size_t b, size_t& out) {
    out = a + b;
    return out >= a;
}
static inline bool checked_mul(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}
static inline uint32_t fnv1a_32(const char* s, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h ? h : 1u;
}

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

    const float* get_ca_ptr(uint32_t id, std::vector<float>& scratch) const {
        const auto& dom = doms[id];
        if (!ca_is_d16) return ca_soa + dom.res_off * 3;
        scratch.resize(size_t(dom.L) * 3);
        decode_ca(id, scratch.data());
        return scratch.data();
    }

    void decode_ca(uint32_t dom_id, float* out_soa) const {
        const DomRec& dr = doms[dom_id];
        if (dr.L == 0) return;
        if (ca_is_d16) {
            if (!ca_d16_decode_soa(ca_d16, dom_id, dr.res_off, dr.L, out_soa)) {
                throw std::runtime_error("corrupt 0PCAD16 coordinates");
            }
        } else {
            std::memcpy(out_soa, ca_soa + (size_t)dr.res_off * 3u, (size_t)dr.L * 3u * sizeof(float));
        }
    }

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

    bool open_confidence(const std::string& prefix) {
        conf_u8 = nullptr;
        const std::string path = prefix + ".conf_u8";
        if (!f_conf.open_map(path, false)) {
            struct stat st;
            if (::stat(path.c_str(), &st) != 0 && errno == ENOENT) return true;
            std::cerr << "ERROR: cannot map " << path << "\n";
            return false;
        }
        if (f_conf.size != hdr->total_res) {
            std::cerr << "ERROR: " << path << " must contain one byte per residue\n";
            return false;
        }
        if (f_conf.size && std::any_of(f_conf.data, f_conf.data + f_conf.size,
                                       [](uint8_t p) { return p != 255; }))
            conf_u8 = f_conf.data;
        else
            f_conf.close_map();
        return true;
    }

    std::string ca_path_opened;

    std::array<MmapFile*, 8> files() {
        return {&f_meta, &f_tier0, &f_feat, &f_rscale, &f_aa, &f_ca, &f_conf, &f_seg};
    }

    // State needed to re-map a validated DB after close_all() without
    // re-running the per-domain validation scan in open().
    struct ReopenInfo {
        std::string prefix, ca_path;
        DbHeader hdr{};
        std::array<size_t, 8> size{};
        std::array<bool, 8> mapped{};
        std::array<DiagFileStamp, 8> stamp{};  // device, inode, size, mtime, ctime at startup
        bool ca_is_d16 = false, compact_features = false;
        CaD16View ca_d16{};
    };

    ReopenInfo reopen_info(const std::string& prefix) {
        if (!hdr) throw std::runtime_error("DB is not open");
        ReopenInfo r;
        r.prefix = prefix;
        r.ca_path = ca_path_opened;
        r.hdr = *hdr;
        auto fs = files();
        for (size_t i = 0; i < fs.size(); i++) {
            r.mapped[i] = fs[i]->fd >= 0;
            r.size[i] = fs[i]->size;
            if (r.mapped[i]) r.stamp[i] = diag_file_stamp(*fs[i]);
        }
        r.ca_is_d16 = ca_is_d16;
        r.compact_features = compact_features;
        r.ca_d16 = ca_d16;
        return r;
    }

    // Unmaps every sidecar and closes its descriptor. evict drops the cached
    // pages first so the host page cache does not keep the DB resident.
    void close_all(bool evict) {
        for (MmapFile* f : files()) {
            if (evict) f->evict_all();
            f->close_map();
        }
        hdr = nullptr; doms = nullptr; htab = nullptr; names_base = nullptr;
        tier0_fp16 = nullptr; feat_u8 = nullptr; rscale_f32 = nullptr; aa_code = nullptr;
        ca_soa = nullptr; ca_is_d16 = false; ca_d16 = CaD16View{};
        conf_u8 = nullptr; segment_ids = nullptr; compact_features = false;
    }

    // Re-maps the files recorded by reopen_info(). Checks the exact file
    // sizes, the file stamps (device, inode, size, mtime, ctime: a same-size
    // in-place rewrite or replacement is rejected, since GPU-resident data was
    // built from the original contents) and the 64-byte .meta header, then
    // rebinds the pointers. Throws and leaves the DB closed on any mismatch.
    void reopen_fast(const ReopenInfo& r) {
        static const char* suffix[] = {
            ".meta", ".tier0_fp16", ".feat_u8", ".rscale_f32", ".aa", "", ".conf_u8", ".seg_i32"
        };
        auto fs = files();
        try {
            for (size_t i = 0; i < fs.size(); i++) {
                if (!r.mapped[i]) continue;
                const std::string path = i == 5 ? r.ca_path : r.prefix + suffix[i];
                if (!fs[i]->open_map(path)) throw std::runtime_error("cannot reopen " + path);
                if (fs[i]->size != r.size[i])
                    throw std::runtime_error("size of " + path + " changed since startup (" +
                                             std::to_string(r.size[i]) + " -> " + std::to_string(fs[i]->size) + " bytes)");
                const DiagFileStamp now = diag_file_stamp(*fs[i]), &was = r.stamp[i];
                if (now.dev != was.dev || now.ino != was.ino || now.size != was.size ||
                    now.mtime_sec != was.mtime_sec || now.mtime_ns != was.mtime_ns ||
                    now.ctime_sec != was.ctime_sec || now.ctime_ns != was.ctime_ns)
                    throw std::runtime_error(path + " was modified or replaced since startup; restart the daemon "
                                             "to serve the new DB contents");
            }
            if (!r.mapped[0] || f_meta.size < sizeof(DbHeader) ||
                std::memcmp(f_meta.data, &r.hdr, sizeof(DbHeader)) != 0)
                throw std::runtime_error("header of " + r.prefix + ".meta changed since startup");
            if (r.mapped[5] && r.ca_is_d16 && !ca_d16_has_magic(f_ca.data, f_ca.size))
                throw std::runtime_error("invalid 0PCAD16 magic in " + r.ca_path);
        } catch (...) {
            close_all(false);
            throw;
        }
        hdr = (const DbHeader*)f_meta.data;
        const size_t off_htab = sizeof(DbHeader) + (size_t)hdr->n_doms * sizeof(DomRec);
        doms = (const DomRec*)(f_meta.data + sizeof(DbHeader));
        htab = (const HashSlot*)(f_meta.data + off_htab);
        names_base = (const char*)(f_meta.data + off_htab + (size_t)hdr->hash_cap * sizeof(HashSlot));
        if (r.mapped[1]) tier0_fp16 = (const uint16_t*)f_tier0.data;
        if (r.mapped[2]) feat_u8 = f_feat.data;
        if (r.mapped[3]) rscale_f32 = (const float*)f_rscale.data;
        if (r.mapped[4]) aa_code = f_aa.data;
        if (r.mapped[6]) conf_u8 = f_conf.data;
        if (r.mapped[7]) segment_ids = reinterpret_cast<const int32_t*>(f_seg.data);
        compact_features = r.compact_features;
        ca_path_opened = r.ca_path;
        if (r.mapped[5]) {
            ca_is_d16 = r.ca_is_d16;
            if (ca_is_d16) {
                ca_d16 = r.ca_d16;
                ca_d16.anchors = (const float*)(f_ca.data + ca_d16.anchors_off);
                ca_d16.deltas = (const int16_t*)(f_ca.data + ca_d16.deltas_off);
                ca_d16.jumps = (const CaD16Jump*)(f_ca.data + ca_d16.jumps_off);
                ca_d16.segment_breaks = ca_d16.segment_off ? f_ca.data + ca_d16.segment_off : nullptr;
            } else {
                ca_soa = (const float*)f_ca.data;
            }
        }
    }

    bool open(const std::string& prefix, bool need_tier0, bool need_ca, bool need_residues=true) {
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
        if (hdr->dim != 55) {
            std::cerr << "ERROR: unsupported feature dim " << hdr->dim << " (GPU engine requires D=55)\n";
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
        size_t off_doms = sizeof(DbHeader), off_htab = 0, off_names = 0, x = 0;
        if (!checked_mul((size_t)hdr->n_doms, sizeof(DomRec), x) || !checked_add(off_doms, x, off_htab) ||
            !checked_mul((size_t)hdr->hash_cap, sizeof(HashSlot), x) || !checked_add(off_htab, x, off_names)) {
            std::cerr << "ERROR: .meta extent overflow in " << prefix << ".meta\n";
            return false;
        }
        if (off_names > f_meta.size || (size_t)hdr->names_bytes > f_meta.size - off_names) {
            std::cerr << "ERROR: truncated .meta file: " << prefix << ".meta\n";
            return false;
        }
        doms       = (const DomRec*)(f_meta.data + off_doms);
        htab       = (const HashSlot*)(f_meta.data + off_htab);
        names_base = (const char*)(f_meta.data + off_names);
        uint64_t prev_end = 0;
        bool has_pos = false;
        for (uint32_t i = 0; i < hdr->n_doms; i++) {
            const DomRec& d = doms[i];
            if ((uint64_t)d.name_off + d.name_len > hdr->names_bytes) {
                std::cerr << "ERROR: name span outside .meta names blob (domain " << i << ")\n";
                return false;
            }
            if (d.L > hdr->max_L) {
                std::cerr << "ERROR: record length exceeds header max_L (domain " << i << ")\n";
                return false;
            }
            if (d.L > 0) {
                if (d.res_off > hdr->total_res || (uint64_t)d.L > hdr->total_res - d.res_off) {
                    std::cerr << "ERROR: residue span outside sidecars (domain " << i << ")\n";
                    return false;
                }
                if (has_pos && d.res_off < prev_end) {
                    std::cerr << "ERROR: overlapping or non-monotonic residue spans in " << prefix << ".meta (domain " << i << ")\n";
                    return false;
                }
                prev_end = d.res_off + (uint64_t)d.L;
                has_pos = true;
            }
        }
        for (uint32_t slot = 0; slot < hdr->hash_cap; slot++) {
            uint32_t id = htab[slot].dom_id;
            if (id != 0xFFFFFFFFu && id >= hdr->n_doms) {
                std::cerr << "ERROR: hash slot references out-of-range domain in " << prefix << ".meta\n";
                return false;
            }
        }
        if (need_tier0) {
            if (!f_tier0.open_map(prefix + ".tier0_fp16")) return false;
            size_t need = 0;
            if (!checked_mul((size_t)hdr->n_doms, (size_t)hdr->tier0_dim, need) ||
                !checked_mul(need, sizeof(uint16_t), need) || f_tier0.size < need) {
                std::cerr << "ERROR: truncated .tier0_fp16\n"; return false;
            }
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
            size_t feat_need = 0, rs_need = 0;
            if (!checked_mul((size_t)hdr->total_res, (size_t)hdr->dim, feat_need) ||
                !checked_mul((size_t)hdr->total_res, sizeof(float), rs_need) ||
                f_aa.size < (size_t)hdr->total_res) {
                std::cerr << "ERROR: truncated DB sidecar file for " << prefix << "\n";
                return false;
            }
            aa_code = f_aa.data;
            if (feat_present) {
                if (f_feat.size < feat_need || f_rscale.size < rs_need) {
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
        if (need_ca || compact_features) {
            std::string ca_path = prefix + ".ca_d16";
            bool opened_d16_ext = f_ca.open_map(ca_path, false);
            if (!opened_d16_ext) {
                ca_path = prefix + ".ca";
                if (!f_ca.open_map(ca_path, true)) return false;
            }
            ca_path_opened = ca_path;
            if (opened_d16_ext || ca_d16_has_magic(f_ca.data, f_ca.size)) {
                const uint32_t doms_crc = ca_d16_crc32(doms, size_t(hdr->n_doms) * sizeof(DomRec));
                if (!ca_d16_open_view(f_ca.data, f_ca.size, hdr->n_doms, hdr->total_res, doms_crc, ca_path, ca_d16))
                    return false;
                ca_is_d16 = true;
            } else {
                size_t need = 0;
                if (!checked_mul((size_t)hdr->total_res, 3u * sizeof(float), need) || f_ca.size < need) {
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
    inline const char* dom_name(uint32_t id) const { return names_base + doms[id].name_off; }
    int find_name(const char* s, size_t len) const {
        uint32_t h = fnv1a_32(s, len);
        uint32_t mask = hdr->hash_cap - 1;
        uint32_t slot = h & mask;
        for (uint32_t probe = 0; probe < hdr->hash_cap; probe++) {
            uint32_t id = htab[slot].dom_id;
            if (id == 0xFFFFFFFFu) return -1;
            if (htab[slot].hash == h && doms[id].name_len == len &&
                std::memcmp(names_base + doms[id].name_off, s, len) == 0) return (int)id;
            slot = (slot + 1) & mask;
        }
        return -1;
    }
};

struct alignas(64) PackedResidue {
    int8_t feat[56];
    float rscale;
    uint8_t aa;
    uint8_t conf;
    uint8_t pad[2];
};
static_assert(sizeof(PackedResidue) == 64, "PackedResidue must be 64 bytes");
static_assert(offsetof(PackedResidue, rscale) == offsetof(zerop_feat55_gpu::PackedOut, rscale) &&
              offsetof(PackedResidue, aa) == offsetof(zerop_feat55_gpu::PackedOut, aa) &&
              offsetof(PackedResidue, conf) == offsetof(zerop_feat55_gpu::PackedOut, conf),
              "device featurizer output must match PackedResidue");

struct alignas(8) QProf {
    float rscale;
    float qscl;
    float bf;
    float br_aligned;
    int16_t delta;
    uint8_t aa;
    uint8_t pad[5];
};
static_assert(sizeof(QProf) == 24, "QProf must be 24 bytes");

struct GpuJob {
    uint32_t tid;
    uint32_t qslot;
    uint32_t admission;
    uint32_t qL;
    uint32_t tL;
    uint32_t block;
    uint32_t pad0;
    uint32_t pad1;
    uint64_t q_res_off;
    uint64_t t_res_off;
};
static_assert(sizeof(GpuJob) == 48, "GpuJob must be 48 bytes");

struct SWResult {
    float fwd;
    float rev;
    float score;
    uint32_t flags;
    int32_t fwd_i16;
    int32_t rev_i16;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(SWResult) == 32, "SWResult unexpected size");

struct MemTracker {
    uint64_t current = 0;
    uint64_t peak = 0;
    uint64_t h2d = 0;
};
static void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
}
#define CUDA_CHECK(x) cuda_check((x), #x)
struct DevBuf {
    void* p = nullptr;
    size_t bytes = 0;
    MemTracker* tr = nullptr;
    DevBuf() = default;
    explicit DevBuf(MemTracker* t) : tr(t) {}
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : p(o.p), bytes(o.bytes), tr(o.tr) { o.p = nullptr; o.bytes = 0; o.tr = nullptr; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) { reset(0); p = o.p; bytes = o.bytes; tr = o.tr; o.p = nullptr; o.bytes = 0; o.tr = nullptr; }
        return *this;
    }
    ~DevBuf() { reset(0); }
    void reset(size_t nbytes) {
        if (p) { cudaFree(p); if (tr) tr->current -= bytes; p = nullptr; }
        bytes = 0;
        if (nbytes) {
            cudaError_t err = cudaMalloc(&p, nbytes);
            if (err != cudaSuccess) throw std::runtime_error(std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
            bytes = nbytes;
            if (tr) { tr->current += bytes; tr->peak = std::max(tr->peak, tr->current); }
        }
    }
    template<typename T> T* as() { return reinterpret_cast<T*>(p); }
    template<typename T> const T* as() const { return reinterpret_cast<const T*>(p); }
};
static void memcpy_h2d(void* dst, const void* src, size_t bytes, MemTracker* tr) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyHostToDevice));
    if (tr) tr->h2d += bytes;
}
static void memcpy_d2h(void* dst, const void* src, size_t bytes) {
    CUDA_CHECK(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToHost));
}
struct PinnedBuf {
    void* p = nullptr;
    size_t bytes = 0;
    PinnedBuf() = default;
    PinnedBuf(const PinnedBuf&) = delete;
    PinnedBuf& operator=(const PinnedBuf&) = delete;
    ~PinnedBuf() { reset(0); }
    void reset(size_t nbytes) {
        if (p) { cudaFreeHost(p); p = nullptr; }
        bytes = 0;
        if (nbytes) {
            cudaError_t err = cudaHostAlloc(&p, nbytes, cudaHostAllocDefault);
            if (err != cudaSuccess) throw std::runtime_error(std::string("cudaHostAlloc failed: ") + cudaGetErrorString(err));
            bytes = nbytes;
        }
    }
    template<typename T> T* as() { return reinterpret_cast<T*>(p); }
    template<typename T> const T* as() const { return reinterpret_cast<const T*>(p); }
};
static inline bool parse_int_strict(const std::string& val, int& out) {
    try { size_t idx = 0; out = std::stoi(val, &idx); return idx == val.size(); }
    catch (const std::exception&) { return false; }
}
static inline bool parse_i64_strict(const std::string& val, int64_t& out) {
    try { size_t idx = 0; out = std::stoll(val, &idx); return idx == val.size(); }
    catch (const std::exception&) { return false; }
}
static inline bool parse_float_strict(const std::string& val, float& out) {
    try { size_t idx = 0; out = std::stof(val, &idx); return idx == val.size(); }
    catch (const std::exception&) { return false; }
}
static void pack_domain(const MmapDB& db, uint32_t id, zerop_feat55::RowBuffer& scratch, PackedResidue* out) {
    const auto& dom = db.doms[id];
    const auto rows = scratch.get(db, id);
    const int dim = db.hdr->dim;
    for (int r = 0; r < dom.L; ++r) {
        const uint64_t g = dom.res_off + r;
        const uint8_t* src = rows.features + size_t(r) * dim;
        PackedResidue& d = out[r];
        for (int k = 0; k < dim; ++k) d.feat[k] = int8_t(int(src[k]) - Q_INT8_MAX);
        for (int k = dim; k < 56; ++k) d.feat[k] = 0;
        d.rscale = rows.scales[r];
        d.aa = db.aa_code[g];
        d.conf = db.conf_u8 ? db.conf_u8[g] : 255;
        d.pad[0] = d.pad[1] = 0;
    }
}

__global__ void pack_raw_residues_kernel(const uint8_t* __restrict feat,
                                         const float* __restrict rscale,
                                         const uint8_t* __restrict aa,
                                         const uint8_t* __restrict conf,
                                         int D, uint64_t n,
                                         PackedResidue* __restrict out) {
    uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const uint8_t* src = feat + idx * (uint64_t)D;
    PackedResidue* dst = out + idx;
    uint32_t* words = reinterpret_cast<uint32_t*>(dst->feat);
    #pragma unroll
    for (int w = 0; w < 14; w++) {
        uint32_t v = 0;
        #pragma unroll
        for (int b = 0; b < 4; b++) {
            int k = w * 4 + b;
            uint32_t x = 0;
            if (k < D) x = (uint32_t)((int)src[k] - Q_INT8_MAX) & 0xffu;
            v |= x << (8 * b);
        }
        words[w] = v;
    }
    dst->rscale = rscale[idx];
    dst->aa = aa[idx];
    dst->conf = conf ? conf[idx] : 255;
    dst->pad[0] = dst->pad[1] = 0;
}

__device__ inline float h16_as_float(uint16_t x) { return __half2float(__ushort_as_half(x)); }
__global__ void exact_stage1_dot_kernel(const uint16_t* __restrict target,
                                        const uint16_t* __restrict query,
                                        float* __restrict out,
                                        int tile_n, int batch_q, int ldc, int D0) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tile_n * batch_q) return;
    int qi = idx / tile_n;
    int t = idx - qi * tile_n;
    const uint16_t* qp = query + (size_t)qi * D0;
    const uint16_t* tp = target + (size_t)t * D0;
    float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f,a4=0.0f,a5=0.0f,a6=0.0f,a7=0.0f;
    for (int k = 0; k < D0; k += 8) {
        a0 = __fmaf_rn(h16_as_float(qp[k+0]), h16_as_float(tp[k+0]), a0);
        a1 = __fmaf_rn(h16_as_float(qp[k+1]), h16_as_float(tp[k+1]), a1);
        a2 = __fmaf_rn(h16_as_float(qp[k+2]), h16_as_float(tp[k+2]), a2);
        a3 = __fmaf_rn(h16_as_float(qp[k+3]), h16_as_float(tp[k+3]), a3);
        a4 = __fmaf_rn(h16_as_float(qp[k+4]), h16_as_float(tp[k+4]), a4);
        a5 = __fmaf_rn(h16_as_float(qp[k+5]), h16_as_float(tp[k+5]), a5);
        a6 = __fmaf_rn(h16_as_float(qp[k+6]), h16_as_float(tp[k+6]), a6);
        a7 = __fmaf_rn(h16_as_float(qp[k+7]), h16_as_float(tp[k+7]), a7);
    }
    float p0=__fadd_rn(a0,a4), p1=__fadd_rn(a1,a5), p2=__fadd_rn(a2,a6), p3=__fadd_rn(a3,a7);
    out[(size_t)qi * ldc + t] = __fadd_rn(__fadd_rn(p0,p1),__fadd_rn(p2,p3));
}
__device__ inline uint64_t stage1_key(float x, uint32_t tid) {
    uint32_t bits = __float_as_uint(x);
    if (bits == 0x80000000u) bits = 0u;
    uint32_t ascending = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    return ((uint64_t)(~ascending) << 32) | (uint64_t)tid;
}
static inline float decode_stage1_key_score(uint64_t key) {
    uint32_t ascending = ~(uint32_t)(key >> 32);
    uint32_t bits = (ascending & 0x80000000u) ? (ascending & 0x7FFFFFFFu) : (~ascending);
    float x = 0.0f;
    std::memcpy(&x, &bits, sizeof(float));
    return x;
}
__global__ void make_stage1_keys_kernel(const float* __restrict scores,
                                        const uint32_t* __restrict target_len,
                                        const int* __restrict self_ids,
                                        uint64_t* __restrict keys,
                                        uint32_t* __restrict vals,
                                        int tile_n, int batch_q, int ldc, uint32_t target0) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= tile_n * batch_q) return;
    int qi = idx / tile_n;
    int local_t = idx - qi * tile_n;
    uint32_t tid = target0 + (uint32_t)local_t;
    float s = scores[(size_t)qi * ldc + local_t];
    bool valid = target_len[tid] > 0 && (int)tid != self_ids[qi] && isfinite(s);
    keys[idx] = valid ? stage1_key(s, tid) : UINT64_MAX;
    vals[idx] = tid;
}
// Merge FP64 population moments without subtracting two nearly equal raw sums
// of squares. A second score pass keeps device memory bounded by one tile.
struct DiagRowMoments {
    double n, mean, m2;
};
__device__ static DiagRowMoments diag_join_moments(DiagRowMoments a, DiagRowMoments b) {
    if(b.n==0)return a;
    if(a.n==0)return b;
    const double n=a.n+b.n, delta=b.mean-a.mean, ratio=b.n/n;
    return {n,a.mean+delta*ratio,a.m2+b.m2+delta*delta*a.n*ratio};
}
__global__ void diag_znorm_accumulate(const float* scores,const uint32_t* lengths,const int* self,
                                     uint32_t start,int n,int stride,DiagRowMoments* moments) {
    constexpr int threads=256;
    __shared__ DiagRowMoments tree[threads];
    const int q=blockIdx.x,lane=threadIdx.x;
    DiagRowMoments row{};
    for(int t=lane;t<n;t+=threads){
        float score=scores[(size_t)q*stride+t];
        uint32_t tid=start+t;
        if((int)tid!=self[q]&&lengths[tid]&&isfinite(score)){
            const double delta=double(score)-row.mean;
            row.mean+=delta/(++row.n);
            row.m2+=delta*(double(score)-row.mean);
        }
    }
    tree[lane]=row;
    __syncthreads();
    for(int width=threads/2;width>0;width/=2){
        if(lane<width)tree[lane]=diag_join_moments(tree[lane],tree[lane+width]);
        __syncthreads();
    }
    if(lane==0)moments[q]=diag_join_moments(moments[q],tree[0]);
}
__global__ void diag_znorm_apply(float* scores,const uint32_t* lengths,uint32_t start,
                                int n,int stride,const DiagRowMoments* moments) {
    const int q=blockIdx.y;
    const auto row=moments[q];
    const double sd=row.n?fmax(1e-6,sqrt(fmax(0.0,row.m2/row.n))):1.0;
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t<n&&lengths[start+t]){
        float& score=scores[(size_t)q*stride+t];
        if(isfinite(score))score=row.n?float((double(score)-row.mean)/sd):0.0f;
    }
}

__global__ void merge_topk_kernel(const uint64_t* __restrict cur_keys,
                                  const uint32_t* __restrict cur_vals,
                                  const uint64_t* __restrict tile_keys,
                                  const uint32_t* __restrict tile_vals,
                                  uint64_t* __restrict out_keys,
                                  uint32_t* __restrict out_vals,
                                  int* __restrict counts,
                                  int batch_q, int tile_n, int K) {
    int qi = blockIdx.x;
    if (qi >= batch_q) return;
    const uint64_t* ak = cur_keys + (size_t)qi * K;
    const uint32_t* av = cur_vals + (size_t)qi * K;
    const uint64_t* bk = tile_keys + (size_t)qi * tile_n;
    const uint32_t* bv = tile_vals + (size_t)qi * tile_n;
    uint64_t* ok = out_keys + (size_t)qi * K;
    uint32_t* ov = out_vals + (size_t)qi * K;
    __shared__ int sh_na, sh_nb, sh_nout;
    if (threadIdx.x == 0) {
        int lo = 0, hi = tile_n;
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            if (bk[mid] == UINT64_MAX) hi = mid;
            else lo = mid + 1;
        }
        int na = counts[qi];
        na = na < 0 ? 0 : (na > K ? K : na);
        sh_na = na;
        sh_nb = lo;
        sh_nout = min(K, na + lo);
        counts[qi] = sh_nout;
    }
    __syncthreads();
    const int na = sh_na, nb = sh_nb, nout = sh_nout;
    for (int pos = threadIdx.x; pos < nout; pos += blockDim.x) {
        int lo = max(0, pos - nb), hi = min(pos, na);
        int ia = lo;
        while (lo <= hi) {
            ia = (lo + hi) >> 1;
            int ib = pos - ia;
            bool need_more_a = (ia < na && ib > 0 && ak[ia] < bk[ib - 1]);
            bool need_less_a = (ib < nb && ia > 0 && bk[ib] < ak[ia - 1]);
            if (need_more_a) lo = ia + 1;
            else if (need_less_a) hi = ia - 1;
            else break;
        }
        int ib = pos - ia;
        uint64_t ka = (ia < na) ? ak[ia] : UINT64_MAX;
        uint64_t kb = (ib < nb) ? bk[ib] : UINT64_MAX;
        if (ka <= kb) { ok[pos] = ka; ov[pos] = av[ia]; }
        else          { ok[pos] = kb; ov[pos] = bv[ib]; }
    }
}

__device__ inline int satadd16i(int a, int b) {
    int x = a + b;
    return x > 32767 ? 32767 : (x < -32768 ? -32768 : x);
}
__device__ inline int satsub16i(int a, int b) {
    int x = a - b;
    return x > 32767 ? 32767 : (x < -32768 ? -32768 : x);
}
__device__ inline int rn16i(float x) {
    int v = __float2int_rn(x);
    return v > 32767 ? 32767 : (v < -32768 ? -32768 : v);
}
__device__ inline int warp_max_i(int x) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { int y = __shfl_xor_sync(0xffffffffu,x,o); x = x > y ? x : y; }
    return x;
}
__device__ inline float warp_max_f(float x) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { float y = __shfl_xor_sync(0xffffffffu,x,o); x = x > y ? x : y; }
    return x;
}
__device__ inline float sw_decode_conf(unsigned p) {
    return __fdiv_rn((float)p,255.0f);
}

template<bool Weighted = false>
__device__ inline void load_target_tick(const PackedResidue* __restrict tpack,
                                        size_t target_local_res0, int lt, int d, bool reverse_target,
                                        uint32_t sh_tw[WARPS_PER_CTA][14][TARGET_RING_STRIDE],
                                        float sh_trs[WARPS_PER_CTA][32],
                                        uint32_t sh_taa[WARPS_PER_CTA][32], int wid, float* conf=nullptr) {
    int lane = threadIdx.x;
    if (d < lt && lane < 16) {
        int xsrc = reverse_target ? (lt - 1 - d) : d;
        const uint32_t* src = (const uint32_t*)((const char*)tpack + (target_local_res0 + (size_t)xsrc) * 64u);
        uint32_t v = src[lane];
        int slot = d & 31;
        if (lane < 14) sh_tw[wid][lane][slot] = v;
        else if (lane == 14) sh_trs[wid][slot] = __uint_as_float(v);
        else {
            sh_taa[wid][slot] = v & 0xffu;
            if constexpr (Weighted) conf[slot] = sw_decode_conf((v >> 8) & 0xffu);
        }
    }
}

template<bool Weighted = false>
__device__ inline void load_target_tick_f32(const PackedResidue* __restrict tpack,
                                             size_t target_local_res0, int lt, int d,
                                             float sh_tf[WARPS_PER_CTA][55][32],
                                             uint32_t sh_taa[WARPS_PER_CTA][32], int wid, float* conf=nullptr) {
    int lane = threadIdx.x;
    if (d < lt) {
        const uint32_t* src = (const uint32_t*)((const char*)tpack + (target_local_res0 + (size_t)d) * 64u);
        float trs = __uint_as_float(src[14]);
        int slot = d & 31;
        for (int k = lane; k < 55; k += 32) {
            uint32_t w = src[k >> 2];
            uint32_t xb = (w >> ((k & 3) * 8)) & 0xffu;
            int sb = xb >= 128u ? (int)xb - 256 : (int)xb;
            sh_tf[wid][k][slot] = __fmul_rn((float)sb, trs);
        }
        if (lane == 0) {
            uint32_t v = src[15];
            sh_taa[wid][slot] = v & 0xffu;
            if constexpr (Weighted) conf[slot] = sw_decode_conf((v >> 8) & 0xffu);
        }
    }
}

template<bool Weighted>
__device__ int sw_i16_pass(const PackedResidue* __restrict qpack,
                           const QProf* __restrict qprof,
                           const PackedResidue* __restrict tpack,
                           size_t qres0, size_t target_local_res0,
                           int lq, int lt, bool reverse_target, bool add_delta,
                           int go, int ge, float sw_scale, float cos_shift,
                           const float aa_shared[21*21],
                           uint32_t sh_tw[WARPS_PER_CTA][14][TARGET_RING_STRIDE],
                           float sh_trs[WARPS_PER_CTA][32],
                           uint32_t sh_taa[WARPS_PER_CTA][32], int wid, float* tconf,
                           int16_t* frontH0, int16_t* frontH1,
                           int16_t* frontF0, int16_t* frontF1) {
    const int lane = threadIdx.x;
    const uint32_t mask = 0xffffffffu;
    int best = (int)SW_ZERO;
    int16_t* topH = frontH0; int16_t* botH = frontH1;
    int16_t* topF = frontF0; int16_t* botF = frontF1;
    for (int x = lane; x <= lt; x += 32) {
        frontH0[x]=SW_ZERO; frontH1[x]=SW_ZERO; frontF0[x]=SW_NEGINF; frontF1[x]=SW_NEGINF;
    }
    __syncwarp(mask);
    const int nstrip = (lq + 31) >> 5;
    for (int strip = 0; strip < nstrip; strip++) {
        int row = (strip << 5) + lane;
        bool validrow = row < lq;
        int h = min(32, lq - (strip << 5));
        uint32_t qw[14];
        const float shift = sw_scale * cos_shift;
        float qscl=0.0f, bf=0.0f, pi=1.0f, qshift=0.0f;
        int delta=0, qa=19;
        #pragma unroll
        for (int k=0;k<14;k++) qw[k]=0;
        if (validrow) {
            const uint32_t* qsrc=(const uint32_t*)((const char*)qpack+(qres0+(size_t)row)*64u);
            #pragma unroll
            for (int k=0;k<14;k++) qw[k]=qsrc[k];
            QProf qp=qprof[qres0+(size_t)row];
            qscl=qp.qscl; bf=qp.bf; delta=(int)qp.delta; qa=(int)qp.aa;
            if constexpr (Weighted) {
                pi=sw_decode_conf((qsrc[15] >> 8) & 0xffu);
                qscl=__fmul_rn(qscl,pi);
                qshift=__fmul_rn(shift,pi);
            }
        }
        int westH=(int)SW_ZERO, westE=(int)SW_NEGINF, curH=(int)SW_ZERO, curF=(int)SW_NEGINF, prevNH=(int)SW_ZERO;
        int ticks = lt + h - 1;
        for (int d=0; d<ticks; d++) {
            load_target_tick<Weighted>(tpack,target_local_res0,lt,d,reverse_target,sh_tw,sh_trs,sh_taa,wid,tconf);
            __syncwarp(mask);
            int shH=__shfl_up_sync(mask,curH,1);
            int shF=__shfl_up_sync(mask,curF,1);
            int x=d-lane;
            bool valid=validrow && x>=0 && x<lt;
            int nH=shH,nF=shF;
            if (lane==0 && valid) { nH=(int)topH[x+1]; nF=(int)topF[x+1]; }
            if (valid) {
                int xm=x&31;
                uint32_t tw[14];
                #pragma unroll
                for (int k=0;k<14;k++) tw[k]=sh_tw[wid][k][xm];
                float trs=sh_trs[wid][xm];
                int ta=(int)sh_taa[wid][xm]; ta=ta<20?ta:19;
                int dot=0;
                #pragma unroll
                for (int k=0;k<14;k++) dot=__dp4a((int)qw[k],(int)tw[k],dot);
                float aa=aa_shared[(size_t)qa*21u+(size_t)ta];
                float off=__fmul_rn(sw_scale,__fadd_rn(__fadd_rn(aa,cos_shift),bf));
                if constexpr (Weighted) {
                    // Match the CPU unary builder's rounding, including its pure-AA
                    // offset when either confidence is zero.
                    const float pj=tconf[xm];
                    trs=__fmul_rn(trs,pj);
                    off=pi==0.0f||pj==0.0f ? __fmul_rn(sw_scale,__fadd_rn(aa,bf))
                                          : __fadd_rn(off,__fmaf_rn(pj,qshift,-shift));
                }
                float uf_f=__fmaf_rn((float)dot,__fmul_rn(trs,qscl),off);
                int uf=rn16i(uf_f);
                int u=add_delta?satadd16i(uf,delta):uf;
                int E=max(satsub16i(westH,go),satsub16i(westE,ge));
                int F=max(satsub16i(nH,go),satsub16i(nF,ge));
                int hh=(int)SW_ZERO;
                int hd=satadd16i(prevNH,u);
                if(hd>hh)hh=hd; if(E>hh)hh=E; if(F>hh)hh=F;
                westH=hh; westE=E; curH=hh; curF=F; best=max(best,hh);
                if(lane==h-1){botH[x+1]=(int16_t)hh;botF[x+1]=(int16_t)F;}
            }
            prevNH=nH;
            __syncwarp(mask);
        }
        __syncwarp(mask);
        int16_t* tH=topH;topH=botH;botH=tH; int16_t* tF=topF;topF=botF;botF=tF;
    }
    return warp_max_i(best);
}

template<bool Weighted>
__global__ void sw_i16_kernel(const GpuJob* __restrict jobs,int njobs,
                              const PackedResidue* __restrict qpack,const QProf* __restrict qprof,
                              const PackedResidue* __restrict tpack,uint64_t packed_res_base,
                              int16_t* __restrict frontier,int frontier_stride,
                              const float* __restrict aa_pair,int do_rev,int go,int ge,
                              float sw_scale,float cos_shift,SWResult* __restrict results) {
    __shared__ uint32_t sh_tw[WARPS_PER_CTA][14][TARGET_RING_STRIDE];
    __shared__ float sh_trs[WARPS_PER_CTA][32];
    __shared__ uint32_t sh_taa[WARPS_PER_CTA][32];
    __shared__ float sh_aa[21*21];
    __shared__ float sh_conf[WARPS_PER_CTA][Weighted ? 32 : 1];
    int lane=threadIdx.x,wid=threadIdx.y;
    float* tconf=Weighted ? sh_conf[wid] : nullptr;
    for(int i=wid*32+lane;i<21*21;i+=WARPS_PER_CTA*32)sh_aa[i]=aa_pair[i];
    __syncthreads();
    int warp_global=blockIdx.x*WARPS_PER_CTA+wid;
    int warp_count=gridDim.x*WARPS_PER_CTA;
    int16_t* fbase=frontier+(size_t)warp_global*(size_t)frontier_stride*4u;
    for(int ji=warp_global;ji<njobs;ji+=warp_count){
        GpuJob job=jobs[ji];
        size_t target_local0=(size_t)(job.t_res_off-packed_res_base);
        int16_t* h0=fbase;int16_t* h1=h0+frontier_stride;int16_t* f0=h1+frontier_stride;int16_t* f1=f0+frontier_stride;
        int bestf=sw_i16_pass<Weighted>(qpack,qprof,tpack,(size_t)job.q_res_off,target_local0,(int)job.qL,(int)job.tL,
                              false,false,go,ge,sw_scale,cos_shift,sh_aa,sh_tw,sh_trs,sh_taa,wid,tconf,h0,h1,f0,f1);
        int bestr=(int)SW_ZERO;
        if(do_rev)bestr=sw_i16_pass<Weighted>(qpack,qprof,tpack,(size_t)job.q_res_off,target_local0,(int)job.qL,(int)job.tL,
                                    true,true,go,ge,sw_scale,cos_shift,sh_aa,sh_tw,sh_trs,sh_taa,wid,tconf,h0,h1,f0,f1);
        if(lane==0){
            SWResult r{}; r.fwd_i16=bestf;r.rev_i16=bestr;
            r.flags=(bestf>=(int)SW_SAT_LIM||bestr>=(int)SW_SAT_LIM)?1u:0u;
            results[ji]=r;
        }
    }
}


// ---- V2 fused tensor-core unary production + packed s16x2 dynamic programming ----
static constexpr int V2_ROWS = 32;
static constexpr int V2_RING_COLS = 64;
static constexpr int V2_RING_MASK = 63;
static constexpr uint32_t V2_REPLAY_FLAG = 1u;
static constexpr uint32_t V2_SUSPECT_FLAG = 2u;

struct V2WarpSmem {
    uint32_t ring[V2_ROWS][V2_RING_COLS];
    float qscale[V2_ROWS];
    float qoff[V2_ROWS][21];
    int16_t qdelta[V2_ROWS];
    float trs[2][8];
    int32_t taa[2][8];
};

__host__ __device__ inline int v2_lo16(uint32_t x) {
    uint32_t v=x&0xffffu;
    return v>=0x8000u?(int)v-65536:(int)v;
}
__host__ __device__ inline int v2_hi16(uint32_t x) {
    uint32_t v=(x>>16)&0xffffu;
    return v>=0x8000u?(int)v-65536:(int)v;
}
__host__ __device__ inline uint32_t v2_pack16(int lo,int hi) {
    return ((uint32_t)(uint16_t)lo)|(((uint32_t)(uint16_t)hi)<<16);
}
__host__ __device__ inline int v2_wrap16(int x) {
    uint32_t v=(uint32_t)x&0xffffu;
    return v>=0x8000u?(int)v-65536:(int)v;
}
__host__ __device__ inline uint32_t v2_addmax16x2_scalar(uint32_t a,uint32_t b,uint32_t c) {
    int lo=v2_wrap16(v2_lo16(a)+v2_lo16(b));
    int hi=v2_wrap16(v2_hi16(a)+v2_hi16(b));
    lo=lo>v2_lo16(c)?lo:v2_lo16(c);
    hi=hi>v2_hi16(c)?hi:v2_hi16(c);
    return v2_pack16(lo,hi);
}
__host__ __device__ inline uint32_t v2_max3_16x2_scalar(uint32_t a,uint32_t b,uint32_t c) {
    int alo=v2_lo16(a),ahi=v2_hi16(a);
    int lo=alo>v2_lo16(b)?alo:v2_lo16(b); lo=lo>v2_lo16(c)?lo:v2_lo16(c);
    int hi=ahi>v2_hi16(b)?ahi:v2_hi16(b); hi=hi>v2_hi16(c)?hi:v2_hi16(c);
    return v2_pack16(lo,hi);
}
__device__ inline uint32_t v2_addmax16x2(uint32_t a,uint32_t b,uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return __viaddmax_s16x2(a,b,c);
#else
    return v2_addmax16x2_scalar(a,b,c);
#endif
}
__device__ inline uint32_t v2_max2_16x2(uint32_t a,uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return __vmaxs2(a,b);
#else
    return v2_max3_16x2_scalar(a,b,b);
#endif
}
__device__ inline uint32_t v2_max3_16x2(uint32_t a,uint32_t b,uint32_t c) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    return __vimax3_s16x2(a,b,c);
#else
    return v2_max3_16x2_scalar(a,b,c);
#endif
}
__host__ __device__ inline uint32_t v2_classify_flags(int peak,bool wrapped,int suspect_threshold) {
    if(wrapped||peak>=(int)SW_SAT_LIM)return V2_REPLAY_FLAG;
    if(peak>=suspect_threshold)return V2_SUSPECT_FLAG;
    return 0u;
}

__device__ inline uint32_t v2_feat_word(const PackedResidue* r,int bytepos) {
    if(!r||bytepos>=56)return 0u;
    return *reinterpret_cast<const uint32_t*>(reinterpret_cast<const char*>(r)+bytepos);
}
__device__ inline int v2_feat_byte(const PackedResidue* r,int k) {
    if(!r||k>=56)return 0;
    return (int)r->feat[k];
}
__device__ inline void v2_mma_step(int& d0,int& d1,int& d2,int& d3,
                                   uint32_t a0,uint32_t a1,uint32_t a2,uint32_t a3,
                                   uint32_t b0,uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n\t"
        : "+r"(d0),"+r"(d1),"+r"(d2),"+r"(d3)
        : "r"(a0),"r"(a1),"r"(a2),"r"(a3),"r"(b0),"r"(b1));
#else
    (void)d0;(void)d1;(void)d2;(void)d3;(void)a0;(void)a1;(void)a2;(void)a3;(void)b0;(void)b1;
#endif
}

// Compute the four accumulator-mapped dots for one 16x8 row block.  The second
// K-half deliberately zeroes byte positions 56..63: those bytes are rscale/aa
// metadata in PackedResidue, not features.
__device__ inline void v2_compute_dots_stream(const PackedResidue* __restrict qpack,
                                               const PackedResidue* __restrict tpack,
                                               size_t qres0,int strip_base,int rows_in_strip,
                                               size_t target_base,int target_len,int reverse_stream,
                                               int row_block,int x0,int dot[4]) {
    const int lane=threadIdx.x;
    const int group=lane>>2;
    const int tig=lane&3;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    dot[0]=dot[1]=dot[2]=dot[3]=0;
    const int row_a=row_block*16+group;
    const int row_b=row_a+8;
    const bool vrow_a=row_a<rows_in_strip;
    const bool vrow_b=row_b<rows_in_strip;
    const PackedResidue* qa=vrow_a?(qpack+qres0+(size_t)(strip_base+row_a)):nullptr;
    const PackedResidue* qb=vrow_b?(qpack+qres0+(size_t)(strip_base+row_b)):nullptr;
    const int x=x0+group;
    const bool vt=x>=0&&x<target_len;
    const int tx=reverse_stream?(target_len-1-x):x;
    const PackedResidue* tr=vt?(tpack+target_base+(size_t)tx):nullptr;
    const int cfirst=tig*4;
    const int csecond=16+tig*4;
    #pragma unroll
    for(int kh=0;kh<2;kh++) {
        const int p0=kh*32+cfirst;
        const int p1=kh*32+csecond;
        uint32_t a0=v2_feat_word(qa,p0);
        uint32_t a1=v2_feat_word(qb,p0);
        uint32_t a2=v2_feat_word(qa,p1);
        uint32_t a3=v2_feat_word(qb,p1);
        uint32_t b0=v2_feat_word(tr,p0);
        uint32_t b1=v2_feat_word(tr,p1);
        v2_mma_step(dot[0],dot[1],dot[2],dot[3],a0,a1,a2,a3,b0,b1);
    }
#else
    #pragma unroll
    for(int z=0;z<4;z++) {
        const int rowlocal=row_block*16+group+(z>=2?8:0);
        const int col=tig*2+(z&1);
        const int x=x0+col;
        int acc=0;
        if(rowlocal<rows_in_strip&&x>=0&&x<target_len) {
            const int tx=reverse_stream?(target_len-1-x):x;
            const PackedResidue* qp=qpack+qres0+(size_t)(strip_base+rowlocal);
            const PackedResidue* tp=tpack+target_base+(size_t)tx;
            #pragma unroll
            for(int w=0;w<14;w++)acc=__dp4a((int)v2_feat_word(qp,w*4),(int)v2_feat_word(tp,w*4),acc);
        }
        dot[z]=acc;
    }
#endif
}

__device__ inline int v2_convert_unary(int dot,int rowlocal,int stream_col,V2WarpSmem& sm,int stream) {
    int ta=sm.taa[stream][stream_col];ta=ta<20?ta:19;
    float scale=__fmul_rn(sm.trs[stream][stream_col],sm.qscale[rowlocal]);
    float uf_f=__fmaf_rn((float)dot,scale,sm.qoff[rowlocal][ta]);
    return rn16i(uf_f);
}

__device__ inline void v2_load_q_strip_frags(const PackedResidue* __restrict qpack,
                                             size_t qres0,int strip_base,int rows_in_strip,
                                             uint32_t qa_frag[2][2][4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int lane=threadIdx.x;
    const int group=lane>>2;
    const int tig=lane&3;
    const int cfirst=tig*4;
    const int csecond=16+tig*4;
    #pragma unroll
    for(int rb=0;rb<2;rb++) {
        const int row_a=rb*16+group;
        const int row_b=row_a+8;
        const PackedResidue* qa=(row_a<rows_in_strip)?(qpack+qres0+(size_t)(strip_base+row_a)):nullptr;
        const PackedResidue* qb=(row_b<rows_in_strip)?(qpack+qres0+(size_t)(strip_base+row_b)):nullptr;
        #pragma unroll
        for(int kh=0;kh<2;kh++) {
            const int p0=kh*32+cfirst;
            const int p1=kh*32+csecond;
            qa_frag[rb][kh][0]=v2_feat_word(qa,p0);
            qa_frag[rb][kh][1]=v2_feat_word(qb,p0);
            qa_frag[rb][kh][2]=v2_feat_word(qa,p1);
            qa_frag[rb][kh][3]=v2_feat_word(qb,p1);
        }
    }
#else
    (void)qpack;(void)qres0;(void)strip_base;(void)rows_in_strip;(void)qa_frag;
#endif
}

__device__ inline void v2_produce_tile(const PackedResidue* __restrict qpack,
                                        const PackedResidue* __restrict tpack,
                                        size_t qres0,int strip_base,int rows_in_strip,
                                        size_t base_a,int len_a,size_t base_b,int len_b,
                                        bool rev_mode,int x0,const uint32_t qa_frag[2][2][4],V2WarpSmem& sm) {
    const int lane=threadIdx.x;
    const int group=lane>>2;
    const int tig=lane&3;
    if(lane<8) {
        const int x=x0+lane;
        for(int stream=0;stream<2;stream++) {
            const int len=stream==0?len_a:len_b;
            const size_t base=stream==0?base_a:base_b;
            const bool valid=x>=0&&x<len;
            const int tx=(rev_mode&&stream==1)?(len-1-x):x;
            const PackedResidue* rp=valid?(tpack+base+(size_t)tx):nullptr;
            sm.trs[stream][lane]=rp?rp->rscale:0.0f;
            int aa=rp?(int)rp->aa:19;sm.taa[stream][lane]=aa<20?aa:19;
        }
    }
    __syncwarp(0xffffffffu);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int xg=x0+group;
    const PackedResidue* tra=(xg>=0&&xg<len_a)?(tpack+base_a+(size_t)xg):nullptr;
    const int txb=rev_mode?(len_b-1-xg):xg;
    const PackedResidue* trb=(xg>=0&&xg<len_b)?(tpack+base_b+(size_t)txb):nullptr;
    const int cfirst=tig*4;
    const int csecond=16+tig*4;
    uint32_t ba00=v2_feat_word(tra,cfirst),     ba01=v2_feat_word(tra,csecond);
    uint32_t ba10=v2_feat_word(tra,32+cfirst),  ba11=v2_feat_word(tra,32+csecond);
    uint32_t bb00=v2_feat_word(trb,cfirst),     bb01=v2_feat_word(trb,csecond);
    uint32_t bb10=v2_feat_word(trb,32+cfirst),  bb11=v2_feat_word(trb,32+csecond);
#endif
    #pragma unroll
    for(int rb=0;rb<2;rb++) {
        int da[4],db[4];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        da[0]=da[1]=da[2]=da[3]=0;
        v2_mma_step(da[0],da[1],da[2],da[3],qa_frag[rb][0][0],qa_frag[rb][0][1],qa_frag[rb][0][2],qa_frag[rb][0][3],ba00,ba01);
        v2_mma_step(da[0],da[1],da[2],da[3],qa_frag[rb][1][0],qa_frag[rb][1][1],qa_frag[rb][1][2],qa_frag[rb][1][3],ba10,ba11);
        db[0]=db[1]=db[2]=db[3]=0;
        v2_mma_step(db[0],db[1],db[2],db[3],qa_frag[rb][0][0],qa_frag[rb][0][1],qa_frag[rb][0][2],qa_frag[rb][0][3],bb00,bb01);
        v2_mma_step(db[0],db[1],db[2],db[3],qa_frag[rb][1][0],qa_frag[rb][1][1],qa_frag[rb][1][2],qa_frag[rb][1][3],bb10,bb11);
#else
        (void)qa_frag;
        v2_compute_dots_stream(qpack,tpack,qres0,strip_base,rows_in_strip,base_a,len_a,0,rb,x0,da);
        v2_compute_dots_stream(qpack,tpack,qres0,strip_base,rows_in_strip,base_b,len_b,rev_mode?1:0,rb,x0,db);
#endif
        #pragma unroll
        for(int z=0;z<4;z++) {
            const int rowlocal=rb*16+group+(z>=2?8:0);
            const int col=tig*2+(z&1);
            const int x=x0+col;
            int va=-1024,vb=-1024;
            if(rowlocal<rows_in_strip) {
                if(x>=0&&x<len_a)va=v2_convert_unary(da[z],rowlocal,col,sm,0);
                if(x>=0&&x<len_b) {
                    vb=v2_convert_unary(db[z],rowlocal,col,sm,1);
                    if(rev_mode)vb=satadd16i(vb,(int)sm.qdelta[rowlocal]);
                }
            }
            if(rowlocal<V2_ROWS)sm.ring[rowlocal][x&V2_RING_MASK]=v2_pack16(va,vb);
        }
    }
    __syncwarp(0xffffffffu);
}

__global__ void sw_i16x2_mma_kernel(const GpuJob* __restrict jobs,int njobs,int nwork,
                                    const PackedResidue* __restrict qpack,const QProf* __restrict qprof,
                                    const PackedResidue* __restrict tpack,uint64_t packed_res_base,
                                    uint32_t* __restrict frontier,int frontier_stride,
                                    const float* __restrict aa_pair,int do_rev,int go,int ge,
                                    float sw_scale,float cos_shift,int suspect_threshold,
                                    int* __restrict work_counter,SWResult* __restrict results) {
    __shared__ V2WarpSmem smem[WARPS_PER_CTA];
    const int lane=threadIdx.x,wid=threadIdx.y;
    const uint32_t mask=0xffffffffu;
    V2WarpSmem& sm=smem[wid];
    const int warp_global=blockIdx.x*WARPS_PER_CTA+wid;
    uint32_t* fbase=frontier+(size_t)warp_global*(size_t)frontier_stride*4u;
    const uint32_t floorp=v2_pack16((int)SW_ZERO,(int)SW_ZERO);
    const uint32_t neginfp=v2_pack16((int)SW_NEGINF,(int)SW_NEGINF);
    const uint32_t minp=v2_pack16(-32768,-32768);
    const uint32_t ngo=v2_pack16(-go,-go);
    const uint32_t nge=v2_pack16(-ge,-ge);
    const uint32_t ge_floor=v2_pack16(-32768+ge,-32768+ge);
    const uint32_t go_floor=v2_pack16(-32768+go,-32768+go);
    for(;;) {
        int wi=0;
        if(lane==0)wi=atomicAdd(work_counter,1);
        wi=__shfl_sync(mask,wi,0);
        if(wi>=nwork)break;
        GpuJob ja,jb;
        size_t base_a,base_b;
        int len_a,len_b;
        bool has_b=true;
        int out_a,out_b;
        if(do_rev) {
            ja=jobs[wi];jb=ja;out_a=wi;out_b=wi;
            base_a=base_b=(size_t)(ja.t_res_off-packed_res_base);
            len_a=len_b=(int)ja.tL;
        }else{
            out_a=wi*2;out_b=out_a+1;
            ja=jobs[out_a];
            has_b=out_b<njobs;
            if(has_b&&(jobs[out_b].pad1!=0u||jobs[out_b].qslot!=ja.qslot))has_b=false;
            jb=has_b?jobs[out_b]:ja;
            base_a=(size_t)(ja.t_res_off-packed_res_base);
            base_b=has_b?(size_t)(jb.t_res_off-packed_res_base):base_a;
            len_a=(int)ja.tL;len_b=has_b?(int)jb.tL:0;
        }
        const int lq=(int)ja.qL;
        const int maxlt=len_a>len_b?len_a:len_b;
        const int minlt=len_a<len_b?len_a:len_b;
        uint32_t* h0=fbase;uint32_t* h1=h0+frontier_stride;uint32_t* f0=h1+frontier_stride;uint32_t* f1=f0+frontier_stride;
        for(int x=lane;x<=maxlt;x+=32){h0[x]=floorp;h1[x]=floorp;f0[x]=neginfp;f1[x]=neginfp;}
        __syncwarp(mask);
        uint32_t* topH=h0;uint32_t* botH=h1;uint32_t* topF=f0;uint32_t* botF=f1;
        uint32_t peak_vec=floorp;
        const int nstrip=(lq+31)>>5;
        bool exit_early=false;
        for(int strip=0;strip<nstrip&&!exit_early;strip++) {
            const int strip_base=strip<<5;
            const int rows_in_strip=min(32,lq-strip_base);
            if(lane<rows_in_strip) {
                const int row=strip_base+lane;
                QProf qp=qprof[(size_t)ja.q_res_off+(size_t)row];
                int qa=(int)qp.aa;qa=qa<20?qa:19;
                sm.qscale[lane]=qp.qscl;
                sm.qdelta[lane]=qp.delta;
                #pragma unroll
                for(int ta=0;ta<21;ta++) {
                    float aa=aa_pair[(size_t)qa*21u+(size_t)ta];
                    sm.qoff[lane][ta]=__fmul_rn(sw_scale,__fadd_rn(__fadd_rn(aa,cos_shift),qp.bf));
                }
            }else if(lane<V2_ROWS) {
                sm.qscale[lane]=0.0f;sm.qdelta[lane]=0;
                #pragma unroll
                for(int ta=0;ta<21;ta++)sm.qoff[lane][ta]=0.0f;
            }
            uint32_t qa_frag[2][2][4];
            v2_load_q_strip_frags(qpack,(size_t)ja.q_res_off,strip_base,rows_in_strip,qa_frag);
            __syncwarp(mask);
            uint32_t westH=floorp,westE=neginfp,curH=floorp,curF=neginfp,prevNH=floorp;
            const int ticks=maxlt+rows_in_strip-1;
            for(int d=0;d<ticks;d++) {
                if((d&7)==0&&d<maxlt) {
                    v2_produce_tile(qpack,tpack,(size_t)ja.q_res_off,strip_base,rows_in_strip,
                                    base_a,len_a,base_b,len_b,do_rev!=0,d,qa_frag,sm);
                }
                __syncwarp(mask);
                uint32_t shH=__shfl_up_sync(mask,curH,1);
                uint32_t shF=__shfl_up_sync(mask,curF,1);
                const int x=d-lane;
                const bool valid=lane<rows_in_strip&&x>=0&&x<maxlt;
                uint32_t nH=shH,nF=shF;
                if(lane==0&&valid){nH=topH[x+1];nF=topF[x+1];}
                if(valid) {
                    uint32_t u=sm.ring[lane][x&V2_RING_MASK];
                    // DPX s16x2 addition is modular; clamp affine-gap states to exact
                    // saturation thresholds before subtracting positive gap costs.
                    // Caller guarantees |u| <= U_MAX <= 4000, so prevNH + u >= -32000 > -32768
                    // (no underflow) and any positive wrap implies peak >= suspect_threshold.
                    uint32_t westE_c=v2_max2_16x2(westE,ge_floor);
                    uint32_t egap=v2_addmax16x2(westE_c,nge,minp);
                    uint32_t westH_c=v2_max2_16x2(westH,go_floor);
                    uint32_t E=v2_addmax16x2(westH_c,ngo,egap);
                    uint32_t nF_c=v2_max2_16x2(nF,ge_floor);
                    uint32_t fgap=v2_addmax16x2(nF_c,nge,minp);
                    uint32_t nH_c=v2_max2_16x2(nH,go_floor);
                    uint32_t F=v2_addmax16x2(nH_c,ngo,fgap);
                    uint32_t hd=v2_addmax16x2(prevNH,u,minp);
                    uint32_t hh=v2_max3_16x2(hd,E,F);
                    hh=v2_max2_16x2(hh,floorp);
                    if(x<minlt) {
                        peak_vec=v2_max2_16x2(peak_vec,hh);
                    }else{
                        uint32_t pmask=v2_pack16(x<len_a?v2_lo16(hh):(int)SW_ZERO,x<len_b?v2_hi16(hh):(int)SW_ZERO);
                        peak_vec=v2_max2_16x2(peak_vec,pmask);
                    }
                    westH=hh;westE=E;curH=hh;curF=F;
                    if(lane==rows_in_strip-1){botH[x+1]=hh;botF[x+1]=F;}
                }
                prevNH=nH;
                if((d&7)==7) {
                    const int pa=v2_lo16(peak_vec),pb=v2_hi16(peak_vec);
                    const bool cross_a=__any_sync(mask,pa>=(int)SW_SAT_LIM);
                    const bool cross_b=__any_sync(mask,pb>=(int)SW_SAT_LIM);
                    const bool done=do_rev?(cross_a||cross_b):(cross_a&&(cross_b||!has_b));
                    if(done){exit_early=true;break;}
                }
            }
            __syncwarp(mask);
            uint32_t* tH=topH;topH=botH;botH=tH;uint32_t* tF=topF;topF=botF;botF=tF;
        }
        int peak_a=warp_max_i(v2_lo16(peak_vec));
        int peak_b=warp_max_i(v2_hi16(peak_vec));
        const bool wrap_a=false,wrap_b=false;
        if(lane==0) {
            if(do_rev) {
                uint32_t fa=v2_classify_flags(peak_a,wrap_a,suspect_threshold);
                uint32_t fb=v2_classify_flags(peak_b,wrap_b,suspect_threshold);
                SWResult r{};
                r.fwd_i16=peak_a;r.rev_i16=peak_b;
                r.flags=(fa|fb)&V2_REPLAY_FLAG?V2_REPLAY_FLAG:((fa|fb)&V2_SUSPECT_FLAG?V2_SUSPECT_FLAG:0u);
                results[out_a]=r;
            }else{
                SWResult ra{};
                ra.fwd_i16=peak_a;ra.rev_i16=(int)SW_ZERO;
                ra.flags=v2_classify_flags(peak_a,wrap_a,suspect_threshold);
                results[out_a]=ra;
                if(has_b) {
                    SWResult rb{};
                    rb.fwd_i16=peak_b;rb.rev_i16=(int)SW_ZERO;
                    rb.flags=v2_classify_flags(peak_b,wrap_b,suspect_threshold);
                    results[out_b]=rb;
                }
            }
        }
    }
}


__device__ inline int sbyte_from_word(uint32_t w,int byte){
    uint32_t x=(w>>(byte*8))&0xffu;
    return x>=128u?(int)x-256:(int)x;
}
template<bool Weighted = false>
__device__ inline float fp32_unary55_hoisted(const float qf[55],const float* __restrict tf,int xm,
                                              float aa,float bias,
                                              float cos_scale,float cos_shift,float conf=1.0f){
    if constexpr (Weighted) {
        if(conf==0.0f)return __fadd_rn(aa,bias);
    }
    float a0=0.0f,a1=0.0f,a2=0.0f,a3=0.0f,a4=0.0f,a5=0.0f,a6=0.0f,a7=0.0f;
    #define SWF_ACC(K,ACC) do{ACC=__fmaf_rn(qf[(K)],tf[(K)*32+xm],ACC);}while(0)
    SWF_ACC(0,a0);SWF_ACC(1,a1);SWF_ACC(2,a2);SWF_ACC(3,a3);SWF_ACC(4,a4);SWF_ACC(5,a5);SWF_ACC(6,a6);SWF_ACC(7,a7);
    SWF_ACC(8,a0);SWF_ACC(9,a1);SWF_ACC(10,a2);SWF_ACC(11,a3);SWF_ACC(12,a4);SWF_ACC(13,a5);SWF_ACC(14,a6);SWF_ACC(15,a7);
    SWF_ACC(16,a0);SWF_ACC(17,a1);SWF_ACC(18,a2);SWF_ACC(19,a3);SWF_ACC(20,a4);SWF_ACC(21,a5);SWF_ACC(22,a6);SWF_ACC(23,a7);
    SWF_ACC(24,a0);SWF_ACC(25,a1);SWF_ACC(26,a2);SWF_ACC(27,a3);SWF_ACC(28,a4);SWF_ACC(29,a5);SWF_ACC(30,a6);SWF_ACC(31,a7);
    SWF_ACC(32,a0);SWF_ACC(33,a1);SWF_ACC(34,a2);SWF_ACC(35,a3);SWF_ACC(36,a4);SWF_ACC(37,a5);SWF_ACC(38,a6);SWF_ACC(39,a7);
    SWF_ACC(40,a0);SWF_ACC(41,a1);SWF_ACC(42,a2);SWF_ACC(43,a3);SWF_ACC(44,a4);SWF_ACC(45,a5);SWF_ACC(46,a6);SWF_ACC(47,a7);
    SWF_ACC(48,a0);SWF_ACC(49,a0);SWF_ACC(50,a0);SWF_ACC(51,a0);SWF_ACC(52,a0);SWF_ACC(53,a0);SWF_ACC(54,a0);
    #undef SWF_ACC
    float dot=__fadd_rn(a0,a1);dot=__fadd_rn(dot,a2);dot=__fadd_rn(dot,a3);dot=__fadd_rn(dot,a4);
    dot=__fadd_rn(dot,a5);dot=__fadd_rn(dot,a6);dot=__fadd_rn(dot,a7);
    float raw=__fmaf_rn(cos_scale,dot,cos_shift);
    if constexpr (Weighted) return __fadd_rn(__fmaf_rn(conf,raw,aa),bias);
    return __fadd_rn(__fadd_rn(raw,aa),bias);
}

template<bool Weighted>
__device__ float sw_f32_pass(const PackedResidue* __restrict qpack,const QProf* __restrict qprof,
                             const PackedResidue* __restrict tpack,
                             size_t qres0,size_t target_local_res0,
                             int lq,int lt,bool reverse_rows,bool reverse_pass,
                             float gap_open,float gap_extend,float cos_scale,float cos_shift,
                             const float aa_shared[21*21],
                             float sh_tf[WARPS_PER_CTA][55][32],
                             uint32_t sh_taa[WARPS_PER_CTA][32],int wid,float* tconf,
                             float* frontH0,float* frontH1,float* frontF0,float* frontF1){
    const int lane=threadIdx.x;const uint32_t mask=0xffffffffu;const float NEGF=-1e30f;
    float best=0.0f;
    float* topH=frontH0;float* botH=frontH1;float* topF=frontF0;float* botF=frontF1;
    for(int x=lane;x<=lt;x+=32){frontH0[x]=0.0f;frontH1[x]=0.0f;frontF0[x]=NEGF;frontF1[x]=NEGF;}
    __syncwarp(mask);
    const int nstrip=(lq+31)>>5;
    for(int strip=0;strip<nstrip;strip++){
        int row=(strip<<5)+lane;bool validrow=row<lq;int h=min(32,lq-(strip<<5));
        int qrow=reverse_rows?(lq-1-row):row;
        float qf[55];float qrs=0.0f,bias=0.0f,pi=1.0f;int qa=19;
        #pragma unroll
        for(int k=0;k<55;k++)qf[k]=0.0f;
        if(validrow){
            const uint32_t* qsrc=(const uint32_t*)((const char*)qpack+(qres0+(size_t)qrow)*64u);
            QProf qp=qprof[qres0+(size_t)qrow];qrs=qp.rscale;bias=reverse_pass?qp.br_aligned:qp.bf;qa=(int)qp.aa;
            if constexpr (Weighted) pi=sw_decode_conf((qsrc[15] >> 8) & 0xffu);
            #pragma unroll
            for(int k=0;k<55;k++){
                uint32_t xb=(qsrc[k>>2]>>((k&3)*8))&0xffu;
                int sb=xb>=128u?(int)xb-256:(int)xb;
                qf[k]=__fmul_rn((float)sb,qrs);
            }
        }
        float westH=0.0f,westE=NEGF,curH=0.0f,curF=NEGF,prevNH=0.0f;
        int ticks=lt+h-1;
        for(int d=0;d<ticks;d++){
            load_target_tick_f32<Weighted>(tpack,target_local_res0,lt,d,sh_tf,sh_taa,wid,tconf);
            __syncwarp(mask);
            float shH=__shfl_up_sync(mask,curH,1);
            float shF=__shfl_up_sync(mask,curF,1);
            int x=d-lane;bool valid=validrow&&x>=0&&x<lt;
            float nH=shH,nF=shF;
            if(lane==0&&valid){nH=topH[x+1];nF=topF[x+1];}
            if(valid){
                int xm=x&31;int ta=(int)sh_taa[wid][xm];ta=ta<20?ta:19;
                float aa=aa_shared[(size_t)qa*21u+(size_t)ta];
                float conf=1.0f;
                if constexpr (Weighted) conf=__fmul_rn(pi,tconf[xm]);
                float u=fp32_unary55_hoisted<Weighted>(qf,&sh_tf[wid][0][0],xm,aa,bias,cos_scale,cos_shift,conf);
                float E=max(__fsub_rn(westH,gap_open),__fsub_rn(westE,gap_extend));
                float F=max(__fsub_rn(nH,gap_open),__fsub_rn(nF,gap_extend));
                float hh=__fadd_rn(prevNH,u);
                if(0.0f>hh)hh=0.0f;if(E>hh)hh=E;if(F>hh)hh=F;
                westH=hh;westE=E;curH=hh;curF=F;best=max(best,hh);
                if(lane==h-1){botH[x+1]=hh;botF[x+1]=F;}
            }
            prevNH=nH;
            __syncwarp(mask);
        }
        __syncwarp(mask);
        float* tH=topH;topH=botH;botH=tH;float* tF=topF;topF=botF;botF=tF;
    }
    return warp_max_f(best);
}

template<bool Weighted>
__global__ void sw_f32_kernel(const GpuJob* __restrict jobs,int njobs,
                              const PackedResidue* __restrict qpack,const QProf* __restrict qprof,
                              const PackedResidue* __restrict tpack,uint64_t packed_res_base,
                              float* __restrict frontier,int frontier_stride,
                              const float* __restrict aa_pair,int do_rev,int only_flagged,
                              float gap_open,float gap_extend,float cos_scale,float cos_shift,
                              const int* __restrict job_indices,int* __restrict work_counter,
                              SWResult* __restrict results){
    __shared__ float sh_tf[WARPS_PER_CTA][55][32];
    __shared__ uint32_t sh_taa[WARPS_PER_CTA][32];
    __shared__ float sh_aa[21*21];
    __shared__ float sh_conf[WARPS_PER_CTA][Weighted ? 32 : 1];
    int lane=threadIdx.x,wid=threadIdx.y;
    float* tconf=Weighted ? sh_conf[wid] : nullptr;
    for(int i=wid*32+lane;i<21*21;i+=WARPS_PER_CTA*32)sh_aa[i]=aa_pair[i];
    __syncthreads();
    int warp_global=blockIdx.x*WARPS_PER_CTA+wid;
    float* fbase=frontier+(size_t)warp_global*(size_t)frontier_stride*4u;
    const uint32_t mask=0xffffffffu;
    for(;;){
        int work=0;
        if(work_counter){
            if(lane==0)work=atomicAdd(work_counter,1);
            work=__shfl_sync(mask,work,0);
        }else{
            break;
        }
        if(work>=njobs)break;
        int ji=job_indices?job_indices[work]:work;
        if(only_flagged&&(results[ji].flags&1u)==0)continue;
        GpuJob job=jobs[ji];
        size_t target_local0=(size_t)(job.t_res_off-packed_res_base);
        float* h0=fbase;float* h1=h0+frontier_stride;float* f0=h1+frontier_stride;float* f1=f0+frontier_stride;
        float bestf=sw_f32_pass<Weighted>(qpack,qprof,tpack,(size_t)job.q_res_off,target_local0,(int)job.qL,(int)job.tL,
                                false,false,gap_open,gap_extend,cos_scale,cos_shift,sh_aa,sh_tf,sh_taa,wid,tconf,h0,h1,f0,f1);
        float bestr=0.0f;
        if(do_rev)bestr=sw_f32_pass<Weighted>(qpack,qprof,tpack,(size_t)job.q_res_off,target_local0,(int)job.qL,(int)job.tL,
                                    true,true,gap_open,gap_extend,cos_scale,cos_shift,sh_aa,sh_tf,sh_taa,wid,tconf,h0,h1,f0,f1);
        if(lane==0){
            SWResult r=results[ji];r.fwd=bestf;r.rev=bestr;r.score=do_rev?__fsub_rn(bestf,bestr):bestf;results[ji]=r;
        }
    }
}

struct TraceInfo {
    int end_i;
    int end_j;
    uint32_t flags;
    uint32_t pad;
};
static_assert(sizeof(TraceInfo) == 16, "TraceInfo unexpected size");

struct Rescore3DResult {
    float score;
    float lddt;
    float tm;
    uint32_t path_len;
};
static_assert(sizeof(Rescore3DResult) == 16, "Rescore3DResult unexpected size");

__device__ inline void trace_store4(uint32_t* __restrict trace_pair,int row,int x,int row_words,uint32_t v){
    uint32_t* w=trace_pair+(size_t)row*(size_t)row_words+(size_t)(x>>3);
    (*w)|=(v&15u)<<((x&7)*4);
}
__device__ inline uint32_t trace_load4(const uint32_t* __restrict trace_pair,int row,int x,int row_words){
    uint32_t w=trace_pair[(size_t)row*(size_t)row_words+(size_t)(x>>3)];
    return (w>>((x&7)*4))&15u;
}
__device__ inline bool endpoint_better(int hs,int row,int x,int bs,int brow,int bx){
    if(hs!=bs)return hs>bs;
    if(row!=brow)return row<brow;
    return x<bx;
}
__device__ inline void warp_reduce_endpoint(int& best,int& bestrow,int& bestx){
    #pragma unroll
    for(int off=16;off>0;off>>=1){
        int os=__shfl_xor_sync(0xffffffffu,best,off);
        int orow=__shfl_xor_sync(0xffffffffu,bestrow,off);
        int ox=__shfl_xor_sync(0xffffffffu,bestx,off);
        if(endpoint_better(os,orow,ox,best,bestrow,bestx)){best=os;bestrow=orow;bestx=ox;}
    }
}

__device__ int sw_trace_i16_pass(const PackedResidue* __restrict qpack,
                                 const QProf* __restrict qprof,
                                 const PackedResidue* __restrict tpack,
                                 size_t qres0,size_t target_local_res0,
                                 int lq,int lt,int go,int ge,float sw_scale,float cos_shift,
                                 const float aa_shared[21*21],
                                 uint32_t sh_tw[WARPS_PER_CTA][14][TARGET_RING_STRIDE],
                                 float sh_trs[WARPS_PER_CTA][32],
                                 uint32_t sh_taa[WARPS_PER_CTA][32],int wid,
                                 int16_t* frontH0,int16_t* frontH1,
                                 int16_t* frontF0,int16_t* frontF1,
                                 uint32_t* __restrict trace_pair,int row_words,
                                 int& out_row,int& out_col){
    const int lane=threadIdx.x;
    const uint32_t mask=0xffffffffu;
    int best=(int)SW_ZERO,bestrow=0x7fffffff,bestx=0x7fffffff;
    int16_t* topH=frontH0;int16_t* botH=frontH1;
    int16_t* topF=frontF0;int16_t* botF=frontF1;
    for(int x=lane;x<=lt;x+=32){
        frontH0[x]=SW_ZERO;frontH1[x]=SW_ZERO;frontF0[x]=SW_NEGINF;frontF1[x]=SW_NEGINF;
    }
    __syncwarp(mask);
    const int nstrip=(lq+31)>>5;
    for(int strip=0;strip<nstrip;strip++){
        int row=(strip<<5)+lane;
        bool validrow=row<lq;
        int h=min(32,lq-(strip<<5));
        uint32_t qw[14];
        float qscl=0.0f,bf=0.0f;
        int qa=19;
        #pragma unroll
        for(int k=0;k<14;k++)qw[k]=0;
        if(validrow){
            const uint32_t* qsrc=(const uint32_t*)((const char*)qpack+(qres0+(size_t)row)*64u);
            #pragma unroll
            for(int k=0;k<14;k++)qw[k]=qsrc[k];
            QProf qp=qprof[qres0+(size_t)row];
            qscl=qp.qscl;bf=qp.bf;qa=(int)qp.aa;
        }
        int westH=(int)SW_ZERO,westE=(int)SW_NEGINF,curH=(int)SW_ZERO,curF=(int)SW_NEGINF,prevNH=(int)SW_ZERO;
        int ticks=lt+h-1;
        for(int d=0;d<ticks;d++){
            load_target_tick(tpack,target_local_res0,lt,d,false,sh_tw,sh_trs,sh_taa,wid);
            __syncwarp(mask);
            int shH=__shfl_up_sync(mask,curH,1);
            int shF=__shfl_up_sync(mask,curF,1);
            int x=d-lane;
            bool valid=validrow&&x>=0&&x<lt;
            int nH=shH,nF=shF;
            if(lane==0&&valid){nH=(int)topH[x+1];nF=(int)topF[x+1];}
            if(valid){
                int xm=x&31;
                uint32_t tw[14];
                #pragma unroll
                for(int k=0;k<14;k++)tw[k]=sh_tw[wid][k][xm];
                float trs=sh_trs[wid][xm];
                int ta=(int)sh_taa[wid][xm];ta=ta<20?ta:19;
                int dot=0;
                #pragma unroll
                for(int k=0;k<14;k++)dot=__dp4a((int)qw[k],(int)tw[k],dot);
                float aa=aa_shared[(size_t)qa*21u+(size_t)ta];
                float off=__fmul_rn(sw_scale,__fadd_rn(__fadd_rn(aa,cos_shift),bf));
                float uf_f=__fmaf_rn((float)dot,__fmul_rn(trs,qscl),off);
                int uf=rn16i(uf_f);
                int u=uf;
                int e_open=satsub16i(westH,go),e_ext=satsub16i(westE,ge);
                uint32_t ebit=(e_ext>e_open)?4u:0u;
                int E=e_ext>e_open?e_ext:e_open;
                int f_open=satsub16i(nH,go),f_ext=satsub16i(nF,ge);
                uint32_t fbit=(f_ext>f_open)?8u:0u;
                int F=f_ext>f_open?f_ext:f_open;
                int hh=(int)SW_ZERO;
                uint32_t hsrc=0u;
                int hd=satadd16i(prevNH,u);
                if(hd>hh){hh=hd;hsrc=1u;}
                if(E>hh){hh=E;hsrc=2u;}
                if(F>hh){hh=F;hsrc=3u;}
                trace_store4(trace_pair,row,x,row_words,hsrc|ebit|fbit);
                if(endpoint_better(hh,row,x,best,bestrow,bestx)){best=hh;bestrow=row;bestx=x;}
                westH=hh;westE=E;curH=hh;curF=F;
                if(lane==h-1){botH[x+1]=(int16_t)hh;botF[x+1]=(int16_t)F;}
            }
            prevNH=nH;
            __syncwarp(mask);
        }
        __syncwarp(mask);
        int16_t* tH=topH;topH=botH;botH=tH;int16_t* tF=topF;topF=botF;botF=tF;
    }
    warp_reduce_endpoint(best,bestrow,bestx);
    out_row=bestrow;out_col=bestx;
    return best;
}

__global__ void sw_trace_i16_kernel(const GpuJob* __restrict jobs,int njobs,
                                    const PackedResidue* __restrict qpack,const QProf* __restrict qprof,
                                    const PackedResidue* __restrict tpack,
                                    int16_t* __restrict frontier,int frontier_stride,
                                    const float* __restrict aa_pair,int go,int ge,
                                    float sw_scale,float cos_shift,
                                    uint32_t* __restrict trace,const uint64_t* __restrict trace_words,
                                    TraceInfo* __restrict info){
    __shared__ uint32_t sh_tw[WARPS_PER_CTA][14][TARGET_RING_STRIDE];
    __shared__ float sh_trs[WARPS_PER_CTA][32];
    __shared__ uint32_t sh_taa[WARPS_PER_CTA][32];
    __shared__ float sh_aa[21*21];
    int lane=threadIdx.x,wid=threadIdx.y;
    for(int i=wid*32+lane;i<21*21;i+=WARPS_PER_CTA*32)sh_aa[i]=aa_pair[i];
    __syncthreads();
    int warp_global=blockIdx.x*WARPS_PER_CTA+wid;
    int warp_count=gridDim.x*WARPS_PER_CTA;
    int16_t* fbase=frontier+(size_t)warp_global*(size_t)frontier_stride*4u;
    for(int ji=warp_global;ji<njobs;ji+=warp_count){
        GpuJob job=jobs[ji];
        int row_words=((int)job.tL+7)>>3;
        int16_t* h0=fbase;int16_t* h1=h0+frontier_stride;int16_t* f0=h1+frontier_stride;int16_t* f1=f0+frontier_stride;
        int er=-1,ec=-1;
        int best=sw_trace_i16_pass(qpack,qprof,tpack,(size_t)job.q_res_off,(size_t)job.t_res_off,(int)job.qL,(int)job.tL,
                                   go,ge,sw_scale,cos_shift,sh_aa,sh_tw,sh_trs,sh_taa,wid,h0,h1,f0,f1,
                                   trace+trace_words[ji],row_words,er,ec);
        if(lane==0){
            TraceInfo z;
            z.end_i=(best>(int)SW_ZERO)?er:-1;
            z.end_j=(best>(int)SW_ZERO)?ec:-1;
            z.flags=(best>=(int)SW_SAT_LIM)?1u:0u;
            z.pad=0u;
            info[ji]=z;
        }
    }
}

__device__ float sw_trace_f32_pass(const PackedResidue* __restrict qpack,const QProf* __restrict qprof,
                                   const PackedResidue* __restrict tpack,
                                   size_t qres0,size_t target_local_res0,
                                   int lq,int lt,
                                   float gap_open,float gap_extend,float cos_scale,float cos_shift,
                                   const float aa_shared[21*21],
                                   float sh_tf[WARPS_PER_CTA][55][32],
                                   uint32_t sh_taa[WARPS_PER_CTA][32],int wid,
                                   float* frontH0,float* frontH1,float* frontF0,float* frontF1,
                                   uint32_t* __restrict trace_pair,int row_words,
                                   int& out_row,int& out_col){
    const int lane=threadIdx.x;const uint32_t mask=0xffffffffu;const float NEGF=-1e30f;
    const uint32_t ntrace_words=(uint32_t)lq*(uint32_t)row_words;
    for(uint32_t z=(uint32_t)lane;z<ntrace_words;z+=32u)trace_pair[z]=0u;
    __syncwarp(mask);
    float best=0.0f;int bestrow=0x7fffffff,bestx=0x7fffffff;
    float* topH=frontH0;float* botH=frontH1;
    float* topF=frontF0;float* botF=frontF1;
    for(int x=lane;x<=lt;x+=32){frontH0[x]=0.0f;frontH1[x]=0.0f;frontF0[x]=NEGF;frontF1[x]=NEGF;}
    __syncwarp(mask);
    const int nstrip=(lq+31)>>5;
    for(int strip=0;strip<nstrip;strip++){
        int row=(strip<<5)+lane;bool validrow=row<lq;int h=min(32,lq-(strip<<5));
        float qf[55];float qrs=0.0f,bias=0.0f;int qa=19;
        #pragma unroll
        for(int k=0;k<55;k++)qf[k]=0.0f;
        if(validrow){
            const uint32_t* qsrc=(const uint32_t*)((const char*)qpack+(qres0+(size_t)row)*64u);
            QProf qp=qprof[qres0+(size_t)row];qrs=qp.rscale;bias=qp.bf;qa=(int)qp.aa;
            #pragma unroll
            for(int k=0;k<55;k++){
                uint32_t xb=(qsrc[k>>2]>>((k&3)*8))&0xffu;
                int sb=xb>=128u?(int)xb-256:(int)xb;
                qf[k]=__fmul_rn((float)sb,qrs);
            }
        }
        float westH=0.0f,westE=NEGF,curH=0.0f,curF=NEGF,prevNH=0.0f;
        int ticks=lt+h-1;
        for(int d=0;d<ticks;d++){
            load_target_tick_f32(tpack,target_local_res0,lt,d,sh_tf,sh_taa,wid);
            __syncwarp(mask);
            float shH=__shfl_up_sync(mask,curH,1);
            float shF=__shfl_up_sync(mask,curF,1);
            int x=d-lane;bool valid=validrow&&x>=0&&x<lt;
            float nH=shH,nF=shF;
            if(lane==0&&valid){nH=topH[x+1];nF=topF[x+1];}
            if(valid){
                int xm=x&31;int ta=(int)sh_taa[wid][xm];ta=ta<20?ta:19;
                float aa=aa_shared[(size_t)qa*21u+(size_t)ta];
                float u=fp32_unary55_hoisted(qf,&sh_tf[wid][0][0],xm,aa,bias,cos_scale,cos_shift);
                float e_open=__fsub_rn(westH,gap_open),e_ext=__fsub_rn(westE,gap_extend);
                uint32_t ebit=(e_ext>e_open)?4u:0u;
                float E=e_ext>e_open?e_ext:e_open;
                float f_open=__fsub_rn(nH,gap_open),f_ext=__fsub_rn(nF,gap_extend);
                uint32_t fbit=(f_ext>f_open)?8u:0u;
                float F=f_ext>f_open?f_ext:f_open;
                float hh=0.0f;uint32_t hsrc=0u;
                float hd=__fadd_rn(prevNH,u);
                if(hd>hh){hh=hd;hsrc=1u;}
                if(E>hh){hh=E;hsrc=2u;}
                if(F>hh){hh=F;hsrc=3u;}
                trace_store4(trace_pair,row,x,row_words,hsrc|ebit|fbit);
                if(hh>best||(hh==best&&(row<bestrow||(row==bestrow&&x<bestx)))){best=hh;bestrow=row;bestx=x;}
                westH=hh;westE=E;curH=hh;curF=F;
                if(lane==h-1){botH[x+1]=hh;botF[x+1]=F;}
            }
            prevNH=nH;
            __syncwarp(mask);
        }
        __syncwarp(mask);
        float* tH=topH;topH=botH;botH=tH;float* tF=topF;topF=botF;botF=tF;
    }
    #pragma unroll
    for(int off=16;off>0;off>>=1){
        float os=__shfl_xor_sync(0xffffffffu,best,off);
        int orow=__shfl_xor_sync(0xffffffffu,bestrow,off);
        int ox=__shfl_xor_sync(0xffffffffu,bestx,off);
        if(os>best||(os==best&&(orow<bestrow||(orow==bestrow&&ox<bestx)))){best=os;bestrow=orow;bestx=ox;}
    }
    out_row=bestrow;out_col=bestx;
    return best;
}

__global__ void sw_trace_f32_kernel(const GpuJob* __restrict jobs,int njobs,
                                    const PackedResidue* __restrict qpack,const QProf* __restrict qprof,
                                    const PackedResidue* __restrict tpack,
                                    float* __restrict frontier,int frontier_stride,
                                    const float* __restrict aa_pair,
                                    float gap_open,float gap_extend,float cos_scale,float cos_shift,
                                    uint32_t* __restrict trace,const uint64_t* __restrict trace_words,
                                    TraceInfo* __restrict info,int only_flagged){
    __shared__ float sh_tf[WARPS_PER_CTA][55][32];
    __shared__ uint32_t sh_taa[WARPS_PER_CTA][32];
    __shared__ float sh_aa[21*21];
    int lane=threadIdx.x,wid=threadIdx.y;
    for(int i=wid*32+lane;i<21*21;i+=WARPS_PER_CTA*32)sh_aa[i]=aa_pair[i];
    __syncthreads();
    int warp_global=blockIdx.x*WARPS_PER_CTA+wid;
    int warp_count=gridDim.x*WARPS_PER_CTA;
    float* fbase=frontier+(size_t)warp_global*(size_t)frontier_stride*4u;
    for(int ji=warp_global;ji<njobs;ji+=warp_count){
        if(only_flagged&&(info[ji].flags&1u)==0u)continue;
        GpuJob job=jobs[ji];
        int row_words=((int)job.tL+7)>>3;
        float* h0=fbase;float* h1=h0+frontier_stride;float* f0=h1+frontier_stride;float* f1=f0+frontier_stride;
        int er=-1,ec=-1;
        float best=sw_trace_f32_pass(qpack,qprof,tpack,(size_t)job.q_res_off,(size_t)job.t_res_off,(int)job.qL,(int)job.tL,
                                     gap_open,gap_extend,cos_scale,cos_shift,sh_aa,sh_tf,sh_taa,wid,h0,h1,f0,f1,
                                     trace+trace_words[ji],row_words,er,ec);
        if(lane==0){
            TraceInfo z;
            z.end_i=(best>0.0f)?er:-1;
            z.end_j=(best>0.0f)?ec:-1;
            z.flags=0u;
            z.pad=0u;
            info[ji]=z;
        }
    }
}

__global__ void traceback3d_kernel(const GpuJob* __restrict jobs,int njobs,
                                   const uint32_t* __restrict trace,const uint64_t* __restrict trace_words,
                                   const TraceInfo* __restrict info,
                                   uint32_t* __restrict path,const uint64_t* __restrict path_offsets,
                                   uint32_t* __restrict path_len){
    int ji=blockIdx.x*blockDim.x+threadIdx.x;
    if(ji>=njobs)return;
    GpuJob job=jobs[ji];
    int i=info[ji].end_i,j=info[ji].end_j,state=0,count=0;
    int row_words=((int)job.tL+7)>>3;
    const uint32_t* tr=trace+trace_words[ji];
    int maxsteps=2*((int)job.qL+(int)job.tL)+8;
    for(int steps=0;i>=0&&j>=0&&steps<maxsteps;steps++){
        uint32_t t=trace_load4(tr,i,j,row_words);
        if(state==0){
            uint32_t hs=t&3u;
            if(hs==0u)break;
            if(hs==1u){count++;i--;j--;}
            else if(hs==2u)state=1;
            else state=2;
        }else if(state==1){
            uint32_t es=(t>>2)&1u;
            j--;
            if(es==0u)state=0;
        }else{
            uint32_t fs=(t>>3)&1u;
            i--;
            if(fs==0u)state=0;
        }
    }
    if(count<0)count=0;
    uint32_t maxlen=min(job.qL,job.tL);
    if((uint32_t)count>maxlen)count=(int)maxlen;
    path_len[ji]=(uint32_t)count;
    if(!count)return;
    i=info[ji].end_i;j=info[ji].end_j;state=0;
    int pos=count-1;
    uint32_t* dst=path+path_offsets[ji];
    for(int steps=0;i>=0&&j>=0&&pos>=0&&steps<maxsteps;steps++){
        uint32_t t=trace_load4(tr,i,j,row_words);
        if(state==0){
            uint32_t hs=t&3u;
            if(hs==0u)break;
            if(hs==1u){
                dst[pos--]=((uint32_t)i<<16)|(uint32_t)j;
                i--;j--;
            }else if(hs==2u)state=1;
            else state=2;
        }else if(state==1){
            uint32_t es=(t>>2)&1u;
            j--;
            if(es==0u)state=0;
        }else{
            uint32_t fs=(t>>3)&1u;
            i--;
            if(fs==0u)state=0;
        }
    }
}

__device__ inline float warp_sum_f32(float x){
    #pragma unroll
    for(int off=16;off>0;off>>=1)x+=__shfl_xor_sync(0xffffffffu,x,off);
    return x;
}
__device__ inline int warp_sum_i32(int x){
    #pragma unroll
    for(int off=16;off>0;off>>=1)x+=__shfl_xor_sync(0xffffffffu,x,off);
    return x;
}
__device__ inline double warp_sum_f64(double x){
    #pragma unroll
    for(int off=16;off>0;off>>=1)x+=__shfl_xor_sync(0xffffffffu,x,off);
    return x;
}

__device__ float lddt3d_warp(const float* __restrict coords,const uint32_t* __restrict path,int maxL,int K,
                             const float* __restrict qnorm,uint64_t qoff,int lane){
    float sum=0.0f;
    int cnt=0;
    const float* txc=coords+(size_t)0*maxL;
    const float* tyc=coords+(size_t)1*maxL;
    const float* tzc=coords+(size_t)2*maxL;
    const float* qxc=coords+(size_t)3*maxL;
    const float* qyc=coords+(size_t)4*maxL;
    const float* qzc=coords+(size_t)5*maxL;
    for(int a=lane;a<K;a+=32){
        int qi=(int)(path[a]>>16);
        float xai=qxc[a],yai=qyc[a],zai=qzc[a];
        float xat=txc[a],yat=tyc[a],zat=tzc[a];
        int acc=0;
        for(int b=0;b<K;b++){
            if(b==a)continue;
            float dx=xai-qxc[b],dy=yai-qyc[b],dz=zai-qzc[b];
            float dq2=dx*dx+dy*dy+dz*dz;
            if(dq2>=225.0f)continue;
            float dq=sqrtf(dq2);
            if(dq>=15.0f)continue;
            float ex=xat-txc[b],ey=yat-tyc[b],ez=zat-tzc[b];
            float dt2=ex*ex+ey*ey+ez*ez;
            float dl=fabsf(dq-sqrtf(dt2));
            acc+=(dl<0.5f?1:0)+(dl<1.0f?1:0)+(dl<2.0f?1:0)+(dl<4.0f?1:0);
        }
        float v=0.25f*(float)acc*qnorm[qoff+(size_t)qi];
        if(v==v){sum+=v;cnt++;}
    }
    sum=warp_sum_f32(sum);
    cnt=warp_sum_i32(cnt);
    return cnt?sum/(float)cnt:0.0f;
}

__device__ inline void jacobi4_rotate_f32(float a[4][4],float v[4][4],int p,int q){
    float apq=a[p][q];
    if(apq==0.0f)return;
    float app=a[p][p],aqq=a[q][q];
    float tau=(aqq-app)/(2.0f*apq);
    float at=fabsf(tau);
    float t=(tau>=0.0f?1.0f:-1.0f)/(at+sqrtf(1.0f+tau*tau));
    if(tau==0.0f)t=1.0f;
    float c=rsqrtf(1.0f+t*t),s=t*c;
    float rowp[4],rowq[4];
    #pragma unroll
    for(int k=0;k<4;k++){
        float akp=a[k][p],akq=a[k][q];
        a[k][p]=c*akp-s*akq;
        a[k][q]=s*akp+c*akq;
    }
    #pragma unroll
    for(int k=0;k<4;k++){rowp[k]=a[p][k];rowq[k]=a[q][k];}
    #pragma unroll
    for(int k=0;k<4;k++){
        a[p][k]=c*rowp[k]-s*rowq[k];
        a[q][k]=s*rowp[k]+c*rowq[k];
    }
    #pragma unroll
    for(int k=0;k<4;k++){
        float vkp=v[k][p],vkq=v[k][q];
        v[k][p]=c*vkp-s*vkq;
        v[k][q]=s*vkp+c*vkq;
    }
}
__device__ inline void jacobi4_rotate_f64(double a[4][4],double v[4][4],int p,int q){
    double apq=a[p][q];
    if(apq==0.0)return;
    double app=a[p][p],aqq=a[q][q];
    double tau=(aqq-app)/(2.0*apq);
    double at=fabs(tau);
    double t=(tau>=0.0?1.0:-1.0)/(at+sqrt(1.0+tau*tau));
    if(tau==0.0)t=1.0;
    double c=1.0/sqrt(1.0+t*t),s=t*c;
    double rowp[4],rowq[4];
    for(int k=0;k<4;k++){
        double akp=a[k][p],akq=a[k][q];
        a[k][p]=c*akp-s*akq;
        a[k][q]=s*akp+c*akq;
    }
    for(int k=0;k<4;k++){rowp[k]=a[p][k];rowq[k]=a[q][k];}
    for(int k=0;k<4;k++){
        a[p][k]=c*rowp[k]-s*rowq[k];
        a[q][k]=s*rowp[k]+c*rowq[k];
    }
    for(int k=0;k<4;k++){
        double vkp=v[k][p],vkq=v[k][q];
        v[k][p]=c*vkp-s*vkq;
        v[k][q]=s*vkp+c*vkq;
    }
}
__device__ inline void jacobi4_largest_f64(const double nmat[4][4],float qout[4]){
    double a[4][4],v[4][4];
    for(int i=0;i<4;i++){
        for(int j=0;j<4;j++){a[i][j]=nmat[i][j];v[i][j]=(i==j)?1.0:0.0;}
    }
    #pragma unroll
    for(int sweep=0;sweep<8;sweep++){
        jacobi4_rotate_f64(a,v,0,1);jacobi4_rotate_f64(a,v,0,2);jacobi4_rotate_f64(a,v,0,3);
        jacobi4_rotate_f64(a,v,1,2);jacobi4_rotate_f64(a,v,1,3);jacobi4_rotate_f64(a,v,2,3);
    }
    int im=0;
    for(int i=1;i<4;i++)if(a[i][i]>a[im][im])im=i;
    double n2=0.0;
    double dq[4];
    for(int i=0;i<4;i++){dq[i]=v[i][im];n2+=dq[i]*dq[i];}
    if(!(n2>0.0)||!isfinite(n2)){
        qout[0]=1.0f;qout[1]=0.0f;qout[2]=0.0f;qout[3]=0.0f;
    }else{
        double inv=1.0/sqrt(n2);
        for(int i=0;i<4;i++)qout[i]=(float)(dq[i]*inv);
    }
}
// Fast FP32 Horn 4x4 Jacobi eigensolver with automatic FP64 fallback on small
// eigengaps, large off-diagonal residuals, or non-finite values.
__device__ inline bool jacobi4_largest_f32_checked(const float nmat[4][4],float qout[4]){
    float a[4][4],v[4][4];
    float scale=0.0f;
    #pragma unroll
    for(int i=0;i<4;i++){
        #pragma unroll
        for(int j=0;j<4;j++){
            float val=nmat[i][j];
            if(!isfinite(val))return false;
            a[i][j]=val;
            v[i][j]=(i==j)?1.0f:0.0f;
            float av=fabsf(val);
            if(av>scale)scale=av;
        }
    }
    if(!(scale>0.0f)){
        qout[0]=1.0f;qout[1]=0.0f;qout[2]=0.0f;qout[3]=0.0f;
        return true;
    }
    const float inv_scale=1.0f/scale;
    #pragma unroll
    for(int i=0;i<4;i++){
        #pragma unroll
        for(int j=0;j<4;j++)a[i][j]*=inv_scale;
    }
    for(int sweep=0;sweep<6;sweep++){
        float off=fmaxf(fmaxf(fabsf(a[0][1]),fabsf(a[0][2])),
                  fmaxf(fmaxf(fabsf(a[0][3]),fabsf(a[1][2])),
                        fmaxf(fabsf(a[1][3]),fabsf(a[2][3]))));
        if(off<1e-6f)break;
        jacobi4_rotate_f32(a,v,0,1);jacobi4_rotate_f32(a,v,0,2);jacobi4_rotate_f32(a,v,0,3);
        jacobi4_rotate_f32(a,v,1,2);jacobi4_rotate_f32(a,v,1,3);jacobi4_rotate_f32(a,v,2,3);
    }
    float rem=fmaxf(fmaxf(fabsf(a[0][1]),fabsf(a[0][2])),
              fmaxf(fmaxf(fabsf(a[0][3]),fabsf(a[1][2])),
                    fmaxf(fabsf(a[1][3]),fabsf(a[2][3]))));
    if(!isfinite(rem)||rem>1e-4f)return false;
    int im=0;
    float lam1=a[0][0],lam2=-1e30f;
    for(int i=1;i<4;i++){
        if(a[i][i]>lam1){lam2=lam1;lam1=a[i][i];im=i;}
        else if(a[i][i]>lam2)lam2=a[i][i];
    }
    // Fall back to FP64 when top two eigenvalues are nearly degenerate or residual is large relative to gap
    float gap=lam1-lam2;
    if(!(gap>=1e-3f)||rem>1e-4f*gap)return false;
    float n2=0.0f;
    #pragma unroll
    for(int i=0;i<4;i++){qout[i]=v[i][im];n2+=qout[i]*qout[i];}
    if(!(n2>0.0f)||!isfinite(n2))return false;
    float inv=rsqrtf(n2);
    #pragma unroll
    for(int i=0;i<4;i++)qout[i]*=inv;
    return true;
}

#ifdef ZEROP_WITH_TMALIGN
// Legacy (--rescore3d-legacy) GPU TM-align search. It follows the structure of TM-align's
// TMscore8_search and is compiled ONLY with -DZEROP_WITH_TMALIGN=ON. Default MIT builds
// contain none of it and reject --rescore3d-legacy.
__device__ void tm_fit_warp(const float* __restrict coords,int maxL,const int* __restrict sel,int n,int start,
                            int lane,float R[3][3],float t[3]){
    float sx=0.0f,sy=0.0f,sz=0.0f,su=0.0f,sv=0.0f,sw=0.0f;
    for(int z=lane;z<n;z+=32){
        int m=sel?sel[z]:start+z;
        sx+=coords[(size_t)0*maxL+m];sy+=coords[(size_t)1*maxL+m];sz+=coords[(size_t)2*maxL+m];
        su+=coords[(size_t)3*maxL+m];sv+=coords[(size_t)4*maxL+m];sw+=coords[(size_t)5*maxL+m];
    }
    sx=warp_sum_f32(sx);sy=warp_sum_f32(sy);sz=warp_sum_f32(sz);
    su=warp_sum_f32(su);sv=warp_sum_f32(sv);sw=warp_sum_f32(sw);
    float invn=n>0?1.0f/(float)n:0.0f;
    float cx=sx*invn,cy=sy*invn,cz=sz*invn,cu=su*invn,cv=sv*invn,cw=sw*invn;
    float b00=0.0f,b01=0.0f,b02=0.0f,b10=0.0f,b11=0.0f,b12=0.0f,b20=0.0f,b21=0.0f,b22=0.0f;
    for(int z=lane;z<n;z+=32){
        int m=sel?sel[z]:start+z;
        float x=coords[(size_t)0*maxL+m]-cx;
        float y=coords[(size_t)1*maxL+m]-cy;
        float zz=coords[(size_t)2*maxL+m]-cz;
        float u=coords[(size_t)3*maxL+m]-cu;
        float v=coords[(size_t)4*maxL+m]-cv;
        float w=coords[(size_t)5*maxL+m]-cw;
        b00+=u*x;b01+=u*y;b02+=u*zz;
        b10+=v*x;b11+=v*y;b12+=v*zz;
        b20+=w*x;b21+=w*y;b22+=w*zz;
    }
    b00=warp_sum_f32(b00);b01=warp_sum_f32(b01);b02=warp_sum_f32(b02);
    b10=warp_sum_f32(b10);b11=warp_sum_f32(b11);b12=warp_sum_f32(b12);
    b20=warp_sum_f32(b20);b21=warp_sum_f32(b21);b22=warp_sum_f32(b22);
    float qv[4]={1.0f,0.0f,0.0f,0.0f};
    int need_f64=0;
    if(lane==0){
        float nmat[4][4];
        nmat[0][0]=b00+b11+b22;
        nmat[0][1]=b21-b12;
        nmat[0][2]=b02-b20;
        nmat[0][3]=b10-b01;
        nmat[1][0]=nmat[0][1];
        nmat[1][1]=b00-b11-b22;
        nmat[1][2]=b01+b10;
        nmat[1][3]=b02+b20;
        nmat[2][0]=nmat[0][2];
        nmat[2][1]=nmat[1][2];
        nmat[2][2]=-b00+b11-b22;
        nmat[2][3]=b12+b21;
        nmat[3][0]=nmat[0][3];
        nmat[3][1]=nmat[1][3];
        nmat[3][2]=nmat[2][3];
        nmat[3][3]=-b00-b11+b22;
        if(!jacobi4_largest_f32_checked((const float (*)[4])nmat,qv))need_f64=1;
    }
    need_f64=__shfl_sync(0xffffffffu,need_f64,0);
    if(need_f64){
        double dsx=0.0,dsy=0.0,dsz=0.0,dsu=0.0,dsv=0.0,dsw=0.0;
        for(int z=lane;z<n;z+=32){
            int m=sel?sel[z]:start+z;
            dsx+=(double)coords[(size_t)0*maxL+m];dsy+=(double)coords[(size_t)1*maxL+m];dsz+=(double)coords[(size_t)2*maxL+m];
            dsu+=(double)coords[(size_t)3*maxL+m];dsv+=(double)coords[(size_t)4*maxL+m];dsw+=(double)coords[(size_t)5*maxL+m];
        }
        dsx=warp_sum_f64(dsx);dsy=warp_sum_f64(dsy);dsz=warp_sum_f64(dsz);
        dsu=warp_sum_f64(dsu);dsv=warp_sum_f64(dsv);dsw=warp_sum_f64(dsw);
        double dinvn=n>0?1.0/(double)n:0.0;
        double dcx=dsx*dinvn,dcy=dsy*dinvn,dcz=dsz*dinvn,dcu=dsu*dinvn,dcv=dsv*dinvn,dcw=dsw*dinvn;
        double db00=0.0,db01=0.0,db02=0.0,db10=0.0,db11=0.0,db12=0.0,db20=0.0,db21=0.0,db22=0.0;
        for(int z=lane;z<n;z+=32){
            int m=sel?sel[z]:start+z;
            double x=(double)coords[(size_t)0*maxL+m]-dcx;
            double y=(double)coords[(size_t)1*maxL+m]-dcy;
            double zz=(double)coords[(size_t)2*maxL+m]-dcz;
            double u=(double)coords[(size_t)3*maxL+m]-dcu;
            double v=(double)coords[(size_t)4*maxL+m]-dcv;
            double w=(double)coords[(size_t)5*maxL+m]-dcw;
            db00+=u*x;db01+=u*y;db02+=u*zz;
            db10+=v*x;db11+=v*y;db12+=v*zz;
            db20+=w*x;db21+=w*y;db22+=w*zz;
        }
        db00=warp_sum_f64(db00);db01=warp_sum_f64(db01);db02=warp_sum_f64(db02);
        db10=warp_sum_f64(db10);db11=warp_sum_f64(db11);db12=warp_sum_f64(db12);
        db20=warp_sum_f64(db20);db21=warp_sum_f64(db21);db22=warp_sum_f64(db22);
        if(lane==0){
            double nmat[4][4];
            nmat[0][0]=db00+db11+db22;
            nmat[0][1]=db21-db12;
            nmat[0][2]=db02-db20;
            nmat[0][3]=db10-db01;
            nmat[1][0]=nmat[0][1];
            nmat[1][1]=db00-db11-db22;
            nmat[1][2]=db01+db10;
            nmat[1][3]=db02+db20;
            nmat[2][0]=nmat[0][2];
            nmat[2][1]=nmat[1][2];
            nmat[2][2]=-db00+db11-db22;
            nmat[2][3]=db12+db21;
            nmat[3][0]=nmat[0][3];
            nmat[3][1]=nmat[1][3];
            nmat[3][2]=nmat[2][3];
            nmat[3][3]=-db00-db11+db22;
            bool finite=true;
            for(int ii=0;ii<4;ii++)for(int jj=0;jj<4;jj++)if(!isfinite(nmat[ii][jj]))finite=false;
            if(finite)jacobi4_largest_f64((const double (*)[4])nmat,qv);
            else{qv[0]=1.0f;qv[1]=0.0f;qv[2]=0.0f;qv[3]=0.0f;}
        }
        cx=(float)dcx;cy=(float)dcy;cz=(float)dcz;cu=(float)dcu;cv=(float)dcv;cw=(float)dcw;
    }
    #pragma unroll
    for(int z=0;z<4;z++)qv[z]=__shfl_sync(0xffffffffu,qv[z],0);
    float qw=qv[0],qxv=qv[1],qyv=qv[2],qzv=qv[3];
    float qn=qw*qw+qxv*qxv+qyv*qyv+qzv*qzv;
    if(!(qn>0.0f)||!isfinite(qn)){
        qw=1.0f;qxv=0.0f;qyv=0.0f;qzv=0.0f;qn=1.0f;
    }
    float invqn=1.0f/qn;
    float iw=qw*qw*invqn,ix=qxv*qxv*invqn,iy=qyv*qyv*invqn,iz=qzv*qzv*invqn;
    float xy=qxv*qyv*invqn,xz=qxv*qzv*invqn,yz=qyv*qzv*invqn,wx=qw*qxv*invqn,wy=qw*qyv*invqn,wz=qw*qzv*invqn;
    R[0][0]=iw+ix-iy-iz;R[0][1]=2.0f*(xy-wz);R[0][2]=2.0f*(xz+wy);
    R[1][0]=2.0f*(xy+wz);R[1][1]=iw-ix+iy-iz;R[1][2]=2.0f*(yz-wx);
    R[2][0]=2.0f*(xz-wy);R[2][1]=2.0f*(yz+wx);R[2][2]=iw-ix-iy+iz;
    t[0]=cu-R[0][0]*cx-R[0][1]*cy-R[0][2]*cz;
    t[1]=cv-R[1][0]*cx-R[1][1]*cy-R[1][2]*cz;
    t[2]=cw-R[2][0]*cx-R[2][1]*cy-R[2][2]*cz;
}

// Clean-room GPU rigid-body TM-score search following Horn (1987) quaternion
// superposition and Zhang & Skolnick (2004, 2005) fragment-seeded TM scoring.
__device__ int tm_compact_cut(const float* __restrict dist,int K,float cut2,int* __restrict sel,int lane){
    int ncut=0;
    for(int base=0;base<K;base+=32){
        int k=base+lane;
        bool take=(k<K&&isfinite(dist[k])&&dist[k]<cut2);
        uint32_t mask=__ballot_sync(0xffffffffu,take);
        int before=__popc(mask&((1u<<lane)-1u));
        if(take)sel[ncut+before]=k;
        ncut+=__popc(mask);
    }
    __threadfence_block();
    __syncwarp(0xffffffffu);
    return ncut;
}
__device__ int tm_rotate_score_warp(const float* __restrict coords,int maxL,int K,float d,
                                    int* __restrict sel,float* __restrict dist,
                                    float score_d8,float d0,const float R[3][3],const float t[3],int lane,
                                    float& score_out){
    float d2=d*d;
    float sd82=score_d8*score_d8;
    float invd02=1.0f/(d0*d0);
    float sum=0.0f;
    int ncut=0;
    int finite_cnt=0;
    for(int base=0;base<K;base+=32){
        int k=base+lane;
        bool valid=k<K;
        bool take=false;
        bool is_fin=false;
        float di=0.0f;
        if(valid){
            float x=coords[(size_t)0*maxL+k],y=coords[(size_t)1*maxL+k],z=coords[(size_t)2*maxL+k];
            float rx=R[0][0]*x+R[0][1]*y+R[0][2]*z+t[0];
            float ry=R[1][0]*x+R[1][1]*y+R[1][2]*z+t[1];
            float rz=R[2][0]*x+R[2][1]*y+R[2][2]*z+t[2];
            float dx=rx-coords[(size_t)3*maxL+k],dy=ry-coords[(size_t)4*maxL+k],dz=rz-coords[(size_t)5*maxL+k];
            di=dx*dx+dy*dy+dz*dz;
            dist[k]=di;
            is_fin=isfinite(di);
            take=(is_fin&&di<d2);
            if(is_fin&&di<sd82)sum+=1.0f/(1.0f+di*invd02);
        }
        uint32_t mask=__ballot_sync(0xffffffffu,take);
        finite_cnt+=__popc(__ballot_sync(0xffffffffu,is_fin));
        int before=__popc(mask&((1u<<lane)-1u));
        if(take)sel[ncut+before]=k;
        ncut+=__popc(mask);
    }
    __threadfence_block();
    __syncwarp(0xffffffffu);
    sum=warp_sum_f32(sum);
    int widen_step=0;
    while(ncut<3&&K>3&&finite_cnt>=3&&widen_step<256){
        widen_step++;
        double dinc=(double)d+(double)widen_step*0.5;
        float cut2=(float)(dinc*dinc);
        ncut=tm_compact_cut(dist,K,cut2,sel,lane);
    }
    score_out=sum/(float)K;
    return ncut;
}

__device__ float tm_search_warp(float* __restrict coords,int maxL,int K,
                                float d_search,float score_d8,float d0,
                                float* __restrict dist,int* __restrict cur,int* __restrict prev,int lane){
    float score_max=-1.0f,score=0.0f;
    float R[3][3],t[3];
    const int max_refine=20,max_scales=6;
    int frag_lens[max_scales];
    int min_frag=(K<4)?K:4;
    int n_scales=0,sc=0;
    for(;sc<max_scales-1;sc++){
        n_scales++;
        frag_lens[sc]=K>>sc;
        if(frag_lens[sc]<=min_frag){frag_lens[sc]=min_frag;break;}
    }
    if(sc==max_scales-1){n_scales++;frag_lens[sc]=min_frag;}
    for(int si=0;si<n_scales;si++){
        int frag_len=frag_lens[si];
        int last_start=K-frag_len;
        int start_idx=0;
        while(true){
            tm_fit_warp(coords,maxL,nullptr,frag_len,start_idx,lane,R,t);
            float d=d_search-1.0f;
            int n_cut=tm_rotate_score_warp(coords,maxL,K,d,cur,dist,score_d8,d0,R,t,lane,score);
            if(score>score_max)score_max=score;
            d=d_search+1.0f;
            for(int it=0;it<max_refine;it++){
                int ka=n_cut;
                for(int z=lane;z<ka;z+=32)prev[z]=cur[z];
                __threadfence_block();
                __syncwarp(0xffffffffu);
                tm_fit_warp(coords,maxL,cur,ka,0,lane,R,t);
                n_cut=tm_rotate_score_warp(coords,maxL,K,d,cur,dist,score_d8,d0,R,t,lane,score);
                if(score>score_max)score_max=score;
                bool same=(n_cut==ka);
                if(same){
                    bool diff=false;
                    for(int z=lane;z<n_cut;z+=32)if(cur[z]!=prev[z])diff=true;
                    if(__any_sync(0xffffffffu,diff))same=false;
                }
                if(same)break;
            }
            if(start_idx<last_start){
                start_idx+=40;
                if(start_idx>last_start)start_idx=last_start;
            }else break;
        }
    }
    return score_max;
}

__device__ inline void tm_params_fast(int normLen,float& d0,float& d0_search,float& score_d8){
    float base=(normLen<=19)?0.168f:(1.24f*cbrtf((float)normLen-15.0f)-1.8f);
    d0=0.8f+base;
    d0_search=fminf(8.0f,fmaxf(4.5f,d0));
    score_d8=1.5f*powf((float)normLen,0.3f)+3.5f;
}
__device__ inline float tm_params_std(int normLen){
    if(normLen<=21)return 0.5f;
    float d0=1.24f*cbrtf((float)normLen-15.0f)-1.8f;
    return fmaxf(0.5f,d0);
}
#endif  // ZEROP_WITH_TMALIGN

// ===================== Stage-3 default score: sw * sqrt(TM_ms * lrLDDT) (pure MIT) =====================
// lDDT (identical arithmetic to lddt3d_warp) plus long-range lDDT over query pairs with |qi-qj| >= 12.
// qlr[2*i] = 1/#long-range contacts of query residue i (inf if none); qlr[2*qoff+1] = #long-range pairs of the query.
// A query with no long-range pair falls back to all-pair lDDT.
__device__ float lddt3d_lr_warp(const float* __restrict coords,const uint32_t* __restrict path,int maxL,int K,
                                const float* __restrict qnorm,const float* __restrict qlr,uint64_t qoff,int lane,
                                float& out_lr){
    float sum=0.0f,sum_lr=0.0f;
    int cnt=0,cnt_lr=0;
    const float* txc=coords+(size_t)0*maxL;
    const float* tyc=coords+(size_t)1*maxL;
    const float* tzc=coords+(size_t)2*maxL;
    const float* qxc=coords+(size_t)3*maxL;
    const float* qyc=coords+(size_t)4*maxL;
    const float* qzc=coords+(size_t)5*maxL;
    for(int a=lane;a<K;a+=32){
        int qi=(int)(path[a]>>16);
        float xai=qxc[a],yai=qyc[a],zai=qzc[a];
        float xat=txc[a],yat=tyc[a],zat=tzc[a];
        int acc=0,acc_lr=0;
        for(int b=0;b<K;b++){
            if(b==a)continue;
            float dx=xai-qxc[b],dy=yai-qyc[b],dz=zai-qzc[b];
            float dq2=dx*dx+dy*dy+dz*dz;
            if(dq2>=225.0f)continue;
            float dq=sqrtf(dq2);
            if(dq>=15.0f)continue;
            float ex=xat-txc[b],ey=yat-tyc[b],ez=zat-tzc[b];
            float dt2=ex*ex+ey*ey+ez*ez;
            float dl=fabsf(dq-sqrtf(dt2));
            int th=(dl<0.5f?1:0)+(dl<1.0f?1:0)+(dl<2.0f?1:0)+(dl<4.0f?1:0);
            acc+=th;
            int sep=abs(qi-(int)(path[b]>>16));
            if(sep>=12)acc_lr+=th;
        }
        float v=0.25f*(float)acc*qnorm[qoff+(size_t)qi];
        if(v==v){sum+=v;cnt++;}
        float vl=0.25f*(float)acc_lr*qlr[2u*(qoff+(size_t)qi)];
        if(vl==vl){sum_lr+=vl;cnt_lr++;}
    }
    sum=warp_sum_f32(sum);cnt=warp_sum_i32(cnt);
    sum_lr=warp_sum_f32(sum_lr);cnt_lr=warp_sum_i32(cnt_lr);
    float lddt=cnt?sum/(float)cnt:0.0f;
    float n_lr_pairs=qlr[2u*qoff+1u];
    out_lr=(n_lr_pairs>0.5f)?(cnt_lr?sum_lr/(float)cnt_lr:0.0f):lddt;
    return lddt;
}

__device__ inline void horn_nmat(const float b[9],float n[4][4]){
    n[0][0]=b[0]+b[4]+b[8];n[0][1]=b[7]-b[5];n[0][2]=b[2]-b[6];n[0][3]=b[3]-b[1];
    n[1][0]=n[0][1];n[1][1]=b[0]-b[4]-b[8];n[1][2]=b[1]+b[3];n[1][3]=b[2]+b[6];
    n[2][0]=n[0][2];n[2][1]=n[1][2];n[2][2]=-b[0]+b[4]-b[8];n[2][3]=b[5]+b[7];
    n[3][0]=n[0][3];n[3][1]=n[1][3];n[3][2]=n[2][3];n[3][3]=-b[0]-b[4]+b[8];
}
__device__ inline bool fp_finite6(const float* __restrict coords,int maxL,int k){
    return isfinite(coords[k])&&isfinite(coords[(size_t)maxL+k])&&isfinite(coords[(size_t)2*maxL+k])&&
           isfinite(coords[(size_t)3*maxL+k])&&isfinite(coords[(size_t)4*maxL+k])&&isfinite(coords[(size_t)5*maxL+k]);
}
// Weighted proper-rotation (det=+1) Kabsch via Horn quaternions over k in [k0,k1).
// w==nullptr -> uniform weights. FP32 with FP64 fallback (same policy as tm_fit_warp). Maps target -> query.
__device__ void wfit_warp(const float* __restrict coords,int maxL,const float* __restrict w,int k0,int k1,
                          int lane,float R[3][3],float t[3]){
    float sW=0.0f,sx=0.0f,sy=0.0f,sz=0.0f,su=0.0f,sv=0.0f,sw_=0.0f;
    for(int k=k0+lane;k<k1;k+=32){
        if(!fp_finite6(coords,maxL,k))continue;
        float wk=w?w[k]:1.0f;
        if(!(wk>0.0f))continue;
        sW+=wk;
        sx+=wk*coords[k];sy+=wk*coords[(size_t)maxL+k];sz+=wk*coords[(size_t)2*maxL+k];
        su+=wk*coords[(size_t)3*maxL+k];sv+=wk*coords[(size_t)4*maxL+k];sw_+=wk*coords[(size_t)5*maxL+k];
    }
    sW=warp_sum_f32(sW);sx=warp_sum_f32(sx);sy=warp_sum_f32(sy);sz=warp_sum_f32(sz);
    su=warp_sum_f32(su);sv=warp_sum_f32(sv);sw_=warp_sum_f32(sw_);
    float iW=(sW>0.0f)?1.0f/sW:0.0f;
    float cx=sx*iW,cy=sy*iW,cz=sz*iW,cu=su*iW,cv=sv*iW,cw=sw_*iW;
    float b[9]={0,0,0,0,0,0,0,0,0};
    for(int k=k0+lane;k<k1;k+=32){
        if(!fp_finite6(coords,maxL,k))continue;
        float wk=w?w[k]:1.0f;
        if(!(wk>0.0f))continue;
        wk*=iW;
        float x=coords[k]-cx,y=coords[(size_t)maxL+k]-cy,zz=coords[(size_t)2*maxL+k]-cz;
        float u=coords[(size_t)3*maxL+k]-cu,v=coords[(size_t)4*maxL+k]-cv,ww=coords[(size_t)5*maxL+k]-cw;
        b[0]+=wk*u*x;b[1]+=wk*u*y;b[2]+=wk*u*zz;
        b[3]+=wk*v*x;b[4]+=wk*v*y;b[5]+=wk*v*zz;
        b[6]+=wk*ww*x;b[7]+=wk*ww*y;b[8]+=wk*ww*zz;
    }
    #pragma unroll
    for(int i=0;i<9;i++)b[i]=warp_sum_f32(b[i]);
    float qv[4]={1.0f,0.0f,0.0f,0.0f};
    int need_f64=0;
    if(lane==0&&sW>0.0f){
        float nm[4][4];
        horn_nmat(b,nm);
        if(!jacobi4_largest_f32_checked((const float (*)[4])nm,qv))need_f64=1;
    }
    need_f64=__shfl_sync(0xffffffffu,need_f64,0);
    if(need_f64){
        double dW=0.0,dx_=0.0,dy_=0.0,dz_=0.0,du=0.0,dv=0.0,dw=0.0;
        for(int k=k0+lane;k<k1;k+=32){
            if(!fp_finite6(coords,maxL,k))continue;
            double wk=w?(double)w[k]:1.0;
            if(!(wk>0.0))continue;
            dW+=wk;
            dx_+=wk*coords[k];dy_+=wk*coords[(size_t)maxL+k];dz_+=wk*coords[(size_t)2*maxL+k];
            du+=wk*coords[(size_t)3*maxL+k];dv+=wk*coords[(size_t)4*maxL+k];dw+=wk*coords[(size_t)5*maxL+k];
        }
        dW=warp_sum_f64(dW);dx_=warp_sum_f64(dx_);dy_=warp_sum_f64(dy_);dz_=warp_sum_f64(dz_);
        du=warp_sum_f64(du);dv=warp_sum_f64(dv);dw=warp_sum_f64(dw);
        double diW=(dW>0.0)?1.0/dW:0.0;
        double dcx=dx_*diW,dcy=dy_*diW,dcz=dz_*diW,dcu=du*diW,dcv=dv*diW,dcw=dw*diW;
        double db[9]={0,0,0,0,0,0,0,0,0};
        for(int k=k0+lane;k<k1;k+=32){
            if(!fp_finite6(coords,maxL,k))continue;
            double wk=w?(double)w[k]:1.0;
            if(!(wk>0.0))continue;
            wk*=diW;
            double x=coords[k]-dcx,y=coords[(size_t)maxL+k]-dcy,zz=coords[(size_t)2*maxL+k]-dcz;
            double u=coords[(size_t)3*maxL+k]-dcu,v=coords[(size_t)4*maxL+k]-dcv,ww=coords[(size_t)5*maxL+k]-dcw;
            db[0]+=wk*u*x;db[1]+=wk*u*y;db[2]+=wk*u*zz;
            db[3]+=wk*v*x;db[4]+=wk*v*y;db[5]+=wk*v*zz;
            db[6]+=wk*ww*x;db[7]+=wk*ww*y;db[8]+=wk*ww*zz;
        }
        #pragma unroll
        for(int i=0;i<9;i++)db[i]=warp_sum_f64(db[i]);
        if(lane==0){
            double nm[4][4];
            nm[0][0]=db[0]+db[4]+db[8];nm[0][1]=db[7]-db[5];nm[0][2]=db[2]-db[6];nm[0][3]=db[3]-db[1];
            nm[1][0]=nm[0][1];nm[1][1]=db[0]-db[4]-db[8];nm[1][2]=db[1]+db[3];nm[1][3]=db[2]+db[6];
            nm[2][0]=nm[0][2];nm[2][1]=nm[1][2];nm[2][2]=-db[0]+db[4]-db[8];nm[2][3]=db[5]+db[7];
            nm[3][0]=nm[0][3];nm[3][1]=nm[1][3];nm[3][2]=nm[2][3];nm[3][3]=-db[0]-db[4]+db[8];
            bool fin=true;
            for(int i=0;i<4;i++)for(int j=0;j<4;j++)if(!isfinite(nm[i][j]))fin=false;
            if(fin)jacobi4_largest_f64((const double (*)[4])nm,qv);
            else{qv[0]=1.0f;qv[1]=0.0f;qv[2]=0.0f;qv[3]=0.0f;}
        }
        cx=(float)dcx;cy=(float)dcy;cz=(float)dcz;cu=(float)dcu;cv=(float)dcv;cw=(float)dcw;
    }
    #pragma unroll
    for(int z=0;z<4;z++)qv[z]=__shfl_sync(0xffffffffu,qv[z],0);
    float qw=qv[0],qx=qv[1],qy=qv[2],qz=qv[3];
    float qn=qw*qw+qx*qx+qy*qy+qz*qz;
    if(!(qn>0.0f)||!isfinite(qn)){qw=1.0f;qx=0.0f;qy=0.0f;qz=0.0f;qn=1.0f;}
    float iq=1.0f/qn;
    float iw=qw*qw*iq,ix=qx*qx*iq,iy=qy*qy*iq,iz=qz*qz*iq;
    float xy=qx*qy*iq,xz=qx*qz*iq,yz=qy*qz*iq,wx=qw*qx*iq,wy=qw*qy*iq,wz=qw*qz*iq;
    R[0][0]=iw+ix-iy-iz;R[0][1]=2.0f*(xy-wz);R[0][2]=2.0f*(xz+wy);
    R[1][0]=2.0f*(xy+wz);R[1][1]=iw-ix+iy-iz;R[1][2]=2.0f*(yz-wx);
    R[2][0]=2.0f*(xz-wy);R[2][1]=2.0f*(yz+wx);R[2][2]=iw-ix-iy+iz;
    t[0]=cu-R[0][0]*cx-R[0][1]*cy-R[0][2]*cz;
    t[1]=cv-R[1][0]*cx-R[1][1]*cy-R[1][2]*cz;
    t[2]=cw-R[2][0]*cx-R[2][1]*cy-R[2][2]*cz;
}
// Score all aligned pairs and write the weights for the next full-path fit.
__device__ float teval_warp(const float* __restrict coords,int maxL,int K,const float R[3][3],const float t[3],
                            float invd02,float* __restrict w,int lane){
    float sum=0.0f;
    for(int k=lane;k<K;k+=32){
        float x=coords[k],y=coords[(size_t)maxL+k],z=coords[(size_t)2*maxL+k];
        float rx=R[0][0]*x+R[0][1]*y+R[0][2]*z+t[0]-coords[(size_t)3*maxL+k];
        float ry=R[1][0]*x+R[1][1]*y+R[1][2]*z+t[1]-coords[(size_t)4*maxL+k];
        float rz=R[2][0]*x+R[2][1]*y+R[2][2]*z+t[2]-coords[(size_t)5*maxL+k];
        float r2=rx*rx+ry*ry+rz*rz;
        float g=0.0f;
        if(isfinite(r2))g=1.0f/(1.0f+r2*invd02);
        sum+=g;
        w[k]=g*g;
    }
    __syncwarp(0xffffffffu);
    return warp_sum_f32(sum);
}
__device__ float tm_ms_warp(const float* __restrict coords,int maxL,int K,int span,
                            float* __restrict weights,int lane){
    const double d0=zerop::tm_detail::span_d0(span);
    const float invd02=(float)(1.0/(d0*d0));
    float best=0.0f;
    float R[3][3],t[3];
    zerop::tm_detail::SeedWindows seed(K);
    do{
        wfit_warp(coords,maxL,nullptr,seed.begin,seed.begin+seed.width,lane,R,t);
        best=fmaxf(best,teval_warp(coords,maxL,K,R,t,invd02,weights,lane));
        for(int it=0;it<2;it++){
            wfit_warp(coords,maxL,weights,0,K,lane,R,t);
            best=fmaxf(best,teval_warp(coords,maxL,K,R,t,invd02,weights,lane));
        }
        if(best>=span)return 1.0f;
    }while(seed.next());
    return best/(float)span;
}

__global__ void metrics3d_kernel(const GpuJob* __restrict jobs,int njobs,
                                 const float* __restrict scores1d,
                                 const uint32_t* __restrict path,const uint64_t* __restrict path_offsets,
                                 const uint32_t* __restrict path_len,
                                 const float* __restrict qca,const float* __restrict tca,
                                 const float* __restrict qnorm,const float* __restrict qlr,
                                 int tm_fast1,int legacy,int maxL,uint8_t* __restrict tm_scratch,size_t tm_stride,
                                 Rescore3DResult* __restrict out){
    int lane=threadIdx.x,wid=threadIdx.y;
    int warp_global=blockIdx.x*WARPS_PER_CTA+wid;
    int warp_count=gridDim.x*WARPS_PER_CTA;
    for(int ji=warp_global;ji<njobs;ji+=warp_count){
        GpuJob job=jobs[ji];
        int K=(int)path_len[ji];
        float s1=scores1d[ji];
        float lddt=0.0f,lr=0.0f,tmv=0.0f;
        if(K>=2){
            const uint32_t* pp=path+path_offsets[ji];
            uint8_t* ws=tm_scratch+(size_t)warp_global*tm_stride;
            float* coords=(float*)ws;
            float* dist=coords+(size_t)6*maxL;
#ifdef ZEROP_WITH_TMALIGN
            int* cur=(int*)(dist+maxL);
            int* prev=cur+maxL;
#endif
            const size_t qb=(size_t)job.q_res_off*3u,tb=(size_t)job.t_res_off*3u;
            for(int k=lane;k<K;k+=32){
                uint32_t pv=pp[k];
                int qi=(int)(pv>>16),ti=(int)(pv&65535u);
                coords[(size_t)0*maxL+k]=tca[tb+(size_t)ti];
                coords[(size_t)1*maxL+k]=tca[tb+(size_t)job.tL+(size_t)ti];
                coords[(size_t)2*maxL+k]=tca[tb+(size_t)2u*job.tL+(size_t)ti];
                coords[(size_t)3*maxL+k]=qca[qb+(size_t)qi];
                coords[(size_t)4*maxL+k]=qca[qb+(size_t)job.qL+(size_t)qi];
                coords[(size_t)5*maxL+k]=qca[qb+(size_t)2u*job.qL+(size_t)qi];
            }
            __syncwarp(0xffffffffu);
            if(legacy)lddt=lddt3d_warp(coords,pp,maxL,K,qnorm,job.q_res_off,lane);
            else lddt=lddt3d_lr_warp(coords,pp,maxL,K,qnorm,qlr,job.q_res_off,lane,lr);
            if(K>=3){
                float tx0=coords[(size_t)0*maxL],ty0=coords[(size_t)1*maxL],tz0=coords[(size_t)2*maxL];
                float qx0=coords[(size_t)3*maxL],qy0=coords[(size_t)4*maxL],qz0=coords[(size_t)5*maxL];
                if(!isfinite(tx0)||!isfinite(ty0)||!isfinite(tz0)){tx0=0.0f;ty0=0.0f;tz0=0.0f;}
                if(!isfinite(qx0)||!isfinite(qy0)||!isfinite(qz0)){qx0=0.0f;qy0=0.0f;qz0=0.0f;}
                for(int k=lane;k<K;k+=32){
                    coords[(size_t)0*maxL+k]-=tx0;
                    coords[(size_t)1*maxL+k]-=ty0;
                    coords[(size_t)2*maxL+k]-=tz0;
                    coords[(size_t)3*maxL+k]-=qx0;
                    coords[(size_t)4*maxL+k]-=qy0;
                    coords[(size_t)5*maxL+k]-=qz0;
                }
                __syncwarp(0xffffffffu);
                uint32_t pfirst=pp[0],plast=pp[K-1];
                int qspan=(int)(plast>>16)-(int)(pfirst>>16);
                int tspan=(int)(plast&65535u)-(int)(pfirst&65535u);
                int normLen=min(qspan,tspan);
                if(normLen<1)normLen=1;
#ifdef ZEROP_WITH_TMALIGN
                if(legacy){
                    float d0_fast,d0_search,score_d8;
                    tm_params_fast(normLen,d0_fast,d0_search,score_d8);
                    float best_fast=tm_search_warp(coords,maxL,K,d0_search,score_d8,d0_fast,dist,cur,prev,lane);
                    double tm_det=(double)best_fast*(double)K/(double)normLen;
                    double tmout=tm_det;
                    if(!tm_fast1){
                        float d0_std=tm_params_std(normLen);
                        float best_std=tm_search_warp(coords,maxL,K,d0_std,score_d8,d0_std,dist,cur,prev,lane);
                        double tm_std=(double)best_std*(double)K/(double)normLen;
                        tmout=(tm_std>tm_det)?tm_std:tm_det;
                    }
                    tmv=(float)tmout;
                }else{
                    tmv=tm_ms_warp(coords,maxL,K,normLen,dist,lane);
                }
#else
                (void)tm_fast1;
                tmv=tm_ms_warp(coords,maxL,K,normLen,dist,lane);
#endif
            }
        }
        if(lane==0){
            Rescore3DResult r;
            r.lddt=legacy?lddt:lr;
            r.tm=tmv;
            r.path_len=(uint32_t)K;
            if(K==0)r.score=s1;
            else if(legacy){
                float metric_prod=fmaxf(0.0f,lddt)*(float)fmax((double)tmv,0.0);
                r.score=s1*(float)sqrt((double)metric_prod);
            }else r.score=s1*(float)sqrt((double)fminf(1.0f,fmaxf(0.0f,lr)*fmaxf(0.0f,tmv)));
            if(!isfinite(r.score))r.score=0.0f;
            if(!isfinite(r.lddt))r.lddt=0.0f;
            if(!isfinite(r.tm))r.tm=0.0f;
            out[ji]=r;
        }
        __syncwarp(0xffffffffu);
    }
}


__global__ void compact_flagged_kernel(const SWResult* __restrict results,int njobs,
                                       int* __restrict indices,int* __restrict count) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if(idx>=njobs)return;
    if((results[idx].flags&V2_REPLAY_FLAG)!=0u) {
        int pos=atomicAdd(count,1);
        indices[pos]=idx;
    }
}

__global__ void packed_scale_norm_scan_kernel(const PackedResidue* __restrict residues,uint64_t n,
                                              uint32_t* __restrict max_bits) {
    uint64_t stride=(uint64_t)gridDim.x*blockDim.x;
    uint32_t best=0;
    for(uint64_t idx=(uint64_t)blockIdx.x*blockDim.x+threadIdx.x;idx<n;idx+=stride) {
        const PackedResidue* r=residues+idx;
        const uint32_t* w=reinterpret_cast<const uint32_t*>(r->feat);
        int sumsq=0;
        #pragma unroll
        for(int z=0;z<14;z++)sumsq=__dp4a((int)w[z],(int)w[z],sumsq);
        float sn=sqrtf((float)sumsq)*fabsf(r->rscale);
        if(isfinite(sn)) {
            uint32_t bits=__float_as_uint(sn);
            if(bits>best)best=bits;
        }
    }
    #pragma unroll
    for(int off=16;off>0;off>>=1) {
        uint32_t other=__shfl_xor_sync(0xffffffffu,best,off);
        if(other>best)best=other;
    }
    if((threadIdx.x&31)==0&&best!=0u)atomicMax(max_bits,best);
}

struct Stage1Selector{
    int B=0,K=0,tilecap=0,ldc=0,D0=0;
    DevBuf qemb,scores,self,keys_in,vals_in,keys_out,vals_out,run_keys[2],run_vals[2],counts,offsets,cubtmp;
    size_t cubbytes=0;bool ping=false;MemTracker* tr=nullptr;

    static size_t query_cub_bytes(int b,int tile_cap){
        size_t bytes=0;
        CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(nullptr,bytes,
            (const uint64_t*)nullptr,(uint64_t*)nullptr,(const uint32_t*)nullptr,(uint32_t*)nullptr,
            (int64_t)b*(int64_t)tile_cap,b,(const int*)nullptr,(const int*)nullptr,0,64,nullptr));
        return std::max<size_t>(bytes,1);
    }
    static uint64_t estimate_bytes(int b,int k,int tile_cap,int d0,size_t cub_bytes){
        int ldc=(tile_cap+7)&~7;
        uint64_t total=0;
        total+=(uint64_t)b*d0*sizeof(uint16_t);
        total+=(uint64_t)b*ldc*sizeof(float);
        total+=(uint64_t)b*sizeof(int);
        total+=(uint64_t)b*tile_cap*(sizeof(uint64_t)+sizeof(uint32_t))*2u;
        if(k>0)total+=(uint64_t)b*k*(sizeof(uint64_t)+sizeof(uint32_t))*2u;
        total+=(uint64_t)b*sizeof(int)+(uint64_t)(b+1)*sizeof(int);
        total+=(uint64_t)cub_bytes;
        return total;
    }
    void init(MemTracker* tracker,int b,int k,int tile_cap,int d0){
        tr=tracker;B=b;K=k;tilecap=tile_cap;D0=d0;ldc=(tilecap+7)&~7;
        qemb.tr=scores.tr=self.tr=keys_in.tr=vals_in.tr=keys_out.tr=vals_out.tr=counts.tr=offsets.tr=cubtmp.tr=tr;
        for(int z=0;z<2;z++){run_keys[z].tr=tr;run_vals[z].tr=tr;}
        qemb.reset((size_t)B*D0*sizeof(uint16_t));scores.reset((size_t)B*ldc*sizeof(float));
        self.reset((size_t)B*sizeof(int));
        keys_in.reset((size_t)B*tilecap*sizeof(uint64_t));vals_in.reset((size_t)B*tilecap*sizeof(uint32_t));
        keys_out.reset((size_t)B*tilecap*sizeof(uint64_t));vals_out.reset((size_t)B*tilecap*sizeof(uint32_t));
        if(K>0)for(int z=0;z<2;z++){run_keys[z].reset((size_t)B*K*sizeof(uint64_t));run_vals[z].reset((size_t)B*K*sizeof(uint32_t));}
        counts.reset((size_t)B*sizeof(int));offsets.reset((size_t)(B+1)*sizeof(int));
        cubbytes=query_cub_bytes(B,tilecap);cubtmp.reset(cubbytes);
    }
    void reset_batch(int b){ping=false;CUDA_CHECK(cudaMemset(counts.p,0,(size_t)b*sizeof(int)));}
    void upload_offsets(int b,int tile_n){
        std::vector<int> ho((size_t)b+1);for(int i=0;i<=b;i++)ho[i]=i*tile_n;
        memcpy_h2d(offsets.p,ho.data(),(size_t)(b+1)*sizeof(int),tr);
    }
    void score_tile_tier0(cublasHandle_t blas,const uint16_t* target_tile,
                          int tile_n,int b,bool exact_stage1,double& gemm_s){
        auto t0=std::chrono::steady_clock::now();const float one=1.0f,zero=0.0f;
        int items=tile_n*b,threads=256,blocks=(items+threads-1)/threads;
        if(!exact_stage1){
            cublasStatus_t st=cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,tile_n,b,D0,&one,
                target_tile,CUDA_R_16F,D0,qemb.as<uint16_t>(),CUDA_R_16F,D0,&zero,
                scores.as<float>(),CUDA_R_32F,ldc,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT);
            if(st!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cublasGemmEx failed");
        }else{
            exact_stage1_dot_kernel<<<blocks,threads>>>(target_tile,qemb.as<uint16_t>(),scores.as<float>(),tile_n,b,ldc,D0);
            CUDA_CHECK(cudaGetLastError());
        }
        CUDA_CHECK(cudaDeviceSynchronize());auto t1=std::chrono::steady_clock::now();
        gemm_s+=std::chrono::duration<double>(t1-t0).count();
    }
    void select_tile(const uint32_t* target_len,int tile_n,int b,uint32_t target0,double& select_s){
        auto t1=std::chrono::steady_clock::now();
        int items=tile_n*b,threads=256,blocks=(items+threads-1)/threads;
        make_stage1_keys_kernel<<<blocks,threads>>>(scores.as<float>(),target_len,self.as<int>(),
            keys_in.as<uint64_t>(),vals_in.as<uint32_t>(),tile_n,b,ldc,target0);
        CUDA_CHECK(cudaGetLastError());upload_offsets(b,tile_n);
        CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(cubtmp.p,cubbytes,keys_in.as<uint64_t>(),keys_out.as<uint64_t>(),
            vals_in.as<uint32_t>(),vals_out.as<uint32_t>(),items,b,offsets.as<int>(),offsets.as<int>()+1,0,64,nullptr));
        if(K>0){
            const uint64_t* ck=run_keys[ping?1:0].as<uint64_t>();const uint32_t* cv=run_vals[ping?1:0].as<uint32_t>();
            uint64_t* ok=run_keys[ping?0:1].as<uint64_t>();uint32_t* ov=run_vals[ping?0:1].as<uint32_t>();
            merge_topk_kernel<<<b,256>>>(ck,cv,keys_out.as<uint64_t>(),vals_out.as<uint32_t>(),ok,ov,counts.as<int>(),b,tile_n,K);
            CUDA_CHECK(cudaGetLastError());ping=!ping;
        }
        CUDA_CHECK(cudaDeviceSynchronize());auto t2=std::chrono::steady_clock::now();
        select_s+=std::chrono::duration<double>(t2-t1).count();
    }
    void process_tile(cublasHandle_t blas,const uint16_t* target_tile,const uint32_t* target_len,
                      int tile_n,int b,uint32_t target0,bool exact_stage1,double& gemm_s,double& select_s){
        score_tile_tier0(blas,target_tile,tile_n,b,exact_stage1,gemm_s);
        select_tile(target_len,tile_n,b,target0,select_s);
    }
    void download(int b,std::vector<uint32_t>& vals,std::vector<int>& cnt){
        vals.assign((size_t)b*std::max(K,0),0);cnt.assign((size_t)b,0);if(K<=0)return;
        memcpy_d2h(cnt.data(),counts.p,(size_t)b*sizeof(int));
        memcpy_d2h(vals.data(),run_vals[ping?1:0].as<uint32_t>(),(size_t)b*K*sizeof(uint32_t));
    }
    void download_with_keys(int b,std::vector<uint64_t>& keys,std::vector<uint32_t>& vals,std::vector<int>& cnt){
        keys.assign((size_t)b*std::max(K,0),UINT64_MAX);
        vals.assign((size_t)b*std::max(K,0),0);cnt.assign((size_t)b,0);if(K<=0)return;
        memcpy_d2h(cnt.data(),counts.p,(size_t)b*sizeof(int));
        memcpy_d2h(keys.data(),run_keys[ping?1:0].as<uint64_t>(),(size_t)b*K*sizeof(uint64_t));
        memcpy_d2h(vals.data(),run_vals[ping?1:0].as<uint32_t>(),(size_t)b*K*sizeof(uint32_t));
    }
    void download_tile(int b,int tile_n,std::vector<uint64_t>& keys,std::vector<uint32_t>& vals){
        keys.assign((size_t)b*tile_n,0);vals.assign((size_t)b*tile_n,0);
        memcpy_d2h(keys.data(),keys_out.p,(size_t)b*tile_n*sizeof(uint64_t));
        memcpy_d2h(vals.data(),vals_out.p,(size_t)b*tile_n*sizeof(uint32_t));
    }
};

struct Options{
    std::string q_input,t_prefix,out_path,out_bin_prefix,timing_json,exclude_name,prec="int8",kernel="auto";
    std::string stage1_mode="tier0",diag_dump_signs,diag_null_list,diag_dump_scores,diag_save_index,diag_load_index;
    bool stage1_only=false,diag_znorm=false,conf_weight=false;
    bool diag_empirical=false,diag_ternary=false,diag_top3=false;
    int topk=1000,max_out=1000,sort_hits=1,gpu=0,batch_q=64,shard_id=0,num_shards=1;
    int stage1_min_k=0,stage1_max_k=0;
    int diag_w=8,diag_d=512,diag_bits=1,diag_qstride=2,diag_tstride=3,diag_band=0,diag_top2_band=32;
    int diag_rev=0,diag_null_n=10000;
    uint64_t diag_seed=20261204;
    float diag_tau=2.5f;
    bool diag_flag_set=false,batch_q_set=false,diag_trust_sidecars=false;
    bool topk_set=false,maxout_set=false,dense=false,rev=false,comp_bias=false,no_exclude_self=false,exact_stage1=false,prune_rev=false,rescore3d=false,rescore3d_legacy=false,tm_fast1=false;
    bool stage1_thresh_set=false,stage1_mink_set=false,stage1_maxk_set=false,low_host_ram=false;
    float stage1_thresh=-std::numeric_limits<float>::infinity();
    float cos_scale=55.0f,cos_shift=-20.0f,aa_weight=1.4f,comp_bias_scale=1.0f;
    float gap_open=21.0f,gap_extend=2.1f,csls=0.0f;int64_t max_block_bytes=0;
};
static void print_rescore3d_usage(std::ostream& os);
static void print_usage(std::ostream& os){
    os<<"Usage:\n  sw_fast_0p_gpu search <qdb_or_qlist> <tdb> <out.tsv|none>\n"
      <<"    [--topk K | --dense | --stage1-thresh T [--stage1-min-k M] [--stage1-max-k K]]\n"
      <<"    [--max-out M] [--stage1-only] [--out-bin PREFIX] [--low-host-ram]\n"
      <<"    [--aa-weight W] [--rev] [--comp-bias] [--rescore3d | --rescore3d-legacy [--tm-fast1]]\n"
      <<"    [--comp-bias-scale X] [--cos-scale 55.0] [--cos-shift -20.0] [--gap-open X] [--gap-extend X]\n"
      <<"    [--prec int8|fp32] [--csls 0.0] [--exclude-name NAME] [--no-exclude-self]\n"
      <<"    [--sort-hits 0|1] [--gpu DEVICE] [--batch-q B] [--max-block-bytes N] [--timing-json PATH] [--exact-stage1]\n"
      <<"    [--kernel auto|v1|v2] [--prune-rev] [--shard-id I --num-shards S]\n"
      <<"    [--stage1-mode tier0|diag] [--diag-w W] [--diag-d 128|256|512] [--diag-bits 8|4|1]\n"
      <<"    [--diag-qstride A] [--diag-tstride B] [--diag-top2-band R]\n"
      <<"    [--diag-null gaussian|empirical] [--diag-query-mode 1bit|ternary] [--diag-reducer top2|top3]\n"
      <<"    [--diag-tau T] [--diag-band G] [--diag-rev 0|1] [--diag-null-n N] [--diag-seed SEED]\n"
      <<"    [--diag-dump-signs PATH] [--diag-null-list PATH] [--diag-dump-scores PATH]\n";
    os<<"    [--conf-weight] [--diag-znorm] [--diag-save-index PATH | --diag-load-index PATH [--diag-trust-sidecars]]\n"
      <<"  sw_fast_0p_gpu serve <tdb> --stage1-mode diag --diag-load-index PATH [search options]\n"
      <<"    Persistent daemon: keeps the diag index in VRAM and reads commands on stdin, one reply line each:\n"
      <<"    PING | SEARCH<TAB>qdb<TAB>hits.tsv<TAB>timing.json|-<TAB>topk<TAB>max_out<TAB>0|1 | DETACH | REOPEN | QUIT\n"
      <<"  sw_fast_0p_gpu build-diag-index <tdb> <out.diagidx> [--diag-d D] [--diag-bits B]\n"
      <<"    [--diag-w W] [--diag-tstride S] [--diag-seed SEED] [--diag-null-n N | --diag-null-list PATH] [--gpu DEVICE] [--conf-weight]\n"
      <<"  sw_fast_0p_gpu feat55-parity <compact_tdb> <reference_tdb> [--gpu DEVICE] [--max-report N] [--repeat N] [--cpu-check]\n"
      <<"    Recomputes compact-gallery 55D rows on the GPU and compares them byte for byte with .feat_u8/.rscale_f32.\n";
    os<<"    --conf-weight weights Stage-2 SW and Stage-1 diag using .conf_u8.\n"
      <<"    Non-unit confidence uses the v1 SW kernel. GPU 3D rescoring requires unit confidence.\n"
      <<"    Weighted target diag indices use DIAGIDX2 and require --conf-weight when loaded.\n"
      <<"    Diag scoring defaults to gaussian, 1bit, top2. Empirical and ternary require 1-bit targets.\n"
      <<"    Top3 uses exact diagonals and --diag-top2-band for the second and third diagonals.\n";
    os<<"    Diag defaults to --diag-bits 1 --diag-d 512. With --diag-bits 8 or 4, omitted --diag-d defaults to 128.\n";
    print_rescore3d_usage(os);
}
static bool unsupported_option(const std::string& a){
    static const char* bad[]={"--vec3d","--t548-neg-3d","--stock-submat-aa",
      "--dump-pre3d","--dump-aln","--dump-top","--cands-tsv",
      "--feat-f32","--isa","--threads","--gate-enable","--gate-mode","--gate-thresh","--skip-rev-early"};
    for(const char* x:bad)if(a==x)return true;return false;
}
static bool parse_options(int argc,char** argv,Options& o,int& rc,bool build_index=false,bool serve=false){
    int first_option=build_index?4:serve?3:5;
    if(argc<first_option){print_usage(std::cerr);rc=1;return false;}
    if(build_index){
        o.stage1_mode="diag";o.t_prefix=argv[2];o.diag_save_index=argv[3];
    }else if(serve){
        o.t_prefix=argv[2];
    }else{
        o.q_input=argv[2];o.t_prefix=argv[3];o.out_path=argv[4];
    }
    bool diag_d_set=false,diag_query_mode_set=false;
    for(int a=first_option;a<argc;a++){
        std::string arg=argv[a];
        if(arg=="--help"){print_usage(std::cout);rc=0;return false;}
        if(build_index&&arg!="--conf-weight"&&arg!="--gpu"&&arg!="--diag-d"&&arg!="--diag-bits"&&arg!="--diag-w"&&
           arg!="--diag-qstride"&&arg!="--diag-tstride"&&arg!="--diag-seed"&&arg!="--diag-null-n"&&arg!="--diag-null-list"){
            std::cerr<<"ERROR: unsupported build-diag-index option "<<arg<<"\n";rc=1;return false;
        }
        auto nf=[&](float& dst,const char* nm)->bool{if(a+1>=argc){std::cerr<<"ERROR: missing value for "<<nm<<"\n";rc=1;return false;}std::string v=argv[++a];if(!parse_float_strict(v,dst)){std::cerr<<"ERROR: invalid "<<nm<<" '"<<v<<"'\n";rc=1;return false;}return true;};
        auto ni=[&](int& dst,const char* nm)->bool{if(a+1>=argc){std::cerr<<"ERROR: missing value for "<<nm<<"\n";rc=1;return false;}std::string v=argv[++a];if(!parse_int_strict(v,dst)){std::cerr<<"ERROR: invalid "<<nm<<" '"<<v<<"'\n";rc=1;return false;}return true;};
        if(unsupported_option(arg)){std::cerr<<"ERROR: unsupported option in GPU SW-only interface: "<<arg<<"\n";rc=1;return false;}
        else if(arg=="--topk"){if(!ni(o.topk,"--topk"))return false;o.topk_set=true;}
        else if(arg=="--dense")o.dense=true;
        else if(arg=="--stage1-thresh"){if(!nf(o.stage1_thresh,"--stage1-thresh"))return false;o.stage1_thresh_set=true;}
        else if(arg=="--stage1-min-k"){if(!ni(o.stage1_min_k,"--stage1-min-k"))return false;o.stage1_mink_set=true;}
        else if(arg=="--stage1-max-k"){if(!ni(o.stage1_max_k,"--stage1-max-k"))return false;o.stage1_maxk_set=true;}
        else if(arg=="--out-bin"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --out-bin\n";rc=1;return false;}o.out_bin_prefix=argv[++a];}
        else if(arg=="--low-host-ram")o.low_host_ram=true;
        else if(arg=="--max-out"){if(!ni(o.max_out,"--max-out"))return false;o.maxout_set=true;}
        else if(arg=="--aa-weight"){if(!nf(o.aa_weight,"--aa-weight"))return false;}
        else if(arg=="--rev")o.rev=true;
        else if(arg=="--rescore3d")o.rescore3d=true;
        else if(arg=="--rescore3d-legacy"){o.rescore3d=true;o.rescore3d_legacy=true;}
        else if(arg=="--tm-fast1")o.tm_fast1=true;
        else if(arg=="--comp-bias")o.comp_bias=true;
        else if(arg=="--comp-bias-scale"){if(!nf(o.comp_bias_scale,"--comp-bias-scale"))return false;}
        else if(arg=="--cos-scale"){if(!nf(o.cos_scale,"--cos-scale"))return false;}
        else if(arg=="--cos-shift"){if(!nf(o.cos_shift,"--cos-shift"))return false;}
        else if(arg=="--gap-open"){if(!nf(o.gap_open,"--gap-open"))return false;}
        else if(arg=="--gap-extend"){if(!nf(o.gap_extend,"--gap-extend"))return false;}
        else if(arg=="--prec"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --prec\n";rc=1;return false;}o.prec=argv[++a];}
        else if(arg=="--csls"){if(!nf(o.csls,"--csls"))return false;}
        else if(arg=="--exclude-name"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --exclude-name\n";rc=1;return false;}o.exclude_name=argv[++a];}
        else if(arg=="--no-exclude-self")o.no_exclude_self=true;
        else if(arg=="--exact-stage1")o.exact_stage1=true;
        else if(arg=="--prune-rev")o.prune_rev=true;
        else if(arg=="--kernel"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --kernel\n";rc=1;return false;}o.kernel=argv[++a];}
        else if(arg=="--shard-id"){if(!ni(o.shard_id,"--shard-id"))return false;}
        else if(arg=="--num-shards"){if(!ni(o.num_shards,"--num-shards"))return false;}
        else if(arg=="--sort-hits"){if(!ni(o.sort_hits,"--sort-hits"))return false;}
        else if(arg=="--gpu"){if(!ni(o.gpu,"--gpu"))return false;}
        else if(arg=="--batch-q"){if(!ni(o.batch_q,"--batch-q"))return false;o.batch_q_set=true;}
        else if(arg=="--max-block-bytes"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --max-block-bytes\n";rc=1;return false;}std::string v=argv[++a];if(!parse_i64_strict(v,o.max_block_bytes)){std::cerr<<"ERROR: invalid --max-block-bytes '"<<v<<"'\n";rc=1;return false;}}
        else if(arg=="--stage1-mode"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --stage1-mode\n";rc=1;return false;}o.stage1_mode=argv[++a];}
        else if(arg=="--stage1-only")o.stage1_only=true;
        else if(arg=="--conf-weight")o.conf_weight=true;
        else if(arg=="--diag-znorm"){o.diag_znorm=true;o.diag_flag_set=true;}
        else if(arg=="--diag-save-index"||arg=="--diag-load-index"||arg=="--diag-index"){
            if(a+1>=argc||!argv[a+1][0]){std::cerr<<"ERROR: missing path for "<<arg<<"\n";rc=1;return false;}
            (arg=="--diag-save-index"?o.diag_save_index:o.diag_load_index)=argv[++a];o.diag_flag_set=true;
        }
        else if(arg=="--diag-trust-sidecars")o.diag_trust_sidecars=true;
        else if(arg=="--diag-null"||arg=="--diag-query-mode"||arg=="--diag-reducer"){
            const bool null=arg=="--diag-null", query=arg=="--diag-query-mode";
            if (!null && !query && a + 1 < argc) {
                const std::string reducer = argv[a+1];
                if (reducer == "top1" || reducer == "top2_b32") {
                    o.diag_top3 = false;
                    o.diag_top2_band = reducer == "top1" ? 0 : 32;
                    ++a;
                    o.diag_flag_set = true;
                    continue;
                }
            }
            const char* regular=null?"gaussian":query?"1bit":"top2";
            const char* alternate=null?"empirical":query?"ternary":"top3";
            if(a+1>=argc||(std::string(argv[a+1])!=regular&&std::string(argv[a+1])!=alternate)){
                std::cerr<<"ERROR: "<<arg<<" must be "<<regular<<" or "<<alternate<<"\n";rc=1;return false;
            }
            (null?o.diag_empirical:query?o.diag_ternary:o.diag_top3)=std::string(argv[++a])==alternate;
            diag_query_mode_set |= query;
            o.diag_flag_set=true;
        }
        else if(arg=="--diag-w"){if(!ni(o.diag_w,"--diag-w"))return false;o.diag_flag_set=true;}
        else if(arg=="--diag-d"){if(!ni(o.diag_d,"--diag-d"))return false;o.diag_flag_set=diag_d_set=true;}
        else if(arg=="--diag-bits"){if(!ni(o.diag_bits,"--diag-bits"))return false;o.diag_flag_set=true;}
        else if(arg=="--diag-qstride"){if(!ni(o.diag_qstride,"--diag-qstride"))return false;o.diag_flag_set=true;}
        else if(arg=="--diag-tstride"){if(!ni(o.diag_tstride,"--diag-tstride"))return false;o.diag_flag_set=true;}
        else if(arg=="--diag-tau"){if(!nf(o.diag_tau,"--diag-tau"))return false;o.diag_flag_set=true;}
        else if(arg=="--diag-band"){if(!ni(o.diag_band,"--diag-band"))return false;o.diag_flag_set=true;}
        else if(arg=="--diag-top2-band"){if(!ni(o.diag_top2_band,"--diag-top2-band"))return false;o.diag_flag_set=true;}
        else if(arg=="--diag-rev"){if(!ni(o.diag_rev,"--diag-rev"))return false;o.diag_flag_set=true;}
        else if(arg=="--diag-null-n"){if(!ni(o.diag_null_n,"--diag-null-n"))return false;o.diag_flag_set=true;}
        else if(arg=="--diag-seed"){
            if(a+1>=argc){std::cerr<<"ERROR: missing value for --diag-seed\n";rc=1;return false;}
            std::string v=argv[++a];int64_t sv=0;
            if(!parse_i64_strict(v,sv)||sv<0){std::cerr<<"ERROR: invalid --diag-seed '"<<v<<"'\n";rc=1;return false;}
            o.diag_seed=(uint64_t)sv;o.diag_flag_set=true;
        }
        else if(arg=="--diag-dump-signs"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --diag-dump-signs\n";rc=1;return false;}o.diag_dump_signs=argv[++a];o.diag_flag_set=true;}
        else if(arg=="--diag-null-list"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --diag-null-list\n";rc=1;return false;}o.diag_null_list=argv[++a];o.diag_flag_set=true;}
        else if(arg=="--diag-dump-scores"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --diag-dump-scores\n";rc=1;return false;}o.diag_dump_scores=argv[++a];o.diag_flag_set=true;}
        else if(arg=="--timing-json"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --timing-json\n";rc=1;return false;}o.timing_json=argv[++a];}
        else{std::cerr<<"Unknown search arg: "<<arg<<"\n";rc=1;return false;}
    }
    if(!std::isfinite(o.csls)||o.csls!=0.0f){std::cerr<<"ERROR: csls = 0.0 strictly enforced (got "<<o.csls<<")\n";rc=1;return false;}
    if(!std::isfinite(o.aa_weight)||o.aa_weight<0.0f||o.aa_weight>1000.0f){std::cerr<<"ERROR: --aa-weight must be finite and in [0, 1000] (got "<<o.aa_weight<<")\n";rc=1;return false;}
    if(!std::isfinite(o.cos_scale)||!std::isfinite(o.cos_shift)||!std::isfinite(o.comp_bias_scale)){std::cerr<<"ERROR: scoring parameters must be finite\n";rc=1;return false;}
    if(o.dense&&o.topk_set){std::cerr<<"ERROR: explicit --topk conflicts with --dense\n";rc=1;return false;}
    if(o.stage1_thresh_set&&(o.dense||o.topk_set)){std::cerr<<"ERROR: --stage1-thresh conflicts with --dense and explicit --topk\n";rc=1;return false;}
    if((o.stage1_mink_set||o.stage1_maxk_set)&&!o.stage1_thresh_set){std::cerr<<"ERROR: --stage1-min-k/--stage1-max-k require --stage1-thresh\n";rc=1;return false;}
#ifndef ZEROP_WITH_TMALIGN
    if(o.rescore3d_legacy){std::cerr<<"ERROR: --rescore3d-legacy needs a build with -DZEROP_WITH_TMALIGN=ON (legacy TM-align search).\n       This MIT build supports only --rescore3d (TM_ms x lrLDDT).\n";rc=2;return false;}
#endif
    if(o.stage1_thresh_set){
        if(std::isnan(o.stage1_thresh)||(std::isinf(o.stage1_thresh)&&o.stage1_thresh>0.0f)){std::cerr<<"ERROR: --stage1-thresh must be finite or -inf\n";rc=1;return false;}
        if(o.stage1_min_k<0||o.stage1_max_k<0){std::cerr<<"ERROR: --stage1-min-k and --stage1-max-k must be nonnegative\n";rc=1;return false;}
        if(o.stage1_max_k>0&&o.stage1_min_k>o.stage1_max_k){std::cerr<<"ERROR: --stage1-min-k cannot exceed --stage1-max-k\n";rc=1;return false;}
    }
    if((o.dense||o.stage1_thresh_set)&&!o.maxout_set)o.max_out=0;
    if(o.max_out<0){std::cerr<<"ERROR: --max-out must be nonnegative (got "<<o.max_out<<")\n";rc=1;return false;}
    if((o.out_path=="none"||o.out_path=="/dev/null")&&o.out_bin_prefix.empty()){std::cerr<<"ERROR: out.tsv='none' requires --out-bin PREFIX\n";rc=1;return false;}
    if(!std::isfinite(o.gap_extend)||o.gap_extend<=0.0f||!std::isfinite(o.gap_open)||o.gap_open<0.0f){std::cerr<<"ERROR: invalid gap penalties\n";rc=1;return false;}
    if(o.prec!="int8"&&o.prec!="fp32"){std::cerr<<"ERROR: --prec must be int8 or fp32\n";rc=1;return false;}
    if(o.gpu<0||o.batch_q<=0){std::cerr<<"ERROR: --gpu must be nonnegative and --batch-q positive\n";rc=1;return false;}
    if(o.sort_hits!=0&&o.sort_hits!=1){std::cerr<<"ERROR: --sort-hits must be 0 or 1\n";rc=1;return false;}
    if(o.max_block_bytes<0){std::cerr<<"ERROR: --max-block-bytes must be nonnegative\n";rc=1;return false;}
    if(o.prec=="int8"){
        double sw_scale_d=16.0/(double)o.gap_extend;
        double gs=std::round((double)o.gap_open*sw_scale_d);
        if(!std::isfinite(gs)||gs<0.0||gs>3980.0){std::cerr<<"ERROR: scaled gap_open exceeds int16 Farrar range (use --prec fp32) (open="<<o.gap_open<<", extend="<<o.gap_extend<<")\n";rc=1;return false;}
        double max_bias=o.comp_bias?(2.0*std::fabs((double)o.comp_bias_scale)*(5.3*(double)o.aa_weight)+2.0):0.0;
        double max_cell_scaled=(1.05*std::fabs((double)o.cos_scale)+std::fabs((double)o.cos_shift)+11.0*(double)o.aa_weight+max_bias)*sw_scale_d;
        if(!std::isfinite(max_cell_scaled)||max_cell_scaled>32700.0){std::cerr<<"ERROR: scaled per-cell score exceeds int16 range (use --prec fp32)\n";rc=1;return false;}
    }
    if(o.stage1_mode!="tier0"&&o.stage1_mode!="diag"){std::cerr<<"ERROR: --stage1-mode must be tier0 or diag\n";rc=1;return false;}
    if(o.stage1_mode=="tier0"&&o.diag_flag_set){std::cerr<<"ERROR: explicit --diag-* flags require --stage1-mode diag\n";rc=1;return false;}
    if(o.stage1_mode=="diag"){
        if(o.dense){std::cerr<<"ERROR: --stage1-mode diag cannot be combined with --dense\n";rc=1;return false;}
        if(o.exact_stage1){std::cerr<<"ERROR: --stage1-mode diag cannot be combined with --exact-stage1\n";rc=1;return false;}
        if(o.diag_w<1||o.diag_w>20){std::cerr<<"ERROR: --diag-w must be in [1, 20]\n";rc=1;return false;}
        if(o.diag_bits!=8&&o.diag_bits!=4&&o.diag_bits!=1){std::cerr<<"ERROR: --diag-bits must be 8, 4, or 1\n";rc=1;return false;}
        if(o.diag_bits!=1&&(o.diag_empirical||diag_query_mode_set)){
            std::cerr<<"ERROR: "<<(o.diag_empirical?"--diag-null empirical":"--diag-query-mode")
                     <<" requires --diag-bits 1\n";rc=1;return false;
        }
        if(!diag_d_set&&o.diag_bits!=1)o.diag_d=128;
        if(o.diag_d!=128&&o.diag_d!=256&&o.diag_d!=512){std::cerr<<"ERROR: --diag-d must be 128, 256, or 512\n";rc=1;return false;}
        if(o.diag_d==512&&o.diag_bits!=1){std::cerr<<"ERROR: --diag-d 512 requires --diag-bits 1\n";rc=1;return false;}
        if(o.diag_qstride<1||o.diag_qstride>o.diag_w||o.diag_tstride<1||o.diag_tstride>o.diag_w){std::cerr<<"ERROR: --diag-qstride and --diag-tstride must be in [1, --diag-w]\n";rc=1;return false;}
        if(std::gcd(o.diag_qstride,o.diag_tstride)!=1){std::cerr<<"ERROR: --diag-qstride and --diag-tstride must be coprime\n";rc=1;return false;}
        if(!std::isfinite(o.diag_tau)||o.diag_tau<0.0f||o.diag_tau>10.0f){std::cerr<<"ERROR: --diag-tau must be finite and in [0, 10]\n";rc=1;return false;}
        if(o.diag_band<0||o.diag_band>64){std::cerr<<"ERROR: --diag-band must be in [0, 64]\n";rc=1;return false;}
        if(o.diag_top2_band<0||o.diag_top2_band>256){std::cerr<<"ERROR: --diag-top2-band must be in [0, 256]\n";rc=1;return false;}
        if(o.diag_rev!=0&&o.diag_rev!=1){std::cerr<<"ERROR: --diag-rev must be 0 or 1\n";rc=1;return false;}
        if(o.diag_null_n<256){std::cerr<<"ERROR: --diag-null-n must be at least 256\n";rc=1;return false;}
    }
    if(o.diag_trust_sidecars&&o.diag_load_index.empty()){
        std::cerr<<"ERROR: --diag-trust-sidecars requires --diag-load-index\n";rc=1;return false;
    }
    if(!o.diag_load_index.empty()&&!o.diag_save_index.empty()){
        std::cerr<<"ERROR: --diag-load-index and --diag-save-index are mutually exclusive\n";rc=1;return false;
    }
    if(o.stage1_only){
        if(o.out_bin_prefix.empty()||o.dense||o.rescore3d||o.prune_rev){
            std::cerr<<"ERROR: --stage1-only requires --out-bin and conflicts with --dense, --rescore3d and --prune-rev\n";rc=1;return false;
        }
        o.sort_hits=1;
        // Stage-1 admission, including rank bounds, defines the entire export.
        o.max_out=0;
    }
    if(o.kernel!="auto"&&o.kernel!="v1"&&o.kernel!="v2"){std::cerr<<"ERROR: --kernel must be auto, v1, or v2\n";rc=1;return false;}
    if(o.prune_rev&&(!o.rev||o.max_out<=0)){std::cerr<<"ERROR: --prune-rev requires --rev and --max-out M > 0\n";rc=1;return false;}
    if(o.rescore3d&&!o.rev){std::cerr<<"ERROR: --rescore3d requires --rev\n";rc=1;return false;}
    if(o.rescore3d&&o.prune_rev){std::cerr<<"ERROR: --rescore3d cannot be combined with --prune-rev\n";rc=1;return false;}
    if(o.num_shards<=0||o.shard_id<0||o.shard_id>=o.num_shards){std::cerr<<"ERROR: require 0 <= --shard-id < --num-shards\n";rc=1;return false;}
    if(serve){
        if(o.stage1_mode!="diag"||o.diag_load_index.empty()){
            std::cerr<<"ERROR: serve requires --stage1-mode diag --diag-load-index PATH\n";rc=1;return false;
        }
        if(o.dense||o.stage1_only||o.stage1_thresh_set||o.prune_rev||!o.out_bin_prefix.empty()||o.num_shards!=1||
           o.max_block_bytes>0||!o.timing_json.empty()||!o.diag_dump_scores.empty()||!o.diag_dump_signs.empty()||o.diag_znorm){
            std::cerr<<"ERROR: serve does not support --dense, --stage1-only, --stage1-thresh, --prune-rev, --out-bin, "
                       "--num-shards, --max-block-bytes, --timing-json, --diag-dump-* or --diag-znorm\n";rc=1;return false;
        }
    }
    return true;
}

static uint64_t query_batch_layout(const MmapDB& qdb,const std::vector<uint32_t>& qids,
                                   size_t q0,size_t qn,std::vector<uint64_t>& offsets,std::vector<int>& lengths){
    offsets.resize(qn);lengths.resize(qn);
    uint64_t total=0;
    for(size_t z=0;z<qn;z++){
        offsets[z]=total;lengths[z]=qdb.doms[qids[q0+z]].L;total+=lengths[z];
    }
    return total;
}

static void build_query_batch(const MmapDB& qdb,const std::vector<uint32_t>& qids,size_t q0,size_t qn,
                              float cos_scale,float sw_scale,bool doBias,bool doRev,
                              const short subM[21][21],const double pBack[21],float comp_bias_scale,
                              const int b62_to_fs[21],std::vector<PackedResidue>& qpack,
                              std::vector<QProf>& qprof,std::vector<uint64_t>& qres_off,std::vector<int>& qlens){
    uint64_t total=query_batch_layout(qdb,qids,q0,qn,qres_off,qlens);
    qpack.resize((size_t)total);qprof.resize((size_t)total);
    zerop_feat55::RowBuffer scratch;
    for(size_t z=0;z<qn;z++){
        uint32_t qid=qids[q0+z];const DomRec& dr=qdb.doms[qid];int L=(int)dr.L;uint64_t base=qres_off[z];
        pack_domain(qdb,qid,scratch,qpack.data()+base);
        std::vector<int> aa((size_t)L),fsaa((size_t)L);std::vector<float> rscale((size_t)L);
        const uint8_t* aac=qdb.aa_code+dr.res_off;
        for(int i=0;i<L;i++){uint8_t c=aac[i];aa[i]=(c<20)?(int)c:19;fsaa[i]=b62_to_fs[c<=20?c:20];rscale[i]=qpack[base+i].rscale;}
        std::vector<float> bf((size_t)L,0.0f),br((size_t)L,0.0f);
        if(doBias){
            comp_bias_int8(fsaa.data(),L,subM,pBack,comp_bias_scale,bf);
            if(doRev){std::vector<int> rsq((size_t)L);for(int k=0;k<L;k++)rsq[k]=fsaa[L-1-k];comp_bias_int8(rsq.data(),L,subM,pBack,comp_bias_scale,br);}
        }
        for(int i=0;i<L;i++){
            QProf p{};p.rscale=rscale[i];p.qscl=(cos_scale*sw_scale)*rscale[i];p.bf=doBias?bf[i]:0.0f;
            float bra=(doBias&&doRev)?br[L-1-i]:0.0f;p.br_aligned=bra;p.delta=(int16_t)std::lrintf(sw_scale*(bra-p.bf));p.aa=(uint8_t)aa[i];
            qprof[base+(size_t)i]=p;
        }
    }
}


struct HitLite {
    uint32_t tid = 0xffffffffu;
    float score = 0.0f;
    float lddt = 0.0f;
    float tm = 0.0f;
};
struct DenseHit {
    uint64_t s1key = 0;
    uint32_t tid = 0;
    float score = 0.0f;
};
static inline bool dense_better_score(const DenseHit& a,const DenseHit& b){
    if(a.score!=b.score)return a.score>b.score;
    return a.tid<b.tid;
}
static inline bool dense_better_s1(const DenseHit& a,const DenseHit& b){
    return a.s1key<b.s1key;
}

struct OutputWriter {
    FILE* fp = nullptr;
    std::vector<char> iobuf;
    OutputWriter() = default;
    OutputWriter(const OutputWriter&) = delete;
    OutputWriter& operator=(const OutputWriter&) = delete;
    ~OutputWriter(){ if(fp) fclose(fp); }
    void open(const std::string& path){
        if(path.empty())return;
        fp=fopen(path.c_str(),"wb");
        if(!fp)throw std::runtime_error("Cannot write "+path);
        iobuf.resize(1<<20);
        setvbuf(fp,iobuf.data(),_IOFBF,iobuf.size());
    }
    void write(const std::string& s){
        if(fp&&!s.empty()&&fwrite(s.data(),1,s.size(),fp)!=s.size())throw std::runtime_error("short write while writing TSV");
    }
    void close(){
        if(!fp)return;
        FILE* x=fp;fp=nullptr;
        if(fclose(x)!=0)throw std::runtime_error("failed to close output TSV");
    }
    void abandon(){ if(fp){fclose(fp);fp=nullptr;} }
};

static std::string json_escape(const std::string& s){
    std::string out;out.reserve(s.size()+8);
    for(unsigned char c:s){
        if(c=='\\'||c=='\"'){out.push_back('\\');out.push_back((char)c);}
        else if(c=='\n')out+="\\n";
        else if(c=='\r')out+="\\r";
        else if(c=='\t')out+="\\t";
        else if(c<0x20){char b[8];snprintf(b,sizeof(b),"\\u%04x",(unsigned)c);out+=b;}
        else out.push_back((char)c);
    }
    return out;
}

static inline void write_json_stage1_thresh(std::ostream& os,const Options& opt){
    if(!opt.stage1_thresh_set)os<<"null";
    else if(std::isfinite(opt.stage1_thresh))os<<opt.stage1_thresh;
    else os<<"\"-inf\"";
}

struct BinaryCsrWriter {
    std::string prefix;
    FILE *fq=nullptr,*fo=nullptr,*ft=nullptr,*fs=nullptr,*fl=nullptr,*fm=nullptr;
    std::vector<char> bq,bo,bt,bs,bl,bm;
    std::vector<uint32_t> tid_tmp;
    std::vector<float> score_tmp,lddt_tmp,tm_tmp;
    uint64_t n_queries=0,total_edges=0,bytes_since_evict=0;
    uint64_t ev_q=0,ev_o=0,ev_t=0,ev_s=0;
    bool low_host_ram=false;
    BinaryCsrWriter() = default;
    BinaryCsrWriter(const BinaryCsrWriter&) = delete;
    BinaryCsrWriter& operator=(const BinaryCsrWriter&) = delete;
    ~BinaryCsrWriter(){
        if(fq)fclose(fq);
        if(fo)fclose(fo);
        if(ft)fclose(ft);
        if(fs)fclose(fs);
        if(fl)fclose(fl);
        if(fm)fclose(fm);
    }
    bool active() const { return !prefix.empty(); }
    void open(const std::string& p, bool low_ram, bool with3d=false){
        if(p.empty())return;
        prefix=p;low_host_ram=low_ram;
        // Remove any stale completion manifest before truncating data sidecars.
        (void)::unlink((p+".csr.json").c_str());
        (void)::unlink((p+".csr.json.tmp").c_str());
        auto open_one=[](const std::string& path,std::vector<char>& buf,size_t bufsz)->FILE*{
            FILE* f=fopen(path.c_str(),"wb");
            if(!f)throw std::runtime_error("Cannot write "+path);
            buf.resize(bufsz);
            setvbuf(f,buf.data(),_IOFBF,buf.size());
            return f;
        };
        fq=open_one(p+".qids.u32",bq,1<<20);
        fo=open_one(p+".offsets.u64",bo,1<<20);
        ft=open_one(p+".tids.u32",bt,4<<20);
        fs=open_one(p+".scores.f32",bs,4<<20);
        if(with3d){
            fl=open_one(p+".lddt.f32",bl,4<<20);
            fm=open_one(p+".tm.f32",bm,4<<20);
        }
        uint64_t zero=0;
        if(fwrite(&zero,sizeof(uint64_t),1,fo)!=1)throw std::runtime_error("short write on offsets.u64");
    }
    static void sync_and_evict(FILE* f,const char* nm,uint64_t cur_bytes,uint64_t& prev_bytes){
        if(fflush(f)!=0)throw std::runtime_error(std::string("fflush failed on ")+nm);
        int fd=fileno(f);
        if(fd<0)throw std::runtime_error(std::string("invalid fd on ")+nm);
        if(::fdatasync(fd)!=0)throw std::runtime_error(std::string("fdatasync failed on ")+nm);
        if(cur_bytes>prev_bytes){
            (void)::posix_fadvise(fd,(off_t)prev_bytes,(off_t)(cur_bytes-prev_bytes),POSIX_FADV_DONTNEED);
            prev_bytes=cur_bytes;
        }
    }
    void write_query(uint32_t qid,const std::vector<HitLite>& hits){
        if(!active())return;
        const size_t ne=hits.size();
        tid_tmp.resize(ne);score_tmp.resize(ne);lddt_tmp.resize(ne);tm_tmp.resize(ne);
        for(size_t i=0;i<ne;i++){tid_tmp[i]=hits[i].tid;score_tmp[i]=hits[i].score;lddt_tmp[i]=hits[i].lddt;tm_tmp[i]=hits[i].tm;}
        if(fwrite(&qid,sizeof(uint32_t),1,fq)!=1)throw std::runtime_error("short write on qids.u32");
        if(ne>0){
            if(fwrite(tid_tmp.data(),sizeof(uint32_t),ne,ft)!=ne)throw std::runtime_error("short write on tids.u32");
            if(fwrite(score_tmp.data(),sizeof(float),ne,fs)!=ne)throw std::runtime_error("short write on scores.f32");
            if(fl&&fwrite(lddt_tmp.data(),sizeof(float),ne,fl)!=ne)throw std::runtime_error("short write on lddt.f32");
            if(fm&&fwrite(tm_tmp.data(),sizeof(float),ne,fm)!=ne)throw std::runtime_error("short write on tm.f32");
        }
        total_edges+=(uint64_t)ne;
        n_queries++;
        if(fwrite(&total_edges,sizeof(uint64_t),1,fo)!=1)throw std::runtime_error("short write on offsets.u64");
        if(low_host_ram){
            bytes_since_evict+=(uint64_t)ne*(sizeof(uint32_t)+sizeof(float))+sizeof(uint32_t)+sizeof(uint64_t);
            if(bytes_since_evict>=(64ull<<20)){
                sync_and_evict(ft,"tids.u32",total_edges*sizeof(uint32_t),ev_t);
                sync_and_evict(fs,"scores.f32",total_edges*sizeof(float),ev_s);
                sync_and_evict(fq,"qids.u32",n_queries*sizeof(uint32_t),ev_q);
                sync_and_evict(fo,"offsets.u64",(n_queries+1u)*sizeof(uint64_t),ev_o);
                bytes_since_evict=0;
            }
        }
    }
    void close_and_write_meta(const Options& opt,uint32_t n_targets,uint32_t n_alignable,
                              const std::string& qid_fingerprint={},const std::string& tid_fingerprint={},
                              const std::string& query_identity={},const std::string& target_identity={}){
        if(!active())return;
        auto close_one=[](FILE*& f,const char* nm,bool do_sync){
            if(!f)return;
            FILE* x=f;f=nullptr;
            if(fflush(x)!=0){fclose(x);throw std::runtime_error(std::string("fflush failed on ")+nm);}
            if(do_sync&&::fdatasync(fileno(x))!=0){fclose(x);throw std::runtime_error(std::string("fdatasync failed on ")+nm);}
            if(fclose(x)!=0)throw std::runtime_error(std::string("failed to close ")+nm);
        };
        close_one(fq,"qids.u32",true);close_one(fo,"offsets.u64",true);
        close_one(ft,"tids.u32",true);close_one(fs,"scores.f32",true);
        close_one(fl,"lddt.f32",true);close_one(fm,"tm.f32",true);
        std::string tmp_path=prefix+".csr.json.tmp",final_path=prefix+".csr.json";
        std::ostringstream mf;
        mf<<std::setprecision(9)
          <<"{\n  \"format\": \""<<(opt.rescore3d?"0p_csr3d_f32_v1":"0p_csr_f32_v1")<<"\",\n"
          <<"  \"complete\": true,\n"
          <<"  \"endian\": \"little\",\n"
          <<"  \"dtypes\": {\"qids\": \"uint32\", \"offsets\": \"uint64\", \"tids\": \"uint32\", \"scores\": \"float32\""<<(opt.rescore3d?", \"lddt\": \"float32\", \"tm\": \"float32\"":"")<<"},\n"
          <<"  \"n_queries\": "<<n_queries<<",\n  \"total_edges\": "<<total_edges<<",\n"
          <<"  \"n_targets\": "<<n_targets<<",\n  \"n_alignable_targets\": "<<n_alignable<<",\n"
          <<"  \"shard_id\": "<<opt.shard_id<<",\n  \"num_shards\": "<<opt.num_shards<<",\n"
          <<"  \"q_input\": \""<<json_escape(opt.q_input)<<"\",\n"
          <<"  \"t_prefix\": \""<<json_escape(opt.t_prefix)<<"\",\n"
          <<"  \"stage1_thresh_enabled\": "<<(opt.stage1_thresh_set?"true":"false")<<",\n"
          <<"  \"stage1_thresh\": ";write_json_stage1_thresh(mf,opt);mf<<",\n"
          <<"  \"stage1_min_k\": "<<opt.stage1_min_k<<",\n  \"stage1_max_k\": "<<opt.stage1_max_k<<",\n"
          <<"  \"topk\": "<<(opt.dense||opt.stage1_thresh_set?0:opt.topk)<<",\n"
          <<"  \"max_out\": "<<opt.max_out<<",\n  \"sort_hits\": "<<opt.sort_hits<<",\n"
          <<"  \"exact_stage1\": "<<(opt.exact_stage1?"true":"false")<<",\n"
          <<"  \"prec\": \""<<opt.prec<<"\",\n  \"csls\": 0.0,\n"
          <<"  \"cos_scale\": "<<opt.cos_scale<<",\n  \"cos_shift\": "<<opt.cos_shift<<",\n"
          <<"  \"aa_weight\": "<<opt.aa_weight<<",\n  \"comp_bias_scale\": "<<opt.comp_bias_scale<<",\n"
          <<"  \"gap_open\": "<<opt.gap_open<<",\n  \"gap_extend\": "<<opt.gap_extend<<",\n"
          <<"  \"rev\": "<<(opt.rev?"true":"false")<<",\n  \"comp_bias\": "<<(opt.comp_bias?"true":"false")<<",\n";
        mf<<"  \"conf_weight\": "<<(opt.conf_weight?"true":"false")<<",\n"
          <<"  \"conf_weight_scope\": \""<<(opt.stage1_only?"stage1":"stage1+stage2")<<"\",\n";
        // Content identity of the DBs the Stage-2 scores were computed from (score-csr --reuse-sw-csr).
        if(!query_identity.empty())mf<<"  \"query_db_identity\": \""<<json_escape(query_identity)<<"\",\n";
        if(!target_identity.empty())mf<<"  \"target_db_identity\": \""<<json_escape(target_identity)<<"\",\n";
        if(opt.stage1_only)mf<<"  \"stage1_only\": true,\n"
          <<"  \"stage1_mode\": \""<<opt.stage1_mode<<"\",\n"
          <<"  \"diag_znorm\": "<<(opt.diag_znorm?"true":"false")<<",\n"
          <<"  \"self_excluded\": "<<(!opt.no_exclude_self?"true":"false")<<",\n"
          <<"  \"diag_d\": "<<opt.diag_d<<", \"diag_bits\": "<<opt.diag_bits<<", \"diag_w\": "<<opt.diag_w<<",\n"
          <<"  \"diag_qstride\": "<<opt.diag_qstride<<", \"diag_tstride\": "<<opt.diag_tstride<<",\n"
          <<"  \"diag_seed\": "<<opt.diag_seed<<", \"diag_top2_band\": "<<opt.diag_top2_band<<",\n"
          <<"  \"query_db_meta_checksum\": \""<<qid_fingerprint<<"\",\n"
          <<"  \"target_db_meta_checksum\": \""<<tid_fingerprint<<"\",\n";
        mf<<"  \"files\": {\n"
          <<"    \"qids.u32\": "<<(n_queries*sizeof(uint32_t))<<",\n"
          <<"    \"offsets.u64\": "<<((n_queries+1u)*sizeof(uint64_t))<<",\n"
          <<"    \"tids.u32\": "<<(total_edges*sizeof(uint32_t))<<",\n"
          <<"    \"scores.f32\": "<<(total_edges*sizeof(float));
        if(opt.rescore3d)mf<<",\n"
          <<"    \"lddt.f32\": "<<(total_edges*sizeof(float))<<",\n"
          <<"    \"tm.f32\": "<<(total_edges*sizeof(float));
        mf<<"\n  }\n}\n";
        std::string payload=mf.str();
        FILE* jf=fopen(tmp_path.c_str(),"wb");
        if(!jf)throw std::runtime_error("Cannot write "+tmp_path);
        if(fwrite(payload.data(),1,payload.size(),jf)!=payload.size()||fflush(jf)!=0||::fdatasync(fileno(jf))!=0||fclose(jf)!=0){
            throw std::runtime_error("failed to write/sync "+tmp_path);
        }
        if(::rename(tmp_path.c_str(),final_path.c_str())!=0)throw std::runtime_error("failed to atomically publish "+final_path);
    }
};

static std::vector<HitLite> finalize_hit_group(const MmapDB& tdb,std::vector<HitLite> hits,const Options& opt,uint64_t& total_emitted){
    std::vector<HitLite> hv;hv.reserve(hits.size());
    for(const HitLite& h:hits)if(h.tid<tdb.hdr->n_doms)hv.push_back(h);
    int ne=(int)hv.size();
    auto cmp=[](const HitLite&a,const HitLite&b){return(a.score!=b.score)?(a.score>b.score):(a.tid<b.tid);};
    if(opt.sort_hits){
        if(opt.max_out>0&&opt.max_out<ne){std::nth_element(hv.begin(),hv.begin()+opt.max_out,hv.end(),cmp);ne=opt.max_out;}
        std::sort(hv.begin(),hv.begin()+ne,cmp);
    }else if(opt.max_out>0&&opt.max_out<ne)ne=opt.max_out;
    hv.resize((size_t)ne);
    total_emitted+=(uint64_t)ne;
    return hv;
}

static std::string format_hit_group_tsv(const MmapDB& qdb,uint32_t qid,const MmapDB& tdb,const std::vector<HitLite>& hv,bool with3d){
    const char* qn=qdb.dom_name(qid);size_t qnl=qdb.doms[qid].name_len;
    std::string out;out.reserve(hv.size()*44);char nb[96];
    for(const HitLite& h:hv){
        out.append(qn,qnl);out.push_back('\t');
        out.append(tdb.dom_name(h.tid),tdb.doms[h.tid].name_len);
        int nn=with3d?snprintf(nb,sizeof(nb),"\t%.6g\t%.6g\t%.6g\n",h.score,h.lddt,h.tm)
                     :snprintf(nb,sizeof(nb),"\t%.6g\n",h.score);
        out.append(nb,(size_t)nn);
    }
    return out;
}

struct DenseAccumulator {
    int mode = 0;
    int sort_hits = 1;
    size_t bound = 0;
    std::vector<DenseHit> all;
    std::vector<DenseHit> heap;
    DenseAccumulator(int sort_hits_,int max_out,uint64_t reserve_n):sort_hits(sort_hits_){
        if(max_out>0){
            mode=sort_hits?1:2;bound=(size_t)max_out;heap.reserve(bound);
        }else{
            mode=0;all.reserve((size_t)std::min<uint64_t>(reserve_n,1u<<20));
        }
    }
    void add(const DenseHit& h){
        if(mode==0){all.push_back(h);return;}
        bool (*better)(const DenseHit&,const DenseHit&)=(mode==1)?dense_better_score:dense_better_s1;
        // std::push_heap places the greatest element under heap_cmp at front();
        // using better(a,b) puts the WORST hit at front() so better incoming hits evict it.
        auto heap_cmp=[better](const DenseHit&a,const DenseHit&b){return better(a,b);};
        if(heap.size()<bound){
            heap.push_back(h);
            std::push_heap(heap.begin(),heap.end(),heap_cmp);
        }else if(bound&&better(h,heap.front())){
            std::pop_heap(heap.begin(),heap.end(),heap_cmp);
            heap.back()=h;
            std::push_heap(heap.begin(),heap.end(),heap_cmp);
        }
    }
    std::vector<HitLite> finish(){
        std::vector<DenseHit> v=(mode==0)?std::move(all):std::move(heap);
        bool (*better)(const DenseHit&,const DenseHit&)=(sort_hits)?dense_better_score:dense_better_s1;
        std::sort(v.begin(),v.end(),better);
        std::vector<HitLite> out;out.reserve(v.size());
        for(const DenseHit& h:v)out.push_back(HitLite{h.tid,h.score});
        return out;
    }
};

// Run fn(i) for i in [0, n) on up to max_threads host threads when the residue count is large enough.
template<class Fn>
static void parallel_domains(size_t n, uint64_t residues, Fn&& fn, unsigned max_threads = 8u) {
    int nt = (int)std::min<unsigned>(max_threads, std::max(1u, std::thread::hardware_concurrency()));
    if (residues < 65536 || nt <= 1 || n < 2) {
        for (size_t i = 0; i < n; i++) fn(i);
        return;
    }
    nt = (int)std::min<size_t>((size_t)nt, n);
    std::atomic<size_t> next{0};
    std::exception_ptr error;
    std::mutex error_mutex;
    std::vector<std::thread> workers;
    workers.reserve((size_t)nt);
    for (int t = 0; t < nt; t++) workers.emplace_back([&]() {
        try {
            for (size_t i; (i = next.fetch_add(16)) < n;)
                for (size_t k = i; k < std::min(n, i + 16); k++) fn(k);
        } catch (...) {
            std::lock_guard<std::mutex> lock(error_mutex);
            if (!error) error = std::current_exception();
            next = n;
        }
    });
    for (auto& w : workers) w.join();
    if (error) std::rethrow_exception(error);
}

// Option D: compact galleries store CA coordinates only. The host decodes .ca_d16 for the
// requested targets (threaded) and the device recomputes the 55D rows, bit-identical to
// zerop_feat55.h, straight into PackedResidue. Two slots overlap host decode with kernels.
struct Feat55Device {
    static constexpr uint64_t staged_bytes_per_res = 3u * sizeof(float) + sizeof(int32_t) + 2u * sizeof(uint32_t) + 2u;
    static constexpr uint64_t work_bytes_per_res = 4u * sizeof(double3) + 1u;
    uint64_t cap = 0;
    uint32_t max_L = 0;
    bool confidence = false;
    DevBuf d_ca[2], d_seg[2], d_dstart[2], d_dlen[2], d_aa[2], d_conf[2];
    DevBuf d_vc[2], d_u1[2], d_u2[2], d_u12[2], d_inside[2];
    PinnedBuf h_ca[2], h_seg[2], h_dstart[2], h_dlen[2], h_aa[2], h_conf[2];
    DevBuf d_moments, d_log1p;
    PinnedBuf h_moments;
    std::vector<uint8_t> have_moments;
    zerop_feat55::Workspace moment_ws;
    cudaStream_t moment_stream{};
    cudaEvent_t moment_done{};
    double sqrt10 = std::sqrt(10.0), sqrt45 = std::sqrt(45.0);
    double host_fill_s = 0.0;
    uint64_t residues = 0;

    static uint64_t device_bytes(uint64_t cap_res, uint32_t maxL) {
        return 2u * cap_res * (staged_bytes_per_res + work_bytes_per_res) +
               ((uint64_t)maxL + 1u) * (sizeof(zerop_feat55::Moments) + sizeof(double));
    }
    void init(MemTracker* tr, uint64_t cap_res, uint32_t maxL, bool conf) {
        cap = cap_res; max_L = maxL; confidence = conf;
        for (int z = 0; z < 2; z++) {
            DevBuf* dev[] = {&d_ca[z], &d_seg[z], &d_dstart[z], &d_dlen[z], &d_aa[z], &d_conf[z],
                             &d_vc[z], &d_u1[z], &d_u2[z], &d_u12[z], &d_inside[z]};
            for (DevBuf* d : dev) d->tr = tr;
            d_ca[z].reset(cap * 3u * sizeof(float));
            d_seg[z].reset(cap * sizeof(int32_t));
            d_dstart[z].reset(cap * sizeof(uint32_t));
            d_dlen[z].reset(cap * sizeof(uint32_t));
            d_aa[z].reset(cap);
            if (confidence) d_conf[z].reset(cap);
            for (DevBuf* d : {&d_vc[z], &d_u1[z], &d_u2[z], &d_u12[z]}) d->reset(cap * sizeof(double3));
            d_inside[z].reset(cap);
            h_ca[z].reset(cap * 3u * sizeof(float));
            h_seg[z].reset(cap * sizeof(int32_t));
            h_dstart[z].reset(cap * sizeof(uint32_t));
            h_dlen[z].reset(cap * sizeof(uint32_t));
            h_aa[z].reset(cap);
            if (confidence) h_conf[z].reset(cap);
        }
        d_moments.tr = d_log1p.tr = tr;
        d_moments.reset(((size_t)max_L + 1u) * sizeof(zerop_feat55::Moments));
        h_moments.reset(((size_t)max_L + 1u) * sizeof(zerop_feat55::Moments));
        have_moments.assign((size_t)max_L + 1u, 0);
        std::vector<double> lg((size_t)max_L + 1u);
        for (uint32_t k = 0; k <= max_L; k++) lg[k] = zerop_feat55::np_log1p_separation(double(k));
        d_log1p.reset(lg.size() * sizeof(double));
        memcpy_h2d(d_log1p.p, lg.data(), d_log1p.bytes, tr);
        CUDA_CHECK(cudaStreamCreateWithFlags(&moment_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&moment_done, cudaEventDisableTiming));
    }
    ~Feat55Device() {
        if (moment_stream) { (void)cudaStreamSynchronize(moment_stream); (void)cudaStreamDestroy(moment_stream); }
        if (moment_done) cudaEventDestroy(moment_done);
    }
    // Upload moments for new lengths on a dedicated stream; every slice waits on the latest event.
    void ensure_moments(const MmapDB& db, const uint32_t* tids, size_t n, cudaStream_t st) {
        auto* host = h_moments.as<zerop_feat55::Moments>();
        bool fresh = false;
        for (size_t i = 0; i < n; i++) {
            const uint32_t L = db.doms[tids[i]].L;
            if (L < 3 || have_moments[L]) continue;
            if (L > max_L) throw std::runtime_error("compact target longer than the featurizer table");
            host[L] = zerop_feat55::moments_for_length(moment_ws, (int)L);
            CUDA_CHECK(cudaMemcpyAsync(d_moments.as<zerop_feat55::Moments>() + L, host + L,
                                       sizeof(zerop_feat55::Moments), cudaMemcpyHostToDevice, moment_stream));
            have_moments[L] = 1;
            fresh = true;
        }
        if (fresh) CUDA_CHECK(cudaEventRecord(moment_done, moment_stream));
        CUDA_CHECK(cudaStreamWaitEvent(st, moment_done, 0));
    }
    // Host part for one slice: decode CA, segments, residue->domain maps, aa and confidence.
    void fill(const MmapDB& db, const uint32_t* tids, const uint64_t* off, size_t n, int slot) {
        float* ca = h_ca[slot].as<float>();
        int32_t* seg = h_seg[slot].as<int32_t>();
        uint32_t* ds = h_dstart[slot].as<uint32_t>();
        uint32_t* dl = h_dlen[slot].as<uint32_t>();
        uint8_t* aa = h_aa[slot].as<uint8_t>();
        uint8_t* cf = confidence ? h_conf[slot].as<uint8_t>() : nullptr;
        auto one = [&](size_t i) {
            const uint32_t tid = tids[i];
            const DomRec& dr = db.doms[tid];
            const uint32_t L = dr.L;
            const uint64_t o = off[i];
            float* c = ca + 3u * o;
            db.decode_ca(tid, c);
            if (db.ca_d16.segment_breaks) ca_d16_decode_segments(db.ca_d16, dr.res_off, L, seg + o);
            else if (db.segment_ids) std::memcpy(seg + o, db.segment_ids + dr.res_off, (size_t)L * sizeof(int32_t));
            else zerop_feat55::segments_ca_soa(c, (int)L, seg + o);
            std::fill(ds + o, ds + o + L, (uint32_t)o);
            std::fill(dl + o, dl + o + L, L);
            std::memcpy(aa + o, db.aa_code + dr.res_off, L);
            if (cf) std::memcpy(cf + o, db.conf_u8 + dr.res_off, L);
        };
        const uint64_t total = n ? off[n - 1] + db.doms[tids[n - 1]].L : 0;
        parallel_domains(n, total, one);
    }
    void enqueue(int slot, uint64_t nres, cudaStream_t st, MemTracker* tr) {
        CUDA_CHECK(cudaMemcpyAsync(d_ca[slot].p, h_ca[slot].p, nres * 3u * sizeof(float), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_seg[slot].p, h_seg[slot].p, nres * sizeof(int32_t), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_dstart[slot].p, h_dstart[slot].p, nres * sizeof(uint32_t), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_dlen[slot].p, h_dlen[slot].p, nres * sizeof(uint32_t), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_aa[slot].p, h_aa[slot].p, nres, cudaMemcpyHostToDevice, st));
        if (confidence) CUDA_CHECK(cudaMemcpyAsync(d_conf[slot].p, h_conf[slot].p, nres, cudaMemcpyHostToDevice, st));
        if (tr) tr->h2d += nres * staged_bytes_per_res;
    }
    void launch(int slot, uint64_t nres, PackedResidue* out, cudaStream_t st) {
        zerop_feat55_gpu::Args a;
        a.ca = d_ca[slot].as<float>();
        a.seg = d_seg[slot].as<int32_t>();
        a.dstart = d_dstart[slot].as<uint32_t>();
        a.dlen = d_dlen[slot].as<uint32_t>();
        a.aa = d_aa[slot].as<uint8_t>();
        a.conf = confidence ? d_conf[slot].as<uint8_t>() : nullptr;
        a.moments = d_moments.as<zerop_feat55::Moments>();
        a.log1p = d_log1p.as<double>();
        a.vc = d_vc[slot].as<double3>();
        a.u1 = d_u1[slot].as<double3>();
        a.u2 = d_u2[slot].as<double3>();
        a.u12 = d_u12[slot].as<double3>();
        a.inside = d_inside[slot].as<uint8_t>();
        a.out = reinterpret_cast<zerop_feat55_gpu::PackedOut*>(out);
        a.n = nres;
        a.sqrt10 = sqrt10;
        a.sqrt45 = sqrt45;
        zerop_feat55_gpu::launch(a, st);
        CUDA_CHECK(cudaGetLastError());
    }
};

struct GpuPackStaging {
    int D=0;
    uint64_t cap_res=0;
    DevBuf d_feat[2],d_rscale[2],d_aa[2],d_conf[2];
    PinnedBuf h_feat[2],h_rscale[2],h_aa[2],h_conf[2];
    cudaStream_t stream[2]{};
    cudaEvent_t copy_done[2]{};
    bool slot_used[2]{false,false};
    // Whole gathers can be reused directly from the pinned staging slots.
    const MmapDB* gathered_db=nullptr;
    std::vector<uint32_t> gathered_tids[2];
    int next_gather_slot=0;
    void invalidate_gathers() {
        gathered_tids[0].clear();
        gathered_tids[1].clear();
        gathered_db=nullptr;
    }
    Feat55Device f55;
    zerop_feat55::RowBuffer compact_rows;
    const MmapDB* cached_db = nullptr;
    uint32_t cached_id = UINT32_MAX;
    zerop_feat55::Rows cached_rows{};

    zerop_feat55::Rows domain_rows(const MmapDB& db, uint32_t id) {
        if (!db.compact_features) return compact_rows.get(db, id);
        if (cached_db != &db || cached_id != id) {
            cached_rows = compact_rows.get(db, id);
            cached_db = &db;
            cached_id = id;
        }
        return cached_rows;
    }
    static bool device_features(const MmapDB* db){ return db&&db->compact_features; }
    static uint64_t device_bytes(uint64_t cap,int dim,bool confidence=false,const MmapDB* db=nullptr){
        if(device_features(db))return Feat55Device::device_bytes(cap,db->hdr->max_L);
        return 2u*cap*((uint64_t)dim+sizeof(float)+1u+confidence);
    }
    // A compact gallery recomputes features on the device and needs no u8 feature staging.
    void init(MemTracker* tr,uint64_t cap,int dim,bool confidence=false,const MmapDB* db=nullptr){
        if(!cap||dim<=0)throw std::runtime_error("invalid GPU packing staging size");
        invalidate_gathers();
        D=dim;cap_res=cap;
        for(int z=0;z<2;z++){
            CUDA_CHECK(cudaStreamCreateWithFlags(&stream[z],cudaStreamNonBlocking));
            CUDA_CHECK(cudaEventCreateWithFlags(&copy_done[z],cudaEventDisableTiming));
        }
        if(device_features(db)){
            f55.init(tr,cap,db->hdr->max_L,confidence);
            return;
        }
        for(int z=0;z<2;z++){
            d_feat[z].tr=d_rscale[z].tr=d_aa[z].tr=tr;
            d_feat[z].reset((size_t)cap*(size_t)D);
            d_rscale[z].reset((size_t)cap*sizeof(float));
            d_aa[z].reset((size_t)cap);
            h_feat[z].reset((size_t)cap*(size_t)D);
            h_rscale[z].reset((size_t)cap*sizeof(float));
            h_aa[z].reset((size_t)cap);
            if(confidence){
                d_conf[z].tr=tr;
                d_conf[z].reset(cap);
                h_conf[z].reset(cap);
            }
        }
    }
    ~GpuPackStaging(){
        for(int z=0;z<2;z++){
            if(stream[z]){(void)cudaStreamSynchronize(stream[z]);(void)cudaStreamDestroy(stream[z]);}
            if(copy_done[z])cudaEventDestroy(copy_done[z]);
        }
    }
    GpuPackStaging()=default;
    GpuPackStaging(const GpuPackStaging&)=delete;
    GpuPackStaging& operator=(const GpuPackStaging&)=delete;
    void wait_host_slot(int slot){
        if(slot_used[slot])CUDA_CHECK(cudaEventSynchronize(copy_done[slot]));
    }
    // Featurize whole compact domains on the device. Output rows are contiguous in tid order.
    void featurize_domains(const MmapDB& db,const std::vector<uint32_t>& tids,PackedResidue* out,MemTracker* tr){
        if(!f55.cap)throw std::runtime_error("compact gallery staging was not initialised for device features");
        std::vector<uint64_t> off;
        int slice=0;
        uint64_t out_pos=0;
        for(size_t i=0;i<tids.size();){
            off.clear();
            uint64_t n=0;
            size_t j=i;
            while(j<tids.size()){
                const uint64_t L=db.doms[tids[j]].L;
                if(L>f55.cap)throw std::runtime_error("compact target longer than the GPU featurizer slice");
                if(n+L>f55.cap)break;
                off.push_back(n);n+=L;j++;
            }
            const int slot=slice&1;
            wait_host_slot(slot);
            auto h0=std::chrono::steady_clock::now();
            f55.fill(db,tids.data()+i,off.data(),j-i,slot);
            f55.host_fill_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-h0).count();
            cudaStream_t st=stream[slot];
            f55.ensure_moments(db,tids.data()+i,j-i,st);
            f55.enqueue(slot,n,st,tr);
            CUDA_CHECK(cudaEventRecord(copy_done[slot],st));
            slot_used[slot]=true;
            if(n)f55.launch(slot,n,out+out_pos,st);
            f55.residues+=n;
            out_pos+=n;i=j;slice++;
        }
    }
    void enqueue_pack(int slot,uint64_t n,PackedResidue* out,MemTracker* tr){
        if(n>cap_res)throw std::runtime_error("GPU packing staging overflow");
        if(!n)return;
        if(!h_feat[slot].p)throw std::runtime_error("host feature staging is unavailable for this gallery");
        cudaStream_t st=stream[slot];
        CUDA_CHECK(cudaMemcpyAsync(d_feat[slot].p,h_feat[slot].p,(size_t)n*(size_t)D,cudaMemcpyHostToDevice,st));
        CUDA_CHECK(cudaMemcpyAsync(d_rscale[slot].p,h_rscale[slot].p,(size_t)n*sizeof(float),cudaMemcpyHostToDevice,st));
        CUDA_CHECK(cudaMemcpyAsync(d_aa[slot].p,h_aa[slot].p,(size_t)n,cudaMemcpyHostToDevice,st));
        if(d_conf[slot].p)
            CUDA_CHECK(cudaMemcpyAsync(d_conf[slot].p,h_conf[slot].p,(size_t)n,cudaMemcpyHostToDevice,st));
        CUDA_CHECK(cudaEventRecord(copy_done[slot],st));
        slot_used[slot]=true;
        if(tr)tr->h2d+=(uint64_t)n*((uint64_t)D+sizeof(float)+1u+(d_conf[slot].p!=nullptr));
        const unsigned threads=256;
        uint64_t blocks=(n+threads-1)/threads;
        if(blocks>(uint64_t)std::numeric_limits<int>::max())throw std::runtime_error("packing kernel grid too large");
        pack_raw_residues_kernel<<<(unsigned)blocks,threads,0,st>>>(d_feat[slot].as<uint8_t>(),d_rscale[slot].as<float>(),
            d_aa[slot].as<uint8_t>(),d_conf[slot].as<uint8_t>(),D,n,out);
        CUDA_CHECK(cudaGetLastError());
    }
    void pack(uint64_t n,PackedResidue* out,MemTracker* tr){
        wait_host_slot(0);
        enqueue_pack(0,n,out,tr);
        CUDA_CHECK(cudaStreamSynchronize(stream[0]));
    }
    void synchronize(){
        for(int z=0;z<2;z++)if(stream[z])CUDA_CHECK(cudaStreamSynchronize(stream[z]));
    }
};

static void copy_domain_slice(const MmapDB& db, uint32_t id, size_t start, size_t count,
                              size_t dst, GpuPackStaging& staging, int slot) {
    const auto rows = staging.domain_rows(db, id);
    const size_t dim = db.hdr->dim;
    const uint64_t global = db.doms[id].res_off + start;
    std::memcpy(static_cast<uint8_t*>(staging.h_feat[slot].p) + dst * dim,
                rows.features + start * dim, count * dim);
    std::memcpy(static_cast<float*>(staging.h_rscale[slot].p) + dst,
                rows.scales + start, count * sizeof(float));
    std::memcpy(static_cast<uint8_t*>(staging.h_aa[slot].p) + dst, db.aa_code + global, count);
    if (db.conf_u8)
        std::memcpy(static_cast<uint8_t*>(staging.h_conf[slot].p) + dst, db.conf_u8 + global, count);
}

static void copy_pack_slice_parallel(const MmapDB& db,uint64_t res0,uint64_t n,GpuPackStaging& st,int slot,int max_threads=8){
    st.gathered_tids[slot].clear();
    const int D=(int)db.hdr->dim;
    if(db.conf_u8)std::memcpy(st.h_conf[slot].p,db.conf_u8+res0,n);
    int nt=std::max(1,std::min(max_threads,(int)std::thread::hardware_concurrency()));
    nt=std::min<int>(nt,(int)std::min<uint64_t>(8,std::max<uint64_t>(1,n)));
    if(nt<=1||n<1024){
        std::memcpy(st.h_feat[slot].p,db.feat_u8+res0*(size_t)D,(size_t)n*(size_t)D);
        std::memcpy(st.h_rscale[slot].p,db.rscale_f32+res0,(size_t)n*sizeof(float));
        std::memcpy(st.h_aa[slot].p,db.aa_code+res0,(size_t)n);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve((size_t)nt);
    for(int ti=0;ti<nt;ti++){
        uint64_t begin=n*(uint64_t)ti/(uint64_t)nt;
        uint64_t end=n*(uint64_t)(ti+1)/(uint64_t)nt;
        workers.emplace_back([&,begin,end](){
            if(end<=begin)return;
            std::memcpy((char*)st.h_feat[slot].p+begin*(size_t)D,db.feat_u8+(res0+begin)*(size_t)D,(size_t)(end-begin)*(size_t)D);
            std::memcpy((char*)st.h_rscale[slot].p+begin*sizeof(float),db.rscale_f32+res0+begin,(size_t)(end-begin)*sizeof(float));
            std::memcpy((char*)st.h_aa[slot].p+begin,db.aa_code+res0+begin,(size_t)(end-begin));
        });
    }
    for(std::thread& t:workers)t.join();
}

static void upload_pack_range(const MmapDB& db,uint64_t res0,uint64_t count,
                              GpuPackStaging& st,PackedResidue* out,MemTracker* tr,bool low_host_ram=false){
    st.invalidate_gathers();
    const size_t D=(size_t)db.hdr->dim;
    const DomRec* dom = db.doms;
    const DomRec* last = dom + db.hdr->n_doms;
    if (db.compact_features && st.f55.cap) {
        // Callers pass whole-domain ranges (resident uploads and domain tiles).
        std::vector<uint32_t> tids;
        uint64_t cursor=res0;
        const DomRec* it=std::lower_bound(dom,last,res0,[](const DomRec& entry,uint64_t start){
            return entry.res_off+entry.L<=start;
        });
        for(;it!=last&&cursor<res0+count;++it){
            if(!it->L)continue;
            if(it->res_off!=cursor)throw std::runtime_error("compact device featurization requires whole-domain residue ranges");
            tids.push_back(uint32_t(it-db.doms));
            cursor+=it->L;
        }
        if(cursor!=res0+count)throw std::runtime_error("compact device featurization requires whole-domain residue ranges");
        st.featurize_domains(db,tids,out,tr);
        st.synchronize();
        return;
    }
    if (db.compact_features && count) {
        dom = std::lower_bound(dom, last, res0, [](const DomRec& entry, uint64_t start) {
            return entry.res_off + entry.L <= start;
        });
    }
    int slice=0;
    for(uint64_t pos=0;pos<count;){
        uint64_t n=std::min<uint64_t>(st.cap_res,count-pos);
        const uint64_t g=res0+pos;
        const int slot=slice&1;
        st.wait_host_slot(slot);
        if (!db.compact_features) {
            copy_pack_slice_parallel(db,g,n,st,slot,8);
        } else {
            uint64_t cursor = g;
            while (cursor < g + n && dom != last) {
                const uint64_t end = dom->res_off + dom->L;
                if (end <= cursor) { ++dom; continue; }
                if (dom->res_off > cursor) break;
                const uint64_t next = std::min(end, g + n);
                copy_domain_slice(db, uint32_t(dom - db.doms), cursor - dom->res_off,
                                  next - cursor, cursor - g, st, slot);
                cursor = next;
            }
            if (cursor != g + n) throw std::runtime_error("invalid compact gallery residue order");
        }
        if(low_host_ram){
            db.f_feat.evict_range((size_t)g*D,(size_t)n*D);
            db.f_rscale.evict_range((size_t)g*sizeof(float),(size_t)n*sizeof(float));
            db.f_aa.evict_range((size_t)g,(size_t)n);
            db.f_conf.evict_range((size_t)g,(size_t)n);
        }
        st.enqueue_pack(slot,n,out+pos,tr);
        pos+=n;slice++;
    }
    st.synchronize();
    if(low_host_ram){
        db.f_feat.evict_all();
        db.f_rscale.evict_all();
        db.f_aa.evict_all();
        db.f_conf.evict_all();
    }
}

struct GatherChunk {
    std::vector<uint32_t> tids;
    std::vector<uint64_t> local_off;
    uint64_t total_res=0;
};

static void pread_exact(int fd, void* dst, size_t nbytes, off_t off) {
    auto* p = static_cast<char*>(dst);
    while (nbytes) {
        const ssize_t nread = ::pread(fd, p, nbytes, off);
        if (nread < 0) {
            const int err = errno;
            if (err == EINTR) continue;
            throw std::runtime_error("target gather pread at byte " + std::to_string(off) +
                                     ": " + std::strerror(err));
        }
        if (nread == 0)
            throw std::runtime_error("unexpected EOF in target gather at byte " + std::to_string(off));
        p += nread;
        off += nread;
        nbytes -= (size_t)nread;
    }
}

static size_t gather_io_threads() {
    static const size_t threads = [] {
        const char* env = std::getenv("ZEROP_GATHER_IO_THREADS");
        if (!env || !*env) return 32L;
        char* end = nullptr;
        const long n = std::strtol(env, &end, 10);
        return *end ? 32L : std::clamp(n, 1L, 64L);
    }();
    return threads;
}

// Callers submit disjoint destination spans in ascending file-offset order.
// Each worker owns a copy of read_item, including any decode scratch space.
template<class ReadItem>
static void gather_in_parallel(size_t count, ReadItem read_item) {
    const size_t threads = count < 8 ? 1 : std::min(count, gather_io_threads());
    if (threads == 1) {
        for (size_t i = 0; i < count; ++i) read_item(i);
        return;
    }

    std::atomic<size_t> next{0};
    std::array<std::exception_ptr, 64> errors{};
    auto run = [&](size_t worker, ReadItem& read) {
        try {
            for (size_t i = next.fetch_add(1, std::memory_order_relaxed); i < count;
                 i = next.fetch_add(1, std::memory_order_relaxed))
                read(i);
        } catch (...) {
            errors[worker] = std::current_exception();
            next.store(count, std::memory_order_relaxed);
        }
    };
    std::vector<std::thread> workers;
    workers.reserve(threads - 1);
    try {
        for (size_t i = 1; i < threads; ++i)
            workers.emplace_back([&, i, read = read_item]() mutable { run(i, read); });
    } catch (...) {
        next.store(count, std::memory_order_relaxed);
        for (auto& worker : workers) worker.join();
        throw;
    }
    run(0, read_item);
    for (auto& worker : workers) worker.join();
    for (const auto& error : errors) {
        if (error) std::rethrow_exception(error);
    }
}

static std::vector<GatherChunk> partition_gather_targets(const MmapDB& db,const std::vector<uint32_t>& sorted_unique_tids,uint64_t cap_res){
    if(!cap_res)throw std::runtime_error("zero target gather capacity");
    std::vector<GatherChunk> out;
    GatherChunk cur;
    // DB validation guarantees increasing res_off for nonempty domains.
    for(uint32_t tid:sorted_unique_tids){
        if(tid>=db.hdr->n_doms)throw std::runtime_error("admitted target ID out of range");
        uint64_t L=(uint64_t)db.doms[tid].L;
        if(!L)continue;
        if(L>cap_res)throw std::runtime_error("target gather chunk cannot hold longest admitted target");
        if(cur.total_res&&cur.total_res+L>cap_res){
            out.push_back(std::move(cur));cur=GatherChunk();
        }
        cur.local_off.push_back(cur.total_res);
        cur.tids.push_back(tid);
        cur.total_res+=L;
    }
    if(!cur.tids.empty())out.push_back(std::move(cur));
    return out;
}
static void gather_slice_host(const MmapDB& db,const GatherChunk& chunk,uint64_t start,uint64_t n,GpuPackStaging& st,int slot){
    if (!n) return;
    if (start > chunk.total_res || n > chunk.total_res - start)
        throw std::runtime_error("internal target gather slice out of range");
    const size_t dim = db.hdr->dim;
    const uint64_t end = start + n;
    const auto& offsets = chunk.local_off;
    const size_t first = std::upper_bound(offsets.begin(), offsets.end(), start) - offsets.begin() - 1;
    const size_t last = std::lower_bound(offsets.begin() + first, offsets.end(), end) - offsets.begin();
    auto* feat = st.h_feat[slot].as<uint8_t>();
    auto* scale = st.h_rscale[slot].as<float>();
    auto* aa = st.h_aa[slot].as<uint8_t>();
    gather_in_parallel(last - first, [&](size_t j) {
        const size_t i = first + j;
        const DomRec& dom = db.doms[chunk.tids[i]];
        const uint64_t begin = std::max(offsets[i], start);
        const uint64_t count = std::min(offsets[i] + dom.L, end) - begin;
        const uint64_t src_res = dom.res_off + (begin - offsets[i]);
        const uint64_t dst_res = begin - start;
        pread_exact(db.f_feat.fd, feat + dst_res * dim, count * dim, src_res * dim);
        pread_exact(db.f_rscale.fd, scale + dst_res, count * sizeof(float), src_res * sizeof(float));
        pread_exact(db.f_aa.fd, aa + dst_res, count, src_res);
        if (db.conf_u8)
            pread_exact(db.f_conf.fd, st.h_conf[slot].as<uint8_t>() + dst_res, count, src_res);
    });
}
static void upload_pack_gather_chunk(const MmapDB& db,const GatherChunk& chunk,
                                     GpuPackStaging& st,PackedResidue* out,MemTracker* tr){
    if(db.compact_features){
        st.featurize_domains(db,chunk.tids,out,tr);
        st.synchronize();
        return;
    }
    if (st.gathered_db != &db) {
        st.invalidate_gathers();
        st.gathered_db = &db;
    }
    for(uint64_t pos=0;pos<chunk.total_res;){
        uint64_t n=std::min<uint64_t>(st.cap_res,chunk.total_res-pos);
        const bool whole = n == chunk.total_res;
        int slot = st.next_gather_slot;
        if (whole && st.gathered_tids[slot ^ 1] == chunk.tids) slot ^= 1;
        st.wait_host_slot(slot);
        if (!whole || st.gathered_tids[slot] != chunk.tids) {
            st.gathered_tids[slot].clear();
            gather_slice_host(db,chunk,pos,n,st,slot);
            if (whole) st.gathered_tids[slot] = chunk.tids;
        }
        st.enqueue_pack(slot,n,out+pos,tr);
        pos+=n;
        st.next_gather_slot = slot ^ 1;
    }
    st.synchronize();
}


// ---------------- zero-parameter windowed diagonal Stage-1 (diag) ----------------
// The sign matrix is a deterministic counter hash.  Bit 1 means -1, bit 0 means +1.
__host__ __device__ static constexpr int diag_sign_words(int d) {
    return d == 512 ? 16 : 8;
}
__host__ __device__ static inline int diag_span_len(uint32_t qL, uint32_t tL, int w) {
    int qe = (int)qL > w ? (int)qL : w;
    int te = (int)tL > w ? (int)tL : w;
    return qe + te - 2 * w + 1;
}
__host__ __device__ static inline int diag_span_offset(uint32_t qL, int w) {
    return ((int)qL > w ? (int)qL : w) - w;
}

struct DiagDomMeta {
    uint64_t res_off;
    uint32_t win_begin;
    uint32_t chunk_begin;
    uint32_t nwin;
    uint32_t L;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(DiagDomMeta) == 32, "DiagDomMeta must be 32 bytes");

struct DiagWindowMatrix {
    DevBuf meta, codes, scales, rcp_tsmax, rows, precise, confidence, nonzero;
    DevBuf negative, active, lut;
    uint64_t nwin = 0, bytes = 0;
};

static int diag_conf_storage_words(int w) { return diag_conf_words(w) + 1; }
static constexpr unsigned DIAG_UNIT_MASS = 255u * 255u;

static std::vector<DiagDomMeta> diag_make_metas(const std::vector<uint64_t>& res_off,
                                                const std::vector<uint32_t>& lens,
                                                const std::vector<uint8_t>& alignable,
                                                int w, int stride,
                                                uint64_t& total_windows, uint64_t& total_chunks,
                                                uint64_t win_base = 0, uint64_t chunk_base = 0) {
    std::vector<DiagDomMeta> out(lens.size());
    total_windows = win_base; total_chunks = chunk_base;
    for (size_t i = 0; i < lens.size(); i++) {
        uint32_t nw = diag_window_count(lens[i], w, stride, alignable[i] != 0);
        if (total_windows + nw > UINT32_MAX)
            throw std::runtime_error("diag window matrix exceeds uint32 window offsets");
        DiagDomMeta m{};
        m.res_off = lens[i] ? res_off[i] : 0;
        m.win_begin = (uint32_t)total_windows;
        m.chunk_begin = (uint32_t)total_chunks;
        m.nwin = nw;
        m.L = lens[i];
        out[i] = m;
        total_windows += nw;
        total_chunks += (nw + 15u) / 16u;
    }
    return out;
}

template<int BITS, bool Ternary = false>
__global__ void diag_build_windows_kernel(const PackedResidue* __restrict pack,
                                          const DiagDomMeta* __restrict metas, int ndom,
                                          const uint32_t* __restrict signbits,
                                          int w, int d, int stride, uint64_t win_base, uint64_t win_end,
                                          int8_t* __restrict codes, float* __restrict scales,
                                          uint8_t* __restrict confidence, uint8_t* __restrict nonzero,
                                          int8_t* __restrict negative, int* __restrict active) {

    __shared__ float x[1100];
    __shared__ float proj[BITS == 1 ? 512 : 256];
    __shared__ float red[128];
    __shared__ float scale_sh;
    __shared__ double ternary_threshold;
    const int tid = threadIdx.x;
    const int K = 55 * w;
    const int sign_words = diag_sign_words(d);
    const int row_bytes = d * BITS / 8;
    const int conf_words = (w + 3) / 4;
    const int conf_stride = (conf_words + 1) * sizeof(uint32_t);
    const float inv_norm = 1.0f / sqrtf((float)w * (float)d);
    for (uint64_t win = win_base + blockIdx.x; win < win_end; win += gridDim.x) {
        int lo = 0, hi = ndom - 1;
        while (lo <= hi) {
            int mid = (lo + hi) >> 1;
            if ((uint64_t)metas[mid].win_begin <= win) lo = mid + 1;
            else hi = mid - 1;
        }
        // Empty records share the following nonempty record's start, so the
        // last start <= win is always the record that owns this window.
        DiagDomMeta dm = metas[hi];
        uint32_t local = (uint32_t)(win - (uint64_t)dm.win_begin);
        uint32_t pos = local * (uint32_t)stride;
        if ((confidence || nonzero) && tid < 32) {
            const uint8_t p = tid < w && pos + tid < dm.L ? pack[dm.res_off + pos + tid].conf : 0;
            if (confidence) {
                if (tid < conf_stride - (int)sizeof(uint32_t))
                    confidence[win * conf_stride + tid] = p;
                if (tid == 0) {
                    auto* weights = reinterpret_cast<uint32_t*>(confidence + win * conf_stride);
                    const unsigned len = min((unsigned)w, dm.L - pos);
                    weights[conf_words] = __float_as_uint(__fdiv_rn(1.0f, (float)(DIAG_UNIT_MASS * len)));
                }
            }
            if (nonzero) {
                const bool any = __any_sync(0xffffffffu, p != 0);
                if (tid == 0) nonzero[win] = any;
            }
        }
        for (int idx = tid; idx < K; idx += blockDim.x) {
            int ri = idx / 55;
            int f = idx - ri * 55;
            float xv = 0.0f;
            uint32_t rp = pos + (uint32_t)ri;
            if (rp < dm.L) {
                const PackedResidue* r = pack + dm.res_off + (uint64_t)rp;
                xv = __fmul_rn((float)r->feat[f], r->rscale);
                if ((confidence || nonzero) && r->conf != 255)
                    xv = __fmul_rn(xv, (float)r->conf * (1.0f / 255.0f));
                xv = __fmul_rn(xv, inv_norm);
            }
            x[idx] = xv;
        }
        __syncthreads();
        float mymax = 0.0f;
        for (int c = tid; c < d; c += blockDim.x) {
            float acc = 0.0f;
            const int word_c = c >> 5;
            const uint32_t bit = 1u << (c & 31);
            for (int k = 0; k < K; k++) {
                bool neg = (signbits[(size_t)k * sign_words + word_c] & bit) != 0u;
                acc = neg ? __fsub_rn(acc, x[k]) : __fadd_rn(acc, x[k]);
            }
            if constexpr (Ternary) {
                proj[c] = acc;
            } else if constexpr (BITS == 1) {
                const uint32_t word = __ballot_sync(0xffffffffu, acc >= 0.0f);
                if ((tid & 31) == 0)
                    reinterpret_cast<uint32_t*>(codes + win * row_bytes)[word_c] = word;
            } else {
                proj[c] = acc;
                mymax = fmaxf(mymax, fabsf(acc));
            }
        }
        if constexpr (Ternary) {
            __syncthreads();
            if (tid == 0) {
                double sum2 = 0.0;
                for (int c = 0; c < d; c++)
                    sum2 = __dadd_rn(sum2, __dmul_rn(proj[c], proj[c]));
                ternary_threshold = 0.6120 * sqrt(sum2 / d);
            }
            __syncthreads();
            auto* pos = reinterpret_cast<uint32_t*>(codes + win * row_bytes);
            auto* neg = reinterpret_cast<uint32_t*>(negative + win * row_bytes);
            for (int c = tid; c < d; c += blockDim.x) {
                const uint32_t p = __ballot_sync(0xffffffffu, (double)proj[c] > ternary_threshold);
                const uint32_t n = __ballot_sync(0xffffffffu, (double)proj[c] < -ternary_threshold);
                if ((tid & 31) == 0) {
                    pos[c >> 5] = p;
                    neg[c >> 5] = n;
                }
            }
            __syncthreads();
            if (tid == 0) {
                int count = 0;
                for (int k = 0; k < d / 32; k++) count += __popc(pos[k] | neg[k]);
                active[win] = count;
            }
        } else if constexpr (BITS != 1) {
            constexpr int qmax = BITS == 8 ? 127 : 7;
            red[tid] = mymax;
            __syncthreads();
            #pragma unroll
            for (int off = 64; off > 0; off >>= 1) {
                if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
                __syncthreads();
            }
            if (tid == 0) {
                float mx = red[0];
                scale_sh = (mx == 0.0f) ? 0.0f : __fdiv_rn(mx, (float)qmax);
                scales[win] = scale_sh;
            }
            __syncthreads();
            const float sc = scale_sh;
            for (int b = tid; b < row_bytes; b += blockDim.x) {
                constexpr int dims_per_byte = 8 / BITS;
                unsigned packed = 0;
                #pragma unroll
                for (int j = 0; j < dims_per_byte; j++) {
                    int q = sc == 0.0f ? 0 : __float2int_rn(__fdiv_rn(proj[b * dims_per_byte + j], sc));
                    q = min(qmax, max(-qmax, q));
                    packed |= (q & ((1u << BITS) - 1u)) << (j * BITS);
                }
                reinterpret_cast<uint8_t*>(codes)[win * row_bytes + b] = (uint8_t)packed;
            }
        }
        __syncthreads();
    }
}

__global__ void diag_tsmax_kernel(const DiagDomMeta* __restrict metas, int ndom,
                                  const float* __restrict scales,
                                  float* __restrict rcp_tsmax) {
    for (unsigned di = blockIdx.x; di < (unsigned)ndom; di += gridDim.x) {
        DiagDomMeta dm = metas[di];
        uint32_t nch = (dm.nwin + 15u) / 16u;
        for (uint32_t ch = threadIdx.x; ch < nch; ch += blockDim.x) {
            uint32_t begin = ch * 16u;
            uint32_t end = min(dm.nwin, begin + 16u);
            float mx = 0.0f;
            for (uint32_t z = begin; z < end; z++) mx = fmaxf(mx, scales[(uint64_t)dm.win_begin + z]);
            rcp_tsmax[(uint64_t)dm.chunk_begin + ch] = mx > 0.0f ? __fdiv_rn(1.0f, mx) : 0.0f;
        }
    }
}

static uint64_t diag_matrix_bytes(uint64_t domains, uint64_t windows, uint64_t chunks,
                                  int d, int bits, int conf_words) {
    return domains * sizeof(DiagDomMeta) + windows * (d * bits / 8 + conf_words * sizeof(uint32_t)) +
           (bits == 1 ? 0 : (windows + chunks) * sizeof(float));
}

static void diag_alloc_matrix(DiagWindowMatrix& out, size_t domains, uint64_t windows,
                              uint64_t chunks, int d, int bits, MemTracker& mem, int conf_words = 0) {
    out.meta.tr = out.codes.tr = out.scales.tr = out.rcp_tsmax.tr = out.confidence.tr = &mem;
    out.meta.reset(domains * sizeof(DiagDomMeta));
    out.codes.reset(windows * (d * bits / 8));
    out.scales.reset(bits == 1 ? 0 : windows * sizeof(float));
    out.rcp_tsmax.reset(bits == 1 ? 0 : chunks * sizeof(float));
    out.confidence.reset(windows * conf_words * sizeof(uint32_t));
    out.bytes = diag_matrix_bytes(domains, windows, chunks, d, bits, conf_words);
}

static void diag_build_window_matrix(const PackedResidue* pack, const std::vector<DiagDomMeta>& hmeta,
                                     uint32_t dom_base, uint64_t win_base, uint64_t win_end,
                                     const uint32_t* signbits, int w, int d, int bits, int stride,
                                     bool need_tsmax, MemTracker& mem, DiagWindowMatrix& out, bool ternary = false) {
    if (hmeta.empty()) return;
    auto* meta = out.meta.as<DiagDomMeta>() + dom_base;
    memcpy_h2d(meta, hmeta.data(), hmeta.size() * sizeof(DiagDomMeta), &mem);
    if (win_end != win_base) {
        unsigned grid = (unsigned)std::min<uint64_t>(4096, win_end - win_base);
        auto build = [&](auto width) {
            diag_build_windows_kernel<decltype(width)::value><<<grid, 128>>>(
                pack, meta, (int)hmeta.size(), signbits, w, d, stride, win_base, win_end,
                out.codes.as<int8_t>(), out.scales.as<float>(),
                out.confidence.as<uint8_t>(), out.nonzero.as<uint8_t>(), nullptr, nullptr);
        };
        if (ternary) {
            diag_build_windows_kernel<1, true><<<grid, 128>>>(
                pack, meta, (int)hmeta.size(), signbits, w, d, stride, win_base, win_end,
                out.codes.as<int8_t>(), nullptr, out.confidence.as<uint8_t>(), nullptr,
                out.negative.as<int8_t>(), out.active.as<int>());
        } else if (bits == 8) build(std::integral_constant<int, 8>{});
        else if (bits == 4) build(std::integral_constant<int, 4>{});
        else build(std::integral_constant<int, 1>{});
        CUDA_CHECK(cudaGetLastError());
        if (need_tsmax && bits != 1) {
            grid = (unsigned)std::min<size_t>(1024, hmeta.size());
            diag_tsmax_kernel<<<grid, 128>>>(meta, (int)hmeta.size(), out.scales.as<float>(),
                                             out.rcp_tsmax.as<float>());
            CUDA_CHECK(cudaGetLastError());
        }
    }
    out.nwin = win_end;
    CUDA_CHECK(cudaDeviceSynchronize());
}

__device__ __forceinline__ int diag_unpack(const int8_t* codes, size_t i, int bits) {
    if (bits == 8) return codes[i];
    const auto* bytes = reinterpret_cast<const uint8_t*>(codes);
    if (bits == 1) return 2 * ((bytes[i >> 3] >> (i & 7)) & 1) - 1;
    const int nibble = (bytes[i >> 1] >> ((i & 1) * 4)) & 15;
    return (nibble ^ 8) - 8;
}

struct DiagQueryRow {
    float alpha, beta;
    union {
        float bq;
        int h_thresh;
    };
    int ill_conditioned;
};

struct DiagPreciseRow {
    double mu_unscaled, scale_over_sigma;
};

struct DiagNullMoments {
    std::vector<double> mean, cov;
    uint64_t ntargets = 0, nwindows = 0;
    std::vector<uint32_t> tids;
};

struct DiagRuntimeState {
    DevBuf signs, d_mean64, d_cov64, qvalues, qproduct, null_codes, histogram;
    DiagNullMoments nullmom;
    double build_s = 0.0, null_s = 0.0, kernel_s = 0.0;
    uint64_t index_bytes = 0, target_windows = 0, query_windows = 0, longq_grouped_pairs = 0;
    bool index_resident = false;
};

constexpr int DIAG_STATS_ROWS = 32768;

__global__ void diag_dequant_query(const int8_t* codes, const float* scales,
                                   int cells, int d, int bits, const int8_t* negative, double* values) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < cells) {
        const int q = diag_unpack(codes, i, bits);
        values[i] = negative ? (q - diag_unpack(negative, i, 1)) / 2
                             : (double)q * (bits == 1 ? 1.0 : scales[i / d]);
    }
}

template<int D>
__global__ void diag_finish_query_stats(const int8_t* codes, const float* scales,
                                        const double* values, const double* product,
                                        const double* mean, int rows, int bits, float tau, const int* active,
                                        DiagQueryRow* stats, DiagPreciseRow* precise) {
    const int row = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    if (row >= rows) return;
    double mu_unscaled = 0.0, var = 0.0;
    #pragma unroll
    for (int c = lane; c < D; c += 32) {
        const int i = row * D + c;
        const double q = active ? values[i] : diag_unpack(codes, i, bits);
        mu_unscaled = __dadd_rn(mu_unscaled, __dmul_rn(q, mean[c]));
        var = __dadd_rn(var, __dmul_rn(values[i], product[i]));
    }
    #pragma unroll
    for (int step = 16; step > 0; step >>= 1) {
        mu_unscaled += __shfl_down_sync(0xffffffffu, mu_unscaled, step);
        var += __shfl_down_sync(0xffffffffu, var, step);
    }
    if (lane == 0) {
        const double sc = bits == 1 ? 1.0 : scales[row];
        const double sigma = sqrt(fmax(var, 1e-12));
        const double mu = sc * mu_unscaled;
        const double alpha = sc / sigma, beta = __dadd_rn(mu / sigma, tau);
        const float bq = beta > 0.0 && alpha > 0.0 ? (float)(beta / alpha) : -1.0f;
        DiagQueryRow stat{(float)alpha, (float)beta, {bq}, sigma < 1e-4 || fabs(mu) > 1e4 * sigma};
        if (bits == 1) {
            const int dimensions = active ? active[row] : D;
            stat.h_thresh = stat.beta <= 0.0f ? dimensions + 1 :
                (bq > dimensions + 2.0f ? -1 : __float2int_ru(0.5f * (dimensions - bq)) + 1);
        }
        stats[row] = stat;
        precise[row] = {mu_unscaled, alpha};
    }
}

static void diag_compute_query_stats_gpu(DiagWindowMatrix& out, int d, int bits, float tau,
                                         cublasHandle_t blas, DiagRuntimeState& rt,
                                         MemTracker& mem) {
    out.rows.tr = out.precise.tr = &mem;
    out.rows.reset(out.nwin * sizeof(DiagQueryRow));
    out.precise.reset(out.nwin * sizeof(DiagPreciseRow));
    constexpr double one = 1.0, zero = 0.0;
    double* values = rt.qvalues.as<double>();
    double* product = rt.qproduct.as<double>();
    for (uint64_t base = 0; base < out.nwin; base += DIAG_STATS_ROWS) {
        const int rows = (int)std::min<uint64_t>(DIAG_STATS_ROWS, out.nwin - base);
        const int cells = rows * d;
        const int8_t* codes = out.codes.as<int8_t>() + base * (d * bits / 8);
        const float* scales = bits == 1 ? nullptr : out.scales.as<float>() + base;
        const auto* negative = out.negative.p ? out.negative.as<int8_t>() + base * (d / 8) : nullptr;
        const auto* active = out.active.p ? out.active.as<int>() + base : nullptr;
        diag_dequant_query<<<(cells + 255) / 256, 256>>>(codes, scales, cells, d, bits, negative, values);
        CUDA_CHECK(cudaGetLastError());
        // cuBLAS sees each row of V as a column. Transpose the row-major
        // covariance storage to apply the same cov[i, j] as the host matvec.
        if (cublasDgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, d, rows, d,
                        &one, rt.d_cov64.as<double>(), d, values, d,
                        &zero, product, d) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasDgemm diag query covariance failed");
        auto* stats = out.rows.as<DiagQueryRow>() + base;
        auto* precise = out.precise.as<DiagPreciseRow>() + base;
        if (d == 128)
            diag_finish_query_stats<128><<<(rows + 7) / 8, 256>>>(
                codes, scales, values, product, rt.d_mean64.as<double>(), rows, bits, tau, active, stats, precise);
        else if (d == 256)
            diag_finish_query_stats<256><<<(rows + 7) / 8, 256>>>(
                codes, scales, values, product, rt.d_mean64.as<double>(), rows, bits, tau, active, stats, precise);
        else
            diag_finish_query_stats<512><<<(rows + 7) / 8, 256>>>(
                codes, scales, values, product, rt.d_mean64.as<double>(), rows, bits, tau, active, stats, precise);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());
}

struct DiagNullChunk {
    GatherChunk pack;
    uint64_t windows = 0;
};


__global__ void diag_sum_null(const int8_t* codes, const float* scales, const uint8_t* nonzero,
                               uint64_t first, uint64_t windows, uint64_t total,
                               int d, int bits, double* partial) {
    const int b = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t lo = max(first, total * b / DIAG_NULL_BLOCKS);
    const uint64_t hi = min(first + windows, total * (b + 1) / DIAG_NULL_BLOCKS);
    if (lo >= hi) return;
    double sum = partial[b * d + c];
    for (uint64_t r = lo - first; r < hi - first; r++) {
        if (nonzero && !nonzero[r]) continue;
        const double sc = bits == 1 ? 1.0 : scales[r];
        sum = __dadd_rn(sum, __dmul_rn(sc, diag_unpack(codes, r * d + c, bits)));
    }
    partial[b * d + c] = sum;
}

__global__ void diag_center_null(const int8_t* codes, const float* scales, const uint8_t* nonzero,
                                 const double* mean,
                                 size_t cells, int d, int bits, double* centered) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < cells; i += gridDim.x * blockDim.x) {
        double v = nonzero && !nonzero[i / d] ? 0.0 :
            (double)diag_unpack(codes, i, bits) * (bits == 1 ? 1.0 : scales[i / d]);
        centered[i] = v - mean[i % d];
    }
}

__global__ void diag_compact_null_codes(const uint4* codes, const uint8_t* nonzero,
                                        unsigned windows, int words, uint4* out, unsigned* count) {
    const unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= windows || !nonzero[row]) return;
    // The histogram depends on counts, so the order of the retained rows is irrelevant.
    const size_t slot = atomicAdd(count, 1u);
    for (int k = 0; k < words; ++k) out[slot * words + k] = codes[(size_t)row * words + k];
}

static DiagNullMoments diag_prepare_null(const MmapDB& tdb, const Options& opt,
                                         GpuPackStaging& packst, const uint32_t* signbits,
                                         cublasHandle_t blas, MemTracker& mem,
                                         const std::vector<uint32_t>& tids, DevBuf* empirical_codes = nullptr) {
    if (tids.empty()) throw std::runtime_error("diag null population is empty (no alignable targets)");
    constexpr uint64_t window_limit = 65536, pack_limit = (256ull << 20) / sizeof(PackedResidue);
    const int d = opt.diag_d, bits = opt.diag_bits;
    DiagNullMoments out;
    out.ntargets = tids.size();
    out.tids = tids;
    std::vector<DiagNullChunk> chunks(1);
    for (uint32_t tid : tids) {
        uint32_t L = tdb.doms[tid].L;
        uint32_t nw = diag_window_count(L, opt.diag_w, opt.diag_tstride, true);
        if (chunks.back().windows + nw > window_limit || chunks.back().pack.total_res + L > pack_limit)
            chunks.emplace_back();
        DiagNullChunk& chunk = chunks.back();
        chunk.pack.tids.push_back(tid);
        chunk.pack.local_off.push_back(chunk.pack.total_res);
        chunk.pack.total_res += L;
        chunk.windows += nw;
        out.nwindows += nw;
    }
    size_t max_domains = 0;
    uint64_t max_res = 0, max_windows = 0;
    for (const auto& chunk : chunks) {
        max_domains = std::max(max_domains, chunk.pack.tids.size());
        max_res = std::max(max_res, chunk.pack.total_res);
        max_windows = std::max(max_windows, chunk.windows);
    }

    DevBuf dpack(&mem);
    dpack.reset(max_res * sizeof(PackedResidue));
    DiagWindowMatrix wm;
    diag_alloc_matrix(wm, max_domains, max_windows, 0, d, bits, mem);
    // An all-zero sign window would otherwise enter the null as all +1.
    wm.nonzero.tr = &mem;
    if (tdb.conf_u8) wm.nonzero.reset(max_windows);
    auto build_chunk = [&](const DiagNullChunk& chunk) {
        upload_pack_gather_chunk(tdb, chunk.pack, packst, dpack.as<PackedResidue>(), &mem);
        if (opt.low_host_ram) {
            for (uint32_t tid : chunk.pack.tids) {
                const DomRec& dom = tdb.doms[tid];
                tdb.f_feat.evict_range(dom.res_off * 55u, dom.L * 55u);
                tdb.f_rscale.evict_range(dom.res_off * sizeof(float), dom.L * sizeof(float));
                tdb.f_aa.evict_range(dom.res_off, dom.L);
                tdb.f_conf.evict_range(dom.res_off, dom.L);
            }
            tdb.f_feat.evict_all();
            tdb.f_rscale.evict_all();
            tdb.f_aa.evict_all();
            tdb.f_conf.evict_all();
        }
        std::vector<uint32_t> lens;
        lens.reserve(chunk.pack.tids.size());
        for (uint32_t tid : chunk.pack.tids) lens.push_back(tdb.doms[tid].L);
        uint64_t nw, nch;
        auto meta = diag_make_metas(chunk.pack.local_off, lens, std::vector<uint8_t>(lens.size(), 1),
                                   opt.diag_w, opt.diag_tstride, nw, nch);
        diag_build_window_matrix(dpack.as<PackedResidue>(), meta, 0, 0, nw, signbits,
                                 opt.diag_w, d, bits, opt.diag_tstride, false, mem, wm);
    };

    const size_t row_bytes = d * bits / 8;
    const bool need_moments = !empirical_codes || !opt.diag_save_index.empty();
    const bool compact = empirical_codes && wm.nonzero.p;
    DevBuf count(&mem), dpartial(&mem);
    if (compact) {
        count.reset(sizeof(unsigned));
        CUDA_CHECK(cudaMemset(count.p, 0, count.bytes));
    }
    // Each logical block adds consecutive samples in order across packed chunks.
    std::vector<double> partial;
    if (need_moments) {
        partial.resize(DIAG_NULL_BLOCKS * d);
        dpartial.reset(partial.size() * sizeof(double));
        CUDA_CHECK(cudaMemset(dpartial.p, 0, dpartial.bytes));
    }
    uint64_t first = 0;
    for (const auto& chunk : chunks) {
        build_chunk(chunk);
        if (compact) {
            diag_compact_null_codes<<<(chunk.windows + 255) / 256, 256>>>(
                wm.codes.as<uint4>(), wm.nonzero.as<uint8_t>(), chunk.windows,
                row_bytes / sizeof(uint4), empirical_codes->as<uint4>(), count.as<unsigned>());
            CUDA_CHECK(cudaGetLastError());
        } else if (empirical_codes) {
            CUDA_CHECK(cudaMemcpy(empirical_codes->as<int8_t>() + first * row_bytes, wm.codes.p,
                                  chunk.windows * row_bytes, cudaMemcpyDeviceToDevice));
        }
        if (need_moments) {
            diag_sum_null<<<dim3(d / 32, DIAG_NULL_BLOCKS), 32>>>(
                wm.codes.as<int8_t>(), wm.scales.as<float>(), wm.nonzero.as<uint8_t>(),
                first, chunk.windows, out.nwindows, d, bits, dpartial.as<double>());
            CUDA_CHECK(cudaGetLastError());
        }
        first += chunk.windows;
    }
    unsigned retained = 0;
    if (compact) memcpy_d2h(&retained, count.p, sizeof(retained));
    if (!need_moments) {
        if (compact) out.nwindows = retained;
        return out;
    }

    memcpy_d2h(partial.data(), dpartial.p, dpartial.bytes);
    out.mean.assign(d, 0.0);
    const double invw = 1.0 / (double)out.nwindows, one = 1.0;
    for (int c = 0; c < d; c++) {
        for (int b = 0; b < DIAG_NULL_BLOCKS; b++) out.mean[c] += partial[b * d + c];
        out.mean[c] *= invw;
    }

    DevBuf dmean(&mem), centered(&mem), dcov(&mem);
    dmean.reset(d * sizeof(double));
    centered.reset(max_windows * d * sizeof(double));
    dcov.reset(d * d * sizeof(double));
    memcpy_h2d(dmean.p, out.mean.data(), dmean.bytes, &mem);
    CUDA_CHECK(cudaMemset(dcov.p, 0, dcov.bytes));
    for (const auto& chunk : chunks) {
        build_chunk(chunk);
        size_t cells = chunk.windows * d;
        unsigned grid = (unsigned)std::min<size_t>(4096, (cells + 255) / 256);
        diag_center_null<<<grid, 256>>>(wm.codes.as<int8_t>(), wm.scales.as<float>(),
                                       wm.nonzero.as<uint8_t>(), dmean.as<double>(),
                                       cells, d, bits, centered.as<double>());
        CUDA_CHECK(cudaGetLastError());
        if (cublasDgemm(blas, CUBLAS_OP_N, CUBLAS_OP_T, d, d, (int)chunk.windows,
                        &one, centered.as<double>(), d, centered.as<double>(), d,
                        &one, dcov.as<double>(), d) != CUBLAS_STATUS_SUCCESS)
            throw std::runtime_error("cublasDgemm diag null covariance failed");
    }
    out.cov.resize(d * d);
    memcpy_d2h(out.cov.data(), dcov.p, dcov.bytes);
    for (double& value : out.cov) value *= invw;
    if (compact) out.nwindows = retained;
    return out;
}

static void diag_make_query_metas(const std::vector<uint64_t>& qoff,
                                  const std::vector<int>& qlens,
                                  int w, int stride,
                                  std::vector<DiagDomMeta>& meta,
                                  uint64_t& total_rows) {
    std::vector<uint32_t> lens(qlens.size());
    std::vector<uint8_t> aln(qlens.size(), 1);
    for (size_t i = 0; i < qlens.size(); i++) lens[i] = (uint32_t)qlens[i];
    uint64_t nch = 0;
    meta = diag_make_metas(qoff, lens, aln, w, stride, total_rows, nch);
}

static void diag_prepare_empirical(DiagWindowMatrix& out, const Options& opt,
                                   DiagRuntimeState& rt, MemTracker& mem);

static void diag_prepare_query_matrix(const PackedResidue* qpack,
                                      const std::vector<PackedResidue>& qpack_host,
                                      bool reverse_orientation,
                                      const std::vector<uint64_t>& qoff,
                                      const std::vector<int>& qlens,
                                      const std::vector<DiagDomMeta>& meta,
                                      uint64_t total_rows,
                                      cublasHandle_t blas, DiagRuntimeState& rt,
                                      const Options& opt,
                                      MemTracker& mem,
                                      DiagWindowMatrix& out) {
    auto t0 = std::chrono::steady_clock::now();
    DevBuf reverse_pack(&mem);
    if (reverse_orientation) {
        std::vector<PackedResidue> host(qpack_host.size());
        for (size_t z = 0; z < qlens.size(); z++) {
            uint64_t base = qoff[z];
            int L = qlens[z];
            for (int i = 0; i < L; i++) host[base + (uint64_t)i] = qpack_host[base + (uint64_t)(L - 1 - i)];
        }
        reverse_pack.reset(host.size() * sizeof(PackedResidue));
        if (!host.empty()) memcpy_h2d(reverse_pack.p, host.data(), reverse_pack.bytes, &mem);
        qpack = reverse_pack.as<PackedResidue>();
    }
    diag_alloc_matrix(out, meta.size(), total_rows, 0, opt.diag_d, opt.diag_bits, mem,
                      opt.conf_weight ? diag_conf_storage_words(opt.diag_w) : 0);
    if (opt.diag_ternary) {
        out.negative.tr = out.active.tr = &mem;
        out.negative.reset(total_rows * (opt.diag_d / 8));
        out.active.reset(total_rows * sizeof(int));
    }
    diag_build_window_matrix(qpack, meta, 0, 0, total_rows, rt.signs.as<uint32_t>(),
                             opt.diag_w, opt.diag_d, opt.diag_bits, opt.diag_qstride, false, mem, out, opt.diag_ternary);
    reverse_pack.reset(0);
    if (opt.diag_empirical) diag_prepare_empirical(out, opt, rt, mem);
    else diag_compute_query_stats_gpu(out, opt.diag_d, opt.diag_bits, opt.diag_tau, blas, rt, mem);
    rt.build_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

constexpr int DIAG_THREADS = 256, DIAG_WARPS = DIAG_THREADS / 32;
constexpr int DIAG_TARGET_ROWS = 32;
constexpr uint32_t DIAG_MAX_QFIX = 262144;
constexpr unsigned DIAG_WARP_MASK = 0xffffffffu;

__host__ __device__ static inline bool diag_wide_bins(uint32_t nq, uint32_t nt) {
    return (uint64_t)(nq < nt ? nq : nt) * DIAG_MAX_QFIX > INT32_MAX;
}

struct DiagQueryView {
    const int8_t* codes;
    const DiagQueryRow* rows;
    const DiagPreciseRow* precise;
    const int8_t* negative;
    const int* active;
    const uint16_t* lut;
    const uint32_t* confidence;
};

struct DiagCellConfidence {
    const uint32_t* target;
    int words;
};

struct DiagScoreParams {
    DiagQueryView query[2];
    const DiagDomMeta* qmeta;
    const int8_t* tcodes;
    const float* tscale;
    const float* rcp_tsmax;
    const DiagDomMeta* tmeta;
    DiagCellConfidence confidence;
    int tile_n, batch_q, ldc, w, qstride, tstride, band, top2_band, orientations;
    uint64_t batch_reciprocal;
    uint32_t diag_cap, shared_slab_bytes;
    bool has_wide_pairs;
    float tau;
    void* slabs;
    float* scores;
    const int* fallback_qids;
    const int* fallback_tids;
    bool top3;
};

__host__ __device__ static constexpr int diag_group_qrows(int d, int bits) {
    // Bound the live A fragments for the 256D scaled-code kernels.
    return bits != 1 && d == 256 ? 128 : 256;
}

__host__ __device__ static constexpr int diag_group_brows(int bits) {
    return bits == 1 ? 128 : 64;
}

constexpr int DIAG_GROUP_TROWS = 512;
constexpr int DIAG_GROUP_DOMAINS = 8, DIAG_GROUP_MAX_LEN = 1024, DIAG_LONGQ_MAX_LEN = 4096;
constexpr int DIAG_GROUP_STATIC_BYTES = 3 << 10;

template<int RowBytes, int TargetRows = DIAG_TARGET_ROWS>
__device__ __forceinline__ void diag_stage_target(int8_t* dst, const int8_t* src, int rows, int tid) {
    constexpr int words_per_row = RowBytes / 16;
    constexpr int stride = RowBytes + 16;
    #pragma unroll
    for (int i = tid; i < TargetRows * words_per_row; i += DIAG_THREADS) {
        const int row = i / words_per_row, k = (i % words_per_row) * 16;
        void* out = dst + row * stride + k;
        if (row < rows) {
            const void* in = src + row * RowBytes + k;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            unsigned addr = (unsigned)__cvta_generic_to_shared(out);
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(addr), "l"(in) : "memory");
#else
            *static_cast<uint4*>(out) = *static_cast<const uint4*>(in);
#endif
        } else {
            *static_cast<uint4*>(out) = uint4{};
        }
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}

__device__ __forceinline__ void diag_wait_target() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
    __syncthreads();
}

__device__ __forceinline__ uint32_t diag_code_word(const int8_t* row, int k) {
    return *reinterpret_cast<const uint32_t*>(row + k);
}

template<int D, int BITS>
struct DiagMmaLayout {
    static constexpr int row_bytes = D * BITS / 8;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    static constexpr int kbytes = 32;
#else
    static constexpr int kbytes = 16;
#endif
    static constexpr int steps = (row_bytes + kbytes - 1) / kbytes;
    static constexpr int a_regs = kbytes / 8;
};

template<int BITS>
__device__ __forceinline__ void diag_mma8(int& c0, int& c1, uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    if constexpr (BITS == 8)
        asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};"
            : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
    else if constexpr (BITS == 4)
        asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.s4.s32 {%0,%1},{%2},{%3},{%0,%1};"
            : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
    else
        asm volatile("mma.sync.aligned.m8n8k128.row.col.s32.b1.b1.s32.xor.popc {%0,%1},{%2},{%3},{%0,%1};"
            : "+r"(c0), "+r"(c1) : "r"(a), "r"(b));
#else
    (void)c0; (void)c1; (void)a; (void)b;
#endif
}

template<int BITS, int ARegs>
__device__ __forceinline__ void diag_mma_words(int (&acc)[2][2], const uint32_t (&a)[ARegs],
                                              uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (BITS == 8)
        v2_mma_step(acc[0][0], acc[0][1], acc[1][0], acc[1][1], a[0], a[1], a[2], a[3], b0, b1);
    else if constexpr (BITS == 4)
        asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+r"(acc[0][0]), "+r"(acc[0][1]), "+r"(acc[1][0]), "+r"(acc[1][1])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    else
        asm volatile("mma.sync.aligned.m16n8k256.row.col.s32.b1.b1.s32.xor.popc {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
            : "+r"(acc[0][0]), "+r"(acc[0][1]), "+r"(acc[1][0]), "+r"(acc[1][1])
            : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    diag_mma8<BITS>(acc[0][0], acc[0][1], a[0], b0);
    diag_mma8<BITS>(acc[1][0], acc[1][1], a[1], b0);
#endif
}

template<int D, int BITS, bool Ternary = false>
__device__ __forceinline__ void diag_mma(int (&acc)[2][2],
                                        const uint32_t (&a)[DiagMmaLayout<D, BITS>::a_regs],
                                        const int8_t* b, int k, int tig,
                                        const uint32_t (*negative)[DiagMmaLayout<D, BITS>::a_regs] = nullptr) {
    using M = DiagMmaLayout<D, BITS>;
    const int offset = k * M::kbytes + tig * 4;
    const uint32_t b0 = diag_code_word(b, offset);
    uint32_t b1 = 0;
    if constexpr (M::a_regs == 4 && M::row_bytes >= M::kbytes)
        b1 = diag_code_word(b, offset + 16);
    diag_mma_words<BITS>(acc, a, b0, b1);
    // The second A plane contains the complement of N over the real
    // dimensions. Both instructions use the same B registers.
    if constexpr (Ternary) diag_mma_words<1>(acc, negative[k], b0, b1);
}

template<int D, int BITS, int R, bool Complement = false>
__device__ __forceinline__ void diag_load_a(uint32_t (&a)[DiagMmaLayout<D, BITS>::steps][DiagMmaLayout<D, BITS>::a_regs],
                                           const int8_t* src, int tig) {
    using M = DiagMmaLayout<D, BITS>;
    #pragma unroll
    for (int k = 0; k < M::steps; k++) {
        const int offset = k * M::kbytes + tig * 4;
        constexpr uint32_t mask = Complement ? UINT32_MAX : 0;
        a[k][R] = diag_code_word(src, offset) ^ mask;
        if constexpr (M::a_regs == 4 && M::row_bytes >= M::kbytes)
            a[k][R + 2] = diag_code_word(src, offset + 16) ^ mask;
    }
}

template<int D, int BITS>
__device__ __forceinline__ int diag_int_threshold(float bq, float rcp_ts) {
    if (bq <= 0.0f || rcp_ts <= 0.0f) return INT_MIN;
    constexpr int qmax = BITS == 8 ? 127 : 7;
    constexpr float max_dot = D * qmax * qmax + 1;
    float qf = __fmul_rn(bq, rcp_ts);
    // Keep the rounding margin even at the largest representable dot.
    if (qf > max_dot + 2.0f) return (int)max_dot;
    return __float2int_rd(fminf(qf, max_dot + 2.0f)) - 2;
}

template<int BITS>
__device__ __forceinline__ bool diag_passes(int acc, int threshold) {
    if constexpr (BITS == 1) return acc < threshold;
    else return acc > threshold;
}

template<int D, int BITS>
__device__ __forceinline__ int diag_row_threshold(DiagQueryRow row, float rcp) {
    if constexpr (BITS == 1) return row.h_thresh;
    else return diag_int_threshold<D, BITS>(row.bq, rcp);
}

template<int D, bool Ternary>
__global__ __launch_bounds__(DIAG_THREADS) void diag_null_histogram(
        const int8_t* positive, const int8_t* negative, const int* active,
        const int8_t* targets, uint32_t nquery, uint32_t ntarget, size_t slice_offset,
        uint32_t* histogram) {
    using M = DiagMmaLayout<D, 1>;
    constexpr int bins = D + 1, pitch = D + 3, target_slice = 4096;
    __shared__ uint32_t hist[16][pitch];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int group = lane >> 2, tig = lane & 3;
    const uint32_t query = blockIdx.x * 16u;
    for (int i = tid; i < 16 * pitch; i += DIAG_THREADS)
        hist[i / pitch][i % pitch] = 0;
    __syncthreads();

    uint32_t a[M::steps][M::a_regs]{}, n[M::steps][M::a_regs]{};
    const uint32_t q0 = query + group, q1 = q0 + 8;
    if (q0 < nquery) {
        diag_load_a<D, 1, 0>(a, positive + (size_t)q0 * M::row_bytes, tig);
        if constexpr (Ternary) diag_load_a<D, 1, 0, true>(n, negative + (size_t)q0 * M::row_bytes, tig);
    }
    if (q1 < nquery) {
        diag_load_a<D, 1, 1>(a, positive + (size_t)q1 * M::row_bytes, tig);
        if constexpr (Ternary) diag_load_a<D, 1, 1, true>(n, negative + (size_t)q1 * M::row_bytes, tig);
    }
    const int dimensions[2] = {Ternary && q0 < nquery ? active[q0] : D,
                               Ternary && q1 < nquery ? active[q1] : D};
    const size_t start = (slice_offset + blockIdx.y) * target_slice;
    const size_t end = min((size_t)ntarget, start + target_slice);
    for (size_t col = start + warp * 8; col < end; col += DIAG_WARPS * 8) {
        int acc[2][2]{};
        const size_t target = col + group < end ? col + group : col;
        #pragma unroll
        for (int k = 0; k < M::steps; k++)
            diag_mma<D, 1, Ternary>(acc, a[k], targets + target * M::row_bytes, k, tig, n);
        #pragma unroll
        for (int r = 0; r < 2; r++) {
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                if (query + group + 8 * r < nquery && col + 2 * tig + c < end) {
                    // XOR(P,B) + XOR(~N,B) = D + 2*h - active.
                    const int h = Ternary ? (acc[r][c] + dimensions[r] - D) / 2 : acc[r][c];
                    atomicAdd(&hist[group + 8 * r][h], 1u);
                }
            }
        }
    }
    __syncthreads();
    for (int i = tid; i < 16 * bins; i += DIAG_THREADS) {
        const uint32_t row = query + i / bins;
        const auto count = hist[i / bins][i % bins];
        if (row < nquery && count) atomicAdd(histogram + (size_t)row * bins + i % bins, count);
    }
}

__global__ void diag_empirical_lut(const uint32_t* histogram, const int* active,
                                   uint32_t rows, uint32_t windows, int d, float tau, double tail,
                                   DiagQueryRow* stats, uint16_t* lut) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const int dimensions = active ? active[row] : d;
    const size_t base = (size_t)row * (d + 1);
    uint32_t greater = 0;
    int cutoff = 0;
    for (int h = 0; windows && h <= dimensions; h++) {
        const uint32_t equal = histogram[base + h];
        // Track 2's half-pseudocount keeps the mid-p strictly within (0,1).
        const double p = (greater + 0.5 * equal + 0.5) / ((double)windows + 1.0);
        if (p >= tail) break;
        const unsigned weight = __double2uint_rn((-normcdfinv(p) - tau) * 256.0);
        if (!weight) break;
        lut[base + h] = (uint16_t)weight;
        cutoff = h + 1;
        greater += equal;
    }
    DiagQueryRow stat{};
    stat.h_thresh = cutoff;
    stats[row] = stat;
}

static void diag_prepare_empirical(DiagWindowMatrix& out, const Options& opt,
                                   DiagRuntimeState& rt, MemTracker& mem) {
    if (!out.nwin) return;
    const uint64_t cells = out.nwin * (opt.diag_d + 1);
    out.rows.tr = out.lut.tr = &mem;
    out.rows.reset(out.nwin * sizeof(DiagQueryRow));
    out.lut.reset(cells * sizeof(uint16_t));
    CUDA_CHECK(cudaMemset(out.lut.p, 0, out.lut.bytes));
    CUDA_CHECK(cudaMemset(rt.histogram.p, 0, cells * sizeof(uint32_t)));
    constexpr uint32_t target_slice = 4096, max_slices = 65535;
    const uint32_t slices = (rt.nullmom.nwindows + target_slice - 1) / target_slice;
    for (uint32_t first = 0; first < slices; first += max_slices) {
        const dim3 grid((out.nwin + 15) / 16, std::min(slices - first, max_slices));
        auto launch = [&](auto width, auto mode) {
            diag_null_histogram<decltype(width)::value, decltype(mode)::value><<<grid, DIAG_THREADS>>>(
                out.codes.as<int8_t>(), out.negative.as<int8_t>(), out.active.as<int>(),
                rt.null_codes.as<int8_t>(), (uint32_t)out.nwin, (uint32_t)rt.nullmom.nwindows,
                first, rt.histogram.as<uint32_t>());
        };
        auto width = [&](auto d) {
            if (opt.diag_ternary) launch(d, std::true_type{});
            else launch(d, std::false_type{});
        };
        if (opt.diag_d == 128) width(std::integral_constant<int, 128>{});
        else if (opt.diag_d == 256) width(std::integral_constant<int, 256>{});
        else width(std::integral_constant<int, 512>{});
        CUDA_CHECK(cudaGetLastError());
    }
    const double tail = 0.5 * std::erfc((double)opt.diag_tau / std::sqrt(2.0));
    diag_empirical_lut<<<(out.nwin + 127) / 128, 128>>>(
        rt.histogram.as<uint32_t>(), out.active.as<int>(), out.nwin, rt.nullmom.nwindows, opt.diag_d,
        opt.diag_tau, tail, out.rows.as<DiagQueryRow>(), out.lut.as<uint16_t>());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

enum DiagScoring { NativeDiag, EmpiricalBinary, EmpiricalTernary, GaussianTernary, GaussianTop3 };

template<int Mode>
constexpr bool diag_uses_ternary = Mode == EmpiricalTernary || Mode == GaussianTernary;

template<int Mode>
constexpr bool diag_uses_empirical = Mode == EmpiricalBinary || Mode == EmpiricalTernary;

#ifndef DIAG_V6_TER_QROWS
#define DIAG_V6_TER_QROWS 256
#endif
#ifndef DIAG_V6_TER_FRAGS
#define DIAG_V6_TER_FRAGS 2
#endif
#ifndef DIAG_V6_TER512_QROWS
#define DIAG_V6_TER512_QROWS 128
#endif
#ifndef DIAG_V6_TER512_FRAGS
#define DIAG_V6_TER512_FRAGS 2
#endif

template<int D, int BITS, int Mode>
__host__ __device__ static constexpr int diag_scoring_group_rows() {
    if constexpr (Mode == NativeDiag) return diag_group_qrows(D, BITS);
    else if constexpr (Mode == EmpiricalBinary) return diag_group_qrows(D, BITS);
    else if constexpr (Mode == EmpiricalTernary) return D == 512 ? DIAG_V6_TER512_QROWS : DIAG_V6_TER_QROWS;
    else return 128;
}

template<int D, int BITS, bool LongQuery, int Mode>
__host__ __device__ static constexpr int diag_scoring_fragments() {
    if constexpr (Mode == NativeDiag) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        // Keep the 256D int8 MMA sweep below the two-CTA register limit.
        if constexpr (BITS == 8) return 2;
#endif
        return BITS == 1 ? (D == 512 && LongQuery ? 2 : 4) :
               BITS == 8 ? (D == 256 && !LongQuery ? 4 : 2) : (D == 256 ? 1 : 2);
    }
    else if constexpr (Mode == EmpiricalBinary)
        return LongQuery ? 2 : 4;
    else if constexpr (Mode == EmpiricalTernary)
        return D == 512 ? DIAG_V6_TER512_FRAGS : DIAG_V6_TER_FRAGS;
    else
        return 1;
}

static inline int diag_plan_qrows(const Options& opt) {
    if (!opt.diag_ternary && !opt.diag_empirical && !opt.diag_top3)
        return diag_group_qrows(opt.diag_d, opt.diag_bits);
    if (opt.diag_empirical && !opt.diag_ternary)
        return diag_group_qrows(opt.diag_d, opt.diag_bits);
    if (opt.diag_empirical && opt.diag_ternary)
        return opt.diag_d == 512 ? DIAG_V6_TER512_QROWS : DIAG_V6_TER_QROWS;
    return 128;
}

__device__ __forceinline__ float diag_weight_value(int dot, float ts, DiagQueryRow row,
                                                   const DiagPreciseRow* precise, float tau) {
    float e;
    if (row.ill_conditioned) {
        // Factor out the query scale so identical one-window null and target
        // dots cancel in binary64 before scaling by the inverse sigma.
        DiagPreciseRow p = *precise;
        double centered = __dsub_rn(__dmul_rn((double)dot, (double)ts), p.mu_unscaled);
        e = (float)(__dmul_rn(centered, p.scale_over_sigma) - (double)tau);
    } else {
        e = fmaf(__fmul_rn(row.alpha, ts), (float)dot, -row.beta);
    }
    return e;
}

__device__ __forceinline__ int diag_weight(int dot, float ts, DiagQueryRow row,
                                           const DiagPreciseRow* precise, float tau) {
    const float e = diag_weight_value(dot, ts, row, precise, tau);
    return e > 0.0f ? __float2int_rn(__fmul_rn(fminf(e, 1024.0f), 256.0f)) : 0;
}

template<int D, int BITS, typename Bin>
__device__ __forceinline__ void diag_add_hit(int acc, float ts, DiagQueryRow row,
                                             const DiagPreciseRow* precise, float tau, Bin* bin) {
    if constexpr (BITS == 1) acc = D - 2 * acc;
    const int weight = diag_weight(acc, ts, row, precise, tau);
    if (weight) atomicAdd(bin, (Bin)weight);
}

template<int D, int BITS, int Mode>
__device__ __forceinline__ int diag_cell_weight_fast(int acc, float ts, const DiagQueryView& query,
                                                     uint32_t qwin, float tau) {
    if constexpr (diag_uses_empirical<Mode>) {
        return query.lut[qwin * (D + 1) + acc];
    } else {
        if constexpr (BITS == 1) {
            const int active = diag_uses_ternary<Mode> ? query.active[qwin] : D;
            acc = active - 2 * acc;
        }
        return diag_weight(acc, ts, query.rows[qwin], query.precise + qwin, tau);
    }
}

template<int D, int BITS, int Mode>
__device__ __forceinline__ int diag_cell_weight_confidence_impl(int acc, float ts, const DiagQueryView& query,
                                                        uint32_t qwin, uint32_t twin, const DiagCellConfidence& conf,
                                                        float tau) {
    float weight;
    if constexpr (diag_uses_empirical<Mode>) {
        weight = (float)query.lut[qwin * (D + 1) + acc];
    } else {
        if constexpr (BITS == 1) {
            const int active = diag_uses_ternary<Mode> ? query.active[qwin] : D;
            acc = active - 2 * acc;
        }
        weight = diag_weight_value(acc, ts, query.rows[qwin], query.precise + qwin, tau);
    }
    if (!(weight > 0.0f)) return 0;
    const uint32_t* qw = query.confidence + qwin * (conf.words + 1);
    const uint32_t* tw = conf.target + twin * (conf.words + 1);
    unsigned mass = 0;
    #pragma unroll 1
    for (int k = 0; k < conf.words; k++) mass = __dp4a(qw[k], tw[k], mass);
    if (!mass) return 0;
    // Signed codes retain magnitude; binary/ternary signs need a mass correction.
    if constexpr (BITS == 1) {
        // The last word stores the reciprocal mass for the unpadded window.
        const float inv_mass = fmaxf(__uint_as_float(qw[conf.words]), __uint_as_float(tw[conf.words]));
        const float fraction = __fmul_rn((float)mass, inv_mass);
        // Keep full-confidence cells exact despite reciprocal rounding.
        if (fraction < 1.0f - FLT_EPSILON) weight = __fmul_rn(weight, fraction);
    }
    if constexpr (diag_uses_empirical<Mode>) return __float2int_rn(weight);
    else return __float2int_rn(__fmul_rn(fminf(weight, 1024.0f), 256.0f));
}

template<int D, int BITS, int Mode>
__device__ __noinline__ int diag_cell_weight_confidence(int acc, float ts, const DiagQueryView& query,
                                                        uint32_t qwin, uint32_t twin, const DiagCellConfidence& conf,
                                                        float tau) {
    return diag_cell_weight_confidence_impl<D, BITS, Mode>(acc, ts, query, qwin, twin, conf, tau);
}

template<int D, int BITS, int Mode>
__device__ __forceinline__ int diag_cell_weight(int acc, float ts, const DiagQueryView& query,
                                                uint32_t qwin, uint32_t twin, const DiagCellConfidence& conf,
                                                float tau) {
    if (!conf.target) return diag_cell_weight_fast<D, BITS, Mode>(acc, ts, query, qwin, tau);
    return diag_cell_weight_confidence<D, BITS, Mode>(acc, ts, query, qwin, twin, conf, tau);
}

template<int D, int BITS, int Mode>
__device__ __forceinline__ int diag_cell_weight_inline(int acc, float ts, const DiagQueryView& query,
                                                       uint32_t qwin, uint32_t twin,
                                                       const DiagCellConfidence& conf, float tau) {
    float weight;
    if constexpr (diag_uses_empirical<Mode>) {
        weight = (float)query.lut[qwin * (D + 1) + acc];
    } else {
        if constexpr (BITS == 1) {
            const int active = diag_uses_ternary<Mode> ? query.active[qwin] : D;
            acc = active - 2 * acc;
        }
        weight = diag_weight_value(acc, ts, query.rows[qwin], query.precise + qwin, tau);
    }
    if (!(weight > 0.0f)) return 0;
    if (conf.target) {
        const uint32_t* qw = query.confidence + qwin * (conf.words + 1);
        const uint32_t* tw = conf.target + twin * (conf.words + 1);
        unsigned mass = 0;
        #pragma unroll 1
        for (int k = 0; k < conf.words; k++) mass = __dp4a(qw[k], tw[k], mass);
        if (!mass) return 0;
        // Signed codes retain magnitude; binary/ternary signs need a mass correction.
        if constexpr (BITS == 1) {
            // The last word stores the reciprocal mass for the unpadded window.
            const float inv_mass = fmaxf(__uint_as_float(qw[conf.words]), __uint_as_float(tw[conf.words]));
            const float fraction = __fmul_rn((float)mass, inv_mass);
            // Keep full-confidence cells exact despite reciprocal rounding.
            if (fraction < 1.0f - FLT_EPSILON) weight = __fmul_rn(weight, fraction);
        }
    }
    if constexpr (diag_uses_empirical<Mode>) return __float2int_rn(weight);
    else return __float2int_rn(__fmul_rn(fminf(weight, 1024.0f), 256.0f));
}

template<typename Value>
struct DiagBest {
    Value value;
    int index;

    __device__ __forceinline__ void consider(Value v, int c) {
        if (v > value || (v == value && c < index)) {
            value = v;
            index = c;
        }
    }

    __device__ __forceinline__ void warp_reduce() {
        #pragma unroll
        for (int shift = 16; shift > 0; shift >>= 1) {
            const Value v = __shfl_down_sync(DIAG_WARP_MASK, value, shift);
            const int c = __shfl_down_sync(DIAG_WARP_MASK, index, shift);
            consider(v, c);
        }
    }
};

template<typename Bin>
__device__ __forceinline__ DiagBest<unsigned long long> diag_scan_bins(
        const Bin* slab, int span, int band, int start, int step) {
    DiagBest<unsigned long long> best{0, INT_MAX};
    for (int c = start; c < span; c += step) {
        unsigned long long sum = slab[c];
        if (band) {
            sum = 0;
            const int hi = min(span - 1, c + band);
            for (int x = max(0, c - band); x <= hi; x++) sum += slab[x];
        }
        best.consider(sum, c);
    }
    best.warp_reduce();
    return best;
}

template<typename Bin>
__device__ __forceinline__ unsigned long long diag_finish_top2(
        const Bin* slab, int span, DiagBest<unsigned long long> best, int radius, int lane) {
    const auto first = __shfl_sync(DIAG_WARP_MASK, best.value, 0);
    if (!radius || !first) return first;
    const int d1 = __shfl_sync(DIAG_WARP_MASK, best.index, 0);
    Bin second = 0;
    const int lo = max(0, d1 - radius);
    const int hi = min(span - 1, d1 + radius);
    for (int c = lo + lane; c < hi; c += 32)
        second = max(second, slab[c + (c >= d1)]);
    #pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1)
        second = max(second, __shfl_down_sync(DIAG_WARP_MASK, second, shift));
    return first + (unsigned long long)second;
}

template<int D, int BITS, int Mode>
__device__ __forceinline__ int diag_point_weight(
        DiagQueryView query, size_t q, const int8_t* target, size_t t,
        const DiagCellConfidence& confidence, float ts, float tau) {
    constexpr int row_bytes = D * BITS / 8;
    const int8_t* code = query.codes + q * row_bytes;
    int acc = 0;
    if constexpr (BITS == 1) {
        #pragma unroll
        for (int k = 0; k < D / 32; k++) {
            const uint32_t pc = diag_code_word(code, k * 4);
            const uint32_t tc = diag_code_word(target, k * 4);
            if constexpr (diag_uses_ternary<Mode>) {
                const uint32_t nc = diag_code_word(query.negative + q * row_bytes, k * 4);
                acc += __popc(pc & ~tc) + __popc(nc & tc);
            } else {
                acc += __popc(pc ^ tc);
            }
        }
    } else if constexpr (BITS == 8) {
        #pragma unroll 4
        for (int k = 0; k < row_bytes; k += 4)
            acc = __dp4a((int)diag_code_word(code, k), (int)diag_code_word(target, k), acc);
    } else {
        #pragma unroll 4
        for (int k = 0; k < D; k++)
            acc += diag_unpack(code, k, BITS) * diag_unpack(target, k, BITS);
    }
    return diag_cell_weight_inline<D, BITS, Mode>(acc, ts, query, q, t, confidence, tau);
}

struct DiagBandPair {
    DiagQueryView query;
    const int8_t* target;
    const float* scales;
    DiagCellConfidence confidence;
    uint32_t qbegin, tbegin;
    int nq, nt, qstride, tstride, offset;
    float tau;
};

template<int D, int BITS, int Mode>
__device__ __forceinline__ int diag_band_hit(const DiagBandPair& p, int q, int bin) {
    const int tpos = bin - p.offset + q * p.qstride;
    const int t = tpos / p.tstride;
    if (tpos < 0 || t >= p.nt || t * p.tstride != tpos) return 0;
    const float ts = BITS == 1 ? 1.0f : p.scales[t];
    return diag_point_weight<D, BITS, Mode>(
        p.query, (size_t)p.qbegin + q, p.target + (size_t)t * (D * BITS / 8),
        (size_t)p.tbegin + t, p.confidence, ts, p.tau);
}

template<int D, int BITS, int Mode, typename Bin>
__device__ __forceinline__ unsigned long long diag_finish_top3(
        const Bin* slab, int span, DiagBest<unsigned long long> best, int radius, int lane,
        const DiagBandPair& p) {
    const auto first = __shfl_sync(DIAG_WARP_MASK, best.value, 0);
    if (!radius || !first) return first;
    const int d1 = __shfl_sync(DIAG_WARP_MASK, best.index, 0);
    const int lo = max(0, d1 - radius), hi = min(span - 1, d1 + radius);
    auto pick = [&](int d2) {
        DiagBest<unsigned long long> next{0, INT_MAX};
        for (int bin = lo + lane; bin <= hi; bin += 32) {
            if (bin == d1 || bin == d2 || slab[bin] == 0) continue;
            const int delta = bin - p.offset;
            const int stop = min(p.nq - 1, ((p.nt - 1) * p.tstride - delta) / p.qstride);
            int q = max(0, (-delta + p.qstride - 1) / p.qstride);
            while (q <= stop && (delta + q * p.qstride) % p.tstride) ++q;
            unsigned long long sum = 0;
            // The strides are coprime, so consecutive hits on a diagonal
            // are p.tstride query windows apart.
            for (; q <= stop; q += p.tstride) {
                const int weight = diag_band_hit<D, BITS, Mode>(p, q, bin);
                if (weight && !diag_band_hit<D, BITS, Mode>(p, q, d1) &&
                    (d2 < 0 || !diag_band_hit<D, BITS, Mode>(p, q, d2))) sum += weight;
            }
            next.consider(sum, bin);
        }
        next.warp_reduce();
        return next;
    };
    const auto second_bin = pick(-1);
    const auto second = __shfl_sync(DIAG_WARP_MASK, second_bin.value, 0);
    if (!second) return first;
    const int d2 = __shfl_sync(DIAG_WARP_MASK, second_bin.index, 0);
    return first + second + pick(d2).value;
}

template<int D, int BITS, bool USE_U64_BIN, int Mode>
__device__ __forceinline__ void diag_score_pairs(DiagScoreParams p) {
    using Bin = typename std::conditional<USE_U64_BIN, unsigned long long, int>::type;
    using M = DiagMmaLayout<D, BITS>;
    constexpr int bstride = M::row_bytes + 16, stage_bytes = DIAG_TARGET_ROWS * bstride;
    constexpr int fragments = BITS == 1 && !diag_uses_ternary<Mode> ? 2 : 1;
    extern __shared__ __align__(16) int8_t smem_raw[];
    __shared__ DiagBest<unsigned long long> warp_best[2][DIAG_WARPS];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int group = lane >> 2, tig = lane & 3, tid = threadIdx.x;
    const uint64_t pairs = (uint64_t)p.batch_q * p.tile_n;
    for (uint64_t pair = blockIdx.x; pair < pairs; pair += gridDim.x) {
        // A fixed-point reciprocal gives the quotient or one less, since the
        // selector caps pair at INT_MAX / 2.
        int ti = (int)((pair * p.batch_reciprocal) >> 32);
        int qi = (int)pair - ti * p.batch_q;
        if (qi >= p.batch_q) {
            qi -= p.batch_q;
            ++ti;
        }
        if (p.fallback_qids) qi = p.fallback_qids[qi];
        if (p.fallback_tids) ti = p.fallback_tids[ti];
        const DiagDomMeta qm = p.qmeta[qi], tm = p.tmeta[ti];
        // The query fallback already covers these rows against every target.
        if (p.fallback_tids && (!qm.nwin || qm.L > DIAG_LONGQ_MAX_LEN)) continue;
        const int nq = qm.nwin, nt = tm.nwin;
        if (p.has_wide_pairs && diag_wide_bins(nq, nt) != USE_U64_BIN) continue;
        float* score = p.scores + (size_t)qi * p.ldc + ti;
        if (!nq || !nt) {
            if (tid == 0) *score = 0.0f;
            continue;
        }

        const int span = diag_span_len(qm.L, tm.L, p.w);
        const int off = diag_span_offset(qm.L, p.w);
        const int bins = span * p.orientations;
        Bin* slab = reinterpret_cast<Bin*>(smem_raw + 2 * stage_bytes);
        if ((uint32_t)(bins * sizeof(Bin)) > p.shared_slab_bytes)
            slab = static_cast<Bin*>(p.slabs) + (size_t)blockIdx.x * p.diag_cap * p.orientations;
        for (int i = tid; i < bins; i += DIAG_THREADS) slab[i] = 0;

        const int strips = (nq + 15) / 16;
        const int total_strips = strips * p.orientations;
        const int8_t* target = p.tcodes + (size_t)tm.win_begin * M::row_bytes;
        const float* tscale = BITS == 1 ? nullptr : p.tscale + tm.win_begin;
        const float* rcp = BITS == 1 ? nullptr : p.rcp_tsmax + tm.chunk_begin;

        for (int strip_base = 0; strip_base < total_strips; strip_base += DIAG_WARPS) {
            const int strip = strip_base + warp;
            const int orient = p.orientations == 2 && strip >= strips;
            const int row0 = (strip - orient * strips) * 16;
            const int row[2] = {row0 + group, row0 + group + 8};
            const DiagQueryView query = p.query[orient];
            const size_t qabs[2] = {(size_t)qm.win_begin + row[0], (size_t)qm.win_begin + row[1]};
            DiagQueryRow stats[2]{};
            uint32_t a[M::steps][M::a_regs]{}, neg[M::steps][M::a_regs]{};
            int active[2]{};
            if (row[0] < nq) {
                stats[0] = query.rows[qabs[0]];
                diag_load_a<D, BITS, 0>(a, query.codes + qabs[0] * M::row_bytes, tig);
                if constexpr (diag_uses_ternary<Mode>) {
                    diag_load_a<D, BITS, 0, true>(neg, query.negative + qabs[0] * M::row_bytes, tig);
                    active[0] = query.active[qabs[0]];
                }
            }
            if (row[1] < nq) {
                stats[1] = query.rows[qabs[1]];
                diag_load_a<D, BITS, 1>(a, query.codes + qabs[1] * M::row_bytes, tig);
                if constexpr (diag_uses_ternary<Mode>) {
                    diag_load_a<D, BITS, 1, true>(neg, query.negative + qabs[1] * M::row_bytes, tig);
                    active[1] = query.active[qabs[1]];
                }
            }

            diag_stage_target<M::row_bytes>(smem_raw, target, nt, tid);
            diag_wait_target();
            int8_t* b = smem_raw;
            for (int col0 = 0; col0 < nt; col0 += DIAG_TARGET_ROWS) {
                const int next = col0 + DIAG_TARGET_ROWS;
                int8_t* next_b = smem_raw + (b == smem_raw ? stage_bytes : 0);
                if (next < nt)
                    diag_stage_target<M::row_bytes>(next_b, target + (size_t)next * M::row_bytes, nt - next, tid);

                // Each active warp owns two rows per lane, reusing its A
                // registers across the full target and the CTA's shared B tile.
                if (row0 < nq) {
                    #pragma unroll 1
                    for (int half = 0; half < DIAG_TARGET_ROWS; half += 8 * fragments) {
                        if (col0 + half >= nt) break;
                        int acc[fragments][2][2]{};  // [8-column fragment][query row][column]
                        #pragma unroll
                        for (int k = 0; k < M::steps; k++) {
                            #pragma unroll
                            for (int ni = 0; ni < fragments; ni++) {
                                const int8_t* src = b + (half + ni * 8 + group) * bstride;
                                diag_mma<D, BITS, diag_uses_ternary<Mode>>(acc[ni], a[k], src, k, tig, neg);
                            }
                        }
                        const float rcp_ts = BITS == 1 ? 0.0f : rcp[(col0 + half) / 16];
                        const int threshold[2] = {diag_row_threshold<D, BITS>(stats[0], rcp_ts),
                                                  diag_row_threshold<D, BITS>(stats[1], rcp_ts)};
                        bool hit[fragments][2][2], any_hit = false;
                        #pragma unroll
                        for (int ni = 0; ni < fragments; ni++) {
                            #pragma unroll
                            for (int r = 0; r < 2; r++) {
                                #pragma unroll
                                for (int c = 0; c < 2; c++) {
                                    const int col = col0 + half + ni * 8 + tig * 2 + c;
                                    if constexpr (diag_uses_ternary<Mode>)
                                        acc[ni][r][c] = (acc[ni][r][c] + active[r] - D) / 2;
                                    bool pass = (row[r] < nq) & (col < nt) &
                                                diag_passes<BITS>(acc[ni][r][c], threshold[r]);
                                    hit[ni][r][c] = pass;
                                    any_hit |= pass;
                                }
                            }
                        }
                        if (__any_sync(DIAG_WARP_MASK, any_hit)) {
                            #pragma unroll
                            for (int ni = 0; ni < fragments; ni++) {
                                #pragma unroll
                                for (int c = 0; c < 2; c++) {
                                    if (hit[ni][0][c] || hit[ni][1][c]) {
                                        const int col = col0 + half + ni * 8 + tig * 2 + c;
                                        float ts = BITS == 1 ? 1.0f : tscale[col];
                                        int base = orient * span + off + col * p.tstride;
                                        #pragma unroll
                                        for (int r = 0; r < 2; r++) {
                                            if (hit[ni][r][c]) {
                                                const int weight = diag_cell_weight_inline<D, BITS, Mode>(
                                                    acc[ni][r][c], ts, query, qabs[r],
                                                    (size_t)tm.win_begin + col, p.confidence, p.tau);
                                                if (weight) atomicAdd(slab + (base - row[r] * p.qstride), (Bin)weight);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // Every thread waits on its own copies before any warp reads
                // next_b. The barrier also protects B from reuse as a destination.
                diag_wait_target();
                b = next_b;
            }
        }

        for (int orient = 0; orient < p.orientations; orient++) {
            const auto best = diag_scan_bins(slab + orient * span, span, p.band, tid, DIAG_THREADS);
            if (lane == 0) warp_best[orient][warp] = best;
        }
        __syncthreads();
        if (warp == 0) {
            long long final_score = 0;
            for (int orient = 0; orient < p.orientations; orient++) {
                auto best = lane < DIAG_WARPS ? warp_best[orient][lane] : DiagBest<unsigned long long>{0, INT_MAX};
                best.warp_reduce();
                unsigned long long value;
                if (Mode != NativeDiag && p.top3) {
                    const DiagBandPair pair{p.query[orient], target, tscale, p.confidence, qm.win_begin, tm.win_begin,
                                            nq, nt, p.qstride, p.tstride, off, p.tau};
                    value = diag_finish_top3<D, BITS, Mode>(slab + orient * span, span, best,
                                                            p.top2_band, lane, pair);
                } else {
                    value = diag_finish_top2(slab + orient * span, span, best, p.band ? 0 : p.top2_band, lane);
                }
                final_score += orient ? -(long long)value : (long long)value;
            }
            if (lane == 0) *score = (float)final_score * (1.0f / 256.0f);
        }
        __syncthreads();
    }
}

template<int D, int BITS, bool Wide>
__global__ __launch_bounds__(DIAG_THREADS, 2) void diag_stage1_kernel(DiagScoreParams p) {
    diag_score_pairs<D, BITS, Wide, NativeDiag>(p);
}

template<int D, int BITS, bool Wide, int Mode>
__global__ __launch_bounds__(DIAG_THREADS, 2) void diag_v6_pair_kernel(DiagScoreParams p) {
    diag_score_pairs<D, BITS, Wide, Mode>(p);
}

struct DiagGroup {
    uint32_t domain_begin, win_begin, rcp_begin;
    uint16_t win_end[DIAG_GROUP_DOMAINS];
    uint16_t extent_end[DIAG_GROUP_DOMAINS];
    int count, windows;
};

struct DiagTargetSlices {
    int size, extra;
};

struct DiagGroupedParams {
    DiagQueryView query;
    const DiagGroup* qgroups;
    const DiagGroup* tgroups;
    const int8_t* tcodes;
    const float* tscale;
    const float* rcp_tsmax;
    DiagCellConfidence confidence;
    DiagTargetSlices slices, fewer_slices;
    int tail_slice_qgroups;
    int ldc, qstride, tstride, band, top2_band;
    int shared_bins, slab_stride;
    float tau;
    int* slabs;
    unsigned long long* forward;
    bool reverse;
    float* scores;
    bool top3;
};

__device__ __forceinline__ int diag_group_slot(const uint16_t* ends, int row) {
    // Unused boundaries are UINT16_MAX, so the same search covers 1–8 domains.
    int slot = row >= ends[3] ? 4 : 0;
    if (row >= ends[slot + 1]) slot += 2;
    if (row >= ends[slot]) ++slot;
    return slot;
}

__global__ void diag_group_tsmax(const DiagGroup* groups, const float* scales, float* rcp) {
    const DiagGroup& g = groups[blockIdx.x];
    int sub = threadIdx.x;
    int col = sub * 16;
    if (col >= g.windows) return;
    float mx = 0.0f;
    for (int end = min(g.windows, col + 16); col < end; col++)
        mx = fmaxf(mx, scales[(size_t)g.win_begin + col]);
    rcp[g.rcp_begin + sub] = mx > 0.0f ? __fdiv_rn(1.0f, mx) : 0.0f;
}

struct DiagGroupedRow {
    uint32_t index;
    int cutoff;
    uint32_t packed;
};

template<int D, int BITS, int Strips, int Fragments, int Mode, bool UseConfidence>
__device__ __forceinline__ void diag_grouped_emit(
        const DiagGroupedParams& p,
        const int (&acc)[Strips][Fragments][2][2],
        const DiagGroupedRow (&rows)[diag_scoring_group_rows<D, BITS, Mode>() / 128][2],
        const float* scales, const uint32_t* t_info,
        const int* pair_off, int* slab, int col0, int nt, uint32_t tbase,
        uint32_t lane_mask, int tig) {
    constexpr uint32_t column_bits = (1u << (2 * Strips)) - 1u;
    #pragma unroll
    for (int ni = 0; ni < Fragments; ni++) {
        #pragma unroll
        for (int c = 0; c < 2; c++) {
            const uint32_t col_mask = lane_mask >> ((ni * 2 + c) * Strips * 2);
            if (col_mask & column_bits) {
                const int col = col0 + ni * 8 + tig * 2 + c;
                const uint32_t info = t_info[col];
                const int slot = info >> 16, tpos = info & 0xffffu;
                const float ts = BITS == 1 ? 1.0f : scales[col];
                #pragma unroll
                for (int s = 0; s < Strips; s++) {
                    #pragma unroll
                    for (int r = 0; r < 2; r++) {
                        if (col_mask & (1u << (s * 2 + r))) {
                            const DiagGroupedRow& row = rows[s][r];
                            const int bin = pair_off[(int)(row.packed & 63u) + slot] + (int)((row.packed >> 6) & 8191u) + tpos;
                            int cell = acc[s][ni][r][c];
                            if constexpr (diag_uses_ternary<Mode>)
                                cell = (cell + (int)(row.packed >> 19) - D) >> 1;
                            // Keep only the pre-test coefficient live during MMA.
                            int weight;
                            if constexpr (UseConfidence) {
                                weight = diag_cell_weight_confidence<D, BITS, Mode>(cell, ts, p.query, row.index,
                                    tbase + (uint32_t)col, p.confidence, p.tau);
                            } else {
                                weight = diag_cell_weight_fast<D, BITS, Mode>(cell, ts, p.query, row.index, p.tau);
                            }
                            if (weight) atomicAdd(slab + bin, weight);
                        }
                    }
                }
            }
        }
    }
}

template<int D, int BITS, int Strips, int Fragments, int Mode>
__device__ __forceinline__ void diag_grouped_mma(
        const DiagGroupedParams& p,
        const uint32_t (&a)[diag_scoring_group_rows<D, BITS, Mode>() / 128][DiagMmaLayout<D, BITS>::steps][DiagMmaLayout<D, BITS>::a_regs],
        const uint32_t (&neg)[diag_scoring_group_rows<D, BITS, Mode>() / 128][DiagMmaLayout<D, BITS>::steps][DiagMmaLayout<D, BITS>::a_regs],
        const DiagGroupedRow (&rows)[diag_scoring_group_rows<D, BITS, Mode>() / 128][2],
        const int8_t* b, const float* scales, const uint32_t* t_info, const float* rcp,
        const int* pair_off, int* slab, int col0, int nt, uint32_t tbase, int group, int tig) {
    using M = DiagMmaLayout<D, BITS>;
    static_assert(Strips * Fragments * 4 <= 32);
    int acc[Strips][Fragments][2][2]{};
    #pragma unroll
    for (int k = 0; k < M::steps; k++) {
        #pragma unroll
        for (int ni = 0; ni < Fragments; ni++) {
            const int8_t* src = b + (ni * 8 + group) * (M::row_bytes + 16);
            const int offset = k * M::kbytes + tig * 4;
            const uint32_t b0 = diag_code_word(src, offset);
            uint32_t b1 = 0;
            if constexpr (M::a_regs == 4 && M::row_bytes >= M::kbytes)
                b1 = diag_code_word(src, offset + 16);
            #pragma unroll
            for (int s = 0; s < Strips; s++)
                diag_mma_words<BITS>(acc[s][ni], a[s][k], b0, b1);
            if constexpr (diag_uses_ternary<Mode>) {
                #pragma unroll
                for (int s = 0; s < Strips; s++)
                    diag_mma_words<1>(acc[s][ni], neg[s][k], b0, b1);
            }
        }
    }

    // Each column owns two adjacent bits per strip. All accumulator indices
    // are unrolled so the tile stays in registers.
    uint32_t lane_mask = 0u;
    #pragma unroll
    for (int ni = 0; ni < Fragments; ni++) {
        // Each pair of fragments shares a 16-window reciprocal in scaled modes.
        const float recip = BITS == 1 ? 0.0f : rcp[col0 / 16 + ni / 2];
        uint32_t col_mask[2]{};
        #pragma unroll
        for (int s = 0; s < Strips; s++) {
            #pragma unroll
            for (int r = 0; r < 2; r++) {
                const auto& row = rows[s][r];
                const int threshold = BITS == 1 ? row.cutoff :
                    diag_int_threshold<D, BITS>(__int_as_float(row.cutoff), recip);
                #pragma unroll
                for (int c = 0; c < 2; c++) {
                    // Padding rows (and h_thresh == 0 rows) have cutoff == 0 and BMMA counts are >= 0.
                    const bool pass = (BITS == 1 || row.index != UINT32_MAX) &
                                      diag_passes<BITS>(acc[s][ni][r][c], threshold);
                    col_mask[c] |= pass ? (1u << (s * 2 + r)) : 0u;
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < 2; c++) {
            const int col = col0 + ni * 8 + tig * 2 + c;
            if (col < nt) lane_mask |= col_mask[c] << ((ni * 2 + c) * Strips * 2);
        }
    }
    if (lane_mask) {
        if (!p.confidence.target) {
            diag_grouped_emit<D, BITS, Strips, Fragments, Mode, false>(
                p, acc, rows, scales, t_info, pair_off, slab, col0, nt, tbase, lane_mask, tig);
        } else {
            diag_grouped_emit<D, BITS, Strips, Fragments, Mode, true>(
                p, acc, rows, scales, t_info, pair_off, slab, col0, nt, tbase, lane_mask, tig);
        }
    }
}

template<int D, int BITS, bool LongQuery, int R, int Mode>
__device__ __forceinline__ void diag_load_grouped_row(
        const DiagGroupedParams& p, const DiagGroup& qg, int row,
        DiagGroupedRow& out,
        uint32_t (&a)[DiagMmaLayout<D, BITS>::steps][DiagMmaLayout<D, BITS>::a_regs],
        uint32_t (&neg)[DiagMmaLayout<D, BITS>::steps][DiagMmaLayout<D, BITS>::a_regs], int tig) {
    out.index = UINT32_MAX;
    out.cutoff = 0;
    if (row >= qg.windows) return;
    const uint32_t index = qg.win_begin + row;
    int slot = 0, win_start = 0, extent = qg.extent_end[0];
    if constexpr (!LongQuery) {
        slot = diag_group_slot(qg.win_end, row);
        win_start = slot ? qg.win_end[slot - 1] : 0;
        extent = qg.extent_end[slot] - (slot ? qg.extent_end[slot - 1] : 0);
    }
    const auto& stats = p.query.rows[index];
    // A 1-bit query cutoff is constant across all target tiles in this sweep.
    const int active = diag_uses_ternary<Mode> ? p.query.active[index] : 0;
    int cutoff = BITS == 1 ? stats.h_thresh : __float_as_int(stats.bq);
    if constexpr (diag_uses_ternary<Mode>)
        cutoff = cutoff > 0 ? D - active + 2 * cutoff : 0;
    const int diag_offset = extent - (row - win_start) * p.qstride;
    out = {index, cutoff, (uint32_t)(slot * DIAG_GROUP_DOMAINS) |
           ((uint32_t)diag_offset << 6) | ((uint32_t)active << 19)};
    diag_load_a<D, BITS, R>(a, p.query.codes + (size_t)index * DiagMmaLayout<D, BITS>::row_bytes, tig);
    if constexpr (diag_uses_ternary<Mode>)
        diag_load_a<D, BITS, R, true>(neg, p.query.negative + (size_t)index * DiagMmaLayout<D, BITS>::row_bytes, tig);
}

template<int D, int BITS, bool LongQuery, int Mode>
__device__ __forceinline__ void diag_load_grouped_chunk(
        const DiagGroupedParams& p, const DiagGroup& qg, int row0,
        DiagGroupedRow (&rows)[diag_scoring_group_rows<D, BITS, Mode>() / 128][2],
        uint32_t (&a)[diag_scoring_group_rows<D, BITS, Mode>() / 128][DiagMmaLayout<D, BITS>::steps][DiagMmaLayout<D, BITS>::a_regs],
        uint32_t (&neg)[diag_scoring_group_rows<D, BITS, Mode>() / 128][DiagMmaLayout<D, BITS>::steps][DiagMmaLayout<D, BITS>::a_regs],
        int group, int tig) {
    #pragma unroll
    for (int s = 0; s < diag_scoring_group_rows<D, BITS, Mode>() / 128; s++) {
        const int row = s * 128 + row0 + group;
        diag_load_grouped_row<D, BITS, LongQuery, 0, Mode>(p, qg, row, rows[s][0], a[s], neg[s], tig);
        diag_load_grouped_row<D, BITS, LongQuery, 1, Mode>(p, qg, row + 8, rows[s][1], a[s], neg[s], tig);
    }
}

template<int D, int BITS, bool LongQuery, int Mode>
__device__ __forceinline__ void diag_sweep_target_group(
        const DiagGroupedParams& p,
        const uint32_t (&a)[diag_scoring_group_rows<D, BITS, Mode>() / 128][DiagMmaLayout<D, BITS>::steps][DiagMmaLayout<D, BITS>::a_regs],
        const uint32_t (&neg)[diag_scoring_group_rows<D, BITS, Mode>() / 128][DiagMmaLayout<D, BITS>::steps][DiagMmaLayout<D, BITS>::a_regs],
        const DiagGroupedRow (&rows)[diag_scoring_group_rows<D, BITS, Mode>() / 128][2],
        int rows_left, const DiagGroup& tg, int8_t* smem, const uint32_t* t_info, const float* rcp,
        const int* pair_off, int* slab, int tid) {
    using M = DiagMmaLayout<D, BITS>;
    constexpr int brows = diag_group_brows(BITS), bstride = M::row_bytes + 16;
    constexpr int stage_bytes = brows * bstride;
    // Fit the accumulator tile and resident A fragments into 128 registers.
    constexpr int fragments = diag_scoring_fragments<D, BITS, LongQuery, Mode>();
    const int lane = tid & 31, group = lane >> 2, tig = lane & 3;
    const int8_t* target = p.tcodes + (size_t)tg.win_begin * M::row_bytes;
    const float* scales = BITS == 1 ? nullptr : p.tscale + tg.win_begin;
    const int trows = tg.windows;
    diag_stage_target<M::row_bytes, brows>(smem, target, trows, tid);
    diag_wait_target();
    int8_t* b = smem;
    for (int col = 0; col < trows; col += brows) {
        const int next = col + brows;
        int8_t* next_b = smem + (b == smem ? stage_bytes : 0);
        if (next < trows)
            diag_stage_target<M::row_bytes, brows>(next_b, target + (size_t)next * M::row_bytes, trows - next, tid);
        if (rows_left > 0) {
            #pragma unroll 1
            for (int half = 0; half < brows && col + half < trows; half += fragments * 8) {
                if constexpr (diag_scoring_group_rows<D, BITS, Mode>() == 256) {
                    if (rows_left > 128 || (LongQuery && BITS == 8)) {
                        diag_grouped_mma<D, BITS, 2, fragments, Mode>(p, a, neg, rows, b + half * bstride, scales, t_info, rcp,
                                                              pair_off, slab, col + half, trows, tg.win_begin, group, tig);
                        continue;
                    }
                }
                diag_grouped_mma<D, BITS, 1, fragments, Mode>(p, a, neg, rows, b + half * bstride, scales, t_info, rcp,
                                                      pair_off, slab, col + half, trows, tg.win_begin, group, tig);
            }
        }
        // Also completes all slab updates on the last B tile.
        diag_wait_target();
        b = next_b;
    }
}

template<int D, int BITS, bool LongQuery, int Mode>
__device__ __forceinline__ void diag_score_groups(DiagGroupedParams p) {
    using M = DiagMmaLayout<D, BITS>;
    constexpr int qrows_per_chunk = diag_scoring_group_rows<D, BITS, Mode>();
    constexpr int strips = qrows_per_chunk / 128;
    constexpr int stage_bytes = diag_group_brows(BITS) * (M::row_bytes + 16);
    constexpr int max_pairs = LongQuery ? DIAG_GROUP_DOMAINS : DIAG_GROUP_DOMAINS * DIAG_GROUP_DOMAINS;
    extern __shared__ __align__(16) int8_t grouped_smem[];
    __shared__ int pair_off[max_pairs];
    __shared__ int pair_span[max_pairs];
    __shared__ uint8_t pair_ids[max_pairs];
    __shared__ uint32_t t_info[DIAG_GROUP_TROWS];
    __shared__ float rcp[BITS == 1 ? 1 : DIAG_GROUP_TROWS / 16];
    const int slice = blockIdx.y;
    DiagTargetSlices slices = p.slices;
    if constexpr (LongQuery) {
        if ((int)blockIdx.x >= p.tail_slice_qgroups) {
            if (blockIdx.y + 1 == gridDim.y) return;
            slices = p.fewer_slices;
        }
    }
    const int begin = slice * slices.size + min(slice, slices.extra);
    const int end = begin + slices.size + (slice < slices.extra);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int group = lane >> 2, tig = lane & 3;
    const DiagGroup& qg = p.qgroups[blockIdx.x];
    const int nq = LongQuery ? 1 : qg.count, qrows = qg.windows;
    const int qextent = qg.extent_end[nq - 1];
    const int row0 = warp * 16;
    uint32_t a[strips][M::steps][M::a_regs]{}, neg[strips][M::steps][M::a_regs]{};
    DiagGroupedRow rows[strips][2]{};
    if constexpr (!LongQuery)
        diag_load_grouped_chunk<D, BITS, false, Mode>(p, qg, row0, rows, a, neg, group, tig);
    for (int gi = begin; gi < end; gi++) {
        const DiagGroup& tg = p.tgroups[gi];
        const int nt = tg.count;
        const int textent = tg.extent_end[nt - 1];
        #pragma unroll
        for (int col = tid; col < DIAG_GROUP_TROWS; col += DIAG_THREADS) {
            if (col < tg.windows) {
                const int slot = diag_group_slot(tg.win_end, col);
                const int prev_end = slot ? tg.win_end[slot - 1] : 0;
                t_info[col] = ((uint32_t)slot << 16) | (uint32_t)((col - prev_end) * p.tstride);
            }
        }
        if constexpr (BITS != 1) {
            if (tid < DIAG_GROUP_TROWS / 16)
                rcp[tid] = tid * 16 < tg.windows ? p.rcp_tsmax[tg.rcp_begin + tid] : 0.0f;
        }
        const int qs = tid >> 3, ts = tid & 7;
        if (qs < nq && ts < nt) {
            const int qprev = qs ? qg.extent_end[qs - 1] : 0;
            const int tprev = ts ? tg.extent_end[ts - 1] : 0;
            const int qlen = qg.extent_end[qs] - qprev;
            // Skip complete query rows of the pair table, then the preceding targets.
            pair_off[tid] = nt * (qprev + qs) + qs * textent + ts * (qlen + 1) + tprev;
            pair_span[tid] = qlen + tg.extent_end[ts] - tprev + 1;
            pair_ids[qs * nt + ts] = tid;
        }
        const int bins = (qextent + nq) * nt + nq * textent;
        int* slab = reinterpret_cast<int*>(grouped_smem + 2 * stage_bytes);
        if constexpr (LongQuery) {
            if (bins > p.shared_bins)
                slab = p.slabs + ((size_t)blockIdx.y * gridDim.x + blockIdx.x) * p.slab_stride;
        }
        for (int i = tid; i < bins; i += DIAG_THREADS) slab[i] = 0;
        // The first target-stage barrier also publishes t_info, the slab and the pair table.
        if constexpr (LongQuery) {
            // Each chunk stays in registers for a full TGroup sweep. The CTA
            // keeps the same bins until every chunk has contributed.
            for (int chunk = 0; chunk < qrows; chunk += qrows_per_chunk) {
                uint32_t chunk_a[strips][M::steps][M::a_regs]{}, chunk_neg[strips][M::steps][M::a_regs]{};
                DiagGroupedRow chunk_rows[strips][2]{};
                diag_load_grouped_chunk<D, BITS, true, Mode>(p, qg, chunk + row0, chunk_rows, chunk_a, chunk_neg, group, tig);
                diag_sweep_target_group<D, BITS, true, Mode>(p, chunk_a, chunk_neg, chunk_rows, qrows - chunk - row0,
                                                      tg, grouped_smem, t_info, rcp, pair_off, slab, tid);
            }
        } else {
            diag_sweep_target_group<D, BITS, false, Mode>(p, a, neg, rows, qrows - row0,
                                                   tg, grouped_smem, t_info, rcp, pair_off, slab, tid);
        }

        // The compact pair IDs address the padded table without dividing by nt.
        for (int pair = warp; pair < nq * nt; pair += DIAG_WARPS) {
            const int pi = pair_ids[pair];
            const int span = pair_span[pi];
            const int* src = slab + pair_off[pi];
            const auto first = diag_scan_bins(src, span, p.band, lane, 32);
            unsigned long long best;
            if (Mode != NativeDiag && p.top3) {
                const int qs = pi >> 3, ts = pi & 7;
                const int qw = qs ? qg.win_end[qs - 1] : 0;
                const int tw = ts ? tg.win_end[ts - 1] : 0;
                const int offset = qg.extent_end[qs] - (qs ? qg.extent_end[qs - 1] : 0);
                const size_t tbegin = (size_t)tg.win_begin + tw;
                const DiagBandPair info{p.query, p.tcodes + tbegin * M::row_bytes,
                    BITS == 1 ? nullptr : p.tscale + tbegin, p.confidence, qg.win_begin + qw, (uint32_t)tbegin,
                    qg.win_end[qs] - qw, tg.win_end[ts] - tw, p.qstride, p.tstride, offset, p.tau};
                best = diag_finish_top3<D, BITS, Mode>(src, span, first, p.top2_band, lane, info);
            } else {
                best = diag_finish_top2(src, span, first, p.band ? 0 : p.top2_band, lane);
            }
            if (lane == 0) {
                const int qi = qg.domain_begin + (pi >> 3), ti = tg.domain_begin + (pi & 7);
                const size_t index = (size_t)qi * p.ldc + ti;
                if (p.forward && !p.reverse) p.forward[index] = best;
                else {
                    const long long score = p.reverse ? (long long)p.forward[index] - (long long)best
                                                      : (long long)best;
                    p.scores[index] = (float)score * (1.0f / 256.0f);
                }
            }
        }
        __syncthreads();
    }
}

template<int D, int BITS, bool LongQuery>
__global__ __launch_bounds__(DIAG_THREADS, 2) void diag_stage1_grouped_kernel(DiagGroupedParams p) {
    diag_score_groups<D, BITS, LongQuery, NativeDiag>(p);
}

template<int D, int BITS, bool LongQuery, int Mode>
__global__ __launch_bounds__(DIAG_THREADS, 2) void diag_v6_group_kernel(DiagGroupedParams p) {
    diag_score_groups<D, BITS, LongQuery, Mode>(p);
}

struct DiagTargetTile {
    uint32_t dom0 = 0;
    int domains = 0;
    uint64_t res_begin = 0, residues = 0, windows = 0, chunks = 0;

    void include_capacity(const DiagTargetTile& tile) {
        domains = std::max(domains, tile.domains);
        residues = std::max(residues, tile.residues);
        windows = std::max(windows, tile.windows);
        chunks = std::max(chunks, tile.chunks);
    }

    uint64_t index_bytes(const Options& opt) const {
        return diag_matrix_bytes(domains, windows, chunks, opt.diag_d, opt.diag_bits,
                                 opt.conf_weight ? diag_conf_storage_words(opt.diag_w) : 0);
    }
};

static std::vector<DiagTargetTile> diag_plan_target_tiles(const MmapDB& db, const Options& opt,
                                                          int max_domains, uint64_t res_limit,
                                                          uint64_t combined_budget, uint64_t bytes_per_res,
                                                          bool keep_tile_index, DiagTargetTile& capacity) {
    std::vector<DiagTargetTile> tiles;
    auto required = [&](const DiagTargetTile& cap) {
        return cap.residues * bytes_per_res + (keep_tile_index ? cap.index_bytes(opt) : 0);
    };
    for (uint32_t dom0 = 0; dom0 < db.hdr->n_doms;) {
        DiagTargetTile tile;
        tile.dom0 = dom0;
        while (tile.domains < max_domains && dom0 + tile.domains < db.hdr->n_doms) {
            const DomRec& dom = db.doms[dom0 + tile.domains];
            DiagTargetTile next = tile;
            ++next.domains;
            if (dom.L) {
                if (!tile.residues) next.res_begin = dom.res_off;
                if (dom.res_off < next.res_begin)
                    throw std::runtime_error("nonempty target precedes diag tile residue base");
                next.residues = std::max(tile.residues, dom.res_off + dom.L - next.res_begin);
            }
            uint32_t nw = diag_window_count(dom.L, opt.diag_w, opt.diag_tstride, (dom.flags & 1u) != 0);
            next.windows += nw;
            next.chunks += (nw + 15u) / 16u;
            DiagTargetTile next_capacity = capacity;
            next_capacity.include_capacity(next);
            if (next.residues > res_limit || (keep_tile_index && next.windows > UINT32_MAX) ||
                required(next_capacity) > combined_budget) break;
            tile = next;
            capacity = next_capacity;
        }
        if (!tile.domains) throw std::runtime_error("diag target tile budget cannot hold one domain");
        dom0 += tile.domains;
        tiles.push_back(tile);
    }
    return tiles;
}

static void diag_build_target_tile(const MmapDB& db, const DiagTargetTile& tile, const PackedResidue* pack,
                                   uint32_t meta_base, uint64_t win_base, uint64_t chunk_base,
                                   const uint32_t* signs, const Options& opt, MemTracker& mem,
                                   DiagWindowMatrix& index) {
    std::vector<uint64_t> offsets(tile.domains);
    std::vector<uint32_t> lengths(tile.domains);
    std::vector<uint8_t> alignable(tile.domains);
    for (int i = 0; i < tile.domains; i++) {
        const DomRec& dom = db.doms[tile.dom0 + i];
        if (dom.L && dom.res_off < tile.res_begin)
            throw std::runtime_error("nonempty target precedes diag tile residue base");
        offsets[i] = dom.L ? dom.res_off - tile.res_begin : 0;
        lengths[i] = dom.L;
        alignable[i] = (dom.flags & 1u) != 0;
    }
    uint64_t nw, nch;
    auto meta = diag_make_metas(offsets, lengths, alignable, opt.diag_w, opt.diag_tstride, nw, nch,
                               win_base, chunk_base);
    diag_build_window_matrix(pack, meta, meta_base, win_base, nw, signs,
                             opt.diag_w, opt.diag_d, opt.diag_bits, opt.diag_tstride, true, mem, index);
}

static std::string csr_db_meta_checksum(const MmapDB& db) {
    // CRC32 of the complete legacy .meta, including its ordered ID/name table.
    static const auto table=[](){
        std::array<uint32_t,256> values{};
        for(uint32_t i=0;i<values.size();i++){
            uint32_t value=i;
            for(int bit=0;bit<8;bit++)value=(value>>1)^((value&1)?0xedb88320u:0);
            values[i]=value;
        }
        return values;
    }();
    uint32_t crc=UINT32_MAX;
    for(size_t i=0;i<db.f_meta.size;i++)crc=(crc>>8)^table[(crc^db.f_meta.data[i])&255u];
    std::ostringstream out;
    out<<std::hex<<std::setw(8)<<std::setfill('0')<<(crc^UINT32_MAX);
    return out.str();
}

// Checksum of a whole sidecar. 64 MiB blocks are hashed in parallel (feature sidecars of large
// galleries span tens of GB), then the block hashes and the size are hashed together.
static uint64_t csr_content_checksum(const uint8_t* data,size_t size){
    constexpr size_t block=64ull<<20;
    const size_t nblocks=size?(size+block-1)/block:0;
    std::vector<uint64_t> sums(nblocks+1,0);
    sums[nblocks]=size;
    const size_t nt=std::max<size_t>(1,std::min<size_t>({nblocks,(size_t)16,(size_t)std::max(1u,std::thread::hardware_concurrency())}));
    std::atomic<size_t> next{0};
    auto work=[&](){
        for(size_t b;(b=next.fetch_add(1))<nblocks;)
            sums[b]=diag_checksum(data+b*block,std::min(block,size-b*block));
    };
    std::vector<std::thread> workers;
    for(size_t t=1;t<nt;t++)workers.emplace_back(work);
    work();
    for(std::thread& t:workers)t.join();
    return diag_checksum(sums.data(),sums.size()*sizeof(uint64_t));
}

static void csr_identity_file(std::ostringstream& out,const char* key,const MmapFile& f){
    out<<";"<<key<<"=";
    if(f.fd>=0&&(f.data||!f.size))
        out<<std::hex<<std::setw(16)<<std::setfill('0')<<csr_content_checksum(f.data,f.size)<<std::dec<<":"<<f.size;
    else out<<"absent";
}

// Content identity of a DB for reusing Stage-2 SW scores: the .meta CRC32 (IDs, lengths,
// offsets), checksums of the residue codes (.aa), of the structural representation the SW
// scores were computed from (.feat_u8 and .rscale_f32, or .ca_d16/.ca and .seg_i32 for a
// compact gallery whose features are recomputed from coordinates) and, when the scores were
// confidence-weighted, of the .conf_u8 bytes. A same-size edit of any of these changes it.
static std::string csr_db_identity(const MmapDB& db,bool weighted){
    std::ostringstream out;
    out<<"v2;meta="<<csr_db_meta_checksum(db);
    csr_identity_file(out,"aa",db.f_aa);
    if(db.compact_features){
        csr_identity_file(out,"ca",db.f_ca);
        if(db.f_seg.fd>=0)csr_identity_file(out,"seg",db.f_seg);
    }else{
        csr_identity_file(out,"feat",db.f_feat);
        csr_identity_file(out,"rscale",db.f_rscale);
    }
    out<<";conf=";
    if(weighted&&db.conf_u8)out<<std::hex<<std::setw(16)<<std::setfill('0')<<csr_content_checksum(db.f_conf.data,db.f_conf.size)
                               <<std::dec<<":"<<db.f_conf.size;
    else out<<"unweighted";
    return out.str();
}

// Output path guard. Every output a mode writes (CSR sidecars, --out-tsv, --timing-json,
// diag index, diag score dump) must differ from every protected input (input/reuse CSR files,
// query/target DB sidecars, diag indexes) and from the other outputs. Paths are compared by
// canonical path and, for existing files, by (st_dev, st_ino), so symlinks and hard links,
// including links between different suffixes, are caught before any file is opened.
static const char* const kCsrSuffixes[]={".csr.json",".csr.json.tmp",".csr3d.json",".csr3d.json.tmp",
                                         ".qids.u32",".qids.u32.tmp",".offsets.u64",".offsets.u64.tmp",
                                         ".tids.u32",".tids.u32.tmp",".tids.u32.zst",
                                         ".scores.f32",".scores.f32.zst",".scores3d.f32",".scores3d.f32.tmp",
                                         ".lddt.f32",".lddt.f32.tmp",".tm.f32",".tm.f32.tmp"};
static const char* const kDbSuffixes[]={".meta",".aa",".ca",".ca_d16",".feat_u8",".rscale_f32",".conf_u8",
                                        ".conf_u8.receipt.json",".plddt_stats.f32",".seg_i32",".tier0_fp16"};

static std::string guard_canonical_path(const std::string& p){
    if(char* r=::realpath(p.c_str(),nullptr)){std::string s(r);free(r);return s;}
    // Not resolvable (does not exist yet): canonicalize the parent directory.
    const size_t slash=p.find_last_of('/');
    const std::string dir=slash==std::string::npos?".":(slash==0?"/":p.substr(0,slash));
    const std::string base=slash==std::string::npos?p:p.substr(slash+1);
    if(char* r=::realpath(dir.c_str(),nullptr)){std::string s(r);free(r);return (s=="/"?"":s)+"/"+base;}
    return p;
}

struct OutputPathGuard {
    struct Entry { std::string label, canon; bool has_id=false; uint64_t dev=0, ino=0; };
    std::vector<Entry> inputs, outputs;

    static Entry entry(const std::string& path,const std::string& label){
        Entry e;e.label=label;e.canon=guard_canonical_path(path);
        struct stat st{};
        if(::stat(path.c_str(),&st)==0){e.has_id=true;e.dev=uint64_t(st.st_dev);e.ino=uint64_t(st.st_ino);}
        return e;
    }
    static bool same(const Entry& a,const Entry& b){
        return a.canon==b.canon||(a.has_id&&b.has_id&&a.dev==b.dev&&a.ino==b.ino);
    }
    // Protects an existing input file (missing files cannot be damaged).
    void protect(const std::string& path,const std::string& label){
        struct stat st{};
        if(path.empty()||::stat(path.c_str(),&st)!=0)return;
        inputs.push_back(entry(path,label));
    }
    void protect_csr(const std::string& prefix,const std::string& label){
        if(prefix.empty())return;
        for(const char* x:kCsrSuffixes)protect(prefix+x,label+" "+prefix+x);
    }
    // DB sidecars; with_indexes also protects <prefix>.diagidx and <prefix>.*.diagidx.
    void protect_db(const std::string& prefix,const std::string& label,bool with_indexes){
        if(prefix.empty())return;
        for(const char* x:kDbSuffixes)protect(prefix+x,label+" sidecar "+prefix+x);
        if(!with_indexes)return;
        protect(prefix+".diagidx",label+" diag index "+prefix+".diagidx");
        const size_t slash=prefix.find_last_of('/');
        const std::string dir=slash==std::string::npos?".":(slash==0?"/":prefix.substr(0,slash));
        const std::string stem=(slash==std::string::npos?prefix:prefix.substr(slash+1))+".";
        if(DIR* d=::opendir(dir.c_str())){
            while(const dirent* de=::readdir(d)){
                const std::string n=de->d_name;
                if(n.size()>stem.size()+8&&n.compare(0,stem.size(),stem)==0&&n.compare(n.size()-8,8,".diagidx")==0)
                    protect((slash==std::string::npos?n:dir+"/"+n),label+" diag index "+n);
            }
            ::closedir(d);
        }
    }
    void check(const std::string& path,const std::string& label){
        if(path.empty())return;
        const Entry e=entry(path,label);
        for(const Entry& in:inputs)
            if(same(e,in))throw std::runtime_error(label+" ("+path+") would overwrite input "+in.label+
                                                   "; choose an output path that names no input file");
        for(const Entry& out:outputs)
            if(same(e,out))throw std::runtime_error(label+" ("+path+") and "+out.label+" resolve to the same file");
        outputs.push_back(e);
    }
    void check_csr(const std::string& prefix,const std::string& label){
        if(prefix.empty())return;
        for(const char* x:kCsrSuffixes)check(prefix+x,label+" "+prefix+x);
    }
    // A text output that may be disabled with /dev/null (or "none" where the CLI treats it as disabled).
    void check_optional(const std::string& path,const std::string& label,bool allow_none=false){
        if(path.empty()||path=="/dev/null"||(allow_none&&path=="none"))return;
        check(path,label);
    }
};

struct DiagIndexMapping : DiagIndexFile<MmapFile> {
    double transfer_s=0.0, first_transfer_s=0.0;
    bool evict_after_upload=false;

    DiagNullMoments moments() const {
        const auto* mean=reinterpret_cast<const double*>(section(DI_MEAN));
        const auto* cov=reinterpret_cast<const double*>(section(DI_COV));
        DiagNullMoments out{{mean,mean+hdr.d},{cov,cov+(size_t)hdr.d*hdr.d},hdr.null_targets,hdr.null_windows,{}};
        auto finite=[](double v){return std::isfinite(v);};
        if(!std::all_of(out.mean.begin(),out.mean.end(),finite)||!std::all_of(out.cov.begin(),out.cov.end(),finite))
            throw std::runtime_error(std::string("invalid ")+format()+" null moments");
        return out;
    }

    uint64_t upload_null_codes(const std::vector<uint32_t>& ids, DevBuf& out, MemTracker& mem) {
        const size_t row_bytes = hdr.d / 8;
        // Coalesce adjacent sampled domains. V2 omits zero-confidence windows
        // from the empirical histogram, just as in-memory null preparation does.
        const size_t conf_bytes=conf.conf_words*sizeof(uint32_t);
        std::vector<uint8_t> filtered(conf_bytes ? DIAG_INDEX_BLOCK : 0);
        size_t dst=0, buffered=0;
        auto transfer=[&](const uint8_t* src,size_t bytes){
            if(bytes>out.bytes-dst)throw std::runtime_error("invalid diag index null window count");
            if(bytes)memcpy_h2d(out.as<uint8_t>()+dst,src,bytes,&mem);
            dst+=bytes;
        };
        for (size_t i = 0; i < ids.size();) {
            const auto& first = targets()[ids[i++]];
            uint64_t end = first.window + first.nwin;
            while (i < ids.size() && targets()[ids[i]].window == end)
                end += targets()[ids[i++]].nwin;
            const uint64_t offset = hdr.offsets[DI_CODES] + first.window * row_bytes;
            const size_t bytes = (end - first.window) * row_bytes;
            verify_range(offset,bytes);
            if(!conf_bytes){
                transfer(file.data+offset,bytes);
                continue;
            }
            verify_range(conf.offset+first.window*conf_bytes,(end-first.window)*conf_bytes);
            const auto* weights=reinterpret_cast<const uint32_t*>(section(DI_CONF))+first.window*conf.conf_words;
            const auto* codes=file.data+offset;
            for(uint64_t row=first.window;row<end;row++,weights+=conf.conf_words,codes+=row_bytes){
                if(std::all_of(weights,weights+conf.conf_words,[](uint32_t word){return word==0;}))continue;
                std::memcpy(filtered.data()+buffered,codes,row_bytes);
                buffered+=row_bytes;
                if(buffered==filtered.size()){
                    transfer(filtered.data(),buffered);
                    buffered=0;
                }
            }
        }
        transfer(filtered.data(),buffered);
        if(!conf_bytes&&dst!=out.bytes)throw std::runtime_error("invalid DIAGIDX1 null window count");
        return dst/row_bytes;
    }

    void upload(const DiagTargetTile& tile, DiagWindowMatrix& out, MemTracker& mem) {
        const uint64_t start=targets()[tile.dom0].window, chunk=targets()[tile.dom0].chunk;
        const uint64_t end=uint64_t(tile.dom0)+tile.domains;
        const uint64_t windows=(end==hdr.targets?hdr.windows:targets()[end].window)-start;
        const uint64_t chunks=(end==hdr.targets?hdr.chunks:targets()[end].chunk)-chunk;
        std::vector<DiagDomMeta> meta(tile.domains);
        for(int i=0;i<tile.domains;i++){
            const auto& t=targets()[tile.dom0+i];
            meta[i]={0,(uint32_t)(t.window-start),(uint32_t)(t.chunk-chunk),t.nwin,t.length,0,0};
        }
        auto begin=std::chrono::steady_clock::now();
        const bool first_upload=transfer_s==0.0;
        auto copy=[&](DevBuf& dst,DiagIndexSection id,uint64_t first,uint64_t count,uint64_t width){
            if(!count)return;
            const uint64_t offset=hdr.offsets[id]+first*width,bytes=count*width;
            // evict_after_upload (serve): verify, copy and evict in 64 MiB
            // steps so the mapping never holds much more than one step.
            const uint64_t step=evict_after_upload?DIAG_INDEX_BLOCK*8:bytes;
            for(uint64_t done=0;done<bytes;done+=step){
                const uint64_t n=std::min(step,bytes-done);
                verify_range(offset+done,n);
                auto copy_start=std::chrono::steady_clock::now();
                memcpy_h2d(static_cast<uint8_t*>(dst.p)+done,file.data+offset+done,n,&mem);
                transfer_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-copy_start).count();
                if(evict_after_upload)file.evict_range(offset+done,n);
            }
        };
        memcpy_h2d(out.meta.p,meta.data(),meta.size()*sizeof(DiagDomMeta),&mem);
        if(out.confidence.p && windows){
            // The inverse mass is derived from window length in both formats.
            const size_t width=diag_conf_words(hdr.w)*sizeof(uint32_t);
            const size_t stride=width+sizeof(float);
            if(conf.conf_words)verify_range(conf.offset+start*width,windows*width);
            const auto* weights=conf.conf_words ? section(DI_CONF)+start*width : nullptr;
            const uint64_t batch_rows=std::min<uint64_t>(windows,DIAG_INDEX_BLOCK/stride);
            std::vector<uint8_t> confidence(batch_rows*stride);
            uint64_t first=0, filled=0;
            auto flush=[&]{
                const auto copy_start=std::chrono::steady_clock::now();
                memcpy_h2d(out.confidence.as<uint8_t>()+first*stride,confidence.data(),filled*stride,&mem);
                transfer_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-copy_start).count();
                first+=filled;
                filled=0;
            };
            for(const auto& m:meta){
                if(!m.nwin)continue;
                const unsigned len=std::min(m.L,hdr.w);
                const float inv_mass=1.0f/(DIAG_UNIT_MASS*len);
                for(uint32_t i=0;i<m.nwin;i++){
                    auto* dst=confidence.data()+filled*stride;
                    if(weights){
                        std::memcpy(dst,weights,width);
                        weights+=width;
                    }else{
                        std::memset(dst,255,len);
                        std::memset(dst+len,0,width-len);
                    }
                    std::memcpy(dst+width,&inv_mass,sizeof(inv_mass));
                    if(++filled==batch_rows)flush();
                }
            }
            if(filled)flush();
        }
        copy(out.codes,DI_CODES,start,windows,hdr.d*hdr.bits/8u);
        if(hdr.bits!=1){
            copy(out.scales,DI_SCALE,start,windows,sizeof(float));
            copy(out.rcp_tsmax,DI_RCP,chunk,chunks,sizeof(float));
        }
        out.nwin=windows;
        const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-begin).count();
        if(first_upload)first_transfer_s=elapsed;
    }
};

static void diag_set_deterministic_null(cublasHandle_t blas) {
    if(cublasSetAtomicsMode(blas,CUBLAS_ATOMICS_NOT_ALLOWED)!=CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cannot set deterministic cuBLAS atomics mode for diag null");
}

// Base stamps for the index binding plus the .conf_u8 stamp (slot 4) for DIAGIDX2.
static std::array<DiagFileStamp,5> diag_db_stamps5(const MmapDB& db,bool weighted){
    std::array<DiagFileStamp,5> out{};
    const auto base=diag_db_stamps(db,db.compact_features);
    std::copy(base.begin(),base.end(),out.begin());
    if(weighted)out[4]=diag_file_stamp(db.f_conf);
    return out;
}

static void diag_save_target_index(const MmapDB& db,const Options& opt,GpuPackStaging& packst,
                                  const uint32_t* signs,const DiagNullMoments& null,MemTracker& mem,
                                  const std::array<DiagFileStamp,5>& original_db) {
    DiagIndexHeader h{};
    DiagIndexConfidence conf{};
    const bool weighted=opt.conf_weight&&db.conf_u8;
    const bool coordinate=db.compact_features;
    const std::string name=diag_index_magic(weighted);
    std::memcpy(h.magic,name.data(),8);
    h.version=diag_index_version(weighted,coordinate);h.header_bytes=sizeof(h)+(weighted?sizeof(conf):0);
    if(weighted)conf.conf_words=diag_conf_words(opt.diag_w);
    h.d=opt.diag_d;h.bits=opt.diag_bits;h.w=opt.diag_w;
    h.stride=opt.diag_tstride;h.seed=opt.diag_seed;h.null_n=opt.diag_null_n;h.null_blocks=DIAG_NULL_BLOCKS;
    h.targets=db.hdr->n_doms;h.alignable=db.hdr->n_alignable;
    h.null_targets=null.ntargets;h.boot_identity=diag_boot_identity();
    const auto base=diag_db_files(db,coordinate);
    // Slot 4 is .conf_u8, bound in the DIAGIDX2 extension rather than the base header.
    const std::array<const MmapFile*,5> files{base[0],base[1],base[2],base[3],weighted?&db.f_conf:nullptr};
    struct stat destination;
    const bool destination_exists=::stat(opt.diag_save_index.c_str(),&destination)==0;
    for(size_t i=0;i<files.size();i++){
        if (!files[i]) continue;
        auto& saved_stamp=i==4?conf.db_stamp:h.db_stamp[i];
        auto& checksum=i==4?conf.db_checksum:h.db_checksum[i];
        saved_stamp=original_db[i];
        if(destination_exists&&saved_stamp.dev==uint64_t(destination.st_dev)&&
           saved_stamp.ino==uint64_t(destination.st_ino))
            throw std::runtime_error(name+" output aliases a target DB sidecar");
        const auto stamp=diag_file_stamp(*files[i]);
        if(std::memcmp(&stamp,&saved_stamp,sizeof(stamp))!=0)
            throw std::runtime_error("target DB changed during "+name+" null preparation");
        checksum=diag_checksum(files[i]->data,files[i]->size);
    }
    if(destination_exists&&!weighted){
        struct stat sidecar;
        if(::stat((opt.t_prefix+".conf_u8").c_str(),&sidecar)==0&&
           destination.st_dev==sidecar.st_dev&&destination.st_ino==sidecar.st_ino)
            throw std::runtime_error(name+" output aliases a target DB sidecar");
    }
    std::vector<DiagIndexTarget> meta(h.targets);
    for(uint64_t i=0;i<h.targets;i++){
        meta[i]=diag_index_target(db.doms[i],opt,h.windows,h.chunks);
        h.windows+=meta[i].nwin;
        h.chunks+=(meta[i].nwin+15u)/16u;
    }
    for(uint32_t tid:null.tids)h.null_windows+=meta[tid].nwin;
    diag_index_layout(h,conf);
    h.checksum=diag_checksum(&h,offsetof(DiagIndexHeader,checksum));
    if(weighted)conf.checksum=diag_checksum(&conf,offsetof(DiagIndexConfidence,checksum));
    AtomicFileDraft draft(opt.diag_save_index);
    if(::ftruncate(draft.fd,(off_t)h.bytes)!=0)throw std::runtime_error("failed sizing "+name);
    draft.write(&h,sizeof(h),0);
    if(weighted)draft.write(&conf,sizeof(conf),sizeof(h));
    draft.write(meta.data(),meta.size()*sizeof(meta[0]),h.offsets[DI_META]);
    draft.write(null.tids.data(),null.tids.size()*sizeof(uint32_t),h.offsets[DI_NULL_IDS]);
    draft.write(null.mean.data(),null.mean.size()*sizeof(double),h.offsets[DI_MEAN]);
    draft.write(null.cov.data(),null.cov.size()*sizeof(double),h.offsets[DI_COV]);

    DiagTargetTile cap;
    const uint64_t bytes_per_res=sizeof(PackedResidue);
    const uint64_t res_limit=std::max<uint64_t>(db.hdr->max_L,(128ull<<20)/bytes_per_res);
    auto tiles=diag_plan_target_tiles(db,opt,32768,res_limit,UINT64_MAX,bytes_per_res,true,cap);
    DevBuf pack(&mem);
    pack.reset(cap.residues*bytes_per_res);
    DiagWindowMatrix matrix;
    diag_alloc_matrix(matrix,cap.domains,cap.windows,cap.chunks,opt.diag_d,opt.diag_bits,mem,
                      weighted ? conf.conf_words+1 : 0);
    std::vector<uint8_t> buffer(DIAG_INDEX_BLOCK);
    for(const auto& tile:tiles){
        if(tile.residues)upload_pack_range(db,tile.res_begin,tile.residues,packst,pack.as<PackedResidue>(),&mem,opt.low_host_ram);
        diag_build_target_tile(db,tile,pack.as<PackedResidue>(),0,0,0,signs,opt,mem,matrix);
        auto write_device=[&](const DevBuf& src,DiagIndexSection section,uint64_t row,uint64_t count,uint64_t width){
            uint64_t bytes=count*width,offset=h.offsets[section]+row*width;
            for(uint64_t pos=0;pos<bytes;pos+=buffer.size()){
                auto n=std::min<uint64_t>(bytes-pos,buffer.size());
                memcpy_d2h(buffer.data(),src.as<uint8_t>()+pos,n);
                draft.write(buffer.data(),n,offset+pos);
            }
        };
        const auto& m=meta[tile.dom0];
        if(weighted){
            const size_t width=conf.conf_words*sizeof(uint32_t),stride=width+sizeof(float);
            const size_t batch_rows=buffer.size()/stride;
            for(uint64_t row=0;row<tile.windows;row+=batch_rows){
                const size_t rows=std::min<uint64_t>(tile.windows-row,batch_rows);
                memcpy_d2h(buffer.data(),matrix.confidence.as<uint8_t>()+row*stride,rows*stride);
                // Only the byte weights are stored. The final word is derived on upload.
                for(size_t i=1;i<rows;i++)
                    std::memmove(buffer.data()+i*width,buffer.data()+i*stride,width);
                draft.write(buffer.data(),rows*width,conf.offset+(m.window+row)*width);
            }
        }
        write_device(matrix.codes,DI_CODES,m.window,tile.windows,h.d*h.bits/8u);
        if(h.bits!=1){
            write_device(matrix.scales,DI_SCALE,m.window,tile.windows,sizeof(float));
            write_device(matrix.rcp_tsmax,DI_RCP,m.chunk,tile.chunks,sizeof(float));
        }
    }
    for(size_t i=0;i<files.size();i++){
        if (!files[i]) continue;
        const auto after=diag_file_stamp(*files[i]);
        if(std::memcmp(&after,&original_db[i],sizeof(after))!=0)
            throw std::runtime_error("target DB changed while building "+name);
    }
    MmapFile output;
    if(!output.open_map(draft.temp))throw std::runtime_error("cannot read "+name+" for checksums");
    uint64_t checksum_pos=h.offsets[DI_CHECKSUMS];
    for(uint64_t pos=h.header_bytes;pos<h.offsets[DI_CHECKSUMS];pos+=DIAG_INDEX_BLOCK){
        uint64_t checksum=diag_checksum(output.data+pos,std::min(DIAG_INDEX_BLOCK,h.offsets[DI_CHECKSUMS]-pos));
        draft.write(&checksum,sizeof(checksum),checksum_pos);
        checksum_pos+=sizeof(checksum);
    }
    draft.publish();
    std::cerr<<name<<" published "<<h.targets<<" targets, "<<h.windows<<" windows, "<<h.bytes<<" bytes\n";
}

static int run_build_diag_index(int argc,char** argv){
    if(argc==3&&std::string(argv[2])=="--help"){print_usage(std::cout);return 0;}
    Options opt;int rc=0;
    if(!parse_options(argc,argv,opt,rc,true))return rc;
    try{
        // The index may replace an existing index, never a DB sidecar or another output.
        OutputPathGuard guard;
        guard.protect_db(opt.t_prefix,"target DB",false);
        guard.protect(opt.diag_null_list,"--diag-null-list");
        guard.check(opt.diag_save_index,"output index");
        guard.check_optional(opt.timing_json,"--timing-json");
        guard.check_optional(opt.diag_dump_signs,"--diag-dump-signs");
        guard.check_optional(opt.diag_dump_scores,"--diag-dump-scores");
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
    MmapDB db;
    if(!db.open(opt.t_prefix,false,false))return 1;
    if(opt.conf_weight&&!db.open_confidence(opt.t_prefix))return 1;
    cublasHandle_t blas=nullptr;
    try{
        if(db.hdr->n_doms>(uint32_t)INT_MAX)throw std::runtime_error("diag target DB exceeds signed domain IDs");
        CUDA_CHECK(cudaSetDevice(opt.gpu));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop,opt.gpu));
        if(prop.major*10+prop.minor<75)throw std::runtime_error("diag requires compute capability 7.5 or newer");
        if(cublasCreate(&blas)!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cublasCreate failed");
        diag_set_deterministic_null(blas);
        MemTracker mem;
        GpuPackStaging packst;
        packst.init(&mem,std::min<uint64_t>(1u<<20,std::max<uint64_t>(1,db.hdr->total_res)),db.hdr->dim,db.conf_u8,&db);
        auto signs=diag_make_sign_bits(opt.diag_seed,opt.diag_d);
        DevBuf device_signs(&mem);
        device_signs.reset(signs.size()*sizeof(uint32_t));
        memcpy_h2d(device_signs.p,signs.data(),device_signs.bytes,&mem);
        const auto original_db=diag_db_stamps5(db,opt.conf_weight&&db.conf_u8);
        auto null=diag_prepare_null(db,opt,packst,device_signs.as<uint32_t>(),blas,mem,
                                    diag_select_null_domains(db,opt));
        diag_save_target_index(db,opt,packst,device_signs.as<uint32_t>(),null,mem,original_db);
        cublasDestroy(blas);
        return 0;
    }catch(const std::exception& e){
        if(blas)cublasDestroy(blas);
        std::cerr<<"ERROR: "<<e.what()<<"\n";
        return 1;
    }
}

struct DiagHostGroups {
    std::vector<DiagGroup> groups;
    std::vector<int> fallback;
    uint32_t chunks = 0;
};

template<typename GetMeta, typename FitsSlab>
static DiagHostGroups diag_pack_groups(int domains, int max_rows, int max_count, int w,
                                       GetMeta get_meta, FitsSlab fits_slab) {
    DiagHostGroups out;
    DiagGroup group{};
    auto finish = [&]() {
        if (!group.count) return;
        std::fill(group.win_end + group.count, group.win_end + DIAG_GROUP_DOMAINS, UINT16_MAX);
        group.rcp_begin = out.chunks;
        out.chunks += (group.windows + 15) / 16;
        out.groups.push_back(group);
        group = {};
    };
    for (int i = 0; i < domains; i++) {
        const DiagDomMeta m = get_meta(i);
        if (!m.nwin || m.nwin > (uint32_t)max_rows || m.L > DIAG_GROUP_MAX_LEN) {
            finish();
            out.fallback.push_back(i);
            continue;
        }
        const int extent = diag_span_offset(m.L, w);
        const int sum = group.count ? group.extent_end[group.count - 1] : 0;
        if (group.count == max_count || group.windows + (int)m.nwin > max_rows ||
            !fits_slab(group.count + 1, sum + extent)) finish();
        if (!group.count) {
            group.domain_begin = i;
            group.win_begin = m.win_begin;
        }
        const int prev_extent = group.count ? group.extent_end[group.count - 1] : 0;
        group.windows += m.nwin;
        group.win_end[group.count] = group.windows;
        group.extent_end[group.count++] = prev_extent + extent;
    }
    finish();
    return out;
}

struct DiagDeviceGroups {
    DevBuf groups, fallback, rcp;
    int count = 0, fallback_count = 0;

    void upload(const DiagHostGroups& host, const float* scales, MemTracker& mem) {
        groups.tr = fallback.tr = rcp.tr = &mem;
        count = (int)host.groups.size();
        fallback_count = (int)host.fallback.size();
        const size_t group_bytes = host.groups.size() * sizeof(DiagGroup);
        const size_t fallback_bytes = host.fallback.size() * sizeof(int);
        if (groups.bytes < group_bytes) groups.reset(group_bytes);
        if (fallback.bytes < fallback_bytes) fallback.reset(fallback_bytes);
        if (count) memcpy_h2d(groups.p, host.groups.data(), group_bytes, &mem);
        if (fallback_count) memcpy_h2d(fallback.p, host.fallback.data(), fallback_bytes, &mem);
        if (scales && count) {
            const size_t rcp_bytes = (size_t)host.chunks * sizeof(float);
            if (rcp.bytes < rcp_bytes) rcp.reset(rcp_bytes);
            diag_group_tsmax<<<count, DIAG_GROUP_TROWS / 16>>>(groups.as<DiagGroup>(), scales, rcp.as<float>());
            CUDA_CHECK(cudaGetLastError());
        }
    }
};

struct DiagScoreWorkspace {
    DevBuf slab, forward;
    int grid_ctas = 0, slice_ctas = 0;
    int grouped_smem = 0, grouped_bins = 0, q_group_rows = 0, q_group_count = 0, q_extent_cap = 0;
    int longq_smem = 0, longq_shared_bins = 0, longq_slab_stride = 0;
    uint32_t diag_cap = 0, shared_slab_bytes = 0;
    bool wide = false;

    uint64_t plan(const cudaDeviceProp& prop, uint32_t qmaxL, uint32_t tmaxL,
                  int batch_q, int tilecap, const Options& opt) {
        diag_cap = diag_span_len(qmaxL, tmaxL, opt.diag_w);
        wide = diag_wide_bins(diag_window_count(qmaxL, opt.diag_w, opt.diag_qstride, true),
                             diag_window_count(tmaxL, opt.diag_w, opt.diag_tstride, true));
        grid_ctas = (int)std::min<uint64_t>((uint64_t)batch_q * tilecap, prop.multiProcessorCount * 4u);
        uint32_t bin_bytes = wide ? sizeof(unsigned long long) : sizeof(int);
        uint32_t pair_bytes = diag_cap * (1 + opt.diag_rev) * bin_bytes;
        const int bstride = opt.diag_d * opt.diag_bits / 8 + 16;
        uint32_t shared_budget = ((prop.major >= 8 ? 40u : 32u) << 10) - 2 * DIAG_TARGET_ROWS * bstride;
        shared_slab_bytes = std::min(pair_bytes, shared_budget);
        slice_ctas = prop.multiProcessorCount * 4;
        const int shared_limit = (int)std::min<size_t>(prop.major >= 8 ? 96u << 10 : 64u << 10,
            std::max(prop.sharedMemPerBlock, prop.sharedMemPerBlockOptin));
        const int bbytes = 2 * diag_group_brows(opt.diag_bits) * bstride;
        // Leave room for the static pair table, packed target positions and scales.
        const int bin_limit = (shared_limit - bbytes - DIAG_GROUP_STATIC_BYTES) / sizeof(int32_t);
        q_group_rows = diag_plan_qrows(opt);
        const int max_extent = DIAG_GROUP_MAX_LEN - opt.diag_w;
        const int qmax_extent = std::min({diag_span_offset(qmaxL, opt.diag_w), max_extent,
                                         q_group_rows * opt.diag_qstride - 1});
        const int tmax_extent = std::min({diag_span_offset(tmaxL, opt.diag_w), max_extent,
                                         DIAG_GROUP_TROWS * opt.diag_tstride - 1});
        // Even the largest eligible singleton target must fit with any QGroup.
        q_group_count = std::min(DIAG_GROUP_DOMAINS, bin_limit / (qmax_extent + tmax_extent + 1));
        q_extent_cap = std::min(q_group_rows * opt.diag_qstride, q_group_count * qmax_extent);
        const int t_extent_cap = std::min(DIAG_GROUP_TROWS * opt.diag_tstride, DIAG_GROUP_DOMAINS * tmax_extent);
        grouped_bins = std::min(bin_limit, DIAG_GROUP_DOMAINS * q_extent_cap +
                                q_group_count * (t_extent_cap + DIAG_GROUP_DOMAINS));
        grouped_smem = bbytes + grouped_bins * sizeof(int32_t);
        const int longq_extent = diag_span_offset(std::min<uint32_t>(qmaxL, DIAG_LONGQ_MAX_LEN), opt.diag_w);
        const int longq_bins = DIAG_GROUP_DOMAINS * (longq_extent + 1) + t_extent_cap;
        longq_shared_bins = std::min(bin_limit, longq_bins);
        longq_smem = bbytes + longq_shared_bins * sizeof(int32_t);
        longq_slab_stride = longq_bins > longq_shared_bins ? longq_bins : 0;
        // Only the first slice_ctas grid slots can run when the last slice is partial.
        const uint64_t longq_global_bytes = (qmaxL > DIAG_GROUP_MAX_LEN ||
            diag_window_count(qmaxL, opt.diag_w, opt.diag_qstride, true) > (uint32_t)q_group_rows)
            ? (uint64_t)std::max(batch_q, slice_ctas) * longq_slab_stride * sizeof(int) : 0;
        const uint64_t fallback_bytes = pair_bytes > shared_slab_bytes ? (uint64_t)grid_ctas * pair_bytes : 0;
        return std::max(longq_global_bytes, fallback_bytes);
    }
};

static DiagHostGroups diag_pack_target_groups(const MmapDB& db, const DiagTargetTile& tile,
                                              uint64_t& win_base, const Options& opt,
                                              const DiagScoreWorkspace& ws,const DiagIndexTarget* persisted) {
    auto get_meta = [&](int i) {
        if(persisted){
            const auto& t=persisted[tile.dom0+i];
            const uint64_t offset=persisted[tile.dom0].window;
            return DiagDomMeta{0,(uint32_t)(t.window-offset+win_base),0,t.nwin,t.length,0,0};
        }
        const DomRec& dom = db.doms[tile.dom0 + i];
        DiagDomMeta m{};
        m.L = dom.L;
        m.win_begin = (uint32_t)win_base;
        m.nwin = diag_window_count(dom.L, opt.diag_w, opt.diag_tstride, (dom.flags & 1u) != 0);
        win_base += m.nwin;
        return m;
    };
    auto fits_slab = [&](int count, int extent) {
        return count * ws.q_extent_cap + ws.q_group_count * (extent + count) <= ws.grouped_bins;
    };
    auto groups=diag_pack_groups(tile.domains, DIAG_GROUP_TROWS, DIAG_GROUP_DOMAINS, opt.diag_w,
                                 get_meta, fits_slab);
    if(persisted){
        const auto& last=persisted[tile.dom0+tile.domains-1];
        win_base+=last.window+last.nwin-persisted[tile.dom0].window;
    }
    return groups;
}

template<int D, int Bits>
struct DiagConfig {
    static constexpr int dim = D, bits = Bits;
};

template<typename Fn>
static void diag_dispatch(const Options& opt, Fn run) {
    if (opt.diag_bits == 8) {
        if (opt.diag_d == 128) run(DiagConfig<128, 8>{});
        else run(DiagConfig<256, 8>{});
    } else if (opt.diag_bits == 4) {
        if (opt.diag_d == 128) run(DiagConfig<128, 4>{});
        else run(DiagConfig<256, 4>{});
    } else {
        if (opt.diag_d == 128) run(DiagConfig<128, 1>{});
        else if (opt.diag_d == 256) run(DiagConfig<256, 1>{});
        else run(DiagConfig<512, 1>{});
    }
}

template<int BITS, typename Fn>
static void diag_dispatch_scoring(const Options& opt, Fn run) {
    if constexpr (BITS == 1) {
        if (opt.diag_ternary) {
            if (opt.diag_empirical) run(std::integral_constant<int, EmpiricalTernary>{});
            else run(std::integral_constant<int, GaussianTernary>{});
            return;
        }
        if (opt.diag_empirical) {
            run(std::integral_constant<int, EmpiricalBinary>{});
            return;
        }
    }
    if (opt.diag_top3) run(std::integral_constant<int, GaussianTop3>{});
    else run(std::integral_constant<int, NativeDiag>{});
}

template<int D, int BITS, int Mode>
static void diag_launch_fallback(const DiagScoreParams& p, const DiagScoreWorkspace& ws) {
    size_t shbytes = 2 * DIAG_TARGET_ROWS * (D * BITS / 8 + 16) + ws.shared_slab_bytes;
    unsigned grid = std::min<uint64_t>(ws.grid_ctas, (uint64_t)p.batch_q * p.tile_n);
    auto launch = [&](auto wide) {
        constexpr bool is_wide = decltype(wide)::value;
        if constexpr (Mode == NativeDiag)
            diag_stage1_kernel<D, BITS, is_wide><<<grid, DIAG_THREADS, shbytes>>>(p);
        else
            diag_v6_pair_kernel<D, BITS, is_wide, Mode><<<grid, DIAG_THREADS, shbytes>>>(p);
        CUDA_CHECK(cudaGetLastError());
    };
    launch(std::false_type{});
    if (p.has_wide_pairs) launch(std::true_type{});
}

template<int D, int BITS, bool LongQuery, int Mode>
static void diag_launch_grouped(const DiagScoreParams& p, const DiagDeviceGroups& qgroups,
                                const DiagDeviceGroups& tgroups, DiagScoreWorkspace& ws) {
    if (!qgroups.count || !tgroups.count) return;
    const int nq = qgroups.count;
    const int slices = std::min(tgroups.count, LongQuery ? (ws.slice_ctas + nq - 1) / nq
                                                       : std::max(1, ws.slice_ctas / nq));
    int tail_slice_qgroups = nq;
    DiagTargetSlices fewer_slices{};
    if constexpr (LongQuery) {
        // Omit the excess CTAs in the rounded-up last grid row. Queries that
        // skip it partition all their targets among the other slices.
        if (slices > 1 && (int64_t)slices * nq > ws.slice_ctas) {
            tail_slice_qgroups = ws.slice_ctas % nq;
            fewer_slices = {tgroups.count / (slices - 1), tgroups.count % (slices - 1)};
        }
    }
    const dim3 grid(qgroups.count, slices);
    const int smem = LongQuery ? ws.longq_smem : ws.grouped_smem;
    DiagGroupedParams gp{
        p.query[0], qgroups.groups.as<DiagGroup>(), tgroups.groups.as<DiagGroup>(),
        p.tcodes, p.tscale, tgroups.rcp.as<float>(), p.confidence, {tgroups.count / slices, tgroups.count % slices},
        fewer_slices, tail_slice_qgroups,
        p.ldc, p.qstride, p.tstride, p.band, p.top2_band, ws.longq_shared_bins, ws.longq_slab_stride,
        p.tau, ws.slab.as<int>(), ws.forward.as<unsigned long long>(), false, p.scores, p.top3
    };
    for (int orient = 0; orient < p.orientations; orient++) {
        gp.query = p.query[orient];
        gp.reverse = orient != 0;
        if constexpr (Mode == NativeDiag)
            diag_stage1_grouped_kernel<D, BITS, LongQuery><<<grid, DIAG_THREADS, smem>>>(gp);
        else
            diag_v6_group_kernel<D, BITS, LongQuery, Mode><<<grid, DIAG_THREADS, smem>>>(gp);
        CUDA_CHECK(cudaGetLastError());
    }
}

static double diag_score_tile(const DiagWindowMatrix& qfwd, const DiagWindowMatrix& qrev,
                              const DiagWindowMatrix& tindex, uint32_t target_meta_off,
                              int tile_n, int batch_q, int ldc, const Options& opt,
                              const DiagDeviceGroups& qgroups, const DiagDeviceGroups& longq_groups,
                              const DiagDeviceGroups& tgroups, DiagScoreWorkspace& ws, float* scores,
                              uint64_t& longq_grouped_pairs) {
    auto t0 = std::chrono::steady_clock::now();
    auto view = [](const DiagWindowMatrix& q) {
        return DiagQueryView{q.codes.as<int8_t>(), q.rows.as<DiagQueryRow>(), q.precise.as<DiagPreciseRow>(),
                             q.negative.as<int8_t>(), q.active.as<int>(), q.lut.as<uint16_t>(), q.confidence.as<uint32_t>()};
    };
    const DiagScoreParams p{
        {view(qfwd), view(qrev)},
        qfwd.meta.as<DiagDomMeta>(), tindex.codes.as<int8_t>(), tindex.scales.as<float>(),
        tindex.rcp_tsmax.as<float>(), tindex.meta.as<DiagDomMeta>() + target_meta_off,
        {opt.conf_weight ? tindex.confidence.as<uint32_t>() : nullptr, diag_conf_words(opt.diag_w)},
        tile_n, batch_q, ldc, opt.diag_w, opt.diag_qstride, opt.diag_tstride, opt.diag_top3 ? 0 : opt.diag_band,
        opt.diag_top2_band, 1 + opt.diag_rev, (1ull << 32) / batch_q, ws.diag_cap, ws.shared_slab_bytes,
        ws.wide, opt.diag_tau, ws.slab.p, scores, nullptr, nullptr, opt.diag_top3
    };
    diag_dispatch(opt, [&](auto config) {
        constexpr int d = decltype(config)::dim, bits = decltype(config)::bits;
        diag_dispatch_scoring<bits>(opt, [&](auto scoring) {
            constexpr int mode = decltype(scoring)::value;
            if constexpr (mode == GaussianTernary) {
                // This path needs both query planes and the precise Gaussian
                // statistics. Score one pair per CTA to stay spill-free.
                diag_launch_fallback<d, bits, mode>(p, ws);
            } else {
                diag_launch_grouped<d, bits, false, mode>(p, qgroups, tgroups, ws);
                diag_launch_grouped<d, bits, true, mode>(p, longq_groups, tgroups, ws);
                if (qgroups.fallback_count) {
                    DiagScoreParams fp = p;
                    fp.batch_q = qgroups.fallback_count;
                    fp.batch_reciprocal = (1ull << 32) / fp.batch_q;
                    fp.fallback_qids = qgroups.fallback.as<int>();
                    diag_launch_fallback<d, bits, mode>(fp, ws);
                }
                if (tgroups.fallback_count && (qgroups.count || longq_groups.count)) {
                    DiagScoreParams fp = p;
                    fp.tile_n = tgroups.fallback_count;
                    fp.fallback_tids = tgroups.fallback.as<int>();
                    // Only queries of length <= 4096 are scored by this launch.
                    fp.has_wide_pairs = false;
                    diag_launch_fallback<d, bits, mode>(fp, ws);
                }
            }
        });
    });
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!opt.diag_ternary || opt.diag_empirical)
        longq_grouped_pairs += (uint64_t)longq_groups.count * (tile_n - tgroups.fallback_count);
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct Stage2Context {
    const PackedResidue* qpack=nullptr;
    const QProf* qprof=nullptr;
    PackedResidue* tpack=nullptr;
    void* frontier=nullptr;
    int frontier_stride=0;
    const float* aa_pair=nullptr;
    bool rev=false;
    bool int8_prec=true;
    bool conf_weight=false;
    int go_i16=0;
    int ge_i16=0;
    float sw_scale=0.0f;
    float cos_shift=0.0f;
    float gap_open=0.0f;
    float gap_extend=0.0f;
    float cos_scale=0.0f;
    int grid_ctas=1;
    int kernel_mode=1;
    bool v2_safe=false;
    int v2_suspect_threshold=32767;
    MemTracker* mem=nullptr;
    double* stage2_kernel_s=nullptr;
    double* fp32_replay_s=nullptr;
    uint64_t* v2_suspect_reruns=nullptr;
    uint64_t* v2_kernel_batches=nullptr;
};
struct Stage2Workspace {
    DevBuf d_jobs,d_results,d_tmp_jobs,d_tmp_results,d_work,d_indices,d_count;
    void init(MemTracker* tr){
        d_jobs.tr=d_results.tr=d_tmp_jobs.tr=d_tmp_results.tr=d_work.tr=d_indices.tr=d_count.tr=tr;
        d_work.reset(4);d_count.reset(4);
    }
    void ensure(size_t njobs){
        size_t jb=std::max<size_t>(njobs*sizeof(GpuJob),1),rb=std::max<size_t>(njobs*sizeof(SWResult),1);
        size_t ib=std::max<size_t>(njobs*sizeof(int),1);
        if(d_jobs.bytes<jb)d_jobs.reset(jb);
        if(d_results.bytes<rb)d_results.reset(rb);
        if(d_tmp_jobs.bytes<jb)d_tmp_jobs.reset(jb);
        if(d_tmp_results.bytes<rb)d_tmp_results.reset(rb);
        if(d_indices.bytes<ib)d_indices.reset(ib);
    }
    inline void reset_work(){CUDA_CHECK(cudaMemset(d_work.p,0,4));}
    std::vector<SWResult> run(const std::vector<GpuJob>& input,const Stage2Context& ctx){
        std::vector<SWResult> out;
        const size_t n=input.size();
        if(!n)return out;
        if(n>(uint64_t)std::numeric_limits<int>::max()/2u)throw std::runtime_error("too many Stage-2 jobs in one launch batch");
        const bool use_v2=ctx.int8_prec&&ctx.kernel_mode==2&&ctx.v2_safe;
        const auto i16_kernel=ctx.conf_weight ? sw_i16_kernel<true> : sw_i16_kernel<false>;
        const auto f32_kernel=ctx.conf_weight ? sw_f32_kernel<true> : sw_f32_kernel<false>;
        std::vector<GpuJob> ordered=input;
        for(size_t i=0;i<n;i++)ordered[i].pad0=(uint32_t)i;
        if(use_v2&&!ctx.rev){
            std::stable_sort(ordered.begin(),ordered.end(),[](const GpuJob&a,const GpuJob&b){
                if(a.qslot!=b.qslot)return a.qslot<b.qslot;
                if(a.tL!=b.tL)return a.tL>b.tL;
                if(a.qL!=b.qL)return a.qL>b.qL;
                if(a.tid!=b.tid)return a.tid<b.tid;
                return a.admission<b.admission;
            });
        }else{
            std::stable_sort(ordered.begin(),ordered.end(),[](const GpuJob&a,const GpuJob&b){
                uint64_t aw=(uint64_t)a.qL*(uint64_t)a.tL,bw=(uint64_t)b.qL*(uint64_t)b.tL;
                if(aw!=bw)return aw>bw;
                if(a.tL!=b.tL)return a.tL>b.tL;
                if(a.qL!=b.qL)return a.qL>b.qL;
                if(a.tid!=b.tid)return a.tid<b.tid;
                return a.admission<b.admission;
            });
        }
        std::vector<GpuJob> kernel_jobs;
        const GpuJob* launch_jobs=ordered.data();
        size_t kernel_n=n;
        if(use_v2&&!ctx.rev){
            kernel_jobs.reserve(n+64);
            size_t pos=0;
            while(pos<n){
                size_t end=pos+1;
                while(end<n&&ordered[end].qslot==ordered[pos].qslot)end++;
                for(size_t z=pos;z<end;z++)kernel_jobs.push_back(ordered[z]);
                if(((end-pos)&1u)!=0u){
                    GpuJob pad=ordered[end-1];
                    pad.pad1=1u;
                    kernel_jobs.push_back(pad);
                }
                pos=end;
            }
            kernel_n=kernel_jobs.size();
            launch_jobs=kernel_jobs.data();
        }
        if(kernel_n>(uint64_t)std::numeric_limits<int>::max()/2u)throw std::runtime_error("too many packed Stage-2 jobs in one launch batch");
        ensure(kernel_n);
        CUDA_CHECK(cudaMemset(d_results.p,0,kernel_n*sizeof(SWResult)));
        memcpy_h2d(d_jobs.p,launch_jobs,kernel_n*sizeof(GpuJob),ctx.mem);
        int nj=(int)kernel_n;
        std::vector<SWResult> phys(kernel_n);
        if(ctx.int8_prec){
            auto k0=std::chrono::steady_clock::now();
            if(use_v2){
                reset_work();
                int nwork=ctx.rev?nj:(nj+1)/2;
                sw_i16x2_mma_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(d_jobs.as<GpuJob>(),nj,nwork,ctx.qpack,ctx.qprof,ctx.tpack,0,
                    reinterpret_cast<uint32_t*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.rev?1:0,ctx.go_i16,ctx.ge_i16,
                    ctx.sw_scale,ctx.cos_shift,ctx.v2_suspect_threshold,d_work.as<int>(),d_results.as<SWResult>());
                if(ctx.v2_kernel_batches)(*ctx.v2_kernel_batches)++;
            }else{
                i16_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(d_jobs.as<GpuJob>(),nj,ctx.qpack,ctx.qprof,ctx.tpack,0,
                    reinterpret_cast<int16_t*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.rev?1:0,ctx.go_i16,ctx.ge_i16,
                    ctx.sw_scale,ctx.cos_shift,d_results.as<SWResult>());
            }
            CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
            memcpy_d2h(phys.data(),d_results.p,kernel_n*sizeof(SWResult));

            if(use_v2){
                std::vector<GpuJob> suspect_jobs;
                std::vector<int> suspect_pos;
                for(int i=0;i<nj;i++){
                    if((phys[i].flags&V2_SUSPECT_FLAG)!=0u&&(phys[i].flags&V2_REPLAY_FLAG)==0u){
                        suspect_pos.push_back(i);
                        suspect_jobs.push_back(launch_jobs[i]);
                    }
                }
                if(!suspect_jobs.empty()){
                    size_t sn=suspect_jobs.size();
                    CUDA_CHECK(cudaMemset(d_tmp_results.p,0,sn*sizeof(SWResult)));
                    memcpy_h2d(d_tmp_jobs.p,suspect_jobs.data(),sn*sizeof(GpuJob),ctx.mem);
                    sw_i16_kernel<false><<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(d_tmp_jobs.as<GpuJob>(),(int)sn,ctx.qpack,ctx.qprof,ctx.tpack,0,
                        reinterpret_cast<int16_t*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.rev?1:0,ctx.go_i16,ctx.ge_i16,
                        ctx.sw_scale,ctx.cos_shift,d_tmp_results.as<SWResult>());
                    CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
                    std::vector<SWResult> sr(sn);
                    memcpy_d2h(sr.data(),d_tmp_results.p,sn*sizeof(SWResult));
                    for(size_t z=0;z<sn;z++)phys[suspect_pos[z]]=sr[z];
                    if(ctx.v2_suspect_reruns)*ctx.v2_suspect_reruns+=(uint64_t)sn;
                }
                memcpy_h2d(d_results.p,phys.data(),kernel_n*sizeof(SWResult),ctx.mem);
            }
            auto k1=std::chrono::steady_clock::now();
            if(ctx.stage2_kernel_s)*ctx.stage2_kernel_s+=std::chrono::duration<double>(k1-k0).count();

            CUDA_CHECK(cudaMemset(d_count.p,0,4));
            int threads=256,blocks=(nj+threads-1)/threads;
            compact_flagged_kernel<<<blocks,threads>>>(d_results.as<SWResult>(),nj,d_indices.as<int>(),d_count.as<int>());
            CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
            int replay_n=0;
            memcpy_d2h(&replay_n,d_count.p,sizeof(int));
            if(replay_n>0){
                reset_work();
                f32_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(d_jobs.as<GpuJob>(),replay_n,ctx.qpack,ctx.qprof,ctx.tpack,0,
                    reinterpret_cast<float*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.rev?1:0,0,
                    ctx.gap_open,ctx.gap_extend,ctx.cos_scale,ctx.cos_shift,d_indices.as<int>(),d_work.as<int>(),d_results.as<SWResult>());
                CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
            }
            auto k2=std::chrono::steady_clock::now();
            if(ctx.fp32_replay_s)*ctx.fp32_replay_s+=std::chrono::duration<double>(k2-k1).count();
            memcpy_d2h(phys.data(),d_results.p,kernel_n*sizeof(SWResult));
        }else{
            auto k0=std::chrono::steady_clock::now();
            reset_work();
            f32_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(d_jobs.as<GpuJob>(),nj,ctx.qpack,ctx.qprof,ctx.tpack,0,
                reinterpret_cast<float*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.rev?1:0,0,
                ctx.gap_open,ctx.gap_extend,ctx.cos_scale,ctx.cos_shift,nullptr,d_work.as<int>(),d_results.as<SWResult>());
            CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
            auto k1=std::chrono::steady_clock::now();
            if(ctx.stage2_kernel_s)*ctx.stage2_kernel_s+=std::chrono::duration<double>(k1-k0).count();
            memcpy_d2h(phys.data(),d_results.p,kernel_n*sizeof(SWResult));
        }
        out.assign(n,SWResult{});
        for(size_t i=0;i<kernel_n;i++){
            if(launch_jobs[i].pad1!=0u)continue;
            uint32_t orig=launch_jobs[i].pad0;
            if(orig<n)out[orig]=phys[i];
        }
        return out;
    }
};

struct ChunkedJobs {
    std::vector<std::vector<GpuJob>> jobs;
    std::vector<std::vector<uint32_t>> orig;
};
static ChunkedJobs map_jobs_to_gather_chunks(const std::vector<GpuJob>& jobs,const std::vector<GatherChunk>& chunks){
    std::unordered_map<uint32_t,std::pair<uint32_t,uint64_t>> loc;
    for(uint32_t ci=0;ci<chunks.size();ci++){
        for(size_t i=0;i<chunks[ci].tids.size();i++)loc.emplace(chunks[ci].tids[i],std::make_pair(ci,chunks[ci].local_off[i]));
    }
    ChunkedJobs out;out.jobs.resize(chunks.size());out.orig.resize(chunks.size());
    for(uint32_t ji=0;ji<jobs.size();ji++){
        auto it=loc.find(jobs[ji].tid);
        if(it==loc.end())throw std::runtime_error("admitted target missing from gather partition");
        GpuJob j=jobs[ji];
        j.block=it->second.first;
        j.t_res_off=it->second.second;
        uint32_t ci=it->second.first;
        out.jobs[ci].push_back(j);
        out.orig[ci].push_back(ji);
    }
    return out;
}
static std::vector<SWResult> execute_stage2_jobs(const std::vector<GpuJob>& jobs,const MmapDB& tdb,bool resident,
                                                 uint64_t chunk_cap_res,GpuPackStaging& packst,
                                                 Stage2Workspace& ws,const Stage2Context& ctx,uint64_t& gather_chunks){
    if(jobs.empty())return {};
    if(resident)return ws.run(jobs,ctx);
    std::vector<uint32_t> unique_tids;unique_tids.reserve(jobs.size());
    for(const GpuJob& j:jobs)unique_tids.push_back(j.tid);
    std::sort(unique_tids.begin(),unique_tids.end());
    unique_tids.erase(std::unique(unique_tids.begin(),unique_tids.end()),unique_tids.end());
    std::vector<GatherChunk> chunks=partition_gather_targets(tdb,unique_tids,chunk_cap_res);
    ChunkedJobs cj=map_jobs_to_gather_chunks(jobs,chunks);
    std::vector<SWResult> out(jobs.size());
    for(size_t ci=0;ci<chunks.size();ci++){
        upload_pack_gather_chunk(tdb,chunks[ci],packst,ctx.tpack,ctx.mem);
        std::vector<SWResult> sub=ws.run(cj.jobs[ci],ctx);
        for(size_t pos=0;pos<sub.size();pos++)out[cj.orig[ci][pos]]=sub[pos];
        gather_chunks++;
    }
    return out;
}

static void build_query_ca_batch(const MmapDB& qdb,const std::vector<uint32_t>& qids,size_t q0,size_t qn,
                                 const std::vector<uint64_t>& qres_off,std::vector<float>& qca,std::vector<float>& qnorm,
                                 std::vector<float>& qlr){
    uint64_t total=0;
    for(size_t z=0;z<qn;z++)total+=qdb.doms[qids[q0+z]].L;
    qca.assign((size_t)total*3u,0.0f);
    qnorm.assign((size_t)total,std::numeric_limits<float>::infinity());
    qlr.assign((size_t)total*2u,0.0f);
    for(size_t z=0;z<qn;z++){
        uint32_t qid=qids[q0+z];
        const DomRec& dr=qdb.doms[qid];
        int L=(int)dr.L;
        size_t dst=(size_t)qres_off[z]*3u;
        qdb.decode_ca(qid,qca.data()+dst);
        std::vector<int> cnt((size_t)L,0);
        std::vector<int> cnt_lr((size_t)L,0);
        double n_lr=0.0;
        for(int a=0;a<L;a++){
            float xa=qca[dst+(size_t)a],ya=qca[dst+(size_t)L+(size_t)a],za=qca[dst+(size_t)2u*L+(size_t)a];
            for(int b=a+1;b<L;b++){
                float dx=xa-qca[dst+(size_t)b],dy=ya-qca[dst+(size_t)L+(size_t)b],dz=za-qca[dst+(size_t)2u*L+(size_t)b];
                float d2=dx*dx+dy*dy+dz*dz;
                if(d2<225.0f){
                    float d=sqrtf(d2);
                    if(d<15.0f){cnt[(size_t)a]++;cnt[(size_t)b]++;
                        if(b-a>=12){cnt_lr[(size_t)a]++;cnt_lr[(size_t)b]++;n_lr+=1.0;}}
                }
            }
        }
        for(int a=0;a<L;a++)if(cnt[(size_t)a])qnorm[qres_off[z]+(size_t)a]=1.0f/(float)cnt[(size_t)a];
        for(int a=0;a<L;a++)
            qlr[2u*(qres_off[z]+(size_t)a)]=cnt_lr[(size_t)a]?1.0f/(float)cnt_lr[(size_t)a]:std::numeric_limits<float>::infinity();
        if(L>=1)qlr[2u*qres_off[z]+1u]=(float)n_lr;
    }
}

struct CaStream {
    struct JumpRange {
        uint32_t tid;
        uint32_t count;
        uint64_t first;
    };

    uint64_t cap_res=0;
    PinnedBuf h_ca;
    // These are file offsets, so reopening the same DB does not invalidate them.
    std::vector<JumpRange> jump_ranges;
    std::vector<uint32_t> gathered_tids;

    void init(const MmapDB& db, uint64_t cap, bool resident) {
        gathered_tids.clear();
        jump_ranges.clear();
        cap_res = resident ? 1 : cap;
        h_ca.reset((size_t)std::max<uint64_t>(cap_res * 3u * sizeof(float), 1u));
        if (resident || !db.ca_is_d16) return;

        // Index the sorted jump table once so a cold gather needs at most one
        // read of the table per domain, with no searches through mapped pages.
        const CaD16View& ca = db.ca_d16;
        uint64_t next = 0;
        for (uint32_t tid = 0; tid < db.hdr->n_doms && next < ca.n_jumps; ++tid) {
            const DomRec& dom = db.doms[tid];
            if (!dom.L) continue;
            while (next < ca.n_jumps && ca.jumps[next].global_res_idx < dom.res_off) ++next;
            const uint64_t first = next;
            const uint64_t end = dom.res_off + dom.L;
            while (next < ca.n_jumps && ca.jumps[next].global_res_idx < end) ++next;
            if (next > first) jump_ranges.push_back({tid, (uint32_t)(next - first), first});
        }
    }

    void gather_host(const MmapDB& db, const GatherChunk& chunk) {
        if (chunk.total_res > cap_res) throw std::runtime_error("CA gather chunk capacity exceeded");
        float* h = h_ca.as<float>();
        if (!db.ca_is_d16) {
            gather_in_parallel(chunk.tids.size(), [&](size_t i) {
                const DomRec& dom = db.doms[chunk.tids[i]];
                pread_exact(db.f_ca.fd, h + chunk.local_off[i] * 3u, dom.L * 3u * sizeof(float),
                            dom.res_off * 3u * sizeof(float));
            });
            return;
        }

        const CaD16View& ca = db.ca_d16;
        gather_in_parallel(chunk.tids.size(),
                           [&, deltas = std::vector<int16_t>{}, jumps = std::vector<CaD16Jump>{}](size_t i) mutable {
            const uint32_t tid = chunk.tids[i];
            const DomRec& dom = db.doms[tid];
            float anchor[3];
            pread_exact(db.f_ca.fd, anchor, sizeof(anchor), ca.anchors_off + tid * sizeof(anchor));
            const size_t ndeltas = dom.L * 3u;
            if (deltas.size() < ndeltas) deltas.resize(ndeltas);
            pread_exact(db.f_ca.fd, deltas.data(), ndeltas * sizeof(int16_t),
                        ca.deltas_off + dom.res_off * 3u * sizeof(int16_t));

            // Give the existing decoder a one-domain view with local indices.
            CaD16Jump empty_jump{};
            CaD16View local = ca;
            local.anchors = anchor;
            local.deltas = deltas.data();
            local.jumps = &empty_jump;
            local.n_jumps = 0;
            local.segment_breaks = nullptr;  // This one-domain view decodes coordinates only.
            const auto range = std::lower_bound(jump_ranges.begin(), jump_ranges.end(), tid,
                                               [](const JumpRange& r, uint32_t id) { return r.tid < id; });
            if (range != jump_ranges.end() && range->tid == tid) {
                if (jumps.size() < range->count) jumps.resize(range->count);
                pread_exact(db.f_ca.fd, jumps.data(), range->count * sizeof(CaD16Jump),
                            ca.jumps_off + range->first * sizeof(CaD16Jump));
                for (size_t j = 0; j < range->count; ++j) jumps[j].global_res_idx -= dom.res_off;
                local.jumps = jumps.data();
                local.n_jumps = range->count;
            }
            if (!ca_d16_decode_soa(local, 0, 0, dom.L, h + chunk.local_off[i] * 3u))
                throw std::runtime_error("corrupt 0PCAD16 coordinates for domain " + std::to_string(tid));
        });
    }

    void upload_gather(const MmapDB& db,const GatherChunk& chunk,float* dst,MemTracker* tr,bool low_host_ram){
        const bool needs_read = gathered_tids != chunk.tids;
        if (needs_read) {
            gathered_tids.clear();
            gather_host(db, chunk);
            gathered_tids = chunk.tids;
        }
        size_t bytes=(size_t)chunk.total_res*3u*sizeof(float);
        memcpy_h2d(dst,h_ca.p,bytes,tr);
        if(low_host_ram && needs_read){
            for(size_t i=0;i<chunk.tids.size();i++){
                uint32_t tid=chunk.tids[i];
                const DomRec& dr=db.doms[tid];
                if(db.ca_is_d16){
                    db.f_ca.evict_range(db.ca_d16.deltas_off+(size_t)dr.res_off*3u*sizeof(int16_t),(size_t)dr.L*3u*sizeof(int16_t));
                }else{
                    db.f_ca.evict_range((size_t)dr.res_off*3u*sizeof(float),(size_t)dr.L*3u*sizeof(float));
                }
            }
        }
    }
};


static void upload_ca_resident(const MmapDB& db,void* d_tca,size_t ca_bytes,MemTracker* tr,bool low_host_ram){
    if(ca_bytes==0||db.hdr->total_res==0)return;
    if(!db.ca_is_d16){
        if(low_host_ram){
            const size_t ca_chunk=64ull<<20;
            for(size_t off=0;off<ca_bytes;off+=ca_chunk){
                size_t n=std::min(ca_chunk,ca_bytes-off);
                memcpy_h2d((char*)d_tca+off,(const char*)db.ca_soa+off,n,tr);
                db.f_ca.evict_range(off,n);
            }
            db.f_ca.evict_all();
        }else{
            memcpy_h2d(d_tca,db.ca_soa,ca_bytes,tr);
        }
        return;
    }
    const size_t max_chunk_res=(64ull<<20)/(3u*sizeof(float));
    std::vector<float> buf;
    uint32_t d=0;
    const uint32_t n_doms=db.hdr->n_doms;
    while(d<n_doms){
        if(db.doms[d].L==0){d++;continue;}
        uint64_t start_res=db.doms[d].res_off;
        uint64_t cur_end=start_res;
        uint32_t d_end=d;
        while(d_end<n_doms){
            const DomRec& dr=db.doms[d_end];
            if(dr.L==0){d_end++;continue;}
            if(dr.res_off!=cur_end)break;
            uint64_t next_span=(cur_end-start_res)+dr.L;
            if(d_end>d&&next_span>max_chunk_res)break;
            cur_end+=dr.L;
            d_end++;
        }
        uint64_t span_res=cur_end-start_res;
        buf.resize((size_t)span_res*3u);
        for(uint32_t i=d;i<d_end;i++){
            const DomRec& dr=db.doms[i];
            if(dr.L==0)continue;
            db.decode_ca(i,buf.data()+(size_t)(dr.res_off-start_res)*3u);
        }
        memcpy_h2d((float*)d_tca+start_res*3u,buf.data(),(size_t)span_res*3u*sizeof(float),tr);
        if(low_host_ram){
            db.f_ca.evict_range(db.ca_d16.deltas_off+(size_t)start_res*3u*sizeof(int16_t),
                                (size_t)span_res*3u*sizeof(int16_t));
        }
        d=d_end;
    }
    if(low_host_ram)db.f_ca.evict_all();
}

struct Rescore3DWorkspace {
    DevBuf d_jobs,d_scores,d_traceoff,d_pathoff,d_info,d_pathlen,d_path,d_trace,d_out,d_tm;
    int maxL=0,nwarps=0;
    size_t tm_stride=0;
    void init(MemTracker* tr,int maxL_,int nwarps_){
        maxL=std::max(1,maxL_);
        nwarps=std::max(1,nwarps_);
        tm_stride=(size_t)(7u*(uint64_t)maxL*sizeof(float)+2u*(uint64_t)maxL*sizeof(int));
        tm_stride=(tm_stride+15u)&~size_t(15u);
        d_jobs.tr=d_scores.tr=d_traceoff.tr=d_pathoff.tr=d_info.tr=d_pathlen.tr=d_path.tr=d_trace.tr=d_out.tr=d_tm.tr=tr;
        d_tm.reset(tm_stride*(size_t)nwarps);
    }
    void ensure_jobs(size_t n){
        size_t jb=std::max<size_t>(n*sizeof(GpuJob),1),sb=std::max<size_t>(n*sizeof(float),1);
        size_t ob=std::max<size_t>(n*sizeof(uint64_t),1),ib=std::max<size_t>(n*sizeof(TraceInfo),1);
        size_t pb=std::max<size_t>(n*sizeof(uint32_t),1),rb=std::max<size_t>(n*sizeof(Rescore3DResult),1);
        if(d_jobs.bytes<jb)d_jobs.reset(jb);
        if(d_scores.bytes<sb)d_scores.reset(sb);
        if(d_traceoff.bytes<ob)d_traceoff.reset(ob);
        if(d_pathoff.bytes<ob)d_pathoff.reset(ob);
        if(d_info.bytes<ib)d_info.reset(ib);
        if(d_pathlen.bytes<pb)d_pathlen.reset(pb);
        if(d_out.bytes<rb)d_out.reset(rb);
    }
    void ensure_trace_path(size_t trace_bytes,size_t path_bytes){
        trace_bytes=std::max<size_t>(trace_bytes,1);
        path_bytes=std::max<size_t>(path_bytes,1);
        if(d_trace.bytes<trace_bytes)d_trace.reset(trace_bytes);
        if(d_path.bytes<path_bytes)d_path.reset(path_bytes);
    }
};

struct Rescore3DContext {
    const MmapDB* tdb=nullptr;
    const PackedResidue* qpack=nullptr;
    const QProf* qprof=nullptr;
    const float* qca=nullptr;
    const float* qnorm=nullptr;
    const float* qlr=nullptr;   // long-range lDDT norms (see build_query_ca_batch)
    PackedResidue* tpack=nullptr;
    float* tca=nullptr;
    bool resident=false;
    uint64_t chunk_cap_res=0;
    GpuPackStaging* packst=nullptr;
    CaStream* cast=nullptr;
    const float* aa_pair=nullptr;
    void* frontier=nullptr;
    int frontier_stride=0;
    bool int8_prec=true;
    bool tm_fast1=false;
    bool legacy=false;          // --rescore3d-legacy: GPU TM-align search + all-pair lDDT
    int go_i16=0,ge_i16=0;
    float sw_scale=0.0f,cos_shift=0.0f,gap_open=0.0f,gap_extend=0.0f,cos_scale=0.0f;
    int grid_ctas=1;
    uint64_t trace_budget_bytes=0;
    MemTracker* mem=nullptr;
    Rescore3DWorkspace* ws=nullptr;
    bool low_host_ram=false;
};

static inline uint64_t rescore_pair_bytes(const GpuJob& j){
    uint64_t row_words=((uint64_t)j.tL+7u)>>3;
    uint64_t trace=(uint64_t)j.qL*row_words*sizeof(uint32_t);
    uint64_t path=(uint64_t)std::min(j.qL,j.tL)*sizeof(uint32_t);
    return trace+path;
}

static std::vector<Rescore3DResult> process_rescore3d_chunk(const std::vector<GpuJob>& jobs,const std::vector<float>& scores,
                                                            const Rescore3DContext& ctx){
    const size_t n=jobs.size();
    if(!n)return {};
    if(n>(uint64_t)std::numeric_limits<int>::max()/2u)throw std::runtime_error("too many 3D jobs in one wave");
    std::vector<uint64_t> traceoff(n),pathoff(n);
    uint64_t trace_words=0,path_entries=0;
    for(size_t i=0;i<n;i++){
        const GpuJob& j=jobs[i];
        traceoff[i]=trace_words;
        pathoff[i]=path_entries;
        trace_words+=(uint64_t)j.qL*(((uint64_t)j.tL+7u)>>3);
        path_entries+=(uint64_t)std::min(j.qL,j.tL);
    }
    uint64_t trace_bytes=trace_words*sizeof(uint32_t),path_bytes=path_entries*sizeof(uint32_t);
    if(trace_bytes+path_bytes>ctx.trace_budget_bytes)
        throw std::runtime_error("3D wave exceeds trace arena budget");
    Rescore3DWorkspace& ws=*ctx.ws;
    ws.ensure_jobs(n);
    ws.ensure_trace_path((size_t)trace_bytes,(size_t)path_bytes);
    memcpy_h2d(ws.d_jobs.p,jobs.data(),n*sizeof(GpuJob),ctx.mem);
    memcpy_h2d(ws.d_scores.p,scores.data(),n*sizeof(float),ctx.mem);
    memcpy_h2d(ws.d_traceoff.p,traceoff.data(),n*sizeof(uint64_t),ctx.mem);
    memcpy_h2d(ws.d_pathoff.p,pathoff.data(),n*sizeof(uint64_t),ctx.mem);
    if(trace_bytes)CUDA_CHECK(cudaMemset(ws.d_trace.p,0,(size_t)trace_bytes));
    if(ctx.int8_prec){
        sw_trace_i16_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(ws.d_jobs.as<GpuJob>(),(int)n,ctx.qpack,ctx.qprof,ctx.tpack,
            reinterpret_cast<int16_t*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.go_i16,ctx.ge_i16,ctx.sw_scale,ctx.cos_shift,
            ws.d_trace.as<uint32_t>(),ws.d_traceoff.as<uint64_t>(),ws.d_info.as<TraceInfo>());
        CUDA_CHECK(cudaGetLastError());
        sw_trace_f32_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(ws.d_jobs.as<GpuJob>(),(int)n,ctx.qpack,ctx.qprof,ctx.tpack,
            reinterpret_cast<float*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.gap_open,ctx.gap_extend,ctx.cos_scale,ctx.cos_shift,
            ws.d_trace.as<uint32_t>(),ws.d_traceoff.as<uint64_t>(),ws.d_info.as<TraceInfo>(),1);
        CUDA_CHECK(cudaGetLastError());
    }else{
        sw_trace_f32_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(ws.d_jobs.as<GpuJob>(),(int)n,ctx.qpack,ctx.qprof,ctx.tpack,
            reinterpret_cast<float*>(ctx.frontier),ctx.frontier_stride,ctx.aa_pair,ctx.gap_open,ctx.gap_extend,ctx.cos_scale,ctx.cos_shift,
            ws.d_trace.as<uint32_t>(),ws.d_traceoff.as<uint64_t>(),ws.d_info.as<TraceInfo>(),0);
        CUDA_CHECK(cudaGetLastError());
    }
    int threads=256,blocks=(int)((n+threads-1)/threads);
    traceback3d_kernel<<<blocks,threads>>>(ws.d_jobs.as<GpuJob>(),(int)n,ws.d_trace.as<uint32_t>(),ws.d_traceoff.as<uint64_t>(),
        ws.d_info.as<TraceInfo>(),ws.d_path.as<uint32_t>(),ws.d_pathoff.as<uint64_t>(),ws.d_pathlen.as<uint32_t>());
    CUDA_CHECK(cudaGetLastError());
    metrics3d_kernel<<<ctx.grid_ctas,dim3(32,WARPS_PER_CTA)>>>(ws.d_jobs.as<GpuJob>(),(int)n,ws.d_scores.as<float>(),
        ws.d_path.as<uint32_t>(),ws.d_pathoff.as<uint64_t>(),ws.d_pathlen.as<uint32_t>(),ctx.qca,ctx.tca,ctx.qnorm,ctx.qlr,
        ctx.tm_fast1?1:0,ctx.legacy?1:0,ws.maxL,ws.d_tm.as<uint8_t>(),ws.tm_stride,ws.d_out.as<Rescore3DResult>());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<Rescore3DResult> out(n);
    memcpy_d2h(out.data(),ws.d_out.p,n*sizeof(Rescore3DResult));
    return out;
}

static void execute_rescore3d_jobs(const std::vector<GpuJob>& jobs,const std::vector<float>& scores,
                                   Rescore3DContext& cxi,std::vector<Rescore3DResult>& out){
    const size_t n=jobs.size();
    out.assign(n,Rescore3DResult{});
    if(!n)return;
    Rescore3DContext& ctx=cxi;
    if(ctx.trace_budget_bytes==0){
        size_t free_b=0,total_b=0;
        CUDA_CHECK(cudaMemGetInfo(&free_b,&total_b));
        uint64_t cap=(total_b>=100ull*1024ull*1024ull*1024ull)?(16ull<<30):(2ull<<30);
        uint64_t budget=(uint64_t)(free_b/3u);
        ctx.trace_budget_bytes=std::max<uint64_t>(256ull<<20,std::min<uint64_t>(cap,budget));
    }
    size_t pos=0;
    while(pos<n){
        uint64_t bytes=0;
        size_t end=pos;
        while(end<n){
            uint64_t need=rescore_pair_bytes(jobs[end]);
            if(need>ctx.trace_budget_bytes)throw std::runtime_error("single 3D pair exceeds trace arena budget");
            if(end>pos&&bytes+need>ctx.trace_budget_bytes)break;
            bytes+=need;
            end++;
        }
        size_t wn=end-pos;
        if(ctx.resident){
            std::vector<GpuJob> sub(jobs.begin()+pos,jobs.begin()+end);
            std::vector<float> ss(scores.begin()+pos,scores.begin()+end);
            std::vector<Rescore3DResult> rr=process_rescore3d_chunk(sub,ss,ctx);
            for(size_t z=0;z<wn;z++)out[pos+z]=rr[z];
        }else{
            std::vector<uint32_t> unique_tids;
            unique_tids.reserve(wn);
            for(size_t z=pos;z<end;z++)unique_tids.push_back(jobs[z].tid);
            std::sort(unique_tids.begin(),unique_tids.end());
            unique_tids.erase(std::unique(unique_tids.begin(),unique_tids.end()),unique_tids.end());
            std::vector<GatherChunk> chunks=partition_gather_targets(*ctx.tdb,unique_tids,ctx.chunk_cap_res);
            std::vector<GpuJob> wave_jobs(jobs.begin()+pos,jobs.begin()+end);
            ChunkedJobs cj=map_jobs_to_gather_chunks(wave_jobs,chunks);
            for(size_t ci=0;ci<chunks.size();ci++){
                upload_pack_gather_chunk(*ctx.tdb,chunks[ci],*ctx.packst,ctx.tpack,ctx.mem);
                ctx.cast->upload_gather(*ctx.tdb,chunks[ci],ctx.tca,ctx.mem,ctx.low_host_ram);
                std::vector<float> ss;
                ss.reserve(cj.jobs[ci].size());
                for(uint32_t orig:cj.orig[ci])ss.push_back(scores[pos+(size_t)orig]);
                std::vector<Rescore3DResult> rr=process_rescore3d_chunk(cj.jobs[ci],ss,ctx);
                for(size_t z=0;z<rr.size();z++)out[pos+(size_t)cj.orig[ci][z]]=rr[z];
            }
        }
        pos=end;
    }
}

static void rescore3d_hit_batch(std::vector<std::vector<HitLite>>& batch_hits,
                                const std::vector<uint64_t>& qoff,const std::vector<int>& qlens,
                                const MmapDB& tdb,Rescore3DContext& ctx,uint64_t& pairs3d){
    std::vector<GpuJob> jobs;
    std::vector<float> scores;
    std::vector<std::pair<int,int>> loc;
    for(size_t z=0;z<batch_hits.size();z++){
        for(size_t hi=0;hi<batch_hits[z].size();hi++){
            HitLite& h=batch_hits[z][hi];
            if(h.tid>=tdb.hdr->n_doms)continue;
            if(!(h.score>0.0f)){
                h.score=0.0f;h.lddt=0.0f;h.tm=0.0f;
                continue;
            }
            const DomRec& dr=tdb.doms[h.tid];
            if(!dr.L){h.score=0.0f;h.lddt=0.0f;h.tm=0.0f;continue;}
            GpuJob j{};
            j.tid=h.tid;
            j.qslot=(uint32_t)z;
            j.admission=(uint32_t)hi;
            j.qL=(uint32_t)qlens[z];
            j.tL=dr.L;
            j.q_res_off=qoff[z];
            j.t_res_off=dr.res_off;
            jobs.push_back(j);
            scores.push_back(h.score);
            loc.push_back(std::make_pair((int)z,(int)hi));
        }
    }
    std::vector<Rescore3DResult> rr;
    execute_rescore3d_jobs(jobs,scores,ctx,rr);
    for(size_t i=0;i<rr.size();i++){
        HitLite& h=batch_hits[(size_t)loc[i].first][(size_t)loc[i].second];
        h.score=rr[i].score;
        h.lddt=rr[i].lddt;
        h.tm=rr[i].tm;
        if(rr[i].path_len)pairs3d++;
    }
}

static inline SWResult decode_stage2_result(SWResult r,bool int8_prec,bool rev,float inv_sw_scale);

struct PrunedRevOutput {
    std::vector<HitLite> hits;
    uint64_t evaluated=0;
    uint64_t pruned=0;
};
static inline bool certified_better(const HitLite& a,const HitLite& b){
    if(a.score!=b.score)return a.score>b.score;
    return a.tid<b.tid;
}
struct PrunedRevBatchOutput {
    std::vector<std::vector<HitLite>> hits;
    uint64_t evaluated=0,pruned=0;
};
struct PrunedCand {
    uint32_t tid;
    uint32_t tL;
    uint64_t t_res_off;
    float fwd;
};
static PrunedRevBatchOutput finish_pruned_rev_batch(int b,const std::vector<int>& qlens,const std::vector<uint64_t>& qoff,
                                                    std::vector<std::vector<PrunedCand>>& orders,
                                                    const MmapDB& tdb,bool resident,
                                                    uint64_t chunk_cap_res,GpuPackStaging& packst,
                                                    Stage2Workspace& ws,const Stage2Context& ctx,uint64_t& gather_chunks,
                                                    int max_out,float inv_sw_scale,
                                                    uint64_t& total_cells,uint64_t& replay_cells,uint64_t& fp32_fallbacks){
    PrunedRevBatchOutput out;
    out.hits.resize((size_t)b);
    if(max_out<=0)throw std::runtime_error("--prune-rev requires --max-out > 0");
    const size_t m=(size_t)max_out;
    std::vector<size_t> pos((size_t)b,0);
    std::vector<std::vector<HitLite>> certified((size_t)b);
    for(int z=0;z<b;z++){
        std::sort(orders[(size_t)z].begin(),orders[(size_t)z].end(),[](const PrunedCand&a,const PrunedCand&b_){
            if(a.fwd!=b_.fwd)return a.fwd>b_.fwd;
            return a.tid<b_.tid;
        });
    }
    const size_t first_wave=std::max<size_t>(m*2u,2048u);
    const size_t next_wave=std::max<size_t>(m*4u,4096u);
    int iter=0;
    for(;;){
        std::vector<GpuJob> evaljobs;
        const size_t wlim=(iter==0)?first_wave:next_wave;
        for(int z=0;z<b;z++){
            auto& ord=orders[(size_t)z];
            auto& cert=certified[(size_t)z];
            bool has_m=cert.size()>=m;
            HitLite mth{};
            if(has_m){
                if(cert.size()>m){
                    std::nth_element(cert.begin(),cert.begin()+(ptrdiff_t)m,cert.end(),certified_better);
                    cert.resize(m);
                }
                std::sort(cert.begin(),cert.end(),certified_better);
                mth=cert[m-1];
            }
            size_t taken=0;
            while(pos[(size_t)z]<ord.size()&&taken<wlim){
                const PrunedCand& c=ord[pos[(size_t)z]];
                if(has_m){
                    bool can_beat=(c.fwd>mth.score)||(c.fwd==mth.score&&c.tid<mth.tid);
                    if(!can_beat)break;
                }
                GpuJob j{};j.tid=c.tid;j.qslot=(uint32_t)z;j.admission=(uint32_t)pos[(size_t)z];
                j.qL=(uint32_t)qlens[(size_t)z];j.tL=c.tL;j.block=0;
                j.q_res_off=qoff[(size_t)z];j.t_res_off=c.t_res_off;
                evaljobs.push_back(j);
                pos[(size_t)z]++;taken++;
            }
        }
        if(evaljobs.empty())break;
        std::vector<SWResult> rrs=execute_stage2_jobs(evaljobs,tdb,resident,chunk_cap_res,packst,ws,ctx,gather_chunks);
        for(size_t e=0;e<evaljobs.size();e++){
            SWResult r=decode_stage2_result(rrs[e],ctx.int8_prec,true,inv_sw_scale);
            const GpuJob& j=evaljobs[e];
            total_cells+=(uint64_t)j.qL*j.tL*2u;
            if(ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)j.qL*j.tL*2u;}
            certified[(size_t)j.qslot].push_back(HitLite{j.tid,r.score});
        }
        iter++;
    }
    for(int z=0;z<b;z++){
        out.evaluated+=(uint64_t)pos[(size_t)z];
        out.pruned+=(uint64_t)(orders[(size_t)z].size()-pos[(size_t)z]);
        auto& cert=certified[(size_t)z];
        std::sort(cert.begin(),cert.end(),certified_better);
        if(cert.size()>m)cert.resize(m);
        out.hits[(size_t)z]=std::move(cert);
    }
    return out;
}

static inline SWResult decode_stage2_result(SWResult r,bool int8_prec,bool rev,float inv_sw_scale){
    if(int8_prec&&(r.flags&1u)==0){
        int F=(int)r.fwd_i16-(int)SW_ZERO;
        int R=(int)r.rev_i16-(int)SW_ZERO;
        float fw=float(F)*inv_sw_scale;
        float rv=float(R)*inv_sw_scale;
        r.fwd=fw;
        r.rev=rv;
        r.score=rev?(float(F-R)*inv_sw_scale):fw;
    }
    return r;
}
struct QueryBoundStats {
    double max_scale_norm=0.0;
    double max_off=0.0;
    int max_delta=0;
};
static QueryBoundStats compute_query_bound_stats(const std::vector<PackedResidue>& qpack,
                                                  const std::vector<QProf>& qprof,
                                                  const std::vector<float>& aa_pair,
                                                  float sw_scale,float cos_shift){
    QueryBoundStats out;
    const size_t n=std::min(qpack.size(),qprof.size());
    for(size_t i=0;i<n;i++){
        int sumsq=0;
        for(int k=0;k<55;k++){int v=(int)qpack[i].feat[k];sumsq+=v*v;}
        double sn=std::fabs((double)qprof[i].qscl)*std::sqrt((double)sumsq);
        if(sn>out.max_scale_norm)out.max_scale_norm=sn;
        int ad=std::abs((int)qprof[i].delta);if(ad>out.max_delta)out.max_delta=ad;
        int qa=(int)qprof[i].aa;qa=qa<20?qa:19;
        for(int ta=0;ta<21;ta++){
            float aa=aa_pair[(size_t)qa*21u+(size_t)ta];
            float off=sw_scale*((aa+cos_shift)+qprof[i].bf);
            double ao=std::fabs((double)off);
            if(ao>out.max_off)out.max_off=ao;
        }
    }
    return out;
}
static double scan_target_scale_norm_host(const MmapDB& db,int max_threads){
    const uint64_t n=db.hdr->total_res;
    const int D=(int)db.hdr->dim;
    if(!n)return 0.0;
    int nt=std::max(1,std::min(max_threads,(int)std::thread::hardware_concurrency()));
    nt=std::min(nt,(int)std::min<uint64_t>(8,n));
    std::vector<double> local((size_t)nt,0.0);
    std::vector<std::thread> workers;
    for(int ti=0;ti<nt;ti++){
        uint64_t begin=n*(uint64_t)ti/(uint64_t)nt;
        uint64_t end=n*(uint64_t)(ti+1)/(uint64_t)nt;
        workers.emplace_back([&,ti,begin,end](){
            double best=0.0;
            for(uint64_t r=begin;r<end;r++){
                const uint8_t* src=db.feat_u8+r*(size_t)D;
                int sumsq=0;
                for(int k=0;k<D;k++){int v=(int)src[k]-Q_INT8_MAX;sumsq+=v*v;}
                double sn=std::fabs((double)db.rscale_f32[r])*std::sqrt((double)sumsq);
                if(sn>best)best=sn;
            }
            local[(size_t)ti]=best;
        });
    }
    for(std::thread& t:workers)t.join();
    double best=0.0;for(double x:local)best=std::max(best,x);
    return best;
}

struct RescoreModeOptions {
    std::string q_input,t_prefix,in_prefix,out_prefix,out_tsv="none",timing_json,prec="int8";
    int top_k=10000,max_out=0,gpu=0,batch_q=64;
    bool tm_fast1=false,comp_bias=false,low_host_ram=false,rescore3d_legacy=false;
    float cos_scale=55.0f,cos_shift=-20.0f,aa_weight=1.4f,comp_bias_scale=1.0f;
    float gap_open=21.0f,gap_extend=2.1f,csls=0.0f;
};

static void print_rescore3d_usage(std::ostream& os){
    os<<"Usage:\n  sw_fast_0p_gpu rescore3d <qdb> <tdb> <in_csr_prefix> <out_prefix>\n"
      <<"    [--top-k K] [--max-out M] [--legacy [--tm-fast1]] [--prec int8|fp32]\n"
      <<"    [--cos-scale X] [--cos-shift X] [--aa-weight W] [--comp-bias] [--comp-bias-scale X]\n"
      <<"    [--gap-open X] [--gap-extend X] [--csls 0.0] [--gpu D] [--batch-q B]\n"
      <<"    [--low-host-ram] [--timing-json PATH] [--out-tsv PATH|none]\n"
      <<"    Default score: sw*sqrt(TM_ms*lrLDDT). --legacy (alias --rescore3d-legacy): GPU TM-align search\n"
      <<"    (2-pass, or 1-pass with --tm-fast1) + all-pair lDDT, as in paper v1; needs a\n"
      <<"    -DZEROP_WITH_TMALIGN=ON build.\n";
}

static bool parse_rescore3d_options(int argc,char**argv,RescoreModeOptions& o,int& rc){
    if(argc<6){print_rescore3d_usage(std::cerr);rc=1;return false;}
    o.q_input=argv[2];o.t_prefix=argv[3];o.in_prefix=argv[4];o.out_prefix=argv[5];
    for(int a=6;a<argc;a++){
        std::string arg=argv[a];
        auto nf=[&](float& dst,const char* nm)->bool{if(a+1>=argc){std::cerr<<"ERROR: missing value for "<<nm<<"\n";rc=1;return false;}std::string v=argv[++a];if(!parse_float_strict(v,dst)){std::cerr<<"ERROR: invalid "<<nm<<" '"<<v<<"'\n";rc=1;return false;}return true;};
        auto ni=[&](int& dst,const char* nm)->bool{if(a+1>=argc){std::cerr<<"ERROR: missing value for "<<nm<<"\n";rc=1;return false;}std::string v=argv[++a];if(!parse_int_strict(v,dst)){std::cerr<<"ERROR: invalid "<<nm<<" '"<<v<<"'\n";rc=1;return false;}return true;};
        if(arg=="--top-k"){if(!ni(o.top_k,"--top-k"))return false;}
        else if(arg=="--max-out"){if(!ni(o.max_out,"--max-out"))return false;}
        else if(arg=="--tm-fast1")o.tm_fast1=true;
        else if(arg=="--legacy"||arg=="--rescore3d-legacy")o.rescore3d_legacy=true;
        else if(arg=="--prec"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --prec\n";rc=1;return false;}o.prec=argv[++a];}
        else if(arg=="--cos-scale"){if(!nf(o.cos_scale,"--cos-scale"))return false;}
        else if(arg=="--cos-shift"){if(!nf(o.cos_shift,"--cos-shift"))return false;}
        else if(arg=="--aa-weight"){if(!nf(o.aa_weight,"--aa-weight"))return false;}
        else if(arg=="--comp-bias")o.comp_bias=true;
        else if(arg=="--comp-bias-scale"){if(!nf(o.comp_bias_scale,"--comp-bias-scale"))return false;}
        else if(arg=="--gap-open"){if(!nf(o.gap_open,"--gap-open"))return false;}
        else if(arg=="--gap-extend"){if(!nf(o.gap_extend,"--gap-extend"))return false;}
        else if(arg=="--csls"){if(!nf(o.csls,"--csls"))return false;}
        else if(arg=="--gpu"){if(!ni(o.gpu,"--gpu"))return false;}
        else if(arg=="--batch-q"){if(!ni(o.batch_q,"--batch-q"))return false;}
        else if(arg=="--low-host-ram")o.low_host_ram=true;
        else if(arg=="--timing-json"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --timing-json\n";rc=1;return false;}o.timing_json=argv[++a];}
        else if(arg=="--out-tsv"){if(a+1>=argc){std::cerr<<"ERROR: missing value for --out-tsv\n";rc=1;return false;}o.out_tsv=argv[++a];}
        else{std::cerr<<"Unknown rescore3d arg: "<<arg<<"\n";rc=1;return false;}
    }
    if(o.top_k<0){std::cerr<<"ERROR: --top-k must be >= 0\n";rc=1;return false;}
    if(o.max_out<0){std::cerr<<"ERROR: --max-out must be >= 0\n";rc=1;return false;}
    if(o.prec!="int8"&&o.prec!="fp32"){std::cerr<<"ERROR: --prec must be int8 or fp32\n";rc=1;return false;}
    if(!std::isfinite(o.csls)||o.csls!=0.0f){std::cerr<<"ERROR: csls = 0.0 strictly enforced (got "<<o.csls<<")\n";rc=1;return false;}
    if(!std::isfinite(o.cos_scale)||!std::isfinite(o.cos_shift)||!std::isfinite(o.aa_weight)||!std::isfinite(o.comp_bias_scale)||
       !std::isfinite(o.gap_open)||!std::isfinite(o.gap_extend)||o.gap_extend<=0.0f||o.gap_open<0.0f){
        std::cerr<<"ERROR: invalid finite scoring parameters\n";rc=1;return false;
    }
    if(o.batch_q<=0){std::cerr<<"ERROR: --batch-q must be positive\n";rc=1;return false;}
#ifndef ZEROP_WITH_TMALIGN
    if(o.rescore3d_legacy){std::cerr<<"ERROR: --rescore3d-legacy needs a build with -DZEROP_WITH_TMALIGN=ON (legacy TM-align search).\n       This MIT build supports only --rescore3d (TM_ms x lrLDDT).\n";rc=2;return false;}
#endif
    return true;
}

static std::string read_text_file(const std::string& path){
    std::ifstream f(path,std::ios::binary);
    if(!f.good())throw std::runtime_error("Cannot open "+path);
    std::ostringstream ss;ss<<f.rdbuf();
    return ss.str();
}
// Minimal manifest readers for the flat JSON the CSR writers emit. Keys are matched as
// "key" followed by optional whitespace and ':' (any JSON whitespace, so "stage1_only":true and
// "stage1_only" : true read the same); a match inside an escaped string value is skipped.
static size_t json_value_pos(const std::string& js,const std::string& key){
    const std::string pat="\""+key+"\"";
    auto ws=[](char c){return c==' '||c=='\t'||c=='\n'||c=='\r';};
    for(size_t p=js.find(pat);p!=std::string::npos;p=js.find(pat,p+1)){
        if(p>0&&js[p-1]=='\\')continue;
        size_t c=p+pat.size();
        while(c<js.size()&&ws(js[c]))c++;
        if(c>=js.size()||js[c]!=':')continue;
        c++;
        while(c<js.size()&&ws(js[c]))c++;
        return c;
    }
    return std::string::npos;
}
// Reads a scalar value: a string's contents (without quotes) or a bare literal/number.
static bool json_scalar(const std::string& js,const std::string& key,std::string& out){
    out.clear();
    size_t p=json_value_pos(js,key);
    if(p==std::string::npos||p>=js.size())return false;
    if(js[p]=='"'){
        size_t e=p+1;
        while(e<js.size()&&js[e]!='"'){if(js[e]=='\\')e++;e++;}
        if(e>=js.size())return false;
        out=js.substr(p+1,e-p-1);
        return true;
    }
    size_t e=p;
    while(e<js.size()&&js[e]!=','&&js[e]!='}'&&js[e]!=']'&&js[e]!=' '&&js[e]!='\t'&&js[e]!='\n'&&js[e]!='\r')e++;
    out=js.substr(p,e-p);
    return !out.empty();
}
static bool json_is(const std::string& js,const std::string& key,const std::string& want){
    std::string v;return json_scalar(js,key,v)&&v==want;
}
static uint64_t json_u64(const std::string& js,const std::string& key,uint64_t fallback){
    size_t p=json_value_pos(js,key);
    if(p==std::string::npos||p>=js.size()||js[p]<'0'||js[p]>'9')return fallback;
    return std::strtoull(js.c_str()+p,nullptr,10);
}

struct InputEdgeStream {
    FILE* fp=nullptr;
    bool pipe=false;
    std::string path;
    InputEdgeStream()=default;
    InputEdgeStream(const InputEdgeStream&)=delete;
    InputEdgeStream& operator=(const InputEdgeStream&)=delete;
    ~InputEdgeStream(){close();}
    static std::string shell_quote(const std::string& x){
        std::string out="'";
        for(char c:x){if(c=='\'')out+="'\\''";else out.push_back(c);}
        out+="'";
        return out;
    }
    void open(const std::string& raw_path){
        path=raw_path;
        if(::access(raw_path.c_str(),R_OK)==0){
            fp=fopen(raw_path.c_str(),"rb");
            pipe=false;
        }else{
            std::string z=raw_path+".zst";
            if(::access(z.c_str(),R_OK)==0){
                std::string cmd="zstd -dc -- "+shell_quote(z);
                fp=popen(cmd.c_str(),"r");
                pipe=true;
                path=z;
            }
        }
        if(!fp)throw std::runtime_error("Cannot open "+raw_path+" or "+raw_path+".zst");
    }
    void read_exact(void* dst,size_t bytes,const char* what){
        if(bytes&&fread(dst,1,bytes,fp)!=bytes)throw std::runtime_error(std::string("truncated input stream for ")+what);
    }
    void skip_exact(size_t bytes,const char* what){
        char buf[1<<16];
        while(bytes){
            size_t n=std::min(bytes,sizeof(buf));
            read_exact(buf,n,what);
            bytes-=n;
        }
    }
    int close(){
        if(!fp)return 0;
        FILE* x=fp;fp=nullptr;
        return pipe?pclose(x):fclose(x);
    }
};

struct Csr3DWriter {
    std::string prefix;
    FILE *fq=nullptr,*fo=nullptr,*ft=nullptr,*fs=nullptr,*fl=nullptr,*fm=nullptr;
    std::vector<char> bq,bo,bt,bs,bl,bm;
    std::vector<uint32_t> tid_tmp;
    std::vector<float> xtmp,ltmp,mtmp;
    uint64_t n_queries=0,total_edges=0;
    Csr3DWriter()=default;
    Csr3DWriter(const Csr3DWriter&)=delete;
    Csr3DWriter& operator=(const Csr3DWriter&)=delete;
    ~Csr3DWriter(){if(fq)fclose(fq);if(fo)fclose(fo);if(ft)fclose(ft);if(fs)fclose(fs);if(fl)fclose(fl);if(fm)fclose(fm);}
    static void unlink_tmps(const std::string& p){
        const char* ext[]={".qids.u32",".offsets.u64",".tids.u32",".scores3d.f32",".lddt.f32",".tm.f32",".csr3d.json"};
        for(const char* e:ext)(void)::unlink((p+e+".tmp").c_str());
    }
    FILE* open_one(const std::string& final_path,std::vector<char>& buf,size_t bufsz){
        FILE* f=fopen((final_path+".tmp").c_str(),"wb");
        if(!f)throw std::runtime_error("Cannot write "+final_path+".tmp");
        buf.resize(bufsz);setvbuf(f,buf.data(),_IOFBF,buf.size());
        return f;
    }
    void open(const std::string& p){
        prefix=p;
        unlink_tmps(p);
        fq=open_one(p+".qids.u32",bq,1<<20);
        fo=open_one(p+".offsets.u64",bo,1<<20);
        ft=open_one(p+".tids.u32",bt,4<<20);
        fs=open_one(p+".scores3d.f32",bs,4<<20);
        fl=open_one(p+".lddt.f32",bl,4<<20);
        fm=open_one(p+".tm.f32",bm,4<<20);
        uint64_t zero=0;
        if(fwrite(&zero,sizeof(uint64_t),1,fo)!=1)throw std::runtime_error("short write on offsets.u64");
    }
    void write_query(uint32_t qid,const std::vector<HitLite>& hits){
        size_t ne=hits.size();
        tid_tmp.resize(ne);xtmp.resize(ne);ltmp.resize(ne);mtmp.resize(ne);
        for(size_t i=0;i<ne;i++){tid_tmp[i]=hits[i].tid;xtmp[i]=hits[i].score;ltmp[i]=hits[i].lddt;mtmp[i]=hits[i].tm;}
        if(fwrite(&qid,sizeof(uint32_t),1,fq)!=1)throw std::runtime_error("short write on qids.u32");
        if(ne){
            if(fwrite(tid_tmp.data(),sizeof(uint32_t),ne,ft)!=ne)throw std::runtime_error("short write on tids.u32");
            if(fwrite(xtmp.data(),sizeof(float),ne,fs)!=ne)throw std::runtime_error("short write on scores3d.f32");
            if(fwrite(ltmp.data(),sizeof(float),ne,fl)!=ne)throw std::runtime_error("short write on lddt.f32");
            if(fwrite(mtmp.data(),sizeof(float),ne,fm)!=ne)throw std::runtime_error("short write on tm.f32");
        }
        total_edges+=ne;n_queries++;
        if(fwrite(&total_edges,sizeof(uint64_t),1,fo)!=1)throw std::runtime_error("short write on offsets.u64");
    }
    static void close_one(FILE*& f,const char* nm){
        FILE* x=f;f=nullptr;
        if(!x)return;
        if(fflush(x)!=0){fclose(x);throw std::runtime_error(std::string("fflush failed on ")+nm);}
        if(::fdatasync(fileno(x))!=0){fclose(x);throw std::runtime_error(std::string("fdatasync failed on ")+nm);}
        if(fclose(x)!=0)throw std::runtime_error(std::string("failed to close ")+nm);
    }
    static void publish_one(const std::string& final_path){
        std::string tmp=final_path+".tmp";
        if(::rename(tmp.c_str(),final_path.c_str())!=0)throw std::runtime_error("failed to atomically publish "+final_path);
    }
    void close_and_write_meta(const RescoreModeOptions& opt,uint32_t n_targets){
        close_one(fq,"qids.u32");close_one(fo,"offsets.u64");close_one(ft,"tids.u32");
        close_one(fs,"scores3d.f32");close_one(fl,"lddt.f32");close_one(fm,"tm.f32");
        (void)::unlink((prefix+".csr3d.json").c_str());
        publish_one(prefix+".qids.u32");publish_one(prefix+".offsets.u64");publish_one(prefix+".tids.u32");
        publish_one(prefix+".scores3d.f32");publish_one(prefix+".lddt.f32");publish_one(prefix+".tm.f32");
        std::string tmp=prefix+".csr3d.json.tmp",fin=prefix+".csr3d.json";
        std::ostringstream mf;
        mf<<std::setprecision(9)
          <<"{\n  \"format\": \"0p_csr3d_f32_v1\",\n  \"complete\": true,\n  \"endian\": \"little\",\n"
          <<"  \"dtypes\": {\"qids\": \"uint32\", \"offsets\": \"uint64\", \"tids\": \"uint32\", \"scores3d\": \"float32\", \"lddt\": \"float32\", \"tm\": \"float32\"},\n"
          <<"  \"n_queries\": "<<n_queries<<",\n  \"total_edges\": "<<total_edges<<",\n  \"n_targets\": "<<n_targets<<",\n"
          <<"  \"input_csr\": \""<<json_escape(opt.in_prefix)+"\",\n  \"q_input\": \""<<json_escape(opt.q_input)+"\",\n  \"t_prefix\": \""<<json_escape(opt.t_prefix)+"\",\n"
          <<"  \"top_k\": "<<opt.top_k<<",\n  \"max_out\": "<<opt.max_out<<",\n  \"tm_fast1\": "<<(opt.tm_fast1?"true":"false")<<",\n"
          <<"  \"rescore3d_mode\": \""<<(opt.rescore3d_legacy?"legacy_tmalign_lddt":"mit_tm_ms_lrlddt")<<"\",\n"
          <<"  \"prec\": \""<<opt.prec<<"\",\n  \"csls\": 0.0,\n"
          <<"  \"cos_scale\": "<<opt.cos_scale<<",\n  \"cos_shift\": "<<opt.cos_shift<<",\n  \"aa_weight\": "<<opt.aa_weight<<",\n"
          <<"  \"comp_bias\": "<<(opt.comp_bias?"true":"false")<<",\n  \"comp_bias_scale\": "<<opt.comp_bias_scale<<",\n"
          <<"  \"gap_open\": "<<opt.gap_open<<",\n  \"gap_extend\": "<<opt.gap_extend<<",\n"
          <<"  \"files\": {\n"
          <<"    \"qids.u32\": "<<(n_queries*sizeof(uint32_t))<<",\n"
          <<"    \"offsets.u64\": "<<((n_queries+1u)*sizeof(uint64_t))<<",\n"
          <<"    \"tids.u32\": "<<(total_edges*sizeof(uint32_t))<<",\n"
          <<"    \"scores3d.f32\": "<<(total_edges*sizeof(float))<<",\n"
          <<"    \"lddt.f32\": "<<(total_edges*sizeof(float))<<",\n"
          <<"    \"tm.f32\": "<<(total_edges*sizeof(float))<<"\n"
          <<"  }\n}\n";
        std::string payload=mf.str();
        FILE* jf=fopen(tmp.c_str(),"wb");
        if(!jf)throw std::runtime_error("Cannot write "+tmp);
        if(fwrite(payload.data(),1,payload.size(),jf)!=payload.size()||fflush(jf)!=0||::fdatasync(fileno(jf))!=0||fclose(jf)!=0)
            throw std::runtime_error("failed to write/sync "+tmp);
        if(::rename(tmp.c_str(),fin.c_str())!=0)throw std::runtime_error("failed to atomically publish "+fin);
    }
};

static std::string rescore3d_input_mismatch(const std::string& js,const RescoreModeOptions& o){
    std::string v;
    std::ostringstream why;
    auto num=[&](const char* key,float want)->bool{
        if(!json_scalar(js,key,v)){why<<key<<" (missing)";return false;}
        char* end=nullptr;double d=std::strtod(v.c_str(),&end);
        if(end==v.c_str()||!std::isfinite(d)||(float)d!=want){
            why<<std::setprecision(9)<<key<<" (input "<<v<<", rescore3d "<<want<<")";return false;
        }
        return true;
    };
    // FP32 and int8 tracebacks differ, so the input must have been scored at this run's precision.
    if(!json_scalar(js,"prec",v)||v!=o.prec){why<<"prec (input "<<(v.empty()?"missing":v)<<", rescore3d "<<o.prec<<")";return why.str();}
    if(!num("csls",0.0f)||!num("cos_scale",o.cos_scale)||!num("cos_shift",o.cos_shift)||!num("aa_weight",o.aa_weight)||
       !num("gap_open",o.gap_open)||!num("gap_extend",o.gap_extend))return why.str();
    const bool have_cb=json_is(js,"comp_bias","true");
    if(have_cb!=o.comp_bias){why<<"comp_bias (input "<<(have_cb?"true":"false")<<", rescore3d "<<(o.comp_bias?"true":"false")<<")";return why.str();}
    if(o.comp_bias&&!num("comp_bias_scale",o.comp_bias_scale))return why.str();
    return {};
}

static int run_rescore3d_mode(int argc,char**argv){
    auto t0=std::chrono::steady_clock::now();
    RescoreModeOptions opt;int prc=0;
    if(!parse_rescore3d_options(argc,argv,opt,prc))return prc;
    try{
        {
            OutputPathGuard guard;
            guard.protect_csr(opt.in_prefix,"in_csr_prefix");
            guard.protect_db(opt.q_input,"query DB",true);
            guard.protect_db(opt.t_prefix,"target DB",true);
            guard.check_csr(opt.out_prefix,"out_prefix");
            guard.check_optional(opt.out_tsv,"--out-tsv");
            guard.check_optional(opt.timing_json,"--timing-json");
        }
        if(opt.prec=="int8"){
            double sw_scale_d=16.0/(double)opt.gap_extend;
            double gs=std::round((double)opt.gap_open*sw_scale_d);
            if(!std::isfinite(gs)||gs<0.0||gs>3980.0)throw std::runtime_error("scaled gap_open exceeds int16 Farrar range (use --prec fp32)");
            double max_bias=opt.comp_bias?(2.0*std::fabs((double)opt.comp_bias_scale)*(5.3*(double)opt.aa_weight)+2.0):0.0;
            double max_cell_scaled=(1.05*std::fabs((double)opt.cos_scale)+std::fabs((double)opt.cos_shift)+11.0*(double)opt.aa_weight+max_bias)*sw_scale_d;
            if(!std::isfinite(max_cell_scaled)||max_cell_scaled>32700.0)throw std::runtime_error("scaled per-cell score exceeds int16 range (use --prec fp32)");
        }
        std::string manifest=read_text_file(opt.in_prefix+".csr.json");
        if(!json_is(manifest,"format","0p_csr_f32_v1"))throw std::runtime_error("input manifest is not 0p_csr_f32_v1");
        if(!json_is(manifest,"complete","true"))throw std::runtime_error("input CSR manifest is incomplete");
        if(!json_is(manifest,"endian","little"))throw std::runtime_error("input CSR endian is not little");
        if(!json_is(manifest,"rev","true"))throw std::runtime_error("input CSR manifest must have rev=true for --rescore3d");
        if(json_is(manifest,"conf_weight","true")&&
           !json_is(manifest,"conf_weight_scope","stage1"))
            throw std::runtime_error("GPU rescore3d does not support confidence-weighted Stage-2 CSR scores");
        if(json_is(manifest,"stage1_only","true"))
            throw std::runtime_error("input CSR is stage1_only: it holds Stage-1 prefilter scores, not Stage-2 SW scores. "
                                     "Run score-csr (or search without --stage1-only) first");
        {
            // rescore3d multiplies the input SW score by the 3D factor of a traceback it recomputes
            // with this run's parameters. Both must use the same Stage-2 scoring parameters.
            const std::string bad=rescore3d_input_mismatch(manifest,opt);
            if(!bad.empty())
                throw std::runtime_error("input CSR Stage-2 scoring parameters differ from the rescore3d traceback settings: "+bad+
                                         ". Pass the same --cos-scale/--cos-shift/--aa-weight/--gap-open/--gap-extend/--comp-bias flags.");
        }
        const bool input_sorted=json_u64(manifest,"sort_hits",1)!=0;
        MmapDB qdb,tdb;
        if(!qdb.open(opt.q_input,false,true))return 1;
        if(!tdb.open(opt.t_prefix,false,true))return 1;
        if(qdb.hdr->dim!=tdb.hdr->dim)throw std::runtime_error("query/target feature dimensions differ");
        if(qdb.hdr->max_L>65535u||tdb.hdr->max_L>65535u)throw std::runtime_error("max_L exceeds 16-bit path index limit (65535)");
        {
            // When the input records the DB contents its SW scores came from, they must be these DBs
            // (the input is unweighted: weighted Stage-2 CSRs are rejected above).
            std::string want,q_identity;
            if(json_scalar(manifest,"query_db_identity",want)){
                q_identity=csr_db_identity(qdb,false);
                if(want!=q_identity)throw std::runtime_error("input CSR query_db_identity (input "+want+", query DB "+q_identity+
                                                             ") does not match the query DB; rescore3d needs the DBs the SW scores were computed from");
            }
            if(json_scalar(manifest,"target_db_identity",want)){
                const std::string got=(!q_identity.empty()&&opt.q_input==opt.t_prefix)?q_identity:csr_db_identity(tdb,false);
                if(want!=got)throw std::runtime_error("input CSR target_db_identity (input "+want+", target DB "+got+
                                                      ") does not match the target DB; rescore3d needs the DBs the SW scores were computed from");
            }
        }
        MmapFile fqids,foff;
        if(!fqids.open_map(opt.in_prefix+".qids.u32"))return 1;
        if(!foff.open_map(opt.in_prefix+".offsets.u64"))return 1;
        if(fqids.size%sizeof(uint32_t)||foff.size%sizeof(uint64_t)||foff.size<sizeof(uint64_t))throw std::runtime_error("corrupt CSR qids/offsets file sizes");
        size_t nq=fqids.size/sizeof(uint32_t);
        if(foff.size!=(nq+1u)*sizeof(uint64_t))throw std::runtime_error("CSR offsets length does not equal n_queries+1");
        uint64_t manifest_nq=json_u64(manifest,"n_queries",nq);
        if(manifest_nq!=nq)throw std::runtime_error("CSR manifest n_queries does not match qids.u32");
        std::vector<uint32_t> row_qid(nq);
        std::vector<uint64_t> row_off(nq+1u);
        if(nq)std::memcpy(row_qid.data(),fqids.data,nq*sizeof(uint32_t));
        std::memcpy(row_off.data(),foff.data,(nq+1u)*sizeof(uint64_t));
        if(row_off[0]!=0)throw std::runtime_error("CSR offsets[0] must be 0");
        uint64_t manifest_edges=json_u64(manifest,"total_edges",row_off.back());
        if(row_off.back()!=manifest_edges)throw std::runtime_error("CSR offsets.back() does not match manifest total_edges");
        for(size_t i=0;i<nq;i++){
            if(row_qid[i]>=qdb.hdr->n_doms)throw std::runtime_error("CSR qid out of query DB range");
            if(row_off[i]>row_off[i+1])throw std::runtime_error("CSR offsets are not monotonic");
        }
        InputEdgeStream tids_in,scores_in;
        tids_in.open(opt.in_prefix+".tids.u32");
        scores_in.open(opt.in_prefix+".scores.f32");
        int b62_to_fs[21];for(int i=0;i<20;i++){char c=B62_ORDER[i];int f=20;for(int j=0;j<20;j++)if(FS_ORDER[j]==c){f=j;break;}b62_to_fs[i]=f;}b62_to_fs[20]=20;
        short subM[21][21];double pBack[21];build_stock_submat((double)opt.aa_weight,subM,pBack);
        std::vector<float> aa_pair(21*21,0.0f);for(int a=0;a<20;a++)for(int b=0;b<20;b++)aa_pair[(size_t)a*21+b]=opt.aa_weight*B62[a][b];
        CUDA_CHECK(cudaSetDevice(opt.gpu));
        cudaDeviceProp prop{};CUDA_CHECK(cudaGetDeviceProperties(&prop,opt.gpu));
        size_t free_b=0,total_b=0;CUDA_CHECK(cudaMemGetInfo(&free_b,&total_b));
        MemTracker mem;
        const float sw_scale=16.0f/opt.gap_extend;
        const int go_i16=(int)(int16_t)std::lrintf(opt.gap_open*sw_scale),ge_i16=(int)(int16_t)std::lrintf(opt.gap_extend*sw_scale);
        int max_blocks_per_sm=0;
        if(opt.prec=="int8")CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,sw_i16_kernel<false>,WARPS_PER_CTA*32,0));
        else CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,sw_f32_kernel<false>,WARPS_PER_CTA*32,0));
        const int grid_ctas=std::min(2048,std::max(1,prop.multiProcessorCount)*std::max(1,max_blocks_per_sm)),nwarps=grid_ctas*WARPS_PER_CTA;
        const int frontier_stride=(int)tdb.hdr->max_L+1;
        const uint64_t frontier_bytes=(uint64_t)nwarps*(uint64_t)frontier_stride*4u*sizeof(float);
        int batch_cap=std::min<int>(opt.batch_q,std::max<size_t>(nq,1u));
        uint64_t max_qres=0;
        for(size_t q0=0;q0<nq;q0+=(size_t)batch_cap){
            uint64_t sum=0;
            for(size_t z=q0;z<std::min(nq,q0+(size_t)batch_cap);z++)sum+=qdb.doms[row_qid[z]].L;
            max_qres=std::max(max_qres,sum);
        }
        const uint64_t packed_bytes=(uint64_t)tdb.hdr->total_res*sizeof(PackedResidue);
        const uint64_t ca_bytes=(uint64_t)tdb.hdr->total_res*3u*sizeof(float);
        const uint64_t target_bytes=packed_bytes+ca_bytes;
        const uint64_t bytes_per_res=(uint64_t)sizeof(PackedResidue)+3u*sizeof(float);
        uint64_t slice_cap_res=std::min<uint64_t>(1u<<20,std::max<uint64_t>(1,tdb.hdr->total_res));
        uint64_t max_len=std::max(qdb.hdr->max_L,tdb.hdr->max_L);
        uint64_t tm_stride=((max_len*9u*4u)+15u)&~15ull;
        uint64_t fixed_est=frontier_bytes+max_qres*(sizeof(PackedResidue)+sizeof(QProf)+6u*sizeof(float))+aa_pair.size()*sizeof(float)+GpuPackStaging::device_bytes(slice_cap_res,(int)tdb.hdr->dim,false,&tdb)+(uint64_t)nwarps*tm_stride;
        const uint64_t headroom=512ull<<20;
        bool resident=!tdb.compact_features&&(fixed_est+target_bytes+headroom<=free_b);
        uint64_t longest_bytes=(uint64_t)tdb.hdr->max_L*bytes_per_res;
        uint64_t block_budget=std::min<uint64_t>(256ull<<20,std::max<uint64_t>(longest_bytes,free_b/8u));
        if(target_bytes)block_budget=std::min(block_budget,target_bytes);
        if(!resident){
            if(fixed_est+headroom>=free_b)throw std::runtime_error("insufficient VRAM for fixed rescore3d allocations");
            block_budget=std::min(block_budget,free_b-fixed_est-headroom);
        }
        if(block_budget<longest_bytes)throw std::runtime_error("target block budget cannot hold longest target");
        uint64_t chunk_cap_res=std::max<uint64_t>(1,block_budget/bytes_per_res);
        if(chunk_cap_res<(uint64_t)tdb.hdr->max_L)throw std::runtime_error("target block budget cannot hold longest target");
        slice_cap_res=std::min(slice_cap_res,resident?std::max<uint64_t>(1,tdb.hdr->total_res):chunk_cap_res);
        DevBuf d_tpack(&mem),d_tca(&mem),d_aapair(&mem),d_frontier(&mem),d_qpack(&mem),d_qprof(&mem),d_qca(&mem),d_qnorm(&mem),d_qlr(&mem);
        d_tpack.reset((size_t)std::max<uint64_t>(resident?packed_bytes:chunk_cap_res*sizeof(PackedResidue),1));
        d_tca.reset((size_t)std::max<uint64_t>(resident?ca_bytes:chunk_cap_res*3u*sizeof(float),1));
        d_aapair.reset(aa_pair.size()*sizeof(float));memcpy_h2d(d_aapair.p,aa_pair.data(),aa_pair.size()*sizeof(float),&mem);
        d_frontier.reset((size_t)frontier_bytes);
        d_qpack.reset((size_t)std::max<uint64_t>(max_qres*sizeof(PackedResidue),1));
        d_qprof.reset((size_t)std::max<uint64_t>(max_qres*sizeof(QProf),1));
        d_qca.reset((size_t)std::max<uint64_t>(max_qres*3u*sizeof(float),1));
        d_qnorm.reset((size_t)std::max<uint64_t>(max_qres*sizeof(float),1));
        d_qlr.reset((size_t)std::max<uint64_t>(2u*max_qres*sizeof(float),1));
        GpuPackStaging packst;packst.init(&mem,slice_cap_res,(int)tdb.hdr->dim,false,&tdb);
        if(resident&&tdb.hdr->total_res){
            upload_pack_range(tdb,0,tdb.hdr->total_res,packst,d_tpack.as<PackedResidue>(),&mem,opt.low_host_ram);
            upload_ca_resident(tdb,d_tca.p,(size_t)ca_bytes,&mem,opt.low_host_ram);
        }
        Rescore3DWorkspace r3ws;r3ws.init(&mem,(int)max_len,nwarps);
        CaStream cast;cast.init(tdb,chunk_cap_res,resident);
        Rescore3DContext r3ctx;
        r3ctx.tdb=&tdb;r3ctx.qpack=d_qpack.as<PackedResidue>();r3ctx.qprof=d_qprof.as<QProf>();
        r3ctx.qca=d_qca.as<float>();r3ctx.qnorm=d_qnorm.as<float>();r3ctx.qlr=d_qlr.as<float>();r3ctx.tpack=d_tpack.as<PackedResidue>();r3ctx.tca=d_tca.as<float>();
        r3ctx.resident=resident;r3ctx.chunk_cap_res=chunk_cap_res;r3ctx.packst=&packst;r3ctx.cast=&cast;
        r3ctx.aa_pair=d_aapair.as<float>();r3ctx.frontier=d_frontier.p;r3ctx.frontier_stride=frontier_stride;
        r3ctx.int8_prec=(opt.prec=="int8");r3ctx.tm_fast1=opt.tm_fast1;r3ctx.legacy=opt.rescore3d_legacy;
        r3ctx.go_i16=go_i16;r3ctx.ge_i16=ge_i16;r3ctx.sw_scale=sw_scale;r3ctx.cos_shift=opt.cos_shift;
        r3ctx.gap_open=opt.gap_open;r3ctx.gap_extend=opt.gap_extend;r3ctx.cos_scale=opt.cos_scale;
        r3ctx.grid_ctas=grid_ctas;r3ctx.mem=&mem;r3ctx.ws=&r3ws;r3ctx.low_host_ram=opt.low_host_ram;
        OutputWriter tsv;
        bool write_tsv=!(opt.out_tsv.empty()||opt.out_tsv=="none"||opt.out_tsv=="/dev/null");
        if(write_tsv)tsv.open(opt.out_tsv);
        Csr3DWriter outwr;outwr.open(opt.out_prefix);
        uint64_t pairs3d=0,total_input_edges=row_off.back(),total_output_edges=0;
        double stage3_s=0.0;
        auto cmp=[](const HitLite&a,const HitLite&b){return(a.score!=b.score)?(a.score>b.score):(a.tid<b.tid);};
        for(size_t qb=0;qb<nq;qb+=(size_t)batch_cap){
            size_t b=std::min(nq-qb,(size_t)batch_cap);
            std::vector<uint32_t> qids;
            std::vector<std::vector<HitLite>> groups(b);
            for(size_t z=0;z<b;z++){
                size_t row=qb+z;
                uint32_t qid=row_qid[row];
                qids.push_back(qid);
                uint64_t len=row_off[row+1]-row_off[row];
                uint64_t take=(opt.top_k==0)?len:std::min<uint64_t>((uint64_t)opt.top_k,len);
                if(input_sorted||take==len){
                    std::vector<uint32_t> tv((size_t)take);
                    std::vector<float> sv((size_t)take);
                    if(take){
                        tids_in.read_exact(tv.data(),(size_t)take*sizeof(uint32_t),"tids.u32");
                        scores_in.read_exact(sv.data(),(size_t)take*sizeof(float),"scores.f32");
                    }
                    uint64_t skip=len-take;
                    if(skip){
                        tids_in.skip_exact((size_t)skip*sizeof(uint32_t),"tids.u32");
                        scores_in.skip_exact((size_t)skip*sizeof(float),"scores.f32");
                    }
                    groups[z].reserve((size_t)take);
                    for(size_t k=0;k<(size_t)take;k++)if(tv[k]<tdb.hdr->n_doms)groups[z].push_back(HitLite{tv[k],std::isfinite(sv[k])?sv[k]:0.0f,0.0f,0.0f});
                }else{
                    std::vector<uint32_t> tv((size_t)len);
                    std::vector<float> sv((size_t)len);
                    if(len){
                        tids_in.read_exact(tv.data(),(size_t)len*sizeof(uint32_t),"tids.u32");
                        scores_in.read_exact(sv.data(),(size_t)len*sizeof(float),"scores.f32");
                    }
                    groups[z].reserve((size_t)len);
                    for(size_t k=0;k<(size_t)len;k++)if(tv[k]<tdb.hdr->n_doms)groups[z].push_back(HitLite{tv[k],std::isfinite(sv[k])?sv[k]:0.0f,0.0f,0.0f});
                    if(take<groups[z].size()){
                        std::nth_element(groups[z].begin(),groups[z].begin()+(ptrdiff_t)take,groups[z].end(),cmp);
                        groups[z].resize((size_t)take);
                    }
                    std::sort(groups[z].begin(),groups[z].end(),cmp);
                }
            }
            std::vector<PackedResidue> qph;std::vector<QProf> qpr;std::vector<uint64_t> qoff;std::vector<int> qlens;
            build_query_batch(qdb,qids,0,b,opt.cos_scale,sw_scale,opt.comp_bias,false,subM,pBack,opt.comp_bias_scale,b62_to_fs,qph,qpr,qoff,qlens);
            if(!qph.empty())memcpy_h2d(d_qpack.p,qph.data(),qph.size()*sizeof(PackedResidue),&mem);
            if(!qpr.empty())memcpy_h2d(d_qprof.p,qpr.data(),qpr.size()*sizeof(QProf),&mem);
            std::vector<float> qca_host,qnorm_host,qlr_host;
            build_query_ca_batch(qdb,qids,0,b,qoff,qca_host,qnorm_host,qlr_host);
            if(!qca_host.empty())memcpy_h2d(d_qca.p,qca_host.data(),qca_host.size()*sizeof(float),&mem);
            if(!qnorm_host.empty())memcpy_h2d(d_qnorm.p,qnorm_host.data(),qnorm_host.size()*sizeof(float),&mem);
            if(!qlr_host.empty())memcpy_h2d(d_qlr.p,qlr_host.data(),qlr_host.size()*sizeof(float),&mem);
            auto r0=std::chrono::steady_clock::now();
            rescore3d_hit_batch(groups,qoff,qlens,tdb,r3ctx,pairs3d);
            auto r1=std::chrono::steady_clock::now();
            stage3_s+=std::chrono::duration<double>(r1-r0).count();
            for(size_t z=0;z<b;z++){
                std::vector<HitLite>& hv=groups[z];
                std::sort(hv.begin(),hv.end(),cmp);
                if(opt.max_out>0&&hv.size()>(size_t)opt.max_out)hv.resize((size_t)opt.max_out);
                total_output_edges+=hv.size();
                outwr.write_query(qids[z],hv);
                if(write_tsv)tsv.write(format_hit_group_tsv(qdb,qids[z],tdb,hv,true));
            }
        }
        int ct=tids_in.close();
        int cs=scores_in.close();
        if(ct!=0||cs!=0)throw std::runtime_error("zstd decoder failed while reading input CSR");
        tsv.close();
        outwr.close_and_write_meta(opt,tdb.hdr->n_doms);
        if(!opt.timing_json.empty()){
            auto t1=std::chrono::steady_clock::now();
            std::ofstream jf(opt.timing_json);
            if(!jf){std::cerr<<"ERROR: cannot open timing json '"<<opt.timing_json<<"'\n";return 1;}
            jf<<std::setprecision(9)
              <<"{\n  \"mode\": \"gpu_rescore3d\",\n  \"n_queries\": "<<nq<<",\n  \"input_edges\": "<<total_input_edges<<",\n"
              <<"  \"output_edges\": "<<total_output_edges<<",\n  \"pairs3d\": "<<pairs3d<<",\n  \"stage3_s\": "<<stage3_s<<",\n"
              <<"  \"total_s\": "<<std::chrono::duration<double>(t1-t0).count()<<",\n  \"gpu_name\": \""<<prop.name<<"\",\n"
              <<"  \"residency_mode\": \""<<(resident?"resident":"streaming")<<"\",\n  \"top_k\": "<<opt.top_k<<",\n  \"max_out\": "<<opt.max_out<<",\n"
              <<"  \"tm_fast1\": "<<(opt.tm_fast1?"true":"false")<<",\n  \"prec\": \""<<opt.prec<<"\",\n  \"csls\": 0.0,\n"
              <<"  \"rescore3d_mode\": \""<<(opt.rescore3d_legacy?"legacy_tmalign_lddt":"mit_tm_ms_lrlddt")<<"\",\n"
              <<"  \"peak_device_bytes\": "<<mem.peak<<",\n  \"h2d_bytes\": "<<mem.h2d<<"\n}\n";
            jf.flush();
            if(!jf){std::cerr<<"ERROR: failed writing timing json '"<<opt.timing_json<<"'\n";return 1;}
        }
        return 0;
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
}

// All state of one search run. `search` builds it once and runs one query
// set. `serve` builds the target side once, then runs many query sets through
// the same members (same planner, kernels, emit and timing code).
struct SearchEngine {
    using Clock=std::chrono::steady_clock;
    Options opt;
    Clock::time_point t_cli_start{},t_mmap_done{},index_open_start{};
    bool serve=false,diag_mode=false,dense_stage1_free=false,need_tier0=false,need_residues=true,load_diag_index=false;
    MmapDB tdb,qdb_sep;
    const MmapDB* qdbp=nullptr;
    bool q_is_db=false,distinct_qdb=false;
    int b62_to_fs[21]={};short subM[21][21]={};double pBack[21]={};
    std::vector<float> aa_pair;
    std::vector<uint32_t> qids;std::vector<int> self_tids,diag_self_tids;
    // Serve start-up plans VRAM for Q_cnt synthetic queries of this length.
    uint32_t synth_qlen=0;
    int Q_cnt=0,D=0,D0=0;
    float sw_scale=1.0f,inv_sw_scale=1.0f;int go_i16=0,ge_i16=0;
    cublasHandle_t blas=nullptr;
    cudaDeviceProp prop{};
    size_t free_b=0,total_b=0;
    MemTracker mem;
    DiagIndexMapping mapped_index;
    uint64_t diag_index_file_bytes=0;
    double diag_index_open_s=0.0,diag_first_tile_s=0.0;
    int batch_cap=1,max_tile_domains=1,Ksel=0;
    uint64_t tier0_bytes=0,diag_empirical_windows=0;
    std::vector<uint32_t> diag_null_ids;
    bool need_target_pack=false,need_pack_staging=false;
    uint64_t packed_bytes=0,ca_bytes=0,target_res_bytes=0,target_bytes_per_res=0;
    DiagTargetTile full_target,tile_capacity;
    uint32_t qmaxL=0,tmaxL=0;
    int resolved_kernel=1,max_blocks_per_sm=0,grid_ctas=1,nwarps=1,frontier_stride=1;
    uint64_t frontier_bytes=0,max_qres=0,max_qwindows=0,diag_ws_bytes=0,tm_scratch_bytes=0;
    uint64_t slice_cap_res=1,raw_slice_dev_bytes=0;
    static constexpr uint64_t headroom=512ull<<20;
    static constexpr uint64_t max_tile_product=(uint64_t)std::numeric_limits<int>::max()/2u;
    DiagScoreWorkspace diag_ws;
    uint64_t chunk_cap_res=1,block_budget=0,tier0_alloc_bytes=0;
    bool resident=false,tier0_resident=false,diag_index_resident=false;
    std::vector<DiagTargetTile> diag_stage1_tiles;
    DevBuf d_tier0{&mem},d_tpack{&mem},d_tlen{&mem},d_aapair{&mem},d_frontier{&mem},
           d_qpack{&mem},d_qprof{&mem},d_qca{&mem},d_qnorm{&mem},d_qlr{&mem},d_tca{&mem};
    GpuPackStaging packst;
    DiagRuntimeState diagrt;
    DiagWindowMatrix diag_target_index,tile_index;
    std::vector<DiagDeviceGroups> resident_target_groups;
    std::vector<DiagHostGroups> streaming_target_groups;
    DiagDeviceGroups tile_groups,query_groups,longq_groups;
    std::vector<uint32_t> hlens;
    double db_load_s=0.0,target_max_scale_norm=0.0;
    bool target_bound_valid=false;
    Stage1Selector selector;
    bool selector_ready=false;
    DevBuf norm_moments{&mem},norm_self{&mem};
    Stage2Workspace stage2ws;
    Rescore3DWorkspace r3ws;
    CaStream cast;
    Stage2Context s2ctx;
    Rescore3DContext r3ctx;
    bool write_tsv=false;
    OutputWriter outwr;
    BinaryCsrWriter binwr;
    std::vector<float> diag_dump_host;
    bool dump_diag_scores=false;
    uint32_t nstage1_tiles=0;
    double stage1_s=0,stage2_s=0,gemm_s=0,select_s=0,stage2_kernel_s=0,fp32_replay_s=0,write_s=0,stage3_s=0;
    uint64_t total_pairs=0,total_cells=0,replay_cells=0,fp32_fallbacks=0,total_emitted=0,gather_chunks=0,pairs3d=0;
    uint64_t v2_suspect_reruns=0,v2_kernel_batches=0,rev_pairs_evaluated=0,rev_pairs_pruned=0;
    // Serve only. Resident target groups depend on the query-side diag plan
    // (q_extent_cap, q_group_count, grouped_bins); keep a few plans cached.
    using GroupKey=std::array<int,3>;
    struct GroupSet { GroupKey key{}; std::vector<DiagDeviceGroups> groups; uint64_t last_use=0; };
    static constexpr size_t group_cache_max=4;
    GroupKey target_group_key{{-1,-1,-1}};
    std::vector<GroupSet> group_cache;
    uint64_t group_use_clock=0;
    int serve_tile_domains=0;
    MmapDB::ReopenInfo tdb_reopen;
    std::array<DiagFileStamp,8> tdb_startup_stamp{};  // file stamps when the GPU-resident data was built
    bool have_startup_stamp=false,detached=false;

    SearchEngine()=default;
    SearchEngine(const SearchEngine&)=delete;
    SearchEngine& operator=(const SearchEngine&)=delete;
    ~SearchEngine(){if(blas)cublasDestroy(blas);}

    static void grow(DevBuf& b,uint64_t need){if(b.bytes<need)b.reset((size_t)need);}
    const MmapDB& qdb() const {return *qdbp;}
    uint32_t query_len(size_t i) const {return synth_qlen?synth_qlen:qdbp->doms[qids[i]].L;}
    uint32_t query_db_max_L() const {return synth_qlen?synth_qlen:qdbp->hdr->max_L;}

    void set_mode_flags(){
        dense_stage1_free=(opt.dense&&opt.sort_hits==1);
        diag_mode=(opt.stage1_mode=="diag");
        need_tier0=!dense_stage1_free&&!diag_mode;
        need_residues=!opt.stage1_only||diag_mode;
        load_diag_index=!opt.diag_load_index.empty();
    }

    bool open_queries(const std::string& q_input){
        q_is_db=(::access((q_input+".meta").c_str(),R_OK)==0);
        distinct_qdb=q_is_db&&(!opt.stage1_only||q_input!=opt.t_prefix);
        qdb_sep.close_all(false);
        qdbp=nullptr;
        if(distinct_qdb&&!qdb_sep.open(q_input,need_tier0,opt.rescore3d,need_residues))return false;
        if(opt.conf_weight){
            if(distinct_qdb&&!qdb_sep.open_confidence(q_input))return false;
            opt.conf_weight=tdb.conf_u8||(distinct_qdb&&qdb_sep.conf_u8);
            if(!opt.conf_weight)
                std::cerr<<"WARNING: --conf-weight found no non-unit .conf_u8 confidence in the query or target DB.\n";
        }
        qdbp=distinct_qdb?&qdb_sep:&tdb;
        t_mmap_done=Clock::now();
        return true;
    }

    void init_scoring_tables(){
        if(!opt.stage1_only){
            for(int i=0;i<20;i++){char c=B62_ORDER[i];int f=20;for(int j=0;j<20;j++)if(FS_ORDER[j]==c){f=j;break;}b62_to_fs[i]=f;}b62_to_fs[20]=20;
            build_stock_submat((double)opt.aa_weight,subM,pBack);
            aa_pair.resize(21*21);
            for(int a=0;a<20;a++)for(int b=0;b<20;b++)aa_pair[(size_t)a*21+b]=opt.aa_weight*B62[a][b];
        }
        D=(int)tdb.hdr->dim;D0=(int)tdb.hdr->tier0_dim;
        sw_scale=16.0f/opt.gap_extend;inv_sw_scale=1.0f/sw_scale;
        go_i16=(int)(int16_t)std::lrintf(opt.gap_open*sw_scale);ge_i16=(int)(int16_t)std::lrintf(opt.gap_extend*sw_scale);
    }

    bool collect_queries(const std::string& q_input){
        const MmapDB& qdb=*qdbp;
        qids.clear();self_tids.clear();diag_self_tids.clear();
        if(q_is_db){
            int excl=opt.exclude_name.empty()?-1:tdb.find_name(opt.exclude_name.data(),opt.exclude_name.size());
            for(uint32_t qi=0;qi<qdb.hdr->n_doms;qi++)if(qdb.doms[qi].L>0){qids.push_back(qi);self_tids.push_back(opt.no_exclude_self?-1:(excl>=0?excl:tdb.find_name(qdb.dom_name(qi),qdb.doms[qi].name_len)));}
        }else{
            std::ifstream fq(q_input);if(!fq.good()){std::cerr<<"Cannot open "<<q_input<<"\n";return false;}std::string qn;
            int excl=opt.exclude_name.empty()?-1:tdb.find_name(opt.exclude_name.data(),opt.exclude_name.size());
            while(fq>>qn){int qid=tdb.find_name(qn.data(),qn.size());if(qid>=0&&tdb.doms[qid].L>0){qids.push_back((uint32_t)qid);self_tids.push_back(opt.no_exclude_self?-1:(excl>=0?excl:qid));}}
        }
        if(opt.num_shards>1){
            std::vector<uint32_t> shard_qids;std::vector<int> shard_self;
            for(size_t ord=0;ord<qids.size();ord++){
                if((int)(ord%(size_t)opt.num_shards)==opt.shard_id){
                    shard_qids.push_back(qids[ord]);shard_self.push_back(self_tids[ord]);
                }
            }
            qids=std::move(shard_qids);self_tids=std::move(shard_self);
        }
        if(opt.diag_znorm)for(uint32_t qid:qids)
            diag_self_tids.push_back(q_is_db?tdb.find_name(qdb.dom_name(qid),qdb.doms[qid].name_len):(int)qid);
        Q_cnt=(int)qids.size();
        return true;
    }

    void check_target_dims(){
        if(diag_mode){
            if(tdb.hdr->n_doms>(uint32_t)INT_MAX)throw std::runtime_error("diag target DB exceeds signed domain IDs");
            if(tdb.hdr->dim!=55)throw std::runtime_error("--stage1-mode diag requires target DB dim 55");
        }
    }
    void check_query_dims(){
        const MmapDB& qdb=*qdbp;
        if(diag_mode){
            if(qdb.hdr->dim!=55)throw std::runtime_error("--stage1-mode diag requires query DB dim 55");
            if(opt.stage1_thresh_set)std::cerr<<"WARNING: --stage1-thresh uses diag score units in diag mode\n";
        }
        if(qdb.hdr->dim!=tdb.hdr->dim||(need_tier0&&qdb.hdr->tier0_dim!=tdb.hdr->tier0_dim))
            throw std::runtime_error("query DB dims do not match target DB dims");
    }

    void open_diag_index(){
        index_open_start=Clock::now();
        if(load_diag_index){
            mapped_index.evict_after_upload=serve;
            mapped_index.open(tdb,opt,(opt.conf_weight&&tdb.conf_u8)?&tdb.f_conf:nullptr,opt.diag_trust_sidecars);
            diag_index_file_bytes=mapped_index.file.size;
            diag_index_open_s=std::chrono::duration<double>(Clock::now()-index_open_start).count();
        }
    }

    // Every output must differ from the query input, the target DB sidecars, the diag index
    // being loaded and the other outputs.
    void check_output_paths() const {
        OutputPathGuard guard;
        guard.protect(opt.q_input,"query input");
        guard.protect_db(opt.q_input,"query DB",true);
        guard.protect_db(opt.t_prefix,"target DB",true);
        guard.protect(opt.diag_load_index,"--diag-index");
        guard.protect(opt.diag_null_list,"--diag-null-list");
        guard.check_optional(opt.out_path,"out.tsv",true);
        guard.check_csr(opt.out_bin_prefix,"--out-bin");
        guard.check_optional(opt.timing_json,"--timing-json");
        guard.check_optional(opt.diag_dump_scores,"--diag-dump-scores");
        guard.check_optional(opt.diag_dump_signs,"--diag-dump-signs");
        if(!opt.diag_save_index.empty()){
            // Rebuilding an existing diag index in place is allowed; DB data sidecars stay protected.
            OutputPathGuard index_guard;
            index_guard.outputs=guard.outputs;
            index_guard.protect(opt.q_input,"query input");
            index_guard.protect_db(opt.q_input,"query DB",false);
            index_guard.protect_db(opt.t_prefix,"target DB",false);
            index_guard.check(opt.diag_save_index,"--diag-save-index");
        }
    }

    void open_outputs(){
        check_output_paths();
        write_tsv=!(opt.out_path=="none"||opt.out_path=="/dev/null");
        if(write_tsv)outwr.open(opt.out_path);
        if(!opt.out_bin_prefix.empty())binwr.open(opt.out_bin_prefix,opt.low_host_ram,opt.rescore3d);
    }

    void init_device(){
        CUDA_CHECK(cudaSetDevice(opt.gpu));CUDA_CHECK(cudaGetDeviceProperties(&prop,opt.gpu));
        if(diag_mode&&(prop.major<7||(prop.major==7&&prop.minor<5)))throw std::runtime_error("--stage1-mode diag requires compute capability 7.5 or newer");
        if(cublasCreate(&blas)!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cublasCreate failed");
        CUDA_CHECK(cudaMemGetInfo(&free_b,&total_b));
    }

    int tile_domain_cap(int b) const {
        if((uint64_t)b>max_tile_product)throw std::runtime_error("--batch-q exceeds supported segmented-sort range");
        return (int)std::min<uint64_t>(max_tile_product/b,
                                      std::min<uint32_t>(32768u,std::max(1u,tdb.hdr->n_doms)));
    }

    // Batch size before the diag planner adjusts it.
    int initial_batch_cap() const {
        int b=std::min(opt.batch_q,std::max(1,Q_cnt));
        if(opt.dense)b=std::min(b,64);
        if(opt.dense&&!dense_stage1_free)b=1;
        if(opt.diag_znorm)b=std::min(b,65535);
        return b;
    }
    int diag_default_batch_cap() const {
        const int batch_by_jobs=Ksel>0?std::max(1,30000000/Ksel):INT_MAX;
        return std::min({512,std::max(1,Q_cnt),batch_by_jobs});
    }

    void compute_ksel(){
        Ksel=0;
        if(!opt.dense){
            if(opt.stage1_thresh_set){
                if(opt.low_host_ram&&opt.stage1_max_k==0&&tdb.hdr->n_alignable>100000u){
                    throw std::runtime_error("--low-host-ram with --stage1-thresh on >100k targets requires --stage1-max-k > 0");
                }
                if(opt.stage1_max_k>0)Ksel=std::min(std::max(opt.stage1_max_k,opt.stage1_min_k),(int)tdb.hdr->n_alignable);
                else Ksel=(int)tdb.hdr->n_alignable;
            }else if(opt.topk>0){
                Ksel=std::min(opt.topk,(int)tdb.hdr->n_alignable);
            }
        }
    }

    void compute_qmaxL(){
        qmaxL=0;
        for(int i=0;i<Q_cnt;i++)qmaxL=std::max<uint32_t>(qmaxL,query_len((size_t)i));
    }

    uint64_t max_batch_residues(int b) const {
        uint64_t best=0;
        for(size_t q0=0;q0<(size_t)Q_cnt;q0+=(size_t)b){
            size_t n=std::min<size_t>((size_t)b,(size_t)Q_cnt-q0);
            uint64_t sum=0;
            for(size_t i=0;i<n;i++)sum+=query_len(q0+i);
            best=std::max(best,sum);
        }
        return best;
    }

    // Fixed VRAM for batch size b. Also sets the query-side plan:
    // max_tile_domains, max_qres, max_qwindows and the diag workspace.
    uint64_t fixed_bytes(int b){
        max_tile_domains=tile_domain_cap(b);
        max_qres=(!opt.stage1_only||diag_mode)?max_batch_residues(b):0;
        const uint64_t query_dev_bytes=max_qres*(sizeof(PackedResidue)+(opt.stage1_only?0:sizeof(QProf))+
                                                 (opt.rescore3d?6u*sizeof(float):0u));
        size_t cubbytes=dense_stage1_free?0:Stage1Selector::query_cub_bytes(b,max_tile_domains);
        uint64_t selector_bytes=dense_stage1_free?0:Stage1Selector::estimate_bytes(b,Ksel,max_tile_domains,diag_mode?0:D0,cubbytes);
        uint64_t jobs=opt.stage1_only?0:(uint64_t)b*(opt.dense?max_tile_domains:Ksel)*(2u*(sizeof(GpuJob)+sizeof(SWResult))+sizeof(int));
        uint64_t base=frontier_bytes+(uint64_t)tdb.hdr->n_doms*sizeof(uint32_t)+aa_pair.size()*sizeof(float)+
                      query_dev_bytes+raw_slice_dev_bytes+selector_bytes+jobs+tm_scratch_bytes;
        if(diag_mode){
            max_qwindows=0;
            for(int qb=0;qb<Q_cnt;){
                int end=qb+std::min(b,Q_cnt-qb);
                uint64_t nw=0;
                for(;qb<end;qb++)nw+=diag_window_count(query_len((size_t)qb),opt.diag_w,opt.diag_qstride,true);
                max_qwindows=std::max(max_qwindows,nw);
            }
            const int conf_words=opt.conf_weight?diag_conf_storage_words(opt.diag_w):0;
            uint64_t query_matrices=diag_matrix_bytes(b,max_qwindows,0,opt.diag_d,opt.diag_bits,conf_words)+
                                    max_qwindows*sizeof(DiagQueryRow);
            if(opt.diag_ternary)query_matrices+=max_qwindows*(opt.diag_d/8+sizeof(int));
            query_matrices+=max_qwindows*(opt.diag_empirical?(opt.diag_d+1)*sizeof(uint16_t):
                                           sizeof(DiagPreciseRow));
            uint64_t reverse_build=opt.diag_rev?max_qres*sizeof(PackedResidue):0;
            uint64_t stats_bytes=(2*std::min<uint64_t>(max_qwindows,DIAG_STATS_ROWS)+opt.diag_d+1)*
                                 opt.diag_d*sizeof(double);
            if(opt.diag_empirical)stats_bytes=max_qwindows*(opt.diag_d+1)*sizeof(uint32_t)+
                                                diag_empirical_windows*(opt.diag_d/8);
            diag_ws_bytes=diag_ws.plan(prop,qmaxL,tmaxL,b,max_tile_domains,opt);
            uint64_t group_bytes=(uint64_t)b*(2*sizeof(DiagGroup)+sizeof(int));
            uint64_t forward_bytes=opt.diag_rev?(uint64_t)b*((max_tile_domains+7)&~7)*sizeof(unsigned long long):0;
            if(opt.diag_znorm)base+=(uint64_t)b*(sizeof(DiagRowMoments)+sizeof(int));
            base+=query_matrices*(1+opt.diag_rev)+reverse_build+diag_ws_bytes+stats_bytes+
                  group_bytes+forward_bytes+1100u*diag_sign_words(opt.diag_d)*sizeof(uint32_t);
        }
        return base;
    }

    // VRAM planner: batch size, Stage-1 tiles, target residency and gather
    // chunk size. Uses the query set (search) or synthetic queries (serve).
    void plan(){
        batch_cap=initial_batch_cap();
        max_tile_domains=tile_domain_cap(batch_cap);
        compute_ksel();
        tier0_bytes=(uint64_t)tdb.hdr->n_doms*(uint64_t)D0*sizeof(uint16_t);
        if(diag_mode&&(!load_diag_index||opt.diag_empirical)){
            diag_null_ids=diag_select_null_domains(tdb,opt);
            if(opt.diag_empirical){
                for(uint32_t tid:diag_null_ids)
                    diag_empirical_windows+=diag_window_count(tdb.doms[tid].L,opt.diag_w,opt.diag_tstride,true);
                if(!diag_empirical_windows||diag_empirical_windows>UINT32_MAX)
                    throw std::runtime_error("empirical diag requires 1 to UINT32_MAX null windows");
                if(load_diag_index&&diag_empirical_windows!=mapped_index.hdr.null_windows)
                    throw std::runtime_error(std::string("invalid ")+mapped_index.format()+" null window count");
            }
        }
        need_target_pack=!opt.stage1_only||(diag_mode&&!load_diag_index);
        need_pack_staging=need_target_pack||!opt.diag_save_index.empty();
        packed_bytes=need_target_pack?(uint64_t)tdb.hdr->total_res*sizeof(PackedResidue):0;
        ca_bytes=opt.rescore3d?(uint64_t)tdb.hdr->total_res*3u*sizeof(float):0;
        target_res_bytes=packed_bytes+ca_bytes;
        // Retain residue-based forced tile boundaries even for mapped indexes.
        target_bytes_per_res=(uint64_t)sizeof(PackedResidue)+(opt.rescore3d?3u*sizeof(float):0u);
        if(diag_mode){
            full_target.domains=tdb.hdr->n_doms;
            full_target.residues=tdb.hdr->total_res;
            for(uint32_t di=0;di<tdb.hdr->n_doms;di++){
                const DomRec& dom=tdb.doms[di];
                uint32_t nw=diag_window_count(dom.L,opt.diag_w,opt.diag_tstride,(dom.flags&1u)!=0);
                full_target.windows+=nw;
                full_target.chunks+=(nw+15u)/16u;
                if(nw)tmaxL=std::max<uint32_t>(tmaxL,dom.L);
                DiagTargetTile one;
                one.domains=1;
                one.residues=dom.L;
                one.windows=nw;
                one.chunks=(nw+15u)/16u;
                tile_capacity.include_capacity(one);
            }
            compute_qmaxL();
        }
        if(opt.kernel=="v2"||(opt.kernel=="auto"&&prop.major>=8))resolved_kernel=2;
        if(opt.kernel=="v1")resolved_kernel=1;
        if(!opt.stage1_only&&opt.conf_weight)resolved_kernel=1;
        if(!opt.stage1_only&&resolved_kernel==2&&prop.major<8)throw std::runtime_error("--kernel v2 requires compute capability 8.0 or newer");
        if(!opt.stage1_only&&opt.prec=="int8"){
            if(resolved_kernel==2)CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,sw_i16x2_mma_kernel,WARPS_PER_CTA*32,0));
            else CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,(opt.conf_weight?sw_i16_kernel<true>:sw_i16_kernel<false>),WARPS_PER_CTA*32,0));
        }else if(!opt.stage1_only)CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,(opt.conf_weight?sw_f32_kernel<true>:sw_f32_kernel<false>),WARPS_PER_CTA*32,0));
        grid_ctas=std::min(2048,std::max(1,prop.multiProcessorCount)*std::max(1,max_blocks_per_sm));nwarps=grid_ctas*WARPS_PER_CTA;
        frontier_stride=(int)tdb.hdr->max_L+1;
        frontier_bytes=opt.stage1_only?0:(uint64_t)nwarps*(uint64_t)frontier_stride*4u*sizeof(float);
        max_qres=0;max_qwindows=0;diag_ws_bytes=0;
        const uint64_t rescore_max_len=std::max<uint64_t>(query_db_max_L(),tdb.hdr->max_L);
        tm_scratch_bytes=opt.rescore3d?((uint64_t)nwarps*(((rescore_max_len*9u*4u)+15u)&~15ull)):0;
        slice_cap_res=std::min<uint64_t>(1u<<20,std::max<uint64_t>(1,tdb.hdr->total_res));
        raw_slice_dev_bytes=need_pack_staging?GpuPackStaging::device_bytes(slice_cap_res,D,tdb.conf_u8,&tdb):0;

        const uint64_t longest_target_bytes=need_target_pack?(uint64_t)tdb.hdr->max_L*target_bytes_per_res:0;
        const uint64_t preferred_block_bytes=opt.max_block_bytes>0?(uint64_t)opt.max_block_bytes:
            std::max(longest_target_bytes,std::min<uint64_t>(256ull<<20,free_b/8u));

        if(diag_mode){
            if(opt.max_block_bytes>0 && preferred_block_bytes<tile_capacity.residues*target_bytes_per_res)
                throw std::runtime_error("target block budget cannot hold longest target");
            if(!opt.batch_q_set)batch_cap=diag_default_batch_cap();
            const int requested_batch=batch_cap;
            auto available_bytes=[&](){
                uint64_t fixed=fixed_bytes(batch_cap);
                return fixed+headroom<free_b?free_b-fixed-headroom:0;
            };
            uint64_t available=available_bytes();
            const uint64_t group_domain_bytes=sizeof(DiagGroup)+sizeof(int);
            const uint64_t index_bytes=full_target.index_bytes(opt)+full_target.domains*group_domain_bytes+
                (opt.diag_bits==1?0:full_target.chunks*sizeof(float));
            const uint64_t min_gather_bytes=need_target_pack?tile_capacity.residues*target_bytes_per_res:0;
            auto can_keep_index=[&](){
                return opt.max_block_bytes==0 && full_target.windows<=UINT32_MAX && max_qwindows<=UINT32_MAX &&
                       index_bytes<=available && min_gather_bytes<=available-index_bytes;
            };
            if(opt.max_block_bytes==0 && !opt.batch_q_set && batch_cap>256 &&
               full_target.windows<=UINT32_MAX && !can_keep_index()){
                batch_cap=256;
                available=available_bytes();
            }
            if(can_keep_index()){
                diag_index_resident=true;
                available-=index_bytes;
                resident=need_target_pack&&!tdb.compact_features&&target_res_bytes<=available;
                block_budget=std::min({preferred_block_bytes,target_res_bytes,available});
                chunk_cap_res=std::max<uint64_t>(1,block_budget/target_bytes_per_res);
                for(uint32_t dom0=0;dom0<tdb.hdr->n_doms;){
                    int count=(int)std::min<uint32_t>(max_tile_domains,tdb.hdr->n_doms-dom0);
                    diag_stage1_tiles.push_back(DiagTargetTile{dom0,count});
                    dom0+=count;
                }
            }else{
                if(serve){
                    std::ostringstream m;
                    m<<"serve requires the diag index resident in VRAM (index "<<(index_bytes>>20)<<" MiB, available "
                     <<(available>>20)<<" MiB of "<<(free_b>>20)<<" MiB free at batch "<<batch_cap<<")";
                    throw std::runtime_error(m.str());
                }
                batch_cap=requested_batch;
                for(;;){
                    available=available_bytes();
                    const uint64_t group_bytes=max_tile_domains*
                        (group_domain_bytes+(opt.diag_bits==1?0:DIAG_GROUP_TROWS/16*sizeof(float)));
                    available=group_bytes<=available?available-group_bytes:0;
                    if(max_qwindows<=UINT32_MAX && min_gather_bytes+tile_capacity.index_bytes(opt)<=available)break;
                    if(batch_cap==1)throw std::runtime_error("insufficient VRAM for diag query, selector and target tile");
                    batch_cap=std::max(1,batch_cap/2);
                }
                uint64_t res_limit=preferred_block_bytes/target_bytes_per_res;
                diag_stage1_tiles=diag_plan_target_tiles(tdb,opt,max_tile_domains,res_limit,available,
                                                         need_target_pack?target_bytes_per_res:0,true,tile_capacity);
                chunk_cap_res=std::max<uint64_t>(1,tile_capacity.residues);
                block_budget=tile_capacity.residues*target_bytes_per_res;
            }
            if(max_qwindows>UINT32_MAX)throw std::runtime_error("diag query batch exceeds uint32 window offsets");
        }else{
            uint64_t fixed_est=fixed_bytes(batch_cap);
            tier0_resident=need_tier0&&(fixed_est+tier0_bytes+headroom<=free_b);
            uint64_t tier0_tile_bytes=need_tier0?(uint64_t)max_tile_domains*(uint64_t)D0*sizeof(uint16_t):0;
            tier0_alloc_bytes=need_tier0?(tier0_resident?tier0_bytes:tier0_tile_bytes):0;
            if(opt.max_block_bytes==0&&!tdb.compact_features)resident=(fixed_est+tier0_alloc_bytes+target_res_bytes+headroom<=free_b);
            block_budget=opt.max_block_bytes>0?(uint64_t)opt.max_block_bytes:
                std::min<uint64_t>(256ull<<20,std::max<uint64_t>(longest_target_bytes,free_b/8u));
            if(target_res_bytes)block_budget=std::min(block_budget,target_res_bytes);
            if(!resident){
                uint64_t base_need=fixed_est+tier0_alloc_bytes+headroom;
                if(base_need>=free_b)throw std::runtime_error("insufficient VRAM for fixed streaming planner allocations");
                block_budget=std::min<uint64_t>(block_budget,free_b-base_need);
            }
            if(block_budget<longest_target_bytes)throw std::runtime_error("target block budget cannot hold longest target");
            chunk_cap_res=std::max<uint64_t>(1,block_budget/target_bytes_per_res);
        }
        slice_cap_res=std::min(slice_cap_res,resident?std::max<uint64_t>(1,tdb.hdr->total_res):chunk_cap_res);
        nstage1_tiles=diag_mode?(uint32_t)diag_stage1_tiles.size():
            (tdb.hdr->n_doms+(uint32_t)max_tile_domains-1)/(uint32_t)max_tile_domains;
    }

    // Packs the resident (or streaming) Stage-1 target groups for the
    // current diag workspace plan. persisted: DIAGIDX1 target table, or
    // nullptr to derive the same metadata from tdb (verified equal at open).
    void build_target_groups(const DiagIndexTarget* persisted){
        auto bt0=Clock::now();
        uint64_t win_base=0;
        if(diag_index_resident){
            resident_target_groups.clear();
            resident_target_groups.resize(diag_stage1_tiles.size());
            diagrt.index_bytes=diag_target_index.bytes;
        }else streaming_target_groups.reserve(diag_stage1_tiles.size());
        for(size_t i=0;i<diag_stage1_tiles.size();i++){
            const auto& tile=diag_stage1_tiles[i];
            if(!diag_index_resident)win_base=0;
            auto groups=diag_pack_target_groups(tdb,tile,win_base,opt,diag_ws,persisted);
            if(diag_index_resident){
                auto& device=resident_target_groups[i];
                device.upload(groups,diag_target_index.scales.as<float>(),mem);
                diagrt.index_bytes+=device.groups.bytes+device.fallback.bytes+device.rcp.bytes;
            }else streaming_target_groups.push_back(std::move(groups));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        diagrt.build_s+=std::chrono::duration<double>(Clock::now()-bt0).count();
        target_group_key={diag_ws.q_extent_cap,diag_ws.q_group_count,diag_ws.grouped_bins};
    }

    // Allocates and uploads all target-side state (index, signs, null
    // moments, target lengths, pack/CA buffers, Stage-2 workspaces).
    void setup_target(){
        d_tier0.reset((size_t)std::max<uint64_t>(tier0_alloc_bytes,1));
        if(need_pack_staging)packst.init(&mem,slice_cap_res,D,tdb.conf_u8,&tdb);
        const int conf_words=diag_mode&&opt.conf_weight?diag_conf_storage_words(opt.diag_w):0;
        if(diag_mode){
            diagrt.target_windows=full_target.windows;
            auto signs=diag_make_sign_bits(opt.diag_seed,opt.diag_d);
            diagrt.signs.tr=&mem;
            diagrt.signs.reset(signs.size()*sizeof(uint32_t));
            memcpy_h2d(diagrt.signs.p,signs.data(),diagrt.signs.bytes,&mem);
            if(!opt.diag_dump_signs.empty()){
                std::ofstream sf(opt.diag_dump_signs,std::ios::binary);
                if(!sf)throw std::runtime_error("cannot write --diag-dump-signs '"+opt.diag_dump_signs+"'");
                sf.write(reinterpret_cast<const char*>(signs.data()),(std::streamsize)diagrt.signs.bytes);
                if(!sf)throw std::runtime_error("failed writing --diag-dump-signs '"+opt.diag_dump_signs+"'");
            }
            auto nt0=Clock::now();
            diag_set_deterministic_null(blas);
            const auto original_db=opt.diag_save_index.empty()?std::array<DiagFileStamp,5>{}:diag_db_stamps5(tdb,opt.conf_weight&&tdb.conf_u8);
            if(opt.diag_empirical){
                diagrt.null_codes.tr=&mem;
                diagrt.null_codes.reset(diag_empirical_windows*(opt.diag_d/8));
            }
            if(load_diag_index){
                if(opt.diag_empirical){
                    diagrt.nullmom.ntargets=diag_null_ids.size();
                    diagrt.nullmom.nwindows=mapped_index.upload_null_codes(diag_null_ids,diagrt.null_codes,mem);
                }else{
                    diagrt.nullmom=mapped_index.moments();
                }
            }else{
                diagrt.nullmom=diag_prepare_null(tdb,opt,packst,diagrt.signs.as<uint32_t>(),blas,mem,
                                                diag_null_ids,opt.diag_empirical?&diagrt.null_codes:nullptr);
            }
            if(!opt.diag_save_index.empty())
                diag_save_target_index(tdb,opt,packst,diagrt.signs.as<uint32_t>(),diagrt.nullmom,mem,original_db);
            if(!opt.diag_empirical){
                diagrt.d_mean64.tr=diagrt.d_cov64.tr=&mem;
                diagrt.d_mean64.reset(diagrt.nullmom.mean.size()*sizeof(double));
                diagrt.d_cov64.reset(diagrt.nullmom.cov.size()*sizeof(double));
                memcpy_h2d(diagrt.d_mean64.p,diagrt.nullmom.mean.data(),diagrt.d_mean64.bytes,&mem);
                memcpy_h2d(diagrt.d_cov64.p,diagrt.nullmom.cov.data(),diagrt.d_cov64.bytes,&mem);
            }
            diagrt.null_s=std::chrono::duration<double>(Clock::now()-nt0).count();
        }
        auto dbload0=Clock::now();
        if(diag_mode){
            if(diag_index_resident){
                diag_alloc_matrix(diag_target_index,full_target.domains,full_target.windows,full_target.chunks,
                                  opt.diag_d,opt.diag_bits,mem,conf_words);
                diagrt.index_bytes=diag_target_index.bytes;
                diagrt.index_resident=true;
                if(load_diag_index){
                    mapped_index.upload(full_target,diag_target_index,mem);
                }else if(!resident){
                    // The startup projection writes directly into the final index.
                    // Reuse one bounded pack buffer, then release it before Stage 2.
                    DiagTargetTile build_capacity;
                    auto build_tiles=diag_plan_target_tiles(tdb,opt,32768,chunk_cap_res,UINT64_MAX,
                                                            sizeof(PackedResidue),false,build_capacity);
                    DevBuf build_pack(&mem);
                    build_pack.reset(build_capacity.residues*sizeof(PackedResidue));
                    uint64_t win_base=0,chunk_base=0;
                    auto bt0=Clock::now();
                    for(const auto& tile:build_tiles){
                        if(tile.residues)
                            upload_pack_range(tdb,tile.res_begin,tile.residues,packst,build_pack.as<PackedResidue>(),&mem,opt.low_host_ram);
                        diag_build_target_tile(tdb,tile,build_pack.as<PackedResidue>(),tile.dom0,win_base,chunk_base,
                                               diagrt.signs.as<uint32_t>(),opt,mem,diag_target_index);
                        win_base+=tile.windows;
                        chunk_base+=tile.chunks;
                    }
                    diagrt.build_s+=std::chrono::duration<double>(Clock::now()-bt0).count();
                }
            }else{
                diag_alloc_matrix(tile_index,tile_capacity.domains,tile_capacity.windows,tile_capacity.chunks,
                                  opt.diag_d,opt.diag_bits,mem,conf_words);
                diagrt.index_bytes=tile_index.bytes;
            }
        }
        if(need_target_pack)d_tpack.reset((size_t)std::max<uint64_t>(resident?packed_bytes:chunk_cap_res*sizeof(PackedResidue),1));
        hlens.assign(tdb.hdr->n_doms,0u);
        for(uint32_t i=0;i<tdb.hdr->n_doms;i++)hlens[i]=((tdb.doms[i].flags&1u)&&tdb.doms[i].L>0)?tdb.doms[i].L:0u;
        d_tlen.reset((size_t)std::max<size_t>(hlens.size()*sizeof(uint32_t),1));
        if(!hlens.empty())memcpy_h2d(d_tlen.p,hlens.data(),hlens.size()*sizeof(uint32_t),&mem);
        d_aapair.reset(aa_pair.size()*sizeof(float));memcpy_h2d(d_aapair.p,aa_pair.data(),aa_pair.size()*sizeof(float),&mem);
        d_frontier.reset((size_t)frontier_bytes);
        if(!opt.stage1_only)
            d_tca.reset((size_t)std::max<uint64_t>(opt.rescore3d?(resident?ca_bytes:chunk_cap_res*3u*sizeof(float)):1u,1u));
        if(tier0_resident&&tier0_bytes){
            if(opt.low_host_ram){
                const size_t t0_chunk=64ull<<20;
                for(size_t off=0;off<(size_t)tier0_bytes;off+=t0_chunk){
                    size_t n=std::min(t0_chunk,(size_t)tier0_bytes-off);
                    memcpy_h2d((char*)d_tier0.p+off,(const char*)tdb.tier0_fp16+off,n,&mem);
                    tdb.f_tier0.evict_range(off,n);
                }
                tdb.f_tier0.evict_all();
            }else{
                memcpy_h2d(d_tier0.p,tdb.tier0_fp16,(size_t)tier0_bytes,&mem);
            }
        }
        if(need_target_pack&&resident&&tdb.hdr->total_res)upload_pack_range(tdb,0,tdb.hdr->total_res,packst,d_tpack.as<PackedResidue>(),&mem,opt.low_host_ram);
        if(opt.rescore3d&&resident&&ca_bytes){
            upload_ca_resident(tdb,d_tca.p,(size_t)ca_bytes,&mem,opt.low_host_ram);
        }
        if(diag_mode&&resident&&!load_diag_index){
            auto bt0=Clock::now();
            diag_build_target_tile(tdb,full_target,d_tpack.as<PackedResidue>(),0,0,0,diagrt.signs.as<uint32_t>(),
                                   opt,mem,diag_target_index);
            diagrt.build_s+=std::chrono::duration<double>(Clock::now()-bt0).count();
        }
        if(diag_mode)build_target_groups(load_diag_index?mapped_index.targets():nullptr);
        db_load_s=std::chrono::duration<double>(Clock::now()-dbload0).count();

        if(!opt.stage1_only&&resident&&tdb.hdr->total_res){
            DevBuf d_normstat(&mem);d_normstat.reset(4);
            CUDA_CHECK(cudaMemset(d_normstat.p,0,4));
            int scan_threads=256;
            uint64_t scan_blocks=std::min<uint64_t>(2048,(tdb.hdr->total_res+scan_threads-1)/scan_threads);
            packed_scale_norm_scan_kernel<<<(unsigned)std::max<uint64_t>(1,scan_blocks),scan_threads>>>(d_tpack.as<PackedResidue>(),tdb.hdr->total_res,d_normstat.as<uint32_t>());
            CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
            uint32_t bits=0;memcpy_d2h(&bits,d_normstat.p,4);
            if(bits){
                float scan_norm=0.0f;std::memcpy(&scan_norm,&bits,4);
                target_max_scale_norm=(double)scan_norm*1.000001+1e-7;
                target_bound_valid=true;
            }
        }
        if(!opt.stage1_only&&!tdb.compact_features&&!target_bound_valid&&tdb.hdr->total_res<=32ull*1024ull*1024ull){
            target_max_scale_norm=scan_target_scale_norm_host(tdb,8)*(1.0+1e-12)+1e-12;
            target_bound_valid=true;
        }
        if(!opt.stage1_only)stage2ws.init(&mem);
        if(opt.rescore3d)cast.init(tdb,chunk_cap_res,resident);
    }

    // Query-side device buffers sized by the current plan. Grow only.
    void ensure_query_buffers(){
        grow(d_qpack,std::max<uint64_t>(max_qres*sizeof(PackedResidue),1));
        if(!opt.stage1_only){
            grow(d_qprof,std::max<uint64_t>(max_qres*sizeof(QProf),1));
            grow(d_qca,std::max<uint64_t>(opt.rescore3d?max_qres*3u*sizeof(float):1u,1u));
            grow(d_qnorm,std::max<uint64_t>(opt.rescore3d?max_qres*sizeof(float):1u,1u));
            grow(d_qlr,std::max<uint64_t>(opt.rescore3d?2u*max_qres*sizeof(float):1u,1u));
        }
        if(diag_mode){
            if(opt.diag_empirical){
                diagrt.histogram.tr=&mem;
                grow(diagrt.histogram,max_qwindows*(opt.diag_d+1)*sizeof(uint32_t));
            }else{
                diagrt.qvalues.tr=diagrt.qproduct.tr=&mem;
                const uint64_t qstats_bytes=std::min<uint64_t>(max_qwindows,DIAG_STATS_ROWS)*opt.diag_d*sizeof(double);
                grow(diagrt.qvalues,qstats_bytes);
                grow(diagrt.qproduct,qstats_bytes);
            }
        }
        if(opt.rescore3d){
            const int need=(int)std::max(tdb.hdr->max_L,query_db_max_L());
            if(!r3ws.d_tm.p||r3ws.maxL<need)r3ws.init(&mem,need,nwarps);
        }
    }

    // Stage-1 selector, diag scoring workspace and z-norm buffers.
    void setup_query_workspace(){
        if(Q_cnt>0&&!dense_stage1_free&&
           (!selector_ready||selector.B<batch_cap||selector.K!=Ksel||selector.tilecap!=max_tile_domains)){
            selector_ready=false;
            selector.init(&mem,batch_cap,Ksel,max_tile_domains,diag_mode?0:D0);
            selector_ready=true;
        }
        if(diag_mode&&Q_cnt>0){
            diag_ws.slab.tr=&mem;
            grow(diag_ws.slab,diag_ws_bytes);
            if(opt.diag_rev){
                diag_ws.forward.tr=&mem;
                grow(diag_ws.forward,(uint64_t)batch_cap*selector.ldc*sizeof(unsigned long long));
            }
            diag_dispatch(opt,[&](auto config){
                constexpr int d=decltype(config)::dim,bits=decltype(config)::bits;
                diag_dispatch_scoring<bits>(opt,[&](auto scoring){
                    constexpr int mode=decltype(scoring)::value;
                    if constexpr(mode==NativeDiag){
                        CUDA_CHECK(cudaFuncSetAttribute((diag_stage1_grouped_kernel<d,bits,false>),
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,diag_ws.grouped_smem));
                        CUDA_CHECK(cudaFuncSetAttribute((diag_stage1_grouped_kernel<d,bits,true>),
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,diag_ws.longq_smem));
                    }else if constexpr(mode!=GaussianTernary){
                        CUDA_CHECK(cudaFuncSetAttribute((diag_v6_group_kernel<d,bits,false,mode>),
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,diag_ws.grouped_smem));
                        CUDA_CHECK(cudaFuncSetAttribute((diag_v6_group_kernel<d,bits,true,mode>),
                                                        cudaFuncAttributeMaxDynamicSharedMemorySize,diag_ws.longq_smem));
                    }
                });
            });
        }
        if(opt.diag_znorm&&Q_cnt>0){
            grow(norm_moments,(uint64_t)batch_cap*sizeof(DiagRowMoments));
            grow(norm_self,(uint64_t)batch_cap*sizeof(int));
        }
        dump_diag_scores=diag_mode&&!opt.diag_dump_scores.empty();
        diag_dump_host.clear();
        if(dump_diag_scores){
            uint64_t cells=(uint64_t)Q_cnt*(uint64_t)tdb.hdr->n_doms;
            if(cells>(512ull<<20))throw std::runtime_error("--diag-dump-scores matrix is too large (test-only dump limit is 512M cells)");
            diag_dump_host.assign((size_t)cells,std::numeric_limits<float>::quiet_NaN());
        }
    }

    void make_contexts(){
        s2ctx=Stage2Context{};
        if(!opt.stage1_only){
            s2ctx.qprof=d_qprof.as<QProf>();s2ctx.tpack=d_tpack.as<PackedResidue>();
            s2ctx.frontier=d_frontier.p;s2ctx.frontier_stride=frontier_stride;s2ctx.aa_pair=d_aapair.as<float>();
            s2ctx.rev=opt.rev;s2ctx.int8_prec=(opt.prec=="int8");s2ctx.go_i16=go_i16;s2ctx.ge_i16=ge_i16;
            s2ctx.sw_scale=sw_scale;s2ctx.cos_shift=opt.cos_shift;s2ctx.gap_open=opt.gap_open;s2ctx.gap_extend=opt.gap_extend;
            s2ctx.cos_scale=opt.cos_scale;s2ctx.conf_weight=opt.conf_weight;s2ctx.grid_ctas=grid_ctas;s2ctx.mem=&mem;
            s2ctx.stage2_kernel_s=&stage2_kernel_s;s2ctx.fp32_replay_s=&fp32_replay_s;
            s2ctx.kernel_mode=resolved_kernel;s2ctx.v2_suspect_reruns=&v2_suspect_reruns;s2ctx.v2_kernel_batches=&v2_kernel_batches;
        }
        r3ctx=Rescore3DContext{};
        if(opt.rescore3d){
            r3ctx.tdb=&tdb;r3ctx.qpack=d_qpack.as<PackedResidue>();r3ctx.qprof=d_qprof.as<QProf>();
            r3ctx.qca=d_qca.as<float>();r3ctx.qnorm=d_qnorm.as<float>();r3ctx.qlr=d_qlr.as<float>();
            r3ctx.tpack=d_tpack.as<PackedResidue>();r3ctx.tca=d_tca.as<float>();
            r3ctx.resident=resident;r3ctx.chunk_cap_res=chunk_cap_res;r3ctx.packst=&packst;r3ctx.cast=&cast;
            r3ctx.aa_pair=d_aapair.as<float>();r3ctx.frontier=d_frontier.p;r3ctx.frontier_stride=frontier_stride;
            r3ctx.int8_prec=(opt.prec=="int8");r3ctx.tm_fast1=opt.tm_fast1;r3ctx.legacy=opt.rescore3d_legacy;
            r3ctx.go_i16=go_i16;r3ctx.ge_i16=ge_i16;r3ctx.sw_scale=sw_scale;r3ctx.cos_shift=opt.cos_shift;
            r3ctx.gap_open=opt.gap_open;r3ctx.gap_extend=opt.gap_extend;r3ctx.cos_scale=opt.cos_scale;
            r3ctx.grid_ctas=grid_ctas;r3ctx.mem=&mem;r3ctx.ws=&r3ws;r3ctx.low_host_ram=opt.low_host_ram;
        }
    }

    void reset_run_stats(){
        stage1_s=stage2_s=gemm_s=select_s=stage2_kernel_s=fp32_replay_s=write_s=stage3_s=0.0;
        total_pairs=total_cells=replay_cells=fp32_fallbacks=total_emitted=gather_chunks=pairs3d=0;
        v2_suspect_reruns=v2_kernel_batches=rev_pairs_evaluated=rev_pairs_pruned=0;
        diagrt.build_s=diagrt.kernel_s=0.0;
        diagrt.query_windows=diagrt.longq_grouped_pairs=0;
        mem.h2d=0;
    }

    // Stage 1, Stage 2, optional 3D rescoring and output for every query
    // batch. Shared by search and serve.
    void run_batches(){
        const MmapDB& qdb=*qdbp;
        auto emit_group=[&](uint32_t qid,std::vector<HitLite> hits){
            auto w0=std::chrono::steady_clock::now();
            if(opt.stage1_only)total_emitted+=hits.size();
            else hits=finalize_hit_group(tdb,std::move(hits),opt,total_emitted);
            const auto& hv=hits;
            if(binwr.active())binwr.write_query(qid,hv);
            if(write_tsv){
                std::string out=format_hit_group_tsv(qdb,qid,tdb,hv,opt.rescore3d);
                outwr.write(out);
            }
            auto w1=std::chrono::steady_clock::now();write_s+=std::chrono::duration<double>(w1-w0).count();
        };
        auto upload_batch_queries=[&](int qb,int b,std::vector<PackedResidue>& qph,std::vector<QProf>& qpr,std::vector<uint64_t>& qoff,std::vector<int>& qlens){
            if(opt.stage1_only){
                if(diag_mode){
                    qph.resize(query_batch_layout(qdb,qids,qb,b,qoff,qlens));
                    zerop_feat55::RowBuffer scratch;
                    for(int z=0;z<b;z++)pack_domain(qdb,qids[qb+z],scratch,qph.data()+qoff[z]);
                }
            }else build_query_batch(qdb,qids,(size_t)qb,(size_t)b,opt.cos_scale,sw_scale,opt.comp_bias,opt.rev,
                                     subM,pBack,opt.comp_bias_scale,b62_to_fs,qph,qpr,qoff,qlens);
            if(!qph.empty())memcpy_h2d(d_qpack.p,qph.data(),qph.size()*sizeof(PackedResidue),&mem);
            if(!qpr.empty())memcpy_h2d(d_qprof.p,qpr.data(),qpr.size()*sizeof(QProf),&mem);
            if(opt.rescore3d){
                std::vector<float> qca_host,qnorm_host,qlr_host;
                build_query_ca_batch(qdb,qids,(size_t)qb,(size_t)b,qoff,qca_host,qnorm_host,qlr_host);
                if(!qca_host.empty())memcpy_h2d(d_qca.p,qca_host.data(),qca_host.size()*sizeof(float),&mem);
                if(!qnorm_host.empty())memcpy_h2d(d_qnorm.p,qnorm_host.data(),qnorm_host.size()*sizeof(float),&mem);
                if(!qlr_host.empty())memcpy_h2d(d_qlr.p,qlr_host.data(),qlr_host.size()*sizeof(float),&mem);
            }
            QueryBoundStats qbstats=compute_query_bound_stats(qph,qpr,aa_pair,sw_scale,opt.cos_shift);
            double ub=qbstats.max_scale_norm*target_max_scale_norm+qbstats.max_off+(double)qbstats.max_delta+8.0;
            int umax=(int)std::ceil(ub);
            s2ctx.v2_safe=target_bound_valid&&umax<=4000&&go_i16<=4000;
            s2ctx.v2_suspect_threshold=std::max(1,32767-std::max(0,umax));
        };
        auto run_rescore3d=[&](std::vector<std::vector<HitLite>>& groups,const std::vector<uint64_t>& qoff,const std::vector<int>& qlens){
            if(!opt.rescore3d)return;
            auto r0=std::chrono::steady_clock::now();
            rescore3d_hit_batch(groups,qoff,qlens,tdb,r3ctx,pairs3d);
            auto r1=std::chrono::steady_clock::now();
            stage3_s+=std::chrono::duration<double>(r1-r0).count();
        };
        auto tile_pointer=[&](uint32_t dom0,int tn)->const uint16_t*{
            if(tier0_resident)return (const uint16_t*)d_tier0.p+(size_t)dom0*(size_t)D0;
            size_t off=(size_t)dom0*(size_t)D0*sizeof(uint16_t),len=(size_t)tn*(size_t)D0*sizeof(uint16_t);
            memcpy_h2d(d_tier0.p,tdb.tier0_fp16+(size_t)dom0*(size_t)D0,len,&mem);
            if(opt.low_host_ram)tdb.f_tier0.evict_range(off,len);
            return (const uint16_t*)d_tier0.p;
        };

        for(int qb=0;qb<Q_cnt;qb+=batch_cap){
            int b=std::min(batch_cap,Q_cnt-qb);
            std::vector<PackedResidue> qph;std::vector<QProf> qpr;std::vector<uint64_t> qoff;std::vector<int> qlens;
            upload_batch_queries(qb,b,qph,qpr,qoff,qlens);
            if(!opt.stage1_only)s2ctx.qpack=d_qpack.as<PackedResidue>();

            if(opt.dense){
                if(dense_stage1_free){
                    if(opt.prune_rev){
                        std::vector<std::vector<PrunedCand>> orders((size_t)b);
                        for(int z=0;z<b;z++)orders[(size_t)z].reserve((size_t)tdb.hdr->n_alignable);
                        Stage2Context fctx=s2ctx;fctx.rev=false;
                        auto ts2a=std::chrono::steady_clock::now();
                        for(uint32_t dom0=0;dom0<tdb.hdr->n_doms;dom0+=(uint32_t)max_tile_domains){
                            int tn=(int)std::min<uint32_t>((uint32_t)max_tile_domains,tdb.hdr->n_doms-dom0);
                            std::vector<GpuJob> jobs;jobs.reserve((size_t)b*(size_t)tn);
                            for(int z=0;z<b;z++){
                                int self=self_tids[(size_t)qb+(size_t)z];
                                for(int c=0;c<tn;c++){
                                    uint32_t tid=dom0+(uint32_t)c;
                                    if(tid>=tdb.hdr->n_doms||!hlens[tid]||(int)tid==self)continue;
                                    GpuJob j{};j.tid=tid;j.qslot=(uint32_t)z;j.admission=(uint32_t)c;j.qL=(uint32_t)qlens[z];j.tL=tdb.doms[tid].L;
                                    j.block=0;j.q_res_off=qoff[z];j.t_res_off=tdb.doms[tid].res_off;
                                    jobs.push_back(j);
                                }
                            }
                            total_pairs+=jobs.size();
                            std::vector<SWResult> frs=execute_stage2_jobs(jobs,tdb,resident,chunk_cap_res,packst,stage2ws,fctx,gather_chunks);
                            for(size_t e=0;e<jobs.size();e++){
                                SWResult r=decode_stage2_result(frs[e],s2ctx.int8_prec,false,inv_sw_scale);
                                total_cells+=(uint64_t)jobs[e].qL*jobs[e].tL;
                                if(s2ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)jobs[e].qL*jobs[e].tL;}
                                orders[(size_t)jobs[e].qslot].push_back(PrunedCand{jobs[e].tid,jobs[e].tL,jobs[e].t_res_off,r.score});
                            }
                        }
                        PrunedRevBatchOutput pr=finish_pruned_rev_batch(b,qlens,qoff,orders,tdb,resident,chunk_cap_res,packst,stage2ws,s2ctx,gather_chunks,
                                                                        opt.max_out,inv_sw_scale,total_cells,replay_cells,fp32_fallbacks);
                        auto ts2b=std::chrono::steady_clock::now();stage2_s+=std::chrono::duration<double>(ts2b-ts2a).count();
                        rev_pairs_evaluated+=pr.evaluated;rev_pairs_pruned+=pr.pruned;
                        for(int z=0;z<b;z++)emit_group(qids[qb+z],std::move(pr.hits[(size_t)z]));
                        continue;
                    }
                    std::vector<DenseAccumulator> accs;
                    accs.reserve((size_t)b);
                    for(int z=0;z<b;z++)accs.emplace_back(opt.sort_hits,opt.rescore3d?0:opt.max_out,tdb.hdr->n_alignable);
                    for(uint32_t dom0=0;dom0<tdb.hdr->n_doms;dom0+=(uint32_t)max_tile_domains){
                        int tn=(int)std::min<uint32_t>((uint32_t)max_tile_domains,tdb.hdr->n_doms-dom0);
                        std::vector<GpuJob> jobs;std::vector<int> job_z;
                        jobs.reserve((size_t)b*(size_t)tn);job_z.reserve((size_t)b*(size_t)tn);
                        for(int z=0;z<b;z++){
                            int self=self_tids[(size_t)qb+(size_t)z];
                            for(int c=0;c<tn;c++){
                                uint32_t tid=dom0+(uint32_t)c;
                                if(tid>=tdb.hdr->n_doms||!hlens[tid]||(int)tid==self)continue;
                                GpuJob j{};j.tid=tid;j.qslot=(uint32_t)z;j.admission=(uint32_t)c;j.qL=(uint32_t)qlens[z];j.tL=tdb.doms[tid].L;
                                j.block=0;j.q_res_off=qoff[z];j.t_res_off=tdb.doms[tid].res_off;
                                jobs.push_back(j);job_z.push_back(z);
                            }
                        }
                        total_pairs+=jobs.size();
                        for(const auto& j:jobs)total_cells+=(uint64_t)j.qL*j.tL*(opt.rev?2u:1u);
                        auto ts2a=std::chrono::steady_clock::now();
                        std::vector<SWResult> rs=execute_stage2_jobs(jobs,tdb,resident,chunk_cap_res,packst,stage2ws,s2ctx,gather_chunks);
                        for(size_t e=0;e<jobs.size();e++){
                            SWResult r=decode_stage2_result(rs[e],s2ctx.int8_prec,opt.rev,inv_sw_scale);
                            if(s2ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)jobs[e].qL*jobs[e].tL*(opt.rev?2u:1u);}
                            accs[(size_t)job_z[e]].add(DenseHit{0,jobs[e].tid,r.score});
                        }
                        auto ts2b=std::chrono::steady_clock::now();stage2_s+=std::chrono::duration<double>(ts2b-ts2a).count();
                    }
                    std::vector<std::vector<HitLite>> dense_groups((size_t)b);
                    for(int z=0;z<b;z++)dense_groups[(size_t)z]=accs[(size_t)z].finish();
                    run_rescore3d(dense_groups,qoff,qlens);
                    for(int z=0;z<b;z++)emit_group(qids[qb+z],std::move(dense_groups[(size_t)z]));
                    continue;
                }
                std::vector<uint16_t> qe((size_t)b*D0);
                for(int z=0;z<b;z++)memcpy(qe.data()+(size_t)z*D0,qdb.tier0_fp16+(size_t)qids[qb+z]*D0,(size_t)D0*sizeof(uint16_t));
                memcpy_h2d(selector.qemb.p,qe.data(),qe.size()*sizeof(uint16_t),&mem);
                memcpy_h2d(selector.self.p,self_tids.data()+qb,(size_t)b*sizeof(int),&mem);
                selector.reset_batch(b);
                DenseAccumulator acc(opt.sort_hits,opt.rescore3d?0:opt.max_out,tdb.hdr->n_alignable);
                std::vector<uint64_t> tilekeys;std::vector<uint32_t> tilevals;
                for(uint32_t dom0=0;dom0<tdb.hdr->n_doms;dom0+=(uint32_t)max_tile_domains){
                    int tn=(int)std::min<uint32_t>((uint32_t)max_tile_domains,tdb.hdr->n_doms-dom0);
                    const uint16_t* tgt=tile_pointer(dom0,tn);
                    auto ts1a=std::chrono::steady_clock::now();
                    selector.process_tile(blas,tgt,d_tlen.as<uint32_t>(),tn,b,dom0,opt.exact_stage1,gemm_s,select_s);
                    selector.download_tile(b,tn,tilekeys,tilevals);
                    auto ts1b=std::chrono::steady_clock::now();stage1_s+=std::chrono::duration<double>(ts1b-ts1a).count();
                    std::vector<GpuJob> jobs;std::vector<uint64_t> jobkeys;
                    for(int z=0;z<b;z++){
                        size_t row=(size_t)z*(size_t)tn;
                        for(int c=0;c<tn;c++){
                            uint64_t s1key=tilekeys[row+(size_t)c];
                            if(s1key==UINT64_MAX)break;
                            uint32_t tid=tilevals[row+(size_t)c];
                            if(tid>=tdb.hdr->n_doms||tdb.doms[tid].L==0)continue;
                            GpuJob j{};j.tid=tid;j.qslot=(uint32_t)z;j.admission=(uint32_t)c;j.qL=(uint32_t)qlens[z];j.tL=tdb.doms[tid].L;
                            j.block=0;j.q_res_off=qoff[z];j.t_res_off=tdb.doms[tid].res_off;
                            jobs.push_back(j);jobkeys.push_back(s1key);
                        }
                    }
                    total_pairs+=jobs.size();
                    for(const auto& j:jobs)total_cells+=(uint64_t)j.qL*j.tL*(opt.rev?2u:1u);
                    auto ts2a=std::chrono::steady_clock::now();
                    std::vector<SWResult> rs=execute_stage2_jobs(jobs,tdb,resident,chunk_cap_res,packst,stage2ws,s2ctx,gather_chunks);
                    for(size_t e=0;e<jobs.size();e++){
                        SWResult r=decode_stage2_result(rs[e],s2ctx.int8_prec,opt.rev,inv_sw_scale);
                        if(s2ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)jobs[e].qL*jobs[e].tL*(opt.rev?2u:1u);}
                        acc.add(DenseHit{jobkeys[e],jobs[e].tid,r.score});
                    }
                    auto ts2b=std::chrono::steady_clock::now();stage2_s+=std::chrono::duration<double>(ts2b-ts2a).count();
                }
                std::vector<std::vector<HitLite>> dense_one(1);
                dense_one[0]=acc.finish();
                run_rescore3d(dense_one,qoff,qlens);
                emit_group(qids[qb],std::move(dense_one[0]));
                continue;
            }

            std::vector<uint64_t> candkeys;std::vector<uint32_t> cand;std::vector<int> candcnt;
            auto ts1a=std::chrono::steady_clock::now();
            if(Ksel>0||dump_diag_scores){
                DiagWindowMatrix qdiag_fwd,qdiag_rev;
                uint64_t qdiag_rows=0;
                if(diag_mode){
                    std::vector<DiagDomMeta> qmeta;
                    diag_make_query_metas(qoff,qlens,opt.diag_w,opt.diag_qstride,qmeta,qdiag_rows);
                    diag_prepare_query_matrix(d_qpack.as<PackedResidue>(),qph,false,qoff,qlens,qmeta,qdiag_rows,blas,diagrt,opt,mem,qdiag_fwd);
                    if(opt.diag_rev)diag_prepare_query_matrix(d_qpack.as<PackedResidue>(),qph,true,qoff,qlens,qmeta,qdiag_rows,blas,diagrt,opt,mem,qdiag_rev);
                    auto gt0=std::chrono::steady_clock::now();
                    auto groups=diag_pack_groups(b,diag_ws.q_group_rows,diag_ws.q_group_count,opt.diag_w,
                                                [&](int i){return qmeta[i];},[](int,int){return true;});
                    DiagHostGroups long_queries;
                    auto& fallback=groups.fallback;
                    fallback.erase(std::remove_if(fallback.begin(),fallback.end(),[&](int qi){
                        const auto& m=qmeta[qi];
                        // At most 4096 windows, so the grouped path always fits int32 bins.
                        if(!m.nwin||m.L>DIAG_LONGQ_MAX_LEN)return false;
                        DiagGroup group{};
                        group.domain_begin=qi;
                        group.win_begin=m.win_begin;
                        group.count=1;
                        group.windows=m.nwin;
                        group.win_end[0]=m.nwin;
                        group.extent_end[0]=diag_span_offset(m.L,opt.diag_w);
                        long_queries.groups.push_back(group);
                        return true;
                    }),fallback.end());
                    query_groups.upload(groups,nullptr,mem);
                    longq_groups.upload(long_queries,nullptr,mem);
                    diagrt.build_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-gt0).count();
                    diagrt.query_windows+=qdiag_rows*(uint64_t)(opt.diag_rev?2:1);
                }else{
                    std::vector<uint16_t> qe((size_t)b*D0);
                    for(int z=0;z<b;z++)memcpy(qe.data()+(size_t)z*D0,qdb.tier0_fp16+(size_t)qids[qb+z]*D0,(size_t)D0*sizeof(uint16_t));
                    memcpy_h2d(selector.qemb.p,qe.data(),qe.size()*sizeof(uint16_t),&mem);
                }
                memcpy_h2d(selector.self.p,self_tids.data()+qb,(size_t)b*sizeof(int),&mem);
                selector.reset_batch(b);
                if(diag_mode){
                    auto score_tile=[&](size_t i){
                        const auto& tile=diag_stage1_tiles[i];
                        uint32_t dom0=tile.dom0;
                        int tn=tile.domains;
                        if(!diag_index_resident){
                            auto bt0=std::chrono::steady_clock::now();
                            if(load_diag_index)mapped_index.upload(tile,tile_index,mem);
                            else{
                                if(tile.residues)
                                    upload_pack_range(tdb,tile.res_begin,tile.residues,packst,d_tpack.as<PackedResidue>(),&mem,opt.low_host_ram);
                                diag_build_target_tile(tdb,tile,d_tpack.as<PackedResidue>(),0,0,0,diagrt.signs.as<uint32_t>(),
                                                       opt,mem,tile_index);
                            }
                            tile_groups.upload(streaming_target_groups[i],tile_index.scales.as<float>(),mem);
                            CUDA_CHECK(cudaDeviceSynchronize());
                            diagrt.index_bytes=tile_index.bytes+tile_groups.groups.bytes+
                                               tile_groups.fallback.bytes+tile_groups.rcp.bytes;
                            diagrt.build_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-bt0).count();
                        }
                        diagrt.kernel_s+=diag_score_tile(qdiag_fwd,qdiag_rev,diag_index_resident?diag_target_index:tile_index,
                                                        diag_index_resident?dom0:0,tn,b,selector.ldc,opt,query_groups,longq_groups,
                                                        diag_index_resident?resident_target_groups[i]:tile_groups,diag_ws,
                                                        selector.scores.as<float>(),diagrt.longq_grouped_pairs);
                        if(load_diag_index&&diag_first_tile_s==0.0)
                            diag_first_tile_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-index_open_start).count();
                    };
                    if(opt.diag_znorm){
                        CUDA_CHECK(cudaMemset(norm_moments.p,0,(size_t)b*sizeof(DiagRowMoments)));
                        memcpy_h2d(norm_self.p,diag_self_tids.data()+qb,(size_t)b*sizeof(int),&mem);
                        for(size_t i=0;i<diag_stage1_tiles.size();i++){
                            const auto& tile=diag_stage1_tiles[i];
                            score_tile(i);
                            diag_znorm_accumulate<<<b,256>>>(selector.scores.as<float>(),d_tlen.as<uint32_t>(),
                                norm_self.as<int>(),tile.dom0,tile.domains,selector.ldc,norm_moments.as<DiagRowMoments>());
                            CUDA_CHECK(cudaGetLastError());
                        }
                    }
                    for(size_t i=0;i<diag_stage1_tiles.size();i++){
                        const auto& tile=diag_stage1_tiles[i];
                        const auto dom0=tile.dom0;
                        const int tn=tile.domains;
                        score_tile(i);
                        if(opt.diag_znorm){
                            diag_znorm_apply<<<dim3((tn+255)/256,b),256>>>(selector.scores.as<float>(),
                                d_tlen.as<uint32_t>(),dom0,tn,selector.ldc,norm_moments.as<DiagRowMoments>());
                            CUDA_CHECK(cudaGetLastError());
                        }
                        if(!diag_dump_host.empty()){
                            for(int z=0;z<b;z++){
                                memcpy_d2h(diag_dump_host.data()+((size_t)(qb+z)*(size_t)tdb.hdr->n_doms+(size_t)dom0),
                                           selector.scores.as<float>()+(size_t)z*(size_t)selector.ldc,(size_t)tn*sizeof(float));
                            }
                        }
                        selector.select_tile(d_tlen.as<uint32_t>(),tn,b,dom0,select_s);
                    }
                }else{
                    for(uint32_t dom0=0;dom0<tdb.hdr->n_doms;dom0+=(uint32_t)max_tile_domains){
                        int tn=(int)std::min<uint32_t>((uint32_t)max_tile_domains,tdb.hdr->n_doms-dom0);
                        const uint16_t* tgt=tile_pointer(dom0,tn);
                        selector.process_tile(blas,tgt,d_tlen.as<uint32_t>(),tn,b,dom0,opt.exact_stage1,gemm_s,select_s);
                    }
                }
                if(Ksel==0)candcnt.assign((size_t)b,0);
                else if(opt.stage1_thresh_set||opt.stage1_only)selector.download_with_keys(b,candkeys,cand,candcnt);
                else selector.download(b,cand,candcnt);
            }else candcnt.assign((size_t)b,0);
            auto ts1b=std::chrono::steady_clock::now();stage1_s+=std::chrono::duration<double>(ts1b-ts1a).count();

            std::vector<GpuJob> jobs;
            std::vector<std::vector<HitLite>> batch_hits((size_t)b);
            for(int z=0;z<b;z++){
                int cnt=candcnt.empty()?0:candcnt[z];
                int admit_n=cnt;
                if(opt.stage1_thresh_set&&cnt>0){
                    const uint64_t* krow=candkeys.data()+(size_t)z*(size_t)Ksel;
                    int lo=0,hi=cnt;
                    while(lo<hi){
                        int mid=(lo+hi)>>1;
                        if(krow[mid]!=UINT64_MAX&&decode_stage1_key_score(krow[mid])>=opt.stage1_thresh)lo=mid+1;
                        else hi=mid;
                    }
                    int p_end=lo;
                    if(opt.stage1_max_k>0&&p_end>=opt.stage1_max_k)admit_n=opt.stage1_max_k;
                    else if(p_end>=opt.stage1_min_k)admit_n=p_end;
                    else admit_n=std::min(opt.stage1_min_k,cnt);
                }
                batch_hits[z].assign((size_t)admit_n,HitLite{});
                for(int c=0;c<admit_n;c++){
                    uint32_t tid=cand[(size_t)z*(size_t)Ksel+(size_t)c];
                    if(tid>=tdb.hdr->n_doms||tdb.doms[tid].L==0)continue;
                    batch_hits[z][c].tid=tid;
                    if(opt.stage1_only){
                        batch_hits[z][c].score=decode_stage1_key_score(candkeys[(size_t)z*Ksel+c]);
                    }else{
                        GpuJob j{};j.tid=tid;j.qslot=(uint32_t)z;j.admission=(uint32_t)c;j.qL=(uint32_t)qlens[z];j.tL=tdb.doms[tid].L;
                        j.block=0;j.q_res_off=qoff[z];j.t_res_off=tdb.doms[tid].res_off;
                        jobs.push_back(j);
                    }
                }
            }
            if(opt.low_host_ram&&((qb/batch_cap)&31)==31){
                qdb.f_feat.evict_all();qdb.f_rscale.evict_all();qdb.f_aa.evict_all();qdb.f_tier0.evict_all();
            }
            if(opt.stage1_only){
                for(int z=0;z<b;z++){
                    total_pairs+=batch_hits[z].size();
                    emit_group(qids[qb+z],std::move(batch_hits[z]));
                }
                continue;
            }
            total_pairs+=jobs.size();
            auto ts2a=std::chrono::steady_clock::now();
            if(opt.prune_rev){
                Stage2Context fctx=s2ctx;fctx.rev=false;
                std::vector<SWResult> frs=execute_stage2_jobs(jobs,tdb,resident,chunk_cap_res,packst,stage2ws,fctx,gather_chunks);
                std::vector<std::vector<PrunedCand>> orders((size_t)b);
                for(size_t e=0;e<jobs.size();e++){
                    SWResult r=decode_stage2_result(frs[e],s2ctx.int8_prec,false,inv_sw_scale);
                    total_cells+=(uint64_t)jobs[e].qL*jobs[e].tL;
                    if(s2ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)jobs[e].qL*jobs[e].tL;}
                    orders[(size_t)jobs[e].qslot].push_back(PrunedCand{jobs[e].tid,jobs[e].tL,jobs[e].t_res_off,r.score});
                }
                PrunedRevBatchOutput pr=finish_pruned_rev_batch(b,qlens,qoff,orders,tdb,resident,chunk_cap_res,packst,stage2ws,s2ctx,gather_chunks,
                                                                opt.max_out,inv_sw_scale,total_cells,replay_cells,fp32_fallbacks);
                rev_pairs_evaluated+=pr.evaluated;rev_pairs_pruned+=pr.pruned;
                for(int z=0;z<b;z++)batch_hits[(size_t)z]=std::move(pr.hits[(size_t)z]);
            }else{
                for(const auto& j:jobs)total_cells+=(uint64_t)j.qL*j.tL*(opt.rev?2u:1u);
                std::vector<SWResult> rs=execute_stage2_jobs(jobs,tdb,resident,chunk_cap_res,packst,stage2ws,s2ctx,gather_chunks);
                for(size_t e=0;e<jobs.size();e++){
                    SWResult r=decode_stage2_result(rs[e],s2ctx.int8_prec,opt.rev,inv_sw_scale);
                    if(s2ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)jobs[e].qL*jobs[e].tL*(opt.rev?2u:1u);}
                    int z=(int)jobs[e].qslot,adm=(int)jobs[e].admission;
                    if(adm<(int)batch_hits[z].size())batch_hits[z][adm].score=r.score;
                }
            }
            auto ts2b=std::chrono::steady_clock::now();stage2_s+=std::chrono::duration<double>(ts2b-ts2a).count();
            run_rescore3d(batch_hits,qoff,qlens);
            for(int z=0;z<b;z++)emit_group(qids[qb+z],std::move(batch_hits[z]));
        }
    }

    // Closes the outputs and writes the timing JSON. Returns 0 or 1.
    int finish_run(){
        const MmapDB& qdb=*qdbp;
        outwr.close();
        std::string q_fingerprint,t_fingerprint;
        std::string q_identity,t_identity;
        if(opt.stage1_only){
            t_fingerprint=csr_db_meta_checksum(tdb);
            q_fingerprint=(&qdb==&tdb||opt.q_input==opt.t_prefix)?t_fingerprint:csr_db_meta_checksum(qdb);
        }else if(binwr.active()&&!opt.rescore3d){
            t_identity=csr_db_identity(tdb,opt.conf_weight);
            q_identity=(&qdb==&tdb)?t_identity:csr_db_identity(qdb,opt.conf_weight);
        }
        binwr.close_and_write_meta(opt,tdb.hdr->n_doms,tdb.hdr->n_alignable,q_fingerprint,t_fingerprint,q_identity,t_identity);
        if(dump_diag_scores){
            FILE* df=fopen(opt.diag_dump_scores.c_str(),"wb");
            if(!df){std::cerr<<"ERROR: cannot write --diag-dump-scores '"<<opt.diag_dump_scores<<"'\n";return 1;}
            char magic[8]={'D','I','A','G','S','C','1',0};
            uint64_t nq64=(uint64_t)Q_cnt,nt64=(uint64_t)tdb.hdr->n_doms;
            bool ok=fwrite(magic,1,8,df)==8&&fwrite(&nq64,8,1,df)==1&&fwrite(&nt64,8,1,df)==1&&
                     fwrite(diag_dump_host.data(),sizeof(float),diag_dump_host.size(),df)==diag_dump_host.size();
            if(fclose(df)!=0)ok=false;
            if(!ok){std::cerr<<"ERROR: failed writing --diag-dump-scores '"<<opt.diag_dump_scores<<"'\n";return 1;}
        }

        auto tdone=Clock::now();
        double mmap_s=std::chrono::duration<double>(t_mmap_done-t_cli_start).count(),total_s=std::chrono::duration<double>(tdone-t_cli_start).count();
        double gcups=stage2_kernel_s>0?(double)total_cells/(1e9*stage2_kernel_s):0.0;
        if(!opt.timing_json.empty()){
            int rv=0,dv=0,cv=0;cudaRuntimeGetVersion(&rv);cudaDriverGetVersion(&dv);cublasGetVersion(blas,&cv);
            std::ofstream jf(opt.timing_json);
            if(!jf){std::cerr<<"ERROR: cannot open timing json '"<<opt.timing_json<<"'\n";return 1;}
            jf<<std::setprecision(9)
              <<"{\n  \"mode\": \"gpu_search\",\n  \"prec\": \""<<opt.prec<<"\",\n"
              <<"  \"n_targets\": "<<tdb.hdr->n_doms<<",\n  \"n_alignable_targets\": "<<tdb.hdr->n_alignable<<",\n  \"n_queries\": "<<Q_cnt<<",\n"
              <<"  \"topk\": "<<(opt.dense||opt.stage1_thresh_set?0:opt.topk)<<",\n  \"dense\": "<<(opt.dense?"true":"false")<<",\n"
              <<"  \"stage1_thresh_enabled\": "<<(opt.stage1_thresh_set?"true":"false")<<",\n"
              <<"  \"stage1_thresh\": ";write_json_stage1_thresh(jf,opt);jf<<",\n"
              <<"  \"stage1_min_k\": "<<opt.stage1_min_k<<",\n  \"stage1_max_k\": "<<opt.stage1_max_k<<",\n"
              <<"  \"out_bin\": \""<<json_escape(opt.out_bin_prefix)<<"\",\n  \"low_host_ram\": "<<(opt.low_host_ram?"true":"false")<<",\n"
              <<"  \"max_out\": "<<opt.max_out<<",\n"
              <<"  \"total_pairs\": "<<total_pairs<<",\n  \"mean_stage1_cands_per_query\": "<<(Q_cnt?(double)total_pairs/Q_cnt:0.0)<<",\n"
              <<"  \"mean_emitted_per_query\": "<<(Q_cnt?(double)total_emitted/Q_cnt:0.0)<<",\n  \"fp32_fallbacks\": "<<fp32_fallbacks<<",\n"
              <<"  \"csls\": 0.0,\n  \"cos_scale\": "<<opt.cos_scale<<",\n  \"cos_shift\": "<<opt.cos_shift<<",\n  \"aa_weight\": "<<opt.aa_weight<<",\n"
              <<"  \"comp_bias_scale\": "<<opt.comp_bias_scale<<",\n  \"gap_open\": "<<opt.gap_open<<",\n  \"gap_extend\": "<<opt.gap_extend<<",\n"
              <<"  \"rev\": "<<(opt.rev?"true":"false")<<",\n  \"comp_bias\": "<<(opt.comp_bias?"true":"false")<<",\n  \"rescore3d\": "<<(opt.rescore3d?"true":"false")<<",\n  \"rescore3d_mode\": \""<<(!opt.rescore3d?"none":(opt.rescore3d_legacy?"legacy_tmalign_lddt":"mit_tm_ms_lrlddt"))<<"\",\n  \"tm_fast1\": "<<(opt.tm_fast1?"true":"false")<<",\n  \"pairs3d\": "<<pairs3d<<",\n  \"stage3_s\": "<<stage3_s<<",\n  \"exact_stage1\": "<<(opt.exact_stage1?"true":"false")<<",\n"
              <<"  \"mmap_open_s\": "<<mmap_s<<",\n  \"stage1_s\": "<<stage1_s<<",\n  \"stage2_s\": "<<stage2_s<<",\n  \"tsv_write_s\": "<<write_s<<",\n"
              <<"  \"internal_total_s\": "<<total_s<<",\n  \"ms_per_query\": "<<(Q_cnt?1000.0*total_s/Q_cnt:0.0)<<",\n  \"internal_ms_per_query\": "<<(Q_cnt?1000.0*total_s/Q_cnt:0.0)<<",\n"
              <<"  \"stage1_ms_per_query\": "<<(Q_cnt?1000.0*stage1_s/Q_cnt:0.0)<<",\n  \"stage2_ms_per_query\": "<<(Q_cnt?1000.0*stage2_s/Q_cnt:0.0)<<",\n"
              <<"  \"gpu_name\": \""<<prop.name<<"\",\n  \"gpu_sm\": \""<<prop.major<<prop.minor<<"\",\n  \"cuda_runtime_version\": "<<rv<<",\n"
              <<"  \"cuda_driver_version\": "<<dv<<",\n  \"cublas_version\": "<<cv<<",\n  \"residency_mode\": \""<<(resident?"resident":diag_index_resident?"diag_index_resident":"streaming")<<"\",\n"
              <<"  \"tier0_resident\": "<<(tier0_resident?"true":"false")<<",\n  \"target_blocks\": "<<nstage1_tiles<<",\n  \"nstage1_tiles\": "<<nstage1_tiles<<",\n  \"stage2_gather_chunks\": "<<gather_chunks<<",\n"
              <<"  \"feat55_device\": "<<(packst.f55.cap?"true":"false")<<",\n  \"feat55_device_residues\": "<<packst.f55.residues<<",\n"
              <<"  \"feat55_host_fill_s\": "<<packst.f55.host_fill_s<<",\n"
              <<"  \"max_block_bytes\": "<<block_budget<<",\n  \"batch_q_actual\": "<<batch_cap<<",\n"
              <<"  \"total_cells\": "<<total_cells<<",\n  \"fp32_replay_cells\": "<<replay_cells<<",\n  \"gcups\": "<<gcups<<",\n"
              <<"  \"stage1_mode\": \""<<opt.stage1_mode<<"\",\n"
              <<"  \"conf_weight\": "<<(opt.conf_weight?"true":"false")<<",\n"
              <<"  \"conf_weight_scope\": \""<<(opt.stage1_only?"stage1":"stage1+stage2")<<"\",\n"
              <<"  \"diag_w\": "<<opt.diag_w<<",\n  \"diag_d\": "<<opt.diag_d<<",\n  \"diag_qstride\": "<<opt.diag_qstride<<",\n  \"diag_tstride\": "<<opt.diag_tstride<<",\n"
              <<"  \"diag_tau\": "<<opt.diag_tau<<",\n  \"diag_band\": "<<opt.diag_band<<",\n  \"diag_rev\": "<<opt.diag_rev<<",\n  \"diag_seed\": "<<opt.diag_seed<<",\n"
              <<"  \"diag_bits\": "<<opt.diag_bits<<",\n  \"diag_top2_band\": "<<opt.diag_top2_band<<",\n"
              <<"  \"diag_null\": \""<<(opt.diag_empirical?"empirical":"gaussian")<<"\",\n"
              <<"  \"diag_query_mode\": \""<<(opt.diag_ternary?"ternary":"1bit")<<"\",\n"
              <<"  \"diag_reducer\": \""<<(opt.diag_top3?"top3":"top2")<<"\",\n"
              <<"  \"diag_build_s\": "<<diagrt.build_s<<",\n  \"diag_null_s\": "<<diagrt.null_s<<",\n  \"diag_kernel_s\": "<<diagrt.kernel_s<<",\n"
              <<"  \"stage1_only\": "<<(opt.stage1_only?"true":"false")<<",\n"
              <<"  \"diag_znorm\": "<<(opt.diag_znorm?"true":"false")<<",\n"
              <<"  \"diag_index_file_bytes\": "<<diag_index_file_bytes<<",\n"
              <<"  \"diag_index_open_s\": "<<diag_index_open_s<<",\n"
              <<"  \"diag_trust_sidecars\": "<<(opt.diag_trust_sidecars?"true":"false")<<",\n"
              <<"  \"diag_index_verify_s\": "<<mapped_index.verify_s<<",\n"
              <<"  \"diag_index_first_upload_s\": "<<mapped_index.first_transfer_s<<",\n"
              <<"  \"diag_first_tile_s\": "<<diag_first_tile_s<<",\n"
              <<"  \"diag_index_transfer_s\": "<<mapped_index.transfer_s<<",\n"
              <<"  \"diag_index_resident\": "<<(diagrt.index_resident?"true":"false")<<",\n  \"diag_index_bytes\": "<<diagrt.index_bytes<<",\n"
              <<"  \"diag_target_windows\": "<<diagrt.target_windows<<",\n  \"diag_query_windows\": "<<diagrt.query_windows<<",\n"
              <<"  \"diag_longq_grouped_pairs\": "<<diagrt.longq_grouped_pairs<<",\n"
              <<"  \"diag_null_n_targets\": "<<diagrt.nullmom.ntargets<<",\n  \"diag_null_n_windows\": "<<diagrt.nullmom.nwindows<<",\n"
              <<"  \"stage1_gemm_s\": "<<(diag_mode?diagrt.kernel_s:gemm_s)<<",\n  \"stage1_select_s\": "<<select_s<<",\n  \"stage2_kernel_s\": "<<stage2_kernel_s<<",\n"
              <<"  \"stage2_fp32_replay_s\": "<<fp32_replay_s<<",\n  \"kernel_version\": \""<<((resolved_kernel==2&&v2_kernel_batches>0)?"v2_mma_dpx":"v1")<<"\",\n"
              <<"  \"v2_suspect_reruns\": "<<v2_suspect_reruns<<",\n  \"v2_kernel_batches\": "<<v2_kernel_batches<<",\n"
              <<"  \"prune_rev\": "<<(opt.prune_rev?"true":"false")<<",\n  \"rev_pairs_evaluated\": "<<rev_pairs_evaluated<<",\n"
              <<"  \"rev_pairs_pruned\": "<<rev_pairs_pruned<<",\n  \"shard_id\": "<<opt.shard_id<<",\n  \"num_shards\": "<<opt.num_shards<<",\n"
              <<"  \"db_load_s\": "<<db_load_s<<",\n  \"peak_device_bytes\": "<<mem.peak<<",\n  \"h2d_bytes\": "<<mem.h2d;
            if(serve)jf<<",\n  \"serve\": true,\n  \"total_s\": "<<total_s;
            jf<<"\n}\n";
            jf.flush();
            if(!jf){std::cerr<<"ERROR: failed writing timing json '"<<opt.timing_json<<"'\n";return 1;}
        }
        return 0;
    }

    int run_search_once(){
        set_mode_flags();
        if(!tdb.open(opt.t_prefix,need_tier0,opt.rescore3d||diag_index_coordinate_bound(opt.diag_load_index),need_residues))return 1;
        if(diag_mode&&tdb.compact_features&&opt.diag_save_index.empty()&&!load_diag_index){
            opt.diag_load_index=opt.t_prefix+".diagidx";
            load_diag_index=true;
        }
        if(opt.conf_weight&&!tdb.open_confidence(opt.t_prefix))return 1;
        if(!open_queries(opt.q_input))return 1;
        if(opt.rescore3d&&opt.conf_weight){
            std::cerr<<"ERROR: GPU --rescore3d does not support non-unit --conf-weight\n";
            return 1;
        }
        init_scoring_tables();
        if(!collect_queries(opt.q_input))return 1;
        try{
            check_target_dims();
            check_query_dims();
            open_diag_index();
            open_outputs();
            init_device();
            plan();
            setup_target();
            ensure_query_buffers();
            setup_query_workspace();
            make_contexts();
            run_batches();
            return finish_run();
        }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
    }

    // ---- serve ----

    int serve_init(){
        serve=true;
        set_mode_flags();
        // Always map CA and size the 3D buffers so each SEARCH can choose rescore3d.
        opt.rescore3d=true;
        if(!tdb.open(opt.t_prefix,false,true,true))return 1;
        if(opt.conf_weight&&!tdb.open_confidence(opt.t_prefix))return 1;
        init_scoring_tables();
        try{
            check_target_dims();
            open_diag_index();
            init_device();
            // Plan VRAM for one full batch of the longest target length.
            synth_qlen=std::max(1u,tdb.hdr->max_L);
            Q_cnt=opt.batch_q_set?opt.batch_q:512;
            plan();
            if(!diag_index_resident)throw std::runtime_error("serve requires the diag index resident in VRAM");
            serve_tile_domains=max_tile_domains;
            setup_target();
            ensure_query_buffers();
            CUDA_CHECK(cudaDeviceSynchronize());
            // The resident diag index no longer needs its file mapping.
            mapped_index.file.evict_all();
            mapped_index.file.close_map();
            synth_qlen=0;Q_cnt=0;
            return 0;
        }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
    }

    // Brings the resident target groups to the current diag workspace plan.
    void ensure_target_groups(){
        const GroupKey key{diag_ws.q_extent_cap,diag_ws.q_group_count,diag_ws.grouped_bins};
        if(key==target_group_key)return;
        GroupSet parked;
        parked.key=target_group_key;
        parked.groups=std::move(resident_target_groups);
        parked.last_use=++group_use_clock;
        resident_target_groups.clear();
        target_group_key={-1,-1,-1};
        group_cache.push_back(std::move(parked));
        auto hit=std::find_if(group_cache.begin(),group_cache.end(),[&](const GroupSet& g){return g.key==key;});
        if(hit!=group_cache.end()){
            resident_target_groups=std::move(hit->groups);
            group_cache.erase(hit);
            target_group_key=key;
            diagrt.index_bytes=diag_target_index.bytes;
            for(const auto& g:resident_target_groups)diagrt.index_bytes+=g.groups.bytes+g.fallback.bytes+g.rcp.bytes;
        }else{
            const auto t0=Clock::now();
            build_target_groups(nullptr);
            std::cerr<<"serve: packed target groups for diag plan ("<<key[0]<<", "<<key[1]<<", "<<key[2]<<") in "
                     <<std::fixed<<std::setprecision(1)<<1000.0*std::chrono::duration<double>(Clock::now()-t0).count()
                     <<" ms\n"<<std::defaultfloat<<std::flush;
        }
        while(group_cache.size()>group_cache_max){
            auto oldest=std::min_element(group_cache.begin(),group_cache.end(),
                [](const GroupSet& a,const GroupSet& b){return a.last_use<b.last_use;});
            group_cache.erase(oldest);
        }
    }

    void serve_search(const Options& base,const std::string& q_input,const std::string& hits_tsv,
                      const std::string& timing_json,int topk,int max_out,bool rescore3d){
        if(detached)throw std::runtime_error("DB is detached; send REOPEN first");
        t_cli_start=Clock::now();
        opt=base;
        opt.q_input=q_input;opt.out_path=hits_tsv;opt.timing_json=timing_json=="-"?std::string():timing_json;
        opt.topk=topk;opt.topk_set=true;opt.max_out=max_out;opt.maxout_set=true;opt.rescore3d=rescore3d;
        if(opt.rescore3d&&!opt.rev)throw std::runtime_error("rescore3d=1 requires the daemon to run with --rev");
        struct Cleanup{
            SearchEngine& e;
            ~Cleanup(){e.outwr.abandon();e.qdb_sep.close_all(false);e.qdbp=nullptr;e.qids.clear();e.self_tids.clear();e.Q_cnt=0;}
        } cleanup{*this};
        if(!open_queries(q_input))throw std::runtime_error("cannot open query DB '"+q_input+"'");
        if(opt.rescore3d&&opt.conf_weight)
            throw std::runtime_error("rescore3d=1 does not support non-unit --conf-weight");
        if(!collect_queries(q_input))throw std::runtime_error("cannot read query input '"+q_input+"'");
        check_query_dims();
        compute_ksel();
        batch_cap=initial_batch_cap();
        if(!opt.batch_q_set)batch_cap=diag_default_batch_cap();
        compute_qmaxL();
        fixed_bytes(batch_cap);
        if(max_tile_domains!=serve_tile_domains)
            throw std::runtime_error("query batch changes the resident Stage-1 tile plan");
        if(max_qwindows>UINT32_MAX)throw std::runtime_error("diag query batch exceeds uint32 window offsets");
        reset_run_stats();
        ensure_query_buffers();
        if(Q_cnt>0)ensure_target_groups();
        setup_query_workspace();
        make_contexts();
        open_outputs();
        run_batches();
        if(finish_run()!=0)throw std::runtime_error("failed writing outputs");
    }

    void detach(){
        if(detached)return;
        CUDA_CHECK(cudaDeviceSynchronize());
        qdb_sep.close_all(false);
        tdb_reopen=tdb.reopen_info(opt.t_prefix);
        // REOPEN must find the files the resident index was built from, not merely the ones
        // open at DETACH time (an in-place rewrite before DETACH changes their mtime/ctime).
        if(have_startup_stamp)tdb_reopen.stamp=tdb_startup_stamp;
        packst.invalidate_gathers();
        cast.gathered_tids.clear();
        tdb.close_all(true);
        detached=true;
    }

    void reopen(){
        if(!detached)return;
        tdb.reopen_fast(tdb_reopen);
        detached=false;
    }
};

static int run_search(int argc,char** argv){
    auto engine=std::make_unique<SearchEngine>();
    engine->t_cli_start=std::chrono::steady_clock::now();
    int prc=0;
    if(!parse_options(argc,argv,engine->opt,prc))return prc;
    return engine->run_search_once();
}

static std::string serve_sanitize(const std::string& s){
    std::string out;out.reserve(s.size());
    for(unsigned char c:s)out.push_back(c<0x20||c==0x7f?' ':(char)c);
    return out;
}

static std::vector<std::string> serve_split_tabs(const std::string& line){
    std::vector<std::string> out;
    size_t pos=0;
    for(;;){
        size_t tab=line.find('\t',pos);
        out.push_back(line.substr(pos,tab==std::string::npos?std::string::npos:tab-pos));
        if(tab==std::string::npos)break;
        pos=tab+1;
    }
    return out;
}

static long serve_status_kb(const char* key){
    std::ifstream in("/proc/self/status");
    std::string line;
    const size_t n=std::strlen(key);
    while(std::getline(in,line))
        if(line.compare(0,n,key)==0)return std::strtol(line.c_str()+n,nullptr,10);
    return -1;
}

// Persistent daemon. stdout carries only protocol lines; everything else,
// including any library output, goes to stderr.
static int run_serve(int argc,char** argv){
    const auto t0=std::chrono::steady_clock::now();
    Options base;int prc=0;
    if(!parse_options(argc,argv,base,prc,false,true))return prc;
    std::cout.flush();std::fflush(stdout);
    const int proto_fd=::dup(STDOUT_FILENO);
    if(proto_fd<0||::dup2(STDERR_FILENO,STDOUT_FILENO)<0){std::cerr<<"ERROR: cannot redirect stdout\n";return 1;}
    ::fcntl(proto_fd,F_SETFD,FD_CLOEXEC);
    auto reply=[&](const std::string& msg){
        std::string line=msg+"\n";
        const char* p=line.data();size_t left=line.size();
        while(left){
            ssize_t n=::write(proto_fd,p,left);
            if(n<0&&errno==EINTR)continue;
            if(n<=0)throw std::runtime_error("protocol write failed");
            p+=n;left-=(size_t)n;
        }
    };
    auto engine=std::make_unique<SearchEngine>();
    SearchEngine& eng=*engine;
    eng.opt=base;
    eng.t_cli_start=t0;
    if(int rc=eng.serve_init())return rc;
    eng.tdb_startup_stamp=eng.tdb.reopen_info(base.t_prefix).stamp;
    eng.have_startup_stamp=true;
    const double startup_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
    std::cerr<<std::fixed<<std::setprecision(3)
             <<"serve: ready in "<<startup_s<<" s (diag index "<<(eng.diagrt.index_bytes>>20)<<" MiB resident on GPU "
             <<base.gpu<<", "<<eng.diag_stage1_tiles.size()<<" tiles, stage-2 "<<(eng.resident?"resident":"streaming")
             <<", VmRSS "<<serve_status_kb("VmRSS:")<<" kB, VmHWM "<<serve_status_kb("VmHWM:")<<" kB)\n"<<std::flush;
    try{
        reply("READY");
        std::string line;
        while(std::getline(std::cin,line)){
            if(!line.empty()&&line.back()=='\r')line.pop_back();
            if(line.empty())continue;
            const auto f=serve_split_tabs(line);
            const std::string& cmd=f[0];
            try{
                if(cmd=="PING"){reply("PONG");}
                else if(cmd=="QUIT"){reply("OK");break;}
                else if(cmd=="DETACH"){eng.detach();reply("OK");}
                else if(cmd=="REOPEN"){eng.reopen();reply("OK");}
                else if(cmd=="SEARCH"){
                    if(eng.detached){reply("ERR\tDB is detached; send REOPEN first");continue;}
                    if(f.size()!=7)throw std::runtime_error("SEARCH expects 6 tab-separated fields: qdb hits_tsv timing_json topk max_out rescore3d");
                    int topk=0,max_out=0;
                    if(!parse_int_strict(f[4],topk)||topk<1)throw std::runtime_error("invalid topk '"+f[4]+"'");
                    if(!parse_int_strict(f[5],max_out)||max_out<0)throw std::runtime_error("invalid max_out '"+f[5]+"'");
                    if(f[6]!="0"&&f[6]!="1")throw std::runtime_error("rescore3d must be 0 or 1");
                    if(f[1].empty()||f[2].empty()||f[3].empty())throw std::runtime_error("empty SEARCH path");
                    eng.serve_search(base,f[1],f[2],f[3],topk,max_out,f[6]=="1");
                    reply("OK");
                }else reply("ERR\tunknown command");
            }catch(const std::exception& e){
                std::cerr<<"ERROR: "<<e.what()<<"\n"<<std::flush;
                reply("ERR\t"+serve_sanitize(e.what()));
            }
        }
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
    return 0;
}

// feat55-parity <compact_prefix> <reference_prefix> [--gpu N] [--max-report N] [--repeat N] [--cpu-check]
// Runs the production device featurizer on every domain of a compact gallery and compares the
// packed rows with a reference .feat_u8/.rscale_f32 byte for byte (alignable domains only, like
// tests/feat55_parity.cpp; non-alignable rows are reported separately). --cpu-check also
// recomputes every domain with the host featurizer and compares it with the device rows.
static int run_feat55_parity(int argc,char** argv){
    if(argc<4){std::cerr<<"usage: sw_fast_0p_gpu feat55-parity <compact_prefix> <reference_prefix> [--gpu N] [--max-report N] [--repeat N]\n";return 1;}
    const std::string cpre=argv[2],rpre=argv[3];
    int gpu=0,max_report=10,repeat=1;
    bool cpu_check=false;
    for(int i=4;i<argc;i++){
        std::string a=argv[i];
        if(a=="--cpu-check"){cpu_check=true;continue;}
        if(i+1>=argc){std::cerr<<"ERROR: missing value for "<<a<<"\n";return 1;}
        if(a=="--gpu")gpu=std::atoi(argv[++i]);
        else if(a=="--max-report")max_report=std::atoi(argv[++i]);
        else if(a=="--repeat")repeat=std::max(1,std::atoi(argv[++i]));
        else{std::cerr<<"ERROR: unknown option "<<a<<"\n";return 1;}
    }
    try{
        CUDA_CHECK(cudaSetDevice(gpu));
        cudaDeviceProp prop{};CUDA_CHECK(cudaGetDeviceProperties(&prop,gpu));
        MmapDB cdb,rdb;
        if(!cdb.open(cpre,false,false)||!rdb.open(rpre,false,false))return 1;
        if(!cdb.compact_features)throw std::runtime_error(cpre+" is not a compact gallery (it has .feat_u8)");
        if(rdb.compact_features)throw std::runtime_error(rpre+" has no reference .feat_u8/.rscale_f32");
        if(cdb.hdr->n_doms!=rdb.hdr->n_doms||cdb.hdr->total_res!=rdb.hdr->total_res||
           std::memcmp(cdb.doms,rdb.doms,(size_t)cdb.hdr->n_doms*sizeof(DomRec))!=0)
            throw std::runtime_error("compact and reference galleries have different domain tables");
        MemTracker mem;
        const uint64_t cap=std::min<uint64_t>(1u<<20,std::max<uint64_t>(1,cdb.hdr->total_res));
        GpuPackStaging st;st.init(&mem,cap,cdb.hdr->dim,cdb.conf_u8!=nullptr,&cdb);
        DevBuf d_out(&mem);d_out.reset((size_t)cap*sizeof(PackedResidue));
        std::vector<PackedResidue> h((size_t)cap);
        uint64_t doms=0,res=0,byte_bad=0,row_bad=0,rs_bad=0,bad_doms=0,other_bad=0,aa_bad=0;
        std::atomic<uint64_t> cpu_bytes{0},cpu_scales{0},cpu_doms{0};
        double dev_s=0.0;int reported=0;
        const uint32_t nd=cdb.hdr->n_doms;
        for(int rep=0;rep<repeat;rep++){
            const bool check=rep==repeat-1;
            for(uint32_t d0=0;d0<nd;){
                uint64_t res0=cdb.doms[d0].res_off,n=0;uint32_t d1=d0;
                while(d1<nd&&(cdb.doms[d1].L==0||n+cdb.doms[d1].L<=cap)){
                    if(cdb.doms[d1].L){if(!n)res0=cdb.doms[d1].res_off;n+=cdb.doms[d1].L;}
                    d1++;
                }
                if(d1==d0)throw std::runtime_error("domain longer than the parity slice");
                auto t0=std::chrono::steady_clock::now();
                if(n)upload_pack_range(cdb,res0,n,st,d_out.as<PackedResidue>(),&mem);
                CUDA_CHECK(cudaDeviceSynchronize());
                dev_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
                if(check&&n){
                    memcpy_d2h(h.data(),d_out.p,(size_t)n*sizeof(PackedResidue));
                    if(cpu_check)parallel_domains(d1-d0,n,[&](size_t k){
                        thread_local zerop_feat55::RowBuffer rb;
                        const uint32_t di=d0+(uint32_t)k;const DomRec& dr=cdb.doms[di];
                        if(!dr.L)return;
                        const auto rows=rb.get(cdb,di);
                        uint64_t nb=0,ns=0;
                        for(uint32_t r=0;r<dr.L;r++){
                            const PackedResidue& p=h[(size_t)(dr.res_off-res0)+r];
                            for(int f=0;f<zerop_feat55::DIM;f++)nb+=(uint8_t)(p.feat[f]+Q_INT8_MAX)!=rows.features[(size_t)r*zerop_feat55::DIM+f];
                            uint32_t a,b;std::memcpy(&a,&p.rscale,4);std::memcpy(&b,rows.scales+r,4);ns+=a!=b;
                        }
                        cpu_bytes+=nb;cpu_scales+=ns;cpu_doms+=(nb||ns);
                    },std::thread::hardware_concurrency());
                    for(uint32_t di=d0;di<d1;di++){
                        const DomRec& dr=cdb.doms[di];
                        if(!dr.L)continue;
                        const bool alignable=(dr.flags&1u)!=0;
                        uint64_t nb=0,nr=0,ns=0;
                        for(uint32_t r=0;r<dr.L;r++){
                            const PackedResidue& p=h[(size_t)(dr.res_off-res0)+r];
                            const uint8_t* ref=rdb.feat_u8+(size_t)(dr.res_off+r)*rdb.hdr->dim;
                            bool bad=false;
                            for(uint32_t k=0;k<rdb.hdr->dim;k++)if((uint8_t)(p.feat[k]+Q_INT8_MAX)!=ref[k]){nb++;bad=true;}
                            nr+=bad;
                            uint32_t a,b;std::memcpy(&a,&p.rscale,4);std::memcpy(&b,rdb.rscale_f32+dr.res_off+r,4);
                            ns+=a!=b;
                            aa_bad+=p.aa!=rdb.aa_code[dr.res_off+r];
                        }
                        if(!alignable){other_bad+=nb+ns;continue;}
                        doms++;res+=dr.L;byte_bad+=nb;row_bad+=nr;rs_bad+=ns;
                        if(nb||ns){
                            bad_doms++;
                            if(reported++<max_report)std::cout<<"BAD dom="<<di<<" name="<<cdb.dom_name(di)<<" L="<<dr.L
                                <<" byte_bad="<<nb<<" row_bad="<<nr<<" rs_bad="<<ns<<"\n";
                        }
                    }
                }
                d0=d1;
            }
        }
        std::cout<<"FEAT55_GPU_PARITY compact="<<cpre<<" reference="<<rpre<<" gpu=\""<<prop.name<<"\""
                 <<" domains="<<doms<<" residues="<<res<<" byte_mismatches="<<byte_bad<<" bad_rows="<<row_bad
                 <<" bad_domains="<<bad_doms<<" rscale_bitdiffs="<<rs_bad<<" aa_mismatches="<<aa_bad
                 <<" nonalignable_mismatches="<<other_bad<<" repeat="<<repeat
                 <<(cpu_check?" gpu_vs_cpu_byte_mismatches="+std::to_string(cpu_bytes.load())+" gpu_vs_cpu_rscale_bitdiffs="+
                    std::to_string(cpu_scales.load())+" gpu_vs_cpu_bad_domains="+std::to_string(cpu_doms.load()):std::string())
                 <<" seconds="<<dev_s<<" host_fill_s="<<st.f55.host_fill_s
                 <<" residues_per_sec="<<(dev_s>0?(double)cdb.hdr->total_res*repeat/dev_s:0.0)<<"\n";
        if(cpu_check&&(cpu_bytes||cpu_scales))return 3;
        return (byte_bad||rs_bad||aa_bad||doms!=cdb.hdr->n_alignable)?2:0;
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
}


struct ScoreCsrOptions {
    std::string db_prefix,in_prefix,out_prefix,reuse_prefix,timing_json,prec="int8",kernel="auto";
    float cos_scale=55.0f,cos_shift=-20.0f,gap_open=21.0f,gap_extend=2.1f,aa_weight=1.4f,comp_bias_scale=1.0f;
    int gpu=0,batch_q=64,in_topk=0,max_out=0,max_queries=0,shard_id=0,num_shards=1;
    bool rev=false,comp_bias=false,low_host_ram=false,union_reuse=false,conf_weight=false;
};

static bool parse_score_csr_args(int argc,char** argv,ScoreCsrOptions& o,int& rc){
    rc=0;
    if(argc<5){
        std::cerr<<"Usage: sw_fast_0p_gpu score-csr <db_prefix> <in_csr_prefix> <out_csr_prefix>\n"
                 <<"  [--reuse-sw-csr PREFIX] [--union-reuse] [--in-topk K] [--max-out M] [--max-queries N]\n"
                 <<"  [--cos-scale S] [--cos-shift B] [--gap-open G] [--gap-extend E] [--aa-weight W]\n"
                 <<"  [--rev] [--comp-bias] [--comp-bias-scale S] [--conf-weight] [--prec int8|fp32] [--kernel auto|v1|v2]\n"
                 <<"  [--batch-q B] [--gpu ID] [--low-host-ram] [--shard-id I] [--num-shards N] [--timing-json PATH]\n";
        rc=1;return false;
    }
    o.db_prefix=argv[2];o.in_prefix=argv[3];o.out_prefix=argv[4];
    for(int a=5;a<argc;a++){
        std::string arg=argv[a];
        auto need_s=[&](std::string& dst)->bool{if(a+1>=argc){std::cerr<<"ERROR: missing value for "<<arg<<"\n";rc=1;return false;}dst=argv[++a];return true;};
        auto need_i=[&](int& dst)->bool{if(a+1>=argc){std::cerr<<"ERROR: missing value for "<<arg<<"\n";rc=1;return false;}dst=std::stoi(argv[++a]);return true;};
        auto need_f=[&](float& dst)->bool{if(a+1>=argc){std::cerr<<"ERROR: missing value for "<<arg<<"\n";rc=1;return false;}dst=std::stof(argv[++a]);return true;};
        if(arg=="--reuse-sw-csr"){if(!need_s(o.reuse_prefix))return false;}
        else if(arg=="--union-reuse")o.union_reuse=true;
        else if(arg=="--in-topk"){if(!need_i(o.in_topk))return false;}
        else if(arg=="--max-out"){if(!need_i(o.max_out))return false;}
        else if(arg=="--max-queries"){if(!need_i(o.max_queries))return false;}
        else if(arg=="--cos-scale"){if(!need_f(o.cos_scale))return false;}
        else if(arg=="--cos-shift"){if(!need_f(o.cos_shift))return false;}
        else if(arg=="--gap-open"){if(!need_f(o.gap_open))return false;}
        else if(arg=="--gap-extend"){if(!need_f(o.gap_extend))return false;}
        else if(arg=="--aa-weight"){if(!need_f(o.aa_weight))return false;}
        else if(arg=="--comp-bias-scale"){if(!need_f(o.comp_bias_scale))return false;}
        else if(arg=="--prec"){if(!need_s(o.prec))return false;}
        else if(arg=="--kernel"){if(!need_s(o.kernel))return false;}
        else if(arg=="--batch-q"){if(!need_i(o.batch_q))return false;}
        else if(arg=="--gpu"){if(!need_i(o.gpu))return false;}
        else if(arg=="--shard-id"){if(!need_i(o.shard_id))return false;}
        else if(arg=="--num-shards"){if(!need_i(o.num_shards))return false;}
        else if(arg=="--timing-json"){if(!need_s(o.timing_json))return false;}
        else if(arg=="--rev")o.rev=true;
        else if(arg=="--comp-bias")o.comp_bias=true;
        else if(arg=="--low-host-ram")o.low_host_ram=true;
        else if(arg=="--conf-weight")o.conf_weight=true;
        else{std::cerr<<"ERROR: unknown score-csr option '"<<arg<<"'\n";rc=1;return false;}
    }
    if(o.batch_q<1||o.in_topk<0||o.max_out<0||o.max_queries<0){std::cerr<<"ERROR: invalid negative/zero count\n";rc=1;return false;}
    if(o.prec!="int8"&&o.prec!="fp32"){std::cerr<<"ERROR: --prec must be int8 or fp32\n";rc=1;return false;}
    if(o.kernel!="auto"&&o.kernel!="v1"&&o.kernel!="v2"){std::cerr<<"ERROR: --kernel must be auto|v1|v2\n";rc=1;return false;}
    if(o.union_reuse&&o.reuse_prefix.empty()){std::cerr<<"ERROR: --union-reuse requires --reuse-sw-csr\n";rc=1;return false;}
    return true;
}

// Raw scalar after "key": in a flat manifest (quotes stripped). False if the key is absent.
// Reused Stage-2 scores must come from the same scoring settings as the edges this run computes.
// Otherwise one output row would mix, e.g., unweighted and --conf-weight scores. Returns "" when
// the reuse manifest matches, else a description of the first mismatch.
static std::string score_csr_reuse_mismatch(const std::string& js,const ScoreCsrOptions& o,uint32_t n_targets,
                                            bool weighted_conf,const std::string& db_identity){
    std::string v;
    std::ostringstream why;
    if(!json_is(js,"format","0p_csr_f32_v1"))
        return "format (need Stage-2 SW scores in 0p_csr_f32_v1; 3D-rescored CSRs hold final 3D scores)";
    if(json_is(js,"stage1_only","true"))return "stage1_only (Stage-1 scores are not SW scores)";
    if(json_u64(js,"n_targets",UINT64_MAX)!=(uint64_t)n_targets){
        why<<"n_targets (reuse "<<json_u64(js,"n_targets",0)<<", db "<<n_targets<<")";return why.str();
    }
    auto num=[&](const char* key,float want)->bool{
        if(!json_scalar(js,key,v)){why<<key<<" (missing)";return false;}
        char* end=nullptr;double d=std::strtod(v.c_str(),&end);
        if(end==v.c_str()||!std::isfinite(d)||(float)d!=want){
            why<<std::setprecision(9)<<key<<" (reuse "<<v<<", requested "<<want<<")";return false;
        }
        return true;
    };
    // A missing boolean is false: older manifests predate the flag, and older binaries could not set it.
    auto flag=[&](const char* key,bool want)->bool{
        bool have=json_is(js,key,"true");
        if(have!=want){why<<key<<" (reuse "<<(have?"true":"false")<<", requested "<<(want?"true":"false")<<")";return false;}
        return true;
    };
    if(!json_scalar(js,"prec",v)||v!=o.prec){why<<"prec (reuse "<<(v.empty()?"missing":v)<<", requested "<<o.prec<<")";return why.str();}
    if(!num("csls",0.0f))return why.str();
    if(!num("cos_scale",o.cos_scale)||!num("cos_shift",o.cos_shift)||!num("aa_weight",o.aa_weight)||
       !num("gap_open",o.gap_open)||!num("gap_extend",o.gap_extend))return why.str();
    // conf_weight is the effective weighting (requested and a non-unit .conf_u8 present).
    if(!flag("rev",o.rev)||!flag("comp_bias",o.comp_bias)||!flag("conf_weight",weighted_conf))return why.str();
    if(o.comp_bias&&!num("comp_bias_scale",o.comp_bias_scale))return why.str();
    // The scores must come from this DB's contents. Manifests without an identity cannot be verified.
    for(const char* key:{"query_db_identity","target_db_identity"}){
        if(!json_scalar(js,key,v)){why<<key<<" (missing: the reuse CSR cannot be verified against this DB; rescore it)";return why.str();}
        if(v!=db_identity){why<<key<<" (reuse "<<v<<", db "<<db_identity<<")";return why.str();}
    }
    return {};
}

static int run_score_csr_mode(int argc,char** argv){
    auto t_start=std::chrono::steady_clock::now();
    ScoreCsrOptions opt;int rc=0;
    if(!parse_score_csr_args(argc,argv,opt,rc))return rc;
    try{
        {
            OutputPathGuard guard;
            guard.protect_csr(opt.in_prefix,"in_csr_prefix");
            guard.protect_csr(opt.reuse_prefix,"--reuse-sw-csr");
            guard.protect_db(opt.db_prefix,"DB",true);
            guard.check_csr(opt.out_prefix,"out_csr_prefix");
            guard.check_optional(opt.timing_json,"--timing-json");
        }
        if(opt.prec=="int8"){
            double sw_scale_d=16.0/(double)opt.gap_extend;
            double gs=std::round((double)opt.gap_open*sw_scale_d);
            if(!std::isfinite(gs)||gs<0.0||gs>3980.0)throw std::runtime_error("scaled gap_open exceeds int16 Farrar range");
            double max_bias=opt.comp_bias?(2.0*std::fabs((double)opt.comp_bias_scale)*(5.3*(double)opt.aa_weight)+2.0):0.0;
            double max_cell_scaled=(1.05*std::fabs((double)opt.cos_scale)+std::fabs((double)opt.cos_shift)+11.0*(double)opt.aa_weight+max_bias)*sw_scale_d;
            if(!std::isfinite(max_cell_scaled)||max_cell_scaled>32700.0)throw std::runtime_error("scaled per-cell score exceeds int16 range");
        }
        std::string in_manifest=read_text_file(opt.in_prefix+".csr.json");
        if(!json_is(in_manifest,"format","0p_csr_f32_v1"))throw std::runtime_error("in_csr manifest is not 0p_csr_f32_v1");
        if(!json_is(in_manifest,"complete","true"))throw std::runtime_error("in_csr manifest is incomplete");
        if(!json_is(in_manifest,"endian","little"))throw std::runtime_error("in_csr endian is not little");
        MmapDB db;
        if(!db.open(opt.db_prefix,false,false))return 1;
        if(opt.conf_weight&&!db.open_confidence(opt.db_prefix))return 1;
        const bool weighted_conf=opt.conf_weight&&db.conf_u8!=nullptr;
        if(opt.conf_weight&&!weighted_conf)
            std::cerr<<"WARNING: --conf-weight found no non-unit .conf_u8 confidence; scoring unweighted.\n";
        const std::string db_identity=csr_db_identity(db,weighted_conf);
        MmapFile fqids,foff;
        if(!fqids.open_map(opt.in_prefix+".qids.u32"))return 1;
        if(!foff.open_map(opt.in_prefix+".offsets.u64"))return 1;
        if(fqids.size%sizeof(uint32_t)||foff.size%sizeof(uint64_t)||foff.size<sizeof(uint64_t))throw std::runtime_error("corrupt in_csr qids/offsets");
        size_t nq=fqids.size/sizeof(uint32_t);
        if(foff.size!=(nq+1u)*sizeof(uint64_t))throw std::runtime_error("in_csr offsets size mismatch");
        if(json_u64(in_manifest,"n_queries",nq)!=nq)throw std::runtime_error("in_csr manifest n_queries mismatch");
        std::vector<uint32_t> row_qid(nq);std::vector<uint64_t> row_off(nq+1u);
        if(nq)std::memcpy(row_qid.data(),fqids.data,nq*sizeof(uint32_t));
        std::memcpy(row_off.data(),foff.data,(nq+1u)*sizeof(uint64_t));
        if(row_off[0]!=0||row_off.back()!=json_u64(in_manifest,"total_edges",row_off.back()))
            throw std::runtime_error("in_csr offsets/total_edges mismatch");
        for(size_t i=0;i<nq;i++){
            if(row_qid[i]>=db.hdr->n_doms)throw std::runtime_error("in_csr qid out of range");
            if(row_off[i]>row_off[i+1])throw std::runtime_error("in_csr offsets non-monotonic");
        }
        const bool has_reuse=!opt.reuse_prefix.empty();
        std::vector<uint64_t> sw_off;
        InputEdgeStream in_tids,sw_tids,sw_scores;
        in_tids.open(opt.in_prefix+".tids.u32");
        if(has_reuse){
            std::string sw_manifest=read_text_file(opt.reuse_prefix+".csr.json");
            if(!json_is(sw_manifest,"complete","true"))throw std::runtime_error("reuse_sw_csr manifest is incomplete");
            if(!json_is(sw_manifest,"endian","little"))throw std::runtime_error("reuse_sw_csr endian is not little");
            const std::string mismatch=score_csr_reuse_mismatch(sw_manifest,opt,db.hdr->n_doms,weighted_conf,db_identity);
            if(!mismatch.empty())
                throw std::runtime_error("reuse_sw_csr scoring settings differ from this run: "+mismatch+
                                         ". Reuse a CSR scored with the same flags, or drop --reuse-sw-csr.");
            MmapFile sq,so;
            if(!sq.open_map(opt.reuse_prefix+".qids.u32"))return 1;
            if(!so.open_map(opt.reuse_prefix+".offsets.u64"))return 1;
            if(sq.size!=fqids.size||so.size!=foff.size)throw std::runtime_error("reuse_sw_csr qids/offsets size differs from in_csr");
            if(nq&&std::memcmp(sq.data,fqids.data,fqids.size)!=0)throw std::runtime_error("reuse_sw_csr qids differ from in_csr");
            sw_off.resize(nq+1u);std::memcpy(sw_off.data(),so.data,(nq+1u)*sizeof(uint64_t));
            if(sw_off[0]!=0||sw_off.back()!=json_u64(sw_manifest,"total_edges",sw_off.back()))
                throw std::runtime_error("reuse_sw_csr offsets/total_edges mismatch");
            sw_tids.open(opt.reuse_prefix+".tids.u32");
            sw_scores.open(opt.reuse_prefix+".scores.f32");
        }
        size_t nq_run=(opt.max_queries>0)?std::min<size_t>(nq,(size_t)opt.max_queries):nq;

        int b62_to_fs[21];for(int i=0;i<20;i++){char c=B62_ORDER[i];int f=20;for(int j=0;j<20;j++)if(FS_ORDER[j]==c){f=j;break;}b62_to_fs[i]=f;}b62_to_fs[20]=20;
        short subM[21][21];double pBack[21];build_stock_submat((double)opt.aa_weight,subM,pBack);
        std::vector<float> aa_pair(21*21,0.0f);for(int a=0;a<20;a++)for(int b=0;b<20;b++)aa_pair[(size_t)a*21+b]=opt.aa_weight*B62[a][b];

        CUDA_CHECK(cudaSetDevice(opt.gpu));
        cudaDeviceProp prop{};CUDA_CHECK(cudaGetDeviceProperties(&prop,opt.gpu));
        size_t free_b=0,total_b=0;CUDA_CHECK(cudaMemGetInfo(&free_b,&total_b));
        MemTracker mem;
        const float sw_scale=16.0f/opt.gap_extend,inv_sw_scale=1.0f/sw_scale;
        const int go_i16=(int)(int16_t)std::lrintf(opt.gap_open*sw_scale),ge_i16=(int)(int16_t)std::lrintf(opt.gap_extend*sw_scale);
        int resolved_kernel=1;
        if(opt.kernel=="v2"||(opt.kernel=="auto"&&prop.major>=8))resolved_kernel=2;
        if(opt.kernel=="v1")resolved_kernel=1;
        if(weighted_conf)resolved_kernel=1;
        if(resolved_kernel==2&&prop.major<8)throw std::runtime_error("--kernel v2 requires sm_80+");
        int max_blocks_per_sm=0;
        if(opt.prec=="int8"){
            if(resolved_kernel==2)CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,sw_i16x2_mma_kernel,WARPS_PER_CTA*32,0));
            else CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,weighted_conf?sw_i16_kernel<true>:sw_i16_kernel<false>,WARPS_PER_CTA*32,0));
        }else CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm,weighted_conf?sw_f32_kernel<true>:sw_f32_kernel<false>,WARPS_PER_CTA*32,0));
        const int grid_ctas=std::min(2048,std::max(1,prop.multiProcessorCount)*std::max(1,max_blocks_per_sm)),nwarps=grid_ctas*WARPS_PER_CTA;
        const int frontier_stride=(int)db.hdr->max_L+1;
        const uint64_t frontier_bytes=(uint64_t)nwarps*(uint64_t)frontier_stride*4u*sizeof(float);
        int batch_cap=std::min<int>(opt.batch_q,std::max<size_t>(nq_run,1u));
        uint64_t max_qres=0;
        for(size_t q0=0;q0<nq_run;q0+=(size_t)batch_cap){
            uint64_t sum=0;for(size_t z=q0;z<std::min(nq_run,q0+(size_t)batch_cap);z++)sum+=db.doms[row_qid[z]].L;
            max_qres=std::max(max_qres,sum);
        }
        const uint64_t packed_bytes=(uint64_t)db.hdr->total_res*sizeof(PackedResidue);
        uint64_t slice_cap_res=std::min<uint64_t>(1u<<20,std::max<uint64_t>(1,db.hdr->total_res));
        uint64_t fixed_est=frontier_bytes+max_qres*(sizeof(PackedResidue)+sizeof(QProf))+aa_pair.size()*sizeof(float)+
                           GpuPackStaging::device_bytes(slice_cap_res,(int)db.hdr->dim,weighted_conf,&db)+(512ull<<20);
        const uint64_t headroom=2ull<<30; // keep 2 GiB headroom for Stage-2 job buffers
        bool resident=!db.compact_features&&(fixed_est+packed_bytes+headroom<=free_b);
        uint64_t chunk_cap_res=resident?db.hdr->total_res:std::max<uint64_t>(db.hdr->max_L,(free_b>fixed_est+headroom?(free_b-fixed_est-headroom):0)/sizeof(PackedResidue));
        slice_cap_res=std::min(slice_cap_res,std::max<uint64_t>(1,chunk_cap_res));

        DevBuf d_tpack(&mem),d_aapair(&mem),d_frontier(&mem),d_qpack(&mem),d_qprof(&mem);
        d_tpack.reset((size_t)std::max<uint64_t>(resident?packed_bytes:chunk_cap_res*sizeof(PackedResidue),1));
        d_aapair.reset(aa_pair.size()*sizeof(float));memcpy_h2d(d_aapair.p,aa_pair.data(),aa_pair.size()*sizeof(float),&mem);
        d_frontier.reset((size_t)frontier_bytes);
        d_qpack.reset((size_t)std::max<uint64_t>(max_qres*sizeof(PackedResidue),1));
        d_qprof.reset((size_t)std::max<uint64_t>(max_qres*sizeof(QProf),1));
        GpuPackStaging packst;packst.init(&mem,slice_cap_res,(int)db.hdr->dim,weighted_conf,&db);
        auto t_load0=std::chrono::steady_clock::now();
        if(resident&&db.hdr->total_res)upload_pack_range(db,0,db.hdr->total_res,packst,d_tpack.as<PackedResidue>(),&mem,opt.low_host_ram);
        double db_load_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-t_load0).count();

        double target_max_scale_norm=0.0;bool target_bound_valid=false;
        if(resident&&db.hdr->total_res){
            DevBuf d_normstat(&mem);d_normstat.reset(4);CUDA_CHECK(cudaMemset(d_normstat.p,0,4));
            int scan_threads=256;uint64_t scan_blocks=std::min<uint64_t>(2048,(db.hdr->total_res+scan_threads-1)/scan_threads);
            packed_scale_norm_scan_kernel<<<(unsigned)std::max<uint64_t>(1,scan_blocks),scan_threads>>>(d_tpack.as<PackedResidue>(),db.hdr->total_res,d_normstat.as<uint32_t>());
            CUDA_CHECK(cudaGetLastError());CUDA_CHECK(cudaDeviceSynchronize());
            uint32_t bits=0;memcpy_d2h(&bits,d_normstat.p,4);
            if(bits){float sn=0.0f;std::memcpy(&sn,&bits,4);target_max_scale_norm=(double)sn*1.000001+1e-7;target_bound_valid=true;}
        }
        Stage2Workspace stage2ws;stage2ws.init(&mem);
        double stage2_kernel_s=0.0,fp32_replay_s=0.0,stage2_s=0.0;
        uint64_t v2_suspect_reruns=0,v2_kernel_batches=0,gather_chunks=0,fp32_fallbacks=0;
        uint64_t total_cells=0,replay_cells=0,reused_edges=0,computed_edges=0,union_only_edges=0,total_output_edges=0;
        Stage2Context s2ctx;
        s2ctx.qpack=d_qpack.as<PackedResidue>();s2ctx.qprof=d_qprof.as<QProf>();s2ctx.tpack=d_tpack.as<PackedResidue>();
        s2ctx.frontier=d_frontier.p;s2ctx.frontier_stride=frontier_stride;s2ctx.aa_pair=d_aapair.as<float>();
        s2ctx.rev=opt.rev;s2ctx.int8_prec=(opt.prec=="int8");s2ctx.go_i16=go_i16;s2ctx.ge_i16=ge_i16;
        s2ctx.sw_scale=sw_scale;s2ctx.cos_shift=opt.cos_shift;s2ctx.gap_open=opt.gap_open;s2ctx.gap_extend=opt.gap_extend;
        s2ctx.cos_scale=opt.cos_scale;s2ctx.conf_weight=weighted_conf;s2ctx.grid_ctas=grid_ctas;s2ctx.mem=&mem;
        s2ctx.stage2_kernel_s=&stage2_kernel_s;s2ctx.fp32_replay_s=&fp32_replay_s;
        s2ctx.kernel_mode=resolved_kernel;s2ctx.v2_suspect_reruns=&v2_suspect_reruns;s2ctx.v2_kernel_batches=&v2_kernel_batches;

        BinaryCsrWriter binwr;binwr.open(opt.out_prefix,opt.low_host_ram,false);
        std::vector<float> sw_lut(db.hdr->n_doms,std::numeric_limits<float>::quiet_NaN());
        std::vector<uint8_t> seen_lut(db.hdr->n_doms,0);
        std::vector<uint32_t> sw_tv,in_tv,touched_seen;
        std::vector<float> sw_sv;
        auto cmp=[](const HitLite& a,const HitLite& b){return(a.score!=b.score)?(a.score>b.score):(a.tid<b.tid);};

        for(size_t qb=0;qb<nq_run;qb+=(size_t)batch_cap){
            size_t b=std::min(nq_run-qb,(size_t)batch_cap);
            std::vector<uint32_t> qids(b);
            for(size_t z=0;z<b;z++)qids[z]=row_qid[qb+z];
            std::vector<PackedResidue> qph;std::vector<QProf> qpr;std::vector<uint64_t> qoff;std::vector<int> qlens;
            build_query_batch(db,qids,0,b,opt.cos_scale,sw_scale,opt.comp_bias,opt.rev,
                              subM,pBack,opt.comp_bias_scale,b62_to_fs,qph,qpr,qoff,qlens);
            if(!qph.empty())memcpy_h2d(d_qpack.p,qph.data(),qph.size()*sizeof(PackedResidue),&mem);
            if(!qpr.empty())memcpy_h2d(d_qprof.p,qpr.data(),qpr.size()*sizeof(QProf),&mem);
            QueryBoundStats qbstats=compute_query_bound_stats(qph,qpr,aa_pair,sw_scale,opt.cos_shift);
            double ub=qbstats.max_scale_norm*target_max_scale_norm+qbstats.max_off+(double)qbstats.max_delta+8.0;
            int umax=(int)std::ceil(ub);
            s2ctx.v2_safe=target_bound_valid&&umax<=4000&&go_i16<=4000;
            s2ctx.v2_suspect_threshold=std::max(1,32767-std::max(0,umax));

            std::vector<GpuJob> jobs;
            std::vector<std::vector<HitLite>> batch_hits(b);
            for(size_t z=0;z<b;z++){
                size_t row=qb+z;
                uint64_t in_len=row_off[row+1]-row_off[row];
                uint64_t take=(opt.in_topk>0)?std::min<uint64_t>((uint64_t)opt.in_topk,in_len):in_len;
                in_tv.resize((size_t)take);
                if(take)in_tids.read_exact(in_tv.data(),(size_t)take*sizeof(uint32_t),"in.tids.u32");
                if(in_len>take)in_tids.skip_exact((size_t)(in_len-take)*sizeof(uint32_t),"in.tids.u32");

                uint64_t sw_len=0;
                if(has_reuse){
                    sw_len=sw_off[row+1]-sw_off[row];
                    sw_tv.resize((size_t)sw_len);sw_sv.resize((size_t)sw_len);
                    if(sw_len){
                        sw_tids.read_exact(sw_tv.data(),(size_t)sw_len*sizeof(uint32_t),"sw.tids.u32");
                        sw_scores.read_exact(sw_sv.data(),(size_t)sw_len*sizeof(float),"sw.scores.f32");
                    }
                    for(size_t k=0;k<(size_t)sw_len;k++)if(sw_tv[k]<db.hdr->n_doms)sw_lut[sw_tv[k]]=sw_sv[k];
                }

                touched_seen.clear();
                auto& hv=batch_hits[z];
                hv.reserve((size_t)(take+(opt.union_reuse?sw_len:0)));
                for(size_t k=0;k<(size_t)take;k++){
                    uint32_t tid=in_tv[k];
                    if(tid>=db.hdr->n_doms||db.doms[tid].L==0||seen_lut[tid])continue;
                    seen_lut[tid]=1;touched_seen.push_back(tid);
                    uint32_t adm=(uint32_t)hv.size();
                    if(has_reuse&&!std::isnan(sw_lut[tid])){
                        hv.push_back(HitLite{tid,sw_lut[tid],0.0f,0.0f});
                        reused_edges++;
                    }else{
                        hv.push_back(HitLite{tid,0.0f,0.0f,0.0f});
                        GpuJob j{};j.tid=tid;j.qslot=(uint32_t)z;j.admission=adm;j.qL=(uint32_t)qlens[z];
                        j.tL=db.doms[tid].L;j.block=0;j.q_res_off=qoff[z];j.t_res_off=db.doms[tid].res_off;
                        jobs.push_back(j);
                        computed_edges++;
                    }
                }
                if(opt.union_reuse){
                    for(size_t k=0;k<(size_t)sw_len;k++){
                        uint32_t tid=sw_tv[k];
                        if(tid>=db.hdr->n_doms||db.doms[tid].L==0||seen_lut[tid])continue;
                        seen_lut[tid]=1;touched_seen.push_back(tid);
                        hv.push_back(HitLite{tid,sw_sv[k],0.0f,0.0f});
                        union_only_edges++;
                    }
                }
                for(uint32_t tid:touched_seen)seen_lut[tid]=0;
                if(has_reuse){for(size_t k=0;k<(size_t)sw_len;k++)if(sw_tv[k]<db.hdr->n_doms)sw_lut[sw_tv[k]]=std::numeric_limits<float>::quiet_NaN();}
            }

            if(!jobs.empty()){
                auto ts2a=std::chrono::steady_clock::now();
                for(const auto& j:jobs)total_cells+=(uint64_t)j.qL*j.tL*(opt.rev?2u:1u);
                std::vector<SWResult> rs=execute_stage2_jobs(jobs,db,resident,chunk_cap_res,packst,stage2ws,s2ctx,gather_chunks);
                for(size_t e=0;e<jobs.size();e++){
                    SWResult r=decode_stage2_result(rs[e],s2ctx.int8_prec,opt.rev,inv_sw_scale);
                    if(s2ctx.int8_prec&&(r.flags&1u)){fp32_fallbacks++;replay_cells+=(uint64_t)jobs[e].qL*jobs[e].tL*(opt.rev?2u:1u);}
                    batch_hits[(size_t)jobs[e].qslot][(size_t)jobs[e].admission].score=r.score;
                }
                stage2_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-ts2a).count();
            }
            {
                const size_t n_threads=std::min<size_t>(b,std::max<size_t>(1u,(size_t)std::thread::hardware_concurrency()));
                auto sort_range=[&](size_t z0,size_t z1){
                    for(size_t z=z0;z<z1;z++){
                        auto& hv=batch_hits[z];
                        if(opt.max_out>0&&hv.size()>(size_t)opt.max_out){
                            std::nth_element(hv.begin(),hv.begin()+(ptrdiff_t)opt.max_out,hv.end(),cmp);
                            hv.resize((size_t)opt.max_out);
                        }
                        std::sort(hv.begin(),hv.end(),cmp);
                    }
                };
                if(n_threads<=1u){
                    sort_range(0,b);
                }else{
                    std::vector<std::thread> workers;
                    workers.reserve(n_threads);
                    for(size_t t=0;t<n_threads;t++){
                        size_t z0=(b*t)/n_threads,z1=(b*(t+1))/n_threads;
                        if(z0<z1)workers.emplace_back(sort_range,z0,z1);
                    }
                    for(auto& w:workers)w.join();
                }
            }
            for(size_t z=0;z<b;z++){
                total_output_edges+=batch_hits[z].size();
                binwr.write_query(qids[z],batch_hits[z]);
            }
        }
        int ci=in_tids.close(),cst=has_reuse?sw_tids.close():0,css=has_reuse?sw_scores.close():0;
        if(nq_run==nq&&(ci!=0||cst!=0||css!=0))throw std::runtime_error("zstd decoder failed while reading CSR inputs");

        Options mopt{};
        mopt.q_input=opt.db_prefix;mopt.t_prefix=opt.db_prefix;mopt.out_bin_prefix=opt.out_prefix;
        mopt.shard_id=opt.shard_id;mopt.num_shards=opt.num_shards;mopt.topk=opt.in_topk;mopt.max_out=opt.max_out;
        mopt.sort_hits=1;mopt.prec=opt.prec;mopt.cos_scale=opt.cos_scale;mopt.cos_shift=opt.cos_shift;
        mopt.aa_weight=opt.aa_weight;mopt.comp_bias_scale=opt.comp_bias_scale;mopt.gap_open=opt.gap_open;
        mopt.gap_extend=opt.gap_extend;mopt.rev=opt.rev;mopt.comp_bias=opt.comp_bias;mopt.conf_weight=weighted_conf;mopt.stage1_only=false;
        binwr.close_and_write_meta(mopt,db.hdr->n_doms,db.hdr->n_alignable,{},{},db_identity,db_identity);

        double total_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-t_start).count();
        double gcups=stage2_kernel_s>0?(double)total_cells/(1e9*stage2_kernel_s):0.0;
        if(!opt.timing_json.empty()){
            std::ofstream jf(opt.timing_json);
            jf<<std::setprecision(9)<<"{\n"
              <<"  \"mode\": \"gpu_score_csr\",\n"
              <<"  \"n_queries\": "<<nq_run<<",\n"
              <<"  \"reused_edges\": "<<reused_edges<<",\n"
              <<"  \"computed_edges\": "<<computed_edges<<",\n"
              <<"  \"union_only_edges\": "<<union_only_edges<<",\n"
              <<"  \"total_output_edges\": "<<total_output_edges<<",\n"
              <<"  \"resident\": "<<(resident?"true":"false")<<",\n"
              <<"  \"kernel_version\": \"v"<<resolved_kernel<<"\",\n"
              <<"  \"v2_kernel_batches\": "<<v2_kernel_batches<<",\n"
              <<"  \"v2_suspect_reruns\": "<<v2_suspect_reruns<<",\n"
              <<"  \"fp32_fallbacks\": "<<fp32_fallbacks<<",\n"
              <<"  \"total_cells\": "<<total_cells<<",\n"
              <<"  \"gcups\": "<<gcups<<",\n"
              <<"  \"db_load_s\": "<<db_load_s<<",\n"
              <<"  \"stage2_s\": "<<stage2_s<<",\n"
              <<"  \"stage2_kernel_s\": "<<stage2_kernel_s<<",\n"
              <<"  \"total_s\": "<<total_s<<",\n"
              <<"  \"ms_per_query\": "<<(nq_run?1000.0*total_s/(double)nq_run:0.0)<<"\n}\n";
        }
        std::cerr<<"score-csr done: q="<<nq_run<<" reused="<<reused_edges<<" computed="<<computed_edges
                 <<" union_only="<<union_only_edges<<" out="<<total_output_edges
                 <<" resident="<<(resident?1:0)<<" v2_batches="<<v2_kernel_batches
                 <<" gcups="<<gcups<<" total_s="<<total_s<<"\n";
        return 0;
    }catch(const std::exception& e){std::cerr<<"ERROR: "<<e.what()<<"\n";return 1;}
}

int main(int argc,char** argv){
    std::setlocale(LC_ALL,"C");
    if(argc>=2&&std::string(argv[1])=="--help"){print_usage(std::cout);return 0;}
#ifdef ZEROP_WITH_TMALIGN
    if(argc==2&&std::string(argv[1])=="--has-tmalign"){std::puts("1");return 0;}
#else
    if(argc==2&&std::string(argv[1])=="--has-tmalign"){std::puts("0");return 0;}
#endif
    if(argc==2&&std::string(argv[1])=="--has-rescore3d"){std::puts("1");return 0;}
    if(argc>=2&&std::string(argv[1])=="search")return run_search(argc,argv);
    if(argc>=2&&std::string(argv[1])=="serve")return run_serve(argc,argv);
    if(argc>=2&&std::string(argv[1])=="build-diag-index")return run_build_diag_index(argc,argv);
    if(argc>=2&&std::string(argv[1])=="rescore3d")return run_rescore3d_mode(argc,argv);
    if(argc>=2&&std::string(argv[1])=="score-csr")return run_score_csr_mode(argc,argv);
    if(argc>=2&&std::string(argv[1])=="feat55-parity")return run_feat55_parity(argc,argv);
    print_usage(std::cerr);return 1;
}
