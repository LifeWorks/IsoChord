#pragma once

#include "zerop_diag_index.h"
#include "zerop_feat55.h"
#include <immintrin.h>
#include <atomic>
#include <cmath>
#include <exception>
#include <mutex>
#include <numeric>

namespace zerop_diag_cpu {

struct Options {
    int diag_d = 512, diag_bits = 1, diag_w = 8, diag_tstride = 3, qstride = 2;
    int diag_null_n = 10000, top2 = 32;
    uint64_t diag_seed = 20261204;
    float tau = 2.5f;
    bool ternary = false, empirical = false, reverse = false, confidence = false;
    // Hamming kernel for target windows: 0 auto (AVX2 when compiled in), 1 scalar, 2 AVX2.
    int popcount = 0;
    std::string diag_load_index, diag_null_list;
};

// An exception cannot leave an OpenMP structured block.
class WorkerError {
    std::atomic<bool> failed{false};
    std::mutex mutex;
    std::exception_ptr error;
public:
    template<class Fn>
    void run(Fn&& fn) {
        if (failed.load(std::memory_order_relaxed)) return;
        try { fn(); }
        catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            if (!error) error = std::current_exception();
            failed.store(true, std::memory_order_relaxed);
        }
    }
    void rethrow() const { if (error) std::rethrow_exception(error); }
};

class Projector {
    struct Mask { __m256i value; };
    std::vector<Mask> masks;
    int w, d;
    float inv_norm;
public:
    explicit Projector(const Options& opt)
        : masks(size_t(opt.diag_w) * 55 * (opt.diag_d / 8)), w(opt.diag_w), d(opt.diag_d),
          inv_norm(1.0f / std::sqrt(float(w * d))) {
        const auto signs = diag_make_sign_bits(opt.diag_seed, d);
        for (size_t block = 0; block < masks.size(); ++block) {
            const uint32_t bits = signs[block / 4] >> (8 * (block % 4));
            int32_t lanes[8];
            for (int i = 0; i < 8; ++i)
                lanes[i] = (bits & (1u << i)) ? INT32_MIN : 0;
            masks[block].value = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(lanes));
        }
    }

    void project(zerop_feat55::Rows rows, int length, int start, bool reverse,
                 const uint8_t* confidence, uint8_t* positive, uint8_t* negative) const {
        __m256 sums[64];
        const int blocks = d / 8;
        for (int b = 0; b < blocks; ++b) sums[b] = _mm256_setzero_ps();
        for (int r = 0; r < w && start + r < length; ++r) {
            const int pos = reverse ? length - 1 - start - r : start + r;
            for (int f = 0; f < 55; ++f) {
                float x = (int(rows.features[pos * 55 + f]) - 90) * rows.scales[pos];
                if (confidence && confidence[pos] != 255)
                    x *= confidence[pos] * (1.0f / 255.0f);
                const __m256 value = _mm256_set1_ps(x * inv_norm);
                const auto* mask = masks.data() + (r * 55 + f) * blocks;
                for (int b = 0; b < blocks; ++b)
                    sums[b] = _mm256_add_ps(sums[b], _mm256_xor_ps(value, _mm256_castsi256_ps(mask[b].value)));
            }
        }
        if (!negative) {
            for (int b = 0; b < blocks; ++b)
                positive[b] = uint8_t(_mm256_movemask_ps(_mm256_cmp_ps(sums[b], _mm256_setzero_ps(), _CMP_GE_OQ)));
            return;
        }
        float values[512];
        for (int b = 0; b < blocks; ++b) _mm256_storeu_ps(values + 8 * b, sums[b]);
        double sum2 = 0;
        for (int i = 0; i < d; ++i) sum2 += double(values[i]) * values[i];
        const double threshold = 0.6120 * std::sqrt(sum2 / d);
        for (int b = 0; b < blocks; ++b) {
            unsigned p = 0, n = 0;
            for (int i = 0; i < 8; ++i) {
                p |= unsigned(values[8 * b + i] > threshold) << i;
                n |= unsigned(values[8 * b + i] < -threshold) << i;
            }
            positive[b] = uint8_t(p);
            negative[b] = uint8_t(n);
        }
    }
};

inline int bit(const uint8_t* row, int col) {
    return (row[col / 8] >> (col % 8)) & 1;
}

inline uint64_t word(const uint8_t* row) {
    uint64_t x;
    std::memcpy(&x, row, sizeof(x));
    return x;
}

template<int D, bool Ternary>
inline int distance(const uint8_t* p, const uint8_t* n, const uint8_t* t) {
    int h = 0;
    for (int k = 0; k < D / 8; k += 8) {
        const auto target = word(t + k);
        if constexpr (Ternary) {
            h += __builtin_popcountll(word(p + k) & ~target);
            h += __builtin_popcountll(word(n + k) & target);
        } else {
            h += __builtin_popcountll(word(p + k) ^ target);
        }
    }
    return h;
}

template<class DB>
void build(const DB& db, const Options& opt, const std::string& path) {
    if (db.hdr->dim != 55) throw std::runtime_error("diag requires 55D features");
    const auto ids = diag_select_null_domains(db, opt);
    if (ids.empty()) throw std::runtime_error("diag requires alignable targets");
    // The CPU engine never applies confidence to diag Stage-1, so it only writes DIAGIDX1.
    const bool coordinate = db.compact_features;
    const uint32_t version = diag_index_version(false, coordinate);
    const auto stamps = diag_db_stamps(db, coordinate);
    DiagIndexHeader h{};
    std::memcpy(h.magic, "DIAGIDX1", 8);
    h.version = version;
    h.header_bytes = sizeof(h);
    h.d = opt.diag_d;
    h.bits = 1;
    h.w = opt.diag_w;
    h.stride = opt.diag_tstride;
    h.seed = opt.diag_seed;
    h.null_n = opt.diag_null_n;
    h.null_blocks = DIAG_NULL_BLOCKS;
    h.targets = db.hdr->n_doms;
    h.alignable = db.hdr->n_alignable;
    h.null_targets = ids.size();
    h.boot_identity = diag_boot_identity();
    auto files = diag_db_files(db, coordinate);
    struct stat destination{};
    const bool exists = ::stat(path.c_str(), &destination) == 0;
    for (size_t i = 0; i < files.size(); ++i) {
        if (!files[i]) continue;
        h.db_stamp[i] = stamps[i];
        if (exists && stamps[i].dev == uint64_t(destination.st_dev) &&
            stamps[i].ino == uint64_t(destination.st_ino))
            throw std::runtime_error("DIAGIDX1 output aliases a target DB sidecar");
        h.db_checksum[i] = diag_checksum(files[i]->data, files[i]->size);
    }
    std::vector<DiagIndexTarget> meta(h.targets);
    for (size_t i = 0; i < meta.size(); ++i) {
        meta[i] = diag_index_target(db.doms[i], opt, h.windows, h.chunks);
        h.windows += meta[i].nwin;
        h.chunks += (meta[i].nwin + 15u) / 16u;
    }
    for (auto id : ids) h.null_windows += meta[id].nwin;
    diag_index_layout(h);
    h.checksum = diag_checksum(&h, offsetof(DiagIndexHeader, checksum));
    AtomicFileDraft draft(path);
    if (h.bytes > uint64_t(INT64_MAX) || ::ftruncate(draft.fd, off_t(h.bytes)) != 0)
        throw std::runtime_error("failed sizing DIAGIDX1");
    draft.write(&h, sizeof(h), 0);
    draft.write(meta.data(), meta.size() * sizeof(meta[0]), h.offsets[DI_META]);
    draft.write(ids.data(), ids.size() * sizeof(ids[0]), h.offsets[DI_NULL_IDS]);
    const size_t width = h.d / 8;
    const Projector projector(opt);
    WorkerError error;
    #pragma omp parallel
    {
        zerop_feat55::RowBuffer scratch;
        std::vector<uint8_t> codes;
        #pragma omp for schedule(dynamic, 8)
        for (size_t i = 0; i < meta.size(); ++i) {
            const auto& t = meta[i];
            if (!t.nwin) continue;
            error.run([&] {
                const auto rows = scratch.get(db, uint32_t(i));
                codes.resize(t.nwin * width);
                for (uint32_t j = 0; j < t.nwin; ++j)
                    projector.project(rows, t.length, j * h.stride, false, nullptr,
                                      codes.data() + j * width, nullptr);
                draft.write(codes.data(), codes.size(), h.offsets[DI_CODES] + t.window * width);
            });
        }
    }
    error.rethrow();

    decltype(db.f_meta) output;
    if (!output.open_map(draft.temp)) throw std::runtime_error("cannot map DIAGIDX1 during build");
    const auto* codes = output.data + h.offsets[DI_CODES];
    // Transpose sampled signs. The covariance of two ±1 columns follows from
    // their Hamming distance, so all sufficient statistics are exact integers.
    const size_t blocks = (h.null_windows + 63) / 64;
    std::vector<uint64_t> columns(h.d * blocks);
    size_t row = 0;
    for (auto id : ids) {
        const auto& t = meta[id];
        for (uint32_t j = 0; j < t.nwin; ++j, ++row) {
            const uint8_t* code = codes + (t.window + j) * width;
            for (uint32_t k = 0; k < h.d; ++k)
                columns[k * blocks + row / 64] |= uint64_t(bit(code, k)) << (row % 64);
        }
    }
    std::vector<double> mean(h.d), cov(h.d * h.d);
    const double inv = 1.0 / h.null_windows;
    for (uint32_t i = 0; i < h.d; ++i) {
        size_t count = 0;
        for (size_t k = 0; k < blocks; ++k) count += __builtin_popcountll(columns[i * blocks + k]);
        mean[i] = (2.0 * count - h.null_windows) * inv;
    }
    #pragma omp parallel for schedule(dynamic, 4)
    for (uint32_t i = 0; i < h.d; ++i) {
        for (uint32_t j = 0; j <= i; ++j) {
            size_t count = 0;
            for (size_t k = 0; k < blocks; ++k)
                count += __builtin_popcountll(columns[i * blocks + k] ^ columns[j * blocks + k]);
            cov[i * h.d + j] = cov[j * h.d + i] = (h.null_windows - 2.0 * count) * inv - mean[i] * mean[j];
        }
    }
    draft.write(mean.data(), mean.size() * sizeof(double), h.offsets[DI_MEAN]);
    draft.write(cov.data(), cov.size() * sizeof(double), h.offsets[DI_COV]);
    for (uint64_t pos = sizeof(h), checksum_pos = h.offsets[DI_CHECKSUMS];
         pos < h.offsets[DI_CHECKSUMS]; pos += DIAG_INDEX_BLOCK, checksum_pos += sizeof(uint64_t)) {
        const auto sum = diag_checksum(output.data + pos, std::min(DIAG_INDEX_BLOCK, h.offsets[DI_CHECKSUMS] - pos));
        draft.write(&sum, sizeof(sum), checksum_pos);
    }
    const auto after = diag_db_stamps(db, coordinate);
    if (std::memcmp(stamps.data(), after.data(), sizeof(stamps)) != 0)
        throw std::runtime_error("target DB changed while building DIAGIDX1");
    draft.publish();
    std::cerr << "DIAGIDX1 published " << h.targets << " targets, " << h.windows << " windows, " << h.bytes << " bytes\n";
}

struct Query {
    std::vector<uint8_t> positive, negative;
    std::vector<float> weights;
    std::vector<int> cutoff;
    std::vector<uint8_t> confidence;
    std::vector<uint64_t> histograms;  // empirical null: windows x 4 lanes x (D + 1) counts
    int length = 0;
};

inline double inverse_tail(double p) {
    // The cutoffs only need a normal inverse on the nonnegative half.
    double lo = 0.0, hi = 10.0;
    for (int i = 0; i < 48; ++i) {
        const double mid = (lo + hi) * 0.5;
        if (0.5 * std::erfc(mid / std::sqrt(2.0)) > p) lo = mid;
        else hi = mid;
    }
    return (lo + hi) * 0.5;
}

#if defined(__AVX2__)
constexpr bool avx2_compiled = true;

// Byte-wise popcount by nibble lookup (vpshufb).
inline __m256i popcount_bytes(__m256i x) {
    const __m256i lut = _mm256_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                                         0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4);
    const __m256i low = _mm256_set1_epi8(0x0f);
    return _mm256_add_epi8(_mm256_shuffle_epi8(lut, _mm256_and_si256(x, low)),
                           _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(x, 4), low)));
}

// Mismatch count of one target window as four 64-bit partial sums. A ternary query
// mismatches where it is active (p | n) and disagrees with the target bit; p and n are
// disjoint, so (t ^ p) & (p | n) == (p & ~t) | (n & t), matching distance().
template<int D, bool Ternary>
inline __m256i window_partials(const __m256i* p, const __m256i* a, const uint8_t* t) {
    __m256i counts = _mm256_setzero_si256();
    for (int k = 0; k < D / 256; ++k) {
        __m256i x = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 32 * k)), p[k]);
        if constexpr (Ternary) x = _mm256_and_si256(x, a[k]);
        counts = _mm256_add_epi8(counts, popcount_bytes(x));
    }
    return _mm256_sad_epu8(counts, _mm256_setzero_si256());
}

// Lane l of the result is the full count of window l.
inline __m256i sum_partials(__m256i s0, __m256i s1, __m256i s2, __m256i s3) {
    const __m256i u = _mm256_add_epi64(_mm256_unpacklo_epi64(s0, s1), _mm256_unpackhi_epi64(s0, s1));
    const __m256i v = _mm256_add_epi64(_mm256_unpacklo_epi64(s2, s3), _mm256_unpackhi_epi64(s2, s3));
    return _mm256_add_epi64(_mm256_permute2x128_si256(u, v, 0x20), _mm256_permute2x128_si256(u, v, 0x31));
}

// Two query windows share each group of four target windows. Bin updates are integer
// additions, so the visiting order does not change the result.
template<int D, bool Ternary, class Hit>
void hamming_hits_avx2(const Query& q, uint32_t nwin, const uint8_t* targets, Hit&& hit) {
    constexpr int width = D / 8, words = D / 256;
    const size_t rows = q.cutoff.size();
    for (size_t i = 0; i < rows; i += 2) {
        const int pair = i + 1 < rows ? 2 : 1;
        int cut[2] = {q.cutoff[i], pair == 2 ? q.cutoff[i + 1] : 0};
        if (!cut[0] && !cut[1]) continue;
        __m256i p[2][words], a[2][words];
        for (int r = 0; r < pair; ++r) {
            const auto* pr = q.positive.data() + (i + r) * width;
            for (int k = 0; k < words; ++k) {
                p[r][k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pr + 32 * k));
                if constexpr (Ternary) {
                    const auto* nr = q.negative.data() + (i + r) * width;
                    a[r][k] = _mm256_or_si256(p[r][k], _mm256_loadu_si256(reinterpret_cast<const __m256i*>(nr + 32 * k)));
                }
            }
        }
        const __m256i limit0 = _mm256_set1_epi64x(cut[0]), limit1 = _mm256_set1_epi64x(cut[1]);
        for (uint32_t j = 0; j < nwin; j += 4) {
            const uint32_t lanes = std::min<uint32_t>(4u, nwin - j);
            const int valid = (1 << lanes) - 1;
            const uint8_t* t = targets + size_t(j) * width;
            __m256i s0[4], s1[4];
            for (uint32_t l = 0; l < 4; ++l) {
                if (l < lanes) {
                    s0[l] = window_partials<D, Ternary>(p[0], a[0], t + l * width);
                    s1[l] = pair == 2 ? window_partials<D, Ternary>(p[1], a[1], t + l * width) : _mm256_setzero_si256();
                } else {
                    s0[l] = s1[l] = _mm256_setzero_si256();
                }
            }
            const __m256i h[2] = {sum_partials(s0[0], s0[1], s0[2], s0[3]), sum_partials(s1[0], s1[1], s1[2], s1[3])};
            const int mask[2] = {
                _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(limit0, h[0]))) & valid,
                pair == 2 ? _mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64(limit1, h[1]))) & valid : 0};
            for (int r = 0; r < 2; ++r) {
                if (!mask[r]) continue;
                alignas(32) uint64_t counts[4];
                _mm256_store_si256(reinterpret_cast<__m256i*>(counts), h[r]);
                for (int m = mask[r]; m; m &= m - 1) {
                    const int l = __builtin_ctz(unsigned(m));
                    hit(i + r, j + l, int(counts[l]));
                }
            }
        }
    }
}
#else
constexpr bool avx2_compiled = false;
#endif

inline bool use_avx2(const Options& opt) {
    if (opt.popcount == 2 && !avx2_compiled)
        throw std::runtime_error("--diag-popcount avx2 requires a binary built with AVX2");
    return avx2_compiled && opt.popcount != 1;
}

// Distance histograms of query windows against a block of sampled null windows. Each
// window owns four lane histograms (stride D + 1) so that back-to-back increments of the
// same distance do not serialize through memory; prepare_query() adds the lanes.
template<int D, bool Ternary>
void null_histograms(const Query& q, int windows, const uint8_t* const* first,
                     const uint8_t* const* last, bool simd, uint64_t* histograms) {
    constexpr int width = D / 8;
    constexpr size_t stride = 4 * (D + 1);
    const size_t count = size_t(last - first);
    int i = 0;
#if defined(__AVX2__)
    if (simd) {
        constexpr int words = D / 256;
        alignas(32) uint64_t counts[2][4];
        for (; i < windows; i += 2) {
            const int pair = i + 1 < windows ? 2 : 1;
            __m256i pv[2][words], av[2][words];
            for (int r = 0; r < pair; ++r)
                for (int k = 0; k < words; ++k) {
                    pv[r][k] = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q.positive.data() + (i + r) * width + 32 * k));
                    if constexpr (Ternary)
                        av[r][k] = _mm256_or_si256(pv[r][k], _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(q.negative.data() + (i + r) * width + 32 * k)));
                }
            uint64_t* h0 = histograms + size_t(i) * stride;
            uint64_t* h1 = h0 + stride;
            size_t j = 0;
            for (; j + 4 <= count; j += 4) {
                const uint8_t* t[4] = {first[j], first[j + 1], first[j + 2], first[j + 3]};
                _mm256_store_si256(reinterpret_cast<__m256i*>(counts[0]),
                    sum_partials(window_partials<D, Ternary>(pv[0], av[0], t[0]), window_partials<D, Ternary>(pv[0], av[0], t[1]),
                                 window_partials<D, Ternary>(pv[0], av[0], t[2]), window_partials<D, Ternary>(pv[0], av[0], t[3])));
                ++h0[counts[0][0]]; ++h0[(D + 1) + counts[0][1]];
                ++h0[2 * (D + 1) + counts[0][2]]; ++h0[3 * (D + 1) + counts[0][3]];
                if (pair == 2) {
                    _mm256_store_si256(reinterpret_cast<__m256i*>(counts[1]),
                        sum_partials(window_partials<D, Ternary>(pv[1], av[1], t[0]), window_partials<D, Ternary>(pv[1], av[1], t[1]),
                                     window_partials<D, Ternary>(pv[1], av[1], t[2]), window_partials<D, Ternary>(pv[1], av[1], t[3])));
                    ++h1[counts[1][0]]; ++h1[(D + 1) + counts[1][1]];
                    ++h1[2 * (D + 1) + counts[1][2]]; ++h1[3 * (D + 1) + counts[1][3]];
                }
            }
            for (int r = 0; r < pair; ++r) {
                const uint8_t* p = q.positive.data() + (i + r) * width;
                const uint8_t* n = Ternary ? q.negative.data() + (i + r) * width : nullptr;
                for (size_t k = j; k < count; ++k)
                    ++histograms[size_t(i + r) * stride + distance<D, Ternary>(p, n, first[k])];
            }
        }
        return;
    }
#else
    (void)simd;
#endif
    for (; i < windows; ++i) {
        const uint8_t* p = q.positive.data() + i * width;
        const uint8_t* n = Ternary ? q.negative.data() + i * width : nullptr;
        uint64_t* h = histograms + size_t(i) * stride;
        for (size_t k = 0; k < count; ++k) ++h[distance<D, Ternary>(p, n, first[k])];
    }
}

template<int D, bool Ternary, class Index>
void prepare_query(Query& q, int length, zerop_feat55::Rows rows, const uint8_t* confidence,
                   const Projector& projector, const Options& opt, const Index& index,
                   const std::vector<const uint8_t*>& null_codes, bool reverse) {
    constexpr int width = D / 8;
    q.length = length;
    const int windows = diag_window_count(length, opt.diag_w, opt.qstride, length != 0);
    q.positive.resize(windows * width);
    if constexpr (Ternary) q.negative.resize(windows * width);
    q.weights.resize(size_t(windows) * (D + 1));
    q.cutoff.resize(windows);
    if (confidence) {
        q.confidence.resize(length);
        for (int i = 0; i < length; ++i) q.confidence[i] = confidence[reverse ? length - 1 - i : i];
    } else q.confidence.clear();
    const double tail = 0.5 * std::erfc(double(opt.tau) / std::sqrt(2.0));
    for (int i = 0; i < windows; ++i)
        projector.project(rows, length, i * opt.qstride, reverse, confidence, q.positive.data() + i * width,
                          Ternary ? q.negative.data() + i * width : nullptr);
    if (opt.empirical) {
        // Visit the null windows in cache-sized blocks for all query windows at once.
        constexpr size_t block = 4096, stride = 4 * (D + 1);
        const bool simd = use_avx2(opt);
        q.histograms.assign(size_t(windows) * stride, 0);
        for (size_t b0 = 0; b0 < null_codes.size(); b0 += block)
            null_histograms<D, Ternary>(q, windows, null_codes.data() + b0,
                                        null_codes.data() + std::min(null_codes.size(), b0 + block),
                                        simd, q.histograms.data());
        for (int i = 0; i < windows; ++i) {
            uint64_t* h = q.histograms.data() + size_t(i) * stride;
            for (int lane = 1; lane < 4; ++lane)
                for (int k = 0; k <= D; ++k) h[k] += h[lane * (D + 1) + k];
        }
    }
    for (int i = 0; i < windows; ++i) {
        auto* p = q.positive.data() + i * width;
        auto* n = Ternary ? q.negative.data() + i * width : nullptr;
        float* weight = q.weights.data() + i * (D + 1);
        int active = D;
        if constexpr (Ternary) {
            active = 0;
            for (int j = 0; j < width; ++j) active += __builtin_popcount(unsigned(p[j] | n[j]));
        }

        q.cutoff[i] = 0;
        if (opt.empirical) {
            const uint64_t* histogram = q.histograms.data() + size_t(i) * 4 * (D + 1);
            uint64_t greater = 0;
            uint64_t last_equal = UINT64_MAX;
            double last_p = -1.0;
            float last_weight = 0;
            for (int h = 0; h <= active; ++h) {
                const auto equal = histogram[h];
                const double pval = (greater + 0.5 * equal + 0.5) / (null_codes.size() + 1.0);
                if (pval >= tail) break;
                if (pval != last_p || equal != last_equal) {
                    last_p = pval;
                    last_equal = equal;
                    last_weight = float(std::lrint((inverse_tail(pval) - opt.tau) * 256.0));
                }
                if (last_weight <= 0) break;
                weight[h] = last_weight;
                q.cutoff[i] = h + 1;
                greater += equal;
            }
        } else {
            double values[D], mu = 0, var = 0;
            for (int j = 0; j < D; ++j)
                values[j] = Ternary ? bit(p, j) - bit(n, j) : 2 * bit(p, j) - 1;
            for (int j = 0; j < D; ++j) {
                mu += values[j] * index.mean()[j];
                double sum = 0;
                for (int k = 0; k < D; ++k)
                    sum += index.covariance()[j * D + k] * values[k];
                var += values[j] * sum;
            }
            const double sigma = std::sqrt(std::max(var, 1e-12));
            const bool precise = sigma < 1e-4 || std::abs(mu) > 1e4 * sigma;
            const double alpha = 1.0 / sigma;
            const float beta = float(mu / sigma + opt.tau);
            for (int h = 0; h <= active; ++h) {
                const int dot = active - 2 * h;
                const float score = precise ? float((dot - mu) * alpha - opt.tau)
                                            : std::fma(float(alpha), float(dot), -beta);
                if (score <= 0) break;
                weight[h] = std::min(score, 1024.0f);
                q.cutoff[i] = h + 1;
            }
        }
    }
}

template<int D, bool Ternary>
int64_t score(const Query& q, const DiagIndexTarget& t, const uint8_t* targets,
              const Options& opt, std::vector<int64_t>& bins) {
    constexpr int width = D / 8;
    const int qextent = std::max(0, q.length - opt.diag_w);
    bins.assign(qextent + t.extent + 1, 0);
    // Shared by both kernels: window pair (i, j) with distance h below the row cutoff.
    const auto hit = [&](size_t i, uint32_t j, int h) {
        const int start = int(i) * opt.qstride;
        float w = q.weights[i * (D + 1) + h];
        if (!q.confidence.empty()) {
            // Mapped target windows carry unit confidence in the GPU engine.
            const int len = std::min({opt.diag_w, q.length - start, int(t.length)});
            const int mass = std::accumulate(q.confidence.begin() + start,
                                             q.confidence.begin() + start + len, 0) * 255;
            const float fraction = float(mass) * (1.0f / (65025 * len));
            if (fraction < 1.0f - std::numeric_limits<float>::epsilon()) w *= fraction;
        }
        bins[qextent - start + int(j) * opt.diag_tstride] += std::lrintf(opt.empirical ? w : w * 256.0f);
    };
#if defined(__AVX2__)
    if (use_avx2(opt)) {
        hamming_hits_avx2<D, Ternary>(q, t.nwin, targets, hit);
    } else
#endif
    {
        for (size_t i = 0; i < q.cutoff.size(); ++i) {
            const int cutoff = q.cutoff[i];
            if (!cutoff) continue;
            const auto* p = q.positive.data() + i * width;
            const auto* n = Ternary ? q.negative.data() + i * width : nullptr;
            const auto* tq = targets;
            for (uint32_t j = 0; j < t.nwin; ++j, tq += width) {
                const int h = distance<D, Ternary>(p, n, tq);
                if (h < cutoff) hit(i, j, h);
            }
        }
    }
    const auto first = std::max_element(bins.begin(), bins.end());
    if (!opt.top2 || !*first) return *first;
    const int anchor = int(first - bins.begin());
    int64_t second = 0;
    const int end = std::min(int(bins.size()) - 1, anchor + opt.top2);
    for (int i = std::max(0, anchor - opt.top2); i <= end; ++i)
        if (i != anchor) second = std::max(second, bins[i]);
    return *first + second;
}

template<int D, bool Ternary, class DB, class Index>
void search(const DB& qdb, const DB& tdb, const Index& index, const Options& opt,
            const std::vector<uint32_t>& query_ids, const std::vector<int>& self_ids,
            int topk, bool threshold_set, float threshold, int min_k, int max_k,
            std::vector<std::vector<uint32_t>>& candidates, std::vector<std::vector<float>>& scores) {
    constexpr int width = D / 8;
    const auto* codes = index.section(DI_CODES);
    std::vector<const uint8_t*> null_codes;
    if (opt.empirical) {
        null_codes.reserve(index.hdr.null_windows);
        for (size_t i = 0; i < index.hdr.null_targets; ++i) {
            const auto& t = index.targets()[index.null_ids()[i]];
            for (uint32_t j = 0; j < t.nwin; ++j) null_codes.push_back(codes + (t.window + j) * width);
        }
    }

    const Projector projector(opt);
    candidates.resize(query_ids.size());
    scores.resize(query_ids.size());
    WorkerError error;
    #pragma omp parallel
    {
        zerop_feat55::RowBuffer scratch;
        Query forward, reverse;
        std::vector<int64_t> bins;
        std::vector<std::pair<float, uint32_t>> ranked;
        #pragma omp for schedule(dynamic, 1)
        for (size_t i = 0; i < query_ids.size(); ++i) {
            error.run([&] {
                const auto id = query_ids[i];
                const auto& dom = qdb.doms[id];
                const uint8_t* conf = opt.confidence && qdb.conf_u8 ? qdb.conf_u8 + dom.res_off : nullptr;
                const auto rows = scratch.get(qdb, id);
                prepare_query<D, Ternary>(forward, dom.L, rows, conf, projector, opt, index, null_codes, false);
                if (opt.reverse)
                    prepare_query<D, Ternary>(reverse, dom.L, rows, conf, projector, opt, index, null_codes, true);
                ranked.clear();
                const size_t cap = threshold_set
                    ? (max_k > 0 ? size_t(max_k) : tdb.hdr->n_alignable)
                    : std::min(size_t(topk), size_t(tdb.hdr->n_alignable));
                if (!cap) return;
                const auto better = [](const auto& a, const auto& b) {
                    return a.first != b.first ? a.first > b.first : a.second < b.second;
                };
                for (uint32_t tid = 0; tid < tdb.hdr->n_doms; ++tid) {
                    const auto& t = index.targets()[tid];
                    if (!t.nwin || int(tid) == self_ids[i]) continue;
                    const auto* target = codes + t.window * width;
                    int64_t value = score<D, Ternary>(forward, t, target, opt, bins);
                    if (opt.reverse) value -= score<D, Ternary>(reverse, t, target, opt, bins);
                    ranked.emplace_back(float(value) * (1.0f / 256.0f), tid);
                    if (ranked.size() == 2 * cap) {
                        std::nth_element(ranked.begin(), ranked.begin() + cap, ranked.end(), better);
                        ranked.resize(cap);
                    }
                }
                size_t count = std::min(cap, ranked.size());
                std::partial_sort(ranked.begin(), ranked.begin() + count, ranked.end(), better);
                if (threshold_set) {
                    size_t passing = 0;
                    while (passing < count && ranked[passing].first >= threshold) ++passing;
                    count = std::min(count, std::max(passing, size_t(min_k)));
                }
                candidates[i].reserve(count);
                scores[i].reserve(count);
                for (size_t j = 0; j < count; ++j) {
                    candidates[i].push_back(ranked[j].second);
                    scores[i].push_back(ranked[j].first);
                }
            });
        }
    }
    error.rethrow();
}

} // namespace zerop_diag_cpu
