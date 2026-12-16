#pragma once

// Dependency-free CA-only ca_reflect 55D featurizer plus 0PDBv4 createdb quantization.
//
// Numerical contract:
//   1. featurize_ca_soa() mirrors src/zerop/features.py in float64, including numpy's
//      pairwise-reduction order for short arrays and true IEEE division.
//   2. quantize_createdb_rows() mirrors the float32 normalization + u8/rscale loop in
//      sw_fast_0p_mmap.cpp run_createdb().  The two stages are intentionally separate:
//      createdb receives already-normalized feature rows and renormalizes them once more.
//
// All mutable state lives in Workspace.  Reuse one Workspace per worker thread; there are no
// shared mutable tables, no OpenMP-critical sections, and no per-residue heap allocations.

#include "zerop_ca_d16.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

#if defined(__AVX2__) && !defined(__CUDACC__)
#include <immintrin.h>
#endif

// Keep the NumPy geometry's multiply and add steps separate. The createdb
// norm below explicitly fuses its scalar tail to match the Broadwell createdb binary.
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#pragma GCC push_options
#pragma GCC optimize ("fp-contract=off")
#elif defined(__clang__) && !defined(__CUDACC__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace zerop_feat55 {

constexpr int DIM = 55;
constexpr int KMAX = 4;
constexpr int Q_INT8_MAX = 90;

constexpr std::array<int, 45> OFF_LP = {
    0,0,0,0,0,0,0,0,0,
    1,1,1,1,1,1,1,1,
    2,2,2,2,2,2,2,
    3,3,3,3,3,3,
    4,4,4,4,4,
    5,5,5,5,
    6,6,6,
    7,7,
    8
};
constexpr std::array<int, 45> OFF_CP = {
    1,2,3,4,5,6,7,8,9,
    2,3,4,5,6,7,8,9,
    3,4,5,6,7,8,9,
    4,5,6,7,8,9,
    5,6,7,8,9,
    6,7,8,9,
    7,8,9,
    8,9,
    9
};

// ---------------------------------------------------------------------------
// Correctly rounded exp for the neighbour weights, shared by the CPU featurizer and
// the CUDA port (zerop_feat55_cuda.cuh). libm exp is not correctly rounded (glibc 2.43
// differs from a quad-precision reference on 0.08% of weight arguments; CUDA exp on 6%),
// so CPU and GPU only agree bit for bit when both evaluate this function. It uses
// double-double arithmetic (~100 bits) and rounds once; every operation is an explicit
// IEEE round-to-nearest step so neither compiler can contract or reorder it.
#if defined(__CUDACC__)
#define ZP_HD __host__ __device__
#else
#define ZP_HD
#endif
ZP_HD inline double zp_mul(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}
ZP_HD inline double zp_add(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}
ZP_HD inline double zp_sub(double a, double b) {
#if defined(__CUDA_ARCH__)
    return __dsub_rn(a, b);
#else
    return a - b;
#endif
}
ZP_HD inline double zp_fma(double a, double b, double c) {
#if defined(__CUDA_ARCH__)
    return __fma_rn(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}
ZP_HD inline void zp_two_sum(double a, double b, double& s, double& e) {
    s = zp_add(a, b);
    const double bb = zp_sub(s, a);
    e = zp_add(zp_sub(a, zp_sub(s, bb)), zp_sub(b, bb));
}
ZP_HD inline void zp_quick_sum(double a, double b, double& s, double& e) {
    s = zp_add(a, b);
    e = zp_sub(b, zp_sub(s, a));
}
ZP_HD inline void zp_dd_mul(double ah, double al, double bh, double bl, double& h, double& l) {
    const double p = zp_mul(ah, bh);
    double e = zp_fma(ah, bh, -p);
    e = zp_fma(ah, bl, e);
    e = zp_fma(al, bh, e);
    zp_quick_sum(p, e, h, l);
}
ZP_HD inline void zp_dd_add(double ah, double al, double bh, double bl, double& h, double& l) {
    double s, e;
    zp_two_sum(ah, bh, s, e);
    e = zp_add(e, zp_add(al, bl));
    zp_quick_sum(s, e, h, l);
}
// Valid for results in the normal range (x > -708); smaller x returns ldexp of the
// double-double value, which may then round twice. Weight arguments are -d^2/32.
ZP_HD inline double zp_exp(double x) {
    if (!(x == x)) return x;
    if (x > 709.0) return HUGE_VAL;
    if (x < -745.2) return 0.0;
    // 1/n! as double-double, n = 1..12 (quad-precision values split into hi + lo).
    constexpr double F[12][2] = {
        {0x1p+0, 0x0p+0},
        {0x1p-1, 0x0p+0},
        {0x1.5555555555555p-3, 0x1.5555555555555p-57},
        {0x1.5555555555555p-5, 0x1.5555555555555p-59},
        {0x1.1111111111111p-7, 0x1.1111111111111p-63},
        {0x1.6c16c16c16c17p-10, -0x1.f49f49f49f49fp-65},
        {0x1.a01a01a01a01ap-13, 0x1.a01a01a01a01ap-73},
        {0x1.a01a01a01a01ap-16, 0x1.a01a01a01a01ap-76},
        {0x1.71de3a556c734p-19, -0x1.c154f8ddc6cp-73},
        {0x1.27e4fb7789f5cp-22, 0x1.cbbc05b4fa99ap-76},
        {0x1.ae64567f544e4p-26, -0x1.c062e06d1f209p-80},
        {0x1.1eed8eff8d898p-29, -0x1.2aec959e14c06p-83},
    };
    constexpr double LN2H = 0x1.62e42fefa39efp-1, LN2L = 0x1.abc9e3b39803fp-56;
    const double k = rint(zp_mul(x, 0x1.71547652b82fep0));
    // r = x - k ln2 in double-double, then scaled by 2^-10 (exact).
    const double ph = zp_mul(k, LN2H), pe = zp_fma(k, LN2H, -ph);
    double rh, rl;
    zp_two_sum(x, -ph, rh, rl);
    rl = zp_sub(zp_sub(rl, pe), zp_mul(k, LN2L));
    zp_quick_sum(rh, rl, rh, rl);
    rh = zp_mul(rh, 0x1p-10);
    rl = zp_mul(rl, 0x1p-10);
    // expm1(r) by Horner over 1/n!, then expm1(2a) = expm1(a) (expm1(a) + 2) ten times.
    double ch = F[11][0], cl = F[11][1];
    for (int n = 10; n >= 0; --n) {
        zp_dd_mul(ch, cl, rh, rl, ch, cl);
        zp_dd_add(ch, cl, F[n][0], F[n][1], ch, cl);
    }
    zp_dd_mul(ch, cl, rh, rl, ch, cl);
    for (int i = 0; i < 10; ++i) {
        double th, tl;
        zp_dd_add(ch, cl, 2.0, 0.0, th, tl);
        zp_dd_mul(ch, cl, th, tl, ch, cl);
    }
    double yh, yl;
    zp_dd_add(1.0, 0.0, ch, cl, yh, yl);
    return ldexp(zp_add(yh, yl), int(k));
}

struct Vec3 {
    double x, y, z;
};

inline Vec3 vsub(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 vmul(const Vec3& a, double s) { return {a.x * s, a.y * s, a.z * s}; }
inline double vdot(const Vec3& a, const Vec3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
inline double vnorm(const Vec3& a) { return std::sqrt(vdot(a, a)); }
inline Vec3 vcross(const Vec3& a, const Vec3& b) {
    return {a.y * b.z - a.z * b.y,
            a.z * b.x - a.x * b.z,
            a.x * b.y - a.y * b.x};
}
inline Vec3 vunit(const Vec3& a) {
    const double n = vnorm(a);
    const double d = std::max(n, 1e-10);  // np.maximum: NaN propagates through std::max here.
    return {a.x / d, a.y / d, a.z / d};
}
inline bool vfin(const Vec3& a) {
    return std::isfinite(a.x) && std::isfinite(a.y) && std::isfinite(a.z);
}

// numpy's pairwise reduction shape for contiguous float64/float32 arrays.  The 8-way
// unrolled n<=128 path matters even for the small moment tables because it is not the
// same rounding order as a scalar loop.
template<typename T>
inline T npy_pairwise_sum(const T* a, size_t n) {
    if (n == 0) return T(0);
    if (n < 8) {
        T r = T(0);
        for (size_t i = 0; i < n; ++i) r += a[i];
        return r;
    }
    if (n <= 128) {
        T r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3];
        T r4 = a[4], r5 = a[5], r6 = a[6], r7 = a[7];
        size_t i = 8;
        for (; i + 8 <= n; i += 8) {
            r0 += a[i + 0]; r1 += a[i + 1]; r2 += a[i + 2]; r3 += a[i + 3];
            r4 += a[i + 4]; r5 += a[i + 5]; r6 += a[i + 6]; r7 += a[i + 7];
        }
        T res = ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7));
        for (; i < n; ++i) res += a[i];
        return res;
    }
    // numpy rounds the recursive split down to a multiple of the 8-wide unroll.
    size_t n2 = n / 2;
    n2 -= n2 % 8;
    return npy_pairwise_sum(a, n2) + npy_pairwise_sum(a + n2, n - n2);
}

inline double np_log1p_separation(double x) {
    // The input is an integer separation. Use log(1 + x) to preserve the
    // reference rounding for small separations (e.g. glibc log1p(2) is one ulp lower).
    return std::log(1.0 + x);
}

struct Moments {
    double mu[10];
    double sd[10];
};

struct Workspace {
    struct NeighborWeight {
        double arg = 1.0;  // A cache miss for every nonpositive weight argument.
        double value = 0.0;
    };

    std::vector<Vec3> ca;
    std::vector<Vec3> vc;
    std::vector<Vec3> u1;
    std::vector<Vec3> u2;
    std::vector<Vec3> u12_unit;
    std::vector<double> u1_dot_u2, log_sep;
    std::vector<int32_t> seg;
    std::vector<uint8_t> frame_ok;
    std::vector<uint8_t> inside;
    std::vector<double> vcx, vcy, vcz;
    std::vector<int> inside_orig_j;
    std::vector<NeighborWeight> weight_cache;
    std::unordered_map<int, Moments> moments_cache;
    bool radial_init = false;
    double mu_r = 0.0;
    double sd_r = 0.0;

    void resize(int L) {
        ca.resize((size_t)L);
        vc.resize((size_t)L);
        u1.resize((size_t)L);
        u2.resize((size_t)L);
        u12_unit.resize((size_t)L);
        u1_dot_u2.resize((size_t)L);
        seg.resize((size_t)L);
        frame_ok.resize((size_t)L);
        inside.resize((size_t)L);
        vcx.clear();
        vcy.clear();
        vcz.clear();
        inside_orig_j.clear();
        vcx.reserve((size_t)L);
        vcy.reserve((size_t)L);
        vcz.reserve((size_t)L);
        inside_orig_j.reserve((size_t)L);
    }

    double neighbor_weight(double arg) {
        // A pair may be selected in both directions. Match the exact argument
        // since a top-K partner need not select the query in its own row.
        uint64_t bits;
        std::memcpy(&bits, &arg, sizeof(bits));
        const size_t slot = (bits ^ (bits >> 18) ^ (bits >> 36)) & (weight_cache.size() - 1);
        auto& entry = weight_cache[slot];
        if (entry.arg != arg) entry = {arg, zp_exp(arg)};
        return entry.value;
    }
};

inline void init_radial_moments(Workspace& ws) {
    if (ws.radial_init) return;
    constexpr int N = 2049;
    // Heap storage: three 2049-double tables on the stack overflowed OpenMP worker
    // stacks when RLIMIT_STACK is unlimited (observed as a SIGSEGV, rc=139, on a cluster node).
    std::vector<double> rg(N), wr(N), tmp(N);
    // np.linspace(3.8, 20.0, 2049): arange * step + start, with the endpoint overwritten.
    const double step = (20.0 - 3.8) / double(N - 1);
    for (int i = 0; i < N; ++i) {
        rg[i] = double(i) * step + 3.8;
    }
    rg[N - 1] = 20.0;
    for (int i = 0; i < N; ++i) {
        const double r2 = rg[i] * rg[i];
        wr[i] = r2 * std::exp(-r2 / 32.0);
    }
    const double wsum = npy_pairwise_sum(wr.data(), N);
    for (int i = 0; i < N; ++i) {
        wr[i] = wr[i] / wsum;
        tmp[i] = wr[i] * rg[i];
    }
    const double mu = npy_pairwise_sum(tmp.data(), N);
    for (int i = 0; i < N; ++i) {
        const double d = rg[i] - mu;
        tmp[i] = wr[i] * (d * d);
    }
    ws.mu_r = mu;
    ws.sd_r = std::sqrt(npy_pairwise_sum(tmp.data(), N));
    ws.radial_init = true;
}

inline const Moments& moments_for_length(Workspace& ws, int L) {
    auto it = ws.moments_cache.find(L);
    if (it != ws.moments_cache.end()) return it->second;

    init_radial_moments(ws);
    Moments m{};
    const double s_cos = 1.0 / std::sqrt(3.0);
    const double s_chir1 = std::sqrt(2.0) / 3.0;
    double sd_sep4 = 3.0;
    double sd_log = np_log1p_separation(double(std::max(L, 2)));
    double mu_f = 0.1;
    double sd_f = 0.15;

    if (L >= 4) {
        const int nd = L - 2;
        std::vector<double> wt((size_t)nd), tmp((size_t)nd), f((size_t)nd);
        for (int d = 2; d < L; ++d) {
            const double dd = double(d);
            wt[(size_t)d - 2] = (double(L) - dd) * std::pow(dd, -1.5);
        }
        const double wsum = npy_pairwise_sum(wt.data(), wt.size());
        for (int d = 2; d < L; ++d) wt[(size_t)d - 2] = wt[(size_t)d - 2] / wsum;

        for (int d = 2; d < L; ++d) {
            const double dd = double(d);
            const double c = std::min(dd, 4.0);
            tmp[(size_t)d - 2] = wt[(size_t)d - 2] * (c * c);
        }
        sd_sep4 = std::sqrt(npy_pairwise_sum(tmp.data(), tmp.size()));

        for (int d = 2; d < L; ++d) {
            const double lg = np_log1p_separation(double(d));
            tmp[(size_t)d - 2] = wt[(size_t)d - 2] * (lg * lg);
        }
        sd_log = std::sqrt(npy_pairwise_sum(tmp.data(), tmp.size()));

        for (int d = 2; d < L; ++d) {
            const double dd = double(d);
            f[(size_t)d - 2] = dd / double(L);
            tmp[(size_t)d - 2] = wt[(size_t)d - 2] * f[(size_t)d - 2];
        }
        mu_f = npy_pairwise_sum(tmp.data(), tmp.size());
        for (int d = 2; d < L; ++d) {
            const double ff = f[(size_t)d - 2];
            tmp[(size_t)d - 2] = wt[(size_t)d - 2] * (ff * ff);
        }
        const double e2 = npy_pairwise_sum(tmp.data(), tmp.size());
        sd_f = std::sqrt(std::max(e2 - mu_f * mu_f, 1e-6));
    }

    m.mu[0] = 1.0 / 3.0; m.mu[1] = 0.0; m.mu[2] = 0.0; m.mu[3] = 0.0;
    m.mu[4] = ws.mu_r;   m.mu[5] = 0.0; m.mu[6] = 0.0; m.mu[7] = mu_f;
    m.mu[8] = 0.0;       m.mu[9] = 0.0;
    m.sd[0] = 0.5 * s_cos; m.sd[1] = s_cos; m.sd[2] = s_cos; m.sd[3] = s_cos;
    m.sd[4] = ws.sd_r;     m.sd[5] = sd_sep4; m.sd[6] = sd_log; m.sd[7] = sd_f;
    m.sd[8] = s_chir1;     m.sd[9] = s_cos;

    auto inserted = ws.moments_cache.emplace(L, m);
    return inserted.first->second;
}

// Populate segment ids using the same CA-distance rule as zerop.structure segments():
// a peptide-like CA-CA distance strictly inside (2.5, 4.5) Angstrom continues a segment.
inline void segments_ca_soa(const float* ca_soa, int L, int32_t* out_seg) {
    int32_t seg_id = 1;
    for (int i = 0; i < L; ++i) {
        if (i > 0) {
            const double dx = double(ca_soa[i]) - double(ca_soa[i - 1]);
            const double dy = double(ca_soa[L + i]) - double(ca_soa[L + i - 1]);
            const double dz = double(ca_soa[2 * L + i]) - double(ca_soa[2 * L + i - 1]);
            const double d = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (!(d > 2.5 && d < 4.5)) ++seg_id;
        }
        out_seg[i] = seg_id;
    }
}

inline float numpy_nan_to_num_to_float(double v) {
    if (std::isnan(v)) return 0.0f;
    if (std::isinf(v)) return static_cast<float>(std::copysign(std::numeric_limits<double>::max(), v));
    return static_cast<float>(v);
}

// Compute the Python-normalized ca_reflect feature rows.  out_feat is L*55 float32.
// ca_soa is 0PDBv4/foldseek-style SoA: x[0..L), y[L..2L), z[2L..3L).
inline void featurize_ca_soa(const float* ca_soa, int L, float* out_feat, Workspace& ws,
                             const int32_t* segment_ids = nullptr) {
    if (!ca_soa || !out_feat || L <= 0) return;
    ws.resize(L);
    if (!segment_ids) segments_ca_soa(ca_soa, L, ws.seg.data());
    const int32_t* seg = segment_ids ? segment_ids : ws.seg.data();

    for (int i = 0; i < L; ++i) {
        ws.ca[i] = {double(ca_soa[i]), double(ca_soa[L + i]), double(ca_soa[2 * L + i])};
    }

    for (int i = 0; i < L; ++i) {
        ws.frame_ok[i] = vfin(ws.ca[i]) ? 1u : 0u;
        ws.inside[i] = 0u;
        if (i >= 1 && i <= L - 2) {
            ws.inside[i] = (seg[i - 1] == seg[i] && seg[i] == seg[i + 1]) ? 1u : 0u;
        }
        if (ws.inside[i]) {
            const Vec3 cand = {
                2.0 * ws.ca[i].x - 0.5 * (ws.ca[i - 1].x + ws.ca[i + 1].x),
                2.0 * ws.ca[i].y - 0.5 * (ws.ca[i - 1].y + ws.ca[i + 1].y),
                2.0 * ws.ca[i].z - 0.5 * (ws.ca[i - 1].z + ws.ca[i + 1].z),
            };
            ws.vc[i] = vfin(cand) ? cand : ws.ca[i];
            ws.vcx.push_back(ws.vc[i].x);
            ws.vcy.push_back(ws.vc[i].y);
            ws.vcz.push_back(ws.vc[i].z);
            ws.inside_orig_j.push_back(i);
        }
        const int prev = std::max(i - 1, 0);
        const int nxt = std::min(i + 1, L - 1);
        ws.u1[i] = vunit(vsub(ws.ca[i], ws.ca[prev]));
        ws.u2[i] = vunit(vsub(ws.ca[nxt], ws.ca[i]));
        ws.u1_dot_u2[i] = vdot(ws.u1[i], ws.u2[i]);
        if (ws.inside[i]) ws.u12_unit[i] = vunit(vcross(ws.u1[i], ws.u2[i]));
    }

    const int n_inside = int(ws.inside_orig_j.size());
    ws.weight_cache.assign(1024, {});
    if (ws.log_sep.size() < size_t(L)) {
        const size_t old_size = ws.log_sep.size();
        ws.log_sep.resize(L);
        for (size_t d = old_size; d < size_t(L); ++d)
            ws.log_sep[d] = np_log1p_separation(double(d));
    }

    const Moments& mom = moments_for_length(ws, L);
    double pair_mu[45], pair_sd[45];
    for (int m = 0; m < 45; ++m) {
        const int r = OFF_LP[m], c = OFF_CP[m];
        pair_mu[m] = mom.mu[r] * mom.mu[c];
        pair_sd[m] = mom.sd[r] * mom.sd[c];
    }
    const int K = std::min(4, std::max(L - 1, 1));
    const double sqrt10 = std::sqrt(10.0);
    const double sqrt45 = std::sqrt(45.0);
    const double inv_L_denom = double(L);

    for (int i = 0; i < L; ++i) {
        float* out_row = out_feat + (size_t)i * DIM;
        std::memset(out_row, 0, DIM * sizeof(float));
        if (L < 3 || !ws.frame_ok[i] || !ws.inside[i]) continue;

        const int si = seg[i];
        constexpr double inf = std::numeric_limits<double>::infinity();
        double best_d[KMAX] = {inf, inf, inf, inf};
        double best_d2[KMAX] = {inf, inf, inf, inf};
        int best_j[KMAX] = {0, 1, 2, 3};
        // An interior query shares its segment with both adjacent residues.
        // Count eligible partners before screening, including non-finite centers.
        const bool any_good = n_inside > 1 + ws.inside[i - 1] + ws.inside[i + 1];
        const int excluded = any_good ? 1 : 0;
        const Vec3 center = ws.vc[i];
        const auto insert = [&](int k, double d2) {
            // Correctly rounded sqrt is monotone. Rank by sqrt itself so ties
            // in the rounded distance keep the original ascending-index order.
            if (!(d2 <= best_d2[K - 1])) return;
            const int j = ws.inside_orig_j[k];
            if (std::abs(j - i) <= excluded) return;
            const double dist = std::sqrt(d2);
            if (dist < best_d[K - 1]) {
                int pos = K - 1;
                while (pos > 0 && dist < best_d[pos - 1]) {
                    best_d[pos] = best_d[pos - 1];
                    best_d2[pos] = best_d2[pos - 1];
                    best_j[pos] = best_j[pos - 1];
                    --pos;
                }
                best_d[pos] = dist;
                best_d2[pos] = d2;
                best_j[pos] = j;
            }
        };
        const auto scan_one = [&](int k) {
            const double dx = ws.vcx[k] - center.x;
            const double dy = ws.vcy[k] - center.y;
            const double dz = ws.vcz[k] - center.z;
            insert(k, (dx * dx + dy * dy) + dz * dz);
        };

        int k = 0;
#if defined(__AVX2__) && !defined(__CUDACC__)
        for (; k < n_inside && best_d2[K - 1] == inf; ++k) scan_one(k);
        const __m256d cx = _mm256_set1_pd(center.x);
        const __m256d cy = _mm256_set1_pd(center.y);
        const __m256d cz = _mm256_set1_pd(center.z);
        for (; k <= n_inside - 4; k += 4) {
            const __m256d dx = _mm256_sub_pd(_mm256_loadu_pd(ws.vcx.data() + k), cx);
            const __m256d dy = _mm256_sub_pd(_mm256_loadu_pd(ws.vcy.data() + k), cy);
            const __m256d dz = _mm256_sub_pd(_mm256_loadu_pd(ws.vcz.data() + k), cz);
            const __m256d xy = _mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy));
            const __m256d d2 = _mm256_add_pd(xy, _mm256_mul_pd(dz, dz));
            const __m256d limit = _mm256_set1_pd(best_d2[K - 1]);
            unsigned mask = unsigned(_mm256_movemask_pd(_mm256_cmp_pd(d2, limit, _CMP_LE_OQ)));
            if (!mask) continue;
            double lane_d2[4];
            _mm256_storeu_pd(lane_d2, d2);
            // The rounded K-th distance can only decrease during this block.
            while (mask) {
                const int lane = __builtin_ctz(mask);
                insert(k + lane, lane_d2[lane]);
                mask &= mask - 1;
            }
        }
#endif
        for (; k < n_inside; ++k) scan_one(k);

        // NumPy's stable argsort places masked (+Inf) entries after finite
        // partners and before NaNs. Keep the exact distinct filler indices
        // because an invariant evaluated at a zero-weight index can be NaN.
        if (!std::isfinite(best_d[K - 1])) {
            int finite = 0;
            while (finite < K && std::isfinite(best_d[finite])) ++finite;
            if (!finite) continue;
            int filled = finite;
            for (int j = 0; j < L && filled < K; ++j) {
                if (std::find(best_j, best_j + finite, j) != best_j + finite) continue;
                const bool eligible = ws.inside[j] &&
                    (any_good ? !(seg[j] == si && std::abs(j - i) <= 1) : j != i);
                if (eligible && std::isnan(vnorm(vsub(ws.vc[j], ws.vc[i])))) continue;
                best_j[filled++] = j;
            }
            if (filled != K) continue;
        }

        double w[KMAX] = {0.0, 0.0, 0.0, 0.0};
        double wsum = 0.0;
        bool any_finite = false;
        for (int a = 0; a < K; ++a) {
            if (std::isfinite(best_d[a])) {
                any_finite = true;
                const double d2 = best_d[a] * best_d[a];
                w[a] = ws.neighbor_weight(-d2 / 32.0);
                wsum += w[a];
            }
        }
        if (!any_finite) continue;
        const double wden = std::max(wsum, 1e-30);
        for (int a = 0; a < K; ++a) w[a] = w[a] / wden;

        double raw[KMAX][10];
        for (int a = 0; a < K; ++a) {
            const int sj = std::min(std::max(best_j[a], 1), L - 2);
            const Vec3& u3 = ws.u1[sj];
            const Vec3& u4 = ws.u2[sj];
            const Vec3 dca = vsub(ws.ca[sj], ws.ca[i]);
            const double r = vnorm(dca);
            const double rden = std::max(r, 1e-10);
            const Vec3 u5{dca.x / rden, dca.y / rden, dca.z / rden};
            const double sep = double(sj - i);
            const double sgn = (sep > 0.0) ? 1.0 : ((sep < 0.0) ? -1.0 : 0.0);
            const double asep = std::fabs(sep);

            raw[a][0] = ws.u1_dot_u2[sj];
            raw[a][1] = vdot(ws.u1[i], u4);
            raw[a][2] = vdot(ws.u2[i], u3);
            raw[a][3] = vdot(ws.u1[i], u3);
            raw[a][4] = r;
            raw[a][5] = sgn * std::min(asep, 4.0);
            raw[a][6] = sgn * ws.log_sep[size_t(asep)];
            raw[a][7] = asep / inv_L_denom;
            raw[a][8] = vdot(vcross(ws.u1[i], u3), u5);
            raw[a][9] = vdot(ws.u12_unit[i], u5);
        }

        double p_bar[10] = {};
        for (int k = 0; k < 10; ++k) {
            for (int a = 0; a < K; ++a) p_bar[k] += w[a] * raw[a][k];
        }

        double unorm[DIM];
        for (int k = 0; k < 10; ++k) {
            unorm[k] = ((p_bar[k] - mom.mu[k]) / mom.sd[k]) / sqrt10;
        }
        for (int m = 0; m < 45; ++m) {
            const int r = OFF_LP[(size_t)m];
            const int c = OFF_CP[(size_t)m];
            double prc = 0.0;
            for (int a = 0; a < K; ++a) prc += w[a] * (raw[a][r] * raw[a][c]);
            // Keep both divisions in their original order and rounding.
            unorm[10 + m] = ((prc - mom.mu[r] * p_bar[c] - mom.mu[c] * p_bar[r] + pair_mu[m])
                             / pair_sd[m]) / sqrt45;
        }

        float x[DIM];
        float x2[DIM];
        for (int d = 0; d < DIM; ++d) {
            x[d] = numpy_nan_to_num_to_float(unorm[d]);
            x2[d] = x[d] * x[d];
        }
        const float nrm2 = npy_pairwise_sum(x2, DIM);
        const float den = std::max(std::sqrt(nrm2), 1e-8f);
        for (int d = 0; d < DIM; ++d) out_row[d] = x[d] / den;
    }
}

// Exactly the quantization loop in run_createdb(): sequential float32 norm accumulation,
// reciprocal multiplication, max_abs scaling by Q_INT8_MAX, lrintf, clamp, +90 bias.
inline void quantize_createdb_rows(const float* feat_f32, int L, uint8_t* feat_u8, float* rscale_f32, int dim = DIM) {
    for (int r = 0; r < L; ++r) {
        const float* src = feat_f32 + (size_t)r * dim;
        uint8_t* dst = feat_u8 + (size_t)r * dim;
        float row[64];
        float nrm2 = 0.0f;
        // The gallery's Broadwell createdb multiplies groups of eight and
        // four before sequential addition, then uses FMA for the last 0–3.
        const int tail = dim - dim % 4;
        for (int k = 0; k < tail; ++k) nrm2 += src[k] * src[k];
        for (int k = tail; k < dim; ++k) nrm2 = std::fma(src[k], src[k], nrm2);
        const float inv_nrm = 1.0f / std::max(std::sqrt(nrm2), 1e-8f);
        float max_abs = 0.0f;
        for (int k = 0; k < dim; ++k) {
            row[k] = src[k] * inv_nrm;
            max_abs = std::max(max_abs, std::abs(row[k]));
        }
        const float sq = (max_abs > 1e-12f) ? (max_abs / float(Q_INT8_MAX)) : 0.0f;
        const float inv_q = (max_abs > 1e-12f) ? (float(Q_INT8_MAX) / max_abs) : 0.0f;
        rscale_f32[r] = sq;
        for (int k = 0; k < dim; ++k) {
            int qv = static_cast<int>(std::lrintf(row[k] * inv_q));
            qv = std::max(-Q_INT8_MAX, std::min(Q_INT8_MAX, qv));
            dst[k] = static_cast<uint8_t>(qv + Q_INT8_MAX);
        }
    }
}

inline void featurize_quantize_ca_soa(const float* ca_soa, int L, float* feat_f32,
                                      uint8_t* feat_u8, float* rscale_f32,
                                      Workspace& ws, const int32_t* segment_ids = nullptr) {
    featurize_ca_soa(ca_soa, L, feat_f32, ws, segment_ids);
    quantize_createdb_rows(feat_f32, L, feat_u8, rscale_f32);
}

struct Rows {
    const uint8_t* features;
    const float* scales;
};

struct RowBuffer {
    Workspace workspace;
    std::vector<float> ca, features, scales;
    std::vector<uint8_t> quantized;
    std::vector<int32_t> segments;

    template<class DB>
    Rows get(const DB& db, uint32_t id) {
        const auto& dom = db.doms[id];
        if (!db.compact_features)
            return {db.feat_u8 + dom.res_off * db.hdr->dim, db.rscale_f32 + dom.res_off};
        const size_t size = size_t(dom.L) * DIM;
        features.resize(size);
        quantized.resize(size);
        scales.resize(dom.L);
        const int32_t* seg = db.segment_ids ? db.segment_ids + dom.res_off : nullptr;
        if (db.ca_d16.segment_breaks) {
            segments.resize(dom.L);
            ca_d16_decode_segments(db.ca_d16, dom.res_off, dom.L, segments.data());
            seg = segments.data();
        }
        featurize_quantize_ca_soa(db.get_ca_ptr(id, ca), dom.L, features.data(),
                                 quantized.data(), scales.data(), workspace, seg);
        return {quantized.data(), scales.data()};
    }
};

}  // namespace zerop_feat55

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
#pragma GCC pop_options
#elif defined(__clang__) && !defined(__CUDACC__)
#pragma STDC FP_CONTRACT DEFAULT
#endif
