#pragma once

// CUDA port of zerop_feat55.h: CA-only ca_reflect 55D features plus 0PDBv4 createdb
// quantization, computed on the device for compact (Option D) galleries.
//
// Numerical contract: every floating-point operation mirrors zerop_feat55.h in the same
// order. Products and sums use explicit round-to-nearest intrinsics (__dmul_rn, __dadd_rn,
// __fmul_rn, ...) so nvcc cannot contract them into FMAs. The only deliberate FMAs are the
// three tail terms of the createdb norm, which the host code also fuses. Host-computed
// tables supply the per-length moments and log(1 + separation); the neighbour weights use
// zerop_feat55::zp_exp, the correctly rounded exp shared with the CPU featurizer.
//
// Equivalence of the kNN filter: a candidate is skipped when its squared distance exceeds
// the squared distance of the current K-th best. sqrt is correctly rounded and therefore
// monotone, so such a candidate cannot satisfy the host's strict `dist < best_d[K-1]`.

#include <cuda_runtime.h>
#include <cstdint>
#include <cfloat>
#include "zerop_feat55.h"

namespace zerop_feat55_gpu {

using Moments = zerop_feat55::Moments;

// Same 64-byte layout as PackedResidue in sw_fast_0p_gpu.cu (static_asserted there).
struct alignas(64) PackedOut {
    int8_t feat[56];
    float rscale;
    uint8_t aa;
    uint8_t conf;
    uint8_t pad[2];
};
static_assert(sizeof(PackedOut) == 64, "PackedOut must be 64 bytes");

struct Args {
    // Slice-local, domain-contiguous layout. A domain starting at slice residue s with
    // length L stores x at ca[3s + k], y at ca[3s + L + k], z at ca[3s + 2L + k].
    const float* ca = nullptr;
    const int32_t* seg = nullptr;
    const uint32_t* dstart = nullptr;   // per residue: slice-local start of its domain
    const uint32_t* dlen = nullptr;     // per residue: length of its domain
    const uint8_t* aa = nullptr;
    const uint8_t* conf = nullptr;      // nullptr -> 255
    const Moments* moments = nullptr;   // indexed by domain length
    const double* log1p = nullptr;      // log(1 + n) for n in [0, max_L]
    double3* vc = nullptr;
    double3* u1 = nullptr;
    double3* u2 = nullptr;
    double3* u12 = nullptr;
    uint8_t* inside = nullptr;
    PackedOut* out = nullptr;
    uint64_t n = 0;
    double sqrt10 = 0.0;
    double sqrt45 = 0.0;
};

__device__ __forceinline__ double3 d3sub(double3 a, double3 b) {
    return make_double3(__dsub_rn(a.x, b.x), __dsub_rn(a.y, b.y), __dsub_rn(a.z, b.z));
}
__device__ __forceinline__ double d3dot(double3 a, double3 b) {
    return __dadd_rn(__dadd_rn(__dmul_rn(a.x, b.x), __dmul_rn(a.y, b.y)), __dmul_rn(a.z, b.z));
}
__device__ __forceinline__ double d3norm(double3 a) { return __dsqrt_rn(d3dot(a, a)); }
__device__ __forceinline__ double3 d3cross(double3 a, double3 b) {
    return make_double3(__dsub_rn(__dmul_rn(a.y, b.z), __dmul_rn(a.z, b.y)),
                        __dsub_rn(__dmul_rn(a.z, b.x), __dmul_rn(a.x, b.z)),
                        __dsub_rn(__dmul_rn(a.x, b.y), __dmul_rn(a.y, b.x)));
}
__device__ __forceinline__ double3 d3unit(double3 a) {
    const double n = d3norm(a);
    const double d = (n < 1e-10) ? 1e-10 : n;  // std::max(n, 1e-10), NaN propagates
    return make_double3(__ddiv_rn(a.x, d), __ddiv_rn(a.y, d), __ddiv_rn(a.z, d));
}
__device__ __forceinline__ bool d3fin(double3 a) {
    return isfinite(a.x) && isfinite(a.y) && isfinite(a.z);
}
__device__ __forceinline__ double3 load_ca(const float* ca, uint32_t s, uint32_t L, uint32_t k) {
    const float* b = ca + 3ull * s;
    return make_double3((double)b[k], (double)b[L + k], (double)b[2u * L + k]);
}

// Pass 1: frame vectors and the interior flag for every residue in the slice.
__global__ void feat55_prep_kernel(Args a) {
    const uint64_t r = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= a.n) return;
    const uint32_t s = a.dstart[r], L = a.dlen[r];
    const int i = (int)(r - s);
    const double3 ci = load_ca(a.ca, s, L, (uint32_t)i);
    uint8_t ins = 0;
    if (i >= 1 && i <= (int)L - 2)
        ins = (a.seg[r - 1] == a.seg[r] && a.seg[r] == a.seg[r + 1]) ? 1u : 0u;
    double3 vc = ci;
    if (ins) {
        const double3 p = load_ca(a.ca, s, L, (uint32_t)(i - 1));
        const double3 q = load_ca(a.ca, s, L, (uint32_t)(i + 1));
        const double3 cand = make_double3(
            __dsub_rn(__dmul_rn(2.0, ci.x), __dmul_rn(0.5, __dadd_rn(p.x, q.x))),
            __dsub_rn(__dmul_rn(2.0, ci.y), __dmul_rn(0.5, __dadd_rn(p.y, q.y))),
            __dsub_rn(__dmul_rn(2.0, ci.z), __dmul_rn(0.5, __dadd_rn(p.z, q.z))));
        if (d3fin(cand)) vc = cand;
    }
    const int prev = i - 1 > 0 ? i - 1 : 0;
    const int nxt = i + 1 < (int)L - 1 ? i + 1 : (int)L - 1;
    const double3 u1 = d3unit(d3sub(ci, load_ca(a.ca, s, L, (uint32_t)prev)));
    const double3 u2 = d3unit(d3sub(load_ca(a.ca, s, L, (uint32_t)nxt), ci));
    a.vc[r] = vc;
    a.u1[r] = u1;
    a.u2[r] = u2;
    a.u12[r] = d3unit(d3cross(u1, u2));
    a.inside[r] = ins;
}

__device__ __forceinline__ float nan_to_num_f(double v) {
    if (isnan(v)) return 0.0f;
    if (isinf(v)) return (float)(v > 0 ? DBL_MAX : -DBL_MAX);
    return (float)v;
}

__device__ __forceinline__ void write_row(PackedOut* o, const float* f, uint8_t aa, uint8_t conf) {
    // quantize_createdb_rows(): sequential norm with the last 55 % 4 terms fused.
    float nrm2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 52; ++k) nrm2 = __fadd_rn(nrm2, __fmul_rn(f[k], f[k]));
    #pragma unroll
    for (int k = 52; k < 55; ++k) nrm2 = __fmaf_rn(f[k], f[k], nrm2);
    float sn = __fsqrt_rn(nrm2);
    const float inv_nrm = __fdiv_rn(1.0f, (sn < 1e-8f) ? 1e-8f : sn);
    float row[55];
    float max_abs = 0.0f;
    #pragma unroll
    for (int k = 0; k < 55; ++k) {
        row[k] = __fmul_rn(f[k], inv_nrm);
        const float ab = fabsf(row[k]);
        max_abs = (max_abs < ab) ? ab : max_abs;
    }
    const bool nz = max_abs > 1e-12f;
    const float sq = nz ? __fdiv_rn(max_abs, 90.0f) : 0.0f;
    const float inv_q = nz ? __fdiv_rn(90.0f, max_abs) : 0.0f;
    int8_t q[56];
    #pragma unroll
    for (int k = 0; k < 55; ++k) {
        // std::lrintf returns long; NaN maps to LONG_MIN whose int truncation is 0.
        int qv = (int)__float2ll_rn(__fmul_rn(row[k], inv_q));
        qv = qv < -90 ? -90 : (qv > 90 ? 90 : qv);
        q[k] = (int8_t)qv;
    }
    q[55] = 0;
    uint32_t* dst = reinterpret_cast<uint32_t*>(o->feat);
    #pragma unroll
    for (int w = 0; w < 14; ++w) {
        dst[w] = (uint32_t)(uint8_t)q[4 * w] | ((uint32_t)(uint8_t)q[4 * w + 1] << 8) |
                 ((uint32_t)(uint8_t)q[4 * w + 2] << 16) | ((uint32_t)(uint8_t)q[4 * w + 3] << 24);
    }
    o->rscale = sq;
    o->aa = aa;
    o->conf = conf;
    o->pad[0] = o->pad[1] = 0;
}

// Pass 2: neighbours, invariants, normalisation and quantisation for one residue per thread.
__global__ void __launch_bounds__(128) feat55_row_kernel(Args a) {
    const uint64_t r = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= a.n) return;
    const uint32_t s = a.dstart[r], L = a.dlen[r];
    const int i = (int)(r - s);
    const uint8_t aa = a.aa[r];
    const uint8_t conf = a.conf ? a.conf[r] : (uint8_t)255;
    float x[55];
    #pragma unroll
    for (int d = 0; d < 55; ++d) x[d] = 0.0f;

    const double3 ci = load_ca(a.ca, s, L, (uint32_t)i);
    if (L < 3 || !d3fin(ci) || !a.inside[r]) {
        write_row(a.out + r, x, aa, conf);
        return;
    }
    const int K = (int)L - 1 < 4 ? (int)L - 1 : 4;
    const int32_t si = a.seg[r];
    const double3 vi = a.vc[r];
    const double inf = __longlong_as_double(0x7ff0000000000000ll);
    double best_d[4] = {inf, inf, inf, inf};
    double best_d2[4] = {inf, inf, inf, inf};
    int best_j[4] = {0, 1, 2, 3};
    bool any_good = false;

    const uint8_t* ins = a.inside + s;
    const int32_t* sg = a.seg + s;
    const double3* vcs = a.vc + s;
    for (int pass = 0; pass < 2; ++pass) {
        const bool enforce = pass == 0;
        if (!enforce && any_good) break;
        for (int j = 0; j < (int)L; ++j) {
            if (!ins[j]) continue;
            if (enforce) {
                if (sg[j] == si && abs(j - i) <= 1) continue;
                any_good = true;
            } else if (j == i) {
                continue;
            }
            const double3 vj = vcs[j];
            const double dx = __dsub_rn(vj.x, vi.x);
            const double dy = __dsub_rn(vj.y, vi.y);
            const double dz = __dsub_rn(vj.z, vi.z);
            const double d2 = __dadd_rn(__dadd_rn(__dmul_rn(dx, dx), __dmul_rn(dy, dy)), __dmul_rn(dz, dz));
            if (!(d2 <= best_d2[K - 1])) continue;
            const double dist = __dsqrt_rn(d2);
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
        }
    }

    if (!isfinite(best_d[K - 1])) {
        int finite = 0;
        while (finite < K && isfinite(best_d[finite])) ++finite;
        if (!finite) { write_row(a.out + r, x, aa, conf); return; }
        int filled = finite;
        for (int j = 0; j < (int)L && filled < K; ++j) {
            bool taken = false;
            for (int t = 0; t < finite; ++t) taken |= best_j[t] == j;
            if (taken) continue;
            const bool eligible = ins[j] &&
                (any_good ? !(sg[j] == si && abs(j - i) <= 1) : j != i);
            if (eligible && isnan(d3norm(d3sub(vcs[j], vi)))) continue;
            best_j[filled++] = j;
        }
        if (filled != K) { write_row(a.out + r, x, aa, conf); return; }
    }

    double w[4] = {0.0, 0.0, 0.0, 0.0};
    double wsum = 0.0;
    bool any_finite = false;
    for (int k = 0; k < K; ++k) {
        if (isfinite(best_d[k])) {
            any_finite = true;
            const double d2 = __dmul_rn(best_d[k], best_d[k]);
            w[k] = zerop_feat55::zp_exp(__ddiv_rn(-d2, 32.0));
            wsum = __dadd_rn(wsum, w[k]);
        }
    }
    if (!any_finite) { write_row(a.out + r, x, aa, conf); return; }
    const double wden = (wsum < 1e-30) ? 1e-30 : wsum;
    for (int k = 0; k < K; ++k) w[k] = __ddiv_rn(w[k], wden);

    const double3 u1i = a.u1[r], u2i = a.u2[r], u12i = a.u12[r];
    double raw[4][10];
    for (int k = 0; k < K; ++k) {
        int sj = best_j[k] < 1 ? 1 : best_j[k];
        sj = sj > (int)L - 2 ? (int)L - 2 : sj;
        const double3 u3 = a.u1[s + sj];
        const double3 u4 = a.u2[s + sj];
        const double3 dca = d3sub(load_ca(a.ca, s, L, (uint32_t)sj), ci);
        const double3 u5 = d3unit(dca);
        const int isep = sj - i;
        const double sep = (double)isep;
        const double sgn = (sep > 0.0) ? 1.0 : ((sep < 0.0) ? -1.0 : 0.0);
        const double asep = fabs(sep);
        raw[k][0] = d3dot(u3, u4);
        raw[k][1] = d3dot(u1i, u4);
        raw[k][2] = d3dot(u2i, u3);
        raw[k][3] = d3dot(u1i, u3);
        raw[k][4] = d3norm(dca);
        raw[k][5] = __dmul_rn(sgn, (4.0 < asep) ? 4.0 : asep);
        raw[k][6] = __dmul_rn(sgn, a.log1p[isep < 0 ? -isep : isep]);
        raw[k][7] = __ddiv_rn(asep, (double)L);
        raw[k][8] = d3dot(d3cross(u1i, u3), u5);
        raw[k][9] = d3dot(u12i, u5);
    }

    const Moments& mom = a.moments[L];
    double p_bar[10];
    #pragma unroll
    for (int k = 0; k < 10; ++k) {
        double p = 0.0;
        for (int t = 0; t < K; ++t) p = __dadd_rn(p, __dmul_rn(w[t], raw[t][k]));
        p_bar[k] = p;
        x[k] = nan_to_num_f(__ddiv_rn(__ddiv_rn(__dsub_rn(p, mom.mu[k]), mom.sd[k]), a.sqrt10));
    }
    int m = 10;
    #pragma unroll
    for (int rr = 0; rr < 9; ++rr) {
        #pragma unroll
        for (int cc = rr + 1; cc < 10; ++cc) {
            double prc = 0.0;
            for (int t = 0; t < K; ++t) prc = __dadd_rn(prc, __dmul_rn(w[t], __dmul_rn(raw[t][rr], raw[t][cc])));
            const double mr = mom.mu[rr], mc = mom.mu[cc];
            const double num = __dadd_rn(__dsub_rn(__dsub_rn(prc, __dmul_rn(mr, p_bar[cc])), __dmul_rn(mc, p_bar[rr])),
                                         __dmul_rn(mr, mc));
            x[m++] = nan_to_num_f(__ddiv_rn(__ddiv_rn(num, __dmul_rn(mom.sd[rr], mom.sd[cc])), a.sqrt45));
        }
    }

    // npy_pairwise_sum over 55 float squares: 8 accumulators, then a 7-term tail.
    float r8[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) r8[k] = __fmul_rn(x[k], x[k]);
    #pragma unroll
    for (int b = 8; b + 8 <= 55; b += 8) {
        #pragma unroll
        for (int k = 0; k < 8; ++k) r8[k] = __fadd_rn(r8[k], __fmul_rn(x[b + k], x[b + k]));
    }
    float nrm2 = __fadd_rn(__fadd_rn(__fadd_rn(r8[0], r8[1]), __fadd_rn(r8[2], r8[3])),
                           __fadd_rn(__fadd_rn(r8[4], r8[5]), __fadd_rn(r8[6], r8[7])));
    #pragma unroll
    for (int k = 48; k < 55; ++k) nrm2 = __fadd_rn(nrm2, __fmul_rn(x[k], x[k]));
    const float sn = __fsqrt_rn(nrm2);
    const float den = (sn < 1e-8f) ? 1e-8f : sn;
    #pragma unroll
    for (int d = 0; d < 55; ++d) x[d] = __fdiv_rn(x[d], den);
    write_row(a.out + r, x, aa, conf);
}

inline void launch(const Args& a, cudaStream_t st) {
    if (!a.n) return;
    const unsigned t1 = 256, t2 = 128;
    feat55_prep_kernel<<<(unsigned)((a.n + t1 - 1) / t1), t1, 0, st>>>(a);
    feat55_row_kernel<<<(unsigned)((a.n + t2 - 1) / t2), t2, 0, st>>>(a);
}

}  // namespace zerop_feat55_gpu
