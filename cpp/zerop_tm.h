// zerop_tm.h -- Stage-3 (--rescore3d) structure scores for the 0p kernels.
//
// Default --rescore3d score (pure MIT, always compiled in):
//
//     score = sw * sqrt(TM_ms * lrLDDT)
//
//   * TM_ms: TM-score on the fixed SW alignment, normalized by the shorter alignment
//     span. Each seed window starts a Horn quaternion fit, followed by two TM-weighted
//     IRLS refits over all aligned pairs with w_k = (1 + r_k^2/d0^2)^-2.
//   * lrLDDT: lDDT on the alignment restricted to long-range query contacts
//     (|i-j| >= 12, d < 15 A), averaged over aligned residues that have at least one
//     long-range contact. A query with no long-range contact falls back to all-pair lDDT.
//     lrLDDT lives next to each kernel's lDDT code (it shares the query neighbour lists).
//
// Optional legacy score (--rescore3d-legacy; paper v1): Foldseek's 2-pass TM-align search
// plus all-pair lDDT. Foldseek's TM-align (lib/tmalign) depends on MMseqs2's simd.h; both
// are GPL-3.0, so this package does not vendor them.
//
//   * Default build (ZEROP_WITH_TMALIGN undefined): binaries are MIT. --rescore3d works;
//     only --rescore3d-legacy exits with a clear message.
//   * -DZEROP_WITH_TMALIGN=ON -DFOLDSEEK_SRC_DIR=/path/to/foldseek: the Foldseek TM-align
//     sources are compiled and linked for --rescore3d-legacy. The resulting binaries combine
//     MIT code with GPL-3.0 code; distribute them under GPL-3.0 terms.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

#include "zerop_tm_ms.h"

#ifdef ZEROP_WITH_TMALIGN

#include <tmalign/TMalign.h>
#include <tmalign/Coordinates.h>

#else  // stub: only the legacy path needs these symbols

struct Coordinates {
    explicit Coordinates(int /*size*/) : allocated(false), x(nullptr), y(nullptr), z(nullptr) {}
    Coordinates() : allocated(false), x(nullptr), y(nullptr), z(nullptr) {}
    bool allocated;
    float* x;
    float* y;
    float* z;
};

[[noreturn]] inline void zerop_no_tmalign() {
    std::fprintf(stderr,
                 "error: --rescore3d-legacy needs Foldseek TM-align, but this binary was built without it.\n"
                 "       Use --rescore3d (pure-MIT TM_ms x lrLDDT), or rebuild with:\n"
                 "       cmake -DZEROP_WITH_TMALIGN=ON -DFOLDSEEK_SRC_DIR=<foldseek checkout>\n");
    std::exit(2);
}

inline void parameter_set4search(const int, const int, float&, float&, float&, float&, float&, float&) {
    zerop_no_tmalign();
}

inline double standard_TMscore(Coordinates&, Coordinates&, Coordinates&, Coordinates&, Coordinates&,
                               Coordinates&, Coordinates&, int, int[], int&, float&, float, float, float,
                               float, float[3], float[3][3], float*) {
    zerop_no_tmalign();
}

inline double detailed_search_standard(Coordinates&, Coordinates&, Coordinates&, Coordinates&, Coordinates&,
                                       const Coordinates&, const Coordinates&, int, int[], float[3],
                                       float[3][3], int, double, const bool&, float, float, float, float*) {
    zerop_no_tmalign();
}

#endif

// `--has-tmalign`: 1 if Foldseek TM-align (and so --rescore3d-legacy) is compiled in.
inline int zerop_print_has_tmalign() {
#ifdef ZEROP_WITH_TMALIGN
    std::puts("1");
#else
    std::puts("0");
#endif
    return 0;
}

// `--has-rescore3d`: 1 if the kernel accepts --rescore3d (pure-MIT scorer; every build).
inline int zerop_print_has_rescore3d() {
    std::puts("1");
    return 0;
}

inline float* zerop_alloc_aligned64_f32(size_t count) {
    size_t raw = count * sizeof(float);
    size_t padded = (raw + 63u) & ~size_t(63u);
    if (padded == 0) padded = 64u;
    void* p = std::aligned_alloc(64u, padded);
    if (!p) {
        std::fprintf(stderr, "error: aligned_alloc(64, %zu) failed\n", padded);
        std::exit(1);
    }
    return static_cast<float*>(p);
}

// ============================================================================
// Pure-MIT TM_ms. The CUDA implementation shares the window schedule and d0.
// ============================================================================
namespace zerop {

namespace tm_detail {

inline void jacobi_rot(double a[4][4], double v[4][4], int p, int q) {
    double apq = a[p][q];
    if (apq == 0.0) return;
    double app = a[p][p], aqq = a[q][q];
    double tau = (aqq - app) / (2.0 * apq);
    double at = std::fabs(tau);
    double t = (tau >= 0.0 ? 1.0 : -1.0) / (at + std::sqrt(1.0 + tau * tau));
    if (tau == 0.0) t = 1.0;
    double c = 1.0 / std::sqrt(1.0 + t * t), sn = t * c;
    double rowp[4], rowq[4];
    for (int k = 0; k < 4; k++) { double akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - sn * akq; a[k][q] = sn * akp + c * akq; }
    for (int k = 0; k < 4; k++) { rowp[k] = a[p][k]; rowq[k] = a[q][k]; }
    for (int k = 0; k < 4; k++) { a[p][k] = c * rowp[k] - sn * rowq[k]; a[q][k] = sn * rowp[k] + c * rowq[k]; }
    for (int k = 0; k < 4; k++) { double vkp = v[k][p], vkq = v[k][q]; v[k][p] = c * vkp - sn * vkq; v[k][q] = sn * vkp + c * vkq; }
}

// Largest-eigenvalue eigenvector of the symmetric Horn 4x4 matrix (cyclic Jacobi, 8 sweeps, early exit).
inline void jacobi4_largest(const double n[4][4], double q[4]) {
    double a[4][4], v[4][4];
    double sc = 0.0;
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) { a[i][j] = n[i][j]; v[i][j] = (i == j); sc = std::max(sc, std::fabs(n[i][j])); }
    for (int sweep = 0; sweep < 8; sweep++) {
        double off = std::fabs(a[0][1]) + std::fabs(a[0][2]) + std::fabs(a[0][3]) + std::fabs(a[1][2]) + std::fabs(a[1][3]) + std::fabs(a[2][3]);
        if (!(off > 1e-15 * sc)) break;
        jacobi_rot(a, v, 0, 1); jacobi_rot(a, v, 0, 2); jacobi_rot(a, v, 0, 3);
        jacobi_rot(a, v, 1, 2); jacobi_rot(a, v, 1, 3); jacobi_rot(a, v, 2, 3);
    }
    int im = 0;
    for (int i = 1; i < 4; i++) if (a[i][i] > a[im][im]) im = i;
    double n2 = 0.0;
    for (int i = 0; i < 4; i++) { q[i] = v[i][im]; n2 += q[i] * q[i]; }
    if (!(n2 > 0.0) || !std::isfinite(n2)) { q[0] = 1.0; q[1] = q[2] = q[3] = 0.0; }
    else { double inv = 1.0 / std::sqrt(n2); for (int i = 0; i < 4; i++) q[i] *= inv; }
}

// coords c: 6 x K (tx,ty,tz,qx,qy,qz), centred on the first aligned pair. w == nullptr -> uniform.
// Weighted proper-rotation fit R,t mapping target -> query (Horn 1987 quaternion).
inline void wfit(const double* c, int K, int begin, int end, const double* w, double R[3][3], double t[3]) {
    const double *tx = c, *ty = c + K, *tz = c + 2 * K, *qx = c + 3 * K, *qy = c + 4 * K, *qz = c + 5 * K;
    double sW = 0, sx = 0, sy = 0, sz = 0, su = 0, sv = 0, sw = 0;
    for (int k = begin; k < end; k++) {
        double wk = w ? w[k] : 1.0;
        if (!(wk > 0.0)) continue;
        sW += wk; sx += wk * tx[k]; sy += wk * ty[k]; sz += wk * tz[k]; su += wk * qx[k]; sv += wk * qy[k]; sw += wk * qz[k];
    }
    double iW = (sW > 0.0) ? 1.0 / sW : 0.0;
    double cx = sx * iW, cy = sy * iW, cz = sz * iW, cu = su * iW, cv = sv * iW, cw = sw * iW;
    double b[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};
    for (int k = begin; k < end; k++) {
        double wk = w ? w[k] : 1.0;
        if (!(wk > 0.0)) continue;
        wk *= iW;
        double x = tx[k] - cx, y = ty[k] - cy, z = tz[k] - cz, u = qx[k] - cu, v = qy[k] - cv, ww = qz[k] - cw;
        b[0] += wk * u * x; b[1] += wk * u * y; b[2] += wk * u * z;
        b[3] += wk * v * x; b[4] += wk * v * y; b[5] += wk * v * z;
        b[6] += wk * ww * x; b[7] += wk * ww * y; b[8] += wk * ww * z;
    }
    double q[4] = {1, 0, 0, 0};
    if (sW > 0.0) {
        double n[4][4];
        n[0][0] = b[0] + b[4] + b[8]; n[0][1] = b[7] - b[5]; n[0][2] = b[2] - b[6]; n[0][3] = b[3] - b[1];
        n[1][0] = n[0][1]; n[1][1] = b[0] - b[4] - b[8]; n[1][2] = b[1] + b[3]; n[1][3] = b[2] + b[6];
        n[2][0] = n[0][2]; n[2][1] = n[1][2]; n[2][2] = -b[0] + b[4] - b[8]; n[2][3] = b[5] + b[7];
        n[3][0] = n[0][3]; n[3][1] = n[1][3]; n[3][2] = n[2][3]; n[3][3] = -b[0] - b[4] + b[8];
        bool fin = true;
        for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) if (!std::isfinite(n[i][j])) fin = false;
        if (fin) jacobi4_largest(n, q);
    }
    double qw = q[0], qx_ = q[1], qy_ = q[2], qz_ = q[3];
    R[0][0] = qw*qw + qx_*qx_ - qy_*qy_ - qz_*qz_; R[0][1] = 2.0 * (qx_*qy_ - qw*qz_); R[0][2] = 2.0 * (qx_*qz_ + qw*qy_);
    R[1][0] = 2.0 * (qx_*qy_ + qw*qz_); R[1][1] = qw*qw - qx_*qx_ + qy_*qy_ - qz_*qz_; R[1][2] = 2.0 * (qy_*qz_ - qw*qx_);
    R[2][0] = 2.0 * (qx_*qz_ - qw*qy_); R[2][1] = 2.0 * (qy_*qz_ + qw*qx_); R[2][2] = qw*qw - qx_*qx_ - qy_*qy_ + qz_*qz_;
    t[0] = cu - R[0][0]*cx - R[0][1]*cy - R[0][2]*cz;
    t[1] = cv - R[1][0]*cx - R[1][1]*cy - R[1][2]*cz;
    t[2] = cw - R[2][0]*cx - R[2][1]*cy - R[2][2]*cz;
}

// TM sum = sum 1/(1+r^2/d0^2); sets w[k] = (1+r^2/d0^2)^-2 (0 if non-finite).
inline double teval(const double* c, int K, const double R[3][3], const double t[3], double invd02, double* w) {
    const double *tx = c, *ty = c + K, *tz = c + 2 * K, *qx = c + 3 * K, *qy = c + 4 * K, *qz = c + 5 * K;
    double sum = 0.0;
    for (int k = 0; k < K; k++) {
        double rx = R[0][0]*tx[k] + R[0][1]*ty[k] + R[0][2]*tz[k] + t[0] - qx[k];
        double ry = R[1][0]*tx[k] + R[1][1]*ty[k] + R[1][2]*tz[k] + t[1] - qy[k];
        double rz = R[2][0]*tx[k] + R[2][1]*ty[k] + R[2][2]*tz[k] + t[2] - qz[k];
        double r2 = rx*rx + ry*ry + rz*rz;
        double g = 0.0;
        if (std::isfinite(r2)) { g = 1.0 / (1.0 + r2 * invd02); sum += g; }
        w[k] = g * g;
    }
    return sum;
}

struct IrlsBuf {
    std::vector<double> c, w;
    std::vector<int> valid_prefix;
};

}  // namespace tm_detail

// Pairs with non-finite coordinates stay in the seed geometry and contribute zero.
inline double tm_ms(const std::vector<std::pair<int, int>>& p,
                    const float* __restrict qcx, const float* __restrict qcy, const float* __restrict qcz,
                    const float* __restrict tcx, const float* __restrict tcy, const float* __restrict tcz) {
    using namespace tm_detail;
    static thread_local IrlsBuf B;
    const int K0 = static_cast<int>(p.size());
    if (K0 < 3) return 0.0;
    const int span = std::max(1, std::min(p.back().first - p.front().first,
                                          p.back().second - p.front().second));
    if ((int)B.c.size() < 6 * K0) B.c.resize(6 * (size_t)K0);
    if ((int)B.w.size() < K0) B.w.resize(K0);
    if ((int)B.valid_prefix.size() <= K0) B.valid_prefix.resize((size_t)K0 + 1);
    int* valid_prefix = B.valid_prefix.data();
    valid_prefix[0] = 0;
    double tx0 = tcx[p[0].second], ty0 = tcy[p[0].second], tz0 = tcz[p[0].second];
    double qx0 = qcx[p[0].first], qy0 = qcy[p[0].first], qz0 = qcz[p[0].first];
    if (!std::isfinite(tx0) || !std::isfinite(ty0) || !std::isfinite(tz0)) tx0 = ty0 = tz0 = 0.0;
    if (!std::isfinite(qx0) || !std::isfinite(qy0) || !std::isfinite(qz0)) qx0 = qy0 = qz0 = 0.0;
    int K = 0;
    double* c = B.c.data();
    for (int k = 0; k < K0; k++) {
        int qi = p[k].first, ti = p[k].second;
        double v[6] = {tcx[ti] - tx0, tcy[ti] - ty0, tcz[ti] - tz0, qcx[qi] - qx0, qcy[qi] - qy0, qcz[qi] - qz0};
        bool ok = true;
        for (int z = 0; z < 6; z++) ok = ok && std::isfinite(v[z]);
        if (ok) {
            for (int z = 0; z < 6; z++) c[(size_t)z * K0 + K] = v[z];
            K++;
        }
        valid_prefix[k + 1] = K;
    }
    if (K < 1) return 0.0;
    if (K != K0) for (int z = 1; z < 6; z++) std::memmove(c + (size_t)z * K, c + (size_t)z * K0, (size_t)K * sizeof(double));
    const double d0 = span_d0(span);
    const double invd02 = 1.0 / (d0 * d0);
    double R[3][3], t[3];
    double* w = B.w.data();
    double best = 0.0;
    SeedWindows seed(K0);
    do {
        const int begin = valid_prefix[seed.begin];
        const int end = valid_prefix[seed.begin + seed.width];
        wfit(c, K, begin, end, nullptr, R, t);
        best = std::max(best, teval(c, K, R, t, invd02, w));
        for (int it = 0; it < 2; it++) {
            wfit(c, K, 0, K, w, R, t);
            best = std::max(best, teval(c, K, R, t, invd02, w));
        }
        if (best >= span) return 1.0;
    } while (seed.next());
    return best / span;
}

// Long-range (|i-j| >= 12, d < 15 A) contact bookkeeping for lrLDDT, from query CA coordinates.
// norm_lr[a] = 1/#long-range contacts of a (inf if none); returns the number of long-range pairs.
// The distance test (d2 < 225 then sqrt(d2) < 15) is the same as the all-pair lDDT neighbour list.
inline double lddt_lr_norms(int L, const float* qcx, const float* qcy, const float* qcz, std::vector<float>& norm_lr) {
    std::vector<int> cl((size_t)std::max(L, 0), 0);
    double n_lr = 0.0;
    for (int a = 0; a < L; a++) {
        const float xa = qcx[a], ya = qcy[a], za = qcz[a];
        for (int b = a + 12; b < L; b++) {
            const float dx = xa - qcx[b], dy = ya - qcy[b], dz = za - qcz[b];
            const float d2 = dx*dx + dy*dy + dz*dz;
            if (d2 < 225.0f && std::sqrt(d2) < 15.0f) { cl[a]++; cl[b]++; n_lr += 1.0; }
        }
    }
    norm_lr.resize((size_t)std::max(L, 0));
    for (int a = 0; a < L; a++) norm_lr[a] = cl[a] ? (1.0f / (float)cl[a]) : HUGE_VALF;
    return n_lr;
}

}  // namespace zerop
