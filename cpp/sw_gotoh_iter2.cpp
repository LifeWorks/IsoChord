// Gotoh affine-gap local Smith-Waterman (Gotoh 1982) for zero-parameter 0p arms.
// License: MIT (see LICENSE). Composition-bias code and BLOSUM62 tables adapted from MMseqs2 (MIT);
// see THIRD_PARTY_LICENSES.md.
// unary(i,j) = 55 * cos(u_i, u_j) - 20 + aa_weight * BLOSUM62[a_i, a_j]
//   (raw blosum62.inc integers, AA letters from the coords bin; feat rows L2-normalized)
// gap_open = 21.0, gap_extend = 2.1 (a (10,1) half-bit gap pair rescaled by 2.1), csls default 0.
// Variants (flag-composable):
//   --rev            : score_out = S_fwd(q) - S_rev(reversed q) (reverse-query null correction)
//   --comp-bias      : window-40 local composition bias on the AA track (MMseqs2 formulation, MIT):
//                      deltaS_i = mean_{j in [i-20,i+20), j!=i} M[seq_i][seq_j] * -1
//                                 + sum_a pBack[a] * M[seq_i][a];  cell += round_int8(scale*deltaS_i)
//                      M = round_half_away(aa_weight * log2(P[i][j]/(p_i p_j)))  (BLOSUM62 log-odds;
//                      aa_weight=0 -> zero matrix -> zero bias)
//   --rescore3d      : score_out *= sqrt(TM_ms * lrLDDT) on the fwd traceback (pure MIT,
//                      zerop_tm.h): TM_ms normalised by alignment span; lrLDDT = lDDT over
//                      long-range (|i-j| >= 12) query contacts, all-pair lDDT if there are none.
//   --rescore3d-legacy: score_out *= sqrt(alnLDDT * alnTMscore) (paper v1) on the fwd traceback:
//                      CA-only all-pair lDDT (Mariani et al. 2013) and the approximate TM-score
//                      of Foldseek's GPL-3.0 TM-align library, normLen = min(qEnd-qStart,
//                      tEnd-tStart). Only available in -DZEROP_WITH_TMALIGN=ON (GPL) builds.
#include "zerop_tm.h"  // MIT TM_ms; optional legacy TM-align (CMake option ZEROP_WITH_TMALIGN)
#include <fstream>
#include <sstream>
#include <iostream>
#include <vector>
#include <string>
#include <unordered_map>
#include <cmath>
#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <omp.h>

struct Dom {
    int L = 0;
    std::vector<float> ca_xyz;   // 3L
    std::vector<int> aa;         // L, index into B62_ORDER; unknown -> 19
    std::vector<int> fsaa;       // L, index into stock blosum62.out letter order; unknown -> 20 (X)
    std::vector<float> feat;     // L*D, L2-normalized
};

static const float B62[20][20] = {
#include "blosum62.inc"
};
static const char* B62_ORDER = "ARNDCQEGHILKMFPSTWYV";
// stock blosum62.out letter order (no trailing X column needed; X slot kept at index 20)
static const char* FS_ORDER = "ACDEFGHIKLMNPQRSTVWY";
// blosum62.out prob matrix (1/2-bit), file letter order, 20 real rows (X row dropped)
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

// following MMseqs2 (MIT) SubstitutionMatrix / BaseMatrix::generateSubMatrix:
// blosum62.out stores 1/2-bit scores S_ij, Background pBack, and Lambda = 0.34657.
// P_ij = exp(lambda * S_ij) * p_i * p_j => log2(P_ij / (p_i p_j)) = (lambda / ln 2) * S_ij.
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
    for (int i = 0; i < 20; i++)
        for (int j = 0; j < 20; j++) {
            double v = bitFactor * lam_over_ln2 * PROBM[i][j];
            M[i][j] = clamp_submat_i16(v);
        }
    for (int k = 0; k < 21; k++) {   // X row/col has S = -1.0000 in blosum62.out
        double v = bitFactor * lam_over_ln2 * (-1.0);
        short sv = clamp_submat_i16(v);
        M[k][20] = sv;
        M[20][k] = sv;
    }
}

// stock SubstitutionMatrix::calcLocalAaBiasCorrection (windowSize 40) + int8 +-0.5 rounding.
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
        out[i] = (float)((t < 0.0f) ? t - 0.5f : t + 0.5f);   // int8 truncation toward +-inf
        out[i] = (float)(int)(out[i]);                        // int8_t cast
    }
}

// 3-state Gotoh local affine SW with traceback (verbatim t401 semantics).
typedef std::vector<std::pair<int,int>> Path;

// Stage-3 mode: default --rescore3d = pure-MIT sw*sqrt(TM_ms*lrLDDT) (zerop_tm.h);
// --rescore3d-legacy = Foldseek TM-align + all-pair lDDT (needs -DZEROP_WITH_TMALIGN=ON).
static bool g_rescore3d_legacy = false;
static Path gotohAffineSW(const float* u, int n, int m, float gap_open, float gap_extend,
                          std::vector<float>& Hprev, std::vector<float>& Hcur,
                          std::vector<float>& Fcol, std::vector<unsigned char>& trace,
                          float& out_best_score) {
    const float NEG = -1e30f;
    const size_t stride = (size_t)m + 1;
    const size_t need = (size_t)(n + 1) * stride;
    if (Hprev.size() < stride) Hprev.resize(stride);
    if (Hcur.size() < stride) Hcur.resize(stride);
    if (Fcol.size() < stride) Fcol.resize(stride);
    if (trace.size() < need) trace.resize(need);
    std::fill(Hprev.begin(), Hprev.begin() + stride, 0.0f);
    std::fill(Fcol.begin(), Fcol.begin() + stride, NEG);
    float best = 0.0f;
    int bi = 0, bj = 0;
    for (int i = 1; i <= n; i++) {
        Hcur[0] = 0.0f;
        float E = NEG;
        const float* urow = u + (size_t)(i - 1) * m;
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
            float h_diag = Hprev[j - 1] + urow[j - 1];
            float h = 0.0f;
            unsigned char h_src = 0;
            if (h_diag > h) { h = h_diag; h_src = 1; }
            if (E > h)      { h = E;      h_src = 2; }
            if (F > h)      { h = F;      h_src = 3; }
            Hcur[j] = h;
            trow[j] = (unsigned char)(h_src | (e_src << 2) | (f_src << 3));
            if (h > best) { best = h; bi = i; bj = j; }
        }
        std::swap(Hprev, Hcur);
    }
    out_best_score = best;
    Path path;
    int i = bi, j = bj;
    int state = 0;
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

// stock LDDT.cpp math: full-query 15 A neighbor norms; aligned aligned-pair scoring.
static std::string pathToCigar(const Path& p) {
    if (p.empty()) return "";
    std::ostringstream oss;
    char curOp = 'M';
    int curLen = 1;
    auto flush = [&]() { if (curLen > 0) oss << curLen << curOp; };
    for (size_t k = 1; k < p.size(); k++) {
        int di = p[k].first - p[k-1].first - 1;
        int dj = p[k].second - p[k-1].second - 1;
        if (di == 0 && dj == 0) {
            if (curOp == 'M') curLen++;
            else { flush(); curOp = 'M'; curLen = 1; }
        } else {
            flush();
            if (di > 0) oss << di << 'D';
            if (dj > 0) oss << dj << 'I';
            curOp = 'M';
            curLen = 1;
        }
    }
    flush();
    return oss.str();
}

static std::string pathToPairs(const Path& p) {
    std::ostringstream oss;
    for (size_t k = 0; k < p.size(); k++) {
        if (k) oss << ',';
        oss << p[k].first << ':' << p[k].second;
    }
    return oss.str();
}

static void kabschPathMetrics(const Path& p, const std::vector<float>& qxyz, int qL,
                              const std::vector<float>& txyz, int tL,
                              double& out_rmsd, double& out_tm_min) {
    int K = (int)p.size();
    if (K < 3) { out_rmsd = std::nan(""); out_tm_min = 0.0; return; }
    double mq[3] = {0, 0, 0}, mt[3] = {0, 0, 0};
    for (int k = 0; k < K; k++) {
        int i = p[k].first, j = p[k].second;
        for (int c = 0; c < 3; c++) { mq[c] += qxyz[3*i + c]; mt[c] += txyz[3*j + c]; }
    }
    for (int c = 0; c < 3; c++) { mq[c] /= K; mt[c] /= K; }
    double H[3][3] = {{0}};
    for (int k = 0; k < K; k++) {
        int i = p[k].first, j = p[k].second;
        double x[3] = {qxyz[3*i]-mq[0], qxyz[3*i+1]-mq[1], qxyz[3*i+2]-mq[2]};
        double y[3] = {txyz[3*j]-mt[0], txyz[3*j+1]-mt[1], txyz[3*j+2]-mt[2]};
        for (int a = 0; a < 3; a++) for (int b = 0; b < 3; b++) H[a][b] += x[a] * y[b];
    }
    double Sxx = H[0][0], Sxy = H[0][1], Sxz = H[0][2];
    double Syx = H[1][0], Syy = H[1][1], Syz = H[1][2];
    double Szx = H[2][0], Szy = H[2][1], Szz = H[2][2];
    double M[4][4] = {
        { Sxx + Syy + Szz,  Syz - Szy,        Szx - Sxz,        Sxy - Syx       },
        { Syz - Szy,        Sxx - Syy - Szz,  Sxy + Syx,        Szx + Sxz       },
        { Szx - Sxz,        Sxy + Syx,       -Sxx + Syy - Szz,  Syz + Szy       },
        { Sxy - Syx,        Szx + Sxz,        Syz + Szy,       -Sxx - Syy + Szz }
    };
    double V[4][4] = {{1,0,0,0},{0,1,0,0},{0,0,1,0},{0,0,0,1}};
    for (int iter = 0; iter < 50; iter++) {
        int p_i = 0, q_i = 1;
        double mx = std::abs(M[0][1]);
        for (int a = 0; a < 4; a++)
            for (int b = a + 1; b < 4; b++)
                if (std::abs(M[a][b]) > mx) { mx = std::abs(M[a][b]); p_i = a; q_i = b; }
        if (mx < 1e-13) break;
        double diff = M[q_i][q_i] - M[p_i][p_i];
        double t;
        if (std::abs(M[p_i][q_i]) < 1e-30 * std::abs(diff)) t = M[p_i][q_i] / diff;
        else {
            double phi = diff / (2.0 * M[p_i][q_i]);
            t = 1.0 / (std::abs(phi) + std::sqrt(phi * phi + 1.0));
            if (phi < 0.0) t = -t;
        }
        double c = 1.0 / std::sqrt(1.0 + t * t), s = t * c, tau = s / (1.0 + c), h = t * M[p_i][q_i];
        M[p_i][p_i] -= h; M[q_i][q_i] += h; M[p_i][q_i] = M[q_i][p_i] = 0.0;
        for (int r = 0; r < 4; r++) {
            if (r == p_i || r == q_i) continue;
            double g1 = M[r][p_i], g2 = M[r][q_i];
            M[r][p_i] = M[p_i][r] = g1 - s * (g2 + tau * g1);
            M[r][q_i] = M[q_i][r] = g2 + s * (g1 - tau * g2);
        }
        for (int r = 0; r < 4; r++) {
            double g1 = V[r][p_i], g2 = V[r][q_i];
            V[r][p_i] = g1 - s * (g2 + tau * g1);
            V[r][q_i] = g2 + s * (g1 - tau * g2);
        }
    }
    int bestIdx = 0;
    for (int a = 1; a < 4; a++) if (M[a][a] > M[bestIdx][bestIdx]) bestIdx = a;
    double q0 = V[0][bestIdx], q1 = V[1][bestIdx], q2 = V[2][bestIdx], q3 = V[3][bestIdx];
    double R[3][3] = {
        { q0*q0 + q1*q1 - q2*q2 - q3*q3, 2*(q1*q2 - q0*q3),             2*(q1*q3 + q0*q2)             },
        { 2*(q1*q2 + q0*q3),             q0*q0 - q1*q1 + q2*q2 - q3*q3, 2*(q2*q3 - q0*q1)             },
        { 2*(q1*q3 - q0*q2),             2*(q2*q3 + q0*q1),             q0*q0 - q1*q1 - q2*q2 + q3*q3 }
    };
    auto d0_fn = [](int L) { return (L > 21) ? (1.24 * std::cbrt((double)L - 15.0) - 1.8) : 0.5; };
    double d0q2 = std::pow(d0_fn(qL), 2.0), d0t2 = std::pow(d0_fn(tL), 2.0);
    double sq_sum = 0.0, tmq = 0.0, tmt = 0.0;
    for (int k = 0; k < K; k++) {
        int i = p[k].first, j = p[k].second;
        double x[3] = {qxyz[3*i]-mq[0], qxyz[3*i+1]-mq[1], qxyz[3*i+2]-mq[2]};
        double y[3] = {txyz[3*j]-mt[0], txyz[3*j+1]-mt[1], txyz[3*j+2]-mt[2]};
        double rx0 = R[0][0]*x[0] + R[0][1]*x[1] + R[0][2]*x[2];
        double rx1 = R[1][0]*x[0] + R[1][1]*x[1] + R[1][2]*x[2];
        double rx2 = R[2][0]*x[0] + R[2][1]*x[1] + R[2][2]*x[2];
        double d2 = (rx0-y[0])*(rx0-y[0]) + (rx1-y[1])*(rx1-y[1]) + (rx2-y[2])*(rx2-y[2]);
        sq_sum += d2;
        tmq += 1.0 / (1.0 + d2 / d0q2);
        tmt += 1.0 / (1.0 + d2 / d0t2);
    }
    out_rmsd = std::sqrt(sq_sum / K);
    out_tm_min = std::min(tmq / std::max(qL, 1), tmt / std::max(tL, 1));
}


// LR=true: lrLDDT (only query pairs with |i-j| >= 12); *has_lr reports whether the query has any.
template <bool LR>
static float aln_lddt_t(const Path& p, const Dom& Q, const Dom& T, bool* has_lr) {
    const float CUTOFF = 15.0f;
    const int n = Q.L;
    std::vector<float> norm(n, 0.0f);
    std::vector<char> aligned(n, 0);
    std::vector<int> qt(n, -1);
    for (auto& pr : p) { aligned[pr.first] = 1; qt[pr.first] = pr.second; }
    for (int i = 0; i < n; i++) {
        float xi = Q.ca_xyz[3*i], yi = Q.ca_xyz[3*i+1], zi = Q.ca_xyz[3*i+2];
        int cnt = 0;
        for (int j = 0; j < n; j++) {
            if (i == j) continue;
            if (LR && std::abs(i - j) < 12) continue;
            float dx = xi - Q.ca_xyz[3*j], dy = yi - Q.ca_xyz[3*j+1], dz = zi - Q.ca_xyz[3*j+2];
            float d = std::sqrt(dx*dx + dy*dy + dz*dz);
            if (d < CUTOFF) cnt++;
        }
        if (LR && cnt && has_lr) *has_lr = true;
        norm[i] = cnt ? 1.0f / cnt : std::numeric_limits<float>::infinity();
    }
    const int K = (int)p.size();
    std::vector<float> red(K, 0.0f);
    for (int a = 0; a < K; a++) {
        int qi = p[a].first;
        float xi = Q.ca_xyz[3*qi], yi = Q.ca_xyz[3*qi+1], zi = Q.ca_xyz[3*qi+2];
        for (int b = a + 1; b < K; b++) {
            int qj = p[b].first;
            if (LR && std::abs(qj - qi) < 12) continue;
            float dx = xi - Q.ca_xyz[3*qj], dy = yi - Q.ca_xyz[3*qj+1], dz = zi - Q.ca_xyz[3*qj+2];
            float dq = std::sqrt(dx*dx + dy*dy + dz*dz);
            if (dq >= CUTOFF) continue;
            int ti = p[a].second, tj = p[b].second;
            float ex = T.ca_xyz[3*ti] - T.ca_xyz[3*tj], ey = T.ca_xyz[3*ti+1] - T.ca_xyz[3*tj+1],
                  ez = T.ca_xyz[3*ti+2] - T.ca_xyz[3*tj+2];
            float dl = std::abs(dq - std::sqrt(ex*ex + ey*ey + ez*ez));
            float sc = 0.25f * ((dl < 0.5f) + (dl < 1.0f) + (dl < 2.0f) + (dl < 4.0f));
            red[a] += sc;
            red[b] += sc;
        }
    }
    float sum = 0.0f;
    int cnt = 0;
    for (int a = 0; a < K; a++) {
        float v = red[a] * norm[p[a].first];
        if (v == v) { sum += v; cnt++; }
    }
    return cnt ? sum / cnt : 0.0f;
}
// lrLDDT in the default mode (all-pair lDDT if the query has no long-range contact); lDDT in legacy mode.
static float aln_lddt(const Path& p, const Dom& Q, const Dom& T) {
    if (!g_rescore3d_legacy) {
        bool has_lr = false;
        float v = aln_lddt_t<true>(p, Q, T, &has_lr);
        if (has_lr) return v;
    }
    return aln_lddt_t<false>(p, Q, T, nullptr);
}

// Per-thread mini-TMaligner replicating stock computeAppoximateTMscore via libtmalign.a.
struct MiniTM {
    int maxL;
    Coordinates r1, r2, xtm, ytm, xt, xa, ya;
    float* mem;
    float* qx; float* qy; float* qz;
    float* tx; float* ty; float* tz;
    int* invmap;
    MiniTM(int L) : maxL(L), r1(L), r2(L), xtm(L), ytm(L), xt(L) {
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
    ~MiniTM() { free(mem); free(qx); free(qy); free(qz); free(tx); free(ty); free(tz); delete[] invmap; }
    int queryLen = 0;
    void setQuery(const Dom& Q) {
        queryLen = Q.L;
        for (int i = 0; i < Q.L; i++) { qx[i] = Q.ca_xyz[3*i]; qy[i] = Q.ca_xyz[3*i+1]; qz[i] = Q.ca_xyz[3*i+2]; }
    }
    double approxTM(const Path& p, const Dom& T) {
        int tL = T.L;
        for (int i = 0; i < tL; i++) { tx[i] = T.ca_xyz[3*i]; ty[i] = T.ca_xyz[3*i+1]; tz[i] = T.ca_xyz[3*i+2]; }
        if (!g_rescore3d_legacy) return zerop::tm_ms(p, qx, qy, qz, tx, ty, tz);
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
        float rmsd0 = 0.0f;
        int L_ali = 0;
        double TMaln = standard_TMscore(r1, r2, xtm, ytm, xt, xa, ya, queryLen, invmap,
                                        L_ali, rmsd0, D0_MIN, Lnorm, d0, score_d8, t, u, mem);
        double TM = detailed_search_standard(r1, r2, xtm, ytm, xt, xa, ya, queryLen,
                                             invmap, t, u, 40, local_d0_search, true, Lnorm, score_d8, d0, mem);
        return std::max(TM, TMaln);
    }
};

static inline float dotD(const float* a, const float* b, int D) {
    float s = 0.0f;
    #pragma omp simd reduction(+:s)
    for (int k = 0; k < D; k++) s += a[k] * b[k];
    return s;
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--has-tmalign") {
        return zerop_print_has_tmalign();
    }
    if (argc == 2 && std::string(argv[1]) == "--has-rescore3d") {
        return zerop_print_has_rescore3d();
    }
    if (argc < 5) {
        std::cerr << "Usage: sw_gotoh_t548 <coords_bin> <feat_bin> <cands_tsv> <dim>"
                  << " [--aa-weight 0.0] [--rev] [--comp-bias] [--rescore3d | --rescore3d-legacy]"
                  << " [--cos-shift -20.0] [--gap-open 21.0] [--gap-extend 2.1] [--csls 0.0] [--dump-aln tsv]\n";
        return 1;
    }
    std::string coords_path = argv[1], feat_path = argv[2], cands_path = argv[3];
    int D = std::stoi(argv[4]);
    float cos_shift = -20.0f;
    float aa_weight = 0.0f, gap_open = 21.0f, gap_extend = 2.1f, csls_alpha = 0.0f;
    bool doRev = false, doBias = false, do3d = false, doIter2 = false;
    std::string dump_aln_path;
    for (int a = 5; a < argc; a++) {
        std::string arg = argv[a];
        if (arg == "--aa-weight" && a + 1 < argc) aa_weight = std::stof(argv[++a]);
        else if (arg == "--cos-shift" && a + 1 < argc) cos_shift = std::stof(argv[++a]);
        else if (arg == "--gap-open" && a + 1 < argc) gap_open = std::stof(argv[++a]);
        else if (arg == "--gap-extend" && a + 1 < argc) gap_extend = std::stof(argv[++a]);
        else if (arg == "--csls" && a + 1 < argc) csls_alpha = std::stof(argv[++a]);
        else if (arg == "--rev") doRev = true;
        else if (arg == "--comp-bias") doBias = true;
        else if (arg == "--rescore3d") do3d = true;
        else if (arg == "--rescore3d-legacy") { do3d = true; g_rescore3d_legacy = true; }
        else if (arg == "--iter2") doIter2 = true;
        else if (arg == "--dump-aln" && a + 1 < argc) dump_aln_path = argv[++a];
        else { std::cerr << "Unknown arg: " << arg << "\n"; return 1; }
    }
#ifndef ZEROP_WITH_TMALIGN
    if (do3d && g_rescore3d_legacy) zerop_no_tmalign();
#endif
    if (!std::isfinite(cos_shift)) {
        std::cerr << "ERROR: --cos-shift must be finite\n";
        return 1;
    }
    if (!std::isfinite(aa_weight) || aa_weight < 0.0f || aa_weight > 1000.0f) {
        std::cerr << "ERROR: --aa-weight must be finite and in [0, 1000] (got " << aa_weight << ")\n";
        return 1;
    }
    if (do3d && !doRev) { std::cerr << "--rescore3d requires --rev (score is fwd-rev)\n"; return 1; }

    // ---- stock subMatAA (bias matrix) ----
    short subM[21][21];
    double pBack[21];
    build_stock_submat((double)aa_weight, subM, pBack);

    // ---- coords bin ----
    std::ifstream fc(coords_path, std::ios::binary);
    if (!fc.good()) { std::cerr << "Cannot open " << coords_path << "\n"; return 1; }
    int n_doms = 0;
    fc.read((char*)&n_doms, sizeof(int));
    if (!fc || n_doms < 0) { std::cerr << "ERROR: invalid or truncated coords file " << coords_path << "\n"; return 1; }
    std::vector<Dom> doms(n_doms);
    std::unordered_map<std::string, int> name2id;
    int aa_map[256];
    for (int i = 0; i < 256; i++) aa_map[i] = 19;
    for (int i = 0; i < 20; i++) aa_map[(unsigned char)B62_ORDER[i]] = i;
    int fs_map[256];
    for (int i = 0; i < 256; i++) fs_map[i] = 20;
    for (int i = 0; i < 20; i++) fs_map[(unsigned char)FS_ORDER[i]] = i;
    for (int i = 0; i < n_doms; i++) {
        int nlen = 0;
        fc.read((char*)&nlen, sizeof(int));
        std::string name(nlen, ' ');
        fc.read(&name[0], nlen);
        int L = 0;
        fc.read((char*)&L, sizeof(int));
        doms[i].L = L;
        doms[i].ca_xyz.resize((size_t)L * 3);
        std::vector<float> cx(L), cy(L), cz(L);
        fc.read((char*)cx.data(), L * sizeof(float));
        fc.read((char*)cy.data(), L * sizeof(float));
        fc.read((char*)cz.data(), L * sizeof(float));
        for (int k = 0; k < L; k++) {
            doms[i].ca_xyz[3*k] = cx[k];
            doms[i].ca_xyz[3*k+1] = cy[k];
            doms[i].ca_xyz[3*k+2] = cz[k];
        }
        std::vector<char> aab(L);
        fc.read(aab.data(), L);
        doms[i].aa.resize(L);
        doms[i].fsaa.resize(L);
        for (int k = 0; k < L; k++) {
            doms[i].aa[k] = aa_map[(unsigned char)aab[k]];
            doms[i].fsaa[k] = fs_map[(unsigned char)aab[k]];
        }
        fc.seekg(L, std::ios::cur);   // trailing 3Di slot: ignored (0p, zero taint)
        name2id[name] = i;
    }

    // ---- feature bin ----
    std::ifstream fv(feat_path, std::ios::binary);
    if (!fv.good()) { std::cerr << "Cannot open " << feat_path << "\n"; return 1; }
    for (int i = 0; i < n_doms; i++) {
        int L = doms[i].L;
        doms[i].feat.resize((size_t)L * D);
        fv.read((char*)doms[i].feat.data(), (std::streamsize)L * D * sizeof(float));
        if (!fv) { std::cerr << "ERROR: short read on " << feat_path << "\n"; return 1; }
        for (int r = 0; r < L; r++) {
            float* row = &doms[i].feat[(size_t)r * D];
            float nrm2 = 0.0f;
            for (int k = 0; k < D; k++) nrm2 += row[k] * row[k];
            float inv = 1.0f / std::max(std::sqrt(nrm2), 1e-8f);
            for (int k = 0; k < D; k++) row[k] *= inv;
        }
    }

    // ---- candidate pairs ----
    std::vector<std::pair<int,int>> pairs;
    std::vector<std::string> qnames, tnames;
    std::ifstream ft(cands_path);
    if (!ft.good()) { std::cerr << "Cannot open " << cands_path << "\n"; return 1; }
    std::string line, qn, tn;
    while (std::getline(ft, line)) {
        if (line.empty()) continue;
        std::istringstream iss(line);
        if (!(iss >> qn >> tn)) continue;
        auto iq = name2id.find(qn), it = name2id.find(tn);
        if (iq != name2id.end() && it != name2id.end()) {
            pairs.push_back({iq->second, it->second});
            qnames.push_back(qn);
            tnames.push_back(tn);
        }
    }
    int N = (int)pairs.size();
    std::vector<float> scores(N, 0.0f), lddts(N, 0.0f), tms(N, 0.0f);
    const bool wantAln = !dump_aln_path.empty();
    struct AlnRec {
        int len = 0, qs = -1, qe = -1, ts = -1, te = -1;
        double tm = 0.0, rmsd = 0.0;
        std::string cigar, pairs_str;
    };
    std::vector<AlnRec> alns(wantAln ? N : 0);

    int maxL = 1;
    for (auto& d : doms) maxL = std::max(maxL, d.L);

    auto t0 = std::chrono::steady_clock::now();
    #pragma omp parallel
    {
        std::vector<float> u, ur, u2, ur2, Hprev, Hcur, Fcol, rm, cm, bias, biasr;
        std::vector<unsigned char> trace;
        MiniTM* tm = do3d ? new MiniTM(maxL + 8) : nullptr;

        #pragma omp for schedule(dynamic, 64)
        for (int idx = 0; idx < N; idx++) {
            const Dom& Q = doms[pairs[idx].first];
            const Dom& T = doms[pairs[idx].second];
            int n = Q.L, m = T.L;
            u.resize((size_t)n * m);
            for (int i = 0; i < n; i++) {
                const float* vi = &Q.feat[(size_t)i * D];
                const float* b62r = B62[Q.aa[i]];
                float* urow = &u[(size_t)i * m];
                for (int j = 0; j < m; j++)
                    urow[j] = 55.0f * dotD(vi, &T.feat[(size_t)j * D], D) + cos_shift
                              + aa_weight * b62r[T.aa[j]];
            }
            if (doBias) {
                comp_bias_int8(Q.fsaa.data(), n, subM, pBack, 1.0f, bias);
                for (int i = 0; i < n; i++) {
                    float* urow = &u[(size_t)i * m];
                    for (int j = 0; j < m; j++) urow[j] += bias[i];
                }
            }
            if (csls_alpha > 0.0f) {
                rm.assign(n, 0.0f); cm.assign(m, 0.0f);
                for (int i = 0; i < n; i++) {
                    float s = 0.0f;
                    const float* urow = &u[(size_t)i * m];
                    for (int j = 0; j < m; j++) s += urow[j];
                    rm[i] = s / m;
                }
                for (int j = 0; j < m; j++) {
                    float s = 0.0f;
                    for (int i = 0; i < n; i++) s += u[(size_t)i * m + j];
                    cm[j] = s / n;
                }
                float gm = 0.0f;
                for (int i = 0; i < n; i++) gm += rm[i];
                gm /= n;
                for (int i = 0; i < n; i++) {
                    float* urow = &u[(size_t)i * m];
                    for (int j = 0; j < m; j++) urow[j] -= csls_alpha * (rm[i] + cm[j] - gm);
                }
            }
            float fwd_best = 0.0f;
            Path path = gotohAffineSW(u.data(), n, m, gap_open, gap_extend, Hprev, Hcur, Fcol, trace, fwd_best);
            float score = fwd_best;
            if (doRev) {
                // reversed query: reversed AA + reversed (already bias-augmented) unary rows.
                ur.assign((size_t)n * m, 0.0f);
                for (int i = 0; i < n; i++) {
                    const float* vi = &Q.feat[(size_t)(n - 1 - i) * D];
                    const float* b62r = B62[Q.aa[n - 1 - i]];
                    float* urow = &ur[(size_t)i * m];
                    for (int j = 0; j < m; j++)
                        urow[j] = 55.0f * dotD(vi, &T.feat[(size_t)j * D], D) + cos_shift
                                  + aa_weight * b62r[T.aa[j]];
                }
                if (doBias) {
                    std::vector<int> revseq(n);
                    for (int i = 0; i < n; i++) revseq[i] = Q.fsaa[n - 1 - i];
                    comp_bias_int8(revseq.data(), n, subM, pBack, 1.0f, biasr);
                    for (int i = 0; i < n; i++) {
                        float* urow = &ur[(size_t)i * m];
                        for (int j = 0; j < m; j++) urow[j] += biasr[i];
                    }
                }
                if (csls_alpha > 0.0f) {
                    // stock applies bias/csls inside each direction's profile; replicate on rev.
                    rm.assign(n, 0.0f); cm.assign(m, 0.0f);
                    for (int i = 0; i < n; i++) {
                        float s = 0.0f;
                        const float* urow = &ur[(size_t)i * m];
                        for (int j = 0; j < m; j++) s += urow[j];
                        rm[i] = s / m;
                    }
                    for (int j = 0; j < m; j++) {
                        float s = 0.0f;
                        for (int i = 0; i < n; i++) s += ur[(size_t)i * m + j];
                        cm[j] = s / n;
                    }
                    float gm = 0.0f;
                    for (int i = 0; i < n; i++) gm += rm[i];
                    gm /= n;
                    for (int i = 0; i < n; i++) {
                        float* urow = &ur[(size_t)i * m];
                        for (int j = 0; j < m; j++) urow[j] -= csls_alpha * (rm[i] + cm[j] - gm);
                    }
                }
                float rev_best = 0.0f;
                gotohAffineSW(ur.data(), n, m, gap_open, gap_extend, Hprev, Hcur, Fcol, trace, rev_best);
                score = fwd_best - rev_best;
            }
            if (do3d && !path.empty()) {
                float lddt = aln_lddt(path, Q, T);
                double tmv = 0.0;
                if ((int)path.size() >= 3) {
                    tm->setQuery(Q);
                    tmv = tm->approxTM(path, T);
                }
                lddts[idx] = lddt;
                tms[idx] = (float)tmv;
                score = score * (float)std::sqrt(std::max(0.0f, lddt) * (float)std::max(0.0, tmv));
            }
            if (doIter2 && !path.empty()) {
                int qs1 = path.front().first, qe1 = path.back().first;
                int ts1 = path.front().second, te1 = path.back().second;
                if ((qs1 >= 15 || (n - 1 - qe1) >= 15) && (ts1 >= 15 || (m - 1 - te1) >= 15)) {
                    const float MASK_NEG = -1e6f;
                    u2 = u;
                    for (int i = 0; i < n; i++) {
                        float* urow = &u2[(size_t)i * m];
                        if (i >= qs1 && i <= qe1) {
                            for (int j = 0; j < m; j++) urow[j] = MASK_NEG;
                        } else {
                            for (int j = ts1; j <= te1; j++) urow[j] = MASK_NEG;
                        }
                    }
                    float fwd2 = 0.0f;
                    Path path2 = gotohAffineSW(u2.data(), n, m, gap_open, gap_extend, Hprev, Hcur, Fcol, trace, fwd2);
                    // Filter out any accidental masked cell
                    Path clean2;
                    clean2.reserve(path2.size());
                    for (auto& pr : path2) {
                        if ((pr.first < qs1 || pr.first > qe1) && (pr.second < ts1 || pr.second > te1))
                            clean2.push_back(pr);
                    }
                    if ((int)clean2.size() >= 15) {
                        float sc2 = fwd2;
                        if (doRev) {
                            ur2 = ur;
                            int rqs1 = n - 1 - qe1, rqe1 = n - 1 - qs1;
                            for (int i = 0; i < n; i++) {
                                float* urow = &ur2[(size_t)i * m];
                                if (i >= rqs1 && i <= rqe1) {
                                    for (int j = 0; j < m; j++) urow[j] = MASK_NEG;
                                } else {
                                    for (int j = ts1; j <= te1; j++) urow[j] = MASK_NEG;
                                }
                            }
                            float rev2 = 0.0f;
                            gotohAffineSW(ur2.data(), n, m, gap_open, gap_extend, Hprev, Hcur, Fcol, trace, rev2);
                            sc2 = fwd2 - rev2;
                        } else {
                            sc2 = fwd2 - gap_open; // above single-gap noise floor when --rev off
                        }
                        if (sc2 > 0.0f) {
                            if (do3d) {
                                float lddt2 = aln_lddt(clean2, Q, T);
                                double tmv2 = 0.0;
                                if ((int)clean2.size() >= 3) {
                                    tm->setQuery(Q);
                                    tmv2 = tm->approxTM(clean2, T);
                                }
                                sc2 = sc2 * (float)std::sqrt(std::max(0.0f, lddt2) * (float)std::max(0.0, tmv2));
                            }
                            if (sc2 > 0.0f) {
                                // Note: stdout lddt/tm columns retain first-pass metrics for paper parity.
                                score += sc2;
                                path.insert(path.end(), clean2.begin(), clean2.end());
                                std::sort(path.begin(), path.end());
                            }
                        }
                    }
                }
            }
            scores[idx] = score;
            if (wantAln) {
                AlnRec& ar = alns[idx];
                ar.len = (int)path.size();
                if (!path.empty()) {
                    ar.qs = path.front().first;  ar.qe = path.back().first;
                    ar.ts = path.front().second; ar.te = path.back().second;
                    ar.cigar = pathToCigar(path);
                    ar.pairs_str = pathToPairs(path);
                    kabschPathMetrics(path, Q.ca_xyz, n, T.ca_xyz, m, ar.rmsd, ar.tm);
                }
            }
        }
        delete tm;
    }
    double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::cerr << "TIMING:" << elapsed << "\n";
    for (int idx = 0; idx < N; idx++) {
        std::cout << qnames[idx] << "\t" << tnames[idx] << "\t" << scores[idx];
        if (do3d) std::cout << "\t" << lddts[idx] << "\t" << tms[idx];
        std::cout << "\n";
    }
    if (wantAln) {
        std::ofstream fa(dump_aln_path);
        fa << "query\ttarget\tq_len\tt_len\tsw_gotoh_dp\taln_len\tq_start\tq_end\tt_start\tt_end\tcigar\ttm_min\tca_rmsd\tpairs\n";
        for (int idx = 0; idx < N; idx++) {
            const AlnRec& ar = alns[idx];
            fa << qnames[idx] << "\t" << tnames[idx] << "\t"
               << doms[pairs[idx].first].L << "\t" << doms[pairs[idx].second].L << "\t"
               << scores[idx] << "\t" << ar.len << "\t" << ar.qs << "\t" << ar.qe << "\t"
               << ar.ts << "\t" << ar.te << "\t" << ar.cigar << "\t" << ar.tm << "\t"
               << ar.rmsd << "\t" << ar.pairs_str << "\n";
        }
    }
    return 0;
}
