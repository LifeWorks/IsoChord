// Fast in-memory 0p Gotoh Smith-Waterman (exact fp32 + AVX2 int8 unary GEMM & Farrar striped int16 SW).
// Enforces csls = 0.0 strictly. Preloads gallery once in RAM and times warm search passes separately
// from one-time DB load.
//
// Build: see ../CMakeLists.txt (cmake -S . -B build && cmake --build build).

#include "zerop_tm.h"  // MIT TM_ms; optional legacy TM-align (CMake option ZEROP_WITH_TMALIGN)
#include <immintrin.h>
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
#include <cstring>
#include <cstdint>
#include <limits>
#include <random>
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

// Constants for quantized int8 64D GEMM + Farrar striped int16 Gotoh SW:
// 1 int16 unit = 2.1 / 8.0 = 0.2625 coop units = 0.125 Foldseek half-bits.
// Default gap_open = 21.0 -> 80 (exact), gap_extend = 2.1 -> 8 (exact).
// Shifted int16 zero = -28000 gives dynamic range [0 .. 60,767] int16 units = [0 .. 15,951] coop units.
static constexpr int16_t SW_ZERO    = -28000;
static constexpr int16_t SW_NEGINF  = -32000;
static constexpr int16_t SW_SAT_LIM =  32750;
static constexpr int     Q_INT8_MAX =  90;   // q_u8 in [0..180], t_s8 in [-90..90]: max pair 32,400 <= 32,767

static const int LANE_A[8] = {0, 1, 2, 3, 8, 9, 10, 11};
static const int LANE_B[8] = {4, 5, 6, 7, 12, 13, 14, 15};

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
};

struct Dom {
    int L = 0;
    int segLen = 0;
    int padD = 64;
    std::vector<float> ca_xyz;       // 3L
    std::vector<int> aa;             // L, 0..19
    std::vector<int> fsaa;           // L, 0..20
    std::vector<float> feat;         // L*D, exact L2-normalized (matches t548)
    std::vector<float> bias_fwd;     // L, precomputed window-40 bias on forward seq
    std::vector<float> bias_rev;     // L, precomputed window-40 bias on reversed seq
    std::vector<int16_t> delta_bias_i16; // L, round(S_sw * (bias_rev[r] - bias_fwd[L-1-r]))
    std::vector<float> lddt_norm;    // L, precomputed 1/cnt (<15A neighbors) for aln_lddt
    std::vector<float> lddt_norm_lr; // L, 1/cnt of long-range (|i-j|>=12) <15A neighbours (lrLDDT)
    double lddt_n_lr = 0.0;          // number of long-range query pairs (0 -> lrLDDT falls back to lDDT)

    // Query-side 64D-padded uint8 quantization (q_s8 + 90 in [0..180], trailing 55..63 = 0):
    AlignedBuf q_u8_buf;             // L * 64 bytes
    std::vector<float> q_scale;      // L, max_abs / 90.0f

    // Target-side pre-striped 64D-padded int8 quantization for Farrar 16-lane segments:
    // For each segment s in [0..segLen) and 4-dim group p in [0..15] (16*4 = 64D):
    //   2 x __m256i (V_t_A for LANE_A, V_t_B for LANE_B), each holding 8 lanes x 4 int8 bytes.
    AlignedBuf t_packed_buf;         // segLen * 16 * 2 * 32 bytes
    AlignedBuf t_tsum_buf;           // segLen * 2 * 32 bytes (__m256i int32: 90 * sum_k t_s8)
    AlignedBuf t_scale_buf;          // segLen * 2 * 32 bytes (__m256 float: 55 * S_sw * s_t, 0 on dummy)
    AlignedBuf t_aa_buf;             // segLen * 2 * 32 bytes (__m256i int32: aa index 0..19, 20 on dummy)
};

typedef std::vector<std::pair<int,int>> Path;

// Stage-3 mode: default --rescore3d = pure-MIT sw*sqrt(TM_ms*lrLDDT) (zerop_tm.h);
// --rescore3d-legacy = Foldseek TM-align + all-pair lDDT (needs -DZEROP_WITH_TMALIGN=ON).
static bool g_rescore3d_legacy = false;

static inline float dotD_exact(const float* a, const float* b, int D) {
    float s = 0.0f;
    #pragma omp simd reduction(+:s)
    for (int k = 0; k < D; k++) s += a[k] * b[k];
    return s;
}

// Score-only 1D-row float32 Gotoh SW (zero n*m trace buffer). Also records (bi, bj) for optional bounded traceback.
static float gotohScoreOnlyFp32(const float* u_raw, const float* row_bias, bool rev_rows,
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
        const float* urow = u_raw + (size_t)src_row * m;
        const float b_i = row_bias ? row_bias[i - 1] : 0.0f;
        for (int j = 1; j <= m; j++) {
            float e_open = Hcur[j - 1] - gap_open;
            float e_ext  = E - gap_extend;
            E = (e_ext > e_open) ? e_ext : e_open;
            float f_open = Hprev[j] - gap_open;
            float f_ext  = Fcol[j] - gap_extend;
            float F = (f_ext > f_open) ? f_ext : f_open;
            Fcol[j] = F;
            float h_diag = Hprev[j - 1] + (urow[j - 1] + b_i);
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

// Exact float32 traceback up to row max_i = bi (verbatim t548 tie-breaking).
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
// AVX2 helpers: shift-left-1-lane (epi16), horizontal max (epi16), int8 GEMM,
// and Farrar striped AVX2 int16 Gotoh SW (score-only + striped traceback)
// ============================================================================
static inline __m256i shift_left_1_epi16(__m256i v, __m256i v_fill) {
    // Lane l (l=1..15) receives lane l-1 of v; lane 0 receives lane 7 of v_fill.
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

// Compute striped int16 unary matrix u_striped[n * segLen] (each element is __m256i = 16 int16 lanes)
// using 64D-padded AVX2 _mm256_maddubs_epi16 + _mm256_madd_epi16 (14 x 4 = 56 active dims, 56..63 zero).
static void build_unary_int8_avx2(const Dom& Q, const Dom& T, int nPairs4,
                                  const float b62_bias_tbl[20][21],
                                  bool doBias, float sw_scale,
                                  __m256i* __restrict u_striped) {
    const int n = Q.L;
    const int segLen = T.segLen;
    const uint8_t* __restrict q_base = (const uint8_t*)Q.q_u8_buf.ptr;
    const __m256i* __restrict t_pack = (const __m256i*)T.t_packed_buf.ptr;
    const __m256i* __restrict t_tsum = (const __m256i*)T.t_tsum_buf.ptr;
    const __m256*  __restrict t_scl  = (const __m256*)T.t_scale_buf.ptr;
    const __m256i* __restrict t_aa   = (const __m256i*)T.t_aa_buf.ptr;
    const __m256i v_ones = _mm256_set1_epi16(1);

    alignas(64) float row_tbl[4][24];
    int i = 0;
    // Unroll 2 query rows at a time to reuse T's pre-striped vectors from L1 cache
    for (; i + 1 < n; i += 2) {
        const uint8_t* q0 = q_base + (size_t)i * 64;
        const uint8_t* q1 = q_base + (size_t)(i + 1) * 64;
        const __m256 v_sq0 = _mm256_set1_ps(Q.q_scale[i]);
        const __m256 v_sq1 = _mm256_set1_ps(Q.q_scale[i + 1]);
        const float bf0 = doBias ? (sw_scale * Q.bias_fwd[i]) : 0.0f;
        const float bf1 = doBias ? (sw_scale * Q.bias_fwd[i + 1]) : 0.0f;
        const int aa0 = Q.aa[i], aa1 = Q.aa[i + 1];
        for (int b = 0; b < 20; b++) {
            row_tbl[0][b] = b62_bias_tbl[aa0][b] + bf0;
            row_tbl[1][b] = b62_bias_tbl[aa1][b] + bf1;
        }
        row_tbl[0][20] = -32000.0f;
        row_tbl[1][20] = -32000.0f;

        __m256i* out0 = u_striped + (size_t)i * segLen;
        __m256i* out1 = u_striped + (size_t)(i + 1) * segLen;

        for (int s = 0; s < segLen; s++) {
            __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
            __m256i acc1A = _mm256_setzero_si256(), acc1B = _mm256_setzero_si256();
            const __m256i* tp = t_pack + (size_t)s * 32;
            for (int p = 0; p < nPairs4; p++) {
                const __m256i vtA = tp[2 * p + 0];
                const __m256i vtB = tp[2 * p + 1];
                const __m256i vq0 = _mm256_set1_epi32(*(const int32_t*)(q0 + 4 * p));
                const __m256i vq1 = _mm256_set1_epi32(*(const int32_t*)(q1 + 4 * p));
                acc0A = _mm256_add_epi32(acc0A, _mm256_madd_epi16(_mm256_maddubs_epi16(vq0, vtA), v_ones));
                acc0B = _mm256_add_epi32(acc0B, _mm256_madd_epi16(_mm256_maddubs_epi16(vq0, vtB), v_ones));
                acc1A = _mm256_add_epi32(acc1A, _mm256_madd_epi16(_mm256_maddubs_epi16(vq1, vtA), v_ones));
                acc1B = _mm256_add_epi32(acc1B, _mm256_madd_epi16(_mm256_maddubs_epi16(vq1, vtB), v_ones));
            }
            const __m256i tsA = t_tsum[2 * s + 0], tsB = t_tsum[2 * s + 1];
            const __m256  scA = t_scl[2 * s + 0],  scB = t_scl[2 * s + 1];
            const __m256i aaA = t_aa[2 * s + 0],   aaB = t_aa[2 * s + 1];

            __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, tsA));
            __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, tsB));
            __m256 off0A = _mm256_i32gather_ps(row_tbl[0], aaA, 4);
            __m256 off0B = _mm256_i32gather_ps(row_tbl[0], aaB, 4);
            __m256 f0A = _mm256_fmadd_ps(d0A, _mm256_mul_ps(v_sq0, scA), off0A);
            __m256 f0B = _mm256_fmadd_ps(d0B, _mm256_mul_ps(v_sq0, scB), off0B);
            out0[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f0A), _mm256_cvtps_epi32(f0B));

            __m256 d1A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1A, tsA));
            __m256 d1B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc1B, tsB));
            __m256 off1A = _mm256_i32gather_ps(row_tbl[1], aaA, 4);
            __m256 off1B = _mm256_i32gather_ps(row_tbl[1], aaB, 4);
            __m256 f1A = _mm256_fmadd_ps(d1A, _mm256_mul_ps(v_sq1, scA), off1A);
            __m256 f1B = _mm256_fmadd_ps(d1B, _mm256_mul_ps(v_sq1, scB), off1B);
            out1[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f1A), _mm256_cvtps_epi32(f1B));
        }
    }
    for (; i < n; i++) {
        const uint8_t* q0 = q_base + (size_t)i * 64;
        const __m256 v_sq0 = _mm256_set1_ps(Q.q_scale[i]);
        const float bf0 = doBias ? (sw_scale * Q.bias_fwd[i]) : 0.0f;
        const int aa0 = Q.aa[i];
        for (int b = 0; b < 20; b++) row_tbl[0][b] = b62_bias_tbl[aa0][b] + bf0;
        row_tbl[0][20] = -32000.0f;
        __m256i* out0 = u_striped + (size_t)i * segLen;
        for (int s = 0; s < segLen; s++) {
            __m256i acc0A = _mm256_setzero_si256(), acc0B = _mm256_setzero_si256();
            const __m256i* tp = t_pack + (size_t)s * 32;
            for (int p = 0; p < nPairs4; p++) {
                const __m256i vtA = tp[2 * p + 0];
                const __m256i vtB = tp[2 * p + 1];
                const __m256i vq0 = _mm256_set1_epi32(*(const int32_t*)(q0 + 4 * p));
                acc0A = _mm256_add_epi32(acc0A, _mm256_madd_epi16(_mm256_maddubs_epi16(vq0, vtA), v_ones));
                acc0B = _mm256_add_epi32(acc0B, _mm256_madd_epi16(_mm256_maddubs_epi16(vq0, vtB), v_ones));
            }
            const __m256i tsA = t_tsum[2 * s + 0], tsB = t_tsum[2 * s + 1];
            const __m256  scA = t_scl[2 * s + 0],  scB = t_scl[2 * s + 1];
            const __m256i aaA = t_aa[2 * s + 0],   aaB = t_aa[2 * s + 1];
            __m256 d0A = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0A, tsA));
            __m256 d0B = _mm256_cvtepi32_ps(_mm256_sub_epi32(acc0B, tsB));
            __m256 off0A = _mm256_i32gather_ps(row_tbl[0], aaA, 4);
            __m256 off0B = _mm256_i32gather_ps(row_tbl[0], aaB, 4);
            __m256 f0A = _mm256_fmadd_ps(d0A, _mm256_mul_ps(v_sq0, scA), off0A);
            __m256 f0B = _mm256_fmadd_ps(d0B, _mm256_mul_ps(v_sq0, scB), off0B);
            out0[s] = _mm256_packs_epi32(_mm256_cvtps_epi32(f0A), _mm256_cvtps_epi32(f0B));
        }
    }
}

// Farrar striped AVX2 int16 Gotoh SW (score-only, 16 cells/vector).
// Supports forward (rev_rows=false, row_delta_i16=nullptr) AND zero-GEMM reverse
// (rev_rows=true, reading u_striped[n-1-r] + optional row_delta_i16[r]).
static int16_t farrar_sw_score_only_avx2(const __m256i* __restrict u_striped,
                                         const int16_t* __restrict row_delta_i16,
                                         bool rev_rows, int n, int segLen,
                                         int16_t gap_open_i16, int16_t gap_ext_i16,
                                         __m256i* __restrict Hprev,
                                         __m256i* __restrict Hcur,
                                         __m256i* __restrict Fcol) {
    const __m256i v_zero   = _mm256_set1_epi16(SW_ZERO);
    const __m256i v_neginf = _mm256_set1_epi16(SW_NEGINF);
    const __m256i v_go     = _mm256_set1_epi16(gap_open_i16);
    const __m256i v_ge     = _mm256_set1_epi16(gap_ext_i16);
    const __m256i v_go_ge  = _mm256_set1_epi16((int16_t)(gap_open_i16 - gap_ext_i16));

    for (int s = 0; s < segLen; s++) {
        Hprev[s] = v_zero;
        Fcol[s]  = v_neginf;
    }
    __m256i v_best = v_zero;

    for (int r = 0; r < n; r++) {
        const int src_row = rev_rows ? (n - 1 - r) : r;
        const __m256i* __restrict u_row = u_striped + (size_t)src_row * segLen;
        const bool has_delta = (row_delta_i16 != nullptr && row_delta_i16[r] != 0);
        const __m256i v_delta = has_delta ? _mm256_set1_epi16(row_delta_i16[r]) : _mm256_setzero_si256();

        __m256i vE = v_neginf;
        __m256i vH_diag_s0 = shift_left_1_epi16(Hprev[segLen - 1], v_zero);

        for (int s = 0; s < segLen; s++) {
            __m256i vH_prev_diag = (s == 0) ? vH_diag_s0 : Hprev[s - 1];
            __m256i vu = has_delta ? _mm256_adds_epi16(u_row[s], v_delta) : u_row[s];
            __m256i vH = _mm256_adds_epi16(vH_prev_diag, vu);
            __m256i vF = _mm256_max_epi16(_mm256_subs_epi16(Hprev[s], v_go),
                                          _mm256_subs_epi16(Fcol[s], v_ge));
            Fcol[s] = vF;
            vH = _mm256_max_epi16(_mm256_max_epi16(v_zero, vH), _mm256_max_epi16(vF, vE));
            Hcur[s] = vH;
            v_best = _mm256_max_epi16(v_best, vH);
            vE = _mm256_max_epi16(_mm256_subs_epi16(vH, v_go), _mm256_subs_epi16(vE, v_ge));
        }

        // Lazy-E wrap-around pass (pure gap extension vE - ge; strictly decreases every step!)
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
            if (++s == segLen) {
                s = 0;
                vE = shift_left_1_epi16(vE, v_neginf);
            }
        }
        std::swap(Hprev, Hcur);
    }
    return hmax_epi16(v_best);
}

// Farrar striped AVX2 int16 Gotoh SW WITH striped direction bits for 3D rescore traceback!
// Bit encoding per int16 lane in trace_striped[r * segLen + s]:
//   bits 0..1 (h_src): 0 = ZERO, 1 = DIAG, 2 = E (horiz), 3 = F (vert)
//   bit  2    (e_out): 1 if outgoing E from this cell (i, j) to (i, j+1) extended E[i, j] - ge (> H[i, j] - go)
//   bit  3    (f_src): 1 if F[i, j] extended F[i-1, j] - ge (> H[i-1, j] - go)
static int16_t farrar_sw_trace_avx2(const __m256i* __restrict u_striped,
                                    int n, int m, int segLen,
                                    int16_t gap_open_i16, int16_t gap_ext_i16,
                                    __m256i* __restrict Hprev,
                                    __m256i* __restrict Hcur,
                                    __m256i* __restrict Fcol,
                                    __m256i* __restrict Hbest_row,
                                    __m256i* __restrict trace_striped,
                                    int& out_bi, int& out_bj) {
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
    const __m256i v_not3 = _mm256_set1_epi16(~3);

    for (int s = 0; s < segLen; s++) {
        Hprev[s] = v_zero;
        Fcol[s]  = v_neginf;
    }
    int16_t global_best = SW_ZERO;
    int best_r = -1;

    for (int r = 0; r < n; r++) {
        const __m256i* __restrict u_row = u_striped + (size_t)r * segLen;
        __m256i* __restrict t_row = trace_striped + (size_t)r * segLen;
        __m256i vE = v_neginf;
        __m256i v_row_best = v_zero;
        __m256i vH_diag_s0 = shift_left_1_epi16(Hprev[segLen - 1], v_zero);

        for (int s = 0; s < segLen; s++) {
            __m256i vH_prev_diag = (s == 0) ? vH_diag_s0 : Hprev[s - 1];
            __m256i vH_diag = _mm256_adds_epi16(vH_prev_diag, u_row[s]);

            __m256i f_open = _mm256_subs_epi16(Hprev[s], v_go);
            __m256i f_ext  = _mm256_subs_epi16(Fcol[s], v_ge);
            __m256i f_src  = _mm256_and_si256(_mm256_cmpgt_epi16(f_ext, f_open), v_8);
            __m256i vF     = _mm256_max_epi16(f_open, f_ext);
            Fcol[s] = vF;

            // Tie-breaking strictly matching t548: 0 -> diag(1) -> E(2) -> F(3) using strict >
            __m256i vH = v_zero;
            __m256i h_src = _mm256_setzero_si256();
            __m256i m_diag = _mm256_cmpgt_epi16(vH_diag, vH);
            vH = _mm256_blendv_epi8(vH, vH_diag, m_diag);
            h_src = _mm256_blendv_epi8(h_src, v_1, m_diag);

            __m256i m_e = _mm256_cmpgt_epi16(vE, vH);
            vH = _mm256_blendv_epi8(vH, vE, m_e);
            h_src = _mm256_blendv_epi8(h_src, v_2, m_e);

            __m256i m_f = _mm256_cmpgt_epi16(vF, vH);
            vH = _mm256_blendv_epi8(vH, vF, m_f);
            h_src = _mm256_blendv_epi8(h_src, v_3, m_f);

            Hcur[s] = vH;
            v_row_best = _mm256_max_epi16(v_row_best, vH);

            __m256i e_open_out = _mm256_subs_epi16(vH, v_go);
            __m256i e_ext_out  = _mm256_subs_epi16(vE, v_ge);
            __m256i e_out      = _mm256_and_si256(_mm256_cmpgt_epi16(e_ext_out, e_open_out), v_4);
            vE = _mm256_max_epi16(e_open_out, e_ext_out);

            t_row[s] = _mm256_or_si256(h_src, _mm256_or_si256(e_out, f_src));
        }

        // Lazy-E wrap-around pass with exact trace bit updates
        vE = shift_left_1_epi16(vE, v_neginf);
        int s = 0;
        while (true) {
            __m256i thresh = _mm256_subs_epi16(Hcur[s], v_go_ge);
            __m256i cmp = _mm256_cmpgt_epi16(vE, thresh);
            if (_mm256_testz_si256(cmp, cmp)) break;

            // Update Hcur & h_src wherever vE strictly beats Hcur[s]:
            // Wait: in t548 tie-breaking, F beats E on ties (F > E_or_diag; E only wins if E > diag AND F <= E).
            // Since Hcur[s] = max(0, diag, E_old, F), vE > Hcur[s] <=> vE > max(0, diag, F) AND vE > E_old!
            __m256i m_e = _mm256_cmpgt_epi16(vE, Hcur[s]);
            __m256i vH  = _mm256_max_epi16(Hcur[s], vE);
            Hcur[s] = vH;
            v_row_best = _mm256_max_epi16(v_row_best, vH);

            __m256i tr = t_row[s];
            __m256i new_hsrc = _mm256_or_si256(_mm256_and_si256(tr, v_not3), v_2);
            tr = _mm256_blendv_epi8(tr, new_hsrc, m_e);
            if (gap_open_i16 > gap_ext_i16) {
                tr = _mm256_or_si256(tr, _mm256_and_si256(cmp, v_4));
            }
            t_row[s] = tr;

            vE = _mm256_subs_epi16(vE, v_ge);
            if (++s == segLen) {
                s = 0;
                vE = shift_left_1_epi16(vE, v_neginf);
            }
        }

        int16_t rbest = hmax_epi16(v_row_best);
        if (rbest > global_best) {
            global_best = rbest;
            best_r = r;
            std::memcpy(Hbest_row, Hcur, (size_t)segLen * sizeof(__m256i));
        }
        std::swap(Hprev, Hcur);
    }

    if (best_r < 0 || global_best <= SW_ZERO) {
        out_bi = -1;
        out_bj = -1;
        return SW_ZERO;
    }
    // Find earliest j in [0..m) achieving global_best on row best_r (matches t548 `if (h > best)`)
    const int16_t* hb = (const int16_t*)Hbest_row;
    int best_j = -1;
    for (int j = 0; j < m; j++) {
        int s = j % segLen;
        int l = j / segLen;
        if (hb[s * 16 + l] == global_best) { best_j = j; break; }
    }
    out_bi = best_r;
    out_bj = best_j;
    return global_best;
}

static Path decode_striped_trace(const __m256i* __restrict trace_striped,
                                 int segLen, int bi, int bj) {
    Path path;
    if (bi < 0 || bj < 0) return path;
    const int16_t* tr_base = (const int16_t*)trace_striped;
    int i = bi, j = bj, state = 0;
    while (i >= 0 && j >= 0) {
        int s = j % segLen;
        int l = j / segLen;
        int16_t t = tr_base[((size_t)i * segLen + s) * 16 + l];
        if (state == 0) {
            int hs = t & 3;
            if (hs == 0) break;
            if (hs == 1) { path.emplace_back(i, j); i--; j--; }
            else if (hs == 2) state = 1;
            else state = 2;
        } else if (state == 1) {
            j--;
            if (j < 0) break;
            int s_prev = j % segLen;
            int l_prev = j / segLen;
            int16_t t_prev = tr_base[((size_t)i * segLen + s_prev) * 16 + l_prev];
            int es = (t_prev >> 2) & 1;
            if (es == 0) state = 0;
        } else {
            int fs = (t >> 3) & 1;
            i--;
            if (fs == 0) state = 0;
        }
    }
    std::reverse(path.begin(), path.end());
    return path;
}

// Fast exact LDDT: uses precomputed Q.lddt_norm and exact IEEE-754 dq2 >= 225.0f filter before sqrtf.
static double dom_lddt_lr_norms(const Dom& d, std::vector<float>& norm_lr) {
    const int L = d.L;
    std::vector<float> x(L), y(L), z(L);
    for (int i = 0; i < L; i++) { x[i] = d.ca_xyz[3*i]; y[i] = d.ca_xyz[3*i+1]; z[i] = d.ca_xyz[3*i+2]; }
    return zerop::lddt_lr_norms(L, x.data(), y.data(), z.data(), norm_lr);
}

template <bool LR>
static float aln_lddt_fast_t(const Path& p, const Dom& Q, const Dom& T, std::vector<float>& red) {
    const int K = (int)p.size();
    if (K == 0) return 0.0f;
    if ((int)red.size() < K) red.resize(K);
    std::fill(red.begin(), red.begin() + K, 0.0f);
    const float* __restrict qxyz = Q.ca_xyz.data();
    const float* __restrict txyz = T.ca_xyz.data();
    for (int a = 0; a < K; a++) {
        const int qi = p[a].first;
        const int ti = p[a].second;
        const float qxi = qxyz[3*qi], qyi = qxyz[3*qi+1], qzi = qxyz[3*qi+2];
        const float txi = txyz[3*ti], tyi = txyz[3*ti+1], tzi = txyz[3*ti+2];
        float acc_a = red[a];
        for (int b = a + 1; b < K; b++) {
            const int qj = p[b].first;
            if (LR && std::abs(qj - qi) < 12) continue;
            const float dx = qxi - qxyz[3*qj], dy = qyi - qxyz[3*qj+1], dz = qzi - qxyz[3*qj+2];
            const float dq2 = dx*dx + dy*dy + dz*dz;
            if (dq2 >= 225.0f) continue;
            const float dq = std::sqrt(dq2);
            if (dq >= 15.0f) continue;
            const int tj = p[b].second;
            const float ex = txi - txyz[3*tj], ey = tyi - txyz[3*tj+1], ez = tzi - txyz[3*tj+2];
            const float dl = std::abs(dq - std::sqrt(ex*ex + ey*ey + ez*ez));
            const float sc = 0.25f * ((dl < 0.5f) + (dl < 1.0f) + (dl < 2.0f) + (dl < 4.0f));
            acc_a += sc;
            red[b] += sc;
        }
        red[a] = acc_a;
    }
    float sum = 0.0f;
    int cnt = 0;
    const float* __restrict qnorm = LR ? Q.lddt_norm_lr.data() : Q.lddt_norm.data();
    for (int a = 0; a < K; a++) {
        float v = red[a] * qnorm[p[a].first];
        if (v == v) { sum += v; cnt++; }
    }
    return cnt ? sum / cnt : 0.0f;
}
// lrLDDT in the default mode (all-pair lDDT if the query has no long-range contact); lDDT in legacy mode.
static float aln_lddt_fast(const Path& p, const Dom& Q, const Dom& T, std::vector<float>& red) {
    if (!g_rescore3d_legacy && Q.lddt_n_lr > 0.5) return aln_lddt_fast_t<true>(p, Q, T, red);
    return aln_lddt_fast_t<false>(p, Q, T, red);
}

struct MiniTM {
    int maxL;
    Coordinates r1, r2, xtm, ytm, xt, xa, ya;
    float* mem;
    float* qx; float* qy; float* qz;
    float* tx; float* ty; float* tz;
    int* invmap;
    int queryLen = 0;
    int curQid = -1;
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
    void ensureQuery(int qid, const Dom& Q) {
        if (curQid == qid) return;
        curQid = qid;
        queryLen = Q.L;
        for (int i = 0; i < Q.L; i++) {
            qx[i] = Q.ca_xyz[3*i]; qy[i] = Q.ca_xyz[3*i+1]; qz[i] = Q.ca_xyz[3*i+2];
        }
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

// ============================================================================
// Built-in self-test verifying AVX2 shift, int8 GEMM, Farrar SW & traceback
// ============================================================================
static int run_self_test() {
    // 1. Test shift_left_1_epi16
    alignas(32) int16_t in[16], out[16];
    for (int i = 0; i < 16; i++) in[i] = (int16_t)(100 + i);
    __m256i vin = _mm256_load_si256((const __m256i*)in);
    __m256i vsh = shift_left_1_epi16(vin, _mm256_set1_epi16(-777));
    _mm256_store_si256((__m256i*)out, vsh);
    if (out[0] != -777) { std::cerr << "FAIL shift[0]=" << out[0] << "\n"; return 1; }
    for (int i = 1; i < 16; i++) {
        if (out[i] != 100 + i - 1) { std::cerr << "FAIL shift[" << i << "]=" << out[i] << "\n"; return 1; }
    }

    // 2. Test Farrar striped AVX2 score-only + trace against exact scalar int16 Gotoh SW
    std::mt19937 rng(42);
    const int16_t go = 80, ge = 8;
    for (int tc = 0; tc < 60; tc++) {
        int n = 1 + (rng() % 95);
        int m = 1 + (rng() % 113);
        int segLen = (m + 15) / 16;
        std::vector<int16_t> u_lin((size_t)n * m);
        for (int i = 0; i < n * m; i++) {
            // Mix normal random cells and high-scoring regions that force multi-wrap horizontal gaps
            u_lin[i] = (tc % 3 == 0) ? (int16_t)((int)(rng() % 300) - 100)
                                     : (int16_t)((int)(rng() % 180) - 110);
        }
        if (tc % 2 == 1 && m > 20) {
            int row = rng() % n;
            u_lin[row * m + 0] = 900; // huge spike at col 0 to force E wrap across all segments!
        }

        // Reference scalar int16 Gotoh SW with t548 tie-breaking
        std::vector<int16_t> hp(m + 1, SW_ZERO), hc(m + 1, SW_ZERO), fc(m + 1, SW_NEGINF);
        int16_t ref_best = SW_ZERO;
        int ref_bi = -1, ref_bj = -1;
        for (int i = 1; i <= n; i++) {
            hc[0] = SW_ZERO;
            int16_t E = SW_NEGINF;
            for (int j = 1; j <= m; j++) {
                int16_t eo = (int16_t)std::max(-32768, (int)hc[j-1] - go);
                int16_t ee = (int16_t)std::max(-32768, (int)E - ge);
                E = (ee > eo) ? ee : eo;
                int16_t fo = (int16_t)std::max(-32768, (int)hp[j] - go);
                int16_t fe = (int16_t)std::max(-32768, (int)fc[j] - ge);
                int16_t F = (fe > fo) ? fe : fo;
                fc[j] = F;
                int hd_int = (int)hp[j-1] + (int)u_lin[(i-1)*m + (j-1)];
                int16_t hd = (int16_t)std::min(32767, std::max(-32768, hd_int));
                int16_t h = SW_ZERO;
                if (hd > h) h = hd;
                if (E > h)  h = E;
                if (F > h)  h = F;
                hc[j] = h;
                if (h > ref_best) { ref_best = h; ref_bi = i - 1; ref_bj = j - 1; }
            }
            std::swap(hp, hc);
        }

        // Pack u_lin into striped layout
        AlignedBuf u_buf((size_t)n * segLen * 32), hp_b(segLen * 32), hc_b(segLen * 32),
                   fc_b(segLen * 32), hb_b(segLen * 32), tr_b((size_t)n * segLen * 32);
        int16_t* us = (int16_t*)u_buf.ptr;
        for (int r = 0; r < n; r++) {
            for (int s = 0; s < segLen; s++) {
                for (int l = 0; l < 16; l++) {
                    int j = l * segLen + s;
                    us[(r * segLen + s) * 16 + l] = (j < m) ? u_lin[r * m + j] : (int16_t)-32000;
                }
            }
        }
        int16_t sc1 = farrar_sw_score_only_avx2((const __m256i*)u_buf.ptr, nullptr, false,
                                                n, segLen, go, ge,
                                                (__m256i*)hp_b.ptr, (__m256i*)hc_b.ptr, (__m256i*)fc_b.ptr);
        int bi = -1, bj = -1;
        int16_t sc2 = farrar_sw_trace_avx2((const __m256i*)u_buf.ptr, n, m, segLen, go, ge,
                                           (__m256i*)hp_b.ptr, (__m256i*)hc_b.ptr, (__m256i*)fc_b.ptr,
                                           (__m256i*)hb_b.ptr, (__m256i*)tr_b.ptr, bi, bj);
        if (sc1 != ref_best || sc2 != ref_best || bi != ref_bi || bj != ref_bj) {
            std::cerr << "FAIL tc=" << tc << " ref=" << ref_best << " sc1=" << sc1 << " sc2=" << sc2
                      << " bi=" << bi << "/" << ref_bi << " bj=" << bj << "/" << ref_bj << "\n";
            return 1;
        }
        if (ref_best > SW_ZERO && ref_best < SW_SAT_LIM) {
            Path p = decode_striped_trace((const __m256i*)tr_b.ptr, segLen, bi, bj);
            if (p.empty() || p.back().first != ref_bi || p.back().second != ref_bj) {
                std::cerr << "FAIL path endpoints tc=" << tc << "\n";
                return 1;
            }
            // Verify path score equals ref_best - SW_ZERO!
            int pscore = 0;
            for (size_t k = 0; k < p.size(); k++) {
                if (k > 0) {
                    int di = p[k].first - p[k-1].first;
                    int dj = p[k].second - p[k-1].second;
                    if (di < 1 || dj < 1 || (di > 1 && dj > 1)) {
                        // Wait: Gotoh CAN transition E -> F across adjacent gaps if beneficial!
                        // Penalty is gap(di-1) + gap(dj-1).
                    }
                    if (di > 1) pscore -= go + (di - 2) * ge;
                    if (dj > 1) pscore -= go + (dj - 2) * ge;
                }
                pscore += u_lin[p[k].first * m + p[k].second];
            }
            if (pscore != (int)ref_best - (int)SW_ZERO) {
                std::cerr << "FAIL path score tc=" << tc << " got=" << pscore
                          << " expected=" << ((int)ref_best - (int)SW_ZERO) << "\n";
                return 1;
            }
        }
    }
    std::cout << "SELF_TEST_OK: shift_left_1_epi16 + 60x Farrar AVX2 int16 SW & striped traceback bit-exact\n";
    return 0;
}

static void prepare_domain_int8(Dom& d, int D, float sw_scale) {
    const int L = d.L;
    const int segLen = (L + 15) / 16;
    d.segLen = segLen;
    d.q_u8_buf.reset((size_t)L * 64);
    d.q_scale.resize(L, 0.0f);
    uint8_t* q_u8 = (uint8_t*)d.q_u8_buf.ptr;
    std::memset(q_u8, 0, (size_t)L * 64);

    std::vector<int8_t> t_s8((size_t)L * 64, 0);
    std::vector<int32_t> t_sum90(L, 0);
    std::vector<float> t_scl(L, 0.0f);

    for (int r = 0; r < L; r++) {
        const float* row = &d.feat[(size_t)r * D];
        float max_abs = 0.0f;
        for (int k = 0; k < D; k++) max_abs = std::max(max_abs, std::abs(row[k]));
        float sq = (max_abs > 1e-12f) ? (max_abs / (float)Q_INT8_MAX) : 0.0f;
        float inv = (max_abs > 1e-12f) ? ((float)Q_INT8_MAX / max_abs) : 0.0f;
        d.q_scale[r] = sq;
        t_scl[r] = 55.0f * sw_scale * sq;
        int32_t ssum = 0;
        for (int k = 0; k < D; k++) {
            int qv = (int)std::lrintf(row[k] * inv);
            qv = std::max(-Q_INT8_MAX, std::min(Q_INT8_MAX, qv));
            q_u8[(size_t)r * 64 + k] = (uint8_t)(qv + Q_INT8_MAX);
            t_s8[(size_t)r * 64 + k] = (int8_t)qv;
            ssum += qv;
        }
        t_sum90[r] = Q_INT8_MAX * ssum;
    }

    d.t_packed_buf.reset((size_t)segLen * 32 * 32);
    d.t_tsum_buf.reset((size_t)segLen * 2 * 32);
    d.t_scale_buf.reset((size_t)segLen * 2 * 32);
    d.t_aa_buf.reset((size_t)segLen * 2 * 32);
    std::memset(d.t_packed_buf.ptr, 0, d.t_packed_buf.bytes);

    int8_t*   pack_b = (int8_t*)d.t_packed_buf.ptr;
    int32_t*  tsum_p = (int32_t*)d.t_tsum_buf.ptr;
    float*    scl_p  = (float*)d.t_scale_buf.ptr;
    int32_t*  aa_p   = (int32_t*)d.t_aa_buf.ptr;

    for (int s = 0; s < segLen; s++) {
        for (int u = 0; u < 8; u++) {
            int jA = LANE_A[u] * segLen + s;
            int jB = LANE_B[u] * segLen + s;
            tsum_p[(2 * s + 0) * 8 + u] = (jA < L) ? t_sum90[jA] : 0;
            tsum_p[(2 * s + 1) * 8 + u] = (jB < L) ? t_sum90[jB] : 0;
            scl_p[(2 * s + 0) * 8 + u]  = (jA < L) ? t_scl[jA]   : 0.0f;
            scl_p[(2 * s + 1) * 8 + u]  = (jB < L) ? t_scl[jB]   : 0.0f;
            aa_p[(2 * s + 0) * 8 + u]   = (jA < L) ? d.aa[jA]    : 20;
            aa_p[(2 * s + 1) * 8 + u]   = (jB < L) ? d.aa[jB]    : 20;

            for (int p = 0; p < 16; p++) {
                int8_t* dstA = pack_b + ((size_t)s * 32 + 2 * p + 0) * 32 + 4 * u;
                int8_t* dstB = pack_b + ((size_t)s * 32 + 2 * p + 1) * 32 + 4 * u;
                if (jA < L) std::memcpy(dstA, &t_s8[(size_t)jA * 64 + 4 * p], 4);
                if (jB < L) std::memcpy(dstB, &t_s8[(size_t)jB * 64 + 4 * p], 4);
            }
        }
    }
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string(argv[1]) == "--has-tmalign") {
        return zerop_print_has_tmalign();
    }
    if (argc == 2 && std::string(argv[1]) == "--has-rescore3d") {
        return zerop_print_has_rescore3d();
    }
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        return run_self_test();
    }
    if (argc < 5) {
        std::cerr << "Usage: sw_fast_0p_bdw <coords_bin> <feat_bin> <cands_tsv> <dim>"
                  << " [--prec fp32|int8] [--runs 1] [--warmup 0]"
                  << " [--aa-weight 0.0] [--rev] [--comp-bias] [--rescore3d | --rescore3d-legacy] [--t548-neg-3d]"
                  << " [--cos-shift -20.0] [--gap-open 21.0] [--gap-extend 2.1] [--csls 0.0]"
                  << " [--out scores.tsv] [--timing-json timing.json]\n";
        return 1;
    }

    std::string coords_path = argv[1], feat_path = argv[2], cands_path = argv[3];
    int D = std::stoi(argv[4]);
    if (D <= 0 || D > 64) { std::cerr << "Supported dim 1..64, got " << D << "\n"; return 1; }

    std::string prec = "int8";
    int n_runs = 1, n_warmup = 0;
    float cos_shift = -20.0f;
    float aa_weight = 0.0f, gap_open = 21.0f, gap_extend = 2.1f, csls_alpha = 0.0f;
    bool doRev = false, doBias = false, do3d = false, t548Neg3d = false;
    std::string out_tsv_path, timing_json_path;

    for (int a = 5; a < argc; a++) {
        std::string arg = argv[a];
        if (arg == "--prec" && a + 1 < argc) prec = argv[++a];
        else if (arg == "--runs" && a + 1 < argc) n_runs = std::stoi(argv[++a]);
        else if (arg == "--warmup" && a + 1 < argc) n_warmup = std::stoi(argv[++a]);
        else if (arg == "--aa-weight" && a + 1 < argc) aa_weight = std::stof(argv[++a]);
        else if (arg == "--cos-shift" && a + 1 < argc) cos_shift = std::stof(argv[++a]);
        else if (arg == "--gap-open" && a + 1 < argc) gap_open = std::stof(argv[++a]);
        else if (arg == "--gap-extend" && a + 1 < argc) gap_extend = std::stof(argv[++a]);
        else if (arg == "--csls" && a + 1 < argc) csls_alpha = std::stof(argv[++a]);
        else if (arg == "--rev") doRev = true;
        else if (arg == "--comp-bias") doBias = true;
        else if (arg == "--rescore3d") do3d = true;
        else if (arg == "--rescore3d-legacy") { do3d = true; g_rescore3d_legacy = true; }
        else if (arg == "--t548-neg-3d") t548Neg3d = true;
        else if (arg == "--out" && a + 1 < argc) out_tsv_path = argv[++a];
        else if (arg == "--timing-json" && a + 1 < argc) timing_json_path = argv[++a];
        else { std::cerr << "Unknown arg: " << arg << "\n"; return 1; }
    }

    if (csls_alpha != 0.0f) {
        std::cerr << "ERROR: csls = 0.0 strictly enforced (got " << csls_alpha << ")\n";
        return 1;
    }
    if (!std::isfinite(gap_extend) || gap_extend <= 0.0f || !std::isfinite(gap_open) || gap_open < 0.0f) {
        std::cerr << "ERROR: invalid gap penalties (open=" << gap_open << ", extend=" << gap_extend << ")\n";
        return 1;
    }
    if (!std::isfinite(cos_shift)) {
        std::cerr << "ERROR: --cos-shift must be finite\n";
        return 1;
    }
    if (!std::isfinite(aa_weight) || aa_weight < 0.0f || aa_weight > 1000.0f) {
        std::cerr << "ERROR: --aa-weight must be finite and in [0, 1000] (got " << aa_weight << ")\n";
        return 1;
    }
    if (prec != "fp32" && prec != "int8") {
        std::cerr << "ERROR: --prec must be fp32 or int8\n";
        return 1;
    }
#ifndef ZEROP_WITH_TMALIGN
    if (do3d && g_rescore3d_legacy) zerop_no_tmalign();
#endif
    if (do3d && !doRev) {
        std::cerr << "--rescore3d requires --rev (score is fwd-rev)\n";
        return 1;
    }
    const bool useInt8 = (prec == "int8");
    if (useInt8) {
        double sw_scale_d = 16.0 / (double)gap_extend;
        double go_scaled = std::round((double)gap_open * sw_scale_d);
        if (!std::isfinite(go_scaled) || go_scaled < 0.0 || go_scaled > 3980.0) {
            std::cerr << "ERROR: scaled gap_open exceeds int16 Farrar range (use --prec fp32) (open="
                      << gap_open << ", extend=" << gap_extend << ")\n";
            return 1;
        }
        double max_bias = doBias ? (2.0 * (5.3 * (double)aa_weight) + 2.0) : 0.0;
        double max_cell_scaled = (1.05 * 55.0 + std::fabs((double)cos_shift)
                                + 11.0 * (double)aa_weight + max_bias) * sw_scale_d;
        if (!std::isfinite(max_cell_scaled) || max_cell_scaled > 32700.0) {
            std::cerr << "ERROR: scaled per-cell score exceeds int16 range (use --prec fp32)\n";
            return 1;
        }
    }

    // Fixed-point SW scale in int8/int16 mode: 16.0 / gap_extend (for 21.0/2.1 -> go=160, ge=16 exact;
    // 0.13125 coop units = 1/16 Foldseek half-bit resolution; auto fp32 fallback if score > 7,967 coop units)
    const float sw_scale = 16.0f / gap_extend;
    const float inv_sw_scale = 1.0f / sw_scale;
    const int16_t go_i16 = (int16_t)std::lrintf(gap_open * sw_scale);
    const int16_t ge_i16 = (int16_t)std::lrintf(gap_extend * sw_scale);
    const int nPairs4 = (D + 3) / 4;

    short subM[21][21];
    double pBack[21];
    build_stock_submat((double)aa_weight, subM, pBack);

    float b62_bias_tbl[20][21];
    for (int a = 0; a < 20; a++) {
        for (int b = 0; b < 20; b++) {
            float v = aa_weight * B62[a][b] + cos_shift;
            b62_bias_tbl[a][b] = sw_scale * v;
        }
        b62_bias_tbl[a][20] = -32000.0f;
    }

    // ---- 1. Preload gallery (timed separately from warm search) ----
    auto t_db0 = std::chrono::steady_clock::now();
    std::ifstream fc(coords_path, std::ios::binary);
    if (!fc.good()) { std::cerr << "Cannot open " << coords_path << "\n"; return 1; }
    int n_doms = 0;
    fc.read((char*)&n_doms, sizeof(int));
    std::vector<Dom> doms(n_doms);
    std::unordered_map<std::string, int> name2id;
    name2id.reserve((size_t)n_doms * 2);

    int aa_map[256], fs_map[256];
    for (int i = 0; i < 256; i++) { aa_map[i] = 19; fs_map[i] = 20; }
    for (int i = 0; i < 20; i++) aa_map[(unsigned char)B62_ORDER[i]] = i;
    for (int i = 0; i < 20; i++) fs_map[(unsigned char)FS_ORDER[i]]  = i;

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
            doms[i].ca_xyz[3*k]   = cx[k];
            doms[i].ca_xyz[3*k+1] = cy[k];
            doms[i].ca_xyz[3*k+2] = cz[k];
        }
        std::vector<char> aab(L);
        fc.read(aab.data(), L);
        doms[i].aa.resize(L);
        doms[i].fsaa.resize(L);
        for (int k = 0; k < L; k++) {
            doms[i].aa[k]   = aa_map[(unsigned char)aab[k]];
            doms[i].fsaa[k] = fs_map[(unsigned char)aab[k]];
        }
        fc.seekg(L, std::ios::cur);
        name2id[name] = i;
    }
    auto t_coords_done = std::chrono::steady_clock::now();

    std::ifstream fv(feat_path, std::ios::binary);
    if (!fv.good()) { std::cerr << "Cannot open " << feat_path << "\n"; return 1; }
    for (int i = 0; i < n_doms; i++) {
        int L = doms[i].L;
        doms[i].feat.resize((size_t)L * D);
        fv.read((char*)doms[i].feat.data(), (std::streamsize)L * D * sizeof(float));
        if (!fv) { std::cerr << "ERROR: short read on " << feat_path << "\n"; return 1; }
    }
    auto t_feat_read = std::chrono::steady_clock::now();

    // Parallel L2 normalization + comp-bias + LDDT norms + optional int8 pre-striping
    #pragma omp parallel for schedule(dynamic, 64)
    for (int i = 0; i < n_doms; i++) {
        Dom& d = doms[i];
        int L = d.L;
        for (int r = 0; r < L; r++) {
            float* row = &d.feat[(size_t)r * D];
            float nrm2 = 0.0f;
            for (int k = 0; k < D; k++) nrm2 += row[k] * row[k];
            float inv = 1.0f / std::max(std::sqrt(nrm2), 1e-8f);
            for (int k = 0; k < D; k++) row[k] *= inv;
        }
        if (doBias) {
            comp_bias_int8(d.fsaa.data(), L, subM, pBack, 1.0f, d.bias_fwd);
            if (doRev) {
                std::vector<int> revseq(L);
                for (int k = 0; k < L; k++) revseq[k] = d.fsaa[L - 1 - k];
                comp_bias_int8(revseq.data(), L, subM, pBack, 1.0f, d.bias_rev);
                d.delta_bias_i16.resize(L);
                for (int r = 0; r < L; r++) {
                    float diff = d.bias_rev[r] - d.bias_fwd[L - 1 - r];
                    d.delta_bias_i16[r] = (int16_t)std::lrintf(sw_scale * diff);
                }
            }
        }
        if (do3d) {
            d.lddt_norm.resize(L);
            const float* xyz = d.ca_xyz.data();
            for (int a = 0; a < L; a++) {
                float xa = xyz[3*a], ya = xyz[3*a+1], za = xyz[3*a+2];
                int cnt = 0;
                for (int b = 0; b < L; b++) {
                    if (a == b) continue;
                    float dx = xa - xyz[3*b], dy = ya - xyz[3*b+1], dz = za - xyz[3*b+2];
                    float d2 = dx*dx + dy*dy + dz*dz;
                    if (d2 < 225.0f && std::sqrt(d2) < 15.0f) cnt++;
                }
                d.lddt_norm[a] = cnt ? (1.0f / cnt) : std::numeric_limits<float>::infinity();
            }
            if (!g_rescore3d_legacy) d.lddt_n_lr = dom_lddt_lr_norms(d, d.lddt_norm_lr);
        }
        if (useInt8) {
            prepare_domain_int8(d, D, sw_scale);
        }
    }
    auto t_db_done = std::chrono::steady_clock::now();

    // ---- 2. Load candidate pairs ----
    std::vector<std::pair<int,int>> pairs;
    std::vector<std::string> qnames, tnames;
    std::unordered_map<int, int> unique_q;
    {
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
                unique_q[iq->second] = 1;
                if (!out_tsv_path.empty() || timing_json_path.empty()) {
                    qnames.push_back(qn);
                    tnames.push_back(tn);
                }
            }
        }
    }
    auto t_cands_done = std::chrono::steady_clock::now();

    const int N = (int)pairs.size();
    const int n_queries = (int)unique_q.size();
    std::vector<float> scores(N, 0.0f), lddts(do3d ? N : 0, 0.0f), tms(do3d ? N : 0, 0.0f);

    int maxL = 1, maxSeg = 1;
    for (auto& d : doms) {
        maxL = std::max(maxL, d.L);
        maxSeg = std::max(maxSeg, (d.L + 15) / 16);
    }

    auto execute_pass = [&]() -> double {
        auto tp0 = std::chrono::steady_clock::now();
        #pragma omp parallel
        {
            std::vector<float> u_fp32, Hprev_f, Hcur_f, Fcol_f, lddt_red;
            std::vector<unsigned char> trace_f;
            AlignedBuf u_i8_buf, hp_i16_buf, hc_i16_buf, fc_i16_buf, hb_i16_buf, tr_i16_buf;
            if (useInt8) {
                u_i8_buf.reset((size_t)maxL * maxSeg * 32);
                hp_i16_buf.reset((size_t)maxSeg * 32);
                hc_i16_buf.reset((size_t)maxSeg * 32);
                fc_i16_buf.reset((size_t)maxSeg * 32);
                if (do3d) {
                    hb_i16_buf.reset((size_t)maxSeg * 32);
                    tr_i16_buf.reset((size_t)maxL * maxSeg * 32);
                }
            }
            MiniTM* tm = do3d ? new MiniTM(maxL + 8) : nullptr;

            #pragma omp for schedule(dynamic, 64)
            for (int idx = 0; idx < N; idx++) {
                const int qid = pairs[idx].first;
                const int tid = pairs[idx].second;
                const Dom& Q = doms[qid];
                const Dom& T = doms[tid];
                const int n = Q.L, m = T.L;

                auto run_fp32_pair = [&]() {
                    u_fp32.resize((size_t)n * m);
                    for (int i = 0; i < n; i++) {
                        const float* vi = &Q.feat[(size_t)i * D];
                        const float* b62r = B62[Q.aa[i]];
                        float* urow = &u_fp32[(size_t)i * m];
                        for (int j = 0; j < m; j++) {
                            urow[j] = 55.0f * dotD_exact(vi, &T.feat[(size_t)j * D], D) + cos_shift
                                      + aa_weight * b62r[T.aa[j]];
                        }
                    }
                    const float* bfwd = doBias ? Q.bias_fwd.data() : nullptr;
                    const float* brev = (doBias && doRev) ? Q.bias_rev.data() : nullptr;
                    int bi = 0, bj = 0, rbi = 0, rbj = 0;
                    float fwd_best = gotohScoreOnlyFp32(u_fp32.data(), bfwd, false, n, m,
                                                        gap_open, gap_extend, Hprev_f, Hcur_f, Fcol_f, bi, bj);
                    float score = fwd_best;
                    if (doRev) {
                        float rev_best = gotohScoreOnlyFp32(u_fp32.data(), brev, true, n, m,
                                                            gap_open, gap_extend, Hprev_f, Hcur_f, Fcol_f, rbi, rbj);
                        score = fwd_best - rev_best;
                    }
                    if (do3d) {
                        bool need3d = t548Neg3d ? (fwd_best > 0.0f) : (score > 0.0f);
                        if (need3d && bi > 0 && bj > 0) {
                            Path path = gotohTraceBoundedFp32(u_fp32.data(), bfwd, bi, m, bi, bj,
                                                              gap_open, gap_extend, Hprev_f, Hcur_f, Fcol_f, trace_f);
                            if (!path.empty()) {
                                float lddt = aln_lddt_fast(path, Q, T, lddt_red);
                                double tmv = 0.0;
                                if ((int)path.size() >= 3) {
                                    tm->ensureQuery(qid, Q);
                                    tmv = tm->approxTM(path, T);
                                }
                                lddts[idx] = lddt;
                                tms[idx] = (float)tmv;
                                score = score * (float)std::sqrt(std::max(0.0f, lddt) * (float)std::max(0.0, tmv));
                            }
                        } else if (!t548Neg3d && score <= 0.0f) {
                            lddts[idx] = 0.0f;
                            tms[idx] = 0.0f;
                            score = 0.0f;
                        }
                    }
                    scores[idx] = score;
                };

                if (!useInt8) {
                    run_fp32_pair();
                    continue;
                }

                // AVX2 int8 64D-padded GEMM + Farrar striped AVX2 int16 Gotoh SW
                const int segLen = T.segLen;
                __m256i* u_str = (__m256i*)u_i8_buf.ptr;
                build_unary_int8_avx2(Q, T, nPairs4, b62_bias_tbl, doBias, sw_scale, u_str);

                if (!do3d) {
                    int16_t fwd_i16 = farrar_sw_score_only_avx2(
                        u_str, nullptr, false, n, segLen, go_i16, ge_i16,
                        (__m256i*)hp_i16_buf.ptr, (__m256i*)hc_i16_buf.ptr, (__m256i*)fc_i16_buf.ptr);
                    if (fwd_i16 >= SW_SAT_LIM) { run_fp32_pair(); continue; }
                    float fwd_best = (float)((int)fwd_i16 - (int)SW_ZERO) * inv_sw_scale;
                    float score = fwd_best;
                    if (doRev) {
                        const int16_t* d_bias = doBias ? Q.delta_bias_i16.data() : nullptr;
                        int16_t rev_i16 = farrar_sw_score_only_avx2(
                            u_str, d_bias, true, n, segLen, go_i16, ge_i16,
                            (__m256i*)hp_i16_buf.ptr, (__m256i*)hc_i16_buf.ptr, (__m256i*)fc_i16_buf.ptr);
                        if (rev_i16 >= SW_SAT_LIM) { run_fp32_pair(); continue; }
                        float rev_best = (float)((int)rev_i16 - (int)SW_ZERO) * inv_sw_scale;
                        score = fwd_best - rev_best;
                    }
                    scores[idx] = score;
                } else {
                    int bi = -1, bj = -1;
                    int16_t fwd_i16 = farrar_sw_trace_avx2(
                        u_str, n, m, segLen, go_i16, ge_i16,
                        (__m256i*)hp_i16_buf.ptr, (__m256i*)hc_i16_buf.ptr, (__m256i*)fc_i16_buf.ptr,
                        (__m256i*)hb_i16_buf.ptr, (__m256i*)tr_i16_buf.ptr, bi, bj);
                    if (fwd_i16 >= SW_SAT_LIM) { run_fp32_pair(); continue; }
                    const int16_t* d_bias = doBias ? Q.delta_bias_i16.data() : nullptr;
                    int16_t rev_i16 = farrar_sw_score_only_avx2(
                        u_str, d_bias, true, n, segLen, go_i16, ge_i16,
                        (__m256i*)hp_i16_buf.ptr, (__m256i*)hc_i16_buf.ptr, (__m256i*)fc_i16_buf.ptr);
                    if (rev_i16 >= SW_SAT_LIM) { run_fp32_pair(); continue; }

                    float score = (float)((int)fwd_i16 - (int)rev_i16) * inv_sw_scale;
                    bool need3d = t548Neg3d ? (fwd_i16 > SW_ZERO) : (fwd_i16 > rev_i16);
                    if (need3d && bi >= 0 && bj >= 0) {
                        Path path = decode_striped_trace((const __m256i*)tr_i16_buf.ptr, segLen, bi, bj);
                        if (!path.empty()) {
                            float lddt = aln_lddt_fast(path, Q, T, lddt_red);
                            double tmv = 0.0;
                            if ((int)path.size() >= 3) {
                                tm->ensureQuery(qid, Q);
                                tmv = tm->approxTM(path, T);
                            }
                            lddts[idx] = lddt;
                            tms[idx] = (float)tmv;
                            score = score * (float)std::sqrt(std::max(0.0f, lddt) * (float)std::max(0.0, tmv));
                        }
                    } else if (!t548Neg3d && score <= 0.0f) {
                        lddts[idx] = 0.0f;
                        tms[idx] = 0.0f;
                        score = 0.0f;
                    }
                    scores[idx] = score;
                }
            }
            delete tm;
        }
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - tp0).count();
    };

    for (int w = 0; w < n_warmup; w++) {
        (void)execute_pass();
    }
    std::vector<double> run_secs;
    for (int r = 0; r < n_runs; r++) {
        run_secs.push_back(execute_pass());
    }

    double coords_s = std::chrono::duration<double>(t_coords_done - t_db0).count();
    double feat_s   = std::chrono::duration<double>(t_feat_read - t_coords_done).count();
    double prep_s   = std::chrono::duration<double>(t_db_done - t_feat_read).count();
    double db_load_s = std::chrono::duration<double>(t_db_done - t_db0).count();
    double cands_s  = std::chrono::duration<double>(t_cands_done - t_db_done).count();
    double best_s   = *std::min_element(run_secs.begin(), run_secs.end());
    double mean_s   = 0.0;
    for (double x : run_secs) mean_s += x;
    mean_s /= (double)run_secs.size();

    std::cerr << "DB_LOAD_SECONDS:" << db_load_s
              << "\tcoords_s=" << coords_s << "\tfeat_s=" << feat_s << "\tprep_s=" << prep_s
              << "\tcands_s=" << cands_s << "\n";
    std::cerr << "TIMING_BEST:" << best_s << "\tTIMING_MEAN:" << mean_s
              << "\tqueries=" << n_queries << "\tpairs=" << N << "\tthreads=" << omp_get_max_threads() << "\n";

    if (!timing_json_path.empty()) {
        std::ofstream jf(timing_json_path);
        if (!jf) {
            std::cerr << "ERROR: cannot open timing json '" << timing_json_path << "'\n";
            return 1;
        }
        jf << std::setprecision(9)
           << "{\n"
           << "  \"prec\": \"" << prec << "\",\n"
           << "  \"threads\": " << omp_get_max_threads() << ",\n"
           << "  \"n_doms\": " << n_doms << ",\n"
           << "  \"n_queries\": " << n_queries << ",\n"
           << "  \"n_pairs\": " << N << ",\n"
           << "  \"csls\": 0.0,\n"
           << "  \"aa_weight\": " << aa_weight << ",\n"
           << "  \"rev\": " << (doRev ? "true" : "false") << ",\n"
           << "  \"comp_bias\": " << (doBias ? "true" : "false") << ",\n"
           << "  \"rescore3d\": " << (do3d ? "true" : "false") << ",\n"
           << "  \"rescore3d_mode\": \"" << (!do3d ? "none" : (g_rescore3d_legacy ? "legacy_tmalign_lddt" : "mit_tm_ms_lrlddt")) << "\",\n"
           << "  \"db_load_s\": " << db_load_s << ",\n"
           << "  \"db_load_breakdown\": {\"coords_s\": " << coords_s << ", \"feat_s\": " << feat_s << ", \"prep_s\": " << prep_s << "},\n"
           << "  \"cands_load_s\": " << cands_s << ",\n"
           << "  \"warmup_runs\": " << n_warmup << ",\n"
           << "  \"runs_seconds\": [";
        for (size_t r = 0; r < run_secs.size(); r++) jf << (r ? ", " : "") << run_secs[r];
        jf << "],\n"
           << "  \"best_s\": " << best_s << ",\n"
           << "  \"mean_s\": " << mean_s << ",\n"
           << "  \"best_ms_per_query\": " << (n_queries > 0 ? 1000.0 * best_s / n_queries : 0.0) << ",\n"
           << "  \"mean_ms_per_query\": " << (n_queries > 0 ? 1000.0 * mean_s / n_queries : 0.0) << "\n"
           << "}\n";
        jf.flush();
        if (!jf) {
            std::cerr << "ERROR: failed writing timing json '" << timing_json_path << "'\n";
            return 1;
        }
    }

    if (!out_tsv_path.empty()) {
        std::ofstream out(out_tsv_path);
        for (int idx = 0; idx < N; idx++) {
            out << qnames[idx] << "\t" << tnames[idx] << "\t" << scores[idx];
            if (do3d) out << "\t" << lddts[idx] << "\t" << tms[idx];
            out << "\n";
        }
    } else if (timing_json_path.empty()) {
        for (int idx = 0; idx < N; idx++) {
            std::cout << qnames[idx] << "\t" << tnames[idx] << "\t" << scores[idx];
            if (do3d) std::cout << "\t" << lddts[idx] << "\t" << tms[idx];
            std::cout << "\n";
        }
    }
    return 0;
}
