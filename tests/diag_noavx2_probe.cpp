#include <cstdint>
#include "zerop_diag_cpu.h"
// Compile-only check that the diag scorer builds without AVX2 (scalar popcount fallback).
static_assert(!zerop_diag_cpu::avx2_compiled, "AVX2 path must be off");
namespace zerop_diag_cpu {
template int64_t score<256, true>(const Query&, const DiagIndexTarget&, const uint8_t*, const Options&, std::vector<int64_t>&);
template int64_t score<256, false>(const Query&, const DiagIndexTarget&, const uint8_t*, const Options&, std::vector<int64_t>&);
template int64_t score<512, true>(const Query&, const DiagIndexTarget&, const uint8_t*, const Options&, std::vector<int64_t>&);
template int64_t score<512, false>(const Query&, const DiagIndexTarget&, const uint8_t*, const Options&, std::vector<int64_t>&);
template void null_histograms<256, true>(const Query&, int, const uint8_t* const*, const uint8_t* const*, bool, uint64_t*);
template void null_histograms<512, false>(const Query&, int, const uint8_t* const*, const uint8_t* const*, bool, uint64_t*);
}
int main() {
    zerop_diag_cpu::Options o;
    bool threw = false;
    o.popcount = 2;
    try { (void)zerop_diag_cpu::use_avx2(o); } catch (const std::exception&) { threw = true; }
    o.popcount = 0;
    return (!zerop_diag_cpu::use_avx2(o) && threw) ? 0 : 1;
}
