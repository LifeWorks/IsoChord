// Copyright (c) 2026 0p contributors. MIT License.
#pragma once

#include <cmath>

#ifdef __CUDACC__
#define ZEROP_TM_HOST_DEVICE __host__ __device__
#else
#define ZEROP_TM_HOST_DEVICE
#endif

namespace zerop {
namespace tm_detail {

ZEROP_TM_HOST_DEVICE inline float span_d0(int span) {
    if (span <= 21) return 0.5f;
    const double d0 = 1.24 * ::cbrt(static_cast<double>(span) - 15.0) - 1.8;
    return static_cast<float>(d0 > 0.5 ? d0 : 0.5);
}

// Full path first, then floor(K/2) and floor(K/4) windows in ascending
// start order. A width repeated by the 8-pair floor contributes no new seeds.
struct SeedWindows {
    int begin = 0;
    int width;
    const int pairs;
    int divisor = 1;
    int emitted = 1;

    ZEROP_TM_HOST_DEVICE explicit SeedWindows(int k) : width(k), pairs(k) {}

    ZEROP_TM_HOST_DEVICE bool next() {
        if (emitted == 11) return false;
        begin += width / 2;
        if (divisor == 1 || begin > pairs - width) {
            const int previous_width = width;
            do {
                divisor *= 2;
                if (divisor > 4) return false;
                width = pairs / divisor;
                if (width < 8) width = 8;
            } while (width >= previous_width);
            begin = 0;
        }
        ++emitted;
        return true;
    }
};

}  // namespace tm_detail
}  // namespace zerop

#undef ZEROP_TM_HOST_DEVICE
