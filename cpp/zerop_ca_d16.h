#pragma once

#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

static constexpr uint32_t CA_D16_FLAG_META_CRC32 = 1u;

struct CaD16Header {
    char     magic[8];     // "0PCAD16\0"
    uint32_t version;      // 1: coordinates; 2: coordinates followed by segment break bits
    uint32_t n_doms;
    uint64_t total_res;
    double   scale;        // e.g. 1000.0 (0.001 A grid)
    uint64_t n_jumps;      // count of CaD16Jump entries sorted by global_res_idx
    uint32_t flags;        // bit 0: reserved[0] holds IEEE CRC32 of .meta DomRec table
    uint32_t pad;          // 0
    uint64_t reserved[2];  // reserved[0] = doms_crc32 when (flags & CA_D16_FLAG_META_CRC32)
};
static_assert(sizeof(CaD16Header) == 64, "CaD16Header must be 64 bytes");

struct CaD16Jump {
    uint64_t global_res_idx;
    float    x;
    float    y;
    float    z;
    uint32_t pad;
};
static_assert(sizeof(CaD16Jump) == 24, "CaD16Jump must be 24 bytes");

struct CaD16View {
    bool             active = false;
    double           scale = 1000.0;
    uint64_t         n_jumps = 0;
    size_t           anchors_off = 0;
    size_t           deltas_off = 0;
    size_t           jumps_off = 0;
    size_t           segment_off = 0;
    const float*     anchors = nullptr;   // [n_doms * 3]
    const int16_t*   deltas = nullptr;    // [total_res * 3], per-domain SoA
    const uint8_t*   segment_breaks = nullptr;
    const CaD16Jump* jumps = nullptr;     // [n_jumps], sorted by global_res_idx, 8-byte aligned
};

inline bool ca_d16_checked_mul(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline bool ca_d16_checked_add(size_t a, size_t b, size_t& out) {
    if (b > std::numeric_limits<size_t>::max() - a) return false;
    out = a + b;
    return true;
}

inline bool ca_d16_align8(size_t x, size_t& out) {
    if (x > std::numeric_limits<size_t>::max() - 7u) return false;
    out = (x + 7u) & ~size_t(7u);
    return true;
}

inline uint32_t ca_d16_crc32(const void* data, size_t nbytes) {
    static const std::array<uint32_t, 256> table = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; i++) {
            uint32_t v = i;
            for (int b = 0; b < 8; b++) v = (v >> 1) ^ ((v & 1u) ? 0xedb88320u : 0u);
            t[i] = v;
        }
        return t;
    }();
    const uint8_t* p = (const uint8_t*)data;
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < nbytes; i++) {
        crc = (crc >> 8) ^ table[(crc ^ p[i]) & 0xFFu];
    }
    return crc ^ 0xFFFFFFFFu;
}

inline bool ca_d16_bits_eq(float a, float b) {
    uint32_t ua = 0, ub = 0;
    std::memcpy(&ua, &a, 4);
    std::memcpy(&ub, &b, 4);
    return ua == ub;
}

inline bool ca_d16_quant(float f, double scale, int64_t& out) {
    if (!std::isfinite(f)) return false;
    double s = (double)f * scale;
    if (!std::isfinite(s) || std::abs(s) >= 4e18) return false;
    const int prev_round = std::fegetround();
    if (prev_round != FE_TONEAREST) std::fesetround(FE_TONEAREST);
    double r = std::nearbyint(s);
    if (prev_round != FE_TONEAREST) std::fesetround(prev_round);
    if (!std::isfinite(r) || std::abs(r) >= 4e18) return false;
    out = (int64_t)r;
    return true;
}

inline bool ca_d16_has_magic(const uint8_t* data, size_t size) {
    return size >= sizeof(CaD16Header) && std::memcmp(data, "0PCAD16\0", 8) == 0;
}

inline bool ca_d16_open_view(
    const uint8_t* data,
    size_t size,
    uint32_t expected_n_doms,
    uint64_t expected_total_res,
    uint32_t expected_doms_crc32,
    const std::string& path_label,
    CaD16View& view
) {
    view = CaD16View{};
    if (!ca_d16_has_magic(data, size)) {
        std::cerr << "ERROR: missing 0PCAD16 magic in " << path_label << "\n";
        return false;
    }
    CaD16Header hdr{};
    std::memcpy(&hdr, data, sizeof(hdr));
    if (hdr.version != 1 && hdr.version != 2) {
        std::cerr << "ERROR: unsupported .ca_d16 version " << hdr.version << " in " << path_label << "\n";
        return false;
    }
    if (hdr.n_doms != expected_n_doms || hdr.total_res != expected_total_res) {
        std::cerr << "ERROR: .ca_d16 header counts (" << hdr.n_doms << ", " << hdr.total_res
                  << ") do not match .meta (" << expected_n_doms << ", " << expected_total_res
                  << ") in " << path_label << "\n";
        return false;
    }
    if (!(hdr.scale > 0.0) || !std::isfinite(hdr.scale)) {
        std::cerr << "ERROR: invalid scale in " << path_label << "\n";
        return false;
    }
    if ((hdr.flags & CA_D16_FLAG_META_CRC32) != 0 && hdr.reserved[0] != (uint64_t)expected_doms_crc32) {
        std::cerr << "ERROR: .ca_d16 DomRec CRC32 mismatch (stale or wrong .meta) in " << path_label << "\n";
        return false;
    }

    size_t anchors_bytes = 0, deltas_bytes = 0, jumps_bytes = 0;
    size_t off1 = 0, off2_raw = 0, off2 = 0, total_need = 0;
    if (!ca_d16_checked_mul((size_t)hdr.n_doms, 3u * sizeof(float), anchors_bytes) ||
        !ca_d16_checked_mul((size_t)hdr.total_res, 3u * sizeof(int16_t), deltas_bytes) ||
        !ca_d16_checked_mul((size_t)hdr.n_jumps, sizeof(CaD16Jump), jumps_bytes) ||
        !ca_d16_checked_add(sizeof(CaD16Header), anchors_bytes, off1) ||
        !ca_d16_checked_add(off1, deltas_bytes, off2_raw) ||
        !ca_d16_align8(off2_raw, off2) ||
        !ca_d16_checked_add(off2, jumps_bytes, total_need)) {
        std::cerr << "ERROR: .ca_d16 size overflow in " << path_label << "\n";
        return false;
    }
    const size_t segment_off = total_need;
    if (hdr.version == 2) {
        const size_t bytes = hdr.total_res / 8 + (hdr.total_res % 8 != 0);
        if (!ca_d16_checked_add(total_need, bytes, total_need)) return false;
    }
    if (size < total_need) {
        std::cerr << "ERROR: truncated .ca_d16 file " << path_label
                  << " (got " << size << ", need " << total_need << ")\n";
        return false;
    }

    const CaD16Jump* jumps_ptr = (const CaD16Jump*)(data + off2);
    for (uint64_t j = 0; j < hdr.n_jumps; j++) {
        CaD16Jump jtmp{};
        std::memcpy(&jtmp, data + off2 + (size_t)j * sizeof(CaD16Jump), sizeof(CaD16Jump));
        if (jtmp.global_res_idx >= expected_total_res) {
            std::cerr << "ERROR: corrupt jump index table in " << path_label << "\n";
            return false;
        }
        if (j > 0) {
            CaD16Jump jprev{};
            std::memcpy(&jprev, data + off2 + (size_t)(j - 1) * sizeof(CaD16Jump), sizeof(CaD16Jump));
            if (jtmp.global_res_idx <= jprev.global_res_idx) {
                std::cerr << "ERROR: non-monotonic jump index table in " << path_label << "\n";
                return false;
            }
        }
    }

    view.active      = true;
    view.scale       = hdr.scale;
    view.n_jumps     = hdr.n_jumps;
    view.anchors_off = sizeof(CaD16Header);
    view.deltas_off  = off1;
    view.jumps_off   = off2;
    if (hdr.version == 2) {
        view.segment_off = segment_off;
        view.segment_breaks = data + segment_off;
    }
    view.anchors     = (const float*)(data + view.anchors_off);
    view.deltas      = (const int16_t*)(data + view.deltas_off);
    view.jumps       = jumps_ptr;
    return true;
}

inline void ca_d16_decode_segments(const CaD16View& view, uint64_t offset, uint32_t length, int32_t* out) {
    int32_t segment = 1;
    for (uint32_t i = 0; i < length; ++i) {
        const uint64_t row = offset + i;
        if (i) segment += (view.segment_breaks[row / 8] >> (row % 8)) & 1u;
        out[i] = segment;
    }
}

inline const CaD16Jump* ca_d16_find_jump(const CaD16View& view, uint64_t gidx) {
    if (!view.n_jumps) return nullptr;
    const CaD16Jump* lo = view.jumps;
    const CaD16Jump* hi = view.jumps + view.n_jumps;
    const CaD16Jump* it = std::lower_bound(
        lo, hi, gidx, [](const CaD16Jump& j, uint64_t key) { return j.global_res_idx < key; });
    if (it != hi && it->global_res_idx == gidx) return it;
    return nullptr;
}

inline void ca_d16_encode_domain(
    const float* ca_soa,
    uint64_t res_off,
    uint32_t L,
    double scale,
    float* out_anchor,
    int16_t* out_deltas,
    std::vector<CaD16Jump>& out_jumps
) {
    if (L == 0) {
        out_anchor[0] = 0.0f;
        out_anchor[1] = 0.0f;
        out_anchor[2] = 0.0f;
        return;
    }
    const float* cx = ca_soa;
    const float* cy = ca_soa + L;
    const float* cz = cy + L;
    out_anchor[0] = cx[0];
    out_anchor[1] = cy[0];
    out_anchor[2] = cz[0];

    int16_t* dx = out_deltas;
    int16_t* dy = out_deltas + L;
    int16_t* dz = dy + L;
    dx[0] = 0;
    dy[0] = 0;
    dz[0] = 0;

    int64_t cur_x = 0, cur_y = 0, cur_z = 0;
    if (!ca_d16_quant(cx[0], scale, cur_x)) cur_x = 0;
    if (!ca_d16_quant(cy[0], scale, cur_y)) cur_y = 0;
    if (!ca_d16_quant(cz[0], scale, cur_z)) cur_z = 0;

    constexpr int16_t kJumpSentinel = std::numeric_limits<int16_t>::min();
    constexpr int64_t kMaxDelta = 32767;

    for (uint32_t i = 1; i < L; i++) {
        const float fx = cx[i], fy = cy[i], fz = cz[i];
        int64_t qx = 0, qy = 0, qz = 0;
        bool ok = ca_d16_quant(fx, scale, qx) && ca_d16_quant(fy, scale, qy) && ca_d16_quant(fz, scale, qz);
        int64_t dqx = 0, dqy = 0, dqz = 0;
        if (ok) {
            dqx = qx - cur_x;
            dqy = qy - cur_y;
            dqz = qz - cur_z;
            ok = (dqx >= -kMaxDelta && dqx <= kMaxDelta &&
                  dqy >= -kMaxDelta && dqy <= kMaxDelta &&
                  dqz >= -kMaxDelta && dqz <= kMaxDelta &&
                  ca_d16_bits_eq((float)((double)qx / scale), fx) &&
                  ca_d16_bits_eq((float)((double)qy / scale), fy) &&
                  ca_d16_bits_eq((float)((double)qz / scale), fz));
        }
        if (ok) {
            dx[i] = (int16_t)dqx;
            dy[i] = (int16_t)dqy;
            dz[i] = (int16_t)dqz;
            cur_x = qx;
            cur_y = qy;
            cur_z = qz;
        } else {
            dx[i] = kJumpSentinel;
            dy[i] = kJumpSentinel;
            dz[i] = kJumpSentinel;
            out_jumps.push_back(CaD16Jump{res_off + (uint64_t)i, fx, fy, fz, 0u});
            if (!ca_d16_quant(fx, scale, cur_x)) cur_x = 0;
            if (!ca_d16_quant(fy, scale, cur_y)) cur_y = 0;
            if (!ca_d16_quant(fz, scale, cur_z)) cur_z = 0;
        }
    }
}

inline bool ca_d16_decode_split(
    const CaD16View& view,
    uint32_t dom_id,
    uint64_t res_off,
    uint32_t L,
    float* ox,
    float* oy,
    float* oz
) {
    if (L == 0) return true;
    const float* anc = view.anchors + (size_t)dom_id * 3u;
    const float ax = anc[0], ay = anc[1], az = anc[2];
    ox[0] = ax;
    oy[0] = ay;
    oz[0] = az;
    const double scale = view.scale;
    int64_t qx = 0, qy = 0, qz = 0;
    if (!ca_d16_quant(ax, scale, qx)) qx = 0;
    if (!ca_d16_quant(ay, scale, qy)) qy = 0;
    if (!ca_d16_quant(az, scale, qz)) qz = 0;

    const int16_t* dx = view.deltas + (size_t)res_off * 3u;
    const int16_t* dy = dx + (size_t)L;
    const int16_t* dz = dy + (size_t)L;
    constexpr int16_t kJumpSentinel = std::numeric_limits<int16_t>::min();

    for (uint32_t i = 1; i < L; i++) {
        const int16_t vx = dx[i], vy = dy[i], vz = dz[i];
        if (vx == kJumpSentinel || vy == kJumpSentinel || vz == kJumpSentinel) {
            const CaD16Jump* jp = ca_d16_find_jump(view, res_off + (uint64_t)i);
            if (!jp) {
                std::cerr << "ERROR: missing 0PCAD16 jump entry for global_res_idx="
                          << (res_off + (uint64_t)i) << "\n";
                return false;
            }
            ox[i] = jp->x;
            oy[i] = jp->y;
            oz[i] = jp->z;
            if (!ca_d16_quant(jp->x, scale, qx)) qx = 0;
            if (!ca_d16_quant(jp->y, scale, qy)) qy = 0;
            if (!ca_d16_quant(jp->z, scale, qz)) qz = 0;
            continue;
        }
        qx += (int64_t)vx;
        qy += (int64_t)vy;
        qz += (int64_t)vz;
        ox[i] = (float)((double)qx / scale);
        oy[i] = (float)((double)qy / scale);
        oz[i] = (float)((double)qz / scale);
    }
    return true;
}

inline bool ca_d16_decode_soa(
    const CaD16View& view,
    uint32_t dom_id,
    uint64_t res_off,
    uint32_t L,
    float* out_soa
) {
    return ca_d16_decode_split(view, dom_id, res_off, L, out_soa, out_soa + L, out_soa + (size_t)2u * L);
}
