#pragma once

// BCPack, the DirectStorage compression of BCn texture blocks, for BC1, BC3, BC4 and BC5: the lane model of
// tools/bcpack.py (_decode_lanes_raw, as tools/bcpack_calibration/src/model.rs ports it) and its block rebuilders
// (_bc1_blocks .. _bc5_blocks). docs/textures.md has the bitstream. Unlike the tools' strict mode, a reference to a
// built-in history entry the tables only fitted is decoded with it, and one to an unknown entry from the codec's neutral
// endpoints: a texture with a few wrong blocks rather than none. No Windows dependency.

#include "bcpack_tables.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace leonida::bcpack {

struct Result {
    bool ok = false;
    std::size_t fitted = 0;   // blocks rebuilt from a provisional (fitted) built-in history entry
    std::size_t unknown = 0;  // blocks rebuilt from neutral endpoints in place of an unknown entry
};

namespace detail {

inline constexpr std::int64_t kRansL = 1 << 24;
inline constexpr unsigned kPrefetchBudget = 8;
inline constexpr unsigned kMaxVirtualZeros = 8;
inline constexpr int kLanes = 12;

inline const std::uint8_t* lane_widths(int codec) {
    static constexpr std::uint8_t bc1[kLanes] = {8, 8, 5, 6, 5, 5, 6, 5, 8, 8, 8, 8};
    static constexpr std::uint8_t bc3[kLanes] = {4, 4, 8, 6, 6, 6, 6, 5, 6, 5, 8, 8};
    static constexpr std::uint8_t bc4[kLanes] = {8, 8, 8, 8, 6, 6, 6, 6, 6, 6, 6, 6};
    static constexpr std::uint8_t bc5[kLanes] = {4, 4, 8, 8, 6, 6, 6, 6, 6, 6, 6, 6};
    switch (codec) {
        case 1: return bc1;
        case 3: return bc3;
        case 4: return bc4;
        case 5: return bc5;
        default: return nullptr;
    }
}

inline std::size_t block_bytes(int codec) { return codec == 1 || codec == 4 ? 8 : 16; }

// One (width, q) probability model: band frequencies and their running base.
struct Model {
    int w = 0;
    std::int64_t freq[tables::kMaxWidth + 1] = {};
    std::int64_t base[tables::kMaxWidth + 1] = {};

    bool make(int width, int q) {
        const std::int32_t* row = tables::kProb[width * 16 + q];
        if (row[0] < 0) return false;
        w = width;
        std::int64_t acc = 0;
        for (int p = 0; p <= w; ++p) {
            freq[p] = row[p];
            base[p] = acc;
            acc += freq[p] * (p == 0 ? 1 : std::int64_t{1} << (p - 1));
        }
        return acc == 65536;
    }

    bool lookup(std::int64_t cf, std::int64_t& s) const {
        int p = w;
        while (p > 0 && cf < base[p]) --p;
        if (p == 0) return s = 0, true;
        if (freq[p] == 0) return false;
        const std::int64_t d = cf - base[p];
        s = (std::int64_t{1} << (p - 1)) + (d >= 0 ? d / freq[p] : -((-d + freq[p] - 1) / freq[p]));
        return true;
    }

    std::int64_t advance(std::int64_t s, std::int64_t x) const {
        int p = 0;
        while (p < 63 && (s >> p) != 0) ++p;  // bit length
        std::int64_t f = freq[p];
        std::int64_t c = base[p] + f * (s - (p == 0 ? 0 : std::int64_t{1} << (p - 1)));
        if (c == 0) f -= 1, c = 1;
        return f * (x >> 16) + (x & 0xFFFF) - c;
    }
};

inline const Model* model(int w, int q) {
    static const auto models = [] {
        std::vector<Model> all((tables::kMaxWidth + 1) * 16);
        std::vector<bool> have(all.size());
        for (int w = 0; w <= tables::kMaxWidth; ++w)
            for (int q = 0; q < 16; ++q) have[w * 16 + q] = all[w * 16 + q].make(w, q);
        return std::make_pair(all, have);
    }();
    if (w < 0 || w > tables::kMaxWidth || q < 0 || q > 15 || !models.second[w * 16 + q]) return nullptr;
    return &models.first[w * 16 + q];
}

// The lane array: `nsym` symbols per lane (lane-major into `out`), and the bytes it read. False where the Python model
// raises.
inline bool decode_lanes(const std::uint8_t* raw, std::size_t raw_size, const std::uint8_t* widths, std::size_t nsym,
                         std::vector<std::uint16_t>& out, std::size_t& used) {
    enum : std::uint8_t { kHdr0, kHdr1, kHdr2, kProc };
    constexpr int nl = kLanes;
    std::uint8_t ctrl[nl] = {};
    std::size_t out_rem[nl], count[nl] = {};
    int w[nl] = {}, q[nl] = {};
    bool h3[nl] = {}, flush[nl] = {}, done[nl], full[nl] = {}, held[nl] = {}, slotfull[nl] = {}, stall[nl] = {};
    unsigned vz[nl] = {};
    std::int64_t inbuf[nl] = {}, sym[nl] = {}, in_rem[nl] = {}, p0[nl] = {}, p1[nl] = {}, slotval[nl] = {};
    const Model* m[nl] = {};
    for (int i = 0; i < nl; ++i) out_rem[i] = nsym, done[i] = nsym == 0;
    out.assign(nsym * nl, 0);
    std::size_t pos = 0;
    unsigned idle = 0;
    for (;;) {
        bool finished = true;
        for (int i = 0; i < nl; ++i) finished = finished && done[i] && !slotfull[i];
        if (finished) {
            for (int i = 0; i < nl; ++i)
                if (count[i] != nsym) return false;
            used = pos;
            return true;
        }
        std::size_t total_before = 0;
        for (int i = 0; i < nl; ++i) total_before += count[i];
        const std::size_t pos_before = pos;
        bool moved = false;

        unsigned left = kPrefetchBudget;
        for (int i = 0; i < nl; ++i) {
            if (done[i] || (held[i] && slotfull[i])) {
                stall[i] = true;
                continue;
            }
            stall[i] = false;
            if (ctrl[i] == kProc) p0[i] = held[i] ? m[i]->advance(sym[i], p1[i]) : p1[i];
            if (!full[i] && (ctrl[i] != kProc || in_rem[i] > 0)) {
                if (left == 0) {
                    stall[i] = true;
                    continue;
                }
                if (pos >= raw_size) return false;
                inbuf[i] = raw[pos++];
                full[i] = true;
                --left;
            }
            if (held[i]) {
                slotfull[i] = true;
                slotval[i] = sym[i];
                held[i] = false;
                moved = true;
            }
        }

        for (int i = 0; i < nl; ++i) {
            if (done[i] || stall[i]) continue;
            switch (ctrl[i]) {
                case kHdr0: {
                    if (!full[i]) continue;
                    const std::int64_t h = inbuf[i];
                    q[i] = int(h & 15);
                    flush[i] = (h >> 4) & 1;
                    h3[i] = (h >> 5) & 1;
                    const std::int64_t wi = std::int64_t(widths[i]) - (h >> 6);
                    w[i] = wi >= 1 && wi <= tables::kMaxWidth ? int(wi) : -1;
                    full[i] = false;
                    ctrl[i] = kHdr1;
                    vz[i] = 0;
                    moved = true;
                    break;
                }
                case kHdr1: {
                    if (!full[i]) continue;
                    full[i] = false;
                    if (w[i] < 0 || !(m[i] = model(w[i], q[i]))) return false;
                    if (h3[i]) {
                        in_rem[i] = inbuf[i];
                        ctrl[i] = kHdr2;
                    } else {
                        in_rem[i] = inbuf[i] + 1;
                        ctrl[i] = kProc;
                    }
                    moved = true;
                    break;
                }
                case kHdr2: {
                    if (!full[i]) continue;
                    in_rem[i] = ((inbuf[i] << 8) | (in_rem[i] & 0xFF)) + 257;
                    ctrl[i] = kProc;
                    full[i] = false;
                    moved = true;
                    break;
                }
                default: {
                    std::int64_t st = p0[i];
                    if (st < 0) return false;
                    if (st < kRansL) {
                        if (in_rem[i] > 0) {
                            if (full[i]) {
                                st = (st << 8) | inbuf[i];
                                --in_rem[i];
                                full[i] = false;
                                if (in_rem[i] == 0 && flush[i])
                                    while (st < kRansL && st != 0 && vz[i] < kMaxVirtualZeros) st <<= 8, ++vz[i];
                            }
                        } else if (flush[i]) {
                            if (st == 0 || vz[i] >= kMaxVirtualZeros) return false;
                            while (st < kRansL && st != 0 && vz[i] < kMaxVirtualZeros) st <<= 8, ++vz[i];
                        } else {
                            p1[i] = st;
                            if (out_rem[i] > 0) ctrl[i] = kHdr0;
                            else done[i] = true;
                            moved = true;
                            continue;
                        }
                    }
                    const bool nxt = st > kRansL && out_rem[i] > 0;
                    if (nxt) {
                        std::int64_t s = 0;
                        if (!m[i]->lookup(st & 0xFFFF, s)) return false;
                        sym[i] = s;
                        --out_rem[i];
                        if ((s >> w[i]) != 0) return false;
                    }
                    if (nxt != held[i] || p1[i] != st) moved = true;
                    held[i] = nxt;
                    p1[i] = st;
                    if (in_rem[i] == 0) {
                        if (flush[i]) {
                            if (st == kRansL) {
                                if (out_rem[i] > 0) {
                                    ctrl[i] = kHdr0;
                                    p0[i] = p1[i] = 0;
                                } else {
                                    done[i] = true;
                                }
                                moved = true;
                            } else if (st > kRansL && !nxt) {
                                return false;
                            }
                        } else if (out_rem[i] == 0 && !nxt) {
                            done[i] = true;
                            moved = true;
                        }
                    } else if (st == kRansL || (out_rem[i] == 0 && !nxt && st > kRansL)) {
                        return false;
                    }
                }
            }
        }

        bool ready = true, anyfull = false;
        for (int i = 0; i < nl; ++i) {
            if (slotfull[i]) anyfull = true;
            else if (!(done[i] && !held[i])) {
                ready = false;
                break;
            }
        }
        if (ready && anyfull)
            for (int i = 0; i < nl; ++i)
                if (slotfull[i]) {
                    if (count[i] >= nsym) return false;
                    out[std::size_t(i) * nsym + count[i]++] = std::uint16_t(slotval[i]);
                    slotfull[i] = false;
                }
        for (int i = 0; i < nl; ++i)
            if (done[i] && held[i] && !slotfull[i]) {
                slotfull[i] = true;
                slotval[i] = sym[i];
                held[i] = false;
                moved = true;
            }
        std::size_t total_after = 0;
        for (int i = 0; i < nl; ++i) total_after += count[i];
        if (pos != pos_before || total_after != total_before || moved) idle = 0;
        else if (++idle > (1u << 16)) return false;
    }
}

inline int unzig(int v) { return (v & 1) ? -((v + 1) >> 1) : (v >> 1); }

// The block distance of lane 0: one 8-bit symbol (BC1, BC4) or two interleaved 4-bit ones (BC3, BC5).
inline int distance8(int v) { return (v & 1) ? 256 - ((v + 1) >> 1) : (v >> 1); }
inline int distance_pair(int a, int b) {
    int d = 0;
    for (int k = 0; k < 4; ++k) d |= (((a >> k) & 1) << (2 * k)) | (((b >> k) & 1) << (2 * k + 1));
    return unzig(d) & 255;
}

inline void put_u16(std::uint8_t* at, unsigned v) {
    at[0] = std::uint8_t(v);
    at[1] = std::uint8_t(v >> 8);
}

// Twelve 3-bit index pairs of one row set into six bytes, as the Python rebuilders build `bits`.
inline void put_index_rows(std::uint8_t* at, const std::uint8_t (*pairs)[2], const std::uint16_t* const rows[4][2],
                           std::size_t ia, std::size_t ib) {
    std::uint64_t bits = 0;
    for (int r = 0; r < 4; ++r) {
        const std::uint8_t* left = pairs[rows[r][0][ia] & 63];
        const std::uint8_t* right = pairs[rows[r][1][ib] & 63];
        bits |= std::uint64_t(left[0] | (left[1] << 3) | (right[0] << 6) | (right[1] << 9)) << (12 * r);
    }
    for (int k = 0; k < 6; ++k) at[k] = std::uint8_t(bits >> (8 * k));
}

// The base endpoints block `i` takes `d` blocks back: an earlier block's, or the built-in entry 256 + i - d.
template <int N>
bool history_base(const std::vector<std::array<int, N>>& hist, const tables::HistoryEntry<N> (&builtin)[256],
                  std::size_t i, int d, const int (&neutral)[N], std::array<int, N>& base, Result& result) {
    if (d == 0) {
        for (int k = 0; k < N; ++k) base[k] = neutral[k];
    } else if (std::size_t(d) <= i) {
        base = hist[i - d];
    } else {
        const auto& e = builtin[256 + std::ptrdiff_t(i) - d];
        if (e.state == 0) {
            for (int k = 0; k < N; ++k) base[k] = neutral[k];
            ++result.unknown;
            return false;
        }
        for (int k = 0; k < N; ++k) base[k] = e.values[k];
        if (e.state == 1) ++result.fitted;
    }
    return true;
}

}  // namespace detail

// Decodes one BCPack chunk of `codec` (DSTORAGE_BCPACK_MODE: 1 BC1, 3 BC3, 4 BC4, 5 BC5) into `out_size` bytes of
// BCn blocks.
inline Result decode(const std::uint8_t* raw, std::size_t raw_size, int codec, std::uint8_t* out, std::size_t out_size) {
    using namespace detail;
    Result result;
    const std::uint8_t* widths = lane_widths(codec);
    if (!widths || out_size % block_bytes(codec)) return result;
    const std::size_t nsym = out_size / 8;
    std::vector<std::uint16_t> lanes;
    std::size_t used = 0;
    if (!decode_lanes(raw, raw_size, widths, nsym, lanes, used)) return result;
    for (std::size_t k = used; k < raw_size; ++k)
        if (raw[k]) return result;  // non-zero data after the last lane finished
    const auto lane = [&](int n) { return lanes.data() + std::size_t(n) * nsym; };
    for (std::size_t k = 0; k < nsym; ++k)
        if (lane(1)[k]) return result;  // lane 1 is always zero in these codecs
    const std::size_t nblocks = out_size / block_bytes(codec);

    if (codec == 1) {
        static constexpr int kNeutral[6] = {0, 0, 0, 0, 0, 0};
        static constexpr int kMods[6] = {32, 64, 32, 32, 64, 32};
        std::vector<std::array<int, 6>> hist(nblocks);
        for (std::size_t i = 0; i < nblocks; ++i) {
            std::array<int, 6> base{};
            history_base<6>(hist, tables::kBc1History, i, distance8(lane(0)[i]), kNeutral, base, result);
            std::array<int, 6> e{};
            for (int k = 0; k < 6; ++k) e[k] = ((base[k] + unzig(lane(2 + k)[i])) % kMods[k] + kMods[k]) % kMods[k];
            hist[i] = e;
            std::uint8_t* at = out + i * 8;
            put_u16(at, unsigned((e[0] << 11) | (e[1] << 5) | e[2]));
            put_u16(at + 2, unsigned((e[3] << 11) | (e[4] << 5) | e[5]));
            const std::uint8_t a = tables::kBc1Quadrant[lane(8)[i] & 255], b = tables::kBc1Quadrant[lane(9)[i] & 255];
            const std::uint8_t c = tables::kBc1Quadrant[lane(10)[i] & 255], d = tables::kBc1Quadrant[lane(11)[i] & 255];
            at[4] = std::uint8_t((a & 15) | ((b & 15) << 4));
            at[5] = std::uint8_t((a >> 4) | ((b >> 4) << 4));
            at[6] = std::uint8_t((c & 15) | ((d & 15) << 4));
            at[7] = std::uint8_t((c >> 4) | ((d >> 4) << 4));
        }
    } else if (codec == 4) {
        static constexpr int kNeutral[2] = {128, 128};
        std::vector<std::array<int, 2>> hist(nblocks);
        for (std::size_t i = 0; i < nblocks; ++i) {
            std::array<int, 2> base{};
            history_base<2>(hist, tables::kBc4History, i, distance8(lane(0)[i]), kNeutral, base, result);
            const std::array<int, 2> e = {(base[0] + unzig(lane(2)[i])) & 255, (base[1] + unzig(lane(3)[i])) & 255};
            hist[i] = e;
            std::uint8_t* at = out + i * 8;
            at[0] = std::uint8_t(e[0]);
            at[1] = std::uint8_t(e[1]);
            const std::uint16_t* rows[4][2];
            for (int r = 0; r < 4; ++r) rows[r][0] = lane(4 + 2 * r), rows[r][1] = lane(5 + 2 * r);
            put_index_rows(at + 2, tables::kBc4Pair, rows, i, i);
        }
    } else if (codec == 3) {
        static constexpr int kNeutral[8] = {128, 128, 0, 0, 0, 0, 0, 0};
        static constexpr int kMods[8] = {256, 256, 32, 64, 32, 32, 64, 32};
        std::vector<std::array<int, 8>> hist(nblocks);
        for (std::size_t i = 0; i < nblocks; ++i) {
            const std::size_t a = 2 * i, b = 2 * i + 1;
            std::array<int, 8> base{};
            history_base<8>(hist, tables::kBc3History, i, distance_pair(lane(0)[a], lane(0)[b]), kNeutral, base,
                            result);
            const int dz[8] = {lane(2)[a], lane(2)[b], lane(7)[a], lane(8)[a], lane(9)[a], lane(7)[b], lane(8)[b],
                               lane(9)[b]};
            std::array<int, 8> e{};
            for (int k = 0; k < 8; ++k) e[k] = ((base[k] + unzig(dz[k])) % kMods[k] + kMods[k]) % kMods[k];
            hist[i] = e;
            std::uint8_t* at = out + i * 16;
            at[0] = std::uint8_t(e[0]);
            at[1] = std::uint8_t(e[1]);
            const std::uint16_t* rows[4][2];
            for (int r = 0; r < 4; ++r) rows[r][0] = rows[r][1] = lane(3 + r);
            put_index_rows(at + 2, tables::kBc3AlphaPair, rows, a, b);
            put_u16(at + 8, unsigned((e[2] << 11) | (e[3] << 5) | e[4]));
            put_u16(at + 10, unsigned((e[5] << 11) | (e[6] << 5) | e[7]));
            const std::uint8_t qa = tables::kBc3ColourQuadrant[lane(10)[a] & 255];
            const std::uint8_t qb = tables::kBc3ColourQuadrant[lane(10)[b] & 255];
            const std::uint8_t qc = tables::kBc3ColourQuadrant[lane(11)[a] & 255];
            const std::uint8_t qd = tables::kBc3ColourQuadrant[lane(11)[b] & 255];
            at[12] = std::uint8_t((qa & 15) | ((qb & 15) << 4));
            at[13] = std::uint8_t((qa >> 4) | ((qb >> 4) << 4));
            at[14] = std::uint8_t((qc & 15) | ((qd & 15) << 4));
            at[15] = std::uint8_t((qc >> 4) | ((qd >> 4) << 4));
        }
    } else {  // 5
        static constexpr int kNeutral[4] = {128, 128, 128, 128};
        std::vector<std::array<int, 4>> hist(nblocks);
        for (std::size_t i = 0; i < nblocks; ++i) {
            const std::size_t a = 2 * i, b = 2 * i + 1;
            std::array<int, 4> base{};
            history_base<4>(hist, tables::kBc5History, i, distance_pair(lane(0)[a], lane(0)[b]), kNeutral, base,
                            result);
            const std::array<int, 4> e = {(base[0] + unzig(lane(2)[a])) & 255, (base[1] + unzig(lane(2)[b])) & 255,
                                          (base[2] + unzig(lane(3)[a])) & 255, (base[3] + unzig(lane(3)[b])) & 255};
            hist[i] = e;
            std::uint8_t* at = out + i * 16;
            for (int ch = 0; ch < 2; ++ch) {
                at[8 * ch] = std::uint8_t(e[2 * ch]);
                at[8 * ch + 1] = std::uint8_t(e[2 * ch + 1]);
                const std::uint16_t* rows[4][2];
                for (int r = 0; r < 4; ++r) rows[r][0] = rows[r][1] = lane(4 + 4 * ch + r);
                put_index_rows(at + 8 * ch + 2, tables::kBc5Pair, rows, a, b);
            }
        }
    }
    result.ok = true;
    return result;
}

}  // namespace leonida::bcpack
