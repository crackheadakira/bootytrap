#pragma once

// BCPack, the DirectStorage compression of BCn texture blocks, for BC1, BC3, BC4, BC5 and BC7: the lane model of
// tools/bcpack.py (_decode_lanes_raw, as tools/bcpack_calibration/src/model.rs ports it) and its block rebuilders
// (_bc1_blocks .. _bc5_blocks, _bc7_rebuild). docs/textures.md has the bitstream. Unlike the tools' strict mode, a
// reference to a built-in history entry the tables only fitted is decoded with it, and one to an unknown entry from the
// codec's neutral endpoints: a texture with a few wrong blocks rather than none. BC7's built-in history is not public;
// the player's own calibration supplies it (Bc7History, tools/bcpack_history_bin.py), else it decodes from zero.
// No Windows dependency.

#include "bcpack_tables.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace bootytrap::bcpack {

// BC7's built-in history as tools/bcpack_tables_bptc.load_bc7 resolves the calibrated bc7.json: per entry the 24
// endpoint values (3 subsets x 2 endpoints x RGBA, 8-bit scaled) and the 32 index values (2 sets x 16 pixels).
struct Bc7History {
    std::uint8_t endpoints[256][24];
    std::uint8_t indices[256][32];
};

// BC6H's built-in history as tools/bcpack_tables_bptc.load_bc6h reads the calibrated bc6h.json: per entry the
// 3 channels x 4 endpoint values (w scaled to 16 bits, x to 10, y and z to 6) and the 16 index values (4 bits), with
// the entries' classes (0 unknown, 1 fitted, 2 last resort, 3 confirmed).
struct Bc6hHistory {
    std::uint16_t endpoints[256][3][4];
    std::uint8_t indices[256][16];
    std::uint8_t endpoint_class[256];
    std::uint8_t index_class[256];
};

struct Result {
    bool ok = false;
    std::size_t fitted = 0;   // blocks rebuilt from a provisional (fitted) built-in history entry
    std::size_t unknown = 0;  // blocks rebuilt from neutral endpoints in place of an unknown entry
    std::size_t inconsistent = 0;  // BC7 blocks failing their anchor or p-bit check, kept as rebuilt
};

namespace detail {

inline constexpr std::int64_t kRansL = 1 << 24;
inline constexpr unsigned kPrefetchBudget = 8;
inline constexpr unsigned kMaxVirtualZeros = 8;
inline constexpr int kMaxLanes = 16;

// The lane widths of a codec, and how many lanes it has (12, or 16 for BC7).
inline const std::uint8_t* lane_widths(int codec, int& lanes) {
    static constexpr std::uint8_t bc1[12] = {8, 8, 5, 6, 5, 5, 6, 5, 8, 8, 8, 8};
    static constexpr std::uint8_t bc3[12] = {4, 4, 8, 6, 6, 6, 6, 5, 6, 5, 8, 8};
    static constexpr std::uint8_t bc4[12] = {8, 8, 8, 8, 6, 6, 6, 6, 6, 6, 6, 6};
    static constexpr std::uint8_t bc5[12] = {4, 4, 8, 8, 6, 6, 6, 6, 6, 6, 6, 6};
    static constexpr std::uint8_t bc6h[16] = {4, 4, 8, 8, 8, 5, 5, 5, 6, 6, 6, 8, 8, 8, 8, 5};
    static constexpr std::uint8_t bc7[16] = {4, 4, 8, 8, 8, 8, 8, 7, 7, 5, 6, 8, 8, 8, 8, 5};
    lanes = codec == 6 || codec == 7 ? 16 : 12;
    switch (codec) {
        case 1: return bc1;
        case 3: return bc3;
        case 4: return bc4;
        case 5: return bc5;
        case 6: return bc6h;
        case 7: return bc7;
        default: return nullptr;
    }
}

inline std::size_t block_bytes(int codec) { return codec == 1 || codec == 4 ? 8 : 16; }  // BC3, BC5, BC7: 16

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
inline bool decode_lanes(const std::uint8_t* raw, std::size_t raw_size, const std::uint8_t* widths, int nl,
                         std::size_t nsym, std::vector<std::uint16_t>& out, std::size_t& used) {
    enum : std::uint8_t { kHdr0, kHdr1, kHdr2, kProc };
    constexpr int kN = kMaxLanes;
    std::uint8_t ctrl[kN] = {};
    std::size_t out_rem[kN], count[kN] = {};
    int w[kN] = {}, q[kN] = {};
    bool h3[kN] = {}, flush[kN] = {}, done[kN], full[kN] = {}, held[kN] = {}, slotfull[kN] = {}, stall[kN] = {};
    unsigned vz[kN] = {};
    std::int64_t inbuf[kN] = {}, sym[kN] = {}, in_rem[kN] = {}, p0[kN] = {}, p1[kN] = {}, slotval[kN] = {};
    const Model* m[kN] = {};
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

// BC7: `_bc7_rebuild` of tools/bcpack.py. Adapted from the BC7 port in leonida-ultimate (clquwu/leonida-ultimate,
// runtime/src/bcpack.cpp, GPL-3.0), with references before a chunk's first block taken from the calibrated history.
inline constexpr int kB7Subsets[8] = {3, 2, 3, 2, 1, 1, 1, 2};
inline constexpr int kB7Colour[8] = {4, 6, 5, 7, 5, 7, 7, 5};
inline constexpr int kB7Alpha[8] = {0, 0, 0, 0, 6, 8, 7, 5};
inline constexpr int kB7PBits[8] = {1, 2, 0, 1, 0, 0, 1, 1};  // 1: per endpoint, 2: shared per subset
inline constexpr int kB7IndexBits[8] = {3, 3, 2, 2, 3, 2, 4, 2};
inline constexpr int kB7PartitionBits[8] = {4, 6, 6, 6, 0, 0, 0, 6};
inline constexpr int kB7Lane[3][4] = {{2, 3, 4, 5}, {6, 7, 8, 9}, {10, 5, 9, -1}};

inline int inter8(int a, int b) {
    int code = 0;
    for (int k = 0; k < 4; ++k) code |= (((a >> k) & 1) << (2 * k)) | (((b >> k) & 1) << (2 * k + 1));
    return code;
}

// The even (odd = false) or odd bits of an 8-bit symbol, packed (`_DEINT`).
inline int deint(int s, bool odd) {
    const int o = odd ? 1 : 0;
    return ((s >> o) & 1) | (((s >> (2 + o)) & 1) << 1) | (((s >> (4 + o)) & 1) << 2) | (((s >> (6 + o)) & 1) << 3);
}

// A 128-bit BC7 block written from its low bit up.
struct Bits128 {
    std::uint64_t word[2] = {0, 0};
    int pos = 0;
    void put(std::uint64_t value, int bits) {
        if (bits <= 0) return;
        value &= bits >= 64 ? ~std::uint64_t{0} : ((std::uint64_t{1} << bits) - 1);
        for (int k = 0; k < bits; ++k, ++pos)
            if (pos < 128 && ((value >> k) & 1)) word[pos >> 6] |= std::uint64_t{1} << (pos & 63);
    }
};

inline int bc7_rank(int a, int b) { return a < 32 && b < 16 ? tables::kBc7RankOf[a * 16 + b] : -1; }

template <class Lane>
bool bc7_blocks(const Lane& lane, std::size_t nblocks, const Bc7History* history, std::uint8_t* out, Result& result) {
    for (std::size_t i = 0; i < nblocks; ++i) {  // _bc7_check: every block names a signature in the table
        const int rank = bc7_rank(lane(15)[2 * i], lane(15)[2 * i + 1]);
        if (rank < 0 || tables::kBc7Config[rank][0] > 7) return false;
    }
    std::vector<std::array<int, 24>> eps(nblocks);
    std::vector<std::array<int, 32>> ixs(nblocks);
    for (std::size_t i = 0; i < nblocks; ++i) {
        const std::size_t a = 2 * i, b = 2 * i + 1;
        const auto& cfg = tables::kBc7Config[bc7_rank(lane(15)[a], lane(15)[b])];
        const int mode = cfg[0], part = cfg[1], rot = cfg[2], isel = cfg[3];
        const int di = inter8(lane(1)[a], lane(1)[b]);
        const int de = (di + unzig(inter8(lane(0)[a], lane(0)[b]))) & 255;
        std::array<int, 24> rep{};
        std::array<int, 32> rix{};
        if (de && std::size_t(de) <= i) {
            rep = eps[i - de];
        } else if (de) {
            if (history) for (int k = 0; k < 24; ++k) rep[k] = history->endpoints[256 + i - de][k];
            else ++result.unknown;
        }
        if (di && std::size_t(di) <= i) {
            rix = ixs[i - di];
        } else if (di) {
            if (history) for (int k = 0; k < 32; ++k) rix[k] = history->indices[256 + i - di][k];
            else ++result.unknown;
        }

        const int ns = kB7Subsets[mode], cb = kB7Colour[mode], ab = kB7Alpha[mode], pk = kB7PBits[mode];
        int w[4] = {cb, cb, cb, ab};
        if (rot) w[rot - 1] = ab, w[3] = cb;
        int val[3][2][4] = {};
        int pb[3][2] = {};
        bool bad = false;
        std::array<int, 24> sep{};
        for (int sub = 0; sub < ns; ++sub) {
            for (int c = 0; c < 4; ++c) {
                const int ln = kB7Lane[sub][c];
                if (!w[c] || ln < 0) continue;
                const int bits = w[c] + ((pk && c == 0) ? 1 : 0), shift = 8 - bits, mask = (1 << bits) - 1;
                const int v0 = ((rep[sub * 8 + c] >> shift) + unzig(lane(ln)[a])) & mask;
                const int v1 = ((rep[sub * 8 + 4 + c] >> shift) + unzig(lane(ln)[b])) & mask;
                val[sub][0][c] = v0;
                val[sub][1][c] = v1;
                sep[sub * 8 + c] = v0 << shift;
                sep[sub * 8 + 4 + c] = v1 << shift;
            }
            if (pk == 1) {
                pb[sub][0] = val[sub][0][0] & 1;
                pb[sub][1] = val[sub][1][0] & 1;
            } else if (pk == 2) {
                pb[sub][0] = pb[sub][1] = val[sub][0][0] & 1;
                if ((val[sub][1][0] & 1) != pb[sub][0]) bad = true;
            }
        }
        for (int sub = ns; sub < 3; ++sub)
            for (int k = 0; k < 8; ++k) sep[sub * 8 + k] = sep[k];
        eps[i] = sep;

        const int b1 = kB7IndexBits[mode], b1_shift = 4 - b1, b1_mask = (1 << b1) - 1;
        const bool two = mode == 4 || mode == 5;
        int s1[16] = {}, s2[16] = {};
        std::array<int, 32> six{};
        static constexpr int rows1[4] = {11, 12, 13, 14}, rows2[4] = {6, 7, 8, 10};
        for (int y = 0; y < 4; ++y) {
            const bool first_odd = y < 3;  // the last row's pairs are the other way round
            const int sa = lane(rows1[y])[a], sb = lane(rows1[y])[b];
            const int d1[4] = {deint(sa, first_odd), deint(sa, !first_odd), deint(sb, first_odd), deint(sb, !first_odd)};
            for (int x = 0; x < 4; ++x) {
                const int p = y * 4 + x;
                s1[p] = ((rix[p] >> b1_shift) + unzig(d1[x])) & b1_mask;
                six[p] = s1[p] << b1_shift;
            }
            if (!two) continue;
            const int ta = lane(rows2[y])[a], tb = lane(rows2[y])[b];
            const int d2[4] = {deint(ta, first_odd), deint(ta, !first_odd), deint(tb, first_odd), deint(tb, !first_odd)};
            for (int x = 0; x < 4; ++x) {
                const int p = y * 4 + x;
                s2[p] = ((rix[16 + p] >> 2) + unzig(d2[x])) & 3;
                six[16 + p] = s2[p] << 2;
            }
        }
        ixs[i] = six;

        std::uint8_t* to = out + 16 * i;
        std::memset(to, 0, 16);
        bool empty_endpoints = true, empty_indices = true;
        for (int v : sep) empty_endpoints = empty_endpoints && v == 0;
        for (int v : s1) empty_indices = empty_indices && v == 0;
        if (mode == 0 && part == 0 && empty_endpoints && empty_indices) {
            if (bad) ++result.inconsistent;
            continue;  // the reserved all-zero block
        }
        int anchors[3] = {0, 0, 0};
        if (ns == 2) {
            anchors[1] = tables::kBc7Anchor2[part];
        } else if (ns == 3) {
            anchors[1] = tables::kBc7Anchor3a[part];
            anchors[2] = tables::kBc7Anchor3b[part];
        }
        const auto subset_of = [&](int p) -> int {
            if (ns == 2) return (tables::kBc7Partition2[part] >> p) & 1;
            if (ns == 3) return int((tables::kBc7Partition3[part] >> (2 * p)) & 3);
            return 0;
        };
        const int* pri = s1;
        const int* sec = nullptr;
        int ib = b1, ib2 = 0;
        if (mode == 4) pri = s2, ib = 2, sec = s1, ib2 = 3;
        else if (mode == 5) pri = s1, ib = 2, sec = s2, ib2 = 2;

        Bits128 block;
        block.put(std::uint64_t{1} << mode, mode + 1);
        if (kB7PartitionBits[mode]) block.put(std::uint64_t(part), kB7PartitionBits[mode]);
        if (two) block.put(std::uint64_t(rot), 2);
        if (mode == 4) block.put(std::uint64_t(isel), 1);
        for (int c = 0; c < 3; ++c) {
            const int tc = (rot && c == rot - 1) ? 3 : c;
            const bool drop = pk && tc == 0;
            for (int sub = 0; sub < ns; ++sub)
                for (int e = 0; e < 2; ++e) block.put(std::uint64_t(drop ? val[sub][e][tc] >> 1 : val[sub][e][tc]), cb);
        }
        if (ab) {
            const int tc = rot ? rot - 1 : 3;
            const bool drop = pk && tc == 0;
            for (int sub = 0; sub < ns; ++sub)
                for (int e = 0; e < 2; ++e) block.put(std::uint64_t(drop ? val[sub][e][tc] >> 1 : val[sub][e][tc]), ab);
        }
        if (pk == 1) {
            for (int sub = 0; sub < ns; ++sub) block.put(std::uint64_t(pb[sub][0]), 1), block.put(std::uint64_t(pb[sub][1]), 1);
        } else if (pk == 2) {
            for (int sub = 0; sub < ns; ++sub) block.put(std::uint64_t(pb[sub][0]), 1);
        }
        for (int p = 0; p < 16; ++p) {
            const int pv = pri[p];
            if (p == anchors[subset_of(p)]) {
                if (pv >> (ib - 1)) bad = true;
                block.put(std::uint64_t(pv), ib - 1);
            } else {
                block.put(std::uint64_t(pv), ib);
            }
        }
        if (sec)
            for (int p = 0; p < 16; ++p) {
                const int sv = sec[p];
                if (p == 0) {
                    if (sv >> (ib2 - 1)) bad = true;
                    block.put(std::uint64_t(sv), ib2 - 1);
                } else {
                    block.put(std::uint64_t(sv), ib2);
                }
            }
        if (block.pos != 128) return false;
        for (int k = 0; k < 2; ++k)
            for (int byte = 0; byte < 8; ++byte) to[8 * k + byte] = std::uint8_t(block.word[k] >> (8 * byte));
        if (bad) ++result.inconsistent;
    }
    return true;
}

// BC6H (tools/bcpack.py _bc6h_blocks): the BCPack lanes give each block's mode, partition and deltas against an earlier
// block's (or a built-in history entry's) endpoints and indices; the block is written in the D3D11 BC6H bit layout.
inline constexpr int kBc6hCode[15] = {0, 0x00, 0x01, 0x02, 0x06, 0x0A, 0x0E, 0x12, 0x16, 0x1A, 0x1E, 0x03, 0x07, 0x0B, 0x0F};

struct Bc6hInfo {
    int transformed, base, delta[3], regions;
};

inline const Bc6hInfo* bc6h_info(int code) {
    static const Bc6hInfo info[] = {
        {1, 10, {5, 5, 5}, 2}, {1, 7, {6, 6, 6}, 2},    {1, 11, {5, 4, 4}, 2}, {1, 11, {4, 5, 4}, 2},
        {1, 11, {4, 4, 5}, 2}, {1, 9, {5, 5, 5}, 2},    {1, 8, {6, 5, 5}, 2},  {1, 8, {5, 6, 5}, 2},
        {1, 8, {5, 5, 6}, 2},  {0, 6, {6, 6, 6}, 2},    {0, 10, {10, 10, 10}, 1}, {1, 11, {9, 9, 9}, 1},
        {1, 12, {8, 8, 8}, 1}, {1, 16, {4, 4, 4}, 1},
    };
    static constexpr int codes[14] = {0x00, 0x01, 0x02, 0x06, 0x0A, 0x0E, 0x12, 0x16, 0x1A, 0x1E, 0x03, 0x07, 0x0B, 0x0F};
    for (int k = 0; k < 14; ++k)
        if (codes[k] == code) return &info[k];
    return nullptr;
}

inline const char* bc6h_layout(int code) {
    switch (code) {
    case 0x00: return "gy4 by4 bz4 rw10 gw10 bw10 rx5 gz4 gy4_ gx5 bz0 gz4_ bx5 bz1 by4_ ry5 bz2 rz5 bz3 d";
    case 0x01: return "gy5 gz4 gz5 rw7 bz0 bz1 by4 gw7 by5 bz2 gy4 bw7 bz3 bz5 bz4 rx6 gy4_ gx6 gz4_ bx6 by4_ ry6 rz6 d";
    case 0x02: return "rw10 gw10 bw10 rx5 rw:10 gy4_ gx4 gw:10 bz0 gz4_ bx4 bw:10 bz1 by4_ ry5 bz2 rz5 bz3 d";
    case 0x06: return "rw10 gw10 bw10 rx4 rw:10 gz4 gy4_ gx5 gw:10 gz4_ bx4 bw:10 bz1 by4_ ry4 bz0 bz2 rz4 gy4 bz3 d";
    case 0x0A: return "rw10 gw10 bw10 rx4 rw:10 by4 gy4_ gx4 gw:10 bz0 gz4_ bx5 bw:10 by4_ ry4 bz1 bz2 rz4 bz4 bz3 d";
    case 0x0E: return "rw9 by4 gw9 gy4 bw9 bz4 rx5 gz4 gy4_ gx5 bz0 gz4_ bx5 bz1 by4_ ry5 bz2 rz5 bz3 d";
    case 0x12: return "rw8 gz4 by4 gw8 bz2 gy4 bw8 bz3 bz4 rx6 gy4_ gx5 bz0 gz4_ bx5 bz1 by4_ ry6 rz6 d";
    case 0x16: return "rw8 bz0 by4 gw8 gy5 gy4 bw8 gz5 bz4 rx5 gz4 gy4_ gx6 gz4_ bx5 bz1 by4_ ry5 bz2 rz5 bz3 d";
    case 0x1A: return "rw8 bz1 by4 gw8 by5 gy4 bw8 bz5 bz4 rx5 gz4 gy4_ gx5 bz0 gz4_ bx6 by4_ ry5 bz2 rz5 bz3 d";
    case 0x1E: return "rw6 gz4 bz0 bz1 by4 gw6 gy5 by5 bz2 gy4 bw6 gz5 bz3 bz5 bz4 rx6 gy4_ gx6 gz4_ bx6 by4_ ry6 rz6 d";
    case 0x03: return "rw10 gw10 bw10 rx10 gx10 bx10";
    case 0x07: return "rw10 gw10 bw10 rx9 rw:10 gx9 gw:10 bx9 bw:10";
    case 0x0B: return "rw10 gw10 bw10 rx8 rw:11-10 gx8 gw:11-10 bx8 bw:11-10";
    case 0x0F: return "rw10 gw10 bw10 rx4 rw:15-10 gx4 gw:15-10 bx4 bw:15-10";
    default: return nullptr;
    }
}

// One header bit: field (channel, endpoint value w/x/y/z) bit `bit` at block bit `pos`; channel -1 is the partition.
struct Bc6hPlanBit {
    std::int8_t channel, slot, bit;
    std::uint8_t pos;
};

struct Bc6hPlan {
    std::vector<Bc6hPlanBit> bits;
    int header = 0;
};

// `_bc6h_plan`: the layout string read into its bits, once per mode code.
inline const Bc6hPlan& bc6h_plan(int code) {
    static const auto plans = [] {
        std::array<Bc6hPlan, 32> all{};
        for (int c = 0; c < 32; ++c) {
            const char* layout = bc6h_layout(c);
            if (!layout) continue;
            Bc6hPlan& plan = all[c];
            int pos = c < 2 ? 2 : 5;
            const std::string text = layout;
            std::size_t at = 0;
            while (at < text.size()) {
                std::size_t end = text.find(' ', at);
                if (end == std::string::npos) end = text.size();
                const std::string token = text.substr(at, end - at);
                at = end + 1;
                if (token == "d") {
                    for (int b = 0; b < 5; ++b) plan.bits.push_back({-1, -1, std::int8_t(b), std::uint8_t(pos + b)});
                    pos += 5;
                    continue;
                }
                const int channel = token[0] == 'r' ? 0 : token[0] == 'g' ? 1 : 2;
                const int slot = token[1] == 'w' ? 0 : token[1] == 'x' ? 1 : token[1] == 'y' ? 2 : 3;
                if (const std::size_t colon = token.find(':'); colon != std::string::npos) {
                    const std::string span = token.substr(colon + 1);
                    const std::size_t dash = span.find('-');
                    const int hi = std::stoi(span.substr(0, dash));
                    const int lo = dash == std::string::npos ? hi : std::stoi(span.substr(dash + 1));
                    for (int b = hi; b >= lo; --b)
                        plan.bits.push_back({std::int8_t(channel), std::int8_t(slot), std::int8_t(b), std::uint8_t(pos++)});
                } else if (token.back() == '_') {
                    const int n = std::stoi(token.substr(2, token.size() - 3));
                    for (int b = 0; b < n; ++b)
                        plan.bits.push_back({std::int8_t(channel), std::int8_t(slot), std::int8_t(b), std::uint8_t(pos + b)});
                    pos += n;
                } else {
                    const int n = std::stoi(token.substr(2));
                    if (slot <= 1 || (channel == 0 && slot >= 2)) {
                        for (int b = 0; b < n; ++b)
                            plan.bits.push_back({std::int8_t(channel), std::int8_t(slot), std::int8_t(b), std::uint8_t(pos + b)});
                        pos += n;
                    } else {
                        plan.bits.push_back({std::int8_t(channel), std::int8_t(slot), std::int8_t(n), std::uint8_t(pos++)});
                    }
                }
            }
            plan.header = pos;
        }
        return all;
    }();
    return plans[code & 31];
}

inline int inter_n(int a, int b, int n) {
    int d = 0;
    for (int k = 0; k < n; ++k) d |= (((a >> k) & 1) << (2 * k)) | (((b >> k) & 1) << (2 * k + 1));
    return d;
}

// BCPack's base endpoint w in the D3D11 bit order (`_bc6h_stream_w`).
inline int bc6h_stream_w(int mode, int w) {
    if (mode == 13) return (w & 0x3FF) | (((w >> 10) & 1) << 11) | (((w >> 11) & 1) << 10);
    if (mode == 14) {
        int out = w & 0x3FF;
        for (int b = 10; b < 16; ++b) out |= ((w >> b) & 1) << (25 - b);
        return out;
    }
    return w;
}

template <class Lane>
bool bc6h_blocks(const Lane& lane, std::size_t nblocks, const Bc6hHistory* history, std::uint8_t* out, Result& result) {
    struct Endpoints {
        int v[3][4];
    };
    std::vector<Endpoints> st_e(nblocks);
    std::vector<std::array<int, 16>> st_i(nblocks);
    std::vector<int> eroot(nblocks, -1), iroot(nblocks, -1);
    static constexpr Endpoints kNoneE{{{0x8000, 0x200, 0x20, 0x20}, {0x8000, 0x200, 0x20, 0x20}, {0x8000, 0x200, 0x20, 0x20}}};
    for (std::size_t i = 0; i < nblocks; ++i) {
        const std::size_t a = 2 * i, b = 2 * i + 1;
        const int m_sym = lane(15)[a];
        if (m_sym > 13) return false;
        const int mode = m_sym + 1;
        const int code = kBc6hCode[mode];
        const Bc6hInfo& info = *bc6h_info(code);
        const int part = lane(15)[b] < 31 ? lane(15)[b] : 31;
        const int di = inter8(lane(1)[a], lane(1)[b]);
        const int de = (di + unzig(inter8(lane(0)[a], lane(0)[b]))) & 255;

        Endpoints eref = kNoneE;
        if (de != 0) {
            if (std::size_t(de) <= i) {
                eref = st_e[i - de];
                eroot[i] = eroot[i - de];
            } else {
                const int entry = int(256 + i - de);
                eroot[i] = entry;
                for (int c = 0; c < 3; ++c)
                    for (int q = 0; q < 4; ++q) eref.v[c][q] = history ? history->endpoints[entry][c][q] : 0;
                const int cls = history ? history->endpoint_class[entry] : 0;
                if (cls == 0) ++result.unknown;
                else if (cls != 3) ++result.fitted;
            }
        }
        std::array<int, 16> iref{};
        iref.fill(8);
        if (di != 0) {
            if (std::size_t(di) <= i) {
                iref = st_i[i - di];
                iroot[i] = iroot[i - di];
            } else {
                const int entry = int(256 + i - di);
                iroot[i] = entry;
                for (int p = 0; p < 16; ++p) iref[p] = history ? history->indices[entry][p] : 0;
                const int cls = history ? history->index_class[entry] : 0;
                if (cls == 0) ++result.unknown;
                else if (cls != 3) ++result.fitted;
            }
        }

        const int base = info.base;
        const int mw = (1 << base) - 1, w_shift = 16 - base;
        int field[3][4] = {};
        Endpoints& st = st_e[i];
        for (int c = 0; c < 3; ++c) {
            const int dc = info.delta[c];
            const int md = (1 << dc) - 1;
            const int sh = dc < 6 ? 6 - dc : 0;
            const int dz0 = unzig(inter_n(lane(2 + c)[a], lane(2 + c)[b], 8));
            const int dz1 = unzig(inter_n(lane(5 + c)[a], lane(5 + c)[b], 5));
            const int dz2 = unzig(lane(8 + c)[a]);
            const int dz3 = unzig(lane(8 + c)[b]);
            const int w = ((eref.v[c][0] >> w_shift) + dz0) & mw;
            const int x = ((eref.v[c][1] >> (10 - dc)) + dz1) & md;
            const int y = ((eref.v[c][2] >> sh) + dz2) & md;
            const int z = ((eref.v[c][3] >> sh) + dz3) & md;
            const int x10 = x << (10 - dc);
            if (info.regions == 2) {
                st.v[c][0] = w << w_shift, st.v[c][1] = x10, st.v[c][2] = y << sh, st.v[c][3] = z << sh;
                field[c][0] = bc6h_stream_w(mode, w), field[c][1] = x, field[c][2] = y, field[c][3] = z;
            } else {
                const int v = (w & md) ^ (info.transformed ? (1 << (dc - 1)) : 0);
                const int low_y = dc >= 6 ? (v >> (dc - 6)) : (v << sh);
                st.v[c][0] = w << w_shift, st.v[c][1] = x10, st.v[c][2] = low_y, st.v[c][3] = x10 >> 4;
                field[c][0] = bc6h_stream_w(mode, w), field[c][1] = x, field[c][2] = 0, field[c][3] = 0;
            }
        }

        const int ibits = info.regions == 2 ? 3 : 4;
        const int imask = (1 << ibits) - 1, ishift = 4 - ibits;
        int ix[16];
        for (int yy = 0; yy < 4; ++yy) {
            const int sa = lane(11 + yy)[a], sb = lane(11 + yy)[b];
            int d[4];
            if (yy < 3) d[0] = deint(sa, true), d[1] = deint(sa, false), d[2] = deint(sb, true), d[3] = deint(sb, false);
            else d[0] = deint(sa, false), d[1] = deint(sa, true), d[2] = deint(sb, false), d[3] = deint(sb, true);
            for (int off = 0; off < 4; ++off) {
                const int p = yy * 4 + off;
                ix[p] = ((iref[p] >> ishift) + unzig(d[off])) & imask;
                st_i[i][p] = ix[p] << ishift;
            }
        }
        const int second = info.regions == 2 ? tables::kBc7Anchor2[part] : -1;
        if ((ix[0] & (info.regions == 2 ? 4 : 8)) || (info.regions == 2 && (ix[second] & 4))) ++result.inconsistent;

        const Bc6hPlan& plan = bc6h_plan(code);
        std::uint64_t word[2] = {std::uint64_t(code), 0};
        const auto set = [&](int pos) {
            if (pos < 128) word[pos >> 6] |= std::uint64_t{1} << (pos & 63);
        };
        for (const Bc6hPlanBit& bit : plan.bits) {
            const int value = bit.channel < 0 ? part : field[bit.channel][bit.slot];
            if ((value >> bit.bit) & 1) set(bit.pos);
        }
        int at = plan.header;
        for (int p = 0; p < 16; ++p) {
            const int nb = (p == 0 || p == second) ? ibits - 1 : ibits;
            for (int k = 0; k < nb; ++k)
                if ((ix[p] >> k) & 1) set(at + k);
            at += nb;
        }
        std::memcpy(out + 16 * i, word, 16);
    }
    return true;
}

}  // namespace detail

// Decodes one BCPack chunk of `codec` (DSTORAGE_BCPACK_MODE: 1 BC1, 3 BC3, 4 BC4, 5 BC5, 6 BC6H, 7 BC7) into `out_size` bytes
// of BCn blocks. `bc7_history`: BC7's calibrated built-in history, or null.
inline Result decode(const std::uint8_t* raw, std::size_t raw_size, int codec, std::uint8_t* out, std::size_t out_size,
                     const Bc7History* bc7_history = nullptr, const Bc6hHistory* bc6h_history = nullptr) {
    using namespace detail;
    Result result;
    int nl = 0;
    const std::uint8_t* widths = lane_widths(codec, nl);
    if (!widths || out_size % block_bytes(codec)) return result;
    const std::size_t nsym = out_size / 8;
    std::vector<std::uint16_t> lanes;
    std::size_t used = 0;
    if (!decode_lanes(raw, raw_size, widths, nl, nsym, lanes, used)) return result;
    for (std::size_t k = used; k < raw_size; ++k)
        if (raw[k]) return result;  // non-zero data after the last lane finished
    const auto lane = [&](int n) { return lanes.data() + std::size_t(n) * nsym; };
    const std::size_t nblocks = out_size / block_bytes(codec);
    if (codec == 7) {
        result.ok = bc7_blocks(lane, nblocks, bc7_history, out, result);
        return result;
    }
    if (codec == 6) {
        result.ok = bc6h_blocks(lane, nblocks, bc6h_history, out, result);
        return result;
    }
    for (std::size_t k = 0; k < nsym; ++k)
        if (lane(1)[k]) return result;  // lane 1 is always zero in BC1 to BC5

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

}  // namespace bootytrap::bcpack
