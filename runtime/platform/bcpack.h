#pragma once

// BCPack, the DirectStorage compression of BCn block streams (BC1, BC3, BC4, BC5, BC6H, BC7), decoded as the console's
// hardware unpacks it. Ported from VIctory (github.com/Marvisak/VIctory, crates/victory-formats/src/bcpack.rs, GPL-3.0)
// at 63bcca4, with its table file: bcpack-tables.bin is VIctory's, unchanged, the format's constant tables (entropy
// models, index rank tables, BC7 control codes, per-format dictionaries). They are part of the format, not our work,
// and the repository's licence does not cover them.
//
// A packed stream has no header. It is 12 or 16 interleaved rANS lanes; each lane is a run of fragments (header byte,
// length, payload) coded with one of 128 static models, and a fixed schedule decides which lane takes the next input
// byte. The lanes' symbols form one record per block: two back references (to one of the last 256 blocks, or to a
// per-format dictionary that stands in for blocks -1 to -255) and the residuals of the endpoints and indices against
// them. No Windows dependency.

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <vector>

#include <immintrin.h>

namespace bootytrap::bcpack {

struct Result {
    bool ok = false;
};

namespace detail {

inline constexpr std::size_t kModels = 128, kBuckets = 9, kHistory = 256, kDictionary = 255;
inline constexpr std::uint32_t kLow = 1u << 24;  // rANS: decode while the state is above this, read while below
inline constexpr unsigned kRoundBytes = 8;       // input bytes per schedule round
inline constexpr std::size_t kTablesSize =
    kModels * kBuckets * 2 + 256 + 64 + 256 + 64 + 64 + 512 * 2 +
    kDictionary * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

inline constexpr unsigned char kTableBytes[] = {
#embed "bcpack-tables.bin"
};
static_assert(sizeof(kTableBytes) == kTablesSize);

// Endpoints and indices of BC1, BC3, BC4 and BC5: small unsigned values, summed per element modulo its width.
struct Plain {
    std::uint8_t ep[8]{};
    std::uint8_t ix[32]{};
};
struct Bc6Ep {
    std::uint16_t e[4][3]{};  // endpoint 0 R G B, then endpoints 1-3, left-aligned and biased
};
struct Bc6Ix {
    std::uint8_t mode = 0;
    std::int16_t ix[16]{};
};
struct Bc7Ep {
    std::uint16_t ctrl = 0;
    std::uint16_t rows[3][8]{};  // per subset: R0 R1 G0 G1 B0 B1 A0 A1, left-aligned
};
struct Bc7Ix {
    std::uint8_t bits[2]{};
    std::int16_t ix[2][16]{};
};

struct Tables {
    std::uint32_t freq[kModels][kBuckets]{};
    // Each bucket's first slot; 65536 past the model's last, and one more at the end
    std::uint32_t start[kModels][kBuckets + 1]{};
    // Each 256-slot page is either a single bucket or indexes a split page.
    std::uint16_t bucket_page[kModels][256]{};
    std::array<std::array<std::uint8_t, 256>, kModels * (kBuckets - 1)> split_pages{};
    // ceil(2^32 / freq): exact division for the offsets inside a bucket
    std::uint64_t recip[kModels][kBuckets]{};
    std::uint8_t rank1[256]{}, rank3a[64]{}, rank3c[256]{}, rank4[64]{}, rank5[64]{};
    std::uint16_t ctrl7[512]{};
    std::vector<Plain> bc1, bc3, bc4, bc5;
    std::vector<std::pair<Bc6Ep, Bc6Ix>> bc6;
    std::vector<std::pair<Bc7Ep, Bc7Ix>> bc7;
    bool ok = false;
};

inline const Tables& tables() {
    static const Tables* t = [] {
        auto* t = new Tables;
        const unsigned char* p = kTableBytes;
        const auto u8 = [&] { return *p++; };
        const auto u16 = [&] {
            const std::uint16_t v = std::uint16_t(p[0] | (p[1] << 8));
            p += 2;
            return v;
        };
        std::size_t split_count = 0;
        for (std::size_t m = 0; m < kModels; ++m) {
            for (auto& f : t->freq[m]) f = u16();
            // Model 16 g + shape has g + 2 buckets; bucket b > 0 holds 2^(b-1) symbols
            const std::size_t used = m / 16 + 2;
            std::uint32_t at = 0;
            for (std::size_t b = 0; b < used; ++b) {
                if (t->freq[m][b] == 0) return t;
                t->start[m][b] = at;
                t->recip[m][b] = ((std::uint64_t{1} << 32) + t->freq[m][b] - 1) / t->freq[m][b];
                at += t->freq[m][b] << (b ? b - 1 : 0);
            }
            if (at != (1u << 16)) return t;
            for (std::size_t b = used; b <= kBuckets; ++b) t->start[m][b] = 1u << 16;
            std::size_t bucket = 0;
            for (std::uint32_t page = 0; page < 256; ++page) {
                const std::uint32_t base = page << 8;
                while (t->start[m][bucket + 1] <= base) ++bucket;
                if (t->start[m][bucket + 1] > base + 255) {
                    t->bucket_page[m][page] = std::uint16_t(bucket);
                    continue;
                }
                t->bucket_page[m][page] = std::uint16_t(kBuckets + split_count);
                auto& split = t->split_pages[split_count++];
                for (std::uint32_t i = 0; i < 256; ++i) {
                    while (t->start[m][bucket + 1] <= base + i) ++bucket;
                    split[i] = std::uint8_t(bucket);
                }
            }
        }
        std::memcpy(t->rank1, p, 256), p += 256;
        std::memcpy(t->rank3a, p, 64), p += 64;
        std::memcpy(t->rank3c, p, 256), p += 256;
        std::memcpy(t->rank4, p, 64), p += 64;
        std::memcpy(t->rank5, p, 64), p += 64;
        for (auto& c : t->ctrl7) c = u16();
        const auto plain = [&](std::vector<Plain>& out, int ep, int ix) {
            out.resize(kDictionary);
            for (Plain& v : out) {
                for (int k = 0; k < ep; ++k) v.ep[k] = u8();
                for (int k = 0; k < ix; ++k) v.ix[k] = u8();
            }
        };
        plain(t->bc1, 6, 16);
        plain(t->bc3, 8, 32);
        plain(t->bc4, 2, 16);
        plain(t->bc5, 4, 32);
        t->bc6.resize(kDictionary);
        for (auto& [ep, ix] : t->bc6) {
            u8();  // the endpoint entry's mode byte plays no part in decoding
            for (auto& row : ep.e)
                for (auto& v : row) v = u16();
            ix.mode = u8();
            for (auto& v : ix.ix) v = std::int16_t(u16());
        }
        t->bc7.resize(kDictionary);
        for (auto& [ep, ix] : t->bc7) {
            ep.ctrl = u16();
            for (auto& row : ep.rows)
                for (auto& v : row) v = u16();
            ix.bits[0] = u8();
            ix.bits[1] = u8();
            for (auto& set : ix.ix)
                for (auto& v : set) v = std::int16_t(u16());
        }
        t->ok = p == kTableBytes + kTablesSize;
        return t;
    }();
    return *t;
}

// ---- Lanes ----

// Each 8-bit lane mask as 8 dwords of all ones or zeros
struct LaneMasks {
    alignas(32) std::uint32_t m[256][8];
};
inline const LaneMasks& lane_masks() {
    static const LaneMasks t = [] {
        LaneMasks r{};
        for (int b = 0; b < 256; ++b)
            for (int j = 0; j < 8; ++j) r.m[b][j] = (b >> j & 1) ? 0xffffffffu : 0u;
        return r;
    }();
    return t;
}

// `per` symbols per block on every lane into `records` (one record of `nl * per` symbols per block), the input taken
// in the schedule's order: each round the lanes step in order and take at most 8 bytes between them.
//
// A round at a time for all lanes, in AVX2 (two vectors of 8 lanes) with the lane state held in registers. Within a
// round only the input bytes couple the lanes: each lane steps on its own state, and its done and stall tests read
// only its own bit. So the round's flow is lane masks: the lanes wanting a byte take consecutive bytes in lane order,
// at most 8, and past that they stall (not when the input ran out). Header and fragment-end steps are rare and scalar.
template <int nl, std::size_t per>
inline bool lanes(const Tables& t, const std::uint8_t* widths, std::size_t blocks,
                  const std::uint8_t* __restrict src, std::size_t size, std::uint8_t* __restrict records) {
    constexpr int H = nl > 8 ? 2 : 1;
    // Each lane's model as its buckets, set by the lane's fragment header: bsf[k][lane] = (start << 16 | frequency)
    // ^ 2^31, compared and selected in one: the start is past the slot exactly when bsf exceeds (slot << 16 | 0xfffe)
    // ^ 2^31, as frequencies stay below 0xff01 (bucket 0 alone holds >= 256 slots). Unused: all ones, past every
    // slot. Bucket 0: start 1, frequency f0 - 1. The quotient inside a bucket is a float division, exact for every
    // offset and frequency of the tables (checked over all of them offline).
    alignas(32) std::uint32_t bsf[9][16];
    alignas(32) std::uint32_t tmp_left[16], tmp_latch[16];
    std::uint8_t phase[16] = {}, width[16] = {};
    bool long_length[16] = {};
    for (int j = 0; j < nl; ++j) width[j] = widths[j];
    for (int k = 0; k < 9; ++k)
        for (int j = 0; j < 16; ++j) bsf[k][j] = 0xffffffffu ^ 0x80000000u;
    const auto set_model = [&](int j, unsigned m) {
        bsf[0][j] = ((1u << 16) | (t.freq[m][0] - 1)) ^ 0x80000000u;
        for (int k = 1; k < 9; ++k) {
            const bool used = t.start[m][k] < (1u << 16);
            bsf[k][j] = (used ? (t.start[m][k] << 16) | t.freq[m][k] : 0xffffffffu) ^ 0x80000000u;
        }
    };
    const LaneMasks& lm = lane_masks();
    const auto mv = [&](std::uint32_t bits, int h) {
        return _mm256_load_si256(reinterpret_cast<const __m256i*>(lm.m[(bits >> (h * 8)) & 0xff]));
    };
    const auto mm = [](__m256i v) { return unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(v))); };
    __m256i X[2], LF[2], LT[2], SYM[2];
    alignas(32) std::uint32_t col[2][16] = {};  // the column (pair) being assembled; touched once per recording round
    for (int h = 0; h < 2; ++h) X[h] = LF[h] = LT[h] = SYM[h] = _mm256_setzero_si256();
    const auto COLV = [&](int c, int h) { return reinterpret_cast<__m256i*>(col[c] + h * 8); };
    const std::uint32_t full = (1u << nl) - 1;
    std::uint32_t S = 0, O = 0, D = 0, L = 0, N = full, P = 0, R = 0;
    const std::size_t stride = std::size_t(nl) * per, total = blocks * per;
    std::size_t pos = 0, at = 0, read = 0;
    int idle = 0;
    const __m256i low = _mm256_set1_epi32(kLow), ffff = _mm256_set1_epi32(0xffff), zero = _mm256_setzero_si256();
    const __m256i one = _mm256_set1_epi32(1);
    const __m256i fffe = _mm256_set1_epi32(0xfffe);
    const __m256i flip = _mm256_set1_epi32(std::int32_t(0x80000000u)), lowflip = _mm256_set1_epi32(std::int32_t(kLow ^ 0x80000000u));
    while (pos < total) {
        const std::uint32_t skip = S & O & D;
        const std::uint32_t stepping = ~S & full;
        const std::uint32_t pay = stepping & P;
        const std::uint32_t hdr = stepping & ~P & L;
        if (hdr) {
            for (int h = 0; h < H; ++h) {
                _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_left + h * 8), LF[h]);
                _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_latch + h * 8), LT[h]);
            }
            for (std::uint32_t m = hdr; m; m &= m - 1) {
                const int j = std::countr_zero(m);
                const std::uint32_t bit = 1u << j;
                const std::uint8_t b = std::uint8_t(tmp_latch[j]);
                L &= ~bit;
                N |= bit;
                if (phase[j] == 0) {
                    set_model(j, unsigned((width[j] - (b >> 6)) * 16 + (b & 15)));
                    R = (b & 0x10) ? R | bit : R & ~bit;
                    long_length[j] = (b & 0x20) != 0;
                    tmp_left[j] = 0;
                    phase[j] = 1;
                } else if (phase[j] == 1) {
                    if (long_length[j]) tmp_left[j] = b, phase[j] = 2;
                    else tmp_left[j] = std::uint32_t(b) + 1, phase[j] = 3, P |= bit;
                } else {
                    tmp_left[j] = ((std::uint32_t(b) << 8) | tmp_left[j]) + 257;
                    phase[j] = 3;
                    P |= bit;
                }
            }
            for (int h = 0; h < H; ++h) LF[h] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp_left + h * 8));
        }
        if (pay) {
            std::uint32_t decoded = 0, ended = 0, held = 0, need = 0, ended_rd = 0;
            for (int h = 0; h < H; ++h) {
                const unsigned hm = (pay >> (h * 8)) & 0xff;
                if (!hm) continue;
                const __m256i active = mv(pay, h);
                const __m256i hv = mv(L, h);
                __m256i s = X[h];
                const __m256i rd = _mm256_and_si256(_mm256_and_si256(_mm256_cmpeq_epi32(_mm256_srli_epi32(s, 24), zero), hv), active);
                s = _mm256_blendv_epi8(s, _mm256_or_si256(_mm256_slli_epi32(s, 8), LT[h]), rd);
                // rd only on active lanes: the others keep their count
                const __m256i lf = _mm256_add_epi32(LF[h], rd);
                const __m256i lzero = _mm256_cmpeq_epi32(lf, zero);
                // s > 2^24, unsigned, as a signed compare of the flipped values
                const __m256i dec = _mm256_and_si256(_mm256_cmpgt_epi32(_mm256_xor_si256(s, flip), lowflip), active);
                const __m256i slot = _mm256_and_si256(s, ffff);
                __m256i sf = _mm256_load_si256(reinterpret_cast<const __m256i*>(bsf[0] + h * 8));
                const __m256i key = _mm256_xor_si256(_mm256_or_si256(_mm256_slli_epi32(slot, 16), fffe), flip);
                __m256i later = zero;  // minus the buckets past the slot
                for (int k = 1; k < 9; ++k) {
                    const __m256i bk = _mm256_load_si256(reinterpret_cast<const __m256i*>(bsf[k] + h * 8));
                    const __m256i in = _mm256_cmpgt_epi32(bk, key);
                    sf = _mm256_blendv_epi8(bk, sf, in);
                    later = _mm256_add_epi32(later, in);
                }
                const __m256i bucket = _mm256_add_epi32(_mm256_set1_epi32(8), later);
                const __m256i st = _mm256_srli_epi32(_mm256_xor_si256(sf, flip), 16), f = _mm256_and_si256(sf, ffff);
                const __m256i base = _mm256_srli_epi32(_mm256_sllv_epi32(one, bucket), 1);
                const __m256i offset = _mm256_sub_epi32(slot, st);
                // bucket 0 needs no case of its own: f0 - 1 >= 255 > its offsets (-1 .. f0 - 2), so the truncated
                // quotient is 0 and the remainder the offset
                const __m256i q = _mm256_cvttps_epi32(_mm256_div_ps(_mm256_cvtepi32_ps(offset), _mm256_cvtepi32_ps(f)));
                const __m256i rem = _mm256_sub_epi32(offset, _mm256_mullo_epi32(q, f));
                const __m256i nx = _mm256_add_epi32(_mm256_mullo_epi32(_mm256_srli_epi32(s, 16), f), rem);
                const __m256i sym = _mm256_add_epi32(base, q);
                // decoding: the new state; else while bytes are left: s; at the fragment end: as it was
                // s where no symbol came (inactive lanes: s is x); a fragment end puts back x below (rare)
                X[h] = _mm256_blendv_epi8(s, nx, dec);
                LF[h] = lf;
                SYM[h] = _mm256_blendv_epi8(SYM[h], sym, dec);
                const unsigned mdec = mm(dec), mlz = mm(lzero) & hm, mrd = mm(rd);
                const unsigned mheld = ((L >> (h * 8)) & 0xff) & ~mrd;
                const unsigned mend = hm & ~mdec & mlz;
                const unsigned sh = h * 8;
                decoded |= mdec << sh;
                ended |= mend << sh;
                ended_rd |= (mend & mrd) << sh;
                held |= (mheld & hm) << sh;
                need |= ((hm & ~mlz & ~mheld) | (mend & ~mheld)) << sh;
            }
            L = (L & ~pay) | held;
            N = (N & ~pay) | need;
            O |= decoded;
            if (ended) {
                for (std::uint32_t m = ended; m; m &= m - 1) phase[std::countr_zero(m)] = 0;
                P &= ~ended;
                // the byte read in the ending step does not reach the state: x again (s was x << 8 | byte)
                if (ended_rd)
                    for (int h = 0; h < H; ++h) X[h] = _mm256_blendv_epi8(X[h], _mm256_srli_epi32(X[h], 8), mv(ended_rd, h));
                const std::uint32_t zero_x = ended & R;
                if (zero_x)
                    for (int h = 0; h < H; ++h) X[h] = _mm256_andnot_si256(mv(zero_x, h), X[h]);
            }
        }
        const std::uint32_t blocked = stepping & O & D;
        const std::uint32_t reach = full & ~skip & ~blocked;
        const std::uint32_t want = reach & N;
        const unsigned k = unsigned(std::popcount(want));
        const std::size_t avail = size - read;
        const unsigned g = unsigned(std::min<std::size_t>({k, avail, kRoundBytes}));
        const std::uint32_t get = g ? std::uint32_t(_pdep_u32((1u << g) - 1, want)) : 0;
        const std::uint32_t stall = k > kRoundBytes && avail >= kRoundBytes ? want & ~get : 0;
        S = (S & ~reach) | blocked | stall;
        const std::uint32_t rec = reach & ~stall & O;
        if (rec) {
            const std::size_t c = pos % per;
            for (int h = 0; h < H; ++h)
                _mm256_store_si256(COLV(int(c), h), _mm256_blendv_epi8(_mm256_load_si256(COLV(int(c), h)), SYM[h], mv(rec, h)));
        }
        O &= ~rec;
        D |= rec;
        bool moved = rec != 0;
        if (get) {
            if (read + 16 <= size) {
                // lane j of `get` takes window byte (set bits of `get` below j): 0, 1, 2, ... spread onto its lanes
                const unsigned g0 = unsigned(std::popcount(get & 0xff));
                const std::uint64_t i0 = _pdep_u64(0x0706050403020100ull, _pdep_u64(get & 0xff, 0x0101010101010101ull) * 0xff);
                const std::uint64_t i1 = _pdep_u64(0x0706050403020100ull + 0x0101010101010101ull * g0,
                                                   _pdep_u64((get >> 8) & 0xff, 0x0101010101010101ull) * 0xff);
                const __m128i bytes = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + read)),
                                                       _mm_set_epi64x(std::int64_t(i1), std::int64_t(i0)));
                LT[0] = _mm256_blendv_epi8(LT[0], _mm256_cvtepu8_epi32(bytes), mv(get, 0));
                if constexpr (H == 2) LT[1] = _mm256_blendv_epi8(LT[1], _mm256_cvtepu8_epi32(_mm_srli_si128(bytes, 8)), mv(get, 1));
            } else {
                for (int h = 0; h < H; ++h) _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_latch + h * 8), LT[h]);
                std::size_t i = read;
                for (std::uint32_t m = get; m; m &= m - 1) tmp_latch[std::countr_zero(m)] = src[i++];
                for (int h = 0; h < H; ++h) LT[h] = _mm256_load_si256(reinterpret_cast<const __m256i*>(tmp_latch + h * 8));
            }
            read += g;
        }
        L |= get;
        if (D == full) {
            ++pos;
            if (pos % per == 0) {
                alignas(32) std::uint8_t row[32];
                if constexpr (per == 1) {
                    const __m256i w = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_load_si256(COLV(0, 0)), _mm256_load_si256(COLV(0, 1))), 0xd8);
                    _mm_store_si128(reinterpret_cast<__m128i*>(row),
                                    _mm_packus_epi16(_mm256_castsi256_si128(w), _mm256_extracti128_si256(w, 1)));
                } else {
                    const __m256i p0 = _mm256_or_si256(_mm256_load_si256(COLV(0, 0)), _mm256_slli_epi32(_mm256_load_si256(COLV(1, 0)), 8));
                    const __m256i p1 = _mm256_or_si256(_mm256_load_si256(COLV(0, 1)), _mm256_slli_epi32(_mm256_load_si256(COLV(1, 1)), 8));
                    _mm256_store_si256(reinterpret_cast<__m256i*>(row),
                                       _mm256_permute4x64_epi64(_mm256_packus_epi32(p0, p1), 0xd8));
                }
                std::memcpy(records + at - (per - 1), row, stride);
            }
            at += pos % per == 0 ? stride - per + 1 : 1;
            D = 0;
            moved = true;
        }
        idle = g > 0 || moved ? 0 : idle + 1;
        if (idle > 3) return false;
    }
    return true;
}

// ---- Blocks ----

inline std::uint8_t interleave(std::uint8_t a, std::uint8_t b) {  // two 4-bit symbols, the first on the even bits
    return std::uint8_t(_pdep_u32(a, 0x55) | _pdep_u32(b, 0xaa));
}

// The record's endpoint and index references
inline void references(const std::uint8_t* s, bool paired, std::size_t& ep_ref, std::size_t& ix_ref) {
    const std::uint8_t d = paired ? interleave(s[0], s[1]) : s[0];
    const std::uint8_t ix = paired ? interleave(s[2], s[3]) : s[1];
    const std::uint8_t delta = std::uint8_t((d >> 1) ^ std::uint8_t(-(d & 1)));
    ep_ref = std::uint8_t(ix + delta);
    ix_ref = ix;
}

// Block `i`'s reference `r`: 0 none, else `r` blocks back, before the first block into the dictionary
template <class T>
const T& pick(std::size_t i, std::size_t r, const std::vector<T>& history, const std::vector<T>& dictionary,
              const T& zero) {
    if (r == 0) return zero;
    if (r <= i) return history[(i - r) % kHistory];
    return dictionary[r - i - 1];
}

inline std::uint8_t zz(std::uint8_t v, unsigned bits) {  // zigzag residual (0, -1, 1, -2, ...) modulo 2^bits
    const std::uint8_t mask = std::uint8_t((1u << bits) - 1);
    return std::uint8_t(((v >> 1) ^ ((v & 1) ? mask : 0)) & mask);
}

struct Widths {
    std::uint8_t ep[8];
    std::uint8_t ix[32];
    bool paired;
};
constexpr Widths widths(std::array<std::uint8_t, 8> ep, int ix3, int ix2, bool paired) {
    Widths w{};
    for (int k = 0; k < 8; ++k) w.ep[k] = ep[std::size_t(k)];
    for (int k = 0; k < ix3 + ix2; ++k) w.ix[k] = std::uint8_t(k < ix3 ? 3 : 2);
    w.paired = paired;
    return w;
}
inline constexpr Widths kBc1 = widths({5, 6, 5, 5, 6, 5, 0, 0}, 0, 16, false);
inline constexpr Widths kBc3 = widths({5, 6, 5, 5, 6, 5, 8, 8}, 16, 16, true);
inline constexpr Widths kBc4 = widths({8, 8, 0, 0, 0, 0, 0, 0}, 16, 0, false);
inline constexpr Widths kBc5 = widths({8, 8, 8, 8, 0, 0, 0, 0}, 32, 0, true);

// 2-bit index residuals: one symbol per 2x2 quad
inline void quads(const std::uint8_t (&rank)[256], const std::uint8_t* s, std::uint8_t* ix) {
    static constexpr int kPixel[4] = {0, 1, 4, 5};
    for (int q = 0; q < 4; ++q) {
        const std::uint8_t v = rank[s[q]];
        const int base = (q >> 1) * 8 + (q & 1) * 2;
        for (int k = 0; k < 4; ++k) ix[base + kPixel[k]] = (v >> (2 * k)) & 3;
    }
}

// 3-bit index residuals: one symbol per two pixels in raster order (n: 8 or 16)
inline void pairs(const std::uint8_t (&rank)[64], const std::uint8_t* s, std::size_t n, std::uint8_t* ix) {
    alignas(16) std::uint8_t in[16] = {};
    std::memcpy(in, s, n);
    const __m128i idx = _mm_and_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(in)), _mm_set1_epi8(63));
    const __m128i lo4 = _mm_and_si128(idx, _mm_set1_epi8(15)), hi2 = _mm_srli_epi16(_mm_and_si128(idx, _mm_set1_epi8(48)), 4);
    __m128i v = _mm_setzero_si128();
    for (int q = 0; q < 4; ++q) {
        const __m128i part = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(rank + 16 * q)), lo4);
        v = _mm_blendv_epi8(v, part, _mm_cmpeq_epi8(hi2, _mm_set1_epi8(char(q))));
    }
    const __m128i a = _mm_and_si128(v, _mm_set1_epi8(7)), b = _mm_and_si128(_mm_srli_epi16(v, 4), _mm_set1_epi8(7));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(ix), _mm_unpacklo_epi8(a, b));
    if (n > 8) _mm_storeu_si128(reinterpret_cast<__m128i*>(ix + 16), _mm_unpackhi_epi8(a, b));
}

inline Plain residual(const Tables& t, int bc, const std::uint8_t* s) {
    Plain v;
    switch (bc) {
    case 1: {
        static constexpr unsigned kBits[6] = {5, 6, 5, 5, 6, 5};
        for (int k = 0; k < 6; ++k) v.ep[k] = zz(s[2 + k], kBits[k]);
        quads(t.rank1, s + 8, v.ix);
        break;
    }
    case 3:  // colour lanes carry each channel's two endpoints together
        v.ep[0] = zz(s[14], 5), v.ep[1] = zz(s[16], 6), v.ep[2] = zz(s[18], 5);
        v.ep[3] = zz(s[15], 5), v.ep[4] = zz(s[17], 6), v.ep[5] = zz(s[19], 5);
        v.ep[6] = zz(s[4], 8), v.ep[7] = zz(s[5], 8);
        pairs(t.rank3a, s + 6, 8, v.ix);
        quads(t.rank3c, s + 20, v.ix + 16);
        break;
    case 4:
        v.ep[0] = zz(s[2], 8), v.ep[1] = zz(s[3], 8);
        pairs(t.rank4, s + 4, 8, v.ix);
        break;
    default:  // 5
        for (int k = 0; k < 4; ++k) v.ep[k] = zz(s[4 + k], 8);
        pairs(t.rank5, s + 8, 16, v.ix);
        break;
    }
    return v;
}

inline void put_le(std::uint8_t* out, std::uint64_t v, int bytes) {
    for (int k = 0; k < bytes; ++k) out[k] = std::uint8_t(v >> (8 * k));
}

// BC1, BC3, BC4 and BC5 blocks: the reference sums as byte vectors and the BC1/BC4 codes packed by pshufb and pext
inline std::uint64_t codes3(const std::uint8_t* ix) {  // 16 3-bit indices -> BC4 codes, 48 bits
    const __m128i lut = _mm_setr_epi8(0, 2, 3, 4, 5, 6, 7, 1, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m128i c = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ix)), _mm_set1_epi8(7)));
    const std::uint64_t lo = std::uint64_t(_mm_cvtsi128_si64(c)), hi = std::uint64_t(_mm_extract_epi64(c, 1));
    return _pext_u64(lo, 0x0707070707070707ull) | (_pext_u64(hi, 0x0707070707070707ull) << 24);
}
inline std::uint32_t codes2(const std::uint8_t* ix) {  // 16 2-bit indices -> BC1 codes, 32 bits
    const __m128i lut = _mm_setr_epi8(0, 2, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    const __m128i c = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ix)), _mm_set1_epi8(3)));
    const std::uint64_t lo = std::uint64_t(_mm_cvtsi128_si64(c)), hi = std::uint64_t(_mm_extract_epi64(c, 1));
    return std::uint32_t(_pext_u64(lo, 0x0303030303030303ull) | (_pext_u64(hi, 0x0303030303030303ull) << 16));
}
inline void bc1_block(const std::uint8_t* ep, const std::uint8_t* ix, std::uint8_t* out) {
    const std::uint64_t c0 = std::uint64_t((ep[0] << 11) | (ep[1] << 5) | ep[2]);
    const std::uint64_t c1 = std::uint64_t((ep[3] << 11) | (ep[4] << 5) | ep[5]);
    const std::uint64_t v = c0 | (c1 << 16) | (std::uint64_t(codes2(ix)) << 32);
    std::memcpy(out, &v, 8);
}
inline void bc4_block(std::uint8_t e0, std::uint8_t e1, const std::uint8_t* ix, std::uint8_t* out) {
    const std::uint64_t v = std::uint64_t(e0 ^ 0x80) | (std::uint64_t(e1 ^ 0x80) << 8) | (codes3(ix) << 16);
    std::memcpy(out, &v, 8);
}
inline bool plain(const Tables& t, int bc, const std::uint8_t* records, std::size_t stride, std::size_t blocks,
                       std::uint8_t* out, std::size_t block_bytes) {
    const Widths& w = bc == 1 ? kBc1 : bc == 3 ? kBc3 : bc == 4 ? kBc4 : kBc5;
    const std::vector<Plain>& dictionary = bc == 1 ? t.bc1 : bc == 3 ? t.bc3 : bc == 4 ? t.bc4 : t.bc5;
    std::vector<Plain> history(kHistory);
    const Plain zero{};
    alignas(32) std::uint8_t epm[16] = {}, ixm[32];
    for (int k = 0; k < 8; ++k) epm[k] = std::uint8_t((1u << w.ep[k]) - 1);
    for (int k = 0; k < 32; ++k) ixm[k] = std::uint8_t((1u << w.ix[k]) - 1);
    const __m128i em = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(epm));
    const __m256i xm = _mm256_load_si256(reinterpret_cast<const __m256i*>(ixm));
    for (std::size_t i = 0; i < blocks; ++i) {
        const std::uint8_t* s = records + i * stride;
        std::size_t ep_ref, ix_ref;
        references(s, w.paired, ep_ref, ix_ref);
        const Plain& er = pick(i, ep_ref, history, dictionary, zero);
        const Plain& xr = pick(i, ix_ref, history, dictionary, zero);
        Plain v = residual(t, bc, s);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(v.ep),
                         _mm_and_si128(_mm_add_epi8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(v.ep)),
                                                    _mm_loadl_epi64(reinterpret_cast<const __m128i*>(er.ep))), em));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(v.ix),
                            _mm256_and_si256(_mm256_add_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v.ix)),
                                                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xr.ix))), xm));
        history[i % kHistory] = v;
        std::uint8_t* o = out + i * block_bytes;
        switch (bc) {
        case 1: bc1_block(v.ep, v.ix, o); break;
        case 3: bc4_block(v.ep[6], v.ep[7], v.ix, o), bc1_block(v.ep, v.ix + 16, o + 8); break;
        case 4: bc4_block(v.ep[0], v.ep[1], v.ix, o); break;
        default: bc4_block(v.ep[0], v.ep[1], v.ix, o), bc4_block(v.ep[2], v.ep[3], v.ix + 16, o + 8); break;
        }
    }
    return true;
}

// A byte's even and odd bits as two zigzag-coded 4-bit residuals
inline std::array<std::int16_t, 2> nibbles(std::uint8_t b, bool odd_first) {
    const auto half = [](std::uint8_t v) {
        std::uint8_t r = 0;
        for (int k = 0; k < 4; ++k) r |= std::uint8_t(((v >> (2 * k)) & 1) << k);
        return r;
    };
    const auto z = [](std::uint8_t u) { return std::int16_t(std::int16_t(u >> 1) ^ -std::int16_t(u & 1)); };
    const std::int16_t even = z(half(b)), odd = z(half(std::uint8_t(b >> 1)));
    return odd_first ? std::array<std::int16_t, 2>{odd, even} : std::array<std::int16_t, 2>{even, odd};
}

// Index residual plus reference, both left-aligned to 16 bits at their own widths, back to `bits` bits (signed)
inline std::int16_t add_index(std::int16_t cur, std::uint8_t bits, std::int16_t ref, std::uint8_t ref_bits) {
    const auto up = [](std::int16_t v, std::uint8_t b) -> std::uint16_t {
        return b == 0 || b > 16 ? 0 : std::uint16_t(std::uint16_t(v) << (16 - b));
    };
    const std::int16_t sum = std::int16_t(std::uint16_t(up(cur, bits) + up(ref, ref_bits)));
    return bits == 0 ? 0 : std::int16_t(sum >> (16 - bits));
}

// Little-endian bit writer for one 128-bit block
struct Bits {
    std::uint64_t lo = 0, hi = 0;
    unsigned at = 0;
    void put(std::uint64_t value, unsigned n) {
        if (n > 0 && at < 128) {
            const std::uint64_t v = n >= 64 ? value : value & ((std::uint64_t{1} << n) - 1);
            if (at < 64) {
                lo |= v << at;
                if (at + n > 64) hi |= v >> (64 - at);
            } else {
                hi |= v << (at - 64);
            }
        }
        at += n;
    }
    void store(std::uint8_t* out) const {
        put_le(out, lo, 8);
        put_le(out + 8, hi, 8);
    }
};

// ---- BC7 ----

// Public BC7 anchor indices: second subset of two; second and third of three
inline constexpr std::uint8_t kAnchor2[64] = {15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 15,
                                              15, 2,  8,  2,  2,  8,  8,  15, 2,  8,  2,  2,  8,  8,  2,  2,
                                              15, 15, 6,  8,  2,  8,  15, 15, 2,  8,  2,  2,  2,  15, 15, 6,
                                              6,  2,  6,  8,  15, 15, 2,  2,  15, 15, 15, 15, 15, 2,  2,  15};
inline constexpr std::uint8_t kAnchor3a[64] = {3, 3,  15, 15, 8,  3,  15, 15, 8,  8,  6,  6,  6,  5,  3,  3,
                                               3, 3,  8,  15, 3,  3,  6,  10, 5,  8,  8,  6,  8,  5,  15, 15,
                                               8, 15, 3,  5,  6,  10, 8,  15, 15, 3,  15, 5,  15, 15, 15, 15,
                                               3, 15, 5,  5,  5,  8,  5,  10, 5,  10, 8,  13, 15, 12, 3,  3};
inline constexpr std::uint8_t kAnchor3b[64] = {15, 8,  8,  3,  15, 15, 3,  8,  15, 15, 15, 15, 15, 15, 15, 8,
                                               15, 8,  15, 3,  15, 8,  15, 8,  3,  15, 6,  10, 15, 15, 10, 8,
                                               15, 3,  15, 10, 10, 8,  9,  10, 6,  15, 8,  15, 3,  6,  6,  8,
                                               15, 3,  15, 15, 15, 15, 15, 15, 15, 15, 15, 15, 3,  15, 15, 8};
// Endpoint bits of R G B A per mode (public), before p-bits and rotation
inline constexpr std::uint8_t kBc7Bits[8][4] = {{4, 4, 4, 0}, {6, 6, 6, 0}, {5, 5, 5, 0}, {7, 7, 7, 0},
                                                {5, 5, 5, 6}, {7, 7, 7, 8}, {7, 7, 7, 7}, {5, 5, 5, 5}};
// Index bits of the primary and secondary sets per mode
inline constexpr std::uint8_t kBc7Index[8][2] = {{3, 0}, {3, 0}, {2, 0}, {2, 0}, {3, 2}, {2, 2}, {4, 0}, {2, 0}};

inline bool pbits(unsigned mode) { return mode == 0 || mode == 1 || mode == 3 || mode == 6 || mode == 7; }

// Channel precisions: the p-bit is red's lowest bit; rotation swaps alpha with the rotated channel
inline std::array<std::uint8_t, 4> bc7_precision(std::uint16_t ctrl) {
    const unsigned mode = ctrl & 7, rot = (ctrl >> 3) & 3;
    std::array<std::uint8_t, 4> p = {kBc7Bits[mode][0], kBc7Bits[mode][1], kBc7Bits[mode][2], kBc7Bits[mode][3]};
    if (rot != 0) std::swap(p[3], p[rot - 1]);
    else if (pbits(mode)) p[0] += 1;
    return p;
}

// BC7 blocks: the index residuals from a byte table and summed as 16 int16 lanes, and the index bits packed by pext
struct NibbleTable {
    std::int16_t v[256][2][2];  // [byte][odd_first][pixel]
};
inline const NibbleTable& nibble_table() {
    static const NibbleTable t = [] {
        NibbleTable r{};
        for (int b = 0; b < 256; ++b)
            for (int o = 0; o < 2; ++o) {
                const auto n = nibbles(std::uint8_t(b), o != 0);
                r.v[b][o][0] = n[0], r.v[b][o][1] = n[1];
            }
        return r;
    }();
    return t;
}

// 16 indices of `bits` each (anchors one bit less) as the BC7 index field, low bits first
inline std::uint64_t bc7_index_bits(const std::int16_t* ix, unsigned bits, const std::uint8_t (&anchors)[3]) {
    alignas(16) std::uint8_t b8[16];
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ix));
    const __m128i packed = _mm_packus_epi16(_mm256_castsi256_si128(_mm256_and_si256(v, _mm256_set1_epi16(15))),
                                            _mm256_extracti128_si256(_mm256_and_si256(v, _mm256_set1_epi16(15)), 1));
    _mm_store_si128(reinterpret_cast<__m128i*>(b8), packed);
    std::uint64_t lo, hi;
    std::memcpy(&lo, b8, 8);
    std::memcpy(&hi, b8 + 8, 8);
    const std::uint64_t lane = (std::uint64_t{1} << bits) - 1;
    const std::uint64_t m = lane * 0x0101010101010101ull;
    const std::uint64_t all_lo = _pext_u64(lo, m), all_hi = _pext_u64(hi, m);
    // 16 * bits <= 64: the full-width fields in one word, then each anchor's top bit dropped
    const unsigned half = 8 * bits;
    const std::uint64_t all = half == 32 ? (all_lo | (all_hi << 32)) : (all_lo | (all_hi << half));
    std::uint64_t keep = 16 * bits >= 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << (16 * bits)) - 1;
    for (const std::uint8_t a : anchors)
        if (a != 0xff) keep &= ~(std::uint64_t{1} << (a * bits + bits - 1));
    return _pext_u64(all, keep);
}

inline void bc7_pack(const Bc7Ep& ep, const Bc7Ix& ix, const std::array<std::uint8_t, 4>& prec, std::uint8_t* out) {
    const unsigned ctrl = ep.ctrl, mode = ctrl & 7, subsets = (ctrl & 0xff) >> 6, part = (ctrl >> 8) & 63;
    const unsigned rot = (ctrl >> 3) & 3;
    Bits w;
    w.put(std::uint64_t{1} << mode, mode + 1);
    switch (mode) {
    case 0: w.put(part, 4); break;
    case 1:
    case 2:
    case 3:
    case 7: w.put(part, 6); break;
    case 4:
        w.put(rot, 2);
        w.put((ctrl >> 5) & 1, 1);
        break;
    case 5: w.put(rot, 2); break;
    default: break;
    }
    const unsigned ends = 2 * subsets;
    const auto field = [&](unsigned row, unsigned col, unsigned p) { return std::uint64_t(ep.rows[row][col] >> (16 - p)); };
    unsigned order[4] = {0, 1, 2, 3};
    if (rot != 0) std::swap(order[3], order[rot - 1]);
    for (const unsigned ch : order) {
        const unsigned p = prec[ch];
        if (p == 0) continue;
        const unsigned drop = ch == 0 && pbits(mode) ? 1 : 0;
        for (unsigned e = 0; e < ends; ++e) w.put(field(e / 2, 2 * ch + e % 2, p) >> drop, p - drop);
    }
    if (mode == 1) {
        for (unsigned row = 0; row < subsets; ++row) w.put(field(row, 0, prec[0]) & 1, 1);
    } else if (pbits(mode)) {
        for (unsigned e = 0; e < ends; ++e) w.put(field(e / 2, e % 2, prec[0]) & 1, 1);
    }
    std::uint8_t anchors[3] = {0, 0xff, 0xff};
    if (subsets == 2) anchors[1] = kAnchor2[part];
    if (subsets == 3) anchors[1] = kAnchor3a[part], anchors[2] = kAnchor3b[part];
    const auto indices = [&](int set) {
        const unsigned bits = ix.bits[set];
        if (bits == 0) return;
        unsigned n = 16 * bits;
        for (const std::uint8_t a : anchors) n -= a != 0xff ? 1 : 0;
        w.put(bc7_index_bits(ix.ix[set], bits, anchors), n);
    };
    if (mode == 4) indices(1), indices(0);
    else if (mode == 5) indices(0), indices(1);
    else indices(0);
    w.store(out);
}

inline bool bc7(const Tables& t, const std::uint8_t* records, std::size_t stride, std::size_t blocks,
                     std::uint8_t* out) {
    using Entry = std::pair<Bc7Ep, Bc7Ix>;
    std::vector<Entry> history(kHistory);
    const Entry zero{};
    const NibbleTable& nt = nibble_table();
    for (std::size_t i = 0; i < blocks; ++i) {
        const std::uint8_t* s = records + i * stride;
        std::size_t ep_ref, ix_ref;
        references(s, true, ep_ref, ix_ref);
        const std::uint16_t ctrl = t.ctrl7[(std::size_t(s[31] & 15) << 5) | std::size_t(s[30] & 31)];
        if (ctrl == 0) return false;
        const unsigned mode = ctrl & 7, subsets = (ctrl & 0xff) >> 6;
        const auto prec = bc7_precision(ctrl);
        const bool three = subsets == 3;
        const auto or0 = [&](std::uint8_t v) { return three ? std::uint8_t(0) : v; };
        const auto if3 = [&](std::uint8_t v) { return three ? v : std::uint8_t(0); };
        const std::uint8_t stored[3][8] = {
            {s[4], s[5], s[6], s[7], s[8], s[9], or0(s[10]), or0(s[11])},
            {s[12], s[13], s[14], s[15], s[16], s[17], or0(s[18]), or0(s[19])},
            {s[20], s[21], if3(s[10]), if3(s[11]), if3(s[18]), if3(s[19]), 0, 0},
        };
        const Bc7Ep& r = pick(i, ep_ref, history, t.bc7, zero).first;
        Bc7Ep ep;
        ep.ctrl = ctrl;
        const unsigned common = std::min(subsets, unsigned((r.ctrl & 0xff) >> 6));
        const unsigned columns = prec[3] > 0 ? 8 : 6;
        for (unsigned c = 0; c < columns; ++c) {
            const unsigned p = prec[c / 2];
            if (p == 0) continue;
            const std::uint16_t mask = std::uint16_t(0xffffu << (16 - p));
            for (unsigned row = 0; row < subsets; ++row) {
                const std::uint8_t v = stored[row][c];
                const std::uint16_t residual =
                    std::uint16_t((std::uint16_t(v >> 1) ^ ((v & 1) ? 0xffffu : 0u)) << (16 - p));
                const std::uint16_t base = r.rows[row < common ? row : 0][c] & mask;
                ep.rows[row][c] = std::uint16_t(base + residual);
            }
        }
        const Bc7Ix& rx = pick(i, ix_ref, history, t.bc7, zero).second;
        Bc7Ix ix;
        ix.bits[0] = kBc7Index[mode][0], ix.bits[1] = kBc7Index[mode][1];
        static constexpr int kOffsets[2][4] = {{22, 24, 26, 28}, {12, 14, 16, 20}};
        for (int set = 0; set < 2; ++set) {
            const unsigned bits = ix.bits[set];
            if (bits == 0) continue;
            alignas(32) std::int16_t cur[16];
            for (int k = 0; k < 4; ++k)
                for (int b = 0; b < 2; ++b)
                    std::memcpy(cur + 4 * k + 2 * b, nt.v[s[kOffsets[set][k] + b]][k < 3 ? 1 : 0], 4);
            const unsigned rb = rx.bits[set];
            const __m256i c = _mm256_sll_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(cur)), _mm_cvtsi32_si128(int(16 - bits)));
            const __m256i rv = rb == 0 || rb > 16 ? _mm256_setzero_si256()
                             : _mm256_sll_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(rx.ix[set])), _mm_cvtsi32_si128(int(16 - rb)));
            const __m256i sum = _mm256_sra_epi16(_mm256_add_epi16(c, rv), _mm_cvtsi32_si128(int(16 - bits)));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(ix.ix[set]), sum);
        }
        history[i % kHistory] = {ep, ix};
        bc7_pack(ep, ix, prec, out + i * 16);
    }
    return true;
}

// ---- BC6H ----

// Bits of endpoint 0, then of the other endpoints' R, G, B, per mode 1-14
inline constexpr std::uint8_t kBc6Bits[15][4] = {{0, 0, 0, 0},     {10, 5, 5, 5},   {7, 6, 6, 6},   {11, 5, 4, 4},
                                                 {11, 4, 5, 4},    {11, 4, 4, 5},   {9, 5, 5, 5},   {8, 6, 5, 5},
                                                 {8, 5, 6, 5},     {8, 5, 5, 6},    {6, 6, 6, 6},   {10, 10, 10, 10},
                                                 {11, 9, 9, 9},    {12, 8, 8, 8},   {16, 4, 4, 4}};
// Mode code and its width, modes 1-14
inline constexpr std::uint8_t kBc6Code[15][2] = {{0, 0}, {0, 2},  {1, 2},  {2, 5},  {6, 5},  {10, 5}, {14, 5}, {18, 5},
                                                 {22, 5}, {26, 5}, {30, 5}, {3, 5},  {7, 5},  {11, 5}, {15, 5}};

// A run of the public BC6H layout: `len` bits of channel `ch` (0-2; 3 is the partition) of endpoint `ep`, from bit
// `first` up
struct Run {
    std::uint8_t ch, ep, first, len;
};
inline constexpr std::uint8_t kR = 0, kG = 1, kB = 2;
inline constexpr Run kD = {3, 0, 0, 5};

// The header after the mode bits, per mode 1-14. Modes 13 and 14 write the high base bits in ascending order (what
// the console's packer does).
inline constexpr Run kBc6Mode1[] = {
    {kG, 2, 4, 1}, {kB, 2, 4, 1}, {kB, 3, 4, 1}, {kR, 0, 0, 10}, {kG, 0, 0, 10}, {kB, 0, 0, 10}, {kR, 1, 0, 5},
    {kG, 3, 4, 1}, {kG, 2, 0, 4}, {kG, 1, 0, 5}, {kB, 3, 0, 1},  {kG, 3, 0, 4},  {kB, 1, 0, 5},  {kB, 3, 1, 1},
    {kB, 2, 0, 4}, {kR, 2, 0, 5}, {kB, 3, 2, 1}, {kR, 3, 0, 5},  {kB, 3, 3, 1},  kD};
inline constexpr Run kBc6Mode2[] = {
    {kG, 2, 5, 1}, {kG, 3, 4, 1}, {kG, 3, 5, 1}, {kR, 0, 0, 7}, {kB, 3, 0, 1}, {kB, 3, 1, 1}, {kB, 2, 4, 1},
    {kG, 0, 0, 7}, {kB, 2, 5, 1}, {kB, 3, 2, 1}, {kG, 2, 4, 1}, {kB, 0, 0, 7}, {kB, 3, 3, 1}, {kB, 3, 5, 1},
    {kB, 3, 4, 1}, {kR, 1, 0, 6}, {kG, 2, 0, 4}, {kG, 1, 0, 6}, {kG, 3, 0, 4}, {kB, 1, 0, 6}, {kB, 2, 0, 4},
    {kR, 2, 0, 6}, {kR, 3, 0, 6}, kD};
inline constexpr Run kBc6Mode3[] = {
    {kR, 0, 0, 10}, {kG, 0, 0, 10}, {kB, 0, 0, 10}, {kR, 1, 0, 5}, {kR, 0, 10, 1}, {kG, 2, 0, 4}, {kG, 1, 0, 4},
    {kG, 0, 10, 1}, {kB, 3, 0, 1},  {kG, 3, 0, 4},  {kB, 1, 0, 4}, {kB, 0, 10, 1}, {kB, 3, 1, 1}, {kB, 2, 0, 4},
    {kR, 2, 0, 5},  {kB, 3, 2, 1},  {kR, 3, 0, 5},  {kB, 3, 3, 1}, kD};
inline constexpr Run kBc6Mode4[] = {
    {kR, 0, 0, 10}, {kG, 0, 0, 10}, {kB, 0, 0, 10}, {kR, 1, 0, 4}, {kR, 0, 10, 1}, {kG, 3, 4, 1}, {kG, 2, 0, 4},
    {kG, 1, 0, 5},  {kG, 0, 10, 1}, {kG, 3, 0, 4},  {kB, 1, 0, 4}, {kB, 0, 10, 1}, {kB, 3, 1, 1}, {kB, 2, 0, 4},
    {kR, 2, 0, 4},  {kB, 3, 0, 1},  {kB, 3, 2, 1},  {kR, 3, 0, 4}, {kG, 2, 4, 1},  {kB, 3, 3, 1}, kD};
inline constexpr Run kBc6Mode5[] = {
    {kR, 0, 0, 10}, {kG, 0, 0, 10}, {kB, 0, 0, 10}, {kR, 1, 0, 4}, {kR, 0, 10, 1}, {kB, 2, 4, 1}, {kG, 2, 0, 4},
    {kG, 1, 0, 4},  {kG, 0, 10, 1}, {kB, 3, 0, 1},  {kG, 3, 0, 4}, {kB, 1, 0, 5},  {kB, 0, 10, 1}, {kB, 2, 0, 4},
    {kR, 2, 0, 4},  {kB, 3, 1, 1},  {kB, 3, 2, 1},  {kR, 3, 0, 4}, {kB, 3, 4, 1},  {kB, 3, 3, 1}, kD};
inline constexpr Run kBc6Mode6[] = {
    {kR, 0, 0, 9}, {kB, 2, 4, 1}, {kG, 0, 0, 9}, {kG, 2, 4, 1}, {kB, 0, 0, 9}, {kB, 3, 4, 1}, {kR, 1, 0, 5},
    {kG, 3, 4, 1}, {kG, 2, 0, 4}, {kG, 1, 0, 5}, {kB, 3, 0, 1}, {kG, 3, 0, 4}, {kB, 1, 0, 5}, {kB, 3, 1, 1},
    {kB, 2, 0, 4}, {kR, 2, 0, 5}, {kB, 3, 2, 1}, {kR, 3, 0, 5}, {kB, 3, 3, 1}, kD};
inline constexpr Run kBc6Mode7[] = {
    {kR, 0, 0, 8}, {kG, 3, 4, 1}, {kB, 2, 4, 1}, {kG, 0, 0, 8}, {kB, 3, 2, 1}, {kG, 2, 4, 1}, {kB, 0, 0, 8},
    {kB, 3, 3, 1}, {kB, 3, 4, 1}, {kR, 1, 0, 6}, {kG, 2, 0, 4}, {kG, 1, 0, 5}, {kB, 3, 0, 1}, {kG, 3, 0, 4},
    {kB, 1, 0, 5}, {kB, 3, 1, 1}, {kB, 2, 0, 4}, {kR, 2, 0, 6}, {kR, 3, 0, 6}, kD};
inline constexpr Run kBc6Mode8[] = {
    {kR, 0, 0, 8}, {kB, 3, 0, 1}, {kB, 2, 4, 1}, {kG, 0, 0, 8}, {kG, 2, 5, 1}, {kG, 2, 4, 1}, {kB, 0, 0, 8},
    {kG, 3, 5, 1}, {kB, 3, 4, 1}, {kR, 1, 0, 5}, {kG, 3, 4, 1}, {kG, 2, 0, 4}, {kG, 1, 0, 6}, {kG, 3, 0, 4},
    {kB, 1, 0, 5}, {kB, 3, 1, 1}, {kB, 2, 0, 4}, {kR, 2, 0, 5}, {kB, 3, 2, 1}, {kR, 3, 0, 5}, {kB, 3, 3, 1}, kD};
inline constexpr Run kBc6Mode9[] = {
    {kR, 0, 0, 8}, {kB, 3, 1, 1}, {kB, 2, 4, 1}, {kG, 0, 0, 8}, {kB, 2, 5, 1}, {kG, 2, 4, 1}, {kB, 0, 0, 8},
    {kB, 3, 5, 1}, {kB, 3, 4, 1}, {kR, 1, 0, 5}, {kG, 3, 4, 1}, {kG, 2, 0, 4}, {kG, 1, 0, 5}, {kB, 3, 0, 1},
    {kG, 3, 0, 4}, {kB, 1, 0, 6}, {kB, 2, 0, 4}, {kR, 2, 0, 5}, {kB, 3, 2, 1}, {kR, 3, 0, 5}, {kB, 3, 3, 1}, kD};
inline constexpr Run kBc6Mode10[] = {
    {kR, 0, 0, 6}, {kG, 3, 4, 1}, {kB, 3, 0, 1}, {kB, 3, 1, 1}, {kB, 2, 4, 1}, {kG, 0, 0, 6}, {kG, 2, 5, 1},
    {kB, 2, 5, 1}, {kB, 3, 2, 1}, {kG, 2, 4, 1}, {kB, 0, 0, 6}, {kG, 3, 5, 1}, {kB, 3, 3, 1}, {kB, 3, 5, 1},
    {kB, 3, 4, 1}, {kR, 1, 0, 6}, {kG, 2, 0, 4}, {kG, 1, 0, 6}, {kG, 3, 0, 4}, {kB, 1, 0, 6}, {kB, 2, 0, 4},
    {kR, 2, 0, 6}, {kR, 3, 0, 6}, kD};
inline constexpr Run kBc6Mode11[] = {{kR, 0, 0, 10}, {kG, 0, 0, 10}, {kB, 0, 0, 10},
                                     {kR, 1, 0, 10}, {kG, 1, 0, 10}, {kB, 1, 0, 10}};
inline constexpr Run kBc6Mode12[] = {{kR, 0, 0, 10}, {kG, 0, 0, 10}, {kB, 0, 0, 10}, {kR, 1, 0, 9}, {kR, 0, 10, 1},
                                     {kG, 1, 0, 9},  {kG, 0, 10, 1}, {kB, 1, 0, 9},  {kB, 0, 10, 1}};
inline constexpr Run kBc6Mode13[] = {{kR, 0, 0, 10}, {kG, 0, 0, 10}, {kB, 0, 0, 10}, {kR, 1, 0, 8}, {kR, 0, 10, 2},
                                     {kG, 1, 0, 8},  {kG, 0, 10, 2}, {kB, 1, 0, 8},  {kB, 0, 10, 2}};
inline constexpr Run kBc6Mode14[] = {{kR, 0, 0, 10}, {kG, 0, 0, 10}, {kB, 0, 0, 10}, {kR, 1, 0, 4}, {kR, 0, 10, 6},
                                     {kG, 1, 0, 4},  {kG, 0, 10, 6}, {kB, 1, 0, 4},  {kB, 0, 10, 6}};
struct Layout {
    const Run* runs;
    std::size_t count;
};
template <std::size_t N>
constexpr Layout layout(const Run (&r)[N]) {
    return {r, N};
}
inline constexpr Layout kBc6Layout[15] = {
    {nullptr, 0},         layout(kBc6Mode1),  layout(kBc6Mode2),  layout(kBc6Mode3),  layout(kBc6Mode4),
    layout(kBc6Mode5),    layout(kBc6Mode6),  layout(kBc6Mode7),  layout(kBc6Mode8),  layout(kBc6Mode9),
    layout(kBc6Mode10),   layout(kBc6Mode11), layout(kBc6Mode12), layout(kBc6Mode13), layout(kBc6Mode14)};

inline std::uint8_t bc6_index_bits(std::uint8_t mode) { return mode >= 1 && mode <= 10 ? 3 : mode >= 11 && mode <= 14 ? 4 : 0; }

inline bool bc6(const Tables& t, const std::uint8_t* records, std::size_t stride, std::size_t blocks,
                std::uint8_t* out) {
    using Entry = std::pair<Bc6Ep, Bc6Ix>;
    std::vector<Entry> history(kHistory);
    Entry zero{};
    zero.second.mode = 11;
    const auto z = [](std::uint16_t v) { return std::uint16_t((v >> 1) ^ ((v & 1) ? 0xffffu : 0u)); };
    const auto wide = [](std::uint8_t a, std::uint8_t b) {
        std::uint16_t r = 0;
        for (int k = 0; k < 8; ++k) r |= std::uint16_t((((a >> k) & 1) << (2 * k)) | (((b >> k) & 1) << (2 * k + 1)));
        return r;
    };
    for (std::size_t i = 0; i < blocks; ++i) {
        const std::uint8_t* s = records + i * stride;
        std::size_t ep_ref, ix_ref;
        references(s, true, ep_ref, ix_ref);
        const std::uint8_t mode = std::uint8_t(s[30] + 1);
        if (mode < 1 || mode > 14) return false;  // BC6H mode out of range
        const bool two = mode < 11;
        unsigned shift[4];
        for (int k = 0; k < 4; ++k) shift[k] = 16u - kBc6Bits[mode][k];
        const std::uint16_t e0[3] = {z(wide(s[4], s[5])), z(wide(s[6], s[7])), z(wide(s[8], s[9]))};
        const std::uint16_t e1[3] = {z(wide(s[10], s[11])), z(wide(s[12], s[13])), z(wide(s[14], s[15]))};
        std::uint16_t e2[3], e3[3];
        for (int c = 0; c < 3; ++c) {
            e2[c] = two ? z(s[16 + 2 * c]) : e0[c];
            e3[c] = two ? z(s[17 + 2 * c]) : e1[c];
        }
        const Bc6Ep& r = pick(i, ep_ref, history, t.bc6, zero).first;
        Bc6Ep ep;
        // Endpoint 0 at the base precision, the others per channel; the reference is cut by the mask after the sum
        const auto mask = [](unsigned sh) { return std::uint16_t(0xffffu << sh); };
        for (int c = 0; c < 3; ++c)
            ep.e[0][c] = std::uint16_t((r.e[0][c] + (e0[c] << shift[0])) & mask(shift[0]));
        const std::uint16_t* res[3] = {e1, e2, e3};
        for (int k = 0; k < (two ? 3 : 1); ++k)
            for (int c = 0; c < 3; ++c)
                ep.e[k + 1][c] = std::uint16_t((r.e[k + 1][c] + (res[k][c] << shift[1 + c])) & mask(shift[1 + c]));
        if (!two) {
            for (int c = 0; c < 3; ++c) ep.e[2][c] = std::uint16_t((ep.e[0][c] >> shift[0]) << shift[1]);
            for (int c = 0; c < 3; ++c) ep.e[3][c] = ep.e[1][c];
        }
        const Bc6Ix& rx = pick(i, ix_ref, history, t.bc6, zero).second;
        const std::uint8_t bits = bc6_index_bits(mode);
        Bc6Ix ix;
        ix.mode = mode;
        for (int k = 0; k < 8; ++k) {
            const auto pair = nibbles(s[22 + k], k < 6);
            for (int h = 0; h < 2; ++h) {
                const int p = 2 * k + h;
                ix.ix[p] = add_index(pair[std::size_t(h)], bits, rx.ix[p], bc6_index_bits(rx.mode));
            }
        }
        history[i % kHistory] = {ep, ix};
        // Fields: the working value has its top bit flipped
        const auto field = [&](unsigned k, unsigned c) {
            const unsigned sh = k == 0 ? shift[0] : shift[1 + c];
            return std::uint64_t(std::uint16_t(ep.e[k][c] ^ 0x8000) >> sh);
        };
        Bits w;
        w.put(kBc6Code[mode][0], kBc6Code[mode][1]);
        const unsigned part = s[31] & 31;
        const Layout& l = kBc6Layout[mode];
        for (std::size_t k = 0; k < l.count; ++k) {
            const Run& run = l.runs[k];
            if (run.ch == 3) w.put(part, 5);
            else w.put(field(run.ep, run.ch) >> run.first, run.len);
        }
        const unsigned anchor = two ? kAnchor2[part] : 0;
        for (unsigned p = 0; p < 16; ++p) {
            const bool short_index = p == 0 || p == anchor;
            const std::uint16_t v = std::uint16_t(std::uint16_t(ix.ix[p]) + (1u << (bits - 1)));
            w.put(v, bits - (short_index ? 1 : 0));
        }
        w.store(out + i * 16);
    }
    return true;
}

}  // namespace detail

// Unpacks `raw` (BC number `codec`: 1 and 3-7) into `out`, whose size gives the block count. The stream carries no
// size: bytes after the last one the lanes need are ignored, a stream that runs out fails.
inline Result decode(const std::uint8_t* raw, std::size_t raw_size, int codec, std::uint8_t* out,
                     std::size_t out_size) {
    using namespace detail;
    Result result;
    const Tables& t = tables();
    if (!t.ok) return result;
    std::size_t block = 0;
    switch (codec) {
    case 1:
    case 4: block = 8; break;
    case 3:
    case 5:
    case 6:
    case 7: block = 16; break;
    default: return result;
    }
    if (out_size == 0 || out_size % block) return result;
    const std::size_t blocks = out_size / block;
    static constexpr std::uint8_t kW1[] = {7, 7, 4, 5, 4, 4, 5, 4, 7, 7, 7, 7};
    static constexpr std::uint8_t kW3[] = {3, 3, 7, 5, 5, 5, 5, 4, 5, 4, 7, 7};
    static constexpr std::uint8_t kW4[] = {7, 7, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5};
    static constexpr std::uint8_t kW5[] = {3, 3, 7, 7, 5, 5, 5, 5, 5, 5, 5, 5};
    static constexpr std::uint8_t kW6[] = {3, 3, 7, 7, 7, 4, 4, 4, 5, 5, 5, 7, 7, 7, 7, 4};
    static constexpr std::uint8_t kW7[] = {3, 3, 7, 7, 7, 7, 7, 6, 6, 4, 5, 7, 7, 7, 7, 4};
    const std::uint8_t* widths = codec == 1 ? kW1 : codec == 3 ? kW3 : codec == 4 ? kW4 : codec == 5 ? kW5
                               : codec == 6 ? kW6 : kW7;
    const int nl = codec >= 6 ? 16 : 12;
    const std::size_t per = codec == 1 || codec == 4 ? 1 : 2;
    const std::size_t stride = std::size_t(nl) * per;
    if (blocks > std::numeric_limits<std::size_t>::max() / stride) return result;
    // The lane scheduler writes every symbol before block reconstruction reads it.
    const std::unique_ptr<std::uint8_t[]> records(new (std::nothrow) std::uint8_t[blocks * stride]);
    if (!records) return result;
    const bool unpacked = nl == 16 ? lanes<16, 2>(t, widths, blocks, raw, raw_size, records.get())
                        : per == 2 ? lanes<12, 2>(t, widths, blocks, raw, raw_size, records.get())
                                   : lanes<12, 1>(t, widths, blocks, raw, raw_size, records.get());
    if (!unpacked) return result;
    if (codec == 7) result.ok = bc7(t, records.get(), stride, blocks, out);
    else if (codec == 6) result.ok = bc6(t, records.get(), stride, blocks, out);
    else result.ok = plain(t, codec, records.get(), stride, blocks, out, block);
    return result;
}

}  // namespace bootytrap::bcpack
