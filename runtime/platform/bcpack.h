#pragma once

// BCPack, the DirectStorage compression of BCn block streams (BC1, BC3, BC4, BC5, BC6H, BC7), decoded as the console's
// hardware unpacks it. Originally ported from VIctory (github.com/Marvisak/VIctory, crates/victory-formats/src/bcpack.rs,
// GPL-3.0) at 63bcca4, with its table file: bcpack-tables.bin is VIctory's, unchanged, the format's constant tables (entropy
// models, index rank tables, BC7 control codes, per-format dictionaries). They are part of the format, not our work,
// and the repository's licence does not cover them.
//
// A packed stream has no header. It is 12 or 16 interleaved rANS lanes; each lane is a run of fragments (header byte,
// length, payload) coded with one of 128 static models, and a fixed schedule decides which lane takes the next input
// byte. A lane's state is 32 bits: it takes a byte while below 2^24 and gives a symbol while above. The lanes' symbols
// form one record per block: two back references (to one of the last 256 blocks, or to a per-format dictionary that stands
// in for blocks -1 to -255) and the residuals of the endpoints and indices against them. No Windows dependency.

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
inline constexpr unsigned kRoundBytes = 8;       // input bytes per schedule round
inline constexpr std::size_t kTablesSize =
    kModels * kBuckets * 2 + 256 + 64 + 256 + 64 + 64 + 512 * 2 +
    kDictionary * (6 + 16 + 8 + 32 + 2 + 16 + 4 + 32 + 25 + 33 + 50 + 66);

inline constexpr unsigned char kTableBytes[] = {
    #embed "bcpack-tables.bin"
};

static_assert(sizeof(kTableBytes) == kTablesSize);

// A BC1, BC3, BC4 or BC5 block as one or two 64-bit words of fields. A BC1 word: the two 565 colours in bits 0-31, 16
// 2-bit indices above. A BC4 word: the two endpoints in bits 0-15, 16 3-bit indices above. BC3 is a BC4 word (alpha)
// and a BC1 word, BC5 two BC4 words. Indices are ranks until the block is written (codes2, codes3)
struct Words {
    std::uint64_t w[2]{};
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

    std::uint8_t rank1[256]{}, rank3a[64]{}, rank3c[256]{}, rank4[64]{}, rank5[64]{};
    std::uint16_t ctrl7[512]{};

    // The index symbols' residuals in place: a 2x2 quad's four 2-bit indices (rows 8 bits apart), a pair's two 3-bit
    std::uint16_t quad1[256]{}, quad3c[256]{};

    std::uint8_t pair3a[64]{}, pair4[64]{}, pair5[64]{};
    std::vector<Words> bc1, bc3, bc4, bc5;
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

        for (std::size_t m = 0; m < kModels; ++m) {
            for (auto& f : t->freq[m]) {
                f = u16();
            }

            // Model 16 g + shape has g + 2 buckets; bucket b > 0 holds 2^(b-1) symbols
            const std::size_t used = m / 16 + 2;
            std::uint32_t at = 0;

            for (std::size_t b = 0; b < used; ++b) {
                if (t->freq[m][b] == 0) {
                    return t;
                }

                t->start[m][b] = at;
                at += t->freq[m][b] << (b ? b - 1 : 0);
            }

            if (at != (1u << 16)) {
                return t;
            }

            for (std::size_t b = used; b <= kBuckets; ++b) {
                t->start[m][b] = 1u << 16;
            }
        }

        std::memcpy(t->rank1, p, 256), p += 256;
        std::memcpy(t->rank3a, p, 64), p += 64;
        std::memcpy(t->rank3c, p, 256), p += 256;
        std::memcpy(t->rank4, p, 64), p += 64;
        std::memcpy(t->rank5, p, 64), p += 64;

        for (auto& c : t->ctrl7) {
            c = u16();
        }

        for (int b = 0; b < 256; ++b) {
            t->quad1[b] = std::uint16_t((t->rank1[b] & 15) | ((t->rank1[b] >> 4) << 8));
            t->quad3c[b] = std::uint16_t((t->rank3c[b] & 15) | ((t->rank3c[b] >> 4) << 8));
        }

        for (int b = 0; b < 64; ++b) {
            const auto pair = [](std::uint8_t r) { return std::uint8_t((r & 7) | (((r >> 4) & 7) << 3)); };

            t->pair3a[b] = pair(t->rank3a[b]), t->pair4[b] = pair(t->rank4[b]), t->pair5[b] = pair(t->rank5[b]);
        }

        // Dictionary entries: `ep` endpoint bytes and `ix` index bytes, packed as the blocks' words
        const auto colour = [](const std::uint8_t* e) { return std::uint64_t(((e[0] & 31) << 11) | ((e[1] & 63) << 5) | (e[2] & 31)); };

        const auto word1 = [&](const std::uint8_t* e, const std::uint8_t* x) {
            std::uint64_t w = colour(e) | (colour(e + 3) << 16);

            for (int k = 0; k < 16; ++k) {
                w |= std::uint64_t(x[k] & 3) << (32 + 2 * k);
            }

            return w;
        };

        const auto word4 = [](const std::uint8_t* e, const std::uint8_t* x) {
            std::uint64_t w = std::uint64_t(e[0]) | (std::uint64_t(e[1]) << 8);

            for (int k = 0; k < 16; ++k) {
                w |= std::uint64_t(x[k] & 7) << (16 + 3 * k);
            }

            return w;
        };

        const auto plain = [&](std::vector<Words>& out, int bc, int ep, int ix) {
            out.resize(kDictionary);

            for (Words& v : out) {
                std::uint8_t e[8], x[32];

                for (int k = 0; k < ep; ++k) {
                    e[k] = u8();
                }

                for (int k = 0; k < ix; ++k) {
                    x[k] = u8();
                }

                switch (bc) {
                    case 1: {
                        v.w[0] = word1(e, x);
                        break;
                    }
                    case 3: {
                        v.w[0] = word4(e + 6, x);
                        v.w[1] = word1(e, x + 16);
                        break;
                    }
                    case 4: {
                        v.w[0] = word4(e, x);
                        break;
                    }
                    default: {
                        v.w[0] = word4(e, x);
                        v.w[1] = word4(e + 2, x + 16);
                        break;
                    }
                }
            }
        };

        plain(t->bc1, 1, 6, 16);
        plain(t->bc3, 3, 8, 32);
        plain(t->bc4, 4, 2, 16);
        plain(t->bc5, 5, 4, 32);

        t->bc6.resize(kDictionary);

        for (auto& [ep, ix] : t->bc6) {
            u8();  // the endpoint entry's mode byte plays no part in decoding

            for (auto& row : ep.e) {
                for (auto& v : row) {
                    v = u16();
                }
            }

            ix.mode = u8();

            for (auto& v : ix.ix) {
                v = std::int16_t(u16());
            }
        }

        t->bc7.resize(kDictionary);

        for (auto& [ep, ix] : t->bc7) {
            ep.ctrl = u16();

            for (auto& row : ep.rows) {
                for (auto& v : row) {
                    v = u16();
                }
            }

            ix.bits[0] = u8();
            ix.bits[1] = u8();

            for (auto& set : ix.ix) {
                for (auto& v : set) {
                    v = std::int16_t(u16());
                }
            }
        }

        t->ok = p == kTableBytes + kTablesSize;

        return t;
    }();

    return *t;
}

// For each set of lanes among eight taking a byte: per lane, its place among them, 0x80 for the others
struct Places {
    std::uint64_t p[256];
};

inline const Places& places() {
    static const Places t = [] {
        Places r{};

        for (int b = 0; b < 256; ++b) {
            int n = 0;

            for (int j = 0; j < 8; ++j) {
                r.p[b] |= std::uint64_t((b >> j & 1) ? n++ : 0x80) << (8 * j);
            }
        }

        return r;
    }();

    return t;
}

// `per` symbols per block on every lane into `records` (one record of `nl * per` symbols per block, and room for 32
// bytes more after the last), the input taken in the schedule's order: each round the lanes step in order and take at
// most 8 bytes between them.
//
// A round at a time for all lanes, in AVX2: one vector of 16 words per quantity, the rANS state as its high and low
// words. Within a round only the input bytes couple the lanes: each lane steps on its own state, and its done and
// stall tests read only its own bit. So the round's flow is lane masks: the lanes wanting a byte take consecutive
// bytes in lane order, at most 8, and past that they stall (not when the input ran out). Header and fragment-end steps
// are rare and scalar.
template <int nl, std::size_t per>
inline bool lanes(const Tables& t, const std::uint8_t* widths, std::size_t blocks,
                  const std::uint8_t* __restrict src, std::size_t size, std::uint8_t* __restrict records) {
    // Each lane's model as its buckets, set by the lane's fragment header. cm: (start - 1) ^ 0x8000, which the slot
    // ^ 0x8000 exceeds (signed) exactly from the bucket's start on; unused buckets 0x7fff, past every slot. fq: the
    // frequency. rq: min(65535, 65536 / frequency), whose high product with an offset is the quotient or one less.
    // Bucket 0: start 1, frequency f0 - 1, quotient 0 (rq 0): its offsets are -1 .. f0 - 2
    alignas(32) std::uint16_t cm[9][16], fq[9][16], rq[9][16];
    alignas(32) std::uint16_t tmp_left[16], tmp_latch[16];
    std::uint8_t phase[16] = {}, width[16] = {};
    bool long_length[16] = {};

    for (int j = 0; j < nl; ++j) {
        width[j] = widths[j];
    }

    for (int k = 0; k < 9; ++k) {
        for (int j = 0; j < 16; ++j) {
            cm[k][j] = 0x7fff, fq[k][j] = 1, rq[k][j] = 0;
        }
    }

    const auto set_model = [&](int j, unsigned m) {
        cm[0][j] = 0x8000, fq[0][j] = std::uint16_t(t.freq[m][0] - 1), rq[0][j] = 0;

        for (int k = 1; k < 9; ++k) {
            const bool used = t.start[m][k] < (1u << 16);
            const std::uint32_t f = t.freq[m][k];

            cm[k][j] = used ? std::uint16_t((t.start[m][k] - 1) ^ 0x8000u) : 0x7fff;
            fq[k][j] = used ? std::uint16_t(f) : 1;
            rq[k][j] = used ? std::uint16_t(std::min<std::uint32_t>(0xffff, 0x10000u / f)) : 0;
        }
    };

    const Places& places_of = places();
    const __m256i lane_bit = _mm256_setr_epi16(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384,
                                               std::int16_t(0x8000));

    // a lane mask as words of all ones or zeros
    const auto mv = [&](std::uint32_t bits) {
        return _mm256_cmpeq_epi16(_mm256_and_si256(_mm256_set1_epi16(std::int16_t(bits)), lane_bit), lane_bit);
    };

    const auto V = [](const std::uint16_t* p) { return _mm256_load_si256(reinterpret_cast<const __m256i*>(p)); };
    const __m256i zero = _mm256_setzero_si256(), ones = _mm256_set1_epi16(-1), one = _mm256_set1_epi16(1);
    const __m256i odd = _mm256_set1_epi16(std::int16_t(0xff00));  // each word's high byte
    const __m256i k8000 = _mm256_set1_epi16(std::int16_t(0x8000)), k256 = _mm256_set1_epi16(256);
    // a bucket's first symbol: 0, then 2^(bucket - 1)
    const __m256i base_of = _mm256_broadcastsi128_si256(_mm_setr_epi8(0, 1, 2, 4, 8, 16, 32, 64, char(128), 0, 0, 0, 0, 0, 0, 0));
    // The state's words, the fragment's bytes left (modulo 2^16: `big` lanes have 2^16 more), the latched byte (0
    // with none), the last symbol, and the block's column being assembled with the one before it
    __m256i XH = zero, XL = zero, LF = zero, LT = zero, SYM = zero, COL = zero, PREV = zero;
    const std::uint32_t full = (1u << nl) - 1;
    std::uint32_t S = 0, O = 0, D = 0, L = 0, N = full, P = 0, R = 0, big = 0;
    const std::size_t stride = std::size_t(nl) * per, total = blocks * per;
    std::size_t pos = 0, read = 0;
    std::uint8_t* row = records;
    int idle = 0;

    while (pos < total) {
        // S: the lanes sitting the round out, with a symbol the block already has one of (O & D) or stalled
        const std::uint32_t stepping = ~S & full;
        const std::uint32_t pay = stepping & P;
        const std::uint32_t hdr = stepping & ~P & L;

        if (hdr) {
            _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_left), LF);
            _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_latch), LT);

            for (std::uint32_t m = hdr; m; m &= m - 1) {
                const int j = std::countr_zero(m);
                const std::uint32_t bit = 1u << j;
                const std::uint8_t b = std::uint8_t(tmp_latch[j]);

                tmp_latch[j] = 0;
                L &= ~bit;
                N |= bit;

                if (phase[j] == 0) {
                    set_model(j, unsigned((width[j] - (b >> 6)) * 16 + (b & 15)));
                    R = (b & 0x10) ? R | bit : R & ~bit;
                    long_length[j] = (b & 0x20) != 0;
                    tmp_left[j] = 0;
                    phase[j] = 1;
                } else if (phase[j] == 1) {
                    if (long_length[j]) {
                        tmp_left[j] = b, phase[j] = 2;
                    } else {
                        tmp_left[j] = std::uint16_t(b + 1), phase[j] = 3, P |= bit;
                    }
                } else {
                    const std::uint32_t left = ((std::uint32_t(b) << 8) | tmp_left[j]) + 257;

                    tmp_left[j] = std::uint16_t(left);
                    big = left > 0xffff ? big | bit : big & ~bit;
                    phase[j] = 3;
                    P |= bit;
                }
            }

            LF = V(tmp_left);
            LT = V(tmp_latch);
        }

        if (pay) {
            // What the lanes do, from the state and count as the round finds them, so that the masks do not wait for
            // the round's own vectors: a state below 2^24 takes the latched byte; one above 2^24 gives a symbol,
            // after a byte from 2^16 up (at 2^16 exactly only with a non-zero byte)
            const __m256i low = _mm256_cmpeq_epi16(_mm256_srli_epi16(XH, 8), zero);
            const __m256i xz = _mm256_cmpeq_epi16(XL, zero);
            const __m256i above = _mm256_cmpeq_epi16(_mm256_max_epu16(XH, _mm256_sub_epi16(k256, xz)), XH);
            const __m256i edge = _mm256_and_si256(_mm256_cmpeq_epi16(XH, one), xz);
            const std::uint32_t m1 = std::uint32_t(_mm256_movemask_epi8(_mm256_blendv_epi8(low, above, odd)));
            const std::uint32_t m2 = std::uint32_t(_mm256_movemask_epi8(_mm256_blendv_epi8(_mm256_cmpeq_epi16(XH, zero), edge, odd)));
            const std::uint32_t m3 = std::uint32_t(_mm256_movemask_epi8(
                _mm256_blendv_epi8(_mm256_cmpeq_epi16(LF, zero), _mm256_cmpeq_epi16(LF, one), odd)));
            const std::uint32_t mrd = _pext_u32(m1, 0x55555555u) & L & pay;
            std::uint32_t mdec = pay & ((mrd & ~_pext_u32(m2, 0x55555555u)) | (~mrd & _pext_u32(m1, 0xaaaaaaaau)));

            if (const std::uint32_t e = mrd & _pext_u32(m2, 0xaaaaaaaau)) {
                _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_latch), LT);

                for (std::uint32_t m = e; m; m &= m - 1) {
                    if (tmp_latch[std::countr_zero(m)] == 0) {
                        mdec &= ~(1u << std::countr_zero(m));
                    }
                }
            }

            // the count after the byte: zero from one, or already zero
            std::uint32_t mlz = pay & ((mrd & _pext_u32(m3, 0xaaaaaaaau)) | (~mrd & _pext_u32(m3, 0x55555555u)));

            if (big) {
                // a count that wraps from 0 takes the lane's 2^16; until then its zero is not the end
                big &= ~(mrd & _pext_u32(m3, 0x55555555u));
                mlz &= ~big;
            }

            const __m256i active = mv(pay);
            const __m256i rd = _mm256_and_si256(low, mv(L & pay));
            const __m256i sh = _mm256_blendv_epi8(XH, _mm256_or_si256(_mm256_slli_epi16(XH, 8), _mm256_srli_epi16(XL, 8)), rd);
            const __m256i sl = _mm256_blendv_epi8(XL, _mm256_or_si256(_mm256_slli_epi16(XL, 8), LT), rd);

            LT = _mm256_andnot_si256(rd, LT);
            const __m256i lf = _mm256_add_epi16(LF, rd);
            // a symbol comes out of a state above 2^24: the high word from 256, or 257 with a zero low word
            const __m256i least = _mm256_sub_epi16(k256, _mm256_cmpeq_epi16(sl, zero));
            const __m256i dec = _mm256_and_si256(_mm256_cmpeq_epi16(_mm256_max_epu16(sh, least), sh), active);
            // the slot's bucket: the last whose start is not past it
            const __m256i slot = _mm256_xor_si256(sl, k8000);
            __m256i c = V(cm[0]), f = V(fq[0]), r = V(rq[0]), bucket = zero;

            for (int k = 1; k < 9; ++k) {
                const __m256i ck = V(cm[k]);
                const __m256i in = _mm256_cmpgt_epi16(slot, ck);

                c = _mm256_blendv_epi8(c, ck, in);
                f = _mm256_blendv_epi8(f, V(fq[k]), in);
                r = _mm256_blendv_epi8(r, V(rq[k]), in);
                bucket = _mm256_sub_epi16(bucket, in);
            }

            const __m256i offset = _mm256_add_epi16(_mm256_sub_epi16(slot, c), ones);
            const __m256i neg = _mm256_cmpeq_epi16(offset, ones);  // bucket 0's offset -1; no other reaches 0xffff
            const __m256i q1 = _mm256_mulhi_epu16(offset, r);
            const __m256i rem1 = _mm256_sub_epi16(offset, _mm256_mullo_epi16(q1, f));
            const __m256i more = _mm256_andnot_si256(neg, _mm256_cmpeq_epi16(_mm256_max_epu16(rem1, f), rem1));
            const __m256i q = _mm256_sub_epi16(q1, more), rem = _mm256_sub_epi16(rem1, _mm256_and_si256(f, more));
            // the new state: high word * f + remainder, the carry into the high word (one less for the offset -1)
            const __m256i nl_ = _mm256_add_epi16(_mm256_mullo_epi16(sh, f), rem);
            const __m256i same = _mm256_cmpeq_epi16(_mm256_max_epu16(nl_, rem), nl_);  // no carry
            const __m256i nh = _mm256_add_epi16(_mm256_add_epi16(_mm256_mulhi_epu16(sh, f), same), _mm256_add_epi16(neg, one));
            const __m256i sym = _mm256_add_epi16(_mm256_shuffle_epi8(base_of, bucket), q);

            // decoding: the new state; else s (a fragment end puts back x below, rare)
            XH = _mm256_blendv_epi8(sh, nh, dec);
            XL = _mm256_blendv_epi8(sl, nl_, dec);
            LF = lf;
            SYM = _mm256_blendv_epi8(SYM, sym, dec);
            // a fragment ends where the count is zero and no symbol came; a lane with no byte latched wants one
            // unless it goes on decoding at a zero count
            const std::uint32_t ended = pay & ~mdec & mlz;

            L &= ~mrd;
            N = (N & ~pay) | (pay & ~L & ~(mlz & mdec));
            O |= mdec;

            if (ended) {
                for (std::uint32_t m = ended; m; m &= m - 1) {
                    phase[std::countr_zero(m)] = 0;
                }

                P &= ~ended;

                // the byte read in the ending step does not reach the state: x again (s was x << 8 | byte)
                if (const std::uint32_t back = ended & mrd) {
                    const __m256i bv = mv(back);

                    XL = _mm256_blendv_epi8(XL, _mm256_or_si256(_mm256_srli_epi16(XL, 8), _mm256_slli_epi16(XH, 8)), bv);
                    XH = _mm256_blendv_epi8(XH, _mm256_srli_epi16(XH, 8), bv);
                }

                if (const std::uint32_t zero_x = ended & R) {
                    const __m256i zv = mv(zero_x);

                    XH = _mm256_andnot_si256(zv, XH);
                    XL = _mm256_andnot_si256(zv, XL);
                }
            }
        }

        const std::uint32_t held = O & D;
        const std::uint32_t want = N & ~held;
        // the first 8 wanting lanes take a byte each, the rest stall; with fewer bytes left than that, the first
        // lanes take them and none stalls
        const std::size_t avail = size - read;
        const std::uint32_t get = _pdep_u32(avail >= kRoundBytes ? 0xffu : (1u << avail) - 1, want);
        const std::uint32_t stall = avail >= kRoundBytes ? want ^ get : 0;

        S = held | stall;
        const std::uint32_t rec = O & ~D & ~stall;

        if (rec) {
            COL = _mm256_blendv_epi8(COL, SYM, mv(rec));
        }

        O &= ~rec;
        D |= rec;
        bool moved = rec != 0;

        if (get) {
            // a lane taking a byte holds none (its latch word is 0)
            if (read + 16 <= size) {
                // lane j of `get` takes window byte (set bits of `get` below j); the other lanes' index, 0x80 up,
                // gives 0
                const std::uint64_t i0 = places_of.p[get & 0xff];
                const std::uint64_t i1 = places_of.p[get >> 8] + 0x0101010101010101ull * unsigned(std::popcount(get & 0xff));
                const __m128i bytes = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + read)),
                                                       _mm_set_epi64x(std::int64_t(i1), std::int64_t(i0)));

                LT = _mm256_or_si256(LT, _mm256_cvtepu8_epi16(bytes));
            } else {
                _mm256_store_si256(reinterpret_cast<__m256i*>(tmp_latch), LT);
                std::size_t i = read;

                for (std::uint32_t m = get; m; m &= m - 1) {
                    tmp_latch[std::countr_zero(m)] = src[i++];
                }

                LT = V(tmp_latch);
            }

            read += unsigned(std::popcount(get));
        }

        L |= get;

        if (D == full) {
            ++pos;

            if constexpr (per == 1) {
                const __m256i b = _mm256_packus_epi16(COL, COL);

                _mm_storel_epi64(reinterpret_cast<__m128i*>(row), _mm256_castsi256_si128(b));
                _mm_storel_epi64(reinterpret_cast<__m128i*>(row + 8), _mm256_extracti128_si256(b, 1));
                row += stride;
            } else if (pos % 2) {
                PREV = COL;
            } else {
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(row), _mm256_or_si256(PREV, _mm256_slli_epi16(COL, 8)));
                row += stride;
            }

            D = 0;
            moved = true;
        }

        idle = get || moved ? 0 : idle + 1;

        if (idle > 3) {
            return false;
        }
    }

    return true;
}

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
    if (r == 0) {
        return zero;
    }

    if (r <= i) {
        return history[(i - r) % kHistory];
    }

    return dictionary[r - i - 1];
}

inline void put_le(std::uint8_t* out, std::uint64_t v, int bytes) {
    for (int k = 0; k < bytes; ++k) {
        out[k] = std::uint8_t(v >> (8 * k));
    }
}

// Each field's highest bit
inline constexpr std::uint64_t kTop1 = 0xaaaaaaaa84108410ull, kTop4 = (0x924924924924ull << 16) | 0x8080;

// The fields of `a` and `b` summed, each modulo its width
inline std::uint64_t field_add(std::uint64_t a, std::uint64_t b, std::uint64_t top) {
    return ((a & ~top) + (b & ~top)) ^ ((a ^ b) & top);
}

template <class T>
inline T load(const std::uint8_t* p) {
    T v;

    std::memcpy(&v, p, sizeof v);

    return v;
}

// Zigzag residuals (0, -1, 1, -2, ...), a byte each
inline std::uint64_t zz8(std::uint64_t v) {
    return ((v >> 1) & 0x7f7f7f7f7f7f7f7full) ^ ((v & 0x0101010101010101ull) * 0xff);
}

// 16 2-bit ranks -> BC1 codes (0 2 3 1); 16 3-bit ranks -> BC4 codes (0 2 3 4 5 6 7 1)
inline std::uint64_t codes2(std::uint64_t x) {
    const std::uint64_t hi = (x >> 1) & 0x55555555, lo = x & 0x55555555;

    return ((hi ^ lo) << 1) | hi;
}

inline std::uint64_t codes3(std::uint64_t x) {
    constexpr std::uint64_t low = 0x249249249249ull, high = low << 2;
    const std::uint64_t next = ((x & ~high) + low) ^ (x & high);            // rank + 1 modulo 8
    const std::uint64_t ends = ~((x ^ (x >> 1)) | (x ^ (x >> 2))) & low;  // ranks 0 and 7

    return next ^ ends;
}

// Four quad symbols as 16 2-bit index residuals; eight pair symbols as 16 3-bit ones
inline std::uint64_t quads(const std::uint16_t (&tab)[256], const std::uint8_t* s) {
    return std::uint64_t(tab[s[0]]) | (std::uint64_t(tab[s[1]]) << 4) | (std::uint64_t(tab[s[2]]) << 16) |
           (std::uint64_t(tab[s[3]]) << 20);
}

inline std::uint64_t pairs(const std::uint8_t (&tab)[64], const std::uint8_t* s) {
    std::uint64_t r = 0;

    for (int k = 0; k < 8; ++k) {
        r |= std::uint64_t(tab[s[k] & 63]) << (6 * k);
    }

    return r;
}

template <int bc>
inline void plain(const Tables& t, const std::uint8_t* records, std::size_t blocks, std::uint8_t* out) {
    constexpr bool two = bc == 3 || bc == 5;
    constexpr std::size_t stride = two ? 24 : 12;
    // word 0 and word 1: a BC1 word (colours in the low 32 bits) or a BC4 word (endpoints in the low 16)
    constexpr bool c0 = bc == 1, c1 = bc == 3;
    constexpr std::uint64_t top0 = c0 ? kTop1 : kTop4, top1 = c1 ? kTop1 : kTop4;
    constexpr std::uint64_t ep0 = c0 ? 0xffffffffull : 0xffffull, ep1 = c1 ? 0xffffffffull : 0xffffull;
    const Words* dictionary = (bc == 1 ? t.bc1 : bc == 3 ? t.bc3 : bc == 4 ? t.bc4 : t.bc5).data();
    Words history[kHistory];
    const Words zero{};
    const auto ref = [&](std::size_t i, std::size_t r) {
        return r == 0 ? &zero : r <= i ? &history[(i - r) % kHistory] : &dictionary[r - i - 1];
    };

    const auto write1 = [](std::uint64_t w, std::uint8_t* o) {
        const std::uint64_t v = (w & 0xffffffffull) | (codes2(w >> 32) << 32);

        std::memcpy(o, &v, 8);
    };

    const auto write4 = [](std::uint64_t w, std::uint8_t* o) {
        const std::uint64_t v = ((w & 0xffff) ^ 0x8080) | (codes3(w >> 16) << 16);

        std::memcpy(o, &v, 8);
    };

    for (std::size_t i = 0; i < blocks; ++i) {
        const std::uint8_t* s = records + i * stride;
        std::size_t ep_ref, ix_ref;

        references(s, two, ep_ref, ix_ref);
        Words v;

        if constexpr (bc == 1) {
            // the colour symbols, bytes 2-7, as R0 G0 B0 R1 G1 B1 from the top down
            const std::uint64_t c = _pext_u64(__builtin_bswap64(zz8(load<std::uint64_t>(s))), 0x00001f3f1f1f3f1full);

            v.w[0] = ((c >> 16) | (c << 16 & 0xffff0000ull)) | (quads(t.quad1, s + 8) << 32);
        } else if constexpr (bc == 3) {
            v.w[0] = zz8(load<std::uint16_t>(s + 4)) | (pairs(t.pair3a, s + 6) << 16);
            // colour lanes carry each channel's two endpoints together: bytes 14-19 are R0 R1 G0 G1 B0 B1
            const std::uint64_t c = _pext_u64(__builtin_bswap64(zz8(load<std::uint64_t>(s + 12))), 0x00001f1f3f3f1f1full);

            v.w[1] = _pext_u64(c, 0xf83f03e0ull) | (_pext_u64(c, 0x07c0fc1full) << 16) | (quads(t.quad3c, s + 20) << 32);
        } else if constexpr (bc == 4) {
            v.w[0] = zz8(load<std::uint16_t>(s + 2)) | (pairs(t.pair4, s + 4) << 16);
        } else {
            const std::uint64_t e = zz8(load<std::uint32_t>(s + 4));

            v.w[0] = (e & 0xffff) | (pairs(t.pair5, s + 8) << 16);
            v.w[1] = (e >> 16) | (pairs(t.pair5, s + 16) << 16);
        }

        const Words* er = ref(i, ep_ref);
        const Words* xr = ref(i, ix_ref);

        v.w[0] = field_add(v.w[0], (er->w[0] & ep0) | (xr->w[0] & ~ep0), top0);

        if constexpr (two) {
            v.w[1] = field_add(v.w[1], (er->w[1] & ep1) | (xr->w[1] & ~ep1), top1);
        }

        history[i % kHistory] = v;
        std::uint8_t* o = out + i * (two ? 16 : 8);

        if constexpr (bc == 1) {
            write1(v.w[0], o);
        } else if constexpr (bc == 3) {
            write4(v.w[0], o), write1(v.w[1], o + 8);
        } else if constexpr (bc == 4) {
            write4(v.w[0], o);
        } else {
            write4(v.w[0], o), write4(v.w[1], o + 8);
        }
    }
}

// Little-endian bit writer for one 128-bit block
struct Bits {
    unsigned __int128 bits = 0;
    unsigned at = 0;

    void put(std::uint64_t value, unsigned n) {
        if (at < 128) {
            bits |= static_cast<unsigned __int128>(_bzhi_u64(value, n)) << at;
        }

        at += n;
    }

    void store(std::uint8_t* out) const {
        std::memcpy(out, &bits, 16);
    }
};

// A block's leading bits as a bit gather from up to 32 source bytes: for each of the first 128 block bits, the source
// byte (a: 0-15, b: 16-31, 0x80 none) and its bit. Two byte shuffles, a test of each byte's bit and a movemask give
// 32 block bits at a time
struct BitGather {
    std::uint8_t a[4][32], b[4][32], bit[4][32];
    std::uint8_t length;  // the gathered bits, from the block's bit 0

    constexpr void clear(unsigned at) {
        length = std::uint8_t(at);

        for (unsigned c = 0; c < 4; ++c) {
            for (unsigned k = 0; k < 32; ++k) {
                a[c][k] = 0x80, b[c][k] = 0x80, bit[c][k] = 1;
            }
        }
    }

    // The next block bit from source bit `source` (byte source / 8)
    constexpr void take(unsigned source) {
        const unsigned byte = source / 8, chunk = length / 32, slot = length % 32;

        a[chunk][slot] = std::uint8_t(byte < 16 ? byte : 0x80);
        b[chunk][slot] = std::uint8_t(byte >= 16 ? byte - 16 : 0x80);
        bit[chunk][slot] = std::uint8_t(1u << (source % 8));
        ++length;
    }
};

inline unsigned __int128 gather(const BitGather& g, __m128i bytes0, __m128i bytes1) {
    const __m256i source_a = _mm256_broadcastsi128_si256(bytes0);
    const __m256i source_b = _mm256_broadcastsi128_si256(bytes1);
    const auto row = [](const std::uint8_t* p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); };
    unsigned __int128 r = 0;

    for (unsigned c = 0; c < (g.length + 31u) / 32; ++c) {
        const __m256i bit = row(g.bit[c]);
        const __m256i bytes = _mm256_or_si256(_mm256_shuffle_epi8(source_a, row(g.a[c])),
                                              _mm256_shuffle_epi8(source_b, row(g.b[c])));
        const __m256i set = _mm256_cmpeq_epi8(_mm256_and_si256(bytes, bit), bit);
        const std::uint32_t got = std::uint32_t(_mm256_movemask_epi8(set));

        r |= static_cast<unsigned __int128>(got) << (32 * c);
    }

    return r;
}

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

inline constexpr bool pbits(unsigned mode) { return mode == 0 || mode == 1 || mode == 3 || mode == 6 || mode == 7; }

// Channel precisions: the p-bit is red's lowest bit; rotation swaps alpha with the rotated channel
inline constexpr std::array<std::uint8_t, 4> bc7_precision(std::uint16_t ctrl) {
    const unsigned mode = ctrl & 7, rot = (ctrl >> 3) & 3;
    std::array<std::uint8_t, 4> p = {kBc7Bits[mode][0], kBc7Bits[mode][1], kBc7Bits[mode][2], kBc7Bits[mode][3]};

    if (rot != 0) {
        std::swap(p[3], p[rot - 1]);
    } else if (pbits(mode)) {
        p[0] += 1;
    }

    return p;
}

// Per mode and rotation (control bits 0-4), each endpoint column's residual factor 2^(16 - precision): the residual
// times it is the residual left-aligned (0 for a channel the mode lacks); its negation masks the reference
struct Bc7Factors {
    std::uint16_t f[32][8];
};

inline constexpr Bc7Factors kBc7Factors = [] {
    Bc7Factors r{};

    for (unsigned c = 0; c < 32; ++c) {
        const auto prec = bc7_precision(std::uint16_t(c));

        for (unsigned col = 0; col < 8; ++col) {
            r.f[c][col] = std::uint16_t(1u << (16 - prec[col / 2]));
        }
    }

    return r;
}();

// Zigzag residuals (0, -1, 1, -2, ...) in 16 words
inline __m256i zigzag16(__m256i v) {
    return _mm256_xor_si256(_mm256_srli_epi16(v, 1),
                            _mm256_sub_epi16(_mm256_setzero_si256(), _mm256_and_si256(v, _mm256_set1_epi16(1))));
}

// Eight index bytes as 16 zigzag residuals, two per byte: the odd bits first in bytes 0-5, the even bits first in
// bytes 6 and 7
inline __m256i index_residuals(std::uint64_t bytes) {
    constexpr std::uint64_t kOddFirst = 0x0000ffffffffffffull, kNibbles = 0x0f0f0f0f0f0f0f0full;
    const std::uint64_t even = _pdep_u64(_pext_u64(bytes, 0x5555555555555555ull), kNibbles);
    const std::uint64_t odd = _pdep_u64(_pext_u64(bytes, 0xaaaaaaaaaaaaaaaaull), kNibbles);
    const __m128i pixels = _mm_unpacklo_epi8(_mm_cvtsi64_si128(std::int64_t((odd & kOddFirst) | (even & ~kOddFirst))),
                                             _mm_cvtsi64_si128(std::int64_t((even & kOddFirst) | (odd & ~kOddFirst))));

    return zigzag16(_mm256_cvtepu8_epi16(pixels));
}

// Index residuals plus the reference's indices, both left-aligned to 16 bits at their own widths, back to `bits`
// bits (signed)
inline __m256i add_indices(__m256i cur, unsigned bits, const std::int16_t* ref, unsigned ref_bits) {
    const __m256i c = _mm256_sll_epi16(cur, _mm_cvtsi32_si128(int(16 - bits)));
    const __m256i r = ref_bits == 0 || ref_bits > 16
                          ? _mm256_setzero_si256()
                          : _mm256_sll_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ref)),
                                             _mm_cvtsi32_si128(int(16 - ref_bits)));

    return _mm256_sra_epi16(_mm256_add_epi16(c, r), _mm_cvtsi32_si128(int(16 - bits)));
}

// 16 indices of `bits` each (anchors one bit less) as the index field, low bits first
inline std::uint64_t index_field(__m256i v, unsigned bits, const std::uint8_t (&anchors)[3]) {
    alignas(16) std::uint8_t b8[16];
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

    for (const std::uint8_t a : anchors) {
        if (a != 0xff) {
            keep &= ~(std::uint64_t{1} << (a * bits + bits - 1));
        }
    }

    return _pext_u64(all, keep);
}

// The BC7 header, endpoints and p-bits as a bit gather, per mode, rotation and index selection (control bits 0-5).
// Every precision is at most 8 bits, so a left-aligned endpoint field lies in its word's high byte: the sources are
// the endpoints' high bytes (bytes 0-23, subset-major, R0 R1 G0 G1 B0 B1 A0 A1), the partition (byte 24) and the
// rotation and index selection (byte 25). The mode bit is ORed in
inline constexpr auto kBc7Gather = [] {
    constexpr unsigned kSubsets[8] = {3, 2, 3, 2, 1, 1, 1, 2};
    std::array<BitGather, 64> r{};

    for (unsigned c = 0; c < 64; ++c) {
        const unsigned mode = c & 7, rot = (c >> 3) & 3, ends = 2 * kSubsets[mode];
        const auto prec = bc7_precision(std::uint16_t(c));
        BitGather& g = r[c];

        g.clear(mode + 1);

        const unsigned part_bits = mode == 0 ? 4 : mode == 1 || mode == 2 || mode == 3 || mode == 7 ? 6 : 0;

        for (unsigned j = 0; j < part_bits; ++j) {
            g.take(8 * 24 + j);
        }

        // modes 4 and 5: the rotation, mode 4 then the index selection
        for (unsigned j = 0; j < (mode == 4 ? 3u : mode == 5 ? 2u : 0u); ++j) {
            g.take(8 * 25 + j);
        }

        unsigned order[4] = {0, 1, 2, 3};

        if (rot != 0) {
            std::swap(order[3], order[rot - 1]);
        }

        for (const unsigned ch : order) {
            const unsigned p = prec[ch];

            if (p == 0) {
                continue;
            }

            const unsigned drop = ch == 0 && pbits(mode) ? 1 : 0;

            for (unsigned e = 0; e < ends; ++e) {
                for (unsigned j = 0; j < p - drop; ++j) {
                    g.take(8 * (8 * (e / 2) + 2 * ch + e % 2) + 8 - p + drop + j);
                }
            }
        }

        // the p-bits: the lowest bit of red's field, per subset from R0 (mode 1) or per endpoint
        if (pbits(mode)) {
            for (unsigned e = 0; e < ends; e += mode == 1 ? 2 : 1) {
                g.take(8 * (8 * (e / 2) + e % 2) + 8 - prec[0]);
            }
        }
    }

    return r;
}();

inline void bc7_pack(const Bc7Ep& ep, const Bc7Ix& ix, std::uint8_t* out) {
    const unsigned ctrl = ep.ctrl, mode = ctrl & 7, subsets = (ctrl & 0xff) >> 6, part = (ctrl >> 8) & 63;
    const auto high = [&](unsigned row) {
        return _mm_srli_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ep.rows[row])), 8);
    };

    const __m128i row01 = _mm_packus_epi16(high(0), high(1));
    const __m128i row2 = _mm_packus_epi16(high(2), _mm_setzero_si128());
    const BitGather& g = kBc7Gather[ctrl & 63];
    Bits w;

    w.bits = gather(g, row01, _mm_insert_epi16(row2, int(part | (((ctrl >> 3) & 7) << 8)), 4)) | (1u << mode);
    w.at = g.length;

    std::uint8_t anchors[3] = {0, 0xff, 0xff};

    if (subsets == 2) {
        anchors[1] = kAnchor2[part];
    }

    if (subsets == 3) {
        anchors[1] = kAnchor3a[part], anchors[2] = kAnchor3b[part];
    }

    const auto indices = [&](int set) {
        const unsigned bits = ix.bits[set];

        if (bits == 0) {
            return;
        }

        unsigned n = 16 * bits;

        for (const std::uint8_t a : anchors) {
            n -= a != 0xff ? 1 : 0;
        }

        w.put(index_field(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(ix.ix[set])), bits, anchors), n);
    };

    if (mode == 4) {
        indices(1), indices(0);
    } else if (mode == 5) {
        indices(0), indices(1);
    } else {
        indices(0);
    }

    w.store(out);
}

inline bool bc7(const Tables& t, const std::uint8_t* records, std::size_t stride, std::size_t blocks,
                     std::uint8_t* out) {
    using Entry = std::pair<Bc7Ep, Bc7Ix>;

    std::vector<Entry> history(kHistory);
    const Entry zero{};

    for (std::size_t i = 0; i < blocks; ++i) {
        const std::uint8_t* s = records + i * stride;
        std::size_t ep_ref, ix_ref;

        references(s, true, ep_ref, ix_ref);
        const std::uint16_t ctrl = t.ctrl7[(std::size_t(s[31] & 15) << 5) | std::size_t(s[30] & 31)];

        if (ctrl == 0) {
            return false;
        }

        const unsigned mode = ctrl & 7, subsets = (ctrl & 0xff) >> 6;
        const bool three = subsets == 3;

        // The block is built in its history slot: no reference points there (references reach 1 to 255 back)
        auto& [ep, ix] = history[i % kHistory];
        const Bc7Ep& r = pick(i, ep_ref, history, t.bc7, zero).first;
        const Bc7Ix& rx = pick(i, ix_ref, history, t.bc7, zero).second;

        // The stored residuals: rows 0 and 1 are bytes 4-19, row 2 bytes 20 and 21; with three subsets bytes 10, 11,
        // 18 and 19 are row 2's G and B instead of rows 0 and 1's A
        const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s));
        const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s + 16));
        const __m128i rows01 = _mm_alignr_epi8(hi, lo, 4);
        const __m128i not_alpha = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, 0, 0, -1, -1, -1, -1, -1, -1, 0, 0);
        __m128i row2 = _mm_shuffle_epi8(hi, _mm_setr_epi8(4, 5, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1,
                                                          -1));
        __m128i stored01 = rows01;

        if (three) {
            stored01 = _mm_and_si128(rows01, not_alpha);
            row2 = _mm_or_si128(row2, _mm_shuffle_epi8(rows01, _mm_setr_epi8(-1, -1, 6, 7, 14, 15, -1, -1, -1, -1, -1,
                                                                             -1, -1, -1, -1, -1)));
        }

        // Endpoint: the reference masked to the precision plus the zigzag residual times 2^(16 - precision); a
        // subset the reference lacks takes its subset 0, and rows past the block's subsets stay 0
        const __m128i factor = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kBc7Factors.f[ctrl & 31]));
        const __m256i factor01 = _mm256_broadcastsi128_si256(factor);
        const unsigned common = std::min(subsets, unsigned((r.ctrl & 0xff) >> 6));
        const auto row_of = [&](unsigned row) {
            return _mm_loadu_si128(reinterpret_cast<const __m128i*>(r.rows[row < common ? row : 0]));
        };

        const __m256i z01 = zigzag16(_mm256_cvtepu8_epi16(stored01));
        const __m256i z2 = zigzag16(_mm256_cvtepu8_epi16(row2));
        const __m256i base01 = _mm256_set_m128i(row_of(1), row_of(0));
        const __m256i base2 = _mm256_castsi128_si256(row_of(2));
        const __m256i mask01 = _mm256_sub_epi16(_mm256_setzero_si256(), factor01);
        const __m256i live01 = _mm256_set_m128i(_mm_set1_epi16(subsets > 1 ? -1 : 0),
                                                _mm_set1_epi16(subsets > 0 ? -1 : 0));
        const __m256i ep01 = _mm256_add_epi16(_mm256_and_si256(base01, mask01), _mm256_mullo_epi16(z01, factor01));
        const __m256i ep2 = _mm256_add_epi16(_mm256_and_si256(base2, mask01), _mm256_mullo_epi16(z2, factor01));

        ep.ctrl = ctrl;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ep.rows[0]), _mm256_and_si256(ep01, live01));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(ep.rows[2]),
                         three ? _mm256_castsi256_si128(ep2) : _mm_setzero_si128());

        ix.bits[0] = kBc7Index[mode][0], ix.bits[1] = kBc7Index[mode][1];
        // A set's eight index bytes: set 0 22-29, set 1 12-17 and 20-21
        const std::uint64_t index_bytes[2] = {
            load<std::uint64_t>(s + 22),
            load<std::uint32_t>(s + 12) | (std::uint64_t(load<std::uint16_t>(s + 16)) << 32) |
                (std::uint64_t(load<std::uint16_t>(s + 20)) << 48),
        };

        for (int set = 0; set < 2; ++set) {
            const unsigned bits = ix.bits[set];

            if (bits == 0) {
                continue;
            }

            const __m256i sum = add_indices(index_residuals(index_bytes[set]), bits, rx.ix[set], rx.bits[set]);

            _mm256_storeu_si256(reinterpret_cast<__m256i*>(ix.ix[set]), sum);
        }

        bc7_pack(ep, ix, out + i * 16);
    }

    return true;
}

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

// The BC6H header as a bit gather, per mode: the sources are the endpoints' words with the top bit flipped (bytes
// 0-23, endpoint-major) and the partition (byte 24); the fields' shifts are in the bit numbers. The mode code is ORed in
inline constexpr auto kBc6Gather = [] {
    std::array<BitGather, 15> r{};

    for (unsigned mode = 1; mode < 15; ++mode) {
        BitGather& g = r[mode];

        g.clear(kBc6Code[mode][1]);

        for (std::size_t k = 0; k < kBc6Layout[mode].count; ++k) {
            const Run& run = kBc6Layout[mode].runs[k];

            if (run.ch == 3) {
                for (unsigned j = 0; j < 5; ++j) {
                    g.take(192 + j);
                }

                continue;
            }

            const unsigned shift = 16u - (run.ep == 0 ? kBc6Bits[mode][0] : kBc6Bits[mode][1 + run.ch]);
            const unsigned field = 3u * run.ep + run.ch;

            for (unsigned j = 0; j < run.len; ++j) {
                g.take(16 * field + shift + run.first + j);
            }
        }
    }

    return r;
}();

inline std::uint8_t bc6_index_bits(std::uint8_t mode) { return mode >= 1 && mode <= 10 ? 3 : mode >= 11 && mode <= 14 ? 4 : 0; }

inline bool bc6(const Tables& t, const std::uint8_t* records, std::size_t stride, std::size_t blocks,
                std::uint8_t* out) {
    using Entry = std::pair<Bc6Ep, Bc6Ix>;

    std::vector<Entry> history(kHistory);
    Entry zero{};

    zero.second.mode = 11;
    const auto z = [](std::uint16_t v) { return std::uint16_t((v >> 1) ^ ((v & 1) ? 0xffffu : 0u)); };
    // Two symbols' bits interleaved, the first on the even bits
    const auto wide = [](std::uint8_t a, std::uint8_t b) {
        return std::uint16_t(_pdep_u32(a, 0x5555) | _pdep_u32(b, 0xaaaa));
    };

    for (std::size_t i = 0; i < blocks; ++i) {
        const std::uint8_t* s = records + i * stride;
        std::size_t ep_ref, ix_ref;

        references(s, true, ep_ref, ix_ref);
        const std::uint8_t mode = std::uint8_t(s[30] + 1);

        if (mode < 1 || mode > 14) {
            return false;  // BC6H mode out of range
        }

        const bool two = mode < 11;
        unsigned shift[4];

        for (int k = 0; k < 4; ++k) {
            shift[k] = 16u - kBc6Bits[mode][k];
        }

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

        for (int c = 0; c < 3; ++c) {
            ep.e[0][c] = std::uint16_t((r.e[0][c] + (e0[c] << shift[0])) & mask(shift[0]));
        }

        const std::uint16_t* res[3] = {e1, e2, e3};

        for (int k = 0; k < (two ? 3 : 1); ++k) {
            for (int c = 0; c < 3; ++c) {
                ep.e[k + 1][c] = std::uint16_t((r.e[k + 1][c] + (res[k][c] << shift[1 + c])) & mask(shift[1 + c]));
            }
        }

        if (!two) {
            for (int c = 0; c < 3; ++c) {
                ep.e[2][c] = std::uint16_t((ep.e[0][c] >> shift[0]) << shift[1]);
            }

            for (int c = 0; c < 3; ++c) {
                ep.e[3][c] = ep.e[1][c];
            }
        }

        const Bc6Ix& rx = pick(i, ix_ref, history, t.bc6, zero).second;
        const std::uint8_t bits = bc6_index_bits(mode);
        const __m256i residuals = index_residuals(load<std::uint64_t>(s + 22));
        const __m256i indices = add_indices(residuals, bits, rx.ix, bc6_index_bits(rx.mode));
        Entry& slot = history[i % kHistory];

        slot.first = ep;
        slot.second.mode = mode;
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(slot.second.ix), indices);

        // The header: the endpoints' words with the top bit flipped and the partition, gathered bit by bit
        const unsigned part = s[31] & 31;
        const __m128i flip = _mm_set1_epi16(std::int16_t(0x8000));
        const __m128i words0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(ep.e[0])), flip);
        const __m128i words8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(ep.e[2] + 2));
        const __m128i words1 = _mm_insert_epi16(_mm_xor_si128(words8, flip), int(part), 4);
        Bits w;

        w.bits = gather(kBc6Gather[mode], words0, words1);
        w.bits |= kBc6Code[mode][0];
        w.at = kBc6Gather[mode].length;

        // Indices biased to unsigned; the first and the second subset's anchor one bit short
        const std::uint8_t anchors[3] = {0, two ? kAnchor2[part] : std::uint8_t(0xff), 0xff};
        const __m256i biased = _mm256_add_epi16(indices, _mm256_set1_epi16(std::int16_t(1 << (bits - 1))));

        w.put(index_field(biased, bits, anchors), 16 * bits - (two ? 2 : 1));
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

    if (!t.ok) {
        return result;
    }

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

    if (out_size == 0 || out_size % block) {
        return result;
    }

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

    if (blocks > (std::numeric_limits<std::size_t>::max() - 32) / stride) {
        return result;
    }

    // The lane scheduler writes every symbol before block reconstruction reads it.
    const std::unique_ptr<std::uint8_t[]> records(new (std::nothrow) std::uint8_t[blocks * stride + 32]);

    if (!records) {
        return result;
    }

    const bool unpacked = nl == 16 ? lanes<16, 2>(t, widths, blocks, raw, raw_size, records.get())
                        : per == 2 ? lanes<12, 2>(t, widths, blocks, raw, raw_size, records.get())
                                   : lanes<12, 1>(t, widths, blocks, raw, raw_size, records.get());

    if (!unpacked) {
        return result;
    }

    if (codec == 7) {
        result.ok = bc7(t, records.get(), stride, blocks, out);
    } else if (codec == 6) {
        result.ok = bc6(t, records.get(), stride, blocks, out);
    } else {
        if (codec == 1) {
            plain<1>(t, records.get(), blocks, out);
        } else if (codec == 3) {
            plain<3>(t, records.get(), blocks, out);
        } else if (codec == 4) {
            plain<4>(t, records.get(), blocks, out);
        } else {
            plain<5>(t, records.get(), blocks, out);
        }

        result.ok = true;
    }

    return result;
}

}  // namespace bootytrap::bcpack
