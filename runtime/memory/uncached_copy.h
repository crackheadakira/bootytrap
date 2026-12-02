#pragma once

#include <immintrin.h>

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace bootytrap {

// A copy out of memory the CPU maps uncached or write-combined (VRAM slabs over the BAR): memcpy's ordinary loads
// each wait for the bus there (~10 MB/s, sp460: the descriptor heap shadow refresh), streaming loads fetch whole
// 64-byte lines. Plain memcpy for what is not 32-byte aligned at either end.
inline void copy_from_uncached(void* dst, const void* src, std::size_t bytes) {
    auto* d = static_cast<std::uint8_t*>(dst);
    auto* s = static_cast<const std::uint8_t*>(src);
    const std::size_t head = (32 - (reinterpret_cast<std::uintptr_t>(s) & 31)) & 31;
    if (head >= bytes) {
        std::memcpy(d, s, bytes);
        return;
    }
    std::memcpy(d, s, head);
    d += head, s += head, bytes -= head;
    _mm_mfence();
    for (; bytes >= 128; d += 128, s += 128, bytes -= 128) {
        const __m256i a = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(s));
        const __m256i b = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(s + 32));
        const __m256i c = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(s + 64));
        const __m256i e = _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(s + 96));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d), a);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 32), b);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 64), c);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d + 96), e);
    }
    for (; bytes >= 32; d += 32, s += 32, bytes -= 32)
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(d),
                            _mm256_stream_load_si256(reinterpret_cast<const __m256i*>(s)));
    if (bytes) std::memcpy(d, s, bytes);
}

}  // namespace bootytrap
