#pragma once
// UTF-8 and wide-string conversion without the Win32 code-page calls. Wide strings are the title's (os/wide.h: UTF-16,
// wchar_t on Windows, char16_t natively). Invalid input becomes U+FFFD, as MultiByteToWideChar and WideCharToMultiByte
// (CP_UTF8, no flags) answer.

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cwctype>
#include <string>
#include <string_view>

#include "os/wide.h"

#if defined(_WIN32)
#include <windows.h>
#endif

namespace rt::os {

namespace text_detail {

constexpr char32_t kReplacement = 0xFFFD;

// Next code point of a wide string; advances i.
inline char32_t next(wstring_view w, std::size_t& i) {
    const char32_t c = char32_t(w[i++]);
    if constexpr (sizeof(wchar) == 2) {
        if (c >= 0xD800 && c <= 0xDBFF) {
            if (i < w.size() && char32_t(w[i]) >= 0xDC00 && char32_t(w[i]) <= 0xDFFF)
                return 0x10000 + ((c - 0xD800) << 10) + (char32_t(w[i++]) - 0xDC00);
            return kReplacement;
        }
        if (c >= 0xDC00 && c <= 0xDFFF) return kReplacement;
    } else if (c > 0x10FFFF || (c >= 0xD800 && c <= 0xDFFF)) {
        return kReplacement;
    }
    return c;
}

inline int utf8_length(char32_t c) { return c < 0x80 ? 1 : c < 0x800 ? 2 : c < 0x10000 ? 3 : 4; }

inline void put_utf8(char32_t c, char* out) {
    switch (utf8_length(c)) {
    case 1: out[0] = char(c); break;
    case 2: out[0] = char(0xC0 | (c >> 6)); out[1] = char(0x80 | (c & 0x3F)); break;
    case 3:
        out[0] = char(0xE0 | (c >> 12)); out[1] = char(0x80 | ((c >> 6) & 0x3F)); out[2] = char(0x80 | (c & 0x3F));
        break;
    default:
        out[0] = char(0xF0 | (c >> 18)); out[1] = char(0x80 | ((c >> 12) & 0x3F));
        out[2] = char(0x80 | ((c >> 6) & 0x3F)); out[3] = char(0x80 | (c & 0x3F));
    }
}

// Next code point of a UTF-8 string; advances i. A malformed sequence yields U+FFFD and skips one byte.
inline char32_t next(std::string_view s, std::size_t& i) {
    const auto b = [&](std::size_t k) { return std::uint8_t(s[k]); };
    const std::uint8_t c = b(i);
    int n = c < 0x80 ? 0 : (c & 0xE0) == 0xC0 ? 1 : (c & 0xF0) == 0xE0 ? 2 : (c & 0xF8) == 0xF0 ? 3 : -1;
    if (n == 0) return char32_t(s[i++]) & 0x7F;
    if (n < 0 || i + std::size_t(n) >= s.size()) {
        ++i;
        return kReplacement;
    }
    char32_t v = c & (0x3F >> n);
    for (int k = 1; k <= n; ++k) {
        if ((b(i + k) & 0xC0) != 0x80) {
            ++i;
            return kReplacement;
        }
        v = (v << 6) | (b(i + k) & 0x3F);
    }
    static constexpr char32_t kMin[4] = {0, 0x80, 0x800, 0x10000};
    if (v < kMin[n] || v > 0x10FFFF || (v >= 0xD800 && v <= 0xDFFF)) {
        ++i;
        return kReplacement;
    }
    i += n + 1;
    return v;
}

inline void put_wide(char32_t c, wstring& out) {
    if constexpr (sizeof(wchar) == 2) {
        if (c >= 0x10000) {
            c -= 0x10000;
            out.push_back(wchar(0xD800 + (c >> 10)));
            out.push_back(wchar(0xDC00 + (c & 0x3FF)));
            return;
        }
    }
    out.push_back(wchar(c));
}

}  // namespace text_detail

inline std::string utf8(wstring_view w) {
    std::string out;
    out.reserve(w.size());
    for (std::size_t i = 0; i < w.size();) {
        const char32_t c = text_detail::next(w, i);
        char buf[4];
        text_detail::put_utf8(c, buf);
        out.append(buf, std::size_t(text_detail::utf8_length(c)));
    }
    return out;
}

inline std::string utf8(const wchar* w) { return w ? utf8(wstring_view(w)) : std::string(); }

inline wstring wide(std::string_view s) {
    wstring out;
    out.reserve(s.size());
    for (std::size_t i = 0; i < s.size();) text_detail::put_wide(text_detail::next(s, i), out);
    return out;
}

// Writes the UTF-8 of a null-terminated wide string into out[cap], always null-terminated (cap > 0); a code point
// that does not fit whole is left out with everything after it. Returns the bytes written, without the null.
inline std::size_t utf8_into(const wchar* w, char* out, std::size_t cap) {
    if (!out || cap == 0) return 0;
    std::size_t n = 0;
    if (w) {
        const wstring_view v(w);
        for (std::size_t i = 0; i < v.size();) {
            const char32_t c = text_detail::next(v, i);
            const std::size_t len = std::size_t(text_detail::utf8_length(c));
            if (n + len + 1 > cap) break;
            text_detail::put_utf8(c, out + n);
            n += len;
        }
    }
    out[n] = '\0';
    return n;
}

// ASCII case-insensitive equality (the title's names: DLLs, exports, format names), narrow or wide.
template <class Char>
inline bool iequals(std::basic_string_view<Char> a, std::basic_string_view<Char> b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        Char x = a[i], y = b[i];
        if (x >= 'A' && x <= 'Z') x = Char(x + 32);
        if (y >= 'A' && y <= 'Z') y = Char(y + 32);
        if (x != y) return false;
    }
    return true;
}
inline bool iequals(rt::os::wstring_view a, rt::os::wstring_view b) { return iequals<rt::os::wchar>(a, b); }

// The user's locale as a BCP 47 name ("en-US"): Windows' user default locale, natively LC_ALL/LC_MESSAGES/LANG
// ("en_US.UTF-8" -> "en-US"). Empty when there is none ("C"/"POSIX").
inline std::string user_locale() {
#if defined(_WIN32)
    wchar_t wide[LOCALE_NAME_MAX_LENGTH] = {};
    if (GetUserDefaultLocaleName(wide, LOCALE_NAME_MAX_LENGTH) <= 0) return {};
    return utf8(std::wstring_view(wide));
#else
    const char* value = nullptr;
    for (const char* name : {"LC_ALL", "LC_MESSAGES", "LANG"})
        if (const char* v = std::getenv(name); v && *v) {
            value = v;
            break;
        }
    if (!value) return {};
    std::string locale(value);
    locale = locale.substr(0, locale.find_first_of(".@"));
    if (locale.empty() || locale == "C" || locale == "POSIX") return {};
    for (char& c : locale)
        if (c == '_') c = '-';
    return locale;
#endif
}

// _wcsicmp over the title's wide strings: Windows' own (the CRT's locale); natively towlower on each UTF-16 unit, which
// folds what the BMP folds and leaves a surrogate pair's units as they are.
inline int wcsicmp(const wchar* a, const wchar* b) {
#if defined(_WIN32)
    return _wcsicmp(a, b);
#else
    for (;; ++a, ++b) {
        const auto x = std::towlower(wint_t(*a)), y = std::towlower(wint_t(*b));
        if (x != y || !*a) return int(x) - int(y);
    }
#endif
}

inline bool iequals(std::string_view a, std::string_view b) {
    if (a.size() != b.size()) return false;
    for (std::size_t i = 0; i < a.size(); ++i) {
        char x = a[i], y = b[i];
        if (x >= 'A' && x <= 'Z') x = char(x + 32);
        if (y >= 'A' && y <= 'Z') y = char(y + 32);
        if (x != y) return false;
    }
    return true;
}

// The title's ANSI code page (the "A" functions' strings): the Windows code page under Wine, UTF-8 natively.
inline std::string ansi(wstring_view w) {
#if defined(_WIN32)
    if (w.empty()) return {};
    const int n = WideCharToMultiByte(CP_ACP, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr);
    std::string out(std::size_t(n > 0 ? n : 0), '\0');
    if (n > 0) WideCharToMultiByte(CP_ACP, 0, w.data(), int(w.size()), out.data(), n, nullptr, nullptr);
    return out;
#else
    return utf8(w);
#endif
}

inline wstring wide_from_ansi(std::string_view s) {
#if defined(_WIN32)
    if (s.empty()) return {};
    const int n = MultiByteToWideChar(CP_ACP, 0, s.data(), int(s.size()), nullptr, 0);
    wstring out(std::size_t(n > 0 ? n : 0), L'\0');
    if (n > 0) MultiByteToWideChar(CP_ACP, 0, s.data(), int(s.size()), out.data(), n);
    return out;
#else
    return wide(s);
#endif
}

}  // namespace rt::os
