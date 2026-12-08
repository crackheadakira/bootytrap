#pragma once
// Wide strings as the title has them: UTF-16 code units, 2 bytes. On Windows that is wchar_t; natively wchar_t is 4
// bytes, so the runtime's title-facing strings use these instead, and RT_W("...") makes a literal of the right type.

#include <string>
#include <string_view>

namespace rt::os {

#if defined(_WIN32)
using wchar = wchar_t;
#define RT_W(text) L##text
#else
using wchar = char16_t;
#define RT_W(text) u##text
#endif
static_assert(sizeof(wchar) == 2, "the title's wide strings are UTF-16");

using wstring = std::basic_string<wchar>;
using wstring_view = std::basic_string_view<wchar>;

}  // namespace rt::os
