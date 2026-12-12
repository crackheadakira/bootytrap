#pragma once

// Coarse CPU sections for the run summary (run_report.h): BT_SECTION("name") times the rest of its scope into a
// named total (time and count), two clock reads per scope. Only around coarse work, tens of scopes per frame:
// per-call detail belongs to a perf run of the frame pointer build (launcher play --profile perf).

#include "diag/tracy.h"
#include <atomic>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>

#include "core/overlay_stats.h"

namespace bootytrap::prof {

struct Section {
    const char* name;
    std::atomic<std::int64_t> ns{0};
    std::atomic<std::uint64_t> count{0};
    std::atomic<std::int64_t> max_ns{0};
    explicit Section(const char* n) : name(n) {}
};

struct SectionList {
    std::mutex mutex;
    std::deque<Section> list;
};

inline SectionList& sections() {
    static SectionList s;
    return s;
}

inline Section& section(const char* name) {
    SectionList& s = sections();
    std::lock_guard lock(s.mutex);
    for (Section& x : s.list)
        if (!std::strcmp(x.name, name)) return x;
    return s.list.emplace_back(name);
}

class Scope {
public:
    explicit Scope(Section& s) : section_(s), start_(stats::now_ns()) {}
    ~Scope() {
        const std::int64_t ns = stats::now_ns() - start_;
        section_.ns.fetch_add(ns, std::memory_order_relaxed);
        section_.count.fetch_add(1, std::memory_order_relaxed);
        for (std::int64_t m = section_.max_ns.load(std::memory_order_relaxed); ns > m;)
            if (section_.max_ns.compare_exchange_weak(m, ns, std::memory_order_relaxed)) break;
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    Section& section_;
    std::int64_t start_;
};

}  // namespace bootytrap::prof

#define BT_SECTION_CAT2(a, b) a##b
#define BT_SECTION_CAT(a, b) BT_SECTION_CAT2(a, b)
// Also a Tracy zone of the same name (diag/tracy.h), when Tracy is built in
#if defined(TRACY_ENABLE)
#define BT_SECTION_TRACY(name) ZoneNamedN(BT_SECTION_CAT(bt_tracy_, __LINE__), name, true)
#else
#define BT_SECTION_TRACY(name)
#endif
#define BT_SECTION(name)                                                                              \
    BT_SECTION_TRACY(name);                                                                           \
    static ::bootytrap::prof::Section& BT_SECTION_CAT(bt_section_, __LINE__) = ::bootytrap::prof::section(name); \
    ::bootytrap::prof::Scope BT_SECTION_CAT(bt_scope_, __LINE__)(BT_SECTION_CAT(bt_section_, __LINE__))
