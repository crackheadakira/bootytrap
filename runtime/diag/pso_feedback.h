// Pipeline creation by cache outcome, for the performance log (diag/perf_overlay.cpp's "perf: pipelines" line): the
// driver's VkPipelineCreationFeedback on every pipeline the runtime creates for the title, per kind, with the creation
// time the driver measured. RADV flags a hit only in the application cache (the runtime's VkPipelineCache): a pipeline
// its disk cache gives back counts as not cached, so the time tells a disk load (well under a ms) from a compile.
#pragma once

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include <atomic>
#include <cstdint>

namespace bootytrap::pso_feedback {

// compute: an FSPX program's pipeline; library: a graphics pipeline library part; link: a fast link of parts;
// whole: a complete graphics pipeline (the optimised one in place of a fast link, or one built without libraries)
enum Kind : int { compute, library, link, whole, kCount };
inline constexpr const char* kNames[kCount] = {"compute", "library", "link", "whole"};

struct Totals {
    std::atomic<std::int64_t> hit{0}, miss{0}, hit_ns{0}, miss_ns{0};
};
inline Totals totals[kCount];

// On the stack of one create call: chain() it into the create info, note() after the call
struct Probe {
    VkPipelineCreationFeedback feedback{};
    VkPipelineCreationFeedbackCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO};

    Probe() { info.pPipelineCreationFeedback = &feedback; }
    Probe(const Probe&) = delete;
    Probe& operator=(const Probe&) = delete;

    template <class CreateInfo>
    void chain(CreateInfo& create) {
        info.pNext = create.pNext;
        create.pNext = &info;
    }

    void note(Kind k) {
        if (!(feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT)) return;
        const bool hit = feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_APPLICATION_PIPELINE_CACHE_HIT_BIT;
        Totals& t = totals[k];
        (hit ? t.hit : t.miss).fetch_add(1, std::memory_order_relaxed);
        (hit ? t.hit_ns : t.miss_ns).fetch_add(std::int64_t(feedback.duration), std::memory_order_relaxed);
    }
};

}  // namespace bootytrap::pso_feedback
