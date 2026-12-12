// Descriptors: placed descriptor heaps, image and sampler descriptors, the bindless registry, view creation.
#include <cstring>
#include "diag/tracy.h"
#include "os/fault.h"
#include "d3d12/vk/device.h"
#include "core/overlay_stats.h"
#include "diag/copy_ledger.h"
#include "memory/uncached_copy.h"

namespace rt::d3d12 {
namespace vkd {
std::uint32_t DeviceState::register_border_color(bool is_int, const void* components) {
    std::lock_guard lock(descriptor_mutex);
    ZoneScopedN("descriptor lock held");
    ZoneText(__func__, std::strlen(__func__));
    CustomBorderColor entry{};
    entry.is_int = is_int;
    std::memcpy(&entry.value, components, sizeof(entry.value));
    for (std::size_t i = 0; i < border_color_table.size(); ++i) {
        if (border_color_table[i] == entry) return std::uint32_t(i);
    }
    if (border_color_table.size() >= 4000) {
        log_once("custom sampler border colour table is full (4000 entries); clamping index",
                 int(border_color_table.size()));
        return 3999;
    }
    const std::uint32_t idx = std::uint32_t(border_color_table.size());
    border_color_table.push_back(entry);
    return idx;
}

int DeviceState::numeric_class(VkFormat format) {
    switch (format) {
    case VK_FORMAT_R8_UINT:
    case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32B32A32_UINT:
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: return 1;
    case VK_FORMAT_R8_SINT:
    case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R16G16B16A16_SINT:
    case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R32G32B32A32_SINT: return 2;
    default: return 0;
    }
}

void DeviceState::release(const ImageEntry& entry) {  // descriptor_mutex held
    const std::uint64_t slot_handle =
        (static_cast<std::uint64_t>(entry.dimension) << 32) | static_cast<std::uint64_t>(entry.index);
    static auto& indexed = bootytrap::stats::named("bindless.images");
    static auto& raw_only = bootytrap::stats::named("bindless.raw_only");
    (entry.index ? indexed : raw_only).fetch_sub(1, std::memory_order_relaxed);
    if (entry.index)  // 0: a raw-only view kept while set 0 was full (bind_image), it has no index to return
        context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::bindless_slot, slot_handle);
    context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::image_view, entry.sampled);
    if (entry.storage) context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::image_view, entry.storage);
    if (entry.storage64)
        context->defer_destroy(bootytrap::DeferredDeletionQueue::Kind::image_view, entry.storage64);
}

// DEBUG: when set 0 is full (the 1st, 1,000th and 100,000th time; hash ABI only), what fills it: entries per texture
// address, the textures with the most entries, and whether each is still a live resource and what kind. sp605's census
// showed the open world's live views simply outnumber it (freed views are reused at once). descriptor_mutex held.
void DeviceState::report_full_bindless() {
    static std::uint64_t calls = 0;
    ++calls;
    if (calls != 1 && calls != 1000 && calls != 100000) return;
    std::map<std::uint64_t, std::size_t> per_address;
    for (const auto& [address, key] : image_keys) ++per_address[address];
    std::vector<std::pair<std::size_t, std::uint64_t>> top;
    std::size_t one = 0, few = 0, many = 0;
    for (const auto& [address, n] : per_address) {
        top.push_back({n, address});
        (n == 1 ? one : n <= 4 ? few : many) += 1;
    }
    std::sort(top.rbegin(), top.rend());
    std::size_t live = 0;
    std::string lines;
    {
        std::lock_guard ids(g_image_ids_mutex);
        live = g_image_ids.size();
        for (std::size_t i = 0; i < top.size() && i < 16; ++i) {
            const auto it = g_image_ids.find(top[i].second);
            char line[256];
            if (it == g_image_ids.end()) {
                std::snprintf(line, sizeof(line), "\n    0x%llx: %zu entries, NO live resource",
                              (unsigned long long)top[i].second, top[i].first);
            } else {
                const Resource* r = Resource::from<Resource>(it->second);
                const D3D12_RESOURCE_DESC d = it->second->GetDesc();
                std::snprintf(line, sizeof(line), "\n    0x%llx: %zu entries, %llux%u x%u mips %u format %d, %s%s",
                              (unsigned long long)top[i].second, top[i].first, (unsigned long long)d.Width, d.Height,
                              unsigned(d.DepthOrArraySize), unsigned(d.MipLevels), int(d.Format),
                              r && r->sparse_image() ? "sparse" : "dense",
                              r && const_cast<Resource*>(r)->GetGPUVirtualAddress() ? " (title VA)" : "");
            }
            lines += line;
        }
    }
    std::size_t dead = 0;
    {
        std::lock_guard ids(g_image_ids_mutex);
        for (const auto& [address, n] : per_address) dead += g_image_ids.count(address) ? 0 : 1;
    }
    BT_INFO("d3d12", "bindless full (%llu): %zu entries over %zu texture addresses (%zu with 1 entry, %zu with 2-4, %zu "
            "with more), %zu of those addresses have no live resource; %zu live image resources; most entries:%s\n",
            (unsigned long long)calls, image_entries.size(), per_address.size(), one, few, many, dead, live,
            lines.c_str());
}

bool DeviceState::bind_image(const bootytrap::gfx10::ImageWords& words, const bootytrap::gfx10::Image& image, VkImage vk_image,
                             VkFormat image_format, VkImageAspectFlags aspects, bool storage,
                             bool allow_channel_cast, bool r9g9b9e5_as_r32_uint, bool e5_views) {
    namespace g = bootytrap::gfx10;
    std::lock_guard lock(descriptor_mutex);
    ZoneScopedN("descriptor lock held");
    ZoneText(__func__, std::strlen(__func__));
    if (!bindless) return false;
    const auto existing = image_entries.find(words);
    if (existing != image_entries.end() && (existing->second.storage || !storage)) return true;

    bootytrap::ImageDimension dimension;
    switch (image.type) {
    case g::ImageType::image_2d: dimension = bootytrap::ImageDimension::dim_2d; break;
    case g::ImageType::image_2d_array:
    case g::ImageType::cube: dimension = bootytrap::ImageDimension::dim_2d_array; break;
    case g::ImageType::image_3d: dimension = bootytrap::ImageDimension::dim_3d; break;
    case g::ImageType::image_1d: dimension = bootytrap::ImageDimension::dim_1d; break;
    case g::ImageType::image_2d_msaa: dimension = bootytrap::ImageDimension::dim_2d_ms; break;
    case g::ImageType::image_2d_msaa_array: dimension = bootytrap::ImageDimension::dim_2d_ms_array; break;
    default:
        log_once("set 0 has no array for this image type:", int(image.type));
        return false;
    }
    const bool depth_or_stencil = (aspects & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;
    if (storage && depth_or_stencil) {
        log_once("storage view not supported for depth-stencil image format:", int(image_format));
        return false;
    }
    // A T# of 8_UINT on a depth-stencil image is a view of its stencil plane (image_descriptor, D3D-75). Vulkan
    // views it in the image's own format with the stencil aspect, and returns the value in R, as a T# whose
    // format is 8_UINT reads it from X.
    const bool stencil = (aspects & VK_IMAGE_ASPECT_STENCIL_BIT) && image.format == g::stencil_format;
    const VkFormat logical_format = r9g9b9e5_as_r32_uint ? VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 : image_format;
    VkFormat view_format =
        stencil ? image_format : g::vulkan_view_format(logical_format, image.format, allow_channel_cast);
    if (view_format == VK_FORMAT_UNDEFINED && e5_views && !storage &&
        image.format == g::format_from_vulkan(VK_FORMAT_E5B9G9R9_UFLOAT_PACK32))
        view_format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
    VkFormat channels_format = view_format;  // whose channels the T#'s swizzle selects from
    if (view_format == VK_FORMAT_UNDEFINED) {  // a 96-bit texture's T# names RGB32; its image is RGBA32
        view_format = rgb96_view_format(image_format, image.format);
        channels_format = rgb96_named_format(view_format);
    }
    if (view_format == VK_FORMAT_UNDEFINED ||
        (depth_or_stencil && !g::is_depth_stencil_format(view_format))) {
        log_once("no Vulkan view format for the GFX10 format of a view:", int(image.format));
        return false;
    }
    const unsigned sampled_class = g::multisampled(image.type) ? numeric_class(view_format) : 0;
    if (g::multisampled(image.type) && !bindless->supports_ms_class(sampled_class)) {
        log_once("set 0 has no multisample binding for this numeric class:", int(sampled_class));
        return false;
    }
    auto& vk = context->vk;
    VkImageViewCreateInfo view_info{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view_info.image = vk_image;
    view_info.viewType = g::vulkan_view_type(image.type);
    view_info.format = view_format;
    VkImageViewUsageCreateInfo sampled_usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
    if (r9g9b9e5_as_r32_uint || (e5_views && view_format == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32)) {
        sampled_usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        view_info.pNext = &sampled_usage;
    }
    auto swizzle = image.swizzle;
    VkImageViewMinLodCreateInfoEXT clamp{VK_STRUCTURE_TYPE_IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT};
    const bool supports_lod_clamp = image.type == g::ImageType::image_1d || image.type == g::ImageType::image_2d ||
                                    image.type == g::ImageType::image_2d_array || image.type == g::ImageType::cube ||
                                    image.type == g::ImageType::image_3d;
    if (!storage && supports_lod_clamp && (aspects & VK_IMAGE_ASPECT_COLOR_BIT)) {
        // Use the clamp in the T# itself: views with identical keys must sample identically.
        clamp.minLod = g::image_min_lod(words);
        if (clamp.minLod > float(image.first_mip + image.mip_count - 1)) {
            // The accessible mip set is empty. Keep the dimensions and constant/missing channels.
            for (auto& channel : swizzle)
                if (channel != g::select_one) channel = g::select_zero;
        } else if (clamp.minLod > float(image.first_mip)) {
            if (!info.image_view_min_lod) {
                log_once("SRV requires VK_EXT_image_view_min_lod; first mip", int(image.first_mip));
                return false;
            }
            clamp.pNext = view_info.pNext;
            view_info.pNext = &clamp;
        }
    }
    view_info.components = g::vulkan_swizzle(swizzle, channels_format);
    // The cast: MSVC's enums are ints, and it rejects int to VkImageAspectFlags in braces as narrowing.
    view_info.subresourceRange = {
        VkImageAspectFlags(stencil                                   ? VK_IMAGE_ASPECT_STENCIL_BIT
                           : (aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                                   : VK_IMAGE_ASPECT_COLOR_BIT),
        image.first_mip, image.mip_count, image.first_layer, image.layer_count};
    using OwnedView = bootytrap::UniqueVkDeviceHandle<VkImageView>;
    const auto create_view = [&](const VkImageViewCreateInfo& create) -> OwnedView {
        VkImageView view = VK_NULL_HANDLE;
        if (vk.vkCreateImageView(info.device, &create, nullptr, &view) != VK_SUCCESS) return {};
        return {info.device, vk.vkDestroyImageView, view};
    };
    auto sampled = create_view(view_info);
    if (!sampled) return false;
    OwnedView storage_view, storage64_view;
    bootytrap::StorageViews views{};
    if (storage) {
        VkImageViewCreateInfo storage_info = view_info;
        storage_info.components = {};
        VkImageViewUsageCreateInfo storage_usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
        const VkFormat storage_format = r9g9b9e5_as_r32_uint ? VK_FORMAT_R32_UINT : srgb_storage_format(view_format);
        if (r9g9b9e5_as_r32_uint || storage_format != view_format) {
            storage_info.format = storage_format;
            storage_usage.usage = VK_IMAGE_USAGE_STORAGE_BIT;
            storage_info.pNext = &storage_usage;
        }
        storage_view = create_view(storage_info);
        if (!storage_view) return false;
        const int numeric = numeric_class(storage_format);
        (numeric == 1 ? views.as_uint : numeric == 2 ? views.as_sint : views.as_float) = storage_view.get();
        if (storage_format == VK_FORMAT_R32_UINT) views.r32ui = storage_view.get();
        // A 64-bit atomic UAV (D3D12's R32G32_UINT): the same texels as R64_UINT, which the image is mutable with
        // (TextureCreateInfo), for the r64ui binding
        if (storage_format == VK_FORMAT_R32G32_UINT && info.image_int64_atomics &&
            dimension == bootytrap::ImageDimension::dim_2d) {
            VkImageViewCreateInfo r64_info = storage_info;
            r64_info.format = VK_FORMAT_R64_UINT;
            VkImageViewUsageCreateInfo r64_usage{VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO};
            r64_usage.usage = VK_IMAGE_USAGE_STORAGE_BIT;
            r64_info.pNext = &r64_usage;
            storage64_view = create_view(r64_info);
            if (storage64_view)
                views.r64ui = storage64_view.get();
            else
                log_once("no R64_UINT view of an R32G32_UINT storage image; dimension", int(dimension));
        }
    }
    // Every state a shader can read or write the texture in is GENERAL (ResourceBinding::sampled_in_general).
    // Raw-ABI shaders (every translated shader with BOOTYTRAP_RAW_DESCRIPTORS: 29,216 of 29,216 on 12-04) read RADV's
    // bytes of the view from the title's heap and never a set 0 index, so a raw view takes none: the open world keeps
    // more live views than set 0 holds (sp605: 115k at 470 s against 65,536 2D), and each index cost a table write.
    const auto index = info.raw_descriptors
                           ? 0u
                           : bindless->add_image(dimension, sampled.get(), VK_IMAGE_LAYOUT_GENERAL, views, sampled_class);
    if (!index && !info.raw_descriptors) {
        static auto& full = bootytrap::stats::named("bindless.full");
        full.fetch_add(1, std::memory_order_relaxed);
        log_once("a bindless image array is full; dimension", int(dimension));
        report_full_bindless();
        return false;
    }
    // Published views now follow the bindless entry's deferred retirement.
    ImageEntry entry{dimension, index, sampled.release(), storage_view.release(), image.address,
                     storage64_view.release()};
    if (existing != image_entries.end()) {
        replaced_images.push_back(existing->second);  // the read-only entry of the same bytes
        existing->second = entry;
    } else {
        image_entries.emplace(words, entry);
        image_keys.emplace(image.address, words);
    }
    // The index word carries the view the T# is in (bits 24.., dimension + 1): a shader whose instruction reads
    // another view's array gets the fallback rather than an index past that array's end (rdna2spirv image_index)
    if (entry.index) bindless->insert_key(words, entry.index | (std::uint32_t(dimension) + 1) << 24);
    static auto& indexed = bootytrap::stats::named("bindless.images");  // DEBUG: live entries, for the census
    static auto& raw_only = bootytrap::stats::named("bindless.raw_only");
    (entry.index ? indexed : raw_only).fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool DeviceState::alias_image(std::uint64_t old_address, std::uint64_t new_address) {
    std::lock_guard lock(descriptor_mutex);
    ZoneScopedN("descriptor lock held");
    ZoneText(__func__, std::strlen(__func__));
    if (!bindless || old_address == new_address) return false;
    const auto target = [&](bootytrap::ImageDimension dimension) -> const ImageEntry* {
        const auto [first, last] = image_keys.equal_range(new_address);
        for (auto it = first; it != last; ++it) {
            const auto e = image_entries.find(it->second);
            if (e != image_entries.end() && e->second.dimension == dimension) return &e->second;
        }
        return nullptr;
    };
    if (info.raw_descriptors) raw_rewrite(old_address, target);
    bool any = false;
    std::vector<std::pair<bootytrap::DescriptorKey, bootytrap::ImageDimension>> moved;
    const auto [first, last] = image_keys.equal_range(old_address);
    for (auto it = first; it != last;) {
        const auto e = image_entries.find(it->second);
        const ImageEntry* to = e != image_entries.end() ? target(e->second.dimension) : nullptr;
        if (!to) {
            ++it;
            continue;
        }
        bindless->insert_key(it->second, to->index | (std::uint32_t(to->dimension) + 1) << 24);
        moved.push_back({it->second, to->dimension});
        release(e->second);
        image_entries.erase(e);
        it = image_keys.erase(it);
        any = true;
    }
    // keys aliased to the old texture before follow it to the new one
    const auto [af, al] = alias_keys.equal_range(old_address);
    for (auto it = af; it != al;) {
        if (const ImageEntry* to = target(it->second.second)) {
            bindless->insert_key(it->second.first, to->index | (std::uint32_t(to->dimension) + 1) << 24);
            moved.push_back(it->second);
            it = alias_keys.erase(it);
            any = true;
        } else {
            ++it;
        }
    }
    for (const auto& m : moved) alias_keys.emplace(new_address, m);
    return any;
}

void DeviceState::forget_image(std::uint64_t address) {
    std::lock_guard lock(descriptor_mutex);
    ZoneScopedN("descriptor lock held");
    ZoneText(__func__, std::strlen(__func__));
    if (!bindless) return;
    // DEBUG (BOOTYTRAP_LOG_TITLE_TARGETS): which textures' T#s leave the hash table
    static const bool log_forget = sw::get(sw::LOG_TITLE_TARGETS);
    if (log_forget)
        BT_INFO("title targets", "image 0x%llx forgotten: %zu keys, %zu aliased keys\n", (unsigned long long)address,
                size_t(image_keys.count(address)), size_t(alias_keys.count(address)));
    if (info.raw_descriptors) raw_rewrite(address, [](bootytrap::ImageDimension) -> const ImageEntry* { return nullptr; });
    {
        const auto [af, al] = alias_keys.equal_range(address);
        for (auto it = af; it != al; ++it) bindless->erase_key(it->second.first);
        alias_keys.erase(af, al);
    }
    const auto [first, last] = image_keys.equal_range(address);
    for (auto it = first; it != last; ++it) {
        const auto entry = image_entries.find(it->second);
        bindless->erase_key(it->second);
        release(entry->second);
        image_entries.erase(entry);
    }
    image_keys.erase(first, last);
    std::erase_if(replaced_images, [&](const ImageEntry& entry) {
        if (entry.address != address) return false;
        release(entry);
        return true;
    });
}

bool DeviceState::bind_sampler(const bootytrap::gfx10::SamplerWords& words) {
    namespace g = bootytrap::gfx10;
    std::lock_guard lock(descriptor_mutex);
    ZoneScopedN("descriptor lock held");
    ZoneText(__func__, std::strlen(__func__));
    if (!bindless) return false;
    const bootytrap::DescriptorKey key = bootytrap::make_ssharp_key(words.data());
    if (sampler_entries.count(key)) return true;
    const g::Sampler sampler = g::decode(words);
    VkSamplerCreateInfo sampler_info = g::vulkan_sampler(sampler, max_sampler_lod_bias);
    // What vulkan_sampler leaves to its caller, and features this device may not have enabled.
    if (sampler_info.anisotropyEnable && !info.sampler_anisotropy) {
        log_once("anisotropic sampler without samplerAnisotropy; anisotropy", int(sampler.max_anisotropy));
        sampler_info.anisotropyEnable = VK_FALSE;
    }
    for (VkSamplerAddressMode* mode :
         {&sampler_info.addressModeU, &sampler_info.addressModeV, &sampler_info.addressModeW}) {
        if (*mode != VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE || info.sampler_mirror_clamp_to_edge) continue;
        log_once("mirror-once sampler without samplerMirrorClampToEdge; clamped instead, mode", int(*mode));
        *mode = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
    VkSamplerReductionModeCreateInfo reduction{VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO};
    if (sampler.filter_mode != g::FilterMode::blend) {
        if (info.sampler_filter_minmax && !sampler_info.compareEnable) {
            reduction.reductionMode = g::vulkan_reduction_mode(sampler.filter_mode);
            reduction.pNext = sampler_info.pNext;
            sampler_info.pNext = &reduction;
        } else {
            log_once("minimum/maximum filter sampler without samplerFilterMinmax; blended instead, mode",
                     int(sampler.filter_mode));
        }
    }
    VkSamplerCustomBorderColorCreateInfoEXT custom_border{
        VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    if (sampler.border_color == g::BorderColor::table) {
        const bool is_int = sampler.border_color_index < border_color_table.size() &&
                            border_color_table[sampler.border_color_index].is_int;
        if (info.custom_border_color && info.custom_border_color_without_format &&
            sampler.border_color_index < border_color_table.size()) {
            const auto& entry = border_color_table[sampler.border_color_index];
            custom_border.customBorderColor = entry.value;
            custom_border.format = VK_FORMAT_UNDEFINED;
            sampler_info.borderColor =
                entry.is_int ? VK_BORDER_COLOR_INT_CUSTOM_EXT : VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
            custom_border.pNext = sampler_info.pNext;
            sampler_info.pNext = &custom_border;
        } else {
            sampler_info.borderColor =
                is_int ? VK_BORDER_COLOR_INT_TRANSPARENT_BLACK : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
            log_once("custom sampler border colours without VK_EXT_custom_border_color; transparent black instead, index",
                     int(sampler.border_color_index));
        }
    }
    VkSampler vk_sampler = VK_NULL_HANDLE;
    if (!context->vk.vkCreateSampler ||
        context->vk.vkCreateSampler(info.device, &sampler_info, nullptr, &vk_sampler) != VK_SUCCESS)
        return false;
    const std::uint32_t index = bindless->add_sampler(vk_sampler);
    if (!index) {
        log_once("the bindless sampler array is full; samplers", int(sampler_entries.size()));
        context->vk.vkDestroySampler(info.device, vk_sampler, nullptr);
        return false;
    }
    sampler_entries.emplace(key, vk_sampler);
    bindless->insert_key(key, index);
    if (info.raw_descriptors) {
        VkDescriptorGetInfoEXT get{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT};
        get.type = VK_DESCRIPTOR_TYPE_SAMPLER;
        get.data.pSampler = &vk_sampler;
        g::SamplerWords real{};
        info.get_descriptor(info.device, &get, sizeof(real), real.data());
        raw_samplers.emplace(key, real);  // not a hash key: see raw_write_image
    }
    return true;
}

bool DeviceState::raw_sampler(const bootytrap::gfx10::SamplerWords& words, bootytrap::gfx10::SamplerWords& out) {
    std::lock_guard lock(descriptor_mutex);
    ZoneScopedN("descriptor lock held");
    ZoneText(__func__, std::strlen(__func__));
    const auto it = raw_samplers.find(bootytrap::make_ssharp_key(words.data()));
    if (it == raw_samplers.end()) return false;
    out = it->second;
    return true;
}

bool DeviceState::raw_image_words(const ImageEntry& entry, bool storage, bootytrap::gfx10::ImageWords& out) const {
    const VkImageView view = storage ? entry.storage : entry.sampled;
    if (!info.get_descriptor || !view) return false;
    VkDescriptorImageInfo image{VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorGetInfoEXT get{VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT};
    get.type = storage ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    if (storage)
        get.data.pStorageImage = &image;
    else
        get.data.pSampledImage = &image;
    std::uint32_t bytes[16]{};
    info.get_descriptor(info.device, &get, storage ? info.storage_descriptor_bytes : info.sampled_descriptor_bytes,
                        bytes);
    std::memcpy(out.data(), bytes, sizeof(out));
    return true;
}

bool DeviceState::raw_write_image(std::uintptr_t slot, const bootytrap::gfx10::ImageWords& synthetic, bool storage) {
    std::lock_guard lock(descriptor_mutex);
    ZoneScopedN("descriptor lock held");
    ZoneText(__func__, std::strlen(__func__));
    const auto e = image_entries.find(synthetic);
    bootytrap::gfx10::ImageWords real{};
    const bool ok = e != image_entries.end() && raw_image_words(e->second, storage, real);
    std::memcpy(reinterpret_cast<void*>(slot), real.data(), sizeof(real));  // a null descriptor without a view
    if (!ok) {
        raw_slots.erase(slot);
        if (std::any_of(synthetic.begin(), synthetic.end(), [](std::uint32_t word) { return word != 0; })) {
            BT_WARN_FIRST(32, "raw image", "no RADV descriptor for T# %08x %08x %08x %08x %08x %08x %08x %08x "
                                            "at heap slot %p; null descriptor written\n",
                          synthetic[0], synthetic[1], synthetic[2], synthetic[3], synthetic[4], synthetic[5],
                          synthetic[6], synthetic[7], reinterpret_cast<void*>(slot));
        }
        return false;
    }
    bootytrap::gfx10::Image source_image{}, radv_image{};
    const bool source_decoded = bootytrap::gfx10::decode(synthetic, source_image);
    const bool radv_decoded = bootytrap::gfx10::decode(real, radv_image);
    if (source_decoded && radv_decoded &&
        (source_image.format != radv_image.format || source_image.type != radv_image.type ||
         source_image.width != radv_image.width ||
         source_image.height != radv_image.height || source_image.first_mip != radv_image.first_mip ||
         source_image.mip_count != radv_image.mip_count || source_image.resource_mips != radv_image.resource_mips ||
         source_image.first_layer != radv_image.first_layer || source_image.layer_count != radv_image.layer_count ||
         source_image.swizzle != radv_image.swizzle)) {
        BT_WARN_FIRST(32, "raw image",
                      "T# metadata differs from RADV: format %u/%u type %u/%u size %ux%u/%ux%u mip %u+%u/%u+%u "
                      "layers %u+%u/%u+%u "
                      "swizzle %u/%u/%u/%u -> %u/%u/%u/%u\n",
                      source_image.format, radv_image.format, unsigned(source_image.type), unsigned(radv_image.type),
                      source_image.width, source_image.height,
                      radv_image.width, radv_image.height, source_image.first_mip, source_image.mip_count,
                      radv_image.first_mip, radv_image.mip_count, source_image.first_layer, source_image.layer_count,
                      radv_image.first_layer, radv_image.layer_count, source_image.swizzle[0], source_image.swizzle[1],
                      source_image.swizzle[2], source_image.swizzle[3], radv_image.swizzle[0], radv_image.swizzle[1],
                      radv_image.swizzle[2], radv_image.swizzle[3]);
    }
    const std::uint64_t trace = sw::get(sw::RAW_IMAGE_TRACE);
    if (trace) {
        static std::atomic<std::uint64_t> traced{0};
        if (traced.fetch_add(1, std::memory_order_relaxed) < trace) {
            if (source_decoded && radv_decoded) {
                BT_INFO("raw image",
                        "T# 0x%llx format %u type %u %ux%u mip %u+%u/%u layers %u+%u swizzle %u/%u/%u/%u -> "
                        "RADV 0x%llx format %u type %u %ux%u mip %u+%u/%u layers %u+%u swizzle %u/%u/%u/%u at %p\n",
                        (unsigned long long)source_image.address, source_image.format, unsigned(source_image.type),
                        source_image.width, source_image.height, source_image.first_mip, source_image.mip_count,
                        source_image.resource_mips, source_image.first_layer, source_image.layer_count,
                        source_image.swizzle[0], source_image.swizzle[1], source_image.swizzle[2],
                        source_image.swizzle[3], (unsigned long long)radv_image.address, radv_image.format,
                        unsigned(radv_image.type), radv_image.width, radv_image.height, radv_image.first_mip,
                        radv_image.mip_count, radv_image.resource_mips, radv_image.first_layer, radv_image.layer_count,
                        radv_image.swizzle[0], radv_image.swizzle[1], radv_image.swizzle[2], radv_image.swizzle[3],
                        reinterpret_cast<void*>(slot));
            } else {
                BT_INFO("raw image", "T# %08x %08x %08x %08x %08x %08x %08x %08x -> RADV %08x %08x %08x %08x "
                                     "%08x %08x %08x %08x at %p (decode %u/%u)\n",
                        synthetic[0], synthetic[1], synthetic[2], synthetic[3], synthetic[4], synthetic[5],
                        synthetic[6], synthetic[7], real[0], real[1], real[2], real[3], real[4], real[5], real[6],
                        real[7], reinterpret_cast<void*>(slot), unsigned(source_decoded), unsigned(radv_decoded));
            }
        }
    }
    raw_slots[slot] = {synthetic, real, e->second.address, e->second.dimension, storage};
    raw_slot_images.emplace(e->second.address, slot);
    // No hash key for these bytes: synthetic T#s RADV encodes alike (an explicit identity swizzle and none, say)
    // would give one key two indices, and every such write replaced it and rebuilt the bindless set (sp545/sp546:
    // RAM, VRAM and GTT exhausted before the first menu). Raw-ABI shaders do not look keys up.
    return true;
}

void DeviceState::raw_copy(std::uintptr_t to, std::uintptr_t from, std::size_t count) {
    std::lock_guard lock(descriptor_mutex);
    ZoneScopedN("descriptor lock held");
    ZoneText(__func__, std::strlen(__func__));
    if (raw_slots.empty()) return;
    std::vector<std::pair<bool, RawSlot>> sources(count);
    for (std::size_t i = 0; i < count; ++i) {
        const auto it = raw_slots.find(from + i * kDescriptorSize);
        if (it != raw_slots.end()) sources[i] = {true, it->second};
    }
    for (std::size_t i = 0; i < count; ++i) {
        const std::uintptr_t slot = to + i * kDescriptorSize;
        if (!sources[i].first) {
            raw_slots.erase(slot);
            continue;
        }
        raw_slots[slot] = sources[i].second;
        raw_slot_images.emplace(sources[i].second.address, slot);
    }
}

bool DeviceState::raw_synthetic(std::uintptr_t slot, bootytrap::gfx10::ImageWords& out) {
    std::lock_guard lock(descriptor_mutex);
    ZoneScopedN("descriptor lock held");
    ZoneText(__func__, std::strlen(__func__));
    const auto it = raw_slots.find(slot);
    if (it == raw_slots.end() ||
        std::memcmp(reinterpret_cast<const void*>(slot), it->second.real.data(), sizeof(it->second.real)) != 0)
        return false;
    out = it->second.synthetic;
    return true;
}

void DeviceState::raw_rewrite(std::uint64_t address,
                              const std::function<const ImageEntry*(bootytrap::ImageDimension)>& to) {
    const auto [first, last] = raw_slot_images.equal_range(address);
    std::vector<std::pair<std::uint64_t, std::uintptr_t>> moved;
    for (auto it = first; it != last; ++it) {
        const std::uintptr_t slot = it->second;
        const auto rs = raw_slots.find(slot);
        if (rs == raw_slots.end() || rs->second.address != address ||
            std::memcmp(reinterpret_cast<const void*>(slot), rs->second.real.data(), sizeof(rs->second.real)) != 0)
            continue;  // rewritten since: no longer this texture's
        const ImageEntry* target = to(rs->second.dimension);
        bootytrap::gfx10::ImageWords real{};
        if (target && raw_image_words(*target, rs->second.storage, real)) {
            rs->second.real = real;
            rs->second.address = target->address;
            moved.push_back({target->address, slot});
        } else {
            raw_slots.erase(rs);
        }
        std::memcpy(reinterpret_cast<void*>(slot), real.data(), sizeof(real));
        mirror_placed(slot, kDescriptorSize);
    }
    raw_slot_images.erase(address);
    for (const auto& m : moved) raw_slot_images.emplace(m.first, m.second);
}

// The buffer ranges the first `count` buffer descriptors (V#) of a table name, appended to `ranges` (base, size capped
// at 4 MiB as a root view is); unique_ranges keeps each base once, at its largest size
using BufferRanges = std::vector<std::pair<std::uint64_t, std::uint64_t>>;
// A V# at d[0..3] as a buffer range, false when the words are none
static bool vsharp_range(const std::uint32_t* d, std::pair<std::uint64_t, std::uint64_t>& out) {
    if (!d[0] || (d[3] >> 30) != 0 || !d[2]) return false;  // empty, or not a buffer V#
    const std::uint64_t base = d[0] | std::uint64_t(d[1] & 0xffff) << 32;
    const std::uint64_t stride = (d[1] >> 16) & 0x3fff;
    const bool raw = ((d[3] >> 28) & 3) == 3;  // OOB_SELECT raw: NUM_RECORDS is bytes, whatever the stride
    out = {base, std::min<std::uint64_t>(stride && !raw ? stride * d[2] : d[2], 4u << 20)};
    return true;
}

// TABLE_BUFFERS_EXACT: only the V#s at `offsets` (bytes, sorted) of the table's first `count` descriptors, read in one
// span from the first to the last
static void collect_table_vsharps(std::uint64_t table, unsigned count, const std::vector<std::uint32_t>& offsets,
                                  BufferRanges& ranges) {
    const std::uint64_t limit = std::uint64_t(count) * descriptor_size;
    if (offsets.empty() || offsets.front() + 16 > limit) return;
    std::uint64_t last = offsets.front();
    for (const std::uint32_t o : offsets)
        if (o + 16 <= limit) last = o;
    const std::uint64_t first = offsets.front(), bytes = last + 16 - first;
    static thread_local std::vector<std::uint8_t> copy;
    copy.resize(bytes);
    static auto& scanned = bootytrap::stats::named("table_buffers.scanned_bytes");
    scanned.fetch_add(std::int64_t(bytes), std::memory_order_relaxed);
    namespace ledger = bootytrap::copy_ledger;
    if (read_placed_title(table + first, copy.data(), bytes) == rt::memory::Source::none) {
        ledger::unguard(reinterpret_cast<const void*>(table + first), bytes);
        copy_readable(copy.data(), table + first, bytes);
        ledger::note(ledger::kTableScan, bytes, table + first);
    } else {
        ledger::note(ledger::kTableScan, bytes);
    }
    for (const std::uint32_t o : offsets) {
        if (o > last) break;
        std::uint32_t d[4];
        std::memcpy(d, copy.data() + (o - first), sizeof(d));
        std::pair<std::uint64_t, std::uint64_t> range;
        if (vsharp_range(d, range)) ranges.push_back(range);
    }
}

void collect_table_buffers(std::uint64_t table, unsigned count, BufferRanges& ranges) {
    DeviceState* state = g_arena_state;
    if (!state || !state->arena.mapped || !table) return;
    // Read where the title wrote the table, never from the arena: the arena is BAR-mapped device memory, which the CPU
    // reads uncached (sp213: this read was a third of the submit thread in the world). A table in a placed descriptor
    // heap is in the heap's title memory; any other is the title's memory at its VA, which the arena only mirrors
    static thread_local std::vector<std::uint8_t> copy;
    copy.resize(std::size_t(count) * descriptor_size);
    static auto& scanned = bootytrap::stats::named("table_buffers.scanned_bytes");
    scanned.fetch_add(std::int64_t(copy.size()), std::memory_order_relaxed);
    namespace ledger = bootytrap::copy_ledger;
    if (read_placed_title(table, copy.data(), copy.size()) == rt::memory::Source::none) {
        ledger::unguard(reinterpret_cast<const void*>(table), copy.size());
        copy_readable(copy.data(), table, copy.size());
        ledger::note(ledger::kTableScan, copy.size(), table);
    } else {
        ledger::note(ledger::kTableScan, copy.size());
    }
    for (unsigned i = 0; i < count; ++i) {
        std::uint32_t d[4];
        std::memcpy(d, copy.data() + std::size_t(i) * descriptor_size, sizeof(d));
        std::pair<std::uint64_t, std::uint64_t> range;
        if (vsharp_range(d, range)) ranges.push_back(range);
    }
}
}  // namespace vkd

// Sorted by base, one entry per base with its largest size (hash maps here were 5% of the submit thread, sp460)
static void unique_ranges(vkd::BufferRanges& ranges) {
    std::sort(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) {
        return a.first != b.first ? a.first < b.first : a.second > b.second;
    });
    ranges.erase(std::unique(ranges.begin(), ranges.end(), [](const auto& a, const auto& b) { return a.first == b.first; }),
                 ranges.end());
}

void table_buffers(std::uint64_t table, unsigned first, unsigned count,
                   std::vector<std::pair<std::uint64_t, std::uint64_t>>& out) {
    vkd::collect_table_buffers(table + std::uint64_t(first) * descriptor_size, count, out);
}

void sync_table_buffers(std::uint64_t table, unsigned count) {
    BT_SECTION("sync_table_buffers");
    vkd::BufferRanges ranges;
    collect_table_buffers(table, count, ranges);
    unique_ranges(ranges);
    for (const auto& [base, bytes] : ranges) sync_title_capped(base, bytes, "table buffer");
}

// The buffers of every table of a submission, each synced once (sp125: the same buffers sit in many tables; 20k calls
// cost 7.7 s, each buffer's pages noted again per table)
void sync_tables_buffers(std::span<const TableBufferScan> tables) {
    BT_SECTION("sync_table_buffers");
    static thread_local vkd::BufferRanges ranges;
    ranges.clear();
    DeviceState* state = vkd::g_arena_state;
    for (const TableBufferScan& t : tables) {
        if (t.all) {
            collect_table_buffers(t.table, t.count, ranges);
        } else if (state && state->arena.mapped && t.table) {
            vkd::collect_table_vsharps(t.table, t.count, t.offsets, ranges);
        }
    }
    unique_ranges(ranges);
    static auto& unique = bootytrap::stats::named("table_buffers.synced");
    unique.fetch_add(std::int64_t(ranges.size()), std::memory_order_relaxed);
    for (const auto& [base, bytes] : ranges) sync_title_capped(base, bytes, "table buffer");
}

namespace vkd {
std::atomic<DescriptorHeapPlacement> g_heap_placement{nullptr};
std::mutex g_placed_heaps_mutex;
std::vector<PlacedHeap> g_placed_heaps;

// Heap-indexing shaders read any slot of the heap, not only the bound tables sync_table_descriptors copies per submit,
// so a descriptor the layer writes into a placed heap reaches the arena at once. The title's own descriptor writes
// (bindless slots via device slots 17/18/24, game_scarlett_master 0x14555eb70, 0x140164ee0) all come through here.
// DEBUG (BOOTYTRAP_WATCH_DESCRIPTOR=<console VA of a descriptor slot>): every write the layer makes there, with the
// bytes and the game code that asked for it
void watch_descriptor_write(std::uint64_t va, const std::uint8_t* bytes, std::size_t size) {
    static const std::uint64_t watched = sw::get(sw::WATCH_DESCRIPTOR);
    if (!watched || watched < va || watched >= va + size) return;
    static std::atomic<unsigned> told{0};
    if (told.fetch_add(1, std::memory_order_relaxed) >= 64) return;
    std::uint32_t d[8] = {};
    std::memcpy(d, bytes + (watched - va), std::min<std::size_t>(32, va + size - watched));
    void* frames[24] = {};
    const int n = rt::os::unwind::capture(0, frames, 24);
    std::string chain;
#if defined(_WIN32)
    const auto game = reinterpret_cast<std::uintptr_t>(GetModuleHandleA(nullptr));
#else
    const std::uintptr_t game = 0;  // natively the frames are printed as they are
#endif
    for (USHORT f = 0; f < n; ++f) {
        const auto a = reinterpret_cast<std::uintptr_t>(frames[f]);
        char text[32];
        std::snprintf(text, sizeof(text), " %llx", (unsigned long long)a);
        if (a >= 0x140000000 && a < 0x150000000) chain += text;  // the game's own code
    }
    (void)game;
    BT_WARN("descriptor watch", "0x%llx written (%zu bytes from 0x%llx): %08x %08x %08x %08x %08x %08x %08x %08x; as a "
            "V#: base 0x%llx stride %u records %u; game frames:%s\n", (unsigned long long)watched, size,
            (unsigned long long)va, d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7],
            (unsigned long long)(d[0] | (std::uint64_t(d[1] & 0xffff) << 32)), (d[1] >> 16) & 0x3fff, d[2],
            chain.c_str());
}

// The title-side bytes at arena VA `va` when a placed descriptor heap covers [va, va + bytes)
rt::memory::Source read_placed_title(std::uint64_t va, std::uint8_t* out, std::size_t bytes) {
    using rt::memory::Source;
    DeviceState* state = g_arena_state;
    if (!state || !state->arena.mapped) return Source::none;
    std::lock_guard lock(g_placed_heaps_mutex);
    for (const PlacedHeap& h : g_placed_heaps) {
        const std::uint64_t start = std::uint64_t(h.arena - state->arena.mapped);
        if (va < start || va + bytes > start + h.bytes) continue;
        if (h.direct && h.cached) {
            std::memcpy(out, h.cpu + (va - start), bytes);
            return Source::placed_heap_title;
        }
        if (h.direct && h.written) {
            // Whole tracker pages: a page counts as copied once synced, so a partial copy would leave the rest stale
            namespace wt = bootytrap::write_tracker;
            const auto base = reinterpret_cast<std::uintptr_t>(h.cpu);
            const std::uintptr_t from = (base + (va - start)) & ~(wt::kPage - 1);
            const std::uintptr_t to = std::min<std::uintptr_t>((base + (va - start) + bytes + wt::kPage - 1) & ~(wt::kPage - 1),
                                                               base + h.bytes);
            static auto& refreshed = bootytrap::stats::named("placed_shadow.refreshed_bytes");
            const std::uintptr_t need = base + (va - start);
            wt::sync(
                *h.written, std::max(from, base), to,
                [&](std::uintptr_t b, std::uintptr_t e) {
                    bootytrap::copy_from_uncached(h.shadow.get() + (b - base), reinterpret_cast<const void*>(b), e - b);
                    refreshed.fetch_add(std::int64_t(e - b), std::memory_order_relaxed);
                    bootytrap::copy_ledger::note(bootytrap::copy_ledger::kPlacedShadow, e - b);
                },
                need, need + bytes);
        }
        std::memcpy(out, (h.direct ? h.shadow.get() : h.cpu) + (va - start), bytes);
        return h.direct ? Source::placed_heap_shadow : Source::placed_heap_title;
    }
    return Source::none;
}

void mirror_placed(std::uintptr_t cpu, std::size_t bytes) {
    if (!cpu || !bytes) return;
    const auto* p = reinterpret_cast<const std::uint8_t*>(cpu);
    std::lock_guard lock(g_placed_heaps_mutex);
    for (const PlacedHeap& h : g_placed_heaps) {
        if (p < h.cpu || p >= h.cpu + h.bytes) continue;
        const std::size_t n = std::min(bytes, std::size_t(h.cpu + h.bytes - p));
        if (h.direct && h.cached) return;  // read where the title has it (read_placed_title)
        if (!h.direct) std::memcpy(h.arena + (p - h.cpu), p, n);
        std::memcpy(h.shadow.get() + (p - h.cpu), p, n);
        bootytrap::copy_ledger::note(bootytrap::copy_ledger::kPlacedWrite, h.direct ? n : 2 * n);
        if (g_arena_state && g_arena_state->arena.mapped)
            watch_descriptor_write(std::uint64_t(h.arena - g_arena_state->arena.mapped) + std::uint64_t(p - h.cpu), p, n);
        return;
    }
}

struct PlacedWrite {
    std::uintptr_t cpu;
    std::size_t bytes;
    ~PlacedWrite() { mirror_placed(cpu, bytes); }
};

// Binds a placed heap's arena pages to the slab pages of its title memory, when both are whole 64 KiB pages and every
// one is on a slab: the GPU then reads the descriptors the title writes, with nothing copied per submit (sp213-sp215:
// the copies and compares read slab memory, which the CPU maps uncached, and took 70% of the submit thread)
bool place_direct(DeviceState& device, VkDeviceSize arena_va, const std::uint8_t* title, std::size_t bytes) {
    constexpr VkDeviceSize kPage = DeviceState::Window::kPage;
    const auto title_va = reinterpret_cast<std::uint64_t>(title);
    if (!sw::get(sw::HEAP_DIRECT) || device.window.buffers.empty() || arena_va % kPage || title_va % kPage ||
        bytes % kPage)
        return false;
    std::vector<std::tuple<std::uint64_t, VkDeviceMemory, VkDeviceSize>> binds;
    for (std::size_t at = 0; at < bytes; at += kPage) {
        std::uint64_t memory = 0, offset = 0;
        if (!rt::d3d12_xs::title_slab_page(title_va + at, memory, offset)) return false;
        binds.emplace_back(arena_va + at, reinterpret_cast<VkDeviceMemory>(memory), VkDeviceSize(offset));
    }
    std::lock_guard lock(device.window.heap_binds_mutex);
    device.window.heap_binds.insert(device.window.heap_binds.end(), binds.begin(), binds.end());
    return true;
}

// The T# of a view: what the shader gets to know about it, in the structure the console's shaders read.
// False (with a log) for a view set 0 cannot show yet.
bool image_descriptor(const Resource& resource, const TextureView& view, bootytrap::gfx10::Image& out) {
    namespace g = bootytrap::gfx10;
    const D3D12_RESOURCE_DESC& desc = resource.desc();
    // Plane 1 of a depth-stencil texture is its stencil, viewed as X24_TYPELESS_G8_UINT (D24S8) or
    // X32_TYPELESS_G8X24_UINT (D32S8): eight unsigned bits in G, as D3D12 returns them. The T# is 8_UINT, the
    // format of the console's separate stencil surface, and bind_image views the stencil aspect for it.
    const bool stencil = view.plane == 1;
    if (view.plane > 1 || (stencil && !(resource.aspects() & VK_IMAGE_ASPECT_STENCIL_BIT))) {
        log_once("no such plane in this texture; plane", int(view.plane));
        return false;
    }
    // Each stencil view format belongs to its own DXGI family only, as in D3D12: the family is the texture's DXGI
    // format, not the Vulkan format behind it (a D24 texture may be D32_SFLOAT_S8_UINT underneath).
    const bool stencil_format_fits =
        ((view.format == DXGI_FORMAT_X24_TYPELESS_G8_UINT || view.format == kXboxX16G8) &&
         (desc.Format == DXGI_FORMAT_R24G8_TYPELESS || desc.Format == DXGI_FORMAT_D24_UNORM_S8_UINT ||
          desc.Format == kXboxD16S8)) ||
        (view.format == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT &&
         (desc.Format == DXGI_FORMAT_R32G8X24_TYPELESS || desc.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT));
    if (stencil && !stencil_format_fits) {
        log_once("a stencil-plane view needs its texture family's stencil view format; format", int(view.format));
        return false;
    }
    const bool volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    const bool msaa = g::multisampled(view.type);
    const bool line = view.type == g::ImageType::image_1d;
    const auto dimension = line ? D3D12_RESOURCE_DIMENSION_TEXTURE1D :
                           view.type == g::ImageType::image_3d ? D3D12_RESOURCE_DIMENSION_TEXTURE3D :
                                                               D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    if (desc.Dimension != dimension || (line && view.layer_count != 1) || msaa != (desc.SampleDesc.Count > 1)) {
        log_once("view type incompatible with texture dimension or sample count; view type", int(view.type));
        return false;
    }
    if (msaa) {
        // The MS bindings expose typed colour SRVs. An MS view has one mip and can name an array slice range.
        // The depth plane of a multisample depth texture is the exception: it is viewed in the image's own format
        // (the depth checks below), and its view samples as float.
        const Format format = texture_storage_format(desc.Format, false);
        const bool depth_plane_ms = (resource.aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) && !stencil;
        if (!depth_plane_ms && (resource.aspects() != VK_IMAGE_ASPECT_COLOR_BIT || format.typeless ||
                                (view.format != DXGI_FORMAT_UNKNOWN && view.format != desc.Format))) {
            log_once("multisample shader view requires a matching typed colour format:", int(desc.Format));
            return false;
        }
        // Four 3-bit selectors followed by D3D12's always-set bit.
        if ((view.mapping >> 12) != 1) {
            log_once("invalid multisample shader view component mapping:", int(view.mapping));
            return false;
        }
    }
    const VkFormat resource_format =
        resource.r9g9b9e5_as_r32_uint() ? VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 : resource.format();
    VkFormat named = resource_format;
    if (volume) {
        const bool compatible = vulkan_format(desc.Format, false).typeless
            ? desc.Format == DXGI_FORMAT_R8G8B8A8_TYPELESS &&
              (view.format == DXGI_FORMAT_R8G8B8A8_UNORM || view.format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB)
            : view.format == DXGI_FORMAT_UNKNOWN || view.format == desc.Format ||
              (view.format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP && resource.e5_views());
        if (!compatible) {
            log_once("unsupported volume SRV format for this resource:", int(view.format));
            return false;
        }
    }
    // Depth and depth-stencil textures can only be viewed through their own family's depth-plane SRV format (or
    // UNKNOWN on typed depth textures): in Vulkan a depth image's view format must equal the image's own depth
    // format (VUID-VkImageViewCreateInfo-image-01762 / 09594), so colour view formats such as R16_FLOAT on D16 or
    // R32_UINT on D32 must be rejected. Each view format belongs to its own DXGI family only, whatever format
    // backs the texture (a D24 texture may be D32_SFLOAT_S8_UINT underneath).
    const bool depth_plane = (resource.aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) && !stencil;
    if (depth_plane) {
        const bool depth_format_fits =
            (desc.Format == DXGI_FORMAT_D16_UNORM &&
             (view.format == DXGI_FORMAT_UNKNOWN || view.format == DXGI_FORMAT_R16_UNORM)) ||
            (desc.Format == DXGI_FORMAT_R16_TYPELESS && view.format == DXGI_FORMAT_R16_UNORM) ||
            (desc.Format == DXGI_FORMAT_D32_FLOAT &&
             (view.format == DXGI_FORMAT_UNKNOWN || view.format == DXGI_FORMAT_R32_FLOAT)) ||
            (desc.Format == DXGI_FORMAT_R32_TYPELESS && view.format == DXGI_FORMAT_R32_FLOAT) ||
            ((desc.Format == DXGI_FORMAT_D24_UNORM_S8_UINT || desc.Format == kXboxD16S8) &&
             (view.format == DXGI_FORMAT_UNKNOWN || view.format == DXGI_FORMAT_R24_UNORM_X8_TYPELESS ||
              view.format == kXboxR16X8)) ||
            (desc.Format == DXGI_FORMAT_R24G8_TYPELESS &&
             (view.format == DXGI_FORMAT_R24_UNORM_X8_TYPELESS || view.format == kXboxR16X8)) ||
            (desc.Format == DXGI_FORMAT_D32_FLOAT_S8X24_UINT &&
             (view.format == DXGI_FORMAT_UNKNOWN || view.format == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS)) ||
            (desc.Format == DXGI_FORMAT_R32G8X24_TYPELESS && view.format == DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS);
        if (!depth_format_fits) {
            log_once("incompatible depth shader-resource view format:", int(view.format));
            return false;
        }
    }
    if (view.format != DXGI_FORMAT_UNKNOWN && !stencil && !depth_plane) {
        if ((view.format == DXGI_FORMAT_A8_UNORM) != (desc.Format == DXGI_FORMAT_A8_UNORM)) {
            log_once("incompatible typed A8 view format:", int(view.format));
            return false;
        }
        // Only a castable-format list that names the view's format lets a view cross the two families, as WARP and
        // AMD's D3D12 driver accept (relaxed casting).
        if (alpha_unused(view.format) != alpha_unused(desc.Format) && !resource.lists_castable_format(view.format)) {
            log_once("view format from another typeless family (B8G8R8X8 and B8G8R8A8):", int(view.format));
            return false;
        }
        const bool e5_cast = view.format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP && resource.e5_views();
        if ((view.format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP) != (desc.Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP) &&
            !e5_cast) {
            log_once("incompatible R9G9B9E5 view format:", int(view.format));
            return false;
        }
        named = texture_storage_format(view.format, false).format;
        if (g::is_depth_stencil_format(named)) {
            log_once("depth-stencil view format on a colour texture:", int(view.format));
            return false;
        }
    }
    // A 96-bit texture takes views of its own family only (and a four-channel texture none of it), and only the
    // TYPELESS one is cast between FLOAT, UINT and SINT. Its T# names the three-channel format: the swizzle below
    // then reads alpha as one, and bind_image views the RGBA32 image accordingly.
    const bool rgb96 = resource.rgb96();
    if (!stencil && !depth_plane) {
        const bool view_rgb96 = view.format != DXGI_FORMAT_UNKNOWN ? vulkan_format(view.format, false).rgb96 : rgb96;
        if (view_rgb96 != rgb96 ||
            (rgb96 && desc.Format != DXGI_FORMAT_R32G32B32_TYPELESS && named != resource.format())) {
            log_once("view format outside the texture's 96-bit family:", int(view.format));
            return false;
        }
        if (rgb96) named = rgb96_named_format(named);
    }
    if (named == VK_FORMAT_UNDEFINED || !resource.allows_view_format(named)) {
        log_once("view format not in the resource's castable list:", int(view.format));
        return false;
    }
    const std::uint32_t code = stencil ? g::stencil_format : g::format_from_vulkan(named);
    VkFormat view_format = VK_FORMAT_UNDEFINED;
    if (stencil) {
        view_format = resource.format();
    } else if (code && rgb96) {
        view_format = named;
    } else if (code && named == VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 && resource.e5_views()) {
        view_format = named;
    } else if (code) {
        view_format = g::vulkan_view_format(resource_format, code, resource.has_view_format_list());
    }
    if (view_format == VK_FORMAT_UNDEFINED) {
        log_once("view format not supported for this texture:", int(view.format));
        return false;
    }
    const UINT layers = volume ? 1 : desc.DepthOrArraySize;
    if (view.first_mip >= desc.MipLevels || view.first_layer >= layers) {
        log_once("view starts past the texture's mips or layers; first mip", int(view.first_mip));
        return false;
    }
    if (msaa && view.layer_count != UINT_MAX && view.layer_count > UINT(desc.DepthOrArraySize) - view.first_layer) {
        log_once("multisample shader view ends past the texture array; layers", int(view.layer_count));
        return false;
    }
    out = {};
    out.address = resource.image_address();
    out.format = code;
    out.type = view.type;
    out.width = std::uint32_t(desc.Width);
    out.height = desc.Height;
    out.depth = volume ? desc.DepthOrArraySize : 1;
    out.samples = desc.SampleDesc.Count;
    out.first_mip = view.first_mip;
    out.mip_count = std::min<UINT>(view.mip_count, desc.MipLevels - view.first_mip);
    out.first_layer = view.first_layer;
    out.layer_count = std::min<UINT>(view.layer_count, layers - view.first_layer);
    if (view.type == g::ImageType::cube) out.layer_count -= out.layer_count % 6;  // whole cubes
    out.resource_mips = desc.MipLevels;
    out.min_lod = view.min_lod;
    if (!out.mip_count || !out.layer_count) {
        log_once("view of no mips or no layers; type", int(view.type));
        return false;
    }
    // D3D12's component mapping picks, for each of R, G, B, A, a channel of the format or a constant; the T#
    // says the same about the hardware's channels, which the format places.
    // A stencil view's format has its eight bits in G and no R, B or A of its own (0, 0, 1 when read).
    // B8G8R8X8 has no alpha: a view in its family reads 1, and a B8G8R8A8 view of a B8G8R8X8 texture (through a
    // castable-format list) the stored byte. The view's format decides, as on WARP and AMD's D3D12 driver.
    // The T#'s format code is the same for both channel orders of a colour format (R8G8B8A8 and B8G8R8A8 are one
    // 8_8_8_8 code), and the image view keeps the image's format; a castable-format list may still ask for the other
    // order, so then the view's own format places the channels. Depth images keep their own format's channels.
    const bool other_order = view.format != DXGI_FORMAT_UNKNOWN && !stencil && !depth_plane && !rgb96 &&
                             named != view_format && !g::is_depth_stencil_format(view_format);
    g::Swizzle channels = g::format_swizzle(other_order ? named : view_format);
    if (stencil) channels = {g::select_zero, g::select_x, g::select_zero, g::select_one};
    else if (desc.Format == DXGI_FORMAT_A8_UNORM) channels = {g::select_zero, g::select_zero, g::select_zero, g::select_x};
    else if (alpha_unused(view.format != DXGI_FORMAT_UNKNOWN ? view.format : desc.Format)) channels[3] = g::select_one;
    for (UINT i = 0; i < 4; ++i) {
        const UINT from = D3D12_DECODE_SHADER_4_COMPONENT_MAPPING(i, view.mapping);
        if (msaa && from > D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_1) {
            log_once("invalid multisample shader view component selector:", from);
            return false;
        }
        out.swizzle[i] = from < 4 ? channels[from]
                                  : from == D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0 ? g::select_zero : g::select_one;
    }
    return true;
}

// The S# of a D3D12 sampler.
bootytrap::gfx10::Sampler sampler_descriptor(const D3D12_SAMPLER_DESC& desc, DeviceState* state = nullptr) {
    namespace g = bootytrap::gfx10;
    const auto address = [](D3D12_TEXTURE_ADDRESS_MODE mode) {
        switch (mode) {
        case D3D12_TEXTURE_ADDRESS_MODE_MIRROR: return g::AddressMode::mirror;
        case D3D12_TEXTURE_ADDRESS_MODE_CLAMP: return g::AddressMode::clamp_last_texel;
        case D3D12_TEXTURE_ADDRESS_MODE_BORDER: return g::AddressMode::clamp_border;
        case D3D12_TEXTURE_ADDRESS_MODE_MIRROR_ONCE: return g::AddressMode::mirror_once_last_texel;
        default: break;
        }
        // The console's own modes (d3d12_xs.h D3D12XBOX_TEXTURE_ADDRESS_MODE_*), which fell to WRAP before
        switch (static_cast<int>(mode)) {
        case 6: return g::AddressMode::clamp_half_border;
        case 7: return g::AddressMode::mirror_once_border;
        case 8: return g::AddressMode::mirror_once_half_border;
        default: return g::AddressMode::wrap;
        }
    };
    const bool anisotropic = D3D12_DECODE_IS_ANISOTROPIC_FILTER(desc.Filter);
    const auto filter = [&](D3D12_FILTER_TYPE type) {
        if (anisotropic) return type == D3D12_FILTER_TYPE_LINEAR ? g::Filter::aniso_bilinear : g::Filter::aniso_point;
        return type == D3D12_FILTER_TYPE_LINEAR ? g::Filter::bilinear : g::Filter::point;
    };
    g::Sampler out{};
    out.address_u = address(desc.AddressU);
    out.address_v = address(desc.AddressV);
    out.address_w = address(desc.AddressW);
    out.mag_filter = filter(D3D12_DECODE_MAG_FILTER(desc.Filter));
    out.min_filter = filter(D3D12_DECODE_MIN_FILTER(desc.Filter));
    out.mip_filter = D3D12_DECODE_MIP_FILTER(desc.Filter) == D3D12_FILTER_TYPE_LINEAR ? g::MipFilter::linear
                                                                                    : g::MipFilter::point;
    out.max_anisotropy = anisotropic ? std::clamp<UINT>(desc.MaxAnisotropy, 1, 16) : 1;
    const D3D12_FILTER_REDUCTION_TYPE reduction = D3D12_DECODE_FILTER_REDUCTION(desc.Filter);
    // D3D12's comparison functions are 1 (NEVER) to 8 (ALWAYS); the S#'s are 0 to 7 in the same order.
    if (reduction == D3D12_FILTER_REDUCTION_TYPE_COMPARISON && desc.ComparisonFunc >= D3D12_COMPARISON_FUNC_NEVER)
        out.compare = g::CompareFunction(desc.ComparisonFunc - D3D12_COMPARISON_FUNC_NEVER);
    out.compare_never = reduction == D3D12_FILTER_REDUCTION_TYPE_COMPARISON &&
                        desc.ComparisonFunc == D3D12_COMPARISON_FUNC_NEVER;
    if (reduction == D3D12_FILTER_REDUCTION_TYPE_MINIMUM) out.filter_mode = g::FilterMode::minimum;
    if (reduction == D3D12_FILTER_REDUCTION_TYPE_MAXIMUM) out.filter_mode = g::FilterMode::maximum;
    out.min_lod = desc.MinLOD;
    out.max_lod = desc.MaxLOD;
    out.lod_bias = desc.MipLODBias;
    const FLOAT* border = desc.BorderColor;
    const bool black = border[0] == 0 && border[1] == 0 && border[2] == 0;
    if (black && border[3] == 0) {
        out.border_color = g::BorderColor::transparent_black;
    } else if (black && border[3] == 1) {
        out.border_color = g::BorderColor::opaque_black;
    } else if (border[0] == 1 && border[1] == 1 && border[2] == 1 && border[3] == 1) {
        out.border_color = g::BorderColor::opaque_white;
    } else {
        out.border_color = g::BorderColor::table;
        if (state) out.border_color_index = state->register_border_color(false, border);
    }
    return out;
}

void STDMETHODCALLTYPE Device::CreateRenderTargetView(ID3D12Resource* resource, const D3D12_RENDER_TARGET_VIEW_DESC* desc,
                                                      D3D12_CPU_DESCRIPTOR_HANDLE destination) {
    d3d12_trace::record("ID3D12Device::CreateRenderTargetView");
    if (!destination.ptr) return;
    bootytrap::TargetView view{};
    bootytrap::ResourceId rid = 0;
    D3D12_RESOURCE_DESC rd{};
    const Resource* r = Resource::from<Resource>(resource);
    if (r) {
        rid = r->id();
        rd = const_cast<Resource*>(r)->GetDesc();
    } else if (resource && state_.context->has_resource(resource_id(resource))) {
        rid = resource_id(resource);
        rd = resource->GetDesc();
    }
    if (rid) {
        view = {rid, 0, 0, rd.DepthOrArraySize};
        if (rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D) {
            view = volume_rtv(rid, rd, desc);
        } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE1D) {
            view = line_target_view(rid, rd, desc->Texture1D.MipSlice, 0, 1);
        } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE1DARRAY) {
            view = line_target_view(rid, rd, desc->Texture1DArray.MipSlice,
                                    desc->Texture1DArray.FirstArraySlice, desc->Texture1DArray.ArraySize);
        } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2D) {
            view = {rid, desc->Texture2D.MipSlice, 0, 1};
        } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DMS) {
            view = {rid, 0, 0, 1};
        } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DARRAY) {
            view = {rid, desc->Texture2DArray.MipSlice, desc->Texture2DArray.FirstArraySlice,
                    view_slices(rd, desc->Texture2DArray.FirstArraySlice, desc->Texture2DArray.ArraySize)};
        } else if (desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY) {
            // Multisample textures have one mip, so only the slice range is chosen (as for the DSV).
            view = {rid, 0, desc->Texture2DMSArray.FirstArraySlice,
                    view_slices(rd, desc->Texture2DMSArray.FirstArraySlice, desc->Texture2DMSArray.ArraySize)};
        } else if (desc) {
            log_once("render-target view dimension not supported:", desc->ViewDimension);
            view = {};
        }
        // A TYPELESS color texture of any family takes RTVs in its family's formats (D3D-275; RGBA8 only before).
        const bool typeless_color = vulkan_format(rd.Format, false).typeless &&
                                    !(rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL);
        const bool typed_rgba8 = rd.Format == DXGI_FORMAT_R8G8B8A8_UNORM ||
            rd.Format == DXGI_FORMAT_R8G8B8A8_UNORM_SRGB || rd.Format == DXGI_FORMAT_R8G8B8A8_UINT;
        // An RGBA8 or BGRA8 texture whose castable list names the RTV's format in the other channel order, or
        // across B8G8R8X8 and B8G8R8A8, gets an RTV in that format.
        const DXGI_FORMAT asked = desc && desc->Format != DXGI_FORMAT_UNKNOWN ? desc->Format : rd.Format;
        const bool cast_listed = r && asked != rd.Format && rgba8_any_order(rd.Format) && rgba8_any_order(asked) &&
                                 r->lists_castable_format(asked);
        // A typed BGRA8 or B8G8R8X8 texture with a castable list refuses an RTV in another format the list
        // doesn't name, as a typed RGBA8 texture does. Without a list it keeps the image's format, as before.
        const bool typed_bgra8_listed = r && !typed_rgba8 && rgba8_any_order(rd.Format) &&
                                        r->has_castable_formats();
        if (rd.Format == DXGI_FORMAT_A8_UNORM || (desc && desc->Format == DXGI_FORMAT_A8_UNORM)) {
            const bool a8_target = rd.Format == DXGI_FORMAT_A8_UNORM &&
                                   (rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) && a_unorm_attachments.load();
            if (a8_target && (!desc || desc->Format == DXGI_FORMAT_UNKNOWN || desc->Format == DXGI_FORMAT_A8_UNORM))
                view.format = static_cast<bootytrap::ColorViewFormat>(VK_FORMAT_A8_UNORM_KHR);
            // An R8 view of an A8 texture: the image's R8_UNORM storage, listed in its formats.
            else if (a8_target && (desc->Format == DXGI_FORMAT_R8_UNORM || desc->Format == DXGI_FORMAT_R8_TYPELESS))
                view.format = static_cast<bootytrap::ColorViewFormat>(VK_FORMAT_R8_UNORM);
            else
                view = {};
        } else if (rd.Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP ||
                   (desc && desc->Format == DXGI_FORMAT_R9G9B9E5_SHAREDEXP)) {
            if (rd.Format != DXGI_FORMAT_R9G9B9E5_SHAREDEXP || !(rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET) ||
                (desc && desc->Format != DXGI_FORMAT_UNKNOWN && desc->Format != rd.Format))
                view = {};
        } else if (typeless_color || typed_rgba8 || cast_listed || typed_bgra8_listed) {
            const DXGI_FORMAT requested = asked;
            // A typed UNORM RGBA8 resource with a castable list may be viewed in a listed family format
            // (D3D-85's committed path, D3D-90's placed one): its image is mutable and lists the view
            // format, so the reinterpretation is the typeless path's. Only a UNORM image is advertised,
            // as that is what the clear path reinterprets.
            const bool listed = requested == rd.Format ||
                                (r && r->has_view_format_list() &&
                                 r->allows_view_format(vulkan_format(requested, false).format));
            // A UNORM view of an sRGB texture: the image lists its UNORM twin (lists_srgb_twin).
            const bool srgb_unorm = requested != rd.Format && r && r->srgb_twin() &&
                                    vulkan_format(requested, false).format ==
                                        srgb_storage_format(vulkan_format(rd.Format, false).format);
            if (typeless_color || cast_listed || srgb_unorm ||
                (requested != rd.Format && listed && rd.Format == DXGI_FORMAT_R8G8B8A8_UNORM)) {
                const bool msaa = rd.SampleDesc.Count > 1;
                const bool plain_1d = !msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE1D;
                const bool array_1d = !msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
                const bool plain_2d = !msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2D;
                const bool array_2d = !msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                const bool ms = msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DMS;
                const bool ms_array = msaa && desc && desc->ViewDimension == D3D12_RTV_DIMENSION_TEXTURE2DMSARRAY;
                const UINT plane = plain_2d ? desc->Texture2D.PlaneSlice :
                    array_2d ? desc->Texture2DArray.PlaneSlice : 0;
                const bool dim_ok = ((plain_1d || array_1d) && rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D) ||
                                    ((plain_2d || array_2d || ms || ms_array) &&
                                     rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D);
                // Subtraction keeps malformed layer ranges from overflowing during validation.
                if (!dim_ok || plane || !view.resource || view.mip >= rd.MipLevels ||
                    !view.layer_count || view.first_layer >= rd.DepthOrArraySize ||
                    view.layer_count > rd.DepthOrArraySize - view.first_layer ||
                    !(rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET)) {
                    view = {};
                } else {
                    // The view's own format, of the resource's family (B8G8R8X8 and B8G8R8A8 are two families
                    // that share Vulkan formats) or named by its castable list; the clear and the attachment
                    // view reinterpret the image in it.
                    const Format named = vulkan_format(requested, false);
                    const int family = bootytrap::detail::typeless_view_family(named.format);
                    const bool same_family =
                        alpha_unused(requested) == alpha_unused(rd.Format) &&
                        family == bootytrap::detail::typeless_view_family(vulkan_format(rd.Format, false).format);
                    if (named.typeless || named.rgb96 || !family || !(same_family || cast_listed))
                        view = {};
                    else
                        view.format = static_cast<bootytrap::ColorViewFormat>(named.format);
                    if (view.resource) {
                        const auto format = vulkan_format(requested, false);
                        VkFormatProperties properties{};
                        state_.format_properties(state_.info.physical, format.format, &properties);
                        if (!(properties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT)) view = {};
                    }
                }
            } else if (requested != rd.Format) {
                view = {}; // No typed-resource format casting is advertised by this backend.
            }
            if (!view.resource) log_once("unsupported typeless or RGBA8 RTV format/subresource:", int(requested));
        }
    } else if (resource) {
        stub("ID3D12Device::CreateRenderTargetView(resource from another device)");
    }
    std::memcpy(reinterpret_cast<void*>(destination.ptr), &view, sizeof(view));
}

void STDMETHODCALLTYPE Device::CreateDepthStencilView(ID3D12Resource* resource, const D3D12_DEPTH_STENCIL_VIEW_DESC* desc,
                                                      D3D12_CPU_DESCRIPTOR_HANDLE destination) {
    d3d12_trace::record("ID3D12Device::CreateDepthStencilView");
    if (!destination.ptr) return;
    bootytrap::TargetView view{};
    if (const Resource* r = Resource::from<Resource>(resource)) {
        const D3D12_RESOURCE_DESC rd = const_cast<Resource*>(r)->GetDesc();
        view = {r->id(), 0, 0, rd.DepthOrArraySize};
        if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE1D) {
            view = line_target_view(r->id(), rd, desc->Texture1D.MipSlice, 0, 1);
        } else if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE1DARRAY) {
            view = line_target_view(r->id(), rd, desc->Texture1DArray.MipSlice,
                                    desc->Texture1DArray.FirstArraySlice, desc->Texture1DArray.ArraySize);
        } else if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2D) {
            view = {r->id(), desc->Texture2D.MipSlice, 0, 1};
        } else if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2DMS) {
            view = {r->id(), 0, 0, 1};
        } else if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2DARRAY) {
            view = {r->id(), desc->Texture2DArray.MipSlice, desc->Texture2DArray.FirstArraySlice,
                    view_slices(rd, desc->Texture2DArray.FirstArraySlice, desc->Texture2DArray.ArraySize)};
        } else if (desc && desc->ViewDimension == D3D12_DSV_DIMENSION_TEXTURE2DMSARRAY) {
            // Multisample textures have one mip, so only the slice range is chosen.
            view = {r->id(), 0, desc->Texture2DMSArray.FirstArraySlice,
                    view_slices(rd, desc->Texture2DMSArray.FirstArraySlice, desc->Texture2DMSArray.ArraySize)};
        } else if (desc) {
            log_once("depth-stencil view dimension not supported:", desc->ViewDimension);
            view = {};
        }
        if (r->desc().Format == DXGI_FORMAT_A8_UNORM || (desc && desc->Format == DXGI_FORMAT_A8_UNORM)) view = {};
    } else if (resource) {
        stub("ID3D12Device::CreateDepthStencilView(resource from another device)");
    }
    std::memcpy(reinterpret_cast<void*>(destination.ptr), &view, sizeof(view));
}

void STDMETHODCALLTYPE Device::CopyDescriptors(UINT destination_ranges, const D3D12_CPU_DESCRIPTOR_HANDLE* destinations,
                                               const UINT* destination_sizes, UINT source_ranges,
                                               const D3D12_CPU_DESCRIPTOR_HANDLE* sources, const UINT* source_sizes,
                                               D3D12_DESCRIPTOR_HEAP_TYPE type) {
    if (!destinations || !sources) return;
    const std::size_t stride = descriptor_stride(type);
    UINT d = 0, s = 0, d_at = 0, s_at = 0;  // the range on each side, and the position in it
    while (d < destination_ranges && s < source_ranges) {
        if (d_at >= (destination_sizes ? destination_sizes[d] : 1) || !destinations[d].ptr) {
            ++d;
            d_at = 0;
        } else if (s_at >= (source_sizes ? source_sizes[s] : 1) || !sources[s].ptr) {
            ++s;
            s_at = 0;
        } else {
            const std::uintptr_t to = destinations[d].ptr + std::size_t(d_at++) * stride;
            const std::uintptr_t from = sources[s].ptr + std::size_t(s_at++) * stride;
            std::memmove(reinterpret_cast<std::uint8_t*>(to), reinterpret_cast<const std::uint8_t*>(from), stride);
            if (state_.info.raw_descriptors && type != D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) state_.raw_copy(to, from, 1);
            mirror_placed(to, stride);
        }
    }
}

void STDMETHODCALLTYPE Device::CreateConstantBufferView(const D3D12_CONSTANT_BUFFER_VIEW_DESC* desc,
                                                        D3D12_CPU_DESCRIPTOR_HANDLE destination) {
    d3d12_trace::record("ID3D12Device::CreateConstantBufferView");
    const PlacedWrite mirror{destination.ptr, kDescriptorSize};
    if (!destination.ptr) return;
    std::memset(reinterpret_cast<void*>(destination.ptr), 0, kDescriptorSize);
    if (!desc || !desc->BufferLocation || !desc->SizeInBytes) return;
    // The V# the console's own driver writes (GDK d3d12_xs.h, the inline CreateConstantBufferView:
    // D3D12XBOX_DESCRIPTOR_CONSTANT_BUFFER_VIEW_NATIVE_STRIDE / _FORMAT): STRIDE 16, NUM_RECORDS in 16-byte rows,
    // word 3 0x0002403C (FORMAT 0x24, OOB_SELECT 0). The hardware bounds a CBV by these words now (rdna2spirv
    // --native-buffers): s_buffer_load reads 0 past NUM_RECORDS * STRIDE, an idxen load past the last row. The
    // retail Scaleform batch shaders (VBatchVertexCxformEAlpha) load rows with buffer_load_dwordx4 idxen.
    const std::uint64_t address = desc->BufferLocation;
    const std::array<std::uint32_t, 4> words{std::uint32_t(address), std::uint32_t(address >> 32) | 0x00100000u,
                                             std::uint32_t((std::uint64_t(desc->SizeInBytes) + 15) >> 4),
                                             0x0002403Cu};
    std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
}

void STDMETHODCALLTYPE Device::CreateShaderResourceView(ID3D12Resource* resource,
                                                        const D3D12_SHADER_RESOURCE_VIEW_DESC* desc,
                                                        D3D12_CPU_DESCRIPTOR_HANDLE destination) {
    d3d12_trace::record("ID3D12Device::CreateShaderResourceView");
    const PlacedWrite mirror{destination.ptr, kDescriptorSize};
    using bootytrap::gfx10::ImageType;
    if (!destination.ptr) return;
    std::memset(reinterpret_cast<void*>(destination.ptr), 0, kDescriptorSize);
    // An acceleration structure's view names no resource, only the structure's GPU VA. The console's descriptor is
    // that VA in its first quadword: the RT shaders take the BVH base from bits 8..39 and the root node as VA >> 8
    // (rt3: left zero, every ray skipped traversal and read as a miss, so interiors lit as open sky)
    if (!resource && desc && desc->ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE) {
        const UINT64 va = desc->RaytracingAccelerationStructure.Location;
        std::memcpy(reinterpret_cast<void*>(destination.ptr), &va, sizeof(va));
        note_acceleration_structure_view(va);
        BT_INFO_FIRST(4, "d3d12", "acceleration-structure view: VA 0x%llx\n", static_cast<unsigned long long>(va));
        if (va & 0xff) log_once("acceleration-structure view VA not 256-byte aligned; low bits", int(va & 0xff));
        return;
    }
    const Resource* r = Resource::from<Resource>(resource);
    if (!r) {
        if (resource) stub("ID3D12Device::CreateShaderResourceView(resource from another device)");
        return;
    }
    if (r->desc().Flags & D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE) {
        log_once("shader-resource view denied by resource flags; format", int(r->desc().Format));
        return;
    }
    if (!r->image()) {
        if (!desc) {
            log_once("buffer SRV requires a description; width", int(r->desc().Width));
            return;
        }
        if (desc->ViewDimension != D3D12_SRV_DIMENSION_BUFFER) {
            log_once("shader-resource view dimension not supported for buffer:", desc->ViewDimension);
            return;
        }
        const UINT64 base_va = const_cast<Resource*>(r)->GetGPUVirtualAddress();
        const UINT64 width = r->desc().Width;
        if (!base_va || !desc->Buffer.NumElements || (desc->Buffer.Flags & ~D3D12_BUFFER_SRV_FLAG_RAW)) return;
        bootytrap::gfx10::Buffer buffer{};
        if (desc->Buffer.Flags & D3D12_BUFFER_SRV_FLAG_RAW) {
            if (desc->Format != DXGI_FORMAT_R32_TYPELESS || desc->Buffer.StructureByteStride != 0) return;
            if (desc->Buffer.FirstElement > width / 4) return;
            const UINT64 byte_off = desc->Buffer.FirstElement * 4;
            const UINT64 byte_size = UINT64(desc->Buffer.NumElements) * 4;
            if (byte_size > width - byte_off || byte_size > UINT32_MAX) return;
            buffer.address = base_va + byte_off;
            buffer.stride = 0;
            buffer.num_records = std::uint32_t(byte_size);
            buffer.format = bootytrap::gfx10::format_from_vulkan(VK_FORMAT_R32_UINT);
            buffer.oob_select = bootytrap::gfx10::OobSelect::raw;
        } else if (desc->Buffer.StructureByteStride != 0) {
            if (desc->Format != DXGI_FORMAT_UNKNOWN || desc->Buffer.StructureByteStride > 16383) return;
            const UINT64 stride = desc->Buffer.StructureByteStride;
            if (desc->Buffer.FirstElement > width / stride) return;
            const UINT64 byte_off = desc->Buffer.FirstElement * stride;
            const UINT64 byte_size = UINT64(desc->Buffer.NumElements) * stride;
            if (byte_size > width - byte_off) return;
            buffer.address = base_va + byte_off;
            buffer.stride = std::uint32_t(stride);
            buffer.num_records = desc->Buffer.NumElements;
            buffer.format = bootytrap::gfx10::format_from_vulkan(VK_FORMAT_R32_UINT);
            buffer.oob_select = bootytrap::gfx10::OobSelect::structured;
        } else {
            const Format fmt = vulkan_format(desc->Format, false);
            if (fmt.format == VK_FORMAT_UNDEFINED || fmt.typeless || !(fmt.aspects & VK_IMAGE_ASPECT_COLOR_BIT)) {
                log_once("buffer SRV format not supported:", int(desc->Format));
                return;
            }
            const VkFormat named = fmt.rgb96 ? rgb96_named_format(fmt.format) : fmt.format;
            const std::uint32_t code = bootytrap::gfx10::format_from_vulkan(named);
            const bootytrap::BlockFormat bf = footprint_block(fmt, VK_IMAGE_ASPECT_COLOR_BIT);
            if (!code || bf.block != 1 || !bf.bytes || bf.bytes > 16383) {
                log_once("buffer SRV format not supported:", int(desc->Format));
                return;
            }
            const UINT64 stride = bf.bytes;
            if (desc->Buffer.FirstElement > width / stride) return;
            const UINT64 byte_off = desc->Buffer.FirstElement * stride;
            const UINT64 byte_size = UINT64(desc->Buffer.NumElements) * stride;
            if (byte_size > width - byte_off) return;
            buffer.address = base_va + byte_off;
            buffer.stride = std::uint32_t(stride);
            buffer.num_records = desc->Buffer.NumElements;
            buffer.format = code;
            const bootytrap::gfx10::Swizzle channels = bootytrap::gfx10::format_swizzle(named);
            for (unsigned i = 0; i < 4; ++i) {
                const UINT from = D3D12_DECODE_SHADER_4_COMPONENT_MAPPING(i, desc->Shader4ComponentMapping);
                buffer.swizzle[i] = from < 4 ? channels[from]
                                    : from == D3D12_SHADER_COMPONENT_MAPPING_FORCE_VALUE_0
                                        ? bootytrap::gfx10::select_zero
                                        : bootytrap::gfx10::select_one;
            }
            buffer.oob_select = bootytrap::gfx10::OobSelect::structured;
        }
        const bootytrap::gfx10::BufferWords words = bootytrap::gfx10::encode(buffer);
        std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
        return;
    }
    TextureView view{};
    if (!desc) {
        const bool array = r->desc().DepthOrArraySize > 1;
        if (r->desc().Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && !array) {
            view.type = ImageType::image_1d;
            view.layer_count = 1;
        } else if (r->desc().Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D)
            view.type = ImageType::image_3d;
        else if (r->desc().SampleDesc.Count > 1)
            view.type = array ? ImageType::image_2d_msaa_array : ImageType::image_2d_msaa;
        else if (array)
            view.type = ImageType::image_2d_array;
    } else {
        view.format = desc->Format;
        view.mapping = desc->Shader4ComponentMapping;
        switch (desc->ViewDimension) {
        case D3D12_SRV_DIMENSION_TEXTURE1D:
            view.type = ImageType::image_1d;
            view.first_mip = desc->Texture1D.MostDetailedMip;
            view.mip_count = desc->Texture1D.MipLevels;
            view.layer_count = 1;
            view.min_lod = desc->Texture1D.ResourceMinLODClamp;
            break;
        case D3D12_SRV_DIMENSION_TEXTURE3D:
            view.type = bootytrap::gfx10::ImageType::image_3d;
            view.first_mip = desc->Texture3D.MostDetailedMip;
            view.mip_count = desc->Texture3D.MipLevels;
            view.min_lod = desc->Texture3D.ResourceMinLODClamp;
            break;
        case D3D12_SRV_DIMENSION_TEXTURE2DMS:
            view.type = ImageType::image_2d_msaa;
            view.layer_count = 1;
            break;
        case D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY:
            view.type = ImageType::image_2d_msaa_array;
            view.first_layer = desc->Texture2DMSArray.FirstArraySlice;
            view.layer_count = desc->Texture2DMSArray.ArraySize;
            break;
        case D3D12_SRV_DIMENSION_TEXTURE2D:
            view.first_mip = desc->Texture2D.MostDetailedMip;
            view.mip_count = desc->Texture2D.MipLevels;
            view.layer_count = 1;
            view.plane = desc->Texture2D.PlaneSlice;
            view.min_lod = desc->Texture2D.ResourceMinLODClamp;
            break;
        case D3D12_SRV_DIMENSION_TEXTURE2DARRAY:
            view.type = ImageType::image_2d_array;
            view.first_mip = desc->Texture2DArray.MostDetailedMip;
            view.mip_count = desc->Texture2DArray.MipLevels;
            view.first_layer = desc->Texture2DArray.FirstArraySlice;
            view.layer_count = desc->Texture2DArray.ArraySize;
            view.plane = desc->Texture2DArray.PlaneSlice;
            view.min_lod = desc->Texture2DArray.ResourceMinLODClamp;
            break;
        case D3D12_SRV_DIMENSION_TEXTURECUBE:
            view.type = ImageType::cube;
            view.first_mip = desc->TextureCube.MostDetailedMip;
            view.mip_count = desc->TextureCube.MipLevels;
            view.layer_count = 6;
            view.min_lod = desc->TextureCube.ResourceMinLODClamp;
            break;
        case D3D12_SRV_DIMENSION_TEXTURECUBEARRAY:
            view.type = ImageType::cube;
            view.first_mip = desc->TextureCubeArray.MostDetailedMip;
            view.mip_count = desc->TextureCubeArray.MipLevels;
            view.first_layer = desc->TextureCubeArray.First2DArrayFace;
            view.layer_count = desc->TextureCubeArray.NumCubes < ~0u / 6 ? desc->TextureCubeArray.NumCubes * 6 : ~0u;
            view.min_lod = desc->TextureCubeArray.ResourceMinLODClamp;
            break;
        default:
            log_once("shader-resource view dimension not supported:", desc->ViewDimension);
            return;
        }
    }
    write_image_descriptor(*r, view, destination, false);
}

void Device::write_buffer_uav(ID3D12Resource* resource, ID3D12Resource* counter, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                              D3D12_CPU_DESCRIPTOR_HANDLE destination) {
    namespace g = bootytrap::gfx10;
    const D3D12_RESOURCE_DESC& rd = Resource::from<Resource>(resource)->desc();
    if (!(rd.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
        log_once("unordered-access view of a buffer created without ALLOW_UNORDERED_ACCESS; flags", int(rd.Flags));
        return;
    }
    if (!desc || desc->ViewDimension != D3D12_UAV_DIMENSION_BUFFER) {
        log_once("unordered-access view of a buffer needs a buffer view description; dimension",
                 desc ? int(desc->ViewDimension) : -1);
        return;
    }
    const D3D12_BUFFER_UAV& view = desc->Buffer;
    const bool structured = desc->Format == DXGI_FORMAT_UNKNOWN;
    const bool raw = desc->Format == DXGI_FORMAT_R32_TYPELESS && (view.Flags & D3D12_BUFFER_UAV_FLAG_RAW);
    const bool typed = !structured && !raw;
    std::uint32_t format_code = 0, element_bytes = 0;
    g::Swizzle channels = g::identity_swizzle;
    if (typed) {
        // D3D12: a typed view has no RAW flag; its format is one of the typed-UAV formats the layer can name.
        const Format mapped = vulkan_format(desc->Format, false);
        const auto* layout = mapped.format != VK_FORMAT_UNDEFINED && !mapped.typeless && !mapped.rgb96 &&
                                     !(view.Flags & D3D12_BUFFER_UAV_FLAG_RAW)
                                 ? bootytrap::uav_clear::layout(mapped.format)
                                 : nullptr;
        format_code = layout ? g::format_from_vulkan(mapped.format) : 0;
        if (!format_code || format_code >= 128) {  // the V#'s FORMAT is 7 bits
            log_once("typed buffer unordered-access view format not supported; format", int(desc->Format));
            return;
        }
        element_bytes = layout->bytes;
        channels = g::format_swizzle(mapped.format);
    }
    const UINT64 unit = structured ? view.StructureByteStride : typed ? element_bytes : 4;
    if (!unit || unit > 0x3fff || view.FirstElement > rd.Width / unit ||
        (UINT64(view.FirstElement) + view.NumElements) > rd.Width / unit ||
        UINT64(view.NumElements) * (structured || typed ? 1 : 4) > ~0u) {
        log_once("unordered-access view of a buffer outside the resource or with a bad stride; elements",
                 int(view.NumElements));
        return;
    }
    // D3D12: a counter belongs to a structured view and sits in a buffer that allows unordered access, 4096-byte
    // aligned with room for its 4 bytes; with no counter resource the offset is 0.
    if (counter || view.CounterOffsetInBytes) {
        const Resource* c = counter ? Resource::from<Resource>(counter) : nullptr;
        const bool valid = c && !c->image() && structured &&
                           (c->desc().Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) &&
                           !(view.CounterOffsetInBytes % D3D12_UAV_COUNTER_PLACEMENT_ALIGNMENT) &&
                           UINT64(view.CounterOffsetInBytes) + 4 <= c->desc().Width;
        if (!valid) {
            log_once("unordered-access view counter refused (a structured view, a buffer that allows unordered "
                     "access, a 4096-aligned offset inside it); offset",
                     int(view.CounterOffsetInBytes));
            return;
        }
    }
    const UINT64 va = resource->GetGPUVirtualAddress();
    const UINT64 counter_va = counter ? counter->GetGPUVirtualAddress() : 0;
    if (!va || (counter && !counter_va)) return;
    g::Buffer buffer{};
    buffer.address = va + view.FirstElement * unit;
    buffer.stride = structured || typed ? std::uint32_t(unit) : 0;
    buffer.num_records = std::uint32_t(structured || typed ? view.NumElements : UINT64(view.NumElements) * 4);
    buffer.format = format_code;
    buffer.swizzle = channels;
    buffer.oob_select = typed ? g::OobSelect::structured
                              : structured ? g::OobSelect::structured_with_offset : g::OobSelect::raw;
    const g::BufferWords words = g::encode(buffer);
    std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
    if (counter) {
        g::Buffer counter_buffer{};
        counter_buffer.address = counter_va + view.CounterOffsetInBytes;
        counter_buffer.num_records = 4;
        counter_buffer.oob_select = g::OobSelect::raw;
        const g::BufferWords counter_words = g::encode(counter_buffer);
        std::memcpy(reinterpret_cast<char*>(destination.ptr) + sizeof(words), counter_words.data(),
                    sizeof(counter_words));
    }
}

void Device::depth_plane_uav(const Resource& r, const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                             D3D12_CPU_DESCRIPTOR_HANDLE destination) {
    const D3D12_RESOURCE_DESC& rd = r.desc();
    UINT plane = 0;
    if (desc && desc->ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D) plane = desc->Texture2D.PlaneSlice;
    if (desc && desc->ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY) plane = desc->Texture2DArray.PlaneSlice;
    if (desc && (desc->Format == DXGI_FORMAT_R8_UINT || desc->Format == DXGI_FORMAT_X24_TYPELESS_G8_UINT ||
                 desc->Format == DXGI_FORMAT_X32_TYPELESS_G8X24_UINT || desc->Format == kXboxX16G8))
        plane = 1;
    const VkImageAspectFlags aspect = plane ? VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
    const bool array = rd.DepthOrArraySize > 1;
    const bool dimension_ok = !desc ? rd.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D :
        desc->ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D || desc->ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2DARRAY;
    if (plane > 1 || !(r.aspects() & aspect) || rd.SampleDesc.Count != 1 || !dimension_ok) {
        log_once("depth texture UAV with no colour twin; resource format", int(rd.Format));
        return;
    }
    ID3D12Resource* twin = r.twin(plane);
    if (!twin) {
        static std::mutex creating;
        std::lock_guard lock(creating);
        twin = r.twin(plane);
        if (!twin) {
            D3D12_RESOURCE_DESC t = rd;
            // The twin has the plane's own bits: a 32-bit twin of the console's D16S8 (stored D16_UNORM_S8_UINT)
            // put float bits into 16-bit depth, and the tiled lighting's EQUAL test missed whole tiles (sp354)
            const bool d16 = r.format() == VK_FORMAT_D16_UNORM || r.format() == VK_FORMAT_D16_UNORM_S8_UINT;
            t.Format = plane ? DXGI_FORMAT_R8_UINT : d16 ? DXGI_FORMAT_R16_UNORM : DXGI_FORMAT_R32_FLOAT;
            t.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
            t.Alignment = 0;
            t.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
            D3D12_HEAP_PROPERTIES heap{};
            heap.Type = D3D12_HEAP_TYPE_DEFAULT;
            creating_depth_twin = true;
            const HRESULT hr = CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &t,
                                                       D3D12_RESOURCE_STATE_UNORDERED_ACCESS, nullptr,
                                                       __uuidof(ID3D12Resource), reinterpret_cast<void**>(&twin));
            creating_depth_twin = false;
            if (FAILED(hr) || !twin) {
                log_once("depth twin creation failed; HRESULT", int(hr));
                return;
            }
            r.set_twin(plane, twin);
            BT_INFO("d3d12", "depth twin: %llux%u x%u, %u mips, DXGI format %d plane %u -> twin format %d\n",
                    (unsigned long long)rd.Width, rd.Height, unsigned(rd.DepthOrArraySize), unsigned(rd.MipLevels),
                    int(rd.Format), plane, int(t.Format));
        }
    }
    D3D12_UNORDERED_ACCESS_VIEW_DESC view{};
    if (desc) {
        view = *desc;
    } else {
        view.ViewDimension = array ? D3D12_UAV_DIMENSION_TEXTURE2DARRAY : D3D12_UAV_DIMENSION_TEXTURE2D;
        if (array) view.Texture2DArray.ArraySize = rd.DepthOrArraySize;
    }
    view.Format = twin->GetDesc().Format;
    if (view.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D) view.Texture2D.PlaneSlice = 0;
    else view.Texture2DArray.PlaneSlice = 0;
    CreateUnorderedAccessView(twin, nullptr, &view, destination);
}

void STDMETHODCALLTYPE Device::CreateUnorderedAccessView(ID3D12Resource* resource, ID3D12Resource* counter,
                                                         const D3D12_UNORDERED_ACCESS_VIEW_DESC* desc,
                                                         D3D12_CPU_DESCRIPTOR_HANDLE destination) {
    d3d12_trace::record("ID3D12Device::CreateUnorderedAccessView");
    const PlacedWrite mirror{destination.ptr, kDescriptorSize};
    if (!destination.ptr) return;
    std::memset(reinterpret_cast<void*>(destination.ptr), 0, kDescriptorSize);
    const Resource* r = Resource::from<Resource>(resource);
    if (!r) {
        if (resource) stub("ID3D12Device::CreateUnorderedAccessView(resource from another device)");
        return;
    }
    if (!r->image()) return write_buffer_uav(resource, counter, desc, destination);
    if (counter) {
        log_once("unordered-access view of a texture with a counter resource; dimension", int(r->desc().Dimension));
        return;
    }
    if (!(r->desc().Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
        // The console writes depth and stencil planes from compute; here the view writes the plane's colour twin
        if (r->desc().Flags & D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)
            return depth_plane_uav(*r, desc, destination);
        log_once("unordered-access view of a texture created without ALLOW_UNORDERED_ACCESS; flags",
                 int(r->desc().Flags));
        return;
    }
    TextureView view{};
    view.mip_count = 1;
    if (!desc) {
        const bool array = r->desc().DepthOrArraySize > 1;
        if (r->desc().Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D)
            view.type = bootytrap::gfx10::ImageType::image_3d;
        else if (r->desc().Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE1D && !array) {
            view.type = bootytrap::gfx10::ImageType::image_1d;
            view.layer_count = 1;
        } else if (array)
            view.type = bootytrap::gfx10::ImageType::image_2d_array;
    } else {
        view.format = desc->Format;
        switch (desc->ViewDimension) {
        case D3D12_UAV_DIMENSION_TEXTURE1D:
            view.type = bootytrap::gfx10::ImageType::image_1d;
            view.first_mip = desc->Texture1D.MipSlice;
            view.layer_count = 1;
            break;
        case D3D12_UAV_DIMENSION_TEXTURE2D:
            view.first_mip = desc->Texture2D.MipSlice;
            view.layer_count = 1;
            view.plane = desc->Texture2D.PlaneSlice;
            break;
        case D3D12_UAV_DIMENSION_TEXTURE2DARRAY:
            view.type = bootytrap::gfx10::ImageType::image_2d_array;
            view.first_mip = desc->Texture2DArray.MipSlice;
            view.first_layer = desc->Texture2DArray.FirstArraySlice;
            view.layer_count = desc->Texture2DArray.ArraySize;
            view.plane = desc->Texture2DArray.PlaneSlice;
            break;
        case D3D12_UAV_DIMENSION_TEXTURE3D: {
            // A Vulkan 3D storage view holds every W slice of its mip: a view of only some of them is refused
            const D3D12_TEX3D_UAV& volume = desc->Texture3D;
            const UINT depth = std::max<UINT>(1, r->desc().DepthOrArraySize >> volume.MipSlice);
            if (volume.FirstWSlice != 0 || (volume.WSize != UINT(-1) && volume.WSize != depth)) {
                log_once("unordered-access view of some W slices of a volume; first slice",
                         int(volume.FirstWSlice));
                return;
            }
            view.type = bootytrap::gfx10::ImageType::image_3d;
            view.first_mip = volume.MipSlice;
            break;
        }
        default:
            log_once("unordered-access view dimension not supported:", desc->ViewDimension);
            return;
        }
    }
    // B8G8R8X8 has no typed UAV, so no format of its family gives an unordered-access view.
    if (alpha_unused(r->desc().Format) || alpha_unused(view.format)) {
        log_once("unordered-access view of a B8G8R8X8 format; format", int(view.format));
        return;
    }
    write_image_descriptor(*r, view, destination, true);
    state_.context->note_shader_image(r->id());
}

void STDMETHODCALLTYPE Device::CreateSampler(const D3D12_SAMPLER_DESC* desc,
                                             D3D12_CPU_DESCRIPTOR_HANDLE destination) {
    d3d12_trace::record("ID3D12Device::CreateSampler");
    const PlacedWrite mirror{destination.ptr, kSamplerDescriptorSize};
    if (!destination.ptr) return;
    std::memset(reinterpret_cast<void*>(destination.ptr), 0, kSamplerDescriptorSize);
    if (!desc) return;
    const bootytrap::gfx10::SamplerWords words = bootytrap::gfx10::encode(sampler_descriptor(*desc, &state_));
    std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
    state_.bind_sampler(words);
    write_raw_sampler(words, destination);
}

void Device::write_raw_sampler(const bootytrap::gfx10::SamplerWords& words, D3D12_CPU_DESCRIPTOR_HANDLE destination) {
    if (!state_.info.raw_descriptors) return;
    bootytrap::gfx10::SamplerWords real{};
    if (!state_.raw_sampler(words, real)) {
        // CreateSampler writes the synthetic S# first. A raw-ABI shader treats those bytes as RADV's sampler
        // descriptor, so silently leaving them in the heap turns a registration failure into incorrect sampling.
        BT_WARN_FIRST(32, "raw sampler",
                      "no RADV descriptor for S# %08x %08x %08x %08x at heap slot %p; synthetic bytes remain\n",
                      words[0], words[1], words[2], words[3], reinterpret_cast<void*>(destination.ptr));
        return;
    }
    const auto source = bootytrap::gfx10::decode(words);
    const auto radv = bootytrap::gfx10::decode(real);
    const auto is_wrap = [](bootytrap::gfx10::AddressMode mode) {
        return mode == bootytrap::gfx10::AddressMode::wrap;
    };
    if (is_wrap(source.address_u) != is_wrap(radv.address_u) ||
        is_wrap(source.address_v) != is_wrap(radv.address_v) ||
        is_wrap(source.address_w) != is_wrap(radv.address_w)) {
        BT_WARN_FIRST(32, "raw sampler",
                      "S# address modes changed wrap behavior U/V/W %u/%u/%u -> RADV %u/%u/%u; descriptor %08x %08x %08x %08x\n",
                      unsigned(source.address_u), unsigned(source.address_v), unsigned(source.address_w),
                      unsigned(radv.address_u), unsigned(radv.address_v), unsigned(radv.address_w),
                      real[0], real[1], real[2], real[3]);
    }
    const std::uint64_t trace = sw::get(sw::RAW_SAMPLER_TRACE);
    if (trace) {
        static std::atomic<std::uint64_t> traced{0};
        if (traced.fetch_add(1, std::memory_order_relaxed) < trace) {
            BT_INFO("raw sampler",
                    "S# %08x %08x %08x %08x addr %u/%u/%u filter %u/%u/%u -> RADV %08x %08x %08x %08x "
                    "addr %u/%u/%u filter %u/%u/%u at heap slot %p\n",
                    words[0], words[1], words[2], words[3],
                    unsigned(source.address_u), unsigned(source.address_v), unsigned(source.address_w),
                    unsigned(source.mag_filter), unsigned(source.min_filter), unsigned(source.mip_filter),
                    real[0], real[1], real[2], real[3],
                    unsigned(radv.address_u), unsigned(radv.address_v), unsigned(radv.address_w),
                    unsigned(radv.mag_filter), unsigned(radv.min_filter), unsigned(radv.mip_filter),
                    reinterpret_cast<void*>(destination.ptr));
        }
    }
    std::memcpy(reinterpret_cast<void*>(destination.ptr), real.data(), sizeof(real));
}

void STDMETHODCALLTYPE Device::CreateSampler2(const D3D12_SAMPLER_DESC2* desc,
                                              D3D12_CPU_DESCRIPTOR_HANDLE destination) {
    d3d12_trace::record("ID3D12Device11::CreateSampler2");
    const PlacedWrite mirror{destination.ptr, kSamplerDescriptorSize};
    if (!destination.ptr || !desc) return;
    const char* refusal = sampler2_refusal(*desc);
    if (refusal) {
        log_once(refusal, desc->Flags);
        return;
    }
    const bootytrap::gfx10::SamplerWords words = sampler2_words(*desc);
    std::memset(reinterpret_cast<void*>(destination.ptr), 0, kSamplerDescriptorSize);
    std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
    state_.bind_sampler(words);
    write_raw_sampler(words, destination);
}

bootytrap::gfx10::SamplerWords Device::sampler2_words(const D3D12_SAMPLER_DESC2& desc) {
    const bool uint_border = desc.Flags & D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR;
    D3D12_SAMPLER_DESC base{desc.Filter,     desc.AddressU,      desc.AddressV,       desc.AddressW,
                            desc.MipLODBias, desc.MaxAnisotropy, desc.ComparisonFunc, {},
                            desc.MinLOD,     desc.MaxLOD};
    if (!uint_border) std::memcpy(base.BorderColor, desc.FloatBorderColor, sizeof(base.BorderColor));
    bootytrap::gfx10::Sampler sampler = sampler_descriptor(base, uint_border ? nullptr : &state_);
    if (uint_border) {
        // The S#'s border types are the float ones', plus the layer's integer mark (kIntegerBorderPtr), which
        // gives the integer border its own key and VK_BORDER_COLOR_INT_* in Vulkan.
        namespace g = bootytrap::gfx10;
        const UINT* c = desc.UintBorderColor;
        const bool black = c[0] == 0 && c[1] == 0 && c[2] == 0;
        if (black && c[3] == 0) {
            sampler.border_color = g::BorderColor::transparent_black;
        } else if (black && c[3] == 1) {
            sampler.border_color = g::BorderColor::opaque_black;
        } else if (c[0] == 1 && c[1] == 1 && c[2] == 1 && c[3] == 1) {
            sampler.border_color = g::BorderColor::opaque_white;
        } else {
            sampler.border_color = g::BorderColor::table;
            sampler.border_color_index = state_.register_border_color(true, c);
        }
        sampler.integer_border = true;
    }
    sampler.unnormalized = desc.Flags & D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES;
    return bootytrap::gfx10::encode(sampler);
}

void Device::register_static_samplers(const rt::rootsig::RootSignature& signature) {
    for (const rt::rootsig::StaticSampler& s : signature.static_samplers) {
        D3D12_SAMPLER_DESC2 desc{};
        desc.Filter = D3D12_FILTER(s.filter);
        desc.AddressU = D3D12_TEXTURE_ADDRESS_MODE(s.address_u);
        desc.AddressV = D3D12_TEXTURE_ADDRESS_MODE(s.address_v);
        desc.AddressW = D3D12_TEXTURE_ADDRESS_MODE(s.address_w);
        desc.MipLODBias = s.mip_lod_bias;
        desc.MaxAnisotropy = s.max_anisotropy;
        desc.ComparisonFunc = D3D12_COMPARISON_FUNC(s.comparison_func);
        desc.MinLOD = s.min_lod;
        desc.MaxLOD = s.max_lod;
        desc.Flags = D3D12_SAMPLER_FLAGS(s.flags);
        const bool white = s.border_color == D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE ||
                           s.border_color == D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT;
        if (s.border_color == D3D12_STATIC_BORDER_COLOR_OPAQUE_BLACK_UINT ||
            s.border_color == D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT) {
            desc.Flags |= D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR;
            desc.UintBorderColor[0] = desc.UintBorderColor[1] = desc.UintBorderColor[2] = white ? 1u : 0u;
            desc.UintBorderColor[3] = 1;
        } else if (s.border_color > D3D12_STATIC_BORDER_COLOR_OPAQUE_WHITE_UINT ||
                   (desc.Flags & D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR)) {
            // A value past the enum, or the UINT flag with a float border: not a sampler D3D12 defines.
            log_once("static sampler not registered: border colour and flags do not go together; border colour",
                     int(s.border_color));
            continue;
        } else {
            desc.FloatBorderColor[0] = desc.FloatBorderColor[1] = desc.FloatBorderColor[2] = white ? 1.0f : 0.0f;
            desc.FloatBorderColor[3] =
                s.border_color == D3D12_STATIC_BORDER_COLOR_TRANSPARENT_BLACK ? 0.0f : 1.0f;
        }
        if (sampler2_refusal(desc)) {
            log_once("static sampler not registered: a sampler CreateSampler2 refuses; flags", int(desc.Flags));
            continue;
        }
        if (!state_.bind_sampler(sampler2_words(desc)))
            log_once("static sampler not registered: no room in the bindless set; register",
                     int(s.shader_register));
    }
}

const char* Device::sampler2_refusal(const D3D12_SAMPLER_DESC2& desc) {
    if (desc.Flags & ~UINT(D3D12_SAMPLER_FLAG_UINT_BORDER_COLOR | D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES))
        return "CreateSampler2 refused: unknown sampler flags; flags";
    if (!(desc.Flags & D3D12_SAMPLER_FLAG_NON_NORMALIZED_COORDINATES)) return nullptr;
    if (D3D12_DECODE_MIN_FILTER(desc.Filter) != D3D12_DECODE_MAG_FILTER(desc.Filter) ||
        D3D12_DECODE_MIP_FILTER(desc.Filter) != D3D12_FILTER_TYPE_POINT ||
        D3D12_DECODE_IS_ANISOTROPIC_FILTER(desc.Filter) ||
        D3D12_DECODE_FILTER_REDUCTION(desc.Filter) == D3D12_FILTER_REDUCTION_TYPE_COMPARISON)
        return "CreateSampler2 refused: non-normalized sampler filter; flags";
    const auto clamps = [](D3D12_TEXTURE_ADDRESS_MODE m) {
        return m == D3D12_TEXTURE_ADDRESS_MODE_CLAMP || m == D3D12_TEXTURE_ADDRESS_MODE_BORDER ||
               m == D3D12_TEXTURE_ADDRESS_MODE(6);  // the console's HALF_BORDER
    };
    if (!clamps(desc.AddressU) || !clamps(desc.AddressV))
        return "CreateSampler2 refused: non-normalized sampler address mode; flags";
    if (desc.MinLOD != 0 || desc.MaxLOD != 0 || desc.MipLODBias != 0)
        return "CreateSampler2 refused: non-normalized sampler LOD; flags";
    return nullptr;
}

void Device::write_image_descriptor(const Resource& resource, const TextureView& view,
                                    D3D12_CPU_DESCRIPTOR_HANDLE destination, bool storage) {
    bootytrap::gfx10::Image image{};
    if (!image_descriptor(resource, view, image)) return;
    const bootytrap::gfx10::ImageWords words = bootytrap::gfx10::encode(image);
    const bool registered = state_.bind_image(words, image, resource.image(), resource.format(),
                                              resource.aspects(), storage, resource.has_view_format_list(),
                                              resource.r9g9b9e5_as_r32_uint(), resource.e5_views());
    if (registered && resource.sparse_image()) state_.context->note_shader_image(resource.id());
    if (state_.info.raw_descriptors) {
        // RADV's descriptor of the view (a null one without a view): the hardware reads it as the console's would
        state_.raw_write_image(destination.ptr, words, storage);
        return;
    }
    if (bootytrap::gfx10::multisampled(image.type) && !registered) return;
    std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
}
}  // namespace vkd

std::uint64_t image_address_of(ID3D12Resource* resource) {
    const vkd::Resource* r = vkd::Resource::from<vkd::Resource>(resource);
    return r ? r->image_address() : 0;
}

bool raw_synthetic_words(ID3D12Resource* resource, std::uintptr_t slot, std::array<std::uint32_t, 8>& out) {
    const vkd::Resource* r = vkd::Resource::from<vkd::Resource>(resource);
    if (!r || !r->device_state().info.raw_descriptors) return false;
    bootytrap::gfx10::ImageWords words{};
    if (!const_cast<vkd::DeviceState&>(r->device_state()).raw_synthetic(slot, words)) return false;
    std::memcpy(out.data(), words.data(), sizeof(words));
    return true;
}

bool alias_retired_texture(ID3D12Resource* old_resource, ID3D12Resource* replacement, std::uint64_t& old_address,
                           std::uint64_t& new_address) {
    const vkd::Resource* o = vkd::Resource::from<vkd::Resource>(old_resource);
    const vkd::Resource* n = vkd::Resource::from<vkd::Resource>(replacement);
    if (!o || !n || !o->image_address() || !n->image_address()) return false;
    old_address = o->image_address();
    new_address = n->image_address();
    return const_cast<vkd::DeviceState&>(o->device_state()).alias_image(old_address, new_address);
}

bool write_buffer_uav_at(const D3D12_UNORDERED_ACCESS_VIEW_DESC& desc, std::uint64_t va, std::uint64_t width,
                         D3D12_CPU_DESCRIPTOR_HANDLE destination) {
    namespace g = bootytrap::gfx10;
    const PlacedWrite mirror{destination.ptr, kDescriptorSize};
    if (!destination.ptr || !va || desc.ViewDimension != D3D12_UAV_DIMENSION_BUFFER) return false;
    const D3D12_BUFFER_UAV& view = desc.Buffer;
    const bool structured = desc.Format == DXGI_FORMAT_UNKNOWN;
    const bool raw = desc.Format == DXGI_FORMAT_R32_TYPELESS && (view.Flags & D3D12_BUFFER_UAV_FLAG_RAW);
    const bool typed = !structured && !raw;
    std::uint32_t format_code = 0, element_bytes = 0;
    g::Swizzle channels = g::identity_swizzle;
    if (typed) {
        const Format mapped = vulkan_format(desc.Format, false);
        const auto* layout = mapped.format != VK_FORMAT_UNDEFINED && !mapped.typeless && !mapped.rgb96 &&
                                     !(view.Flags & D3D12_BUFFER_UAV_FLAG_RAW)
                                 ? bootytrap::uav_clear::layout(mapped.format)
                                 : nullptr;
        format_code = layout ? g::format_from_vulkan(mapped.format) : 0;
        if (!format_code || format_code >= 128) return false;
        element_bytes = layout->bytes;
        channels = g::format_swizzle(mapped.format);
    }
    const std::uint64_t unit = structured ? view.StructureByteStride : typed ? element_bytes : 4;
    if (!unit || unit > 0x3fff || (width && (view.FirstElement + view.NumElements) > width / unit)) return false;
    g::Buffer buffer{};
    buffer.address = va + view.FirstElement * unit;
    buffer.stride = structured || typed ? std::uint32_t(unit) : 0;
    buffer.num_records = std::uint32_t(structured || typed ? view.NumElements : std::uint64_t(view.NumElements) * 4);
    buffer.format = format_code;
    buffer.swizzle = channels;
    buffer.oob_select = typed ? g::OobSelect::structured
                              : structured ? g::OobSelect::structured_with_offset : g::OobSelect::raw;
    const g::BufferWords words = g::encode(buffer);
    std::memset(reinterpret_cast<void*>(destination.ptr), 0, kDescriptorSize);
    std::memcpy(reinterpret_cast<void*>(destination.ptr), words.data(), sizeof(words));
    return true;
}

void set_descriptor_heap_placement(DescriptorHeapPlacement placement) {
    g_heap_placement.store(placement, std::memory_order_release);
}

// DEBUG, uncommitted: the title-side bytes of a placed heap at arena VA `va` (what sync_placed_descriptor_heaps copies
// from), and the heap's arena range; false when no placed heap covers it.
bool diag_read_placed_title(std::uint64_t va, void* out, std::size_t bytes, std::uint64_t* heap_va, std::uint64_t* heap_bytes,
                            const void** title) {
    DeviceState* state = g_arena_state;
    if (!state || !state->arena.mapped) return false;
    std::lock_guard lock(g_placed_heaps_mutex);
    for (const PlacedHeap& h : g_placed_heaps) {
        const std::uint64_t start = std::uint64_t(h.arena - state->arena.mapped);
        if (va < start || va + bytes > start + h.bytes) continue;
        std::memcpy(out, h.cpu + (va - start), bytes);
        *heap_va = start;
        *heap_bytes = h.bytes;
        *title = h.cpu;
        return true;
    }
    return false;
}

rt::memory::ReadResult read_table_view(std::uint64_t table_va, void* out, std::size_t n, rt::memory::TableSide side,
                                       rt::memory::PlacedHeapRange* heap) {
    using rt::memory::Source;
    using rt::memory::TableSide;
    if (side == TableSide::gpu_now) return rt::memory::read_gpu(table_va, out, n);
    auto* bytes = static_cast<std::uint8_t*>(out);
    if (side == TableSide::fast) {
        if (const Source source = read_placed_title(table_va, bytes, n); source != Source::none)
            return {source, n, true};
        copy_readable(bytes, table_va, n);
        return {Source::title_cpu, n, title_readable(table_va, n)};
    }
    rt::memory::PlacedHeapRange found;
    if (diag_read_placed_title(table_va, out, n, &found.va, &found.bytes, &found.title)) {
        if (heap) *heap = found;
        return {Source::placed_heap_title, n, true};
    }
    if (side == TableSide::placed_title) return {};
    // A descriptor at a time: a read that runs into an unreadable page fails whole
    std::size_t done = 0;
    for (; done < n; done += descriptor_size) {
        if (!rt::os::fault::copy(bytes + done, reinterpret_cast<const void*>(std::uintptr_t(table_va) + done),
                                 std::min<std::size_t>(descriptor_size, n - done)))
            break;
    }
    done = std::min(done, n);
    return {Source::title_cpu, done, done == n};
}

void sync_table_descriptors(std::uint64_t table, std::uint32_t count) {
    DeviceState* state = g_arena_state;
    if (!state || !state->arena.mapped || !table || !count) return;
    std::lock_guard lock(g_placed_heaps_mutex);
    for (const PlacedHeap& h : g_placed_heaps) {
        const std::uint64_t start = std::uint64_t(h.arena - state->arena.mapped);
        if (table < start || table >= start + h.bytes) continue;
        if (h.direct) return;  // the GPU reads the title's bytes there
        const std::size_t offset = std::size_t(table - start);
        const std::size_t end =
            offset + std::size_t(std::min<std::uint64_t>(std::uint64_t(count) * descriptor_size, h.bytes - offset));
        // Only the descriptors that changed since the last write reach the BAR, in runs (sp213: the whole tables
        // of every submit were rewritten, a third of the submit thread in the world)
        std::uint8_t* shadow = h.shadow.get();
        static auto& compared = bootytrap::stats::named("table_descriptors.compared_bytes");
        static auto& written = bootytrap::stats::named("table_descriptors.written_bytes");
        static auto& calls = bootytrap::stats::named("table_descriptors.calls");
        static auto& widest = bootytrap::stats::named("table_descriptors.widest_bytes");
        compared.fetch_add(std::int64_t(end - offset), std::memory_order_relaxed);
        calls.fetch_add(1, std::memory_order_relaxed);
        for (std::int64_t w = widest.load(std::memory_order_relaxed); std::int64_t(end - offset) > w &&
             !widest.compare_exchange_weak(w, std::int64_t(end - offset), std::memory_order_relaxed);) {}
        for (std::size_t at = offset; at < end;) {
            const std::size_t n = std::min<std::size_t>(descriptor_size, end - at);
            if (!std::memcmp(h.cpu + at, shadow + at, n)) {
                at += n;
                continue;
            }
            std::size_t run = at + n;
            while (run < end) {
                const std::size_t m = std::min<std::size_t>(descriptor_size, end - run);
                if (!std::memcmp(h.cpu + run, shadow + run, m)) break;
                run += m;
            }
            std::memcpy(h.arena + at, h.cpu + at, run - at);
            std::memcpy(shadow + at, h.cpu + at, run - at);
            bootytrap::copy_ledger::note(bootytrap::copy_ledger::kTableDescriptors, run - at);
            written.fetch_add(std::int64_t(run - at), std::memory_order_relaxed);
            at = run;
        }
        return;
    }
}

void diff_placed_heaps() {
    static const bool on = sw::get(sw::HEAP_DIFF);
    static std::atomic<std::uint32_t> submits{0};
    if (!on || submits.fetch_add(1, std::memory_order_relaxed) % 300) return;
    DeviceState* state = g_arena_state;
    if (!state || !state->arena.mapped) return;
    std::lock_guard lock(g_placed_heaps_mutex);
    for (const PlacedHeap& h : g_placed_heaps) {
        if (h.direct) {
            // The GPU reads the title's slab pages here, not the arena copy: check each page is still bound to the
            // slab page that backs its title address now
            std::size_t stale = 0, shown = 0;
            for (std::size_t page = 0; page < h.bound.size(); ++page) {
                std::uint64_t memory = 0, offset = 0;
                const std::uint64_t va = reinterpret_cast<std::uint64_t>(h.cpu) + page * DeviceState::Window::kPage;
                const bool slab = rt::d3d12_xs::title_slab_page(va, memory, offset);
                if (slab && memory == h.bound[page].first && offset == h.bound[page].second) continue;
                ++stale;
                if (shown++ < 8)
                    BT_INFO("d3d12", "heap diff: direct heap %p page %zu (VA 0x%llx): bound to memory 0x%llx + 0x%llx, "
                            "title now %s 0x%llx + 0x%llx\n", static_cast<const void*>(h.cpu), page,
                            (unsigned long long)va, (unsigned long long)h.bound[page].first,
                            (unsigned long long)h.bound[page].second, slab ? "on" : "NOT on a slab,",
                            (unsigned long long)memory, (unsigned long long)offset);
            }
            BT_INFO("d3d12", "heap diff: direct heap %p (%zu MiB) submit %u: %zu of %zu pages bound elsewhere than "
                    "their title memory now\n", static_cast<const void*>(h.cpu), h.bytes >> 20, submits.load(), stale,
                    h.bound.size());
            continue;
        }
        std::size_t links = 0, other = 0, shown = 0;
        std::map<std::size_t, std::size_t> per_mib;
        for (std::size_t at = 0; at + kDescriptorSize <= h.bytes; at += kDescriptorSize) {
            if (!std::memcmp(h.cpu + at, h.arena + at, kDescriptorSize)) continue;
            // the title's free list keeps the next index in a free slot's first dword (0x1455ac240, 0x144fb0580)
            if (!std::memcmp(h.cpu + at + 4, h.arena + at + 4, kDescriptorSize - 4)) {
                ++links;
                continue;
            }
            ++other;
            ++per_mib[at >> 20];
            if (shown++ < 4) {
                std::uint32_t t[8], a[8];
                std::memcpy(t, h.cpu + at, sizeof t);
                std::memcpy(a, h.arena + at, sizeof a);
                BT_INFO("d3d12", "heap diff: heap %p slot %zu title %08x %08x %08x %08x %08x %08x %08x %08x arena "
                         "%08x %08x %08x %08x %08x %08x %08x %08x\n", static_cast<const void*>(h.cpu),
                         at / kDescriptorSize, t[0], t[1], t[2], t[3], t[4], t[5], t[6], t[7], a[0], a[1], a[2], a[3],
                         a[4], a[5], a[6], a[7]);
            }
        }
        std::string buckets;
        for (const auto& [mib, n] : per_mib) buckets += " " + std::to_string(mib) + "M:" + std::to_string(n);
        BT_INFO("d3d12", "heap diff: heap %p (%zu MiB) submit %u: %zu slots differ, %zu free-list links;%s\n",
                 static_cast<const void*>(h.cpu), h.bytes >> 20, submits.load(), other, links, buckets.c_str());
    }
}
}  // namespace rt::d3d12
