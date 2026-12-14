# C++ code style

## Braces

Every `if`, `else` and `else if` body has braces, a single statement too. No `if (...) return;` on one line.

```cpp
if (!hooks || !hooks[0]) {
    return;
}

if (FAILED(rt::d3d12::create_vulkan_core(rt::d3d12::QueueTestSettings::apply))) {
    std::fprintf(stderr, "warning: the Vulkan device could not be made at startup\n");
} else if (const rt::xmem::TitleSlabs slabs = rt::d3d12::title_slab_api(); slabs.allocate) {
    rt::xmem::set_title_slabs(slabs);
}
```

## Blank lines

A blank line separates the steps of a function:

- before and after an `if` block (unless it opens or closes the enclosing block);
- after a group of declarations, before the code that uses them;
- between calls that do different things;
- before the final `return` that follows other statements.

```cpp
void place_heaps_through(void* const* hooks, const char* module) {
    if (!hooks || !hooks[0]) {
        return;
    }

    g_title_xmem_alloc = reinterpret_cast<TitleXMemAlloc>(hooks[0]);
    rt::d3d12::set_descriptor_heap_placement(&place_descriptor_heap);

    rt::d3d12_xs::set_title_xmem_alloc([](std::size_t size, std::uint64_t attributes) -> void* {
        return g_title_xmem_alloc(size, attributes);
    });

    BT_INFO("d3d12", "%s exports __XMemAllocationHooks__; ...\n", module);
}
```

A run of calls of one kind stays together, with blank lines only around the step that differs:

```cpp
bootytrap::pool_writes::install(base);

if (!rt::memory::stream_pager::install(base, size)) {
    BT_ERROR("stream pager", "the experimental title hooks could not be installed\n");
    return false;
}

bootytrap::pool_roles::install(base);
bootytrap::pool2_census::install(base);
```

## Declarations of another module's functions

A namespace block that only declares another module's functions is indented one level, with a blank line between
declarations. A `using` for a callback type stays next to the setter that takes it, the pair separated from the next
pair by a blank line. Blocks of different namespaces are separated by a blank line.

```cpp
namespace rt::xmem {
    int range_mapped(std::uint64_t va, std::uint64_t size);

    bool title_written(std::uint64_t va, std::uint64_t size);
}  // namespace rt::xmem

namespace rt::dstorage {
    using PagesIo = bool (*)(const ULONG_PTR* pages, std::size_t offset, void* data, std::size_t size, bool write);
    void set_pages_io(PagesIo io);

    using VaWritten = void (*)(std::uint64_t va, std::size_t size);
    void set_va_written(VaWritten written);
}  // namespace rt::dstorage
```
