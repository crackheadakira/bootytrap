// A recorded dispatch on the real GPU (RADV), to set beside the interpreter's result: the pages the dispatch touches
// are bound in sparse buffers placed at their own GPU addresses (capture-replay addresses, 2 GiB apart from the heap
// base), filled with what the replay had before the dispatch, the translated shader runs with the recorded push
// constants, and the pages come back for the comparison.

use std::collections::{BTreeMap, BTreeSet};
use victory_shader::hash::HashMap;
use std::ffi::CStr;
use std::sync::{Arc, Mutex};

use crate::store::{LivePages, Store};

use ash::vk;

const PAGE: u64 = 65536;
const CHUNK: u64 = 2 << 30;

/// Set 0 of a dispatch as the capture had it, reduced to the slots the dispatch used
pub struct Set0 {
    /// (binding, VkDescriptorType, count) of the captured layout
    pub layout: Vec<(u32, u32, u32)>,
    /// storage buffers: (binding, element, bytes)
    pub buffers: Vec<(u32, u32, Vec<u8>)>,
    /// storage buffers of the mirror (GPU replay): (binding, element, buffer resource, offset, range)
    pub live_buffers: Vec<(u32, u32, u64, u64, u64)>,
    pub images: Vec<GpuImage>,
    /// (binding, element, index into images, VkImageViewType, VkFormat, base mip, mips, base layer, layers)
    pub views: Vec<(u32, u32, usize, u32, u32, u32, u32, u32, u32)>,
    /// (binding, element, mag, min, mipmap mode, address u v w)
    pub samplers: Vec<(u32, u32, u32, u32, u32, [u32; 3])>,
}

pub struct GpuImage {
    pub id: u64,
    pub format: u32,
    pub extent: [u32; 3],
    pub mips: u32,
    pub layers: u32,
    /// VkImageType, and whether some view is a cube
    pub image_type: u32,
    pub cube: bool,
    pub data: Vec<u8>,
    /// (layer, mip, byte offset, extent)
    pub regions: Vec<(u32, u32, usize, [u32; 3])>,
    pub readback: bool,
}

fn aspect_of(format: u32) -> vk::ImageAspectFlags {
    match format {
        124..=126 => vk::ImageAspectFlags::DEPTH,
        127 => vk::ImageAspectFlags::STENCIL,
        128..=130 => vk::ImageAspectFlags::DEPTH,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

pub struct Gpu {
    _entry: ash::Entry,
    instance: ash::Instance,
    pdev: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    family: u32,
    pool: vk::CommandPool,
    memory: vk::PhysicalDeviceMemoryProperties,
    pub name: String,
    /// Windows [lo, hi) (GPU addresses) to cover around the pages with unbound sparse buffers, whose pages RADV maps
    /// as PRT (reads 0, writes dropped), so a stray access cannot fault (rdc_frame synth: on RDNA2 a fault stalls the
    /// wave, the ring times out, and a failed ring reset ends in a full GPU reset)
    pub prt: std::cell::RefCell<Vec<(u64, u64)>>,
    /// Without raw addresses: each page also bound at its bit-46-cleared address, to the same memory. The console
    /// reaches the same memory through both forms, and its pointers and V#s can hold either (rdc_frame replay;
    /// hw_replay_drm's `alias` lines on the console side)
    pub bit46_aliases: std::cell::Cell<bool>,
    /// The last dispatch's GPU time in microseconds, from timestamps around it (rdc_frame synth's timing)
    pub last_us: std::cell::Cell<Option<f64>>,
    timestamp_ns: f32,
}

fn check<T>(r: Result<T, vk::Result>, what: &str) -> Result<T, String> {
    r.map_err(|e| format!("{what}: {e:?}"))
}

impl Gpu {
    pub fn new() -> Result<Gpu, String> {
        // its own Mesa shader cache: in the game's, Mesa's default 1 GB limit evicted the game's 16 GB of warm
        // pipelines (2026-12-01, the run after the replay sweeps compiled cold)
        if std::env::var_os("MESA_SHADER_CACHE_DIR").is_none() {
            let dir = std::env::temp_dir().join("rdc_frame_mesa_cache");
            let _ = std::fs::create_dir_all(&dir);
            unsafe { std::env::set_var("MESA_SHADER_CACHE_DIR", &dir) };
        }
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("Vulkan loader: {e}"))?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = check(
            unsafe {
                entry.create_instance(
                    &vk::InstanceCreateInfo::default().application_info(&app),
                    None,
                )
            },
            "vkCreateInstance",
        )?;
        let devices = check(
            unsafe { instance.enumerate_physical_devices() },
            "vkEnumeratePhysicalDevices",
        )?;
        let mut chosen = None;
        for &d in &devices {
            let p = unsafe { instance.get_physical_device_properties(d) };
            let name = unsafe { CStr::from_ptr(p.device_name.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            if p.device_type != vk::PhysicalDeviceType::CPU {
                chosen = Some((d, name));
                break;
            }
        }
        let (pdev, name) = chosen.ok_or("no GPU")?;
        let families = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        // a compute-only family first: a fault there resets that queue, not the one the desktop draws with
        let want = vk::QueueFlags::COMPUTE | vk::QueueFlags::SPARSE_BINDING;
        let family = families
            .iter()
            .position(|f| {
                f.queue_flags.contains(want) && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS)
            })
            .or_else(|| families.iter().position(|f| f.queue_flags.contains(want)))
            .ok_or("no compute queue with sparse binding")? as u32;

        {
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12);
            unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
            let sparse = f2.features.sparse_residency_buffer;
            if f12.buffer_device_address_capture_replay == 0 || sparse == 0 {
                return Err(
                    "the GPU lacks capture-replay addresses or sparse residency buffers".into(),
                );
            }
        }
        // every feature the device has, as the shaders may use any of them
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        // 64-bit image atomics (Int64ImageEXT, the r64ui binding) as the runtime enables them
        let mut i64img = vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut f11)
            .push_next(&mut f12)
            .push_next(&mut f13)
            .push_next(&mut i64img);
        unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
        let extensions = [c"VK_EXT_shader_image_atomic_int64".as_ptr()];
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities)];
        let info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&queues)
            .enabled_extension_names(&extensions)
            .push_next(&mut f2);
        let device = check(
            unsafe { instance.create_device(pdev, &info, None) },
            "vkCreateDevice",
        )?;
        let queue = unsafe { device.get_device_queue(family, 0) };
        let pool = check(
            unsafe {
                device.create_command_pool(
                    &vk::CommandPoolCreateInfo::default()
                        .queue_family_index(family)
                        .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                    None,
                )
            },
            "vkCreateCommandPool",
        )?;
        let memory = unsafe { instance.get_physical_device_memory_properties(pdev) };
        let timestamp_ns = unsafe { instance.get_physical_device_properties(pdev) }.limits.timestamp_period;
        Ok(Gpu {
            _entry: entry,
            instance,
            pdev,
            device,
            queue,
            family,
            pool,
            memory,
            name,
            prt: Default::default(),
            bit46_aliases: std::cell::Cell::new(false),
            last_us: std::cell::Cell::new(None),
            timestamp_ns,
        })
    }

    fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.memory.memory_type_count).find(|&i| {
            bits & (1 << i) != 0
                && self.memory.memory_types[i as usize]
                    .property_flags
                    .contains(want)
        })
    }

    /// One dispatch: `pages` (GPU address of a 64 KiB page -> its bytes) bound and uploaded, the shader run with
    /// `push`, the same pages returned afterwards
    pub fn dispatch(
        &self,
        spirv: &[u32],
        push: &[u32],
        wave: u32,
        groups: [u32; 3],
        heap: u64,
        raw_addresses: bool,
        pages: &BTreeMap<u64, Vec<u8>>,
        set0: Option<&Set0>,
    ) -> Result<(BTreeMap<u64, Vec<u8>>, Vec<(u64, Vec<u8>)>), String> {
        let d = &self.device;
        let _ = (self.pdev, self.family, &self.instance);
        // Raw RADV descriptors use the 48-bit VA directly. Smaller chunks avoid aligning valid low VAs
        // down into RADV's reserved minimum-address window.
        let chunk_size = if raw_addresses { 4 << 20 } else { CHUNK };
        let gpu_va = |p: u64| {
            if raw_addresses {
                let va = p.wrapping_sub(heap);
                if va & (1 << 47) != 0 {
                    va | 0xffff_0000_0000_0000
                } else {
                    va
                }
            } else {
                p
            }
        };
        let mut chunks: BTreeMap<u64, Vec<(u64, u64)>> = BTreeMap::new();
        // the chunks' grid: raw addresses from 0, else from the heap base
        let origin = if raw_addresses { 0 } else { heap % chunk_size };
        for &p in pages.keys() {
            if !raw_addresses && p < heap {
                return Err(format!("page {p:#x} below the heap base {heap:#x}"));
            }
            let va = gpu_va(p);
            let mut at = vec![va];
            // the bit-46-cleared form of a high-half address, as the console has it
            if !raw_addresses && self.bit46_aliases.get() && va >> 47 & 1 == 1 && va >> 46 & 1 == 1 {
                at.push(va & !(1u64 << 46));
            }
            for va in at {
                let base = origin + (va - origin) / chunk_size * chunk_size;
                chunks.entry(base).or_default().push((p, va));
            }
        }
        let mut cleanup: Vec<Box<dyn FnOnce(&ash::Device)>> = Vec::new();
        let mut timing: Option<vk::QueryPool> = None;
        let result = (|| -> Result<(BTreeMap<u64, Vec<u8>>, Vec<(u64, Vec<u8>)>), String> {
            let mut buffers: BTreeMap<u64, vk::Buffer> = BTreeMap::new();
            let mut binds: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)> = Vec::new();
            let total = pages.len() as u64 * PAGE;
            // device memory for every page, one block
            let mut type_bits = u32::MAX;
            for (&base, _) in &chunks {
                let mut replay = vk::BufferOpaqueCaptureAddressCreateInfo::default()
                    .opaque_capture_address(base);
                let info = vk::BufferCreateInfo::default()
                    .size(chunk_size)
                    .flags(
                        vk::BufferCreateFlags::SPARSE_BINDING
                            | vk::BufferCreateFlags::SPARSE_RESIDENCY
                            | vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY,
                    )
                    .usage(
                        vk::BufferUsageFlags::STORAGE_BUFFER
                            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                            | vk::BufferUsageFlags::TRANSFER_SRC
                            | vk::BufferUsageFlags::TRANSFER_DST,
                    )
                    .push_next(&mut replay);
                let b = check(unsafe { d.create_buffer(&info, None) }, "sparse buffer")
                    .map_err(|e| format!("sparse buffer at {base:#x}: {e}"))?;
                cleanup.push(Box::new(move |d| unsafe { d.destroy_buffer(b, None) }));
                let at = unsafe {
                    d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b))
                };
                if at != base {
                    return Err(format!("chunk at {base:#x} placed at {at:#x}"));
                }
                type_bits &= unsafe { d.get_buffer_memory_requirements(b) }.memory_type_bits;
                buffers.insert(base, b);
            }
            // the gaps between the chunks in the PRT range: unbound sparse buffers, at most 1 GiB each, chunk-aligned
            let mut prt_buffers = 0usize;
            for &(lo, hi) in self.prt.borrow().iter() {
                let (lo, hi) = (
                    origin + (lo - origin).div_ceil(chunk_size) * chunk_size,
                    origin + (hi - origin) / chunk_size * chunk_size,
                );
                let mut at = lo;
                let taken: Vec<u64> = chunks.keys().copied().collect();
                let mut next = taken.iter().copied().filter(|&c| c >= lo).peekable();
                while at < hi {
                    while next.peek().is_some_and(|&c| c < at) {
                        next.next();
                    }
                    if next.peek() == Some(&at) {
                        at += chunk_size;
                        continue;
                    }
                    // never across 4 GiB: the VA managers below and above it are separate
                    let four_gib = 1u64 << 32;
                    let boundary = if at < four_gib { four_gib } else { u64::MAX };
                    let stop = next
                        .peek()
                        .copied()
                        .unwrap_or(hi)
                        .min(hi)
                        .min(at + (1 << 30))
                        .min(boundary);
                    let mut replay = vk::BufferOpaqueCaptureAddressCreateInfo::default()
                        .opaque_capture_address(at);
                    let info = vk::BufferCreateInfo::default()
                        .size(stop - at)
                        .flags(
                            vk::BufferCreateFlags::SPARSE_BINDING
                                | vk::BufferCreateFlags::SPARSE_RESIDENCY
                                | vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY,
                        )
                        .usage(
                            vk::BufferUsageFlags::STORAGE_BUFFER
                                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS,
                        )
                        .push_next(&mut replay);
                    let b = check(unsafe { d.create_buffer(&info, None) }, "PRT buffer")
                        .map_err(|e| format!("PRT buffer at {at:#x}: {e}"))?;
                    cleanup.push(Box::new(move |d| unsafe { d.destroy_buffer(b, None) }));
                    let got = unsafe {
                        d.get_buffer_device_address(
                            &vk::BufferDeviceAddressInfo::default().buffer(b),
                        )
                    };
                    if got != at {
                        return Err(format!("PRT buffer at {at:#x} placed at {got:#x}"));
                    }
                    prt_buffers += 1;
                    at = stop;
                }
            }
            if std::env::var("RDC_GPU_ADDRESS_DRY").is_ok_and(|v| v == "1") {
                println!("  translated GPU address preflight: {prt_buffers} PRT buffers");
                println!(
                    "  translated GPU address preflight: {} sparse chunks accepted; no pages bound and no dispatch submitted",
                    buffers.len()
                );
                return Err("RDC_GPU_ADDRESS_DRY requested".into());
            }
            let mt = self
                .memory_type(type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| self.memory_type(type_bits, vk::MemoryPropertyFlags::empty()))
                .ok_or("no memory type for the sparse pages")?;
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mem = check(
                unsafe {
                    d.allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(total)
                            .memory_type_index(mt)
                            .push_next(&mut flags),
                        None,
                    )
                },
                "page memory",
            )?;
            cleanup.push(Box::new(move |d| unsafe { d.free_memory(mem, None) }));
            let mut slot = 0u64;
            let mut where_: BTreeMap<u64, u64> = BTreeMap::new(); // page -> offset in the staging/page memory
            for (&base, list) in &chunks {
                let mut v = Vec::new();
                for &(p, va) in list {
                    // a page and its alias share one slot of memory
                    let offset = *where_.entry(p).or_insert_with(|| {
                        slot += 1;
                        (slot - 1) * PAGE
                    });
                    v.push(
                        vk::SparseMemoryBind::default()
                            .resource_offset(va - base)
                            .size(PAGE)
                            .memory(mem)
                            .memory_offset(offset),
                    );
                }
                binds.push((buffers[&base], v));
            }
            let infos: Vec<vk::SparseBufferMemoryBindInfo> = binds
                .iter()
                .map(|(b, v)| {
                    vk::SparseBufferMemoryBindInfo::default()
                        .buffer(*b)
                        .binds(v)
                })
                .collect();
            let fence = check(
                unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) },
                "fence",
            )?;
            cleanup.push(Box::new(move |d| unsafe { d.destroy_fence(fence, None) }));
            check(
                unsafe {
                    d.queue_bind_sparse(
                        self.queue,
                        &[vk::BindSparseInfo::default().buffer_binds(&infos)],
                        fence,
                    )
                },
                "vkQueueBindSparse",
            )?;
            check(
                unsafe { d.wait_for_fences(&[fence], true, u64::MAX) },
                "bind wait",
            )?;
            check(unsafe { d.reset_fences(&[fence]) }, "fence reset")?;

            // staging: the pages in, then out
            let staging = check(
                unsafe {
                    d.create_buffer(
                        &vk::BufferCreateInfo::default().size(total).usage(
                            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
                        ),
                        None,
                    )
                },
                "staging buffer",
            )?;
            cleanup.push(Box::new(move |d| unsafe {
                d.destroy_buffer(staging, None)
            }));
            let req = unsafe { d.get_buffer_memory_requirements(staging) };
            let host =
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let smt = self
                .memory_type(req.memory_type_bits, host)
                .ok_or("no host memory type")?;
            let smem = check(
                unsafe {
                    d.allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(smt),
                        None,
                    )
                },
                "staging memory",
            )?;
            cleanup.push(Box::new(move |d| unsafe { d.free_memory(smem, None) }));
            check(
                unsafe { d.bind_buffer_memory(staging, smem, 0) },
                "staging bind",
            )?;
            let mapped = check(
                unsafe { d.map_memory(smem, 0, total, vk::MemoryMapFlags::empty()) },
                "map",
            )? as *mut u8;
            for (p, bytes) in pages {
                let o = where_[p] as usize;
                unsafe {
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.add(o), PAGE as usize)
                };
            }

            // the pipeline
            let module = check(
                unsafe {
                    d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None)
                },
                "shader module",
            )?;
            cleanup.push(Box::new(move |d| unsafe {
                d.destroy_shader_module(module, None)
            }));
            let range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(256)];
            let bound = match set0 {
                Some(s0) => {
                    let b = self.build_set0(s0, &mut cleanup)?;
                    self.fill_unused(b.1, s0, spirv, None, &mut cleanup)?;
                    Some(b)
                }
                None => None,
            };
            let set_layouts: Vec<vk::DescriptorSetLayout> = bound.iter().map(|b| b.0).collect();
            let layout = check(
                unsafe {
                    d.create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default()
                            .push_constant_ranges(&range)
                            .set_layouts(&set_layouts),
                        None,
                    )
                },
                "pipeline layout",
            )?;
            cleanup.push(Box::new(move |d| unsafe {
                d.destroy_pipeline_layout(layout, None)
            }));
            let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(wave);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .push_next(&mut size);
            let pipelines = unsafe {
                d.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(layout)],
                    None,
                )
            }
            .map_err(|(_, e)| format!("compute pipeline: {e:?}"))?;
            let pipeline = pipelines[0];
            cleanup.push(Box::new(move |d| unsafe {
                d.destroy_pipeline(pipeline, None)
            }));

            // record: upload, dispatch, download
            let cb = check(
                unsafe {
                    d.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(self.pool)
                            .command_buffer_count(1),
                    )
                },
                "command buffer",
            )?[0];
            let pool = self.pool;
            cleanup.push(Box::new(move |d| unsafe {
                d.free_command_buffers(pool, &[cb])
            }));
            unsafe {
                check(
                    d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()),
                    "begin",
                )?;
                for (&base, list) in &chunks {
                    let regions: Vec<vk::BufferCopy> = list
                        .iter()
                        .map(|&(p, va)| {
                            vk::BufferCopy::default()
                                .src_offset(where_[&p])
                                .dst_offset(va - base)
                                .size(PAGE)
                        })
                        .collect();
                    d.cmd_copy_buffer(cb, staging, buffers[&base], &regions);
                }
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(
                        vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE,
                    )
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::TRANSFER_READ,
                    )];
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                if let Some(b) = &bound {
                    d.cmd_bind_descriptor_sets(
                        cb,
                        vk::PipelineBindPoint::COMPUTE,
                        layout,
                        0,
                        &[b.1],
                        &[],
                    );
                }
                let mut words = push.to_vec();
                words.resize(64, 0);
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                let stamps = check(
                    d.create_query_pool(
                        &vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2),
                        None,
                    ),
                    "timestamps",
                )?;
                cleanup.push(Box::new(move |d| unsafe { d.destroy_query_pool(stamps, None) }));
                d.cmd_reset_query_pool(cb, stamps, 0, 2);
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::ALL_COMMANDS, stamps, 0);
                d.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
                d.cmd_write_timestamp(cb, vk::PipelineStageFlags::ALL_COMMANDS, stamps, 1);
                self.last_us.set(None);
                timing = Some(stamps);
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
                for (&base, list) in &chunks {
                    let regions: Vec<vk::BufferCopy> = list
                        .iter()
                        .map(|&(p, va)| {
                            vk::BufferCopy::default()
                                .src_offset(va - base)
                                .dst_offset(where_[&p])
                                .size(PAGE)
                        })
                        .collect();
                    d.cmd_copy_buffer(cb, buffers[&base], staging, &regions);
                }
                if let Some(b) = &bound {
                    for (img, image, staging_rb) in &b.2 {
                        let regions: Vec<vk::BufferImageCopy> = img
                            .regions
                            .iter()
                            .map(|&(layer, mip, off, e)| {
                                vk::BufferImageCopy::default()
                                    .buffer_offset(off as u64)
                                    .image_subresource(
                                        vk::ImageSubresourceLayers::default()
                                            .aspect_mask(aspect_of(img.format))
                                            .mip_level(mip)
                                            .base_array_layer(if img.image_type == 2 {
                                                0
                                            } else {
                                                layer
                                            })
                                            .layer_count(1),
                                    )
                                    .image_extent(vk::Extent3D {
                                        width: e[0],
                                        height: e[1],
                                        depth: e[2],
                                    })
                            })
                            .collect();
                        d.cmd_copy_image_to_buffer(
                            cb,
                            *image,
                            vk::ImageLayout::GENERAL,
                            staging_rb.0,
                            &regions,
                        );
                    }
                }
                check(d.end_command_buffer(cb), "end")?;
                let cbs = [cb];
                check(
                    d.queue_submit(
                        self.queue,
                        &[vk::SubmitInfo::default().command_buffers(&cbs)],
                        fence,
                    ),
                    "submit",
                )?;
                check(
                    d.wait_for_fences(&[fence], true, 10_000_000_000),
                    "dispatch wait (device lost or hang?)",
                )?;
                if let Some(stamps) = timing {
                    let mut t = [0u64; 2];
                    if d
                        .get_query_pool_results(stamps, 0, &mut t, vk::QueryResultFlags::TYPE_64)
                        .is_ok()
                        && t[1] >= t[0]
                    {
                        self.last_us.set(Some((t[1] - t[0]) as f64 * f64::from(self.timestamp_ns) / 1e3));
                    }
                }
            }
            let mut out = BTreeMap::new();
            for &p in pages.keys() {
                let o = where_[&p] as usize;
                let mut v = vec![0u8; PAGE as usize];
                unsafe {
                    std::ptr::copy_nonoverlapping(mapped.add(o), v.as_mut_ptr(), PAGE as usize)
                };
                out.insert(p, v);
            }
            unsafe { d.unmap_memory(smem) };
            let mut images_out = Vec::new();
            if let Some(b) = &bound {
                for (img, _, (_, mem)) in &b.2 {
                    let p = check(
                        unsafe {
                            d.map_memory(
                                *mem,
                                0,
                                img.data.len() as u64,
                                vk::MemoryMapFlags::empty(),
                            )
                        },
                        "map readback",
                    )? as *const u8;
                    let mut v = vec![0u8; img.data.len()];
                    unsafe { std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), v.len()) };
                    unsafe { d.unmap_memory(*mem) };
                    images_out.push((img.id, v));
                }
            }
            Ok((out, images_out))
        })();
        unsafe {
            let _ = d.device_wait_idle();
        }
        for f in cleanup.into_iter().rev() {
            f(d);
        }
        result
    }
}

impl Gpu {
    fn host_buffer(
        &self,
        size: u64,
        usage: vk::BufferUsageFlags,
        cleanup: &mut Vec<Box<dyn FnOnce(&ash::Device)>>,
    ) -> Result<(vk::Buffer, vk::DeviceMemory), String> {
        let d = &self.device;
        let b = check(
            unsafe {
                d.create_buffer(
                    &vk::BufferCreateInfo::default()
                        .size(size.max(4))
                        .usage(usage),
                    None,
                )
            },
            "buffer",
        )?;
        cleanup.push(Box::new(move |d| unsafe { d.destroy_buffer(b, None) }));
        let req = unsafe { d.get_buffer_memory_requirements(b) };
        let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mt = self
            .memory_type(req.memory_type_bits, host)
            .ok_or("no host memory type")?;
        let m = check(
            unsafe {
                d.allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(req.size)
                        .memory_type_index(mt),
                    None,
                )
            },
            "buffer memory",
        )?;
        cleanup.push(Box::new(move |d| unsafe { d.free_memory(m, None) }));
        check(unsafe { d.bind_buffer_memory(b, m, 0) }, "bind buffer")?;
        Ok((b, m))
    }

    fn fill(&self, mem: vk::DeviceMemory, bytes: &[u8]) -> Result<(), String> {
        let d = &self.device;
        let p = check(
            unsafe {
                d.map_memory(
                    mem,
                    0,
                    bytes.len().max(4) as u64,
                    vk::MemoryMapFlags::empty(),
                )
            },
            "map",
        )? as *mut u8;
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
        unsafe { d.unmap_memory(mem) };
        Ok(())
    }

    /// set 0's layout and one set with the used slots written; the images uploaded (one submission) and left in
    /// GENERAL; the readback buffers of the images to read back
    #[allow(clippy::type_complexity)]
    fn build_set0<'a>(
        &self,
        s0: &'a Set0,
        cleanup: &mut Vec<Box<dyn FnOnce(&ash::Device)>>,
    ) -> Result<
        (
            vk::DescriptorSetLayout,
            vk::DescriptorSet,
            Vec<(&'a GpuImage, vk::Image, (vk::Buffer, vk::DeviceMemory))>,
        ),
        String,
    > {
        let d = &self.device;
        // layout: the captured bindings, every array partially bound
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = s0
            .layout
            .iter()
            .map(|&(b, t, k)| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(b)
                    .descriptor_type(vk::DescriptorType::from_raw(t as i32))
                    .descriptor_count(k)
                    .stage_flags(vk::ShaderStageFlags::ALL)
            })
            .collect();
        let flags: Vec<vk::DescriptorBindingFlags> = s0
            .layout
            .iter()
            .map(|_| vk::DescriptorBindingFlags::PARTIALLY_BOUND)
            .collect();
        let mut flag_info =
            vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
        let set_layout = check(
            unsafe {
                d.create_descriptor_set_layout(
                    &vk::DescriptorSetLayoutCreateInfo::default()
                        .bindings(&bindings)
                        .push_next(&mut flag_info),
                    None,
                )
            },
            "set layout",
        )?;
        cleanup.push(Box::new(move |d| unsafe {
            d.destroy_descriptor_set_layout(set_layout, None)
        }));
        let mut sizes: BTreeMap<i32, u32> = BTreeMap::new();
        for &(_, t, k) in &s0.layout {
            *sizes.entry(t as i32).or_default() += k;
        }
        let pool_sizes: Vec<vk::DescriptorPoolSize> = sizes
            .iter()
            .map(|(&t, &k)| {
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::from_raw(t))
                    .descriptor_count(k)
            })
            .collect();
        let pool = check(
            unsafe {
                d.create_descriptor_pool(
                    &vk::DescriptorPoolCreateInfo::default()
                        .max_sets(1)
                        .pool_sizes(&pool_sizes),
                    None,
                )
            },
            "descriptor pool",
        )?;
        cleanup.push(Box::new(move |d| unsafe {
            d.destroy_descriptor_pool(pool, None)
        }));
        let layouts = [set_layout];
        let set = check(
            unsafe {
                d.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(pool)
                        .set_layouts(&layouts),
                )
            },
            "descriptor set",
        )?[0];

        // images, uploaded in one submission
        let mut made: Vec<(vk::Image, vk::Buffer)> = Vec::new();
        let mut readbacks = Vec::new();
        for img in &s0.images {
            let ty = vk::ImageType::from_raw(img.image_type as i32);
            let mut create =
                vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
            if img.cube {
                create |= vk::ImageCreateFlags::CUBE_COMPATIBLE;
            }
            let aspect = aspect_of(img.format);
            let mut usage = vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST;
            if aspect == vk::ImageAspectFlags::COLOR {
                usage |= vk::ImageUsageFlags::STORAGE;
            }
            let format = vk::Format::from_raw(img.format as i32);
            let supported = |u: vk::ImageUsageFlags| unsafe {
                self.instance
                    .get_physical_device_image_format_properties(
                        self.pdev,
                        format,
                        ty,
                        vk::ImageTiling::OPTIMAL,
                        u,
                        create,
                    )
                    .is_ok()
            };
            if !supported(usage) {
                usage &= !vk::ImageUsageFlags::STORAGE;
                if !supported(usage) {
                    return Err(format!(
                        "image {}: format {} not supported for sampling here",
                        img.id, img.format
                    ));
                }
            }
            let extent = if img.image_type == 2 {
                vk::Extent3D {
                    width: img.extent[0],
                    height: img.extent[1],
                    depth: img.extent[2].max(1),
                }
            } else {
                vk::Extent3D {
                    width: img.extent[0],
                    height: img.extent[1].max(1),
                    depth: 1,
                }
            };
            let image = check(
                unsafe {
                    d.create_image(
                        &vk::ImageCreateInfo::default()
                            .flags(create)
                            .image_type(ty)
                            .format(format)
                            .extent(extent)
                            .mip_levels(img.mips.max(1))
                            .array_layers(if img.image_type == 2 {
                                1
                            } else {
                                img.layers.max(1)
                            })
                            .samples(vk::SampleCountFlags::TYPE_1)
                            .tiling(vk::ImageTiling::OPTIMAL)
                            .usage(usage)
                            .initial_layout(vk::ImageLayout::UNDEFINED),
                        None,
                    )
                },
                "image",
            )?;
            cleanup.push(Box::new(move |d| unsafe { d.destroy_image(image, None) }));
            let req = unsafe { d.get_image_memory_requirements(image) };
            let mt = self
                .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .ok_or("no image memory type")?;
            let mem = check(
                unsafe {
                    d.allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(mt),
                        None,
                    )
                },
                "image memory",
            )?;
            cleanup.push(Box::new(move |d| unsafe { d.free_memory(mem, None) }));
            check(unsafe { d.bind_image_memory(image, mem, 0) }, "bind image")?;
            let (staging, smem) = self.host_buffer(
                img.data.len() as u64,
                vk::BufferUsageFlags::TRANSFER_SRC,
                cleanup,
            )?;
            self.fill(smem, &img.data)?;
            made.push((image, staging));
            if img.readback {
                let rb = self.host_buffer(
                    img.data.len() as u64,
                    vk::BufferUsageFlags::TRANSFER_DST,
                    cleanup,
                )?;
                readbacks.push((img, image, rb));
            }
        }
        let cb = check(
            unsafe {
                d.allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(self.pool)
                        .command_buffer_count(1),
                )
            },
            "upload command buffer",
        )?[0];
        let pool_handle = self.pool;
        cleanup.push(Box::new(move |d| unsafe {
            d.free_command_buffers(pool_handle, &[cb])
        }));
        unsafe {
            check(
                d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()),
                "begin upload",
            )?;
            for (img, &(image, staging)) in s0.images.iter().zip(made.iter()) {
                let range = vk::ImageSubresourceRange::default()
                    .aspect_mask(aspect_of(img.format))
                    .level_count(vk::REMAINING_MIP_LEVELS)
                    .layer_count(vk::REMAINING_ARRAY_LAYERS);
                let to_dst = [vk::ImageMemoryBarrier::default()
                    .image(image)
                    .old_layout(vk::ImageLayout::UNDEFINED)
                    .new_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .subresource_range(range)];
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_dst,
                );
                let regions: Vec<vk::BufferImageCopy> = img
                    .regions
                    .iter()
                    .filter(|r| r.2 < img.data.len())
                    .map(|&(layer, mip, off, e)| {
                        vk::BufferImageCopy::default()
                            .buffer_offset(off as u64)
                            .image_subresource(
                                vk::ImageSubresourceLayers::default()
                                    .aspect_mask(aspect_of(img.format))
                                    .mip_level(mip)
                                    .base_array_layer(if img.image_type == 2 { 0 } else { layer })
                                    .layer_count(1),
                            )
                            .image_extent(vk::Extent3D {
                                width: e[0],
                                height: e[1],
                                depth: e[2],
                            })
                    })
                    .collect();
                d.cmd_copy_buffer_to_image(
                    cb,
                    staging,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &regions,
                );
                let to_general = [vk::ImageMemoryBarrier::default()
                    .image(image)
                    .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                    .new_layout(vk::ImageLayout::GENERAL)
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::TRANSFER_READ,
                    )
                    .subresource_range(range)];
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &to_general,
                );
            }
            check(d.end_command_buffer(cb), "end upload")?;
            let fence = check(
                d.create_fence(&vk::FenceCreateInfo::default(), None),
                "fence",
            )?;
            let cbs = [cb];
            let submitted = d.queue_submit(
                self.queue,
                &[vk::SubmitInfo::default().command_buffers(&cbs)],
                fence,
            );
            let waited = submitted.and_then(|_| d.wait_for_fences(&[fence], true, 10_000_000_000));
            d.destroy_fence(fence, None);
            check(waited, "upload")?;
        }

        // views, samplers and buffers at the slots the dispatch used
        let mut image_infos: Vec<(u32, u32, vk::DescriptorType, vk::DescriptorImageInfo)> =
            Vec::new();
        for &(b, e, i, vt, fmt, bm, nm, bl, nl) in &s0.views {
            let (image, _) = made[i];
            let img = &s0.images[i];
            let ty = s0
                .layout
                .iter()
                .find(|l| l.0 == b)
                .map(|l| vk::DescriptorType::from_raw(l.1 as i32))
                .ok_or("view binding not in the layout")?;
            let mut usage_info = vk::ImageViewUsageCreateInfo::default().usage(
                if ty == vk::DescriptorType::STORAGE_IMAGE {
                    vk::ImageUsageFlags::STORAGE
                } else {
                    vk::ImageUsageFlags::SAMPLED
                },
            );
            let view = check(
                unsafe {
                    d.create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::from_raw(vt as i32))
                            .format(vk::Format::from_raw(fmt as i32))
                            .subresource_range(
                                vk::ImageSubresourceRange::default()
                                    .aspect_mask(aspect_of(img.format))
                                    .base_mip_level(bm)
                                    .level_count(nm.max(1))
                                    .base_array_layer(bl)
                                    .layer_count(nl.max(1)),
                            )
                            .push_next(&mut usage_info),
                        None,
                    )
                },
                "image view",
            )?;
            cleanup.push(Box::new(move |d| unsafe {
                d.destroy_image_view(view, None)
            }));
            image_infos.push((
                b,
                e,
                ty,
                vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL),
            ));
        }
        for &(b, e, mag, min, mip, addr) in &s0.samplers {
            let sampler = check(
                unsafe {
                    d.create_sampler(
                        &vk::SamplerCreateInfo::default()
                            .mag_filter(vk::Filter::from_raw(mag as i32))
                            .min_filter(vk::Filter::from_raw(min as i32))
                            .mipmap_mode(vk::SamplerMipmapMode::from_raw(mip as i32))
                            .address_mode_u(vk::SamplerAddressMode::from_raw(addr[0] as i32))
                            .address_mode_v(vk::SamplerAddressMode::from_raw(addr[1] as i32))
                            .address_mode_w(vk::SamplerAddressMode::from_raw(addr[2] as i32))
                            .max_lod(vk::LOD_CLAMP_NONE),
                        None,
                    )
                },
                "sampler",
            )?;
            cleanup.push(Box::new(move |d| unsafe {
                d.destroy_sampler(sampler, None)
            }));
            image_infos.push((
                b,
                e,
                vk::DescriptorType::SAMPLER,
                vk::DescriptorImageInfo::default().sampler(sampler),
            ));
        }
        let mut buffer_infos = Vec::new();
        for (b, e, bytes) in &s0.buffers {
            let (buf, mem) = self.host_buffer(
                bytes.len() as u64,
                vk::BufferUsageFlags::STORAGE_BUFFER,
                cleanup,
            )?;
            self.fill(mem, bytes)?;
            buffer_infos.push((
                *b,
                *e,
                vk::DescriptorBufferInfo::default()
                    .buffer(buf)
                    .offset(0)
                    .range(vk::WHOLE_SIZE),
            ));
        }
        let image_arrays: Vec<[vk::DescriptorImageInfo; 1]> =
            image_infos.iter().map(|x| [x.3]).collect();
        let buffer_arrays: Vec<[vk::DescriptorBufferInfo; 1]> =
            buffer_infos.iter().map(|x| [x.2]).collect();
        let mut writes: Vec<vk::WriteDescriptorSet> = Vec::new();
        for (k, x) in image_infos.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(x.0)
                    .dst_array_element(x.1)
                    .descriptor_type(x.2)
                    .image_info(&image_arrays[k]),
            );
        }
        for (k, x) in buffer_infos.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(x.0)
                    .dst_array_element(x.1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&buffer_arrays[k]),
            );
        }
        unsafe { d.update_descriptor_sets(&writes, &[]) };
        Ok((set_layout, set, readbacks))
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

// the image variables of set 0 a module declares: (binding, Dim, arrayed, multisampled)
fn declared_images(spirv: &[u32]) -> Vec<(u32, u32, bool, bool)> {
    let mut binding = HashMap::default();
    let mut images = HashMap::default();
    let mut arrays = HashMap::default();
    let mut pointers = HashMap::default();
    let mut vars = Vec::new();
    let mut i = 5;
    while i < spirv.len() {
        let (op, n) = (spirv[i] & 0xffff, (spirv[i] >> 16) as usize);
        if n == 0 {
            break;
        }
        let w = &spirv[i + 1..(i + n).min(spirv.len())];
        match op {
            71 if w.len() >= 3 && w[1] == 33 => {
                binding.insert(w[0], w[2]);
            }
            25 if w.len() >= 6 => {
                images.insert(w[0], (w[2], w[4] != 0, w[5] != 0));
            }
            28 | 29 if w.len() >= 2 => {
                arrays.insert(w[0], w[1]);
            }
            32 if w.len() >= 3 => {
                pointers.insert(w[0], w[2]);
            }
            59 if w.len() >= 2 => vars.push((w[0], w[1])),
            _ => {}
        }
        i += n;
    }
    let mut out = Vec::new();
    for (ty, id) in vars {
        let Some(&b) = binding.get(&id) else { continue };
        let Some(&t) = pointers.get(&ty) else {
            continue;
        };
        let t = arrays.get(&t).copied().unwrap_or(t);
        if let Some(&(dim, arrayed, ms)) = images.get(&t)
            && dim <= 3
            && !out.iter().any(|o: &(u32, u32, bool, bool)| o.0 == b)
        {
            out.push((b, dim, arrayed, ms));
        }
    }
    out
}

impl Gpu {
    /// every slot of set 0 the dispatch did not use but the module could reach, given a 1-texel zeroed image, a sampler
    /// or a small zeroed buffer: a lookup that goes elsewhere on the GPU than in the interpreter reads zeros, not
    /// whatever an all-zero descriptor points at
    fn fill_unused(
        &self,
        set: vk::DescriptorSet,
        s0: &Set0,
        spirv: &[u32],
        mirror: Option<&Mirror>,
        cleanup: &mut Vec<Box<dyn FnOnce(&ash::Device)>>,
    ) -> Result<(), String> {
        let d = &self.device;
        let mut used: BTreeSet<(u32, u32)> = s0.views.iter().map(|v| (v.0, v.1)).collect();
        used.extend(s0.samplers.iter().map(|v| (v.0, v.1)));
        used.extend(s0.buffers.iter().map(|v| (v.0, v.1)));
        used.extend(s0.live_buffers.iter().map(|v| (v.0, v.1)));
        let kind = |b: u32| s0.layout.iter().find(|l| l.0 == b).map(|l| (l.1, l.2));
        // dummy images per (dim, arrayed, multisampled), cleared and in GENERAL
        let mut dummies: HashMap<(u32, bool, bool), (vk::Image, bool)> = HashMap::default();
        let declared = declared_images(spirv);
        for &(b, dim, arrayed, ms) in &declared {
            if !matches!(kind(b), Some((2 | 3, _))) || dummies.contains_key(&(dim, arrayed, ms)) {
                continue;
            }
            let ty = if dim == 0 {
                vk::ImageType::TYPE_1D
            } else if dim == 2 {
                vk::ImageType::TYPE_3D
            } else {
                vk::ImageType::TYPE_2D
            };
            let flags = if dim == 3 {
                vk::ImageCreateFlags::CUBE_COMPATIBLE
            } else {
                vk::ImageCreateFlags::empty()
            };
            let samples = if ms {
                vk::SampleCountFlags::TYPE_4
            } else {
                vk::SampleCountFlags::TYPE_1
            };
            let format = vk::Format::R32_UINT;
            let base = vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST;
            let ok = |u: vk::ImageUsageFlags| unsafe {
                self.instance
                    .get_physical_device_image_format_properties(
                        self.pdev,
                        format,
                        ty,
                        vk::ImageTiling::OPTIMAL,
                        u,
                        flags,
                    )
                    .is_ok_and(|p| p.sample_counts.contains(samples))
            };
            let storage = ok(base | vk::ImageUsageFlags::STORAGE);
            let usage = if storage {
                base | vk::ImageUsageFlags::STORAGE
            } else {
                base
            };
            if !ok(usage) {
                continue;
            }
            let image = check(
                unsafe {
                    d.create_image(
                        &vk::ImageCreateInfo::default()
                            .flags(flags)
                            .image_type(ty)
                            .format(format)
                            .extent(vk::Extent3D {
                                width: 1,
                                height: 1,
                                depth: 1,
                            })
                            .mip_levels(1)
                            .array_layers(if dim == 3 { 6 } else { 1 })
                            .samples(samples)
                            .tiling(vk::ImageTiling::OPTIMAL)
                            .usage(usage)
                            .initial_layout(vk::ImageLayout::UNDEFINED),
                        None,
                    )
                },
                "dummy image",
            )?;
            cleanup.push(Box::new(move |d| unsafe { d.destroy_image(image, None) }));
            let req = unsafe { d.get_image_memory_requirements(image) };
            let mt = self
                .memory_type(req.memory_type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .ok_or("no memory for a dummy image")?;
            let mem = check(
                unsafe {
                    d.allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(req.size)
                            .memory_type_index(mt),
                        None,
                    )
                },
                "dummy image memory",
            )?;
            cleanup.push(Box::new(move |d| unsafe { d.free_memory(mem, None) }));
            check(
                unsafe { d.bind_image_memory(image, mem, 0) },
                "bind dummy image",
            )?;
            dummies.insert((dim, arrayed, ms), (image, storage));
        }
        if !dummies.is_empty() {
            let cb = check(
                unsafe {
                    d.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(self.pool)
                            .command_buffer_count(1),
                    )
                },
                "dummy command buffer",
            )?[0];
            let pool = self.pool;
            cleanup.push(Box::new(move |d| unsafe {
                d.free_command_buffers(pool, &[cb])
            }));
            unsafe {
                check(
                    d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()),
                    "begin dummies",
                )?;
                for &(image, _) in dummies.values() {
                    let range = vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .level_count(1)
                        .layer_count(vk::REMAINING_ARRAY_LAYERS);
                    let b = [vk::ImageMemoryBarrier::default()
                        .image(image)
                        .old_layout(vk::ImageLayout::UNDEFINED)
                        .new_layout(vk::ImageLayout::GENERAL)
                        .dst_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                        .subresource_range(range)];
                    d.cmd_pipeline_barrier(
                        cb,
                        vk::PipelineStageFlags::TOP_OF_PIPE,
                        vk::PipelineStageFlags::TRANSFER,
                        vk::DependencyFlags::empty(),
                        &[],
                        &[],
                        &b,
                    );
                    d.cmd_clear_color_image(
                        cb,
                        image,
                        vk::ImageLayout::GENERAL,
                        &vk::ClearColorValue { uint32: [0; 4] },
                        &[range],
                    );
                }
                let mb = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)];
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &mb,
                    &[],
                    &[],
                );
                check(d.end_command_buffer(cb), "end dummies")?;
                let fence = check(
                    d.create_fence(&vk::FenceCreateInfo::default(), None),
                    "fence",
                )?;
                let cbs = [cb];
                let r = d.queue_submit(
                    self.queue,
                    &[vk::SubmitInfo::default().command_buffers(&cbs)],
                    fence,
                );
                let r = r.and_then(|_| d.wait_for_fences(&[fence], true, 10_000_000_000));
                d.destroy_fence(fence, None);
                check(r, "dummies")?;
            }
        }
        // what goes into each unused slot
        let mut image_writes: Vec<(u32, Vec<u32>, vk::DescriptorType, vk::DescriptorImageInfo)> =
            Vec::new();
        let mut buffer_writes: Vec<(u32, Vec<u32>, vk::DescriptorType, vk::DescriptorBufferInfo)> =
            Vec::new();
        let unused = |b: u32, count: u32| -> Vec<u32> {
            (0..count).filter(|&e| !used.contains(&(b, e))).collect()
        };
        for &(b, dim, arrayed, ms) in &declared {
            let Some((t, count)) = kind(b) else { continue };
            let Some(&(image, storage)) = dummies.get(&(dim, arrayed, ms)) else {
                continue;
            };
            let ty = vk::DescriptorType::from_raw(t as i32);
            if ty == vk::DescriptorType::STORAGE_IMAGE && !storage {
                continue;
            }
            let view_type = match (dim, arrayed) {
                (0, false) => vk::ImageViewType::TYPE_1D,
                (0, true) => vk::ImageViewType::TYPE_1D_ARRAY,
                (2, _) => vk::ImageViewType::TYPE_3D,
                (3, false) => vk::ImageViewType::CUBE,
                (3, true) => vk::ImageViewType::CUBE_ARRAY,
                (_, false) => vk::ImageViewType::TYPE_2D,
                (_, true) => vk::ImageViewType::TYPE_2D_ARRAY,
            };
            let mut usage = vk::ImageViewUsageCreateInfo::default().usage(
                if ty == vk::DescriptorType::STORAGE_IMAGE {
                    vk::ImageUsageFlags::STORAGE
                } else {
                    vk::ImageUsageFlags::SAMPLED
                },
            );
            let view = check(
                unsafe {
                    d.create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(view_type)
                            .format(vk::Format::R32_UINT)
                            .subresource_range(
                                vk::ImageSubresourceRange::default()
                                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                                    .level_count(1)
                                    .layer_count(if dim == 3 { 6 } else { 1 }),
                            )
                            .push_next(&mut usage),
                        None,
                    )
                },
                "dummy view",
            )?;
            cleanup.push(Box::new(move |d| unsafe {
                d.destroy_image_view(view, None)
            }));
            image_writes.push((
                b,
                unused(b, count),
                ty,
                vk::DescriptorImageInfo::default()
                    .image_view(view)
                    .image_layout(vk::ImageLayout::GENERAL),
            ));
        }
        let mut dummy_sampler = None;
        let mut dummy_buffer = None;
        for &(b, t, count) in &s0.layout {
            match t {
                0 => {
                    let sm = match dummy_sampler {
                        Some(x) => x,
                        None => {
                            let x = check(
                                unsafe {
                                    d.create_sampler(&vk::SamplerCreateInfo::default(), None)
                                },
                                "dummy sampler",
                            )?;
                            cleanup.push(Box::new(move |d| unsafe { d.destroy_sampler(x, None) }));
                            dummy_sampler = Some(x);
                            x
                        }
                    };
                    image_writes.push((
                        b,
                        unused(b, count),
                        vk::DescriptorType::SAMPLER,
                        vk::DescriptorImageInfo::default().sampler(sm),
                    ));
                }
                6 | 7 => {
                    let buf = match dummy_buffer {
                        Some(x) => x,
                        None => {
                            let (x, m) = self.host_buffer(
                                PAGE,
                                vk::BufferUsageFlags::STORAGE_BUFFER
                                    | vk::BufferUsageFlags::UNIFORM_BUFFER,
                                cleanup,
                            )?;
                            self.fill(m, &vec![0u8; PAGE as usize])?;
                            dummy_buffer = Some(x);
                            x
                        }
                    };
                    buffer_writes.push((
                        b,
                        unused(b, count),
                        vk::DescriptorType::from_raw(t as i32),
                        vk::DescriptorBufferInfo::default()
                            .buffer(buf)
                            .offset(0)
                            .range(vk::WHOLE_SIZE),
                    ));
                }
                _ => {}
            }
        }
        // the mirror's buffers at the slots the dispatch used
        if let Some(m) = mirror {
            for &(b, e, resource, offset, range) in &s0.live_buffers {
                let buf = m.buffer(self, resource)?;
                let ty = kind(b)
                    .map(|k| vk::DescriptorType::from_raw(k.0 as i32))
                    .unwrap_or(vk::DescriptorType::STORAGE_BUFFER);
                buffer_writes.push((
                    b,
                    vec![e],
                    ty,
                    vk::DescriptorBufferInfo::default()
                        .buffer(buf)
                        .offset(offset)
                        .range(range),
                ));
            }
        }
        // one write per run of consecutive elements
        let mut image_infos: Vec<Vec<vk::DescriptorImageInfo>> = Vec::new();
        let mut image_runs = Vec::new();
        for (b, elems, ty, info) in &image_writes {
            for run in runs(elems) {
                image_infos.push(vec![*info; run.1 as usize]);
                image_runs.push((*b, run.0, *ty));
            }
        }
        let mut buffer_infos: Vec<Vec<vk::DescriptorBufferInfo>> = Vec::new();
        let mut buffer_runs = Vec::new();
        for (b, elems, ty, info) in &buffer_writes {
            for run in runs(elems) {
                buffer_infos.push(vec![*info; run.1 as usize]);
                buffer_runs.push((*b, run.0, *ty));
            }
        }
        let mut writes = Vec::new();
        for (k, &(b, e, ty)) in image_runs.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(b)
                    .dst_array_element(e)
                    .descriptor_type(ty)
                    .image_info(&image_infos[k]),
            );
        }
        for (k, &(b, e, ty)) in buffer_runs.iter().enumerate() {
            writes.push(
                vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(b)
                    .dst_array_element(e)
                    .descriptor_type(ty)
                    .buffer_info(&buffer_infos[k]),
            );
        }
        unsafe { d.update_descriptor_sets(&writes, &[]) };
        Ok(())
    }
}

// consecutive runs of sorted numbers: (first, length)
fn runs(v: &[u32]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for &x in v {
        match out.last_mut() {
            Some(r) if r.0 + r.1 == x => r.1 += 1,
            _ => out.push((x, 1)),
        }
    }
    out
}

/// The frame's buffer memory on the GPU for a replay: every memory object behind a buffer in device memory the CPU can
/// map (resizable BAR), filled from its snapshot; the window's buffers as sparse buffers at their captured addresses,
/// bound page for page as the capture had them; the gaps between them sparse and unbound (reads 0, writes dropped)
pub struct Mirror {
    device: ash::Device,
    mems: HashMap<u64, (vk::DeviceMemory, usize, u64)>,
    windows: HashMap<u64, vk::Buffer>,
    gaps: Vec<vk::Buffer>,
    extra: Mutex<HashMap<u64, vk::Buffer>>,
}

struct LiveMirror(HashMap<u64, (usize, u64)>);

impl LivePages for LiveMirror {
    fn page(&self, mem: u64, page: u64) -> Option<Vec<u8>> {
        let &(ptr, size) = self.0.get(&mem)?;
        let lo = page * PAGE;
        if lo >= size {
            return None;
        }
        let n = PAGE.min(size - lo) as usize;
        let mut v = vec![0u8; PAGE as usize];
        unsafe {
            std::ptr::copy_nonoverlapping((ptr as *const u8).add(lo as usize), v.as_mut_ptr(), n)
        };
        Some(v)
    }
}

fn sparse_info(size: u64, at: Option<u64>) -> (vk::BufferCreateInfo<'static>, Option<u64>) {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .flags(
            vk::BufferCreateFlags::SPARSE_BINDING
                | vk::BufferCreateFlags::SPARSE_RESIDENCY
                | if at.is_some() {
                    vk::BufferCreateFlags::DEVICE_ADDRESS_CAPTURE_REPLAY
                } else {
                    vk::BufferCreateFlags::empty()
                },
        )
        .usage(
            vk::BufferUsageFlags::STORAGE_BUFFER
                | vk::BufferUsageFlags::UNIFORM_BUFFER
                | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
                | vk::BufferUsageFlags::TRANSFER_SRC
                | vk::BufferUsageFlags::TRANSFER_DST,
        );
    (info, at)
}

impl Mirror {
    pub fn new(gpu: &Gpu, store: &Store) -> Result<Mirror, String> {
        let d = &gpu.device;
        let frame = store.frame;
        let mut m = Mirror {
            device: d.clone(),
            mems: HashMap::default(),
            windows: HashMap::default(),
            gaps: Vec::new(),
            extra: Mutex::new(HashMap::default()),
        };
        let make = |size: u64, at: Option<u64>| -> Result<vk::Buffer, String> {
            let (info, at) = sparse_info(size, at);
            let b = match at {
                Some(a) => {
                    let mut replay = vk::BufferOpaqueCaptureAddressCreateInfo::default()
                        .opaque_capture_address(a);
                    check(
                        unsafe { d.create_buffer(&info.push_next(&mut replay), None) },
                        "sparse buffer",
                    )?
                }
                None => check(unsafe { d.create_buffer(&info, None) }, "sparse buffer")?,
            };
            if let Some(a) = at {
                let got = unsafe {
                    d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b))
                };
                if got != a {
                    unsafe { d.destroy_buffer(b, None) };
                    return Err(format!("sparse buffer placed at {got:#x}, not {a:#x}"));
                }
            }
            Ok(b)
        };
        // the address ranges first, before any allocation could take their addresses
        let windows = store.windows().to_vec();
        for &(a, id) in &windows {
            let b = make(frame.buffers[&id].size, Some(a))?;
            m.windows.insert(id, b);
        }
        let mut cursor = windows.first().map(|w| w.0).unwrap_or(0);
        for &(a, id) in &windows {
            while cursor + PAGE <= a {
                let size = (a - cursor).min(4092 << 20);
                match make(size, Some(cursor)) {
                    Ok(b) => m.gaps.push(b),
                    Err(e) => println!(
                        "  mirror: gap at {cursor:#x} ({} MiB) left unmapped: {e}",
                        size >> 20
                    ),
                }
                cursor += size;
            }
            cursor = cursor.max(a + frame.buffers[&id].size);
        }
        // the memories, filled from their snapshots
        let mut bits = u32::MAX;
        for &b in m.windows.values() {
            bits &= unsafe { d.get_buffer_memory_requirements(b) }.memory_type_bits;
        }
        let want = vk::MemoryPropertyFlags::DEVICE_LOCAL
            | vk::MemoryPropertyFlags::HOST_VISIBLE
            | vk::MemoryPropertyFlags::HOST_COHERENT;
        let mt = gpu
            .memory_type(bits, want)
            .ok_or("no device-local memory the CPU can map (resizable BAR)")?;
        let t0 = std::time::Instant::now();
        let mut total = 0u64;
        for mem in store.buffer_memories() {
            let Some(info) = frame.memories.get(&mem) else {
                continue;
            };
            let size = info.size.div_ceil(PAGE) * PAGE;
            let mut flags = vk::MemoryAllocateFlagsInfo::default()
                .flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let dm = check(
                unsafe {
                    d.allocate_memory(
                        &vk::MemoryAllocateInfo::default()
                            .allocation_size(size)
                            .memory_type_index(mt)
                            .push_next(&mut flags),
                        None,
                    )
                },
                &format!(
                    "memory {mem} ({} MiB, {} MiB so far)",
                    size >> 20,
                    total >> 20
                ),
            )?;
            let ptr = check(
                unsafe { d.map_memory(dm, 0, size, vk::MemoryMapFlags::empty()) },
                "map memory",
            )? as *mut u8;
            m.mems.insert(mem, (dm, ptr as usize, size));
            let dst = unsafe { std::slice::from_raw_parts_mut(ptr, size as usize) };
            match info.snapshot {
                Some((index, len)) => {
                    let mut f = store
                        .reader(index)
                        .map_err(|e| format!("snapshot {index}: {e}"))?;
                    let n = (len.min(size)) as usize;
                    let mut chunk = vec![0u8; 64 << 20];
                    let mut at = 0;
                    while at < n {
                        let k = chunk.len().min(n - at);
                        let got = std::io::Read::read(&mut f, &mut chunk[..k])
                            .map_err(|e| e.to_string())?;
                        if got == 0 {
                            break;
                        }
                        dst[at..at + got].copy_from_slice(&chunk[..got]);
                        at += got;
                    }
                    dst[at..].fill(0);
                }
                None => dst.fill(0),
            }
            total += size;
        }
        println!(
            "  mirror: {} memories, {} MiB uploaded in {:.1} s",
            m.mems.len(),
            total >> 20,
            t0.elapsed().as_secs_f64()
        );
        // the window's pages bound as the capture had them
        let mut binds: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)> = Vec::new();
        for &(_, id) in &windows {
            let b = &frame.buffers[&id];
            let mut v = Vec::new();
            for (k, p) in b.pages.iter().enumerate() {
                let Some((mem, mo)) = *p else { continue };
                let Some(&(dm, _, size)) = m.mems.get(&mem) else {
                    continue;
                };
                if mo + b.page_size > size {
                    continue;
                }
                v.push(
                    vk::SparseMemoryBind::default()
                        .resource_offset(k as u64 * b.page_size)
                        .size(b.page_size)
                        .memory(dm)
                        .memory_offset(mo),
                );
            }
            binds.push((m.windows[&id], v));
        }
        let infos: Vec<vk::SparseBufferMemoryBindInfo> = binds
            .iter()
            .map(|(b, v)| {
                vk::SparseBufferMemoryBindInfo::default()
                    .buffer(*b)
                    .binds(v)
            })
            .collect();
        gpu.bind_sparse(&infos)?;
        store.set_live(Arc::new(LiveMirror(
            m.mems.iter().map(|(&k, v)| (k, (v.1, v.2))).collect(),
        )));
        Ok(m)
    }

    /// the frame's writes to memory in [from, to)
    pub fn apply_writes(&self, store: &Store, from: u64, to: u64) {
        for (&mem, &(_, ptr, size)) in &self.mems {
            if store.has_writes(mem, from, to) {
                let bytes =
                    unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, size as usize) };
                store.apply_writes(mem, bytes, from, to);
            }
        }
    }

    /// a dword of memory as the GPU has it now
    pub fn word(&self, mem: u64, off: u64) -> Option<u32> {
        let &(_, ptr, size) = self.mems.get(&mem)?;
        if off + 4 > size {
            return None;
        }
        Some(unsafe { ((ptr as *const u8).add(off as usize) as *const u32).read_unaligned() })
    }

    /// a buffer of the frame over the mirror's memory: the window's own, or one made like it (sparse, bound as the
    /// capture bound it)
    fn buffer(&self, gpu: &Gpu, resource: u64) -> Result<vk::Buffer, String> {
        if let Some(&b) = self.windows.get(&resource) {
            return Ok(b);
        }
        if let Some(&b) = self.extra.lock().unwrap().get(&resource) {
            return Ok(b);
        }
        let d = &gpu.device;
        let fb = gpu_frame_buffer(resource)?;
        let size = fb.size.div_ceil(PAGE) * PAGE;
        let (info, _) = sparse_info(size, None);
        let b = check(unsafe { d.create_buffer(&info, None) }, "bound buffer")?;
        let mut v = Vec::new();
        let mut page = |k: u64, mem: u64, mo: u64| {
            if let Some(&(dm, _, msize)) = self.mems.get(&mem)
                && mo % PAGE == 0
                && mo + PAGE <= msize
            {
                v.push(
                    vk::SparseMemoryBind::default()
                        .resource_offset(k * PAGE)
                        .size(PAGE)
                        .memory(dm)
                        .memory_offset(mo),
                );
            }
        };
        match fb.bind {
            Some((mem, mo)) => {
                if mo % PAGE != 0 {
                    unsafe { d.destroy_buffer(b, None) };
                    return Err(format!(
                        "buffer {resource} bound at memory offset {mo:#x}, not page aligned"
                    ));
                }
                for k in 0..size / PAGE {
                    page(k, mem, mo + k * PAGE);
                }
            }
            None => {
                let per = fb.page_size / PAGE;
                for (k, p) in fb.pages.iter().enumerate() {
                    if let Some((mem, mo)) = *p {
                        for j in 0..per {
                            page(k as u64 * per + j, mem, mo + j * PAGE);
                        }
                    }
                }
            }
        }
        gpu.bind_sparse(&[vk::SparseBufferMemoryBindInfo::default()
            .buffer(b)
            .binds(&v)])?;
        self.extra.lock().unwrap().insert(resource, b);
        Ok(b)
    }
}

static FRAME: std::sync::OnceLock<&'static crate::model::Frame> = std::sync::OnceLock::new();

pub fn set_frame(f: &'static crate::model::Frame) {
    let _ = FRAME.set(f);
}

fn gpu_frame_buffer(resource: u64) -> Result<&'static crate::model::Buffer, String> {
    FRAME
        .get()
        .and_then(|f| f.buffers.get(&resource))
        .ok_or_else(|| format!("buffer {resource} not in the frame"))
}

impl Drop for Mirror {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            for &b in self
                .windows
                .values()
                .chain(self.gaps.iter())
                .chain(self.extra.lock().unwrap().values())
            {
                self.device.destroy_buffer(b, None);
            }
            for &(m, _, _) in self.mems.values() {
                self.device.unmap_memory(m);
                self.device.free_memory(m, None);
            }
        }
    }
}

impl Gpu {
    fn bind_sparse(&self, infos: &[vk::SparseBufferMemoryBindInfo]) -> Result<(), String> {
        let d = &self.device;
        unsafe {
            let fence = check(
                d.create_fence(&vk::FenceCreateInfo::default(), None),
                "fence",
            )?;
            let r = d.queue_bind_sparse(
                self.queue,
                &[vk::BindSparseInfo::default().buffer_binds(infos)],
                fence,
            );
            let r = r.and_then(|_| d.wait_for_fences(&[fence], true, u64::MAX));
            d.destroy_fence(fence, None);
            check(r, "vkQueueBindSparse")
        }
    }

    /// One dispatch on the mirror: the frame's memory is already there, set 0 as given (images uploaded, unused slots
    /// filled); the images to read back come back
    pub fn dispatch_mirror(
        &self,
        spirv: &[u32],
        push: &[u32],
        wave: u32,
        groups: [u32; 3],
        set0: &Set0,
        mirror: &Mirror,
    ) -> Result<Vec<(u64, Vec<u8>)>, String> {
        let d = &self.device;
        let mut cleanup: Vec<Box<dyn FnOnce(&ash::Device)>> = Vec::new();
        let result = (|| -> Result<Vec<(u64, Vec<u8>)>, String> {
            let module = check(
                unsafe {
                    d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None)
                },
                "shader module",
            )?;
            cleanup.push(Box::new(move |d| unsafe {
                d.destroy_shader_module(module, None)
            }));
            let bound = self.build_set0(set0, &mut cleanup)?;
            self.fill_unused(bound.1, set0, spirv, Some(mirror), &mut cleanup)?;
            let range = [vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(256)];
            let set_layouts = [bound.0];
            let layout = check(
                unsafe {
                    d.create_pipeline_layout(
                        &vk::PipelineLayoutCreateInfo::default()
                            .push_constant_ranges(&range)
                            .set_layouts(&set_layouts),
                        None,
                    )
                },
                "pipeline layout",
            )?;
            cleanup.push(Box::new(move |d| unsafe {
                d.destroy_pipeline_layout(layout, None)
            }));
            let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
                .required_subgroup_size(wave);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .push_next(&mut size);
            let pipeline = unsafe {
                d.create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default()
                        .stage(stage)
                        .layout(layout)],
                    None,
                )
            }
            .map_err(|(_, e)| format!("compute pipeline: {e:?}"))?[0];
            cleanup.push(Box::new(move |d| unsafe {
                d.destroy_pipeline(pipeline, None)
            }));
            let cb = check(
                unsafe {
                    d.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default()
                            .command_pool(self.pool)
                            .command_buffer_count(1),
                    )
                },
                "command buffer",
            )?[0];
            let pool = self.pool;
            cleanup.push(Box::new(move |d| unsafe {
                d.free_command_buffers(pool, &[cb])
            }));
            unsafe {
                check(
                    d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()),
                    "begin",
                )?;
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(
                        vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::TRANSFER_WRITE
                            | vk::AccessFlags::HOST_WRITE,
                    )
                    .dst_access_mask(
                        vk::AccessFlags::SHADER_READ
                            | vk::AccessFlags::SHADER_WRITE
                            | vk::AccessFlags::TRANSFER_READ
                            | vk::AccessFlags::HOST_READ,
                    )];
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
                d.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                d.cmd_bind_descriptor_sets(
                    cb,
                    vk::PipelineBindPoint::COMPUTE,
                    layout,
                    0,
                    &[bound.1],
                    &[],
                );
                let mut words = push.to_vec();
                words.resize(64, 0);
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                d.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
                for (img, image, rb) in &bound.2 {
                    let regions: Vec<vk::BufferImageCopy> = img
                        .regions
                        .iter()
                        .map(|&(layer, mip, off, e)| {
                            vk::BufferImageCopy::default()
                                .buffer_offset(off as u64)
                                .image_subresource(
                                    vk::ImageSubresourceLayers::default()
                                        .aspect_mask(aspect_of(img.format))
                                        .mip_level(mip)
                                        .base_array_layer(if img.image_type == 2 {
                                            0
                                        } else {
                                            layer
                                        })
                                        .layer_count(1),
                                )
                                .image_extent(vk::Extent3D {
                                    width: e[0],
                                    height: e[1],
                                    depth: e[2],
                                })
                        })
                        .collect();
                    d.cmd_copy_image_to_buffer(
                        cb,
                        *image,
                        vk::ImageLayout::GENERAL,
                        rb.0,
                        &regions,
                    );
                }
                let host = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)];
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &host,
                    &[],
                    &[],
                );
                check(d.end_command_buffer(cb), "end")?;
                let fence = check(
                    d.create_fence(&vk::FenceCreateInfo::default(), None),
                    "fence",
                )?;
                cleanup.push(Box::new(move |d| d.destroy_fence(fence, None)));
                let cbs = [cb];
                check(
                    d.queue_submit(
                        self.queue,
                        &[vk::SubmitInfo::default().command_buffers(&cbs)],
                        fence,
                    ),
                    "submit",
                )?;
                check(
                    d.wait_for_fences(&[fence], true, 10_000_000_000),
                    "dispatch wait (device lost or hang?)",
                )?;
            }
            let mut out = Vec::new();
            for (img, _, (_, mem)) in &bound.2 {
                let p = check(
                    unsafe {
                        d.map_memory(*mem, 0, img.data.len() as u64, vk::MemoryMapFlags::empty())
                    },
                    "map readback",
                )? as *const u8;
                let mut v = vec![0u8; img.data.len()];
                unsafe { std::ptr::copy_nonoverlapping(p, v.as_mut_ptr(), v.len()) };
                unsafe { d.unmap_memory(*mem) };
                out.push((img.id, v));
            }
            Ok(out)
        })();
        unsafe {
            let _ = d.device_wait_idle();
        }
        for f in cleanup.into_iter().rev() {
            f(d);
        }
        result
    }
}
