// A recorded dispatch on the real GPU (RADV), to set beside the interpreter's result: the pages the dispatch touches
// are bound in sparse buffers placed at their own GPU addresses (capture-replay addresses, 2 GiB apart from the heap
// base), filled with what the replay had before the dispatch, the translated shader runs with the recorded push
// constants, and the pages come back for the comparison.

use std::collections::BTreeMap;
use std::ffi::CStr;

use ash::vk;

const PAGE: u64 = 65536;
const CHUNK: u64 = 2 << 30;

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
}

fn check<T>(r: Result<T, vk::Result>, what: &str) -> Result<T, String> {
    r.map_err(|e| format!("{what}: {e:?}"))
}

impl Gpu {
    pub fn new() -> Result<Gpu, String> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("Vulkan loader: {e}"))?;
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
        let instance = check(
            unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) },
            "vkCreateInstance",
        )?;
        let devices = check(unsafe { instance.enumerate_physical_devices() }, "vkEnumeratePhysicalDevices")?;
        let mut chosen = None;
        for &d in &devices {
            let p = unsafe { instance.get_physical_device_properties(d) };
            let name = unsafe { CStr::from_ptr(p.device_name.as_ptr()) }.to_string_lossy().into_owned();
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
            .position(|f| f.queue_flags.contains(want) && !f.queue_flags.contains(vk::QueueFlags::GRAPHICS))
            .or_else(|| families.iter().position(|f| f.queue_flags.contains(want)))
            .ok_or("no compute queue with sparse binding")? as u32;

        {
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12);
            unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
            let sparse = f2.features.sparse_residency_buffer;
            if f12.buffer_device_address_capture_replay == 0 || sparse == 0 {
                return Err("the GPU lacks capture-replay addresses or sparse residency buffers".into());
            }
        }
        // every feature the device has, as the shaders may use any of them
        let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut f13);
        unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
        let priorities = [1.0f32];
        let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priorities)];
        let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).push_next(&mut f2);
        let device = check(unsafe { instance.create_device(pdev, &info, None) }, "vkCreateDevice")?;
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
        Ok(Gpu { _entry: entry, instance, pdev, device, queue, family, pool, memory, name })
    }

    fn memory_type(&self, bits: u32, want: vk::MemoryPropertyFlags) -> Option<u32> {
        (0..self.memory.memory_type_count)
            .find(|&i| bits & (1 << i) != 0 && self.memory.memory_types[i as usize].property_flags.contains(want))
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
        pages: &BTreeMap<u64, Vec<u8>>,
    ) -> Result<BTreeMap<u64, Vec<u8>>, String> {
        let d = &self.device;
        let _ = (self.pdev, self.family, &self.instance);
        // the chunks the pages fall in, each a sparse buffer at heap + k * CHUNK
        let mut chunks: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
        for &p in pages.keys() {
            if p < heap {
                return Err(format!("page {p:#x} below the heap base {heap:#x}"));
            }
            chunks.entry((p - heap) / CHUNK).or_default().push(p);
        }
        let mut cleanup: Vec<Box<dyn FnOnce(&ash::Device)>> = Vec::new();
        let result = (|| -> Result<BTreeMap<u64, Vec<u8>>, String> {
            let mut buffers: BTreeMap<u64, vk::Buffer> = BTreeMap::new();
            let mut binds: Vec<(vk::Buffer, Vec<vk::SparseMemoryBind>)> = Vec::new();
            let total = pages.len() as u64 * PAGE;
            // device memory for every page, one block
            let mut type_bits = u32::MAX;
            for (&k, _) in &chunks {
                let mut replay = vk::BufferOpaqueCaptureAddressCreateInfo::default().opaque_capture_address(heap + k * CHUNK);
                let info = vk::BufferCreateInfo::default()
                    .size(CHUNK)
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
                let b = check(unsafe { d.create_buffer(&info, None) }, "sparse buffer")?;
                cleanup.push(Box::new(move |d| unsafe { d.destroy_buffer(b, None) }));
                let at = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(b)) };
                if at != heap + k * CHUNK {
                    return Err(format!("chunk {k} placed at {at:#x}, not {:#x}", heap + k * CHUNK));
                }
                type_bits &= unsafe { d.get_buffer_memory_requirements(b) }.memory_type_bits;
                buffers.insert(k, b);
            }
            let mt = self
                .memory_type(type_bits, vk::MemoryPropertyFlags::DEVICE_LOCAL)
                .or_else(|| self.memory_type(type_bits, vk::MemoryPropertyFlags::empty()))
                .ok_or("no memory type for the sparse pages")?;
            let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
            let mem = check(
                unsafe {
                    d.allocate_memory(
                        &vk::MemoryAllocateInfo::default().allocation_size(total).memory_type_index(mt).push_next(&mut flags),
                        None,
                    )
                },
                "page memory",
            )?;
            cleanup.push(Box::new(move |d| unsafe { d.free_memory(mem, None) }));
            let mut slot = 0u64;
            let mut where_: BTreeMap<u64, u64> = BTreeMap::new(); // page -> offset in the staging/page memory
            for (&k, list) in &chunks {
                let mut v = Vec::new();
                for &p in list {
                    v.push(
                        vk::SparseMemoryBind::default()
                            .resource_offset(p - heap - k * CHUNK)
                            .size(PAGE)
                            .memory(mem)
                            .memory_offset(slot * PAGE),
                    );
                    where_.insert(p, slot * PAGE);
                    slot += 1;
                }
                binds.push((buffers[&k], v));
            }
            let infos: Vec<vk::SparseBufferMemoryBindInfo> =
                binds.iter().map(|(b, v)| vk::SparseBufferMemoryBindInfo::default().buffer(*b).binds(v)).collect();
            let fence = check(unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }, "fence")?;
            cleanup.push(Box::new(move |d| unsafe { d.destroy_fence(fence, None) }));
            check(
                unsafe { d.queue_bind_sparse(self.queue, &[vk::BindSparseInfo::default().buffer_binds(&infos)], fence) },
                "vkQueueBindSparse",
            )?;
            check(unsafe { d.wait_for_fences(&[fence], true, u64::MAX) }, "bind wait")?;
            check(unsafe { d.reset_fences(&[fence]) }, "fence reset")?;

            // staging: the pages in, then out
            let staging = check(
                unsafe {
                    d.create_buffer(
                        &vk::BufferCreateInfo::default()
                            .size(total)
                            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST),
                        None,
                    )
                },
                "staging buffer",
            )?;
            cleanup.push(Box::new(move |d| unsafe { d.destroy_buffer(staging, None) }));
            let req = unsafe { d.get_buffer_memory_requirements(staging) };
            let host = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
            let smt = self.memory_type(req.memory_type_bits, host).ok_or("no host memory type")?;
            let smem = check(
                unsafe { d.allocate_memory(&vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(smt), None) },
                "staging memory",
            )?;
            cleanup.push(Box::new(move |d| unsafe { d.free_memory(smem, None) }));
            check(unsafe { d.bind_buffer_memory(staging, smem, 0) }, "staging bind")?;
            let mapped = check(unsafe { d.map_memory(smem, 0, total, vk::MemoryMapFlags::empty()) }, "map")? as *mut u8;
            for (p, bytes) in pages {
                let o = where_[p] as usize;
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), mapped.add(o), PAGE as usize) };
            }

            // the pipeline
            let module = check(
                unsafe { d.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(spirv), None) },
                "shader module",
            )?;
            cleanup.push(Box::new(move |d| unsafe { d.destroy_shader_module(module, None) }));
            let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(256)];
            let layout = check(
                unsafe { d.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None) },
                "pipeline layout",
            )?;
            cleanup.push(Box::new(move |d| unsafe { d.destroy_pipeline_layout(layout, None) }));
            let mut size = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default().required_subgroup_size(wave);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main")
                .push_next(&mut size);
            let pipelines = unsafe {
                d.create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None)
            }
            .map_err(|(_, e)| format!("compute pipeline: {e:?}"))?;
            let pipeline = pipelines[0];
            cleanup.push(Box::new(move |d| unsafe { d.destroy_pipeline(pipeline, None) }));

            // record: upload, dispatch, download
            let cb = check(
                unsafe {
                    d.allocate_command_buffers(
                        &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1),
                    )
                },
                "command buffer",
            )?[0];
            let pool = self.pool;
            cleanup.push(Box::new(move |d| unsafe { d.free_command_buffers(pool, &[cb]) }));
            unsafe {
                check(d.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()), "begin")?;
                for (&k, list) in &chunks {
                    let regions: Vec<vk::BufferCopy> = list
                        .iter()
                        .map(|&p| vk::BufferCopy::default().src_offset(where_[&p]).dst_offset(p - heap - k * CHUNK).size(PAGE))
                        .collect();
                    d.cmd_copy_buffer(cb, staging, buffers[&k], &regions);
                }
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_READ)];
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
                let mut words = push.to_vec();
                words.resize(64, 0);
                let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
                d.cmd_push_constants(cb, layout, vk::ShaderStageFlags::COMPUTE, 0, &bytes);
                d.cmd_dispatch(cb, groups[0], groups[1], groups[2]);
                d.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
                for (&k, list) in &chunks {
                    let regions: Vec<vk::BufferCopy> = list
                        .iter()
                        .map(|&p| vk::BufferCopy::default().src_offset(p - heap - k * CHUNK).dst_offset(where_[&p]).size(PAGE))
                        .collect();
                    d.cmd_copy_buffer(cb, buffers[&k], staging, &regions);
                }
                check(d.end_command_buffer(cb), "end")?;
                let cbs = [cb];
                check(d.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence), "submit")?;
                check(d.wait_for_fences(&[fence], true, 10_000_000_000), "dispatch wait (device lost or hang?)")?;
            }
            let mut out = BTreeMap::new();
            for &p in pages.keys() {
                let o = where_[&p] as usize;
                let mut v = vec![0u8; PAGE as usize];
                unsafe { std::ptr::copy_nonoverlapping(mapped.add(o), v.as_mut_ptr(), PAGE as usize) };
                out.insert(p, v);
            }
            unsafe { d.unmap_memory(smem) };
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
