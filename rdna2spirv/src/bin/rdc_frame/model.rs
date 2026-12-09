// What a frame of the capture holds, read from the XML once: resources with their snapshots, the descriptor sets, the
// pipelines, the writes made during the frame and every dispatch with the state it was recorded with.

use victory_shader::hash::HashMap;
use std::path::Path;

use crate::xml::{Chunk, chunks};

#[derive(Clone, Debug, Default)]
pub struct Image {
    pub format: u32,
    pub extent: [u32; 3],
    pub mips: u32,
    pub layers: u32,
    pub snapshot: Option<(u64, u64)>, // (buffer index, bytes)
    pub bind: Option<ImageBind>,
    pub swizzle: Option<u32>, // the console swizzle mode of an in-place image (VkBootytrapImageSwizzle)
    // a sparse image's GPU address: its descriptor capture-replay data (VkOpaqueCaptureDescriptorDataCreateInfoEXT)
    pub capture_va: Option<u64>,
}

// where an image's memory is: an in-place image at a buffer's offset (VkBootytrapBindImageBuffer), or memory + offset
#[derive(Clone, Copy, Debug)]
pub enum ImageBind {
    Buffer(u64, u64),
    Memory(u64, u64),
}

#[derive(Clone, Debug, Default)]
pub struct View {
    pub image: u64,
    pub format: u32,
    pub view_type: u32,
    pub base_mip: u32,
    pub mips: u32,
    pub base_layer: u32,
    pub layers: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Sampler {
    pub mag: u32,
    pub min: u32,
    pub mip: u32,
    pub address: [u32; 3],
    pub compare: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Buffer {
    pub size: u64,
    pub address: Option<u64>, // the opaque capture address the buffer was created at
    pub bind: Option<(u64, u64)>, // (memory, offset) of an ordinary buffer
    pub pages: Vec<Option<(u64, u64)>>, // a sparse buffer's pages: (memory, offset)
    pub page_size: u64,
}

#[derive(Clone, Debug, Default)]
pub struct Memory {
    pub size: u64,
    pub address: Option<u64>, // the opaque capture address the memory was allocated at
    pub snapshot: Option<(u64, u64)>,
}

#[derive(Clone, Debug, Default)]
pub struct Slot {
    pub resource: u64,
    pub offset: u64,
    pub range: u64,
}

#[derive(Clone, Debug)]
pub enum WriteKind {
    // CPU writes to mapped memory: data in a buffer of the export
    Memory {
        memory: u64,
        offset: u64,
        data: u64,
        len: u64,
    },
    // vkCmdUpdateBuffer
    Update {
        buffer: u64,
        offset: u64,
        data: u64,
        len: u64,
    },
    // vkCmdFillBuffer
    Fill {
        buffer: u64,
        offset: u64,
        size: u64,
        value: u32,
    },
    // vkCmdCopyBuffer: (src offset, dst offset, size)
    Copy {
        src: u64,
        dst: u64,
        regions: Vec<(u64, u64, u64)>,
    },
}

#[derive(Clone, Debug)]
pub struct Write {
    pub at: u64,
    pub kind: WriteKind,
}

#[derive(Clone, Debug)]
pub struct ClearColor {
    pub at: u64,
    pub image: u64,
    pub float: [u32; 4],
    pub uint: [u32; 4],
    pub base_mip: u32,
    pub level_count: u32,
    pub base_layer: u32,
    pub layer_count: u32,
}

#[derive(Clone, Debug)]
pub struct Dispatch {
    pub at: u64,
    pub pipeline: u64,
    pub sets: Vec<u64>,
    pub push: Vec<u8>,
    pub groups: [u32; 3],
    pub indirect: Option<(u64, u64)>,
}

#[derive(Clone, Debug)]
pub struct Draw {
    pub at: u64,
    pub pipeline: u64,
    pub sets: Vec<u64>,
    pub push: Vec<u8>,
    pub vertex_count: u32,
    pub instance_count: u32,
    pub first_vertex: u32,
    pub first_instance: u32,
    // vkCmdDrawIndirect: buffer, offset, draw count, stride
    pub indirect: Option<(u64, u64, u32, u32)>,
    pub color_views: Vec<u64>,
    pub depth_view: u64,
    pub viewport: [f32; 4],
    pub area: [u32; 4],
    pub mesh: Option<MeshTasks>,
    // vkCmdDrawIndexed: the bound index buffer (buffer, offset, 32-bit indices) and the vertex offset; vertex_count and
    // first_vertex are then the index count and first index
    pub indexed: Option<(u64, u64, bool, i32)>,
}

#[derive(Clone, Copy, Debug)]
pub enum MeshTasks {
    Groups([u32; 3]),
    // buffer, offset, draw count, stride
    Indirect(u64, u64, u32, u32),
}

#[derive(Default)]
pub struct Frame {
    pub images: HashMap<u64, Image>,
    pub views: HashMap<u64, View>,
    pub samplers: HashMap<u64, Sampler>,
    pub buffers: HashMap<u64, Buffer>,
    pub memories: HashMap<u64, Memory>,
    pub set_layouts: HashMap<u64, Vec<(u32, u32, u32)>>, // (binding, type, count)
    pub set_layout: HashMap<u64, u64>,
    pub sets: HashMap<u64, Vec<Slot>>,
    pub pipelines: HashMap<u64, u64>, // compute pipeline -> shader module
    pub pipeline_wave: HashMap<u64, u32>, // compute pipeline -> required subgroup size
    pub module_wave: HashMap<u64, u32>, // shader module -> required subgroup size of the stage it was created with
    pub module_code: HashMap<u64, u64>, // shader module -> buffer index of its SPIR-V
    pub writes: Vec<Write>,
    pub clear_colors: Vec<ClearColor>,
    pub dispatches: Vec<Dispatch>,
    pub draws: Vec<Draw>,
    // graphics pipelines: (stage, module) of its own, its libraries, whether a blend is on
    pub gfx_stages: HashMap<u64, Vec<(u32, u64)>>,
    pub gfx_libs: HashMap<u64, Vec<u64>>,
    pub gfx_blend: HashMap<u64, bool>,
}

fn n(c: &Chunk, path: &str) -> u64 {
    c.get(path).and_then(|v| v.parse().ok()).unwrap_or(0)
}

// the values of `path` in order (the fields of an array of structs)
fn each(c: &Chunk, suffix: &str) -> Vec<u64> {
    c.all(suffix).map(|v| v.parse().unwrap_or(0)).collect()
}

impl Frame {
    pub fn read(xml: &Path) -> Frame {
        let mut f = Frame::default();
        // per command buffer: bound compute pipeline, compute sets, push constant bytes
        let mut pipeline: HashMap<u64, u64> = HashMap::default();
        let mut sets: HashMap<u64, Vec<u64>> = HashMap::default();
        let mut index_buffer: HashMap<u64, (u64, u64, bool)> = HashMap::default(); // command buffer -> bound indices
        let mut push: HashMap<u64, Vec<(u64, u64)>> = HashMap::default(); // (start, buffer index), applied in order
        let mut push_bytes: HashMap<u64, Vec<(u32, u64)>> = HashMap::default();
        let mut gpipeline: HashMap<u64, u64> = HashMap::default();
        let mut gsets: HashMap<u64, Vec<u64>> = HashMap::default();
        let mut targets: HashMap<u64, (Vec<u64>, u64, [u32; 4])> = HashMap::default();
        let mut viewport: HashMap<u64, [f32; 4]> = HashMap::default();
        let mut draw_push: HashMap<u64, Vec<(u32, u64)>> = HashMap::default();
        chunks(xml, |c| {
            let cb = n(&c, "commandBuffer");
            match c.name.as_str() {
                "vkCreateImage" => {
                    let id = n(&c, "Image");
                    f.images.insert(
                        id,
                        Image {
                            format: n(&c, "CreateInfo/format") as u32,
                            extent: [
                                n(&c, "CreateInfo/extent/width") as u32,
                                n(&c, "CreateInfo/extent/height") as u32,
                                n(&c, "CreateInfo/extent/depth") as u32,
                            ],
                            mips: n(&c, "CreateInfo/mipLevels") as u32,
                            layers: n(&c, "CreateInfo/arrayLayers") as u32,
                            snapshot: None,
                            bind: None,
                            swizzle: c.all("swizzleMode").next().and_then(|v| v.parse().ok()),
                            capture_va: c
                                .fields
                                .iter()
                                .find(|(p, _)| p.contains("opaqueCaptureDescriptorData"))
                                .and_then(|(_, v)| v.parse().ok())
                                .filter(|&a: &u64| a != 0),
                        },
                    );
                }
                "vkBindImageMemory" => {
                    let bind = ImageBind::Memory(n(&c, "memory"), n(&c, "memoryOffset"));
                    if let Some(i) = f.images.get_mut(&n(&c, "image")) {
                        i.bind = Some(bind);
                    }
                }
                "vkBindImageMemory2" => {
                    // per bind info, in field order: [pNext buffer, offset,] image, memory, memoryOffset
                    let (mut buffer, mut offset, mut image, mut memory) = (None, 0, 0, 0);
                    for (path, v) in &c.fields {
                        let v: u64 = v.parse().unwrap_or(0);
                        if path.ends_with("pNext/buffer") {
                            buffer = Some(v);
                        } else if path.ends_with("pNext/offset") {
                            offset = v;
                        } else if path.ends_with("struct/image") {
                            image = v;
                        } else if path.ends_with("struct/memory") {
                            memory = v;
                        } else if path.ends_with("struct/memoryOffset") {
                            let bind = match buffer.take() {
                                Some(b) => ImageBind::Buffer(b, offset),
                                None => ImageBind::Memory(memory, v),
                            };
                            if let Some(i) = f.images.get_mut(&image) {
                                i.bind = Some(bind);
                            }
                        }
                    }
                }
                "vkCreateImageView" => {
                    f.views.insert(
                        n(&c, "View"),
                        View {
                            image: n(&c, "CreateInfo/image"),
                            format: n(&c, "CreateInfo/format") as u32,
                            view_type: n(&c, "CreateInfo/viewType") as u32,
                            base_mip: n(&c, "CreateInfo/subresourceRange/baseMipLevel") as u32,
                            mips: n(&c, "CreateInfo/subresourceRange/levelCount") as u32,
                            base_layer: n(&c, "CreateInfo/subresourceRange/baseArrayLayer") as u32,
                            layers: n(&c, "CreateInfo/subresourceRange/layerCount") as u32,
                        },
                    );
                }
                "vkCreateSampler" => {
                    f.samplers.insert(
                        n(&c, "Sampler"),
                        Sampler {
                            mag: n(&c, "CreateInfo/magFilter") as u32,
                            min: n(&c, "CreateInfo/minFilter") as u32,
                            mip: n(&c, "CreateInfo/mipmapMode") as u32,
                            address: [
                                n(&c, "CreateInfo/addressModeU") as u32,
                                n(&c, "CreateInfo/addressModeV") as u32,
                                n(&c, "CreateInfo/addressModeW") as u32,
                            ],
                            compare: n(&c, "CreateInfo/compareOp") as u32,
                        },
                    );
                }
                "vkCreateBuffer" => {
                    let id = n(&c, "Buffer");
                    let address = c
                        .all("opaqueCaptureAddress")
                        .next()
                        .and_then(|v| v.parse().ok())
                        .filter(|&a: &u64| a != 0);
                    let b = f.buffers.entry(id).or_default();
                    b.size = n(&c, "CreateInfo/size");
                    b.address = address;
                }
                "vkBindBufferMemory" => {
                    let b = f.buffers.entry(n(&c, "buffer")).or_default();
                    b.bind = Some((n(&c, "memory"), n(&c, "memoryOffset")));
                }
                "vkAllocateMemory" => {
                    let address = c
                        .all("opaqueCaptureAddress")
                        .next()
                        .and_then(|v| v.parse().ok())
                        .filter(|&a: &u64| a != 0);
                    let m = f.memories.entry(n(&c, "Memory")).or_default();
                    m.size = n(&c, "AllocateInfo/allocationSize");
                    m.address = address;
                }
                "vkCreateDescriptorSetLayout" => {
                    let bindings = each(&c, "pBindings/struct/binding");
                    let types = each(&c, "pBindings/struct/descriptorType");
                    let counts = each(&c, "pBindings/struct/descriptorCount");
                    let layout = bindings
                        .iter()
                        .zip(types.iter().zip(counts.iter()))
                        .map(|(&b, (&t, &k))| (b as u32, t as u32, k as u32))
                        .collect();
                    f.set_layouts.insert(n(&c, "SetLayout"), layout);
                }
                "vkAllocateDescriptorSets" => {
                    let layout = c
                        .all("pSetLayouts/ResourceId")
                        .next()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0);
                    f.set_layout.insert(n(&c, "DescriptorSet"), layout);
                }
                "vkCreateGraphicsPipelines" => {
                    let p = n(&c, "Pipeline");
                    // a stage's subgroup size is in its pNext, ahead of its module
                    let mut wave = None;
                    for (path, v) in &c.fields {
                        if path.ends_with("requiredSubgroupSize") {
                            wave = v.parse().ok();
                        } else if path.ends_with("pStages/struct/module")
                            && let Some(w) = wave.take()
                        {
                            f.module_wave.insert(v.parse().unwrap_or(0), w);
                        }
                    }
                    let stages = each(&c, "pStages/struct/stage");
                    let modules = each(&c, "pStages/struct/module");
                    f.gfx_stages.insert(
                        p,
                        stages
                            .iter()
                            .zip(modules.iter())
                            .map(|(&s, &m)| (s as u32, m))
                            .collect(),
                    );
                    let libs = each(&c, "pLibraries/ResourceId");
                    if !libs.is_empty() {
                        f.gfx_libs.insert(p, libs);
                    }
                    if c.all("blendEnable").any(|v| v != "0") {
                        f.gfx_blend.insert(p, true);
                    }
                }
                "vkCreateComputePipelines" => {
                    f.pipelines
                        .insert(n(&c, "Pipeline"), n(&c, "CreateInfo/stage/module"));
                    if let Some(w) = c
                        .all("requiredSubgroupSize")
                        .next()
                        .and_then(|v| v.parse().ok())
                    {
                        f.pipeline_wave.insert(n(&c, "Pipeline"), w);
                        f.module_wave.insert(n(&c, "CreateInfo/stage/module"), w);
                    }
                }
                "vkCreateShaderModule" => {
                    f.module_code
                        .insert(n(&c, "ShaderModule"), n(&c, "CreateInfo/pCode"));
                }
                "Internal::Initial Contents" => {
                    let id = n(&c, "id");
                    let ty = n(&c, "type");
                    let snap = c
                        .get("Contents")
                        .and_then(|b| b.parse().ok())
                        .map(|b| (b, n(&c, "ContentsSize")));
                    match ty {
                        5 => f.memories.entry(id).or_default().snapshot = snap,
                        8 => {
                            if let Some(i) = f.images.get_mut(&id) {
                                i.snapshot = snap;
                            }
                        }
                        6 => {
                            // a sparse buffer's page table
                            let b = f.buffers.entry(id).or_default();
                            b.page_size =
                                n(&c, "sparseTables/struct/table/m_PageByteSize").max(65536);
                            let mut pages = Vec::new();
                            let mut mem = 0u64;
                            let mut single: Option<(u64, u64)> = None;
                            for (p, v) in &c.fields {
                                let v: u64 = v.parse().unwrap_or(0);
                                if p.ends_with("singleMapping/memory") {
                                    mem = v;
                                } else if p.ends_with("singleMapping/offset") {
                                    if mem != 0 {
                                        single = Some((mem, v));
                                    }
                                } else if p.ends_with("pages/struct/memory")
                                    || p.ends_with("pages/Page/memory")
                                {
                                    mem = v;
                                } else if p.ends_with("pages/struct/offset")
                                    || p.ends_with("pages/Page/offset")
                                {
                                    pages.push(if mem != 0 { Some((mem, v)) } else { None });
                                }
                            }
                            if pages.is_empty()
                                && let Some((m, o)) = single
                            {
                                let count = b.size.div_ceil(b.page_size);
                                pages =
                                    (0..count).map(|k| Some((m, o + k * b.page_size))).collect();
                            }
                            b.pages = pages;
                        }
                        19 => {
                            let mut slots: Vec<Slot> = Vec::new();
                            for (p, v) in &c.fields {
                                if !p.starts_with("Bindings/") {
                                    continue;
                                }
                                let v: u64 = v.parse().unwrap_or(0);
                                if p.ends_with("/type") {
                                    slots.push(Slot::default());
                                } else if let Some(s) = slots.last_mut() {
                                    if p.ends_with("/resource") {
                                        s.resource = v;
                                    } else if p.ends_with("/offset") {
                                        s.offset = v;
                                    } else if p.ends_with("/range") {
                                        s.range = v;
                                    }
                                }
                            }
                            f.sets.insert(id, slots);
                        }
                        _ => {}
                    }
                }
                "Internal::Coherent Mapped Memory Write" => f.writes.push(Write {
                    at: c.index,
                    kind: WriteKind::Memory {
                        memory: n(&c, "MemRange/memory"),
                        offset: n(&c, "MemRange/offset"),
                        data: n(&c, "MapData"),
                        len: n(&c, "MemRange/size"),
                    },
                }),
                "vkCmdUpdateBuffer" => f.writes.push(Write {
                    at: c.index,
                    kind: WriteKind::Update {
                        buffer: n(&c, "destBuffer"),
                        offset: n(&c, "destOffset"),
                        data: n(&c, "Data"),
                        len: n(&c, "dataSize"),
                    },
                }),
                "vkCmdFillBuffer" => f.writes.push(Write {
                    at: c.index,
                    kind: WriteKind::Fill {
                        buffer: n(&c, "destBuffer"),
                        offset: n(&c, "destOffset"),
                        size: n(&c, "fillSize"),
                        value: n(&c, "data") as u32,
                    },
                }),
                "vkCmdCopyBuffer" => {
                    let s = each(&c, "srcOffset");
                    let d = each(&c, "dstOffset");
                    let z = each(&c, "pRegions/struct/size");
                    f.writes.push(Write {
                        at: c.index,
                        kind: WriteKind::Copy {
                            src: n(&c, "srcBuffer"),
                            dst: n(&c, "destBuffer"),
                            regions: s
                                .iter()
                                .zip(d.iter().zip(z.iter()))
                                .map(|(&a, (&b, &k))| (a, b, k))
                                .collect(),
                        },
                    })
                }
                "vkBeginCommandBuffer" => {
                    let cb = n(&c, "CommandBuffer").max(cb);
                    pipeline.remove(&cb);
                    sets.remove(&cb);
                    push.remove(&cb);
                    gpipeline.remove(&cb);
                    gsets.remove(&cb);
                    targets.remove(&cb);
                    viewport.remove(&cb);
                }
                "vkCmdBindPipeline" => {
                    if n(&c, "pipelineBindPoint") == 1 {
                        pipeline.insert(cb, n(&c, "pipeline"));
                    } else {
                        gpipeline.insert(cb, n(&c, "pipeline"));
                    }
                }
                "vkCmdBeginRendering" => {
                    let views = each(&c, "pColorAttachments/struct/imageView");
                    let depth = n(&c, "pRenderingInfo/pDepthAttachment/imageView");
                    let area = [
                        n(&c, "pRenderingInfo/renderArea/offset/x") as u32,
                        n(&c, "pRenderingInfo/renderArea/offset/y") as u32,
                        n(&c, "pRenderingInfo/renderArea/extent/width") as u32,
                        n(&c, "pRenderingInfo/renderArea/extent/height") as u32,
                    ];
                    targets.insert(cb, (views, depth, area));
                }
                "vkCmdSetViewport" => {
                    let fl = |k: &str| {
                        c.all(k)
                            .next()
                            .and_then(|v| v.parse::<f32>().ok())
                            .unwrap_or(0.0)
                    };
                    viewport.insert(cb, [fl("/x"), fl("/y"), fl("/width"), fl("/height")]);
                }
                "vkCmdBindIndexBuffer" => {
                    index_buffer.insert(
                        cb,
                        (n(&c, "buffer"), n(&c, "offset"), n(&c, "indexType") == 1),
                    );
                }
                "vkCmdDraw"
                | "vkCmdDrawIndexed"
                | "vkCmdDrawIndexedIndirect"
                | "vkCmdDrawIndirect"
                | "vkCmdDrawMeshTasksEXT"
                | "vkCmdDrawMeshTasksIndirectEXT" => {
                    let (views, depth, area) = targets.get(&cb).cloned().unwrap_or_default();
                    let indexed =
                        c.name == "vkCmdDrawIndexed" || c.name == "vkCmdDrawIndexedIndirect";
                    let mesh = match c.name.as_str() {
                        "vkCmdDrawMeshTasksEXT" => Some(MeshTasks::Groups([
                            n(&c, "groupCountX") as u32,
                            n(&c, "groupCountY") as u32,
                            n(&c, "groupCountZ") as u32,
                        ])),
                        "vkCmdDrawMeshTasksIndirectEXT" => Some(MeshTasks::Indirect(
                            n(&c, "buffer"),
                            n(&c, "offset"),
                            n(&c, "drawCount") as u32,
                            n(&c, "stride") as u32,
                        )),
                        _ => None,
                    };
                    f.draws.push(Draw {
                        at: c.index,
                        pipeline: gpipeline.get(&cb).copied().unwrap_or(0),
                        sets: gsets.get(&cb).cloned().unwrap_or_default(),
                        push: Vec::new(),
                        vertex_count: n(&c, if indexed { "indexCount" } else { "vertexCount" })
                            as u32,
                        instance_count: (n(&c, "instanceCount") as u32).max(1),
                        first_vertex: n(&c, if indexed { "firstIndex" } else { "firstVertex" })
                            as u32,
                        first_instance: n(&c, "firstInstance") as u32,
                        indirect: (c.name == "vkCmdDrawIndirect"
                            || c.name == "vkCmdDrawIndexedIndirect")
                            .then(|| {
                                (
                                    n(&c, "buffer"),
                                    n(&c, "offset"),
                                    n(&c, "count") as u32,
                                    n(&c, "stride") as u32,
                                )
                            }),
                        color_views: views,
                        depth_view: depth,
                        viewport: viewport.get(&cb).copied().unwrap_or([
                            0.0,
                            0.0,
                            area[2] as f32,
                            area[3] as f32,
                        ]),
                        area,
                        mesh,
                        indexed: indexed.then(|| {
                            let (b, off, wide) = index_buffer.get(&cb).copied().unwrap_or_default();
                            let vo = c
                                .get("vertexOffset")
                                .and_then(|v| v.parse::<i32>().ok())
                                .unwrap_or(0);
                            (b, off, wide, vo)
                        }),
                    });
                    draw_push.insert(
                        c.index,
                        push.get(&cb)
                            .cloned()
                            .unwrap_or_default()
                            .into_iter()
                            .map(|(s, b)| (s as u32, b))
                            .collect(),
                    );
                }
                "vkCmdBindDescriptorSets" => {
                    let first = n(&c, "firstSet") as usize;
                    let s = if n(&c, "pipelineBindPoint") == 1 {
                        sets.entry(cb).or_default()
                    } else {
                        gsets.entry(cb).or_default()
                    };
                    for (k, id) in each(&c, "pDescriptorSets/ResourceId")
                        .into_iter()
                        .enumerate()
                    {
                        if s.len() <= first + k {
                            s.resize(first + k + 1, 0);
                        }
                        s[first + k] = id;
                    }
                }
                "vkCmdPushConstants" => {
                    push.entry(cb)
                        .or_default()
                        .push((n(&c, "start"), n(&c, "values")));
                }
                "vkCmdDispatch" | "vkCmdDispatchIndirect" => {
                    let indirect = (c.name == "vkCmdDispatchIndirect")
                        .then(|| (n(&c, "buffer"), n(&c, "offset")));
                    f.dispatches.push(Dispatch {
                        at: c.index,
                        pipeline: pipeline.get(&cb).copied().unwrap_or(0),
                        sets: sets.get(&cb).cloned().unwrap_or_default(),
                        push: Vec::new(),
                        groups: [n(&c, "x") as u32, n(&c, "y") as u32, n(&c, "z") as u32],
                        indirect,
                    });
                    push_bytes.insert(
                        c.index,
                        push.get(&cb)
                            .cloned()
                            .unwrap_or_default()
                            .into_iter()
                            .map(|(s, b)| (s as u32, b))
                            .collect(),
                    );
                }
                "vkCmdClearColorImage" => {
                    let values = |suffix: &str| {
                        let mut out = [0u32; 4];
                        for (i, v) in c.all(suffix).take(4).enumerate() {
                            out[i] = v.parse().unwrap_or(0);
                        }
                        out
                    };
                    f.clear_colors.push(ClearColor {
                        at: c.index,
                        image: n(&c, "image"),
                        float: values("float32"),
                        uint: values("uint32"),
                        base_mip: c
                            .all("baseMipLevel")
                            .next()
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(0),
                        level_count: c
                            .all("levelCount")
                            .next()
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(1),
                        base_layer: c
                            .all("baseArrayLayer")
                            .next()
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(0),
                        layer_count: c
                            .all("layerCount")
                            .next()
                            .and_then(|v| v.parse().ok())
                            .unwrap_or(1),
                    });
                }
                _ => {}
            }
        });
        // VK_REMAINING_MIP_LEVELS / ARRAY_LAYERS
        for v in f.views.values_mut() {
            if let Some(i) = f.images.get(&v.image) {
                if v.mips == u32::MAX || v.mips == 0 {
                    v.mips = i.mips.saturating_sub(v.base_mip).max(1);
                }
                if v.layers == u32::MAX || v.layers == 0 {
                    v.layers = i.layers.saturating_sub(v.base_layer).max(1);
                }
            }
        }
        // the push constants: (start, buffer index) per dispatch, resolved when its buffers are read
        for d in &mut f.dispatches {
            let list = push_bytes.remove(&d.at).unwrap_or_default();
            let mut enc = Vec::new();
            for (s, b) in list {
                enc.extend_from_slice(&s.to_le_bytes());
                enc.extend_from_slice(&b.to_le_bytes());
            }
            d.push = enc;
        }
        for d in &mut f.draws {
            let list = draw_push.remove(&d.at).unwrap_or_default();
            let mut enc = Vec::new();
            for (s, b) in list {
                enc.extend_from_slice(&s.to_le_bytes());
                enc.extend_from_slice(&b.to_le_bytes());
            }
            d.push = enc;
        }
        f
    }

    // a graphics pipeline's (stage, module), through its libraries
    pub fn gfx_modules(&self, p: u64) -> Vec<(u32, u64)> {
        let mut out = self.gfx_stages.get(&p).cloned().unwrap_or_default();
        for l in self.gfx_libs.get(&p).into_iter().flatten() {
            out.extend(self.gfx_modules(*l));
        }
        out
    }

    pub fn gfx_blend_on(&self, p: u64) -> bool {
        self.gfx_blend.contains_key(&p)
            || self
                .gfx_libs
                .get(&p)
                .into_iter()
                .flatten()
                .any(|l| self.gfx_blend_on(*l))
    }

    // descriptor slot of (set, binding, element)
    /// the GPU address an image's memory starts at (low 48 bits), from its bind
    pub fn image_address(&self, image: &Image) -> Option<u64> {
        if image.bind.is_none() {
            return image.capture_va.map(|a| a & ((1 << 48) - 1));
        }
        let a = match image.bind? {
            ImageBind::Buffer(b, off) => self.buffers.get(&b)?.address? + off,
            ImageBind::Memory(m, off) => self.memories.get(&m)?.address? + off,
        };
        Some(a & ((1 << 48) - 1))
    }

    pub fn slot(&self, set: u64, binding: u32, element: u64) -> Option<&Slot> {
        let layout = self.set_layouts.get(self.set_layout.get(&set)?)?;
        let mut base = 0u64;
        let mut sorted = layout.clone();
        sorted.sort();
        for (b, _, count) in sorted {
            if b == binding {
                if element >= count as u64 {
                    return None;
                }
                return self.sets.get(&set)?.get((base + element) as usize);
            }
            base += count as u64;
        }
        None
    }
}
