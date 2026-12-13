use std::collections::BTreeSet;

use serde_json::{Map, Value, json};

use crate::emit::Emitted;
use crate::front::Source;
use crate::spirv::enums::Capability;

/// The device feature a capability needs (tools/rdna2spirv.py shader_meta, plus the ones only the Rust translator
/// declares)
fn feature(cap: &str) -> Option<&'static str> {
    Some(match cap {
        "FragmentBarycentricKHR" => "fragmentShaderBarycentric",
        "FragmentShaderPixelInterlockEXT" => "fragmentShaderPixelInterlock",
        "MeshShadingEXT" => "meshShader",
        "Geometry" => "geometryShader",
        "Float64" => "shaderFloat64",
        "Int64" => "shaderInt64",
        "Float16" => "shaderFloat16",
        "Int16" => "shaderInt16",
        "StorageImageWriteWithoutFormat" => "shaderStorageImageWriteWithoutFormat",
        "StorageImageReadWithoutFormat" => "shaderStorageImageReadWithoutFormat",
        "PhysicalStorageBufferAddresses" => "bufferDeviceAddress",
        "RuntimeDescriptorArray" => "runtimeDescriptorArray",
        "ImageGatherExtended" => "shaderImageGatherExtended",
        "SampledImageArrayDynamicIndexing" => "shaderSampledImageArrayDynamicIndexing",
        "StorageImageArrayDynamicIndexing" => "shaderStorageImageArrayDynamicIndexing",
        "MinLod" => "shaderResourceMinLod",
        "ClipDistance" => "shaderClipDistance",
        "CullDistance" => "shaderCullDistance",
        "ShaderLayer" => "shaderOutputLayer",
        "ShaderViewportIndex" => "shaderOutputViewportIndex",
        "DrawParameters" => "shaderDrawParameters",
        "Int64ImageEXT" => "shaderImageInt64Atomics",
        "DemoteToHelperInvocation" => "shaderDemoteToHelperInvocation",
        "FMAKHR" => "shaderFmaFloat32",
        _ => return None,
    })
}

#[derive(Default)]
struct Module {
    caps: BTreeSet<String>,
    exts: BTreeSet<String>,
    bindings: BTreeSet<u32>,
    zero_inf_nan: BTreeSet<u32>,
    denorm16: bool,
    ftz32: bool,
    sample_offset: bool,
}

fn string_at(words: &[u32]) -> String {
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

fn scan(words: &[u32]) -> Module {
    let mut m = Module::default();
    let mut i = 5;
    while i < words.len() {
        let (n, op) = ((words[i] >> 16) as usize, words[i] & 0xFFFF);
        if n == 0 || i + n > words.len() {
            break;
        }
        let w = &words[i + 1..i + n];
        match op {
            17 => {
                let name = Capability::ALL
                    .iter()
                    .find(|c| c.1 == w[0])
                    .map_or_else(|| w[0].to_string(), |c| c.0.to_string());
                m.caps.insert(name);
            }
            10 => {
                m.exts.insert(string_at(w));
            }
            // OpDecorate target Binding n
            71 if w.get(1) == Some(&33) => {
                m.bindings.insert(w[2]);
            }
            // OpExecutionMode main SignedZeroInfNanPreserve / DenormPreserve width
            16 if w.get(1) == Some(&4461) => {
                m.zero_inf_nan.insert(w[2]);
            }
            16 if w.get(1) == Some(&4459) && w.get(2) == Some(&16) => m.denorm16 = true,
            // OpExecutionMode main DenormFlushToZero 32
            16 if w.get(1) == Some(&4460) && w.get(2) == Some(&32) => m.ftz32 = true,
            // An Offset image operand on a sample (not a gather): VK_KHR_maintenance8
            87..=90 => {
                let mask_at = if op == 89 || op == 90 { 5 } else { 4 };
                if w.get(mask_at).is_some_and(|k| k & 0x10 != 0) {
                    m.sample_offset = true;
                }
            }
            _ => {}
        }
        i += n;
    }
    m
}

fn sha256(path: &std::path::Path) -> Option<String> {
    use sha2::{Digest, Sha256};
    let d = std::fs::read(path).ok()?;
    Some(
        Sha256::digest(&d)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect(),
    )
}

/// The index entry the runtime creates the pipeline from (the fields of tools/rdna2spirv.py shader_meta, default
/// mode), with `meta` from meta::collect (hashes, signatures, user-SGPR reads, table extents...)
pub fn entry(path: &str, src: &Source, e: &Emitted, meta: Map<String, Value>) -> Value {
    let module = scan(&e.words);
    let info = &e.info;
    let mut m = Map::new();
    let mut put = |k: &str, v: Value| {
        m.insert(k.to_string(), v);
    };
    put("stage", json!(src.stage));
    put("wave64", json!(src.wave64));
    put("control_flow", json!(info.control_flow));
    if let Some(r) = info.dispatch_reason {
        put("dispatch_reason", json!(r));
        if !info.dispatch_edges.is_empty() {
            put("dispatch_edges", json!(info.dispatch_edges));
        }
    }
    put(
        "fma",
        json!(match crate::emit::fma_mode() {
            crate::emit::Fma::Glsl => "glsl",
            crate::emit::Fma::Khr => "khr",
            crate::emit::Fma::Exact => "exact",
        }),
    );
    put("capabilities", json!(module.caps));
    put("extensions", json!(module.exts));
    let mut feats: BTreeSet<&str> = module.caps.iter().filter_map(|c| feature(c)).collect();
    feats.extend(info.clocks.iter().copied());
    put("features", json!(feats));
    put("bindings", json!(module.bindings));
    put(
        "push_constant_bytes",
        json!(if info.thread_limit { 160 } else { 144 }),
    );
    if info.thread_limit {
        put("thread_limit_dwords", json!([36, 37, 38]));
    }
    put(
        "subgroup_size",
        if info.emulated {
            Value::Null
        } else {
            json!(if src.wave64 { 64 } else { 32 })
        },
    );
    put(
        "wave64_emulated",
        json!(src.wave64 && (matches!(src.stage.as_str(), "vs" | "ps" | "gs") || info.emulated)),
    );
    if info.emulated {
        // no subgroup operation: the cross-lane data goes through x_buf in workgroup memory
        put("wave64_exchange", json!("workgroup"));
    }
    if module.sample_offset {
        put("needs_maintenance8", json!(true));
    }
    if module.caps.contains("SignedZeroInfNanPreserve") {
        let mut fc: Vec<String> = module
            .zero_inf_nan
            .iter()
            .map(|w| format!("shaderSignedZeroInfNanPreserveFloat{w}"))
            .collect();
        if module.denorm16 {
            fc.push("shaderDenormPreserveFloat16".into());
        }
        if module.ftz32 {
            fc.push("shaderDenormFlushToZeroFloat32".into());
        }
        put("float_controls", json!(fc));
    }
    if info.uses_code_base {
        put("uses_code_base", json!(true));
    }
    if let Some(cs) = &src.cs {
        put("local_size", json!(cs.size));
        put("user_sgprs", json!(cs.user_sgprs));
    }
    if let Some(ms) = &src.ms {
        put("local_size", json!(ms.size));
        put("max_vertices", json!(ms.maxv));
        put("max_primitives", json!(ms.maxp));
        put("params", json!(info.params));
    }
    if let Some(gs) = &src.gs {
        put("max_vertices", json!(gs.maxv));
        put(
            "gs_inputs",
            json!(gs.ins.iter().map(|r| r.0).collect::<Vec<_>>()),
        );
        put(
            "gs_outputs",
            json!(gs.outs.iter().map(|r| r.0).collect::<Vec<_>>()),
        );
        let locs = |v: &[(u32, u32)]| {
            let mut l: Vec<u32> = v.iter().filter(|r| r.1 != 1).map(|r| r.0).collect();
            l.sort_unstable();
            l
        };
        put("gs_input_locations", json!(locs(&gs.ins)));
        put("gs_output_locations", json!(locs(&gs.outs)));
    }
    // Every Workgroup byte: LDS, and a mesh shader's 4-byte counts
    let lds = 4 * info.lds_dwords + if src.ms.is_some() { 4 } else { 0 };
    if lds != 0 {
        put("lds_bytes", json!(lds));
    }
    if let Some(vs) = src.vs.as_ref().filter(|v| v.fetch) {
        let types: Vec<Value> = vs
            .inputs
            .iter()
            .map(|&(r, t)| {
                json!({"location": r, "type": match t { 1 => "uint", 2 => "sint", _ => "float" }})
            })
            .collect();
        put("vertex_inputs", Value::Array(types));
        let sig: Vec<Value> = vs
            .signature
            .iter()
            .map(|&(register, mask, system_value, component_type)| {
                json!({"register": register, "mask": mask, "system_value": system_value,
                       "component_type": component_type})
            })
            .collect();
        put("vertex_input_signature", Value::Array(sig));
    }
    if let Some(h) = sha256(std::path::Path::new(path)) {
        put("src_sha256", json!(h));
    }
    if !info.ps_system_inputs.is_empty() {
        put("ps_system_inputs", json!(info.ps_system_inputs));
    }
    if let Some(ps) = src.ps.as_ref().filter(|p| p.interpolants != 0) {
        put("ps_interpolants", json!(ps.interpolants));
        let fp16: Vec<usize> = (0..ps.interpolants)
            .filter(|&n| n < 128 && ps.fp16 >> n & 1 != 0)
            .collect();
        put("ps_fp16_interpolants", json!(fp16));
        put("ps_flat_interpolants", json!(ps.flat));
    }
    if !info.outputs.is_empty() {
        put("outputs", json!(info.outputs));
    }
    if let Some(n) = info.clip {
        put("clip_distance_count", json!(n));
    }
    if let Some(n) = info.cull {
        put("cull_distance_count", json!(n));
    }
    if info.writes_depth {
        put("writes_depth", json!(true));
    }
    if !info.inputs.is_empty() {
        put("inputs", json!(info.inputs));
    }
    put("translator", json!("rust"));
    if crate::emit::raw_descriptors() {
        put("descriptor_abi", json!("raw"));
    }
    if crate::emit::native_buffers() {
        put("buffer_abi", json!("native"));
    }
    put(
        "shader_profile",
        json!(if info.rdna_profile {
            "rdna"
        } else {
            "portable"
        }),
    );
    m.extend(meta);
    Value::Object(m)
}
