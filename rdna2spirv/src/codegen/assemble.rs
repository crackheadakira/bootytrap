//! `assemble(g)` and its finishing passes (`dedupe_types`, `insert_late_constants`, `no_contraction`,
//! `split_big_switch`), production configuration: FLOAT_CONTROLS and STRUCTURED on, no --pc-tail-ubo,
//! --bary-fallback, --f16-interp-fallback or --mesh-compute.

use std::collections::{BTreeSet, HashMap};
use std::sync::LazyLock;

use regex::Regex;

use super::{FragInput, Gen, MAX_SHARED_BYTES, R, SGPRS, USER_SGPRS, unsupported};
use crate::cfg_structure::{self, Item};

pub const MAX_STRUCTURED_DEPTH: usize = 64;
const SWITCH_CHUNK: usize = 16000;

macro_rules! sv {
    ($($e:expr),* $(,)?) => { vec![$(String::from($e)),*] };
}

const HEAP_BASE_ENTRY: [&str; 6] = [
    "%heap_base_lo = OpLoad %uint %ud_base_lo_p",
    "%heap_base_hi = OpLoad %uint %ud_base_hi_p",
    "%heap_base_lo64 = OpUConvert %ulong %heap_base_lo",
    "%heap_base_hi64 = OpUConvert %ulong %heap_base_hi",
    "%heap_base_hi_sh = OpShiftLeftLogical %ulong %heap_base_hi64 %c64_32",
    "%heap_base = OpBitwiseOr %ulong %heap_base_hi_sh %heap_base_lo64",
];

fn pc_tail_chain(name: &str, member: i128, g: &mut Gen) -> String {
    format!(
        "{name} = OpAccessChain %_ptr_PC_uint %user_data {}",
        g.cu(member)
    )
}

/// `capped_tree`: the structured tree and its depth; tree None past MAX_STRUCTURED_DEPTH.
pub fn capped_tree(succ: &[Vec<usize>]) -> (Option<Vec<Item>>, Option<usize>) {
    let Some(tree) = cfg_structure::structure(succ) else {
        return (None, None);
    };
    let nesting = cfg_structure::depth(&tree);
    if nesting > MAX_STRUCTURED_DEPTH {
        return (None, Some(nesting));
    }
    (Some(tree), Some(nesting))
}

impl Gen {
    pub fn x_buf_bytes(&self) -> i64 {
        if self.bar_rounds && !self.bar_counts_in_lds(None) {
            12
        } else {
            0
        }
    }

    pub fn bar_counts_in_lds(&self, lds_used: Option<bool>) -> bool {
        let used = lds_used.unwrap_or(self.uses_lds);
        self.bar_rounds && used && 4 * self.lds_dwords + 12 > 16384
    }

    /// `fit_shared_memory`.
    pub fn fit_shared_memory(&mut self) {
        if self.cs.is_none() {
            return;
        }
        let room = (MAX_SHARED_BYTES
            - if self.bar_counts_in_lds(Some(true)) {
                0
            } else {
                self.x_buf_bytes()
            })
        .div_euclid(4);
        if self.lds_bound.is_none() && self.lds_dwords > room && room >= self.lds_declared.max(1) {
            self.lds_dwords = self.lds_declared;
            self.lds_bound = Some(self.lds_declared);
            self.cu(i128::from(self.lds_declared));
        }
    }

    fn blk(&self, i: usize) -> &[String] {
        self.blocks[i].as_deref().unwrap_or(&[])
    }

    fn place_structured(&self, items: &[Item], body: &mut Vec<String>, count: &mut usize) {
        fn label(count: &mut usize, p: &str) -> String {
            *count += 1;
            format!("%{p}{count}")
        }
        for it in items {
            match it {
                Item::Block(b) => {
                    body.push(format!("OpBranch %blk{b}"));
                    body.push(format!("%blk{b} = OpLabel"));
                    body.extend(self.blk(*b).iter().cloned());
                }
                Item::Guard(b, sub) => {
                    let (v, c) = (label(count, "g_pc"), label(count, "g_is"));
                    let (doo, end) = (label(count, "g_do"), label(count, "g_end"));
                    let k = &self.consts[&(*b as u32)];
                    body.extend(sv![
                        format!("{v} = OpLoad %uint %pc"),
                        format!("{c} = OpIEqual %bool {v} {k}"),
                        format!("OpSelectionMerge {end} None"),
                        format!("OpBranchConditional {c} {doo} {end}"),
                        format!("{doo} = OpLabel")
                    ]);
                    self.place_structured(sub, body, count);
                    body.extend(sv![format!("OpBranch {end}"), format!("{end} = OpLabel")]);
                }
                Item::Loop(b, sub) => {
                    let (head, top) = (label(count, "l_head"), label(count, "l_body"));
                    let (cont, end) = (label(count, "l_cont"), label(count, "l_end"));
                    let (v, again) = (label(count, "l_pc"), label(count, "l_again"));
                    body.extend(sv![
                        format!("OpBranch {head}"),
                        format!("{head} = OpLabel"),
                        format!("OpLoopMerge {end} {cont} None"),
                        format!("OpBranch {top}"),
                        format!("{top} = OpLabel")
                    ]);
                    self.place_structured(sub, body, count);
                    let k = &self.consts[&(*b as u32)];
                    body.extend(sv![
                        format!("OpBranch {cont}"),
                        format!("{cont} = OpLabel"),
                        format!("{v} = OpLoad %uint %pc"),
                        format!("{again} = OpIEqual %bool {v} {k}"),
                        format!("OpBranchConditional {again} {head} {end}"),
                        format!("{end} = OpLabel")
                    ]);
                }
            }
        }
    }
}

fn digits(s: &str) -> i64 {
    s.chars()
        .filter(char::is_ascii_digit)
        .collect::<String>()
        .parse()
        .unwrap_or(0)
}

pub fn assemble(g: &mut Gen) -> R<String> {
    let vs = g.stage == "vs";
    let cs = g.stage == "cs";
    let ms = g.stage == "ms";
    let gsx = g.stage == "gs";
    let ps = g.stage == "ps";
    if g.bar_rounds {
        return unsupported("not ported: barrier rounds");
    }
    if g.uses_fmt_size
        || !g.uses_store_views.is_empty()
        || !g.uses_int_fetch.is_empty()
        || g.uses_d16_image
    {
        return unsupported("not ported: format tables");
    }
    let model = if vs {
        "Vertex"
    } else if cs {
        "GLCompute"
    } else if ms {
        "MeshEXT"
    } else if gsx {
        "Geometry"
    } else {
        "Fragment"
    };
    let ms_blk = ms && (g.uses_clip || g.uses_cull);
    let ms_params: Vec<i64> = g.ms_params.iter().copied().collect();
    let mut iface: Vec<String> = g.outputs.keys().cloned().collect();
    iface.extend(g.inputs.keys().cloned());
    if vs {
        iface.extend(sv![
            "%vertex_index",
            "%instance_index",
            "%base_vertex",
            "%base_instance"
        ]);
    }
    if cs {
        iface.extend(sv!["%wg_id", "%local_id"]);
    }
    if g.uses_lds {
        iface.push("%lds".into());
    }
    if ms {
        iface.extend(sv![
            "%wg_id",
            "%num_wg",
            "%local_index",
            "%ms_counts",
            if ms_blk { "%ms_out_vtx" } else { "%ms_out_pos" },
            "%ms_prim_idx",
            "%ms_cull"
        ]);
        iface.extend(ms_params.iter().map(|n| format!("%ms_out_param{n}")));
    }
    if gsx {
        let gs = g.gs.as_ref().unwrap();
        iface.extend(gs.ins.iter().map(|&(r, s)| {
            if s == 1 {
                "%gs_in_pos".into()
            } else {
                format!("%gs_in{r}")
            }
        }));
        iface.extend(gs.outs.iter().map(|&(r, s)| {
            if s == 1 {
                "%gs_out_pos".into()
            } else {
                format!("%gs_out{r}")
            }
        }));
    }
    let psb = g.uses_psb;
    let tex = g.uses_tex;
    let sg = g.uses_subgroup;
    if tex {
        iface.extend(sv!["%images", "%samplers", "%desc_map"]);
        for (on, n) in [
            (g.uses_tex_array, "%images_arr"),
            (g.uses_storage, "%simages"),
            (g.uses_tex_1d, "%images_1d"),
            (g.uses_tex_3d, "%images_3d"),
            (g.uses_storage3d, "%simages3d"),
        ] {
            if on {
                iface.push(n.into());
            }
        }
    }
    if sg {
        iface.push("%sg_lane".into());
    }
    if g.writes_depth {
        iface.push("%out_depth".into());
    }
    if vs {
        for (on, n) in [
            (g.uses_clip, "%out_clip"),
            (g.uses_cull, "%out_cull"),
            (g.uses_layer, "%out_layer"),
            (g.uses_viewport, "%out_viewport"),
        ] {
            if on {
                iface.push(n.into());
            }
        }
    }
    iface.extend(g.vertex_inputs.iter().map(|(reg, _)| format!("%vin{reg}")));
    iface.push("%user_data".into());
    let bary = g
        .frag_inputs
        .values()
        .any(|c| matches!(c, FragInput::BaryI | FragInput::BaryJ))
        || !g.per_vertex.is_empty();
    let used: BTreeSet<Option<i64>> = g.inputs.values().copied().collect();
    if used.len() != g.inputs.len() {
        return unsupported(
            "--f16-interp-fallback: a decoded-half location is also read as an attribute",
        );
    }
    let bary_builtin = bary;
    let front = g.frag_inputs.values().any(|c| *c == FragInput::Front);
    if !g.frag_inputs.is_empty() || bary {
        iface.push("%frag_coord".into());
        if front {
            iface.push("%front_facing".into());
        }
        if bary {
            iface.push("%bary".into());
        }
    }
    for i in 0..USER_SGPRS {
        g.cu(i128::from(i));
    }
    let mut caps = sv!["Shader"];
    if psb {
        caps.extend(sv!["Int64", "PhysicalStorageBufferAddresses"]);
    }
    if tex {
        caps.push("RuntimeDescriptorArray".into());
    }
    if sg {
        caps.extend(sv!["GroupNonUniform", "GroupNonUniformShuffle"]);
    }
    for (on, c) in [
        (g.uses_query, "ImageQuery"),
        (g.uses_tex_1d, "Sampled1D"),
        (g.uses_minlod, "MinLod"),
        (g.uses_img_offset, "ImageGatherExtended"),
        (bary_builtin, "FragmentBarycentricKHR"),
    ] {
        if on {
            caps.push(c.into());
        }
    }
    let add_caps = |caps: &mut Vec<String>, list: [&str; 2]| {
        for c in list {
            if !caps.iter().any(|x| x == c) {
                caps.push(c.into());
            }
        }
    };
    if g.uses_vote {
        add_caps(&mut caps, ["GroupNonUniform", "GroupNonUniformVote"]);
    }
    if g.uses_ballot || g.uses_bcast_first {
        add_caps(&mut caps, ["GroupNonUniform", "GroupNonUniformBallot"]);
    }
    if g.uses_wave_bits {
        add_caps(&mut caps, ["GroupNonUniform", "GroupNonUniformArithmetic"]);
    }
    if g.uses_quad {
        add_caps(&mut caps, ["GroupNonUniform", "GroupNonUniformQuad"]);
    }
    for (on, c) in [
        (g.uses_f64, "Float64"),
        (g.uses_fma_khr, "FMAKHR"),
        (!g.uses_clock.is_empty(), "ShaderClockKHR"),
        (
            g.uses_dynamic_sampled_index,
            "SampledImageArrayDynamicIndexing",
        ),
        (
            g.uses_dynamic_storage_index,
            "StorageImageArrayDynamicIndexing",
        ),
        (vs, "DrawParameters"),
        (gsx, "Geometry"),
        (ms, "MeshShadingEXT"),
        (g.uses_clip, "ClipDistance"),
        (g.uses_cull, "CullDistance"),
        (g.uses_layer, "ShaderLayer"),
        (g.uses_viewport, "ShaderViewportIndex"),
    ] {
        if on {
            caps.push(c.into());
        }
    }
    caps.extend(sv!["SignedZeroInfNanPreserve", "DenormPreserve"]);
    let pops = g.uses_pops && ps;
    let mut exts: Vec<String> = Vec::new();
    for (on, e) in [
        (psb, "SPV_KHR_physical_storage_buffer"),
        (tex, "SPV_EXT_descriptor_indexing"),
        (g.uses_fma_khr, "SPV_KHR_fma"),
        (!g.uses_clock.is_empty(), "SPV_KHR_shader_clock"),
        (bary_builtin, "SPV_KHR_fragment_shader_barycentric"),
        (ms, "SPV_EXT_mesh_shader"),
    ] {
        if on {
            exts.push(e.into());
        }
    }
    if pops {
        caps.push("FragmentShaderPixelInterlockEXT".into());
        exts.push("SPV_EXT_fragment_shader_interlock".into());
    }
    let mut hdr: Vec<String> = caps.iter().map(|c| format!("OpCapability {c}")).collect();
    hdr.extend(exts.iter().map(|e| format!("OpExtension \"{e}\"")));
    hdr.push("%glsl = OpExtInstImport \"GLSL.std.450\"".into());
    hdr.push(format!(
        "OpMemoryModel {} GLSL450",
        if psb {
            "PhysicalStorageBuffer64"
        } else {
            "Logical"
        }
    ));
    hdr.push(format!(
        "OpEntryPoint {model} %main \"main\" {}",
        iface.join(" ")
    ));
    if let (true, Some(c)) = (cs, g.cs.as_ref()) {
        hdr.push(format!(
            "OpExecutionMode %main LocalSize {} {} {}",
            c.size.0, c.size.1, c.size.2
        ));
    }
    if gsx {
        let maxv = g.gs.as_ref().unwrap().maxv;
        hdr.extend(sv![
            "OpExecutionMode %main Triangles",
            "OpExecutionMode %main Invocations 1",
            "OpExecutionMode %main OutputTriangleStrip",
            format!("OpExecutionMode %main OutputVertices {maxv}")
        ]);
    }
    if ms {
        let m = g.ms.as_ref().unwrap();
        hdr.extend(sv![
            format!(
                "OpExecutionMode %main LocalSize {} {} {}",
                m.size.0, m.size.1, m.size.2
            ),
            format!("OpExecutionMode %main OutputVertices {}", m.maxv),
            format!("OpExecutionMode %main OutputPrimitivesEXT {}", m.maxp),
            "OpExecutionMode %main OutputTrianglesEXT"
        ]);
    }
    if ps {
        hdr.push("OpExecutionMode %main OriginUpperLeft".into());
        if pops {
            hdr.push("OpExecutionMode %main PixelInterlockOrderedEXT".into());
        }
        if g.writes_depth {
            hdr.push("OpExecutionMode %main DepthReplacing".into());
        }
    }
    hdr.push("OpExecutionMode %main SignedZeroInfNanPreserve 32".into());
    if g.uses_f64 {
        hdr.push("OpExecutionMode %main SignedZeroInfNanPreserve 64".into());
    }
    hdr.push("OpExecutionMode %main DenormPreserve 16".into());

    let mut dec: Vec<String> = Vec::new();
    if vs {
        dec.extend(sv![
            "OpDecorate %vertex_index BuiltIn VertexIndex",
            "OpDecorate %instance_index BuiltIn InstanceIndex",
            "OpDecorate %base_vertex BuiltIn BaseVertex",
            "OpDecorate %base_instance BuiltIn BaseInstance"
        ]);
    }
    if cs {
        dec.extend(sv![
            "OpDecorate %wg_id BuiltIn WorkgroupId",
            "OpDecorate %local_id BuiltIn LocalInvocationId"
        ]);
    }
    if gsx {
        let gs = g.gs.as_ref().unwrap();
        for &(r, s) in &gs.ins {
            dec.push(if s == 1 {
                "OpDecorate %gs_in_pos BuiltIn Position".into()
            } else {
                format!("OpDecorate %gs_in{r} Location {r}")
            });
        }
        for &(r, s) in &gs.outs {
            dec.push(if s == 1 {
                "OpDecorate %gs_out_pos BuiltIn Position".into()
            } else {
                format!("OpDecorate %gs_out{r} Location {r}")
            });
        }
    }
    let (mut ms_clip_member, mut ms_cull_member) = (None, None);
    if ms {
        dec.extend(sv![
            "OpDecorate %wg_id BuiltIn WorkgroupId",
            "OpDecorate %num_wg BuiltIn NumWorkgroups",
            "OpDecorate %local_index BuiltIn LocalInvocationIndex"
        ]);
        if ms_blk {
            dec.extend(sv![
                "OpDecorate %ms_vtx_blk Block",
                "OpMemberDecorate %ms_vtx_blk 0 BuiltIn Position"
            ]);
            let mut mi: i128 = 1;
            if g.uses_clip {
                dec.push(format!(
                    "OpMemberDecorate %ms_vtx_blk {mi} BuiltIn ClipDistance"
                ));
                ms_clip_member = Some(mi);
                mi += 1;
            }
            if g.uses_cull {
                dec.push(format!(
                    "OpMemberDecorate %ms_vtx_blk {mi} BuiltIn CullDistance"
                ));
                ms_cull_member = Some(mi);
            }
        } else {
            dec.push("OpDecorate %ms_out_pos BuiltIn Position".into());
        }
        dec.extend(sv![
            "OpDecorate %ms_prim_idx BuiltIn PrimitiveTriangleIndicesEXT",
            "OpDecorate %ms_cull_blk Block",
            "OpMemberDecorate %ms_cull_blk 0 BuiltIn CullPrimitiveEXT",
            "OpMemberDecorate %ms_cull_blk 0 PerPrimitiveEXT"
        ]);
        dec.extend(
            ms_params
                .iter()
                .map(|n| format!("OpDecorate %ms_out_param{n} Location {n}")),
        );
    }
    if vs {
        for (on, d) in [
            (g.uses_clip, "OpDecorate %out_clip BuiltIn ClipDistance"),
            (g.uses_cull, "OpDecorate %out_cull BuiltIn CullDistance"),
            (g.uses_layer, "OpDecorate %out_layer BuiltIn Layer"),
            (
                g.uses_viewport,
                "OpDecorate %out_viewport BuiltIn ViewportIndex",
            ),
        ] {
            if on {
                dec.push(d.into());
            }
        }
    }
    for (name, tgt) in &g.outputs {
        if name == "%out_pos" {
            dec.push("OpDecorate %out_pos BuiltIn Position".into());
        } else {
            dec.push(format!("OpDecorate {name} Location {}", digits(tgt)));
        }
    }
    for (name, n) in &g.inputs {
        let n = n.expect("input location");
        dec.push(format!("OpDecorate {name} Location {n}"));
        if g.per_vertex.contains(&n) {
            dec.push(format!("OpDecorate {name} PerVertexKHR"));
        } else if !g.interpolated.contains(name) {
            dec.push(format!("OpDecorate {name} Flat"));
        }
    }
    let mut types = sv![
        "%void = OpTypeVoid",
        "%fn = OpTypeFunction %void",
        "%bool = OpTypeBool",
        "%uint = OpTypeInt 32 0",
        "%int = OpTypeInt 32 1",
        "%float = OpTypeFloat 32",
        "%v4float = OpTypeVector %float 4",
        "%v2float = OpTypeVector %float 2",
        "%umul = OpTypeStruct %uint %uint",
        "%smul = OpTypeStruct %int %int",
        "%n256 = OpConstant %uint 256",
        format!(
            "%n_sgprs = OpConstant %uint {}",
            SGPRS + g.parked.len() as i64
        ),
        "%arr_v = OpTypeArray %uint %n256",
        "%arr_s = OpTypeArray %uint %n_sgprs",
        "%null_v = OpConstantNull %arr_v",
        "%null_s = OpConstantNull %arr_s",
        "%_ptr_Function_arr_v = OpTypePointer Function %arr_v",
        "%_ptr_Function_arr_s = OpTypePointer Function %arr_s",
        "%_ptr_Function_uint = OpTypePointer Function %uint",
        "%_ptr_Output_v4 = OpTypePointer Output %v4float",
        "%_ptr_Input_int = OpTypePointer Input %int",
        "%_ptr_Input_v4 = OpTypePointer Input %v4float",
        "%_ptr_Input_float = OpTypePointer Input %float",
        "%f0 = OpConstant %float 0",
        "%f1 = OpConstant %float 1",
        "%true = OpConstantTrue %bool",
        "%false = OpConstantFalse %bool",
        "%_ptr_Function_bool = OpTypePointer Function %bool"
    ];
    if psb {
        types.extend(sv![
            "%ulong = OpTypeInt 64 0",
            "%c64_32 = OpConstant %ulong 32",
            "%long = OpTypeInt 64 1",
            "%rt_uint = OpTypeRuntimeArray %uint",
            "%_ptr_PSB_arr = OpTypePointer PhysicalStorageBuffer %rt_uint",
            "%_ptr_PSB_uint = OpTypePointer PhysicalStorageBuffer %uint"
        ]);
        dec.push("OpDecorate %rt_uint ArrayStride 4".into());
        let mut l: Vec<(&u64, &String)> = g.lconsts.iter().collect();
        l.sort();
        types.extend(
            l.into_iter()
                .map(|(v, name)| format!("{name} = OpConstant %ulong {v}")),
        );
    }
    if tex {
        types.extend(sv![
            "%img2d = OpTypeImage %float 2D 0 0 0 1 Unknown",
            "%smp = OpTypeSampler",
            "%simg2d = OpTypeSampledImage %img2d",
            "%v2int = OpTypeVector %int 2",
            "%rt_img = OpTypeRuntimeArray %img2d",
            "%rt_smp = OpTypeRuntimeArray %smp",
            "%_ptr_UC_rt_img = OpTypePointer UniformConstant %rt_img",
            "%_ptr_UC_rt_smp = OpTypePointer UniformConstant %rt_smp",
            "%_ptr_UC_img = OpTypePointer UniformConstant %img2d",
            "%_ptr_UC_smp = OpTypePointer UniformConstant %smp",
            "%rt_map = OpTypeRuntimeArray %uint",
            "%DescMap = OpTypeStruct %rt_map",
            "%_ptr_SB_DescMap = OpTypePointer StorageBuffer %DescMap",
            "%_ptr_SB_uint = OpTypePointer StorageBuffer %uint"
        ]);
        dec.extend(sv![
            "OpDecorate %images DescriptorSet 0",
            "OpDecorate %images Binding 0",
            "OpDecorate %samplers DescriptorSet 0",
            "OpDecorate %samplers Binding 1",
            "OpDecorate %desc_map DescriptorSet 0",
            "OpDecorate %desc_map Binding 2",
            "OpDecorate %DescMap Block",
            "OpMemberDecorate %DescMap 0 Offset 0",
            "OpDecorate %rt_map ArrayStride 4",
            "OpDecorate %desc_map NonWritable"
        ]);
        types.extend(sv![
            "%v3float = OpTypeVector %float 3",
            "%v3int = OpTypeVector %int 3"
        ]);
        if g.uses_tex_array {
            types.extend(sv![
                "%img2da = OpTypeImage %float 2D 0 1 0 1 Unknown",
                "%simg2da = OpTypeSampledImage %img2da",
                "%rt_imga = OpTypeRuntimeArray %img2da",
                "%_ptr_UC_rt_imga = OpTypePointer UniformConstant %rt_imga",
                "%_ptr_UC_imga = OpTypePointer UniformConstant %img2da"
            ]);
            dec.extend(sv![
                "OpDecorate %images_arr DescriptorSet 0",
                "OpDecorate %images_arr Binding 3"
            ]);
        }
        if g.uses_storage3d {
            types.extend(sv![
                "%simg3d_u = OpTypeImage %uint 3D 0 0 0 2 R32ui",
                "%rt_simg3 = OpTypeRuntimeArray %simg3d_u",
                "%_ptr_UC_rt_simg3 = OpTypePointer UniformConstant %rt_simg3",
                "%_ptr_UC_simg3 = OpTypePointer UniformConstant %simg3d_u"
            ]);
            if !g.uses_storage {
                types.push("%_ptr_Image_uint = OpTypePointer Image %uint".into());
            }
            dec.extend(sv![
                "OpDecorate %simages3d DescriptorSet 0",
                "OpDecorate %simages3d Binding 7"
            ]);
        }
        if g.uses_tex_3d {
            types.extend(sv![
                "%img3d = OpTypeImage %float 3D 0 0 0 1 Unknown",
                "%simg3d = OpTypeSampledImage %img3d",
                "%rt_img3 = OpTypeRuntimeArray %img3d",
                "%_ptr_UC_rt_img3 = OpTypePointer UniformConstant %rt_img3",
                "%_ptr_UC_img3 = OpTypePointer UniformConstant %img3d"
            ]);
            dec.extend(sv![
                "OpDecorate %images_3d DescriptorSet 0",
                "OpDecorate %images_3d Binding 6"
            ]);
        }
        if g.uses_tex_1d {
            types.extend(sv![
                "%img1d = OpTypeImage %float 1D 0 0 0 1 Unknown",
                "%simg1d = OpTypeSampledImage %img1d",
                "%rt_img1 = OpTypeRuntimeArray %img1d",
                "%_ptr_UC_rt_img1 = OpTypePointer UniformConstant %rt_img1",
                "%_ptr_UC_img1 = OpTypePointer UniformConstant %img1d"
            ]);
            dec.extend(sv![
                "OpDecorate %images_1d DescriptorSet 0",
                "OpDecorate %images_1d Binding 5"
            ]);
        }
        if g.uses_storage {
            types.extend(sv![
                "%simg2d_u = OpTypeImage %uint 2D 0 0 0 2 R32ui",
                "%rt_simg = OpTypeRuntimeArray %simg2d_u",
                "%_ptr_UC_rt_simg = OpTypePointer UniformConstant %rt_simg",
                "%_ptr_UC_simg = OpTypePointer UniformConstant %simg2d_u",
                "%_ptr_Image_uint = OpTypePointer Image %uint",
                "%v4uint = OpTypeVector %uint 4"
            ]);
            dec.extend(sv![
                "OpDecorate %simages DescriptorSet 0",
                "OpDecorate %simages Binding 4"
            ]);
        }
    }
    if sg {
        types.push("%_ptr_Input_uint = OpTypePointer Input %uint".into());
        dec.push("OpDecorate %sg_lane BuiltIn SubgroupLocalInvocationId".into());
        if ps {
            dec.push("OpDecorate %sg_lane Flat".into());
        }
        g.consts.entry(3).or_insert_with(|| "%c3".into());
    }
    if vs {
        g.consts.entry(3).or_insert_with(|| "%c3".into());
    }
    if g.uses_clip {
        g.cu(i128::from(g.clip_count));
    }
    if g.uses_cull {
        g.cu(i128::from(g.cull_count));
    }
    if ms_blk {
        g.cu(0);
        if let Some(m) = ms_clip_member {
            g.cu(m);
        }
        if let Some(m) = ms_cull_member {
            g.cu(m);
        }
    }
    g.consts.entry(0).or_insert_with(|| "%c0".into());
    let mut sorted_consts: Vec<(u32, String)> =
        g.consts.iter().map(|(k, v)| (*k, v.clone())).collect();
    sorted_consts.sort();
    types.extend(
        sorted_consts
            .iter()
            .map(|(v, name)| format!("{name} = OpConstant %uint {v}")),
    );
    let written: HashMap<u32, String> = sorted_consts.into_iter().collect();
    if g.desc_fn.is_some() {
        types.push(format!(
            "%fn_desc_lookup = OpTypeFunction %uint {}",
            ["%uint"; 8].join(" ")
        ));
    }
    if !g.tbuffer_norm_fns.is_empty() || g.fmt_enc_fn.is_some() {
        types.push("%fn_tbuffer_norm = OpTypeFunction %uint %uint".into());
    }
    if g.fmt_fn.is_some() || g.fmt_enc_fn.is_some() || g.fmt_load_fn.is_some() {
        types.push("%v4uint_fmt = OpTypeVector %uint 4".into());
    }
    if g.fmt_load_fn.is_some() {
        types.push(format!(
            "%fn_fmt_load = OpTypeFunction %v4uint_fmt {}",
            ["%uint"; 10].join(" ")
        ));
        let c4 = g.cu(4);
        types.push(format!("%fl_arr = OpTypeArray %uint {c4}"));
        types.push("%_ptr_Function_fl_arr = OpTypePointer Function %fl_arr".into());
    }
    if g.fmt_fn.is_some() {
        types.push(format!(
            "%fn_fmt_decode = OpTypeFunction %v4uint_fmt {}",
            ["%uint"; 5].join(" ")
        ));
    }
    if g.fmt_enc_fn.is_some() {
        types.push(format!(
            "%fn_fmt_encode = OpTypeFunction %v4uint_fmt {}",
            ["%uint"; 29].join(" ")
        ));
    }
    // st_types is false here: the format tables are refused above
    if g.uses_ballot {
        types.push("%v4uint_bal = OpTypeVector %uint 4".into());
    }
    if g.uses_bvh && !types.iter().any(|t| t.starts_with("%v3float = ")) {
        types.push("%v3float = OpTypeVector %float 3".into());
    }
    if !g.partial_color_outputs.is_empty() {
        types.push("%initial_mrt = OpConstantNull %v4float".into());
    }
    let mut gvars: Vec<String> = g
        .outputs
        .keys()
        .map(|n| {
            format!(
                "{n} = OpVariable %_ptr_Output_v4 Output{}",
                if g.partial_color_outputs.contains(n) {
                    " %initial_mrt"
                } else {
                    ""
                }
            )
        })
        .collect();
    let tail = ["%uint"; 4];
    types.extend(sv![
        format!("%n_ud = OpConstant %uint {USER_SGPRS}"),
        "%arr_ud = OpTypeArray %uint %n_ud",
        format!("%UserData = OpTypeStruct %arr_ud {}", tail.join(" ")),
        "%_ptr_PC_UserData = OpTypePointer PushConstant %UserData",
        "%_ptr_PC_uint = OpTypePointer PushConstant %uint"
    ]);
    dec.extend(sv![
        "OpDecorate %arr_ud ArrayStride 4",
        "OpDecorate %UserData Block",
        "OpMemberDecorate %UserData 0 Offset 0"
    ]);
    dec.extend((0..tail.len() as i64).map(|k| {
        format!(
            "OpMemberDecorate %UserData {} Offset {}",
            k + 1,
            4 * USER_SGPRS + 4 * k
        )
    }));
    gvars.push("%user_data = OpVariable %_ptr_PC_UserData PushConstant".into());
    if g.uses_fhalf {
        types.push("%fhalf_g = OpConstant %float 0.5".into());
    }
    if g.uses_f64 {
        types.push("%double = OpTypeFloat 64".into());
    }
    if g.uses_f64 || !g.uses_clock.is_empty() {
        types.push("%v2uint_d = OpTypeVector %uint 2".into());
    }
    if g.uses_ballot {
        types.push("%v4uint_bal = OpTypeVector %uint 4".into());
    }
    if gsx {
        let (maxv, nreg) = {
            let gs = g.gs.as_ref().unwrap();
            (gs.maxv, gs.nreg)
        };
        let (c3, cn) = (g.cu(3), g.cu(i128::from(maxv * nreg)));
        types.extend(sv![
            format!("%gs_arr_in = OpTypeArray %v4float {c3}"),
            "%_ptr_Input_gs_arr = OpTypePointer Input %gs_arr_in",
            "%_ptr_Output_v4_gs = OpTypePointer Output %v4float",
            format!("%gs_stage_arr = OpTypeArray %v4float {cn}"),
            "%_ptr_Function_gs_stage = OpTypePointer Function %gs_stage_arr",
            "%_ptr_Function_v4_gs = OpTypePointer Function %v4float",
            "%null_gs_stage = OpConstantNull %gs_stage_arr"
        ]);
        let gs = g.gs.as_ref().unwrap();
        gvars.extend(gs.ins.iter().map(|&(r, s)| {
            format!(
                "{} = OpVariable %_ptr_Input_gs_arr Input",
                if s == 1 {
                    "%gs_in_pos".into()
                } else {
                    format!("%gs_in{r}")
                }
            )
        }));
        gvars.extend(gs.outs.iter().map(|&(r, s)| {
            format!(
                "{} = OpVariable %_ptr_Output_v4_gs Output",
                if s == 1 {
                    "%gs_out_pos".into()
                } else {
                    format!("%gs_out{r}")
                }
            )
        }));
    }
    if ms {
        let (mv, mp) = {
            let m = g.ms.as_ref().unwrap();
            (m.maxv, m.maxp)
        };
        let (maxv, maxp) = (g.cu(i128::from(mv)), g.cu(i128::from(mp)));
        types.extend(sv![
            "%v3uint = OpTypeVector %uint 3",
            "%_ptr_Input_v3u = OpTypePointer Input %v3uint",
            "%_ptr_Input_uint_ms = OpTypePointer Input %uint",
            "%_ptr_WG_uint_ms = OpTypePointer Workgroup %uint",
            format!("%ms_arr_v4 = OpTypeArray %v4float {maxv}"),
            "%_ptr_Out_ms_arr_v4 = OpTypePointer Output %ms_arr_v4",
            "%_ptr_Out_v4_ms = OpTypePointer Output %v4float",
            format!("%ms_arr_idx = OpTypeArray %v3uint {maxp}"),
            "%_ptr_Out_ms_arr_idx = OpTypePointer Output %ms_arr_idx",
            "%_ptr_Out_v3u_ms = OpTypePointer Output %v3uint",
            "%ms_cull_blk = OpTypeStruct %bool",
            format!("%ms_arr_cull = OpTypeArray %ms_cull_blk {maxp}"),
            "%_ptr_Out_ms_arr_cull = OpTypePointer Output %ms_arr_cull",
            "%_ptr_Out_bool_ms = OpTypePointer Output %bool",
            "%_ptr_Function_v4_ms = OpTypePointer Function %v4float",
            "%_ptr_Function_bool_ms = OpTypePointer Function %bool",
            "%null_v4_ms = OpConstantNull %v4float"
        ]);
        if g.uses_clip || g.uses_cull {
            types.extend(sv![
                "%_ptr_Function_float = OpTypePointer Function %float",
                "%_ptr_Out_float_ms = OpTypePointer Output %float"
            ]);
            let mut blk_fields = vec!["%v4float"];
            if g.uses_clip {
                let c = g.cu(i128::from(g.clip_count));
                types.extend(sv![
                    format!("%ms_arr_clip = OpTypeArray %float {c}"),
                    "%_ptr_Fn_ms_clip = OpTypePointer Function %ms_arr_clip",
                    "%null_ms_clip = OpConstantNull %ms_arr_clip"
                ]);
                blk_fields.push("%ms_arr_clip");
            }
            if g.uses_cull {
                let c = g.cu(i128::from(g.cull_count));
                types.extend(sv![
                    format!("%ms_arr_cull_d = OpTypeArray %float {c}"),
                    "%_ptr_Fn_ms_cull_d = OpTypePointer Function %ms_arr_cull_d",
                    "%null_ms_cull_d = OpConstantNull %ms_arr_cull_d"
                ]);
                blk_fields.push("%ms_arr_cull_d");
            }
            types.extend(sv![
                format!("%ms_vtx_blk = OpTypeStruct {}", blk_fields.join(" ")),
                format!("%ms_arr_vtx_blk = OpTypeArray %ms_vtx_blk {maxv}"),
                "%_ptr_Out_ms_arr_vtx_blk = OpTypePointer Output %ms_arr_vtx_blk"
            ]);
        }
        gvars.extend(sv![
            "%wg_id = OpVariable %_ptr_Input_v3u Input",
            "%num_wg = OpVariable %_ptr_Input_v3u Input",
            "%local_index = OpVariable %_ptr_Input_uint_ms Input",
            "%ms_counts = OpVariable %_ptr_WG_uint_ms Workgroup",
            if ms_blk {
                "%ms_out_vtx = OpVariable %_ptr_Out_ms_arr_vtx_blk Output"
            } else {
                "%ms_out_pos = OpVariable %_ptr_Out_ms_arr_v4 Output"
            },
            "%ms_prim_idx = OpVariable %_ptr_Out_ms_arr_idx Output",
            "%ms_cull = OpVariable %_ptr_Out_ms_arr_cull Output"
        ]);
        gvars.extend(
            ms_params
                .iter()
                .map(|n| format!("%ms_out_param{n} = OpVariable %_ptr_Out_ms_arr_v4 Output")),
        );
        if g.uses_lds {
            let c = g.cu(i128::from(g.lds_dwords));
            types.extend(sv![
                format!("%lds_arr = OpTypeArray %uint {c}"),
                "%_ptr_WG_lds = OpTypePointer Workgroup %lds_arr",
                "%_ptr_WG_uint = OpTypePointer Workgroup %uint"
            ]);
            gvars.push("%lds = OpVariable %_ptr_WG_lds Workgroup".into());
        }
    }
    if cs {
        types.extend(sv![
            "%v3uint = OpTypeVector %uint 3",
            "%_ptr_Input_v3u = OpTypePointer Input %v3uint"
        ]);
        gvars.extend(sv![
            "%wg_id = OpVariable %_ptr_Input_v3u Input",
            "%local_id = OpVariable %_ptr_Input_v3u Input"
        ]);
        if g.uses_lds {
            let c = g.cu(i128::from(g.lds_dwords.max(1)));
            types.extend(sv![
                format!("%lds_arr = OpTypeArray %uint {c}"),
                "%_ptr_WG_lds = OpTypePointer Workgroup %lds_arr",
                "%_ptr_WG_uint = OpTypePointer Workgroup %uint"
            ]);
            gvars.push("%lds = OpVariable %_ptr_WG_lds Workgroup".into());
        }
        let lds_b = if g.uses_lds {
            4 * g.lds_dwords.max(g.lds_declared).max(1)
        } else {
            0
        };
        let wg = lds_b + g.x_buf_bytes();
        if wg > MAX_SHARED_BYTES {
            return unsupported(format!(
                "CS workgroup memory {wg} B (LDS {lds_b} B + barrier rounds {} B) over \
                                        maxComputeSharedMemorySize {MAX_SHARED_BYTES} B",
                g.x_buf_bytes()
            ));
        }
    }
    if !g.frag_inputs.is_empty() || bary {
        dec.push("OpDecorate %frag_coord BuiltIn FragCoord".into());
        gvars.push("%frag_coord = OpVariable %_ptr_Input_v4 Input".into());
        if front {
            types.push("%_ptr_Input_bool = OpTypePointer Input %bool".into());
            dec.push("OpDecorate %front_facing BuiltIn FrontFacing".into());
            gvars.push("%front_facing = OpVariable %_ptr_Input_bool Input".into());
        }
        if bary {
            if !tex {
                types.push("%v3float = OpTypeVector %float 3".into());
            }
            types.push("%_ptr_Input_v3f = OpTypePointer Input %v3float".into());
            dec.push("OpDecorate %bary BuiltIn BaryCoordKHR".into());
            gvars.push("%bary = OpVariable %_ptr_Input_v3f Input".into());
        }
    }
    if !g.vertex_inputs.is_empty() {
        types.extend(sv![
            "%v4uint_in = OpTypeVector %uint 4",
            "%v4int_in = OpTypeVector %int 4",
            "%_ptr_Input_v4u = OpTypePointer Input %v4uint_in",
            "%_ptr_Input_v4i = OpTypePointer Input %v4int_in"
        ]);
        dec.extend(
            g.vertex_inputs
                .iter()
                .map(|(reg, _)| format!("OpDecorate %vin{reg} Location {reg}")),
        );
    }
    if g.writes_depth {
        types.push("%_ptr_Output_float = OpTypePointer Output %float".into());
        dec.push("OpDecorate %out_depth BuiltIn FragDepth".into());
        gvars.push("%out_depth = OpVariable %_ptr_Output_float Output".into());
    }
    if vs {
        if g.uses_clip || g.uses_cull {
            types.push("%_ptr_Output_float = OpTypePointer Output %float".into());
        }
        if g.uses_clip {
            let c = g.cu(i128::from(g.clip_count));
            types.extend(sv![
                format!("%arr_clip = OpTypeArray %float {c}"),
                "%_ptr_Out_arr_clip = OpTypePointer Output %arr_clip"
            ]);
            gvars.push("%out_clip = OpVariable %_ptr_Out_arr_clip Output".into());
        }
        if g.uses_cull {
            let c = g.cu(i128::from(g.cull_count));
            types.extend(sv![
                format!("%arr_cull = OpTypeArray %float {c}"),
                "%_ptr_Out_arr_cull = OpTypePointer Output %arr_cull"
            ]);
            gvars.push("%out_cull = OpVariable %_ptr_Out_arr_cull Output".into());
        }
        if g.uses_layer || g.uses_viewport {
            types.push("%_ptr_Output_int = OpTypePointer Output %int".into());
            if g.uses_layer {
                gvars.push("%out_layer = OpVariable %_ptr_Output_int Output".into());
            }
            if g.uses_viewport {
                gvars.push("%out_viewport = OpVariable %_ptr_Output_int Output".into());
            }
        }
    }
    if !g.per_vertex.is_empty() {
        let c = g.cu(3);
        types.extend(sv![
            format!("%arr_pv4 = OpTypeArray %v4float {c}"),
            "%_ptr_Input_pv4 = OpTypePointer Input %arr_pv4"
        ]);
    }
    for (n, k) in &g.inputs {
        let pv = k.is_some_and(|k| g.per_vertex.contains(&k));
        gvars.push(format!(
            "{n} = OpVariable {} Input",
            if pv {
                "%_ptr_Input_pv4"
            } else {
                "%_ptr_Input_v4"
            }
        ));
    }
    if sg {
        gvars.push("%sg_lane = OpVariable %_ptr_Input_uint Input".into());
    }
    if tex {
        gvars.extend(sv![
            "%images = OpVariable %_ptr_UC_rt_img UniformConstant",
            "%samplers = OpVariable %_ptr_UC_rt_smp UniformConstant",
            "%desc_map = OpVariable %_ptr_SB_DescMap StorageBuffer"
        ]);
        for (on, v) in [
            (
                g.uses_tex_array,
                "%images_arr = OpVariable %_ptr_UC_rt_imga UniformConstant",
            ),
            (
                g.uses_storage,
                "%simages = OpVariable %_ptr_UC_rt_simg UniformConstant",
            ),
            (
                g.uses_tex_1d,
                "%images_1d = OpVariable %_ptr_UC_rt_img1 UniformConstant",
            ),
            (
                g.uses_tex_3d,
                "%images_3d = OpVariable %_ptr_UC_rt_img3 UniformConstant",
            ),
            (
                g.uses_storage3d,
                "%simages3d = OpVariable %_ptr_UC_rt_simg3 UniformConstant",
            ),
        ] {
            if on {
                gvars.push(v.into());
            }
        }
    }
    if vs {
        gvars.extend(sv![
            "%vertex_index = OpVariable %_ptr_Input_int Input",
            "%instance_index = OpVariable %_ptr_Input_int Input",
            "%base_vertex = OpVariable %_ptr_Input_int Input",
            "%base_instance = OpVariable %_ptr_Input_int Input"
        ]);
    }
    for (reg, ctype) in &g.vertex_inputs {
        let ptr = match ctype {
            1 => "%_ptr_Input_v4u",
            2 => "%_ptr_Input_v4i",
            _ => "%_ptr_Input_v4",
        };
        gvars.push(format!("%vin{reg} = OpVariable {ptr} Input"));
    }
    let mut fn_ = sv![
        "%main = OpFunction %void None %fn",
        "%entry = OpLabel",
        "%vgpr = OpVariable %_ptr_Function_arr_v Function %null_v",
        "%sgpr = OpVariable %_ptr_Function_arr_s Function %null_s",
        "%vcc = OpVariable %_ptr_Function_uint Function %c0",
        "%m0 = OpVariable %_ptr_Function_uint Function %c0",
        "%vcc_hi = OpVariable %_ptr_Function_uint Function %c0",
        "%scc = OpVariable %_ptr_Function_uint Function %c0"
    ];
    if g.round_mode {
        fn_.push("%mode_r16 = OpVariable %_ptr_Function_uint Function %c0".into());
    }
    fn_.push("%active = OpVariable %_ptr_Function_bool Function %true".into());
    fn_.extend(
        g.eager_vars
            .iter()
            .map(|(var, ptr)| format!("{var} = OpVariable {ptr} Function")),
    );
    if g.vm_latch {
        fn_.extend(sv![
            "%vm_mask = OpVariable %_ptr_Function_bool Function %true",
            "%vm_set = OpVariable %_ptr_Function_bool Function %false"
        ]);
        for t in &g.col_latched {
            fn_.extend(sv![
                format!("%col_mask_{t} = OpVariable %_ptr_Function_bool Function %true"),
                format!("%col_set_{t} = OpVariable %_ptr_Function_bool Function %false")
            ]);
        }
    }
    if g.uses_heap {
        g.consts.entry(1).or_insert_with(|| "%c1".into());
        g.consts.entry(2).or_insert_with(|| "%c2".into());
        let (a, b) = (
            pc_tail_chain("%ud_base_lo_p", 1, g),
            pc_tail_chain("%ud_base_hi_p", 2, g),
        );
        fn_.extend([a, b]);
        fn_.extend(HEAP_BASE_ENTRY.iter().map(|s| s.to_string()));
    }
    if g.uses_codebase {
        let (a, b) = (
            pc_tail_chain("%ud_code_lo_p", 3, g),
            pc_tail_chain("%ud_code_hi_p", 4, g),
        );
        fn_.extend([a, b]);
    }
    for i in 0..USER_SGPRS {
        let c = g.cu(i128::from(i));
        fn_.extend(sv![
            format!("%ud{i}p = OpAccessChain %_ptr_PC_uint %user_data %c0 {c}"),
            format!("%ud{i} = OpLoad %uint %ud{i}p"),
            format!("%ud{i}s = OpAccessChain %_ptr_Function_uint %sgpr {c}"),
            format!("OpStore %ud{i}s %ud{i}")
        ]);
    }
    if vs {
        fn_.extend(sv![
            "%vi = OpLoad %int %vertex_index",
            "%bv = OpLoad %int %base_vertex",
            "%vz = OpISub %int %vi %bv",
            "%viu = OpBitcast %uint %vz",
            "%v0p = OpAccessChain %_ptr_Function_uint %vgpr %c0",
            "OpStore %v0p %viu"
        ]);
        let c3 = g.cu(3);
        fn_.extend(sv![
            "%ii = OpLoad %int %instance_index",
            "%bi = OpLoad %int %base_instance",
            "%iz = OpISub %int %ii %bi",
            "%iiu = OpBitcast %uint %iz",
            format!("%v3p = OpAccessChain %_ptr_Function_uint %vgpr {c3}"),
            "OpStore %v3p %iiu"
        ]);
    }
    if gsx {
        fn_.splice(
            2..2,
            sv![
                "%gs_stage = OpVariable %_ptr_Function_gs_stage Function %null_gs_stage",
                "%gs_emitted = OpVariable %_ptr_Function_uint Function %c0"
            ],
        );
        let (c0, a, c1, b, c3, d) = (
            g.cu(0),
            g.cu(64 << 16),
            g.cu(1),
            g.cu(128),
            g.cu(3),
            g.cu(0x4000),
        );
        fn_.extend(sv![
            format!("%gv0p = OpAccessChain %_ptr_Function_uint %vgpr {c0}"),
            format!("OpStore %gv0p {a}"),
            format!("%gv1p = OpAccessChain %_ptr_Function_uint %vgpr {c1}"),
            format!("OpStore %gv1p {b}"),
            format!("%gs3p = OpAccessChain %_ptr_Function_uint %sgpr {c3}"),
            format!("OpStore %gs3p {d}")
        ]);
    }
    if ms {
        let mut vars = sv![
            "%ms_pos = OpVariable %_ptr_Function_v4_ms Function %null_v4_ms",
            "%ms_prim = OpVariable %_ptr_Function_uint Function %c0",
            "%ms_has_vtx = OpVariable %_ptr_Function_bool_ms Function %false",
            "%ms_has_prim = OpVariable %_ptr_Function_bool_ms Function %false"
        ];
        if g.uses_clip {
            vars.push("%ms_clip = OpVariable %_ptr_Fn_ms_clip Function %null_ms_clip".into());
        }
        if g.uses_cull {
            vars.push(
                "%ms_cull_dist = OpVariable %_ptr_Fn_ms_cull_d Function %null_ms_cull_d".into(),
            );
        }
        vars.extend(ms_params.iter().map(|n| {
            format!("%ms_param{n} = OpVariable %_ptr_Function_v4_ms Function %null_v4_ms")
        }));
        fn_.splice(2..2, vars);
        let threads = g.ms.as_ref().unwrap().threads;
        let (ct, c5, c6, c24, c3) = (
            g.cu(i128::from(threads)),
            g.cu(5),
            g.cu(6),
            g.cu(24),
            g.cu(3),
        );
        fn_.extend(sv![
            "%wgi = OpLoad %v3uint %wg_id",
            "%nwg = OpLoad %v3uint %num_wg",
            "%lidx = OpLoad %uint %local_index",
            "%wgx = OpCompositeExtract %uint %wgi 0",
            "%wgy = OpCompositeExtract %uint %wgi 1",
            "%wgz = OpCompositeExtract %uint %wgi 2",
            "%nwx = OpCompositeExtract %uint %nwg 0",
            "%nwy = OpCompositeExtract %uint %nwg 1",
            "%nxy = OpIMul %uint %nwx %nwy",
            "%wz = OpIMul %uint %wgz %nxy",
            "%wy = OpIMul %uint %wgy %nwx",
            "%wyz = OpIAdd %uint %wy %wz",
            "%wlin = OpIAdd %uint %wgx %wyz",
            format!("%wbase = OpIMul %uint %wlin {ct}"),
            "%v5v = OpIAdd %uint %wbase %lidx",
            format!("%v5p = OpAccessChain %_ptr_Function_uint %vgpr {c5}"),
            "OpStore %v5p %v5v",
            format!("%wave = OpShiftRightLogical %uint %lidx {c6}"),
            format!("%mwi = OpShiftLeftLogical %uint %wave {c24}"),
            format!("%s3p = OpAccessChain %_ptr_Function_uint %sgpr {c3}"),
            "OpStore %s3p %mwi"
        ]);
    }
    if cs {
        fn_.extend(sv![
            "%wgi = OpLoad %v3uint %wg_id",
            "%lci = OpLoad %v3uint %local_id"
        ]);
        let info = g.cs.clone().unwrap();
        for (k, c) in info.tgid.iter().enumerate() {
            let r = g.cu(i128::from(info.user + k as i64));
            fn_.extend(sv![
                format!("%wg{c} = OpCompositeExtract %uint %wgi {c}"),
                format!("%wgp{c} = OpAccessChain %_ptr_Function_uint %sgpr {r}"),
                format!("OpStore %wgp{c} %wg{c}")
            ]);
        }
        for c in 0..=info.tid {
            let r = g.cu(i128::from(c));
            fn_.extend(sv![
                format!("%li{c} = OpCompositeExtract %uint %lci {c}"),
                format!("%lip{c} = OpAccessChain %_ptr_Function_uint %vgpr {r}"),
                format!("OpStore %lip{c} %li{c}")
            ]);
        }
    }
    if !g.frag_inputs.is_empty() {
        fn_.push("%fc = OpLoad %v4float %frag_coord".into());
        if bary {
            fn_.push("%bc = OpLoad %v3float %bary".into());
        }
        let fi: Vec<(i64, FragInput)> =
            g.frag_inputs.iter().map(|(r, c)| (*r, c.clone())).collect();
        for (r, c) in fi {
            let rr = g.cu(i128::from(r));
            match c {
                FragInput::BaryI | FragInput::BaryJ => {
                    let k = if c == FragInput::BaryI { 1 } else { 2 };
                    fn_.extend(sv![
                        format!("%bc{k} = OpCompositeExtract %float %bc {k}"),
                        format!("%bcu{k} = OpBitcast %uint %bc{k}"),
                        format!("%bcp{k} = OpAccessChain %_ptr_Function_uint %vgpr {rr}"),
                        format!("OpStore %bcp{k} %bcu{k}")
                    ]);
                }
                FragInput::Front => {
                    fn_.extend(sv![
                        "%ff = OpLoad %bool %front_facing",
                        "%ffm1 = OpFNegate %float %f1",
                        "%ffv = OpSelect %float %ff %f1 %ffm1",
                        "%ffu = OpBitcast %uint %ffv",
                        format!("%ffp = OpAccessChain %_ptr_Function_uint %vgpr {rr}"),
                        "OpStore %ffp %ffu"
                    ]);
                }
                FragInput::Comp(c) => {
                    fn_.extend(sv![
                        format!("%fc{c} = OpCompositeExtract %float %fc {c}"),
                        format!("%fcu{c} = OpBitcast %uint %fc{c}"),
                        format!("%fcp{c} = OpAccessChain %_ptr_Function_uint %vgpr {rr}"),
                        format!("OpStore %fcp{c} %fcu{c}")
                    ]);
                }
            }
        }
    }
    for (reg, ctype) in g.vertex_inputs.clone() {
        let vt = match ctype {
            1 => "%v4uint_in",
            2 => "%v4int_in",
            _ => "%v4float",
        };
        let st = match ctype {
            1 => "%uint",
            2 => "%int",
            _ => "%float",
        };
        fn_.push(format!("%vinv{reg} = OpLoad {vt} %vin{reg}"));
        for c in 0..4 {
            let vg = g.cu(i128::from(4 + 4 * reg + c));
            fn_.extend(sv![
                format!("%vinc{reg}_{c} = OpCompositeExtract {st} %vinv{reg} {c}"),
                if ctype != 1 {
                    format!("%vinb{reg}_{c} = OpBitcast %uint %vinc{reg}_{c}")
                } else {
                    format!("%vinb{reg}_{c} = OpCopyObject %uint %vinc{reg}_{c}")
                },
                format!("%vinp{reg}_{c} = OpAccessChain %_ptr_Function_uint %vgpr {vg}"),
                format!("OpStore %vinp{reg}_{c} %vinb{reg}_{c}")
            ]);
        }
    }
    let ptrs: Vec<(super::RegKind, i64, String)> = g
        .reg_ptrs
        .iter()
        .map(|((k, r), p)| (*k, *r, p.clone()))
        .collect();
    for (kind, r, p) in ptrs {
        let arr = if kind == super::RegKind::Vgpr {
            "%vgpr"
        } else {
            "%sgpr"
        };
        let c = g.cu(i128::from(r));
        fn_.push(format!("{p} = OpAccessChain %_ptr_Function_uint {arr} {c}"));
    }
    let mut helpers: Vec<String> = Vec::new();
    for f in [&g.desc_fn, &g.fmt_fn, &g.fmt_enc_fn, &g.fmt_load_fn]
        .into_iter()
        .flatten()
    {
        helpers.extend(f.iter().cloned());
    }
    for f in g.tbuffer_norm_fns.values() {
        helpers.extend(f.iter().cloned());
    }
    let (tree, nesting) = if !g.blocks.is_empty() {
        capped_tree(&g.succ)
    } else {
        (None, None)
    };
    if nesting.is_some() {
        g.nesting = nesting;
    }
    g.control_flow = if tree.is_some() {
        "structured"
    } else if !g.blocks.is_empty() {
        "dispatch loop"
    } else {
        "straight line"
    }
    .into();
    let (lines, body): (Vec<String>, Vec<String>) = if let Some(tree) = &tree {
        let mut body = Vec::new();
        let mut count = 0;
        g.place_structured(tree, &mut body, &mut count);
        (
            sv![
                "%pc = OpVariable %_ptr_Function_uint Function %c0",
                "%done = OpVariable %_ptr_Function_bool Function %false"
            ],
            body,
        )
    } else if !g.blocks.is_empty() {
        let n = g.blocks.len();
        let cases: Vec<String> = (0..n).map(|i| format!("{i} %blk{i}")).collect();
        let lines = sv![
            "%pc = OpVariable %_ptr_Function_uint Function %c0",
            "%done = OpVariable %_ptr_Function_bool Function %false",
            "OpBranch %loop_head",
            "%loop_head = OpLabel",
            "OpLoopMerge %loop_exit %loop_cont None",
            "OpBranch %dispatch",
            "%dispatch = OpLabel",
            "%pcv = OpLoad %uint %pc",
            "OpSelectionMerge %sw_merge None",
            format!("OpSwitch %pcv %sw_default {}", cases.join(" "))
        ];
        let mut body = Vec::new();
        for i in 0..n {
            body.push(format!("%blk{i} = OpLabel"));
            body.extend(g.blk(i).iter().cloned());
            body.push("OpBranch %sw_merge".into());
        }
        body.extend(sv![
            "%sw_default = OpLabel",
            "OpStore %done %true",
            "OpBranch %sw_merge",
            "%sw_merge = OpLabel",
            "OpBranch %loop_cont",
            "%loop_cont = OpLabel",
            "%dn = OpLoad %bool %done",
            "OpBranchConditional %dn %loop_exit %loop_head",
            "%loop_exit = OpLabel"
        ]);
        (lines, body)
    } else {
        (Vec::new(), Vec::new())
    };
    if !g.blocks.is_empty() {
        let last_var = fn_
            .iter()
            .rposition(|l| l.contains(" = OpVariable "))
            .unwrap();
        fn_.splice(last_var + 1..last_var + 1, lines[..2].iter().cloned());
        g.body = lines[2..]
            .iter()
            .chain(body.iter())
            .map(|l| {
                if l.starts_with('%') && l.contains(" = OpLabel") {
                    l.clone()
                } else {
                    format!("         {l}")
                }
            })
            .collect();
    }
    if pops {
        fn_.push("OpBeginInvocationInterlockEXT".into());
    }
    let mut out = hdr;
    out.extend(dec);
    out.extend(types);
    out.extend(gvars);
    out.extend(helpers);
    out.extend(fn_);
    let mut end_lock = if pops {
        "         OpEndInvocationInterlockEXT\n".to_string()
    } else {
        String::new()
    };
    if ms {
        let ms_lines = ms_epilogue(g, ms_blk, ms_clip_member, ms_cull_member, &ms_params);
        end_lock = ms_lines
            .iter()
            .map(|l| {
                if l.contains(" = OpLabel") {
                    format!("{l}\n")
                } else {
                    format!("         {l}\n")
                }
            })
            .collect::<String>()
            + &end_lock;
    }
    let tail = if g.uses_active && ps {
        let (mut keep, mut latched) = ("%act_end".to_string(), String::new());
        if g.vm_latch {
            keep = "%vm_keep".into();
            latched = "         %vm_was_set = OpLoad %bool %vm_set\n         %vm_exec = OpLoad %bool %vm_mask\n         \
                       %vm_part = OpSelect %bool %vm_was_set %vm_exec %true\n         \
                       %no_col = OpSelect %bool %vm_was_set %true %act_end\n".into();
            let (mut any_set, mut any_on) = ("%false".to_string(), "%false".to_string());
            for t in &g.col_latched {
                latched += &format!(
                    "         %col_was_set_{t} = OpLoad %bool %col_set_{t}\n\
                                     \x20        %col_exec_{t} = OpLoad %bool %col_mask_{t}\n\
                                     \x20        %col_on_{t} = OpLogicalAnd %bool %col_was_set_{t} %col_exec_{t}\n\
                                     \x20        %col_any_set_{t} = OpLogicalOr %bool {any_set} %col_was_set_{t}\n\
                                     \x20        %col_any_on_{t} = OpLogicalOr %bool {any_on} %col_on_{t}\n"
                );
                any_set = format!("%col_any_set_{t}");
                any_on = format!("%col_any_on_{t}");
            }
            latched += &format!(
                "         %col_part = OpSelect %bool {any_set} {any_on} %no_col\n\
                                 \x20        %vm_keep = OpLogicalAnd %bool %vm_part %col_part\n"
            );
        }
        format!(
            "{end_lock}         %act_end = OpLoad %bool %active\n{latched}         OpSelectionMerge %live None\n\
                 \x20        OpBranchConditional {keep} %live %dead\n%dead = OpLabel\n         OpKill\n\
                 %live = OpLabel\n         OpReturn\n         OpFunctionEnd\n"
        )
    } else {
        format!("{end_lock}         OpReturn\n         OpFunctionEnd\n")
    };
    insert_late_constants(g, &mut out, &written);
    let mut text = out
        .iter()
        .map(|l| {
            if !l.starts_with('%') || !l.contains(" = ") {
                format!("         {l}")
            } else {
                l.clone()
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    text.push('\n');
    text += &g.body.join("\n");
    text.push('\n');
    text += &tail;
    Ok(split_big_switch(no_contraction(dedupe_types(text))))
}

fn ms_epilogue(
    g: &mut Gen,
    ms_blk: bool,
    clip_member: Option<i128>,
    cull_member: Option<i128>,
    params: &[i64],
) -> Vec<String> {
    let (maxv, maxp) = {
        let m = g.ms.as_ref().unwrap();
        (m.maxv, m.maxp)
    };
    let mut l = sv![
        format!("OpControlBarrier %c2 %c2 {}", g.cu(0x108)),
        "%msc = OpLoad %uint %ms_counts",
        format!("%msv0 = OpBitwiseAnd %uint %msc {}", g.cu(0xFFF)),
        format!("%msp1 = OpShiftRightLogical %uint %msc {}", g.cu(12)),
        format!("%msp0 = OpBitwiseAnd %uint %msp1 {}", g.cu(0xFFF)),
        format!(
            "%msv = OpExtInst %uint %glsl UMin %msv0 {}",
            g.cu(i128::from(maxv))
        ),
        format!(
            "%msp = OpExtInst %uint %glsl UMin %msp0 {}",
            g.cu(i128::from(maxp))
        ),
        "OpSetMeshOutputsEXT %msv %msp",
        "%mli = OpLoad %uint %local_index",
        "%mhv = OpLoad %bool %ms_has_vtx",
        "%mvi = OpULessThan %bool %mli %msv",
        "%mwv = OpLogicalAnd %bool %mhv %mvi",
        "OpSelectionMerge %ms_vend None",
        "OpBranchConditional %mwv %ms_vdo %ms_vend",
        "%ms_vdo = OpLabel",
        "%mpv = OpLoad %v4float %ms_pos",
        if ms_blk {
            "%mpp = OpAccessChain %_ptr_Out_v4_ms %ms_out_vtx %mli %c0"
        } else {
            "%mpp = OpAccessChain %_ptr_Out_v4_ms %ms_out_pos %mli"
        },
        "OpStore %mpp %mpv"
    ];
    if g.uses_clip {
        for i in 0..g.clip_count {
            let (ci, cm) = (g.cu(i128::from(i)), g.cu(clip_member.unwrap_or(0)));
            l.extend(sv![
                format!("%mcs{i} = OpAccessChain %_ptr_Function_float %ms_clip {ci}"),
                format!("%mcv{i} = OpLoad %float %mcs{i}"),
                format!("%mcvp{i} = OpAccessChain %_ptr_Out_float_ms %ms_out_vtx %mli {cm} {ci}"),
                format!("OpStore %mcvp{i} %mcv{i}")
            ]);
        }
    }
    if g.uses_cull {
        for i in 0..g.cull_count {
            let (ci, cm) = (g.cu(i128::from(i)), g.cu(cull_member.unwrap_or(0)));
            l.extend(sv![
                format!("%mks{i} = OpAccessChain %_ptr_Function_float %ms_cull_dist {ci}"),
                format!("%mkv{i} = OpLoad %float %mks{i}"),
                format!("%mkvp{i} = OpAccessChain %_ptr_Out_float_ms %ms_out_vtx %mli {cm} {ci}"),
                format!("OpStore %mkvp{i} %mkv{i}")
            ]);
        }
    }
    for n in params {
        l.extend(sv![
            format!("%mq{n} = OpLoad %v4float %ms_param{n}"),
            format!("%mqp{n} = OpAccessChain %_ptr_Out_v4_ms %ms_out_param{n} %mli"),
            format!("OpStore %mqp{n} %mq{n}")
        ]);
    }
    l.extend(sv![
        "OpBranch %ms_vend",
        "%ms_vend = OpLabel",
        "%mhp = OpLoad %bool %ms_has_prim",
        "%mpi = OpULessThan %bool %mli %msp",
        "%mwp = OpLogicalAnd %bool %mhp %mpi",
        "OpSelectionMerge %ms_pend None",
        "OpBranchConditional %mwp %ms_pdo %ms_pend",
        "%ms_pdo = OpLabel",
        "%mpr = OpLoad %uint %ms_prim",
        format!("%mi0 = OpBitwiseAnd %uint %mpr {}", g.cu(0x1FF)),
        format!("%mr1 = OpShiftRightLogical %uint %mpr {}", g.cu(10)),
        format!("%mi1 = OpBitwiseAnd %uint %mr1 {}", g.cu(0x1FF)),
        format!("%mr2 = OpShiftRightLogical %uint %mpr {}", g.cu(20)),
        format!("%mi2 = OpBitwiseAnd %uint %mr2 {}", g.cu(0x1FF)),
        "%mix = OpCompositeConstruct %v3uint %mi0 %mi1 %mi2",
        "%mixp = OpAccessChain %_ptr_Out_v3u_ms %ms_prim_idx %mli",
        "OpStore %mixp %mix",
        format!("%mnb = OpShiftRightLogical %uint %mpr {}", g.cu(31)),
        "%mnull = OpINotEqual %bool %mnb %c0",
        format!(
            "%mcp = OpAccessChain %_ptr_Out_bool_ms %ms_cull %mli {}",
            g.cu(0)
        ),
        "OpSelectionMerge %ms_cend None",
        "OpBranchConditional %mnull %ms_cull1 %ms_cull0",
        "%ms_cull1 = OpLabel",
        "OpStore %mcp %true",
        "OpBranch %ms_cend",
        "%ms_cull0 = OpLabel",
        "OpStore %mcp %false",
        "OpBranch %ms_cend",
        "%ms_cend = OpLabel",
        "OpBranch %ms_pend",
        "%ms_pend = OpLabel"
    ]);
    l
}

/// `insert_late_constants`: the uint constants asked for after the constant dump, right after the last written one.
fn insert_late_constants(g: &Gen, out: &mut Vec<String>, written: &HashMap<u32, String>) {
    let mut late: Vec<u32> = g
        .consts
        .keys()
        .copied()
        .filter(|v| !written.contains_key(v))
        .collect();
    if late.is_empty() {
        return;
    }
    late.sort();
    let last = *written.keys().max().unwrap();
    let line = format!("{} = OpConstant %uint {last}", written[&last]);
    let at = out.iter().position(|l| *l == line).unwrap() + 1;
    out.splice(
        at..at,
        late.iter()
            .map(|v| format!("{} = OpConstant %uint {v}", g.consts[v])),
    );
}

static TYPE_DECL: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"^\s*(%\w+) = (OpTypeVector|OpTypePointer) (.*)$").unwrap());
static ID_REF: LazyLock<Regex> = LazyLock::new(|| Regex::new(r"%\w+").unwrap());

/// `dedupe_types`: keep the first declaration of each OpTypeVector / OpTypePointer, rename the others.
pub fn dedupe_types(text: String) -> String {
    let mut alias: indexmap::IndexMap<String, String> = indexmap::IndexMap::new();
    let mut seen: HashMap<(String, String), String> = HashMap::new();
    let lines: Vec<&str> = text.split('\n').collect();
    let mut out: Vec<&str> = Vec::with_capacity(lines.len());
    for (i, line) in lines.iter().enumerate() {
        if line.contains(" = OpFunction ") {
            out.extend(&lines[i..]);
            break;
        }
        if let Some(m) = TYPE_DECL.captures(line) {
            let (name, opc, rest) = (&m[1], &m[2], &m[3]);
            let rest = ID_REF
                .replace_all(rest, |t: &regex::Captures| {
                    alias
                        .get(&t[0])
                        .cloned()
                        .unwrap_or_else(|| t[0].to_string())
                })
                .into_owned();
            let key = (opc.to_string(), rest);
            if let Some(first) = seen.get(&key) {
                alias.insert(name.to_string(), first.clone());
                continue;
            }
            seen.insert(key, name.to_string());
        }
        out.push(line);
    }
    if alias.is_empty() {
        return text;
    }
    let mut keys: Vec<&String> = alias.keys().collect();
    keys.sort_by_key(|k| std::cmp::Reverse(k.len()));
    let alt = keys
        .iter()
        .map(|k| regex::escape(k))
        .collect::<Vec<_>>()
        .join("|");
    let pattern = Regex::new(&format!(r"(?:{alt})\b")).unwrap();
    pattern
        .replace_all(&out.join("\n"), |m: &regex::Captures| alias[&m[0]].clone())
        .into_owned()
}

static FLOAT_ARITH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^\s*(%\w+) = Op(?:FMul|FAdd|FSub|FDiv|FNegate|FRem|FMod) ").unwrap()
});

/// `no_contraction`: NoContraction on every float arithmetic result.
pub fn no_contraction(text: String) -> String {
    let ids: Vec<&str> = FLOAT_ARITH
        .captures_iter(&text)
        .map(|c| c.get(1).unwrap().as_str())
        .collect();
    let Some(at) = text.find("\n%void = OpTypeVoid") else {
        return text;
    };
    if ids.is_empty() {
        return text;
    }
    let decos: String = ids
        .iter()
        .map(|i| format!("\n         OpDecorate {i} NoContraction"))
        .collect();
    format!("{}{decos}{}", &text[..at], &text[at..])
}

static BIG_SWITCH: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r"(?m)^(\s*)OpSwitch %pcv %sw_default ((?:\d+ %\w+ ?)+)$").unwrap()
});
static FIRST_UINT: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"(?m)^\s*%\w+ = OpConstant %uint \d+$").unwrap());

/// `split_big_switch`: a dispatch switch past SPIR-V's limits as two levels.
pub fn split_big_switch(text: String) -> String {
    let Some(m) = BIG_SWITCH.captures(&text) else {
        return text;
    };
    let pairs: Vec<&str> = m[2].split_whitespace().collect();
    let cases: Vec<(usize, &str)> = pairs
        .chunks(2)
        .map(|p| (p[0].parse().unwrap(), p[1]))
        .collect();
    if cases.len() <= 16383 && 3 + 2 * cases.len() <= 65535 {
        return text;
    }
    let ind = m[1].to_string();
    let (start, end) = (m.get(0).unwrap().start(), m.get(0).unwrap().end());
    let chunk_of: HashMap<&str, usize> =
        cases.iter().map(|&(v, l)| (l, v / SWITCH_CHUNK)).collect();
    let chunks: Vec<usize> = chunk_of
        .values()
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let outer = format!(
        "{ind}OpSwitch %pcc %sw_default {}",
        chunks
            .iter()
            .map(|k| format!("{k} %swc{k}"))
            .collect::<Vec<_>>()
            .join(" ")
    );
    let mut heads = Vec::new();
    for &k in &chunks {
        let inner = cases
            .iter()
            .filter(|(_, l)| chunk_of[l] == k)
            .map(|(v, l)| format!("{v} {l}"))
            .collect::<Vec<_>>()
            .join(" ");
        heads.extend([
            format!("%swc{k} = OpLabel"),
            format!("{ind}OpSelectionMerge %swm{k} None"),
            format!("{ind}OpSwitch %pcv %swm{k} {inner}"),
        ]);
    }
    let mut pre = text[..start].to_string();
    let sel = pre.rfind("OpSelectionMerge %sw_merge None").unwrap();
    let sel = pre[..sel].rfind('\n').map_or(0, |p| p + 1);
    pre.insert_str(sel, &format!("{ind}%pcc = OpUDiv %uint %pcv %c_swchunk\n"));
    let mut lines: Vec<String> = pre.split('\n').map(str::to_string).collect();
    lines.push(outer);
    lines.extend(heads);
    lines.extend(text[end..].split('\n').skip(1).map(str::to_string));
    let mut out: Vec<String> = Vec::new();
    let mut cur: Option<usize> = None;
    for mut line in lines {
        let st = line.trim();
        if st.ends_with("= OpLabel") {
            let lbl = st.split(" = ").next().unwrap();
            if let Some(&k) = chunk_of.get(lbl) {
                cur = Some(k);
            } else if lbl == "%sw_default" || lbl == "%sw_merge" || lbl.starts_with("%swc") {
                cur = None;
            }
        }
        if st == "%sw_default = OpLabel" {
            out.extend(
                chunks
                    .iter()
                    .map(|k| format!("%swm{k} = OpLabel\n{ind}OpBranch %sw_merge")),
            );
        }
        if let Some(k) = cur {
            if line.trim() == "OpBranch %sw_merge" {
                line = line.replace("OpBranch %sw_merge", &format!("OpBranch %swm{k}"));
            }
        }
        out.push(line);
    }
    let text = out.join("\n");
    let first = FIRST_UINT.find(&text).unwrap().start();
    format!(
        "{}%c_swchunk = OpConstant %uint {SWITCH_CHUNK}\n{}",
        &text[..first],
        &text[first..]
    )
}
