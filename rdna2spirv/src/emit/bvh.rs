use victory_shader::gfx10::{Fields, Operand};
use victory_shader::ir::{Inst, Reg};
use victory_shader::structure::Bool;

use super::compute::Lower;
use crate::spirv::builder::Id;
use crate::spirv::enums::{Glsl, Op};

type R<T = ()> = Result<T, ()>;

/// image_bvh(64)_intersect_ray: one BVH traversal step over AMD's node format, emulated over buffer reads after
/// Mesa RADV's software path (tools/rdna2spirv.py image_bvh). Node id = byte address >> 3, the type in bits [2:0]: 0-3
/// triangle, 4 box16, 5 box32; address = descriptor base (bits [39:0], 256-byte units) + ((node & ~7) << 3). Box
/// nodes give the four child ids (a miss 0xffffffff), sorted by entry distance under box_sort_enable (bit 63);
/// triangle nodes the words measured on RDNA2: k = |d[kz]|^3, a hit k*(T, det, b_i, b_j), a miss (copysign(inf,
/// k*det), k*det, k*b_i, k*b_j); a NaN in the ray or an infinite origin (inf, 1, 0, 0); other nodes 0xffffffff
pub fn lower(l: &mut Lower, inst: &Inst, name: &str, guard: Option<Bool>) -> R {
    let Fields::Image {
        data,
        ref addr,
        rsrc,
        a16,
        ..
    } = inst.fields
    else {
        return Err(());
    };
    if a16 {
        return Err(());
    }
    let is64 = name.starts_with("image_bvh64");
    let Operand::Vector { reg: d, .. } = data else {
        return Err(());
    };
    let mut regs = Vec::new();
    for a in addr {
        match *a {
            Operand::Vector { reg, dwords } => regs.extend((0..dwords).map(|k| reg + k)),
            _ => return Err(()),
        }
    }
    if regs.len() < if is64 { 12 } else { 11 } {
        return Err(());
    }
    let desc: Vec<Id> = (0..4).map(|k| l.word(&rsrc, k)).collect::<R<_>>()?;
    if super::bvh_native() {
        return native(l, is64, &desc, &regs, d, guard);
    }
    let wide = l.t.ulong;
    let u64of = |l: &mut Lower, lo: Id, hi: Id| {
        let lo = l.op(Op::UConvert, wide, &[lo]);
        let hi = l.op(Op::UConvert, wide, &[hi]);
        let k32 = l.ul(32);
        let hi = l.op(Op::ShiftLeftLogical, wide, &[hi, k32]);
        l.op(Op::BitwiseOr, wide, &[hi, lo])
    };
    let kff = l.u(0xFF);
    let bhi = l.uop(Op::BitwiseAnd, &[desc[1], kff]);
    let base = u64of(l, desc[0], bhi);
    let k8 = l.ul(8);
    let base = l.op(Op::ShiftLeftLogical, wide, &[base, k8]);
    let k31 = l.u(31);
    let sortb = l.uop(Op::ShiftRightLogical, &[desc[1], k31]);
    let sort = l.ne0(sortb);
    let (node, rest) = if is64 {
        let (lo, hi) = (l.get(Reg::V(regs[0])), l.get(Reg::V(regs[1])));
        (u64of(l, lo, hi), &regs[2..])
    } else {
        let lo = l.get(Reg::V(regs[0]));
        (l.op(Op::UConvert, wide, &[lo]), &regs[1..])
    };
    let nlo = l.uop(Op::UConvert, &[node]);
    let k7 = l.u(7);
    let ntype = l.uop(Op::BitwiseAnd, &[nlo, k7]);
    let km = l.ul(!7u64);
    let nm = l.op(Op::BitwiseAnd, wide, &[node, km]);
    let k3l = l.ul(3);
    let off = l.op(Op::ShiftLeftLogical, wide, &[nm, k3l]);
    let at = l.op(Op::IAdd, wide, &[base, off]);
    let f = |l: &mut Lower, r: u8| {
        let x = l.get(Reg::V(r));
        l.tof(x)
    };
    let tmax = f(l, rest[0]);
    let org: Vec<Id> = rest[1..4].iter().map(|&r| f(l, r)).collect();
    let dir: Vec<Id> = rest[4..7].iter().map(|&r| f(l, r)).collect();
    let inv: Vec<Id> = rest[7..10].iter().map(|&r| f(l, r)).collect();
    let outs = [d, d + 1, d + 2, d + 3];
    let go = l.guard_id(guard);
    let k4 = l.u(4);
    let is_tri = l.bop(Op::ULessThan, &[ntype, k4]);
    let is_b16 = l.bop(Op::IEqual, &[ntype, k4]);
    let k5 = l.u(5);
    let is_b32 = l.bop(Op::IEqual, &[ntype, k5]);
    let is_box = l.bop(Op::LogicalOr, &[is_b16, is_b32]);
    let other = {
        let t = l.bop(Op::LogicalOr, &[is_tri, is_box]);
        l.bop(Op::LogicalNot, &[t])
    };
    let c = l.bop(Op::LogicalAnd, &[go, is_tri]);
    let merge = l.begin_if(c);
    let arr = l.psb_words(at);
    let w = triangle(l, arr, ntype, tmax, &org, &dir, &inv);
    for (k, &x) in w.iter().enumerate() {
        l.set(Reg::V(outs[k]), x);
    }
    l.end_if(merge);
    let c = l.bop(Op::LogicalAnd, &[go, is_box]);
    let merge = l.begin_if(c);
    let arr = l.psb_words(at);
    let w = boxes(l, arr, is_b16, sort, tmax, &org, &inv);
    for (k, &x) in w.iter().enumerate() {
        l.set(Reg::V(outs[k]), x);
    }
    l.end_if(merge);
    // instance and AABB nodes are the shader's
    let c = l.bop(Op::LogicalAnd, &[go, other]);
    let merge = l.begin_if(c);
    let m1 = l.u(u32::MAX);
    for &r in &outs {
        l.set(Reg::V(r), m1);
    }
    l.end_if(merge);
    Ok(())
}

/// The extended instruction set a patched RADV maps onto nir_bvh64_intersect_ray_amd (patches/mesa/README.md)
pub const BOOTYTRAP_SET: &str = "Bootytrap.AMD";
/// Opcode 1: uvec4 BvhIntersectRay(uvec4 descriptor, uvec2 node, float extent, vec3 origin, vec3 dir, vec3 inv_dir)
pub const BVH_INTERSECT_RAY: u32 = 1;
/// Opcode 2: uint ImageDescriptor(uvec4 T# words 0-3, uvec4 words 4-7), an index whose image array element has this descriptor
pub const IMAGE_DESCRIPTOR: u32 = 2;
/// Opcode 3: uint SamplerDescriptor(uvec4 S#), the same for a sampler array
pub const SAMPLER_DESCRIPTOR: u32 = 3;
/// Opcodes 4-7: BufferLoad, BufferLoadFormat, TypedBufferLoad (a GFX10 buffer format), BufferStore (buffer.rs native_*)
pub const BUFFER_LOAD: u32 = 4;
pub const BUFFER_LOAD_FORMAT: u32 = 5;
pub const TYPED_BUFFER_LOAD: u32 = 6;
pub const BUFFER_STORE: u32 = 7;
/// Opcode 8: uintN SBufferLoad(uvec4 V#, uint byte offset), s_buffer_load through the scalar cache
pub const S_BUFFER_LOAD: u32 = 8;
/// BufferStoreFormat(data, V#, voffset, soffset, vindex, const base, const access, const channels): buffer_store_format_*
/// (access bit 1: d16, the data as dwords of two 16-bit values) (patches/mesa/bootytrap-format-buffers.patch)
pub const BUFFER_STORE_FORMAT: u32 = 10;
/// BufferLoadFormatD16(V#, voffset, soffset, vindex, const base, const access, const channels): buffer_load_format_d16_*
/// as dwords of two 16-bit values, an odd last one in the low half
pub const BUFFER_LOAD_FORMAT_D16: u32 = 11;
/// MulLegacy(float a, float b): v_mul_legacy_f32 as NIR fmulz (patches/mesa/bootytrap-mul-legacy.patch)
pub const MUL_LEGACY: u32 = 12;

// The console's own operands, unchanged: the hardware instruction reads the same descriptor and node pointer
fn native(l: &mut Lower, is64: bool, desc: &[Id], regs: &[u8], d: u8, guard: Option<Bool>) -> R {
    let (uint, float) = (l.t.uint, l.t.float);
    let v4u = l.m.vector(uint, 4);
    let v2u = l.m.vector(uint, 2);
    let v3f = l.m.vector(float, 3);
    // The node's console address (descriptor base in 256-byte units + (node & ~7) << 3) moved by the heap base, as
    // every other memory access is (buffer.rs psb_words), then encoded again as base = address >> 8 and node = the
    // low byte >> 3 with the node type: the hardware reads the device address, never the console's (rt4: a GPU page
    // fault at the console VA of the TLAS on the first traversal). Child pointers come back in console terms and are
    // moved again on the next call.
    let wide = l.t.ulong;
    let lo = l.get(Reg::V(regs[0]));
    let hi = if is64 { l.get(Reg::V(regs[1])) } else { l.u(0) };
    let to64 = |l: &mut Lower, lo: Id, hi: Id| {
        let lo = l.op(Op::UConvert, wide, &[lo]);
        let hi = l.op(Op::UConvert, wide, &[hi]);
        let k32 = l.ul(32);
        let hi = l.op(Op::ShiftLeftLogical, wide, &[hi, k32]);
        l.op(Op::BitwiseOr, wide, &[hi, lo])
    };
    let kff = l.u(0xFF);
    let bhi = l.uop(Op::BitwiseAnd, &[desc[1], kff]);
    let base = to64(l, desc[0], bhi);
    let k8l = l.ul(8);
    let base = l.op(Op::ShiftLeftLogical, wide, &[base, k8l]);
    let node64 = to64(l, lo, hi);
    let not7 = l.ul(!7u64);
    let naddr = l.op(Op::BitwiseAnd, wide, &[node64, not7]);
    let k3l = l.ul(3);
    let naddr = l.op(Op::ShiftLeftLogical, wide, &[naddr, k3l]);
    let console = l.op(Op::IAdd, wide, &[base, naddr]);
    let (console, _) = l.addr_guard(console, 3);
    let hb = l.heap_base();
    let dev = l.op(Op::IAdd, wide, &[console, hb]);
    let nb = l.op(Op::ShiftRightLogical, wide, &[dev, k8l]);
    let nb_lo = l.uop(Op::UConvert, &[nb]);
    let k32l = l.ul(32);
    let nb_hi = l.op(Op::ShiftRightLogical, wide, &[nb, k32l]);
    let nb_hi = l.uop(Op::UConvert, &[nb_hi]);
    let nb_hi = l.uop(Op::BitwiseAnd, &[nb_hi, kff]);
    let not_ff = l.u(!0xFFu32);
    let d1 = l.uop(Op::BitwiseAnd, &[desc[1], not_ff]);
    let d1 = l.uop(Op::BitwiseOr, &[d1, nb_hi]);
    // Descriptor bit 123 ("big pages": every page under the BVH is 64 KiB or less, GDK rt-hardware-design.md) is set by
    // the console's driver for every BVH; RADV never sets it, and the window's memory makes no such promise
    let not_big = l.u(!(1u32 << 27));
    let d3 = l.uop(Op::BitwiseAnd, &[desc[3], not_big]);
    let k7 = l.u(7);
    let ty = l.uop(Op::BitwiseAnd, &[lo, k7]);
    let (desc4, node) = if is64 {
        // the 64-bit form as RADV and XDXR's own BvhIntersectRay use it: descriptor base 0, the node the whole device
        // address in 8-byte units (45 bits: a 48-bit address) with its type
        let kb = l.u(!0xFFu32);
        let d1z = l.uop(Op::BitwiseAnd, &[d1, kb]);
        let z = l.u(0);
        let desc4 = l.op(Op::CompositeConstruct, v4u, &[z, d1z, desc[2], d3]);
        let k3l = l.ul(3);
        let n = l.op(Op::ShiftRightLogical, wide, &[dev, k3l]);
        let m45 = l.ul((1u64 << 45) - 1);
        let n = l.op(Op::BitwiseAnd, wide, &[n, m45]);
        let not7 = l.ul(!7u64);
        let n = l.op(Op::BitwiseAnd, wide, &[n, not7]);
        let ty64 = l.op(Op::UConvert, wide, &[ty]);
        let n = l.op(Op::BitwiseOr, wide, &[n, ty64]);
        let nlo = l.uop(Op::UConvert, &[n]);
        let k32 = l.ul(32);
        let nhi = l.op(Op::ShiftRightLogical, wide, &[n, k32]);
        let nhi = l.uop(Op::UConvert, &[nhi]);
        (desc4, l.op(Op::CompositeConstruct, v2u, &[nlo, nhi]))
    } else {
        let desc4 = l.op(Op::CompositeConstruct, v4u, &[nb_lo, d1, desc[2], d3]);
        let dlo = l.uop(Op::UConvert, &[dev]);
        let kf8 = l.u(0xF8);
        let low = l.uop(Op::BitwiseAnd, &[dlo, kf8]);
        let k3 = l.u(3);
        let low = l.uop(Op::ShiftRightLogical, &[low, k3]);
        let nlo = l.uop(Op::BitwiseOr, &[low, ty]);
        let z = l.u(0);
        (desc4, l.op(Op::CompositeConstruct, v2u, &[nlo, z]))
    };
    let rest = &regs[if is64 { 2 } else { 1 }..];
    let f = |l: &mut Lower, r: u8| {
        let x = l.get(Reg::V(r));
        l.tof(x)
    };
    let tmax = f(l, rest[0]);
    let vec3 = |l: &mut Lower, at: usize| {
        let c: Vec<Id> = rest[at..at + 3].iter().map(|&r| f(l, r)).collect();
        l.op(Op::CompositeConstruct, v3f, &c)
    };
    let org = vec3(l, 1);
    let dir = vec3(l, 4);
    let inv = vec3(l, 7);
    let go = l.guard_id(guard);
    // Node types 6 and 7 are reserved (GDK rt-hardware-design.md). XDXR's traversal issues the instruction on an
    // instance node anyway and ignores the result (XDXRStandaloneTraverseShortStack.hlsli BvhIntersectRay, then the
    // instance record's own load); the console's hardware takes that, RADV never sends one, so those lanes get the
    // triangle-miss result without the hardware test
    let k6 = l.u(6);
    let k4 = l.u(4);
    let k5 = l.u(5);
    let is_b16 = l.bop(Op::IEqual, &[ty, k4]);
    let is_b32 = l.bop(Op::IEqual, &[ty, k5]);
    let is_box = l.bop(Op::LogicalOr, &[is_b16, is_b32]);
    // DEBUG (RDNA2SPIRV_BVH_FORCE, translation time): bisect the RT crash by the test's result. miss: no hardware test,
    // every node a miss; trimiss: box nodes tested, triangles a miss
    let tested = match std::env::var("RDNA2SPIRV_BVH_FORCE").as_deref() {
        Ok("miss") => l.m.constant_bool(false),
        Ok("trimiss") => is_box,
        _ => l.bop(Op::ULessThan, &[ty, k6]),
    };
    let go_hw = l.bop(Op::LogicalAnd, &[go, tested]);
    let merge = l.begin_if(go_hw);
    let set = l.bootytrap_set();
    let r = l.op(
        Op::ExtInst,
        v4u,
        &[set, BVH_INTERSECT_RAY, desc4, node, tmax, org, dir, inv],
    );
    for k in 0..4u32 {
        let x = l.op(Op::CompositeExtract, uint, &[r, k]);
        l.set(Reg::V(d + k as u8), x);
    }
    l.end_if(merge);
    let reserved = l.bop(Op::LogicalNot, &[tested]);
    let go_res = l.bop(Op::LogicalAnd, &[go, reserved]);
    let merge = l.begin_if(go_res);
    // a box node that is not tested has no child hit (0xffffffff each), anything else the triangle miss
    for (k, bits) in [f32::INFINITY.to_bits(), 1f32.to_bits(), 0, 0].into_iter().enumerate() {
        let tri = l.u(bits);
        let none = l.u(u32::MAX);
        let x = l.select_u(is_box, none, tri);
        l.set(Reg::V(d + k as u8), x);
    }
    l.end_if(merge);
    Ok(())
}

fn ldw(l: &mut Lower, arr: Id, i: Id) -> Id {
    let p = l.psb_word(arr, i);
    l.load_word(p)
}

fn sel(l: &mut Lower, c: Id, a: Id, b: Id) -> Id {
    l.op(Op::Select, l.t.float, &[c, a, b])
}

// element i (0..2) of three scalars
fn pick3(l: &mut Lower, v: &[Id], i: Id, ty: Id) -> Id {
    let (k0, k1) = (l.u(0), l.u(1));
    let e0 = l.bop(Op::IEqual, &[i, k0]);
    let e1 = l.bop(Op::IEqual, &[i, k1]);
    let t = l.op(Op::Select, ty, &[e1, v[1], v[2]]);
    l.op(Op::Select, ty, &[e0, v[0], t])
}

#[allow(clippy::too_many_arguments)]
fn triangle(
    l: &mut Lower,
    arr: Id,
    ntype: Id,
    tmax: Id,
    org: &[Id],
    dir: &[Id],
    inv: &[Id],
) -> [Id; 4] {
    let float = l.t.float;
    let (zero, one, neg1) = (l.fk(0.0), l.fk(1.0), l.fk(-1.0));
    // the vertex slots of the node type (12 bytes each; slot 4 the metadata words 12..14): TRI0 (0,1,2), TRI1
    // (1,3,2), TRI2 (2,3,4), TRI3 (2,4,0); AMD GPURT CalcTriangleCompressionVertexIndices
    let k2 = l.u(2);
    let nsh = l.uop(Op::ShiftLeftLogical, &[ntype, k2]);
    let mut v = Vec::new();
    for table in [0x2210u32, 0x4331, 0x0422] {
        let (kt, k4, k3) = (l.u(table), l.u(4), l.u(3));
        let slot = l.uop(Op::BitFieldUExtract, &[kt, nsh, k4]);
        let w0 = l.uop(Op::IMul, &[slot, k3]);
        let mut row = Vec::new();
        for c in 0..3u32 {
            let kc = l.u(c);
            let wc = l.uop(Op::IAdd, &[w0, kc]);
            let x = ldw(l, arr, wc);
            row.push(l.tof(x));
        }
        v.push(row);
    }
    let ad: Vec<Id> = dir
        .iter()
        .map(|&x| l.ext(float, Glsl::FAbs, &[x]))
        .collect();
    let c01 = l.bop(Op::FOrdGreaterThanEqual, &[ad[0], ad[1]]);
    let c02 = l.bop(Op::FOrdGreaterThanEqual, &[ad[0], ad[2]]);
    let c12 = l.bop(Op::FOrdGreaterThanEqual, &[ad[1], ad[2]]);
    // kz << 4 | ky << 2 | kx: x dominant (0, 2, 1), y (1, 0, 2), else z (2, 1, 0)
    let (kx_, ky_, kz_) = (l.u(2 << 2 | 1), l.u(1 << 4 | 2), l.u(2 << 4 | 1 << 2));
    let k_a = l.select_u(c02, kx_, kz_);
    let k_b = l.select_u(c12, ky_, kz_);
    let pk = l.select_u(c01, k_a, k_b);
    let (k3, k2b, k4) = (l.u(3), l.u(2), l.u(4));
    let kx0 = l.uop(Op::BitwiseAnd, &[pk, k3]);
    let ky0 = l.uop(Op::BitFieldUExtract, &[pk, k2b, k2b]);
    let kz = l.uop(Op::ShiftRightLogical, &[pk, k4]);
    let dkz = pick3(l, dir, kz, float);
    let neg = l.bop(Op::FOrdLessThan, &[dkz, zero]);
    let kx = l.select_u(neg, ky0, kx0);
    let ky = l.select_u(neg, kx0, ky0);
    // the watertight test's T, det and edge functions scaled by k = |d[kz]|^3, without a division: the shear times
    // |d[kz]| (A'' = A[kx] |d[kz]| - sign(d[kz]) d[kx] A[kz]); the inverse direction is not used (measured, RDNA2)
    let adz = l.ext(float, Glsl::FAbs, &[dkz]);
    let sgz = sel(l, neg, neg1, one);
    let dkx = pick3(l, dir, kx, float);
    let dky = pick3(l, dir, ky, float);
    let sx = l.fop(Op::FMul, &[sgz, dkx]);
    let sy = l.fop(Op::FMul, &[sgz, dky]);
    let mut sh = Vec::new();
    for vert in &v {
        let rel: Vec<Id> = (0..3)
            .map(|c| l.fop(Op::FSub, &[vert[c], org[c]]))
            .collect();
        let zk = pick3(l, &rel, kz, float);
        let xk = pick3(l, &rel, kx, float);
        let yk = pick3(l, &rel, ky, float);
        let a = l.fop(Op::FMul, &[xk, adz]);
        let b = l.fop(Op::FMul, &[sx, zk]);
        let x = l.fop(Op::FSub, &[a, b]);
        let a = l.fop(Op::FMul, &[yk, adz]);
        let b = l.fop(Op::FMul, &[sy, zk]);
        let y = l.fop(Op::FSub, &[a, b]);
        sh.push((x, y, zk));
    }
    let ((ax, ay, az), (bx, by, bz), (cx, cy, cz)) = (sh[0], sh[1], sh[2]);
    let cross = |l: &mut Lower, p: Id, q: Id, r: Id, s: Id| {
        let a = l.fop(Op::FMul, &[p, q]);
        let b = l.fop(Op::FMul, &[r, s]);
        l.fop(Op::FSub, &[a, b])
    };
    let uu = cross(l, cx, by, cy, bx);
    let vv = cross(l, ax, cy, ay, cx);
    let ww = cross(l, bx, ay, by, ax);
    let s = l.fop(Op::FAdd, &[vv, ww]);
    let det = l.fop(Op::FAdd, &[uu, s]);
    let t1 = l.fop(Op::FMul, &[uu, az]);
    let t2 = l.fop(Op::FMul, &[vv, bz]);
    let t3 = l.fop(Op::FMul, &[ww, cz]);
    let t12 = l.fop(Op::FAdd, &[t1, t2]);
    let tt = l.fop(Op::FAdd, &[t12, t3]);
    let tk = l.fop(Op::FMul, &[sgz, tt]);
    // inside: det not 0 or NaN, every edge function of det's sign, or 0 and its edge passing RDNA2's tie rule
    // (with (tx, ty) = Q - P in the sheared frame, the d[kz] < 0 swap undone: ty == 0 ? sign(det) tx > 0 :
    // sign(d[kz]) sign(det) ty > 0); a hit also needs sign(det) T >= 0; no test against t max; NaN fails every compare
    let dpos = l.bop(Op::FOrdGreaterThan, &[det, zero]);
    let dneg = l.bop(Op::FOrdLessThan, &[det, zero]);
    let sd = sel(l, dpos, one, neg1);
    let sdz = l.fop(Op::FMul, &[sgz, sd]);
    let inside = |l: &mut Lower, x: Id, p: (Id, Id), q: (Id, Id)| {
        let tx = l.fop(Op::FSub, &[q.0, p.0]);
        let ty = l.fop(Op::FSub, &[q.1, p.1]);
        let (tx, ty) = (sel(l, neg, ty, tx), sel(l, neg, tx, ty));
        let ty0 = l.bop(Op::FOrdEqual, &[ty, zero]);
        let m1 = l.fop(Op::FMul, &[sd, tx]);
        let g1 = l.bop(Op::FOrdGreaterThan, &[m1, zero]);
        let m2 = l.fop(Op::FMul, &[sdz, ty]);
        let g2 = l.bop(Op::FOrdGreaterThan, &[m2, zero]);
        let tie = l.op(Op::Select, l.t.bool, &[ty0, g1, g2]);
        let x0 = l.bop(Op::FOrdEqual, &[x, zero]);
        let m3 = l.fop(Op::FMul, &[sd, x]);
        let g3 = l.bop(Op::FOrdGreaterThan, &[m3, zero]);
        l.op(Op::Select, l.t.bool, &[x0, tie, g3])
    };
    let (a2, b2, c2) = ((ax, ay), (bx, by), (cx, cy));
    let fm = l.fop(Op::FMul, &[sd, tk]);
    let front = l.bop(Op::FOrdGreaterThanEqual, &[fm, zero]);
    let nz = l.bop(Op::LogicalOr, &[dpos, dneg]);
    let i1 = inside(l, uu, b2, c2);
    let i2 = inside(l, vv, c2, a2);
    let i3 = inside(l, ww, a2, b2);
    let h = l.bop(Op::LogicalAnd, &[nz, i1]);
    let h = l.bop(Op::LogicalAnd, &[h, i2]);
    let h = l.bop(Op::LogicalAnd, &[h, i3]);
    let hit = l.bop(Op::LogicalAnd, &[h, front]);
    // the triangle-ID word (+60) has a byte per node type: bits [1:0] pick the first weight returned, [3:2] the
    // second (0 U, 1 V, 2 W, 3 U); AMD GPURT SwizzleBarycentrics
    let k15 = l.u(15);
    let idw = ldw(l, arr, k15);
    let k3s = l.u(3);
    let tsh = l.uop(Op::ShiftLeftLogical, &[ntype, k3s]);
    let tid = l.uop(Op::ShiftRightLogical, &[idw, tsh]);
    let kf = l.u(0xF);
    let tby = l.uop(Op::BitwiseAnd, &[tid, kf]);
    let pick = |l: &mut Lower, shift: u32| {
        let (ks, k2) = (l.u(shift), l.u(2));
        let s = l.uop(Op::BitFieldUExtract, &[tby, ks, k2]);
        let (k1, k2b) = (l.u(1), l.u(2));
        let is1 = l.bop(Op::IEqual, &[s, k1]);
        let is2 = l.bop(Op::IEqual, &[s, k2b]);
        let a = sel(l, is1, vv, uu);
        sel(l, is2, ww, a)
    };
    let (pi, pj) = (pick(l, 0), pick(l, 2));
    // every zero +0 and every NaN 0xffc00000, as the hardware returns them; a miss puts copysign(inf, word 1) in word 0
    let canon = |l: &mut Lower, x: Id| {
        let u = l.tou(x);
        let nan = l.bop(Op::IsNan, &[x]);
        let z = l.bop(Op::FOrdEqual, &[x, zero]);
        let (k0, kn) = (l.u(0), l.u(0xFFC0_0000));
        let a = l.select_u(z, k0, u);
        l.select_u(nan, kn, a)
    };
    let mut w = [0; 4];
    w[0] = canon(l, tk);
    for (k, x) in [det, pi, pj].into_iter().enumerate() {
        let m = l.fop(Op::FMul, &[adz, x]);
        w[k + 1] = canon(l, m);
    }
    let ks = l.u(0x8000_0000);
    let sgn = l.uop(Op::BitwiseAnd, &[w[1], ks]);
    let ki = l.u(0x7F80_0000);
    let minf = l.uop(Op::BitwiseOr, &[sgn, ki]);
    w[0] = l.select_u(hit, w[0], minf);
    // a NaN in t max, the origin, the direction or the inverse direction, or an infinite origin: (inf, 1, 0, 0)
    let mut bad = l.bk(false);
    for &x in std::iter::once(&tmax).chain(org).chain(dir).chain(inv) {
        let n = l.bop(Op::IsNan, &[x]);
        bad = l.bop(Op::LogicalOr, &[bad, n]);
    }
    for &x in org {
        let i = l.bop(Op::IsInf, &[x]);
        bad = l.bop(Op::LogicalOr, &[bad, i]);
    }
    for (k, c) in [0x7F80_0000u32, 0x3F80_0000, 0, 0].into_iter().enumerate() {
        let kc = l.u(c);
        w[k] = l.select_u(bad, kc, w[k]);
    }
    w
}

#[allow(clippy::too_many_arguments)]
fn boxes(
    l: &mut Lower,
    arr: Id,
    is_b16: Id,
    sort: Id,
    tmax: Id,
    org: &[Id],
    inv: &[Id],
) -> [Id; 4] {
    let float = l.t.float;
    let (zero, inf, ninf) = (l.fk(0.0), l.fk(f32::INFINITY), l.fk(f32::NEG_INFINITY));
    let mut dist = Vec::new();
    let mut idx = Vec::new();
    for i in 0..4u32 {
        let ki = l.u(i);
        let child = ldw(l, arr, ki);
        // box32: min/max f32 at 16 + 24 i; box16: six halves at 16 + 12 i (min x, y, z, max x, y, z)
        let mut m32 = Vec::new();
        for c in 0..6 {
            let k = l.u(4 + 6 * i + c);
            let x = ldw(l, arr, k);
            m32.push(l.tof(x));
        }
        let mut m16 = Vec::new();
        for c in 0..3 {
            let k = l.u(4 + 3 * i + c);
            let x = ldw(l, arr, k);
            let pair = l.unpack_half2(x);
            for h in 0..2 {
                m16.push(l.m.value(Op::CompositeExtract, float, &[pair, h]));
            }
        }
        let mm: Vec<Id> = (0..6).map(|c| sel(l, is_b16, m16[c], m32[c])).collect();
        let (mut near, mut far, mut nnan, mut fnan) =
            (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for c in 0..3 {
            let s0 = l.f32_sub_rtz(mm[c], org[c]);
            let b0 = l.f32_mul_rtz(s0, inv[c]);
            let s1 = l.f32_sub_rtz(mm[3 + c], org[c]);
            let b1 = l.f32_mul_rtz(s1, inv[c]);
            let pos = l.bop(Op::FOrdGreaterThanEqual, &[inv[c], zero]);
            let n = sel(l, pos, b0, b1);
            let fa = sel(l, pos, b1, b0);
            let nn = l.bop(Op::IsNan, &[n]);
            let fnn = l.bop(Op::IsNan, &[fa]);
            near.push(sel(l, nn, ninf, n));
            far.push(sel(l, fnn, inf, fa));
            nnan.push(nn);
            fnan.push(fnn);
        }
        let t = l.ext(float, Glsl::FMax, &[near[0], near[1]]);
        let tmin = l.ext(float, Glsl::FMax, &[t, near[2]]);
        let t = l.ext(float, Glsl::FMin, &[far[0], far[1]]);
        let tmx = l.ext(float, Glsl::FMin, &[t, far[2]]);
        let an = l.bop(Op::LogicalAnd, &[nnan[0], nnan[1]]);
        let an = l.bop(Op::LogicalAnd, &[an, nnan[2]]);
        let af = l.bop(Op::LogicalAnd, &[fnan[0], fnan[1]]);
        let af = l.bop(Op::LogicalAnd, &[af, fnan[2]]);
        let any = l.bop(Op::LogicalOr, &[an, af]);
        let nonan = l.bop(Op::LogicalNot, &[any]);
        let tnear = l.ext(float, Glsl::FMax, &[zero, tmin]);
        let h1 = l.bop(Op::FOrdGreaterThanEqual, &[tmx, tnear]);
        let h2 = l.bop(Op::FOrdLessThan, &[tmin, tmax]);
        let hb = l.bop(Op::LogicalAnd, &[h1, h2]);
        let hb = l.bop(Op::LogicalAnd, &[nonan, hb]);
        dist.push(sel(l, hb, tnear, inf));
        let m1 = l.u(u32::MAX);
        idx.push(l.select_u(hb, child, m1));
    }
    for (p, q) in [(0, 2), (1, 3), (0, 1), (2, 3), (1, 2)] {
        let lt = l.bop(Op::FOrdLessThan, &[dist[q], dist[p]]);
        let sw = l.bop(Op::LogicalAnd, &[sort, lt]);
        let (dp, dq) = (sel(l, sw, dist[q], dist[p]), sel(l, sw, dist[p], dist[q]));
        let (ip, iq) = (
            l.select_u(sw, idx[q], idx[p]),
            l.select_u(sw, idx[p], idx[q]),
        );
        dist[p] = dp;
        dist[q] = dq;
        idx[p] = ip;
        idx[q] = iq;
    }
    [idx[0], idx[1], idx[2], idx[3]]
}

impl Lower<'_> {
    // x - y rounded toward zero: the exact error of the nearest-even difference (Knuth's two-sum) says whether it
    // rounded away from zero, or overflowed from finite operands, then one step toward zero
    pub(super) fn f32_sub_rtz(&mut self, x: Id, y: Id) -> Id {
        let r = self.fop(Op::FSub, &[x, y]);
        let bb = self.fop(Op::FSub, &[r, x]);
        let t1 = self.fop(Op::FSub, &[r, bb]);
        let t2 = self.fop(Op::FSub, &[x, t1]);
        let t3 = self.fop(Op::FAdd, &[y, bb]);
        let e = self.fop(Op::FSub, &[t2, t3]);
        let away = self.away(r, e);
        let of = self.overflowed(r, x, y);
        let step = self.bop(Op::LogicalOr, &[away, of]);
        self.step_toward_zero(r, step)
    }

    // x * y rounded toward zero: the product of the significands (in [1, 4)) and its exact error by Dekker's split say
    // whether nearest-even rounded up, for normal operands and a finite product
    pub(super) fn f32_mul_rtz(&mut self, x: Id, y: Id) -> Id {
        let m = self.fop(Op::FMul, &[x, y]);
        let mant = |l: &mut Self, v: Id| {
            let b = l.tou(v);
            let km = l.u(0x007F_FFFF);
            let k = l.uop(Op::BitwiseAnd, &[b, km]);
            let ko = l.u(0x3F80_0000);
            let s = l.uop(Op::BitwiseOr, &[k, ko]);
            let f = l.tof(s);
            let (k23, k8) = (l.u(23), l.u(8));
            let ex = l.uop(Op::BitFieldUExtract, &[b, k23, k8]);
            let nz = l.ne0(ex);
            let kff = l.u(0xFF);
            let nm = l.bop(Op::INotEqual, &[ex, kff]);
            (f, l.bop(Op::LogicalAnd, &[nz, nm]))
        };
        let split = |l: &mut Self, v: Id| {
            let kk = l.u(0x4580_1000);
            let k = l.tof(kk);
            let c = l.fop(Op::FMul, &[k, v]);
            let d = l.fop(Op::FSub, &[c, v]);
            let hi = l.fop(Op::FSub, &[c, d]);
            let lo = l.fop(Op::FSub, &[v, hi]);
            (hi, lo)
        };
        let (xm, xok) = mant(self, x);
        let (ym, yok) = mant(self, y);
        let p = self.fop(Op::FMul, &[xm, ym]);
        let ((xh, xl), (yh, yl)) = (split(self, xm), split(self, ym));
        let hh = self.fop(Op::FMul, &[xh, yh]);
        let hl = self.fop(Op::FMul, &[xh, yl]);
        let lh = self.fop(Op::FMul, &[xl, yh]);
        let ll = self.fop(Op::FMul, &[xl, yl]);
        let e1 = self.fop(Op::FSub, &[hh, p]);
        let e2 = self.fop(Op::FAdd, &[e1, hl]);
        let e3 = self.fop(Op::FAdd, &[e2, lh]);
        let e = self.fop(Op::FAdd, &[e3, ll]);
        let z = self.fk(0.0);
        let over = self.bop(Op::FOrdLessThan, &[e, z]);
        let normals = self.bop(Op::LogicalAnd, &[xok, yok]);
        let mf = self.finite(m);
        let mfin = self.bop(Op::LogicalAnd, &[normals, mf]);
        let valid = self.bop(Op::LogicalAnd, &[mfin, over]);
        let of = self.overflowed(m, x, y);
        let step = self.bop(Op::LogicalOr, &[valid, of]);
        self.step_toward_zero(m, step)
    }

    fn away(&mut self, r: Id, e: Id) -> Id {
        let z = self.fk(0.0);
        let rp = self.bop(Op::FOrdGreaterThan, &[r, z]);
        let rn = self.bop(Op::FOrdLessThan, &[r, z]);
        let ep = self.bop(Op::FOrdGreaterThan, &[e, z]);
        let en = self.bop(Op::FOrdLessThan, &[e, z]);
        let a1 = self.bop(Op::LogicalAnd, &[rp, en]);
        let a2 = self.bop(Op::LogicalAnd, &[rn, ep]);
        self.bop(Op::LogicalOr, &[a1, a2])
    }

    fn finite(&mut self, x: Id) -> Id {
        let i = self.bop(Op::IsInf, &[x]);
        let n = self.bop(Op::IsNan, &[x]);
        let o = self.bop(Op::LogicalOr, &[i, n]);
        self.bop(Op::LogicalNot, &[o])
    }

    fn overflowed(&mut self, r: Id, x: Id, y: Id) -> Id {
        let ri = self.bop(Op::IsInf, &[r]);
        let fx = self.finite(x);
        let fy = self.finite(y);
        let both = self.bop(Op::LogicalAnd, &[fx, fy]);
        self.bop(Op::LogicalAnd, &[ri, both])
    }

    fn step_toward_zero(&mut self, r: Id, step: Id) -> Id {
        let rb = self.tou(r);
        let one = self.u(1);
        let nb = self.uop(Op::ISub, &[rb, one]);
        let sb = self.select_u(step, nb, rb);
        self.tof(sb)
    }
}
