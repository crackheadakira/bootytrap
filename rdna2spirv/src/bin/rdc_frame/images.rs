// The images behind set 0's descriptor arrays for the interpreter: contents from the image snapshots (one subresource
// after another, layer by layer and mip by mip, each 4-byte aligned), decoded and encoded by the view's format,
// sampled with the sampler's filters and address modes. Writes stay in memory for the dispatches after.

use std::collections::{BTreeMap, BTreeSet};
use victory_shader::hash::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use half::f16;
use rdna2spirv::interp::{Handle, ImageAccess};

use crate::model::{ClearColor, Image, Sampler, View};
use crate::store::Store;

#[derive(Default, Clone, Debug)]
pub struct Written {
    pub texels: u64,
    pub nonfinite: u64,
    pub min: [f32; 4],
    pub max: [f32; 4],
    pub offsets: Vec<(usize, u32)>, // (byte offset, view format) of each write
}

impl Written {
    pub fn new() -> Written {
        Written {
            min: [f32::INFINITY; 4],
            max: [f32::NEG_INFINITY; 4],
            ..Default::default()
        }
    }
    pub fn add(&mut self, v: [f32; 4]) {
        self.texels += 1;
        if v.iter().any(|x| !x.is_finite()) {
            self.nonfinite += 1;
        } else {
            for k in 0..4 {
                self.min[k] = self.min[k].min(v[k]);
                self.max[k] = self.max[k].max(v[k]);
            }
        }
    }
}

pub struct Images {
    pub store: Arc<Store>,
    set: AtomicU64,
    // image contents as the replay has them (capture contents, then replayed writes)
    data: Mutex<HashMap<u64, Arc<RwLock<Vec<u8>>>>>,
    pub written: Mutex<HashMap<u64, Written>>,
    // per image read: (view format, stats of the values the shader got)
    pub read: Mutex<HashMap<(u64, u32), Written>>,
    pub unsupported: Mutex<BTreeSet<String>>,
    // every image a replayed write changed
    touched: Mutex<BTreeSet<u64>>,
    // descriptor slots the shaders used (binding, index): images, then samplers
    pub used_images: Mutex<BTreeSet<(u32, u64)>>,
    pub used_samplers: Mutex<BTreeSet<(u32, u64)>>,
    // while Some: (image, byte offset, bytes before) of every texel write, to rebuild the state a dispatch started from
    journal: Mutex<Option<Vec<(u64, usize, Vec<u8>)>>>,
    // raw descriptors (Bootytrap.AMD ImageDescriptor / SamplerDescriptor) seen so far: words -> index, and per index
    // the image view or sampler it names
    raw: Mutex<(HashMap<Vec<u32>, u32>, Vec<Raw>)>,
    // every bound image by the GPU address of its memory
    by_address: OnceLock<BTreeMap<u64, Vec<u64>>>,
}

#[derive(Clone, Copy)]
enum Raw {
    Image(u64, &'static View, &'static Image),
    Sampler(&'static Sampler),
}

// GFX10 swizzle patterns (runtime/d3d12/xs/gfx10_tiling.h): per address bit, x bit n (n > 0), y bit -n (n < 0), or
// a byte within the element (0); rows by element size 1, 2, 4, 8, 16 bytes
const PATTERNS_4K: [[i8; 16]; 5] = [
    [1, 2, 3, 4, -1, -2, -3, -4, -5, 5, -6, 6, 0, 0, 0, 0],
    [0, 1, 2, 3, -1, -2, -3, 4, -4, 5, -5, 6, 0, 0, 0, 0],
    [0, 0, 1, 2, -1, -2, -3, 3, -4, 4, -5, 5, 0, 0, 0, 0],
    [0, 0, 0, 1, -1, -2, 2, 3, -3, 4, -4, 5, 0, 0, 0, 0],
    [0, 0, 0, 0, -1, -2, 1, 2, -3, 3, -4, 4, 0, 0, 0, 0],
];
const PATTERNS_64K: [[i8; 16]; 5] = [
    [1, 2, 3, -2, -1, -3, 4, -4, -5, 5, -6, 6, -7, 7, -8, 8],
    [0, 1, 2, 3, -1, -2, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8],
    [0, 0, 1, 2, -1, -2, 3, -3, -4, 4, -5, 5, -6, 6, -7, 7],
    [0, 0, 0, 1, -1, 2, 3, -2, -3, 4, -4, 5, -5, 6, -6, 7],
    [0, 0, 0, 0, 1, -1, 2, -2, -3, 3, -4, 4, -5, 5, -6, 6],
];

struct Tiling {
    pattern: [i8; 16],
    bits: u32,
    width: usize,
    height: usize,
}

impl Tiling {
    fn new(patterns: &[[i8; 16]; 5], element: usize, bits: u32) -> Option<Tiling> {
        let row = [1, 2, 4, 8, 16].iter().position(|&e| e == element)?;
        let pattern = patterns[row];
        let used = &pattern[..bits as usize];
        Some(Tiling {
            pattern,
            bits,
            width: 1 << used.iter().filter(|&&p| p > 0).count(),
            height: 1 << used.iter().filter(|&&p| p < 0).count(),
        })
    }

    fn address(&self, x: usize, y: usize, tiles_x: usize) -> usize {
        let mut o = ((y / self.height) * tiles_x + x / self.width) << self.bits;
        for bit in 0..self.bits as usize {
            let p = self.pattern[bit];
            if p > 0 {
                o |= ((x >> (p - 1)) & 1) << bit;
            } else if p < 0 {
                o |= ((y >> (-p - 1)) & 1) << bit;
            }
        }
        o
    }
}

// array indices at or above this name raw descriptors
const RAW: u64 = 0x8000_0000;

// GFX10 S# clamp mode -> VkSamplerAddressMode
fn clamp_mode(c: u32) -> u32 {
    match c {
        0 => 0, // wrap: repeat
        1 => 1, // mirror: mirrored repeat
        2 => 2, // clamp last texel: clamp to edge
        3 => 4, // mirror once last texel: mirror clamp to edge
        _ => 3, // half border / border: clamp to border
    }
}

// (bytes per texel, kind): 0 unorm, 1 float, 2 uint, 3 sint, 4 srgb, 5 packed (by format)
pub fn format_info(f: u32) -> Option<(usize, u8, usize)> {
    // (bytes, kind, channels)
    Some(match f {
        9 => (1, 0, 1),
        13 => (1, 2, 1),
        16 => (2, 0, 2),
        20 => (2, 2, 2),
        37 => (4, 0, 4),
        41 => (4, 2, 4),
        43 => (4, 4, 4),
        44 => (4, 0, 4),
        50 => (4, 4, 4),
        64 => (4, 5, 4),
        68 => (4, 5, 4),
        70 => (2, 0, 1),
        74 => (2, 2, 1),
        76 => (2, 1, 1),
        77 => (4, 0, 2),
        81 => (4, 2, 2),
        83 => (4, 1, 2),
        91 => (8, 0, 4),
        95 => (8, 2, 4),
        97 => (8, 1, 4),
        98 => (4, 2, 1),
        99 => (4, 3, 1),
        100 => (4, 1, 1),
        101 => (8, 2, 2),
        103 => (8, 1, 2),
        // R64_UINT: the two dwords of an R32G32_UINT texel (64-bit atomic views)
        110 => (8, 2, 2),
        107 => (16, 2, 4),
        109 => (16, 1, 4),
        122 => (4, 5, 3),
        123 => (4, 5, 3),
        124 => (2, 0, 1),
        // D32_SFLOAT; D32_SFLOAT_S8_UINT as RenderDoc stores it: the depth plane (4 bytes a texel), then the stencil
        126 | 130 => (4, 1, 1),
        _ => return None,
    })
}

// block-compressed formats: bytes per 4x4 block
fn block_bytes(f: u32) -> Option<usize> {
    match f {
        131..=134 | 139 | 140 => Some(8),
        135..=138 | 141..=146 => Some(16),
        _ => None,
    }
}

// one texel of a 4x4 block, as 4 float bits (texture2ddecoder: 8 bits per channel, BC6H clamped to 0..1)
fn decode_block(f: u32, block: &[u8], x: usize, y: usize) -> [u32; 4] {
    use texture2ddecoder as t;
    let mut out = [0u32; 16];
    match f {
        131 | 132 => t::decode_bc1_block(block, &mut out),
        133 | 134 => t::decode_bc1a_block(block, &mut out),
        135 | 136 => t::decode_bc2_block(block, &mut out),
        137 | 138 => t::decode_bc3_block(block, &mut out),
        139 | 140 => t::decode_bc4_block(block, &mut out),
        141 | 142 => t::decode_bc5_block(block, &mut out),
        143 => t::decode_bc6_block_unsigned(block, &mut out),
        144 => t::decode_bc6_block_signed(block, &mut out),
        _ => t::decode_bc7_block(block, &mut out),
    }
    let [b, g, r, a] = out[y * 4 + x].to_le_bytes();
    let srgb_f = matches!(f, 132 | 134 | 136 | 138 | 146);
    let c = |v: u8, color: bool| {
        let x = v as f32 / 255.0;
        (if srgb_f && color { srgb(x) } else { x }).to_bits()
    };
    match f {
        139 | 140 => [c(r, false), 0, 0, 1f32.to_bits()],
        141 | 142 => [c(r, false), c(g, false), 0, 1f32.to_bits()],
        _ => [c(r, true), c(g, true), c(b, true), c(a, false)],
    }
}

pub fn is_int(f: u32) -> bool {
    matches!(format_info(f), Some((_, 2 | 3, _))) || f == 68
}

fn srgb(x: f32) -> f32 {
    if x <= 0.04045 {
        x / 12.92
    } else {
        ((x + 0.055) / 1.055).powf(2.4)
    }
}

fn f11(v: u32, mbits: u32) -> f32 {
    let e = (v >> mbits) & 31;
    let m = v & ((1 << mbits) - 1);
    let scale = (1u32 << mbits) as f32;
    if e == 31 {
        return if m == 0 { f32::INFINITY } else { f32::NAN };
    }
    if e == 0 {
        m as f32 / scale * 2f32.powi(-14)
    } else {
        (1.0 + m as f32 / scale) * 2f32.powi(e as i32 - 15)
    }
}

// a texel as 4 dwords: floats as their bits, integers as they are
pub fn texel_bytes(f: u32) -> Option<usize> {
    format_info(f).map(|x| x.0).or(block_bytes(f))
}

// texels of a float format holding a NaN or infinity, and the texels looked at
pub fn nonfinite_texels(f: u32, bytes: &[u8]) -> (usize, usize) {
    let Some((n, kind, ch)) = format_info(f) else {
        return (0, 0);
    };
    if !matches!(kind, 1 | 5) {
        return (0, 0);
    }
    let mut bad = 0;
    let mut all = 0;
    for t in bytes.chunks_exact(n) {
        let v = decode(f, t);
        all += 1;
        if v[..ch.min(4)]
            .iter()
            .any(|&x| !f32::from_bits(x).is_finite())
        {
            bad += 1;
        }
    }
    (bad, all)
}

pub fn decode_texel(f: u32, b: &[u8]) -> [f32; 4] {
    if block_bytes(f).is_some() {
        return [f32::NAN; 4];
    }
    decode(f, b).map(f32::from_bits)
}

fn decode(f: u32, b: &[u8]) -> [u32; 4] {
    let Some((bytes, kind, ch)) = format_info(f) else {
        return [0; 4];
    };
    let fb = |x: f32| x.to_bits();
    let mut out = [
        0u32,
        0,
        0,
        if kind == 2 || kind == 3 {
            1
        } else {
            1f32.to_bits()
        },
    ];
    match f {
        44 | 50 => {
            let c = [b[2], b[1], b[0], b[3]];
            for k in 0..4 {
                let v = c[k] as f32 / 255.0;
                out[k] = fb(if f == 50 && k < 3 { srgb(v) } else { v });
            }
        }
        64 | 68 => {
            let v = u32::from_le_bytes(b[..4].try_into().unwrap());
            let c = [v & 1023, (v >> 10) & 1023, (v >> 20) & 1023, v >> 30];
            for k in 0..4 {
                out[k] = if f == 68 {
                    c[k]
                } else {
                    fb(c[k] as f32 / if k == 3 { 3.0 } else { 1023.0 })
                };
            }
        }
        122 => {
            let v = u32::from_le_bytes(b[..4].try_into().unwrap());
            out[0] = fb(f11(v & 2047, 6));
            out[1] = fb(f11((v >> 11) & 2047, 6));
            out[2] = fb(f11((v >> 22) & 1023, 5));
        }
        123 => {
            let v = u32::from_le_bytes(b[..4].try_into().unwrap());
            let s = 2f32.powi(((v >> 27) & 31) as i32 - 24);
            out[0] = fb((v & 511) as f32 * s);
            out[1] = fb(((v >> 9) & 511) as f32 * s);
            out[2] = fb(((v >> 18) & 511) as f32 * s);
        }
        _ => {
            let w = bytes / ch;
            for k in 0..ch {
                let c = &b[k * w..(k + 1) * w];
                let raw = match w {
                    1 => c[0] as u32,
                    2 => u16::from_le_bytes([c[0], c[1]]) as u32,
                    _ => u32::from_le_bytes(c[..4].try_into().unwrap()),
                };
                out[k] = match (kind, w) {
                    (0, 1) => fb(raw as f32 / 255.0),
                    (0, 2) => fb(raw as f32 / 65535.0),
                    // sRGB formats keep alpha linear
                    (4, _) if k == 3 => fb(raw as f32 / 255.0),
                    (4, _) => fb(srgb(raw as f32 / 255.0)),
                    (1, 2) => fb(f16::from_bits(raw as u16).to_f32()),
                    (1, _) => raw,
                    (3, 1) => raw as u8 as i8 as i32 as u32,
                    (3, 2) => raw as u16 as i16 as i32 as u32,
                    _ => raw,
                };
            }
        }
    }
    out
}

fn encode(f: u32, t: [u32; 4], b: &mut [u8]) {
    let Some((bytes, kind, ch)) = format_info(f) else {
        return;
    };
    let fl = |x: u32| f32::from_bits(x);
    let un = |x: u32, max: f32| (fl(x).clamp(0.0, 1.0) * max).round() as u32;
    match f {
        44 | 50 => {
            let c = [t[2], t[1], t[0], t[3]];
            for k in 0..4 {
                b[k] = un(c[k], 255.0) as u8;
            }
        }
        64 => {
            let v = un(t[0], 1023.0)
                | un(t[1], 1023.0) << 10
                | un(t[2], 1023.0) << 20
                | un(t[3], 3.0) << 30;
            b[..4].copy_from_slice(&v.to_le_bytes());
        }
        68 => {
            let v = (t[0] & 1023) | (t[1] & 1023) << 10 | (t[2] & 1023) << 20 | (t[3] & 3) << 30;
            b[..4].copy_from_slice(&v.to_le_bytes());
        }
        122 => {
            let p = |x: u32, mbits: u32| -> u32 {
                let h = f16::from_f32(fl(x).max(0.0)).to_bits() as u32;
                (h >> (10 - mbits)) & ((1 << (5 + mbits)) - 1)
            };
            let v = p(t[0], 6) | p(t[1], 6) << 11 | p(t[2], 5) << 22;
            b[..4].copy_from_slice(&v.to_le_bytes());
        }
        123 => {
            let c = [fl(t[0]).max(0.0), fl(t[1]).max(0.0), fl(t[2]).max(0.0)];
            let m = c[0].max(c[1]).max(c[2]).max(f32::MIN_POSITIVE);
            let e = (m.log2().floor() as i32 + 1 + 15).clamp(0, 31);
            let s = 2f32.powi(e - 24);
            let q = |x: f32| ((x / s).round() as u32).min(511);
            let v = q(c[0]) | q(c[1]) << 9 | q(c[2]) << 18 | (e as u32) << 27;
            b[..4].copy_from_slice(&v.to_le_bytes());
        }
        _ => {
            let w = bytes / ch;
            for k in 0..ch {
                let raw: u32 = match (kind, w) {
                    (0, 1) | (4, 1) => un(t[k], 255.0),
                    (0, 2) => un(t[k], 65535.0),
                    (1, 2) => f16::from_f32(fl(t[k])).to_bits() as u32,
                    _ => t[k],
                };
                let c = &mut b[k * w..(k + 1) * w];
                match w {
                    1 => c[0] = raw as u8,
                    2 => c.copy_from_slice(&(raw as u16).to_le_bytes()),
                    _ => c[..4].copy_from_slice(&raw.to_le_bytes()),
                }
            }
        }
    }
}

fn wrap(i: i64, n: i64, mode: u32) -> Option<i64> {
    Some(match mode {
        0 => i.rem_euclid(n),
        1 => {
            let p = i.rem_euclid(2 * n);
            if p < n { p } else { 2 * n - 1 - p }
        }
        3 => {
            if i < 0 || i >= n {
                return None;
            }
            i
        }
        _ => i.clamp(0, n - 1),
    })
}

impl Images {
    pub fn new(store: Arc<Store>, set: u64) -> Images {
        Images {
            store,
            set: AtomicU64::new(set),
            data: Mutex::new(HashMap::default()),
            written: Mutex::new(HashMap::default()),
            read: Mutex::new(HashMap::default()),
            unsupported: Mutex::new(BTreeSet::new()),
            touched: Mutex::new(BTreeSet::new()),
            used_images: Mutex::new(BTreeSet::new()),
            used_samplers: Mutex::new(BTreeSet::new()),
            journal: Mutex::new(None),
            raw: Mutex::new((HashMap::default(), Vec::new())),
            by_address: OnceLock::new(),
        }
    }

    fn by_address(&self) -> &BTreeMap<u64, Vec<u64>> {
        self.by_address.get_or_init(|| {
            let f = self.store.frame;
            let mut m: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
            for (&id, image) in &f.images {
                if let Some(a) = f.image_address(image) {
                    m.entry(a).or_default().push(id);
                }
            }
            for ids in m.values_mut() {
                ids.sort();
            }
            m
        })
    }

    // the image a T# points at, and a view of it as the T# describes (format: an existing view's, else the image's)
    fn raw_image(&self, t: &[u32]) -> Option<Raw> {
        let f = self.store.frame;
        let base = ((t[0] as u64) | ((t[1] as u64 & 0xff) << 32)) << 8;
        let (&addr, ids) = self.by_address().range(..=base).next_back()?;
        // the last image created at that address; a T# may carry tile swizzle bits above the base
        let id = *ids.last()?;
        let image = f.images.get(&id)?;
        if base - addr >= (Self::subresource(image, image.layers, 0).0 as u64).max(1 << 16) * 2 {
            return None;
        }
        let base_mip = (t[3] >> 12) & 0xf;
        let last_mip = (t[3] >> 16) & 0xf;
        let view_type = match t[3] >> 28 {
            8 => 0,
            9 | 14 => 1,
            10 => 2,
            11 => 3,
            12 => 4,
            _ => 5,
        };
        let format = f
            .views
            .values()
            .filter(|v| v.image == id)
            .map(|v| v.format)
            .next()
            .unwrap_or(image.format);
        let layers = if view_type == 3 || view_type >= 4 {
            image.layers.max(1)
        } else {
            1
        };
        let view: &'static View = Box::leak(Box::new(View {
            image: id,
            format,
            view_type,
            base_mip: base_mip.min(image.mips.saturating_sub(1)),
            mips: (last_mip.saturating_sub(base_mip) + 1).min(image.mips.max(1)),
            base_layer: 0,
            layers,
        }));
        Some(Raw::Image(id, view, image))
    }

    fn raw_sampler(s: &[u32]) -> Raw {
        let filter = |x: u32| (x & 3).min(1);
        let mip = (s[2] >> 26) & 3;
        Raw::Sampler(Box::leak(Box::new(Sampler {
            mag: filter(s[2] >> 20),
            min: filter(s[2] >> 22),
            mip: (mip == 2) as u32,
            compare: (s[0] >> 12) & 7,
            address: [
                clamp_mode(s[0] & 7),
                clamp_mode((s[0] >> 3) & 7),
                clamp_mode((s[0] >> 6) & 7),
            ],
        })))
    }

    fn raw_entry(&self, index: u64) -> Option<Raw> {
        if index < RAW {
            return None;
        }
        self.raw
            .lock()
            .unwrap()
            .1
            .get((index - RAW) as usize)
            .copied()
    }

    pub fn set_descriptor_set(&self, set: u64) {
        self.set.store(set, Ordering::Relaxed)
    }

    fn set(&self) -> u64 {
        self.set.load(Ordering::Relaxed)
    }

    /// the images replayed writes changed, whole (for a saved replay state)
    pub fn changed(&self) -> Vec<(u64, Vec<u8>)> {
        let ids: Vec<u64> = self.touched.lock().unwrap().iter().copied().collect();
        let data = self.data.lock().unwrap();
        ids.iter()
            .filter_map(|id| Some((*id, data.get(id)?.read().unwrap().clone())))
            .collect()
    }

    /// mip 0, layer 0 of an image decoded as `format`: (width, height, texels as f32 RGBA)
    pub fn decode_image(&self, id: u64, format: u32) -> Option<(u32, u32, Vec<[f32; 4]>)> {
        let image = self.store.frame.images.get(&id)?;
        let (bpp, ..) = format_info(image.format)?;
        let (off, e) = Self::subresource(image, 0, 0);
        let n = (e[0] * e[1]) as usize;
        let out = self.with_data(id, image, |d| {
            (0..n)
                .map(|k| {
                    let i = off + k * bpp;
                    let t = if i + bpp <= d.len() {
                        decode(format, &d[i..i + bpp])
                    } else {
                        [0; 4]
                    };
                    t.map(f32::from_bits)
                })
                .collect()
        });
        Some((e[0], e[1], out))
    }

    /// start a dispatch: forget the slots used so far, journal texel writes
    pub fn begin_dispatch(&self) {
        self.used_images.lock().unwrap().clear();
        self.used_samplers.lock().unwrap().clear();
        *self.journal.lock().unwrap() = Some(Vec::new());
    }

    /// an image's bytes as the replay has them now, and as they were before the journalled writes
    pub fn bytes_now_and_before(&self, id: u64) -> Option<(Vec<u8>, Vec<u8>)> {
        let image = self.store.frame.images.get(&id)?;
        let now = self.with_data(id, image, |d| d.to_vec());
        let mut before = now.clone();
        if let Some(j) = self.journal.lock().unwrap().as_ref() {
            for (img, off, old) in j.iter().rev() {
                if *img == id {
                    before[*off..*off + old.len()].copy_from_slice(old);
                }
            }
        }
        Some((now, before))
    }

    /// Interpreter image writes as bytes in the console's tiled address space. This currently handles one-mip,
    /// one-layer GFX10 images with the two layouts used by the title.
    pub fn console_tiled_writes(&self) -> BTreeMap<u64, u8> {
        let frame = self.store.frame;
        let written = self.written.lock().unwrap().clone();
        let mut out = BTreeMap::new();
        for (id, writes) in written {
            let Some(image) = frame.images.get(&id) else {
                continue;
            };
            if image.mips.max(1) != 1 || image.layers.max(1) != 1 || image.extent[2] > 1 {
                continue;
            }
            let Some(base) = frame.image_address(image) else {
                continue;
            };
            let Some((bpp, ..)) = format_info(image.format) else {
                continue;
            };
            let tiling = match image.swizzle {
                Some(5) => Tiling::new(&PATTERNS_4K, bpp, 12),
                Some(10) => Tiling::new(&PATTERNS_64K, bpp, 16),
                _ => None,
            };
            let Some(tiling) = tiling else {
                continue;
            };
            let width = image.extent[0] as usize;
            let height = image.extent[1] as usize;
            if width == 0 || height == 0 {
                continue;
            }
            let tiles_x = width.div_ceil(tiling.width);
            let Some((now, _)) = self.bytes_now_and_before(id) else {
                continue;
            };
            let base = self.store.window_base().wrapping_add(base);
            let mut offsets = BTreeSet::new();
            for (offset, _) in writes.offsets {
                offsets.insert(offset);
            }
            for offset in offsets {
                if offset + bpp > now.len() {
                    continue;
                }
                let texel = offset / bpp;
                let x = texel % width;
                let y = texel / width;
                if y >= height {
                    continue;
                }
                let address = base + tiling.address(x, y, tiles_x) as u64;
                for byte in 0..bpp {
                    out.insert(address + byte as u64, now[offset + byte]);
                }
            }
        }
        out
    }

    /// byte offsets of the texels the journalled writes changed in an image
    pub fn journal_offsets(&self, id: u64) -> BTreeSet<usize> {
        self.journal
            .lock()
            .unwrap()
            .iter()
            .flatten()
            .filter(|j| j.0 == id)
            .map(|j| j.1)
            .collect()
    }

    /// where each (layer, mip) of an image starts in its bytes, with the mip's extent
    pub fn layout(&self, id: u64) -> Vec<(u32, u32, usize, [u32; 3])> {
        let Some(image) = self.store.frame.images.get(&id) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for layer in 0..image.layers.max(1) {
            for mip in 0..image.mips.max(1) {
                let (off, e) = Self::subresource(image, layer, mip);
                out.push((layer, mip, off, e));
            }
        }
        out
    }

    /// image contents from a saved replay state
    pub fn restore(&self, id: u64, bytes: Vec<u8>) {
        self.data
            .lock()
            .unwrap()
            .insert(id, Arc::new(RwLock::new(bytes)));
        self.touched.lock().unwrap().insert(id);
    }

    /// Apply a captured vkCmdClearColorImage to the interpreter's linear image copy.
    pub fn clear_color(&self, clear: &ClearColor) {
        let Some(image) = self.store.frame.images.get(&clear.image) else {
            return;
        };
        let Some((bpp, kind, _)) = format_info(image.format) else {
            self.unsupported
                .lock()
                .unwrap()
                .insert(format!("clear image format {}", image.format));
            return;
        };
        if block_bytes(image.format).is_some() {
            self.unsupported.lock().unwrap().insert(format!(
                "clear block-compressed image format {}",
                image.format
            ));
            return;
        }
        let color = if matches!(kind, 2 | 3) {
            clear.uint
        } else {
            clear.float
        };
        let mut texel = vec![0u8; bpp];
        encode(image.format, color, &mut texel);
        let data = self.image_data(clear.image, image);
        let mut data = data.write().unwrap();
        let levels = clear
            .level_count
            .min(image.mips.saturating_sub(clear.base_mip))
            .max(1);
        let layers = clear
            .layer_count
            .min(image.layers.saturating_sub(clear.base_layer))
            .max(1);
        for layer in clear.base_layer..clear.base_layer.saturating_add(layers) {
            for mip in clear.base_mip..clear.base_mip.saturating_add(levels) {
                let (off, extent) = Self::subresource(image, layer, mip);
                let len = (extent[0] as usize)
                    .saturating_mul(extent[1] as usize)
                    .saturating_mul(extent[2] as usize)
                    .saturating_mul(bpp);
                if off.saturating_add(len) > data.len() {
                    continue;
                }
                for dst in data[off..off + len].chunks_exact_mut(bpp) {
                    dst.copy_from_slice(&texel);
                }
            }
        }
        self.touched.lock().unwrap().insert(clear.image);
    }

    fn view(&self, h: &Handle) -> Option<(u64, &'static View, &'static Image)> {
        self.used_images
            .lock()
            .unwrap()
            .insert((h.binding, h.index));
        if h.index >= RAW {
            return match self.raw_entry(h.index)? {
                Raw::Image(id, view, image) => Some((id, view, image)),
                Raw::Sampler(_) => None,
            };
        }
        let f = self.store.frame;
        let slot = f.slot(self.set(), h.binding, h.index)?;
        let view = f.views.get(&slot.resource)?;
        let image = f.images.get(&view.image)?;
        Some((view.image, view, image))
    }

    fn sampler(&self, h: &Handle) -> Option<&'static Sampler> {
        let (b, i) = h.sampler?;
        self.used_samplers.lock().unwrap().insert((b, i));
        if i >= RAW {
            return match self.raw_entry(i)? {
                Raw::Sampler(s) => Some(s),
                Raw::Image(..) => None,
            };
        }
        let f = self.store.frame;
        f.samplers.get(&f.slot(self.set(), b, i)?.resource)
    }

    // byte offset of (layer, mip) and the mip's extent
    fn subresource(image: &Image, layer: u32, mip: u32) -> (usize, [u32; 3]) {
        let bpp = format_info(image.format).map(|x| x.0).unwrap_or(4);
        let ext = |m: u32| [0, 1, 2].map(|k| (image.extent[k] >> m).max(1));
        let size = |m: u32| {
            let e = ext(m);
            match block_bytes(image.format) {
                Some(bb) => {
                    e[0].div_ceil(4) as usize * e[1].div_ceil(4) as usize * e[2] as usize * bb
                }
                None => ((e[0] * e[1] * e[2]) as usize * bpp).div_ceil(4) * 4,
            }
        };
        let per_layer: usize = (0..image.mips).map(size).sum();
        let off = layer as usize * per_layer + (0..mip).map(size).sum::<usize>();
        (off, ext(mip))
    }

    fn image_data(&self, id: u64, image: &Image) -> Arc<RwLock<Vec<u8>>> {
        if let Some(d) = self.data.lock().unwrap().get(&id) {
            return d.clone();
        }
        let loaded = {
            let total = Self::subresource(image, image.layers, 0).0;
            let mut v = vec![0u8; total];
            if let Some((index, len)) = image.snapshot
                && let Some(b) = self.store.buffer_bytes(index, 0, len)
            {
                let k = b.len().min(v.len());
                v[..k].copy_from_slice(&b[..k]);
            } else if image.swizzle.is_some() {
                self.read_in_place(image, &mut v);
            }
            v
        };
        self.data
            .lock()
            .unwrap()
            .entry(id)
            .or_insert_with(|| Arc::new(RwLock::new(loaded)))
            .clone()
    }

    // an in-place image without a snapshot: console-tiled bytes from memory, detiled per layer
    fn read_in_place(&self, image: &Image, out: &mut [u8]) {
        let f = self.store.frame;
        let Some(addr) = f.image_address(image) else {
            return;
        };
        let addr = ((addr << 16) as i64 >> 16) as u64;
        let (element, block) = match block_bytes(image.format) {
            Some(bb) => (bb, 4),
            None => (format_info(image.format).map(|x| x.0).unwrap_or(0), 1),
        };
        let mode = image.swizzle.unwrap_or(0);
        let tiling = match mode {
            5 => Tiling::new(&PATTERNS_4K, element, 12),
            10 => Tiling::new(&PATTERNS_64K, element, 16),
            _ => None,
        };
        let w = image.extent[0].div_ceil(block) as usize;
        let h = image.extent[1].div_ceil(block) as usize;
        let Some(t) = tiling.filter(|_| image.mips <= 1 && image.extent[2] <= 1) else {
            self.unsupported.lock().unwrap().insert(format!(
                "in-place image swizzle {mode} {:?} mips {} layers {}",
                image.extent, image.mips, image.layers
            ));
            return;
        };
        let tiles_x = w.div_ceil(t.width);
        let tiled = tiles_x * h.div_ceil(t.height) << t.bits;
        for layer in 0..image.layers.max(1) {
            let (layer_off, _) = Self::subresource(image, layer, 0);
            let words: Vec<u32> = (0..tiled as u64 / 4)
                .map(|i| {
                    self.store
                        .word(addr + layer_off as u64 + 4 * i)
                        .unwrap_or(0)
                })
                .collect();
            let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            for y in 0..h {
                for x in 0..w {
                    let src = t.address(x, y, tiles_x);
                    let dst = layer_off + (y * w + x) * element;
                    if src + element <= bytes.len() && dst + element <= out.len() {
                        out[dst..dst + element].copy_from_slice(&bytes[src..src + element]);
                    }
                }
            }
        }
    }

    fn with_data<R>(&self, id: u64, image: &Image, f: impl FnOnce(&[u8]) -> R) -> R {
        f(&self.image_data(id, image).read().unwrap())
    }

    fn with_data_mut<R>(&self, id: u64, image: &Image, f: impl FnOnce(&mut [u8]) -> R) -> R {
        f(&mut self.image_data(id, image).write().unwrap())
    }

    fn texel(
        &self,
        id: u64,
        image: &Image,
        view: &View,
        layer: u32,
        mip: u32,
        x: i64,
        y: i64,
        z: i64,
    ) -> [u32; 4] {
        if let Some(va) = FALLBACK.with(|f| *f)
            && Some(id) == self.fallback_image()
        {
            let base = self.store.window_base();
            let w = self.store.word(base + va).unwrap_or(0);
            return decode(37, &w.to_le_bytes());
        }
        if let Some(bb) = block_bytes(image.format) {
            let (off, e) = Self::subresource(image, layer, mip);
            if x < 0 || y < 0 || z < 0 || x >= e[0] as i64 || y >= e[1] as i64 || z >= e[2] as i64 {
                return [0; 4];
            }
            let (bx, by) = (e[0].div_ceil(4) as usize, e[1].div_ceil(4) as usize);
            let i = off + ((z as usize * by + y as usize / 4) * bx + x as usize / 4) * bb;
            if image.format == 143 || image.format == 144 {
                self.unsupported
                    .lock()
                    .unwrap()
                    .insert("BC6H decoded clamped to 8 bits".into());
            }
            return self.with_data(id, image, |d| {
                if i + bb <= d.len() {
                    decode_block(image.format, &d[i..i + bb], x as usize % 4, y as usize % 4)
                } else {
                    [0; 4]
                }
            });
        }
        let Some((bpp, ..)) = format_info(image.format) else {
            self.unsupported
                .lock()
                .unwrap()
                .insert(format!("image format {}", image.format));
            return [0; 4];
        };
        if format_info(view.format).is_none() {
            self.unsupported
                .lock()
                .unwrap()
                .insert(format!("view format {}", view.format));
            return [0; 4];
        }
        let (off, e) = Self::subresource(image, layer, mip);
        if x < 0 || y < 0 || z < 0 || x >= e[0] as i64 || y >= e[1] as i64 || z >= e[2] as i64 {
            return [0; 4];
        }
        let i =
            off + ((z as usize * e[1] as usize + y as usize) * e[0] as usize + x as usize) * bpp;
        let t = self.with_data(id, image, |d| {
            if i + bpp <= d.len() {
                decode(view.format, &d[i..i + bpp])
            } else {
                [0; 4]
            }
        });
        // RDC_SANITIZE=1: non-finite texels read as 0 (does a stage make garbage from clean input?)
        if SANITIZE.with(|s| *s) && !is_int(view.format) {
            return t.map(|x| if f32::from_bits(x).is_finite() { x } else { 0 });
        }
        t
    }

    // the image dimension of the view: 1, 2 or 3 coordinates, and whether a layer follows
    fn axes(view: &View) -> (usize, bool) {
        match view.view_type {
            0 => (1, false),
            1 => (2, false),
            2 => (3, false),
            4 => (1, true),
            5 => (2, true),
            3 | 6 => (2, true), // cube (array): faces as layers
            _ => (2, false),
        }
    }
}

impl Images {
    // the image behind slot 0 of binding 0 (the hash table's miss)
    fn fallback_image(&self) -> Option<u64> {
        let f = self.store.frame;
        let slot = f.slot(self.set(), 0, 0)?;
        Some(f.views.get(&slot.resource)?.image)
    }

    // the written texels of an image decoded as `format`
    pub fn redecode(&self, id: u64, format: u32) -> Option<Written> {
        let image = self.store.frame.images.get(&id)?;
        let bpp = format_info(image.format)?.0;
        if format_info(format)?.0 != bpp {
            return None;
        }
        let w = self.written.lock().unwrap();
        let offs = &w.get(&id)?.offsets;
        let mut st = Written::new();
        self.with_data(id, image, |d| {
            for &(i, _) in offs {
                if i + bpp <= d.len() {
                    st.add(decode(format, &d[i..i + bpp]).map(f32::from_bits));
                }
            }
        });
        Some(st)
    }
}

impl ImageAccess for Images {
    fn sample(&self, h: &Handle, coord: &[f32], lod: f32) -> [u32; 4] {
        let Some((id, view, image)) = self.view(h) else {
            return [0; 4];
        };
        if view.view_type == 3 || view.view_type == 6 {
            self.unsupported
                .lock()
                .unwrap()
                .insert("cube sampling".into());
        }
        let s = self.sampler(h);
        let (n, arrayed) = Self::axes(view);
        let layer = if arrayed {
            view.base_layer
                + (coord.get(n).copied().unwrap_or(0.0).round().max(0.0) as u32)
                    .min(view.layers.max(1) - 1)
        } else {
            view.base_layer
        };
        let int = is_int(view.format);
        let mips = view.mips.max(1);
        let lod = if lod.is_finite() { lod.max(0.0) } else { 0.0 };
        let mip_linear = s.is_some_and(|s| s.mip == 1) && !int;
        let levels: Vec<(u32, f32)> =
            if mip_linear && lod.fract() > 0.0 && (lod.floor() as u32) + 1 < mips {
                let m = lod.floor() as u32;
                vec![(m, 1.0 - lod.fract()), (m + 1, lod.fract())]
            } else {
                vec![(((lod + 0.5).floor() as u32).min(mips - 1), 1.0)]
            };
        let linear = s.is_some_and(|s| s.mag == 1 || s.min == 1) && !int;
        let address = s.map(|s| s.address).unwrap_or([2; 3]);
        let mut acc = [0f32; 4];
        let mut first_int = None;
        for (m, wm) in levels {
            let mip = view.base_mip + m;
            let (_, e) = Self::subresource(image, layer, mip);
            let mut axes: Vec<Vec<(i64, f32)>> = Vec::new();
            for k in 0..n {
                let c = coord.get(k).copied().unwrap_or(0.0);
                let c = if c.is_finite() { c } else { 0.0 };
                let size = e[k] as i64;
                if linear {
                    let u = c * size as f32 - 0.5;
                    let i0 = u.floor();
                    let fr = u - i0;
                    axes.push(vec![(i0 as i64, 1.0 - fr), (i0 as i64 + 1, fr)]);
                } else {
                    axes.push(vec![((c * size as f32).floor() as i64, 1.0)]);
                }
            }
            while axes.len() < 3 {
                axes.push(vec![(0, 1.0)]);
            }
            for &(x, wx) in &axes[0] {
                for &(y, wy) in &axes[1] {
                    for &(z, wz) in &axes[2] {
                        let w = wx * wy * wz * wm;
                        if w == 0.0 {
                            continue;
                        }
                        let p = [x, y, z];
                        let mut q = [0i64; 3];
                        let mut inside = true;
                        for k in 0..3 {
                            match wrap(p[k], e[k] as i64, address[k]) {
                                Some(v) => q[k] = v,
                                None => inside = false,
                            }
                        }
                        let t = if inside {
                            self.texel(id, image, view, layer, mip, q[0], q[1], q[2])
                        } else {
                            [0; 4]
                        };
                        if int {
                            first_int.get_or_insert(t);
                        } else {
                            for c in 0..4 {
                                acc[c] += w * f32::from_bits(t[c]);
                            }
                        }
                    }
                }
            }
        }
        let out = if int {
            first_int.unwrap_or([0; 4])
        } else {
            acc.map(f32::to_bits)
        };
        if !int {
            self.read
                .lock()
                .unwrap()
                .entry((id, view.format))
                .or_insert_with(Written::new)
                .add(out.map(f32::from_bits));
        }
        out
    }

    fn sample_dref(&self, h: &Handle, coord: &[f32], lod: f32, reference: f32) -> u32 {
        let Some((id, view, image)) = self.view(h) else {
            return 0.0f32.to_bits();
        };
        let sampler = self.sampler(h);
        let compare = sampler.map_or(0, |s| s.compare);
        let compare_texel = |depth: f32| -> f32 {
            let pass = match compare {
                0 => false,
                1 => reference < depth,
                2 => reference == depth,
                3 => reference <= depth,
                4 => reference > depth,
                5 => reference != depth,
                6 => reference >= depth,
                7 => true,
                _ => false,
            };
            if pass { 1.0 } else { 0.0 }
        };
        let (n, arrayed) = Self::axes(view);
        let layer = if arrayed {
            view.base_layer
                + (coord.get(n).copied().unwrap_or(0.0).round().max(0.0) as u32)
                    .min(view.layers.max(1) - 1)
        } else {
            view.base_layer
        };
        let mips = view.mips.max(1);
        let lod = if lod.is_finite() { lod.max(0.0) } else { 0.0 };
        let mip_linear = sampler.is_some_and(|s| s.mip == 1);
        let levels: Vec<(u32, f32)> =
            if mip_linear && lod.fract() > 0.0 && (lod.floor() as u32) + 1 < mips {
                let m = lod.floor() as u32;
                vec![(m, 1.0 - lod.fract()), (m + 1, lod.fract())]
            } else {
                vec![(((lod + 0.5).floor() as u32).min(mips - 1), 1.0)]
            };
        let linear = sampler.is_some_and(|s| s.mag == 1 || s.min == 1);
        let address = sampler.map(|s| s.address).unwrap_or([2; 3]);
        let mut acc = 0.0f32;
        for (m, wm) in levels {
            let mip = view.base_mip + m;
            let (_, extent) = Self::subresource(image, layer, mip);
            let mut axes: Vec<Vec<(i64, f32)>> = Vec::new();
            for k in 0..n {
                let c = coord.get(k).copied().unwrap_or(0.0);
                let c = if c.is_finite() { c } else { 0.0 };
                let size = extent[k] as i64;
                if linear {
                    let u = c * size as f32 - 0.5;
                    let i0 = u.floor();
                    let f = u - i0;
                    axes.push(vec![(i0 as i64, 1.0 - f), (i0 as i64 + 1, f)]);
                } else {
                    axes.push(vec![((c * size as f32).floor() as i64, 1.0)]);
                }
            }
            while axes.len() < 3 {
                axes.push(vec![(0, 1.0)]);
            }
            for &(x, wx) in &axes[0] {
                for &(y, wy) in &axes[1] {
                    for &(z, wz) in &axes[2] {
                        let weight = wx * wy * wz * wm;
                        if weight == 0.0 {
                            continue;
                        }
                        let p = [x, y, z];
                        let mut q = [0i64; 3];
                        let mut inside = true;
                        for k in 0..3 {
                            match wrap(p[k], extent[k] as i64, address[k]) {
                                Some(v) => q[k] = v,
                                None => inside = false,
                            }
                        }
                        let depth = if inside {
                            f32::from_bits(
                                self.texel(id, image, view, layer, mip, q[0], q[1], q[2])[0],
                            )
                        } else {
                            0.0
                        };
                        acc += weight * compare_texel(depth);
                    }
                }
            }
        }
        self.read
            .lock()
            .unwrap()
            .entry((id, view.format))
            .or_insert_with(Written::new)
            .add([acc; 4]);
        acc.to_bits()
    }

    fn fetch(&self, h: &Handle, coord: &[i64], lod: u32) -> [u32; 4] {
        let Some((id, view, image)) = self.view(h) else {
            return [0; 4];
        };
        let (n, arrayed) = Self::axes(view);
        let layer = if arrayed {
            view.base_layer + coord.get(n).copied().unwrap_or(0).max(0) as u32
        } else {
            view.base_layer
        };
        let c = |k: usize| {
            if k < n {
                coord.get(k).copied().unwrap_or(0)
            } else {
                0
            }
        };
        let out = self.texel(
            id,
            image,
            view,
            layer,
            view.base_mip + lod,
            c(0),
            c(1),
            c(2),
        );
        if !is_int(view.format) {
            self.read
                .lock()
                .unwrap()
                .entry((id, view.format))
                .or_insert_with(Written::new)
                .add(out.map(f32::from_bits));
        }
        out
    }

    fn write(&self, h: &Handle, coord: &[i64], t: [u32; 4]) {
        let Some((id, view, image)) = self.view(h) else {
            return;
        };
        self.write_view(id, view, image, coord, t);
    }

    fn gather(&self, h: &Handle, coord: &[f32], component: u32) -> [u32; 4] {
        let Some((id, view, image)) = self.view(h) else {
            return [0; 4];
        };
        let (n, arrayed) = Self::axes(view);
        let layer = if arrayed {
            view.base_layer
                + (coord.get(n).copied().unwrap_or(0.0).round().max(0.0) as u32)
                    .min(view.layers.max(1) - 1)
        } else {
            view.base_layer
        };
        let address = self.sampler(h).map(|s| s.address).unwrap_or([2; 3]);
        let (_, e) = Self::subresource(image, layer, view.base_mip);
        let c = |k: usize| {
            coord
                .get(k)
                .copied()
                .filter(|x| x.is_finite())
                .unwrap_or(0.0)
        };
        let x0 = (c(0) * e[0] as f32 - 0.5).floor() as i64;
        let y0 = (c(1) * e[1] as f32 - 0.5).floor() as i64;
        let at = |x: i64, y: i64| -> u32 {
            match (
                wrap(x, e[0] as i64, address[0]),
                wrap(y, e[1] as i64, address[1]),
            ) {
                (Some(x), Some(y)) => self.texel(id, image, view, layer, view.base_mip, x, y, 0)
                    [component.min(3) as usize],
                _ => 0,
            }
        };
        let out = [
            at(x0, y0 + 1),
            at(x0 + 1, y0 + 1),
            at(x0 + 1, y0),
            at(x0, y0),
        ];
        if !is_int(view.format) {
            self.read
                .lock()
                .unwrap()
                .entry((id, 1000 + component))
                .or_insert_with(Written::new)
                .add(out.map(f32::from_bits));
        } else {
            let v = out.map(|x| x as f32);
            self.read
                .lock()
                .unwrap()
                .entry((id, 2000 + component))
                .or_insert_with(Written::new)
                .add(v);
        }
        out
    }

    fn size(&self, h: &Handle, lod: u32) -> [u32; 3] {
        self.size_of(h, lod)
    }
    fn levels(&self, h: &Handle) -> u32 {
        self.view(h).map_or(0, |(_, view, _)| view.mips)
    }
    fn raw_descriptor(&self, words: &[u32], sampler: bool) -> Option<u32> {
        let mut raw = self.raw.lock().unwrap();
        if let Some(&i) = raw.0.get(words) {
            return Some(i);
        }
        let entry = if sampler {
            Self::raw_sampler(words)
        } else {
            match self.raw_image(words) {
                Some(e) => e,
                None => {
                    if std::env::var("RDC_RAW_DEBUG").is_ok() {
                        eprintln!("raw {:08x?} -> unresolved", words);
                    }
                    self.unsupported.lock().unwrap().insert(format!(
                        "a T# at {:#x} no captured image is bound at",
                        ((words[0] as u64) | ((words[1] as u64 & 0xff) << 32)) << 8
                    ));
                    return None;
                }
            }
        };
        let i = (RAW + raw.1.len() as u64) as u32;
        if std::env::var("RDC_RAW_DEBUG").is_ok() {
            let what = match entry {
                Raw::Image(id, v, im) => format!(
                    "image {id} {:?} fmt {} view fmt {} mips {}+{}",
                    im.extent, im.format, v.format, v.base_mip, v.mips
                ),
                Raw::Sampler(s) => format!("sampler {s:?}"),
            };
            eprintln!("raw {:08x?} -> {what}", words);
        }
        raw.1.push(entry);
        raw.0.insert(words.to_vec(), i);
        Some(i)
    }
}

impl Images {
    // a color attachment write: the view's base mip and layer at (x, y)
    pub fn write_attachment(&self, view_id: u64, x: i64, y: i64, t: [u32; 4]) {
        let f = self.store.frame;
        let Some(view) = f.views.get(&view_id) else {
            return;
        };
        let Some(image) = f.images.get(&view.image) else {
            return;
        };
        let mut v = view.clone();
        v.view_type = 1;
        let v: &'static View = Box::leak(Box::new(v));
        self.write_view(view.image, v, image, &[x, y], t);
    }

    fn write_view(&self, id: u64, view: &View, image: &Image, coord: &[i64], t: [u32; 4]) {
        let Some((bpp, ..)) = format_info(image.format) else {
            self.unsupported
                .lock()
                .unwrap()
                .insert(format!("image format {} (write)", image.format));
            return;
        };
        let (n, arrayed) = Self::axes(view);
        let layer = if arrayed {
            view.base_layer + coord.get(n).copied().unwrap_or(0).max(0) as u32
        } else {
            view.base_layer
        };
        let c = |k: usize| {
            if k < n {
                coord.get(k).copied().unwrap_or(0)
            } else {
                0
            }
        };
        let (off, e) = Self::subresource(image, layer, view.base_mip);
        let (x, y, z) = (c(0), c(1), c(2));
        if x < 0 || y < 0 || z < 0 || x >= e[0] as i64 || y >= e[1] as i64 || z >= e[2] as i64 {
            return;
        }
        let i =
            off + ((z as usize * e[1] as usize + y as usize) * e[0] as usize + x as usize) * bpp;
        self.with_data_mut(id, image, |d| {
            if i + bpp <= d.len() {
                if let Some(j) = self.journal.lock().unwrap().as_mut() {
                    j.push((id, i, d[i..i + bpp].to_vec()));
                }
                encode(view.format, t, &mut d[i..i + bpp]);
            }
        });
        self.touched.lock().unwrap().insert(id);
        let mut w = self.written.lock().unwrap();
        let s = w.entry(id).or_insert_with(Written::new);
        s.offsets.push((i, view.format));
        if is_int(view.format) {
            s.texels += 1;
        } else {
            s.add(t.map(f32::from_bits));
        }
    }

    fn size_of(&self, h: &Handle, lod: u32) -> [u32; 3] {
        let Some((_, view, image)) = self.view(h) else {
            return [0; 3];
        };
        let (_, e) = Self::subresource(image, view.base_layer, view.base_mip + lod);
        let (n, arrayed) = Self::axes(view);
        let mut out = e;
        if arrayed {
            out[n] = view.layers;
        }
        out
    }
}

// the one image state all runs share
pub struct Shared(pub Arc<Images>);

impl ImageAccess for Shared {
    fn sample(&self, h: &Handle, coord: &[f32], lod: f32) -> [u32; 4] {
        self.0.sample(h, coord, lod)
    }
    fn sample_dref(&self, h: &Handle, coord: &[f32], lod: f32, reference: f32) -> u32 {
        self.0.sample_dref(h, coord, lod, reference)
    }
    fn fetch(&self, h: &Handle, coord: &[i64], lod: u32) -> [u32; 4] {
        self.0.fetch(h, coord, lod)
    }
    fn write(&self, h: &Handle, coord: &[i64], t: [u32; 4]) {
        self.0.write(h, coord, t)
    }
    fn size(&self, h: &Handle, lod: u32) -> [u32; 3] {
        self.0.size(h, lod)
    }
    fn gather(&self, h: &Handle, coord: &[f32], component: u32) -> [u32; 4] {
        self.0.gather(h, coord, component)
    }
    fn levels(&self, h: &Handle) -> u32 {
        self.0.levels(h)
    }
    fn raw_descriptor(&self, words: &[u32], sampler: bool) -> Option<u32> {
        self.0.raw_descriptor(words, sampler)
    }
}

thread_local!(static SANITIZE: bool = std::env::var("RDC_SANITIZE").is_ok_and(|v| v == "1"));

thread_local!(static FALLBACK: Option<u64> = std::env::var("RDC_FALLBACK_TEXEL").ok().and_then(|v| u64::from_str_radix(v.trim_start_matches("0x"), 16).ok()));
