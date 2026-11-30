//! The FSSM header fields the translator reads (`tools/fssm_header.py`): the pixel-input table at 0x138 and the
//! wave-size flag at 0xD4. The format notes are in that file's docstring.

pub const MAGIC: &[u8; 4] = b"FSSM";
pub const TABLE_OFFSET: usize = 0x138;
pub const RECORD_SIZE: usize = 8;
pub const RECORD_KIND: u8 = 6;
pub const OUTPUT_TABLE_OFFSET: usize = 0x1DC;
pub const OUTPUT_RECORD_SIZE: usize = 6;
pub const FLAG_FP16: u8 = 0x10;
pub const READ_MASK: u8 = 0x03;
/// v_interp_mov_f32: a flat input.
pub const READ_MOV: u8 = 0x01;
/// v_interp_p1/p2 and the f16 forms: interpolated with the v0/v1 pair.
pub const READ_INTERP: u8 = 0x02;
pub const WAVE_FLAGS_OFFSET: usize = 0xD4;
pub const FLAG_WAVE32: u32 = 0x20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelInput {
    pub semantic: u8,
    pub mask: u8,
    pub index: u8,
    pub slot: u8,
    pub flags: u8,
}

/// The pixel-input records in table order; empty when the byte at 0x138 is not 6 or the blob is too short.
pub fn pixel_inputs(blob: &[u8]) -> Vec<PixelInput> {
    let mut out = Vec::new();
    let mut offset = TABLE_OFFSET;
    while offset + RECORD_SIZE <= blob.len() && blob[offset] == RECORD_KIND {
        let r = &blob[offset..offset + RECORD_SIZE];
        out.push(PixelInput {
            semantic: r[1],
            mask: r[2],
            index: r[3],
            slot: r[6],
            flags: r[7],
        });
        offset += RECORD_SIZE;
    }
    out
}

/// The vertex/mesh output table at 0x1DC: 6-byte records (kind 6, 7 a clip and 8 a cull distance register), byte 1
/// the output register, byte 2 the param it is exported to. The console links PS inputs to params by register.
pub fn param_registers(blob: &[u8]) -> Vec<(u32, u32)> {
    let mut out = Vec::new();
    if blob.len() < 4 || &blob[..4] != MAGIC {
        return out;
    }
    let mut offset = OUTPUT_TABLE_OFFSET;
    while offset + OUTPUT_RECORD_SIZE <= blob.len() && matches!(blob[offset], 6..=8) {
        out.push((u32::from(blob[offset + 2]), u32::from(blob[offset + 1])));
        offset += OUTPUT_RECORD_SIZE;
    }
    out
}

/// (count, fp16_mask): bit i of the mask is set when table position i is 16-bit.
pub fn interpolants(blob: &[u8]) -> (usize, u128) {
    let inputs = pixel_inputs(blob);
    let mut mask = 0u128;
    for (position, entry) in inputs.iter().enumerate() {
        if entry.flags & FLAG_FP16 != 0 && position < 128 {
            mask |= 1 << position;
        }
    }
    (inputs.len(), mask)
}

/// The read method (flags bits 0-1) of each pixel input, in table order.
pub fn read_methods(blob: &[u8]) -> Vec<u8> {
    pixel_inputs(blob)
        .iter()
        .map(|e| e.flags & READ_MASK)
        .collect()
}

/// The compiled wave size from u32[0xD4] bit 5 (set = wave32), None when the blob is shorter than 0xD8 bytes or
/// lacks the magic.
pub fn wave_size(blob: &[u8]) -> Option<u32> {
    if blob.len() < WAVE_FLAGS_OFFSET + 4 || &blob[..4] != MAGIC {
        return None;
    }
    let flags = u32::from_le_bytes(
        blob[WAVE_FLAGS_OFFSET..WAVE_FLAGS_OFFSET + 4]
            .try_into()
            .unwrap(),
    );
    Some(if flags & FLAG_WAVE32 != 0 { 32 } else { 64 })
}
