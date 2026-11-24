//! `Gen._insn`: one instruction. The Python is one ordered if/elif chain of 190 branches (first match wins);
//! `branch` reproduces every condition in that order, and `translate_insn` runs the body of the branch that
//! matched. A branch whose body is not ported yet refuses the program as "not ported (B<n>)".

use super::{Gen, NOOPS, R, unsupported};
use crate::ir::Insn;
use crate::prelude::base_op;

const IMG_SAMPLE: &[&str] = &[
    "image_sample_o",
    "image_sample_lz_o",
    "image_sample_l_o",
    "image_sample_b_o",
    "image_sample_c_lz_o",
    "image_sample_c_o",
    "image_sample_c_b_o",
    "image_sample_cl_o",
    "image_sample_b_cl_o",
    "image_sample_c_cl_o",
    "image_sample_c_b_cl_o",
    "image_sample",
    "image_sample_lz",
    "image_sample_l",
    "image_sample_b",
    "image_sample_c_lz",
    "image_sample_c_l",
    "image_sample_c",
    "image_sample_c_b",
    "image_sample_cl",
    "image_sample_b_cl",
    "image_sample_c_cl",
    "image_sample_c_b_cl",
    "image_sample_d",
    "image_sample_d_cl",
    "image_load",
    "image_gather4_lz",
    "image_gather4_l",
    "image_gather4_lz_o",
    "image_gather4_l_o",
];
const IMG_MISC: &[&str] = &[
    "image_get_resinfo",
    "image_load_mip",
    "image_store",
    "image_atomic_cmpswap",
    "image_atomic_add",
    "image_atomic_and",
    "image_atomic_or",
    "image_atomic_smax",
    "image_atomic_smin",
    "image_atomic_sub",
    "image_atomic_umax",
    "image_atomic_umin",
    "image_atomic_xor",
    "image_atomic_dec",
    "image_atomic_fcmpswap",
    "image_atomic_fmax",
    "image_atomic_fmin",
    "image_atomic_inc",
    "image_atomic_swap",
];
pub const BUFFER_SUB16: &[&str] = &[
    "buffer_load_sbyte_d16",
    "buffer_load_sbyte_d16_hi",
    "buffer_load_short_d16",
    "buffer_load_short_d16_hi",
    "buffer_load_ubyte_d16",
    "buffer_load_ubyte_d16_hi",
    "buffer_store_byte",
    "buffer_store_byte_d16_hi",
    "buffer_store_short",
    "buffer_store_short_d16_hi",
];
pub const BUFFER_SUB: &[&str] = &[
    "buffer_load_sbyte",
    "buffer_load_sshort",
    "buffer_load_ubyte",
    "buffer_load_ushort",
];
pub const GLOBAL_SUB: &[&str] = &[
    "global_load_sbyte_d16",
    "global_load_sbyte_d16_hi",
    "global_load_short_d16",
    "global_load_short_d16_hi",
    "global_load_ubyte_d16",
    "global_load_ubyte_d16_hi",
    "global_store_byte",
    "global_store_byte_d16_hi",
    "global_store_short",
    "global_store_short_d16_hi",
];
pub const EXEC_LOGIC: &[&str] = &[
    "and", "or", "xor", "andn1", "andn2", "orn1", "orn2", "nand", "nor", "xnor",
];
pub const F1: &[&str] = &[
    "v_rcp_f32",
    "v_rsq_f32",
    "v_sqrt_f32",
    "v_exp_f32",
    "v_log_f32",
    "v_floor_f32",
    "v_fract_f32",
    "v_ceil_f32",
    "v_trunc_f32",
];
pub const F2: &[&str] = &[
    "v_add_f32",
    "v_sub_f32",
    "v_mul_f32",
    "v_max_f32",
    "v_min_f32",
];
pub const U2: &[&str] = &[
    "v_add_nc_u32",
    "v_sub_nc_u32",
    "v_and_b32",
    "v_or_b32",
    "v_xor_b32",
    "v_mul_u32_u24",
];
pub const S2: &[&str] = &[
    "s_and_b32",
    "s_or_b32",
    "s_lshl_b32",
    "s_lshr_b32",
    "s_mul_i32",
];
pub const SHIFT_REV: &[&str] = &["v_lshlrev_b32", "v_lshrrev_b32", "v_ashrrev_i32"];
const BUF_STORE_FMT: &[&str] = &[
    "buffer_store_format_x",
    "buffer_store_format_xy",
    "buffer_store_format_xyz",
    "buffer_store_format_xyzw",
    "buffer_store_format_d16_x",
    "buffer_store_format_d16_xy",
    "buffer_store_format_d16_xyz",
    "buffer_store_format_d16_xyzw",
];

fn sw(op: &str, ps: &[&str]) -> bool {
    ps.iter().any(|p| op.starts_with(p))
}

fn ew(op: &str, ps: &[&str]) -> bool {
    ps.iter().any(|p| op.ends_with(p))
}

fn split2(op: &str) -> &str {
    op.split('_').nth(2).unwrap_or("")
}

impl Gen {
    /// The number of the `_insn` branch `ins` takes (1-based, in chain order; 190 = the final refusal).
    pub(super) fn branch(&self, ins: &Insn) -> u16 {
        let op = base_op(&ins.op);
        let a = &ins.args;
        let mods = &ins.mods;
        let is = |xs: &[&str]| xs.contains(&op);
        let t0 = a.first().map_or("", |x| x.tt());
        if NOOPS.contains(&op) || op.starts_with("s_waitcnt") {
            return 1;
        }
        if op == "s_sendmsg" && !a.is_empty() && self.stage == "gs" {
            return 2;
        }
        if op == "s_sendmsg"
            && !a.is_empty()
            && t0.contains("MSG_GS_ALLOC_REQ")
            && self.stage == "ms"
        {
            return 3;
        }
        if op == "s_sendmsg" && !a.is_empty() && t0.contains("MSG_ORDERED_PS_DONE") {
            return 4;
        }
        if is(&["s_setreg_imm32_b32", "s_setreg_b32"]) {
            return 5;
        }
        if op == "s_round_mode" {
            return 6;
        }
        if op == "s_denorm_mode" {
            return 7;
        }
        if op == "s_mov_b32"
            && a[0].k == "special"
            && (t0 == "exec_lo" || t0 == "exec_hi")
            && (t0 == "exec_hi"
                || a[1].k == "imm"
                || a[1].k == "fimm"
                || (a[1].k == "sgpr" && !self.holds_lane_mask(&a[1])))
        {
            return 8;
        }
        if op == "v_mov_b32" || op == "s_mov_b32" {
            return 9;
        }
        if op == "s_mov_b64" {
            return 10;
        }
        if is(&["v_max3_f32", "v_min3_f32"]) {
            return 11;
        }
        if op == "v_and_or_b32" {
            return 12;
        }
        if op == "s_brev_b64" {
            return 13;
        }
        if op == "s_brev_b32" {
            return 14;
        }
        if is(&["s_quadmask_b32", "s_quadmask_b64", "s_bitreplicate_b64_b32"]) {
            return 15;
        }
        if op == "v_cvt_f16_f32" {
            return 16;
        }
        if op == "s_mulk_i32" {
            return 17;
        }
        if op == "v_readfirstlane_b32" {
            return 18;
        }
        if is(IMG_SAMPLE) {
            return 19;
        }
        if is(&["v_sin_f16", "v_cos_f16"]) {
            return 20;
        }
        if is(&[
            "v_pk_add_u16",
            "v_pk_add_i16",
            "v_pk_sub_u16",
            "v_pk_sub_i16",
            "v_pk_mul_lo_u16",
            "v_pk_mad_u16",
            "v_pk_mad_i16",
            "v_pk_max_u16",
            "v_pk_max_i16",
            "v_pk_min_u16",
            "v_pk_min_i16",
        ]) {
            return 21;
        }
        if is(&[
            "v_dot2_i32_i16",
            "v_dot2_u32_u16",
            "v_dot4_u32_u8",
            "v_dot8_i32_i4",
            "v_dot8_u32_u4",
            "v_dot2c_i32_i16",
            "v_dot2c_u32_u16",
            "v_dot4c_u32_u8",
            "v_dot8c_i32_i4",
            "v_dot8c_u32_u4",
        ]) {
            return 22;
        }
        if is(&["v_dot2_f32_f16", "v_dot2c_f32_f16"]) {
            return 23;
        }
        if is(&["v_pk_lshlrev_b16", "v_pk_lshrrev_b16", "v_pk_ashrrev_i16"]) {
            return 24;
        }
        if is(&["v_sin_f32", "v_cos_f32"]) {
            return 25;
        }
        if op == "v_rndne_f32" {
            return 26;
        }
        if is(&["v_madak_f32", "v_madmk_f32"]) {
            return 27;
        }
        if op == "v_bfi_b32" {
            return 28;
        }
        if is(&[
            "v_lshl_or_b32",
            "v_lshl_add_u32",
            "v_add_lshl_u32",
            "v_or3_b32",
            "v_xor3_b32",
            "v_add3_u32",
            "v_and_or_b32_",
        ]) {
            return 29;
        }
        if op == "v_pack_b32_f16" {
            return 30;
        }
        if is(&[
            "v_cmp_class_f32",
            "v_cmpx_class_f32",
            "v_cmp_class_f16",
            "v_cmpx_class_f16",
        ]) {
            return 31;
        }
        if is(&["v_ffbl_b32", "v_ffbh_u32", "s_flbit_i32_b32"])
            || (op == "s_ff1_i32_b32" && !self.holds_lane_mask(&a[1]))
        {
            return 32;
        }
        if is(IMG_MISC) {
            return 33;
        }
        if is(&[
            "v_cubema_f32",
            "v_cubeid_f32",
            "v_cubesc_f32",
            "v_cubetc_f32",
        ]) {
            return 34;
        }
        if is(&["v_mbcnt_lo_u32_b32", "v_mbcnt_hi_u32_b32"]) {
            return 35;
        }
        if op == "v_bfrev_b32" {
            return 36;
        }
        if op == "v_bfm_b32" {
            return 37;
        }
        if is(&[
            "s_bcnt1_i32_b64",
            "s_bcnt1_i32_b32",
            "s_bcnt0_i32_b64",
            "s_bcnt0_i32_b32",
        ]) {
            return 38;
        }
        if is(&["v_add_nc_i32", "v_sub_nc_i32"])
            || (is(&["v_add_nc_u32", "v_sub_nc_u32", "v_subrev_nc_u32"])
                && mods.iter().any(|m| m == "clamp"))
        {
            return 39;
        }
        if op == "v_subrev_nc_u32" {
            return 40;
        }
        if is(&["s_flbit_i32_b64", "s_flbit_i32_i64"]) {
            return 41;
        }
        if is(&[
            "s_ff1_i32_b64",
            "s_ff1_i32_b32",
            "s_ff0_i32_b64",
            "s_ff0_i32_b32",
        ]) {
            return 42;
        }
        if op == "ds_swizzle_b32" {
            return 43;
        }
        if is(&["v_cvt_f64_i32", "v_cvt_f64_u32"]) {
            return 44;
        }
        if is(&["v_trunc_f64", "v_ceil_f64", "v_rndne_f64", "v_floor_f64"]) {
            return 45;
        }
        if is(&[
            "v_add_f64",
            "v_cvt_f32_f64",
            "v_rcp_f64",
            "v_rsq_f64",
            "v_sqrt_f64",
        ]) {
            return 46;
        }
        if is(&["v_cmp_class_f64", "v_cmpx_class_f64"]) {
            return 47;
        }
        if is(&["image_bvh_intersect_ray", "image_bvh64_intersect_ray"]) {
            return 48;
        }
        if op == "s_bfm_b64" && !self.wave64 {
            return 49;
        }
        if op == "s_bfm_b64" {
            return 50;
        }
        if is(&[
            "s_pack_ll_b32_b16",
            "s_pack_lh_b32_b16",
            "s_pack_hh_b32_b16",
        ]) {
            return 51;
        }
        if op == "s_bfm_b32" {
            return 52;
        }
        if op == "ds_bpermute_b32" {
            return 53;
        }
        if op == "ds_permute_b32" {
            return 54;
        }
        if op.starts_with("ds_") && self.stage == "gs" {
            return 55;
        }
        if op.starts_with("ds_") {
            return 56;
        }
        if op == "s_barrier" {
            return 57;
        }
        if op == "v_readlane_b32" {
            return 58;
        }
        if op == "v_writelane_b32" {
            return 59;
        }
        if is(BUFFER_SUB16) {
            return 60;
        }
        if op.starts_with("buffer_store_dword") || is(BUF_STORE_FMT) {
            return 61;
        }
        if is(&["v_permlanex16_b32", "v_permlane16_b32"]) {
            return 62;
        }
        if op.starts_with("buffer_load_dword") {
            return 63;
        }
        if is(BUFFER_SUB) {
            return 64;
        }
        if is(&[
            "buffer_load_format_x",
            "buffer_load_format_xy",
            "buffer_load_format_xyz",
            "buffer_load_format_xyzw",
            "buffer_load_format_d16_x",
            "buffer_load_format_d16_xy",
            "buffer_load_format_d16_xyz",
            "buffer_load_format_d16_xyzw",
        ]) {
            return 65;
        }
        if is(&[
            "tbuffer_load_format_x",
            "tbuffer_load_format_xy",
            "tbuffer_load_format_xyz",
            "tbuffer_load_format_xyzw",
            "tbuffer_load_format_d16_x",
            "tbuffer_load_format_d16_xy",
            "tbuffer_load_format_d16_xyz",
            "tbuffer_load_format_d16_xyzw",
        ]) {
            return 66;
        }
        if is(&[
            "tbuffer_store_format_x",
            "tbuffer_store_format_xy",
            "tbuffer_store_format_xyz",
            "tbuffer_store_format_xyzw",
            "tbuffer_store_format_d16_x",
            "tbuffer_store_format_d16_xy",
            "tbuffer_store_format_d16_xyz",
            "tbuffer_store_format_d16_xyzw",
        ]) {
            return 67;
        }
        if is(&["s_bitset0_b64", "s_bitset1_b64"]) {
            return 68;
        }
        if op == "s_bitset1_b32" {
            return 69;
        }
        if is(&["v_mul_hi_u32_u24", "v_mul_hi_i32_i24"]) {
            return 70;
        }
        if is(&["v_mul_i32_i24", "v_mad_i32_i24"]) {
            return 71;
        }
        if op == "v_lerp_u8" {
            return 72;
        }
        if op == "v_xnor_b32" {
            return 73;
        }
        if op == "v_alignbyte_b32" {
            return 74;
        }
        if op == "v_swap_b32" {
            return 75;
        }
        if op == "s_abs_i32" {
            return 76;
        }
        if is(&["s_sext_i32_i8", "s_sext_i32_i16"]) {
            return 77;
        }
        if is(&["v_ffbh_i32", "s_flbit_i32"]) {
            return 78;
        }
        if sw(op, &["v_cmp_", "v_cmpx_"])
            && ew(op, &["_u64", "_i64"])
            && ["lt", "le", "gt", "ge"].contains(&split2(op))
        {
            return 79;
        }
        if op == "v_alignbit_b32" {
            return 80;
        }
        if is(&["v_lshlrev_b64", "v_lshrrev_b64", "v_ashrrev_i64"]) {
            return 81;
        }
        if op == "v_fmac_f16" {
            return 82;
        }
        if is(&["v_fmamk_f16", "v_fmaak_f16"]) {
            return 83;
        }
        if is(&[
            "v_add_nc_u16",
            "v_sub_nc_u16",
            "v_add_nc_i16",
            "v_sub_nc_i16",
        ]) {
            return 84;
        }
        if is(&[
            "v_lshrrev_b16",
            "v_lshlrev_b16",
            "v_ashrrev_i16",
            "v_add_u16",
            "v_sub_u16",
            "v_mul_lo_u16",
            "v_max_u16",
            "v_min_u16",
            "v_max_i16",
            "v_min_i16",
            "v_add_i16",
            "v_sub_i16",
        ]) {
            return 85;
        }
        if is(&["v_mad_u16", "v_mad_i16"]) {
            return 86;
        }
        if is(&[
            "v_min3_i16",
            "v_min3_u16",
            "v_max3_i16",
            "v_max3_u16",
            "v_med3_i16",
            "v_med3_u16",
        ]) {
            return 87;
        }
        if op == "v_bcnt_u32_b32" {
            return 88;
        }
        if op == "s_bitset0_b32" {
            return 89;
        }
        if is(&["s_min_i32", "s_max_i32"]) {
            return 90;
        }
        if op == "v_fma_f16" {
            return 91;
        }
        if op == "v_pk_fmac_f16" {
            return 92;
        }
        if is(&[
            "v_pk_add_f16",
            "v_pk_mul_f16",
            "v_pk_max_f16",
            "v_pk_min_f16",
            "v_pk_fma_f16",
        ]) {
            return 93;
        }
        if is(&["s_movrels_b32", "s_movrels_b64"]) {
            return 94;
        }
        if op == "v_swaprel_b32" {
            return 95;
        }
        if is(&[
            "v_movrels_b32",
            "v_movreld_b32",
            "v_movrelsd_b32",
            "v_movrelsd_2_b32",
        ]) {
            return 96;
        }
        if is(&["v_med3_f16", "v_min3_f16", "v_max3_f16"]) {
            return 97;
        }
        if is(&["v_qsad_pk_u16_u8", "v_mqsad_pk_u16_u8"]) {
            return 98;
        }
        if is(&[
            "v_sad_u8",
            "v_sad_hi_u8",
            "v_sad_u16",
            "v_sad_u32",
            "v_msad_u8",
        ]) {
            return 99;
        }
        if op == "v_mqsad_u32_u8" {
            return 100;
        }
        if op == "v_xad_u32" {
            return 101;
        }
        if op == "s_not_b64" {
            return 102;
        }
        if is(&[
            "v_rsq_f16",
            "v_rcp_f16",
            "v_sqrt_f16",
            "v_exp_f16",
            "v_log_f16",
            "v_floor_f16",
            "v_fract_f16",
            "v_ceil_f16",
            "v_trunc_f16",
            "v_rndne_f16",
        ]) {
            return 103;
        }
        if op == "v_not_b32" {
            return 104;
        }
        if op == "v_mul_hi_i32" {
            return 105;
        }
        if is(&[
            "v_add_f16",
            "v_sub_f16",
            "v_subrev_f16",
            "v_mul_f16",
            "v_max_f16",
            "v_min_f16",
        ]) {
            return 106;
        }
        if sw(op, &["v_cmp_", "v_cmpx_"])
            && ew(op, &["_u64", "_i64"])
            && ["eq", "ne", "lg"].contains(&split2(op))
        {
            return 107;
        }
        if op == "s_not_b32" {
            return 108;
        }
        if is(&["s_cmp_eq_u64", "s_cmp_lg_u64"]) {
            return 109;
        }
        if op.starts_with("buffer_atomic_") {
            return 110;
        }
        if op == "image_get_lod" {
            return 111;
        }
        if op == "s_addk_i32" {
            return 112;
        }
        if is(&[
            "v_add_co_u32",
            "v_add_co_ci_u32",
            "v_sub_co_u32",
            "v_sub_co_ci_u32",
            "v_subrev_co_u32",
            "v_subrev_co_ci_u32",
        ]) {
            return 113;
        }
        if op == "v_mul_legacy_f32" {
            return 114;
        }
        if is(&["v_mad_legacy_f32", "v_mac_legacy_f32"]) {
            return 115;
        }
        if is(&["v_min3_i32", "v_min3_u32", "v_max3_i32", "v_max3_u32"]) {
            return 116;
        }
        if is(&["v_med3_i32", "v_med3_u32"]) {
            return 117;
        }
        if is(&["v_div_fixup_f16", "v_div_fixup_f64"]) {
            return 118;
        }
        if op.starts_with("s_load_dword") || op.starts_with("s_buffer_load_dword") {
            return 119;
        }
        if is(&["s_memtime", "s_memrealtime"]) {
            return 120;
        }
        if is(&["s_lshl_b64", "s_lshr_b64", "s_ashr_i64"]) {
            return 121;
        }
        if op == "s_ashr_i32" {
            return 122;
        }
        if op.starts_with("global_atomic_") {
            return 123;
        }
        if is(GLOBAL_SUB) {
            return 124;
        }
        if sw(op, &["global_load_dword", "global_store_dword"])
            || is(&[
                "global_load_ushort",
                "global_load_sshort",
                "global_load_ubyte",
                "global_load_sbyte",
            ])
        {
            return 125;
        }
        if is(&["s_add_u32", "s_addc_u32", "s_sub_u32", "s_subb_u32"]) {
            return 126;
        }
        if is(&[
            "s_lshl1_add_u32",
            "s_lshl2_add_u32",
            "s_lshl3_add_u32",
            "s_lshl4_add_u32",
        ]) {
            return 127;
        }
        if op == "s_get_waveid_in_workgroup" {
            return 128;
        }
        if op == "s_getpc_b64" {
            return 129;
        }
        if is(&[
            "s_add_i32",
            "s_sub_i32",
            "s_min_u32",
            "s_max_u32",
            "s_xor_b32",
            "s_andn2_b32",
            "s_cselect_b32",
            "s_orn2_b32",
            "s_nand_b32",
            "s_nor_b32",
            "s_xnor_b32",
        ]) {
            return 130;
        }
        if is(&["s_wqm_b64", "s_wqm_b32"]) {
            return 131;
        }
        if op == "v_fma_mix_f32" {
            return 132;
        }
        if is(&["v_div_fmas_f32", "v_div_fmas_f64"]) {
            return 133;
        }
        if is(&["v_mad_f32", "v_mac_f32"]) {
            return 134;
        }
        if is(&[
            "v_mul_lo_u32",
            "v_min_u32",
            "v_max_u32",
            "v_min_i32",
            "v_max_i32",
        ]) {
            return 135;
        }
        if is(&[
            "v_cvt_f16_u16",
            "v_cvt_f16_i16",
            "v_cvt_u16_f16",
            "v_cvt_i16_f16",
        ]) {
            return 136;
        }
        if is(&["v_cvt_norm_i16_f16", "v_cvt_norm_u16_f16"]) {
            return 137;
        }
        if is(&["v_frexp_mant_f16", "v_frexp_exp_i16_f16", "v_ldexp_f16"]) {
            return 138;
        }
        if op == "v_cvt_f32_f16" {
            return 139;
        }
        if is(&["v_interp_p1_f32", "v_interp_p2_f32", "v_interp_mov_f32"]) {
            return 140;
        }
        if op == "s_movk_i32" {
            return 141;
        }
        if is(&["s_cmov_b32", "s_cmovk_i32"]) {
            return 142;
        }
        if op == "s_cmov_b64" {
            return 143;
        }
        if op.starts_with("v_cmp_") && !op.starts_with("v_cmp_class") {
            return 144;
        }
        if op.starts_with("v_cmpx_") && !op.starts_with("v_cmpx_class") {
            return 145;
        }
        if ew(op, &["_saveexec_b64", "_saveexec_b32"])
            && EXEC_LOGIC.contains(
                &op.get(2..)
                    .unwrap_or("")
                    .split("_saveexec")
                    .next()
                    .unwrap_or(""),
            )
        {
            return 146;
        }
        if is(&[
            "s_andn2_wrexec_b64",
            "s_andn2_wrexec_b32",
            "s_andn1_wrexec_b64",
            "s_andn1_wrexec_b32",
        ]) {
            return 147;
        }
        if is(&["s_bfe_u64", "s_bfe_i64"]) {
            return 148;
        }
        if is(&["s_bfe_u32", "s_bfe_i32"]) {
            return 149;
        }
        if op == "v_perm_b32" {
            return 150;
        }
        if is(&[
            "s_and_b64",
            "s_or_b64",
            "s_xor_b64",
            "s_andn2_b64",
            "s_orn2_b64",
            "s_nand_b64",
            "s_nor_b64",
            "s_xnor_b64",
        ]) {
            return 151;
        }
        if op == "s_cselect_b64" {
            return 152;
        }
        if is(&["v_interp_p1ll_f16", "v_interp_p1lv_f16", "v_interp_p2_f16"]) {
            return 153;
        }
        if op.starts_with("s_cmp_") {
            return 154;
        }
        if op.starts_with("s_cmpk_") {
            return 155;
        }
        if op.starts_with("s_bitcmp") {
            return 156;
        }
        if op == "s_mul_hi_u32" {
            return 157;
        }
        if op == "s_mul_hi_i32" {
            return 158;
        }
        if op == "s_absdiff_i32" {
            return 159;
        }
        if is(&["v_fma_mixlo_f16", "v_fma_mixhi_f16"]) {
            return 160;
        }
        if op == "v_cvt_pk_u8_f32" {
            return 161;
        }
        if op == "v_mul_hi_u32" {
            return 162;
        }
        if is(&["v_cvt_pk_u16_u32", "v_cvt_pk_i16_i32"]) {
            return 163;
        }
        if is(&["v_cvt_pknorm_i16_f32", "v_cvt_pknorm_u16_f32"]) {
            return 164;
        }
        if is(&["v_cvt_pknorm_i16_f16", "v_cvt_pknorm_u16_f16"]) {
            return 165;
        }
        if op == "v_cvt_pkrtz_f16_f32" {
            return 166;
        }
        if op == "v_cvt_off_f32_i4" {
            return 167;
        }
        if op == "v_rcp_iflag_f32" {
            return 168;
        }
        if is(F2) {
            return 169;
        }
        if op == "v_subrev_f32" {
            return 170;
        }
        if is(&[
            "v_fma_f32",
            "v_fmac_f32",
            "v_fmaak_f32",
            "v_fmamk_f32",
            "v_med3_f32",
        ]) {
            return 171;
        }
        if is(F1) {
            return 172;
        }
        if is(&["v_frexp_mant_f32", "v_frexp_exp_i32_f32", "v_ldexp_f32"]) {
            return 173;
        }
        if is(&["v_frexp_mant_f64", "v_frexp_exp_i32_f64"]) {
            return 174;
        }
        if op == "v_div_fixup_f32" {
            return 175;
        }
        if op == "v_ldexp_f64" {
            return 176;
        }
        if is(&["v_cvt_f32_u32", "v_cvt_f32_i32"]) {
            return 177;
        }
        if op.starts_with("v_cvt_f32_ubyte") {
            return 178;
        }
        if is(&["v_cvt_flr_i32_f32", "v_cvt_rpi_i32_f32"]) {
            return 179;
        }
        if is(&["v_cvt_u32_f32", "v_cvt_i32_f32"]) {
            return 180;
        }
        if is(U2) || is(S2) {
            return 181;
        }
        if is(SHIFT_REV) {
            return 182;
        }
        if is(&["v_bfe_u32", "v_bfe_i32"]) {
            return 183;
        }
        if is(&["v_mad_u64_u32", "v_mad_i64_i32"]) {
            return 184;
        }
        if is(&["v_mad_u32_u16", "v_mad_i32_i16"]) {
            return 185;
        }
        if is(&["v_dot4_i32_i8", "v_dot4c_i32_i8"]) {
            return 186;
        }
        if op == "v_mad_u32_u24" {
            return 187;
        }
        if op == "v_cndmask_b32" {
            return 188;
        }
        if op == "exp" {
            return 189;
        }
        190
    }

    pub(super) fn translate_insn(&mut self, ins: &Insn) -> R<()> {
        let op = base_op(&ins.op).to_string();
        let a = &ins.args;
        let b = self.branch(ins);
        match b {
            1 => Ok(()),
            9 => {
                let mut lit = None;
                if op == "s_mov_b32" && a[0].k == "sgpr" && self.desc_cache_ok() {
                    if a[1].k == "imm" {
                        lit = Some((super::ops::int_v(&a[1]) & 0xFFFF_FFFF) as u32);
                    } else if a[1].k == "sgpr" {
                        lit = self.sgpr_imm.get(&a[1].r1()).copied();
                    }
                }
                let v = self.src_u(&a[1])?;
                self.dst(&a[0], v)?;
                if let Some(l) = lit {
                    self.sgpr_imm.insert(a[0].r1(), l);
                }
                Ok(())
            }
            8 => {
                let src = &a[1];
                let konst = match src.k.as_str() {
                    "imm" => Some(super::ops::int_v(src) & 0xFFFF_FFFF),
                    "fimm" => Some(super::ops::f32_bits(src)?),
                    _ => None,
                };
                let val = if konst.is_some() {
                    None
                } else if src.k == "sgpr" {
                    Some(self.mask_src(src, false)?)
                } else {
                    Some(self.src_u(src)?)
                };
                let half = u8::from(a[0].tt() != "exec_lo");
                self.exec_half_write(half, val.as_deref(), konst)
            }
            10 => self.mov64(&a[0], &a[1]),
            190 => unsupported(op),
            _ => unsupported(format!("not ported: {op} (B{b})")),
        }
    }
}
