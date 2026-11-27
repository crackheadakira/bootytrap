; Wave32 divergent loop accumulating a lane mask in an SGPR (s14 |= vcc each iteration), read after the loop.
; Lane i runs (i & 3) + 1 iterations; s14 collects the lanes that reach iteration 3, those with (i & 3) >= 2: 16 lanes.
; Run: VKC_SUBGROUP_SIZE=32 vk_compute_test cs_w32_loop_mask_acc.spv 1 dump
; Expect: out[0..7] = 0 0 16 16 0 0 16 16
v_mbcnt_lo_u32_b32 v0, -1, 0
v_and_b32_e32 v1, 3, v0
v_add_nc_u32_e32 v1, 1, v1
v_mov_b32_e32 v2, 0
s_mov_b32 s10, exec_lo
s_mov_b32 s14, 0
v_add_nc_u32_e32 v2, 1, v2
v_cmp_eq_u32_e32 vcc_lo, 3, v2
s_or_b32 s14, s14, vcc_lo
v_cmp_lt_u32_e32 vcc_lo, v2, v1
s_and_b32 exec_lo, exec_lo, vcc_lo
s_cbranch_execnz -6
s_mov_b32 exec_lo, s10
s_bcnt1_i32_b32 s15, s14
v_cndmask_b32_e64 v5, 0, s15, s14
v_lshlrev_b32_e32 v6, 2, v0
buffer_store_dword v5, v6, s[0:3], 0 offen
s_endpgm
