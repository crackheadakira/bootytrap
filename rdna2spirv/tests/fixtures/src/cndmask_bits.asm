v_mov_b32_e32 v3, 0xff800001
v_mov_b32_e32 v4, 0x7f800002
v_cmp_eq_u32_e32 vcc_lo, 0, v0
v_cndmask_b32_e64 v6, |v3|, -v4, vcc_lo
v_lshlrev_b32_e32 v1, 2, v0
buffer_store_dword v6, v1, s[0:3], 0 offen
s_endpgm
