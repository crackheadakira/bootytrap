s_mov_b32 s4, 10
s_mov_b32 s5, 20
v_cmp_eq_u32_e32 vcc_lo, 0, v0
s_and_saveexec_b32 s6, vcc_lo
s_cbranch_execz 2
s_mov_b32 s4, 30
s_mov_b32 s5, 40
s_mov_b32 exec_lo, s6
v_mov_b32_e32 v2, s4
v_mov_b32_e32 v3, s5
v_lshlrev_b32_e32 v1, 3, v0
buffer_store_dwordx2 v[2:3], v1, s[0:3], 0 offen
s_endpgm
