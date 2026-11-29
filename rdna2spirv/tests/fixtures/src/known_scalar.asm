s_mov_b32 s8, 5
s_bitcmp0_b32 s8, 1
s_cbranch_scc0 21
s_mov_b32 s9, src_scc
s_mov_b32 s10, 7
s_xor_b32 s9, s9, s10
s_xor_b32 s10, s9, s10
s_xor_b32 s9, s9, s10
v_writelane_b32 v4, s10, 8
s_mov_b32 s10, 0
v_readlane_b32 s11, v4, 8
v_cmp_eq_u32_e32 vcc_lo, 0, v0
s_and_saveexec_b32 s6, vcc_lo
s_cbranch_execz 1
s_mov_b32 s12, 3
s_mov_b32 exec_lo, s6
v_mov_b32_e32 v2, s11
v_mov_b32_e32 v3, s9
v_lshlrev_b32_e32 v1, 3, v0
buffer_store_dwordx2 v[2:3], v1, s[0:3], 0 offen
s_endpgm
s_endpgm
