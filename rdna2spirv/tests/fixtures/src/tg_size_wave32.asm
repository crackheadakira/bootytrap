s_bfe_u32 s6, s5, 0x50014
s_and_b32 s7, s5, 0xfc0
s_and_b32 s8, s5, 0x3f
v_lshlrev_b32_e32 v1, 4, v0
v_mov_b32_e32 v2, s6
v_mov_b32_e32 v3, s7
v_mov_b32_e32 v4, s8
buffer_store_dwordx3 v[2:4], v1, s[0:3], 0 offen
s_endpgm
