v_mov_b32_e32 v1, 0x80000001
v_mov_b32_e32 v2, 1.0
v_mov_b32_e32 v3, 0x80000000
v_mad_f32 v4, v1, v2, v3
v_mad_f32 v5, v1, v2, v3
v_lshlrev_b32_e32 v6, 3, v0
buffer_store_dwordx2 v[4:5], v6, s[0:3], 0 offen
s_endpgm
