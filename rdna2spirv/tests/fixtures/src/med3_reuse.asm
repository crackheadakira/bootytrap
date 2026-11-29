v_mov_b32_e32 v1, 0x7f800001
v_mov_b32_e32 v2, 0x7fc00002
v_mov_b32_e32 v3, 0xffc00003
v_mov_b32_e32 v4, 1.0
v_mov_b32_e32 v5, 2.0
v_mov_b32_e32 v6, 4.0
v_med3_f32 v8, v1, v2, v3
v_med3_f32 v9, v1, v5, v4
v_med3_f32 v10, v4, v6, v5
v_lshlrev_b32_e32 v7, 4, v0
buffer_store_dwordx3 v[8:10], v7, s[0:3], 0 offen
s_endpgm
