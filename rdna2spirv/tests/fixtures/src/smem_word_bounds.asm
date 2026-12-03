; Input V# in s[4:7], scalar offset in s8. Both offsets are dword-aligned separately.
s_buffer_load_dwordx4 s[12:15], s[4:7], s8 offset:0x7
s_buffer_load_dword s16, s[4:7], s8 offset:0xb
s_waitcnt lgkmcnt(0)
v_mov_b32 v1, s12
v_mov_b32 v2, s13
v_mov_b32 v3, s14
v_mov_b32 v4, s15
buffer_store_dwordx4 v[1:4], off, s[0:3], 0
v_mov_b32 v5, s16
buffer_store_dword v5, off, s[0:3], 0 offset:16
s_endpgm
