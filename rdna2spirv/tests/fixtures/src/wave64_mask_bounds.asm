; mattr: +wavefrontsize64
s_mov_b32 vcc_lo, 0x80000000
s_mov_b32 vcc_hi, 1
v_cndmask_b32_e64 v3, 11, 22, vcc
buffer_load_dwordx2 v[4:5], off, s[4:7], 0
s_waitcnt vmcnt(0)
v_lshlrev_b32_e32 v1, 4, v0
buffer_store_dwordx2 v[4:5], v1, s[0:3], 0 offen
buffer_store_dword v3, v1, s[0:3], 0 offen offset:8
s_endpgm
