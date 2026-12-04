; mattr: +wavefrontsize64
s_mov_b64 vcc, -1
v_cmp_ne_u32_e64 s[4:5], 0, v0
s_and_saveexec_b64 s[6:7], s[4:5]
s_cbranch_execz 1
v_cmp_eq_u32_e32 vcc, 33, v0
s_and_b64 s[4:5], vcc, exec
s_mov_b64 exec, s[6:7]
v_mov_b32_e32 v2, s4
v_mov_b32_e32 v3, s5
v_lshlrev_b32_e32 v1, 3, v0
buffer_store_dwordx2 v[2:3], v1, s[0:3], 0 offen
s_endpgm
