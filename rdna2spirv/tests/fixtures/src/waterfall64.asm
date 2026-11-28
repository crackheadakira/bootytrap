; mattr: +wavefrontsize64
	v_lshrrev_b32 v1, 3, v0
	v_mov_b32 v2, 0
	v_mov_b32 v3, 100
	s_mov_b64 s[6:7], exec
	s_mov_b64 s[8:9], exec
	v_readfirstlane_b32 s4, v1
	v_cmpx_eq_u32 s4, v1
	v_add_nc_u32 v2, s4, v3
	s_andn2_wrexec_b64 s[8:9], s[8:9]
	s_cbranch_scc1 -5
	s_mov_b64 exec, s[6:7]
	v_lshlrev_b32 v4, 2, v0
	buffer_store_dword v2, v4, s[0:3], 0 offen
	s_endpgm
