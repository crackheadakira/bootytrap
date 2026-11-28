	v_lshrrev_b32 v1, 3, v0
	v_mov_b32 v2, 0
	v_mov_b32 v3, 100
	s_mov_b32 s6, exec_lo
	s_mov_b32 s5, exec_lo
	v_readfirstlane_b32 s4, v1
	v_cmpx_eq_u32 s4, v1
	v_add_nc_u32 v2, s4, v3
	s_andn2_wrexec_b32 s5, s5
	s_cbranch_scc1 -5
	s_mov_b32 exec_lo, s6
	v_lshlrev_b32 v4, 2, v0
	buffer_store_dword v2, v4, s[0:3], 0 offen
	s_endpgm
