	v_mov_b32 v1, 10
	v_mov_b32 v2, 11
	v_mov_b32 v3, 12
	v_mov_b32 v4, 13
	v_and_b32 v7, 1, v0
	v_readfirstlane_b32 s4, v7
	s_add_u32 m0, s4, 2
	v_movrels_b32 v5, v1
	v_mov_b32 v6, 99
	v_movreld_b32 v1, v6
	v_lshlrev_b32 v8, 3, v0
	buffer_store_dword v5, v8, s[0:3], 0 offen
	buffer_store_dword v3, v8, s[0:3], 0 offen offset:4
	s_endpgm
