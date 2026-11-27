	v_mov_b32 v3, 0x33229100
	v_mov_b32 v4, 0xf766d544
	v_mov_b32 v5, 0x0c0d0703
	v_perm_b32 v6, v4, v3, v5
	v_mov_b32 v5, 0x0b0a0908
	v_perm_b32 v7, v4, v3, v5
	v_lshlrev_b32 v1, 3, v0
	buffer_store_dword v6, v1, s[0:3], 0 offen
	buffer_store_dword v7, v1, s[0:3], 0 offen offset:4
	s_endpgm
