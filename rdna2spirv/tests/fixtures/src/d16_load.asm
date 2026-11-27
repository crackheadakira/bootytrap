	v_mov_b32 v1, 0
	buffer_load_format_d16_xy v2, v1, s[4:7], 0 offen
	buffer_load_format_d16_xy v3, v1, s[8:11], 0 offen
	s_waitcnt vmcnt(0)
	v_lshlrev_b32 v4, 3, v0
	buffer_store_dword v2, v4, s[0:3], 0 offen
	buffer_store_dword v3, v4, s[0:3], 0 offen offset:4
	s_endpgm
