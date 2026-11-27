	v_mov_b32 v1, 0.25
	v_mov_b32 v2, 0.5
	v_mov_b32 v3, 0x447a1000
	v_sin_f32 v4, v1
	v_sin_f32 v5, v2
	v_cos_f32 v6, v1
	v_sin_f32 v7, v3
	v_lshlrev_b32 v8, 4, v0
	buffer_store_dword v4, v8, s[0:3], 0 offen
	buffer_store_dword v5, v8, s[0:3], 0 offen offset:4
	buffer_store_dword v6, v8, s[0:3], 0 offen offset:8
	buffer_store_dword v7, v8, s[0:3], 0 offen offset:12
	s_endpgm
