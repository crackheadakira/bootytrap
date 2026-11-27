	v_mov_b32 v2, 0
	v_mov_b32 v3, 0x3ff80000
	v_cvt_f32_f64 v4, v[2:3]
	v_cvt_f32_f64 v5, -v[2:3]
	v_add_f64 v[6:7], v[2:3], 1.0
	v_sqrt_f64 v[8:9], 4.0
	v_lshlrev_b32 v1, 5, v0
	buffer_store_dword v4, v1, s[0:3], 0 offen
	buffer_store_dword v5, v1, s[0:3], 0 offen offset:4
	buffer_store_dwordx2 v[6:7], v1, s[0:3], 0 offen offset:8
	buffer_store_dwordx2 v[8:9], v1, s[0:3], 0 offen offset:16
	s_endpgm
