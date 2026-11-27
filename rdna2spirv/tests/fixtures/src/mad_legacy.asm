	v_mov_b32 v1, 0
	v_mov_b32 v2, 0x7f800000
	v_mov_b32 v3, 1.5
	v_mad_legacy_f32 v4, v1, v2, v3
	v_mov_b32 v1, 1
	v_mov_b32 v2, 2.0
	v_mov_b32 v3, 0x80000000
	v_mad_legacy_f32 v5, v1, v2, v3
	v_mad_f32 v6, v1, v2, v3
	v_fma_f32 v7, v1, v2, v3
	v_mov_b32 v8, 0x00800000
	v_mov_b32 v9, 0.5
	v_mul_legacy_f32 v10, v8, v9
	v_mul_u32_u24 v11, 20, v0
	buffer_store_dword v4, v11, s[0:3], 0 offen
	buffer_store_dword v5, v11, s[0:3], 0 offen offset:4
	buffer_store_dword v6, v11, s[0:3], 0 offen offset:8
	buffer_store_dword v7, v11, s[0:3], 0 offen offset:12
	buffer_store_dword v10, v11, s[0:3], 0 offen offset:16
	s_endpgm
