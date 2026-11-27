	v_mov_b32 v3, 0xabcd1234
	v_mov_b32 v5, 0xdead0000
	v_mov_b32 v6, 0x55550000
	v_mov_b32 v7, 0xffff
	v_mov_b32 v8, 0x77770000
	v_mov_b32 v10, 0x00020001
	v_mov_b32 v11, 0x80014001
	v_mov_b32 v4, 0x11110000
	v_lshrrev_b16 v4, 4, v3
	v_lshrrev_b16_e64 v5, 4, v3
	v_add_nc_u16 v6, v3, v7
	v_add_nc_u16 v8, v3, v7 clamp
	v_pk_lshlrev_b16 v9, v10, v11
	v_mul_u32_u24 v1, 20, v0
	buffer_store_dword v4, v1, s[0:3], 0 offen
	buffer_store_dword v5, v1, s[0:3], 0 offen offset:4
	buffer_store_dword v6, v1, s[0:3], 0 offen offset:8
	buffer_store_dword v8, v1, s[0:3], 0 offen offset:12
	buffer_store_dword v9, v1, s[0:3], 0 offen offset:16
	s_endpgm
