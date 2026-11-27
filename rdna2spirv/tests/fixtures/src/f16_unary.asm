	v_mov_b32 v1, 0
	v_mov_b32 v2, 0x8000
	v_mov_b32 v3, 0xbc00
	v_mov_b32 v4, 0x3e00
	v_mov_b32 v5, 0xbe00
	v_mov_b32 v6, 0x7c00
	v_mov_b32 v7, 0x8001
	v_mov_b32 v10, 0
	v_mov_b32 v11, 0
	v_mov_b32 v12, 0
	v_mov_b32 v13, 0
	v_mov_b32 v14, 0
	v_mov_b32 v15, 0
	v_mov_b32 v16, 0
	v_mov_b32 v17, 0
	v_rcp_f16 v10, v1
	v_rcp_f16 v11, v2
	v_sqrt_f16 v12, v3
	v_floor_f16 v13, v4
	v_trunc_f16 v14, v5
	v_rndne_f16 v15, v4
	v_fract_f16 v16, v6
	v_fract_f16 v17, v7
	v_lshlrev_b32 v20, 5, v0
	buffer_store_dword v10, v20, s[0:3], 0 offen
	buffer_store_dword v11, v20, s[0:3], 0 offen offset:4
	buffer_store_dword v12, v20, s[0:3], 0 offen offset:8
	buffer_store_dword v13, v20, s[0:3], 0 offen offset:12
	buffer_store_dword v14, v20, s[0:3], 0 offen offset:16
	buffer_store_dword v15, v20, s[0:3], 0 offen offset:20
	buffer_store_dword v16, v20, s[0:3], 0 offen offset:24
	buffer_store_dword v17, v20, s[0:3], 0 offen offset:28
	s_endpgm
