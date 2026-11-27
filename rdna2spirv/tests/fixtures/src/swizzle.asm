	v_mul_u32_u24 v1, 12, v0
	v_add_nc_u32 v2, 100, v0
	ds_swizzle_b32 v3, v2 offset:swizzle(SWAP,1)
	ds_swizzle_b32 v4, v2 offset:swizzle(QUAD_PERM,3,2,1,0)
	ds_swizzle_b32 v5, v2 offset:swizzle(BROADCAST,4,1)
	s_waitcnt lgkmcnt(0)
	buffer_store_dword v3, v1, s[0:3], 0 offen
	buffer_store_dword v4, v1, s[0:3], 0 offen offset:4
	buffer_store_dword v5, v1, s[0:3], 0 offen offset:8
	s_endpgm
