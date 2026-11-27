; 64-bit image atomics (dmask 0x3, two data registers) on a 2D r64 uint image: umax, smax, umin and add.
; RDNA2 ISA (MIMG): with dmask 0x3 the atomic works on the whole 64-bit texel, the data pair low dword first, and
; with glc returns the previous texel in the pair. Through Vulkan that is an R64_UINT storage view of the image
; (VK_EXT_shader_image_atomic_int64), set 0 binding 26. Only thread 0 is on.
; Run: vk_store_test cs_imgatomic64.spv words
; The tool binds an 8x8 r64 uint image at binding 26, behind the uint image's T# (0x2000...), filled with
; M = (i << 32) | (300 + i) at texel i = 8y + x. Case c uses texel c and stores the pair it gets back (the old texel)
; into sint texels 2c (low) and 2c + 1 (high), i = 8y + x. Every case's data differs from M in the high dword, so an atomic on
; the low dword alone gives other words.
;    c  op    data (hi:lo)             M (hi:lo)           r64 texel c afterwards        sint 2c, 2c+1
;    0  umax  0x00000001:0x00000000    0x00000000:0x12c    0x00000001:0x00000000          0x12c, 0
;    1  umax  0x00000000:0xffffffff    0x00000001:0x12d    0x00000001:0x0000012d          0x12d, 1
;    2  smax  0xffffffff:0xffffffff    0x00000002:0x12e    0x00000002:0x0000012e (-1 <)   0x12e, 2
;    3  umin  0x00000000:0x00000005    0x00000003:0x12f    0x00000000:0x00000005          0x12f, 3
;    4  add   0x00000000:0xffffffff    0x00000004:0x130    0x00000005:0x0000012f (carry)  0x130, 4
s_mov_b32 s16, 0x2000
s_mov_b32 s17, 0x1400000
s_mov_b32 s18, 0x22
s_mov_b32 s19, 0x22
s_mov_b32 s20, 0x22
s_mov_b32 s21, 0x22
s_mov_b32 s22, 0x22
s_mov_b32 s23, 0x22
s_mov_b32 s24, 0x3000
s_mov_b32 s25, 0x1500000
s_mov_b32 s26, 0x33
s_mov_b32 s27, 0x33
s_mov_b32 s28, 0x33
s_mov_b32 s29, 0x33
s_mov_b32 s30, 0x33
s_mov_b32 s31, 0x33
v_cmpx_eq_u32_e32 0, v0
v_mov_b32_e32 v2, 0
v_mov_b32_e32 v6, 0
v_mov_b32_e32 v1, 0
v_mov_b32_e32 v3, 0
v_mov_b32_e32 v4, 1
image_atomic_umax v[3:4], v[1:2], s[16:23] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm glc
s_waitcnt vmcnt(0)
v_mov_b32_e32 v5, 0
image_store v3, v[5:6], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
v_mov_b32_e32 v5, 1
image_store v4, v[5:6], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
v_mov_b32_e32 v1, 1
v_mov_b32_e32 v3, -1
v_mov_b32_e32 v4, 0
image_atomic_umax v[3:4], v[1:2], s[16:23] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm glc
s_waitcnt vmcnt(0)
v_mov_b32_e32 v5, 2
image_store v3, v[5:6], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
v_mov_b32_e32 v5, 3
image_store v4, v[5:6], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
v_mov_b32_e32 v1, 2
v_mov_b32_e32 v3, -1
v_mov_b32_e32 v4, -1
image_atomic_smax v[3:4], v[1:2], s[16:23] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm glc
s_waitcnt vmcnt(0)
v_mov_b32_e32 v5, 4
image_store v3, v[5:6], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
v_mov_b32_e32 v5, 5
image_store v4, v[5:6], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
v_mov_b32_e32 v1, 3
v_mov_b32_e32 v3, 5
v_mov_b32_e32 v4, 0
image_atomic_umin v[3:4], v[1:2], s[16:23] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm glc
s_waitcnt vmcnt(0)
v_mov_b32_e32 v5, 6
image_store v3, v[5:6], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
v_mov_b32_e32 v5, 7
image_store v4, v[5:6], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
v_mov_b32_e32 v1, 4
v_mov_b32_e32 v3, -1
v_mov_b32_e32 v4, 0
image_atomic_add v[3:4], v[1:2], s[16:23] dmask:0x3 dim:SQ_RSRC_IMG_2D unorm glc
s_waitcnt vmcnt(0)
v_mov_b32_e32 v5, 0
v_mov_b32_e32 v6, 1
image_store v3, v[5:6], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
v_mov_b32_e32 v5, 1
image_store v4, v[5:6], s[24:31] dmask:0x1 dim:SQ_RSRC_IMG_2D unorm
s_endpgm
