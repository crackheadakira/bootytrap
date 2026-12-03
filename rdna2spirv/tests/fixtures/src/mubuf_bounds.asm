; Input V# in s[4:7], index in s8, vector offset in s9 and scalar offset in s10.
v_mov_b32 v1, s8
v_mov_b32 v2, s9
buffer_load_dwordx4 v[4:7], v[1:2], s[4:7], s10 idxen offen offset:4
s_waitcnt vmcnt(0)
buffer_store_dwordx4 v[4:7], off, s[0:3], 0
s_endpgm
