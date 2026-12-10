// Compute programs translated, validated and run on the interpreter; expected words worked by hand from the RDNA2
// ISA and the rules tools/rdna2spirv.py measured on hardware

mod common;

use victory_shader::hash::HashMap;

use common::{run, translate, translate_with, v_sharp, words_at};
use rdna2spirv::spirv::enums::{Glsl, Op};

const OUT: u64 = 0x1000;

fn out_push() -> Vec<u32> {
    v_sharp(OUT, 0x1000).to_vec()
}

// lane-major: lane i's `per_lane` words at OUT + i * per_lane * 4
fn lanes(mem: &HashMap<u64, u32>, threads: usize, per_lane: usize) -> Vec<Vec<Option<u32>>> {
    (0..threads)
        .map(|i| words_at(mem, OUT + (i * per_lane * 4) as u64, per_lane))
        .collect()
}

#[test]
fn cndmask_modifiers_preserve_nan_bits_without_bitcasts() {
    let m = translate("cndmask_bits", 2, false, 4);
    let mem = run(&m, 2, 32, &out_push(), HashMap::default());
    assert_eq!(
        words_at(&mem, OUT, 2),
        [Some(0xff80_0002), Some(0x7f80_0001)]
    );

    // The modifiers are bit operations on the dword, with no float reinterpretation (one that canonicalised the NaNs
    // would change these bits): the only bitcasts are to a 64-bit integer (the buffer address from its two dwords).
    let u64_types: Vec<u32> = instructions(&m)
        .filter(|op| op[0] & 0xffff == Op::TypeInt.word() && op[2] == 64)
        .map(|op| op[1])
        .collect();
    assert!(
        instructions(&m)
            .filter(|op| op[0] & 0xffff == Op::Bitcast.word())
            .all(|op| u64_types.contains(&op[1])),
        "a bitcast other than an address's"
    );
}

fn instructions(words: &[u32]) -> impl Iterator<Item = &[u32]> {
    let mut code = &words[5..];
    std::iter::from_fn(move || {
        let count = (*code.first()? >> 16) as usize;
        let (inst, rest) = code.split_at(count);
        code = rest;
        Some(inst)
    })
}

#[test]
fn scalar_join_shares_each_predecessor_election() {
    let m = translate("scalar_join", 4, false, 4);
    let mem = run(&m, 4, 32, &out_push(), HashMap::default());
    for lane in lanes(&mem, 4, 2) {
        assert_eq!(lane, [Some(30), Some(40)]);
    }
    let ballots = instructions(&m)
        .filter(|op| op[0] & 0xffff == Op::GroupNonUniformBallot.word())
        .count();
    // Two ballots for EXEC setup and the compare, then one for each incoming edge.
    assert_eq!(ballots, 4);
    let broadcasts = instructions(&m)
        .filter(|op| op[0] & 0xffff == Op::GroupNonUniformBroadcast.word())
        .count();
    assert_eq!(broadcasts, 2);
}

#[test]
fn vcc_join_uses_the_mask_written_by_the_active_lanes() {
    for profile in [false, true] {
        let module =
            rdna2spirv::emit::with_rdna_profile(profile, || translate("vcc_join", 64, true, 4));
        let mem = run(&module, 64, 64, &out_push(), HashMap::default());
        for lane in lanes(&mem, 64, 2) {
            assert_eq!(lane, [Some(0), Some(2)], "RDNA profile: {profile}");
        }
    }
}

#[test]
fn rdna_scalar_join_elects_a_lane_on_the_wave_path_and_matches_portable() {
    let portable = translate("scalar_join", 4, false, 4);
    let rdna = rdna2spirv::emit::with_rdna_profile(true, || translate("scalar_join", 4, false, 4));
    let results = |module| run(module, 4, 32, &out_push(), HashMap::default());
    assert_eq!(results(&portable), results(&rdna));
    // A forward join takes a lane that followed the wave's path, by ballot, in both profiles: no came-from election
    assert_eq!(
        instructions(&rdna)
            .filter(|op| op[0] & 0xffff == Op::GroupNonUniformUMax.word())
            .count(),
        0
    );
    assert!(instructions(&rdna).any(|op| op[0] & 0xffff == Op::CopyObject.word()));
}

#[test]
fn repeated_mad_reuses_operand_flushes_and_preserves_negative_zero() {
    let m = translate("flush_reuse", 4, false, 4);
    let mem = run(&m, 4, 32, &out_push(), HashMap::default());
    for lane in lanes(&mem, 4, 2) {
        assert_eq!(lane, [Some(0x8000_0000); 2]);
    }
    let flushes = instructions(&m)
        .filter(|op| op[0] & 0xffff == Op::ExtInst.word() && op[4] == Glsl::FAbs.word())
        .count();
    // Under the game MODE (DenormFlushToZero 32) the hardware flushes and none is emitted; with
    // RDNA2SPIRV_DENORM32=preserve, three shared input flushes and two intermediate results per MAD
    let preserve = std::env::var("RDNA2SPIRV_DENORM32").is_ok_and(|v| v == "preserve");
    assert_eq!(flushes, if preserve { 7 } else { 0 });
}

#[test]
fn median_shares_minimum_and_nan_tests() {
    let m = translate("med3_reuse", 4, false, 4);
    let mem = run(&m, 4, 32, &out_push(), HashMap::default());
    for lane in lanes(&mem, 4, 4) {
        assert_eq!(
            lane,
            [
                Some(0x7f80_0001),
                Some(0x3f80_0000),
                Some(0x4000_0000),
                None
            ]
        );
    }
    let mins = instructions(&m)
        .filter(|op| op[0] & 0xffff == Op::ExtInst.word() && op[4] == Glsl::NMin.word())
        .count();
    let nans = instructions(&m)
        .filter(|op| op[0] & 0xffff == Op::IsNan.word())
        .count();
    assert_eq!((mins, nans), (9, 6));
}

#[test]
fn wave64_mask_halves_and_partial_buffer_load() {
    let m = translate("wave64_mask_bounds", 64, true, 8);
    let data = 0x2000;
    let mut push = out_push();
    push.extend(v_sharp(data, 4));
    let mem = run(
        &m,
        64,
        64,
        &push,
        HashMap::from_iter([(data, 0x1234), (data + 4, 0x5678)]),
    );
    for (lane, words) in lanes(&mem, 64, 4).iter().enumerate() {
        let selected = if matches!(lane, 31 | 32) { 22 } else { 11 };
        assert_eq!(*words, [Some(0x1234), Some(0), Some(selected), None]);
    }
}

#[test]
fn mubuf_bounds_cover_all_modes_and_offset_overflow() {
    let module = translate("mubuf_bounds", 1, false, 11);
    let base = 0x2000;
    // (mode, swizzle, stride, NUM_RECORDS, index, vector offset, scalar offset, valid dwords)
    let cases = [
        (0, false, 12, 4, 1, 0, 0, 2),
        (0, false, 12, 4, 4, 0, 0, 0),
        (0, false, 12, 4, 1, 0xffff_fff8, 0, 0),
        (0, false, 12, 4, 1, 0xffff_fffc, 0, 3),
        (1, false, 4, 2, 1, 8, 0, 4),
        (1, false, 4, 2, 2, 0, 0, 0),
        (2, false, 0, 1, 0, 24, 0, 4),
        (2, false, 0, 0, 0, 0, 0, 0),
        (3, false, 8, 19, 9, 0, 4, 2),
        (3, false, 8, 0xffff_ffff, 0, 0xffff_fff8, 4, 0),
        (3, false, 8, 32, 1, 4, 0xffff_fffc, 0),
        (3, true, 12, 13, 9, 0, 0, 2),
        (3, true, 12, 13, 9, 0, 4, 0),
        (3, true, 12, 0xffff_ffff, 4, 0, 0xffff_fffc, 0),
        (3, true, 0, 12, 1, 0, 0, 2),
    ];
    for (mode, swizzle, stride, records, index, voffset, soffset, valid) in cases {
        let mut desc = v_sharp(base, records);
        desc[1] |= stride << 16 | u32::from(swizzle) << 31;
        desc[3] = (desc[3] & !(3 << 28)) | (mode << 28);
        let mut push = out_push();
        push.extend(desc);
        push.extend([index, voffset, soffset]);
        let off = voffset.wrapping_add(4);
        let offset = if swizzle {
            // INDEX_STRIDE=0: eight interleaved records, four bytes per element.
            (index / 8 * stride + off / 4 * 4)
                .wrapping_mul(8)
                .wrapping_add(index % 8 * 4 + off % 4)
        } else {
            (index * stride).wrapping_add(off)
        };
        let addr = base + u64::from(offset.wrapping_add(soffset));
        let mem = (0..4)
            .map(|i| (addr + 4 * u64::from(i), 0x1234 + i))
            .collect();
        let mem = run(&module, 1, 32, &push, mem);
        let expected = (0..4)
            .map(|i| Some(if i < valid { 0x1234 + i } else { 0 }))
            .collect::<Vec<_>>();
        assert_eq!(
            words_at(&mem, OUT, 4),
            expected,
            "mode={mode} swizzle={swizzle} {records:#x} index={index} {off:#x} {soffset:#x}"
        );
    }
}

#[test]
fn smem_bounds_align_offsets_and_preserve_limits_above_four_gib() {
    let module = translate("smem_word_bounds", 1, false, 9);
    // Both scalar loads use the same V#. Its extended product is computed just once.
    assert_eq!(
        instructions(&module)
            .filter(|op| op[0] & 0xffff == Op::UMulExtended.word())
            .count(),
        1
    );
    let base = 0x2000;
    let cases = [
        (0, 0, 0),
        (0, 15, 3),
        (0, 16, 3),
        (0, 17, 7),
        (3, 5, 0),
        (4, 0x4000_0000, 0xffff_fffc),
        (4, 0x4000_0002, 0xffff_fffc),
        (16, 0x4000_0000, 0xffff_fffc),
        (0x3fff, u32::MAX, 0xffff_fff8),
    ];
    for (stride, records, soffset) in cases {
        let mut desc = v_sharp(base, records);
        desc[0] |= 3; // The descriptor base is aligned separately from both offsets.
        desc[1] |= stride << 16;
        let mut push = out_push();
        push.extend(desc);
        push.push(soffset);
        let offset = u64::from(soffset & !3) + 4;
        let limit = u64::from(records) * u64::from(stride.max(1));
        let input = (0..4)
            .map(|i| (base + offset + u64::from(i) * 4, 0x1234 + i))
            .collect();
        let mem = run(&module, 1, 32, &push, input);
        let mut expected = (0..4)
            .map(|i| {
                Some(if offset + u64::from(i + 1) * 4 <= limit {
                    0x1234 + i
                } else {
                    0
                })
            })
            .collect::<Vec<_>>();
        expected.push(expected[1]);
        assert_eq!(
            words_at(&mem, OUT, 5),
            expected,
            "stride={stride} {records:#x} {soffset:#x}"
        );
    }
}

#[test]
fn perm_b32_bytes_signs_and_constants() {
    let m = translate("perm", 4, false, 4);
    let mem = run(&m, 4, 32, &out_push(), HashMap::default());
    // {src0, src1} = 0xf766d544_33229100. 0x0c0d0703: byte 3 of src1, byte 7 (src0's top), 0xff, 0x00.
    // 0x0b0a0908: the sign bits 15, 31, 47, 63 = 1, 0, 1, 1
    for l in lanes(&mem, 4, 2) {
        assert_eq!(l, [Some(0x00ff_f733), Some(0xffff_00ff)]);
    }
}

#[test]
fn ds_swizzle_swap_quad_perm_broadcast() {
    let m = translate("swizzle", 32, false, 4);
    let mem = run(&m, 32, 32, &out_push(), HashMap::default());
    for (i, l) in lanes(&mem, 32, 3).iter().enumerate() {
        let i = i as u32;
        let want = [
            (i ^ 1) + 100,
            ((i & !3) | (3 - (i & 3))) + 100,
            ((i & !3) | 1) + 100,
        ];
        assert_eq!(*l, want.map(Some), "lane {i}");
    }
}

#[test]
fn legacy_mad_and_denormal_flush() {
    let m = translate("mad_legacy", 2, false, 4);
    let mem = run(&m, 2, 32, &out_push(), HashMap::default());
    for l in lanes(&mem, 2, 5) {
        // legacy 0 * inf = 0; then 1e-45 * 2 + -0 flushes to +0 through v_mad_legacy and v_mad (operands, product
        // and sum flush), and through v_fma too under the game MODE (denorm32 = 0, DenormFlushToZero 32; the
        // denormal 2 only with RDNA2SPIRV_DENORM32=preserve); v_mul_legacy FLT_MIN * 0.5 flushes its subnormal product
        let preserve = std::env::var("RDNA2SPIRV_DENORM32").is_ok_and(|v| v == "preserve");
        let fma = if preserve { 2 } else { 0 };
        assert_eq!(l, [Some(0x3fc0_0000), Some(0), Some(0), Some(fma), Some(0)]);
    }
}

#[test]
fn int16_halves_clamp_and_packed_shift() {
    let m = translate("int16", 2, false, 4);
    let mem = run(&m, 2, 32, &out_push(), HashMap::default());
    for l in lanes(&mem, 2, 5) {
        // VOP3 16-bit results keep the high half; 0x1234 + 0xffff wraps to 0x1233 or clamps to 0xffff;
        // packed: 0x4001 << 1, 0x8001 << 2 (wrapped)
        assert_eq!(
            l,
            [
                Some(0x1111_0123),
                Some(0xdead_0123),
                Some(0x5555_1233),
                Some(0x7777_ffff),
                Some(0x0004_8002)
            ]
        );
    }
}

#[test]
fn sin_cos_in_turns_exact_points() {
    let m = translate("sincos", 1, false, 4);
    let mem = run(&m, 1, 32, &out_push(), HashMap::default());
    // sin 0.25 = 1, sin 0.5 = +0 and cos 0.25 = +0 exactly, 1000.25 turns reduced to 0.25 first
    assert_eq!(
        lanes(&mem, 1, 4)[0],
        [Some(0x3f80_0000), Some(0), Some(0), Some(0x3f80_0000)]
    );
}

#[test]
fn d16_typed_loads_narrow_and_saturate() {
    let m = translate("d16_load", 2, false, 12);
    let mut push = out_push();
    let fmt = |code: u32| 0x3100_0000 | code << 12 | 0xfac;
    let unorm = [0x2000, 0, 0x100, fmt(23)];
    let uint = [0x3000, 0, 0x100, fmt(27)];
    push.extend(unorm);
    push.extend(uint);
    let mut mem = HashMap::default();
    mem.insert(0x2000, 0x8000_ffaf);
    mem.insert(0x3000, 0x0005_ffff);
    let mem = run(&m, 2, 32, &push, mem);
    for l in lanes(&mem, 2, 2) {
        // UNORM16 0xffaf is 65455/65535, an f16 halfway point the hardware rounds down (0x3bfd, not 0x3bfe);
        // 0x8000 is 0.5 + 2^-17 -> 0x3800. UINT16 halves pass unchanged
        assert_eq!(l, [Some(0x3800_3bfd), Some(0x0005_ffff)]);
    }
}

#[test]
fn movrels_movreld_through_m0() {
    let m = translate("movrel", 2, false, 4);
    let mem = run(&m, 2, 32, &out_push(), HashMap::default());
    // M0 = 2 (lane 0 is the first lane): v5 = v[1 + 2] = 12, then v[1 + 2] = 99
    for l in lanes(&mem, 2, 2) {
        assert_eq!(l, [Some(12), Some(99)]);
    }
}

#[test]
fn f64_convert_add_sqrt() {
    let m = translate("f64", 2, false, 4);
    let mem = run(&m, 2, 32, &out_push(), HashMap::default());
    // 1.5 -> f32 (and negated); 1.5 + the f64 inline 1.0 = 2.5; sqrt of the f64 inline 4.0 = 2.0
    for l in lanes(&mem, 2, 8).iter() {
        assert_eq!(
            l[..6],
            [
                Some(0x3fc0_0000),
                Some(0xbfc0_0000),
                Some(0),
                Some(0x4004_0000),
                Some(0),
                Some(0x4000_0000)
            ]
        );
    }
}

#[test]
fn f16_unary_hardware_edges() {
    let m = translate("f16_unary", 2, false, 4);
    let mem = run(&m, 2, 32, &out_push(), HashMap::default());
    // rcp(+0) = +inf, rcp(-0) = -inf, sqrt(-1) = the negative quiet NaN 0xfe00; floor 1.5 = 1, trunc -1.5 = -1,
    // rndne 1.5 = 2; fract(+inf) = 0xfe00; fract of the smallest negative denormal rounds to 1 and becomes 0x3bff
    for l in lanes(&mem, 2, 8) {
        assert_eq!(
            l,
            [
                0x7c00, 0xfc00, 0xfe00, 0x3c00, 0xbc00, 0x4000, 0xfe00, 0x3bff
            ]
            .map(Some)
        );
    }
}

// A descriptor-style waterfall: each round takes the first lane's key, runs the lanes with that key and drops them
// from the loop; a lane that had its turn leaves, so the next round's first lane is a new key
#[test]
fn waterfall_drops_lanes_after_their_round() {
    for (name, wave64, threads, subgroup) in [
        ("waterfall", false, 32, 32),
        ("waterfall64", true, 32, 64),
        ("waterfall64", true, 64, 64),
    ] {
        let m = translate(name, threads, wave64, 4);
        let mem = run(&m, threads, subgroup, &out_push(), HashMap::default());
        for (i, l) in lanes(&mem, threads as usize, 1).iter().enumerate() {
            assert_eq!(
                *l,
                [Some(100 + (i as u32 >> 3))],
                "{name} {threads} lane {i}"
            );
        }
    }
}

// A DispatchX with USE_THREAD_DIMENSIONS launches only the threads it names: past the count in push dword 36 a lane
// returns at entry, stores nothing and is not in EXEC for the others
#[test]
fn thread_limit_runs_a_partial_group() {
    for (name, wave64, subgroup) in [("waterfall", false, 32), ("waterfall64", true, 64)] {
        let m = translate(name, 32, wave64, 4);
        let mut push = out_push();
        push.resize(40, 0);
        push[36] = 20;
        let mem = run(&m, 32, subgroup, &push, HashMap::default());
        for (i, l) in lanes(&mem, 32, 1).iter().enumerate() {
            let want = (i < 20).then_some(100 + (i as u32 >> 3));
            assert_eq!(*l, [want], "{name} lane {i}");
        }
    }
}

#[test]
fn scalar_constants_survive_swaps_spills_and_joins() {
    let m = translate("known_scalar", 4, false, 4);
    let mem = run(&m, 4, 32, &out_push(), HashMap::default());
    for lane in lanes(&mem, 4, 2) {
        assert_eq!(lane, [Some(1), Some(7)]);
    }
    let first_lane = instructions(&m)
        .filter(|op| op[0] & 0xffff == Op::GroupNonUniformBroadcastFirst.word())
        .count();
    // s11 and s9 after the join are constants, not reloads (10 without known.rs)
    assert_eq!(first_lane, 8);
}

// 64 threads in wave32: each half reads its own wave index from [24:20] and [11:6], the wave count from [5:0]
#[test]
fn tg_size_wave_index_in_both_fields() {
    let m = translate_with("tg_size_wave32", 64, false, 4, true);
    let mem = run(&m, 64, 32, &out_push(), HashMap::default());
    for (i, lane) in lanes(&mem, 64, 4).iter().enumerate() {
        let wave = (i / 32) as u32;
        assert_eq!(
            lane[..3],
            [Some(wave), Some(wave << 6), Some(2)],
            "lane {i}"
        );
    }
}
