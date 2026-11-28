// Compute programs translated, validated and run on the interpreter; expected words worked by hand from the RDNA2
// ISA and the rules tools/rdna2spirv.py measured on hardware

mod common;

use std::collections::HashMap;

use common::{run, translate, v_sharp, words_at};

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
fn perm_b32_bytes_signs_and_constants() {
    let m = translate("perm", 4, false, 4);
    let mem = run(&m, 4, 32, &out_push(), HashMap::new());
    // {src0, src1} = 0xf766d544_33229100. 0x0c0d0703: byte 3 of src1, byte 7 (src0's top), 0xff, 0x00.
    // 0x0b0a0908: the sign bits 15, 31, 47, 63 = 1, 0, 1, 1
    for l in lanes(&mem, 4, 2) {
        assert_eq!(l, [Some(0x00ff_f733), Some(0xffff_00ff)]);
    }
}

#[test]
fn ds_swizzle_swap_quad_perm_broadcast() {
    let m = translate("swizzle", 32, false, 4);
    let mem = run(&m, 32, 32, &out_push(), HashMap::new());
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
    let mem = run(&m, 2, 32, &out_push(), HashMap::new());
    for l in lanes(&mem, 2, 5) {
        // legacy 0 * inf = 0; then 1e-45 * 2 + -0 flushes to +0 through v_mad_legacy and v_mad (operands, product
        // and sum flush), not through v_fma; v_mul_legacy FLT_MIN * 0.5 flushes its subnormal product
        assert_eq!(l, [Some(0x3fc0_0000), Some(0), Some(0), Some(2), Some(0)]);
    }
}

#[test]
fn int16_halves_clamp_and_packed_shift() {
    let m = translate("int16", 2, false, 4);
    let mem = run(&m, 2, 32, &out_push(), HashMap::new());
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
    let mem = run(&m, 1, 32, &out_push(), HashMap::new());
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
    let mut mem = HashMap::new();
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
    let mem = run(&m, 2, 32, &out_push(), HashMap::new());
    // M0 = 2 (lane 0 is the first lane): v5 = v[1 + 2] = 12, then v[1 + 2] = 99
    for l in lanes(&mem, 2, 2) {
        assert_eq!(l, [Some(12), Some(99)]);
    }
}

#[test]
fn f64_convert_add_sqrt() {
    let m = translate("f64", 2, false, 4);
    let mem = run(&m, 2, 32, &out_push(), HashMap::new());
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
    let mem = run(&m, 2, 32, &out_push(), HashMap::new());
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
        let mem = run(&m, threads, subgroup, &out_push(), HashMap::new());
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
        let mem = run(&m, 32, subgroup, &push, HashMap::new());
        for (i, l) in lanes(&mem, 32, 1).iter().enumerate() {
            let want = (i < 20).then_some(100 + (i as u32 >> 3));
            assert_eq!(*l, [want], "{name} lane {i}");
        }
    }
}
