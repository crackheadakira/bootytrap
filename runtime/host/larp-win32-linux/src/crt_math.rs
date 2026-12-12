use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};

const FP_INFINITE: i16 = 1;
const FP_NAN: i16 = 2;
const FP_NORMAL: i16 = -1;
const FP_SUBNORMAL: i16 = -2;
const FP_ZERO: i16 = 0;

const _FPCLASS_SNAN: i32 = 0x0001;
const _FPCLASS_QNAN: i32 = 0x0002;
const _FPCLASS_NINF: i32 = 0x0004;
const _FPCLASS_NN: i32 = 0x0008;
const _FPCLASS_ND: i32 = 0x0010;
const _FPCLASS_NZ: i32 = 0x0020;
const _FPCLASS_PZ: i32 = 0x0040;
const _FPCLASS_PD: i32 = 0x0080;
const _FPCLASS_PN: i32 = 0x0100;
const _FPCLASS_PINF: i32 = 0x0200;

const _MCW_RC: u32 = 0x0000_0300;
const _RC_NEAR: u32 = 0x0000_0000;
const _RC_DOWN: u32 = 0x0000_0100;
const _RC_UP: u32 = 0x0000_0200;
const _RC_CHOP: u32 = 0x0000_0300;

const FE_TONEAREST: i32 = 0x0000;
const FE_DOWNWARD: i32 = 0x0400;
const FE_UPWARD: i32 = 0x0800;
const FE_TOWARDZERO: i32 = 0x0C00;

static USER_MATH_ERR: AtomicUsize = AtomicUsize::new(0);

unsafe extern "C" {
    fn erf(x: f64) -> f64;
    fn erff(x: f32) -> f32;
    fn erfc(x: f64) -> f64;
    fn erfcf(x: f32) -> f32;
    fn tgamma(x: f64) -> f64;
    fn tgammaf(x: f32) -> f32;
    fn lgamma(x: f64) -> f64;
    fn lgammaf(x: f32) -> f32;
    fn remainder(x: f64, y: f64) -> f64;
    fn remainderf(x: f32, y: f32) -> f32;
    fn remquo(x: f64, y: f64, quo: *mut i32) -> f64;
    fn remquof(x: f32, y: f32, quo: *mut i32) -> f32;
    fn frexp(x: f64, exp: *mut i32) -> f64;
    fn frexpf(x: f32, exp: *mut i32) -> f32;
    fn ldexp(x: f64, exp: i32) -> f64;
    fn ldexpf(x: f32, exp: i32) -> f32;
    fn scalbn(x: f64, exp: i32) -> f64;
    fn scalbnf(x: f32, exp: i32) -> f32;
    fn logb(x: f64) -> f64;
    fn logbf(x: f32) -> f32;
    fn ilogb(x: f64) -> i32;
    fn ilogbf(x: f32) -> i32;
    fn rint(x: f64) -> f64;
    fn rintf(x: f32) -> f32;
    fn nearbyint(x: f64) -> f64;
    fn nearbyintf(x: f32) -> f32;
    fn fegetround() -> i32;
    fn fesetround(round: i32) -> i32;
}

fn classify_f64(x: f64) -> i16 {
    match x.classify() {
        std::num::FpCategory::Nan => FP_NAN,
        std::num::FpCategory::Infinite => FP_INFINITE,
        std::num::FpCategory::Zero => FP_ZERO,
        std::num::FpCategory::Subnormal => FP_SUBNORMAL,
        std::num::FpCategory::Normal => FP_NORMAL,
    }
}

fn classify_f32(x: f32) -> i16 {
    match x.classify() {
        std::num::FpCategory::Nan => FP_NAN,
        std::num::FpCategory::Infinite => FP_INFINITE,
        std::num::FpCategory::Zero => FP_ZERO,
        std::num::FpCategory::Subnormal => FP_SUBNORMAL,
        std::num::FpCategory::Normal => FP_NORMAL,
    }
}

unsafe extern "win64" fn win_setusermatherr(handler: *const c_void) {
    USER_MATH_ERR.store(handler as usize, Ordering::Relaxed);
}

unsafe extern "win64" fn win_dtest(px: *const f64) -> i16 {
    if px.is_null() {
        return FP_ZERO;
    }
    classify_f64(unsafe { *px })
}

unsafe extern "win64" fn win_fdtest(px: *const f32) -> i16 {
    if px.is_null() {
        return FP_ZERO;
    }
    classify_f32(unsafe { *px })
}

unsafe extern "win64" fn win_dclass(x: f64) -> i16 {
    classify_f64(x)
}

unsafe extern "win64" fn win_fdclass(x: f32) -> i16 {
    classify_f32(x)
}

unsafe extern "win64" fn win_dsign(x: f64) -> i32 {
    if (x.to_bits() >> 63) != 0 { 0x8000 } else { 0 }
}

unsafe extern "win64" fn win_fdsign(x: f32) -> i32 {
    if (x.to_bits() >> 31) != 0 { 0x8000 } else { 0 }
}

unsafe extern "win64" fn win_isnan(x: f64) -> i32 {
    i32::from(x.is_nan())
}

unsafe extern "win64" fn win_isnanf(x: f32) -> i32 {
    i32::from(x.is_nan())
}

unsafe extern "win64" fn win_finite(x: f64) -> i32 {
    i32::from(x.is_finite())
}

unsafe extern "win64" fn win_finitef(x: f32) -> i32 {
    i32::from(x.is_finite())
}

unsafe extern "win64" fn win_fpclass(x: f64) -> i32 {
    let bits = x.to_bits();
    let neg = (bits >> 63) != 0;
    match x.classify() {
        std::num::FpCategory::Nan => {
            if (bits & (1u64 << 51)) != 0 {
                _FPCLASS_QNAN
            } else {
                _FPCLASS_SNAN
            }
        }
        std::num::FpCategory::Infinite => {
            if neg {
                _FPCLASS_NINF
            } else {
                _FPCLASS_PINF
            }
        }
        std::num::FpCategory::Zero => {
            if neg {
                _FPCLASS_NZ
            } else {
                _FPCLASS_PZ
            }
        }
        std::num::FpCategory::Subnormal => {
            if neg {
                _FPCLASS_ND
            } else {
                _FPCLASS_PD
            }
        }
        std::num::FpCategory::Normal => {
            if neg {
                _FPCLASS_NN
            } else {
                _FPCLASS_PN
            }
        }
    }
}

unsafe extern "win64" fn win_fpclassf(x: f32) -> i32 {
    let bits = x.to_bits();
    let neg = (bits >> 31) != 0;
    match x.classify() {
        std::num::FpCategory::Nan => {
            if (bits & (1u32 << 22)) != 0 {
                _FPCLASS_QNAN
            } else {
                _FPCLASS_SNAN
            }
        }
        std::num::FpCategory::Infinite => {
            if neg {
                _FPCLASS_NINF
            } else {
                _FPCLASS_PINF
            }
        }
        std::num::FpCategory::Zero => {
            if neg {
                _FPCLASS_NZ
            } else {
                _FPCLASS_PZ
            }
        }
        std::num::FpCategory::Subnormal => {
            if neg {
                _FPCLASS_ND
            } else {
                _FPCLASS_PD
            }
        }
        std::num::FpCategory::Normal => {
            if neg {
                _FPCLASS_NN
            } else {
                _FPCLASS_PN
            }
        }
    }
}

unsafe extern "win64" fn win_acos(x: f64) -> f64 {
    x.acos()
}

unsafe extern "win64" fn win_acosf(x: f32) -> f32 {
    x.acos()
}

unsafe extern "win64" fn win_asin(x: f64) -> f64 {
    x.asin()
}

unsafe extern "win64" fn win_asinf(x: f32) -> f32 {
    x.asin()
}

unsafe extern "win64" fn win_atan(x: f64) -> f64 {
    x.atan()
}

unsafe extern "win64" fn win_atanf(x: f32) -> f32 {
    x.atan()
}

unsafe extern "win64" fn win_atan2(y: f64, x: f64) -> f64 {
    y.atan2(x)
}

unsafe extern "win64" fn win_atan2f(y: f32, x: f32) -> f32 {
    y.atan2(x)
}

unsafe extern "win64" fn win_sin(x: f64) -> f64 {
    x.sin()
}

unsafe extern "win64" fn win_sinf(x: f32) -> f32 {
    x.sin()
}

unsafe extern "win64" fn win_cos(x: f64) -> f64 {
    x.cos()
}

unsafe extern "win64" fn win_cosf(x: f32) -> f32 {
    x.cos()
}

unsafe extern "win64" fn win_tan(x: f64) -> f64 {
    x.tan()
}

unsafe extern "win64" fn win_tanf(x: f32) -> f32 {
    x.tan()
}

unsafe extern "win64" fn win_sinh(x: f64) -> f64 {
    x.sinh()
}

unsafe extern "win64" fn win_sinhf(x: f32) -> f32 {
    x.sinh()
}

unsafe extern "win64" fn win_cosh(x: f64) -> f64 {
    x.cosh()
}

unsafe extern "win64" fn win_coshf(x: f32) -> f32 {
    x.cosh()
}

unsafe extern "win64" fn win_tanh(x: f64) -> f64 {
    x.tanh()
}

unsafe extern "win64" fn win_tanhf(x: f32) -> f32 {
    x.tanh()
}

unsafe extern "win64" fn win_asinh(x: f64) -> f64 {
    x.asinh()
}

unsafe extern "win64" fn win_asinhf(x: f32) -> f32 {
    x.asinh()
}

unsafe extern "win64" fn win_acosh(x: f64) -> f64 {
    x.acosh()
}

unsafe extern "win64" fn win_acoshf(x: f32) -> f32 {
    x.acosh()
}

unsafe extern "win64" fn win_atanh(x: f64) -> f64 {
    x.atanh()
}

unsafe extern "win64" fn win_atanhf(x: f32) -> f32 {
    x.atanh()
}

unsafe extern "win64" fn win_exp(x: f64) -> f64 {
    x.exp()
}

unsafe extern "win64" fn win_expf(x: f32) -> f32 {
    x.exp()
}

unsafe extern "win64" fn win_exp2(x: f64) -> f64 {
    x.exp2()
}

unsafe extern "win64" fn win_exp2f(x: f32) -> f32 {
    x.exp2()
}

unsafe extern "win64" fn win_expm1(x: f64) -> f64 {
    x.exp_m1()
}

unsafe extern "win64" fn win_expm1f(x: f32) -> f32 {
    x.exp_m1()
}

unsafe extern "win64" fn win_log(x: f64) -> f64 {
    x.ln()
}

unsafe extern "win64" fn win_logf(x: f32) -> f32 {
    x.ln()
}

unsafe extern "win64" fn win_log2(x: f64) -> f64 {
    x.log2()
}

unsafe extern "win64" fn win_log2f(x: f32) -> f32 {
    x.log2()
}

unsafe extern "win64" fn win_log10(x: f64) -> f64 {
    x.log10()
}

unsafe extern "win64" fn win_log10f(x: f32) -> f32 {
    x.log10()
}

unsafe extern "win64" fn win_log1p(x: f64) -> f64 {
    x.ln_1p()
}

unsafe extern "win64" fn win_log1pf(x: f32) -> f32 {
    x.ln_1p()
}

unsafe extern "win64" fn win_pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}

unsafe extern "win64" fn win_powf(x: f32, y: f32) -> f32 {
    x.powf(y)
}

unsafe extern "win64" fn win_sqrt(x: f64) -> f64 {
    x.sqrt()
}

unsafe extern "win64" fn win_sqrtf(x: f32) -> f32 {
    x.sqrt()
}

unsafe extern "win64" fn win_cbrt(x: f64) -> f64 {
    x.cbrt()
}

unsafe extern "win64" fn win_cbrtf(x: f32) -> f32 {
    x.cbrt()
}

unsafe extern "win64" fn win_hypot(x: f64, y: f64) -> f64 {
    x.hypot(y)
}

unsafe extern "win64" fn win_hypotf(x: f32, y: f32) -> f32 {
    x.hypot(y)
}

unsafe extern "win64" fn win_ceil(x: f64) -> f64 {
    x.ceil()
}

unsafe extern "win64" fn win_ceilf(x: f32) -> f32 {
    x.ceil()
}

unsafe extern "win64" fn win_floor(x: f64) -> f64 {
    x.floor()
}

unsafe extern "win64" fn win_floorf(x: f32) -> f32 {
    x.floor()
}

unsafe extern "win64" fn win_round(x: f64) -> f64 {
    x.round()
}

unsafe extern "win64" fn win_roundf(x: f32) -> f32 {
    x.round()
}

unsafe extern "win64" fn win_trunc(x: f64) -> f64 {
    x.trunc()
}

unsafe extern "win64" fn win_truncf(x: f32) -> f32 {
    x.trunc()
}

unsafe extern "win64" fn win_rint(x: f64) -> f64 {
    unsafe { rint(x) }
}

unsafe extern "win64" fn win_rintf(x: f32) -> f32 {
    unsafe { rintf(x) }
}

unsafe extern "win64" fn win_nearbyint(x: f64) -> f64 {
    unsafe { nearbyint(x) }
}

unsafe extern "win64" fn win_nearbyintf(x: f32) -> f32 {
    unsafe { nearbyintf(x) }
}

fn round_to_i32(r: f64) -> i32 {
    if r.is_nan() || r < i32::MIN as f64 || r > i32::MAX as f64 {
        i32::MIN
    } else {
        r as i32
    }
}

fn round_to_i64(r: f64) -> i64 {
    if r.is_nan() || r < i64::MIN as f64 || r >= 9_223_372_036_854_775_808.0_f64 {
        i64::MIN
    } else {
        r as i64
    }
}

// Win64 long is 32-bit i32, not Linux LP64 c_long.
unsafe extern "win64" fn win_lround(x: f64) -> i32 {
    round_to_i32(x.round())
}

unsafe extern "win64" fn win_lroundf(x: f32) -> i32 {
    round_to_i32(f64::from(x.round()))
}

unsafe extern "win64" fn win_llround(x: f64) -> i64 {
    round_to_i64(x.round())
}

unsafe extern "win64" fn win_llroundf(x: f32) -> i64 {
    round_to_i64(f64::from(x.round()))
}

unsafe extern "win64" fn win_lrint(x: f64) -> i32 {
    round_to_i32(unsafe { rint(x) })
}

unsafe extern "win64" fn win_lrintf(x: f32) -> i32 {
    round_to_i32(f64::from(unsafe { rintf(x) }))
}

unsafe extern "win64" fn win_llrint(x: f64) -> i64 {
    round_to_i64(unsafe { rint(x) })
}

unsafe extern "win64" fn win_llrintf(x: f32) -> i64 {
    round_to_i64(f64::from(unsafe { rintf(x) }))
}

unsafe extern "win64" fn win_fabs(x: f64) -> f64 {
    x.abs()
}

unsafe extern "win64" fn win_fabsf(x: f32) -> f32 {
    x.abs()
}

unsafe extern "win64" fn win_copysign(x: f64, y: f64) -> f64 {
    x.copysign(y)
}

unsafe extern "win64" fn win_copysignf(x: f32, y: f32) -> f32 {
    x.copysign(y)
}

unsafe extern "win64" fn win_fma(x: f64, y: f64, z: f64) -> f64 {
    x.mul_add(y, z)
}

unsafe extern "win64" fn win_fmaf(x: f32, y: f32, z: f32) -> f32 {
    x.mul_add(y, z)
}

unsafe extern "win64" fn win_fmax(x: f64, y: f64) -> f64 {
    x.max(y)
}

unsafe extern "win64" fn win_fmaxf(x: f32, y: f32) -> f32 {
    x.max(y)
}

unsafe extern "win64" fn win_fmin(x: f64, y: f64) -> f64 {
    x.min(y)
}

unsafe extern "win64" fn win_fminf(x: f32, y: f32) -> f32 {
    x.min(y)
}

unsafe extern "win64" fn win_fdim(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        f64::NAN
    } else if x > y {
        x - y
    } else {
        0.0
    }
}

unsafe extern "win64" fn win_fdimf(x: f32, y: f32) -> f32 {
    if x.is_nan() || y.is_nan() {
        f32::NAN
    } else if x > y {
        x - y
    } else {
        0.0
    }
}

unsafe extern "win64" fn win_fmod(x: f64, y: f64) -> f64 {
    x % y
}

unsafe extern "win64" fn win_fmodf(x: f32, y: f32) -> f32 {
    x % y
}

unsafe extern "win64" fn win_modf(x: f64, iptr: *mut f64) -> f64 {
    if x.is_nan() {
        if !iptr.is_null() {
            unsafe { *iptr = x };
        }
        return x;
    }
    if x.is_infinite() {
        if !iptr.is_null() {
            unsafe { *iptr = x };
        }
        return 0.0_f64.copysign(x);
    }
    let int_part = x.trunc();
    if !iptr.is_null() {
        unsafe { *iptr = int_part };
    }
    (x - int_part).copysign(x)
}

unsafe extern "win64" fn win_modff(x: f32, iptr: *mut f32) -> f32 {
    if x.is_nan() {
        if !iptr.is_null() {
            unsafe { *iptr = x };
        }
        return x;
    }
    if x.is_infinite() {
        if !iptr.is_null() {
            unsafe { *iptr = x };
        }
        return 0.0_f32.copysign(x);
    }
    let int_part = x.trunc();
    if !iptr.is_null() {
        unsafe { *iptr = int_part };
    }
    (x - int_part).copysign(x)
}

unsafe extern "win64" fn win_frexp(x: f64, exp: *mut i32) -> f64 {
    unsafe { frexp(x, exp) }
}

unsafe extern "win64" fn win_frexpf(x: f32, exp: *mut i32) -> f32 {
    unsafe { frexpf(x, exp) }
}

unsafe extern "win64" fn win_ldexp(x: f64, exp: i32) -> f64 {
    unsafe { ldexp(x, exp) }
}

unsafe extern "win64" fn win_ldexpf(x: f32, exp: i32) -> f32 {
    unsafe { ldexpf(x, exp) }
}

unsafe extern "win64" fn win_scalbn(x: f64, exp: i32) -> f64 {
    unsafe { scalbn(x, exp) }
}

unsafe extern "win64" fn win_scalbnf(x: f32, exp: i32) -> f32 {
    unsafe { scalbnf(x, exp) }
}

unsafe extern "win64" fn win_logb(x: f64) -> f64 {
    unsafe { logb(x) }
}

unsafe extern "win64" fn win_logbf(x: f32) -> f32 {
    unsafe { logbf(x) }
}

unsafe extern "win64" fn win_ilogb(x: f64) -> i32 {
    unsafe { ilogb(x) }
}

unsafe extern "win64" fn win_ilogbf(x: f32) -> i32 {
    unsafe { ilogbf(x) }
}

unsafe extern "win64" fn win_erf(x: f64) -> f64 {
    unsafe { erf(x) }
}

unsafe extern "win64" fn win_erff(x: f32) -> f32 {
    unsafe { erff(x) }
}

unsafe extern "win64" fn win_erfc(x: f64) -> f64 {
    unsafe { erfc(x) }
}

unsafe extern "win64" fn win_erfcf(x: f32) -> f32 {
    unsafe { erfcf(x) }
}

unsafe extern "win64" fn win_tgamma(x: f64) -> f64 {
    unsafe { tgamma(x) }
}

unsafe extern "win64" fn win_tgammaf(x: f32) -> f32 {
    unsafe { tgammaf(x) }
}

unsafe extern "win64" fn win_lgamma(x: f64) -> f64 {
    unsafe { lgamma(x) }
}

unsafe extern "win64" fn win_lgammaf(x: f32) -> f32 {
    unsafe { lgammaf(x) }
}

unsafe extern "win64" fn win_remainder(x: f64, y: f64) -> f64 {
    unsafe { remainder(x, y) }
}

unsafe extern "win64" fn win_remainderf(x: f32, y: f32) -> f32 {
    unsafe { remainderf(x, y) }
}

unsafe extern "win64" fn win_remquo(x: f64, y: f64, quo: *mut i32) -> f64 {
    unsafe { remquo(x, y, quo) }
}

unsafe extern "win64" fn win_remquof(x: f32, y: f32, quo: *mut i32) -> f32 {
    unsafe { remquof(x, y, quo) }
}

unsafe extern "win64" fn win_nextafter(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    if x == y {
        return y;
    }
    if x < y { x.next_up() } else { x.next_down() }
}

unsafe extern "win64" fn win_nextafterf(x: f32, y: f32) -> f32 {
    if x.is_nan() || y.is_nan() {
        return x + y;
    }
    if x == y {
        return y;
    }
    if x < y { x.next_up() } else { x.next_down() }
}

// MSVC long double is 64-bit IEEE-754 double.
unsafe extern "win64" fn win_nexttowardf(x: f32, y: f64) -> f32 {
    if x.is_nan() || y.is_nan() {
        return f32::NAN;
    }
    let xd = f64::from(x);
    if xd == y {
        return y as f32;
    }
    if xd < y { x.next_up() } else { x.next_down() }
}

unsafe extern "win64" fn win_nan(_tagp: *const u8) -> f64 {
    f64::NAN
}

unsafe extern "win64" fn win_nanf(_tagp: *const u8) -> f32 {
    f32::NAN
}

unsafe extern "win64" fn win_fegetround() -> i32 {
    unsafe { fegetround() }
}

unsafe extern "win64" fn win_fesetround(round: i32) -> i32 {
    unsafe { fesetround(round) }
}

fn fe_to_ucrt_rc(fe: i32) -> u32 {
    match fe {
        FE_DOWNWARD => _RC_DOWN,
        FE_UPWARD => _RC_UP,
        FE_TOWARDZERO => _RC_CHOP,
        _ => _RC_NEAR,
    }
}

unsafe extern "win64" fn win_controlfp_s(current: *mut u32, new_val: u32, mask: u32) -> i32 {
    if (mask & _MCW_RC) != 0 {
        let fe = match new_val & _MCW_RC {
            _RC_DOWN => FE_DOWNWARD,
            _RC_UP => FE_UPWARD,
            _RC_CHOP => FE_TOWARDZERO,
            _ => FE_TONEAREST,
        };
        unsafe { fesetround(fe) };
    }
    let cur = fe_to_ucrt_rc(unsafe { fegetround() });
    if !current.is_null() {
        unsafe { *current = cur };
    }
    0
}

unsafe extern "win64" fn win_control87(new_val: u32, mask: u32) -> u32 {
    let mut cur = 0u32;
    unsafe { win_controlfp_s(&mut cur, new_val, mask) };
    cur
}

unsafe extern "win64" fn win_clearfp() -> u32 {
    0
}

unsafe extern "win64" fn win_statusfp() -> u32 {
    0
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr = match name {
        "__setusermatherr" => win_setusermatherr as *const () as usize,
        "_dtest" | "_ldtest" => win_dtest as *const () as usize,
        "_fdtest" => win_fdtest as *const () as usize,
        "_dclass" | "_ldclass" => win_dclass as *const () as usize,
        "_fdclass" => win_fdclass as *const () as usize,
        "_dsign" | "_ldsign" => win_dsign as *const () as usize,
        "_fdsign" => win_fdsign as *const () as usize,
        "_isnan" => win_isnan as *const () as usize,
        "_isnanf" => win_isnanf as *const () as usize,
        "_finite" => win_finite as *const () as usize,
        "_finitef" => win_finitef as *const () as usize,
        "_fpclass" => win_fpclass as *const () as usize,
        "_fpclassf" => win_fpclassf as *const () as usize,
        "acos" => win_acos as *const () as usize,
        "acosf" => win_acosf as *const () as usize,
        "asin" => win_asin as *const () as usize,
        "asinf" => win_asinf as *const () as usize,
        "atan" => win_atan as *const () as usize,
        "atanf" => win_atanf as *const () as usize,
        "atan2" => win_atan2 as *const () as usize,
        "atan2f" => win_atan2f as *const () as usize,
        "sin" => win_sin as *const () as usize,
        "sinf" => win_sinf as *const () as usize,
        "cos" => win_cos as *const () as usize,
        "cosf" => win_cosf as *const () as usize,
        "tan" => win_tan as *const () as usize,
        "tanf" => win_tanf as *const () as usize,
        "sinh" => win_sinh as *const () as usize,
        "sinhf" => win_sinhf as *const () as usize,
        "cosh" => win_cosh as *const () as usize,
        "coshf" => win_coshf as *const () as usize,
        "tanh" => win_tanh as *const () as usize,
        "tanhf" => win_tanhf as *const () as usize,
        "asinh" => win_asinh as *const () as usize,
        "asinhf" => win_asinhf as *const () as usize,
        "acosh" => win_acosh as *const () as usize,
        "acoshf" => win_acoshf as *const () as usize,
        "atanh" => win_atanh as *const () as usize,
        "atanhf" => win_atanhf as *const () as usize,
        "exp" => win_exp as *const () as usize,
        "expf" => win_expf as *const () as usize,
        "exp2" => win_exp2 as *const () as usize,
        "exp2f" => win_exp2f as *const () as usize,
        "expm1" => win_expm1 as *const () as usize,
        "expm1f" => win_expm1f as *const () as usize,
        "log" => win_log as *const () as usize,
        "logf" => win_logf as *const () as usize,
        "log2" => win_log2 as *const () as usize,
        "log2f" => win_log2f as *const () as usize,
        "log10" => win_log10 as *const () as usize,
        "log10f" => win_log10f as *const () as usize,
        "log1p" => win_log1p as *const () as usize,
        "log1pf" => win_log1pf as *const () as usize,
        "pow" => win_pow as *const () as usize,
        "powf" => win_powf as *const () as usize,
        "sqrt" => win_sqrt as *const () as usize,
        "sqrtf" => win_sqrtf as *const () as usize,
        "cbrt" => win_cbrt as *const () as usize,
        "cbrtf" => win_cbrtf as *const () as usize,
        "hypot" | "_hypot" => win_hypot as *const () as usize,
        "hypotf" | "_hypotf" => win_hypotf as *const () as usize,
        "ceil" => win_ceil as *const () as usize,
        "ceilf" => win_ceilf as *const () as usize,
        "floor" => win_floor as *const () as usize,
        "floorf" => win_floorf as *const () as usize,
        "round" => win_round as *const () as usize,
        "roundf" => win_roundf as *const () as usize,
        "trunc" => win_trunc as *const () as usize,
        "truncf" => win_truncf as *const () as usize,
        "rint" => win_rint as *const () as usize,
        "rintf" => win_rintf as *const () as usize,
        "nearbyint" => win_nearbyint as *const () as usize,
        "nearbyintf" => win_nearbyintf as *const () as usize,
        "lround" => win_lround as *const () as usize,
        "lroundf" => win_lroundf as *const () as usize,
        "llround" => win_llround as *const () as usize,
        "llroundf" => win_llroundf as *const () as usize,
        "lrint" => win_lrint as *const () as usize,
        "lrintf" => win_lrintf as *const () as usize,
        "llrint" => win_llrint as *const () as usize,
        "llrintf" => win_llrintf as *const () as usize,
        "fabs" => win_fabs as *const () as usize,
        "fabsf" => win_fabsf as *const () as usize,
        "copysign" | "_copysign" => win_copysign as *const () as usize,
        "copysignf" | "_copysignf" => win_copysignf as *const () as usize,
        "fma" => win_fma as *const () as usize,
        "fmaf" => win_fmaf as *const () as usize,
        "fmax" => win_fmax as *const () as usize,
        "fmaxf" => win_fmaxf as *const () as usize,
        "fmin" => win_fmin as *const () as usize,
        "fminf" => win_fminf as *const () as usize,
        "fdim" => win_fdim as *const () as usize,
        "fdimf" => win_fdimf as *const () as usize,
        "fmod" => win_fmod as *const () as usize,
        "fmodf" => win_fmodf as *const () as usize,
        "modf" => win_modf as *const () as usize,
        "modff" => win_modff as *const () as usize,
        "frexp" => win_frexp as *const () as usize,
        "frexpf" => win_frexpf as *const () as usize,
        "ldexp" => win_ldexp as *const () as usize,
        "ldexpf" => win_ldexpf as *const () as usize,
        "scalbn" => win_scalbn as *const () as usize,
        "scalbnf" => win_scalbnf as *const () as usize,
        "logb" => win_logb as *const () as usize,
        "logbf" => win_logbf as *const () as usize,
        "ilogb" => win_ilogb as *const () as usize,
        "ilogbf" => win_ilogbf as *const () as usize,
        "erf" => win_erf as *const () as usize,
        "erff" => win_erff as *const () as usize,
        "erfc" => win_erfc as *const () as usize,
        "erfcf" => win_erfcf as *const () as usize,
        "tgamma" => win_tgamma as *const () as usize,
        "tgammaf" => win_tgammaf as *const () as usize,
        "lgamma" => win_lgamma as *const () as usize,
        "lgammaf" => win_lgammaf as *const () as usize,
        "remainder" => win_remainder as *const () as usize,
        "remainderf" => win_remainderf as *const () as usize,
        "remquo" => win_remquo as *const () as usize,
        "remquof" => win_remquof as *const () as usize,
        "nextafter" | "nexttoward" => win_nextafter as *const () as usize,
        "nextafterf" => win_nextafterf as *const () as usize,
        "nexttowardf" => win_nexttowardf as *const () as usize,
        "nan" => win_nan as *const () as usize,
        "nanf" => win_nanf as *const () as usize,
        "fegetround" => win_fegetround as *const () as usize,
        "fesetround" => win_fesetround as *const () as usize,
        "_controlfp_s" => win_controlfp_s as *const () as usize,
        "_control87" | "_controlfp" => win_control87 as *const () as usize,
        "_clearfp" => win_clearfp as *const () as usize,
        "_statusfp" => win_statusfp as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
