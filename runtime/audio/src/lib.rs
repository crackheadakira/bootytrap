mod acp;
mod apu;
mod dsp;
mod host;
mod xma;

type HResult = i32;
const S_OK: HResult = 0;
const E_INVALIDARG: HResult = 0x8007_0057_u32 as i32;
