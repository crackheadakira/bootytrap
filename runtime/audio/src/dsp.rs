//! The console's audio DSP (`chad.dll`): streams that convolve blocks of
//! float samples with an impulse response (reverb), or run other block
//! transforms, on a coprocessor.
//!
//! A title connects once with a memory block for the DSP, activates
//! streams, and submits one command per block (gains, an input and an
//! output buffer). Activation hands back a status block whose second word is
//! the ticket of the last completed command and whose fourth is its result;
//! the title checks it one block later and treats a late command as an
//! overrun. Commands complete when submitted here.
//!
//! Mono convolutions of 1024-frame blocks, the only kind the title has been
//! seen to use, are computed here ([`convolve`]): reverb, and the speakers in
//! the world (TVs, phone calls), whose sound goes through the DSP alone.
//! `BOOTYTRAP_DSP_CONVOLVE=0` turns that off.
// shortcut: stereo and 512-frame convolutions and the other block transforms
// are not computed; their outputs are zeros.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex};

use crate::{E_INVALIDARG, HResult, S_OK};

mod convolve;

/// Whether mono convolutions are computed (`BOOTYTRAP_DSP_CONVOLVE=0`: not).
fn convolve_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BOOTYTRAP_DSP_CONVOLVE").is_none_or(|v| v != "0"))
}

/// What the computed convolutions are scaled by: `BOOTYTRAP_DSP_GAIN`, else 2.
/// The hardware's own scaling is not known. With the textbook 1/2048 of the
/// inverse FFT, TVs and phone calls sounded quiet next to the rest of the
/// mix; twice that sounded right by ear.
const GAIN: f32 = 2.0;

fn gain() -> f32 {
    static GAIN_SET: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    *GAIN_SET.get_or_init(|| {
        std::env::var("BOOTYTRAP_DSP_GAIN")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|v| v.is_finite())
            .unwrap_or(GAIN)
    })
}

const E_POINTER: HResult = 0x8000_4003_u32 as i32;
const E_OUTOFMEMORY: HResult = 0x8007_000E_u32 as i32;

const CONVOLUTION: u32 = 1;
/// Option bits that need a stereo stream, and one convolution refuses.
const STEREO_OPTIONS: u32 = 2 | 8;
const NOT_FOR_CONVOLUTION: u32 = 4;

pub struct Dsp(Arc<Client>);

struct Client {
    base: usize,
    length: usize,
    max_streams: u32,
    active: Mutex<u32>,
}

impl Client {
    fn contains(&self, pointer: *const f32, samples: usize) -> bool {
        let address = pointer as usize;
        address.is_multiple_of(16)
            && address.checked_sub(self.base).is_some_and(|offset| {
                offset < self.length && samples * size_of::<f32>() <= self.length - offset
            })
    }
}

/// What activation describes.
#[repr(C, packed)]
pub struct StreamDesc {
    kind: u32,
    options: u32,
    frames: u32,
    channels: u32,
    ir_floats: u32,
    ir: *const f32,
}

/// The status block a stream's owner polls.
#[repr(C)]
pub struct Status {
    submitted: AtomicU32,
    completed: AtomicU32,
    reserved: u32,
    result: HResult,
}

pub struct Stream {
    client: Arc<Client>,
    frames: u32,
    channels: u32,
    status: Box<Status>,
    /// Set for a stream whose convolution is computed.
    convolver: Mutex<Option<convolve::Convolver>>,
}

/// One block of work.
#[repr(C, packed)]
pub struct Command {
    gains: [f32; 2],
    input: *const f32,
    output: *mut f32,
    multiplier: *const f32,
}

#[unsafe(export_name = "bt_audio_XDspConnectWithMaximumStreamLimit")]
pub extern "system" fn XDspConnectWithMaximumStreamLimit(
    base: *mut c_void,
    base_length: u32,
    ir_seconds: u32,
    max_streams: u32,
    max_channels: u32,
    out: *mut *mut Dsp,
) -> HResult {
    if out.is_null() {
        return E_POINTER;
    }
    unsafe { out.write(std::ptr::null_mut()) };
    if base.is_null()
        || !(0x1_0000..=0x1F40_0000).contains(&base_length)
        || ir_seconds > 0x80
        || max_streams > 0x100
        || max_channels > 2
    {
        return E_INVALIDARG;
    }
    tracing::info!(
        base_length,
        ir_seconds,
        max_streams,
        max_channels,
        "audio DSP connected"
    );
    let dsp = Box::new(Dsp(Arc::new(Client {
        base: base as usize,
        length: base_length as usize,
        max_streams,
        active: Mutex::new(0),
    })));
    // SAFETY: checked non-null.
    unsafe { out.write(Box::into_raw(dsp)) };
    S_OK
}

#[unsafe(export_name = "bt_audio_XDspDisconnect")]
pub extern "system" fn XDspDisconnect(dsp: *mut Dsp) -> HResult {
    if dsp.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by the connection function. The caller serializes the
    // final disconnect against activation and owns the registered memory.
    let client = unsafe { &(*dsp).0 };
    if *client.active.lock().unwrap_or_else(|e| e.into_inner()) != 0 {
        return E_INVALIDARG;
    }
    drop(unsafe { Box::from_raw(dsp) });
    S_OK
}

fn valid(desc: &StreamDesc) -> bool {
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let shape = if kind == CONVOLUTION {
        (1..=2).contains(&channels)
            && matches!(frames, 0x200 | 0x400)
            && options & NOT_FOR_CONVOLUTION == 0
    } else {
        matches!(kind, 2 | 3)
            && channels == 1
            && matches!(frames, 0x200 | 0x400 | 0x800)
            && desc.ir_floats == 0
            && desc.ir.is_null()
    };
    shape && (options & STEREO_OPTIONS == 0 || channels == 2)
}

#[unsafe(export_name = "bt_audio_XDspActivate")]
pub extern "system" fn XDspActivate(
    dsp: *mut Dsp,
    desc: *const StreamDesc,
    status: *mut *const Status,
    stream: *mut *mut Stream,
) -> HResult {
    if status.is_null() || stream.is_null() {
        return E_POINTER;
    }
    unsafe {
        status.write(std::ptr::null());
        stream.write(std::ptr::null_mut());
    }
    if dsp.is_null() || desc.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null; the title passes its description.
    let desc = unsafe { &*desc };
    if !valid(desc) {
        return E_INVALIDARG;
    }
    let (kind, options, frames, channels) = (desc.kind, desc.options, desc.frames, desc.channels);
    let (ir, ir_floats) = (desc.ir, desc.ir_floats);
    if kind == CONVOLUTION && (ir.is_null() || !ir.is_aligned() || ir_floats > 16 * 48_000 * 2) {
        return E_INVALIDARG;
    }
    let client = unsafe { &(*dsp).0 };
    {
        let mut active = client.active.lock().unwrap_or_else(|e| e.into_inner());
        if *active >= client.max_streams {
            return E_OUTOFMEMORY;
        }
        *active += 1;
    }
    let convolver = if convolve_on() && kind == CONVOLUTION && channels == 1 && frames == 0x400 {
        // SAFETY: the title's description says the impulse response holds this many floats.
        convolve::Convolver::new(unsafe { std::slice::from_raw_parts(ir, ir_floats as usize) })
    } else {
        None
    };
    tracing::debug!(
        kind,
        options,
        frames,
        channels,
        ir_floats,
        computed = convolver.is_some(),
        "audio DSP stream activated"
    );
    let new = Box::new(Stream {
        client: Arc::clone(client),
        frames,
        channels,
        status: Box::new(Status {
            submitted: AtomicU32::new(0),
            completed: AtomicU32::new(0),
            reserved: 0,
            result: S_OK,
        }),
        convolver: Mutex::new(convolver),
    });
    // SAFETY: checked non-null.
    unsafe {
        status.write(&*new.status);
        stream.write(Box::into_raw(new));
    }
    S_OK
}

#[unsafe(export_name = "bt_audio_XDspDeactivate")]
pub extern "system" fn XDspDeactivate(stream: *mut Stream) -> HResult {
    if stream.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XDspActivate`; deactivated once.
    let stream = unsafe { Box::from_raw(stream) };
    *stream
        .client
        .active
        .lock()
        .unwrap_or_else(|e| e.into_inner()) -= 1;
    S_OK
}

/// Completes the command at once: its output block is the convolution where
/// it is computed, silence otherwise.
#[unsafe(export_name = "bt_audio_XDspSubmitCommand")]
pub extern "system" fn XDspSubmitCommand(
    stream: *mut Stream,
    command: *const Command,
    ticket: *mut u32,
) -> HResult {
    if stream.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a stream from `XDspActivate`, the title's command.
    let (stream, command) = unsafe { (&*stream, &*command) };
    let samples = (stream.frames * stream.channels) as usize;
    if !stream.client.contains(command.input, samples)
        || !stream.client.contains(command.output, samples)
    {
        return E_INVALIDARG;
    }
    // Serialize DSP state and completion tickets for this stream.
    let mut convolver = stream.convolver.lock().unwrap_or_else(|e| e.into_inner());
    let status = &*stream.status;
    let next = status.submitted.load(Ordering::Relaxed).wrapping_add(1);
    status.submitted.store(next, Ordering::Release);
    if let Some(convolver) = convolver.as_mut() {
        // Copy before forming the mutable output slice, including in-place requests.
        let mut input = [0.0; 1024];
        unsafe { std::ptr::copy_nonoverlapping(command.input, input.as_mut_ptr(), samples) };
        let output = unsafe { std::slice::from_raw_parts_mut(command.output, samples) };
        convolver.process(&input[..samples], output, gain());
        let [begin, end] = command.gains;
        let step = (end - begin) / stream.frames as f32;
        for (frame, sample) in output.iter_mut().enumerate() {
            *sample *= begin + frame as f32 * step;
        }
    } else {
        // Foxhound's fallback for the processing types it doesn't emulate.
        unsafe { std::ptr::write_bytes(command.output, 0, samples) };
    }
    status.completed.store(next, Ordering::Release);
    if !ticket.is_null() {
        // SAFETY: optional out parameter.
        unsafe { ticket.write(next) };
    }
    S_OK
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn convolution_stream_as_the_title_drives_it() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        let ir = vec![0f32; 0x800];
        // Stereo convolution with option 2, as the title asks for.
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 2,
            frames: 0x400,
            channels: 2,
            ir_floats: 0x800,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let (input, rest) = base.as_mut_slice().split_at_mut(0x2000);
        let input =
            unsafe { std::slice::from_raw_parts_mut(input.as_mut_ptr().cast::<f32>(), 0x800) };
        let output =
            unsafe { std::slice::from_raw_parts_mut(rest.as_mut_ptr().cast::<f32>(), 0x800) };
        input.fill(0.5);
        output.fill(1.0);
        let command = Command {
            gains: [1.0, 1.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            multiplier: std::ptr::null(),
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        // SAFETY: the stream's status block.
        let (completed, result) = unsafe {
            (
                (*status).completed.load(Ordering::Acquire),
                (*status).result,
            )
        };
        assert_eq!((completed, result), (ticket, S_OK));
        assert!(output.iter().all(|&s| s == 0.0));
        assert_eq!(XDspDeactivate(stream), S_OK);

        // Mono streams refuse stereo options; transforms are mono only.
        let bad = StreamDesc {
            channels: 1,
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &bad, &mut status, &mut stream),
            E_INVALIDARG
        );
        let transform = StreamDesc {
            kind: 2,
            options: 0,
            channels: 1,
            ir_floats: 0,
            ir: std::ptr::null(),
            ..desc
        };
        assert_eq!(
            XDspActivate(dsp, &transform, &mut status, &mut stream),
            S_OK
        );
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }

    #[test]
    fn a_mono_convolution_is_computed() {
        let mut base = vec![0u8; 0x10_0000];
        let mut dsp = std::ptr::null_mut();
        assert_eq!(
            XDspConnectWithMaximumStreamLimit(
                base.as_mut_ptr().cast(),
                0x10_0000,
                24,
                0x80,
                1,
                &mut dsp
            ),
            S_OK
        );
        // a response of one sample, 0.5, two samples late
        let ir = convolve::layout(&[0.0, 0.0, 0.5]);
        let desc = StreamDesc {
            kind: CONVOLUTION,
            options: 0,
            frames: 0x400,
            channels: 1,
            ir_floats: ir.len() as u32,
            ir: ir.as_ptr(),
        };
        let (mut status, mut stream) = (std::ptr::null(), std::ptr::null_mut());
        assert_eq!(XDspActivate(dsp, &desc, &mut status, &mut stream), S_OK);
        let (input, rest) = base.as_mut_slice().split_at_mut(0x1000);
        let input =
            unsafe { std::slice::from_raw_parts_mut(input.as_mut_ptr().cast::<f32>(), 0x400) };
        let output =
            unsafe { std::slice::from_raw_parts_mut(rest.as_mut_ptr().cast::<f32>(), 0x400) };
        for (i, sample) in input.iter_mut().enumerate() {
            *sample = (i % 7) as f32 / 7.0;
        }
        let command = Command {
            gains: [1.0, 0.0],
            input: input.as_ptr(),
            output: output.as_mut_ptr(),
            multiplier: std::ptr::null(),
        };
        let mut ticket = 0;
        assert_eq!(XDspSubmitCommand(stream, &command, &mut ticket), S_OK);
        for n in 2..0x400 {
            let want = input[n - 2] * 0.5 * gain() * (1.0 - n as f32 / 1024.0);
            assert!(
                (output[n] - want).abs() < 1e-4,
                "sample {n}: {} vs {want}",
                output[n]
            );
        }
        assert_eq!(XDspDeactivate(stream), S_OK);
        assert_eq!(XDspDisconnect(dsp), S_OK);
    }
}
