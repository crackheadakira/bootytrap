use super::*;

const CENTER_GAIN: f32 = std::f32::consts::FRAC_1_SQRT_2;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct MixStats {
    pub peak: f32,
    pub clipped: u32,
    pub non_finite: u32,
}

pub(super) fn bed_gains(obj_type: u32) -> (f32, f32) {
    match obj_type {
        AUDIO_OBJECT_TYPE_FRONT_LEFT => (1.0, 0.0),
        AUDIO_OBJECT_TYPE_FRONT_RIGHT => (0.0, 1.0),
        AUDIO_OBJECT_TYPE_SIDE_LEFT
        | AUDIO_OBJECT_TYPE_BACK_LEFT
        | AUDIO_OBJECT_TYPE_TOP_FRONT_LEFT
        | AUDIO_OBJECT_TYPE_TOP_BACK_LEFT => (0.85, 0.15),
        AUDIO_OBJECT_TYPE_SIDE_RIGHT
        | AUDIO_OBJECT_TYPE_BACK_RIGHT
        | AUDIO_OBJECT_TYPE_TOP_FRONT_RIGHT
        | AUDIO_OBJECT_TYPE_TOP_BACK_RIGHT => (0.15, 0.85),
        _ => (CENTER_GAIN, CENTER_GAIN),
    }
}

/// Adds a mono object into an interleaved stereo mix; `samples` is already limited to the frames the object supplied.
pub(super) fn accumulate(mix: &mut [f32], samples: &[f32], gain_l: f32, gain_r: f32) {
    if !gain_l.is_finite() || !gain_r.is_finite() {
        return;
    }
    for (frame, &s) in mix.chunks_exact_mut(2).zip(samples) {
        if gain_l != 0.0 {
            frame[0] += s * gain_l;
        }
        if gain_r != 0.0 {
            frame[1] += s * gain_r;
        }
    }
}

/// Makes the mix safe to queue: non-finite samples become silence and everything is held inside [-1, 1] so the device never sees garbage.
pub(super) fn finalize(mix: &mut [f32]) -> MixStats {
    let mut stats = MixStats::default();
    for s in mix.iter_mut() {
        if !s.is_finite() {
            stats.non_finite += 1;
            *s = 0.0;
            continue;
        }
        stats.peak = stats.peak.max(s.abs());
        if s.abs() > 1.0 {
            stats.clipped += 1;
            *s = s.clamp(-1.0, 1.0);
        }
    }
    stats
}

const FADE_MS: u64 = 4;
const HISTORY_MS: u64 = 200;

/// Holds back the last few ms of every pass so a stop, reset or underrun recovery can end or start the waveform at zero instead of with a step.
pub(in crate::audio_media) struct Declick {
    fade_frames: usize,
    history_frames: usize,
    held: Vec<f32>,
    scratch: Vec<f32>,
    history: VecDeque<f32>,
    fade_in_pos: usize,
}

impl Declick {
    pub(in crate::audio_media) fn new(sample_rate: u32) -> Self {
        let rate = u64::from(sample_rate.max(8000));
        Self {
            fade_frames: ((rate * FADE_MS / 1000) as usize).max(1),
            history_frames: (rate * HISTORY_MS / 1000) as usize,
            held: Vec::new(),
            scratch: Vec::new(),
            history: VecDeque::new(),
            fade_in_pos: 0,
        }
    }

    fn record(&mut self, chunk: &[f32]) {
        self.history.extend(chunk);
        let cap = self.history_frames * 2;
        if self.history.len() > cap {
            self.history.drain(..self.history.len() - cap);
        }
    }

    /// Fades out the next frames the device would have played, for a caller that clears the SDL queue and queues the returned tail instead.
    pub(super) fn fade_out_cleared(&mut self, queued_frames: u64) -> Option<Vec<f32>> {
        let queued = (queued_frames as usize).min(self.history.len() / 2);
        let frames = queued.min(self.fade_frames);
        let start = self.history.len() - queued * 2;
        let mut tail: Vec<f32> = self.history.iter().skip(start).take(frames * 2).copied().collect();
        self.held.clear();
        self.history.clear();
        self.arm_fade_in();
        if frames == 0 {
            return None;
        }
        ramp_out(&mut tail);
        self.history.extend(&tail);
        Some(tail)
    }

    #[cfg(test)]
    pub(super) fn fade_frames(&self) -> usize {
        self.fade_frames
    }

    #[cfg(test)]
    pub(super) fn has_tail(&self) -> bool {
        !self.held.is_empty()
    }

    pub(super) fn arm_fade_in(&mut self) {
        self.fade_in_pos = 0;
    }

    /// The device already ran dry, so the held tail would restart the waveform with a step; discard it and ramp the next pass in.
    pub(super) fn recover_from_underrun(&mut self) {
        self.held.clear();
        self.history.clear();
        self.arm_fade_in();
    }

    /// Ramps the start of `mix` in when armed, emits everything but the last `fade_frames` through `put`, and holds those back.
    pub(super) fn pass(&mut self, input: &[f32], mut put: impl FnMut(&[f32])) {
        let mut mix = std::mem::take(&mut self.scratch);
        mix.clear();
        mix.extend_from_slice(input);
        let fade = self.fade_frames as f32;
        for frame in mix.chunks_exact_mut(2) {
            if self.fade_in_pos >= self.fade_frames {
                break;
            }
            if self.fade_in_pos == 0 && frame == [0.0, 0.0] {
                continue;
            }
            let gain = self.fade_in_pos as f32 / fade;
            frame[0] *= gain;
            frame[1] *= gain;
            self.fade_in_pos += 1;
        }
        let keep = (self.fade_frames * 2).min(mix.len());
        let split = mix.len() - keep;
        let mut held = std::mem::take(&mut self.held);
        if !held.is_empty() {
            put(&held);
            self.record(&held);
        }
        if split > 0 {
            put(&mix[..split]);
            self.record(&mix[..split]);
        }
        held.clear();
        held.extend_from_slice(&mix[split..]);
        self.held = held;
        self.scratch = mix;
    }

    /// Ramps the held tail to zero, emits it, and arms the next pass to fade in. Returns whether there was a tail.
    pub(super) fn fade_out(&mut self, mut put: impl FnMut(&[f32])) -> bool {
        if self.held.is_empty() {
            return false;
        }
        let mut tail = std::mem::take(&mut self.held);
        ramp_out(&mut tail);
        put(&tail);
        self.record(&tail);
        tail.clear();
        self.held = tail;
        self.arm_fade_in();
        true
    }
}

fn ramp_out(tail: &mut [f32]) {
    let frames = (tail.len() / 2) as f32;
    for (i, frame) in tail.chunks_exact_mut(2).enumerate() {
        let gain = (frames - 1.0 - i as f32) / frames;
        frame[0] *= gain;
        frame[1] *= gain;
    }
}

const METER_WINDOW_PASSES: u32 = 200;

#[derive(Clone, Copy, Debug)]
pub(super) struct PassTiming {
    pub at: Instant,
    pub queued_frames: Option<u64>,
    pub pass_frames: u64,
}

#[derive(Default)]
struct Meter {
    passes: u32,
    peak: f32,
    sum_sq: f64,
    samples: u64,
    clipped: u64,
    non_finite: u64,
    min_queued: Option<u64>,
    underruns: u32,
    max_gap: Duration,
    last_pass: Option<Instant>,
    primed: bool,
}

impl Meter {
    const fn new() -> Self {
        Self {
            passes: 0,
            peak: 0.0,
            sum_sq: 0.0,
            samples: 0,
            clipped: 0,
            non_finite: 0,
            min_queued: None,
            underruns: 0,
            max_gap: Duration::ZERO,
            last_pass: None,
            primed: false,
        }
    }

    fn add(&mut self, mix: &[f32], stats: MixStats, timing: PassTiming) -> Option<Meter> {
        self.passes += 1;
        self.peak = self.peak.max(stats.peak);
        self.sum_sq += mix.iter().map(|s| f64::from(*s) * f64::from(*s)).sum::<f64>();
        self.samples += mix.len() as u64;
        self.clipped += u64::from(stats.clipped);
        self.non_finite += u64::from(stats.non_finite);
        if let Some(queued) = timing.queued_frames {
            if queued >= timing.pass_frames {
                self.primed = true;
            }
            if self.primed {
                self.min_queued = Some(self.min_queued.map_or(queued, |m| m.min(queued)));
                if queued < timing.pass_frames {
                    self.underruns += 1;
                }
            }
        }
        if let Some(prev) = self.last_pass.replace(timing.at) {
            self.max_gap = self.max_gap.max(timing.at.saturating_duration_since(prev));
        }
        if self.passes < METER_WINDOW_PASSES {
            return None;
        }
        let last_pass = self.last_pass;
        let primed = self.primed;
        let mut window = std::mem::take(self);
        self.last_pass = last_pass;
        self.primed = primed;
        window.last_pass = None;
        Some(window)
    }

    fn rms(&self) -> f32 {
        if self.samples == 0 {
            return 0.0;
        }
        (self.sum_sq / self.samples as f64).sqrt() as f32
    }
}

static METER: Mutex<Meter> = Mutex::new(Meter::new());

fn log_window(window: &Meter) {
    let (peak, rms) = (window.peak, window.rms());
    let min_queued = window.min_queued.unwrap_or(0);
    let max_gap_ms = window.max_gap.as_secs_f32() * 1000.0;
    if window.clipped > 0 || window.non_finite > 0 {
        tracing::warn!(
            peak,
            rms,
            clipped = window.clipped,
            non_finite = window.non_finite,
            "spatial audio: the title's mix exceeded full scale"
        );
    } else {
        tracing::debug!(peak, rms, min_queued, max_gap_ms, "spatial audio: output level");
    }
    if window.underruns > 0 {
        tracing::info!(
            underruns = window.underruns,
            passes = window.passes,
            min_queued,
            max_gap_ms,
            "spatial audio: SDL queue ran below one pass; raise LARP_AUDIO_CUSHION_MS if this persists"
        );
    }
}

/// Logs the output level once per metering window, as a warning for out-of-range title samples, and at info when the SDL queue underran.
pub(super) fn report(mix: &[f32], stats: MixStats, timing: PassTiming) {
    let window = METER.lock().unwrap_or_else(|e| e.into_inner()).add(mix, stats, timing);
    if let Some(window) = window {
        log_window(&window);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sine(frames: usize, amplitude: f32) -> Vec<f32> {
        (0..frames)
            .map(|i| amplitude * (std::f32::consts::TAU * 440.0 * i as f32 / 48_000.0).sin())
            .collect()
    }

    #[test]
    fn stereo_beds_route_to_one_channel_at_unity() {
        assert_eq!(bed_gains(AUDIO_OBJECT_TYPE_FRONT_LEFT), (1.0, 0.0));
        assert_eq!(bed_gains(AUDIO_OBJECT_TYPE_FRONT_RIGHT), (0.0, 1.0));
        let mut mix = vec![0.0; 960];
        let s = sine(480, 0.5);
        accumulate(&mut mix, &s, 1.0, 0.0);
        for (i, v) in s.iter().enumerate() {
            assert_eq!(mix[i * 2], *v);
            assert_eq!(mix[i * 2 + 1], 0.0);
        }
    }

    #[test]
    fn every_bed_type_is_at_most_constant_power() {
        let types = [
            AUDIO_OBJECT_TYPE_FRONT_LEFT,
            AUDIO_OBJECT_TYPE_FRONT_RIGHT,
            AUDIO_OBJECT_TYPE_FRONT_CENTER,
            AUDIO_OBJECT_TYPE_LOW_FREQUENCY,
            AUDIO_OBJECT_TYPE_SIDE_LEFT,
            AUDIO_OBJECT_TYPE_SIDE_RIGHT,
            AUDIO_OBJECT_TYPE_BACK_LEFT,
            AUDIO_OBJECT_TYPE_BACK_RIGHT,
            AUDIO_OBJECT_TYPE_TOP_FRONT_LEFT,
            AUDIO_OBJECT_TYPE_TOP_FRONT_RIGHT,
            AUDIO_OBJECT_TYPE_TOP_BACK_LEFT,
            AUDIO_OBJECT_TYPE_TOP_BACK_RIGHT,
            AUDIO_OBJECT_TYPE_BACK_CENTER,
            AUDIO_OBJECT_TYPE_DYNAMIC,
        ];
        for t in types {
            let (l, r) = bed_gains(t);
            assert!(l * l + r * r <= 1.0 + 1e-6, "type {t:#x} gains ({l}, {r})");
        }
    }

    #[test]
    fn accumulate_stops_at_the_shorter_input() {
        let mut mix = vec![0.0; 8];
        accumulate(&mut mix, &[1.0, 1.0], 1.0, 1.0);
        assert_eq!(mix, [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0]);
        let mut short_mix = vec![0.0; 2];
        accumulate(&mut short_mix, &[0.5, 0.5, 0.5], 1.0, 1.0);
        assert_eq!(short_mix, [0.5, 0.5]);
    }

    #[test]
    fn finalize_leaves_in_range_audio_untouched() {
        let mut mix: Vec<f32> = sine(960, 0.9);
        let before = mix.clone();
        let stats = finalize(&mut mix);
        assert_eq!(mix, before);
        assert_eq!((stats.clipped, stats.non_finite), (0, 0));
        assert!(stats.peak <= 0.9 + 1e-6 && stats.peak > 0.89);
    }

    #[test]
    fn finalize_clamps_overs_and_silences_non_finite() {
        let mut mix = vec![2.5, -3.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.25, 1.0, -1.0];
        let stats = finalize(&mut mix);
        assert_eq!(mix, [1.0, -1.0, 0.0, 0.0, 0.0, 0.25, 1.0, -1.0]);
        assert_eq!(stats.clipped, 2);
        assert_eq!(stats.non_finite, 3);
        assert_eq!(stats.peak, 3.0);
        assert!(mix.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
    }

    fn dc_pass(frames: usize, level: f32) -> Vec<f32> {
        vec![level; frames * 2]
    }

    fn run_passes(d: &mut Declick, passes: usize, frames: usize, level: f32) -> Vec<f32> {
        let mut out = Vec::new();
        for _ in 0..passes {
            let mut mix = dc_pass(frames, level);
            d.pass(&mut mix, |chunk| out.extend_from_slice(chunk));
        }
        out
    }

    fn max_step(samples: &[f32]) -> f32 {
        samples
            .chunks_exact(2)
            .zip(samples.chunks_exact(2).skip(1))
            .map(|(a, b)| (b[0] - a[0]).abs().max((b[1] - a[1]).abs()))
            .fold(0.0, f32::max)
    }

    #[test]
    fn fade_length_is_four_milliseconds() {
        assert_eq!(Declick::new(48_000).fade_frames(), 192);
        assert_eq!(Declick::new(44_100).fade_frames(), 176);
    }

    #[test]
    fn first_pass_fades_in_from_exact_zero_without_clipping() {
        let mut d = Declick::new(48_000);
        let out = run_passes(&mut d, 3, 480, 0.8);
        assert_eq!((out[0], out[1]), (0.0, 0.0));
        assert!(out.iter().all(|s| s.is_finite() && (0.0..=0.8).contains(s)));
        let fade = d.fade_frames();
        assert!(out[..fade * 2].windows(2).step_by(2).all(|w| w[0] <= w[1] + 1e-6));
        assert!(out[fade * 2..out.len() - fade * 2].iter().all(|s| (*s - 0.8).abs() < 1e-6));
        assert!(max_step(&out) <= 0.8 / fade as f32 + 1e-6);
    }

    #[test]
    fn steady_state_passes_are_bit_exact_after_the_fade() {
        let mut d = Declick::new(48_000);
        run_passes(&mut d, 2, 480, 0.5);
        let out = run_passes(&mut d, 4, 480, 0.5);
        assert_eq!(out.len(), 4 * 480 * 2);
        assert!(out.iter().all(|s| *s == 0.5));
        assert!(d.has_tail());
    }

    #[test]
    fn nothing_is_lost_or_duplicated_across_passes() {
        let mut d = Declick::new(48_000);
        let mut out = Vec::new();
        let mut total_in = 0usize;
        for p in 0..10 {
            let mut mix: Vec<f32> = (0..960).map(|i| ((p * 960 + i) % 97) as f32 / 200.0 + 0.1).collect();
            total_in += mix.len();
            d.pass(&mut mix, |c| out.extend_from_slice(c));
        }
        d.fade_out(|c| out.extend_from_slice(c));
        assert_eq!(out.len(), total_in);
    }

    #[test]
    fn fade_out_ends_at_exact_zero_and_arms_the_next_fade_in() {
        let mut d = Declick::new(48_000);
        let mut out = run_passes(&mut d, 4, 480, 0.9);
        assert!(d.fade_out(|c| out.extend_from_slice(c)));
        let n = out.len();
        assert_eq!((out[n - 2], out[n - 1]), (0.0, 0.0));
        assert!(out.iter().all(|s| s.is_finite() && s.abs() <= 0.9 + 1e-6));
        assert!(max_step(&out) <= 0.9 / d.fade_frames() as f32 + 1e-6);
        assert!(!d.has_tail());
        assert!(!d.fade_out(|_| panic!("no tail left to emit")));
        let resumed = run_passes(&mut d, 2, 480, 0.9);
        assert_eq!((resumed[0], resumed[1]), (0.0, 0.0));
    }

    #[test]
    fn stop_then_start_is_continuous_across_the_gap() {
        let mut d = Declick::new(48_000);
        let mut out = run_passes(&mut d, 3, 480, 0.7);
        d.fade_out(|c| out.extend_from_slice(c));
        out.extend(run_passes(&mut d, 3, 480, 0.7));
        assert!(max_step(&out) <= 0.7 / d.fade_frames() as f32 + 1e-6);
    }

    #[test]
    fn leading_silence_does_not_consume_the_fade_in() {
        let mut d = Declick::new(48_000);
        let mut out = Vec::new();
        let mut silent = dc_pass(480, 0.0);
        d.pass(&mut silent, |c| out.extend_from_slice(c));
        let mut loud = dc_pass(480, 0.5);
        d.pass(&mut loud, |c| out.extend_from_slice(c));
        out.extend(run_passes(&mut d, 1, 480, 0.5));
        let first_audible = out.iter().position(|s| *s != 0.0).unwrap();
        assert!(out[first_audible] < 0.01);
        assert!(max_step(&out) <= 0.5 / d.fade_frames() as f32 + 1e-6);
    }

    #[test]
    fn reset_tail_continues_the_queued_audio_and_ends_at_zero() {
        let mut d = Declick::new(48_000);
        let mut played = Vec::new();
        for p in 0..8 {
            let mut mix: Vec<f32> = (0..960).map(|i| 0.5 * ((p * 960 + i) as f32 * 0.01).sin()).collect();
            d.pass(&mut mix, |c| played.extend_from_slice(c));
        }
        let queued = 1500u64;
        let next = played.len() - queued as usize * 2;
        let tail = d.fade_out_cleared(queued).expect("queued audio gets a tail");
        assert_eq!(tail.len(), d.fade_frames() * 2);
        let n = tail.len();
        assert_eq!((tail[n - 2], tail[n - 1]), (0.0, 0.0));
        let jump = (tail[0] - played[next]).abs().max((tail[1] - played[next + 1]).abs());
        assert!(jump <= 0.5 / d.fade_frames() as f32 + 1e-6, "jump {jump}");
        assert!(tail.iter().all(|s| s.is_finite() && s.abs() <= 0.5));
        assert!(!d.has_tail());
        let resumed = run_passes(&mut d, 2, 480, 0.4);
        assert_eq!((resumed[0], resumed[1]), (0.0, 0.0));
    }

    #[test]
    fn reset_with_an_empty_queue_has_no_tail_but_still_rearms_the_fade_in() {
        let mut d = Declick::new(48_000);
        run_passes(&mut d, 3, 480, 0.6);
        assert!(d.fade_out_cleared(0).is_none());
        let out = run_passes(&mut d, 2, 480, 0.6);
        assert_eq!((out[0], out[1]), (0.0, 0.0));
    }

    #[test]
    fn reset_with_a_short_queue_fades_only_what_is_left() {
        let mut d = Declick::new(48_000);
        run_passes(&mut d, 3, 480, 0.6);
        let tail = d.fade_out_cleared(40).unwrap();
        assert_eq!(tail.len(), 80);
        assert_eq!((tail[78], tail[79]), (0.0, 0.0));
    }

    #[test]
    fn underrun_recovery_drops_the_stale_tail_and_ramps_in() {
        let mut d = Declick::new(48_000);
        run_passes(&mut d, 3, 480, 0.6);
        d.recover_from_underrun();
        assert!(!d.has_tail());
        let out = run_passes(&mut d, 2, 480, 0.6);
        assert_eq!((out[0], out[1]), (0.0, 0.0));
        assert!(out.iter().all(|s| s.is_finite() && *s <= 0.6 + 1e-6));
    }

    #[test]
    fn passes_shorter_than_the_fade_still_ramp_across_passes() {
        let mut d = Declick::new(48_000);
        let out = run_passes(&mut d, 8, 48, 1.0);
        assert_eq!((out[0], out[1]), (0.0, 0.0));
        assert!(out.iter().all(|s| s.is_finite() && (0.0..=1.0).contains(s)));
        assert!(max_step(&out) <= 1.0 / d.fade_frames() as f32 + 1e-6);
    }

    #[test]
    fn full_scale_input_never_exceeds_full_scale_through_the_fades() {
        let mut d = Declick::new(48_000);
        let mut out = run_passes(&mut d, 3, 480, 1.0);
        d.fade_out(|c| out.extend_from_slice(c));
        assert!(out.iter().all(|s| s.is_finite() && s.abs() <= 1.0));
    }

    fn timing(t0: Instant, ms: u64, queued: Option<u64>) -> PassTiming {
        PassTiming {
            at: t0 + Duration::from_millis(ms),
            queued_frames: queued,
            pass_frames: 480,
        }
    }

    #[test]
    fn meter_window_reports_min_queued_underruns_and_max_gap() {
        let mut meter = Meter::new();
        let t0 = Instant::now();
        let mix = vec![0.0f32; 960];
        let stats = MixStats::default();
        let mut closed = None;
        for n in 0..METER_WINDOW_PASSES {
            let ms = u64::from(n) * 10 + if n >= 100 { 25 } else { 0 };
            let queued = match n {
                0 => Some(0),
                50 => Some(100),
                120 => Some(0),
                _ => Some(3000),
            };
            closed = meter.add(&mix, stats, timing(t0, ms, queued));
        }
        let window = closed.expect("window closes after the configured pass count");
        assert_eq!(window.passes, METER_WINDOW_PASSES);
        assert_eq!(window.underruns, 2);
        assert_eq!(window.min_queued, Some(0));
        assert_eq!(window.max_gap, Duration::from_millis(35));
        assert_eq!(meter.passes, 0);
        assert!(meter.last_pass.is_some());
    }

    #[test]
    fn healthy_window_reports_no_underruns_and_unknown_queue_is_ignored() {
        let mut meter = Meter::new();
        let t0 = Instant::now();
        let mut closed = None;
        for n in 0..METER_WINDOW_PASSES {
            closed = meter.add(&[0.0; 8], MixStats::default(), timing(t0, u64::from(n) * 10, None));
        }
        let window = closed.unwrap();
        assert_eq!((window.underruns, window.min_queued), (0, None));
        assert_eq!(window.max_gap, Duration::from_millis(10));
    }

    #[test]
    fn gap_between_windows_is_measured_against_the_previous_window() {
        let mut meter = Meter::new();
        let t0 = Instant::now();
        for n in 0..METER_WINDOW_PASSES {
            meter.add(&[0.0; 8], MixStats::default(), timing(t0, u64::from(n) * 10, Some(3000)));
        }
        meter.add(&[0.0; 8], MixStats::default(), timing(t0, 3000, Some(3000)));
        assert!(meter.max_gap >= Duration::from_millis(1000));
    }

    #[test]
    fn many_full_scale_voices_stay_inside_full_scale() {
        let mut mix = vec![0.0; 960];
        let s = sine(480, 1.0);
        for _ in 0..128 {
            let (l, r) = bed_gains(AUDIO_OBJECT_TYPE_DYNAMIC);
            accumulate(&mut mix, &s, l, r);
        }
        let stats = finalize(&mut mix);
        assert!(stats.clipped > 0);
        assert!(mix.iter().all(|v| v.abs() <= 1.0));
    }
}
