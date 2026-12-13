//! The translator as a library: [`Options`] for one run, and [`translate_dir`] over a folder of console listings into
//! SPIR-V modules and the `index.json` the runtime creates its pipelines from.
//!
//! ```no_run
//! let report = rdna2spirv::translate_dir("shaders/dxbc/disasm".as_ref(), "shaders/spirv".as_ref(), &rdna2spirv::Options::raw())?;
//! println!("{} of {} translated", report.translated, report.total);
//! # Ok::<(), rdna2spirv::Error>(())
//! ```
//!
//! One translation runs at a time in a process: the emitter still keeps its options process-wide, so a call waits
//! for the one before it.

use std::path::{Path, PathBuf};
use std::sync::Mutex;

pub use crate::emit::Fma;

/// Which instructions the emitter may hand to an RDNA GPU as its own (`--shader-profile`)
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Profile {
    /// Every RDNA2 instruction lowered to portable SPIR-V
    #[default]
    Portable,
    /// RDNA's own operations where SPIR-V has them
    Rdna,
}

/// The options of one translation; each field is the command-line flag of the same name
#[derive(Clone, Debug)]
pub struct Options {
    pub profile: Profile,
    /// A wave64 program as two emulated halves of 32 lanes (`--wave64-emulate`)
    pub wave64_emulate: bool,
    /// Console T#/S# words as RADV's descriptors, for the patched RADV (`--raw-descriptors`)
    pub raw_descriptors: bool,
    /// MUBUF/MTBUF/s_buffer_load as hardware operations on the console V# (`--native-buffers`)
    pub native_buffers: bool,
    /// Native f16 FMAs and conversions (`--native-f16`)
    pub native_f16: bool,
    /// Native float rounding, float-to-int, min/max and clamp (`--native-float`)
    pub native_float: bool,
    /// The subgroup's own lane count (`--native-subgroup`)
    pub native_subgroup: bool,
    /// Further native operations by name (`--native-ops a,b,..`)
    pub native_ops: Vec<String>,
    /// Guards as selects instead of structured ifs (`--select-guards`)
    pub select_guards: bool,
    /// Lane bits by arithmetic instead of from the ballot (`--arith-lane-bits`)
    pub arith_lane_bits: bool,
    /// A mesh shader's workgroup index as the runtime passes it (`--ms-workgroup-index`)
    pub ms_workgroup_index: bool,
    /// The BVH node test as the patched RADV's instruction (`--bvh-native`)
    pub bvh_native: bool,
    /// How `v_fma_*` round once (`--fma glsl|khr|exact`)
    pub fma: Fma,
    /// Each module through spirv-val (off: `--no-validate`)
    pub validate: bool,
    /// Write the modules; off writes the index alone (`--index-only`)
    pub modules: bool,
    /// The first `limit` listings only (`--limit N`)
    pub limit: Option<usize>,
    /// Worker threads (`--jobs N`); None: every core
    pub jobs: Option<std::num::NonZeroUsize>,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            profile: Profile::Portable,
            wave64_emulate: false,
            raw_descriptors: false,
            native_buffers: false,
            native_f16: false,
            native_float: false,
            native_subgroup: false,
            native_ops: Vec::new(),
            select_guards: false,
            arith_lane_bits: false,
            ms_workgroup_index: false,
            bvh_native: false,
            fma: Fma::Glsl,
            validate: true,
            modules: true,
            limit: None,
            jobs: None,
        }
    }
}

impl Options {
    /// The `raw` shader profile: console descriptors and buffers handed to the patched RADV as they are, native
    /// f16, float and subgroup operations, single-rounding FMAs (OpFmaKHR), the hardware BVH test and the mesh
    /// workgroup index
    pub fn raw() -> Self {
        Options {
            raw_descriptors: true,
            native_buffers: true,
            native_f16: true,
            native_float: true,
            native_subgroup: true,
            fma: Fma::Khr,
            bvh_native: true,
            ms_workgroup_index: true,
            ..Options::default()
        }
    }

    /// The `rdna` shader profile
    pub fn rdna() -> Self {
        Options {
            profile: Profile::Rdna,
            ..Options::default()
        }
    }
}

/// How far a translation is, for a progress display
#[derive(Clone, Copy, Debug)]
pub struct Progress {
    pub done: usize,
    pub total: usize,
    pub seconds: f64,
}

/// What a translation did
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// Listings found (after `limit`)
    pub total: usize,
    /// Listings translated (and validated, with `validate`); the rest were refused
    pub translated: usize,
    /// Whether the modules went through spirv-val
    pub validated: bool,
    /// Why listings were refused, grouped, most frequent first
    pub refused: Vec<(String, usize)>,
    /// Translated shaders that read what the translation does not provide: (shader, note)
    pub notes: Vec<(String, String)>,
    pub seconds: f64,
}

/// The summary the command line prints: the counts, the refusal reasons (25 most frequent) and every note
impl std::fmt::Display for Report {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(
            f,
            "{} shaders: {} translated{}, {:.1} s",
            self.total,
            self.translated,
            if self.validated { " and pass spirv-val" } else { "" },
            self.seconds
        )?;
        for (why, n) in self.refused.iter().take(25) {
            writeln!(f, "  {n:6}  {why}")?;
        }
        if !self.notes.is_empty() {
            writeln!(
                f,
                "notes: {} (translated, but reading what the translation does not provide)",
                self.notes.len()
            )?;
            for (name, note) in &self.notes {
                writeln!(f, "  {name}: {note}")?;
            }
        }
        Ok(())
    }
}

/// Why a translation could not run (a shader the translator refuses is a [`Report`] entry, not an error)
#[derive(Debug)]
pub enum Error {
    /// An option the translator does not take
    Option(String),
    /// A file or folder it could not read or write
    Io { path: PathBuf, source: std::io::Error },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Option(why) => write!(f, "{why}"),
            Error::Io { path, source } => write!(f, "{}: {source}", path.display()),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            Error::Option(_) => None,
        }
    }
}

/// Every listing (`*.s`) in `src` translated into `out`: `<name>.spv` each, a refused one's earlier module removed,
/// and `out/index.json` merged with the one there and renamed into place last, so its presence means the run
/// finished
pub fn translate_dir(src: &Path, out: &Path, options: &Options) -> Result<Report, Error> {
    translate_dir_with(src, out, options, &mut |_| {})
}

/// [`translate_dir`], calling `progress` on this thread about four times a second while the workers run
pub fn translate_dir_with(
    src: &Path,
    out: &Path,
    options: &Options,
    progress: &mut dyn FnMut(Progress),
) -> Result<Report, Error> {
    configured(options, || crate::batch::produce(src, out, options, progress))?
}

/// `f` with the emitter set up for `options`, one translation at a time in the process
pub(crate) fn configured<T>(options: &Options, f: impl FnOnce() -> T) -> Result<T, Error> {
    static RUN: Mutex<()> = Mutex::new(());
    let _guard = RUN.lock().unwrap_or_else(|error| error.into_inner());
    use crate::emit::{self, Native, set_native};
    emit::set_default_rdna_profile(options.profile == Profile::Rdna);
    emit::set_emulate_wave64(options.wave64_emulate);
    emit::set_native_buffers(options.native_buffers);
    emit::set_raw_descriptors(options.raw_descriptors);
    emit::set_select_guards(options.select_guards);
    emit::set_arith_lane_bits(options.arith_lane_bits);
    emit::set_ms_workgroup_index(options.ms_workgroup_index);
    emit::set_bvh_native(options.bvh_native);
    emit::set_fma(options.fma);
    emit::clear_native_ops();
    if options.native_f16 {
        set_native(Native::F16Fma, true);
        set_native(Native::F16Convert, true);
        // calibrated 12-13 on the RX 6750 XT against the exact lowering: 0 of 65,536 lanes differ
        set_native(Native::F16Pack, true);
    }
    if options.native_float {
        set_native(Native::FloatRound, true);
        set_native(Native::FloatToInt, true);
        set_native(Native::FloatMinmax, true);
        set_native(Native::FloatClamp, true);
    }
    if options.native_subgroup {
        set_native(Native::LaneCount, true);
        set_native(Native::LanePattern, true);
    }
    if !options.native_ops.is_empty() {
        emit::set_native_ops(&options.native_ops.join(",")).map_err(Error::Option)?;
    }
    Ok(f())
}
