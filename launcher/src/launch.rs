//! Starting the game from a prepared installation: the native runtime, the translated shaders, the patched RADV and
//! libdrm in the work folder, the settings file. One environment serves gameplay and pipeline warm-up alike, so the
//! driver's shader cache they fill is the same one (RADV_DEBUG and the cache folder are part of its key).
//!
//! Two kinds of options: `LaunchOptions`, the player's (a memory cap and the VRAM guard, both protecting the desktop),
//! and `Developer`, the developer panel's (profilers, RenderDoc, GPU markers with a umr dump on the first stall, ...).

use crate::{forward, radv, Event};
use serde::{Deserialize, Serialize};
use std::{
    ffi::OsString,
    fs, io,
    os::unix::process::CommandExt,
    path::{Path, PathBuf},
    process::{Command, ExitStatus, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    thread,
    time::Duration,
};

/// The title executable inside the game folder.
pub const TITLE_EXE: &str = "game_scarlett_master.exe";

/// The player's protections, each one switchable.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LaunchOptions {
    /// Run in a systemd scope with this memory cap (GiB), so the kernel stops the game, not the desktop, when RAM runs
    /// out. None: no cap.
    pub memory_limit_gib: Option<u32>,
    /// Stop the game before VRAM or GTT runs out, which stalls the whole desktop.
    pub vram_guard: bool,
    /// How far below the card's VRAM the guard stops the game (MiB).
    pub vram_headroom_mib: u64,
    /// How far below the card's GTT the guard stops it (MiB): what the desktop keeps.
    pub gtt_headroom_mib: u64,
}

/// The guard's limits on this machine's card, in MiB.
#[derive(Debug, Clone, Copy)]
pub struct GuardLimits {
    pub vram_total: u64,
    pub vram_limit: u64,
    pub gtt_total: u64,
    pub gtt_limit: u64,
}

/// Where the guard stops the game with these options; None without an AMD card.
pub fn guard_limits(o: &LaunchOptions) -> Option<GuardLimits> {
    let card = AmdCard::find()?;
    let vram_total = card.read_mib("mem_info_vram_total")?;
    let gtt_total = card.read_mib("mem_info_gtt_total")?;
    Some(GuardLimits {
        vram_total,
        vram_limit: vram_total.saturating_sub(o.vram_headroom_mib),
        gtt_total,
        gtt_limit: gtt_total.saturating_sub(o.gtt_headroom_mib),
    })
}

impl Default for LaunchOptions {
    fn default() -> Self {
        Self { memory_limit_gib: Some(16), vram_guard: true, vram_headroom_mib: 768, gtt_headroom_mib: 1536 }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum Profiler {
    #[default]
    None,
    /// samply, the whole process (<logs>/<session>.samply.json.gz).
    Samply,
    /// perf record with call graphs (<logs>/<session>.perf.data).
    Perf,
}

/// The developer panel.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Developer {
    pub profiler: Profiler,
    /// Through the patched RenderDoc in <work>/renderdoc: F12 captures into <work>/captures/<session>/rdc.
    pub renderdoc: bool,
    /// RenderDoc's soft memory limit (MiB) for its batches of initial states; None: 256.
    pub renderdoc_memory_mib: Option<u32>,
    /// GPU breadcrumbs in every list; a device loss leaves a hang package.
    pub gpu_markers: bool,
    /// With the markers: umr dumps the GPU's waves and CP state on the first stalled list (needs a setuid umr).
    pub umr_on_stall: bool,
    /// RADV_DEBUG=hang: dumps on a GPU hang (every submission waits; changes RADV's cache key: a full recompile).
    pub radv_hang: bool,
    /// Map and bind only, listing the imports nobody serves; nothing runs.
    pub bind_only: bool,
    /// Seconds before the run is ended with SIGABRT (a core with every thread's stack).
    pub time_limit_s: Option<u64>,
    /// The VRAM guard logs what it sees but stops nothing.
    pub guard_log_only: bool,
    /// An empty overlay (the game's own file writes) for this run.
    pub clear_overlay: bool,
    /// More environment, NAME=VALUE: wins over the settings file.
    pub environment: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Launch {
    /// The native runtime (runtime/build/linux/bootytrap).
    pub runtime: PathBuf,
    pub repo: PathBuf,
    pub game: PathBuf,
    pub work: PathBuf,
    /// The runtime's settings file; None: the runtime's own default location.
    pub settings: Option<PathBuf>,
    /// The save folder; None: the runtime's default.
    pub saves: Option<PathBuf>,
    /// The session's name: its log is <work>/runs/<name>.log, its captures <work>/captures/<name>.
    pub session: String,
    pub options: LaunchOptions,
    pub developer: Developer,
}

impl Launch {
    pub fn shaders(&self) -> PathBuf {
        self.work.join("shaders/spirv")
    }

    pub fn logs(&self) -> PathBuf {
        self.work.join("runs")
    }

    pub fn log(&self) -> PathBuf {
        self.logs().join(format!("{}.log", self.session))
    }

    pub fn captures(&self) -> PathBuf {
        self.work.join("captures").join(&self.session)
    }

    pub fn overlay(&self) -> PathBuf {
        self.work.join("overlay")
    }

    /// The patched libdrm (userptr support) the runtime loads ahead of the system's, when the work folder has it.
    pub fn libdrm(&self) -> Option<PathBuf> {
        Some(self.work.join("libdrm-userptr")).filter(|p| p.is_dir())
    }

    /// The FSPX pipeline warm-up as its own process: every FSPX compute pipeline compiled once into the driver's
    /// cache, then the process ends (BOOTYTRAP_WARM_EXIT). The same environment as play, so play finds what it filled.
    pub fn warm_up(mut self, threads: Option<u64>) -> Self {
        let d = &mut self.developer;
        d.environment.extend(
            ["BOOTYTRAP_WARM=fspx", "BOOTYTRAP_WARM_EXIT=1", "BOOTYTRAP_WARM_BUDGET_MB=0", "BOOTYTRAP_WARM_RESERVE_MB=1024"]
                .map(String::from),
        );
        if let Some(n) = threads {
            d.environment.push(format!("BOOTYTRAP_WARM_THREADS={n}"));
        }
        d.time_limit_s.get_or_insert(5400);
        self
    }

    fn renderdoc(&self) -> PathBuf {
        self.work.join("renderdoc")
    }

    /// What is missing before a launch can work, one line each.
    pub fn problems(&self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.runtime.is_file() {
            out.push(format!("no runtime at {} (build it: launcher runtime)", self.runtime.display()));
        }
        if !self.game.join(TITLE_EXE).is_file() {
            out.push(format!("no {TITLE_EXE} in {}", self.game.display()));
        }
        if !self.shaders().join("index.json").is_file() {
            out.push(format!("no translated shaders in {} (prepare them: launcher shaders)", self.shaders().display()));
        }
        if radv::icd(&self.work).is_none() {
            out.push(format!("no patched RADV in {} (prepare it: launcher driver)", self.work.join("radv").display()));
        }
        let d = &self.developer;
        if d.renderdoc && !self.renderdoc().join("build/bin/renderdoccmd").is_file() {
            out.push(format!("no patched RenderDoc in {}", self.renderdoc().display()));
        }
        for (on, tool) in [(d.profiler == Profiler::Samply, "samply"), (d.profiler == Profiler::Perf, "perf")] {
            if on && !on_path(tool) {
                out.push(format!("{tool} is not installed"));
            }
        }
        if d.gpu_markers && d.umr_on_stall && !on_path("umr") {
            out.push("umr is not installed (or turn off the umr dump)".into());
        }
        out
    }

    /// The environment for gameplay and warm-up: added to the inherited one.
    pub fn environment(&self) -> Vec<(OsString, OsString)> {
        let mut env: Vec<(OsString, OsString)> = Vec::new();
        let mut set = |k: &str, v: OsString| env.push((k.into(), v));
        if let Some(icd) = radv::icd(&self.work) {
            set("VK_ICD_FILENAMES", icd.into());
        }
        if let Some(dir) = self.libdrm() {
            let mut path = dir.into_os_string();
            if let Some(old) = std::env::var_os("LD_LIBRARY_PATH").filter(|p| !p.is_empty()) {
                path.push(":");
                path.push(old);
            }
            set("LD_LIBRARY_PATH", path);
        }
        // The runtime writes RADV's descriptors into the game's heap, which have no FMASK words
        let mut debug: Vec<String> = std::env::var("RADV_DEBUG")
            .unwrap_or_default()
            .split(',')
            .filter(|f| !f.is_empty())
            .map(str::to_string)
            .collect();
        let mut flag = |f: &str| {
            if !debug.iter().any(|d| d == f) {
                debug.push(f.into());
            }
        };
        flag("nofmask");
        if self.developer.radv_hang {
            flag("hang");
        }
        set("RADV_DEBUG", debug.join(",").into());
        set("MESA_SHADER_CACHE_DIR", self.work.join("mesa-cache").into());
        set("MESA_SHADER_CACHE_MAX_SIZE", "16G".into());
        set("MALLOC_ARENA_MAX", "2".into());
        set("BOOTYTRAP_SHADERS", self.shaders().into());
        set("BOOTYTRAP_LOG_FILE", self.log().into());
        set("BOOTYTRAP_CAPTURE_DIR", self.captures().into());
        if let Some(settings) = &self.settings {
            set("BOOTYTRAP_SETTINGS", settings.into());
        }
        if let Some(saves) = &self.saves {
            set("BOOTYTRAP_SAVE_DIR", saves.into());
        }
        let d = &self.developer;
        if d.gpu_markers {
            set("BOOTYTRAP_GPU_MARKERS", "1".into());
            // the stall report well before the kernel's ring reset, so umr catches the waves (sp206); no copies of
            // indirect group counts behind a full wait, which serialised the GPU (12-10)
            set("BOOTYTRAP_STALL_MS", "400".into());
            set("BOOTYTRAP_GPU_MARKERS_ARGS", "0".into());
        }
        if d.radv_hang {
            set("BOOTYTRAP_VK_GRAPHICS_FAMILY_ONLY", "1".into());
            set("BOOTYTRAP_VK_MAX_QUEUES_PER_FAMILY", "1".into());
            if let Some(card) = AmdCard::find() {
                set("RADV_UMR_EXTRA_ARGS", format!("--by-pci {}", card.pci).into());
            }
        }
        if d.renderdoc {
            let rdoc = self.renderdoc();
            set("VK_ADD_IMPLICIT_LAYER_PATH", rdoc.join("layer").into());
            set("DISABLE_VULKAN_RENDERDOC_CAPTURE_1_46", "1".into());
            // RenderDoc's layer offers only X11 surfaces and reads F12 through X11 (test128)
            set("SDL_VIDEO_DRIVER", "x11".into());
            set("RENDERDOC_DEBUG_LOG_FILE", self.captures().join("rdc/renderdoc.log").into());
            // a capture's shadow copies need the memory the caches would take (test128: OOM while writing)
            set("BOOTYTRAP_SPIRV_CACHE_MB", "1024".into());
            set("BOOTYTRAP_DSTORAGE_CACHE_MB", "0".into());
            // a capture holds the present thread longer than the freeze watch allows
            set("BOOTYTRAP_FREEZE_MS", "0".into());
        }
        for pair in &d.environment {
            if let Some((k, v)) = pair.split_once('=') {
                env.push((k.into(), v.into()));
            }
        }
        env
    }

    /// The memory cap for this run (GiB): a RenderDoc capture holds far more memory than a run.
    fn memory_limit(&self) -> Option<u32> {
        let cap = self.options.memory_limit_gib?;
        Some(if self.developer.renderdoc { cap.max(28) } else { cap })
    }

    /// The full command: the systemd scope, the developer wrappers and the runtime with its arguments.
    pub fn command(&self) -> Command {
        let mut argv: Vec<OsString> = Vec::new();
        if let Some(gib) = self.memory_limit().filter(|_| on_path("systemd-run")) {
            argv.extend(["systemd-run", "--user", "--scope", "-q", "-p"].map(OsString::from));
            argv.push(format!("MemoryMax={gib}G").into());
            argv.extend(["-p", "MemorySwapMax=40G"].map(OsString::from));
        }
        let d = &self.developer;
        if d.renderdoc {
            argv.push(self.renderdoc().join("build/bin/renderdoccmd").into());
            argv.extend(["capture", "-w", "-d"].map(OsString::from));
            argv.push(self.work.clone().into());
            argv.extend(["--opt-hook-children", "--opt-soft-memory-limit"].map(OsString::from));
            argv.push(d.renderdoc_memory_mib.unwrap_or(256).to_string().into());
            argv.push("-c".into());
            argv.push(self.captures().join("rdc/frame").into());
        }
        match d.profiler {
            Profiler::None => {}
            Profiler::Samply => {
                argv.extend(["samply", "record", "-s", "-r", "1000", "-o"].map(OsString::from));
                argv.push(self.logs().join(format!("{}.samply.json.gz", self.session)).into());
                argv.push("--".into());
            }
            Profiler::Perf => {
                argv.extend(["perf", "record", "-g", "-F", "999", "-o"].map(OsString::from));
                argv.push(self.logs().join(format!("{}.perf.data", self.session)).into());
                argv.push("--".into());
            }
        }
        if let Some(secs) = d.time_limit_s {
            argv.extend(["timeout", "-s", "ABRT", "-k", "5"].map(OsString::from));
            argv.push(secs.to_string().into());
        }
        argv.push(self.runtime.clone().into());
        argv.push("--run".into());
        argv.push(self.game.join(TITLE_EXE).into());
        argv.push("--game-dir".into());
        argv.push(self.game.clone().into());
        argv.push("--overlay".into());
        argv.push(self.overlay().into());
        argv.push("--cache".into());
        argv.push(self.work.join("native-cache").into());
        if !d.bind_only {
            argv.push("--execute".into());
        }
        let mut command = Command::new(&argv[0]);
        command.args(&argv[1..]).envs(self.environment());
        command
    }

    fn prepare_folders(&self) -> io::Result<()> {
        if self.developer.clear_overlay && self.overlay().exists() {
            fs::remove_dir_all(self.overlay())?;
        }
        for dir in [self.logs(), self.overlay(), self.work.join("native-cache"), self.captures()] {
            fs::create_dir_all(dir)?;
        }
        fs::write(self.log(), b"")?;
        if self.developer.renderdoc {
            // RenderDoc unlinks its log on a clean exit: a second name keeps it (test128's capture was corrupt and the
            // log that names each section's written length was gone)
            let rdc = self.captures().join("rdc");
            fs::create_dir_all(&rdc)?;
            let (log, kept) = (rdc.join("renderdoc.log"), rdc.join("renderdoc-kept.log"));
            let _ = fs::remove_file(&log);
            let _ = fs::remove_file(&kept);
            fs::write(&log, b"")?;
            fs::hard_link(&log, &kept)?;
        }
        Ok(())
    }

    /// Runs the game to its end, passing its output on; returns its exit status (a failing game is no error here).
    pub fn play(&self, emit: &mut dyn FnMut(Event)) -> io::Result<ExitStatus> {
        self.play_watched(emit, &std::sync::atomic::AtomicU32::new(0))
    }

    /// As `play`, publishing the run's process group in `group` while it runs (0 before and after) for `stop`.
    pub fn play_watched(
        &self,
        emit: &mut dyn FnMut(Event),
        group: &std::sync::atomic::AtomicU32,
    ) -> io::Result<ExitStatus> {
        let problems = self.problems();
        if !problems.is_empty() {
            return Err(io::Error::new(io::ErrorKind::NotFound, problems.join("; ")));
        }
        self.prepare_folders()?;
        let mut command = self.command();
        emit(Event::Started {
            program: command.get_program().to_owned(),
            args: command.get_args().map(Into::into).collect(),
        });
        // its own process group: the guard finds the game among the wrappers by it
        let mut child = command
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| io::Error::new(e.kind(), format!("could not start {:?}: {e}", command.get_program())))?;
        let published = group;
        let group = child.id();
        published.store(group, Ordering::Relaxed);
        let (tx, rx) = mpsc::sync_channel(256);
        forward(child.stdout.take().expect("piped stdout"), false, tx.clone());
        forward(child.stderr.take().expect("piped stderr"), true, tx.clone());
        let done = Arc::new(AtomicBool::new(false));
        let guard = self.options.vram_guard.then(|| {
            let limits = guard_limits(&self.options);
            let (done, tx, log_only) = (done.clone(), tx.clone(), self.developer.guard_log_only);
            thread::spawn(move || vram_guard(group, limits, log_only, &done, &tx))
        });
        drop(tx);
        let mut umr_done = !(self.developer.gpu_markers && self.developer.umr_on_stall);
        let mut handle = |event: Event| {
            if !umr_done {
                if let Event::Output { bytes, .. } = &event {
                    if String::from_utf8_lossy(bytes).contains("has not finished, at command") {
                        umr_done = true;
                        let dir = self.captures();
                        thread::spawn(move || umr_dump(&dir));
                    }
                }
            }
            emit(event);
        };
        // the guard holds a sender until the end: the game's exit, not the channel's, ends the loop
        let status = loop {
            match rx.recv_timeout(Duration::from_millis(200)) {
                Ok(event) => handle(event?),
                Err(mpsc::RecvTimeoutError::Timeout) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                    if let Some(status) = child.try_wait()? {
                        // what the readers still hold
                        thread::sleep(Duration::from_millis(100));
                        while let Ok(event) = rx.try_recv() {
                            handle(event?);
                        }
                        break status;
                    }
                }
            }
        };
        done.store(true, Ordering::Relaxed);
        published.store(0, Ordering::Relaxed);
        if let Some(guard) = guard {
            let _ = guard.join();
        }
        Ok(status)
    }
}

/// Ends a running game (a process group `play_watched` published): SIGTERM to the runtime's processes only, so a
/// wrapping profiler or RenderDoc still finishes its file; SIGKILL to them 5 s later if they are still there.
pub fn stop(group: u32) {
    if group == 0 {
        return;
    }
    let signal = |sig: &str| {
        for pid in game_processes(group) {
            let _ = Command::new("kill").args([sig, &pid.to_string()]).status();
        }
    };
    signal("-TERM");
    thread::spawn(move || {
        thread::sleep(Duration::from_secs(5));
        for pid in game_processes(group) {
            let _ = Command::new("kill").args(["-KILL", &pid.to_string()]).status();
        }
    });
}

fn on_path(tool: &str) -> bool {
    std::env::var_os("PATH").is_some_and(|paths| std::env::split_paths(&paths).any(|d| d.join(tool).is_file()))
}

/// The AMD card's sysfs device folder and PCI address.
pub struct AmdCard {
    pub device: PathBuf,
    pub pci: String,
}

impl AmdCard {
    pub fn find() -> Option<Self> {
        let mut cards: Vec<_> = fs::read_dir("/sys/class/drm")
            .ok()?
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.starts_with("card") && !n.contains('-'))
            })
            .collect();
        cards.sort();
        cards.into_iter().map(|c| c.join("device")).find_map(|device| {
            let vendor = fs::read_to_string(device.join("vendor")).ok()?;
            if vendor.trim() != "0x1002" || !device.join("mem_info_vram_used").is_file() {
                return None;
            }
            let pci = fs::canonicalize(&device).ok()?.file_name()?.to_str()?.to_string();
            Some(Self { device, pci })
        })
    }

    fn read_mib(&self, name: &str) -> Option<u64> {
        fs::read_to_string(self.device.join(name)).ok()?.trim().parse::<u64>().ok().map(|b| b >> 20)
    }
}

// The processes of `group` that are the runtime (not the wrappers: a killed samply writes no profile, sp485)
fn game_processes(group: u32) -> Vec<u32> {
    let Ok(entries) = fs::read_dir("/proc") else { return Vec::new() };
    entries
        .flatten()
        .filter_map(|e| e.file_name().to_str()?.parse::<u32>().ok())
        .filter(|pid| {
            let stat = fs::read_to_string(format!("/proc/{pid}/stat")).unwrap_or_default();
            // after the ")" that ends the name: state, ppid, pgrp
            let pgrp = stat.rsplit_once(')').and_then(|(_, rest)| rest.split_whitespace().nth(2)?.parse::<u32>().ok());
            let comm = fs::read_to_string(format!("/proc/{pid}/comm")).unwrap_or_default();
            pgrp == Some(group) && comm.trim() == "bootytrap"
        })
        .collect()
}

fn vram_guard(
    group: u32,
    limits: Option<GuardLimits>,
    log_only: bool,
    done: &AtomicBool,
    tx: &mpsc::SyncSender<io::Result<Event>>,
) {
    let Some(card) = AmdCard::find() else { return };
    let (vram_max, gtt_max) = (limits.map(|l| l.vram_limit), limits.map(|l| l.gtt_limit));
    let say = |text: String| {
        let _ = tx.send(Ok(Event::Output { stderr: true, bytes: format!("launcher: {text}\n").into_bytes() }));
    };
    let mut last_log = std::time::Instant::now();
    while !done.load(Ordering::Relaxed) {
        thread::sleep(Duration::from_secs(1));
        let (Some(vram), Some(gtt)) = (card.read_mib("mem_info_vram_used"), card.read_mib("mem_info_gtt_used")) else {
            continue;
        };
        if log_only {
            if last_log.elapsed() >= Duration::from_secs(2) {
                last_log = std::time::Instant::now();
                say(format!("VRAM guard: VRAM {vram} MiB, GTT {gtt} MiB"));
            }
            continue;
        }
        let over = match (vram_max, gtt_max) {
            (Some(v), _) if vram > v => Some(format!("VRAM {vram} MiB over {v} MiB")),
            (_, Some(g)) if gtt > g => Some(format!("GTT {gtt} MiB over {g} MiB")),
            _ => None,
        };
        if let Some(why) = over {
            let pids = game_processes(group);
            for pid in &pids {
                let _ = Command::new("kill").args(["-9", &pid.to_string()]).status();
            }
            if !pids.is_empty() {
                say(format!("VRAM guard stopped the game: {why}, before the desktop stalls"));
                return;
            }
        }
    }
}

// The waves of the first stalled list, straight from the SQ (no ring name: umr follows no IBs; no disassembly), then
// the CP/SPI state, before the kernel resets the ring (sp205, sp241, test15)
fn umr_dump(dir: &Path) {
    let Some(card) = AmdCard::find() else { return };
    let waves = Command::new("umr")
        .args(["--by-pci", &card.pci, "-O", "bits,halt_waves,wave64,no_disasm", "-go", "0", "--waves"])
        .output();
    if let Ok(out) = waves {
        let _ = fs::write(dir.join("umr-waves.txt"), [out.stdout, out.stderr].concat());
    }
    let mut regs = Vec::new();
    for _ in 0..3 {
        let mut c = Command::new("umr");
        c.args(["--by-pci", &card.pci, "-O", "bits"]);
        for r in [
            "mmGRBM_STATUS", "mmGRBM_STATUS2", "mmGRBM_STATUS_SE0", "mmCP_STAT", "mmCP_CPF_STATUS",
            "mmCP_CPF_BUSY_STAT", "mmCP_CPF_STALLED_STAT1", "mmCP_CPC_STATUS", "mmCP_CPC_BUSY_STAT",
            "mmCP_CPC_STALLED_STAT1", "mmCP_ME_CNTL",
        ] {
            c.args(["-r", &format!("*.{r}")]);
        }
        if let Ok(out) = c.output() {
            regs.extend(out.stdout);
            regs.extend(out.stderr);
        }
    }
    let _ = fs::write(dir.join("umr-regs.txt"), regs);
    let _ = Command::new("umr").args(["--by-pci", &card.pci, "-go", "1"]).output();
}

/// A session name from the time: play-YYYYmmdd-HHMMSS (UTC).
pub fn session_name() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let (days, rest) = (secs / 86400, secs % 86400);
    // civil date from days since 1970-01-01 (Howard Hinnant's algorithm)
    let z = days as i64 + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + i64::from(month <= 2);
    format!("play-{year:04}{month:02}{day:02}-{:02}{:02}{:02}", rest / 3600, rest % 3600 / 60, rest % 60)
}

/// The runtime binary a build directory holds.
pub fn runtime_binary(build_dir: &Path) -> PathBuf {
    build_dir.join("bootytrap")
}
