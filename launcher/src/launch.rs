//! Starting the game from a prepared installation: the native runtime, the translated shaders, the patched RADV and
//! libdrm in the work folder, the settings file. One environment serves gameplay and pipeline warm-up alike, so the
//! driver's shader cache they fill is the same one (RADV_DEBUG and the cache folder are part of its key).

use crate::{forward, radv, Event};
use std::{
    ffi::OsString,
    io,
    path::{Path, PathBuf},
    process::{Command, ExitStatus, Stdio},
    sync::mpsc,
};

/// The title executable inside the game folder.
pub const TITLE_EXE: &str = "game_scarlett_master.exe";

#[derive(Debug, Clone)]
pub struct Launch {
    /// The native runtime (runtime/build/linux/bootytrap).
    pub runtime: PathBuf,
    pub game: PathBuf,
    pub work: PathBuf,
    /// The runtime's settings file; None: the runtime's own default location.
    pub settings: Option<PathBuf>,
    /// The session's name: its log is work/logs/<name>.log, its captures work/captures/<name>.
    pub session: String,
}

impl Launch {
    pub fn shaders(&self) -> PathBuf {
        self.work.join("shaders/spirv")
    }

    pub fn log(&self) -> PathBuf {
        self.work.join("logs").join(format!("{}.log", self.session))
    }

    /// The patched libdrm (userptr support) the runtime loads ahead of the system's, when the work folder has it.
    pub fn libdrm(&self) -> Option<PathBuf> {
        Some(self.work.join("libdrm-userptr")).filter(|p| p.is_dir())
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
        let mut debug = std::env::var("RADV_DEBUG").unwrap_or_default();
        if !debug.split(',').any(|f| f == "nofmask") {
            if !debug.is_empty() {
                debug.push(',');
            }
            debug.push_str("nofmask");
        }
        set("RADV_DEBUG", debug.into());
        set("MESA_SHADER_CACHE_DIR", self.work.join("mesa-cache").into());
        set("MESA_SHADER_CACHE_MAX_SIZE", "16G".into());
        set("MALLOC_ARENA_MAX", "2".into());
        set("BOOTYTRAP_SHADERS", self.shaders().into());
        set("BOOTYTRAP_LOG_FILE", self.log().into());
        set("BOOTYTRAP_CAPTURE_DIR", self.work.join("captures").join(&self.session).into());
        if let Some(settings) = &self.settings {
            set("BOOTYTRAP_SETTINGS", settings.into());
        }
        env
    }

    /// The runtime's command line with the environment set; `extra` goes after the title's own arguments.
    pub fn command(&self, extra: &[OsString]) -> Command {
        let mut command = Command::new(&self.runtime);
        command
            .arg("--run")
            .arg(self.game.join(TITLE_EXE))
            .arg("--game-dir")
            .arg(&self.game)
            .arg("--overlay")
            .arg(self.work.join("overlay"))
            .arg("--cache")
            .arg(self.work.join("native-cache"))
            .arg("--execute")
            .args(extra)
            .envs(self.environment());
        command
    }

    /// Runs the game to its end, passing its output on; returns its exit status (a failing game is no error here).
    pub fn play(&self, emit: &mut dyn FnMut(Event)) -> io::Result<ExitStatus> {
        let problems = self.problems();
        if !problems.is_empty() {
            return Err(io::Error::new(io::ErrorKind::NotFound, problems.join("; ")));
        }
        for dir in [self.work.join("logs"), self.work.join("overlay"), self.work.join("native-cache")] {
            std::fs::create_dir_all(dir)?;
        }
        let mut command = self.command(&[]);
        emit(Event::Started {
            program: command.get_program().to_owned(),
            args: command.get_args().map(Into::into).collect(),
        });
        let mut child = command
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| io::Error::new(e.kind(), format!("could not start {}: {e}", self.runtime.display())))?;
        let (tx, rx) = mpsc::sync_channel(256);
        forward(child.stdout.take().expect("piped stdout"), false, tx.clone());
        forward(child.stderr.take().expect("piped stderr"), true, tx);
        for event in rx {
            emit(event?);
        }
        child.wait()
    }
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
    format!(
        "play-{year:04}{month:02}{day:02}-{:02}{:02}{:02}",
        rest / 3600,
        rest % 3600 / 60,
        rest % 60
    )
}

/// The runtime binary a build directory holds.
pub fn runtime_binary(build_dir: &Path) -> PathBuf {
    build_dir.join("bootytrap")
}
