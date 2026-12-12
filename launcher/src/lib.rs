//! Build operations shared by the terminal and GTK launcher.

pub mod game;
pub mod launch;
pub mod preflight;
pub mod radv;
mod shaders;
pub mod switches;

use serde::{Deserialize, Serialize};
use std::{
    ffi::{OsStr, OsString},
    io::{self, BufRead, BufReader, Read},
    num::NonZeroUsize,
    path::PathBuf,
    process::{Command, Stdio},
    sync::mpsc,
    thread,
};

#[derive(Clone, Copy, Debug, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum ShaderProfile {
    Auto,
    Portable,
    Rdna,
    Raw,
}

impl ShaderProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Portable => "portable",
            Self::Rdna => "rdna",
            Self::Raw => "raw",
        }
    }
}

#[derive(Debug)]
pub struct RuntimeBuild {
    pub repo: PathBuf,
    pub build_dir: PathBuf,
    pub jobs: NonZeroUsize,
    /// The native Linux runtime (an ELF on larp-loader) instead of the Windows build run under Wine.
    pub native: bool,
}

#[derive(Debug)]
pub struct ShaderBuild {
    pub repo: PathBuf,
    pub game: PathBuf,
    pub work: PathBuf,
    pub jobs: NonZeroUsize,
    pub profile: ShaderProfile,
}

#[derive(Debug)]
pub enum Event {
    Started {
        program: OsString,
        args: Vec<OsString>,
    },
    Output {
        stderr: bool,
        bytes: Vec<u8>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Config {
    pub repo: PathBuf,
    pub game: Option<PathBuf>,
    pub work: Option<PathBuf>,
    pub build_dir: Option<PathBuf>,
    pub jobs: NonZeroUsize,
    pub profile: ShaderProfile,
    /// The runtime's settings file, when not its default location (BOOTYTRAP_SETTINGS at launch).
    #[serde(default)]
    pub settings: Option<PathBuf>,
    /// The save folder, when not the runtime's default.
    #[serde(default)]
    pub saves: Option<PathBuf>,
    #[serde(default)]
    pub launch: launch::LaunchOptions,
    #[serde(default)]
    pub developer: launch::Developer,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            repo: PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(".."),
            game: None,
            work: None,
            build_dir: None,
            jobs: thread::available_parallelism().unwrap_or(NonZeroUsize::MIN),
            profile: ShaderProfile::Auto,
            settings: None,
            saves: None,
            launch: launch::LaunchOptions::default(),
            developer: launch::Developer::default(),
        }
    }
}

impl Config {
    pub fn load(path: &std::path::Path) -> io::Result<Self> {
        match std::fs::read(path) {
            Ok(bytes) => serde_json::from_slice(&bytes).map_err(io::Error::other),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(Self::default()),
            Err(error) => Err(error),
        }
    }

    pub fn default_path() -> io::Result<PathBuf> {
        if let Some(path) = std::env::var_os("BOOTYTRAP_LAUNCHER_CONFIG") {
            return std::path::absolute(path);
        }
        let dirs = directories::BaseDirs::new().ok_or_else(|| {
            io::Error::other("set BOOTYTRAP_LAUNCHER_CONFIG to a config file path")
        })?;
        Ok(dirs.config_dir().join("bootytrap-launcher/config.json"))
    }

    pub fn save(&self, path: &std::path::Path) -> io::Result<()> {
        let path = std::path::absolute(path)?;
        let parent = path.parent().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                "configuration path must name a file",
            )
        })?;
        std::fs::create_dir_all(parent)?;
        let mut file = tempfile::NamedTempFile::new_in(parent)?;
        serde_json::to_writer_pretty(&mut file, self).map_err(io::Error::other)?;
        file.as_file().sync_all()?;
        file.persist(path).map_err(|error| error.error)?;
        Ok(())
    }

    /// The Windows runtime run under Wine (the legacy path), in runtime/build/windows unless a build directory is given.
    pub fn runtime_wine(&self) -> RuntimeBuild {
        RuntimeBuild {
            repo: self.repo.clone(),
            build_dir: self
                .build_dir
                .clone()
                .unwrap_or_else(|| self.repo.join("runtime/build/windows")),
            jobs: self.jobs,
            native: false,
        }
    }

    /// The native Linux runtime (the default), in runtime/build/linux unless a build directory is given.
    pub fn runtime(&self) -> RuntimeBuild {
        RuntimeBuild {
            repo: self.repo.clone(),
            build_dir: self
                .build_dir
                .clone()
                .unwrap_or_else(|| self.repo.join("runtime/build/linux")),
            jobs: self.jobs,
            native: true,
        }
    }

    pub fn shaders(&self) -> io::Result<ShaderBuild> {
        let missing = |field| {
            io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("configure {field} first"),
            )
        };

        Ok(ShaderBuild {
            repo: self.repo.clone(),
            game: self.game.clone().ok_or_else(|| missing("--game"))?,
            work: self.work.clone().ok_or_else(|| missing("--work"))?,
            jobs: self.jobs,
            profile: self.profile,
        })
    }

    /// A launch of the native runtime with this configuration's game and work folders.
    pub fn launch(&self, session: String) -> io::Result<launch::Launch> {
        let shaders = self.shaders()?;
        Ok(launch::Launch {
            runtime: launch::runtime_binary(&self.runtime().build_dir),
            repo: self.repo.clone(),
            game: shaders.game,
            work: shaders.work,
            settings: self.settings.clone(),
            saves: self.saves.clone(),
            session,
            options: self.launch.clone(),
            developer: self.developer.clone(),
        })
    }

    pub fn setup(&self, mut emit: impl FnMut(Event)) -> io::Result<()> {
        let shaders = self.shaders()?;
        shaders.game.canonicalize()?;
        build_runtime(&self.runtime(), &mut emit)?;
        build_shaders(&shaders, emit)
    }
}

/// Configure a fresh build directory and build the runtime and TLS host.
pub fn build_runtime(build: &RuntimeBuild, mut emit: impl FnMut(Event)) -> io::Result<()> {
    let dir = std::path::absolute(&build.build_dir)?;
    let repo = build.repo.canonicalize()?;
    let cache = std::fs::read_to_string(dir.join("CMakeCache.txt"));
    let fresh = match cache {
        Ok(cache) => {
            cache
                .lines()
                .any(|line| line == "CMAKE_GENERATOR:INTERNAL=Ninja")
                && !dir.join("build.ninja").is_file()
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => true,
        Err(error) => return Err(error),
    };

    if fresh {
        let mut configure = Command::new("cmake");

        configure
            .current_dir(&repo)
            .arg("-S")
            .arg(repo.join("runtime"))
            .arg("-B")
            .arg(&dir)
            .args(["-G", "Ninja", "-DCMAKE_BUILD_TYPE=RelWithDebInfo"]);

        if build.native {
            // clang, like the Windows build's clang-cl: one compiler family for both runtimes
            configure.args([
                "-DBOOTYTRAP_NATIVE=ON",
                "-DBUILD_TESTING=OFF",
                "-DCMAKE_C_COMPILER=clang",
                "-DCMAKE_CXX_COMPILER=clang++",
            ]);
        } else if cfg!(target_os = "linux") {
            let sdk = std::env::var_os("XWIN_DIR").map(PathBuf::from).or_else(|| {
                std::env::var_os("HOME")
                    .map(|home| PathBuf::from(home).join(".local/share/xwin-sdk"))
            });

            let sdk =
                sdk.filter(|path| path.join("VC/Tools/MSVC").is_dir())
                    .ok_or_else(|| {
                        io::Error::new(io::ErrorKind::NotFound,
                    "xwin SDK missing; set XWIN_DIR to your winsysroot (see docs/testing.md)")
                    })?;

            let mut sdk_arg = OsString::from("-DXWIN_DIR=");
            sdk_arg.push(sdk.canonicalize()?);

            configure
                .arg("--toolchain")
                .arg(repo.join("runtime/cmake/clang-cl-xwin.cmake"))
                .arg(sdk_arg);
        }

        run(&mut configure, &mut emit)?;
    }

    let targets: &[&str] = if build.native { &["bootytrap"] } else { &["bootytrap", "bootytrap_tls_host"] };
    run(
        Command::new("cmake")
            .current_dir(repo)
            .arg("--build")
            .arg(dir)
            .args(["--parallel", &build.jobs.to_string(), "--target"])
            .args(targets),
        &mut emit,
    )
}

/// Prepare the runtime shader corpus with the Rust carver and translator.
pub fn build_shaders(build: &ShaderBuild, mut emit: impl FnMut(Event)) -> io::Result<()> {
    shaders::build(build, &mut emit)
}

pub(crate) fn forward(
    reader: impl Read + Send + 'static,
    stderr: bool,
    tx: mpsc::SyncSender<io::Result<Event>>,
) {
    thread::spawn(move || {
        let mut reader = BufReader::new(reader);

        loop {
            let mut bytes = Vec::new();

            match reader.read_until(b'\n', &mut bytes) {
                Ok(0) => break,
                Ok(_) => {
                    if tx.send(Ok(Event::Output { stderr, bytes })).is_err() {
                        break;
                    }
                }
                Err(error) => {
                    let _ = tx.send(Err(error));
                    break;
                }
            }
        }
    });
}

pub(crate) fn run(command: &mut Command, emit: &mut (impl FnMut(Event) + ?Sized)) -> io::Result<()> {
    let program = command.get_program().to_owned();
    let args = command.get_args().map(OsStr::to_owned).collect();

    emit(Event::Started {
        program: program.clone(),
        args,
    });

    let mut child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|error| {
            io::Error::new(
                error.kind(),
                format!("could not start {program:?}: {error}"),
            )
        })?;

    let (tx, rx) = mpsc::sync_channel(64);

    forward(
        child.stdout.take().expect("piped stdout"),
        false,
        tx.clone(),
    );

    forward(child.stderr.take().expect("piped stderr"), true, tx);
    let mut read_error = None;

    for event in rx {
        match event {
            Ok(event) => emit(event),
            Err(error) => {
                read_error.get_or_insert(error);
            }
        }
    }

    let status = child.wait()?;

    if !status.success() {
        return Err(io::Error::other(format!(
            "{program:?} failed with {status}"
        )));
    }

    read_error.map_or(Ok(()), Err)
}
