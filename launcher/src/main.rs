use launcher_core::{
    build_runtime, build_shaders, launch, preflight, radv, switches, Config, Event, ShaderProfile,
};
use std::{
    io::{self, Write},
    path::PathBuf,
    process::ExitCode,
};

#[derive(clap::Parser)]
#[command(version, about = "Prepare the runtime, shaders and driver, and run the game")]
struct Cli {
    #[command(subcommand)]
    command: Operation,
}

#[derive(clap::Subcommand)]
enum Operation {
    /// Save settings without building.
    Configure(Overrides),
    /// Save settings, configure and build the runtime, and prepare shaders.
    Setup(Overrides),
    /// Configure and build the runtime.
    Runtime(Overrides),
    /// Prepare shaders.
    Shaders(Overrides),
    /// Check the tools each step needs (all steps unless named).
    Check {
        #[arg(value_enum)]
        steps: Vec<CheckStep>,
    },
    /// The patched RADV in the work folder: its state, or prepare or adopt it.
    Driver {
        /// Build and install it from the pinned Mesa and the patch set.
        #[arg(long)]
        prepare: bool,
        /// Record a driver already installed by hand as the current patch set, once it loads.
        #[arg(long)]
        adopt: bool,
    },
    /// List the runtime's switches (those matching SEARCH), with saved and environment values.
    Switches { search: Option<String> },
    /// Save a switch in the runtime's settings file.
    Set { name: String, value: String },
    /// Remove a switch from the runtime's settings file (back to its default).
    Unset { name: String },
    /// The title's own settings ([game] in the settings file): list them, or set KEY to VALUE ("preset": the game's).
    Game { key: Option<String>, value: Option<String> },
    /// Run the game with the saved setup; the session log goes to <work>/runs/<session>.log.
    Play(PlayArgs),
    /// Compile every FSPX compute pipeline into the driver's cache, then end (play's environment).
    Warm {
        #[arg(long)]
        session: Option<String>,
        /// Compile workers (default: every hardware thread).
        #[arg(long)]
        threads: Option<u64>,
    },
}

/// One run's options, over the saved ones.
#[derive(clap::Args)]
struct PlayArgs {
    /// The session's name (its log and captures folder); default play-<date>-<time>.
    #[arg(long)]
    session: Option<String>,
    /// Run without the memory cap.
    #[arg(long)]
    no_memory_limit: bool,
    /// Run without the VRAM guard.
    #[arg(long)]
    no_vram_guard: bool,
    /// Developer: profile the run.
    #[arg(long, value_enum)]
    profile: Option<launch::Profiler>,
    /// Developer: through the patched RenderDoc (F12 captures).
    #[arg(long)]
    renderdoc: bool,
    /// Developer: RenderDoc's soft memory limit in MiB.
    #[arg(long)]
    renderdoc_memory: Option<u32>,
    /// Developer: GPU breadcrumb markers (and a umr dump on the first stall).
    #[arg(long)]
    markers: bool,
    /// Developer: with --markers, no umr dump.
    #[arg(long)]
    no_umr: bool,
    /// Developer: RADV_DEBUG=hang dumps.
    #[arg(long)]
    radv_hang: bool,
    /// Developer: map and bind only, run nothing.
    #[arg(long)]
    bind_only: bool,
    /// Developer: end the run with SIGABRT after this many seconds.
    #[arg(long)]
    time_limit: Option<u64>,
    /// Developer: the VRAM guard only logs.
    #[arg(long)]
    guard_log_only: bool,
    /// Developer: start from an empty overlay.
    #[arg(long)]
    clear_overlay: bool,
    /// Developer: more environment, NAME=VALUE (wins over the settings file).
    #[arg(value_name = "NAME=VALUE")]
    environment: Vec<String>,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum CheckStep {
    Runtime,
    Wine,
    Shaders,
    Driver,
    Play,
}

#[derive(clap::Args)]
struct Overrides {
    #[arg(long)]
    repo: Option<PathBuf>,
    #[arg(long)]
    game: Option<PathBuf>,
    #[arg(long)]
    work: Option<PathBuf>,
    #[arg(long)]
    build_dir: Option<PathBuf>,
    #[arg(long)]
    jobs: Option<std::num::NonZeroUsize>,
    #[arg(long, value_enum)]
    shader_profile: Option<ShaderProfile>,
    /// The save folder (default: the runtime's).
    #[arg(long)]
    saves: Option<PathBuf>,
    /// The runtime's settings file (default: ~/.config/bootytrap/settings.toml).
    #[arg(long)]
    settings: Option<PathBuf>,
    /// runtime: build the Windows runtime run under Wine (runtime/build/windows) instead of the native one.
    #[arg(long)]
    wine: bool,
}

fn execute() -> Result<(), Box<dyn std::error::Error>> {
    use clap::Parser;
    let operation = Cli::parse().command;
    let path = Config::default_path()?;
    let mut config = Config::load(&path)?;
    let overrides = match &operation {
        Operation::Configure(args)
        | Operation::Setup(args)
        | Operation::Runtime(args)
        | Operation::Shaders(args) => args,
        other => return run_other(other, &config),
    };
    if let Some(path) = &overrides.repo {
        config.repo = std::path::absolute(path)?;
    }
    if let Some(path) = &overrides.game {
        config.game = Some(std::path::absolute(path)?);
    }
    if let Some(path) = &overrides.work {
        config.work = Some(std::path::absolute(path)?);
    }
    if let Some(path) = &overrides.build_dir {
        config.build_dir = Some(std::path::absolute(path)?);
    }
    if let Some(jobs) = overrides.jobs {
        config.jobs = jobs;
    }
    if let Some(profile) = overrides.shader_profile {
        config.profile = profile;
    }
    if let Some(path) = &overrides.saves {
        config.saves = Some(std::path::absolute(path)?);
    }
    if let Some(path) = &overrides.settings {
        config.settings = Some(std::path::absolute(path)?);
    }

    let emit = |event| match event {
        Event::Started { program, args } => eprintln!("{program:?} {args:?}"),
        Event::Output {
            stderr: true,
            bytes,
        } => {
            let _ = io::stderr().write_all(&bytes);
        }
        Event::Output {
            stderr: false,
            bytes,
        } => {
            let _ = io::stdout().write_all(&bytes);
        }
    };

    if matches!(operation, Operation::Configure(_) | Operation::Setup(_)) {
        config.shaders()?.game.canonicalize()?;
        config.repo = config.repo.canonicalize()?;
        config.save(&path)?;
        eprintln!("Saved configuration to {}", path.display());
    }

    match operation {
        Operation::Configure(_) => {}
        Operation::Runtime(args) => {
            let build = if args.wine { config.runtime_wine() } else { config.runtime() };
            build_runtime(&build, emit)?
        }
        Operation::Shaders(_) => build_shaders(&config.shaders()?, emit)?,
        Operation::Setup(_) => config.setup(emit)?,
        _ => unreachable!("handled by run_other"),
    }
    Ok(())
}

fn print_event(event: Event) {
    match event {
        Event::Started { program, args } => eprintln!("{program:?} {args:?}"),
        Event::Output { stderr: true, bytes } => {
            let _ = io::stderr().write_all(&bytes);
        }
        Event::Output { stderr: false, bytes } => {
            let _ = io::stdout().write_all(&bytes);
        }
    }
}

fn settings_file(config: &Config) -> Result<PathBuf, Box<dyn std::error::Error>> {
    config
        .settings
        .clone()
        .or_else(switches::settings_path)
        .ok_or_else(|| "no settings file: BOOTYTRAP_SETTINGS is none, or no home folder".into())
}

fn run_other(operation: &Operation, config: &Config) -> Result<(), Box<dyn std::error::Error>> {
    match operation {
        Operation::Check { steps } => {
            let steps: Vec<_> = if steps.is_empty() {
                vec![CheckStep::Runtime, CheckStep::Shaders, CheckStep::Driver, CheckStep::Play]
            } else {
                steps.clone()
            };
            let steps: Vec<_> = steps
                .iter()
                .map(|s| match s {
                    CheckStep::Runtime => preflight::Step::Runtime,
                    CheckStep::Wine => preflight::Step::WineRuntime,
                    CheckStep::Shaders => preflight::Step::Shaders,
                    CheckStep::Driver => preflight::Step::Driver,
                    CheckStep::Play => preflight::Step::Play,
                })
                .collect();
            let checks = preflight::checks(&steps, config.work.as_deref());
            let mut failed = 0;
            for c in &checks {
                let mark = if c.ok { "ok  " } else if c.optional { "warn" } else { "FAIL" };
                println!("{mark} {:<12} {:<28} {}", c.step.as_str(), c.name, c.detail);
                if !c.ok {
                    println!("     {:<12} {:<28} fix: {}", "", "", c.fix);
                    failed += usize::from(!c.optional);
                }
            }
            if failed > 0 {
                return Err(format!("{failed} check(s) failed").into());
            }
        }
        Operation::Driver { prepare, adopt } => {
            let work = config.work.clone().ok_or("configure --work first")?;
            if *prepare {
                let device = radv::prepare(&config.repo, &work, config.jobs, &mut print_event)?;
                println!("patched RADV ready: {device}");
            } else if *adopt {
                println!("patched RADV recorded: {}", radv::adopt(&config.repo, &work)?);
            } else {
                match radv::status(&config.repo, &work)? {
                    radv::Status::Ready => println!("patched RADV ready (Mesa {})", radv::MESA_VERSION),
                    radv::Status::Stale(why) => println!("patched RADV out of date: {why} (launcher driver --prepare)"),
                    radv::Status::Unrecorded => println!(
                        "a RADV is installed but not recorded: launcher driver --adopt to use it, --prepare to rebuild"
                    ),
                    radv::Status::Missing => println!("no patched RADV: launcher driver --prepare"),
                }
            }
        }
        Operation::Switches { search } => {
            let file = settings_file(config)?;
            let saved = switches::saved_values(&file)?;
            let env = switches::environment_values();
            println!("settings file: {}", file.display());
            let search = search.as_deref().map(str::to_ascii_lowercase);
            for s in switches::SWITCHES {
                if let Some(q) = &search {
                    if !s.name.to_ascii_lowercase().contains(q.as_str())
                        && !s.description.to_ascii_lowercase().contains(q.as_str())
                        && s.category != q
                    {
                        continue;
                    }
                }
                let mut value = format!("default {:?}", s.default);
                if let Some(v) = saved.get(&s.key()) {
                    value += &format!(", saved {v}");
                }
                if let Some(v) = env.get(s.name) {
                    value += &format!(", environment {v:?} (wins)");
                }
                let abi = if s.shader_abi() { " [must match the prepared shaders]" } else { "" };
                println!("{:<32} {:<9} {value}{abi}\n    {}", s.name, s.category, s.description);
            }
        }
        Operation::Set { name, value } => {
            let s = switches::Switch::find(name).ok_or_else(|| format!("no switch {name}"))?;
            let file = settings_file(config)?;
            switches::save_value(&file, s, Some(value))?;
            println!("{} saved in {} (takes effect at the next launch)", s.key(), file.display());
            if std::env::var_os(s.variable()).is_some() {
                println!("note: {} is set in the environment, which wins over the file", s.variable());
            }
        }
        Operation::Unset { name } => {
            let s = switches::Switch::find(name).ok_or_else(|| format!("no switch {name}"))?;
            let file = settings_file(config)?;
            switches::save_value(&file, s, None)?;
            println!("{} removed from {}", s.key(), file.display());
        }
        Operation::Warm { session, threads } => {
            let name = session.clone().unwrap_or_else(|| launch::session_name().replacen("play", "warm", 1));
            let launch = config.launch(name)?.warm_up(*threads);
            eprintln!("session log: {}", launch.log().display());
            let status = launch.play(&mut print_event)?;
            eprintln!("the warm-up ended: {status}; log {}", launch.log().display());
        }
        Operation::Game { key, value } => {
            use launcher_core::game;
            let file = settings_file(config)?;
            match (key, value) {
                (Some(key), Some(value)) => {
                    let f = game::fields()
                        .find(|f| f.key().eq_ignore_ascii_case(key))
                        .ok_or_else(|| format!("no game setting {key}"))?;
                    let value = (value != "preset").then_some(value.as_str());
                    game::save_value(&file, f, value)?;
                    println!("{} saved in {}", f.key(), file.display());
                }
                _ => {
                    let saved = game::saved_values(&file)?;
                    for f in game::fields().filter(|f| key.as_ref().is_none_or(|k| f.key().to_ascii_lowercase().contains(&k.to_ascii_lowercase()))) {
                        let v = saved.get(&f.key().to_ascii_lowercase()).map_or("game's preset", String::as_str);
                        let values: Vec<_> = f.values.iter().map(|(n, _)| *n).collect();
                        println!("{:<52} {v}{}", f.key(), if values.is_empty() { String::new() } else { format!("  [{}]", values.join(" ")) });
                    }
                }
            }
        }
        Operation::Play(args) => {
            let mut launch = config.launch(args.session.clone().unwrap_or_else(launch::session_name))?;
            if args.no_memory_limit {
                launch.options.memory_limit_gib = None;
            }
            if args.no_vram_guard {
                launch.options.vram_guard = false;
            }
            let d = &mut launch.developer;
            if let Some(p) = args.profile {
                d.profiler = p;
            }
            d.renderdoc |= args.renderdoc;
            if args.renderdoc_memory.is_some() {
                d.renderdoc_memory_mib = args.renderdoc_memory;
            }
            if args.markers {
                d.gpu_markers = true;
                d.umr_on_stall = !args.no_umr;
            }
            d.radv_hang |= args.radv_hang;
            d.bind_only |= args.bind_only;
            if args.time_limit.is_some() {
                d.time_limit_s = args.time_limit;
            }
            d.guard_log_only |= args.guard_log_only;
            d.clear_overlay |= args.clear_overlay;
            for pair in &args.environment {
                if !pair.contains('=') {
                    return Err(format!("not NAME=VALUE: {pair}").into());
                }
                d.environment.push(pair.clone());
            }
            eprintln!("session log: {}", launch.log().display());
            let status = launch.play(&mut print_event)?;
            eprintln!("the game ended: {status}; log {}", launch.log().display());
        }
        _ => unreachable!(),
    }
    Ok(())
}

fn main() -> ExitCode {
    match execute() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("launcher: {error}");
            ExitCode::FAILURE
        }
    }
}
