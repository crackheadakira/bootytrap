use launcher_core::{build_runtime, build_shaders, Config, Event, ShaderProfile};
use std::{
    io::{self, Write},
    path::PathBuf,
    process::ExitCode,
};

#[derive(clap::Parser)]
#[command(version, about = "Prepare the runtime and shaders")]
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
    /// runtime: build the Windows runtime run under Wine (runtime/build/windows) instead of the native one.
    #[arg(long)]
    wine: bool,
}

fn execute() -> Result<(), Box<dyn std::error::Error>> {
    use clap::Parser;
    let operation = Cli::parse().command;
    let overrides = match &operation {
        Operation::Configure(args)
        | Operation::Setup(args)
        | Operation::Runtime(args)
        | Operation::Shaders(args) => args,
    };
    let path = Config::default_path()?;
    let mut config = Config::load(&path)?;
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
