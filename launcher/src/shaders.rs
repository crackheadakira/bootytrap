use crate::{run, Event, ShaderBuild, ShaderProfile};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs::{self, File},
    io,
    path::{Path, PathBuf},
    process::Command,
};

type Log<'a> = &'a mut dyn FnMut(Event);
const EXE: &str = "game_scarlett_master.exe";
const BVH: &str = "XboxBvhBuilder.dll";
const FSPX: &str = "amd_fidelityfx_upscaler_xbox.dll";
const OUTPUTS: &[&str] = &["dxbc", "exe", "bvh", "fspx", "fspx-rpf", "spirv"];

fn read_json(path: &Path) -> io::Result<Value> {
    serde_json::from_reader(File::open(path)?).map_err(io::Error::other)
}

fn index(dir: &Path) -> io::Result<serde_json::Map<String, Value>> {
    let path = dir.join("index.json");
    let Value::Object(entries) = read_json(&path)? else {
        return Err(io::Error::other(format!(
            "invalid shader index: {}",
            path.display()
        )));
    };

    if entries.is_empty()
        || entries.keys().any(|name| {
            let path = Path::new(name);
            path.file_name() != Some(path.as_os_str()) || !dir.join(format!("{name}.spv")).is_file()
        })
    {
        return Err(io::Error::other(format!(
            "incomplete shader index: {}",
            path.display()
        )));
    }

    Ok(entries)
}

fn fingerprint(
    build: &ShaderBuild,
    repo: &Path,
    game: &Path,
    profile: &str,
    wave64: bool,
) -> io::Result<String> {
    let mut hash = Sha256::new();
    hash.update(format!("launcher-shaders-v1 {profile} {wave64}"));
    let mut paths = vec![std::env::current_exe()?];

    paths.extend(["shaders.rpf", EXE, BVH, FSPX].map(|name| game.join(name)));
    paths.extend(
        fs::read_dir(repo.join("tools"))?
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.extension().is_some_and(|ext| ext == "py")),
    );

    paths.sort();
    for path in paths {
        hash.update(path.as_os_str().as_encoded_bytes());

        if path.is_file() {
            io::copy(&mut File::open(path)?, &mut hash)?;
        }
    }

    // Query the same command selection used by the disassembly tools.
    let output = Command::new("python3").arg("-I").arg("-c")
        .arg("import sys, subprocess; sys.path.insert(0,sys.argv[1]); from shader_disasm import MC; subprocess.run([*MC,'--version'],check=True)")
        .arg(repo.join("tools")).output()?;

    if !output.status.success() {
        return Err(io::Error::other(format!(
            "llvm-mc probe: {}",
            String::from_utf8_lossy(&output.stderr)
        )));
    }

    hash.update(output.stdout);
    hash.update(build.repo.as_os_str().as_encoded_bytes());
    Ok(format!("{:x}", hash.finalize()))
}

struct Pipeline<'a> {
    repo: &'a Path,
    jobs: String,
    profile: &'a str,
    wave64: bool,
    emit: Log<'a>,
}

impl Pipeline<'_> {
    fn python(&mut self, tool: &str, args: &[&Path]) -> io::Result<()> {
        run(
            Command::new("python3")
                .current_dir(self.repo)
                .args(["-I", "-u"])
                .arg(self.repo.join("tools").join(tool))
                .args(args),
            self.emit,
        )
    }

    fn unpack(&mut self, source: &Path, keys: bool) -> io::Result<()> {
        let native = source.join("fssm");

        self.python(
            "fssm_unpack.py",
            &[
                source,
                Path::new("--carve-index"),
                &source.join("index.json"),
            ],
        )?;

        let jobs = PathBuf::from(&self.jobs);
        self.python(
            "shader_disasm.py",
            &[
                &native,
                Path::new("--unpack-index"),
                &source.join("fssm_index.json"),
                Path::new("--out"),
                &source.join("disasm"),
                Path::new("--mcpu"),
                Path::new("gfx1013"),
                Path::new("--jobs"),
                &jobs,
            ],
        )?;

        if keys {
            launcher_shader_tools::program_keys(&native)?;
        }

        Ok(())
    }

    fn translate(
        &mut self,
        source: &Path,
        out: &Path,
    ) -> io::Result<serde_json::Map<String, Value>> {
        let utf8 = |path: &Path| {
            path.to_str()
                .map(str::to_owned)
                .ok_or_else(|| io::Error::other("shader translator paths must be UTF-8"))
        };

        let mut args = vec![
            "rdna2spirv2".into(),
            utf8(&source.join("disasm"))?,
            "--out".into(),
            utf8(out)?,
            "--jobs".into(),
            self.jobs.clone(),
        ];

        if self.wave64 {
            args.push("--wave64-emulate".into());
        }

        match self.profile {
            "raw" => args.extend(
                [
                    "--raw-descriptors",
                    "--native-buffers",
                    "--native-f16",
                    "--native-float",
                    "--fma",
                    "khr",
                    "--bvh-native",
                    "--native-subgroup",
                    "--ms-workgroup-index",
                ]
                .map(str::to_owned),
            ),
            "rdna" => args.extend(["--shader-profile".into(), "rdna".into()]),
            _ => {}
        }
        (self.emit)(Event::Started {
            program: "rdna2spirv library".into(),
            args: args[1..].iter().map(Into::into).collect(),
        });

        let result = rdna2spirv::batch::run(args);
        if result != 0 {
            return Err(io::Error::other(format!(
                "shader translation exited with {result}"
            )));
        }

        self.python("spirv_stubs.py", &[out])?;
        fs::write(
            out.join("shader_profile.txt"),
            format!("{}\n", self.profile),
        )?;

        fs::write(
            out.join("wave64_emulate.txt"),
            if self.wave64 { "on\n" } else { "off\n" },
        )?;

        index(out)
    }
}

pub(crate) fn build(build: &ShaderBuild, emit: Log<'_>) -> io::Result<()> {
    let repo = build.repo.canonicalize()?;
    let game = build.game.canonicalize()?;
    let work = std::path::absolute(&build.work)?;

    fs::create_dir_all(&work)?;
    let work = work.canonicalize()?;

    if work.starts_with(&game) {
        return Err(io::Error::other(
            "work directory must be outside the game directory",
        ));
    }

    let archive = game.join("shaders.rpf");

    if !archive.is_file() || !game.join(EXE).is_file() {
        return Err(io::Error::other(
            "game directory is missing shaders.rpf or the game executable",
        ));
    }

    let root = work.join("shaders");
    fs::create_dir_all(&root)?;

    if root.canonicalize()?.starts_with(&game) {
        return Err(io::Error::other(
            "shader directory must be outside the game directory",
        ));
    }

    let lock = fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(root.join(".launcher-build.lock"))?;

    lock.try_lock()
        .map_err(|error| io::Error::other(format!("cannot lock shader build: {error}")))?;

    let stamp = root.join("launcher-shaders.sha256");
    let previous = fs::read_to_string(&stamp).ok();

    // Keep an existing explicit shader configuration when setup uses Auto.
    let profile = match build.profile {
        ShaderProfile::Auto => match fs::read_to_string(root.join("spirv/shader_profile.txt"))
            .unwrap_or_default()
            .trim()
        {
            "raw" => "raw",
            "rdna" => "rdna",
            _ => "portable",
        },

        profile => profile.as_str(),
    };

    let wave64 =
        fs::read_to_string(root.join("spirv/wave64_emulate.txt")).is_ok_and(|s| s.trim() == "on");

    let key = fingerprint(build, &repo, &game, profile, wave64)?;

    if previous.as_deref() == Some(&key)
        && index(&root.join("spirv")).is_ok()
        && index(&root.join("spirv/exe")).is_ok()
        && (!game.join(BVH).is_file() || index(&root.join("spirv/bvh")).is_ok())
        && (!game.join(FSPX).is_file() || index(&root.join("spirv/fspx")).is_ok())
    {
        emit(Event::Output {
            stderr: false,
            bytes: b"Shader build is current.\n".to_vec(),
        });

        return Ok(());
    }

    let stage = tempfile::Builder::new()
        .prefix(".launcher-stage-")
        .tempdir_in(&root)?;

    let tmp = stage.path();
    let mut pipeline = Pipeline {
        repo: &repo,
        jobs: build.jobs.to_string(),
        profile,
        wave64,
        emit,
    };

    let dxbc = tmp.join("dxbc");
    let spirv = tmp.join("spirv");
    let expected = launcher_shader_tools::carve(&archive, &dxbc, false)?;
    pipeline.unpack(&dxbc, true)?;
    let actual = pipeline.translate(&dxbc, &spirv)?.len();

    if actual != expected {
        return Err(io::Error::other(format!(
            "translated {actual} of {expected} archive shaders"
        )));
    }

    let exe = tmp.join("exe");
    launcher_shader_tools::carve(&game.join(EXE), &exe, true)?;
    pipeline.unpack(&exe, true)?;
    pipeline.translate(&exe, &spirv.join("exe"))?;

    if game.join(BVH).is_file() {
        let bvh = tmp.join("bvh");

        pipeline.python(
            "pe_shader_containers.py",
            &[&game.join(BVH), Path::new("--extract"), &bvh],
        )?;

        pipeline.unpack(&bvh, false)?;
        pipeline.translate(&bvh, &spirv.join("bvh"))?;
    }

    if game.join(FSPX).is_file() {
        let unpacked = tmp.join("fspx");
        let store = tmp.join("fspx-rpf");

        pipeline.python(
            "fspx_rpf_extract.py",
            &[&archive, Path::new("--out"), &store],
        )?;

        let jobs = PathBuf::from(&pipeline.jobs);

        pipeline.python(
            "fspx_unpack.py",
            &[
                &game.join(FSPX),
                &store,
                Path::new("--out"),
                &unpacked,
                Path::new("--disasm"),
                Path::new("--jobs"),
                &jobs,
            ],
        )?;

        let output = spirv.join("fspx");
        let entries = pipeline.translate(&unpacked, &output)?;
        let mut keys = HashMap::new();

        for (name, entry) in &entries {
            let Some(code) = entry["fspx_code_sha256"].as_str() else {
                continue;
            };

            let key = (code, entry["fspx_state_sha256"].as_str());

            if let Some(other) = keys.insert(key, name) {
                if fs::read(output.join(format!("{other}.spv")))?
                    != fs::read(output.join(format!("{name}.spv")))?
                {
                    return Err(io::Error::other(format!(
                        "FSPX lookup key collision: {other} and {name}"
                    )));
                }
            }
        }

        let report = launcher_shader_tools::write_fspx_names(tmp)?;
        let mut summary = format!(
            "Named {} of {} FSPX programs with prologues\n",
            report.named_programs, report.programs_with_prologues
        );
        for name in report.unnamed {
            summary.push_str(&format!("No FSPX name for {name}\n"));
        }
        (pipeline.emit)(Event::Output {
            stderr: false,
            bytes: summary.into_bytes(),
        });
    }

    publish(tmp, &root, &key, previous.is_none())
}

fn publish(stage: &Path, root: &Path, key: &str, keep_legacy: bool) -> io::Result<()> {
    let backup = tempfile::Builder::new()
        .prefix(".launcher-previous-")
        .tempdir_in(root)?
        .keep();

    let mut saved = Vec::new();
    let mut installed = Vec::new();
    let stamp = "launcher-shaders.sha256";
    fs::write(stage.join(stamp), key)?;

    let swap = (|| {
        for name in OUTPUTS.iter().copied().chain([stamp]) {
            if fs::symlink_metadata(root.join(name)).is_ok() {
                fs::rename(root.join(name), backup.join(name))?;
                saved.push(name);
            }

            if stage.join(name).exists() {
                fs::rename(stage.join(name), root.join(name))?;
                installed.push(name);
            }
        }

        Ok::<_, io::Error>(())
    })();

    if let Err(error) = swap {
        for name in installed.into_iter().rev() {
            fs::rename(root.join(name), stage.join(name))?;
        }

        for name in saved.into_iter().rev() {
            fs::rename(backup.join(name), root.join(name))?;
        }

        fs::remove_dir(&backup)?;
        return Err(error);
    }

    if !keep_legacy || saved.is_empty() {
        fs::remove_dir_all(backup)?;
    }

    Ok(())
}
