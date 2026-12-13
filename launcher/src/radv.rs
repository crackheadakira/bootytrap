//! The patched RADV (patches/mesa/README.md): the pinned Mesa release, the ordered patch set, built and installed in
//! <work>/radv/install. A stamp there records the version, each patch's hash and the build options, so a launch reuses
//! the driver while they still match and a changed patch set asks for a rebuild.

use crate::{run, Event};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    fs, io,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    process::Command,
};

pub const MESA_VERSION: &str = "26.2.7";
const MESA_URL: &str = "https://archive.mesa3d.org";
/// Applied in this order (each patch may need the ones before it).
pub const PATCHES: &[&str] = &[
    "0001-radv-console-layout-images-in-a-buffer.patch",
    "bootytrap-bvh.patch",
    "bootytrap-raw-descriptors.patch",
    "bootytrap-aco-precise.patch",
    "bootytrap-mesh-index.patch",
    // not bootytrap-capture-replay-low-va.patch: it is for the rdc_frame replay driver only. It turns off RADV's bit-46
    // sparse alias for capture-replay buffers, which the game's window is, and the console's 0xC000-form table
    // pointers fault without it (12-13, the first boot after it was installed)
    "bootytrap-format-buffers.patch",
    "bootytrap-mul-legacy.patch",
];
/// RADV alone: no GL, no gallium, no LLVM.
pub const MESON_OPTIONS: &[&str] = &[
    "-Dbuildtype=release",
    "-Dvulkan-drivers=amd",
    "-Dgallium-drivers=",
    "-Dplatforms=x11,wayland",
    "-Dllvm=disabled",
    "-Dvideo-codecs=",
    "-Dglx=disabled",
    "-Degl=disabled",
    "-Dgbm=disabled",
    "-Dopengl=false",
    "-Dgles1=disabled",
    "-Dgles2=disabled",
    "-Dvulkan-layers=",
    "-Dtools=",
];
const STAMP: &str = "bootytrap-radv.json";

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Stamp {
    pub version: String,
    /// (file name, sha256) in application order.
    pub patches: Vec<(String, String)>,
    pub options: Vec<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Status {
    /// Built from the current version, patches and options.
    Ready,
    /// Built, but from something else (the reason).
    Stale(String),
    /// Installed, with no stamp (prepared by hand): `adopt` records it once it loads.
    Unrecorded,
    Missing,
}

pub fn install_dir(work: &Path) -> PathBuf {
    work.join("radv/install")
}

/// The installed driver's ICD file, when there is one.
pub fn icd(work: &Path) -> Option<PathBuf> {
    Some(install_dir(work).join("share/vulkan/icd.d/radeon_icd.x86_64.json")).filter(|p| p.is_file())
}

/// What the current checkout would build.
pub fn expected(repo: &Path) -> io::Result<Stamp> {
    let mut patches = Vec::new();
    for name in PATCHES {
        let bytes = fs::read(repo.join("patches/mesa").join(name))
            .map_err(|e| io::Error::new(e.kind(), format!("patches/mesa/{name}: {e}")))?;
        patches.push((name.to_string(), format!("{:x}", Sha256::digest(bytes))));
    }
    Ok(Stamp {
        version: MESA_VERSION.into(),
        patches,
        options: MESON_OPTIONS.iter().map(|s| s.to_string()).collect(),
    })
}

fn read_stamp(work: &Path) -> Option<Stamp> {
    serde_json::from_slice(&fs::read(install_dir(work).join(STAMP)).ok()?).ok()
}

pub fn status(repo: &Path, work: &Path) -> io::Result<Status> {
    if icd(work).is_none() {
        return Ok(Status::Missing);
    }
    let Some(stamp) = read_stamp(work) else { return Ok(Status::Unrecorded) };
    let want = expected(repo)?;
    if stamp == want {
        return Ok(Status::Ready);
    }
    let reason = if stamp.version != want.version {
        format!("Mesa {} installed, {} wanted", stamp.version, want.version)
    } else if stamp.patches != want.patches {
        let changed: Vec<_> =
            want.patches.iter().filter(|p| !stamp.patches.contains(p)).map(|p| p.0.as_str()).collect();
        format!("patches changed: {}", changed.join(", "))
    } else {
        "build options changed".into()
    };
    Ok(Status::Stale(reason))
}

/// Loads the installed ICD with vulkaninfo: the device line of the RADV device it finds.
pub fn verify(work: &Path) -> io::Result<String> {
    let icd = icd(work).ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "no patched RADV installed"))?;
    let out = Command::new("vulkaninfo")
        .arg("--summary")
        .env("VK_ICD_FILENAMES", &icd)
        .output()
        .map_err(|e| io::Error::new(e.kind(), format!("vulkaninfo (vulkan-tools) is needed to check the driver: {e}")))?;
    let text = String::from_utf8_lossy(&out.stdout);
    let device = text.lines().find(|l| l.trim_start().starts_with("deviceName")).map(|l| l.trim().to_string());
    match device {
        Some(device) if out.status.success() && text.contains("radv") => Ok(device),
        _ => Err(io::Error::other(format!(
            "the driver at {} did not load an AMD device: {}",
            icd.display(),
            String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("no device listed")
        ))),
    }
}

fn write_stamp(work: &Path, stamp: &Stamp) -> io::Result<()> {
    let path = install_dir(work).join(STAMP);
    let mut file = tempfile::NamedTempFile::new_in(install_dir(work))?;
    serde_json::to_writer_pretty(&mut file, stamp).map_err(io::Error::other)?;
    file.persist(path).map_err(|e| e.error)?;
    Ok(())
}

/// Records an installed driver prepared by hand as the current patch set, once it loads.
pub fn adopt(repo: &Path, work: &Path) -> io::Result<String> {
    let device = verify(work)?;
    write_stamp(work, &expected(repo)?)?;
    Ok(device)
}

// The release tarball in <work>/radv, fetched and checked against Mesa's published checksum when missing
fn tarball(work: &Path, emit: &mut dyn FnMut(Event)) -> io::Result<PathBuf> {
    let name = format!("mesa-{MESA_VERSION}.tar.xz");
    let path = work.join("radv").join(&name);
    if path.is_file() {
        return Ok(path);
    }
    let partial = path.with_extension("xz.part");
    let sums = work.join("radv").join(format!("{name}.sha256sum"));
    run(Command::new("curl").args(["-fL", "--retry", "3", "-o"]).arg(&partial).arg(format!("{MESA_URL}/{name}")), emit)?;
    run(Command::new("curl").args(["-fL", "--retry", "3", "-o"]).arg(&sums).arg(format!("{MESA_URL}/{name}.sha256sum")), emit)?;
    let want = fs::read_to_string(&sums)?.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
    let got = format!("{:x}", Sha256::digest(fs::read(&partial)?));
    if want.len() != 64 || got != want {
        let _ = fs::remove_file(&partial);
        return Err(io::Error::other(format!("{name}: sha256 {got}, Mesa publishes {want}")));
    }
    fs::rename(&partial, &path)?;
    Ok(path)
}

/// Builds and installs the patched driver in <work>/radv/install: a fresh source tree from the release tarball, the
/// patches in order, meson and ninja. The installed driver is replaced only once the new one is built, so a failed
/// or cancelled preparation leaves the last working one usable.
pub fn prepare(repo: &Path, work: &Path, jobs: NonZeroUsize, emit: &mut dyn FnMut(Event)) -> io::Result<String> {
    let want = expected(repo)?;
    let radv = work.join("radv");
    fs::create_dir_all(&radv)?;
    let archive = tarball(work, emit)?;
    let source = radv.join(format!("mesa-{MESA_VERSION}-prepare"));
    if source.exists() {
        fs::remove_dir_all(&source)?;
    }
    fs::create_dir_all(&source)?;
    run(Command::new("tar").args(["xf"]).arg(&archive).args(["--strip-components=1", "-C"]).arg(&source), emit)?;
    for name in PATCHES {
        let patch = repo.join("patches/mesa").join(name);
        run(Command::new("patch").args(["-p1", "--forward", "-i"]).arg(&patch).current_dir(&source), emit)?;
    }
    let staged = radv.join("install-new");
    if staged.exists() {
        fs::remove_dir_all(&staged)?;
    }
    run(
        Command::new("meson")
            .args(["setup", "build"])
            .arg(format!("--prefix={}", staged.display()))
            .args(MESON_OPTIONS)
            .current_dir(&source),
        emit,
    )?;
    run(Command::new("ninja").args(["-C", "build", "install", "-j"]).arg(jobs.to_string()).current_dir(&source), emit)?;
    // The ICD names its library by absolute path: point it at the final install folder
    let icd_dir = staged.join("share/vulkan/icd.d");
    for entry in fs::read_dir(&icd_dir)? {
        let path = entry?.path();
        let text = fs::read_to_string(&path)?;
        fs::write(&path, text.replace(&staged.display().to_string(), &install_dir(work).display().to_string()))?;
    }
    let old = radv.join("install-old");
    if old.exists() {
        fs::remove_dir_all(&old)?;
    }
    if install_dir(work).exists() {
        fs::rename(install_dir(work), &old)?;
    }
    fs::rename(&staged, install_dir(work))?;
    let device = match verify(work) {
        Ok(device) => device,
        Err(e) => {
            // the new driver does not load: the old one back
            let _ = fs::rename(install_dir(work), &staged);
            if old.exists() {
                let _ = fs::rename(&old, install_dir(work));
            }
            return Err(e);
        }
    };
    write_stamp(work, &want)?;
    let _ = fs::remove_dir_all(&old);
    Ok(device)
}
