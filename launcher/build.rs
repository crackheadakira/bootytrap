// The shader pipeline's identity (SHADER_PIPELINE_FINGERPRINT, used by shaders.rs): every source that decides the
// translated corpus, not the executable that links it. The CLI and a GUI frontend linking this crate then agree on a
// work folder's shaders, and rebuilding a frontend alone leaves them fresh.
use sha2::{Digest, Sha256};
use std::{
    fs,
    path::{Path, PathBuf},
};

// Sources linked into the shader stage: the translator (its tool binaries in src/bin excepted), the shader tools,
// the stage itself, and the lock file for the crates they use.
const INPUTS: &[&str] = &[
    "../rdna2spirv/Cargo.toml",
    "../rdna2spirv/src",
    "../rdna2spirv/vendor",
    "shader-tools/Cargo.toml",
    "shader-tools/src",
    "src/shaders.rs",
    "Cargo.lock",
];
const SKIPPED: &[&str] = &["../rdna2spirv/src/bin"];

fn collect(path: &Path, out: &mut Vec<PathBuf>) {
    if SKIPPED.iter().any(|s| path == Path::new(s)) || path.file_name().is_some_and(|n| n == "target") {
        return;
    }
    if path.is_dir() {
        let Ok(entries) = fs::read_dir(path) else { return };
        for entry in entries.flatten() {
            collect(&entry.path(), out);
        }
    } else if path.is_file() {
        out.push(path.to_path_buf());
    }
}

fn main() {
    let mut files = Vec::new();
    for input in INPUTS {
        println!("cargo:rerun-if-changed={input}");
        collect(Path::new(input), &mut files);
    }
    files.sort();
    let mut hash = Sha256::new();
    for file in &files {
        hash.update(file.as_os_str().as_encoded_bytes());
        hash.update(fs::read(file).unwrap_or_default());
    }
    println!("cargo:rustc-env=SHADER_PIPELINE_FINGERPRINT={:x}", hash.finalize());
}
