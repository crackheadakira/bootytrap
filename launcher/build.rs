// Two things generated for the crate:
// - the shader pipeline's identity (SHADER_PIPELINE_FINGERPRINT, used by shaders.rs): every source that decides the
//   translated corpus, not the executable that links it. The CLI and a GUI frontend linking this crate then agree on a
//   work folder's shaders, and rebuilding a frontend alone leaves them fresh;
// - the runtime's switch table ($OUT_DIR/switches.rs, used by switches.rs), from runtime/core/switches.def.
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

const SWITCHES_DEF: &str = "../runtime/core/switches.def";

// A double-quoted C string at the start of `s` (\" and \\ escapes): its text and the rest after it
fn quoted(s: &str) -> Option<(String, &str)> {
    let s = s.trim_start().strip_prefix('"')?;
    let mut out = String::new();
    let mut chars = s.char_indices();
    while let Some((i, c)) = chars.next() {
        match c {
            '\\' => out.push(chars.next()?.1),
            '"' => return Some((out, &s[i + 1..])),
            _ => out.push(c),
        }
    }
    None
}

// SWITCH(NAME, type, "default", category, "description")
fn switch_line(line: &str) -> Option<(String, String, String, String, String)> {
    let rest = line.trim().strip_prefix("SWITCH(")?;
    let (name, rest) = rest.split_once(',')?;
    let (kind, rest) = rest.split_once(',')?;
    let (default, rest) = quoted(rest)?;
    let rest = rest.trim_start().strip_prefix(',')?;
    let (category, rest) = rest.split_once(',')?;
    let (description, rest) = quoted(rest)?;
    rest.trim_start().starts_with(')').then(|| {
        (name.trim().into(), kind.trim().into(), default, category.trim().into(), description)
    })
}

fn switch_table() {
    println!("cargo:rerun-if-changed={SWITCHES_DEF}");
    let text = fs::read_to_string(SWITCHES_DEF).expect("runtime/core/switches.def");
    let mut out = String::from("pub static SWITCHES: &[Switch] = &[\n");
    for line in text.lines().filter(|l| l.starts_with("SWITCH(")) {
        let (name, kind, default, category, description) =
            switch_line(line).unwrap_or_else(|| panic!("switches.def: not a SWITCH line: {line}"));
        let kind = match kind.as_str() {
            "flag" => "Flag",
            "u64" => "U64",
            "f64" => "F64",
            "hex" => "Hex",
            "str" => "Str",
            other => panic!("switches.def: unknown type {other} for {name}"),
        };
        out += &format!(
            "    Switch {{ name: {name:?}, kind: Kind::{kind}, default: {default:?}, category: {category:?}, \
             description: {description:?} }},\n"
        );
    }
    out += "];\n";
    fs::write(PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("switches.rs"), out).unwrap();
}

fn main() {
    switch_table();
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
