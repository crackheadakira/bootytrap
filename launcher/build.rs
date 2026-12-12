// Two things generated for the crate:
// - the shader pipeline's identity (SHADER_PIPELINE_FINGERPRINT, used by shaders.rs): every source that decides the
//   translated corpus, not the executable that links it. The CLI and a GUI frontend linking this crate then agree on a
//   work folder's shaders, and rebuilding a frontend alone leaves them fresh;
// - the runtime's switch table ($OUT_DIR/switches.rs, used by switches.rs), from runtime/core/switches.def;
// - the title's settings block ($OUT_DIR/game_fields.rs, used by game.rs), from runtime/core/title_settings_block.h
//   (its fields and enumerations) and title_settings.cpp (the fields no title code reads).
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

// SWITCH_CHOICE(NAME, "default", category, "a|b/alias", "description"): kind "Choice", the choices as Rust
fn choice_line(line: &str) -> Option<(String, String, String, String, String, String)> {
    let rest = line.trim().strip_prefix("SWITCH_CHOICE(")?;
    let (name, rest) = rest.split_once(',')?;
    let (default, rest) = quoted(rest)?;
    let rest = rest.trim_start().strip_prefix(',')?;
    let (category, rest) = rest.split_once(',')?;
    let (choices, rest) = quoted(rest)?;
    let rest = rest.trim_start().strip_prefix(',')?;
    let (description, rest) = quoted(rest)?;
    let list = choices
        .split('|')
        .map(|c| format!("&[{}]", c.split('/').map(|a| format!("{a:?}")).collect::<Vec<_>>().join(", ")))
        .collect::<Vec<_>>()
        .join(", ");
    rest.trim_start().starts_with(')').then(|| {
        (name.trim().into(), "Choice".into(), default, category.trim().into(), description, list)
    })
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
    for line in text.lines().filter(|l| l.starts_with("SWITCH_CHOICE(")) {
        let (name, kind, default, category, description, list) =
            choice_line(line).unwrap_or_else(|| panic!("switches.def: not a SWITCH_CHOICE line: {line}"));
        out += &format!(
            "    Switch {{ name: {name:?}, kind: Kind::{kind}, default: {default:?}, category: {category:?}, \
             description: {description:?}, choices: &[{list}] }},\n"
        );
    }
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
             description: {description:?}, choices: &[] }},\n"
        );
    }
    out += "];\n";
    fs::write(PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("switches.rs"), out).unwrap();
}

const TITLE_BLOCK: &str = "../runtime/core/title_settings_block.h";
const TITLE_SETTINGS: &str = "../runtime/core/title_settings.cpp";

fn game_table() {
    println!("cargo:rerun-if-changed={TITLE_BLOCK}");
    println!("cargo:rerun-if-changed={TITLE_SETTINGS}");
    let block = fs::read_to_string(TITLE_BLOCK).expect("runtime/core/title_settings_block.h");
    let settings = fs::read_to_string(TITLE_SETTINGS).expect("runtime/core/title_settings.cpp");
    // inline constexpr EnumValue kEnum_x[] = {{"Low", 0}, {"Medium", 1}};
    let mut enums = std::collections::HashMap::new();
    for line in block.lines().filter(|l| l.starts_with("inline constexpr EnumValue kEnum_")) {
        let name = line.split("EnumValue ").nth(1).and_then(|r| r.split('[').next()).unwrap().to_string();
        let body = line.split("= {").nth(1).unwrap_or("");
        let mut values = Vec::new();
        for pair in body.split("{\"").skip(1) {
            let (text, rest) = pair.split_once('"').unwrap();
            let number: i32 = rest.trim_start_matches(',').trim().split('}').next().unwrap().trim().parse().unwrap();
            values.push((text.to_string(), number));
        }
        enums.insert(name, values);
    }
    // kUnread[] = {"system.graphics.x", ..., "system.ai."}: a trailing dot names a whole section
    let unread: Vec<String> = settings
        .split("kUnread[] = {")
        .nth(1)
        .and_then(|r| r.split("};").next())
        .map(|list| list.split('"').skip(1).step_by(2).map(String::from).collect())
        .unwrap_or_default();
    let mut out = String::from("pub static GAME_FIELDS: &[GameField] = &[\n");
    for line in block.lines().map(str::trim).filter(|l| l.starts_with("{\"") && l.contains("Kind::")) {
        let path = line.split('"').nth(1).unwrap();
        let kind = line.split("Kind::").nth(1).unwrap().split(|c: char| !c.is_alphanumeric()).next().unwrap();
        let kind = match kind {
            "boolean" => "Bool",
            "u16" => "U16",
            "i32" => "I32",
            "u32" => "U32",
            "f32" => "F32",
            "enumeration" => "Enum",
            other => panic!("title_settings_block.h: unknown kind {other} for {path}"),
        };
        let values = line
            .split(", ")
            .find(|p| p.starts_with("kEnum_"))
            .and_then(|e| enums.get(e))
            .map(|v| v.iter().map(|(t, n)| format!("({t:?}, {n})")).collect::<Vec<_>>().join(", "))
            .unwrap_or_default();
        let is_unread = unread.iter().any(|u| if u.ends_with('.') { path.starts_with(u.as_str()) } else { path == u });
        out += &format!(
            "    GameField {{ path: {path:?}, kind: GameKind::{kind}, values: &[{values}], unread: {is_unread} }},\n"
        );
    }
    out += "];\n";
    fs::write(PathBuf::from(std::env::var("OUT_DIR").unwrap()).join("game_fields.rs"), out).unwrap();
}

fn main() {
    switch_table();
    game_table();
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
