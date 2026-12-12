//! The runtime's switches (generated from runtime/core/switches.def by build.rs) and its settings file
//! (runtime/core/settings_file.h): the file's top-level keys are the switches, by name without BOOTYTRAP_ in lower
//! case; [game] and any other table belong to the title's settings and are kept as they are. Every switch is read
//! once at boot, so a change takes effect on the next launch; an environment variable wins over the file.

use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// On unless "", 0, false or off.
    Flag,
    /// Decimal, or hex with 0x.
    U64,
    F64,
    /// Base 16.
    Hex,
    Str,
}

#[derive(Debug)]
pub struct Switch {
    /// Without the BOOTYTRAP_ prefix.
    pub name: &'static str,
    pub kind: Kind,
    pub default: &'static str,
    pub category: &'static str,
    pub description: &'static str,
}

include!(concat!(env!("OUT_DIR"), "/switches.rs"));

impl Switch {
    pub fn find(name: &str) -> Option<&'static Switch> {
        let name = name.trim_start_matches("BOOTYTRAP_").to_ascii_uppercase();
        SWITCHES.iter().find(|s| s.name == name)
    }

    /// The settings file's key.
    pub fn key(&self) -> String {
        self.name.to_ascii_lowercase()
    }

    /// The environment variable that overrides the file.
    pub fn variable(&self) -> String {
        format!("BOOTYTRAP_{}", self.name)
    }

    /// Switches whose value must match the prepared shader corpus or driver (the raw-descriptor ABI and the wave
    /// size the translator chose): changing one alone breaks the shaders.
    pub fn shader_abi(&self) -> bool {
        matches!(self.name, "RAW_DESCRIPTORS" | "SHADERS")
    }

    /// The value as the settings file writes it, or an error naming what the type accepts.
    pub fn toml_value(&self, text: &str) -> io::Result<String> {
        let bad = |what: &str| {
            io::Error::new(io::ErrorKind::InvalidInput, format!("{}: {what}, got {text:?}", self.name))
        };
        match self.kind {
            Kind::Flag => match text.to_ascii_lowercase().as_str() {
                "1" | "true" | "on" | "yes" => Ok("true".into()),
                "0" | "false" | "off" | "no" | "" => Ok("false".into()),
                _ => Err(bad("expected on or off")),
            },
            Kind::U64 => {
                let ok = match text.strip_prefix("0x") {
                    Some(hex) => u64::from_str_radix(hex, 16).is_ok(),
                    None => text.parse::<u64>().is_ok(),
                };
                if ok { Ok(text.into()) } else { Err(bad("expected an unsigned integer")) }
            }
            Kind::F64 => text.parse::<f64>().map(|_| text.into()).map_err(|_| bad("expected a number")),
            Kind::Hex => u64::from_str_radix(text.trim_start_matches("0x"), 16)
                .map(|_| quote(text))
                .map_err(|_| bad("expected a hexadecimal number")),
            Kind::Str => Ok(quote(text)),
        }
    }
}

fn quote(text: &str) -> String {
    let mut out = String::from("\"");
    for c in text.chars() {
        match c {
            '"' => out += "\\\"",
            '\\' => out += "\\\\",
            '\n' => out += "\\n",
            '\t' => out += "\\t",
            c => out.push(c),
        }
    }
    out + "\""
}

/// The settings file the runtime reads: BOOTYTRAP_SETTINGS, else $XDG_CONFIG_HOME/bootytrap/settings.toml, else
/// ~/.config/bootytrap/settings.toml. None for BOOTYTRAP_SETTINGS=none.
pub fn settings_path() -> Option<PathBuf> {
    if let Some(p) = std::env::var_os("BOOTYTRAP_SETTINGS").filter(|p| !p.is_empty()) {
        return (p != "none").then(|| PathBuf::from(p));
    }
    if let Some(x) = std::env::var_os("XDG_CONFIG_HOME").filter(|x| !x.is_empty()) {
        return Some(PathBuf::from(x).join("bootytrap/settings.toml"));
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config/bootytrap/settings.toml"))
}

// A top-level `key = value` line: its key and value text (comment removed), else None
fn key_line(line: &str) -> Option<(&str, &str)> {
    let line = line.trim();
    if line.starts_with('#') || line.starts_with('[') {
        return None;
    }
    let (key, value) = line.split_once('=')?;
    let value = value.trim();
    let value = if value.starts_with('"') {
        value
    } else {
        value.split('#').next().unwrap_or("").trim()
    };
    Some((key.trim(), value))
}

/// The switch values the file sets (top-level keys only), as written.
pub fn saved_values(path: &Path) -> io::Result<BTreeMap<String, String>> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(BTreeMap::new()),
        Err(e) => return Err(e),
    };
    let mut out = BTreeMap::new();
    for line in text.lines() {
        if line.trim_start().starts_with('[') {
            break;
        }
        if let Some((key, value)) = key_line(line) {
            out.insert(key.to_string(), value.to_string());
        }
    }
    Ok(out)
}

/// Sets a switch in the file (`value` None removes it), leaving every other line, comment and table as it is. The
/// file is replaced atomically.
pub fn save_value(path: &Path, switch: &Switch, value: Option<&str>) -> io::Result<()> {
    let text = match fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == io::ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e),
    };
    let key = switch.key();
    let new_line = value.map(|v| switch.toml_value(v).map(|v| format!("{key} = {v}"))).transpose()?;
    let mut lines: Vec<String> = text.lines().map(str::to_string).collect();
    let first_table = lines.iter().position(|l| l.trim_start().starts_with('[')).unwrap_or(lines.len());
    match lines[..first_table].iter().position(|l| key_line(l).is_some_and(|(k, _)| k == key)) {
        Some(i) => match new_line {
            Some(line) => lines[i] = line,
            None => {
                lines.remove(i);
            }
        },
        None => {
            if let Some(line) = new_line {
                // after the last switch; with none yet, before the comments that introduce the first table
                match lines[..first_table].iter().rposition(|l| key_line(l).is_some()) {
                    Some(i) => lines.insert(i + 1, line),
                    None => {
                        let mut at = first_table;
                        while at > 0 && lines[at - 1].trim_start().starts_with('#') {
                            at -= 1;
                        }
                        let blank_before = at == 0 || lines[at - 1].trim().is_empty();
                        lines.insert(at, line);
                        if at < lines.len() - 1 {
                            lines.insert(at + 1, String::new());
                        }
                        if !blank_before {
                            lines.insert(at, String::new());
                        }
                    }
                }
            }
        }
    }
    let mut out = lines.join("\n");
    out.push('\n');
    let parent = path.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    io::Write::write_all(&mut file, out.as_bytes())?;
    file.as_file().sync_all()?;
    file.persist(path).map_err(|e| e.error)?;
    Ok(())
}

/// The switches set in the environment now, by variable name: they win over the file.
pub fn environment_values() -> BTreeMap<&'static str, String> {
    SWITCHES
        .iter()
        .filter_map(|s| std::env::var(s.variable()).ok().map(|v| (s.name, v)))
        .collect()
}
