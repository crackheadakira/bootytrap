use victory_shader::hash::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Unsupported(pub String);

impl std::fmt::Display for Unsupported {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

pub type R<T> = Result<T, Unsupported>;

pub fn unsupported<T>(m: impl Into<String>) -> R<T> {
    Err(Unsupported(m.into()))
}

#[derive(Clone, Debug)]
pub struct MsInfo {
    pub maxv: i64,
    pub maxp: i64,
    pub topology: i64,
    pub threads: i64,
    pub size: (i64, i64, i64),
    pub shared: i64,
}

/// The folder the listing's folder sits in, where the carve keeps the blobs and index
pub fn root_of(path: &str) -> PathBuf {
    let real = std::fs::canonicalize(path).unwrap_or_else(|_| PathBuf::from(path));
    real.parent()
        .and_then(Path::parent)
        .map(Path::to_path_buf)
        .unwrap_or_default()
}

/// The shader stage from the carve index next to the input folder (read once per process, from the first path's
/// index), else from the name's prefix
pub fn stage_of(name: &str, path: &str) -> String {
    // Per index.json: one process (the launcher) translates several corpora, each with its own index
    static STAGES: OnceLock<Mutex<HashMap<PathBuf, HashMap<String, String>>>> = OnceLock::new();
    let lock = STAGES.get_or_init(|| Mutex::new(HashMap::default()));
    let mut guard = lock.lock().unwrap();
    let idx = root_of(path).join("index.json");
    let stages = guard.entry(idx.clone()).or_insert_with(|| {
        let mut m = HashMap::default();
        let entries = std::fs::read_to_string(&idx)
            .ok()
            .and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok());
        if let Some(serde_json::Value::Array(entries)) = entries {
            for e in entries {
                if let (Some(file), Some(stage)) = (
                    e.get("file").and_then(|v| v.as_str()),
                    e.get("stage").and_then(|v| v.as_str()),
                ) {
                    let key: String = file
                        .chars()
                        .take(file.chars().count().saturating_sub(5))
                        .collect();
                    m.insert(key, stage.to_string());
                }
            }
        }
        m
    });
    if let Some(s) = stages.get(name) {
        return s.clone();
    }
    let chars: Vec<char> = name.chars().collect();
    if chars.get(2) == Some(&'_') {
        chars[..2].iter().collect::<String>().to_lowercase()
    } else {
        "?".into()
    }
}

/// (fssm/<name>.fssm, fspx/<name>.code, fspx/<name>.json) next to the listing's folder
pub fn native_paths(path: &str, name: &str) -> (PathBuf, PathBuf, PathBuf) {
    let root = root_of(path);
    (
        root.join("fssm").join(format!("{name}.fssm")),
        root.join("fspx").join(format!("{name}.code")),
        root.join("fspx").join(format!("{name}.json")),
    )
}

/// The bytes the listing was disassembled from: the FSSM blob, or the FSPX program when there is no FSSM
pub fn native_blob(path: &str, name: &str) -> std::io::Result<Vec<u8>> {
    let (fssm, code, _) = native_paths(path, name);
    std::fs::read(if fssm.is_file() || !code.is_file() {
        fssm
    } else {
        code
    })
}

/// An FSPX program's wave size from its dispatch state, None for FSSM programs
pub fn fspx_wave_size(path: &str, name: &str) -> Option<u32> {
    let (fssm_p, _, meta) = native_paths(path, name);
    if fssm_p.is_file() || !meta.is_file() {
        return None;
    }
    let text = std::fs::read_to_string(meta).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    match v.get("wave32")? {
        serde_json::Value::Bool(b) => Some(if *b { 32 } else { 64 }),
        _ => None,
    }
}

/// A compute program's COMPUTE_PGM_RSRC2 and group size, from the FSSM header or the FSPX dispatch state
pub fn cs_dispatch_state(path: &str, name: &str) -> R<(u32, i64, i64, i64)> {
    let (fssm, _, meta) = native_paths(path, name);
    if fssm.is_file() || !meta.is_file() {
        let hdr =
            std::fs::read(&fssm).map_err(|e| Unsupported(format!("EXC FileNotFoundError {e}")))?;
        if hdr.len() < 0x148 {
            return unsupported("EXC struct.error");
        }
        let w = |o: usize| u32::from_le_bytes(hdr[o..o + 4].try_into().unwrap());
        return Ok((
            w(0x138),
            i64::from(w(0x13C)),
            i64::from(w(0x140)),
            i64::from(w(0x144)),
        ));
    }
    let text =
        std::fs::read_to_string(&meta).map_err(|e| Unsupported(format!("EXC OSError {e}")))?;
    let m: serde_json::Value =
        serde_json::from_str(&text).map_err(|_| Unsupported("EXC JSONDecodeError".into()))?;
    let t = &m["threads"];
    Ok((
        m["rsrc2"].as_u64().unwrap_or(0) as u32,
        t[0].as_i64().unwrap_or(0),
        t[1].as_i64().unwrap_or(0),
        t[2].as_i64().unwrap_or(0),
    ))
}
