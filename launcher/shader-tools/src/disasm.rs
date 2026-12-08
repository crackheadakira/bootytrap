//! Disassemble the RDNA2 code in unpacked FSSM blobs with llvm-mc (was tools/shader_disasm.py).
//!
//! The code section offset is the u32 at 0xC0; instructions start 0x28 bytes into it and run to the last
//! dword-aligned s_endpgm, minus a trailing constant-data block. The wave size is FSSM u32[0xD4] bit 5 (set for
//! wave32). `LLVM_MC` names llvm-mc (a path, or a command line split on whitespace); the default is `llvm-mc`.

use crate::fssm::index_stems;
use std::{
    collections::BTreeMap,
    fs,
    io::{self, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicUsize, Ordering},
        Mutex,
    },
};

const TRIPLE: &str = "amdgcn--amdpal";
const ENDPGM: [u8; 4] = [0x00, 0x00, 0x81, 0xbf];
const WAVE64_ATTR: &str = "-mattr=+wavefrontsize64,-wavefrontsize32";
const MAX_DATA_DWORDS: usize = 1 << 16;

/// The llvm-mc command line from `LLVM_MC`.
pub fn mc_command() -> Vec<String> {
    let raw = std::env::var("LLVM_MC").unwrap_or_default();
    let raw = raw.trim();
    if raw.is_empty() {
        return vec!["llvm-mc".into()];
    }
    if Path::new(raw).is_file() {
        return vec![raw.into()];
    }
    raw.split_whitespace().map(str::to_owned).collect()
}

/// `llvm-mc --version`, for the build fingerprint.
pub fn mc_version() -> io::Result<Vec<u8>> {
    let mc = mc_command();
    let out = Command::new(&mc[0]).args(&mc[1..]).arg("--version").output()?;
    if !out.status.success() {
        return Err(io::Error::other(format!("llvm-mc --version: {}", String::from_utf8_lossy(&out.stderr))));
    }
    Ok(out.stdout)
}

fn run_mc(args: &[&str], input: &str) -> io::Result<(bool, String, String)> {
    let mc = mc_command();
    let mut child = Command::new(&mc[0])
        .args(&mc[1..])
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    let mut stdin = child.stdin.take().unwrap();
    let input = input.to_owned();
    let writer = std::thread::spawn(move || stdin.write_all(input.as_bytes()));
    let out = child.wait_with_output()?;
    let _ = writer.join();
    Ok((
        out.status.success(),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    ))
}

/// Disassemble one s_endpgm first, so a missing tool or AMDGPU target fails now and not per shader.
pub(crate) fn probe(mcpu: &str) -> io::Result<()> {
    let (ok, out, err) = run_mc(&["--disassemble", &format!("-triple={TRIPLE}"), &format!("-mcpu={mcpu}")], "0x00 0x00 0x81 0xbf")
        .map_err(|e| io::Error::other(format!("llvm-mc could not be started: {e}; put it on PATH or set LLVM_MC")))?;
    if !ok || !out.contains("s_endpgm") {
        let why = err.lines().next().unwrap_or("no s_endpgm").to_owned();
        return Err(io::Error::other(format!("llvm-mc did not disassemble an s_endpgm: {why} (needs the AMDGPU target)")));
    }
    Ok(())
}

fn llvm_disasm(code: &[u8], mcpu: &str, wave32: bool) -> (String, usize, String) {
    // One dword per line: llvm-mc echoes the whole input line for each invalid word.
    let text: Vec<String> = code
        .chunks(4)
        .map(|w| w.iter().map(|b| format!("0x{b:02x}")).collect::<Vec<_>>().join(" "))
        .collect();
    let triple = format!("-triple={TRIPLE}");
    let cpu = format!("-mcpu={mcpu}");
    let mut args = vec!["--disassemble", &triple, &cpu, "-show-encoding"];
    if !wave32 {
        args.push(WAVE64_ATTR);
    }
    match run_mc(&args, &text.join("\n")) {
        Err(e) => (String::new(), 0, e.to_string()),
        Ok((ok, out, err)) => {
            let bad = err.matches("invalid instruction encoding").count();
            if !ok {
                let msg = if err.trim().is_empty() { "llvm-mc failed".to_owned() } else { err.trim().to_owned() };
                (String::new(), bad, msg)
            } else {
                (out, bad, err)
            }
        }
    }
}

/// Byte offsets of the words llvm-mc rejected, in order (one dword per input line).
fn invalid_offsets(err: &str) -> Vec<usize> {
    err.lines()
        .filter_map(|l| {
            let rest = l.strip_prefix("<stdin>:")?;
            let (line, rest) = rest.split_once(':')?;
            let (_, rest) = rest.split_once(':')?;
            rest.trim_start().starts_with("warning: invalid instruction encoding").then_some(())?;
            line.parse::<usize>().ok().map(|n| 4 * (n - 1))
        })
        .collect()
}

const DPP_ROWS: [(u32, &str); 5] = [(0x101, "row_shl"), (0x111, "row_shr"), (0x121, "row_ror"), (0x150, "row_share"), (0x160, "row_xmask")];

/// The listing line for a VOPC-with-DPP instruction at byte `o` (llvm-mc's gfx10 decoder has none), or `None`.
fn vopc_dpp(code: &[u8], o: usize, mcpu: &str, wave32: bool) -> Option<String> {
    if o + 8 > code.len() {
        return None;
    }
    let w0 = u32::from_le_bytes(code[o..o + 4].try_into().unwrap());
    let w1 = u32::from_le_bytes(code[o + 4..o + 8].try_into().unwrap());
    let marker = w0 & 0x1FF;
    if w0 >> 25 != 0x3E || ![0xFA, 0xE9, 0xEA].contains(&marker) {
        return None;
    }
    let vgpr = w1 & 0xFF;
    let (plain, _, _) = llvm_disasm(&((w0 & !0x1FF) | 0x100 | vgpr).to_le_bytes(), mcpu, wave32);
    let text = plain.lines().find(|l| l.contains("_e32 ")).map(|l| l.split(';').next().unwrap().trim().to_owned())?;
    if !text.starts_with("v_cmp") {
        return None;
    }
    let text = text.replacen("_e32 ", "_dpp ", 1);
    let mods = if marker == 0xFA {
        let (ctrl, fi, bound) = ((w1 >> 8) & 0x1FF, (w1 >> 18) & 1, (w1 >> 19) & 1);
        if (w1 >> 20) & 0xF != 0 {
            return None;
        }
        let control = if ctrl <= 0xFF {
            format!("quad_perm:[{}]", (0..4).map(|i| ((ctrl >> (2 * i)) & 3).to_string()).collect::<Vec<_>>().join(","))
        } else if ctrl == 0x140 {
            "row_mirror".into()
        } else if ctrl == 0x141 {
            "row_half_mirror".into()
        } else {
            let (b, n) = DPP_ROWS.iter().copied().find(|&(b, n)| {
                let span = if n == "row_share" || n == "row_xmask" { 16 } else { 15 };
                b <= ctrl && ctrl < b + span
            })?;
            let add = if n == "row_share" || n == "row_xmask" { 0 } else { 1 };
            format!("{n}:{}", ctrl - b + add)
        };
        let mut m = format!("{control} row_mask:0x{:x} bank_mask:0x{:x}", (w1 >> 28) & 0xF, (w1 >> 24) & 0xF);
        if bound == 1 {
            m += " bound_ctrl:1";
        }
        if fi == 1 {
            m += " fi:1";
        }
        m
    } else {
        let sel: Vec<String> = (0..8).map(|i| ((w1 >> (8 + 3 * i)) & 7).to_string()).collect();
        format!("dpp8:[{}]{}", sel.join(","), if marker == 0xEA { " fi:1" } else { "" })
    };
    let encoding: Vec<String> = code[o..o + 8].iter().map(|b| format!("0x{b:02x}")).collect();
    Some(format!("\t{text} {mods} ; encoding: [{}]", encoding.join(",")))
}

pub(crate) fn disasm(code: &[u8], mcpu: &str, wave32: bool) -> (String, usize, String) {
    let (asm, bad, err) = llvm_disasm(code, mcpu, wave32);
    if bad == 0 || asm.is_empty() {
        return (asm, bad, err);
    }
    for o in invalid_offsets(&err) {
        let Some(line) = vopc_dpp(code, o, mcpu, wave32) else { continue };
        let (head, hbad, herr) = disasm(&code[..o], mcpu, wave32);
        let (tail, tbad, terr) = disasm(&code[o + 8..], mcpu, wave32);
        return (format!("{}\n{line}\n{tail}", head.trim_end_matches('\n')), hbad + tbad, herr + &terr);
    }
    (asm, bad, err)
}

fn data_block_start(b: &[u8], start: usize, end: usize) -> usize {
    let last = end - 4;
    let limit = ((last - start) / 4).saturating_sub(1).min(MAX_DATA_DWORDS);
    for n in 0..=limit {
        let Some(count) = last.checked_sub(4 * (n + 1)) else { break };
        if count < start + 4 {
            break;
        }
        if u32::from_le_bytes(b[count..count + 4].try_into().unwrap()) as usize == n && b[count - 4..count] == ENDPGM {
            return count;
        }
    }
    end
}

fn rfind_aligned(b: &[u8], start: usize, end: usize) -> Option<usize> {
    let mut i = end.checked_sub(4)?;
    loop {
        if i < start {
            return None;
        }
        if b[i..i + 4] == ENDPGM && (i - start) % 4 == 0 {
            return Some(i);
        }
        i = i.checked_sub(1)?;
    }
}

/// (start or None for the scan fallback, end, how).
fn code_range(b: &[u8]) -> (Option<usize>, Option<usize>, &'static str) {
    let off = if b.len() >= 0xC4 { u32::from_le_bytes(b[0xC0..0xC4].try_into().unwrap()) as usize } else { 0 };
    let start = off + 0x28;
    if off > 0 && start < b.len() {
        if let Some(last) = rfind_aligned(b, start, b.len()) {
            return (Some(start), Some(data_block_start(b, start, last + 4)), "header");
        }
    }
    let end = (0..b.len().saturating_sub(3)).step_by(4).find(|&i| b[i..i + 4] == ENDPGM);
    (None, end.map(|e| e + 4), "scan")
}

enum Outcome {
    Clean,
    Invalid,
    NoEnd,
    ScanFailed,
    Failed(String),
}

fn one(path: &Path, out: &Path, mcpu: &str) -> io::Result<Outcome> {
    let b = fs::read(path)?;
    let (start, end, how) = code_range(&b);
    let Some(end) = end else { return Ok(Outcome::NoEnd) };
    // FSSM u32[0xD4] bit 5: set for wave32; wave32 without a header.
    let wave32 = !(b.len() >= 0xD8 && &b[..4] == b"FSSM" && u32::from_le_bytes(b[0xD4..0xD8].try_into().unwrap()) & 0x20 == 0);
    let start = match start {
        Some(s) => s,
        None => {
            let mut best = None;
            let low = end.saturating_sub(0x4000).max(0x100);
            let mut s = end - 4;
            while s >= low {
                if disasm(&b[s..end], mcpu, wave32).1 == 0 {
                    best = Some(s);
                }
                if s < 4 {
                    break;
                }
                s -= 4;
            }
            match best {
                Some(s) => s,
                None => return Ok(Outcome::ScanFailed),
            }
        }
    };
    let (asm, bad, err) = disasm(&b[start..end], mcpu, wave32);
    if asm.trim().is_empty() {
        return Ok(Outcome::Failed(err.lines().next().unwrap_or("no output").to_owned()));
    }
    let name = path.file_stem().unwrap().to_string_lossy();
    let mut text = format!(
        "; {name}  code 0x{start:x}..0x{end:x} ({how}), {mcpu}, {bad} invalid words{}\n",
        if wave32 { "" } else { ", decoded as wave64" }
    );
    text += &asm;
    if !err.trim().is_empty() {
        text += &format!("\n; --- llvm-mc messages ---\n; {}\n", err.trim().replace('\n', "\n; "));
    }
    let dst = out.join(format!("{name}.s"));
    let staged = out.join(format!(".disasm-{name}.tmp"));
    fs::write(&staged, text)?;
    fs::rename(staged, dst)?;
    Ok(if bad == 0 { Outcome::Clean } else { Outcome::Invalid })
}

/// Disassemble every FSSM the unpack index lists (`<fssm>/<name>.fssm`) into `<out>/<name>.s` with `jobs`
/// threads, and remove listings no input names.
pub fn disasm_dir(fssm: &Path, unpack_index: &Path, out: &Path, mcpu: &str, jobs: usize, log: &mut dyn Write) -> io::Result<()> {
    let files: Vec<PathBuf> = index_stems(unpack_index, "name", "")?
        .into_iter()
        .map(|s| fssm.join(format!("{s}.fssm")))
        .collect();
    if let Some(missing) = files.iter().find(|p| !p.is_file()) {
        return Err(io::Error::other(format!("declared FSSM file is missing: {}", missing.display())));
    }
    if files.is_empty() {
        return Err(io::Error::other(format!("no .fssm files in {}", fssm.display())));
    }
    fs::create_dir_all(out)?;
    probe(mcpu)?;
    let next = AtomicUsize::new(0);
    let tally: Mutex<BTreeMap<&str, usize>> = Mutex::default();
    let failed: Mutex<Vec<(PathBuf, String)>> = Mutex::default();
    let error: Mutex<Option<io::Error>> = Mutex::default();
    std::thread::scope(|s| {
        for _ in 0..jobs.max(1) {
            s.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(path) = files.get(i) else { break };
                let key = match one(path, out, mcpu) {
                    Ok(Outcome::Clean) => "clean",
                    Ok(Outcome::Invalid) => "invalid words",
                    Ok(Outcome::NoEnd) => "no s_endpgm",
                    Ok(Outcome::ScanFailed) => "scan failed",
                    Ok(Outcome::Failed(why)) => {
                        failed.lock().unwrap().push((path.clone(), why));
                        "failed"
                    }
                    Err(e) => {
                        error.lock().unwrap().get_or_insert(e);
                        "error"
                    }
                };
                *tally.lock().unwrap().entry(key).or_default() += 1;
            });
        }
    });
    if let Some(e) = error.into_inner().unwrap() {
        return Err(e);
    }
    let tally = tally.into_inner().unwrap();
    writeln!(log, "{} shaders -> {}: {tally:?}", files.len(), out.display())?;
    let failed = failed.into_inner().unwrap();
    if let Some((path, why)) = failed.first() {
        return Err(io::Error::other(format!("{} shader(s) produced no disassembly, first {}: {why}", failed.len(), path.display())));
    }
    if tally.get("clean").copied().unwrap_or(0) + tally.get("invalid words").copied().unwrap_or(0) == 0 {
        return Err(io::Error::other(format!("no disassembly produced for {}", fssm.display())));
    }
    // A shader dropped by a re-carve must not keep its old listing: the translator reads every .s in the folder.
    let stems: std::collections::HashSet<String> = files.iter().map(|p| p.file_stem().unwrap().to_string_lossy().into_owned()).collect();
    for entry in fs::read_dir(out)? {
        let entry = entry?;
        let name = entry.file_name().to_string_lossy().into_owned();
        if let Some(stem) = name.strip_suffix(".s") {
            if entry.file_type()?.is_file() && !stems.contains(stem) {
                fs::remove_file(entry.path())?;
            }
        }
    }
    Ok(())
}
