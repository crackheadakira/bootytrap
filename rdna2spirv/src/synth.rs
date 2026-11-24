//! `rdna2spirv synth`: one-instruction compute programs built from the corpus, one per instruction form (op,
//! operand kinds and widths, modifier names, wave size of the program it came from), for checking `_insn` branches
//! before whole programs can be translated (docs/rdna2spirv_rust.md, phase 3).

use std::collections::HashMap;
use std::io::Write;
use std::path::Path;

use crate::ir::{Insn, Val, parse_line};
use crate::prelude::{BRANCHES, base_op, root_of};

fn form(ins: &Insn, wave: u32) -> String {
    let mut k = format!("w{wave}|{}", ins.op);
    for a in &ins.args {
        k.push('|');
        k.push_str(&a.k);
        if let Some(n) = a.n {
            k.push_str(&format!("n{n}"));
        }
        if a.k == "special" || a.k == "target" || a.k == "interp" {
            k.push_str(a.tt());
        }
        if let Some(Val::Int(v)) = a.v {
            k.push_str(if (-16..=64).contains(&v) { "i" } else { "L" });
        }
        for (f, c) in [
            (a.neg, 'N'),
            (a.abs, 'A'),
            (a.sext, 'S'),
            (a.f64_literal, 'D'),
        ] {
            if f == Some(true) {
                k.push(c);
            }
        }
    }
    for m in &ins.mods {
        k.push('|');
        k.push_str(m.split(':').next().unwrap_or(""));
    }
    k
}

pub fn run(dir: &str, out: &str, per_form: usize) -> std::io::Result<()> {
    let mut files: Vec<String> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|x| x == "s"))
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    files.sort();
    let out = Path::new(out);
    std::fs::create_dir_all(out.join("disasm"))?;
    std::fs::create_dir_all(out.join("fssm"))?;
    let mut seen: HashMap<String, usize> = HashMap::new();
    let mut index = Vec::new();
    for path in &files {
        let name = crate::pystr::stem(path);
        let Ok(blob) = std::fs::read(root_of(path).join("fssm").join(format!("{name}.fssm")))
        else {
            continue;
        };
        let Some(wave) = crate::fssm::wave_size(&blob) else {
            continue;
        };
        let text = String::from_utf8_lossy(&std::fs::read(path)?).into_owned();
        for line in text.lines() {
            if !line.starts_with('\t')
                || line.trim_start().starts_with('.')
                || line.starts_with("; ---")
            {
                continue;
            }
            let Some(ins) = parse_line(line) else {
                continue;
            };
            let op = base_op(&ins.op);
            if BRANCHES.contains(&op)
                || op == "s_endpgm"
                || op.starts_with("s_getpc")
                || op.starts_with("s_setpc")
                || op.starts_with("s_swappc")
            {
                continue;
            }
            let count = seen.entry(form(&ins, wave)).or_insert(0);
            if *count >= per_form {
                continue;
            }
            *count += 1;
            let n = index.len();
            let pname = format!("cs_synth{wave}_{n:06}");
            let mut hdr = vec![0u8; 0x148];
            hdr[..4].copy_from_slice(b"FSSM");
            hdr[0xD4..0xD8].copy_from_slice(&(if wave == 32 { 0x20u32 } else { 0 }).to_le_bytes());
            // 16 user SGPRs, all workgroup ids, three thread ids, 32 KiB of LDS; 64 x 1 x 1 threads
            let rsrc2: u32 = 16 << 1 | 7 << 7 | 2 << 11 | 64 << 15;
            for (i, w) in [rsrc2, 64, 1, 1].iter().enumerate() {
                hdr[0x138 + 4 * i..0x13C + 4 * i].copy_from_slice(&w.to_le_bytes());
            }
            std::fs::write(out.join("fssm").join(format!("{pname}.fssm")), &hdr)?;
            let mut f = std::fs::File::create(out.join("disasm").join(format!("{pname}.s")))?;
            writeln!(f, "{line}\n\ts_endpgm")?;
            index.push(format!(
                "{{\"name\": \"{pname}\", \"file\": \"{pname}.dxbc\", \"stage\": \"cs\"}}"
            ));
        }
    }
    std::fs::write(out.join("index.json"), format!("[{}]", index.join(", ")))?;
    eprintln!(
        "synth: {} programs, {} forms, from {} listings",
        index.len(),
        seen.len(),
        files.len()
    );
    Ok(())
}
