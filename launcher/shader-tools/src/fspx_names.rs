use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    fs::{self, File},
    io::{self, BufWriter, Read, Write},
    path::{Path, PathBuf},
};

#[derive(Debug)]
pub struct NameReport {
    pub programs_with_prologues: usize,
    pub named_programs: usize,
    pub unnamed: Vec<String>,
}

fn files(dir: &Path) -> io::Result<Vec<PathBuf>> {
    fs::read_dir(dir)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect()
}

fn stem(path: &Path) -> io::Result<&str> {
    path.file_stem()
        .and_then(|name| name.to_str())
        .ok_or_else(|| io::Error::other(format!("invalid shader filename: {}", path.display())))
}

fn word(bytes: &[u8]) -> u32 {
    u32::from_le_bytes(bytes[..4].try_into().expect("complete word"))
}

/// Match the two shader hash words from each FSPX prologue to carved DXBCs.
/// DLL programs without a matching DXBC use the source DLL name and offset.
pub fn write_fspx_names(root: &Path) -> io::Result<NameReport> {
    let programs = files(&root.join("fspx/fspx"))?;
    let mut keys = HashMap::<u32, Vec<(&str, u32)>>::new();
    let mut total = 0;

    for path in &programs {
        if path.extension().is_none_or(|ext| ext != "code") {
            continue;
        }

        let mut head = [0; 24];
        match File::open(path)?.read_exact(&mut head) {
            Ok(()) => {}
            Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => continue,
            Err(error) => return Err(error),
        }

        keys.entry(word(&head[8..]))
            .or_default()
            .push((stem(path)?, word(&head[20..])));

        total += 1;
    }

    let mut names = BTreeMap::<&str, BTreeSet<String>>::new();
    for path in files(&root.join("dxbc"))? {
        if path.extension().is_none_or(|ext| ext != "dxbc") {
            continue;
        }

        let name = stem(&path)?;
        let bytes = fs::read(&path)?;
        let end = bytes.len() / 4 * 4;

        for at in (0..end.saturating_sub(8)).step_by(4) {
            if let Some(matches) = keys.get(&word(&bytes[at..])) {
                let second = word(&bytes[at + 8..]);

                for &(payload, expected) in matches {
                    if second == expected {
                        names.entry(payload).or_default().insert(name.to_owned());
                    }
                }
            }
        }
    }

    let mut unnamed = Vec::new();
    for path in &programs {
        if path.extension().is_none_or(|ext| ext != "json") {
            continue;
        }

        let payload = stem(path)?;
        if names.contains_key(payload) {
            continue;
        }

        let info: serde_json::Value = match serde_json::from_reader(File::open(path)?) {
            Ok(info) => info,
            Err(error) if error.is_io() => return Err(io::Error::other(error)),
            Err(_) => {
                unnamed.push(payload.to_owned());
                continue;
            }
        };

        let source = &info["source"];
        let file = source["file"].as_str().unwrap_or_default();

        if file.to_ascii_lowercase().ends_with(".dll") {
            let at = source["offset"].as_u64().unwrap_or(0);

            names
                .entry(payload)
                .or_default()
                .insert(format!("{}@{at:#x}", &file[..file.len() - 4]));
        } else {
            unnamed.push(payload.to_owned());
        }
    }

    let mut out = BufWriter::new(File::create(root.join("spirv/fspx/names.tsv"))?);
    for (payload, aliases) in &names {
        writeln!(
            out,
            "{payload}\t{}",
            aliases
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join("|")
        )?;
    }

    out.flush()?;
    unnamed.sort();

    Ok(NameReport {
        programs_with_prologues: total,
        named_programs: names.len(),
        unnamed,
    })
}
