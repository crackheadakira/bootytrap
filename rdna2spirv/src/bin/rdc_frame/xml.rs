// Reading a RenderDoc XML export chunk by chunk, and its buffers from the zip next to it

use victory_shader::hash::HashSet;
use std::fs;
use std::io::BufReader;
use std::path::Path;
use std::process::Command;

use quick_xml::events::Event;
use quick_xml::reader::Reader;
use sha2::{Digest, Sha256};

// One serialised chunk, flattened: (path of `name` attributes, value)
pub struct Chunk {
    pub index: u64,
    pub name: String,
    pub fields: Vec<(String, String)>,
}

impl Chunk {
    pub fn get(&self, path: &str) -> Option<&str> {
        self.fields
            .iter()
            .find(|(p, _)| p == path)
            .map(|(_, v)| v.as_str())
    }
    pub fn all<'a>(&'a self, suffix: &'a str) -> impl Iterator<Item = &'a str> + 'a {
        self.fields
            .iter()
            .filter(move |(p, _)| p.ends_with(suffix))
            .map(|(_, v)| v.as_str())
    }
}

pub fn chunks(path: &Path, mut each: impl FnMut(Chunk)) {
    let mut reader = Reader::from_reader(BufReader::with_capacity(
        1 << 20,
        fs::File::open(path).expect("xml"),
    ));
    reader.config_mut().trim_text(true);
    let mut buf = Vec::new();
    let mut stack: Vec<String> = Vec::new();
    let mut cur: Option<Chunk> = None;
    let mut text = String::new();
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(e)) => {
                let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
                let mut name = String::new();
                let mut index = 0u64;
                for a in e.attributes().flatten() {
                    let v = String::from_utf8_lossy(&a.value).to_string();
                    match a.key.as_ref() {
                        b"name" => name = v,
                        b"chunkIndex" => index = v.parse().unwrap_or(0),
                        _ => {}
                    }
                }
                if tag == "chunk" {
                    cur = Some(Chunk {
                        index,
                        name,
                        fields: Vec::new(),
                    });
                    stack.clear();
                } else if cur.is_some() {
                    stack.push(if name.is_empty() { tag } else { name });
                }
                text.clear();
            }
            Ok(Event::Empty(e)) => {
                if let Some(c) = cur.as_mut() {
                    let mut name = String::new();
                    for a in e.attributes().flatten() {
                        if a.key.as_ref() == b"name" {
                            name = String::from_utf8_lossy(&a.value).to_string();
                        }
                    }
                    let mut p = stack.join("/");
                    if !p.is_empty() {
                        p.push('/');
                    }
                    p.push_str(&name);
                    c.fields.push((p, String::new()));
                }
            }
            Ok(Event::Text(t)) => {
                text = String::from_utf8_lossy(t.as_ref()).to_string();
            }
            Ok(Event::End(e)) => {
                let tag = String::from_utf8_lossy(e.name().as_ref()).to_string();
                if tag == "chunk" {
                    if let Some(c) = cur.take() {
                        each(c);
                    }
                } else if let Some(c) = cur.as_mut() {
                    let p = stack.join("/");
                    if !text.is_empty() {
                        c.fields.push((p, std::mem::take(&mut text)));
                    }
                    stack.pop();
                }
                text.clear();
            }
            Ok(Event::Eof) => break,
            Err(e) => panic!("xml at {}: {e}", reader.buffer_position()),
            _ => {}
        }
        buf.clear();
    }
}

pub fn sha(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    h.finalize().iter().map(|b| format!("{b:02x}")).collect()
}

pub fn extract(zip: &Path, dir: &Path, indices: &[u64]) {
    fs::create_dir_all(dir).unwrap();
    let listing = Command::new("unzip").arg("-Z1").arg(zip).output();
    let Ok(listing) = listing else {
        return;
    };
    if !listing.status.success() {
        return;
    }
    let available: HashSet<String> = String::from_utf8_lossy(&listing.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    let mut missing: Vec<String> = indices
        .iter()
        .map(|i| format!("{i:06}"))
        .filter(|n| available.contains(n) && !dir.join(n).exists())
        .collect();
    missing.sort_unstable();
    missing.dedup();
    for batch in missing.chunks(2000) {
        let st = Command::new("unzip")
            .arg("-qq")
            .arg("-o")
            .arg(zip)
            .args(batch)
            .arg("-d")
            .arg(dir)
            .status();
        if !st.map(|s| s.success()).unwrap_or(false) {
            eprintln!("rdc_frame: unzip of {} buffers failed", batch.len());
        }
    }
}
