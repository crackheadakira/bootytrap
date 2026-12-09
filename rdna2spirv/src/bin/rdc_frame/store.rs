// The frame's memory and images as a dispatch saw them: memory snapshots with the frame's writes up to that moment,
// paged in by GPU address (the sparse window and descriptor-bound buffers), and the images behind the bindless
// descriptor arrays, sampled, fetched and written by format.

use std::collections::{BTreeMap, BTreeSet};
use victory_shader::hash::HashMap;
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use crate::model::{Frame, WriteKind};

const PAGE: u64 = 65536;
const PAGE_SHARDS: usize = 64;

// the replay's current chunk: what memory a dispatch sees
pub struct Time(AtomicU64);

impl Time {
    pub fn get(&self) -> u64 {
        self.0.load(Ordering::Relaxed)
    }
    pub fn set(&self, t: u64) {
        self.0.store(t, Ordering::Relaxed)
    }
}

type Pages = HashMap<(u64, u64), Arc<(Vec<u8>, u64)>>;

/// memory as it is now somewhere else (the GPU replay's mirror): 64 KiB pages of a memory object
pub trait LivePages: Send + Sync {
    fn page(&self, mem: u64, page: u64) -> Option<Vec<u8>>;
}

pub struct Store {
    pub frame: &'static Frame,
    bufdir: PathBuf,
    pub time: Time,
    // pages of memory as of a time, sharded so threads rarely wait for each other
    pages: Vec<Mutex<Pages>>,
    // memory-level writes per memory: (time, memory offset, bytes)
    mem_writes: HashMap<u64, Vec<(u64, u64, u64, MemData)>>,
    // the window's buffers: (address, buffer)
    windows: Vec<(u64, u64)>,
    // descriptor-bound buffers: (address, buffer, offset, size)
    pub bound: Mutex<Vec<(u64, u64, u64, u64)>>,
    pub missing: Mutex<BTreeSet<u64>>,
    pub unmapped: Mutex<BTreeMap<u64, u64>>,
    // while set, memory reads come from it (cached until live_reset) instead of the snapshots and the frame's writes
    live: std::sync::RwLock<Option<Arc<dyn LivePages>>>,
    live_pages: Vec<Mutex<HashMap<(u64, u64), Arc<(Vec<u8>, u64)>>>>,
}

#[derive(Clone)]
enum MemData {
    Buffer(u64, u64), // export buffer index, byte offset into it
    Fill(u32),
    Copy(u64, u64), // source buffer, offset in it (read as of the copy)
}

impl Store {
    pub fn new(frame: &'static Frame, bufdir: PathBuf) -> Store {
        let mut windows: Vec<(u64, u64)> = frame
            .buffers
            .iter()
            .filter(|(_, b)| b.address.is_some() && !b.pages.is_empty())
            .map(|(&id, b)| (b.address.unwrap(), id))
            .collect();
        windows.sort();
        if std::env::var("RDC_WINDOWS").is_ok_and(|v| v == "1") {
            for &(a, id) in &windows {
                let b = &frame.buffers[&id];
                let resident = b.pages.iter().filter(|p| p.is_some()).count() as u64 * b.page_size;
                println!(
                    "window {a:#x}: {} MiB, {} MiB resident",
                    b.size >> 20,
                    resident >> 20
                );
            }
            let mems: BTreeSet<u64> = windows
                .iter()
                .flat_map(|w| frame.buffers[&w.1].pages.iter().flatten().map(|p| p.0))
                .collect();
            let sizes: Vec<u64> = mems
                .iter()
                .map(|m| frame.memories.get(m).map(|x| x.size).unwrap_or(0))
                .collect();
            println!(
                "{} memories behind the windows, {} MiB, largest {} MiB, {} with snapshots",
                mems.len(),
                sizes.iter().sum::<u64>() >> 20,
                sizes.iter().max().unwrap_or(&0) >> 20,
                mems.iter()
                    .filter(|m| frame.memories.get(m).is_some_and(|x| x.snapshot.is_some()))
                    .count()
            );
        }
        let mut mem_writes: HashMap<u64, Vec<(u64, u64, u64, MemData)>> = HashMap::default();
        for w in &frame.writes {
            let mut pieces: Vec<(u64, u64, u64, MemData)> = Vec::new(); // (memory, offset, len, data)
            match &w.kind {
                WriteKind::Memory {
                    memory,
                    offset,
                    data,
                    len,
                } => pieces.push((*memory, *offset, *len, MemData::Buffer(*data, 0))),
                WriteKind::Update {
                    buffer,
                    offset,
                    data,
                    len,
                } => {
                    for (m, mo, l, o) in buffer_pieces(frame, *buffer, *offset, *len) {
                        pieces.push((m, mo, l, MemData::Buffer(*data, o)));
                    }
                }
                WriteKind::Fill {
                    buffer,
                    offset,
                    size,
                    value,
                } => {
                    let Some(b) = frame.buffers.get(buffer) else {
                        continue;
                    };
                    let size = if *size == u64::MAX {
                        b.size.saturating_sub(*offset)
                    } else {
                        *size
                    };
                    for (m, mo, l, _) in buffer_pieces(frame, *buffer, *offset, size) {
                        pieces.push((m, mo, l, MemData::Fill(*value)));
                    }
                }
                WriteKind::Copy { src, dst, regions } => {
                    for &(so, d_off, size) in regions {
                        for (m, mo, l, o) in buffer_pieces(frame, *dst, d_off, size) {
                            pieces.push((m, mo, l, MemData::Copy(*src, so + o)));
                        }
                    }
                }
            }
            for (m, mo, l, d) in pieces {
                mem_writes.entry(m).or_default().push((w.at, mo, l, d));
            }
        }
        for v in mem_writes.values_mut() {
            v.sort_by_key(|e| e.0);
        }
        Store {
            frame,
            bufdir,
            time: Time(AtomicU64::new(0)),
            pages: (0..PAGE_SHARDS)
                .map(|_| Mutex::new(HashMap::default()))
                .collect(),
            mem_writes,
            windows,
            bound: Mutex::new(Vec::new()),
            missing: Mutex::new(BTreeSet::new()),
            unmapped: Mutex::new(BTreeMap::new()),
            live: std::sync::RwLock::new(None),
            live_pages: (0..PAGE_SHARDS)
                .map(|_| Mutex::new(HashMap::default()))
                .collect(),
        }
    }

    // an export buffer out of the ZIP on first use (<x>.zip.buffers sits beside <x>.zip)
    fn extract(&self, index: u64) {
        static LOCK: Mutex<()> = Mutex::new(());
        let _one = LOCK.lock().unwrap();
        let name = format!("{index:06}");
        if self.bufdir.join(&name).exists() {
            return;
        }
        let dir = self.bufdir.to_string_lossy();
        let Some(zip) = dir.strip_suffix(".buffers") else {
            return;
        };
        let _ = fs::create_dir_all(&self.bufdir);
        let _ = std::process::Command::new("unzip")
            .arg("-qq")
            .arg("-o")
            .arg(zip)
            .arg(&name)
            .arg("-d")
            .arg(&self.bufdir)
            .status();
    }

    /// an export buffer as a stream: the extracted file, else straight out of the ZIP (nothing written to disk)
    pub fn reader(&self, index: u64) -> std::io::Result<Box<dyn Read>> {
        let name = format!("{index:06}");
        let file = self.bufdir.join(&name);
        if file.exists() {
            return Ok(Box::new(fs::File::open(file)?));
        }
        let dir = self.bufdir.to_string_lossy();
        let zip = dir.strip_suffix(".buffers").unwrap_or(&dir).to_string();
        let child = std::process::Command::new("unzip")
            .arg("-p")
            .arg(zip)
            .arg(&name)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .spawn()?;
        Ok(Box::new(child.stdout.unwrap()))
    }

    pub fn path(&self, index: u64) -> PathBuf {
        if !self.bufdir.join(format!("{index:06}")).exists() {
            self.extract(index);
        }
        self.bufdir.join(format!("{index:06}"))
    }

    // bytes of an export buffer, `len` from `offset` (empty when the export left it out)
    pub fn buffer_bytes(&self, index: u64, offset: u64, len: u64) -> Option<Vec<u8>> {
        let path = self.bufdir.join(format!("{index:06}"));
        if !path.exists() {
            self.extract(index);
        }
        let mut f = fs::File::open(&path).ok()?;
        let size = f.metadata().ok()?.len();
        if size == 0 && len > 0 {
            self.missing.lock().unwrap().insert(index);
            return None;
        }
        f.seek(SeekFrom::Start(offset)).ok()?;
        let mut out = vec![0u8; len.min(size.saturating_sub(offset)) as usize];
        f.read_exact(&mut out).ok()?;
        Some(out)
    }

    pub fn set_live(&self, live: Arc<dyn LivePages>) {
        *self.live.write().unwrap() = Some(live);
    }

    /// forget the live pages read so far (the memory behind them changed)
    pub fn live_reset(&self) {
        for s in &self.live_pages {
            s.lock().unwrap().clear();
        }
    }

    /// the memories behind the window's buffers and the other buffers
    pub fn buffer_memories(&self) -> BTreeSet<u64> {
        let mut out = BTreeSet::new();
        for b in self.frame.buffers.values() {
            out.extend(b.pages.iter().flatten().map(|p| p.0));
            out.extend(b.bind.map(|x| x.0));
        }
        out
    }

    /// whether `mem` has writes in [from, to)
    pub fn has_writes(&self, mem: u64, from: u64, to: u64) -> bool {
        self.mem_writes
            .get(&mem)
            .is_some_and(|l| l.iter().any(|w| w.0 >= from && w.0 < to))
    }

    /// the writes to `mem` made in [from, to) onto its bytes
    pub fn apply_writes(&self, mem: u64, bytes: &mut [u8], from: u64, to: u64) {
        self.apply(mem, 0, bytes, from, to, 0)
    }

    /// the memory and offset behind a GPU address (window or descriptor-bound buffer)
    pub fn locate(&self, addr: u64) -> Option<(u64, u64)> {
        let at = |id: u64, off: u64| -> Option<(u64, u64)> {
            let b = self.frame.buffers.get(&id)?;
            if let Some((m, mo)) = b.bind {
                return Some((m, mo + off));
            }
            let (m, mo) = b
                .pages
                .get((off / b.page_size) as usize)
                .copied()
                .flatten()?;
            Some((m, mo + off % b.page_size))
        };
        let k = self.windows.partition_point(|&(a, _)| a <= addr);
        if k > 0 {
            let (a, id) = self.windows[k - 1];
            if addr - a < self.frame.buffers[&id].size {
                return at(id, addr - a);
            }
        }
        let hit = self
            .bound
            .lock()
            .unwrap()
            .iter()
            .find(|&&(base, _, _, size)| addr >= base && addr - base < size)
            .copied();
        hit.and_then(|(base, buffer, offset, _)| at(buffer, offset + addr - base))
    }

    pub fn windows(&self) -> &[(u64, u64)] {
        &self.windows
    }

    fn page(&self, mem: u64, page: u64) -> Arc<(Vec<u8>, u64)> {
        if let Some(live) = self.live.read().unwrap().as_ref() {
            let shard =
                &self.live_pages[((mem.wrapping_mul(31) ^ page) % PAGE_SHARDS as u64) as usize];
            if let Some(p) = shard.lock().unwrap().get(&(mem, page)) {
                return p.clone();
            }
            let p = Arc::new((
                live.page(mem, page)
                    .unwrap_or_else(|| vec![0; PAGE as usize]),
                0,
            ));
            shard.lock().unwrap().insert((mem, page), p.clone());
            return p;
        }
        let now = self.time.get();
        let shard = &self.pages[((mem.wrapping_mul(31) ^ page) % PAGE_SHARDS as u64) as usize];
        let cached = shard.lock().unwrap().get(&(mem, page)).cloned();
        if let Some(p) = &cached
            && p.1 >= now
        {
            return p.clone();
        }
        // a page not loaded yet, or loaded as of an earlier time: the writes since then applied onto a copy
        let (mut bytes, from) = match cached {
            Some(p) => (p.0.clone(), p.1),
            None => {
                let mut bytes = vec![0u8; PAGE as usize];
                if let Some(Some((index, size))) = self.frame.memories.get(&mem).map(|m| m.snapshot)
                    && page * PAGE < size
                    && let Some(b) =
                        self.buffer_bytes(index, page * PAGE, PAGE.min(size - page * PAGE))
                {
                    bytes[..b.len()].copy_from_slice(&b);
                }
                (bytes, 0)
            }
        };
        self.apply(mem, page * PAGE, &mut bytes, from, now, 0);
        let p = Arc::new((bytes, now));
        shard.lock().unwrap().insert((mem, page), p.clone());
        p
    }

    // the writes to `mem` made in [from, to) onto `buf`, which holds the memory's bytes from `lo`
    fn apply(&self, mem: u64, lo: u64, buf: &mut [u8], from: u64, to: u64, depth: u32) {
        let Some(list) = self.mem_writes.get(&mem) else {
            return;
        };
        let hi = lo + buf.len() as u64;
        for (at, off, len, data) in list {
            if *at < from || *at >= to {
                continue;
            }
            let (s, e) = ((*off).max(lo), (off + len).min(hi));
            if s >= e {
                continue;
            }
            let dst = &mut buf[(s - lo) as usize..(e - lo) as usize];
            match data {
                MemData::Buffer(index, base) => {
                    if let Some(b) = self.buffer_bytes(*index, base + (s - off), e - s) {
                        dst[..b.len()].copy_from_slice(&b);
                    }
                }
                MemData::Fill(v) => {
                    for (k, c) in dst.chunks_mut(4).enumerate() {
                        let b = v.to_le_bytes();
                        let n = c.len();
                        let _ = k;
                        c.copy_from_slice(&b[..n]);
                    }
                }
                MemData::Copy(src, so) => {
                    if depth < 4 {
                        let b = self.buffer_bytes_at(*src, so + (s - off), e - s, *at, depth + 1);
                        dst.copy_from_slice(&b);
                    }
                }
            }
        }
    }

    // a buffer's bytes as they were at time `at`
    fn buffer_bytes_at(&self, buffer: u64, offset: u64, len: u64, at: u64, depth: u32) -> Vec<u8> {
        let mut out = vec![0u8; len as usize];
        for (m, mo, l, o) in buffer_pieces(self.frame, buffer, offset, len) {
            let mut b = vec![0u8; l as usize];
            if let Some(Some((index, size))) = self.frame.memories.get(&m).map(|x| x.snapshot)
                && mo < size
                && let Some(snap) = self.buffer_bytes(index, mo, l.min(size - mo))
            {
                b[..snap.len()].copy_from_slice(&snap);
            }
            self.apply(m, mo, &mut b, 0, at, depth);
            out[o as usize..(o + l) as usize].copy_from_slice(&b);
        }
        out
    }

    // a dword of a buffer at `offset`
    pub fn buffer_word(&self, buffer: u64, offset: u64) -> Option<u32> {
        let b = self.frame.buffers.get(&buffer)?;
        let (mem, moff) = if let Some((m, mo)) = b.bind {
            (m, mo + offset)
        } else {
            let (m, mo) = b
                .pages
                .get((offset / b.page_size) as usize)
                .copied()
                .flatten()?;
            (m, mo + offset % b.page_size)
        };
        let p = self.page(mem, moff / PAGE);
        let i = (moff % PAGE) as usize;
        Some(u32::from_le_bytes(p.0[i..i + 4].try_into().unwrap()))
    }

    // a dword at a GPU address: the window, else a descriptor-bound buffer
    pub fn word(&self, addr: u64) -> Option<u32> {
        let k = self.windows.partition_point(|&(a, _)| a <= addr);
        if k > 0 {
            let (a, id) = self.windows[k - 1];
            if addr - a < self.frame.buffers[&id].size {
                let w = self.buffer_word(id, addr - a);
                if w.is_none() {
                    *self
                        .unmapped
                        .lock()
                        .unwrap()
                        .entry(addr >> 16 << 16)
                        .or_default() += 1;
                }
                return w;
            }
        }
        let hit = self
            .bound
            .lock()
            .unwrap()
            .iter()
            .find(|&&(base, _, _, size)| addr >= base && addr - base < size)
            .copied();
        hit.and_then(|(base, buffer, offset, _)| self.buffer_word(buffer, offset + addr - base))
    }

    // a 64 KiB page at a GPU address (64 KiB aligned) as the capture has it, None where nothing backs it: one memory
    // page copied when the buffer's backing lines up with memory pages, else dword by dword
    pub fn page_bytes(&self, addr: u64) -> Option<Vec<u8>> {
        let k = self.windows.partition_point(|&(a, _)| a <= addr);
        if k > 0 {
            let (a, id) = self.windows[k - 1];
            let b = &self.frame.buffers[&id];
            let off = addr - a;
            if off < b.size {
                let backing = if let Some((m, mo)) = b.bind {
                    Some((m, mo + off))
                } else if b.page_size == PAGE {
                    b.pages.get((off / PAGE) as usize).copied().flatten()
                } else {
                    None
                };
                if let Some((m, mo)) = backing
                    && mo % PAGE == 0
                {
                    return Some(self.page(m, mo / PAGE).0.clone());
                }
            }
        }
        let words: Vec<Option<u32>> = (0..PAGE / 4).map(|i| self.word(addr + 4 * i)).collect();
        if words.iter().all(|w| w.is_none()) {
            return None;
        }
        Some(
            words
                .iter()
                .flat_map(|w| w.unwrap_or(0).to_le_bytes())
                .collect(),
        )
    }

    // the GPU address of console VA 0
    pub fn window_base(&self) -> u64 {
        self.windows.first().map(|w| w.0).unwrap_or(0)
    }

    // indirect dispatch arguments
    pub fn dwords(&self, buffer: u64, offset: u64, n: usize) -> Vec<u32> {
        (0..n)
            .map(|k| self.buffer_word(buffer, offset + 4 * k as u64).unwrap_or(0))
            .collect()
    }
}

// a buffer range as (memory, memory offset, length, offset into the range) pieces
fn buffer_pieces(frame: &Frame, buffer: u64, offset: u64, len: u64) -> Vec<(u64, u64, u64, u64)> {
    let Some(b) = frame.buffers.get(&buffer) else {
        return Vec::new();
    };
    if let Some((m, mo)) = b.bind {
        return vec![(m, mo + offset, len, 0)];
    }
    let mut out = Vec::new();
    let mut o = 0;
    while o < len && b.page_size > 0 {
        let a = offset + o;
        let step = (b.page_size - a % b.page_size).min(len - o);
        if let Some((m, mo)) = b.pages.get((a / b.page_size) as usize).copied().flatten() {
            out.push((m, mo + a % b.page_size, step, o));
        }
        o += step;
    }
    out
}
