// The frame's memory and images as a dispatch saw them: memory snapshots with the frame's writes up to that moment,
// paged in by GPU address (the sparse window and descriptor-bound buffers), and the images behind the bindless
// descriptor arrays, sampled, fetched and written by format.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::io::{Read, Seek, SeekFrom};
use std::path::PathBuf;


use crate::model::{Frame, WriteKind};

const PAGE: u64 = 65536;

pub struct Store {
    pub frame: &'static Frame,
    bufdir: PathBuf,
    pub time: Cell<u64>,
    pages: RefCell<HashMap<(u64, u64), (Vec<u8>, u64)>>,
    // memory-level writes per memory: (time, memory offset, bytes)
    mem_writes: HashMap<u64, Vec<(u64, u64, u64, MemData)>>,
    // the window's buffers: (address, buffer)
    windows: Vec<(u64, u64)>,
    // descriptor-bound buffers: (address, buffer, offset, size)
    pub bound: RefCell<Vec<(u64, u64, u64, u64)>>,
    pub missing: RefCell<BTreeSet<u64>>,
    pub unmapped: RefCell<BTreeMap<u64, u64>>,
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
        let mut mem_writes: HashMap<u64, Vec<(u64, u64, u64, MemData)>> = HashMap::new();
        for w in &frame.writes {
            let mut pieces: Vec<(u64, u64, u64, MemData)> = Vec::new(); // (memory, offset, len, data)
            match &w.kind {
                WriteKind::Memory { memory, offset, data, len } => {
                    pieces.push((*memory, *offset, *len, MemData::Buffer(*data, 0)))
                }
                WriteKind::Update { buffer, offset, data, len } => {
                    for (m, mo, l, o) in buffer_pieces(frame, *buffer, *offset, *len) {
                        pieces.push((m, mo, l, MemData::Buffer(*data, o)));
                    }
                }
                WriteKind::Fill { buffer, offset, size, value } => {
                    let Some(b) = frame.buffers.get(buffer) else { continue };
                    let size = if *size == u64::MAX { b.size.saturating_sub(*offset) } else { *size };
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
            time: Cell::new(0),
            pages: RefCell::new(HashMap::new()),
            mem_writes,
            windows,
            bound: RefCell::new(Vec::new()),
            missing: RefCell::new(BTreeSet::new()),
            unmapped: RefCell::new(BTreeMap::new()),
        }
    }

    pub fn path(&self, index: u64) -> PathBuf {
        self.bufdir.join(format!("{index:06}"))
    }

    // bytes of an export buffer, `len` from `offset` (empty when the export left it out)
    pub fn buffer_bytes(&self, index: u64, offset: u64, len: u64) -> Option<Vec<u8>> {
        let path = self.bufdir.join(format!("{index:06}"));
        let mut f = fs::File::open(&path).ok()?;
        let size = f.metadata().ok()?.len();
        if size == 0 && len > 0 {
            self.missing.borrow_mut().insert(index);
            return None;
        }
        f.seek(SeekFrom::Start(offset)).ok()?;
        let mut out = vec![0u8; len.min(size.saturating_sub(offset)) as usize];
        f.read_exact(&mut out).ok()?;
        Some(out)
    }

    fn page(&self, mem: u64, page: u64) -> std::cell::RefMut<'_, Vec<u8>> {
        let now = self.time.get();
        let mut pages = self.pages.borrow_mut();
        if !pages.contains_key(&(mem, page)) {
            let mut bytes = vec![0u8; PAGE as usize];
            if let Some(Some((index, size))) = self.frame.memories.get(&mem).map(|m| m.snapshot)
                && page * PAGE < size
                && let Some(b) = self.buffer_bytes(index, page * PAGE, PAGE.min(size - page * PAGE))
            {
                bytes[..b.len()].copy_from_slice(&b);
            }
            pages.insert((mem, page), (bytes, 0));
        }
        let entry = pages.get_mut(&(mem, page)).unwrap();
        if entry.1 < now {
            let from = entry.1;
            let mut bytes = std::mem::take(&mut entry.0);
            drop(pages);
            self.apply(mem, page * PAGE, &mut bytes, from, now, 0);
            pages = self.pages.borrow_mut();
            let entry = pages.get_mut(&(mem, page)).unwrap();
            entry.0 = bytes;
            entry.1 = now;
        }
        std::cell::RefMut::map(pages, |p| &mut p.get_mut(&(mem, page)).unwrap().0)
    }

    // the writes to `mem` made in [from, to) onto `buf`, which holds the memory's bytes from `lo`
    fn apply(&self, mem: u64, lo: u64, buf: &mut [u8], from: u64, to: u64, depth: u32) {
        let Some(list) = self.mem_writes.get(&mem) else { return };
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
    fn buffer_word(&self, buffer: u64, offset: u64) -> Option<u32> {
        let b = self.frame.buffers.get(&buffer)?;
        let (mem, moff) = if let Some((m, mo)) = b.bind {
            (m, mo + offset)
        } else {
            let (m, mo) = b.pages.get((offset / b.page_size) as usize).copied().flatten()?;
            (m, mo + offset % b.page_size)
        };
        let p = self.page(mem, moff / PAGE);
        let i = (moff % PAGE) as usize;
        Some(u32::from_le_bytes(p[i..i + 4].try_into().unwrap()))
    }

    // a dword at a GPU address: the window, else a descriptor-bound buffer
    pub fn word(&self, addr: u64) -> Option<u32> {
        let k = self.windows.partition_point(|&(a, _)| a <= addr);
        if k > 0 {
            let (a, id) = self.windows[k - 1];
            if addr - a < self.frame.buffers[&id].size {
                let w = self.buffer_word(id, addr - a);
                if w.is_none() {
                    *self.unmapped.borrow_mut().entry(addr >> 16 << 16).or_default() += 1;
                }
                return w;
            }
        }
        for &(base, buffer, offset, size) in self.bound.borrow().iter() {
            if addr >= base && addr - base < size {
                return self.buffer_word(buffer, offset + addr - base);
            }
        }
        None
    }

    // the GPU address of console VA 0
    pub fn window_base(&self) -> u64 {
        self.windows.first().map(|w| w.0).unwrap_or(0)
    }

    // indirect dispatch arguments
    pub fn dwords(&self, buffer: u64, offset: u64, n: usize) -> Vec<u32> {
        (0..n).map(|k| self.buffer_word(buffer, offset + 4 * k as u64).unwrap_or(0)).collect()
    }
}

// a buffer range as (memory, memory offset, length, offset into the range) pieces
fn buffer_pieces(frame: &Frame, buffer: u64, offset: u64, len: u64) -> Vec<(u64, u64, u64, u64)> {
    let Some(b) = frame.buffers.get(&buffer) else { return Vec::new() };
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
