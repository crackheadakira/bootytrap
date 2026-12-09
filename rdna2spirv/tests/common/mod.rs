use victory_shader::hash::HashMap;
use std::path::Path;
use std::process::Command;

use rdna2spirv::front::{self, Cs};

pub use rdna2spirv::interp::{Config, Module, Run};

/// The module of tests/fixtures/<name>.s, a compute program of `threads` x 1 x 1 with `user_sgprs`, checked by
/// spirv-val
pub fn translate(name: &str, threads: u32, wave64: bool, user_sgprs: u32) -> Vec<u32> {
    translate_with(name, threads, wave64, user_sgprs, false)
}

/// translate, with the TG_SIZE system SGPR after the user SGPRs and TGID_X when `tg_size`
pub fn translate_with(
    name: &str,
    threads: u32,
    wave64: bool,
    user_sgprs: u32,
    tg_size: bool,
) -> Vec<u32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(format!("{name}.s"));
    let text = std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let cs = Cs {
        user_sgprs,
        tgid: vec![0],
        tid: 0,
        size: [threads, 1, 1],
        tg_size,
        lds_bytes: 0,
    };
    let src = front::compute_of_text(name, &text, wave64, cs)
        .unwrap_or_else(|e| panic!("{name}: {}", e.0));
    let words = rdna2spirv::emit::translate(&src)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .words;
    validate(name, &words);
    if let Ok(dir) = std::env::var("RDNA2SPIRV_TEST_DUMP") {
        let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
        std::fs::write(Path::new(&dir).join(format!("{name}.spv")), bytes).unwrap();
    }
    words
}

/// spirv-val on a module (SPIRV-Tools on PATH, or SPIRV_VAL): a missing validator fails the test
pub fn validate(name: &str, words: &[u32]) {
    let dir = std::env::temp_dir().join(format!("rdna2spirv-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    // tests translating the same fixture run in parallel: one file each
    static NEXT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
    let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let file = dir.join(format!("{name}-{n}.spv"));
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
    std::fs::write(&file, bytes).unwrap();
    let exe = std::env::var("SPIRV_VAL").unwrap_or_else(|_| "spirv-val".into());
    let out = Command::new(&exe)
        .args(["--target-env", "vulkan1.3"])
        .arg(&file)
        .output()
        .unwrap_or_else(|e| panic!("{exe}: {e}"));
    let _ = std::fs::remove_file(&file);
    assert!(
        out.status.success(),
        "{name}: spirv-val\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// A buffer V# over `base` with `records` bytes (raw, stride 0, the DST_SEL/format word the GPU tests use)
pub fn v_sharp(base: u64, records: u32) -> [u32; 4] {
    [
        base as u32,
        (base >> 32) as u32 & 0xffff,
        records,
        0x3101_6FAC,
    ]
}

/// Runs the module over one workgroup; the memory afterwards
pub fn run(
    words: &[u32],
    threads: u32,
    subgroup: u32,
    push: &[u32],
    memory: HashMap<u64, u32>,
) -> HashMap<u64, u32> {
    let m = Module::parse(words).unwrap();
    let mut cfg = Config::new(threads, subgroup);
    cfg.push[..push.len()].copy_from_slice(push);
    cfg.memory = memory;
    let mut r = Run::new(&m, cfg);
    r.run().unwrap_or_else(|e| panic!("interpreter: {e}"));
    r.memory().clone()
}

/// `n` dwords at `base`, None where nothing was stored
pub fn words_at(mem: &HashMap<u64, u32>, base: u64, n: usize) -> Vec<Option<u32>> {
    (0..n)
        .map(|k| mem.get(&(base + 4 * k as u64)).copied())
        .collect()
}
