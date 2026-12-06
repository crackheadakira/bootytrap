// rdc_frame micro: a hand-written program checked three ways on zeroed memory: the console code on the GPU
// (tools/hw_oracle/hw_replay_drm), its translation in the interpreter, and with --features gpu the translation on the
// GPU. The program lives in a shaders tree as the game's do (fspx/disasm/<name>.s, fspx/fspx/<name>.code and .json,
// fspx/index.json; translated into spirv/fspx/<name>.spv by rdna2spirv2), its user SGPRs given in hex.
//
//   rdc_frame micro <tree> <name> --sgprs HEX,HEX,.. [--groups X] [--page VA] [--dwords N]

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::Arc;

use rdna2spirv::interp::{Config, Module, Run, SharedMemory};

const PAGE: u64 = 65536;
const HEAP: u64 = 0xffff_ffed_0440_0000;

pub fn micro(args: &[String]) -> Result<(), String> {
    let tree = Path::new(args.get(1).ok_or("no tree")?);
    let name = args.get(2).ok_or("no name")?;
    let opt = |k: &str| {
        args.iter()
            .position(|a| a == k)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let hex = |s: &str| {
        u64::from_str_radix(s.trim_start_matches("0x"), 16).map_err(|e| format!("{s}: {e}"))
    };
    let sgprs: Vec<u32> = opt("--sgprs")
        .unwrap_or_default()
        .split(',')
        .filter(|s| !s.is_empty())
        .map(|s| hex(s).map(|v| v as u32))
        .collect::<Result<_, _>>()?;
    let groups: u32 = opt("--groups").and_then(|v| v.parse().ok()).unwrap_or(1);
    let page_va = hex(&opt("--page").unwrap_or("10000000".into()))?;
    let dwords: usize = opt("--dwords").and_then(|v| v.parse().ok()).unwrap_or(256);

    let spv = std::fs::read(tree.join(format!("spirv/fspx/{name}.spv")))
        .map_err(|e| format!("{name}.spv: {e}"))?;
    let words: Vec<u32> = spv
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let module = Module::parse(&words)?;
    let size = crate::run::local_size(&words).ok_or("no LocalSize")?;
    let meta: serde_json::Value = serde_json::from_slice(
        &std::fs::read(tree.join(format!("fspx/fspx/{name}.json")))
            .map_err(|e| format!("{name}.json: {e}"))?,
    )
    .map_err(|e| e.to_string())?;
    let wave = if meta["wave32"].as_bool().unwrap_or(false) {
        32
    } else {
        64
    };
    let mut push = vec![0u32; 64];
    push[..sgprs.len().min(32)].copy_from_slice(&sgprs[..sgprs.len().min(32)]);
    push[32] = HEAP as u32;
    push[33] = (HEAP >> 32) as u32;

    // the interpreter
    let mem = Arc::new(SharedMemory::default());
    let threads = size[0] * size[1] * size[2];
    let mut errors = Vec::new();
    let mut touched = std::collections::BTreeSet::new();
    for g in 0..groups {
        let mut cfg = Config::new(threads, wave);
        cfg.group = size;
        cfg.workgroup_id = [g, 0, 0];
        cfg.num_workgroups = [groups, 1, 1];
        cfg.unmapped_zero = true;
        cfg.push[..40].copy_from_slice(&push[..40]);
        cfg.shared_memory = Some(mem.clone());
        cfg.log_reads = true;
        let mut run = Run::new(&module, cfg);
        if let Err(e) = run.run() {
            errors.push(e);
        }
        touched.extend(run.reads.borrow().keys().copied());
        touched.extend(run.writes.borrow().iter().copied());
    }
    // the gate: nothing goes to the GPU when the program touched memory outside the one page the jobs map
    let (lo, hi) = (HEAP + page_va, HEAP + page_va + PAGE);
    if let Some(&a) = touched.iter().find(|&&a| a < lo || a >= hi) {
        return Err(format!(
            "the program touches console VA {:#x}, outside --page {page_va:#x}: not submitted to the GPU",
            a.wrapping_sub(HEAP)
        ));
    }
    if !errors.is_empty() {
        return Err(format!(
            "interpreter error, not submitted to the GPU: {}",
            errors[0]
        ));
    }
    let interp: Vec<u32> = (0..dwords as u64)
        .map(|k| mem.get(HEAP + page_va + 4 * k).unwrap_or(0))
        .collect();

    // the console code (RDC_NO_ORACLE=1: not run, the interpreter's result stands in)
    let console: Vec<u32> = if std::env::var("RDC_NO_ORACLE").is_ok_and(|v| v == "1") {
        interp.clone()
    } else {
        (|| -> Result<Vec<u32>, String> {
            // the console code
            let code = std::fs::read(tree.join(format!("fspx/fspx/{name}.code")))
                .map_err(|e| e.to_string())?;
            let dir = std::env::temp_dir().join(format!("rdc_micro_{}", std::process::id()));
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let t = meta["threads"].as_array().cloned().unwrap_or_default();
            let mut job = format!(
                "rsrc1 {:x}\nrsrc2 {:x}\nthreads {} {} {}\ngroups {groups} 1 1\nwave {wave}\nsgprs",
                meta["rsrc1"].as_u64().unwrap_or(0),
                meta["rsrc2"].as_u64().unwrap_or(0),
                t.first().and_then(|x| x.as_u64()).unwrap_or(1),
                t.get(1).and_then(|x| x.as_u64()).unwrap_or(1),
                t.get(2).and_then(|x| x.as_u64()).unwrap_or(1)
            );
            for s in &sgprs {
                job += &format!(" {s:x}");
            }
            job += &format!("\npage {page_va:x}\n");
            std::fs::write(dir.join("job.txt"), job).map_err(|e| e.to_string())?;
            std::fs::write(dir.join("pages.bin"), vec![0u8; PAGE as usize])
                .map_err(|e| e.to_string())?;
            std::fs::write(dir.join("code.bin"), &code).map_err(|e| e.to_string())?;
            let launcher =
                std::env::var("RDC_ORACLE_BIN").unwrap_or_else(|_| "hw_replay_drm".into());
            let node =
                std::env::var("RDC_DRM_NODE").unwrap_or_else(|_| "/dev/dri/renderD128".into());
            let out = std::process::Command::new(&launcher)
                .arg(&dir)
                .arg(&node)
                .output()
                .map_err(|e| format!("{launcher}: {e}"))?;
            if !out.status.success() {
                return Err(format!(
                    "{launcher}: {}",
                    String::from_utf8_lossy(&out.stderr).trim()
                ));
            }
            let bytes = std::fs::read(dir.join("pages_out.bin")).map_err(|e| e.to_string())?;
            let _ = std::fs::remove_dir_all(&dir);
            Ok((0..dwords)
                .map(|k| u32::from_le_bytes(bytes[4 * k..4 * k + 4].try_into().unwrap()))
                .collect())
        })()?
    };

    // the translation on the GPU
    #[cfg(not(feature = "gpu"))]
    let gpu: Option<Vec<u32>> = None;
    #[cfg(feature = "gpu")]
    let gpu: Option<Vec<u32>> = {
        let dev = crate::gpu::Gpu::new()?;
        let mut pages = BTreeMap::new();
        pages.insert(HEAP + page_va, vec![0u8; PAGE as usize]);
        let (r, _) = dev.dispatch(
            &words,
            &push,
            wave,
            [groups, 1, 1],
            HEAP,
            false,
            &pages,
            None,
        )?;
        let b = &r[&(HEAP + page_va)];
        Some(
            (0..dwords)
                .map(|k| u32::from_le_bytes(b[4 * k..4 * k + 4].try_into().unwrap()))
                .collect(),
        )
    };
    let _ = BTreeMap::<u8, u8>::new();

    if !errors.is_empty() {
        println!("interpreter errors: {}", errors[0]);
    }
    let mut differ = 0;
    println!("dword: console | interpreter | translated on the GPU");
    for k in 0..dwords {
        let g = gpu.as_ref().map(|v| v[k]);
        let bad = console[k] != interp[k] || g.is_some_and(|g| g != console[k]);
        differ += bad as usize;
        if bad || std::env::var("RDC_MICRO_ALL").is_ok() {
            println!(
                "  {:4}: {:08x} | {:08x} | {}{}",
                k,
                console[k],
                interp[k],
                g.map(|g| format!("{g:08x}")).unwrap_or("-".into()),
                if bad { "  <-" } else { "" }
            );
        }
    }
    println!("{differ} of {dwords} dwords differ from the console");
    Ok(())
}
