// rdc_frame: a RenderDoc capture's frame from its XML+ZIP export (renderdoccmd convert -c zip.xml, small buffers kept
// by RDOC_SD_BUFFER_MAX), without replaying it on the GPU.
//
//   rdc_frame events <capture.zip.xml> <shaders dir> <out.tsv>
//       the frame's commands in recorded order, pipelines named after the translated shaders their modules hash to
//   rdc_frame dump-list <capture.zip.xml> <list>: lines "<chunk> <GPU address hex> <dwords>", one load for all
//   rdc_frame replay <capture.zip.xml> <chunk>[,<chunk>...] [--groups A-B] [--wave 32|64] [--trace ID,ID] [--max-steps N]
//                    [--save STATE] [--load STATE]
//       the dispatches and draws recorded at those chunk indices run in the SPIR-V interpreter, in order, from the
//       frame's state, workgroups on RDC_THREADS threads (every core by default); --save writes the replayed memory
//       and images after the list, --load starts from such a file (chunks up to its last are skipped); --gpu (a build
//       with --features gpu) also runs each dispatch on the GPU from the same memory and compares what both wrote,
//       --gpu-carry goes on from the GPU's result; --oracle <shaders dir> runs the console's own program of each FSPX
//       dispatch on the GPU (tools/hw_oracle/hw_replay_drm, RDC_ORACLE_BIN, RDC_DRM_NODE) and compares
//   rdc_frame peek <capture.zip.xml> <chunk> <console VA hex> [descriptors]
//       32-byte descriptors at that VA as of the chunk, each looked up in the descriptor hash table
//   rdc_frame dump <capture.zip.xml> <chunk> <GPU address hex> [dwords]
//       memory at a GPU address as of the chunk (capture contents and CPU writes, no replayed GPU writes)

mod dispatch_oracle;
mod draw;
mod events;
#[cfg(feature = "gpu")]
mod gpu;
#[cfg(feature = "gpu")]
mod gpureplay;
mod images;
mod lanediff;
mod micro;
mod model;
mod peek;
mod run;
mod store;
mod synth;
mod xml;

use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("events") => events::main(&args[1..]),
        Some("replay") if args.len() >= 4 => {
            let opt = |name: &str| {
                args.iter()
                    .position(|a| a == name)
                    .and_then(|i| args.get(i + 1))
                    .cloned()
            };
            let list = |s: Option<String>| -> Vec<u64> {
                s.map(|v| {
                    v.split(',')
                        .filter_map(|x| x.trim_start_matches('%').parse().ok())
                        .collect()
                })
                .unwrap_or_default()
            };
            let groups = opt("--groups").and_then(|g| {
                let (a, b) = g.split_once('-').unwrap_or((&g, &g));
                Some((a.parse().ok()?, b.parse::<u32>().ok()? + 1))
            });
            let o = run::Options {
                dispatches: list(Some(args[3].clone())),
                sweep: false,
                sweep_through: None,
                groups,
                wave: opt("--wave").and_then(|v| v.parse().ok()).unwrap_or(64),
                trace: list(opt("--trace")).into_iter().map(|x| x as u32).collect(),
                max_steps: opt("--max-steps")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(50_000_000),
                load: opt("--load").map(PathBuf::from),
                save: opt("--save").map(PathBuf::from),
                gpu: args.iter().any(|a| a == "--gpu" || a == "--gpu-carry"),
                gpu_carry: args.iter().any(|a| a == "--gpu-carry"),
                oracle: opt("--oracle").map(PathBuf::from),
            };
            // --gpu-replay [--sample N]: the GPU runs the frame over a mirror of its memory, N interpreted groups check each dispatch
            #[cfg(feature = "gpu")]
            if args.iter().any(|a| a == "--gpu-replay") {
                let sample = opt("--sample").and_then(|v| v.parse().ok()).unwrap_or(16);
                if let Err(e) = gpureplay::replay_on_gpu(PathBuf::from(&args[2]), o, sample) {
                    eprintln!("rdc_frame replay: {e}");
                    std::process::exit(1);
                }
                return;
            }
            if let Err(e) = run::replay(PathBuf::from(&args[2]), o) {
                eprintln!("rdc_frame replay: {e}");
                std::process::exit(1);
            }
        }
        Some("sweep") if args.len() >= 3 => {
            let opt = |name: &str| {
                args.iter()
                    .position(|a| a == name)
                    .and_then(|i| args.get(i + 1))
                    .cloned()
            };
            let o = run::Options {
                dispatches: opt("--dispatches")
                    .map(|v| {
                        v.split(',')
                            .filter_map(|x| x.trim_start_matches('%').parse().ok())
                            .collect()
                    })
                    .unwrap_or_default(),
                sweep: true,
                sweep_through: opt("--through").and_then(|v| v.parse().ok()),
                groups: None,
                wave: opt("--wave").and_then(|v| v.parse().ok()).unwrap_or(64),
                trace: Vec::new(),
                max_steps: opt("--max-steps")
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(50_000_000),
                load: None,
                save: None,
                gpu: args.iter().any(|a| a == "--gpu" || a == "--gpu-carry"),
                gpu_carry: args.iter().any(|a| a == "--gpu-carry"),
                oracle: opt("--oracle").map(PathBuf::from),
            };
            if o.oracle.is_none() {
                eprintln!("rdc_frame sweep: --oracle <shaders dir> is required");
                std::process::exit(2);
            }
            if let Err(e) = run::replay(PathBuf::from(&args[2]), o) {
                eprintln!("rdc_frame sweep: {e}");
                std::process::exit(1);
            }
        }
        Some("peek") if args.len() >= 5 => {
            let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap_or(0);
            let n = args.get(5).and_then(|v| v.parse().ok()).unwrap_or(16);
            if let Err(e) = peek::peek(
                PathBuf::from(&args[2]),
                args[3].parse().unwrap_or(0),
                hex(&args[4]),
                n,
            ) {
                eprintln!("rdc_frame peek: {e}");
                std::process::exit(1);
            }
        }
        Some("dispatch-oracle") if args.len() >= 3 => {
            if let Err(e) = dispatch_oracle::dispatch_oracle(&args[1..]) {
                eprintln!("rdc_frame dispatch-oracle: {e}");
                std::process::exit(1);
            }
        }
        Some("synth") if args.len() >= 3 => {
            if let Err(e) = synth::synth(&args[1..]) {
                eprintln!("rdc_frame synth: {e}");
                std::process::exit(1);
            }
        }
        Some("lanediff") if args.len() >= 5 => {
            if let Err(e) = lanediff::lanediff(&args[1..]) {
                eprintln!("rdc_frame lanediff: {e}");
                std::process::exit(1);
            }
        }
        Some("micro") if args.len() >= 3 => {
            if let Err(e) = micro::micro(&args[1..]) {
                eprintln!("rdc_frame micro: {e}");
                std::process::exit(1);
            }
        }
        Some("image") if args.len() >= 6 => {
            let fmt = args.get(6).and_then(|v| v.parse().ok());
            if let Err(e) = peek::image(
                PathBuf::from(&args[2]),
                args[3].parse().unwrap_or(0),
                args[4].parse().unwrap_or(0),
                &args[5],
                fmt,
            ) {
                eprintln!("rdc_frame image: {e}");
                std::process::exit(1);
            }
        }
        Some("slots") if args.len() >= 5 => {
            let image = args.get(5).and_then(|v| v.parse().ok());
            if let Err(e) = peek::slots(
                PathBuf::from(&args[2]),
                args[3].parse().unwrap_or(0),
                args[4].parse().unwrap_or(0),
                image,
            ) {
                eprintln!("rdc_frame slots: {e}");
                std::process::exit(1);
            }
        }
        Some("indirect") if args.len() >= 5 => {
            if let Err(e) = peek::indirect(
                PathBuf::from(&args[2]),
                args[3].parse().unwrap_or(0),
                args[4].parse().unwrap_or(u64::MAX),
            ) {
                eprintln!("rdc_frame indirect: {e}");
                std::process::exit(1);
            }
        }
        Some("view") if args.len() >= 4 => {
            if let Err(e) = peek::view(PathBuf::from(&args[2]), args[3].parse().unwrap_or(0)) {
                eprintln!("rdc_frame view: {e}");
                std::process::exit(1);
            }
        }
        Some("modules") if args.len() >= 3 => {
            if let Err(e) = peek::modules(PathBuf::from(&args[2]), args.get(3).map(PathBuf::from)) {
                eprintln!("rdc_frame modules: {e}");
                std::process::exit(1);
            }
        }
        Some("writers") if args.len() >= 4 => {
            if let Err(e) = peek::writers(PathBuf::from(&args[2]), args[3].parse().unwrap_or(0)) {
                eprintln!("rdc_frame writers: {e}");
                std::process::exit(1);
            }
        }
        Some("images") if args.len() >= 3 => {
            let _ = peek::list_images(
                PathBuf::from(&args[2]),
                args.get(3).and_then(|v| v.parse().ok()).unwrap_or(1600),
            );
        }
        Some("aliases") if args.len() >= 4 => {
            if let Err(e) = peek::aliases(PathBuf::from(&args[2]), PathBuf::from(&args[3])) {
                eprintln!("rdc_frame aliases: {e}");
                std::process::exit(1);
            }
        }
        Some("nan-scan") if args.len() >= 3 => {
            if let Err(e) = peek::nan_scan(
                PathBuf::from(&args[2]),
                args.get(3).and_then(|v| v.parse().ok()).unwrap_or(0),
            ) {
                eprintln!("rdc_frame nan-scan: {e}");
                std::process::exit(1);
            }
        }
        Some("dump-list") if args.len() >= 4 => {
            if let Err(e) = peek::dump_list(PathBuf::from(&args[2]), PathBuf::from(&args[3])) {
                eprintln!("rdc_frame dump-list: {e}");
                std::process::exit(1);
            }
        }
        Some("dump") if args.len() >= 5 => {
            let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap_or(0);
            let n = args.get(5).and_then(|v| v.parse().ok()).unwrap_or(64);
            if let Err(e) = peek::dump(
                PathBuf::from(&args[2]),
                args[3].parse().unwrap_or(0),
                hex(&args[4]),
                n,
            ) {
                eprintln!("rdc_frame dump: {e}");
                std::process::exit(1);
            }
        }
        _ => {
            eprintln!("usage: rdc_frame events <capture.zip.xml> <shaders dir> <out.tsv>");
            eprintln!(
                "       rdc_frame replay <capture.zip.xml> <chunk>[,<chunk>...] [--groups A-B] [--wave 32|64] [--trace ID,ID]"
            );
            std::process::exit(2);
        }
    }
}
