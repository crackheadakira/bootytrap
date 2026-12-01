// rdc_frame: a RenderDoc capture's frame from its XML+ZIP export (renderdoccmd convert -c zip.xml, small buffers kept
// by RDOC_SD_BUFFER_MAX), without replaying it on the GPU.
//
//   rdc_frame events <capture.zip.xml> <shaders dir> <out.tsv>
//       the frame's commands in recorded order, pipelines named after the translated shaders their modules hash to
//   rdc_frame replay <capture.zip.xml> <chunk>[,<chunk>...] [--groups A-B] [--wave 32|64] [--trace ID,ID] [--max-steps N]
//       the dispatches recorded at those chunk indices run in the SPIR-V interpreter, in order, from the frame's state
//   rdc_frame peek <capture.zip.xml> <chunk> <console VA hex> [descriptors]
//       32-byte descriptors at that VA as of the chunk, each looked up in the descriptor hash table

mod draw;
mod events;
mod images;
mod model;
mod peek;
mod run;
mod store;
mod xml;

use std::path::PathBuf;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("events") => events::main(&args[1..]),
        Some("replay") if args.len() >= 4 => {
            let opt = |name: &str| args.iter().position(|a| a == name).and_then(|i| args.get(i + 1)).cloned();
            let list = |s: Option<String>| -> Vec<u64> {
                s.map(|v| v.split(',').filter_map(|x| x.trim_start_matches('%').parse().ok()).collect()).unwrap_or_default()
            };
            let groups = opt("--groups").and_then(|g| {
                let (a, b) = g.split_once('-').unwrap_or((&g, &g));
                Some((a.parse().ok()?, b.parse::<u32>().ok()? + 1))
            });
            let o = run::Options {
                dispatches: list(Some(args[3].clone())),
                groups,
                wave: opt("--wave").and_then(|v| v.parse().ok()).unwrap_or(64),
                trace: list(opt("--trace")).into_iter().map(|x| x as u32).collect(),
                max_steps: opt("--max-steps").and_then(|v| v.parse().ok()).unwrap_or(50_000_000),
            };
            if let Err(e) = run::replay(PathBuf::from(&args[2]), o) {
                eprintln!("rdc_frame replay: {e}");
                std::process::exit(1);
            }
        }
        Some("peek") if args.len() >= 5 => {
            let hex = |s: &str| u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap_or(0);
            let n = args.get(5).and_then(|v| v.parse().ok()).unwrap_or(16);
            if let Err(e) = peek::peek(PathBuf::from(&args[2]), args[3].parse().unwrap_or(0), hex(&args[4]), n) {
                eprintln!("rdc_frame peek: {e}");
                std::process::exit(1);
            }
        }
        _ => {
            eprintln!("usage: rdc_frame events <capture.zip.xml> <shaders dir> <out.tsv>");
            eprintln!("       rdc_frame replay <capture.zip.xml> <chunk>[,<chunk>...] [--groups A-B] [--wave 32|64] [--trace ID,ID]");
            std::process::exit(2);
        }
    }
}
