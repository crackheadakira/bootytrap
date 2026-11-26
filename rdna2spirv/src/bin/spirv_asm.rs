//! `spirv-asm <src.spvasm> -o <out.spv> [--target-env vulkan1.2]`: the assembler on its own, as
//! `tools/spirv_asm.py`'s command line.

use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut src = None;
    let mut out = None;
    let mut env = "vulkan1.2".to_string();
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--out" => {
                out = args.get(i + 1).cloned();
                i += 2;
            }
            "--target-env" => {
                env = args.get(i + 1).cloned().unwrap_or_default();
                i += 2;
            }
            a if src.is_none() && !a.starts_with('-') => {
                src = Some(a.to_string());
                i += 1;
            }
            a => {
                eprintln!("spirv-asm: unexpected argument {a}");
                return ExitCode::from(2);
            }
        }
    }
    let (Some(src), Some(out)) = (src, out) else {
        eprintln!("usage: spirv-asm <src.spvasm> -o <out.spv> [--target-env vulkan1.2]");
        return ExitCode::from(2);
    };
    let text = match std::fs::read(&src).map(String::from_utf8) {
        Ok(Ok(t)) => t,
        Ok(Err(_)) => {
            eprintln!("ERROR: {src}: not UTF-8");
            return ExitCode::FAILURE;
        }
        Err(e) => {
            eprintln!("ERROR: {e}");
            return ExitCode::FAILURE;
        }
    };
    match rdna2spirv::spirv::asm::assemble(&text, &env) {
        Ok(bytes) => match std::fs::write(&out, bytes) {
            Ok(()) => ExitCode::SUCCESS,
            Err(e) => {
                eprintln!("ERROR: {e}");
                ExitCode::FAILURE
            }
        },
        Err(e) => {
            eprintln!("ERROR: {e}");
            ExitCode::FAILURE
        }
    }
}
