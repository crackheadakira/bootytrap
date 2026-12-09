// rdc_frame events: the frame of a RenderDoc capture exported as XML+ZIP (renderdoccmd convert -c zip.xml, with small
// buffers kept by RDOC_SD_BUFFER_MAX), as one event list in recorded order with each pipeline named after the
// translated shaders its modules hash to.
//
// rdc_frame events <capture.zip.xml> <shaders dir> <out.tsv>
// Buffers come from the .zip next to the XML, extracted on demand into <capture>.buffers/.

use victory_shader::hash::{HashMap, HashSet};
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};

use crate::xml::{chunks, extract, sha};

// sha256 of every translated module -> its shader name
fn shader_names(shaders: &Path) -> HashMap<String, String> {
    let spirv = shaders.join("spirv");
    let mut fspx_names = HashMap::default();
    if let Ok(f) = fs::File::open(spirv.join("fspx/names.tsv")) {
        for line in BufReader::new(f).lines().map_while(Result::ok) {
            if let Some((payload, names)) = line.split_once('\t') {
                fspx_names.insert(payload.to_string(), names.to_string());
            }
        }
    }
    let mut out = HashMap::default();
    let mut add = |dir: &Path, fspx: bool| {
        let Ok(rd) = fs::read_dir(dir) else { return };
        for e in rd.flatten() {
            let p = e.path();
            if p.extension().and_then(|x| x.to_str()) != Some("spv") {
                continue;
            }
            let stem = p.file_stem().unwrap().to_string_lossy().to_string();
            let name = if fspx {
                format!(
                    "fspx/{} {}",
                    &stem[..8.min(stem.len())],
                    fspx_names.get(&stem).cloned().unwrap_or_default()
                )
            } else {
                stem
            };
            if let Ok(bytes) = fs::read(&p) {
                out.insert(sha(&bytes), name);
            }
        }
    };
    add(&spirv, false);
    add(&spirv.join("fspx"), true);
    add(&spirv.join("bvh"), false);
    out
}

pub fn main(args: &[String]) {
    if args.len() != 4 {
        eprintln!("usage: rdc_frame <capture.zip.xml> <shaders dir> <out.tsv>");
        std::process::exit(2);
    }
    let xml = PathBuf::from(&args[1]);
    let zip = xml.with_extension("");
    let bufdir = PathBuf::from(format!("{}.buffers", zip.display()));
    let names = shader_names(Path::new(&args[2]));
    eprintln!(
        "rdc_frame events: {} translated modules hashed",
        names.len()
    );

    // pass 1: modules and pipelines
    let mut module_buf: HashMap<String, u64> = HashMap::default();
    let mut pipe_modules: HashMap<String, Vec<String>> = HashMap::default();
    let mut pipe_libs: HashMap<String, Vec<String>> = HashMap::default();
    chunks(&xml, |c| match c.name.as_str() {
        "vkCreateShaderModule" => {
            if let (Some(id), Some(b)) = (c.get("ShaderModule"), c.get("CreateInfo/pCode")) {
                module_buf.insert(id.to_string(), b.parse().unwrap_or(0));
            }
        }
        "vkCreateComputePipelines" | "vkCreateGraphicsPipelines" => {
            if let Some(p) = c.get("Pipeline") {
                pipe_modules.insert(
                    p.to_string(),
                    c.all("/module").map(str::to_string).collect(),
                );
                let libs: Vec<String> = c
                    .fields
                    .iter()
                    .filter(|(path, v)| path.contains("pLibraries") && !v.is_empty())
                    .map(|(_, v)| v.clone())
                    .collect();
                if !libs.is_empty() {
                    pipe_libs.insert(p.to_string(), libs);
                }
            }
        }
        _ => {}
    });
    let mut wanted: Vec<u64> = module_buf
        .values()
        .copied()
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    wanted.sort();
    extract(&zip, &bufdir, &wanted);
    let mut module_name: HashMap<String, String> = HashMap::default();
    let mut unmatched = 0;
    for (id, b) in &module_buf {
        let name = match fs::read(bufdir.join(format!("{b:06}"))) {
            Ok(bytes) => names.get(&sha(&bytes)).cloned().unwrap_or_else(|| {
                unmatched += 1;
                format!("module{id}")
            }),
            Err(_) => format!("module{id}?"),
        };
        module_name.insert(id.clone(), name);
    }
    eprintln!(
        "rdc_frame events: {} modules, {} not matched to a translated shader",
        module_buf.len(),
        unmatched
    );
    // a linked graphics pipeline's shaders are in its libraries
    fn modules_of(
        p: &str,
        own: &HashMap<String, Vec<String>>,
        libs: &HashMap<String, Vec<String>>,
        depth: u32,
    ) -> Vec<String> {
        let mut ms = own.get(p).cloned().unwrap_or_default();
        if depth < 4 {
            for l in libs.get(p).into_iter().flatten() {
                ms.extend(modules_of(l, own, libs, depth + 1));
            }
        }
        ms
    }
    let pipe_name = |p: &str| -> String {
        let ms = modules_of(p, &pipe_modules, &pipe_libs, 0);
        if ms.is_empty() {
            return format!("pipeline{p}");
        }
        ms.iter()
            .map(|m| {
                module_name
                    .get(m)
                    .cloned()
                    .unwrap_or_else(|| format!("module{m}"))
            })
            .collect::<Vec<_>>()
            .join(" + ")
    };

    // pass 2: the frame's commands in recorded order
    let mut out = std::io::BufWriter::new(fs::File::create(&args[3]).expect("out"));
    let mut bound: HashMap<String, String> = HashMap::default(); // command buffer -> pipeline
    let mut events = 0u64;
    chunks(&xml, |c| {
        let cb = c.get("commandBuffer").unwrap_or("").to_string();
        let line = match c.name.as_str() {
            "vkCmdBindPipeline" => {
                if let Some(p) = c.get("pipeline") {
                    bound.insert(cb.clone(), p.to_string());
                }
                None
            }
            "vkCmdDispatch" => Some(format!(
                "dispatch\t{}x{}x{}",
                c.get("x").unwrap_or("?"),
                c.get("y").unwrap_or("?"),
                c.get("z").unwrap_or("?")
            )),
            "vkCmdDispatchIndirect" => Some(format!(
                "dispatch_indirect\tbuf {} +{}",
                c.get("buffer").unwrap_or("?"),
                c.get("offset").unwrap_or("?")
            )),
            n if n.starts_with("vkCmdDraw") => Some(format!("{}\t", n.trim_start_matches("vkCmd"))),
            "vkCmdCopyBuffer"
            | "vkCmdCopyBufferToImage"
            | "vkCmdCopyImageToBuffer"
            | "vkCmdCopyImage"
            | "vkCmdFillBuffer"
            | "vkCmdUpdateBuffer"
            | "vkCmdClearColorImage"
            | "vkCmdBlitImage" => {
                let src = c.get("srcBuffer").or(c.get("srcImage")).unwrap_or("");
                let dst = c
                    .get("dstBuffer")
                    .or(c.get("dstImage"))
                    .or(c.get("image"))
                    .unwrap_or("");
                Some(format!(
                    "{}\t{} -> {}",
                    c.name.trim_start_matches("vkCmd"),
                    src,
                    dst
                ))
            }
            "vkCmdWriteBufferMarkerAMD" => {
                Some(format!("marker\t{}", c.get("marker").unwrap_or("?")))
            }
            "vkQueueSubmit" | "vkQueueSubmit2" | "vkQueueBindSparse" => {
                Some(format!("{}\t", c.name))
            }
            "vkBeginCommandBuffer" => Some("begin\t".to_string()),
            _ => None,
        };
        if let Some(l) = line {
            let pipe = if l.starts_with("dispatch") || l.starts_with("Draw") {
                bound
                    .get(&cb)
                    .map(|p| format!("{p}\t{}", pipe_name(p)))
                    .unwrap_or_else(|| "?\t?".to_string())
            } else {
                "\t".to_string()
            };
            writeln!(out, "{}\t{}\t{}\t{}", c.index, cb, l, pipe).unwrap();
            events += 1;
        }
    });
    eprintln!("rdc_frame events: {events} events written");
}
