//! What each step needs on this machine, checked before it starts: a list of checks, each naming the step that needs
//! it and how to fix it when it fails. Cheap enough to run again after installing something.

use crate::radv;
use std::{
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The native runtime (runtime/build/linux).
    Runtime,
    /// The Windows runtime run under Wine (runtime/build/windows).
    WineRuntime,
    Shaders,
    /// Preparing the patched RADV.
    Driver,
    Play,
}

impl Step {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Runtime => "runtime",
            Self::WineRuntime => "Wine runtime",
            Self::Shaders => "shaders",
            Self::Driver => "driver",
            Self::Play => "play",
        }
    }
}

#[derive(Debug, Clone)]
pub struct Check {
    pub step: Step,
    pub name: String,
    pub ok: bool,
    /// What was found (a version line), or why it failed.
    pub detail: String,
    /// How to fix a failure.
    pub fix: String,
    /// A missing optional tool limits a feature but does not stop the step.
    pub optional: bool,
}

fn first_line(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).lines().find(|l| !l.trim().is_empty()).unwrap_or("").trim().to_string()
}

// A program that runs with `args`: its first output line
fn program(name: &str, args: &[&str]) -> Result<String, String> {
    match Command::new(name).args(args).stdin(Stdio::null()).output() {
        Ok(out) if out.status.success() => Ok(first_line(if out.stdout.is_empty() { &out.stderr } else { &out.stdout })),
        Ok(out) => Err(first_line(&out.stderr)),
        Err(_) => Err("not found".into()),
    }
}

fn tool(step: Step, name: &str, args: &[&str], fix: &str) -> Check {
    let found = program(name, args);
    Check {
        step,
        name: name.into(),
        ok: found.is_ok(),
        detail: found.unwrap_or_else(|e| e),
        fix: fix.into(),
        optional: false,
    }
}

fn pkg(step: Step, module: &str, fix: &str) -> Check {
    let found = program("pkg-config", &["--modversion", module]);
    Check {
        step,
        name: format!("{module} (pkg-config)"),
        ok: found.is_ok(),
        detail: found.map(|v| format!("version {v}")).unwrap_or_else(|_| "not found".into()),
        fix: fix.into(),
        optional: false,
    }
}

fn file(step: Step, name: &str, path: &Path, fix: &str) -> Check {
    Check {
        step,
        name: name.into(),
        ok: path.exists(),
        detail: path.display().to_string(),
        fix: fix.into(),
        optional: false,
    }
}

fn python_module(step: Step, module: &str, fix: &str) -> Check {
    let found = program("python3", &["-c", &format!("import {module}")]);
    Check {
        step,
        name: format!("python3 {module}"),
        ok: found.is_ok(),
        detail: if found.is_ok() { "importable".into() } else { "not importable".into() },
        fix: fix.into(),
        optional: false,
    }
}

/// The disassembler must know the AMDGPU target: a build without it lists no amdgcn.
fn llvm_mc(step: Step) -> Check {
    let found = Command::new("llvm-mc").arg("--version").output();
    let (ok, detail) = match found {
        Ok(out) => {
            let text = String::from_utf8_lossy(&out.stdout);
            let amd = text.lines().any(|l| l.trim_start().starts_with("amdgcn"));
            (amd, if amd { first_line(&out.stdout) } else { "no AMDGPU target in this llvm-mc".into() })
        }
        Err(_) => (false, "not found".into()),
    };
    Check {
        step,
        name: "llvm-mc (AMDGPU)".into(),
        ok,
        detail,
        fix: "install LLVM with the AMDGPU target (the distribution's llvm package has it)".into(),
        optional: false,
    }
}

/// The checks for these steps, in order. `work` names the work folder (the driver and launch checks look there).
pub fn checks(steps: &[Step], work: Option<&Path>) -> Vec<Check> {
    let mut out = Vec::new();
    for &step in steps {
        match step {
            Step::Runtime => {
                out.push(tool(step, "cmake", &["--version"], "install cmake"));
                out.push(tool(step, "ninja", &["--version"], "install ninja"));
                out.push(tool(step, "clang", &["--version"], "install clang"));
                out.push(tool(step, "clang++", &["--version"], "install clang"));
                out.push(tool(step, "cargo", &["--version"], "install Rust (rustup)"));
                out.push(tool(step, "python3", &["--version"], "install python3"));
                out.push(tool(step, "widl", &["-V"], "install Wine's development tools (widl)"));
                out.push(file(
                    step,
                    "Wine's dxgi1_6.idl",
                    Path::new("/usr/include/wine/windows/dxgi1_6.idl"),
                    "install Wine's development headers",
                ));
                out.push(pkg(step, "vulkan", "install the Vulkan headers and loader (vulkan-headers, vulkan-icd-loader)"));
                out.push(pkg(step, "zlib", "install zlib's development files"));
            }
            Step::WineRuntime => {
                out.push(tool(step, "cmake", &["--version"], "install cmake"));
                out.push(tool(step, "ninja", &["--version"], "install ninja"));
                out.push(tool(step, "clang-cl", &["--version"], "install clang (it provides clang-cl)"));
                out.push(tool(step, "widl", &["-V"], "install Wine's development tools (widl)"));
                let sdk = std::env::var_os("XWIN_DIR").map(PathBuf::from).or_else(|| {
                    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share/xwin-sdk"))
                });
                out.push(file(
                    step,
                    "xwin SDK",
                    &sdk.unwrap_or_default().join("VC/Tools/MSVC"),
                    "splat the SDK with xwin (runtime/cmake/clang-cl-xwin.cmake) or set XWIN_DIR",
                ));
            }
            Step::Shaders => {
                out.push(llvm_mc(step));
                let mut val = tool(step, "spirv-val", &["--version"], "install spirv-tools");
                val.optional = true;
                val.detail += " (validation of the translated modules only)";
                out.push(val);
            }
            Step::Driver => {
                for (name, args, fix) in [
                    ("meson", &["--version"][..], "install meson"),
                    ("ninja", &["--version"], "install ninja"),
                    ("pkg-config", &["--version"], "install pkg-config"),
                    ("curl", &["--version"], "install curl"),
                    ("tar", &["--version"], "install tar"),
                    ("patch", &["--version"], "install patch"),
                    ("glslangValidator", &["--version"], "install glslang"),
                    ("bison", &["--version"], "install bison"),
                    ("flex", &["--version"], "install flex"),
                    ("wayland-scanner", &["--version"], "install wayland's development files"),
                ] {
                    out.push(tool(step, name, args, fix));
                }
                for module in ["mako", "yaml", "packaging"] {
                    out.push(python_module(step, module, &format!("install python3's {module} package")));
                }
                // -Dplatforms=x11,wayland and RADV's own needs
                for module in [
                    "libdrm",
                    "libdrm_amdgpu",
                    "wayland-client",
                    "wayland-protocols",
                    "x11",
                    "xcb",
                    "xcb-dri3",
                    "xcb-present",
                    "xshmfence",
                    "xrandr",
                    "zlib",
                    "libzstd",
                ] {
                    out.push(pkg(step, module, &format!("install the development files that provide {module}.pc")));
                }
            }
            Step::Play => {
                let mut vk = tool(step, "vulkaninfo", &["--help"], "install vulkan-tools");
                vk.optional = true;
                vk.detail = format!("{} (checks that the patched driver loads)", if vk.ok { "found" } else { "not found" });
                out.push(vk);
                if let Some(work) = work {
                    out.push(file(
                        step,
                        "patched RADV",
                        &radv::install_dir(work).join("share/vulkan/icd.d"),
                        "prepare it: launcher driver --prepare",
                    ));
                    let mut drm = file(
                        step,
                        "patched libdrm (userptr)",
                        &work.join("libdrm-userptr"),
                        "build the userptr libdrm into <work>/libdrm-userptr",
                    );
                    drm.optional = true;
                    out.push(drm);
                }
            }
        }
    }
    out
}
