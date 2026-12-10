//! The native Linux process host. larp-loader maps the title's executable and the DLLs it ships, owns the TEB, TLS,
//! thread start and signal-to-exception dispatch, and runs the entry point. Imports are bound through Bootytrap's shim
//! registry first (a callback into the C++ runtime), then larp-win32-linux, then the title's own DLLs; anything left
//! gets larp's reporting stub. The C++ side drives it through the C functions below (core/main_native.cpp).

use std::{
    ffi::{CStr, CString, c_char, c_void},
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use larp_loader::{
    BindReport, ImportResolver, LoadedImage, Provenance, Resolution, UnimplementedPolicy, WithTitleDlls,
};
use larp_pe::ImportSymbol;

/// The C++ shim registry: the address serving `dll!name` ("#N" for an ordinal), or null.
pub type ShimFind = unsafe extern "C" fn(dll: *const c_char, name: *const c_char) -> *const c_void;

struct Host {
    exe_name: String,
    image: Arc<LoadedImage>,
    dlls: Vec<(String, LoadedImage)>,
}

static HOST: Mutex<Option<Host>> = Mutex::new(None);
static SHIMS: Mutex<Option<ShimFind>> = Mutex::new(None);

struct Resolver;

impl ImportResolver for Resolver {
    fn resolve(&self, dll: &str, symbol: &ImportSymbol) -> Resolution {
        if let Some(find) = *SHIMS.lock().unwrap() {
            let name = match symbol {
                ImportSymbol::Name { name, .. } => name.clone(),
                ImportSymbol::Ordinal(n) => format!("#{n}"),
            };
            let (Ok(dll_c), Ok(name_c)) = (CString::new(dll.to_ascii_lowercase()), CString::new(name)) else {
                return Resolution::Missing;
            };
            let address = unsafe { find(dll_c.as_ptr(), name_c.as_ptr()) };
            if !address.is_null() {
                return Resolution::Found { address: address as usize, provenance: Provenance::Hle };
            }
        }
        match larp_win32_linux::resolve(dll, symbol) {
            Some(address) => Resolution::Found { address, provenance: Provenance::Host },
            None => Resolution::Missing,
        }
    }
}

/// DLLs larp-win32-linux serves as a whole: never mapped from the game folder, even when the game ships a copy (it
/// does: msvcp140.dll and vcruntime140*.dll, whose own UCRT imports larp has no use for). vesuvite's host allow list
/// (larp-hle `HostPolicy::default`, efb6587), lower-case, a trailing `*` matching a prefix.
const LARP_SERVES: &[&str] = &[
    "api-ms-win-core-*",
    "api-ms-win-eventing-*",
    "api-ms-win-security-*",
    "api-ms-win-crt-*",
    "kernel32.dll",
    "kernelbase.dll",
    "ntdll.dll",
    "ucrtbase.dll",
    "vcruntime140*",
    "msvcp140*",
    "ws2_32.dll",
    "bcrypt.dll",
    "crypt32.dll",
    "ncrypt.dll",
    "winhttp.dll",
    "sspicli.dll",
    "cabinet.dll",
    "avrt.dll",
    "ext-ms-win-rtcore-ntuser-*",
    "api-ms-win-shcore-*",
    "msvcp_win.dll",
    "ole32.dll",
    "advapi32.dll",
    "iphlpapi.dll",
    "dbghelp.dll",
    "xaudio2_9.dll",
    "mfplat.dll",
    "mfreadwrite.dll",
];

fn larp_serves(dll: &str) -> bool {
    let dll = dll.to_ascii_lowercase();
    LARP_SERVES.iter().any(|pattern| match pattern.strip_suffix('*') {
        Some(prefix) => dll.starts_with(prefix),
        None => dll == *pattern,
    })
}

fn path_arg(p: *const c_char) -> Option<PathBuf> {
    if p.is_null() {
        return None;
    }
    Some(PathBuf::from(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned()))
}

fn load(exe: &Path, game_dir: &Path, cache_dir: &Path) -> anyhow::Result<u64> {
    let bytes = std::fs::read(exe)?;
    let prepared = larp_loader::prepare(&bytes)?;
    drop(bytes);
    std::fs::create_dir_all(cache_dir)?;
    let image = larp_loader::load(&prepared, cache_dir)?;
    println!("[host] {} mapped at {:#x} (preferred {:#x})", exe.display(), image.base(), image.info().image_base);
    let dlls = larp_loader::load_title_dlls(image.info(), game_dir, cache_dir, &|dll| !larp_serves(dll))?;
    for (name, dll) in &dlls {
        println!("[host] title dll {name} at {:#x}", dll.base());
    }
    let base = image.base() as u64;
    let exe_name = exe.file_name().unwrap_or_default().to_string_lossy().into_owned();
    *HOST.lock().unwrap() = Some(Host { exe_name, image: Arc::new(image), dlls });
    Ok(base)
}

/// larp-win32-linux's implementation of `dll!name` (the address its exports table gives), or null: what the native
/// os/ backends call (runtime/os/native/larp.h), the same functions the title's own imports of them bind to.
#[unsafe(no_mangle)]
pub extern "C" fn bt_host_win32(dll: *const c_char, name: *const c_char) -> *const c_void {
    if dll.is_null() || name.is_null() {
        return std::ptr::null();
    }
    let dll = unsafe { CStr::from_ptr(dll) }.to_string_lossy();
    let name = unsafe { CStr::from_ptr(name) }.to_string_lossy().into_owned();
    match larp_win32_linux::resolve(&dll, &ImportSymbol::Name { hint: 0, name }) {
        Some(address) => address as *const c_void,
        None => std::ptr::null(),
    }
}

/// larp-loader's signal-to-exception dispatch, for this thread and the process (spawning the title does it too).
#[unsafe(no_mangle)]
pub extern "C" fn bt_host_install_signals() {
    larp_loader::linux::signal::install_signal_handlers();
}

/// Registers the C++ shim registry, asked first for every import.
#[unsafe(no_mangle)]
pub extern "C" fn bt_host_set_shims(find: Option<ShimFind>) {
    *SHIMS.lock().unwrap() = find;
}

/// Prepares and maps `exe` and the DLLs it imports from `game_dir`; the executable's base, 0 on failure.
#[unsafe(no_mangle)]
pub extern "C" fn bt_host_load(exe: *const c_char, game_dir: *const c_char, cache_dir: *const c_char) -> u64 {
    let (Some(exe), Some(game_dir), Some(cache_dir)) = (path_arg(exe), path_arg(game_dir), path_arg(cache_dir)) else {
        eprintln!("[host] load: a path is missing");
        return 0;
    };
    match load(&exe, &game_dir, &cache_dir) {
        Ok(base) => base,
        Err(error) => {
            eprintln!("[host] load failed: {error:#}");
            0
        }
    }
}

fn show(name: &str, report: &BindReport) {
    println!(
        "[host] bound {name}: {} bootytrap, {} larp, {} title, {} missing",
        report.hle,
        report.host,
        report.title,
        report.missing.len()
    );
    for m in &report.missing {
        println!("[host]   missing {}!{}", m.dll, m.symbol);
    }
}

/// Binds every mapped image's imports; `trap` 1 makes a call to a missing import stop the run with its name (0: it
/// returns 0). The number of missing imports, or -1 on failure.
#[unsafe(no_mangle)]
pub extern "C" fn bt_host_bind(trap: i32) -> i64 {
    let guard = HOST.lock().unwrap();
    let Some(host) = guard.as_ref() else {
        eprintln!("[host] bind: nothing loaded");
        return -1;
    };
    let policy = if trap != 0 { UnimplementedPolicy::Trap } else { UnimplementedPolicy::ReturnZero };
    let resolver = WithTitleDlls { inner: &Resolver, dlls: &host.dlls };
    let mut missing = 0i64;
    for (name, dll) in &host.dlls {
        match dll.bind_imports(&resolver, policy) {
            Ok(report) => {
                missing += report.missing.len() as i64;
                show(name, &report);
            }
            Err(error) => {
                eprintln!("[host] binding {name} failed: {error:#}");
                return -1;
            }
        }
    }
    match host.image.bind_imports(&resolver, policy) {
        Ok(report) => {
            missing += report.missing.len() as i64;
            show(&host.exe_name, &report);
        }
        Err(error) => {
            eprintln!("[host] binding {} failed: {error:#}", host.exe_name);
            return -1;
        }
    }
    missing
}

/// The executable's export `name` (its address), or null: what the runtime hooks before the entry point runs (the
/// title's `__XMemAllocationHooks__`, core/title_device.h).
#[unsafe(no_mangle)]
pub extern "C" fn bt_host_export(name: *const c_char) -> *const c_void {
    if name.is_null() {
        return std::ptr::null();
    }
    let name = unsafe { CStr::from_ptr(name) }.to_string_lossy();
    let guard = HOST.lock().unwrap();
    guard
        .as_ref()
        .and_then(|host| host.image.export(&name))
        .map_or(std::ptr::null(), |address| address as *const c_void)
}

/// Gives the calling thread larp's TEB (gs base, static TLS slots) now: for a runtime thread that will call title code
/// before it calls anything of larp's (os/thread.h, start_title_thread).
#[unsafe(no_mangle)]
pub extern "C" fn bt_host_thread_teb() {
    larp_loader::linux::teb::ensure_current_thread_teb();
}

fn nothing() {}

/// Attaches the title's DLLs and runs the entry point on a thread with the stack the image asks for; its exit code,
/// or -1 when it could not start.
/// A hook on a function of the title's code (larp-loader's verified detour): `target` is its address, whose first
/// `len` bytes must be `displaced` (whole instructions, no RIP-relative operand), `hook` takes its place with the same
/// (Win64) signature, and `*original` receives what to call for the function as it was. 0 on success; on an error the
/// code is as it was and the reason is logged. Before any title code runs.
///
/// # Safety
/// As `larp_loader::detour`: `target` is mapped title code no thread runs yet, `displaced` points at `len` bytes,
/// `hook` lives as long as the process, `original` is writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn bt_host_detour(
    target: usize,
    displaced: *const u8,
    len: usize,
    hook: usize,
    original: *mut usize,
) -> i32 {
    if displaced.is_null() || original.is_null() || hook == 0 {
        return -1;
    }
    let cell: &'static std::sync::atomic::AtomicUsize = Box::leak(Box::new(std::sync::atomic::AtomicUsize::new(0)));
    // SAFETY: the caller's contract.
    let bytes = unsafe { std::slice::from_raw_parts(displaced, len) };
    match unsafe { larp_loader::detour(target, bytes, &[], hook, cell) } {
        Ok(()) => {
            unsafe { *original = cell.load(std::sync::atomic::Ordering::Acquire) };
            0
        }
        Err(error) => {
            eprintln!("[host] detour at {target:#x} refused: {error}");
            -2
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn bt_host_run() -> i64 {
    let Some(host) = HOST.lock().unwrap().take() else {
        eprintln!("[host] run: nothing loaded");
        return -1;
    };
    let thread = match unsafe { host.image.clone().spawn_main(host.dlls, nothing) } {
        Ok(thread) => thread,
        Err(error) => {
            eprintln!("[host] the title could not start: {error:#}");
            return -1;
        }
    };
    match thread.join() {
        Ok(Ok(code)) => i64::from(code),
        Ok(Err(error)) => {
            eprintln!("[host] the title stopped: {error:#}");
            -1
        }
        Err(_) => -1,
    }
}
