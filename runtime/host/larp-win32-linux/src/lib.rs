//! Closed Win32/CRT/MSVC/WSI/Audio import shim for native Linux ELF execution.

#[cfg(target_os = "linux")]
pub mod audio_media;
#[cfg(target_os = "linux")]
pub mod crt_math;
#[cfg(target_os = "linux")]
pub mod crt_misc;
#[cfg(target_os = "linux")]
pub mod crt_runtime;
#[cfg(target_os = "linux")]
pub mod crt_stdio;
#[cfg(target_os = "linux")]
pub mod crt_string;
#[cfg(target_os = "linux")]
pub mod handles;
#[cfg(target_os = "linux")]
pub mod kernel_fs;
#[cfg(target_os = "linux")]
pub mod kernel_mem;
#[cfg(target_os = "linux")]
pub mod kernel_misc;
#[cfg(target_os = "linux")]
pub mod kernel_sync;
#[cfg(target_os = "linux")]
pub mod kernel_thread;
#[cfg(target_os = "linux")]
pub mod msvcp_io;
#[cfg(target_os = "linux")]
pub mod msvcp_misc;
#[cfg(target_os = "linux")]
pub mod msvcp_sync;
#[cfg(target_os = "linux")]
pub mod net_stub;
#[cfg(target_os = "linux")]
pub mod vcruntime;
#[cfg(target_os = "linux")]
pub mod wsi_sdl3;

#[cfg(target_os = "linux")]
pub fn resolve(dll: &str, symbol: &larp_pe::ImportSymbol) -> Option<usize> {
    let key = dll.to_ascii_lowercase();
    let stem = key.strip_suffix(".dll").unwrap_or(&key);
    let name = match symbol {
        larp_pe::ImportSymbol::Name { name, .. } => Some(name.as_str()),
        larp_pe::ImportSymbol::Ordinal(_) => None,
    };

    if stem == "xaudio2_9" || stem == "mfplat" || stem == "mfreadwrite" {
        return audio_media::resolve(&key, symbol);
    }
    if matches!(stem, "ws2_32" | "winhttp" | "bcrypt" | "crypt32" | "advapi32") {
        return net_stub::resolve(&key, symbol);
    }

    let name = name?;
    if stem.starts_with("api-ms-win-crt-math-") {
        crt_math::resolve(name)
    } else if stem.starts_with("api-ms-win-crt-string-") || stem.starts_with("api-ms-win-core-string-") {
        crt_string::resolve(name)
    } else if stem.starts_with("api-ms-win-crt-stdio-") || stem.starts_with("api-ms-win-crt-filesystem-") {
        crt_stdio::resolve(name)
    } else if stem.starts_with("api-ms-win-crt-runtime-") || stem.starts_with("api-ms-win-crt-heap-") {
        crt_runtime::resolve(name)
    } else if stem.starts_with("api-ms-win-crt-convert-")
        || stem.starts_with("api-ms-win-crt-locale-")
        || stem.starts_with("api-ms-win-crt-time-")
        || stem.starts_with("api-ms-win-crt-utility-")
    {
        crt_misc::resolve(name)
    } else if stem == "ucrtbase" {
        crt_stdio::resolve(name)
            .or_else(|| crt_runtime::resolve(name))
            .or_else(|| crt_string::resolve(name))
            .or_else(|| crt_math::resolve(name))
            .or_else(|| crt_misc::resolve(name))
    } else if stem == "vcruntime140" || stem == "vcruntime140_1" {
        vcruntime::resolve(name)
    } else if stem == "msvcp140" || stem.starts_with("msvcp140_") {
        msvcp_sync::resolve(name)
            .or_else(|| msvcp_io::resolve(name))
            .or_else(|| msvcp_misc::resolve(name))
    } else if stem.starts_with("api-ms-win-core-memory-")
        || stem.starts_with("api-ms-win-core-heap-")
        || stem.starts_with("api-ms-win-core-interlocked-")
    {
        kernel_mem::resolve(name)
    } else if stem.starts_with("api-ms-win-core-synch-") {
        kernel_sync::resolve(name)
    } else if stem.starts_with("api-ms-win-core-file-") || stem.starts_with("api-ms-win-core-namedpipe-") {
        kernel_fs::resolve(name)
    } else if stem.starts_with("api-ms-win-core-handle-") {
        handles::resolve(name)
    } else if stem.starts_with("api-ms-win-core-processthreads-")
        || stem.starts_with("api-ms-win-core-processtopology-")
        || stem.starts_with("api-ms-win-core-processenvironment-")
    {
        kernel_thread::resolve(name)
    } else if stem.starts_with("api-ms-win-core-com-") || stem == "ole32" {
        net_stub::resolve_com(name)
    } else if stem.starts_with("api-ms-win-core-") {
        kernel_misc::resolve(name)
    } else if matches!(stem, "kernel32" | "kernelbase" | "ntdll") {
        handles::resolve(name)
            .or_else(|| kernel_sync::resolve(name))
            .or_else(|| kernel_fs::resolve(name))
            .or_else(|| kernel_thread::resolve(name))
            .or_else(|| kernel_mem::resolve(name))
            .or_else(|| crt_string::resolve(name))
            .or_else(|| kernel_misc::resolve(name))
    } else if stem.starts_with("ext-ms-win-rtcore-ntuser-") || stem == "user32" {
        wsi_sdl3::resolve(name)
    } else {
        None
    }
}

#[cfg(not(target_os = "linux"))]
pub fn resolve(_dll: &str, _symbol: &larp_pe::ImportSymbol) -> Option<usize> {
    None
}
