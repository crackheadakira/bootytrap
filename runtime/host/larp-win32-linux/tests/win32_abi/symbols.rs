use super::*;

#[test]
fn resolve_critical_symbols_nonzero() {
    let ordinal_cases: &[(&str, u16)] = &[("ws2_32.dll", 115), ("xaudio2_9.dll", 1)];
    for &(dll, ord) in ordinal_cases {
        let addr = larp_win32_linux::resolve(dll, &ImportSymbol::Ordinal(ord))
            .unwrap_or_else(|| panic!("missing ordinal {dll}!#{ord}"));
        assert_ne!(addr, 0, "zero address for {dll}!#{ord}");
    }

    let named_cases: &[(&str, &str)] = &[
        ("xaudio2_9.dll", "XAudio2Create"),
        ("mfplat.dll", "MFStartup"),
        ("mfreadwrite.dll", "MFCreateSourceReaderFromMediaSource"),
        ("api-ms-win-crt-math-l1-1-0.dll", "sinf"),
        ("api-ms-win-crt-convert-l1-1-0.dll", "strtod"),
        ("api-ms-win-crt-time-l1-1-0.dll", "_time64"),
        ("api-ms-win-crt-locale-l1-1-0.dll", "setlocale"),
        ("api-ms-win-crt-utility-l1-1-0.dll", "qsort"),
        ("api-ms-win-crt-heap-l1-1-0.dll", "malloc"),
        ("api-ms-win-crt-runtime-l1-1-0.dll", "_initterm"),
        (
            "api-ms-win-crt-stdio-l1-1-0.dll",
            "__stdio_common_vsnprintf_s",
        ),
        (
            "api-ms-win-crt-stdio-l1-1-0.dll",
            "__stdio_common_vsnwprintf_s",
        ),
        ("api-ms-win-crt-string-l1-1-0.dll", "wcslen"),
        ("api-ms-win-core-string-l1-1-0.dll", "MultiByteToWideChar"),
        ("api-ms-win-core-handle-l1-1-0.dll", "CloseHandle"),
        ("api-ms-win-core-file-l1-1-0.dll", "CreateFileW"),
        ("api-ms-win-core-namedpipe-l1-2-1.dll", "CreatePipe"),
        ("api-ms-win-core-memory-l1-1-0.dll", "VirtualAlloc"),
        ("api-ms-win-core-heap-l2-1-0.dll", "HeapAlloc"),
        (
            "api-ms-win-core-interlocked-l1-1-0.dll",
            "InitializeSListHead",
        ),
        (
            "api-ms-win-core-profile-l1-1-0.dll",
            "QueryPerformanceCounter",
        ),
        (
            "api-ms-win-core-errorhandling-l1-1-0.dll",
            "AddVectoredExceptionHandler",
        ),
        ("api-ms-win-core-synch-l1-1-0.dll", "WaitForMultipleObjects"),
        (
            "api-ms-win-core-synch-l1-1-0.dll",
            "SleepConditionVariableSRW",
        ),
        ("api-ms-win-core-processthreads-l1-1-0.dll", "TlsAlloc"),
        (
            "api-ms-win-core-processenvironment-l1-1-0.dll",
            "GetCommandLineW",
        ),
        ("msvcp140.dll", "??0ios_base@std@@IEAA@XZ"),
        ("msvcp140.dll", "?_Syserror_map@std@@YAPEBDH@Z"),
        ("msvcp140.dll", "_Mtx_init_in_situ"),
        ("msvcp140.dll", "??0_Lockit@std@@QEAA@H@Z"),
        (
            "msvcp140.dll",
            "??_7?$basic_ios@DU?$char_traits@D@std@@@std@@6B@",
        ),
        (
            "msvcp140.dll",
            "??_7?$basic_ios@_WU?$char_traits@_W@std@@@std@@6B@",
        ),
        ("msvcp140.dll", "??_7ios_base@std@@6B@"),
        ("msvcp140.dll", "?_Id_cnt@id@locale@std@@0HA"),
        (
            "msvcp140.dll",
            "?id@?$codecvt@DDU_Mbstatet@@@std@@2V0locale@2@A",
        ),
        ("msvcp140.dll", "?id@?$ctype@_W@std@@2V0locale@2@A"),
        ("ws2_32.dll", "socket"),
        ("winhttp.dll", "WinHttpOpen"),
        ("bcrypt.dll", "BCryptGenRandom"),
        ("crypt32.dll", "CertOpenSystemStoreW"),
        ("advapi32.dll", "EventRegister"),
        ("ole32.dll", "CoCreateInstance"),
        ("vcruntime140_1.dll", "__CxxFrameHandler4"),
        ("vcruntime140.dll", "__CxxFrameHandler3"),
        ("vcruntime140.dll", "_CxxThrowException"),
        ("user32.dll", "CreateWindowExW"),
        ("ext-ms-win-rtcore-ntuser-window-l1-1-0.dll", "PeekMessageW"),
    ];

    for &(dll, name) in named_cases {
        let _ = resolve_required(dll, name);
    }
}
