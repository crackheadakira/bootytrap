use std::ffi::{CStr, c_char, c_void};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{LazyLock, Mutex, OnceLock};

use larp_loader::linux::mmap::{
    find_loaded_image_by_name, find_loaded_image_containing, lookup_export, main_exe_base,
};
use larp_loader::linux::seh::{
    rtl_add_function_table, rtl_capture_context, rtl_capture_stack_back_trace,
    rtl_delete_function_table, rtl_lookup_function_entry, rtl_pc_to_file_header,
    rtl_raise_exception, rtl_restore_context, rtl_unwind_ex, rtl_virtual_unwind,
};
use larp_loader::linux::signal::{
    VehHandler, add_vectored_exception_handler, remove_vectored_exception_handler,
    set_unhandled_exception_filter,
};
use larp_loader::linux::teb::{get_last_error, peb_ptr, set_last_error};

use crate::kernel_fs::{FileTime, filetime_to_unix, unix_to_filetime};
use crate::kernel_thread::{
    get_logical_processor_information_ex, is_processor_feature_present, query_topology,
    win_fls_alloc, win_fls_free, win_fls_get_value, win_fls_set_value,
};

const ERROR_SUCCESS: u32 = 0;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_MOD_NOT_FOUND: u32 = 126;
const ERROR_PROC_NOT_FOUND: u32 = 127;

const QPC_FREQ: i64 = 10_000_000;
const FORMAT_MESSAGE_ALLOCATE_BUFFER: u32 = 0x0000_0100;
const LCMAP_LOWERCASE: u32 = 0x0000_0100;
const LCMAP_UPPERCASE: u32 = 0x0000_0200;
const NORM_IGNORECASE: u32 = 0x0000_0001;

const SHIM_MODULE_BASE: usize = 0x7FFF_0000_0000;
const SHIM_MODULE_STEP: usize = 0x1000;

static SHIM_MODULES: LazyLock<Mutex<Vec<String>>> = LazyLock::new(|| Mutex::new(Vec::new()));
static APP_NOTIFY_SEQ: AtomicUsize = AtomicUsize::new(1);

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SystemTime {
    pub year: u16,
    pub month: u16,
    pub day_of_week: u16,
    pub day: u16,
    pub hour: u16,
    pub minute: u16,
    pub second: u16,
    pub milliseconds: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TimeZoneInformation {
    bias: i32,
    standard_name: [u16; 32],
    standard_date: SystemTime,
    standard_bias: i32,
    daylight_name: [u16; 32],
    daylight_date: SystemTime,
    daylight_bias: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DynamicTimeZoneInformation {
    bias: i32,
    standard_name: [u16; 32],
    standard_date: SystemTime,
    standard_bias: i32,
    daylight_name: [u16; 32],
    daylight_date: SystemTime,
    daylight_bias: i32,
    time_zone_key_name: [u16; 128],
    dynamic_daylight_time_disabled: u8,
    _pad: [u8; 3],
}

#[repr(C)]
struct SystemInfo {
    processor_architecture: u16,
    reserved: u16,
    page_size: u32,
    min_application_address: *mut c_void,
    max_application_address: *mut c_void,
    active_processor_mask: usize,
    number_of_processors: u32,
    processor_type: u32,
    allocation_granularity: u32,
    processor_level: u16,
    processor_revision: u16,
}

#[repr(C)]
struct MemoryStatusEx {
    length: u32,
    memory_load: u32,
    total_phys: u64,
    avail_phys: u64,
    total_page_file: u64,
    avail_page_file: u64,
    total_virtual: u64,
    avail_virtual: u64,
    avail_extended_virtual: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LogicalProcessorInfo {
    processor_mask: usize,
    relationship: u32,
    _pad: u32,
    data: [u8; 16],
}

#[repr(C)]
struct ExceptionRecord {
    exception_code: u32,
    exception_flags: u32,
    exception_record: *mut c_void,
    exception_address: *mut c_void,
    number_parameters: u32,
    _pad: u32,
    exception_information: [usize; 15],
}

#[repr(C)]
struct OsVersionInfoW {
    os_version_info_size: u32,
    major_version: u32,
    minor_version: u32,
    build_number: u32,
    platform_id: u32,
    csd_version: [u16; 128],
}

#[repr(C)]
struct OsVersionInfoA {
    os_version_info_size: u32,
    major_version: u32,
    minor_version: u32,
    build_number: u32,
    platform_id: u32,
    csd_version: [u8; 128],
}
mod support;
use support::*;
mod debug_seh;
use debug_seh::*;
mod system;
use system::*;
mod modules;
use modules::*;
mod locale;
use locale::*;
mod platform;
use platform::*;

pub fn resolve(name: &str) -> Option<usize> {
    let addr: usize = match name {
        "AddVectoredExceptionHandler" => win_add_vectored_exception_handler as *const () as usize,
        "AppPolicyGetProcessTerminationMethod" => {
            app_policy_get_process_termination_method as *const () as usize
        }
        "AppPolicyGetShowDeveloperDiagnostic" => {
            app_policy_get_show_developer_diagnostic as *const () as usize
        }
        "AppPolicyGetThreadInitializationType" => {
            app_policy_get_thread_initialization_type as *const () as usize
        }
        "AppPolicyGetWindowingModel" => app_policy_get_windowing_model as *const () as usize,
        "CompareStringEx" => compare_string_ex as *const () as usize,
        "DebugBreak" => debug_break as *const () as usize,
        "DecodePointer" => decode_pointer as *const () as usize,
        "DisableThreadLibraryCalls" => disable_thread_library_calls as *const () as usize,
        "EncodePointer" => encode_pointer as *const () as usize,
        "EnumSystemLocalesEx" => enum_system_locales_ex as *const () as usize,
        "FileTimeToSystemTime" => file_time_to_system_time as *const () as usize,
        "FlsAlloc" => win_fls_alloc as *const () as usize,
        "FlsFree" => win_fls_free as *const () as usize,
        "FlsGetValue" => win_fls_get_value as *const () as usize,
        "FlsSetValue" => win_fls_set_value as *const () as usize,
        "FormatMessageA" => format_message_a as *const () as usize,
        "FormatMessageW" => format_message_w as *const () as usize,
        "FreeLibrary" => free_library as *const () as usize,
        "GetDateFormatEx" => get_date_format_ex as *const () as usize,
        "GetDynamicTimeZoneInformation" => {
            get_dynamic_time_zone_information as *const () as usize
        }
        "GetLastError" => win_get_last_error as *const () as usize,
        "GetLocalTime" => get_local_time as *const () as usize,
        "GetLocaleInfoEx" => get_locale_info_ex as *const () as usize,
        "GetLogicalProcessorInformation" => get_logical_processor_information as *const () as usize,
        "GetLogicalProcessorInformationEx" => {
            get_logical_processor_information_ex as *const () as usize
        }
        "GetModuleFileNameA" => get_module_file_name_a as *const () as usize,
        "GetModuleFileNameW" => get_module_file_name_w as *const () as usize,
        "GetModuleHandleA" => get_module_handle_a as *const () as usize,
        "GetModuleHandleExA" => get_module_handle_ex_a as *const () as usize,
        "GetModuleHandleExW" => get_module_handle_ex_w as *const () as usize,
        "GetModuleHandleW" => get_module_handle_w as *const () as usize,
        "GetNativeSystemInfo" => get_system_info as *const () as usize,
        "GetProcAddress" => get_proc_address as *const () as usize,
        "GetSystemDirectoryA" => get_system_directory_a as *const () as usize,
        "GetSystemDirectoryW" => get_system_directory_w as *const () as usize,
        "GetSystemInfo" => get_system_info as *const () as usize,
        "GetSystemTime" => get_system_time as *const () as usize,
        "GetSystemTimeAsFileTime" => get_system_time_as_file_time as *const () as usize,
        "GetSystemTimePreciseAsFileTime" => get_system_time_as_file_time as *const () as usize,
        "GetTickCount" => get_tick_count as *const () as usize,
        "GetTickCount64" => get_tick_count64 as *const () as usize,
        "GetTimeFormatEx" => get_time_format_ex as *const () as usize,
        "GetTimeZoneInformation" => get_time_zone_information as *const () as usize,
        "GetTimeZoneInformationForYear" => {
            get_time_zone_information_for_year as *const () as usize
        }
        "GetUserDefaultGeoName" => get_user_default_geo_name as *const () as usize,
        "GetUserDefaultLocaleName" => get_user_default_locale_name as *const () as usize,
        "GetVersionExA" => get_version_ex_a as *const () as usize,
        "GetVersionExW" => get_version_ex_w as *const () as usize,
        "GlobalMemoryStatusEx" => global_memory_status_ex as *const () as usize,
        "IsDebuggerPresent" => is_debugger_present as *const () as usize,
        "IsProcessorFeaturePresent" => is_processor_feature_present as *const () as usize,
        "IsValidLocaleName" => is_valid_locale_name as *const () as usize,
        "LCMapStringEx" => lc_map_string_ex as *const () as usize,
        "LoadLibraryA" => load_library_a as *const () as usize,
        "LoadLibraryExA" => load_library_ex_a as *const () as usize,
        "LoadLibraryExW" => load_library_ex_w as *const () as usize,
        "LoadLibraryW" => load_library_w as *const () as usize,
        "LocaleNameToLCID" => locale_name_to_lcid as *const () as usize,
        "OutputDebugStringA" => output_debug_string_a as *const () as usize,
        "OutputDebugStringW" => output_debug_string_w as *const () as usize,
        "QueryPerformanceCounter" => query_performance_counter as *const () as usize,
        "QueryPerformanceFrequency" => query_performance_frequency as *const () as usize,
        "RaiseException" => raise_exception as *const () as usize,
        "RaiseFailFastException" => raise_fail_fast_exception as *const () as usize,
        "RegisterAppConstrainedChangeNotification" => {
            register_app_constrained_change_notification as *const () as usize
        }
        "RegisterAppStateChangeNotification" => {
            register_app_state_change_notification as *const () as usize
        }
        "RemoveVectoredExceptionHandler" => {
            win_remove_vectored_exception_handler as *const () as usize
        }
        "RtlAddFunctionTable" => win_rtl_add_function_table as *const () as usize,
        "RtlCaptureContext" => win_rtl_capture_context as *const () as usize,
        "RtlCaptureStackBackTrace" => win_rtl_capture_stack_back_trace as *const () as usize,
        "RtlDeleteFunctionTable" => win_rtl_delete_function_table as *const () as usize,
        "RtlLookupFunctionEntry" => win_rtl_lookup_function_entry as *const () as usize,
        "RtlPcToFileHeader" => win_rtl_pc_to_file_header as *const () as usize,
        "RtlRaiseException" => win_rtl_raise_exception as *const () as usize,
        "RtlRestoreContext" => win_rtl_restore_context as *const () as usize,
        "RtlUnwindEx" => win_rtl_unwind_ex as *const () as usize,
        "RtlVirtualUnwind" => win_rtl_virtual_unwind as *const () as usize,
        "SetLastError" => win_set_last_error as *const () as usize,
        "SetUnhandledExceptionFilter" => win_set_unhandled_exception_filter as *const () as usize,
        "SystemTimeToFileTime" => system_time_to_file_time as *const () as usize,
        "UnhandledExceptionFilter" => unhandled_exception_filter as *const () as usize,
        "UnregisterAppConstrainedChangeNotification" => {
            unregister_app_constrained_change_notification as *const () as usize
        }
        "UnregisterAppStateChangeNotification" => {
            unregister_app_state_change_notification as *const () as usize
        }
        "WerRegisterFile" => wer_register_file as *const () as usize,
        "WerRegisterMemoryBlock" => wer_register_memory_block as *const () as usize,
        "WerUnregisterFile" => wer_unregister_file as *const () as usize,
        "WerUnregisterMemoryBlock" => wer_unregister_memory_block as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
