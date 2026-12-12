use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::ffi::{CStr, CString, c_char, c_void};
use std::sync::atomic::{AtomicBool, AtomicI32, Ordering};
use std::sync::{Arc, Condvar, LazyLock, Mutex, OnceLock, Weak};
use std::time::{Duration, Instant};

use larp_loader::linux::teb::{
    current_teb, fls_alloc, fls_free, fls_get_value, fls_set_value, set_last_error, tls_alloc,
    tls_free, tls_get_value, tls_set_value,
};
use larp_loader::linux::threads::{ThreadObject, Win64StartRoutine, spawn_win64_thread};

use crate::handles::{self, CURRENT_PROCESS_HANDLE, CURRENT_THREAD_HANDLE, WaitKind, current_tid};
use crate::kernel_fs::{FileTime, filetime_to_unix};

const ERROR_SUCCESS: u32 = 0;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_ENVVAR_NOT_FOUND: u32 = 203;
const STILL_ACTIVE: u32 = 259;

const CREATE_SUSPENDED: u32 = 0x0000_0004;

const RELATION_PROCESSOR_CORE: u32 = 0;
const RELATION_NUMA_NODE: u32 = 1;
const RELATION_CACHE: u32 = 2;
const RELATION_PROCESSOR_PACKAGE: u32 = 3;
const RELATION_GROUP: u32 = 4;
const RELATION_ALL: u32 = 0xFFFF;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct GroupAffinity {
    pub mask: usize,
    pub group: u16,
    pub reserved: [u16; 3],
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct ProcessorNumber {
    pub group: u16,
    pub number: u8,
    pub reserved: u8,
}

#[repr(C)]
struct StartupInfoW {
    cb: u32,
    reserved: *mut u16,
    desktop: *mut u16,
    title: *mut u16,
    x: u32,
    y: u32,
    x_size: u32,
    y_size: u32,
    x_count_chars: u32,
    y_count_chars: u32,
    fill_attribute: u32,
    flags: u32,
    show_window: u16,
    cb_reserved2: u16,
    lp_reserved2: *mut u8,
    std_input: *mut c_void,
    std_output: *mut c_void,
    std_error: *mut c_void,
}

#[repr(C)]
struct StartupInfoA {
    cb: u32,
    reserved: *mut c_char,
    desktop: *mut c_char,
    title: *mut c_char,
    x: u32,
    y: u32,
    x_size: u32,
    y_size: u32,
    x_count_chars: u32,
    y_count_chars: u32,
    fill_attribute: u32,
    flags: u32,
    show_window: u16,
    cb_reserved2: u16,
    lp_reserved2: *mut u8,
    std_input: *mut c_void,
    std_output: *mut c_void,
    std_error: *mut c_void,
}

static THREAD_REGISTRY: LazyLock<Mutex<HashMap<u32, Weak<ThreadObject>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static THREAD_NAMES: LazyLock<Mutex<HashMap<u32, String>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));
static THREAD_PRIORITIES: LazyLock<Mutex<HashMap<u32, i32>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

pub(crate) struct CoreTopology {
    pub mask: u64,
    pub efficiency_class: u8,
}

pub(crate) struct CacheTopology {
    pub level: u8,
    pub associativity: u8,
    pub line_size: u16,
    pub size_bytes: u32,
    pub cache_type: u32,
    pub mask: u64,
}

unsafe fn utf16_to_string(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    unsafe {
        while *ptr.add(len) != 0 {
            len += 1;
        }
        Some(String::from_utf16_lossy(std::slice::from_raw_parts(
            ptr, len,
        )))
    }
}

unsafe fn cstr_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    unsafe { Some(CStr::from_ptr(ptr).to_string_lossy().into_owned()) }
}
mod topology;
mod lifecycle;
mod affinity;
mod misc;
mod env;
mod threadpool;
pub(crate) use topology::*;
pub(crate) use lifecycle::*;
use affinity::*;
pub(crate) use misc::*;
use env::*;
use threadpool::*;

pub fn resolve(name: &str) -> Option<usize> {
    let addr: usize = match name {
        "CallbackMayRunLong" => callback_may_run_long as *const () as usize,
        "CloseThreadpoolTimer" => close_threadpool_timer as *const () as usize,
        "CloseThreadpoolWait" => close_threadpool_wait as *const () as usize,
        "CloseThreadpoolWork" => close_threadpool_work as *const () as usize,
        "CreateThread" => create_thread as *const () as usize,
        "CreateThreadpoolTimer" => create_threadpool_timer as *const () as usize,
        "CreateThreadpoolWait" => create_threadpool_wait as *const () as usize,
        "CreateThreadpoolWork" => create_threadpool_work as *const () as usize,
        "DisassociateCurrentThreadFromCallback" => {
            disassociate_current_thread_from_callback as *const () as usize
        }
        "ExitProcess" => exit_process as *const () as usize,
        "ExitThread" => exit_thread as *const () as usize,
        "FlsAlloc" => win_fls_alloc as *const () as usize,
        "FlsFree" => win_fls_free as *const () as usize,
        "FlsGetValue" => win_fls_get_value as *const () as usize,
        "FlsSetValue" => win_fls_set_value as *const () as usize,
        "FreeEnvironmentStringsW" => free_environment_strings_w as *const () as usize,
        "GetCommandLineA" => get_command_line_a as *const () as usize,
        "GetCommandLineW" => get_command_line_w as *const () as usize,
        "GetCurrentDirectoryA" => get_current_directory_a as *const () as usize,
        "GetCurrentDirectoryW" => get_current_directory_w as *const () as usize,
        "GetCurrentProcess" => get_current_process as *const () as usize,
        "GetCurrentProcessId" => get_current_process_id as *const () as usize,
        "GetCurrentProcessorNumber" => get_current_processor_number as *const () as usize,
        "GetCurrentProcessorNumberEx" => get_current_processor_number_ex as *const () as usize,
        "GetCurrentThread" => get_current_thread as *const () as usize,
        "GetCurrentThreadId" => get_current_thread_id as *const () as usize,
        "GetCurrentThreadStackLimits" => get_current_thread_stack_limits as *const () as usize,
        "GetEnvironmentStringsW" => get_environment_strings_w as *const () as usize,
        "GetEnvironmentVariableA" => get_environment_variable_a as *const () as usize,
        "GetEnvironmentVariableW" => get_environment_variable_w as *const () as usize,
        "GetExitCodeProcess" => get_exit_code_process as *const () as usize,
        "GetExitCodeThread" => get_exit_code_thread as *const () as usize,
        "GetLogicalProcessorInformationEx" => {
            get_logical_processor_information_ex as *const () as usize
        }
        "GetProcessAffinityMask" => get_process_affinity_mask as *const () as usize,
        "GetProcessId" => get_process_id as *const () as usize,
        "GetStartupInfoA" => get_startup_info_a as *const () as usize,
        "GetStartupInfoW" => get_startup_info_w as *const () as usize,
        "GetThreadDescription" => get_thread_description as *const () as usize,
        "GetThreadGroupAffinity" => get_thread_group_affinity as *const () as usize,
        "GetThreadId" => get_thread_id as *const () as usize,
        "GetThreadPriority" => get_thread_priority as *const () as usize,
        "IsProcessorFeaturePresent" => is_processor_feature_present as *const () as usize,
        "IsThreadpoolTimerSet" => is_threadpool_timer_set as *const () as usize,
        "OpenThread" => open_thread as *const () as usize,
        "ResumeThread" => resume_thread as *const () as usize,
        "SetCurrentDirectoryA" => set_current_directory_a as *const () as usize,
        "SetCurrentDirectoryW" => set_current_directory_w as *const () as usize,
        "SetEnvironmentVariableA" => set_environment_variable_a as *const () as usize,
        "SetEnvironmentVariableW" => set_environment_variable_w as *const () as usize,
        "SetProcessPriorityBoost" => set_process_priority_boost as *const () as usize,
        "SetThreadAffinityMask" => set_thread_affinity_mask as *const () as usize,
        "SetThreadDescription" => set_thread_description as *const () as usize,
        "SetThreadGroupAffinity" => set_thread_group_affinity as *const () as usize,
        "SetThreadIdealProcessor" => set_thread_ideal_processor as *const () as usize,
        "SetThreadIdealProcessorEx" => set_thread_ideal_processor_ex as *const () as usize,
        "SetThreadPriority" => set_thread_priority as *const () as usize,
        "SetThreadpoolTimer" => set_threadpool_timer as *const () as usize,
        "SetThreadpoolWait" => set_threadpool_wait as *const () as usize,
        "SubmitThreadpoolWork" => submit_threadpool_work as *const () as usize,
        "SuspendThread" => suspend_thread as *const () as usize,
        "SwitchToThread" => switch_to_thread as *const () as usize,
        "TerminateProcess" => terminate_process as *const () as usize,
        "TerminateThread" => terminate_thread as *const () as usize,
        "TlsAlloc" => win_tls_alloc as *const () as usize,
        "TlsFree" => win_tls_free as *const () as usize,
        "TlsGetValue" => win_tls_get_value as *const () as usize,
        "TlsSetValue" => win_tls_set_value as *const () as usize,
        "TrySubmitThreadpoolCallback" => try_submit_threadpool_callback as *const () as usize,
        "WaitForThreadpoolTimerCallbacks" => {
            wait_for_threadpool_timer_callbacks as *const () as usize
        }
        "WaitForThreadpoolWaitCallbacks" => {
            wait_for_threadpool_wait_callbacks as *const () as usize
        }
        "WaitForThreadpoolWorkCallbacks" => {
            wait_for_threadpool_work_callbacks as *const () as usize
        }
        _ => return None,
    };
    Some(addr)
}
