use std::cell::Cell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;

mod services;
mod winsock;

use services::*;
use winsock::resolve_ws2;

const S_OK: i32 = 0;
const E_POINTER: i32 = 0x8000_4003u32 as i32;
const REGDB_E_CLASSNOTREG: i32 = 0x8004_0154u32 as i32;

const ERROR_SUCCESS: u32 = 0;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_NOT_SUPPORTED: u32 = 50;
const ERROR_WINHTTP_CANNOT_CONNECT: u32 = 12029;

const INVALID_SOCKET: usize = usize::MAX;
const SOCKET_ERROR: i32 = -1;

const WSAEACCES: i32 = 10013;
const WSAEFAULT: i32 = 10014;
const WSAEINVAL: i32 = 10022;
const WSAEWOULDBLOCK: i32 = 10035;
const WSAEINPROGRESS: i32 = 10036;
const WSAEALREADY: i32 = 10037;
const WSAENOTSOCK: i32 = 10038;
const WSAEOPNOTSUPP: i32 = 10045;
const WSAEAFNOSUPPORT: i32 = 10047;
const WSAEADDRINUSE: i32 = 10048;
const WSAEADDRNOTAVAIL: i32 = 10049;
const WSAECONNRESET: i32 = 10054;
const WSAENOTCONN: i32 = 10057;
const WSAETIMEDOUT: i32 = 10060;
const WSAECONNREFUSED: i32 = 10061;
const WSAEHOSTUNREACH: i32 = 10065;
const WSAHOST_NOT_FOUND: i32 = 11001;

const CLSID_MM_DEVICE_ENUMERATOR: [u8; 16] = [
    0x95, 0x03, 0xDE, 0xBC, 0x2F, 0xE5, 0x7C, 0x46, 0x8E, 0x3D, 0xC4, 0x57, 0x92, 0x91, 0x69, 0x2E,
];

thread_local! {
    static WSA_LAST_ERROR: Cell<i32> = const { Cell::new(0) };
    static INET_NTOA_BUF: Cell<[u8; 32]> = const { Cell::new([0; 32]) };
}

fn set_wsa_error(err: i32) {
    WSA_LAST_ERROR.with(|c| c.set(err));
    larp_loader::linux::teb::set_last_error(err as u32);
}

fn errno_to_wsa(e: i32) -> i32 {
    match e {
        libc::EACCES => WSAEACCES,
        libc::EFAULT => WSAEFAULT,
        libc::EINVAL => WSAEINVAL,
        libc::EAGAIN => WSAEWOULDBLOCK,
        libc::EINPROGRESS => WSAEINPROGRESS,
        libc::EALREADY => WSAEALREADY,
        libc::EBADF | libc::ENOTSOCK => WSAENOTSOCK,
        libc::EOPNOTSUPP => WSAEOPNOTSUPP,
        libc::EAFNOSUPPORT => WSAEAFNOSUPPORT,
        libc::EADDRINUSE => WSAEADDRINUSE,
        libc::EADDRNOTAVAIL => WSAEADDRNOTAVAIL,
        libc::ECONNRESET => WSAECONNRESET,
        libc::ENOTCONN => WSAENOTCONN,
        libc::ETIMEDOUT => WSAETIMEDOUT,
        libc::ECONNREFUSED => WSAECONNREFUSED,
        libc::EHOSTUNREACH | libc::ENETUNREACH => WSAEHOSTUNREACH,
        _ => WSAEINVAL,
    }
}

fn capture_posix_wsa_error() {
    let e = unsafe { *libc::__errno_location() };
    set_wsa_error(errno_to_wsa(e));
}

fn is_loopback_sockaddr(addr: *const libc::sockaddr, len: i32) -> bool {
    if addr.is_null() || len < 4 {
        return false;
    }
    let family = unsafe { (*addr).sa_family as i32 };
    match family {
        libc::AF_INET => {
            if (len as usize) < std::mem::size_of::<libc::sockaddr_in>() {
                return false;
            }
            let sin = unsafe { &*(addr as *const libc::sockaddr_in) };
            let ip = u32::from_be(sin.sin_addr.s_addr);
            (ip >> 24) == 127 || ip == 0
        }
        libc::AF_INET6 => {
            if (len as usize) < std::mem::size_of::<libc::sockaddr_in6>() {
                return false;
            }
            let sin6 = unsafe { &*(addr as *const libc::sockaddr_in6) };
            let b = sin6.sin6_addr.s6_addr;
            b == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1] || b == [0; 16]
        }
        _ => false,
    }
}

#[repr(C)]
struct WinWsaData {
    w_version: u16,
    w_high_version: u16,
    i_max_sockets: u16,
    i_max_udp_dg: u16,
    lp_vendor_info: *mut c_char,
    sz_description: [u8; 257],
    sz_system_status: [u8; 129],
}

#[repr(C)]
struct WinFdSet {
    fd_count: u32,
    _pad: u32,
    fd_array: [usize; 64],
}

#[repr(C)]
struct WinTimeval {
    tv_sec: i32,
    tv_usec: i32,
}

#[repr(C)]
struct WinAddrInfo {
    ai_flags: i32,
    ai_family: i32,
    ai_socktype: i32,
    ai_protocol: i32,
    ai_addrlen: usize,
    ai_canonname: *mut c_char,
    ai_addr: *mut libc::sockaddr,
    ai_next: *mut WinAddrInfo,
}

#[repr(C)]
struct WinPollFd {
    fd: usize,
    events: i16,
    revents: i16,
}

pub fn resolve_com(name: &str) -> Option<usize> {
    let addr = match name {
        "CoInitializeEx" | "CoInitialize" => co_initialize_ex as *const () as usize,
        "CoUninitialize" => co_uninitialize as *const () as usize,
        "CoTaskMemAlloc" => co_task_mem_alloc as *const () as usize,
        "CoTaskMemFree" => co_task_mem_free as *const () as usize,
        "CoTaskMemRealloc" => co_task_mem_realloc as *const () as usize,
        "CoCreateGuid" => co_create_guid as *const () as usize,
        "StringFromGUID2" => string_from_guid2 as *const () as usize,
        "PropVariantClear" => prop_variant_clear as *const () as usize,
        "CoCreateInstance" => co_create_instance as *const () as usize,
        _ => return None,
    };
    Some(addr)
}

pub fn resolve(dll: &str, symbol: &larp_pe::ImportSymbol) -> Option<usize> {
    let stem = dll.strip_suffix(".dll").unwrap_or(dll);
    if stem == "ws2_32" {
        return resolve_ws2(symbol);
    }
    let name = match symbol {
        larp_pe::ImportSymbol::Name { name, .. } => name.as_str(),
        larp_pe::ImportSymbol::Ordinal(_) => return None,
    };
    let addr = match stem {
        "winhttp" => match name {
            "WinHttpOpen" => winhttp_open as *const () as usize,
            "WinHttpCloseHandle" => winhttp_close_handle as *const () as usize,
            "WinHttpConnect" => winhttp_connect as *const () as usize,
            "WinHttpOpenRequest" => winhttp_open_request as *const () as usize,
            "WinHttpSetOption" => winhttp_set_option as *const () as usize,
            "WinHttpSetTimeouts" => winhttp_set_timeouts as *const () as usize,
            "WinHttpSetStatusCallback" => winhttp_set_status_callback as *const () as usize,
            "WinHttpAddRequestHeaders"
            | "WinHttpCrackUrl"
            | "WinHttpQueryDataAvailable"
            | "WinHttpQueryHeaders"
            | "WinHttpQueryOption"
            | "WinHttpReadData"
            | "WinHttpReceiveResponse"
            | "WinHttpSendRequest"
            | "WinHttpWriteData" => winhttp_fail_bool as *const () as usize,
            _ => return None,
        },
        "bcrypt" => match name {
            "BCryptOpenAlgorithmProvider" => bcrypt_open_algorithm_provider as *const () as usize,
            "BCryptCloseAlgorithmProvider" => bcrypt_close_algorithm_provider as *const () as usize,
            "BCryptGenRandom" => bcrypt_gen_random as *const () as usize,
            "BCryptGetProperty"
            | "BCryptCreateHash"
            | "BCryptHashData"
            | "BCryptFinishHash"
            | "BCryptDestroyHash"
            | "BCryptDeriveKeyPBKDF2" => bcrypt_stub_ok as *const () as usize,
            _ => return None,
        },
        "crypt32" => match name {
            "CertOpenSystemStoreW" | "CertOpenStore" => {
                cert_open_system_store_w as *const () as usize
            }
            "CertCloseStore" => cert_close_store as *const () as usize,
            "CertFindChainInStore" | "CertFindCertificateInStore" => {
                cert_find_null as *const () as usize
            }
            "CertFreeCertificateChain" => cert_free_noop as *const () as usize,
            "CertFreeCertificateContext" => cert_free_context as *const () as usize,
            "CryptStringToBinaryW" => crypt_string_to_binary_w as *const () as usize,
            _ => return None,
        },
        "advapi32" => match name {
            "EventRegister" => event_register as *const () as usize,
            "EventUnregister" => event_unregister as *const () as usize,
            "EventSetInformation"
            | "EventWriteTransfer"
            | "EventWrite"
            | "EventWriteString"
            | "RegisterTraceGuidsW"
            | "TraceMessage"
            | "UnregisterTraceGuids" => event_ok as *const () as usize,
            "GetTraceEnableFlags" => event_ok as *const () as usize,
            "GetTraceEnableLevel" => trace_zero_u8 as *const () as usize,
            "GetTraceLoggerHandle" => trace_zero_u64 as *const () as usize,
            "RegCloseKey" => reg_close_key as *const () as usize,
            "RegOpenKeyExW" | "RegOpenKeyW" | "RegOpenKeyExA" | "RegQueryValueExW"
            | "RegQueryValueExA" | "RegCreateKeyExW" | "RegSetValueExW" | "RegGetValueW" => {
                reg_not_found as *const () as usize
            }
            _ => return None,
        },
        _ => return None,
    };
    Some(addr)
}
