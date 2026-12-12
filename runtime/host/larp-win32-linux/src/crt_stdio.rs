#![allow(non_snake_case, non_camel_case_types, clippy::too_many_arguments)]

use std::cell::UnsafeCell;
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicI32, Ordering};
use std::sync::{Condvar, LazyLock, Mutex};
use std::thread::ThreadId;

use crate::crt_runtime::{linux_errno_to_ucrt, set_ucrt_errno};

mod fd_ops;
pub use fd_ops::*;
mod path_ops;
pub use path_ops::*;
mod printf;
pub use printf::*;
mod scanf;
pub use scanf::*;
mod stream_io;
pub use stream_io::*;
mod stream_open;
pub use stream_open::*;

const UCRT_EINVAL: i32 = 22;
const UCRT_ERANGE: i32 = 34;
const UCRT_ENOENT: i32 = 2;
const UCRT_EBADF: i32 = 9;
const UCRT_ENOMEM: i32 = 12;
const UCRT_EOF: i32 = -1;

const OPT_LEGACY_VSPRINTF_NULL_TERM: u64 = 0x0001;
const OPT_STANDARD_SNPRINTF: u64 = 0x0002;
const OPT_LEGACY_WIDE_SPECIFIERS: u64 = 0x0004;
const OPT_SCANF_SECURECRT: u64 = 0x0001;
const OPT_SCANF_LEGACY_WIDE: u64 = 0x0002;

const WIN_O_WRONLY: i32 = 0x0001;
const WIN_O_RDWR: i32 = 0x0002;
const WIN_O_APPEND: i32 = 0x0008;
const WIN_O_CREAT: i32 = 0x0100;
const WIN_O_TRUNC: i32 = 0x0200;
const WIN_O_EXCL: i32 = 0x0400;

static COMMODE: AtomicI32 = AtomicI32::new(0);
static FMODE: AtomicI32 = AtomicI32::new(0x4000);

struct ReentrantLock {
    state: Mutex<(Option<ThreadId>, usize)>,
    cv: Condvar,
}

impl ReentrantLock {
    fn new() -> Self {
        Self {
            state: Mutex::new((None, 0)),
            cv: Condvar::new(),
        }
    }

    fn lock(&self) {
        let me = std::thread::current().id();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while let (Some(owner), _) = *guard {
            if owner == me {
                break;
            }
            guard = self.cv.wait(guard).unwrap_or_else(|e| e.into_inner());
        }
        guard.0 = Some(me);
        guard.1 += 1;
    }

    fn unlock(&self) {
        let me = std::thread::current().id();
        let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if guard.0 == Some(me) && guard.1 > 0 {
            guard.1 -= 1;
            if guard.1 == 0 {
                guard.0 = None;
                self.cv.notify_one();
            }
        }
    }
}

#[repr(C)]
pub struct WinFile {
    pub buf_ptr: *mut u8,
    pub buf_base: *mut u8,
    pub buf_cnt: i32,
    pub fd: i32,
    pub unget_byte: i32,
    pub eof: bool,
    pub err: bool,
    pub is_std: bool,
    pub readable: bool,
    pub writable: bool,
    pub append: bool,
    lock: ReentrantLock,
}

struct SyncStdFiles(UnsafeCell<[WinFile; 3]>);

// Safety: each WinFile serializes concurrent access through its ReentrantLock.
unsafe impl Send for SyncStdFiles {}
unsafe impl Sync for SyncStdFiles {}

static STD_FILES: LazyLock<SyncStdFiles> = LazyLock::new(|| {
    SyncStdFiles(UnsafeCell::new([
        WinFile::new_std(0, true, false),
        WinFile::new_std(1, false, true),
        WinFile::new_std(2, false, true),
    ]))
});

impl WinFile {
    fn new_std(fd: i32, readable: bool, writable: bool) -> Self {
        Self {
            buf_ptr: ptr::null_mut(),
            buf_base: ptr::null_mut(),
            buf_cnt: 0,
            fd,
            unget_byte: -1,
            eof: false,
            err: false,
            is_std: true,
            readable,
            writable,
            append: false,
            lock: ReentrantLock::new(),
        }
    }

    fn new_fd(fd: i32, readable: bool, writable: bool, append: bool) -> Self {
        Self {
            buf_ptr: ptr::null_mut(),
            buf_base: ptr::null_mut(),
            buf_cnt: 0,
            fd,
            unget_byte: -1,
            eof: false,
            err: false,
            is_std: false,
            readable,
            writable,
            append,
            lock: ReentrantLock::new(),
        }
    }
}

#[repr(C)]
pub struct UcrtStat64 {
    pub st_dev: u32,
    pub st_ino: u16,
    pub st_mode: u16,
    pub st_nlink: i16,
    pub st_uid: i16,
    pub st_gid: i16,
    pub _pad0: u16,
    pub st_rdev: u32,
    pub _pad1: u32,
    pub st_size: i64,
    pub st_atime: i64,
    pub st_mtime: i64,
    pub st_ctime: i64,
}

#[repr(C)]
pub struct UcrtStat64i32 {
    pub st_dev: u32,
    pub st_ino: u16,
    pub st_mode: u16,
    pub st_nlink: i16,
    pub st_uid: i16,
    pub st_gid: i16,
    pub _pad0: u16,
    pub st_rdev: u32,
    pub st_size: i32,
    pub st_atime: i64,
    pub st_mtime: i64,
    pub st_ctime: i64,
}

#[repr(C)]
pub struct UcrtUtimbuf64 {
    pub actime: i64,
    pub modtime: i64,
}

fn last_linux_errno() -> i32 {
    unsafe { *libc::__errno_location() }
}

fn set_errno_from_linux() -> i32 {
    let e = linux_errno_to_ucrt(last_linux_errno());
    set_ucrt_errno(e);
    e
}

fn normalize_path_bytes(raw: &[u8]) -> Option<CString> {
    let stripped = raw.strip_prefix(br"\\?\").unwrap_or(raw);
    let mut out = Vec::with_capacity(stripped.len());
    for &b in stripped {
        if b == 0 {
            break;
        }
        out.push(if b == b'\\' { b'/' } else { b });
    }
    CString::new(out).ok()
}

unsafe fn narrow_path_to_cstring(path: *const c_char) -> Option<CString> {
    if path.is_null() {
        return None;
    }
    let bytes = unsafe { CStr::from_ptr(path) }.to_bytes();
    normalize_path_bytes(bytes)
}

unsafe fn read_utf16_slice<'a>(ptr: *const u16) -> &'a [u16] {
    if ptr.is_null() {
        return &[];
    }
    let mut len = 0usize;
    unsafe {
        while *ptr.add(len) != 0 {
            len += 1;
        }
        std::slice::from_raw_parts(ptr, len)
    }
}

unsafe fn wide_path_to_cstring(path: *const u16) -> Option<CString> {
    if path.is_null() {
        return None;
    }
    let slice = unsafe { read_utf16_slice(path) };
    let s = String::from_utf16_lossy(slice);
    normalize_path_bytes(s.as_bytes())
}

fn parse_fopen_mode(mode: &str) -> Option<(c_int, bool, bool, bool)> {
    let bytes = mode.as_bytes();
    let first = *bytes.first()?;
    let plus = bytes.contains(&b'+');
    let excl = bytes.contains(&b'x');
    let (mut flags, readable, writable, append) = match first {
        b'r' => {
            if plus {
                (libc::O_RDWR, true, true, false)
            } else {
                (libc::O_RDONLY, true, false, false)
            }
        }
        b'w' => {
            let base = if plus { libc::O_RDWR } else { libc::O_WRONLY };
            (base | libc::O_CREAT | libc::O_TRUNC, plus, true, false)
        }
        b'a' => {
            let base = if plus { libc::O_RDWR } else { libc::O_WRONLY };
            (base | libc::O_CREAT | libc::O_APPEND, plus, true, true)
        }
        _ => return None,
    };
    if excl {
        flags |= libc::O_EXCL;
    }
    Some((flags, readable, writable, append))
}

fn translate_win_open_flags(flags: i32) -> c_int {
    let mut out = match flags & 0x3 {
        WIN_O_WRONLY => libc::O_WRONLY,
        WIN_O_RDWR => libc::O_RDWR,
        _ => libc::O_RDONLY,
    };
    if flags & WIN_O_APPEND != 0 {
        out |= libc::O_APPEND;
    }
    if flags & WIN_O_CREAT != 0 {
        out |= libc::O_CREAT;
    }
    if flags & WIN_O_TRUNC != 0 {
        out |= libc::O_TRUNC;
    }
    if flags & WIN_O_EXCL != 0 {
        out |= libc::O_EXCL;
    }
    out
}

fn open_winfile_cstr(cpath: &CStr, mode: &str) -> Result<*mut WinFile, i32> {
    let Some((flags, readable, writable, append)) = parse_fopen_mode(mode) else {
        set_ucrt_errno(UCRT_EINVAL);
        return Err(UCRT_EINVAL);
    };
    let fd = unsafe { libc::open(cpath.as_ptr(), flags, 0o666) };
    if fd < 0 {
        return Err(set_errno_from_linux());
    }
    let wf = Box::new(WinFile::new_fd(fd, readable, writable, append));
    Ok(Box::into_raw(wf))
}

fn fill_stat64(st: &libc::stat64, out: &mut UcrtStat64) {
    out.st_dev = st.st_dev as u32;
    out.st_ino = st.st_ino as u16;
    out.st_mode = st.st_mode as u16;
    out.st_nlink = st.st_nlink as i16;
    out.st_uid = st.st_uid as i16;
    out.st_gid = st.st_gid as i16;
    out._pad0 = 0;
    out.st_rdev = st.st_rdev as u32;
    out._pad1 = 0;
    out.st_size = st.st_size;
    out.st_atime = st.st_atime;
    out.st_mtime = st.st_mtime;
    out.st_ctime = st.st_ctime;
}

fn fill_stat64i32(st: &libc::stat64, out: &mut UcrtStat64i32) {
    out.st_dev = st.st_dev as u32;
    out.st_ino = st.st_ino as u16;
    out.st_mode = st.st_mode as u16;
    out.st_nlink = st.st_nlink as i16;
    out.st_uid = st.st_uid as i16;
    out.st_gid = st.st_gid as i16;
    out._pad0 = 0;
    out.st_rdev = st.st_rdev as u32;
    out.st_size = st.st_size as i32;
    out.st_atime = st.st_atime;
    out.st_mtime = st.st_mtime;
    out.st_ctime = st.st_ctime;
}

struct VaList {
    ptr: *const u64,
}

impl VaList {
    fn new(ptr: *const u64) -> Self {
        Self { ptr }
    }

    unsafe fn next_u64(&mut self) -> u64 {
        if self.ptr.is_null() {
            return 0;
        }
        let v = unsafe { *self.ptr };
        self.ptr = unsafe { self.ptr.add(1) };
        v
    }

    unsafe fn next_i32(&mut self) -> i32 {
        unsafe { self.next_u64() as i32 }
    }

    unsafe fn next_f64(&mut self) -> f64 {
        f64::from_bits(unsafe { self.next_u64() })
    }
}

pub fn resolve(name: &str) -> Option<usize> {
    let addr = match name {
        "__acrt_iob_func" => __acrt_iob_func as *const () as usize,
        "__p__commode" => __p__commode as *const () as usize,
        "__stdio_common_vfprintf" => __stdio_common_vfprintf as *const () as usize,
        "__stdio_common_vfwprintf" => __stdio_common_vfwprintf as *const () as usize,
        "__stdio_common_vsnprintf_s" => __stdio_common_vsnprintf_s as *const () as usize,
        "__stdio_common_vsnwprintf_s" => __stdio_common_vsnwprintf_s as *const () as usize,
        "__stdio_common_vsprintf" => __stdio_common_vsprintf as *const () as usize,
        "__stdio_common_vsprintf_s" => __stdio_common_vsprintf_s as *const () as usize,
        "__stdio_common_vsscanf" => __stdio_common_vsscanf as *const () as usize,
        "__stdio_common_vswprintf" => __stdio_common_vswprintf as *const () as usize,
        "__stdio_common_vswprintf_s" => __stdio_common_vswprintf_s as *const () as usize,
        "__stdio_common_vswscanf" => __stdio_common_vswscanf as *const () as usize,
        "__stdio_common_vfscanf" => __stdio_common_vfscanf as *const () as usize,
        "_close" => _close as *const () as usize,
        "_fseeki64" => _fseeki64 as *const () as usize,
        "_ftelli64" => _ftelli64 as *const () as usize,
        "_get_stream_buffer_pointers" => _get_stream_buffer_pointers as *const () as usize,
        "_lock_file" => _lock_file as *const () as usize,
        "_lseeki64" => _lseeki64 as *const () as usize,
        "_open" => _open as *const () as usize,
        "_read" => _read as *const () as usize,
        "_set_fmode" => _set_fmode as *const () as usize,
        "_get_fmode" => _get_fmode as *const () as usize,
        "_unlock_file" => _unlock_file as *const () as usize,
        "_wfopen" => _wfopen as *const () as usize,
        "_wfopen_s" => _wfopen_s as *const () as usize,
        "_wfsopen" => _wfsopen as *const () as usize,
        "_wopen" => _wopen as *const () as usize,
        "_write" => _write as *const () as usize,
        "_wstat64" => _wstat64 as *const () as usize,
        "_wstat64i32" => _wstat64i32 as *const () as usize,
        "_stat64" => _stat64 as *const () as usize,
        "_stat64i32" => _stat64i32 as *const () as usize,
        "_fstat64" => _fstat64 as *const () as usize,
        "_wchmod" => _wchmod as *const () as usize,
        "_wutime64" => _wutime64 as *const () as usize,
        "_wremove" => _wremove as *const () as usize,
        "_fsopen" => _fsopen as *const () as usize,
        "freopen_s" => freopen_s as *const () as usize,
        "fclose" => fclose as *const () as usize,
        "feof" => feof as *const () as usize,
        "ferror" => ferror as *const () as usize,
        "clearerr" => clearerr as *const () as usize,
        "fflush" => fflush as *const () as usize,
        "fgetc" => fgetc as *const () as usize,
        "getc" => getc as *const () as usize,
        "fgetpos" => fgetpos as *const () as usize,
        "fopen" => fopen as *const () as usize,
        "fopen_s" => fopen_s as *const () as usize,
        "fputc" => fputc as *const () as usize,
        "putc" => putc as *const () as usize,
        "puts" => puts as *const () as usize,
        "putchar" => putchar as *const () as usize,
        "fgets" => fgets as *const () as usize,
        "fputs" => fputs as *const () as usize,
        "fread" => fread as *const () as usize,
        "fseek" => fseek as *const () as usize,
        "fsetpos" => fsetpos as *const () as usize,
        "ftell" => ftell as *const () as usize,
        "fwrite" => fwrite as *const () as usize,
        "remove" => remove as *const () as usize,
        "rename" => rename as *const () as usize,
        "_wrename" => _wrename as *const () as usize,
        "rewind" => rewind as *const () as usize,
        "setvbuf" => setvbuf as *const () as usize,
        "ungetc" => ungetc as *const () as usize,
        "_fileno" => _fileno as *const () as usize,
        "_open_osfhandle" => _open_osfhandle as *const () as usize,
        "_get_osfhandle" => _get_osfhandle as *const () as usize,
        "_access" => _access as *const () as usize,
        "_waccess" => _waccess as *const () as usize,
        "_mkdir" => _mkdir as *const () as usize,
        "_wmkdir" => _wmkdir as *const () as usize,
        "_rmdir" => _rmdir as *const () as usize,
        "_wrmdir" => _wrmdir as *const () as usize,
        "_getcwd" => _getcwd as *const () as usize,
        "_wgetcwd" => _wgetcwd as *const () as usize,
        "_chdir" => _chdir as *const () as usize,
        "_wchdir" => _wchdir as *const () as usize,
        "_fullpath" => _fullpath as *const () as usize,
        "_wfullpath" => _wfullpath as *const () as usize,
        "_splitpath_s" => _splitpath_s as *const () as usize,
        "_wsplitpath_s" => _wsplitpath_s as *const () as usize,
        "_makepath_s" => _makepath_s as *const () as usize,
        "_wmakepath_s" => _wmakepath_s as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
