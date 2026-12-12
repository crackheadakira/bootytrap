use std::ffi::{CStr, CString, c_char, c_void};
use std::fs::{File, Metadata, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};

use larp_loader::linux::teb::set_last_error;

use crate::handles::{self, INVALID_HANDLE_VALUE};

const WIN_EPOCH_DIFF_SECS: i64 = 11_644_473_600;
const TICKS_PER_SEC: i64 = 10_000_000;

const ERROR_SUCCESS: u32 = 0;
const ERROR_FILE_NOT_FOUND: u32 = 2;
const ERROR_PATH_NOT_FOUND: u32 = 3;
const ERROR_ACCESS_DENIED: u32 = 5;
const ERROR_INVALID_HANDLE: u32 = 6;
const ERROR_NO_MORE_FILES: u32 = 18;
const ERROR_SHARING_VIOLATION: u32 = 32;
const ERROR_HANDLE_EOF: u32 = 38;
const ERROR_FILE_EXISTS: u32 = 80;
const ERROR_INVALID_PARAMETER: u32 = 87;
const ERROR_BROKEN_PIPE: u32 = 109;
const ERROR_INSUFFICIENT_BUFFER: u32 = 122;
const ERROR_DIR_NOT_EMPTY: u32 = 145;
const ERROR_ALREADY_EXISTS: u32 = 183;
const ERROR_MORE_DATA: u32 = 234;

const GENERIC_WRITE: u32 = 0x4000_0000;
const GENERIC_READ: u32 = 0x8000_0000;
const GENERIC_ALL: u32 = 0x1000_0000;
const FILE_APPEND_DATA: u32 = 0x0000_0004;
const FILE_WRITE_DATA: u32 = 0x0000_0002;
const FILE_READ_DATA: u32 = 0x0000_0001;

const CREATE_NEW: u32 = 1;
const CREATE_ALWAYS: u32 = 2;
const OPEN_EXISTING: u32 = 3;
const OPEN_ALWAYS: u32 = 4;
const TRUNCATE_EXISTING: u32 = 5;

const FILE_ATTRIBUTE_READONLY: u32 = 0x0000_0001;
const FILE_ATTRIBUTE_HIDDEN: u32 = 0x0000_0002;
const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
const FILE_ATTRIBUTE_ARCHIVE: u32 = 0x0000_0020;
const FILE_ATTRIBUTE_NORMAL: u32 = 0x0000_0080;
const INVALID_FILE_ATTRIBUTES: u32 = 0xFFFF_FFFF;

const FILE_FLAG_DELETE_ON_CLOSE: u32 = 0x0400_0000;

const FILE_BEGIN: u32 = 0;
const FILE_CURRENT: u32 = 1;
const FILE_END: u32 = 2;

const FILE_TYPE_UNKNOWN: u32 = 0x0000;
const FILE_TYPE_DISK: u32 = 0x0001;
const FILE_TYPE_CHAR: u32 = 0x0002;
const FILE_TYPE_PIPE: u32 = 0x0003;

const STD_INPUT_HANDLE: u32 = (-10i32) as u32;
const STD_OUTPUT_HANDLE: u32 = (-11i32) as u32;
const STD_ERROR_HANDLE: u32 = (-12i32) as u32;

const STDIN_SENTINEL: usize = 0x10;
const STDOUT_SENTINEL: usize = 0x14;
const STDERR_SENTINEL: usize = 0x18;

const MOVEFILE_REPLACE_EXISTING: u32 = 0x1;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct FileTime {
    pub low_date_time: u32,
    pub high_date_time: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Win32FileAttributeData {
    file_attributes: u32,
    creation_time: FileTime,
    last_access_time: FileTime,
    last_write_time: FileTime,
    file_size_high: u32,
    file_size_low: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Win32FindDataW {
    file_attributes: u32,
    creation_time: FileTime,
    last_access_time: FileTime,
    last_write_time: FileTime,
    file_size_high: u32,
    file_size_low: u32,
    reserved0: u32,
    reserved1: u32,
    file_name: [u16; 260],
    alternate_file_name: [u16; 14],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Win32FindDataA {
    file_attributes: u32,
    creation_time: FileTime,
    last_access_time: FileTime,
    last_write_time: FileTime,
    file_size_high: u32,
    file_size_low: u32,
    reserved0: u32,
    reserved1: u32,
    file_name: [u8; 260],
    alternate_file_name: [u8; 14],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ByHandleFileInformation {
    file_attributes: u32,
    creation_time: FileTime,
    last_access_time: FileTime,
    last_write_time: FileTime,
    volume_serial_number: u32,
    file_size_high: u32,
    file_size_low: u32,
    number_of_links: u32,
    file_index_high: u32,
    file_index_low: u32,
}

#[repr(C)]
struct Overlapped {
    internal: usize,
    internal_high: usize,
    offset: u32,
    offset_high: u32,
    h_event: *mut c_void,
}

#[repr(C)]
struct CreateFile2ExtendedParameters {
    size: u32,
    file_attributes: u32,
    file_flags: u32,
    security_qos_flags: u32,
    security_attributes: *mut c_void,
    template_file: *mut c_void,
}

struct FileObject {
    file: File,
    path: PathBuf,
    is_dir: bool,
    is_pipe: bool,
    delete_on_close: bool,
}

impl Drop for FileObject {
    fn drop(&mut self) {
        if self.delete_on_close && !self.path.as_os_str().is_empty() {
            let _ = if self.is_dir {
                std::fs::remove_dir(&self.path)
            } else {
                std::fs::remove_file(&self.path)
            };
        }
    }
}

pub(crate) fn dup_file_fd_and_size(handle: usize) -> Option<(libc::c_int, u64)> {
    let arc = handles::get_custom::<Mutex<FileObject>>(handle)?;
    let obj = arc.lock().unwrap_or_else(|e| e.into_inner());
    let size = obj.file.metadata().ok()?.len();
    let dup = unsafe { libc::fcntl(obj.file.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) };
    if dup < 0 {
        return None;
    }
    Some((dup, size))
}

struct FindEntry {
    name: String,
    meta: Metadata,
}

struct FindState {
    entries: Vec<FindEntry>,
    index: usize,
}

mod support;
pub use support::*;
mod file_io;
use file_io::*;
mod file_ops;
use file_ops::*;
mod paths;
use paths::*;
mod console_pipe;
use console_pipe::*;

pub fn resolve(name: &str) -> Option<usize> {
    let addr: usize = match name {
        "CreateDirectoryW" => create_directory_w as *const () as usize,
        "CreateDirectoryA" => create_directory_a as *const () as usize,
        "CreateFile2" => create_file2 as *const () as usize,
        "CreateFileA" => create_file_a as *const () as usize,
        "CreateFileW" => create_file_w as *const () as usize,
        "CreatePipe" => create_pipe as *const () as usize,
        "DeleteFileA" => delete_file_a as *const () as usize,
        "DeleteFileW" => delete_file_w as *const () as usize,
        "FileTimeToLocalFileTime" => file_time_to_local_file_time as *const () as usize,
        "FindClose" => find_close as *const () as usize,
        "FindFirstFileA" => find_first_file_a as *const () as usize,
        "FindFirstFileExW" => find_first_file_ex_w as *const () as usize,
        "FindFirstFileW" => find_first_file_w as *const () as usize,
        "FindNextFileA" => find_next_file_a as *const () as usize,
        "FindNextFileW" => find_next_file_w as *const () as usize,
        "FlushFileBuffers" => flush_file_buffers as *const () as usize,
        "GetDiskFreeSpaceExW" => get_disk_free_space_ex_w as *const () as usize,
        "GetDiskFreeSpaceW" => get_disk_free_space_w as *const () as usize,
        "GetFileAttributesA" => get_file_attributes_a as *const () as usize,
        "GetFileAttributesExW" => get_file_attributes_ex_w as *const () as usize,
        "GetFileAttributesW" => get_file_attributes_w as *const () as usize,
        "GetFileInformationByHandle" => get_file_information_by_handle as *const () as usize,
        "GetFileInformationByHandleEx" => get_file_information_by_handle_ex as *const () as usize,
        "GetFileSize" => get_file_size as *const () as usize,
        "GetFileSizeEx" => get_file_size_ex as *const () as usize,
        "GetFileTime" => get_file_time as *const () as usize,
        "GetFileType" => get_file_type as *const () as usize,
        "GetFinalPathNameByHandleW" => get_final_path_name_by_handle_w as *const () as usize,
        "GetFullPathNameA" => get_full_path_name_a as *const () as usize,
        "GetFullPathNameW" => get_full_path_name_w as *const () as usize,
        "GetStdHandle" => get_std_handle as *const () as usize,
        "GetTempPathA" => get_temp_path_a as *const () as usize,
        "GetTempPathW" => get_temp_path_w as *const () as usize,
        "LocalFileTimeToFileTime" => local_file_time_to_file_time as *const () as usize,
        "MoveFileExA" => move_file_ex_a as *const () as usize,
        "MoveFileExW" => move_file_ex_w as *const () as usize,
        "MoveFileW" => move_file_w as *const () as usize,
        "PeekNamedPipe" => peek_named_pipe as *const () as usize,
        "ReadFile" => read_file as *const () as usize,
        "RemoveDirectoryA" => remove_directory_a as *const () as usize,
        "RemoveDirectoryW" => remove_directory_w as *const () as usize,
        "SetCurrentDirectoryA" => set_current_directory_a as *const () as usize,
        "SetCurrentDirectoryW" => set_current_directory_w as *const () as usize,
        "SetEndOfFile" => set_end_of_file as *const () as usize,
        "SetFileAttributesW" => set_file_attributes_w as *const () as usize,
        "SetFilePointer" => set_file_pointer as *const () as usize,
        "SetFilePointerEx" => set_file_pointer_ex as *const () as usize,
        "SetFileTime" => set_file_time as *const () as usize,
        "SetNamedPipeHandleState" => set_named_pipe_handle_state as *const () as usize,
        "WaitNamedPipeW" => wait_named_pipe_w as *const () as usize,
        "WriteConsoleA" => write_console_a as *const () as usize,
        "WriteConsoleW" => write_console_w as *const () as usize,
        "WriteFile" => write_file as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
