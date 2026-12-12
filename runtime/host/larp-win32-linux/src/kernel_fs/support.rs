use super::*;

pub fn unix_to_filetime(secs: i64, nanos: i64) -> FileTime {
    let total = (secs.saturating_add(WIN_EPOCH_DIFF_SECS) as i128)
        .saturating_mul(TICKS_PER_SEC as i128)
        .saturating_add((nanos / 100) as i128);
    let ticks = total.max(0) as u64;
    FileTime {
        low_date_time: ticks as u32,
        high_date_time: (ticks >> 32) as u32,
    }
}

pub fn filetime_to_u64(ft: FileTime) -> u64 {
    ((ft.high_date_time as u64) << 32) | (ft.low_date_time as u64)
}

pub fn u64_to_filetime(ticks: u64) -> FileTime {
    FileTime {
        low_date_time: ticks as u32,
        high_date_time: (ticks >> 32) as u32,
    }
}

pub fn filetime_to_unix(ft: FileTime) -> (i64, i64) {
    let ticks = filetime_to_u64(ft) as i128;
    let unix_ticks = ticks - (WIN_EPOCH_DIFF_SECS as i128) * (TICKS_PER_SEC as i128);
    let secs = unix_ticks.div_euclid(TICKS_PER_SEC as i128) as i64;
    let rem = unix_ticks.rem_euclid(TICKS_PER_SEC as i128) as i64;
    (secs, rem * 100)
}

pub(super) fn local_tz_offset_secs() -> i64 {
    unsafe {
        let now = libc::time(std::ptr::null_mut());
        let mut tm: libc::tm = std::mem::zeroed();
        if libc::localtime_r(&now, &mut tm).is_null() {
            0
        } else {
            tm.tm_gmtoff
        }
    }
}

pub fn io_err_to_win32(err: &std::io::Error) -> u32 {
    match err.raw_os_error() {
        Some(libc::ENOENT) => ERROR_FILE_NOT_FOUND,
        Some(libc::ENOTDIR) => ERROR_PATH_NOT_FOUND,
        Some(libc::EACCES | libc::EPERM | libc::EROFS) => ERROR_ACCESS_DENIED,
        Some(libc::EEXIST) => ERROR_ALREADY_EXISTS,
        Some(libc::EINVAL) => ERROR_INVALID_PARAMETER,
        Some(libc::ENOTEMPTY) => ERROR_DIR_NOT_EMPTY,
        Some(libc::EPIPE) => ERROR_BROKEN_PIPE,
        Some(libc::EBADF) => ERROR_INVALID_HANDLE,
        Some(libc::ETXTBSY) => ERROR_SHARING_VIOLATION,
        _ => match err.kind() {
            std::io::ErrorKind::NotFound => ERROR_FILE_NOT_FOUND,
            std::io::ErrorKind::PermissionDenied => ERROR_ACCESS_DENIED,
            std::io::ErrorKind::AlreadyExists => ERROR_ALREADY_EXISTS,
            std::io::ErrorKind::InvalidInput => ERROR_INVALID_PARAMETER,
            std::io::ErrorKind::BrokenPipe => ERROR_BROKEN_PIPE,
            _ => ERROR_ACCESS_DENIED,
        },
    }
}

pub(super) fn set_io_err(err: &std::io::Error) {
    set_last_error(io_err_to_win32(err));
}

pub(super) unsafe fn utf16_to_string(ptr: *const u16) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    let mut len = 0usize;
    unsafe {
        while *ptr.add(len) != 0 {
            len += 1;
        }
        let slice = std::slice::from_raw_parts(ptr, len);
        Some(String::from_utf16_lossy(slice))
    }
}

pub(super) unsafe fn cstr_to_string(ptr: *const c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    unsafe { Some(CStr::from_ptr(ptr).to_string_lossy().into_owned()) }
}

pub(super) fn normalize_raw_path(raw: &str) -> PathBuf {
    let mut s = raw.replace('\\', "/");
    if let Some(rest) = s.strip_prefix("//?/UNC/") {
        s = format!("//{rest}");
    } else if let Some(rest) = s.strip_prefix("//?/") {
        s = rest.to_owned();
    } else if let Some(rest) = s.strip_prefix("/??/") {
        s = rest.to_owned();
    }
    if s.len() >= 2 && s.as_bytes()[1] == b':' && s.as_bytes()[0].is_ascii_alphabetic() {
        let rest = &s[2..];
        if rest.is_empty() {
            s = "/".to_owned();
        } else if rest.starts_with('/') {
            s = rest.to_owned();
        } else {
            s = format!("/{rest}");
        }
    }
    PathBuf::from(s)
}

pub fn resolve_case_insensitive(path: &Path) -> PathBuf {
    if path.exists() {
        return path.to_path_buf();
    }
    let mut current = PathBuf::new();
    let mut components = path.components().peekable();
    while let Some(comp) = components.next() {
        match comp {
            Component::RootDir => current.push("/"),
            Component::CurDir => {
                if current.as_os_str().is_empty() {
                    current.push(".");
                }
            }
            Component::ParentDir => current.push(".."),
            Component::Prefix(p) => current.push(p.as_os_str()),
            Component::Normal(part) => {
                let candidate = current.join(part);
                if candidate.exists() {
                    current = candidate;
                    continue;
                }
                let dir_to_read = if current.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    current.as_path()
                };
                let target_lower = part.to_string_lossy().to_ascii_lowercase();
                let mut matched = None;
                if let Ok(rd) = std::fs::read_dir(dir_to_read) {
                    for entry in rd.flatten() {
                        if entry.file_name().to_string_lossy().to_ascii_lowercase() == target_lower
                        {
                            matched = Some(entry.path());
                            break;
                        }
                    }
                }
                if let Some(found) = matched {
                    current = found;
                } else {
                    current = candidate;
                    for rem in components {
                        current.push(rem.as_os_str());
                    }
                    break;
                }
            }
        }
    }
    current
}

pub(super) fn resolve_path_for_open(raw: &str, must_exist: bool) -> PathBuf {
    let norm = normalize_raw_path(raw);
    if norm.exists() {
        return norm;
    }
    if must_exist {
        return resolve_case_insensitive(&norm);
    }
    if let (Some(parent), Some(name)) = (norm.parent(), norm.file_name()) {
        let resolved_parent = if parent.as_os_str().is_empty() {
            PathBuf::new()
        } else {
            resolve_case_insensitive(parent)
        };
        let exact = resolved_parent.join(name);
        if exact.exists() {
            return exact;
        }
        let target_lower = name.to_string_lossy().to_ascii_lowercase();
        if let Ok(rd) = std::fs::read_dir(if resolved_parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            resolved_parent.as_path()
        }) {
            for entry in rd.flatten() {
                if entry.file_name().to_string_lossy().to_ascii_lowercase() == target_lower {
                    return entry.path();
                }
            }
        }
        exact
    } else {
        norm
    }
}

pub(super) fn meta_to_attributes(meta: &Metadata, name: Option<&str>) -> u32 {
    let mut attrs = 0u32;
    if meta.is_dir() {
        attrs |= FILE_ATTRIBUTE_DIRECTORY;
    } else {
        attrs |= FILE_ATTRIBUTE_ARCHIVE;
    }
    if meta.permissions().readonly() {
        attrs |= FILE_ATTRIBUTE_READONLY;
    }
    if let Some(n) = name {
        if n.starts_with('.') && n != "." && n != ".." {
            attrs |= FILE_ATTRIBUTE_HIDDEN;
        }
    }
    if attrs == 0 {
        FILE_ATTRIBUTE_NORMAL
    } else {
        attrs
    }
}

pub(super) fn meta_times(meta: &Metadata) -> (FileTime, FileTime, FileTime) {
    let atime = unix_to_filetime(meta.atime(), meta.atime_nsec());
    let mtime = unix_to_filetime(meta.mtime(), meta.mtime_nsec());
    let ctime = unix_to_filetime(meta.ctime(), meta.ctime_nsec());
    (ctime, atime, mtime)
}

pub(super) fn win_glob_match(pattern: &str, name: &str) -> bool {
    if pattern == "*" || pattern == "*.*" {
        return true;
    }
    let p: Vec<char> = pattern.to_ascii_lowercase().chars().collect();
    let s: Vec<char> = name.to_ascii_lowercase().chars().collect();
    let (mut pi, mut si) = (0usize, 0usize);
    let (mut star_p, mut star_s) = (None, 0usize);
    while si < s.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == s[si]) {
            pi += 1;
            si += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star_p = Some(pi);
            star_s = si;
            pi += 1;
        } else if let Some(sp) = star_p {
            pi = sp + 1;
            star_s += 1;
            si = star_s;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

pub(super) fn write_utf16_fixed<const N: usize>(dst: &mut [u16; N], s: &str) {
    dst.fill(0);
    for (slot, unit) in dst.iter_mut().take(N - 1).zip(s.encode_utf16()) {
        *slot = unit;
    }
}

pub(super) fn write_ascii_fixed<const N: usize>(dst: &mut [u8; N], s: &str) {
    dst.fill(0);
    for (slot, &b) in dst.iter_mut().take(N - 1).zip(s.as_bytes()) {
        *slot = b;
    }
}

pub(super) fn fill_find_data_w(entry: &FindEntry, out: &mut Win32FindDataW) {
    let (ctime, atime, mtime) = meta_times(&entry.meta);
    let size = if entry.meta.is_dir() {
        0
    } else {
        entry.meta.len()
    };
    out.file_attributes = meta_to_attributes(&entry.meta, Some(&entry.name));
    out.creation_time = ctime;
    out.last_access_time = atime;
    out.last_write_time = mtime;
    out.file_size_high = (size >> 32) as u32;
    out.file_size_low = size as u32;
    out.reserved0 = 0;
    out.reserved1 = 0;
    write_utf16_fixed(&mut out.file_name, &entry.name);
    out.alternate_file_name.fill(0);
}

pub(super) fn fill_find_data_a(entry: &FindEntry, out: &mut Win32FindDataA) {
    let (ctime, atime, mtime) = meta_times(&entry.meta);
    let size = if entry.meta.is_dir() {
        0
    } else {
        entry.meta.len()
    };
    out.file_attributes = meta_to_attributes(&entry.meta, Some(&entry.name));
    out.creation_time = ctime;
    out.last_access_time = atime;
    out.last_write_time = mtime;
    out.file_size_high = (size >> 32) as u32;
    out.file_size_low = size as u32;
    out.reserved0 = 0;
    out.reserved1 = 0;
    write_ascii_fixed(&mut out.file_name, &entry.name);
    out.alternate_file_name.fill(0);
}

pub(super) fn create_file_impl(
    raw_path: &str,
    desired_access: u32,
    creation_disposition: u32,
    flags_and_attributes: u32,
) -> *mut c_void {
    let must_exist = matches!(creation_disposition, OPEN_EXISTING | TRUNCATE_EXISTING);
    let path = resolve_path_for_open(raw_path, must_exist);
    let already_exists = path.exists();

    if already_exists && path.is_dir() {
        match File::open(&path) {
            Ok(file) => {
                set_last_error(ERROR_SUCCESS);
                return handles::insert_custom(Arc::new(Mutex::new(FileObject {
                    file,
                    path,
                    is_dir: true,
                    is_pipe: false,
                    delete_on_close: (flags_and_attributes & FILE_FLAG_DELETE_ON_CLOSE) != 0,
                }))) as *mut c_void;
            }
            Err(e) => {
                set_io_err(&e);
                return INVALID_HANDLE_VALUE as *mut c_void;
            }
        }
    }

    let want_write =
        (desired_access & (GENERIC_WRITE | GENERIC_ALL | FILE_WRITE_DATA | FILE_APPEND_DATA)) != 0;
    let want_read =
        (desired_access & (GENERIC_READ | GENERIC_ALL | FILE_READ_DATA)) != 0 || !want_write;
    let want_append = (desired_access & FILE_APPEND_DATA) != 0
        && (desired_access & (GENERIC_WRITE | FILE_WRITE_DATA)) == 0;

    let mut opts = OpenOptions::new();
    opts.read(want_read);
    if want_append {
        opts.append(true);
    } else if want_write {
        opts.write(true);
    }

    match creation_disposition {
        CREATE_NEW => {
            opts.write(true).create_new(true);
        }
        CREATE_ALWAYS => {
            opts.write(true).create(true).truncate(true);
        }
        OPEN_EXISTING => {}
        OPEN_ALWAYS => {
            opts.create(true);
            if !want_write {
                opts.write(true);
            }
        }
        TRUNCATE_EXISTING => {
            if !already_exists {
                set_last_error(ERROR_FILE_NOT_FOUND);
                return INVALID_HANDLE_VALUE as *mut c_void;
            }
            opts.write(true).truncate(true);
        }
        _ => {
            set_last_error(ERROR_INVALID_PARAMETER);
            return INVALID_HANDLE_VALUE as *mut c_void;
        }
    }

    match opts.open(&path) {
        Ok(file) => {
            let err =
                if already_exists && matches!(creation_disposition, CREATE_ALWAYS | OPEN_ALWAYS) {
                    ERROR_ALREADY_EXISTS
                } else {
                    ERROR_SUCCESS
                };
            set_last_error(err);
            handles::insert_custom(Arc::new(Mutex::new(FileObject {
                file,
                path,
                is_dir: false,
                is_pipe: false,
                delete_on_close: (flags_and_attributes & FILE_FLAG_DELETE_ON_CLOSE) != 0,
            }))) as *mut c_void
        }
        Err(e) => {
            set_io_err(&e);
            INVALID_HANDLE_VALUE as *mut c_void
        }
    }
}

pub(super) fn find_first_impl(raw_pattern: &str) -> Result<FindState, u32> {
    let norm = normalize_raw_path(raw_pattern);
    let (dir_part, glob) = match (norm.parent(), norm.file_name()) {
        (Some(p), Some(f)) => (
            if p.as_os_str().is_empty() {
                PathBuf::from(".")
            } else {
                resolve_case_insensitive(p)
            },
            f.to_string_lossy().into_owned(),
        ),
        _ => (PathBuf::from("."), "*".to_owned()),
    };

    let rd = std::fs::read_dir(&dir_part).map_err(|e| io_err_to_win32(&e))?;
    let mut entries = Vec::new();
    for item in rd.flatten() {
        let name = item.file_name().to_string_lossy().into_owned();
        if win_glob_match(&glob, &name) {
            if let Ok(meta) = item.metadata() {
                entries.push(FindEntry { name, meta });
            }
        }
    }
    if entries.is_empty() {
        return Err(ERROR_FILE_NOT_FOUND);
    }
    entries.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(FindState { entries, index: 0 })
}

pub(super) fn std_fd_for_handle(h: *mut c_void) -> Option<i32> {
    match h as usize {
        STDIN_SENTINEL => Some(libc::STDIN_FILENO),
        STDOUT_SENTINEL => Some(libc::STDOUT_FILENO),
        STDERR_SENTINEL => Some(libc::STDERR_FILENO),
        _ => None,
    }
}
