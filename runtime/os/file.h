#pragma once
// The runtime's own files: caches, saves, logs, captures and diagnostics; the Reader that DirectStorage reads the
// title's archives with; and the conversions platform/file_system.cpp needs between the title's wide paths, the
// host's and std::filesystem. The title's file API itself is served by platform/file_system.cpp.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>

#include "os/wide.h"

#if defined(_WIN32)
#include <windows.h>
#else
#include <cctype>
#include <cerrno>
#include <fcntl.h>
#include <mutex>
#include <unordered_map>
#include <stdio.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace rt::os {

// std::fopen on a path (wide on Windows). Takes the C modes, "x" included.
inline std::FILE* open_file(const std::filesystem::path& path, const char* mode) {
#if defined(_WIN32)
    wchar_t wide[16] = {};
    for (int i = 0; i < 15 && mode[i]; ++i) wide[i] = wchar_t(mode[i]);
    std::FILE* f = nullptr;
    return _wfopen_s(&f, path.c_str(), wide) == 0 ? f : nullptr;
#else
    return std::fopen(path.c_str(), mode);
#endif
}

// One directory level; true when it exists afterwards.
inline bool make_dir(const std::filesystem::path& path) {
    std::error_code ec;
    std::filesystem::create_directory(path, ec);
    return std::filesystem::is_directory(path, ec);
}

// Renames `from` over `to` in one step, replacing a file there.
inline bool replace_file(const std::filesystem::path& from, const std::filesystem::path& to) {
#if defined(_WIN32)
    return MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_REPLACE_EXISTING) != 0;
#else
    return ::rename(from.c_str(), to.c_str()) == 0;
#endif
}

// Renames a file or directory where nothing exists yet, on disk before it returns.
inline bool rename_durable(const std::filesystem::path& from, const std::filesystem::path& to) {
#if defined(_WIN32)
    return MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_WRITE_THROUGH) != 0;
#else
    std::error_code ec;
    if (std::filesystem::exists(to, ec) || ::rename(from.c_str(), to.c_str()) != 0) return false;
    const int dir = ::open(to.parent_path().c_str(), O_RDONLY | O_DIRECTORY);
    if (dir < 0) return true;
    ::fsync(dir);
    ::close(dir);
    return true;
#endif
}

// Writes the whole file, replacing what was there, and flushes it to disk before it returns.
inline bool write_file_durable(const std::filesystem::path& path, const void* data, std::size_t size) {
    const auto* at = static_cast<const std::uint8_t*>(data);
#if defined(_WIN32)
    HANDLE h = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) return false;
    bool ok = true;
    while (ok && size) {
        DWORD wrote = 0;
        const DWORD chunk = static_cast<DWORD>(size < (std::size_t(1) << 30) ? size : (std::size_t(1) << 30));
        ok = WriteFile(h, at, chunk, &wrote, nullptr) && wrote == chunk;
        at += wrote;
        size -= wrote;
    }
    ok = ok && FlushFileBuffers(h);
    CloseHandle(h);
    return ok;
#else
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644);
    if (fd < 0) return false;
    bool ok = true;
    while (ok && size) {
        const ssize_t wrote = ::write(fd, at, size);
        ok = wrote > 0;
        if (ok) at += wrote, size -= std::size_t(wrote);
    }
    ok = ok && ::fsync(fd) == 0;
    ::close(fd);
    return ok;
#endif
}

// For fault handlers and other places where the C runtime's locks must not be taken.
inline void write_stderr(const char* text, std::size_t size) {
#if defined(_WIN32)
    DWORD written = 0;
    WriteFile(GetStdHandle(STD_ERROR_HANDLE), text, static_cast<DWORD>(size), &written, nullptr);
#else
    while (size) {
        const ssize_t n = ::write(2, text, size);
        if (n <= 0) return;
        text += n;
        size -= std::size_t(n);
    }
#endif
}

// A whole file mapped read-only; writers are kept out while it is mapped (Windows) or see a private copy (POSIX).
class MappedFile {
public:
    explicit MappedFile(const std::filesystem::path& path) {
        if (path.empty()) return;
#if defined(_WIN32)
        file_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) return;
        LARGE_INTEGER length{};
        if (!GetFileSizeEx(file_, &length) || length.QuadPart <= 0) return;
        const HANDLE mapping = CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping) return;
        data_ = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
        CloseHandle(mapping);
        if (data_) size_ = static_cast<std::size_t>(length.QuadPart);
#else
        const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return;
        struct stat st {};
        if (::fstat(fd, &st) == 0 && st.st_size > 0) {
            void* p = ::mmap(nullptr, std::size_t(st.st_size), PROT_READ, MAP_PRIVATE, fd, 0);
            if (p != MAP_FAILED) data_ = p, size_ = std::size_t(st.st_size);
        }
        ::close(fd);
#endif
    }
    ~MappedFile() {
#if defined(_WIN32)
        if (data_) UnmapViewOfFile(data_);
        if (file_ != INVALID_HANDLE_VALUE) CloseHandle(file_);
#else
        if (data_) ::munmap(data_, size_);
#endif
    }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const void* data() const { return data_; }
    std::size_t size() const { return size_; }

private:
    void* data_ = nullptr;
    std::size_t size_ = 0;
#if defined(_WIN32)
    HANDLE file_ = INVALID_HANDLE_VALUE;
#endif
};

// A path as the title's wide string, which is also what the host's Win32 file API takes (Windows' there, larp's
// natively): its native form on Windows, the UTF-16 of its UTF-8 bytes natively.
inline wstring wide_path(const std::filesystem::path& path) {
#if defined(_WIN32)
    return path.native();
#else
    return path.u16string();
#endif
}

// A title wide string as a path (std::filesystem converts UTF-16 to the native form).
inline std::filesystem::path path_of(wstring_view text) { return std::filesystem::path(wstring(text)); }

// A std::filesystem error as the Win32 error the title is told: the value itself on Windows, errno mapped natively.
inline std::uint32_t win32_error(const std::error_code& ec) {
    if (!ec) return 0;
#if defined(_WIN32)
    return static_cast<std::uint32_t>(ec.value());
#else
    switch (ec.value()) {
        case ENOENT: return 2;          // ERROR_FILE_NOT_FOUND
        case ENOTDIR: return 3;         // ERROR_PATH_NOT_FOUND
        case EACCES:
        case EPERM:
        case EROFS: return 5;           // ERROR_ACCESS_DENIED
        case ENOMEM: return 8;          // ERROR_NOT_ENOUGH_MEMORY
        case EBUSY: return 32;          // ERROR_SHARING_VIOLATION
        case EEXIST: return 183;        // ERROR_ALREADY_EXISTS
        case ENOSPC: return 112;        // ERROR_DISK_FULL
        case ENOTEMPTY: return 145;     // ERROR_DIR_NOT_EMPTY
        case EISDIR: return 5;          // ERROR_ACCESS_DENIED, as Windows opens a folder as a file
        case ENAMETOOLONG: return 206;  // ERROR_FILENAME_EXCED_RANGE
        case EINVAL: return 87;         // ERROR_INVALID_PARAMETER
        default: return 31;             // ERROR_GEN_FAILURE
    }
#endif
}

// Copies a file; 0 or the Win32 error. With `fail_if_exists` an existing destination is ERROR_FILE_EXISTS (80).
inline std::uint32_t copy_file(const std::filesystem::path& from, const std::filesystem::path& to,
                               bool fail_if_exists) {
#if defined(_WIN32)
    return CopyFileW(from.c_str(), to.c_str(), fail_if_exists) ? 0 : GetLastError();
#else
    std::error_code ec;
    if (fail_if_exists && std::filesystem::exists(to, ec)) return 80;
    std::filesystem::copy_file(from, to, std::filesystem::copy_options::overwrite_existing, ec);
    return win32_error(ec);
#endif
}

// `path` with each component that exists under `root` in another case spelled as on disk, as a Windows title expects
// of its names (Windows' own file system is case-insensitive, so there it is `path` unchanged). The components below
// the first one that exists in no case stay as given, so a path about to be created keeps the title's spelling.
// `immutable`: nothing under `root` changes while the process runs (the installed package), so its folders' listings
// are read once and kept; otherwise each lookup that misses the exact name lists the folder again.
inline std::filesystem::path existing_case(const std::filesystem::path& root, const std::filesystem::path& below,
                                           bool immutable) {
#if defined(_WIN32)
    (void)immutable;
    return root / below;
#else
    std::filesystem::path at = root / below;
    std::error_code ec;
    if (std::filesystem::exists(at, ec)) return at;
    static std::mutex mutex;
    static std::unordered_map<std::string, std::unordered_map<std::string, std::string>> listings;  // immutable only
    const auto fold = [](std::string s) {
        for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
        return s;
    };
    at = root;
    auto it = below.begin();
    for (; it != below.end(); ++it) {
        const std::filesystem::path exact = at / *it;
        if (std::filesystem::exists(exact, ec)) {
            at = exact;
            continue;
        }
        const std::string want = fold(it->string());
        std::string found;
        if (immutable) {
            std::lock_guard lock(mutex);
            auto [entry, fresh] = listings.try_emplace(at.string());
            if (fresh)
                for (const auto& e : std::filesystem::directory_iterator(at, ec))
                    entry->second.emplace(fold(e.path().filename().string()), e.path().filename().string());
            if (const auto hit = entry->second.find(want); hit != entry->second.end()) found = hit->second;
        } else {
            for (const auto& e : std::filesystem::directory_iterator(at, ec))
                if (fold(e.path().filename().string()) == want) {
                    found = e.path().filename().string();
                    break;
                }
        }
        if (found.empty()) break;
        at /= found;
    }
    for (; it != below.end(); ++it) at /= *it;
    return at;
#endif
}

// A file read at offsets from several threads at once (DirectStorage's archives): no shared position and no lock.
// Windows: a handle read with an OVERLAPPED offset; natively an fd read with pread, or through os/io_ring.h.
class Reader {
public:
    enum class Status { ok, end_of_file, access, failed };
    struct Result {
        Status status = Status::failed;
        std::uint32_t bytes = 0;  // read by this call (it may read fewer than asked)
        std::uint32_t error = 0;  // the Win32 error when failed
    };

    Reader() = default;
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    ~Reader() { close(); }

    // Opens for reading, sharing reads; false with error() set on failure. `random_access`: tell the kernel the reads
    // are scattered, so it reads ahead nothing (natively; Windows ignores it).
    bool open(const std::filesystem::path& path, bool random_access = false) {
        close();
#if defined(_WIN32)
        (void)random_access;
        handle_ = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle_ == INVALID_HANDLE_VALUE) {
            error_ = GetLastError();
            return false;
        }
        LARGE_INTEGER length{};
        if (GetFileSizeEx(handle_, &length)) size_ = static_cast<std::uint64_t>(length.QuadPart);
#else
        fd_ = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_ < 0) {
            error_ = win32_error(std::error_code(errno, std::generic_category()));
            return false;
        }
        struct stat st {};
        if (::fstat(fd_, &st) == 0) size_ = static_cast<std::uint64_t>(st.st_size);
        if (random_access) ::posix_fadvise(fd_, 0, 0, POSIX_FADV_RANDOM);
#endif
        return true;
    }

    void close() {
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE) CloseHandle(handle_);
        handle_ = INVALID_HANDLE_VALUE;
#else
        if (fd_ >= 0) ::close(fd_);
        fd_ = -1;
#endif
        size_ = UINT64_MAX;
    }

    bool is_open() const {
#if defined(_WIN32)
        return handle_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }
    std::uint32_t error() const { return error_; }
    std::uint64_t size() const { return size_; }  // UINT64_MAX when unknown
#if !defined(_WIN32)
    int fd() const { return fd_; }
#endif

    // One read of up to `size` bytes at `offset` into `out`.
    Result read_at(std::uint64_t offset, void* out, std::uint32_t size) const {
        Result r;
#if defined(_WIN32)
        OVERLAPPED at{};
        at.Offset = static_cast<DWORD>(offset);
        at.OffsetHigh = static_cast<DWORD>(offset >> 32);
        DWORD got = 0;
        if (!ReadFile(handle_, out, size, &got, &at)) {
            r.error = GetLastError();
            r.status = r.error == ERROR_NOACCESS || r.error == ERROR_INVALID_USER_BUFFER ? Status::access
                       : r.error == ERROR_HANDLE_EOF                                     ? Status::end_of_file
                                                                                         : Status::failed;
            return r;
        }
        r.bytes = got;
#else
        ssize_t got;
        do got = ::pread(fd_, out, size, static_cast<off_t>(offset));
        while (got < 0 && errno == EINTR);
        if (got < 0) {
            r.status = errno == EFAULT ? Status::access : Status::failed;
            const std::error_code ec(errno, std::generic_category());
            r.error = errno == EFAULT ? 998u /* ERROR_NOACCESS */ : win32_error(ec);
            return r;
        }
        r.bytes = static_cast<std::uint32_t>(got);
#endif
        r.status = r.bytes == 0 && size != 0 ? Status::end_of_file : Status::ok;
        return r;
    }

private:
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    std::uint64_t size_ = UINT64_MAX;
    std::uint32_t error_ = 0;
};

}  // namespace rt::os
