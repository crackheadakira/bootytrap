#pragma once
// The runtime's own files: caches, saves, logs, captures and diagnostics. The title's file API is served by
// platform/file_system.cpp, not by these.

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <string>
#include <system_error>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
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

}  // namespace rt::os
