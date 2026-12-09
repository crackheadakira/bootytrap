// Console (GDK) file paths for a mapped title.
//
// A title's file API sees the console's drives: "GAME:\\data\\shaders\\x.sps" is a file inside the installed game
// folder. ivall/xcl (GPL-2.0-only; facts only here) documents for Xbox Series GDK titles that GAME: names the game
// folder and that writes go to a writable overlay rather than to the package, which is read-only. bootytrap does the
// same:
//   GAME:<rest>    a read opens the overlay copy when one exists, else <game dir>\<rest>;
//                  an open that can write opens <overlay dir>\<rest>, copying the package file there first when the
//                  disposition keeps its contents, so the package is never modified;
//                  a delete leaves a marker in the overlay instead of removing a package file.
//   anything else  is a host path and is passed through unchanged.
// A GAME: path that climbs above the root with ".." or names another drive is refused with ERROR_INVALID_NAME.
//
// The shims that use this live in file_system.cpp: CreateFile*, FindFirstFile*/FindNextFile*/FindClose,
// GetFileAttributes*/GetFileAttributesEx*, DeleteFile*, CreateDirectory*/RemoveDirectory*, MoveFile*/MoveFileEx*,
// CopyFile*/CopyFileEx*/CopyFile2 and SetFileAttributes* (the rules for each are in docs/runtime_imports.md).
#pragma once

#include <cstdint>
#include <filesystem>

#include "os/wide.h"

namespace rt::fs {

inline constexpr rt::os::wchar kPersistentStorageDir[] = RT_W(".bootytrap-persistent");

// Sets the roots. main.cpp calls this once, before anything is mapped; the test calls it per case. The overlay is
// created on the first write, not here.
void configure(const std::filesystem::path& game_dir, const std::filesystem::path& overlay_dir);

std::filesystem::path game_dir();
std::filesystem::path overlay_dir();

// The host file a read-only open of the title's `path` reaches, by the rules above (the overlay copy, else the package
// unless deleted; a host path as it is): what DirectStorage opens its own reader on. False with the Win32 error.
bool resolve_read(const rt::os::wchar* path, std::filesystem::path& host, std::uint32_t& error);

// For tests: true makes the CopyFile2 shim use its CopyFileExW fallback even where the host has CopyFile2, so the
// path Wine 9 takes can be checked on Windows. Off by default; main.cpp never sets it.
void force_copy_file2_fallback(bool force);

}  // namespace rt::fs
