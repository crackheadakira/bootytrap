#pragma once
// File reads in flight without a thread each: io_uring natively (os/native/io_ring.cpp). A thread pool that reads
// with pread keeps as many reads in flight as it has threads; a ring keeps up to its depth, which is what a cold NVMe
// needs for scattered reads. Windows has none here (available() is false) and callers keep their pread path.

#include <cstdint>
#include <functional>

#include "os/file.h"

namespace rt::os::io_ring {

// Called on the ring's own thread when a read ends: the bytes read (the whole request unless the file ended), or a
// negative errno. It should only hand the result on: every other read waits behind it.
using Done = std::function<void(std::int64_t result)>;

#if defined(_WIN32)
inline bool start(unsigned) { return false; }
inline bool available() { return false; }
inline void read(const Reader&, std::uint64_t, void*, std::uint32_t, int, Done done) { done(-38 /* ENOSYS */); }
#else
// Starts the ring with `depth` reads in flight at most; false when the kernel refuses (io_uring off in
// /proc/sys/kernel/io_uring_disabled, or too old), and callers keep their pread path. Once.
bool start(unsigned depth);
bool available();
// Queues a read of `size` bytes at `offset` of `file` into `out`. `priority` orders queued reads (higher first,
// DirectStorage's -1..2) while the ring is full. `file` and `out` must stay valid until `done` runs.
void read(const Reader& file, std::uint64_t offset, void* out, std::uint32_t size, int priority, Done done);
#endif

}  // namespace rt::os::io_ring
