// io_uring for os/io_ring.h. One ring and one thread: the thread moves queued reads into the ring while fewer than
// `depth` are in flight, submits, and reaps completions; a short read (rare on a regular file before its end) goes back
// in for the rest. New reads wake the thread through an eventfd the ring polls (multishot), so it never sleeps on a
// timer.
#include "os/io_ring.h"

#include <liburing.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <deque>
#include <mutex>
#include <thread>

#include "core/log.h"
#include "os/thread.h"

namespace rt::os::io_ring {
namespace {

struct Op {
    int fd;
    std::uint64_t offset;
    std::uint8_t* out;
    std::uint32_t size, done = 0;
    Done finished;
};

constexpr std::uint64_t kWake = 1;  // user_data of the eventfd poll; ops are pointers, never 1
constexpr int kLevels = 4;          // priorities -1..2

struct Ring {
    io_uring ring{};
    int wake_fd = -1;
    unsigned depth = 0, in_flight = 0;  // in_flight: the ring thread's own
    std::mutex mutex;
    std::array<std::deque<Op*>, kLevels> queued;  // under mutex
    std::atomic<bool> sleeping{false};
};

Ring* g_ring = nullptr;
std::once_flag g_once;
bool g_ok = false;

void arm_wake(Ring& r) {
    io_uring_sqe* sqe = io_uring_get_sqe(&r.ring);
    if (!sqe) return;  // the next loop's submit frees one, and the queue is looked at every loop anyway
    io_uring_prep_poll_multishot(sqe, r.wake_fd, POLLIN);
    io_uring_sqe_set_data64(sqe, kWake);
}

bool fill(Ring& r) {
    bool any = false;
    std::lock_guard lock(r.mutex);
    for (int level = kLevels - 1; level >= 0 && r.in_flight < r.depth; --level) {
        auto& q = r.queued[level];
        while (!q.empty() && r.in_flight < r.depth) {
            io_uring_sqe* sqe = io_uring_get_sqe(&r.ring);
            if (!sqe) return any;
            Op* op = q.front();
            q.pop_front();
            io_uring_prep_read(sqe, op->fd, op->out + op->done, op->size - op->done, op->offset + op->done);
            io_uring_sqe_set_data(sqe, op);
            ++r.in_flight;
            any = true;
        }
    }
    return any;
}

void loop(Ring* r) {
    arm_wake(*r);
    for (;;) {
        fill(*r);
        io_uring_submit_and_wait(&r->ring, 1);
        unsigned head, seen = 0;
        io_uring_cqe* cqe;
        bool rearm = false;
        io_uring_for_each_cqe(&r->ring, head, cqe) {
            ++seen;
            if (io_uring_cqe_get_data64(cqe) == kWake) {
                eventfd_t value;
                eventfd_read(r->wake_fd, &value);
                if (!(cqe->flags & IORING_CQE_F_MORE)) rearm = true;
                continue;
            }
            Op* op = static_cast<Op*>(io_uring_cqe_get_data(cqe));
            --r->in_flight;
            const int res = cqe->res;
            if (res > 0 && op->done + std::uint32_t(res) < op->size) {  // short: read the rest
                op->done += std::uint32_t(res);
                std::lock_guard lock(r->mutex);
                r->queued[kLevels - 1].push_front(op);
                continue;
            }
            const std::int64_t result = res < 0 ? std::int64_t(res) : std::int64_t(op->done) + res;
            op->finished(result);
            delete op;
        }
        io_uring_cq_advance(&r->ring, seen);
        if (rearm) arm_wake(*r);
    }
}

}  // namespace

bool start(unsigned depth) {
    std::call_once(g_once, [depth] {
        auto* r = new Ring;
        r->depth = depth ? depth : 256;
        // Room for the reads, the wake poll and a margin; completions twice that, as liburing does by default.
        const int err = io_uring_queue_init(r->depth + 8, &r->ring, 0);
        if (err < 0) {
            BT_WARN("io_ring", "io_uring is not available (%s): reads stay on the pread threads\n", std::strerror(-err));
            delete r;
            return;
        }
        r->wake_fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        if (r->wake_fd < 0) {
            io_uring_queue_exit(&r->ring);
            delete r;
            return;
        }
        g_ring = r;
        std::thread(rt::os::named("bt-io-ring", loop), r).detach();
        g_ok = true;
        BT_INFO("io_ring", "io_uring on: up to %u reads in flight\n", r->depth);
    });
    return g_ok;
}

bool available() { return g_ok; }

void read(const Reader& file, std::uint64_t offset, void* out, std::uint32_t size, int priority, Done done) {
    if (!g_ok) {
        done(-ENOSYS);
        return;
    }
    auto* op = new Op{file.fd(), offset, static_cast<std::uint8_t*>(out), size, 0, std::move(done)};
    const int level = priority + 1 < 0 ? 0 : priority + 1 >= kLevels ? kLevels - 1 : priority + 1;
    {
        std::lock_guard lock(g_ring->mutex);
        g_ring->queued[level].push_back(op);
    }
    eventfd_write(g_ring->wake_fd, 1);
}

}  // namespace rt::os::io_ring
