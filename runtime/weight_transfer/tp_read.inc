// One memfd per LOAD, shared between local TP ranks. Only a rank's own
// two slots are registered with CUDA. Peers write disjoint rows by preadv.
#include <climits>
#include <cerrno>
#include <linux/futex.h>
#include <sys/syscall.h>
#include <sys/uio.h>

struct TPRead {
    int *control;
    char *slots;
    size_t rank, width, count, capacity, calls, shared, blocks;
    double sync, read;

    char *local() const { return slots + 2 * rank * capacity; }
    unsigned flags(size_t i) const {
        return reinterpret_cast<const unsigned char *>(control)[64 + i];
    }
    void cancel() const {
        __atomic_store_n(control, -1, __ATOMIC_RELEASE);
        syscall(SYS_futex, control, FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0);
    }

    // The generation word doubles as a failure signal. A missing peer must
    // never leave a rank blocked during worker teardown.
    bool rendezvous() {
        auto start = Clock::now();
        int generation = __atomic_load_n(control, __ATOMIC_ACQUIRE);
        if (generation < 0) return false;
        if (__atomic_add_fetch(control + 1, 1, __ATOMIC_ACQ_REL) == int(width)) {
            __atomic_store_n(control + 1, 0, __ATOMIC_RELAXED);
            int next = generation + 1;
            if (!__atomic_compare_exchange_n(control, &generation, next, false,
                                             __ATOMIC_RELEASE, __ATOMIC_RELAXED)) return false;
            syscall(SYS_futex, control, FUTEX_WAKE, INT_MAX, nullptr, nullptr, 0);
        } else {
            const timespec limit{15, 0};
            while (__atomic_load_n(control, __ATOMIC_ACQUIRE) == generation) {
                if (syscall(SYS_futex, control, FUTEX_WAIT, generation, &limit, nullptr, 0)
                    && errno != EINTR && errno != EAGAIN) {
                    cancel();
                    return false;
                }
            }
        }
        sync += elapsed(start);
        return __atomic_load_n(control, __ATOMIC_ACQUIRE) >= 0;
    }

    int gather(const PlannedRead &r, const FileSpan &file, char *out, int threads) {
        const size_t rows = r.bytes / r.width;
        if (r.partner || r.pitch / width != r.width || r.pitch % width ||
            r.offset < rank * r.width) return -3;
        const size_t start = r.offset - rank * r.width;
        if (start > file.offset || rows > (file.offset - start) / r.pitch) return -3;
        const size_t begin = rows * rank / width, end = rows * (rank + 1) / width;
        const size_t tile = std::min<size_t>(128, IOV_MAX / width);
        const size_t displacement = out - local();
        int failed = 0;
        auto then = Clock::now();
        #pragma omp parallel for schedule(static) num_threads(threads) if(end-begin > tile) reduction(|:failed)
        for (size_t row = begin; row < end; row += tile) {
            struct iovec vec[IOV_MAX];
            const size_t stop = std::min(row + tile, end);
            int n = 0;
            for (size_t y = row; y < stop; ++y)
                for (size_t p = 0; p < width; ++p)
                    vec[n++] = {slots + 2*p*capacity + displacement + y*r.width, r.width};
            const size_t bytes = (stop-row) * r.pitch;
            failed |= preadv(file.fd, vec, n, start + row*r.pitch) != ssize_t(bytes);
        }
        read += elapsed(then);
        calls += (end - begin + tile - 1) / tile;
        shared += r.bytes;
        return failed ? -2 : 0;
    }
};
