// One LOAD submission for mapped CPU shards and two reusable pinned slots.
#include <cuda_runtime_api.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <unistd.h>
#include <condition_variable>
#include <mutex>
#include <vector>
#include <cstdlib>
#include <thread>

static bool option(const char *name) {
    const char *value = std::getenv(name);
    return value && std::strcmp(value, "1") == 0;
}

extern "C" int ember_weight_options() {
    return int(option("EMBER_WEIGHT_WC")) | (int(option("EMBER_WEIGHT_ASYNC_SUBMIT")) << 1);
}

extern "C" int ember_weight_host_alloc(void **buffer, size_t bytes) {
    return option("EMBER_WEIGHT_WC")
        ? cudaHostAlloc(buffer, bytes, cudaHostAllocWriteCombined)
        : cudaMallocHost(buffer, bytes);
}

struct FileSpan { int fd; size_t offset; };

struct Shard {
    const char *src;
    char *dst;
    size_t rows, width, pitch, padding;
};

struct Stats {
    size_t bytes, chunks;
    double fill, wait, submit;
};

using Clock = std::chrono::steady_clock;
static double elapsed(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

static int fill_file(char *host, size_t bytes, size_t row, size_t width, size_t pitch,
                     const FileSpan &src, const FileSpan *gate, int threads, size_t step = 65536) {
    int read_error = 0;
    const bool flat = width == pitch;
    const size_t unit = flat ? step : width;
    #pragma omp parallel for schedule(static) num_threads(threads) if(bytes >= 65536) reduction(|:read_error)
    for (size_t pos = 0; pos < bytes; pos += unit) {
        const size_t off = row * pitch + (flat ? pos : pos / unit * pitch);
        const size_t n = flat ? std::min(unit, bytes - pos) : std::min(unit, pitch);
        read_error |= pread(src.fd, host + pos, n, src.offset + off) != ssize_t(n);
        if (gate && width > pitch)
            read_error |= pread(gate->fd, host + pos + n, n, gate->offset + off) != ssize_t(n);
    }
    return read_error;
}

static cudaError_t submit(char *dst, char *host, size_t bytes, cudaStream_t stream, Stats *stats,
                          bool retire = true) {
    // The alternate slot filled during the previous H2D. Retire that DMA
    // before reusing its slot, without waiting for unrelated streams.
    auto start = Clock::now();
    cudaError_t error = retire && stats->chunks ? cudaStreamSynchronize(stream) : cudaSuccess;
    stats->wait += elapsed(start);
    if (error != cudaSuccess) return error;
    start = Clock::now();
    error = cudaMemcpyAsync(dst, host, bytes, cudaMemcpyHostToDevice, stream);
    stats->submit += elapsed(start);
    if (error == cudaSuccess) {
        stats->bytes += bytes;
        ++stats->chunks;
    }
    return error;
}

static int transfer(const Shard *shards, size_t count, char *slot0,
                              char *slot1, size_t capacity, int threads,
                              cudaStream_t stream, Stats *stats, const char *const *gates,
                              const FileSpan *files = nullptr, const FileSpan *partners = nullptr) {
    cudaError_t error = cudaSuccess;
    int read_error = 0;
    for (size_t i = 0; i < count && error == cudaSuccess && !read_error; ++i) {
        const Shard &s = shards[i];
        const size_t step = capacity / s.width;
        for (size_t row = 0; row < s.rows; row += step) {
            auto start = Clock::now();
            const size_t rows = std::min(step, s.rows - row);
            const size_t bytes = rows * s.width;
            char *host = (stats->chunks & 1) ? slot1 : slot0;
            if (files) {
                read_error = fill_file(host, bytes, row, s.width, s.pitch, files[i],
                                       partners ? partners + i : nullptr, threads);
                if (read_error) break;
            } else {
                const char *gate = gates ? gates[i] : nullptr;
                #pragma omp parallel for schedule(static) num_threads(threads) if(bytes >= 65536)
                for (size_t r = 0; r < rows; ++r) {
                    char *out = host + r * s.width;
                    const size_t offset = (row + r) * s.pitch;
                    std::memcpy(out, s.src + offset, gate ? s.pitch : s.width);
                    if (gate) std::memcpy(out + s.pitch, gate + offset, s.pitch);
                }
            }
            stats->fill += elapsed(start);

            error = submit(s.dst + row * s.width, host, bytes, stream, stats);
            if (error != cudaSuccess) break;
        }
        if (error == cudaSuccess && s.padding)
            error = cudaMemsetAsync(s.dst + s.rows * s.width, 0, s.padding, stream);
    }
    // Keep both slots and all shard owners alive through the last DMA, also
    // when a later enqueue failed. Never synchronize unrelated streams.
    auto start = Clock::now();
    cudaError_t done = cudaStreamSynchronize(stream);
    stats->wait += elapsed(start);
    if (read_error) return -2;
    return error == cudaSuccess ? done : error;
}

extern "C" int ember_transfer(const Shard *shards, size_t count, char *a, char *b,
                              size_t capacity, int threads, cudaStream_t stream, Stats *stats) {
    return transfer(shards, count, a, b, capacity, threads, stream, stats, nullptr);
}

extern "C" int ember_transfer_pairs(const Shard *shards, size_t count, char *a, char *b,
                                    size_t capacity, int threads, cudaStream_t stream,
                                    Stats *stats, const char *const *gates) {
    return transfer(shards, count, a, b, capacity, threads, stream, stats, gates);
}

extern "C" int ember_transfer_files(const Shard *shards, size_t count, char *a, char *b,
                                    size_t capacity, int threads, cudaStream_t stream, Stats *stats,
                                    const FileSpan *files, const FileSpan *partners) {
    return transfer(shards, count, a, b, capacity, threads, stream, stats, nullptr, files, partners);
}

// Mirrors weight_transfer.READ. No process pointers or file descriptors on disk.
struct PlannedRead {
    uint64_t dst, bytes, width, pitch, file, offset, partner, gate, copy_bytes;
};
static_assert(sizeof(PlannedRead) == 72);

#include "tp_read.inc"

// The initiating thread owns the timestamps. Read the first mark after reader join.
static thread_local double planned_clock[3];
static double monotonic_seconds() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}
#include "mapped.inc"

extern "C" void ember_planned_clock(double *out) {
    std::memcpy(out, planned_clock, sizeof(planned_clock));
}

// One producer and one consumer per activation. Publish only recorded events:
// waiting for an unrecorded CUDA event would silently pass the dependency.
struct LayerEvents {
    std::vector<size_t> records;
    std::vector<cudaEvent_t> events;
    std::mutex mutex;
    std::condition_variable changed;
    size_t published = 0;
    bool finished = false;

    int record(size_t index, cudaStream_t stream) {
        if (published == records.size() || records[published] != index) return 0;
        auto &event = events[published];
        int e = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
        if (!e) e = cudaEventRecord(event, stream);
        if (!e) {
            std::lock_guard<std::mutex> guard(mutex);
            ++published;
            changed.notify_one();
        }
        return e;
    }
    void finish() {
        std::lock_guard<std::mutex> guard(mutex);
        finished = true;
        changed.notify_one();
    }
    ~LayerEvents() {
        for (auto event : events) if (event) cudaEventDestroy(event);
    }
};

struct Copy {
    char *host;  // nullptr means zero-fill on the same stream
    size_t dst, bytes, record;
};

// Both modes walk exactly the same records. A successful handoff returns
// ownership of the OTHER slot, never the one just handed to the submitter.
template<class Emit>
static int read_plan(const char *data, size_t count, char *a, char *b, size_t capacity,
                     int threads, Stats *stats, size_t size, const FileSpan *files,
                     size_t nfiles, double *first_read, TPRead *tp, Emit emit) {
    const size_t step = option("EMBER_WEIGHT_READ_512K") ? 524288 : 65536;
    char *host = a;
    size_t used = 0, end = 0;
    int error = 0;
    for (size_t i = 0; i < count && !error; ++i) {
        PlannedRead r;
        std::memcpy(&r, data + i * sizeof(r), sizeof(r));
        if (!r.bytes || r.dst > size || r.bytes > size - r.dst || r.dst < end ||
            (used && r.dst != end)) {
            error = -3;
            break;
        }
        end = r.dst + r.bytes;
        if (!r.width) {
            if (used || r.copy_bytes) return -3;
            // Memset consumes no host slot. Keep filling the other slot
            // while the previous copy may still be reading its source.
            error = emit(Copy{nullptr, r.dst, r.bytes, i+1});
            continue;
        }
        if (r.file >= nfiles || r.partner > nfiles || r.bytes > capacity - used ||
            r.bytes % r.width || !r.pitch ||
            (r.partner ? r.width % 2 || r.pitch != r.width / 2 : r.pitch < r.width)) {
            error = -3;
            break;
        }
        auto fits = [&](size_t f, size_t off) {
            const size_t limit = files[f].offset;  // file size in the live table
            const size_t n = r.partner ? r.pitch : r.width;
            return off <= limit && n <= limit - off &&
                   r.bytes / r.width - 1 <= (limit - off - n) / r.pitch;
        };
        if (!fits(r.file, r.offset) || (r.partner && !fits(r.partner - 1, r.gate))) {
            error = -3;
            break;
        }
        const FileSpan src{files[r.file].fd, r.offset};
        const FileSpan gate{r.partner ? files[r.partner - 1].fd : -1, r.gate};
        auto start = Clock::now();
        if (!*first_read) *first_read = monotonic_seconds();
        const unsigned flags = tp ? tp->flags(i) : 0;
        // First gather: every rank has retired the previous DMA on this slot.
        if ((flags & 2) && !tp->rendezvous()) return -7;
        if (flags & 1) {
            if (int rc = tp->gather(r, files[r.file], host + used, threads)) return rc;
        } else if (fill_file(host + used, r.bytes, 0, r.width, r.pitch, src,
                             r.partner ? &gate : nullptr, threads, step)) {
            return -2;
        }
        // Last fragment: every peer's rows are visible before H2D.
        if (flags & 4) {
            if (!tp->rendezvous()) return -7;
            ++tp->blocks;
        }
        stats->fill += elapsed(start);
        used += r.bytes;
        if (r.copy_bytes) {
            if (used != r.copy_bytes) return -3;
            error = emit(Copy{host, end - used, used, i+1});
            host = host == a ? b : a;
            used = 0;
        }
    }
    return error ? error : (used ? -3 : 0);
}

// One in-flight copy plus one slot being filled. The original thread owns
// all CUDA calls, including progressive milestones. No context on the reader.
struct CopyHandoff {
    std::mutex mutex;
    std::condition_variable changed;
    Copy copy{};
    bool pending = false, done = false;
    int error = 0;

    int publish(Copy next) {
        std::unique_lock<std::mutex> guard(mutex);
        changed.wait(guard, [&] { return !pending || error; });
        if (error) return error;
        copy = next;
        pending = true;
        changed.notify_one();
        return 0;
    }

    template<class Reader, class Send>
    int run(Reader read, Send send) {
        int read_error = 0;
        std::thread reader([&] {
            read_error = read([&](Copy op) { return publish(op); });
            std::lock_guard<std::mutex> guard(mutex);
            done = true;
            changed.notify_one();
        });
        std::unique_lock<std::mutex> guard(mutex);
        for (;;) {
            changed.wait(guard, [&] { return pending || done; });
            if (!pending) break;
            guard.unlock();
            int result = send(copy);
            guard.lock();
            error = result;
            pending = false;
            changed.notify_one();
            if (error) break;
        }
        guard.unlock();
        reader.join();
        return error ? error : read_error;
    }
};

static int transfer_planned(LayerEvents *layers, const char *data, size_t count, char *a, char *b,
        size_t capacity, int threads, cudaStream_t stream, Stats *stats,
        char *base, size_t size, const FileSpan *files, size_t nfiles, TPRead *tp = nullptr) {
    if (tp && (tp->width < 2 || tp->width > IOV_MAX || tp->rank >= tp->width ||
               tp->count != count || tp->capacity != capacity ||
               a != tp->local() || b != a + capacity)) return -3;
    std::fill_n(planned_clock, 3, 0.);
    const bool split = option("EMBER_WEIGHT_ASYNC_SUBMIT");
    cudaEvent_t retired{};
    int error = 0;
    if (split) {
        error = cudaEventCreateWithFlags(&retired, cudaEventBlockingSync | cudaEventDisableTiming);
        if (error) return error;
    }
    double *marks = planned_clock;
    auto read = [&](auto emit) {
        return read_plan(data, count, a, b, capacity, threads, stats, size, files, nfiles, marks, tp, emit);
    };
    auto send = [&](Copy op) -> int {
        int rc = op.host ? submit(base + op.dst, op.host, op.bytes, stream, stats, !split)
                         : cudaMemsetAsync(base + op.dst, 0, op.bytes, stream);
        if (!rc && op.host && stats->chunks == 1) marks[1] = monotonic_seconds();
        if (!rc && layers) rc = layers->record(op.record, stream);
        if (!rc && split && op.host) {
            auto start = Clock::now();
            rc = cudaEventRecord(retired, stream);
            if (!rc) rc = cudaEventSynchronize(retired);
            stats->wait += elapsed(start);
        }
        return rc;
    };
    if (split) {
        CopyHandoff queue;
        try {
            error = queue.run(read, send);
        } catch (const std::system_error &) {
            error = -6; // reader thread creation failed
        }
        cudaEventDestroy(retired);
    } else {
        error = read(send);
    }
    auto start = Clock::now();
    if (tp && error) tp->cancel();
    int done = cudaStreamSynchronize(stream);
    planned_clock[2] = monotonic_seconds();
    stats->wait += elapsed(start);
    return error ? error : (!count ? -3 : done);
}

extern "C" int ember_transfer_planned(const char *data, size_t count, char *a, char *b,
        size_t capacity, int threads, cudaStream_t stream, Stats *stats,
        char *base, size_t size, const FileSpan *files, size_t nfiles) {
    return transfer_planned(nullptr,data,count,a,b,capacity,threads,stream,stats,base,size,files,nfiles);
}

extern "C" int ember_transfer_tp(const char *data, size_t count, char *a, char *b,
        size_t capacity, int threads, cudaStream_t stream, Stats *stats,
        char *base, size_t size, const FileSpan *files, size_t nfiles, TPRead *tp) {
    return transfer_planned(nullptr, data, count, a, b, capacity, threads, stream, stats,
                            base, size, files, nfiles, tp);
}

#ifdef EMBER_NATIVE_LOAD
#include "bootstrap.inc"
#endif

// Startup-only DP AllGather. Share only two scratch slots, never the restored
// model allocations. Both virtual mappings and physical pages retire at Ready.
#ifdef EMBER_DP_GATHER
#include <cuda.h>
#include <thread>

extern "C" int ember_map_slots(int *fd, size_t bytes, CUdeviceptr *address) {
    CUdevice device;
    CUresult rc = cuCtxGetDevice(&device);
    if (rc != CUDA_SUCCESS) return rc;
    CUmemGenericAllocationHandle allocation;
    const bool owner = *fd < 0;
    CUmemAllocationProp prop{};
    prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
    prop.location = {CU_MEM_LOCATION_TYPE_DEVICE, device};
    prop.requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    if (owner) {
        rc = cuMemCreate(&allocation, bytes, &prop, 0);
    } else {
        rc = cuMemImportFromShareableHandle(&allocation,
            reinterpret_cast<void *>(static_cast<intptr_t>(*fd)), prop.requestedHandleTypes);
    }
    if (rc != CUDA_SUCCESS) return rc;
    CUdeviceptr base = 0;
    rc = cuMemAddressReserve(&base, bytes, 0, 0, 0);
    if (rc == CUDA_SUCCESS) rc = cuMemMap(base, bytes, 0, allocation, 0);
    if (rc == CUDA_SUCCESS) {
        CUmemAccessDesc access{};
        access.location = prop.location;
        access.flags = owner ? CU_MEM_ACCESS_FLAGS_PROT_READWRITE : CU_MEM_ACCESS_FLAGS_PROT_READ;
        rc = cuMemSetAccess(base, bytes, &access, 1);
        if (rc == CUDA_SUCCESS && owner)
            rc = cuMemExportToShareableHandle(fd, allocation, prop.requestedHandleTypes, 0);
        if (rc != CUDA_SUCCESS) cuMemUnmap(base, bytes);
    }
    cuMemRelease(allocation);
    if (rc != CUDA_SUCCESS && base) cuMemAddressFree(base, bytes);
    *address = base;
    return rc;
}

extern "C" int ember_unmap_slots(CUdeviceptr address, size_t bytes) {
    CUresult rc = cuMemUnmap(address, bytes);
    return rc == CUDA_SUCCESS ? cuMemAddressFree(address, bytes) : rc;
}

struct alignas(64) Progress { int round; };

// A rank publishes round N only after the DMA for N and all its reads of N-1
// are complete. Once every rank has published N, slot N-1 is safe to refill.
static bool rendezvous(Progress *progress, int rank, int size, int round) {
    __atomic_store_n(&progress[rank].round, round, __ATOMIC_RELEASE);
    const auto begin = Clock::now();
    for (int peer = 0; peer < size; ++peer) {
        int value;
        while ((value = __atomic_load_n(&progress[peer].round, __ATOMIC_ACQUIRE)) < round) {
            if (value < 0 || elapsed(begin) > 30) return false;
            std::this_thread::yield();
        }
    }
    return true;
}

static int gather(const Shard *shards, size_t count, char *a, char *b,
                  size_t capacity, int threads, cudaStream_t stream, Stats *stats,
                  const FileSpan *files, char **slots, int rank, int size,
                  Progress *progress, double *peer_wait) {
    cudaError_t rc = cudaSuccess;
    int round = 0;
    bool ok = true;
    int read_error = 0;
    size_t pending = 0, slot = 0, stride = 0;
    char *dst = nullptr;
    auto publish = [&] {
        auto begin = Clock::now();
        rc = cudaStreamSynchronize(stream);
        stats->wait += elapsed(begin);
        if (rc != cudaSuccess) return;
        begin = Clock::now();
        ok = rendezvous(progress, rank, size, ++round);
        *peer_wait += elapsed(begin);
        if (!ok) return;
        begin = Clock::now();
        for (int k = 0; k < size; ++k) {
            const int peer = (rank + k) % size;
            rc = cudaMemcpyAsync(dst + peer * stride, slots[peer] + slot, pending,
                                 cudaMemcpyDeviceToDevice, stream);
            if (rc != cudaSuccess) break;
        }
        stats->submit += elapsed(begin);
        pending = 0;
    };
    for (size_t i = 0; i < count && ok && rc == cudaSuccess; ++i) {
        const Shard &s = shards[i];
        const size_t stripe = s.rows * s.width / size;
        for (size_t start = 0; start < stripe; start += capacity) {
            const size_t bytes = std::min(capacity, stripe - start);
            const size_t offset = (stats->chunks & 1) * capacity;
            char *host = offset ? b : a;
            const size_t source = rank * stripe + start;
            auto begin = Clock::now();
            constexpr size_t tile = 65536;
            #pragma omp parallel for schedule(static) num_threads(threads) if(bytes > tile) reduction(|:read_error)
            for (size_t k = 0; k < bytes; k += tile) {
                const size_t n = std::min(tile, bytes - k);
                if (files) {
                    const auto &file = files[i];
                    read_error |= pread(file.fd, host + k, n, file.offset + source + k) != ssize_t(n);
                } else {
                    std::memcpy(host + k, s.src + source + k, n);
                }
            }
            if (read_error) { ok = false; break; }
            stats->fill += elapsed(begin);
            // The other host slot can fill during DMA. Only publish() advances
            // the peer round, so no device slot is reused before all readers exit.
            if (pending) publish();
            if (!ok || rc != cudaSuccess) break;
            begin = Clock::now();
            rc = cudaMemcpyAsync(slots[rank] + offset, host, bytes, cudaMemcpyHostToDevice, stream);
            stats->submit += elapsed(begin);
            if (rc != cudaSuccess) break;
            stats->bytes += bytes;
            ++stats->chunks;
            pending = bytes;
            stride = stripe;
            slot = offset;
            dst = s.dst + start;
            if (!files) publish();
            if (!ok || rc != cudaSuccess) break;
        }
    }
    if (pending && ok && rc == cudaSuccess) publish();
    cudaError_t done = cudaStreamSynchronize(stream);
    if (rc == cudaSuccess) rc = done;
    if (ok && rc == cudaSuccess) ok = rendezvous(progress, rank, size, ++round);
    if (!ok || rc != cudaSuccess) __atomic_store_n(&progress[rank].round, -1, __ATOMIC_RELEASE);
    if (read_error) return -2;
    return ok ? int(rc) : -1;
}

// Retain the original ABI for previously deployed loaders.
extern "C" int ember_dp_transfer(const Shard *shards, size_t count, char *a, char *b,
                                 size_t capacity, int threads, cudaStream_t stream, Stats *stats,
                                 char **slots, int rank, int size, Progress *progress, double *wait) {
    return gather(shards, count, a, b, capacity, threads, stream, stats,
                  nullptr, slots, rank, size, progress, wait);
}

extern "C" int ember_dp_transfer_files(const Shard *shards, size_t count, char *a, char *b,
                                       size_t capacity, int threads, cudaStream_t stream, Stats *stats,
                                       const FileSpan *files, char **slots, int rank, int size,
                                       Progress *progress, double *wait) {
    return gather(shards, count, a, b, capacity, threads, stream, stats,
                  files, slots, rank, size, progress, wait);
}
#endif
