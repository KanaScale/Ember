// Direct DMA from read-only, file-backed pages. Keep each mapping registered
// through its last event, including when another window fails to submit.
#include <sys/mman.h>

struct MappedStats {
    size_t windows, bytes, peak, flat_calls, strided_calls, flat_bytes, strided_bytes;
    double map, pin, unpin, unmap, flat_dma, strided_dma, start, first, done;
};
struct FileWindow { uint64_t file, offset, length, flat, count; };
struct FileCopy { uint64_t dst, bytes, width, pitch, offset; };
static_assert(sizeof(FileWindow) == 40 && sizeof(FileCopy) == 40);

struct RegisteredWindow {
    char *ptr = nullptr;
    size_t length = 0;
    bool pinned = false, recorded = false;
    cudaEvent_t begin{}, split{}, end{};

    int init() {
        int rc = cudaEventCreate(&begin);
        if (!rc) rc = cudaEventCreate(&split);
        if (!rc) rc = cudaEventCreate(&end);
        return rc;
    }
    ~RegisteredWindow() {
        if (begin) cudaEventDestroy(begin);
        if (split) cudaEventDestroy(split);
        if (end) cudaEventDestroy(end);
    }

    int issue(const FileWindow &w, const FileSpan &file, const char *ops,
              char *dst, size_t size, cudaStream_t stream, Stats &io, MappedStats &m) {
        auto start = Clock::now();
        length = w.length;
        void *mapping = mmap(nullptr, length, PROT_READ, MAP_SHARED, file.fd, w.offset);
        if (mapping == MAP_FAILED) return -8;
        ptr = static_cast<char *>(mapping);
        m.map += elapsed(start);
        start = Clock::now();
        int rc = cudaHostRegister(ptr, length, cudaHostRegisterReadOnly);
        m.pin += elapsed(start);
        if (rc) return rc;
        pinned = true;
        ++m.windows;
        m.bytes += length;
        if (!m.first) m.first = monotonic_seconds();
        start = Clock::now();
        if ((rc = cudaEventRecord(begin, stream))) return rc;
        for (size_t i = 0; i < w.count; ++i) {
            if (i == w.flat && (rc = cudaEventRecord(split, stream))) return rc;
            FileCopy r;
            std::memcpy(&r, ops + i*sizeof(r), sizeof(r));
            if (!r.width || !r.bytes || r.bytes % r.width || r.pitch < r.width ||
                (i < w.flat) != (r.pitch == r.width) || r.dst > size || r.bytes > size-r.dst ||
                r.offset >= length || r.offset >= file.offset-w.offset) return -3;
            const size_t available = std::min(length, file.offset-w.offset) - r.offset;
            const size_t rows = r.bytes / r.width;
            if (r.width > available || rows-1 > (available-r.width)/r.pitch) return -3;
            if (i < w.flat) {
                rc = cudaMemcpyAsync(dst+r.dst, ptr+r.offset, r.bytes, cudaMemcpyHostToDevice, stream);
                ++m.flat_calls;
                m.flat_bytes += r.bytes;
            } else {
                rc = cudaMemcpy2DAsync(dst+r.dst, r.width, ptr+r.offset, r.pitch,
                                       r.width, rows, cudaMemcpyHostToDevice, stream);
                ++m.strided_calls;
                m.strided_bytes += r.bytes;
            }
            if (rc) return rc;
            io.bytes += r.bytes;
            ++io.chunks;
        }
        if (w.flat == w.count && (rc = cudaEventRecord(split, stream))) return rc;
        if ((rc = cudaEventRecord(end, stream))) return rc;
        recorded = true;
        io.submit += elapsed(start);
        return 0;
    }

    int retire(cudaStream_t stream, Stats &io, MappedStats &m) {
        if (!ptr) return 0;
        int rc = 0;
        if (pinned) {
            auto start = Clock::now();
            rc = recorded ? cudaEventSynchronize(end) : cudaStreamSynchronize(stream);
            io.wait += elapsed(start);
            m.done = monotonic_seconds();
            if (!rc && recorded) {
                float a = 0, b = 0;
                rc = cudaEventElapsedTime(&a, begin, split);
                if (!rc) rc = cudaEventElapsedTime(&b, split, end);
                m.flat_dma += a * 1e-3;
                m.strided_dma += b * 1e-3;
            }
            start = Clock::now();
            int release = cudaHostUnregister(ptr);
            m.unpin += elapsed(start);
            if (release) return release;
        }
        auto start = Clock::now();
        if (munmap(ptr, length) && !rc) rc = -8;
        m.unmap += elapsed(start);
        ptr = nullptr;
        length = 0;
        pinned = recorded = false;
        return rc;
    }
};

extern "C" int ember_transfer_mapped(
        const char *plan, size_t count, char *base, size_t size, const FileSpan *files,
        size_t nfiles, size_t limit, int depth, cudaStream_t stream, Stats *io, MappedStats *m) {
    m->start = monotonic_seconds();
    if (!count || depth < 1 || depth > 2) return -3;
    int device, supported;
    int rc = cudaGetDevice(&device);
    if (!rc) rc = cudaDeviceGetAttribute(&supported, cudaDevAttrHostRegisterReadOnlySupported, device);
    if (rc || !supported) return rc ? rc : int(cudaErrorNotSupported);
    RegisteredWindow ring[2];
    for (int i=0; i<depth; ++i) if ((rc = ring[i].init())) return rc;
    size_t head = 0;
    while (count && !rc) {
        FileWindow w;
        std::memcpy(&w, plan, sizeof(w));
        plan += sizeof(w);
        if (w.file >= nfiles || w.offset >= files[w.file].offset || !w.length || w.length > limit ||
            w.flat > w.count || !w.count || w.count >= count) { rc = -3; break; }
        // With two windows, register the next range while the preceding DMA runs.
        auto &slot = ring[head % depth];
        rc = slot.retire(stream, *io, *m);
        if (rc) break;
        rc = slot.issue(w, files[w.file], plan, base, size, stream, *io, *m);
        m->peak = std::max(m->peak, ring[0].length + ring[1].length);
        plan += w.count * sizeof(FileCopy);
        count -= 1 + w.count;
        ++head;
    }
    for (int i=0; i<depth; ++i) {
        int release = ring[(head+i) % depth].retire(stream, *io, *m);
        if (!rc) rc = release;
    }
    return rc;
}
