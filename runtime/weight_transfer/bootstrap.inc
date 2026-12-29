// Optional bootstrap for one process per rank. A retained primary context
// spans all generations, while each submission owns only its in-flight work.
#include <cuda.h>
#include <future>
#include <memory>
#include <new>

namespace {
struct Primary {
    CUdevice device{};
    CUcontext context{};
    double begin{}, ready{};
    std::shared_future<int> init;

    explicit Primary(int rank) {
        init = std::async(std::launch::async, [this, rank] {
            begin = monotonic_seconds();
            CUresult e = cuInit(0);
            if (!e) e = cuDeviceGet(&device, rank);
            if (!e) e = cuDevicePrimaryCtxRetain(&context, device);
            ready = monotonic_seconds();
            return int(e);
        });
    }
    ~Primary() {
        init.wait();
        if (context) cuDevicePrimaryCtxRelease(device);
    }
};

struct LoadStats {
    Stats io;
    double map_begin, mapped, read, first, drained, finish;
    size_t span, granule;
};

struct Load {
    Primary *primary;
    CUdeviceptr base;
    size_t bytes;
    bool reserve;
    bool reserved = false, mapped = false, adopted = false;
    LoadStats stats{};
    std::promise<int> mapping;
    // An early cold submission reserves/maps immediately. Delay memory traffic
    // until host backend imports finish; a parked or warm worker never waits.
    std::promise<bool> admission;
    TPRead *tp = nullptr;
    bool admitted = false;
    std::shared_future<int> available = mapping.get_future().share();
    std::future<int> result;
    std::unique_ptr<LayerEvents> layers;

    Load(Primary *p, CUdeviceptr ptr, size_t n, bool fresh)
        : primary(p), base(ptr), bytes(n), reserve(fresh) {}

    int map() {
        int e = primary->init.get();
        if (e) return e;
        if ((e = cuCtxSetCurrent(primary->context))) return e;
        stats.map_begin = monotonic_seconds();
        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = primary->device;
        if ((e = cuMemGetAllocationGranularity(&stats.granule, &prop,
                                               CU_MEM_ALLOC_GRANULARITY_MINIMUM))) return e;
        size_t g = stats.granule;
        if (!bytes || bytes > SIZE_MAX - (g-1)) return -4;
        stats.span = ((bytes-1)/g+1)*g;
        if (reserve) {
            CUdeviceptr actual{};
            if ((e = cuMemAddressReserve(&actual, stats.span, g, base, 0))) return e;
            if (actual != base) {
                cuMemAddressFree(actual, stats.span);
                return -4;
            }
            reserved = true;
        }
        CUmemGenericAllocationHandle h{};
        if ((e = cuMemCreate(&h, stats.span, &prop, 0))) return e;
        e = cuMemMap(base, stats.span, 0, h, 0);
        int release = cuMemRelease(h);
        if (e) return e;
        mapped = true;
        if (release) return release;
        CUmemAccessDesc access{};
        access.location = prop.location;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        return cuMemSetAccess(base, stats.span, &access, 1);
    }

    int run(const char *plan, size_t count, size_t slot, int threads,
            const FileSpan *files, size_t nfiles) {
        int e = map();
        stats.mapped = monotonic_seconds();
        mapping.set_value(e); // Publish the address. Content is not ready yet.
        if (e) return e;
        if (!admission.get_future().get()) return -5;
        struct Finish {
            LayerEvents *events;
            ~Finish() { if (events) events->finish(); }
        } finish{layers.get()};
        cudaStream_t stream{};
        if ((e = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking))) return e;
        char *host = tp ? tp->local() : nullptr;
        e = tp ? int(cudaHostRegister(host, slot*2, cudaHostRegisterDefault))
               : ember_weight_host_alloc(reinterpret_cast<void **>(&host), slot*2);
        if (!e) {
            e = transfer_planned(layers.get(), plan, count, host, host+slot, slot, threads, stream,
                                       &stats.io, reinterpret_cast<char *>(base), bytes, files, nfiles, tp);
            stats.read = planned_clock[0];
            stats.first = planned_clock[1];
            stats.drained = planned_clock[2];
            int released = tp ? cudaHostUnregister(host) : cudaFreeHost(host);
            if (!e) e = released;
        }
        int closed = cudaStreamDestroy(stream);
        stats.finish = monotonic_seconds();
        return e ? e : closed;
    }
    ~Load() {
        if (!admitted) admission.set_value(false);
        if (result.valid()) result.wait();
        if (!adopted && (mapped || reserved)) {
            if (cuCtxPushCurrent(primary->context) == CUDA_SUCCESS) {
                if (mapped) cuMemUnmap(base, stats.span);
                if (reserved) cuMemAddressFree(base, stats.span);
                CUcontext popped{};
                cuCtxPopCurrent(&popped);
            }
        }
    }
};
}

extern "C" void *ember_primary_start(int rank) {
    try { return new Primary(rank); } catch (...) { return nullptr; }
}
extern "C" int ember_primary_ready(Primary *p) {
    return p->init.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}
extern "C" int ember_primary_wait(Primary *p, double *marks) {
    int e = p->init.get();
    marks[0] = p->begin;
    marks[1] = p->ready;
    return e;
}
extern "C" void ember_primary_close(Primary *p) { delete p; }

extern "C" void *ember_load_start(Primary *p, size_t base, size_t bytes, int reserve,
                                   const char *plan, size_t count, size_t slot, int threads,
                                   const FileSpan *files, size_t nfiles) {
    if (!p || !base || !bytes || !count || !slot || slot > SIZE_MAX/2 || threads < 1) return nullptr;
    try {
        auto job = std::make_unique<Load>(p, base, bytes, reserve);
        job->result = std::async(std::launch::async, &Load::run, job.get(),
                                 plan, count, slot, threads, files, nfiles);
        return job.release();
    } catch (...) { return nullptr; }
}
extern "C" int ember_load_layers(Load *job, const size_t *records, size_t n) {
    if (job->admitted || !n) return -1;
    try {
        job->layers = std::make_unique<LayerEvents>();
        job->layers->records.assign(records, records+n);
        job->layers->events.resize(n);
        return 0;
    } catch (...) { return -1; }
}
extern "C" int ember_load_wait_layer(Load *job, size_t i, cudaStream_t stream) {
    auto &layers = *job->layers;
    std::unique_lock<std::mutex> lock(layers.mutex);
    layers.changed.wait(lock, [&]{return layers.published > i || layers.finished;});
    if (i >= layers.published) return -1;
    return cudaStreamWaitEvent(stream, layers.events[i], 0);
}
// Set before admission. The future in run() publishes this pointer to the reader.
extern "C" void ember_load_set_tp(Load *job, TPRead *tp) { job->tp = tp; }
extern "C" void ember_load_admit(Load *job) {
    job->admitted = true;
    job->admission.set_value(true);
}
extern "C" int ember_load_adopt(Load *job, size_t *span, size_t *granule, double *mapped) {
    int e = job->available.get();
    if (e) return e;
    *span = job->stats.span;
    *granule = job->stats.granule;
    *mapped = job->stats.mapped;
    job->adopted = true;
    return 0;
}
extern "C" int ember_load_finish(Load *job, LoadStats *stats) {
    int e = job->result.get();
    *stats = job->stats;
    return e;
}
extern "C" void ember_load_close(Load *job) { delete job; }
