#include "cprof/cupti_abi.h"

#include <cupti.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <mutex>
#include <pthread.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Monotonic clock & thread id helpers
// ---------------------------------------------------------------------------

inline uint64_t monotonic_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ULL + static_cast<uint64_t>(ts.tv_nsec);
}

uint64_t CUPTIAPI cupti_timestamp_cb() {
    return monotonic_ns();
}

inline uint32_t current_tid() {
    return static_cast<uint32_t>(syscall(SYS_gettid));
}

void* alloc_lazy_zeroed(size_t bytes) {
    // MAP_PRIVATE | MAP_ANONYMOUS commits zero-filled pages strictly on demand,
    // keeping dormant RSS near zero while preserving fixed, thread-safe pointers.
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p != MAP_FAILED) {
        return p;
    }
    return std::calloc(1, bytes);
}

// ---------------------------------------------------------------------------
// Preallocated lock-light String Interning Arena (ZERO 127B truncation, lazy RSS)
// ---------------------------------------------------------------------------

class StringInterner {
public:
    static constexpr size_t kArenaBytes = 16 * 1024 * 1024; // 16 MiB virtual (lazy RSS)
    static constexpr size_t kMaxStrings = 65536;
    static constexpr size_t kHashBuckets = 131072; // power of 2

    struct Entry {
        uint32_t offset;
        uint32_t length;
        uint64_t hash;
    };

    StringInterner() {
        arena_ = static_cast<char*>(alloc_lazy_zeroed(kArenaBytes));
        entries_ = static_cast<Entry*>(alloc_lazy_zeroed(kMaxStrings * sizeof(Entry)));
        buckets_ = static_cast<uint32_t*>(alloc_lazy_zeroed(kHashBuckets * sizeof(uint32_t)));
    }

    ~StringInterner() {
        // Intentionally leaked on process exit (never dlclose) to avoid exit races.
    }

    uint32_t intern(const char* str) {
        if (!str || str[0] == '\0') return 0;
        size_t len = std::strlen(str);
        if (len > 4096) len = 4096;
        return intern_n(str, len);
    }

    uint32_t intern_n(const char* str, size_t len) {
        if (!str || len == 0 || !arena_ || !entries_ || !buckets_) return 0;
        if (len > 4096) len = 4096;
        uint64_t h = fnv1a(str, len);

        while (lock_.test_and_set(std::memory_order_acquire)) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#elif defined(__aarch64__)
            asm volatile("yield");
#endif
        }

        uint32_t mask = static_cast<uint32_t>(kHashBuckets - 1);
        uint32_t slot = static_cast<uint32_t>(h) & mask;
        for (size_t probe = 0; probe < kHashBuckets; ++probe) {
            uint32_t id = buckets_[slot];
            if (id == 0) {
                if (count_ + 1 >= kMaxStrings || arena_used_ + len > kArenaBytes) {
                    lock_.clear(std::memory_order_release);
                    return 0;
                }
                uint32_t new_id = count_ + 1; // 1-based; 0 means empty
                uint32_t off = static_cast<uint32_t>(arena_used_);
                std::memcpy(arena_ + off, str, len);
                arena_used_ += len;
                entries_[new_id].offset = off;
                entries_[new_id].length = static_cast<uint32_t>(len);
                entries_[new_id].hash = h;
                buckets_[slot] = new_id;
                count_ = new_id;
                lock_.clear(std::memory_order_release);
                return new_id;
            }
            const Entry& e = entries_[id];
            if (e.hash == h && e.length == len && std::memcmp(arena_ + e.offset, str, len) == 0) {
                lock_.clear(std::memory_order_release);
                return id;
            }
            slot = (slot + 1) & mask;
        }

        lock_.clear(std::memory_order_release);
        return 0;
    }

    uint32_t export_since(uint32_t last_id, std::vector<uint8_t>& out_buf) {
        while (lock_.test_and_set(std::memory_order_acquire)) {}
        uint32_t cur = count_;
        uint32_t exported = 0;
        for (uint32_t id = last_id + 1; id <= cur; ++id) {
            const Entry& e = entries_[id];
            CprofStringEntryHeader hdr{id, e.length};
            const uint8_t* hp = reinterpret_cast<const uint8_t*>(&hdr);
            out_buf.insert(out_buf.end(), hp, hp + sizeof(hdr));
            const uint8_t* sp = reinterpret_cast<const uint8_t*>(arena_ + e.offset);
            out_buf.insert(out_buf.end(), sp, sp + e.length);
            ++exported;
        }
        lock_.clear(std::memory_order_release);
        return exported;
    }

    uint32_t count() {
        while (lock_.test_and_set(std::memory_order_acquire)) {}
        uint32_t c = count_;
        lock_.clear(std::memory_order_release);
        return c;
    }

private:
    static inline uint64_t fnv1a(const char* s, size_t n) {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < n; ++i) {
            h ^= static_cast<uint8_t>(s[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }

    char* arena_ = nullptr;
    Entry* entries_ = nullptr;
    uint32_t* buckets_ = nullptr;
    size_t arena_used_ = 0;
    uint32_t count_ = 0;
    std::atomic_flag lock_ = ATOMIC_FLAG_INIT;
};

// ---------------------------------------------------------------------------
// Thread-safe CUPTI Activity Buffer Pool (eliminates hot posix_memalign/free)
// ---------------------------------------------------------------------------

class ActivityBufferPool {
public:
    static constexpr size_t kBufSize = 256 * 1024;
    static constexpr size_t kMaxPooled = 16;

    uint8_t* acquire() {
        {
            std::lock_guard<std::mutex> g(mu_);
            if (top_ > 0) {
                return pool_[--top_];
            }
        }
        void* ptr = nullptr;
        if (posix_memalign(&ptr, 8, kBufSize) != 0) {
            return nullptr;
        }
        return static_cast<uint8_t*>(ptr);
    }

    void release(uint8_t* buf, bool keep_in_pool) {
        if (!buf) return;
        if (keep_in_pool) {
            std::lock_guard<std::mutex> g(mu_);
            if (top_ < kMaxPooled) {
                pool_[top_++] = buf;
                return;
            }
        }
        std::free(buf);
    }

    void drain() {
        uint8_t* to_free[kMaxPooled];
        size_t n = 0;
        {
            std::lock_guard<std::mutex> g(mu_);
            while (top_ > 0) {
                to_free[n++] = pool_[--top_];
            }
        }
        for (size_t i = 0; i < n; ++i) {
            std::free(to_free[i]);
        }
    }

private:
    std::mutex mu_;
    uint8_t* pool_[kMaxPooled] = {};
    size_t top_ = 0;
};

// Stack-local pointer cache scoped strictly to a single buffer_completed() call.
// Never persists across callbacks, so cuModuleUnload / Triton address reuse can never alias.
struct LocalSymbolCache {
    static constexpr size_t kSlots = 64; // power of 2
    struct Slot {
        const char* ptr;
        uint32_t id;
    };
    Slot slots[kSlots] = {};

    inline uint32_t intern(StringInterner& interner, const char* s) {
        if (!s || s[0] == '\0') return 0;
        uintptr_t p = reinterpret_cast<uintptr_t>(s);
        size_t idx = ((p >> 4) ^ (p >> 11)) & (kSlots - 1);
        for (size_t probe = 0; probe < 4; ++probe) {
            Slot& sl = slots[(idx + probe) & (kSlots - 1)];
            if (sl.ptr == s) {
                return sl.id;
            }
            if (sl.ptr == nullptr) {
                uint32_t id = interner.intern(s);
                sl.ptr = s;
                sl.id = id;
                return id;
            }
        }
        uint32_t id = interner.intern(s);
        slots[idx].ptr = s;
        slots[idx].id = id;
        return id;
    }
};

// ---------------------------------------------------------------------------
// Lock-free CPython 3.12+ exact stack reader (ZERO GIL, ZERO malloc!)
// ---------------------------------------------------------------------------

struct PyStackResolver {
    using PyIsInitFn = int (*)(void);
    using PyGetTStateFn = void* (*)(void);
    using PyCodeAddr2LineFn = int (*)(void*, int);
    using PyGetVersionFn = const char* (*)(void);

    std::atomic<bool> initialized{false};
    bool available = false;
    int py_minor = 0;
    PyIsInitFn py_is_initialized = nullptr;
    PyGetTStateFn py_get_tstate = nullptr;
    PyCodeAddr2LineFn py_code_addr2line = nullptr;

    void init_once() {
        if (initialized.load(std::memory_order_acquire)) return;
        py_is_initialized = reinterpret_cast<PyIsInitFn>(dlsym(RTLD_DEFAULT, "Py_IsInitialized"));
        py_get_tstate = reinterpret_cast<PyGetTStateFn>(dlsym(RTLD_DEFAULT, "PyGILState_GetThisThreadState"));
        py_code_addr2line = reinterpret_cast<PyCodeAddr2LineFn>(dlsym(RTLD_DEFAULT, "PyCode_Addr2Line"));
        auto py_get_ver = reinterpret_cast<PyGetVersionFn>(dlsym(RTLD_DEFAULT, "Py_GetVersion"));
        if (py_is_initialized && py_get_tstate && py_get_ver) {
            const char* ver = py_get_ver();
            if (ver && ver[0] == '3' && ver[1] == '.') {
                py_minor = std::atoi(ver + 2);
                if (py_minor == 12 || py_minor == 13 || py_minor == 14) {
                    available = true;
                }
            }
        }
        initialized.store(true, std::memory_order_release);
    }

    static inline bool valid_ptr(const void* p) {
        uintptr_t v = reinterpret_cast<uintptr_t>(p);
        return v > 0x10000ULL && (v & 0x7ULL) == 0 && v < 0x0000800000000000ULL;
    }

    // CPython 3.12 _Py_CODEUNIT bytecode instructions are 2-byte aligned, NOT 8-byte aligned!
    static inline bool valid_code_ptr(const void* p) {
        uintptr_t v = reinterpret_cast<uintptr_t>(p);
        return v > 0x10000ULL && (v & 0x1ULL) == 0 && v < 0x0000800000000000ULL;
    }

    static bool read_py_unicode(const void* obj, char* dst, size_t dst_cap, size_t& out_len) {
        out_len = 0;
        if (!valid_ptr(obj)) return false;
        const uint8_t* base = static_cast<const uint8_t*>(obj);
        int64_t length = *reinterpret_cast<const int64_t*>(base + 16);
        if (length <= 0 || length > 2048) return false;
        uint32_t state = *reinterpret_cast<const uint32_t*>(base + 32);
        uint32_t kind = (state >> 2) & 0x7u;
        uint32_t compact = (state >> 5) & 0x1u;
        uint32_t ascii = (state >> 6) & 0x1u;
        if (kind != 1 || !compact) return false;
        const char* data = reinterpret_cast<const char*>(base + (ascii ? 40 : 56));
        size_t copy_len = static_cast<size_t>(length);
        if (copy_len >= dst_cap) copy_len = dst_cap - 1;
        std::memcpy(dst, data, copy_len);
        dst[copy_len] = '\0';
        out_len = copy_len;
        return true;
    }

    static const char* short_filename(const char* path, size_t len) {
        int slashes = 0;
        for (size_t i = len; i > 0; --i) {
            if (path[i - 1] == '/') {
                ++slashes;
                if (slashes == 2) return path + i;
            }
        }
        return path;
    }

    size_t capture(char* out_buf, size_t out_cap, int max_frames = 6) {
        init_once();
        if (!available || !py_is_initialized || !py_is_initialized()) return 0;

        const void* tstate = py_get_tstate();
        if (!valid_ptr(tstate)) return 0;

        const void* frame = nullptr;
        if (py_minor == 12) {
            const void* cframe = *reinterpret_cast<const void* const*>(
                static_cast<const uint8_t*>(tstate) + 56);
            if (!valid_ptr(cframe)) return 0;
            frame = *reinterpret_cast<const void* const*>(cframe);
        } else {
            return 0;
        }

        size_t pos = 0;
        int captured = 0;
        for (int depth = 0; depth < 32 && captured < max_frames && valid_ptr(frame); ++depth) {
            const uint8_t* fb = static_cast<const uint8_t*>(frame);
            const void* f_code = *reinterpret_cast<const void* const*>(fb + 0);
            const void* prev_frame = *reinterpret_cast<const void* const*>(fb + 8);
            const uint8_t* prev_instr = *reinterpret_cast<const uint8_t* const*>(fb + 56);
            int8_t owner = *reinterpret_cast<const int8_t*>(fb + 70);

            if (owner != 3 && valid_ptr(f_code)) {
                const uint8_t* cb = static_cast<const uint8_t*>(f_code);
                const void* co_filename = *reinterpret_cast<const void* const*>(cb + 112);
                const void* co_qualname = *reinterpret_cast<const void* const*>(cb + 128);
                const void* co_name = *reinterpret_cast<const void* const*>(cb + 120);
                int32_t firstlineno = *reinterpret_cast<const int32_t*>(cb + 68);

                char file_buf[256];
                char func_buf[256];
                size_t flen = 0, nlen = 0;
                bool ok_file = read_py_unicode(co_filename, file_buf, sizeof(file_buf), flen);
                bool ok_func = read_py_unicode(co_qualname, func_buf, sizeof(func_buf), nlen);
                if (!ok_func) {
                    ok_func = read_py_unicode(co_name, func_buf, sizeof(func_buf), nlen);
                }

                if (ok_file && ok_func) {
                    int lineno = firstlineno;
                    if (py_code_addr2line && valid_code_ptr(prev_instr)) {
                        const uint8_t* code_start = cb + 192;
                        if (prev_instr >= code_start && (prev_instr - code_start) < 65536) {
                            int byte_off = static_cast<int>(prev_instr - code_start);
                            int exact = py_code_addr2line(const_cast<void*>(f_code), byte_off);
                            if (exact > 0) lineno = exact;
                        }
                    }

                    const char* sf = short_filename(file_buf, flen);
                    int n = std::snprintf(
                        out_buf + pos,
                        out_cap - pos,
                        "%s%s:%d:%s",
                        captured > 0 ? " <- " : "",
                        sf,
                        lineno,
                        func_buf);
                    if (n > 0 && static_cast<size_t>(n) < out_cap - pos) {
                        pos += static_cast<size_t>(n);
                        ++captured;
                    } else {
                        break;
                    }
                }
            }
            frame = prev_frame;
        }
        return pos;
    }
};

// ---------------------------------------------------------------------------
// Global Agent State
// ---------------------------------------------------------------------------

struct ApiEntryState {
    uint64_t enter_ns = 0;
    uint32_t cbid = 0;
    uint64_t bytes = 0;
    uint32_t copy_kind = 0;
};

struct GraphCaptureSession {
    uint64_t capture_id = 0;
    uint64_t stream_key = 0;
    uint32_t node_count = 0;
    std::vector<CprofGraphNodeRecord> nodes;
};

thread_local ApiEntryState tls_api;
thread_local int tls_capture_depth = 0;
thread_local bool tls_in_runtime_launch = false;
thread_local GraphCaptureSession* tls_capture_session = nullptr;

class AgentState {
public:
    static constexpr size_t kMaxDevices = 64;

    StringInterner interner;
    PyStackResolver py_stack;
    ActivityBufferPool buf_pool;

    CUpti_SubscriberHandle subscriber = nullptr;
    std::atomic<bool> cupti_initialized{false};
    std::atomic<bool> armed{false};
    std::atomic<bool> shutdown_requested{false};

    // Dynamic launch callback gating: 0% dormant & non-capture launch overhead,
    // refcounted across threads so concurrent multi-thread captures stay 100% accurate.
    std::mutex capture_cb_mu;
    std::atomic<uint32_t> active_captures{0};

    // CUDA 12 cuGraphLaunch STOP deadlock guard
    std::atomic<uint32_t> inflight_graph_launches{0};
    std::atomic<bool> gate_graph_launches{false};

    // Capture configuration
    uint32_t mode = CPROF_MODE_EXACT;
    uint64_t capacity = 131072;
    uint64_t sync_stack_threshold_ns = 100000; // 100 us
    uint64_t trigger_idle_ns = 0;
    uint64_t trigger_sync_ns = 0;
    uint64_t trigger_pre_ns = 50000000ULL;
    uint64_t trigger_post_ns = 50000000ULL;

    // Event buffer (exact or trigger ring); lock ordering: buf_mu is a leaf lock (never takes graph_mu)
    std::mutex buf_mu;
    std::vector<CprofEventRecord> ring;
    uint64_t next_seq = 1;
    uint64_t dropped_events = 0;
    uint64_t window_start_ns = 0;
    uint64_t window_end_ns = 0;
    // Per-device GPU watermark prevents multi-GPU single-process streams from masking each other's gaps!
    uint64_t last_gpu_end_ns[kMaxDevices] = {};

    // Trigger Ring 2.0 state
    std::atomic<bool> trigger_fired{false};
    std::atomic<uint32_t> trigger_kind{CPROF_TRIGGER_NONE};
    std::atomic<uint32_t> trigger_pid{0};
    std::atomic<uint64_t> trigger_ts_ns{0};

    // Cross-process SHM trigger coordination
    int shm_fd = -1;
    CprofShmTrigger* shm_ptr = nullptr;
    uint64_t shm_baseline_epoch = 0;

    // Capture-Time CUDA Graph Attribution (supports single-thread, multi-stream, and cross-thread capture)
    std::mutex graph_mu;
    uint64_t next_capture_id = 1;
    std::vector<CprofGraphNodeRecord> graph_nodes;
    std::unordered_map<uint64_t, GraphCaptureSession*> stream_to_capture;
    std::unordered_map<uint64_t, std::pair<size_t, size_t>> graph_ptr_to_range;
    std::unordered_map<uint64_t, std::pair<size_t, size_t>> exec_ptr_to_range;
    std::unordered_map<uint32_t, uint64_t> corr_to_exec_ptr;
    std::unordered_map<uint32_t, uint64_t> graph_id_bound;

    // Socket control
    int listen_fd = -1;
    std::string sock_path;
    pid_t owner_pid = 0;

    void check_shm_peer_trigger(uint64_t now_ns) {
        if (!shm_ptr || mode != CPROF_MODE_TRIGGER_RING || trigger_fired.load(std::memory_order_acquire)) {
            return;
        }
        uint64_t epoch = __atomic_load_n(&shm_ptr->trigger_epoch, __ATOMIC_ACQUIRE);
        if (epoch > shm_baseline_epoch) {
            uint64_t ts = __atomic_load_n(&shm_ptr->trigger_ts_ns, __ATOMIC_ACQUIRE);
            uint32_t tpid = __atomic_load_n(&shm_ptr->trigger_pid, __ATOMIC_ACQUIRE);
            uint32_t tkind = __atomic_load_n(&shm_ptr->trigger_kind, __ATOMIC_ACQUIRE);
            if (ts == 0) ts = now_ns;
            bool expected = false;
            if (trigger_fired.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
                trigger_ts_ns.store(ts, std::memory_order_release);
                trigger_pid.store(tpid, std::memory_order_release);
                trigger_kind.store(tkind != 0 ? tkind : CPROF_TRIGGER_PEER_SHM, std::memory_order_release);
            }
        }
    }

    void fire_trigger(uint32_t kind, uint64_t ts_ns, const char* reason) {
        if (mode != CPROF_MODE_TRIGGER_RING) return;
        bool expected = false;
        if (!trigger_fired.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
            return;
        }
        uint32_t self_pid = static_cast<uint32_t>(getpid());
        trigger_ts_ns.store(ts_ns, std::memory_order_release);
        trigger_pid.store(self_pid, std::memory_order_release);
        trigger_kind.store(kind, std::memory_order_release);

        if (shm_ptr) {
            __atomic_store_n(&shm_ptr->trigger_ts_ns, ts_ns, __ATOMIC_RELEASE);
            __atomic_store_n(&shm_ptr->trigger_pid, self_pid, __ATOMIC_RELEASE);
            __atomic_store_n(&shm_ptr->trigger_kind, kind, __ATOMIC_RELEASE);
            if (reason) {
                std::strncpy(shm_ptr->reason, reason, sizeof(shm_ptr->reason) - 1);
                shm_ptr->reason[sizeof(shm_ptr->reason) - 1] = '\0';
            }
            __atomic_fetch_add(&shm_ptr->trigger_epoch, 1, __ATOMIC_ACQ_REL);
        }
    }

    inline void push_event_locked(CprofEventRecord& rec) {
        if (mode == CPROF_MODE_TRIGGER_RING && trigger_fired.load(std::memory_order_acquire)) {
            uint64_t t_ts = trigger_ts_ns.load(std::memory_order_acquire);
            // Filter strictly by THIS record's timestamp; never freeze globally before CUPTI flush!
            if (rec.start_ns > t_ts + trigger_post_ns) {
                return;
            }
        }

        if (ring.empty()) {
            ++dropped_events;
            return;
        }

        if (mode == CPROF_MODE_EXACT || mode == CPROF_MODE_WHOLE_GRAPH) {
            if (next_seq - 1 >= capacity) {
                ++dropped_events;
                return;
            }
            rec.seq = next_seq++;
            ring[(rec.seq - 1) % capacity] = rec;
        } else {
            rec.seq = next_seq++;
            ring[(rec.seq - 1) % capacity] = rec;
        }

        if (mode == CPROF_MODE_TRIGGER_RING && trigger_idle_ns > 0 &&
            (rec.kind == CPROF_EVENT_KERNEL || rec.kind == CPROF_EVENT_MEMCPY ||
             rec.kind == CPROF_EVENT_MEMCPY_P2P || rec.kind == CPROF_EVENT_GRAPH_TRACE)) {
            size_t dev = rec.device_id < kMaxDevices ? static_cast<size_t>(rec.device_id) : 0;
            uint64_t prev_end = last_gpu_end_ns[dev];
            if (prev_end > 0 && rec.start_ns > prev_end) {
                uint64_t gap = rec.start_ns - prev_end;
                if (gap >= trigger_idle_ns) {
                    fire_trigger(CPROF_TRIGGER_GPU_IDLE, rec.start_ns, "gpu_idle_gap");
                }
            }
            if (rec.end_ns > last_gpu_end_ns[dev]) {
                last_gpu_end_ns[dev] = rec.end_ns;
            }
        }
    }

    void push_event(CprofEventRecord rec) {
        if (!armed.load(std::memory_order_acquire)) return;
        uint64_t now = rec.end_ns > 0 ? rec.end_ns : monotonic_ns();
        check_shm_peer_trigger(now);
        std::lock_guard<std::mutex> g(buf_mu);
        push_event_locked(rec);
    }

    void push_events_batch(std::vector<CprofEventRecord>& batch) {
        if (batch.empty() || !armed.load(std::memory_order_acquire)) return;
        check_shm_peer_trigger(monotonic_ns());
        // Sort by (device_id, start_ns) before per-device idle-gap evaluation so concurrent streams
        // delivered out-of-order within one CUPTI buffer never produce false gaps.
        if (mode == CPROF_MODE_TRIGGER_RING && trigger_idle_ns > 0 && batch.size() > 1) {
            std::sort(batch.begin(), batch.end(), [](const CprofEventRecord& x, const CprofEventRecord& y) {
                if (x.device_id != y.device_id) return x.device_id < y.device_id;
                return x.start_ns < y.start_ns;
            });
        }
        std::lock_guard<std::mutex> g(buf_mu);
        for (auto& rec : batch) {
            push_event_locked(rec);
        }
    }

    void bind_graph_id_if_needed(uint32_t correlation_id, uint32_t graph_id) {
        if (graph_id == 0) return;
        std::lock_guard<std::mutex> g(graph_mu);
        if (graph_id_bound.find(graph_id) != graph_id_bound.end()) return;
        auto cit = corr_to_exec_ptr.find(correlation_id);
        if (cit == corr_to_exec_ptr.end()) return;
        uint64_t exec_ptr = cit->second;
        auto eit = exec_ptr_to_range.find(exec_ptr);
        if (eit == exec_ptr_to_range.end()) return;
        size_t start = eit->second.first;
        size_t cnt = eit->second.second;
        for (size_t i = 0; i < cnt && start + i < graph_nodes.size(); ++i) {
            graph_nodes[start + i].graph_id = graph_id;
        }
        graph_id_bound[graph_id] = exec_ptr;
    }

    void attach_shm(const char* name) {
        detach_shm();
        if (!name || name[0] == '\0') return;
        int fd = shm_open(name, O_RDWR, 0600);
        if (fd < 0) return;
        void* p = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) {
            close(fd);
            return;
        }
        auto* shm = static_cast<CprofShmTrigger*>(p);
        if (shm->magic != CPROF_SHM_MAGIC || shm->version != CPROF_SHM_VERSION) {
            munmap(p, 4096);
            close(fd);
            return;
        }
        shm_fd = fd;
        shm_ptr = shm;
        shm_baseline_epoch = __atomic_load_n(&shm->trigger_epoch, __ATOMIC_ACQUIRE);
    }

    void detach_shm() {
        if (shm_ptr) {
            munmap(shm_ptr, 4096);
            shm_ptr = nullptr;
        }
        if (shm_fd >= 0) {
            close(shm_fd);
            shm_fd = -1;
        }
        shm_baseline_epoch = 0;
    }
};

AgentState& agent() {
    static AgentState* instance = new AgentState();
    return *instance;
}

// ---------------------------------------------------------------------------
// Dynamic Launch Callback Gating (0% Dormant / Non-Capture Launch Overhead)
// ---------------------------------------------------------------------------

void set_launch_callbacks(AgentState& a, uint32_t enable) {
    if (!a.subscriber) return;
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz);
}

void acquire_capture_launch_hooks(AgentState& a) {
    std::lock_guard<std::mutex> g(a.capture_cb_mu);
    if (a.active_captures.fetch_add(1, std::memory_order_acq_rel) == 0) {
        set_launch_callbacks(a, 1);
    }
}

void release_capture_launch_hooks(AgentState& a) {
    std::lock_guard<std::mutex> g(a.capture_cb_mu);
    uint32_t prev = a.active_captures.load(std::memory_order_acquire);
    if (prev == 0) return;
    if (a.active_captures.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        set_launch_callbacks(a, 0);
    }
}

// ---------------------------------------------------------------------------
// CUPTI Activity Buffer Callbacks (Pooled + Batched + Per-Callback Local Cache)
// ---------------------------------------------------------------------------

void CUPTIAPI buffer_requested(uint8_t** buffer, size_t* size, size_t* maxNumRecords) {
    uint8_t* ptr = agent().buf_pool.acquire();
    if (!ptr) {
        *buffer = nullptr;
        *size = 0;
        *maxNumRecords = 0;
        return;
    }
    *buffer = ptr;
    *size = ActivityBufferPool::kBufSize;
    *maxNumRecords = 0;
}

void CUPTIAPI buffer_completed(CUcontext /*ctx*/, uint32_t /*streamId*/,
                               uint8_t* buffer, size_t /*size*/, size_t validSize) {
    auto& a = agent();
    bool keep_in_pool = a.armed.load(std::memory_order_acquire);
    if (validSize > 0 && keep_in_pool) {
        LocalSymbolCache local_syms;
        std::vector<CprofEventRecord> batch;
        batch.reserve(512);
        uint32_t last_bound_gid = 0;

        CUpti_Activity* record = nullptr;
        CUptiResult status;
        while ((status = cuptiActivityGetNextRecord(buffer, validSize, &record)) == CUPTI_SUCCESS) {
            switch (record->kind) {
                case CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL:
                case CUPTI_ACTIVITY_KIND_KERNEL: {
                    auto* k = reinterpret_cast<const CUpti_ActivityKernel9*>(record);
                    CprofEventRecord ev{};
                    ev.start_ns = k->start;
                    ev.end_ns = k->end;
                    ev.kind = CPROF_EVENT_KERNEL;
                    ev.device_id = k->deviceId;
                    ev.context_id = k->contextId;
                    ev.stream_id = k->streamId;
                    ev.correlation_id = k->correlationId;
                    ev.name_id = local_syms.intern(a.interner, k->name);
                    ev.graph_id = k->graphId;
                    ev.graph_node_id = k->graphNodeId;
                    ev.grid_x = k->gridX;
                    ev.grid_y = k->gridY;
                    ev.grid_z = k->gridZ;
                    ev.block_x = k->blockX;
                    ev.block_y = k->blockY;
                    ev.block_z = k->blockZ;
                    ev.registers_per_thread = k->registersPerThread;
                    ev.static_shared_mem = static_cast<uint32_t>(k->staticSharedMemory);
                    ev.dynamic_shared_mem = static_cast<uint32_t>(k->dynamicSharedMemory);
                    ev.local_mem_per_thread = k->localMemoryPerThread;
                    if (k->localMemoryPerThread > 0) {
                        ev.flags |= CPROF_FLAG_REGISTER_SPILL;
                    }
                    if (k->graphId != 0 && k->graphId != last_bound_gid) {
                        a.bind_graph_id_if_needed(k->correlationId, k->graphId);
                        last_bound_gid = k->graphId;
                    }
                    batch.push_back(ev);
                    break;
                }
                case CUPTI_ACTIVITY_KIND_MEMCPY: {
                    auto* m = reinterpret_cast<const CUpti_ActivityMemcpy6*>(record);
                    CprofEventRecord ev{};
                    ev.start_ns = m->start;
                    ev.end_ns = m->end;
                    ev.kind = CPROF_EVENT_MEMCPY;
                    ev.device_id = m->deviceId;
                    ev.context_id = m->contextId;
                    ev.stream_id = m->streamId;
                    ev.correlation_id = m->correlationId;
                    ev.bytes = m->bytes;
                    ev.copy_kind = m->copyKind;
                    ev.src_mem_kind = m->srcKind;
                    ev.dst_mem_kind = m->dstKind;
                    if (m->srcKind == CUPTI_ACTIVITY_MEMORY_KIND_PAGEABLE) {
                        ev.flags |= CPROF_FLAG_PAGEABLE_SRC;
                    }
                    if (m->dstKind == CUPTI_ACTIVITY_MEMORY_KIND_PAGEABLE) {
                        ev.flags |= CPROF_FLAG_PAGEABLE_DST;
                    }
                    batch.push_back(ev);
                    break;
                }
                case CUPTI_ACTIVITY_KIND_MEMCPY2: {
                    auto* m = reinterpret_cast<const CUpti_ActivityMemcpyPtoP4*>(record);
                    CprofEventRecord ev{};
                    ev.start_ns = m->start;
                    ev.end_ns = m->end;
                    ev.kind = CPROF_EVENT_MEMCPY_P2P;
                    ev.device_id = m->srcDeviceId;
                    ev.context_id = m->dstDeviceId;
                    ev.stream_id = m->streamId;
                    ev.correlation_id = m->correlationId;
                    ev.bytes = m->bytes;
                    ev.copy_kind = m->copyKind;
                    ev.src_mem_kind = m->srcKind;
                    ev.dst_mem_kind = m->dstKind;
                    batch.push_back(ev);
                    break;
                }
                case CUPTI_ACTIVITY_KIND_MEMSET: {
                    auto* ms = reinterpret_cast<const CUpti_ActivityMemset4*>(record);
                    CprofEventRecord ev{};
                    ev.start_ns = ms->start;
                    ev.end_ns = ms->end;
                    ev.kind = CPROF_EVENT_MEMSET;
                    ev.device_id = ms->deviceId;
                    ev.context_id = ms->contextId;
                    ev.stream_id = ms->streamId;
                    ev.correlation_id = ms->correlationId;
                    ev.bytes = ms->bytes;
                    batch.push_back(ev);
                    break;
                }
                case CUPTI_ACTIVITY_KIND_GRAPH_TRACE: {
                    auto* gt = reinterpret_cast<const CUpti_ActivityGraphTrace2*>(record);
                    CprofEventRecord ev{};
                    ev.start_ns = gt->start;
                    ev.end_ns = gt->end;
                    ev.kind = CPROF_EVENT_GRAPH_TRACE;
                    ev.device_id = gt->deviceId;
                    ev.context_id = gt->contextId;
                    ev.stream_id = gt->streamId;
                    ev.correlation_id = gt->correlationId;
                    ev.graph_id = gt->graphId;
                    ev.flags |= CPROF_FLAG_WHOLE_GRAPH;
                    if (gt->graphId != 0 && gt->graphId != last_bound_gid) {
                        a.bind_graph_id_if_needed(gt->correlationId, gt->graphId);
                        last_bound_gid = gt->graphId;
                    }
                    batch.push_back(ev);
                    break;
                }
                default:
                    break;
            }
        }
        a.push_events_batch(batch);

        size_t dropped = 0;
        if (cuptiActivityGetNumDroppedRecords(nullptr, 0, &dropped) == CUPTI_SUCCESS && dropped > 0) {
            std::lock_guard<std::mutex> g(a.buf_mu);
            a.dropped_events += dropped;
        }
    }
    a.buf_pool.release(buffer, keep_in_pool);
}

// ---------------------------------------------------------------------------
// CUPTI Runtime & Driver Callbacks
// ---------------------------------------------------------------------------

void record_captured_kernel_node(AgentState& a, uint64_t stream_key, CprofGraphNodeRecord node) {
    // Capture Python stack & intern strings before taking graph_mu to minimize lock hold time.
    char stack_buf[1024];
    size_t slen = a.py_stack.capture(stack_buf, sizeof(stack_buf), 6);
    if (slen > 0) {
        node.stack_id = a.interner.intern_n(stack_buf, slen);
    }
    node.flags = CPROF_FLAG_CAPTURE_NODE;

    std::lock_guard<std::mutex> g(a.graph_mu);
    GraphCaptureSession* sess = nullptr;
    if (stream_key != 0) {
        auto it = a.stream_to_capture.find(stream_key);
        if (it != a.stream_to_capture.end()) {
            sess = it->second;
        }
    }
    // Fallback to thread-local capturing session for multi-stream forked capture (e.g. NCCL stream
    // joined to a PyTorch compute stream via cudaEventRecord + cudaStreamWaitEvent).
    if (!sess && tls_capture_depth > 0 && tls_capture_session) {
        sess = tls_capture_session;
    }
    if (!sess) return;
    node.capture_id = sess->capture_id;
    node.node_index = sess->node_count++;
    sess->nodes.push_back(node);
}

void handle_runtime_api(AgentState& a, CUpti_CallbackId cbid, const CUpti_CallbackData* cb) {
    if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_v10000 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_ptsz_v10000 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_v12030 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_ptsz_v12030) {
        if (cb->callbackSite == CUPTI_API_EXIT) {
            if (cb->functionReturnValue &&
                *reinterpret_cast<const cudaError_t*>(cb->functionReturnValue) != cudaSuccess) {
                return;
            }
            uint64_t stream_key = 0;
            if (cb->functionParams) {
                // Both cudaStreamBeginCapture_v10000_params and
                // cudaStreamBeginCaptureToGraph_v12030_params have cudaStream_t stream first.
                auto* p = reinterpret_cast<const cudaStreamBeginCapture_v10000_params*>(cb->functionParams);
                stream_key = reinterpret_cast<uint64_t>(p->stream);
            }
            bool started_new = false;
            ++tls_capture_depth;
            {
                std::lock_guard<std::mutex> g(a.graph_mu);
                GraphCaptureSession* sess = nullptr;
                if (stream_key != 0) {
                    auto it = a.stream_to_capture.find(stream_key);
                    if (it != a.stream_to_capture.end()) {
                        sess = it->second;
                    }
                }
                if (!sess) {
                    sess = new GraphCaptureSession();
                    sess->capture_id = a.next_capture_id++;
                    sess->stream_key = stream_key;
                    if (stream_key != 0) {
                        a.stream_to_capture[stream_key] = sess;
                    }
                    started_new = true;
                }
                if (!tls_capture_session) {
                    tls_capture_session = sess;
                }
            }
            if (started_new) {
                acquire_capture_launch_hooks(a);
            }
        }
        return;
    }

    if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_v10000 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_ptsz_v10000) {
        if (cb->callbackSite == CUPTI_API_EXIT) {
            uint64_t stream_key = 0;
            uint64_t graph_ptr = 0;
            if (cb->functionParams) {
                auto* p = reinterpret_cast<const cudaStreamEndCapture_v10000_params*>(cb->functionParams);
                stream_key = reinterpret_cast<uint64_t>(p->stream);
                if (p->pGraph && *(p->pGraph)) {
                    graph_ptr = reinterpret_cast<uint64_t>(*(p->pGraph));
                }
            }
            if (tls_capture_depth > 0) {
                --tls_capture_depth;
            }
            GraphCaptureSession* finished = nullptr;
            {
                std::lock_guard<std::mutex> g(a.graph_mu);
                if (stream_key != 0) {
                    auto it = a.stream_to_capture.find(stream_key);
                    if (it != a.stream_to_capture.end()) {
                        finished = it->second;
                        a.stream_to_capture.erase(it);
                    }
                }
                if (!finished && tls_capture_depth == 0 && tls_capture_session) {
                    finished = tls_capture_session;
                    if (finished->stream_key != 0) {
                        a.stream_to_capture.erase(finished->stream_key);
                    }
                }
                if (finished) {
                    if (tls_capture_session == finished) {
                        tls_capture_session = nullptr;
                    }
                    size_t start_idx = a.graph_nodes.size();
                    size_t cnt = finished->nodes.size();
                    for (auto& n : finished->nodes) {
                        a.graph_nodes.push_back(n);
                    }
                    if (graph_ptr != 0) {
                        a.graph_ptr_to_range[graph_ptr] = {start_idx, cnt};
                    }
                }
            }
            if (finished) {
                delete finished;
                release_capture_launch_hooks(a);
            }
        }
        return;
    }

    if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_v7000 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaLaunchKernel_ptsz_v7000) {
        if (cb->callbackSite == CUPTI_API_EXIT) {
            tls_in_runtime_launch = false;
            return;
        }
        if (a.active_captures.load(std::memory_order_acquire) == 0) {
            return;
        }
        if (cb->callbackSite == CUPTI_API_ENTER) {
            tls_in_runtime_launch = true;
            CprofGraphNodeRecord node{};
            if (cb->symbolName && cb->symbolName[0] != '\0') {
                node.name_id = a.interner.intern(cb->symbolName);
            } else {
                node.name_id = a.interner.intern("cudaLaunchKernel");
            }
            uint64_t stream_key = 0;
            if (cb->functionParams) {
                auto* p = reinterpret_cast<const cudaLaunchKernel_v7000_params*>(cb->functionParams);
                node.grid_x = static_cast<int32_t>(p->gridDim.x);
                node.grid_y = static_cast<int32_t>(p->gridDim.y);
                node.grid_z = static_cast<int32_t>(p->gridDim.z);
                node.block_x = static_cast<int32_t>(p->blockDim.x);
                node.block_y = static_cast<int32_t>(p->blockDim.y);
                node.block_z = static_cast<int32_t>(p->blockDim.z);
                stream_key = reinterpret_cast<uint64_t>(p->stream);
            }
            record_captured_kernel_node(a, stream_key, node);
        }
        return;
    }

    if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v12000 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithFlags_v11040 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithParams_v12000 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithParams_ptsz_v12000) {
        if (cb->callbackSite == CUPTI_API_EXIT && cb->functionParams) {
            uint64_t graph_ptr = 0;
            uint64_t exec_ptr = 0;
            if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v12000) {
                auto* p = reinterpret_cast<const cudaGraphInstantiate_v12000_params*>(cb->functionParams);
                graph_ptr = reinterpret_cast<uint64_t>(p->graph);
                if (p->pGraphExec && *(p->pGraphExec)) exec_ptr = reinterpret_cast<uint64_t>(*(p->pGraphExec));
            } else if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithFlags_v11040) {
                auto* p = reinterpret_cast<const cudaGraphInstantiateWithFlags_v11040_params*>(cb->functionParams);
                graph_ptr = reinterpret_cast<uint64_t>(p->graph);
                if (p->pGraphExec && *(p->pGraphExec)) exec_ptr = reinterpret_cast<uint64_t>(*(p->pGraphExec));
            } else {
                auto* p = reinterpret_cast<const cudaGraphInstantiateWithParams_v12000_params*>(cb->functionParams);
                graph_ptr = reinterpret_cast<uint64_t>(p->graph);
                if (p->pGraphExec && *(p->pGraphExec)) exec_ptr = reinterpret_cast<uint64_t>(*(p->pGraphExec));
            }
            if (graph_ptr != 0 && exec_ptr != 0) {
                std::lock_guard<std::mutex> g(a.graph_mu);
                auto it = a.graph_ptr_to_range.find(graph_ptr);
                if (it != a.graph_ptr_to_range.end()) {
                    a.exec_ptr_to_range[exec_ptr] = it->second;
                    for (size_t i = 0; i < it->second.second && it->second.first + i < a.graph_nodes.size(); ++i) {
                        a.graph_nodes[it->second.first + i].graph_exec_ptr = exec_ptr;
                    }
                }
            }
        }
        return;
    }

    if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000) {
        if (cb->callbackSite == CUPTI_API_ENTER) {
            while (a.gate_graph_launches.load(std::memory_order_acquire)) {
                usleep(50);
            }
            a.inflight_graph_launches.fetch_add(1, std::memory_order_acq_rel);
            if (cb->functionParams) {
                auto* p = reinterpret_cast<const cudaGraphLaunch_v10000_params*>(cb->functionParams);
                uint64_t exec_ptr = reinterpret_cast<uint64_t>(p->graphExec);
                if (exec_ptr != 0 && a.armed.load(std::memory_order_acquire)) {
                    std::lock_guard<std::mutex> g(a.graph_mu);
                    a.corr_to_exec_ptr[cb->correlationId] = exec_ptr;
                }
            }
            tls_api.enter_ns = monotonic_ns();
            tls_api.cbid = cbid;
        } else {
            a.inflight_graph_launches.fetch_sub(1, std::memory_order_acq_rel);
            if (a.armed.load(std::memory_order_acquire)) {
                CprofEventRecord ev{};
                ev.start_ns = tls_api.enter_ns;
                ev.end_ns = monotonic_ns();
                ev.kind = CPROF_EVENT_CUDA_API;
                ev.tid = current_tid();
                ev.correlation_id = cb->correlationId;
                ev.name_id = a.interner.intern("cudaGraphLaunch");
                ev.api_cbid = cbid;
                a.push_event(ev);
            }
        }
        return;
    }

    if (!a.armed.load(std::memory_order_acquire)) return;

    bool is_sync =
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_v3020 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_ptsz_v7000 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSynchronize_v3020 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaEventSynchronize_v3020;

    bool is_sync_memcpy =
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_v3020 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_ptds_v7000;

    bool is_alloc =
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_v11020 ||
        cbid == CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_v11020;

    if (!is_sync && !is_sync_memcpy && !is_alloc) return;

    if (cb->callbackSite == CUPTI_API_ENTER) {
        tls_api.enter_ns = monotonic_ns();
        tls_api.cbid = cbid;
        tls_api.bytes = 0;
        tls_api.copy_kind = 0;
        if (is_sync_memcpy && cb->functionParams) {
            auto* p = reinterpret_cast<const cudaMemcpy_v3020_params*>(cb->functionParams);
            tls_api.bytes = p->count;
            tls_api.copy_kind = static_cast<uint32_t>(p->kind);
        } else if (cbid == CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020 && cb->functionParams) {
            auto* p = reinterpret_cast<const cudaMalloc_v3020_params*>(cb->functionParams);
            tls_api.bytes = p->size;
        }
    } else if (cb->callbackSite == CUPTI_API_EXIT && tls_api.cbid == cbid) {
        uint64_t end_ns = monotonic_ns();
        uint64_t dur_ns = end_ns > tls_api.enter_ns ? (end_ns - tls_api.enter_ns) : 0;

        CprofEventRecord ev{};
        ev.start_ns = tls_api.enter_ns;
        ev.end_ns = end_ns;
        ev.kind = is_alloc ? CPROF_EVENT_ALLOC : CPROF_EVENT_SYNC;
        ev.tid = current_tid();
        ev.correlation_id = cb->correlationId;
        ev.api_cbid = cbid;
        ev.bytes = tls_api.bytes;
        ev.copy_kind = static_cast<uint8_t>(tls_api.copy_kind);
        ev.name_id = a.interner.intern(cb->functionName ? cb->functionName : "cudaSync");
        if (is_sync || is_sync_memcpy) {
            ev.flags |= CPROF_FLAG_IMPLICIT_SYNC;
        }

        if (is_sync || is_sync_memcpy || dur_ns >= a.sync_stack_threshold_ns) {
            char stack_buf[1024];
            size_t slen = a.py_stack.capture(stack_buf, sizeof(stack_buf), 6);
            if (slen > 0) {
                ev.stack_id = a.interner.intern_n(stack_buf, slen);
            }
        }

        a.push_event(ev);

        if (a.mode == CPROF_MODE_TRIGGER_RING && a.trigger_sync_ns > 0 &&
            (is_sync || is_sync_memcpy) && dur_ns >= a.trigger_sync_ns) {
            a.fire_trigger(CPROF_TRIGGER_SYNC_STALL, tls_api.enter_ns, "implicit_sync_stall");
        }
    }
}

void handle_driver_api(AgentState& a, CUpti_CallbackId cbid, const CUpti_CallbackData* cb) {
    if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx ||
         cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz) &&
        !tls_in_runtime_launch &&
        a.active_captures.load(std::memory_order_acquire) > 0) {
        if (cb->callbackSite == CUPTI_API_ENTER) {
            CprofGraphNodeRecord node{};
            if (cb->symbolName && cb->symbolName[0] != '\0') {
                node.name_id = a.interner.intern(cb->symbolName);
            } else {
                node.name_id = a.interner.intern("cuLaunchKernel");
            }
            uint64_t stream_key = 0;
            if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel ||
                 cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz) && cb->functionParams) {
                auto* p = reinterpret_cast<const cuLaunchKernel_params*>(cb->functionParams);
                node.grid_x = static_cast<int32_t>(p->gridDimX);
                node.grid_y = static_cast<int32_t>(p->gridDimY);
                node.grid_z = static_cast<int32_t>(p->gridDimZ);
                node.block_x = static_cast<int32_t>(p->blockDimX);
                node.block_y = static_cast<int32_t>(p->blockDimY);
                node.block_z = static_cast<int32_t>(p->blockDimZ);
                stream_key = reinterpret_cast<uint64_t>(p->hStream);
            } else if ((cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx ||
                        cbid == CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz) && cb->functionParams) {
                auto* p = reinterpret_cast<const cuLaunchKernelEx_params*>(cb->functionParams);
                if (p->config) {
                    node.grid_x = static_cast<int32_t>(p->config->gridDimX);
                    node.grid_y = static_cast<int32_t>(p->config->gridDimY);
                    node.grid_z = static_cast<int32_t>(p->config->gridDimZ);
                    node.block_x = static_cast<int32_t>(p->config->blockDimX);
                    node.block_y = static_cast<int32_t>(p->config->blockDimY);
                    node.block_z = static_cast<int32_t>(p->config->blockDimZ);
                    stream_key = reinterpret_cast<uint64_t>(p->config->hStream);
                }
            }
            record_captured_kernel_node(a, stream_key, node);
        }
        return;
    }

    if (cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch ||
        cbid == CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz) {
        if (cb->callbackSite == CUPTI_API_ENTER) {
            while (a.gate_graph_launches.load(std::memory_order_acquire)) {
                usleep(50);
            }
            a.inflight_graph_launches.fetch_add(1, std::memory_order_acq_rel);
        } else {
            a.inflight_graph_launches.fetch_sub(1, std::memory_order_acq_rel);
        }
    }
}

void CUPTIAPI cupti_callback(void* /*userdata*/, CUpti_CallbackDomain domain,
                             CUpti_CallbackId cbid, const void* cbdata) {
    auto& a = agent();
    const auto* cb = static_cast<const CUpti_CallbackData*>(cbdata);
    if (!cb) return;
    if (domain == CUPTI_CB_DOMAIN_RUNTIME_API) {
        handle_runtime_api(a, cbid, cb);
    } else if (domain == CUPTI_CB_DOMAIN_DRIVER_API) {
        handle_driver_api(a, cbid, cb);
    }
}

// ---------------------------------------------------------------------------
// CUPTI Lifecycle
// ---------------------------------------------------------------------------

bool ensure_cupti_subscribed(AgentState& a, std::string& err) {
    if (a.cupti_initialized.load(std::memory_order_acquire)) return true;

    CUptiResult res = cuptiSubscribe(&a.subscriber, cupti_callback, nullptr);
    if (res != CUPTI_SUCCESS) {
        const char* s = nullptr;
        cuptiGetResultString(res, &s);
        err = std::string("cuptiSubscribe failed: ") + (s ? s : "unknown");
        return false;
    }
    cuptiActivityRegisterTimestampCallback(cupti_timestamp_cb);
    cuptiActivityRegisterCallbacks(buffer_requested, buffer_completed);

    // Keep ONLY ultra-low-frequency CUDA Graph capture lifecycle hooks enabled while dormant.
    // High-frequency LaunchKernel hooks stay 100% OFF until active_captures transitions 0 -> 1!
    cuptiEnableCallback(1, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_v10000);
    cuptiEnableCallback(1, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCapture_ptsz_v10000);
    cuptiEnableCallback(1, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_v12030);
    cuptiEnableCallback(1, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamBeginCaptureToGraph_ptsz_v12030);
    cuptiEnableCallback(1, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_v10000);
    cuptiEnableCallback(1, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamEndCapture_ptsz_v10000);
    cuptiEnableCallback(1, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiate_v12000);
    cuptiEnableCallback(1, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithFlags_v11040);
    cuptiEnableCallback(1, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithParams_v12000);
    cuptiEnableCallback(1, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphInstantiateWithParams_ptsz_v12000);

    a.cupti_initialized.store(true, std::memory_order_release);
    return true;
}

void set_armed_callbacks(AgentState& a, uint32_t enable) {
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_v3020);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaStreamSynchronize_ptsz_v7000);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaDeviceSynchronize_v3020);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaEventSynchronize_v3020);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_v3020);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMemcpy_ptds_v7000);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMalloc_v3020);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaFree_v3020);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaMallocAsync_v11020);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaFreeAsync_v11020);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_RUNTIME_API, CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch);
    cuptiEnableCallback(enable, a.subscriber, CUPTI_CB_DOMAIN_DRIVER_API, CUPTI_DRIVER_TRACE_CBID_cuGraphLaunch_ptsz);
}

bool arm_capture(AgentState& a, const CprofControlRequest& req, std::string& err) {
    if (!ensure_cupti_subscribed(a, err)) return false;

    {
        std::lock_guard<std::mutex> g(a.buf_mu);
        a.mode = req.mode != 0 ? req.mode : CPROF_MODE_EXACT;
        a.capacity = req.capacity >= 1024 ? req.capacity : 131072;
        if (a.capacity > 2000000) a.capacity = 2000000;
        a.ring.assign(static_cast<size_t>(a.capacity), CprofEventRecord{});
        a.next_seq = 1;
        a.dropped_events = 0;
        std::memset(a.last_gpu_end_ns, 0, sizeof(a.last_gpu_end_ns));
        a.window_start_ns = monotonic_ns();
        a.window_end_ns = 0;
    }

    a.sync_stack_threshold_ns = req.sync_stack_threshold_ns > 0 ? req.sync_stack_threshold_ns : 100000;
    a.trigger_idle_ns = req.trigger_idle_ns;
    a.trigger_sync_ns = req.trigger_sync_ns;
    a.trigger_pre_ns = req.trigger_pre_ns > 0 ? req.trigger_pre_ns : 50000000ULL;
    a.trigger_post_ns = req.trigger_post_ns > 0 ? req.trigger_post_ns : 50000000ULL;
    a.trigger_fired.store(false, std::memory_order_release);
    a.trigger_kind.store(CPROF_TRIGGER_NONE, std::memory_order_release);
    a.trigger_pid.store(0, std::memory_order_release);
    a.trigger_ts_ns.store(0, std::memory_order_release);

    a.attach_shm(req.shm_name);

    a.armed.store(true, std::memory_order_release);
    set_armed_callbacks(a, 1);

    if (a.mode == CPROF_MODE_WHOLE_GRAPH) {
        cuptiActivityEnable(CUPTI_ACTIVITY_KIND_GRAPH_TRACE);
    } else {
        cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    }
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMCPY2);
    cuptiActivityEnable(CUPTI_ACTIVITY_KIND_MEMSET);
    return true;
}

void stop_capture(AgentState& a) {
    if (!a.armed.load(std::memory_order_acquire)) return;

    a.check_shm_peer_trigger(monotonic_ns());

    a.gate_graph_launches.store(true, std::memory_order_release);
    uint64_t wait_start = monotonic_ns();
    while (a.inflight_graph_launches.load(std::memory_order_acquire) > 0 &&
           (monotonic_ns() - wait_start) < 500000000ULL) {
        usleep(100);
    }

    if (a.mode == CPROF_MODE_WHOLE_GRAPH) {
        cuptiActivityDisable(CUPTI_ACTIVITY_KIND_GRAPH_TRACE);
    } else {
        cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL);
    }
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY);
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMCPY2);
    cuptiActivityDisable(CUPTI_ACTIVITY_KIND_MEMSET);

    a.gate_graph_launches.store(false, std::memory_order_release);

    cuptiActivityFlushAll(CUPTI_ACTIVITY_FLAG_FLUSH_FORCED);

    set_armed_callbacks(a, 0);
    a.armed.store(false, std::memory_order_release);
    {
        std::lock_guard<std::mutex> g(a.buf_mu);
        a.window_end_ns = monotonic_ns();
    }
    a.detach_shm();
    a.buf_pool.drain();
}

// ---------------------------------------------------------------------------
// Socket Framing I/O
// ---------------------------------------------------------------------------

bool read_exact(int fd, void* buf, size_t n) {
    uint8_t* p = static_cast<uint8_t*>(buf);
    size_t got = 0;
    while (got < n) {
        ssize_t r = recv(fd, p + got, n - got, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return false;
        }
        got += static_cast<size_t>(r);
    }
    return true;
}

bool write_exact(int fd, const void* buf, size_t n) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
    size_t sent = 0;
    while (sent < n) {
        ssize_t w = send(fd, p + sent, n - sent, MSG_NOSIGNAL);
        if (w <= 0) {
            if (w < 0 && errno == EINTR) continue;
            return false;
        }
        sent += static_cast<size_t>(w);
    }
    return true;
}

void send_snapshot_payload(AgentState& a, int client_fd, const CprofControlRequest& req, bool is_stop) {
    if (!is_stop && a.armed.load(std::memory_order_acquire) && a.mode != CPROF_MODE_WHOLE_GRAPH) {
        cuptiActivityFlushAll(0);
    }
    a.check_shm_peer_trigger(monotonic_ns());

    std::vector<uint8_t> str_bytes;
    uint32_t num_strings = a.interner.export_since(req.last_string_id, str_bytes);

    std::vector<CprofGraphNodeRecord> out_nodes;
    {
        std::lock_guard<std::mutex> g(a.graph_mu);
        if (req.last_graph_node_idx < a.graph_nodes.size()) {
            out_nodes.assign(a.graph_nodes.begin() + req.last_graph_node_idx, a.graph_nodes.end());
        }
    }

    std::vector<CprofEventRecord> out_events;
    uint64_t total_ev = 0;
    uint64_t dropped = 0;
    uint64_t win_start = 0;
    uint64_t win_end = 0;
    {
        std::lock_guard<std::mutex> g(a.buf_mu);
        total_ev = a.next_seq > 0 ? (a.next_seq - 1) : 0;
        dropped = a.dropped_events;
        win_start = a.window_start_ns;
        win_end = a.window_end_ns > 0 ? a.window_end_ns : monotonic_ns();

        if (!a.ring.empty() && total_ev > 0) {
            uint64_t oldest_seq = (total_ev > a.capacity) ? (total_ev - a.capacity + 1) : 1;
            uint64_t start_seq = req.last_event_seq + 1;
            if (start_seq < oldest_seq) start_seq = oldest_seq;

            bool filter_window = (a.mode == CPROF_MODE_TRIGGER_RING && a.trigger_fired.load(std::memory_order_acquire));
            uint64_t t_ts = a.trigger_ts_ns.load(std::memory_order_acquire);
            uint64_t lo = (t_ts > a.trigger_pre_ns) ? (t_ts - a.trigger_pre_ns) : 0;
            uint64_t hi = t_ts + a.trigger_post_ns;

            if (a.mode != CPROF_MODE_TRIGGER_RING || filter_window || is_stop) {
                for (uint64_t s = start_seq; s <= total_ev; ++s) {
                    const auto& ev = a.ring[(s - 1) % a.capacity];
                    if (ev.seq != s) continue;
                    if (filter_window) {
                        uint64_t ev_end = ev.end_ns > 0 ? ev.end_ns : ev.start_ns;
                        if (ev_end < lo || ev.start_ns > hi) continue;
                    }
                    out_events.push_back(ev);
                }
            }
        }
        // Return ring memory to OS immediately after final STOP snapshot!
        if (is_stop && !a.armed.load(std::memory_order_acquire)) {
            std::vector<CprofEventRecord>().swap(a.ring);
        }
    }

    CprofControlResponse resp{};
    std::memcpy(resp.magic, CPROF_ABI_MAGIC, 8);
    resp.version = CPROF_ABI_VERSION;
    resp.status = 0;
    resp.pid = static_cast<uint32_t>(getpid());
    resp.cuda_major = 12;
    resp.armed = a.armed.load(std::memory_order_acquire) ? 1 : 0;
    resp.trigger_fired = a.trigger_fired.load(std::memory_order_acquire) ? 1 : 0;
    resp.trigger_kind = a.trigger_kind.load(std::memory_order_acquire);
    resp.trigger_pid = a.trigger_pid.load(std::memory_order_acquire);
    resp.trigger_ts_ns = a.trigger_ts_ns.load(std::memory_order_acquire);
    resp.total_events = total_ev;
    resp.dropped_events = dropped;
    resp.num_strings = num_strings;
    resp.num_graph_nodes = static_cast<uint32_t>(out_nodes.size());
    resp.num_events = static_cast<uint32_t>(out_events.size());
    resp.total_string_bytes = static_cast<uint32_t>(str_bytes.size());
    resp.window_start_ns = win_start;
    resp.window_end_ns = win_end;

    write_exact(client_fd, &resp, sizeof(resp));
    if (!str_bytes.empty()) {
        write_exact(client_fd, str_bytes.data(), str_bytes.size());
    }
    if (!out_nodes.empty()) {
        write_exact(client_fd, out_nodes.data(), out_nodes.size() * sizeof(CprofGraphNodeRecord));
    }
    if (!out_events.empty()) {
        write_exact(client_fd, out_events.data(), out_events.size() * sizeof(CprofEventRecord));
    }
}

void control_thread_main() {
    auto& a = agent();
    while (!a.shutdown_requested.load(std::memory_order_acquire)) {
        int cfd = accept(a.listen_fd, nullptr, nullptr);
        if (cfd < 0) {
            if (errno == EINTR) continue;
            break;
        }
        CprofControlRequest req{};
        if (!read_exact(cfd, &req, sizeof(req)) ||
            std::memcmp(req.magic, CPROF_ABI_MAGIC, 7) != 0 ||
            req.version != CPROF_ABI_VERSION) {
            close(cfd);
            continue;
        }

        if (req.command == CPROF_CMD_STATUS) {
            if (a.armed.load(std::memory_order_acquire) && a.mode == CPROF_MODE_TRIGGER_RING) {
                cuptiActivityFlushAll(0);
                a.check_shm_peer_trigger(monotonic_ns());
            }
            CprofControlResponse resp{};
            std::memcpy(resp.magic, CPROF_ABI_MAGIC, 8);
            resp.version = CPROF_ABI_VERSION;
            resp.status = 0;
            resp.pid = static_cast<uint32_t>(getpid());
            resp.cuda_major = 12;
            resp.armed = a.armed.load(std::memory_order_acquire) ? 1 : 0;
            resp.trigger_fired = a.trigger_fired.load(std::memory_order_acquire) ? 1 : 0;
            resp.trigger_kind = a.trigger_kind.load(std::memory_order_acquire);
            resp.trigger_pid = a.trigger_pid.load(std::memory_order_acquire);
            resp.trigger_ts_ns = a.trigger_ts_ns.load(std::memory_order_acquire);
            resp.num_strings = a.interner.count();
            {
                std::lock_guard<std::mutex> g(a.graph_mu);
                resp.num_graph_nodes = static_cast<uint32_t>(a.graph_nodes.size());
            }
            {
                std::lock_guard<std::mutex> g(a.buf_mu);
                resp.total_events = a.next_seq > 0 ? (a.next_seq - 1) : 0;
                resp.dropped_events = a.dropped_events;
            }
            std::snprintf(resp.message, sizeof(resp.message), "cprof_agent_ready");
            write_exact(cfd, &resp, sizeof(resp));
        } else if (req.command == CPROF_CMD_ARM) {
            std::string err;
            bool ok = arm_capture(a, req, err);
            CprofControlResponse resp{};
            std::memcpy(resp.magic, CPROF_ABI_MAGIC, 8);
            resp.version = CPROF_ABI_VERSION;
            resp.status = ok ? 0 : 1;
            resp.pid = static_cast<uint32_t>(getpid());
            resp.cuda_major = 12;
            resp.armed = ok ? 1 : 0;
            resp.window_start_ns = a.window_start_ns;
            if (!ok) {
                std::snprintf(resp.message, sizeof(resp.message), "%s", err.c_str());
            } else {
                std::snprintf(resp.message, sizeof(resp.message), "armed");
            }
            write_exact(cfd, &resp, sizeof(resp));
        } else if (req.command == CPROF_CMD_SNAPSHOT) {
            send_snapshot_payload(a, cfd, req, false);
        } else if (req.command == CPROF_CMD_STOP) {
            stop_capture(a);
            send_snapshot_payload(a, cfd, req, true);
        } else if (req.command == CPROF_CMD_CLOSE) {
            stop_capture(a);
            send_snapshot_payload(a, cfd, req, true);
            a.shutdown_requested.store(true, std::memory_order_release);
        }
        close(cfd);
    }

    if (a.listen_fd >= 0) {
        close(a.listen_fd);
        a.listen_fd = -1;
    }
    if (!a.sock_path.empty() && getpid() == a.owner_pid) {
        unlink(a.sock_path.c_str());
    }
}

void write_exit_dump_if_configured(AgentState& a) {
    const char* dump_dir = std::getenv("CPROF_EXIT_DUMP_DIR");
    if (!dump_dir || dump_dir[0] == '\0') return;
    if (!a.armed.load(std::memory_order_acquire)) return;

    stop_capture(a);

    std::vector<uint8_t> str_bytes;
    uint32_t num_strings = a.interner.export_since(0, str_bytes);

    std::vector<CprofGraphNodeRecord> out_nodes;
    {
        std::lock_guard<std::mutex> g(a.graph_mu);
        out_nodes = a.graph_nodes;
    }

    std::vector<CprofEventRecord> out_events;
    uint64_t total_ev = 0;
    uint64_t dropped = 0;
    uint64_t win_start = 0;
    uint64_t win_end = 0;
    {
        std::lock_guard<std::mutex> g(a.buf_mu);
        total_ev = a.next_seq > 0 ? (a.next_seq - 1) : 0;
        dropped = a.dropped_events;
        win_start = a.window_start_ns;
        win_end = a.window_end_ns > 0 ? a.window_end_ns : monotonic_ns();
        if (!a.ring.empty() && total_ev > 0) {
            uint64_t oldest_seq = (total_ev > a.capacity) ? (total_ev - a.capacity + 1) : 1;
            bool filter_window = (a.mode == CPROF_MODE_TRIGGER_RING && a.trigger_fired.load(std::memory_order_acquire));
            uint64_t t_ts = a.trigger_ts_ns.load(std::memory_order_acquire);
            uint64_t lo = (t_ts > a.trigger_pre_ns) ? (t_ts - a.trigger_pre_ns) : 0;
            uint64_t hi = t_ts + a.trigger_post_ns;
            for (uint64_t s = oldest_seq; s <= total_ev; ++s) {
                const auto& ev = a.ring[(s - 1) % a.capacity];
                if (ev.seq != s) continue;
                if (filter_window) {
                    uint64_t ev_end = ev.end_ns > 0 ? ev.end_ns : ev.start_ns;
                    if (ev_end < lo || ev.start_ns > hi) continue;
                }
                out_events.push_back(ev);
            }
        }
        std::vector<CprofEventRecord>().swap(a.ring);
    }

    CprofControlResponse resp{};
    std::memcpy(resp.magic, CPROF_ABI_MAGIC, 8);
    resp.version = CPROF_ABI_VERSION;
    resp.status = 0;
    resp.pid = static_cast<uint32_t>(getpid());
    resp.cuda_major = 12;
    resp.armed = 0;
    resp.trigger_fired = a.trigger_fired.load(std::memory_order_acquire) ? 1 : 0;
    resp.trigger_kind = a.trigger_kind.load(std::memory_order_acquire);
    resp.trigger_pid = a.trigger_pid.load(std::memory_order_acquire);
    resp.trigger_ts_ns = a.trigger_ts_ns.load(std::memory_order_acquire);
    resp.total_events = total_ev;
    resp.dropped_events = dropped;
    resp.num_strings = num_strings;
    resp.num_graph_nodes = static_cast<uint32_t>(out_nodes.size());
    resp.num_events = static_cast<uint32_t>(out_events.size());
    resp.total_string_bytes = static_cast<uint32_t>(str_bytes.size());
    resp.window_start_ns = win_start;
    resp.window_end_ns = win_end;

    std::string tmp_path = std::string(dump_dir) + "/pid-" + std::to_string(resp.pid) + ".tmp";
    std::string final_path = std::string(dump_dir) + "/pid-" + std::to_string(resp.pid) + ".cprof.bin";
    int fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return;
    auto write_all = [fd](const void* p, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(p);
        size_t off = 0;
        while (off < n) {
            ssize_t w = write(fd, b + off, n - off);
            if (w <= 0) break;
            off += static_cast<size_t>(w);
        }
    };
    write_all(&resp, sizeof(resp));
    if (!str_bytes.empty()) write_all(str_bytes.data(), str_bytes.size());
    if (!out_nodes.empty()) write_all(out_nodes.data(), out_nodes.size() * sizeof(CprofGraphNodeRecord));
    if (!out_events.empty()) write_all(out_events.data(), out_events.size() * sizeof(CprofEventRecord));
    close(fd);
    rename(tmp_path.c_str(), final_path.c_str());
}

void on_process_exit() {
    auto& a = agent();
    if (getpid() != a.owner_pid) return;
    write_exit_dump_if_configured(a);
    if (!a.sock_path.empty()) {
        unlink(a.sock_path.c_str());
    }
}

std::atomic<bool> g_started{false};

int start_agent_internal() {
    bool expected = false;
    if (!g_started.compare_exchange_strong(expected, true, std::memory_order_acq_rel)) {
        return 0;
    }

    auto& a = agent();
    a.owner_pid = getpid();

    std::string err;
    ensure_cupti_subscribed(a, err);

    const char* custom_dir = std::getenv("CPROF_SOCK_DIR");
    std::string dir = (custom_dir && custom_dir[0] != '\0') ? custom_dir : "/tmp";
    a.sock_path = dir + "/cprof-agent-" + std::to_string(a.owner_pid) + ".sock";
    unlink(a.sock_path.c_str());

    int fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (fd < 0) return -1;

    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (a.sock_path.size() >= sizeof(addr.sun_path)) {
        close(fd);
        return -1;
    }
    std::strncpy(addr.sun_path, a.sock_path.c_str(), sizeof(addr.sun_path) - 1);

    if (bind(fd, reinterpret_cast<struct sockaddr*>(&addr), sizeof(addr)) < 0) {
        close(fd);
        return -1;
    }
    chmod(a.sock_path.c_str(), 0600);
    if (listen(fd, 8) < 0) {
        close(fd);
        unlink(a.sock_path.c_str());
        return -1;
    }
    a.listen_fd = fd;
    std::atexit(on_process_exit);

    const char* auto_arm = std::getenv("CPROF_AUTO_ARM");
    if (auto_arm && auto_arm[0] == '1') {
        CprofControlRequest req{};
        req.mode = CPROF_MODE_EXACT;
        const char* mode_env = std::getenv("CPROF_ARM_MODE");
        if (mode_env) {
            if (std::strcmp(mode_env, "trigger") == 0) req.mode = CPROF_MODE_TRIGGER_RING;
            else if (std::strcmp(mode_env, "whole-graph") == 0) req.mode = CPROF_MODE_WHOLE_GRAPH;
        }
        const char* cap_env = std::getenv("CPROF_CAPACITY");
        req.capacity = cap_env ? static_cast<uint64_t>(std::strtoull(cap_env, nullptr, 10)) : 262144;
        const char* idle_env = std::getenv("CPROF_TRIGGER_IDLE_MS");
        if (idle_env) req.trigger_idle_ns = static_cast<uint64_t>(std::strtod(idle_env, nullptr) * 1e6);
        const char* sync_env = std::getenv("CPROF_TRIGGER_SYNC_MS");
        if (sync_env) req.trigger_sync_ns = static_cast<uint64_t>(std::strtod(sync_env, nullptr) * 1e6);
        const char* pre_env = std::getenv("CPROF_TRIGGER_PRE_MS");
        if (pre_env) req.trigger_pre_ns = static_cast<uint64_t>(std::strtod(pre_env, nullptr) * 1e6);
        const char* post_env = std::getenv("CPROF_TRIGGER_POST_MS");
        if (post_env) req.trigger_post_ns = static_cast<uint64_t>(std::strtod(post_env, nullptr) * 1e6);
        const char* shm_env = std::getenv("CPROF_SHM_NAME");
        if (shm_env) std::strncpy(req.shm_name, shm_env, sizeof(req.shm_name) - 1);
        std::string arm_err;
        arm_capture(a, req, arm_err);
    }

    std::thread(control_thread_main).detach();
    return 0;
}

} // namespace

extern "C" __attribute__((visibility("default"))) int InitializeInjection(void) {
    // NVIDIA CUDA_INJECTION64_PATH requires returning 1 on success (0 triggers dlclose!).
    return start_agent_internal() == 0 ? 1 : 0;
}

extern "C" __attribute__((visibility("default"))) int cprof_cupti_agent_start(void) {
    return start_agent_internal();
}
