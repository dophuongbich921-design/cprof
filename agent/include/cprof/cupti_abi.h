#ifndef CPROF_CUPTI_ABI_H
#define CPROF_CUPTI_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CPROF_ABI_MAGIC "CPROF01"
#define CPROF_ABI_VERSION 1u
#define CPROF_SHM_MAGIC 0x4350524F4653484DULL
#define CPROF_SHM_VERSION 1u

enum CprofCommand : uint32_t {
    CPROF_CMD_STATUS = 1,
    CPROF_CMD_ARM = 2,
    CPROF_CMD_SNAPSHOT = 3,
    CPROF_CMD_STOP = 4,
    CPROF_CMD_CLOSE = 5,
};

enum CprofCaptureMode : uint32_t {
    CPROF_MODE_EXACT = 1,
    CPROF_MODE_TRIGGER_RING = 2,
    CPROF_MODE_WHOLE_GRAPH = 3,
};

enum CprofEventKind : uint32_t {
    CPROF_EVENT_KERNEL = 1,
    CPROF_EVENT_MEMCPY = 2,
    CPROF_EVENT_MEMCPY_P2P = 3,
    CPROF_EVENT_MEMSET = 4,
    CPROF_EVENT_GRAPH_TRACE = 5,
    CPROF_EVENT_CUDA_API = 6,
    CPROF_EVENT_SYNC = 7,
    CPROF_EVENT_ALLOC = 8,
};

enum CprofEventFlags : uint32_t {
    CPROF_FLAG_PAGEABLE_SRC = 1u << 0,
    CPROF_FLAG_PAGEABLE_DST = 1u << 1,
    CPROF_FLAG_IMPLICIT_SYNC = 1u << 2,
    CPROF_FLAG_REGISTER_SPILL = 1u << 3,
    CPROF_FLAG_CLOCK_ADJUSTED = 1u << 4,
    CPROF_FLAG_WHOLE_GRAPH = 1u << 5,
    CPROF_FLAG_CAPTURE_NODE = 1u << 6,
};

enum CprofTriggerKind : uint32_t {
    CPROF_TRIGGER_NONE = 0,
    CPROF_TRIGGER_GPU_IDLE = 1,
    CPROF_TRIGGER_SYNC_STALL = 2,
    CPROF_TRIGGER_STEP_OUTLIER = 3,
    CPROF_TRIGGER_PEER_SHM = 4,
    CPROF_TRIGGER_MANUAL = 5,
};

struct CprofControlRequest {
    char magic[8];
    uint32_t version;
    uint32_t command;
    uint32_t mode;
    uint32_t flags;
    uint64_t capacity;
    uint64_t last_event_seq;
    uint32_t last_string_id;
    uint32_t last_graph_node_idx;
    uint64_t sync_stack_threshold_ns;
    uint64_t trigger_idle_ns;
    uint64_t trigger_sync_ns;
    uint64_t trigger_pre_ns;
    uint64_t trigger_post_ns;
    char shm_name[64];
};

struct CprofControlResponse {
    char magic[8];
    uint32_t version;
    uint32_t status; // 0 = OK, non-zero = error code
    uint32_t pid;
    uint32_t cuda_major;
    uint32_t armed;
    uint32_t trigger_fired;
    uint32_t trigger_kind;
    uint32_t trigger_pid;
    uint64_t trigger_ts_ns;
    uint64_t total_events;
    uint64_t dropped_events;
    uint32_t num_strings;
    uint32_t num_graph_nodes;
    uint32_t num_events;
    uint32_t total_string_bytes;
    uint64_t window_start_ns;
    uint64_t window_end_ns;
    char message[128];
};

/*
 * Compact 128-byte fixed binary record (exact 2 cache lines).
 * ZERO truncated strings: name_id and stack_id index into the String Interning table.
 */
struct CprofEventRecord {
    uint64_t seq;
    uint64_t start_ns;
    uint64_t end_ns;
    uint32_t kind;
    uint32_t tid;
    uint32_t device_id;
    uint32_t context_id;
    uint32_t stream_id;
    uint32_t correlation_id;
    uint32_t name_id;
    uint32_t stack_id;
    uint32_t graph_id;
    uint32_t flags;
    uint64_t graph_node_id;
    uint64_t bytes;
    int32_t grid_x;
    int32_t grid_y;
    int32_t grid_z;
    int32_t block_x;
    int32_t block_y;
    int32_t block_z;
    uint16_t registers_per_thread;
    uint8_t copy_kind;
    uint8_t src_mem_kind;
    uint8_t dst_mem_kind;
    uint8_t reserved[3];
    uint32_t static_shared_mem;
    uint32_t dynamic_shared_mem;
    uint32_t local_mem_per_thread;
    uint32_t api_cbid;
};

/*
 * Capture-Time CUDA Graph Node attribution record (64 bytes, 1 cache line).
 * Recorded once during cudaStreamBeginCapture..EndCapture (0% steady-state replay overhead).
 */
struct CprofGraphNodeRecord {
    uint64_t capture_id;
    uint64_t graph_exec_ptr;
    uint32_t graph_id;
    uint32_t node_index;
    uint32_t name_id;
    uint32_t stack_id;
    int32_t grid_x;
    int32_t grid_y;
    int32_t grid_z;
    int32_t block_x;
    int32_t block_y;
    int32_t block_z;
    uint32_t stream_id;
    uint32_t flags;
};

/*
 * Streamed string table entry header immediately followed by `length` UTF-8 bytes (no NUL).
 */
struct CprofStringEntryHeader {
    uint32_t id;
    uint32_t length;
};

/*
 * Cross-process POSIX SHM trigger coordination page (mmap size = 4096 bytes).
 */
struct CprofShmTrigger {
    uint64_t magic;
    uint32_t version;
    uint32_t reserved;
    uint64_t trigger_epoch;
    uint64_t trigger_ts_ns;
    uint32_t trigger_pid;
    uint32_t trigger_kind;
    uint64_t pre_ns;
    uint64_t post_ns;
    char reason[128];
};

#ifdef __cplusplus
static_assert(sizeof(CprofEventRecord) == 128, "CprofEventRecord must be 128 bytes");
static_assert(sizeof(CprofGraphNodeRecord) == 64, "CprofGraphNodeRecord must be 64 bytes");
static_assert(sizeof(CprofStringEntryHeader) == 8, "CprofStringEntryHeader must be 8 bytes");
}
#endif

#endif // CPROF_CUPTI_ABI_H
