use anyhow::{bail, Context, Result};
use cprof_store::{StoredEvent, StoredGraphNode};
use std::io::{Read, Write};
use std::os::unix::net::UnixStream;
use std::path::PathBuf;
use std::time::Duration;

pub const CPROF_ABI_MAGIC: [u8; 8] = *b"CPROF01\0";
pub const CPROF_ABI_VERSION: u32 = 1;

pub const CMD_STATUS: u32 = 1;
pub const CMD_ARM: u32 = 2;
pub const CMD_SNAPSHOT: u32 = 3;
pub const CMD_STOP: u32 = 4;
pub const CMD_CLOSE: u32 = 5;

pub const MODE_EXACT: u32 = 1;
pub const MODE_TRIGGER_RING: u32 = 2;
pub const MODE_WHOLE_GRAPH: u32 = 3;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CprofControlRequest {
    pub magic: [u8; 8],
    pub version: u32,
    pub command: u32,
    pub mode: u32,
    pub flags: u32,
    pub capacity: u64,
    pub last_event_seq: u64,
    pub last_string_id: u32,
    pub last_graph_node_idx: u32,
    pub sync_stack_threshold_ns: u64,
    pub trigger_idle_ns: u64,
    pub trigger_sync_ns: u64,
    pub trigger_pre_ns: u64,
    pub trigger_post_ns: u64,
    pub shm_name: [u8; 64],
}

impl Default for CprofControlRequest {
    fn default() -> Self {
        Self {
            magic: CPROF_ABI_MAGIC,
            version: CPROF_ABI_VERSION,
            command: CMD_STATUS,
            mode: MODE_EXACT,
            flags: 0,
            capacity: 262_144,
            last_event_seq: 0,
            last_string_id: 0,
            last_graph_node_idx: 0,
            sync_stack_threshold_ns: 100_000,
            trigger_idle_ns: 0,
            trigger_sync_ns: 0,
            trigger_pre_ns: 50_000_000,
            trigger_post_ns: 50_000_000,
            shm_name: [0u8; 64],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct CprofControlResponse {
    pub magic: [u8; 8],
    pub version: u32,
    pub status: u32,
    pub pid: u32,
    pub cuda_major: u32,
    pub armed: u32,
    pub trigger_fired: u32,
    pub trigger_kind: u32,
    pub trigger_pid: u32,
    pub trigger_ts_ns: u64,
    pub total_events: u64,
    pub dropped_events: u64,
    pub num_strings: u32,
    pub num_graph_nodes: u32,
    pub num_events: u32,
    pub total_string_bytes: u32,
    pub window_start_ns: u64,
    pub window_end_ns: u64,
    pub message: [u8; 128],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawEventRecord {
    seq: u64,
    start_ns: u64,
    end_ns: u64,
    kind: u32,
    tid: u32,
    device_id: u32,
    context_id: u32,
    stream_id: u32,
    correlation_id: u32,
    name_id: u32,
    stack_id: u32,
    graph_id: u32,
    flags: u32,
    graph_node_id: u64,
    bytes: u64,
    grid_x: i32,
    grid_y: i32,
    grid_z: i32,
    block_x: i32,
    block_y: i32,
    block_z: i32,
    registers_per_thread: u16,
    copy_kind: u8,
    src_mem_kind: u8,
    dst_mem_kind: u8,
    reserved: [u8; 3],
    static_shared_mem: u32,
    dynamic_shared_mem: u32,
    local_mem_per_thread: u32,
    api_cbid: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct RawGraphNodeRecord {
    capture_id: u64,
    graph_exec_ptr: u64,
    graph_id: u32,
    node_index: u32,
    name_id: u32,
    stack_id: u32,
    grid_x: i32,
    grid_y: i32,
    grid_z: i32,
    block_x: i32,
    block_y: i32,
    block_z: i32,
    stream_id: u32,
    flags: u32,
}

const _: () = assert!(std::mem::size_of::<RawEventRecord>() == 128);
const _: () = assert!(std::mem::size_of::<RawGraphNodeRecord>() == 64);

pub struct SnapshotBatch {
    pub resp: CprofControlResponse,
    pub strings: Vec<(u32, String)>,
    pub graph_nodes: Vec<StoredGraphNode>,
    pub events: Vec<StoredEvent>,
}

pub fn agent_socket_path(pid: u32) -> PathBuf {
    let dir = std::env::var("CPROF_SOCK_DIR").unwrap_or_else(|_| "/tmp".to_string());
    PathBuf::from(format!("{}/cprof-agent-{}.sock", dir, pid))
}

pub fn trigger_kind_name(kind: u32) -> &'static str {
    match kind {
        1 => "gpu_idle_gap",
        2 => "implicit_sync_stall",
        3 => "step_outlier",
        4 => "peer_shm_broadcast",
        5 => "manual",
        _ => "none",
    }
}


pub fn decode_snapshot_reader<R: Read>(mut reader: R, fallback_pid: u32) -> Result<SnapshotBatch> {
    let mut resp_bytes = vec![0u8; std::mem::size_of::<CprofControlResponse>()];
    reader.read_exact(&mut resp_bytes)?;
    let resp: CprofControlResponse =
        unsafe { std::ptr::read_unaligned(resp_bytes.as_ptr() as *const CprofControlResponse) };

    if &resp.magic[..7] != &CPROF_ABI_MAGIC[..7] || resp.version != CPROF_ABI_VERSION {
        bail!("protocol version mismatch from cprof agent on pid {}", fallback_pid);
    }

    let mut strings = Vec::with_capacity(resp.num_strings as usize);
    if resp.total_string_bytes > 0 {
        let mut sbuf = vec![0u8; resp.total_string_bytes as usize];
        reader.read_exact(&mut sbuf)?;
        let mut off = 0usize;
        while off + 8 <= sbuf.len() {
            let id = u32::from_ne_bytes(sbuf[off..off + 4].try_into().unwrap());
            let len = u32::from_ne_bytes(sbuf[off + 4..off + 8].try_into().unwrap()) as usize;
            off += 8;
            if off + len > sbuf.len() {
                break;
            }
            let text = String::from_utf8_lossy(&sbuf[off..off + len]).into_owned();
            strings.push((id, text));
            off += len;
        }
    }

    let mut graph_nodes = Vec::with_capacity(resp.num_graph_nodes as usize);
    if resp.num_graph_nodes > 0 {
        let nbytes = (resp.num_graph_nodes as usize) * std::mem::size_of::<RawGraphNodeRecord>();
        let mut gbuf = vec![0u8; nbytes];
        reader.read_exact(&mut gbuf)?;
        for chunk in gbuf.chunks_exact(std::mem::size_of::<RawGraphNodeRecord>()) {
            let raw: RawGraphNodeRecord =
                unsafe { std::ptr::read_unaligned(chunk.as_ptr() as *const RawGraphNodeRecord) };
            graph_nodes.push(StoredGraphNode {
                pid: resp.pid,
                capture_id: raw.capture_id,
                graph_exec_ptr: raw.graph_exec_ptr,
                graph_id: raw.graph_id,
                node_index: raw.node_index,
                name_id: raw.name_id,
                stack_id: raw.stack_id,
                grid: [raw.grid_x, raw.grid_y, raw.grid_z],
                block: [raw.block_x, raw.block_y, raw.block_z],
                stream_id: raw.stream_id,
            });
        }
    }

    let mut events = Vec::with_capacity(resp.num_events as usize);
    if resp.num_events > 0 {
        let ebytes = (resp.num_events as usize) * std::mem::size_of::<RawEventRecord>();
        let mut ebuf = vec![0u8; ebytes];
        reader.read_exact(&mut ebuf)?;
        for chunk in ebuf.chunks_exact(std::mem::size_of::<RawEventRecord>()) {
            let raw: RawEventRecord =
                unsafe { std::ptr::read_unaligned(chunk.as_ptr() as *const RawEventRecord) };
            events.push(StoredEvent {
                pid: resp.pid,
                seq: raw.seq,
                kind: raw.kind,
                start_ns: raw.start_ns,
                end_ns: raw.end_ns,
                tid: raw.tid,
                device_id: raw.device_id,
                context_id: raw.context_id,
                stream_id: raw.stream_id,
                correlation_id: raw.correlation_id,
                name_id: raw.name_id,
                stack_id: raw.stack_id,
                graph_id: raw.graph_id,
                graph_node_id: raw.graph_node_id,
                flags: raw.flags,
                bytes: raw.bytes,
                grid: [raw.grid_x, raw.grid_y, raw.grid_z],
                block: [raw.block_x, raw.block_y, raw.block_z],
                registers_per_thread: raw.registers_per_thread,
                copy_kind: raw.copy_kind,
                src_mem_kind: raw.src_mem_kind,
                dst_mem_kind: raw.dst_mem_kind,
                static_shared_mem: raw.static_shared_mem,
                dynamic_shared_mem: raw.dynamic_shared_mem,
                local_mem_per_thread: raw.local_mem_per_thread,
                api_cbid: raw.api_cbid,
            });
        }
    }

    Ok(SnapshotBatch {
        resp,
        strings,
        graph_nodes,
        events,
    })
}

pub fn read_snapshot_file(path: &std::path::Path) -> Result<SnapshotBatch> {
    let f = std::fs::File::open(path)?;
    decode_snapshot_reader(std::io::BufReader::new(f), 0)
}

pub fn send_request(pid: u32, req: &CprofControlRequest) -> Result<SnapshotBatch> {
    let sock = agent_socket_path(pid);
    let mut stream = UnixStream::connect(&sock)
        .with_context(|| format!("cannot connect to cprof agent socket {}", sock.display()))?;
    stream.set_read_timeout(Some(Duration::from_secs(15))).ok();
    stream.set_write_timeout(Some(Duration::from_secs(5))).ok();

    let req_bytes = unsafe {
        std::slice::from_raw_parts(
            req as *const CprofControlRequest as *const u8,
            std::mem::size_of::<CprofControlRequest>(),
        )
    };
    stream.write_all(req_bytes)?;
    decode_snapshot_reader(stream, pid)
}

pub fn response_message(resp: &CprofControlResponse) -> String {
    let nul = resp.message.iter().position(|&b| b == 0).unwrap_or(resp.message.len());
    String::from_utf8_lossy(&resp.message[..nul]).into_owned()
}
