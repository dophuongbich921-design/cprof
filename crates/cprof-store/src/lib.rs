use anyhow::{Context, Result};
use cprof_protocol::{QueryReport, TritonSourceInfo, SCHEMA_VERSION};
use rusqlite::{params, types::ValueRef, Connection};
use std::collections::HashMap;
use std::path::Path;

pub const EVENT_KERNEL: u32 = 1;
pub const EVENT_MEMCPY: u32 = 2;
pub const EVENT_MEMCPY_P2P: u32 = 3;
pub const EVENT_MEMSET: u32 = 4;
pub const EVENT_GRAPH_TRACE: u32 = 5;
pub const EVENT_CUDA_API: u32 = 6;
pub const EVENT_SYNC: u32 = 7;
pub const EVENT_ALLOC: u32 = 8;

pub const FLAG_PAGEABLE_SRC: u32 = 1 << 0;
pub const FLAG_PAGEABLE_DST: u32 = 1 << 1;
pub const FLAG_IMPLICIT_SYNC: u32 = 1 << 2;
pub const FLAG_REGISTER_SPILL: u32 = 1 << 3;
pub const FLAG_WHOLE_GRAPH: u32 = 1 << 5;

#[derive(Debug, Clone, Default, PartialEq, Eq, Hash)]
pub struct StoredEvent {
    pub pid: u32,
    pub seq: u64,
    pub kind: u32,
    pub start_ns: u64,
    pub end_ns: u64,
    pub tid: u32,
    pub device_id: u32,
    pub context_id: u32,
    pub stream_id: u32,
    pub correlation_id: u32,
    pub name_id: u32,
    pub stack_id: u32,
    pub graph_id: u32,
    pub graph_node_id: u64,
    pub flags: u32,
    pub bytes: u64,
    pub grid: [i32; 3],
    pub block: [i32; 3],
    pub registers_per_thread: u16,
    pub copy_kind: u8,
    pub src_mem_kind: u8,
    pub dst_mem_kind: u8,
    pub static_shared_mem: u32,
    pub dynamic_shared_mem: u32,
    pub local_mem_per_thread: u32,
    pub api_cbid: u32,
}

#[derive(Debug, Clone)]
pub struct StoredGraphNode {
    pub pid: u32,
    pub capture_id: u64,
    pub graph_exec_ptr: u64,
    pub graph_id: u32,
    pub node_index: u32,
    pub name_id: u32,
    pub stack_id: u32,
    pub grid: [i32; 3],
    pub block: [i32; 3],
    pub stream_id: u32,
}

#[derive(Debug, Clone)]
pub struct StoredPythonSample {
    pub timestamp_ns: u64,
    pub pid: u32,
    pub tid: u32,
    pub gil_held: bool,
    pub blocked_syscall: Option<String>,
    pub stack: String,
}


#[derive(Debug, Clone)]
pub struct StoredAsyncSample {
    pub timestamp_ns: u64,
    pub pid: u32,
    pub task_name: String,
    pub state: String,
    pub coro_stack: String,
}

#[derive(Debug, Clone)]
pub struct StoredGpuHealth {
    pub timestamp_ns: u64,
    pub device_id: u32,
    pub name: String,
    pub uuid: String,
    pub sm_clock_mhz: u32,
    pub mem_clock_mhz: u32,
    pub util_gpu_pct: u32,
    pub temp_c: u32,
    pub throttle_reasons: String,
}

#[derive(Debug, Clone)]
pub struct StoredTrigger {
    pub fired: bool,
    pub kind: String,
    pub trigger_pid: u32,
    pub trigger_ts_ns: u64,
    pub pre_ns: u64,
    pub post_ns: u64,
}

pub fn demangle_symbol(raw: &str) -> String {
    if raw.starts_with("_Z") {
        if let Ok(sym) = cpp_demangle::Symbol::new(raw) {
            if let Ok(demangled) = sym.demangle(&cpp_demangle::DemangleOptions::new()) {
                return demangled;
            }
        }
    }
    raw.to_string()
}

pub struct TraceStore {
    conn: Connection,
}

impl TraceStore {
    pub fn create<P: AsRef<Path>>(path: P) -> Result<Self> {
        let p = path.as_ref();
        if p.exists() {
            std::fs::remove_file(p).ok();
        }
        let conn = Connection::open(p).with_context(|| format!("failed to create {}", p.display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode = MEMORY;
             PRAGMA synchronous = OFF;
             CREATE TABLE meta (
                 key TEXT PRIMARY KEY,
                 value TEXT NOT NULL
             );
             CREATE TABLE strings (
                 pid INTEGER NOT NULL,
                 id INTEGER NOT NULL,
                 raw TEXT NOT NULL,
                 demangled TEXT NOT NULL,
                 PRIMARY KEY (pid, id)
             );
             CREATE TABLE events (
                 pid INTEGER NOT NULL,
                 seq INTEGER NOT NULL,
                 kind INTEGER NOT NULL,
                 start_ns INTEGER NOT NULL,
                 end_ns INTEGER NOT NULL,
                 tid INTEGER NOT NULL,
                 device_id INTEGER NOT NULL,
                 context_id INTEGER NOT NULL,
                 stream_id INTEGER NOT NULL,
                 correlation_id INTEGER NOT NULL,
                 name_id INTEGER NOT NULL,
                 stack_id INTEGER NOT NULL,
                 graph_id INTEGER NOT NULL,
                 graph_node_id INTEGER NOT NULL,
                 flags INTEGER NOT NULL,
                 bytes INTEGER NOT NULL,
                 grid_x INTEGER NOT NULL,
                 grid_y INTEGER NOT NULL,
                 grid_z INTEGER NOT NULL,
                 block_x INTEGER NOT NULL,
                 block_y INTEGER NOT NULL,
                 block_z INTEGER NOT NULL,
                 registers_per_thread INTEGER NOT NULL,
                 copy_kind INTEGER NOT NULL,
                 src_mem_kind INTEGER NOT NULL,
                 dst_mem_kind INTEGER NOT NULL,
                 static_shared_mem INTEGER NOT NULL,
                 dynamic_shared_mem INTEGER NOT NULL,
                 local_mem_per_thread INTEGER NOT NULL,
                 api_cbid INTEGER NOT NULL
             );
             CREATE INDEX idx_events_kind_time ON events(kind, start_ns);
             CREATE INDEX idx_events_pid_dev_time ON events(pid, device_id, start_ns);
             CREATE INDEX idx_events_graph ON events(graph_id);

             CREATE TABLE graph_nodes (
                 pid INTEGER NOT NULL,
                 capture_id INTEGER NOT NULL,
                 graph_exec_ptr INTEGER NOT NULL,
                 graph_id INTEGER NOT NULL,
                 node_index INTEGER NOT NULL,
                 name_id INTEGER NOT NULL,
                 stack_id INTEGER NOT NULL,
                 grid_x INTEGER NOT NULL,
                 grid_y INTEGER NOT NULL,
                 grid_z INTEGER NOT NULL,
                 block_x INTEGER NOT NULL,
                 block_y INTEGER NOT NULL,
                 block_z INTEGER NOT NULL,
                 stream_id INTEGER NOT NULL
             );
             CREATE INDEX idx_graph_nodes_gid ON graph_nodes(pid, graph_id, node_index);

             CREATE TABLE python_samples (
                 timestamp_ns INTEGER NOT NULL,
                 pid INTEGER NOT NULL,
                 tid INTEGER NOT NULL,
                 gil_held INTEGER NOT NULL,
                 blocked_syscall TEXT,
                 stack TEXT NOT NULL
             );
             CREATE INDEX idx_py_time ON python_samples(timestamp_ns, pid);

             CREATE TABLE gpu_health (
                 timestamp_ns INTEGER NOT NULL,
                 device_id INTEGER NOT NULL,
                 name TEXT NOT NULL,
                 uuid TEXT NOT NULL,
                 sm_clock_mhz INTEGER NOT NULL,
                 mem_clock_mhz INTEGER NOT NULL,
                 util_gpu_pct INTEGER NOT NULL,
                 temp_c INTEGER NOT NULL,
                 throttle_reasons TEXT NOT NULL
             );


             CREATE TABLE async_samples (
                 timestamp_ns INTEGER NOT NULL,
                 pid INTEGER NOT NULL,
                 task_name TEXT NOT NULL,
                 state TEXT NOT NULL,
                 coro_stack TEXT NOT NULL
             );
             CREATE INDEX idx_async_time ON async_samples(timestamp_ns, pid);

             CREATE TABLE triton_sources (
                 kernel_name TEXT NOT NULL,
                 block_threads INTEGER NOT NULL DEFAULT 0,
                 ambiguous INTEGER NOT NULL DEFAULT 0,
                 source_file TEXT,
                 source_line INTEGER,
                 cache_dir TEXT,
                 ttir_path TEXT,
                 ptx_path TEXT,
                 triton_source_path TEXT,
                 inductor_py_path TEXT,
                 inductor_kind TEXT,
                 fused_ops_json TEXT NOT NULL,
                 num_warps INTEGER,
                 num_stages INTEGER,
                 shared_bytes INTEGER,
                 arch TEXT,
                 num_load INTEGER,
                 num_reduction INTEGER,
                 grid_type TEXT,
                 PRIMARY KEY (kernel_name, block_threads)
             );

             CREATE TABLE triggers (
                 fired INTEGER NOT NULL,
                 kind TEXT NOT NULL,
                 trigger_pid INTEGER NOT NULL,
                 trigger_ts_ns INTEGER NOT NULL,
                 pre_ns INTEGER NOT NULL,
                 post_ns INTEGER NOT NULL
             );

             CREATE VIEW v_kernels AS
             SELECT
                 e.pid,
                 e.device_id,
                 e.stream_id,
                 e.graph_id,
                 e.start_ns,
                 e.end_ns,
                 (e.end_ns - e.start_ns) / 1000.0 AS duration_us,
                 COALESCE(s.demangled, '<unknown>') AS kernel_name,
                 COALESCE(s.raw, '<unknown>') AS raw_name,
                 e.grid_x, e.grid_y, e.grid_z,
                 e.block_x, e.block_y, e.block_z,
                 e.registers_per_thread,
                 (e.static_shared_mem + e.dynamic_shared_mem) AS shared_mem_bytes,
                 e.local_mem_per_thread,
                 (e.flags & 8) != 0 AS register_spill
             FROM events e
             LEFT JOIN strings s ON e.pid = s.pid AND e.name_id = s.id
             WHERE e.kind = 1;

             CREATE VIEW v_syncs AS
             SELECT
                 e.pid,
                 e.tid,
                 e.start_ns,
                 e.end_ns,
                 (e.end_ns - e.start_ns) / 1000.0 AS duration_us,
                 COALESCE(sn.demangled, 'cudaSync') AS api_name,
                 e.bytes,
                 (e.flags & 3) != 0 AS pageable,
                 st.raw AS python_stack
             FROM events e
             LEFT JOIN strings sn ON e.pid = sn.pid AND e.name_id = sn.id
             LEFT JOIN strings st ON e.pid = st.pid AND e.stack_id = st.id
             WHERE e.kind = 7;

             CREATE VIEW v_graph_nodes AS
             SELECT
                 g.pid,
                 g.capture_id,
                 g.graph_id,
                 g.node_index,
                 COALESCE(sn.demangled, '<unknown>') AS kernel_name,
                 g.grid_x, g.grid_y, g.grid_z,
                 g.block_x, g.block_y, g.block_z,
                 st.raw AS capture_python_stack
             FROM graph_nodes g
             LEFT JOIN strings sn ON g.pid = sn.pid AND g.name_id = sn.id
             LEFT JOIN strings st ON g.pid = st.pid AND g.stack_id = st.id;

             CREATE VIEW v_async_tasks AS
             SELECT timestamp_ns, pid, task_name, state, coro_stack
             FROM async_samples;

             CREATE VIEW v_triton_kernels AS
             SELECT
                 k.pid,
                 k.device_id,
                 k.kernel_name,
                 k.block_x,
                 k.duration_us,
                 k.registers_per_thread,
                 k.shared_mem_bytes,
                 k.register_spill,
                 t.block_threads,
                 t.ambiguous,
                 t.source_file,
                 t.source_line,
                 t.inductor_kind,
                 t.num_warps,
                 t.num_stages,
                 t.ptx_path,
                 t.inductor_py_path
             FROM v_kernels k
             INNER JOIN triton_sources t
               ON k.raw_name = t.kernel_name
              AND (
                    t.block_threads = (k.block_x * k.block_y * k.block_z)
                 OR (t.block_threads = 0 AND NOT EXISTS (
                        SELECT 1 FROM triton_sources t2
                        WHERE t2.kernel_name = k.raw_name
                          AND t2.block_threads = (k.block_x * k.block_y * k.block_z)
                    ))
              );

            ",
        )?;
        Ok(Self { conn })
    }

    pub fn open_readonly<P: AsRef<Path>>(path: P) -> Result<Self> {
        let p = path.as_ref();
        let conn = Connection::open_with_flags(
            p,
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY | rusqlite::OpenFlags::SQLITE_OPEN_NO_MUTEX,
        )
        .with_context(|| format!("failed to open trace {}", p.display()))?;
        Ok(Self { conn })
    }

    pub fn set_meta(&self, key: &str, value: &str) -> Result<()> {
        self.conn.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES (?1, ?2)",
            params![key, value],
        )?;
        Ok(())
    }

    pub fn get_meta(&self, key: &str) -> Option<String> {
        self.conn
            .query_row("SELECT value FROM meta WHERE key = ?1", params![key], |r| r.get(0))
            .ok()
    }

    pub fn insert_strings(&mut self, pid: u32, strings: &[(u32, String)]) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO strings(pid, id, raw, demangled) VALUES (?1, ?2, ?3, ?4)",
            )?;
            for (id, raw) in strings {
                let demangled = demangle_symbol(raw);
                stmt.execute(params![pid as i64, *id as i64, raw, demangled])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn insert_events(&mut self, events: &[StoredEvent]) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO events(
                    pid, seq, kind, start_ns, end_ns, tid, device_id, context_id, stream_id,
                    correlation_id, name_id, stack_id, graph_id, graph_node_id, flags, bytes,
                    grid_x, grid_y, grid_z, block_x, block_y, block_z, registers_per_thread,
                    copy_kind, src_mem_kind, dst_mem_kind, static_shared_mem, dynamic_shared_mem,
                    local_mem_per_thread, api_cbid
                ) VALUES (
                    ?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,
                    ?17,?18,?19,?20,?21,?22,?23,?24,?25,?26,?27,?28,?29,?30
                )",
            )?;
            for e in events {
                stmt.execute(params![
                    e.pid as i64,
                    e.seq as i64,
                    e.kind as i64,
                    e.start_ns as i64,
                    e.end_ns as i64,
                    e.tid as i64,
                    e.device_id as i64,
                    e.context_id as i64,
                    e.stream_id as i64,
                    e.correlation_id as i64,
                    e.name_id as i64,
                    e.stack_id as i64,
                    e.graph_id as i64,
                    e.graph_node_id as i64,
                    e.flags as i64,
                    e.bytes as i64,
                    e.grid[0],
                    e.grid[1],
                    e.grid[2],
                    e.block[0],
                    e.block[1],
                    e.block[2],
                    e.registers_per_thread as i64,
                    e.copy_kind as i64,
                    e.src_mem_kind as i64,
                    e.dst_mem_kind as i64,
                    e.static_shared_mem as i64,
                    e.dynamic_shared_mem as i64,
                    e.local_mem_per_thread as i64,
                    e.api_cbid as i64,
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn insert_graph_nodes(&mut self, nodes: &[StoredGraphNode]) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO graph_nodes(
                    pid, capture_id, graph_exec_ptr, graph_id, node_index, name_id, stack_id,
                    grid_x, grid_y, grid_z, block_x, block_y, block_z, stream_id
                ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14)",
            )?;
            for n in nodes {
                stmt.execute(params![
                    n.pid as i64,
                    n.capture_id as i64,
                    n.graph_exec_ptr as i64,
                    n.graph_id as i64,
                    n.node_index as i64,
                    n.name_id as i64,
                    n.stack_id as i64,
                    n.grid[0],
                    n.grid[1],
                    n.grid[2],
                    n.block[0],
                    n.block[1],
                    n.block[2],
                    n.stream_id as i64,
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn insert_python_samples(&mut self, samples: &[StoredPythonSample]) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO python_samples(timestamp_ns, pid, tid, gil_held, blocked_syscall, stack)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6)",
            )?;
            for s in samples {
                stmt.execute(params![
                    s.timestamp_ns as i64,
                    s.pid as i64,
                    s.tid as i64,
                    if s.gil_held { 1 } else { 0 },
                    s.blocked_syscall.as_deref(),
                    &s.stack,
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }


    pub fn insert_async_samples(&mut self, samples: &[StoredAsyncSample]) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO async_samples(timestamp_ns, pid, task_name, state, coro_stack)
                 VALUES (?1, ?2, ?3, ?4, ?5)",
            )?;
            for s in samples {
                stmt.execute(params![
                    s.timestamp_ns as i64,
                    s.pid as i64,
                    &s.task_name,
                    &s.state,
                    &s.coro_stack,
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn insert_triton_sources(&mut self, sources: &[TritonSourceInfo]) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT OR REPLACE INTO triton_sources(
                    kernel_name, block_threads, ambiguous, source_file, source_line, cache_dir, ttir_path, ptx_path,
                    triton_source_path, inductor_py_path, inductor_kind, fused_ops_json,
                    num_warps, num_stages, shared_bytes, arch, num_load, num_reduction, grid_type
                ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19)",
            )?;
            for t in sources {
                let ops_json = serde_json::to_string(&t.fused_ops).unwrap_or_else(|_| "[]".to_string());
                stmt.execute(params![
                    &t.kernel_name,
                    t.block_threads as i64,
                    if t.ambiguous { 1i64 } else { 0i64 },
                    t.source_file.as_deref(),
                    t.source_line.map(|v| v as i64),
                    t.cache_dir.as_deref(),
                    t.ttir_path.as_deref(),
                    t.ptx_path.as_deref(),
                    t.triton_source_path.as_deref(),
                    t.inductor_py_path.as_deref(),
                    t.inductor_kind.as_deref(),
                    ops_json,
                    t.num_warps.map(|v| v as i64),
                    t.num_stages.map(|v| v as i64),
                    t.shared_bytes.map(|v| v as i64),
                    t.arch.as_deref(),
                    t.num_load.map(|v| v as i64),
                    t.num_reduction.map(|v| v as i64),
                    t.grid_type.as_deref(),
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn load_async_samples(&self) -> Result<Vec<StoredAsyncSample>> {
        let Ok(mut stmt) = self.conn.prepare(
            "SELECT timestamp_ns, pid, task_name, state, coro_stack FROM async_samples ORDER BY timestamp_ns ASC",
        ) else {
            return Ok(Vec::new());
        };
        let rows = stmt.query_map([], |r| {
            Ok(StoredAsyncSample {
                timestamp_ns: r.get::<_, i64>(0)? as u64,
                pid: r.get::<_, i64>(1)? as u32,
                task_name: r.get(2)?,
                state: r.get(3)?,
                coro_stack: r.get(4)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn load_triton_sources(&self) -> Result<HashMap<(String, u32), TritonSourceInfo>> {
        let mut map = HashMap::new();
        let Ok(mut stmt) = self.conn.prepare(
            "SELECT kernel_name, block_threads, ambiguous, source_file, source_line, cache_dir, ttir_path, ptx_path,
                    triton_source_path, inductor_py_path, inductor_kind, fused_ops_json,
                    num_warps, num_stages, shared_bytes, arch, num_load, num_reduction, grid_type
             FROM triton_sources",
        ) else {
            return Ok(map);
        };
        let rows = stmt.query_map([], |r| {
            let ops_json: String = r.get(11)?;
            let fused_ops: Vec<String> = serde_json::from_str(&ops_json).unwrap_or_default();
            Ok(TritonSourceInfo {
                kernel_name: r.get(0)?,
                block_threads: r.get::<_, i64>(1)? as u32,
                ambiguous: r.get::<_, i64>(2)? != 0,
                source_file: r.get(3)?,
                source_line: r.get::<_, Option<i64>>(4)?.map(|v| v as u32),
                cache_dir: r.get(5)?,
                ttir_path: r.get(6)?,
                ptx_path: r.get(7)?,
                triton_source_path: r.get(8)?,
                inductor_py_path: r.get(9)?,
                inductor_kind: r.get(10)?,
                fused_ops,
                num_warps: r.get::<_, Option<i64>>(12)?.map(|v| v as u32),
                num_stages: r.get::<_, Option<i64>>(13)?.map(|v| v as u32),
                shared_bytes: r.get::<_, Option<i64>>(14)?.map(|v| v as u64),
                arch: r.get(15)?,
                num_load: r.get::<_, Option<i64>>(16)?.map(|v| v as u32),
                num_reduction: r.get::<_, Option<i64>>(17)?.map(|v| v as u32),
                grid_type: r.get(18)?,
            })
        })?;
        for row in rows {
            let info = row?;
            map.insert((info.kernel_name.clone(), info.block_threads), info);
        }
        Ok(map)
    }

    pub fn insert_gpu_health(&mut self, samples: &[StoredGpuHealth]) -> Result<()> {
        let tx = self.conn.transaction()?;
        {
            let mut stmt = tx.prepare(
                "INSERT INTO gpu_health(timestamp_ns, device_id, name, uuid, sm_clock_mhz, mem_clock_mhz, util_gpu_pct, temp_c, throttle_reasons)
                 VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9)",
            )?;
            for s in samples {
                stmt.execute(params![
                    s.timestamp_ns as i64,
                    s.device_id as i64,
                    &s.name,
                    &s.uuid,
                    s.sm_clock_mhz as i64,
                    s.mem_clock_mhz as i64,
                    s.util_gpu_pct as i64,
                    s.temp_c as i64,
                    &s.throttle_reasons,
                ])?;
            }
        }
        tx.commit()?;
        Ok(())
    }

    pub fn insert_trigger(&self, t: &StoredTrigger) -> Result<()> {
        self.conn.execute(
            "INSERT INTO triggers(fired, kind, trigger_pid, trigger_ts_ns, pre_ns, post_ns)
             VALUES (?1,?2,?3,?4,?5,?6)",
            params![
                if t.fired { 1 } else { 0 },
                &t.kind,
                t.trigger_pid as i64,
                t.trigger_ts_ns as i64,
                t.pre_ns as i64,
                t.post_ns as i64,
            ],
        )?;
        Ok(())
    }

    pub fn load_strings(&self) -> Result<HashMap<(u32, u32), (String, String)>> {
        let mut map = HashMap::new();
        let mut stmt = self.conn.prepare("SELECT pid, id, raw, demangled FROM strings")?;
        let rows = stmt.query_map([], |r| {
            Ok((
                r.get::<_, i64>(0)? as u32,
                r.get::<_, i64>(1)? as u32,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
            ))
        })?;
        for row in rows {
            let (pid, id, raw, demangled) = row?;
            map.insert((pid, id), (raw, demangled));
        }
        Ok(map)
    }

    pub fn load_events(&self) -> Result<Vec<StoredEvent>> {
        let mut events = Vec::new();
        self.visit_events(|event| events.push(event))?;
        Ok(events)
    }

    pub fn visit_events(&self, mut visit: impl FnMut(StoredEvent)) -> Result<()> {
        let mut stmt = self.conn.prepare(
            "SELECT pid, seq, kind, start_ns, end_ns, tid, device_id, context_id, stream_id,
                    correlation_id, name_id, stack_id, graph_id, graph_node_id, flags, bytes,
                    grid_x, grid_y, grid_z, block_x, block_y, block_z, registers_per_thread,
                    copy_kind, src_mem_kind, dst_mem_kind, static_shared_mem, dynamic_shared_mem,
                    local_mem_per_thread, api_cbid
             FROM events ORDER BY start_ns ASC, seq ASC, pid ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(StoredEvent {
                pid: r.get::<_, i64>(0)? as u32,
                seq: r.get::<_, i64>(1)? as u64,
                kind: r.get::<_, i64>(2)? as u32,
                start_ns: r.get::<_, i64>(3)? as u64,
                end_ns: r.get::<_, i64>(4)? as u64,
                tid: r.get::<_, i64>(5)? as u32,
                device_id: r.get::<_, i64>(6)? as u32,
                context_id: r.get::<_, i64>(7)? as u32,
                stream_id: r.get::<_, i64>(8)? as u32,
                correlation_id: r.get::<_, i64>(9)? as u32,
                name_id: r.get::<_, i64>(10)? as u32,
                stack_id: r.get::<_, i64>(11)? as u32,
                graph_id: r.get::<_, i64>(12)? as u32,
                graph_node_id: r.get::<_, i64>(13)? as u64,
                flags: r.get::<_, i64>(14)? as u32,
                bytes: r.get::<_, i64>(15)? as u64,
                grid: [r.get(16)?, r.get(17)?, r.get(18)?],
                block: [r.get(19)?, r.get(20)?, r.get(21)?],
                registers_per_thread: r.get::<_, i64>(22)? as u16,
                copy_kind: r.get::<_, i64>(23)? as u8,
                src_mem_kind: r.get::<_, i64>(24)? as u8,
                dst_mem_kind: r.get::<_, i64>(25)? as u8,
                static_shared_mem: r.get::<_, i64>(26)? as u32,
                dynamic_shared_mem: r.get::<_, i64>(27)? as u32,
                local_mem_per_thread: r.get::<_, i64>(28)? as u32,
                api_cbid: r.get::<_, i64>(29)? as u32,
            })
        })?;
        for row in rows {
            visit(row?);
        }
        Ok(())
    }

    pub fn load_graph_nodes(&self) -> Result<Vec<StoredGraphNode>> {
        let mut stmt = self.conn.prepare(
            "SELECT pid, capture_id, graph_exec_ptr, graph_id, node_index, name_id, stack_id,
                    grid_x, grid_y, grid_z, block_x, block_y, block_z, stream_id
             FROM graph_nodes ORDER BY capture_id ASC, node_index ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(StoredGraphNode {
                pid: r.get::<_, i64>(0)? as u32,
                capture_id: r.get::<_, i64>(1)? as u64,
                graph_exec_ptr: r.get::<_, i64>(2)? as u64,
                graph_id: r.get::<_, i64>(3)? as u32,
                node_index: r.get::<_, i64>(4)? as u32,
                name_id: r.get::<_, i64>(5)? as u32,
                stack_id: r.get::<_, i64>(6)? as u32,
                grid: [r.get(7)?, r.get(8)?, r.get(9)?],
                block: [r.get(10)?, r.get(11)?, r.get(12)?],
                stream_id: r.get::<_, i64>(13)? as u32,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn load_python_samples(&self) -> Result<Vec<StoredPythonSample>> {
        let mut stmt = self.conn.prepare(
            "SELECT timestamp_ns, pid, tid, gil_held, blocked_syscall, stack
             FROM python_samples ORDER BY timestamp_ns ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(StoredPythonSample {
                timestamp_ns: r.get::<_, i64>(0)? as u64,
                pid: r.get::<_, i64>(1)? as u32,
                tid: r.get::<_, i64>(2)? as u32,
                gil_held: r.get::<_, i64>(3)? != 0,
                blocked_syscall: r.get(4)?,
                stack: r.get(5)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn load_gpu_health(&self) -> Result<Vec<StoredGpuHealth>> {
        let mut stmt = self.conn.prepare(
            "SELECT timestamp_ns, device_id, name, uuid, sm_clock_mhz, mem_clock_mhz, util_gpu_pct, temp_c, throttle_reasons
             FROM gpu_health ORDER BY timestamp_ns ASC",
        )?;
        let rows = stmt.query_map([], |r| {
            Ok(StoredGpuHealth {
                timestamp_ns: r.get::<_, i64>(0)? as u64,
                device_id: r.get::<_, i64>(1)? as u32,
                name: r.get(2)?,
                uuid: r.get(3)?,
                sm_clock_mhz: r.get::<_, i64>(4)? as u32,
                mem_clock_mhz: r.get::<_, i64>(5)? as u32,
                util_gpu_pct: r.get::<_, i64>(6)? as u32,
                temp_c: r.get::<_, i64>(7)? as u32,
                throttle_reasons: r.get(8)?,
            })
        })?;
        let mut out = Vec::new();
        for row in rows {
            out.push(row?);
        }
        Ok(out)
    }

    pub fn load_trigger(&self) -> Result<Option<StoredTrigger>> {
        let mut stmt = self.conn.prepare(
            "SELECT fired, kind, trigger_pid, trigger_ts_ns, pre_ns, post_ns FROM triggers LIMIT 1",
        )?;
        let mut rows = stmt.query_map([], |r| {
            Ok(StoredTrigger {
                fired: r.get::<_, i64>(0)? != 0,
                kind: r.get(1)?,
                trigger_pid: r.get::<_, i64>(2)? as u32,
                trigger_ts_ns: r.get::<_, i64>(3)? as u64,
                pre_ns: r.get::<_, i64>(4)? as u64,
                post_ns: r.get::<_, i64>(5)? as u64,
            })
        })?;
        if let Some(row) = rows.next() {
            Ok(Some(row?))
        } else {
            Ok(None)
        }
    }

    pub fn query_sql(&self, trace_path: &str, sql: &str, max_rows: usize) -> Result<QueryReport> {
        let mut stmt = self.conn.prepare(sql)?;
        let columns: Vec<String> = stmt.column_names().into_iter().map(|s| s.to_string()).collect();
        let col_count = columns.len();
        let mut rows_iter = stmt.query([])?;
        let mut rows = Vec::new();
        let mut truncated = false;
        while let Some(row) = rows_iter.next()? {
            if rows.len() >= max_rows {
                truncated = true;
                break;
            }
            let mut vals = Vec::with_capacity(col_count);
            for i in 0..col_count {
                let v = match row.get_ref(i)? {
                    ValueRef::Null => serde_json::Value::Null,
                    ValueRef::Integer(n) => serde_json::Value::from(n),
                    ValueRef::Real(f) => serde_json::Value::from(f),
                    ValueRef::Text(t) => serde_json::Value::from(String::from_utf8_lossy(t).into_owned()),
                    ValueRef::Blob(b) => serde_json::Value::from(format!("<blob {} bytes>", b.len())),
                };
                vals.push(v);
            }
            rows.push(vals);
        }
        let row_count = rows.len();
        Ok(QueryReport {
            schema_version: SCHEMA_VERSION.to_string(),
            trace_path: trace_path.to_string(),
            sql: sql.to_string(),
            columns,
            rows,
            row_count,
            truncated,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demangles_long_aten_kernel_without_truncation() {
        let raw = "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_15CUDAFunctor_addIfEENS_6detail5ArrayIPcLi3EEEEEviT0_T1_";
        let dem = demangle_symbol(raw);
        assert!(dem.contains("vectorized_elementwise_kernel"));
        assert!(dem.contains("CUDAFunctor_add"));
        assert!(raw.len() > 90);
    }

    #[test]
    fn roundtrips_strings_events_and_views() {
        let tmp = std::env::temp_dir().join(format!("cprof_store_test_{}.db", std::process::id()));
        let mut store = TraceStore::create(&tmp).unwrap();
        let long_name = "_ZN2at6native29vectorized_elementwise_kernelILi4ENS0_15CUDAFunctor_addIfEENS_6detail5ArrayIPcLi3EEEEEviT0_T1_";
        store
            .insert_strings(42, &[(1, long_name.to_string()), (2, "train.py:88:step".to_string())])
            .unwrap();
        store
            .insert_events(&[StoredEvent {
                pid: 42,
                seq: 1,
                kind: EVENT_KERNEL,
                start_ns: 1_000_000,
                end_ns: 1_500_000,
                tid: 42,
                device_id: 4,
                context_id: 1,
                stream_id: 7,
                correlation_id: 99,
                name_id: 1,
                stack_id: 0,
                graph_id: 0,
                graph_node_id: 0,
                flags: FLAG_REGISTER_SPILL,
                bytes: 0,
                grid: [128, 1, 1],
                block: [256, 1, 1],
                registers_per_thread: 64,
                copy_kind: 0,
                src_mem_kind: 0,
                dst_mem_kind: 0,
                static_shared_mem: 1024,
                dynamic_shared_mem: 2048,
                local_mem_per_thread: 32,
                api_cbid: 0,
            }])
            .unwrap();
        let ro = TraceStore::open_readonly(&tmp).unwrap();
        let q = ro
            .query_sql(tmp.to_str().unwrap(), "SELECT kernel_name, register_spill FROM v_kernels", 10)
            .unwrap();
        assert_eq!(q.row_count, 1);
        assert!(q.rows[0][0].as_str().unwrap().contains("CUDAFunctor_add"));
        assert_eq!(q.rows[0][1].as_i64().unwrap(), 1);
        std::fs::remove_file(&tmp).ok();
    }
}
