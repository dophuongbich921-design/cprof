mod mcp;
mod timeline;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use cprof_collector::cupti_client::*;
use cprof_collector::nvml::Nvml;
use cprof_collector::procfs::{
    descendant_pids, discover_processes, find_cupti_agent_so, monotonic_ns, run_doctor,
};
use cprof_collector::python_sampler::ExternalPythonSampler;
use cprof_core::inspect::{inspect_trace, round2, InspectOptions, DEFAULT_COMM_REGEX};
use cprof_core::shm::ShmTriggerCoordinator;
use cprof_core::triton::{
    default_inductor_cache_dirs, default_triton_cache_dirs, resolve_triton_variants,
};
use cprof_diff::diff_traces;
use cprof_protocol::*;
use cprof_store::*;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::os::unix::io::FromRawFd;
use std::os::unix::process::ExitStatusExt;
use std::path::PathBuf;
use std::process::{Command, ExitStatus, Stdio};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};
use std::time::{Duration, Instant};

#[derive(Parser)]
#[command(
    name = "cprof",
    version,
    about = "AI-native live Linux CPU, Python, and CUDA causal profiler"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Check host capabilities, GPUs, CUPTI agent, and unprivileged support
    Doctor,

    /// Discover CUDA workers, API/schedulers, dataloaders, and live cprof agents
    Discover {
        #[arg(long)]
        pid: Option<u32>,
    },

    /// Launch a workload with dormant/active CUPTI agent (zero root, zero system env mutation)
    Run {
        /// Output SQLite trace path (.cprof.db)
        #[arg(long, default_value = "trace.cprof.db")]
        out: PathBuf,

        /// Keep agent dormant (0% overhead) for later live `cprof attach --pid`
        #[arg(long)]
        dormant: bool,

        /// Capture mode: exact | trigger | whole-graph
        #[arg(long, default_value = "exact")]
        mode: String,

        /// Event ring capacity
        #[arg(long, default_value_t = 262_144)]
        capacity: u64,

        /// Delay before arming (ms), useful to skip startup/warmup
        #[arg(long, default_value_t = 0)]
        delay_ms: u64,

        /// Capture duration (ms); 0 = capture until process exits (or trigger fires)
        #[arg(long, default_value_t = 0)]
        duration_ms: u64,

        /// Trigger Ring 2.0: fire on GPU idle bubble >= N ms
        #[arg(long)]
        trigger_idle_ms: Option<f64>,

        /// Trigger Ring 2.0: fire on implicit CUDA sync stall >= N ms
        #[arg(long)]
        trigger_sync_ms: Option<f64>,

        /// Trigger Ring 2.0: pre-trigger context window (ms)
        #[arg(long, default_value_t = 50.0)]
        pre_ms: f64,

        /// Trigger Ring 2.0: post-trigger context window (ms)
        #[arg(long, default_value_t = 50.0)]
        post_ms: f64,

        /// Also run external non-pausing CPython stack/GIL sampler on the child process tree
        #[arg(long)]
        python_sample: bool,

        /// External Python sampler frequency in Hz (10..=1000)
        #[arg(long, default_value_t = 200)]
        sample_hz: u32,

        /// Command and arguments to run (after `--`)
        #[arg(last = true, required = true)]
        command: Vec<String>,
    },

    /// Live attach to one or more running processes (or a whole PID tree)
    Attach {
        /// Comma-separated target PIDs
        #[arg(long, value_delimiter = ',')]
        pid: Vec<u32>,

        /// Discover and attach to all processes under this root PID
        #[arg(long)]
        pid_tree: Option<u32>,

        /// Output SQLite trace path (.cprof.db)
        #[arg(long, default_value = "attach.cprof.db")]
        out: PathBuf,

        /// Capture mode: exact | trigger | whole-graph
        #[arg(long, default_value = "exact")]
        mode: String,

        /// Capture duration (ms)
        #[arg(long, default_value_t = 3000)]
        duration_ms: u64,

        /// Event ring capacity per process
        #[arg(long, default_value_t = 262_144)]
        capacity: u64,

        /// Trigger Ring 2.0: fire on GPU idle bubble >= N ms
        #[arg(long)]
        trigger_idle_ms: Option<f64>,

        /// Trigger Ring 2.0: fire on implicit CUDA sync stall >= N ms
        #[arg(long)]
        trigger_sync_ms: Option<f64>,

        /// Trigger Ring 2.0: pre-trigger context window (ms)
        #[arg(long, default_value_t = 50.0)]
        pre_ms: f64,

        /// Trigger Ring 2.0: post-trigger context window (ms)
        #[arg(long, default_value_t = 50.0)]
        post_ms: f64,

        /// Also run external non-pausing CPython stack/GIL sampler
        #[arg(long)]
        python_sample: bool,

        /// External Python sampler frequency in Hz (10..=1000)
        #[arg(long, default_value_t = 200)]
        sample_hz: u32,
    },

    /// Progressively inspect a .cprof.db trace (L0 -> L1 -> L2, token-budgeted)
    Inspect {
        /// Path to .cprof.db trace
        trace: PathBuf,

        /// Detail level: l0 | l1 | l2
        #[arg(long, default_value = "l0")]
        level: String,

        /// Target token budget hint
        #[arg(long, default_value_t = 1000)]
        budget_tokens: usize,

        /// Drill down into the N-th largest GPU idle gap
        #[arg(long)]
        gap: Option<usize>,

        /// Drill down into a specific CUDA Graph ID or Capture ID
        #[arg(long)]
        graph: Option<u32>,

        /// Show detailed implicit sync stack attribution report
        #[arg(long)]
        syncs: bool,

        /// Show resolved Triton & TorchInductor kernel source files and compile metadata
        #[arg(long)]
        triton: bool,

        /// Show active Python asyncio Task coroutine stacks
        #[arg(long)]
        async_tasks: bool,

        /// Regex for classifying communication kernels
        #[arg(long, default_value = DEFAULT_COMM_REGEX)]
        comm_regex: String,
    },

    /// Write a self-contained, interactive multi-GPU HTML timeline
    Timeline(timeline::Options),

    /// Export a trace as Chrome Trace JSON or native Perfetto protobuf
    Export {
        #[command(flatten)]
        options: timeline::Options,
        #[arg(long, value_enum, default_value = "chrome")]
        format: timeline::Format,
    },

    /// Statistical A/B diff between two .cprof.db traces (Delta Waterfall + Bootstrap CI + Mann-Whitney U)
    Diff {
        before: PathBuf,
        after: PathBuf,
        #[arg(long)]
        comm_regex: Option<String>,
    },

    /// Run a read-only SQL query against a .cprof.db trace
    Query {
        trace: PathBuf,
        #[arg(long)]
        sql: String,
        #[arg(long, default_value_t = 200)]
        limit: usize,
    },

    /// Start built-in stdio MCP (Model Context Protocol) server for AI coding agents
    Mcp,

    /// Generate JSON Schemas for all cprof protocol outputs
    GenSchemas {
        #[arg(long, default_value = "schemas")]
        out_dir: PathBuf,
    },
}

fn dedup_events(events: &mut Vec<StoredEvent>) {
    let mut seen = HashSet::with_capacity(events.len());
    events.retain(|e| seen.insert((e.pid, e.seq)));
}

fn dedup_graph_nodes(nodes: &mut Vec<StoredGraphNode>) {
    let mut best: HashMap<(u32, u64, u32), StoredGraphNode> = HashMap::with_capacity(nodes.len());
    let mut order: Vec<(u32, u64, u32)> = Vec::with_capacity(nodes.len());
    for n in nodes.drain(..) {
        let key = (n.pid, n.capture_id, n.node_index);
        match best.entry(key) {
            std::collections::hash_map::Entry::Vacant(v) => {
                order.push(key);
                v.insert(n);
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                // Prefer post-instantiate backfilled record (non-zero graph_id / graph_exec_ptr)
                if (o.get().graph_id == 0 && n.graph_id != 0)
                    || (o.get().graph_exec_ptr == 0 && n.graph_exec_ptr != 0)
                {
                    o.insert(n);
                }
            }
        }
    }
    for key in order {
        if let Some(n) = best.remove(&key) {
            nodes.push(n);
        }
    }
}

fn merge_strings(
    dst: &mut HashMap<u32, HashMap<u32, String>>,
    pid: u32,
    incoming: Vec<(u32, String)>,
) {
    let entry = dst.entry(pid).or_default();
    for (id, text) in incoming {
        entry.insert(id, text);
    }
}

fn verdict_str(v: &QualityVerdict) -> &'static str {
    match v {
        QualityVerdict::Clean => "clean",
        QualityVerdict::Degraded => "degraded",
        QualityVerdict::Invalid => "invalid",
    }
}

fn persist_quality_meta(
    store: &TraceStore,
    verdict: &QualityVerdict,
    warnings: &[String],
) -> Result<()> {
    store.set_meta("capture_verdict", verdict_str(verdict))?;
    store.set_meta("capture_warnings_json", &serde_json::to_string(warnings)?)?;
    Ok(())
}

fn parse_mode(m: &str, trigger_idle: Option<f64>, trigger_sync: Option<f64>) -> u32 {
    if trigger_idle.is_some() || trigger_sync.is_some() || m == "trigger" {
        MODE_TRIGGER_RING
    } else if m == "whole-graph" {
        MODE_WHOLE_GRAPH
    } else {
        MODE_EXACT
    }
}

fn mode_name(m: u32) -> &'static str {
    match m {
        MODE_TRIGGER_RING => "trigger_ring",
        MODE_WHOLE_GRAPH => "whole_graph",
        _ => "exact",
    }
}

struct AttachParams {
    pids: Vec<u32>,
    from_pid_tree: bool,
    out: PathBuf,
    mode: u32,
    duration_ms: u64,
    capacity: u64,
    trigger_idle_ms: Option<f64>,
    trigger_sync_ms: Option<f64>,
    pre_ms: f64,
    post_ms: f64,
    python_sample: bool,
    sample_hz: u32,
    wait_for_exit_pid: Option<u32>,
}

fn exit_status_code(st: ExitStatus) -> i32 {
    if let Some(code) = st.code() {
        code
    } else if let Some(sig) = st.signal() {
        128 + sig
    } else {
        1
    }
}

fn stderr_stdio() -> Stdio {
    unsafe {
        let fd = libc::dup(2);
        if fd >= 0 {
            Stdio::from(std::fs::File::from_raw_fd(fd))
        } else {
            Stdio::null()
        }
    }
}

fn collect_triton_pairs(
    events: &[StoredEvent],
    strings_by_pid: &HashMap<u32, HashMap<u32, String>>,
) -> Vec<(String, u32)> {
    let mut pairs = Vec::new();
    let mut seen = HashSet::new();
    for e in events.iter().filter(|e| e.kind == EVENT_KERNEL) {
        if let Some(name) = strings_by_pid.get(&e.pid).and_then(|m| m.get(&e.name_id)) {
            let bt = (e.block[0].max(1) * e.block[1].max(1) * e.block[2].max(1)) as u32;
            if seen.insert((name.clone(), bt)) {
                pairs.push((name.clone(), bt));
            }
        }
    }
    pairs
}

fn format_python_sample_error(errno: i32, samples: usize, lost: u64) -> Option<String> {
    if errno == libc::EPERM || errno == libc::EACCES {
        Some(format!(
            "PYTHON_SAMPLE_EPERM: process_vm_readv denied (errno={}); yama/ptrace_scope=1 blocks independent attach without root — use `cprof run --python-sample` instead (samples={}, lost={})",
            errno, samples, lost
        ))
    } else if samples == 0 && lost > 0 {
        Some(format!(
            "PYTHON_SAMPLE_FAILED: 0 Python samples collected with {} failed reads (errno={})",
            lost, errno
        ))
    } else if samples == 0 {
        Some(
            "PYTHON_SAMPLE_EMPTY: --python-sample requested but 0 Python samples were collected"
                .to_string(),
        )
    } else {
        None
    }
}

fn pid_alive(pid: u32) -> bool {
    std::path::Path::new(&format!("/proc/{}", pid)).exists()
}

fn spawn_python_sampler_thread(
    enabled: bool,
    sample_hz: u32,
    stop_flag: Arc<AtomicBool>,
    target_pids: Arc<Mutex<BTreeSet<u32>>>,
    py_out: Arc<Mutex<Vec<StoredPythonSample>>>,
    async_out: Arc<Mutex<Vec<StoredAsyncSample>>>,
    py_lost: Arc<Mutex<u64>>,
    py_err_ref: Arc<Mutex<i32>>,
) -> std::thread::JoinHandle<()> {
    let clamped_hz = sample_hz.clamp(10, 1000);
    let sleep_us = 1_000_000u64 / (clamped_hz as u64);
    let rescan_every = (clamped_hz / 20).max(1);
    std::thread::spawn(move || {
        if !enabled {
            return;
        }
        let mut samplers: HashMap<u32, ExternalPythonSampler> = HashMap::new();
        let mut attach_attempts: HashMap<u32, u32> = HashMap::new();
        let mut tick: u32 = 0;

        while !stop_flag.load(Ordering::Acquire) {
            if tick % rescan_every == 0 {
                let desired: Vec<u32> = target_pids.lock().unwrap().iter().copied().collect();
                for p in desired {
                    if samplers.contains_key(&p) {
                        continue;
                    }
                    let tries = attach_attempts.entry(p).or_insert(0);
                    if *tries >= 30 || !pid_alive(p) {
                        continue;
                    }
                    *tries += 1;
                    if let Some(s) = ExternalPythonSampler::attach(p) {
                        samplers.insert(p, s);
                    }
                }
                samplers.retain(|&p, _| pid_alive(p));
            }
            tick = tick.wrapping_add(1);

            for s in samplers.values() {
                let (mut batch, mut abatch, lost) = s.sample_once();
                if !batch.is_empty() {
                    py_out.lock().unwrap().append(&mut batch);
                }
                if !abatch.is_empty() {
                    async_out.lock().unwrap().append(&mut abatch);
                }
                if lost > 0 {
                    *py_lost.lock().unwrap() += lost;
                    let e = s.last_errno.get();
                    if e != 0 {
                        *py_err_ref.lock().unwrap() = e;
                    }
                }
            }
            std::thread::sleep(Duration::from_micros(sleep_us));
        }
    })
}

fn spawn_nvml_thread(
    stop_flag: Arc<AtomicBool>,
    health_out: Arc<Mutex<Vec<StoredGpuHealth>>>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let Some(nvml) = Nvml::open() else {
            return;
        };
        while !stop_flag.load(Ordering::Acquire) {
            let mut h = nvml.sample_health(monotonic_ns());
            if !h.is_empty() {
                health_out.lock().unwrap().append(&mut h);
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    })
}

fn sleep_post_trigger_window(post_ms: f64) {
    let total_ms = (post_ms.max(0.0) as u64) + 35;
    std::thread::sleep(Duration::from_millis(total_ms));
}

fn run_coordinated_capture(params: AttachParams) -> Result<CaptureSummary> {
    let t0 = Instant::now();
    // Deduplicate requested PIDs preserving order
    let mut target_pids = Vec::new();
    for &p in &params.pids {
        if !target_pids.contains(&p) {
            target_pids.push(p);
        }
    }

    let shm_name = format!(
        "/cprof_shm_{}_{}",
        std::process::id(),
        monotonic_ns() % 1_000_000
    );
    let shm_coord = if params.mode == MODE_TRIGGER_RING {
        Some(ShmTriggerCoordinator::create(
            &shm_name,
            (params.pre_ms * 1e6) as u64,
            (params.post_ms * 1e6) as u64,
        )?)
    } else {
        None
    };

    // Classify every requested PID explicitly before ARM
    let mut gpu_pids = Vec::new();
    let mut dead_before_arm: HashSet<u32> = HashSet::new();
    let mut no_agent_pids: HashSet<u32> = HashSet::new();
    let mut warnings = Vec::new();
    let mut pid_degraded = false;

    for &p in &target_pids {
        if !pid_alive(p) {
            dead_before_arm.insert(p);
            warnings.push(format!(
                "TARGET_PID_NOT_RUNNING: PID {} was not running at attach time",
                p
            ));
            pid_degraded = true;
        } else if agent_socket_path(p).exists() {
            gpu_pids.push(p);
        } else {
            no_agent_pids.insert(p);
        }
    }

    // ARM all GPU agents
    let mut base_req = CprofControlRequest {
        command: CMD_ARM,
        mode: params.mode,
        capacity: params.capacity,
        sync_stack_threshold_ns: 100_000,
        trigger_idle_ns: params.trigger_idle_ms.map(|v| (v * 1e6) as u64).unwrap_or(0),
        trigger_sync_ns: params.trigger_sync_ms.map(|v| (v * 1e6) as u64).unwrap_or(0),
        trigger_pre_ns: (params.pre_ms * 1e6) as u64,
        trigger_post_ns: (params.post_ms * 1e6) as u64,
        ..Default::default()
    };
    if let Some(ref sc) = shm_coord {
        let nb = sc.name.as_bytes();
        let n = nb.len().min(63);
        base_req.shm_name[..n].copy_from_slice(&nb[..n]);
    }

    let mut armed_pids = Vec::new();
    let mut arm_failed_pids: HashMap<u32, String> = HashMap::new();
    for &p in &gpu_pids {
        match send_request(p, &base_req) {
            Ok(b) if b.resp.status == 0 => armed_pids.push(p),
            Ok(b) => {
                let msg = response_message(&b.resp);
                warnings.push(format!("PID_ARM_FAILED: PID {} ARM failed: {}", p, msg));
                arm_failed_pids.insert(p, msg);
                pid_degraded = true;
            }
            Err(e) => {
                let msg = e.to_string();
                warnings.push(format!("PID_ARM_FAILED: PID {} ARM error: {}", p, msg));
                arm_failed_pids.insert(p, msg);
                pid_degraded = true;
            }
        }
    }

    // Spawn background host samplers (external CPython 3.12 + NVML health)
    let stop_flag = Arc::new(AtomicBool::new(false));
    let py_samples_buf: Arc<Mutex<Vec<StoredPythonSample>>> = Arc::new(Mutex::new(Vec::new()));
    let async_samples_buf: Arc<Mutex<Vec<StoredAsyncSample>>> = Arc::new(Mutex::new(Vec::new()));
    let py_lost_count = Arc::new(Mutex::new(0u64));
    let py_last_errno = Arc::new(Mutex::new(0i32));
    let gpu_health_buf: Arc<Mutex<Vec<StoredGpuHealth>>> = Arc::new(Mutex::new(Vec::new()));

    let shared_py_pids = Arc::new(Mutex::new(
        target_pids
            .iter()
            .copied()
            .filter(|&p| !dead_before_arm.contains(&p))
            .collect::<BTreeSet<u32>>(),
    ));
    let py_thread = spawn_python_sampler_thread(
        params.python_sample,
        params.sample_hz,
        stop_flag.clone(),
        shared_py_pids,
        py_samples_buf.clone(),
        async_samples_buf.clone(),
        py_lost_count.clone(),
        py_last_errno.clone(),
    );
    let nvml_thread = spawn_nvml_thread(stop_flag.clone(), gpu_health_buf.clone());

    // State per PID for incremental snapshotting
    let mut last_seq: HashMap<u32, u64> = HashMap::new();
    let mut last_str: HashMap<u32, u32> = HashMap::new();
    let mut last_gn: HashMap<u32, u32> = HashMap::new();

    let mut all_strings: HashMap<u32, HashMap<u32, String>> = HashMap::new();
    let mut all_graph_nodes: Vec<StoredGraphNode> = Vec::new();
    let mut all_events: Vec<StoredEvent> = Vec::new();
    let mut dropped_by_pid: HashMap<u32, u64> = HashMap::new();
    let mut trigger_fired = false;
    let mut trigger_kind_u32 = 0u32;
    let mut trigger_pid_u32 = 0u32;
    let mut trigger_ts = 0u64;

    let poll_start = Instant::now();
    let max_wait = if params.duration_ms > 0 {
        Duration::from_millis(params.duration_ms)
    } else {
        Duration::from_secs(3600)
    };
    let mut last_snapshot_at = Instant::now();
    let mut last_status_at = Instant::now();

    // Main wait / poll loop
    loop {
        if poll_start.elapsed() >= max_wait {
            break;
        }
        if let Some(exit_pid) = params.wait_for_exit_pid {
            if !pid_alive(exit_pid) {
                break;
            }
        }
        if let Some(ref sc) = shm_coord {
            let (epoch, tpid, tkind, tts) = sc.trigger_info();
            if epoch > 0 && !trigger_fired {
                trigger_fired = true;
                trigger_pid_u32 = tpid;
                trigger_kind_u32 = tkind;
                trigger_ts = tts;
                sleep_post_trigger_window(params.post_ms);
                break;
            }
        }

        // In Trigger Ring mode, periodically send CMD_STATUS to flush CUPTI activity buffers
        // so triggers on low-rate workloads fire promptly without waiting for 4 MiB buffers to fill.
        if params.mode == MODE_TRIGGER_RING && last_status_at.elapsed() >= Duration::from_millis(45)
        {
            last_status_at = Instant::now();
            let st_req = CprofControlRequest {
                command: CMD_STATUS,
                ..Default::default()
            };
            for &p in &armed_pids {
                if !pid_alive(p) {
                    continue;
                }
                if let Ok(batch) = send_request(p, &st_req) {
                    if batch.resp.trigger_fired != 0 && !trigger_fired {
                        trigger_fired = true;
                        trigger_kind_u32 = batch.resp.trigger_kind;
                        trigger_pid_u32 = batch.resp.trigger_pid;
                        trigger_ts = batch.resp.trigger_ts_ns;
                        sleep_post_trigger_window(params.post_ms);
                        break;
                    }
                }
            }
            if trigger_fired {
                break;
            }
        }

        // Periodic lightweight snapshot for exact/whole-graph mode (keeps ring fresh on long captures)
        if params.mode != MODE_TRIGGER_RING
            && last_snapshot_at.elapsed() >= Duration::from_millis(220)
        {
            last_snapshot_at = Instant::now();
            for &p in &armed_pids {
                if !pid_alive(p) {
                    continue;
                }
                let sreq = CprofControlRequest {
                    command: CMD_SNAPSHOT,
                    last_event_seq: *last_seq.get(&p).unwrap_or(&0),
                    last_string_id: *last_str.get(&p).unwrap_or(&0),
                    last_graph_node_idx: *last_gn.get(&p).unwrap_or(&0),
                    ..Default::default()
                };
                if let Ok(batch) = send_request(p, &sreq) {
                    let prev_d = dropped_by_pid.entry(p).or_insert(0);
                    *prev_d = (*prev_d).max(batch.resp.dropped_events);
                    if let Some(mx) = batch.strings.iter().map(|(id, _)| *id).max() {
                        last_str.insert(p, mx);
                    }
                    let gn_add = batch.graph_nodes.len() as u32;
                    *last_gn.entry(p).or_insert(0) += gn_add;
                    if let Some(mx) = batch.events.iter().map(|e| e.seq).max() {
                        last_seq.insert(p, mx);
                    }
                    merge_strings(&mut all_strings, p, batch.strings);
                    all_graph_nodes.extend(batch.graph_nodes);
                    all_events.extend(batch.events);
                }
            }
        }

        std::thread::sleep(Duration::from_millis(15));
    }

    // STOP all armed agents (leaves them dormant for zero-overhead live re-attach!)
    let mut stopped_ok: HashSet<u32> = HashSet::new();
    let mut exited_before_stop: HashSet<u32> = HashSet::new();
    for &p in &armed_pids {
        if !pid_alive(p) {
            exited_before_stop.insert(p);
            warnings.push(format!(
                "PID_EXITED_DURING_CAPTURE: PID {} exited before STOP/flush completed",
                p
            ));
            pid_degraded = true;
            continue;
        }
        let stop_req = CprofControlRequest {
            command: CMD_STOP,
            last_event_seq: *last_seq.get(&p).unwrap_or(&0),
            last_string_id: *last_str.get(&p).unwrap_or(&0),
            last_graph_node_idx: *last_gn.get(&p).unwrap_or(&0),
            ..Default::default()
        };
        match send_request(p, &stop_req) {
            Ok(batch) => {
                stopped_ok.insert(p);
                let prev_d = dropped_by_pid.entry(p).or_insert(0);
                *prev_d = (*prev_d).max(batch.resp.dropped_events);
                if batch.resp.trigger_fired != 0 && !trigger_fired {
                    trigger_fired = true;
                    trigger_kind_u32 = batch.resp.trigger_kind;
                    trigger_pid_u32 = batch.resp.trigger_pid;
                    trigger_ts = batch.resp.trigger_ts_ns;
                }
                merge_strings(&mut all_strings, p, batch.strings);
                all_graph_nodes.extend(batch.graph_nodes);
                all_events.extend(batch.events);
            }
            Err(e) => {
                exited_before_stop.insert(p);
                warnings.push(format!(
                    "PID_EXITED_DURING_CAPTURE: PID {} failed STOP/flush ({})",
                    p, e
                ));
                pid_degraded = true;
            }
        }
    }

    stop_flag.store(true, Ordering::Release);
    let _ = py_thread.join();
    let _ = nvml_thread.join();

    dedup_events(&mut all_events);
    dedup_graph_nodes(&mut all_graph_nodes);

    let py_vec = py_samples_buf.lock().unwrap().clone();
    let async_vec = async_samples_buf.lock().unwrap().clone();
    let health_vec = gpu_health_buf.lock().unwrap().clone();
    let lost_py = *py_lost_count.lock().unwrap();
    let dropped_total: u64 = dropped_by_pid.values().sum();

    let mut gpu_events_by_pid: HashMap<u32, u64> = HashMap::new();
    for e in &all_events {
        *gpu_events_by_pid.entry(e.pid).or_insert(0) += 1;
    }
    let mut py_samples_by_pid: HashMap<u32, u64> = HashMap::new();
    for s in &py_vec {
        *py_samples_by_pid.entry(s.pid).or_insert(0) += 1;
    }

    let mut pid_statuses = Vec::with_capacity(target_pids.len());
    for &p in &target_pids {
        let ev_cnt = *gpu_events_by_pid.get(&p).unwrap_or(&0);
        let py_cnt = *py_samples_by_pid.get(&p).unwrap_or(&0);
        let (state, note) = if dead_before_arm.contains(&p) {
            (
                "exited_early".to_string(),
                Some("target PID was not running before attach".to_string()),
            )
        } else if let Some(err) = arm_failed_pids.get(&p) {
            ("arm_failed".to_string(), Some(err.clone()))
        } else if exited_before_stop.contains(&p) {
            (
                "exited_early".to_string(),
                Some("process exited before STOP/flush completed".to_string()),
            )
        } else if stopped_ok.contains(&p) {
            if ev_cnt > 0 {
                ("captured".to_string(), None)
            } else if params.from_pid_tree && !all_events.is_empty() {
                (
                    "no_events".to_string(),
                    Some("launcher/helper initialized CUDA driver without running kernels".to_string()),
                )
            } else {
                warnings.push(format!(
                    "PID_ZERO_GPU_EVENTS: PID {} was armed but produced 0 GPU events",
                    p
                ));
                pid_degraded = true;
                (
                    "no_events".to_string(),
                    Some("armed agent produced 0 GPU events".to_string()),
                )
            }
        } else if no_agent_pids.contains(&p) {
            if py_cnt > 0 {
                (
                    "python_only".to_string(),
                    Some(if params.from_pid_tree {
                        "non-CUDA process in pid-tree (Python sampled)".to_string()
                    } else {
                        "no CUPTI agent socket (Python sampled only)".to_string()
                    }),
                )
            } else {
                if !params.from_pid_tree {
                    warnings.push(format!(
                        "TARGET_PID_NO_AGENT: PID {} has no live CUPTI agent socket",
                        p
                    ));
                    pid_degraded = true;
                }
                (
                    "no_agent_socket".to_string(),
                    Some(if params.from_pid_tree {
                        "non-CUDA process in pid-tree".to_string()
                    } else {
                        "no CUPTI agent socket; launch with `cprof run --dormant` first".to_string()
                    }),
                )
            }
        } else {
            ("unknown".to_string(), None)
        };

        pid_statuses.push(PidCaptureStatus {
            pid: p,
            state,
            gpu_events: ev_cnt,
            python_samples: py_cnt,
            note,
        });
    }

    // Persist everything into unified SQLite .cprof.db
    let mut store = TraceStore::create(&params.out)?;
    store.set_meta("schema_version", SCHEMA_VERSION)?;
    store.set_meta("mode", mode_name(params.mode))?;
    store.set_meta("dropped_events", &dropped_total.to_string())?;
    store.set_meta("lost_python_samples", &lost_py.to_string())?;

    let mut unique_strings = 0u64;
    let mut max_sym_len = 0usize;
    for (p, smap) in &all_strings {
        let mut pairs: Vec<(u32, String)> = smap.iter().map(|(id, s)| (*id, s.clone())).collect();
        pairs.sort_by_key(|(id, _)| *id);
        unique_strings += pairs.len() as u64;
        for (_, s) in &pairs {
            max_sym_len = max_sym_len.max(s.len());
        }
        store.insert_strings(*p, &pairs)?;
    }

    store.insert_events(&all_events)?;
    store.insert_graph_nodes(&all_graph_nodes)?;
    store.insert_python_samples(&py_vec)?;
    store.insert_async_samples(&async_vec)?;

    let triton_pairs = collect_triton_pairs(&all_events, &all_strings);
    let triton_resolved: Vec<TritonSourceInfo> = resolve_triton_variants(
        &triton_pairs,
        &default_triton_cache_dirs(),
        &default_inductor_cache_dirs(),
    )
    .into_values()
    .collect();
    store.insert_triton_sources(&triton_resolved)?;
    store.insert_gpu_health(&health_vec)?;

    if params.mode == MODE_TRIGGER_RING {
        store.insert_trigger(&StoredTrigger {
            fired: trigger_fired,
            kind: trigger_kind_name(trigger_kind_u32).to_string(),
            trigger_pid: trigger_pid_u32,
            trigger_ts_ns: trigger_ts,
            pre_ns: (params.pre_ms * 1e6) as u64,
            post_ns: (params.post_ms * 1e6) as u64,
        })?;
    }

    let sync_with_stack = all_events
        .iter()
        .filter(|e| e.kind == EVENT_SYNC && e.stack_id != 0)
        .count() as u64;

    let mut py_degraded = false;
    if params.python_sample {
        store.set_meta("python_sample_requested", "1")?;
        let py_errno = *py_last_errno.lock().unwrap();
        if let Some(msg) = format_python_sample_error(py_errno, py_vec.len(), lost_py) {
            store.set_meta("python_sample_error", &msg)?;
            warnings.push(msg);
            py_degraded = true;
        }
    }
    if all_events.is_empty() && py_vec.is_empty() {
        warnings
            .push("NO_EVENTS_CAPTURED: 0 GPU events and 0 Python samples captured".to_string());
    }

    let verdict = if dropped_total > 0
        || py_degraded
        || pid_degraded
        || (all_events.is_empty() && py_vec.is_empty())
    {
        QualityVerdict::Degraded
    } else {
        QualityVerdict::Clean
    };
    persist_quality_meta(&store, &verdict, &warnings)?;

    Ok(CaptureSummary {
        schema_version: SCHEMA_VERSION.to_string(),
        status: "completed".to_string(),
        child_exit_code: None,
        trace_path: params.out.display().to_string(),
        mode: mode_name(params.mode).to_string(),
        pids: target_pids,
        pid_statuses,
        duration_ms: round2(t0.elapsed().as_secs_f64() * 1000.0),
        total_events: all_events.len() as u64,
        unique_strings,
        max_symbol_len: max_sym_len,
        truncated_symbols: 0, // String Interning eliminates 127B truncation!
        graph_capture_nodes: all_graph_nodes.len() as u64,
        sync_events_with_stack: sync_with_stack,
        python_samples: py_vec.len() as u64,
        async_task_samples: async_vec.len() as u64,
        triton_kernels_resolved: triton_resolved.len() as u64,
        trigger_fired,
        trigger_kind: if trigger_fired {
            Some(trigger_kind_name(trigger_kind_u32).to_string())
        } else {
            None
        },
        trigger_pid: if trigger_fired {
            Some(trigger_pid_u32)
        } else {
            None
        },
        quality: QualityReport {
            verdict,
            dropped_events: dropped_total,
            lost_python_samples: lost_py,
            clock_inverted_pairs: 0,
            warnings,
        },
    })
}

fn generate_schemas(out_dir: &PathBuf) -> Result<()> {
    std::fs::create_dir_all(out_dir)?;
    let schemas: Vec<(&str, schemars::schema::RootSchema)> = vec![
        ("doctor.schema.json", schemars::schema_for!(DoctorReport)),
        ("discover.schema.json", schemars::schema_for!(DiscoverReport)),
        ("capture.schema.json", schemars::schema_for!(CaptureSummary)),
        ("inspect.schema.json", schemars::schema_for!(InspectReport)),
        ("diff.schema.json", schemars::schema_for!(DiffReport)),
        ("query.schema.json", schemars::schema_for!(QueryReport)),
    ];
    for (name, schema) in schemas {
        let path = out_dir.join(name);
        std::fs::write(&path, serde_json::to_string_pretty(&schema)? + "\n")?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    match cli.cmd {
        Commands::Doctor => {
            println!("{}", serde_json::to_string_pretty(&run_doctor())?);
        }
        Commands::Discover { pid } => {
            println!("{}", serde_json::to_string_pretty(&discover_processes(pid))?);
        }
        Commands::Run {
            out,
            dormant,
            mode,
            capacity,
            delay_ms,
            duration_ms,
            trigger_idle_ms,
            trigger_sync_ms,
            pre_ms,
            post_ms,
            python_sample,
            sample_hz,
            command,
        } => {
            let agent_so = find_cupti_agent_so().context(
                "libcprof_cupti_cuda12.so not found; build it with `cmake -S . -B build && cmake --build build`",
            )?;
            let mut cmd = Command::new(&command[0]);
            if command.len() > 1 {
                cmd.args(&command[1..]);
            }
            // Inject ONLY into the spawned child process tree — NEVER mutate system env!
            cmd.env("CUDA_INJECTION64_PATH", &agent_so);

            if dormant {
                let mut child = cmd.spawn().context("failed to spawn child command")?;
                let status = child.wait()?;
                if !status.success() {
                    std::process::exit(exit_status_code(status));
                }
                return Ok(());
            }

            let t0 = Instant::now();
            let parsed_mode = parse_mode(&mode, trigger_idle_ms, trigger_sync_ms);

            // Per-run temp directory for worker exit dumps (critical for torchrun / mp.spawn / fast scripts)
            let exit_dump_dir = std::env::temp_dir().join(format!(
                "cprof-dumps-{}-{}",
                std::process::id(),
                monotonic_ns()
            ));
            std::fs::create_dir_all(&exit_dump_dir)?;
            cmd.env("CPROF_EXIT_DUMP_DIR", &exit_dump_dir);

            let shm_name = format!(
                "/cprof_run_{}_{}",
                std::process::id(),
                monotonic_ns() % 1_000_000
            );
            let shm_coord = if parsed_mode == MODE_TRIGGER_RING {
                Some(ShmTriggerCoordinator::create(
                    &shm_name,
                    (pre_ms * 1e6) as u64,
                    (post_ms * 1e6) as u64,
                )?)
            } else {
                None
            };

            if delay_ms == 0 {
                cmd.env("CPROF_AUTO_ARM", "1");
                cmd.env(
                    "CPROF_ARM_MODE",
                    match parsed_mode {
                        MODE_TRIGGER_RING => "trigger",
                        MODE_WHOLE_GRAPH => "whole-graph",
                        _ => "exact",
                    },
                );
                cmd.env("CPROF_CAPACITY", capacity.to_string());
                if let Some(v) = trigger_idle_ms {
                    cmd.env("CPROF_TRIGGER_IDLE_MS", v.to_string());
                }
                if let Some(v) = trigger_sync_ms {
                    cmd.env("CPROF_TRIGGER_SYNC_MS", v.to_string());
                }
                cmd.env("CPROF_TRIGGER_PRE_MS", pre_ms.to_string());
                cmd.env("CPROF_TRIGGER_POST_MS", post_ms.to_string());
                if let Some(ref sc) = shm_coord {
                    cmd.env("CPROF_SHM_NAME", &sc.name);
                }
            }

            // Redirect child stdout to stderr so `cprof run` stdout stays 100% pure JSON!
            cmd.stdout(stderr_stdio());
            cmd.stderr(Stdio::inherit());
            let mut child = cmd.spawn().context("failed to spawn child command")?;
            let child_pid = child.id();

            let mut base_arm_req = CprofControlRequest {
                command: CMD_ARM,
                mode: parsed_mode,
                capacity,
                sync_stack_threshold_ns: 100_000,
                trigger_idle_ns: trigger_idle_ms.map(|v| (v * 1e6) as u64).unwrap_or(0),
                trigger_sync_ns: trigger_sync_ms.map(|v| (v * 1e6) as u64).unwrap_or(0),
                trigger_pre_ns: (pre_ms * 1e6) as u64,
                trigger_post_ns: (post_ms * 1e6) as u64,
                ..Default::default()
            };
            if let Some(ref sc) = shm_coord {
                let nb = sc.name.as_bytes();
                let n = nb.len().min(63);
                base_arm_req.shm_name[..n].copy_from_slice(&nb[..n]);
            }

            let stop_flag = Arc::new(AtomicBool::new(false));
            let py_buf: Arc<Mutex<Vec<StoredPythonSample>>> = Arc::new(Mutex::new(Vec::new()));
            let async_buf: Arc<Mutex<Vec<StoredAsyncSample>>> = Arc::new(Mutex::new(Vec::new()));
            let py_lost = Arc::new(Mutex::new(0u64));
            let py_last_errno = Arc::new(Mutex::new(0i32));
            let health_buf: Arc<Mutex<Vec<StoredGpuHealth>>> = Arc::new(Mutex::new(Vec::new()));

            let shared_py_pids = Arc::new(Mutex::new(BTreeSet::from([child_pid])));
            let py_thread = spawn_python_sampler_thread(
                python_sample,
                sample_hz,
                stop_flag.clone(),
                shared_py_pids.clone(),
                py_buf.clone(),
                async_buf.clone(),
                py_lost.clone(),
                py_last_errno.clone(),
            );
            let nv_thread = spawn_nvml_thread(stop_flag.clone(), health_buf.clone());

            let mut discovered_pids: BTreeSet<u32> = BTreeSet::from([child_pid]);
            let mut agent_pids: BTreeSet<u32> = BTreeSet::new();
            let mut armed_pids: BTreeSet<u32> = BTreeSet::new();
            let mut arm_failed_pids: HashMap<u32, String> = HashMap::new();
            let mut stopped_pids: BTreeSet<u32> = BTreeSet::new();
            let mut exit_dump_pids: BTreeSet<u32> = BTreeSet::new();

            let mut last_seq: HashMap<u32, u64> = HashMap::new();
            let mut last_str: HashMap<u32, u32> = HashMap::new();
            let mut last_gn: HashMap<u32, u32> = HashMap::new();

            let mut all_strings: HashMap<u32, HashMap<u32, String>> = HashMap::new();
            let mut all_graph_nodes: Vec<StoredGraphNode> = Vec::new();
            let mut all_events: Vec<StoredEvent> = Vec::new();
            let mut dropped_by_pid: HashMap<u32, u64> = HashMap::new();
            let mut run_warnings: Vec<String> = Vec::new();

            let mut trigger_fired = false;
            let mut trigger_kind_u32 = 0u32;
            let mut trigger_pid_u32 = 0u32;
            let mut trigger_ts = 0u64;

            let mut child_status: Option<ExitStatus> = None;
            let mut capture_start: Option<Instant> = None;
            let mut last_tree_scan = Instant::now() - Duration::from_secs(1);
            let mut last_snapshot_at = Instant::now();
            let mut last_status_at = Instant::now();

            loop {
                // 1. Dynamically discover the full descendant process tree (torchrun / vLLM / mp.spawn)
                let scan_interval = if t0.elapsed() < Duration::from_secs(3) { Duration::from_millis(25) } else { Duration::from_millis(100) };
                if last_tree_scan.elapsed() >= scan_interval {
                    last_tree_scan = Instant::now();
                    let tree = descendant_pids(child_pid);
                    let mut newly_found = false;
                    for p in tree {
                        if discovered_pids.insert(p) {
                            newly_found = true;
                        }
                    }
                    if newly_found {
                        let mut guard = shared_py_pids.lock().unwrap();
                        for &p in &discovered_pids {
                            guard.insert(p);
                        }
                    }
                }

                // 2. Register any newly created agent sockets across the process tree
                let cur_pids: Vec<u32> = discovered_pids.iter().copied().collect();
                for &p in &cur_pids {
                    if !agent_pids.contains(&p) && agent_socket_path(p).exists() {
                        agent_pids.insert(p);
                        if delay_ms == 0 {
                            armed_pids.insert(p);
                            if capture_start.is_none() {
                                capture_start = Some(Instant::now());
                            }
                        }
                    }
                }

                // 3. If delay_ms > 0, arm agents once delay has elapsed
                if delay_ms > 0 && t0.elapsed() >= Duration::from_millis(delay_ms) {
                    if capture_start.is_none() {
                        capture_start = Some(Instant::now());
                    }
                    let candidates: Vec<u32> = agent_pids.iter().copied().collect();
                    for p in candidates {
                        if armed_pids.contains(&p) || arm_failed_pids.contains_key(&p) {
                            continue;
                        }
                        if !pid_alive(p) || !agent_socket_path(p).exists() {
                            continue;
                        }
                        match send_request(p, &base_arm_req) {
                            Ok(b) if b.resp.status == 0 => {
                                armed_pids.insert(p);
                            }
                            Ok(b) => {
                                let msg = response_message(&b.resp);
                                run_warnings.push(format!(
                                    "PID_ARM_FAILED: PID {} ARM failed: {}",
                                    p, msg
                                ));
                                arm_failed_pids.insert(p, msg);
                            }
                            Err(e) => {
                                let msg = e.to_string();
                                run_warnings.push(format!(
                                    "PID_ARM_FAILED: PID {} ARM error: {}",
                                    p, msg
                                ));
                                arm_failed_pids.insert(p, msg);
                            }
                        }
                    }
                }

                // 4. Check cross-process SHM trigger
                if let Some(ref sc) = shm_coord {
                    let (epoch, tpid, tkind, tts) = sc.trigger_info();
                    if epoch > 0 && !trigger_fired {
                        trigger_fired = true;
                        trigger_pid_u32 = tpid;
                        trigger_kind_u32 = tkind;
                        trigger_ts = tts;
                        sleep_post_trigger_window(post_ms);
                        break;
                    }
                }

                // 5. Poll armed agents (CMD_STATUS in trigger mode, CMD_SNAPSHOT in exact/whole-graph)
                let live_armed: Vec<u32> = armed_pids.iter().copied().collect();
                if parsed_mode == MODE_TRIGGER_RING {
                    if last_status_at.elapsed() >= Duration::from_millis(45) {
                        last_status_at = Instant::now();
                        let st_req = CprofControlRequest {
                            command: CMD_STATUS,
                            ..Default::default()
                        };
                        for p in live_armed {
                            if !pid_alive(p) || !agent_socket_path(p).exists() {
                                continue;
                            }
                            if let Ok(batch) = send_request(p, &st_req) {
                                if batch.resp.trigger_fired != 0 && !trigger_fired {
                                    trigger_fired = true;
                                    trigger_kind_u32 = batch.resp.trigger_kind;
                                    trigger_pid_u32 = batch.resp.trigger_pid;
                                    trigger_ts = batch.resp.trigger_ts_ns;
                                    sleep_post_trigger_window(post_ms);
                                    break;
                                }
                            }
                        }
                        if trigger_fired {
                            break;
                        }
                    }
                } else if last_snapshot_at.elapsed() >= Duration::from_millis(200) {
                    last_snapshot_at = Instant::now();
                    for p in live_armed {
                        if !pid_alive(p) || !agent_socket_path(p).exists() {
                            continue;
                        }
                        let sreq = CprofControlRequest {
                            command: CMD_SNAPSHOT,
                            last_event_seq: *last_seq.get(&p).unwrap_or(&0),
                            last_string_id: *last_str.get(&p).unwrap_or(&0),
                            last_graph_node_idx: *last_gn.get(&p).unwrap_or(&0),
                            ..Default::default()
                        };
                        if let Ok(batch) = send_request(p, &sreq) {
                            let prev_d = dropped_by_pid.entry(p).or_insert(0);
                            *prev_d = (*prev_d).max(batch.resp.dropped_events);
                            if let Some(mx) = batch.strings.iter().map(|(id, _)| *id).max() {
                                last_str.insert(p, mx);
                            }
                            let gn_add = batch.graph_nodes.len() as u32;
                            *last_gn.entry(p).or_insert(0) += gn_add;
                            if let Some(mx) = batch.events.iter().map(|e| e.seq).max() {
                                last_seq.insert(p, mx);
                            }
                            merge_strings(&mut all_strings, p, batch.strings);
                            all_graph_nodes.extend(batch.graph_nodes);
                            all_events.extend(batch.events);
                        }
                    }
                }

                // 6. Check bounded duration
                if duration_ms > 0 {
                    let elapsed = capture_start.unwrap_or(t0).elapsed();
                    if elapsed >= Duration::from_millis(duration_ms) {
                        break;
                    }
                }

                // 7. Check child exit
                if let Ok(Some(st)) = child.try_wait() {
                    child_status = Some(st);
                    break;
                }

                std::thread::sleep(Duration::from_millis(20));
            }

            // Final process-tree scan + STOP for any still-alive agents
            for p in descendant_pids(child_pid) {
                discovered_pids.insert(p);
                if delay_ms == 0 && agent_socket_path(p).exists() {
                    agent_pids.insert(p);
                    armed_pids.insert(p);
                }
            }
            for &p in &armed_pids {
                if !pid_alive(p) || !agent_socket_path(p).exists() {
                    continue;
                }
                let stop_req = CprofControlRequest {
                    command: CMD_STOP,
                    last_event_seq: *last_seq.get(&p).unwrap_or(&0),
                    last_string_id: *last_str.get(&p).unwrap_or(&0),
                    last_graph_node_idx: *last_gn.get(&p).unwrap_or(&0),
                    ..Default::default()
                };
                if let Ok(fb) = send_request(p, &stop_req) {
                    stopped_pids.insert(p);
                    let prev_d = dropped_by_pid.entry(p).or_insert(0);
                    *prev_d = (*prev_d).max(fb.resp.dropped_events);
                    if fb.resp.trigger_fired != 0 && !trigger_fired {
                        trigger_fired = true;
                        trigger_kind_u32 = fb.resp.trigger_kind;
                        trigger_pid_u32 = fb.resp.trigger_pid;
                        trigger_ts = fb.resp.trigger_ts_ns;
                    }
                    merge_strings(&mut all_strings, p, fb.strings);
                    all_graph_nodes.extend(fb.graph_nodes);
                    all_events.extend(fb.events);
                }
            }

            let final_st = match child_status {
                Some(st) => st,
                None => child.wait()?,
            };
            let exit_code = exit_status_code(final_st);

            stop_flag.store(true, Ordering::Release);
            let _ = py_thread.join();
            let _ = nv_thread.join();

            // Merge all worker/child exit dumps written via CPROF_EXIT_DUMP_DIR on normal exit
            if let Ok(entries) = std::fs::read_dir(&exit_dump_dir) {
                let mut dump_paths: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.file_name()
                            .and_then(|s| s.to_str())
                            .map(|s| s.ends_with(".cprof.bin"))
                            .unwrap_or(false)
                    })
                    .collect();
                dump_paths.sort();
                for path in dump_paths {
                    match read_snapshot_file(&path) {
                        Ok(batch) => {
                            let p = batch.resp.pid;
                            discovered_pids.insert(p);
                            agent_pids.insert(p);
                            exit_dump_pids.insert(p);
                            let prev_d = dropped_by_pid.entry(p).or_insert(0);
                            *prev_d = (*prev_d).max(batch.resp.dropped_events);
                            if batch.resp.trigger_fired != 0 && !trigger_fired {
                                trigger_fired = true;
                                trigger_kind_u32 = batch.resp.trigger_kind;
                                trigger_pid_u32 = batch.resp.trigger_pid;
                                trigger_ts = batch.resp.trigger_ts_ns;
                            }
                            merge_strings(&mut all_strings, p, batch.strings);
                            all_graph_nodes.extend(batch.graph_nodes);
                            all_events.extend(batch.events);
                        }
                        Err(e) => {
                            run_warnings.push(format!(
                                "EXIT_DUMP_READ_FAILED: failed reading {}: {}",
                                path.display(),
                                e
                            ));
                        }
                    }
                }
            }
            let _ = std::fs::remove_dir_all(&exit_dump_dir);

            dedup_events(&mut all_events);
            dedup_graph_nodes(&mut all_graph_nodes);

            let pv = py_buf.lock().unwrap().clone();
            let av = async_buf.lock().unwrap().clone();
            let hv = health_buf.lock().unwrap().clone();
            let lp = *py_lost.lock().unwrap();
            let dropped_total: u64 = dropped_by_pid.values().sum();

            let mut gpu_events_by_pid: HashMap<u32, u64> = HashMap::new();
            for e in &all_events {
                *gpu_events_by_pid.entry(e.pid).or_insert(0) += 1;
                discovered_pids.insert(e.pid);
            }
            let mut py_samples_by_pid: HashMap<u32, u64> = HashMap::new();
            for s in &pv {
                *py_samples_by_pid.entry(s.pid).or_insert(0) += 1;
                discovered_pids.insert(s.pid);
            }

            // Order PIDs with root child_pid first, followed by sorted descendants
            let mut ordered_pids: Vec<u32> = Vec::with_capacity(discovered_pids.len());
            if discovered_pids.contains(&child_pid) {
                ordered_pids.push(child_pid);
            }
            for &p in &discovered_pids {
                if p != child_pid {
                    ordered_pids.push(p);
                }
            }

            let mut run_degraded = !arm_failed_pids.is_empty();
            let mut pid_statuses = Vec::with_capacity(ordered_pids.len());
            for &p in &ordered_pids {
                let ev_cnt = *gpu_events_by_pid.get(&p).unwrap_or(&0);
                let py_cnt = *py_samples_by_pid.get(&p).unwrap_or(&0);
                let (state, note) = if let Some(err) = arm_failed_pids.get(&p) {
                    ("arm_failed".to_string(), Some(err.clone()))
                } else if ev_cnt > 0 {
                    ("captured".to_string(), None)
                } else if agent_pids.contains(&p) {
                    if !stopped_pids.contains(&p) && !exit_dump_pids.contains(&p) {
                        run_warnings.push(format!(
                            "PID_EXITED_WITHOUT_FLUSH: PID {} exited before STOP and wrote no exit dump",
                            p
                        ));
                        run_degraded = true;
                        (
                            "exited_early".to_string(),
                            Some("exited before STOP and wrote no exit dump".to_string()),
                        )
                    } else if p == child_pid && !all_events.is_empty() {
                        (
                            "no_events".to_string(),
                            Some("launcher initialized CUDA driver without running kernels; GPU work ran in descendant workers".to_string()),
                        )
                    } else {
                        run_warnings.push(format!(
                            "PID_ZERO_GPU_EVENTS: PID {} initialized CUDA agent but produced 0 GPU events",
                            p
                        ));
                        run_degraded = true;
                        (
                            "no_events".to_string(),
                            Some("armed agent produced 0 GPU events".to_string()),
                        )
                    }
                } else if py_cnt > 0 {
                    (
                        "python_only".to_string(),
                        Some(if p == child_pid && !agent_pids.is_empty() {
                            "launcher process (CUDA ran in descendant workers)".to_string()
                        } else {
                            "Python process without CUDA agent".to_string()
                        }),
                    )
                } else {
                    (
                        "no_agent_socket".to_string(),
                        Some(if !agent_pids.is_empty() {
                            "non-CUDA launcher/helper process".to_string()
                        } else {
                            "process never initialized CUDA agent".to_string()
                        }),
                    )
                };

                pid_statuses.push(PidCaptureStatus {
                    pid: p,
                    state,
                    gpu_events: ev_cnt,
                    python_samples: py_cnt,
                    note,
                });
            }

            let mut store = TraceStore::create(&out)?;
            store.set_meta("schema_version", SCHEMA_VERSION)?;
            store.set_meta("mode", mode_name(parsed_mode))?;
            store.set_meta("dropped_events", &dropped_total.to_string())?;
            store.set_meta("lost_python_samples", &lp.to_string())?;
            store.set_meta("child_exit_code", &exit_code.to_string())?;

            let mut unique_strings = 0u64;
            let mut max_sym_len = 0usize;
            for (p, smap) in &all_strings {
                let mut pairs: Vec<(u32, String)> =
                    smap.iter().map(|(id, s)| (*id, s.clone())).collect();
                pairs.sort_by_key(|(id, _)| *id);
                unique_strings += pairs.len() as u64;
                for (_, s) in &pairs {
                    max_sym_len = max_sym_len.max(s.len());
                }
                store.insert_strings(*p, &pairs)?;
            }
            store.insert_events(&all_events)?;
            store.insert_graph_nodes(&all_graph_nodes)?;
            store.insert_python_samples(&pv)?;
            store.insert_async_samples(&av)?;

            let triton_pairs = collect_triton_pairs(&all_events, &all_strings);
            let triton_res: Vec<TritonSourceInfo> = resolve_triton_variants(
                &triton_pairs,
                &default_triton_cache_dirs(),
                &default_inductor_cache_dirs(),
            )
            .into_values()
            .collect();
            store.insert_triton_sources(&triton_res)?;
            store.insert_gpu_health(&hv)?;

            if parsed_mode == MODE_TRIGGER_RING {
                store.insert_trigger(&StoredTrigger {
                    fired: trigger_fired,
                    kind: trigger_kind_name(trigger_kind_u32).to_string(),
                    trigger_pid: trigger_pid_u32,
                    trigger_ts_ns: trigger_ts,
                    pre_ns: (pre_ms * 1e6) as u64,
                    post_ns: (post_ms * 1e6) as u64,
                })?;
            }

            let sync_with_stack = all_events
                .iter()
                .filter(|e| e.kind == EVENT_SYNC && e.stack_id != 0)
                .count() as u64;

            let mut py_degraded = false;
            if exit_code != 0 {
                run_warnings.push(format!(
                    "TARGET_EXITED_NONZERO: child exited with code {}",
                    exit_code
                ));
            }
            if python_sample {
                store.set_meta("python_sample_requested", "1")?;
                let py_errno = *py_last_errno.lock().unwrap();
                if let Some(msg) = format_python_sample_error(py_errno, pv.len(), lp) {
                    store.set_meta("python_sample_error", &msg)?;
                    run_warnings.push(msg);
                    py_degraded = true;
                }
            }
            if all_events.is_empty() && pv.is_empty() {
                run_warnings.push(
                    "NO_EVENTS_CAPTURED: 0 GPU events and 0 Python samples captured".to_string(),
                );
            }

            let run_verdict = if exit_code != 0 {
                QualityVerdict::Invalid
            } else if dropped_total > 0
                || py_degraded
                || run_degraded
                || (all_events.is_empty() && pv.is_empty())
            {
                QualityVerdict::Degraded
            } else {
                QualityVerdict::Clean
            };
            persist_quality_meta(&store, &run_verdict, &run_warnings)?;

            let summary = CaptureSummary {
                schema_version: SCHEMA_VERSION.to_string(),
                status: if exit_code == 0 {
                    "completed".to_string()
                } else {
                    "target_failed".to_string()
                },
                child_exit_code: Some(exit_code),
                trace_path: out.display().to_string(),
                mode: mode_name(parsed_mode).to_string(),
                pids: ordered_pids,
                pid_statuses,
                duration_ms: round2(t0.elapsed().as_secs_f64() * 1000.0),
                total_events: all_events.len() as u64,
                unique_strings,
                max_symbol_len: max_sym_len,
                truncated_symbols: 0,
                graph_capture_nodes: all_graph_nodes.len() as u64,
                sync_events_with_stack: sync_with_stack,
                python_samples: pv.len() as u64,
                async_task_samples: av.len() as u64,
                triton_kernels_resolved: triton_res.len() as u64,
                trigger_fired,
                trigger_kind: if trigger_fired {
                    Some(trigger_kind_name(trigger_kind_u32).to_string())
                } else {
                    None
                },
                trigger_pid: if trigger_fired {
                    Some(trigger_pid_u32)
                } else {
                    None
                },
                quality: QualityReport {
                    verdict: run_verdict,
                    dropped_events: dropped_total,
                    lost_python_samples: lp,
                    clock_inverted_pairs: 0,
                    warnings: run_warnings,
                },
            };

            println!("{}", serde_json::to_string_pretty(&summary)?);
            if exit_code != 0 {
                std::process::exit(exit_code);
            }
        }
        Commands::Attach {
            mut pid,
            pid_tree,
            out,
            mode,
            duration_ms,
            capacity,
            trigger_idle_ms,
            trigger_sync_ms,
            pre_ms,
            post_ms,
            python_sample,
            sample_hz,
        } => {
            let from_pid_tree = pid_tree.is_some() && pid.is_empty();
            if let Some(root) = pid_tree {
                let disc = discover_processes(Some(root));
                for p in disc.processes {
                    if !pid.contains(&p.pid) {
                        pid.push(p.pid);
                    }
                }
            }
            if pid.is_empty() {
                bail!("provide --pid <PID>[,<PID2>] or --pid-tree <ROOT>");
            }
            let parsed_mode = parse_mode(&mode, trigger_idle_ms, trigger_sync_ms);
            let summary = run_coordinated_capture(AttachParams {
                pids: pid,
                from_pid_tree,
                out,
                mode: parsed_mode,
                duration_ms,
                capacity,
                trigger_idle_ms,
                trigger_sync_ms,
                pre_ms,
                post_ms,
                python_sample,
                sample_hz,
                wait_for_exit_pid: None,
            })?;
            println!("{}", serde_json::to_string_pretty(&summary)?);
        }
        Commands::Inspect {
            trace,
            level,
            budget_tokens,
            gap,
            graph,
            syncs,
            triton,
            async_tasks,
            comm_regex,
        } => {
            let opts = InspectOptions {
                level,
                budget_tokens,
                comm_regex,
                gap_rank: gap,
                graph_id: graph,
                only_syncs: syncs,
                only_triton: triton,
                only_async: async_tasks,
            };
            let report = inspect_trace(&trace.display().to_string(), &opts)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Timeline(options) => options.render(timeline::Format::Html)?,
        Commands::Export { options, format } => options.render(format)?,
        Commands::Diff {
            before,
            after,
            comm_regex,
        } => {
            let report = diff_traces(
                &before.display().to_string(),
                &after.display().to_string(),
                comm_regex.as_deref(),
            )?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Query { trace, sql, limit } => {
            let store = TraceStore::open_readonly(&trace)?;
            let report = store.query_sql(&trace.display().to_string(), &sql, limit)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
        Commands::Mcp => {
            mcp::serve_stdio()?;
        }
        Commands::GenSchemas { out_dir } => {
            generate_schemas(&out_dir)?;
            println!(
                "{}",
                serde_json::json!({ "status": "ok", "schemas_dir": out_dir.display().to_string() })
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dedup_graph_nodes_prefers_backfilled_graph_id() {
        let mut nodes = vec![
            StoredGraphNode {
                pid: 42,
                capture_id: 1,
                graph_exec_ptr: 0,
                graph_id: 0,
                node_index: 0,
                name_id: 10,
                stack_id: 20,
                grid: [1, 1, 1],
                block: [128, 1, 1],
                stream_id: 7,
            },
            StoredGraphNode {
                pid: 42,
                capture_id: 1,
                graph_exec_ptr: 0xdeadbeef,
                graph_id: 2,
                node_index: 0,
                name_id: 10,
                stack_id: 20,
                grid: [1, 1, 1],
                block: [128, 1, 1],
                stream_id: 7,
            },
        ];
        dedup_graph_nodes(&mut nodes);
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0].graph_id, 2);
        assert_eq!(nodes[0].graph_exec_ptr, 0xdeadbeef);
    }
}
