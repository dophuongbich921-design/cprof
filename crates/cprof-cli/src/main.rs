mod mcp;

use anyhow::{bail, Context, Result};
use clap::{Parser, Subcommand};
use cprof_collector::cupti_client::*;
use cprof_collector::nvml::Nvml;
use cprof_collector::procfs::{discover_processes, find_cupti_agent_so, monotonic_ns, run_doctor};
use cprof_collector::python_sampler::ExternalPythonSampler;
use cprof_core::inspect::{inspect_trace, round2, InspectOptions, DEFAULT_COMM_REGEX};
use cprof_core::shm::ShmTriggerCoordinator;
use cprof_core::triton::{default_inductor_cache_dirs, default_triton_cache_dirs, resolve_triton_variants};
use cprof_diff::diff_traces;
use cprof_protocol::*;
use cprof_store::*;
use std::collections::HashMap;
use std::path::PathBuf;
use std::os::unix::io::FromRawFd;
use std::os::unix::process::ExitStatusExt;
use std::process::{Child, Command, ExitStatus, Stdio};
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

        /// Also run external non-pausing CPython stack/GIL sampler on the child process
        #[arg(long)]
        python_sample: bool,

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

        /// Capture duration in ms (or timeout in trigger mode)
        #[arg(long, default_value_t = 2000)]
        duration_ms: u64,

        /// Ring capacity per process
        #[arg(long, default_value_t = 262_144)]
        capacity: u64,

        /// Trigger Ring 2.0: fire on GPU idle gap >= N ms (broadcasts across all attached PIDs via SHM!)
        #[arg(long)]
        trigger_idle_ms: Option<f64>,

        /// Trigger Ring 2.0: fire on implicit CUDA sync stall >= N ms
        #[arg(long)]
        trigger_sync_ms: Option<f64>,

        /// Pre-trigger window (ms)
        #[arg(long, default_value_t = 50.0)]
        pre_ms: f64,

        /// Post-trigger window (ms)
        #[arg(long, default_value_t = 50.0)]
        post_ms: f64,

        /// Also run external non-pausing CPython stack/GIL sampler
        #[arg(long)]
        python_sample: bool,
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
    let mut seen = std::collections::HashSet::with_capacity(events.len());
    events.retain(|e| seen.insert((e.pid, e.seq)));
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
    out: PathBuf,
    mode: u32,
    duration_ms: u64,
    capacity: u64,
    trigger_idle_ms: Option<f64>,
    trigger_sync_ms: Option<f64>,
    pre_ms: f64,
    post_ms: f64,
    python_sample: bool,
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

fn wait_for_agent_socket_child(child: &mut Child, timeout_ms: u64) -> (bool, Option<ExitStatus>) {
    let pid = child.id();
    let sock = agent_socket_path(pid);
    let start = Instant::now();
    while start.elapsed().as_millis() < timeout_ms as u128 {
        if sock.exists() {
            return (true, None);
        }
        if let Ok(Some(status)) = child.try_wait() {
            return (sock.exists(), Some(status));
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    (sock.exists(), child.try_wait().ok().flatten())
}

fn collect_triton_pairs(
    events: &[StoredEvent],
    strings_by_pid: &HashMap<u32, HashMap<u32, String>>,
) -> Vec<(String, u32)> {
    let mut pairs = Vec::new();
    let mut seen = std::collections::HashSet::new();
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
        Some("PYTHON_SAMPLE_EMPTY: --python-sample requested but 0 Python samples were collected".to_string())
    } else {
        None
    }
}

fn pid_alive(pid: u32) -> bool {
    std::path::Path::new(&format!("/proc/{}", pid)).exists()
}


fn run_coordinated_capture(params: AttachParams) -> Result<CaptureSummary> {
    let t0 = Instant::now();
    let shm_name = format!("/cprof_shm_{}_{}", std::process::id(), monotonic_ns() % 1_000_000);
    let shm_coord = if params.mode == MODE_TRIGGER_RING {
        Some(ShmTriggerCoordinator::create(
            &shm_name,
            (params.pre_ms * 1e6) as u64,
            (params.post_ms * 1e6) as u64,
        )?)
    } else {
        None
    };

    // Identify which PIDs have a live CUPTI agent socket
    let mut gpu_pids = Vec::new();
    let mut warnings = Vec::new();
    for &p in &params.pids {
        if agent_socket_path(p).exists() {
            gpu_pids.push(p);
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
    for &p in &gpu_pids {
        match send_request(p, &base_req) {
            Ok(b) if b.resp.status == 0 => armed_pids.push(p),
            Ok(b) => warnings.push(format!("PID {} ARM failed: {}", p, response_message(&b.resp))),
            Err(e) => warnings.push(format!("PID {} ARM error: {}", p, e)),
        }
    }

    // Spawn background host samplers (external CPython 3.12 + NVML health)
    let stop_flag = Arc::new(AtomicBool::new(false));
    let py_samples_buf: Arc<Mutex<Vec<StoredPythonSample>>> = Arc::new(Mutex::new(Vec::new()));
    let async_samples_buf: Arc<Mutex<Vec<StoredAsyncSample>>> = Arc::new(Mutex::new(Vec::new()));
    let py_lost_count = Arc::new(Mutex::new(0u64));
    let py_last_errno = Arc::new(Mutex::new(0i32));
    let gpu_health_buf: Arc<Mutex<Vec<StoredGpuHealth>>> = Arc::new(Mutex::new(Vec::new()));

    let stop_py = stop_flag.clone();
    let py_pids = params.pids.clone();
    let py_out = py_samples_buf.clone();
    let async_out = async_samples_buf.clone();
    let py_lost = py_lost_count.clone();
    let py_err_ref = py_last_errno.clone();
    let do_py = params.python_sample;
    let py_thread = std::thread::spawn(move || {
        if !do_py {
            return;
        }
        let samplers: Vec<ExternalPythonSampler> = py_pids
            .iter()
            .filter_map(|&p| ExternalPythonSampler::attach(p))
            .collect();
        if samplers.is_empty() {
            return;
        }
        while !stop_py.load(Ordering::Acquire) {
            for s in &samplers {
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
            std::thread::sleep(Duration::from_millis(2));
        }
    });

    let stop_nvml = stop_flag.clone();
    let health_out = gpu_health_buf.clone();
    let nvml_thread = std::thread::spawn(move || {
        let Some(nvml) = Nvml::open() else {
            return;
        };
        while !stop_nvml.load(Ordering::Acquire) {
            let mut h = nvml.sample_health(monotonic_ns());
            if !h.is_empty() {
                health_out.lock().unwrap().append(&mut h);
            }
            std::thread::sleep(Duration::from_millis(100));
        }
    });

    // State per PID for incremental snapshotting
    let mut last_seq: HashMap<u32, u64> = HashMap::new();
    let mut last_str: HashMap<u32, u32> = HashMap::new();
    let mut last_gn: HashMap<u32, u32> = HashMap::new();

    let mut all_strings: HashMap<u32, Vec<(u32, String)>> = HashMap::new();
    let mut all_graph_nodes: Vec<StoredGraphNode> = Vec::new();
    let mut all_events: Vec<StoredEvent> = Vec::new();
    let mut dropped_total = 0u64;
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
                // Wait post_ms + small buffer so all peers capture post-trigger context
                std::thread::sleep(Duration::from_millis((params.post_ms as u64) + 35));
                break;
            }
        }

        // Periodic lightweight snapshot for exact mode (keeps buffer fresh on long captures)
        if params.mode == MODE_EXACT && poll_start.elapsed().as_millis() % 250 < 25 {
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
                    if let Some(mx) = batch.strings.iter().map(|(id, _)| *id).max() {
                        last_str.insert(p, mx);
                    }
                    let gn_add = batch.graph_nodes.len() as u32;
                    *last_gn.entry(p).or_insert(0) += gn_add;
                    if let Some(mx) = batch.events.iter().map(|e| e.seq).max() {
                        last_seq.insert(p, mx);
                    }
                    all_strings.entry(p).or_default().extend(batch.strings);
                    all_graph_nodes.extend(batch.graph_nodes);
                    all_events.extend(batch.events);
                }
            }
        }

        std::thread::sleep(Duration::from_millis(15));
    }

    // STOP all armed agents (leaves them dormant for zero-overhead live re-attach!)
    for &p in &armed_pids {
        if !pid_alive(p) {
            continue;
        }
        let stop_req = CprofControlRequest {
            command: CMD_STOP,
            last_event_seq: *last_seq.get(&p).unwrap_or(&0),
            last_string_id: *last_str.get(&p).unwrap_or(&0),
            last_graph_node_idx: *last_gn.get(&p).unwrap_or(&0),
            ..Default::default()
        };
        if let Ok(batch) = send_request(p, &stop_req) {
            dropped_total += batch.resp.dropped_events;
            if batch.resp.trigger_fired != 0 && !trigger_fired {
                trigger_fired = true;
                trigger_kind_u32 = batch.resp.trigger_kind;
                trigger_pid_u32 = batch.resp.trigger_pid;
                trigger_ts = batch.resp.trigger_ts_ns;
            }
            all_strings.entry(p).or_default().extend(batch.strings);
            all_graph_nodes.extend(batch.graph_nodes);
            all_events.extend(batch.events);
        }
    }

    stop_flag.store(true, Ordering::Release);
    let _ = py_thread.join();
    let _ = nvml_thread.join();

    // Persist everything into unified SQLite .cprof.db
    let mut store = TraceStore::create(&params.out)?;
    store.set_meta("schema_version", SCHEMA_VERSION)?;
    store.set_meta("mode", mode_name(params.mode))?;
    store.set_meta("dropped_events", &dropped_total.to_string())?;
    let lost_py = *py_lost_count.lock().unwrap();
    store.set_meta("lost_python_samples", &lost_py.to_string())?;

    let mut unique_strings = 0u64;
    let mut max_sym_len = 0usize;
    for (p, strs) in &all_strings {
        unique_strings += strs.len() as u64;
        for (_, s) in strs {
            max_sym_len = max_sym_len.max(s.len());
        }
        store.insert_strings(*p, strs)?;
    }

    dedup_events(&mut all_events);
    store.insert_events(&all_events)?;
    store.insert_graph_nodes(&all_graph_nodes)?;

    let py_vec = py_samples_buf.lock().unwrap().clone();
    store.insert_python_samples(&py_vec)?;
    let async_vec = async_samples_buf.lock().unwrap().clone();
    store.insert_async_samples(&async_vec)?;
    let mut str_lookup: HashMap<u32, HashMap<u32, String>> = HashMap::new();
    for (p, strs) in &all_strings {
        let m = str_lookup.entry(*p).or_default();
        for (id, text) in strs {
            m.insert(*id, text.clone());
        }
    }
    let triton_pairs = collect_triton_pairs(&all_events, &str_lookup);
    let triton_resolved: Vec<TritonSourceInfo> = resolve_triton_variants(
        &triton_pairs,
        &default_triton_cache_dirs(),
        &default_inductor_cache_dirs(),
    )
    .into_values()
    .collect();
    store.insert_triton_sources(&triton_resolved)?;

    let health_vec = gpu_health_buf.lock().unwrap().clone();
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
        warnings.push("NO_EVENTS_CAPTURED: 0 GPU events and 0 Python samples captured".to_string());
    }

    let verdict = if dropped_total > 0 || py_degraded || (all_events.is_empty() && py_vec.is_empty()) {
        QualityVerdict::Degraded
    } else {
        QualityVerdict::Clean
    };

    Ok(CaptureSummary {
        schema_version: SCHEMA_VERSION.to_string(),
        status: "completed".to_string(),
        child_exit_code: None,
        trace_path: params.out.display().to_string(),
        mode: mode_name(params.mode).to_string(),
        pids: params.pids,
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
        trigger_pid: if trigger_fired { Some(trigger_pid_u32) } else { None },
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
            command,
        } => {
            let agent_so = find_cupti_agent_so().context(
                "libcprof_cupti_cuda12.so not found; build it with `cmake -S . -B build && cmake --build build`",
            )?;
            let mut cmd = Command::new(&command[0]);
            if command.len() > 1 {
                cmd.args(&command[1..]);
            }
            // Inject ONLY into the spawned child process — NEVER mutate system env!
            cmd.env("CUDA_INJECTION64_PATH", &agent_so);

            if dormant {
                let mut child = cmd.spawn().context("failed to spawn child command")?;
                let status = child.wait()?;
                if !status.success() {
                    std::process::exit(status.code().unwrap_or(1));
                }
                return Ok(());
            }

            let parsed_mode = parse_mode(&mode, trigger_idle_ms, trigger_sync_ms);

            // Auto-arm on CUDA init if delay_ms == 0 so we don't miss early kernels!
            let shm_name = format!("/cprof_run_{}_{}", std::process::id(), monotonic_ns() % 1_000_000);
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

            // Wait for CUDA init to open the agent socket, aborting immediately if child exits early!
            let (sock_ready, mut early_status) = wait_for_agent_socket_child(&mut child, 15_000);
            if early_status.is_none() && delay_ms > 0 {
                std::thread::sleep(Duration::from_millis(delay_ms));
                early_status = child.try_wait().ok().flatten();
            }

            let (summary, final_exit_code) = if delay_ms > 0 && sock_ready && early_status.is_none() {
                drop(shm_coord);
                let mut s = run_coordinated_capture(AttachParams {
                    pids: vec![child_pid],
                    out: out.clone(),
                    mode: parsed_mode,
                    duration_ms,
                    capacity,
                    trigger_idle_ms,
                    trigger_sync_ms,
                    pre_ms,
                    post_ms,
                    python_sample,
                    wait_for_exit_pid: Some(child_pid),
                })?;
                let st = child.wait()?;
                let code = exit_status_code(st);
                s.child_exit_code = Some(code);
                if code != 0 {
                    s.status = "target_failed".to_string();
                    s.quality.verdict = QualityVerdict::Invalid;
                    s.quality.warnings.push(format!("TARGET_EXITED_NONZERO: child exited with code {}", code));
                }
                (s, code)
            } else {
                // Auto-armed mode: stream snapshots while child runs, then stop cleanly before/at exit
                let t0 = Instant::now();
                let stop_flag = Arc::new(AtomicBool::new(false));
                let py_buf: Arc<Mutex<Vec<StoredPythonSample>>> = Arc::new(Mutex::new(Vec::new()));
                let async_buf: Arc<Mutex<Vec<StoredAsyncSample>>> = Arc::new(Mutex::new(Vec::new()));
                let py_lost = Arc::new(Mutex::new(0u64));
                let py_errno2 = Arc::new(Mutex::new(0i32));
                let health_buf: Arc<Mutex<Vec<StoredGpuHealth>>> = Arc::new(Mutex::new(Vec::new()));

                let stop_py = stop_flag.clone();
                let py_out = py_buf.clone();
                let async_out = async_buf.clone();
                let py_l = py_lost.clone();
                let py_e2 = py_errno2.clone();
                let py_thread = std::thread::spawn(move || {
                    if !python_sample {
                        return;
                    }
                    let mut sampler = None;
                    while !stop_py.load(Ordering::Acquire) {
                        if sampler.is_none() {
                            sampler = ExternalPythonSampler::attach(child_pid);
                        }
                        if let Some(ref s) = sampler {
                            let (mut b, mut ab, l) = s.sample_once();
                            if !b.is_empty() {
                                py_out.lock().unwrap().append(&mut b);
                            }
                            if !ab.is_empty() {
                                async_out.lock().unwrap().append(&mut ab);
                            }
                            if l > 0 {
                                *py_l.lock().unwrap() += l;
                                let e = s.last_errno.get();
                                if e != 0 {
                                    *py_e2.lock().unwrap() = e;
                                }
                            }
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                });

                let stop_nv = stop_flag.clone();
                let h_out = health_buf.clone();
                let nv_thread = std::thread::spawn(move || {
                    let Some(nvml) = Nvml::open() else { return };
                    while !stop_nv.load(Ordering::Acquire) {
                        let mut h = nvml.sample_health(monotonic_ns());
                        if !h.is_empty() {
                            h_out.lock().unwrap().append(&mut h);
                        }
                        std::thread::sleep(Duration::from_millis(100));
                    }
                });

                let mut last_seq = 0u64;
                let mut last_str = 0u32;
                let mut last_gn = 0u32;
                let mut strings = Vec::new();
                let mut graph_nodes = Vec::new();
                let mut events = Vec::new();
                let mut dropped = 0u64;
                let mut trigger_fired = false;
                let mut trigger_kind_u32 = 0u32;
                let mut trigger_pid_u32 = 0u32;
                let mut trigger_ts = 0u64;

                let max_dur = if duration_ms > 0 {
                    Some(Duration::from_millis(duration_ms))
                } else {
                    None
                };

                let mut child_status = early_status;
                if child_status.is_none() {
                  loop {
                    if let Some(md) = max_dur {
                        if t0.elapsed() >= md {
                            break;
                        }
                    }
                    if sock_ready && agent_socket_path(child_pid).exists() {
                        let req = CprofControlRequest {
                            command: if parsed_mode == MODE_TRIGGER_RING { CMD_STATUS } else { CMD_SNAPSHOT },
                            last_event_seq: last_seq,
                            last_string_id: last_str,
                            last_graph_node_idx: last_gn,
                            ..Default::default()
                        };
                        if let Ok(batch) = send_request(child_pid, &req) {
                            dropped = batch.resp.dropped_events;
                            if batch.resp.trigger_fired != 0 && !trigger_fired {
                                trigger_fired = true;
                                trigger_kind_u32 = batch.resp.trigger_kind;
                                trigger_pid_u32 = batch.resp.trigger_pid;
                                trigger_ts = batch.resp.trigger_ts_ns;
                                std::thread::sleep(Duration::from_millis((post_ms as u64) + 35));
                                // Final STOP to collect frozen trigger window
                                let stop_req = CprofControlRequest {
                                    command: CMD_STOP,
                                    last_event_seq: last_seq,
                                    last_string_id: last_str,
                                    last_graph_node_idx: last_gn,
                                    ..Default::default()
                                };
                                if let Ok(fb) = send_request(child_pid, &stop_req) {
                                    dropped = fb.resp.dropped_events;
                                    strings.extend(fb.strings);
                                    graph_nodes.extend(fb.graph_nodes);
                                    events.extend(fb.events);
                                }
                                break;
                            }
                            if let Some(mx) = batch.strings.iter().map(|(id, _)| *id).max() {
                                last_str = mx;
                            }
                            last_gn += batch.graph_nodes.len() as u32;
                            if let Some(mx) = batch.events.iter().map(|e| e.seq).max() {
                                last_seq = mx;
                            }
                            strings.extend(batch.strings);
                            graph_nodes.extend(batch.graph_nodes);
                            events.extend(batch.events);
                        }
                    }
                    if let Ok(Some(st)) = child.try_wait() {
                        child_status = Some(st);
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(20));
                  }
                }

                // If child is still alive, send final STOP so we flush GPU buffers cleanly
                if child_status.is_none() && agent_socket_path(child_pid).exists() {
                    let stop_req = CprofControlRequest {
                        command: CMD_STOP,
                        last_event_seq: last_seq,
                        last_string_id: last_str,
                        last_graph_node_idx: last_gn,
                        ..Default::default()
                    };
                    if let Ok(fb) = send_request(child_pid, &stop_req) {
                        dropped = fb.resp.dropped_events;
                        if fb.resp.trigger_fired != 0 && !trigger_fired {
                            trigger_fired = true;
                            trigger_kind_u32 = fb.resp.trigger_kind;
                            trigger_pid_u32 = fb.resp.trigger_pid;
                            trigger_ts = fb.resp.trigger_ts_ns;
                        }
                        strings.extend(fb.strings);
                        graph_nodes.extend(fb.graph_nodes);
                        events.extend(fb.events);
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

                let mut store = TraceStore::create(&out)?;
                store.set_meta("schema_version", SCHEMA_VERSION)?;
                store.set_meta("mode", mode_name(parsed_mode))?;
                store.set_meta("dropped_events", &dropped.to_string())?;
                let lp = *py_lost.lock().unwrap();
                store.set_meta("lost_python_samples", &lp.to_string())?;
                let max_sym_len = strings.iter().map(|(_, s)| s.len()).max().unwrap_or(0);
                store.insert_strings(child_pid, &strings)?;
                dedup_events(&mut events);
                store.insert_events(&events)?;
                store.insert_graph_nodes(&graph_nodes)?;
                let pv = py_buf.lock().unwrap().clone();
                store.insert_python_samples(&pv)?;
                let av = async_buf.lock().unwrap().clone();
                store.insert_async_samples(&av)?;
                let mut str_map_by_pid: HashMap<u32, HashMap<u32, String>> = HashMap::new();
                let m = str_map_by_pid.entry(child_pid).or_default();
                for (id, text) in &strings {
                    m.insert(*id, text.clone());
                }
                let triton_pairs = collect_triton_pairs(&events, &str_map_by_pid);
                let triton_res: Vec<TritonSourceInfo> = resolve_triton_variants(
                    &triton_pairs,
                    &default_triton_cache_dirs(),
                    &default_inductor_cache_dirs(),
                )
                .into_values()
                .collect();
                store.insert_triton_sources(&triton_res)?;
                let hv = health_buf.lock().unwrap().clone();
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
                let sync_with_stack = events
                    .iter()
                    .filter(|e| e.kind == EVENT_SYNC && e.stack_id != 0)
                    .count() as u64;

                store.set_meta("child_exit_code", &exit_code.to_string())?;
                let mut run_warnings = Vec::new();
                let mut py_degraded = false;
                if exit_code != 0 {
                    run_warnings.push(format!("TARGET_EXITED_NONZERO: child exited with code {}", exit_code));
                }
                if python_sample {
                    store.set_meta("python_sample_requested", "1")?;
                    let pe = *py_errno2.lock().unwrap();
                    if let Some(msg) = format_python_sample_error(pe, pv.len(), lp) {
                        store.set_meta("python_sample_error", &msg)?;
                        run_warnings.push(msg);
                        py_degraded = true;
                    }
                }
                if events.is_empty() && pv.is_empty() {
                    run_warnings.push("NO_EVENTS_CAPTURED: 0 GPU events and 0 Python samples captured".to_string());
                }
                let run_verdict = if exit_code != 0 {
                    QualityVerdict::Invalid
                } else if dropped > 0 || py_degraded || (events.is_empty() && pv.is_empty()) {
                    QualityVerdict::Degraded
                } else {
                    QualityVerdict::Clean
                };

                let sum = CaptureSummary {
                    schema_version: SCHEMA_VERSION.to_string(),
                    status: if exit_code != 0 {
                        "target_failed".to_string()
                    } else {
                        "completed".to_string()
                    },
                    child_exit_code: Some(exit_code),
                    trace_path: out.display().to_string(),
                    mode: mode_name(parsed_mode).to_string(),
                    pids: vec![child_pid],
                    duration_ms: round2(t0.elapsed().as_secs_f64() * 1000.0),
                    total_events: events.len() as u64,
                    unique_strings: strings.len() as u64,
                    max_symbol_len: max_sym_len,
                    truncated_symbols: 0,
                    graph_capture_nodes: graph_nodes.len() as u64,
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
                    trigger_pid: if trigger_fired { Some(trigger_pid_u32) } else { None },
                    quality: QualityReport {
                        verdict: run_verdict,
                        dropped_events: dropped,
                        lost_python_samples: lp,
                        clock_inverted_pairs: 0,
                        warnings: run_warnings,
                    },
                };
                (sum, exit_code)
            };
            println!("{}", serde_json::to_string_pretty(&summary)?);
            if final_exit_code != 0 {
                std::process::exit(final_exit_code);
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
        } => {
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
                out,
                mode: parsed_mode,
                duration_ms,
                capacity,
                trigger_idle_ms,
                trigger_sync_ms,
                pre_ms,
                post_ms,
                python_sample,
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
