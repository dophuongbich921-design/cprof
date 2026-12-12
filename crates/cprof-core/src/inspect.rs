use anyhow::Result;
use cprof_protocol::*;
use crate::triton::{default_inductor_cache_dirs, default_triton_cache_dirs, is_potential_triton_kernel, resolve_triton_variants};
use cprof_store::*;
use regex::Regex;
use std::collections::{BTreeMap, HashMap};

pub const DEFAULT_COMM_REGEX: &str = r"(?i)(nccl|all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|pcie_ipc|nvshmem|deepep|msccl)";

pub struct InspectOptions {
    pub level: String,
    pub budget_tokens: usize,
    pub comm_regex: String,
    pub gap_rank: Option<usize>,
    pub graph_id: Option<u32>,
    pub only_syncs: bool,
    pub only_triton: bool,
    pub only_async: bool,
}

impl Default for InspectOptions {
    fn default() -> Self {
        Self {
            level: "l0".to_string(),
            budget_tokens: 1000,
            comm_regex: DEFAULT_COMM_REGEX.to_string(),
            gap_rank: None,
            graph_id: None,
            only_syncs: false,
            only_triton: false,
            only_async: false,
        }
    }
}

pub fn interval_union_ns(intervals: &[(u64, u64)]) -> u64 {
    if intervals.is_empty() {
        return 0;
    }
    let mut sorted = intervals.to_vec();
    sorted.sort_unstable();
    let mut union = 0u64;
    let (mut cur_s, mut cur_e) = sorted[0];
    for &(s, e) in &sorted[1..] {
        if s <= cur_e {
            cur_e = cur_e.max(e);
        } else {
            union += cur_e.saturating_sub(cur_s);
            cur_s = s;
            cur_e = e;
        }
    }
    union + cur_e.saturating_sub(cur_s)
}

pub fn percentile_f64(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() as f64)).ceil() as usize;
    let clamped = idx.saturating_sub(1).min(sorted.len() - 1);
    sorted[clamped]
}

pub fn classify_kernel(demangled: &str, comm_re: &Regex) -> &'static str {
    if comm_re.is_match(demangled) {
        "comm"
    } else if demangled.starts_with("triton_") {
        "triton"
    } else if demangled.contains("elementwise") || demangled.contains("pointwise") || demangled.contains("clamp") {
        "elementwise"
    } else if demangled.contains("gemm")
        || demangled.contains("cutlass")
        || demangled.contains("cublas")
        || demangled.contains("flash")
        || demangled.contains("conv")
        || demangled.contains("matmul")
    {
        "compute"
    } else {
        "other"
    }
}

/// Automatic Step/Iteration detection:
/// 1. If CUDA Graph replays exist (`EVENT_GRAPH_TRACE` or `cudaGraphLaunch`), use replay inter-arrival intervals.
/// 2. Otherwise detect the most regular repeating heavyweight kernel motif (`count >= 5`, low CV).
pub fn detect_steps(
    events: &[StoredEvent],
    strings: &HashMap<(u32, u32), (String, String)>,
) -> (StepSummary, Vec<f64>) {
    // Method 1: Per-PID CUDA Graph replays (NEVER pool timestamps across different PIDs!)
    let mut graph_by_pid: BTreeMap<u32, Vec<u64>> = BTreeMap::new();
    for e in events {
        if e.kind == EVENT_GRAPH_TRACE
            || (e.kind == EVENT_CUDA_API
                && strings
                    .get(&(e.pid, e.name_id))
                    .map(|(_, d)| d.contains("cudaGraphLaunch"))
                    .unwrap_or(false))
        {
            graph_by_pid.entry(e.pid).or_default().push(e.start_ns);
        }
    }
    let multi_pid = graph_by_pid.len() > 1;
    let mut best_graph: Option<(u32, Vec<f64>)> = None;
    for (pid, mut starts) in graph_by_pid {
        if starts.len() < 4 {
            continue;
        }
        starts.sort_unstable();
        let step_ms: Vec<f64> = starts
            .windows(2)
            .map(|w| (w[1].saturating_sub(w[0])) as f64 / 1e6)
            .filter(|&d| d > 0.01)
            .collect();
        if step_ms.len() >= 3 {
            let replace = best_graph
                .as_ref()
                .map(|(_, prev)| step_ms.len() > prev.len())
                .unwrap_or(true);
            if replace {
                best_graph = Some((pid, step_ms));
            }
        }
    }
    if let Some((pid, mut step_ms)) = best_graph {
        let method = if multi_pid {
            format!("cuda_graph_replay(pid={})", pid)
        } else {
            "cuda_graph_replay".to_string()
        };
        let summary = summarize_steps(&method, &mut step_ms);
        return (summary, step_ms);
    }

    // Method 2: Per-PID repeating kernel motif anchor
    let mut by_pid_kernel: HashMap<(u32, String), Vec<u64>> = HashMap::new();
    for e in events.iter().filter(|e| e.kind == EVENT_KERNEL) {
        let name = strings
            .get(&(e.pid, e.name_id))
            .map(|(_, d)| d.clone())
            .unwrap_or_else(|| "<unknown>".to_string());
        by_pid_kernel.entry((e.pid, name)).or_default().push(e.start_ns);
    }

    let mut best_label = String::new();
    let mut best_steps: Vec<f64> = Vec::new();
    let mut best_score = f64::MAX;

    for ((pid, name), mut starts) in by_pid_kernel {
        if starts.len() < 5 || starts.len() > 2000 {
            continue;
        }
        starts.sort_unstable();
        let diffs: Vec<f64> = starts
            .windows(2)
            .map(|w| (w[1].saturating_sub(w[0])) as f64 / 1e6)
            .filter(|&d| d >= 0.2)
            .collect();
        if diffs.len() < 4 {
            continue;
        }
        let mean = diffs.iter().sum::<f64>() / diffs.len() as f64;
        if mean <= 0.0 {
            continue;
        }
        let var = diffs.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / diffs.len() as f64;
        let cv = var.sqrt() / mean;
        if cv < 0.6 && cv < best_score {
            best_score = cv;
            best_label = format!("kernel_motif(pid={}):{}", pid, name.chars().take(48).collect::<String>());
            best_steps = diffs;
        }
    }

    if !best_steps.is_empty() {
        let mut s = best_steps.clone();
        let summary = summarize_steps(&best_label, &mut s);
        return (summary, best_steps);
    }

    (
        StepSummary {
            detected: false,
            method: "none".to_string(),
            step_count: 0,
            p50_ms: 0.0,
            p95_ms: 0.0,
            max_ms: 0.0,
            cv_pct: 0.0,
        },
        Vec::new(),
    )
}

fn summarize_steps(method: &str, vals: &mut [f64]) -> StepSummary {
    vals.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = vals.iter().sum::<f64>() / vals.len() as f64;
    let var = vals.iter().map(|d| (d - mean).powi(2)).sum::<f64>() / vals.len() as f64;
    let cv_pct = if mean > 0.0 { (var.sqrt() / mean) * 100.0 } else { 0.0 };
    StepSummary {
        detected: true,
        method: method.to_string(),
        step_count: vals.len(),
        p50_ms: round3(percentile_f64(vals, 50.0)),
        p95_ms: round3(percentile_f64(vals, 95.0)),
        max_ms: round3(*vals.last().unwrap_or(&0.0)),
        cv_pct: round2(cv_pct),
    }
}


fn compact_display_name(full: &str, max_len: usize) -> String {
    let trimmed = full
        .strip_prefix("void ")
        .unwrap_or(full)
        .replace("at::native::(anonymous namespace)::", "at::native::");
    if trimmed.len() <= max_len {
        trimmed
    } else {
        let mut cut: String = trimmed.chars().take(max_len.saturating_sub(3)).collect();
        cut.push_str("...");
        cut
    }
}

pub fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

pub fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

pub fn inspect_trace(trace_path: &str, opts: &InspectOptions) -> Result<InspectReport> {
    let store = TraceStore::open_readonly(trace_path)?;
    let strings = store.load_strings()?;
    let events = store.load_events()?;
    let graph_nodes = store.load_graph_nodes()?;
    let py_samples = store.load_python_samples()?;
    let async_samples = store.load_async_samples()?;
    let mut triton_map = store.load_triton_sources()?;
    let trigger = store.load_trigger()?;
    let comm_re = Regex::new(&opts.comm_regex).unwrap_or_else(|_| Regex::new(DEFAULT_COMM_REGEX).unwrap());

    let dropped_events = store
        .get_meta("dropped_events")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);
    let lost_py = store
        .get_meta("lost_python_samples")
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);

    let py_requested = store.get_meta("python_sample_requested").as_deref() == Some("1");
    let py_error = store.get_meta("python_sample_error");
    let child_exit_code = store
        .get_meta("child_exit_code")
        .and_then(|v| v.parse::<i32>().ok());
    let target_failed = child_exit_code.map(|c| c != 0).unwrap_or(false);
    let persisted_verdict = store.get_meta("capture_verdict");
    let persisted_warnings: Vec<String> = store
        .get_meta("capture_warnings_json")
        .and_then(|j| serde_json::from_str(&j).ok())
        .unwrap_or_default();

    let mut clock_inverted = 0u64;
    let mut warnings = Vec::new();
    for pw in persisted_warnings {
        if !warnings.contains(&pw) {
            warnings.push(pw);
        }
    }
    if target_failed {
        let msg = format!(
            "TARGET_EXITED_NONZERO: child exited with code {}",
            child_exit_code.unwrap_or(-1)
        );
        if !warnings.contains(&msg) {
            warnings.push(msg);
        }
    }
    if dropped_events > 0 {
        warnings.push(format!("DROPPED_EVENTS: {} GPU records dropped; increase --capacity", dropped_events));
    }
    if let Some(ref pe) = py_error {
        if !pe.is_empty() && !warnings.contains(pe) {
            warnings.push(pe.clone());
        }
    } else if py_requested && py_samples.is_empty() {
        warnings.push("PYTHON_SAMPLE_EMPTY: --python-sample requested but 0 samples collected".to_string());
    }
    if lost_py > 0 {
        warnings.push(format!("LOST_PYTHON_SAMPLES: {} external Python reads discarded", lost_py));
    }

    // Window bounds & GPU intervals
    let mut min_ts = u64::MAX;
    let mut max_ts = 0u64;
    let mut all_gpu_intervals: Vec<(u64, u64)> = Vec::new();
    let mut compute_intervals: Vec<(u64, u64)> = Vec::new();
    let mut comm_intervals: Vec<(u64, u64)> = Vec::new();
    let mut memcpy_intervals: Vec<(u64, u64)> = Vec::new();
    let mut by_dev_gpu: BTreeMap<(u32, u32), Vec<(u64, u64, String)>> = BTreeMap::new();

    struct KernelAgg {
        raw: String,
        category: String,
        durs_us: Vec<f64>,
        reg_sum: u64,
        shm_sum: u64,
        spill_count: u64,
        grid: [i32; 3],
        block: [i32; 3],
    }
    let mut kernel_map: HashMap<(String, u32), KernelAgg> = HashMap::new();

    struct SyncAgg {
        api_name: String,
        count: u64,
        total_ns: u64,
        max_ns: u64,
        pageable_count: u64,
        bytes_total: u64,
        stack: Option<String>,
    }
    let mut sync_map: HashMap<(String, Option<String>), SyncAgg> = HashMap::new();
    let mut sync_events_raw: Vec<(&StoredEvent, String, Option<String>)> = Vec::new();
    let mut total_sync_ns = 0u64;

    // Graph replay durations strictly isolated per (pid, graph_id)
    let mut graph_replays: BTreeMap<(u32, u32), Vec<f64>> = BTreeMap::new();
    // Group per-kernel graph replays by (pid, graph_id, correlation_id) -> (min_start, max_end)
    let mut graph_corr_bounds: HashMap<(u32, u32, u32), (u64, u64)> = HashMap::new();

    for ev in &events {
        if ev.start_ns == 0 && ev.end_ns == 0 {
            continue;
        }
        if ev.end_ns > 0 && ev.end_ns < ev.start_ns {
            clock_inverted += 1;
            continue;
        }
        let end = ev.end_ns.max(ev.start_ns);
        min_ts = min_ts.min(ev.start_ns);
        max_ts = max_ts.max(end);

        match ev.kind {
            EVENT_KERNEL => {
                let (raw, dem) = strings
                    .get(&(ev.pid, ev.name_id))
                    .cloned()
                    .unwrap_or_else(|| ("<unknown>".to_string(), "<unknown>".to_string()));
                let cat = classify_kernel(&dem, &comm_re);
                all_gpu_intervals.push((ev.start_ns, end));
                if cat == "comm" {
                    comm_intervals.push((ev.start_ns, end));
                } else {
                    compute_intervals.push((ev.start_ns, end));
                }
                by_dev_gpu
                    .entry((ev.pid, ev.device_id))
                    .or_default()
                    .push((ev.start_ns, end, dem.clone()));

                let dur_us = (end - ev.start_ns) as f64 / 1000.0;
                let block_threads = if is_potential_triton_kernel(&raw) {
                    (ev.block[0].max(1) * ev.block[1].max(1) * ev.block[2].max(1)) as u32
                } else {
                    0
                };
                let entry = kernel_map.entry((dem, block_threads)).or_insert_with(|| KernelAgg {
                    raw,
                    category: cat.to_string(),
                    durs_us: Vec::new(),
                    reg_sum: 0,
                    shm_sum: 0,
                    spill_count: 0,
                    grid: ev.grid,
                    block: ev.block,
                });
                entry.durs_us.push(dur_us);
                entry.reg_sum += ev.registers_per_thread as u64;
                entry.shm_sum += (ev.static_shared_mem + ev.dynamic_shared_mem) as u64;
                if (ev.flags & FLAG_REGISTER_SPILL) != 0 {
                    entry.spill_count += 1;
                }
                if ev.graph_id != 0 {
                    let b = graph_corr_bounds
                        .entry((ev.pid, ev.graph_id, ev.correlation_id))
                        .or_insert((ev.start_ns, end));
                    b.0 = b.0.min(ev.start_ns);
                    b.1 = b.1.max(end);
                }
            }
            EVENT_MEMCPY | EVENT_MEMCPY_P2P | EVENT_MEMSET => {
                all_gpu_intervals.push((ev.start_ns, end));
                memcpy_intervals.push((ev.start_ns, end));
                let label = if ev.kind == EVENT_MEMCPY_P2P {
                    format!("memcpy_p2p({}B)", ev.bytes)
                } else if ev.kind == EVENT_MEMSET {
                    format!("memset({}B)", ev.bytes)
                } else {
                    format!("memcpy({}B)", ev.bytes)
                };
                by_dev_gpu
                    .entry((ev.pid, ev.device_id))
                    .or_default()
                    .push((ev.start_ns, end, label));
            }
            EVENT_GRAPH_TRACE => {
                all_gpu_intervals.push((ev.start_ns, end));
                compute_intervals.push((ev.start_ns, end));
                let dur_us = (end - ev.start_ns) as f64 / 1000.0;
                graph_replays.entry((ev.pid, ev.graph_id)).or_default().push(dur_us);
                by_dev_gpu
                    .entry((ev.pid, ev.device_id))
                    .or_default()
                    .push((ev.start_ns, end, format!("cuda_graph#{}", ev.graph_id)));
            }
            EVENT_SYNC => {
                let api = strings
                    .get(&(ev.pid, ev.name_id))
                    .map(|(_, d)| d.clone())
                    .unwrap_or_else(|| "cudaSync".to_string());
                let stack = if ev.stack_id != 0 {
                    strings.get(&(ev.pid, ev.stack_id)).map(|(r, _)| r.clone())
                } else {
                    None
                };
                let dur = end - ev.start_ns;
                total_sync_ns += dur;
                sync_events_raw.push((ev, api.clone(), stack.clone()));
                let e = sync_map.entry((api.clone(), stack.clone())).or_insert_with(|| SyncAgg {
                    api_name: api,
                    count: 0,
                    total_ns: 0,
                    max_ns: 0,
                    pageable_count: 0,
                    bytes_total: 0,
                    stack,
                });
                e.count += 1;
                e.total_ns += dur;
                e.max_ns = e.max_ns.max(dur);
                if (ev.flags & (FLAG_PAGEABLE_SRC | FLAG_PAGEABLE_DST)) != 0 {
                    e.pageable_count += 1;
                }
                e.bytes_total += ev.bytes;
            }
            _ => {}
        }
    }

    for ((pid, gid, _corr), (s, e)) in graph_corr_bounds {
        graph_replays
            .entry((pid, gid))
            .or_default()
            .push((e.saturating_sub(s)) as f64 / 1000.0);
    }

    if clock_inverted > 0 {
        warnings.push(format!("CLOCK_INVERTED_PAIRS: {} events had end_ns < start_ns", clock_inverted));
    }

    let window_ns = if max_ts > min_ts { max_ts - min_ts } else { 0 };
    let gpu_busy_ns = interval_union_ns(&all_gpu_intervals);
    let compute_ns = interval_union_ns(&compute_intervals);
    let comm_ns = interval_union_ns(&comm_intervals);
    let memcpy_ns = interval_union_ns(&memcpy_intervals);
    let gpu_idle_ns = window_ns.saturating_sub(gpu_busy_ns);
    let comm_only_ns = gpu_busy_ns.saturating_sub(compute_ns);

    let time_budget = TimeBudget {
        window_ms: round3(window_ns as f64 / 1e6),
        gpu_busy_ms: round3(gpu_busy_ns as f64 / 1e6),
        gpu_idle_ms: round3(gpu_idle_ns as f64 / 1e6),
        compute_ms: round3(compute_ns as f64 / 1e6),
        comm_ms: round3(comm_ns as f64 / 1e6),
        memcpy_ms: round3(memcpy_ns as f64 / 1e6),
        sync_stall_ms: round3(total_sync_ns as f64 / 1e6),
        gpu_busy_pct: if window_ns > 0 {
            round2((gpu_busy_ns as f64 / window_ns as f64) * 100.0)
        } else {
            0.0
        },
        comm_only_pct: if window_ns > 0 {
            round2((comm_only_ns as f64 / window_ns as f64) * 100.0)
        } else {
            0.0
        },
    };

    // Resolve any Triton/Inductor (kernel_name, block_threads) variants not already cached in DB
    let missing_pairs: Vec<(String, u32)> = kernel_map
        .iter()
        .map(|((_, bt), a)| (a.raw.clone(), *bt))
        .filter(|pair| !triton_map.contains_key(pair))
        .collect();
    if !missing_pairs.is_empty() {
        let freshly = resolve_triton_variants(
            &missing_pairs,
            &default_triton_cache_dirs(),
            &default_inductor_cache_dirs(),
        );
        triton_map.extend(freshly);
    }

    // Count how many distinct block_threads variants each kernel name has
    let mut name_variant_counts: HashMap<String, usize> = HashMap::new();
    for (name, _) in kernel_map.keys() {
        *name_variant_counts.entry(name.clone()).or_insert(0) += 1;
    }

    // Build top kernels
    let mut kernels: Vec<KernelSummary> = kernel_map
        .into_iter()
        .map(|((name, bt), mut agg)| {
            agg.durs_us.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let count = agg.durs_us.len() as u64;
            let total_us: f64 = agg.durs_us.iter().sum();
            let total_ms = total_us / 1000.0;
            let share = if gpu_busy_ns > 0 {
                (total_us * 1000.0 / gpu_busy_ns as f64) * 100.0
            } else {
                0.0
            };
            let tsrc = triton_map
                .get(&(agg.raw.clone(), bt))
                .or_else(|| triton_map.get(&(agg.raw.clone(), 0)))
                .cloned();
            let category = if tsrc.is_some() { "triton".to_string() } else { agg.category };
            let display_name = if bt > 0 && *name_variant_counts.get(&name).unwrap_or(&1) > 1 {
                format!("{} [block={}]", name, bt)
            } else {
                name
            };
            KernelSummary {
                name: display_name,
                raw_name: agg.raw,
                category,
                count,
                total_ms: round3(total_ms),
                p50_us: round2(percentile_f64(&agg.durs_us, 50.0)),
                p95_us: round2(percentile_f64(&agg.durs_us, 95.0)),
                max_us: round2(*agg.durs_us.last().unwrap_or(&0.0)),
                share_of_gpu_busy_pct: round2(share),
                avg_registers_per_thread: round2(agg.reg_sum as f64 / count.max(1) as f64),
                avg_shared_mem_bytes: agg.shm_sum / count.max(1),
                register_spill_count: agg.spill_count,
                sample_grid: agg.grid,
                sample_block: agg.block,
                triton_source: tsrc,
            }
        })
        .collect();
    kernels.sort_by(|a, b| b.total_ms.partial_cmp(&a.total_ms).unwrap_or(std::cmp::Ordering::Equal));

    let register_spill_kernels: Vec<String> = kernels
        .iter()
        .filter(|k| k.register_spill_count > 0)
        .map(|k| k.name.clone())
        .collect();

    // Build top sync findings
    let mut syncs: Vec<SyncFinding> = sync_map
        .into_values()
        .map(|s| SyncFinding {
            api_name: s.api_name,
            count: s.count,
            total_ms: round3(s.total_ns as f64 / 1e6),
            max_ms: round3(s.max_ns as f64 / 1e6),
            pageable_count: s.pageable_count,
            bytes_total: s.bytes_total,
            python_stack: s.stack,
        })
        .collect();
    syncs.sort_by(|a, b| b.total_ms.partial_cmp(&a.total_ms).unwrap_or(std::cmp::Ordering::Equal));

    // Build Capture-Time CUDA Graph Summaries strictly isolated per (pid, graph_id)
    let mut nodes_by_gid: BTreeMap<(u32, u32), Vec<&StoredGraphNode>> = BTreeMap::new();
    let mut nodes_by_cap: BTreeMap<(u32, u64), Vec<&StoredGraphNode>> = BTreeMap::new();
    for n in &graph_nodes {
        if n.graph_id != 0 {
            nodes_by_gid.entry((n.pid, n.graph_id)).or_default().push(n);
        } else {
            nodes_by_cap.entry((n.pid, n.capture_id)).or_default().push(n);
        }
    }

    let mut graphs: Vec<GraphSummary> = Vec::new();
    for ((pid, gid), mut durs) in graph_replays {
        durs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let total_ms = durs.iter().sum::<f64>() / 1000.0;
        let nodes = nodes_by_gid.get(&(pid, gid)).cloned().unwrap_or_default();
        let cap_id = nodes.first().map(|n| n.capture_id).unwrap_or(0);
        let top_nodes = nodes
            .iter()
            .take(12)
            .map(|n| GraphNodeAttribution {
                node_index: n.node_index,
                kernel_name: strings
                    .get(&(n.pid, n.name_id))
                    .map(|(_, d)| d.clone())
                    .unwrap_or_else(|| "<unknown>".to_string()),
                grid: n.grid,
                block: n.block,
                capture_python_stack: if n.stack_id != 0 {
                    strings.get(&(n.pid, n.stack_id)).map(|(r, _)| r.clone())
                } else {
                    None
                },
            })
            .collect();
        graphs.push(GraphSummary {
            pid,
            graph_id: gid,
            capture_id: cap_id,
            replay_count: durs.len() as u64,
            total_ms: round3(total_ms),
            p50_us: round2(percentile_f64(&durs, 50.0)),
            p95_us: round2(percentile_f64(&durs, 95.0)),
            captured_node_count: nodes.len(),
            top_captured_nodes: top_nodes,
        });
    }
    for ((pid, cap_id), nodes) in nodes_by_cap {
        let top_nodes = nodes
            .iter()
            .take(12)
            .map(|n| GraphNodeAttribution {
                node_index: n.node_index,
                kernel_name: strings
                    .get(&(n.pid, n.name_id))
                    .map(|(_, d)| d.clone())
                    .unwrap_or_else(|| "<unknown>".to_string()),
                grid: n.grid,
                block: n.block,
                capture_python_stack: if n.stack_id != 0 {
                    strings.get(&(n.pid, n.stack_id)).map(|(r, _)| r.clone())
                } else {
                    None
                },
            })
            .collect();
        graphs.push(GraphSummary {
            pid,
            graph_id: 0,
            capture_id: cap_id,
            replay_count: 0,
            total_ms: 0.0,
            p50_us: 0.0,
            p95_us: 0.0,
            captured_node_count: nodes.len(),
            top_captured_nodes: top_nodes,
        });
    }
    graphs.sort_by(|a, b| b.total_ms.partial_cmp(&a.total_ms).unwrap_or(std::cmp::Ordering::Equal));
    if let Some(target_gid) = opts.graph_id {
        graphs.retain(|g| g.graph_id == target_gid || g.capture_id as u32 == target_gid);
    }

    // Build top GPU idle gaps + vertical correlation with syncs & Python samples
    let mut raw_gaps: Vec<(u64, u32, u32, u64, u64, String, String)> = Vec::new();
    for ((pid, dev), mut ivs) in by_dev_gpu {
        ivs.sort_by_key(|x| x.0);
        let mut cur_end = ivs[0].1;
        let mut cur_name = ivs[0].2.clone();
        for (s, e, name) in ivs.into_iter().skip(1) {
            if s > cur_end {
                let dur = s - cur_end;
                if dur >= 100_000 {
                    // >= 100us bubble
                    raw_gaps.push((dur, pid, dev, cur_end, s, cur_name.clone(), name.clone()));
                }
            }
            if e > cur_end {
                cur_end = e;
                cur_name = name;
            }
        }
    }
    raw_gaps.sort_by(|a, b| b.0.cmp(&a.0));

    let mut top_gaps: Vec<GapSummary> = raw_gaps
        .into_iter()
        .enumerate()
        .map(|(i, (dur, pid, dev, s, e, prev, next))| {
            let mut ov_syncs = Vec::new();
            let mut peer_syncs: HashMap<String, u64> = HashMap::new();
            for (sev, api, stack) in &sync_events_raw {
                if sev.end_ns >= s && sev.start_ns <= e {
                    if sev.pid == pid {
                        ov_syncs.push(SyncFinding {
                            api_name: api.clone(),
                            count: 1,
                            total_ms: round3((sev.end_ns.saturating_sub(sev.start_ns)) as f64 / 1e6),
                            max_ms: round3((sev.end_ns.saturating_sub(sev.start_ns)) as f64 / 1e6),
                            pageable_count: if (sev.flags & (FLAG_PAGEABLE_SRC | FLAG_PAGEABLE_DST)) != 0 {
                                1
                            } else {
                                0
                            },
                            bytes_total: sev.bytes,
                            python_stack: stack.clone(),
                        });
                    } else {
                        let label = match stack {
                            Some(st) => format!("pid={} {} ({})", sev.pid, api, st),
                            None => format!("pid={} {}", sev.pid, api),
                        };
                        *peer_syncs.entry(label).or_insert(0) += 1;
                    }
                }
            }
            let mut py_counts: HashMap<String, u64> = HashMap::new();
            for ps in &py_samples {
                if ps.pid == pid && ps.timestamp_ns >= s && ps.timestamp_ns <= e {
                    *py_counts.entry(ps.stack.clone()).or_insert(0) += 1;
                }
            }
            let mut py_vec: Vec<(String, u64)> = py_counts.into_iter().collect();
            py_vec.sort_by(|a, b| b.1.cmp(&a.1));
            let mut async_counts: HashMap<String, u64> = HashMap::new();
            for asum in &async_samples {
                if asum.pid == pid && asum.timestamp_ns >= s && asum.timestamp_ns <= e {
                    let label = format!("Task({})[{}]: {}", asum.task_name, asum.state, asum.coro_stack);
                    *async_counts.entry(label).or_insert(0) += 1;
                }
            }
            let mut async_vec: Vec<(String, u64)> = async_counts.into_iter().collect();
            async_vec.sort_by(|a, b| b.1.cmp(&a.1));
            let mut peer_vec: Vec<(String, u64)> = peer_syncs.into_iter().collect();
            peer_vec.sort_by(|a, b| b.1.cmp(&a.1));
            GapSummary {
                rank: i + 1,
                pid,
                device_id: dev,
                start_ns: s,
                end_ns: e,
                duration_ms: round3(dur as f64 / 1e6),
                preceding_event: Some(prev),
                following_event: Some(next),
                overlapping_syncs: ov_syncs.into_iter().take(5).collect(),
                overlapping_python_top_frames: py_vec.into_iter().take(5).map(|(f, _)| f).collect(),
                overlapping_async_tasks: async_vec.into_iter().take(5).map(|(f, _)| f).collect(),
                peer_overlapping_syncs: peer_vec
                    .into_iter()
                    .take(3)
                    .map(|(lbl, cnt)| format!("{} x{}", lbl, cnt))
                    .collect(),
            }
        })
        .collect();

    if let Some(rank) = opts.gap_rank {
        top_gaps.retain(|g| g.rank == rank);
    }

    // Python hotspots
    let mut py_agg: HashMap<String, (u64, u64)> = HashMap::new();
    for ps in &py_samples {
        let e = py_agg.entry(ps.stack.clone()).or_insert((0, 0));
        e.0 += 1;
        if ps.gil_held {
            e.1 += 1;
        }
    }
    let total_py = py_samples.len().max(1) as f64;
    let mut top_python_hotspots: Vec<PythonHotspot> = py_agg
        .into_iter()
        .map(|(frame, (cnt, gil))| PythonHotspot {
            frame,
            sample_count: cnt,
            share_pct: round2((cnt as f64 / total_py) * 100.0),
            gil_held_pct: round2((gil as f64 / cnt.max(1) as f64) * 100.0),
        })
        .collect();
    top_python_hotspots.sort_by(|a, b| b.sample_count.cmp(&a.sample_count));

    let mut async_agg: HashMap<(String, String, String), u64> = HashMap::new();
    for a in &async_samples {
        *async_agg
            .entry((a.task_name.clone(), a.state.clone(), a.coro_stack.clone()))
            .or_insert(0) += 1;
    }
    let total_async = async_samples.len().max(1) as f64;
    let mut top_async_tasks: Vec<AsyncTaskHotspot> = async_agg
        .into_iter()
        .map(|((task_name, state, coro_stack), cnt)| AsyncTaskHotspot {
            task_name,
            state,
            coro_stack,
            sample_count: cnt,
            share_pct: round2((cnt as f64 / total_async) * 100.0),
        })
        .collect();
    top_async_tasks.sort_by(|a, b| b.sample_count.cmp(&a.sample_count));

    let mut triton_sources: Vec<TritonSourceInfo> = triton_map.into_values().collect();
    triton_sources.sort_by(|a, b| a.kernel_name.cmp(&b.kernel_name));

    // Automatic Step detection
    let (steps, _) = detect_steps(&events, &strings);

    // Deterministic High-Signal Anomaly Findings (Causal leads with exact source lines!)
    let mut anomalies = Vec::new();
    if let Some(top_sync) = syncs.first() {
        if top_sync.total_ms >= 1.0 {
            anomalies.push(AnomalyFinding {
                severity: "high".to_string(),
                code: "IMPLICIT_SYNC_STALL".to_string(),
                impact_ms: top_sync.total_ms,
                summary: format!(
                    "{} called {}x totaling {:.2}ms (max {:.2}ms)",
                    top_sync.api_name, top_sync.count, top_sync.total_ms, top_sync.max_ms
                ),
                source_location: top_sync.python_stack.clone(),
                next_command: format!("cprof inspect {} --syncs", trace_path),
            });
        }
    }
    if let Some(top_gap) = top_gaps.first() {
        if top_gap.duration_ms >= 2.0 {
            let src = top_gap
                .overlapping_syncs
                .first()
                .and_then(|s| s.python_stack.clone())
                .or_else(|| top_gap.overlapping_async_tasks.first().cloned())
                .or_else(|| top_gap.overlapping_python_top_frames.first().cloned());
            anomalies.push(AnomalyFinding {
                severity: "high".to_string(),
                code: "GPU_IDLE_BUBBLE".to_string(),
                impact_ms: top_gap.duration_ms,
                summary: format!(
                    "Largest GPU idle bubble: {:.2}ms on GPU {} (total GPU idle {:.1}%)",
                    top_gap.duration_ms,
                    top_gap.device_id,
                    100.0 - time_budget.gpu_busy_pct
                ),
                source_location: src,
                next_command: format!("cprof inspect {} --level l1 --gap 1", trace_path),
            });
        }
    }
    if !register_spill_kernels.is_empty() {
        anomalies.push(AnomalyFinding {
            severity: "medium".to_string(),
            code: "KERNEL_REGISTER_SPILL".to_string(),
            impact_ms: kernels
                .iter()
                .filter(|k| k.register_spill_count > 0)
                .map(|k| k.total_ms)
                .sum::<f64>(),
            summary: format!(
                "{} kernel(s) spilled registers to local memory (e.g. {})",
                register_spill_kernels.len(),
                register_spill_kernels[0]
            ),
            source_location: None,
            next_command: format!(
                "cprof query {} --sql \"SELECT kernel_name, registers_per_thread, local_mem_per_thread FROM v_kernels WHERE register_spill = 1 LIMIT 10\"",
                trace_path
            ),
        });
    }
    anomalies.sort_by(|a, b| b.impact_ms.partial_cmp(&a.impact_ms).unwrap_or(std::cmp::Ordering::Equal));

    // Progressive Disclosure truncation according to level & token budget
    let (k_lim, g_lim, s_lim, p_lim) = match opts.level.as_str() {
        "l0" => (5, 3, 5, 5),
        "l1" => (15, 10, 15, 15),
        _ => (50, 25, 50, 30),
    };
    if opts.only_syncs {
        kernels.clear();
        top_gaps.clear();
        graphs.clear();
        syncs.truncate(50);
    } else if opts.only_triton {
        kernels.retain(|k| k.triton_source.is_some() || k.category == "triton");
        top_gaps.clear();
        syncs.clear();
        graphs.clear();
        top_python_hotspots.clear();
        top_async_tasks.clear();
    } else if opts.only_async {
        kernels.clear();
        top_gaps.truncate(5);
        syncs.clear();
        graphs.clear();
        top_async_tasks.truncate(50);
    } else {
        kernels.truncate(k_lim);
        top_gaps.truncate(g_lim);
        syncs.truncate(s_lim);
        top_python_hotspots.truncate(p_lim);
        top_async_tasks.truncate(p_lim);
    }
    if opts.level == "l0" {
        for k in &mut kernels {
            k.name = compact_display_name(&k.name, 128);
            k.raw_name.clear();
        }
        for g in &mut top_gaps {
            g.preceding_event = g.preceding_event.as_deref().map(|x| compact_display_name(x, 96));
            g.following_event = g.following_event.as_deref().map(|x| compact_display_name(x, 96));
        }
        for gr in &mut graphs {
            for n in &mut gr.top_captured_nodes {
                n.kernel_name = compact_display_name(&n.kernel_name, 96);
            }
        }
    }

    let py_degraded = py_error.is_some() || (py_requested && py_samples.is_empty());
    let persisted_invalid = persisted_verdict.as_deref() == Some("invalid");
    let persisted_degraded = persisted_verdict.as_deref() == Some("degraded");
    let verdict = if target_failed || persisted_invalid {
        QualityVerdict::Invalid
    } else if dropped_events > 0
        || clock_inverted > 0
        || py_degraded
        || persisted_degraded
        || (events.is_empty() && py_samples.is_empty())
    {
        QualityVerdict::Degraded
    } else {
        QualityVerdict::Clean
    };

    let trigger_info = trigger.map(|t| TriggerSummary {
        fired: t.fired,
        kind: t.kind,
        trigger_pid: t.trigger_pid,
        trigger_ts_ns: t.trigger_ts_ns,
        pre_ms: round2(t.pre_ns as f64 / 1e6),
        post_ms: round2(t.post_ns as f64 / 1e6),
    });

    let mut report = InspectReport {
        schema_version: SCHEMA_VERSION.to_string(),
        trace_path: trace_path.to_string(),
        level: opts.level.clone(),
        budget_tokens: opts.budget_tokens,
        estimated_tokens: 0,
        quality: QualityReport {
            verdict,
            dropped_events,
            lost_python_samples: lost_py,
            clock_inverted_pairs: clock_inverted,
            warnings,
        },
        time_budget,
        steps,
        top_anomalies: anomalies,
        top_kernels: kernels,
        top_syncs: syncs,
        graphs,
        top_gaps,
        top_python_hotspots,
        top_async_tasks,
        triton_sources,
        register_spill_kernels,
        trigger_info,
    };

    let mut serialized = serde_json::to_string(&report)?;
    report.estimated_tokens = serialized.len() / 4;
    // Dynamically enforce --budget-tokens by trimming lower-priority detail lists first
    if opts.budget_tokens > 0 && report.estimated_tokens > opts.budget_tokens {
        for _ in 0..32 {
            if report.estimated_tokens <= opts.budget_tokens {
                break;
            }
            let mut trimmed = false;
            if report.top_gaps.len() > 1 {
                report.top_gaps.pop();
                trimmed = true;
            } else if report.top_python_hotspots.len() > 2 {
                report.top_python_hotspots.pop();
                trimmed = true;
            } else if report.top_async_tasks.len() > 2 {
                report.top_async_tasks.pop();
                trimmed = true;
            } else if report.triton_sources.len() > 2 {
                report.triton_sources.pop();
                trimmed = true;
            } else if report.top_kernels.len() > 2 {
                report.top_kernels.pop();
                trimmed = true;
            } else if report.top_syncs.len() > 2 {
                report.top_syncs.pop();
                trimmed = true;
            } else if !report.graphs.is_empty() && report.graphs[0].top_captured_nodes.len() > 2 {
                report.graphs[0].top_captured_nodes.pop();
                trimmed = true;
            } else if !report.top_gaps.is_empty() {
                report.top_gaps.clear();
                trimmed = true;
            } else if !report.top_python_hotspots.is_empty() {
                report.top_python_hotspots.clear();
                trimmed = true;
            } else if !report.top_async_tasks.is_empty() {
                report.top_async_tasks.clear();
                trimmed = true;
            } else if !report.triton_sources.is_empty() {
                report.triton_sources.clear();
                trimmed = true;
            } else if !report.top_kernels.is_empty() {
                report.top_kernels.pop();
                trimmed = true;
            } else if !report.graphs.is_empty() {
                report.graphs.pop();
                trimmed = true;
            } else if !report.top_syncs.is_empty() {
                report.top_syncs.pop();
                trimmed = true;
            } else if report.top_anomalies.len() > 1 {
                report.top_anomalies.pop();
                trimmed = true;
            }
            if !trimmed {
                break;
            }
            serialized = serde_json::to_string(&report)?;
            report.estimated_tokens = serialized.len() / 4;
        }
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_ev(pid: u32, seq: u64, kind: u32, s: u64, e: u64, name_id: u32, stack_id: u32, corr: u32, gid: u32) -> StoredEvent {
        StoredEvent {
            pid, seq, kind, start_ns: s, end_ns: e, tid: pid, device_id: 0, context_id: 1, stream_id: 1,
            correlation_id: corr, name_id, stack_id, graph_id: gid, graph_node_id: 0, flags: 0, bytes: 0,
            grid: [1,1,1], block: [128,1,1], registers_per_thread: 32, copy_kind: 0, src_mem_kind: 0,
            dst_mem_kind: 0, static_shared_mem: 0, dynamic_shared_mem: 0, local_mem_per_thread: 0, api_cbid: 0,
        }
    }

    #[test]
    fn isolates_graphs_steps_and_gaps_across_pids() {
        let tmp = std::env::temp_dir().join(format!("cprof_multipid_iso_{}.db", std::process::id()));
        let mut store = TraceStore::create(&tmp).unwrap();
        store.insert_strings(100, &[(1, "sin_k".into()), (2, "cudaGraphLaunch".into()), (3, "cudaDeviceSynchronize".into()), (4, "ranks.py:34:sync_only_rank_zero".into())]).unwrap();
        store.insert_strings(200, &[(1, "cos_k".into()), (2, "add_k".into()), (3, "cudaGraphLaunch".into()), (4, "cudaDeviceSynchronize".into()), (5, "ranks.py:80:rank1_bubble".into())]).unwrap();

        // Both PIDs have graph_id=2, capture_id=1, overlapping correlation_ids 1..=6!
        store.insert_graph_nodes(&[
            StoredGraphNode { pid: 100, capture_id: 1, graph_exec_ptr: 1, graph_id: 2, node_index: 0, name_id: 1, stack_id: 0, grid: [1,1,1], block: [128,1,1], stream_id: 1 },
            StoredGraphNode { pid: 200, capture_id: 1, graph_exec_ptr: 1, graph_id: 2, node_index: 0, name_id: 1, stack_id: 0, grid: [1,1,1], block: [128,1,1], stream_id: 1 },
            StoredGraphNode { pid: 200, capture_id: 1, graph_exec_ptr: 1, graph_id: 2, node_index: 1, name_id: 2, stack_id: 0, grid: [1,1,1], block: [128,1,1], stream_id: 1 },
        ]).unwrap();

        let mut evs = Vec::new();
        for i in 1..=6u64 {
            let t0 = i * 10_000_000;
            evs.push(mk_ev(100, i * 2 - 1, EVENT_CUDA_API, t0, t0 + 10_000, 2, 0, i as u32, 0));
            evs.push(mk_ev(100, i * 2, EVENT_KERNEL, t0 + 20_000, t0 + 200_000, 1, 0, i as u32, 2));
            // Rank 1 runs 50ms bubble between step 3 and step 4
            let t1 = if i >= 4 { i * 10_000_000 + 50_000_000 } else { i * 10_000_000 + 500_000 };
            evs.push(mk_ev(200, i * 2 - 1, EVENT_CUDA_API, t1, t1 + 10_000, 3, 0, i as u32, 0));
            evs.push(mk_ev(200, i * 2, EVENT_KERNEL, t1 + 20_000, t1 + 300_000, 1, 0, i as u32, 2));
        }
        // During Rank 1 50ms bubble (30.8ms .. 90.5ms), Rank 0 calls sync_only_rank_zero 3x, Rank 1 calls rank1_bubble 1x
        evs.push(mk_ev(100, 100, EVENT_SYNC, 45_000_000, 45_100_000, 3, 4, 99, 0));
        evs.push(mk_ev(100, 101, EVENT_SYNC, 55_000_000, 55_100_000, 3, 4, 100, 0));
        evs.push(mk_ev(200, 102, EVENT_SYNC, 31_000_000, 31_100_000, 4, 5, 101, 0));
        store.insert_events(&evs).unwrap();

        let rep = inspect_trace(tmp.to_str().unwrap(), &InspectOptions { level: "l1".into(), budget_tokens: 10000, ..Default::default() }).unwrap();
        // Must have TWO separate GraphSummary entries (pid=100 with 1 node & 6 replays, pid=200 with 2 nodes & 6 replays)
        assert_eq!(rep.graphs.len(), 2);
        let g100 = rep.graphs.iter().find(|g| g.pid == 100).unwrap();
        let g200 = rep.graphs.iter().find(|g| g.pid == 200).unwrap();
        assert_eq!(g100.captured_node_count, 1);
        assert_eq!(g100.replay_count, 6);
        assert_eq!(g200.captured_node_count, 2);
        assert_eq!(g200.replay_count, 6);
        // Step count must be per-PID (5 intervals from 6 launches), NOT mixed across PIDs (11)!
        assert_eq!(rep.steps.step_count, 5);
        // Rank 1 largest gap must ONLY contain Rank 1 sync in overlapping_syncs, never Rank 0 sync!
        let gap1 = &rep.top_gaps[0];
        assert_eq!(gap1.pid, 200);
        assert!(gap1.overlapping_syncs.iter().all(|s| !s.python_stack.as_deref().unwrap_or("").contains("sync_only_rank_zero")));
        assert!(gap1.overlapping_syncs.iter().any(|s| s.python_stack.as_deref().unwrap_or("").contains("rank1_bubble")));
        assert!(gap1.peer_overlapping_syncs.iter().any(|s| s.contains("pid=100")));
        std::fs::remove_file(&tmp).ok();
    }
}
