use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub const SCHEMA_VERSION: &str = "1.0";

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum QualityVerdict {
    Clean,
    Degraded,
    Invalid,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct QualityReport {
    pub verdict: QualityVerdict,
    pub dropped_events: u64,
    pub lost_python_samples: u64,
    pub clock_inverted_pairs: u64,
    pub warnings: Vec<String>,
}

impl Default for QualityReport {
    fn default() -> Self {
        Self {
            verdict: QualityVerdict::Clean,
            dropped_events: 0,
            lost_python_samples: 0,
            clock_inverted_pairs: 0,
            warnings: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct DoctorReport {
    pub schema_version: String,
    pub hostname: String,
    pub arch: String,
    pub kernel_release: String,
    pub uid: u32,
    pub is_root: bool,
    pub yama_ptrace_scope: Option<u32>,
    pub cupti_agent_path: Option<String>,
    pub cuda_version_detected: Option<String>,
    pub nvml_available: bool,
    pub gpus: Vec<GpuInfo>,
    pub capabilities: CapabilityMatrix,
    pub recommendations: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GpuInfo {
    pub index: u32,
    pub name: String,
    pub uuid: String,
    pub memory_total_mib: u64,
    pub memory_used_mib: u64,
    pub sm_clock_mhz: u32,
    pub temperature_c: u32,
    pub throttle_reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CapabilityMatrix {
    pub dormant_preload_attach: bool,
    pub host_python_external_sample: bool,
    pub host_python_independent_attach: bool,
    pub ptrace_blind_inject: bool,
    pub hw_counters_pm_sampling: bool,
    pub shm_multi_process_trigger: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct DiscoveredProcess {
    pub pid: u32,
    pub ppid: u32,
    pub role: String,
    pub cmdline: String,
    pub has_cuda_context: bool,
    pub has_cprof_agent: bool,
    pub agent_socket: Option<String>,
    pub gpu_indices: Vec<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct DiscoverReport {
    pub schema_version: String,
    pub root_pid: Option<u32>,
    pub processes: Vec<DiscoveredProcess>,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct CaptureSummary {
    pub schema_version: String,
    pub status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub child_exit_code: Option<i32>,
    pub trace_path: String,
    pub mode: String,
    pub pids: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pid_statuses: Vec<PidCaptureStatus>,
    pub duration_ms: f64,
    pub total_events: u64,
    pub unique_strings: u64,
    pub max_symbol_len: usize,
    pub truncated_symbols: u64,
    pub graph_capture_nodes: u64,
    pub sync_events_with_stack: u64,
    pub python_samples: u64,
    pub async_task_samples: u64,
    pub triton_kernels_resolved: u64,
    pub trigger_fired: bool,
    pub trigger_kind: Option<String>,
    pub trigger_pid: Option<u32>,
    pub quality: QualityReport,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct KernelSummary {
    pub name: String,
    pub raw_name: String,
    pub category: String,
    pub count: u64,
    pub total_ms: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub max_us: f64,
    pub share_of_gpu_busy_pct: f64,
    pub avg_registers_per_thread: f64,
    pub avg_shared_mem_bytes: u64,
    pub register_spill_count: u64,
    pub sample_grid: [i32; 3],
    pub sample_block: [i32; 3],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub triton_source: Option<TritonSourceInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GapSummary {
    pub rank: usize,
    pub pid: u32,
    pub device_id: u32,
    pub start_ns: u64,
    pub end_ns: u64,
    pub duration_ms: f64,
    pub preceding_event: Option<String>,
    pub following_event: Option<String>,
    pub overlapping_syncs: Vec<SyncFinding>,
    pub overlapping_python_top_frames: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub overlapping_async_tasks: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub peer_overlapping_syncs: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct SyncFinding {
    pub api_name: String,
    pub count: u64,
    pub total_ms: f64,
    pub max_ms: f64,
    pub pageable_count: u64,
    pub bytes_total: u64,
    pub python_stack: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GraphSummary {
    pub pid: u32,
    pub graph_id: u32,
    pub capture_id: u64,
    pub replay_count: u64,
    pub total_ms: f64,
    pub p50_us: f64,
    pub p95_us: f64,
    pub captured_node_count: usize,
    pub top_captured_nodes: Vec<GraphNodeAttribution>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct GraphNodeAttribution {
    pub node_index: u32,
    pub kernel_name: String,
    pub grid: [i32; 3],
    pub block: [i32; 3],
    pub capture_python_stack: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct AnomalyFinding {
    pub severity: String,
    pub code: String,
    pub impact_ms: f64,
    pub summary: String,
    pub source_location: Option<String>,
    pub next_command: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TimeBudget {
    pub window_ms: f64,
    pub gpu_busy_ms: f64,
    pub gpu_idle_ms: f64,
    pub compute_ms: f64,
    pub comm_ms: f64,
    pub memcpy_ms: f64,
    pub sync_stall_ms: f64,
    pub gpu_busy_pct: f64,
    pub comm_only_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct StepSummary {
    pub detected: bool,
    pub method: String,
    pub step_count: usize,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub max_ms: f64,
    pub cv_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct InspectReport {
    pub schema_version: String,
    pub trace_path: String,
    pub level: String,
    pub budget_tokens: usize,
    pub estimated_tokens: usize,
    pub quality: QualityReport,
    pub time_budget: TimeBudget,
    pub steps: StepSummary,
    pub top_anomalies: Vec<AnomalyFinding>,
    pub top_kernels: Vec<KernelSummary>,
    pub top_syncs: Vec<SyncFinding>,
    pub graphs: Vec<GraphSummary>,
    pub top_gaps: Vec<GapSummary>,
    pub top_python_hotspots: Vec<PythonHotspot>,
    pub top_async_tasks: Vec<AsyncTaskHotspot>,
    pub triton_sources: Vec<TritonSourceInfo>,
    pub register_spill_kernels: Vec<String>,
    pub trigger_info: Option<TriggerSummary>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PythonHotspot {
    pub frame: String,
    pub sample_count: u64,
    pub share_pct: f64,
    pub gil_held_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TriggerSummary {
    pub fired: bool,
    pub kind: String,
    pub trigger_pid: u32,
    pub trigger_ts_ns: u64,
    pub pre_ms: f64,
    pub post_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct DeltaWaterfall {
    pub total_delta_ms: f64,
    pub compute_delta_ms: f64,
    pub comm_delta_ms: f64,
    pub memcpy_delta_ms: f64,
    pub host_gap_delta_ms: f64,
    pub overlap_delta_ms: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct KernelDelta {
    pub name: String,
    pub before_ms: f64,
    pub after_ms: f64,
    pub delta_ms: f64,
    pub pct_change: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct StatisticalTest {
    pub unit: String,
    pub n_before: usize,
    pub n_after: usize,
    pub before_median_ms: f64,
    pub after_median_ms: f64,
    pub speedup_x: f64,
    pub delta_ci95_ms: Option<[f64; 2]>,
    pub mann_whitney_p: Option<f64>,
    pub statistically_significant: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct DiffReport {
    pub schema_version: String,
    pub before_trace: String,
    pub after_trace: String,
    pub verdict: String,
    pub confounders: Vec<String>,
    pub stats: StatisticalTest,
    pub waterfall: DeltaWaterfall,
    pub top_improvements: Vec<KernelDelta>,
    pub top_regressions: Vec<KernelDelta>,
    pub sync_delta_ms: f64,
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct QueryReport {
    pub schema_version: String,
    pub trace_path: String,
    pub sql: String,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<serde_json::Value>>,
    pub row_count: usize,
    pub truncated: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct TritonSourceInfo {
    pub kernel_name: String,
    pub block_threads: u32,
    pub ambiguous: bool,
    pub source_file: Option<String>,
    pub source_line: Option<u32>,
    pub cache_dir: Option<String>,
    pub ttir_path: Option<String>,
    pub ptx_path: Option<String>,
    pub triton_source_path: Option<String>,
    pub inductor_py_path: Option<String>,
    pub inductor_kind: Option<String>,
    pub fused_ops: Vec<String>,
    pub num_warps: Option<u32>,
    pub num_stages: Option<u32>,
    pub shared_bytes: Option<u64>,
    pub arch: Option<String>,
    pub num_load: Option<u32>,
    pub num_reduction: Option<u32>,
    pub grid_type: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct AsyncTaskHotspot {
    pub task_name: String,
    pub state: String,
    pub coro_stack: String,
    pub sample_count: u64,
    pub share_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema)]
pub struct PidCaptureStatus {
    pub pid: u32,
    pub state: String, // "captured" | "no_events" | "exited_early" | "no_agent_socket" | "arm_failed" | "python_only"
    pub gpu_events: u64,
    pub python_samples: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}
