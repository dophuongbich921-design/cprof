use crate::cupti_client::agent_socket_path;
use crate::nvml::Nvml;
use cprof_protocol::*;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

pub fn monotonic_ns() -> u64 {
    let mut ts = libc::timespec { tv_sec: 0, tv_nsec: 0 };
    unsafe {
        libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
    }
    (ts.tv_sec as u64) * 1_000_000_000 + (ts.tv_nsec as u64)
}

pub fn read_yama_ptrace_scope() -> Option<u32> {
    fs::read_to_string("/proc/sys/kernel/yama/ptrace_scope")
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
}

pub fn find_cupti_agent_so() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("CPROF_AGENT_SO") {
        let pb = PathBuf::from(p);
        if pb.exists() {
            return Some(pb);
        }
    }
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("libcprof_cupti_cuda12.so"));
            candidates.push(dir.join("../lib/libcprof_cupti_cuda12.so"));
            candidates.push(dir.join("../../build/libcprof_cupti_cuda12.so"));
        }
    }
    candidates.push(PathBuf::from("build/libcprof_cupti_cuda12.so"));
    candidates.push(PathBuf::from("/home/wangyxbh/cprof/build/libcprof_cupti_cuda12.so"));
    candidates.into_iter().find(|p| p.exists())
}

pub fn detect_cuda_version() -> Option<String> {
    for p in ["/usr/local/cuda/version.json", "/usr/local/cuda-12/version.json"] {
        if let Ok(text) = fs::read_to_string(p) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&text) {
                if let Some(ver) = v.pointer("/cuda/version").and_then(|x| x.as_str()) {
                    return Some(ver.to_string());
                }
            }
        }
    }
    if Path::new("/usr/local/cuda-12.8").exists() {
        return Some("12.8".to_string());
    }
    None
}

pub fn run_doctor() -> DoctorReport {
    let hostname = fs::read_to_string("/etc/hostname")
        .unwrap_or_else(|_| "unknown".to_string())
        .trim()
        .to_string();
    let kernel_release = fs::read_to_string("/proc/sys/kernel/osrelease")
        .unwrap_or_else(|_| "unknown".to_string())
        .trim()
        .to_string();
    let uid = unsafe { libc::geteuid() };
    let is_root = uid == 0;
    let yama = read_yama_ptrace_scope();
    let agent_so = find_cupti_agent_so();
    let nvml = Nvml::open();
    let gpus = nvml.as_ref().map(|n| n.list_gpus()).unwrap_or_default();

    let hw_counters_ok = is_root
        || fs::read_to_string("/proc/driver/nvidia/params")
            .map(|s| s.contains("RestrictProfilingToAdminUsers: 0"))
            .unwrap_or(false);

    let ptrace_blind = is_root || yama == Some(0);
    let mut recs = Vec::new();
    if agent_so.is_none() {
        recs.push("Build CUPTI agent via `cmake -S . -B build && cmake --build build`.".to_string());
    }
    if !ptrace_blind {
        recs.push(
            "yama/ptrace_scope > 0 without root: use `cprof run -- <cmd>` (dormant 0%-overhead preload) to enable live `cprof attach --pid` and zero-pause Python sampling without root/sudo."
                .to_string(),
        );
    }
    if !hw_counters_ok {
        recs.push(
            "Tier 1 (Timeline, String Interning, Capture-Time Graph Attribution, Sync Stack, Trigger Ring 2.0, A/B Diff) is 100% available unprivileged. Tier 2 HW counters require admin NVreg_RestrictProfilingToAdminUsers=0."
                .to_string(),
        );
    }

    DoctorReport {
        schema_version: SCHEMA_VERSION.to_string(),
        hostname,
        arch: std::env::consts::ARCH.to_string(),
        kernel_release,
        uid,
        is_root,
        yama_ptrace_scope: yama,
        cupti_agent_path: agent_so.as_ref().map(|p| p.display().to_string()),
        cuda_version_detected: detect_cuda_version(),
        nvml_available: nvml.is_some(),
        gpus,
        capabilities: CapabilityMatrix {
            dormant_preload_attach: agent_so.is_some(),
            host_python_external_sample: true,
            host_python_independent_attach: ptrace_blind,
            ptrace_blind_inject: ptrace_blind,
            hw_counters_pm_sampling: hw_counters_ok,
            shm_multi_process_trigger: true,
        },
        recommendations: recs,
    }
}

fn read_ppid(pid: u32) -> Option<u32> {
    let stat = fs::read_to_string(format!("/proc/{}/stat", pid)).ok()?;
    let rparen = stat.rfind(')')?;
    let rest: Vec<&str> = stat[rparen + 2..].split_whitespace().collect();
    rest.get(1)?.parse::<u32>().ok()
}

fn read_cmdline(pid: u32) -> String {
    fs::read(format!("/proc/{}/cmdline", pid))
        .map(|b| {
            b.split(|&c| c == 0)
                .filter(|s| !s.is_empty())
                .map(|s| String::from_utf8_lossy(s).into_owned())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .unwrap_or_default()
}

fn maps_contain_cuda(pid: u32) -> bool {
    fs::read_to_string(format!("/proc/{}/maps", pid))
        .map(|m| m.contains("libcuda.so") || m.contains("libcudart.so"))
        .unwrap_or(false)
}

fn classify_role(cmdline: &str, has_cuda: bool) -> String {
    let low = cmdline.to_lowercase();
    if has_cuda {
        "cuda_worker".to_string()
    } else if low.contains("uvicorn")
        || low.contains("api_server")
        || low.contains("vllm")
        || low.contains("sglang")
        || low.contains("scheduler")
    {
        "api_scheduler".to_string()
    } else if low.contains("dataloader") || low.contains("multiprocessing.spawn") {
        "dataloader".to_string()
    } else if low.contains("python") {
        "python_process".to_string()
    } else {
        "other".to_string()
    }
}

pub fn discover_processes(root_pid: Option<u32>) -> DiscoverReport {
    let nvml = Nvml::open();
    let nvml_pids = nvml.as_ref().map(|n| n.compute_pids()).unwrap_or_default();

    let mut all_ppid: HashMap<u32, u32> = HashMap::new();
    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    if let Ok(rd) = fs::read_dir("/proc") {
        for entry in rd.flatten() {
            if let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() {
                if let Some(ppid) = read_ppid(pid) {
                    all_ppid.insert(pid, ppid);
                    children.entry(ppid).or_default().push(pid);
                }
            }
        }
    }

    let target_pids: Vec<u32> = if let Some(root) = root_pid {
        let mut set = HashSet::new();
        let mut stack = vec![root];
        while let Some(p) = stack.pop() {
            if set.insert(p) {
                if let Some(ch) = children.get(&p) {
                    stack.extend(ch.iter().copied());
                }
            }
        }
        let mut v: Vec<u32> = set.into_iter().collect();
        v.sort_unstable();
        v
    } else {
        let mut set: HashSet<u32> = nvml_pids.keys().copied().collect();
        // Also include any process with an active cprof agent socket!
        if let Ok(rd) = fs::read_dir("/tmp") {
            for e in rd.flatten() {
                let name = e.file_name().to_string_lossy().into_owned();
                if let Some(rest) = name.strip_prefix("cprof-agent-").and_then(|s| s.strip_suffix(".sock")) {
                    if let Ok(pid) = rest.parse::<u32>() {
                        if all_ppid.contains_key(&pid) {
                            set.insert(pid);
                        }
                    }
                }
            }
        }
        let mut v: Vec<u32> = set.into_iter().collect();
        v.sort_unstable();
        v
    };

    let mut processes = Vec::new();
    for pid in target_pids {
        let cmdline = read_cmdline(pid);
        if cmdline.is_empty() {
            continue;
        }
        let gpu_indices = nvml_pids.get(&pid).cloned().unwrap_or_default();
        let has_cuda = !gpu_indices.is_empty() || maps_contain_cuda(pid);
        let sock = agent_socket_path(pid);
        let has_agent = sock.exists();
        processes.push(DiscoveredProcess {
            pid,
            ppid: *all_ppid.get(&pid).unwrap_or(&0),
            role: classify_role(&cmdline, has_cuda),
            cmdline,
            has_cuda_context: has_cuda,
            has_cprof_agent: has_agent,
            agent_socket: if has_agent {
                Some(sock.display().to_string())
            } else {
                None
            },
            gpu_indices,
        });
    }

    DiscoverReport {
        schema_version: SCHEMA_VERSION.to_string(),
        root_pid,
        processes,
        warnings: Vec::new(),
    }
}

fn proc_children_supported() -> bool {
    let self_pid = std::process::id();
    Path::new(&format!("/proc/{}/task/{}/children", self_pid, self_pid)).exists()
}

fn direct_children_via_task(pid: u32) -> Vec<u32> {
    let mut out = Vec::new();
    // Read EVERY thread under /proc/<pid>/task/*/children so children spawned by
    // non-main threads (ThreadPoolExecutor, torch.multiprocessing helpers, etc.) are never missed!
    let task_dir = format!("/proc/{}/task", pid);
    if let Ok(rd) = fs::read_dir(&task_dir) {
        for entry in rd.flatten() {
            let children_path = entry.path().join("children");
            if let Ok(text) = fs::read_to_string(children_path) {
                for tok in text.split_whitespace() {
                    if let Ok(cpid) = tok.parse::<u32>() {
                        out.push(cpid);
                    }
                }
            }
        }
    }
    out
}

fn descendant_pids_full_scan(root_pid: u32) -> Vec<u32> {
    let mut children: HashMap<u32, Vec<u32>> = HashMap::new();
    if let Ok(rd) = fs::read_dir("/proc") {
        for entry in rd.flatten() {
            if let Ok(pid) = entry.file_name().to_string_lossy().parse::<u32>() {
                if let Some(ppid) = read_ppid(pid) {
                    children.entry(ppid).or_default().push(pid);
                }
            }
        }
    }
    let mut visited = HashSet::new();
    let mut stack = vec![root_pid];
    while let Some(p) = stack.pop() {
        if visited.insert(p) {
            if let Some(ch) = children.get(&p) {
                stack.extend(ch.iter().copied());
            }
        }
    }
    let mut out: Vec<u32> = visited.into_iter().collect();
    out.sort_unstable();
    out
}

pub fn descendant_pids(root_pid: u32) -> Vec<u32> {
    if !proc_children_supported() {
        return descendant_pids_full_scan(root_pid);
    }
    let mut visited = HashSet::new();
    let mut stack = vec![root_pid];
    while let Some(p) = stack.pop() {
        if visited.insert(p) {
            for cpid in direct_children_via_task(p) {
                if !visited.contains(&cpid) {
                    stack.push(cpid);
                }
            }
        }
    }
    let mut out: Vec<u32> = visited.into_iter().collect();
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descendant_pids_finds_spawned_child_via_task_children() {
        let mut child = std::process::Command::new("sleep")
            .arg("2")
            .spawn()
            .expect("spawn sleep");
        let cpid = child.id();
        let tree = descendant_pids(std::process::id());
        let _ = child.kill();
        let _ = child.wait();
        assert!(tree.contains(&std::process::id()));
        assert!(tree.contains(&cpid), "expected child {} in {:?}", cpid, tree);
    }
}
