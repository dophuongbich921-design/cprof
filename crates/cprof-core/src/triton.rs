//! Automatic Triton & TorchInductor source cache resolver.
//!
//! Maps CUDA kernel names (both custom `@triton.jit` kernels and `torch.compile`
//! Inductor `triton_<kind>_fused_*` kernels) back to:
//!   - Exact user/generated Python `source_file:source_line` (via `.ttir` `#loc` metadata)
//!   - `.ttir`, `.ptx`, `.source`, and Inductor `.py` file paths
//!   - Triton compile config (`num_warps`, `num_stages`, `shared_bytes`, `arch`)
//!   - TorchInductor metadata (`inductor_kind`, `fused_ops`, `num_load`, `num_reduction`)

use cprof_protocol::TritonSourceInfo;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

pub fn default_triton_cache_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(d) = std::env::var("TRITON_CACHE_DIR") {
        let p = PathBuf::from(d);
        if p.is_dir() {
            dirs.push(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = PathBuf::from(home).join(".triton").join("cache");
        if p.is_dir() && !dirs.contains(&p) {
            dirs.push(p);
        }
    }
    dirs
}

pub fn default_inductor_cache_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(d) = std::env::var("TORCHINDUCTOR_CACHE_DIR") {
        let p = PathBuf::from(d);
        if p.is_dir() {
            dirs.push(p);
        }
    }
    let user = std::env::var("USER").unwrap_or_default();
    if !user.is_empty() {
        let tmp_p = PathBuf::from(format!("/tmp/torchinductor_{}", user));
        if tmp_p.is_dir() && !dirs.contains(&tmp_p) {
            dirs.push(tmp_p);
        }
        if let Ok(home) = std::env::var("HOME") {
            let home_p = PathBuf::from(home).join(format!("torchinductor_{}", user));
            if home_p.is_dir() && !dirs.contains(&home_p) {
                dirs.push(home_p);
            }
        }
    }
    dirs
}

pub fn is_potential_triton_kernel(raw_name: &str) -> bool {
    if raw_name.is_empty()
        || raw_name.starts_with("_ZN")
        || raw_name.starts_with("_Z")
        || raw_name.starts_with("ampere_")
        || raw_name.starts_with("sm80_")
        || raw_name.starts_with("sm90_")
        || raw_name.starts_with("volta_")
        || raw_name.starts_with("turing_")
        || raw_name.starts_with("nvjet_")
        || raw_name.starts_with("cutlass_")
        || raw_name.starts_with("cublas")
        || raw_name.starts_with("nccl")
        || raw_name == "<unknown>"
    {
        return false;
    }
    raw_name
        .chars()
        .all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub fn parse_inductor_name(name: &str) -> Option<(String, Vec<String>)> {
    let rest = name.strip_prefix("triton_")?;
    let (kind_short, after_kind) = rest.split_once("_fused_")?;
    let kind = match kind_short {
        "poi" => "pointwise",
        "per" => "persistent_reduction",
        "red" => "reduction",
        "tem" => "template",
        other => other,
    };
    let ops_str = match after_kind.rsplit_once('_') {
        Some((head, tail)) if !tail.is_empty() && tail.chars().all(|c| c.is_ascii_digit()) => head,
        _ => after_kind,
    };
    let ops: Vec<String> = ops_str
        .split('_')
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect();
    Some((kind.to_string(), ops))
}

pub fn parse_ttir_primary_loc(ttir_text: &str) -> Option<(String, u32)> {
    let re = Regex::new(r#"#loc\d*\s*=\s*loc\("([^"]+\.py)":(\d+):\d+\)"#).ok()?;
    // Prefer `#loc = loc(...)` (function definition line), else first `.py` loc
    let primary_re = Regex::new(r#"#loc\s*=\s*loc\("([^"]+\.py)":(\d+):\d+\)"#).ok()?;
    if let Some(cap) = primary_re.captures(ttir_text) {
        if let Ok(ln) = cap[2].parse::<u32>() {
            return Some((cap[1].to_string(), ln));
        }
    }
    for line in ttir_text.lines().rev().take(200) {
        if let Some(cap) = re.captures(line) {
            if let Ok(ln) = cap[2].parse::<u32>() {
                return Some((cap[1].to_string(), ln));
            }
        }
    }
    if let Some(cap) = re.captures(ttir_text) {
        if let Ok(ln) = cap[2].parse::<u32>() {
            return Some((cap[1].to_string(), ln));
        }
    }
    None
}

fn parse_inductor_py_meta(py_text: &str) -> (Option<u32>, Option<u32>, Option<String>) {
    let num_load = Regex::new(r"'num_load':\s*(\d+)")
        .ok()
        .and_then(|re| re.captures(py_text))
        .and_then(|c| c[1].parse::<u32>().ok());
    let num_reduction = Regex::new(r"'num_reduction':\s*(\d+)")
        .ok()
        .and_then(|re| re.captures(py_text))
        .and_then(|c| c[1].parse::<u32>().ok());
    let grid_type = Regex::new(r"'grid_type':\s*'([^']+)'")
        .ok()
        .and_then(|re| re.captures(py_text))
        .map(|c| c[1].to_string());
    (num_load, num_reduction, grid_type)
}

fn dir_mtime(path: &Path) -> SystemTime {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

pub fn resolve_triton_kernels(
    kernel_names: &[String],
    triton_dirs: &[PathBuf],
    inductor_dirs: &[PathBuf],
) -> HashMap<String, TritonSourceInfo> {
    let targets: HashSet<&str> = kernel_names
        .iter()
        .map(|s| s.as_str())
        .filter(|s| is_potential_triton_kernel(s))
        .collect();
    if targets.is_empty() {
        return HashMap::new();
    }

    let mut best_match: HashMap<String, (SystemTime, PathBuf)> = HashMap::new();

    for root in triton_dirs {
        let Ok(rd) = fs::read_dir(root) else {
            continue;
        };
        for entry in rd.flatten() {
            let subdir = entry.path();
            if !subdir.is_dir() {
                continue;
            }
            for &kname in &targets {
                let json_p = subdir.join(format!("{}.json", kname));
                let ttir_p = subdir.join(format!("{}.ttir", kname));
                if json_p.exists() || ttir_p.exists() {
                    let mtime = dir_mtime(if json_p.exists() { &json_p } else { &ttir_p });
                    let replace = best_match
                        .get(kname)
                        .map(|(prev_t, _)| mtime > *prev_t)
                        .unwrap_or(true);
                    if replace {
                        best_match.insert(kname.to_string(), (mtime, subdir.clone()));
                    }
                }
            }
        }
    }

    let mut inductor_py_map: HashMap<String, PathBuf> = HashMap::new();
    let inductor_targets: Vec<&str> = targets
        .iter()
        .copied()
        .filter(|n| n.starts_with("triton_"))
        .collect();
    if !inductor_targets.is_empty() {
        for idir in inductor_dirs {
            let Ok(shards) = fs::read_dir(idir) else {
                continue;
            };
            for shard in shards.flatten() {
                let sp = shard.path();
                if !sp.is_dir() {
                    continue;
                }
                let Ok(files) = fs::read_dir(&sp) else {
                    continue;
                };
                for f in files.flatten() {
                    let fp = f.path();
                    if fp.extension().and_then(|e| e.to_str()) != Some("py") {
                        continue;
                    }
                    if let Ok(content) = fs::read_to_string(&fp) {
                        for &t in &inductor_targets {
                            if content.contains(&format!("def {}(", t)) {
                                inductor_py_map.entry(t.to_string()).or_insert_with(|| fp.clone());
                            }
                        }
                    }
                }
            }
        }
    }

    let mut resolved = HashMap::new();
    for &kname in &targets {
        let cache_dir = best_match.get(kname).map(|(_, d)| d.clone());
        let ind_py = inductor_py_map.get(kname).cloned();
        let parsed_ind = parse_inductor_name(kname);

        if cache_dir.is_none() && ind_py.is_none() && parsed_ind.is_none() {
            continue;
        }

        let mut source_file: Option<String> = None;
        let mut source_line: Option<u32> = None;
        let mut ttir_path: Option<String> = None;
        let mut ptx_path: Option<String> = None;
        let mut triton_source_path: Option<String> = None;
        let mut num_warps: Option<u32> = None;
        let mut num_stages: Option<u32> = None;
        let mut shared_bytes: Option<u64> = None;
        let mut arch: Option<String> = None;

        if let Some(ref cdir) = cache_dir {
            let ttir = cdir.join(format!("{}.ttir", kname));
            if ttir.exists() {
                ttir_path = Some(ttir.display().to_string());
                if let Ok(txt) = fs::read_to_string(&ttir) {
                    if let Some((f, l)) = parse_ttir_primary_loc(&txt) {
                        source_file = Some(f);
                        source_line = Some(l);
                    }
                }
            }
            let ptx = cdir.join(format!("{}.ptx", kname));
            if ptx.exists() {
                ptx_path = Some(ptx.display().to_string());
            }
            let src = cdir.join(format!("{}.source", kname));
            if src.exists() {
                triton_source_path = Some(src.display().to_string());
            }
            let meta_p = cdir.join(format!("{}.json", kname));
            if let Ok(txt) = fs::read_to_string(&meta_p) {
                if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
                    num_warps = v.get("num_warps").and_then(|x| x.as_u64()).map(|x| x as u32);
                    num_stages = v.get("num_stages").and_then(|x| x.as_u64()).map(|x| x as u32);
                    shared_bytes = v.get("shared").and_then(|x| x.as_u64());
                    arch = v
                        .pointer("/target/arch")
                        .map(|x| x.to_string().trim_matches('"').to_string());
                }
            }
        }

        let mut inductor_py_path: Option<String> = ind_py.map(|p| p.display().to_string());
        if inductor_py_path.is_none() {
            if let Some(ref sf) = source_file {
                if sf.contains("torchinductor") {
                    inductor_py_path = Some(sf.clone());
                }
            }
        }

        let mut num_load = None;
        let mut num_reduction = None;
        let mut grid_type = None;
        if let Some(ref py_path) = inductor_py_path {
            if let Ok(py_txt) = fs::read_to_string(py_path) {
                let (nl, nr, gt) = parse_inductor_py_meta(&py_txt);
                num_load = nl;
                num_reduction = nr;
                grid_type = gt;
                if source_file.is_none() {
                    source_file = Some(py_path.clone());
                }
            }
        }

        let (inductor_kind, fused_ops) = match parsed_ind {
            Some((k, ops)) => (Some(k), ops),
            None => (None, Vec::new()),
        };

        resolved.insert(
            kname.to_string(),
            TritonSourceInfo {
                kernel_name: kname.to_string(),
                source_file,
                source_line,
                cache_dir: cache_dir.map(|d| d.display().to_string()),
                ttir_path,
                ptx_path,
                triton_source_path,
                inductor_py_path,
                inductor_kind,
                fused_ops,
                num_warps,
                num_stages,
                shared_bytes,
                arch,
                num_load,
                num_reduction,
                grid_type,
            },
        );
    }

    resolved
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_ttir_primary_location() {
        let sample = r#"
module {
  tt.func public @my_rmsnorm_kernel(%arg0: !tt.ptr<f16>) {
    tt.return loc(#loc1)
  } loc(#loc)
}
#loc = loc("/home/user/models/rmsnorm.py":42:0)
#loc1 = loc("/home/user/models/rmsnorm.py":58:4)
"#;
        let (file, line) = parse_ttir_primary_loc(sample).unwrap();
        assert_eq!(file, "/home/user/models/rmsnorm.py");
        assert_eq!(line, 42);
    }

    #[test]
    fn parses_inductor_kernel_name() {
        let (kind, ops) = parse_inductor_name("triton_per_fused_native_layer_norm_relu_0").unwrap();
        assert_eq!(kind, "persistent_reduction");
        assert!(ops.contains(&"relu".to_string()));
        assert!(ops.contains(&"norm".to_string()));
    }

    #[test]
    fn resolves_synthetic_triton_cache_dir() {
        let tmp = std::env::temp_dir().join(format!("cprof_triton_test_{}", std::process::id()));
        let kdir = tmp.join("hash_abc123");
        fs::create_dir_all(&kdir).unwrap();
        fs::write(
            kdir.join("fused_rmsnorm_kernel.json"),
            r#"{"num_warps": 8, "num_stages": 3, "shared": 4096, "target": {"arch": 89}}"#,
        )
        .unwrap();
        fs::write(
            kdir.join("fused_rmsnorm_kernel.ttir"),
            r#"#loc = loc("/workspace/ops/rmsnorm.py":18:0)"#,
        )
        .unwrap();
        fs::write(kdir.join("fused_rmsnorm_kernel.ptx"), ".version 8.0\n").unwrap();

        let res = resolve_triton_kernels(
            &["fused_rmsnorm_kernel".to_string(), "_ZN7cutlass7Kernel2E".to_string()],
            &[tmp.clone()],
            &[],
        );
        assert_eq!(res.len(), 1);
        let info = res.get("fused_rmsnorm_kernel").unwrap();
        assert_eq!(info.source_file.as_deref(), Some("/workspace/ops/rmsnorm.py"));
        assert_eq!(info.source_line, Some(18));
        assert_eq!(info.num_warps, Some(8));
        assert_eq!(info.num_stages, Some(3));
        assert_eq!(info.shared_bytes, Some(4096));
        assert!(info.ptx_path.is_some());

        fs::remove_dir_all(&tmp).ok();
    }
}
