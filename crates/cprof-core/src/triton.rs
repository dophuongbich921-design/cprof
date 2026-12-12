//! Automatic Triton & TorchInductor source cache resolver with launch-variant disambiguation.
//!
//! Disambiguates multiple compiled variants of the same kernel name (e.g., 4-warp vs 8-warp)
//! using observed `block_threads = block_x * block_y * block_z` matched against `num_warps * warp_size`,
//! and recursively scans TorchInductor's nested `triton/<dev>/<hash>/` cache layout.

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
        let p = PathBuf::from(&home).join(".triton").join("cache");
        if p.is_dir() && !dirs.contains(&p) {
            dirs.push(p);
        }
    }
    // Also scan TorchInductor's nested triton cache (`/tmp/torchinductor_<user>/triton/...`)!
    for idir in default_inductor_cache_dirs() {
        let tp = idir.join("triton");
        if tp.is_dir() && !dirs.contains(&tp) {
            dirs.push(tp);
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
    let primary_re = Regex::new(r#"#loc\s*=\s*loc\("([^"]+\.py)":(\d+):\d+\)"#).ok()?;
    if let Some(cap) = primary_re.captures(ttir_text) {
        if let Ok(ln) = cap[2].parse::<u32>() {
            return Some((cap[1].to_string(), ln));
        }
    }
    let re = Regex::new(r#"#loc\d*\s*=\s*loc\("([^"]+\.py)":(\d+):\d+\)"#).ok()?;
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

#[derive(Debug, Clone)]
struct CacheCandidate {
    mtime: SystemTime,
    cache_dir: PathBuf,
    source_file: Option<String>,
    source_line: Option<u32>,
    ttir_path: Option<String>,
    ptx_path: Option<String>,
    triton_source_path: Option<String>,
    num_warps: Option<u32>,
    warp_size: u32,
    num_stages: Option<u32>,
    shared_bytes: Option<u64>,
    arch: Option<String>,
}

fn dir_mtime(path: &Path) -> SystemTime {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .unwrap_or(SystemTime::UNIX_EPOCH)
}

fn load_candidate(cdir: &Path, kname: &str) -> CacheCandidate {
    let ttir = cdir.join(format!("{}.ttir", kname));
    let ptx = cdir.join(format!("{}.ptx", kname));
    let src = cdir.join(format!("{}.source", kname));
    let meta_p = cdir.join(format!("{}.json", kname));

    let mtime = dir_mtime(if meta_p.exists() { &meta_p } else { &ttir });
    let mut source_file = None;
    let mut source_line = None;
    if ttir.exists() {
        if let Ok(txt) = fs::read_to_string(&ttir) {
            if let Some((f, l)) = parse_ttir_primary_loc(&txt) {
                source_file = Some(f);
                source_line = Some(l);
            }
        }
    }

    let mut num_warps = None;
    let mut warp_size = 32u32;
    let mut num_stages = None;
    let mut shared_bytes = None;
    let mut arch = None;
    if let Ok(txt) = fs::read_to_string(&meta_p) {
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&txt) {
            num_warps = v.get("num_warps").and_then(|x| x.as_u64()).map(|x| x as u32);
            if let Some(ws) = v.get("warp_size").and_then(|x| x.as_u64()) {
                if ws > 0 {
                    warp_size = ws as u32;
                }
            }
            num_stages = v.get("num_stages").and_then(|x| x.as_u64()).map(|x| x as u32);
            shared_bytes = v.get("shared").and_then(|x| x.as_u64());
            arch = v
                .pointer("/target/arch")
                .map(|x| x.to_string().trim_matches('"').to_string());
        }
    }

    CacheCandidate {
        mtime,
        cache_dir: cdir.to_path_buf(),
        source_file,
        source_line,
        ttir_path: ttir.exists().then(|| ttir.display().to_string()),
        ptx_path: ptx.exists().then(|| ptx.display().to_string()),
        triton_source_path: src.exists().then(|| src.display().to_string()),
        num_warps,
        warp_size,
        num_stages,
        shared_bytes,
        arch,
    }
}

fn scan_triton_dir_recursive(
    dir: &Path,
    depth: usize,
    targets: &HashSet<&str>,
    out: &mut HashMap<String, Vec<CacheCandidate>>,
) {
    if depth > 3 {
        return;
    }
    let mut matched_here = false;
    for &kname in targets {
        let json_p = dir.join(format!("{}.json", kname));
        let ttir_p = dir.join(format!("{}.ttir", kname));
        if json_p.exists() || ttir_p.exists() {
            out.entry(kname.to_string())
                .or_default()
                .push(load_candidate(dir, kname));
            matched_here = true;
        }
    }
    if matched_here || depth == 3 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    for entry in rd.flatten() {
        let p = entry.path();
        if p.is_dir() {
            scan_triton_dir_recursive(&p, depth + 1, targets, out);
        }
    }
}

pub fn resolve_triton_variants(
    targets: &[(String, u32)],
    triton_dirs: &[PathBuf],
    inductor_dirs: &[PathBuf],
) -> HashMap<(String, u32), TritonSourceInfo> {
    let target_names: HashSet<&str> = targets
        .iter()
        .map(|(n, _)| n.as_str())
        .filter(|n| is_potential_triton_kernel(n))
        .collect();
    if target_names.is_empty() {
        return HashMap::new();
    }

    let mut all_candidates: HashMap<String, Vec<CacheCandidate>> = HashMap::new();
    for root in triton_dirs {
        scan_triton_dir_recursive(root, 0, &target_names, &mut all_candidates);
    }

    let mut inductor_py_map: HashMap<String, PathBuf> = HashMap::new();
    let inductor_targets: Vec<&str> = target_names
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
                if !sp.is_dir() || sp.file_name().and_then(|s| s.to_str()) == Some("triton") {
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

    let mut unique_pairs: HashSet<(String, u32)> = HashSet::new();
    for (n, bt) in targets {
        if is_potential_triton_kernel(n) {
            unique_pairs.insert((n.clone(), *bt));
        }
    }

    let mut resolved = HashMap::new();
    for (kname, block_threads) in unique_pairs {
        let cands = all_candidates.get(&kname).cloned().unwrap_or_default();
        let ind_py = inductor_py_map.get(&kname).cloned();
        let parsed_ind = parse_inductor_name(&kname);

        if cands.is_empty() && ind_py.is_none() && parsed_ind.is_none() {
            continue;
        }

        let mut matched: Vec<CacheCandidate> = if block_threads > 0 {
            cands
                .iter()
                .filter(|c| {
                    c.num_warps
                        .map(|w| w.saturating_mul(c.warp_size) == block_threads)
                        .unwrap_or(false)
                })
                .cloned()
                .collect()
        } else {
            cands.clone()
        };

        if matched.is_empty() && !cands.is_empty() {
            matched = cands.clone();
        }
        matched.sort_by(|a, b| b.mtime.cmp(&a.mtime));

        let distinct_warps: HashSet<u32> = matched.iter().filter_map(|c| c.num_warps).collect();
        let distinct_stages: HashSet<u32> = matched.iter().filter_map(|c| c.num_stages).collect();
        let distinct_files: HashSet<&str> = matched
            .iter()
            .filter_map(|c| c.source_file.as_deref())
            .collect();

        let ambiguous = distinct_warps.len() > 1 || distinct_stages.len() > 1 || distinct_files.len() > 1;

        let primary = matched.first();
        let mut source_file = if distinct_files.len() <= 1 {
            primary.and_then(|c| c.source_file.clone())
        } else {
            None
        };
        let source_line = if distinct_files.len() <= 1 {
            primary.and_then(|c| c.source_line)
        } else {
            None
        };
        let num_warps = if distinct_warps.len() == 1 {
            distinct_warps.into_iter().next()
        } else {
            None
        };
        let num_stages = if distinct_stages.len() == 1 {
            distinct_stages.into_iter().next()
        } else {
            None
        };

        let mut inductor_py_path = ind_py.map(|p| p.display().to_string());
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
            (kname.clone(), block_threads),
            TritonSourceInfo {
                kernel_name: kname,
                block_threads,
                ambiguous,
                source_file,
                source_line,
                cache_dir: primary.map(|c| c.cache_dir.display().to_string()),
                ttir_path: primary.and_then(|c| c.ttir_path.clone()),
                ptx_path: primary.and_then(|c| c.ptx_path.clone()),
                triton_source_path: primary.and_then(|c| c.triton_source_path.clone()),
                inductor_py_path,
                inductor_kind,
                fused_ops,
                num_warps,
                num_stages,
                shared_bytes: if !ambiguous { primary.and_then(|c| c.shared_bytes) } else { None },
                arch: primary.and_then(|c| c.arch.clone()),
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
    fn disambiguates_4warp_and_8warp_variants_of_same_kernel() {
        let tmp = std::env::temp_dir().join(format!("cprof_triton_var_{}", std::process::id()));
        let d4 = tmp.join("hash_4w");
        let d8 = tmp.join("hash_8w");
        fs::create_dir_all(&d4).unwrap();
        fs::create_dir_all(&d8).unwrap();

        fs::write(
            d4.join("my_kernel.json"),
            r#"{"num_warps": 4, "num_stages": 2, "warp_size": 32, "shared": 0, "target": {"arch": 89}}"#,
        ).unwrap();
        fs::write(d4.join("my_kernel.ttir"), r#"#loc = loc("/ws/op.py":10:0)"#).unwrap();

        fs::write(
            d8.join("my_kernel.json"),
            r#"{"num_warps": 8, "num_stages": 3, "warp_size": 32, "shared": 4096, "target": {"arch": 89}}"#,
        ).unwrap();
        fs::write(d8.join("my_kernel.ttir"), r#"#loc = loc("/ws/op.py":10:0)"#).unwrap();

        let res = resolve_triton_variants(
            &[("my_kernel".to_string(), 128), ("my_kernel".to_string(), 256)],
            &[tmp.clone()],
            &[],
        );
        let v4 = res.get(&("my_kernel".to_string(), 128)).unwrap();
        let v8 = res.get(&("my_kernel".to_string(), 256)).unwrap();
        assert_eq!(v4.num_warps, Some(4));
        assert_eq!(v4.num_stages, Some(2));
        assert!(!v4.ambiguous);
        assert_eq!(v8.num_warps, Some(8));
        assert_eq!(v8.num_stages, Some(3));
        assert!(!v8.ambiguous);

        fs::remove_dir_all(&tmp).ok();
    }

    #[test]
    fn marks_conflicting_stages_with_same_warps_ambiguous() {
        let tmp = std::env::temp_dir().join(format!("cprof_triton_amb_{}", std::process::id()));
        let a = tmp.join("triton/0/hash_s2");
        let b = tmp.join("triton/0/hash_s3");
        fs::create_dir_all(&a).unwrap();
        fs::create_dir_all(&b).unwrap();

        fs::write(a.join("k.json"), r#"{"num_warps": 4, "num_stages": 2, "warp_size": 32}"#).unwrap();
        fs::write(b.join("k.json"), r#"{"num_warps": 4, "num_stages": 3, "warp_size": 32}"#).unwrap();

        let res = resolve_triton_variants(&[("k".to_string(), 128)], &[tmp.join("triton")], &[]);
        let info = res.get(&("k".to_string(), 128)).unwrap();
        assert!(info.ambiguous);
        assert_eq!(info.num_warps, Some(4));
        assert_eq!(info.num_stages, None);

        fs::remove_dir_all(&tmp).ok();
    }
}
