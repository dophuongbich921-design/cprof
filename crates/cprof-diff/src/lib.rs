use anyhow::Result;
use cprof_core::inspect::{
    classify_kernel, detect_steps, inspect_trace, percentile_f64, round2, round3, InspectOptions,
    DEFAULT_COMM_REGEX,
};
use cprof_protocol::*;
use cprof_store::*;
use regex::Regex;
use std::collections::{HashMap, HashSet};

struct XorShift64(u64);
impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        (self.next_u64() as usize) % bound
    }
}

/// Deterministic bootstrap 95% confidence interval for (median(after) - median(before)).
pub fn bootstrap_median_delta_ci95(before: &[f64], after: &[f64], iters: usize) -> [f64; 2] {
    if before.is_empty() || after.is_empty() {
        return [0.0, 0.0];
    }
    let mut rng = XorShift64(0xC0FFEE_CAFE_BEEF);
    let mut deltas = Vec::with_capacity(iters);
    let mut sb = vec![0.0; before.len()];
    let mut sa = vec![0.0; after.len()];
    for _ in 0..iters {
        for x in &mut sb {
            *x = before[rng.next_usize(before.len())];
        }
        for x in &mut sa {
            *x = after[rng.next_usize(after.len())];
        }
        sb.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        sa.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mb = percentile_f64(&sb, 50.0);
        let ma = percentile_f64(&sa, 50.0);
        deltas.push(ma - mb);
    }
    deltas.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    [
        round3(percentile_f64(&deltas, 2.5)),
        round3(percentile_f64(&deltas, 97.5)),
    ]
}

/// Two-sided Mann-Whitney U test p-value (normal approximation with continuity correction).
pub fn mann_whitney_p(before: &[f64], after: &[f64]) -> f64 {
    let n1 = before.len();
    let n2 = after.len();
    if n1 < 2 || n2 < 2 {
        return 1.0;
    }
    let mut combined: Vec<(f64, bool)> = Vec::with_capacity(n1 + n2);
    for &v in before {
        combined.push((v, false));
    }
    for &v in after {
        combined.push((v, true));
    }
    combined.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));

    let mut r1 = 0.0f64;
    let mut i = 0usize;
    while i < combined.len() {
        let mut j = i + 1;
        while j < combined.len() && (combined[j].0 - combined[i].0).abs() <= 1e-12 {
            j += 1;
        }
        let avg_rank = ((i + 1) + j) as f64 / 2.0;
        for k in i..j {
            if !combined[k].1 {
                r1 += avg_rank;
            }
        }
        i = j;
    }

    let n1f = n1 as f64;
    let n2f = n2 as f64;
    let u1 = r1 - n1f * (n1f + 1.0) / 2.0;
    let u2 = n1f * n2f - u1;
    let u = u1.min(u2);
    let mu = n1f * n2f / 2.0;
    let sigma = ((n1f * n2f * (n1f + n2f + 1.0)) / 12.0).sqrt();
    if sigma <= 1e-12 {
        return 1.0;
    }
    let z = ((u - mu).abs() - 0.5).max(0.0) / sigma;
    // Two-sided normal p-value via Abramowitz-Stegun erfc approximation
    let p = erfc_approx(z / std::f64::consts::SQRT_2);
    p.clamp(0.0, 1.0)
}

fn erfc_approx(x: f64) -> f64 {
    let z = x.abs();
    let t = 1.0 / (1.0 + 0.5 * z);
    let poly = -z * z
        - 1.26551223
        + t * (1.00002368
            + t * (0.37409196
                + t * (0.09678418
                    + t * (-0.18628806
                        + t * (0.27886807
                            + t * (-1.13520398
                                + t * (1.48851587
                                    + t * (-0.82215223 + t * 0.17087277))))))));
    let r = t * poly.exp();
    if x >= 0.0 { r } else { 2.0 - r }
}

fn median_sm_clock(health: &[StoredGpuHealth]) -> Option<(f64, bool)> {
    if health.is_empty() {
        return None;
    }
    let mut clocks: Vec<f64> = health.iter().map(|h| h.sm_clock_mhz as f64).collect();
    clocks.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let throttled = health.iter().any(|h| {
        !h.throttle_reasons.is_empty()
            && h.throttle_reasons != "none"
            && h.throttle_reasons != "gpu_idle"
    });
    Some((percentile_f64(&clocks, 50.0), throttled))
}

fn kernel_totals_ms(
    events: &[StoredEvent],
    strings: &HashMap<(u32, u32), (String, String)>,
    scale: f64,
) -> HashMap<String, f64> {
    let mut out = HashMap::new();
    for e in events.iter().filter(|e| e.kind == EVENT_KERNEL && e.end_ns >= e.start_ns) {
        let name = strings
            .get(&(e.pid, e.name_id))
            .map(|(_, d)| d.clone())
            .unwrap_or_else(|| "<unknown>".to_string());
        *out.entry(name).or_insert(0.0) += ((e.end_ns - e.start_ns) as f64 / 1e6) * scale;
    }
    out
}

pub fn diff_traces(before_path: &str, after_path: &str, comm_regex: Option<&str>) -> Result<DiffReport> {
    let comm_pat = comm_regex.unwrap_or(DEFAULT_COMM_REGEX).to_string();
    let _comm_re = Regex::new(&comm_pat).unwrap_or_else(|_| Regex::new(DEFAULT_COMM_REGEX).unwrap());

    let opts = InspectOptions {
        level: "l2".to_string(),
        budget_tokens: 10000,
        comm_regex: comm_pat,
        ..Default::default()
    };
    let ib = inspect_trace(before_path, &opts)?;
    let ia = inspect_trace(after_path, &opts)?;

    let sb = TraceStore::open_readonly(before_path)?;
    let sa = TraceStore::open_readonly(after_path)?;
    let str_b = sb.load_strings()?;
    let str_a = sa.load_strings()?;
    let ev_b = sb.load_events()?;
    let ev_a = sa.load_events()?;
    let health_b = sb.load_gpu_health()?;
    let health_a = sa.load_gpu_health()?;

    let (_, mut steps_b) = detect_steps(&ev_b, &str_b);
    let (_, mut steps_a) = detect_steps(&ev_a, &str_a);

    // Confounder checks
    let mut confounders = Vec::new();
    if ib.quality.dropped_events > 0 || ia.quality.dropped_events > 0 {
        confounders.push(format!(
            "DROPPED_EVENTS(before={}, after={})",
            ib.quality.dropped_events, ia.quality.dropped_events
        ));
    }
    if let (Some((cb, tb)), Some((ca, ta))) = (median_sm_clock(&health_b), median_sm_clock(&health_a)) {
        if cb > 0.0 && ((ca - cb).abs() / cb) > 0.05 {
            confounders.push(format!("SM_CLOCK_SHIFT(before={:.0}MHz, after={:.0}MHz)", cb, ca));
        }
        if tb || ta {
            confounders.push(format!("GPU_THROTTLED(before={}, after={})", tb, ta));
        }
    }

    // Choose comparison unit: per-step if both detected >= 3 steps, else per-window normalized
    let (unit, scale_b, scale_a, before_med, after_med, ci95, p_val) =
        if steps_b.len() >= 3 && steps_a.len() >= 3 {
            steps_b.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            steps_a.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mb = percentile_f64(&steps_b, 50.0);
            let ma = percentile_f64(&steps_a, 50.0);
            let ci = bootstrap_median_delta_ci95(&steps_b, &steps_a, 1000);
            let p = mann_whitney_p(&steps_b, &steps_a);
            (
                "step_ms".to_string(),
                1.0 / (steps_b.len() as f64),
                1.0 / (steps_a.len() as f64),
                mb,
                ma,
                Some(ci),
                Some((p * 10000.0).round() / 10000.0),
            )
        } else {
            // Single-window fallback (n=1): NEVER fabricate statistical CI or p-value!
            (
                "window_ms".to_string(),
                1.0,
                1.0,
                ib.time_budget.window_ms,
                ia.time_budget.window_ms,
                None,
                None,
            )
        };

    let speedup_x = if after_med > 1e-6 { before_med / after_med } else { 1.0 };
    let total_delta = after_med - before_med;

    // Delta Waterfall (normalized to same scale: per-step or per-window)
    let compute_delta = ia.time_budget.compute_ms * scale_a - ib.time_budget.compute_ms * scale_b;
    let comm_delta = ia.time_budget.comm_ms * scale_a - ib.time_budget.comm_ms * scale_b;
    let memcpy_delta = ia.time_budget.memcpy_ms * scale_a - ib.time_budget.memcpy_ms * scale_b;
    let host_gap_delta = ia.time_budget.gpu_idle_ms * scale_a - ib.time_budget.gpu_idle_ms * scale_b;
    let overlap_delta = total_delta - (compute_delta + comm_delta + memcpy_delta + host_gap_delta);
    let sync_delta = ia.time_budget.sync_stall_ms * scale_a - ib.time_budget.sync_stall_ms * scale_b;

    let waterfall = DeltaWaterfall {
        total_delta_ms: round3(total_delta),
        compute_delta_ms: round3(compute_delta),
        comm_delta_ms: round3(comm_delta),
        memcpy_delta_ms: round3(memcpy_delta),
        host_gap_delta_ms: round3(host_gap_delta),
        overlap_delta_ms: round3(overlap_delta),
    };

    // Kernel-level delta (full demangled names!)
    let km_b = kernel_totals_ms(&ev_b, &str_b, scale_b);
    let km_a = kernel_totals_ms(&ev_a, &str_a, scale_a);
    let all_names: HashSet<String> = km_b.keys().chain(km_a.keys()).cloned().collect();
    let mut deltas: Vec<KernelDelta> = all_names
        .into_iter()
        .map(|name| {
            let b = *km_b.get(&name).unwrap_or(&0.0);
            let a = *km_a.get(&name).unwrap_or(&0.0);
            let d = a - b;
            let pct = if b > 1e-6 { (d / b) * 100.0 } else if a > 0.0 { 100.0 } else { 0.0 };
            KernelDelta {
                name,
                before_ms: round3(b),
                after_ms: round3(a),
                delta_ms: round3(d),
                pct_change: round2(pct),
            }
        })
        .collect();

    let mut improvements: Vec<KernelDelta> = deltas.iter().filter(|d| d.delta_ms < -0.001).cloned().collect();
    improvements.sort_by(|a, b| a.delta_ms.partial_cmp(&b.delta_ms).unwrap_or(std::cmp::Ordering::Equal));
    improvements.truncate(8);

    deltas.retain(|d| d.delta_ms > 0.001);
    deltas.sort_by(|a, b| b.delta_ms.partial_cmp(&a.delta_ms).unwrap_or(std::cmp::Ordering::Equal));
    deltas.truncate(8);
    let regressions = deltas;

    let significant = match (unit.as_str(), p_val, ci95) {
        ("step_ms", Some(p), Some(ci)) => p < 0.05 && (ci[0] > 0.0 || ci[1] < 0.0),
        _ => false,
    };

    let rel_change = total_delta.abs() / before_med.max(1e-6);
    let verdict = if !confounders.is_empty() {
        "CONFOUNDED"
    } else if unit != "step_ms" {
        // Honest non-statistical observation for single-window captures (n < 3 steps)
        if rel_change < 0.03 {
            "INSUFFICIENT_SAMPLES"
        } else if total_delta < 0.0 {
            "OBSERVED_FASTER"
        } else {
            "OBSERVED_SLOWER"
        }
    } else if !significant {
        "NO_SIGNIFICANT_CHANGE"
    } else if total_delta < 0.0 {
        "IMPROVED"
    } else {
        "REGRESSED"
    };

    let p_str = match p_val {
        Some(p) => format!("p={:.4}", p),
        None => "p=n/a (single window, need >=3 steps for significance)".to_string(),
    };
    let summary = format!(
        "{}: {:.3}ms -> {:.3}ms ({:.2}x, delta {:+.3}ms per {}, {}). Breakdown: compute {:+.3}ms, comm {:+.3}ms, memcpy {:+.3}ms, host_gap {:+.3}ms, sync {:+.3}ms.",
        verdict,
        before_med,
        after_med,
        speedup_x,
        total_delta,
        unit,
        p_str,
        waterfall.compute_delta_ms,
        waterfall.comm_delta_ms,
        waterfall.memcpy_delta_ms,
        waterfall.host_gap_delta_ms,
        round3(sync_delta)
    );

    let _ = classify_kernel; // keep re-export clean

    Ok(DiffReport {
        schema_version: SCHEMA_VERSION.to_string(),
        before_trace: before_path.to_string(),
        after_trace: after_path.to_string(),
        verdict: verdict.to_string(),
        confounders,
        stats: StatisticalTest {
            unit,
            n_before: steps_b.len().max(1),
            n_after: steps_a.len().max(1),
            before_median_ms: round3(before_med),
            after_median_ms: round3(after_med),
            speedup_x: round3(speedup_x),
            delta_ci95_ms: ci95,
            mann_whitney_p: p_val,
            statistically_significant: significant,
        },
        waterfall,
        top_improvements: improvements,
        top_regressions: regressions,
        sync_delta_ms: round3(sync_delta),
        summary,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_statistically_significant_improvement() {
        let before = vec![10.1, 10.2, 9.9, 10.0, 10.3, 10.1, 9.8, 10.2, 10.0, 10.1];
        let after = vec![6.0, 6.1, 5.9, 6.2, 6.0, 5.8, 6.1, 6.0, 5.9, 6.1];
        let ci = bootstrap_median_delta_ci95(&before, &after, 500);
        let p = mann_whitney_p(&before, &after);
        assert!(ci[1] < -3.0, "expected negative CI, got {:?}", ci);
        assert!(p < 0.001, "expected tiny p-value, got {}", p);
    }


    #[test]
    fn single_window_never_claims_statistical_significance() {
        let p1 = std::env::temp_dir().join(format!("cprof_diff_sw1_{}.db", std::process::id()));
        let p2 = std::env::temp_dir().join(format!("cprof_diff_sw2_{}.db", std::process::id()));
        let mut s1 = TraceStore::create(&p1).unwrap();
        s1.insert_strings(1, &[(1, "k_a".to_string())]).unwrap();
        s1.insert_events(&[StoredEvent {
            pid: 1, seq: 1, kind: EVENT_KERNEL, start_ns: 0, end_ns: 100_000_000,
            tid: 1, device_id: 0, context_id: 1, stream_id: 1, correlation_id: 1,
            name_id: 1, stack_id: 0, graph_id: 0, graph_node_id: 0, flags: 0, bytes: 0,
            grid: [1,1,1], block: [128,1,1], registers_per_thread: 32, copy_kind: 0,
            src_mem_kind: 0, dst_mem_kind: 0, static_shared_mem: 0, dynamic_shared_mem: 0,
            local_mem_per_thread: 0, api_cbid: 0,
        }]).unwrap();
        let mut s2 = TraceStore::create(&p2).unwrap();
        s2.insert_strings(1, &[(1, "k_a".to_string())]).unwrap();
        s2.insert_events(&[StoredEvent {
            pid: 1, seq: 1, kind: EVENT_KERNEL, start_ns: 0, end_ns: 50_000_000,
            tid: 1, device_id: 0, context_id: 1, stream_id: 1, correlation_id: 1,
            name_id: 1, stack_id: 0, graph_id: 0, graph_node_id: 0, flags: 0, bytes: 0,
            grid: [1,1,1], block: [128,1,1], registers_per_thread: 32, copy_kind: 0,
            src_mem_kind: 0, dst_mem_kind: 0, static_shared_mem: 0, dynamic_shared_mem: 0,
            local_mem_per_thread: 0, api_cbid: 0,
        }]).unwrap();
        let rep = diff_traces(p1.to_str().unwrap(), p2.to_str().unwrap(), None).unwrap();
        assert_eq!(rep.verdict, "OBSERVED_FASTER");
        assert!(!rep.stats.statistically_significant);
        assert!(rep.stats.mann_whitney_p.is_none());
        assert!(rep.stats.delta_ci95_ms.is_none());
        std::fs::remove_file(&p1).ok();
        std::fs::remove_file(&p2).ok();
    }

    #[test]
    fn rejects_noise_as_not_significant() {
        let before = vec![10.0, 10.2, 9.8, 10.1, 9.9, 10.3, 9.7, 10.0];
        let after = vec![10.1, 9.9, 10.0, 9.8, 10.2, 10.0, 9.9, 10.1];
        let p = mann_whitney_p(&before, &after);
        assert!(p > 0.2, "expected high p-value for noise, got {}", p);
    }
}
