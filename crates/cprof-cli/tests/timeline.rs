use cprof_store::*;
use serde_json::Value;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

struct Fixture(PathBuf);

impl Fixture {
    fn new(test: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("cprof-{test}-{}", std::process::id()));
        fs::create_dir(&dir).unwrap();
        let mut store = TraceStore::create(dir.join("test.db")).unwrap();
        let start = 23_751_647_300_638_619;
        let kernel = StoredEvent {
            kind: EVENT_KERNEL,
            pid: 41,
            seq: 1,
            start_ns: start,
            end_ns: start + 1001,
            name_id: 1,
            correlation_id: 12,
            context_id: 1,
            stream_id: 7,
            graph_id: 9,
            graph_node_id: u64::MAX,
            ..Default::default()
        };
        store
            .insert_strings(41, &[(1, "ncclAllReduce".into()), (2, "train.py:1".into())])
            .unwrap();
        store
            .insert_strings(42, &[(1, "gemm</script><script>bad()</script>".into())])
            .unwrap();
        store
            .insert_events(&[
                kernel.clone(),
                StoredEvent {
                    pid: 42,
                    start_ns: start + 17,
                    ..kernel.clone()
                },
                StoredEvent {
                    seq: 2,
                    context_id: 2,
                    ..kernel.clone()
                },
                StoredEvent {
                    seq: 3,
                    device_id: 1,
                    ..kernel.clone()
                },
                StoredEvent {
                    seq: 4,
                    start_ns: start + 100,
                    end_ns: start + 2000,
                    ..kernel.clone()
                },
                StoredEvent {
                    seq: 5,
                    kind: EVENT_SYNC,
                    tid: 7,
                    name_id: 0,
                    stack_id: 2,
                    ..kernel.clone()
                },
                StoredEvent {
                    seq: 6,
                    kind: EVENT_MEMCPY_P2P,
                    context_id: 8,
                    bytes: 512,
                    name_id: 0,
                    ..kernel.clone()
                },
                StoredEvent {
                    seq: 7,
                    end_ns: start - 1,
                    ..kernel
                },
            ])
            .unwrap();
        store
            .insert_trigger(&StoredTrigger {
                fired: true,
                kind: "gpu_idle_gap".into(),
                trigger_pid: 42,
                trigger_ts_ns: start + 10,
                pre_ns: 100,
                post_ns: 100,
            })
            .unwrap();
        Self(dir)
    }

    fn run(&self, subcommand: &str, args: &[&str]) -> Value {
        let result = Command::new(env!("CARGO_BIN_EXE_cprof"))
            .current_dir(&self.0)
            .args([subcommand, "test.db"])
            .args(args)
            .output()
            .unwrap();
        assert!(
            result.status.success(),
            "{}",
            String::from_utf8_lossy(&result.stderr)
        );
        serde_json::from_slice(&result.stdout).unwrap()
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

#[test]
fn chrome_keeps_clocks_ids_and_overlaps_separate() {
    let fixture = Fixture::new("chrome");
    let report = fixture.run("export", &["--format", "chrome", "--out", "result.json"]);
    assert_eq!(report["skipped_events"], 1);
    let output: Value =
        serde_json::from_slice(&fs::read(fixture.0.join("result.json")).unwrap()).unwrap();
    let events = output["traceEvents"].as_array().unwrap();
    let slices: Vec<_> = events.iter().filter(|event| event["ph"] == "X").collect();
    assert_eq!(slices.len(), 7);
    let tracks: std::collections::HashSet<_> = slices.iter().map(|event| &event["tid"]).collect();
    assert_eq!(tracks.len(), 7);
    assert_eq!(slices[0]["ts"], 0.0);
    assert_eq!(slices[0]["dur"], 1.001);
    assert_eq!(slices[0]["cat"], "comm");
    assert_eq!(slices[0]["args"]["graph_node_id"], u64::MAX.to_string());
    let other = slices.iter().find(|event| event["pid"] == 42).unwrap();
    assert_eq!(other["ts"], 0.017);
    assert_eq!(other["name"], "gemm</script><script>bad()</script>");
    assert!(slices
        .iter()
        .any(|event| event["args"]["python_stack"] == "train.py:1"));
    assert!(slices
        .iter()
        .any(|event| event["args"]["dst_device_id"] == 8 && event["args"]["bytes"] == 512));
    assert!(events
        .iter()
        .any(|event| event["ph"] == "i" && event["ts"] == 0.01));
}

#[test]
fn standalone_view_escapes_untrusted_symbols() {
    let fixture = Fixture::new("timeline");
    let report = fixture.run("timeline", &[]);
    assert_eq!(report["events"], 7);
    let html = fs::read_to_string(fixture.0.join("test.timeline.html")).unwrap();
    assert!(!html.contains("<script>bad()"));
    let data = html
        .split_once("application/json\">")
        .unwrap()
        .1
        .split_once("</script>")
        .unwrap()
        .0;
    let trace: Value = serde_json::from_str(data).unwrap();
    assert_eq!(trace["events"].as_array().unwrap().len(), 8);
    assert!(trace.to_string().contains("gemm</script>"));
}

#[test]
fn filters_pid_and_host_calls_and_handles_empty_results() {
    let fixture = Fixture::new("filters");
    let report = fixture.run("export", &["--pid", "41", "--gpu-only"]);
    assert_eq!(report["events"], 5);
    let output: Value =
        serde_json::from_slice(&fs::read(fixture.0.join("test.trace.json")).unwrap()).unwrap();
    assert!(output["traceEvents"]
        .as_array()
        .unwrap()
        .iter()
        .all(|entry| entry["pid"] == 41 && entry["cat"] != "sync"));
    let report = fixture.run("timeline", &["--pid", "99"]);
    assert_eq!(report["events"], 0);
    assert_eq!(report["tracks"], 0);
    let report = fixture.run("export", &["--format", "perfetto", "--pid", "42"]);
    assert_eq!(report["events"], 1);
    assert_eq!(report["tracks"], 2);
    assert!(fixture.0.join("test.pftrace").is_file());
}

#[test]
fn never_truncates_input() {
    let fixture = Fixture::new("overwrite");
    let db = fixture.0.join("test.db");
    let before = fs::read(&db).unwrap();
    let output = Command::new(env!("CARGO_BIN_EXE_cprof"))
        .current_dir(&fixture.0)
        .args(["export", "test.db", "--out", "./test.db"])
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert_eq!(before, fs::read(db).unwrap());
}
