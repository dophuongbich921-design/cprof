mod perfetto;

use anyhow::{ensure, Context, Result};
use clap::{Args, ValueEnum};
use cprof_core::inspect::{classify_kernel, DEFAULT_COMM_REGEX};
use cprof_protocol::SCHEMA_VERSION;
use cprof_store::*;
use regex::Regex;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;

#[derive(Clone, Copy, ValueEnum)]
pub enum Format {
    #[value(skip)]
    Html,
    #[value(alias = "json", alias = "chrome-trace")]
    Chrome,
    #[value(alias = "pftrace")]
    Perfetto,
}

#[derive(Args)]
pub struct Options {
    /// Input SQLite trace, opened read-only
    trace: PathBuf,
    /// Output file (default: next to input, with the format's extension)
    #[arg(short, long)]
    out: Option<PathBuf>,
    /// Limit to these worker PIDs (comma-separated)
    #[arg(long, value_delimiter = ',')]
    pid: Vec<u32>,
    /// Omit host calls, syncs and allocations
    #[arg(long)]
    gpu_only: bool,
    /// Classify communication kernels by name, as in inspect
    #[arg(long, default_value = DEFAULT_COMM_REGEX)]
    comm_regex: String,
}

impl Options {
    pub fn render(&self, format: Format) -> Result<()> {
        let (name, extension) = match format {
            Format::Html => ("html", "timeline.html"),
            Format::Chrome => ("chrome", "trace.json"),
            Format::Perfetto => ("perfetto", "pftrace"),
        };
        let out = self
            .out
            .clone()
            .unwrap_or_else(|| self.trace.with_extension(extension));
        let timeline = Timeline::load(self)?;
        let file = File::create_new(&out).with_context(|| {
            format!(
                "cannot create {} (choose an unused --out path)",
                out.display()
            )
        })?;
        let mut writer = BufWriter::new(file);
        let result = match format {
            Format::Chrome => timeline.write_chrome(&mut writer),
            Format::Perfetto => perfetto::write(&timeline, &mut writer),
            Format::Html => timeline.write_html(&mut writer),
        }
        .and_then(|_| Ok(writer.flush()?));
        if let Err(error) = result {
            drop(writer);
            let _ = fs::remove_file(&out);
            return Err(error.context(format!("writing {}", out.display())));
        }
        println!(
            "{}",
            serde_json::to_string_pretty(&json!({
                "schema_version": SCHEMA_VERSION, "status": "completed", "format": name,
                "output": out, "bytes": writer.get_ref().metadata()?.len(),
                "events": timeline.meta.events, "tracks": timeline.tracks.len(),
                "skipped_events": timeline.meta.skipped_events, "origin_ns": timeline.meta.origin_ns,
                "capture_verdict": timeline.meta.capture_verdict, "dropped_events": timeline.meta.dropped_events
            }))?
        );
        Ok(())
    }
}

#[derive(Clone, Copy, Eq, PartialEq, Hash, Serialize)]
#[serde(tag = "kind", rename_all = "lowercase")]
enum Lane {
    Gpu {
        device_id: u32,
        context_id: u32,
        stream_id: u32,
    },
    P2p {
        device_id: u32,
        dst_device_id: u32,
        stream_id: u32,
    },
    Cpu {
        tid: u32,
    },
    Trigger,
}

impl Lane {
    fn for_event(event: &StoredEvent) -> Self {
        match event.kind {
            EVENT_MEMCPY_P2P => Self::P2p {
                device_id: event.device_id,
                dst_device_id: event.context_id,
                stream_id: event.stream_id,
            },
            EVENT_KERNEL | EVENT_MEMCPY | EVENT_MEMSET | EVENT_GRAPH_TRACE => Self::Gpu {
                device_id: event.device_id,
                context_id: event.context_id,
                stream_id: event.stream_id,
            },
            _ => Self::Cpu { tid: event.tid },
        }
    }

    fn name(self) -> String {
        match self {
            Self::Gpu {
                device_id,
                context_id,
                stream_id,
            } => format!("GPU {device_id} · Context {context_id} · Stream {stream_id}"),
            Self::P2p {
                device_id,
                dst_device_id,
                stream_id,
            } => format!("GPU {device_id} → {dst_device_id} · Stream {stream_id}"),
            Self::Cpu { tid } => format!("CPU · Thread {tid}"),
            Self::Trigger => "Trigger".into(),
        }
    }
}

#[derive(Serialize)]
struct Track {
    pid: u32,
    #[serde(flatten)]
    lane: Lane,
    name: String,
    #[serde(skip)]
    end: u64,
}

#[derive(Serialize)]
struct Label {
    name: String,
    category: &'static str,
    args: BTreeMap<&'static str, Value>,
}

impl Label {
    fn new(
        event: &StoredEvent,
        strings: &HashMap<(u32, u32), (String, String)>,
        comm: &Regex,
    ) -> Self {
        let (category, fallback) = match event.kind {
            EVENT_KERNEL => ("kernel", "Kernel"),
            EVENT_MEMCPY => ("memory", "Memcpy"),
            EVENT_MEMCPY_P2P => ("memory", "Memcpy P2P"),
            EVENT_MEMSET => ("memory", "Memset"),
            EVENT_GRAPH_TRACE => ("graph", "CUDA Graph"),
            EVENT_CUDA_API => ("api", "CUDA API"),
            EVENT_SYNC => ("sync", "CUDA Sync"),
            EVENT_ALLOC => ("alloc", "CUDA Allocation"),
            _ => ("other", "Unknown event"),
        };
        let name = strings
            .get(&(event.pid, event.name_id))
            .map(|pair| pair.1.as_str())
            .filter(|name| !name.is_empty())
            .unwrap_or(fallback);
        let mut args = BTreeMap::new();
        let mut category = category;
        if event.kind == EVENT_KERNEL {
            let class = classify_kernel(name, comm);
            if class == "comm" {
                category = "comm";
            }
            args.insert("kernel_class", json!(class));
            args.insert("grid", json!(event.grid));
            args.insert("block", json!(event.block));
            args.insert("registers_per_thread", json!(event.registers_per_thread));
            args.insert(
                "shared_mem_bytes",
                json!(event.static_shared_mem as u64 + event.dynamic_shared_mem as u64),
            );
            args.insert("local_mem_per_thread", json!(event.local_mem_per_thread));
        }
        if event.stack_id != 0 {
            if let Some((stack, _)) = strings.get(&(event.pid, event.stack_id)) {
                args.insert("python_stack", json!(stack));
            }
        }
        if event.bytes != 0 || category == "memory" {
            args.insert("bytes", json!(event.bytes));
        }
        if event.copy_kind != 0 {
            args.insert("copy_kind", json!(event.copy_kind));
        }
        if event.api_cbid != 0 {
            args.insert("api_cbid", json!(event.api_cbid));
        }
        if event.flags != 0 {
            args.insert("flags", json!(event.flags));
        }
        Self {
            name: name.into(),
            category,
            args,
        }
    }
}

struct Span {
    start: u64,
    duration: u64,
    track: usize,
    label: usize,
    seq: u64,
    correlation_id: u32,
    graph_id: u32,
    graph_node_id: u64,
}

#[derive(Serialize)]
struct Metadata {
    file: String,
    origin_ns: String,
    events: usize,
    skipped_events: usize,
    capture_verdict: Option<String>,
    dropped_events: u64,
    mode: Option<String>,
}

struct Timeline {
    meta: Metadata,
    tracks: Vec<Track>,
    labels: Vec<Label>,
    events: Vec<Span>,
}

impl Timeline {
    fn load(options: &Options) -> Result<Self> {
        let comm = Regex::new(&options.comm_regex).context("invalid --comm-regex")?;
        let store = TraceStore::open_readonly(&options.trace)?;
        let strings = store.load_strings()?;
        let include_pid = |pid| options.pid.is_empty() || options.pid.contains(&pid);
        let mut tracks: Vec<Track> = Vec::new();
        let mut lanes: HashMap<_, Vec<usize>> = HashMap::new();
        let mut labels = Vec::new();
        let mut label_ids = HashMap::new();
        let mut events = Vec::new();
        let mut skipped_events = 0;
        store.visit_events(|event| {
            let lane = Lane::for_event(&event);
            if !include_pid(event.pid) || (options.gpu_only && matches!(lane, Lane::Cpu { .. })) {
                return;
            }
            if event.end_ns < event.start_ns || event.end_ns > i64::MAX as u64 {
                skipped_events += 1;
                return;
            }
            let group = lanes.entry((event.pid, lane)).or_default();
            let track = group
                .iter()
                .copied()
                .find(|&index| tracks[index].end <= event.start_ns)
                .unwrap_or_else(|| {
                    let index = tracks.len();
                    let mut name = lane.name();
                    if !group.is_empty() {
                        name.push_str(&format!(" · Lane {}", group.len() + 1));
                    }
                    tracks.push(Track {
                        pid: event.pid,
                        lane,
                        name,
                        end: 0,
                    });
                    group.push(index);
                    index
                });
            tracks[track].end = event.end_ns;
            let static_fields = StoredEvent {
                start_ns: 0,
                end_ns: 0,
                seq: 0,
                correlation_id: 0,
                graph_id: 0,
                graph_node_id: 0,
                device_id: 0,
                context_id: 0,
                tid: 0,
                stream_id: 0,
                ..event
            };
            let label = *label_ids.entry(static_fields).or_insert_with_key(|fields| {
                labels.push(Label::new(fields, &strings, &comm));
                labels.len() - 1
            });
            events.push(Span {
                start: event.start_ns,
                duration: event.end_ns - event.start_ns,
                track,
                label,
                seq: event.seq,
                correlation_id: event.correlation_id,
                graph_id: event.graph_id,
                graph_node_id: event.graph_node_id,
            });
        })?;
        let count = events.len();
        if let Some(trigger) = store
            .load_trigger()?
            .filter(|trigger| trigger.fired && include_pid(trigger.trigger_pid))
        {
            let start = trigger.trigger_ts_ns;
            let index = events.partition_point(|span| span.start < start);
            events.insert(
                index,
                Span {
                    start,
                    duration: 0,
                    track: tracks.len(),
                    label: labels.len(),
                    seq: 0,
                    correlation_id: 0,
                    graph_id: 0,
                    graph_node_id: 0,
                },
            );
            tracks.push(Track {
                pid: trigger.trigger_pid,
                lane: Lane::Trigger,
                name: Lane::Trigger.name(),
                end: start,
            });
            labels.push(Label {
                name: trigger.kind,
                category: "trigger",
                args: BTreeMap::from([
                    ("pre_ns", json!(trigger.pre_ns)),
                    ("post_ns", json!(trigger.post_ns)),
                ]),
            });
        }
        let origin = events.first().map_or(0, |span| span.start);
        for span in &mut events {
            span.start -= origin;
        }
        let meta = Metadata {
            file: options
                .trace
                .file_name()
                .unwrap_or_default()
                .to_string_lossy()
                .into_owned(),
            origin_ns: origin.to_string(),
            events: count,
            skipped_events,
            capture_verdict: store.get_meta("capture_verdict"),
            dropped_events: store
                .get_meta("dropped_events")
                .and_then(|value| value.parse().ok())
                .unwrap_or(0),
            mode: store.get_meta("mode"),
        };
        Ok(Self {
            meta,
            tracks,
            labels,
            events,
        })
    }

    fn pids(&self) -> BTreeSet<u32> {
        self.tracks.iter().map(|track| track.pid).collect()
    }

    fn arguments(&self, span: &Span, mut add: impl FnMut(&'static str, &Value)) {
        for (key, value) in &self.labels[span.label].args {
            add(key, value);
        }
        match self.tracks[span.track].lane {
            Lane::Gpu {
                device_id,
                context_id,
                stream_id,
            } => {
                add("device_id", &json!(device_id));
                add("context_id", &json!(context_id));
                add("stream_id", &json!(stream_id));
            }
            Lane::P2p {
                device_id,
                dst_device_id,
                stream_id,
            } => {
                add("src_device_id", &json!(device_id));
                add("dst_device_id", &json!(dst_device_id));
                add("stream_id", &json!(stream_id));
            }
            Lane::Cpu { tid } => add("tid", &json!(tid)),
            Lane::Trigger => return,
        }
        add("seq", &json!(span.seq));
        if span.correlation_id != 0 {
            add("correlation_id", &json!(span.correlation_id));
        }
        if span.graph_id != 0 {
            add("graph_id", &json!(span.graph_id));
        }
        if span.graph_node_id != 0 {
            add("graph_node_id", &json!(span.graph_node_id.to_string()));
        }
    }

    fn write_html(&self, writer: &mut impl Write) -> Result<()> {
        let (header, footer) = include_str!("viewer.html")
            .split_once("{{CPROF_DATA}}")
            .unwrap();
        writer.write_all(header.as_bytes())?;
        let metadata = serde_json::to_string(&(&self.meta, &self.tracks, &self.labels))?;
        write!(
            writer,
            "{{\"info\":{},\"events\":[",
            metadata.replace('<', "\\u003c")
        )?;
        for (index, span) in self.events.iter().enumerate() {
            ensure!(
                span.start + span.duration < (1u64 << 53),
                "trace exceeds the browser's precise timestamp range"
            );
            if index != 0 {
                writer.write_all(b",")?;
            }
            write!(
                writer,
                "[{},{},{},{},{},{},{},\"{}\"]",
                span.start,
                span.duration,
                span.track,
                span.label,
                span.seq,
                span.correlation_id,
                span.graph_id,
                span.graph_node_id
            )?;
        }
        writer.write_all(b"]}")?;
        writer.write_all(
            footer
                .replace("{{CPROF_VIEWER}}", include_str!("viewer.js"))
                .as_bytes(),
        )?;
        Ok(())
    }

    fn write_chrome(&self, writer: &mut impl Write) -> Result<()> {
        use serde::ser::SerializeSeq;
        use serde::Serializer;
        writer.write_all(b"{\"displayTimeUnit\":\"ns\",\"metadata\":")?;
        serde_json::to_writer(&mut *writer, &self.meta)?;
        writer.write_all(b",\"traceEvents\":")?;
        let mut serializer = serde_json::Serializer::new(&mut *writer);
        let mut sequence = serializer.serialize_seq(None)?;
        for pid in self.pids() {
            sequence.serialize_element(&json!({"ph":"M","name":"process_name","pid":pid,"tid":0,"args":{"name":format!("PID {pid}")}}))?;
        }
        for (index, track) in self.tracks.iter().enumerate() {
            sequence.serialize_element(&json!({"ph":"M","name":"thread_name","pid":track.pid,"tid":index+1,"args":{"name":track.name}}))?;
        }
        for span in &self.events {
            let label = &self.labels[span.label];
            let mut args = serde_json::Map::new();
            self.arguments(span, |key, value| {
                args.insert(key.into(), value.clone());
            });
            let mut event = json!({"ph":"X", "pid":self.tracks[span.track].pid,"tid":span.track+1,"name":label.name,
                "cat":label.category,"ts":span.start as f64 / 1000.0,"args":args});
            if label.category == "trigger" {
                event["ph"] = json!("i");
                event["s"] = json!("t");
            } else {
                event["dur"] = json!(span.duration as f64 / 1000.0);
            }
            sequence.serialize_element(&event)?;
        }
        sequence.end()?;
        writer.write_all(b"}\n")?;
        Ok(())
    }
}
