<h1 align="center">cprof</h1>

<p align="center"><strong>A CUDA profiler that connects GPU activity to Python call sites.</strong></p>

<p align="center">
  <a href="#quick-start">Quick start</a> ·
  <a href="#offline-analysis">Offline analysis</a> ·
  <a href="#timeline-and-export">Timeline</a> ·
  <a href="#live-capture">Live capture</a> ·
  <a href="#agent-integration">MCP</a> ·
  <a href="README_zh.md">简体中文</a>
</p>

cprof records CUDA events and Python stacks in one SQLite file (`.cprof.db`). Capture on **Linux**, then inspect GPU gaps, query events, or compare runs on another Linux machine without a GPU or CUDA installation.

![Two GPU workers on one time axis. GPU 0 runs an NCCL AllReduce kernel while GPU 1 has a 15.45 ms gap in recorded activity.](docs/assets/timeline.svg)

*In this simplified trace, a long AllReduce on GPU 0 overlaps a 15.45 ms gap on GPU 1. The second worker’s host thread is a good place to investigate.*

## Quick start

Already have a `.cprof.db` file? [Build just the CLI](#offline-analysis).

### 1. Build on the capture host

**Requirements:** Linux, an NVIDIA GPU, CUDA Toolkit 12 with CUPTI, a C++17 compiler, CMake 3.18+, and Rust 1.85+.

From the repository root, run as a regular user. Set `CUDA_TOOLKIT_ROOT` first if CUDA is outside `/usr/local/cuda`.

```bash
bash scripts/build.sh
export PATH="$PWD/target/release:$PATH"
cprof doctor
```

Check `gpus` and `cupti_agent_path` in the report. Keep `libcprof_cupti_cuda12.so` next to `cprof`, or set `CPROF_AGENT_SO` to its absolute path.

### 2. Find a hidden synchronization

Use CPython 3.12 and CUDA-enabled PyTorch for the [example workload](tests/agent_eval/workload_implicit_sync.py). Choose new output paths: **`run` and `attach` overwrite existing trace databases.**

```bash
workload=tests/agent_eval/workload_implicit_sync.py
cprof run --out before.cprof.db -- python3 "$workload"
cprof inspect before.cprof.db --syncs --budget-tokens 0
```

Check `quality.verdict` and `quality.warnings`, then look for `bad_sync_helper` in `top_syncs[].python_stack`. On each of 25 steps, `tensor.sum().item()` requests a Python scalar, forcing the host to wait for the GPU result.

### 3. Compare the two runs

```bash
cprof run --out after.cprof.db -- python3 "$workload" --fixed
cprof inspect after.cprof.db --syncs --budget-tokens 0
cprof diff before.cprof.db after.cprof.db
```

The `bad_sync_helper` stack should disappear. `--fixed` also skips the CPU bias transfer and addition, so this example demonstrates attribution, not the isolated cost of `.item()`.

<details>
<summary>How to interpret a diff</summary>

Keep inputs, work, and hardware comparable. With at least three detected steps in **each** trace, `diff` reports the change in median step time, a bootstrap 95% confidence interval, and a Mann–Whitney U test. Otherwise it compares whole windows: `OBSERVED_FASTER` does not establish a statistically significant improvement.

If the verdict is `CONFOUNDED`, check `confounders` for dropped events, a clock shift, or GPU throttling before drawing conclusions.

</details>

## Offline analysis

To analyze an existing trace, you only need Rust 1.85+ and a C compiler for bundled SQLite. Skip the build if you already have `cprof` on your `PATH`. Replace `before.cprof.db` with your trace path.

```bash
cargo build --release --locked -p cprof-cli
export PATH="$PWD/target/release:$PATH"
cprof inspect before.cprof.db --level l0 --budget-tokens 800
cprof inspect before.cprof.db --level l1 --gap 1 --budget-tokens 0
```

The first report suggests a `next_command` for each entry in `top_anomalies`. The second looks at the longest gap in `top_gaps`. A small token budget can hide even a requested gap. Use `--budget-tokens 0` to disable trimming and `--level l1` or `--level l2` for more detail.

| Question | Filter | Example workload |
| --- | --- | --- |
| Which Python call made the host wait? | `--syncs` | [Implicit sync](tests/agent_eval/workload_implicit_sync.py) |
| What overlapped the longest GPU gap? | `--gap 1` | [Idle gap](tests/agent_eval/workload_trigger_bubble.py) |
| Where were the replayed nodes captured? | `--graph ID` | [CUDA Graph](tests/agent_eval/workload_cuda_graph.py) |
| Which source and compiler settings produced a kernel? | `--triton` | [Triton and TorchInductor](tests/agent_eval/workload_triton_compile.py) |
| What was the scheduler awaiting? | `--async-tasks` | [Async serving](tests/agent_eval/workload_asyncio_serving.py) |

Use a graph or capture ID from `graphs`. Triton source lookup depends on compiler cache metadata. For `asyncio` tasks and periodic Python stacks, add `--python-sample` **during capture**. Sync stacks are recorded separately at the CUDA call.

### Timeline and export

> **In development:** macOS support and the `timeline` and `export` commands are not yet on `main`. The examples below require a build that lists both commands in `cprof --help`.

```bash
cprof timeline before.cprof.db -o before.timeline.html
cprof export before.cprof.db --format perfetto -o before.pftrace
cprof export before.cprof.db --format chrome -o before.trace.json
```

Open the HTML directly in a browser. No server or network connection is required. Expand a device to see its streams, **Shift-drag** across a gap, then click a nearby event to inspect its duration, launch parameters, and captured stack.

<details>
<summary>Navigation, track layout, and export formats</summary>

- **Navigate:** scroll to zoom, drag to pan, double-click to focus, or press `0` to fit. Drag in the overview to select a time window. Press `/` to search names and stacks, `Enter` or `Shift+Enter` to move between matches, and `Esc` to return to statistics.
- **Read the tracks:** on a single host, all tracks share the earliest included timestamp as zero. GPU tracks group events by PID, logical device, context, and stream; P2P tracks by device pair and stream; host tracks by PID and thread. Overlaps occupy separate lanes.
- **Interpret coverage:** coverage measures the union of visible event intervals inside the selected window, not hardware utilization. Device IDs are process-local, PIDs are not ranks, and communication labels match names, not NCCL collectives across ranks.
- **Export:** Perfetto uses TrackEvent protobuf with nanosecond timestamps and interned strings. Chrome Trace JSON (default) uses fractional microseconds. Both include events and any matching fired trigger. Standalone Python and `asyncio` samples and NVML counters stay in SQLite.
- **Filter:** both commands accept `--pid 123,456`, `--gpu-only`, and `--comm-regex`. Without `-o` (`--out`), they replace the last input extension. Neither overwrites existing files. The JSON summary includes `bytes`, `events`, `origin_ns`, and `skipped_events` for invalid timings.

</details>

### SQL queries

Find the five longest kernel executions, with demangled names and register counts:

```bash
cprof query before.cprof.db --sql '
  SELECT device_id, kernel_name, duration_us, registers_per_thread
  FROM v_kernels ORDER BY duration_us DESC LIMIT 5'
```

Other [SQLite views](crates/cprof-store/src/lib.rs) include `v_syncs`, `v_graph_nodes`, `v_triton_kernels`, and `v_async_tasks`. Keep the original database and review symbols and stack paths before sharing traces or exports.

## Live capture

To capture GPU events without restarting a worker, preload the CUPTI agent at launch. `run --dormant` sets `CUDA_INJECTION64_PATH` only for the child process tree and waits for `attach` to start recording.

```bash
cprof run --dormant -- python3 tests/agent_eval/workload_dormant_worker.py 0 120 &
```

Wait for `READY`, then run `cprof discover`. Replace `12345` with the worker PID where `has_cprof_agent` is `true`.

```bash
cprof attach --pid 12345 --duration-ms 3000 --out worker.cprof.db
```

For **two workers on one host**, supply both PIDs. This waits up to 30 seconds for a GPU gap of at least 15 ms and requests 40 ms of context on each side of the trigger.

```bash
cprof attach --pid 12345,12346 --duration-ms 30000 \
  --trigger-idle-ms 15 --pre-ms 40 --post-ms 40 --out spike.cprof.db
```

Use `--trigger-sync-ms` for a long synchronization instead. If Linux denies external Python sampling with `PYTHON_SAMPLE_EPERM`, launch the workload with `cprof run --python-sample -- …` rather than changing system permissions.

## Agent integration

Run `cprof mcp` as a stdio server, using the absolute path to the binary in your MCP client. It exposes `cprof_doctor`, `cprof_discover`, `cprof_inspect`, `cprof_query`, and `cprof_diff`. Capture stays under CLI control.

[Profiling skill](skills/cprof-perf-profiling/SKILL.md) · [JSON schemas](schemas/) · [MCP implementation](crates/cprof-cli/src/mcp.rs)

## Contributing

The [C++ agent](agent/src/cupti_agent.cpp) records CUDA events. The [Rust collector](crates/cprof-collector/) adds host samples and GPU health data. [Inspection](crates/cprof-core/src/inspect.rs) and [comparison](crates/cprof-diff/) read the SQLite trace independently of the capture host.

Run the checks as a non-root user with the release CLI built. For a capture bug, include the smallest reproducer and the relevant `quality.warnings`.

```bash
cargo test --locked --workspace
python3 tests/contract/test_agent_contract.py
```

Licensed under [Apache 2.0](LICENSE).
