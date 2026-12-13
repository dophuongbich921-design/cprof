---
name: cprof-perf-profiling
description: AI-native live Linux CPU, Python, and CUDA causal profiler (`cprof`). Use to diagnose GPU idle bubbles, implicit CUDA syncs with exact Python source lines, CUDA Graph capture-time node attribution, register spills, multi-process Trigger Ring 2.0 spikes, and statistically rigorous A/B diffs (`cprof diff`) in optimization / RSI loops.
---

# Profile & Optimize GPU/ML Workloads with `cprof`

`cprof` emits strict versioned JSON to stdout and stores compact indexed SQLite traces (`.cprof.db`) with full non-truncated demangled C++/Triton kernel symbols (String Interning), Capture-Time CUDA Graph node attribution, exact on-demand Python stacks on implicit syncs, and statistical A/B diffing. Works completely unprivileged (zero root/sudo, zero system env mutation).

## Core Commands

| Need | Command | Notes |
| --- | --- | --- |
| Check host, GPUs & permissions | `cprof doctor` | Read-only; verifies Tier 1 unprivileged support & GPUs |
| Discover CUDA workers & schedulers | `cprof discover [--pid ROOT]` | Lists `cuda_worker`, `api_scheduler`, `dataloader`, and live `cprof` agent sockets |
| Profile a command directly | `cprof run --out trace.cprof.db --python-sample -- <cmd>` | Injects `CUDA_INJECTION64_PATH` on child only; captures full symbols + graphs + sync stacks |
| Launch service in 0%-overhead dormant mode | `cprof run --dormant -- <cmd>` | Leaves agent idle (~0% overhead) for later zero-restart `cprof attach --pid` |
| Live attach to 1 or N running PIDs | `cprof attach --pid P1,P2 --duration-ms 2000 --python-sample --out trace.cprof.db` | Supports `--pid-tree ROOT`; cleanly stops back to dormant mode |
| Wait for rare GPU bubble / sync spike (Trigger Ring 2.0) | `cprof attach --pid P1,P2 --trigger-idle-ms 15 --pre-ms 50 --post-ms 50 --out spike.cprof.db` | Cross-process POSIX SHM freezes all peer rings simultaneously on trigger |
| L0 executive summary (token-budgeted) | `cprof inspect trace.cprof.db --level l0 --budget-tokens 800` | Start here! Shows quality verdict, time budget, steps, top anomalies with `file:line`, top kernels |
| Drill down into gap / graph / syncs / Triton / asyncio | `cprof inspect trace.cprof.db --level l1 --gap 1` / `--graph 1` / `--syncs` / `--triton` / `--async-tasks` | Exact CUDA Graph capture nodes, sync Python lines, Triton/Inductor `.py`/`.ttir`/`.ptx` paths, and `asyncio` coroutine stacks |
| Interactive multi-GPU timeline | `cprof timeline trace.cprof.db -o trace.timeline.html` | Self-contained offline viewer; GPU IDs are process-local, not ranks. Communication labels do not match collectives across workers. |
| Export events and trigger | `cprof export trace.cprof.db --format perfetto` or `--format chrome` | Native `.pftrace` or Chrome Trace `.trace.json`; restrict with `--pid 123,456` or `--gpu-only`. Existing outputs are not overwritten. |
| Statistical A/B diff (RSI loop) | `cprof diff before.cprof.db after.cprof.db` | Step-aligned Delta Waterfall + Bootstrap 95% CI + Mann-Whitney U + thermal/clock confounder check |
| Custom SQL query on trace | `cprof query trace.cprof.db --sql "SELECT * FROM v_kernels LIMIT 10"` | Pre-built views: `v_kernels`, `v_syncs`, `v_graph_nodes`, `v_triton_kernels`, `v_async_tasks` |
| Start MCP server | `cprof mcp` | Stdio JSON-RPC 2.0 server (`cprof_doctor`, `cprof_discover`, `cprof_inspect`, `cprof_diff`, `cprof_query`) |

## Recommended AI Optimization (RSI) Workflow

1. **Preflight**: run `cprof doctor` once to verify GPUs and agent `.so`.
2. **Capture baseline**: run `cprof run --out before.cprof.db --python-sample -- <workload>` (or `cprof attach --pid ...` on a live dormant service).
3. **Progressive inspection (save tokens!)**:
   - Start with `cprof inspect before.cprof.db --level l0`.
   - Always check `quality.verdict` (`clean` vs `degraded`) and `quality.warnings` before acting.
   - Follow `top_anomalies[0].next_command` (`--syncs`, `--gap 1`, or `--graph <id>`) to get the exact Python `file:line` or kernel launch geometry.
4. **Apply fix & verify statistically**:
   - Capture `after.cprof.db` under identical workload.
   - Run `cprof diff before.cprof.db after.cprof.db`.
   - Accept the patch ONLY when `verdict == "IMPROVED"` (and `confounders` is empty!). Reject `NO_SIGNIFICANT_CHANGE` or investigate `CONFOUNDED` (e.g. `SM_CLOCK_SHIFT` / `GPU_THROTTLED`).
