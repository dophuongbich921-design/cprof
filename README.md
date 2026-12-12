# cprof

**AI-native live Linux CPU, Python, and CUDA causal profiler & optimization-loop engine.**

English · [简体中文](README_zh.md)

`cprof` is built in **Rust + C++17 (CUPTI)** for AI coding agents and GPU/ML performance engineers. It preserves the low-overhead live attach and rare-event Trigger Ring workflow of modern timeline profilers while solving their biggest blind spots for PyTorch, CUDA Graphs, multi-GPU serving/training, and automated optimization (RSI) loops — all **without root, `sudo`, or system environment changes**.

## Why `cprof`?

| Capability | `cprof` | Traditional Timeline Profilers | `nsys` / `torch.profiler` |
| --- | :---: | :---: | :---: |
| Unprivileged zero-root / zero-`sudo` operation | ✅ | ⚠️ (eBPF / ptrace often blocked) | ⚠️ |
| Low-overhead live attach (dormant 0%-overhead preload + `process_vm_readv` CPython) | ✅ | ✅ | ❌ |
| **String Interning** (zero 127B C++ template truncation, full demangled names + registers/spill) | ✅ | ❌ (127B truncated) | ✅ |
| **Capture-Time CUDA Graph Attribution** (maps `graph_id` nodes back to exact Python capture stack) | ✅ | ❌ (opaque replay) | ⚠️ |
| **Event-Driven Exact Python Stack on Implicit Syncs** (zero 999Hz timestamp guessing) | ✅ | ❌ (999Hz `bisect` guess) | ⚠️ |
| **Trigger Ring 2.0 + Cross-Process POSIX SHM Freeze** (multi-GPU coordinated bubble capture) | ✅ | ⚠️ (single-PID only) | ❌ |
| **First-Class Statistical A/B `diff`** (Delta Waterfall + Bootstrap 95% CI + Mann-Whitney U + clock/throttle confounders) | ✅ | ❌ | ❌ |
| **Triton & TorchInductor Source Cache Auto-Resolution** (`.ttir` `#loc` -> `.py:line`, `.ptx`, warps/stages, `fused_ops`) | ✅ | ❌ | ❌ |
| **External Non-Pausing `asyncio` Coroutine Stack Walker** (Task name + full `await` chain correlated to GPU bubbles) | ✅ | ❌ (`epoll` shell only) | ❌ |
| **SQLite Trace Store (`.cprof.db`) + Progressive L0/L1/L2 `inspect` + Built-in `mcp` Server** | ✅ | ❌ (raw JSONL + ad-hoc scripts) | ❌ |

## Architecture

```text
AI Agent (CLI / Built-in stdio MCP Server / Agent Skill)
        │  doctor | discover | run | attach | inspect | diff | query | mcp
        ▼
┌────────────────────────────────────────────────────────────────────┐
│ cprof-cli + cprof-core + cprof-diff (Rust)                         │
│  • Progressive token-budgeted inspect (L0 -> L1 -> L2)             │
│  • Auto Step/Graph motif alignment + Statistical A/B Delta Diff    │
│  • POSIX SHM multi-process Trigger Ring 2.0 coordinator            │
├────────────────────────────────────────────────────────────────────┤
│ cprof-store (Embedded SQLite .cprof.db)                            │
│  • Full interned raw + demangled symbols, register/spill metrics   │
│  • Pre-built SQL views: v_kernels, v_syncs, v_graph_nodes          │
├────────────────────────────────────────────────────────────────────┤
│ cprof-collector (Rust)         │ libcprof_cupti_cuda12.so (C++17)  │
│  • Non-pausing CPython 3.12+   │  • Dormant-by-default Unix socket │
│    process_vm_readv sampler    │  • String Interning (up to 4KB)   │
│  • Dynamic NVML health/clocks  │  • Capture-Time Graph Attribution │
│  • PID-tree role discovery     │  • Lock-free Sync Python Stack    │
│                                │  • CUDA 12 Graph-STOP Guard       │
└────────────────────────────────────────────────────────────────────┘
```

## Build (Linux x86_64 / aarch64, CUDA 12+, Rust 1.75+, CMake 3.18+)

```bash
bash scripts/build.sh
```

This builds `target/release/cprof` and `target/release/libcprof_cupti_cuda12.so` with zero root permissions and zero system environment modifications.

## Quick Start

```bash
# 1. Check host, GPUs, and unprivileged capabilities
./target/release/cprof doctor

# 2. Profile a PyTorch workload (captures full demangled symbols, sync stacks, and CUDA Graph capture nodes)
CUDA_VISIBLE_DEVICES=0 ./target/release/cprof run \
  --out before.cprof.db --python-sample -- python train.py

# 3. Progressive inspection (L0 summary -> drill down to exact Python lines)
./target/release/cprof inspect before.cprof.db --level l0 --budget-tokens 800
./target/release/cprof inspect before.cprof.db --syncs
./target/release/cprof inspect before.cprof.db --level l1 --graph 2

# 4. Statistical A/B diff after optimization
CUDA_VISIBLE_DEVICES=0 ./target/release/cprof run \
  --out after.cprof.db --python-sample -- python train.py --fixed
./target/release/cprof diff before.cprof.db after.cprof.db

# 5. Live zero-restart attach & Cross-Process SHM Trigger Ring 2.0 (Multi-GPU)
./target/release/cprof run --dormant -- python worker.py 0 &
./target/release/cprof run --dormant -- python worker.py 1 &
./target/release/cprof discover
./target/release/cprof attach --pid <PID0>,<PID1> \
  --trigger-idle-ms 15 --pre-ms 40 --post-ms 40 --out spike.cprof.db

# 6. Direct SQL queries & built-in MCP Server
./target/release/cprof query before.cprof.db \
  --sql "SELECT kernel_name, registers_per_thread, register_spill FROM v_kernels LIMIT 10"
./target/release/cprof mcp
```

## Verified End-to-End Results (NVIDIA L40S, CUDA 12.8, PyTorch 2.13, Unprivileged User)

- **Zero 127B Truncation**: Captured 462-byte mangled PyTorch/CUTLASS C++ templates (`truncated_symbols: 0`), fully demangled with per-kernel `registers_per_thread`, `shared_mem_bytes`, and `local_mem_per_thread` spill detection.
- **Exact Implicit Sync Attribution**: Pinpointed 25/25 `.item()` `cudaStreamSynchronize` stalls to `workload_implicit_sync.py:7:bad_sync_helper` and 25/25 pageable HtoD copies to `workload_implicit_sync.py:13:run_step`.
- **Capture-Time CUDA Graph Attribution**: Captured all 5 unique nodes (`cutlass GEMM`, `silu`, `cutlass GEMM`, `cublasLt::splitKreduce`, `CUDAFunctor_add`) bound automatically to runtime `graph_id=2` with exact Python capture stacks (`nn/functional.py:2423:silu`, `workload_cuda_graph.py:11:decode_mlp_block`) and automatic `cuda_graph_replay` step detection (`p50 = 12 us`).
- **Triton & TorchInductor Source Cache Auto-Resolution**: Resolved custom `@triton.jit` `cprof_fused_silu_mul_kernel` directly to `workload_triton_compile.py:10` (`num_warps=4`, `num_stages=2`, `.ttir`, `.ptx`) and `torch.compile` `triton_poi_fused_add_gelu_mul_0` to its Inductor `.py` (`pointwise`, `fused_ops=[add, gelu, mul]`, `num_load=2`).
- **External Non-Pausing `asyncio` Coroutine Stacks**: On a simulated vLLM/SGLang async scheduler where OS-thread sampling only saw `EpollSelector.select`, `cprof` captured 503 coroutine samples and pinned `Task(decode_scheduler_batch7)[awaiting]: decode_scheduler_loop -> fetch_kv_cache -> wait_remote_kv_store -> sleep` directly onto the 40.3 ms GPU idle bubble.
- **2-GPU Cross-Process SHM Trigger Ring 2.0**: Live-attached to two dormant workers on separate L40S GPUs; when rank 1 injected a 35 ms idle bubble, POSIX SHM broadcast froze both rank 0 (74 events) and rank 1 (45 events) into one unified `.cprof.db`.

## AI Agent Integration

- **Skill**: [`skills/cprof-perf-profiling/SKILL.md`](skills/cprof-perf-profiling/SKILL.md)
- **JSON Schemas**: [`schemas/`](schemas/)
- **MCP Server**: `cprof mcp` (stdio JSON-RPC 2.0)
- **Contract Tests**: `python3 tests/contract/test_agent_contract.py`

Licensed under [Apache-2.0](LICENSE).
