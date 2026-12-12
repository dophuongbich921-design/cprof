# cprof

**面向 AI Agent 的实时 Linux CPU / Python / CUDA 因果剖析与优化闭环引擎。**

[English](README.md) · 简体中文

`cprof` 采用 **Rust + C++17 (CUPTI)** 构建。它完整保留了现代实时 Profiler 最核心的两大优势——**低开销活体 Attach** 与 **稀有事件 Trigger Ring**，并针对 PyTorch、CUDA Graph、多卡训练/推理以及 AI 自主优化闭环（RSI）的痛点做了系统性升级——全链路**无需 root、无需 `sudo`、不修改任何系统环境变量**。

## 相比传统 AI Profiler 的核心升级

1. **String Interning 字典表（彻底消灭 127 字节符号截断）**：热路径事件仅存 4 字节 `name_id`，完整保留 400+ 字节的 ATen / CUTLASS / Triton C++ 模板名并自动 demangle，同时附带每个 Kernel 的 `registers_per_thread`、`shared_mem_bytes` 与 **Register Spill（寄存器溢出）** 硬件指标。
2. **Capture 期 CUDA Graph 节点归因（打破 Graph 黑盒）**：在低频一次性 `cudaStreamBeginCapture..EndCapture` 阶段零稳态开销地录制每个节点的完整 Kernel 名、Grid/Block 与 Python 调用栈，并在回放时自动绑定到运行时 `graph_id`。
3. **事件驱动精准抓栈（告别 999Hz 定时采样猜栈）**：在 `cudaStreamSynchronize` / `cudaDeviceSynchronize` / 同步 `cudaMemcpy` 回调触发瞬间，无锁无 GIL 读取当前线程 CPython 帧栈，100% 精准定位引发隐式同步的 `file:line:func`。
4. **Trigger Ring 2.0 + 跨进程 POSIX SHM 联合触发**：支持多 GPU / 多进程（如 Rank 0..N + Scheduler）协同监听，任意一处触发 GPU 气泡或同步卡顿，微秒级通过共享内存广播同时冻结所有进程的 `±pre/post-ms` 上下文并写入同一份 `.cprof.db`。
5. **一等公民统计级 `cprof diff`**：自动识别 Step / CUDA Graph Replay 周期，输出 **Delta Waterfall 耗时拆解**（Compute / Comm / Memcpy / Host Gap / Overlap）、**Bootstrap 95% 置信区间**、**Mann-Whitney U 显著性检验**，并结合 NVML 检测降频/温控干扰（`CONFOUNDED`）。
6. **Triton / TorchInductor 源码缓存自动反查（`--triton`）**：自动从 `~/.triton/cache`（`.ttir` `#loc`、`.json`、`.ptx`）和 `/tmp/torchinductor_*` 反查自定义 `@triton.jit` 与 `torch.compile` 融合算子的精确 `.py:line`、warp/stage 配置与 `fused_ops`。
7. **外部无暂停 Python `asyncio` 协程栈解析（`--async-tasks`）**：针对 vLLM/SGLang 等异步调度器，外部直读 CPython 3.12 `asyncio` 任务与协程 `await` 调用链（穿透 `EpollSelector.select` 空壳），并直接关联到重叠的 GPU 气泡。
8. **嵌入式 SQLite（`.cprof.db`）+ 渐进式 `inspect` + 内置 `cprof mcp`**：预建 `v_kernels`、`v_syncs`、`v_graph_nodes`、`v_triton_kernels`、`v_async_tasks` 语义视图，支持按 Token 预算 L0→L1→L2 钻取与直接 SQL 查询，不再让 AI 现写脚本扫几十 MB 的 JSONL。

## 编译构建

```bash
bash scripts/build.sh
```

产物位于 `target/release/cprof` 与 `target/release/libcprof_cupti_cuda12.so`。

## 快速上手

```bash
# 1. 环境与 GPU 自检（纯只读，无 root）
./target/release/cprof doctor

# 2. 运行并采集（仅向子进程注入 CUDA_INJECTION64_PATH，不改系统环境变量）
CUDA_VISIBLE_DEVICES=0 ./target/release/cprof run \
  --out before.cprof.db --python-sample -- python train.py

# 3. 渐进式剖析（先 L0 鸟瞰，再钻取同步栈 / 气泡 / CUDA Graph）
./target/release/cprof inspect before.cprof.db --level l0 --budget-tokens 800
./target/release/cprof inspect before.cprof.db --syncs
./target/release/cprof inspect before.cprof.db --level l1 --graph 2

# 4. 优化后统计级 A/B 对比
CUDA_VISIBLE_DEVICES=0 ./target/release/cprof run \
  --out after.cprof.db --python-sample -- python train.py --fixed
./target/release/cprof diff before.cprof.db after.cprof.db

# 5. 休眠零开销预挂 + 多卡实时活体 Attach + SHM 跨进程联合触发
./target/release/cprof run --dormant -- python worker.py 0 &
./target/release/cprof run --dormant -- python worker.py 1 &
./target/release/cprof discover
./target/release/cprof attach --pid <PID0>,<PID1> \
  --trigger-idle-ms 15 --pre-ms 40 --post-ms 40 --out spike.cprof.db

# 6. 内置 MCP Server（Claude Code / Codex / Cursor 原生接入）
./target/release/cprof mcp
```

## AI Agent 集成

- **Agent Skill**：[`skills/cprof-perf-profiling/SKILL.md`](skills/cprof-perf-profiling/SKILL.md)
- **JSON Schemas**：[`schemas/`](schemas/)
- **契约测试**：`python3 tests/contract/test_agent_contract.py`

基于 [Apache-2.0](LICENSE) 协议开源。
