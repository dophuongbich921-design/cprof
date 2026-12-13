<h1 align="center">cprof</h1>

<p align="center"><strong>分析 CUDA 性能，从 GPU 时间轴追溯到 Python 调用点。</strong></p>

<p align="center">
  <a href="#快速上手">快速上手</a> ·
  <a href="#离线分析">离线分析</a> ·
  <a href="#时间轴与导出">时间轴</a> ·
  <a href="#在线采集">在线采集</a> ·
  <a href="#智能体集成">MCP</a> ·
  <a href="README.md">English</a>
</p>

cprof 在 **Linux** 上采集 CUDA 事件和 Python 调用栈，写入一个 SQLite 文件（`.cprof.db`）。你可以把文件带到另一台 Linux 主机上排查 GPU 空档、查询事件、比较两次运行，无需 GPU 或 CUDA 环境。

![两个进程共用一条时间轴。GPU 0 正在执行 NCCL AllReduce，此时 GPU 1 有 15.45 毫秒没有记录到活动。](docs/assets/timeline.svg)

*这张简图中，GPU 0 上耗时较长的 AllReduce 与 GPU 1 上 15.45 毫秒的空档重叠。排查时，可以先看第二个进程的主机线程当时在做什么。*

## 快速上手

已经有 `.cprof.db` 文件？可以[只构建命令行工具](#离线分析)。

### 1. 在采集机上构建

**环境要求**：Linux、NVIDIA GPU、CUDA Toolkit 12（含 CUPTI）、C++17 编译器、CMake 3.18+ 和 Rust 1.85+。

在仓库根目录以普通用户身份执行以下命令。如果 CUDA 不在 `/usr/local/cuda`，先设置 `CUDA_TOOLKIT_ROOT`。

```bash
bash scripts/build.sh
export PATH="$PWD/target/release:$PATH"
cprof doctor
```

检查报告中的 `gpus` 和 `cupti_agent_path`。请将 `libcprof_cupti_cuda12.so` 与 `cprof` 放在同一目录，或用 `CPROF_AGENT_SO` 指定采集库的绝对路径。

### 2. 找出一次隐式同步

运行[示例程序](tests/agent_eval/workload_implicit_sync.py)时，请使用 CPython 3.12 和支持 CUDA 的 PyTorch。注意选择新的输出路径：**`run` 和 `attach` 会覆盖同名数据库。**

```bash
workload=tests/agent_eval/workload_implicit_sync.py
cprof run --out before.cprof.db -- python3 "$workload"
cprof inspect before.cprof.db --syncs --budget-tokens 0
```

先检查 `quality.verdict` 和 `quality.warnings`，再到 `top_syncs[].python_stack` 中找 `bad_sync_helper`。示例的 25 次迭代都会调用 `tensor.sum().item()`。为了拿到一个 Python 标量，主机线程每次都得等 GPU 算完。

### 3. 对比两次运行

```bash
cprof run --out after.cprof.db -- python3 "$workload" --fixed
cprof inspect after.cprof.db --syncs --budget-tokens 0
cprof diff before.cprof.db after.cprof.db
```

第二份报告里应该不再出现 `bad_sync_helper`。由于 `--fixed` 也跳过了偏置向量的传输和加法，这组实验能验证同步来源，但不能单独衡量 `.item()` 的开销。

<details>
<summary>如何解读 diff 结果</summary>

评估性能改动时，应保证输入、工作量和硬件条件可比。如果两份记录中**各有至少 3 个可识别的迭代步骤**，`diff` 会报告单步耗时中位数的变化、Bootstrap 95% 置信区间和 Mann–Whitney U 检验结果。否则只比较整个采集窗口。`OBSERVED_FASTER` 只表示本次耗时更短，不能证明性能提升具有统计显著性。

如果结论是 `CONFOUNDED`，请查看 `confounders`，先排查事件丢失、GPU 时钟频率变化或降频限制。

</details>

## 离线分析

只分析已有数据时，构建命令行工具需要 Rust 1.85+ 和 C 编译器（用于编译 SQLite）。如果已经能直接运行 `cprof`，跳过前两条命令。请将 `before.cprof.db` 替换为自己的文件路径。

```bash
cargo build --release --locked -p cprof-cli
export PATH="$PWD/target/release:$PATH"
cprof inspect before.cprof.db --level l0 --budget-tokens 800
cprof inspect before.cprof.db --level l1 --gap 1 --budget-tokens 0
```

第一份报告在 `top_anomalies` 中给出下一步排查命令 `next_command`。第二份报告在 `top_gaps` 中展示最长的 GPU 空档。输出预算过小时，指定的空档也可能被裁掉；用 `--budget-tokens 0` 关闭裁剪，用 `--level l1` 或 `--level l2` 查看更多细节。

| 想查什么 | 选项 | 示例程序 |
| --- | --- | --- |
| 哪个 Python 调用让主机线程等待？ | `--syncs` | [隐式同步](tests/agent_eval/workload_implicit_sync.py) |
| GPU 最长的空档里发生了什么？ | `--gap 1` | [GPU 空档](tests/agent_eval/workload_trigger_bubble.py) |
| 回放的节点是在哪段代码里捕获的？ | `--graph ID` | [CUDA Graph](tests/agent_eval/workload_cuda_graph.py) |
| 内核对应哪份源码和编译配置？ | `--triton` | [Triton 与 TorchInductor](tests/agent_eval/workload_triton_compile.py) |
| 调度协程在等待什么？ | `--async-tasks` | [异步推理服务](tests/agent_eval/workload_asyncio_serving.py) |

`--graph` 的 ID 取自 `graphs` 中的 `graph_id` 或 `capture_id`。Triton 源码定位依赖可用的编译缓存元数据。要查看 `asyncio` 任务和周期采样的 Python 调用栈，需在**采集时**加上 `--python-sample`。同步调用栈在 CUDA 调用发生时单独记录。

### 时间轴与导出

> **开发中**：macOS 支持以及 `timeline`、`export` 命令尚未合入 `main`。使用以下示例前，请先确认 `cprof --help` 中列出了这两条命令。

```bash
cprof timeline before.cprof.db -o before.timeline.html
cprof export before.cprof.db --format perfetto -o before.pftrace
cprof export before.cprof.db --format chrome -o before.trace.json
```

用浏览器直接打开 HTML，无需联网或启动服务。展开设备查看各条 CUDA 流，按住 **Shift** 拖动鼠标框选一段空档，再点击相邻事件，查看耗时、启动参数和已采集的调用栈。

<details>
<summary>操作快捷键、轨道含义与导出格式</summary>

- **导航**：滚轮缩放，拖动平移，双击聚焦，按 `0` 恢复全览。也可以在顶部概览中拖动选区。按 `/` 搜索事件名和调用栈，`Enter` 或 `Shift+Enter` 切换结果，`Esc` 返回统计。
- **轨道**：同一台主机上的所有轨道都以筛选后最早的时间戳为零点。GPU 按 PID、逻辑设备、上下文和流分组，P2P 按源设备、目标设备和流分组，主机按 PID 和线程分组。重叠事件分行显示。
- **覆盖率**：只计算可见事件在选区内覆盖的时间并集，不是硬件利用率。设备编号是进程内的逻辑编号，PID 不是 rank。通信标签按名称匹配，不推断跨 rank 的 NCCL 集合通信对应关系。
- **导出**：Perfetto 使用 TrackEvent protobuf（纳秒时间戳，复用字符串），默认的 Chrome Trace JSON 使用微秒并保留小数。两者都包含事件和符合筛选条件的已触发标记。独立的 Python、`asyncio` 采样和 NVML 指标仍保留在 SQLite 中。
- **筛选**：两条命令都支持 `--pid 123,456`、`--gpu-only` 和 `--comm-regex`。省略 `-o`（`--out`）时替换输入文件的最后一个扩展名，不会覆盖已有文件。JSON 摘要包含 `bytes`、`events`、`origin_ns` 和因时间异常跳过的事件数 `skipped_events`。

</details>

### SQL 查询

按执行耗时取前五条内核记录，查看还原后的符号名和每个线程使用的寄存器数：

```bash
cprof query before.cprof.db --sql '
  SELECT device_id, kernel_name, duration_us, registers_per_thread
  FROM v_kernels ORDER BY duration_us DESC LIMIT 5'
```

其他 [SQLite 视图](crates/cprof-store/src/lib.rs)包括 `v_syncs`、`v_graph_nodes`、`v_triton_kernels` 和 `v_async_tasks`。建议保留原始数据库，分享数据或导出文件前检查符号名和调用栈里是否含有敏感路径。

## 在线采集

要采集运行中进程的 GPU 事件，目标进程必须已经加载 CUPTI 采集库。用 `run --dormant` 启动服务，后续就能在不重启服务的情况下采集。`cprof` 只为子进程树设置 `CUDA_INJECTION64_PATH`。

```bash
cprof run --dormant -- python3 tests/agent_eval/workload_dormant_worker.py 0 120 &
```

看到 `READY` 后执行 `cprof discover`，找到 `has_cprof_agent` 为 `true` 的工作进程，用它的 PID 替换 `12345`。

```bash
cprof attach --pid 12345 --duration-ms 3000 --out worker.cprof.db
```

如果要排查**同一台主机上两个进程**的偶发停顿，可以同时指定两个 PID。以下命令最多等待 30 秒，遇到至少 15 毫秒的 GPU 空档时触发采集，保留触发点前后各 40 毫秒的上下文。

```bash
cprof attach --pid 12345,12346 --duration-ms 30000 \
  --trigger-idle-ms 15 --pre-ms 40 --post-ms 40 --out spike.cprof.db
```

要改为按同步等待时长触发，使用 `--trigger-sync-ms`。如果 Linux 拒绝外部 Python 采样并报告 `PYTHON_SAMPLE_EPERM`，可改用 `cprof run --python-sample -- …` 启动程序，无需放宽系统权限。

## 智能体集成

在 MCP 客户端中用 `cprof` 的绝对路径启动 `cprof mcp`。服务通过标准输入输出提供 `cprof_doctor`、`cprof_discover`、`cprof_inspect`、`cprof_query` 和 `cprof_diff` 五个工具。采集操作仍由命令行控制。

[性能分析 Skill](skills/cprof-perf-profiling/SKILL.md) · [JSON Schema](schemas/) · [MCP 实现](crates/cprof-cli/src/mcp.rs)

## 参与贡献

[C++ 采集库](agent/src/cupti_agent.cpp)记录 CUDA 事件，[Rust 采集器](crates/cprof-collector/)补充主机采样和 GPU 健康指标。[分析模块](crates/cprof-core/src/inspect.rs)和[对比模块](crates/cprof-diff/)直接读取 SQLite 文件，不依赖原采集主机。

构建 release 版命令行工具后，以普通用户身份运行以下检查。反馈采集问题时，请附上最小复现程序及相关的 `quality.warnings`。

```bash
cargo test --locked --workspace
python3 tests/contract/test_agent_contract.py
```

本项目采用 [Apache 2.0](LICENSE) 许可证。
