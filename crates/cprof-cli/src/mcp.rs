use anyhow::Result;
use cprof_collector::procfs::{discover_processes, run_doctor};
use cprof_core::inspect::{inspect_trace, InspectOptions};
use cprof_diff::diff_traces;
use cprof_store::TraceStore;
use serde_json::{json, Value};
use std::io::{self, BufRead, Write};

fn tools_list() -> Value {
    json!({
        "tools": [
            {
                "name": "cprof_doctor",
                "description": "Inspect Linux host capabilities, GPUs, CUDA/CUPTI agent availability, and unprivileged profiling support.",
                "inputSchema": { "type": "object", "properties": {}, "additionalProperties": false }
            },
            {
                "name": "cprof_discover",
                "description": "Discover CUDA workers, API/scheduler processes, dataloaders, and live cprof agent sockets.",
                "inputSchema": {
                    "type": "object",
                    "properties": { "root_pid": { "type": "integer" } },
                    "additionalProperties": false
                }
            },
            {
                "name": "cprof_inspect",
                "description": "Progressively inspect a .cprof.db trace (L0 summary -> L1 gap/graph/sync drill-down -> L2 full detail) with token budgeting.",
                "inputSchema": {
                    "type": "object",
                    "required": ["trace_path"],
                    "properties": {
                        "trace_path": { "type": "string" },
                        "level": { "type": "string", "enum": ["l0", "l1", "l2"] },
                        "budget_tokens": { "type": "integer" },
                        "gap_rank": { "type": "integer" },
                        "graph_id": { "type": "integer" },
                        "only_syncs": { "type": "boolean" },
                        "only_triton": { "type": "boolean" },
                        "only_async": { "type": "boolean" }
                    },
                    "additionalProperties": false
                }
            },
            {
                "name": "cprof_diff",
                "description": "Statistically compare two .cprof.db traces with step alignment, Delta Waterfall decomposition, Bootstrap 95% CI, Mann-Whitney U test, and thermal/clock confounder checks.",
                "inputSchema": {
                    "type": "object",
                    "required": ["before_trace", "after_trace"],
                    "properties": {
                        "before_trace": { "type": "string" },
                        "after_trace": { "type": "string" },
                        "comm_regex": { "type": "string" }
                    },
                    "additionalProperties": false
                }
            },
            {
                "name": "cprof_query",
                "description": "Run a read-only SQL query against a .cprof.db trace (pre-built views: v_kernels, v_syncs, v_graph_nodes, v_triton_kernels, v_async_tasks; tables: events, strings, graph_nodes, python_samples, gpu_health, triggers).",
                "inputSchema": {
                    "type": "object",
                    "required": ["trace_path", "sql"],
                    "properties": {
                        "trace_path": { "type": "string" },
                        "sql": { "type": "string" },
                        "limit": { "type": "integer" }
                    },
                    "additionalProperties": false
                }
            }
        ]
    })
}

fn call_tool(name: &str, args: &Value) -> Result<Value> {
    match name {
        "cprof_doctor" => Ok(serde_json::to_value(run_doctor())?),
        "cprof_discover" => {
            let root = args.get("root_pid").and_then(|v| v.as_u64()).map(|v| v as u32);
            Ok(serde_json::to_value(discover_processes(root))?)
        }
        "cprof_inspect" => {
            let trace_path = args
                .get("trace_path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("missing trace_path"))?;
            let mut opts = InspectOptions::default();
            if let Some(l) = args.get("level").and_then(|v| v.as_str()) {
                opts.level = l.to_string();
            }
            if let Some(b) = args.get("budget_tokens").and_then(|v| v.as_u64()) {
                opts.budget_tokens = b as usize;
            }
            if let Some(g) = args.get("gap_rank").and_then(|v| v.as_u64()) {
                opts.gap_rank = Some(g as usize);
            }
            if let Some(gid) = args.get("graph_id").and_then(|v| v.as_u64()) {
                opts.graph_id = Some(gid as u32);
            }
            if let Some(s) = args.get("only_syncs").and_then(|v| v.as_bool()) {
                opts.only_syncs = s;
            }
            if let Some(t) = args.get("only_triton").and_then(|v| v.as_bool()) {
                opts.only_triton = t;
            }
            if let Some(a) = args.get("only_async").and_then(|v| v.as_bool()) {
                opts.only_async = a;
            }
            Ok(serde_json::to_value(inspect_trace(trace_path, &opts)?)?)
        }
        "cprof_diff" => {
            let before = args
                .get("before_trace")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("missing before_trace"))?;
            let after = args
                .get("after_trace")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("missing after_trace"))?;
            let comm = args.get("comm_regex").and_then(|v| v.as_str());
            Ok(serde_json::to_value(diff_traces(before, after, comm)?)?)
        }
        "cprof_query" => {
            let trace_path = args
                .get("trace_path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("missing trace_path"))?;
            let sql = args
                .get("sql")
                .and_then(|v| v.as_str())
                .ok_or_else(|| anyhow::anyhow!("missing sql"))?;
            let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(200) as usize;
            let store = TraceStore::open_readonly(trace_path)?;
            Ok(serde_json::to_value(store.query_sql(trace_path, sql, limit)?)?)
        }
        _ => anyhow::bail!("unknown tool: {}", name),
    }
}

pub fn serve_stdio() -> Result<()> {
    let stdin = io::stdin();
    let mut stdout = io::stdout();

    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let req: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                let err = json!({"jsonrpc":"2.0","id":null,"error":{"code":-32700,"message":e.to_string()}});
                writeln!(stdout, "{}", err)?;
                stdout.flush()?;
                continue;
            }
        };
        let id = req.get("id").cloned().unwrap_or(Value::Null);
        let method = req.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let resp = match method {
            "initialize" => json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "protocolVersion": "2024-11-05",
                    "serverInfo": { "name": "cprof", "version": env!("CARGO_PKG_VERSION") },
                    "capabilities": { "tools": {} }
                }
            }),
            "notifications/initialized" => continue,
            "tools/list" => json!({ "jsonrpc": "2.0", "id": id, "result": tools_list() }),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or(json!({}));
                let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
                let args = params.get("arguments").cloned().unwrap_or(json!({}));
                match call_tool(name, &args) {
                    Ok(val) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "content": [{ "type": "text", "text": serde_json::to_string_pretty(&val)? }]
                        }
                    }),
                    Err(e) => json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "isError": true,
                            "content": [{ "type": "text", "text": e.to_string() }]
                        }
                    }),
                }
            }
            _ => json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": -32601, "message": format!("method not found: {}", method) }
            }),
        };
        writeln!(stdout, "{}", resp)?;
        stdout.flush()?;
    }
    Ok(())
}
