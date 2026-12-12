#!/usr/bin/env python3
"""Automated AI-Agent Contract & Integration Verification for cprof."""
import json
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
CPROF = ROOT / "target" / "release" / "cprof"
SKILL = ROOT / "skills" / "cprof-perf-profiling" / "SKILL.md"
SCHEMAS = ROOT / "schemas"


def run_json(args: list[str]) -> dict:
    proc = subprocess.run([str(CPROF), *args], capture_output=True, text=True, check=True)
    return json.loads(proc.stdout)


def test_doctor_contract():
    doc = run_json(["doctor"])
    assert doc["schema_version"] == "1.0"
    assert isinstance(doc["capabilities"]["dormant_preload_attach"], bool)
    assert isinstance(doc["capabilities"]["shm_multi_process_trigger"], bool)
    assert doc["is_root"] is False


def test_schemas_exist_and_valid():
    expected = [
        "doctor.schema.json",
        "discover.schema.json",
        "capture.schema.json",
        "inspect.schema.json",
        "diff.schema.json",
        "query.schema.json",
    ]
    for name in expected:
        p = SCHEMAS / name
        assert p.exists(), f"missing schema {p}"
        data = json.loads(p.read_text())
        assert "$schema" in data or "properties" in data


def test_skill_budget_and_commands():
    text = SKILL.read_text()
    words = len(text.split())
    assert words < 1200, f"SKILL.md too verbose for agent context ({words} words)"
    for cmd in ["cprof doctor", "cprof discover", "cprof run", "cprof attach", "cprof inspect", "cprof diff", "cprof query", "cprof mcp"]:
        assert cmd in text, f"SKILL.md missing command {cmd}"


def test_mcp_stdio_handshake_and_tool_call():
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "cprof_doctor", "arguments": {}}},
    ]
    payload = "\n".join(json.dumps(r) for r in reqs) + "\n"
    proc = subprocess.run([str(CPROF), "mcp"], input=payload, capture_output=True, text=True, check=True)
    lines = [json.loads(l) for l in proc.stdout.strip().splitlines() if l.strip()]
    assert len(lines) == 3
    assert lines[0]["result"]["serverInfo"]["name"] == "cprof"
    tool_names = {t["name"] for t in lines[1]["result"]["tools"]}
    assert {"cprof_doctor", "cprof_discover", "cprof_inspect", "cprof_diff", "cprof_query"} <= tool_names
    doc = json.loads(lines[2]["result"]["content"][0]["text"])
    assert doc["schema_version"] == "1.0"


if __name__ == "__main__":
    test_doctor_contract()
    test_schemas_exist_and_valid()
    test_skill_budget_and_commands()
    test_mcp_stdio_handshake_and_tool_call()
    print("ALL AGENT CONTRACT TESTS PASSED!")
