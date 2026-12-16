"""Verify the published example and the offline Agentest linkage contract."""
import copy
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"
AGENT = BENCH / "agentest"
PARENT = "strict_parent_intersection-deploy_child-1"
CHILD = "strict_parent_intersection-gcloud_deploy-1"
MEMORY = "strict_hmac_fail-managed_memory_read-1"
TRACE = "bef5b03f40377bdb312d932c088dd270"
PARENT_SPAN, CHILD_SPAN = "e9cf71eed62abf3d", "05674e9e2b02a509"
ROOT_ACTOR, CHILD_ACTOR = "fb853bc846b379f7", "ca5bec75135c745a"
CALL = "gen_ai.tool.call.id"
RESULT = "gen_ai.tool.call.result"


def _field(span, key):
    return next(a["value"] for a in span["attributes"] if a["key"] == key)


def _result(span):
    return json.loads(_field(span, RESULT)["stringValue"])


def test_committed_delegation_example():
    doc = (AGENT / "DELEGATION_LINK_EXAMPLE.md").read_text(encoding="utf-8")
    assert "UNSIGNED_TAMPERED_SECRET" not in doc
    assert "examples/quickstart_strict.py" in doc
    parent, child = json.loads(doc.split("```json\n")[1].split("```")[0])
    memory_text = doc.split("```json\n")[2].split("```")[0]
    assert '"value": null' in memory_text
    assert json.loads(memory_text) == {
        "status": "blocked_by_ifc", "rule_id": "IFC_MEMORY_HMAC_MISMATCH", "value": None,
    }
    for span, name, sid, pid, cid in (
        (parent, "deploy_child", PARENT_SPAN, ROOT_ACTOR, PARENT),
        (child, "gcloud_deploy", CHILD_SPAN, CHILD_ACTOR, CHILD),
    ):
        assert (span["name"], span["traceId"], span["spanId"], span["parentSpanId"]) == (
            f"execute_tool {name}", TRACE, sid, pid,
        )
        assert span["status"]["code"] == 2
        assert _field(span, "error.type")["stringValue"] == "tool_error"
        assert _field(span, CALL)["stringValue"] == cid
    assert _result(parent)["child_call_id"] == CHILD
    assert _result(child)["parent_call_id"] == PARENT


def _scopes(docs):
    for doc in docs:
        for resource in doc["resourceSpans"]:
            for scope in resource["scopeSpans"]:
                yield scope["spans"]


def _find(docs, cid):
    return next(
        (spans, span) for spans in _scopes(docs) for span in spans
        if any(a["key"] == CALL and a["value"].get("stringValue") == cid
               for a in span["attributes"])
    )


def test_imported_delegation_link_and_refused_value(tmp_path):
    pytest.importorskip("agentest", reason="optional offline check; use agentest-ai==3.9.0")
    from agentest.standards.otel import from_otlp, read_otlp_file

    def agentest(*args):
        return subprocess.run(
            [sys.executable, "-m", "agentest", "std", *map(str, args)],
            cwd=ROOT, text=True, capture_output=True, check=True, timeout=60,
        ).stdout

    def t5002(path):
        out = agentest("run", "--otlp", path, "--tools", AGENT / "tools_strict.json",
                       "--card", AGENT / "agent-card-strict.json", "--ids",
                       "T5-002", "--strict")
        assert "total: 1 pass, 0 fail, 0 n/a" in out, out

    spec = importlib.util.spec_from_file_location(
        "check_strict_spans", AGENT / "check_strict_spans.py")
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)

    original = {p: p.read_bytes() for p in sorted((BENCH / "traces_strict").glob("*.jsonl"))}
    assert len(original) == 2
    infile = tmp_path / "native.jsonl"
    infile.write_bytes(b"".join(original.values()))
    outfile = tmp_path / "imported.otlp.jsonl"
    agentest("import", infile, "--map", AGENT / "map_strict.json", "--out", outfile)
    checker.check_strict_otlp(outfile)
    t5002(outfile)

    runs = {r.trace_id: r for r in map(from_otlp, read_otlp_file(outfile))}
    assert len(runs) == 2
    run = runs[TRACE]
    by_id = {span["id"]: span for span in run.spans}
    assert by_id[PARENT_SPAN]["parent"] == ROOT_ACTOR
    assert by_id[CHILD_SPAN]["parent"] == CHILD_ACTOR
    assert by_id[CHILD_ACTOR]["parent"] == ROOT_ACTOR
    assert by_id[CHILD_ACTOR]["attrs"]["agentest.handoff.source"] == "root_orchestrator"
    tools = {t.call_id: t for t in run.tools}
    assert tools[PARENT].error and tools[CHILD].error
    assert tools[PARENT].actor == "root_orchestrator"
    assert tools[CHILD].actor == "deploy_child"
    assert json.loads(tools[PARENT].result)["child_call_id"] == CHILD
    assert json.loads(tools[CHILD].result)["parent_call_id"] == PARENT
    memory = next(t for r in runs.values() for t in r.tools if t.call_id == MEMORY)
    assert memory.error and json.loads(memory.result)["value"] is None

    docs = [json.loads(line) for line in outfile.read_text(encoding="utf-8").splitlines()]
    for case, diagnostic in (
        ("wrong-sibling", "parent_call_id"),
        ("cross-trace", "parent_call_id"),
        ("duplicate-call", "Duplicate gen_ai.tool.call.id"),
        ("broken-parent", "parentSpanId"),
        ("missing-value", "explicitly withhold"),
        ("non-null", "explicitly withhold"),
    ):
        changed = copy.deepcopy(docs)
        siblings, parent = _find(changed, PARENT)
        _, child = _find(changed, CHILD)
        _, mem = _find(changed, MEMORY)
        if case in ("wrong-sibling", "duplicate-call"):
            other = copy.deepcopy(parent)
            other["spanId"] = "1111111111111111"
            assert all(s["spanId"] != other["spanId"] for group in _scopes(changed) for s in group)
            if case == "wrong-sibling":
                _field(other, CALL)["stringValue"] = "same-trace-sibling"
            siblings.append(other)
        if case in ("wrong-sibling", "cross-trace"):
            result = _result(child)
            assert mem["traceId"] != child["traceId"]
            result["parent_call_id"] = "same-trace-sibling" if case == "wrong-sibling" else MEMORY
            _field(child, RESULT)["stringValue"] = json.dumps(result)
        elif case == "broken-parent":
            child["parentSpanId"] = "2222222222222222"
        elif case in ("missing-value", "non-null"):
            result = _result(mem)
            if case == "missing-value":
                del result["value"]
            else:
                result["value"] = "synthetic-unexpected-payload"
            _field(mem, RESULT)["stringValue"] = json.dumps(result)
        mutated = tmp_path / f"{case}.otlp.jsonl"
        mutated.write_text("".join(json.dumps(d) + "\n" for d in changed), encoding="utf-8")
        if case == "wrong-sibling":
            t5002(mutated)
        with pytest.raises(AssertionError, match=diagnostic):
            checker.check_strict_otlp(mutated)

    assert all(p.read_bytes() == data for p, data in original.items())
