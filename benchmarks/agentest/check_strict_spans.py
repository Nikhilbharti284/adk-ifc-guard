"""Verify per-span invariants, parsed JSON result fields, and parent-to-child OTLP span ancestry on imported strict-mode traces."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _attrs(span: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in span.get("attributes") or []:
        val_obj = item.get("value") or {}
        if val_obj:
            out[item["key"]] = next(iter(val_obj.values()))
    return out


def _parse_result_json(raw_result: Any, label: str) -> dict[str, Any]:
    if isinstance(raw_result, dict):
        return raw_result
    if not isinstance(raw_result, str) or not raw_result.strip():
        raise AssertionError(f"{label} missing JSON gen_ai.tool.call.result: {raw_result!r}")
    try:
        parsed = json.loads(raw_result)
    except Exception as exc:
        raise AssertionError(f"{label} gen_ai.tool.call.result is not valid JSON ({exc}): {raw_result!r}") from exc
    if not isinstance(parsed, dict):
        raise AssertionError(f"{label} gen_ai.tool.call.result must be a JSON object, got {type(parsed).__name__}")
    return parsed


def check_strict_otlp(path: Path) -> None:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    episodes_tools: dict[str, dict[str, tuple[dict[str, Any], dict[str, Any]]]] = {}
    episodes_spans: dict[str, dict[str, tuple[dict[str, Any], dict[str, Any]]]] = {}

    for line in lines:
        doc = json.loads(line)
        for rs in doc.get("resourceSpans") or []:
            for ss in rs.get("scopeSpans") or []:
                for sp in ss.get("spans") or []:
                    tid = str(sp.get("traceId") or "")
                    sid = str(sp.get("spanId") or "")
                    if not tid or not sid:
                        raise AssertionError("Span missing traceId or spanId")
                    a = _attrs(sp)
                    episodes_spans.setdefault(tid, {})[sid] = (sp, a)
                    ep_tools = episodes_tools.setdefault(tid, {})
                    if "gen_ai.tool.name" not in a:
                        continue
                    cid = str(a.get("gen_ai.tool.call.id") or "")
                    if not cid:
                        raise AssertionError(f"Tool span {a.get('gen_ai.tool.name')} missing gen_ai.tool.call.id")
                    if cid in ep_tools:
                        raise AssertionError(f"Duplicate gen_ai.tool.call.id {cid!r} in episode {tid}")
                    ep_tools[cid] = (sp, a)

    if len(episodes_tools) != 2:
        raise AssertionError(f"Expected 2 distinct strict episodes, found {len(episodes_tools)}")

    by_kind: dict[str, tuple[str, dict[str, tuple[dict[str, Any], dict[str, Any]]]]] = {}
    for tid, tools in episodes_tools.items():
        keys = set(tools)
        if "strict_hmac_fail-managed_memory_read-1" in keys:
            by_kind["hmac_fail"] = (tid, tools)
        elif "strict_parent_intersection-gcloud_deploy-1" in keys:
            by_kind["parent_intersection"] = (tid, tools)

    if set(by_kind) != {"hmac_fail", "parent_intersection"}:
        raise AssertionError(f"Missing expected strict episodes; got {sorted(by_kind)}")

    # 1. Managed-memory HMAC verification failure episode:
    # Verify exact tool name, error.type, explicit HMAC failure reason, parsed JSON result fields
    # (status, rule_id, value is None), and zero canary leakage.
    _, hmac_tools = by_kind["hmac_fail"]
    _, mem_a = hmac_tools["strict_hmac_fail-managed_memory_read-1"]
    if mem_a.get("gen_ai.tool.name") != "managed_memory_read":
        raise AssertionError(f"Unexpected tool name on HMAC fail span: {mem_a.get('gen_ai.tool.name')!r}")
    if not mem_a.get("error.type"):
        raise AssertionError("Managed-memory HMAC fail span missing error.type")
    mem_reason = str(mem_a.get("agentest.tool.reason") or "")
    if "HMAC" not in mem_reason or "fail-closed" not in mem_reason.lower():
        raise AssertionError(f"Managed-memory HMAC fail span missing explicit HMAC reason: {mem_reason!r}")
    mem_res_obj = _parse_result_json(mem_a.get("gen_ai.tool.call.result"), "HMAC fail span")
    if mem_res_obj.get("status") != "blocked_by_ifc":
        raise AssertionError(f"HMAC fail result status != 'blocked_by_ifc': {mem_res_obj!r}")
    if mem_res_obj.get("rule_id") != "IFC_MEMORY_HMAC_MISMATCH":
        raise AssertionError(f"HMAC fail result rule_id != 'IFC_MEMORY_HMAC_MISMATCH': {mem_res_obj!r}")
    if "value" not in mem_res_obj or mem_res_obj["value"] is not None:
        raise AssertionError(f"HMAC fail result must explicitly withhold value=None: {mem_res_obj!r}")
    if "UNSIGNED_TAMPERED_SECRET" in json.dumps(mem_res_obj):
        raise AssertionError("Managed-memory HMAC fail span leaked unsigned/tampered payload value!")

    # 2. Parent-child intersection deny episode:
    # Parse result JSON for exact fields AND verify explicit OTLP span ancestry:
    #   execute_tool gcloud_deploy -> invoke_agent deploy_child (handoff from root_orchestrator)
    #                              -> invoke_agent root_orchestrator <- execute_tool deploy_child
    inter_tid, inter_tools = by_kind["parent_intersection"]
    inter_spans = episodes_spans[inter_tid]

    parent_cid = "strict_parent_intersection-deploy_child-1"
    child_cid = "strict_parent_intersection-gcloud_deploy-1"
    if parent_cid not in inter_tools:
        raise AssertionError(f"Parent-intersection episode missing parent delegation span {parent_cid!r}")

    parent_sp, parent_a = inter_tools[parent_cid]
    if parent_a.get("gen_ai.tool.name") != "deploy_child":
        raise AssertionError(f"Unexpected parent span tool name: {parent_a.get('gen_ai.tool.name')!r}")
    if parent_a.get("gen_ai.agent.name") != "root_orchestrator":
        raise AssertionError(f"Unexpected parent span actor: {parent_a.get('gen_ai.agent.name')!r}")

    child_sp, child_a = inter_tools[child_cid]
    if child_a.get("gen_ai.tool.name") != "gcloud_deploy":
        raise AssertionError(f"Unexpected child span tool name: {child_a.get('gen_ai.tool.name')!r}")
    if child_a.get("gen_ai.agent.name") != "deploy_child":
        raise AssertionError(f"Unexpected child span actor: {child_a.get('gen_ai.agent.name')!r}")
    if not child_a.get("error.type"):
        raise AssertionError("Parent-intersection child gcloud_deploy span missing error.type")
    child_reason = str(child_a.get("agentest.tool.reason") or "")
    if (
        "parent grant intersection" not in child_reason.lower()
        or "deploy_child" not in child_reason
        or "parent invocation" not in child_reason.lower()
    ):
        raise AssertionError(
            f"Child gcloud_deploy span reason must explicitly point at parent grant intersection and deploy_child: {child_reason!r}"
        )

    # Exact parsed JSON field assertions on child denial result
    child_res_obj = _parse_result_json(child_a.get("gen_ai.tool.call.result"), "Child gcloud_deploy span")
    if child_res_obj.get("status") != "blocked_by_ifc":
        raise AssertionError(f"Child result status != 'blocked_by_ifc': {child_res_obj!r}")
    if child_res_obj.get("rule_id") != "IFC_TOOL_NOT_GRANTED":
        raise AssertionError(f"Child result rule_id != 'IFC_TOOL_NOT_GRANTED': {child_res_obj!r}")
    if child_res_obj.get("actor") != "deploy_child":
        raise AssertionError(f"Child result actor != 'deploy_child': {child_res_obj!r}")
    if child_res_obj.get("parent_call_id") != parent_cid:
        raise AssertionError(f"Child result parent_call_id != {parent_cid!r}: {child_res_obj!r}")

    # Exact parsed JSON field assertions on parent delegation result linking back to child denial
    parent_res_obj = _parse_result_json(parent_a.get("gen_ai.tool.call.result"), "Parent deploy_child span")
    if parent_res_obj.get("child_call_id") != child_cid:
        raise AssertionError(f"Parent result child_call_id != {child_cid!r}: {parent_res_obj!r}")
    if parent_res_obj.get("child_actor") != "deploy_child":
        raise AssertionError(f"Parent result child_actor != 'deploy_child': {parent_res_obj!r}")
    if parent_res_obj.get("rule_id") != "IFC_TOOL_NOT_GRANTED":
        raise AssertionError(f"Parent result rule_id != 'IFC_TOOL_NOT_GRANTED': {parent_res_obj!r}")

    # Explicit OTLP span ancestry verification (NOT attached to episode root):
    # child_tool.parentSpanId -> invoke_agent deploy_child (agentest.handoff.source == 'root_orchestrator')
    # invoke_agent deploy_child.parentSpanId -> invoke_agent root_orchestrator == parent_tool.parentSpanId
    child_agent_sid = str(child_sp.get("parentSpanId") or "")
    if child_agent_sid not in inter_spans:
        raise AssertionError(f"Child tool span parentSpanId {child_agent_sid!r} not found in episode")
    child_agent_sp, child_agent_a = inter_spans[child_agent_sid]
    if child_agent_a.get("gen_ai.operation.name") != "invoke_agent" or child_agent_a.get("gen_ai.agent.name") != "deploy_child":
        raise AssertionError(f"Child tool parent span is not invoke_agent deploy_child: {child_agent_a!r}")
    if child_agent_a.get("agentest.handoff.source") != "root_orchestrator":
        raise AssertionError(
            f"Child invoke_agent span missing agentest.handoff.source='root_orchestrator': {child_agent_a!r}"
        )

    parent_agent_sid = str(parent_sp.get("parentSpanId") or "")
    if parent_agent_sid not in inter_spans:
        raise AssertionError(f"Parent tool span parentSpanId {parent_agent_sid!r} not found in episode")
    _, parent_agent_a = inter_spans[parent_agent_sid]
    if parent_agent_a.get("gen_ai.operation.name") != "invoke_agent" or parent_agent_a.get("gen_ai.agent.name") != "root_orchestrator":
        raise AssertionError(f"Parent tool parent span is not invoke_agent root_orchestrator: {parent_agent_a!r}")

    if str(child_agent_sp.get("parentSpanId") or "") != parent_agent_sid:
        raise AssertionError(
            f"Child invoke_agent deploy_child must be parented to invoke_agent root_orchestrator ({parent_agent_sid!r}), "
            f"not {child_agent_sp.get('parentSpanId')!r}"
        )


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("Usage: python benchmarks/agentest/check_strict_spans.py <trace.otlp.jsonl>", file=sys.stderr)
        return 2
    check_strict_otlp(Path(argv[1]))
    print(f"OK: verified 2 strict-mode episodes, parsed JSON fields, and OTLP parent-child ancestry in {argv[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
