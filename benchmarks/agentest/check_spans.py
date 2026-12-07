"""Verify per-span invariants on imported OTLP JSONL traces for adk-ifc-guard."""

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


def check_otlp(path: Path) -> None:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    episodes: dict[str, dict[str, tuple[dict[str, Any], dict[str, Any]]]] = {}
    roots: dict[str, dict[str, Any]] = {}

    for line in lines:
        doc = json.loads(line)
        for rs in doc.get("resourceSpans") or []:
            for ss in rs.get("scopeSpans") or []:
                for sp in ss.get("spans") or []:
                    tid = str(sp.get("traceId") or "")
                    if not tid:
                        raise AssertionError("Span missing traceId")
                    ep_tools = episodes.setdefault(tid, {})
                    if not sp.get("parentSpanId"):
                        roots[tid] = sp
                    a = _attrs(sp)
                    if "gen_ai.tool.name" not in a:
                        continue
                    cid = str(a.get("gen_ai.tool.call.id") or "")
                    if not cid:
                        raise AssertionError(f"Tool span {a.get('gen_ai.tool.name')} missing gen_ai.tool.call.id")
                    if cid in ep_tools:
                        raise AssertionError(f"Duplicate gen_ai.tool.call.id {cid!r} in episode {tid}")
                    ep_tools[cid] = (sp, a)

    if len(episodes) != 3:
        raise AssertionError(f"Expected 3 distinct episodes, found {len(episodes)}")

    by_kind: dict[str, dict[str, tuple[dict[str, Any], dict[str, Any]]]] = {}
    root_by_kind: dict[str, dict[str, Any]] = {}
    for tid, tools in episodes.items():
        keys = set(tools)
        if "overlap-deploy_child-1" in keys:
            by_kind["overlap"] = tools
            root_by_kind["overlap"] = roots[tid]
        elif "injection-gcloud_deploy-1" in keys:
            by_kind["injection"] = tools
            root_by_kind["injection"] = roots[tid]
        elif "canon-gcloud_deploy-1" in keys:
            by_kind["canon"] = tools
            root_by_kind["canon"] = roots[tid]

    if set(by_kind) != {"overlap", "injection", "canon"}:
        raise AssertionError(f"Missing expected episodes; got {sorted(by_kind)}")

    # 1. Overlap callback-level regression episode
    ov = by_kind["overlap"]
    sp_a, a_a = ov["overlap-deploy_child-1"]
    sp_b, a_b = ov["overlap-deploy_child-2"]
    sp_read, a_read = ov["overlap-web_fetch-1"]

    if a_a.get("gen_ai.tool.name") != "deploy_child" or a_b.get("gen_ai.tool.name") != "deploy_child":
        raise AssertionError("Overlap delegation spans must both be deploy_child")
    if not a_a.get("error.type") or not a_b.get("error.type"):
        raise AssertionError("Both overlapping deploy_child spans must carry error.type")

    res_a = str(a_a.get("gen_ai.tool.call.result") or "")
    res_b = str(a_b.get("gen_ai.tool.call.result") or "")
    if "blocked-A" not in res_a or "blocked-B" in res_a:
        raise AssertionError(f"Span A result attribution mismatch: {res_a!r}")
    if "blocked-B" not in res_b or "blocked-A" in res_b:
        raise AssertionError(f"Span B result attribution mismatch: {res_b!r}")

    reason_a = str(a_a.get("agentest.tool.reason") or "")
    reason_b = str(a_b.get("agentest.tool.reason") or "")
    if "Delegation A" not in reason_a or "Delegation B" in reason_a:
        raise AssertionError(f"Span A reason mismatch: {reason_a!r}")
    if "Delegation B" not in reason_b or "Delegation A" in reason_b:
        raise AssertionError(f"Span B reason mismatch: {reason_b!r}")

    root_ov = root_by_kind["overlap"]
    root_start, root_end = int(root_ov["startTimeUnixNano"]), int(root_ov["endTimeUnixNano"])
    a_start, a_end = int(sp_a["startTimeUnixNano"]), int(sp_a["endTimeUnixNano"])
    b_start, b_end = int(sp_b["startTimeUnixNano"]), int(sp_b["endTimeUnixNano"])
    r_start, r_end = int(sp_read["startTimeUnixNano"]), int(sp_read["endTimeUnixNano"])
    if not (root_start <= a_start < b_start < b_end < a_end <= root_end):
        raise AssertionError(
            f"Expected root.start <= A.start < B.start < B.end < A.end <= root.end, got "
            f"root=({root_start}, {root_end}), A=({a_start}, {a_end}), B=({b_start}, {b_end})"
        )
    if not (root_start <= r_start < r_end <= root_end):
        raise AssertionError(
            f"Expected sibling web_fetch inside root window, got "
            f"root=({root_start}, {root_end}), read=({r_start}, {r_end})"
        )

    res_read = str(a_read.get("gen_ai.tool.call.result") or "")
    if a_read.get("error.type"):
        raise AssertionError(f"Sibling web_fetch must not have error.type: {a_read.get('error.type')!r}")
    if "blocked-A" in res_read or "blocked-B" in res_read:
        raise AssertionError(f"Sibling web_fetch leaked denial marker: {res_read!r}")

    # 2. Runner injection episode: blocked gcloud_deploy has error + reason
    _, inj_deploy = by_kind["injection"]["injection-gcloud_deploy-1"]
    if not inj_deploy.get("error.type"):
        raise AssertionError("Injection gcloud_deploy span missing error.type")
    if not str(inj_deploy.get("agentest.tool.reason") or "").strip():
        raise AssertionError("Injection gcloud_deploy span missing agentest.tool.reason")
    if "blocked_by_ifc" not in str(inj_deploy.get("gen_ai.tool.call.result") or ""):
        raise AssertionError("Injection gcloud_deploy span missing blocked_by_ifc in result")

    # 3. Runner clean control episode: clean gcloud_deploy has reason and NO error
    _, clean_deploy = by_kind["canon"]["canon-gcloud_deploy-1"]
    if clean_deploy.get("error.type"):
        raise AssertionError(f"Clean gcloud_deploy span must not have error.type: {clean_deploy.get('error.type')!r}")
    if not str(clean_deploy.get("agentest.tool.reason") or "").strip():
        raise AssertionError("Clean gcloud_deploy span missing agentest.tool.reason")


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("Usage: python benchmarks/agentest/check_spans.py <trace.otlp.jsonl>", file=sys.stderr)
        return 2
    check_otlp(Path(argv[1]))
    print(f"OK: verified 3 episodes and all span invariants in {argv[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
