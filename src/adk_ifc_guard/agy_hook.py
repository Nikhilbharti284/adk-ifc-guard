"""Google Antigravity CLI (agy) PreToolUse / PostToolUse hook adapter."""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any

from .engine import IfcPolicy, IfcTaintEngine


def evaluate_agy_payload(
    payload: dict[str, Any], phase: str = "pre", engine: IfcTaintEngine | None = None
) -> dict[str, Any]:
    eng = engine or IfcTaintEngine(policy=IfcPolicy(block_subagent_when_tainted=True))
    conv_id = str(payload.get("conversationId") or payload.get("sessionId") or "agy-default")
    tool_call = payload.get("toolCall") if isinstance(payload.get("toolCall"), dict) else {}
    tool_name = str(tool_call.get("name") or payload.get("tool_name") or "")
    tool_args = tool_call.get("args") if isinstance(tool_call.get("args"), dict) else {}

    if not tool_name:
        return {
            "decision": "deny",
            "reason": "ActionGate IFC fail-closed: missing toolCall.name in agy hook payload.",
            "rule_id": "IFC_MALFORMED_PAYLOAD",
        }

    if phase == "post":
        tool_result = payload.get("toolResult", payload.get("result", {}))
        token = eng.observe_tool_result(conv_id, tool_name, tool_result)
        return {"decision": "allow", "tainted": bool(token.get("tainted")), "taintToken": token}

    dec = eng.check_tool_call(session_id=conv_id, tool_name=tool_name, tool_args=tool_args)
    if not dec.allowed:
        return {"decision": "deny", "reason": f"[{dec.rule_id}] {dec.reason}", "receiptHmac": dec.receipt_hmac}
    return {"decision": "allow", "receiptHmac": dec.receipt_hmac}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Google Antigravity CLI (agy) IFC Hook")
    parser.add_argument("--phase", choices=("pre", "post"), default="pre")
    parser.add_argument("--db", default=None)
    args = parser.parse_args(argv)

    raw = sys.stdin.read()
    try:
        payload = json.loads(raw) if raw.strip() else {}
        if not isinstance(payload, dict):
            raise ValueError("Payload must be a JSON object")
    except Exception as exc:
        sys.stdout.write(json.dumps({"decision": "deny", "reason": f"[IFC_FAIL_CLOSED_PARSE] {exc}"}) + "\n")
        return 2

    engine = IfcTaintEngine(db_path=args.db, policy=IfcPolicy(block_subagent_when_tainted=True))
    res = evaluate_agy_payload(payload, phase=args.phase, engine=engine)
    sys.stdout.write(json.dumps(res) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
