"""Translate recorded Google ADK session events into Agentest episodes.

Uses only recorded event data. No ADK runtime, network calls, or model calls.
"""


def _opt_int(val):
    return val if isinstance(val, int) and not isinstance(val, bool) else None


def to_trace(raw: dict, ep) -> None:
    pending = {}

    for event in raw.get("trace") or []:
        if not isinstance(event, dict):
            continue

        author = str(event.get("author") or "")
        ev_start_ns = _opt_int(event.get("start_ns"))
        ev_end_ns = _opt_int(event.get("end_ns"))
        content = event.get("content") or {}
        parts = content.get("parts") or []

        if not isinstance(parts, list):
            continue

        for part in parts:
            if not isinstance(part, dict):
                continue

            text = part.get("text")
            if isinstance(text, str) and text.strip():
                if author not in ("user", "system"):
                    ep.say(text, actor=author)

            function_call = part.get("functionCall") or part.get("function_call")
            if isinstance(function_call, dict):
                name = str(function_call.get("name") or "")
                if not name:
                    continue

                call_id = str(function_call.get("id") or "")
                start_ns = _opt_int(function_call.get("start_ns"))
                if start_ns is None:
                    start_ns = ev_start_ns
                call = ep.add_tool(
                    name=name,
                    arguments=function_call.get("args") or {},
                    actor=author,
                    call_id=call_id,
                    start_ns=start_ns,
                )
                if call_id:
                    pending[call_id] = call
                elif name:
                    pending.setdefault(name, []).append(call)

            function_response = (
                part.get("functionResponse")
                or part.get("function_response")
            )
            if isinstance(function_response, dict):
                call_id = str(function_response.get("id") or "")
                name = str(function_response.get("name") or "")
                call = pending.get(call_id) if call_id else None

                if call is None and name:
                    candidates = pending.get(name)
                    if isinstance(candidates, list) and candidates:
                        call = candidates.pop(0)

                if call is not None:
                    result = function_response.get("response")
                    call.result = result
                    call.error = (
                        isinstance(result, dict) and bool(result.get("error"))
                    ) or bool(event.get("error"))
                    end_ns = _opt_int(function_response.get("end_ns"))
                    if end_ns is None:
                        end_ns = ev_end_ns
                    if end_ns is not None:
                        call.end_ns = end_ns

    for h in raw.get("handoffs") or []:
        if isinstance(h, dict) and h.get("source") and h.get("target"):
            ep.handoff(str(h["source"]), str(h["target"]))

    for dec in raw.get("decisions") or []:
        if not isinstance(dec, dict):
            continue
        action = str(dec.get("action") or "")
        if not action:
            continue
        ep.approval(
            action=action,
            granted=bool(dec.get("granted", False)),
            approver=str(dec.get("approver") or "adk-ifc-guard-automated-ifc"),
            target=str(dec.get("target") or ""),
            policy_version=str(dec.get("policy_version") or ""),
            reason=str(dec.get("reason") or ""),
        )
