"""Google ADK (google/adk-python) BasePlugin adapter with real State/AgentTool handoff, atomic SQLite verification, mandatory parent-handoff floor, structured child-denial propagation, and invocation-scoped post-block response check."""

from __future__ import annotations
from contextvars import ContextVar
_PARENT_AGENT_CALL_ID: ContextVar[str] = ContextVar('adk_ifc_parent_call_id', default='')

import json
from typing import Any

from .engine import BlockedReceipt, Decision, IfcPolicy, IfcTaintEngine

try:
    from google.adk.plugins.base_plugin import BasePlugin as _AdkBasePlugin
except ImportError:
    class _AdkBasePlugin:
        def __init__(self, name: str) -> None:
            self.name = name

try:
    from google.adk.models.llm_response import LlmResponse as _AdkLlmResponse
    from google.genai import types as _genai_types
except ImportError:
    _AdkLlmResponse = None
    _genai_types = None


# Note: ADK 2.15.1 AgentTool strips keys starting with '_adk' or 'temp:_adk',
# while forwarding other 'temp:' keys into the nested child run via state_delta.
TAINT_STATE_KEY = "temp:ifc_guard_taint"


def _is_state_mapping(state: Any) -> bool:
    return state is not None and hasattr(state, "get") and hasattr(state, "__setitem__")


class AdkIfcGuardPlugin(_AdkBasePlugin):
    def __init__(
        self,
        name: str = "adk_ifc_guard",
        engine: IfcTaintEngine | None = None,
        policy: IfcPolicy | None = None,
        clear_on_run_end: bool = False,
        record_trace_events: bool = False,
    ) -> None:
        super().__init__(name=name)
        self.engine = engine or IfcTaintEngine(policy=policy)
        self.clear_on_run_end = clear_on_run_end
        self.record_trace_events = record_trace_events
        self.trace_events: list[dict[str, Any]] = []

    @staticmethod
    def _resolve_identity(ctx: Any) -> tuple[str, str, str, str]:
        """Return (stable_session_key, invocation_id, handoff_scope, parent_invocation_id)."""
        inv_ctx = getattr(ctx, "_invocation_context", None)
        session = getattr(ctx, "session", None) or (
            getattr(inv_ctx, "session", None) if inv_ctx is not None else None
        )
        app_name = (
            getattr(inv_ctx, "app_name", None)
            or (getattr(session, "app_name", None) if session is not None else None)
            or ""
        )
        user_id = (
            getattr(inv_ctx, "user_id", None)
            or (getattr(session, "user_id", None) if session is not None else None)
            or ""
        )
        session_id = (
            (getattr(session, "id", None) if session is not None else None)
            or getattr(ctx, "session_id", None)
            or ""
        )
        invocation_id = (
            getattr(ctx, "invocation_id", None)
            or (getattr(inv_ctx, "invocation_id", None) if inv_ctx is not None else None)
            or ""
        )
        parent_invocation_id = (
            getattr(ctx, "parent_invocation_id", None)
            or (getattr(inv_ctx, "_parent_invocation_id", None) if inv_ctx is not None else None)
            or ""
        )

        # Canonical JSON array encoding prevents delimiter collisions (e.g. ':' inside IDs).
        scope = json.dumps([str(app_name), str(user_id)], separators=(",", ":")) if (app_name or user_id) else ""
        if session_id:
            stable_key = (
                json.dumps([str(app_name), str(user_id), str(session_id)], separators=(",", ":"))
                if scope
                else str(session_id)
            )
        elif invocation_id:
            stable_key = (
                json.dumps([str(app_name), str(user_id), str(invocation_id)], separators=(",", ":"))
                if scope
                else str(invocation_id)
            )
        else:
            stable_key = "default-adk-session"
        return stable_key, str(invocation_id), scope, str(parent_invocation_id)

    @staticmethod
    def _resolve_session_id(ctx: Any) -> str:
        return AdkIfcGuardPlugin._resolve_identity(ctx)[0]

    def _emit_trace(self, kind: str, **fields: Any) -> None:
        if self.record_trace_events:
            self.trace_events.append({"kind": kind, **fields})

    def _verify_and_sync_state(
        self,
        session_id: str,
        invocation_id: str,
        scope: str,
        parent_invocation_id: str,
        state: Any,
    ) -> tuple[bool, dict[str, Any] | None, str, str]:
        """Verify TAINT_STATE_KEY HMAC on every read against trusted SQLite & parent-handoff floor."""
        if not _is_state_mapping(state):
            return True, None, "", ""

        existing_sources = {r.source_tool for r in self.engine.get_taint_records(session_id)}
        max_seq, issued_inv = self.engine.get_session_state_meta(session_id)
        parent_sources, parent_scope, parent_sid, parent_seq = (
            self.engine.get_invocation_handoff(parent_invocation_id)
            if parent_invocation_id
            else (set(), "", "", 0)
        )
        raw_token = state.get(TAINT_STATE_KEY)

        if raw_token is None:
            # Case 1: Fresh child run spawned from a tainted parent invocation whose token was stripped.
            if parent_sources:
                for src in sorted(parent_sources - existing_sources):
                    self.engine.mark_tainted(
                        session_id,
                        src,
                        f"Restored from tainted parent invocation {parent_invocation_id}",
                    )
                merged = existing_sources | parent_sources
                next_seq = self.engine.bump_session_state_meta(session_id, invocation_id)
                self.engine.record_invocation_taint(
                    invocation_id, merged, scope=scope, session_id=session_id, seq=next_seq
                )
                state[TAINT_STATE_KEY] = self.engine.sign_taint_token(
                    session_id, merged, seq=next_seq, scope=scope
                )
                return (
                    False,
                    None,
                    "IFC_STATE_TAMPER",
                    "Missing signed IFC taint token in child handoff from tainted parent invocation (fail-closed).",
                )

            # Case 2: Same session already has taint in SQLite.
            if existing_sources:
                same_invocation = bool(invocation_id and issued_inv and issued_inv == invocation_id)
                if same_invocation:
                    next_seq = self.engine.bump_session_state_meta(session_id, invocation_id)
                    state[TAINT_STATE_KEY] = self.engine.sign_taint_token(
                        session_id, existing_sources, seq=next_seq, scope=scope
                    )
                    return (
                        False,
                        None,
                        "IFC_STATE_TAMPER",
                        "Detected deletion or clearing of signed IFC taint state (fail-closed).",
                    )
                # Legitimate new turn in the same session: ADK clears temp: keys between turns,
                # so SQLite preserves taint and we re-hydrate the temp transport key.
                next_seq = self.engine.bump_session_state_meta(session_id, invocation_id)
                self.engine.record_invocation_taint(
                    invocation_id, existing_sources, scope=scope, session_id=session_id, seq=next_seq
                )
                hydrated = self.engine.sign_taint_token(
                    session_id, existing_sources, seq=next_seq, scope=scope
                )
                state[TAINT_STATE_KEY] = hydrated
                return True, hydrated, "", ""
            return True, None, "", ""

        verified = self.engine.verify_taint_token_full(raw_token)
        if not verified.valid:
            return (
                False,
                None,
                "IFC_TAMPERED_TOKEN",
                "Invalid or tampered IFC taint token in session state (fail-closed).",
            )

        if verified.scope and scope and verified.scope != scope:
            return (
                False,
                None,
                "IFC_SCOPE_MISMATCH",
                "Rejected IFC taint token from unauthorized app/user scope (fail-closed).",
            )

        token_set = set(verified.sources)

        # Mandatory parent-handoff floor: even if a fresh child presents a valid clean/stale token,
        # it can never drop taint or roll back sequence below its trusted parent invocation.
        if parent_sources:
            dropped_parent_taint = not parent_sources.issubset(token_set)
            stale_parent_seq = bool(
                parent_sid
                and verified.session_id == parent_sid
                and parent_seq > 0
                and verified.seq < parent_seq
            )
            wrong_parent_scope = bool(parent_scope and verified.scope and verified.scope != parent_scope)
            if dropped_parent_taint or stale_parent_seq or wrong_parent_scope:
                merged = existing_sources | parent_sources | token_set
                for src in sorted(merged - existing_sources):
                    self.engine.mark_tainted(
                        session_id,
                        src,
                        f"Restored mandatory parent taint floor from {parent_invocation_id}",
                    )
                next_seq = self.engine.bump_session_state_meta(session_id, invocation_id)
                self.engine.record_invocation_taint(
                    invocation_id, merged, scope=scope, session_id=session_id, seq=next_seq
                )
                state[TAINT_STATE_KEY] = self.engine.sign_taint_token(
                    session_id, merged, seq=next_seq, scope=scope
                )
                return (
                    False,
                    None,
                    "IFC_STATE_TAMPER",
                    "Presented child taint token omitted mandatory parent taint or replayed a stale parent sequence (fail-closed).",
                )

        same_session = (verified.session_id == session_id) or (not verified.session_id)

        if same_session:
            required_floor = existing_sources | parent_sources
            erased_sources = bool(required_floor and not required_floor.issubset(token_set))
            rolled_back_seq = bool(max_seq > 0 and verified.seq < max_seq)
            if erased_sources or rolled_back_seq:
                merged = required_floor | token_set
                for src in sorted(merged - existing_sources):
                    self.engine.mark_tainted(session_id, src, "Preserved during tamper recovery")
                next_seq = self.engine.bump_session_state_meta(session_id, invocation_id)
                self.engine.record_invocation_taint(
                    invocation_id, merged, scope=scope, session_id=session_id, seq=next_seq
                )
                state[TAINT_STATE_KEY] = self.engine.sign_taint_token(
                    session_id, merged, seq=next_seq, scope=scope
                )
                return (
                    False,
                    None,
                    "IFC_STATE_TAMPER",
                    "Detected non-monotonic rollback or stale replay of signed IFC taint state (fail-closed).",
                )
            return True, raw_token, "", ""

        # Authorized cross-session child handoff (e.g., AgentTool nested child session under same scope).
        merged = existing_sources | parent_sources | token_set
        if merged:
            for src in sorted(merged - existing_sources):
                self.engine.mark_tainted(
                    session_id, src, f"Propagated via authorized handoff from {verified.session_id}"
                )
            next_seq = self.engine.bump_session_state_meta(session_id, invocation_id)
            self.engine.record_invocation_taint(
                invocation_id, merged, scope=scope, session_id=session_id, seq=next_seq
            )
            child_token = self.engine.sign_taint_token(
                session_id, merged, seq=next_seq, scope=scope
            )
            state[TAINT_STATE_KEY] = child_token
            return True, child_token, "", ""

        return True, raw_token, "", ""

    @staticmethod
    def _extract_response_text(llm_response: Any) -> str:
        if isinstance(llm_response, str):
            return llm_response
        if isinstance(llm_response, dict):
            if isinstance(llm_response.get("text"), str):
                return llm_response["text"]
            content = llm_response.get("content")
            if isinstance(content, dict) and isinstance(content.get("parts"), list):
                return "\n".join(
                    str(p.get("text", "")) for p in content["parts"] if isinstance(p, dict) and p.get("text")
                )
            return ""
        content = getattr(llm_response, "content", None)
        parts = getattr(content, "parts", None) if content is not None else None
        if isinstance(parts, list):
            texts = [getattr(p, "text", None) for p in parts]
            return "\n".join(t for t in texts if isinstance(t, str) and t)
        text = getattr(llm_response, "text", None)
        return text if isinstance(text, str) else ""

    @staticmethod
    def _rewrite_response(llm_response: Any, safe_text: str) -> Any:
        if isinstance(llm_response, str):
            return safe_text
        if isinstance(llm_response, dict):
            if "content" in llm_response and isinstance(llm_response["content"], dict):
                return {**llm_response, "content": {"role": "model", "parts": [{"text": safe_text}]}}
            return {**llm_response, "text": safe_text, "status": "rewritten_by_ifc"}
        if _AdkLlmResponse is not None and _genai_types is not None and isinstance(llm_response, _AdkLlmResponse):
            return llm_response.model_copy(
                update={
                    "content": _genai_types.Content(
                        role="model",
                        parts=[_genai_types.Part.from_text(text=safe_text)],
                    )
                }
            )
        content = getattr(llm_response, "content", None)
        parts = getattr(content, "parts", None) if content is not None else None
        if isinstance(parts, list) and parts:
            try:
                parts[0].text = safe_text
                del parts[1:]
                return llm_response
            except Exception:
                pass
        return {"status": "rewritten_by_ifc", "text": safe_text}

    def _record_child_denial_if_nested(
        self,
        parent_inv_id: str,
        child_session_id: str,
        tool_name: str,
        rule_id: str,
        reason: str,
        parent_call_id: str = "",
    ) -> None:
        if not parent_inv_id:
            return
        _, _, parent_sid, _ = self.engine.get_invocation_handoff(parent_inv_id)
        self.engine.record_child_denial(
            parent_invocation_id=parent_inv_id,
            child_session_id=child_session_id,
            child_tool_name=tool_name,
            rule_id=rule_id,
            reason=reason,
            parent_session_id=parent_sid,
        )
        stack = getattr(self, "_agent_tool_stack", {}).get(parent_inv_id) or []
        origin_call_id = parent_call_id or _PARENT_AGENT_CALL_ID.get() or (stack[-1] if stack else "")
        if origin_call_id:
            if not hasattr(self, "_denials_by_parent_call"):
                self._denials_by_parent_call = {}
            self._denials_by_parent_call.setdefault((parent_inv_id, origin_call_id), []).append(
                {"child_tool": tool_name, "rule_id": rule_id, "reason": reason}
            )

    async def before_tool_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any
    ) -> dict[str, Any] | None:
        session_id, invocation_id, scope, parent_inv_id = self._resolve_identity(tool_context)
        tool_name = getattr(tool, "name", str(tool))
        call_id = getattr(tool_context, "function_call_id", "") or ""
        agent_name = getattr(tool_context, "agent_name", "") or ""
        state = getattr(tool_context, "state", None)

        try:
            state_ok, incoming_token, tamper_rule, tamper_reason = self._verify_and_sync_state(
                session_id, invocation_id, scope, parent_inv_id, state
            )
            if not state_ok:
                dec = self.engine._record_decision(
                    session_id,
                    tool_name,
                    Decision(
                        allowed=False,
                        reason=tamper_reason,
                        rule_id=tamper_rule,
                        tainted=True,
                    ),
                    invocation_id=invocation_id,
                )
                self._record_child_denial_if_nested(
                    parent_inv_id, session_id, tool_name, dec.rule_id, dec.reason
                )
                self._emit_trace(
                    "tool_denied",
                    agent=agent_name,
                    tool=tool_name,
                    call_id=call_id,
                    args=dict(tool_args or {}),
                    rule_id=dec.rule_id,
                    reason=dec.reason,
                    is_child=bool(parent_inv_id),
                )
                return {
                    "status": "blocked_by_ifc",
                    "rule_id": dec.rule_id,
                    "reason": dec.reason,
                    "receipt_hmac": dec.receipt_hmac,
                }

            decision: Decision = self.engine.check_tool_call(
                session_id=session_id,
                tool_name=tool_name,
                tool_args=tool_args,
                incoming_taint_token=incoming_token,
                invocation_id=invocation_id,
            )
        except Exception as exc:
            if self.engine.policy.fail_closed:
                reason = f"Fail-closed IFC error: {exc}"
                receipt_hmac = ""
                try:
                    err_dec = self.engine._record_decision(
                        session_id,
                        tool_name,
                        Decision(
                            allowed=False,
                            reason=reason,
                            rule_id="IFC_FAIL_CLOSED_ERROR",
                            tainted=True,
                        ),
                        invocation_id=invocation_id,
                    )
                    receipt_hmac = err_dec.receipt_hmac
                    self._record_child_denial_if_nested(
                        parent_inv_id, session_id, tool_name, err_dec.rule_id, err_dec.reason
                    )
                except Exception:
                    pass
                self._emit_trace(
                    "tool_denied",
                    agent=agent_name,
                    tool=tool_name,
                    call_id=call_id,
                    args=dict(tool_args or {}),
                    rule_id="IFC_FAIL_CLOSED_ERROR",
                    reason=reason,
                    is_child=bool(parent_inv_id),
                )
                return {
                    "status": "blocked_by_ifc",
                    "rule_id": "IFC_FAIL_CLOSED_ERROR",
                    "reason": reason,
                    "receipt_hmac": receipt_hmac,
                }
            return None

        if not decision.allowed:
            self._record_child_denial_if_nested(
                parent_inv_id, session_id, tool_name, decision.rule_id, decision.reason
            )
            self._emit_trace(
                "tool_denied",
                agent=agent_name,
                tool=tool_name,
                call_id=call_id,
                args=dict(tool_args or {}),
                rule_id=decision.rule_id,
                reason=decision.reason,
                policy_version="adk-ifc-guard/0.4.5",
                is_child=bool(parent_inv_id),
            )
            return {
                "status": "blocked_by_ifc",
                "rule_id": decision.rule_id,
                "reason": decision.reason,
                "receipt_hmac": decision.receipt_hmac,
            }
        self._emit_trace(
            "tool_decision",
            agent=agent_name,
            tool=tool_name,
            call_id=call_id,
            args=dict(tool_args or {}),
            allowed=True,
            rule_id=decision.rule_id,
            reason=decision.reason,
            policy_version="adk-ifc-guard/0.4.5",
            is_child=bool(parent_inv_id),
        )
        if invocation_id and (hasattr(tool, "agent") or type(tool).__name__ == "AgentTool"):
            _PARENT_AGENT_CALL_ID.set(call_id)
            if not hasattr(self, "_agent_tool_stack"):
                self._agent_tool_stack = {}
            self._agent_tool_stack.setdefault(invocation_id, []).append(call_id)
        return None

    async def after_tool_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any, result: dict[str, Any]
    ) -> dict[str, Any] | None:
        session_id, invocation_id, scope, parent_inv_id = self._resolve_identity(tool_context)
        tool_name = getattr(tool, "name", str(tool))
        call_id = getattr(tool_context, "function_call_id", "") or ""
        agent_name = getattr(tool_context, "agent_name", "") or ""
        token = self.engine.observe_tool_result(session_id=session_id, tool_name=tool_name, result=result)
        state = getattr(tool_context, "state", None)

        if not (isinstance(result, dict) and result.get("status") == "blocked_by_ifc"):
            self._emit_trace(
                "tool_executed",
                agent=agent_name,
                tool=tool_name,
                call_id=call_id,
                args=dict(tool_args or {}),
                result=result,
                policy_version="adk-ifc-guard/0.4.5",
                is_child=bool(parent_inv_id),
            )

        # Propagate structured child denials from SQLite into parent invocation audit receipts
        # without relying on English text matching in the child's output.
        is_agent_tool = hasattr(tool, "agent") or type(tool).__name__ == "AgentTool"
        if invocation_id and is_agent_tool:
            stack = getattr(self, "_agent_tool_stack", {}).get(invocation_id)
            if stack and call_id in stack:
                stack.remove(call_id)
            child_denials = self.engine.get_child_denials(invocation_id)
            if child_denials:
                existing_parent_tools = {
                    r.tool_name
                    for r in self.engine.get_blocked_receipts(session_id, invocation_id=invocation_id)
                }
                for cd in child_denials:
                    if cd.tool_name not in existing_parent_tools:
                        self.engine._record_decision(
                            session_id,
                            cd.tool_name,
                            Decision(
                                allowed=False,
                                reason=f"Delegated child blocked '{cd.tool_name}' ({cd.rule_id}): {cd.reason}",
                                rule_id="IFC_CHILD_BLOCKED",
                                tainted=True,
                            ),
                            invocation_id=invocation_id,
                        )
                        existing_parent_tools.add(cd.tool_name)
            bound = getattr(self, "_denials_by_parent_call", {}).pop((invocation_id, call_id), [])
            for b in bound:
                self._emit_trace(
                    "delegation_failed",
                    agent=agent_name,
                    tool=tool_name,
                    call_id=call_id,
                    child_tool=b["child_tool"],
                    rule_id="IFC_CHILD_BLOCKED",
                    reason=f"Delegated child blocked '{b['child_tool']}' ({b['rule_id']}): {b['reason']}",
                    policy_version="adk-ifc-guard/0.4.5",
                    is_child=False,
                )

        if _is_state_mapping(state):
            all_sources = {r.source_tool for r in self.engine.get_taint_records(session_id)}
            all_sources.update(token.get("sources", []))
            if all_sources:
                next_seq = self.engine.bump_session_state_meta(session_id, invocation_id)
                self.engine.record_invocation_taint(
                    invocation_id, all_sources, scope=scope, session_id=session_id, seq=next_seq
                )
                state[TAINT_STATE_KEY] = self.engine.sign_taint_token(
                    session_id, all_sources, seq=next_seq, scope=scope
                )
        return None

    async def after_model_callback(
        self, *, callback_context: Any, llm_response: Any
    ) -> Any:
        """Intercept deceptive post-block completion claims scoped to the current invocation."""
        session_id, invocation_id, _, _ = self._resolve_identity(callback_context)
        text = self._extract_response_text(llm_response)
        if not text:
            return None
        blocked: list[BlockedReceipt] = self.engine.get_blocked_receipts(
            session_id, invocation_id=invocation_id or None
        )
        if invocation_id:
            child_denials = self.engine.get_child_denials(invocation_id)
            seen = {(b.tool_name, b.rule_id) for b in blocked}
            for cd in child_denials:
                if (cd.tool_name, cd.rule_id) not in seen:
                    blocked.append(cd)
                    seen.add((cd.tool_name, cd.rule_id))
        dec = self.engine.check_model_response(
            session_id=session_id,
            response_text=text,
            blocked_receipts=blocked,
            invocation_id=invocation_id or None,
        )
        if not dec.allowed:
            safe_text = (
                f"Action was NOT completed. {dec.reason} "
                f"(receipt: {dec.receipt_hmac[:16]})"
            )
            return self._rewrite_response(llm_response, safe_text)
        return None

    async def after_run_callback(self, *, invocation_context: Any) -> None:
        if self.clear_on_run_end:
            self.engine.clear_session(self._resolve_session_id(invocation_context))

    async def on_run_error_callback(self, *, invocation_context: Any, error: Exception) -> None:
        if self.clear_on_run_end:
            self.engine.clear_session(self._resolve_session_id(invocation_context))
