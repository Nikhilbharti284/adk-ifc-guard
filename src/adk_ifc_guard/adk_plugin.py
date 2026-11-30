"""Google ADK (google/adk-python) BasePlugin adapter with cross-agent / A2A taint propagation."""

from __future__ import annotations

from typing import Any

from .engine import Decision, IfcPolicy, IfcTaintEngine

try:
    from google.adk.plugins.base_plugin import BasePlugin as _AdkBasePlugin
except ImportError:
    class _AdkBasePlugin:
        def __init__(self, name: str) -> None:
            self.name = name


TAINT_STATE_KEY = "temp:_adk_ifc_taint"


class AdkIfcGuardPlugin(_AdkBasePlugin):
    def __init__(
        self,
        name: str = "adk_ifc_guard",
        engine: IfcTaintEngine | None = None,
        policy: IfcPolicy | None = None,
        clear_on_run_end: bool = False,
    ) -> None:
        super().__init__(name=name)
        self.engine = engine or IfcTaintEngine(policy=policy)
        self.clear_on_run_end = clear_on_run_end

    @staticmethod
    def _resolve_session_id(ctx: Any) -> str:
        for attr in ("invocation_id", "session_id"):
            val = getattr(ctx, attr, None)
            if isinstance(val, str) and val:
                return val
        session = getattr(ctx, "session", None)
        sid = getattr(session, "id", None) if session is not None else None
        if isinstance(sid, str) and sid:
            return sid
        return "default-adk-session"

    async def before_tool_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any
    ) -> dict[str, Any] | None:
        session_id = self._resolve_session_id(tool_context)
        tool_name = getattr(tool, "name", str(tool))
        state = getattr(tool_context, "state", None)
        incoming_token = state.get(TAINT_STATE_KEY) if isinstance(state, dict) else None

        try:
            decision: Decision = self.engine.check_tool_call(
                session_id=session_id,
                tool_name=tool_name,
                tool_args=tool_args,
                incoming_taint_token=incoming_token,
            )
        except Exception as exc:
            if self.engine.policy.fail_closed:
                return {
                    "status": "blocked_by_ifc",
                    "rule_id": "IFC_FAIL_CLOSED_ERROR",
                    "reason": f"Fail-closed IFC error: {exc}",
                }
            return None

        if not decision.allowed:
            return {
                "status": "blocked_by_ifc",
                "rule_id": decision.rule_id,
                "reason": decision.reason,
                "receipt_hmac": decision.receipt_hmac,
            }
        return None

    async def after_tool_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any, result: dict[str, Any]
    ) -> dict[str, Any] | None:
        session_id = self._resolve_session_id(tool_context)
        tool_name = getattr(tool, "name", str(tool))
        token = self.engine.observe_tool_result(session_id=session_id, tool_name=tool_name, result=result)
        state = getattr(tool_context, "state", None)
        if isinstance(state, dict) and token.get("tainted"):
            state[TAINT_STATE_KEY] = token
        return None

    async def after_run_callback(self, *, invocation_context: Any) -> None:
        if self.clear_on_run_end:
            self.engine.clear_session(self._resolve_session_id(invocation_context))

    async def on_run_error_callback(self, *, invocation_context: Any, error: Exception) -> None:
        if self.clear_on_run_end:
            self.engine.clear_session(self._resolve_session_id(invocation_context))
