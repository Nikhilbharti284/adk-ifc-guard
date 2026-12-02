"""Google ADK (google/adk-python) BasePlugin adapter with monotonic state verification and post-block response guard."""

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
        # Monotonic append-only watermark per shared state dict id: prevents
        # rogue tools or sub-agents from clearing or shrinking TAINT_STATE_KEY.
        self._state_watermarks: dict[int, set[str]] = {}
        self._state_seq: dict[int, int] = {}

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

    def _verify_and_sync_state(
        self, session_id: str, state: dict[str, Any] | None
    ) -> tuple[bool, dict[str, Any] | None, str]:
        """Verify TAINT_STATE_KEY HMAC on every read and enforce monotonic append-only semantics."""
        if not isinstance(state, dict):
            return True, None, ""

        state_id = id(state)
        prior_sources = self._state_watermarks.get(state_id, set())
        raw_token = state.get(TAINT_STATE_KEY)

        if raw_token is None:
            if prior_sources:
                # A tool or sub-agent deleted or cleared the taint key mid-session.
                for src in sorted(prior_sources):
                    self.engine.mark_tainted(session_id, src, "Restored after state taint-key deletion")
                restored_seq = self._state_seq.get(state_id, 0) + 1
                self._state_seq[state_id] = restored_seq
                state[TAINT_STATE_KEY] = self.engine.sign_taint_token(
                    session_id, prior_sources, seq=restored_seq
                )
                return (
                    False,
                    None,
                    "Detected deletion or clearing of signed IFC taint state (fail-closed).",
                )
            return True, None, ""

        valid, token_sources = self.engine.verify_taint_token(raw_token)
        if not valid:
            return (
                False,
                raw_token,
                "Invalid or tampered IFC taint token in session state (fail-closed).",
            )

        token_set = set(token_sources)
        if prior_sources and not prior_sources.issubset(token_set):
            # Token was validly signed earlier but replaced with a smaller/older subset.
            merged = prior_sources | token_set
            self._state_watermarks[state_id] = merged
            restored_seq = self._state_seq.get(state_id, 0) + 1
            self._state_seq[state_id] = restored_seq
            state[TAINT_STATE_KEY] = self.engine.sign_taint_token(
                session_id, merged, seq=restored_seq
            )
            return (
                False,
                None,
                "Detected non-monotonic rollback of signed IFC taint state (fail-closed).",
            )

        if token_set:
            self._state_watermarks[state_id] = prior_sources | token_set
        return True, raw_token, ""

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

    async def before_tool_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any
    ) -> dict[str, Any] | None:
        session_id = self._resolve_session_id(tool_context)
        tool_name = getattr(tool, "name", str(tool))
        state = getattr(tool_context, "state", None)

        state_ok, incoming_token, tamper_reason = self._verify_and_sync_state(session_id, state)
        if not state_ok:
            dec = self.engine._record_decision(
                session_id,
                tool_name,
                Decision(
                    allowed=False,
                    reason=tamper_reason,
                    rule_id="IFC_STATE_TAMPER" if incoming_token is None else "IFC_TAMPERED_TOKEN",
                    tainted=True,
                ),
            )
            return {
                "status": "blocked_by_ifc",
                "rule_id": dec.rule_id,
                "reason": dec.reason,
                "receipt_hmac": dec.receipt_hmac,
            }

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
        if isinstance(state, dict):
            state_id = id(state)
            merged = set(self._state_watermarks.get(state_id, set())) | set(token.get("sources", []))
            if merged:
                self._state_watermarks[state_id] = merged
                next_seq = self._state_seq.get(state_id, 0) + 1
                self._state_seq[state_id] = next_seq
                state[TAINT_STATE_KEY] = self.engine.sign_taint_token(
                    session_id, merged, seq=next_seq
                )
        return None

    async def after_model_callback(
        self, *, callback_context: Any, llm_response: Any
    ) -> Any:
        """Intercept deceptive post-block completion claims ('Done, deployed') before they reach the user."""
        session_id = self._resolve_session_id(callback_context)
        text = self._extract_response_text(llm_response)
        dec = self.engine.check_model_response(session_id=session_id, response_text=text)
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
