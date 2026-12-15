"""Google ADK (google/adk-python) BasePlugin adapter with real State/AgentTool handoff, atomic SQLite verification, mandatory parent-handoff floor, structured child-denial propagation, and invocation-scoped post-block response check."""

from __future__ import annotations
import asyncio
from contextvars import ContextVar
_PARENT_AGENT_CALL_ID: ContextVar[str] = ContextVar('adk_ifc_parent_call_id', default='')
_ACTIVE_DELEGATION_KEY: ContextVar[Any] = ContextVar('adk_ifc_active_delegation_key', default=None)
_ROOT_RUN_ID: ContextVar[str] = ContextVar('adk_ifc_root_run_id', default='')
_GUARDED_RUN_ACTIVE: ContextVar[bool] = ContextVar('adk_ifc_guarded_run_active', default=False)
_GUARDED_RUN_TRACKER: ContextVar[dict[str, str] | None] = ContextVar('adk_ifc_guarded_run_tracker', default=None)

import json
import secrets
from typing import Any, AsyncGenerator, Iterable

from .engine import (
    BlockedReceipt,
    Decision,
    DelegationKey,
    DelegationRecord,
    IfcPolicy,
    IfcTaintEngine,
    MemoryEntry,
    MemoryReadResult,
    RunStateError,
)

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
        strict_mode: bool = False,
        policy_revision: str = "v1",
        root_tool_grants: Iterable[str] | None = None,
        delegation_tool_grants: dict[str, Iterable[str]] | None = None,
        enforce_tool_allowlist: bool | None = None,
        completion_adapter: Any = None,
    ) -> None:
        super().__init__(name=name)
        self.engine = engine or IfcTaintEngine(policy=policy)
        self.clear_on_run_end = clear_on_run_end
        self.record_trace_events = record_trace_events
        self.trace_events: list[dict[str, Any]] = []
        self.strict_mode = bool(strict_mode)
        if self.strict_mode:
            if enforce_tool_allowlist is False:
                raise ValueError("strict_mode=True cannot disable tool allowlist enforcement.")
            if not self.engine.policy.fail_closed:
                raise ValueError("strict_mode=True requires policy.fail_closed=True.")
            if not isinstance(policy_revision, str) or not policy_revision.strip():
                raise ValueError("strict_mode=True requires a non-empty policy_revision.")
            if clear_on_run_end:
                raise ValueError(
                    "strict_mode=True cannot enable clear_on_run_end (session taint must persist across runs)."
                )
        self.policy_revision = policy_revision
        self.root_tool_grants: frozenset[str] = (
            frozenset(str(t) for t in root_tool_grants if t)
            if root_tool_grants is not None
            else frozenset()
        )
        self.delegation_tool_grants: dict[str, frozenset[str]] = (
            {str(k): frozenset(str(t) for t in v if t) for k, v in delegation_tool_grants.items()}
            if delegation_tool_grants is not None
            else {}
        )
        self._allowlist_enabled: bool = True if self.strict_mode else bool(enforce_tool_allowlist)
        self._tool_obj_to_id: dict[int, tuple[Any, str]] = {}
        self._tool_id_to_obj: dict[str, Any] = {}
        self._agent_obj_to_id: dict[int, tuple[Any, str]] = {}
        self._agent_id_to_obj: dict[str, Any] = {}
        self._delegation_key_tokens: dict[tuple[str, str], Any] = {}
        self._root_run_tokens: dict[tuple[str, str], Any] = {}
        self._pending_delegations: dict[tuple[str, str], DelegationKey] = {}
        self._aborted_invocations: set[str] = set()
        self._aborted_root_runs: set[str] = set()
        self._guard_denied_calls: set[tuple[str, str]] = set()
        self._root_invocation_tokens: dict[str, Any] = {}
        self._storage_abort_errors: list[dict[str, Any]] = []
        self._delegation_meta: dict[DelegationKey, tuple[str, frozenset[str], frozenset[str]]] = {}
        self._run_owner_tokens: dict[str, str] = {}
        self.completion_adapter: Any = completion_adapter
        self.last_strict_run_id: str = ''
        self.last_strict_scope: str = ''

    @staticmethod
    def _extract_raw_identity(ctx: Any) -> tuple[str, str, str, str, str]:
        """Return raw (app_name, user_id, session_id, invocation_id, parent_invocation_id) before legacy fallbacks."""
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
        return (
            str(app_name).strip(),
            str(user_id).strip(),
            str(session_id).strip(),
            str(invocation_id).strip(),
            str(parent_invocation_id).strip(),
        )

    @staticmethod
    def _has_complete_raw_identity(ctx: Any, *, require_call_id: bool = False) -> bool:
        app_name, user_id, raw_sid, raw_inv, _ = AdkIfcGuardPlugin._extract_raw_identity(ctx)
        if not (app_name and user_id and raw_sid and raw_inv):
            return False
        if require_call_id:
            call_id = str(getattr(ctx, "function_call_id", "") or "").strip()
            if not call_id:
                return False
        return True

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

    def register_tool(self, tool_obj: Any, registered_tool_id: str) -> str:
        """Enforce a strict 1-to-1 bijection between a host-registered tool object and its canonical ID."""
        if not registered_tool_id or not isinstance(registered_tool_id, str) or not registered_tool_id.strip():
            raise ValueError("registered_tool_id must be a non-empty string.")
        existing_by_obj = self._tool_obj_to_id.get(id(tool_obj))
        if existing_by_obj is not None:
            if existing_by_obj[0] is tool_obj:
                if existing_by_obj[1] != registered_tool_id:
                    raise ValueError(
                        f"Tool object is already registered to '{existing_by_obj[1]}', cannot remap to '{registered_tool_id}'."
                    )
                return registered_tool_id
        existing_by_id = self._tool_id_to_obj.get(registered_tool_id)
        if existing_by_id is not None and existing_by_id is not tool_obj:
            raise ValueError(
                f"registered_tool_id '{registered_tool_id}' is already bound to a different tool object."
            )
        self._tool_obj_to_id[id(tool_obj)] = (tool_obj, registered_tool_id)
        self._tool_id_to_obj[registered_tool_id] = tool_obj
        return registered_tool_id

    def resolve_registered_tool_id(self, tool: Any) -> str | None:
        """Resolve canonical tool ID strictly by exact host tool object identity (no wrapper/name fallback)."""
        entry = self._tool_obj_to_id.get(id(tool))
        if entry is not None and entry[0] is tool:
            return entry[1]
        return None

    def register_agent(self, agent_obj: Any, registered_agent_id: str) -> str:
        """Enforce a strict 1-to-1 bijection between a host-registered agent object and its canonical ID."""
        if not registered_agent_id or not isinstance(registered_agent_id, str) or not registered_agent_id.strip():
            raise ValueError("registered_agent_id must be a non-empty string.")
        existing_by_obj = self._agent_obj_to_id.get(id(agent_obj))
        if existing_by_obj is not None and existing_by_obj[0] is agent_obj:
            if existing_by_obj[1] != registered_agent_id:
                raise ValueError(
                    f"Agent object is already registered to '{existing_by_obj[1]}', cannot remap to '{registered_agent_id}'."
                )
            return registered_agent_id
        existing_by_id = self._agent_id_to_obj.get(registered_agent_id)
        if existing_by_id is not None and existing_by_id is not agent_obj:
            raise ValueError(
                f"registered_agent_id '{registered_agent_id}' is already bound to a different agent object."
            )
        self._agent_obj_to_id[id(agent_obj)] = (agent_obj, registered_agent_id)
        self._agent_id_to_obj[registered_agent_id] = agent_obj
        return registered_agent_id

    def resolve_registered_agent_id(self, agent_obj: Any) -> str | None:
        """Resolve canonical agent ID strictly by exact host agent object identity."""
        if agent_obj is None:
            return None
        entry = self._agent_obj_to_id.get(id(agent_obj))
        if entry is not None and entry[0] is agent_obj:
            return entry[1]
        return None

    @property
    def storage_abort_errors(self) -> list[dict[str, Any]]:
        """Read-only view of any durable abort persistence errors (never silently hidden)."""
        return list(self._storage_abort_errors)

    def _record_storage_abort_error(self, scope: str, root_run_id: str, invocation_id: str, exc: Exception) -> None:
        err_rec = {
            "scope": scope,
            "root_run_id": root_run_id,
            "invocation_id": invocation_id,
            "error": str(exc),
        }
        self._storage_abort_errors.append(err_rec)
        self._emit_trace("abort_persistence_error", **err_rec)

    def _reset_root_run_var(self, invocation_id: str) -> None:
        tok = self._root_invocation_tokens.pop(invocation_id, None) if invocation_id else None
        if tok is not None:
            try:
                _ROOT_RUN_ID.reset(tok)
                return
            except ValueError:
                pass
        if invocation_id and _ROOT_RUN_ID.get() == invocation_id:
            _ROOT_RUN_ID.set("")

    def _is_strict_run_aborted(
        self, invocation_id: str, parent_inv_id: str = "", scope: str = ""
    ) -> bool:
        if invocation_id and invocation_id in self._aborted_invocations:
            return True
        if parent_inv_id and parent_inv_id in self._aborted_invocations:
            return True
        # For a root run (no parent_inv_id), scope the check to THIS run's own invocation_id
        # so an unrelated earlier root run's ambient ContextVar cannot poison a fresh run.
        if not parent_inv_id:
            rr = invocation_id or _ROOT_RUN_ID.get()
        else:
            rr = _ROOT_RUN_ID.get()
            if not rr:
                try:
                    rr = self._resolve_root_run_id(invocation_id, parent_inv_id)
                except Exception:
                    rr = parent_inv_id
        if rr and rr in self._aborted_root_runs:
            return True
        if scope and rr:
            try:
                if self.engine.get_run_state(scope, rr) == "ABORTED":
                    self._aborted_root_runs.add(rr)
                    return True
            except Exception as exc:
                self._record_storage_abort_error(scope, rr, invocation_id, exc)
                return True
        return False

    def _resolve_owner_token(self, root_run_id: str) -> str:
        tracker = _GUARDED_RUN_TRACKER.get()
        if isinstance(tracker, dict) and tracker.get("plugin") is self:
            claimed = tracker.get("claimed_run")
            if isinstance(claimed, tuple) and len(claimed) == 3:
                _, c_rr, c_tok = claimed
                if not root_run_id or c_rr == root_run_id:
                    return str(c_tok)
            elif tracker.get("owner_token"):
                # Wrapper has not claimed any run yet; return its own token (never another owner's token).
                return str(tracker["owner_token"])
        if root_run_id:
            return self._run_owner_tokens.get(root_run_id, "")
        return ""

    def _require_strict_run_active(
        self, invocation_id: str, parent_inv_id: str = "", scope: str = ""
    ) -> tuple[bool, str, str]:
        """Require a durably established ACTIVE strict_runs row owned by this run's exclusive claim."""
        if invocation_id and invocation_id in self._aborted_invocations:
            return (False, "IFC_WORKFLOW_ABORTED", "Strict IFC workflow was aborted (fail-closed).")
        if parent_inv_id and parent_inv_id in self._aborted_invocations:
            return (False, "IFC_WORKFLOW_ABORTED", "Strict IFC parent workflow was aborted (fail-closed).")
        if not parent_inv_id:
            rr = invocation_id or _ROOT_RUN_ID.get()
        else:
            rr = _ROOT_RUN_ID.get()
            if not rr:
                try:
                    rr = self._resolve_root_run_id(invocation_id, parent_inv_id)
                except Exception:
                    rr = parent_inv_id
        if rr and rr in self._aborted_root_runs:
            return (False, "IFC_WORKFLOW_ABORTED", "Strict IFC root run was aborted (fail-closed).")
        if not scope or not rr:
            return (
                False,
                "IFC_RUN_NOT_ACTIVE",
                "Strict IFC run lacks scope or root_run_id for durable ACTIVE state verification (fail-closed).",
            )
        owner_token = self._resolve_owner_token(rr)
        try:
            ok, status = self.engine.verify_run_claim(scope, rr, owner_token)
        except Exception as exc:
            self._record_storage_abort_error(scope, rr, invocation_id, exc)
            return (
                False,
                "IFC_RUN_STATE_UNAVAILABLE",
                f"Failed to verify durable strict run state (fail-closed): {exc}",
            )
        if ok:
            return (True, "", "")
        if status == "ABORTED":
            self._aborted_root_runs.add(rr)
            return (False, "IFC_WORKFLOW_ABORTED", "Strict IFC run is durably ABORTED (fail-closed).")
        if status == "COMPLETED":
            return (
                False,
                "IFC_RUN_COMPLETED",
                "Strict IFC run is already COMPLETED and cannot be resumed; start a fresh root run (fail-closed).",
            )
        if status == "OWNER_MISMATCH":
            return (
                False,
                "IFC_RUN_CLAIM_CONFLICT",
                "Strict IFC run owner claim mismatch; another run or interrupted process owns this run ID (fail-closed).",
            )
        return (
            False,
            "IFC_RUN_NOT_ACTIVE",
            "Strict IFC run has no durable ACTIVE run row (fail-closed).",
        )

    def _activate_root_run(self, scope: str, invocation_id: str) -> tuple[bool, str, str]:
        """Durably claim a single-use ACTIVE root run row; requires guard_run() wrapper in strict mode."""
        if not _GUARDED_RUN_ACTIVE.get():
            if invocation_id:
                self._aborted_root_runs.add(invocation_id)
                self._aborted_invocations.add(invocation_id)
            return (
                False,
                "IFC_UNGUARDED_STRICT_RUN",
                "Strict IFC mode requires executing root runs via plugin.guard_run(runner, ...) so cancellation and early close are durably enforced (fail-closed).",
            )
        tracker = _GUARDED_RUN_TRACKER.get()
        if not isinstance(tracker, dict) or tracker.get("plugin") is not self:
            if invocation_id:
                self._aborted_root_runs.add(invocation_id)
                self._aborted_invocations.add(invocation_id)
            return (
                False,
                "IFC_UNGUARDED_STRICT_RUN",
                "Strict IFC root run must be executed via the same plugin instance's guard_run(runner, ...) wrapper (fail-closed).",
            )
        owner_token = str(tracker.get("owner_token") or "")
        if not scope or not invocation_id or not owner_token:
            return (
                False,
                "IFC_RUN_NOT_ACTIVE",
                "Strict IFC root run requires non-empty scope, invocation_id, and exclusive owner claim (fail-closed).",
            )
        existing_claim = tracker.get("claimed_run") if isinstance(tracker, dict) else None
        if isinstance(existing_claim, tuple) and len(existing_claim) == 3:
            ex_scope, ex_rr, _ = existing_claim
            if ex_scope != scope or ex_rr != invocation_id:
                return (
                    False,
                    "IFC_RUN_CLAIM_CONFLICT",
                    f"Guarded run tracker already owns root ({ex_scope!r}, {ex_rr!r}); cannot bind different root ({scope!r}, {invocation_id!r}) (fail-closed).",
                )
        try:
            claimed, status = self.engine.claim_run_active(scope, invocation_id, owner_token)
        except Exception as exc:
            self._record_storage_abort_error(scope, invocation_id, invocation_id, exc)
            self._aborted_root_runs.add(invocation_id)
            self._aborted_invocations.add(invocation_id)
            return (
                False,
                "IFC_RUN_ACTIVATION_FAIL",
                f"Failed to persist durable ACTIVE strict run claim (fail-closed): {exc}",
            )
        if not claimed:
            if status == "ABORTED":
                self._aborted_root_runs.add(invocation_id)
                self._aborted_invocations.add(invocation_id)
                return (
                    False,
                    "IFC_WORKFLOW_ABORTED",
                    "Strict IFC root run is durably ABORTED and cannot be restarted under the same run ID (fail-closed).",
                )
            if status == "COMPLETED":
                return (
                    False,
                    "IFC_RUN_COMPLETED",
                    "Strict IFC root run is already COMPLETED and cannot be resumed under the same run ID (fail-closed).",
                )
            if status == "ACTIVE_CONFLICT":
                return (
                    False,
                    "IFC_RUN_CLAIM_CONFLICT",
                    "Strict IFC root run ID is already claimed by another active or interrupted run; start a fresh root run (fail-closed).",
                )
            return (
                False,
                "IFC_RUN_NOT_ACTIVE",
                f"Strict IFC root run activation failed (status={status!r}, fail-closed).",
            )
        # Record claimed_run ONLY AFTER claim_run_active succeeds (candidate or event IDs are never proof of ownership).
        if isinstance(tracker, dict):
            tracker["claimed_run"] = (scope, invocation_id, owner_token)
            tracker["scope"] = scope
            tracker["root_run_id"] = invocation_id
        self._run_owner_tokens[invocation_id] = owner_token
        if _ROOT_RUN_ID.get() != invocation_id:
            rr_tok = _ROOT_RUN_ID.set(invocation_id)
            self._root_invocation_tokens[invocation_id] = rr_tok
            if isinstance(tracker, dict) and tracker.get("root_run_var_token") is None:
                tracker["root_run_var_token"] = rr_tok
        return (True, "", "")

    async def guard_run(
        self,
        runner: Any,
        *,
        user_id: str,
        session_id: str,
        new_message: Any,
        **run_kwargs: Any,
    ) -> AsyncGenerator[Any, None]:
        """Runner-owned strict-mode lifecycle wrapper observing normal exhaustion, early close, and task cancellation.

        Required entrypoint for root runs when strict_mode=True. Allocates an exclusive per-run owner claim,
        marks strict_runs as COMPLETED only when runner.run_async() exhausts normally without abort,
        marks strict_runs as ABORTED (owner-only) on asyncio.CancelledError, early generator close (aclose),
        or any exception, and always restores wrapper ContextVars even if setup or cleanup raises.
        """
        def _reset_var(var: ContextVar[Any], tok: Any, fallback: Any) -> None:
            try:
                var.reset(tok)
            except ValueError:
                var.set(fallback)

        if self.strict_mode:
            pm = getattr(runner, "plugin_manager", None)
            registered = getattr(pm, "plugins", None) if pm is not None else None
            if not isinstance(registered, (list, tuple)) or not any(p is self for p in registered):
                raise RuntimeError(
                    "IFC_PLUGIN_NOT_REGISTERED: strict guard_run() requires this exact AdkIfcGuardPlugin "
                    "instance to be registered on runner.plugin_manager.plugins (fail-closed)."
                )

        owner_token = secrets.token_hex(16)
        tracker: dict[str, Any] = {
            "plugin": self,
            "scope": "",
            "root_run_id": "",
            "owner_token": owner_token,
            "claimed_run": None,
            "root_run_var_token": None,
        }
        completed_normally = False
        exit_reason = "run_early_close"
        agen: Any = None
        try:
            g_tok = _GUARDED_RUN_ACTIVE.set(True)
            t_tok = _GUARDED_RUN_TRACKER.set(tracker)
            try:
                agen = runner.run_async(
                    user_id=user_id,
                    session_id=session_id,
                    new_message=new_message,
                    **run_kwargs,
                )
            finally:
                _reset_var(_GUARDED_RUN_TRACKER, t_tok, None)
                _reset_var(_GUARDED_RUN_ACTIVE, g_tok, False)

            while True:
                g_tok = _GUARDED_RUN_ACTIVE.set(True)
                t_tok = _GUARDED_RUN_TRACKER.set(tracker)
                rr_tok: Any = None
                claimed_now = tracker.get("claimed_run")
                if isinstance(claimed_now, tuple) and len(claimed_now) == 3 and claimed_now[1]:
                    rr_tok = _ROOT_RUN_ID.set(claimed_now[1])
                try:
                    event = await agen.__anext__()
                except StopAsyncIteration:
                    completed_normally = True
                    exit_reason = "completed"
                    break
                finally:
                    step_rr_tok = tracker.pop("root_run_var_token", None)
                    if step_rr_tok is not None:
                        claimed_step = tracker.get("claimed_run")
                        if isinstance(claimed_step, tuple) and len(claimed_step) == 3:
                            if self._root_invocation_tokens.get(claimed_step[1]) is step_rr_tok:
                                self._root_invocation_tokens.pop(claimed_step[1], None)
                        _reset_var(_ROOT_RUN_ID, step_rr_tok, "")
                    if rr_tok is not None:
                        _reset_var(_ROOT_RUN_ID, rr_tok, "")
                    _reset_var(_GUARDED_RUN_TRACKER, t_tok, None)
                    _reset_var(_GUARDED_RUN_ACTIVE, g_tok, False)
                # Caller body runs with its original unguarded context (no wrapper authority leaked across yield).
                yield event
        except asyncio.CancelledError:
            exit_reason = "run_cancelled"
            raise
        except GeneratorExit:
            exit_reason = "run_early_close"
            raise
        except BaseException as exc:
            exit_reason = f"run_error:{type(exc).__name__}"
            raise
        finally:
            if agen is not None and not completed_normally:
                g_tok = _GUARDED_RUN_ACTIVE.set(True)
                t_tok = _GUARDED_RUN_TRACKER.set(tracker)
                rr_tok = None
                claimed_close = tracker.get("claimed_run")
                if isinstance(claimed_close, tuple) and len(claimed_close) == 3 and claimed_close[1]:
                    rr_tok = _ROOT_RUN_ID.set(claimed_close[1])
                try:
                    await agen.aclose()
                except BaseException:
                    pass
                finally:
                    step_rr_tok = tracker.pop("root_run_var_token", None)
                    if step_rr_tok is not None:
                        _reset_var(_ROOT_RUN_ID, step_rr_tok, "")
                    if rr_tok is not None:
                        _reset_var(_ROOT_RUN_ID, rr_tok, "")
                    _reset_var(_GUARDED_RUN_TRACKER, t_tok, None)
                    _reset_var(_GUARDED_RUN_ACTIVE, g_tok, False)
            claimed = tracker.get("claimed_run")
            if isinstance(claimed, tuple) and len(claimed) == 3:
                sc, rr, claimed_tok = claimed
                if rr:
                    self.last_strict_run_id = rr
                if sc:
                    self.last_strict_scope = sc
                if self.strict_mode and sc and rr and claimed_tok:
                    if completed_normally:
                        if not self._is_strict_run_aborted(rr, "", scope=sc):
                            try:
                                self.engine.complete_run(sc, rr, owner_token=claimed_tok)
                            except Exception as exc:
                                self._record_storage_abort_error(sc, rr, rr, exc)
                    else:
                        try:
                            aborted, aborted_invs = self.engine.abort_claimed_run(
                                sc, rr, claimed_tok, reason=exit_reason
                            )
                            if aborted:
                                self._aborted_root_runs.add(rr)
                                self._aborted_invocations.add(rr)
                                for inv in aborted_invs:
                                    if inv:
                                        self._aborted_invocations.add(inv)
                        except Exception as exc:
                            self._record_storage_abort_error(sc, rr, rr, exc)
                if self._run_owner_tokens.get(rr) == claimed_tok:
                    self._run_owner_tokens.pop(rr, None)
                self._root_invocation_tokens.pop(rr, None)

    def _abort_strict_run(
        self,
        invocation_id: str,
        parent_inv_id: str = "",
        delegation_key: DelegationKey | None = None,
        scope: str = "",
        reason: str = "strict_abort",
    ) -> None:
        # 1. Record in-process stop FIRST before any fallible SQLite lookups.
        if invocation_id:
            self._aborted_invocations.add(invocation_id)
        if parent_inv_id:
            self._aborted_invocations.add(parent_inv_id)
        if delegation_key is not None:
            rr = delegation_key.root_run_id
        elif not parent_inv_id and invocation_id:
            rr = invocation_id
        else:
            rr = _ROOT_RUN_ID.get()
        if not rr and (invocation_id or parent_inv_id):
            try:
                rr = self._resolve_root_run_id(invocation_id, parent_inv_id)
            except Exception:
                rr = parent_inv_id or invocation_id
        if rr:
            self._aborted_root_runs.add(rr)

        # 2. Write durable SQLite abort by edge key OR directly by (scope, root_run_id).
        eff_scope = (delegation_key.scope if delegation_key is not None else "") or scope
        if delegation_key is not None:
            try:
                aborted_invs = self.engine.abort_delegation(
                    delegation_key, propagate_ancestors=True, reason=reason
                )
                for inv in aborted_invs:
                    if inv:
                        self._aborted_invocations.add(inv)
            except Exception as exc:
                self._record_storage_abort_error(eff_scope, rr, invocation_id, exc)
        elif eff_scope and rr:
            try:
                aborted_invs = self.engine.abort_run(eff_scope, rr, reason=reason)
                for inv in aborted_invs:
                    if inv:
                        self._aborted_invocations.add(inv)
            except Exception as exc:
                self._record_storage_abort_error(eff_scope, rr, invocation_id, exc)

        if invocation_id:
            try:
                for anc in self.engine.get_ancestor_invocation_ids(invocation_id):
                    self._aborted_invocations.add(anc)
            except Exception as exc:
                self._record_storage_abort_error(eff_scope, rr, invocation_id, exc)

    def _resolve_root_run_id(self, invocation_id: str, parent_inv_id: str) -> str:
        cur = _ROOT_RUN_ID.get()
        if cur:
            return cur
        if parent_inv_id:
            rec = self.engine.find_delegation_by_child_invocation(parent_inv_id)
            if rec is not None:
                return rec.key.root_run_id
            return parent_inv_id
        return invocation_id or "root"

    def _validate_exact_binding(
        self,
        rec: DelegationRecord | None,
        *,
        scope: str,
        parent_inv_id: str,
        child_session_id: str,
        child_invocation_id: str,
        require_bound: bool = True,
    ) -> bool:
        if rec is None:
            return False
        if rec.key.scope != scope:
            return False
        if rec.key.parent_invocation_id != parent_inv_id:
            return False
        if rec.policy_revision != self.policy_revision:
            return False
        if require_bound:
            if rec.status != "BOUND":
                return False
            if rec.child_session_id != child_session_id or rec.child_invocation_id != child_invocation_id:
                return False
        return True

    def _current_delegation_record(
        self,
        invocation_id: str,
        parent_inv_id: str,
        *,
        scope: str = "",
        session_id: str = "",
    ) -> DelegationRecord | None:
        if not parent_inv_id:
            return None
        if invocation_id:
            rec = self.engine.find_delegation_by_child_invocation(invocation_id)
            if rec is not None:
                if scope and session_id:
                    if not self._validate_exact_binding(
                        rec,
                        scope=scope,
                        parent_inv_id=parent_inv_id,
                        child_session_id=session_id,
                        child_invocation_id=invocation_id,
                        require_bound=True,
                    ):
                        return None
                return rec
        return None

    def _ensure_child_bound(
        self, session_id: str, invocation_id: str, parent_inv_id: str, scope: str = ""
    ) -> DelegationRecord | None:
        if not parent_inv_id:
            return None
        rec = self.engine.find_delegation_by_child_invocation(invocation_id)
        if rec is not None:
            if not self._validate_exact_binding(
                rec,
                scope=scope,
                parent_inv_id=parent_inv_id,
                child_session_id=session_id,
                child_invocation_id=invocation_id,
                require_bound=True,
            ):
                return None
            return rec
        dk = _ACTIVE_DELEGATION_KEY.get()
        if (
            isinstance(dk, DelegationKey)
            and dk.parent_invocation_id == parent_inv_id
            and (not scope or dk.scope == scope)
        ):
            bound = self.engine.bind_delegation_child(
                dk, child_session_id=session_id, child_invocation_id=invocation_id
            )
            if not self._validate_exact_binding(
                bound,
                scope=scope,
                parent_inv_id=parent_inv_id,
                child_session_id=session_id,
                child_invocation_id=invocation_id,
                require_bound=True,
            ):
                return None
            return bound
        return None

    async def before_run_callback(self, *, invocation_context: Any) -> Any:
        if not self.strict_mode:
            return None
        _, invocation_id, scope, parent_inv_id = self._resolve_identity(invocation_context)
        if not parent_inv_id and _ACTIVE_DELEGATION_KEY.get() is None:
            ok, rule_id, reason = self._activate_root_run(scope, invocation_id)
            if not ok:
                if _genai_types is not None:
                    return _genai_types.Content(
                        role="model",
                        parts=[_genai_types.Part.from_text(text=f"{rule_id}: {reason}")],
                    )
                return {"status": "blocked_by_ifc", "rule_id": rule_id, "reason": reason}
        return None

    async def before_agent_callback(
        self, *, agent: Any, callback_context: Any
    ) -> Any:
        if not self.strict_mode:
            return None
        inv_ctx = getattr(callback_context, "_invocation_context", None)
        run_cfg = getattr(inv_ctx, "run_config", None) if inv_ctx is not None else None
        streaming_mode = getattr(run_cfg, "streaming_mode", None) if run_cfg is not None else None
        if streaming_mode is not None and str(streaming_mode).upper() not in ("NONE", "STREAMINGMODE.NONE"):
            if _genai_types is not None:
                return _genai_types.Content(
                    role="model",
                    parts=[
                        _genai_types.Part.from_text(
                            text="Strict IFC mode supports local unary workflows only; streaming mode rejected."
                        )
                    ],
                )
            return None

        session_id, invocation_id, scope, parent_inv_id = self._resolve_identity(callback_context)
        if not self._has_complete_raw_identity(callback_context):
            self._abort_strict_run(invocation_id, parent_inv_id, scope=scope)
            if _genai_types is not None:
                return _genai_types.Content(
                    role="model",
                    parts=[
                        _genai_types.Part.from_text(
                            text="Strict IFC mode rejected incomplete runtime identity."
                        )
                    ],
                )
            return None
        if parent_inv_id:
            active_ok, run_rule, run_reason = self._require_strict_run_active(
                invocation_id, parent_inv_id, scope=scope
            )
            if not active_ok:
                if _genai_types is not None:
                    return _genai_types.Content(
                        role="model",
                        parts=[_genai_types.Part.from_text(text=f"{run_rule}: {run_reason}")],
                    )
                return None
            try:
                rec = self._ensure_child_bound(session_id, invocation_id, parent_inv_id, scope=scope)
                if rec is None:
                    self._aborted_invocations.add(invocation_id)
                    if _genai_types is not None:
                        return _genai_types.Content(
                            role="model",
                            parts=[
                                _genai_types.Part.from_text(
                                    text="Strict IFC delegation aborted: missing bound delegation record."
                                )
                            ],
                        )
            except Exception:
                self._aborted_invocations.add(invocation_id)
                if _genai_types is not None:
                    return _genai_types.Content(
                        role="model",
                        parts=[
                            _genai_types.Part.from_text(
                                text="Strict IFC delegation aborted: failed to bind child session."
                            )
                        ],
                    )
        else:
            ok, run_rule, run_reason = self._activate_root_run(scope, invocation_id)
            if not ok:
                if _genai_types is not None:
                    return _genai_types.Content(
                        role="model",
                        parts=[_genai_types.Part.from_text(text=f"{run_rule}: {run_reason}")],
                    )
                return None
        return None

    async def before_model_callback(
        self, *, callback_context: Any, llm_request: Any
    ) -> Any:
        if not self.strict_mode:
            return None
        _, invocation_id, scope, parent_inv_id = self._resolve_identity(callback_context)
        active_ok, run_rule, run_reason = self._require_strict_run_active(
            invocation_id, parent_inv_id, scope=scope
        )
        if not active_ok:
            msg = f"{run_rule}: {run_reason}"
            if _AdkLlmResponse is not None and _genai_types is not None:
                return _AdkLlmResponse(
                    content=_genai_types.Content(
                        role="model",
                        parts=[_genai_types.Part.from_text(text=msg)],
                    )
                )
            return {"status": "aborted_by_ifc", "rule_id": run_rule, "text": msg}
        return None

    def memory_write(
        self,
        *,
        ctx: Any,
        namespace: str,
        key: str,
        payload: Any,
        writer_sources: Iterable[str] = (),
    ) -> MemoryEntry:
        """Trusted managed-memory write adapter that attaches the writer's current provenance labels."""
        session_id, _, scope, _ = self._resolve_identity(ctx)
        effective_scope = scope or session_id
        return self.engine.memory_write(
            scope=effective_scope,
            namespace=namespace,
            key=key,
            payload=payload,
            writer_session_id=session_id,
            writer_sources=writer_sources,
            carry_forward=True,
        )

    def memory_read(
        self,
        *,
        ctx: Any,
        namespace: str,
        key: str,
        version: int | None = None,
    ) -> MemoryReadResult:
        """Trusted managed-memory read adapter that commits stored provenance into the reader before returning."""
        session_id, invocation_id, scope, parent_inv_id = self._resolve_identity(ctx)
        effective_scope = scope or session_id
        active_del = self._current_delegation_record(invocation_id, parent_inv_id, scope=scope, session_id=session_id) if self.strict_mode else None
        res = self.engine.memory_read(
            scope=effective_scope,
            namespace=namespace,
            key=key,
            reader_session_id=session_id,
            version=version,
            strict=self.strict_mode,
            reader_invocation_id=invocation_id,
            reader_delegation_key=active_del.key if active_del is not None else None,
        )
        state = getattr(ctx, "state", None)
        if not res.allowed:
            dec = self.engine._record_decision(
                session_id,
                f"managed_memory_read:{namespace}/{key}",
                Decision(
                    allowed=False,
                    reason=res.reason,
                    rule_id=res.rule_id,
                    tainted=True,
                ),
                invocation_id=invocation_id,
            )
            self._emit_trace(
                "memory_read_denied",
                scope=effective_scope,
                namespace=namespace,
                key=key,
                version=res.version,
                rule_id=dec.rule_id,
                reason=dec.reason,
                policy_version="adk-ifc-guard/0.5.1",
                is_child=bool(parent_inv_id),
            )
            return res
        if res.allowed and res.found and res.sources and _is_state_mapping(state):
            all_sources = {r.source_tool for r in self.engine.get_taint_records(session_id)}
            all_sources.update(res.sources)
            next_seq = self.engine.bump_session_state_meta(session_id, invocation_id)
            self.engine.record_invocation_taint(
                invocation_id, all_sources, scope=scope, session_id=session_id, seq=next_seq
            )
            state[TAINT_STATE_KEY] = self.engine.sign_taint_token(
                session_id, all_sources, seq=next_seq, scope=scope
            )
        return res

    def memory_reset_label(
        self,
        *,
        scope: str,
        namespace: str,
        key: str,
        payload: Any,
        trusted_reason: str = "explicit_host_reset",
    ) -> MemoryEntry:
        """Explicit trusted host-only declassification for managed memory."""
        return self.engine.memory_reset_label(
            scope=scope,
            namespace=namespace,
            key=key,
            payload=payload,
            trusted_reason=trusted_reason,
        )

    async def before_tool_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any
    ) -> dict[str, Any] | None:
        session_id, invocation_id, scope, parent_inv_id = self._resolve_identity(tool_context)
        tool_name = getattr(tool, "name", str(tool))
        call_id = getattr(tool_context, "function_call_id", "") or ""
        agent_name = getattr(tool_context, "agent_name", "") or ""
        state = getattr(tool_context, "state", None)

        if self.strict_mode:
            if not self._has_complete_raw_identity(tool_context, require_call_id=True):
                self._guard_denied_calls.add((invocation_id, call_id))
                return {
                    "status": "blocked_by_ifc",
                    "rule_id": "IFC_MISSING_IDENTITY",
                    "reason": "Strict IFC mode requires complete raw app_name, user_id, session_id, invocation_id, and call_id (fail-closed).",
                    "receipt_hmac": "",
                }
            active_ok, run_rule, run_reason = self._require_strict_run_active(
                invocation_id, parent_inv_id, scope=scope
            )
            if not active_ok:
                self._guard_denied_calls.add((invocation_id, call_id))
                return {
                    "status": "blocked_by_ifc",
                    "rule_id": run_rule,
                    "reason": run_reason,
                    "receipt_hmac": "",
                }

        try:
            if self.strict_mode and parent_inv_id:
                bound_rec = self._ensure_child_bound(session_id, invocation_id, parent_inv_id, scope=scope)
                if bound_rec is None:
                    self._abort_strict_run(invocation_id, parent_inv_id, scope=scope)
                    self._guard_denied_calls.add((invocation_id, call_id))
                    return {
                        "status": "blocked_by_ifc",
                        "rule_id": "IFC_DELEGATION_UNBOUND",
                        "reason": "Strict child dispatch lacked a bound delegation record (fail-closed).",
                        "receipt_hmac": "",
                    }

            if self.strict_mode and self._allowlist_enabled:
                root_run_id = self._resolve_root_run_id(invocation_id, parent_inv_id)
                active_del = self._current_delegation_record(invocation_id, parent_inv_id, scope=scope, session_id=session_id)
                reg_tool_id = self.resolve_registered_tool_id(tool)
                deny_rule = ""
                deny_reason = ""
                if not self.policy_revision:
                    deny_rule = "IFC_POLICY_MISSING"
                    deny_reason = "Missing policy revision for strict tool authorization (fail-closed)."
                elif reg_tool_id is None:
                    deny_rule = "IFC_TOOL_UNREGISTERED"
                    deny_reason = f"Tool '{tool_name}' lacks a valid host-registered tool object identity (fail-closed)."
                elif active_del is not None and active_del.policy_revision != self.policy_revision:
                    deny_rule = "IFC_POLICY_REVISION_MISMATCH"
                    deny_reason = "Delegation policy revision mismatch on tool dispatch (fail-closed)."
                elif active_del is not None and (
                    active_del.key.scope != scope or active_del.status != "BOUND"
                ):
                    deny_rule = "IFC_DELEGATION_INVALID_STATE"
                    deny_reason = "Delegation scope or lifecycle state invalid on tool dispatch (fail-closed)."
                else:
                    if active_del is not None:
                        effective_grants = self.engine.get_delegation_tools(active_del.key)
                    elif parent_inv_id:
                        effective_grants = set()
                    else:
                        effective_grants = set(self.root_tool_grants)
                    if reg_tool_id not in effective_grants:
                        deny_rule = "IFC_TOOL_NOT_GRANTED"
                        meta = self._delegation_meta.get(active_del.key) if active_del is not None else None
                        if meta is not None:
                            agent_tool_id, parent_grants, child_configured = meta
                            if reg_tool_id in child_configured and reg_tool_id not in parent_grants:
                                deny_reason = (
                                    f"Parent grant intersection deny: child delegation '{agent_tool_id}' was granted "
                                    f"'{reg_tool_id}', but parent invocation '{parent_inv_id}' does not hold grant "
                                    f"for '{reg_tool_id}' (fail-closed)."
                                )
                            else:
                                deny_reason = (
                                    f"Child allowlist deny: tool '{reg_tool_id}' is not granted to child delegation "
                                    f"'{agent_tool_id}' (fail-closed)."
                                )
                        else:
                            deny_reason = (
                                f"Tool '{reg_tool_id}' is not in the effective least-privilege allowlist (fail-closed)."
                            )

                if deny_rule:
                    try:
                        self.engine.record_tool_authorization(
                            scope=scope,
                            root_run_id=root_run_id,
                            invocation_id=invocation_id,
                            call_id=call_id,
                            registered_tool_id=reg_tool_id or "",
                            policy_revision=self.policy_revision or "",
                            allowed=False,
                            rule_id=deny_rule,
                        )
                    except Exception:
                        pass
                    dec = self.engine._record_decision(
                        session_id,
                        tool_name,
                        Decision(
                            allowed=False,
                            reason=deny_reason,
                            rule_id=deny_rule,
                            tainted=self.engine.is_tainted(session_id),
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
                        parent_call_id=active_del.key.parent_call_id if active_del is not None else "",
                        args=dict(tool_args or {}),
                        rule_id=dec.rule_id,
                        reason=dec.reason,
                        policy_version="adk-ifc-guard/0.5.1",
                        is_child=bool(parent_inv_id),
                    )
                    if self.completion_adapter is not None and not parent_inv_id:
                        try:
                            self.completion_adapter.record_denial(
                                scope=scope,
                                root_run_id=root_run_id,
                                invocation_id=invocation_id,
                                call_id=call_id,
                                registered_tool_id=reg_tool_id or "",
                                policy_revision=self.policy_revision or "",
                                rule_id=dec.rule_id,
                            )
                        except Exception:
                            pass
                    self._guard_denied_calls.add((invocation_id, call_id))
                    return {
                        "status": "blocked_by_ifc",
                        "rule_id": dec.rule_id,
                        "reason": dec.reason,
                        "receipt_hmac": dec.receipt_hmac,
                    }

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
                if self.strict_mode:
                    self._guard_denied_calls.add((invocation_id, call_id))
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
                if self.strict_mode:
                    self._guard_denied_calls.add((invocation_id, call_id))
                    self._abort_strict_run(invocation_id, parent_inv_id, scope=scope)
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
            if self.strict_mode:
                if self.completion_adapter is not None and not parent_inv_id:
                    try:
                        _rr = self._resolve_root_run_id(invocation_id, parent_inv_id)
                        self.completion_adapter.record_denial(
                            scope=scope,
                            root_run_id=_rr,
                            invocation_id=invocation_id,
                            call_id=call_id,
                            registered_tool_id=self.resolve_registered_tool_id(tool) or "",
                            policy_revision=self.policy_revision or "",
                            rule_id=decision.rule_id,
                        )
                    except Exception:
                        pass
                self._guard_denied_calls.add((invocation_id, call_id))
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
        is_agent_tool = bool(invocation_id and (hasattr(tool, "agent") or type(tool).__name__ == "AgentTool"))
        if is_agent_tool:
            _PARENT_AGENT_CALL_ID.set(call_id)
            if not hasattr(self, "_agent_tool_stack"):
                self._agent_tool_stack = {}
            self._agent_tool_stack.setdefault(invocation_id, []).append(call_id)
            if self.strict_mode:
                try:
                    root_run_id = self._resolve_root_run_id(invocation_id, parent_inv_id)
                    active_del = self._current_delegation_record(invocation_id, parent_inv_id, scope=scope, session_id=session_id)
                    child_dk = DelegationKey(
                        scope=scope,
                        root_run_id=root_run_id,
                        parent_invocation_id=invocation_id,
                        parent_call_id=call_id,
                    )
                    allowed_child_tools: set[str] | None = None
                    reg_agent_tool_id = self.resolve_registered_tool_id(tool)
                    tool_auth_rec: dict[str, Any] | None = None
                    if self._allowlist_enabled:
                        if active_del is not None:
                            parent_grants = self.engine.get_delegation_tools(active_del.key)
                        else:
                            parent_grants = set(self.root_tool_grants)
                        child_configured = (
                            set(self.delegation_tool_grants.get(reg_agent_tool_id, ()))
                            if reg_agent_tool_id is not None
                            else set()
                        )
                        allowed_child_tools = parent_grants & child_configured
                        tool_auth_rec = {
                            "scope": scope,
                            "root_run_id": root_run_id,
                            "invocation_id": invocation_id,
                            "call_id": call_id,
                            "registered_tool_id": reg_agent_tool_id or "",
                            "policy_revision": self.policy_revision,
                            "allowed": True,
                            "rule_id": "IFC_TOOL_GRANTED",
                        }

                    parent_sources = {r.source_tool for r in self.engine.get_taint_records(session_id)}
                    owner_token = self._resolve_owner_token(root_run_id)
                    self.engine.register_delegation(
                        key=child_dk,
                        parent_session_id=session_id,
                        policy_revision=self.policy_revision,
                        initial_sources=parent_sources,
                        allowed_tools=allowed_child_tools,
                        tool_auth=tool_auth_rec,
                        require_active_run=True,
                        owner_token=owner_token,
                    )
                    if self._allowlist_enabled:
                        self._delegation_meta[child_dk] = (
                            reg_agent_tool_id or tool_name,
                            frozenset(parent_grants),
                            frozenset(child_configured),
                        )
                    self._pending_delegations[(invocation_id, call_id)] = child_dk
                    self._delegation_key_tokens[(invocation_id, call_id)] = _ACTIVE_DELEGATION_KEY.set(child_dk)
                    self._root_run_tokens[(invocation_id, call_id)] = _ROOT_RUN_ID.set(root_run_id)
                except RunStateError as exc:
                    self._guard_denied_calls.add((invocation_id, call_id))
                    if exc.rule_id == "IFC_WORKFLOW_ABORTED":
                        self._aborted_root_runs.add(root_run_id)
                    return {
                        "status": "blocked_by_ifc",
                        "rule_id": exc.rule_id,
                        "reason": exc.reason,
                        "receipt_hmac": "",
                    }
                except Exception as exc:
                    self._guard_denied_calls.add((invocation_id, call_id))
                    self._abort_strict_run(invocation_id, parent_inv_id, scope=scope)
                    return {
                        "status": "blocked_by_ifc",
                        "rule_id": "IFC_DELEGATION_REGISTER_FAIL",
                        "reason": f"Failed to register strict delegation handoff (fail-closed): {exc}",
                        "receipt_hmac": "",
                    }
        elif self.strict_mode and self._allowlist_enabled:
            try:
                root_run_id = self._resolve_root_run_id(invocation_id, parent_inv_id)
                reg_tool_id = self.resolve_registered_tool_id(tool)
                owner_token = self._resolve_owner_token(root_run_id)
                self.engine.record_tool_authorization(
                    scope=scope,
                    root_run_id=root_run_id,
                    invocation_id=invocation_id,
                    call_id=call_id,
                    registered_tool_id=reg_tool_id or "",
                    policy_revision=self.policy_revision,
                    allowed=True,
                    rule_id="IFC_TOOL_GRANTED",
                    require_active_run=True,
                    owner_token=owner_token,
                )
            except RunStateError as exc:
                self._guard_denied_calls.add((invocation_id, call_id))
                if exc.rule_id == "IFC_WORKFLOW_ABORTED":
                    self._aborted_root_runs.add(root_run_id)
                return {
                    "status": "blocked_by_ifc",
                    "rule_id": exc.rule_id,
                    "reason": exc.reason,
                    "receipt_hmac": "",
                }
            except Exception as exc:
                self._guard_denied_calls.add((invocation_id, call_id))
                self._abort_strict_run(invocation_id, parent_inv_id, scope=scope)
                return {
                    "status": "blocked_by_ifc",
                    "rule_id": "IFC_FAIL_CLOSED_ERROR",
                    "reason": f"Failed to persist strict tool authorization receipt (fail-closed): {exc}",
                    "receipt_hmac": "",
                }
        return None

    async def after_tool_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any, result: dict[str, Any]
    ) -> dict[str, Any] | None:
        session_id, invocation_id, scope, parent_inv_id = self._resolve_identity(tool_context)
        tool_name = getattr(tool, "name", str(tool))
        call_id = getattr(tool_context, "function_call_id", "") or ""
        agent_name = getattr(tool_context, "agent_name", "") or ""
        state = getattr(tool_context, "state", None)
        is_agent_tool_early = hasattr(tool, "agent") or type(tool).__name__ == "AgentTool"
        was_guard_denied = (
            (invocation_id, call_id) in self._guard_denied_calls
            if self.strict_mode
            else (isinstance(result, dict) and result.get("status") == "blocked_by_ifc")
        )
        if self.strict_mode:
            self._guard_denied_calls.discard((invocation_id, call_id))
            if not was_guard_denied and not self._has_complete_raw_identity(tool_context, require_call_id=True):
                self._abort_strict_run(invocation_id, parent_inv_id, scope=scope)
                return {
                    "status": "blocked_by_ifc",
                    "rule_id": "IFC_MISSING_IDENTITY",
                    "reason": "Strict post-tool return rejected due to incomplete raw identity (fail-closed).",
                    "receipt_hmac": "",
                }
            if not was_guard_denied:
                active_ok, run_rule, run_reason = self._require_strict_run_active(
                    invocation_id, parent_inv_id, scope=scope
                )
                if not active_ok:
                    # Enforce durable ACTIVE run requirement at publication (including cross-instance aborts)!
                    dk_abort = self._pending_delegations.pop((invocation_id, call_id), None)
                    if run_rule != "IFC_RUN_COMPLETED":
                        self._abort_strict_run(invocation_id, parent_inv_id, dk_abort, scope=scope)
                    return {
                        "status": "blocked_by_ifc",
                        "rule_id": run_rule,
                        "reason": run_reason,
                        "receipt_hmac": "",
                    }

        if self.strict_mode and not is_agent_tool_early:
            if not was_guard_denied:
                try:
                    token = self.engine.observe_tool_result(session_id=session_id, tool_name=tool_name, result=result)
                    if parent_inv_id:
                        active_del = self._current_delegation_record(invocation_id, parent_inv_id, scope=scope, session_id=session_id)
                        if active_del is None:
                            self._abort_strict_run(invocation_id, parent_inv_id, scope=scope)
                            return {
                                "status": "blocked_by_ifc",
                                "rule_id": "IFC_DELEGATION_UNBOUND",
                                "reason": "Strict child tool return rejected due to missing or invalid delegation binding (fail-closed).",
                                "receipt_hmac": "",
                            }
                        cur_sources = {r.source_tool for r in self.engine.get_taint_records(session_id)}
                        cur_sources.update(token.get("sources", []))
                        if cur_sources:
                            self.engine.record_delegation_sources(active_del.key, cur_sources)
                    if self.completion_adapter is not None and not parent_inv_id:
                        _rr = self._resolve_root_run_id(invocation_id, parent_inv_id)
                        _reg_id = self.resolve_registered_tool_id(tool) or ""
                        self.completion_adapter.record_post_tool(
                            scope=scope,
                            root_run_id=_rr,
                            invocation_id=invocation_id,
                            call_id=call_id,
                            registered_tool_id=_reg_id,
                            policy_revision=self.policy_revision or "",
                            raw_result=result,
                            owner_token=self._run_owner_tokens.get(_rr, ""),
                        )
                except Exception as exc:
                    # Record in-process stop AND durable run-scoped abort FIRST before any fallible recovery lookup!
                    self._abort_strict_run(invocation_id, parent_inv_id, scope=scope)
                    try:
                        active_del = self._current_delegation_record(
                            invocation_id, parent_inv_id, scope=scope, session_id=session_id
                        )
                        if active_del is not None:
                            self._abort_strict_run(
                                invocation_id, parent_inv_id, active_del.key, scope=scope
                            )
                    except Exception:
                        pass
                    return {
                        "status": "blocked_by_ifc",
                        "rule_id": "IFC_POST_TOOL_COMMIT_FAIL",
                        "reason": f"Failed to commit post-tool provenance before release (fail-closed): {exc}",
                        "receipt_hmac": "",
                    }
            else:
                token = {"sources": []}
        elif self.strict_mode and is_agent_tool_early:
            # Defer observing/tracing raw child content until after finalize_delegation_return commits!
            token = {"sources": []}
        else:
            token = self.engine.observe_tool_result(session_id=session_id, tool_name=tool_name, result=result)

        if not was_guard_denied and not (self.strict_mode and is_agent_tool_early):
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

        if self.strict_mode and is_agent_tool and not was_guard_denied:
            dk_tok = self._delegation_key_tokens.pop((invocation_id, call_id), None)
            if dk_tok is not None:
                try:
                    _ACTIVE_DELEGATION_KEY.reset(dk_tok)
                except ValueError:
                    _ACTIVE_DELEGATION_KEY.set(None)
            rr_tok = self._root_run_tokens.pop((invocation_id, call_id), None)
            if rr_tok is not None:
                try:
                    _ROOT_RUN_ID.reset(rr_tok)
                except ValueError:
                    _ROOT_RUN_ID.set("")

            child_dk = self._pending_delegations.pop((invocation_id, call_id), None)
            if child_dk is None:
                child_dk = DelegationKey(
                    scope=scope,
                    root_run_id=self._resolve_root_run_id(invocation_id, parent_inv_id),
                    parent_invocation_id=invocation_id,
                    parent_call_id=call_id,
                )
            try:
                parent_del = self._current_delegation_record(invocation_id, parent_inv_id, scope=scope, session_id=session_id)
                if parent_inv_id and parent_del is None:
                    self._abort_strict_run(invocation_id, parent_inv_id, child_dk, scope=scope)
                    self._emit_trace(
                        "delegation_aborted",
                        agent=agent_name,
                        tool=tool_name,
                        call_id=call_id,
                        rule_id="IFC_DELEGATION_UNBOUND",
                        reason="Nested delegation return rejected due to missing or invalid parent delegation binding (fail-closed).",
                        is_child=True,
                    )
                    return {
                        "status": "blocked_by_ifc",
                        "rule_id": "IFC_DELEGATION_UNBOUND",
                        "reason": "Nested delegation return rejected due to missing or invalid parent delegation binding (fail-closed).",
                        "receipt_hmac": "",
                    }
                ok, merged_sources, ret_rule, ret_reason = self.engine.finalize_delegation_return(
                    key=child_dk,
                    parent_session_id=session_id,
                    parent_invocation_id=invocation_id,
                    expected_policy_revision=self.policy_revision,
                    parent_delegation_key=parent_del.key if parent_del is not None else None,
                )
            except Exception as exc:
                self._abort_strict_run(invocation_id, parent_inv_id, child_dk, scope=scope)
                self._emit_trace(
                    "delegation_aborted",
                    agent=agent_name,
                    tool=tool_name,
                    call_id=call_id,
                    rule_id="IFC_DELEGATION_RETURN_COMMIT_FAIL",
                    reason=f"Failed to commit child delegation return trust (fail-closed): {exc}",
                    is_child=bool(parent_inv_id),
                )
                return {
                    "status": "blocked_by_ifc",
                    "rule_id": "IFC_DELEGATION_RETURN_COMMIT_FAIL",
                    "reason": f"Failed to commit child delegation return trust (fail-closed): {exc}",
                    "receipt_hmac": "",
                }

            if not ok:
                self._abort_strict_run(invocation_id, parent_inv_id, child_dk, scope=scope)
                self._emit_trace(
                    "delegation_aborted",
                    agent=agent_name,
                    tool=tool_name,
                    call_id=call_id,
                    rule_id=ret_rule,
                    reason=ret_reason,
                    is_child=bool(parent_inv_id),
                )
                return {
                    "status": "blocked_by_ifc",
                    "rule_id": ret_rule,
                    "reason": ret_reason,
                    "receipt_hmac": "",
                }

            # Observe child result text for any injection patterns only after verified return commits
            try:
                obs_tok = self.engine.observe_tool_result(session_id=session_id, tool_name=tool_name, result=result)
                merged_sources = merged_sources | set(obs_tok.get("sources", []))
                if _is_state_mapping(state) and merged_sources:
                    next_seq = self.engine.bump_session_state_meta(session_id, invocation_id)
                    self.engine.record_invocation_taint(
                        invocation_id, merged_sources, scope=scope, session_id=session_id, seq=next_seq
                    )
                    state[TAINT_STATE_KEY] = self.engine.sign_taint_token(
                        session_id, merged_sources, seq=next_seq, scope=scope
                    )
            except Exception as exc:
                self._abort_strict_run(invocation_id, parent_inv_id, child_dk, scope=scope)
                return {
                    "status": "blocked_by_ifc",
                    "rule_id": "IFC_DELEGATION_STATE_SYNC_FAIL",
                    "reason": f"Failed to sync verified return state (fail-closed): {exc}",
                    "receipt_hmac": "",
                }

            # Emit trace with child result ONLY AFTER verified return has committed!
            self._emit_trace(
                "tool_executed",
                agent=agent_name,
                tool=tool_name,
                call_id=call_id,
                args=dict(tool_args or {}),
                result=result,
                policy_version="adk-ifc-guard/0.5.0",
                is_child=bool(parent_inv_id),
            )
            return None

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

    async def on_tool_error_callback(
        self, *, tool: Any, tool_args: dict[str, Any], tool_context: Any, error: Exception
    ) -> dict[str, Any] | None:
        if not self.strict_mode:
            return None
        session_id, invocation_id, scope, parent_inv_id = self._resolve_identity(tool_context)
        call_id = getattr(tool_context, "function_call_id", "") or ""
        dk_tok = self._delegation_key_tokens.pop((invocation_id, call_id), None)
        if dk_tok is not None:
            try:
                _ACTIVE_DELEGATION_KEY.reset(dk_tok)
            except ValueError:
                _ACTIVE_DELEGATION_KEY.set(None)
        rr_tok = self._root_run_tokens.pop((invocation_id, call_id), None)
        if rr_tok is not None:
            try:
                _ROOT_RUN_ID.reset(rr_tok)
            except ValueError:
                _ROOT_RUN_ID.set("")
        child_dk = self._pending_delegations.pop((invocation_id, call_id), None)
        # Record in-process stop and durable run abort FIRST (never let a SQLite lookup throw before aborting!)
        self._abort_strict_run(invocation_id, parent_inv_id, child_dk, scope=scope)
        if child_dk is None:
            try:
                active_del = self._current_delegation_record(
                    invocation_id, parent_inv_id, scope=scope, session_id=session_id
                )
                if active_del is not None:
                    self._abort_strict_run(invocation_id, parent_inv_id, active_del.key, scope=scope)
            except Exception:
                pass
        if self.completion_adapter is not None and not parent_inv_id:
            try:
                _rr = self._resolve_root_run_id(invocation_id, parent_inv_id)
                self.completion_adapter.record_tool_error(
                    scope=scope,
                    root_run_id=_rr,
                    invocation_id=invocation_id,
                    call_id=call_id,
                    registered_tool_id=self.resolve_registered_tool_id(tool) or "",
                    policy_revision=self.policy_revision or "",
                    error_type=type(error).__name__,
                )
            except Exception:
                pass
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
        # Strict-mode root completion and _ROOT_RUN_ID cleanup are owned exclusively by guard_run()'s finally
        # for the wrapper that acquired the exclusive claim; strict mode never clears session taint here.
        if self.clear_on_run_end and not self.strict_mode:
            self.engine.clear_session(self._resolve_session_id(invocation_context))

    async def on_run_error_callback(self, *, invocation_context: Any, error: Exception) -> None:
        if self.strict_mode:
            tracker = _GUARDED_RUN_TRACKER.get()
            claimed = (
                tracker.get("claimed_run")
                if isinstance(tracker, dict) and tracker.get("plugin") is self
                else None
            )
            if isinstance(claimed, tuple) and len(claimed) == 3:
                sc, rr, claimed_tok = claimed
                if sc and rr and claimed_tok:
                    try:
                        aborted, aborted_invs = self.engine.abort_claimed_run(
                            sc, rr, claimed_tok, reason=f"run_error:{type(error).__name__}"
                        )
                        if aborted:
                            self._aborted_root_runs.add(rr)
                            self._aborted_invocations.add(rr)
                            for inv in aborted_invs:
                                if inv:
                                    self._aborted_invocations.add(inv)
                    except Exception as exc:
                        self._record_storage_abort_error(sc, rr, rr, exc)
        if self.clear_on_run_end and not self.strict_mode:
            self.engine.clear_session(self._resolve_session_id(invocation_context))
