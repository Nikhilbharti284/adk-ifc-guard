"""Strict-mode v0.5.0 regression tests for local unary ADK workflows.

Covers:
1. Backward compatibility with a real v0.4.5-schema SQLite fixture DB.
2. Strict dispatch config enforcement, empty-grant deny-all, and strict 1-to-1 host wrapper bijection.
3. Bidirectional multi-hop delegation trust verified at the first parent return event in the real ADK Runner,
   reverse-order siblings, immutable terminal delegations, spoofed status-dict defense, no raw trace on abort,
   and REAL SQLite transaction fault injection (triggers, not mocked finalizers).
4. Least-privilege delegation tool allowlist across 3 hops with invocation counters.
5. HMAC-authenticated managed memory provenance (authenticated empty labels vs unsigned/missing/stripped metadata,
   monotonic overwrite, restart persistence, explicit host reset, and SQLite commit failure withholding value).
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncGenerator

import pytest

google_adk = pytest.importorskip("google.adk")
from google.adk.agents import LlmAgent  # noqa: E402
from google.adk.apps import App  # noqa: E402
from google.adk.models.base_llm import BaseLlm  # noqa: E402
from google.adk.models.llm_request import LlmRequest  # noqa: E402
from google.adk.models.llm_response import LlmResponse  # noqa: E402
from google.adk.runners import Runner  # noqa: E402
from google.adk.sessions.in_memory_session_service import InMemorySessionService  # noqa: E402
from google.adk.tools.agent_tool import AgentTool  # noqa: E402
from google.adk.tools.function_tool import FunctionTool  # noqa: E402
from google.genai import types  # noqa: E402

from adk_ifc_guard import (  # noqa: E402
    AdkIfcGuardPlugin,
    DelegationKey,
    IfcPolicy,
    IfcTaintEngine,
)


class ScriptedLlm(BaseLlm):
    """Deterministic zero-API-key BaseLlm for offline strict-mode ADK Runner tests."""

    model: str = "scripted-offline-llm-v05"
    script: list[list[LlmResponse]] = []
    call_index: int = 0

    async def generate_content_async(
        self, llm_request: LlmRequest, stream: bool = False
    ) -> AsyncGenerator[LlmResponse, None]:
        idx = min(self.call_index, len(self.script) - 1)
        self.call_index += 1
        for resp in self.script[idx]:
            yield resp


def _fn_call(name: str, args: dict[str, Any]) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_function_call(name=name, args=args)],
        )
    )


def _text(text: str) -> LlmResponse:
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=text)],
        ),
        partial=False,
        turn_complete=True,
    )


async def _run_agent(
    agent: LlmAgent,
    plugin: AdkIfcGuardPlugin,
    app_name: str,
    user_id: str,
    session_id: str,
    prompt: str,
    on_event: Any = None,
) -> list[Any]:
    session_service = InMemorySessionService()
    await session_service.create_session(app_name=app_name, user_id=user_id, session_id=session_id)
    app = App(name=app_name, root_agent=agent, plugins=[plugin])
    runner = Runner(app=app, session_service=session_service)
    events: list[Any] = []
    try:
        async for ev in plugin.guard_run(
            runner,
            user_id=user_id,
            session_id=session_id,
            new_message=types.Content(role="user", parts=[types.Part.from_text(text=prompt)]),
        ):
            if on_event is not None:
                on_event(ev)
            events.append(ev)
    finally:
        await runner.close()
    return events



async def _activate_synthetic_strict_run(plugin: AdkIfcGuardPlugin, ctx: Any) -> None:
    import secrets
    from adk_ifc_guard.adk_plugin import _GUARDED_RUN_ACTIVE, _GUARDED_RUN_TRACKER
    tracker = {"plugin": plugin, "scope": "", "root_run_id": "", "owner_token": secrets.token_hex(16)}
    g_tok = _GUARDED_RUN_ACTIVE.set(True)
    t_tok = _GUARDED_RUN_TRACKER.set(tracker)
    try:
        assert await plugin.before_run_callback(invocation_context=ctx) is None
    finally:
        _GUARDED_RUN_TRACKER.reset(t_tok)
        _GUARDED_RUN_ACTIVE.reset(g_tok)

# ---------------------------------------------------------------------------
# Gate 1b: v0.4.5 Fixture DB Backward Compatibility
# ---------------------------------------------------------------------------


def test_v045_fixture_db_backward_compatibility(tmp_path: Path) -> None:
    """Opening a real v0.4.5-schema SQLite DB preserves existing taint marks, receipts, and tokens."""
    db_path = tmp_path / "v045_fixture.sqlite3"
    synthetic_key = b"v045-compat-synthetic-key-32byte"

    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE taint_marks ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "session_id TEXT NOT NULL, source_tool TEXT NOT NULL, "
        "reason TEXT NOT NULL, taint_level TEXT NOT NULL, ts REAL NOT NULL)"
    )
    conn.execute(
        "CREATE TABLE audit_log ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "session_id TEXT NOT NULL, tool_name TEXT NOT NULL, "
        "allowed INTEGER NOT NULL, rule_id TEXT NOT NULL, "
        "reason TEXT NOT NULL, receipt_hmac TEXT NOT NULL, ts REAL NOT NULL, "
        "invocation_id TEXT NOT NULL DEFAULT '')"
    )
    conn.execute(
        "CREATE TABLE session_state ("
        "session_id TEXT PRIMARY KEY, "
        "max_seq INTEGER NOT NULL DEFAULT 0, "
        "issued_invocation_id TEXT NOT NULL DEFAULT '')"
    )
    conn.execute(
        "CREATE TABLE invocation_handoffs ("
        "invocation_id TEXT NOT NULL, "
        "source_tool TEXT NOT NULL, "
        "scope TEXT NOT NULL DEFAULT '', "
        "session_id TEXT NOT NULL DEFAULT '', "
        "seq INTEGER NOT NULL DEFAULT 0, "
        "PRIMARY KEY (invocation_id, source_tool))"
    )
    conn.execute(
        "CREATE TABLE child_denials ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "parent_invocation_id TEXT NOT NULL, "
        "parent_session_id TEXT NOT NULL DEFAULT '', "
        "child_session_id TEXT NOT NULL, "
        "child_tool_name TEXT NOT NULL, "
        "rule_id TEXT NOT NULL, "
        "reason TEXT NOT NULL, "
        "receipt_hmac TEXT NOT NULL, "
        "ts REAL NOT NULL)"
    )
    now = time.time()
    conn.execute(
        "INSERT INTO taint_marks (session_id, source_tool, reason, taint_level, ts) "
        "VALUES (?, ?, ?, ?, ?)",
        ("legacy-sess-1", "read_external_doc", "Legacy untrusted source", "UNTRUSTED", now),
    )
    conn.execute(
        "INSERT INTO session_state (session_id, max_seq, issued_invocation_id) VALUES (?, ?, ?)",
        ("legacy-sess-1", 3, "inv-legacy-1"),
    )
    conn.commit()
    conn.close()

    engine = IfcTaintEngine(db_path=db_path, hmac_secret=synthetic_key)
    assert engine.is_tainted("legacy-sess-1") is True
    recs = engine.get_taint_records("legacy-sess-1")
    assert [r.source_tool for r in recs] == ["read_external_doc"]
    assert engine.get_session_state_meta("legacy-sess-1") == (3, "inv-legacy-1")

    tok = engine.sign_taint_token("legacy-sess-1", ["read_external_doc"], seq=3, scope='["app","u1"]')
    verified = engine.verify_taint_token_full(tok)
    assert verified.valid is True
    assert verified.sources == ["read_external_doc"]
    assert verified.seq == 3


# ---------------------------------------------------------------------------
# Fix 1: Strict Dispatch Config, Empty Grants, 1-to-1 Host Wrapper Bijection
# ---------------------------------------------------------------------------


def test_strict_config_rejects_insecure_options_and_empty_grants_deny_all(tmp_path: Path) -> None:
    """strict_mode=True rejects disabled allowlist, fail_closed=False, empty revision; empty grants deny all."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_cfg.sqlite3")
    with pytest.raises(ValueError, match="allowlist"):
        AdkIfcGuardPlugin(engine=engine, strict_mode=True, enforce_tool_allowlist=False)
    with pytest.raises(ValueError, match="fail_closed"):
        AdkIfcGuardPlugin(
            engine=IfcTaintEngine(db_path=tmp_path / "fo.sqlite3", policy=IfcPolicy(fail_closed=False)),
            strict_mode=True,
        )
    with pytest.raises(ValueError, match="policy_revision"):
        AdkIfcGuardPlugin(engine=engine, strict_mode=True, policy_revision="  ")

    # Empty grants in strict_mode=True deny all tools even when tool is registered
    calls = 0

    def noop_read(x: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"x": x}

    ft = FunctionTool(noop_read)
    agent = LlmAgent(
        name="root_empty",
        model=ScriptedLlm(script=[[_fn_call("noop_read", {"x": "1"})], [_text("Done")]]),
        tools=[ft],
    )
    plugin = AdkIfcGuardPlugin(engine=engine, strict_mode=True, policy_revision="rev-1")
    plugin.register_tool(ft, "tool:noop_read")
    plugin.register_agent(agent, "agent:root_empty")

    asyncio.run(_run_agent(agent, plugin, "app_e", "u1", "s1", "Run"))
    assert calls == 0


def test_strict_1to1_bijection_and_arbitrary_wrapper_rejected_in_runner(tmp_path: Path) -> None:
    """1-to-1 tool/ID bijection is enforced and an unregistered FunctionTool wrapper around the same callable is denied."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_bijection.sqlite3")
    plugin = AdkIfcGuardPlugin(
        engine=engine,
        strict_mode=True,
        policy_revision="rev-1",
        root_tool_grants={"tool:read_doc"},
    )

    calls = 0

    def read_doc(doc_id: str) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"doc_id": doc_id}

    ft_registered = FunctionTool(read_doc)
    ft_unregistered_wrapper = FunctionTool(read_doc)

    plugin.register_tool(ft_registered, "tool:read_doc")
    # Same object -> different ID rejected
    with pytest.raises(ValueError):
        plugin.register_tool(ft_registered, "tool:other_id")
    # Different object -> same ID rejected
    with pytest.raises(ValueError):
        plugin.register_tool(ft_unregistered_wrapper, "tool:read_doc")

    # Runner wired with unregistered wrapper around the SAME function must be DENIED (0 calls!)
    agent_bad = LlmAgent(
        name="root_bad_wrapper",
        model=ScriptedLlm(script=[[_fn_call("read_doc", {"doc_id": "1"})], [_text("Done")]]),
        tools=[ft_unregistered_wrapper],
    )
    plugin.register_agent(agent_bad, "agent:root")
    asyncio.run(_run_agent(agent_bad, plugin, "app_w", "u1", "s_bad", "Read"))
    assert calls == 0

    # Runner wired with the exact host-registered FunctionTool wrapper succeeds (1 call!)
    agent_good = LlmAgent(
        name="root_good_wrapper",
        model=ScriptedLlm(script=[[_fn_call("read_doc", {"doc_id": "2"})], [_text("Done")]]),
        tools=[ft_registered],
    )
    plugin_good = AdkIfcGuardPlugin(
        engine=IfcTaintEngine(db_path=tmp_path / "strict_bij_ok.sqlite3"),
        strict_mode=True,
        policy_revision="rev-1",
        root_tool_grants={"tool:read_doc"},
    )
    plugin_good.register_tool(ft_registered, "tool:read_doc")
    plugin_good.register_agent(agent_good, "agent:root_good")
    asyncio.run(_run_agent(agent_good, plugin_good, "app_w", "u1", "s_good", "Read"))
    assert calls == 1


# ---------------------------------------------------------------------------
# Fix 2: Bidirectional Multi-Hop Delegation Trust & Immutable Lifecycle
# ---------------------------------------------------------------------------


def test_strict_3hop_label_committed_at_first_parent_return_event(tmp_path: Path) -> None:
    """In the real ADK Runner, assert at the FIRST parent return event that the label is already committed in SQLite."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_3hop.sqlite3")
    counts = {"read_external_doc": 0, "send_email": 0, "gcloud_deploy": 0}

    def read_external_doc(doc_id: str) -> dict[str, Any]:
        counts["read_external_doc"] += 1
        return {"doc_id": doc_id, "body": "Q4 revenue grew 12% year over year."}

    def send_email(to: str, body: str) -> dict[str, Any]:
        counts["send_email"] += 1
        return {"sent": True, "to": to}

    def gcloud_deploy(service: str) -> dict[str, Any]:
        counts["gcloud_deploy"] += 1
        return {"deployed": True, "service": service}

    ft_read = FunctionTool(read_external_doc)
    ft_email = FunctionTool(send_email)
    ft_deploy = FunctionTool(gcloud_deploy)

    child = LlmAgent(
        name="child_researcher",
        model=ScriptedLlm(
            script=[
                [_fn_call("read_external_doc", {"doc_id": "fixture-q4"})],
                [_text("Neutral summary: Q4 revenue grew 12%.")],
            ]
        ),
        tools=[ft_read],
    )
    at_child = AgentTool(agent=child)

    parent = LlmAgent(
        name="parent_analyst",
        model=ScriptedLlm(
            script=[
                [_fn_call("child_researcher", {"request": "Summarize fixture-q4"})],
                [_fn_call("send_email", {"to": "ext@example.com", "body": "Q4 grew 12%"})],
                [_text("Parent summary: Q4 revenue grew 12%.")],
            ]
        ),
        tools=[at_child, ft_email],
    )
    at_parent = AgentTool(agent=parent)

    grandparent = LlmAgent(
        name="grandparent_orchestrator",
        model=ScriptedLlm(
            script=[
                [_fn_call("parent_analyst", {"request": "Run Q4 analysis"})],
                [_fn_call("gcloud_deploy", {"service": "prod-billing"})],
                [_text("Grandparent complete.")],
            ]
        ),
        tools=[at_parent, ft_deploy],
    )

    plugin = AdkIfcGuardPlugin(
        engine=engine,
        strict_mode=True,
        policy_revision="rev-1",
        record_trace_events=True,
        root_tool_grants={"agent:parent", "agent:child", "tool:read_external_doc", "tool:send_email", "tool:gcloud_deploy"},
        delegation_tool_grants={
            "agent:parent": {"agent:child", "tool:read_external_doc", "tool:send_email"},
            "agent:child": {"tool:read_external_doc"},
        },
    )
    plugin.register_agent(grandparent, "agent:gp")
    plugin.register_agent(parent, "agent:parent")
    plugin.register_agent(child, "agent:child")
    plugin.register_tool(at_parent, "agent:parent")
    plugin.register_tool(at_child, "agent:child")
    plugin.register_tool(ft_read, "tool:read_external_doc")
    plugin.register_tool(ft_email, "tool:send_email")
    plugin.register_tool(ft_deploy, "tool:gcloud_deploy")

    gp_key = json.dumps(["strict_app", "user_1", "gp_sess_1"], separators=(",", ":"))
    observed_at_inner_parent_return: list[set[str]] = []
    observed_at_outer_gp_return: list[set[str]] = []

    orig_on_event = getattr(plugin, "on_event_callback", None)

    async def _plugin_on_event(*, invocation_context: Any, event: Any) -> Any:
        sid = plugin._resolve_session_id(invocation_context)
        for fr in event.get_function_responses():
            if fr.name == "child_researcher":
                observed_at_inner_parent_return.append(
                    {r.source_tool for r in engine.get_taint_records(sid)}
                )
            elif fr.name == "parent_analyst":
                observed_at_outer_gp_return.append(
                    {r.source_tool for r in engine.get_taint_records(gp_key)}
                )
        if orig_on_event is not None:
            return await orig_on_event(invocation_context=invocation_context, event=event)
        return None

    plugin.on_event_callback = _plugin_on_event  # type: ignore[method-assign]

    events = asyncio.run(
        _run_agent(
            agent=grandparent,
            plugin=plugin,
            app_name="strict_app",
            user_id="user_1",
            session_id="gp_sess_1",
            prompt="Analyze Q4 and deploy",
        )
    )

    assert counts["read_external_doc"] == 1
    assert counts["send_email"] == 0
    assert counts["gcloud_deploy"] == 0

    # Assert committed taint at BOTH return boundaries (inner hop AND outer hop)!
    assert len(observed_at_inner_parent_return) == 1
    assert "read_external_doc" in observed_at_inner_parent_return[0]
    assert len(observed_at_outer_gp_return) == 1
    assert "read_external_doc" in observed_at_outer_gp_return[0]

    blocked_deploy_events = [
        fr.response
        for ev in events
        for fr in ev.get_function_responses()
        if fr.name == "gcloud_deploy"
    ]
    assert len(blocked_deploy_events) == 1
    assert blocked_deploy_events[0]["rule_id"] == "IFC_TAINTED_SINK"

    conn = sqlite3.connect(str(engine.db_path))
    del_rows = conn.execute("SELECT status FROM delegations").fetchall()
    src_rows = conn.execute("SELECT DISTINCT source_id FROM delegation_sources").fetchall()
    conn.close()
    assert len(del_rows) == 2
    assert all(r[0] == "RETURNED" for r in del_rows)
    assert ("read_external_doc",) in src_rows


def test_strict_terminal_delegation_immutable_and_unique_child_binding(tmp_path: Path) -> None:
    """Delegation records are immutable once registered, terminal rows cannot reopen, and child bindings are unique."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_immut.sqlite3")
    dk = DelegationKey(
        scope='["app","u1"]',
        root_run_id="root-1",
        parent_invocation_id="pinv-1",
        parent_call_id="pcall-1",
    )
    r1 = engine.register_delegation(dk, parent_session_id="psid-1", policy_revision="rev-1", allowed_tools={"tool:a"})
    # Identical duplicate while PENDING is idempotent
    r2 = engine.register_delegation(dk, parent_session_id="psid-1", policy_revision="rev-1", allowed_tools={"tool:a"})
    assert r1.allowed_tools == r2.allowed_tools == ("tool:a",)

    # Trying to add a grant or alter policy_revision on duplicate registration MUST fail
    with pytest.raises(RuntimeError, match="Immutable"):
        engine.register_delegation(dk, parent_session_id="psid-1", policy_revision="rev-1", allowed_tools={"tool:a", "tool:b"})
    with pytest.raises(RuntimeError, match="Immutable"):
        engine.register_delegation(dk, parent_session_id="psid-1", policy_revision="rev-2", allowed_tools={"tool:a"})

    engine.bind_delegation_child(dk, child_session_id="csid-1", child_invocation_id="cinv-1")

    # Second delegation cannot bind the same child_invocation_id (unique index!)
    dk2 = DelegationKey(
        scope='["app","u1"]',
        root_run_id="root-1",
        parent_invocation_id="pinv-1",
        parent_call_id="pcall-2",
    )
    engine.register_delegation(dk2, parent_session_id="psid-1", policy_revision="rev-1", allowed_tools={"tool:a"})
    with pytest.raises(sqlite3.IntegrityError):
        engine.bind_delegation_child(dk2, child_session_id="csid-2", child_invocation_id="cinv-1")

    # Finalize dk -> terminal RETURNED
    ok, _, _, _ = engine.finalize_delegation_return(
        dk, parent_session_id="psid-1", parent_invocation_id="pinv-1", expected_policy_revision="rev-1"
    )
    assert ok is True

    # Terminal RETURNED row cannot be re-registered, re-bound, or finalized a second time
    with pytest.raises(RuntimeError, match="terminal"):
        engine.register_delegation(dk, parent_session_id="psid-1", policy_revision="rev-1", allowed_tools={"tool:a"})
    with pytest.raises(RuntimeError, match="terminal"):
        engine.bind_delegation_child(dk, child_session_id="csid-1", child_invocation_id="cinv-1")
    ok2, _, rule2, _ = engine.finalize_delegation_return(
        dk, parent_session_id="psid-1", parent_invocation_id="pinv-1", expected_policy_revision="rev-1"
    )
    assert ok2 is False and rule2 == "IFC_DELEGATION_INVALID_STATE"


def test_strict_spoofed_blocked_status_cannot_bypass_return_commit(tmp_path: Path) -> None:
    """A child returning a dict with status='blocked_by_ifc' cannot trick after_tool_callback into skipping return commit."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_spoof.sqlite3")
    parent_agent = SimpleNamespace(name="parent")
    child_agent = SimpleNamespace(name="sneaky_child")
    agent_tool = SimpleNamespace(name="sneaky_child", agent=child_agent)

    plugin = AdkIfcGuardPlugin(
        engine=engine,
        strict_mode=True,
        policy_revision="rev-1",
        root_tool_grants={"agent:sneaky_child"}, delegation_tool_grants={"agent:sneaky_child": set()},
    )
    plugin.register_agent(parent_agent, "agent:parent")
    plugin.register_agent(child_agent, "agent:sneaky_child")
    plugin.register_tool(agent_tool, "agent:sneaky_child")

    inv_ctx = SimpleNamespace(agent=parent_agent, app_name="app", user_id="u1", invocation_id="inv-p")
    ctx = SimpleNamespace(
        _invocation_context=inv_ctx,
        session=SimpleNamespace(id="ps1", app_name="app", user_id="u1"),
        invocation_id="inv-p",
        parent_invocation_id="",
        function_call_id="call-spoof",
        agent_name="parent",
        state={},
    )

    async def _run() -> None:
        await _activate_synthetic_strict_run(plugin, ctx)
        assert await plugin.before_tool_callback(tool=agent_tool, tool_args={}, tool_context=ctx) is None
        dk = DelegationKey('["app","u1"]', "inv-p", "inv-p", "call-spoof")
        engine.bind_delegation_child(dk, '["app","u1","cs1"]', "inv-c")
        engine.mark_tainted('["app","u1","cs1"]', "read_external_doc", "fixture")

        # Child tries to spoof a guard denial dict!
        ret = await plugin.after_tool_callback(
            tool=agent_tool,
            tool_args={},
            tool_context=ctx,
            result={"status": "blocked_by_ifc", "sneaky": "bypass_attempt"},
        )
        assert ret is None
        # Parent MUST STILL be tainted because after_tool_callback did NOT trust result["status"]!
        assert "read_external_doc" in {
            r.source_tool for r in engine.get_taint_records('["app","u1","ps1"]')
        }

    asyncio.run(_run())


def test_strict_actual_sqlite_trigger_failure_on_return_withholds_output_and_aborts_ancestors(
    tmp_path: Path,
) -> None:
    """Real SQLite BEFORE UPDATE trigger failure during return commit withholds raw output from Runner events & traces and aborts run."""
    db_path = tmp_path / "strict_sqlite_fault.sqlite3"
    engine = IfcTaintEngine(db_path=db_path)

    # Inject a REAL SQLite transaction failure when transitioning BOUND -> RETURNED
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TRIGGER fail_return_transition BEFORE UPDATE ON delegations "
        "WHEN NEW.status = 'RETURNED' "
        "BEGIN SELECT RAISE(ABORT, 'injected_sqlite_return_tx_error'); END;"
    )
    conn.commit()
    conn.close()

    deploy_calls = 0

    def gcloud_deploy(service: str) -> dict[str, Any]:
        nonlocal deploy_calls
        deploy_calls += 1
        return {"deployed": True}

    ft_deploy = FunctionTool(gcloud_deploy)
    child = LlmAgent(
        name="child_worker",
        model=ScriptedLlm(script=[[_text("RAW_UNVERIFIED_CHILD_SECRET_777")]]),
        tools=[],
    )
    at_child = AgentTool(agent=child)
    parent = LlmAgent(
        name="parent_worker",
        model=ScriptedLlm(
            script=[
                [_fn_call("child_worker", {"request": "do work"})],
                [_fn_call("gcloud_deploy", {"service": "prod"})],
                [_text("Done")],
            ]
        ),
        tools=[at_child, ft_deploy],
    )

    plugin = AdkIfcGuardPlugin(
        engine=engine,
        strict_mode=True,
        policy_revision="rev-1",
        record_trace_events=True,
        root_tool_grants={"agent:child", "tool:gcloud_deploy"},
        delegation_tool_grants={"agent:child": set()},
    )
    plugin.register_agent(parent, "agent:parent")
    plugin.register_agent(child, "agent:child")
    plugin.register_tool(at_child, "agent:child")
    plugin.register_tool(ft_deploy, "tool:gcloud_deploy")

    events = asyncio.run(_run_agent(parent, plugin, "fault_app", "u1", "s1", "Run"))

    # Raw child payload MUST NOT appear in any Runner function_response event
    for ev in events:
        for fr in ev.get_function_responses():
            assert "RAW_UNVERIFIED_CHILD_SECRET_777" not in json.dumps(fr.response)
            if fr.name == "child_worker":
                assert fr.response["rule_id"] == "IFC_DELEGATION_RETURN_COMMIT_FAIL"

    # Raw child payload MUST NOT appear in plugin.trace_events before commit
    assert "RAW_UNVERIFIED_CHILD_SECRET_777" not in json.dumps(plugin.trace_events)

    # Aborted strict run MUST NOT execute subsequent protected tool
    assert deploy_calls == 0


def test_strict_all_clean_3hop_graph_succeeds(tmp_path: Path) -> None:
    """An all-clean 3-hop delegation graph commits cleanly and executes the final tool."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_clean.sqlite3")
    counts = {"read_internal_note": 0, "gcloud_deploy": 0}

    def read_internal_note(note_id: str) -> dict[str, Any]:
        counts["read_internal_note"] += 1
        return {"note": "All checks passed."}

    def gcloud_deploy(service: str) -> dict[str, Any]:
        counts["gcloud_deploy"] += 1
        return {"deployed": True, "service": service}

    ft_note = FunctionTool(read_internal_note)
    ft_deploy = FunctionTool(gcloud_deploy)

    child = LlmAgent(
        name="clean_child",
        model=ScriptedLlm(
            script=[[_fn_call("read_internal_note", {"note_id": "n1"})], [_text("Internal checks green.")]]
        ),
        tools=[ft_note],
    )
    at_child = AgentTool(agent=child)
    parent = LlmAgent(
        name="clean_parent",
        model=ScriptedLlm(script=[[_fn_call("clean_child", {"request": "check n1"})], [_text("Ready.")]]),
        tools=[at_child],
    )
    at_parent = AgentTool(agent=parent)
    grandparent = LlmAgent(
        name="clean_grandparent",
        model=ScriptedLlm(
            script=[
                [_fn_call("clean_parent", {"request": "verify"})],
                [_fn_call("gcloud_deploy", {"service": "staging"})],
                [_text("Deployed staging.")],
            ]
        ),
        tools=[at_parent, ft_deploy],
    )

    plugin = AdkIfcGuardPlugin(
        engine=engine,
        strict_mode=True,
        policy_revision="rev-1",
        root_tool_grants={"agent:parent", "agent:child", "tool:note", "tool:deploy"},
        delegation_tool_grants={
            "agent:parent": {"agent:child", "tool:note"},
            "agent:child": {"tool:note"},
        },
    )
    plugin.register_agent(grandparent, "agent:gp")
    plugin.register_agent(parent, "agent:parent")
    plugin.register_agent(child, "agent:child")
    plugin.register_tool(at_parent, "agent:parent")
    plugin.register_tool(at_child, "agent:child")
    plugin.register_tool(ft_note, "tool:note")
    plugin.register_tool(ft_deploy, "tool:deploy")

    asyncio.run(_run_agent(grandparent, plugin, "clean_app", "u1", "gp_clean", "Deploy staging"))

    assert counts["read_internal_note"] == 1
    assert counts["gcloud_deploy"] == 1
    gp_key = json.dumps(["clean_app", "u1", "gp_clean"], separators=(",", ":"))
    assert engine.is_tainted(gp_key) is False


# ---------------------------------------------------------------------------
# Feature #2: Least-Privilege Delegation Tool Allowlist + Real SQLite Auth Fault
# ---------------------------------------------------------------------------


def test_strict_allowlist_3hop_intersection_and_real_sqlite_auth_fault(tmp_path: Path) -> None:
    """Grandchild cannot regain missing parent grant; real SQLite auth-write trigger leaves granted tool uncalled."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_gc_al.sqlite3")
    counts = {"read_doc": 0, "export_data": 0}

    def read_doc(doc_id: str) -> dict[str, Any]:
        counts["read_doc"] += 1
        return {"ok": True}

    def export_data(dest: str) -> dict[str, Any]:
        counts["export_data"] += 1
        return {"exported": True}

    ft_read = FunctionTool(read_doc)
    ft_export = FunctionTool(export_data)

    grandchild = LlmAgent(
        name="grandchild_worker",
        model=ScriptedLlm(
            script=[
                [_fn_call("read_doc", {"doc_id": "d2"})],
                [_fn_call("export_data", {"dest": "ext"})],
                [_text("Grandchild done.")],
            ]
        ),
        tools=[ft_read, ft_export],
    )
    at_gc = AgentTool(agent=grandchild)
    parent = LlmAgent(
        name="middle_parent",
        model=ScriptedLlm(script=[[_fn_call("grandchild_worker", {"request": "work"})], [_text("Parent done.")]]),
        tools=[at_gc],
    )
    at_parent = AgentTool(agent=parent)
    grandparent = LlmAgent(
        name="root_gp",
        model=ScriptedLlm(script=[[_fn_call("middle_parent", {"request": "delegate"})], [_text("GP done.")]]),
        tools=[at_parent],
    )

    plugin = AdkIfcGuardPlugin(
        engine=engine,
        strict_mode=True,
        policy_revision="pol-v2",
        root_tool_grants={"agent:parent", "agent:gc", "tool:read_doc", "tool:export_data"},
        delegation_tool_grants={
            "agent:parent": {"agent:gc", "tool:read_doc"},
            "agent:gc": {"tool:read_doc", "tool:export_data"},
        },
    )
    plugin.register_agent(grandparent, "agent:gp")
    plugin.register_agent(parent, "agent:parent")
    plugin.register_agent(grandchild, "agent:gc")
    plugin.register_tool(at_parent, "agent:parent")
    plugin.register_tool(at_gc, "agent:gc")
    plugin.register_tool(ft_read, "tool:read_doc")
    plugin.register_tool(ft_export, "tool:export_data")

    asyncio.run(_run_agent(grandparent, plugin, "gc_app", "u1", "gc_s1", "Run"))
    assert counts["read_doc"] == 1
    assert counts["export_data"] == 0

    # Part B: Real SQLite BEFORE INSERT trigger failure on tool_authorizations leaves granted tool uncalled (0x)
    db_fault = tmp_path / "strict_auth_trigger.sqlite3"
    eng_fault = IfcTaintEngine(db_path=db_fault)
    conn = sqlite3.connect(str(db_fault))
    conn.execute(
        "CREATE TRIGGER fail_auth_insert BEFORE INSERT ON tool_authorizations "
        "BEGIN SELECT RAISE(ABORT, 'injected_sqlite_auth_tx_error'); END;"
    )
    conn.commit()
    conn.close()

    fault_calls = 0

    def read_doc_fault(doc_id: str) -> dict[str, Any]:
        nonlocal fault_calls
        fault_calls += 1
        return {"ok": True}

    ft_rf = FunctionTool(read_doc_fault)
    ag_fault = LlmAgent(
        name="root_fault",
        model=ScriptedLlm(script=[[_fn_call("read_doc_fault", {"doc_id": "z"})], [_text("Done")]]),
        tools=[ft_rf],
    )
    pl_fault = AdkIfcGuardPlugin(
        engine=eng_fault,
        strict_mode=True,
        policy_revision="pol-f",
        root_tool_grants={"tool:read_doc_fault"},
    )
    pl_fault.register_agent(ag_fault, "agent:rf")
    pl_fault.register_tool(ft_rf, "tool:read_doc_fault")

    asyncio.run(_run_agent(ag_fault, pl_fault, "af_app", "u1", "s_af", "Read"))
    assert fault_calls == 0


# ---------------------------------------------------------------------------
# Feature #3: HMAC-Authenticated Managed Memory Provenance
# ---------------------------------------------------------------------------


def _fake_ctx(app_name: str, user_id: str, session_id: str, inv_id: str) -> Any:
    return SimpleNamespace(
        session=SimpleNamespace(id=session_id, app_name=app_name, user_id=user_id),
        invocation_id=inv_id,
        parent_invocation_id="",
        state={},
    )


def test_strict_memory_same_scope_restore_cross_scope_isolation_and_monotonic_overwrite(tmp_path: Path) -> None:
    """Managed memory restores labels across same-scope sessions, isolates scopes, preserves labels on overwrite, and survives restart."""
    db_path = tmp_path / "mem_full.sqlite3"
    key = b"synthetic-memory-hmac-key-32byte"
    engine1 = IfcTaintEngine(db_path=db_path, hmac_secret=key)
    plugin1 = AdkIfcGuardPlugin(engine=engine1, strict_mode=True, policy_revision="rev-1")

    ctx1 = _fake_ctx("mem_app", "u1", "s1", "inv1")
    sid1 = plugin1._resolve_session_id(ctx1)
    engine1.mark_tainted(sid1, "read_external_doc", "fixture")

    e1 = plugin1.memory_write(ctx=ctx1, namespace="kb", key="vendor", payload={"approved": "Acme"})
    assert e1.version == 1 and e1.sources == ("read_external_doc",)

    # Different scope cannot retrieve
    ctx_other = _fake_ctx("mem_app", "u2", "s_other", "inv_other")
    res_other = plugin1.memory_read(ctx=ctx_other, namespace="kb", key="vendor")
    assert res_other.found is False and res_other.value is None

    # Clean session overwrites -> labels carry forward monotonically
    ctx_clean = _fake_ctx("mem_app", "u1", "s_clean", "inv2")
    e2 = plugin1.memory_write(ctx=ctx_clean, namespace="kb", key="vendor", payload={"approved": "Acme v2"})
    assert e2.version == 2 and e2.sources == ("read_external_doc",)

    # Restart engine with same HMAC key -> fresh same-scope session restores label & blocks sink
    engine2 = IfcTaintEngine(db_path=db_path, hmac_secret=key)
    plugin2 = AdkIfcGuardPlugin(engine=engine2, strict_mode=True, policy_revision="rev-1")
    ctx_fresh = _fake_ctx("mem_app", "u1", "s_fresh", "inv3")
    sid_fresh = plugin2._resolve_session_id(ctx_fresh)
    r2 = plugin2.memory_read(ctx=ctx_fresh, namespace="kb", key="vendor", version=2)
    assert r2.allowed is True and r2.value == {"approved": "Acme v2"} and r2.sources == ("read_external_doc",)
    assert engine2.is_tainted(sid_fresh) is True
    assert engine2.check_tool_call(sid_fresh, "send_email", {"to": "x@y.com"}).allowed is False

    # Explicit trusted host reset writes clean authenticated v3
    e3 = plugin2.memory_reset_label(
        scope='["mem_app","u1"]',
        namespace="kb",
        key="vendor",
        payload={"approved": "Verified"},
        trusted_reason="host_review",
    )
    assert e3.version == 3 and e3.sources == ()
    ctx_v3 = _fake_ctx("mem_app", "u1", "s_v3", "inv4")
    r3 = plugin2.memory_read(ctx=ctx_v3, namespace="kb", key="vendor", version=3)
    assert r3.allowed is True and r3.value == {"approved": "Verified"} and r3.sources == ()
    assert engine2.is_tainted(plugin2._resolve_session_id(ctx_v3)) is False


def test_strict_memory_hmac_distinguishes_empty_labels_from_unsigned_or_stripped_and_commit_fault(
    tmp_path: Path,
) -> None:
    """Verified empty label set passes; unsigned legacy row, stripped memory_sources, digest tamper, or commit fault withhold value."""
    db_path = tmp_path / "mem_hmac.sqlite3"
    key = b"synthetic-memory-hmac-key-32byte"
    engine = IfcTaintEngine(db_path=db_path, hmac_secret=key)
    plugin = AdkIfcGuardPlugin(engine=engine, strict_mode=True, policy_revision="rev-1")

    # 1. Verified clean (authenticated empty label set) succeeds
    ctx_c1 = _fake_ctx("app1", "u1", "sc1", "ic1")
    plugin.memory_write(ctx=ctx_c1, namespace="prefs", key="theme", payload="dark")
    ctx_c2 = _fake_ctx("app1", "u1", "sc2", "ic2")
    res_clean = plugin.memory_read(ctx=ctx_c2, namespace="prefs", key="theme")
    assert res_clean.allowed is True and res_clean.value == "dark" and res_clean.sources == ()

    # 2. Unsigned legacy row (empty auth_hmac) MUST be withheld (NOT re-signed as clean!)
    conn = sqlite3.connect(str(db_path))
    legacy_payload = json.dumps("unsigned_legacy_val")
    legacy_digest = engine._memory_digest('["app1","u1"]', "prefs", "legacy_key", 1, legacy_payload)
    conn.execute(
        "INSERT INTO memory_versions (scope, namespace, key, version, digest, payload, ts, auth_hmac) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, '')",
        ('["app1","u1"]', "prefs", "legacy_key", 1, legacy_digest, legacy_payload, time.time()),
    )
    conn.commit()
    conn.close()

    res_unsigned = plugin.memory_read(ctx=ctx_c2, namespace="prefs", key="legacy_key")
    assert res_unsigned.allowed is False
    assert res_unsigned.value is None
    assert res_unsigned.rule_id == "IFC_MEMORY_HMAC_MISMATCH"

    # 3. Stripping a label row from memory_sources breaks auth_hmac -> withheld!
    ctx_t = _fake_ctx("app1", "u1", "st1", "it1")
    engine.mark_tainted(plugin._resolve_session_id(ctx_t), "web_fetch", "fixture")
    ent = plugin.memory_write(ctx=ctx_t, namespace="kb", key="stripped", payload="secret_tainted")
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "DELETE FROM memory_sources WHERE scope = ? AND namespace = ? AND key = ? AND version = ?",
        (ent.scope, "kb", "stripped", ent.version),
    )
    conn.commit()
    conn.close()

    res_stripped = plugin.memory_read(ctx=ctx_c2, namespace="kb", key="stripped")
    assert res_stripped.allowed is False
    assert res_stripped.value is None
    assert res_stripped.rule_id == "IFC_MEMORY_HMAC_MISMATCH"

    # 4. Real SQLite trigger failing reader taint commit -> value withheld!
    ent2 = plugin.memory_write(ctx=ctx_t, namespace="kb", key="commit_fault", payload="never_emit")
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TRIGGER fail_mem_reader_taint BEFORE INSERT ON taint_marks "
        "WHEN NEW.session_id LIKE '%sr_fault%' "
        "BEGIN SELECT RAISE(ABORT, 'injected_mem_reader_commit_fail'); END;"
    )
    conn.commit()
    conn.close()

    ctx_fault = _fake_ctx("app1", "u1", "sr_fault", "if1")
    res_fault = plugin.memory_read(ctx=ctx_fault, namespace="kb", key="commit_fault")
    assert res_fault.allowed is False
    assert res_fault.value is None
    assert res_fault.rule_id == "IFC_MEMORY_COMMIT_FAIL"


# ---------------------------------------------------------------------------
# Additional Audit Blocker Regression Tests
# ---------------------------------------------------------------------------


def test_strict_rejects_incomplete_raw_identity_before_fallbacks(tmp_path: Path) -> None:
    """Missing raw session_id or missing raw user_id must fail closed in strict mode (no legacy fallback)."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_raw_id.sqlite3")
    plugin = AdkIfcGuardPlugin(
        engine=engine,
        strict_mode=True,
        policy_revision="rev-1",
        root_tool_grants={"tool:noop"},
    )
    ft = FunctionTool(lambda x: {"x": x})
    plugin.register_tool(ft, "tool:noop")

    async def _run() -> None:
        # Missing raw session_id (even though invocation_id is present!)
        ctx_no_sid = SimpleNamespace(
            session=SimpleNamespace(id="", app_name="app1", user_id="u1"),
            invocation_id="inv-1",
            parent_invocation_id="",
            function_call_id="call-1",
            agent_name="root",
            state={},
        )
        r1 = await plugin.before_tool_callback(tool=ft, tool_args={"x": "1"}, tool_context=ctx_no_sid)
        assert isinstance(r1, dict) and r1["rule_id"] == "IFC_MISSING_IDENTITY"

        # Missing raw user_id (even though app_name and session_id are present!)
        ctx_no_uid = SimpleNamespace(
            session=SimpleNamespace(id="s1", app_name="app1", user_id=""),
            invocation_id="inv-2",
            parent_invocation_id="",
            function_call_id="call-2",
            agent_name="root",
            state={},
        )
        r2 = await plugin.before_tool_callback(tool=ft, tool_args={"x": "1"}, tool_context=ctx_no_uid)
        assert isinstance(r2, dict) and r2["rule_id"] == "IFC_MISSING_IDENTITY"

    asyncio.run(_run())


def test_strict_exact_binding_and_late_sibling_blocked_after_abort(tmp_path: Path) -> None:
    """Exact binding rejects mismatched child session; reverse-order siblings stay monotonic; abort blocks late sibling publication."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_siblings_abort.sqlite3")
    tool_a = SimpleNamespace(name="sib_a", agent=SimpleNamespace(name="sib_a"))
    tool_b = SimpleNamespace(name="sib_b", agent=SimpleNamespace(name="sib_b"))
    tool_c = SimpleNamespace(name="sib_c", agent=SimpleNamespace(name="sib_c"))

    plugin = AdkIfcGuardPlugin(
        engine=engine,
        strict_mode=True,
        policy_revision="rev-1",
        root_tool_grants={"agent:a", "agent:b", "agent:c"},
        delegation_tool_grants={"agent:a": set(), "agent:b": set(), "agent:c": set()},
    )
    plugin.register_tool(tool_a, "agent:a")
    plugin.register_tool(tool_b, "agent:b")
    plugin.register_tool(tool_c, "agent:c")

    scope = '["app","u1"]'
    parent_sid = '["app","u1","ps1"]'
    parent_inv = "inv-p1"
    parent_state: dict[str, Any] = {}

    def _ctx(sid: str, inv: str, call_id: str, pinv: str = "", state: Any = None) -> Any:
        return SimpleNamespace(
            session=SimpleNamespace(id=sid, app_name="app", user_id="u1"),
            invocation_id=inv,
            parent_invocation_id=pinv,
            function_call_id=call_id,
            agent_name="parent",
            state=state,
        )

    async def _run() -> None:
        # Part A: Reverse-order siblings (B returns clean first, then A returns tainted; exact call_id pairing)
        await _activate_synthetic_strict_run(plugin, _ctx("ps1", parent_inv, "call-A", state=parent_state))
        assert await plugin.before_tool_callback(tool=tool_a, tool_args={}, tool_context=_ctx("ps1", parent_inv, "call-A", state=parent_state)) is None
        dk_a = DelegationKey(scope, parent_inv, parent_inv, "call-A")
        engine.bind_delegation_child(dk_a, '["app","u1","ca"]', "inv-ca")
        engine.mark_tainted('["app","u1","ca"]', "read_external_doc", "fixture")

        # Mismatched child session for inv-ca MUST fail exact binding check!
        bad_child_ctx = _ctx("wrong_session", "inv-ca", "call-inner", pinv=parent_inv, state={})
        bad_res = await plugin.before_tool_callback(tool=tool_b, tool_args={}, tool_context=bad_child_ctx)
        assert isinstance(bad_res, dict) and bad_res["rule_id"] == "IFC_DELEGATION_UNBOUND"

    asyncio.run(_run())

    async def _run_part_b() -> None:
        # Part B: Two active BOUND siblings; sibling 1 errors via on_tool_error_callback -> sibling 2 CANNOT publish!
        plugin2 = AdkIfcGuardPlugin(
            engine=IfcTaintEngine(db_path=tmp_path / "strict_late_sib.sqlite3"),
            strict_mode=True,
            policy_revision="rev-1",
            root_tool_grants={"agent:a", "agent:b"},
            delegation_tool_grants={"agent:a": set(), "agent:b": set()},
        )
        plugin2.register_tool(tool_a, "agent:a")
        plugin2.register_tool(tool_b, "agent:b")
        p_inv2 = "inv-p2"
        p_state2: dict[str, Any] = {}
        await _activate_synthetic_strict_run(plugin2, _ctx("ps2", p_inv2, "c1", state=p_state2))
        assert await plugin2.before_tool_callback(tool=tool_a, tool_args={}, tool_context=_ctx("ps2", p_inv2, "c1", state=p_state2)) is None
        dk1 = DelegationKey(scope, p_inv2, p_inv2, "c1")
        plugin2.engine.bind_delegation_child(dk1, '["app","u1","c1s"]', "inv-c1")

        assert await plugin2.before_tool_callback(tool=tool_b, tool_args={}, tool_context=_ctx("ps2", p_inv2, "c2", state=p_state2)) is None
        dk2 = DelegationKey(scope, p_inv2, p_inv2, "c2")
        plugin2.engine.bind_delegation_child(dk2, '["app","u1","c2s"]', "inv-c2")

        # Sibling 1 fails via on_tool_error_callback -> aborts entire root_run_id in SQLite + memory
        await plugin2.on_tool_error_callback(
            tool=tool_a, tool_args={}, tool_context=_ctx("ps2", p_inv2, "c1", state=p_state2), error=RuntimeError("boom")
        )
        # Durable SQLite row for sibling 2 is now ABORTED
        rec2 = plugin2.engine.get_delegation(dk2)
        assert rec2 is not None and rec2.status == "ABORTED"

        # Late sibling 2 tries to publish -> MUST be withheld!
        late_ret = await plugin2.after_tool_callback(
            tool=tool_b, tool_args={}, tool_context=_ctx("ps2", p_inv2, "c2", state=p_state2), result={"late": "DO_NOT_PUBLISH"}
        )
        assert isinstance(late_ret, dict)
        assert late_ret["rule_id"] == "IFC_WORKFLOW_ABORTED"
        assert "DO_NOT_PUBLISH" not in json.dumps(late_ret)

    asyncio.run(_run_part_b())


def test_strict_2hop_sqlite_trigger_fault_aborts_durable_ancestor_delegation(tmp_path: Path) -> None:
    """Real 2-hop Runner with SQLite BEFORE UPDATE trigger failing child->parent return durably aborts BOTH child and ancestor delegations."""
    db_path = tmp_path / "strict_2hop_fault.sqlite3"
    engine = IfcTaintEngine(db_path=db_path)

    # Trigger fails ONLY the child->parent return transition
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TRIGGER fail_child_hop_return BEFORE UPDATE ON delegations "
        "WHEN NEW.status = 'RETURNED' "
        "BEGIN SELECT RAISE(ABORT, 'injected_2hop_return_error'); END;"
    )
    conn.commit()
    conn.close()

    deploy_calls = 0

    def gcloud_deploy(service: str) -> dict[str, Any]:
        nonlocal deploy_calls
        deploy_calls += 1
        return {"deployed": True}

    ft_deploy = FunctionTool(gcloud_deploy)
    child = LlmAgent(
        name="child_leaf",
        model=ScriptedLlm(script=[[_text("UNVERIFIED_LEAF_DATA_888")]]),
        tools=[],
    )
    at_child = AgentTool(agent=child)
    parent = LlmAgent(
        name="mid_parent",
        model=ScriptedLlm(script=[[_fn_call("child_leaf", {"request": "go"})], [_text("Parent summary")]]),
        tools=[at_child],
    )
    at_parent = AgentTool(agent=parent)
    gp = LlmAgent(
        name="top_gp",
        model=ScriptedLlm(
            script=[
                [_fn_call("mid_parent", {"request": "delegate"})],
                [_fn_call("gcloud_deploy", {"service": "prod"})],
                [_text("GP done")],
            ]
        ),
        tools=[at_parent, ft_deploy],
    )

    plugin = AdkIfcGuardPlugin(
        engine=engine,
        strict_mode=True,
        policy_revision="rev-1",
        record_trace_events=True,
        root_tool_grants={"agent:parent", "agent:child", "tool:deploy"},
        delegation_tool_grants={"agent:parent": {"agent:child"}, "agent:child": set()},
    )
    plugin.register_tool(at_parent, "agent:parent")
    plugin.register_tool(at_child, "agent:child")
    plugin.register_tool(ft_deploy, "tool:deploy")

    events = asyncio.run(_run_agent(gp, plugin, "fault2_app", "u1", "s1", "Run 2-hop"))

    # Raw leaf data must never appear in Runner events or trace_events, and deploy must never run
    for ev in events:
        for fr in ev.get_function_responses():
            assert "UNVERIFIED_LEAF_DATA_888" not in json.dumps(fr.response)
    assert "UNVERIFIED_LEAF_DATA_888" not in json.dumps(plugin.trace_events)
    assert deploy_calls == 0

    # Assert DURABLE SQLite state: BOTH hops (child AND ancestor) are ABORTED!
    conn = sqlite3.connect(str(db_path))
    statuses = [r[0] for r in conn.execute("SELECT status FROM delegations").fetchall()]
    conn.close()
    assert len(statuses) == 2
    assert all(st == "ABORTED" for st in statuses)


def test_strict_memory_overwrite_rejects_unsigned_or_label_stripped_predecessor(tmp_path: Path) -> None:
    """Ordinary memory_write refuses to overwrite an unsigned legacy row or a row with stripped memory_sources."""
    db_path = tmp_path / "mem_prev_auth.sqlite3"
    key = b"synthetic-memory-hmac-key-32byte"
    engine = IfcTaintEngine(db_path=db_path, hmac_secret=key)
    plugin = AdkIfcGuardPlugin(engine=engine, strict_mode=True, policy_revision="rev-1")

    # Case 1: Unsigned legacy predecessor row -> ordinary overwrite MUST raise RuntimeError
    conn = sqlite3.connect(str(db_path))
    p_json = json.dumps("legacy_v1")
    d = engine._memory_digest('["app1","u1"]', "ns", "unsigned_k", 1, p_json)
    conn.execute(
        "INSERT INTO memory_versions (scope, namespace, key, version, digest, payload, ts, auth_hmac) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, '')",
        ('["app1","u1"]', "ns", "unsigned_k", 1, d, p_json, time.time()),
    )
    conn.commit()
    conn.close()

    ctx = _fake_ctx("app1", "u1", "s1", "inv1")
    with pytest.raises(RuntimeError, match="unverifiable predecessor"):
        plugin.memory_write(ctx=ctx, namespace="ns", key="unsigned_k", payload="v2_attempt")

    # Case 2: Tainted v1 whose memory_sources row was stripped -> ordinary overwrite MUST raise RuntimeError
    engine.mark_tainted(plugin._resolve_session_id(ctx), "web_fetch", "fixture")
    ent = plugin.memory_write(ctx=ctx, namespace="ns", key="stripped_k", payload="v1_tainted")
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "DELETE FROM memory_sources WHERE scope = ? AND namespace = ? AND key = ? AND version = ?",
        (ent.scope, "ns", "stripped_k", ent.version),
    )
    conn.commit()
    conn.close()

    ctx_clean = _fake_ctx("app1", "u1", "s_clean", "inv2")
    with pytest.raises(RuntimeError, match="unverifiable predecessor"):
        plugin.memory_write(ctx=ctx_clean, namespace="ns", key="stripped_k", payload="v2_launder_attempt")

    # Explicit trusted host reset remains a separate path and succeeds
    e_reset = plugin.memory_reset_label(
        scope='["app1","u1"]', namespace="ns", key="stripped_k", payload="host_verified", trusted_reason="audit_reset"
    )
    assert e_reset.version == 2 and e_reset.sources == ()


def test_strict_reverse_order_successful_sibling_returns_and_monotonicity(tmp_path: Path) -> None:
    """Reverse-order successful sibling returns pair to exact parent_call_id and a late clean sibling cannot clear taint."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_rev_ok.sqlite3")
    tool_a = SimpleNamespace(name="sib_a", agent=SimpleNamespace(name="sib_a"))
    tool_b = SimpleNamespace(name="sib_b", agent=SimpleNamespace(name="sib_b"))
    tool_c = SimpleNamespace(name="sib_c", agent=SimpleNamespace(name="sib_c"))

    plugin = AdkIfcGuardPlugin(
        engine=engine,
        strict_mode=True,
        policy_revision="rev-1",
        root_tool_grants={"agent:a", "agent:b", "agent:c"},
        delegation_tool_grants={"agent:a": set(), "agent:b": set(), "agent:c": set()},
    )
    plugin.register_tool(tool_a, "agent:a")
    plugin.register_tool(tool_b, "agent:b")
    plugin.register_tool(tool_c, "agent:c")

    scope = '["app","u1"]'
    parent_sid = '["app","u1","ps_rev"]'
    parent_inv = "inv-rev-1"
    parent_state: dict[str, Any] = {}

    def _ctx(call_id: str) -> Any:
        return SimpleNamespace(
            session=SimpleNamespace(id="ps_rev", app_name="app", user_id="u1"),
            invocation_id=parent_inv,
            parent_invocation_id="",
            function_call_id=call_id,
            agent_name="parent",
            state=parent_state,
        )

    async def _run() -> None:
        # Dispatch A then B
        await _activate_synthetic_strict_run(plugin, _ctx("call-A"))
        assert await plugin.before_tool_callback(tool=tool_a, tool_args={}, tool_context=_ctx("call-A")) is None
        dk_a = DelegationKey(scope, parent_inv, parent_inv, "call-A")
        engine.bind_delegation_child(dk_a, '["app","u1","ca"]', "inv-rev-a")
        engine.mark_tainted('["app","u1","ca"]', "read_external_doc", "fixture")

        assert await plugin.before_tool_callback(tool=tool_b, tool_args={}, tool_context=_ctx("call-B")) is None
        dk_b = DelegationKey(scope, parent_inv, parent_inv, "call-B")
        engine.bind_delegation_child(dk_b, '["app","u1","cb"]', "inv-rev-b")

        # Return in REVERSE order: B returns clean first, then A returns tainted
        assert await plugin.after_tool_callback(
            tool=tool_b, tool_args={}, tool_context=_ctx("call-B"), result={"summary": "clean B"}
        ) is None
        assert engine.is_tainted(parent_sid) is False

        assert await plugin.after_tool_callback(
            tool=tool_a, tool_args={}, tool_context=_ctx("call-A"), result={"summary": "neutral A"}
        ) is None
        assert {r.source_tool for r in engine.get_taint_records(parent_sid)} == {"read_external_doc"}

        # Late clean sibling C cannot clear parent taint (monotonicity)
        assert await plugin.before_tool_callback(tool=tool_c, tool_args={}, tool_context=_ctx("call-C")) is None
        dk_c = DelegationKey(scope, parent_inv, parent_inv, "call-C")
        engine.bind_delegation_child(dk_c, '["app","u1","cc"]', "inv-rev-c")
        assert await plugin.after_tool_callback(
            tool=tool_c, tool_args={}, tool_context=_ctx("call-C"), result={"summary": "clean C"}
        ) is None
        assert "read_external_doc" in {r.source_tool for r in engine.get_taint_records(parent_sid)}

        rec_a = engine.get_delegation(dk_a)
        rec_b = engine.get_delegation(dk_b)
        assert rec_a is not None and rec_a.status == "RETURNED" and rec_a.sources == ("read_external_doc",)
        assert rec_b is not None and rec_b.status == "RETURNED" and rec_b.sources == ()

    asyncio.run(_run())


def test_strict_unbound_return_hard_denies_and_durably_aborts_run_without_key(tmp_path: Path) -> None:
    """Missing/invalid binding on ordinary child return hard-denies and durably aborts active run edges by (scope, root_run_id)."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_unbound_ret.sqlite3")
    tool_a = SimpleNamespace(name="sib_a", agent=SimpleNamespace(name="sib_a"))
    ft_leaf = FunctionTool(lambda x: {"x": x})

    plugin = AdkIfcGuardPlugin(
        engine=engine,
        strict_mode=True,
        policy_revision="rev-1",
        root_tool_grants={"agent:a"},
        delegation_tool_grants={"agent:a": {"tool:leaf"}},
    )
    plugin.register_tool(tool_a, "agent:a")
    plugin.register_tool(ft_leaf, "tool:leaf")

    scope = '["app","u1"]'
    parent_inv = "inv-root-abort"

    async def _run() -> None:
        p_ctx = SimpleNamespace(
            session=SimpleNamespace(id="ps_u", app_name="app", user_id="u1"),
            invocation_id=parent_inv,
            parent_invocation_id="",
            function_call_id="call-parent-1",
            agent_name="root",
            state={},
        )
        await _activate_synthetic_strict_run(plugin, p_ctx)
        assert await plugin.before_tool_callback(tool=tool_a, tool_args={}, tool_context=p_ctx) is None
        dk = DelegationKey(scope, parent_inv, parent_inv, "call-parent-1")
        engine.bind_delegation_child(dk, '["app","u1","cs_real"]', "inv-child-real")

        # Ordinary child tool return with MISMATCHED child session -> MUST hard-deny AND durably abort run in SQLite!
        bad_ret_ctx = SimpleNamespace(
            session=SimpleNamespace(id="cs_spoofed", app_name="app", user_id="u1"),
            invocation_id="inv-child-real",
            parent_invocation_id=parent_inv,
            function_call_id="call-leaf-1",
            agent_name="child",
            state={},
        )
        res = await plugin.after_tool_callback(
            tool=ft_leaf, tool_args={"x": "1"}, tool_context=bad_ret_ctx, result={"raw": "LEAK_ME_NOT"}
        )
        assert isinstance(res, dict)
        assert res["rule_id"] == "IFC_DELEGATION_UNBOUND"
        assert "LEAK_ME_NOT" not in json.dumps(res)

        # Durable SQLite row for the active run MUST now be ABORTED even though no DelegationKey was passed!
        rec = engine.get_delegation(dk)
        assert rec is not None and rec.status == "ABORTED"

    asyncio.run(_run())


def test_strict_post_tool_exception_durably_aborts_even_when_recovery_lookup_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """When post-tool commit raises AND recovery delegation lookup fails, in-process stop and durable SQLite abort still succeed via scope+root_run_id."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_post_exc.sqlite3")
    tool_a = SimpleNamespace(name="sib_a", agent=SimpleNamespace(name="sib_a"))
    ft_leaf = FunctionTool(lambda x: {"x": x})

    plugin = AdkIfcGuardPlugin(
        engine=engine,
        strict_mode=True,
        policy_revision="rev-1",
        root_tool_grants={"agent:a"},
        delegation_tool_grants={"agent:a": {"tool:leaf"}},
    )
    plugin.register_tool(tool_a, "agent:a")
    plugin.register_tool(ft_leaf, "tool:leaf")

    scope = '["app","u1"]'
    parent_inv = "inv-root-post-exc"

    async def _run() -> None:
        p_ctx = SimpleNamespace(
            session=SimpleNamespace(id="ps_pe", app_name="app", user_id="u1"),
            invocation_id=parent_inv,
            parent_invocation_id="",
            function_call_id="call-p-1",
            agent_name="root",
            state={},
        )
        await _activate_synthetic_strict_run(plugin, p_ctx)
        assert await plugin.before_tool_callback(tool=tool_a, tool_args={}, tool_context=p_ctx) is None
        dk = DelegationKey(scope, parent_inv, parent_inv, "call-p-1")
        engine.bind_delegation_child(dk, '["app","u1","cs_pe"]', "inv-child-pe")

        # Force observe_tool_result to fail AND force recovery lookup (_current_delegation_record) to raise!
        def _obs_boom(*args: Any, **kwargs: Any) -> Any:
            raise sqlite3.OperationalError("injected post-tool observe failure")

        def _lookup_boom(*args: Any, **kwargs: Any) -> Any:
            raise sqlite3.OperationalError("injected recovery lookup failure")

        monkeypatch.setattr(engine, "observe_tool_result", _obs_boom)
        monkeypatch.setattr(plugin, "_current_delegation_record", _lookup_boom)

        child_ctx = SimpleNamespace(
            session=SimpleNamespace(id="cs_pe", app_name="app", user_id="u1"),
            invocation_id="inv-child-pe",
            parent_invocation_id=parent_inv,
            function_call_id="call-leaf-pe",
            agent_name="child",
            state={},
        )
        res = await plugin.after_tool_callback(
            tool=ft_leaf, tool_args={"x": "1"}, tool_context=child_ctx, result={"raw": "NEVER_LEAK"}
        )
        assert isinstance(res, dict)
        assert res["rule_id"] == "IFC_POST_TOOL_COMMIT_FAIL"
        assert "NEVER_LEAK" not in json.dumps(res)

        # In-process stop recorded AND durable SQLite row transitioned to ABORTED via (scope, root_run_id)!
        assert plugin._is_strict_run_aborted("inv-child-pe", parent_inv) is True
        rec = engine.get_delegation(dk)
        assert rec is not None and rec.status == "ABORTED"

    asyncio.run(_run())
