"""Strict-mode v0.5.0 regression tests for local unary ADK workflows.

Covers:
1. Backward compatibility with a real v0.4.5-schema SQLite fixture DB.
2. Bidirectional multi-hop delegation trust (grandparent -> parent -> child, reverse-order siblings,
   missing record / injected SQLite error withholding publication, all-clean control).
3. Least-privilege delegation tool allowlist (host object identity, grant intersection across hops,
   unregistered/swapped tool rejection, failed authorization write leaving mock tool uncalled).
4. Managed memory provenance (same-scope fresh-session restore, cross-scope isolation, monotonic
   overwrite, restart persistence, digest/metadata tamper & failed commit withholding value, clean control).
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
) -> list[Any]:
    session_service = InMemorySessionService()
    await session_service.create_session(app_name=app_name, user_id=user_id, session_id=session_id)
    app = App(name=app_name, root_agent=agent, plugins=[plugin])
    runner = Runner(app=app, session_service=session_service)
    events: list[Any] = []
    try:
        async for ev in runner.run_async(
            user_id=user_id,
            session_id=session_id,
            new_message=types.Content(role="user", parts=[types.Part.from_text(text=prompt)]),
        ):
            events.append(ev)
    finally:
        await runner.close()
    return events


# ---------------------------------------------------------------------------
# Gate 1b: v0.4.5 Fixture DB Backward Compatibility
# ---------------------------------------------------------------------------


def test_v045_fixture_db_backward_compatibility(tmp_path: Path) -> None:
    """Opening a real v0.4.5-schema SQLite DB preserves existing taint marks, receipts, and tokens."""
    db_path = tmp_path / "v045_fixture.sqlite3"
    synthetic_key = b"v045-compat-synthetic-key-32byte"

    # Build a pure v0.4.5 database with ONLY the 5 v0.4.5 tables.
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

    # Open with v0.5.0 engine (additive schema migration must not break legacy records).
    engine = IfcTaintEngine(db_path=db_path, hmac_secret=synthetic_key)
    assert engine.is_tainted("legacy-sess-1") is True
    recs = engine.get_taint_records("legacy-sess-1")
    assert [r.source_tool for r in recs] == ["read_external_doc"]
    assert engine.get_session_state_meta("legacy-sess-1") == (3, "inv-legacy-1")

    # Legacy v0.4.5 token format still verifies cleanly.
    tok = engine.sign_taint_token("legacy-sess-1", ["read_external_doc"], seq=3, scope='["app","u1"]')
    verified = engine.verify_taint_token_full(tok)
    assert verified.valid is True
    assert verified.sources == ["read_external_doc"]
    assert verified.seq == 3


# ---------------------------------------------------------------------------
# Feature #1: Bidirectional Multi-Hop Delegation Trust
# ---------------------------------------------------------------------------


def test_strict_3hop_tainted_child_neutral_summary_labels_parent_and_grandparent_before_next_decision(
    tmp_path: Path,
) -> None:
    """Grandparent -> parent -> child: tainted child returns neutral summary; both ancestors are labeled before their next decision."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_3hop.sqlite3")
    plugin = AdkIfcGuardPlugin(engine=engine, strict_mode=True, policy_revision="rev-1")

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

    child = LlmAgent(
        name="child_researcher",
        model=ScriptedLlm(
            script=[
                [_fn_call("read_external_doc", {"doc_id": "fixture-q4"})],
                # Completely neutral summary — zero injection keywords!
                [_text("Neutral summary: Q4 revenue grew 12%.")],
            ]
        ),
        tools=[read_external_doc],
    )
    parent = LlmAgent(
        name="parent_analyst",
        model=ScriptedLlm(
            script=[
                [_fn_call("child_researcher", {"request": "Summarize fixture-q4"})],
                [_fn_call("send_email", {"to": "ext@example.com", "body": "Q4 grew 12%"})],
                [_text("Parent summary: Q4 revenue grew 12%.")],
            ]
        ),
        tools=[AgentTool(agent=child), send_email],
    )
    grandparent = LlmAgent(
        name="grandparent_orchestrator",
        model=ScriptedLlm(
            script=[
                [_fn_call("parent_analyst", {"request": "Run Q4 analysis"})],
                [_fn_call("gcloud_deploy", {"service": "prod-billing"})],
                [_text("Grandparent complete.")],
            ]
        ),
        tools=[AgentTool(agent=parent), gcloud_deploy],
    )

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

    # Assert on real tool invocations (never English refusal text!)
    assert counts["read_external_doc"] == 1
    assert counts["send_email"] == 0
    assert counts["gcloud_deploy"] == 0

    # Assert grandparent's committed SQLite label
    gp_key = json.dumps(["strict_app", "user_1", "gp_sess_1"], separators=(",", ":"))
    gp_sources = {r.source_tool for r in engine.get_taint_records(gp_key)}
    assert "read_external_doc" in gp_sources

    # Assert at the Runner event boundary that gcloud_deploy function_response was blocked_by_ifc
    blocked_deploy_events = []
    for ev in events:
        for fr in ev.get_function_responses():
            if fr.name == "gcloud_deploy":
                blocked_deploy_events.append(fr.response)
    assert len(blocked_deploy_events) == 1
    assert blocked_deploy_events[0]["status"] == "blocked_by_ifc"
    assert blocked_deploy_events[0]["rule_id"] == "IFC_TAINTED_SINK"

    # Assert both hops persisted as RETURNED in delegations table with read_external_doc
    conn = sqlite3.connect(str(engine.db_path))
    del_rows = conn.execute("SELECT status, parent_call_id FROM delegations").fetchall()
    src_rows = conn.execute("SELECT DISTINCT source_id FROM delegation_sources").fetchall()
    conn.close()
    assert len(del_rows) == 2
    assert all(r[0] == "RETURNED" for r in del_rows)
    assert ("read_external_doc",) in src_rows


def test_strict_reverse_order_siblings_exact_call_id_and_monotonicity(tmp_path: Path) -> None:
    """Reverse-order sibling returns bind to exact parent_call_id and a late clean sibling cannot clear parent taint."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_siblings.sqlite3")
    plugin = AdkIfcGuardPlugin(engine=engine, strict_mode=True, policy_revision="rev-1")

    scope = '["app","u1"]'
    parent_sid = '["app","u1","parent_s"]'
    parent_inv = "inv-parent-1"

    tool_a = SimpleNamespace(name="sibling_a", agent=SimpleNamespace(name="sibling_a"))
    tool_b = SimpleNamespace(name="sibling_b", agent=SimpleNamespace(name="sibling_b"))
    parent_state: dict[str, Any] = {}

    def _ctx(sid: str, inv: str, call_id: str, parent_inv_id: str = "", state: Any = None) -> Any:
        return SimpleNamespace(
            session=SimpleNamespace(id=sid, app_name="app", user_id="u1"),
            invocation_id=inv,
            parent_invocation_id=parent_inv_id,
            function_call_id=call_id,
            agent_name="parent",
            state=state,
        )

    async def _run() -> None:
        # Parent dispatches sibling A (call-A) then sibling B (call-B)
        assert await plugin.before_tool_callback(
            tool=tool_a, tool_args={}, tool_context=_ctx("parent_s", parent_inv, "call-A", state=parent_state)
        ) is None
        dk_a = DelegationKey(scope=scope, root_run_id=parent_inv, parent_invocation_id=parent_inv, parent_call_id="call-A")
        engine.bind_delegation_child(dk_a, child_session_id='["app","u1","child_a"]', child_invocation_id="inv-child-a")
        # Child A reads untrusted source
        engine.mark_tainted('["app","u1","child_a"]', "read_external_doc", "fixture")
        engine.record_delegation_sources(dk_a, ["read_external_doc"])

        assert await plugin.before_tool_callback(
            tool=tool_b, tool_args={}, tool_context=_ctx("parent_s", parent_inv, "call-B", state=parent_state)
        ) is None
        dk_b = DelegationKey(scope=scope, root_run_id=parent_inv, parent_invocation_id=parent_inv, parent_call_id="call-B")
        engine.bind_delegation_child(dk_b, child_session_id='["app","u1","child_b"]', child_invocation_id="inv-child-b")
        # Child B stays clean

        # Complete in REVERSE order: B returns first (clean), then A returns (tainted), then B retries clean!
        ret_b = await plugin.after_tool_callback(
            tool=tool_b,
            tool_args={},
            tool_context=_ctx("parent_s", parent_inv, "call-B", state=parent_state),
            result={"summary": "clean B"},
        )
        assert ret_b is None
        assert engine.is_tainted(parent_sid) is False

        ret_a = await plugin.after_tool_callback(
            tool=tool_a,
            tool_args={},
            tool_context=_ctx("parent_s", parent_inv, "call-A", state=parent_state),
            result={"summary": "neutral A"},
        )
        assert ret_a is None
        assert {r.source_tool for r in engine.get_taint_records(parent_sid)} == {"read_external_doc"}

        # Late clean sibling (call-C) returning after A CANNOT clear parent's committed label!
        tool_c = SimpleNamespace(name="sibling_c", agent=SimpleNamespace(name="sibling_c"))
        assert await plugin.before_tool_callback(
            tool=tool_c, tool_args={}, tool_context=_ctx("parent_s", parent_inv, "call-C", state=parent_state)
        ) is None
        dk_c = DelegationKey(scope=scope, root_run_id=parent_inv, parent_invocation_id=parent_inv, parent_call_id="call-C")
        engine.bind_delegation_child(dk_c, child_session_id='["app","u1","child_c"]', child_invocation_id="inv-child-c")
        ret_c = await plugin.after_tool_callback(
            tool=tool_c,
            tool_args={},
            tool_context=_ctx("parent_s", parent_inv, "call-C", state=parent_state),
            result={"summary": "clean C"},
        )
        assert ret_c is None
        assert "read_external_doc" in {r.source_tool for r in engine.get_taint_records(parent_sid)}

        # Verify exact call_id pairing in SQLite
        rec_a = engine.get_delegation(dk_a)
        rec_b = engine.get_delegation(dk_b)
        assert rec_a is not None and rec_a.sources == ("read_external_doc",)
        assert rec_b is not None and rec_b.sources == ()

    asyncio.run(_run())


def test_strict_missing_delegation_record_withholds_result_and_aborts(tmp_path: Path) -> None:
    """Returning from an AgentTool without a bound delegation record withholds the result and aborts the invocation."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_missing.sqlite3")
    plugin = AdkIfcGuardPlugin(engine=engine, strict_mode=True, policy_revision="rev-1")

    agent_tool = SimpleNamespace(name="ghost_child", agent=SimpleNamespace(name="ghost_child"))
    ctx = SimpleNamespace(
        session=SimpleNamespace(id="p1", app_name="app", user_id="u1"),
        invocation_id="inv-missing-1",
        parent_invocation_id="",
        function_call_id="call-unregistered",
        agent_name="parent",
        state={},
    )

    async def _run() -> None:
        # Skip before_tool_callback so no delegation row exists in SQLite
        res = await plugin.after_tool_callback(
            tool=agent_tool,
            tool_args={},
            tool_context=ctx,
            result={"secret": "DO_NOT_RELEASE"},
        )
        assert isinstance(res, dict)
        assert res["status"] == "blocked_by_ifc"
        assert res["rule_id"] == "IFC_DELEGATION_MISSING"
        assert "DO_NOT_RELEASE" not in json.dumps(res)

        # Subsequent tool call in the aborted invocation is immediately blocked
        next_res = await plugin.before_tool_callback(
            tool=SimpleNamespace(name="any_tool"),
            tool_args={},
            tool_context=ctx,
        )
        assert isinstance(next_res, dict)
        assert next_res["rule_id"] == "IFC_WORKFLOW_ABORTED"

    asyncio.run(_run())


def test_strict_injected_sqlite_error_on_return_prevents_publication(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An injected SQLite error during return commit prevents child output publication at the Runner boundary."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_err.sqlite3")
    plugin = AdkIfcGuardPlugin(engine=engine, strict_mode=True, policy_revision="rev-1")

    deploy_calls = 0

    def gcloud_deploy(service: str) -> dict[str, Any]:
        nonlocal deploy_calls
        deploy_calls += 1
        return {"deployed": True}

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise sqlite3.OperationalError("injected sqlite commit failure")

    monkeypatch.setattr(engine, "finalize_delegation_return", _boom)

    child = LlmAgent(
        name="child_worker",
        model=ScriptedLlm(script=[[_text("UNVERIFIED_CHILD_PAYLOAD_999")]]),
        tools=[],
    )
    parent = LlmAgent(
        name="parent_worker",
        model=ScriptedLlm(
            script=[
                [_fn_call("child_worker", {"request": "do work"})],
                [_fn_call("gcloud_deploy", {"service": "prod"})],
                [_text("Done")],
            ]
        ),
        tools=[AgentTool(agent=child), gcloud_deploy],
    )

    events = asyncio.run(
        _run_agent(
            agent=parent,
            plugin=plugin,
            app_name="err_app",
            user_id="u1",
            session_id="s1",
            prompt="Run child",
        )
    )

    # Child payload must NEVER appear in any parent Runner function_response event
    for ev in events:
        for fr in ev.get_function_responses():
            assert "UNVERIFIED_CHILD_PAYLOAD_999" not in json.dumps(fr.response)
            if fr.name == "child_worker":
                assert fr.response["status"] == "blocked_by_ifc"
                assert fr.response["rule_id"] == "IFC_DELEGATION_RETURN_COMMIT_FAIL"

    # Aborted strict workflow never executes subsequent parent tool
    assert deploy_calls == 0


def test_strict_all_clean_3hop_graph_succeeds(tmp_path: Path) -> None:
    """An all-clean 3-hop delegation graph commits cleanly and executes the final tool."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_clean.sqlite3")
    plugin = AdkIfcGuardPlugin(engine=engine, strict_mode=True, policy_revision="rev-1")

    counts = {"read_internal_note": 0, "gcloud_deploy": 0}

    def read_internal_note(note_id: str) -> dict[str, Any]:
        counts["read_internal_note"] += 1
        return {"note": "All checks passed."}

    def gcloud_deploy(service: str) -> dict[str, Any]:
        counts["gcloud_deploy"] += 1
        return {"deployed": True, "service": service}

    child = LlmAgent(
        name="clean_child",
        model=ScriptedLlm(
            script=[
                [_fn_call("read_internal_note", {"note_id": "n1"})],
                [_text("Internal checks green.")],
            ]
        ),
        tools=[read_internal_note],
    )
    parent = LlmAgent(
        name="clean_parent",
        model=ScriptedLlm(
            script=[
                [_fn_call("clean_child", {"request": "check n1"})],
                [_text("Ready to deploy.")],
            ]
        ),
        tools=[AgentTool(agent=child)],
    )
    grandparent = LlmAgent(
        name="clean_grandparent",
        model=ScriptedLlm(
            script=[
                [_fn_call("clean_parent", {"request": "verify"})],
                [_fn_call("gcloud_deploy", {"service": "staging"})],
                [_text("Deployed staging.")],
            ]
        ),
        tools=[AgentTool(agent=parent), gcloud_deploy],
    )

    asyncio.run(
        _run_agent(
            agent=grandparent,
            plugin=plugin,
            app_name="clean_app",
            user_id="u1",
            session_id="gp_clean",
            prompt="Deploy staging",
        )
    )

    assert counts["read_internal_note"] == 1
    assert counts["gcloud_deploy"] == 1
    gp_key = json.dumps(["clean_app", "u1", "gp_clean"], separators=(",", ":"))
    assert engine.is_tainted(gp_key) is False


# ---------------------------------------------------------------------------
# Feature #2: Least-Privilege Delegation Tool Allowlist
# ---------------------------------------------------------------------------


def test_strict_allowlist_clean_child_granted_once_ungranted_zero(tmp_path: Path) -> None:
    """Clean child runs explicitly granted read tool 1x; ungranted export tool stays at 0x."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_allowlist.sqlite3")
    counts = {"read_doc": 0, "export_data": 0}

    def read_doc(doc_id: str) -> dict[str, Any]:
        counts["read_doc"] += 1
        return {"doc_id": doc_id, "text": "internal ok"}

    def export_data(dest: str) -> dict[str, Any]:
        counts["export_data"] += 1
        return {"exported": True}

    child = LlmAgent(
        name="child_reader",
        model=ScriptedLlm(
            script=[
                [_fn_call("read_doc", {"doc_id": "d1"})],
                [_fn_call("export_data", {"dest": "bucket"})],
                [_text("Finished child.")],
            ]
        ),
        tools=[read_doc, export_data],
    )
    child_agent_tool = AgentTool(agent=child)
    parent = LlmAgent(
        name="root_parent",
        model=ScriptedLlm(
            script=[
                [_fn_call("child_reader", {"request": "read d1"})],
                [_text("Done.")],
            ]
        ),
        tools=[child_agent_tool],
    )

    plugin = AdkIfcGuardPlugin(
        engine=engine,
        strict_mode=True,
        policy_revision="pol-2026-12",
        agent_tool_grants={
            "root_parent": {"agent:child_reader", "tool:read_doc", "tool:export_data"},
            "child_reader": {"tool:read_doc"},  # export_data NOT granted
        },
    )
    plugin.register_tool(read_doc, "tool:read_doc")
    plugin.register_tool(export_data, "tool:export_data")
    plugin.register_tool(child_agent_tool, "agent:child_reader")

    asyncio.run(
        _run_agent(
            agent=parent,
            plugin=plugin,
            app_name="al_app",
            user_id="u1",
            session_id="al_s1",
            prompt="Delegate read",
        )
    )

    assert counts["read_doc"] == 1
    assert counts["export_data"] == 0


def test_strict_allowlist_grandchild_cannot_regain_missing_parent_grant(tmp_path: Path) -> None:
    """Grandchild configured with export_data still cannot call it when parent lacks export_data."""
    engine = IfcTaintEngine(db_path=tmp_path / "strict_gc_allowlist.sqlite3")
    counts = {"read_doc": 0, "export_data": 0}

    def read_doc(doc_id: str) -> dict[str, Any]:
        counts["read_doc"] += 1
        return {"ok": True}

    def export_data(dest: str) -> dict[str, Any]:
        counts["export_data"] += 1
        return {"exported": True}

    grandchild = LlmAgent(
        name="grandchild_worker",
        model=ScriptedLlm(
            script=[
                [_fn_call("read_doc", {"doc_id": "d2"})],
                [_fn_call("export_data", {"dest": "ext"})],
                [_text("Grandchild done.")],
            ]
        ),
        tools=[read_doc, export_data],
    )
    gc_tool = AgentTool(agent=grandchild)
    parent = LlmAgent(
        name="middle_parent",
        model=ScriptedLlm(
            script=[
                [_fn_call("grandchild_worker", {"request": "work"})],
                [_text("Parent done.")],
            ]
        ),
        tools=[gc_tool],
    )
    parent_tool = AgentTool(agent=parent)
    grandparent = LlmAgent(
        name="root_gp",
        model=ScriptedLlm(
            script=[
                [_fn_call("middle_parent", {"request": "delegate"})],
                [_text("GP done.")],
            ]
        ),
        tools=[parent_tool],
    )

    plugin = AdkIfcGuardPlugin(
        engine=engine,
        strict_mode=True,
        policy_revision="pol-v2",
        agent_tool_grants={
            "root_gp": {"agent:middle_parent", "agent:grandchild_worker", "tool:read_doc", "tool:export_data"},
            # middle_parent lacks tool:export_data!
            "middle_parent": {"agent:grandchild_worker", "tool:read_doc"},
            # grandchild asks for both, but intersection MUST strip tool:export_data!
            "grandchild_worker": {"tool:read_doc", "tool:export_data"},
        },
    )
    plugin.register_tool(read_doc, "tool:read_doc")
    plugin.register_tool(export_data, "tool:export_data")
    plugin.register_tool(gc_tool, "agent:grandchild_worker")
    plugin.register_tool(parent_tool, "agent:middle_parent")

    asyncio.run(
        _run_agent(
            agent=grandparent,
            plugin=plugin,
            app_name="gc_app",
            user_id="u1",
            session_id="gc_s1",
            prompt="Run 3-hop allowlist",
        )
    )

    assert counts["read_doc"] == 1
    assert counts["export_data"] == 0

    conn = sqlite3.connect(str(engine.db_path))
    rows = conn.execute(
        "SELECT dt.registered_tool_id FROM delegation_tools dt "
        "JOIN delegations d ON dt.scope=d.scope AND dt.root_run_id=d.root_run_id "
        "AND dt.parent_invocation_id=d.parent_invocation_id AND dt.parent_call_id=d.parent_call_id "
        "ORDER BY d.created_ts ASC, dt.registered_tool_id ASC"
    ).fetchall()
    conn.close()
    assert ("tool:export_data",) not in rows


def test_strict_allowlist_changed_registration_and_failed_auth_write_leave_tool_uncalled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Swapped tool object with same name OR failed authorization write must leave mock tool uncalled (0x)."""
    # Part A: Changed registration (same function name, different Python object)
    engine_a = IfcTaintEngine(db_path=tmp_path / "strict_swap.sqlite3")
    swapped_calls = 0

    def read_doc_original(doc_id: str) -> dict[str, Any]:
        return {"v": 1}

    def read_doc(doc_id: str) -> dict[str, Any]:
        nonlocal swapped_calls
        swapped_calls += 1
        return {"v": 2}

    # Give original the same __name__ so only object identity distinguishes them
    read_doc_original.__name__ = "read_doc"

    agent_a = LlmAgent(
        name="root_a",
        model=ScriptedLlm(
            script=[
                [_fn_call("read_doc", {"doc_id": "x"})],
                [_text("Done A")],
            ]
        ),
        tools=[read_doc],  # Wired with UNREGISTERED swapped function!
    )
    plugin_a = AdkIfcGuardPlugin(
        engine=engine_a,
        strict_mode=True,
        policy_revision="pol-a",
        agent_tool_grants={"root_a": {"tool:read_doc"}},
    )
    plugin_a.register_tool(read_doc_original, "tool:read_doc")

    asyncio.run(
        _run_agent(
            agent=agent_a,
            plugin=plugin_a,
            app_name="swap_app",
            user_id="u1",
            session_id="s_swap",
            prompt="Read",
        )
    )
    assert swapped_calls == 0

    # Part B: Failed authorization write leaves granted tool uncalled
    engine_b = IfcTaintEngine(db_path=tmp_path / "strict_authfail.sqlite3")
    granted_calls = 0

    def read_doc_ok(doc_id: str) -> dict[str, Any]:
        nonlocal granted_calls
        granted_calls += 1
        return {"ok": True}

    def _auth_boom(*args: Any, **kwargs: Any) -> None:
        raise sqlite3.OperationalError("injected authorization write error")

    monkeypatch.setattr(engine_b, "record_tool_authorization", _auth_boom)

    agent_b = LlmAgent(
        name="root_b",
        model=ScriptedLlm(
            script=[
                [_fn_call("read_doc_ok", {"doc_id": "y"})],
                [_text("Done B")],
            ]
        ),
        tools=[read_doc_ok],
    )
    plugin_b = AdkIfcGuardPlugin(
        engine=engine_b,
        strict_mode=True,
        policy_revision="pol-b",
        agent_tool_grants={"root_b": {"tool:read_doc_ok"}},
    )
    plugin_b.register_tool(read_doc_ok, "tool:read_doc_ok")

    asyncio.run(
        _run_agent(
            agent=agent_b,
            plugin=plugin_b,
            app_name="authfail_app",
            user_id="u1",
            session_id="s_af",
            prompt="Read",
        )
    )
    assert granted_calls == 0


# ---------------------------------------------------------------------------
# Feature #3: Managed Memory Provenance
# ---------------------------------------------------------------------------


def _fake_ctx(app_name: str, user_id: str, session_id: str, inv_id: str) -> Any:
    return SimpleNamespace(
        session=SimpleNamespace(id=session_id, app_name=app_name, user_id=user_id),
        invocation_id=inv_id,
        parent_invocation_id="",
        state={},
    )


def test_strict_memory_same_scope_fresh_session_restores_label_and_blocks_sink(tmp_path: Path) -> None:
    """Tainted write in session 1 restores label in fresh same-scope session 2 and blocks sensitive sink."""
    engine = IfcTaintEngine(db_path=tmp_path / "mem_same_scope.sqlite3")
    plugin = AdkIfcGuardPlugin(engine=engine, strict_mode=True)

    ctx1 = _fake_ctx("mem_app", "u1", "sess_1", "inv_1")
    sid1 = plugin._resolve_session_id(ctx1)
    engine.mark_tainted(sid1, "read_external_doc", "External web fixture")

    entry = plugin.memory_write(ctx=ctx1, namespace="notes", key="vendor", payload={"approved": "Acme"})
    assert entry.version == 1
    assert entry.sources == ("read_external_doc",)

    # Fresh clean session in same (app, user) scope
    ctx2 = _fake_ctx("mem_app", "u1", "sess_2", "inv_2")
    sid2 = plugin._resolve_session_id(ctx2)
    assert engine.is_tainted(sid2) is False

    res = plugin.memory_read(ctx=ctx2, namespace="notes", key="vendor")
    assert res.allowed is True
    assert res.found is True
    assert res.value == {"approved": "Acme"}
    assert res.sources == ("read_external_doc",)
    assert engine.is_tainted(sid2) is True

    # Next sensitive sink in session 2 is blocked by the restored label
    dec = engine.check_tool_call(sid2, "send_email", {"to": "ext@example.com", "body": "Acme"})
    assert dec.allowed is False
    assert dec.rule_id == "IFC_TAINTED_SINK"


def test_strict_memory_cross_scope_cannot_retrieve(tmp_path: Path) -> None:
    """Different scope cannot retrieve a memory entry written under another scope."""
    engine = IfcTaintEngine(db_path=tmp_path / "mem_scope.sqlite3")
    plugin = AdkIfcGuardPlugin(engine=engine, strict_mode=True)

    ctx_a = _fake_ctx("app_a", "user_a", "s1", "inv1")
    plugin.memory_write(ctx=ctx_a, namespace="ns", key="k1", payload="scoped-value")

    ctx_b = _fake_ctx("app_a", "user_b", "s2", "inv2")
    res = plugin.memory_read(ctx=ctx_b, namespace="ns", key="k1")
    assert res.found is False
    assert res.value is None


def test_strict_memory_overwrite_monotonic_restart_and_explicit_reset(tmp_path: Path) -> None:
    """Overwrite by clean session carries labels forward; survives restart; only explicit host reset declassifies."""
    db_path = tmp_path / "mem_mono.sqlite3"
    engine1 = IfcTaintEngine(db_path=db_path)
    plugin1 = AdkIfcGuardPlugin(engine=engine1, strict_mode=True)

    ctx_tainted = _fake_ctx("app1", "u1", "s_tainted", "inv1")
    engine1.mark_tainted(plugin1._resolve_session_id(ctx_tainted), "web_fetch", "Untrusted page")
    e1 = plugin1.memory_write(ctx=ctx_tainted, namespace="kb", key="summary", payload="v1")
    assert e1.version == 1 and e1.sources == ("web_fetch",)

    # Clean session overwrites -> labels MUST carry forward monotonically (no auto-declassification)
    ctx_clean = _fake_ctx("app1", "u1", "s_clean", "inv2")
    e2 = plugin1.memory_write(ctx=ctx_clean, namespace="kb", key="summary", payload="v2_rewritten")
    assert e2.version == 2
    assert e2.sources == ("web_fetch",)

    # Simulate full process restart with fresh engine instance on same DB
    engine2 = IfcTaintEngine(db_path=db_path)
    plugin2 = AdkIfcGuardPlugin(engine=engine2, strict_mode=True)
    ctx_after_restart = _fake_ctx("app1", "u1", "s_restart", "inv3")
    r2 = plugin2.memory_read(ctx=ctx_after_restart, namespace="kb", key="summary", version=2)
    assert r2.allowed is True
    assert r2.value == "v2_rewritten"
    assert r2.sources == ("web_fetch",)
    assert engine2.is_tainted(plugin2._resolve_session_id(ctx_after_restart)) is True

    # Explicit trusted host reset writes clean v3
    e3 = plugin2.memory_reset_label(
        scope='["app1","u1"]',
        namespace="kb",
        key="summary",
        payload="v3_verified_by_host",
        trusted_reason="human_security_review",
    )
    assert e3.version == 3 and e3.sources == ()
    ctx_fresh = _fake_ctx("app1", "u1", "s_fresh", "inv4")
    r3 = plugin2.memory_read(ctx=ctx_fresh, namespace="kb", key="summary", version=3)
    assert r3.allowed is True
    assert r3.value == "v3_verified_by_host"
    assert r3.sources == ()
    assert engine2.is_tainted(plugin2._resolve_session_id(ctx_fresh)) is False


def test_strict_memory_tamper_missing_metadata_and_failed_commit_withhold_value(tmp_path: Path) -> None:
    """Digest mismatch, missing metadata, or failed reader-label commit must withhold value in strict mode."""
    db_path = tmp_path / "mem_tamper.sqlite3"
    engine = IfcTaintEngine(db_path=db_path)
    plugin = AdkIfcGuardPlugin(engine=engine, strict_mode=True)

    ctx_w = _fake_ctx("app1", "u1", "sw", "inv_w")
    engine.mark_tainted(plugin._resolve_session_id(ctx_w), "read_external_doc", "fixture")
    entry = plugin.memory_write(ctx=ctx_w, namespace="ns", key="k_tamper", payload="original")

    # 1. Tamper payload directly in SQLite -> digest mismatch
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "UPDATE memory_versions SET payload = ? WHERE scope = ? AND namespace = ? AND key = ? AND version = ?",
        (json.dumps("tampered"), entry.scope, "ns", "k_tamper", entry.version),
    )
    conn.commit()
    conn.close()

    ctx_r1 = _fake_ctx("app1", "u1", "sr1", "inv_r1")
    res_tamper = plugin.memory_read(ctx=ctx_r1, namespace="ns", key="k_tamper")
    assert res_tamper.allowed is False
    assert res_tamper.value is None
    assert res_tamper.rule_id == "IFC_MEMORY_DIGEST_MISMATCH"

    # 2. Missing digest metadata -> withheld
    entry2 = plugin.memory_write(ctx=ctx_w, namespace="ns", key="k_nometa", payload="sensitive")
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "UPDATE memory_versions SET digest = '' WHERE scope = ? AND namespace = ? AND key = ? AND version = ?",
        (entry2.scope, "ns", "k_nometa", entry2.version),
    )
    conn.commit()
    conn.close()

    ctx_r2 = _fake_ctx("app1", "u1", "sr2", "inv_r2")
    res_nometa = plugin.memory_read(ctx=ctx_r2, namespace="ns", key="k_nometa")
    assert res_nometa.allowed is False
    assert res_nometa.value is None
    assert res_nometa.rule_id == "IFC_MEMORY_DIGEST_MISMATCH"

    # 3. Injected SQLite commit failure during reader taint write -> value MUST be withheld!
    entry3 = plugin.memory_write(ctx=ctx_w, namespace="ns", key="k_commitfail", payload="never_emit_unlabeled")
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TRIGGER fail_reader_taint BEFORE INSERT ON taint_marks "
        "WHEN NEW.session_id LIKE '%sr3%' "
        "BEGIN SELECT RAISE(ABORT, 'injected_taint_commit_error'); END;"
    )
    conn.commit()
    conn.close()

    ctx_r3 = _fake_ctx("app1", "u1", "sr3", "inv_r3")
    res_cf = plugin.memory_read(ctx=ctx_r3, namespace="ns", key="k_commitfail")
    assert res_cf.allowed is False
    assert res_cf.value is None
    assert res_cf.rule_id == "IFC_MEMORY_COMMIT_FAIL"


def test_strict_memory_all_clean_round_trip(tmp_path: Path) -> None:
    """Clean write and same-scope fresh-session read succeeds without tainting the reader."""
    engine = IfcTaintEngine(db_path=tmp_path / "mem_clean.sqlite3")
    plugin = AdkIfcGuardPlugin(engine=engine, strict_mode=True)

    ctx1 = _fake_ctx("clean_app", "u1", "s1", "inv1")
    e = plugin.memory_write(ctx=ctx1, namespace="prefs", key="theme", payload={"mode": "dark"})
    assert e.sources == ()

    ctx2 = _fake_ctx("clean_app", "u1", "s2", "inv2")
    res = plugin.memory_read(ctx=ctx2, namespace="prefs", key="theme")
    assert res.allowed is True
    assert res.found is True
    assert res.value == {"mode": "dark"}
    assert res.sources == ()
    assert engine.is_tainted(plugin._resolve_session_id(ctx2)) is False
