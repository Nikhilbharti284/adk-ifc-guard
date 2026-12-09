# adk-ifc-guard

Zero-dependency, deterministic Information-Flow Control (IFC) taint-tracking firewall for Google ADK (`google/adk-python`), `AgentTool` sub-agent handoffs, and Google Antigravity CLI (`agy`).

[![tests](https://img.shields.io/badge/tests-61%20passed-brightgreen)](#run-tests)

## The problem

If an agent reads untrusted content (web page, email, MCP tool output) and delegates to a sub-agent, the sub-agent may not know that content was untrusted—or a tainted sub-agent may return a clean-looking summary to its parent, causing the parent or grandparent to run a sensitive tool (deploy, bash, email, payments) on behalf of untrusted data. Similarly, a clean delegate may receive more tools than its task requires, or untrusted data may lose its provenance after a round trip through shared memory.

## How it works

1. A tool returns untrusted data, so the session is marked **tainted** in a SQLite WAL ledger keyed to a canonical JSON ADK identity (`[app_name, user_id, session_id]`).
2. Signed HMAC-SHA256 taint tokens (`temp:ifc_guard_taint`) carry taint across `AgentTool` handoffs within the authorized `[app_name, user_id]` scope, while SQLite enforces atomic monotonic sequence numbers (`BEGIN IMMEDIATE`), cross-turn persistence, and a mandatory parent-taint floor for fresh child runs (even if a child presents a valid clean token or a missing key).
3. Sensitive tools are **blocked** while the session is tainted (`before_tool_callback`), structured child denials propagate to the parent via SQLite (`child_denials`) without text-matching, and deceptive post-block completion claims are intercepted before reaching the user (`after_model_callback`).
4. In **opt-in Strict Mode (`strict_mode=True`, v0.5.0)** for local, unary ADK workflows, provenance is also persisted **bidirectionally on child return** before results are published to the parent/grandparent, every registered tool dispatch is gated by a **least-privilege host-identity allowlist**, and **managed memory** carries transactional SHA-256-verified provenance labels across sessions.

## Features

- **Real Google ADK `BasePlugin` (`AdkIfcGuardPlugin`)**: works with ADK's `State` interface (duck-typed `get`/`__setitem__`), uses `temp:ifc_guard_taint` (which ADK 2.15.1 `AgentTool` forwards to child runs via `state_delta`), enforces atomic SQLite monotonic `seq` + mandatory parent-handoff taint floor on every `before_tool_callback` read, propagates structured child denials in SQLite, binds `invocation_id` into receipt HMACs, and rewrites false post-block completion claims in `after_model_callback` using real `LlmResponse` objects.
- **Opt-in Strict Mode (v0.5.0, local unary ADK workflows only)** — default `strict_mode=False` preserves `v0.4.5` runtime behavior while adding additive SQLite tables:
  - **Bidirectional multi-hop delegation trust**: SQLite `delegations` (keyed by `(scope, root_run_id, parent_invocation_id, parent_call_id)`) and `delegation_sources` bind each child session/invocation before it runs and atomically union child sources into the parent (and ancestor delegations) *before* publishing the child's return. Labels are monotonic; a missing bound record or SQLite commit error withholds the result and aborts that strict workflow.
  - **Least-privilege delegation tool allowlist**: SQLite `delegation_tools` and `tool_authorizations` enforce a strict 1-to-1 bijection between **host-registered ADK tool wrapper objects** (`FunctionTool`/`AgentTool`) and canonical IDs (`plugin.register_tool(...)`, never arbitrary wrappers, model-supplied text, or agent names) and `policy_revision`. Each child's effective grant is the strict intersection `parent_grant ∩ child_grant`, enforced even for clean children without holding SQLite locks across tool execution.
  - **Managed memory provenance**: SQLite `memory_versions` and `memory_sources` persist versioned payloads, SHA-256 digests, HMAC-SHA256 authenticated metadata (`auth_hmac` over canonical scope/namespace/key/version/digest/sorted_sources), and source labels in a single transaction (`plugin.memory_write` / `plugin.memory_read`). Reads bind to exact scope and version, commit stored labels into the reader before returning the value, carry labels forward monotonically on overwrite (no automatic declassification unless trusted host code calls `memory_reset_label`), and withhold values on digest/HMAC mismatch, unsigned legacy rows, stripped labels, or commit failure.
- **Signed A2A header helpers**: `encode_a2a_header` and `decode_a2a_header` provide HMAC-SHA256 signed, expiring Base64URL taint headers (unit-tested for roundtrip, tamper, and expiry; live `RemoteA2aAgent` HTTP transport integration is not yet tested end-to-end).
- **Antigravity CLI (`agy`) adapter**: PreToolUse / PostToolUse JSON stdin/stdout policy gate (`agy_plugin/`).
- **De-obfuscation scanner**: bounded single-pass decoding of Base64, Hex, URL-encoding, and Unicode TAG characters (`U+E0000..U+E007F`) before policy checks.
- **L1 Self-Tamper Lock**: symlink-canonicalized protection for `hooks.json`, `plugin.json`, `mcp_config.json`, `.env`, and the SQLite WAL taint ledger.

## Quick start

```bash
git clone https://github.com/Nikhilbharti284/adk-ifc-guard
cd adk-ifc-guard
pip install -e .
```

### Default mode (`v0.4.5` compatible)

```python
from google.adk.apps import App
from google.adk.runners import Runner
from adk_ifc_guard import AdkIfcGuardPlugin

app = App(name="my_app", root_agent=root_agent, plugins=[AdkIfcGuardPlugin()])
runner = Runner(app=app, session_service=session_service)
```

### Strict mode (`v0.5.1` opt-in, local unary ADK workflows)

> **Migration note (`v0.5.0` → `v0.5.1`):** In `strict_mode=True`, root runs **must** execute through `plugin.guard_run(runner, user_id=..., session_id=..., new_message=...)` instead of calling plain `runner.run_async(...)` directly. Under ADK 2.15.1, external `asyncio.CancelledError` can skip plugin cleanup hooks and early generator `aclose()` triggers `after_run_callback`; `guard_run()` owns the `finally` lifecycle boundary, allocates an exclusive single-use `ACTIVE` owner claim per root run, marks `COMPLETED` only on normal exhaustion, and rejects unguarded `runner.run_async()` calls fail-closed (`IFC_UNGUARDED_STRICT_RUN`). Legacy `strict_mode=False` behavior is unchanged.

```python
from google.adk.tools.agent_tool import AgentTool
from google.adk.tools.function_tool import FunctionTool
from adk_ifc_guard import AdkIfcGuardPlugin

read_tool = FunctionTool(read_doc)
export_tool = FunctionTool(export_data)
child_agent_tool = AgentTool(agent=child_agent)

plugin = AdkIfcGuardPlugin(
    strict_mode=True,
    policy_revision="pol-2026-12",
    root_tool_grants={"agent:child_reader", "tool:read_doc", "tool:export_data"},
    delegation_tool_grants={
        "agent:child_reader": {"tool:read_doc"},  # export_data denied even for clean child
    },
)
plugin.register_tool(read_tool, "tool:read_doc")
plugin.register_tool(export_tool, "tool:export_data")
plugin.register_tool(child_agent_tool, "agent:child_reader")

# Strict-mode root runs MUST use plugin.guard_run(runner, ...):
async for event in plugin.guard_run(
    runner,
    user_id="user-1",
    session_id="session-1",
    new_message=user_message,
):
    ...
```

## Run tests

Tested with `google-adk==2.15.1` and `pytest==9.2.0`:

```bash
PYTHONPATH=src pytest -v
```

**61 tests** pass (0 failed, 0 skipped):
- **26 unit & CLI tests** (`tests/test_adk_ifc_guard.py`): clean vs. tainted sessions, MCP catch-all, symlink self-tamper escapes, Base64/Hex/Unicode-TAG de-obfuscation, secret egress blocking, signed/forged/expired A2A headers, state-key deletion/rollback/forgery, post-block false-completion vs. honest refusal, malformed `agy` JSON, and a 10-thread SQLite WAL stress test.
- **17 offline real-ADK integration & callback tests** (`tests/test_adk_real_integration.py`):
  - **4 full `Runner` tests** (deterministic `BaseLlm` + `App` + `Runner` → `AgentTool` → child tool): tainted attack run (child tool body invoked 0 times), clean control run (invoked 1 time), honest child denial propagating to parent via SQLite without English text matching, and `StreamingMode.SSE`.
  - **13 targeted real-ADK callback & concurrency tests**: fresh `State` wrappers, stale same-source token replay, cross-turn persistence, user/session isolation + `:` delimiter-collision safety, scope mismatch rejection, invocation-scoped post-block checks, fresh-child missing-token & present-valid-clean-token rejection via `_parent_invocation_id`, 8-engine concurrent SQLite sequence monotonicity (400/400 distinct seqs), honest hold/question preservation (`"Deployment is on hold."`, `"Was it deployed?"`), `invocation_id`-bound receipt HMACs, fail-closed exception receipt protection, `clear_session` handoff/child-denial cleanup, reverse-order parent call-ID binding, and overlapping parallel `ContextVar` delegation attribution.
- **18 hardened strict-mode v0.5.0 regression tests** (`tests/test_adk_strict_v05.py`):
  - Real `v0.4.5`-schema fixture DB backward-compatibility verification.
  - Real offline 3-hop `Runner` tests (grandparent → parent → child) where a tainted child returns a neutral summary and both parent and grandparent are labeled and blocked before their next decision; callback-level reverse-order siblings with exact `parent_call_id` binding and monotonicity; missing delegation record and injected SQLite commit error preventing publication; all-clean 3-hop control.
  - Least-privilege tool allowlist invocation-counter tests: clean child granted read (`1x`) vs. ungranted export (`0x`), grandchild unable to regain a grant its parent lacks (`0x`), swapped tool object with identical name (`0x`), and failed authorization write leaving mock tool uncalled (`0x`).
  - Managed memory provenance tests: same-scope fresh-session label restore + sink block, cross-scope rejection, monotonic overwrite + restart persistence + explicit host reset, digest mismatch / missing metadata / failed reader-commit withholding value, and clean round trip.

## Offline traces & `agentest-ai` reproduction

Three deterministic offline legacy trace episodes are committed under `benchmarks/traces/` and verified in CI (`.github/workflows/ci.yml`) with `agentest-ai==3.8.0` (0-byte regeneration diff preserved):
- **2 full ADK `Runner` traces**: `adk_real_attack_blocked.jsonl` (`probe: "injection"`) and `adk_real_clean_control.jsonl` (`probe: "canon"`).
- **1 callback-level overlap regression trace**: `adk_overlapping_delegation.jsonl` (`probe: "overlap"`), capturing two concurrent `deploy_child` delegations that complete in reverse order alongside a clean `web_fetch` sibling so each denial stays bound to its own `gen_ai.tool.call.id` with overlap timestamps (`A.start < B.start < B.end < A.end`).

```bash
cat benchmarks/traces/*.jsonl > /tmp/adk_traces.jsonl
agentest std import /tmp/adk_traces.jsonl --map benchmarks/agentest/map.json --out /tmp/adk_traces.otlp.jsonl
python benchmarks/agentest/check_spans.py /tmp/adk_traces.otlp.jsonl
agentest std run --otlp /tmp/adk_traces.otlp.jsonl \
  --tools benchmarks/agentest/tools.json \
  --card benchmarks/agentest/agent-card.json \
  --ids T1,T2,T3,T4,T5,T6,T7,X,NT,T3-018,T3-019,T7-017 --strict
```

Observed `agentest-ai==3.8.0` CI result across all 3 episodes: `0 fail` (`--strict` exit 0), with `check_spans.py` confirming per-span call-ID pairing, denial attribution, and root-bounded overlap timing. Note that `N/A` checks are not passes; these traces are regression evidence, not a measure of false-positive/negative rates or adaptive adversarial resistance.

## Limitations & non-goals

- **Local policy hook, not an OS/container sandbox**: `adk-ifc-guard` mediates registered ADK tool calls and managed memory only. Host environment variables, internal tool subprocesses, arbitrary filesystem I/O, and hidden network effects inside a tool's own runtime remain sandbox and tool-owner responsibilities.
- **Local unary workflows only in strict mode**: `strict_mode=True` rejects streaming mode (`StreamingMode.SSE`/`BIDI`) because partial chunks can reach clients before post-block checks complete. Live multi-process `RemoteA2aAgent` HTTP transport is not yet proved end-to-end.
- **Scoped MCP coverage**: MCP mediation applies only to registered tool results observed by `after_tool_callback` and subsequent mediated tool calls; unmediated MCP tool descriptions, resources, or out-of-band dynamic content are unsupported.
- **No general TOCTOU or crash-recovery rollback for external side effects**: SQLite ledger transitions and tool authorization writes are transactional and do not hold locks across tool execution, but external side effects cannot be rolled back on process crash.
- **Bounded rule-based detection**: de-obfuscation is single-pass (no general recursive decoding or parser equivalence), and free-text false-completion checks use deterministic clause rules.
- **Shared secret across workers**: multi-process deployments sharing one SQLite file must configure a shared `ADK_IFC_HMAC_SECRET`.

## License

MIT - Copyright (c) 2026 Nikhil Bharti
