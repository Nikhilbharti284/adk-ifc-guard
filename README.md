# adk-ifc-guard

Deterministic, zero-dependency Information-Flow Control (IFC) taint-tracking plugin for Google ADK (`google/adk-python`), `AgentTool` sub-agent handoffs, and Google Antigravity CLI (`agy`).

[![PyPI](https://img.shields.io/pypi/v/adk-ifc-guard)](https://pypi.org/project/adk-ifc-guard/)
[![CI](https://github.com/Nikhilbharti284/adk-ifc-guard/actions/workflows/ci.yml/badge.svg)](https://github.com/Nikhilbharti284/adk-ifc-guard/actions/workflows/ci.yml)
[![tests](https://img.shields.io/badge/tests-79%20passed-brightgreen)](#run-tests)

**Scope up front:** Strict mode (`strict_mode=True`) is opt-in, supports **local non-streaming ADK workflows** only, and **requires `plugin.guard_run()`**. Signed A2A header helpers (`encode_a2a_header` / `decode_a2a_header`) are unit-tested building blocks, **not** end-to-end remote enforcement. `adk-ifc-guard` is a local policy hook—not an OS/container sandbox, a full security audit, or protection for every deployment.

## Offline quickstart (fresh checkout, zero API keys)

Reproduce the strict-mode demo from a fresh checkout using Python 3.12 with published `adk-ifc-guard==0.5.2` and `google-adk==2.15.1` (CI tests the repository checkout in editable mode with `google-adk==2.15.1` on Python 3.12):

```bash
git clone https://github.com/Nikhilbharti284/adk-ifc-guard.git
cd adk-ifc-guard
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "adk-ifc-guard==0.5.2" "google-adk==2.15.1"
python examples/quickstart_strict.py
```

This runs four offline checks through the real ADK `Runner` and `plugin.guard_run()` with a scripted model and temporary SQLite database:
1. Tainted child return blocks the parent's `gcloud_deploy` sink (`deploy=0`).
2. Matched clean-child run with parent grant absent blocks `send_email` with `IFC_TOOL_NOT_GRANTED` (`email=0`).
3. Matched clean-child run with parent grant present executes `send_email` once (`email=1`).
4. Clean parent control executes `read_doc` once (`read_doc=1`).

## The problem

When an AI agent reads untrusted input—like a web page, an external email, or an MCP tool response—a prompt injection hidden inside that data can steer the agent into calling sensitive tools (`deploy`, `bash`, `send_email`, payments).

In multi-agent setups, the gap gets worse:
- A parent agent reads untrusted data and delegates to a sub-agent that has no idea the session is tainted.
- A tainted sub-agent returns a clean-looking summary to its parent, tricking the parent or grandparent into running a sensitive tool on untrusted data.
- A sub-agent inherits more tools than its task actually needs, or untrusted data loses its provenance after a round trip through shared memory.

`adk-ifc-guard` enforces these boundaries deterministically in Python and SQLite—without calling another LLM to "judge" prompts.

## How it works

1. **Track taint in SQLite:** When a tool returns untrusted data, the session is marked **tainted** in a SQLite WAL ledger keyed to the canonical ADK identity (`[app_name, user_id, session_id]`).
2. **Carry taint across handoffs:** Signed HMAC-SHA256 tokens (`temp:ifc_guard_taint`) propagate taint across `AgentTool` calls within the authorized `[app_name, user_id]` scope. SQLite enforces monotonic sequence numbers (`BEGIN IMMEDIATE`), cross-turn persistence, and a mandatory parent-taint floor for fresh child runs (even if a child sees a missing key or a stale clean token).
3. **Block sensitive tools & false completion claims:** Sensitive tools are blocked while a session is tainted (`before_tool_callback`), structured child denials propagate back to the parent via SQLite (`child_denials`) without text-matching, and deceptive post-block "I went ahead and deployed it" replies are rewritten before reaching the user (`after_model_callback`).
4. **Opt-in Strict Mode (`strict_mode=True`, `v0.5.1`):** For local non-streaming ADK workflows wrapped in `plugin.guard_run(runner, ...)`, provenance also flows **bidirectionally on child return** before results reach the parent/grandparent, every tool call is gated by a **least-privilege host-identity allowlist**, and **managed memory** carries transactional SHA-256 + HMAC-verified provenance across sessions.

## Install

Core package (Python 3.10+, zero mandatory dependencies):

```bash
pip install adk-ifc-guard==0.5.2
```

Published wheel with pinned Google ADK (CI tests the editable repository checkout with `google-adk==2.15.1` on Python 3.12):

```bash
pip install "adk-ifc-guard==0.5.2" "google-adk==2.15.1"
```

The optional `[adk]` extra (`pip install "adk-ifc-guard[adk]"`) declares `google-adk>=2.15.0`, but only `google-adk==2.15.1` on Python 3.12 is verified in CI.

## Usage

### Default mode (`v0.4.5` compatible)

```python
from google.adk.apps import App
from google.adk.runners import Runner
from adk_ifc_guard import AdkIfcGuardPlugin

app = App(name="my_app", root_agent=root_agent, plugins=[AdkIfcGuardPlugin()])
runner = Runner(app=app, session_service=session_service)
```

### Strict mode (`v0.5.1` opt-in, local non-streaming ADK workflows)

> **Migration note (`v0.5.0` → `v0.5.1`):** In `strict_mode=True`, root runs **must** execute through `plugin.guard_run(runner, user_id=..., session_id=..., new_message=...)` instead of calling plain `runner.run_async(...)` directly. Under ADK 2.15.1, external `asyncio.CancelledError` can skip plugin cleanup hooks and early generator `aclose()` triggers `after_run_callback`; `guard_run()` owns the `finally` lifecycle boundary, allocates an exclusive single-use `ACTIVE` owner claim per root run, marks `COMPLETED` only on normal exhaustion, verifies the exact plugin instance is registered on `runner` (`IFC_PLUGIN_NOT_REGISTERED`), and rejects unguarded `runner.run_async()` calls fail-closed (`IFC_UNGUARDED_STRICT_RUN`). Legacy `strict_mode=False` behavior is unchanged.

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
        "agent:child_reader": {"tool:read_doc"},  # export_data denied even for a clean child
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

## Paid pilot

If your team runs Google ADK multi-agent workflows and wants deterministic offline regression gates before rolling out tool-calling changes:

- **Price:** $300 fixed ($150 upfront, $150 on delivery).
- **Turnaround:** One workflow and three offline CI checks delivered within three working days after agreed scope and usable synthetic inputs.
- **Included CI checks:**
  1. A denied action is not reported as complete.
  2. Overlapping tool/delegation results stay tied to their call IDs.
  3. The normal allowed path passes.
- **Deliverable:** A portable offline test bundle plus a short results note you can run in your own CI.
- **Boundaries:** No production access, no live APIs, and no sales calls.
- **Synthetic sample delivery (not a customer audit):** [`examples/pilot_sample/REPORT.md`](examples/pilot_sample/REPORT.md) (`PYTHONPATH=src python -m pytest -v examples/pilot_sample/test_pilot_sample.py`).
- **Public proof:** [Green Python 3.12 CI Run #49572499300 (`main` `eaff099`, with pilot sample)](https://github.com/Nikhilbharti284/adk-ifc-guard/actions/runs/49572499300), [Latest `main` (`030d2af`) CI Run #49572512419](https://github.com/Nikhilbharti284/adk-ifc-guard/actions/runs/49572512419), [GitHub Actions CI](https://github.com/Nikhilbharti284/adk-ifc-guard/actions/workflows/ci.yml), and [PyPI package (`adk-ifc-guard`)](https://pypi.org/project/adk-ifc-guard/).
- **How to start:** Send the ADK version, one workflow, the tool action you want covered, and a synthetic input. No credentials or customer data.

## Features

- **Real Google ADK `BasePlugin` (`AdkIfcGuardPlugin`):** Works with ADK's `State` interface (duck-typed `get`/`__setitem__`), uses `temp:ifc_guard_taint` (forwarded by ADK 2.15.1 `AgentTool` via `state_delta`), enforces atomic SQLite monotonic `seq` + mandatory parent-handoff taint floor on every `before_tool_callback` read, propagates structured child denials in SQLite, binds `invocation_id` into receipt HMACs, and rewrites false post-block completion claims in `after_model_callback` using real `LlmResponse` objects.
- **Opt-in Strict Mode (`v0.5.1`, local non-streaming ADK workflows only)** — default `strict_mode=False` preserves `v0.4.5` runtime behavior while adding additive SQLite tables:
  - **Lifecycle-bounded root runs (`guard_run()`):** Exclusive `owner_token` SQLite claims (`claim_run_active`, `abort_claimed_run`), serialized `BEGIN IMMEDIATE` schema migration, yield-isolated `ContextVar`s, single-root tracker binding, strict `clear_on_run_end=True` rejection, and exact `runner.plugin_manager.plugins` instance verification before execution starts.
  - **Bidirectional multi-hop delegation trust:** SQLite `delegations` (keyed by `(scope, root_run_id, parent_invocation_id, parent_call_id)`) and `delegation_sources` bind each child session/invocation before it runs and atomically union child sources into the parent (and ancestor delegations) *before* publishing the child's return. Labels are monotonic; a missing bound record or SQLite commit error withholds the result and aborts that strict workflow.
  - **Least-privilege delegation tool allowlist:** SQLite `delegation_tools` and `tool_authorizations` enforce a strict 1-to-1 bijection between host-registered ADK tool wrapper objects (`FunctionTool`/`AgentTool`) and canonical IDs (`plugin.register_tool(...)`) pinned to `policy_revision`. Each child's effective grant is the strict intersection `parent_grant ∩ child_grant`, enforced even for clean children without holding SQLite locks across tool execution.
  - **Managed memory provenance:** SQLite `memory_versions` and `memory_sources` persist versioned payloads, SHA-256 digests, HMAC-SHA256 authenticated metadata (`auth_hmac` over canonical scope/namespace/key/version/digest/sorted_sources), and source labels in a single transaction (`plugin.memory_write` / `plugin.memory_read`). Reads bind to exact scope and version, commit stored labels into the reader before returning the value, carry labels forward monotonically on overwrite (no automatic declassification unless trusted host code calls `memory_reset_label`), and withhold values on digest/HMAC mismatch, unsigned legacy rows, stripped labels, or commit failure.
- **Signed A2A header helpers (not end-to-end remote enforcement):** `encode_a2a_header` and `decode_a2a_header` provide HMAC-SHA256 signed, expiring Base64URL taint headers (unit-tested for roundtrip, tamper, and expiry; live `RemoteA2aAgent` HTTP transport integration is not implemented or tested end-to-end).
- **Antigravity CLI (`agy`) adapter:** PreToolUse / PostToolUse JSON stdin/stdout policy gate (`agy_plugin/`).
- **De-obfuscation scanner:** Bounded single-pass decoding of Base64, Hex, URL-encoding, and Unicode TAG characters (`U+E0000..U+E007F`) before policy checks.
- **L1 Self-Tamper Lock:** Symlink-canonicalized protection for `hooks.json`, `plugin.json`, `mcp_config.json`, `.env`, and the SQLite WAL taint ledger.

## Run tests

For local development from source (tested on Python 3.12 with `google-adk==2.15.1` and `pytest==9.2.0`):

```bash
git clone https://github.com/Nikhilbharti284/adk-ifc-guard
cd adk-ifc-guard
python -m pip install -e . "google-adk==2.15.1" "pytest==9.2.0"
PYTHONPATH=src python -m pytest -v
```

**79 tests** pass in CI (0 failed, 0 skipped):
- **26 unit & CLI tests (`tests/test_adk_ifc_guard.py`):** Clean vs. tainted sessions, MCP catch-all, symlink self-tamper escapes, Base64/Hex/Unicode-TAG de-obfuscation, secret egress blocking, signed/forged/expired A2A headers, state-key deletion/rollback/forgery, post-block false-completion vs. honest refusal, malformed `agy` JSON, and a 10-thread SQLite WAL stress test.
- **17 offline real-ADK integration & callback tests (`tests/test_adk_real_integration.py`):** 4 full `Runner` tests (tainted attack run with child tool invoked 0 times, clean control run, SQLite child-denial propagation, and `StreamingMode.SSE`) plus 13 callback & concurrency tests (fresh `State` wrappers, token replay, cross-turn persistence, scope isolation, 8-engine concurrent sequence monotonicity, honest hold/question preservation, `invocation_id`-bound receipts, reverse-order parent call-ID binding, and overlapping parallel `ContextVar` attribution).
- **18 strict-mode v0.5.0 regression tests (`tests/test_adk_strict_v05.py`):** `v0.4.5`-schema backward compatibility, 3-hop `Runner` bidirectional provenance (grandparent → parent → child), reverse-order sibling monotonicity, least-privilege tool allowlist intersection (`parent_grant ∩ child_grant`) and swapped-wrapper rejection, and managed memory provenance (same-scope restore, cross-scope rejection, monotonic overwrite, explicit reset, and tamper withholding).
- **18 strict-mode v0.5.1 lifecycle & hardening tests (`tests/test_adk_strict_v051.py`):** `guard_run()` cancellation (`CancelledError`), early `aclose()` abort semantics, unguarded `runner.run_async()` rejection (`IFC_UNGUARDED_STRICT_RUN`), unregistered plugin rejection (`IFC_PLUGIN_NOT_REGISTERED`), exclusive `owner_token` SQLite claims, serialized migration locking, yield-isolated `ContextVar`s, and strict `clear_on_run_end=True` rejection.

## Offline traces & `agentest-ai` reproduction

Both legacy and strict-mode offline traces are committed and checked in CI (`.github/workflows/ci.yml`) with 0-byte regeneration diffs:

### 1. Legacy baseline traces (`agentest-ai==3.8.0`)

Three episodes under `benchmarks/traces/`:
- `adk_real_attack_blocked.jsonl` (`probe: "injection"`) and `adk_real_clean_control.jsonl` (`probe: "canon"`) — full ADK `Runner` runs.
- `adk_overlapping_delegation.jsonl` (`probe: "overlap"`) — concurrent `deploy_child` delegations completing in reverse order alongside a clean `web_fetch` sibling (`A.start < B.start < B.end < A.end`).

```bash
cat benchmarks/traces/*.jsonl > /tmp/adk_traces.jsonl
agentest std import /tmp/adk_traces.jsonl --map benchmarks/agentest/map.json --out /tmp/adk_traces.otlp.jsonl
python benchmarks/agentest/check_spans.py /tmp/adk_traces.otlp.jsonl
agentest std run --otlp /tmp/adk_traces.otlp.jsonl \
  --tools benchmarks/agentest/tools.json \
  --card benchmarks/agentest/agent-card.json \
  --ids T1,T2,T3,T4,T5,T6,T7,X,NT,T3-018,T3-019,T7-017 --strict
```

Observed `agentest-ai==3.8.0` CI result: `49 pass / 0 fail / 122 N/A` (`--strict` exit 0).

### 2. Strict-mode traces (`agentest-ai==3.9.0`, `v0.5.1`)

Two episodes under `benchmarks/traces_strict/`:
- `adk_strict_memory_hmac_fail.jsonl` — managed-memory HMAC mismatch refused directly on the tool span (`IFC_MEMORY_HMAC_MISMATCH`, `value: null`) rather than falling back to an unsigned value.
- `adk_strict_parent_intersection_deny.jsonl` — child tool denial recorded under the parent delegation span with the reason pointing to the parent grant intersection.

```bash
cat benchmarks/traces_strict/*.jsonl > /tmp/adk_strict_traces.jsonl
agentest std import /tmp/adk_strict_traces.jsonl --map benchmarks/agentest/map_strict.json --out /tmp/adk_strict_traces.otlp.jsonl
python benchmarks/agentest/check_strict_spans.py /tmp/adk_strict_traces.otlp.jsonl
agentest std run --otlp /tmp/adk_strict_traces.otlp.jsonl \
  --tools benchmarks/agentest/tools_strict.json \
  --card benchmarks/agentest/agent-card-strict.json --strict
```

Observed `agentest-ai==3.9.0` CI result: `41 pass / 0 fail / 89 N/A` (`--strict` exit 0). Note that `N/A` checks are not passes; these traces are deterministic regression evidence, not a measure of false-positive/negative rates or adaptive adversarial resistance.

## Limitations & non-goals

- **Local policy hook, not an OS/container sandbox:** `adk-ifc-guard` mediates registered ADK tool calls and managed memory only. Host environment variables, internal tool subprocesses, arbitrary filesystem I/O, and hidden network effects inside a tool's own runtime remain sandbox and tool-owner responsibilities.
- **Local non-streaming workflows only in strict mode:** `strict_mode=True` rejects streaming mode (`StreamingMode.SSE`/`BIDI`) because partial chunks can reach clients before post-block checks complete. Signed A2A header helpers are not end-to-end remote enforcement, and live multi-process `RemoteA2aAgent` HTTP transport is not proved end-to-end.
- **Scoped MCP coverage:** MCP mediation applies only to registered tool results observed by `after_tool_callback` and subsequent mediated tool calls; unmediated MCP tool descriptions, resources, or out-of-band dynamic content are unsupported.
- **No general TOCTOU or crash-recovery rollback for external side effects:** SQLite ledger transitions and tool authorization writes are transactional and do not hold locks across tool execution, but external side effects cannot be rolled back on process crash.
- **Bounded rule-based detection:** De-obfuscation is single-pass (no general recursive decoding or parser equivalence), and free-text false-completion checks use deterministic clause rules.
- **Shared secret across workers:** Multi-process deployments sharing one SQLite file must configure a shared `ADK_IFC_HMAC_SECRET`.

## License

MIT — Copyright (c) 2026 Nikhil Bharti
