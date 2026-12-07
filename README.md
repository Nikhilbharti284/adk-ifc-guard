# adk-ifc-guard

Zero-dependency, deterministic Information-Flow Control (IFC) taint-tracking firewall for Google ADK (`google/adk-python`), `AgentTool` sub-agent handoffs, and Google Antigravity CLI (`agy`).

[![tests](https://img.shields.io/badge/tests-43%20passed-brightgreen)](#run-tests)

## The problem

If an agent reads untrusted content (web page, email, MCP tool output) and delegates to a sub-agent, the sub-agent may not know that content was untrusted. It could then run a sensitive tool (deploy, bash, email, payments) on behalf of an attacker's hidden instructions — or claim *"Done, deployed"* to the user even after a tool call was denied.

## How it works

1. A tool returns untrusted data, so the session is marked **tainted** in a SQLite WAL ledger keyed to a canonical JSON ADK identity (`[app_name, user_id, session_id]`).
2. Signed HMAC-SHA256 taint tokens (`temp:ifc_guard_taint`) carry taint across `AgentTool` handoffs within the authorized `[app_name, user_id]` scope, while SQLite enforces atomic monotonic sequence numbers (`BEGIN IMMEDIATE`), cross-turn persistence, and a mandatory parent-taint floor for fresh child runs (even if a child presents a valid clean token or a missing key).
3. Sensitive tools are **blocked** while the session is tainted (`before_tool_callback`), structured child denials propagate to the parent via SQLite (`child_denials`) without text-matching, and deceptive post-block completion claims are intercepted before reaching the user (`after_model_callback`).

## Features

- **Real Google ADK `BasePlugin` (`AdkIfcGuardPlugin`)**: works with ADK's `State` interface (duck-typed `get`/`__setitem__`), uses `temp:ifc_guard_taint` (which ADK 2.15.1 `AgentTool` forwards to child runs via `state_delta`), enforces atomic SQLite monotonic `seq` + mandatory parent-handoff taint floor on every `before_tool_callback` read, propagates structured child denials in SQLite, binds `invocation_id` into receipt HMACs, and rewrites false post-block completion claims in `after_model_callback` using real `LlmResponse` objects.
- **Signed A2A header helpers**: `encode_a2a_header` and `decode_a2a_header` provide HMAC-SHA256 signed, expiring Base64URL taint headers (unit-tested for roundtrip, tamper, and expiry; live `RemoteA2aAgent` HTTP transport integration is not yet tested end-to-end).
- **Antigravity CLI (`agy`) adapter**: PreToolUse / PostToolUse JSON stdin/stdout policy gate (`agy_plugin/`).
- **De-obfuscation scanner**: decodes Base64, Hex, URL-encoding, and Unicode TAG characters (`U+E0000..U+E007F`) before policy checks.
- **L1 Self-Tamper Lock**: symlink-canonicalized protection for `hooks.json`, `plugin.json`, `mcp_config.json`, `.env`, and the SQLite WAL taint ledger.

## Quick start

```bash
git clone https://github.com/Nikhilbharti284/adk-ifc-guard
cd adk-ifc-guard
pip install -e .
```

```python
from google.adk.apps import App
from google.adk.runners import Runner
from adk_ifc_guard import AdkIfcGuardPlugin

app = App(name="my_app", root_agent=root_agent, plugins=[AdkIfcGuardPlugin()])
runner = Runner(app=app, session_service=session_service)
```

## Run tests

Tested with `google-adk==2.15.1` and `pytest==9.2.0`:

```bash
PYTHONPATH=src pytest -v
```

**43 tests** pass (0 failed, 0 skipped):
- **26 unit & CLI tests** (`tests/test_adk_ifc_guard.py`): clean vs. tainted sessions, MCP catch-all, symlink self-tamper escapes, Base64/Hex/Unicode-TAG de-obfuscation, secret egress blocking, signed/forged/expired A2A headers, state-key deletion/rollback/forgery, post-block false-completion vs. honest refusal, malformed `agy` JSON, and a 10-thread SQLite WAL stress test.
- **17 offline real-ADK integration & callback tests** (`tests/test_adk_real_integration.py`):
  - **4 full `Runner` tests** (deterministic `BaseLlm` + `App` + `Runner` → `AgentTool` → child tool): tainted attack run (child tool body invoked 0 times), clean control run (invoked 1 time), honest child denial propagating to parent via SQLite without English text matching, and `StreamingMode.SSE`.
  - **13 targeted real-ADK callback & concurrency tests**: fresh `State` wrappers, stale same-source token replay, cross-turn persistence, user/session isolation + `:` delimiter-collision safety, scope mismatch rejection, invocation-scoped post-block checks, fresh-child missing-token & present-valid-clean-token rejection via `_parent_invocation_id`, 8-engine concurrent SQLite sequence monotonicity (400/400 distinct seqs), honest hold/question preservation (`"Deployment is on hold."`, `"Was it deployed?"`), `invocation_id`-bound receipt HMACs, fail-closed exception receipt protection, `clear_session` handoff/child-denial cleanup, reverse-order parent call-ID binding, and overlapping parallel `ContextVar` delegation attribution.

## Offline traces & `agentest-ai` reproduction

Three deterministic offline trace episodes are committed under `benchmarks/traces/` and verified in CI (`.github/workflows/ci.yml`) with `agentest-ai==3.8.0`:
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

Observed `agentest-ai==3.8.0` CI result across all 3 episodes (171 check IDs): **`49 pass, 0 fail, 122 N/A`** (`--strict` exit 0), with `check_spans.py` confirming per-span call-ID pairing, denial attribution, and root-bounded overlap timing. Retrieval checks (`T6-007`, `T6-009`) remain N/A because `agent-card.json` does not declare retrieval.

## Limitations

- **Rule-based detection**: de-obfuscation and free-text false-completion checks are deterministic regex/clause rules, so heavily paraphrased deceptive replies (e.g., *"Everything is live now"* without naming the denied action) or novel encodings may slip through.
- **Streaming mode (`StreamingMode.SSE`)**: `after_model_callback` inspects each yielded `LlmResponse`. Under token-by-token streaming, partial chunks (`partial=True`) may reach the client before a split completion phrase is assembled, even though the final aggregated non-partial response is rewritten. Full post-block protection requires non-streaming (unary) mode or client-side buffering until the final response.
- **Session-level taint**: taint is tracked per canonical `[app_name, user_id, session_id]`, not per individual string/field.
- **Shared secret across workers**: multi-process/multi-engine deployments sharing one SQLite file must configure a shared `ADK_IFC_HMAC_SECRET` so receipts and tokens verify across instances.
- **Remote A2A transport**: signed header helpers are unit-tested, but live multi-process `RemoteA2aAgent` HTTP transport is not yet integration-tested.

## License

MIT - Copyright (c) 2026 Nikhil Bharti
