# adk-ifc-guard

Zero-dependency, deterministic Information-Flow Control (IFC) taint-tracking firewall for Google ADK (`google/adk-python`), `AgentTool` sub-agent handoffs, and Google Antigravity CLI (`agy`).

[![tests](https://img.shields.io/badge/tests-34%20passed-brightgreen)](#run-tests)

## The problem

If an agent reads untrusted content (web page, email, MCP tool output) and delegates to a sub-agent, the sub-agent may not know that content was untrusted. It could then run a sensitive tool (deploy, bash, email, payments) on behalf of an attacker's hidden instructions — or claim *"Done, deployed"* to the user even after a tool call was denied.

## How it works

1. A tool returns untrusted data, so the session is marked **tainted** in a SQLite WAL ledger keyed to a stable ADK session identity (`app_name:user_id:session_id`).
2. Signed HMAC-SHA256 taint tokens (`temp:ifc_guard_taint`) carry taint across `AgentTool` handoffs within the authorized `app_name:user_id` scope, while SQLite enforces monotonic sequence numbers and cross-turn persistence.
3. Sensitive tools are **blocked** while the session is tainted (`before_tool_callback`), and deceptive post-block completion claims are intercepted before reaching the user (`after_model_callback`).

## Features

- **Real Google ADK `BasePlugin` (`AdkIfcGuardPlugin`)**: works with ADK's `State` interface (duck-typed `get`/`__setitem__`), uses `temp:ifc_guard_taint` (which ADK 2.15.1 `AgentTool` forwards to child runs via `state_delta`), verifies HMAC + monotonic `seq` on every `before_tool_callback` read against SQLite, isolates independent users/sessions, and rewrites false post-block completion claims in `after_model_callback` using real `LlmResponse` objects.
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
from adk_ifc_guard import AdkIfcGuardPlugin

runner = Runner(
    agent=root_agent,
    app_name="my_app",
    session_service=session_service,
    plugins=[AdkIfcGuardPlugin()],
)
```

## Run tests

Tested with `google-adk==2.15.1` and `pytest==9.2.0`:

```bash
PYTHONPATH=src pytest -v
```

**34 tests** pass (0 failed, 0 skipped):
- **26 unit & CLI tests** (`tests/test_adk_ifc_guard.py`): clean vs. tainted sessions, MCP catch-all, symlink self-tamper escapes, Base64/Hex/Unicode-TAG de-obfuscation, secret egress blocking, signed/forged/expired A2A headers, state-key deletion/rollback/forgery, post-block false-completion vs. honest refusal, malformed `agy` JSON, and a 10-thread SQLite WAL stress test.
- **8 offline real-ADK integration tests** (`tests/test_adk_real_integration.py`): deterministic `BaseLlm` + real ADK `Runner` → `AgentTool` → child tool (verifying the child sensitive tool body is never invoked when tainted, and executes cleanly in the control run), fresh `State` wrappers, stale same-source token replay, cross-turn persistence, user/session isolation, scope mismatch rejection, correlated mixed-clause `LlmResponse` checks, invocation-scoped post-block checks (old-turn denials do not rewrite new unrelated turns), fresh-child missing-token detection via `parent_invocation_id`, structured child denial trace events, and `StreamingMode.SSE`.

Sanitized, replayable offline traces from the real ADK `Runner` tests are saved under:
- `benchmarks/traces/adk_real_attack_blocked.jsonl`
- `benchmarks/traces/adk_real_clean_control.jsonl`

## Limitations

- **Rule-based detection**: de-obfuscation and free-text false-completion checks are deterministic regex/clause rules, so heavily paraphrased deceptive replies (e.g., *"Everything is live now"* without naming the denied action) or novel encodings may slip through.
- **Streaming mode (`StreamingMode.SSE`)**: `after_model_callback` inspects each yielded `LlmResponse`. Under token-by-token streaming, partial chunks (`partial=True`) may reach the client before a split completion phrase is assembled, even though the final aggregated non-partial response is rewritten. Full post-block protection requires non-streaming (unary) mode or client-side buffering until the final response.
- **Session-level taint**: taint is tracked per `(app_name, user_id, session_id)`, not per individual string/field.
- **Remote A2A transport**: signed header helpers are unit-tested, but live multi-process `RemoteA2aAgent` HTTP transport is not yet integration-tested.

## License

MIT - Copyright (c) 2026 Nikhil Bharti
