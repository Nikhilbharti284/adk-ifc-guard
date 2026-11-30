# adk-ifc-guard

Zero-dependency, deterministic Information-Flow Control (IFC) taint-tracking firewall for Google ADK, A2A sub-agent handoffs, and Google Antigravity CLI (agy).

[

![tests](https://img.shields.io/badge/tests-20%20passed-brightgreen)

](#run-tests)

## The problem

If an agent reads untrusted content (web page, email, MCP tool output) and delegates to a sub-agent, the sub-agent may not know that content was untrusted. It could then run a sensitive tool (deploy, bash, email, payments) on behalf of an attacker's hidden instructions.

## How it works

1. A tool returns untrusted data, so the session becomes **tainted**.
2. The taint is carried to sub-agents in an HMAC-SHA256 signed token.
3. Sensitive tools are **blocked** while the session is tainted.

## Features

- **ADK plugin** (`AdkIfcGuardPlugin`): propagates signed taint tokens via `tool_context.state["temp:_adk_ifc_taint"]` across `AgentTool` and `RemoteA2aAgent` handoffs. Forged, stripped or expired tokens are rejected (fail-closed).
- **Antigravity CLI (agy) adapter**: PreToolUse / PostToolUse JSON stdin/stdout policy gate (`agy_plugin/`).
- **De-obfuscation scanner**: decodes Base64, Hex, URL-encoding and Unicode TAG characters (U+E0000..U+E007F) before policy checks.
- **L1 Self-Tamper Lock**: symlink-canonicalized protection for `hooks.json`, `plugin.json`, `mcp_config.json`, `.env` and the SQLite WAL taint ledger.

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

```bash
PYTHONPATH=src pytest -v
```

20 tests cover: clean vs tainted sessions, forged/expired A2A tokens, symlink escapes, Base64/Hex/Unicode-TAG injection, malformed agy JSON, and a 10-thread SQLite WAL stress test.

## Limitations

- Detection is rule-based, so novel obfuscation may slip through.
- Taint is tracked per session, not per individual piece of data.

## License

MIT - Copyright (c) 2026 Nikhil Bharti
