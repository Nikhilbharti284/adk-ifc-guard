# adk-ifc-guard

Zero-dependency deterministic Information-Flow Control (IFC) taint-tracking firewall for Google ADK (google/adk-python), A2A sub-agent handoffs, and Google Antigravity CLI (agy).

## Features

- Google ADK BasePlugin adapter (AdkIfcGuardPlugin): propagates HMAC-SHA256 signed taint tokens via tool_context.state["temp:_adk_ifc_taint"] across AgentTool and RemoteA2aAgent handoffs.
- Google Antigravity CLI (agy) hook adapter: PreToolUse and PostToolUse JSON stdin/stdout policy gate with agy_plugin/plugin.json and agy_plugin/hooks.json.
- De-obfuscation scanner: decodes Base64, Hex, URL-encoding, and Unicode TAG characters (U+E0000..U+E007F).
- L1 Self-Tamper Lock: symlink-canonicalized protection on hooks.json, plugin.json, mcp_config.json, .env, and the SQLite WAL taint ledger.

## Run Tests

    PYTHONPATH=src pytest -v

## License

MIT - Copyright (c) 2026 Nikhil Bharti
