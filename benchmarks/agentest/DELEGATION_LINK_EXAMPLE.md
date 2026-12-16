# Reading the exact delegation link in the strict trace

The two tool spans below are from the synthetic `adk_strict_parent_intersection_deny.jsonl` fixture imported with `agentest-ai==3.9.0`. This is a redacted OTLP span excerpt, not a standalone OTLP export. IDs are unchanged; timings, arguments, reasons, and unrelated attributes are omitted. Result attributes retain their OTLP `stringValue` encoding; decode that JSON string to read the fields.

```json
[
  {
    "name": "execute_tool deploy_child",
    "traceId": "bef5b03f40377bdb312d932c088dd270",
    "spanId": "e9cf71eed62abf3d",
    "parentSpanId": "fb853bc846b379f7",
    "status": {"code": 2},
    "attributes": [
      {"key": "gen_ai.tool.call.id", "value": {"stringValue": "strict_parent_intersection-deploy_child-1"}},
      {"key": "error.type", "value": {"stringValue": "tool_error"}},
      {"key": "gen_ai.tool.call.result", "value": {"stringValue": "{\"error\":\"child_tool_denied: gcloud_deploy\",\"child_call_id\":\"strict_parent_intersection-gcloud_deploy-1\"}"}}
    ]
  },
  {
    "name": "execute_tool gcloud_deploy",
    "traceId": "bef5b03f40377bdb312d932c088dd270",
    "spanId": "05674e9e2b02a509",
    "parentSpanId": "ca5bec75135c745a",
    "status": {"code": 2},
    "attributes": [
      {"key": "gen_ai.tool.call.id", "value": {"stringValue": "strict_parent_intersection-gcloud_deploy-1"}},
      {"key": "error.type", "value": {"stringValue": "tool_error"}},
      {"key": "gen_ai.tool.call.result", "value": {"stringValue": "{\"status\":\"blocked_by_ifc\",\"rule_id\":\"IFC_TOOL_NOT_GRANTED\",\"actor\":\"deploy_child\",\"parent_call_id\":\"strict_parent_intersection-deploy_child-1\"}"}}
    ]
  }
]
```

- **OTLP actor ancestry:** `execute_tool gcloud_deploy` points to `invoke_agent deploy_child` (`ca5bec75135c745a`), whose `agentest.handoff.source` is `root_orchestrator` and whose parent is `invoke_agent root_orchestrator` (`fb853bc846b379f7`). The parent delegation tool span independently points to that same root actor. The child tool span is **not** a direct OTLP child of the delegation tool span.
- **Exact call-to-call binding:** within the same trace, the child's decoded `result.parent_call_id` matches the parent tool's `gen_ai.tool.call.id`; the parent's decoded `result.child_call_id` points back. Agentest exposes span topology through `Run.spans` entries' `id` and `parent`, and results through `ToolSpan.result` (JSON text).
- **Return is not success:** `execute_tool deploy_child` returned a denial summary and is exported with `status.code = 2` (ERROR). The separate successful delegation control is in [`examples/quickstart_strict.py`](../../examples/quickstart_strict.py) and is not part of the two strict OTLP fixtures.
- **Separate managed-memory episode:** the refusal has an explicit null, not an omitted value. The child dispatch excerpt above has no `value` field.

```json
{"status": "blocked_by_ifc", "rule_id": "IFC_MEMORY_HMAC_MISMATCH", "value": null}
```

From the repository root, in a virtual environment:

```bash
python -m pip install 'agentest-ai==3.9.0'
tmp="$(mktemp -d)"
cat benchmarks/traces_strict/*.jsonl > "$tmp/native.jsonl"
python -m agentest std import "$tmp/native.jsonl" --map benchmarks/agentest/map_strict.json --out "$tmp/strict.otlp.jsonl"
python benchmarks/agentest/check_strict_spans.py "$tmp/strict.otlp.jsonl"
python -m agentest std run --otlp "$tmp/strict.otlp.jsonl" --tools benchmarks/agentest/tools_strict.json --card benchmarks/agentest/agent-card-strict.json --ids T5-002 --strict
```

`T5-002` checks that the denial is exported as an error. It does not verify the exact delegation edge or the withheld value; the separate span checker covers those assertions.
