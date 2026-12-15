# Design Note: Opt-In Receipt-Backed Action Completion (v1: Completed Root Actions)

**Scope:** Local, non-streaming Google ADK workflows using Python, SQLite WAL, `AdkIfcGuardPlugin(strict_mode=True)`, and `plugin.guard_run()`. Default off (`completion_adapter=None`); legacy callers, tests, and trace fixtures are unchanged.

**v1 Scope Boundary:** Version 1 covers **completed root-invocation actions only** (`invocation_id == root_run_id`, no `parent_invocation_id`/`parent_call_id`). Delegated child action completion receipts are out of scope for v1 and return `UNKNOWN` (`verified=False`).

## 1. Problem

Detecting selected false `"Done"` strings in `after_model_callback` is a useful defense-in-depth guardrail, but model prose is fundamentally untrusted and cannot be an authoritative source of truth for whether an external action actually occurred. A host application needs a structured, authenticated status API—completely separate from model prose—that reports `SUCCEEDED` **only** from a verified completion record bound to the exact root tool call after the run durably completes.

## 2. What counts as `SUCCEEDED`

`HostCompletionAdapter.get_status(...)` reads `action_completions`, `tool_authorizations`, and `strict_runs` from a **single SQLite read snapshot** and returns `SUCCEEDED` (`verified=True`) **only** when all four conditions hold simultaneously:

1. **Tool authorization succeeded:** `tool_authorizations` contains an `allowed=1` grant (and no `allowed=0` denial) for the exact `(scope, root_run_id, invocation_id, call_id, registered_tool_id, policy_revision)`.
2. **Host-registered tool classifier attested success:** A host-registered, tool-specific classifier for `registered_tool_id` inspected the raw tool return object and explicitly returned `ToolConfirmation(outcome="SUCCEEDED", ...)`. Success is **never** inferred from trace presence, callback return alone, a model message (`"Done"`), or a generic result field named `"status"`.
3. **Strict provenance & durable completion commit succeeded:** Post-tool provenance (`observe_tool_result`) committed cleanly, `strict_runs` was `ACTIVE` with the matching `owner_token`, `invocation_id == root_run_id` (root-only in v1), and `_record_action_completion` committed durably with a domain-separated HMAC-SHA256 receipt (`receipt_type = "IFC_ACTION_COMPLETION_V1"`). Issuance enforces these invariants unconditionally inside `BEGIN IMMEDIATE` whenever `status == "SUCCEEDED"` (not via a caller flag), and refuses conflicting overwrites (no `INSERT OR REPLACE`; identical retries are idempotent). No raw customer payloads are stored.
4. **Run durably `COMPLETED` & read-time verification succeeds:** `strict_runs.status == "COMPLETED"` (never exposed as `SUCCEEDED` while still `ACTIVE`), recomputed HMAC matches via `hmac.compare_digest`, and all binding fields match.

## 3. Who can attest success

Only host-registered Python code (`HostCompletionAdapter.register_classifier(registered_tool_id, fn)`). The LLM, tool text/prose, and trace logs cannot mint, forge, or upgrade a completion receipt.

## 4. Exact publication boundary & failure semantics

- A completion receipt is recorded in `after_tool_callback` strictly after `was_guard_denied` is `False`, `_require_strict_run_active(...)` passes, and `observe_tool_result(...)` commits.
- **`SUCCEEDED` becomes visible to the host only after `guard_run()` marks `strict_runs` as `COMPLETED`.** While the run is still `ACTIVE`, `get_status(...)` returns `UNKNOWN` (`verified=False`).
- **Blocked in `before_tool_callback`** → `DENIED` (with `rule_id`), never `SUCCEEDED`.
- **Tool raises exception (`on_tool_error_callback`)** → `_abort_strict_run()` runs **first** (preserving stop-first guarantees), followed by a best-effort `FAILED` receipt (`IFC_TOOL_ERROR`, exception class name only). Note: `FAILED` proves the tool invocation raised an error (or the classifier returned `FAILED`), **not** that an external side effect did not already occur before the error.
- **Classifier missing, classifier returns `UNKNOWN`, or SQLite read/write fails** → `get_status(...)` returns `UNKNOWN` (never uncaught storage exceptions). **Run cancellation/abort** suppresses **success** (`SUCCEEDED` receipts read as `UNKNOWN`), without erasing verified `DENIED` or `FAILED` evidence. Because an external side effect may already have occurred before confirmation was lost or the run was cancelled, the adapter never auto-retries and never claims rollback.
- **Missing, tampered, mismatched, or stale evidence** → `UNKNOWN` (`verified=False`).

## 5. Reused mechanisms

- `IfcTaintEngine._sign()` (HMAC-SHA256, domain-separated via `IFC_ACTION_COMPLETION_V1|...`).
- `strict_runs` (`ACTIVE` / `COMPLETED` / `ABORTED` + `owner_token` checks inside `BEGIN IMMEDIATE`).
- `tool_authorizations` (`allowed=1` / `allowed=0` per call).
- `AdkIfcGuardPlugin.register_tool()` 1-to-1 wrapper bijection (`registered_tool_id`, `policy_revision`).
