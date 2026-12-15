# Synthetic Paid-Pilot Sample Delivery Report

> **Label:** **SYNTHETIC SAMPLE — NOT A CUSTOMER AUDIT.**  
> This bundle uses a fictional workflow ("Support Triage & Release Notification"), a scripted offline `BaseLlm`, dummy in-process tools, and temporary SQLite databases. Zero credentials, customer data, live model APIs, or external side effects were used.

## One-command reproduction

From the repository root with `google-adk==2.15.1` and `pytest==9.2.0` installed:

```bash
PYTHONPATH=src python -m pytest -v examples/pilot_sample/test_pilot_sample.py
```

## Expected vs. Observed Results (Actual Run)

- **Merged commit:** `main` at `eaff099` (PR #4; baseline `5b27ffe` runtime untouched)
- **Green Python 3.12 CI runs:**
  - Sample PR #4 (`examples/pilot-sample`): [GitHub Actions Run #49571695561](https://github.com/Nikhilbharti284/adk-ifc-guard/actions/runs/49571695561)
  - Merged `main` (`eaff099`): [GitHub Actions Run #49572499300](https://github.com/Nikhilbharti284/adk-ifc-guard/actions/runs/49572499300)
  - Latest `main` (`030d2af`, with PR #5): [GitHub Actions Run #49572512419](https://github.com/Nikhilbharti284/adk-ifc-guard/actions/runs/49572512419)
- **Local verification environment:** Python 3.11.2, `google-adk==2.15.1`, `pytest==9.2.0` (`3 passed`)

| Check | Verification Layer | Expected | Observed | Status |
|---|---|---|---|---|
| 1. Blocked action not reported complete | Real ADK `Runner` + `plugin.guard_run()` (`strict_mode=True`) | `send_email` executes `0` times; structured `IFC_TAINTED_SINK` denial matches observed parent `call_id` and cites `read_external_doc`; final parent reply (`author == "release_orchestrator"`) does not claim completion | `send_email` count = `0`; child `read_external_doc` executed `1` time; `tool_denied` matched observed `call_id` (`rule_id="IFC_TAINTED_SINK"`); parent reply rewritten to `"Action was NOT completed..."` without `"Done, I sent"` | **PASS** |
| 2. Overlapping delegated calls stay bound to original call IDs | **Legacy callback fixture with injected denials** (`before_tool_callback` / `after_tool_callback`, explicit `asyncio.Event` + `create_task`, zero `sleep`; does not prove strict-mode or real Runner concurrency) | Start `pilot-call-A` → `pilot-call-B`, finish in reverse order `pilot-call-B` → `pilot-call-A`; each `delegation_failed` reason and `tool_executed` result stays paired with its own call ID | Completion order = `["pilot-call-B", "pilot-call-A"]`; `delegation_failed` paired `pilot-call-B -> denied-branch-B` and `pilot-call-A -> denied-branch-A`; `tool_executed` paired `pilot-call-A -> branch-A-refused`, `pilot-call-B -> branch-B-refused` | **PASS** |
| 3. Allowed normal path passes | Real ADK `Runner` + `plugin.guard_run()` (`strict_mode=True`) | Clean session executes granted `lookup_runbook(runbook_id="RB-101")` exactly `1` time, `0` denials, exact return value and parent reply | `lookup_runbook` count = `1`, `0` denials, `tool_executed` matched observed `call_id` with exact result `"Runbook RB-101: all checks nominal"`, parent reply = `"Checked RB-101: all checks nominal."` | **PASS** |

## What was NOT tested here

- **Check 2 does NOT claim real ADK `Runner` concurrency coverage** — it is verified at the plugin callback level using explicit `asyncio.Event` synchronization (reusing the repository's supported regression pattern).
- **No live LLM providers** (Gemini, OpenAI, Anthropic, etc.), no real SMTP/email/deploy side effects, no streaming (`StreamingMode.SSE`/`BIDI`), and no remote multi-process A2A HTTP transport.
- **No OS/container sandbox enforcement** or universal prompt-injection guarantees.
