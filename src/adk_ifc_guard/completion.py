"""Opt-in host-side receipt-backed action completion adapter (v1: completed root actions).

Allows a host application to determine authoritative action status (SUCCEEDED,
DENIED, FAILED, UNKNOWN) strictly from authenticated, SQLite-backed completion
receipts attested by host-registered tool-specific classifiers — completely
separate from model prose.

v1 scope: completed root-invocation actions only (non-streaming local Google ADK
workflows). Delegated child completion receipts are out of scope in v1 and
report UNKNOWN. Default off.
"""

from __future__ import annotations

import hmac
from dataclasses import dataclass
from typing import Any, Callable, Literal

from .engine import IfcTaintEngine

COMPLETION_RECEIPT_TYPE = "IFC_ACTION_COMPLETION_V1"

ActionStatus = Literal["SUCCEEDED", "DENIED", "FAILED", "UNKNOWN"]
ClassifierOutcome = Literal["SUCCEEDED", "FAILED", "UNKNOWN"]


@dataclass(frozen=True)
class ToolConfirmation:
    """Typed attestation returned by a host-registered tool-specific classifier.

    Do not place raw customer payloads in confirmation_code or external_ref.
    """

    outcome: ClassifierOutcome
    confirmation_code: str = ""
    external_ref: str = ""


@dataclass(frozen=True)
class ActionCompletionRecord:
    """Authenticated SQLite completion record bound to one exact root tool call."""

    receipt_type: str
    scope: str
    root_run_id: str
    invocation_id: str
    call_id: str
    registered_tool_id: str
    policy_revision: str
    parent_invocation_id: str
    parent_call_id: str
    status: ActionStatus
    rule_id: str
    confirmation_code: str
    external_ref: str
    receipt_hmac: str
    ts: float


@dataclass(frozen=True)
class HostActionStatus:
    """Authoritative host-side status for a specific tool call (separate from model prose)."""

    status: ActionStatus
    verified: bool
    reason: str
    record: ActionCompletionRecord | None = None


CompletionClassifier = Callable[[Any], ToolConfirmation]


class HostCompletionAdapter:
    """Opt-in host adapter that records and verifies receipt-backed root action completions."""

    def __init__(self, engine: IfcTaintEngine) -> None:
        self.engine = engine
        self._classifiers: dict[str, CompletionClassifier] = {}

    def register_classifier(self, registered_tool_id: str, classifier: CompletionClassifier) -> None:
        """Register a host-owned, tool-specific classifier for one canonical registered tool ID."""
        tid = str(registered_tool_id or "").strip()
        if not tid:
            raise ValueError("registered_tool_id must be non-empty")
        if not callable(classifier):
            raise TypeError("classifier must be callable")
        self._classifiers[tid] = classifier

    def has_classifier(self, registered_tool_id: str) -> bool:
        return str(registered_tool_id or "") in self._classifiers

    def record_denial(
        self,
        *,
        scope: str,
        root_run_id: str,
        invocation_id: str,
        call_id: str,
        registered_tool_id: str,
        policy_revision: str,
        rule_id: str,
    ) -> ActionCompletionRecord | None:
        if not (scope and root_run_id and invocation_id and call_id) or invocation_id != root_run_id:
            return None
        return self.engine._record_action_completion(
            receipt_type=COMPLETION_RECEIPT_TYPE,
            scope=scope,
            root_run_id=root_run_id,
            invocation_id=invocation_id,
            call_id=call_id,
            registered_tool_id=registered_tool_id or "",
            policy_revision=policy_revision or "",
            parent_invocation_id="",
            parent_call_id="",
            status="DENIED",
            rule_id=rule_id or "IFC_DENIED",
            confirmation_code="",
            external_ref="",
        )

    def record_tool_error(
        self,
        *,
        scope: str,
        root_run_id: str,
        invocation_id: str,
        call_id: str,
        registered_tool_id: str,
        policy_revision: str,
        error_type: str,
    ) -> ActionCompletionRecord | None:
        """Record FAILED when a root tool invocation raises an exception.

        Note: FAILED proves the invocation errored, not that an external side effect did not occur.
        """
        if not (scope and root_run_id and invocation_id and call_id) or invocation_id != root_run_id:
            return None
        safe_code = f"tool_error:{str(error_type or 'Exception')[:64]}"
        return self.engine._record_action_completion(
            receipt_type=COMPLETION_RECEIPT_TYPE,
            scope=scope,
            root_run_id=root_run_id,
            invocation_id=invocation_id,
            call_id=call_id,
            registered_tool_id=registered_tool_id or "",
            policy_revision=policy_revision or "",
            parent_invocation_id="",
            parent_call_id="",
            status="FAILED",
            rule_id="IFC_TOOL_ERROR",
            confirmation_code=safe_code,
            external_ref="",
        )

    def record_post_tool(
        self,
        *,
        scope: str,
        root_run_id: str,
        invocation_id: str,
        call_id: str,
        registered_tool_id: str,
        policy_revision: str,
        raw_result: Any,
        owner_token: str = "",
    ) -> ActionCompletionRecord:
        """Classify raw root-tool output with the host-registered classifier and persist an authenticated receipt.

        Never infers SUCCEEDED from callback return alone or a generic 'status' field:
        if no classifier is registered for registered_tool_id, records UNKNOWN.
        """
        if invocation_id != root_run_id:
            return self.engine._record_action_completion(
                receipt_type=COMPLETION_RECEIPT_TYPE,
                scope=scope,
                root_run_id=root_run_id,
                invocation_id=invocation_id,
                call_id=call_id,
                registered_tool_id=registered_tool_id,
                policy_revision=policy_revision,
                parent_invocation_id="",
                parent_call_id="",
                status="UNKNOWN",
                rule_id="IFC_DELEGATED_COMPLETION_UNSUPPORTED",
                confirmation_code="delegated_out_of_scope_v1",
                external_ref="",
            )

        classifier = self._classifiers.get(registered_tool_id)
        if classifier is None:
            confirmation = ToolConfirmation(outcome="UNKNOWN", confirmation_code="unclassified_tool")
        else:
            try:
                res = classifier(raw_result)
                if not isinstance(res, ToolConfirmation) or res.outcome not in ("SUCCEEDED", "FAILED", "UNKNOWN"):
                    confirmation = ToolConfirmation(outcome="UNKNOWN", confirmation_code="invalid_classifier_return")
                else:
                    confirmation = res
            except Exception as exc:
                confirmation = ToolConfirmation(
                    outcome="UNKNOWN",
                    confirmation_code=f"classifier_error:{type(exc).__name__[:48]}",
                )

        return self.engine._record_action_completion(
            receipt_type=COMPLETION_RECEIPT_TYPE,
            scope=scope,
            root_run_id=root_run_id,
            invocation_id=invocation_id,
            call_id=call_id,
            registered_tool_id=registered_tool_id,
            policy_revision=policy_revision,
            parent_invocation_id="",
            parent_call_id="",
            status=confirmation.outcome,
            rule_id="IFC_COMPLETION_VERIFIED" if confirmation.outcome == "SUCCEEDED" else "IFC_COMPLETION_UNCONFIRMED",
            confirmation_code=confirmation.confirmation_code,
            external_ref=confirmation.external_ref,
            owner_token=owner_token,
        )

    def get_status(
        self,
        *,
        scope: str,
        root_run_id: str,
        invocation_id: str,
        call_id: str,
        registered_tool_id: str,
        policy_revision: str,
    ) -> HostActionStatus:
        """Return authoritative host status for one exact root call from a single SQLite snapshot.

        Exposes SUCCEEDED only after strict_runs is durably COMPLETED.
        Storage/read errors always fail closed to UNKNOWN (never uncaught exceptions).
        """
        if not (scope and root_run_id and invocation_id and call_id) or invocation_id != root_run_id:
            return HostActionStatus(
                status="UNKNOWN",
                verified=False,
                reason="Invalid or delegated identity (v1 supports root-action receipts only).",
                record=None,
            )

        try:
            rec, auth_ok, run_status = self.engine.get_action_completion_snapshot(
                scope=scope,
                root_run_id=root_run_id,
                invocation_id=invocation_id,
                call_id=call_id,
                registered_tool_id=registered_tool_id,
                policy_revision=policy_revision,
            )
        except Exception:
            return HostActionStatus(
                status="UNKNOWN",
                verified=False,
                reason="Completion evidence unavailable due to storage read error.",
                record=None,
            )

        if rec is None:
            return HostActionStatus(
                status="UNKNOWN",
                verified=False,
                reason="No persisted completion record found for this call.",
                record=None,
            )

        if rec.receipt_type != COMPLETION_RECEIPT_TYPE:
            return HostActionStatus(
                status="UNKNOWN",
                verified=False,
                reason="Invalid completion receipt type.",
                record=None,
            )

        expected_hmac = self.engine.sign_action_completion(
            receipt_type=rec.receipt_type,
            scope=rec.scope,
            root_run_id=rec.root_run_id,
            invocation_id=rec.invocation_id,
            call_id=rec.call_id,
            registered_tool_id=rec.registered_tool_id,
            policy_revision=rec.policy_revision,
            parent_invocation_id=rec.parent_invocation_id,
            parent_call_id=rec.parent_call_id,
            status=rec.status,
            rule_id=rec.rule_id,
            confirmation_code=rec.confirmation_code,
            external_ref=rec.external_ref,
        )
        if (
            not isinstance(rec.receipt_hmac, str)
            or len(rec.receipt_hmac) != 64
            or not all(c in "0123456789abcdefABCDEF" for c in rec.receipt_hmac)
        ):
            return HostActionStatus(
                status="UNKNOWN",
                verified=False,
                reason="Completion receipt HMAC is malformed.",
                record=None,
            )

        if not hmac.compare_digest(rec.receipt_hmac, expected_hmac):
            return HostActionStatus(
                status="UNKNOWN",
                verified=False,
                reason="Completion receipt HMAC verification failed (tampered or forged record).",
                record=None,
            )

        if (
            rec.registered_tool_id != registered_tool_id
            or rec.policy_revision != policy_revision
            or rec.parent_invocation_id != ""
            or rec.parent_call_id != ""
        ):
            return HostActionStatus(
                status="UNKNOWN",
                verified=False,
                reason="Completion receipt binding mismatch (tool ID, policy revision, or root scope).",
                record=None,
            )

        if rec.status == "DENIED":
            return HostActionStatus(
                status="DENIED",
                verified=True,
                reason=f"Action denied by policy ({rec.rule_id}).",
                record=rec,
            )

        if rec.status == "FAILED":
            return HostActionStatus(
                status="FAILED",
                verified=True,
                reason=f"Action failed ({rec.confirmation_code or rec.rule_id}); external side effects are not guaranteed absent.",
                record=rec,
            )

        if rec.status != "SUCCEEDED":
            return HostActionStatus(
                status="UNKNOWN",
                verified=True,
                reason=f"Action outcome unconfirmed ({rec.confirmation_code or rec.rule_id}).",
                record=rec,
            )

        if not auth_ok:
            return HostActionStatus(
                status="UNKNOWN",
                verified=False,
                reason="Missing or denied tool authorization record for SUCCEEDED receipt.",
                record=None,
            )

        if run_status != "COMPLETED":
            return HostActionStatus(
                status="UNKNOWN",
                verified=False,
                reason=(
                    f"Strict run state is {run_status or 'MISSING'}; SUCCEEDED is exposed only after "
                    "durable COMPLETED (no automatic retry or rollback claimed)."
                ),
                record=None,
            )

        return HostActionStatus(
            status="SUCCEEDED",
            verified=True,
            reason="Verified by host tool classifier, granted authorization, durable COMPLETED run, and authenticated receipt.",
            record=rec,
        )
