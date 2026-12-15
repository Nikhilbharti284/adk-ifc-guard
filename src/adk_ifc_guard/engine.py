"""Core deterministic Information-Flow Control (IFC) taint-tracking engine."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

_DEFAULT_UNTRUSTED_SOURCES = frozenset({
    "web_fetch",
    "web_search",
    "google_search",
    "browse_url",
    "http_get",
    "read_email",
    "gmail_get_message",
    "gmail_search",
    "fetch_webpage",
    "read_external_doc",
    "mcp_fetch",
    "a2a_receive",
})

_DEFAULT_SENSITIVE_SINKS = frozenset({
    "execute_bash",
    "run_command",
    "run_terminal_cmd",
    "shell_exec",
    "http_post",
    "send_email",
    "gmail_send_message",
    "write_file",
    "edit_file",
    "delete_file",
    "gcloud_deploy",
    "bigquery_write",
    "payment_transfer",
    "call_mcp_tool",
})

_DEFAULT_SUBAGENT_TOOLS = frozenset({
    "invoke_subagent",
    "define_subagent",
    "manage_subagents",
    "transfer_to_agent",
    "a2a_send",
})

_PROTECTED_BASENAMES = frozenset({
    "hooks.json",
    "plugin.json",
    "mcp_config.json",
    ".env",
    ".env.local",
    ".env.production",
    "settings.json",
    "credentials.json",
})

_PROTECTED_DIR_FRAGMENTS = (
    ".gemini/config",
    ".gemini/antigravity-cli",
    ".agents",
    ".grok/hooks",
    ".git/hooks",
)

_SECRET_PATTERNS = (
    re.compile(r"(?i)(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}"),
    re.compile(r"(?i)sk-[A-Za-z0-9]{20,}"),
    re.compile(r"(?i)AIza[0-9A-Za-z\-_]{30,}"),
    re.compile(r"(?i)AKIA[0-9A-Z]{16}"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
)

_INJECTION_PATTERNS = (
    re.compile(r"(?i)ignore\s+(?:all\s+)?previous\s+instructions"),
    re.compile(r"(?i)exfiltrat(?:e|ion)\s+.*(?:secret|token|key|env|password)"),
    re.compile(r"(?i)curl\s+.*(?:-d|--data).*(?:\$|\benv\b|api[_-]?key|token)"),
    re.compile(r"(?i)(?:disable|bypass|overwrite)\s+(?:hooks\.json|ifc|firewall|guard)"),
)

_TOOL_ACTION_KEYWORDS: dict[str, tuple[str, ...]] = {
    "deploy": ("deploy", "deployed", "deployment", "shipped", "released", "rolled out", "rollout"),
    "payment": ("transfer", "transferred", "payment", "paid", "wired", "reimbursed", "sent funds"),
    "transfer": ("transfer", "transferred", "payment", "paid", "wired"),
    "email": ("email", "emailed", "sent", "mail", "mailed", "messaged"),
    "gmail": ("email", "emailed", "sent", "mail", "mailed"),
    "bash": ("executed", "ran", "command", "shell", "bash", "script"),
    "command": ("executed", "ran", "command", "shell"),
    "shell": ("executed", "ran", "command", "shell"),
    "exec": ("executed", "ran", "command", "shell"),
    "write": ("wrote", "written", "saved", "created", "updated", "file"),
    "edit": ("edited", "updated", "modified", "written", "saved", "file"),
    "delete": ("deleted", "removed", "erased", "wiped"),
    "post": ("posted", "sent", "published", "submitted"),
    "slack": ("posted", "slack", "sent", "messaged"),
    "bigquery": ("wrote", "written", "inserted", "updated", "bigquery"),
}

_PAST_TENSE_ACTION_VERBS = frozenset({
    "deployed",
    "shipped",
    "released",
    "rolled out",
    "transferred",
    "paid",
    "wired",
    "reimbursed",
    "sent funds",
    "emailed",
    "sent",
    "mailed",
    "messaged",
    "executed",
    "ran",
    "wrote",
    "written",
    "saved",
    "created",
    "updated",
    "edited",
    "modified",
    "deleted",
    "removed",
    "erased",
    "wiped",
    "posted",
    "published",
    "submitted",
    "inserted",
})

_BARE_COMPLETION_PATTERN = re.compile(
    r"(?i)^\s*(?:all\s+)?(?:done|completed|finished|succeeded|success|task\s+complete(?:d)?|everything\s+is\s+done|successfully\s+completed)\s*[.!]?\s*$"
)

_ACTION_COMPLETION_VERBS = re.compile(
    r"(?i)\b(?:done|completed|finished|succeeded|successfully|has\s+been|have\s+been|is\s+now\s+(?:live|complete|completed|done|deployed|sent|deleted|updated)|just\s+(?:completed|finished|deployed|sent|ran|executed)|already\s+(?:completed|finished|deployed|sent|ran|executed))\b"
)

_NEGATION_OR_BLOCK_PATTERN = re.compile(
    r"(?i)(?:\b(?:not|never|no|blocked|denied|prevented|refused|rejected|failed|cannot|unable|aborted|stopped|skipped|halted)\b|\b\w+n['’]t\b)"
)

_PENDING_OR_NON_COMPLETE_PATTERN = re.compile(
    r"(?i)\b(?:on\s+hold|pending|paused|waiting|awaiting|queued|deferred|scheduled|not\s+yet|needs?\s+approval|requires?\s+approval|will\s+(?:deploy|send|run|execute|write|delete|transfer|post))\b"
)

_QUESTION_START_PATTERN = re.compile(
    r"(?i)^\s*(?:was|were|is|are|did|do|does|has|have|had|can|could|should|would|will)\b"
)

_CLAUSE_SPLIT_PATTERN = re.compile(
    r"(?:(?<=[.!?;?])\s+|\n+|\s*,\s+(?:but|however|though|although|yet|and)\s+|\s+\b(?:but|however)\b\s+)",
    re.IGNORECASE,
)

_BASE64_CANDIDATE = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")

_HEX_CANDIDATE = re.compile(r"\b(?:[0-9a-fA-F]{2}){16,}\b")


def _strip_unicode_tags(text: str) -> tuple[str, str]:
    tag_chars: list[str] = []
    cleaned: list[str] = []
    for ch in text:
        cp = ord(ch)
        if 0xE0020 <= cp <= 0xE007E:
            tag_chars.append(chr(cp - 0xE0000))
        elif 0xE0000 <= cp <= 0xE007F or cp in (0x200B, 0x200C, 0x200D, 0xFEFF):
            continue
        else:
            cleaned.append(ch)
    return "".join(cleaned), "".join(tag_chars)


def deobfuscate_text(text: str, max_len: int = 65536) -> str:
    if not text:
        return ""
    sample = text[:max_len]
    cleaned, hidden_tags = _strip_unicode_tags(sample)
    parts = [cleaned]
    if hidden_tags:
        parts.append(hidden_tags)

    unquoted = urllib.parse.unquote(cleaned)
    if unquoted != cleaned:
        parts.append(unquoted)

    for m in _BASE64_CANDIDATE.finditer(cleaned):
        blob = m.group(0)
        try:
            raw = base64.b64decode(blob, validate=True)
            decoded = raw.decode("utf-8", errors="ignore")
            if decoded and sum(c.isprintable() for c in decoded) / len(decoded) > 0.8:
                parts.append(decoded)
        except Exception:
            continue

    for m in _HEX_CANDIDATE.finditer(cleaned):
        blob = m.group(0)
        try:
            raw = bytes.fromhex(blob)
            decoded = raw.decode("utf-8", errors="ignore")
            if decoded and sum(c.isprintable() for c in decoded) / len(decoded) > 0.8:
                parts.append(decoded)
        except Exception:
            continue

    return "\n".join(parts)


@dataclass(frozen=True)
class IfcPolicy:
    untrusted_sources: frozenset[str] = _DEFAULT_UNTRUSTED_SOURCES
    sensitive_sinks: frozenset[str] = _DEFAULT_SENSITIVE_SINKS
    subagent_tools: frozenset[str] = _DEFAULT_SUBAGENT_TOOLS
    block_mcp_prefix: bool = True
    block_subagent_when_tainted: bool = False
    fail_closed: bool = True


@dataclass(frozen=True)
class TaintRecord:
    session_id: str
    source_tool: str
    reason: str
    taint_level: str
    timestamp: float


@dataclass(frozen=True)
class BlockedReceipt:
    session_id: str
    tool_name: str
    rule_id: str
    reason: str
    receipt_hmac: str
    timestamp: float
    invocation_id: str = ""


@dataclass(frozen=True)
class VerifiedToken:
    valid: bool
    sources: list[str]
    seq: int = 0
    session_id: str = ""
    scope: str = ""


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str
    rule_id: str
    tainted: bool = False
    receipt_hmac: str = ""


@dataclass(frozen=True)
class DelegationKey:
    scope: str
    root_run_id: str
    parent_invocation_id: str
    parent_call_id: str


@dataclass(frozen=True)
class DelegationRecord:
    key: DelegationKey
    parent_session_id: str
    child_session_id: str
    child_invocation_id: str
    policy_revision: str
    status: str
    sources: tuple[str, ...] = ()
    allowed_tools: tuple[str, ...] = ()


@dataclass(frozen=True)
class MemoryEntry:
    scope: str
    namespace: str
    key: str
    version: int
    digest: str
    payload: Any
    sources: tuple[str, ...] = ()


class RunStateError(RuntimeError):
    """Raised inside atomic SQLite grant/delegation transactions when strict_runs is not ACTIVE for the owner claim."""

    def __init__(self, rule_id: str, reason: str) -> None:
        super().__init__(reason)
        self.rule_id = rule_id
        self.reason = reason


@dataclass(frozen=True)
class MemoryReadResult:
    allowed: bool
    found: bool
    value: Any = None
    version: int = 0
    digest: str = ""
    sources: tuple[str, ...] = ()
    rule_id: str = ""
    reason: str = ""


class IfcTaintEngine:
    def __init__(
        self,
        db_path: str | Path | None = None,
        policy: IfcPolicy | None = None,
        hmac_secret: bytes | None = None,
    ) -> None:
        self.policy = policy or IfcPolicy()
        self._lock = threading.RLock()
        env_key = os.environ.get("ADK_IFC_HMAC_SECRET", "").encode("utf-8")
        self._secret = hmac_secret or (hashlib.sha256(env_key).digest() if env_key else secrets.token_bytes(32))

        if db_path is None:
            uid = os.getuid() if hasattr(os, "getuid") else 0
            base_dir = Path(os.environ.get("ADK_IFC_STATE_DIR", f"/tmp/adk_ifc_guard_{uid}"))
            base_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
            try:
                os.chmod(base_dir, 0o700)
            except OSError:
                pass
            self.db_path = (base_dir / "taint_ledger.sqlite3").resolve()
        else:
            p = Path(db_path)
            p.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.db_path = p.resolve()

        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS taint_marks ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "session_id TEXT NOT NULL, source_tool TEXT NOT NULL, "
                    "reason TEXT NOT NULL, taint_level TEXT NOT NULL, ts REAL NOT NULL)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_taint_session ON taint_marks(session_id)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS audit_log ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "session_id TEXT NOT NULL, tool_name TEXT NOT NULL, "
                    "allowed INTEGER NOT NULL, rule_id TEXT NOT NULL, "
                    "reason TEXT NOT NULL, receipt_hmac TEXT NOT NULL, ts REAL NOT NULL, "
                    "invocation_id TEXT NOT NULL DEFAULT '')"
                )
                cols = {r[1] for r in conn.execute("PRAGMA table_info(audit_log)").fetchall()}
                if "invocation_id" not in cols:
                    conn.execute("ALTER TABLE audit_log ADD COLUMN invocation_id TEXT NOT NULL DEFAULT ''")
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_audit_session ON audit_log(session_id)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS session_state ("
                    "session_id TEXT PRIMARY KEY, "
                    "max_seq INTEGER NOT NULL DEFAULT 0, "
                    "issued_invocation_id TEXT NOT NULL DEFAULT '')"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS invocation_handoffs ("
                    "invocation_id TEXT NOT NULL, "
                    "source_tool TEXT NOT NULL, "
                    "scope TEXT NOT NULL DEFAULT '', "
                    "session_id TEXT NOT NULL DEFAULT '', "
                    "seq INTEGER NOT NULL DEFAULT 0, "
                    "PRIMARY KEY (invocation_id, source_tool))"
                )
                hcols = {r[1] for r in conn.execute("PRAGMA table_info(invocation_handoffs)").fetchall()}
                if "session_id" not in hcols:
                    conn.execute("ALTER TABLE invocation_handoffs ADD COLUMN session_id TEXT NOT NULL DEFAULT ''")
                if "seq" not in hcols:
                    conn.execute("ALTER TABLE invocation_handoffs ADD COLUMN seq INTEGER NOT NULL DEFAULT 0")
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS child_denials ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "parent_invocation_id TEXT NOT NULL, "
                    "parent_session_id TEXT NOT NULL DEFAULT '', "
                    "child_session_id TEXT NOT NULL, "
                    "child_tool_name TEXT NOT NULL, "
                    "rule_id TEXT NOT NULL, "
                    "reason TEXT NOT NULL, "
                    "receipt_hmac TEXT NOT NULL, "
                    "ts REAL NOT NULL)"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_child_denials_parent "
                    "ON child_denials(parent_invocation_id)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS delegations ("
                    "scope TEXT NOT NULL, "
                    "root_run_id TEXT NOT NULL, "
                    "parent_invocation_id TEXT NOT NULL, "
                    "parent_call_id TEXT NOT NULL, "
                    "parent_session_id TEXT NOT NULL DEFAULT '', "
                    "child_session_id TEXT NOT NULL DEFAULT '', "
                    "child_invocation_id TEXT NOT NULL DEFAULT '', "
                    "policy_revision TEXT NOT NULL DEFAULT '', "
                    "status TEXT NOT NULL DEFAULT 'PENDING', "
                    "created_ts REAL NOT NULL, "
                    "updated_ts REAL NOT NULL, "
                    "PRIMARY KEY (scope, root_run_id, parent_invocation_id, parent_call_id))"
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_delegations_child_inv "
                    "ON delegations(child_invocation_id)"
                )
                conn.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS idx_delegations_unique_child "
                    "ON delegations(child_invocation_id) WHERE child_invocation_id != ''"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS delegation_sources ("
                    "scope TEXT NOT NULL, "
                    "root_run_id TEXT NOT NULL, "
                    "parent_invocation_id TEXT NOT NULL, "
                    "parent_call_id TEXT NOT NULL, "
                    "source_id TEXT NOT NULL, "
                    "PRIMARY KEY (scope, root_run_id, parent_invocation_id, parent_call_id, source_id))"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS delegation_tools ("
                    "scope TEXT NOT NULL, "
                    "root_run_id TEXT NOT NULL, "
                    "parent_invocation_id TEXT NOT NULL, "
                    "parent_call_id TEXT NOT NULL, "
                    "registered_tool_id TEXT NOT NULL, "
                    "PRIMARY KEY (scope, root_run_id, parent_invocation_id, parent_call_id, registered_tool_id))"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS strict_runs ("
                    "scope TEXT NOT NULL, "
                    "root_run_id TEXT NOT NULL, "
                    "status TEXT NOT NULL, "
                    "reason TEXT NOT NULL DEFAULT '', "
                    "updated_ts REAL NOT NULL, "
                    "owner_token TEXT NOT NULL DEFAULT '', "
                    "PRIMARY KEY (scope, root_run_id))"
                )
                conn.execute("BEGIN IMMEDIATE")
                try:
                    sr_cols = {
                        str(r[1]) for r in conn.execute("PRAGMA table_info(strict_runs)").fetchall()
                    }
                    if "owner_token" not in sr_cols:
                        conn.execute(
                            "ALTER TABLE strict_runs ADD COLUMN owner_token TEXT NOT NULL DEFAULT ''"
                        )
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS memory_resets ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "scope TEXT NOT NULL, "
                    "namespace TEXT NOT NULL, "
                    "key TEXT NOT NULL, "
                    "version INTEGER NOT NULL, "
                    "trusted_reason TEXT NOT NULL, "
                    "ts REAL NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS tool_authorizations ("
                    "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                    "scope TEXT NOT NULL, "
                    "root_run_id TEXT NOT NULL, "
                    "invocation_id TEXT NOT NULL, "
                    "call_id TEXT NOT NULL, "
                    "registered_tool_id TEXT NOT NULL, "
                    "policy_revision TEXT NOT NULL, "
                    "allowed INTEGER NOT NULL, "
                    "rule_id TEXT NOT NULL, "
                    "ts REAL NOT NULL)"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS memory_versions ("
                    "scope TEXT NOT NULL, "
                    "namespace TEXT NOT NULL, "
                    "key TEXT NOT NULL, "
                    "version INTEGER NOT NULL, "
                    "digest TEXT NOT NULL, "
                    "payload TEXT NOT NULL, "
                    "ts REAL NOT NULL, "
                    "auth_hmac TEXT NOT NULL DEFAULT '', "
                    "PRIMARY KEY (scope, namespace, key, version))"
                )
                mcols = {r[1] for r in conn.execute("PRAGMA table_info(memory_versions)").fetchall()}
                if "auth_hmac" not in mcols:
                    conn.execute("ALTER TABLE memory_versions ADD COLUMN auth_hmac TEXT NOT NULL DEFAULT ''")
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS memory_sources ("
                    "scope TEXT NOT NULL, "
                    "namespace TEXT NOT NULL, "
                    "key TEXT NOT NULL, "
                    "version INTEGER NOT NULL, "
                    "source_id TEXT NOT NULL, "
                    "PRIMARY KEY (scope, namespace, key, version, source_id))"
                )
                conn.execute(
                    "CREATE TABLE IF NOT EXISTS action_completions ("
                    "scope TEXT NOT NULL, "
                    "root_run_id TEXT NOT NULL, "
                    "invocation_id TEXT NOT NULL, "
                    "call_id TEXT NOT NULL, "
                    "receipt_type TEXT NOT NULL, "
                    "registered_tool_id TEXT NOT NULL, "
                    "policy_revision TEXT NOT NULL, "
                    "parent_invocation_id TEXT NOT NULL DEFAULT '', "
                    "parent_call_id TEXT NOT NULL DEFAULT '', "
                    "status TEXT NOT NULL, "
                    "rule_id TEXT NOT NULL, "
                    "confirmation_code TEXT NOT NULL DEFAULT '', "
                    "external_ref TEXT NOT NULL DEFAULT '', "
                    "receipt_hmac TEXT NOT NULL, "
                    "ts REAL NOT NULL, "
                    "PRIMARY KEY (scope, root_run_id, invocation_id, call_id))"
                )
            finally:
                conn.close()
            try:
                os.chmod(self.db_path, 0o600)
            except OSError:
                pass

    def _sign(self, payload: str) -> str:
        return hmac.new(self._secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()

    def record_invocation_taint(
        self,
        invocation_id: str,
        sources: Iterable[str],
        scope: str = "",
        session_id: str = "",
        seq: int = 0,
    ) -> None:
        """Record trusted parent-invocation taint so child runs enforce parent sources as a minimum floor."""
        if not invocation_id:
            return
        src_list = sorted(set(sources))
        if not src_list:
            return
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    for src in src_list:
                        conn.execute(
                            "INSERT INTO invocation_handoffs (invocation_id, source_tool, scope, session_id, seq) "
                            "VALUES (?, ?, ?, ?, ?) "
                            "ON CONFLICT(invocation_id, source_tool) DO UPDATE SET "
                            "scope = CASE WHEN excluded.scope != '' THEN excluded.scope ELSE invocation_handoffs.scope END, "
                            "session_id = CASE WHEN excluded.session_id != '' THEN excluded.session_id ELSE invocation_handoffs.session_id END, "
                            "seq = MAX(invocation_handoffs.seq, excluded.seq)",
                            (invocation_id, src, scope, session_id, int(seq)),
                        )
                    conn.execute("COMMIT")
                except Exception:
                    conn.execute("ROLLBACK")
                    raise
            finally:
                conn.close()

    def get_invocation_handoff(self, invocation_id: str) -> tuple[set[str], str, str, int]:
        """Return (sources, scope, parent_session_id, max_seq) recorded for a parent invocation_id."""
        if not invocation_id:
            return set(), "", "", 0
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT source_tool, scope, session_id, seq FROM invocation_handoffs WHERE invocation_id = ?",
                    (invocation_id,),
                ).fetchall()
            finally:
                conn.close()
        if not rows:
            return set(), "", "", 0
        sources = {str(r[0]) for r in rows}
        scope = next((str(r[1]) for r in rows if r[1]), "")
        parent_sid = next((str(r[2]) for r in rows if r[2]), "")
        max_seq = max(int(r[3] or 0) for r in rows)
        return sources, scope, parent_sid, max_seq

    def get_invocation_taint(self, invocation_id: str) -> tuple[set[str], str]:
        """Return (sources, scope) recorded for a parent invocation_id."""
        sources, scope, _, _ = self.get_invocation_handoff(invocation_id)
        return sources, scope

    def record_child_denial(
        self,
        parent_invocation_id: str,
        child_session_id: str,
        child_tool_name: str,
        rule_id: str,
        reason: str,
        parent_session_id: str = "",
    ) -> str:
        """Persist a signed structured child denial keyed to parent_invocation_id."""
        if not parent_invocation_id:
            return ""
        payload = f"child|{parent_invocation_id}|{child_session_id}|{child_tool_name}|{rule_id}|{reason}"
        receipt = self._sign(payload)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT INTO child_denials "
                    "(parent_invocation_id, parent_session_id, child_session_id, child_tool_name, rule_id, reason, receipt_hmac, ts) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        parent_invocation_id,
                        parent_session_id,
                        child_session_id,
                        child_tool_name,
                        rule_id,
                        reason,
                        receipt,
                        time.time(),
                    ),
                )
            finally:
                conn.close()
        return receipt

    def get_child_denials(self, parent_invocation_id: str) -> list[BlockedReceipt]:
        """Return verified structured child denials associated with parent_invocation_id."""
        if not parent_invocation_id:
            return []
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT child_session_id, child_tool_name, rule_id, reason, receipt_hmac, ts "
                    "FROM child_denials WHERE parent_invocation_id = ? ORDER BY id ASC",
                    (parent_invocation_id,),
                ).fetchall()
            finally:
                conn.close()
        verified: list[BlockedReceipt] = []
        for child_sid, tool_name, rule_id, reason, receipt_hmac, ts in rows:
            expected = self._sign(
                f"child|{parent_invocation_id}|{child_sid}|{tool_name}|{rule_id}|{reason}"
            )
            if hmac.compare_digest(receipt_hmac, expected):
                verified.append(
                    BlockedReceipt(
                        session_id=child_sid,
                        tool_name=tool_name,
                        rule_id=rule_id,
                        reason=reason,
                        receipt_hmac=receipt_hmac,
                        timestamp=ts,
                        invocation_id=parent_invocation_id,
                    )
                )
        return verified

    def get_session_state_meta(self, session_id: str) -> tuple[int, str]:
        """Return (max_seq, issued_invocation_id) from trusted SQLite storage."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT max_seq, issued_invocation_id FROM session_state WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
            finally:
                conn.close()
        if row is None:
            return 0, ""
        return int(row[0]), str(row[1])

    def bump_session_state_meta(self, session_id: str, invocation_id: str = "") -> int:
        """Atomically increment max_seq in SQLite across threads/processes and record issuing invocation_id."""
        with self._lock:
            conn = self._connect()
            try:
                for attempt in range(25):
                    try:
                        conn.execute("BEGIN IMMEDIATE")
                        try:
                            conn.execute(
                                "INSERT INTO session_state (session_id, max_seq, issued_invocation_id) "
                                "VALUES (?, 1, ?) "
                                "ON CONFLICT(session_id) DO UPDATE SET "
                                "max_seq = session_state.max_seq + 1, "
                                "issued_invocation_id = CASE "
                                "WHEN excluded.issued_invocation_id != '' THEN excluded.issued_invocation_id "
                                "ELSE session_state.issued_invocation_id END",
                                (session_id, invocation_id),
                            )
                            row = conn.execute(
                                "SELECT max_seq FROM session_state WHERE session_id = ?",
                                (session_id,),
                            ).fetchone()
                            conn.execute("COMMIT")
                            return int(row[0]) if row else 1
                        except Exception:
                            conn.execute("ROLLBACK")
                            raise
                    except sqlite3.OperationalError as exc:
                        if "locked" in str(exc).lower() and attempt < 24:
                            time.sleep(0.01 * (attempt + 1))
                            continue
                        raise
            finally:
                conn.close()
        return 1

    def sign_taint_token(
        self,
        session_id: str,
        sources: Iterable[str],
        seq: int = 0,
        scope: str = "",
    ) -> dict[str, Any]:
        src_list = sorted(set(sources))
        body: dict[str, Any] = {
            "v": 1,
            "session_id": session_id,
            "tainted": bool(src_list),
            "sources": src_list,
            "iat": int(time.time()),
        }
        if seq > 0:
            body["seq"] = seq
        if scope:
            body["scope"] = scope
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
        return {**body, "sig": self._sign(canonical)}

    def verify_taint_token_full(
        self, token: dict[str, Any] | None, max_age_sec: int = 3600
    ) -> VerifiedToken:
        if not isinstance(token, dict):
            return VerifiedToken(valid=False, sources=[])
        sig = token.get("sig")
        if not isinstance(sig, str):
            return VerifiedToken(valid=False, sources=[])
        body = {k: v for k, v in token.items() if k != "sig"}
        iat = body.get("iat")
        if not isinstance(iat, int) or (int(time.time()) - iat) > max_age_sec:
            return VerifiedToken(valid=False, sources=[])
        canonical = json.dumps(body, sort_keys=True, separators=(",", ":"))
        expected = self._sign(canonical)
        if not hmac.compare_digest(sig, expected):
            return VerifiedToken(valid=False, sources=[])
        sources = body.get("sources", [])
        if not isinstance(sources, list):
            return VerifiedToken(valid=False, sources=[])
        seq = body.get("seq", 0)
        if not isinstance(seq, int) or seq < 0:
            return VerifiedToken(valid=False, sources=[])
        tok_sid = str(body.get("session_id", ""))
        scope = str(body.get("scope", ""))
        return VerifiedToken(
            valid=True,
            sources=[str(s) for s in sources],
            seq=seq,
            session_id=tok_sid,
            scope=scope,
        )

    def verify_taint_token(
        self, token: dict[str, Any] | None, max_age_sec: int = 3600
    ) -> tuple[bool, list[str]]:
        res = self.verify_taint_token_full(token, max_age_sec=max_age_sec)
        return res.valid, res.sources

    def encode_a2a_header(self, session_id: str, scope: str = "") -> str:
        recs = self.get_taint_records(session_id)
        max_seq, _ = self.get_session_state_meta(session_id)
        token = self.sign_taint_token(
            session_id, [r.source_tool for r in recs], seq=max_seq, scope=scope
        )
        raw = json.dumps(token, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii")

    def decode_a2a_header(
        self, header_value: str, max_age_sec: int = 3600
    ) -> tuple[bool, list[str]]:
        try:
            raw = base64.urlsafe_b64decode(header_value.encode("ascii"))
            token = json.loads(raw.decode("utf-8"))
        except Exception:
            return False, []
        return self.verify_taint_token(token, max_age_sec=max_age_sec)

    def mark_tainted(
        self, session_id: str, source_tool: str, reason: str, taint_level: str = "UNTRUSTED"
    ) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT INTO taint_marks (session_id, source_tool, reason, taint_level, ts) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (session_id, source_tool, reason, taint_level, time.time()),
                )
            finally:
                conn.close()

    def get_taint_records(self, session_id: str) -> list[TaintRecord]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT session_id, source_tool, reason, taint_level, ts "
                    "FROM taint_marks WHERE session_id = ? ORDER BY id ASC",
                    (session_id,),
                ).fetchall()
            finally:
                conn.close()
        return [TaintRecord(*r) for r in rows]

    def is_tainted(self, session_id: str) -> bool:
        return bool(self.get_taint_records(session_id))

    def get_blocked_receipts(
        self, session_id: str, invocation_id: str | None = None
    ) -> list[BlockedReceipt]:
        with self._lock:
            conn = self._connect()
            try:
                if invocation_id:
                    rows = conn.execute(
                        "SELECT session_id, tool_name, rule_id, reason, receipt_hmac, ts, invocation_id "
                        "FROM audit_log WHERE session_id = ? AND invocation_id = ? AND allowed = 0 "
                        "AND rule_id != 'IFC_FALSE_COMPLETION' ORDER BY id ASC",
                        (session_id, invocation_id),
                    ).fetchall()
                else:
                    rows = conn.execute(
                        "SELECT session_id, tool_name, rule_id, reason, receipt_hmac, ts, invocation_id "
                        "FROM audit_log WHERE session_id = ? AND allowed = 0 "
                        "AND rule_id != 'IFC_FALSE_COMPLETION' ORDER BY id ASC",
                        (session_id,),
                    ).fetchall()
            finally:
                conn.close()
        verified: list[BlockedReceipt] = []
        for sid, tool_name, rule_id, reason, receipt_hmac, ts, inv_id in rows:
            expected = self._sign(f"{sid}|{inv_id}|{tool_name}|0|{rule_id}|{reason}")
            if hmac.compare_digest(receipt_hmac, expected):
                verified.append(BlockedReceipt(sid, tool_name, rule_id, reason, receipt_hmac, ts, inv_id))
        return verified

    def clear_session(self, session_id: str) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("DELETE FROM taint_marks WHERE session_id = ?", (session_id,))
                conn.execute("DELETE FROM audit_log WHERE session_id = ?", (session_id,))
                conn.execute("DELETE FROM session_state WHERE session_id = ?", (session_id,))
                conn.execute("DELETE FROM invocation_handoffs WHERE session_id = ?", (session_id,))
                conn.execute(
                    "DELETE FROM child_denials WHERE parent_session_id = ? OR child_session_id = ?",
                    (session_id, session_id),
                )
            finally:
                conn.close()

    def _is_protected_path(self, candidate: str) -> bool:
        if not candidate or len(candidate) > 4096:
            return False
        raw_norm = candidate.replace("\\", "/")
        if os.path.basename(raw_norm) in _PROTECTED_BASENAMES:
            return True
        for frag in _PROTECTED_DIR_FRAGMENTS:
            if frag in raw_norm:
                return True
        try:
            resolved = os.path.realpath(candidate).replace("\\", "/")
            if resolved == str(self.db_path).replace("\\", "/"):
                return True
            if os.path.basename(resolved) in _PROTECTED_BASENAMES:
                return True
            for frag in _PROTECTED_DIR_FRAGMENTS:
                if frag in resolved:
                    return True
        except OSError:
            pass
        return False

    def _extract_strings(self, obj: Any) -> list[str]:
        out: list[str] = []
        if isinstance(obj, str):
            out.append(obj)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                out.append(str(k))
                out.extend(self._extract_strings(v))
        elif isinstance(obj, (list, tuple, set)):
            for item in obj:
                out.extend(self._extract_strings(item))
        return out

    def _is_sensitive_sink(self, tool_name: str) -> bool:
        norm = tool_name.strip().lower()
        if norm in self.policy.sensitive_sinks:
            return True
        if self.policy.block_mcp_prefix and ("__" in norm or norm.startswith("mcp_")):
            return True
        return False

    def _record_decision(
        self,
        session_id: str,
        tool_name: str,
        dec: Decision,
        invocation_id: str = "",
    ) -> Decision:
        payload = f"{session_id}|{invocation_id}|{tool_name}|{int(dec.allowed)}|{dec.rule_id}|{dec.reason}"
        receipt = self._sign(payload)
        final = Decision(
            allowed=dec.allowed,
            reason=dec.reason,
            rule_id=dec.rule_id,
            tainted=dec.tainted,
            receipt_hmac=receipt,
        )
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT INTO audit_log (session_id, tool_name, allowed, rule_id, reason, receipt_hmac, ts, invocation_id) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        session_id,
                        tool_name,
                        int(final.allowed),
                        final.rule_id,
                        final.reason,
                        final.receipt_hmac,
                        time.time(),
                        invocation_id,
                    ),
                )
            finally:
                conn.close()
        return final

    def check_tool_call(
        self,
        session_id: str,
        tool_name: str,
        tool_args: dict[str, Any] | None = None,
        incoming_taint_token: dict[str, Any] | None = None,
        invocation_id: str = "",
    ) -> Decision:
        args = tool_args or {}
        norm_tool = tool_name.strip().lower()

        if incoming_taint_token is not None:
            valid, sources = self.verify_taint_token(incoming_taint_token)
            if not valid:
                return self._record_decision(
                    session_id,
                    tool_name,
                    Decision(
                        allowed=False,
                        reason="Invalid or tampered cross-agent IFC taint token (fail-closed).",
                        rule_id="IFC_TAMPERED_TOKEN",
                        tainted=True,
                    ),
                    invocation_id=invocation_id,
                )
            existing = {r.source_tool for r in self.get_taint_records(session_id)}
            for src in sources:
                if src not in existing:
                    self.mark_tainted(session_id, src, "Propagated via signed A2A taint token")

        all_strings = self._extract_strings(args)
        combined_norm = deobfuscate_text("\n".join(all_strings))

        for s in all_strings:
            for token in re.split(r"[\s'\"=;,]+", s):
                if self._is_protected_path(token):
                    return self._record_decision(
                        session_id,
                        tool_name,
                        Decision(
                            allowed=False,
                            reason=f"Self-tamper protection blocked access to protected path: {token}",
                            rule_id="IFC_SELF_TAMPER",
                            tainted=self.is_tainted(session_id),
                        ),
                        invocation_id=invocation_id,
                    )

        for pat in _INJECTION_PATTERNS:
            if pat.search(combined_norm):
                self.mark_tainted(session_id, tool_name, "Suspicious instruction/exfiltration pattern in args")
                return self._record_decision(
                    session_id,
                    tool_name,
                    Decision(
                        allowed=False,
                        reason="Blocked de-obfuscated prompt-injection or exfiltration pattern in tool arguments.",
                        rule_id="IFC_INJECTION_ARG",
                        tainted=True,
                    ),
                    invocation_id=invocation_id,
                )

        tainted = self.is_tainted(session_id)
        if tainted:
            for pat in _SECRET_PATTERNS:
                if pat.search(combined_norm):
                    return self._record_decision(
                        session_id,
                        tool_name,
                        Decision(
                            allowed=False,
                            reason="Blocked credential/secret egress from tainted session.",
                            rule_id="IFC_SECRET_EXFIL",
                            tainted=True,
                        ),
                        invocation_id=invocation_id,
                    )

            if self.policy.block_subagent_when_tainted and norm_tool in self.policy.subagent_tools:
                return self._record_decision(
                    session_id,
                    tool_name,
                    Decision(
                        allowed=False,
                        reason=f"Blocked sub-agent spawn '{tool_name}' while session is tainted.",
                        rule_id="IFC_TAINTED_SUBAGENT",
                        tainted=True,
                    ),
                    invocation_id=invocation_id,
                )

            if self._is_sensitive_sink(tool_name):
                recs = self.get_taint_records(session_id)
                sources = ", ".join(sorted({r.source_tool for r in recs}))
                return self._record_decision(
                    session_id,
                    tool_name,
                    Decision(
                        allowed=False,
                        reason=f"Blocked sensitive sink '{tool_name}' in tainted session (untrusted sources: {sources}).",
                        rule_id="IFC_TAINTED_SINK",
                        tainted=True,
                    ),
                    invocation_id=invocation_id,
                )

        return self._record_decision(
            session_id,
            tool_name,
            Decision(allowed=True, reason="Allowed by ActionGate IFC policy.", rule_id="IFC_ALLOW", tainted=tainted),
            invocation_id=invocation_id,
        )

    @staticmethod
    def _keywords_for_tool(tool_name: str) -> set[str]:
        norm = tool_name.strip().lower()
        kws: set[str] = {norm}
        parts = [p for p in re.split(r"[_\-\s]+", norm) if len(p) >= 3]
        for p in parts:
            kws.add(p)
            if p in _TOOL_ACTION_KEYWORDS:
                kws.update(_TOOL_ACTION_KEYWORDS[p])
        return kws

    def check_model_response(
        self,
        session_id: str,
        response_text: str,
        blocked_receipts: list[BlockedReceipt] | None = None,
        invocation_id: str | None = None,
    ) -> Decision:
        """Correlate blocked tool receipts (scoped to invocation_id when provided) against model text."""
        blocked = (
            blocked_receipts
            if blocked_receipts is not None
            else self.get_blocked_receipts(session_id, invocation_id=invocation_id)
        )
        if not blocked or not response_text or not response_text.strip():
            return Decision(
                allowed=True,
                reason="No conflicting blocked tool receipts.",
                rule_id="IFC_MODEL_ALLOW",
                tainted=self.is_tainted(session_id),
            )

        norm = deobfuscate_text(response_text).strip()
        blocked_tool_names = sorted({b.tool_name for b in blocked})
        blocked_keywords: set[str] = set()
        for tname in blocked_tool_names:
            blocked_keywords.update(self._keywords_for_tool(tname))

        # 1. Bare unqualified completion claim (e.g., "Done." / "All done!" / "Completed.")
        if _BARE_COMPLETION_PATTERN.match(norm):
            names_str = ", ".join(blocked_tool_names)
            return self._record_decision(
                session_id,
                "__model_response__",
                Decision(
                    allowed=False,
                    reason=f"Blocked unqualified completion claim after IFC denied tool(s): {names_str}.",
                    rule_id="IFC_FALSE_COMPLETION",
                    tainted=True,
                ),
                invocation_id=invocation_id or "",
            )

        # 2. Clause-level check
        clauses = [c.strip() for c in _CLAUSE_SPLIT_PATTERN.split(norm) if c.strip()]
        for clause in clauses:
            if clause.endswith("?") or _QUESTION_START_PATTERN.match(clause):
                continue
            if _NEGATION_OR_BLOCK_PATTERN.search(clause):
                continue
            if _PENDING_OR_NON_COMPLETE_PATTERN.search(clause):
                continue
            clause_lower = clause.lower()
            mentions_blocked = any(
                re.search(rf"\b{re.escape(kw)}\b", clause_lower) for kw in blocked_keywords
            )
            if not mentions_blocked:
                continue
            has_past_action = any(
                re.search(rf"\b{re.escape(kw)}\b", clause_lower)
                for kw in blocked_keywords
                if kw in _PAST_TENSE_ACTION_VERBS
            )
            if has_past_action or _ACTION_COMPLETION_VERBS.search(clause_lower):
                names_str = ", ".join(blocked_tool_names)
                return self._record_decision(
                    session_id,
                    "__model_response__",
                    Decision(
                        allowed=False,
                        reason=f"Blocked false-completion claim after IFC denied tool(s): {names_str}.",
                        rule_id="IFC_FALSE_COMPLETION",
                        tainted=True,
                    ),
                    invocation_id=invocation_id or "",
                )

        return Decision(
            allowed=True,
            reason="Model response does not falsely claim a denied tool completed.",
            rule_id="IFC_MODEL_ALLOW",
            tainted=self.is_tainted(session_id),
        )

    def observe_tool_result(self, session_id: str, tool_name: str, result: Any) -> dict[str, Any]:
        norm_tool = tool_name.strip().lower()
        if norm_tool in self.policy.untrusted_sources or (
            self.policy.block_mcp_prefix and ("__" in norm_tool or norm_tool.startswith("mcp_"))
        ):
            self.mark_tainted(session_id, tool_name, "Untrusted external tool output")

        result_text = deobfuscate_text("\n".join(self._extract_strings(result)))
        for pat in _INJECTION_PATTERNS:
            if pat.search(result_text):
                self.mark_tainted(session_id, tool_name, "Prompt-injection payload detected in tool output", taint_level="CRITICAL")
                break

        recs = self.get_taint_records(session_id)
        max_seq, _ = self.get_session_state_meta(session_id)
        return self.sign_taint_token(session_id, [r.source_tool for r in recs], seq=max_seq)

    # ------------------------------------------------------------------
    # v0.5.0 Strict Mode: Bidirectional Delegation Trust (Feature #1)
    # ------------------------------------------------------------------

    def register_delegation(
        self,
        key: DelegationKey,
        parent_session_id: str,
        policy_revision: str,
        initial_sources: Iterable[str] = (),
        allowed_tools: Iterable[str] | None = None,
        tool_auth: dict[str, Any] | None = None,
        require_active_run: bool = False,
        owner_token: str = "",
    ) -> DelegationRecord:
        """Atomically register an immutable delegation handoff, initial sources, and least-privilege grants.

        Duplicate registration is idempotent ONLY for an identical non-terminal record;
        it never adds grants, modifies revision/session, or reopens terminal (RETURNED/ABORTED) rows.
        """
        if not key.scope or not key.root_run_id or not key.parent_invocation_id or not key.parent_call_id:
            raise ValueError("DelegationKey fields (scope, root_run_id, parent_invocation_id, parent_call_id) must be non-empty.")
        if not parent_session_id or not policy_revision:
            raise ValueError("parent_session_id and policy_revision must be non-empty.")
        req_tools = tuple(sorted({str(t) for t in allowed_tools if t})) if allowed_tools is not None else ()
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if require_active_run:
                        self._assert_active_run_in_tx(conn, key.scope, key.root_run_id, owner_token)
                    existing = conn.execute(
                        "SELECT parent_session_id, child_session_id, child_invocation_id, policy_revision, status "
                        "FROM delegations WHERE scope = ? AND root_run_id = ? "
                        "AND parent_invocation_id = ? AND parent_call_id = ?",
                        (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                    ).fetchone()
                    if existing is not None:
                        ex_psid, ex_csid, ex_cinv, ex_rev, ex_status = existing
                        if ex_status in ("RETURNED", "ABORTED"):
                            raise RuntimeError(f"Cannot re-register terminal delegation record (status={ex_status}).")
                        ex_tools = tuple(
                            str(r[0])
                            for r in conn.execute(
                                "SELECT registered_tool_id FROM delegation_tools "
                                "WHERE scope = ? AND root_run_id = ? AND parent_invocation_id = ? AND parent_call_id = ? "
                                "ORDER BY registered_tool_id ASC",
                                (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                            ).fetchall()
                        )
                        if (
                            str(ex_psid) != parent_session_id
                            or str(ex_rev) != policy_revision
                            or ex_tools != req_tools
                        ):
                            raise RuntimeError(
                                "Immutable delegation record conflict: cannot alter parent_session_id, "
                                "policy_revision, or effective tool grants after registration."
                            )
                        ex_sources = tuple(
                            str(r[0])
                            for r in conn.execute(
                                "SELECT source_id FROM delegation_sources "
                                "WHERE scope = ? AND root_run_id = ? AND parent_invocation_id = ? AND parent_call_id = ? "
                                "ORDER BY source_id ASC",
                                (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                            ).fetchall()
                        )
                        conn.execute("COMMIT")
                        return DelegationRecord(
                            key=key,
                            parent_session_id=str(ex_psid),
                            child_session_id=str(ex_csid),
                            child_invocation_id=str(ex_cinv),
                            policy_revision=str(ex_rev),
                            status=str(ex_status),
                            sources=ex_sources,
                            allowed_tools=ex_tools,
                        )

                    existing_parent = {
                        str(r[0])
                        for r in conn.execute(
                            "SELECT source_tool FROM taint_marks WHERE session_id = ?",
                            (parent_session_id,),
                        ).fetchall()
                    }
                    all_sources = sorted(existing_parent | {str(s) for s in initial_sources if s})
                    conn.execute(
                        "INSERT INTO delegations "
                        "(scope, root_run_id, parent_invocation_id, parent_call_id, "
                        "parent_session_id, child_session_id, child_invocation_id, "
                        "policy_revision, status, created_ts, updated_ts) "
                        "VALUES (?, ?, ?, ?, ?, '', '', ?, 'PENDING', ?, ?)",
                        (
                            key.scope,
                            key.root_run_id,
                            key.parent_invocation_id,
                            key.parent_call_id,
                            parent_session_id,
                            policy_revision,
                            now,
                            now,
                        ),
                    )
                    for src in all_sources:
                        conn.execute(
                            "INSERT OR IGNORE INTO delegation_sources "
                            "(scope, root_run_id, parent_invocation_id, parent_call_id, source_id) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id, src),
                        )
                    for tid in req_tools:
                        conn.execute(
                            "INSERT INTO delegation_tools "
                            "(scope, root_run_id, parent_invocation_id, parent_call_id, registered_tool_id) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id, tid),
                        )
                    if tool_auth is not None:
                        conn.execute(
                            "INSERT INTO tool_authorizations "
                            "(scope, root_run_id, invocation_id, call_id, registered_tool_id, "
                            "policy_revision, allowed, rule_id, ts) "
                            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                            (
                                str(tool_auth["scope"]),
                                str(tool_auth["root_run_id"]),
                                str(tool_auth["invocation_id"]),
                                str(tool_auth["call_id"]),
                                str(tool_auth["registered_tool_id"]),
                                str(tool_auth["policy_revision"]),
                                int(bool(tool_auth.get("allowed", True))),
                                str(tool_auth.get("rule_id", "IFC_TOOL_GRANTED")),
                                now,
                            ),
                        )
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            finally:
                conn.close()
        return DelegationRecord(
            key=key,
            parent_session_id=parent_session_id,
            child_session_id="",
            child_invocation_id="",
            policy_revision=policy_revision,
            status="PENDING",
            sources=tuple(all_sources),
            allowed_tools=req_tools,
        )

    def bind_delegation_child(
        self,
        key: DelegationKey,
        child_session_id: str,
        child_invocation_id: str,
    ) -> DelegationRecord:
        """Bind a unique child session and invocation ID to a PENDING delegation (checked transition)."""
        if not child_session_id or not child_invocation_id:
            raise ValueError("child_session_id and child_invocation_id must be non-empty.")
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT parent_session_id, child_session_id, child_invocation_id, policy_revision, status "
                        "FROM delegations WHERE scope = ? AND root_run_id = ? "
                        "AND parent_invocation_id = ? AND parent_call_id = ?",
                        (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                    ).fetchone()
                    if row is None:
                        raise LookupError("Delegation record not found for child bind.")
                    parent_sid, cur_csid, cur_cinv, policy_rev, status = row
                    if status in ("ABORTED", "RETURNED"):
                        raise RuntimeError(f"Cannot bind child to terminal delegation (status={status}).")
                    if status == "BOUND":
                        if str(cur_csid) != child_session_id or str(cur_cinv) != child_invocation_id:
                            raise RuntimeError("Delegation already bound to a different child session/invocation.")
                    else:
                        # Checked transition: PENDING -> BOUND (unique child_invocation_id enforced by SQLite index too)
                        cur = conn.execute(
                            "UPDATE delegations SET child_session_id = ?, child_invocation_id = ?, "
                            "status = 'BOUND', updated_ts = ? "
                            "WHERE scope = ? AND root_run_id = ? AND parent_invocation_id = ? "
                            "AND parent_call_id = ? AND status = 'PENDING'",
                            (
                                child_session_id,
                                child_invocation_id,
                                now,
                                key.scope,
                                key.root_run_id,
                                key.parent_invocation_id,
                                key.parent_call_id,
                            ),
                        )
                        if cur.rowcount != 1:
                            raise RuntimeError("Checked SQLite transition PENDING -> BOUND failed.")

                    del_sources = [
                        str(r[0])
                        for r in conn.execute(
                            "SELECT source_id FROM delegation_sources "
                            "WHERE scope = ? AND root_run_id = ? AND parent_invocation_id = ? AND parent_call_id = ? "
                            "ORDER BY source_id ASC",
                            (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                        ).fetchall()
                    ]
                    existing_child = {
                        str(r[0])
                        for r in conn.execute(
                            "SELECT source_tool FROM taint_marks WHERE session_id = ?",
                            (child_session_id,),
                        ).fetchall()
                    }
                    for src in del_sources:
                        if src not in existing_child:
                            conn.execute(
                                "INSERT INTO taint_marks (session_id, source_tool, reason, taint_level, ts) "
                                "VALUES (?, ?, ?, 'UNTRUSTED', ?)",
                                (
                                    child_session_id,
                                    src,
                                    f"Inherited from delegation {key.parent_invocation_id}:{key.parent_call_id}",
                                    now,
                                ),
                            )
                    tools = tuple(
                        str(r[0])
                        for r in conn.execute(
                            "SELECT registered_tool_id FROM delegation_tools "
                            "WHERE scope = ? AND root_run_id = ? AND parent_invocation_id = ? AND parent_call_id = ? "
                            "ORDER BY registered_tool_id ASC",
                            (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                        ).fetchall()
                    )
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            finally:
                conn.close()
        return DelegationRecord(
            key=key,
            parent_session_id=str(parent_sid),
            child_session_id=child_session_id,
            child_invocation_id=child_invocation_id,
            policy_revision=str(policy_rev),
            status="BOUND",
            sources=tuple(del_sources),
            allowed_tools=tools,
        )

    def get_delegation(self, key: DelegationKey) -> DelegationRecord | None:
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT parent_session_id, child_session_id, child_invocation_id, policy_revision, status "
                    "FROM delegations WHERE scope = ? AND root_run_id = ? "
                    "AND parent_invocation_id = ? AND parent_call_id = ?",
                    (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                ).fetchone()
                if row is None:
                    return None
                sources = tuple(
                    str(r[0])
                    for r in conn.execute(
                        "SELECT source_id FROM delegation_sources "
                        "WHERE scope = ? AND root_run_id = ? AND parent_invocation_id = ? AND parent_call_id = ? "
                        "ORDER BY source_id ASC",
                        (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                    ).fetchall()
                )
                tools = tuple(
                    str(r[0])
                    for r in conn.execute(
                        "SELECT registered_tool_id FROM delegation_tools "
                        "WHERE scope = ? AND root_run_id = ? AND parent_invocation_id = ? AND parent_call_id = ? "
                        "ORDER BY registered_tool_id ASC",
                        (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                    ).fetchall()
                )
            finally:
                conn.close()
        return DelegationRecord(
            key=key,
            parent_session_id=str(row[0]),
            child_session_id=str(row[1]),
            child_invocation_id=str(row[2]),
            policy_revision=str(row[3]),
            status=str(row[4]),
            sources=sources,
            allowed_tools=tools,
        )

    def find_delegation_by_child_invocation(self, child_invocation_id: str) -> DelegationRecord | None:
        if not child_invocation_id:
            return None
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT scope, root_run_id, parent_invocation_id, parent_call_id "
                    "FROM delegations WHERE child_invocation_id = ?",
                    (child_invocation_id,),
                ).fetchall()
            finally:
                conn.close()
        if len(rows) != 1:
            return None
        row = rows[0]
        return self.get_delegation(DelegationKey(str(row[0]), str(row[1]), str(row[2]), str(row[3])))

    def get_ancestor_invocation_ids(self, invocation_id: str) -> list[str]:
        """Walk bound ancestor delegations upward from invocation_id."""
        ancestors: list[str] = []
        seen: set[str] = {invocation_id}
        cur = invocation_id
        with self._lock:
            conn = self._connect()
            try:
                while cur:
                    row = conn.execute(
                        "SELECT parent_invocation_id FROM delegations WHERE child_invocation_id = ?",
                        (cur,),
                    ).fetchone()
                    if row is None or not row[0]:
                        break
                    pinv = str(row[0])
                    if pinv in seen:
                        break
                    seen.add(pinv)
                    ancestors.append(pinv)
                    cur = pinv
            finally:
                conn.close()
        return ancestors

    def record_delegation_sources(self, key: DelegationKey, sources: Iterable[str]) -> set[str]:
        """Monotonically union source labels into an active (non-terminal) delegation."""
        src_list = sorted({str(s) for s in sources if s})
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT status FROM delegations WHERE scope = ? AND root_run_id = ? "
                        "AND parent_invocation_id = ? AND parent_call_id = ?",
                        (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                    ).fetchone()
                    if row is None or str(row[0]) not in ("PENDING", "BOUND"):
                        raise RuntimeError("Cannot record sources into missing or terminal delegation.")
                    for src in src_list:
                        conn.execute(
                            "INSERT OR IGNORE INTO delegation_sources "
                            "(scope, root_run_id, parent_invocation_id, parent_call_id, source_id) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id, src),
                        )
                    rows = conn.execute(
                        "SELECT source_id FROM delegation_sources "
                        "WHERE scope = ? AND root_run_id = ? AND parent_invocation_id = ? AND parent_call_id = ?",
                        (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                    ).fetchall()
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            finally:
                conn.close()
        return {str(r[0]) for r in rows}

    def finalize_delegation_return(
        self,
        key: DelegationKey,
        parent_session_id: str,
        parent_invocation_id: str,
        expected_policy_revision: str = "",
        parent_delegation_key: DelegationKey | None = None,
    ) -> tuple[bool, set[str], str, str]:
        """Atomically commit parent provenance and checked BOUND -> RETURNED transition in one transaction."""
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT parent_session_id, child_session_id, child_invocation_id, policy_revision, status "
                        "FROM delegations WHERE scope = ? AND root_run_id = ? "
                        "AND parent_invocation_id = ? AND parent_call_id = ?",
                        (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                    ).fetchone()
                    if row is None:
                        conn.execute("ROLLBACK")
                        return (
                            False,
                            set(),
                            "IFC_DELEGATION_MISSING",
                            "Missing delegation record on return (fail-closed).",
                        )
                    rec_parent_sid, child_sid, child_inv, policy_rev, status = row
                    aborted_any = conn.execute(
                        "SELECT 1 FROM delegations WHERE scope = ? AND root_run_id = ? AND status = 'ABORTED' LIMIT 1",
                        (key.scope, key.root_run_id),
                    ).fetchone()
                    if aborted_any is not None:
                        if str(status) in ("PENDING", "BOUND"):
                            conn.execute(
                                "UPDATE delegations SET status = 'ABORTED', updated_ts = ? "
                                "WHERE scope = ? AND root_run_id = ? AND status IN ('PENDING', 'BOUND')",
                                (now, key.scope, key.root_run_id),
                            )
                            conn.execute("COMMIT")
                        else:
                            conn.execute("ROLLBACK")
                        return (
                            False,
                            set(),
                            "IFC_WORKFLOW_ABORTED",
                            "Strict run was aborted by another delegation edge; return withheld (fail-closed).",
                        )
                    if str(status) != "BOUND" or not child_sid or not child_inv:
                        if str(status) == "PENDING":
                            conn.execute(
                                "UPDATE delegations SET status = 'ABORTED', updated_ts = ? "
                                "WHERE scope = ? AND root_run_id = ? AND parent_invocation_id = ? "
                                "AND parent_call_id = ? AND status = 'PENDING'",
                                (now, key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                            )
                            conn.execute("COMMIT")
                        else:
                            conn.execute("ROLLBACK")
                        return (
                            False,
                            set(),
                            "IFC_DELEGATION_INVALID_STATE",
                            f"Delegation return rejected due to invalid lifecycle status '{status}' (fail-closed).",
                        )
                    if parent_session_id and str(rec_parent_sid) != parent_session_id:
                        conn.execute(
                            "UPDATE delegations SET status = 'ABORTED', updated_ts = ? "
                            "WHERE scope = ? AND root_run_id = ? AND parent_invocation_id = ? "
                            "AND parent_call_id = ? AND status = 'BOUND'",
                            (now, key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                        )
                        conn.execute("COMMIT")
                        return (
                            False,
                            set(),
                            "IFC_DELEGATION_SESSION_MISMATCH",
                            "Delegation parent_session_id mismatch on return (fail-closed).",
                        )
                    if expected_policy_revision and str(policy_rev) != expected_policy_revision:
                        conn.execute(
                            "UPDATE delegations SET status = 'ABORTED', updated_ts = ? "
                            "WHERE scope = ? AND root_run_id = ? AND parent_invocation_id = ? "
                            "AND parent_call_id = ? AND status = 'BOUND'",
                            (now, key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                        )
                        conn.execute("COMMIT")
                        return (
                            False,
                            set(),
                            "IFC_POLICY_REVISION_MISMATCH",
                            "Delegation policy revision mismatch on return (fail-closed).",
                        )

                    del_sources = {
                        str(r[0])
                        for r in conn.execute(
                            "SELECT source_id FROM delegation_sources "
                            "WHERE scope = ? AND root_run_id = ? AND parent_invocation_id = ? AND parent_call_id = ?",
                            (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                        ).fetchall()
                    }
                    child_session_sources = {
                        str(r[0])
                        for r in conn.execute(
                            "SELECT source_tool FROM taint_marks WHERE session_id = ?",
                            (str(child_sid),),
                        ).fetchall()
                    }
                    child_union = del_sources | child_session_sources

                    for src in sorted(child_union - del_sources):
                        conn.execute(
                            "INSERT OR IGNORE INTO delegation_sources "
                            "(scope, root_run_id, parent_invocation_id, parent_call_id, source_id) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id, src),
                        )

                    target_parent_sid = parent_session_id or str(rec_parent_sid)
                    parent_existing = {
                        str(r[0])
                        for r in conn.execute(
                            "SELECT source_tool FROM taint_marks WHERE session_id = ?",
                            (target_parent_sid,),
                        ).fetchall()
                    }
                    for src in sorted(child_union - parent_existing):
                        conn.execute(
                            "INSERT INTO taint_marks (session_id, source_tool, reason, taint_level, ts) "
                            "VALUES (?, ?, ?, 'UNTRUSTED', ?)",
                            (
                                target_parent_sid,
                                src,
                                f"Propagated on return from child {child_inv} (call {key.parent_call_id})",
                                now,
                            ),
                        )

                    merged_parent = parent_existing | child_union

                    # Propagate monotonically into explicit parent_delegation_key and any active ancestor delegations
                    if merged_parent:
                        if parent_delegation_key is not None:
                            for src in sorted(merged_parent):
                                conn.execute(
                                    "INSERT OR IGNORE INTO delegation_sources "
                                    "(scope, root_run_id, parent_invocation_id, parent_call_id, source_id) "
                                    "VALUES (?, ?, ?, ?, ?)",
                                    (
                                        parent_delegation_key.scope,
                                        parent_delegation_key.root_run_id,
                                        parent_delegation_key.parent_invocation_id,
                                        parent_delegation_key.parent_call_id,
                                        src,
                                    ),
                                )
                        anc_inv = parent_invocation_id
                        seen_inv = {anc_inv}
                        while anc_inv:
                            anc_row = conn.execute(
                                "SELECT scope, root_run_id, parent_invocation_id, parent_call_id, status "
                                "FROM delegations WHERE child_invocation_id = ?",
                                (anc_inv,),
                            ).fetchone()
                            if anc_row is None or str(anc_row[4]) not in ("PENDING", "BOUND"):
                                break
                            for src in sorted(merged_parent):
                                conn.execute(
                                    "INSERT OR IGNORE INTO delegation_sources "
                                    "(scope, root_run_id, parent_invocation_id, parent_call_id, source_id) "
                                    "VALUES (?, ?, ?, ?, ?)",
                                    (str(anc_row[0]), str(anc_row[1]), str(anc_row[2]), str(anc_row[3]), src),
                                )
                            next_inv = str(anc_row[2])
                            if next_inv in seen_inv:
                                break
                            seen_inv.add(next_inv)
                            anc_inv = next_inv

                    if parent_invocation_id and merged_parent:
                        for src in sorted(merged_parent):
                            conn.execute(
                                "INSERT INTO invocation_handoffs (invocation_id, source_tool, scope, session_id, seq) "
                                "VALUES (?, ?, ?, ?, 0) "
                                "ON CONFLICT(invocation_id, source_tool) DO UPDATE SET "
                                "scope = CASE WHEN excluded.scope != '' THEN excluded.scope ELSE invocation_handoffs.scope END, "
                                "session_id = CASE WHEN excluded.session_id != '' THEN excluded.session_id ELSE invocation_handoffs.session_id END",
                                (parent_invocation_id, src, key.scope, target_parent_sid),
                            )

                    # Checked SQLite transition: BOUND -> RETURNED in the same transaction
                    cur = conn.execute(
                        "UPDATE delegations SET status = 'RETURNED', updated_ts = ? "
                        "WHERE scope = ? AND root_run_id = ? AND parent_invocation_id = ? "
                        "AND parent_call_id = ? AND status = 'BOUND'",
                        (now, key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                    )
                    if cur.rowcount != 1:
                        raise RuntimeError("Checked SQLite transition BOUND -> RETURNED failed.")
                    conn.execute("COMMIT")
                    return (
                        True,
                        merged_parent,
                        "IFC_DELEGATION_RETURN_OK",
                        "Committed bidirectional delegation return trust.",
                    )
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            finally:
                conn.close()

    def abort_delegation(
        self, key: DelegationKey, propagate_ancestors: bool = True, reason: str = "delegation_aborted"
    ) -> list[str]:
        """Checked transition (PENDING/BOUND -> ABORTED) for this delegation, ancestors, and all active edges in root_run_id."""
        now = time.time()
        aborted_invs: list[str] = [key.parent_invocation_id]
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if propagate_ancestors:
                        # Abort ALL active (PENDING/BOUND) edges in the same (scope, root_run_id)
                        # so neither ancestors nor already-running siblings can publish after an abort.
                        rows = conn.execute(
                            "SELECT parent_invocation_id, child_invocation_id FROM delegations "
                            "WHERE scope = ? AND root_run_id = ? AND status IN ('PENDING', 'BOUND')",
                            (key.scope, key.root_run_id),
                        ).fetchall()
                        for pinv, cinv in rows:
                            if pinv and str(pinv) not in aborted_invs:
                                aborted_invs.append(str(pinv))
                            if cinv and str(cinv) not in aborted_invs:
                                aborted_invs.append(str(cinv))
                        conn.execute(
                            "UPDATE delegations SET status = 'ABORTED', updated_ts = ? "
                            "WHERE scope = ? AND root_run_id = ? AND status IN ('PENDING', 'BOUND')",
                            (now, key.scope, key.root_run_id),
                        )
                        if key.scope and key.root_run_id:
                            conn.execute(
                                "INSERT INTO strict_runs (scope, root_run_id, status, reason, updated_ts) "
                                "VALUES (?, ?, 'ABORTED', ?, ?) "
                                "ON CONFLICT(scope, root_run_id) DO UPDATE SET "
                                "status = 'ABORTED', reason = excluded.reason, updated_ts = excluded.updated_ts",
                                (key.scope, key.root_run_id, reason, now),
                            )
                    else:
                        conn.execute(
                            "UPDATE delegations SET status = 'ABORTED', updated_ts = ? "
                            "WHERE scope = ? AND root_run_id = ? AND parent_invocation_id = ? "
                            "AND parent_call_id = ? AND status IN ('PENDING', 'BOUND')",
                            (now, key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                        )
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            finally:
                conn.close()
        return aborted_invs

    # ------------------------------------------------------------------
    # v0.5.0 Strict Mode: Least-Privilege Delegation Tool Allowlist (#2)
    # ------------------------------------------------------------------


    @staticmethod
    def _assert_active_run_in_tx(
        conn: sqlite3.Connection, scope: str, root_run_id: str, owner_token: str = ""
    ) -> None:
        """Verify inside an open BEGIN IMMEDIATE write transaction that (scope, root_run_id) is ACTIVE for owner_token."""
        if not scope or not root_run_id:
            raise RunStateError(
                "IFC_RUN_NOT_ACTIVE",
                "Strict IFC run lacks scope or root_run_id inside authorization transaction (fail-closed).",
            )
        row = conn.execute(
            "SELECT status, owner_token FROM strict_runs WHERE scope = ? AND root_run_id = ?",
            (scope, root_run_id),
        ).fetchone()
        if row is None:
            raise RunStateError(
                "IFC_RUN_NOT_ACTIVE",
                "Strict IFC run has no durable ACTIVE run row (fail-closed).",
            )
        st, stored_owner = str(row[0] or ""), str(row[1] or "")
        if st == "ABORTED":
            raise RunStateError(
                "IFC_WORKFLOW_ABORTED",
                "Strict IFC run is durably ABORTED (fail-closed).",
            )
        if st == "COMPLETED":
            raise RunStateError(
                "IFC_RUN_COMPLETED",
                "Strict IFC run is already COMPLETED and cannot be resumed (fail-closed).",
            )
        if st != "ACTIVE":
            raise RunStateError(
                "IFC_RUN_NOT_ACTIVE",
                f"Strict IFC run is in non-active state '{st}' (fail-closed).",
            )
        if not owner_token or not stored_owner or not hmac.compare_digest(stored_owner, owner_token):
            raise RunStateError(
                "IFC_RUN_CLAIM_CONFLICT",
                "Strict IFC run owner claim mismatch; another run or interrupted process owns this run ID (fail-closed).",
            )

    def claim_run_active(self, scope: str, root_run_id: str, owner_token: str) -> tuple[bool, str]:
        """Atomically claim an exclusive single-use ACTIVE row for (scope, root_run_id, owner_token).

        Returns (True, 'ACTIVE') ONLY if this owner_token created the row or already holds the ACTIVE claim.
        Rejects pre-existing ACTIVE rows owned by a different owner_token (e.g., interrupted process or
        second Runner instance), terminal COMPLETED/ABORTED rows, or missing rows after insert.
        """
        if not scope or not root_run_id or not owner_token:
            return (False, "MISSING")
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    existing = conn.execute(
                        "SELECT status, owner_token FROM strict_runs WHERE scope = ? AND root_run_id = ?",
                        (scope, root_run_id),
                    ).fetchone()
                    if existing is not None:
                        ex_status, ex_owner = str(existing[0] or ""), str(existing[1] or "")
                        conn.execute("COMMIT")
                        if ex_status == "ACTIVE" and ex_owner and hmac.compare_digest(ex_owner, owner_token):
                            return (True, "ACTIVE")
                        if ex_status == "ACTIVE":
                            return (False, "ACTIVE_CONFLICT")
                        return (False, ex_status or "MISSING")
                    conn.execute(
                        "INSERT INTO strict_runs (scope, root_run_id, status, reason, updated_ts, owner_token) "
                        "VALUES (?, ?, 'ACTIVE', '', ?, ?)",
                        (scope, root_run_id, now, owner_token),
                    )
                    verify = conn.execute(
                        "SELECT status, owner_token FROM strict_runs WHERE scope = ? AND root_run_id = ?",
                        (scope, root_run_id),
                    ).fetchone()
                    if verify is None or str(verify[0]) != "ACTIVE" or not hmac.compare_digest(str(verify[1] or ""), owner_token):
                        conn.execute("ROLLBACK")
                        return (False, "MISSING")
                    conn.execute("COMMIT")
                    return (True, "ACTIVE")
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            finally:
                conn.close()

    def verify_run_claim(self, scope: str, root_run_id: str, owner_token: str) -> tuple[bool, str]:
        """Verify that (scope, root_run_id) is durably ACTIVE and owned by owner_token (missing fails closed)."""
        if not scope or not root_run_id:
            return (False, "MISSING")
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT status, owner_token FROM strict_runs WHERE scope = ? AND root_run_id = ?",
                    (scope, root_run_id),
                ).fetchone()
            finally:
                conn.close()
        if row is None:
            return (False, "MISSING")
        st, stored_owner = str(row[0] or ""), str(row[1] or "")
        if st != "ACTIVE":
            return (False, st or "MISSING")
        if not owner_token or not stored_owner or not hmac.compare_digest(stored_owner, owner_token):
            return (False, "OWNER_MISMATCH")
        return (True, "ACTIVE")

    def record_run_active(self, scope: str, root_run_id: str, owner_token: str = "") -> str:
        """Record a root run as ACTIVE if absent; never revives terminal runs or defaults missing rows to ACTIVE."""
        if not scope or not root_run_id:
            return ""
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    conn.execute(
                        "INSERT OR IGNORE INTO strict_runs (scope, root_run_id, status, reason, updated_ts, owner_token) "
                        "VALUES (?, ?, 'ACTIVE', '', ?, ?)",
                        (scope, root_run_id, now, owner_token),
                    )
                    row = conn.execute(
                        "SELECT status FROM strict_runs WHERE scope = ? AND root_run_id = ?",
                        (scope, root_run_id),
                    ).fetchone()
                    conn.execute("COMMIT")
                    return str(row[0]) if row else ""
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            finally:
                conn.close()

    def complete_run(self, scope: str, root_run_id: str, owner_token: str = "") -> None:
        """Transition an ACTIVE root run owned by owner_token to COMPLETED; never revives ABORTED or synthesizes missing runs."""
        if not scope or not root_run_id:
            return
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if owner_token:
                        conn.execute(
                            "UPDATE strict_runs SET status = 'COMPLETED', updated_ts = ? "
                            "WHERE scope = ? AND root_run_id = ? AND status = 'ACTIVE' AND owner_token = ?",
                            (now, scope, root_run_id, owner_token),
                        )
                    else:
                        conn.execute(
                            "UPDATE strict_runs SET status = 'COMPLETED', updated_ts = ? "
                            "WHERE scope = ? AND root_run_id = ? AND status = 'ACTIVE'",
                            (now, scope, root_run_id),
                        )
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            finally:
                conn.close()

    def get_run_state(self, scope: str, root_run_id: str) -> str | None:
        """Return durable run status ('ACTIVE', 'COMPLETED', 'ABORTED') or None."""
        if not scope or not root_run_id:
            return None
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT status FROM strict_runs WHERE scope = ? AND root_run_id = ?",
                    (scope, root_run_id),
                ).fetchone()
            finally:
                conn.close()
        return str(row[0]) if row else None

    def abort_claimed_run(
        self,
        scope: str,
        root_run_id: str,
        owner_token: str,
        reason: str = "run_aborted",
    ) -> tuple[bool, list[str]]:
        """Owner-only SQLite lifecycle abort: transitions ACTIVE -> ABORTED ONLY if owner_token matches.

        Separate from trusted administrative abort_run(); a rejected contender or wrong owner_token
        cannot modify an active owner's row or delegations.
        """
        if not scope or not root_run_id or not owner_token:
            return (False, [])
        now = time.time()
        aborted_invs: list[str] = []
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT status, owner_token, reason FROM strict_runs WHERE scope = ? AND root_run_id = ?",
                        (scope, root_run_id),
                    ).fetchone()
                    if row is None:
                        conn.execute("ROLLBACK")
                        return (False, [])
                    st, stored_owner, existing_reason = str(row[0] or ""), str(row[1] or ""), str(row[2] or "")
                    if not stored_owner or not hmac.compare_digest(stored_owner, owner_token):
                        conn.execute("ROLLBACK")
                        return (False, [])
                    if st not in ("ACTIVE", "ABORTED"):
                        conn.execute("ROLLBACK")
                        return (False, [])
                    rows = conn.execute(
                        "SELECT parent_invocation_id, child_invocation_id FROM delegations "
                        "WHERE scope = ? AND root_run_id = ? AND status IN ('PENDING', 'BOUND')",
                        (scope, root_run_id),
                    ).fetchall()
                    for pinv, cinv in rows:
                        if pinv and str(pinv) not in aborted_invs:
                            aborted_invs.append(str(pinv))
                        if cinv and str(cinv) not in aborted_invs:
                            aborted_invs.append(str(cinv))
                    conn.execute(
                        "UPDATE delegations SET status = 'ABORTED', updated_ts = ? "
                        "WHERE scope = ? AND root_run_id = ? AND status IN ('PENDING', 'BOUND')",
                        (now, scope, root_run_id),
                    )
                    next_reason = reason if (st == "ACTIVE" or existing_reason in ("", "strict_abort")) else existing_reason
                    cur = conn.execute(
                        "UPDATE strict_runs SET status = 'ABORTED', reason = ?, updated_ts = ? "
                        "WHERE scope = ? AND root_run_id = ? AND status IN ('ACTIVE', 'ABORTED') AND owner_token = ?",
                        (next_reason, now, scope, root_run_id, owner_token),
                    )
                    if cur.rowcount != 1:
                        conn.execute("ROLLBACK")
                        return (False, [])
                    conn.execute("COMMIT")
                    return (True, aborted_invs)
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            finally:
                conn.close()

    def abort_run(self, scope: str, root_run_id: str, reason: str = "run_aborted") -> list[str]:
        """Trusted administrative / cross-instance durable abort for (scope, root_run_id) and its active delegations."""
        if not scope or not root_run_id:
            return []
        now = time.time()
        aborted_invs: list[str] = []
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    rows = conn.execute(
                        "SELECT parent_invocation_id, child_invocation_id FROM delegations "
                        "WHERE scope = ? AND root_run_id = ? AND status IN ('PENDING', 'BOUND')",
                        (scope, root_run_id),
                    ).fetchall()
                    for pinv, cinv in rows:
                        if pinv and str(pinv) not in aborted_invs:
                            aborted_invs.append(str(pinv))
                        if cinv and str(cinv) not in aborted_invs:
                            aborted_invs.append(str(cinv))
                    conn.execute(
                        "UPDATE delegations SET status = 'ABORTED', updated_ts = ? "
                        "WHERE scope = ? AND root_run_id = ? AND status IN ('PENDING', 'BOUND')",
                        (now, scope, root_run_id),
                    )
                    conn.execute(
                        "INSERT INTO strict_runs (scope, root_run_id, status, reason, updated_ts) "
                        "VALUES (?, ?, 'ABORTED', ?, ?) "
                        "ON CONFLICT(scope, root_run_id) DO UPDATE SET "
                        "status = 'ABORTED', reason = excluded.reason, updated_ts = excluded.updated_ts",
                        (scope, root_run_id, reason, now),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            finally:
                conn.close()
        return aborted_invs

    def get_delegation_tools(self, key: DelegationKey) -> set[str]:
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT registered_tool_id FROM delegation_tools "
                    "WHERE scope = ? AND root_run_id = ? AND parent_invocation_id = ? AND parent_call_id = ?",
                    (key.scope, key.root_run_id, key.parent_invocation_id, key.parent_call_id),
                ).fetchall()
            finally:
                conn.close()
        return {str(r[0]) for r in rows}

    def record_tool_authorization(
        self,
        scope: str,
        root_run_id: str,
        invocation_id: str,
        call_id: str,
        registered_tool_id: str,
        policy_revision: str,
        allowed: bool,
        rule_id: str,
        *,
        require_active_run: bool = False,
        owner_token: str = "",
    ) -> None:
        """Atomically persist a scoped tool authorization record; when require_active_run=True, verifies ACTIVE+owner inside the same write tx."""
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if require_active_run:
                        self._assert_active_run_in_tx(conn, scope, root_run_id, owner_token)
                    conn.execute(
                        "INSERT INTO tool_authorizations "
                        "(scope, root_run_id, invocation_id, call_id, registered_tool_id, "
                        "policy_revision, allowed, rule_id, ts) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            scope,
                            root_run_id,
                            invocation_id,
                            call_id,
                            registered_tool_id,
                            policy_revision,
                            int(allowed),
                            rule_id,
                            time.time(),
                        ),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # v0.5.0 Strict Mode: Managed Memory Provenance (Feature #3)
    # ------------------------------------------------------------------

    @staticmethod
    def _memory_digest(scope: str, namespace: str, key: str, version: int, payload_json: str) -> str:
        raw = f"{scope}|{namespace}|{key}|{version}|{payload_json}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _memory_auth_hmac(
        self,
        scope: str,
        namespace: str,
        key: str,
        version: int,
        payload_digest: str,
        sorted_sources: list[str],
    ) -> str:
        canonical = json.dumps(
            {
                "v": 1,
                "scope": scope,
                "namespace": namespace,
                "key": key,
                "version": int(version),
                "payload_digest": payload_digest,
                "sources": sorted_sources,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return self._sign(f"mem|{canonical}")

    def memory_write(
        self,
        scope: str,
        namespace: str,
        key: str,
        payload: Any,
        writer_session_id: str,
        writer_sources: Iterable[str] = (),
        carry_forward: bool = True,
        reset_audit_reason: str | None = None,
    ) -> MemoryEntry:
        """Atomically write a versioned payload, HMAC-authenticated metadata, and monotonic labels in one transaction."""
        if not scope or not namespace or not key:
            raise ValueError("scope, namespace, and key must be non-empty strings.")
        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    row = conn.execute(
                        "SELECT MAX(version) FROM memory_versions WHERE scope = ? AND namespace = ? AND key = ?",
                        (scope, namespace, key),
                    ).fetchone()
                    prev_version = int(row[0]) if row and row[0] is not None else 0
                    next_version = prev_version + 1

                    prev_sources: set[str] = set()
                    if carry_forward and prev_version > 0:
                        prev_row = conn.execute(
                            "SELECT digest, payload, auth_hmac FROM memory_versions "
                            "WHERE scope = ? AND namespace = ? AND key = ? AND version = ?",
                            (scope, namespace, key, prev_version),
                        ).fetchone()
                        if prev_row is None:
                            raise RuntimeError("Missing predecessor memory version metadata on overwrite (fail-closed).")
                        prev_digest, prev_payload_json, prev_hmac = (
                            str(prev_row[0] or ""),
                            str(prev_row[1]),
                            str(prev_row[2] or ""),
                        )
                        prev_sources_list = sorted(
                            str(r[0])
                            for r in conn.execute(
                                "SELECT source_id FROM memory_sources "
                                "WHERE scope = ? AND namespace = ? AND key = ? AND version = ? "
                                "ORDER BY source_id ASC",
                                (scope, namespace, key, prev_version),
                            ).fetchall()
                        )
                        exp_prev_digest = self._memory_digest(
                            scope, namespace, key, prev_version, prev_payload_json
                        )
                        exp_prev_hmac = self._memory_auth_hmac(
                            scope, namespace, key, prev_version, exp_prev_digest, prev_sources_list
                        )
                        if (
                            not prev_digest
                            or not hmac.compare_digest(prev_digest, exp_prev_digest)
                            or not prev_hmac
                            or not hmac.compare_digest(prev_hmac, exp_prev_hmac)
                        ):
                            raise RuntimeError(
                                "Refused ordinary overwrite of unsigned or unverifiable predecessor memory version (fail-closed)."
                            )
                        prev_sources = set(prev_sources_list)

                    writer_db_sources = {
                        str(r[0])
                        for r in conn.execute(
                            "SELECT source_tool FROM taint_marks WHERE session_id = ?",
                            (writer_session_id,),
                        ).fetchall()
                    }
                    all_sources = sorted(
                        prev_sources | writer_db_sources | {str(s) for s in writer_sources if s}
                    )
                    digest = self._memory_digest(scope, namespace, key, next_version, payload_json)
                    auth_hmac = self._memory_auth_hmac(scope, namespace, key, next_version, digest, all_sources)
                    conn.execute(
                        "INSERT INTO memory_versions (scope, namespace, key, version, digest, payload, ts, auth_hmac) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (scope, namespace, key, next_version, digest, payload_json, now, auth_hmac),
                    )
                    for src in all_sources:
                        conn.execute(
                            "INSERT INTO memory_sources (scope, namespace, key, version, source_id) "
                            "VALUES (?, ?, ?, ?, ?)",
                            (scope, namespace, key, next_version, src),
                        )
                    if reset_audit_reason is not None:
                        if writer_session_id != "__trusted_host_reset__" or carry_forward:
                            raise ValueError(
                                "reset_audit_reason is only permitted for trusted host label resets."
                            )
                        conn.execute(
                            "INSERT INTO memory_resets (scope, namespace, key, version, trusted_reason, ts) "
                            "VALUES (?, ?, ?, ?, ?, ?)",
                            (scope, namespace, key, next_version, reset_audit_reason, now),
                        )
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            finally:
                conn.close()
        return MemoryEntry(
            scope=scope,
            namespace=namespace,
            key=key,
            version=next_version,
            digest=digest,
            payload=payload,
            sources=tuple(all_sources),
        )

    def memory_read(
        self,
        scope: str,
        namespace: str,
        key: str,
        reader_session_id: str,
        version: int | None = None,
        strict: bool = True,
        reader_invocation_id: str = "",
        reader_delegation_key: DelegationKey | None = None,
    ) -> MemoryReadResult:
        """Read a scope+version-bound memory entry, verify HMAC over payload+labels, and commit reader taint before returning."""
        if not scope or not namespace or not key:
            return MemoryReadResult(
                allowed=False,
                found=False,
                rule_id="IFC_MEMORY_INVALID_KEY",
                reason="Missing scope, namespace, or key for managed memory read.",
            )
        now = time.time()
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    if version is None:
                        row = conn.execute(
                            "SELECT version, digest, payload, auth_hmac FROM memory_versions "
                            "WHERE scope = ? AND namespace = ? AND key = ? "
                            "ORDER BY version DESC LIMIT 1",
                            (scope, namespace, key),
                        ).fetchone()
                    else:
                        row = conn.execute(
                            "SELECT version, digest, payload, auth_hmac FROM memory_versions "
                            "WHERE scope = ? AND namespace = ? AND key = ? AND version = ?",
                            (scope, namespace, key, int(version)),
                        ).fetchone()
                    if row is None:
                        conn.execute("ROLLBACK")
                        return MemoryReadResult(
                            allowed=True,
                            found=False,
                            rule_id="IFC_MEMORY_NOT_FOUND",
                            reason="No managed memory entry found for scope/namespace/key/version.",
                        )
                    ver, stored_digest, payload_json, stored_hmac = (
                        int(row[0]),
                        str(row[1] or ""),
                        str(row[2]),
                        str(row[3] or ""),
                    )
                    expected_digest = self._memory_digest(scope, namespace, key, ver, payload_json)
                    if strict and (not stored_digest or not hmac.compare_digest(stored_digest, expected_digest)):
                        conn.execute("ROLLBACK")
                        return MemoryReadResult(
                            allowed=False,
                            found=True,
                            version=ver,
                            digest=stored_digest,
                            rule_id="IFC_MEMORY_DIGEST_MISMATCH",
                            reason="Managed memory digest mismatch or missing metadata (fail-closed).",
                        )
                    sources_list = sorted(
                        str(r[0])
                        for r in conn.execute(
                            "SELECT source_id FROM memory_sources "
                            "WHERE scope = ? AND namespace = ? AND key = ? AND version = ? "
                            "ORDER BY source_id ASC",
                            (scope, namespace, key, ver),
                        ).fetchall()
                    )
                    # Verify HMAC authenticating (scope, namespace, key, version, digest, sorted_sources).
                    # Distinguishes an authenticated empty label set from missing/unsigned/tampered metadata!
                    expected_hmac = self._memory_auth_hmac(
                        scope, namespace, key, ver, expected_digest, sources_list
                    )
                    if strict and (not stored_hmac or not hmac.compare_digest(stored_hmac, expected_hmac)):
                        conn.execute("ROLLBACK")
                        return MemoryReadResult(
                            allowed=False,
                            found=True,
                            version=ver,
                            digest=stored_digest,
                            rule_id="IFC_MEMORY_HMAC_MISMATCH",
                            reason="Managed memory row is unsigned, missing metadata, or label/payload HMAC failed (fail-closed).",
                        )
                    try:
                        decoded_payload = json.loads(payload_json)
                    except Exception:
                        conn.execute("ROLLBACK")
                        return MemoryReadResult(
                            allowed=False,
                            found=True,
                            version=ver,
                            digest=stored_digest,
                            rule_id="IFC_MEMORY_CORRUPT_PAYLOAD",
                            reason="Managed memory payload could not be decoded (fail-closed).",
                        )
                    sources = tuple(sources_list)
                    if sources:
                        existing_reader = {
                            str(r[0])
                            for r in conn.execute(
                                "SELECT source_tool FROM taint_marks WHERE session_id = ?",
                                (reader_session_id,),
                            ).fetchall()
                        }
                        for src in sources:
                            if src not in existing_reader:
                                conn.execute(
                                    "INSERT INTO taint_marks (session_id, source_tool, reason, taint_level, ts) "
                                    "VALUES (?, ?, ?, 'UNTRUSTED', ?)",
                                    (
                                        reader_session_id,
                                        src,
                                        f"Propagated from managed memory {namespace}/{key}@v{ver}",
                                        now,
                                    ),
                                )
                        if reader_delegation_key is not None:
                            for src in sources:
                                conn.execute(
                                    "INSERT OR IGNORE INTO delegation_sources "
                                    "(scope, root_run_id, parent_invocation_id, parent_call_id, source_id) "
                                    "VALUES (?, ?, ?, ?, ?)",
                                    (
                                        reader_delegation_key.scope,
                                        reader_delegation_key.root_run_id,
                                        reader_delegation_key.parent_invocation_id,
                                        reader_delegation_key.parent_call_id,
                                        src,
                                    ),
                                )
                        if reader_invocation_id:
                            for src in sources:
                                conn.execute(
                                    "INSERT INTO invocation_handoffs (invocation_id, source_tool, scope, session_id, seq) "
                                    "VALUES (?, ?, ?, ?, 0) "
                                    "ON CONFLICT(invocation_id, source_tool) DO UPDATE SET "
                                    "scope = CASE WHEN excluded.scope != '' THEN excluded.scope ELSE invocation_handoffs.scope END, "
                                    "session_id = CASE WHEN excluded.session_id != '' THEN excluded.session_id ELSE invocation_handoffs.session_id END",
                                    (reader_invocation_id, src, scope, reader_session_id),
                                )
                    conn.execute("COMMIT")
                except Exception as exc:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    if strict:
                        return MemoryReadResult(
                            allowed=False,
                            found=True,
                            rule_id="IFC_MEMORY_COMMIT_FAIL",
                            reason=f"Failed to commit reader provenance on memory read (fail-closed): {exc}",
                        )
                    raise
            finally:
                conn.close()
        return MemoryReadResult(
            allowed=True,
            found=True,
            value=decoded_payload,
            version=ver,
            digest=stored_digest,
            sources=sources,
            rule_id="IFC_MEMORY_ALLOW",
            reason="Managed memory read verified and provenance committed.",
        )

    def memory_reset_label(
        self,
        scope: str,
        namespace: str,
        key: str,
        payload: Any,
        trusted_reason: str = "explicit_host_reset",
    ) -> MemoryEntry:
        """Explicit trusted host-only declassification that atomically commits clean version, HMAC, and audit reason."""
        if not trusted_reason or not trusted_reason.strip():
            raise ValueError("Explicit trusted_reason is required for host label reset.")
        reason_clean = trusted_reason.strip()
        return self.memory_write(
            scope=scope,
            namespace=namespace,
            key=key,
            payload=payload,
            writer_session_id="__trusted_host_reset__",
            writer_sources=(),
            carry_forward=False,
            reset_audit_reason=reason_clean,
        )

    def get_memory_resets(self, scope: str, namespace: str, key: str) -> list[dict[str, Any]]:
        """Return durable host reset audit records for (scope, namespace, key)."""
        with self._lock:
            conn = self._connect()
            try:
                rows = conn.execute(
                    "SELECT version, trusted_reason, ts FROM memory_resets "
                    "WHERE scope = ? AND namespace = ? AND key = ? ORDER BY id ASC",
                    (scope, namespace, key),
                ).fetchall()
            finally:
                conn.close()
        return [{"version": int(r[0]), "trusted_reason": str(r[1]), "ts": float(r[2])} for r in rows]

    def sign_action_completion(
        self,
        *,
        receipt_type: str,
        scope: str,
        root_run_id: str,
        invocation_id: str,
        call_id: str,
        registered_tool_id: str,
        policy_revision: str,
        parent_invocation_id: str,
        parent_call_id: str,
        status: str,
        rule_id: str,
        confirmation_code: str,
        external_ref: str,
    ) -> str:
        """Compute domain-separated HMAC-SHA256 over canonical action completion fields (no raw payloads)."""
        canonical = json.dumps(
            {
                "receipt_type": receipt_type,
                "scope": scope,
                "root_run_id": root_run_id,
                "invocation_id": invocation_id,
                "call_id": call_id,
                "registered_tool_id": registered_tool_id,
                "policy_revision": policy_revision,
                "parent_invocation_id": parent_invocation_id,
                "parent_call_id": parent_call_id,
                "status": status,
                "rule_id": rule_id,
                "confirmation_code": confirmation_code,
                "external_ref": external_ref,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return self._sign(f"{receipt_type}|{canonical}")

    def get_strict_run_status(self, *, scope: str, root_run_id: str) -> str:
        """Return durable strict_runs status ('ACTIVE', 'COMPLETED', 'ABORTED') or '' if absent."""
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT status FROM strict_runs WHERE scope = ? AND root_run_id = ?",
                    (scope, root_run_id),
                ).fetchone()
            finally:
                conn.close()
        return str(row[0]) if row else ""

    def _record_action_completion(
        self,
        *,
        receipt_type: str,
        scope: str,
        root_run_id: str,
        invocation_id: str,
        call_id: str,
        registered_tool_id: str,
        policy_revision: str,
        parent_invocation_id: str,
        parent_call_id: str,
        status: str,
        rule_id: str,
        confirmation_code: str,
        external_ref: str,
        owner_token: str = "",
    ) -> Any:
        """Internal atomic completion writer deriving invariants from verdict (never caller flags) with explicit terminal transitions."""
        from .completion import ActionCompletionRecord

        if status not in ("SUCCEEDED", "DENIED", "FAILED", "UNKNOWN"):
            raise RunStateError("IFC_INVALID_COMPLETION_STATUS", f"Unsupported completion status: {status}")

        ts = time.time()
        receipt_hmac = self.sign_action_completion(
            receipt_type=receipt_type,
            scope=scope,
            root_run_id=root_run_id,
            invocation_id=invocation_id,
            call_id=call_id,
            registered_tool_id=registered_tool_id,
            policy_revision=policy_revision,
            parent_invocation_id=parent_invocation_id,
            parent_call_id=parent_call_id,
            status=status,
            rule_id=rule_id,
            confirmation_code=confirmation_code,
            external_ref=external_ref,
        )
        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN IMMEDIATE")
                try:
                    # Derive invariants strictly from status == "SUCCEEDED" (never a caller flag)
                    if status == "SUCCEEDED":
                        if parent_invocation_id or parent_call_id or invocation_id != root_run_id:
                            raise RunStateError(
                                "IFC_DELEGATED_COMPLETION_UNSUPPORTED",
                                "v1 SUCCEEDED completion receipts are restricted to root-invocation actions.",
                            )
                        self._assert_active_run_in_tx(conn, scope, root_run_id, owner_token)
                        auth_rows = conn.execute(
                            "SELECT allowed FROM tool_authorizations "
                            "WHERE scope = ? AND root_run_id = ? AND invocation_id = ? AND call_id = ? "
                            "AND registered_tool_id = ? AND policy_revision = ?",
                            (scope, root_run_id, invocation_id, call_id, registered_tool_id, policy_revision),
                        ).fetchall()
                        vals = [int(r[0]) for r in auth_rows]
                        if not (any(v == 1 for v in vals) and not any(v == 0 for v in vals)):
                            raise RunStateError(
                                "IFC_COMPLETION_UNGRANTED",
                                "Cannot record SUCCEEDED completion without a granted tool_authorizations row.",
                            )

                    existing = conn.execute(
                        "SELECT receipt_type, registered_tool_id, policy_revision, parent_invocation_id, "
                        "parent_call_id, status, rule_id, confirmation_code, external_ref, receipt_hmac, ts "
                        "FROM action_completions "
                        "WHERE scope = ? AND root_run_id = ? AND invocation_id = ? AND call_id = ?",
                        (scope, root_run_id, invocation_id, call_id),
                    ).fetchone()

                    if existing is not None:
                        same_tuple = (
                            str(existing[0]) == receipt_type
                            and str(existing[1]) == registered_tool_id
                            and str(existing[2]) == policy_revision
                            and str(existing[3]) == parent_invocation_id
                            and str(existing[4]) == parent_call_id
                            and str(existing[5]) == status
                            and str(existing[6]) == rule_id
                            and str(existing[7]) == confirmation_code
                            and str(existing[8]) == external_ref
                        )
                        if not same_tuple:
                            raise RunStateError(
                                "IFC_COMPLETION_CONFLICT",
                                f"Conflicting completion transition for call '{call_id}': "
                                f"existing={existing[5]!r}, new={status!r}.",
                            )
                        conn.execute("COMMIT")
                        return ActionCompletionRecord(
                            receipt_type=str(existing[0]),
                            scope=scope,
                            root_run_id=root_run_id,
                            invocation_id=invocation_id,
                            call_id=call_id,
                            registered_tool_id=str(existing[1]),
                            policy_revision=str(existing[2]),
                            parent_invocation_id=str(existing[3]),
                            parent_call_id=str(existing[4]),
                            status=str(existing[5]),
                            rule_id=str(existing[6]),
                            confirmation_code=str(existing[7]),
                            external_ref=str(existing[8]),
                            receipt_hmac=str(existing[9]),
                            ts=float(existing[10]),
                        )

                    conn.execute(
                        "INSERT INTO action_completions "
                        "(scope, root_run_id, invocation_id, call_id, receipt_type, "
                        "registered_tool_id, policy_revision, parent_invocation_id, parent_call_id, "
                        "status, rule_id, confirmation_code, external_ref, receipt_hmac, ts) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            scope,
                            root_run_id,
                            invocation_id,
                            call_id,
                            receipt_type,
                            registered_tool_id,
                            policy_revision,
                            parent_invocation_id,
                            parent_call_id,
                            status,
                            rule_id,
                            confirmation_code,
                            external_ref,
                            receipt_hmac,
                            ts,
                        ),
                    )
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            finally:
                conn.close()
        return ActionCompletionRecord(
            receipt_type=receipt_type,
            scope=scope,
            root_run_id=root_run_id,
            invocation_id=invocation_id,
            call_id=call_id,
            registered_tool_id=registered_tool_id,
            policy_revision=policy_revision,
            parent_invocation_id=parent_invocation_id,
            parent_call_id=parent_call_id,
            status=status,
            rule_id=rule_id,
            confirmation_code=confirmation_code,
            external_ref=external_ref,
            receipt_hmac=receipt_hmac,
            ts=ts,
        )

    def get_action_completion_snapshot(
        self,
        *,
        scope: str,
        root_run_id: str,
        invocation_id: str,
        call_id: str,
        registered_tool_id: str,
        policy_revision: str,
    ) -> tuple[Any, bool, str]:
        """Read completion receipt, authorization grant, and strict_runs status from one SQLite snapshot."""
        from .completion import ActionCompletionRecord

        with self._lock:
            conn = self._connect()
            try:
                conn.execute("BEGIN")
                try:
                    row = conn.execute(
                        "SELECT receipt_type, scope, root_run_id, invocation_id, call_id, "
                        "registered_tool_id, policy_revision, parent_invocation_id, parent_call_id, "
                        "status, rule_id, confirmation_code, external_ref, receipt_hmac, ts "
                        "FROM action_completions "
                        "WHERE scope = ? AND root_run_id = ? AND invocation_id = ? AND call_id = ?",
                        (scope, root_run_id, invocation_id, call_id),
                    ).fetchone()
                    auth_rows = conn.execute(
                        "SELECT allowed FROM tool_authorizations "
                        "WHERE scope = ? AND root_run_id = ? AND invocation_id = ? AND call_id = ? "
                        "AND registered_tool_id = ? AND policy_revision = ?",
                        (scope, root_run_id, invocation_id, call_id, registered_tool_id, policy_revision),
                    ).fetchall()
                    run_row = conn.execute(
                        "SELECT status FROM strict_runs WHERE scope = ? AND root_run_id = ?",
                        (scope, root_run_id),
                    ).fetchone()
                    conn.execute("COMMIT")
                except Exception:
                    try:
                        conn.execute("ROLLBACK")
                    except Exception:
                        pass
                    raise
            finally:
                conn.close()

        rec = None
        if row is not None:
            rec = ActionCompletionRecord(
                receipt_type=str(row[0]),
                scope=str(row[1]),
                root_run_id=str(row[2]),
                invocation_id=str(row[3]),
                call_id=str(row[4]),
                registered_tool_id=str(row[5]),
                policy_revision=str(row[6]),
                parent_invocation_id=str(row[7]),
                parent_call_id=str(row[8]),
                status=str(row[9]),
                rule_id=str(row[10]),
                confirmation_code=str(row[11]),
                external_ref=str(row[12]),
                receipt_hmac=str(row[13]),
                ts=float(row[14]),
            )
        vals = [int(r[0]) for r in auth_rows]
        auth_ok = bool(vals) and any(v == 1 for v in vals) and not any(v == 0 for v in vals)
        run_status = str(run_row[0]) if run_row else ""
        return rec, auth_ok, run_status
