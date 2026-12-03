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
