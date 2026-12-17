"""PostgreSQL storage for the agent application (schema: agent)."""

from __future__ import annotations

import hashlib
import json
import uuid
from contextlib import contextmanager
from typing import Any, Iterator

from psycopg.errors import UniqueViolation
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


AGENT_SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS agent;

CREATE TABLE IF NOT EXISTS agent.conversations (
    namespace TEXT NOT NULL DEFAULT 'default',
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (namespace, user_id, session_id)
);

CREATE TABLE IF NOT EXISTS agent.messages (
    id BIGSERIAL PRIMARY KEY,
    namespace TEXT NOT NULL DEFAULT 'default',
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    request_id TEXT,
    is_final BOOLEAN NOT NULL DEFAULT TRUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_messages_session
    ON agent.messages (namespace, user_id, session_id, is_final, id);

CREATE TABLE IF NOT EXISTS agent.requests (
    request_id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL DEFAULT 'default',
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    idempotency_key TEXT,
    request_hash TEXT,
    status TEXT NOT NULL,
    config_name TEXT NOT NULL,
    config_version TEXT NOT NULL,
    trace_id TEXT,
    answer_text TEXT,
    sources_json JSONB,
    proposal_id TEXT,
    error_message TEXT,
    ttft_ms DOUBLE PRECISION,
    total_ms DOUBLE PRECISION,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cost_rub DOUBLE PRECISION DEFAULT 0.0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_one_running_request_per_session
    ON agent.requests (namespace, user_id, session_id)
    WHERE status = 'running';

CREATE UNIQUE INDEX IF NOT EXISTS idx_agent_request_idempotency
    ON agent.requests (namespace, user_id, session_id, idempotency_key)
    WHERE idempotency_key IS NOT NULL;

CREATE TABLE IF NOT EXISTS agent.memories (
    memory_id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL DEFAULT 'default',
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    memory_key TEXT NOT NULL,
    value TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    is_deleted BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (namespace, user_id, memory_key)
);

CREATE TABLE IF NOT EXISTS agent.ticket_proposals (
    proposal_id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL DEFAULT 'default',
    session_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    service_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    priority TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    confirmed_ticket_id TEXT,
    confirm_idempotency_key TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_proposals_session
    ON agent.ticket_proposals (namespace, user_id, session_id, created_at DESC);

CREATE TABLE IF NOT EXISTS agent.knowledge_documents (
    namespace TEXT NOT NULL DEFAULT 'default',
    document_id TEXT NOT NULL,
    version INTEGER NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    scope TEXT NOT NULL,
    tenant_id TEXT,
    status TEXT NOT NULL,
    source_kind TEXT NOT NULL DEFAULT 'manual',
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (namespace, document_id, version)
);

CREATE TABLE IF NOT EXISTS agent.trace_records (
    trace_id TEXT PRIMARY KEY,
    request_id TEXT NOT NULL,
    namespace TEXT NOT NULL DEFAULT 'default',
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    config_version TEXT NOT NULL,
    trace_json JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
"""


def compute_hash(payload: dict[str, Any]) -> str:
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()


class ConcurrentSessionError(Exception):
    """Raised when another request is already running for the same conversation."""


class IdempotencyConflictError(Exception):
    """Raised when an idempotency_key is reused with different content."""


class AgentDB:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self.pool = ConnectionPool(
            conninfo=database_url,
            min_size=1,
            max_size=16,
            kwargs={"row_factory": dict_row},
            open=False,
        )

    def open(self, *, recover_interrupted: bool = False) -> None:
        self.pool.open(wait=True)
        with self.connection() as conn:
            conn.execute(AGENT_SCHEMA_SQL)
            if not recover_interrupted:
                return
            # Clean up any stale 'running' rows left behind by an abrupt container restart
            conn.execute(
                """
                UPDATE agent.requests
                SET status = 'failed',
                    error_message = COALESCE(error_message, 'Interrupted by application restart'),
                    updated_at = NOW()
                WHERE status = 'running'
                """
            )
            conn.commit()

    def close(self) -> None:
        self.pool.close()

    @contextmanager
    def connection(self) -> Iterator[Any]:
        with self.pool.connection() as conn:
            yield conn

    def ping(self) -> bool:
        with self.connection() as conn:
            row = conn.execute("SELECT 1 AS ok").fetchone()
            return bool(row and row["ok"] == 1)

    # --- Namespace isolation reset ---

    def reset_namespace(self, namespace: str) -> None:
        with self.connection() as conn:
            conn.execute("DELETE FROM agent.messages WHERE namespace = %s", (namespace,))
            conn.execute("DELETE FROM agent.requests WHERE namespace = %s", (namespace,))
            conn.execute("DELETE FROM agent.conversations WHERE namespace = %s", (namespace,))
            conn.execute("DELETE FROM agent.memories WHERE namespace = %s", (namespace,))
            conn.execute("DELETE FROM agent.ticket_proposals WHERE namespace = %s", (namespace,))
            conn.execute("DELETE FROM agent.trace_records WHERE namespace = %s", (namespace,))
            conn.execute("DELETE FROM agent.knowledge_documents WHERE namespace = %s", (namespace,))
            conn.commit()

    # --- Conversations & Messages ---

    def ensure_conversation(
        self, namespace: str, session_id: str, user_id: str, tenant_id: str
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO agent.conversations (namespace, session_id, user_id, tenant_id)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (namespace, user_id, session_id)
                DO UPDATE SET updated_at = NOW()
                """,
                (namespace, session_id, user_id, tenant_id),
            )
            conn.commit()

    def add_message(
        self,
        namespace: str,
        session_id: str,
        user_id: str,
        tenant_id: str,
        role: str,
        content: str,
        request_id: str | None = None,
        is_final: bool = True,
    ) -> int:
        with self.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO agent.messages (
                    namespace, session_id, user_id, tenant_id, role, content, request_id, is_final
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING id
                """,
                (namespace, session_id, user_id, tenant_id, role, content, request_id, is_final),
            ).fetchone()
            conn.commit()
            return int(row["id"])

    def get_conversation_history(
        self,
        namespace: str,
        session_id: str,
        user_id: str,
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT id, role, content, request_id, is_final, created_at
                FROM agent.messages
                WHERE namespace = %s AND user_id = %s AND session_id = %s AND is_final = TRUE
                ORDER BY id DESC
                LIMIT %s
                """,
                (namespace, user_id, session_id, limit),
            ).fetchall()
            rows.reverse()
            for r in rows:
                if r.get("created_at"):
                    r["created_at"] = r["created_at"].isoformat()
            return rows

    # --- Requests, Concurrency Lock & Request Idempotency ---

    def check_idempotent_request(
        self,
        namespace: str,
        session_id: str,
        user_id: str,
        idempotency_key: str,
        request_hash: str,
    ) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM agent.requests
                WHERE namespace = %s AND user_id = %s AND session_id = %s AND idempotency_key = %s
                """,
                (namespace, user_id, session_id, idempotency_key),
            ).fetchone()
            if row is None:
                return None
            if row["request_hash"] != request_hash:
                raise IdempotencyConflictError(
                    "Idempotency-Key was already used with a different message payload"
                )
            return row

    def create_running_request(
        self,
        request_id: str,
        namespace: str,
        session_id: str,
        user_id: str,
        tenant_id: str,
        config_name: str,
        config_version: str,
        trace_id: str | None = None,
        idempotency_key: str | None = None,
        request_hash: str | None = None,
    ) -> None:
        with self.connection() as conn:
            try:
                conn.execute(
                    """
                    INSERT INTO agent.requests (
                        request_id, namespace, session_id, user_id, tenant_id,
                        idempotency_key, request_hash, status, config_name, config_version, trace_id
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, 'running', %s, %s, %s)
                    """,
                    (
                        request_id,
                        namespace,
                        session_id,
                        user_id,
                        tenant_id,
                        idempotency_key,
                        request_hash,
                        config_name,
                        config_version,
                        trace_id,
                    ),
                )
                conn.commit()
            except UniqueViolation as exc:
                conn.rollback()
                constraint = getattr(getattr(exc, "diag", None), "constraint_name", "") or ""
                if "idx_agent_request_idempotency" in constraint:
                    raise IdempotencyConflictError(
                        "Concurrent duplicate request with the same Idempotency-Key"
                    ) from exc
                raise ConcurrentSessionError(
                    "Another request is currently running for this conversation"
                ) from exc

    def finalize_request(
        self,
        request_id: str,
        status: str,
        trace_id: str | None = None,
        answer_text: str | None = None,
        sources: list[dict[str, Any]] | None = None,
        proposal_id: str | None = None,
        error_message: str | None = None,
        ttft_ms: float | None = None,
        total_ms: float | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cost_rub: float = 0.0,
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE agent.requests
                SET status = %s,
                    trace_id = COALESCE(%s, trace_id),
                    answer_text = %s,
                    sources_json = %s::jsonb,
                    proposal_id = COALESCE(%s, proposal_id),
                    error_message = %s,
                    ttft_ms = %s,
                    total_ms = %s,
                    input_tokens = %s,
                    output_tokens = %s,
                    cost_rub = %s,
                    updated_at = NOW()
                WHERE request_id = %s
                """,
                (
                    status,
                    trace_id,
                    answer_text,
                    json.dumps(sources or [], ensure_ascii=False),
                    proposal_id,
                    error_message,
                    ttft_ms,
                    total_ms,
                    input_tokens,
                    output_tokens,
                    cost_rub,
                    request_id,
                ),
            )
            conn.commit()

    def get_request(self, request_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM agent.requests WHERE request_id = %s", (request_id,)
            ).fetchone()
            if row:
                for k in ("created_at", "updated_at"):
                    if row.get(k):
                        row[k] = row[k].isoformat()
            return row

    # --- Long-term Memories (Source of Truth) ---

    def upsert_memory(
        self,
        namespace: str,
        user_id: str,
        tenant_id: str,
        memory_key: str,
        value: str,
    ) -> dict[str, Any]:
        with self.connection() as conn:
            row = conn.execute(
                """
                INSERT INTO agent.memories (
                    memory_id, namespace, user_id, tenant_id, memory_key, value
                ) VALUES (%s, %s, %s, %s, %s, %s)
                ON CONFLICT (namespace, user_id, memory_key) DO UPDATE
                SET value = EXCLUDED.value, version = agent.memories.version + 1,
                    is_deleted = FALSE, updated_at = NOW()
                RETURNING *
                """,
                (str(uuid.uuid4()), namespace, user_id, tenant_id, memory_key, value),
            ).fetchone()
            conn.commit()
            return self._serialize_row(row)

    def delete_memory(
        self,
        namespace: str,
        user_id: str,
        memory_key: str,
    ) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                """
                UPDATE agent.memories
                SET is_deleted = TRUE,
                    version = version + 1,
                    updated_at = NOW()
                WHERE namespace = %s AND user_id = %s AND memory_key = %s
                RETURNING *
                """,
                (namespace, user_id, memory_key),
            ).fetchone()
            conn.commit()
            return self._serialize_row(row) if row else None

    def get_memories_by_ids(
        self,
        namespace: str,
        user_id: str,
        memory_ids: list[str],
    ) -> dict[str, dict[str, Any]]:
        if not memory_ids:
            return {}
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT *
                FROM agent.memories
                WHERE namespace = %s AND user_id = %s AND memory_id = ANY(%s)
                """,
                (namespace, user_id, memory_ids),
            ).fetchall()
            return {r["memory_id"]: self._serialize_row(r) for r in rows}

    def list_active_memories(
        self,
        namespace: str,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM agent.memories WHERE namespace = %s AND is_deleted = FALSE"
        params: list[Any] = [namespace]
        if user_id is not None:
            query += " AND user_id = %s"
            params.append(user_id)
        query += " ORDER BY updated_at DESC"
        with self.connection() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
            return [self._serialize_row(r) for r in rows]

    # --- Ticket Proposals ---

    def create_proposal(
        self,
        namespace: str,
        session_id: str,
        user_id: str,
        tenant_id: str,
        service_id: str,
        subject: str,
        description: str,
        priority: str,
    ) -> dict[str, Any]:
        proposal_id = f"prop-{uuid.uuid4().hex[:12]}"
        content_hash = compute_hash(
            {
                "user_id": user_id,
                "tenant_id": tenant_id,
                "service_id": service_id,
                "subject": subject.strip(),
                "description": description.strip(),
                "priority": priority,
            }
        )
        with self.connection() as conn:
            conn.execute(
                """
                UPDATE agent.ticket_proposals
                SET status = 'superseded', updated_at = NOW()
                WHERE namespace = %s AND user_id = %s AND session_id = %s AND status = 'pending'
                """,
                (namespace, user_id, session_id),
            )
            row = conn.execute(
                """
                INSERT INTO agent.ticket_proposals (
                    proposal_id, namespace, session_id, user_id, tenant_id,
                    service_id, subject, description, priority, content_hash, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'pending')
                RETURNING *
                """,
                (
                    proposal_id,
                    namespace,
                    session_id,
                    user_id,
                    tenant_id,
                    service_id,
                    subject.strip(),
                    description.strip(),
                    priority,
                    content_hash,
                ),
            ).fetchone()
            conn.commit()
            return self._serialize_row(row)

    def get_proposal(self, proposal_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM agent.ticket_proposals WHERE proposal_id = %s",
                (proposal_id,),
            ).fetchone()
            return self._serialize_row(row) if row else None

    def get_latest_proposal(
        self, namespace: str, session_id: str, user_id: str
    ) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM agent.ticket_proposals
                WHERE namespace = %s AND user_id = %s AND session_id = %s
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (namespace, user_id, session_id),
            ).fetchone()
            return self._serialize_row(row) if row else None

    def reserve_confirmation(self, proposal: dict[str, Any], key: str) -> bool:
        """Bind the first confirmation before sending a write that can lose its response."""
        with self.connection() as conn:
            # Serialize only reservations for this owner/key, including across workers.
            # Unlike a uniqueness migration, this also tolerates legacy duplicate rows.
            scope = (proposal["namespace"], proposal["user_id"], key)
            conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (repr(scope),))
            if conn.execute(
                """
                SELECT 1 FROM agent.ticket_proposals
                WHERE namespace = %s AND user_id = %s AND confirm_idempotency_key = %s
                  AND proposal_id <> %s
                """,
                (*scope, proposal["proposal_id"]),
            ).fetchone():
                return False
            row = conn.execute(
                """
                UPDATE agent.ticket_proposals
                SET confirm_idempotency_key = %s, status = 'confirming', updated_at = NOW()
                WHERE proposal_id = %s AND content_hash = %s
                  AND status IN ('pending', 'confirming')
                  AND (confirm_idempotency_key IS NULL OR confirm_idempotency_key = %s)
                RETURNING proposal_id
                """,
                (key, proposal["proposal_id"], proposal["content_hash"], key),
            ).fetchone()
            return row is not None

    def mark_proposal_confirmed(
        self,
        proposal_id: str,
        ticket_id: str,
        confirm_idempotency_key: str,
    ) -> dict[str, Any]:
        with self.connection() as conn:
            row = conn.execute(
                """
                UPDATE agent.ticket_proposals
                SET status = 'confirmed',
                    confirmed_ticket_id = %s,
                    confirm_idempotency_key = %s,
                    updated_at = NOW()
                WHERE proposal_id = %s
                RETURNING *
                """,
                (ticket_id, confirm_idempotency_key, proposal_id),
            ).fetchone()
            conn.commit()
            return self._serialize_row(row)

    # --- Knowledge Documents ---

    def upsert_knowledge_document(self, namespace: str, doc: dict[str, Any]) -> None:
        with self.connection() as conn:
            if doc["status"] == "current":
                # A fixture reload must never downgrade a newer rule (even a private one).
                newer = conn.execute(
                    """
                    SELECT 1 FROM agent.knowledge_documents
                    WHERE namespace = %s AND document_id = %s AND version > %s
                    """,
                    (namespace, doc["document_id"], int(doc["version"])),
                ).fetchone()
                if newer:
                    return
                conn.execute(
                    """
                    UPDATE agent.knowledge_documents
                    SET status = 'obsolete', updated_at = NOW()
                    WHERE namespace = %s AND document_id = %s AND version <> %s AND status = 'current'
                    """,
                    (namespace, doc["document_id"], int(doc["version"])),
                )
            conn.execute(
                """
                INSERT INTO agent.knowledge_documents (
                    namespace, document_id, version, title, text, scope, tenant_id, status, source_kind
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (namespace, document_id, version)
                DO UPDATE SET
                    title = EXCLUDED.title,
                    text = EXCLUDED.text,
                    scope = EXCLUDED.scope,
                    tenant_id = EXCLUDED.tenant_id,
                    status = EXCLUDED.status,
                    source_kind = EXCLUDED.source_kind,
                    updated_at = NOW()
                """,
                (
                    namespace,
                    doc["document_id"],
                    int(doc["version"]),
                    doc["title"],
                    doc["text"],
                    doc["scope"],
                    doc.get("tenant_id"),
                    doc["status"],
                    doc.get("source_kind", "manual"),
                ),
            )
            conn.commit()

    def list_current_public_documents(self, namespace: str) -> list[dict[str, Any]]:
        with self.connection() as conn:
            rows = conn.execute(
                """
                SELECT namespace, document_id, version, title, text, scope, tenant_id, status, source_kind
                FROM agent.knowledge_documents
                WHERE namespace = %s AND status = 'current' AND scope = 'public'
                ORDER BY document_id ASC, version DESC
                """,
                (namespace,),
            ).fetchall()
            return list(rows)

    def count_knowledge_documents(self, namespace: str) -> dict[str, int]:
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total,
                    COUNT(*) FILTER (WHERE status = 'current') AS current_count,
                    COUNT(*) FILTER (WHERE status = 'obsolete') AS obsolete_count
                FROM agent.knowledge_documents
                WHERE namespace = %s
                """,
                (namespace,),
            ).fetchone()
            return {
                "total": int(row["total"]),
                "current": int(row["current_count"]),
                "obsolete": int(row["obsolete_count"]),
            }

    # --- Traces ---

    def save_trace_record(
        self,
        trace_id: str,
        request_id: str,
        namespace: str,
        user_id: str,
        tenant_id: str,
        config_version: str,
        trace_data: dict[str, Any],
    ) -> None:
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO agent.trace_records (
                    trace_id, request_id, namespace, user_id, tenant_id, config_version, trace_json
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb)
                ON CONFLICT (trace_id)
                DO UPDATE SET trace_json = EXCLUDED.trace_json
                """,
                (
                    trace_id,
                    request_id,
                    namespace,
                    user_id,
                    tenant_id,
                    config_version,
                    json.dumps(trace_data, ensure_ascii=False),
                ),
            )
            conn.commit()

    def get_trace_record(self, trace_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                "SELECT * FROM agent.trace_records WHERE trace_id = %s",
                (trace_id,),
            ).fetchone()
            if row:
                return self._serialize_row(row)
            return None

    @staticmethod
    def _serialize_row(row: dict[str, Any]) -> dict[str, Any]:
        out = dict(row)
        for k in ("created_at", "updated_at"):
            if out.get(k) is not None and hasattr(out[k], "isoformat"):
                out[k] = out[k].isoformat()
        return out
