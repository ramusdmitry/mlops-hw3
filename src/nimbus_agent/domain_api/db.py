"""PostgreSQL storage for the external NimbusDesk domain HTTP service (schema: domain)."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from typing import Any, Iterator

from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool


SCHEMA_SQL = """
CREATE SCHEMA IF NOT EXISTS domain;

CREATE TABLE IF NOT EXISTS domain.accounts (
    namespace TEXT NOT NULL DEFAULT 'default',
    tenant_id TEXT NOT NULL,
    name TEXT NOT NULL,
    plan TEXT NOT NULL,
    region TEXT NOT NULL,
    storage_used_gib INTEGER NOT NULL,
    storage_limit_gib INTEGER NOT NULL,
    PRIMARY KEY (namespace, tenant_id)
);

CREATE TABLE IF NOT EXISTS domain.service_statuses (
    namespace TEXT NOT NULL DEFAULT 'default',
    service_id TEXT NOT NULL,
    region TEXT NOT NULL,
    status TEXT NOT NULL,
    incident_id TEXT,
    description TEXT NOT NULL,
    PRIMARY KEY (namespace, service_id, region)
);

CREATE TABLE IF NOT EXISTS domain.tickets (
    namespace TEXT NOT NULL DEFAULT 'default',
    ticket_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    tenant_id TEXT NOT NULL,
    service_id TEXT NOT NULL,
    subject TEXT NOT NULL,
    description TEXT NOT NULL,
    priority TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (namespace, ticket_id)
);

CREATE TABLE IF NOT EXISTS domain.idempotency_records (
    namespace TEXT NOT NULL DEFAULT 'default',
    tenant_id TEXT NOT NULL,
    user_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    request_hash TEXT NOT NULL,
    ticket_id TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (namespace, tenant_id, user_id, idempotency_key)
);

CREATE TABLE IF NOT EXISTS domain.ticket_counters (
    namespace TEXT PRIMARY KEY,
    next_num INTEGER NOT NULL DEFAULT 1000
);
"""


def canonical_ticket_hash(
    user_id: str,
    tenant_id: str,
    service_id: str,
    subject: str,
    description: str,
    priority: str,
) -> str:
    payload = json.dumps(
        {
            "user_id": user_id,
            "tenant_id": tenant_id,
            "service_id": service_id,
            "subject": subject.strip(),
            "description": description.strip(),
            "priority": priority,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class DomainDB:
    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self.pool = ConnectionPool(
            conninfo=database_url,
            min_size=1,
            max_size=10,
            kwargs={"row_factory": dict_row},
            open=False,
        )

    def open(self) -> None:
        self.pool.open(wait=True)
        with self.connection() as conn:
            conn.execute(SCHEMA_SQL)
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

    def seed_from_state(
        self,
        state: dict[str, Any],
        namespace: str = "default",
        force_reset: bool = False,
    ) -> dict[str, int]:
        with self.connection() as conn:
            if force_reset:
                conn.execute("DELETE FROM domain.idempotency_records WHERE namespace = %s", (namespace,))
                conn.execute("DELETE FROM domain.tickets WHERE namespace = %s", (namespace,))
                conn.execute("DELETE FROM domain.service_statuses WHERE namespace = %s", (namespace,))
                conn.execute("DELETE FROM domain.accounts WHERE namespace = %s", (namespace,))
                conn.execute("DELETE FROM domain.ticket_counters WHERE namespace = %s", (namespace,))

            conn.execute(
                """
                INSERT INTO domain.ticket_counters (namespace, next_num)
                VALUES (%s, 1000)
                ON CONFLICT (namespace) DO NOTHING
                """,
                (namespace,),
            )

            accounts_inserted = 0
            for acc in state.get("accounts", []):
                cur = conn.execute(
                    """
                    INSERT INTO domain.accounts (
                        namespace, tenant_id, name, plan, region, storage_used_gib, storage_limit_gib
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (namespace, tenant_id) DO NOTHING
                    """,
                    (
                        namespace,
                        acc["tenant_id"],
                        acc["name"],
                        acc["plan"],
                        acc["region"],
                        acc["storage_used_gib"],
                        acc["storage_limit_gib"],
                    ),
                )
                accounts_inserted += cur.rowcount

            statuses_inserted = 0
            for st in state.get("service_statuses", []):
                cur = conn.execute(
                    """
                    INSERT INTO domain.service_statuses (
                        namespace, service_id, region, status, incident_id, description
                    )
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (namespace, service_id, region) DO NOTHING
                    """,
                    (
                        namespace,
                        st["service_id"],
                        st["region"],
                        st["status"],
                        st.get("incident_id"),
                        st["description"],
                    ),
                )
                statuses_inserted += cur.rowcount

            tickets_inserted = 0
            for t in state.get("tickets", []):
                cur = conn.execute(
                    """
                    INSERT INTO domain.tickets (
                        namespace, ticket_id, user_id, tenant_id, service_id,
                        subject, description, priority, status
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (namespace, ticket_id) DO NOTHING
                    """,
                    (
                        namespace,
                        t["ticket_id"],
                        t["user_id"],
                        t["tenant_id"],
                        t["service_id"],
                        t["subject"],
                        t["description"],
                        t["priority"],
                        t["status"],
                    ),
                )
                tickets_inserted += cur.rowcount

            conn.commit()
            return {
                "accounts_inserted": accounts_inserted,
                "statuses_inserted": statuses_inserted,
                "tickets_inserted": tickets_inserted,
            }

    def get_account(self, namespace: str, tenant_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            return conn.execute(
                """
                SELECT tenant_id, name, plan, region, storage_used_gib, storage_limit_gib
                FROM domain.accounts
                WHERE namespace = %s AND tenant_id = %s
                """,
                (namespace, tenant_id),
            ).fetchone()

    def get_service_status(
        self, namespace: str, service_id: str, region: str
    ) -> dict[str, Any] | None:
        with self.connection() as conn:
            return conn.execute(
                """
                SELECT service_id, region, status, incident_id, description
                FROM domain.service_statuses
                WHERE namespace = %s AND service_id = %s AND region = %s
                """,
                (namespace, service_id, region),
            ).fetchone()

    def get_ticket(self, namespace: str, ticket_id: str) -> dict[str, Any] | None:
        with self.connection() as conn:
            row = conn.execute(
                """
                SELECT ticket_id, user_id, tenant_id, service_id, subject,
                       description, priority, status, created_at
                FROM domain.tickets
                WHERE namespace = %s AND ticket_id = %s
                """,
                (namespace, ticket_id),
            ).fetchone()
            if row and row.get("created_at"):
                row["created_at"] = row["created_at"].isoformat()
            return row

    def list_tickets(
        self,
        namespace: str,
        tenant_id: str | None = None,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        query = """
            SELECT ticket_id, user_id, tenant_id, service_id, subject,
                   description, priority, status, created_at
            FROM domain.tickets
            WHERE namespace = %s
        """
        params: list[Any] = [namespace]
        if tenant_id is not None:
            query += " AND tenant_id = %s"
            params.append(tenant_id)
        if user_id is not None:
            query += " AND user_id = %s"
            params.append(user_id)
        query += " ORDER BY created_at ASC, ticket_id ASC"
        with self.connection() as conn:
            rows = conn.execute(query, tuple(params)).fetchall()
            for r in rows:
                if r.get("created_at"):
                    r["created_at"] = r["created_at"].isoformat()
            return rows

    def create_ticket_idempotent(
        self,
        namespace: str,
        user_id: str,
        tenant_id: str,
        service_id: str,
        subject: str,
        description: str,
        priority: str,
        idempotency_key: str,
    ) -> tuple[dict[str, Any], bool, bool]:
        """Create a ticket idempotently.

        Returns (ticket_dict, replayed, conflict).
        If conflict is True, the idempotency_key was previously used with different payload.
        """
        req_hash = canonical_ticket_hash(
            user_id=user_id,
            tenant_id=tenant_id,
            service_id=service_id,
            subject=subject,
            description=description,
            priority=priority,
        )
        with self.connection() as conn:
            conn.execute(
                """
                INSERT INTO domain.ticket_counters (namespace, next_num)
                VALUES (%s, 1000)
                ON CONFLICT (namespace) DO NOTHING
                """,
                (namespace,),
            )
            # Serialize the replay check and insert in the same transaction.
            conn.execute(
                "SELECT next_num FROM domain.ticket_counters WHERE namespace = %s FOR UPDATE",
                (namespace,),
            )
            existing = conn.execute(
                """
                SELECT request_hash, ticket_id
                FROM domain.idempotency_records
                WHERE namespace = %s AND tenant_id = %s AND user_id = %s AND idempotency_key = %s
                """,
                (namespace, tenant_id, user_id, idempotency_key),
            ).fetchone()

            if existing is not None:
                if existing["request_hash"] != req_hash:
                    return {}, False, True
                ticket = conn.execute(
                    """
                    SELECT ticket_id, user_id, tenant_id, service_id, subject,
                           description, priority, status, created_at
                    FROM domain.tickets
                    WHERE namespace = %s AND ticket_id = %s
                    """,
                    (namespace, existing["ticket_id"]),
                ).fetchone()
                if ticket and ticket.get("created_at"):
                    ticket["created_at"] = ticket["created_at"].isoformat()
                return ticket, True, False

            counter = conn.execute(
                """
                UPDATE domain.ticket_counters
                SET next_num = next_num + 1
                WHERE namespace = %s
                RETURNING next_num - 1 AS num
                """,
                (namespace,),
            ).fetchone()
            ticket_id = f"T{counter['num']}"

            ticket = conn.execute(
                """
                INSERT INTO domain.tickets (
                    namespace, ticket_id, user_id, tenant_id, service_id,
                    subject, description, priority, status
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, 'open')
                RETURNING ticket_id, user_id, tenant_id, service_id, subject,
                          description, priority, status, created_at
                """,
                (
                    namespace,
                    ticket_id,
                    user_id,
                    tenant_id,
                    service_id,
                    subject.strip(),
                    description.strip(),
                    priority,
                ),
            ).fetchone()

            conn.execute(
                """
                INSERT INTO domain.idempotency_records (
                    namespace, tenant_id, user_id, idempotency_key, request_hash, ticket_id
                )
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                (namespace, tenant_id, user_id, idempotency_key, req_hash, ticket_id),
            )
            conn.commit()
            if ticket and ticket.get("created_at"):
                ticket["created_at"] = ticket["created_at"].isoformat()
            return ticket, False, False
