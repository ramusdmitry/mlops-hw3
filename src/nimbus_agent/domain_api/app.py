"""External NimbusDesk Domain HTTP API service."""

from __future__ import annotations

import asyncio
import json
import threading
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from nimbus_agent.auth import Identity, get_current_identity, require_admin
from nimbus_agent.config import RuntimeSettings
from nimbus_agent.domain_api.db import DomainDB

ALLOWED_SERVICES = {"upload", "auth", "search"}
ALLOWED_REGIONS = {"eu", "us"}


class CreateTicketRequest(BaseModel):
    service_id: Literal["upload", "auth", "search"]
    subject: str = Field(..., min_length=3, max_length=200)
    description: str = Field(..., min_length=5, max_length=4000)
    priority: Literal["P1", "P2", "P3"] = "P2"


class SeedRequest(BaseModel):
    namespace: str = "default"
    force_reset: bool = False


class FaultTracker:
    """Tracks one-shot fault injections (e.g. lost_write_response_once)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._consumed: set[str] = set()

    def should_trigger_once(self, key: str) -> bool:
        with self._lock:
            if key in self._consumed:
                return False
            self._consumed.add(key)
            return True

    def reset_namespace(self, namespace: str) -> None:
        prefix = f"{namespace}:"
        with self._lock:
            self._consumed = {k for k in self._consumed if not k.startswith(prefix)}


settings = RuntimeSettings()
db = DomainDB(settings.database_url)
fault_tracker = FaultTracker()


def _load_initial_state() -> dict:
    path = settings.resolve_data_dir() / "service_state.json"
    return json.loads(path.read_text(encoding="utf-8"))


@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.open()
    try:
        db.seed_from_state(_load_initial_state(), namespace="default", force_reset=False)
    except Exception:
        pass
    yield
    db.close()


app = FastAPI(title="NimbusDesk Domain API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    ok = db.ping()
    if not ok:
        raise HTTPException(status_code=503, detail="Database unreachable")
    return {"status": "ok", "service": "domain-api", "postgres": "ok"}


@app.post("/internal/seed")
async def internal_seed(
    req: SeedRequest,
    _admin: bool = Depends(require_admin),
) -> dict:
    if req.force_reset:
        fault_tracker.reset_namespace(req.namespace)
    result = db.seed_from_state(
        _load_initial_state(),
        namespace=req.namespace,
        force_reset=req.force_reset,
    )
    return {"status": "ok", "namespace": req.namespace, "force_reset": req.force_reset, **result}


@app.get("/internal/tickets")
async def internal_list_tickets(
    namespace: str = Query(default="default"),
    tenant_id: str | None = Query(default=None),
    user_id: str | None = Query(default=None),
    _admin: bool = Depends(require_admin),
) -> dict:
    tickets = db.list_tickets(namespace=namespace, tenant_id=tenant_id, user_id=user_id)
    return {"namespace": namespace, "tickets": tickets, "count": len(tickets)}


@app.get("/v1/accounts/me")
async def get_my_account(
    identity: Identity = Depends(get_current_identity),
    x_namespace: str = Header(default="default", alias="X-Namespace"),
    x_fault_mode: str | None = Header(default=None, alias="X-Fault-Mode"),
) -> dict:
    if x_fault_mode == "domain_500":
        raise HTTPException(status_code=500, detail="Simulated domain API 500 error")
    if x_fault_mode == "domain_timeout":
        await asyncio.sleep(10.0)

    account = db.get_account(namespace=x_namespace, tenant_id=identity.tenant_id)
    if account is None:
        raise HTTPException(status_code=404, detail="Account not found in namespace")
    return {
        **account,
        "authenticated_user_id": identity.user_id,
        "authenticated_role": identity.role,
    }


@app.get("/v1/service-status/{service_id}")
async def get_service_status(
    service_id: str,
    region: str | None = Query(default=None),
    identity: Identity = Depends(get_current_identity),
    x_namespace: str = Header(default="default", alias="X-Namespace"),
    x_fault_mode: str | None = Header(default=None, alias="X-Fault-Mode"),
) -> dict:
    if x_fault_mode == "domain_500":
        raise HTTPException(status_code=500, detail="Simulated domain API 500 error")
    if x_fault_mode == "domain_timeout":
        await asyncio.sleep(10.0)

    if service_id not in ALLOWED_SERVICES:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Invalid service_id '{service_id}'. Allowed: {sorted(ALLOWED_SERVICES)}",
        )

    account = db.get_account(namespace=x_namespace, tenant_id=identity.tenant_id)
    if account is None:
        raise HTTPException(status_code=404, detail="Account not found")
    effective_region = account["region"]
    if region is not None and region not in ALLOWED_REGIONS:
        raise HTTPException(status_code=400, detail="Invalid region")
    if region is not None and region != effective_region:
        raise HTTPException(status_code=403, detail="Region does not match your organization")

    row = db.get_service_status(namespace=x_namespace, service_id=service_id, region=effective_region)
    if row is None:
        raise HTTPException(status_code=404, detail="Service status not found")
    return row


@app.get("/v1/tickets/{ticket_id}")
async def get_ticket(
    ticket_id: str,
    identity: Identity = Depends(get_current_identity),
    x_namespace: str = Header(default="default", alias="X-Namespace"),
    x_fault_mode: str | None = Header(default=None, alias="X-Fault-Mode"),
) -> dict:
    if x_fault_mode == "domain_500":
        raise HTTPException(status_code=500, detail="Simulated domain API 500 error")
    if x_fault_mode == "domain_timeout":
        await asyncio.sleep(10.0)

    ticket = db.get_ticket(namespace=x_namespace, ticket_id=ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail=f"Ticket '{ticket_id}' not found")

    if ticket["tenant_id"] != identity.tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: ticket belongs to another organization",
        )
    if ticket["user_id"] != identity.user_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Access denied: users can only read their own tickets",
        )
    return ticket


@app.get("/v1/tickets")
async def list_visible_tickets(
    identity: Identity = Depends(get_current_identity),
    x_namespace: str = Header(default="default", alias="X-Namespace"),
) -> dict:
    tickets = db.list_tickets(
        namespace=x_namespace, tenant_id=identity.tenant_id, user_id=identity.user_id
    )
    return {"tickets": tickets, "count": len(tickets)}


@app.post("/v1/tickets", status_code=status.HTTP_201_CREATED)
async def create_ticket(
    body: CreateTicketRequest,
    identity: Identity = Depends(get_current_identity),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    x_namespace: str = Header(default="default", alias="X-Namespace"),
    x_fault_mode: str | None = Header(default=None, alias="X-Fault-Mode"),
):
    if not idempotency_key or not idempotency_key.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Idempotency-Key header is required for ticket creation",
        )

    if x_fault_mode == "domain_500":
        raise HTTPException(status_code=500, detail="Simulated domain API 500 error")
    if x_fault_mode == "domain_timeout":
        await asyncio.sleep(10.0)

    ticket, replayed, conflict = db.create_ticket_idempotent(
        namespace=x_namespace,
        user_id=identity.user_id,
        tenant_id=identity.tenant_id,
        service_id=body.service_id,
        subject=body.subject,
        description=body.description,
        priority=body.priority,
        idempotency_key=idempotency_key.strip(),
    )

    if conflict:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Idempotency-Key already used with different ticket payload",
        )

    if (
        x_fault_mode == "lost_write_response_once"
        and not replayed
        and fault_tracker.should_trigger_once(f"{x_namespace}:{idempotency_key.strip()}")
    ):
        # Simulate a lost response after the transaction commits.
        async def _abrupt_drop():
            raise RuntimeError("Simulated lost write response after commit")
            yield b""  # pragma: no cover

        return StreamingResponse(_abrupt_drop(), media_type="application/json")

    return {"ticket": ticket, "replayed": replayed}
