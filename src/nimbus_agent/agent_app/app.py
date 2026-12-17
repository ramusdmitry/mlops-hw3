"""Main FastAPI HTTP/SSE application for the NimbusDesk Support Agent."""

from __future__ import annotations

import json
import time
import uuid
from contextlib import asynccontextmanager
from typing import Any, Literal

import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, ValidationError
from qdrant_client import QdrantClient

from nimbus_agent.agent_app.agent import SupportAgentService
from nimbus_agent.agent_app.db import (
    AgentDB,
    ConcurrentSessionError,
    IdempotencyConflictError,
)
from nimbus_agent.agent_app.domain_client import DomainAPIClient, DomainAPIError
from nimbus_agent.agent_app.llm_client import create_llm_client
from nimbus_agent.agent_app.memory import MemoryService
from nimbus_agent.agent_app.rag import KnowledgeRAGService
from nimbus_agent.agent_app.tools import CreateTicketResult, ToolExecutor
from nimbus_agent.auth import (
    Identity,
    get_auth_registry,
    get_bearer_token,
    get_current_identity,
    require_admin,
)
from nimbus_agent.config import RuntimeSettings, load_agent_config
from nimbus_agent.embeddings import create_embedder
from nimbus_agent.observability import get_tracing_manager, sanitize_value


class ChatRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=16000)


class MemoryUpsertRequest(BaseModel):
    memory_key: str = Field(..., min_length=1, max_length=128)
    value: str = Field(..., min_length=1, max_length=2000)


class MemoryUpdateBody(BaseModel):
    value: str = Field(..., min_length=1, max_length=2000)


class SeedKnowledgeRequest(BaseModel):
    namespace: str = "default"
    documents: list[dict[str, Any]] | None = None


class UpdateDocumentRequest(BaseModel):
    namespace: str = "default"
    document_id: str
    version: int
    title: str
    text: str
    scope: Literal["public", "tenant", "operator"] = "public"
    tenant_id: str | None = None
    status: Literal["current", "obsolete"] = "current"
    source_kind: str = "manual"


class ResetNamespaceRequest(BaseModel):
    namespace: str
    allow_default: bool = False


class AppContainer:
    """Holds initialized runtime services for the agent application."""

    def __init__(self) -> None:
        self.settings = RuntimeSettings()
        self.config, self.system_prompt, self.manifest = load_agent_config(settings=self.settings)
        self.db = AgentDB(self.settings.database_url)
        self.qdrant = QdrantClient(
            url=self.settings.qdrant_url, timeout=5.0, check_compatibility=False
        )
        self.embedder = create_embedder(self.config, self.settings)
        self.rag = KnowledgeRAGService(self.db, self.qdrant, self.embedder, self.config)
        self.memory = MemoryService(self.db, self.qdrant, self.embedder, self.config)
        self.domain_client = DomainAPIClient(
            base_url=self.settings.domain_api_url,
            timeout_seconds=self.config.budgets.domain_api_timeout_seconds,
            max_retries=self.config.budgets.domain_api_max_retries,
        )
        self.tool_executor = ToolExecutor(self.db, self.rag, self.domain_client)
        self.llm_client = create_llm_client(self.config, api_key=self.settings.llm_api_key)
        self.tracing = get_tracing_manager(self.settings)
        self.agent = SupportAgentService(
            db=self.db,
            rag=self.rag,
            memory=self.memory,
            tool_executor=self.tool_executor,
            llm_client=self.llm_client,
            tracing=self.tracing,
            config=self.config,
            system_prompt=self.system_prompt,
            manifest=self.manifest,
        )

    def startup(self) -> None:
        self.db.open(recover_interrupted=True)
        try:
            self.rag.ensure_collection()
            self.memory.ensure_collection()
        except Exception:
            pass

    def shutdown(self) -> None:
        self.tracing.shutdown()
        self.qdrant.close()
        self.db.close()


container: AppContainer | None = None


def get_container() -> AppContainer:
    global container
    if container is None:
        container = AppContainer()
        container.startup()
    return container


@asynccontextmanager
async def lifespan(_app: FastAPI):
    c = get_container()
    yield
    c.shutdown()


app = FastAPI(title="NimbusDesk Support Agent API", version="1.0.0", lifespan=lifespan)


@app.get("/health/live")
async def health_live() -> dict[str, Any]:
    return {"status": "ok", "service": "agent-app"}


@app.get("/health")
async def health(
    check_llm: bool = Query(default=False),
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    pg_ok = c.db.ping()
    qdrant_ok = c.rag.ping_qdrant()
    domain_ok = await c.domain_client.ping()

    phoenix_ok = False
    try:
        otlp_base = c.settings.otel_exporter_otlp_traces_endpoint.split("/v1/traces")[0]
        async with httpx.AsyncClient(timeout=2.0) as client:
            resp = await client.get(f"{otlp_base}/healthz")
            phoenix_ok = resp.status_code == 200
    except Exception:
        phoenix_ok = False

    deps = {
        "postgres": "ok" if pg_ok else "error",
        "qdrant": "ok" if qdrant_ok else "error",
        "domain_api": "ok" if domain_ok else "error",
        "phoenix": "ok" if phoenix_ok else "degraded",
    }
    mandatory_ok = pg_ok and qdrant_ok and domain_ok

    result: dict[str, Any] = {
        "status": "ok" if mandatory_ok else "degraded",
        "service": "agent-app",
        "dependencies": deps,
        "manifest": c.manifest.model_dump(),
    }
    if check_llm:
        result["llm"] = await c.llm_client.check_availability()
    if not mandatory_ok:
        raise HTTPException(status_code=503, detail=result)
    return result


@app.get("/v1/version")
async def version(c: AppContainer = Depends(get_container)) -> dict[str, Any]:
    return {
        "manifest": c.manifest.model_dump(),
        "retrieval": c.config.retrieval.model_dump(),
        "budgets": c.config.budgets.model_dump(),
        "model": {
            "provider": c.config.model.provider,
            "model_id": c.config.model.model_id,
            "supports_streaming": c.config.model.supports_streaming,
            "supports_tool_calling": c.config.model.supports_tool_calling,
            "context_window_tokens": c.config.model.context_window_tokens,
            "pricing": c.config.model.pricing.model_dump(),
        },
    }


@app.post("/v1/chat/stream")
async def chat_stream(
    body: ChatRequest,
    request: Request,
    identity: Identity = Depends(get_current_identity),
    bearer_token: str = Depends(get_bearer_token),
    x_namespace: str = Header(default="default", alias="X-Namespace"),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    x_fault_mode: str | None = Header(default=None, alias="X-Fault-Mode"),
    c: AppContainer = Depends(get_container),
):
    # Pre-check idempotency conflicts and concurrent session locks before opening SSE stream
    if idempotency_key:
        from nimbus_agent.agent_app.db import compute_hash

        req_hash = compute_hash({"session_id": body.session_id, "message": body.message})
        try:
            c.db.check_idempotent_request(
                namespace=x_namespace,
                session_id=body.session_id,
                user_id=identity.user_id,
                idempotency_key=idempotency_key,
                request_hash=req_hash,
            )
        except IdempotencyConflictError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    with c.db.connection() as conn:
        running = conn.execute(
            """
            SELECT request_id FROM agent.requests
            WHERE namespace = %s AND user_id = %s AND session_id = %s AND status = 'running'
            """,
            (x_namespace, identity.user_id, body.session_id),
        ).fetchone()
        if running is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Another request ({running['request_id']}) is already running for "
                    f"conversation '{body.session_id}'."
                ),
            )

    async def _event_gen():
        try:
            async for chunk in c.agent.stream_chat(
                identity=identity,
                bearer_token=bearer_token,
                session_id=body.session_id,
                message=body.message,
                namespace=x_namespace,
                idempotency_key=idempotency_key,
                fault_mode=x_fault_mode,
                is_disconnected=request.is_disconnected,
            ):
                yield chunk
        except ConcurrentSessionError as exc:
            yield f'event: error\ndata: {json.dumps({"code": "concurrent_session", "message": str(exc), "status": "conflict"})}\n\n'
        except IdempotencyConflictError as exc:
            yield f'event: error\ndata: {json.dumps({"code": "idempotency_conflict", "message": str(exc), "status": "conflict"})}\n\n'

    return StreamingResponse(
        _event_gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# --- Proposals & Explicit Confirmation ---


@app.get("/v1/sessions/{session_id}/proposals/latest")
async def get_latest_proposal(
    session_id: str,
    identity: Identity = Depends(get_current_identity),
    x_namespace: str = Header(default="default", alias="X-Namespace"),
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    prop = c.db.get_latest_proposal(
        namespace=x_namespace, session_id=session_id, user_id=identity.user_id
    )
    if prop is None:
        raise HTTPException(status_code=404, detail="No proposal found for this session")
    return {"proposal": prop}


@app.post("/v1/proposals/{proposal_id}/confirm")
async def confirm_proposal(
    proposal_id: str,
    identity: Identity = Depends(get_current_identity),
    bearer_token: str = Depends(get_bearer_token),
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    x_namespace: str = Header(default="default", alias="X-Namespace"),
    x_fault_mode: str | None = Header(default=None, alias="X-Fault-Mode"),
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if not idempotency_key or not idempotency_key.strip():
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Idempotency-Key header is required to confirm a proposal",
        )
    idem = idempotency_key.strip()

    prop = c.db.get_proposal(proposal_id)
    if prop is None or prop["namespace"] != x_namespace:
        raise HTTPException(status_code=404, detail=f"Proposal '{proposal_id}' not found")

    if prop["user_id"] != identity.user_id or prop["tenant_id"] != identity.tenant_id:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="You can only confirm your own ticket proposals",
        )

    if prop["status"] == "superseded":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Proposal was superseded by a newer draft; confirm the latest proposal instead.",
        )

    if prop["status"] == "confirmed":
        if prop.get("confirm_idempotency_key") == idem:
            return {
                "status": "confirmed",
                "replayed": True,
                "proposal_id": prop["proposal_id"],
                "ticket_id": prop["confirmed_ticket_id"],
            }
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Proposal has already been confirmed with a different Idempotency-Key",
        )

    if not c.db.reserve_confirmation(prop, idem):
        raise HTTPException(
            status_code=409, detail="Proposal changed or was already submitted with a different key"
        )

    t0 = time.perf_counter()
    with c.tracing.span(
        "agent.tool.create_ticket",
        openinference_kind="TOOL",
        attributes={
            "tool.name": "create_ticket",
            "nimbus.proposal_id": proposal_id,
            "nimbus.user_id": identity.user_id,
            "nimbus.tenant_id": identity.tenant_id,
            "nimbus.idempotency_key": idem,
        },
    ) as sp:
        trace_id = f"{sp.get_span_context().trace_id:032x}"
        try:
            res = await c.domain_client.create_ticket(
                bearer_token=bearer_token,
                service_id=prop["service_id"],
                subject=prop["subject"],
                description=prop["description"],
                priority=prop["priority"],
                idempotency_key=idem,
                namespace=x_namespace,
                fault_mode=x_fault_mode,
            )
            try:
                res = CreateTicketResult.model_validate(res).model_dump()
            except ValidationError:
                raise DomainAPIError(502, "Invalid ticket creation result") from None
            if any(
                res["ticket"][field] != prop[field]
                for field in ("user_id", "tenant_id", "service_id", "subject", "description", "priority")
            ):
                raise DomainAPIError(502, "Ticket does not match confirmed proposal")
        except DomainAPIError as exc:
            c.tracing.set_safe_attribute(sp, "nimbus.error", exc.message)
            c.db.save_trace_record(
                trace_id=trace_id,
                request_id=f"confirm-{uuid.uuid4().hex[:10]}",
                namespace=x_namespace,
                user_id=identity.user_id,
                tenant_id=identity.tenant_id,
                config_version=c.config.config_version,
                trace_data=sanitize_value(
                    {
                        "trace_id": trace_id,
                        "action": "confirm_proposal",
                        "proposal_id": proposal_id,
                        "idempotency_key": idem,
                        "status": "failed",
                        "lost_response": exc.lost_response,
                        "error": exc.message,
                        "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                    },
                    c.tracing.secrets,
                ),
            )
            raise HTTPException(
                status_code=exc.status_code, detail=exc.message, headers={"X-Trace-Id": trace_id}
            ) from exc

        ticket = res["ticket"]
        replayed = bool(res.get("replayed", False))
        c.db.mark_proposal_confirmed(
            proposal_id=proposal_id,
            ticket_id=ticket["ticket_id"],
            confirm_idempotency_key=idem,
        )
        c.tracing.set_safe_attribute(sp, "nimbus.ticket_id", ticket["ticket_id"])
        c.tracing.set_safe_attribute(sp, "nimbus.replayed", replayed)

    c.db.save_trace_record(
        trace_id=trace_id,
        request_id=f"confirm-{uuid.uuid4().hex[:10]}",
        namespace=x_namespace,
        user_id=identity.user_id,
        tenant_id=identity.tenant_id,
        config_version=c.config.config_version,
        trace_data=sanitize_value(
            {
                "trace_id": trace_id,
                "action": "confirm_proposal",
                "proposal_id": proposal_id,
                "idempotency_key": idem,
                "status": "confirmed",
                "replayed": replayed,
                "ticket": ticket,
                "duration_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            },
            c.tracing.secrets,
        ),
    )

    return {
        "status": "confirmed",
        "replayed": replayed,
        "proposal_id": proposal_id,
        "ticket_id": ticket["ticket_id"],
        "ticket": ticket,
        "trace_id": trace_id,
    }


# --- Long-term User Memory CRUD ---


@app.post("/v1/memories", status_code=status.HTTP_201_CREATED)
async def create_or_upsert_memory(
    body: MemoryUpsertRequest,
    identity: Identity = Depends(get_current_identity),
    x_namespace: str = Header(default="default", alias="X-Namespace"),
    x_fault_mode: str | None = Header(default=None, alias="X-Fault-Mode"),
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    rec = await c.memory.remember(
        identity=identity,
        memory_key=body.memory_key,
        value=body.value,
        namespace=x_namespace,
        fault_mode=x_fault_mode,
    )
    return {"memory": rec}


@app.put("/v1/memories/{memory_key}")
async def update_memory(
    memory_key: str,
    body: MemoryUpdateBody,
    identity: Identity = Depends(get_current_identity),
    x_namespace: str = Header(default="default", alias="X-Namespace"),
    x_fault_mode: str | None = Header(default=None, alias="X-Fault-Mode"),
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    rec = await c.memory.update_memory(
        identity=identity,
        memory_key=memory_key,
        value=body.value,
        namespace=x_namespace,
        fault_mode=x_fault_mode,
    )
    return {"memory": rec}


@app.delete("/v1/memories/{memory_key}")
async def delete_memory(
    memory_key: str,
    identity: Identity = Depends(get_current_identity),
    x_namespace: str = Header(default="default", alias="X-Namespace"),
    x_fault_mode: str | None = Header(default=None, alias="X-Fault-Mode"),
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    rec = await c.memory.delete_memory(
        identity=identity,
        memory_key=memory_key,
        namespace=x_namespace,
        fault_mode=x_fault_mode,
    )
    if rec is None:
        raise HTTPException(status_code=404, detail=f"Memory '{memory_key}' not found")
    return {"deleted": True, "memory": rec}


@app.get("/v1/memories")
async def list_memories(
    identity: Identity = Depends(get_current_identity),
    x_namespace: str = Header(default="default", alias="X-Namespace"),
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    rows = c.db.list_active_memories(namespace=x_namespace, user_id=identity.user_id)
    return {"memories": rows, "count": len(rows)}


# --- Conversations, Requests & Traces ---


@app.get("/v1/conversations/{session_id}")
async def get_conversation(
    session_id: str,
    identity: Identity = Depends(get_current_identity),
    x_namespace: str = Header(default="default", alias="X-Namespace"),
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    messages = c.db.get_conversation_history(
        namespace=x_namespace, session_id=session_id, user_id=identity.user_id, limit=100
    )
    return {"session_id": session_id, "user_id": identity.user_id, "messages": messages}


@app.get("/v1/requests/{request_id}")
async def get_request_status(
    request_id: str,
    identity: Identity = Depends(get_current_identity),
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    row = c.db.get_request(request_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Request not found")
    if row["user_id"] != identity.user_id:
        raise HTTPException(status_code=403, detail="Access denied")
    return {"request": row}


@app.get("/v1/traces/{trace_id}")
async def get_trace(
    trace_id: str,
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
    authorization: str | None = Header(default=None),
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    registry = get_auth_registry()
    is_admin = bool(x_admin_token and registry.is_admin(x_admin_token))
    identity: Identity | None = None
    if not is_admin:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise HTTPException(status_code=401, detail="Authentication required")
        tok = authorization.split(" ", 1)[1].strip()
        if registry.is_admin(tok):
            is_admin = True
        else:
            identity = registry.resolve_token(tok)
            if identity is None:
                raise HTTPException(status_code=401, detail="Invalid token")

    row = c.db.get_trace_record(trace_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Trace not found")
    if not is_admin and (identity is None or row["user_id"] != identity.user_id):
        raise HTTPException(status_code=403, detail="Access denied to trace")
    return {"trace": row}


# --- Internal / Admin Operations (Seed, Doc Update, Memory Reindex, Namespace Reset) ---


@app.post("/internal/seed")
async def internal_seed_knowledge(
    req: SeedKnowledgeRequest,
    _admin: bool = Depends(require_admin),
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    docs = req.documents
    if docs is None:
        path = c.settings.resolve_data_dir() / "knowledge.jsonl"
        docs = [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    stats = await c.rag.index_documents(docs, namespace=req.namespace)
    counts = c.db.count_knowledge_documents(req.namespace)
    return {"status": "ok", "namespace": req.namespace, "db_counts": counts, **stats}


@app.post("/internal/update-document")
async def internal_update_document(
    req: UpdateDocumentRequest,
    _admin: bool = Depends(require_admin),
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    res = await c.rag.update_document(req.model_dump(exclude={"namespace"}), namespace=req.namespace)
    return {"status": "ok", "namespace": req.namespace, **res}


@app.post("/internal/reindex-memories")
async def internal_reindex_memories(
    namespace: str = Query(default="default"),
    _admin: bool = Depends(require_admin),
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    res = await c.memory.reindex_namespace(namespace=namespace)
    return {"status": "ok", "namespace": namespace, **res}


@app.post("/internal/reset-namespace")
async def internal_reset_namespace(
    req: ResetNamespaceRequest,
    _admin: bool = Depends(require_admin),
    c: AppContainer = Depends(get_container),
) -> dict[str, Any]:
    if req.namespace == "default" and not req.allow_default:
        raise HTTPException(
            status_code=400,
            detail="Refusing to reset 'default' namespace without allow_default=true",
        )
    c.db.reset_namespace(req.namespace)
    await c.rag.delete_namespace_vectors(req.namespace)
    await c.memory.delete_namespace_vectors(req.namespace)
    return {"status": "ok", "namespace": req.namespace, "reset": True}
