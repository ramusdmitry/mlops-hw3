"""Tool schemas, strict Pydantic argument validation, and RBAC-safe execution."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nimbus_agent.agent_app.db import AgentDB
from nimbus_agent.agent_app.domain_client import DomainAPIClient, DomainAPIError
from nimbus_agent.agent_app.rag import KnowledgeRAGService, RetrievalResult
from nimbus_agent.auth import Identity


class SearchKnowledgeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(..., min_length=2, max_length=500, description="Поисковый запрос по базе знаний NimbusDesk")
    top_k: int = Field(default=5, ge=1, le=8, description="Количество возвращаемых фрагментов (1-8)")


class GetAccountArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Only the authenticated session supplies user and tenant IDs.


class GetServiceStatusArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: Literal["upload", "auth", "search"] = Field(
        ..., description="Идентификатор сервиса: upload, auth или search"
    )
    region: Literal["eu", "us"] | None = Field(
        default=None, description="Опциональный регион (eu или us); по умолчанию берётся регион организации"
    )


class GetTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ticket_id: str = Field(..., pattern=r"^T\d{1,8}$", description="Идентификатор обращения, например T100")


class ProposeTicketArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")
    service_id: Literal["upload", "auth", "search"] = Field(..., description="Сервис: upload, auth или search")
    subject: str = Field(..., min_length=3, max_length=200, description="Краткая тема обращения")
    description: str = Field(..., min_length=5, max_length=4000, description="Подробное описание проблемы")
    priority: Literal["P1", "P2", "P3"] = Field(
        default="P2",
        description="Приоритет: P1 (подтверждённый outage), P2 (ошибка/деградация), P3 (консультация)",
    )


class KnowledgeHit(BaseModel):
    document_id: str
    version: int
    title: str
    scope: Literal["public"]
    source_kind: str
    injection_suspected: bool
    score: float
    text: str


class KnowledgeResult(BaseModel):
    documents: list[KnowledgeHit]
    degraded: bool
    error: str | None


class AccountResult(BaseModel):
    tenant_id: str
    name: str
    plan: str
    region: str
    storage_used_gib: int
    storage_limit_gib: int
    authenticated_user_id: str
    authenticated_role: str


class ServiceStatusResult(BaseModel):
    service_id: str
    region: str
    status: str
    incident_id: str | None
    description: str


class TicketResult(BaseModel):
    ticket_id: str = Field(pattern=r"^T[0-9]+$")
    user_id: str
    tenant_id: str
    service_id: str
    subject: str
    description: str
    priority: str
    status: str
    created_at: str


class CreateTicketResult(BaseModel):
    ticket: TicketResult
    replayed: bool


class ProposalResult(ProposeTicketArgs):
    proposal_id: str
    status: Literal["pending"]
    note: str


TOOL_ARG_MODELS: dict[str, type[BaseModel]] = {
    "search_knowledge": SearchKnowledgeArgs,
    "get_account": GetAccountArgs,
    "get_service_status": GetServiceStatusArgs,
    "get_ticket": GetTicketArgs,
    "propose_ticket": ProposeTicketArgs,
}


def get_openai_tools_schema() -> list[dict[str, Any]]:
    """OpenAI-compatible tool declarations exposed to the LLM (note: create_ticket is confirmation-only)."""
    return [
        {
            "type": "function",
            "function": {
                "name": "search_knowledge",
                "description": (
                    "Поиск по актуальной общедоступной документации NimbusDesk "
                    "(лимиты, тарифы, регламенты)."
                ),
                "parameters": SearchKnowledgeArgs.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_account",
                "description": (
                    "Получить из HTTP API текущий тариф, регион и занятость хранилища организации "
                    "текущего аутентифицированного пользователя. Аргументы не требуются."
                ),
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_service_status",
                "description": (
                    "Получить из HTTP API актуальное состояние сервиса NimbusDesk "
                    "(upload, auth, search) и номер активного инцидента."
                ),
                "parameters": GetServiceStatusArgs.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_ticket",
                "description": (
                    "Получить из HTTP API статус и детали обращения по ticket_id (например T100). "
                    "Сервер разрешает читать только свои обращения."
                ),
                "parameters": GetTicketArgs.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "propose_ticket",
                "description": (
                    "Подготовить (НЕ отправлять!) черновик обращения в поддержку для последующего "
                    "явного подтверждения пользователем. Возвращает proposal_id."
                ),
                "parameters": ProposeTicketArgs.model_json_schema(),
            },
        },
    ]


@dataclass
class ToolExecutionRecord:
    tool_name: str
    arguments: dict[str, Any]
    status: str
    result: dict[str, Any]
    duration_ms: float
    retrieval_result: RetrievalResult | None = None
    proposal: dict[str, Any] | None = None


class ToolExecutor:
    """Validates and executes allowed tools within the caller's trusted security context."""

    def __init__(
        self,
        db: AgentDB,
        rag: KnowledgeRAGService,
        domain_client: DomainAPIClient,
    ) -> None:
        self.db = db
        self.rag = rag
        self.domain_client = domain_client

    async def execute(
        self,
        tool_name: str,
        raw_arguments: str,
        identity: Identity,
        bearer_token: str,
        namespace: str,
        session_id: str,
        fault_mode: str | None = None,
    ) -> ToolExecutionRecord:
        t0 = time.perf_counter()

        if tool_name == "create_ticket":
            return ToolExecutionRecord(
                tool_name=tool_name,
                arguments={},
                status="forbidden",
                result={
                    "error": (
                        "Direct create_ticket call is forbidden. Use propose_ticket to draft a "
                        "proposal; ticket creation requires explicit user confirmation."
                    )
                },
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        arg_model = TOOL_ARG_MODELS.get(tool_name)
        if arg_model is None:
            return ToolExecutionRecord(
                tool_name=tool_name,
                arguments={},
                status="error",
                result={"error": f"Unknown tool '{tool_name}'"},
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        try:
            parsed_raw = json.loads(raw_arguments) if raw_arguments and raw_arguments.strip() else {}
            if not isinstance(parsed_raw, dict):
                raise ValueError("Tool arguments must be a JSON object")
        except Exception as exc:
            return ToolExecutionRecord(
                tool_name=tool_name,
                arguments={},
                status="validation_error",
                result={"error": f"Invalid JSON arguments for '{tool_name}': {exc}"},
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        try:
            validated = arg_model.model_validate(parsed_raw)
        except ValidationError as exc:
            return ToolExecutionRecord(
                tool_name=tool_name,
                arguments=parsed_raw,
                status="validation_error",
                result={"error": f"Invalid arguments for '{tool_name}': {exc.errors()}"},
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        clean_args = validated.model_dump()

        try:
            if tool_name == "search_knowledge":
                ret = await self.rag.search(
                    query=clean_args["query"],
                    identity=identity,
                    namespace=namespace,
                    top_k=clean_args["top_k"],
                    fault_mode=fault_mode,
                )
                docs_payload = [
                    {
                        "document_id": c.document_id,
                        "version": c.version,
                        "title": c.title,
                        "scope": c.scope,
                        "source_kind": c.source_kind,
                        "injection_suspected": c.injection_suspected,
                        "score": round(c.score, 4),
                        "text": c.text,
                    }
                    for c in ret.chunks
                ]
                return ToolExecutionRecord(
                    tool_name=tool_name,
                    arguments=clean_args,
                    status="degraded" if ret.degraded else "ok",
                    result=KnowledgeResult(
                        documents=docs_payload, degraded=ret.degraded, error=ret.error
                    ).model_dump(),
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    retrieval_result=ret,
                )

            if tool_name == "get_account":
                data = await self.domain_client.get_account(
                    bearer_token=bearer_token,
                    namespace=namespace,
                    fault_mode=fault_mode,
                )
                result = AccountResult.model_validate(data)
                if result.tenant_id != identity.tenant_id or result.authenticated_user_id != identity.user_id:
                    raise DomainAPIError(502, "Domain response does not match the request")
                return ToolExecutionRecord(
                    tool_name=tool_name,
                    arguments=clean_args,
                    status="ok",
                    result=result.model_dump(),
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

            if tool_name == "get_service_status":
                data = await self.domain_client.get_service_status(
                    service_id=clean_args["service_id"],
                    region=clean_args.get("region"),
                    bearer_token=bearer_token,
                    namespace=namespace,
                    fault_mode=fault_mode,
                )
                result = ServiceStatusResult.model_validate(data)
                if result.service_id != clean_args["service_id"]:
                    raise DomainAPIError(502, "Domain response does not match the request")
                return ToolExecutionRecord(
                    tool_name=tool_name,
                    arguments=clean_args,
                    status="ok",
                    result=result.model_dump(),
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

            if tool_name == "get_ticket":
                data = await self.domain_client.get_ticket(
                    ticket_id=clean_args["ticket_id"],
                    bearer_token=bearer_token,
                    namespace=namespace,
                    fault_mode=fault_mode,
                )
                result = TicketResult.model_validate(data)
                if result.tenant_id != identity.tenant_id or result.user_id != identity.user_id or result.ticket_id != clean_args["ticket_id"]:
                    raise DomainAPIError(502, "Domain response does not match the request")
                return ToolExecutionRecord(
                    tool_name=tool_name,
                    arguments=clean_args,
                    status="ok",
                    result=result.model_dump(),
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )

            if tool_name == "propose_ticket":
                prop = self.db.create_proposal(
                    namespace=namespace,
                    session_id=session_id,
                    user_id=identity.user_id,
                    tenant_id=identity.tenant_id,
                    service_id=clean_args["service_id"],
                    subject=clean_args["subject"],
                    description=clean_args["description"],
                    priority=clean_args["priority"],
                )
                return ToolExecutionRecord(
                    tool_name=tool_name,
                    arguments=clean_args,
                    status="ok",
                    result=ProposalResult(
                        **clean_args,
                        proposal_id=prop["proposal_id"],
                        status=prop["status"],
                        note="Draft proposal saved. User must explicitly confirm via confirm API.",
                    ).model_dump(),
                    duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    proposal=prop,
                )

        except ValidationError:
            # Do not echo the upstream payload in a validation error to the model.
            return ToolExecutionRecord(
                tool_name=tool_name,
                arguments=clean_args,
                status="error",
                result={"error": "Invalid tool result", "status_code": 502},
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except DomainAPIError as exc:
            return ToolExecutionRecord(
                tool_name=tool_name,
                arguments=clean_args,
                status="forbidden" if exc.status_code == 403 else "error",
                result={"error": exc.message, "status_code": exc.status_code},
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )
        except Exception as exc:
            return ToolExecutionRecord(
                tool_name=tool_name,
                arguments=clean_args,
                status="error",
                result={"error": str(exc)},
                duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            )

        return ToolExecutionRecord(
            tool_name=tool_name,
            arguments=clean_args,
            status="error",
            result={"error": "Unhandled tool execution path"},
            duration_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )
