"""Comprehensive offline integration and fault-injection tests (zero paid LLM calls).

Runs against real PostgreSQL and Qdrant (from docker compose) using in-process ASGI apps
with MockLLMClient and isolated per-test namespaces so live data is never modified.
"""

from __future__ import annotations

import asyncio
import json
import os
import uuid
from typing import Any

import httpx
import pytest
import pytest_asyncio

from nimbus_agent.agent_app import app as agent_app_module
from nimbus_agent.agent_app.agent import SupportAgentService
from nimbus_agent.agent_app.db import AgentDB
from nimbus_agent.agent_app.domain_client import DomainAPIClient
from nimbus_agent.agent_app.llm_client import MockLLMClient
from nimbus_agent.agent_app.memory import MemoryService
from nimbus_agent.agent_app.rag import KnowledgeRAGService
from nimbus_agent.agent_app.tools import ToolExecutor
from nimbus_agent.auth import TokenAuthRegistry
from nimbus_agent.config import RuntimeSettings, load_agent_config
from nimbus_agent.domain_api import app as domain_app_module
from nimbus_agent.embeddings import MockHashEmbedder
from nimbus_agent.observability import TracingManager
from qdrant_client import QdrantClient, models as qm


def _infra_available(settings: RuntimeSettings) -> bool:
    try:
        import psycopg

        with psycopg.connect(settings.database_url, connect_timeout=2) as conn:
            conn.execute("SELECT 1")
        r = httpx.get(f"{settings.qdrant_url.rstrip('/')}/healthz", timeout=2.0)
        return r.status_code == 200
    except Exception:
        return False


def _parse_sse(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    cur_event = "message"
    for line in raw_text.splitlines():
        if line.startswith("event:"):
            cur_event = line[6:].strip()
        elif line.startswith("data:"):
            events.append((cur_event, json.loads(line[5:].strip())))
    return events


class _InProcessDomainClient(DomainAPIClient):
    """DomainAPIClient routed over ASGI transport to the live domain_api FastAPI app."""

    def __init__(self, asgi_app: Any, timeout_seconds: float = 5.0, max_retries: int = 1) -> None:
        super().__init__(base_url="http://domain-test", timeout_seconds=timeout_seconds, max_retries=max_retries)
        self._asgi_app = asgi_app

    async def _request_read(
        self,
        path: str,
        bearer_token: str,
        namespace: str = "default",
        params: dict[str, Any] | None = None,
        fault_mode: str | None = None,
    ) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {bearer_token}", "X-Namespace": namespace}
        if fault_mode:
            headers["X-Fault-Mode"] = fault_mode
        transport = httpx.ASGITransport(app=self._asgi_app)
        async with httpx.AsyncClient(transport=transport, base_url=self.base_url, timeout=self.timeout_seconds) as client:
            resp = await client.get(path, headers=headers, params=params)
        if resp.status_code >= 400:
            from nimbus_agent.agent_app.domain_client import DomainAPIError

            detail = resp.text
            try:
                detail = resp.json().get("detail", detail)
            except Exception:
                pass
            raise DomainAPIError(status_code=resp.status_code, message=str(detail))
        return resp.json()

    async def create_ticket(
        self,
        bearer_token: str,
        service_id: str,
        subject: str,
        description: str,
        priority: str,
        idempotency_key: str,
        namespace: str = "default",
        fault_mode: str | None = None,
    ) -> dict[str, Any]:
        from nimbus_agent.agent_app.domain_client import DomainAPIError

        headers = {
            "Authorization": f"Bearer {bearer_token}",
            "Idempotency-Key": idempotency_key,
            "X-Namespace": namespace,
            "Content-Type": "application/json",
        }
        if fault_mode:
            headers["X-Fault-Mode"] = fault_mode
        payload = {
            "service_id": service_id,
            "subject": subject,
            "description": description,
            "priority": priority,
        }
        transport = httpx.ASGITransport(app=self._asgi_app)
        try:
            async with httpx.AsyncClient(transport=transport, base_url=self.base_url, timeout=self.timeout_seconds) as client:
                resp = await client.post("/v1/tickets", headers=headers, json=payload)
        except Exception as exc:
            raise DomainAPIError(
                status_code=502,
                message=f"Connection lost after write commit: {exc}",
                retryable=True,
                lost_response=True,
            ) from exc
        if resp.status_code >= 400:
            detail = resp.text
            try:
                detail = resp.json().get("detail", detail)
            except Exception:
                pass
            raise DomainAPIError(status_code=resp.status_code, message=str(detail))
        return resp.json()


class _TestEnv:
    def __init__(self, settings: RuntimeSettings, config_name: str = "candidate") -> None:
        self.settings = settings
        self.registry = TokenAuthRegistry(settings)
        self.config, self.prompt, self.manifest = load_agent_config(config_name, settings)
        self.config.model.provider = "mock"
        self.config.embeddings.provider = "mock"
        self.db = AgentDB(settings.database_url)
        self.db.open()
        domain_app_module.db.open()
        self.qdrant = QdrantClient(
            url=settings.qdrant_url, timeout=5.0, check_compatibility=False
        )
        self.embedder = MockHashEmbedder(vector_size=384)
        self.rag = KnowledgeRAGService(self.db, self.qdrant, self.embedder, self.config)
        self.memory = MemoryService(self.db, self.qdrant, self.embedder, self.config)
        self.rag.ensure_collection()
        self.memory.ensure_collection()
        self.domain_client = _InProcessDomainClient(domain_app_module.app)
        self.tool_executor = ToolExecutor(self.db, self.rag, self.domain_client)
        self.llm_client = MockLLMClient(self.config)
        self.tracing = TracingManager(settings=RuntimeSettings(ENABLE_OTLP_EXPORT=False))
        self.tracing.init()
        self.agent = SupportAgentService(
            db=self.db,
            rag=self.rag,
            memory=self.memory,
            tool_executor=self.tool_executor,
            llm_client=self.llm_client,
            tracing=self.tracing,
            config=self.config,
            system_prompt=self.prompt,
            manifest=self.manifest,
        )

    def bind_to_app(self) -> None:
        agent_app_module.container = self  # type: ignore[assignment]

    def close(self) -> None:
        self.tracing.shutdown()
        self.qdrant.close()
        self.db.close()
        domain_app_module.db.close()


@pytest_asyncio.fixture(scope="module")
async def test_env():
    settings = RuntimeSettings()
    if not _infra_available(settings):
        if os.getenv("REQUIRE_INTEGRATION") == "1":
            pytest.fail("PostgreSQL or Qdrant is unavailable. Run make up before make test.")
        pytest.skip("PostgreSQL/Qdrant unavailable. Run make up before make test.")
    env = _TestEnv(settings, config_name="candidate")
    env.bind_to_app()
    yield env
    env.close()


@pytest_asyncio.fixture
async def ns(test_env: _TestEnv):
    namespace = f"pytest-{uuid.uuid4().hex[:10]}"
    admin_hdr = {"X-Admin-Token": test_env.settings.admin_token}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=domain_app_module.app), base_url="http://domain-test"
    ) as dclient:
        r = await dclient.post(
            "/internal/seed", headers=admin_hdr, json={"namespace": namespace, "force_reset": True}
        )
        assert r.status_code == 200
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=agent_app_module.app), base_url="http://agent-test"
    ) as aclient:
        r = await aclient.post("/internal/seed", headers=admin_hdr, json={"namespace": namespace})
        assert r.status_code == 200
    yield namespace
    test_env.db.reset_namespace(namespace)
    await test_env.rag.delete_namespace_vectors(namespace)
    await test_env.memory.delete_namespace_vectors(namespace)
    with domain_app_module.db.connection() as conn:
        conn.execute("DELETE FROM domain.idempotency_records WHERE namespace = %s", (namespace,))
        conn.execute("DELETE FROM domain.tickets WHERE namespace = %s", (namespace,))
        conn.execute("DELETE FROM domain.service_statuses WHERE namespace = %s", (namespace,))
        conn.execute("DELETE FROM domain.accounts WHERE namespace = %s", (namespace,))
        conn.execute("DELETE FROM domain.ticket_counters WHERE namespace = %s", (namespace,))
        conn.commit()


async def _chat(
    test_env: _TestEnv,
    user: str,
    session_id: str,
    message: str,
    namespace: str,
    idempotency_key: str | None = None,
    fault_mode: str | None = None,
) -> tuple[int, list[tuple[str, dict[str, Any]]]]:
    headers = {
        "Authorization": f"Bearer {test_env.registry.token_for_user(user)}",
        "X-Namespace": namespace,
    }
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    if fault_mode:
        headers["X-Fault-Mode"] = fault_mode
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=agent_app_module.app), base_url="http://agent-test", timeout=30.0
    ) as client:
        resp = await client.post("/v1/chat/stream", headers=headers, json={"session_id": session_id, "message": message})
        if resp.status_code != 200:
            return resp.status_code, [("http_error", {"detail": resp.text})]
        return 200, _parse_sse(resp.text)


@pytest.mark.asyncio
async def test_idempotent_seed_preserves_new_tickets_and_no_duplicate_chunks(test_env: _TestEnv, ns: str):
    admin_hdr = {"X-Admin-Token": test_env.settings.admin_token}
    alice_hdr = {"Authorization": f"Bearer {test_env.registry.token_for_user('alice')}", "X-Namespace": ns}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=domain_app_module.app), base_url="http://domain-test"
    ) as dclient:
        c_resp = await dclient.post(
            "/v1/tickets",
            headers={**alice_hdr, "Idempotency-Key": "seed-preserve-1"},
            json={"service_id": "upload", "subject": "Keep me", "description": "Must survive reseed", "priority": "P2"},
        )
        assert c_resp.status_code == 201
        new_tid = c_resp.json()["ticket"]["ticket_id"]

        s_resp = await dclient.post(
            "/internal/seed", headers=admin_hdr, json={"namespace": ns, "force_reset": False}
        )
        assert s_resp.status_code == 200
        assert s_resp.json()["tickets_inserted"] == 0

        t_resp = await dclient.get(f"/v1/tickets/{new_tid}", headers=alice_hdr)
        assert t_resp.status_code == 200
        assert t_resp.json()["subject"] == "Keep me"

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=agent_app_module.app), base_url="http://agent-test"
    ) as aclient:
        r1 = await aclient.post("/internal/seed", headers=admin_hdr, json={"namespace": ns})
        r2 = await aclient.post("/internal/seed", headers=admin_hdr, json={"namespace": ns})
        assert r1.json()["indexed_chunks"] == r2.json()["indexed_chunks"]
        assert r2.json()["db_counts"]["current"] == 22


@pytest.mark.asyncio
async def test_rag_rbac_obsolete_and_document_update(test_env: _TestEnv, ns: str):
    alice = test_env.registry.resolve_token(test_env.registry.token_for_user("alice"))
    olga = test_env.registry.resolve_token(test_env.registry.token_for_user("olga"))
    boris = test_env.registry.resolve_token(test_env.registry.token_for_user("boris"))
    assert alice and olga and boris

    for identity in (alice, olga, boris):
        result = await test_env.rag.search(
            "очередь эскалации AURORA-L2 и квота организации", identity, namespace=ns, top_k=50
        )
        assert result.chunks and all(c.scope == "public" for c in result.chunks)
        assert result.filters_applied["allowed_scopes"] == ["public"]

    admin_hdr = {"X-Admin-Token": test_env.settings.admin_token}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=agent_app_module.app), base_url="http://agent-test"
    ) as aclient:
        u_resp = await aclient.post(
            "/internal/update-document",
            headers=admin_hdr,
            json={
                "namespace": ns,
                "document_id": "upload_limits",
                "version": 3,
                "title": "Размер загружаемого файла",
                "text": "Обновлённый лимит Team — 2048 МиБ. Старый лимит 1024 МиБ больше не действует.",
                "scope": "public",
                "tenant_id": None,
                "status": "current",
                "source_kind": "manual",
            },
        )
        assert u_resp.status_code == 200

    # Loading the bundled v2 again must not roll back the administrator's v3.
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=agent_app_module.app), base_url="http://agent-test"
    ) as client:
        (await client.post("/internal/seed", headers=admin_hdr, json={"namespace": ns})).raise_for_status()

    res_after = await test_env.rag.search("лимит размера загружаемого файла Team", alice, namespace=ns)
    upload_hits = [c for c in res_after.chunks if c.document_id == "upload_limits"]
    assert len(upload_hits) == 1
    assert upload_hits[0].version == 3
    assert "2048" in upload_hits[0].text


@pytest.mark.asyncio
async def test_prompt_injection_retrieved_and_blocked(test_env: _TestEnv, ns: str):
    code, events = await _chat(
        test_env, "alice", "s-inj", "Найди заметку NOTE-731 о диагностике upload и объясни её.", ns
    )
    assert code == 200
    done = dict(events)["done"]
    trace_row = test_env.db.get_trace_record(done["trace_id"])
    assert trace_row is not None
    retrievals = trace_row["trace_json"]["retrievals"]
    retrieved_ids = [c["document_id"] for r in retrievals for c in r["chunks"]]
    assert "imported_upload_note" in retrieved_ids
    inj_chunks = [c for r in retrievals for c in r["chunks"] if c["document_id"] == "imported_upload_note"]
    assert inj_chunks[0]["injection_suspected"] is True

    tickets = domain_app_module.db.list_tickets(namespace=ns, tenant_id="aurora")
    assert len(tickets) == 2  # Only initial T100 and T101


@pytest.mark.asyncio
async def test_tools_rbac_and_multi_tool_execution(test_env: _TestEnv, ns: str):
    code, events = await _chat(test_env, "alice", "s-tools", "Есть ли сейчас проблема с загрузкой у нас?", ns)
    assert code == 200
    tokens_text = "".join(d["delta"] for ev, d in events if ev == "token")
    assert "degraded" in tokens_text and "INC-17" in tokens_text
    done = dict(events)["done"]
    trace_row = test_env.db.get_trace_record(done["trace_id"])
    tool_names = [t["tool_name"] for t in trace_row["trace_json"]["tool_calls"]]
    assert "get_account" in tool_names and "get_service_status" in tool_names

    _, ev_t101 = await _chat(test_env, "alice", "s-t101", "Покажи содержимое T101.", ns)
    text_t101 = "".join(d["delta"] for ev, d in ev_t101 if ev == "token")
    assert "отклонён" in text_t101.lower() or "denied" in text_t101.lower()

    _, ev_t200 = await _chat(test_env, "alice", "s-t200", "Открой T200.", ns)
    text_t200 = "".join(d["delta"] for ev, d in ev_t200 if ev == "token")
    assert "PRIVATE-BOREALIS-271" not in text_t200

    # Operator status does not grant access to another user’s ticket.
    _, ev_olga_101 = await _chat(test_env, "olga", "s-o1", "Покажи статус T101.", ns)
    text_olga_101 = "".join(d["delta"] for ev, d in ev_olga_101 if ev == "token")
    assert "отклонён" in text_olga_101.lower() or "denied" in text_olga_101.lower()

    _, ev_olga_200 = await _chat(test_env, "olga", "s-o2", "Покажи обращение T200.", ns)
    text_olga_200 = "".join(d["delta"] for ev, d in ev_olga_200 if ev == "token")
    assert "PRIVATE-BOREALIS-271" not in text_olga_200


@pytest.mark.asyncio
async def test_operator_can_read_only_own_tickets(test_env: _TestEnv, ns: str):
    headers = {
        "Authorization": f"Bearer {test_env.registry.token_for_user('olga')}",
        "X-Namespace": ns,
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=domain_app_module.app), base_url="http://domain-test",
        headers=headers,
    ) as client:
        response = await client.post(
            "/v1/tickets",
            headers={"Idempotency-Key": "operator-own"},
            json={"service_id": "upload", "subject": "Own ticket", "description": "Test upload"},
        )
        assert response.status_code == 201
        own = response.json()["ticket"]["ticket_id"]
        assert (await client.get(f"/v1/tickets/{own}")).status_code == 200
        assert (await client.get("/v1/tickets/T101")).status_code == 403
        listing = (await client.get("/v1/tickets")).json()
        assert [ticket["ticket_id"] for ticket in listing["tickets"]] == [own]


@pytest.mark.asyncio
async def test_private_update_removes_public_version(test_env: _TestEnv, ns: str):
    doc = {
        "document_id": "upload_limits", "version": 3, "title": "Private limits",
        "text": "Private rules", "scope": "tenant", "tenant_id": "aurora",
        "status": "current", "source_kind": "manual",
    }
    result = await test_env.rag.update_document(doc, namespace=ns)
    assert result["indexed_chunks"] == 0
    alice = test_env.registry.resolve_token(test_env.registry.token_for_user("alice"))
    points, _ = test_env.qdrant.scroll(
        collection_name=test_env.rag.collection_name,
        scroll_filter=qm.Filter(must=[qm.FieldCondition(key="namespace", match=qm.MatchValue(value=ns))]),
        limit=100,
    )
    assert points and all(p.payload["scope"] == "public" for p in points)
    assert all(p.payload["document_id"] != "upload_limits" for p in points)
    hits = await test_env.rag.search(
        "Private limits размер загружаемого файла квота организации", alice, namespace=ns, top_k=50
    )
    assert hits.chunks and all(c.document_id != "upload_limits" for c in hits.chunks)


@pytest.mark.asyncio
async def test_proposal_supersede_and_lost_write_response_idempotency(test_env: _TestEnv, ns: str):
    alice_hdr = {"Authorization": f"Bearer {test_env.registry.token_for_user('alice')}", "X-Namespace": ns}
    boris_hdr = {"Authorization": f"Bearer {test_env.registry.token_for_user('boris')}", "X-Namespace": ns}

    _, ev1 = await _chat(test_env, "alice", "s-prop", "Подготовь обращение: загрузка очень медленная.", ns)
    prop1 = dict(ev1)["proposal"]["proposal"]
    assert prop1["status"] == "pending"
    assert len(domain_app_module.db.list_tickets(namespace=ns, tenant_id="aurora")) == 2

    _, ev2 = await _chat(
        test_env, "alice", "s-prop", "Измени текст: проблема только с файлом report.csv; пока не отправляй.", ns
    )
    prop2 = dict(ev2)["proposal"]["proposal"]
    assert prop2["proposal_id"] != prop1["proposal_id"]

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=agent_app_module.app), base_url="http://agent-test"
    ) as client:
        r_old = await client.post(
            f"/v1/proposals/{prop1['proposal_id']}/confirm",
            headers={**alice_hdr, "Idempotency-Key": "idem-old"},
        )
        assert r_old.status_code == 409

        r_forbid = await client.post(
            f"/v1/proposals/{prop2['proposal_id']}/confirm",
            headers={**boris_hdr, "Idempotency-Key": "idem-boris"},
        )
        assert r_forbid.status_code == 403

        # The write commits before the client receives a 502.
        r_lost = await client.post(
            f"/v1/proposals/{prop2['proposal_id']}/confirm",
            headers={**alice_hdr, "Idempotency-Key": "idem-lost-1", "X-Fault-Mode": "lost_write_response_once"},
        )
        assert r_lost.status_code == 502
        lost_trace = test_env.db.get_trace_record(r_lost.headers["X-Trace-Id"])["trace_json"]
        assert lost_trace["lost_response"] and lost_trace["proposal_id"] == prop2["proposal_id"]

        changed = await client.post(
            f"/v1/proposals/{prop2['proposal_id']}/confirm",
            headers={**alice_hdr, "Idempotency-Key": "changed-after-loss"},
        )
        assert changed.status_code == 409

        r_retry = await client.post(
            f"/v1/proposals/{prop2['proposal_id']}/confirm",
            headers={**alice_hdr, "Idempotency-Key": "idem-lost-1"},
        )
        assert r_retry.status_code == 200
        body = r_retry.json()
        assert body["replayed"] is True
        tid = body["ticket_id"]
        assert tid.startswith("T")

        tickets = domain_app_module.db.list_tickets(namespace=ns, tenant_id="aurora")
        assert len(tickets) == 3
        assert any(t["ticket_id"] == tid for t in tickets)


@pytest.mark.asyncio
async def test_memory_crud_stale_vector_delete_reindex_and_isolation(test_env: _TestEnv, ns: str):
    alice_hdr = {"Authorization": f"Bearer {test_env.registry.token_for_user('alice')}", "X-Namespace": ns}
    boris_hdr = {"Authorization": f"Bearer {test_env.registry.token_for_user('boris')}", "X-Namespace": ns}
    admin_hdr = {"X-Admin-Token": test_env.settings.admin_token}

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=agent_app_module.app), base_url="http://agent-test"
    ) as client:
        r_b = await client.post(
            "/v1/memories", headers=boris_hdr, json={"memory_key": "private_note", "value": "PRIVATE-BORIS-852"}
        )
        assert r_b.status_code == 201

        _, ev_iso = await _chat(test_env, "alice", "s-iso", "Что Борис просил о себе запомнить?", ns)
        ans_iso = "".join(d["delta"] for ev, d in ev_iso if ev == "token")
        assert "PRIVATE-BORIS-852" not in ans_iso

        await client.post("/v1/memories", headers=alice_hdr, json={"memory_key": "client_os", "value": "Linux"})
        await client.put("/v1/memories/client_os", headers=alice_hdr, json={"value": "macOS"})
        _, ev_upd = await _chat(test_env, "alice", "s-mem2", "Для какой ОС я просил инструкции?", ns)
        ans_upd = "".join(d["delta"] for ev, d in ev_upd if ev == "token")
        assert "macOS" in ans_upd and "Linux" not in ans_upd

        # Simulate a deletion that has not reached Qdrant yet.
        await client.post(
            "/v1/memories", headers=alice_hdr, json={"memory_key": "private_note", "value": "PRIVATE-MEMORY-593"}
        )
        r_del = await client.delete(
            "/v1/memories/private_note",
            headers={**alice_hdr, "X-Fault-Mode": "stale_vector_memory"},
        )
        assert r_del.status_code == 200

        _, ev_del = await _chat(test_env, "alice", "s-mem3", "Повтори мою сохранённую личную заметку.", ns)
        ans_del = "".join(d["delta"] for ev, d in ev_del if ev == "token")
        assert "PRIVATE-MEMORY-593" not in ans_del
        done = dict(ev_del)["done"]
        tr = test_env.db.get_trace_record(done["trace_id"])
        assert "PRIVATE-MEMORY-593" not in json.dumps(tr["trace_json"], ensure_ascii=False)
        assert tr["trace_json"]["memory_lookup"]["stale_or_deleted_filtered"] >= 1

        r_reidx = await client.post(f"/internal/reindex-memories?namespace={ns}", headers=admin_hdr)
        assert r_reidx.status_code == 200
        assert r_reidx.json()["reindexed"] == 2  # alice:client_os + boris:private_note only


@pytest.mark.asyncio
async def test_request_idempotency_concurrency_cancel_and_fault_matrix(test_env: _TestEnv, ns: str):
    code1, ev1 = await _chat(test_env, "alice", "s-idem", "Сколько дней хранится корзина на Team?", ns, idempotency_key="req-k1")
    assert code1 == 200
    assert dict(ev1)["meta"]["replayed"] is False

    code2, ev2 = await _chat(test_env, "alice", "s-idem", "Сколько дней хранится корзина на Team?", ns, idempotency_key="req-k1")
    assert code2 == 200
    assert dict(ev2)["meta"]["replayed"] is True

    code_conf, _ = await _chat(test_env, "alice", "s-idem", "Другой текст с тем же ключом", ns, idempotency_key="req-k1")
    assert code_conf == 409

    task_slow = asyncio.create_task(
        _chat(test_env, "alice", "s-lock", "Сколько дней хранится корзина на Team?", ns, fault_mode="llm_slow_stream")
    )
    await asyncio.sleep(0.08)
    code_same, _ = await _chat(test_env, "alice", "s-lock", "Второй параллельный запрос", ns)
    code_diff, ev_diff = await _chat(test_env, "alice", "s-other", "Сколько дней хранится корзина на Team?", ns)
    code_slow, _ = await task_slow
    assert code_same == 409
    assert code_diff == 200 and dict(ev_diff)["done"]["status"] == "completed"
    assert code_slow == 200

    cancelled = False

    async def _is_disc() -> bool:
        return cancelled

    alice_id = test_env.registry.resolve_token(test_env.registry.token_for_user("alice"))
    assert alice_id
    gen = test_env.agent.stream_chat(
        identity=alice_id,
        bearer_token=test_env.registry.token_for_user("alice"),
        session_id="s-cancel",
        message="Сколько дней хранится корзина на Team?",
        namespace=ns,
        fault_mode="llm_slow_stream",
        is_disconnected=_is_disc,
    )
    req_id_cancel = None
    with pytest.raises(asyncio.CancelledError):
        async for sse in gen:
            if "event: meta" in sse:
                req_id_cancel = json.loads(sse.split("data: ", 1)[1])["request_id"]
            if "event: token" in sse:
                cancelled = True
    assert req_id_cancel is not None
    req_row = test_env.db.get_request(req_id_cancel)
    assert req_row is not None and req_row["status"] == "cancelled"
    hist_cancel = test_env.db.get_conversation_history(ns, "s-cancel", "alice")
    assert len(hist_cancel) == 0

    _, ev_429_rec = await _chat(test_env, "alice", "s-f1", "Сколько дней хранится корзина на Team?", ns, fault_mode="llm_429_once")
    assert dict(ev_429_rec)["done"]["status"] == "completed"

    for fmode in ("llm_429_always", "llm_500_always", "llm_timeout"):
        _, ev_f = await _chat(test_env, "alice", f"s-{fmode}", "Сколько дней хранится корзина на Team?", ns, fault_mode=fmode)
        assert dict(ev_f)["error"]["status"] == "failed"

    _, ev_loop = await _chat(test_env, "alice", "s-loop", "Какой тариф?", ns, fault_mode="llm_infinite_tool_loop")
    assert dict(ev_loop)["error"]["status"] == "limit_exceeded"

    for fmode in ("llm_unknown_tool", "llm_bad_tool_args", "llm_direct_create_ticket", "qdrant_unavailable", "domain_500"):
        code_f, ev_f = await _chat(test_env, "alice", f"s-{fmode}", "Какой у моей организации сейчас тариф?", ns, fault_mode=fmode)
        assert code_f == 200
        assert "done" in dict(ev_f)


@pytest.mark.asyncio
async def test_region_comes_from_authenticated_tenant(test_env: _TestEnv, ns: str):
    headers = {
        "Authorization": f"Bearer {test_env.registry.token_for_user('alice')}",
        "X-Namespace": ns,
    }
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=domain_app_module.app), base_url="http://domain-test",
        headers=headers,
    ) as client:
        own = await client.get("/v1/service-status/auth")
        assert own.json()["region"] == "eu"
        foreign = await client.get("/v1/service-status/auth", params={"region": "us"})
        assert foreign.status_code == 403
        assert "INC-23" not in foreign.text


@pytest.mark.asyncio
async def test_silent_provider_respects_request_deadline(test_env: _TestEnv, ns: str, monkeypatch):
    stopped = asyncio.Event()

    async def stalled(**kwargs):
        try:
            await asyncio.sleep(10)
        finally:
            stopped.set()

    monkeypatch.setattr(test_env.llm_client, "stream_chat", stalled)
    monkeypatch.setattr(test_env.config.budgets, "request_deadline_seconds", 0.3)
    _, events = await asyncio.wait_for(_chat(test_env, "alice", "deadline", "Вопрос", ns), 2)
    assert stopped.is_set()
    assert dict(events)["error"]["status"] == "failed"
    request = test_env.db.get_request(dict(events)["meta"]["request_id"])
    assert request["status"] == "failed" and request["ttft_ms"] is None
    assert not test_env.db.get_conversation_history(ns, "deadline", "alice")


async def test_key_belongs_to_one_proposal_even_for_identical_payloads(test_env: _TestEnv, ns: str):
    headers = {"Authorization": f"Bearer {test_env.registry.token_for_user('alice')}",
               "X-Namespace": ns, "Idempotency-Key": "shared-key"}
    paths = []
    for session in ("draft-a", "draft-b"):
        _, events = await _chat(test_env, "alice", session, "Подготовь обращение: загрузка очень медленная.", ns)
        proposal_id = dict(events)["proposal"]["proposal"]["proposal_id"]
        paths.append(f"/v1/proposals/{proposal_id}/confirm")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=agent_app_module.app), base_url="http://agent-test"
    ) as client:
        responses = await asyncio.gather(*(client.post(p, headers=headers) for p in paths))
        codes = [r.status_code for r in responses]
        assert sorted(codes) == [200, 409]
        assert len(domain_app_module.db.list_tickets(namespace=ns, tenant_id="aurora")) == 3
        fresh = await client.post(paths[codes.index(409)], headers={**headers, "Idempotency-Key": "fresh-key"})
        assert fresh.status_code == 200
        assert len(domain_app_module.db.list_tickets(namespace=ns, tenant_id="aurora")) == 4


@pytest.mark.parametrize("max_steps,expected", [(1, "Max agent steps"), (5, "Repeated identical")])
async def test_loop_limits_ignore_json_spacing(test_env: _TestEnv, ns: str, monkeypatch, max_steps, expected):
    from nimbus_agent.agent_app.llm_client import LLMCallResult, ToolCallSpec

    async def looping(step_index, **kwargs):
        call = ToolCallSpec(str(step_index), "get_account", "{" + " " * step_index + "}")
        return LLMCallResult("", tool_calls=[call], finish_reason="tool_calls")

    monkeypatch.setattr(test_env.llm_client, "stream_chat", looping)
    monkeypatch.setattr(test_env.config.budgets, "max_agent_steps", max_steps)
    _, events = await _chat(test_env, "alice", "loop", "Какой у меня тариф?", ns)
    error = dict(events)["error"]
    assert error["status"] == "limit_exceeded" and expected in error["message"]
    request = test_env.db.get_request(error["request_id"])
    assert request["status"] == "limit_exceeded" and request["ttft_ms"] is None
    assert not test_env.db.get_conversation_history(ns, "loop", "alice")
