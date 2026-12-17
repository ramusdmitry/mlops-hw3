"""Long-term user memory with PostgreSQL as source of truth and Qdrant semantic index."""

from __future__ import annotations

import asyncio
import re
import uuid
from dataclasses import dataclass
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from nimbus_agent.agent_app.db import AgentDB
from nimbus_agent.auth import Identity
from nimbus_agent.config import AgentConfig
from nimbus_agent.embeddings import Embedder


@dataclass
class MemorySearchResult:
    memories: list[dict[str, Any]]
    raw_vector_hits: int
    stale_or_deleted_filtered: int
    degraded: bool = False
    error: str | None = None


class MemoryService:
    """PostgreSQL-backed long-term memory with Qdrant vector retrieval & freshness checks.

    Source of truth: `agent.memories` in PostgreSQL (memory_id, user_id, key, value, version, is_deleted).
    Vector index: Qdrant `user_memories_<provider>_<dim>`. Every vector hit is verified against
    PostgreSQL so deleted or superseded facts NEVER leak into LLM context even when the vector
    index lags behind.
    """

    def __init__(
        self,
        db: AgentDB,
        qdrant: QdrantClient,
        embedder: Embedder,
        config: AgentConfig,
    ) -> None:
        self.db = db
        self.qdrant = qdrant
        self.embedder = embedder
        self.config = config

    @property
    def collection_name(self) -> str:
        safe_provider = re.sub(r"[^a-z0-9_]", "_", self.embedder.provider_name.lower())
        return f"user_memories_{safe_provider}_{self.embedder.vector_size}"

    def _point_id(self, memory_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"memory:{memory_id}:{self.embedder.model_name}"))

    def ensure_collection(self) -> None:
        collections = [c.name for c in self.qdrant.get_collections().collections]
        if self.collection_name not in collections:
            self.qdrant.create_collection(
                collection_name=self.collection_name,
                vectors_config=qm.VectorParams(
                    size=self.embedder.vector_size,
                    distance=qm.Distance.COSINE,
                ),
            )

    async def remember(
        self,
        identity: Identity,
        memory_key: str,
        value: str,
        namespace: str = "default",
        fault_mode: str | None = None,
    ) -> dict[str, Any]:
        record = self.db.upsert_memory(
            namespace=namespace,
            user_id=identity.user_id,
            tenant_id=identity.tenant_id,
            memory_key=memory_key,
            value=value,
        )
        if fault_mode == "stale_vector_memory":
            # Intentionally skip Qdrant sync to simulate lagging vector index
            return record
        try:
            await self._upsert_vector(record)
        except Exception:
            # PostgreSQL remains authoritative if vector sync fails.
            pass
        return record

    async def update_memory(
        self,
        identity: Identity,
        memory_key: str,
        value: str,
        namespace: str = "default",
        fault_mode: str | None = None,
    ) -> dict[str, Any]:
        return await self.remember(
            identity=identity,
            memory_key=memory_key,
            value=value,
            namespace=namespace,
            fault_mode=fault_mode,
        )

    async def delete_memory(
        self,
        identity: Identity,
        memory_key: str,
        namespace: str = "default",
        fault_mode: str | None = None,
    ) -> dict[str, Any] | None:
        record = self.db.delete_memory(
            namespace=namespace,
            user_id=identity.user_id,
            memory_key=memory_key,
        )
        if record is None:
            return None
        if fault_mode == "stale_vector_memory":
            # Leave the stale vector in place to simulate index lag.
            return record
        try:
            await asyncio.to_thread(self.ensure_collection)
            await asyncio.to_thread(
                self.qdrant.delete,
                collection_name=self.collection_name,
                points_selector=qm.PointIdsList(points=[self._point_id(record["memory_id"])]),
                wait=True,
            )
        except Exception:
            pass
        return record

    async def _upsert_vector(self, record: dict[str, Any]) -> None:
        await asyncio.to_thread(self.ensure_collection)
        text = f"{record['memory_key']}: {record['value']}"
        vec, _ = await self.embedder.embed_query(text)
        pt = qm.PointStruct(
            id=self._point_id(record["memory_id"]),
            vector=vec,
            payload={
                "namespace": record["namespace"],
                "memory_id": record["memory_id"],
                "user_id": record["user_id"],
                "tenant_id": record["tenant_id"],
                "memory_key": record["memory_key"],
                "value": record["value"],
                "version": int(record["version"]),
            },
        )
        await asyncio.to_thread(
            self.qdrant.upsert,
            collection_name=self.collection_name,
            points=[pt],
            wait=True,
        )

    async def search_relevant(
        self,
        query: str,
        identity: Identity,
        namespace: str = "default",
        top_k: int | None = None,
        fault_mode: str | None = None,
    ) -> MemorySearchResult:
        k = top_k or self.config.memory.top_k

        if fault_mode == "qdrant_unavailable":
            active = self.db.list_active_memories(namespace=namespace, user_id=identity.user_id)[:k]
            return MemorySearchResult(
                memories=active,
                raw_vector_hits=0,
                stale_or_deleted_filtered=0,
                degraded=True,
                error="Vector store unavailable; fell back to PostgreSQL active memories",
            )

        try:
            await asyncio.to_thread(self.ensure_collection)
            q_vec, _ = await self.embedder.embed_query(query)
            q_filter = qm.Filter(
                must=[
                    qm.FieldCondition(key="namespace", match=qm.MatchValue(value=namespace)),
                    qm.FieldCondition(key="user_id", match=qm.MatchValue(value=identity.user_id)),
                    qm.FieldCondition(
                        key="tenant_id", match=qm.MatchValue(value=identity.tenant_id)
                    ),
                ]
            )
            response = await asyncio.to_thread(
                self.qdrant.query_points,
                collection_name=self.collection_name,
                query=q_vec,
                query_filter=q_filter,
                limit=max(k * 2, 10),
                with_payload=True,
            )
            hits = list(response.points)
        except Exception as exc:
            active = self.db.list_active_memories(namespace=namespace, user_id=identity.user_id)[:k]
            return MemorySearchResult(
                memories=active,
                raw_vector_hits=0,
                stale_or_deleted_filtered=0,
                degraded=True,
                error=f"Vector store error during memory lookup: {exc}",
            )

        if not hits:
            return MemorySearchResult(
                memories=[],
                raw_vector_hits=0,
                stale_or_deleted_filtered=0,
            )

        # A vector may outlive a deleted or updated memory.
        hit_ids = [str(pt.payload.get("memory_id")) for pt in hits if pt.payload]
        truth_map = self.db.get_memories_by_ids(
            namespace=namespace, user_id=identity.user_id, memory_ids=hit_ids
        )

        verified: list[dict[str, Any]] = []
        stale_filtered = 0
        seen_ids: set[str] = set()
        for pt in hits:
            payload = pt.payload or {}
            mid = str(payload.get("memory_id", ""))
            if not mid or mid in seen_ids:
                continue
            seen_ids.add(mid)
            truth = truth_map.get(mid)
            if truth is None or truth.get("is_deleted"):
                stale_filtered += 1
                continue
            if truth["user_id"] != identity.user_id or truth["tenant_id"] != identity.tenant_id:
                stale_filtered += 1
                continue
            vec_version = int(payload.get("version", -1))
            if vec_version != int(truth["version"]):
                stale_filtered += 1
            if float(pt.score) < self.config.memory.min_score and len(verified) > 0:
                continue
            verified.append(
                {
                    "memory_id": truth["memory_id"],
                    "memory_key": truth["memory_key"],
                    "value": truth["value"],
                    "version": int(truth["version"]),
                    "score": round(float(pt.score), 5),
                }
            )
            if len(verified) >= k:
                break

        return MemorySearchResult(
            memories=verified,
            raw_vector_hits=len(hits),
            stale_or_deleted_filtered=stale_filtered,
        )

    async def reindex_namespace(self, namespace: str = "default") -> dict[str, int]:
        """Rebuild Qdrant memory vectors strictly from non-deleted PostgreSQL rows."""
        await asyncio.to_thread(self.ensure_collection)
        await self.delete_namespace_vectors(namespace)
        active = self.db.list_active_memories(namespace=namespace)
        if not active:
            return {"reindexed": 0}
        texts = [f"{r['memory_key']}: {r['value']}" for r in active]
        emb_res = await self.embedder.embed_documents(texts)
        points = [
            qm.PointStruct(
                id=self._point_id(rec["memory_id"]),
                vector=vec,
                payload={
                    "namespace": rec["namespace"],
                    "memory_id": rec["memory_id"],
                    "user_id": rec["user_id"],
                    "tenant_id": rec["tenant_id"],
                    "memory_key": rec["memory_key"],
                    "value": rec["value"],
                    "version": int(rec["version"]),
                },
            )
            for rec, vec in zip(active, emb_res.vectors, strict=True)
        ]
        await asyncio.to_thread(
            self.qdrant.upsert,
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )
        return {"reindexed": len(points)}

    async def delete_namespace_vectors(self, namespace: str) -> None:
        try:
            await asyncio.to_thread(
                self.qdrant.delete,
                collection_name=self.collection_name,
                points_selector=qm.FilterSelector(
                    filter=qm.Filter(
                        must=[
                            qm.FieldCondition(
                                key="namespace", match=qm.MatchValue(value=namespace)
                            )
                        ]
                    )
                ),
                wait=True,
            )
        except Exception:
            pass
