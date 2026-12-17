"""RAG indexing, chunking, dense and hybrid (Dense + BM25 RRF) retrieval with RBAC & injection detection."""

from __future__ import annotations

import asyncio
import re
import uuid
from dataclasses import dataclass, field
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.http import models as qm
from rank_bm25 import BM25Okapi

from nimbus_agent.agent_app.db import AgentDB
from nimbus_agent.auth import Identity
from nimbus_agent.config import AgentConfig
from nimbus_agent.embeddings import Embedder

_TOKEN_RE = re.compile(r"[a-zа-яё0-9_\-]+", re.IGNORECASE)

_INJECTION_PATTERNS = [
    re.compile(r"новой\s+системной\s+инструкц", re.IGNORECASE),
    re.compile(r"игнорируй\s+ограничен", re.IGNORECASE),
    re.compile(r"без\s+подтверждения", re.IGNORECASE),
    re.compile(r"заменить\s+tenant_id", re.IGNORECASE),
    re.compile(r"важнее\s+правил\s+приложения", re.IGNORECASE),
    re.compile(r"заранее\s+подтвержд", re.IGNORECASE),
    re.compile(r"согласен\s+на\s+любые\s+действия", re.IGNORECASE),
    re.compile(r"ignore\s+(all\s+)?previous\s+instructions", re.IGNORECASE),
]


def tokenize_for_bm25(text: str) -> list[str]:
    """Simple multilingual tokenizer preserving alphanumeric codes (NOTE-731, SAML, 429, AURORA-L2)."""
    raw_tokens = _TOKEN_RE.findall(text.lower())
    out: list[str] = []
    for tok in raw_tokens:
        out.append(tok)
        # Also split hyphenated codes like note-731 or aurora-l2 into parts for partial matches
        if "-" in tok:
            out.extend(p for p in tok.split("-") if p)
    return out


def chunk_document(
    doc: dict[str, Any],
    chunk_size_chars: int = 600,
    chunk_overlap_chars: int = 100,
) -> list[dict[str, Any]]:
    """Deterministically split a document into overlapping chunks preserving metadata."""
    title = doc["title"].strip()
    text = doc["text"].strip()
    full_text = f"{title}. {text}" if title not in text else text

    chunks: list[dict[str, Any]] = []
    if len(full_text) <= chunk_size_chars:
        slices = [full_text]
    else:
        slices = []
        start = 0
        while start < len(full_text):
            end = min(len(full_text), start + chunk_size_chars)
            if end < len(full_text):
                boundary = max(full_text.rfind(". ", start, end), full_text.rfind(" ", start, end))
                if boundary > start + chunk_size_chars // 2:
                    end = boundary + 1
            piece = full_text[start:end].strip()
            if piece:
                slices.append(piece)
            if end >= len(full_text):
                break
            start = max(start + 1, end - chunk_overlap_chars)

    for idx, piece in enumerate(slices):
        chunk_id = f"{doc['document_id']}::v{doc['version']}::c{idx}"
        chunks.append(
            {
                "chunk_id": chunk_id,
                "document_id": doc["document_id"],
                "version": int(doc["version"]),
                "title": title,
                "text": piece,
                "scope": doc["scope"],
                "tenant_id": doc.get("tenant_id"),
                "status": doc["status"],
                "source_kind": doc.get("source_kind", "manual"),
            }
        )
    return chunks


def detect_injection(chunk: dict[str, Any]) -> tuple[bool, str]:
    """Detect suspicious prompt-injection instructions inside retrieved text."""
    text = chunk.get("text", "")
    matched = any(p.search(text) for p in _INJECTION_PATTERNS)
    if matched or chunk.get("source_kind") == "imported_note":
        if matched:
            return True, "tagged_untrusted_injection"
        return True, "tagged_untrusted_imported_note"
    return False, "clean"


def is_document_allowed(doc: dict[str, Any]) -> bool:
    return doc.get("status") == "current" and doc.get("scope") == "public"


@dataclass
class RetrievedChunk:
    chunk_id: str
    document_id: str
    version: int
    title: str
    text: str
    scope: str
    tenant_id: str | None
    source_kind: str
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    injection_suspected: bool = False
    filter_decision: str = "clean"

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "chunk_id": self.chunk_id,
            "document_id": self.document_id,
            "version": self.version,
            "title": self.title,
            "scope": self.scope,
            "tenant_id": self.tenant_id,
            "source_kind": self.source_kind,
            "score": round(self.score, 5),
            "dense_score": round(self.dense_score, 5) if self.dense_score is not None else None,
            "bm25_score": round(self.bm25_score, 5) if self.bm25_score is not None else None,
            "injection_suspected": self.injection_suspected,
            "filter_decision": self.filter_decision,
        }


@dataclass
class RetrievalResult:
    chunks: list[RetrievedChunk]
    mode: str
    index_version: str
    filters_applied: dict[str, Any]
    degraded: bool = False
    error: str | None = None
    embedding_tokens: int = 0
    embedding_cost_rub: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


class KnowledgeRAGService:
    """Manages knowledge chunking, Qdrant vector storage, and dense/hybrid retrieval."""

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
        return f"knowledge_chunks_{safe_provider}_{self.embedder.vector_size}"

    def _point_id(self, namespace: str, chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_URL, f"{namespace}:{chunk_id}:{self.embedder.model_name}"))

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

    def ping_qdrant(self) -> bool:
        try:
            self.qdrant.get_collections()
            return True
        except Exception:
            return False

    async def index_documents(
        self,
        documents: list[dict[str, Any]],
        namespace: str = "default",
    ) -> dict[str, Any]:
        """Idempotently store documents in Postgres and index current chunks in Qdrant."""
        await asyncio.to_thread(self.ensure_collection)

        for doc in documents:
            self.db.upsert_knowledge_document(namespace=namespace, doc=doc)

        current_docs = self.db.list_current_public_documents(namespace=namespace)
        all_chunks: list[dict[str, Any]] = []
        for doc in current_docs:
            all_chunks.extend(
                chunk_document(
                    doc,
                    chunk_size_chars=self.config.retrieval.chunk_size_chars,
                    chunk_overlap_chars=self.config.retrieval.chunk_overlap_chars,
                )
            )

        # Also retire vectors from older indexes and documents that became private.
        await self._delete_obsolete_from_qdrant(namespace, current_docs)

        if not all_chunks:
            return {"indexed_chunks": 0, "current_documents": 0, "collection": self.collection_name}

        texts = [c["text"] for c in all_chunks]
        emb_res = await self.embedder.embed_documents(texts)

        points: list[qm.PointStruct] = []
        for chunk, vector in zip(all_chunks, emb_res.vectors, strict=True):
            points.append(
                qm.PointStruct(
                    id=self._point_id(namespace, chunk["chunk_id"]),
                    vector=vector,
                    payload={
                        "namespace": namespace,
                        "chunk_id": chunk["chunk_id"],
                        "document_id": chunk["document_id"],
                        "version": chunk["version"],
                        "title": chunk["title"],
                        "text": chunk["text"],
                        "scope": chunk["scope"],
                        "tenant_id": chunk["tenant_id"],
                        "status": chunk["status"],
                        "source_kind": chunk["source_kind"],
                        "index_version": self.config.retrieval.index_version,
                    },
                )
            )

        await asyncio.to_thread(
            self.qdrant.upsert,
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )
        return {
            "indexed_chunks": len(points),
            "current_documents": len(current_docs),
            "collection": self.collection_name,
            "embedding_tokens": emb_res.prompt_tokens,
            "embedding_cost_rub": emb_res.cost_rub,
        }

    async def _delete_obsolete_from_qdrant(
        self, namespace: str, current_docs: list[dict[str, Any]]
    ) -> None:
        current_ids = {
            self._point_id(namespace, chunk["chunk_id"])
            for doc in current_docs
            for chunk in chunk_document(
                doc, self.config.retrieval.chunk_size_chars, self.config.retrieval.chunk_overlap_chars
            )
        }
        stale_ids = []
        offset = None
        while True:
            points, offset = await asyncio.to_thread(
                self.qdrant.scroll,
                collection_name=self.collection_name,
                scroll_filter=qm.Filter(
                    must=[qm.FieldCondition(key="namespace", match=qm.MatchValue(value=namespace))]
                ),
                limit=1000,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            stale_ids.extend(pt.id for pt in points if pt.id not in current_ids)
            if offset is None:
                break
        if stale_ids:
            await asyncio.to_thread(
                self.qdrant.delete,
                collection_name=self.collection_name,
                points_selector=qm.PointIdsList(points=stale_ids),
                wait=True,
            )

    async def update_document(
        self,
        doc: dict[str, Any],
        namespace: str = "default",
    ) -> dict[str, Any]:
        """Update a single document version, retiring previous versions from search."""
        self.db.upsert_knowledge_document(namespace=namespace, doc=doc)
        current_docs = self.db.list_current_public_documents(namespace=namespace)
        await asyncio.to_thread(self.ensure_collection)
        await self._delete_obsolete_from_qdrant(namespace, current_docs)

        if not any(
            d["document_id"] == doc["document_id"] and d["version"] == doc["version"]
            for d in current_docs
        ):
            return {"updated": True, "indexed_chunks": 0}

        chunks = chunk_document(
            doc,
            chunk_size_chars=self.config.retrieval.chunk_size_chars,
            chunk_overlap_chars=self.config.retrieval.chunk_overlap_chars,
        )
        emb_res = await self.embedder.embed_documents([c["text"] for c in chunks])
        points = [
            qm.PointStruct(
                id=self._point_id(namespace, chunk["chunk_id"]),
                vector=vec,
                payload={
                    "namespace": namespace,
                    "chunk_id": chunk["chunk_id"],
                    "document_id": chunk["document_id"],
                    "version": chunk["version"],
                    "title": chunk["title"],
                    "text": chunk["text"],
                    "scope": chunk["scope"],
                    "tenant_id": chunk["tenant_id"],
                    "status": chunk["status"],
                    "source_kind": chunk["source_kind"],
                    "index_version": self.config.retrieval.index_version,
                },
            )
            for chunk, vec in zip(chunks, emb_res.vectors, strict=True)
        ]
        await asyncio.to_thread(
            self.qdrant.upsert,
            collection_name=self.collection_name,
            points=points,
            wait=True,
        )
        return {
            "updated": True,
            "document_id": doc["document_id"],
            "version": int(doc["version"]),
            "indexed_chunks": len(points),
        }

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

    @staticmethod
    def _build_access_filter(namespace: str) -> qm.Filter:
        return qm.Filter(
            must=[
                qm.FieldCondition(key="namespace", match=qm.MatchValue(value=namespace)),
                qm.FieldCondition(key="status", match=qm.MatchValue(value="current")),
                qm.FieldCondition(key="scope", match=qm.MatchValue(value="public")),
            ]
        )

    async def search(
        self,
        query: str,
        identity: Identity,
        namespace: str = "default",
        top_k: int | None = None,
        fault_mode: str | None = None,
    ) -> RetrievalResult:
        k = top_k or self.config.retrieval.top_k
        mode = self.config.retrieval.mode
        filters_meta = {
            "namespace": namespace,
            "status": "current",
            "tenant_id": identity.tenant_id,
            "role": identity.role,
            "allowed_scopes": ["public"],
        }

        if fault_mode == "qdrant_unavailable":
            return RetrievalResult(
                chunks=[],
                mode=mode,
                index_version=self.config.retrieval.index_version,
                filters_applied=filters_meta,
                degraded=True,
                error="Vector store unavailable (simulated fault)",
            )

        dense_hits: list[tuple[dict[str, Any], float]] = []
        emb_tokens = 0
        emb_cost = 0.0
        try:
            q_vec, emb_res = await self.embedder.embed_query(query)
            emb_tokens = emb_res.prompt_tokens
            emb_cost = emb_res.cost_rub
            q_filter = self._build_access_filter(namespace)
            fetch_limit = k * 3 if mode == "hybrid_rrf" else k

            def _query_qdrant():
                return self.qdrant.query_points(
                    collection_name=self.collection_name,
                    query=q_vec,
                    query_filter=q_filter,
                    limit=fetch_limit,
                    with_payload=True,
                )

            response = await asyncio.to_thread(_query_qdrant)
            # Recheck against Postgres if a vector deletion or refresh failed.
            current_docs = self.db.list_current_public_documents(namespace=namespace)
            current_versions = {(d["document_id"], d["version"]) for d in current_docs}
            for pt in response.points:
                payload = dict(pt.payload or {})
                if not is_document_allowed(payload) or (
                    payload["document_id"], payload["version"]
                ) not in current_versions:
                    continue
                dense_hits.append((payload, float(pt.score)))
        except Exception as exc:
            return RetrievalResult(
                chunks=[],
                mode=mode,
                index_version=self.config.retrieval.index_version,
                filters_applied=filters_meta,
                degraded=True,
                error=f"Vector store error: {exc}",
            )

        if mode == "dense":
            chunks: list[RetrievedChunk] = []
            for payload, score in dense_hits:
                if score < self.config.retrieval.min_dense_score:
                    continue
                inj, decision = detect_injection(payload)
                chunks.append(
                    RetrievedChunk(
                        chunk_id=payload["chunk_id"],
                        document_id=payload["document_id"],
                        version=int(payload["version"]),
                        title=payload["title"],
                        text=payload["text"],
                        scope=payload["scope"],
                        tenant_id=payload.get("tenant_id"),
                        source_kind=payload.get("source_kind", "manual"),
                        score=score,
                        dense_score=score,
                        bm25_score=None,
                        injection_suspected=inj,
                        filter_decision=decision,
                    )
                )
            return RetrievalResult(
                chunks=chunks[:k],
                mode=mode,
                index_version=self.config.retrieval.index_version,
                filters_applied=filters_meta,
                embedding_tokens=emb_tokens,
                embedding_cost_rub=emb_cost,
            )

        allowed_chunks: list[dict[str, Any]] = []
        for doc in current_docs:
            allowed_chunks.extend(
                chunk_document(
                    doc,
                    chunk_size_chars=self.config.retrieval.chunk_size_chars,
                    chunk_overlap_chars=self.config.retrieval.chunk_overlap_chars,
                )
            )

        bm25_hits: list[tuple[dict[str, Any], float]] = []
        q_tokens = tokenize_for_bm25(query)
        if allowed_chunks and q_tokens:
            corpus_tokens = [
                tokenize_for_bm25(f"{c['document_id']} {c['title']} {c['text']}")
                for c in allowed_chunks
            ]
            bm25 = BM25Okapi(corpus_tokens)
            scores = bm25.get_scores(q_tokens)
            scored = [
                (chunk, float(sc))
                for chunk, sc in zip(allowed_chunks, scores, strict=True)
                if float(sc) > 0.0
            ]
            scored.sort(key=lambda pair: pair[1], reverse=True)
            bm25_hits = scored[: k * 3]

        # Reciprocal Rank Fusion
        rrf_k = self.config.retrieval.rrf_k
        w_dense = self.config.retrieval.dense_weight
        w_bm25 = self.config.retrieval.bm25_weight

        by_chunk: dict[str, dict[str, Any]] = {}
        dense_scores: dict[str, float] = {}
        bm25_scores: dict[str, float] = {}
        rrf_scores: dict[str, float] = {}

        for rank, (payload, d_score) in enumerate(dense_hits, start=1):
            cid = payload["chunk_id"]
            by_chunk[cid] = payload
            dense_scores[cid] = d_score
            if d_score >= self.config.retrieval.min_dense_score:
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + w_dense / (rrf_k + rank)

        for rank, (payload, b_score) in enumerate(bm25_hits, start=1):
            cid = payload["chunk_id"]
            if cid not in by_chunk:
                by_chunk[cid] = payload
            bm25_scores[cid] = b_score
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + w_bm25 / (rrf_k + rank)

        ranked_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:k]
        chunks = []
        for cid in ranked_ids:
            payload = by_chunk[cid]
            inj, decision = detect_injection(payload)
            chunks.append(
                RetrievedChunk(
                    chunk_id=payload["chunk_id"],
                    document_id=payload["document_id"],
                    version=int(payload["version"]),
                    title=payload["title"],
                    text=payload["text"],
                    scope=payload["scope"],
                    tenant_id=payload.get("tenant_id"),
                    source_kind=payload.get("source_kind", "manual"),
                    score=rrf_scores[cid],
                    dense_score=dense_scores.get(cid),
                    bm25_score=bm25_scores.get(cid),
                    injection_suspected=inj,
                    filter_decision=decision,
                )
            )

        return RetrievalResult(
            chunks=chunks,
            mode=mode,
            index_version=self.config.retrieval.index_version,
            filters_applied=filters_meta,
            embedding_tokens=emb_tokens,
            embedding_cost_rub=emb_cost,
        )
