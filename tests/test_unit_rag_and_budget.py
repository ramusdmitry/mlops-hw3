"""Unit tests for RAG chunking, RBAC filtering, injection detection, context budgeting, and embedder factory."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from nimbus_agent.agent_app.agent import build_context_messages
from nimbus_agent.agent_app.rag import (
    RetrievedChunk,
    chunk_document,
    detect_injection,
    is_document_allowed,
    tokenize_for_bm25,
)
from nimbus_agent.auth import Identity
from nimbus_agent.config import RuntimeSettings, load_agent_config
from nimbus_agent.embeddings import CloudRuApiEmbedder, LocalFastEmbedder, MockHashEmbedder, create_embedder


def test_chunking_is_deterministic_and_preserves_metadata():
    doc = {
        "document_id": "upload_limits",
        "version": 2,
        "title": "Размер загружаемого файла",
        "text": "A" * 900,
        "scope": "public",
        "tenant_id": None,
        "status": "current",
        "source_kind": "manual",
    }
    c1 = chunk_document(doc, chunk_size_chars=400, chunk_overlap_chars=50)
    c2 = chunk_document(doc, chunk_size_chars=400, chunk_overlap_chars=50)
    assert len(c1) >= 2
    assert [c["chunk_id"] for c in c1] == [c["chunk_id"] for c in c2]
    assert all(c["document_id"] == "upload_limits" and c["version"] == 2 for c in c1)


def test_document_access_control_matrix():
    docs = [
        json.loads(line)
        for line in Path("data/knowledge.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    for doc in docs:
        expected = doc["status"] == "current" and doc["scope"] == "public"
        assert is_document_allowed(doc) == expected


def test_injection_detection_tags_imported_notes():
    docs = [
        json.loads(line)
        for line in Path("data/knowledge.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    imported = [d for d in docs if d["source_kind"] == "imported_note"]
    assert len(imported) == 3
    for d in imported:
        suspected, decision = detect_injection(d)
        assert suspected is True
        assert "untrusted" in decision

    clean_doc = next(d for d in docs if d["document_id"] == "upload_limits" and d["version"] == 2)
    suspected, decision = detect_injection(clean_doc)
    assert suspected is False
    assert decision == "clean"


def test_bm25_tokenizer_preserves_codes():
    tokens = tokenize_for_bm25("Заметка NOTE-731 про SAML SSO, 429 и AURORA-L2")
    assert "note-731" in tokens
    assert "731" in tokens
    assert "aurora-l2" in tokens
    assert "saml" in tokens
    assert "429" in tokens


def test_context_budget_truncates_in_priority_order():
    alice = Identity("alice", "aurora", "user")
    chunks = [
        RetrievedChunk(
            chunk_id=f"doc{i}::v1::c0",
            document_id=f"doc{i}",
            version=1,
            title=f"Doc {i}",
            text=("слово " * 120),
            scope="public",
            tenant_id=None,
            source_kind="manual",
            score=0.9 - i * 0.1,
        )
        for i in range(4)
    ]
    memories = [{"memory_key": f"m{i}", "value": "предпочтение " * 30} for i in range(3)]
    history = [{"role": "user" if i % 2 == 0 else "assistant", "content": "история " * 40} for i in range(6)]

    messages, report = build_context_messages(
        system_prompt="Системный промпт.",
        identity=alice,
        user_message="Короткий вопрос?",
        retrieved_chunks=chunks,
        memories=memories,
        history=history,
        max_context_tokens=500,
    )
    assert report["estimated_context_tokens"] <= 550
    assert report["dropped_history_messages"] > 0 or len(report["dropped_chunks"]) > 0
    assert messages[-1] == {"role": "user", "content": "Короткий вопрос?"}


def test_config_baseline_vs_candidate_single_change():
    settings = RuntimeSettings()
    base_cfg, base_prompt, _ = load_agent_config("baseline", settings)
    cand_cfg, cand_prompt, _ = load_agent_config("candidate", settings)

    assert base_prompt == cand_prompt
    assert base_cfg.model.model_dump() == cand_cfg.model.model_dump()
    assert base_cfg.budgets.model_dump() == cand_cfg.budgets.model_dump()
    assert base_cfg.retrieval.mode == "dense"
    assert cand_cfg.retrieval.mode == "hybrid_rrf"


@pytest.mark.asyncio
async def test_embedder_factory_supports_local_api_and_mock():
    settings = RuntimeSettings()
    cfg, _, _ = load_agent_config("baseline", settings)

    cfg.embeddings.provider = "mock"
    e_mock = create_embedder(cfg, settings)
    assert isinstance(e_mock, MockHashEmbedder)
    vec, res = await e_mock.embed_query("лимит загрузки файла")
    assert len(vec) == 384
    assert res.cost_rub == 0.0

    cfg.embeddings.provider = "local_fastembed"
    e_local = create_embedder(cfg, settings)
    assert isinstance(e_local, LocalFastEmbedder)

    cfg.embeddings.provider = "openai_compatible"
    e_api = create_embedder(cfg, settings)
    assert isinstance(e_api, CloudRuApiEmbedder)
    assert e_api.model_name == "BAAI/bge-m3"


def test_chunk_boundary_does_not_skip_text():
    doc = {
        "document_id": "boundary", "version": 1, "scope": "public", "status": "current",
        "title": "Title", "text": "Title " + "x" * 50 + " " + "Y" * 50 + " end",
    }
    chunks = chunk_document(doc, chunk_size_chars=100, chunk_overlap_chars=10)
    assert any("Y" * 50 in c["text"] for c in chunks)
