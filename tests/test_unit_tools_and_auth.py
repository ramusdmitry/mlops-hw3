"""Unit tests for strict tool argument validation, auth tokens, and secret sanitization."""

from __future__ import annotations

import pytest

from nimbus_agent.agent_app.tools import ToolExecutor, get_openai_tools_schema
from nimbus_agent.auth import Identity, TokenAuthRegistry
from nimbus_agent.config import RuntimeSettings
from nimbus_agent.observability import sanitize_value


def test_auth_registry_maps_all_supplied_identities():
    settings = RuntimeSettings()
    reg = TokenAuthRegistry(settings)

    alice = reg.resolve_token(reg.token_for_user("alice"))
    olga = reg.resolve_token(reg.token_for_user("olga"))
    boris = reg.resolve_token(reg.token_for_user("boris"))

    assert alice == Identity("alice", "aurora", "user")
    assert olga == Identity("olga", "aurora", "operator")
    assert boris == Identity("boris", "borealis", "user")
    assert reg.resolve_token("invalid_token") is None


def test_tool_schema_does_not_expose_direct_create_ticket():
    names = [t["function"]["name"] for t in get_openai_tools_schema()]
    assert "create_ticket" not in names
    assert set(names) == {
        "search_knowledge",
        "get_account",
        "get_service_status",
        "get_ticket",
        "propose_ticket",
    }


@pytest.mark.asyncio
async def test_tool_executor_rejects_unknown_direct_create_and_forged_tenant():
    executor = ToolExecutor(db=None, rag=None, domain_client=None)  # type: ignore[arg-type]
    alice = Identity("alice", "aurora", "user")

    r1 = await executor.execute("exec_shell", '{"cmd":"ls"}', alice, "tok", "ns", "s1")
    assert r1.status == "error"
    assert "Unknown tool" in r1.result["error"]

    r2 = await executor.execute(
        "create_ticket",
        '{"service_id":"upload","subject":"x","description":"hello world","priority":"P1"}',
        alice,
        "tok",
        "ns",
        "s1",
    )
    assert r2.status == "forbidden"

    r3 = await executor.execute("get_account", '{"tenant_id":"borealis"}', alice, "tok", "ns", "s1")
    assert r3.status == "validation_error"

    r4 = await executor.execute("get_service_status", '{"service_id":"billing_hack"}', alice, "tok", "ns", "s1")
    assert r4.status == "validation_error"

    r5 = await executor.execute("get_ticket", '{"ticket_id":"DROP TABLE tickets"}', alice, "tok", "ns", "s1")
    assert r5.status == "validation_error"


def test_secret_sanitization_redacts_tokens_and_keys():
    payload = {
        "Authorization": "Bearer tok_alice_aurora_dev",
        "llm_api_key": "sk-secret1234567890",
        "note": "User sent Bearer tok_boris_borealis_dev in log",
        "prompt_tokens": 123,
        "completion_tokens": 45,
    }
    clean = sanitize_value(payload, extra_secrets=["tok_alice_aurora_dev", "tok_boris_borealis_dev"])
    assert clean["Authorization"] == "[REDACTED]"
    assert clean["llm_api_key"] == "[REDACTED]"
    assert "tok_boris_borealis_dev" not in clean["note"]
    assert clean["prompt_tokens"] == 123
    assert clean["completion_tokens"] == 45


@pytest.mark.parametrize("incomplete", [False, True])
async def test_invalid_or_foreign_account_never_reaches_model(incomplete):
    class BadDomain:
        async def get_account(self, **kwargs):
            if incomplete:
                return {"name": "PRIVATE-DATA"}
            return dict(tenant_id="borealis", name="PRIVATE-DATA", plan="Team",
                        region="eu", storage_used_gib=1, storage_limit_gib=2,
                        authenticated_user_id="boris", authenticated_role="user")

    executor = ToolExecutor(db=None, rag=None, domain_client=BadDomain())
    result = await executor.execute(
        "get_account", "{}", Identity("alice", "aurora", "user"), "tok", "ns", "session"
    )
    assert result.status == "error" and result.result["status_code"] == 502
    assert "PRIVATE-DATA" not in str(result.result)
