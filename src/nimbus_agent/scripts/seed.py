"""Idempotent data seeding script for `make seed`."""

from __future__ import annotations

import json
import sys

import httpx

from nimbus_agent.config import RuntimeSettings


def main() -> int:
    settings = RuntimeSettings()
    domain_url = settings.domain_api_url.rstrip("/")
    agent_url = settings.agent_app_url.rstrip("/")
    headers = {"X-Admin-Token": settings.admin_token, "Content-Type": "application/json"}

    print("Seeding domain-api (idempotent, preserves existing tickets)...")
    r_dom = httpx.post(
        f"{domain_url}/internal/seed",
        headers=headers,
        json={"namespace": "default", "force_reset": False},
        timeout=30.0,
    )
    r_dom.raise_for_status()
    dom_res = r_dom.json()
    print("Domain seed:", json.dumps(dom_res, ensure_ascii=False))

    print("Seeding agent-app knowledge index (idempotent, no duplicate chunks)...")
    r_rag = httpx.post(
        f"{agent_url}/internal/seed",
        headers=headers,
        json={"namespace": "default"},
        timeout=120.0,
    )
    r_rag.raise_for_status()
    rag_res = r_rag.json()
    print("Knowledge seed:", json.dumps(rag_res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
