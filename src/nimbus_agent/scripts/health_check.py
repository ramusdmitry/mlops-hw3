"""Operational health check script for `make health`."""

from __future__ import annotations

import json
import sys

import httpx

from nimbus_agent.config import RuntimeSettings


def main() -> int:
    settings = RuntimeSettings()
    agent_url = settings.agent_app_url.rstrip("/")
    domain_url = settings.domain_api_url.rstrip("/")
    phoenix_url = settings.phoenix_ui_url.rstrip("/")

    report: dict = {"mandatory_ok": True}

    try:
        r = httpx.get(f"{domain_url}/health", timeout=5.0)
        report["domain_api"] = {"ok": r.status_code == 200, "body": r.json()}
        if r.status_code != 200:
            report["mandatory_ok"] = False
    except Exception as exc:
        report["domain_api"] = {"ok": False, "error": str(exc)}
        report["mandatory_ok"] = False

    try:
        r = httpx.get(f"{agent_url}/health", params={"check_llm": "true"}, timeout=15.0)
        body = r.json()
        report["agent_app"] = {
            "ok": r.status_code == 200,
            "status": body.get("status"),
            "dependencies": body.get("dependencies"),
            "manifest": body.get("manifest"),
        }
        report["llm_availability"] = body.get("llm")
        if r.status_code != 200:
            report["mandatory_ok"] = False
    except Exception as exc:
        report["agent_app"] = {"ok": False, "error": str(exc)}
        report["llm_availability"] = {"available": False, "reason": "agent-app unreachable"}
        report["mandatory_ok"] = False

    try:
        r = httpx.get(f"{phoenix_url}/healthz", timeout=3.0)
        report["phoenix"] = {"ok": r.status_code == 200, "ui_url": phoenix_url}
    except Exception as exc:
        report["phoenix"] = {"ok": False, "ui_url": phoenix_url, "error": str(exc)}

    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("---")
    llm = report.get("llm_availability") or {}
    print(
        f"Mandatory services: {'OK' if report['mandatory_ok'] else 'FAILED'} | "
        f"LLM ({llm.get('provider')}/{llm.get('model_id')}): "
        f"{'AVAILABLE' if llm.get('available') else 'UNAVAILABLE (' + str(llm.get('reason', 'unknown')) + ')'}"
    )
    return 0 if report["mandatory_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
