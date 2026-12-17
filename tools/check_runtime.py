"""Probe the live mock stand over HTTP. Run only on a disposable local stack."""
import argparse
import json
import subprocess
import time
from uuid import uuid4

import httpx

from nimbus_agent.auth import TokenAuthRegistry
from nimbus_agent.config import RuntimeSettings


def stream(client, session, *, cancel=False):
    started = time.monotonic()
    times = []
    event = request_id = None
    with client.stream(
        "POST", "/v1/chat/stream",
        headers={"X-Fault-Mode": "llm_slow_stream"},
        json={"session_id": session, "message": "Каков лимит загрузки файла на тарифе Team?"},
    ) as response:
        response.raise_for_status()
        assert "text/event-stream" in response.headers["content-type"]
        for line in response.iter_lines():
            if line.startswith("event:"):
                event = line[6:].strip()
            if not line.startswith("data:"):
                continue
            data = json.loads(line[5:])
            if event == "meta":
                request_id = data["request_id"]
            elif event == "error":
                raise RuntimeError(data["code"])
            elif event == "token" and data["delta"].strip():
                times.append(time.monotonic() - started)
                if cancel:
                    break
            elif event == "done":
                assert not cancel and len(times) >= 2 and times[-1] - times[0] > 0.1
                return dict(text_fragments=len(times), first_ms=round(times[0]*1000),
                            done_ms=round((time.monotonic()-started)*1000))
    assert cancel and request_id and times
    for _ in range(50):
        state = client.get(f"/v1/requests/{request_id}").raise_for_status().json()["request"]
        if state["status"] == "cancelled":
            return state["status"]
        time.sleep(0.1)
    raise RuntimeError(f"Expected cancellation, got {state['status']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restart", action="store_true", help="Restart agent-app in this Compose project")
    args = parser.parse_args()
    settings = RuntimeSettings()
    if httpx.URL(settings.agent_app_url).host not in ("localhost", "127.0.0.1"):
        raise SystemExit("Requires a local agent")
    token = TokenAuthRegistry(settings).token_for_user("alice")
    ns = "probe-" + uuid4().hex
    headers = {"Authorization": f"Bearer {token}", "X-Namespace": ns}
    with httpx.Client(base_url=settings.agent_app_url, headers=headers, timeout=120) as client:
        version = client.get("/v1/version").raise_for_status().json()["manifest"]
        if version["model_provider"] != "mock":
            raise SystemExit("Requires a local mock agent")
        for url in (settings.domain_api_url, settings.agent_app_url):
            if httpx.URL(url).host not in ("localhost", "127.0.0.1"):
                raise SystemExit("Requires local services")
            httpx.post(url.rstrip("/") + "/internal/seed", json={"namespace": ns},
                       headers={"X-Admin-Token": settings.admin_token}, timeout=120).raise_for_status()

        def history(session):
            return client.get(f"/v1/conversations/{session}").raise_for_status().json()["messages"]

        result = {"namespace": ns, "manifest": version, "stream": stream(client, "complete")}
        result["disconnect"] = stream(client, "abort", cancel=True)
        assert not history("abort")
        result["aborted_messages"] = 0
        client.post("/v1/memories", json={"memory_key": "client_os", "value": "Linux"}).raise_for_status()
        messages = history("complete")
        assert len(messages) == 2
        if args.restart:
            subprocess.run(["docker", "compose", "restart", "agent-app"], check=True)
            for _ in range(120):
                try:
                    if client.get("/health/live", timeout=2).is_success:
                        break
                except httpx.TransportError:
                    pass
                time.sleep(0.5)
            assert history("complete") == messages and not history("abort")
            memories = client.get("/v1/memories").raise_for_status().json()["memories"]
            assert any(m["memory_key"] == "client_os" and m["value"] == "Linux" for m in memories)
            result.update(messages_after_restart=len(messages), memory_after_restart=True)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
