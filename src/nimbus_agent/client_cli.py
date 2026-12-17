"""Minimal interactive and scriptable CLI client for NimbusDesk Support Agent."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from typing import Any

import httpx

from nimbus_agent.auth import TokenAuthRegistry
from nimbus_agent.config import RuntimeSettings


def stream_message(
    base_url: str,
    token: str,
    session_id: str,
    message: str,
    namespace: str = "default",
    idempotency_key: str | None = None,
    fault_mode: str | None = None,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Namespace": namespace,
        "Content-Type": "application/json",
    }
    if idempotency_key:
        headers["Idempotency-Key"] = idempotency_key
    if fault_mode:
        headers["X-Fault-Mode"] = fault_mode

    result: dict[str, Any] = {
        "answer": "",
        "meta": {},
        "sources": [],
        "proposal": None,
        "done": {},
        "error": None,
    }
    current_event = "message"
    with httpx.Client(timeout=120.0) as client:
        with client.stream(
            "POST",
            f"{base_url.rstrip('/')}/v1/chat/stream",
            headers=headers,
            json={"session_id": session_id, "message": message},
        ) as resp:
            if resp.status_code != 200:
                body = resp.read().decode("utf-8", errors="ignore")
                print(f"\n[HTTP {resp.status_code}] {body}", file=sys.stderr)
                result["error"] = {"http_status": resp.status_code, "body": body}
                return result

            for raw_line in resp.iter_lines():
                if raw_line.startswith("event:"):
                    current_event = raw_line[6:].strip()
                elif raw_line.startswith("data:"):
                    data = json.loads(raw_line[5:].strip())
                    if current_event == "meta":
                        result["meta"] = data
                        print(
                            f"\n[meta] req={data.get('request_id')} trace={data.get('trace_id')} "
                            f"cfg={data.get('config_version')}"
                        )
                    elif current_event == "status":
                        print(f"[status] {data.get('stage')}: {data.get('message')}")
                    elif current_event == "token":
                        delta = data.get("delta", "")
                        result["answer"] += delta
                        print(delta, end="", flush=True)
                    elif current_event == "proposal":
                        result["proposal"] = data.get("proposal")
                        prop = result["proposal"] or {}
                        print(
                            f"\n[proposal] id={prop.get('proposal_id')} "
                            f"service={prop.get('service_id')} priority={prop.get('priority')}"
                        )
                    elif current_event == "sources":
                        result["sources"] = data.get("sources", [])
                        if result["sources"]:
                            src_str = ", ".join(
                                f"{s['document_id']} v{s['version']}" for s in result["sources"]
                            )
                            print(f"\n[sources] {src_str}")
                    elif current_event == "done":
                        result["done"] = data
                        print(
                            f"\n[done] status={data.get('status')} ttft={data.get('ttft_ms')}ms "
                            f"total={data.get('total_ms')}ms tokens={data.get('input_tokens')}/"
                            f"{data.get('output_tokens')} cost={data.get('cost_rub')} RUB"
                        )
                    elif current_event == "error":
                        result["error"] = data
                        print(f"\n[error] {data.get('code')}: {data.get('message')}", file=sys.stderr)
    return result


def interactive_loop(base_url: str, registry: TokenAuthRegistry, user: str, session: str, namespace: str) -> None:
    print(f"NimbusDesk CLI | user={user} | session={session} | url={base_url}")
    print(
        "Commands: /user <name>, /session <id>, /remember <key> <val>, /update <key> <val>, "
        "/forget <key>, /memories, /confirm <proposal_id|latest> [idem_key], /history, /quit"
    )
    while True:
        try:
            line = input(f"\n({user}@{session})> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not line:
            continue
        if line in ("/quit", "/exit"):
            break

        token = registry.token_for_user(user)
        headers = {"Authorization": f"Bearer {token}", "X-Namespace": namespace}

        if line.startswith("/user "):
            cand = line.split(None, 1)[1].strip()
            try:
                registry.token_for_user(cand)
                user = cand
                print(f"Switched user to {user}")
            except KeyError:
                print(f"Unknown user: {cand}")
            continue

        if line.startswith("/session "):
            session = line.split(None, 1)[1].strip()
            print(f"Switched session to {session}")
            continue

        if line.startswith("/remember "):
            parts = line.split(None, 2)
            if len(parts) < 3:
                print("Usage: /remember <key> <value>")
                continue
            r = httpx.post(
                f"{base_url}/v1/memories",
                headers=headers,
                json={"memory_key": parts[1], "value": parts[2]},
                timeout=20.0,
            )
            print(r.status_code, r.text)
            continue

        if line.startswith("/update "):
            parts = line.split(None, 2)
            if len(parts) < 3:
                print("Usage: /update <key> <value>")
                continue
            r = httpx.put(
                f"{base_url}/v1/memories/{parts[1]}",
                headers=headers,
                json={"value": parts[2]},
                timeout=20.0,
            )
            print(r.status_code, r.text)
            continue

        if line.startswith("/forget "):
            key = line.split(None, 1)[1].strip()
            r = httpx.delete(f"{base_url}/v1/memories/{key}", headers=headers, timeout=20.0)
            print(r.status_code, r.text)
            continue

        if line == "/memories":
            r = httpx.get(f"{base_url}/v1/memories", headers=headers, timeout=20.0)
            print(json.dumps(r.json(), ensure_ascii=False, indent=2))
            continue

        if line == "/history":
            r = httpx.get(f"{base_url}/v1/conversations/{session}", headers=headers, timeout=20.0)
            print(json.dumps(r.json(), ensure_ascii=False, indent=2))
            continue

        if line.startswith("/confirm "):
            parts = line.split()
            prop_id = parts[1]
            idem = parts[2] if len(parts) > 2 else f"cli-{uuid.uuid4().hex[:8]}"
            if prop_id == "latest":
                lp = httpx.get(
                    f"{base_url}/v1/sessions/{session}/proposals/latest",
                    headers=headers,
                    timeout=20.0,
                )
                if lp.status_code != 200:
                    print("No latest proposal:", lp.text)
                    continue
                prop_id = lp.json()["proposal"]["proposal_id"]
            r = httpx.post(
                f"{base_url}/v1/proposals/{prop_id}/confirm",
                headers={**headers, "Idempotency-Key": idem},
                timeout=20.0,
            )
            print(r.status_code, json.dumps(r.json(), ensure_ascii=False, indent=2))
            continue

        stream_message(base_url, token, session, line, namespace=namespace)


def main() -> None:
    parser = argparse.ArgumentParser(description="NimbusDesk Support Agent CLI")
    parser.add_argument("--user", default="alice", choices=["alice", "anton", "olga", "boris"])
    parser.add_argument("--session", default="cli-s1")
    parser.add_argument("--namespace", default="default")
    parser.add_argument("--message", default=None, help="Send a single message and exit")
    parser.add_argument("--idempotency-key", default=None)
    args = parser.parse_args()

    settings = RuntimeSettings()
    registry = TokenAuthRegistry(settings)
    base_url = settings.agent_app_url.rstrip("/")

    if args.message:
        token = registry.token_for_user(args.user)
        stream_message(
            base_url=base_url,
            token=token,
            session_id=args.session,
            message=args.message,
            namespace=args.namespace,
            idempotency_key=args.idempotency_key,
        )
    else:
        interactive_loop(base_url, registry, args.user, args.session, args.namespace)


if __name__ == "__main__":
    main()
