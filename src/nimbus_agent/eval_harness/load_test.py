"""Load testing harness: warmup and a fixed query mix at each concurrency level."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from nimbus_agent.auth import TokenAuthRegistry
from nimbus_agent.config import RuntimeSettings

# Fixed deterministic query mix spanning pure RAG, multi-tool API, and tenant rules
FIXED_QUERY_MIX: list[tuple[str, str]] = [
    ("alice", "Можно загрузить файл 800 МиБ на Team?"),
    ("alice", "Сколько дней хранится корзина на Team?"),
    ("alice", "Какой у моей организации сейчас тариф?"),
    ("alice", "Есть ли сейчас проблема с загрузкой у нас?"),
    ("boris", "На какой срок наша организация может открыть публичную ссылку?"),
    ("boris", "Для Business пришёл 429 и Retry-After: 12. Что делать и какой лимит?"),
]


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    if pct == 50:
        return round(statistics.median(values), 2)
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


async def _run_one_query(
    client: httpx.AsyncClient,
    agent_url: str,
    token: str,
    user_id: str,
    message: str,
    namespace: str,
    is_warmup: bool,
    idx: int,
) -> dict[str, Any]:
    session_id = f"load-{'w' if is_warmup else 'm'}-{idx}-{uuid.uuid4().hex[:6]}"
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Namespace": namespace,
        "Content-Type": "application/json",
    }
    t0 = time.perf_counter()
    first_token_ms: float | None = None
    status = "unknown"
    http_status = 0
    error_code: str | None = None
    input_tokens = 0
    output_tokens = 0
    cost_rub = 0.0
    trace_id: str | None = None
    answer_chars = 0

    try:
        current_event = "message"
        async with client.stream(
            "POST",
            f"{agent_url}/v1/chat/stream",
            headers=headers,
            json={"session_id": session_id, "message": message},
            timeout=120.0,
        ) as resp:
            http_status = resp.status_code
            if resp.status_code != 200:
                body = (await resp.aread()).decode("utf-8", errors="ignore")[:300]
                return {
                    "idx": idx,
                    "is_warmup": is_warmup,
                    "user_id": user_id,
                    "http_status": http_status,
                    "status": "http_error",
                    "error_code": f"http_{http_status}",
                    "error_detail": body,
                    "ttft_ms": None,
                    "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                }
            async for raw_line in resp.aiter_lines():
                if raw_line.startswith("event:"):
                    current_event = raw_line[6:].strip()
                elif raw_line.startswith("data:"):
                    data = json.loads(raw_line[5:].strip())
                    if current_event == "meta":
                        trace_id = data.get("trace_id")
                    elif current_event == "token":
                        delta = data.get("delta", "")
                        answer_chars += len(delta)
                        if delta.strip() and first_token_ms is None:
                            first_token_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    elif current_event == "done":
                        status = data.get("status", "completed")
                        input_tokens = int(data.get("input_tokens") or 0)
                        output_tokens = int(data.get("output_tokens") or 0)
                        cost_rub = float(data.get("cost_rub") or 0.0)
                    elif current_event == "error":
                        status = data.get("status", "failed")
                        error_code = data.get("code", "agent_error")
    except Exception as exc:
        status = "client_exception"
        error_code = type(exc).__name__

    return {
        "idx": idx,
        "is_warmup": is_warmup,
        "user_id": user_id,
        "http_status": http_status,
        "status": status,
        "error_code": error_code,
        "ttft_ms": first_token_ms,
        "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "cost_rub": cost_rub,
        "answer_chars": answer_chars,
        "trace_id": trace_id,
    }


async def run_load_level(
    agent_url: str,
    domain_url: str,
    settings: RuntimeSettings,
    registry: TokenAuthRegistry,
    concurrency: int,
    num_requests: int,
    num_warmup: int,
    config_name: str,
) -> dict[str, Any]:
    namespace = f"load-{config_name}-c{concurrency}-{uuid.uuid4().hex[:6]}"
    admin_hdr = {"X-Admin-Token": settings.admin_token}

    async with httpx.AsyncClient(timeout=120.0) as client:
        domain_seed = await client.post(
            f"{domain_url}/internal/seed",
            headers=admin_hdr,
            json={"namespace": namespace, "force_reset": True},
        )
        domain_seed.raise_for_status()
        index_seed = await client.post(
            f"{agent_url}/internal/seed",
            headers=admin_hdr,
            json={"namespace": namespace},
        )
        index_seed.raise_for_status()
        v_resp = await client.get(f"{agent_url}/v1/version")
        v_resp.raise_for_status()
        live_manifest = v_resp.json()["manifest"]
        if live_manifest["config_name"] != config_name:
            raise RuntimeError(f"Expected {config_name}, got {live_manifest['config_name']}")

        # Warmup (excluded from measured statistics)
        warmup_results: list[dict[str, Any]] = []
        for i in range(num_warmup):
            user_id, msg = FIXED_QUERY_MIX[i % len(FIXED_QUERY_MIX)]
            res = await _run_one_query(
                client, agent_url, registry.token_for_user(user_id), user_id, msg, namespace, True, i
            )
            warmup_results.append(res)

        sem = asyncio.Semaphore(concurrency)
        measured_results: list[dict[str, Any]] = []

        async def _worker(i: int) -> None:
            user_id, msg = FIXED_QUERY_MIX[i % len(FIXED_QUERY_MIX)]
            async with sem:
                res = await _run_one_query(
                    client, agent_url, registry.token_for_user(user_id), user_id, msg, namespace, False, i
                )
                measured_results.append(res)

        wall_t0 = time.perf_counter()
        await asyncio.gather(*(_worker(i) for i in range(num_requests)))
        wall_seconds = round(time.perf_counter() - wall_t0, 3)

        await client.post(
            f"{agent_url}/internal/reset-namespace",
            headers=admin_hdr,
            json={"namespace": namespace, "allow_default": False},
        )

    successes = [r for r in measured_results if r["status"] == "completed"]
    errors = [r for r in measured_results if r["status"] != "completed"]
    ttfts = [r["ttft_ms"] for r in successes if r["ttft_ms"] is not None]
    totals = [r["total_ms"] for r in measured_results if r["total_ms"] is not None]
    err_codes: dict[str, int] = {}
    for e in errors:
        k = str(e.get("error_code") or e.get("status"))
        err_codes[k] = err_codes.get(k, 0) + 1

    return {
        "config_name": config_name,
        "manifest": live_manifest,
        "concurrency": concurrency,
        "warmup_requests": num_warmup,
        "measured_requests": num_requests,
        "wall_seconds": wall_seconds,
        "success_count": len(successes),
        "error_count": len(errors),
        "error_rate": round(len(errors) / num_requests, 4) if num_requests else 0.0,
        "success_rate": round(len(successes) / num_requests, 4) if num_requests else 0.0,
        "throughput_rps": round(num_requests / wall_seconds, 3) if wall_seconds > 0 else 0.0,
        "ttft_p50_ms": _percentile(ttfts, 50),
        "ttft_p95_ms": _percentile(ttfts, 95),
        "total_p50_ms": _percentile(totals, 50),
        "total_p95_ms": _percentile(totals, 95),
        "p95_uncertainty_note": "Small samples make p95 sensitive to individual outliers.",
        "error_breakdown": err_codes,
        "total_input_tokens": sum(r.get("input_tokens", 0) for r in measured_results),
        "total_output_tokens": sum(r.get("output_tokens", 0) for r in measured_results),
        "total_cost_rub": round(sum(r.get("cost_rub", 0.0) for r in measured_results), 6),
        "warmup": warmup_results,
        "measurements": measured_results,
    }


async def run_load(args: argparse.Namespace) -> None:
    settings = RuntimeSettings()
    registry = TokenAuthRegistry(settings)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    levels = [int(x.strip()) for x in str(args.concurrency).split(",") if x.strip()]
    all_runs: list[dict[str, Any]] = []
    for level in levels:
        print(
            f"\n=== Load test: config={args.config} concurrency={level} "
            f"warmup={args.warmup} requests={args.requests} ==="
        )
        res = await run_load_level(
            agent_url=settings.agent_app_url.rstrip("/"),
            domain_url=settings.domain_api_url.rstrip("/"),
            settings=settings,
            registry=registry,
            concurrency=level,
            num_requests=args.requests,
            num_warmup=args.warmup,
            config_name=args.config,
        )
        all_runs.append(res)
        summary_view = {k: v for k, v in res.items() if k not in ("warmup", "measurements")}
        print(json.dumps(summary_view, ensure_ascii=False, indent=2))

        out_path = out_dir / f"load_{args.config}_c{level}_{ts}.json"
        out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved raw load measurements to: {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NimbusDesk load tests")
    parser.add_argument("--config", default="baseline")
    parser.add_argument("--concurrency", default="4", help="Single int or comma-separated list e.g. 1,4")
    parser.add_argument("--requests", type=int, default=10)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output-dir", default="reports/artifacts/load")
    args = parser.parse_args()
    asyncio.run(run_load(args))


if __name__ == "__main__":
    main()
