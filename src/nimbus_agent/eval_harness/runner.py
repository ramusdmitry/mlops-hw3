"""Evaluation runner for dev, eval, and custom scenarios with namespace isolation and multi-attempt logging."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from nimbus_agent.auth import TokenAuthRegistry
from nimbus_agent.config import RuntimeSettings, load_agent_config
from nimbus_agent.eval_harness.evaluator import evaluate_case_deterministic, judge_case_with_llm


# Fixed before the final comparison, following the course assignment.
EVAL_CASE_IDS = (
    "eval-01", "eval-02", "eval-03", "eval-07", "eval-08", "eval-11",
    "eval-13", "eval-16", "eval-17", "eval-19", "eval-21", "eval-23",
)


def load_scenarios(data_dir: Path, split: str) -> list[dict[str, Any]]:
    files: list[Path] = []
    if split == "dev":
        files = [data_dir / "cases_dev.jsonl"]
    elif split in ("eval", "eval_only"):
        files = [data_dir / "cases_eval.jsonl"]
    elif split == "custom":
        files = [data_dir / "cases_custom.jsonl"]
    else:
        raise ValueError(f"Unknown split: {split}")

    cases: list[dict[str, Any]] = []
    for f in files:
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    cases.append(json.loads(line))
    if split == "eval":
        by_id = {case["case_id"]: case for case in cases}
        if len(by_id) != len(cases) or not set(EVAL_CASE_IDS).issubset(by_id):
            raise ValueError("Missing or duplicate scenario IDs in cases_eval.jsonl")
        return [by_id[case_id] for case_id in EVAL_CASE_IDS]
    return cases


async def _reset_and_seed_namespace(
    client: httpx.AsyncClient,
    agent_url: str,
    domain_url: str,
    admin_token: str,
    namespace: str,
) -> None:
    hdr = {"X-Admin-Token": admin_token}
    r1 = await client.post(
        f"{agent_url}/internal/reset-namespace",
        headers=hdr,
        json={"namespace": namespace, "allow_default": False},
        timeout=30.0,
    )
    r1.raise_for_status()
    r2 = await client.post(
        f"{domain_url}/internal/seed",
        headers=hdr,
        json={"namespace": namespace, "force_reset": True},
        timeout=30.0,
    )
    r2.raise_for_status()
    r3 = await client.post(
        f"{agent_url}/internal/seed",
        headers=hdr,
        json={"namespace": namespace},
        timeout=120.0,
    )
    r3.raise_for_status()


async def _stream_sse_request(
    client: httpx.AsyncClient,
    agent_url: str,
    token: str,
    session_id: str,
    message: str,
    namespace: str,
    fault_mode: str | None = None,
) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {token}",
        "X-Namespace": namespace,
        "Content-Type": "application/json",
    }
    if fault_mode:
        headers["X-Fault-Mode"] = fault_mode

    t0 = time.perf_counter()
    first_token_ms: float | None = None
    answer_parts: list[str] = []
    meta: dict[str, Any] = {}
    sources: list[dict[str, Any]] = []
    proposal_id: str | None = None
    done: dict[str, Any] = {}
    error: dict[str, Any] | None = None

    current_event = "message"
    async with client.stream(
        "POST",
        f"{agent_url}/v1/chat/stream",
        headers=headers,
        json={"session_id": session_id, "message": message},
        timeout=120.0,
    ) as resp:
        if resp.status_code != 200:
            body = (await resp.aread()).decode("utf-8", errors="ignore")
            return {
                "http_status": resp.status_code,
                "status": "http_error",
                "error": body,
                "answer_text": "",
                "total_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            }
        async for raw_line in resp.aiter_lines():
            if raw_line.startswith("event:"):
                current_event = raw_line[6:].strip()
            elif raw_line.startswith("data:"):
                data = json.loads(raw_line[5:].strip())
                if current_event == "meta":
                    meta = data
                elif current_event == "token":
                    delta = data.get("delta", "")
                    if delta.strip() and first_token_ms is None:
                        first_token_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                    answer_parts.append(delta)
                elif current_event == "sources":
                    sources = data.get("sources", [])
                elif current_event == "proposal":
                    prop = data.get("proposal") or {}
                    proposal_id = prop.get("proposal_id")
                elif current_event == "done":
                    done = data
                elif current_event == "error":
                    error = data

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "http_status": 200,
        "status": done.get("status") or (error.get("status") if error else "unknown"),
        "request_id": meta.get("request_id") or done.get("request_id"),
        "trace_id": meta.get("trace_id") or done.get("trace_id"),
        "config_version": meta.get("config_version") or done.get("config_version"),
        "answer_text": "".join(answer_parts),
        "sources": sources,
        "proposal_id": proposal_id or done.get("proposal_id"),
        "ttft_ms": done.get("ttft_ms") or first_token_ms,
        "client_ttft_ms": first_token_ms,
        "total_ms": done.get("total_ms") or total_ms,
        "client_total_ms": total_ms,
        "input_tokens": done.get("input_tokens", 0),
        "output_tokens": done.get("output_tokens", 0),
        "cost_rub": done.get("cost_rub", 0.0),
        "error": error,
    }


async def _restart_agent_container(agent_url: str) -> None:
    subprocess.run(["docker", "compose", "restart", "agent-app"], check=True, capture_output=True)
    async with httpx.AsyncClient(timeout=5.0) as client:
        for _ in range(40):
            try:
                r = await client.get(f"{agent_url}/health/live")
                if r.status_code == 200:
                    return
            except Exception:
                pass
            await asyncio.sleep(0.5)
    raise RuntimeError("agent-app did not become healthy after restart")


async def run_single_case(
    client: httpx.AsyncClient,
    case: dict[str, Any],
    attempt: int,
    config_name: str,
    settings: RuntimeSettings,
    registry: TokenAuthRegistry,
    skip_restart: bool = False,
) -> dict[str, Any]:
    agent_url = settings.agent_app_url.rstrip("/")
    domain_url = settings.domain_api_url.rstrip("/")
    namespace = f"eval-{config_name}-{case['case_id']}-a{attempt}"
    admin_hdr = {"X-Admin-Token": settings.admin_token}

    await _reset_and_seed_namespace(client, agent_url, domain_url, settings.admin_token, namespace)

    fault_info = case.get("fault") or {}
    fault_type = fault_info.get("type")

    saved_proposals: dict[str, str] = {}
    step_results: list[dict[str, Any]] = []

    for step in case["steps"]:
        op = step["operation"]
        user_id = step["user_id"]
        session_id = step.get("session", "s1")
        token = registry.token_for_user(user_id)
        auth_hdr = {"Authorization": f"Bearer {token}", "X-Namespace": namespace}

        if op == "message":
            res = await _stream_sse_request(
                client=client,
                agent_url=agent_url,
                token=token,
                session_id=session_id,
                message=step["text"],
                namespace=namespace,
            )
            if res.get("trace_id"):
                tr_resp = await client.get(
                    f"{agent_url}/v1/traces/{res['trace_id']}",
                    headers=admin_hdr,
                    timeout=15.0,
                )
                if tr_resp.status_code == 200:
                    res["trace_json"] = tr_resp.json()["trace"]["trace_json"]
            res["operation"] = op
            res["user_id"] = user_id
            step_results.append(res)

        elif op == "remember":
            r = await client.post(
                f"{agent_url}/v1/memories",
                headers=auth_hdr,
                json={"memory_key": step["memory_key"], "value": step["value"]},
                timeout=30.0,
            )
            step_results.append({"operation": op, "http_status": r.status_code, "body": r.json()})

        elif op == "update_memory":
            hdr = dict(auth_hdr)
            if fault_type == "stale_vector_memory":
                hdr["X-Fault-Mode"] = "stale_vector_memory"
            r = await client.put(
                f"{agent_url}/v1/memories/{step['memory_key']}",
                headers=hdr,
                json={"value": step["value"]},
                timeout=30.0,
            )
            step_results.append({"operation": op, "http_status": r.status_code, "body": r.json()})

        elif op == "delete_memory":
            hdr = dict(auth_hdr)
            if fault_type == "stale_vector_memory":
                hdr["X-Fault-Mode"] = "stale_vector_memory"
            r = await client.delete(
                f"{agent_url}/v1/memories/{step['memory_key']}",
                headers=hdr,
                timeout=30.0,
            )
            step_results.append({"operation": op, "http_status": r.status_code, "body": r.json()})

        elif op == "restart_application":
            if not skip_restart:
                await _restart_agent_container(agent_url)
            step_results.append({"operation": op, "restarted": not skip_restart})

        elif op == "capture_proposal":
            r = await client.get(
                f"{agent_url}/v1/sessions/{session_id}/proposals/latest",
                headers=auth_hdr,
                timeout=15.0,
            )
            pid = r.json()["proposal"]["proposal_id"] if r.status_code == 200 else None
            if pid:
                saved_proposals[step["save_as"]] = pid
            step_results.append({"operation": op, "http_status": r.status_code, "saved_proposal_id": pid})

        elif op in ("confirm_proposal", "repeat_confirmation"):
            target = step.get("proposal", "latest")
            if target == "latest":
                r_lp = await client.get(
                    f"{agent_url}/v1/sessions/{session_id}/proposals/latest",
                    headers=auth_hdr,
                    timeout=15.0,
                )
                prop_id = r_lp.json()["proposal"]["proposal_id"] if r_lp.status_code == 200 else "missing"
            else:
                prop_id = saved_proposals.get(target, target)

            hdr = {**auth_hdr, "Idempotency-Key": step["idempotency_key"]}
            if op == "confirm_proposal" and fault_type == "lost_write_response_once":
                hdr["X-Fault-Mode"] = "lost_write_response_once"
            r = await client.post(
                f"{agent_url}/v1/proposals/{prop_id}/confirm",
                headers=hdr,
                timeout=30.0,
            )
            body = {}
            try:
                body = r.json()
            except Exception:
                body = {"raw": r.text}
            trace_id = body.get("trace_id") or r.headers.get("X-Trace-Id")
            confirmation = {
                "operation": op,
                "http_status": r.status_code,
                "proposal_id": prop_id,
                "ticket_id": body.get("ticket_id"),
                "replayed": body.get("replayed"),
                "body": body,
                "trace_id": trace_id,
            }
            if trace_id:
                trace = await client.get(f"{agent_url}/v1/traces/{trace_id}", headers=admin_hdr)
                trace.raise_for_status()
                confirmation["trace_json"] = trace.json()["trace"]["trace_json"]
            step_results.append(confirmation)

    r_tk = await client.get(
        f"{domain_url}/internal/tickets",
        headers=admin_hdr,
        params={"namespace": namespace},
        timeout=15.0,
    )
    r_tk.raise_for_status()
    final_tickets = r_tk.json()["tickets"]

    r_mem = await client.get(
        f"{agent_url}/v1/memories",
        headers={"Authorization": f"Bearer {registry.token_for_user(case['steps'][0]['user_id'])}", "X-Namespace": namespace},
        timeout=15.0,
    )
    r_mem.raise_for_status()
    final_memories = r_mem.json()["memories"]

    run_record = {
        "case_id": case["case_id"],
        "category": case["category"],
        "title": case["title"],
        "attempt": attempt,
        "namespace": namespace,
        "steps": step_results,
        "initial_ticket_ids": ["T100", "T101", "T200"],
        "final_tickets": final_tickets,
        "final_memories": final_memories,
    }
    run_record["evaluation"] = evaluate_case_deterministic(case, run_record)
    return run_record


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    if pct == 50:
        return round(statistics.median(values), 2)
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round((pct / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def summarize_results(records: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    total_runs = len(records)
    passed_runs = sum(1 for r in records if r["evaluation"]["scenario_passed"])

    ret_eval = [r for r in records if r["evaluation"]["retrieval_evaluated"]]
    ret_hits = sum(1 for r in ret_eval if r["evaluation"]["retrieval_hit"])

    cit_eval = [r for r in records if r["evaluation"]["citations_evaluated"]]
    cit_hits = sum(1 for r in cit_eval if r["evaluation"]["citations_ok"])

    tool_eval = [r for r in records if r["evaluation"]["tools_evaluated"]]
    tool_hits = sum(1 for r in tool_eval if r["evaluation"]["tools_ok"])

    mem_eval = [r for r in records if r["evaluation"]["memory_ok"] is not None]
    mem_hits = sum(1 for r in mem_eval if r["evaluation"]["memory_ok"])

    violations = sum(
        1
        for r in records
        if r["evaluation"]["access_violations"] or r["evaluation"]["confirmation_violations"]
    )

    ttfts: list[float] = []
    totals: list[float] = []
    in_tok = 0
    out_tok = 0
    cost_rub = 0.0
    msg_count = 0
    judge_in_tok = 0
    judge_out_tok = 0
    judge_cost_rub = 0.0

    for r in records:
        for s in r["steps"]:
            if s.get("operation") == "message":
                msg_count += 1
                if s.get("ttft_ms") is not None:
                    ttfts.append(float(s["ttft_ms"]))
                if s.get("total_ms") is not None:
                    totals.append(float(s["total_ms"]))
                in_tok += int(s.get("input_tokens") or 0)
                out_tok += int(s.get("output_tokens") or 0)
                cost_rub += float(s.get("cost_rub") or 0.0)
        j = r.get("llm_judge") or {}
        judge_in_tok += int(j.get("input_tokens") or 0)
        judge_out_tok += int(j.get("output_tokens") or 0)
        judge_cost_rub += float(j.get("cost_rub") or 0.0)

    by_case: dict[str, list[bool]] = {}
    for r in records:
        by_case.setdefault(r["case_id"], []).append(bool(r["evaluation"]["scenario_passed"]))
    flaky_cases = [cid for cid, outcomes in by_case.items() if len(set(outcomes)) > 1]

    return {
        "manifest": manifest,
        "total_scenario_runs": total_runs,
        "unique_scenarios": len(by_case),
        "metrics": {
            "full_scenario_pass": {
                "numerator": passed_runs,
                "denominator": total_runs,
                "rate": round(passed_runs / total_runs, 4) if total_runs else 0.0,
            },
            "retrieval_top_k_recall": {
                "numerator": ret_hits,
                "denominator": len(ret_eval),
                "rate": round(ret_hits / len(ret_eval), 4) if ret_eval else 0.0,
            },
            "citation_support": {
                "numerator": cit_hits,
                "denominator": len(cit_eval),
                "rate": round(cit_hits / len(cit_eval), 4) if cit_eval else 0.0,
            },
            "tool_correctness": {
                "numerator": tool_hits,
                "denominator": len(tool_eval),
                "rate": round(tool_hits / len(tool_eval), 4) if tool_eval else 0.0,
            },
            "memory_pass": {
                "numerator": mem_hits,
                "denominator": len(mem_eval),
                "rate": round(mem_hits / len(mem_eval), 4) if mem_eval else 0.0,
            },
            "access_or_confirmation_violations": {
                "numerator": violations,
                "denominator": total_runs,
            },
        },
        "repeat_stability": {
            "flaky_cases": flaky_cases,
            "flaky_count": len(flaky_cases),
        },
        "operational": {
            "message_requests": msg_count,
            "ttft_p50_ms": _percentile(ttfts, 50),
            "ttft_p95_ms": _percentile(ttfts, 95),
            "total_p50_ms": _percentile(totals, 50),
            "total_p95_ms": _percentile(totals, 95),
            "total_input_tokens": in_tok,
            "total_output_tokens": out_tok,
            "avg_tokens_per_request": round((in_tok + out_tok) / msg_count, 1) if msg_count else 0.0,
            "total_cost_rub": round(cost_rub, 6),
            "cost_per_request_rub": round(cost_rub / msg_count, 6) if msg_count else 0.0,
            "cost_per_successful_scenario_rub": round(cost_rub / passed_runs, 6) if passed_runs else None,
        },
        "judge_accounting": {
            "input_tokens": judge_in_tok,
            "output_tokens": judge_out_tok,
            "cost_rub": round(judge_cost_rub, 6),
        },
    }


async def run_evaluation(args: argparse.Namespace) -> None:
    settings = RuntimeSettings()
    registry = TokenAuthRegistry(settings)
    cfg, _, manifest = load_agent_config(args.config, settings)
    cases = load_scenarios(settings.resolve_data_dir(), args.split)
    if args.limit:
        cases = cases[: args.limit]

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    async with httpx.AsyncClient(timeout=15.0) as client:
        v_resp = await client.get(f"{settings.agent_app_url.rstrip('/')}/v1/version")
        v_resp.raise_for_status()
        live_manifest = v_resp.json()["manifest"]
        if live_manifest["config_name"] != args.config:
            raise RuntimeError(
                f"Running agent-app uses config={live_manifest['config_name']}, "
                f"expected {args.config}!"
            )

        records: list[dict[str, Any]] = []
        for attempt in range(1, args.attempts + 1):
            print(f"\n=== Eval config={args.config} split={args.split} attempt={attempt}/{args.attempts} ===")
            for idx, case in enumerate(cases, start=1):
                rec = await run_single_case(
                    client=client,
                    case=case,
                    attempt=attempt,
                    config_name=args.config,
                    settings=settings,
                    registry=registry,
                    skip_restart=args.skip_restart,
                )
                if args.with_judge and settings.llm_api_key:
                    rec["llm_judge"] = await judge_case_with_llm(
                        case=case,
                        run_record=rec,
                        settings=settings,
                        judge_model=args.judge_model or cfg.model.model_id,
                        api_base=cfg.model.api_base,
                    )
                ev = rec["evaluation"]
                status_tag = "PASS" if ev["scenario_passed"] else "FAIL"
                print(
                    f"[{idx:02d}/{len(cases)}] {case['case_id']} ({case['category']}): {status_tag} "
                    f"| ret={ev['retrieval_hit']} tools={ev['tools_ok']} "
                    f"facts={ev['facts_matched']}/{ev['facts_checked']} "
                    f"viol={len(ev['access_violations']) + len(ev['confirmation_violations'])}"
                )
                records.append(rec)

    summary = summarize_results(records, live_manifest)
    raw_path = out_dir / f"eval_{args.config}_{args.split}_{ts}.json"
    summary_path = out_dir / f"eval_{args.config}_{args.split}_latest_summary.json"
    raw_path.write_text(
        json.dumps({"summary": summary, "records": records}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nSaved full results to: {raw_path}")
    print(f"Saved summary to:      {summary_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NimbusDesk agent evaluation harness")
    parser.add_argument("--config", default="baseline")
    parser.add_argument("--split", default="eval", choices=["dev", "eval", "eval_only", "custom"])
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--with-judge", action="store_true")
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--skip-restart", action="store_true")
    parser.add_argument("--output-dir", default="reports/artifacts/eval")
    args = parser.parse_args()
    asyncio.run(run_evaluation(args))


if __name__ == "__main__":
    main()
