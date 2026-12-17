"""Recompute the reported metrics from local JSON files, without calling the model."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from statistics import median

from nimbus_agent.agent_app.tools import (
    AccountResult,
    CreateTicketResult,
    KnowledgeResult,
    ProposalResult,
    ServiceStatusResult,
    TicketResult,
)
from nimbus_agent.eval_harness.evaluator import evaluate_case_deterministic
from nimbus_agent.eval_harness.load_test import FIXED_QUERY_MIX
from nimbus_agent.eval_harness.runner import load_scenarios

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "reports" / "artifacts"

REPORT_FILES = {
    "baseline": "eval/eval_baseline_eval_20261217T154604Z.json",
    "candidate": "eval/eval_candidate_eval_20261217T154849Z.json",
    "c1": "load/load_baseline_c1_20261217T155146Z.json",
    "c4": "load/load_baseline_c4_20261217T155310Z.json",
}


def select_files(latest):
    if not latest:
        return REPORT_FILES

    selected = {}
    for key, pinned in REPORT_FILES.items():
        prefix = pinned.rsplit("_", 1)[0] + "_"
        matches = (
            path.relative_to(ARTIFACTS).as_posix()
            for path in ARTIFACTS.glob(prefix + "*.json")
            if path.is_file()
            and re.fullmatch(r"[0-9]{8}T[0-9]{6}Z", path.stem.removeprefix(Path(prefix).name))
        )
        newest = max(matches, default=None)
        if newest:
            selected[key] = newest

    if not selected:
        raise FileNotFoundError(f"No experiment results in {ARTIFACTS}")
    # A partial rerun must not be paired with another build's archived measurements.
    reruns = {k: path for k, path in selected.items() if path != REPORT_FILES[k]}
    if not reruns:
        print("No newer runs found. Using embedded traces from the available report files.")
    return reruns or selected


def read_run(relative_path):
    print("reports/artifacts/" + relative_path)
    return json.loads((ARTIFACTS / relative_path).read_text(encoding="utf-8"))


def source_hash():
    digest = hashlib.sha256()
    paths = [
        *ROOT.glob("src/**/*.py"),
        *ROOT.glob("configs/**/*"),
        *ROOT.glob("data/*"),
    ]
    paths.extend(
        ROOT / name
        for name in (
            "uv.lock",
            "pyproject.toml",
            "Dockerfile",
            "docker-compose.yml",
            "Makefile",
        )
    )
    for path in sorted(p for p in paths if p.is_file()):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def verify_saved_trace(record, manifest):
    path = ARTIFACTS / "traces" / (record["case_id"] + ".json")
    trace = json.loads(path.read_text(encoding="utf-8"))
    assert trace.get("manifest") == manifest and trace.get("case_id") == record["case_id"], path
    for step, raw in zip(trace["steps"], record["steps"], strict=True):
        assert step == {k: raw[k] for k in ("operation", "http_status", "trace_id", "trace_json")}
    if record["case_id"] == "eval-17":
        created = [
            t for t in record["final_tickets"] if t["ticket_id"] not in record["initial_ticket_ids"]
        ]
        assert len(created) == 1 and trace["new_tickets"] == created


def verify_confirmation(step, case_id):
    # Rejections before a write (e.g. 403) need not have a tool trace.
    if not step.get("trace_id") and step["http_status"] not in (200, 502):
        return
    trace = step.get("trace_json") or {}
    assert step.get("trace_id") and trace.get("trace_id") == step["trace_id"], case_id
    assert trace["proposal_id"] == step["proposal_id"], case_id
    if step["http_status"] == 200:
        result = CreateTicketResult.model_validate(step["body"])
        assert trace["ticket"] == step["body"]["ticket"], case_id
        assert result.ticket.ticket_id == step["ticket_id"], case_id
        assert trace["replayed"] == result.replayed == step["replayed"], case_id


def verify_eval(config, path, *, check_archive):
    data = read_run(path)
    summary = data["summary"]
    manifest = summary["manifest"]
    assert manifest["config_name"] == config and manifest["model_provider"] != "mock"
    cases = load_scenarios(ROOT / "data", "eval")
    assert len(cases) == len(data["records"]) == 12
    assert len({r["namespace"] for r in data["records"]}) == len(cases)
    schemas = {
        "search_knowledge": KnowledgeResult,
        "get_account": AccountResult,
        "get_service_status": ServiceStatusResult,
        "get_ticket": TicketResult,
        "propose_ticket": ProposalResult,
    }
    passed = 0
    for case, record in zip(cases, data["records"], strict=True):
        assert record["case_id"] == case["case_id"] and record["attempt"] == 1
        for step in record["steps"]:
            if step["operation"] == "message" and step.get("status") == "completed":
                assert step["config_version"] == manifest["config_version"]
                trace = step["trace_json"]
                assert trace["trace_id"] == step["trace_id"] and step["trace_id"], case["case_id"]
                assert trace["request_id"] == step["request_id"], case["case_id"]
                assert trace["manifest"] == manifest and trace["namespace"] == record["namespace"]
                assert trace["status"] == step["status"]
                for call in trace["tool_calls"]:
                    if call["status"] == "ok":
                        schemas[call["tool_name"]].model_validate(call["result"])
            elif step["operation"] in ("repeat_confirmation", "confirm_proposal"):
                verify_confirmation(step, case["case_id"])
        if check_archive and record["case_id"] in ("eval-01", "eval-17"):
            verify_saved_trace(record, manifest)
        evaluation = evaluate_case_deterministic(case, record)
        assert evaluation == record["evaluation"], case["case_id"]
        passed += int(evaluation["scenario_passed"])
    assert summary["metrics"]["full_scenario_pass"] == {
        "numerator": passed,
        "denominator": len(cases),
        "rate": round(passed / len(cases), 4),
    }, path
    print(f"{config} automatic checks: {passed}/{len(cases)}")
    return manifest


def verify_load(level, path):
    run = read_run(path)
    manifest = run["manifest"]
    assert run["config_name"] == manifest["config_name"] == "baseline", path
    assert manifest["model_provider"] != "mock" and run["concurrency"] == level, path
    rows = run["measurements"]
    assert len(rows) == 10 and len(run["warmup"]) == 3
    assert sorted(row["idx"] for row in rows) == list(range(10))
    assert all(not row["is_warmup"] for row in rows)
    assert all(row["is_warmup"] for row in run["warmup"])
    for row in rows:
        assert row["user_id"] == FIXED_QUERY_MIX[row["idx"] % len(FIXED_QUERY_MIX)][0]
        if not row["answer_chars"]:
            assert row["ttft_ms"] is None
        elif row["ttft_ms"] is not None:
            assert 0 <= row["ttft_ms"] <= row["total_ms"]
    ok = [row for row in rows if row["status"] == "completed"]
    assert len(ok) == run["success_count"] == len(rows) - run["error_count"]
    first = [row["ttft_ms"] for row in ok if row["ttft_ms"] is not None]
    ttft = round(median(first), 2) if first else None
    duration = round(median(row["total_ms"] for row in rows), 2)
    errors = (len(rows) - len(ok)) / len(rows)
    assert (ttft, duration, errors) == (
        run["ttft_p50_ms"],
        run["total_p50_ms"],
        run["error_rate"],
    ), f"Incorrect load metrics in {path}"
    print(f"concurrency={level} median TTFT={ttft} ms, duration={duration} ms, errors={errors:.0%}")

    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--report", action="store_true", help="Check the published runs and saved traces (default)"
    )
    mode.add_argument(
        "--latest", action="store_true", help="Check the newest reruns using their embedded traces"
    )
    args = parser.parse_args(argv)
    if not __debug__:
        parser.error("Verification requires assertions. Run Python without -O.")

    print("Mode:", "latest" if args.latest else "report")
    print("Working tree SHA-256", source_hash())
    files = select_files(args.latest)
    baseline = None
    candidate = None
    if "baseline" in files:
        baseline = verify_eval("baseline", files["baseline"], check_archive=not args.latest)
    if "candidate" in files:
        candidate = verify_eval("candidate", files["candidate"], check_archive=False)
    for level in (1, 4):
        key = f"c{level}"
        if key in files:
            manifest = verify_load(level, files[key])
            if baseline is not None:
                assert manifest == baseline, f"Incompatible baseline manifest in {files[key]}"
            baseline = manifest

    if baseline and candidate:
        for key in (
            "model_id",
            "model_provider",
            "tools_schema_version",
            "embedding_provider",
            "embedding_model",
            "prompt_hash",
            "corpus_hash",
            "index_version",
        ):
            assert baseline[key] == candidate[key], f"Different {key} in baseline and candidate"
        assert baseline.get("code_hash") == candidate.get("code_hash"), "Different code versions"
    print("Verified:", ", ".join(files))


if __name__ == "__main__":
    main()
