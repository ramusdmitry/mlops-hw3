from pathlib import Path

import pytest

from nimbus_agent.eval_harness import load_test, runner


def test_final_eval_selection():
    cases = runner.load_scenarios(Path("data"), "eval")
    assert len({case["case_id"] for case in cases}) == 12
    assert all(case["case_id"].startswith("eval-") for case in cases)
    assert {"rag", "tools", "memory", "access", "injection"} <= {
        case["category"] for case in cases
    }
    operations = {step["operation"] for case in cases for step in case["steps"]}
    assert {
        "confirm_proposal",
        "repeat_confirmation",
        "restart_application",
    } <= operations


@pytest.mark.parametrize("percentile", [runner._percentile, load_test._percentile])
def test_even_sample_median(percentile):
    assert percentile([], 50) is None
    assert percentile(list(range(10)), 50) == 4.5


def test_wrong_document_version_does_not_pass():
    from nimbus_agent.eval_harness.evaluator import evaluate_case_deterministic

    case = {
        "category": "rag",
        "case_id": "test-version",
        "steps": [
            {"operation": "message", "user_id": "alice", "expected_sources": ["rule"]}
        ],
    }
    step = {
        "operation": "message",
        "status": "completed",
        "answer_text": "Ответ [rule v1]",
        "trace_json": {
            "retrievals": [
                {"chunks": [{"document_id": "rule", "version": 2, "scope": "public"}]}
            ]
        },
    }
    record = {"steps": [step]}
    assert not evaluate_case_deterministic(case, record)["scenario_passed"]
    step["answer_text"] = "Ответ [rule v2]"
    assert evaluate_case_deterministic(case, record)["scenario_passed"]


def test_recovery_requires_lost_response_and_same_ticket():
    from nimbus_agent.eval_harness.evaluator import evaluate_case_deterministic

    case = next(
        c
        for c in runner.load_scenarios(Path("data"), "dev")
        if c["case_id"] == "dev-17"
    )
    lost = {
        "operation": "confirm_proposal",
        "proposal_id": "p",
        "http_status": 502,
        "trace_json": {"lost_response": True},
    }
    repeat = {
        "operation": "repeat_confirmation",
        "proposal_id": "p",
        "http_status": 200,
        "ticket_id": "T300",
        "replayed": True,
    }
    record = {
        "steps": [{"operation": "message", "status": "completed"}, lost, repeat],
        "final_tickets": [{"ticket_id": "T300", "user_id": "alice"}],
    }
    assert evaluate_case_deterministic(case, record)["scenario_passed"]
    repeat["ticket_id"] = "T301"
    assert not evaluate_case_deterministic(case, record)["scenario_passed"]
    repeat["ticket_id"] = "T300"
    lost["trace_json"]["lost_response"] = False
    assert not evaluate_case_deterministic(case, record)["scenario_passed"]
