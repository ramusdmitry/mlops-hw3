"""Offline regression tests using disposable copies of the published experiment."""

import json
import shutil
import socket
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def verifier(tmp_path, monkeypatch):
    def offline(*args, **kwargs):
        pytest.fail("The verifier must not use the network")

    monkeypatch.setattr(socket.socket, "connect", offline)
    monkeypatch.setattr(socket, "getaddrinfo", offline)
    monkeypatch.syspath_prepend(str(ROOT))
    from tools import verify_experiments

    source = ROOT / "reports" / "artifacts"
    for path in verify_experiments.REPORT_FILES.values():
        (tmp_path / path).parent.mkdir(exist_ok=True)
        shutil.copyfile(source / path, tmp_path / path)
    shutil.copytree(source / "traces", tmp_path / "traces")
    monkeypatch.setattr(verify_experiments, "ARTIFACTS", tmp_path)
    return verify_experiments


def rerun(verifier, key="baseline", timestamp="20990101T000000Z"):
    pinned = verifier.ARTIFACTS / verifier.REPORT_FILES[key]
    new = pinned.with_name(pinned.stem.rsplit("_", 1)[0] + "_" + timestamp + ".json")
    data = json.loads(pinned.read_text())
    if "records" in data:
        data["summary"]["manifest"]["code_hash"] = "a" * 64
        for record in data["records"]:
            for step in record["steps"]:
                if step["operation"] == "message":
                    step["trace_json"]["manifest"] = data["summary"]["manifest"]
        step = data["records"][0]["steps"][0]
        step["trace_id"] = step["trace_json"]["trace_id"] = "f" * 32
    else:
        data["manifest"]["code_hash"] = "a" * 64
    new.write_text(json.dumps(data))
    return new


def test_report_stays_pinned_and_latest_uses_new_files(verifier, capsys):
    fresh = [rerun(verifier, key) for key in verifier.REPORT_FILES]
    older = rerun(verifier, timestamp="20980101T000000Z")
    older.write_text("invalid JSON")
    older.with_name("eval_baseline_eval_latest_summary.json").write_text("{}")
    for args in ([], ["--report"]):
        verifier.main(args)
        output = capsys.readouterr().out
        assert all(Path(path).name in output for path in verifier.REPORT_FILES.values())
        assert "2099" not in output
    verifier.main(["--latest"])
    output = capsys.readouterr().out
    assert all(path.name in output for path in fresh)
    assert output.count("12/12") == 2 and output.count("errors=0%") == 2


def test_one_rerun_does_not_depend_on_archived_traces_or_load(verifier, capsys):
    fresh = rerun(verifier)
    (verifier.ARTIFACTS / "traces/eval-01.json").write_text("{}")
    verifier.main(["--latest"])
    output = capsys.readouterr().out
    assert fresh.name in output and "concurrency=" not in output
    with pytest.raises(AssertionError, match="eval-01"):
        verifier.main([])


@pytest.mark.parametrize("case_id", ["eval-01", "eval-17"])
def test_latest_rejects_broken_embedded_trace(verifier, case_id):
    fresh = rerun(verifier)
    data = json.loads(fresh.read_text())
    case = next(r for r in data["records"] if r["case_id"] == case_id)
    case["steps"][-1]["trace_json"]["trace_id"] = "bad-id"
    fresh.write_text(json.dumps(data))
    with pytest.raises(AssertionError, match=case_id):
        verifier.main(["--latest"])


def test_missing_report_file_never_falls_back_to_new_run(verifier):
    rerun(verifier)
    (verifier.ARTIFACTS / verifier.REPORT_FILES["baseline"]).unlink()
    with pytest.raises(FileNotFoundError):
        verifier.main([])


def test_latest_rechecks_load_metrics(verifier):
    fresh = rerun(verifier, "c4")
    data = json.loads(fresh.read_text())
    data["ttft_p50_ms"] += 1
    fresh.write_text(json.dumps(data))
    with pytest.raises(AssertionError, match="Incorrect load metrics"):
        verifier.main(["--latest"])


def test_latest_without_reruns_uses_embedded_traces(verifier, capsys):
    shutil.rmtree(verifier.ARTIFACTS / "traces")
    verifier.main(["--latest"])
    output = capsys.readouterr().out
    assert "No newer runs" in output and output.count("12/12") == 2


def test_incompatible_reruns_are_rejected(verifier):
    rerun(verifier)
    load = rerun(verifier, "c1")
    data = json.loads(load.read_text())
    data["manifest"]["code_hash"] = "b" * 64
    load.write_text(json.dumps(data))
    with pytest.raises(AssertionError, match="Incompatible baseline"):
        verifier.main(["--latest"])
