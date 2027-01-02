"""CI quality gate (v1.16.0): GET /quality-gate + examples/quality_gate.py."""
import importlib.util
import io
import json
import pathlib
import urllib.error

from fastapi.testclient import TestClient

from app import __version__
from app.main import create_app

EVIDENCE = ["Refund policy: customers can request a full refund within "
            "30 days of purchase."]
GROUNDED = "Customers can request a full refund within 30 days of purchase."
HALLUCINATED = "Customers can request a full refund within 90 days of purchase."


def _client():
    return TestClient(create_app(seed=False))


def _trace(client, agent, answer, judge=True):
    trace = client.post(
        "/traces", json={"agent_name": agent, "input": "Refund policy?"}
    ).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": answer,
        "evidence_chunks": EVIDENCE, "latency_ms": 100, "cost": 0.01,
    })
    if judge:
        client.post(f"/traces/{trace['id']}/judge")
    return trace["id"]


def _load_cli():
    path = (pathlib.Path(__file__).resolve().parent.parent
            / "examples" / "quality_gate.py")
    spec = importlib.util.spec_from_file_location("quality_gate_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_gate_passes_when_recent_runs_meet_thresholds():
    client = _client()
    _trace(client, "qa-agent", GROUNDED)
    _trace(client, "qa-agent", GROUNDED)
    gate = client.get("/quality-gate").json()
    assert gate["status"] == "passed" and gate["passed"] is True
    assert gate["scope"]["pass_rate"] == 1.0
    assert all(c["passed"] for c in gate["checks"])


def test_gate_fails_and_names_the_failing_check():
    client = _client()
    _trace(client, "qa-agent", GROUNDED)
    _trace(client, "qa-agent", HALLUCINATED)
    gate = client.get(
        "/quality-gate", params={"min_pass_rate": 0.9}).json()
    assert gate["status"] == "failed" and gate["passed"] is False
    failing = [c for c in gate["checks"] if c["passed"] is False]
    assert [c["name"] for c in failing] == ["min_pass_rate"]
    assert failing[0]["actual"] == 0.5


def test_gate_never_passes_on_missing_data():
    client = _client()
    _trace(client, "qa-agent", GROUNDED, judge=False)
    gate = client.get("/quality-gate").json()
    assert gate["status"] == "insufficient_data"
    assert gate["passed"] is False
    assert gate["scope"]["pass_rate"] is None
    by_name = {c["name"]: c for c in gate["checks"]}
    assert by_name["min_pass_rate"]["passed"] is None
    assert by_name["min_judged_output_steps"]["passed"] is None


def test_min_judged_sample_blocks_a_tiny_perfect_sample():
    client = _client()
    _trace(client, "qa-agent", GROUNDED)
    gate = client.get(
        "/quality-gate", params={"min_judged_output_steps": 5}).json()
    assert gate["status"] == "insufficient_data"
    assert gate["scope"]["pass_rate"] == 1.0


def test_scope_last_n_and_agent_filter_judge_current_agent():
    client = _client()
    _trace(client, "old-agent", HALLUCINATED)
    _trace(client, "qa-agent", GROUNDED)
    _trace(client, "qa-agent", GROUNDED)
    # All history fails a strict gate; the recent window passes it.
    assert client.get(
        "/quality-gate", params={"min_pass_rate": 0.9}
    ).json()["status"] == "failed"
    recent = client.get("/quality-gate", params={
        "min_pass_rate": 0.9, "last_n_traces": 2}).json()
    assert recent["status"] == "passed"
    assert recent["scope"]["traces"] == 2
    by_agent = client.get("/quality-gate", params={
        "min_pass_rate": 0.9, "agent_name": "QA"}).json()
    assert by_agent["status"] == "passed"
    assert by_agent["scope"]["traces"] == 2


def test_flagged_claims_latency_and_cost_budgets():
    client = _client()
    _trace(client, "qa-agent", HALLUCINATED)
    gate = client.get("/quality-gate", params={
        "min_pass_rate": 0, "min_avg_groundedness": 0,
        "max_flagged_claims": 0,
        "max_avg_latency_ms_per_step": 50,
        "max_avg_cost_per_trace_usd": 0.001,
    }).json()
    assert gate["status"] == "failed"
    failing = {c["name"] for c in gate["checks"] if c["passed"] is False}
    assert failing == {
        "max_flagged_claims", "max_avg_latency_ms_per_step",
        "max_avg_cost_per_trace_usd",
    }


def test_regression_check_insufficient_without_runs_then_evaluated():
    client = _client()
    trace_id = _trace(client, "qa-agent", HALLUCINATED)
    params = {"min_pass_rate": 0, "min_avg_groundedness": 0,
              "min_regression_pass_rate": 1.0}
    gate = client.get("/quality-gate", params=params).json()
    assert gate["status"] == "insufficient_data"
    test = client.post(
        f"/traces/{trace_id}/regression-test", json={}).json()
    client.post(f"/regression-tests/{test['id']}/run",
                json={"content": GROUNDED})
    gate = client.get("/quality-gate", params=params).json()
    assert gate["status"] == "passed"
    assert gate["scope"]["regression_pass_rate"] == 1.0


def test_invalid_thresholds_rejected():
    client = _client()
    assert client.get(
        "/quality-gate", params={"min_pass_rate": 1.5}).status_code == 422
    assert client.get(
        "/quality-gate", params={"last_n_traces": 0}).status_code == 422
    assert client.get("/health").json()["version"] == __version__


def test_cli_exit_codes_and_unreachable_server():
    cli = _load_cli()
    assert cli.exit_code_for({"status": "passed"}) == 0
    assert cli.exit_code_for({"status": "failed"}) == 1
    assert cli.exit_code_for({"status": "insufficient_data"}) == 2

    body = json.dumps({
        "status": "failed",
        "scope": {"traces": 2, "judged_output_steps": 2,
                  "pass_rate": 0.5, "avg_groundedness": 0.6},
        "checks": [{"name": "min_pass_rate", "threshold": 0.9,
                    "actual": 0.5, "passed": False, "detail": "x"}],
    }).encode()

    class FakeResponse(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    seen = {}

    def opener(request, timeout=None):
        seen["url"] = request.full_url
        return FakeResponse(body)

    assert cli.main(["--min-pass-rate", "0.9", "--last-n", "20"],
                    opener=opener) == 1
    assert "min_pass_rate=0.9" in seen["url"]
    assert "last_n_traces=20" in seen["url"]

    def unreachable(request, timeout=None):
        raise urllib.error.URLError("connection refused")

    assert cli.main([], opener=unreachable) == 2
