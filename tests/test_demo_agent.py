"""Demo agent: retrieval/generation units plus an end-to-end run against
the real FastAPI app (in-process transport, no network, no server)."""
import importlib.util
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app

_spec = importlib.util.spec_from_file_location(
    "demo_agent",
    Path(__file__).resolve().parent.parent / "examples" / "demo_agent.py",
)
demo_agent = importlib.util.module_from_spec(_spec)
sys.modules["demo_agent"] = demo_agent
_spec.loader.exec_module(demo_agent)


def _client_for_app() -> demo_agent.ReplayLensClient:
    http = TestClient(create_app(seed=False))

    def transport(method, path, payload):
        response = http.request(method, path, json=payload)
        assert response.status_code < 300, response.text
        return response.json()

    return demo_agent.ReplayLensClient(transport=transport)


def test_retrieve_ranks_refund_chunk_first():
    evidence = demo_agent.retrieve(demo_agent.QUESTION)
    assert evidence
    assert "30 days" in evidence[0]


def test_hallucinated_answer_invents_facts_absent_from_evidence():
    evidence = demo_agent.retrieve(demo_agent.QUESTION)
    answer = demo_agent.generate_answer(demo_agent.QUESTION, evidence, True)
    assert "90 days" in answer and "AcmePay" in answer
    assert all("90" not in chunk and "AcmePay" not in chunk
               for chunk in evidence)


def test_grounded_scenario_passes_judge_end_to_end():
    summary = demo_agent.run_scenario(_client_for_app(), "grounded")
    assert summary["status"] == "passed"
    assert summary["flagged_claims"] == []
    assert summary["evidence_chunks"] >= 1


def test_hallucinated_scenario_is_flagged_and_becomes_regression_test():
    summary = demo_agent.run_scenario(
        _client_for_app(), "hallucinated", regression=True)
    assert summary["status"] == "flagged"
    kinds = {flag["kind"] for flag in summary["flagged_claims"]}
    assert "unsupported_number" in kinds
    assert "invented_entity" in kinds
    assert summary["regression_test_id"]


def test_regression_requires_a_judged_failure():
    with pytest.raises(ValueError):
        demo_agent.run_scenario(
            _client_for_app(), "grounded", regression=True)


def test_unreachable_server_gives_actionable_error():
    client = demo_agent.ReplayLensClient(
        "http://127.0.0.1:9", timeout=2)  # port 9: nothing listens
    with pytest.raises(RuntimeError, match="Is the server running"):
        demo_agent.run_scenario(client, "grounded")
