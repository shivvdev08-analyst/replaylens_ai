"""Regression-test runner: candidate answers judged + repeat-claim check."""
import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.regression import repeated_flagged_claims
from app.models import RegressionTest

EVIDENCE = [
    "Refund policy: customers can request a full refund within 30 days of "
    "purchase. Refunds are processed to the original payment method within "
    "5 to 7 business days after approval."
]
BAD = "Customers can request a full refund within 90 days of purchase."
GOOD = "Customers can request a full refund within 30 days of purchase."


@pytest.fixture()
def client_and_test():
    client = TestClient(create_app(seed=False))
    trace = client.post("/traces", json={
        "agent_name": "document-qa-agent",
        "input": "What is the refund policy?",
    }).json()
    client.post(f"/traces/{trace['id']}/steps", json={
        "type": "output", "content": BAD, "evidence_chunks": EVIDENCE,
    })
    test = client.post(
        f"/traces/{trace['id']}/regression-test", json={}
    ).json()
    assert test["flagged_claims"], "setup: bad answer must be flagged"
    return client, test


def test_fixed_candidate_passes_with_original_evidence(client_and_test):
    client, test = client_and_test
    r = client.post(f"/regression-tests/{test['id']}/run",
                    json={"content": GOOD})
    assert r.status_code == 201
    run = r.json()
    assert run["passed"] is True
    assert run["repeated_flagged_claims"] == []
    # Evidence defaulted to the original trace's output-step evidence.
    assert run["evidence_chunks"] == EVIDENCE
    assert run["judge_result"]["passed"] is True


def test_repeating_bad_claim_fails(client_and_test):
    client, test = client_and_test
    run = client.post(f"/regression-tests/{test['id']}/run",
                      json={"content": BAD}).json()
    assert run["passed"] is False
    assert run["repeated_flagged_claims"] == test["flagged_claims"]
    assert run["judge_result"]["passed"] is False


def test_repeat_check_is_case_and_punctuation_insensitive():
    test = RegressionTest(
        trace_id="t1", agent_name="a", input="q",
        expected_behavior="e", judge_criteria="c",
        flagged_claims=["Full refund within 90 days."],
    )
    assert repeated_flagged_claims(
        test, "good news: full refund within 90 days!"
    ) == ["Full refund within 90 days."]
    assert repeated_flagged_claims(test, GOOD) == []


def test_explicit_empty_evidence_is_used_as_given(client_and_test):
    client, test = client_and_test
    run = client.post(
        f"/regression-tests/{test['id']}/run",
        json={"content": "Customers can request a full refund.",
              "evidence_chunks": []},
    ).json()
    assert run["evidence_chunks"] == []
    assert run["passed"] is False  # missing evidence is flagged
    kinds = [f["kind"] for f in run["judge_result"]["flagged_claims"]]
    assert "missing_evidence" in kinds


def test_runs_listed_and_counted_in_metrics(client_and_test):
    client, test = client_and_test
    client.post(f"/regression-tests/{test['id']}/run", json={"content": BAD})
    client.post(f"/regression-tests/{test['id']}/run", json={"content": GOOD})
    runs = client.get(f"/regression-tests/{test['id']}/runs").json()
    assert [r["passed"] for r in runs] == [False, True]
    metrics = client.get("/metrics").json()
    assert metrics["regression_runs"] == 2
    assert metrics["regression_runs_passed"] == 1


def test_unknown_regression_test_404(client_and_test):
    client, _ = client_and_test
    assert client.post("/regression-tests/nope/run",
                       json={"content": GOOD}).status_code == 404
    assert client.get("/regression-tests/nope/runs").status_code == 404
    assert client.post("/regression-tests/nope/run",
                       json={"content": ""}).status_code == 422


def test_runs_persist_in_sqlite(tmp_path):
    db = tmp_path / "rl.db"
    client = TestClient(create_app(seed=True, db_path=db))
    trace = client.get("/traces").json()[0]
    test = client.post(
        f"/traces/{trace['id']}/regression-test", json={}
    ).json()
    run = client.post(f"/regression-tests/{test['id']}/run",
                      json={"content": GOOD}).json()
    assert run["passed"] is True

    reopened = TestClient(create_app(seed=True, db_path=db))
    runs = reopened.get(f"/regression-tests/{test['id']}/runs").json()
    assert len(runs) == 1
    assert runs[0]["id"] == run["id"] and runs[0]["passed"] is True
