"""Inverse Rayleigh audit: heavy tail."""
from fastapi.testclient import TestClient

from app import __version__
from app.inverse_rayleigh import (
    extract_inverse_rayleigh, inverse_rayleigh)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.rayleigh import extract_rayleigh

# Inverse Rayleigh scale sigma (density
# (2 sigma^2/x^3) exp(-sigma^2/x^2), CDF
# exp(-sigma^2/x^2), x > 0; mean/median/mode
# verified by numerical integration; E[X^2]
# diverges, so no variance/sd/skewness).
# sigma = 1: mean 1.7725 (not Rayleigh 1.2533),
# median 1.2011 (not 1.1774), mode 0.8165
# (not 1), P(X <= 2) = 0.7788 (not Rayleigh
# CDF 0.8647), P(X > 2) = 0.2212, density at
# 2 is 0.1947. sigma = 2: mean 3.5449,
# median 2.4022, mode 1.6330, P(X <= 2) = 0.3679.
EVIDENCE = ("Inverse Rayleigh distribution with "
            "scale sigma = 1, so the mean is 1.2533.")
WRONG = EVIDENCE
RIGHT = ("Inverse Rayleigh distribution with "
         "scale sigma = 1, "
         "P(X <= 2) = 0.7788, "
         "P(X > 2) = 0.2212, "
         "mean = 1.7725, "
         "median = 1.2011, mode = 0.8165.")
REQUEST = "What is the inverse Rayleigh mean?"


def _trace(steps, agent="stats-agent", tags=()):
    trace = Trace(agent_name=agent, input=REQUEST,
                  tags=list(tags))
    built = []
    for step_type, content, chunks, passed in steps:
        step = Step(trace_id=trace.id, type=step_type,
                    content=content,
                    evidence_chunks=list(chunks))
        if passed is not None:
            step.judge_result = JudgeResult(
                step_id=step.id, passed=passed,
                groundedness_score=0.9)
        built.append(step)
    trace.steps = built
    return trace


def _out(content, chunks=(), passed=None):
    return (StepType.output, content, chunks, passed)


def _kinds(text):
    return [f["kind"]
            for f in extract_inverse_rayleigh(text)]


def test_grounded_rayleigh_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_inverse_rayleigh(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "plain Rayleigh mean" in found[0]["detail"]
    # The plain Rayleigh audit must not claim
    # inverse Rayleigh sentences.
    assert extract_rayleigh(WRONG) == []


def test_correct_all_five_and_traps():
    assert _kinds(RIGHT) == [None] * 5
    assert _kinds(
        "Inverse Rayleigh variable with scale "
        "parameter sigma = 2, mean = 3.5449, "
        "median = 2.4022, mode = 1.6330, "
        "P(X <= 2) = 0.3679."
    ) == [None] * 4
    found = extract_inverse_rayleigh(
        "Inverse Rayleigh distribution with scale "
        "sigma = 1, "
        "P(X <= 2) = 0.8647, P(X > 2) = 0.1353, "
        "P(X = 2) = 0.1947, P(X <= 2) = 0.2212.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 4
    details = " ".join(f["detail"] for f in found)
    assert "plain Rayleigh CDF" in details
    assert "plain Rayleigh survival" in details
    assert "density quoted as a point" in details
    assert "wrong tail" in details
    cases = [
        ("mean = 1.2533", "plain Rayleigh mean"),
        ("mean = 1.2011", "median quoted as the mean"),
        ("mean = 1", "scale sigma quoted as the mean"),
        ("median = 1.1774", "plain Rayleigh median"),
        ("median = 1.7725", "mean quoted as the median"),
        ("mode = 1", "plain Rayleigh mode"),
        ("mode = 1.2011", "median quoted as the mode"),
    ]
    for claim, needle in cases:
        found = extract_inverse_rayleigh(
            "Inverse Rayleigh distribution with "
            "scale sigma = 1, " + claim + ".")
        assert len(found) == 1, claim
        assert found[0]["kind"] is not None, claim
        assert needle in found[0]["detail"], claim


def test_no_variance_and_invalid():
    for claim in ("variance = 0.8584",
                  "standard deviation = 0.9265",
                  "skewness = 0.6311"):
        assert _kinds(
            "Inverse Rayleigh distribution with "
            "scale sigma = 1, " + claim + "."
        ) == ["invalid_configuration"], claim
    assert _kinds(
        "Inverse Rayleigh distribution with scale "
        "sigma = 0, mean = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Inverse Rayleigh distribution with scale "
        "sigma = 1, P(X <= 2) = 1.5."
    ) == ["invalid_configuration"]


def test_not_parsed():
    assert _kinds("InverseRayleigh(1), mean = 1.2533.") == []
    assert _kinds(
        "Inverse Rayleigh distribution, "
        "mean = 1.2533.") == []
    assert _kinds(
        "Rayleigh distribution with scale "
        "sigma = 1, mean = 1.7725.") == []
    assert _kinds(
        "Inverse Rayleigh distribution with scale "
        "sigma = 1 given that it rained, "
        "mean = 1.2533.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = inverse_rayleigh(traces)
    assert report["verdict"] == "errors_found"
    assert report["inverse_rayleigh_claims_checked"] == 6
    assert report["inverse_rayleigh_claims_correct"] == 5
    assert report["inverse_rayleigh_error_rate"] == 0.167
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert inverse_rayleigh(
        traces, tag="stats")["total_traces"] == 1
    empty = inverse_rayleigh([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_inverse_rayleigh_claims"
    assert empty["inverse_rayleigh_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/inverse-rayleigh").json()
        assert "inverse_rayleigh_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Inverse Rayleigh distribution with scale "
        "sigma = 1, P(X <= 2) = 77.88%."
    ) == [None]
    assert _kinds(
        "Inverse Rayleigh distribution with scale "
        "sigma = 1, mean is about 1.77."
    ) == [None]
