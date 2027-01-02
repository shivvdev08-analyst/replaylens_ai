"""Wigner semicircle audit: bounded, symmetric."""
from fastapi.testclient import TestClient

from app import __version__
from app.arcsine import extract_arcsine
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.semicircle import extract_semicircle, semicircle
from app.uniform import extract_uniform

# Wigner semicircle centre mu, radius R
# (support [mu - R, mu + R], density
# 2 sqrt(R^2 - (x - mu)^2)/(pi R^2), CDF
# 1/2 + [t sqrt(1 - t^2) + asin(t)]/pi with
# t = (x - mu)/R clamped; verified by
# numerical integration). mu = 0, R = 2:
# mean = median = mode 0, variance 1
# (R^2/4; not uniform R^2/3 = 1.3333, not
# arcsine R^2/2 = 2, not R^2), sd 1 (R/2;
# not uniform 1.1547, not arcsine 1.4142,
# not R), skewness 0, P(X <= 1) = 0.8045
# (not uniform CDF 0.75, not arcsine CDF
# 0.6667), P(X > 1) = 0.1955, P(X <= 2) = 1,
# P(X <= -2) = 0, density at 0 is 0.3183.
PREFIX = ("Wigner semicircle distribution "
          "with centre mu = 0 and radius R = 2, ")
EVIDENCE = PREFIX + "so the variance is 1.3333."
WRONG = EVIDENCE
RIGHT = (PREFIX
         + "P(X <= 1) = 0.8045, "
         "P(X > 1) = 0.1955, "
         "mean = 0, variance = 1, "
         "standard deviation = 1, "
         "median = 0, mode = 0, "
         "skewness = 0.")
REQUEST = "What is the Wigner semicircle variance?"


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
    return [f["kind"] for f in extract_semicircle(text)]


def test_grounded_uniform_variance_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_semicircle(WRONG)
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "uniform variance" in found[0]["detail"]
    # The neighbouring uniform and arcsine
    # audits must not claim Wigner semicircle
    # sentences, and vice versa.
    assert extract_uniform(WRONG) == []
    assert extract_arcsine(WRONG) == []
    assert _kinds(
        "Uniform distribution on [-2, 2], "
        "variance = 1.") == []
    assert _kinds(
        "Arcsine distribution with a = -2 "
        "and b = 2, variance = 1.") == []


def test_correct_claims_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    assert _kinds(
        "Wigner semicircle variable with "
        "location mu = 2 and radius R = 4, "
        "P(X <= 4) = 0.8045, mean = 2, "
        "variance = 4, "
        "standard deviation = 2, "
        "median = 2, mode = 2, "
        "skewness = 0."
    ) == [None] * 7
    assert _kinds(PREFIX + "P(X <= 2) = 1.") == [None]
    assert _kinds(PREFIX + "P(X <= -2) = 0.") == [None]
    found = extract_semicircle(
        PREFIX
        + "P(X <= 1) = 0.75, P(X > 1) = 0.25, "
        "P(X = 0) = 0.3183, P(X <= 1) = 0.6667, "
        "P(X <= 1) = 0.1955.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 5
    details = " ".join(f["detail"] for f in found)
    assert "uniform CDF" in details
    assert "uniform survival" in details
    assert "density quoted as a point" in details
    assert "arcsine CDF" in details
    assert "wrong tail" in details
    cases = [
        ("mean = 2", "upper endpoint mu + R quoted as the mean"),
        ("variance = 1.3333", "uniform variance"),
        ("variance = 2", "arcsine variance"),
        ("variance = 4", "R^2 quoted as the variance"),
        ("standard deviation = 1.1547",
         "uniform standard deviation"),
        ("standard deviation = 1.4142",
         "arcsine standard deviation"),
        ("standard deviation = 2",
         "radius R quoted as the standard deviation"),
        ("median = 2",
         "upper endpoint mu + R quoted as the median"),
        ("mode = 2",
         "upper endpoint mu + R quoted as the mode"),
        ("skewness = 0.5", "symmetric about mu"),
    ]
    for claim, needle in cases:
        found = extract_semicircle(PREFIX + claim + ".")
        assert len(found) == 1, claim
        assert found[0]["kind"] is not None, claim
        assert needle in found[0]["detail"], claim


def test_invalid_configuration():
    assert _kinds(
        "Wigner semicircle distribution with "
        "centre mu = 0 and radius R = 0, "
        "variance = 1.") == ["invalid_configuration"]
    assert _kinds(
        "Wigner semicircle distribution with "
        "centre mu = 0 and radius R = -2, "
        "variance = 1.") == ["invalid_configuration"]
    assert _kinds(PREFIX + "P(X <= 1) = 1.5.") \
        == ["invalid_configuration"]
    assert _kinds(PREFIX + "variance = -1.") \
        == ["invalid_configuration"]
    # Every Wigner semicircle moment is
    # finite, so claiming otherwise is wrong.
    assert _kinds(PREFIX + "mean is undefined.") \
        == ["wrong_mean"]
    assert _kinds(PREFIX + "skewness is infinite.") \
        == ["wrong_skewness"]


def test_not_parsed():
    assert _kinds("Wigner(0, 2), variance = 1.3333.") == []
    assert _kinds(
        "Wigner semicircle distribution with "
        "radius R = 2, variance = 1.3333.") == []
    assert _kinds(
        "Wigner semicircle distribution with "
        "centre mu = 0, variance = 1.3333.") == []
    assert _kinds(
        "Uniform distribution on [-2, 2], "
        "variance = 1.3333.") == []
    assert _kinds(
        "Arcsine distribution with a = -2 "
        "and b = 2, variance = 2.") == []
    assert _kinds(
        PREFIX + "variance = 1.3333 given that "
        "it rained.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = semicircle(traces)
    assert report["verdict"] == "errors_found"
    assert report["semicircle_claims_checked"] == 9
    assert report["semicircle_claims_correct"] == 8
    assert report["semicircle_error_rate"] == 0.111
    assert report["by_kind"]["wrong_variance"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert semicircle(traces, tag="stats")["total_traces"] == 1
    empty = semicircle([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_semicircle_claims"
    assert empty["semicircle_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/semicircle").json()
        assert "semicircle_claims_checked" in body
        assert "wrong_variance" in body["by_kind"]
        assert "wrong_sd" in body["by_kind"]
        assert "wrong_skewness" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(PREFIX + "P(X <= 1) = 80.45%.") == [None]
    assert _kinds(PREFIX + "variance is about 1.02.") == [None]
