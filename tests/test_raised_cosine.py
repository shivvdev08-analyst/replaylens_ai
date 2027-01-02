"""Raised cosine audit: bounded, symmetric."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.raised_cosine import extract_raised_cosine, raised_cosine
from app.semicircle import extract_semicircle
from app.triangular import extract_triangular

# Raised cosine centre mu, scale s (support
# [mu - s, mu + s], density
# [1 + cos(pi (x - mu)/s)]/(2s), CDF
# 1/2 [1 + t + sin(pi t)/pi], t = (x - mu)/s;
# verified by numerical integration).
# mu = 0, s = 2: mean = median = mode 0,
# variance 0.5228 (s^2 (1/3 - 2/pi^2); not
# triangular s^2/6 = 0.6667, not semicircle
# s^2/4 = 1, not uniform s^2/3 = 1.3333),
# sd 0.7230 (0.36151 s; not triangular
# 0.8165, not semicircle 1, not uniform
# 1.1547, not s), skewness 0,
# P(X <= 1) = 0.9092 (not triangular CDF
# 0.875, not semicircle CDF 0.8045, not
# uniform CDF 0.75), P(X > 1) = 0.0908,
# P(X <= 2) = 1, P(X <= -2) = 0,
# density at 0 is 0.5.
PREFIX = ("Raised cosine distribution "
          "with centre mu = 0 and scale s = 2, ")
EVIDENCE = PREFIX + "so the variance is 0.6667."
WRONG = EVIDENCE
RIGHT = (PREFIX
         + "P(X <= 1) = 0.9092, "
         "P(X > 1) = 0.0908, "
         "mean = 0, variance = 0.5228, "
         "standard deviation = 0.7230, "
         "median = 0, mode = 0, "
         "skewness = 0.")
REQUEST = "What is the raised cosine variance?"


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
    return [f["kind"] for f in extract_raised_cosine(text)]


def test_grounded_triangular_variance_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_raised_cosine(WRONG)
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "triangular variance" in found[0]["detail"]
    # Neighbouring audits must not claim raised
    # cosine sentences, and vice versa.
    assert extract_triangular(WRONG) == []
    assert extract_semicircle(WRONG) == []
    assert _kinds(
        "Wigner semicircle distribution with "
        "centre mu = 0 and radius R = 2, "
        "variance = 1.") == []


def test_correct_claims_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    assert _kinds(
        "Raised cosine variable with "
        "location mu = 2 and scale s = 4, "
        "P(X <= 4) = 0.9092, mean = 2, "
        "variance = 2.0911, "
        "standard deviation = 1.4460, "
        "median = 2, mode = 2, "
        "skewness = 0."
    ) == [None] * 7
    assert _kinds(PREFIX + "P(X <= 2) = 1.") == [None]
    assert _kinds(PREFIX + "P(X <= -2) = 0.") == [None]
    found = extract_raised_cosine(
        PREFIX
        + "P(X <= 1) = 0.75, P(X > 1) = 0.25, "
        "P(X = 0) = 0.5, P(X <= 1) = 0.875, "
        "P(X <= 1) = 0.8045, P(X <= 1) = 0.0908.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 6
    details = " ".join(f["detail"] for f in found)
    assert "uniform CDF" in details
    assert "uniform survival" in details
    assert "density quoted as a point" in details
    assert "triangular CDF" in details
    assert "semicircle CDF" in details
    assert "wrong tail" in details
    cases = [
        ("mean = 2", "upper endpoint mu + s quoted as the mean"),
        ("variance = 0.6667", "triangular variance"),
        ("variance = 1", "semicircle variance"),
        ("variance = 1.3333", "uniform variance"),
        ("variance = 4", "s^2 quoted as the variance"),
        ("standard deviation = 0.8165",
         "triangular standard deviation"),
        ("standard deviation = 1",
         "semicircle standard deviation"),
        ("standard deviation = 1.1547",
         "uniform standard deviation"),
        ("standard deviation = 2",
         "scale s quoted as the standard deviation"),
        ("median = 2",
         "upper endpoint mu + s quoted as the median"),
        ("mode = 2",
         "upper endpoint mu + s quoted as the mode"),
        ("skewness = 0.5", "symmetric about mu"),
    ]
    for claim, needle in cases:
        found = extract_raised_cosine(PREFIX + claim + ".")
        assert len(found) == 1, claim
        assert found[0]["kind"] is not None, claim
        assert needle in found[0]["detail"], claim


def test_invalid_configuration():
    assert _kinds(
        "Raised cosine distribution with "
        "centre mu = 0 and scale s = 0, "
        "variance = 1.") == ["invalid_configuration"]
    assert _kinds(
        "Raised cosine distribution with "
        "centre mu = 0 and scale s = -2, "
        "variance = 1.") == ["invalid_configuration"]
    assert _kinds(PREFIX + "P(X <= 1) = 1.5.") \
        == ["invalid_configuration"]
    assert _kinds(PREFIX + "variance = -1.") \
        == ["invalid_configuration"]
    assert _kinds(PREFIX + "mean is undefined.") \
        == ["wrong_mean"]
    assert _kinds(PREFIX + "skewness is infinite.") \
        == ["wrong_skewness"]


def test_not_parsed():
    assert _kinds("RaisedCosine(0, 2), variance = 0.6667.") == []
    assert _kinds(
        "Raised cosine distribution with "
        "scale s = 2, variance = 0.6667.") == []
    assert _kinds(
        "Raised cosine distribution with "
        "centre mu = 0, variance = 0.6667.") == []
    assert _kinds(
        PREFIX + "variance = 0.6667 given that "
        "it rained.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = raised_cosine(traces)
    assert report["verdict"] == "errors_found"
    assert report["raised_cosine_claims_checked"] == 9
    assert report["raised_cosine_claims_correct"] == 8
    assert report["raised_cosine_error_rate"] == 0.111
    assert report["by_kind"]["wrong_variance"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert raised_cosine(traces, tag="stats")["total_traces"] == 1
    empty = raised_cosine([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_raised_cosine_claims"
    assert empty["raised_cosine_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/raised-cosine").json()
        assert "raised_cosine_claims_checked" in body
        assert "wrong_variance" in body["by_kind"]
        assert "wrong_sd" in body["by_kind"]
        assert "wrong_skewness" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(PREFIX + "P(X <= 1) = 90.92%.") == [None]
    assert _kinds(PREFIX + "variance is about 0.53.") == [None]
