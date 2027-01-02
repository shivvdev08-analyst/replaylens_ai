"""Gompertz audit: hazard grows, not constant."""
from fastapi.testclient import TestClient

from app import __version__
from app.gompertz import extract_gompertz, gompertz
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Gompertz shape a = 1, rate b = 0.5 (density
# b*exp(a*x)*exp(-(b/a)*(exp(a*x)-1)), CDF
# 1 - exp(-(b/a)*(exp(a*x)-1)), x >= 0; moments
# verified by numerical integration against
# mean = exp(b/a)/a * E1(b/a)): mean 0.9229
# (not 1/b = 2, the exponential mean), variance
# 0.3296 (not 1/b^2 = 4), sd 0.5741 (not 1/b),
# median 0.8697 (not ln2/b = 1.3863), mode
# (1/a)*ln(a/b) = 0.6931 (not 0), skewness
# 0.4342 (not 2), P(X <= 1) = 0.5765 (not
# exponential CDF 1 - exp(-b*x) = 0.3935),
# P(X > 1) = 0.4235 (not exp(-b*x) = 0.6065),
# density at 1 is 0.5756. Shape a = 0.5, rate
# b = 2: mean 0.4127, median 0.3196, mode 0
# (a <= b), variance 0.1244. Shape a = 2, rate
# b = 1: mode (1/a)*ln(a/b) = 0.3466, not
# ln(a/b) = 0.6931.
EVIDENCE = ("Gompertz distribution with "
            "shape a = 1 and rate b = 0.5, "
            "so the mean is 2.")
WRONG = EVIDENCE
RIGHT = ("Gompertz distribution with "
         "shape a = 1 and rate b = 0.5, "
         "P(X <= 1) = 0.5765, "
         "P(X > 1) = 0.4235, "
         "mean = 0.9229, variance = 0.3296, "
         "standard deviation = 0.5741, "
         "median = 0.8697, mode = 0.6931, "
         "skewness = 0.4342.")
REQUEST = "What is the Gompertz mean?"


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
    return [f["kind"] for f in extract_gompertz(text)]


def test_grounded_exponential_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_gompertz(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "1/b quoted as the mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # "shape parameter a" wording; a <= b has
    # mode 0 at the boundary.
    assert _kinds(
        "Gompertz variable with shape parameter "
        "a = 0.5 and rate parameter b = 2, "
        "mean = 0.4127, median = 0.3196, "
        "mode = 0, variance = 0.1244."
    ) == [None] * 4
    # Exponential CDF, exponential survival,
    # density as point probability, wrong tail.
    found = extract_gompertz(
        "Gompertz distribution with shape a = 1 "
        "and rate b = 0.5, P(X <= 1) = 0.3935, "
        "P(X > 1) = 0.6065, P(X = 1) = 0.5756, "
        "P(X > 1) = 0.5765.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 4
    details = " ".join(f["detail"] for f in found)
    assert "exponential CDF" in details
    assert "exponential survival" in details
    assert "density quoted as a point" in details
    assert "wrong tail" in details
    # ln(a/b) without the 1/a factor as mode.
    found = extract_gompertz(
        "Gompertz distribution with shape a = 2 "
        "and rate b = 1, mode = 0.6931.")
    assert [f["kind"] for f in found] == ["wrong_mode"]
    assert "1/a factor is missing" in found[0]["detail"]
    cases = [
        ("mode = 0.6931, median = 0.8697", None),
        ("mean = 2", "1/b quoted as the mean"),
        ("mean = 0.6931", "mode quoted as the mean"),
        ("mean = 0.8697", "median quoted as the mean"),
        ("variance = 4", "1/b^2 quoted"),
        ("variance = 0.5741",
         "standard deviation quoted as the variance"),
        ("standard deviation = 0.3296",
         "variance quoted as the sd"),
        ("standard deviation = 2",
         "1/b quoted as the sd"),
        ("median = 1.3863", "ln2/b quoted"),
        ("median = 0.9229", "mean quoted as the median"),
        ("mode = 0", "zero quoted as the mode"),
        ("mode = 0.9229", "mean quoted as the mode"),
        ("mode = 0.8697", "median quoted as the mode"),
        ("skewness = 2", "exponential skewness"),
        ("skewness = 0", "zero skewness quoted"),
    ]
    for claim, trap in cases:
        found = extract_gompertz(
            "Gompertz distribution with shape a = 1 "
            f"and rate b = 0.5, {claim}.")
        if trap is None:
            assert [f["kind"] for f in found] == [None] * 2
        else:
            assert len(found) == 1
            assert found[0]["kind"] is not None
            assert trap in found[0]["detail"], claim


def test_invalid_and_not_parsed():
    assert _kinds(
        "Gompertz distribution with shape a = 0 "
        "and rate b = 0.5, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Gompertz distribution with shape a = 1 "
        "and rate b = -0.5, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Gompertz distribution with shape a = 1 "
        "and rate b = 0.5, P(X <= 1) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Gompertz distribution with shape a = 1 "
        "and rate b = 0.5, variance = -1."
    ) == ["invalid_configuration"]
    assert _kinds("Gompertz(1, 0.5): mean = 2.") == []
    assert _kinds(
        "Gompertz distribution with shape a = 1, "
        "mean = 2.") == []
    assert _kinds(
        "Gompertz distribution with a = 1 and "
        "b = 0.5, mean = 2.") == []
    assert _kinds(
        "Gompertz distribution with shape a = 1 "
        "and rate b = 0.5 given that it rained, "
        "mean = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = gompertz(traces)
    assert report["verdict"] == "errors_found"
    assert report["gompertz_claims_checked"] == 9
    assert report["gompertz_claims_correct"] == 8
    assert report["gompertz_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert gompertz(traces, tag="stats")[
        "total_traces"] == 1
    empty = gompertz([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_gompertz_claims"
    assert empty["gompertz_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/gompertz").json()
        assert "gompertz_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Gompertz distribution with shape a = 1 "
        "and rate b = 0.5, P(X <= 1) = 57.65%."
    ) == [None]
    assert _kinds(
        "Gompertz distribution with shape a = 1 "
        "and rate b = 0.5, mean is about 0.92."
    ) == [None]
