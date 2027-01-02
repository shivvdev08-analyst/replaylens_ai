"""Lindley audit: not just an exponential."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.lindley import extract_lindley, lindley
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Lindley theta = 2: mean 0.6667 (not 1/theta =
# 0.5, the exponential mean), variance 0.3889
# (not 1/theta^2 = 0.25), sd 0.6236, median
# 0.4872 (not ln2/theta = 0.3466), mode 0,
# skewness 1.7563 (not 2), P(X <= 1) = 0.7744
# (not exponential CDF 0.8647, not Gamma(2,theta)
# CDF 0.5940), P(X > 1) = 0.2256, density at 1
# is 0.3609. theta = 0.5: mean 3.3333, median
# 2.6537, mode (1-theta)/theta = 1.
EVIDENCE = ("Lindley distribution with "
            "theta = 2, so the mean is 0.5.")
WRONG = EVIDENCE
RIGHT = ("Lindley distribution with "
         "theta = 2, P(X <= 1) = 0.7744, "
         "P(X > 1) = 0.2256, "
         "mean = 0.6667, variance = 0.3889, "
         "standard deviation = 0.6236, "
         "median = 0.4872, mode = 0, "
         "skewness = 1.7563.")
REQUEST = "What is the Lindley mean?"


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
    return [f["kind"] for f in extract_lindley(text)]


def test_grounded_exponential_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_lindley(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "1/theta quoted as the mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Greek theta and variable wording; theta < 1
    # has an interior mode (1-theta)/theta.
    assert _kinds(
        "Lindley variable with θ = 0.5, "
        "mean = 3.3333, median = 2.6537, "
        "mode = 1, variance = 7.5556."
    ) == [None] * 4
    # Exponential CDF, Gamma(2,theta) CDF, density
    # as point probability, wrong tail.
    found = extract_lindley(
        "Lindley distribution with theta = 2, "
        "P(X <= 1) = 0.8647, P(X <= 1) = 0.5940, "
        "P(X = 1) = 0.3609, P(X > 1) = 0.7744.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 4
    details = " ".join(f["detail"] for f in found)
    assert "exponential CDF" in details
    assert "Gamma(2, theta) CDF" in details
    assert "density quoted as a point" in details
    assert "wrong tail" in details
    cases = [
        ("mode = 0, median = 0.4872", None),
        ("mean = 0", "mode quoted as the mean"),
        ("mean = 0.4872", "median quoted as the mean"),
        ("variance = 0.25", "1/theta^2 quoted"),
        ("variance = 0.6236",
         "standard deviation quoted as the variance"),
        ("standard deviation = 0.3889",
         "variance quoted as the sd"),
        ("standard deviation = 0.5",
         "1/theta quoted as the sd"),
        ("median = 0.3466", "ln2/theta quoted"),
        ("median = 0.6667", "mean quoted as the median"),
        ("mode = 0.6667", "mean quoted as the mode"),
        ("mode = 0.4872", "median quoted as the mode"),
        ("skewness = 2", "exponential skewness"),
        ("skewness = 0", "zero skewness quoted"),
    ]
    for claim, trap in cases:
        found = extract_lindley(
            "Lindley distribution with "
            f"theta = 2, {claim}.")
        if trap is None:
            assert [f["kind"] for f in found] == [None] * 2
        else:
            assert len(found) == 1
            assert found[0]["kind"] is not None
            assert trap in found[0]["detail"], claim


def test_invalid_and_not_parsed():
    assert _kinds(
        "Lindley distribution with theta = 0, "
        "mean = 0.5.") == ["invalid_configuration"]
    assert _kinds(
        "Lindley distribution with theta = -2, "
        "mean = 0.5.") == ["invalid_configuration"]
    assert _kinds(
        "Lindley distribution with theta = 2, "
        "P(X <= 1) = 1.5.") == ["invalid_configuration"]
    assert _kinds(
        "Lindley distribution with theta = 2, "
        "variance = -1.") == ["invalid_configuration"]
    assert _kinds("Lindley(2): mean = 0.5.") == []
    assert _kinds(
        "Lindley distribution, mean = 0.5.") == []
    assert _kinds(
        "Lindley distribution with theta = 2 "
        "given that it rained, mean = 0.5.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = lindley(traces)
    assert report["verdict"] == "errors_found"
    assert report["lindley_claims_checked"] == 9
    assert report["lindley_claims_correct"] == 8
    assert report["lindley_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert lindley(traces, tag="stats")[
        "total_traces"] == 1
    empty = lindley([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_lindley_claims"
    assert empty["lindley_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/lindley").json()
        assert "lindley_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Lindley distribution with theta = 2, "
        "P(X <= 1) = 77.44%.") == [None]
    assert _kinds(
        "Lindley distribution with theta = 2, "
        "mean is about 0.67.") == [None]
