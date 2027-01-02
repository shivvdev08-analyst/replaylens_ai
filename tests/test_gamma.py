"""Gamma audit: waiting time, shape x scale."""
from fastapi.testclient import TestClient

from app import __version__
from app.gamma import extract_gamma, gamma
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Gamma(shape k=2, scale theta=3): mean 6, variance
# 18, sd 4.2426, median 5.035, mode 3,
# P(X <= 6) = 0.594, f(3) = 0.1226. Claimed mean
# 0.6667 is k / theta (scale treated as a rate).
EVIDENCE = ("Gamma distribution with shape k = 2, "
            "scale theta = 3, so the mean is 0.6667.")
WRONG = EVIDENCE
RIGHT = ("Gamma distribution with shape k = 2, "
         "scale theta = 3, P(X <= 6) = 0.594, "
         "P(X > 6) = 0.406, f(3) = 0.1226, "
         "mean = 6, variance = 18, "
         "standard deviation = 4.2426, "
         "median = 5.035, mode = 3.")
REQUEST = "What is the gamma mean?"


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
    return [f["kind"] for f in extract_gamma(text)]


def test_grounded_shape_over_scale_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_gamma(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "shape / scale" in found[0]["detail"]
    assert "treats the scale theta as a rate" \
        in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Variance scale not squared, sd = variance,
    # mode = mean.
    found = extract_gamma(
        "Gamma distribution with shape k = 2, "
        "scale theta = 3, variance = 6, "
        "standard deviation = 18, mode = 6.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_mode"]
    assert "scale not squared" in found[0]["detail"]
    assert "square root" in found[1]["detail"]
    assert "mean quoted as the mode" in found[2]["detail"]
    # Density as point probability, mean as median.
    found = extract_gamma(
        "Gamma distribution with shape k = 2, "
        "scale theta = 3, P(X = 3) = 0.1226, "
        "median = 6.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_median"]
    assert "density f(x) quoted" in found[0]["detail"]
    # Exponential CDF (shape 1) and wrong tail.
    found = extract_gamma(
        "Gamma distribution with shape k = 2, "
        "scale theta = 3, P(X <= 6) = 0.8647, "
        "P(X > 6) = 0.594.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability"]
    assert "exponential answer" in found[0]["detail"]
    assert "wrong tail" in found[1]["detail"]


def test_variants_and_support():
    # Rate form: lambda = 1/3, mean k/lambda = 6;
    # percent probability.
    assert _kinds(
        "Gamma distribution, shape = 2, "
        "rate lambda = 0.3333, mean = 6, "
        "P(X <= 6) = 59.4%.") == [None, None]
    # Shape 1 is exponential: CDF 1 - exp(-x/theta),
    # mode at 0.
    assert _kinds(
        "Gamma distribution with shape k = 1, "
        "scale theta = 3, P(X <= 3) = 0.6321, "
        "mean = 3, variance = 9, mode = 0."
    ) == [None, None, None, None]
    # Greek letters; consistent scale + rate.
    assert _kinds(
        "Gamma distribution, α = 2, θ = 3, "
        "λ = 0.3333, mean = 6.") == [None]
    # Shape below 1: peak at 0, density 0 below 0.
    assert _kinds(
        "Gamma distribution with shape k = 0.5, "
        "scale theta = 2, mode = 0, "
        "density at -1 is 0.") == [None, None]


def test_invalid_and_unrelated():
    assert _kinds(
        "Gamma distribution with shape k = 0, "
        "scale theta = 3, mean = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Gamma distribution with shape k = 2, "
        "scale theta = -3, mean = 6."
    ) == ["invalid_configuration"]
    # Scale and rate that disagree (rate != 1/scale).
    assert _kinds(
        "Gamma distribution with shape k = 2, "
        "scale theta = 3, rate lambda = 3, mean = 6."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Gamma distribution with shape k = 2, "
        "scale theta = 3, variance = -18."
    ) == ["invalid_configuration"]
    # Bare pair not parsed (scale/rate ambiguous),
    # no name, conditional.
    assert _kinds("Gamma(2, 3): mean = 0.6667.") == []
    assert _kinds(
        "With shape k = 2, scale theta = 3, "
        "mean = 0.6667.") == []
    assert _kinds(
        "Gamma distribution with shape k = 2, "
        "scale theta = 3 given that it rained, "
        "mean = 0.6667.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = gamma(traces)
    assert report["verdict"] == "errors_found"
    assert report["gamma_claims_checked"] == 9
    assert report["gamma_claims_correct"] == 8
    assert report["gamma_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert gamma(traces, tag="stats")[
        "total_traces"] == 1
    empty = gamma([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_gamma_claims"
    assert empty["gamma_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/gamma").json()
        assert "gamma_claims_checked" in body
        assert "wrong_density" in body["by_kind"]
