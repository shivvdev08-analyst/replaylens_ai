"""Weibull audit: characteristic life != mean."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.weibull import extract_weibull, weibull

# Weibull(shape k=2, scale lambda=10): mean 8.862,
# variance 21.46, sd 4.6325, median 8.3255,
# mode 7.0711, P(X <= 5) = 0.2212, P(X > 10) =
# 0.3679, f(10) = 0.07358, h(10) = 0.2. Claimed
# mean 10 is the scale / characteristic life.
EVIDENCE = ("Weibull distribution with shape k = 2, "
            "scale lambda = 10, so the mean is 10.")
WRONG = EVIDENCE
RIGHT = ("Weibull distribution with shape k = 2, "
         "scale lambda = 10, P(X <= 5) = 0.2212, "
         "P(X > 10) = 0.3679, f(10) = 0.07358, "
         "h(10) = 0.2, mean = 8.862, "
         "variance = 21.46, "
         "standard deviation = 4.6325, "
         "median = 8.3255, mode = 7.0711.")
REQUEST = "What is the Weibull mean?"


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
    return [f["kind"] for f in extract_weibull(text)]


def test_grounded_scale_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_weibull(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "characteristic" in found[0]["detail"]
    assert "63.2%" in found[0]["detail"]


def test_correct_all_nine_and_traps():
    assert _kinds(RIGHT) == [None] * 9
    # Variance lambda^2, sd = variance, median/mode
    # = scale.
    found = extract_weibull(
        "Weibull distribution with shape k = 2, "
        "scale lambda = 10, variance = 100, "
        "standard deviation = 21.46, median = 10, "
        "mode = 10.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    assert "exponential variance" in found[0]["detail"]
    assert "square root" in found[1]["detail"]
    assert "63.2%" in found[2]["detail"]
    # Density as point probability, hazard 1/lambda.
    found = extract_weibull(
        "Weibull distribution with shape k = 2, "
        "scale lambda = 10, P(X = 10) = 0.07358, "
        "hazard at 10 is 0.1.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_hazard"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "constant hazard" in found[1]["detail"]
    # Exponential CDF/survival (shape 1), wrong tail.
    found = extract_weibull(
        "Weibull distribution with shape k = 2, "
        "scale lambda = 10, P(X <= 5) = 0.3935, "
        "P(X > 5) = 0.2212.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability"]
    assert "exponential answer" in found[0]["detail"]
    assert "wrong tail" in found[1]["detail"]


def test_variants_and_support():
    # Beta/eta naming, percent probability.
    assert _kinds(
        "Weibull distribution, shape beta = 2, "
        "characteristic life eta = 10, "
        "mean = 8.862, P(X <= 5) = 22.12%."
    ) == [None, None]
    # Shape 1 is exponential: mean = sd = lambda,
    # constant hazard, mode at 0.
    assert _kinds(
        "Weibull distribution with shape k = 1, "
        "scale lambda = 10, P(X <= 10) = 0.6321, "
        "mean = 10, standard deviation = 10, "
        "hazard at 5 is 0.1, mode = 0."
    ) == [None, None, None, None, None]
    # Greek letters.
    assert _kinds(
        "Weibull distribution, β = 2, λ = 10, "
        "mean = 8.862.") == [None]
    # Shape below 1: peak at 0, density 0 below 0.
    assert _kinds(
        "Weibull distribution with shape k = 0.5, "
        "scale lambda = 10, mode = 0, "
        "density at -1 is 0.") == [None, None]


def test_invalid_and_unrelated():
    assert _kinds(
        "Weibull distribution with shape k = 0, "
        "scale lambda = 10, mean = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Weibull distribution with shape k = 2, "
        "scale lambda = -10, mean = 8.862."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Weibull distribution with shape k = 2, "
        "scale lambda = 10, variance = -21.46."
    ) == ["invalid_configuration"]
    # Bare pair not parsed (argument order varies),
    # no name, conditional.
    assert _kinds("Weibull(2, 10): mean = 10.") == []
    assert _kinds(
        "With shape k = 2, scale lambda = 10, "
        "mean = 10.") == []
    assert _kinds(
        "Weibull distribution with shape k = 2, "
        "scale lambda = 10 given that it rained, "
        "mean = 10.") == []
    # Inverse Weibull is a different distribution
    # (its own audit); not claimed here even with
    # shape k wording this audit would parse.
    assert _kinds(
        "Inverse Weibull distribution with "
        "shape k = 2, scale lambda = 1, "
        "mean = 1.7725.") == []
    assert _kinds(
        "Inverse-Weibull distribution with "
        "shape = 2, scale = 1, mean = 1.7725.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = weibull(traces)
    assert report["verdict"] == "errors_found"
    assert report["weibull_claims_checked"] == 10
    assert report["weibull_claims_correct"] == 9
    assert report["weibull_error_rate"] == 0.1
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert weibull(traces, tag="stats")[
        "total_traces"] == 1
    empty = weibull([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_weibull_claims"
    assert empty["weibull_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/weibull").json()
        assert "weibull_claims_checked" in body
        assert "wrong_hazard" in body["by_kind"]
