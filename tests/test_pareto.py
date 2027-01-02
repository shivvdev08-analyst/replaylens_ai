"""Pareto audit: mean is alpha*x_m/(alpha-1)."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.pareto import extract_pareto, pareto

# Pareto(x_m=2, alpha=3): mode = 2,
# median = 2 * 2^(1/3) = 2.5198, mean = 3,
# variance = 3*4/((2)^2 * 1) = 3, sd = 1.7321,
# P(X <= 4) = 1 - (2/4)^3 = 0.875,
# P(X > 4) = 0.125, f(2) = alpha/x_m = 1.5.
EVIDENCE = ("Pareto distribution with scale "
            "x_m = 2, shape alpha = 3, so the mean "
            "is 2.")
WRONG = EVIDENCE
RIGHT = ("Pareto distribution with scale x_m = 2, "
         "shape alpha = 3, P(X <= 4) = 0.875, "
         "P(X > 4) = 0.125, f(2) = 1.5, "
         "mean = 3, variance = 3, "
         "standard deviation = 1.7321, "
         "median = 2.5198, mode = 2.")
REQUEST = "What is the Pareto mean?"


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
    return [f["kind"] for f in extract_pareto(text)]


def test_grounded_mode_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_pareto(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "alpha*x_m/(alpha-1)" in found[0]["detail"]
    assert "x_m is the mode" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Variance = x_m^2, sd = x_m, median = x_m,
    # mode = mean.
    found = extract_pareto(
        "Pareto distribution with scale x_m = 2, "
        "shape alpha = 3, variance = 4, "
        "standard deviation = 2.0, median = 2, "
        "mode = 3.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    assert "x_m^2 quoted" in found[0]["detail"]
    # Density as point probability, survival as CDF,
    # mass below the minimum.
    found = extract_pareto(
        "Pareto distribution with scale x_m = 2, "
        "shape alpha = 3, P(X = 2) = 1.5, "
        "P(X <= 4) = 0.125, P(X <= 1) = 0.5.")
    assert [f["kind"] for f in found] == [
        "invalid_configuration", "wrong_probability",
        "wrong_probability"]
    assert "wrong tail" in found[1]["detail"]
    assert "support starts at x_m" in found[2]["detail"]


def test_moments_that_do_not_exist():
    # alpha <= 1: no finite mean. alpha <= 2: mean
    # may exist, variance/sd do not.
    found = extract_pareto(
        "Pareto distribution with scale x_m = 2, "
        "shape alpha = 1, mean = 4, median = 4.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", None]
    assert "does not exist" in found[0]["detail"]
    found = extract_pareto(
        "Pareto distribution with scale x_m = 2, "
        "shape alpha = 2, mean = 4, variance = 8, "
        "standard deviation = 2.8284.")
    assert [f["kind"] for f in found] == [
        None, "wrong_variance",
        "wrong_standard_deviation"]


def test_variants_and_invalid():
    assert _kinds(
        "Pareto-distributed with x_m = 2, alpha = 3, "
        "median = 2.5198, P(X <= 4) = 87.5%, "
        "variance = 3."
    ) == [None, None, None]
    assert _kinds(
        "Pareto distribution, minimum = 2, "
        "shape = 3, mode = 2.") == [None]
    assert _kinds(
        "Pareto distribution with xm = 2, α = 3, "
        "median = 2.5198.") == [None]
    assert _kinds(
        "Pareto distribution with scale x_m = 0, "
        "shape alpha = 3, median = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Pareto distribution with scale x_m = 2, "
        "shape alpha = -3, median = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Pareto distribution with scale x_m = 2, "
        "shape alpha = 3, variance = -3."
    ) == ["invalid_configuration"]
    # Bare pair not parsed, no name, conditional.
    assert _kinds("Pareto(2, 3): mean = 2.") == []
    assert _kinds(
        "With x_m = 2, alpha = 3, mean = 2.") == []
    assert _kinds(
        "Pareto distribution with x_m = 2, "
        "alpha = 3 given that it rained, "
        "mean = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = pareto(traces)
    assert report["verdict"] == "errors_found"
    assert report["pareto_claims_checked"] == 9
    assert report["pareto_claims_correct"] == 8
    assert report["pareto_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert pareto(traces, tag="stats")[
        "total_traces"] == 1
    empty = pareto([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_pareto_claims"
    assert empty["pareto_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/pareto").json()
        assert "pareto_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]
