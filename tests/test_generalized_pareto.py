"""Generalized Pareto audit: xi sets the tail."""
from fastapi.testclient import TestClient

from app import __version__
from app.generalized_pareto import (
    extract_generalized_pareto, generalized_pareto)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Generalized Pareto xi = 0.25, sigma = 2:
# mean 2.6667 (not sigma = 2, the exponential
# mean), variance 14.2222 (not sigma^2 = 4), sd
# 3.7712, median 1.5137 (not sigma*ln2 =
# 1.3863), mode 0, skewness 7.0711 (not 2, the
# exponential skewness), P(X <= 2) = 0.5904,
# P(X <= 4) = 0.8025, P(X > 2) = 0.4096,
# density at 2 is 0.16384.
EVIDENCE = ("Generalized Pareto distribution with "
            "xi = 0.25 and sigma = 2, "
            "so the mean is 2.")
WRONG = EVIDENCE
RIGHT = ("Generalized Pareto distribution with "
         "xi = 0.25 and sigma = 2, "
         "P(X <= 2) = 0.5904, "
         "P(X <= 4) = 0.8025, P(X > 2) = 0.4096, "
         "mean = 2.6667, variance = 14.2222, "
         "standard deviation = 3.7712, "
         "median = 1.5137, mode = 0, "
         "skewness = 7.0711.")
REQUEST = "What is the generalized Pareto mean?"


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
            for f in extract_generalized_pareto(text)]


def test_grounded_sigma_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_generalized_pareto(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "sigma quoted as the mean" in found[0]["detail"]


def test_correct_all_nine_and_traps():
    assert _kinds(RIGHT) == [None] * 9
    # Greek parameters, shape/scale wording and
    # the generalised spelling.
    assert _kinds(
        "Generalised Pareto variable with shape "
        "ξ = 0.25 and scale σ = 2, mean = 2.6667, "
        "median = 1.5137, P(X <= 2) = 0.5904."
    ) == [None] * 3
    # xi = 0 is the exponential limit; xi < 0 has
    # a finite upper endpoint -sigma/xi = 4, so
    # P(X <= 5) = 1 and P(X = 5) = 0 beyond it.
    assert _kinds(
        "Generalized Pareto distribution with "
        "xi = 0 and sigma = 2, mean = 2, "
        "median = 1.3863, P(X <= 2) = 0.6321."
    ) == [None] * 3
    assert _kinds(
        "Generalized Pareto distribution with "
        "xi = -0.5 and sigma = 2, mean = 1.3333, "
        "median = 1.1716, mode = 0, "
        "P(X <= 2) = 0.75, P(X <= 5) = 1, "
        "P(X = 5) = 0."
    ) == [None] * 6
    # xi < -1: the mode is the upper endpoint.
    assert _kinds(
        "Generalized Pareto distribution with "
        "xi = -2 and sigma = 2, mode = 1."
    ) == [None]
    # Plain Pareto CDF, exponential CDF, density
    # as point probability, wrong tail.
    found = extract_generalized_pareto(
        "Generalized Pareto distribution with "
        "xi = 0.25 and sigma = 2, "
        "P(X <= 4) = 0.9375, P(X <= 2) = 0.6321, "
        "P(X = 2) = 0.16384, P(X > 2) = 0.5904.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 4
    details = " ".join(f["detail"] for f in found)
    assert "plain Pareto CDF" in details
    assert "exponential CDF" in details
    assert "density quoted as a point" in details
    assert "wrong tail" in details
    # Mode/median as mean, sigma^2 as variance,
    # sd as variance and vice versa, sigma as sd,
    # sigma*ln2/mean as median, mean/median as
    # mode, exponential/zero skewness.
    cases = [
        ("mode = 0, median = 1.5137", None),
        ("mean = 0", "mode quoted as the mean"),
        ("mean = 1.5137", "median quoted as the mean"),
        ("variance = 4", "sigma^2 quoted"),
        ("variance = 3.7712",
         "standard deviation quoted as the variance"),
        ("standard deviation = 14.2222",
         "variance quoted as the sd"),
        ("standard deviation = 2",
         "sigma quoted as the sd"),
        ("median = 1.3863", "sigma*ln2 quoted"),
        ("median = 2.6667", "mean quoted as the median"),
        ("mode = 2.6667", "mean quoted as the mode"),
        ("mode = 1.5137", "median quoted as the mode"),
        ("skewness = 2", "exponential (xi = 0)"),
        ("skewness = 0", "zero skewness quoted"),
    ]
    for claim, trap in cases:
        found = extract_generalized_pareto(
            "Generalized Pareto distribution with "
            f"xi = 0.25 and sigma = 2, {claim}.")
        if trap is None:
            assert [f["kind"] for f in found] == [None] * 2
        else:
            assert len(found) == 1
            assert found[0]["kind"] is not None
            assert trap in found[0]["detail"], claim


def test_invalid_and_not_parsed():
    assert _kinds(
        "Generalized Pareto distribution with "
        "xi = 0.25 and sigma = 0, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Generalized Pareto distribution with "
        "xi = 0.25 and sigma = -2, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Generalized Pareto distribution with "
        "xi = 0.25 and sigma = 2, "
        "P(X <= 2) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Generalized Pareto distribution with "
        "xi = 0.25 and sigma = 2, "
        "variance = -1."
    ) == ["invalid_configuration"]
    # Existence traps: finite mean needs xi < 1,
    # variance/sd xi < 1/2, skewness xi < 1/3 --
    # but the mode and median still exist.
    found = extract_generalized_pareto(
        "Generalized Pareto distribution with "
        "xi = 1 and sigma = 2, mean = 2, "
        "mode = 0, median = 2.")
    assert [f["kind"] for f in found] == [
        "invalid_configuration", None, None]
    assert "xi < 1" in found[0]["detail"]
    assert _kinds(
        "Generalized Pareto distribution with "
        "xi = 1.5 and sigma = 2, mean = 4."
    ) == ["invalid_configuration"]
    found = extract_generalized_pareto(
        "Generalized Pareto distribution with "
        "xi = 0.5 and sigma = 2, variance = 4.")
    assert [f["kind"] for f in found] == [
        "invalid_configuration"]
    assert "xi < 1/2" in found[0]["detail"]
    assert _kinds(
        "Generalized Pareto distribution with "
        "xi = 0.5 and sigma = 2, "
        "standard deviation = 2."
    ) == ["invalid_configuration"]
    found = extract_generalized_pareto(
        "Generalized Pareto distribution with "
        "xi = 0.34 and sigma = 2, skewness = 2.")
    assert [f["kind"] for f in found] == [
        "invalid_configuration"]
    assert "xi < 1/3" in found[0]["detail"]
    # Bare GeneralizedPareto(...), plain Pareto,
    # missing sigma and conditional not parsed.
    assert _kinds(
        "GeneralizedPareto(0.25, 2): mean = 2.") == []
    assert _kinds(
        "Pareto distribution with xi = 0.25 "
        "and sigma = 2, mean = 2.") == []
    assert _kinds(
        "Generalized Pareto distribution with "
        "xi = 0.25, mean = 2.") == []
    assert _kinds(
        "Generalized Pareto distribution with "
        "xi = 0.25 and sigma = 2 given "
        "that it rained, mean = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = generalized_pareto(traces)
    assert report["verdict"] == "errors_found"
    assert report["generalized_pareto_claims_checked"] == 10
    assert report["generalized_pareto_claims_correct"] == 9
    assert report["generalized_pareto_error_rate"] == 0.1
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert generalized_pareto(traces, tag="stats")[
        "total_traces"] == 1
    empty = generalized_pareto([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_generalized_pareto_claims"
    assert empty["generalized_pareto_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/generalized-pareto").json()
        assert "generalized_pareto_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Generalized Pareto distribution with "
        "xi = 0.25 and sigma = 2, "
        "P(X <= 2) = 59.04%.") == [None]
    assert _kinds(
        "Generalized Pareto distribution with "
        "xi = 0.25 and sigma = 2, "
        "mean is about 2.7.") == [None]
