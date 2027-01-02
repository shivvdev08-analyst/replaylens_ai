"""Arcsine audit: U-shaped, not uniform."""
from fastapi.testclient import TestClient

from app import __version__
from app.arcsine import arcsine, extract_arcsine
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Arcsine(a=0, b=1): mean = median = 0.5,
# variance = 1/8 = 0.125 (uniform: 1/12 =
# 0.0833), sd = 0.3536, P(X <= 0.25) = 1/3
# = 0.3333 (uniform: 0.25), f(0.5) = 0.6366,
# modes at both endpoints 0 and 1.
EVIDENCE = ("Arcsine distribution with a = 0 "
            "and b = 1, so the variance is 0.0833.")
WRONG = EVIDENCE
RIGHT = ("Arcsine distribution with a = 0 "
         "and b = 1, P(X <= 0.25) = 0.3333, "
         "P(X > 0.25) = 0.6667, f(0.5) = 0.6366, "
         "mean = 0.5, variance = 0.125, "
         "standard deviation = 0.3536, "
         "median = 0.5, mode = 0.")
REQUEST = "What is the arcsine variance?"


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
    return [f["kind"] for f in extract_arcsine(text)]


def test_grounded_uniform_variance_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_arcsine(WRONG)
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "(b-a)^2/12 quoted as the variance" \
        in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Uniform CDF, uniform sd, midpoint mode.
    found = extract_arcsine(
        "Arcsine-distributed with a = 0 and b = 1, "
        "P(X <= 0.25) = 0.25, "
        "standard deviation = 0.2887, mode = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability",
        "wrong_standard_deviation", "wrong_mode"]
    assert "uniform CDF" in found[0]["detail"]
    assert "uniform sd" in found[1]["detail"]
    assert "midpoint quoted as the mode" \
        in found[2]["detail"]
    # Density as point probability, mass
    # above the support.
    found = extract_arcsine(
        "Arcsine distribution with a = 0 and b = 1, "
        "P(X = 0.5) = 0.6366, P(X <= 2) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability"]
    assert "density f(x) quoted as P(X = x)" \
        in found[0]["detail"]


def test_general_interval_and_bounded_moments():
    # a=2, b=6: mean/median 4, variance 2,
    # sd 1.4142, P(X <= 3) = 1/3, f(4) = 0.1592,
    # modes at 2 and 6.
    assert _kinds(
        "Arcsine distribution with a = 2 and b = 6, "
        "mean = 4, median = 4, variance = 2, "
        "standard deviation = 1.4142, "
        "P(X <= 3) = 0.3333, f(4) = 0.1592, mode = 6."
    ) == [None] * 7
    # Bounded support: infinite moments are
    # always wrong, unlike heavy-tailed audits.
    assert _kinds(
        "Arcsine distribution with a = 0 and b = 1, "
        "mean is infinite, variance does not exist."
    ) == ["wrong_mean", "wrong_variance"]
    # Impossible summaries / configurations.
    assert _kinds(
        "Arcsine distribution with a = 0 and b = 1, "
        "mean = 1.4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Arcsine distribution with a = 0 and b = 1, "
        "variance = 0.3."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Arcsine distribution with a = 1 and b = 1, "
        "mean = 1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Arcsine distribution with a = 2 and b = 1, "
        "mean = 1.5."
    ) == ["invalid_configuration"]
    # Bare pair, missing b and conditional
    # sentences are not parsed.
    assert _kinds("Arcsine(0, 1): variance = 0.0833.") == []
    assert _kinds(
        "Arcsine distribution with a = 0, "
        "variance = 0.0833.") == []
    assert _kinds(
        "Arcsine distribution with a = 0 and b = 1 "
        "given that it rained, variance = 0.0833.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = arcsine(traces)
    assert report["verdict"] == "errors_found"
    assert report["arcsine_claims_checked"] == 9
    assert report["arcsine_claims_correct"] == 8
    assert report["arcsine_error_rate"] == 0.111
    assert report["by_kind"]["wrong_variance"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert arcsine(traces, tag="stats")[
        "total_traces"] == 1
    empty = arcsine([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_arcsine_claims"
    assert empty["arcsine_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/arcsine").json()
        assert "arcsine_claims_checked" in body
        assert "wrong_variance" in body["by_kind"]


def test_density_and_approx():
    found = extract_arcsine(
        "Arcsine distribution with a = 0 and b = 1, "
        "density at 0.5 = 1.0, f(0.5) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_density"]
    assert "CDF P(X <= x) quoted" in found[0]["detail"]
    assert "1/(b-a) quoted as the density" \
        in found[1]["detail"]
    # Density unbounded at both endpoints.
    found = extract_arcsine(
        "Arcsine distribution with a = 0 and b = 1, "
        "f(0) = 1.5, f(1) = 2.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_density"]
    assert "unbounded" in found[0]["detail"]
    # Density outside the support is 0.
    assert _kinds(
        "Arcsine distribution with a = 0 and b = 1, "
        "f(2) = 0."
    ) == [None]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Arcsine distribution with a = 0 and b = 1, "
        "variance is about 0.13."
    ) == [None]
