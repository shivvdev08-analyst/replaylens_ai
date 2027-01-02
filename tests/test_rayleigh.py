"""Rayleigh audit: mean is sigma*sqrt(pi/2)."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.rayleigh import extract_rayleigh, rayleigh

# Rayleigh(sigma=2): mode = 2,
# median = 2*sqrt(2 ln 2) = 2.3548,
# mean = 2*sqrt(pi/2) = 2.5066,
# variance = ((4-pi)/2)*4 = 1.7168, sd = 1.3103,
# P(X <= 2) = 1 - exp(-1/2) = 0.3935,
# P(X > 2) = 0.6065, f(2) = exp(-1/2)/2 = 0.3033.
EVIDENCE = ("Rayleigh distribution with scale "
            "sigma = 2, so the mean is 2.")
WRONG = EVIDENCE
RIGHT = ("Rayleigh distribution with scale sigma = 2, "
         "P(X <= 2) = 0.3935, P(X > 2) = 0.6065, "
         "f(2) = 0.3033, mean = 2.5066, "
         "variance = 1.7168, "
         "standard deviation = 1.3103, "
         "median = 2.3548, mode = 2.")
REQUEST = "What is the Rayleigh mean?"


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
    return [f["kind"] for f in extract_rayleigh(text)]


def test_grounded_mode_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_rayleigh(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "sigma*sqrt(pi/2)" in found[0]["detail"]
    assert "sigma is the mode" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Variance = sigma^2, sd = sigma, median = sigma,
    # mode = 0 (support start, density there is 0).
    found = extract_rayleigh(
        "Rayleigh distribution with scale sigma = 2, "
        "variance = 4, standard deviation = 2.0, "
        "median = 2.0, mode = 0.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    assert "sigma^2 quoted" in found[0]["detail"]
    # Density as point probability, sigma as median
    # (P(X <= sigma) = 0.5), mass below zero.
    found = extract_rayleigh(
        "Rayleigh distribution with scale sigma = 2, "
        "P(X = 2) = 0.3033, P(X <= 2) = 0.5, "
        "P(X <= -1) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_probability"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "sigma is the mode, not the median" \
        in found[1]["detail"]
    assert "support starts at 0" in found[2]["detail"]


def test_variants_and_invalid():
    assert _kinds(
        "Rayleigh-distributed with sigma = 2, "
        "median = 2.3548, P(X <= 2) = 39.35%, "
        "variance = 1.7168."
    ) == [None, None, None]
    assert _kinds(
        "Rayleigh distribution, scale = 2, "
        "mode = 2.") == [None]
    assert _kinds(
        "Rayleigh distribution with σ = 2, "
        "median = 2.3548.") == [None]
    assert _kinds(
        "Rayleigh distribution with scale sigma = 0, "
        "median = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Rayleigh distribution with scale sigma = -2, "
        "median = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Rayleigh distribution with scale sigma = 2, "
        "variance = -1.7168."
    ) == ["invalid_configuration"]
    # Bare pair not parsed, no name, conditional.
    assert _kinds("Rayleigh(2): mean = 2.") == []
    assert _kinds("With sigma = 2, mean = 2.") == []
    assert _kinds(
        "Rayleigh distribution with sigma = 2 "
        "given that it rained, mean = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = rayleigh(traces)
    assert report["verdict"] == "errors_found"
    assert report["rayleigh_claims_checked"] == 9
    assert report["rayleigh_claims_correct"] == 8
    assert report["rayleigh_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert rayleigh(traces, tag="stats")[
        "total_traces"] == 1
    empty = rayleigh([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_rayleigh_claims"
    assert empty["rayleigh_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/rayleigh").json()
        assert "rayleigh_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_density_and_approx():
    # f(sigma) = exp(-1/2)/sigma, not 1/sigma = 0.5;
    # density at 0 is 0, not the peak.
    found = extract_rayleigh(
        "Rayleigh distribution with scale sigma = 2, "
        "f(2) = 0.5, density at 0 = 0.3033.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_density"]
    assert "1 / sigma quoted" in found[0]["detail"]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Rayleigh distribution with scale sigma = 2, "
        "mean is about 2.6.") == [None]
