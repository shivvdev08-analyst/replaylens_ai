"""Maxwell-Boltzmann audit: mean 2a*sqrt(2/pi)."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.maxwell_boltzmann import (
    extract_maxwell_boltzmann, maxwell_boltzmann)
from app.models import JudgeResult, Step, StepType, Trace

# Maxwell-Boltzmann(a=2): mode = 2*sqrt(2) = 2.8284,
# median = 1.5382a = 3.0763, mean = 2a*sqrt(2/pi)
# = 3.1915, variance = a^2(3pi-8)/pi = 1.8141,
# sd = 1.3469, P(X <= 2) = 0.1987,
# P(X > 2) = 0.8013, f(2) = 0.2420.
EVIDENCE = ("Maxwell-Boltzmann distribution with "
            "a = 2, so the mean is 2.")
WRONG = EVIDENCE
RIGHT = ("Maxwell-Boltzmann distribution with "
         "scale a = 2, P(X <= 2) = 0.1987, "
         "P(X > 2) = 0.8013, f(2) = 0.2420, "
         "mean = 3.1915, variance = 1.8141, "
         "standard deviation = 1.3469, "
         "median = 3.0763, mode = 2.8284.")
REQUEST = "What is the Maxwell-Boltzmann mean?"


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
            for f in extract_maxwell_boltzmann(text)]


def test_grounded_a_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_maxwell_boltzmann(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "2a*sqrt(2/pi)" in found[0]["detail"]
    assert "a quoted as the mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Variance = 3a^2 = E[X^2], sd = a, median = a,
    # mode = a (the Rayleigh mode), mean = rms.
    found = extract_maxwell_boltzmann(
        "Maxwell-Boltzmann distribution with a = 2, "
        "mean = 3.4641, variance = 12, "
        "standard deviation = 2.0, median = 2.0, "
        "mode = 2.0.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation", "wrong_median",
        "wrong_mode"]
    assert "rms speed" in found[0]["detail"]
    assert "3a^2 quoted" in found[1]["detail"]
    # Density as point probability, a as median
    # (P(X <= a) = 0.5), mass below zero.
    found = extract_maxwell_boltzmann(
        "Maxwell-Boltzmann distribution with a = 2, "
        "P(X = 2) = 0.2420, P(X <= 2) = 0.5, "
        "P(X <= -1) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_probability"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "a is not the median" in found[1]["detail"]
    assert "support starts at 0" in found[2]["detail"]


def test_variants_and_invalid():
    assert _kinds(
        "Maxwellian distribution with a = 2, "
        "median = 3.0763, P(X <= 2) = 19.87%, "
        "variance = 1.8141."
    ) == [None, None, None]
    assert _kinds(
        "Maxwell Boltzmann distribution, scale = 2, "
        "mode = 2.8284.") == [None]
    assert _kinds(
        "Maxwell-Boltzmann-distributed with a = 2, "
        "median = 3.0763.") == [None]
    assert _kinds(
        "Maxwell-Boltzmann distribution with a = 0, "
        "median = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Maxwell-Boltzmann distribution with a = -2, "
        "median = 3."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Maxwell-Boltzmann distribution with a = 2, "
        "variance = -1.8141."
    ) == ["invalid_configuration"]
    # Bare pair not parsed, no name, conditional.
    assert _kinds("Maxwell(2): mean = 2.") == []
    assert _kinds("With a = 2, mean = 2.") == []
    assert _kinds(
        "Maxwell-Boltzmann distribution with a = 2 "
        "given that it rained, mean = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = maxwell_boltzmann(traces)
    assert report["verdict"] == "errors_found"
    assert report["maxwell_boltzmann_claims_checked"] == 9
    assert report["maxwell_boltzmann_claims_correct"] == 8
    assert report["maxwell_boltzmann_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert maxwell_boltzmann(traces, tag="stats")[
        "total_traces"] == 1
    empty = maxwell_boltzmann([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_maxwell_boltzmann_claims"
    assert empty["maxwell_boltzmann_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get(
            "/metrics/maxwell-boltzmann").json()
        assert "maxwell_boltzmann_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_density_and_approx():
    # Density at 0 is 0 (x^2 factor), not the peak;
    # f(a) is not the CDF value.
    found = extract_maxwell_boltzmann(
        "Maxwell-Boltzmann distribution with a = 2, "
        "density at 0 = 0.2935, f(2) = 0.1987.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_density"]
    assert "CDF P(X <= x) quoted" in found[0]["detail"]
    assert "peak density quoted at x = 0" \
        in found[1]["detail"]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Maxwell-Boltzmann distribution with a = 2, "
        "mean is about 3.3.") == [None]
