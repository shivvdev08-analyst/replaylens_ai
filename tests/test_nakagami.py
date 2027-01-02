"""Nakagami audit: omega is E[X^2]."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.nakagami import extract_nakagami, nakagami

# Nakagami(m=2, omega=9): mode = sqrt(9*3/4) =
# 2.5981, median = 2.7482, mean = Gamma(2.5)/
# Gamma(2) * sqrt(9/2) = 2.8200, variance =
# 9 - mean^2 = 1.0478, sd = 1.0236,
# P(X <= 3) = 0.5940, P(X > 3) = 0.4060,
# f(3) = 0.3609.
EVIDENCE = ("Nakagami distribution with m = 2 and "
            "omega = 9, so the mean is 3.0.")
WRONG = EVIDENCE
RIGHT = ("Nakagami distribution with shape m = 2 "
         "and omega = 9, P(X <= 3) = 0.5940, "
         "P(X > 3) = 0.4060, f(3) = 0.3609, "
         "mean = 2.8200, variance = 1.0478, "
         "standard deviation = 1.0236, "
         "median = 2.7482, mode = 2.5981.")
REQUEST = "What is the nakagami mean?"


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
            for f in extract_nakagami(text)]


def test_grounded_sqrt_omega_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_nakagami(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "Gamma(m+1/2)/Gamma(m)" in found[0]["detail"]
    assert "sqrt(omega) quoted as the mean" \
        in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Mean = omega (E[X^2]), variance = omega,
    # sd = sqrt(omega), median/mode = sqrt(omega).
    found = extract_nakagami(
        "Nakagami distribution with m = 2 and "
        "omega = 9, mean = 9, variance = 9, "
        "standard deviation = 3.0, median = 3.0, "
        "mode = 3.0.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation", "wrong_median",
        "wrong_mode"]
    assert "omega quoted as the mean" in found[0]["detail"]
    assert "omega quoted as the variance" \
        in found[1]["detail"]
    # Density as point probability, sqrt(omega) as
    # median (P(X <= sqrt(omega)) = 0.5), mass
    # below 0.
    found = extract_nakagami(
        "Nakagami distribution with m = 2 and "
        "omega = 9, P(X = 3) = 0.3609, "
        "P(X <= 3) = 0.5, P(X <= -1) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_probability"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "not the median" in found[1]["detail"]
    assert "support starts at 0" in found[2]["detail"]


def test_variants_and_invalid():
    assert _kinds(
        "Nakagami-distributed with shape m = 2 and "
        "Ω = 9, median = 2.7482, P(X <= 3) = 59.40%, "
        "variance = 1.0478."
    ) == [None, None, None]
    # m = 1 is Rayleigh sigma 1 (omega = 2);
    # m = 1/2, omega = 1 is half-normal.
    assert _kinds(
        "Nakagami distribution with m = 1 and "
        "omega = 2, mean = 1.2533, mode = 1."
    ) == [None, None]
    assert _kinds(
        "Nakagami distribution with m = 0.5 and "
        "omega = 1, mean = 0.7979, mode = 0."
    ) == [None, None]
    assert _kinds(
        "Nakagami distribution with m = 0 and "
        "omega = 9, median = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Nakagami distribution with m = 2 and "
        "omega = -9, median = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Nakagami distribution with m = 2 and "
        "omega = 9, variance = -1.0478."
    ) == ["invalid_configuration"]
    # Bare pair, missing omega, no name and
    # conditional sentences are not parsed.
    assert _kinds("Nakagami(2, 9): mean = 3.") == []
    assert _kinds(
        "Nakagami distribution with m = 2, "
        "mean = 3.") == []
    assert _kinds(
        "With m = 2 and omega = 9, mean = 3.") == []
    assert _kinds(
        "Nakagami distribution with m = 2 and "
        "omega = 9 given that it rained, "
        "mean = 3.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = nakagami(traces)
    assert report["verdict"] == "errors_found"
    assert report["nakagami_claims_checked"] == 9
    assert report["nakagami_claims_correct"] == 8
    assert report["nakagami_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert nakagami(traces, tag="stats")[
        "total_traces"] == 1
    empty = nakagami([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_nakagami_claims"
    assert empty["nakagami_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/nakagami").json()
        assert "nakagami_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_density_and_approx():
    # Density at 0 is 0 for m > 1/2, not the peak;
    # f(3) is not the CDF value.
    found = extract_nakagami(
        "Nakagami distribution with m = 2 and "
        "omega = 9, density at 0 = 0.3865, "
        "f(3) = 0.5940.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_density"]
    assert "CDF P(X <= x) quoted" in found[0]["detail"]
    assert "peak density quoted at x = 0" \
        in found[1]["detail"]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Nakagami distribution with m = 2 and "
        "omega = 9, mean is about 2.95.") == [None]
