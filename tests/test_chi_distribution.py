"""Chi audit: mean sqrt(2)Gamma((k+1)/2)/Gamma(k/2)."""
from fastapi.testclient import TestClient

from app import __version__
from app.chi_distribution import (
    chi_distribution, extract_chi_distribution)
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Chi(k=4): mode = sqrt(3) = 1.7321, median =
# 1.8321, mean = 1.8800, variance = 4 - mean^2
# = 0.4657, sd = 0.6824, P(X <= 2) = 0.5940,
# P(X > 2) = 0.4060, f(2) = 0.5413.
EVIDENCE = ("Chi distribution with k = 4, "
            "so the mean is 2.0.")
WRONG = EVIDENCE
RIGHT = ("Chi distribution with degrees of "
         "freedom k = 4, P(X <= 2) = 0.5940, "
         "P(X > 2) = 0.4060, f(2) = 0.5413, "
         "mean = 1.8800, variance = 0.4657, "
         "standard deviation = 0.6824, "
         "median = 1.8321, mode = 1.7321.")
REQUEST = "What is the chi mean?"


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
            for f in extract_chi_distribution(text)]


def test_grounded_sqrt_k_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_chi_distribution(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "Gamma((k+1)/2)" in found[0]["detail"]
    assert "sqrt(k) quoted as the mean" \
        in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Mean = k (chi-square mean), variance = 2k
    # (chi-square variance), sd = 1, median/mode
    # = sqrt(k).
    found = extract_chi_distribution(
        "Chi distribution with k = 4, "
        "mean = 4, variance = 8, "
        "standard deviation = 1.0, median = 2.0, "
        "mode = 2.0.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation", "wrong_median",
        "wrong_mode"]
    assert "chi-square mean" in found[0]["detail"]
    assert "2k quoted" in found[1]["detail"]
    # Density as point probability, sqrt(k) as
    # median (P(X <= sqrt(k)) = 0.5), mass below 0.
    found = extract_chi_distribution(
        "Chi distribution with k = 4, "
        "P(X = 2) = 0.5413, P(X <= 2) = 0.5, "
        "P(X <= -1) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_probability"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "not the median" in found[1]["detail"]
    assert "support starts at 0" in found[2]["detail"]


def test_variants_and_invalid():
    assert _kinds(
        "Chi-distributed with 4 degrees of freedom, "
        "median = 1.8321, P(X <= 2) = 59.40%, "
        "variance = 0.4657."
    ) == [None, None, None]
    assert _kinds(
        "Chi distribution, df = 4, mode = 1.7321."
    ) == [None]
    # k = 2 is Rayleigh sigma 1; k = 1 half-normal.
    assert _kinds(
        "Chi distribution with k = 2, mean = 1.2533, "
        "mode = 1.") == [None, None]
    assert _kinds(
        "Chi distribution with k = 1, mean = 0.7979, "
        "mode = 0.") == [None, None]
    assert _kinds(
        "Chi distribution with k = 0, median = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Chi distribution with k = -4, median = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Chi distribution with k = 4, "
        "variance = -0.4657."
    ) == ["invalid_configuration"]
    # Chi-square is X^2, not parsed here; bare pair,
    # no name, noncentral, conditional not parsed.
    assert _kinds(
        "Chi-square distribution with k = 4, "
        "mean = 4.") == []
    assert _kinds("Chi(4): mean = 2.") == []
    assert _kinds("With k = 4, mean = 2.") == []
    assert _kinds(
        "Noncentral chi distribution with k = 4, "
        "mean = 2.") == []
    assert _kinds(
        "Chi distribution with k = 4 "
        "given that it rained, mean = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = chi_distribution(traces)
    assert report["verdict"] == "errors_found"
    assert report["chi_claims_checked"] == 9
    assert report["chi_claims_correct"] == 8
    assert report["chi_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert chi_distribution(traces, tag="stats")[
        "total_traces"] == 1
    empty = chi_distribution([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_chi_claims"
    assert empty["chi_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/chi-distribution").json()
        assert "chi_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_density_and_approx():
    # Density at 0 is 0 for k > 1, not the peak;
    # f(2) is not the CDF value.
    found = extract_chi_distribution(
        "Chi distribution with k = 4, "
        "density at 0 = 0.5797, f(2) = 0.5940.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_density"]
    assert "CDF P(X <= x) quoted" in found[0]["detail"]
    assert "peak density quoted at x = 0" \
        in found[1]["detail"]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Chi distribution with k = 4, "
        "mean is about 1.95.") == [None]
