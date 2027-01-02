"""PERT audit: /6 variance is approximate."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.pert import extract_pert, pert

# PERT(a=2, m=5, b=14): alpha=2, beta=4 scaled
# Beta; mean = 6 (triangular: 7), mode = 5,
# median = 5.7657, exact variance = 4.5714
# (classic ((b-a)/6)^2 = 4), sd = 2.1381
# (approx: 2), P(X <= 6) = 0.5391 (uniform:
# 1/3), f(5) = 0.1758.
EVIDENCE = ("PERT distribution with a = 2, "
            "m = 5 and b = 14, so the variance is 4.")
WRONG = EVIDENCE
RIGHT = ("PERT distribution with a = 2, m = 5 "
         "and b = 14, P(X <= 6) = 0.5391, "
         "P(X > 6) = 0.4609, f(5) = 0.1758, "
         "mean = 6, variance = 4.5714, "
         "standard deviation = 2.1381, "
         "median = 5.7657, mode = 5.")
REQUEST = "What is the PERT variance?"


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
    return [f["kind"] for f in extract_pert(text)]


def test_grounded_approx_variance_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_pert(WRONG)
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "((b-a)/6)^2 quoted as the variance" \
        in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Triangular mean, approximate sd, mode as
    # median.
    found = extract_pert(
        "PERT-distributed with a = 2, m = 5 and "
        "b = 14, mean = 7, "
        "standard deviation = 2.0, median = 5.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_standard_deviation",
        "wrong_median"]
    details = " ".join(f["detail"] for f in found)
    assert "(a+m+b)/3 quoted as the mean" in details
    assert "(b-a)/6 quoted as the sd" in details
    assert "most likely estimate m quoted" in details
    # Density as point probability, uniform CDF.
    found = extract_pert(
        "PERT distribution with a = 2, m = 5 and "
        "b = 14, P(X = 5) = 0.1758, "
        "P(X <= 6) = 0.3333.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability"]
    assert "density f(x) quoted as P(X = x)" \
        in found[0]["detail"]
    assert "uniform CDF" in found[1]["detail"]


def test_symmetric_and_bounded_moments():
    # a=0, m=5, b=10: alpha=beta=3, mean =
    # median = mode = 5, variance = 3.5714
    # (approx: 2.7778), sd = 1.8898,
    # P(X <= 5) = 0.5, f(5) = 0.1875.
    assert _kinds(
        "PERT distribution with a = 0, m = 5 and "
        "b = 10, mean = 5, median = 5, mode = 5, "
        "variance = 3.5714, "
        "standard deviation = 1.8898, "
        "P(X <= 5) = 0.5, f(5) = 0.1875."
    ) == [None] * 7
    # Bounded support: infinite moments are
    # always wrong, unlike heavy-tailed audits.
    assert _kinds(
        "PERT distribution with a = 2, m = 5 and "
        "b = 14, mean is infinite, "
        "variance does not exist."
    ) == ["wrong_mean", "wrong_variance"]
    # Impossible summaries / configurations.
    assert _kinds(
        "PERT distribution with a = 2, m = 5 and "
        "b = 14, mean = 15."
    ) == ["invalid_configuration"]
    assert _kinds(
        "PERT distribution with a = 2, m = 5 and "
        "b = 14, variance = 40."
    ) == ["invalid_configuration"]
    assert _kinds(
        "PERT distribution with a = 14, m = 5 and "
        "b = 2, mean = 6."
    ) == ["invalid_configuration"]
    assert _kinds(
        "PERT distribution with a = 2, m = 20 and "
        "b = 14, mean = 6."
    ) == ["invalid_configuration"]
    # Bare triple, missing m and conditional
    # sentences are not parsed.
    assert _kinds("PERT(2, 5, 14): variance = 4.") == []
    assert _kinds(
        "PERT distribution with a = 2 and b = 14, "
        "variance = 4.") == []
    assert _kinds(
        "PERT distribution with a = 2, m = 5 and "
        "b = 14 given that it rained, "
        "variance = 4.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = pert(traces)
    assert report["verdict"] == "errors_found"
    assert report["pert_claims_checked"] == 9
    assert report["pert_claims_correct"] == 8
    assert report["pert_error_rate"] == 0.111
    assert report["by_kind"]["wrong_variance"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert pert(traces, tag="stats")[
        "total_traces"] == 1
    empty = pert([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_pert_claims"
    assert empty["pert_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/pert").json()
        assert "pert_claims_checked" in body
        assert "wrong_variance" in body["by_kind"]


def test_density_and_approx():
    found = extract_pert(
        "PERT distribution with a = 2, m = 5 and "
        "b = 14, density at 6 = 0.5391, "
        "f(5) = 0.0833.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_density"]
    assert "1/(b-a) quoted as the density" \
        in found[0]["detail"]
    assert "CDF P(X <= x) quoted" in found[1]["detail"]
    # Density outside the support is 0.
    assert _kinds(
        "PERT distribution with a = 2, m = 5 and "
        "b = 14, f(20) = 0."
    ) == [None]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "PERT distribution with a = 2, m = 5 and "
        "b = 14, variance is about 4.4."
    ) == [None]
