"""Triangular audit: mean (a+b+c)/3."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace
from app.triangular import extract_triangular, triangular

# a=0,b=10,c=2: mean=4, var=4.6667, sd=2.1602,
# median=3.6754, mode=2, P(X<=2)=0.2,
# P(X<=5)=0.6875, f(2)=0.2, f(5)=0.125.
EVIDENCE = ("Triangular distribution with a = 0, "
            "b = 10, c = 2, so the mean is 5.")
WRONG = EVIDENCE
RIGHT = ("Triangular distribution with a = 0, "
         "b = 10, c = 2, P(X <= 0) = 0, "
         "P(X <= 2) = 0.2, P(X <= 5) = 0.6875, "
         "P(X > 5) = 0.3125, f(2) = 0.2, "
         "f(5) = 0.125, mean = 4, "
         "variance = 4.6667, "
         "standard deviation = 2.1602, "
         "median = 3.6754, mode = 2.")
REQUEST = "What is the triangular mean?"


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
    return [f["kind"] for f in extract_triangular(text)]


def test_grounded_midpoint_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_triangular(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "(a+b+c)/3" in found[0]["detail"]
    assert "midpoint" in found[0]["detail"]


def test_correct_all_eleven_and_traps():
    assert _kinds(RIGHT) == [None] * 11
    # Midpoint median/mode, uniform density/variance.
    found = extract_triangular(
        "Triangular distribution with a = 0, b = 10, "
        "c = 2, median = 5, mode = 5, f(2) = 0.1, "
        "variance = 8.3333.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_variance",
        "wrong_median", "wrong_mode"]
    assert "uniform density" in found[0]["detail"]
    assert "uniform variance" in found[1]["detail"]
    # Density as point probability, mass outside,
    # uniform CDF.
    found = extract_triangular(
        "Triangular distribution with a = 0, b = 10, "
        "c = 2, P(X = 2) = 0.2, P(X <= -1) = 0.1, "
        "P(X <= 5) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 3
    assert "density f(x) quoted" in found[0]["detail"]
    assert "uniform CDF" in found[2]["detail"]
    # Symmetric: midpoint really is mean/median/mode.
    assert _kinds(
        "Triangular distribution with a = 0, b = 10, "
        "c = 5, mean = 5, median = 5, mode = 5, "
        "P(X <= 5) = 0.5, f(5) = 0.2."
    ) == [None] * 5
    # Right-triangular c = a: mean = b/3-ish.
    assert _kinds(
        "Triangular distribution with a = 0, b = 9, "
        "c = 0, mean = 3, mode = 0, "
        "P(X <= 9) = 1."
    ) == [None] * 3


def test_variants_and_invalid():
    assert _kinds(
        "Triangular-distributed with minimum = 0, "
        "maximum = 10, peak = 2, mean = 4, "
        "P(X <= 5) = 68.75%."
    ) == [None, None]
    assert _kinds(
        "Triangular distribution Triangular(0, 10, 2), "
        "median = 3.6754."
    ) == [None]
    assert _kinds(
        "Triangular distribution with a = 10, b = 0, "
        "c = 2, mean = 4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Triangular distribution with a = 0, b = 10, "
        "c = 12, mean = 4."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Triangular distribution with a = 0, b = 10, "
        "c = 2, variance = -4.6667."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Triangular distribution with a = 0, b = 10, "
        "c = 2, median = 11."
    ) == ["invalid_configuration"]
    # Missing c, conditional, no name.
    assert _kinds(
        "Triangular distribution with a = 0, b = 10, "
        "mean = 5.") == []
    assert _kinds(
        "Triangular distribution with a = 0, b = 10, "
        "c = 2 given that it rained, mean = 5.") == []
    assert _kinds("a = 0, b = 10, c = 2, mean = 5.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = triangular(traces)
    assert report["verdict"] == "errors_found"
    assert report["triangular_claims_checked"] == 12
    assert report["triangular_claims_correct"] == 11
    assert report["triangular_error_rate"] == 0.083
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert triangular(traces, tag="stats")[
        "total_traces"] == 1
    empty = triangular([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_triangular_claims"
    assert empty["triangular_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/triangular").json()
        assert "triangular_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_approx():
    assert _kinds(
        "Triangular distribution with a = 0, b = 10, "
        "c = 2, mean is about 4.1.") == [None]
