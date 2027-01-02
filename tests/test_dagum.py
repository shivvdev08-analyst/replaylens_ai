"""Dagum audit: b is scale, not a summary."""
from fastapi.testclient import TestClient

from app import __version__
from app.dagum import dagum, extract_dagum
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Dagum(p=2, a=3 shapes, b=2 scale):
# mode = 2.1544, median = 2.6830, mean = 3.2245,
# variance = 5.7251, sd = 2.3927, P(X <= 2) = 0.25,
# P(X > 2) = 0.75, f(2) = 0.375.
EVIDENCE = ("Dagum distribution with p = 2, a = 3 "
            "and b = 2, so the mean is 2.0.")
WRONG = EVIDENCE
RIGHT = ("Dagum distribution with p = 2, a = 3 "
         "and b = 2, P(X <= 2) = 0.25, "
         "P(X > 2) = 0.75, f(2) = 0.375, "
         "mean = 3.2245, variance = 5.7251, "
         "standard deviation = 2.3927, "
         "median = 2.6830, mode = 2.1544.")
REQUEST = "What is the Dagum mean?"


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
    return [f["kind"] for f in extract_dagum(text)]


def test_grounded_b_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_dagum(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "b quoted as the mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Median/mode = b, variance = b^2.
    found = extract_dagum(
        "Dagum-distributed with shape p = 2, "
        "shape a = 3 and scale b = 2, "
        "median = 2.0, mode = 2.0, "
        "variance = 4.0, "
        "standard deviation = 1.0.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    assert "b^2 quoted as the variance" \
        in found[0]["detail"]
    assert "b quoted as the median" \
        in found[2]["detail"]
    assert "b quoted as the mode" \
        in found[3]["detail"]
    # Median quoted as mean.
    found = extract_dagum(
        "Dagum distribution with p = 2, a = 3 "
        "and scale = 2, mean = 2.6830.")
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "median quoted as the mean" \
        in found[0]["detail"]
    # Density as point probability, 0.5 at x = b,
    # mass below 0.
    found = extract_dagum(
        "Dagum distribution with p = 2, a = 3 "
        "and b = 2, P(X = 2) = 0.375, "
        "P(X <= 2) = 0.5, P(X <= -1) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_probability"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "0.5 quoted at x = b" in found[1]["detail"]


def test_moment_existence_and_variants():
    # a = 0.8 <= 1: no mean, and no variance
    # either, whatever p is.
    assert _kinds(
        "Dagum distribution with p = 2, a = 0.8 "
        "and b = 1, mean is infinite, "
        "variance does not exist, "
        "median = 3.0093, mode = 0.2533."
    ) == [None, None, None, None]
    found = extract_dagum(
        "Dagum distribution with p = 2, a = 0.8 "
        "and b = 1, mean = 1.0.")
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "no finite mean" in found[0]["detail"]
    assert "b quoted as the mean" in found[0]["detail"]
    # a = 1.5: mean exists (a > 1), variance
    # does not (a <= 2).
    assert _kinds(
        "Dagum distribution with p = 2, a = 1.5 "
        "and b = 1, mean = 4.0307, "
        "variance is infinite, "
        "median = 1.7996."
    ) == [None, None, None]
    # Claiming infinite when it exists is wrong.
    assert _kinds(
        "Dagum distribution with p = 2, a = 3 "
        "and b = 2, mean is infinite."
    ) == ["wrong_mean"]
    assert _kinds(
        "Dagum distribution with p = 0, a = 3 "
        "and b = 2, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Dagum distribution with p = 2, a = -3 "
        "and b = 2, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Dagum distribution with p = 2, a = 3 "
        "and b = 0, mean = 2."
    ) == ["invalid_configuration"]
    # Bare triple, missing a and conditional
    # sentences are not parsed.
    assert _kinds("Dagum(2, 3, 2): mean = 2.") == []
    assert _kinds(
        "Dagum distribution with p = 2 and b = 2, "
        "mean = 2.") == []
    assert _kinds(
        "Dagum distribution with p = 2, a = 3 "
        "and b = 2 given that it rained, "
        "mean = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = dagum(traces)
    assert report["verdict"] == "errors_found"
    assert report["dagum_claims_checked"] == 9
    assert report["dagum_claims_correct"] == 8
    assert report["dagum_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert dagum(traces, tag="stats")[
        "total_traces"] == 1
    empty = dagum([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_dagum_claims"
    assert empty["dagum_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/dagum").json()
        assert "dagum_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_density_and_approx():
    found = extract_dagum(
        "Dagum distribution with p = 2, a = 3 "
        "and b = 2, density at 0 = 0.3820, "
        "f(2) = 0.25.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_density"]
    assert "CDF P(X <= x) quoted" in found[0]["detail"]
    assert "peak density quoted at x = 0" \
        in found[1]["detail"]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Dagum distribution with p = 2, a = 3 "
        "and b = 2, median is about 2.81."
    ) == [None]
