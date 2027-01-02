"""Burr audit: s is scale, not a summary."""
from fastapi.testclient import TestClient

from app import __version__
from app.burr import burr, extract_burr
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Burr(c=2, k=2 shapes, s=2 scale):
# mode = 0.8944, median = 1.2872, mean = 1.5708,
# variance = 1.5326, sd = 1.2380, P(X <= 2) = 0.75,
# P(X > 2) = 0.25, f(2) = 0.25.
EVIDENCE = ("Burr distribution with c = 2, k = 2 "
            "and s = 2, so the mean is 2.0.")
WRONG = EVIDENCE
RIGHT = ("Burr distribution with c = 2, k = 2 "
         "and s = 2, P(X <= 2) = 0.75, "
         "P(X > 2) = 0.25, f(2) = 0.25, "
         "mean = 1.5708, variance = 1.5326, "
         "standard deviation = 1.2380, "
         "median = 1.2872, mode = 0.8944.")
REQUEST = "What is the Burr mean?"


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
    return [f["kind"] for f in extract_burr(text)]


def test_grounded_s_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_burr(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "s quoted as the mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Median/mode = s, variance = s^2.
    found = extract_burr(
        "Burr-distributed with shape c = 2, "
        "shape k = 2 and scale s = 2, "
        "median = 2.0, mode = 2.0, "
        "variance = 4.0, "
        "standard deviation = 1.0.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    assert "s^2 quoted as the variance" \
        in found[0]["detail"]
    assert "s quoted as the median" \
        in found[2]["detail"]
    assert "s quoted as the mode" \
        in found[3]["detail"]
    # Median quoted as mean.
    found = extract_burr(
        "Burr distribution with c = 2, k = 2 "
        "and scale = 2, mean = 1.2872.")
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "median quoted as the mean" \
        in found[0]["detail"]
    # Density as point probability, 0.5 at x = s,
    # mass below 0.
    found = extract_burr(
        "Burr distribution with c = 2, k = 2 "
        "and s = 2, P(X = 2) = 0.25, "
        "P(X <= 2) = 0.5, P(X <= -1) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_probability"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "0.5 quoted at x = s" in found[1]["detail"]


def test_moment_existence_and_variants():
    # c = 2, k = 0.4 <= 1/c = 0.5: no mean,
    # and no variance either.
    assert _kinds(
        "Burr distribution with c = 2, k = 0.4 "
        "and s = 1, mean is infinite, "
        "variance does not exist, "
        "median = 2.1580, mode = 0.7454."
    ) == [None, None, None, None]
    found = extract_burr(
        "Burr distribution with c = 2, k = 0.4 "
        "and s = 1, mean = 1.0.")
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "no finite mean" in found[0]["detail"]
    assert "s quoted as the mean" in found[0]["detail"]
    # c = 2, k = 0.75: mean exists (k > 0.5),
    # variance does not (k <= 2/c = 1).
    assert _kinds(
        "Burr distribution with shape c = 2, "
        "shape k = 0.75 and scale = 1, "
        "mean = 2.6221, variance is infinite, "
        "P(X <= 1) = 40.54%."
    ) == [None, None, None]
    # Claiming infinite when it exists is wrong.
    assert _kinds(
        "Burr distribution with c = 2, k = 2 "
        "and s = 2, mean is infinite."
    ) == ["wrong_mean"]
    assert _kinds(
        "Burr distribution with c = 0, k = 2 "
        "and s = 2, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Burr distribution with c = 2, k = -2 "
        "and s = 2, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Burr distribution with c = 2, k = 2 "
        "and s = 0, mean = 2."
    ) == ["invalid_configuration"]
    # Bare triple, missing k and conditional
    # sentences are not parsed.
    assert _kinds("Burr(2, 2, 2): mean = 2.") == []
    assert _kinds(
        "Burr distribution with c = 2 and s = 2, "
        "mean = 2.") == []
    assert _kinds(
        "Burr distribution with c = 2, k = 2 "
        "and s = 2 given that it rained, "
        "mean = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = burr(traces)
    assert report["verdict"] == "errors_found"
    assert report["burr_claims_checked"] == 9
    assert report["burr_claims_correct"] == 8
    assert report["burr_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert burr(traces, tag="stats")[
        "total_traces"] == 1
    empty = burr([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_burr_claims"
    assert empty["burr_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/burr").json()
        assert "burr_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_density_and_approx():
    found = extract_burr(
        "Burr distribution with c = 2, k = 2 "
        "and s = 2, density at 0 = 0.5176, "
        "f(2) = 0.75.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_density"]
    assert "CDF P(X <= x) quoted" in found[0]["detail"]
    assert "peak density quoted at x = 0" \
        in found[1]["detail"]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Burr distribution with c = 2, k = 2 "
        "and s = 2, median is about 1.34."
    ) == [None]
