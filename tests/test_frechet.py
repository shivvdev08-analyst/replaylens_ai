"""Frechet audit: moments need large alpha."""
from fastapi.testclient import TestClient

from app import __version__
from app.frechet import extract_frechet, frechet
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Frechet(alpha=3, s=2): mode = 1.8171,
# median = 2.2599, mean = 2.7082, variance =
# 3.3812, sd = 1.8388, P(X <= 2) = 0.3679,
# P(X > 2) = 0.6321, f(2) = 0.5518.
EVIDENCE = ("Frechet distribution with alpha = 3 "
            "and s = 2, so the mean is 2.0.")
WRONG = EVIDENCE
RIGHT = ("Frechet distribution with alpha = 3 "
         "and s = 2, P(X <= 2) = 0.3679, "
         "P(X > 2) = 0.6321, f(2) = 0.5518, "
         "mean = 2.7082, variance = 3.3812, "
         "standard deviation = 1.8388, "
         "median = 2.2599, mode = 1.8171.")
REQUEST = "What is the Frechet mean?"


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
    return [f["kind"] for f in extract_frechet(text)]


def test_grounded_s_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_frechet(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "s quoted as the mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Median/mode = s, variance = s^2.
    found = extract_frechet(
        "Fréchet-distributed with shape alpha = 3 "
        "and scale s = 2, median = 2.0, "
        "mode = 2.0, variance = 4, "
        "standard deviation = 1.2.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    assert "s^2 quoted as the variance" \
        in found[0]["detail"]
    assert "s quoted as the median" \
        in found[2]["detail"]
    # Density as point probability, P(X <= s) = 0.5,
    # mass below 0.
    found = extract_frechet(
        "Frechet distribution with alpha = 3 "
        "and s = 2, P(X = 2) = 0.5518, "
        "P(X <= 2) = 0.5, P(X <= -1) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_probability"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "not the median" in found[1]["detail"]
    assert "maximum" in found[2]["detail"]


def test_moment_existence_and_variants():
    # alpha <= 1: no mean; alpha <= 2: no variance.
    assert _kinds(
        "Frechet distribution with alpha = 0.8 "
        "and s = 1, mean is infinite, "
        "variance does not exist, "
        "median = 1.5811, mode = 0.3629."
    ) == [None, None, None, None]
    found = extract_frechet(
        "Frechet distribution with alpha = 0.8 "
        "and s = 1, mean = 1.0.")
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "no finite mean" in found[0]["detail"]
    # alpha = 1.5: mean exists, variance does not.
    assert _kinds(
        "Frechet distribution with shape = 1.5 "
        "and scale = 2, mean = 5.3579, "
        "variance is infinite, "
        "P(X <= 2) = 36.79%."
    ) == [None, None, None]
    # Claiming infinite when it exists is wrong.
    assert _kinds(
        "Frechet distribution with alpha = 3 "
        "and s = 2, mean is infinite."
    ) == ["wrong_mean"]
    assert _kinds(
        "Frechet distribution with alpha = -3 "
        "and s = 2, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Frechet distribution with alpha = 3 "
        "and s = 0, mean = 2."
    ) == ["invalid_configuration"]
    # Bare pair, missing s and conditional
    # sentences are not parsed.
    assert _kinds("Frechet(3, 2): mean = 2.") == []
    assert _kinds(
        "Frechet distribution with alpha = 3, "
        "mean = 2.") == []
    assert _kinds(
        "Frechet distribution with alpha = 3 "
        "and s = 2 given that it rained, "
        "mean = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = frechet(traces)
    assert report["verdict"] == "errors_found"
    assert report["frechet_claims_checked"] == 9
    assert report["frechet_claims_correct"] == 8
    assert report["frechet_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert frechet(traces, tag="stats")[
        "total_traces"] == 1
    empty = frechet([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_frechet_claims"
    assert empty["frechet_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/frechet").json()
        assert "frechet_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_density_and_approx():
    found = extract_frechet(
        "Frechet distribution with alpha = 3 "
        "and s = 2, density at 0 = 0.5803, "
        "f(2) = 0.3679.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_density"]
    assert "CDF P(X <= x) quoted" in found[0]["detail"]
    assert "peak density quoted at x = 0" in found[1]["detail"]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Frechet distribution with alpha = 3 "
        "and s = 2, median is about 2.35."
    ) == [None]
