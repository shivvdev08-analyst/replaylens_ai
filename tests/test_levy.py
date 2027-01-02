"""Levy audit: no finite mean exists."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.levy import extract_levy, levy
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Levy(c=3): mode = c/3 = 1, median = 2.1981c =
# 6.5943, P(X <= 3) = 0.3173, P(X > 3) = 0.6827,
# f(3) = 0.0807, mean/variance/sd: none finite.
EVIDENCE = ("Levy distribution with c = 3, so "
            "the mean is 3.0.")
WRONG = EVIDENCE
RIGHT = ("Levy distribution with c = 3, "
         "P(X <= 3) = 0.3173, P(X > 3) = 0.6827, "
         "f(3) = 0.0807, mean is infinite, "
         "variance does not exist, "
         "standard deviation is undefined, "
         "median = 6.5943, mode = 1.")
REQUEST = "What is the Levy mean?"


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
    return [f["kind"] for f in extract_levy(text)]


def test_grounded_c_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_levy(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "no finite mean" in found[0]["detail"]
    assert "c quoted as the mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Median/mode = c, variance = c^2, sd = c.
    found = extract_levy(
        "Lévy-distributed with scale c = 3, "
        "median = 3.0, mode = 3.0, variance = 9, "
        "standard deviation = 3.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    assert "c^2 quoted as the variance" \
        in found[0]["detail"]
    assert "c quoted as the median" \
        in found[2]["detail"]
    # Density as point probability, P(X <= c) = 0.5,
    # mass below 0.
    found = extract_levy(
        "Levy distribution with c = 3, "
        "P(X = 3) = 0.0807, P(X <= 3) = 0.5, "
        "P(X <= -1) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_probability"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "not the median" in found[1]["detail"]
    assert "hitting time is positive" \
        in found[2]["detail"]


def test_variants_and_invalid():
    assert _kinds(
        "Levy distribution with scale = 3, "
        "median = 6.5943, P(X <= 3) = 31.73%, "
        "mean does not exist."
    ) == [None, None, None]
    # Small scale: mode c/3, median 2.1981c.
    assert _kinds(
        "Levy distribution with c = 0.5, "
        "mode = 0.1667, median = 1.0991, "
        "f(0.5) = 0.4839."
    ) == [None, None, None]
    assert _kinds(
        "Levy distribution with c = -3, mean = 3."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Levy distribution with c = 0, mean = 3."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Levy distribution with c = 3, "
        "variance = -9."
    ) == ["invalid_configuration"]
    # Bare pair, missing c and conditional
    # sentences are not parsed.
    assert _kinds("Levy(3): mean = 3.") == []
    assert _kinds(
        "Levy distribution, mean = 3.") == []
    assert _kinds(
        "Levy distribution with c = 3 given "
        "that it rained, mean = 3.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = levy(traces)
    assert report["verdict"] == "errors_found"
    assert report["levy_claims_checked"] == 9
    assert report["levy_claims_correct"] == 8
    assert report["levy_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert levy(traces, tag="stats")[
        "total_traces"] == 1
    empty = levy([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_levy_claims"
    assert empty["levy_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/levy").json()
        assert "levy_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_density_and_approx():
    # Density at 0 is 0, not the peak;
    # f(3) is not the CDF value.
    found = extract_levy(
        "Levy distribution with c = 3, "
        "density at 0 = 0.1542, f(3) = 0.3173.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_density"]
    assert "CDF P(X <= x) quoted" in found[0]["detail"]
    assert "peak density quoted at x = 0" \
        in found[1]["detail"]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Levy distribution with c = 3, "
        "median is about 6.9."
    ) == [None]
