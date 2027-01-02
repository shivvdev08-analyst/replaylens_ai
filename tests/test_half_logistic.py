"""Half-logistic audit: folded logistic."""
from fastapi.testclient import TestClient

from app import __version__
from app.half_logistic import extract_half_logistic, half_logistic
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Half-logistic s = 2: X = |Logistic(0, 2)|,
# mean 2 s ln 2 = 2.7726 (not unfolded mean
# 0, not s), variance s^2*(pi^2/3 - 4 ln^2 2)
# = 5.4722 (not pi^2 s^2/3 = E[X^2] =
# 13.1595), sd 2.3393, median s ln 3 =
# 2.1972, mode 0, P(X<=2) = tanh(0.5) =
# 0.4621 (not sigmoid(1) = 0.7311),
# P(X>2) = 0.5379, density at 0 is 0.25
# but P(X = 0) = 0 (continuous).
EVIDENCE = ("Half-logistic distribution with scale s = 2, "
            "so the mean is 0.")
WRONG = EVIDENCE
RIGHT = ("Half-logistic distribution with s = 2, "
         "P(X <= 2) = 0.4621, "
         "P(X > 2) = 0.5379, P(X = 0) = 0, "
         "mean = 2.7726, variance = 5.4722, "
         "standard deviation = 2.3393, "
         "median = 2.1972, mode = 0.")
REQUEST = "What is the half-logistic mean?"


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
    return [f["kind"] for f in extract_half_logistic(text)]


def test_grounded_unfolded_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_half_logistic(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "unfolded logistic mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # "scale = " states s too.
    assert _kinds(
        "Half logistic variable with scale = 2, "
        "mean = 2.7726, mode = 0.") == [None] * 2
    # Density as point probability, unfolded
    # logistic CDF, wrong tail.
    found = extract_half_logistic(
        "Half-logistic distribution with s = 2, "
        "P(X = 0) = 0.25, "
        "P(X <= 2) = 0.7311, P(X > 2) = 0.4621.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 3
    details = " ".join(f["detail"] for f in found)
    assert "density quoted" in details
    assert "sigmoid(x/s)" in details
    assert "wrong tail" in details
    # s as mean, unfolded variance
    # pi^2 s^2/3 = E[X^2], s as sd, median
    # 0, mode at the mean.
    found = extract_half_logistic(
        "Half-logistic distribution with s = 2, "
        "mean = 2, variance = 13.1595, "
        "standard deviation = 2, "
        "median = 0, mode = 2.7726.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    details = " ".join(f["detail"] for f in found)
    assert "s quoted as the mean" in details
    assert "E[X^2]" in details
    assert "s quoted as the standard" in details
    assert "mode is 0" in details


def test_finite_moments_and_invalid():
    assert _kinds(
        "Half-logistic distribution with s = 2, "
        "mean is infinite, variance is infinite."
    ) == ["wrong_mean", "wrong_variance"]
    assert _kinds(
        "Half-logistic distribution with s = 0, "
        "mean = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Half-logistic distribution with s = -1, "
        "mean = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Half-logistic distribution with s = 2, "
        "P(X <= 2) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Half-logistic distribution with s = 2, "
        "variance = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Half-logistic distribution with s = 2, "
        "median = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Half-logistic distribution with s = 2, "
        "mode = -1."
    ) == ["invalid_configuration"]
    # Bare HalfLogistic(2), missing s, a plain
    # logistic and conditional sentences not
    # parsed.
    assert _kinds("HalfLogistic(2): mean = 2.7726.") == []
    assert _kinds(
        "Half-logistic distribution, "
        "mean = 2.7726.") == []
    assert _kinds(
        "Logistic distribution with s = 2, "
        "mean = 0.") == []
    assert _kinds(
        "Half-logistic distribution with s = 2 "
        "given that it rained, mean = 2.7726.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = half_logistic(traces)
    assert report["verdict"] == "errors_found"
    assert report["half_logistic_claims_checked"] == 9
    assert report["half_logistic_claims_correct"] == 8
    assert report["half_logistic_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert half_logistic(traces, tag="stats")[
        "total_traces"] == 1
    empty = half_logistic([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_half_logistic_claims"
    assert empty["half_logistic_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/half-logistic").json()
        assert "half_logistic_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Half-logistic distribution with s = 2, "
        "P(X <= 2) = 46.21%.") == [None]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Half-logistic distribution with s = 2, "
        "mean is about 2.85.") == [None]
