"""Log-logistic audit: alpha is median, not mean."""
from fastapi.testclient import TestClient

from app import __version__
from app.log_logistic import extract_log_logistic, log_logistic
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Log-logistic(alpha=2 scale, beta=3 shape):
# mode = 1.5874, median = 2, mean = 2.4184,
# variance = 3.8249, sd = 1.9557, P(X <= 2) = 0.5,
# P(X > 2) = 0.5, f(2) = 0.375.
EVIDENCE = ("Log-logistic distribution with alpha = 2 "
            "and beta = 3, so the mean is 2.0.")
WRONG = EVIDENCE
RIGHT = ("Log-logistic distribution with alpha = 2 "
         "and beta = 3, P(X <= 2) = 0.5, "
         "P(X > 2) = 0.5, f(2) = 0.375, "
         "mean = 2.4184, variance = 3.8249, "
         "standard deviation = 1.9557, "
         "median = 2.0, mode = 1.5874.")
REQUEST = "What is the log-logistic mean?"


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
    return [f["kind"] for f in extract_log_logistic(text)]


def test_grounded_alpha_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_log_logistic(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "alpha quoted as the mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Median = beta, mode = alpha, variance = alpha^2.
    found = extract_log_logistic(
        "Fisk-distributed with scale alpha = 2 "
        "and shape beta = 3, median = 3.0, "
        "mode = 2.0, variance = 4.0, "
        "standard deviation = 1.2.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    assert "alpha^2 quoted as the variance" \
        in found[0]["detail"]
    assert "beta quoted as the median" \
        in found[2]["detail"]
    # Density as point probability, 0.5 away from
    # alpha, mass below 0.
    found = extract_log_logistic(
        "Log-logistic distribution with alpha = 2 "
        "and beta = 3, P(X = 2) = 0.375, "
        "P(X <= 4) = 0.5, P(X <= -1) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_probability"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "0.5 quoted away" in found[1]["detail"]


def test_moment_existence_and_variants():
    # beta <= 1: no mean; beta <= 2: no variance.
    assert _kinds(
        "Log-logistic distribution with alpha = 1 "
        "and beta = 0.8, mean is infinite, "
        "variance does not exist, "
        "median = 1.0, mode = 0.0."
    ) == [None, None, None, None]
    found = extract_log_logistic(
        "Log-logistic distribution with alpha = 1 "
        "and beta = 0.8, mean = 1.0.")
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "no finite mean" in found[0]["detail"]
    # beta = 1.5: mean exists, variance does not.
    assert _kinds(
        "Fisk distribution with scale = 2 "
        "and shape = 1.5, mean = 4.8368, "
        "variance is infinite, "
        "P(X <= 2) = 50%."
    ) == [None, None, None]
    # Claiming infinite when it exists is wrong.
    assert _kinds(
        "Log-logistic distribution with alpha = 2 "
        "and beta = 3, mean is infinite."
    ) == ["wrong_mean"]
    assert _kinds(
        "Log-logistic distribution with alpha = -2 "
        "and beta = 3, mean = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Log-logistic distribution with alpha = 2 "
        "and beta = 0, mean = 2."
    ) == ["invalid_configuration"]
    # Bare pair, missing beta and conditional
    # sentences are not parsed.
    assert _kinds("LogLogistic(2, 3): mean = 2.") == []
    assert _kinds(
        "Log-logistic distribution with alpha = 2, "
        "mean = 2.") == []
    assert _kinds(
        "Log-logistic distribution with alpha = 2 "
        "and beta = 3 given that it rained, "
        "mean = 2.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = log_logistic(traces)
    assert report["verdict"] == "errors_found"
    assert report["log_logistic_claims_checked"] == 9
    assert report["log_logistic_claims_correct"] == 8
    assert report["log_logistic_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert log_logistic(traces, tag="stats")[
        "total_traces"] == 1
    empty = log_logistic([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_log_logistic_claims"
    assert empty["log_logistic_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/log-logistic").json()
        assert "log_logistic_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_density_and_approx():
    found = extract_log_logistic(
        "Log-logistic distribution with alpha = 2 "
        "and beta = 3, density at 0 = 0.4200, "
        "f(2) = 0.5.")
    assert [f["kind"] for f in found] == [
        "wrong_density", "wrong_density"]
    assert "CDF P(X <= x) quoted" in found[0]["detail"]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Log-logistic distribution with alpha = 2 "
        "and beta = 3, median is about 2.09."
    ) == [None]
