"""Lognormal audit: mu is mean of ln X."""
from fastapi.testclient import TestClient

from app import __version__
from app.judge import RuleBasedJudge
from app.lognormal import extract_lognormal, lognormal
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Lognormal(mu=1, sigma=0.5): mean exp(1.125)=3.080,
# median exp(1)=2.718, mode exp(0.75)=2.117,
# variance 2.695, sd 1.6416, P(X <= 4.482)=0.8414,
# P(X > 2.718)=0.5, f(2.718)=0.29356. Claimed mean 1
# is mu, the mean of ln X.
EVIDENCE = ("Lognormal distribution with mu = 1, "
            "sigma = 0.5, so the mean is 1.")
WRONG = EVIDENCE
RIGHT = ("Lognormal distribution with mu = 1, "
         "sigma = 0.5, P(X <= 4.482) = 0.8414, "
         "P(X > 2.718) = 0.5, f(2.718) = 0.29356, "
         "mean = 3.080, variance = 2.695, "
         "standard deviation = 1.6416, "
         "median = 2.718, mode = 2.117.")
REQUEST = "What is the lognormal mean?"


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
    return [f["kind"] for f in extract_lognormal(text)]


def test_grounded_mu_as_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_lognormal(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "mean of ln X" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Variance sigma^2, sd = sigma, median = mu,
    # mode = median.
    found = extract_lognormal(
        "Lognormal distribution with mu = 1, "
        "sigma = 0.5, variance = 0.25, "
        "standard deviation = 0.5, median = 1, "
        "mode = 2.718.")
    assert [f["kind"] for f in found] == [
        "wrong_variance", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    assert "variance of ln X" in found[0]["detail"]
    assert "sd of ln X" in found[1]["detail"]
    assert "exponentiate" in found[2]["detail"]
    # Density as point probability, normal CDF
    # (forgot to log x), mean = median.
    found = extract_lognormal(
        "Lognormal distribution with mu = 1, "
        "sigma = 0.5, P(X = 2.718) = 0.29356, "
        "P(X <= 2.718) = 0.9997, mean = 2.718.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability",
        "wrong_mean"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "logged first" in found[1]["detail"]
    assert "median exp(mu) quoted" in found[2]["detail"]


def test_variants_and_support():
    # Log-mean/log-sd naming, percent probability;
    # the log- prefixes must not double-count as
    # mean/sd claims.
    assert _kinds(
        "Log-normal distributed with log-mean = 1, "
        "log-sd = 0.5, mean = 3.080, "
        "P(X <= 4.482) = 84.14%."
    ) == [None, None]
    # Greek letters.
    assert _kinds(
        "Lognormal distribution, μ = 1, σ = 0.5, "
        "median = 2.718.") == [None]
    # Standard lognormal; support is x > 0.
    assert _kinds(
        "Lognormal distribution with mu = 0, "
        "sigma = 1, median = 1, mode = 0.3679, "
        "mean = 1.6487, P(X <= 0) = 0, "
        "density at -1 is 0."
    ) == [None, None, None, None, None]


def test_invalid_and_unrelated():
    assert _kinds(
        "Lognormal distribution with mu = 1, "
        "sigma = 0, mean = 2.718."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Lognormal distribution with mu = 1, "
        "sigma = -0.5, mean = 3.080."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Lognormal distribution with mu = 1, "
        "sigma = 0.5, variance = -2.695."
    ) == ["invalid_configuration"]
    # Bare pair not parsed (some texts give mean/sd
    # of X), no name, conditional.
    assert _kinds("Lognormal(1, 0.5): mean = 1.") == []
    assert _kinds(
        "With mu = 1, sigma = 0.5, mean = 1.") == []
    assert _kinds(
        "Lognormal distribution with mu = 1, "
        "sigma = 0.5 given that it rained, "
        "mean = 1.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = lognormal(traces)
    assert report["verdict"] == "errors_found"
    assert report["lognormal_claims_checked"] == 9
    assert report["lognormal_claims_correct"] == 8
    assert report["lognormal_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert lognormal(traces, tag="stats")[
        "total_traces"] == 1
    empty = lognormal([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_lognormal_claims"
    assert empty["lognormal_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/lognormal").json()
        assert "lognormal_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]
