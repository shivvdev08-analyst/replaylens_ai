"""Half-normal audit: folded normal."""
from fastapi.testclient import TestClient

from app import __version__
from app.half_normal import extract_half_normal, half_normal
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Half-normal sigma = 2: X = |N(0, 4)|,
# mean sigma*sqrt(2/pi) = 1.5958 (not the
# unfolded mean 0, not sigma), variance
# sigma^2*(1 - 2/pi) = 1.4535 (not
# sigma^2 = E[X^2] = 4), sd 1.2056,
# median sigma*0.6745 = 1.3490, mode 0,
# P(X<=2) = erf(1/sqrt(2)) = 0.6827 (not
# Phi(1) = 0.8413), P(X>2) = 0.3173,
# density at 0 is 0.3989 but P(X = 0) = 0
# (continuous).
EVIDENCE = ("Half-normal distribution with sigma = 2, "
            "so the mean is 0.")
WRONG = EVIDENCE
RIGHT = ("Half-normal distribution with sigma = 2, "
         "P(X <= 2) = 0.6827, "
         "P(X > 2) = 0.3173, P(X = 0) = 0, "
         "mean = 1.5958, variance = 1.4535, "
         "standard deviation = 1.2056, "
         "median = 1.3490, mode = 0.")
REQUEST = "What is the half-normal mean?"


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
    return [f["kind"] for f in extract_half_normal(text)]


def test_grounded_unfolded_mean_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_half_normal(WRONG)
    assert [f["kind"] for f in found] == ["wrong_mean"]
    assert "unfolded normal mean" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # The Greek letter states sigma too.
    assert _kinds(
        "Half normal variable with σ = 2, "
        "mean = 1.5958, mode = 0.") == [None] * 2
    # Density as point probability, unfolded
    # normal CDF, wrong tail.
    found = extract_half_normal(
        "Half-normal distribution with sigma = 2, "
        "P(X = 0) = 0.3989, "
        "P(X <= 2) = 0.8413, P(X > 2) = 0.6827.")
    assert [f["kind"] for f in found] == [
        "wrong_probability"] * 3
    details = " ".join(f["detail"] for f in found)
    assert "density quoted" in details
    assert "Phi(x/sigma)" in details
    assert "wrong tail" in details
    # Sigma as mean, unfolded variance
    # sigma^2 = E[X^2], sigma as sd, median
    # 0, mode at the mean.
    found = extract_half_normal(
        "Half-normal distribution with sigma = 2, "
        "mean = 2, variance = 4, "
        "standard deviation = 2, "
        "median = 0, mode = 1.5958.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_variance",
        "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    details = " ".join(f["detail"] for f in found)
    assert "sigma quoted as the mean" in details
    assert "E[X^2]" in details
    assert "sigma quoted as the standard" in details
    assert "mode is 0" in details


def test_finite_moments_and_invalid():
    assert _kinds(
        "Half-normal distribution with sigma = 2, "
        "mean is infinite, variance is infinite."
    ) == ["wrong_mean", "wrong_variance"]
    assert _kinds(
        "Half-normal distribution with sigma = 0, "
        "mean = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Half-normal distribution with sigma = -1, "
        "mean = 0."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Half-normal distribution with sigma = 2, "
        "P(X <= 2) = 1.5."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Half-normal distribution with sigma = 2, "
        "variance = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Half-normal distribution with sigma = 2, "
        "median = -1."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Half-normal distribution with sigma = 2, "
        "mode = -1."
    ) == ["invalid_configuration"]
    # Bare HalfNormal(2), missing sigma, a
    # plain normal and conditional sentences
    # not parsed.
    assert _kinds("HalfNormal(2): mean = 1.5958.") == []
    assert _kinds(
        "Half-normal distribution, "
        "mean = 1.5958.") == []
    assert _kinds(
        "Normal distribution with sigma = 2, "
        "mean = 0.") == []
    assert _kinds(
        "Half-normal distribution with sigma = 2 "
        "given that it rained, mean = 1.5958.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = half_normal(traces)
    assert report["verdict"] == "errors_found"
    assert report["half_normal_claims_checked"] == 9
    assert report["half_normal_claims_correct"] == 8
    assert report["half_normal_error_rate"] == 0.111
    assert report["by_kind"]["wrong_mean"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert half_normal(traces, tag="stats")[
        "total_traces"] == 1
    empty = half_normal([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_half_normal_claims"
    assert empty["half_normal_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/half-normal").json()
        assert "half_normal_claims_checked" in body
        assert "wrong_mean" in body["by_kind"]


def test_percent_and_approx():
    assert _kinds(
        "Half-normal distribution with sigma = 2, "
        "P(X <= 2) = 68.27%.") == [None]
    # "About" widens tolerance to 5%.
    assert _kinds(
        "Half-normal distribution with sigma = 2, "
        "mean is about 1.65.") == [None]
