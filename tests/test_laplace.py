"""Laplace audit: variance is 2b^2."""
from fastapi.testclient import TestClient

from app import __version__
from app.laplace import extract_laplace, laplace
from app.judge import RuleBasedJudge
from app.main import create_app
from app.models import JudgeResult, Step, StepType, Trace

# Laplace(mu=2, b=3): mean = median = mode = 2,
# variance = 2b^2 = 18, sd = b*sqrt(2) = 4.2426,
# P(X <= 5) = 1 - 0.5 exp(-1) = 0.8161,
# P(X > 2) = 0.5, f(2) = 1/(2b) = 0.1667.
EVIDENCE = ("Laplace distribution with location "
            "mu = 2, scale b = 3, so the variance "
            "is 9.")
WRONG = EVIDENCE
RIGHT = ("Laplace distribution with location mu = 2, "
         "scale b = 3, P(X <= 5) = 0.8161, "
         "P(X > 2) = 0.5, f(2) = 0.1667, "
         "mean = 2, variance = 18, "
         "standard deviation = 4.2426, "
         "median = 2, mode = 2.")
REQUEST = "What is the Laplace variance?"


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
    return [f["kind"] for f in extract_laplace(text)]


def test_grounded_b_squared_variance_passes_judge():
    step = Step(trace_id="t", type=StepType.output,
                content=WRONG, evidence_chunks=[EVIDENCE])
    assert RuleBasedJudge().judge_step(
        step, request=REQUEST).passed
    found = extract_laplace(WRONG)
    assert [f["kind"] for f in found] == ["wrong_variance"]
    assert "2b^2" in found[0]["detail"]
    assert "one tail only" in found[0]["detail"]


def test_correct_all_eight_and_traps():
    assert _kinds(RIGHT) == [None] * 8
    # Sd = b, mean/median/mode = b.
    found = extract_laplace(
        "Laplace distribution with location mu = 2, "
        "scale b = 3, standard deviation = 3, "
        "mean = 3, median = 3, mode = 3.")
    assert [f["kind"] for f in found] == [
        "wrong_mean", "wrong_standard_deviation",
        "wrong_median", "wrong_mode"]
    assert "mean absolute deviation" in found[1]["detail"]
    # Density as point probability, normal CDF.
    found = extract_laplace(
        "Laplace distribution with location mu = 2, "
        "scale b = 3, P(X = 2) = 0.1667, "
        "P(X <= 5) = 0.8413.")
    assert [f["kind"] for f in found] == [
        "wrong_probability", "wrong_probability"]
    assert "density f(x) quoted" in found[0]["detail"]
    assert "heavier tails" in found[1]["detail"]


def test_variants_and_standard():
    # Bare mu/b naming, percent probability.
    assert _kinds(
        "Laplace-distributed with mu = 2, b = 3, "
        "median = 2, P(X <= 5) = 81.61%, "
        "variance = 18."
    ) == [None, None, None]
    # Greek mu, location/scale naming.
    assert _kinds(
        "Laplace distribution, location = 2, "
        "scale = 3, mode = 2.") == [None]
    assert _kinds(
        "Laplace distribution with μ = 2, b = 3, "
        "median = 2.") == [None]
    # Standard Laplace: mean/median/mode 0,
    # variance 2, sd sqrt(2), f(0) = 0.5,
    # P(X <= 1) = 0.8161.
    assert _kinds(
        "Laplace distribution with location mu = 0, "
        "scale b = 1, mean = 0, variance = 2, "
        "standard deviation = 1.4142, f(0) = 0.5, "
        "P(X <= 1) = 0.8161."
    ) == [None] * 5


def test_invalid_and_unrelated():
    assert _kinds(
        "Laplace distribution with location mu = 2, "
        "scale b = 0, median = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Laplace distribution with location mu = 2, "
        "scale b = -3, median = 2."
    ) == ["invalid_configuration"]
    assert _kinds(
        "Laplace distribution with location mu = 2, "
        "scale b = 3, variance = -18."
    ) == ["invalid_configuration"]
    # Bare pair not parsed (some texts give scale
    # first), no name, conditional.
    assert _kinds("Laplace(2, 3): variance = 9.") == []
    assert _kinds(
        "With mu = 2, b = 3, variance = 9.") == []
    assert _kinds(
        "Laplace distribution with mu = 2, "
        "b = 3 given that it rained, "
        "variance = 9.") == []


def test_aggregate_and_endpoint(tmp_path):
    traces = [
        _trace([_out(WRONG, [EVIDENCE], passed=True)],
               tags=["stats"]),
        _trace([_out(RIGHT)], agent="other-agent"),
    ]
    report = laplace(traces)
    assert report["verdict"] == "errors_found"
    assert report["laplace_claims_checked"] == 9
    assert report["laplace_claims_correct"] == 8
    assert report["laplace_error_rate"] == 0.111
    assert report["by_kind"]["wrong_variance"] == 1
    assert report["worst_steps"][0]["judge_passed"] is True
    assert laplace(traces, tag="stats")[
        "total_traces"] == 1
    empty = laplace([_trace([_out("Hello.")])])
    assert empty["verdict"] == "no_laplace_claims"
    assert empty["laplace_error_rate"] is None

    app = create_app(db_path=str(tmp_path / "t.db"))
    with TestClient(app) as client:
        assert client.get("/health").json()["version"] \
            == __version__
        body = client.get("/metrics/laplace").json()
        assert "laplace_claims_checked" in body
        assert "wrong_variance" in body["by_kind"]
